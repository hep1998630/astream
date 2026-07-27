"""Many sources at once, failure-isolated.

One worker thread per source, callback or queue mode, bounded queues that drop
under load. A source that dies is that source's problem: it is logged, counted
in its own health, retried under its own reconnect policy, and never reaches
the other sources or the consumer's loop.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, Callable, Iterator

from .health import AggregateStreamHealth, StreamHealth
from .source import Source
from .stream import AudioStream
from .types import AudioChunk, ConfigError

__all__ = ["StreamManager"]

log = logging.getLogger("astream.manager")

DROP_POLICIES = ("oldest", "newest")


class StreamManager:
    """Runs N :class:`AudioStream` s concurrently.

    Callback mode delivers chunks as they arrive::

        with StreamManager(on_chunk=handle) as mgr:
            mgr.add("rtsp://cam1:8554/audio", name="cam1")
            mgr.add("mic", name="room")

    Queue mode (``on_chunk=None``) lets the consumer pull instead::

        with StreamManager() as mgr:
            mgr.add("rtsp://cam1:8554/audio", name="cam1")
            for name, chunk in mgr:
                handle(name, chunk)

    Args:
        on_chunk: ``callback(name, chunk)``. Exceptions it raises are caught,
            logged and counted — one bad handler must not take a source down.
        queue_size: Chunks buffered across all sources in queue mode.
        drop_policy: Which chunk to discard when the shared queue is full:
            ``"oldest"`` (keep the freshest audio, the low-latency default) or
            ``"newest"`` (keep the earliest history).
    """

    def __init__(
        self,
        on_chunk: Callable[[str, AudioChunk], None] | None = None,
        *,
        queue_size: int = 64,
        drop_policy: str = "oldest",
    ) -> None:
        if queue_size < 1:
            raise ConfigError(f"queue_size must be >= 1, got {queue_size}")
        if drop_policy not in DROP_POLICIES:
            raise ConfigError(f"drop_policy must be one of {DROP_POLICIES}")

        self.on_chunk = on_chunk
        self.queue_size = queue_size
        self.drop_policy = drop_policy

        self._streams: dict[str, AudioStream] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._queue: deque[tuple[str, AudioChunk]] = deque()
        self._cv = threading.Condition()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._started = False
        self._queue_drops = 0

    # ------------------------------------------------------------------
    # composition
    # ------------------------------------------------------------------
    def add(self, source: Source, *, name: str | None = None, **stream_kwargs: Any) -> str:
        """Add a source. Starts immediately if the manager is already running.

        ``stream_kwargs`` are passed straight to :class:`AudioStream`, so every
        source can have its own windowing and reconnect policy.
        """
        with self._lock:
            stream = AudioStream(source, name=name, **stream_kwargs)
            label = stream.name
            if label in self._streams:
                raise ConfigError(f"a stream named {label!r} already exists")
            self._streams[label] = stream
            if self._started:
                self._spawn(label, stream)
            return label

    def remove(self, name: str) -> None:
        """Stop and drop one source; the others keep running."""
        with self._lock:
            stream = self._streams.pop(name, None)
            worker = self._workers.pop(name, None)
        if stream is not None:
            stream.close()
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def start(self) -> "StreamManager":
        with self._lock:
            self._started = True
            for name, stream in self._streams.items():
                if name not in self._workers:
                    self._spawn(name, stream)
        return self

    def stop(self) -> None:
        """Stop every source and worker. Idempotent."""
        self._stop.set()
        with self._lock:
            streams = list(self._streams.values())
            workers = list(self._workers.values())
            self._workers.clear()
            self._started = False
        for stream in streams:
            stream.close()
        for worker in workers:
            worker.join(timeout=2.0)
        with self._cv:
            self._cv.notify_all()

    def __enter__(self) -> "StreamManager":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # queue mode
    # ------------------------------------------------------------------
    def read(self, timeout: float | None = None) -> tuple[str, AudioChunk] | None:
        """Next ``(name, chunk)``, or ``None`` on timeout / when all are done."""
        with self._cv:
            while True:
                if self._queue:
                    return self._queue.popleft()
                if self._finished():
                    return None
                if not self._cv.wait(timeout=timeout):
                    return None

    def __iter__(self) -> Iterator[tuple[str, AudioChunk]]:
        while True:
            item = self.read(timeout=None)
            if item is None:
                return
            yield item

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    @property
    def names(self) -> list[str]:
        with self._lock:
            return list(self._streams)

    @property
    def streams(self) -> dict[str, AudioStream]:
        with self._lock:
            return dict(self._streams)

    @property
    def pending(self) -> int:
        with self._cv:
            return len(self._queue)

    def health(self, name: str) -> StreamHealth:
        with self._lock:
            try:
                return self._streams[name].health
            except KeyError:
                raise KeyError(f"no stream named {name!r}") from None

    def aggregate_health(self) -> AggregateStreamHealth:
        with self._lock:
            snapshots = {name: s.health for name, s in self._streams.items()}
        return AggregateStreamHealth(streams=snapshots, queue_drops=self._queue_drops)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _spawn(self, name: str, stream: AudioStream) -> None:
        worker = threading.Thread(
            target=self._worker, args=(name, stream), name=f"astream-mgr:{name}", daemon=True
        )
        self._workers[name] = worker
        worker.start()

    def _worker(self, name: str, stream: AudioStream) -> None:
        """Drain one stream. Nothing that happens here escapes this thread."""
        try:
            with stream:
                while not self._stop.is_set():
                    chunk = stream.read(timeout=0.25)
                    if chunk is None:
                        if stream.state.is_terminal:
                            break
                        continue
                    self._dispatch(name, chunk)
        except Exception as exc:  # pragma: no cover - defensive isolation
            log.exception("stream %s worker failed", name)
            stream.live_health.record_error(exc)
        finally:
            log.debug("stream %s worker finished (%s)", name, stream.state)
            with self._cv:
                self._cv.notify_all()

    def _dispatch(self, name: str, chunk: AudioChunk) -> None:
        if self.on_chunk is not None:
            try:
                self.on_chunk(name, chunk)
            except Exception as exc:
                # A raising handler is the application's bug, not a transport
                # failure: count it and keep the source alive.
                log.exception("on_chunk failed for %s", name)
                self._streams[name].live_health.record_error(exc)
            return

        with self._cv:
            if len(self._queue) >= self.queue_size:
                if self.drop_policy == "oldest":
                    self._queue.popleft()
                    self._queue.append((name, chunk))
                self._queue_drops += 1
            else:
                self._queue.append((name, chunk))
            self._cv.notify()

    def _finished(self) -> bool:
        """True only when nothing more can arrive.

        A source reaching a terminal state is not enough: its worker may still
        be draining chunks the stream produced before it ended. Waiting for the
        workers themselves is what stops the tail of a recording from being
        thrown away.
        """
        with self._lock:
            if not self._streams:
                return self._stop.is_set() or self._started
            if any(not s.state.is_terminal for s in self._streams.values()):
                return False
            return not any(w.is_alive() for w in self._workers.values())
