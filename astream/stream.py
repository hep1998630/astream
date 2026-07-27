"""The one interface: capture from anything, iterate canonical PCM chunks.

    with AudioStream("rtsp://camera:8554/main") as stream:
        for chunk in stream:
            asr.feed(chunk.samples)

A reader thread owns the backend and the reframer; the consumer sees a bounded
queue of finished chunks. That split is what makes an RTSP drop, a file's EOF
and a slow consumer three ordinary events instead of three special cases in
every application.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from collections import deque
from typing import Callable, Iterator

from .backends import resolve_backend
from .backends.base import AudioBackend
from .clock import Clock, SystemClock
from .config import StreamConfig
from .convert import ensure_format, ensure_layout
from .health import StreamHealth
from .pacing import RealtimePacer
from .reframe import Reframer
from .source import Source, describe
from .types import AudioChunk, AudioEOF, SourceError, StreamState
from .vad import VADGate

__all__ = ["AudioStream"]

log = logging.getLogger("astream.stream")

#: How long a single backend read may block. Bounded so the reader thread
#: notices close() promptly, independent of the configured read_timeout.
_POLL_S = 0.25


class AudioStream:
    """Canonical PCM from an RTSP audio track, a microphone or a file.

    Args:
        source: ``rtsp://…``, a file path, ``"mic"`` / ``"hw:0,0"`` / a device
            index, or ``mock://…``. Auto-classified; override with
            ``source_type``.
        sample_rate: Canonical output rate. 16 kHz is what both downstream
            consumers code against.
        channels: Canonical channel count; 1 (mono) by default.
        format: ``"float32"`` (``[-1, 1]``) or ``"int16"``.
        chunk_ms: Length of each emitted window.
        overlap_ms: Overlap between consecutive windows; the hop is
            ``chunk_ms - overlap_ms``.
        reconnect: Retry live sources after a failure. Never applies to EOF.
        reconnect_delay: First backoff delay; doubles up to
            ``max_reconnect_delay``.
        max_reconnect_attempts: 0 means unlimited.
        open_timeout: Seconds to wait for a source to start.
        read_timeout: Silence longer than this on an open source is treated as
            a break in the transport (gap, then reconnect if allowed).
        realtime: ``None`` (default) means "live sources are paced by their
            clock, files stream as fast as the consumer takes them". Set True
            to pace a file to wall time; set False to drain a live source as
            fast as it arrives.
        loop: Restart a finite source at EOF (soak testing). The wrap is a
            discontinuity, not a seam.
        queue_size: Finished chunks buffered for the consumer. When full the
            **oldest** is dropped — a slow consumer loses history, never
            liveness, and never blocks the transport.
        source_type: Force ``"file"`` / ``"rtsp"`` / ``"mic"`` / ``"mock"``.
        mic_element: GStreamer element for microphone capture.
            ``autoaudiosrc`` lets GStreamer pick pulse/alsa/pipewire per host;
            override with ``"alsasrc"`` / ``"pulsesrc"`` where that matters.
        device: Device string passed to the mic element, e.g. ``"hw:0,0"``.
        vad: Optional :class:`~astream.vad.VADGate`. ``None`` (default) means
            no gating at all — the gate is not even on the hot path.
        name: Label for logs, health and manager de-multiplexing.
        backend: ``"auto"``, ``"gstreamer"``, ``"mock"``, or a
            ``factory(config) -> AudioBackend`` callable.
        clock: Test seam. Defaults to the system clock.
    """

    def __init__(
        self,
        source: Source,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        format: str = "float32",
        chunk_ms: int = 320,
        overlap_ms: int = 0,
        reconnect: bool = True,
        reconnect_delay: float = 2.0,
        max_reconnect_delay: float = 30.0,
        max_reconnect_attempts: int = 0,
        open_timeout: float = 10.0,
        read_timeout: float = 5.0,
        realtime: bool | None = None,
        loop: bool = False,
        queue_size: int = 32,
        source_type: str | None = None,
        mic_element: str = "autoaudiosrc",
        device: str | None = None,
        vad: VADGate | None = None,
        name: str | None = None,
        backend: "str | Callable[[StreamConfig], AudioBackend]" = "auto",
        clock: Clock | None = None,
    ) -> None:
        self.config = StreamConfig(
            source=source,
            sample_rate=sample_rate,
            channels=channels,
            format=format,
            chunk_ms=chunk_ms,
            overlap_ms=overlap_ms,
            reconnect=reconnect,
            reconnect_delay=reconnect_delay,
            max_reconnect_delay=max_reconnect_delay,
            max_reconnect_attempts=max_reconnect_attempts,
            open_timeout=open_timeout,
            read_timeout=read_timeout,
            realtime=realtime,
            loop=loop,
            queue_size=queue_size,
            source_type=source_type,
            mic_element=mic_element,
            device=device,
            name=name,
            backend=backend,
        )
        self._clock: Clock = clock or SystemClock()
        self._vad = vad

        self._health = StreamHealth(
            name=self.config.label,
            source=describe(source),
            nominal_sample_rate=self.config.sample_rate,
            clock_paced=self.config.is_clock_paced,
        )
        self._reframer = Reframer(
            self.config, wall_fn=self._clock.time, mono_fn=self._clock.monotonic
        )
        self._pacer = (
            RealtimePacer(self.config.sample_rate, clock=self._clock)
            if self.config.realtime is True
            else None
        )

        self._state = StreamState.IDLE
        # Live sources drop under load; finite ones make the producer wait.
        self._backpressure = not self.config.kind.is_live
        self._queue: deque[AudioChunk] = deque()
        self._cv = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._backend: AudioBackend | None = None

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def open(self) -> "AudioStream":
        """Start the reader thread. Returns self, so it chains."""
        if self._thread is not None:
            return self
        self._health.record_open()
        self._set_state(StreamState.OPENING)
        self._thread = threading.Thread(
            target=self._run, name=f"astream:{self.config.label}", daemon=True
        )
        self._thread.start()
        return self

    def close(self) -> None:
        """Stop the reader thread and release the transport. Idempotent."""
        self._stop.set()
        with self._cv:
            self._cv.notify_all()  # wake a producer waiting for queue room
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive():
            thread.join(timeout=_POLL_S * 4 + 1.0)
            if thread.is_alive():  # pragma: no cover - only on a wedged backend
                log.warning("reader thread for %s did not stop", self.config.label)
        backend, self._backend = self._backend, None
        if backend is not None:
            _safe_close(backend, self.config.label)
        if not self._state.is_terminal:
            self._set_state(StreamState.CLOSED)
        else:
            with self._cv:
                self._cv.notify_all()

    def __enter__(self) -> "AudioStream":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # consumption
    # ------------------------------------------------------------------
    def read(self, timeout: float | None = None) -> AudioChunk | None:
        """Next chunk, or ``None`` on timeout or when the stream is finished.

        Never raises for transport problems — a dead source ends the stream, it
        does not blow up the consumer's loop.
        """
        if self._thread is None and not self._state.is_terminal:
            self.open()
        with self._cv:
            while True:
                if self._queue:
                    chunk = self._queue.popleft()
                    self._cv.notify_all()  # room again, for a waiting producer
                    return chunk
                if self._state.is_terminal:
                    return None
                if not self._cv.wait(timeout=timeout):
                    return None

    def __iter__(self) -> Iterator[AudioChunk]:
        """Yield chunks until EOF, failure, or ``close()``."""
        self.open()
        while True:
            chunk = self.read(timeout=None)
            if chunk is None:
                return
            yield chunk

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    @property
    def state(self) -> StreamState:
        return self._state

    @property
    def is_open(self) -> bool:
        return self._thread is not None and not self._state.is_terminal

    @property
    def health(self) -> StreamHealth:
        """A detached snapshot — safe to read while the stream runs."""
        return self._health.snapshot()

    @property
    def live_health(self) -> StreamHealth:
        """The mutable health object itself (used by the manager's roll-up)."""
        return self._health

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    @property
    def name(self) -> str:
        return self.config.label

    @property
    def pending(self) -> int:
        """Chunks queued for the consumer right now."""
        with self._cv:
            return len(self._queue)

    def __repr__(self) -> str:
        return (
            f"AudioStream({describe(self.config.source)!r}, {self.config.sample_rate}Hz, "
            f"chunk={self.config.chunk_ms}ms, state={self._state})"
        )

    # ------------------------------------------------------------------
    # reader thread
    # ------------------------------------------------------------------
    def _run(self) -> None:
        attempt = 0
        try:
            while not self._stop.is_set():
                backend = self._open_backend()
                if backend is None:
                    if self._state.is_terminal:
                        return  # the source was empty: finished, not failed
                    attempt += 1
                    if not self._retry_allowed(attempt):
                        self._finish(StreamState.FAILED)
                        return
                    self._health.record_reconnect()
                    if not self._backoff(attempt):
                        break
                    continue

                self._backend = backend
                self._health.record_connected()
                self._set_state(StreamState.STREAMING)
                samples_before = self._health.samples_read

                try:
                    reached_eof = self._read_loop(backend)
                except SourceError as exc:
                    log.warning("%s: %s", self.config.label, exc)
                    self._health.record_error(exc)
                    reached_eof = False
                except Exception as exc:  # pragma: no cover - defensive
                    log.exception("%s: unexpected transport error", self.config.label)
                    self._health.record_error(exc)
                    reached_eof = False
                finally:
                    _safe_close(backend, self.config.label)
                    self._backend = None

                if self._stop.is_set():
                    break

                produced = self._health.samples_read - samples_before
                if produced:
                    # Recovery means audio, not merely a successful open: a
                    # source that connects and dies without delivering
                    # anything must still run out of attempts.
                    attempt = 0

                if reached_eof:
                    if self.config.loop and produced > 0:
                        # A wrap is a discontinuity, not a seam: the partial
                        # window is dropped and the next chunk says so. A pass
                        # that yielded nothing is not looped over again — that
                        # would be a hot spin on an empty source.
                        self._on_break(reanchor=False)
                        continue
                    if self.config.loop:
                        log.info("%s: nothing left to loop over", self.config.label)
                    for chunk in self._reframer.flush():
                        self._offer(chunk)
                    self._finish(StreamState.EOF)
                    return

                attempt += 1
                if not self._retry_allowed(attempt):
                    self._finish(StreamState.FAILED)
                    return
                self._set_state(StreamState.RECONNECTING)
                self._health.record_reconnect()
                self._on_break(reanchor=True)
                if not self._backoff(attempt):
                    break
        finally:
            if not self._state.is_terminal:
                self._finish(StreamState.CLOSED)

    def _open_backend(self) -> AudioBackend | None:
        self._set_state(StreamState.OPENING)
        try:
            backend = resolve_backend(self.config)
            backend.open()
            return backend
        except AudioEOF:
            # A source that is empty on open has still *finished*, not failed.
            log.debug("%s: source empty at open", self.config.label)
            self._finish(StreamState.EOF)
            return None
        except Exception as exc:
            log.warning("%s: cannot open source: %s", self.config.label, exc)
            self._health.record_error(exc)
            return None

    def _read_loop(self, backend: AudioBackend) -> bool:
        """Pump blocks until EOF (returns True) or a transport error (raises)."""
        cfg = self.config
        poll = min(_POLL_S, cfg.read_timeout)
        last_data = self._clock.monotonic()

        while not self._stop.is_set():
            try:
                block = backend.read(poll)
            except AudioEOF:
                return True

            if block is None:
                if self._clock.monotonic() - last_data >= cfg.read_timeout:
                    raise SourceError(f"no audio for {cfg.read_timeout}s")
                continue

            last_data = self._clock.monotonic()
            data = ensure_format(ensure_layout(block.data, cfg.channels), cfg.format)
            n = int(data.shape[0])
            if n == 0:
                continue

            self._health.record_block(
                n, block.monotonic_ts, contiguous=not block.discontinuity
            )
            if block.discontinuity:
                self._on_break(reanchor=True)
            if self._pacer is not None:
                self._pacer.wait_for(n)

            for chunk in self._reframer.push(data, block.monotonic_ts):
                self._offer(chunk)
        return False

    def _on_break(self, *, reanchor: bool) -> None:
        """Common handling for every kind of break in the audio."""
        lost = self._reframer.mark_discontinuity(reanchor=reanchor)
        if lost:
            self._health.record_samples_dropped(lost)
        if self._pacer is not None:
            self._pacer.reset()
        if self._vad is not None:
            self._vad.reset()

    def _offer(self, chunk: AudioChunk) -> None:
        """Hand a finished chunk to the consumer.

        Under load the two source kinds want opposite things. A **live** source
        drops its oldest chunk: history is worth less than liveness, and the
        transport must never block on a slow consumer. A **finite** source
        waits instead — a file is not going anywhere, and silently losing part
        of a recording would corrupt a batch transcript.
        """
        if self._vad is not None and not self._vad.should_emit(chunk):
            self._health.record_gated()
            return

        self._health.record_chunk(chunk)
        hop_ms = self.config.hop_samples * 1000.0 / self.config.sample_rate
        with self._cv:
            while len(self._queue) >= self.config.queue_size:
                if self._backpressure:
                    if self._stop.is_set():
                        return
                    self._cv.wait(timeout=_POLL_S)
                    continue
                dropped = self._queue.popleft()
                self._health.record_chunk_dropped(self.config.hop_samples, gap_ms=hop_ms)
                log.debug(
                    "%s: consumer too slow, dropped chunk %d",
                    self.config.label,
                    dropped.sequence,
                )
                # The hole is now in front of whatever the consumer reads next.
                if self._queue:
                    self._queue[0] = _flag_gap(self._queue[0], hop_ms)
                else:
                    chunk = _flag_gap(chunk, hop_ms)
            self._queue.append(chunk)
            self._cv.notify()

    def _retry_allowed(self, attempt: int) -> bool:
        if self._stop.is_set() or not self.config.reconnect:
            return False
        limit = self.config.max_reconnect_attempts
        return limit == 0 or attempt <= limit

    def _backoff(self, attempt: int) -> bool:
        """Sleep before the next attempt; False if we were asked to stop."""
        delay = min(
            self.config.reconnect_delay * (2 ** max(0, attempt - 1)),
            self.config.max_reconnect_delay,
        )
        log.info("%s: reconnecting in %.1fs", self.config.label, delay)
        deadline = self._clock.monotonic() + delay
        while not self._stop.is_set():
            remaining = deadline - self._clock.monotonic()
            if remaining <= 0:
                return True
            self._clock.sleep(min(remaining, _POLL_S))
        return False

    def _set_state(self, state: StreamState) -> None:
        self._state = state
        self._health.record_state(state)
        with self._cv:
            self._cv.notify_all()

    def _finish(self, state: StreamState) -> None:
        log.debug("%s: %s", self.config.label, state)
        self._set_state(state)


def _flag_gap(chunk: AudioChunk, gap_ms: float) -> AudioChunk:
    return dataclasses.replace(
        chunk, discontinuity=True, gap_ms=chunk.gap_ms + gap_ms
    )


def _safe_close(backend: AudioBackend, label: str) -> None:
    try:
        backend.close()
    except Exception:  # pragma: no cover - a backend must not break teardown
        log.exception("%s: error closing backend", label)
