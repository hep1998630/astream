"""Health and metrics — structured (``to_dict()``) and printable.

These are plain data objects. They do no I/O and know nothing about any metrics
system; exporting them is the application's job, above the transport boundary.

Audio-specific additions over the video sibling's health: the *measured* sample
rate, clock drift in ppm, and gap accounting.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .types import AudioChunk, StreamState

__all__ = ["AggregateStreamHealth", "StreamHealth"]

#: Trailing window the measured rate is averaged over. Long enough to swallow
#: transport jitter (a decoder handing over two buffers back to back), short
#: enough to follow a real rate change within a couple of seconds.
_RATE_WINDOW_S = 2.0

#: Below this the window is too short to divide by: a hundred microseconds
#: between two blocks says nothing about the capture clock.
_RATE_MIN_SPAN_S = 0.25


@dataclass
class StreamHealth:
    """Live counters for one stream. Mutated by the stream, read by anyone.

    Reads should go through :meth:`snapshot` (which :attr:`AudioStream.health`
    does) — the counters are updated from the reader thread.
    """

    name: str = ""
    source: str = ""
    state: StreamState = StreamState.IDLE

    # counters
    samples_read: int = 0
    samples_dropped: int = 0
    chunks_emitted: int = 0
    chunks_dropped: int = 0
    chunks_gated: int = 0
    reconnect_count: int = 0
    error_count: int = 0
    gap_count: int = 0
    total_gap_ms: float = 0.0

    # timing (wall clock, seconds since epoch)
    opened_at: float | None = None
    connected_at: float | None = None
    last_chunk_at: float | None = None

    # audio-specific
    nominal_sample_rate: int = 0
    measured_sample_rate: float = 0.0
    clock_paced: bool = False

    last_error: str | None = None
    last_error_at: float | None = None

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _opened_monotonic: float | None = field(default=None, repr=False, compare=False)

    # measured-rate window: an anchor timestamp plus the blocks that landed
    # after it, and their running sample total.
    _rate_anchor: float | None = field(default=None, repr=False, compare=False)
    _rate_blocks: deque[tuple[float, int]] = field(
        default_factory=deque, repr=False, compare=False
    )
    _rate_samples: int = field(default=0, repr=False, compare=False)

    # ------------------------------------------------------------------
    # derived
    # ------------------------------------------------------------------
    @property
    def uptime_s(self) -> float:
        """Seconds since ``open()``. 0.0 before the stream is opened."""
        if self._opened_monotonic is None:
            return 0.0
        return max(0.0, time.monotonic() - self._opened_monotonic)

    @property
    def drift_ppm(self) -> float:
        """Deviation of the measured rate from nominal, in parts per million.

        Only meaningful for clock-paced sources (live devices, or files with
        ``realtime=True``). For a file read at full speed the measured rate is
        decode throughput, so this reports 0.0 rather than a nonsense number.
        """
        if not self.clock_paced or not self.nominal_sample_rate or not self.measured_sample_rate:
            return 0.0
        return (self.measured_sample_rate / self.nominal_sample_rate - 1.0) * 1e6

    # ------------------------------------------------------------------
    # recording (called by AudioStream)
    # ------------------------------------------------------------------
    def record_open(self, *, wall: float | None = None, monotonic: float | None = None) -> None:
        with self._lock:
            self.opened_at = time.time() if wall is None else wall
            self._opened_monotonic = time.monotonic() if monotonic is None else monotonic

    def record_connected(self, *, wall: float | None = None) -> None:
        with self._lock:
            self.connected_at = time.time() if wall is None else wall

    def record_state(self, state: StreamState) -> None:
        with self._lock:
            self.state = state

    def record_block(self, n_samples: int, monotonic_ts: float, *, contiguous: bool = True) -> None:
        """Account for raw samples off the transport.

        Rate is measured from *received* samples, never from emitted chunks:
        with overlap, chunks share samples and would double count. Intervals
        that span a gap are skipped so a reconnect can't be mistaken for drift.

        The estimate is samples over elapsed time across a trailing window, not
        an average of per-block rates. Blocks do not arrive on a metronome — a
        decoder routinely hands over two of them microseconds apart and then
        stays quiet for twice as long — and ``n / dt`` is unbounded above while
        it can only halve below, so averaging those ratios biases the rate
        upwards without limit. Summing first is immune to how the same samples
        were parcelled up.
        """
        with self._lock:
            self.samples_read += n_samples
            if self._rate_anchor is None or not contiguous:
                self._reset_rate_window(monotonic_ts)
                return

            self._rate_blocks.append((monotonic_ts, n_samples))
            self._rate_samples += n_samples
            # Retire whatever has aged out, moving the anchor up with it. The
            # block just appended can never be dropped, so the window keeps at
            # least one interval.
            while monotonic_ts - self._rate_blocks[0][0] >= _RATE_WINDOW_S:
                ts, n = self._rate_blocks.popleft()
                self._rate_anchor = ts
                self._rate_samples -= n

            span = monotonic_ts - self._rate_anchor
            if span >= _RATE_MIN_SPAN_S:
                self.measured_sample_rate = self._rate_samples / span

    def _reset_rate_window(self, monotonic_ts: float) -> None:
        """Start measuring again from ``monotonic_ts`` (caller holds the lock).

        The last measured rate is kept: a gap invalidates the interval that
        spans it, not what the clock was doing before it.
        """
        self._rate_anchor = monotonic_ts
        self._rate_blocks.clear()
        self._rate_samples = 0

    def record_chunk(self, chunk: AudioChunk) -> None:
        with self._lock:
            self.chunks_emitted += 1
            self.last_chunk_at = time.time()
            if chunk.discontinuity:
                self.gap_count += 1
                self.total_gap_ms += chunk.gap_ms

    def record_chunk_dropped(self, n_samples: int, *, gap_ms: float = 0.0) -> None:
        """A chunk was discarded to keep the queue bounded (never blocks).

        A drop is also a gap event: the consumer's audio has a hole in it, and
        it is counted here rather than on the flagged chunk (which was already
        recorded) so each event is counted exactly once.
        """
        with self._lock:
            self.chunks_dropped += 1
            self.samples_dropped += n_samples
            self.gap_count += 1
            self.total_gap_ms += gap_ms

    def record_samples_dropped(self, n_samples: int) -> None:
        """Samples thrown away without ever becoming a chunk (partial window)."""
        with self._lock:
            self.samples_dropped += n_samples

    def record_gated(self) -> None:
        """A chunk was suppressed by the VAD gate — a choice, not a loss."""
        with self._lock:
            self.chunks_gated += 1

    def record_reconnect(self) -> None:
        with self._lock:
            self.reconnect_count += 1
            self._rate_anchor = None
            self._rate_blocks.clear()
            self._rate_samples = 0

    def record_error(self, exc: BaseException | str) -> None:
        with self._lock:
            self.error_count += 1
            self.last_error = str(exc) or exc.__class__.__name__
            self.last_error_at = time.time()

    # ------------------------------------------------------------------
    # export
    # ------------------------------------------------------------------
    def snapshot(self) -> "StreamHealth":
        """A consistent, detached copy — safe to read while the stream runs."""
        with self._lock:
            clone = copy.copy(self)
            # copy.copy leaves the window deque shared with the live object,
            # which the reader thread keeps mutating.
            clone._rate_blocks = deque(self._rate_blocks)
        clone._lock = threading.Lock()
        return clone

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "source": self.source,
                "state": self.state.value,
                "samples_read": self.samples_read,
                "samples_dropped": self.samples_dropped,
                "chunks_emitted": self.chunks_emitted,
                "chunks_dropped": self.chunks_dropped,
                "chunks_gated": self.chunks_gated,
                "reconnect_count": self.reconnect_count,
                "error_count": self.error_count,
                "gap_count": self.gap_count,
                "total_gap_ms": round(self.total_gap_ms, 3),
                "opened_at": self.opened_at,
                "connected_at": self.connected_at,
                "last_chunk_at": self.last_chunk_at,
                "uptime_s": round(self.uptime_s, 3),
                "nominal_sample_rate": self.nominal_sample_rate,
                "measured_sample_rate": round(self.measured_sample_rate, 3),
                "clock_paced": self.clock_paced,
                "drift_ppm": round(self.drift_ppm, 1),
                "last_error": self.last_error,
                "last_error_at": self.last_error_at,
            }

    def __str__(self) -> str:
        parts = [
            f"{self.name or self.source} [{self.state}]",
            f"{self.chunks_emitted} chunks",
            f"{self.samples_read} samples",
        ]
        if self.clock_paced and self.measured_sample_rate:
            parts.append(f"{self.measured_sample_rate:.0f} Hz ({self.drift_ppm:+.0f} ppm)")
        if self.gap_count:
            parts.append(f"{self.gap_count} gaps / {self.total_gap_ms:.0f} ms")
        if self.chunks_dropped:
            parts.append(f"{self.chunks_dropped} dropped")
        if self.chunks_gated:
            parts.append(f"{self.chunks_gated} gated")
        if self.reconnect_count:
            parts.append(f"{self.reconnect_count} reconnects")
        if self.error_count:
            parts.append(f"{self.error_count} errors ({self.last_error})")
        return ", ".join(parts)


@dataclass
class AggregateStreamHealth:
    """Roll-up across the streams held by a :class:`~astream.manager.StreamManager`."""

    streams: dict[str, StreamHealth] = field(default_factory=dict)
    queue_drops: int = 0

    @property
    def stream_count(self) -> int:
        return len(self.streams)

    @property
    def streaming(self) -> int:
        return sum(1 for h in self.streams.values() if h.state is StreamState.STREAMING)

    @property
    def failed(self) -> int:
        return sum(
            1
            for h in self.streams.values()
            if h.state in (StreamState.FAILED, StreamState.RECONNECTING)
        )

    def _total(self, attr: str) -> int | float:
        return sum(getattr(h, attr) for h in self.streams.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "stream_count": self.stream_count,
            "streaming": self.streaming,
            "failed": self.failed,
            "queue_drops": self.queue_drops,
            "totals": {
                "samples_read": self._total("samples_read"),
                "samples_dropped": self._total("samples_dropped"),
                "chunks_emitted": self._total("chunks_emitted"),
                "chunks_dropped": self._total("chunks_dropped"),
                "chunks_gated": self._total("chunks_gated"),
                "reconnect_count": self._total("reconnect_count"),
                "error_count": self._total("error_count"),
                "gap_count": self._total("gap_count"),
                "total_gap_ms": round(float(self._total("total_gap_ms")), 3),
            },
            "streams": {name: h.to_dict() for name, h in self.streams.items()},
        }

    def __str__(self) -> str:
        head = (
            f"{self.stream_count} streams "
            f"({self.streaming} streaming, {self.failed} down), "
            f"{self._total('chunks_emitted')} chunks, "
            f"{self._total('chunks_dropped') + self.queue_drops} dropped"
        )
        return "\n".join([head, *(f"  {h}" for h in self.streams.values())])
