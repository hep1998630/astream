"""Scripted in-memory backend — the analog of ``vstream``'s mock capture.

No hardware, no network, no GStreamer: a list of steps describing what the
transport does, including the things that are hard to provoke on purpose in
real life (a mid-stream drop, a stalled device, a gap of a known duration,
EOF). Everything above the backend seam — lifecycle, reconnection,
EOF branching, windowing, timestamps, health, concurrency — is exercised
through this.

    stream = AudioStream(
        "mock://tone",
        backend=lambda cfg: MockBackend(cfg, script=[Tone(1.0), Fail(), Tone(1.0), End()]),
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Sequence, Union

import numpy as np

from ..clock import Clock, ManualClock, SystemClock
from ..config import StreamConfig
from ..convert import ensure_format, ensure_layout
from ..types import AudioEOF, SourceError
from .base import AudioBackend, RawBlock

__all__ = [
    "End",
    "Fail",
    "Gap",
    "MockBackend",
    "Samples",
    "Silence",
    "Stall",
    "Step",
    "Tone",
]

log = logging.getLogger("astream.backends.mock")


@dataclass
class Tone:
    """Emit ``seconds`` of a continuous-phase sine."""

    seconds: float
    frequency: float = 440.0
    amplitude: float = 0.5


@dataclass
class Silence:
    """Emit ``seconds`` of digital silence."""

    seconds: float


@dataclass
class Samples:
    """Emit an exact array — the fixture for 'no loss, no duplication' tests."""

    data: np.ndarray


@dataclass
class Gap:
    """Lose ``seconds`` of audio: the clock jumps, the next block is flagged."""

    seconds: float


@dataclass
class Stall:
    """Produce nothing for ``count`` reads, so ``read()`` hits its timeout."""

    count: int = 1


@dataclass
class Fail:
    """Break the transport — a reconnectable :class:`SourceError`."""

    message: str = "mock source failed"


@dataclass
class End:
    """Reach the end of the source — a clean, non-reconnectable EOF."""


Step = Union[Tone, Silence, Samples, Gap, Stall, Fail, End]

_DEFAULT_SCRIPT: tuple[Step, ...] = (Tone(10.0), End())


class MockBackend(AudioBackend):
    """Replays a script of :class:`Step` s as if it were a transport.

    Args:
        config: the stream configuration (rate, channels, format).
        script: steps to replay. Consumed *across* re-opens, so
            ``[Tone(1), Fail(), Tone(1), End()]`` means "a second of audio,
            drop, a second more after the reconnect, then finish".
        block_ms: size of each delivered block. Deliberately independent of
            ``chunk_ms`` — the reframer must cope with any block size.
        clock: shared with the stream under test. With a
            :class:`~astream.clock.ManualClock` the mock advances time as it
            produces audio, so a simulated hour costs milliseconds.
    """

    def __init__(
        self,
        config: StreamConfig,
        script: Sequence[Step] | Iterable[Step] | None = None,
        *,
        block_ms: float = 20.0,
        clock: Clock | None = None,
        clock_skew: float = 1.0,
        open_error: Exception | None = None,
        max_opens: int | None = None,
    ) -> None:
        super().__init__(config)
        self._script: list[Step] = list(script) if script is not None else list(_DEFAULT_SCRIPT)
        self._block_ms = block_ms
        self._clock = clock or SystemClock()
        self._clock_skew = clock_skew
        self._open_error = open_error
        self._max_opens = max_opens

        self._pos = 0
        self._remaining: np.ndarray | None = None  # audio left in the current step
        self._stall_left = 0
        self._phase = 0  # sample counter, so tone phase survives block boundaries
        self._pending_discontinuity = False
        self._media_mono = 0.0
        self._open = False
        self.open_count = 0

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def open(self) -> None:
        if self._max_opens is not None and self.open_count >= self._max_opens:
            raise SourceError(f"mock source refused open #{self.open_count + 1}")
        if self._open_error is not None:
            raise self._open_error
        self.open_count += 1
        self._open = True
        self._remaining = None
        if self.open_count == 1:
            self._media_mono = self._clock.monotonic()
        else:
            # A re-open resumes where the audio was interrupted; the stream is
            # what decides that this counts as a discontinuity.
            self._media_mono = self._clock.monotonic()
        log.debug("mock backend opened (#%d) for %s", self.open_count, self.config.label)

    def close(self) -> None:
        self._open = False

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def read(self, timeout: float) -> RawBlock | None:
        if not self._open:
            raise SourceError("read() on a closed mock backend")

        while True:
            if self._remaining is not None and self._remaining.shape[0]:
                return self._emit_block()

            if self._stall_left > 0:
                self._stall_left -= 1
                # A real backend blocks for the timeout it was given; a manual
                # clock turns that into an instant jump, a system clock into a
                # genuine wait, and either way capture time moves on.
                self._media_mono += timeout
                self._clock.sleep(timeout)
                return None

            if self._pos >= len(self._script):
                raise AudioEOF("mock script exhausted")

            step = self._script[self._pos]
            self._pos += 1

            if isinstance(step, (Tone, Silence, Samples)):
                self._remaining = self._materialize(step)
            elif isinstance(step, Gap):
                self._advance(step.seconds)
                self._pending_discontinuity = True
            elif isinstance(step, Stall):
                self._stall_left = max(0, step.count)
            elif isinstance(step, Fail):
                raise SourceError(step.message)
            elif isinstance(step, End):
                raise AudioEOF("mock source reached end")
            else:  # pragma: no cover - defensive
                raise SourceError(f"unknown mock step: {step!r}")

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _emit_block(self) -> RawBlock:
        assert self._remaining is not None
        n = max(1, int(round(self._block_ms * self.config.sample_rate / 1000.0)))
        block = self._remaining[:n]
        self._remaining = self._remaining[n:]

        ts = self._media_mono
        # clock_skew > 1 means the device takes longer than nominal to produce
        # its samples — a slow capture clock, which is what drift measures.
        block_seconds = block.shape[0] / self.config.sample_rate * self._clock_skew
        self._advance(block_seconds)

        discontinuity = self._pending_discontinuity
        self._pending_discontinuity = False
        return RawBlock(data=block, monotonic_ts=ts, discontinuity=discontinuity)

    def _advance(self, seconds: float) -> None:
        """Move simulated capture time, and the shared clock if it is manual."""
        self._media_mono += seconds
        if isinstance(self._clock, ManualClock):
            self._clock.advance(seconds)

    def _materialize(self, step: Tone | Silence | Samples) -> np.ndarray:
        cfg = self.config
        if isinstance(step, Samples):
            data = ensure_layout(np.asarray(step.data), cfg.channels)
            return ensure_format(data, cfg.format)

        n = int(round(step.seconds * cfg.sample_rate))
        if isinstance(step, Silence):
            mono = np.zeros(n, dtype=np.float32)
        else:
            idx = np.arange(self._phase, self._phase + n, dtype=np.float64)
            mono = (
                step.amplitude * np.sin(2 * np.pi * step.frequency * idx / cfg.sample_rate)
            ).astype(np.float32)
            self._phase += n

        if cfg.channels > 1:
            mono = np.repeat(mono[:, None], cfg.channels, axis=1)
        return ensure_format(mono, cfg.format)
