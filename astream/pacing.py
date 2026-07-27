"""Wall-clock pacing for sources that decode faster than real time.

A file normally streams as fast as the consumer takes it (``realtime=False``) —
that is what makes batch ASR evaluation quick. ``realtime=True`` puts the same
file back on the wall clock so it exercises the streaming path (timeouts,
buffering, backpressure) exactly as a live feed would.
"""

from __future__ import annotations

from .clock import Clock, SystemClock

__all__ = ["RealtimePacer"]


class RealtimePacer:
    """Releases audio no faster than it would arrive from a live source."""

    def __init__(self, sample_rate: int, *, clock: Clock | None = None) -> None:
        self.sample_rate = sample_rate
        self._clock = clock or SystemClock()
        self._origin: float | None = None
        self._media_s = 0.0

    def reset(self) -> None:
        """Re-anchor, e.g. after a reconnect or a loop wrap."""
        self._origin = None
        self._media_s = 0.0

    def wait_for(self, n_samples: int) -> float:
        """Block until it is time to deliver ``n_samples``; returns seconds slept.

        Called *before* handing the block on, so the first block is never
        delayed and each subsequent one lands at its media time.
        """
        now = self._clock.monotonic()
        if self._origin is None:
            self._origin = now
        delay = (self._origin + self._media_s) - now
        self._media_s += n_samples / self.sample_rate
        if delay > 0:
            self._clock.sleep(delay)
            return delay
        return 0.0
