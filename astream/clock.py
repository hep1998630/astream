"""Clock seam.

Everything time-dependent in this package (pacing, reconnect backoff,
timestamps, drift) reads the clock through here, so the unit suite can run a
minute of audio in milliseconds and still assert exact timing.
"""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable

__all__ = ["Clock", "ManualClock", "SystemClock"]


@runtime_checkable
class Clock(Protocol):
    """Wall time, monotonic time, and sleeping."""

    def time(self) -> float:
        """Seconds since the epoch."""

    def monotonic(self) -> float:
        """Seconds from an arbitrary origin, never going backwards."""

    def sleep(self, seconds: float) -> None:
        """Block for ``seconds`` (or simulate doing so)."""


class SystemClock:
    """The real clock. The default everywhere."""

    __slots__ = ()

    def time(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class ManualClock:
    """A clock that only moves when told to — or when something sleeps on it.

    Tests drive this: ``sleep()`` advances instantly, so reconnect backoff,
    ``realtime=True`` pacing and read timeouts are exercised for real without
    the suite taking as long as the audio it simulates.
    """

    __slots__ = ("_mono", "_wall")

    def __init__(self, *, wall: float = 1_700_000_000.0, monotonic: float = 1000.0) -> None:
        self._wall = wall
        self._mono = monotonic

    def time(self) -> float:
        return self._wall

    def monotonic(self) -> float:
        return self._mono

    def sleep(self, seconds: float) -> None:
        self.advance(seconds)

    def advance(self, seconds: float) -> None:
        """Move both clocks forward by ``seconds`` (negative is ignored)."""
        if seconds > 0:
            self._mono += seconds
            self._wall += seconds
