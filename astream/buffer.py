"""Ring buffer with pre-roll.

The reason this is in the transport layer rather than above it: "give me the
five seconds *before* the keyword fired" is a question about the audio
timeline, and the timeline is what ``astream`` owns. A keyword spotter should
be able to answer it in one call::

    buf = AudioBuffer(seconds=10.0)
    for chunk in stream:
        buf.append(chunk)
        if spotter.fired(chunk.samples):
            evidence = buf.preroll(5.0)
"""

from __future__ import annotations

import logging
import math
import threading

import numpy as np

from .convert import dtype_for
from .types import AudioChunk, ConfigError

__all__ = ["AudioBuffer"]

log = logging.getLogger("astream.buffer")


class AudioBuffer:
    """Fixed-size ring of the most recent audio. Thread-safe.

    Fixed allocation, no reallocation, oldest audio overwritten. One lock
    guards it: the stream's reader thread writes while a consumer reads
    pre-roll on a trigger.
    """

    def __init__(
        self,
        seconds: float,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = "float32",
    ) -> None:
        if seconds <= 0:
            raise ConfigError(f"seconds must be > 0, got {seconds}")
        if sample_rate <= 0:
            raise ConfigError(f"sample_rate must be > 0, got {sample_rate}")
        if channels < 1:
            raise ConfigError(f"channels must be >= 1, got {channels}")

        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype_for(dtype)
        self._capacity = math.ceil(seconds * sample_rate)
        shape = (self._capacity,) if channels == 1 else (self._capacity, channels)
        self._buf = np.zeros(shape, dtype=self.dtype)

        self._lock = threading.Lock()
        self._pos = 0  # write cursor into the ring
        self._filled = 0  # samples currently held
        self._end = 0  # absolute index one past the newest sample
        self._started = False

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def capacity_samples(self) -> int:
        return self._capacity

    @property
    def capacity_seconds(self) -> float:
        return self._capacity / self.sample_rate

    @property
    def available_samples(self) -> int:
        with self._lock:
            return self._filled

    @property
    def newest_index(self) -> int:
        """Absolute sample index one past the newest sample held."""
        with self._lock:
            return self._end

    @property
    def oldest_index(self) -> int:
        with self._lock:
            return self._end - self._filled

    # ------------------------------------------------------------------
    # writing
    # ------------------------------------------------------------------
    def append(self, chunk: AudioChunk) -> None:
        """Add a chunk, using its ``sample_index`` to place it on the timeline.

        Overlap-aware: feeding overlapping chunks writes each sample exactly
        once, because the already-covered prefix is skipped rather than
        appended. A hole in the timeline (chunks dropped under load) is
        zero-filled, so pre-roll durations stay honest instead of silently
        splicing across a gap.

        EOF padding is not stored — only ``chunk.valid`` is written.
        """
        if chunk.sample_rate != self.sample_rate or chunk.channels != self.channels:
            raise ConfigError(
                f"chunk is {chunk.sample_rate} Hz x{chunk.channels}, buffer is "
                f"{self.sample_rate} Hz x{self.channels}"
            )

        data = chunk.valid
        with self._lock:
            if not self._started:
                self._end = chunk.sample_index
                self._started = True

            end_of_chunk = chunk.sample_index + data.shape[0]
            if end_of_chunk <= self._end:
                return  # entirely audio we already hold (pure overlap)

            hole = chunk.sample_index - self._end
            if hole > 0:
                self._write_locked(
                    np.zeros(
                        (min(hole, self._capacity),) + self._buf.shape[1:], dtype=self.dtype
                    )
                )
                self._end += max(0, hole - self._capacity)

            skip = max(0, self._end - chunk.sample_index)
            self._write_locked(np.asarray(data[skip:], dtype=self.dtype))

    def write(self, samples: np.ndarray) -> None:
        """Append raw samples with no timeline bookkeeping."""
        data = np.asarray(samples, dtype=self.dtype)
        if data.ndim == 1 and self.channels > 1:
            data = data.reshape(-1, self.channels)
        with self._lock:
            self._started = True
            self._write_locked(data)

    def clear(self) -> None:
        with self._lock:
            self._pos = 0
            self._filled = 0
            self._end = 0
            self._started = False
            self._buf[...] = 0

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def preroll(self, seconds: float) -> np.ndarray:
        """The most recent ``seconds`` of audio (less, if that much isn't held)."""
        want = int(round(seconds * self.sample_rate))
        with self._lock:
            n = min(max(0, want), self._filled)
            return self._read_locked(n)

    def snapshot(self) -> np.ndarray:
        """Everything currently held, oldest first."""
        with self._lock:
            return self._read_locked(self._filled)

    def read_since(self, sample_index: int) -> tuple[np.ndarray, int]:
        """Audio from ``sample_index`` onward, clamped to what is still held.

        Returns the samples and the index they actually start at — which is
        later than requested when the audio has already been overwritten.
        """
        with self._lock:
            oldest = self._end - self._filled
            start = max(sample_index, oldest)
            n = max(0, self._end - start)
            return self._read_locked(n), start

    # ------------------------------------------------------------------
    # internals (call with the lock held)
    # ------------------------------------------------------------------
    def _write_locked(self, data: np.ndarray) -> None:
        n = data.shape[0]
        if n == 0:
            return
        if n >= self._capacity:
            data = data[-self._capacity :]
            n = self._capacity
            self._buf[...] = data
            self._pos = 0
        else:
            tail = self._capacity - self._pos
            if n <= tail:
                self._buf[self._pos : self._pos + n] = data
            else:
                self._buf[self._pos :] = data[:tail]
                self._buf[: n - tail] = data[tail:]
            self._pos = (self._pos + n) % self._capacity
        self._filled = min(self._capacity, self._filled + n)
        self._end += n

    def _read_locked(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0,) + self._buf.shape[1:], dtype=self.dtype)
        start = (self._pos - n) % self._capacity
        if start + n <= self._capacity:
            return np.array(self._buf[start : start + n], copy=True)
        head = self._capacity - start
        return np.concatenate((self._buf[start:], self._buf[: n - head]))
