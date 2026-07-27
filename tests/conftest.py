"""Shared fixtures: deterministic signals and WAV files generated on the fly.

No binary fixtures live in git — every test signal is generated here, so a
failure points at a rule rather than at an opaque file.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from astream.clock import ManualClock
from astream.config import StreamConfig


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def config() -> StreamConfig:
    """A plain 16 kHz mono float32 config with 100 ms non-overlapping windows."""
    return StreamConfig(source="mock://tone", chunk_ms=100, backend="mock")


def ramp(n: int, start: int = 0) -> np.ndarray:
    """A strictly increasing float32 signal — every sample is self-identifying.

    A sine can't tell you whether sample 800 was duplicated or dropped; a ramp
    can, which is what makes it the right fixture for windowing tests.
    """
    return (np.arange(start, start + n, dtype=np.float64) / 1e6).astype(np.float32)


def tone(seconds: float, rate: int = 16000, freq: float = 440.0, amp: float = 0.5) -> np.ndarray:
    idx = np.arange(int(seconds * rate), dtype=np.float64)
    return (amp * np.sin(2 * np.pi * freq * idx / rate)).astype(np.float32)


def write_wav(
    path: Path,
    samples: np.ndarray,
    rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Write int16 WAV with the stdlib — no scipy, no soundfile."""
    data = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(data * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(channels)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(pcm.tobytes())
    return path


@pytest.fixture
def wav_factory(tmp_path: Path):
    """Make a WAV of a known tone and hand back its path."""

    def _make(
        name: str = "fixture.wav",
        seconds: float = 1.0,
        rate: int = 16000,
        channels: int = 1,
        freq: float = 440.0,
    ) -> Path:
        mono = tone(seconds, rate=rate, freq=freq)
        data = np.repeat(mono[:, None], channels, axis=1).reshape(-1) if channels > 1 else mono
        return write_wav(tmp_path / name, data, rate=rate, channels=channels)

    return _make
