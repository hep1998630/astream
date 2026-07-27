"""Optional voice-activity gate — off by default.

This is the one seam that sits right on the boundary, so it is kept
deliberately dumb: a protocol, plus an energy-threshold reference
implementation in pure ``numpy``. No model, no ML import, no new dependency —
anything smarter (silero, webrtcvad) satisfies the same protocol from the
speech layer above ``astream``, where it belongs.

Gating changes *what is emitted*, never the timeline: suppressed chunks are
counted as ``chunks_gated`` (a deliberate choice, not transport loss), they do
not mark the next chunk discontinuous, and ``sample_index`` keeps counting, so
a gated stream stays time-accurate.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import numpy as np

from .convert import int16_to_float32
from .types import AudioChunk

__all__ = ["EnergyVAD", "VADGate"]


@runtime_checkable
class VADGate(Protocol):
    """Decides whether a chunk is worth emitting."""

    def should_emit(self, chunk: AudioChunk) -> bool:
        """Return True to deliver ``chunk`` to the consumer."""

    def reset(self) -> None:
        """Forget accumulated state (called on reconnects and loop wraps)."""


class EnergyVAD:
    """RMS-threshold gate with hangover.

    Args:
        threshold_db: dBFS below which a window counts as silence. -45 dBFS is
            a conservative default: it passes quiet speech and stops only
            near-silence, because for a keyword-spotting consumer a false
            negative is far more expensive than a wasted chunk.
        hangover_ms: keep passing audio for this long after the last voiced
            window, so a word's trailing consonants and short pauses inside
            speech are not clipped out.

    This is an *energy* gate, not a speech detector: sustained noise passes it.
    That is the intended trade — it is here to drop dead air cheaply, not to
    decide what speech is.
    """

    def __init__(self, *, threshold_db: float = -45.0, hangover_ms: float = 300.0) -> None:
        self.threshold_db = threshold_db
        self.hangover_ms = hangover_ms
        self._last_voice_monotonic: float | None = None

    def reset(self) -> None:
        self._last_voice_monotonic = None

    @staticmethod
    def rms_dbfs(samples: np.ndarray) -> float:
        """RMS of ``samples`` in dBFS; ``-inf`` for digital silence."""
        if samples.size == 0:
            return -math.inf
        data = int16_to_float32(samples) if samples.dtype == np.int16 else samples
        rms = float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))
        if rms <= 0.0:
            return -math.inf
        return 20.0 * math.log10(rms)

    def should_emit(self, chunk: AudioChunk) -> bool:
        level = self.rms_dbfs(chunk.valid)
        if level >= self.threshold_db:
            self._last_voice_monotonic = chunk.t_end_monotonic
            return True
        if self._last_voice_monotonic is None:
            return False
        elapsed_ms = (chunk.t_start_monotonic - self._last_voice_monotonic) * 1000.0
        return elapsed_ms < self.hangover_ms
