"""Windowing: continuous PCM in, fixed overlapping windows out.

Pure and deterministic — no threads, no clocks of its own beyond the injectable
``wall_fn``/``mono_fn``, no transport. This is where the timeline contract in
:class:`~astream.types.AudioChunk` is actually implemented, which is why it can
be tested exhaustively without a source.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np

from .config import StreamConfig
from .types import AudioChunk

__all__ = ["Reframer"]

log = logging.getLogger("astream.reframe")


class Reframer:
    """Accumulates PCM and emits ``chunk_samples`` windows every ``hop_samples``.

    The emission timeline is the contract:

    * chunk *n* has ``sample_index == n * hop_samples`` — always, including
      across gaps and reconnects, so consecutive deltas are never surprising;
    * timestamps are derived from an *anchor* (an index paired with the wall
      and monotonic time of that sample) plus sample arithmetic, so within an
      uninterrupted run they are sample-accurate rather than
      arrival-jitter-accurate;
    * a gap re-anchors, which is exactly how the wall clock ends up ahead of
      ``sample_index / sample_rate`` by the amount of lost audio.
    """

    def __init__(
        self,
        config: StreamConfig,
        *,
        wall_fn: Callable[[], float] = time.time,
        mono_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._wall_fn = wall_fn
        self._mono_fn = mono_fn

        self._chunk = config.chunk_samples
        self._hop = config.hop_samples
        self._overlap = config.overlap_samples

        self._pending: np.ndarray | None = None
        self._next_index = 0
        self._sequence = 0

        self._anchor_index = 0
        self._anchor_wall = 0.0
        self._anchor_mono = 0.0
        self._anchored = False
        self._needs_anchor = True

        self._pending_discontinuity = False
        self._pending_gap_ms = 0.0

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    @property
    def sequence(self) -> int:
        """Number of chunks emitted so far."""
        return self._sequence

    @property
    def next_index(self) -> int:
        """``sample_index`` the next emitted chunk will carry."""
        return self._next_index

    @property
    def pending_samples(self) -> int:
        """Samples held back waiting to fill the current window."""
        return 0 if self._pending is None else int(self._pending.shape[0])

    # ------------------------------------------------------------------
    # ingestion
    # ------------------------------------------------------------------
    def push(self, data: np.ndarray, monotonic_ts: float) -> list[AudioChunk]:
        """Feed canonical samples captured at ``monotonic_ts``; get whole windows.

        ``data`` must already be at the configured rate, channel count and
        dtype — normalization is the stream's job, not the reframer's.
        """
        if data.shape[0] == 0:
            return []

        if self._needs_anchor:
            self._anchor(monotonic_ts)

        if self._pending is None:
            self._pending = np.array(data, copy=True)
        else:
            self._pending = np.concatenate((self._pending, data))

        chunks: list[AudioChunk] = []
        while self._pending is not None and self._pending.shape[0] >= self._chunk:
            chunks.append(self._emit(self._pending[: self._chunk], partial_valid=None))
            self._pending = self._pending[self._hop :]
        return chunks

    def flush(self) -> list[AudioChunk]:
        """Emit the zero-padded tail window at a clean EOF.

        Only fires when the leftover actually contains audio nobody has seen:
        after a chunk is emitted, up to ``overlap_samples`` of already-delivered
        audio remains pending, and re-emitting only that would be a duplicate
        window carrying no new information.
        """
        pending = self.pending_samples
        threshold = self._overlap if self._sequence > 0 else 0
        if pending <= threshold:
            self._pending = None
            return []

        assert self._pending is not None
        pad_shape = (self._chunk - pending,) + self._pending.shape[1:]
        padded = np.concatenate(
            (self._pending, np.zeros(pad_shape, dtype=self._pending.dtype))
        )
        chunk = self._emit(padded, partial_valid=pending)
        self._pending = None
        return [chunk]

    def mark_discontinuity(self, *, extra_gap_ms: float = 0.0, reanchor: bool = True) -> int:
        """Record a break in the audio; returns samples lost from the partial window.

        The partially-filled window is **discarded** rather than padded: padding
        across a real gap would splice fabricated silence into the middle of
        real audio, which is worse than losing the fragment. Its duration is
        folded into the next chunk's ``gap_ms`` instead.

        Set ``reanchor=False`` for a break that does not consume wall time (a
        ``loop=True`` wrap), so the media timeline stays continuous.
        """
        lost = max(0, self.pending_samples - (self._overlap if self._sequence > 0 else 0))
        self._pending = None
        self._pending_discontinuity = True
        self._pending_gap_ms += extra_gap_ms + lost * 1000.0 / self.config.sample_rate
        if reanchor:
            self._needs_anchor = True
        return lost

    def reset(self) -> None:
        """Drop all state except the emission timeline (index and sequence).

        Used when a backend is re-opened: the consumer's chunk numbering and
        sample indices must survive a reconnect, the buffered audio must not.
        """
        self._pending = None
        self._needs_anchor = True

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _anchor(self, monotonic_ts: float) -> None:
        """Pin the timeline to a real clock reading at the current index."""
        if self._anchored:
            # Everything the old anchor still predicted, minus when the audio
            # actually resumed, is the gap — this is what makes the wall clock
            # and the sample index disagree by exactly the lost duration.
            expected = self._anchor_mono + (
                (self._next_index - self._anchor_index) / self.config.sample_rate
            )
            measured_gap_s = monotonic_ts - expected
            if measured_gap_s > 0:
                self._pending_gap_ms += measured_gap_s * 1000.0

        now_mono = self._mono_fn()
        self._anchor_index = self._next_index
        self._anchor_mono = monotonic_ts
        # Map the block's monotonic reading onto the wall clock *now*, so an
        # NTP step between runs is absorbed at the re-anchor rather than
        # accumulating.
        self._anchor_wall = self._wall_fn() - (now_mono - monotonic_ts)
        self._anchored = True
        self._needs_anchor = False

    def _emit(self, window: np.ndarray, *, partial_valid: int | None) -> AudioChunk:
        offset = (self._next_index - self._anchor_index) / self.config.sample_rate
        first = self._sequence == 0
        chunk = AudioChunk(
            # A copy, not a view: the chunk outlives the pending buffer and
            # must not keep it (or a slice of it) alive or aliased.
            samples=np.ascontiguousarray(np.array(window, copy=True)),
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            sample_index=self._next_index,
            t_start_wall=self._anchor_wall + offset,
            t_start_monotonic=self._anchor_mono + offset,
            # The first chunk of a stream had nothing before it to be
            # discontinuous with; sequence == 0 already conveys "we just started".
            discontinuity=self._pending_discontinuity and not first,
            gap_ms=0.0 if first else self._pending_gap_ms,
            sequence=self._sequence,
            source=self.config.label,
            partial=partial_valid is not None,
            valid_samples=self._chunk if partial_valid is None else partial_valid,
        )
        self._pending_discontinuity = False
        self._pending_gap_ms = 0.0
        self._sequence += 1
        self._next_index += self._hop
        return chunk
