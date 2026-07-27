"""Core data contracts for :mod:`astream`.

Everything in this module is the *frozen* part of the package: two downstream
products code against these shapes, so their semantics are documented here in
full rather than being implied by the implementation.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

__all__ = [
    "AstreamError",
    "AudioChunk",
    "AudioEOF",
    "ConfigError",
    "SourceError",
    "SourceKind",
    "StreamState",
]


class StreamState(str, enum.Enum):
    """Lifecycle states of an :class:`~astream.stream.AudioStream`.

    ``IDLE -> OPENING -> STREAMING`` then, from ``STREAMING``:

    * ``RECONNECTING -> OPENING`` — live source errored and ``reconnect=True``
    * ``EOF``                     — finite source exhausted, ``loop=False``
    * ``OPENING``                 — finite source exhausted, ``loop=True``
    * ``FAILED``                  — ``reconnect=False`` or attempts exhausted
    * ``CLOSED``                  — ``close()`` / context exit

    The EOF-vs-error branch is load bearing: EOF means *done* (iteration ends
    cleanly even with ``reconnect=True``), an error means *interrupted*.
    """

    IDLE = "idle"
    OPENING = "opening"
    STREAMING = "streaming"
    RECONNECTING = "reconnecting"
    EOF = "eof"
    FAILED = "failed"
    CLOSED = "closed"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value

    @property
    def is_terminal(self) -> bool:
        """True when no further chunks can ever arrive."""
        return self in (StreamState.EOF, StreamState.FAILED, StreamState.CLOSED)


class SourceKind(str, enum.Enum):
    """What kind of thing a source string/int refers to."""

    FILE = "file"
    RTSP = "rtsp"
    MIC = "mic"
    MOCK = "mock"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value

    @property
    def is_live(self) -> bool:
        """Live sources are paced by an external clock and can drop/reconnect."""
        return self in (SourceKind.RTSP, SourceKind.MIC)


class AstreamError(Exception):
    """Base class for every error raised by this package."""


class SourceError(AstreamError):
    """The transport failed: connection lost, device gone, decode error.

    Reconnectable — this is the branch that leads to ``RECONNECTING``.
    """


class AudioEOF(AstreamError):
    """The source is exhausted.

    *Not* an error and *never* reconnectable: a file that ends has finished its
    job. Raised by backends, converted by :class:`~astream.stream.AudioStream`
    into a clean end of iteration (or a loop wrap when ``loop=True``).
    """


class ConfigError(AstreamError, ValueError):
    """Invalid configuration; raised eagerly from the constructor."""


@dataclass(frozen=True, slots=True)
class AudioChunk:
    """One window of canonical PCM — the unit every consumer receives.

    Attributes:
        samples: ``numpy`` array. Mono is shape ``(n,)``; multi-channel is
            ``(n, channels)``. dtype is ``float32`` in ``[-1.0, 1.0]`` by
            default (``int16`` when the stream was configured that way).
        sample_rate: Canonical rate of ``samples``, e.g. ``16000``.
        channels: Number of channels in ``samples``.
        sample_index: Index of ``samples[0]`` on the stream's emission
            timeline. Starts at 0, is monotonic, never resets across
            reconnects, and advances by *exactly* ``hop_samples`` between
            consecutive chunks — including across a gap. Audio lost in a gap
            never occupies indices; it is reported by ``gap_ms`` instead.
        t_start_wall: Unix epoch seconds of ``samples[0]``.
        t_start_monotonic: ``time.monotonic()``-domain seconds of ``samples[0]``.
        discontinuity: True on exactly one chunk after any break in the audio
            (reconnect, dropped data, queue overflow, ``loop=True`` wrap). It is
            *not* set on the first chunk of a stream — ``sequence == 0`` already
            says that.
        gap_ms: Estimated audio missing immediately before this chunk. 0.0 in
            normal flow. Non-zero only where ``discontinuity`` is True.
        sequence: Chunk counter since ``open()``; never resets on reconnect.
        source: Stream name, for demultiplexing in callbacks.
        partial: True only on the zero-padded tail chunk emitted at a clean EOF.
        valid_samples: Count of real (non-padding) samples. Equals
            ``n_samples`` on every chunk except an EOF tail, so consumers that
            ignore this field remain correct in the streaming case.

    Timeline invariants (the ones tests assert and consumers may rely on):

    * ``sample_index`` deltas are exactly ``hop_samples``, always.
    * ``t_start_*`` are the *real* clock times of ``samples[0]``. In gap-free
      flow they track ``sample_index / sample_rate`` exactly; after a gap they
      jump ahead by ``gap_ms``. The two coordinates disagreeing *is* the gap.
    * Overlap shares samples but never duplicates timeline: reassembling audio
      means concatenating the first ``hop_samples`` of each chunk.
    """

    samples: "np.ndarray"
    sample_rate: int
    channels: int
    sample_index: int
    t_start_wall: float
    t_start_monotonic: float
    discontinuity: bool
    gap_ms: float = 0.0
    sequence: int = 0
    source: str = ""
    partial: bool = False
    valid_samples: int = -1

    def __post_init__(self) -> None:
        if self.valid_samples < 0:
            object.__setattr__(self, "valid_samples", int(self.samples.shape[0]))

    @property
    def n_samples(self) -> int:
        """Frames in ``samples`` (per channel)."""
        return int(self.samples.shape[0])

    @property
    def duration_s(self) -> float:
        """Wall duration of the whole window, padding included."""
        return self.n_samples / self.sample_rate

    @property
    def valid_duration_s(self) -> float:
        """Wall duration of the real audio only (differs on an EOF tail)."""
        return self.valid_samples / self.sample_rate

    @property
    def t_end_wall(self) -> float:
        return self.t_start_wall + self.duration_s

    @property
    def t_end_monotonic(self) -> float:
        return self.t_start_monotonic + self.duration_s

    @property
    def valid(self) -> "np.ndarray":
        """View of ``samples`` with EOF padding removed."""
        if self.valid_samples == self.n_samples:
            return self.samples
        return self.samples[: self.valid_samples]

    def __len__(self) -> int:
        return self.n_samples

    def __repr__(self) -> str:
        flags = "".join(
            (
                "D" if self.discontinuity else "-",
                "P" if self.partial else "-",
            )
        )
        return (
            f"AudioChunk(seq={self.sequence}, idx={self.sample_index}, "
            f"n={self.n_samples}, {self.sample_rate}Hz x{self.channels}, "
            f"flags={flags}, gap={self.gap_ms:.1f}ms, source={self.source!r})"
        )
