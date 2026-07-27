"""The transport seam.

A backend does exactly one thing: hand over blocks of already-canonical PCM
(correct rate, channel count and format) and report EOF or failure. Everything
interesting — the lifecycle state machine, reconnection policy, EOF branching,
reframing, timestamps, health and drift — lives *above* this seam in
:mod:`astream.stream`, which is why the mock backend can exercise all of it
with no GStreamer, no hardware and no network.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..config import StreamConfig

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

__all__ = ["AudioBackend", "RawBlock"]


@dataclass(frozen=True, slots=True)
class RawBlock:
    """A block of PCM as it came off the transport, before windowing.

    Attributes:
        data: Canonical samples — the rate, channel count and dtype the
            :class:`StreamConfig` asked for. Shape follows the same rule as
            :class:`~astream.types.AudioChunk`: ``(n,)`` mono, ``(n, ch)``
            otherwise.
        monotonic_ts: ``time.monotonic()`` when the *first* sample of this
            block was captured (or decoded, for a file).
        discontinuity: The backend itself observed a break before this block —
            e.g. a GStreamer ``DISCONT`` buffer flag or a device overrun. The
            stream also detects gaps on its own; this is the backend's chance
            to report one it knows about first-hand.
    """

    data: "np.ndarray"
    monotonic_ts: float
    discontinuity: bool = False

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])


class AudioBackend(abc.ABC):
    """Interface every transport implements.

    Lifecycle is ``open() -> read()* -> close()``, and it is re-openable: the
    stream calls ``open()`` again after a reconnect or a ``loop=True`` wrap, so
    implementations must tolerate repeated open/close cycles.
    """

    def __init__(self, config: StreamConfig) -> None:
        self.config = config

    @abc.abstractmethod
    def open(self) -> None:
        """Connect / start decoding.

        Raises:
            SourceError: the source could not be opened. Never
                :class:`~astream.types.AudioEOF` — a source that cannot be
                opened has failed, it has not finished.
        """

    @abc.abstractmethod
    def read(self, timeout: float) -> RawBlock | None:
        """Return the next block of PCM.

        Returns:
            The next :class:`RawBlock`, or ``None`` if ``timeout`` seconds
            elapsed with no data (the stream decides whether that is a gap).

        Raises:
            AudioEOF: the source is exhausted — a clean, final, *non*
                reconnectable end.
            SourceError: the transport broke; reconnectable.
        """

    @abc.abstractmethod
    def close(self) -> None:
        """Release the transport. Must be idempotent and must not raise."""

    @property
    def is_open(self) -> bool:
        return getattr(self, "_open", False)

    def __enter__(self) -> "AudioBackend":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
