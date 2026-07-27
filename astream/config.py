"""Validated, frozen configuration for a single stream.

:class:`AudioStream` is a thin wrapper over this: every constructor argument
lands here, is validated eagerly (bad settings raise at construction, not three
minutes into a capture), and the derived window arithmetic is computed once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from .convert import FORMATS, GST_FORMATS, dtype_for
from .source import Source, classify, describe
from .types import ConfigError, SourceKind

__all__ = ["StreamConfig"]

BACKENDS = ("auto", "gstreamer", "mock")


@dataclass(frozen=True, slots=True)
class StreamConfig:
    """Everything a backend and the reframer need to know, validated."""

    source: Source

    # canonical PCM
    sample_rate: int = 16000
    channels: int = 1
    format: str = "float32"

    # windowing
    chunk_ms: int = 320
    overlap_ms: int = 0

    # lifecycle
    reconnect: bool = True
    reconnect_delay: float = 2.0
    max_reconnect_delay: float = 30.0
    max_reconnect_attempts: int = 0
    open_timeout: float = 10.0
    read_timeout: float = 5.0

    # finite sources
    realtime: bool | None = None
    loop: bool = False

    # backpressure
    queue_size: int = 32

    # source handling
    source_type: str | None = None
    mic_element: str = "autoaudiosrc"
    device: str | None = None

    # misc
    name: str | None = None
    #: A backend name, or a ``factory(config) -> AudioBackend`` callable — the
    #: injection point for the mock backend and for out-of-tree transports.
    backend: "str | Callable[[StreamConfig], Any]" = "auto"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ConfigError(f"sample_rate must be > 0, got {self.sample_rate}")
        if self.channels < 1:
            raise ConfigError(f"channels must be >= 1, got {self.channels}")
        if self.format not in FORMATS:
            raise ConfigError(f"format must be one of {FORMATS}, got {self.format!r}")
        if self.chunk_ms <= 0:
            raise ConfigError(f"chunk_ms must be > 0, got {self.chunk_ms}")
        if self.overlap_ms < 0:
            raise ConfigError(f"overlap_ms must be >= 0, got {self.overlap_ms}")
        if self.overlap_ms >= self.chunk_ms:
            raise ConfigError(
                f"overlap_ms ({self.overlap_ms}) must be < chunk_ms ({self.chunk_ms}); "
                "a hop of zero would emit the same audio forever"
            )
        if self.queue_size < 1:
            raise ConfigError(f"queue_size must be >= 1, got {self.queue_size}")
        if self.reconnect_delay < 0 or self.max_reconnect_delay < 0:
            raise ConfigError("reconnect delays must be >= 0")
        if self.max_reconnect_attempts < 0:
            raise ConfigError("max_reconnect_attempts must be >= 0 (0 means unlimited)")
        if self.open_timeout <= 0 or self.read_timeout <= 0:
            raise ConfigError("open_timeout and read_timeout must be > 0")
        if not callable(self.backend) and self.backend not in BACKENDS:
            raise ConfigError(
                f"backend must be one of {BACKENDS} or a factory callable, "
                f"got {self.backend!r}"
            )

        # Resolves (and validates) source_type; raises for an unusable source.
        kind = classify(self.source, self.source_type)

        if self.chunk_samples <= 0:
            raise ConfigError(
                f"chunk_ms={self.chunk_ms} is under one sample at {self.sample_rate} Hz"
            )
        if self.hop_samples <= 0:
            raise ConfigError(
                f"chunk_ms={self.chunk_ms} and overlap_ms={self.overlap_ms} leave a "
                f"zero-sample hop at {self.sample_rate} Hz"
            )
        if self.loop and kind.is_live:
            raise ConfigError("loop=True is meaningless for a live source")

    # ------------------------------------------------------------------
    # derived
    # ------------------------------------------------------------------
    @property
    def kind(self) -> SourceKind:
        """What sort of source this is (cheap: recomputed, not cached)."""
        return classify(self.source, self.source_type)

    @property
    def label(self) -> str:
        """Human name for logs and health, falling back to the source itself."""
        return self.name or describe(self.source)

    @property
    def chunk_samples(self) -> int:
        """Frames per emitted window."""
        return int(round(self.chunk_ms * self.sample_rate / 1000.0))

    @property
    def overlap_samples(self) -> int:
        return int(round(self.overlap_ms * self.sample_rate / 1000.0))

    @property
    def hop_samples(self) -> int:
        """Frames of *new* audio between consecutive windows."""
        return self.chunk_samples - self.overlap_samples

    @property
    def is_clock_paced(self) -> bool:
        """True when chunks arrive on an external clock.

        Live sources always are. A file is only when ``realtime=True``; read as
        fast as the consumer takes it, a file's measured rate is decode
        throughput and its drift figure is meaningless.
        """
        if self.realtime is not None:
            return self.realtime
        return self.kind.is_live

    @property
    def dtype(self) -> Any:
        return dtype_for(self.format)

    @property
    def gst_format(self) -> str:
        """The ``audio/x-raw`` format string for the pipeline capsfilter."""
        return GST_FORMATS[self.format]

    def replace(self, **changes: Any) -> "StreamConfig":
        """Copy with overrides (re-validated)."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": describe(self.source),
            "kind": self.kind.value,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "format": self.format,
            "chunk_ms": self.chunk_ms,
            "overlap_ms": self.overlap_ms,
            "chunk_samples": self.chunk_samples,
            "hop_samples": self.hop_samples,
            "reconnect": self.reconnect,
            "realtime": self.is_clock_paced,
            "loop": self.loop,
            "queue_size": self.queue_size,
            "backend": self.backend
            if isinstance(self.backend, str)
            else getattr(self.backend, "__name__", "custom"),
        }
