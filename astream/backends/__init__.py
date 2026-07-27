"""Transport backends and their resolution.

``astream`` ships one real backend (GStreamer) and one test backend (mock).
The seam is deliberately narrow — see :mod:`astream.backends.base` — so a
different transport can be dropped in without touching anything above it:

    AudioStream(src, backend=lambda cfg: MyBackend(cfg))
"""

from __future__ import annotations

from ..config import StreamConfig
from ..types import SourceError, SourceKind
from .base import AudioBackend, RawBlock

__all__ = ["AudioBackend", "RawBlock", "resolve_backend"]


def resolve_backend(config: StreamConfig) -> AudioBackend:
    """Build the backend a config asks for.

    ``config.backend`` is either a name (``"auto"``, ``"gstreamer"``,
    ``"mock"``) or a callable taking the config and returning an
    :class:`AudioBackend` — which is how tests inject a scripted mock and how
    an out-of-tree transport plugs in.
    """
    spec = config.backend
    if callable(spec):
        return spec(config)

    name = spec
    if name == "auto":
        name = "mock" if config.kind is SourceKind.MOCK else "gstreamer"

    if name == "mock":
        from .mock import MockBackend

        return MockBackend(config)

    if name == "gstreamer":
        try:
            from .gstreamer import GStreamerBackend
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise SourceError(
                "the GStreamer backend needs PyGObject and the GStreamer audio "
                "plugins, which come from the system (or the docker/ image), not "
                f"from pip: {exc}"
            ) from exc
        return GStreamerBackend(config)

    raise SourceError(f"unknown backend {name!r}")
