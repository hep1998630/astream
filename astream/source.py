"""Source classification: what kind of thing did the caller hand us?

One interface covers ``rtsp://…``, a file path, a microphone and a device
index; this module is the single place that decides which is which, so the
backends never re-guess.
"""

from __future__ import annotations

import os
from typing import Union

from .types import ConfigError, SourceKind

__all__ = ["Source", "classify", "describe"]

Source = Union[str, int, "os.PathLike[str]"]

_RTSP_SCHEMES = ("rtsp://", "rtsps://")
_MOCK_SCHEMES = ("mock://", "mock:")
_MIC_ALIASES = ("mic", "microphone", "default", "auto")
#: ALSA (``hw:0,0``), PulseAudio (``alsa_input.…``) and raw device paths.
_MIC_PREFIXES = ("hw:", "plughw:", "sysdefault:", "/dev/snd/", "alsa_input.")


def classify(source: Source, source_type: str | None = None) -> SourceKind:
    """Resolve ``source`` to a :class:`SourceKind`.

    An explicit ``source_type`` always wins — auto-detection is a convenience,
    never a constraint (a file with no extension on an NFS mount, a mic exposed
    under an unusual device name).
    """
    if source_type is not None:
        try:
            return SourceKind(source_type)
        except ValueError:
            valid = ", ".join(k.value for k in SourceKind)
            raise ConfigError(
                f"source_type must be one of {valid}, got {source_type!r}"
            ) from None

    if isinstance(source, bool):  # bool is an int; nobody means a device index
        raise ConfigError(f"invalid source: {source!r}")
    if isinstance(source, int):
        return SourceKind.MIC
    if isinstance(source, os.PathLike):
        return SourceKind.FILE
    if not isinstance(source, str):
        raise ConfigError(f"source must be a str, int or path, got {type(source).__name__}")

    lowered = source.lower()
    if lowered.startswith(_RTSP_SCHEMES):
        return SourceKind.RTSP
    if lowered.startswith(_MOCK_SCHEMES):
        return SourceKind.MOCK
    if lowered in _MIC_ALIASES:
        return SourceKind.MIC
    if source.startswith(_MIC_PREFIXES):
        return SourceKind.MIC
    return SourceKind.FILE


def describe(source: Source) -> str:
    """Short human/JSON-safe label for a source, for health and logging."""
    if isinstance(source, os.PathLike):
        return os.fspath(source)
    return str(source)
