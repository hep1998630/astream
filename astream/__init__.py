"""astream — the audio transport boundary.

Capture from an RTSP audio track, a microphone or a file; decode; normalize to
canonical PCM (16 kHz, mono, float32 in [-1, 1]); reframe into fixed
overlapping windows with sample-accurate timestamps; hand ``numpy`` arrays to
the application. That is the whole job::

    from astream import AudioStream

    with AudioStream("rtsp://camera:8554/main") as stream:
        for chunk in stream:
            asr.feed(chunk.samples)

It does not transcribe, spot keywords, diarize, extract features, record to
disk, or publish anything back out — those live above this boundary.

This package configures no logging and attaches no handlers; the application
owns ``logging.basicConfig(...)``. Log namespaces are ``astream.*``.
"""

from __future__ import annotations

from .buffer import AudioBuffer
from .clock import Clock, ManualClock, SystemClock
from .config import StreamConfig
from .health import AggregateStreamHealth, StreamHealth
from .manager import StreamManager
from .stream import AudioStream
from .types import (
    AstreamError,
    AudioChunk,
    AudioEOF,
    ConfigError,
    SourceError,
    SourceKind,
    StreamState,
)
from .vad import EnergyVAD, VADGate

__version__ = "0.1.0"

__all__ = [
    "AggregateStreamHealth",
    "AstreamError",
    "AudioBuffer",
    "AudioChunk",
    "AudioEOF",
    "AudioStream",
    "Clock",
    "ConfigError",
    "EnergyVAD",
    "ManualClock",
    "SourceError",
    "SourceKind",
    "StreamConfig",
    "StreamHealth",
    "StreamManager",
    "StreamState",
    "SystemClock",
    "VADGate",
    "__version__",
]
