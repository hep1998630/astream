"""Configuration is validated eagerly — bad settings fail at construction."""

from __future__ import annotations

import pytest

from astream.config import StreamConfig
from astream.source import classify, describe
from astream.types import ConfigError, SourceKind


def test_defaults_are_the_canonical_contract():
    config = StreamConfig(source="/tmp/x.wav")

    assert (config.sample_rate, config.channels, config.format) == (16000, 1, "float32")
    assert config.chunk_samples == 5120  # 320 ms
    assert config.hop_samples == config.chunk_samples  # no overlap by default


def test_window_arithmetic():
    config = StreamConfig(source="/tmp/x.wav", chunk_ms=100, overlap_ms=25)

    assert (config.chunk_samples, config.overlap_samples, config.hop_samples) == (1600, 400, 1200)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sample_rate": 0},
        {"channels": 0},
        {"format": "float64"},
        {"chunk_ms": 0},
        {"overlap_ms": -1},
        {"overlap_ms": 100, "chunk_ms": 100},  # zero hop: the same audio forever
        {"queue_size": 0},
        {"max_reconnect_attempts": -1},
        {"read_timeout": 0},
        {"backend": "pyav"},
        {"chunk_ms": 0.02},  # under one sample at 16 kHz
    ],
)
def test_invalid_settings_raise_immediately(kwargs):
    with pytest.raises(ConfigError):
        StreamConfig(source="/tmp/x.wav", **kwargs)


def test_loop_on_a_live_source_is_refused():
    with pytest.raises(ConfigError, match="live source"):
        StreamConfig(source="rtsp://cam/audio", loop=True)


def test_clock_pacing_defaults_by_source_kind():
    assert StreamConfig(source="/tmp/x.wav").is_clock_paced is False
    assert StreamConfig(source="rtsp://cam/audio").is_clock_paced is True
    assert StreamConfig(source="mic").is_clock_paced is True
    assert StreamConfig(source="/tmp/x.wav", realtime=True).is_clock_paced is True
    assert StreamConfig(source="mic", realtime=False).is_clock_paced is False


def test_to_dict_is_json_friendly():
    payload = StreamConfig(source="/tmp/x.wav", backend=lambda cfg: None).to_dict()

    assert payload["kind"] == "file"
    assert payload["chunk_samples"] == 5120
    assert isinstance(payload["backend"], str)


def test_a_backend_factory_is_accepted_as_the_injection_point():
    config = StreamConfig(source="mock://x", backend=lambda cfg: None)
    assert callable(config.backend)


class TestSourceClassification:
    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("rtsp://cam:8554/audio", SourceKind.RTSP),
            ("RTSPS://cam:8554/audio", SourceKind.RTSP),
            ("mock://tone", SourceKind.MOCK),
            ("mic", SourceKind.MIC),
            ("default", SourceKind.MIC),
            ("hw:0,0", SourceKind.MIC),
            ("/dev/snd/pcmC0D0c", SourceKind.MIC),
            ("alsa_input.usb-Blue_Microphones", SourceKind.MIC),
            (0, SourceKind.MIC),
            ("/data/session.wav", SourceKind.FILE),
            ("relative/path.mp3", SourceKind.FILE),
        ],
    )
    def test_auto_detection(self, source, expected):
        assert classify(source) is expected

    def test_explicit_type_wins(self):
        # A file with no extension on a share that looks like nothing in
        # particular still has to be openable.
        assert classify("/mnt/share/recording", "file") is SourceKind.FILE
        assert classify("weird-device-name", "mic") is SourceKind.MIC

    def test_unknown_type_is_rejected(self):
        with pytest.raises(ConfigError):
            classify("/tmp/x.wav", "sdi")

    def test_describe_accepts_paths(self, tmp_path):
        assert describe(tmp_path / "a.wav").endswith("a.wav")
        assert describe(3) == "3"
