"""Live sources: RTSP and microphone.

Neither can be exercised in CI — one needs a server, the other a sound card —
so what runs everywhere here is the *pipeline construction*: the element
choices and properties this package is responsible for. The transport itself
is validated against the synthetic RTSP stack in ``docker/`` and, for a mic, by
the hardware-marked test at the bottom.

    docker compose -f docker/docker-compose.test.yaml up -d mediamtx source-audio
    ASTREAM_RTSP_URL=rtsp://127.0.0.1:8554/audio pytest tests/integration -q
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("gi", reason="PyGObject/GStreamer comes from the system image")

from astream import AudioStream, StreamState  # noqa: E402
from astream.backends.gstreamer import GStreamerBackend  # noqa: E402
from astream.config import StreamConfig  # noqa: E402
from astream.types import SourceError  # noqa: E402

pytestmark = pytest.mark.integration

RTSP_URL = os.environ.get("ASTREAM_RTSP_URL")


def backend_for(source, **kwargs) -> GStreamerBackend:
    return GStreamerBackend(StreamConfig(source=source, backend="gstreamer", **kwargs))


class TestPipelineConstruction:
    """No I/O — just the elements and properties we are responsible for."""

    def test_rtsp_forces_tcp_and_a_bounded_open_timeout(self):
        element = backend_for("rtsp://camera:8554/audio", open_timeout=7.0)._make_source()

        assert element.get_factory().get_name() == "rtspsrc"
        assert element.get_property("location") == "rtsp://camera:8554/audio"
        # UDP is routinely dropped across container NAT and buys nothing at
        # 32 KB/s, so the transport is pinned to TCP.
        assert "TCP" in repr(element.get_property("protocols"))
        assert element.get_property("timeout") == 7_000_000  # microseconds

    def test_the_mic_default_delegates_host_choice_to_gstreamer(self):
        element = backend_for("mic")._make_source()
        assert element.get_factory().get_name() == "autoaudiosrc"

    def test_an_explicit_mic_element_and_device_are_honoured(self):
        element = backend_for("mic", mic_element="alsasrc", device="hw:0,0")._make_source()

        assert element.get_factory().get_name() == "alsasrc"
        assert element.get_property("device") == "hw:0,0"

    def test_a_device_looking_source_is_used_as_the_device(self):
        element = backend_for("hw:1,0", mic_element="alsasrc")._make_source()
        assert element.get_property("device") == "hw:1,0"

    def test_asking_autoaudiosrc_for_a_device_says_what_to_do_instead(self):
        with pytest.raises(SourceError, match="mic_element"):
            backend_for("mic", device="hw:0,0")._make_source()

    def test_a_missing_file_is_reported_before_the_pipeline_starts(self, tmp_path):
        with pytest.raises(SourceError, match="no such file"):
            backend_for(tmp_path / "absent.wav")._make_source()

    @pytest.mark.parametrize(
        ("fmt", "expected"), [("float32", "F32LE"), ("int16", "S16LE")]
    )
    def test_the_capsfilter_matches_the_requested_format(self, fmt, expected):
        config = StreamConfig(source="mic", format=fmt, backend="gstreamer")
        assert config.gst_format == expected


@pytest.mark.skipif(not RTSP_URL, reason="set ASTREAM_RTSP_URL to run against a real server")
def test_rtsp_audio_streams_and_reports_health():
    with AudioStream(RTSP_URL, chunk_ms=100, open_timeout=15.0) as stream:
        chunks = [stream.read(timeout=15.0) for _ in range(20)]

    assert all(c is not None for c in chunks)
    assert all(c.samples.shape == (1600,) for c in chunks)
    assert [c.sample_index for c in chunks] == [i * 1600 for i in range(20)]

    health = stream.health
    assert health.clock_paced
    assert health.measured_sample_rate == pytest.approx(16000, rel=0.05)
    assert abs(health.drift_ppm) < 100_000


@pytest.mark.skipif(not RTSP_URL, reason="set ASTREAM_RTSP_URL to run against a real server")
def test_rtsp_reconnects_after_the_server_goes_away():
    # Point at a port nothing is listening on: opening must fail, retry under
    # the backoff policy, and end FAILED without raising into the consumer.
    stream = AudioStream(
        "rtsp://127.0.0.1:1/nothing",
        chunk_ms=100,
        open_timeout=2.0,
        reconnect=True,
        max_reconnect_attempts=2,
        reconnect_delay=0.1,
    )
    with stream:
        assert list(stream) == []

    assert stream.state is StreamState.FAILED
    assert stream.health.reconnect_count == 2


@pytest.mark.hardware
def test_a_real_microphone_produces_canonical_pcm():
    """Manual: ``pytest -m hardware`` on a machine with a capture device."""
    with AudioStream("mic", chunk_ms=100) as stream:
        chunks = [stream.read(timeout=10.0) for _ in range(10)]

    assert all(c is not None for c in chunks)
    for chunk in chunks:
        assert chunk.samples.dtype == np.float32
        assert chunk.samples.shape == (1600,)
        assert np.abs(chunk.samples).max() <= 1.0
    assert stream.health.measured_sample_rate == pytest.approx(16000, rel=0.1)
