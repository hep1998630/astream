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
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gi", reason="PyGObject/GStreamer comes from the system image")

import gi  # noqa: E402

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from astream import AudioStream, StreamState  # noqa: E402
from astream.backends.gstreamer import GStreamerBackend  # noqa: E402
from astream.config import StreamConfig  # noqa: E402
from astream.types import SourceError  # noqa: E402

pytestmark = pytest.mark.integration

RTSP_URL = os.environ.get("ASTREAM_RTSP_URL")


def _has_capture_device() -> bool:
    """True when *something* on this box could plausibly capture audio.

    Either the kernel exposes an ALSA capture PCM, or a sound server is
    reachable -- a container handed only the PulseAudio socket has no
    ``/dev/snd`` at all and can still record perfectly well, so checking for
    device nodes alone would skip a valid setup.

    This is a pre-flight check rather than error handling because CI and
    device-less containers should not attempt a capture they cannot satisfy.
    """
    if any(Path("/dev/snd").glob("pcmC*D*c")):
        return True
    if os.environ.get("PULSE_SERVER"):
        return True
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return bool(runtime) and Path(runtime, "pulse", "native").exists()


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


class TestAutodetectSafety:
    """``autoaudiosrc``'s candidate list, which we prune by exactly one entry.

    ``openalsrc`` passes autodetection's READY probe on a machine with no audio
    hardware and then abort()s the process when capture starts — a SIGABRT on
    the reader thread that no error handling can catch. Everything here is
    about keeping it out of the running *without* damaging autodetection, which
    is the whole reason the mic default is ``autoaudiosrc``.
    """

    def test_the_abort_prone_source_is_out_of_the_running(self):
        backend_for("mic")  # constructing the backend runs _ensure_gst()
        feature = Gst.Registry.get().lookup_feature("openalsrc")
        if feature is None:
            pytest.skip("openalsrc not installed (gstreamer1.0-plugins-bad)")
        assert feature.get_rank() == Gst.Rank.NONE

    def test_the_honest_candidates_keep_their_ranks(self):
        # The fix must cost exactly one candidate. If this ever empties out,
        # autoaudiosrc has nothing left to detect and the mic default is dead.
        backend_for("mic")
        registry = Gst.Registry.get()
        survivors = {
            name: feature.get_rank()
            for name in ("pulsesrc", "alsasrc", "jackaudiosrc", "oss4src", "osssrc")
            if (feature := registry.lookup_feature(name)) is not None
        }
        assert survivors, "no audio source elements at all — the image is broken"
        assert all(rank > Gst.Rank.NONE for rank in survivors.values()), survivors

    def test_naming_the_element_explicitly_still_overrides_us(self):
        # Rank governs autodetection only; a by-name lookup ignores it, so the
        # documented mic_element= escape hatch is unaffected.
        element = backend_for("mic", mic_element="openalsrc")._make_source()
        assert element.get_factory().get_name() == "openalsrc"

    def test_a_synthetic_fallback_is_rejected_as_a_dead_source(self):
        # autoaudiosrc answers "no usable source" by substituting audiotestsrc
        # and playing happily. Constructed directly here so the assertion does
        # not depend on the host having (or lacking) a capture device.
        backend = backend_for("mic")
        bin_ = Gst.Bin.new("fake-autoaudiosrc")
        bin_.add(Gst.ElementFactory.make("audiotestsrc", "kid"))
        backend._source = bin_

        with pytest.raises(SourceError, match="synthetic audio"):
            backend._reject_synthetic_fallback()

    def test_a_real_selection_passes_the_same_check(self):
        backend = backend_for("mic")
        bin_ = Gst.Bin.new("real-autoaudiosrc")
        bin_.add(Gst.ElementFactory.make("alsasrc", "kid"))
        backend._source = bin_

        backend._reject_synthetic_fallback()  # must not raise

    def test_asking_for_a_test_source_on_purpose_is_allowed(self):
        # Generating a signal deliberately is legitimate; only autodetection
        # silently choosing one is not.
        backend = backend_for("mic", mic_element="audiotestsrc")
        backend._source = backend._make_source()

        backend._reject_synthetic_fallback()  # must not raise

    def test_an_operator_pinned_rank_wins_over_ours(self):
        # GST_PLUGIN_FEATURE_RANK is GStreamer's own mechanism and an explicit
        # choice; we must not quietly stomp it. Needs a fresh interpreter
        # because Gst.init() and the demotion both happen once per process.
        script = (
            "from astream.backends.gstreamer import _ensure_gst;"
            "_ensure_gst();"
            "from gi.repository import Gst;"
            "f = Gst.Registry.get().lookup_feature('openalsrc');"
            "print('MISSING' if f is None else int(f.get_rank()))"
        )
        env = {**os.environ, "GST_PLUGIN_FEATURE_RANK": "openalsrc:129"}
        out = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, env=env, timeout=60,
        )
        assert out.returncode == 0, out.stderr
        result = out.stdout.strip()
        if result == "MISSING":
            pytest.skip("openalsrc not installed (gstreamer1.0-plugins-bad)")
        assert int(result) == 129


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
@pytest.mark.skipif(
    not _has_capture_device(), reason="no capture device and no sound server"
)
def test_a_real_microphone_produces_canonical_pcm():
    """Manual: ``pytest -m hardware`` on a machine with a capture device.

    ``autoaudiosrc`` is the default, but it can only find a mic where a sound
    server is reachable or ALSA's ``default`` device is the capture card. In a
    container that is usually neither -- ``default`` resolves to card 0, which
    on most machines is HDMI output with no capture at all -- so name the real
    device when running this there::

        ASTREAM_MIC_ELEMENT=alsasrc ASTREAM_MIC_DEVICE=plughw:2,0 \\
            pytest tests/integration -m hardware

    Assertions on dtype, shape and rate are all satisfied by a synthetic tone,
    so this test cannot tell real capture from a generated one on its own. The
    backend's fallback check is what makes it honest: it fails the open rather
    than let ``audiotestsrc`` stand in for a microphone.
    """
    element = os.environ.get("ASTREAM_MIC_ELEMENT", "autoaudiosrc")
    device = os.environ.get("ASTREAM_MIC_DEVICE") or None
    with AudioStream("mic", chunk_ms=100, mic_element=element, device=device) as stream:
        chunks = [stream.read(timeout=10.0) for _ in range(10)]

    assert all(c is not None for c in chunks)
    for chunk in chunks:
        assert chunk.samples.dtype == np.float32
        assert chunk.samples.shape == (1600,)
        assert np.abs(chunk.samples).max() <= 1.0
    assert stream.health.measured_sample_rate == pytest.approx(16000, rel=0.1)
