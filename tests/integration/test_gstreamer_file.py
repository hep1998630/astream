"""End-to-end through the real GStreamer pipeline, with no hardware.

A file is the ideal fixture: perfect sample-accurate timestamps, no drift and
no gaps. The timestamp/discontinuity contract is validated here *before* it is
trusted on a drifting live device.

Skipped automatically where PyGObject/GStreamer is absent — the unit suite is
the one that must run everywhere.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gi", reason="PyGObject/GStreamer comes from the system image")

from astream import AudioStream, StreamState  # noqa: E402
from astream.backends.gstreamer import GStreamerBackend  # noqa: E402
from astream.types import SourceError  # noqa: E402

from conftest import tone, write_wav  # noqa: E402

pytestmark = pytest.mark.integration

RATE = 16000


def dominant_frequency(samples: np.ndarray, rate: int = RATE) -> float:
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    return float(np.fft.rfftfreq(len(samples), 1 / rate)[int(np.argmax(spectrum))])


def test_a_wav_file_decodes_to_canonical_pcm(wav_factory):
    path = wav_factory(seconds=2.0, freq=440.0)

    with AudioStream(path, chunk_ms=100) as stream:
        chunks = list(stream)

    assert len(chunks) == 20
    for chunk in chunks:
        assert chunk.samples.dtype == np.float32
        assert chunk.samples.shape == (1600,)
        assert np.abs(chunk.samples).max() <= 1.0
    assert stream.state is StreamState.EOF

    audio = np.concatenate([c.valid for c in chunks])
    assert dominant_frequency(audio) == pytest.approx(440.0, abs=2.0)
    assert np.abs(audio).max() == pytest.approx(0.5, abs=0.01)


def test_timestamps_are_sample_accurate_on_a_file(wav_factory):
    with AudioStream(wav_factory(seconds=2.0), chunk_ms=100) as stream:
        chunks = list(stream)

    first = chunks[0]
    for chunk in chunks:
        expected = chunk.sample_index / RATE
        # A float64 holding epoch seconds resolves to ~2e-7 s, so 1 µs is the
        # tightest honest tolerance for wall time — still 1/60th of a sample.
        assert chunk.t_start_wall - first.t_start_wall == pytest.approx(expected, abs=1e-6)
        assert chunk.t_start_monotonic - first.t_start_monotonic == pytest.approx(
            expected, abs=1e-9
        )
    assert not any(c.discontinuity for c in chunks)
    assert stream.health.gap_count == 0


def test_a_44100_hz_stereo_file_is_resampled_and_downmixed(tmp_path):
    # Both normalization steps at once, from the rate/layout most real files use.
    left = tone(1.0, rate=44100, freq=440.0)
    right = tone(1.0, rate=44100, freq=440.0)
    interleaved = np.stack([left, right], axis=1).reshape(-1)
    path = write_wav(tmp_path / "stereo.wav", interleaved, rate=44100, channels=2)

    with AudioStream(path, chunk_ms=100) as stream:
        chunks = list(stream)

    audio = np.concatenate([c.valid for c in chunks])
    assert chunks[0].sample_rate == 16000
    assert chunks[0].channels == 1
    assert chunks[0].samples.ndim == 1
    assert len(audio) == pytest.approx(16000, rel=0.02)
    assert dominant_frequency(audio) == pytest.approx(440.0, abs=3.0)


def test_the_tail_of_a_file_is_padded_not_lost(wav_factory):
    # 1.05 s at 100 ms windows leaves half a window of real audio at the end.
    path = wav_factory(seconds=1.05)

    with AudioStream(path, chunk_ms=100) as stream:
        chunks = list(stream)

    tail = chunks[-1]
    assert tail.partial
    assert 0 < tail.valid_samples < 1600
    assert np.all(tail.samples[tail.valid_samples :] == 0.0)
    total = sum(c.valid_samples for c in chunks)
    assert total == pytest.approx(1.05 * RATE, abs=2)


def test_overlapping_windows_from_a_real_file(wav_factory):
    with AudioStream(wav_factory(seconds=1.0), chunk_ms=100, overlap_ms=50) as stream:
        chunks = list(stream)

    for previous, current in zip(chunks, chunks[1:]):
        if current.partial:
            break
        assert current.sample_index - previous.sample_index == 800
        assert np.array_equal(previous.samples[800:], current.samples[:800])


def test_eof_does_not_reconnect(wav_factory):
    with AudioStream(wav_factory(seconds=0.5), chunk_ms=100, reconnect=True) as stream:
        list(stream)

    assert stream.state is StreamState.EOF
    assert stream.health.reconnect_count == 0
    assert stream.health.error_count == 0


def test_loop_wraps_a_real_file(wav_factory):
    stream = AudioStream(wav_factory(seconds=0.5), chunk_ms=100, loop=True)
    with stream:
        chunks = [stream.read(timeout=10.0) for _ in range(12)]

    assert all(c is not None for c in chunks)
    assert [c.sample_index for c in chunks] == [i * 1600 for i in range(12)]
    assert any(c.discontinuity for c in chunks)


def test_realtime_paces_a_real_file(wav_factory):
    import time

    started = time.monotonic()
    with AudioStream(wav_factory(seconds=1.0), chunk_ms=100, realtime=True) as stream:
        chunks = list(stream)
    elapsed = time.monotonic() - started

    assert len(chunks) >= 10
    assert elapsed == pytest.approx(1.0, abs=0.4)
    assert stream.health.clock_paced


def test_int16_output_from_a_real_file(wav_factory):
    with AudioStream(wav_factory(seconds=0.5), chunk_ms=100, format="int16") as stream:
        chunk = stream.read(timeout=10.0)

    assert chunk is not None
    assert chunk.samples.dtype == np.int16
    assert np.abs(chunk.samples).max() == pytest.approx(0.5 * 32768, rel=0.02)


def test_a_missing_file_fails_without_raising_into_the_consumer(tmp_path):
    stream = AudioStream(tmp_path / "nope.wav", chunk_ms=100, reconnect=False)
    with stream:
        assert list(stream) == []

    assert stream.state is StreamState.FAILED
    assert "no such file" in (stream.health.last_error or "").lower()


def test_a_non_audio_file_fails_cleanly(tmp_path):
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"this is not audio" * 100)

    stream = AudioStream(junk, chunk_ms=100, reconnect=False, open_timeout=5.0)
    with stream:
        assert list(stream) == []

    assert stream.state is StreamState.FAILED


def test_the_backend_can_be_driven_directly(wav_factory):
    # The seam itself: blocks of canonical PCM, then a clean EOF.
    from astream.config import StreamConfig
    from astream.types import AudioEOF

    config = StreamConfig(source=wav_factory(seconds=0.3), backend="gstreamer")
    backend = GStreamerBackend(config)
    backend.open()
    try:
        total = 0
        while True:
            try:
                block = backend.read(1.0)
            except AudioEOF:
                break
            if block is not None:
                assert block.data.dtype == np.float32
                total += block.n_samples
    finally:
        backend.close()

    assert total == pytest.approx(0.3 * RATE, abs=RATE * 0.02)
    with pytest.raises(SourceError):
        backend.read(0.1)  # closed
