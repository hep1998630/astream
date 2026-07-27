"""The optional gate: off by default, and honest about the timeline."""

from __future__ import annotations

import numpy as np
import pytest

from astream.backends.mock import End, Silence, Tone
from astream.types import AudioChunk
from astream.vad import EnergyVAD, VADGate

from test_stream_lifecycle import mock_stream

RATE = 16000


def chunk_at(t: float, samples: np.ndarray, index: int = 0) -> AudioChunk:
    return AudioChunk(
        samples=samples,
        sample_rate=RATE,
        channels=1,
        sample_index=index,
        t_start_wall=1000.0 + t,
        t_start_monotonic=t,
        discontinuity=False,
    )


class TestEnergyVAD:
    def test_it_satisfies_the_protocol(self):
        assert isinstance(EnergyVAD(), VADGate)

    def test_digital_silence_is_gated(self):
        vad = EnergyVAD()
        assert vad.should_emit(chunk_at(0.0, np.zeros(1600, dtype=np.float32))) is False

    def test_speech_level_audio_passes(self):
        vad = EnergyVAD()
        loud = np.full(1600, 0.2, dtype=np.float32)
        assert vad.should_emit(chunk_at(0.0, loud)) is True

    def test_hangover_keeps_trailing_silence(self):
        vad = EnergyVAD(hangover_ms=300.0)
        loud = np.full(1600, 0.2, dtype=np.float32)
        quiet = np.zeros(1600, dtype=np.float32)

        assert vad.should_emit(chunk_at(0.0, loud))
        assert vad.should_emit(chunk_at(0.1, quiet))  # 0 ms after voice
        assert vad.should_emit(chunk_at(0.35, quiet))  # 250 ms after
        assert not vad.should_emit(chunk_at(0.5, quiet))  # past the hangover

    def test_reset_forgets_the_hangover(self):
        vad = EnergyVAD()
        vad.should_emit(chunk_at(0.0, np.full(1600, 0.2, dtype=np.float32)))
        vad.reset()

        assert not vad.should_emit(chunk_at(0.1, np.zeros(1600, dtype=np.float32)))

    def test_dbfs_of_a_known_signal(self):
        half = np.full(1000, 0.5, dtype=np.float32)
        assert EnergyVAD.rms_dbfs(half) == pytest.approx(-6.02, abs=0.01)
        assert EnergyVAD.rms_dbfs(np.zeros(10, dtype=np.float32)) == -np.inf

    def test_int16_chunks_are_measured_on_the_same_scale(self):
        as_int = np.full(1000, 16384, dtype=np.int16)  # 0.5 full scale
        assert EnergyVAD.rms_dbfs(as_int) == pytest.approx(-6.02, abs=0.01)


def test_the_gate_is_off_by_default():
    with mock_stream([Silence(0.5), End()]) as stream:
        chunks = list(stream)

    assert len(chunks) == 5
    assert stream.health.chunks_gated == 0


def test_the_default_stream_output_is_identical_with_vad_none():
    with mock_stream([Tone(0.5), Silence(0.5), Tone(0.5), End()]) as plain:
        baseline = list(plain)
    with mock_stream([Tone(0.5), Silence(0.5), Tone(0.5), End()], vad=None) as explicit:
        same = list(explicit)

    assert [c.sample_index for c in baseline] == [c.sample_index for c in same]
    assert all(np.array_equal(a.samples, b.samples) for a, b in zip(baseline, same))


def test_a_gate_suppresses_silence_without_disturbing_the_timeline():
    script = [Tone(0.5), Silence(1.0), Tone(0.5), End()]
    with mock_stream(script, vad=EnergyVAD(hangover_ms=100.0)) as stream:
        chunks = list(stream)

    health = stream.health
    assert health.chunks_gated > 0
    assert health.chunks_emitted == len(chunks)
    # Gating is a choice, not a loss, and not a transport break.
    assert health.samples_dropped == 0
    assert not any(c.discontinuity for c in chunks)
    # The timeline still counts every window that existed.
    assert chunks[-1].sample_index == (health.chunks_emitted + health.chunks_gated - 1) * 1600


def test_a_gate_that_passes_everything_changes_nothing():
    class PassThrough:
        def should_emit(self, chunk):
            return True

        def reset(self):
            pass

    with mock_stream([Tone(0.5), End()], vad=PassThrough()) as stream:
        chunks = list(stream)

    assert len(chunks) == 5
    assert stream.health.chunks_gated == 0
