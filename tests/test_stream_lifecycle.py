"""AudioStream end to end against the scripted mock backend."""

from __future__ import annotations

import logging
import threading

import numpy as np
import pytest

from astream import AudioStream, StreamState
from astream.backends.mock import End, Gap, MockBackend, Samples, Silence, Stall, Tone
from astream.clock import ManualClock, SystemClock

from conftest import ramp

RATE = 16000


def mock_stream(script, *, clock=None, block_ms=20.0, backend_kwargs=None, **kwargs) -> AudioStream:
    """An AudioStream wired to a scripted backend and (usually) a fake clock.

    The backend instance is shared across re-opens, so a script like
    ``[Tone(1), Fail(), Tone(1), End()]`` resumes after the reconnect instead
    of replaying from the top — which is what a real source does.
    """
    clock = clock if clock is not None else ManualClock()
    kwargs.setdefault("chunk_ms", 100)
    instance: list[MockBackend] = []

    def factory(cfg):
        if not instance:
            instance.append(
                MockBackend(
                    cfg, script, block_ms=block_ms, clock=clock, **(backend_kwargs or {})
                )
            )
        return instance[0]

    return AudioStream("mock://scripted", backend=factory, clock=clock, **kwargs)


def test_iteration_yields_canonical_pcm_then_stops_at_eof():
    with mock_stream([Tone(1.0), End()]) as stream:
        chunks = list(stream)

    assert len(chunks) == 10  # 1 s of audio in 100 ms windows
    for chunk in chunks:
        assert chunk.samples.dtype == np.float32
        assert chunk.samples.shape == (1600,)
        assert np.abs(chunk.samples).max() <= 1.0
        assert chunk.sample_rate == 16000 and chunk.channels == 1
    assert [c.sample_index for c in chunks] == [i * 1600 for i in range(10)]
    assert not any(c.discontinuity for c in chunks)


def test_the_stream_is_usable_without_the_context_manager():
    stream = mock_stream([Tone(0.2), End()])
    try:
        assert stream.read(timeout=2.0) is not None
    finally:
        stream.close()


def test_exact_samples_survive_the_whole_path():
    data = ramp(3200)
    with mock_stream([Samples(data), End()], block_ms=7.0) as stream:
        chunks = list(stream)

    rebuilt = np.concatenate([c.valid for c in chunks])
    assert np.array_equal(rebuilt, data)


@pytest.mark.parametrize("block_ms", [1.0, 13.0, 20.0, 250.0])
def test_block_size_does_not_change_the_output(block_ms):
    data = ramp(8000)
    with mock_stream([Samples(data), End()], block_ms=block_ms) as stream:
        chunks = list(stream)

    assert np.array_equal(np.concatenate([c.valid for c in chunks]), data)


def test_overlapping_windows_over_the_full_stack():
    data = ramp(8000)
    with mock_stream([Samples(data), End()], chunk_ms=100, overlap_ms=50) as stream:
        chunks = list(stream)

    for previous, current in zip(chunks, chunks[1:]):
        assert current.sample_index - previous.sample_index == 800
        assert np.array_equal(previous.samples[800:], current.samples[:800])


def test_eof_emits_the_padded_tail():
    with mock_stream([Samples(ramp(2000)), End()]) as stream:
        chunks = list(stream)

    tail = chunks[-1]
    assert tail.partial and tail.valid_samples == 400
    assert tail.n_samples == 1600
    assert np.all(tail.samples[400:] == 0.0)
    assert np.array_equal(tail.valid, ramp(400, start=1600))


def test_state_ends_at_eof_and_health_agrees():
    stream = mock_stream([Tone(0.5), End()])
    with stream:
        chunks = list(stream)

    assert stream.state is StreamState.EOF
    health = stream.health
    assert health.state is StreamState.EOF
    assert health.chunks_emitted == len(chunks)
    assert health.samples_read == 8000
    assert health.reconnect_count == 0
    assert health.error_count == 0


def test_int16_streams_deliver_int16():
    with mock_stream([Tone(0.3), End()], format="int16") as stream:
        chunk = stream.read(timeout=2.0)

    assert chunk is not None
    assert chunk.samples.dtype == np.int16
    assert np.abs(chunk.samples).max() > 1  # real amplitude, not a float bled through


def test_stereo_streams_keep_two_channels():
    with mock_stream([Tone(0.3), End()], channels=2) as stream:
        chunk = stream.read(timeout=2.0)

    assert chunk is not None
    assert chunk.samples.shape == (1600, 2)


def test_close_is_idempotent_and_leaves_no_threads():
    before = threading.active_count()
    stream = mock_stream([Tone(60.0), End()])
    stream.open()
    stream.read(timeout=2.0)

    stream.close()
    stream.close()

    assert stream.state is StreamState.CLOSED
    assert threading.active_count() == before


def test_reading_a_closed_stream_returns_none_rather_than_raising():
    stream = mock_stream([Tone(1.0), End()])
    stream.open()
    stream.close()

    assert stream.read(timeout=0.1) is None
    assert list(stream) == []


def test_read_returns_none_while_a_live_source_is_silent():
    # The source is open and healthy but producing nothing; read() must time
    # out rather than block forever or declare the stream finished. Real time
    # here, so the backend genuinely blocks rather than racing ahead.
    stream = mock_stream([Stall(10), Tone(1.0), End()], clock=SystemClock(), read_timeout=1e6)
    with stream:
        assert stream.read(timeout=0.05) is None
        assert stream.state is StreamState.STREAMING
        assert not stream.state.is_terminal


def test_a_stall_shorter_than_read_timeout_is_not_a_failure():
    stream = mock_stream([Stall(3), Tone(0.5), End()], read_timeout=5.0)
    with stream:
        chunks = list(stream)

    assert len(chunks) == 5
    assert stream.state is StreamState.EOF
    assert stream.health.error_count == 0
    assert stream.health.reconnect_count == 0


def test_a_source_that_never_opens_fails_without_raising():
    stream = AudioStream(
        "mock://dead",
        backend=lambda cfg: MockBackend(cfg, [Tone(1.0)], max_opens=0),
        reconnect=False,
        chunk_ms=100,
        clock=ManualClock(),
    )
    with stream:
        assert list(stream) == []

    assert stream.state is StreamState.FAILED
    assert stream.health.error_count >= 1
    assert "refused open" in (stream.health.last_error or "")


def test_the_framework_attaches_no_log_handlers():
    # The application owns logging configuration; the package must not touch it.
    for name in ("astream", "astream.stream", "astream.pipeline", "astream.manager"):
        assert logging.getLogger(name).handlers == []


def test_silence_still_produces_chunks_when_no_gate_is_configured():
    with mock_stream([Silence(0.5), End()]) as stream:
        chunks = list(stream)

    assert len(chunks) == 5
    assert all(np.all(c.samples == 0.0) for c in chunks)


def test_backend_reported_discontinuity_is_flagged_once():
    with mock_stream([Tone(0.3), Gap(2.0), Tone(0.3), End()]) as stream:
        chunks = list(stream)

    flagged = [c for c in chunks if c.discontinuity]
    assert len(flagged) == 1
    assert flagged[0].gap_ms == pytest.approx(2000.0, abs=50.0)
    assert stream.health.gap_count == 1
