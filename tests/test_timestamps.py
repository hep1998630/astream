"""Timestamps, drift and backpressure over the full stream stack."""

from __future__ import annotations

import json
import time

import pytest

from astream import AudioChunk, AudioStream, StreamState
from astream.backends.mock import End, Fail, Gap, Tone
from astream.clock import ManualClock, SystemClock

from test_stream_lifecycle import mock_stream

RATE = 16000


def wait_until_terminal(stream: AudioStream, timeout: float = 10.0) -> None:
    """Let the producer run to EOF without reading a thing.

    The backpressure rules are about what the *producer* is allowed to do while
    the consumer is away, so the tests for them must not consume concurrently:
    a reader racing the producer makes the drop count a scheduling artifact.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stream.state.is_terminal:
            return
        time.sleep(0.005)
    raise AssertionError(f"stream did not finish in {timeout}s (state={stream.state})")


def drain(stream: AudioStream) -> list[AudioChunk]:
    """Everything still queued, once the producer has stopped."""
    chunks = []
    while (chunk := stream.read(timeout=0.1)) is not None:
        chunks.append(chunk)
    return chunks


def test_wall_and_monotonic_track_the_sample_index_without_gaps():
    clock = ManualClock()
    with mock_stream([Tone(1.0), End()], clock=clock) as stream:
        chunks = list(stream)

    first = chunks[0]
    for chunk in chunks:
        expected = chunk.sample_index / RATE
        assert chunk.t_start_monotonic - first.t_start_monotonic == pytest.approx(expected)
        assert chunk.t_start_wall - first.t_start_wall == pytest.approx(expected)
        assert chunk.t_end_wall - chunk.t_start_wall == pytest.approx(0.1)


def test_a_gap_shows_up_as_clocks_disagreeing_with_the_index():
    with mock_stream([Tone(0.5), Gap(3.0), Tone(0.5), End()]) as stream:
        chunks = list(stream)

    resumed = next(c for c in chunks if c.discontinuity)
    reference = chunks[0]

    index_elapsed = (resumed.sample_index - reference.sample_index) / RATE
    wall_elapsed = resumed.t_start_wall - reference.t_start_wall
    assert wall_elapsed - index_elapsed == pytest.approx(3.0, abs=0.05)
    assert resumed.gap_ms == pytest.approx(3000.0, abs=50.0)
    assert stream.health.total_gap_ms == pytest.approx(3000.0, abs=50.0)


def test_measured_rate_and_drift_on_a_clock_paced_source():
    with mock_stream([Tone(5.0), End()], source_type="mic") as stream:
        list(stream)

    health = stream.health
    assert health.clock_paced
    assert health.measured_sample_rate == pytest.approx(RATE, rel=0.02)
    assert abs(health.drift_ppm) < 25_000


def test_a_slow_source_reads_as_negative_drift():
    # A device whose clock runs 5% slow: 16 kHz of samples take 1.05 s to
    # arrive. That is exactly what drift_ppm is for.
    stream = mock_stream(
        [Tone(4.0), End()], source_type="mic", backend_kwargs={"clock_skew": 1.05}
    )
    with stream:
        list(stream)

    health = stream.health
    assert health.measured_sample_rate == pytest.approx(RATE / 1.05, rel=0.02)
    assert health.drift_ppm == pytest.approx(-47_600, rel=0.15)


def test_drift_is_not_reported_for_a_file_read_at_full_speed():
    with mock_stream([Tone(1.0), End()], source_type="file") as stream:
        list(stream)

    health = stream.health
    assert health.clock_paced is False
    # Decode throughput is not a clock; reporting ppm here would be nonsense.
    assert health.drift_ppm == 0.0


def test_health_survives_a_reconnect_and_serializes():
    with mock_stream([Tone(0.5), Fail("boom"), Tone(0.5), End()]) as stream:
        list(stream)

    payload = stream.health.to_dict()
    json.dumps(payload)  # must be exportable as-is

    assert payload["state"] == StreamState.EOF.value
    assert payload["reconnect_count"] == 1
    assert payload["error_count"] == 1
    assert payload["gap_count"] == 1
    assert payload["samples_read"] == 16000
    assert "boom" in payload["last_error"]
    assert str(stream.health)  # printable, too


def test_a_slow_consumer_of_a_live_source_loses_history_not_liveness():
    # Two chunks of room on a live source: the transport must never block on
    # the consumer, so the oldest audio goes.
    #
    # The consumer here is the slowest one there is — it reads nothing until
    # the source has run dry. Racing a real reader against the producer would
    # make the drop count a function of thread scheduling; this way the
    # producer's freedom to run ahead is what is actually asserted.
    stream = mock_stream(
        [Tone(2.0), End()], queue_size=2, clock=SystemClock(), source_type="mic"
    )
    with stream:
        wait_until_terminal(stream)
        drained = drain(stream)

    health = stream.health
    assert health.chunks_emitted == 20  # everything was produced
    # A live source never waits, so all but a queueful of it went.
    assert health.chunks_dropped == 18
    assert health.samples_dropped == 18 * 1600
    assert len(drained) == 2
    assert [c.sample_index for c in drained] == [18 * 1600, 19 * 1600]  # the newest


def test_a_file_waits_for_a_slow_consumer_instead_of_losing_audio():
    # The opposite rule from a live source: a file is not going anywhere, and a
    # batch transcript with a silent hole in it is worse than a slow one.
    stream = mock_stream(
        [Tone(2.0), End()], queue_size=2, clock=SystemClock(), source_type="file"
    )
    with stream:
        chunks = list(stream)

    assert len(chunks) == 20
    assert stream.health.chunks_dropped == 0
    assert stream.health.samples_dropped == 0
    assert [c.sample_index for c in chunks] == [i * 1600 for i in range(20)]


def test_the_chunk_after_a_dropped_one_says_so():
    stream = mock_stream(
        [Tone(1.0), End()], queue_size=1, clock=SystemClock(), source_type="mic"
    )
    with stream:
        wait_until_terminal(stream)  # let the producer run ahead and start dropping
        survivor = drain(stream)[-1]

    health = stream.health
    assert health.chunks_dropped == 9
    assert health.gap_count == health.chunks_dropped
    assert health.total_gap_ms == pytest.approx(900.0)
    # The hole is in front of whatever the consumer reads next, not silently
    # behind it.
    assert survivor.discontinuity
    assert survivor.gap_ms == pytest.approx(100.0)
