"""The load-bearing branch: EOF means *done*, an error means *interrupted*."""

from __future__ import annotations

import pytest

from astream import StreamState
from astream.backends.mock import End, Fail, Tone
from astream.clock import ManualClock

from test_stream_lifecycle import mock_stream


def test_eof_ends_iteration_even_with_reconnect_enabled():
    stream = mock_stream([Tone(0.5), End()], reconnect=True)
    with stream:
        chunks = list(stream)

    assert len(chunks) == 5
    assert stream.state is StreamState.EOF
    # A finished file is not a dropped file: nothing was retried.
    assert stream.health.reconnect_count == 0
    assert stream.health.error_count == 0


def test_an_error_reconnects_and_flags_the_seam():
    stream = mock_stream([Tone(0.5), Fail("cable pulled"), Tone(0.5), End()], reconnect=True)
    with stream:
        chunks = list(stream)

    assert stream.state is StreamState.EOF
    assert stream.health.reconnect_count == 1
    assert stream.health.error_count == 1
    assert "cable pulled" in (stream.health.last_error or "")

    flagged = [c for c in chunks if c.discontinuity]
    assert len(flagged) == 1
    assert flagged[0].sequence == 5  # the first chunk after the break, exactly one


def test_the_sample_index_never_skips_across_a_reconnect():
    stream = mock_stream([Tone(0.5), Fail(), Tone(0.5), End()])
    with stream:
        chunks = list(stream)

    indices = [c.sample_index for c in chunks]
    assert indices == [i * 1600 for i in range(len(chunks))]


def test_an_error_with_reconnect_disabled_fails_without_raising():
    stream = mock_stream([Tone(0.3), Fail(), Tone(0.3), End()], reconnect=False)
    with stream:
        chunks = list(stream)  # the consumer's loop simply ends

    assert len(chunks) == 3
    assert stream.state is StreamState.FAILED
    assert stream.health.reconnect_count == 0


def test_attempts_are_capped():
    script = [Tone(0.2), Fail(), Fail(), Fail(), Fail(), Tone(0.2), End()]
    stream = mock_stream(script, max_reconnect_attempts=2, reconnect_delay=0.1)
    with stream:
        list(stream)

    assert stream.state is StreamState.FAILED
    assert stream.health.reconnect_count == 2


def test_backoff_grows_but_is_capped():
    clock = ManualClock()
    script = [Tone(0.2), Fail(), Fail(), Fail(), Tone(0.2), End()]
    stream = mock_stream(
        script, clock=clock, reconnect_delay=1.0, max_reconnect_delay=2.5
    )
    start = clock.monotonic()
    with stream:
        list(stream)

    # Backoff of 1s, then 2s, then capped at 2.5s, plus the 0.4s of audio.
    assert clock.monotonic() - start == pytest.approx(5.9, abs=0.3)


def test_a_source_that_cannot_be_reopened_ends_as_failed():
    # Only the first open succeeds; every retry is refused, as with a camera
    # that goes away for good.
    stream = mock_stream(
        [Tone(0.3), Fail()],
        backend_kwargs={"max_opens": 1},
        reconnect=True,
        max_reconnect_attempts=2,
        reconnect_delay=0.01,
    )
    with stream:
        chunks = list(stream)

    assert len(chunks) == 3
    assert stream.state is StreamState.FAILED
    assert stream.health.error_count >= 2


def test_loop_wraps_instead_of_ending():
    stream = mock_stream(
        [Tone(0.3), End(), Tone(0.3), End(), Tone(0.3), End()], loop=True, source_type="file"
    )
    with stream:
        chunks = [stream.read(timeout=2.0) for _ in range(9)]

    assert all(c is not None for c in chunks)
    assert [c.sample_index for c in chunks] == [i * 1600 for i in range(9)]
    # Each wrap is a discontinuity, not a seam.
    assert [c.sequence for c in chunks if c.discontinuity] == [3, 6]
    assert stream.health.reconnect_count == 0  # a wrap is not a failure


def test_loop_stops_when_the_script_runs_out():
    stream = mock_stream([Tone(0.2), End()], loop=True, source_type="file")
    with stream:
        chunks = list(stream)

    # The mock has nothing left to replay, so the second open hits EOF at once
    # and the stream finishes cleanly rather than spinning.
    assert len(chunks) == 2
    assert stream.state is StreamState.EOF
