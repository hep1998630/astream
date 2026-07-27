"""realtime pacing and loop wrapping — the file-specific behaviours."""

from __future__ import annotations

import time

import pytest

from astream.backends.mock import End, Tone
from astream.clock import ManualClock, SystemClock
from astream.pacing import RealtimePacer

from test_stream_lifecycle import mock_stream


class TestPacer:
    def test_the_first_block_is_never_delayed(self):
        pacer = RealtimePacer(16000, clock=ManualClock())
        assert pacer.wait_for(1600) == 0.0

    def test_subsequent_blocks_land_at_their_media_time(self):
        clock = ManualClock()
        pacer = RealtimePacer(16000, clock=clock)
        start = clock.monotonic()

        for _ in range(10):
            pacer.wait_for(1600)  # 100 ms each

        # Nine waits of 100 ms: the tenth block's time has not come yet.
        assert clock.monotonic() - start == pytest.approx(0.9, abs=1e-6)

    def test_a_late_consumer_is_not_made_later(self):
        clock = ManualClock()
        pacer = RealtimePacer(16000, clock=clock)
        pacer.wait_for(1600)
        clock.advance(5.0)  # the consumer went away for a while

        # No catch-up sleep: pacing throttles, it never punishes.
        assert pacer.wait_for(1600) == 0.0

    def test_reset_re_anchors(self):
        clock = ManualClock()
        pacer = RealtimePacer(16000, clock=clock)
        pacer.wait_for(16000)
        pacer.reset()

        assert pacer.wait_for(16000) == 0.0


def test_a_file_streams_faster_than_real_time_by_default():
    started = time.monotonic()
    with mock_stream([Tone(5.0), End()], clock=SystemClock(), source_type="file") as stream:
        chunks = list(stream)

    assert len(chunks) == 50
    assert time.monotonic() - started < 1.0  # 5 s of audio, nothing like 5 s of waiting


def test_realtime_paces_a_file_to_the_wall_clock():
    clock = ManualClock()
    with mock_stream(
        [Tone(5.0), End()], clock=clock, source_type="file", realtime=True
    ) as stream:
        start = clock.monotonic()
        chunks = list(stream)
        elapsed = clock.monotonic() - start

    assert len(chunks) == 50
    assert stream.health.chunks_dropped == 0
    # Simulated time passes at audio speed even though the test does not wait.
    assert elapsed == pytest.approx(5.0, abs=0.1)
    assert stream.health.clock_paced is True


def test_realtime_pacing_survives_a_loop_wrap():
    clock = ManualClock()
    stream = mock_stream(
        [Tone(0.5), End(), Tone(0.5), End()],
        clock=clock,
        source_type="file",
        realtime=True,
        loop=True,
    )
    with stream:
        chunks = [stream.read(timeout=2.0) for _ in range(10)]

    assert all(c is not None for c in chunks)
    assert [c.sequence for c in chunks if c.discontinuity] == [5]
