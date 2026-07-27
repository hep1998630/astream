"""Windowing: no sample loss, no duplication, and an honest timeline."""

from __future__ import annotations

import numpy as np
import pytest

from astream.config import StreamConfig
from astream.reframe import Reframer

from conftest import ramp

RATE = 16000


def make(chunk_ms: int = 100, overlap_ms: int = 0, **kwargs) -> Reframer:
    config = StreamConfig(
        source="mock://x",
        backend="mock",
        sample_rate=RATE,
        chunk_ms=chunk_ms,
        overlap_ms=overlap_ms,
        **kwargs,
    )
    return Reframer(config, wall_fn=lambda: 1000.0, mono_fn=lambda: 500.0)


def feed(reframer: Reframer, data: np.ndarray, block: int, t0: float = 0.0) -> list:
    """Push ``data`` in ``block``-sample pieces at their true media times."""
    chunks = []
    for start in range(0, len(data), block):
        piece = data[start : start + block]
        chunks += reframer.push(piece, t0 + start / RATE)
    return chunks


@pytest.mark.parametrize("block", [1, 7, 160, 1600, 5000])
def test_hop_prefixes_reconstruct_the_input_exactly(block):
    reframer = make(chunk_ms=100)  # 1600-sample windows, no overlap
    data = ramp(16000)

    chunks = feed(reframer, data, block)

    hop = reframer.config.hop_samples
    rebuilt = np.concatenate([c.samples[:hop] for c in chunks])
    assert np.array_equal(rebuilt, data[: len(rebuilt)])
    assert len(data) - len(rebuilt) < hop  # only an unfinished window is held back


@pytest.mark.parametrize("block", [3, 160, 1600, 5000])
def test_overlapping_windows_share_audio_but_not_timeline(block):
    reframer = make(chunk_ms=100, overlap_ms=25)  # 1600-sample windows, 400 overlap
    data = ramp(16000)

    chunks = feed(reframer, data, block)

    hop = reframer.config.hop_samples
    overlap = reframer.config.overlap_samples
    assert hop == 1200 and overlap == 400

    for previous, current in zip(chunks, chunks[1:]):
        assert current.sample_index - previous.sample_index == hop
        # The tail of one window is the head of the next, sample for sample.
        assert np.array_equal(previous.samples[hop:], current.samples[:overlap])

    rebuilt = np.concatenate([c.samples[:hop] for c in chunks])
    assert np.array_equal(rebuilt, data[: len(rebuilt)])


def test_chunk_metadata_is_what_the_contract_promises():
    reframer = make(chunk_ms=100)
    chunks = feed(reframer, ramp(3200), block=800)

    assert [c.sequence for c in chunks] == [0, 1]
    assert [c.sample_index for c in chunks] == [0, 1600]
    for chunk in chunks:
        assert chunk.sample_rate == RATE
        assert chunk.channels == 1
        assert chunk.n_samples == 1600
        assert chunk.valid_samples == 1600
        assert not chunk.partial
        assert chunk.duration_s == pytest.approx(0.1)
    assert not chunks[0].discontinuity  # nothing preceded the first chunk


def test_timestamps_track_the_sample_index_in_gapless_flow():
    reframer = make(chunk_ms=100)
    chunks = feed(reframer, ramp(16000), block=1000, t0=12.5)

    first = chunks[0]
    for chunk in chunks:
        expected = (chunk.sample_index - first.sample_index) / RATE
        assert chunk.t_start_monotonic - first.t_start_monotonic == pytest.approx(expected)
        assert chunk.t_start_wall - first.t_start_wall == pytest.approx(expected)
    assert first.t_start_monotonic == pytest.approx(12.5)


def test_a_gap_moves_the_clock_but_not_the_index():
    reframer = make(chunk_ms=100)
    before = feed(reframer, ramp(3200), block=1600, t0=0.0)
    assert len(before) == 2

    reframer.mark_discontinuity()
    # Two seconds of audio never arrived; the source resumes at t=2.2s.
    after = feed(reframer, ramp(3200, start=100000), block=1600, t0=2.2)

    resumed = after[0]
    assert resumed.discontinuity
    assert resumed.sample_index == 3200  # index still advances by exactly one hop
    assert resumed.gap_ms == pytest.approx(2000.0, abs=1.0)
    # The wall clock is ahead of the sample timeline by precisely the gap.
    drift_s = (resumed.t_start_monotonic - before[0].t_start_monotonic) - (
        (resumed.sample_index - before[0].sample_index) / RATE
    )
    assert drift_s == pytest.approx(2.0, abs=1e-3)
    assert not after[1].discontinuity  # flagged once, not forever


def test_a_partial_window_is_discarded_at_a_gap_not_padded():
    reframer = make(chunk_ms=100)
    feed(reframer, ramp(2000), block=2000)  # one window out, 400 samples pending

    lost = reframer.mark_discontinuity()

    assert lost == 400
    assert reframer.pending_samples == 0
    after = feed(reframer, ramp(1600, start=99), block=1600, t0=10.0)
    # The discarded fragment is reported as lost audio, never fabricated.
    assert after[0].gap_ms >= 400 * 1000 / RATE
    assert np.array_equal(after[0].samples, ramp(1600, start=99))


def test_eof_pads_the_tail_and_says_so():
    reframer = make(chunk_ms=100)
    feed(reframer, ramp(2000), block=2000)

    tail = reframer.flush()

    assert len(tail) == 1
    chunk = tail[0]
    assert chunk.partial
    assert chunk.n_samples == 1600  # shape never varies
    assert chunk.valid_samples == 400
    assert np.array_equal(chunk.valid, ramp(400, start=1600))
    assert np.all(chunk.samples[400:] == 0.0)


def test_eof_does_not_re_emit_pure_overlap():
    reframer = make(chunk_ms=100, overlap_ms=50)
    hop = reframer.config.hop_samples
    # Land exactly on a window boundary: what's left is overlap already seen.
    feed(reframer, ramp(hop + reframer.config.chunk_samples), block=400)
    pending_before = reframer.pending_samples

    assert pending_before == reframer.config.overlap_samples
    assert reframer.flush() == []


def test_eof_with_nothing_pending_emits_nothing():
    reframer = make(chunk_ms=100)
    feed(reframer, ramp(1600), block=1600)
    assert reframer.flush() == []


def test_loop_wrap_keeps_the_media_timeline_continuous():
    reframer = make(chunk_ms=100)
    first = feed(reframer, ramp(3200), block=1600, t0=0.0)

    reframer.mark_discontinuity(reanchor=False)  # what loop=True does
    second = feed(reframer, ramp(3200), block=1600, t0=99.0)

    wrapped = second[0]
    assert wrapped.discontinuity
    assert wrapped.sample_index == 3200
    # No re-anchor: the timeline keeps running on the media clock rather than
    # jumping to the (meaningless) wall time of the re-open.
    assert wrapped.t_start_monotonic - first[0].t_start_monotonic == pytest.approx(0.2)


def test_multichannel_windows_keep_their_shape():
    reframer = make(chunk_ms=100, channels=2)
    data = np.repeat(ramp(3200)[:, None], 2, axis=1)

    chunks = reframer.push(data, 0.0)

    assert chunks[0].samples.shape == (1600, 2)
    assert np.array_equal(chunks[0].samples[:, 0], chunks[0].samples[:, 1])
