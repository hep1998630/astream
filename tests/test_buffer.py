"""Ring buffer and pre-roll: the "audio before the trigger" question."""

from __future__ import annotations

import numpy as np
import pytest

from astream.buffer import AudioBuffer
from astream.types import AudioChunk, ConfigError

from conftest import ramp

RATE = 16000


def chunk(index: int, data: np.ndarray, *, valid: int | None = None, **kwargs) -> AudioChunk:
    return AudioChunk(
        samples=data,
        sample_rate=RATE,
        channels=1,
        sample_index=index,
        t_start_wall=1000.0 + index / RATE,
        t_start_monotonic=index / RATE,
        discontinuity=kwargs.pop("discontinuity", False),
        valid_samples=-1 if valid is None else valid,
        **kwargs,
    )


def test_capacity_and_emptiness():
    buf = AudioBuffer(seconds=0.5)

    assert buf.capacity_samples == 8000
    assert buf.available_samples == 0
    assert buf.preroll(1.0).shape == (0,)


def test_preroll_returns_exactly_the_last_n_seconds():
    buf = AudioBuffer(seconds=1.0)
    buf.write(ramp(RATE * 3))  # three times capacity: wraps twice

    out = buf.preroll(0.25)

    assert out.shape == (4000,)
    assert np.array_equal(out, ramp(RATE * 3)[-4000:])
    assert buf.available_samples == RATE


def test_preroll_is_clamped_to_what_is_held():
    buf = AudioBuffer(seconds=1.0)
    buf.write(ramp(1000))

    assert buf.preroll(5.0).shape == (1000,)


def test_overlapping_chunks_are_written_once():
    buf = AudioBuffer(seconds=2.0)
    data = ramp(4800)
    hop, window = 1200, 1600

    for i in range(0, len(data) - window + 1, hop):
        buf.append(chunk(i, data[i : i + window]))

    stored = buf.snapshot()
    # Every sample present exactly once, in order, despite 400-sample overlaps.
    assert np.array_equal(stored, data[: len(stored)])
    assert len(stored) == 4000  # windows at 0/1200/2400, the last ending at 4000


def test_a_hole_in_the_timeline_is_zero_filled():
    buf = AudioBuffer(seconds=2.0)
    buf.append(chunk(0, ramp(1600)))
    # 1600 samples never arrived (dropped under load).
    buf.append(chunk(3200, ramp(1600, start=3200), discontinuity=True))

    stored = buf.snapshot()

    assert len(stored) == 4800  # the hole still occupies its 100 ms
    assert np.all(stored[1600:3200] == 0.0)
    assert np.array_equal(stored[3200:], ramp(1600, start=3200))


def test_eof_padding_is_not_stored():
    buf = AudioBuffer(seconds=1.0)
    padded = np.concatenate((ramp(400), np.zeros(1200, dtype=np.float32)))

    buf.append(chunk(0, padded, valid=400, partial=True))

    assert buf.available_samples == 400
    assert np.array_equal(buf.snapshot(), ramp(400))


def test_a_stale_chunk_is_ignored():
    buf = AudioBuffer(seconds=1.0)
    buf.append(chunk(0, ramp(1600)))
    buf.append(chunk(0, ramp(1600)))  # replayed

    assert buf.available_samples == 1600


def test_read_since_reports_where_it_actually_starts():
    buf = AudioBuffer(seconds=0.1)  # 1600 samples
    buf.append(chunk(0, ramp(1600)))
    buf.append(chunk(1600, ramp(1600, start=1600)))

    data, start = buf.read_since(0)

    assert start == 1600  # the first window has already been overwritten
    assert np.array_equal(data, ramp(1600, start=1600))

    data, start = buf.read_since(3000)
    assert (start, len(data)) == (3000, 200)


def test_a_single_write_larger_than_capacity_keeps_the_newest():
    buf = AudioBuffer(seconds=0.1)
    buf.write(ramp(5000))

    assert np.array_equal(buf.snapshot(), ramp(5000)[-1600:])


def test_clear_resets_the_timeline():
    buf = AudioBuffer(seconds=1.0)
    buf.write(ramp(1000))
    buf.clear()

    assert buf.available_samples == 0
    assert buf.newest_index == 0


def test_mismatched_chunk_is_refused():
    buf = AudioBuffer(seconds=1.0, sample_rate=8000)
    with pytest.raises(ConfigError):
        buf.append(chunk(0, ramp(100)))


def test_stereo_buffer_keeps_frames_together():
    buf = AudioBuffer(seconds=1.0, channels=2)
    frames = np.repeat(ramp(1000)[:, None], 2, axis=1)

    buf.write(frames)

    assert buf.snapshot().shape == (1000, 2)
    assert buf.preroll(0.01).shape == (160, 2)


def test_invalid_geometry_is_refused():
    with pytest.raises(ConfigError):
        AudioBuffer(seconds=0)
    with pytest.raises(ConfigError):
        AudioBuffer(seconds=1.0, channels=0)
