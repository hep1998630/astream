"""The int16/float32 rules — the bug class this package exists to prevent."""

from __future__ import annotations

import numpy as np
import pytest

from astream.convert import (
    downmix,
    ensure_format,
    ensure_layout,
    float32_to_int16,
    from_bytes,
    int16_to_float32,
)
from astream.types import ConfigError


def test_int16_rails_land_inside_the_contract():
    rails = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    out = int16_to_float32(rails)

    assert out.dtype == np.float32
    assert out[0] == -1.0  # exactly, not -1.000031 (which /32767 would give)
    assert out[2] == 0.0  # no DC offset
    assert out[-1] == pytest.approx(32767 / 32768, abs=1e-9)
    assert np.all(np.abs(out) <= 1.0)


def test_full_scale_never_clips_for_any_int16_value():
    every = np.arange(-32768, 32768, dtype=np.int16)
    out = int16_to_float32(every)

    assert np.all(out >= -1.0)
    assert np.all(out <= 1.0)
    # Scaling by a power of two is exact, so the mapping stays strictly
    # monotonic: no two distinct int16 values collapse onto one float.
    assert np.all(np.diff(out) > 0)


def test_silence_stays_silent():
    assert int16_to_float32(np.zeros(64, dtype=np.int16)).sum() == 0.0
    assert float32_to_int16(np.zeros(64, dtype=np.float32)).sum() == 0


def test_int16_round_trip_is_lossless():
    every = np.arange(-32768, 32768, dtype=np.int16)
    assert np.array_equal(float32_to_int16(int16_to_float32(every)), every)


def test_float_to_int16_clamps_instead_of_wrapping():
    hot = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    out = float32_to_int16(hot)

    assert out.dtype == np.int16
    assert out[0] == -32768
    assert out[-1] == 32767  # +1.0 * 32768 would wrap to -32768 without the clamp
    assert out[2] == 0


def test_float_to_int16_rounds_symmetrically():
    # Rounding to nearest keeps the error under half an LSB and, being
    # symmetric about zero, introduces no DC offset.
    values = np.array([0.4 / 32768, -0.4 / 32768, 0.6 / 32768, -0.6 / 32768], dtype=np.float32)
    out = float32_to_int16(values)
    assert out.tolist() == [0, 0, 1, -1]


def test_ensure_format_is_a_no_op_when_already_right():
    data = np.zeros(8, dtype=np.float32)
    assert ensure_format(data, "float32") is data


def test_ensure_layout_deinterleaves_and_flattens():
    interleaved = np.arange(6, dtype=np.float32)

    stereo = ensure_layout(interleaved, 2)
    assert stereo.shape == (3, 2)
    assert stereo[1].tolist() == [2.0, 3.0]

    assert ensure_layout(np.zeros((4, 1), dtype=np.float32), 1).shape == (4,)
    assert ensure_layout(interleaved, 1) is interleaved


def test_ensure_layout_rejects_a_partial_frame():
    with pytest.raises(ValueError):
        ensure_layout(np.zeros(5, dtype=np.float32), 2)


def test_downmix_averages_rather_than_sums():
    stereo = np.array([[1.0, 1.0], [1.0, -1.0], [0.5, 0.0]], dtype=np.float32)
    mono = downmix(stereo, 1)

    assert mono.shape == (3,)
    # Summing would give 2.0 here and clip; averaging keeps the bound.
    assert mono.tolist() == [1.0, 0.0, 0.25]
    assert np.all(np.abs(mono) <= 1.0)


def test_downmix_of_int16_does_not_overflow():
    loud = np.full((4, 2), 32000, dtype=np.int16)
    mono = downmix(loud, 1)

    assert mono.dtype == np.int16
    assert np.all(mono == 32000)  # not a wrapped negative


def test_downmix_to_many_channels_is_refused():
    with pytest.raises(ConfigError):
        downmix(np.zeros((4, 2), dtype=np.float32), 3)


def test_from_bytes_reads_little_endian_pcm():
    source = np.array([-32768, 0, 32767], dtype="<i2")
    out = from_bytes(source.tobytes(), "int16")

    assert out.dtype == np.int16
    assert out.tolist() == [-32768, 0, 32767]
    # A copy: the caller's buffer is typically unmapped straight after.
    assert not out.flags.writeable or out.base is None
