"""PCM conversion primitives — pure functions, no state, no I/O.

This module exists because getting ``int16 -> float32`` subtly wrong,
independently, in two codebases is exactly the class of bug ``astream`` was
created to eliminate. The rules are stated once, here, and asserted in
``tests/test_convert.py``.
"""

from __future__ import annotations

import numpy as np

from .types import ConfigError

__all__ = [
    "FORMATS",
    "INT16_SCALE",
    "downmix",
    "dtype_for",
    "ensure_format",
    "ensure_layout",
    "float32_to_int16",
    "from_bytes",
    "int16_to_float32",
]

#: The scale factor for int16 <-> float32. See :func:`int16_to_float32`.
INT16_SCALE = 32768.0

#: Public formats a stream can deliver.
FORMATS = ("float32", "int16")

_DTYPES = {"float32": np.float32, "int16": np.int16}

#: GStreamer ``audio/x-raw`` format names for each public format.
GST_FORMATS = {"float32": "F32LE", "int16": "S16LE"}


def dtype_for(fmt: str) -> np.dtype:
    """Map a public format name to its numpy dtype."""
    try:
        return np.dtype(_DTYPES[fmt])
    except KeyError:
        raise ConfigError(f"format must be one of {FORMATS}, got {fmt!r}") from None


def int16_to_float32(samples: np.ndarray) -> np.ndarray:
    """Scale int16 PCM to float32 in ``[-1.0, 1.0]``.

    Divides by **32768**, not 32767. int16 spans ``[-32768, 32767]``, so:

    * ``/32768`` maps that to ``[-1.0, +0.999969]`` — inside the contract,
      never clipped, and exact (32768 is a power of two, so the scaling is
      lossless in binary floating point).
    * ``/32767`` would map -32768 to ``-1.000031``: outside the documented
      range, and it silently breaks consumers that assume ``|x| <= 1``.

    The asymmetry is real and is *supposed* to be visible: full-scale positive
    is one LSB short of full-scale negative in the source data too. Correcting
    for it (e.g. by offsetting) would introduce a DC offset, which is worse.
    """
    if samples.dtype == np.float32:
        return samples
    return np.multiply(samples, np.float32(1.0 / INT16_SCALE), dtype=np.float32)


def float32_to_int16(samples: np.ndarray) -> np.ndarray:
    """Scale float32 PCM in ``[-1.0, 1.0]`` back to int16.

    Multiplies by 32768 (the inverse of :func:`int16_to_float32`), rounds
    half-to-even, then clamps to the int16 range. Rounding to nearest keeps the
    error at most half an LSB and is symmetric about zero, so no DC offset is
    introduced; the final clamp is what prevents ``+1.0`` from wrapping to
    -32768.
    """
    if samples.dtype == np.int16:
        return samples
    scaled = np.rint(samples.astype(np.float32, copy=False) * INT16_SCALE)
    np.clip(scaled, -INT16_SCALE, INT16_SCALE - 1.0, out=scaled)
    return scaled.astype(np.int16)


def ensure_format(samples: np.ndarray, fmt: str) -> np.ndarray:
    """Convert ``samples`` to the public format ``fmt``, if it isn't already."""
    dtype = dtype_for(fmt)
    if samples.dtype == dtype:
        return samples
    if dtype == np.float32:
        if samples.dtype == np.int16:
            return int16_to_float32(samples)
        return samples.astype(np.float32, copy=False)
    return float32_to_int16(samples.astype(np.float32, copy=False))


def ensure_layout(samples: np.ndarray, channels: int) -> np.ndarray:
    """Normalize array shape: ``(n,)`` for mono, ``(n, channels)`` otherwise.

    Accepts interleaved 1-D input for multi-channel audio (as decoders produce
    it) and de-interleaves it.
    """
    if channels < 1:
        raise ConfigError(f"channels must be >= 1, got {channels}")
    if samples.ndim == 1:
        if channels == 1:
            return samples
        if samples.shape[0] % channels:
            raise ValueError(
                f"{samples.shape[0]} interleaved samples is not a whole number "
                f"of {channels}-channel frames"
            )
        return samples.reshape(-1, channels)
    if samples.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D samples, got {samples.ndim}-D")
    if samples.shape[1] != channels:
        raise ValueError(
            f"expected {channels} channels, got array of shape {samples.shape}"
        )
    if channels == 1:
        return samples.reshape(-1)
    return samples


def downmix(samples: np.ndarray, channels: int) -> np.ndarray:
    """Reduce multi-channel audio to ``channels``.

    Only downmix-to-mono is supported (the canonical case); it averages the
    channels, which preserves the ``[-1, 1]`` bound without attenuating a
    correlated signal the way summing-and-clipping would.
    """
    if samples.ndim == 1 or samples.shape[1] == channels:
        return ensure_layout(samples, channels)
    if channels != 1:
        raise ConfigError(
            f"cannot mix {samples.shape[1]} channels down to {channels}; "
            "only mono downmix is supported"
        )
    src = samples
    if src.dtype == np.int16:
        # Average in float to avoid intermediate int overflow, then come back.
        return float32_to_int16(int16_to_float32(src).mean(axis=1))
    return src.mean(axis=1, dtype=np.float32)


def from_bytes(buf: bytes | bytearray | memoryview, fmt: str, channels: int = 1) -> np.ndarray:
    """Interpret raw little-endian PCM bytes as a canonical array.

    Used by transport backends that hand over an appsink/device buffer. The
    result is a *copy*, because the caller's buffer is typically unmapped
    immediately afterwards.
    """
    dtype = dtype_for(fmt)
    flat = np.frombuffer(bytes(buf), dtype=dtype.newbyteorder("<"))
    return ensure_layout(np.array(flat, dtype=dtype, copy=True), channels)
