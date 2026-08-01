"""Plug your own VAD into astream — the model stays in *your* application.

``AudioStream(vad=...)`` accepts anything with two methods::

    def should_emit(self, chunk: AudioChunk) -> bool: ...
    def reset(self) -> None: ...

``VADGate`` is a ``runtime_checkable`` Protocol, so this is *structural*: you do
not subclass it, import it, or register anything. astream never imports your
module and never sees your model, which is what keeps ``torch`` /
``onnxruntime`` / ``webrtcvad`` in your application's requirements and out of
this package's (astream declares no runtime dependencies at all).

Run it::

    python examples/custom_vad.py                  # generated tone/silence fixture
    python examples/custom_vad.py /path/audio.wav
    python examples/custom_vad.py mic

The gate below is a deliberate stand-in so this runs with nothing but numpy.
Real integrations for silero and webrtcvad are at the bottom of this file.

What astream guarantees
=======================
- ``should_emit`` is called exactly once per window, in order.
- A suppressed chunk counts as ``chunks_gated`` — never as ``samples_dropped``,
  and never as a ``discontinuity``. Gating is a consumer's choice, not a
  transport failure, and the distinction is what keeps health honest.
- ``sample_index`` keeps counting through gated windows, so a hit still maps to
  true media time.
- ``reset()`` is called at every break in the audio: a reconnect, a source gap,
  a ``loop=True`` wrap — and **once at the start of a real stream**, because
  GStreamer flags the first buffer of a stream ``DISCONT`` (it is, by
  definition, not continuous with anything). So write ``reset()`` to be safe
  before a single sample has been seen; it is not a signal that audio was lost.

What you must guarantee
=======================
``should_emit`` runs **on the reader thread**, synchronously, before the chunk
is queued. Blocking it stalls the transport, and for a live source that means
lost audio: live sources drop their oldest chunk rather than block. Keep
inference well under one chunk of wall time (320 ms at the defaults) and never
load a model inside the call.

``StreamManager`` runs one thread per source, so give each stream its own gate
instance unless yours is genuinely thread-safe.

Frame sizes
===========
Models want fixed frame sizes; a chunk is normally several of them. At the
default ``chunk_ms=320`` and 16 kHz a chunk is **5120 samples**::

    silero v5        512 samples  -> 5120 / 512 = 10     exact
    webrtcvad 10 ms  160 samples  -> 5120 / 160 = 32     exact
    webrtcvad 20 ms  320 samples  -> 5120 / 320 = 16     exact
    webrtcvad 30 ms  480 samples  -> 5120 / 480 = 10.67  leaves a remainder

Slice the chunk into frames and aggregate. Pick a ``chunk_ms`` that divides
evenly by your model's frame, or accept that the remainder goes unexamined.

Use ``chunk.valid``, not ``chunk.samples``: at EOF the final window is
zero-padded, and showing a model that padding makes it judge fabricated
silence. Note it is a *view* — ``.copy()`` before handing it to anything that
retains the buffer.
"""

from __future__ import annotations

import argparse
import logging
import sys
import wave

import numpy as np

from astream import AudioStream

RATE = 16000


class EnvelopeVAD:
    """A stand-in for a real model: no astream base class, no registration.

    It slices each chunk into fixed frames and asks a "model" for a per-frame
    speech probability, exactly as silero or webrtcvad would be driven. The
    scoring function is trivial on purpose — the point is the *plumbing*, not
    the detector.
    """

    def __init__(self, *, frame_samples: int = 512, threshold: float = 0.5) -> None:
        self.frame_samples = frame_samples
        self.threshold = threshold
        # Counters so the run below can show the contract being honoured.
        self.calls = 0
        self.resets = 0

    def _score(self, frame: np.ndarray) -> float:
        """Stands in for ``model(torch.from_numpy(frame)).item()``."""
        return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) * 8.0)

    def should_emit(self, chunk) -> bool:
        self.calls += 1
        audio = chunk.valid  # not .samples: the EOF tail is zero-padded
        n = self.frame_samples
        best = 0.0
        for start in range(0, len(audio) - n + 1, n):
            best = max(best, self._score(audio[start : start + n]))
            if best >= self.threshold:
                return True  # one voiced frame is enough; stop early
        return False

    def reset(self) -> None:
        """Drop state carried across chunks — the audio is no longer contiguous.

        Called before any audio has arrived too (the first buffer of a stream
        is flagged discontinuous), so it must not assume prior state.
        """
        self.resets += 1


def make_fixture(path: str) -> float:
    """Write 7 s of alternating speech-level tone and digital silence."""
    parts, speech_s = [], 0.0
    for kind, secs in [("loud", 2.0), ("quiet", 3.0), ("loud", 2.0)]:
        n = int(secs * RATE)
        if kind == "loud":
            t = np.arange(n) / RATE
            parts.append((0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32))
            speech_s += secs
        else:
            parts.append(np.zeros(n, dtype=np.float32))
    audio = np.concatenate(parts)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes((audio * 32767).astype(np.int16).tobytes())
    return speech_s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", nargs="?", default=None,
                        help="file path, 'mic', or omit for a generated fixture")
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--frame-samples", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="how long to read a live source")
    parser.add_argument("--element", default="autoaudiosrc")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")

    source = args.source
    if source is None:
        source = "/tmp/astream_custom_vad.wav"
        speech_s = make_fixture(source)
        print(f"fixture: 7.0s total, {speech_s:.1f}s of it above the threshold\n")

    gate = EnvelopeVAD(frame_samples=args.frame_samples, threshold=args.threshold)
    per_chunk = args.chunk_ms * RATE // 1000
    frames, remainder = divmod(per_chunk, args.frame_samples)
    print(f"chunk = {per_chunk} samples = {frames} frames of {args.frame_samples}"
          + (f" (+{remainder} unexamined)" if remainder else " (exact)"))

    stream = AudioStream(
        source, chunk_ms=args.chunk_ms, vad=gate,
        mic_element=args.element, device=args.device,
    )
    delivered = []
    with stream:
        if source == "mic":
            import time
            deadline = time.monotonic() + args.seconds
            while time.monotonic() < deadline:
                chunk = stream.read(timeout=0.5)
                if chunk is not None:
                    delivered.append(chunk)
                elif stream.state.is_terminal:
                    break
        else:
            delivered = list(stream)

    health = stream.health
    total = health.chunks_emitted + health.chunks_gated
    print(f"\n  should_emit() calls : {gate.calls}")
    print(f"  delivered           : {len(delivered)}")
    print(f"  chunks_gated        : {health.chunks_gated}")
    print(f"  reset() calls       : {gate.resets}   "
          f"(1 = stream start; more means breaks: {health.gap_count} gaps, "
          f"{health.reconnect_count} reconnects)")

    print("\n--- the contract ---")
    print(f"  every window judged exactly once : {total} == {gate.calls} "
          f"-> {total == gate.calls}")
    print(f"  gating is not loss               : samples_dropped="
          f"{health.samples_dropped}")
    print(f"  gating is not a break            : "
          f"{sum(c.discontinuity for c in delivered)} discontinuities")
    if delivered:
        hop = stream.config.hop_samples
        on_grid = all(c.sample_index % hop == 0 for c in delivered)
        print(f"  timeline intact                  : indices on the hop grid "
              f"-> {on_grid}")
        print(f"  delivered media time             : "
              f"{delivered[0].sample_index / RATE:.2f}s .. "
              f"{delivered[-1].sample_index / RATE:.2f}s")
    print(f"\n{health}")
    return 0


# ---------------------------------------------------------------------------
# Real integrations — reference only; neither library is a dependency here.
# ---------------------------------------------------------------------------
#
# silero (stateful: an RNN whose hidden state must be dropped at a break)
#
#     import torch
#
#     class SileroGate:
#         def __init__(self, threshold=0.5):
#             self.model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad")
#             self.threshold = threshold
#
#         def should_emit(self, chunk) -> bool:
#             audio = chunk.valid
#             for i in range(0, len(audio) - 511, 512):
#                 frame = torch.from_numpy(audio[i:i + 512].copy())
#                 if self.model(frame, 16000).item() >= self.threshold:
#                     return True
#             return False
#
#         def reset(self) -> None:
#             self.model.reset_states()
#
# webrtcvad (stateless across calls, but wants int16 bytes)
#
#     import webrtcvad
#     from astream.convert import float32_to_int16
#
#     class WebRTCGate:
#         def __init__(self, aggressiveness=2, frame_ms=20):
#             self.vad = webrtcvad.Vad(aggressiveness)
#             self.n = 16000 * frame_ms // 1000
#
#         def should_emit(self, chunk) -> bool:
#             pcm = float32_to_int16(chunk.valid)
#             return any(
#                 self.vad.is_speech(pcm[i:i + self.n].tobytes(), 16000)
#                 for i in range(0, len(pcm) - self.n + 1, self.n)
#             )
#
#         def reset(self) -> None:
#             pass
#
# Use `astream.convert.float32_to_int16` rather than multiplying by 32767 by
# hand: the 32768/32767 asymmetry is precisely the bug the canonical PCM
# contract exists to prevent, and re-deriving it here reintroduces it. If the
# stream is opened with `format="int16"`, `chunk.valid` is already int16 and no
# conversion is needed at all.

if __name__ == "__main__":
    sys.exit(main())
