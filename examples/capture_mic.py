"""Capture from a microphone.

    python examples/capture_mic.py
    python examples/capture_mic.py --element alsasrc --device hw:1,0

``autoaudiosrc`` lets GStreamer pick PulseAudio / ALSA / PipeWire per host; use
``--element``/``--device`` when a specific card matters (containers, edge
boxes).
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from astream import AudioStream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--element", default="autoaudiosrc")
    parser.add_argument("--device", default=None)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    stream = AudioStream(
        "mic", mic_element=args.element, device=args.device, chunk_ms=args.chunk_ms
    )
    wanted = int(args.seconds * 1000 / args.chunk_ms)
    with stream:
        for n, chunk in enumerate(stream):
            rms = float(np.sqrt(np.mean(chunk.valid.astype(np.float64) ** 2)))
            bar = "#" * int(min(1.0, rms * 20) * 40)
            print(f"{chunk.t_start_wall:.2f} {rms:6.4f} |{bar:<40}|")
            if n + 1 >= wanted:
                break
        print(stream.health)

    return 0


if __name__ == "__main__":
    sys.exit(main())
