"""Pre-roll: the audio from *before* a trigger fired.

    python examples/preroll_trigger.py /data/meeting.wav

The trigger here is a crude loudness threshold standing in for whatever the
layer above ``astream`` actually does (keyword spotting, an ASR hypothesis).
The point is the ring buffer: when something fires, the seconds *preceding* it
are already in hand.
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from astream import AudioBuffer, AudioStream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--preroll", type=float, default=5.0)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    buffer = AudioBuffer(seconds=args.preroll * 2)

    with AudioStream(args.source, chunk_ms=320) as stream:
        for chunk in stream:
            buffer.append(chunk)

            if float(np.abs(chunk.valid).max()) < args.threshold:
                continue

            evidence = buffer.preroll(args.preroll)
            print(
                f"trigger at {chunk.t_start_wall:.3f} "
                f"(sample {chunk.sample_index}): "
                f"{len(evidence) / chunk.sample_rate:.2f}s of pre-roll in hand"
            )
            # Hand `evidence` to the speech layer here — astream's job ends
            # with delivering the samples.
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())
