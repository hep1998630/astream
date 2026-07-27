"""Decode a file to canonical PCM.

    python examples/capture_file.py /path/to/audio.mp3
    python examples/capture_file.py /path/to/audio.wav --realtime

Files stream as fast as the consumer takes them by default (batch / ASR
evaluation); ``--realtime`` paces them to the wall clock to exercise the
streaming path instead.
"""

from __future__ import annotations

import argparse
import logging
import sys

from astream import AudioStream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--overlap-ms", type=int, default=0)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--limit", type=int, default=10, help="chunks to print (0 = all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    with AudioStream(
        args.path,
        chunk_ms=args.chunk_ms,
        overlap_ms=args.overlap_ms,
        realtime=args.realtime or None,
    ) as stream:
        for n, chunk in enumerate(stream):
            if args.limit and n < args.limit:
                print(
                    f"{n:4d} idx={chunk.sample_index:<9d} "
                    f"t={chunk.t_start_wall:.3f} "
                    f"shape={chunk.samples.shape} "
                    f"peak={abs(chunk.samples).max():.3f}"
                    + (f" partial({chunk.valid_samples})" if chunk.partial else "")
                    + (" DISCONTINUITY" if chunk.discontinuity else "")
                )
        print(stream.health)

    return 0


if __name__ == "__main__":
    sys.exit(main())
