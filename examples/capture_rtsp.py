"""Capture the audio track of an RTSP camera, with automatic reconnection.

    python examples/capture_rtsp.py rtsp://camera:8554/main

Pull the cable while this runs: the loop keeps going, one chunk is flagged
``DISCONTINUITY`` when audio resumes, and the health line accounts for it.
"""

from __future__ import annotations

import argparse
import logging
import sys

from astream import AudioStream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--report-every", type=int, default=30)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    with AudioStream(args.url, chunk_ms=args.chunk_ms) as stream:
        for n, chunk in enumerate(stream):
            if chunk.discontinuity:
                print(f"!! gap of {chunk.gap_ms:.0f} ms before chunk {chunk.sequence}")
            if n % args.report_every == 0:
                print(stream.health)

    return 0


if __name__ == "__main__":
    sys.exit(main())
