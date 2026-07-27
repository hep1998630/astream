"""Health as structured data — ready for whatever exports metrics.

    python examples/health_metrics.py rtsp://camera:8554/main

``astream`` has no metrics client and no export format: it hands over plain
dictionaries and lets the application decide where they go.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from astream import AudioStream


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--every", type=float, default=5.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    with AudioStream(args.source, chunk_ms=320) as stream:
        deadline = time.monotonic() + args.seconds
        next_report = time.monotonic()
        while time.monotonic() < deadline:
            if stream.read(timeout=1.0) is None and stream.state.is_terminal:
                break
            if time.monotonic() >= next_report:
                next_report += args.every
                print(json.dumps(stream.health.to_dict(), indent=2))

        print(stream.health)

    return 0


if __name__ == "__main__":
    sys.exit(main())
