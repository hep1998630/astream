"""Many sources at once, queue mode — one consumer loop, N sources.

    python examples/multi_stream_queue.py /data/a.wav /data/b.wav

The queue is bounded and drops under load rather than blocking the transport,
so a slow consumer costs history, never liveness.
"""

from __future__ import annotations

import argparse
import logging
import sys

from astream import StreamManager


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--queue-size", type=int, default=64)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    with StreamManager(queue_size=args.queue_size) as manager:
        for index, source in enumerate(args.sources):
            manager.add(source, name=f"src{index}")

        for name, chunk in manager:
            print(
                f"{name:8s} idx={chunk.sample_index:<9d} "
                f"peak={abs(chunk.samples).max():.3f}"
                + (" DISCONTINUITY" if chunk.discontinuity else "")
            )

        print(manager.aggregate_health())

    return 0


if __name__ == "__main__":
    sys.exit(main())
