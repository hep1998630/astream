"""Many sources at once, callback mode.

    python examples/multi_stream_callback.py rtsp://cam1:8554/audio mic /data/x.wav

Each source gets its own worker thread and its own reconnect policy; a source
that dies is counted in its own health and leaves the others alone.
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time

from astream import AudioChunk, StreamManager


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    counts: dict[str, int] = {}
    lock = threading.Lock()

    def on_chunk(name: str, chunk: AudioChunk) -> None:
        # Runs on that source's worker thread — keep it short, and remember
        # that anything raised here is logged and counted, not fatal.
        with lock:
            counts[name] = counts.get(name, 0) + 1

    with StreamManager(on_chunk=on_chunk) as manager:
        for index, source in enumerate(args.sources):
            manager.add(source, name=f"src{index}")

        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            time.sleep(2.0)
            with lock:
                print({name: n for name, n in sorted(counts.items())})
            print(manager.aggregate_health())

    return 0


if __name__ == "__main__":
    sys.exit(main())
