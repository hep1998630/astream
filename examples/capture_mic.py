"""Capture from a microphone and print per-chunk RMS.

Basic usage on a host with a working audio stack::

    python examples/capture_mic.py
    python examples/capture_mic.py --element alsasrc --device hw:1,0

``autoaudiosrc`` lets GStreamer pick PulseAudio / ALSA / PipeWire per host; use
``--element`` / ``--device`` when a specific card matters (containers, edge
boxes).

Running in Docker Compose
=========================
The mic is owned by the host, so the container has to bridge into the host's
audio stack. Add a *profile-gated* service so it never starts during a normal
``docker compose run --rm app`` or CI run on a box with no sound card.

Pick the route first. On the host, run ``pactl info``: if it prints server
details a sound server owns the mic -> use the PulseAudio route; if ``pactl`` is
missing or errors (headless, no server) -> use the ALSA route. ALSA capture is
exclusive, so passing the raw device while PipeWire holds the mic fails with
"device busy".

PulseAudio / PipeWire route (typical desktop)::

    mic:
      image: astream:test
      profiles: ["mic"]
      environment:
        PULSE_SERVER: unix:/run/user/${HOST_UID}/pulse/native
      volumes:
        - ../:/app
        - /run/user/${HOST_UID}/pulse/native:/run/user/${HOST_UID}/pulse/native
        - ${HOME}/.config/pulse/cookie:/root/.config/pulse/cookie:ro
      command: ["python3", "examples/capture_mic.py", "--seconds", "5"]

    # $UID is read-only in bash, so export it under another name:
    HOST_UID=$(id -u) docker compose --profile mic run --rm mic

No ``--element`` / ``--device`` needed: ``autoaudiosrc`` resolves to
``pulsesrc`` and finds the default source through the socket. ``pulsesrc`` ships
in ``gstreamer1.0-pulseaudio`` (separate from plugins-good) -- without it,
autoaudiosrc silently falls back to ALSA inside the container and the socket
does nothing. If ``~/.config/pulse/cookie`` doesn't exist (some PipeWire-only
setups), drop that volume line; the user-owned socket is usually enough.

ALSA device route (headless / no sound server)::

    mic:
      image: astream:test
      profiles: ["mic"]
      devices:
        - /dev/snd:/dev/snd
      group_add:
        - audio
      volumes:
        - ../:/app
      command: ["python3", "examples/capture_mic.py",
                "--element", "alsasrc", "--device", "hw:1,0", "--seconds", "5"]

    docker compose --profile mic run --rm mic

``hw:1,0`` (card 1, device 0) is a placeholder -- find the real card with
``arecord -l`` inside the container. ``group_add: audio`` matches by GID
*number*, not name; on permission-denied for ``/dev/snd`` use the host's numeric
audio GID (``getent group audio | cut -d: -f3``), or drop ``group_add`` if the
image runs as root.

macOS / Windows have no device passthrough (the container runs in a Linux VM);
use PulseAudio over TCP instead.

Reading the output: moving RMS numbers and bars that twitch when you speak mean
it works. A steady ``0.0000`` means the pipeline runs but captures silence --
wrong source, a muted / zero-gain input, or (ALSA) a device that isn't the mic.
The ``stream.health`` line printed at the end confirms whether buffers flowed.
"""

from __future__ import annotations

import argparse
import logging
import sys

import numpy as np

from astream import AudioStream


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture from a microphone and print per-chunk RMS levels.",
    )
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