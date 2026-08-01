"""Capture from a microphone and print per-chunk RMS.

Basic usage on a host with a working audio stack::

    python examples/capture_mic.py
    python examples/capture_mic.py --element alsasrc --device hw:1,0

Voice-activity gating
=====================
The gate is off by default. Turn it on and near-silence stops being delivered;
suppressed windows are counted as ``chunks_gated`` in the health line, never as
loss, and ``sample_index`` keeps counting so the timeline stays true::

    python examples/capture_mic.py --measure-floor --seconds 5
    python examples/capture_mic.py --vad --vad-threshold -35

**Measure before you set a threshold.** dBFS is only meaningful relative to the
noise floor of the room and the gain of the mic, and the default -45 dBFS is
deliberately conservative -- it is there to drop dead air, so it passes anything
audible. On a laptop with mic boost at +30 dB the floor sits near -38 dBFS,
which is *above* that default, and the gate then passes everything and looks
broken. It is not: the threshold is simply below the room. ``--measure-floor``
samples the room with the gate off and prints a threshold that clears it.

An energy gate measures loudness, not speech, so steady noise passes it by
design. Where that is not good enough, a model-based VAD (silero, webrtcvad)
satisfies the same ``VADGate`` protocol from the speech layer above astream and
never becomes a dependency here.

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
import math
import sys
import time

import numpy as np

from astream import AudioStream
from astream.vad import EnergyVAD


def measure_floor(args) -> int:
    """Sample the room with the gate off and recommend a threshold.

    A dBFS number only means something relative to the noise floor of *this*
    room, at *this* mic gain. The same laptop reads about -55 dBFS with mic
    boost off and about -38 dBFS with it at +30 dB, so a threshold copied from
    another deployment is a coin flip. Measure, then set.
    """
    print(f"measuring the noise floor for {args.seconds:.0f}s — keep quiet...\n")
    stream = AudioStream(
        "mic", mic_element=args.element, device=args.device, chunk_ms=args.chunk_ms
    )
    levels: list[float] = []
    with stream:
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            chunk = stream.read(timeout=0.5)
            if chunk is not None:
                level = EnergyVAD.rms_dbfs(chunk.valid)
                if math.isfinite(level):
                    levels.append(level)

    if not levels:
        print("no audio captured — check the device before calibrating")
        print(stream.health)
        return 1

    levels.sort()

    def pct(p: float) -> float:
        return levels[min(len(levels) - 1, int(p * len(levels)))]

    # The gate must sit above what the room does when nobody is talking. The
    # 95th percentile is the quiet room's own ceiling; a few dB of headroom on
    # top keeps a passing car from opening the gate.
    floor, ceiling = pct(0.50), pct(0.95)
    recommended = round(ceiling + 3.0)
    print(f"  chunks measured : {len(levels)}")
    print(f"  median          : {floor:7.1f} dBFS")
    print(f"  95th percentile : {ceiling:7.1f} dBFS")
    print(f"  loudest         : {levels[-1]:7.1f} dBFS")
    print(f"\n  recommended: --vad --vad-threshold {recommended:.0f}")
    print(
        "\n  Re-run with that threshold and speak: passed chunks should appear "
        "only while\n  you talk. If the room is noisy the gate cannot help much"
        " — an energy gate\n  measures loudness, not speech."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture from a microphone and print per-chunk RMS levels.",
    )
    parser.add_argument("--element", default="autoaudiosrc")
    parser.add_argument("--device", default=None)
    parser.add_argument("--chunk-ms", type=int, default=320)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--vad", action="store_true", help="gate near-silence with EnergyVAD"
    )
    parser.add_argument(
        "--vad-threshold", type=float, default=-45.0,
        help="dBFS below which a window counts as silence (default: -45)",
    )
    parser.add_argument(
        "--vad-hangover", type=float, default=300.0,
        help="ms of audio to keep passing after the last voiced window",
    )
    parser.add_argument(
        "--measure-floor", action="store_true",
        help="sample the room's noise floor and recommend a --vad-threshold",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    if args.measure_floor:
        return measure_floor(args)

    vad = (
        EnergyVAD(threshold_db=args.vad_threshold, hangover_ms=args.vad_hangover)
        if args.vad
        else None
    )
    if vad is not None:
        print(
            f"gate on: threshold {args.vad_threshold:.0f} dBFS, "
            f"hangover {args.vad_hangover:.0f} ms — only passed chunks are shown"
        )

    stream = AudioStream(
        "mic",
        mic_element=args.element,
        device=args.device,
        chunk_ms=args.chunk_ms,
        vad=vad,
    )
    wanted = int(args.seconds * 1000 / args.chunk_ms)
    # With the gate on, "10 seconds" means 10 seconds of wall clock, not 10
    # seconds of passed audio: a quiet room emits nothing, and counting chunks
    # would wait forever for windows that are never coming.
    deadline = time.monotonic() + args.seconds
    with stream:
        seen = 0
        while seen < wanted and time.monotonic() < deadline:
            chunk = stream.read(timeout=0.5)
            if chunk is None:
                if stream.state.is_terminal:
                    break
                continue
            seen += 1
            rms = float(np.sqrt(np.mean(chunk.valid.astype(np.float64) ** 2)))
            level = EnergyVAD.rms_dbfs(chunk.valid)
            bar = "#" * int(min(1.0, rms * 20) * 40)
            print(f"{chunk.t_start_wall:.2f} {level:7.1f} dBFS |{bar:<40}|")

    print(stream.health)
    if vad is not None and stream.health.chunks_gated == 0 and seen:
        print(
            "\nnothing was gated: the room's floor is already above "
            f"{args.vad_threshold:.0f} dBFS.\nRun --measure-floor to pick a "
            "threshold that fits this mic and room."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())