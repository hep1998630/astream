# vstream

A reusable Python framework that owns the **video transport boundary** of a
computer-vision system: it gets decoded frames into your application as
OpenCV-compatible BGR `numpy` arrays, and gets annotated frames back out to
viewers over RTSP. It sits between the camera and your model, and between your
model's output and the browser.

Everything about the transport — GStreamer pipeline construction, NVIDIA
hardware decode/encode with automatic software fallback, codec negotiation,
reconnection, health tracking, and concurrency — is internal. Your application
writes this and nothing more:

```python
from vstream import VideoStream, VideoOutput

with VideoStream("rtsp://camera:8554/main") as stream, \
     VideoOutput("rtsp://mediamtx:8554/annotated") as out:
    for frame in stream:
        out.write(annotate(frame, model.detect(frame)))
```

The framework does **not** do inference, draw annotations, model events, record
to disk, or manage cameras — it transports frames.

## Install

```bash
pip install -e .            # base: no opencv/numpy declared (see Platforms)
pip install -e ".[dev]"     # x86 dev: pulls opencv-python + numpy + pytest
```

`opencv-python` and `numpy` are deliberately **not** base dependencies: on
Jetson they ship as accelerated/system builds that pip must not shadow. The
runtime OpenCV comes from the platform image (see `docker/`).

> The PyPI `opencv-python` wheel is built **without** GStreamer and cannot open
> `cv2.CAP_GSTREAMER` pipelines. The `[dev]` extra is for running the unit
> tests (which use a mock backend) and pure-logic modules — for real streaming
> use one of the Docker images below, which carry a GStreamer-enabled OpenCV.

## Public API

- `VideoStream(source, codec="auto", hw_accel=True, reconnect=True, ...)` —
  capture from `rtsp://…`, `/dev/videoN`, or an index. Iterate for frames;
  reconnects itself.
- `VideoOutput(destination, codec="h264", width=960, height=540, fps=15, …)` —
  encode and publish annotated frames. `write()` never raises.
- `StreamManager(on_frame=None, …)` — many concurrent sources, one worker
  thread each, callback or queue mode, failure-isolated.
- `OutputManager(…)` — many concurrent sinks, non-blocking `write()`, bounded
  queues that drop under load.
- Health: `StreamHealth`, `OutputHealth`, `AggregateStreamHealth`,
  `AggregateOutputHealth` — structured (`.to_dict()`) and printable.

See `examples/` for capture, output, multi-stream (callback and queue), and
N-in → N-out.

## Platforms

Hardware is selected automatically per host (`vstream.platform.detect_platform`):

| Path | Decode | Encode |
|---|---|---|
| Jetson | `nvv4l2decoder` (no parser) | `nvv4l2h264enc` (bits/s) |
| x86 + NVIDIA dGPU | `nvh264dec` | `nvcudah264enc` → `nvh264enc` (discovered, kbit/s) |
| Software (any host) | `avdec_h264` | `x264enc` |

The hardware **encoder is discovered at runtime**, not hardcoded: element names
and NVENC preset support vary by GStreamer/driver version (GStreamer 1.20's
`nvh264enc` fails on recent drivers; 1.24's `nvcudah264enc` works). The framework
probes a priority list and uses the first encoder that actually configures on the
host, falling back to software encode if none do — so the same image runs on new
and old cards without configuration. Set `VSTREAM_PLATFORM=jetson` inside Jetson
containers (the release file is absent there). H.265 is supported throughout.

## Docker

```bash
docker/build.sh                 # auto-detect this host, build the right image
docker/build.sh r36.3.0         # explicit Jetson L4T tag
```

- `docker/Dockerfile.test` — x86 software codecs; the fast dev/test image.
- `docker/Dockerfile.x86-gpu` — x86 + dGPU, hardware codecs (OpenCV built from
  source with GStreamer).
- `docker/Dockerfile.jetson` — production ARM64, JetPack-coupled.

Each `docker/docker-compose.test*.yaml` brings up MediaMTX plus a synthetic RTSP
source, so you can validate end-to-end with no camera. Verify visually in a
browser at `http://127.0.0.1:8889/<path>` (MediaMTX WebRTC).

```bash
docker compose -f docker/docker-compose.test.yaml up -d mediamtx source-cam0
docker compose -f docker/docker-compose.test.yaml run --rm -e PYTHONPATH=/app app \
    python3 /app/examples/test_rtsp_output.py \
    rtsp://mediamtx:8554/cam0 rtsp://mediamtx:8554/annotated
```

## Building your application on vstream (as a base image)

The Docker images are designed to be **base images** for your computer-vision
application. You add your model and your annotation code; vstream handles all the
video transport underneath. Build your service `FROM` one of them.

### What the base image already provides

- A **GStreamer-enabled OpenCV** (`cv2`) — source-built on x86-GPU, the
  accelerated system build on Jetson. This is the piece you must not break (see
  rules below).
- GStreamer plus the plugin sets, hardware codec plugins, `rtspclientsink`
  (RTSP output), and `v4l-utils` (USB).
- `numpy`, and the `vstream` package itself (importable).
- Hardware codec selection, encoder discovery, reconnection, health, and
  concurrency — all internal.

Image tags (produced by `docker/build.sh`, which encodes version + platform):

| Target | Example tag | Base |
|---|---|---|
| x86 + NVIDIA dGPU | `vstream:1.0.0-x86` | `ubuntu:24.04` (GStreamer 1.24) |
| Jetson | `vstream:1.0.0-jp6.0` | `dustynv/l4t-ml:r36.3.0` |
| x86 software (dev/CI) | `vstream:test` | `ubuntu:22.04` |

### A minimal downstream image

```dockerfile
FROM vstream:1.0.0-x86            # pin a real build.sh tag in production

# Ubuntu 24.04's system Python is PEP-668 externally-managed; installing into it
# is intentional in a dedicated image. (Do NOT `pip install --upgrade pip` — the
# Debian pip has no RECORD file and the upgrade aborts.)
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Install YOUR dependencies. See the rules below before adding anything that
# depends on OpenCV or NumPy.
RUN pip install --no-cache-dir <your-model-library>

COPY app.py /app/app.py
CMD ["python3", "/app/app.py"]
```

### Rules for extending the image — read these first

These prevent silent, hard-to-diagnose failures (they mirror the platform
gotchas the framework itself follows):

1. **Never install `opencv-python`, `opencv-python-headless`, or `numpy`
   yourself, and don't let a dependency pull them in transitively.** A PyPI
   OpenCV wheel has **no GStreamer** and will shadow the base image's build —
   capture then opens successfully and silently produces **no frames**. On
   Jetson it also overwrites the accelerated (CUDA) OpenCV.
   - Many ML libraries (e.g. object detectors) depend on OpenCV. Install those
     with `--no-deps` and add their *other* dependencies explicitly, or use a
     pip **constraints file** that pins `opencv-python` to the version already
     built into the base so pip leaves it untouched.
2. **Verify OpenCV still has GStreamer after installing your deps** — make it a
   build-time assertion so a bad dependency fails the image, not production:
   ```dockerfile
   RUN python3 -c "import cv2,re,sys; \
     m=re.search(r'GStreamer:\s*(\w+)', cv2.getBuildInformation()); \
     sys.exit(0 if m and m.group(1)=='YES' else 'OpenCV lost GStreamer!')"
   ```
3. **The framework configures no logging and attaches no handlers** — your
   application owns `logging.basicConfig(...)`. Log namespaces are `vstream.*`
   (`vstream.stream`, `vstream.output`, `vstream.pipeline`, `vstream.manager`, …).
4. **Pin the base image tag.** Reproducibility depends on it; the Jetson tag also
   encodes the JetPack version it is coupled to.

### Running your container

**x86 + NVIDIA dGPU** — the GPU and the `video` driver capability are required,
or hardware codecs silently degrade to software:

```bash
docker run --rm --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
  your-app:latest
```

`NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` and `NVIDIA_VISIBLE_DEVICES=all`
are baked into the base image's environment — but if you override
`NVIDIA_DRIVER_CAPABILITIES`, keep `video` (without it `libnvcuvid` /
`libnvidia-encode` never load). In Compose, use `runtime: nvidia`.

**Jetson** — the NVIDIA runtime is the default on JetPack; `VSTREAM_PLATFORM=jetson`
and the `LD_PRELOAD` fix are already baked into the base image.

**Networking** — the container must reach your camera's RTSP URL and your RTSP
server (e.g. MediaMTX). Inside a Compose network, address other services by their
service name; for a server on the same host use `127.0.0.1`, **not** `localhost`
(name resolution can fail under some container network configs). RTSP transport is
forced to TCP internally, since UDP fails across container NAT — you don't need to
configure this.

### Your application code

```python
import logging
from vstream import VideoStream, VideoOutput

logging.basicConfig(level=logging.INFO)          # the app owns logging config
model = load_your_model()                         # your inference model

with VideoStream("rtsp://camera:8554/main") as stream, \
     VideoOutput("rtsp://mediamtx:8554/annotated", width=1280, height=720, fps=15) as out:
    for frame in stream:                          # BGR numpy array; auto-reconnects
        detections = model(frame)                 # your inference
        out.write(draw(frame, detections))        # your annotation; never raises
```

That is the entire integration surface. `VideoStream` reconnects itself when the
camera drops; `VideoOutput.write()` never raises, so a dead sink can't crash your
loop. Codec, hardware acceleration, and encoder selection are automatic.

**Many cameras at once** — use `StreamManager` (callback or queue mode) and
`OutputManager` for an N-in → N-out pipeline with per-stream failure isolation and
bounded, frame-dropping queues; see `examples/test_multi_output.py`.

**Exporting metrics** — every health object is structured, not just printable:

```python
stream.health.to_dict()               # {"frames_read":…, "fps":…, "reconnect_count":…}
manager.aggregate_health().to_dict()  # rolled-up per-stream health + drops
```

### Testing your integration without a camera

Point your app at the bundled synthetic stack (MediaMTX + an FFmpeg test source)
and verify the annotated result in a browser at `http://127.0.0.1:8889/<path>`:

```bash
docker compose -f docker/docker-compose.test.x86-gpu.yaml up -d mediamtx source-cam0
# then run your app against rtsp://mediamtx:8554/cam0, publishing to rtsp://mediamtx:8554/<your-path>
```

## Testing

The full unit suite runs on any machine with no video hardware, network, or
cv2 — a mock capture/writer backend exercises the reconnection, lifecycle, and
concurrency logic:

```bash
pip install pytest numpy
PYTHONPATH=. pytest tests -q
```
