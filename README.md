# astream

A reusable Python framework that owns the **audio transport boundary** of a
speech system: it gets decoded, normalized PCM into your application as `numpy`
arrays — from RTSP camera audio tracks, microphones and files — and stops
there. It is the audio analog of [`vstream`](docs/vstream-README.md), and
deliberately narrower: `astream` is **in-only**.

Everything about the transport — GStreamer pipeline construction, decode,
resampling, downmixing, `int16 → float32` scaling, windowing, reconnection,
health tracking and concurrency — is internal. Your application writes this and
nothing more:

```python
from astream import AudioStream

with AudioStream("rtsp://camera:8554/main") as stream:
    for chunk in stream:
        asr.feed(chunk.samples)      # float32 mono 16 kHz numpy array
```

The framework does **not** transcribe, spot keywords, diarize, extract features
(no spectrograms, no mel, no MFCC), record to disk, or publish anything back
out — it transports audio. Those all live in the speech layer above it, which
is what lets one transport serve a continuous keyword-alerting path and a
session-based clinical scribe without knowing about either.

## Install

```bash
pip install -e .            # base: no numpy declared (see Platforms)
pip install -e ".[dev]"     # dev: pulls numpy + pytest for the unit suite
```

`numpy` is deliberately **not** a base dependency: on Jetson it ships as an
accelerated system build that pip must not shadow. GStreamer and PyGObject come
from the system or the image in `docker/` — never from pip. There is no
`opencv-python` anywhere near this package.

## The canonical PCM contract

Default: **16000 Hz, 1 channel, `float32` in `[-1.0, 1.0]`**. Configurable, but
this is what every consumer codes against.

`int16 → float32` divides by **32768**, not 32767, so int16's
`[-32768, 32767]` maps to `[-1.0, +0.999969]`: never clipped, no DC offset, and
exact (a power of two scales losslessly). Getting this subtly wrong
independently in two codebases is the class of bug this package exists to
eliminate; see `astream/convert.py` and `tests/test_convert.py`.

Every chunk carries its own timing:

| field | meaning |
|---|---|
| `samples` | `(n,)` mono, or `(n, channels)`; `float32` by default |
| `sample_index` | position on the emission timeline; advances by *exactly* the hop, always |
| `t_start_wall` / `t_start_monotonic` | real clock times of `samples[0]` |
| `discontinuity` | True on exactly one chunk after any break |
| `gap_ms` | audio missing immediately before this chunk |
| `partial` / `valid_samples` | set only on the zero-padded EOF tail |

In gap-free flow the clocks track `sample_index / sample_rate` exactly. After a
gap they jump ahead by `gap_ms` — **the two coordinates disagreeing is the
gap**, and it is reported rather than smoothed over.

Windows are always exactly `chunk_ms` long. At a clean EOF the last fragment is
zero-padded and flagged `partial` (a file's tail is never silently lost); at a
reconnect the partial window is discarded and counted in `gap_ms` (padding
across a real gap would fabricate audio).

## Public API

- `AudioStream(source, sample_rate=16000, channels=1, format="float32",
  chunk_ms=320, overlap_ms=0, reconnect=True, realtime=None, loop=False, …)` —
  capture from `rtsp://…`, a file path, `"mic"` / `"hw:0,0"` / a device index.
  Iterate for chunks; reconnects itself; ends cleanly at EOF.
- `AudioBuffer(seconds, …)` — ring buffer with `preroll(seconds)`, so "the five
  seconds *before* the keyword fired" is one call.
- `StreamManager(on_chunk=None, …)` — many concurrent sources, one worker
  thread each, callback or queue mode, failure-isolated, bounded queues that
  drop under load.
- `EnergyVAD` / `VADGate` — optional gate, **off by default**.
- Health: `StreamHealth`, `AggregateStreamHealth` — structured (`.to_dict()`)
  and printable, including measured sample rate, `drift_ppm` and gap counts.

See `examples/` for file, mic, RTSP, multi-source (callback and queue),
pre-roll-on-trigger and metrics.

**EOF is not a failure.** A finite source that ends stops iteration cleanly even
with `reconnect=True`; only an error reconnects. Files default to
`realtime=False` (stream as fast as the consumer takes them — for batch and ASR
evaluation); `realtime=True` paces them to the wall clock to exercise the
streaming path, and `loop=True` wraps for soak testing.

**Nothing raises into your loop.** A dead source ends the stream and is recorded
in health.

**Under load, the two source kinds do opposite things.** A slow consumer of a
**live** source loses the oldest chunks (counted in health, and the next chunk
is flagged discontinuous) — the transport never blocks, because liveness is
worth more than history there. A **finite** source waits instead: a file is not
going anywhere, and silently dropping part of a recording would corrupt a batch
transcript.

## Transport

One GStreamer pipeline shape covers every source — only the source element
differs:

```
filesrc ! decodebin   \
rtspsrc ! decodebin    >-- audioconvert ! audioresample ! capsfilter(F32LE,16000,mono) ! appsink
autoaudiosrc          /
```

That shared tail *is* the normalization step, which is why a file is "just
another source" and why file reading belongs in the base rather than in each
consumer.

There is no `hw_accel` flag, no codec matrix, no encoder discovery and no
platform detection: audio is ~32 KB/s of decode work, there is no audio NVDEC,
and every one of those knobs would be complexity with nothing to buy. Host
audio differences (PulseAudio / ALSA / PipeWire) are delegated to
`autoaudiosrc`; `mic_element=` and `device=` are the escape hatch.

RTSP is pinned to TCP (UDP is routinely dropped across container NAT).

## Testing

The full unit suite runs on any machine with no audio hardware, no network and
no GStreamer — a scripted mock backend drives the lifecycle, reconnection,
EOF-vs-reconnect branching, windowing, timestamps, pre-roll and concurrency:

```bash
pip install -e ".[dev]"
pytest tests --ignore=tests/integration -q
```

Integration tests use the real pipeline against a WAV generated at test time
(no binary fixtures in git) and are skipped automatically where PyGObject is
absent:

```bash
docker/build.sh && docker run --rm astream:test          # everything, in the image
pytest tests -q -m "not hardware"                        # or on a host with GStreamer
```

For RTSP with no camera, bring up the synthetic stack (MediaMTX plus a
generated Opus tone) and point the suite at it:

```bash
docker compose -f docker/docker-compose.test.yaml up -d mediamtx source-audio
ASTREAM_RTSP_URL=rtsp://127.0.0.1:8554/audio pytest tests/integration -q
```

Microphone tests are marked `hardware` and never run in CI.

## Logging

The framework configures no logging and attaches no handlers — your application
owns `logging.basicConfig(...)`. Log namespaces are `astream.*`
(`astream.stream`, `astream.pipeline`, `astream.manager`, `astream.buffer`,
`astream.reframe`).

## Extending

The backend seam is one small protocol (`astream/backends/base.py`): `open()`,
`read(timeout) -> RawBlock | None`, `close()`, plus `AudioEOF` for "finished"
and `SourceError` for "broke". Everything else — state machine, reconnection,
windowing, timestamps, health — sits above it:

```python
AudioStream(src, backend=lambda config: MyBackend(config))
```

That is how the mock backend works, and how a pip-only PyAV/PortAudio transport
could be added later without changing a line of the API above it.
