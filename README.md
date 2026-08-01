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
- `EnergyVAD` / `VADGate` — optional gate, **off by default**; see
  [Voice-activity gating](#voice-activity-gating).
- Health: `StreamHealth`, `AggregateStreamHealth` — structured (`.to_dict()`)
  and printable, including measured sample rate, `drift_ppm` and gap counts.

See `examples/` for file, mic, RTSP, multi-source (callback and queue),
pre-roll-on-trigger, metrics and a custom VAD gate.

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

## Voice-activity gating

Off by default — `vad=None` keeps the gate off the hot path entirely. Turn it
on and near-silence stops being delivered:

```python
from astream import AudioStream
from astream.vad import EnergyVAD

with AudioStream("mic", vad=EnergyVAD(threshold_db=-35)) as stream:
    for chunk in stream:          # only voiced windows arrive
        asr.feed(chunk.samples)
```

**Gating is a choice, not a loss.** Suppressed windows count as `chunks_gated`,
never as `samples_dropped`, and they do **not** mark the next chunk
discontinuous — a gate is not a transport failure, and conflating the two would
make health lie about the link. `sample_index` keeps counting through gated
windows, so a hit still maps to true media time.

### Bring your own model

`VADGate` is a `runtime_checkable` Protocol, so it is **structural**: any object
with these two methods works. You do not subclass it, import it, or register
anything, and astream never imports your module or sees your model — which is
what keeps `torch` / `onnxruntime` / `webrtcvad` in *your* requirements and out
of this package's (astream declares no runtime dependencies at all).

```python
class MyGate:                                  # no astream base class
    def should_emit(self, chunk) -> bool: ...  # True to deliver
    def reset(self) -> None: ...               # drop state at a break

AudioStream(src, vad=MyGate())
```

Three things to know before writing one:

- **It runs on the reader thread**, synchronously, before the chunk is queued.
  Blocking it stalls the transport, and a live source drops its oldest audio
  rather than block — so keep inference well under one chunk of wall time
  (320 ms at the defaults) and never load a model inside the call.
- **`reset()` is called at every break** — reconnect, gap, `loop=True` wrap —
  **and once at stream start**, because GStreamer flags the first buffer of a
  stream `DISCONT`. Write it to be safe before any audio has been seen.
- **Match your model's frame size.** A chunk is normally several frames: at the
  default `chunk_ms=320` and 16 kHz it is 5120 samples, which divides exactly by
  silero's 512 and by webrtcvad's 10 ms (160) and 20 ms (320) frames, but *not*
  by its 30 ms (480). Slice and aggregate, and pick a `chunk_ms` that divides
  evenly.

Use `chunk.valid` rather than `chunk.samples`: the EOF tail is zero-padded, and
showing a model that padding makes it judge fabricated silence. If you need
`int16`, use `astream.convert.float32_to_int16` rather than multiplying by
32767 by hand — that is precisely the bug the PCM contract exists to prevent.

`examples/custom_vad.py` runs on numpy alone and asserts the whole contract;
it carries reference integrations for silero and webrtcvad at the bottom.
`examples/capture_mic.py --measure-floor` samples a room and recommends a
threshold, because dBFS only means something relative to a specific mic and
room: the same laptop reads ≈ -64 dBFS with mic boost off and ≈ -38 dBFS with
it at +30 dB, and a threshold copied between deployments is a coin flip.

`EnergyVAD` measures loudness, not speech, so steady noise passes it by design.
Where that is not enough, a model-based VAD satisfies the same protocol from the
speech layer above.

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

**A missing microphone reads as a dead source, not a healthy one.**
`autoaudiosrc` picks a source by probing candidates in rank order, and two of
them break that contract when no mic exists — precisely the case the probe is
there to handle. `openalsrc` *passes* the probe on a machine with no audio
hardware and then `abort()`s the process once capture starts (a SIGABRT on the
reader thread, which no error handling can catch), so it is demoted to rank
`NONE` at init; autodetection is otherwise untouched, an explicit
`mic_element="openalsrc"` still resolves, and a `GST_PLUGIN_FEATURE_RANK` pin is
honoured. And when *every* candidate fails, `autoaudiosrc` substitutes
`audiotestsrc` rather than failing — delivering well-formed synthetic audio, so
an absent mic would report `STREAMING` with clean counters while the consumer
listens to a generated tone. `open()` rejects that substitution. Asking for
`mic_element="audiotestsrc"` on purpose is still allowed.

On a desktop, note that `autoaudiosrc` resolves to `pulsesrc` and captures the
server's *default* source — which may be a speaker `.monitor` (silence) or a
Bluetooth headset in a profile with no mic. Name the source explicitly in any
deployment: `pactl list short sources` lists the candidates.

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
ASTREAM_RTSP_URL=rtsp://127.0.0.1:8554/audio pytest tests/integration -q -m "not hardware"
```

Microphone tests are marked `hardware` and never run in CI. They also skip
themselves where neither a capture device nor a sound server is reachable, so
`-m "not hardware"` is belt and braces rather than the only guard.

To run one against a real device, name it — inside the image ALSA's `default`
usually resolves to card 0 (HDMI, no capture) rather than the mic:

```bash
# via a sound server (typical desktop); find the source with `pactl list short sources`
ASTREAM_MIC_ELEMENT=pulsesrc ASTREAM_MIC_DEVICE=alsa_input.…  \
    pytest tests/integration -q -m hardware

# straight to the card (headless, or no server running)
ASTREAM_MIC_ELEMENT=alsasrc ASTREAM_MIC_DEVICE=plughw:2,0 \
    pytest tests/integration -q -m hardware
```

**ALSA capture is exclusive.** The second form fails with "Device is being used
by another application" whenever PipeWire or PulseAudio holds the card, which on
a desktop is most of the time — use the `pulsesrc` form there, and keep
`alsasrc` for headless boxes. `cat /proc/asound/card*/pcm*c/sub*/status` shows
whether something already owns it.

A live microphone smoke test, with the source named for the reason given under
[Transport](#transport):

```bash
python examples/capture_mic.py --element pulsesrc --device <source-from-pactl>
HOST_UID=$(id -u) docker compose -f docker/docker-compose.test.yaml \
    --profile mic run --rm mic          # the same thing, in the image
```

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
