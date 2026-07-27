# CLAUDE.md — astream

> **Decisions resolved at bootstrap** (do not re-argue these):
>
> | Decision | Resolution |
> |---|---|
> | Package name | `astream` — kept, as the audio analog of `vstream`. |
> | Transport backend | **GStreamer via PyGObject**, one backend for files + mic + RTSP. The `AudioBackend` seam stays strict so a pip-only PyAV/PortAudio backend remains addable without an API break. |
> | Windowing API | **Constructor only** — `chunk_ms` / `overlap_ms` on `AudioStream`. `Reframer` is internal; there is no `.frames()` view. |
> | VAD gate | **In scope, off by default** — `VADGate` protocol + `EnergyVAD` (numpy only, no new dependency). |
> | Target platforms | **x86 first, Jetson-aware** — CI and Docker on x86; `numpy` never declared, no platform-detection code. A Jetson Dockerfile is deferred, not precluded. |
> | Mic capture | GStreamer **`autoaudiosrc`** by default, overridable via `mic_element=` / `device=`. |
> | Partial windows | Zero-padded and emitted at EOF (`partial=True`, `valid_samples`); **discarded** at a reconnect and counted into `gap_ms`. Chunk shape is always exactly `chunk_ms`. |

## What this project is

`astream` is a reusable Python framework that owns the **audio transport
boundary** of a speech / computer-vision system. It gets decoded, normalized PCM
audio into your application as `numpy` arrays — from RTSP camera audio tracks,
microphones, and files — and stops there. It is the audio analog of `vstream`
(the video transport framework): same philosophy, same ergonomics, deliberately
**narrower**.

It exists to serve two downstream consumers **equally, without knowing about
either**:

1. **security-monitoring sensitive-word / keyword alerting** — continuous, low-latency,
   alert-only, no storage.
2. **A clinical scribe** — session-based, accuracy-first, needs speaker turns.

The base serves both by delivering the *same canonical PCM*. Everything that
differs between them (transcription, keyword matching, diarization, feature
extraction) lives in a **separate speech/ASR layer above `astream`** — not here.

## The boundary — read this first

This is the most important section. The entire value of this package is that it
draws a line around one concern and refuses to leak. `vstream` needs face
recognition for the surveillance system, yet face recognition is not in `vstream`, because the line
is drawn at *transport*. Apply the same discipline here.

### What `astream` OWNS

- Capture from multiple source types behind **one interface**: RTSP audio track,
  microphone (`/dev/snd`), audio file, device index.
- **Decode** compressed audio (G.711 / AAC / Opus over RTSP; MP3 / AAC / FLAC /
  Opus / etc. in files).
- **Normalize** to canonical PCM: resample to 16 kHz, downmix to mono, convert
  to `float32` in `[-1.0, 1.0]`.
- **Reframe** the continuous stream into fixed windows with configurable overlap
  (`chunk_ms` / hop), with no sample loss or duplication at window boundaries or
  across reconnects.
- **Ring buffer with pre-roll** — deliver N seconds of audio from *before* a
  trigger fired (for keyword spotting).
- **Reconnection** for live sources; **clean EOF** for finite sources (files).
- **Health / metrics**: samples read/dropped, reconnect count, *measured* sample
  rate and clock drift, gap / discontinuity events. Structured (`.to_dict()`)
  and printable.
- **N concurrent sources** with per-source failure isolation; bounded,
  sample-dropping queues under load.
- **Sample-accurate timestamps** and an explicit **discontinuity flag** on every
  chunk.

### What `astream` REFUSES (these belong above the boundary — do not add them)

- Transcription / ASR.
- Keyword / sensitive-word matching.
- Speaker diarization.
- **Feature extraction — no spectrograms, no mel, no MFCC.** Different engines
  want raw PCM vs. their own learned/hand features (e.g. wav2vec2 takes raw
  waveform; Whisper takes mel). The base hands over raw canonical PCM and lets
  the speech layer featurize — the same reason `vstream` hands over a raw BGR
  frame rather than detector-specific features.
- Any model, of anything.
- Recording / persistence to disk.
- **An output / publish side. `astream` is IN-ONLY.** Unlike `vstream` (which is
  symmetric — it also encodes annotated frames back out over RTSP via
  `VideoOutput` / `OutputManager`), `astream` has no "annotated audio out" need.
  Consuming audio → PCM is the whole job. **Do not build a `VideoOutput`
  analog.** (Playback for dashboard review, if ever needed, is a separate concern
  and not this package.)

> If a change requires importing an ML/ASR library, computing a spectrogram, or
> writing audio to disk, it is out of scope — stop and flag it rather than
> implementing it.

## Canonical PCM contract

- **Default: 16000 Hz, 1 channel (mono), `float32`, range `[-1.0, 1.0]`.**
  Configurable via the constructor, but this is the default every consumer codes
  against.
- **`int16` → `float32`**: normalize carefully. Be explicit about the 32768 vs
  32767 asymmetry; never clip, never introduce a DC offset. Getting this subtly
  wrong independently in two codebases is exactly the class of bug this base
  exists to eliminate.
- **Every chunk carries**: the samples (`numpy` array), `t_start` (wall-clock +
  monotonic sample index), `sample_rate`, and a `discontinuity` flag (True when a
  gap or reconnect preceded this chunk). Timing and gaps live in the contract,
  not in implicit consumer assumptions.

## No hardware acceleration — do not port vstream's codec machinery

Audio is roughly four orders of magnitude cheaper than video (16 kHz mono ≈
32 KB/s vs. 1080p30 raw ≈ 187 MB/s). There is no "audio NVDEC/NVENC" that anyone
reaches for; decode and resample are trivial CPU. So, unlike `vstream`, this
package has:

- **no** `hw_accel` flag,
- **no** per-platform codec matrix,
- **no** runtime encoder discovery,
- **no** software-fallback ladder.

If you find yourself writing platform-detection for codec selection, you have
over-scoped. This is the single hardest dimension of `vstream` and it simply has
no analog here.

## Public API — mirror vstream's shape for legibility

Names are the audio analogs of `vstream`'s, so anyone who knows one can read the
other:

- **`AudioStream(source, sample_rate=16000, channels=1, format="float32",
  reconnect=True, ...)`** — capture from `rtsp://…`, a mic / `/dev/snd`, a file
  path, or an index. Iterate for chunks; reconnects itself for live sources. The
  `VideoStream` analog.
  - **Windowing**: `chunk_ms=` / `overlap_ms=` on the constructor (decided; no
    `.frames()` view). Overlap-correct, no loss/dup at boundaries or across
    reconnects.
  - **File-specific behavior**: `realtime=False` (default for files — emit as
    fast as the consumer takes them, for batch / ASR eval) vs. `realtime=True`
    (pace to wall-clock, to simulate a live feed for streaming-path tests). Clean
    termination at **EOF** — do **not** reconnect on EOF (EOF means *done*, not
    *dropped*; the lifecycle state machine branches here). Optional `loop=True`
    for soak-testing.
- **`AudioBuffer`** — ring buffer with pre-roll.
- **`StreamManager(on_chunk=None, …)`** — many concurrent sources, one worker
  thread each, callback or queue mode, failure-isolated. The `StreamManager`
  analog.
- **Health**: `StreamHealth`, `AggregateStreamHealth` — structured + printable.
  Audio-specific additions over the video version: measured sample rate, drift,
  and gap counts.
- **A pluggable VAD gate** (`VADGate` protocol + `EnergyVAD`) — in scope,
  **optional and off by default**, numpy-only. Gated chunks are counted as
  `chunks_gated`, never as loss, and never mark the next chunk discontinuous.
  Model-based VADs (silero, webrtcvad) satisfy the protocol from above the
  boundary and are never dependencies here.

## Transport backend — GStreamer (decided)

**GStreamer via PyGObject (`gi`) is the single backend for v1.** The reasoning
below is recorded so it isn't re-argued later. Note it is *not* "because `vstream` uses GStreamer" or
"for hardware codecs" — those justifications don't survive a CPU-only audio
package. GStreamer wins on reasons orthogonal to hardware acceleration.

**The CPU-only point does not tip this toward ffmpeg.** At the *decode* level
this is barely GStreamer-vs-ffmpeg: GStreamer's broad codec coverage comes from
`gstreamer1.0-libav` (its `avdec_*` decoders are ffmpeg underneath), so both
paths run the same software decoders. The real choice is the **orchestration +
packaging layer** around them. "CPU-only" removes GStreamer's headline advantage
(hardware codec discovery — which never applied to audio anyway: there is no
audio NVDEC, and ffmpeg itself notes hwaccel isn't faster than modern-CPU
software decode), but GStreamer's other advantages remain.

**What "ffmpeg" means here.** Two options: **PyAV** (in-process bindings to the
libav* libraries — the real competitor) vs. shelling out to the **ffmpeg CLI**
and parsing stdout (cruder, a subprocess to babysit). The comparison below is
PyAV vs. GStreamer-via-PyGObject.

**Per-axis comparison:**

- **Installability / deps — PyAV wins decisively.** `pip install av` ships a
  wheel with ffmpeg bundled (Linux/Mac/Windows), self-contained, no apt.
  GStreamer-via-`gi` needs system packages (PyGObject isn't cleanly
  pip-installable; plugins are split across `base`/`good`/`bad`/`ugly`/`libav`)
  → baked into a Docker image with apt, exactly as `vstream` does.
- **Configuration / API — PyAV is more legible for pull-PCM.** `av.open` →
  decode → one `AudioResampler(format='flt', layout='mono', rate=16000)`
  (resample + downmix + convert in one object) → `AudioFifo` for fixed chunks.
  GStreamer is a pipeline graph + runtime pad negotiation + bus + GLib main loop
  (more ceremony; the `audioconvert`/`audioresample`/`capsfilter` tail is the
  clean part).
- **Codec coverage — tie** (same ffmpeg underneath).
- **RTSP — GStreamer's edge, surveillance-only.** `rtspsrc` is battle-tested against
  quirky real-world cameras. PyAV opens `rtsp://` fine (`rtsp_transport=tcp`) but
  libav's RTSP is historically less forgiving of noncompliant servers — validate
  on the actual cameras if chosen. (The clinical side has no RTSP.)
- **Mic capture — the deciding axis, and it cuts against PyAV.** Device capture
  goes through libavdevice, which PyAV exposes, but whether the pip wheel's
  ffmpeg has the ALSA/PulseAudio *input* backends enabled is unreliable → needs a
  system-ffmpeg build or a separate PortAudio lib (`sounddevice`). GStreamer
  captures the mic natively and uniformly (`alsasrc`/`pulsesrc` = just another
  source element). The scribe's primary live input is a mic — exactly where PyAV
  is weakest.
- **Deployment context — pulls both ways.** The surveillance deployment already ships GStreamer (via
  `vstream`), uses RTSP cameras, and may run on Jetson (where PyAV's ARM wheels
  are a historical gap) → GStreamer is nearly free there. The clinical scribe is
  x86 on-prem, has no `vstream`, processes files + mic, and wants a light install
  → PyAV appealing *except* for the mic asterisk.
- **Team familiarity — soft point for GStreamer** (shared mental model with
  `vstream`).

**Why GStreamer wins for a single unified backend.** The reasons that survive the
CPU-only observation — uniform source handling incl. native mic, robust RTSP,
already-present-in-the-surveillance-image, team familiarity — are what decide it. The
**mic is the clincher**: it's the scribe's primary live input and PyAV's weakest
spot, and choosing PyAV wouldn't even solve it (you'd bolt on PortAudio anyway).
So GStreamer is the one backend covering files + mic + RTSP uniformly, with no
device-capture caveat.

**Pipeline shape.** Swap only the *source* element — `rtspsrc` / `alsasrc` (or
`pulsesrc`) / `filesrc → decodebin` — then a **shared tail**: `→ audioconvert →
audioresample → capsfilter (F32LE, 16000, mono) → appsink`, pulling PCM into
Python from the `appsink`. `filesrc` in place of `rtspsrc` is the one-element
change that makes a file "just another source" (also why file reading is nearly
free and belongs *in* the base). Audio analog of `vstream` opening a camera and a
file through one `cv2.VideoCapture`-style interface: **decode is decode**.

**Where PyAV still belongs, and the fallback:**

- Regardless of the live-capture backend, **PyAV is the right tool for the
  file-processing and ASR-eval paths** — pure file decode is the wheel's sweet
  spot, pip-installable and self-contained.
- If a hard "pip-only, no GStreamer" constraint emerges for the clinical
  deployment, do **not** go all-PyAV (it doesn't solve the mic). Go **hybrid**:
  PyAV for files + RTSP, `sounddevice`/PortAudio for the mic. More code than one
  pipeline, but a fully pip-installable, GStreamer-free install.

> **OpenCV is NOT used here.** `cv2` is a video dependency; audio goes straight
> through GStreamer. Do not add `opencv-python`.

## Dependencies & platforms — follow vstream's philosophy

- **Do not declare `numpy` as a hard base dependency**, and don't let a
  dependency pull it in transitively. On Jetson (surveillance edge boxes) `numpy` ships
  as an accelerated system build that pip must not shadow — the same rule
  `vstream` follows. `numpy` comes from the platform image / the `[dev]` extra.
- GStreamer + PyGObject + plugin sets come from the **system / Docker image**,
  not pip. The real runtime is a Docker image carrying a GStreamer with the
  audio plugin sets; `pip install -e ".[dev]"` pulls `numpy` + `pytest` + the
  mock backend for unit tests.
- Target **x86 first**, keep the code **Jetson-aware** (no assumptions that break
  under the Jetson GStreamer/numpy setup). A Jetson Dockerfile is deferred.

## Testing — mock-first, mirroring vstream

- A **mock backend** (mock pipeline / appsink) must exercise reconnection,
  lifecycle, **EOF-vs-reconnect branching**, windowing/overlap correctness,
  ring-buffer pre-roll, timestamp/discontinuity semantics, and concurrency — with
  **no** audio hardware, **no** network, **no** GStreamer. This is the analog of
  `vstream`'s mock capture/writer backend and must run anywhere (`pytest tests
  -q`).
- A **synthetic end-to-end stack** for integration: a generated test tone or a
  bundled short WAV as a file source, and (optionally) a GStreamer RTSP audio
  test source, to validate the real pipeline without a mic or camera. The analog
  of `vstream`'s MediaMTX + synthetic RTSP source.
- **Files are the ideal fixture**: perfect sample-accurate timestamps, no drift,
  no gaps — use them to verify the timestamp/discontinuity contract *before*
  trusting it on a drifting live device.

## Logging

The framework **configures no logging and attaches no handlers** — the
application owns `logging.basicConfig(...)`. Log namespaces are `astream.*`
(`astream.stream`, `astream.pipeline`, `astream.manager`, `astream.buffer`, …).
Mirrors `vstream`.

## Conventions

- Python, type hints, small focused modules. Match `vstream`'s layout:
  `astream/` package, `examples/`, `tests/`, `docker/`.
- **Context managers** for lifecycle (`with AudioStream(...) as s:`) and the
  **iterator protocol** for chunks — mirror `vstream`'s ergonomics so the two
  packages read alike.
- **Non-raising where vstream is non-raising**: manager queue puts drop under
  load rather than raise; a dead source must not crash the consumer loop.
- Keep the integration surface tiny. The goal is that a consumer writes
  `for chunk in AudioStream(src): use(chunk)` and nothing more.

## Reference

`vstream`'s README (the video sibling) is the design template. **Drop it in the
repo at `docs/vstream-README.md`** so it can be read directly. Where a decision
isn't specified here, ask "what would `vstream` do?" — then **remove the
hardware-codec matrix and the output/publish side**, which don't apply to audio.
