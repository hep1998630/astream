# Plan-mode kickoff prompt for `astream`

> Paste the block below into Claude Code with **plan mode on**. It assumes
> `CLAUDE.md` is at the repo root and `docs/vstream-README.md` is present.

---

You are bootstrapping a new Python package, `astream`, in this currently-empty
repository. **Before proposing anything, read `CLAUDE.md` in full, then read
`docs/vstream-README.md`** (the video-sibling framework this one is modeled on).
Do **not** write any code yet — produce a plan.

**What `astream` is.** The audio-transport base for a speech / CV system: it
captures audio from RTSP camera tracks, microphones, and files; decodes and
normalizes it to one canonical PCM form (16 kHz, mono, `float32`, `[-1, 1]`);
reframes it into configurable overlapping windows with sample-accurate
timestamps; and hands those chunks to the application as `numpy` arrays. It is
the audio analog of `vstream` — same shape and ergonomics, deliberately
narrower. It owns **transport only**. It does **not** transcribe, spot keywords,
diarize, extract features (no spectrograms/mel), record to disk, or expose any
output/publish side (it is **in-only** — no `VideoOutput` analog). Treat
`CLAUDE.md`'s boundary section as hard constraints.

It must serve two downstream consumers equally without knowing about either: a
continuous low-latency sensitive-word/keyword path (surveillance) and a session-based
accuracy-first clinical scribe. All product-specific logic (ASR, keyword
matching, diarization, feature extraction) lives in a separate layer above
`astream` — out of scope here.

**Produce a plan that covers:**

1. **Interface-first contracts, defined before any implementation.** Specify the
   concrete shapes of:
   - the **chunk object** (samples; `t_start` as wall-clock + monotonic sample
     index; `sample_rate`; `discontinuity` flag);
   - **`AudioStream(source, sample_rate, channels, format, reconnect, chunk_ms,
     overlap_ms, realtime, loop, …)`**;
   - **`AudioBuffer`** (ring buffer + pre-roll);
   - **`StreamManager`** (N sources, callback/queue, failure-isolated);
   - the **health objects** (`StreamHealth` / `AggregateStreamHealth`, including
     measured rate, drift, gap counts).

   Freeze these first — they are the contract both downstream products will code
   against.

2. **A phased implementation sequence**, easiest-and-most-deterministic first.
   Propose phases along these lines and refine them:
   - **Phase 0** — project skeleton (`astream/` / `examples/` / `tests/` /
     `docker/`), the **mock backend**, and CI running the mock-based unit suite
     with no hardware/network/GStreamer.
   - **Phase 1** — **file source** end-to-end: decode → normalize
     (resample/downmix/`float32`) → overlap-correct windowing → chunks with
     timestamps; `realtime` pacing and clean EOF. (Files first because they are
     deterministic and give perfect timestamps to validate the contract.)
   - **Phase 2** — **live sources** (mic and RTSP audio) plus reconnection and
     health / drift / gap tracking.
   - **Phase 3** — **concurrency** (`StreamManager`) and the **ring buffer /
     pre-roll**, with per-source failure isolation and bounded drop-under-load
     queues.
   - **Phase 4** — (only if resolved as in-scope) the **optional pluggable VAD
     gate**, off by default.

3. **Test strategy**: what the mock backend must exercise (reconnection,
   EOF-vs-reconnect branching, windowing/overlap correctness, pre-roll,
   timestamp/discontinuity semantics, concurrency), and the synthetic end-to-end
   stack (generated tone / bundled WAV file source; optional GStreamer RTSP audio
   test source) — the analog of `vstream`'s MediaMTX synthetic setup.

4. **File / module structure** for the package, mirroring `vstream` where it
   makes sense.

**Surface these open decisions for me to resolve before implementation — do NOT
silently pick them:**

- **Transport backend** — confirm GStreamer via PyGObject (the `CLAUDE.md`
  recommendation, for uniform source handling and RTSP), or make the case for
  PyAV / another. Keep source handling uniform through one pipeline pattern
  regardless.
- **VAD gate** — in scope for v1, or deferred? (Off-by-default if included.)
- **Target platforms** — x86-only to start, or Jetson-aware from day one? (Affects
  the `numpy`-as-non-base-dep handling.)
- **Mic capture path** — through GStreamer (`alsasrc` / `pulsesrc`) to keep
  everything in one framework, or a separate capture path?
- **Windowing API** — the exact chunk/timestamp schema, and whether windowing is a
  constructor option on `AudioStream` or a separate `.frames()` view.

**Constraints to honor throughout** (from `CLAUDE.md`):

- Canonical PCM is 16 kHz / mono / `float32` / `[-1, 1]` with careful `int16`
  scaling.
- **No hardware-codec matrix, no `hw_accel`** — audio is trivially cheap; do not
  port `vstream`'s platform / encoder-discovery machinery.
- **In-only** — no output/publish side.
- **`numpy` is not a hard base dependency** (Jetson accelerated build must not be
  shadowed).
- Framework **configures no logging** (`astream.*` namespaces).
- Mirror `vstream`'s context-manager + iterator ergonomics so the two packages
  read alike.
- **No `opencv-python`** — audio goes straight through GStreamer.

**Deliver the plan** as phases with the frozen interfaces up front, the test
approach, the module layout, and the open-decisions list. **Wait for my
confirmation on the open decisions before writing any code.**

---
