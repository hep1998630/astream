"""GStreamer transport: one pipeline shape for files, microphones and RTSP.

Only the *source* element differs::

    filesrc ! decodebin   \\
    rtspsrc ! decodebin    >--> audioconvert ! audioresample !
    autoaudiosrc          /     capsfilter(F32LE, 16000, mono) ! appsink

That shared tail is the whole normalization step — decode, downmix, resample
and format conversion — and it is why a file is "just another source" here.

There is deliberately **no** codec matrix, no hardware-acceleration flag and no
platform detection: audio decode is ~32 KB/s of work, there is no audio NVDEC,
and every one of those knobs would be complexity with nothing to buy. Host
differences (PulseAudio vs ALSA vs PipeWire) are delegated to ``autoaudiosrc``,
which is GStreamer's job, not ours.

PyGObject and the GStreamer plugin sets come from the system or the Docker
image in ``docker/`` — never from pip.
"""

from __future__ import annotations

import logging
import os
import threading
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402  (must follow require_version)

from ..config import StreamConfig
from ..convert import from_bytes
from ..source import describe
from ..types import AudioEOF, SourceError, SourceKind
from .base import AudioBackend, RawBlock

__all__ = ["GStreamerBackend"]

log = logging.getLogger("astream.pipeline")

_init_lock = threading.Lock()
_initialized = False

#: Source elements that pass ``autoaudiosrc``'s probe and then kill the process.
#:
#: ``autoaudiosrc`` chooses a source by setting each ``Source/Audio`` factory to
#: READY in rank order and keeping the first that succeeds. ``openalsrc`` ranks
#: last, so it is only reached once pulsesrc/alsasrc/jackaudiosrc/oss4src have
#: all failed — but it *passes* that probe on a machine with no audio hardware
#: at all, so autodetection selects it. OpenAL Soft then calls ``abort()`` when
#: capture actually starts.
#:
#: That is a SIGABRT from C on the reader thread: no exception, nothing for the
#: stream's FAILED handling to catch, and it fires in exactly the no-device case
#: the fallback chain exists to survive. The probe contract only works if
#: candidates answer honestly, and this one does not.
#:
#: Demoting to rank NONE drops it from the candidate list. Autodetection is
#: otherwise untouched — the honest candidates are still probed in order — and
#: an explicit ``mic_element="openalsrc"`` still works, because looking a
#: factory up by name ignores rank.
_UNSAFE_AUTODETECT_SOURCES = ("openalsrc",)

#: What ``autoaudiosrc`` substitutes when every real candidate fails its probe.
#: It is a synthetic signal generator, so an absent microphone would otherwise
#: look like a perfectly healthy stream. See ``_reject_synthetic_fallback``.
_AUTODETECT_FALLBACK = "audiotestsrc"


def _operator_ranked() -> frozenset[str]:
    """Element names pinned through ``GST_PLUGIN_FEATURE_RANK``.

    An explicit rank is a deliberate choice and outranks our default, so those
    names are left exactly as GStreamer parsed them.
    """
    names = set()
    for item in os.environ.get("GST_PLUGIN_FEATURE_RANK", "").split(","):
        name, sep, _rank = item.partition(":")
        if sep and name.strip():
            names.add(name.strip())
    return frozenset(names)


def _demote_unsafe_sources() -> None:
    """Take abort-on-capture sources out of ``autoaudiosrc``'s running."""
    pinned = _operator_ranked()
    registry = Gst.Registry.get()
    for name in _UNSAFE_AUTODETECT_SOURCES:
        if name in pinned:
            log.debug("%s rank pinned via GST_PLUGIN_FEATURE_RANK, leaving it", name)
            continue
        feature = registry.lookup_feature(name)
        if feature is None or feature.get_rank() == Gst.Rank.NONE:
            continue
        feature.set_rank(Gst.Rank.NONE)
        log.debug("demoted %s to rank NONE (aborts instead of failing)", name)


def _ensure_gst() -> None:
    global _initialized
    with _init_lock:
        if not _initialized:
            Gst.init(None)
            _demote_unsafe_sources()
            _initialized = True
            log.debug("GStreamer %s initialized", Gst.version_string())


class GStreamerBackend(AudioBackend):
    """Pulls canonical PCM out of an ``appsink``."""

    def __init__(self, config: StreamConfig) -> None:
        super().__init__(config)
        _ensure_gst()
        self._pipeline: Gst.Pipeline | None = None
        self._appsink: Gst.Element | None = None
        self._convert: Gst.Element | None = None
        self._decodebin: Gst.Element | None = None
        self._source: Gst.Element | None = None
        self._open = False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def open(self) -> None:
        cfg = self.config
        self.close()
        pipeline = Gst.Pipeline.new(f"astream-{cfg.label}")
        try:
            self._build(pipeline)
        except Exception:
            pipeline.set_state(Gst.State.NULL)
            raise

        self._pipeline = pipeline
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self._drain_bus_error()
            self.close()
            raise SourceError(f"cannot start pipeline for {describe(cfg.source)}")

        # Wait for the pipeline to actually reach PLAYING: a bad URL, a missing
        # file or a camera that never answers all surface here rather than as a
        # silent stream that produces nothing.
        change, state, _pending = pipeline.get_state(int(cfg.open_timeout * Gst.SECOND))
        if change == Gst.StateChangeReturn.FAILURE or state != Gst.State.PLAYING:
            self._drain_bus_error()
            self.close()
            raise SourceError(
                f"{describe(cfg.source)} did not start within {cfg.open_timeout}s"
            )
        self._reject_synthetic_fallback()
        self._open = True
        log.debug("pipeline playing for %s", cfg.label)

    def _reject_synthetic_fallback(self) -> None:
        """Fail if autodetection quietly handed us a test-tone generator.

        When no real candidate survives its probe, ``autoaudiosrc`` does not
        fail — it substitutes ``audiotestsrc``. The pipeline then negotiates,
        plays, and delivers perfectly well-formed *synthetic* audio.

        For both consumers of this package that is the worst available
        outcome. A missing microphone would report STREAMING with clean health
        counters, no errors and no gaps, while the keyword spotter listens to a
        generated tone forever. Silence that looks healthy is harder to notice
        than a source that is plainly dead, so a mic that isn't there has to
        read as a dead source.

        Only autodetection is second-guessed: an explicit
        ``mic_element="audiotestsrc"`` is a legitimate way to generate a test
        signal and is left alone.
        """
        source = self._source
        if source is None or self.config.mic_element == _AUTODETECT_FALLBACK:
            return
        if not isinstance(source, Gst.Bin):  # a concrete element, nothing to unwrap
            return

        iterator = source.iterate_elements()
        while True:
            result, element = iterator.next()
            if result != Gst.IteratorResult.OK:
                break
            if element.get_factory().get_name() == _AUTODETECT_FALLBACK:
                raise SourceError(
                    f"{self.config.mic_element} found no usable audio source and fell "
                    f"back to {_AUTODETECT_FALLBACK} (synthetic audio); no microphone "
                    "is available. Check the capture device, or name one explicitly "
                    "with mic_element=/device="
                )

    def close(self) -> None:
        pipeline, self._pipeline = self._pipeline, None
        self._appsink = None
        self._convert = None
        self._decodebin = None
        self._source = None
        self._open = False
        if pipeline is not None:
            pipeline.set_state(Gst.State.NULL)

    # ------------------------------------------------------------------
    # reading
    # ------------------------------------------------------------------
    def read(self, timeout: float) -> RawBlock | None:
        if not self._open or self._appsink is None:
            raise SourceError("read() on a closed GStreamer backend")

        sample = self._appsink.emit("try-pull-sample", int(timeout * Gst.SECOND))
        if sample is None:
            # Nothing arrived: either the source ended, it broke, or it is
            # simply quiet. Only the first two are events.
            error = self._poll_bus_error()
            if error is not None:
                raise SourceError(error)
            if self._appsink.props.eos:
                raise AudioEOF(f"{describe(self.config.source)} reached end of stream")
            return None

        buffer = sample.get_buffer()
        ok, info = buffer.map(Gst.MapFlags.READ)
        if not ok:  # pragma: no cover - would mean a broken buffer
            raise SourceError("could not map a GStreamer buffer")
        try:
            data = from_bytes(info.data, self.config.format, self.config.channels)
        finally:
            buffer.unmap(info)

        return RawBlock(
            data=data,
            monotonic_ts=_monotonic_now(),
            discontinuity=bool(buffer.has_flags(Gst.BufferFlags.DISCONT)),
        )

    # ------------------------------------------------------------------
    # pipeline construction
    # ------------------------------------------------------------------
    def _build(self, pipeline: Gst.Pipeline) -> None:
        cfg = self.config
        convert = _make("audioconvert")
        resample = _make("audioresample")
        capsfilter = _make("capsfilter")
        appsink = _make("appsink", "sink")

        capsfilter.set_property(
            "caps",
            Gst.Caps.from_string(
                "audio/x-raw"
                f",format={cfg.gst_format}"
                f",rate={cfg.sample_rate}"
                f",channels={cfg.channels}"
                ",layout=interleaved"
            ),
        )
        appsink.set_property("emit-signals", False)
        # We pace in Python (see astream.pacing) and never want the sink to
        # throttle the pipeline to the clock.
        appsink.set_property("sync", False)
        appsink.set_property("max-buffers", 64)
        # A live source may drop under load — history is worth less than
        # liveness there, and the DISCONT flag reports it. A file must not:
        # dropping would silently corrupt a batch transcript.
        appsink.set_property("drop", cfg.kind.is_live)

        source = self._make_source()
        tail = [convert, resample, capsfilter, appsink]
        for element in [source, *tail]:
            pipeline.add(element)
        _link_chain(tail)

        self._appsink = appsink
        self._convert = convert
        self._source = source

        if cfg.kind is SourceKind.MIC:
            _link(source, convert)
            return

        decodebin = _make("decodebin")
        pipeline.add(decodebin)
        self._decodebin = decodebin
        decodebin.connect("pad-added", self._on_decoded_pad)

        if cfg.kind is SourceKind.RTSP:
            # rtspsrc's pads appear only once the server answers, and a camera
            # usually offers video as well — link the audio one and leave the
            # rest alone.
            source.connect("pad-added", self._on_rtsp_pad)
        else:
            _link(source, decodebin)

    def _make_source(self) -> Gst.Element:
        cfg = self.config
        kind = cfg.kind

        if kind is SourceKind.FILE:
            path = describe(cfg.source)
            if not os.path.exists(path):
                raise SourceError(f"no such file: {path}")
            element = _make("filesrc")
            element.set_property("location", path)
            return element

        if kind is SourceKind.RTSP:
            element = _make("rtspsrc")
            element.set_property("location", describe(cfg.source))
            # TCP: UDP is routinely dropped across container NAT, and audio is
            # far too small for UDP's throughput advantage to matter.
            element.set_property("protocols", "tcp")
            element.set_property("latency", 200)
            element.set_property("timeout", int(cfg.open_timeout * 1_000_000))  # microseconds
            return element

        if kind is SourceKind.MIC:
            element = _make(cfg.mic_element)
            device = cfg.device or (
                describe(cfg.source) if _looks_like_device(describe(cfg.source)) else None
            )
            if device:
                if not _has_property(element, "device"):
                    raise SourceError(
                        f"{cfg.mic_element} has no 'device' property; use "
                        "mic_element='alsasrc' or 'pulsesrc' to select a device"
                    )
                element.set_property("device", device)
            return element

        raise SourceError(f"the GStreamer backend cannot handle a {kind} source")

    # ------------------------------------------------------------------
    # dynamic pads
    # ------------------------------------------------------------------
    def _on_rtsp_pad(self, _src: Gst.Element, pad: Gst.Pad) -> None:
        caps = pad.get_current_caps() or pad.query_caps(None)
        structure = caps.get_structure(0) if caps and caps.get_size() else None
        media = structure.get_string("media") if structure else None
        if media != "audio":
            log.debug("ignoring %s pad from rtspsrc", media)
            return
        if self._decodebin is None:  # pragma: no cover - defensive
            return
        sink_pad = self._decodebin.get_static_pad("sink")
        if sink_pad is None or sink_pad.is_linked():
            return
        if pad.link(sink_pad) != Gst.PadLinkReturn.OK:  # pragma: no cover
            log.warning("could not link the RTSP audio pad to decodebin")

    def _on_decoded_pad(self, _bin: Gst.Element, pad: Gst.Pad) -> None:
        caps = pad.get_current_caps() or pad.query_caps(None)
        name = caps.to_string() if caps else ""
        if not name.startswith("audio/x-raw"):
            log.debug("ignoring decoded pad: %s", name.split(",")[0])
            return
        if self._convert is None:  # pragma: no cover - defensive
            return
        sink_pad = self._convert.get_static_pad("sink")
        if sink_pad is None or sink_pad.is_linked():
            return
        if pad.link(sink_pad) != Gst.PadLinkReturn.OK:  # pragma: no cover
            log.warning("could not link the decoded audio pad")

    # ------------------------------------------------------------------
    # bus
    # ------------------------------------------------------------------
    def _poll_bus_error(self) -> str | None:
        if self._pipeline is None:
            return None
        bus = self._pipeline.get_bus()
        message = bus.pop_filtered(Gst.MessageType.ERROR)
        if message is None:
            return None
        error, debug = message.parse_error()
        log.debug("pipeline error: %s (%s)", error.message, debug)
        return error.message

    def _drain_bus_error(self) -> None:
        error = self._poll_bus_error()
        if error:
            log.warning("%s: %s", self.config.label, error)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _make(factory: str, name: str | None = None) -> Gst.Element:
    element = Gst.ElementFactory.make(factory, name)
    if element is None:
        raise SourceError(
            f"GStreamer element {factory!r} is unavailable — install the plugin "
            "set that provides it (see docker/Dockerfile.test)"
        )
    return element


def _link(src: Gst.Element, dst: Gst.Element) -> None:
    if not src.link(dst):
        raise SourceError(
            f"cannot link {src.get_factory().get_name()} to {dst.get_factory().get_name()}"
        )


def _link_chain(elements: list[Gst.Element]) -> None:
    for src, dst in zip(elements, elements[1:]):
        _link(src, dst)


def _has_property(element: Gst.Element, name: str) -> bool:
    return element.find_property(name) is not None


def _looks_like_device(value: str) -> bool:
    return value.startswith(("hw:", "plughw:", "sysdefault:", "/dev/snd/", "alsa_input."))


def _monotonic_now() -> float:
    # Deliberately the same clock the stream and health use — a block's
    # timestamp is only meaningful next to theirs.
    return time.monotonic()
