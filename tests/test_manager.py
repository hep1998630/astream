"""Concurrency: N sources, one bad apple, and bounded queues."""

from __future__ import annotations

import threading
import time

import pytest

from astream import StreamManager, StreamState
from astream.backends.mock import End, Fail, MockBackend, Samples, Tone
from astream.clock import SystemClock
from astream.types import ConfigError

from conftest import ramp


def scripted(script, *, block_ms=20.0, **backend_kwargs):
    """A backend factory that keeps one instance across re-opens."""
    instance = []

    def factory(cfg):
        if not instance:
            instance.append(
                MockBackend(
                    cfg, script, block_ms=block_ms, clock=SystemClock(), **backend_kwargs
                )
            )
        return instance[0]

    return factory


def drain(manager, expected: int, timeout: float = 10.0) -> list:
    """Read until ``expected`` chunks have arrived or the sources are done.

    ``read()`` returning None is the authoritative "nothing more is coming" —
    it accounts for chunks still in flight inside a worker.
    """
    items = []
    deadline = time.monotonic() + timeout
    while len(items) < expected and time.monotonic() < deadline:
        item = manager.read(timeout=0.5)
        if item is None:
            break
        items.append(item)
    return items


def test_queue_mode_multiplexes_sources():
    with StreamManager() as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(0.5), End()]), chunk_ms=100)
        manager.add("mock://b", name="b", backend=scripted([Tone(0.5), End()]), chunk_ms=100)

        items = drain(manager, expected=10)

    names = {name for name, _ in items}
    assert names == {"a", "b"}
    assert len(items) == 10
    assert all(chunk.source in ("a", "b") for _, chunk in items)


def test_callback_mode_delivers_every_chunk():
    received: list[tuple[str, int]] = []
    lock = threading.Lock()

    def on_chunk(name, chunk):
        with lock:
            received.append((name, chunk.sample_index))

    with StreamManager(on_chunk=on_chunk) as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(0.5), End()]), chunk_ms=100)
        manager.add("mock://b", name="b", backend=scripted([Tone(0.3), End()]), chunk_ms=100)
        _wait_until_done(manager)

    assert sum(1 for name, _ in received if name == "a") == 5
    assert sum(1 for name, _ in received if name == "b") == 3


def test_a_dead_source_does_not_disturb_the_others():
    with StreamManager() as manager:
        manager.add(
            "mock://healthy", name="healthy", backend=scripted([Tone(1.0), End()]), chunk_ms=100
        )
        manager.add(
            "mock://dead",
            name="dead",
            backend=scripted([Fail("gone")], max_opens=1),
            chunk_ms=100,
            reconnect=False,
        )

        items = drain(manager, expected=10)
        _wait_until_done(manager)

        health = manager.aggregate_health()

    assert len([1 for name, _ in items if name == "healthy"]) == 10
    assert health.streams["dead"].state is StreamState.FAILED
    assert health.streams["healthy"].state is StreamState.EOF
    assert health.streams["dead"].error_count >= 1
    assert health.streams["healthy"].error_count == 0


def test_a_raising_callback_is_counted_not_fatal():
    calls = []

    def on_chunk(name, chunk):
        calls.append(name)
        raise RuntimeError("handler is broken")

    with StreamManager(on_chunk=on_chunk) as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(0.5), End()]), chunk_ms=100)
        _wait_until_done(manager)
        health = manager.health("a")

    assert len(calls) == 5  # every chunk was still delivered
    assert health.error_count == 5
    assert health.state is StreamState.EOF


def test_the_shared_queue_drops_rather_than_blocks():
    # Nothing reads the queue until the source is done — a full shared queue
    # must cost the workers nothing but the oldest audio.
    with StreamManager(queue_size=2) as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(2.0), End()]), chunk_ms=100)
        _wait_until_done(manager, timeout=10.0)
        health = manager.aggregate_health()
        pending = manager.pending

    emitted = health.streams["a"].chunks_emitted
    assert emitted == 20  # the source ran to the end regardless
    assert pending == 2  # never more than the queue holds
    assert health.queue_drops == emitted - pending
    assert health.to_dict()["queue_drops"] == health.queue_drops


def test_per_source_settings_are_independent():
    data = ramp(3200)
    with StreamManager() as manager:
        manager.add("mock://fine", name="fine", backend=scripted([Samples(data), End()]), chunk_ms=50)
        manager.add(
            "mock://coarse", name="coarse", backend=scripted([Samples(data), End()]), chunk_ms=200
        )
        items = drain(manager, expected=5)
        _wait_until_done(manager)

    sizes = {name: chunk.n_samples for name, chunk in items}
    assert sizes["fine"] == 800
    assert sizes["coarse"] == 3200


def test_remove_stops_one_source_only():
    with StreamManager() as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(30.0), End()]), chunk_ms=100)
        manager.add("mock://b", name="b", backend=scripted([Tone(30.0), End()]), chunk_ms=100)
        drain(manager, expected=4)

        manager.remove("a")

        assert manager.names == ["b"]
        assert manager.read(timeout=2.0) is not None


def test_iteration_ends_when_every_source_is_done():
    with StreamManager() as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(0.3), End()]), chunk_ms=100)
        manager.add("mock://b", name="b", backend=scripted([Tone(0.3), End()]), chunk_ms=100)

        items = list(manager)

    assert len(items) == 6


def test_stop_joins_every_thread():
    before = threading.active_count()
    manager = StreamManager()
    manager.add("mock://a", name="a", backend=scripted([Tone(60.0), End()]), chunk_ms=100)
    manager.add("mock://b", name="b", backend=scripted([Tone(60.0), End()]), chunk_ms=100)
    manager.start()
    drain(manager, expected=2)

    manager.stop()
    manager.stop()  # idempotent

    time.sleep(0.1)
    assert threading.active_count() == before


def test_aggregate_health_totals_match_the_parts():
    with StreamManager() as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(0.5), End()]), chunk_ms=100)
        manager.add("mock://b", name="b", backend=scripted([Tone(0.5), End()]), chunk_ms=100)
        list(manager)
        health = manager.aggregate_health()

    payload = health.to_dict()
    assert payload["stream_count"] == 2
    assert payload["totals"]["chunks_emitted"] == sum(
        h.chunks_emitted for h in health.streams.values()
    )
    assert payload["totals"]["samples_read"] == 16000
    assert str(health).startswith("2 streams")


def test_duplicate_names_are_refused():
    with StreamManager() as manager:
        manager.add("mock://a", name="a", backend=scripted([Tone(0.2), End()]))
        with pytest.raises(ConfigError):
            manager.add("mock://other", name="a", backend=scripted([Tone(0.2), End()]))


def test_invalid_manager_settings_are_refused():
    with pytest.raises(ConfigError):
        StreamManager(queue_size=0)
    with pytest.raises(ConfigError):
        StreamManager(drop_policy="middle")


def _wait_until_done(manager, timeout: float = 10.0) -> None:
    """Block until nothing more can arrive — without consuming anything.

    Reading while waiting would race the workers, and for the backpressure
    tests that turns "did the shared queue overflow?" into a question about
    thread scheduling. ``_finished()`` is the predicate ``read()`` itself uses:
    it waits for the workers, not just the sources, so a chunk still in flight
    inside a worker is not mistaken for the end.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if manager._finished():
            return
        time.sleep(0.005)
    raise AssertionError("sources did not finish in time")
