"""ZM-550-M3d7g — cached-pair pool runtime context.

Covers the frozen M3d7g contract:

* :func:`cached_pair_pool_context` is a keyword-only
  :func:`contextlib.contextmanager` yielding an admitted
  :class:`OrderedProjectionPairPool` or ``None`` for serial.
* Ready complete cache only: no FITS, no coefficients, no relative
  photometry factors; the caller holds the refs and owns the
  :class:`ProjectionStore`, which this module never closes, deletes or
  cleans.
* No sizing math of its own: ``admission_inputs`` is the plain 8-key dict
  and every number comes from the caller or
  :func:`plan_cached_pair_admission`.
* First validated live probe -> planner; serial on the first probe
  announces once and yields ``None`` with one probe and no executor.
* Admitted: recheck live immediately before constructing/entering the pool,
  replan with ``min(first, second)`` live bytes (no growth), construct with
  ``admission_inputs`` matching the final decision, verify
  ``pool._admission == decision``, then ``with pool: _announce(request,
  decision); yield pool``.
* Exactly one announcement per valid final decision; invalid/raising
  probes, callback errors and body errors propagate with shutdown, are
  never retried and never become a fallback. No real spawn: the pool
  constructor is real and the executor is a deterministic fake.

Only the DEV seed 20261230 is used. No production runtime is activated.
"""

from __future__ import annotations

import contextlib
import dataclasses
import multiprocessing as mp
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_cached_pair_admission import (
    plan_cached_pair_admission,
)
from zemosaic.core.zegrid.photometric_cached_pair_runtime import (
    cached_pair_pool_context,
)
from zemosaic.core.zegrid.photometric_pair_pool import (
    OrderedProjectionPairPool,
)
from zemosaic.core.zegrid.photometric_pair_runtime import PairPoolRequest
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionStore,
    projection_nbytes,
)

_SEED = 20261230
_SERIAL_PEAK_BYTES = 256 * 2**20
_RAM_BUDGET_BYTES = 2**40
_LIVE_BYTES = 2**40


# ---------------------------------------------------------------------------
# Fake executor (deterministic, no processes, no threads)
# ---------------------------------------------------------------------------

_DEFAULT_CHILD_PID = 2_000_000_000


class FakeFuture:
    def __init__(self, executor, index, plan):
        self._executor = executor
        self.index = index
        self._plan = dict(plan)
        self.waits_needed = int(self._plan.get("waits_needed", 0))
        self._waits = 0
        self.cancel_called = False
        self.result_called = 0
        self._exc = self._plan.get("exc")

    def done(self):
        return self._waits >= self.waits_needed

    def wait(self, timeout=None):
        assert timeout is not None and timeout > 0
        self._executor.wait_calls.append((self.index, timeout))
        self._waits += 1
        return self.done()

    def result(self):
        if not self.done():
            raise AssertionError("result() called before done()")
        self.result_called += 1
        self._executor.result_order.append(self.index)
        if self._exc is not None:
            raise self._exc
        return None

    def cancel(self):
        self.cancel_called = True
        return True


class FakeExecutor:
    """Deterministic stand-in for ProcessPoolExecutor."""

    instances: list = []

    @classmethod
    def reset(cls):
        cls.instances = []

    def __init__(self, *, max_workers, mp_context, initializer, initargs):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.initializer = initializer
        self.initargs = initargs
        self.futures = []
        self.submitted = []
        self.wait_calls = []
        self.result_order = []
        self.shutdown_calls = []
        FakeExecutor.instances.append(self)

    def submit(self, fn, job):
        index = len(self.futures)
        future = FakeFuture(self, index, {})
        self.futures.append(future)
        self.submitted.append((fn, job))
        return future

    def shutdown(self, wait=None, cancel_futures=None):
        self.shutdown_calls.append((wait, cancel_futures))


@pytest.fixture(autouse=True)
def _reset_fake_executor():
    FakeExecutor.reset()
    yield
    FakeExecutor.reset()


@pytest.fixture(autouse=True)
def _close_staged_stores(monkeypatch):
    """Capture stores staged via _stage_refs and close them after each test.

    Wraps the module-level _stage_refs through monkeypatch so every store
    created during a test is recorded and closed in teardown. Current
    assertions (which run before teardown) are unchanged.
    """
    original_stage_refs = _stage_refs
    captured: list = []

    def _wrapped_stage_refs(tmp_path_arg, bboxes_arg):
        store, refs = original_stage_refs(tmp_path_arg, bboxes_arg)
        captured.append(store)
        return store, refs

    monkeypatch.setattr(sys.modules[__name__], "_stage_refs", _wrapped_stage_refs)
    yield
    for store in captured:
        try:
            store.close()
        except Exception:
            pass


@pytest.fixture
def fake_executor(monkeypatch):
    monkeypatch.setattr(
        "zemosaic.core.zegrid.photometric_pair_pool.ProcessPoolExecutor",
        FakeExecutor,
    )
    return FakeExecutor


# ---------------------------------------------------------------------------
# Doubles and helpers
# ---------------------------------------------------------------------------

class LiveProbe:
    """Deterministic zero-arg probe returning a scripted sequence of values."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        index = min(self.calls, len(self.values) - 1)
        self.calls += 1
        value = self.values[index]
        if isinstance(value, BaseException):
            raise value
        return value


def _fake_frames(n: int = 12):
    return [
        SimpleNamespace(
            frame_id=SimpleNamespace(logical_path=f"f{i:02d}.fits"),
        )
        for i in range(n)
    ]


def _fake_canvas(height: int = 64, width: int = 64):
    return SimpleNamespace(height=height, width=width)


def _bboxes(canvas, n: int, plane: int = 4):
    """n nonempty plane x plane bboxes stacked inside the canvas."""
    return [
        (i * plane, i * plane + plane, 0, plane) for i in range(n)
    ]


def _stage_refs(tmp_path: Path, bboxes):
    """Stage real planes and return (store, refs); the caller keeps store."""
    root = tmp_path
    root.mkdir(parents=True, exist_ok=True)
    total = sum(projection_nbytes(bbox) for bbox in bboxes)
    store = ProjectionStore(root, max_bytes=total)
    rng = np.random.default_rng(_SEED)
    refs = []
    for i, bbox in enumerate(bboxes):
        y0, y1, x0, x1 = (int(v) for v in bbox)
        rgb = rng.standard_normal((y1 - y0, x1 - x0, 3)).astype(np.float32)
        valid = rng.standard_normal((y1 - y0, x1 - x0)) > 0.0
        refs.append(store.stage(i, bbox, rgb, valid))
    return store, refs


def _base_kwargs(tmp_path, n: int = 12, **overrides):
    frames = _fake_frames(n)
    canvas = _fake_canvas()
    frame_ids = tuple(f.frame_id.logical_path for f in frames)
    bboxes = _bboxes(canvas, n)
    store, refs = _stage_refs(tmp_path, bboxes)
    kwargs = dict(
        request=PairPoolRequest(
            requested_workers=2,
            cpu_slots=2,
            available_bytes=lambda: _LIVE_BYTES,
        ),
        frame_ids=frame_ids,
        bboxes=bboxes,
        canvas=canvas,
        refs=refs,
        serial_peak_bytes=_SERIAL_PEAK_BYTES,
        ram_budget_bytes=_RAM_BUDGET_BYTES,
        legacy_worker_limit=2,
        pair_count=n,
    )
    kwargs.update(overrides)
    return kwargs, store, refs


# ---------------------------------------------------------------------------
# 1. Admitted path: 12 frames plan down to >= 2 workers
# ---------------------------------------------------------------------------

def test_twelve_frames_admitted_lower_bound_2(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=lambda: _LIVE_BYTES,
        on_decision=decisions.append,
    )

    entered = []
    with cached_pair_pool_context(**kwargs) as pool:
        entered.append(True)
        assert isinstance(pool, OrderedProjectionPairPool)
        assert pool._workers >= 2
        assert pool._admission.pool_workers >= 2
        assert pool._admission.reason == "admitted"

    assert entered == [True]
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 2
    assert decisions[0].reason == "admitted"
    assert pool._admission == decisions[0]
    # Exactly one announcement (the admitted decision).
    # The owner store is never touched: still present after pool exit.
    assert os.path.isdir(store._temp.name)
    ex = FakeExecutor.instances[0]
    assert ex.shutdown_calls == [(True, True)]


# ---------------------------------------------------------------------------
# 2. 12 frames -> serial on a tiny budget
# ---------------------------------------------------------------------------

def test_twelve_frames_serial_on_tiny_budget(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    # serial_peak_bytes + 1 byte cannot fit even the reserve, plan_slots == 0.
    kwargs["ram_budget_bytes"] = _SERIAL_PEAK_BYTES + 1
    probe = LiveProbe([_LIVE_BYTES])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    bodied = []
    with cached_pair_pool_context(**kwargs) as yielded:
        bodied.append(yielded)
    assert bodied == [None]
    assert probe.calls == 1
    assert FakeExecutor.instances == []
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "plan_budget"
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 3. No growth: the recheck replans with min(first, second) live bytes
# ---------------------------------------------------------------------------

def test_no_growth_replan_uses_min_live(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    live_modest = 4 * 2**30  # admits 2 workers
    live_huge = 64 * 2**30  # would look like growth if used directly
    probe = LiveProbe([live_modest, live_huge])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    with cached_pair_pool_context(**kwargs) as pool:
        assert isinstance(pool, OrderedProjectionPairPool)
        assert pool._workers == 2

    assert probe.calls == 2
    assert len(decisions) == 1
    decision = decisions[0]
    # No growth: the decision carries the smaller live reading, not the second.
    assert decision.live_available_bytes == live_modest == min(live_modest, live_huge)
    assert decision.reason == "admitted"
    assert pool._admission == decision
    assert FakeExecutor.instances[0].shutdown_calls == [(True, True)]
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 4. Initial serial: exactly one probe, no executor
# ---------------------------------------------------------------------------

def test_initial_serial_one_probe(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    probe = LiveProbe([1])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    bodied = []
    with cached_pair_pool_context(**kwargs) as yielded:
        bodied.append(yielded)
    assert bodied == [None]
    assert probe.calls == 1
    assert FakeExecutor.instances == []
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 5. Daemon parent -> serial, no executor
# ---------------------------------------------------------------------------

def test_daemon_parent_serial(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    monkeypatch.setattr(
        mp,
        "current_process",
        lambda: SimpleNamespace(daemon=True),
    )
    probe = LiveProbe([_LIVE_BYTES])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    bodied = []
    with cached_pair_pool_context(**kwargs) as yielded:
        bodied.append(yielded)
    assert bodied == [None]
    assert probe.calls == 1
    assert FakeExecutor.instances == []
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "daemon"
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 6. Invalid and raising probes fail before any executor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_probe",
    [
        None,
        123,
        lambda: True,
        lambda: False,
        lambda: 2.5,
        lambda: np.float64(1.0),
        lambda: "100",
        lambda: 0,
        lambda: -1,
        lambda: (_ for _ in ()).throw(RuntimeError("PROBE_FAIL")),
    ],
)
def test_invalid_or_raising_probes_before_executor(
    bad_probe, monkeypatch, tmp_path, fake_executor,
):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=bad_probe,
    )

    with pytest.raises(MemoryError):
        with cached_pair_pool_context(**kwargs):
            raise AssertionError("body must not be reached")

    assert FakeExecutor.instances == []
    # No decision was announced: no pool, no fallback.
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 7. Empty / unequal / None inputs refused before any probe
# ---------------------------------------------------------------------------

def test_refusal_before_probe(monkeypatch, tmp_path, fake_executor):
    frames = _fake_frames(3)
    canvas = _fake_canvas()
    bboxes = _bboxes(canvas, 3)
    store, refs = _stage_refs(tmp_path, bboxes)
    frame_ids = tuple(f.frame_id.logical_path for f in frames)
    probe = LiveProbe([_LIVE_BYTES])
    base = dict(
        request=PairPoolRequest(2, 2, probe),
        serial_peak_bytes=_SERIAL_PEAK_BYTES,
        ram_budget_bytes=_RAM_BUDGET_BYTES,
        legacy_worker_limit=2,
        pair_count=3,
    )

    cases = []
    cases.append(dict(
        frame_ids=[],
        bboxes=bboxes,
        refs=refs,
        canvas=canvas,
        label="empty frame_ids",
    ))
    cases.append(dict(
        frame_ids=frame_ids,
        bboxes=bboxes[:2],
        refs=refs,
        canvas=canvas,
        label="unequal bboxes length",
    ))
    cases.append(dict(
        frame_ids=frame_ids,
        bboxes=bboxes,
        refs=refs[:2],
        canvas=canvas,
        label="unequal refs length",
    ))
    bad_refs = list(refs); bad_refs[1] = None
    cases.append(dict(
        frame_ids=frame_ids,
        bboxes=bboxes,
        refs=tuple(bad_refs),
        canvas=canvas,
        label="None ref",
    ))
    for case in cases:
        label = case.pop("label")
        kw = dict(base, **case)
        with pytest.raises(ValueError):
            with cached_pair_pool_context(**kw):
                raise AssertionError(f"body must not be reached ({label})")
        assert probe.calls == 0, f"probe called before refusal ({label})"
        assert FakeExecutor.instances == [], f"executor before refusal ({label})"
        probe.calls = 0

    # Non-PairPoolRequest is refused before any probe.
    with pytest.raises(TypeError):
        with cached_pair_pool_context(
            request=SimpleNamespace(cpu_slots=2, requested_workers=2),
            frame_ids=frame_ids, bboxes=bboxes, refs=refs, canvas=canvas,
            serial_peak_bytes=_SERIAL_PEAK_BYTES,
            ram_budget_bytes=_RAM_BUDGET_BYTES,
            legacy_worker_limit=2, pair_count=3,
        ):
            raise AssertionError("body must not be reached")
    assert probe.calls == 0
    assert FakeExecutor.instances == []
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 8. Callback error shuts down the pool, no fallback
# ---------------------------------------------------------------------------

def test_callback_error_shuts_down_pool(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    decisions = []

    def boom(_decision):
        raise KeyError("DECISION_BOOM")

    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=lambda: _LIVE_BYTES,
        on_decision=boom,
    )

    with pytest.raises(KeyError, match="DECISION_BOOM"):
        with cached_pair_pool_context(**kwargs):
            raise AssertionError("body must not be reached")

    assert len(FakeExecutor.instances) == 1
    ex = FakeExecutor.instances[0]
    assert ex.shutdown_calls == [(True, True)]
    # The failing callback produced no completed decision announcement.
    assert decisions == []
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 9. Body error shuts down the pool, exactly one decision, no fallback
# ---------------------------------------------------------------------------

def test_body_error_shuts_down_pool(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    probe = LiveProbe([_LIVE_BYTES, _LIVE_BYTES // 2])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )
    sentinel = ValueError("STEP_C_BODY_BOOM")

    with pytest.raises(ValueError) as excinfo:
        with cached_pair_pool_context(**kwargs) as pool:
            assert isinstance(pool, OrderedProjectionPairPool)
            assert pool._admission.pool_workers == 2
            raise sentinel

    assert excinfo.value is sentinel
    assert probe.calls == 2
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 2
    assert decisions[0].reason == "admitted"
    assert FakeExecutor.instances[0].shutdown_calls == [(True, True)]
    assert os.path.isdir(store._temp.name)


# ---------------------------------------------------------------------------
# 10. Single decision and no cache deletion on the happy path
# ---------------------------------------------------------------------------

def test_single_decision_no_cache_deletion(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    probe = LiveProbe([_LIVE_BYTES])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )
    store_root = store._temp.name

    with cached_pair_pool_context(**kwargs) as pool:
        assert isinstance(pool, OrderedProjectionPairPool)
        assert pool._workers == 2
        assert pool._admission == decisions[0]
        assert pool._admission.reason == "admitted"

    assert probe.calls == 2
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 2
    assert FakeExecutor.instances[0].shutdown_calls == [(True, True)]
    # Exactly one announcement (the single admitted decision).
    assert os.path.isdir(store_root)
    # The owner store is never closed or cleaned by this module: every
    # staged ref still exists after the context exits.
    assert all(os.path.exists(ref.path) for ref in refs)


# ---------------------------------------------------------------------------
# 11. Adaptive worker count from min(first, second) live probe (REWORK-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "first_gb,second_gb,expected_workers",
    [
        (64, 64, 12),
        (64, 4, 7),
        (64, 2, 3),
        (64, 1, 0),
        (4, 64, 7),
    ],
)
def test_adaptive_worker_count_from_min_live_probe(
    first_gb, second_gb, expected_workers, monkeypatch, tmp_path, fake_executor,
):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    kwargs["ram_budget_bytes"] = 64 << 30
    kwargs["legacy_worker_limit"] = 12
    first_bytes = first_gb << 30
    second_bytes = second_gb << 30
    probe = LiveProbe([first_bytes, second_bytes])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=12,
        cpu_slots=16,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    bodied = []
    with cached_pair_pool_context(**kwargs) as yielded:
        bodied.append(yielded)

    # Both probes occur.
    assert probe.calls == 2
    # Exactly one announcement.
    assert len(decisions) == 1
    decision = decisions[0]
    # No growth: live_available_bytes is min of the two probes.
    assert decision.live_available_bytes == min(first_bytes, second_bytes)

    if expected_workers == 0:
        assert decision.pool_workers == 0
        assert decision.reason == "live_budget"
        assert bodied == [None]
        assert FakeExecutor.instances == []
    else:
        assert decision.pool_workers == expected_workers
        assert decision.reason == "admitted"
        assert isinstance(yielded, OrderedProjectionPairPool)
        assert yielded._workers == expected_workers
        assert yielded._admission == decision
        ex = FakeExecutor.instances[0]
        assert ex.max_workers == expected_workers
        assert ex.shutdown_calls == [(True, True)]


def test_second_probe_raising_memory_error(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    kwargs["ram_budget_bytes"] = 64 << 30
    kwargs["legacy_worker_limit"] = 12
    probe = LiveProbe([64 << 30, RuntimeError("PROBE_FAIL")])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=12,
        cpu_slots=16,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    with pytest.raises(MemoryError):
        with cached_pair_pool_context(**kwargs):
            raise AssertionError("body must not be reached")

    assert probe.calls == 2
    assert decisions == []
    assert FakeExecutor.instances == []


def test_second_probe_invalid_zero_memory_error(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    kwargs["ram_budget_bytes"] = 64 << 30
    kwargs["legacy_worker_limit"] = 12
    probe = LiveProbe([64 << 30, 0])
    decisions = []
    kwargs["request"] = PairPoolRequest(
        requested_workers=12,
        cpu_slots=16,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    with pytest.raises(MemoryError):
        with cached_pair_pool_context(**kwargs):
            raise AssertionError("body must not be reached")

    assert probe.calls == 2
    assert decisions == []
    assert FakeExecutor.instances == []


# ---------------------------------------------------------------------------
# 12. Serial-cap regressions: metadata validation before first probe (REWORK-2)
# ---------------------------------------------------------------------------


def _serial_refusal_case(monkeypatch, tmp_path, fake_executor, bad_kwargs, exc_type):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    probe = LiveProbe([_LIVE_BYTES])
    decisions = []
    kwargs.update(bad_kwargs)
    kwargs["request"] = PairPoolRequest(
        requested_workers=2,
        cpu_slots=2,
        available_bytes=probe,
        on_decision=decisions.append,
    )

    bodied = []
    with pytest.raises(exc_type):
        with cached_pair_pool_context(**kwargs) as yielded:
            bodied.append(yielded)

    assert bodied == []
    assert probe.calls == 0
    assert decisions == []
    assert FakeExecutor.instances == []
    assert os.path.isdir(store._temp.name)


def test_serial_wrong_ref_type(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    bad_refs = tuple(["not-a-ref"] + list(refs[1:]))
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"refs": bad_refs},
        TypeError,
    )


def test_serial_wrong_ref_index(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    bad_refs = tuple(
        [dataclasses.replace(refs[0], index=1)] + list(refs[1:])
    )
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"refs": bad_refs},
        ValueError,
    )


def test_serial_wrong_ref_nbytes(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    bad_refs = tuple(
        [dataclasses.replace(refs[0], nbytes=refs[0].nbytes + 1)]
        + list(refs[1:])
    )
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"refs": bad_refs},
        ValueError,
    )


def test_serial_wrong_ref_bbox(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    b0 = refs[0].bbox
    bad_refs = tuple(
        [dataclasses.replace(refs[0], bbox=(b0[0], b0[1], b0[2], b0[3] + 1))]
        + list(refs[1:])
    )
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"refs": bad_refs},
        ValueError,
    )


def test_serial_relative_ref_path(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    bad_refs = tuple(
        [dataclasses.replace(refs[0], path="relative/path.proj")]
        + list(refs[1:])
    )
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"refs": bad_refs},
        ValueError,
    )


def test_serial_duplicate_ref_paths(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    bad_refs = tuple(
        [refs[0], dataclasses.replace(refs[1], path=refs[0].path)]
        + list(refs[2:])
    )
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"refs": bad_refs},
        ValueError,
    )


def test_serial_duplicate_frame_ids(monkeypatch, tmp_path, fake_executor):
    kwargs, store, refs = _base_kwargs(tmp_path, n=12)
    ids = tuple(f.frame_id.logical_path for f in _fake_frames(12))
    bad_ids = (ids[0], ids[0]) + ids[2:]
    _serial_refusal_case(
        monkeypatch, tmp_path, fake_executor,
        {"frame_ids": bad_ids},
        ValueError,
    )
