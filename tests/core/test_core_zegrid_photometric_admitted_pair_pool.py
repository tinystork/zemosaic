"""ZM-550-M3d7f — admitted cached pair pool: adaptive sizing via the planner.

Isolated, synthetic tests: no real images, no system RAM reading, no real
processes/threads (deterministic fake executor only), and no real high worker
launches.

Covers the M3d7f contract for
OrderedProjectionPairPool.__init__(frame_ids, bboxes, canvas, refs, *,
workers=None, admission_inputs=None):

* exactly one of workers / admission_inputs (raw mode capped at 1..2;
  admission sizes the pool via plan_cached_pair_admission before any spawn);
* planner ceiling 12 with ample resources and enough pairs;
* insufficient RAM reduces k through exact budget thresholds;
* caller cannot override frame_count/max_bbox_px (derived from metadata);
* serial reasons refuse before spawn, daemon included (caller handles serial);
* no mode / both modes invalid;
* raw workers=3 still rejected;
* fake executor: >=25 ordered jobs in a k=12 window, exactly that max_workers,
  bounded consumption, FIFO, failure propagation, shutdown.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_cached_pair_admission import (
    plan_cached_pair_admission,
)
from zemosaic.core.zegrid.photometric_pair_pool import OrderedProjectionPairPool
from zemosaic.core.zegrid.photometric_pair_worker import PairJob, PairResult
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
)

MiB = 2 ** 20
RESERVE = 256 * MiB
_WORKER_FIXED_BYTES = 512 * MiB
_FRAME_METADATA_BYTES = 65536
_CROP_BYTES_PER_PX = 256
_IPC_FIXED_BYTES = 16 * MiB

_DEFAULT_CHILD_PID = 2_000_000_000

# Admission input keys enforced by the pool. frame_count/max_bbox_px are
# derived by the pool from the validated metadata, never accepted from the
# caller.
_ADMISSION_KEYS = (
    "serial_peak_bytes", "ram_budget_bytes", "live_available_bytes",
    "cpu_slots", "requested_workers", "legacy_worker_limit", "pair_count",
    "parent_daemon",
)


def _step_bytes(frame_count: int, max_bbox_px: int) -> int:
    """Replicate the planner's per-worker step (W + I) for test oracles."""
    worker = (
        _WORKER_FIXED_BYTES
        + _FRAME_METADATA_BYTES * frame_count
        + _CROP_BYTES_PER_PX * max_bbox_px
    )
    ipc = max_bbox_px + 4 * ((max_bbox_px + 7) // 8) + _IPC_FIXED_BYTES
    return worker + ipc


def _budgets_for_k(k: int, frame_count: int, max_bbox_px: int, serial: int):
    """Budgets giving plan_slots == live_slots == k exactly (equality admitted)."""
    step = _step_bytes(frame_count, max_bbox_px)
    return serial + RESERVE + k * step, RESERVE + k * step


def _planner_kwargs(*, frame_count=6, max_bbox_px=4096, pair_count=15,
                    serial=2_000_000, k=12, **overrides):
    ram, live = _budgets_for_k(k, frame_count, max_bbox_px, serial)
    result = dict(
        serial_peak_bytes=serial,
        max_bbox_px=max_bbox_px,
        frame_count=frame_count,
        ram_budget_bytes=ram,
        live_available_bytes=live,
        cpu_slots=64,
        requested_workers=12,
        legacy_worker_limit=12,
        pair_count=pair_count,
        parent_daemon=False,
    )
    result.update(overrides)
    return result


def _admission_inputs(*, pair_count=15, serial=2_000_000, k=12,
                      frame_count=6, max_bbox_px=4096, **overrides):
    """8-key admission_inputs accepted by the pool (no frame_count/max_bbox_px)."""
    ram, live = _budgets_for_k(k, frame_count, max_bbox_px, serial)
    result = dict(
        serial_peak_bytes=serial,
        ram_budget_bytes=ram,
        live_available_bytes=live,
        cpu_slots=64,
        requested_workers=12,
        legacy_worker_limit=12,
        pair_count=pair_count,
        parent_daemon=False,
    )
    result.update(overrides)
    return result


def _canvas(h=256, w=256):
    return SimpleNamespace(height=h, width=w)


def _ids(n=6):
    return [f"frame{i:03d}.fits" for i in range(n)]


def _bboxes(n=6, size=64):
    return [(0, size, 0, size) for _ in range(n)]


def _refs(canvas, bboxes, tmp_path):
    root = tmp_path / "admitted-pool-refs"
    root.mkdir(parents=True, exist_ok=True)
    refs = []
    for i, bbox in enumerate(bboxes):
        refs.append(ProjectionRef(
            path=str(root / f"{i:020d}.proj"),
            index=i,
            bbox=tuple(int(v) for v in bbox),
            nbytes=projection_nbytes(bbox),
        ))
    return refs


def _make_job(ordinal, u=0, v=1):
    return PairJob(
        ordinal=ordinal,
        candidate=(1, int(u), int(v), 0, 1, 0, 1),
        common_bits=b"\x01",
    )


def _default_result(job):
    _n, u, v = job.candidate[0], job.candidate[1], job.candidate[2]
    return PairResult(
        ordinal=job.ordinal,
        u=u,
        v=v,
        pid=_DEFAULT_CHILD_PID,
        observation=(
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            np.array([4.0, 5.0, 6.0], dtype=np.float64),
            0.25,
        ),
        reads=2,
        decoded=2,
        reprojected=2,
        read_s=0.0,
        decode_s=0.0,
        reproject_s=0.0,
        stats_s=0.0,
    )


# ---------------------------------------------------------------------------
# Fake executor (deterministic, no processes, no threads)
# ---------------------------------------------------------------------------

class FakeFuture:
    def __init__(self, executor, index, fn, job, plan):
        self._executor = executor
        self.index = index
        self.fn = fn
        self.job = job
        self._plan = dict(plan)
        self.waits_needed = int(self._plan.get("waits_needed", 0))
        self._waits = 0
        self.cancel_called = False
        self.result_called = 0
        self._exc = self._plan.get("exc")
        builder = self._plan.get("result_builder")
        self._result = builder(job) if builder is not None else _default_result(job)

    def done(self):
        return self._waits >= self.waits_needed

    def wait(self, timeout=None):
        assert timeout is not None and timeout > 0
        self._executor.wait_calls.append((self.index, timeout))
        if self._executor.clock is not None:
            self._executor.clock["t"] += 0.25
        self._waits += 1
        return self.done()

    def result(self):
        if not self.done():
            raise AssertionError("result() called before done()")
        self.result_called += 1
        self._executor.result_order.append(self.index)
        if self._exc is not None:
            raise self._exc
        return self._result

    def cancel(self):
        self.cancel_called = True
        return True


class FakeExecutor:
    """Deterministic stand-in for ProcessPoolExecutor."""

    plans = {}
    clock = None
    instances = []

    @classmethod
    def reset(cls):
        cls.plans = {}
        cls.clock = None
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
        plan = FakeExecutor.plans.get(index, {})
        future = FakeFuture(self, index, fn, job, plan)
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


@pytest.fixture
def fake_executor(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_pool as pool_mod

    monkeypatch.setattr(pool_mod, "ProcessPoolExecutor", FakeExecutor)
    return FakeExecutor


# ---------------------------------------------------------------------------
# Planner-level: ceiling, exact thresholds, serial reasons
# ---------------------------------------------------------------------------

def test_planner_ceiling_12_with_ample_resources_and_enough_pairs():
    result = plan_cached_pair_admission(**_planner_kwargs(k=12))
    assert result.reason == "admitted"
    assert result.pool_workers == 12
    assert result.plan_slots == 12
    assert result.live_slots == 12


def test_planner_insufficient_ram_reduces_k_exact_thresholds():
    frame_count, max_bbox_px, pair_count, serial = 6, 4096, 15, 2_000_000
    step = _step_bytes(frame_count, max_bbox_px)
    base = _planner_kwargs(frame_count=frame_count, max_bbox_px=max_bbox_px,
                           pair_count=pair_count, serial=serial)
    ram12, live12 = _budgets_for_k(12, frame_count, max_bbox_px, serial)
    kw = dict(base); kw["ram_budget_bytes"] = ram12
    kw["live_available_bytes"] = live12
    assert plan_cached_pair_admission(**kw).pool_workers == 12

    ram11, _ = _budgets_for_k(11, frame_count, max_bbox_px, serial)
    kw = dict(base); kw["ram_budget_bytes"] = ram11
    kw["live_available_bytes"] = live12
    r = plan_cached_pair_admission(**kw)
    assert r.reason == "admitted"
    assert r.pool_workers == 11
    assert r.plan_slots == 11

    # One byte below the k=11 plan threshold reduces k to 10.
    kw = dict(base); kw["ram_budget_bytes"] = ram11 - 1
    kw["live_available_bytes"] = live12
    r = plan_cached_pair_admission(**kw)
    assert r.pool_workers == 10

    # plan_slots == 1 refuses the pool (plan_budget), no spawn.
    ram1, _ = _budgets_for_k(1, frame_count, max_bbox_px, serial)
    kw = dict(base); kw["ram_budget_bytes"] = ram1
    kw["live_available_bytes"] = live12
    r = plan_cached_pair_admission(**kw)
    assert r.reason == "plan_budget"
    assert r.pool_workers == 0


@pytest.mark.parametrize(
    "overrides,reason",
    [
        (dict(parent_daemon=True), "daemon"),
        (dict(requested_workers=1), "worker_limit"),
        (dict(requested_workers=0), "worker_limit"),
        (dict(legacy_worker_limit=0), "legacy_limit"),
        (dict(legacy_worker_limit=1), "legacy_limit"),
        (dict(cpu_slots=1), "cpu_limit"),
    ],
)
def test_planner_serial_reasons(overrides, reason):
    result = plan_cached_pair_admission(**_planner_kwargs(k=12, **overrides))
    assert result.reason == reason
    assert result.pool_workers == 0


def test_planner_plan_and_live_budget_serial():
    frame_count, max_bbox_px, pair_count, serial = 6, 4096, 15, 2_000_000
    base = _planner_kwargs(frame_count=frame_count, max_bbox_px=max_bbox_px,
                           pair_count=pair_count, serial=serial)
    ram12, live12 = _budgets_for_k(12, frame_count, max_bbox_px, serial)
    ram1, _ = _budgets_for_k(1, frame_count, max_bbox_px, serial)
    kw = dict(base); kw["ram_budget_bytes"] = ram1
    kw["live_available_bytes"] = live12
    assert plan_cached_pair_admission(**kw).reason == "plan_budget"
    live1 = RESERVE + _step_bytes(frame_count, max_bbox_px)
    kw = dict(base); kw["ram_budget_bytes"] = ram12
    kw["live_available_bytes"] = live1
    assert plan_cached_pair_admission(**kw).reason == "live_budget"


# ---------------------------------------------------------------------------
# Pool constructor: exactly one sizing mode
# ---------------------------------------------------------------------------

def test_exactly_one_sizing_mode_required(fake_executor, tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    admission = _admission_inputs(k=12)

    with pytest.raises(ValueError, match="exactly one"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs)
    assert FakeExecutor.instances == []

    with pytest.raises(ValueError, match="exactly one"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=2,
                                  admission_inputs=admission)
    assert FakeExecutor.instances == []


# ---------------------------------------------------------------------------
# Pool constructor: admission_inputs validation (exact keys, never mutated)
# ---------------------------------------------------------------------------

def test_admission_inputs_must_be_plain_dict(fake_executor, tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    # None admission_inputs with no workers -> "exactly one" (both absent).
    with pytest.raises(ValueError, match="exactly one"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs)
    assert FakeExecutor.instances == []
    # Non-dict, non-None admission_inputs -> "plain dict".
    for bad in [[], "{}", 42, True]:
        with pytest.raises(ValueError, match="plain dict"):
            OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                      admission_inputs=bad)
    assert FakeExecutor.instances == []


def test_admission_inputs_missing_key_rejected(fake_executor, tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    base = _admission_inputs(k=12)
    del base["ram_budget_bytes"]
    with pytest.raises(ValueError, match="missing"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=base)
    assert FakeExecutor.instances == []


def test_admission_inputs_extra_key_rejected(fake_executor, tmp_path):
    # frame_count / max_bbox_px are derived by the pool: caller cannot supply them.
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    for extra in ("frame_count", "max_bbox_px", "bogus"):
        base = _admission_inputs(k=12)
        base[extra] = 1
        with pytest.raises(ValueError, match="extra"):
            OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                      admission_inputs=base)
    assert FakeExecutor.instances == []


def test_admission_inputs_never_mutated(fake_executor, tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    admission = _admission_inputs(k=12)
    before = dict(admission)
    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    assert pool._workers == 12
    assert admission == before

    # Failure path also never mutates.
    failing = dict(_admission_inputs(k=12), parent_daemon=True)
    before = dict(failing)
    with pytest.raises(ValueError):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=failing)
    assert failing == before


# ---------------------------------------------------------------------------
# Pool constructor: admission sizing wiring
# ---------------------------------------------------------------------------

def test_admission_ceiling_12_sets_workers_and_immutable_decision(fake_executor, tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    admission = _admission_inputs(k=12)
    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    assert pool._workers == 12
    assert pool._admission is not None
    assert pool._admission.pool_workers == 12
    assert pool._admission.reason == "admitted"
    # Immutable frozen result.
    with pytest.raises(Exception):
        pool._admission.pool_workers = 0  # type: ignore[misc]


def test_admission_ram_reduces_k_before_executor(fake_executor, tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    frame_count, max_bbox_px, serial = 6, 4096, 2_000_000
    step = _step_bytes(frame_count, max_bbox_px)
    ram11 = serial + RESERVE + 11 * step
    live12 = RESERVE + 12 * step
    admission = _admission_inputs(k=12, ram_budget_bytes=ram11,
                                  live_available_bytes=live12)
    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    assert pool._workers == 11
    assert pool._admission.reason == "admitted"
    assert FakeExecutor.instances == []  # not yet spawned


def test_frame_count_max_bbox_px_derived_from_metadata(fake_executor, tmp_path):
    canvas = _canvas()
    small_ids = _ids(6)
    small_bboxes = _bboxes(6, 64)
    small_refs = _refs(canvas, small_bboxes, tmp_path / "small")
    large_bboxes = _bboxes(6, 200)
    large_refs = _refs(canvas, large_bboxes, tmp_path / "large")

    serial = 2_000_000
    step_small = _step_bytes(6, 4096)
    ram = serial + RESERVE + 12 * step_small
    live = RESERVE + 12 * step_small
    admission = _admission_inputs(k=12, ram_budget_bytes=ram,
                                  live_available_bytes=live)

    pool_small = OrderedProjectionPairPool(small_ids, small_bboxes, canvas,
                                           small_refs, admission_inputs=admission)
    assert pool_small._workers == 12

    step_large = _step_bytes(6, 40000)
    plan_slots_large = (ram - serial - RESERVE) // step_large
    assert plan_slots_large < 12
    pool_large = OrderedProjectionPairPool(small_ids, large_bboxes, canvas,
                                           large_refs, admission_inputs=admission)
    assert pool_large._workers == plan_slots_large
    assert pool_large._workers >= 2


# ---------------------------------------------------------------------------
# Pool constructor: serial reasons refuse before spawn (no executor)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "overrides,reason",
    [
        (dict(parent_daemon=True), "daemon"),
        (dict(requested_workers=1), "worker_limit"),
        (dict(legacy_worker_limit=0), "legacy_limit"),
        (dict(cpu_slots=1), "cpu_limit"),
    ],
)
def test_serial_admission_reasons_refuse_before_spawn(fake_executor, tmp_path,
                                                      overrides, reason):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    admission = _admission_inputs(k=12, **overrides)
    with pytest.raises(ValueError, match=reason):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=admission)
    assert FakeExecutor.instances == []


def test_admission_plan_budget_and_live_budget_refuse_before_spawn(fake_executor,
                                                                   tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    frame_count, max_bbox_px, serial = 6, 4096, 2_000_000
    step = _step_bytes(frame_count, max_bbox_px)
    ram1, _ = _budgets_for_k(1, frame_count, max_bbox_px, serial)
    live12 = RESERVE + 12 * step

    admission = _admission_inputs(k=12, ram_budget_bytes=ram1,
                                  live_available_bytes=live12)
    with pytest.raises(ValueError, match="plan_budget"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=admission)
    assert FakeExecutor.instances == []

    admission = _admission_inputs(k=12,
                                  ram_budget_bytes=serial + RESERVE + 12 * step,
                                  live_available_bytes=RESERVE + step)
    with pytest.raises(ValueError, match="live_budget"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=admission)
    assert FakeExecutor.instances == []


def test_admission_insufficient_work_refuses_before_spawn(fake_executor, tmp_path):
    canvas, bboxes = _canvas(), _bboxes(1)
    refs = _refs(canvas, bboxes, tmp_path)
    admission = _admission_inputs(k=12, frame_count=1, pair_count=0)
    with pytest.raises(ValueError, match="insufficient_work"):
        OrderedProjectionPairPool(_ids(1), bboxes, canvas, refs,
                                  admission_inputs=admission)
    assert FakeExecutor.instances == []


# ---------------------------------------------------------------------------
# Pool constructor: raw workers path unchanged (capped 1..2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 2])
def test_raw_workers_one_or_two(fake_executor, tmp_path, workers):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=workers)
    assert pool._workers == workers
    assert pool._admission is None
    assert FakeExecutor.instances == []


@pytest.mark.parametrize("bad_workers", [0, 3, True, False, 1.0, "2", -1])
def test_raw_workers_rejected_outside_1_2(fake_executor, tmp_path, bad_workers):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    with pytest.raises(ValueError):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  workers=bad_workers)
    assert FakeExecutor.instances == []


# ---------------------------------------------------------------------------
# Fake executor: k=12 window, >=25 ordered jobs, bounded FIFO, shutdown
# ---------------------------------------------------------------------------

def _build_admission_k12(tmp_path):
    ids, canvas, bboxes = _ids(), _canvas(), _bboxes()
    refs = _refs(canvas, bboxes, tmp_path)
    frame_count, max_bbox_px, serial = 6, 4096, 2_000_000
    ram, live = _budgets_for_k(12, frame_count, max_bbox_px, serial)
    admission = _admission_inputs(k=12, ram_budget_bytes=ram,
                                  live_available_bytes=live)
    return ids, canvas, bboxes, refs, admission


def test_fake_executor_k12_bounded_ordered_fifo_shutdown(fake_executor, tmp_path):
    ids, canvas, bboxes, refs, admission = _build_admission_k12(tmp_path)
    FakeExecutor.plans = {i: {"waits_needed": 1} for i in range(30)}

    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    assert pool._workers == 12
    assert pool._admission.pool_workers == 12

    consumed = []
    outstanding_at_consume = []
    with pool:
        ex = FakeExecutor.instances[0]
        assert ex.max_workers == 12

        def consume(result):
            outstanding_at_consume.append(len(ex.submitted) - len(consumed))
            consumed.append(result)

        n = pool.run_ordered([_make_job(o) for o in range(30)], consume)

    assert n == 30
    assert len(ex.submitted) == 30
    assert len(ex.futures) == 30
    assert [r.ordinal for r in consumed] == list(range(30))
    assert ex.result_order == list(range(30))
    assert max(outstanding_at_consume) == 12
    assert all(o <= 12 for o in outstanding_at_consume)
    assert ex.shutdown_calls == [(True, True)]


def test_fake_executor_k12_empty_batch_shuts_down(fake_executor, tmp_path):
    ids, canvas, bboxes, refs, admission = _build_admission_k12(tmp_path)
    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    with pool:
        assert pool.run_ordered([], lambda _r: None) == 0
    assert FakeExecutor.instances[0].shutdown_calls == [(True, True)]


def test_fake_executor_k12_failure_propagation_shutdown(fake_executor, tmp_path):
    ids, canvas, bboxes, refs, admission = _build_admission_k12(tmp_path)
    # Job 5 fails; everything else succeeds.
    FakeExecutor.plans = {5: {"waits_needed": 1, "exc": RuntimeError("POOL_BOOM")}}

    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    consumed = []
    with pytest.raises(RuntimeError, match="POOL_BOOM"):
        with pool:
            pool.run_ordered([_make_job(o) for o in range(30)], consumed.append)

    assert [r.ordinal for r in consumed] == [0, 1, 2, 3, 4]
    ex = FakeExecutor.instances[0]
    assert ex.max_workers == 12
    # The failing future's result was read exactly once (no replay).
    assert ex.futures[5].result_called == 1
    # All still-pending futures were cancelled.
    assert all(f.cancel_called for f in ex.futures[5:])
    assert ex.shutdown_calls == [(True, True)]

    # Pool is broken: no further runs.
    with pytest.raises(RuntimeError, match="not active"):
        pool.run_ordered([_make_job(0)], consumed.append)

# ---------------------------------------------------------------------------
# REWORK-1: input contract defects (dict subclasses and heterogeneous keys)
# ---------------------------------------------------------------------------

class _DerivedDict(dict):
    """dict subclass that must be rejected as not a plain dict."""


def test_admission_inputs_dict_subclass_rejected(fake_executor, tmp_path):
    ids, canvas, bboxes, refs, admission = _build_admission_k12(tmp_path)

    # Normal plain dict still allows 12 (control).
    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                     admission_inputs=admission)
    assert pool._workers == 12
    assert pool._admission.pool_workers == 12
    assert FakeExecutor.instances == []

    # dict subclass wrongly allowed before: now rejected with ValueError,
    # before any executor and without mutating the input.
    derived = _DerivedDict(admission)
    before = dict(admission)
    with pytest.raises(ValueError, match="plain dict"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=derived)
    assert FakeExecutor.instances == []
    assert derived == before  # no mutation


def test_admission_inputs_heterogeneous_keys_rejected(fake_executor, tmp_path):
    ids, canvas, bboxes, refs, admission = _build_admission_k12(tmp_path)

    # Mix of str keys plus a str 'extra' and an int 99 key: before rework this
    # raised TypeError from sorting heterogeneous extras; now ValueError.
    bad = {**admission, "extra": 0, 99: 0}
    before = dict(bad)
    with pytest.raises(ValueError, match="keys must be strings"):
        OrderedProjectionPairPool(ids, bboxes, canvas, refs,
                                  admission_inputs=bad)
    assert FakeExecutor.instances == []
    assert bad == before  # no mutation
