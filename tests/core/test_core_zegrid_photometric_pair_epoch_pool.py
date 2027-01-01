"""ZM-550 PERF-ADAPTIVE-P6 — guarded cached-projection epoch pool opening.

Uses real P1-P4 decisions, real projection metadata validation and the real
OrderedProjectionPairPool context with a fake ProcessPoolExecutor only (no
process spawn). Sensor samples and the clock are patched per test.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

import zemosaic.core.zegrid.photometric_pair_epoch_pool as epoch_pool
import zemosaic.core.zegrid.photometric_pair_pool as pair_pool
from zemosaic.core.zegrid.photometric_pair_epoch_pool import (
    PairPressureBlocked,
    open_guarded_pair_pool,
)
from zemosaic.core.zegrid.photometric_pair_memory import (
    estimate_cached_pair_memory,
)
from zemosaic.core.zegrid.photometric_pair_pressure import PairPressureSample
from zemosaic.core.zegrid.photometric_pair_worker import (
    init_projection_pair_worker,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
)

GiB = 1024 ** 3

CANVAS = SimpleNamespace(width=1000, height=1000)
BBOX = (0, 1000, 0, 1000)
FRAME_IDS = ("f0", "f1")
BBOXES = (BBOX, BBOX)
REFS = tuple(
    ProjectionRef(
        path=f"/tmp/zemosaic_p6_proj_{i}.bin", index=i, bbox=BBOX,
        nbytes=projection_nbytes(BBOX),
    )
    for i in range(2)
)
MAX_BBOX_PX = 1_000_000
FRAME_COUNT = 2
PARENT_BYTES = 100_000_000
TOTAL_PHYS = 32 * GiB
TOTAL_COMMIT = 48 * GiB

_EST = estimate_cached_pair_memory(
    max_bbox_px=MAX_BBOX_PX, frame_count=FRAME_COUNT,
    parent_bytes=PARENT_BYTES, ram_budget_bytes=10 ** 13,
    live_available_bytes=10 ** 13,
)
STEP = _EST.step_bytes
RESERVE = _EST.reserve_bytes
BASE_RAM_BUDGET = PARENT_BYTES + RESERVE + 12 * STEP  # plan_slots = 12
BASE_LIVE = 20 * GiB
BASE_COMMIT = 30 * GiB

BASE_PLAN = {
    "enabled": False,
    "fallback_reason": "no_gain_vs_conservative",
    "workers": 7,
    "conservative_workers": 7,
    "requested_workers": 14,
    "budget_bytes": 7_000_000,
}
BASE_LIMIT_INPUTS = {
    "requested_workers": None,
    "accessible_cpu_slots": 16,
    "worker_budget_bytes": 7_000_000,
    "footprint_bytes": 1_000_000,
    "bundle_workers": 7,
    "effective_workers": 7,
    "gauge_pairs_plan": BASE_PLAN,
    "active_scheduler": True,
    "credit_applied": False,
    "credit_open": False,
}

NOW = 2_500_000_000


def _sample(
    *, start, end, total_phys=TOTAL_PHYS, live=BASE_LIVE,
    total_commit=TOTAL_COMMIT, commit=BASE_COMMIT, pages=1000, reason=None,
):
    return PairPressureSample(
        start_monotonic_ns=start,
        end_monotonic_ns=end,
        total_phys_bytes=total_phys,
        live_available_bytes=live,
        total_commit_bytes=total_commit,
        commit_available_bytes=commit,
        pages_out_total=pages,
        reason=reason,
    )


ANCHOR = _sample(start=0, end=1_000_000_000, pages=1000)
SAMPLE1 = _sample(start=1_000_000_000, end=2_000_000_000, pages=1000)
SAMPLE2 = _sample(start=2_000_000_000, end=2_200_000_000, pages=1000)


@pytest.fixture
def fake_executor(monkeypatch):
    class FakeExecutor:
        instances = []
        raise_on_init = None
        raise_on_shutdown = None

        def __init__(self, max_workers=None, mp_context=None,
                     initializer=None, initargs=None):
            self.max_workers = max_workers
            self.mp_context = mp_context
            self.initializer = initializer
            self.initargs = initargs
            self.shutdown_calls = []
            FakeExecutor.instances.append(self)
            if FakeExecutor.raise_on_init is not None:
                raise FakeExecutor.raise_on_init

        def shutdown(self, wait=None, cancel_futures=None):
            self.shutdown_calls.append((wait, cancel_futures))
            if FakeExecutor.raise_on_shutdown is not None:
                raise FakeExecutor.raise_on_shutdown

    FakeExecutor.instances = []
    FakeExecutor.raise_on_init = None
    FakeExecutor.raise_on_shutdown = None
    monkeypatch.setattr(
        pair_pool, "ProcessPoolExecutor", FakeExecutor,
    )
    return FakeExecutor


def _patch_sensors(monkeypatch, samples, *, clock_values=None):
    calls = []
    it = iter(samples)

    def fake_sample(*, live_available_bytes_fn):
        calls.append(live_available_bytes_fn)
        item = next(it)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(
        epoch_pool, "sample_pair_pressure", fake_sample,
    )
    if clock_values is None:
        clock_values = [NOW]

    clock_calls = []

    def fake_clock():
        value = clock_values[min(len(clock_calls), len(clock_values) - 1)]
        clock_calls.append(value)
        return value

    monkeypatch.setattr(epoch_pool.time, "monotonic_ns", fake_clock)
    return calls, clock_calls


def _args(**overrides):
    args = dict(
        frame_ids=FRAME_IDS,
        bboxes=BBOXES,
        canvas=CANVAS,
        refs=REFS,
        parent_bytes=PARENT_BYTES,
        ram_budget_bytes=BASE_RAM_BUDGET,
        limit_inputs=dict(BASE_LIMIT_INPUTS, gauge_pairs_plan=dict(BASE_PLAN)),
        state=epoch_pool.RampState(),
        remaining_pairs=100_000,
        rates=(),
        qualified=True,
        drained=True,
        anchor=ANCHOR,
        live_available_bytes_fn=lambda: BASE_LIVE,
    )
    args.update(overrides)
    return args


def _assert_shutdown(executor):
    assert executor.shutdown_calls == [(True, True)]


# ---------------------------------------------------------------------------
# Normal guarded opening: cold start above legacy RAM-only, ramp 8 -> 10
# ---------------------------------------------------------------------------

def test_cold_start_above_legacy_ram_only_cap(monkeypatch, fake_executor):
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    with open_guarded_pair_pool(**_args()) as opened:
        assert opened is not None
        pool, decision = opened
        assert decision.reason == "cold_start"
        assert decision.ceiling == 12  # legacy_workers=7 ignored (RAM-only)
        assert decision.state.workers == 8
        assert pool._admission == decision
        assert pool._workers == 8
        assert len(fake_executor.instances) == 1
        executor = fake_executor.instances[0]
        assert executor.max_workers == 8
        assert executor.initializer is init_projection_pair_worker
        assert executor.initargs == (FRAME_IDS, BBOXES, CANVAS, REFS)
        _assert_shutdown_executor_pending(executor)
    _assert_shutdown(executor)
    # Pool is single-use after the guarded open.
    with pytest.raises(RuntimeError):
        with pool:
            pass


def _assert_shutdown_executor_pending(executor):
    assert executor.shutdown_calls == []


def test_stable_rate_ramps_8_to_10_next_epoch(monkeypatch, fake_executor):
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    state = epoch_pool.RampState(
        workers=8, baseline_rate=None, locked=False,
    )
    args = _args(state=state, rates=(50.0, 50.0))
    with open_guarded_pair_pool(**args) as opened:
        pool, decision = opened
        assert decision.reason == "trial_grow"
        assert decision.state.workers == 10
        assert decision.state.baseline_rate == 50.0
        assert pool._workers == 10
        assert fake_executor.instances[0].max_workers == 10


def test_hard_user_cpu_and_plan_caps(monkeypatch, fake_executor):
    # Manual user cap 4.
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    limits = dict(BASE_LIMIT_INPUTS, gauge_pairs_plan=dict(BASE_PLAN))
    limits["requested_workers"] = 4
    with open_guarded_pair_pool(**_args(limit_inputs=limits)) as (pool, dec):
        assert dec.ceiling == 4
        assert dec.state.workers == 4
        assert fake_executor.instances[-1].max_workers == 4

    # CPU affinity cap (accessible 8 -> cpu_limit 6).
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    limits = dict(BASE_LIMIT_INPUTS)
    limits["accessible_cpu_slots"] = 8
    limits["gauge_pairs_plan"] = dict(BASE_PLAN, requested_workers=6)
    with open_guarded_pair_pool(**_args(limit_inputs=limits)) as (pool, dec):
        assert dec.ceiling == 6
        assert dec.state.workers == 6
        assert fake_executor.instances[-1].max_workers == 6

    # P1 plan slots cap 9.
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    budget9 = PARENT_BYTES + RESERVE + 9 * STEP + 5
    with open_guarded_pair_pool(
        **_args(ram_budget_bytes=budget9),
    ) as (pool, dec):
        assert dec.ceiling == 9
        assert dec.state.workers == 8
        assert fake_executor.instances[-1].max_workers == 8


# ---------------------------------------------------------------------------
# Pressure samples: young/stale, decreasing clock, pressure vs unknown
# ---------------------------------------------------------------------------

def test_young_or_stale_anchor_and_stale_samples_refuse_without_executor(
    monkeypatch, fake_executor,
):
    # Young anchor: <1s interval to sample1 (samples are taken, no launch).
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    young_anchor = _sample(start=1_000_000_000, end=1_500_000_000)
    with open_guarded_pair_pool(**_args(anchor=young_anchor)) as got:
        assert got is None
    assert fake_executor.instances == []

    # Stale anchor: interval > 30s.
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    stale_anchor = _sample(start=-41_000_000_000, end=-40_000_000_000)
    with open_guarded_pair_pool(**_args(anchor=stale_anchor)) as got:
        assert got is None
    assert fake_executor.instances == []

    # Fresh samples but stale at evaluation time (now too old).
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2], clock_values=[3_500_000_000])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []


def test_decreasing_clock_refuses_without_executor(monkeypatch, fake_executor):
    _patch_sensors(
        monkeypatch, [SAMPLE1, SAMPLE2],
        clock_values=[2_500_000_000, 1_000_000_000],
    )
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []


def test_rising_pages_is_diagnostic_and_opens_guarded_pool(
    monkeypatch, fake_executor,
):
    rising = _sample(
        start=SAMPLE1.start_monotonic_ns, end=SAMPLE1.end_monotonic_ns,
        pages=1001,
    )
    _patch_sensors(monkeypatch, [rising, SAMPLE2])
    with open_guarded_pair_pool(**_args()) as opened:
        assert opened is not None
        pool, decision = opened
        assert decision.reason == "cold_start"
        assert pool._workers == 8
    assert len(fake_executor.instances) == 1


def test_explicit_pressure_raises_distinct_blocked(monkeypatch, fake_executor):
    # Low physical headroom on the second sample.
    low = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        live=512 * 1024 ** 2,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, low])
    with pytest.raises(PairPressureBlocked):
        with open_guarded_pair_pool(**_args()):
            pass
    assert fake_executor.instances == []


def test_unknown_pressure_and_unavailable_pdh_refuse_without_executor(
    monkeypatch, fake_executor,
):
    unavailable = _sample(
        start=SAMPLE1.start_monotonic_ns, end=SAMPLE1.end_monotonic_ns,
        pages=None, reason="pages_out_unavailable",
    )
    _patch_sensors(monkeypatch, [unavailable, SAMPLE2])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []

    unknown_total = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        reason="pages_out_close_failed", pages=None,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, unknown_total])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []


def test_inconsistent_totals_refuse(monkeypatch, fake_executor):
    # Commit total mismatch between anchor and sample2 (P3 ignores it).
    mismatch = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        total_commit=TOTAL_COMMIT + GiB,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, mismatch])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []

    # Physical total mismatch is rejected by P3 itself.
    mismatch_phys = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        total_phys=TOTAL_PHYS + GiB,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, mismatch_phys])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []

    # Overlapping samples (sample2 starts before sample1 ends).
    overlap = _sample(
        start=SAMPLE1.end_monotonic_ns - 1_000_000_000,
        end=SAMPLE2.end_monotonic_ns,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, overlap])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []


# ---------------------------------------------------------------------------
# Second sample minima: shrink / no growth
# ---------------------------------------------------------------------------

def test_second_live_drop_shrinks_final_decision(monkeypatch, fake_executor):
    live_drop = RESERVE + 4 * STEP + 5
    low_live = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        live=live_drop,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, low_live])
    with open_guarded_pair_pool(**_args()) as (pool, dec):
        assert dec.ceiling == 4
        assert dec.state.workers == 4
        assert pool._workers == 4
        assert fake_executor.instances[-1].max_workers == 4


def test_second_commit_drop_shrinks_final_decision(monkeypatch, fake_executor):
    commit_drop = RESERVE + 3 * STEP + 5
    low_commit = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        commit=commit_drop,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, low_commit])
    with open_guarded_pair_pool(**_args()) as (pool, dec):
        assert dec.ceiling == 3
        assert dec.state.workers == 3
        assert fake_executor.instances[-1].max_workers == 3


def test_no_growth_when_second_sample_is_larger(monkeypatch, fake_executor):
    first_live = RESERVE + 9 * STEP + 5  # live_slots = 9
    first = _sample(
        start=SAMPLE1.start_monotonic_ns, end=SAMPLE1.end_monotonic_ns,
        live=first_live,
    )
    larger = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        live=25 * GiB, commit=40 * GiB,
    )
    state = epoch_pool.RampState(
        workers=8, baseline_rate=None, locked=False,
    )
    _patch_sensors(monkeypatch, [first, larger])
    with open_guarded_pair_pool(
        **_args(state=state, rates=(50.0, 50.0)),
    ) as (pool, dec):
        # First ceiling is 9; room for a full +2 trial is absent, so hold 8.
        assert dec.ceiling == 9
        assert dec.state.workers == 8
        assert fake_executor.instances[-1].max_workers == 8


# ---------------------------------------------------------------------------
# Refusals before samples: flags, daemon, P4 disabled, no executor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("overrides", [
    dict(qualified=False),
    dict(drained=False),
    dict(limit_inputs=dict(BASE_LIMIT_INPUTS, credit_applied=True)),
    dict(limit_inputs=dict(BASE_LIMIT_INPUTS, credit_open=True)),
    dict(limit_inputs=dict(BASE_LIMIT_INPUTS, requested_workers=0)),
])
def test_flag_and_disabled_refusals_never_sample_or_spawn(
    monkeypatch, fake_executor, overrides,
):
    def boom(**_kw):
        raise AssertionError("must not sample")

    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", boom)
    with open_guarded_pair_pool(**_args(**overrides)) as got:
        assert got is None
    assert fake_executor.instances == []


def test_daemon_refused_before_samples_and_rechecked(monkeypatch, fake_executor):
    def boom(**_kw):
        raise AssertionError("must not sample")

    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", boom)
    daemon_proc = SimpleNamespace(daemon=True)
    monkeypatch.setattr(
        epoch_pool.multiprocessing, "current_process",
        lambda: daemon_proc,
    )
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []

    # Daemon becomes True only at the pre-entry recheck.
    monkeypatch.undo()
    monkeypatch.setattr(
        pair_pool, "ProcessPoolExecutor", fake_executor,
    )
    values = [False, True]
    calls = []

    def current_process():
        idx = min(len(calls), len(values) - 1)
        calls.append(1)
        return SimpleNamespace(daemon=values[idx])

    monkeypatch.setattr(
        epoch_pool.multiprocessing, "current_process", current_process,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert len(calls) == 2
    assert fake_executor.instances == []


# ---------------------------------------------------------------------------
# Structural validation (raises), metadata, no caller override
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("overrides,exc", [
    (dict(bboxes=((0, 0, 0, 10), (0, 1, 0, 1))), ValueError),
    (dict(canvas=SimpleNamespace(width=10, height=10)), ValueError),
    (dict(frame_ids=("f0",), bboxes=(BBOX,), refs=(REFS[0],)), ValueError),
    (dict(frame_ids=(True, False)), ValueError),
    (dict(parent_bytes=True), ValueError),
    (dict(parent_bytes=0), ValueError),
    (dict(ram_budget_bytes=False), ValueError),
    (dict(ram_budget_bytes=-5), ValueError),
    (dict(remaining_pairs=True), ValueError),
    (dict(remaining_pairs=1), ValueError),
    (dict(remaining_pairs=2.0), ValueError),
    (dict(rates=[]), ValueError),
    (dict(rates={}), ValueError),
    (dict(state={"workers": 0}), ValueError),
    (dict(qualified=1), ValueError),
    (dict(drained=0), ValueError),
    (dict(anchor=object()), ValueError),
    (dict(live_available_bytes_fn=None), ValueError),
    (dict(limit_inputs=[("x", 1)]), ValueError),
    (dict(limit_inputs=dict(BASE_LIMIT_INPUTS, workers=8)), ValueError),
])
def test_invalid_inputs_raise_before_samples(
    monkeypatch, fake_executor, overrides, exc,
):
    def boom(**_kw):
        raise AssertionError("must not sample")

    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", boom)
    with pytest.raises(exc):
        with open_guarded_pair_pool(**_args(**overrides)):
            pass
    assert fake_executor.instances == []


def test_parent_over_budget_is_memoryerror_before_samples(
    monkeypatch, fake_executor,
):
    def boom(**_kw):
        raise AssertionError("must not sample")

    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", boom)
    with pytest.raises(MemoryError):
        with open_guarded_pair_pool(
            **_args(parent_bytes=BASE_RAM_BUDGET + 1),
        ):
            pass
    assert fake_executor.instances == []


def test_limit_inputs_plan_is_defensively_copied(monkeypatch, fake_executor):
    captured = {}
    real_resolve = epoch_pool.resolve_pair_ramp_limits

    def spy(**kwargs):
        captured.update(kwargs)
        return real_resolve(**kwargs)

    monkeypatch.setattr(epoch_pool, "resolve_pair_ramp_limits", spy)
    plan = dict(
        BASE_PLAN,
        identity={"schema": "x", "frames": ["f0", "f1"]},
    )
    inputs = dict(BASE_LIMIT_INPUTS, gauge_pairs_plan=plan)
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    with open_guarded_pair_pool(**_args(limit_inputs=inputs)) as got:
        assert got is not None
    assert captured["gauge_pairs_plan"] is not plan
    assert captured["gauge_pairs_plan"]["identity"] is not plan["identity"]
    assert captured["gauge_pairs_plan"]["identity"]["frames"] is not \
        plan["identity"]["frames"]


def test_constructor_decision_mismatch_raises_before_entry(
    monkeypatch, fake_executor,
):
    real_cls = epoch_pool._GuardedProjectionPairPool

    def tampered(frame_ids, bboxes, canvas, refs, *, admission_inputs):
        bad = dataclasses.replace(
            admission_inputs,
            commit_available_bytes=RESERVE + 6 * STEP + 5,
        )
        return real_cls(
            frame_ids, bboxes, canvas, refs, admission_inputs=bad,
        )

    monkeypatch.setattr(
        epoch_pool, "_GuardedProjectionPairPool", tampered,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    with pytest.raises(RuntimeError, match="does not match"):
        with open_guarded_pair_pool(**_args()):
            pass
    assert fake_executor.instances == []


# ---------------------------------------------------------------------------
# Error propagation: MemoryError, probes, body, shutdown, no retry
# ---------------------------------------------------------------------------

def test_memoryerror_and_probe_exceptions_propagate(monkeypatch, fake_executor):
    _patch_sensors(monkeypatch, [MemoryError("live probe OOM")])
    with pytest.raises(MemoryError):
        with open_guarded_pair_pool(**_args()):
            pass
    assert fake_executor.instances == []

    _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    real_eval = epoch_pool.evaluate_pair_pressure

    def boom(*_a, **_k):
        raise RuntimeError("evaluation boom")

    monkeypatch.setattr(epoch_pool, "evaluate_pair_pressure", boom)
    with pytest.raises(RuntimeError, match="evaluation boom"):
        with open_guarded_pair_pool(**_args()):
            pass
    assert fake_executor.instances == []
    monkeypatch.setattr(epoch_pool, "evaluate_pair_pressure", real_eval)


def test_body_and_shutdown_failures_propagate_without_retry(
    monkeypatch, fake_executor,
):
    calls, _ = _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    with pytest.raises(RuntimeError, match="body boom"):
        with open_guarded_pair_pool(**_args()):
            raise RuntimeError("body boom")
    assert len(calls) == 2
    assert len(fake_executor.instances) == 1
    _assert_shutdown(fake_executor.instances[0])

    calls, _ = _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    fake_executor.raise_on_shutdown = OSError("shutdown boom")
    with pytest.raises(OSError, match="shutdown boom"):
        with open_guarded_pair_pool(**_args()):
            pass
    assert len(calls) == 2
    assert len(fake_executor.instances) == 2
    _assert_shutdown(fake_executor.instances[1])
    fake_executor.raise_on_shutdown = None


def test_entry_failure_propagates_without_retry(monkeypatch, fake_executor):
    calls, _ = _patch_sensors(monkeypatch, [SAMPLE1, SAMPLE2])
    fake_executor.raise_on_init = OSError("entry boom")
    with pytest.raises(OSError, match="entry boom"):
        with open_guarded_pair_pool(**_args()):
            pass
    assert len(calls) == 2
    assert len(fake_executor.instances) == 1
    assert fake_executor.instances[0].shutdown_calls == []


# ---------------------------------------------------------------------------
# Rework-1 (r16): honor both ceilings and one common checkpoint clock
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drop_kind", ["live", "commit"])
@pytest.mark.parametrize("slots,expected", [
    (10, 8), (9, 8), (8, 8), (7, 7),
])
def test_rollback_first_then_second_drop_honors_both_ceilings(
    monkeypatch, fake_executor, drop_kind, slots, expected,
):
    state = epoch_pool.RampState(
        workers=10, baseline_rate=50.0, locked=False,
    )
    drop = RESERVE + slots * STEP + 5
    overrides = {"live": drop} if drop_kind == "live" else {"commit": drop}
    sample2 = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        **overrides,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, sample2])
    args = _args(state=state, rates=(50.0, 50.0))
    with open_guarded_pair_pool(**args) as opened:
        assert opened is not None
        pool, decision = opened
        # First decision rolls back 10 -> 8 and locks; the second drop may
        # never overturn that with 9.
        assert decision.state.workers == expected
        assert decision.state.locked is True
        assert decision.state.workers <= 8
        assert pool._admission == decision
        assert pool._workers == expected
        assert fake_executor.instances[-1].max_workers == expected
    _assert_shutdown(fake_executor.instances[-1])
    # No replay / second executor on the same call.
    assert len(fake_executor.instances) == 1


def test_cold_start_retains_true_ceiling_when_final_is_lower(
    monkeypatch, fake_executor,
):
    live9 = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        live=RESERVE + 9 * STEP + 5,
    )
    _patch_sensors(monkeypatch, [SAMPLE1, live9])
    with open_guarded_pair_pool(**_args()) as (pool, decision):
        # No blanket policy cap: cold start keeps the real ceiling 9.
        assert decision.ceiling == 9
        assert decision.state.workers == 8
        assert pool._workers == 8
        assert fake_executor.instances[-1].max_workers == 8


def test_decreasing_clocks_both_after_last_sample_refuse(
    monkeypatch, fake_executor,
):
    _patch_sensors(
        monkeypatch, [SAMPLE1, SAMPLE2],
        clock_values=[2_500_000_000, 2_450_000_000],
    )
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []


def test_sample1_expired_only_at_second_checkpoint_refuses(
    monkeypatch, fake_executor,
):
    _patch_sensors(
        monkeypatch, [SAMPLE1, SAMPLE2],
        clock_values=[2_500_000_000, 3_000_001_000],
    )
    with open_guarded_pair_pool(**_args()) as got:
        assert got is None
    assert fake_executor.instances == []


def test_final_checkpoint_exact_freshness_boundary_allowed(
    monkeypatch, fake_executor,
):
    calls, clock_calls = _patch_sensors(
        monkeypatch, [SAMPLE1, SAMPLE2],
        clock_values=[2_500_000_000, 3_000_000_000],
    )
    with open_guarded_pair_pool(**_args()) as opened:
        assert opened is not None
        pool, decision = opened
        assert decision.state.workers == 8
        assert pool._workers == 8
        assert fake_executor.instances[-1].max_workers == 8
    # ONE common timestamp per checkpoint: initial + pre-entry only.
    assert len(clock_calls) == 2
    assert len(calls) == 2
