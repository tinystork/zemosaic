"""ZM-550 PERF-ADAPTIVE-P15a — final +1 single-worker trial when one slot remains.

Pins the P15a opt-in ``allow_single_step`` behaviour on the published V2
synthetic replay tuple (PER geometry) plus the default (+2 only) behaviour.
No spawning, no clocks, no I/O.
"""

from __future__ import annotations

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_pair_memory import (
    estimate_cached_pair_memory,
)
from zemosaic.core.zegrid.photometric_pair_ramp import (
    PairRampDecision,
    RampState,
    plan_pair_epoch,
)

MiB = 2 ** 20
RESERVE = 256 * MiB

# P15a V2 synthetic replay tuple (PER geometry, different budget/live bytes).
P15A_MEM = dict(
    max_bbox_px=8914455,
    frame_count=527,
    parent_bytes=1847085347,
    ram_budget_bytes=17669943705,
    live_available_bytes=18593636352,
)
P15A_EST = estimate_cached_pair_memory(**P15A_MEM)
P15A_STEP = P15A_EST.step_bytes


def _p15a_ctx(**overrides):
    ctx = dict(
        memory_inputs=dict(P15A_MEM),
        cpu_limit=14,
        user_limit=14,
        policy_limit=14,
        remaining_pairs=5215,
        legacy_workers=6,
        legacy_ram_only=True,
        parent_daemon=False,
        qualified=True,
        drained=True,
        commit_available_bytes=48 * MiB * 1024,  # 48 GiB
        pressure=False,
        rates=(),
    )
    ctx.update(overrides)
    return ctx


# ---------------------------------------------------------------------------
# Reference memory tuple and ceiling for the P15a V2 tuple
# ---------------------------------------------------------------------------

def test_p15a_reference_memory_and_ceiling():
    assert P15A_EST.step_bytes == 1599976243
    assert (P15A_EST.plan_slots, P15A_EST.live_slots) == (9, 11)
    dec = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    assert dec.ceiling == 9
    assert dec.plan_slots == 9
    assert dec.live_slots == 11
    assert dec.commit_slots == 32


# ---------------------------------------------------------------------------
# Cold start: 8, ceiling 9
# ---------------------------------------------------------------------------

def test_p15a_cold_start_ceiling_9():
    dec = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    assert dec.reason == "cold_start"
    assert dec.ceiling == 9
    assert dec.state == RampState(workers=8, baseline_rate=None, locked=False,
                                  trial_step=2)


# ---------------------------------------------------------------------------
# Single-step opt-in: room == 1 grows by exactly +1 (trial_step=1)
# ---------------------------------------------------------------------------

def test_p15a_single_step_trial_then_rollback_to_8():
    cold = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    assert cold.reason == "cold_start"
    assert cold.state.workers == 8

    # Room is 9 - 8 = 1: single-step opt-in grows by exactly one.
    dec = plan_pair_epoch(state=cold.state, **_p15a_ctx(
        rates=(1.1, 1.1), allow_single_step=True,
    ))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 9
    assert dec.state.baseline_rate == 1.1
    assert dec.state.trial_step == 1
    assert dec.state.locked is False

    # Insufficient gain (4% < 5%): rollback subtracts the actual trial step
    # (9 - 1 = 8), not a fixed two (which would wrongly give 7).
    dec = plan_pair_epoch(state=dec.state, **_p15a_ctx(
        rates=(1.04, 1.04),
    ))
    assert dec.reason == "rollback_locked"
    assert dec.state.workers == 8
    assert dec.state.baseline_rate == 1.1
    assert dec.state.locked is True
    assert dec.state.trial_step == 2  # reset on resolution


def test_p15a_single_step_grow_by_two_when_room_allows():
    # Even with the opt-in, a full two-worker room grows by +2 (trial_step=2).
    high_mem = {
        **P15A_MEM,
        "ram_budget_bytes": 26_115_164_448,  # plan_slots = 15
        "live_available_bytes": 26_115_164_448,  # live_slots = 16
    }
    ctx = _p15a_ctx(
        memory_inputs=high_mem,
        user_limit=14,
        policy_limit=14,
        cpu_limit=14,
        legacy_workers=14,
        legacy_ram_only=False,
        remaining_pairs=100_000,
        commit_available_bytes=RESERVE + 20 * P15A_STEP,
    )
    cold = plan_pair_epoch(state=RampState(), **ctx)
    assert cold.reason == "cold_start"
    assert cold.state.workers == 8
    dec = plan_pair_epoch(state=cold.state, **{**ctx, "rates": (100.0, 100.0),
                                              "allow_single_step": True})
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.state.trial_step == 2


# ---------------------------------------------------------------------------
# Default (flag off): no single-step, hold_no_room when room == 1
# ---------------------------------------------------------------------------

def test_p15a_default_no_single_step_holds():
    cold = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    assert cold.state.workers == 8
    dec = plan_pair_epoch(state=cold.state, **_p15a_ctx(
        rates=(1.1, 1.1),
    ))
    # Room == 1 but flag off: no single-step trial, hold and clear baseline.
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 8
    assert dec.state.baseline_rate is None
    assert dec.state.trial_step == 2


# ---------------------------------------------------------------------------
# Sufficient gain at the ceiling: hold 9 (no room to grow)
# ---------------------------------------------------------------------------

def test_p15a_sufficient_gain_holds_at_ceiling():
    cold = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    dec = plan_pair_epoch(state=cold.state, **_p15a_ctx(
        rates=(1.1, 1.1), allow_single_step=True,
    ))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 9
    assert dec.state.baseline_rate == 1.1

    # Sufficient gain (9% > 5%) but no room above the ceiling: hold 9.
    dec = plan_pair_epoch(state=dec.state, **_p15a_ctx(
        rates=(1.2, 1.2),
    ))
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 9
    assert dec.state.baseline_rate is None


# ---------------------------------------------------------------------------
# Unstable retry path preserves trial_step, then freezes
# ---------------------------------------------------------------------------

def test_p15a_unstable_retry_preserves_trial_step_then_freezes():
    cold = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    dec = plan_pair_epoch(state=cold.state, **_p15a_ctx(
        rates=(1.1, 1.1), allow_single_step=True,
    ))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 9
    assert dec.state.trial_step == 1

    # Unstable rates: bounded retry preserves the pending trial step.
    dec = plan_pair_epoch(state=dec.state, **_p15a_ctx(
        rates=(100.0, 160.0),
    ))
    assert dec.reason == "retry_unstable"
    assert dec.state.workers == 9
    assert dec.state.baseline_rate == 1.1
    assert dec.state.unstable_retries == 1
    assert dec.state.trial_step == 1  # preserved across retry

    # Still unstable: freeze, trial_step preserved.
    dec = plan_pair_epoch(state=dec.state, **_p15a_ctx(
        rates=(100.0, 160.0),
    ))
    assert dec.reason == "hold_unstable_rates"
    assert dec.state.workers == 9
    assert dec.state.locked is True
    assert dec.state.unstable_retries == 1
    assert dec.state.trial_step == 1


# ---------------------------------------------------------------------------
# Hard cap, pressure, and refusals unchanged
# ---------------------------------------------------------------------------

def test_p15a_pressure_and_hard_cap_refuse():
    dec = plan_pair_epoch(state=RampState(), **_p15a_ctx(pressure=True))
    assert dec.reason == "pressure"
    assert dec.state == RampState()

    # Hard cap at 4: cold start stops at 4, never grows above.
    dec = plan_pair_epoch(state=RampState(), **_p15a_ctx(user_limit=4))
    assert dec.reason == "cold_start"
    assert dec.state.workers == 4
    dec = plan_pair_epoch(state=dec.state, **{**_p15a_ctx(user_limit=4),
                                              "rates": (100.0, 100.0),
                                              "allow_single_step": True})
    assert dec.state.workers == 4


# ---------------------------------------------------------------------------
# Input validation: trial_step and allow_single_step
# ---------------------------------------------------------------------------

def test_p15a_trial_step_must_be_one_or_two():
    for bad in (0, 3, True, False, 1.5, "2"):
        with pytest.raises(ValueError):
            plan_pair_epoch(
                state=RampState(workers=8, trial_step=bad),
                **_p15a_ctx(rates=(100.0, 100.0)),
            )
    # workers=0 requires the default trial_step=2.
    with pytest.raises(ValueError):
        plan_pair_epoch(
            state=RampState(workers=0, trial_step=1),
            **_p15a_ctx(rates=(100.0, 100.0)),
        )


def test_p15a_allow_single_step_must_be_strict_bool():
    base = _p15a_ctx(rates=(1.1, 1.1))
    for bad in (0, 1, "true", None, 1.0):
        with pytest.raises(ValueError):
            plan_pair_epoch(state=RampState(), **{**base,
                                                   "allow_single_step": bad})


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------

def test_p15a_pure_no_state_mutation():
    state = RampState(workers=8, baseline_rate=None, locked=False,
                      trial_step=2)
    ctx = _p15a_ctx(rates=(1.1, 1.1), allow_single_step=True)
    first = plan_pair_epoch(state=state, **ctx)
    second = plan_pair_epoch(state=state, **ctx)
    assert first == second
    assert state == RampState(workers=8, baseline_rate=None, locked=False,
                              trial_step=2)
    assert isinstance(first, PairRampDecision)
    with pytest.raises(Exception):
        first.reason = "x"  # frozen


# ---------------------------------------------------------------------------
# Float rejection (regression: float trial_step could produce float workers)
# ---------------------------------------------------------------------------

def test_p15a_trial_step_float_rejected():
    state = RampState(workers=8, baseline_rate=None, locked=False,
                      trial_step=1.0)
    with pytest.raises(ValueError):
        plan_pair_epoch(state=state, **_p15a_ctx(rates=(100.0, 100.0)))


def test_p15a_trial_step_non_int_rejected():
    for bad in (True, False, "2", 2.5, np.float64(1)):
        with pytest.raises(ValueError):
            plan_pair_epoch(
                state=RampState(workers=8, trial_step=bad),
                **_p15a_ctx(rates=(100.0, 100.0)),
            )


def test_p15a_allow_single_step_float_rejected():
    base = _p15a_ctx(rates=(1.1, 1.1))
    cold = plan_pair_epoch(state=RampState(), **base)
    for bad in (1.0, 0.5, np.float64(True)):
        with pytest.raises(ValueError):
            plan_pair_epoch(state=cold.state, **{**base,
                                                 "allow_single_step": bad})


# ---------------------------------------------------------------------------
# Unstable retry then stable insufficient gain -> roll back exactly one
# ---------------------------------------------------------------------------

def test_p15a_unstable_retry_then_insufficient_gain_rolls_back_one():
    cold = plan_pair_epoch(state=RampState(), **_p15a_ctx())
    assert cold.state.workers == 8

    # Room is 9 - 8 = 1: single-step opt-in grows by exactly one.
    dec = plan_pair_epoch(state=cold.state, **_p15a_ctx(
        rates=(1.1, 1.1), allow_single_step=True,
    ))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 9
    assert dec.state.trial_step == 1
    assert dec.state.locked is False

    # Unstable rates: bounded retry preserves trial_step=1.
    dec = plan_pair_epoch(state=dec.state, **_p15a_ctx(
        rates=(100.0, 160.0),
    ))
    assert dec.reason == "retry_unstable"
    assert dec.state.workers == 9
    assert dec.state.trial_step == 1
    assert dec.state.unstable_retries == 1

    # Stable but insufficient gain: rollback subtracts the actual step (1) ->
    # 9 - 1 = 8, never 7.
    dec = plan_pair_epoch(state=dec.state, **_p15a_ctx(
        rates=(1.04, 1.04),
    ))
    assert dec.reason == "rollback_locked"
    assert dec.state.workers == 8
    assert dec.state.locked is True
    assert dec.state.trial_step == 2
    assert dec.state.unstable_retries == 0


# ---------------------------------------------------------------------------
# Guarded pool integration: ceiling 9, room == 1, opt-in True -> 9 workers
# ---------------------------------------------------------------------------

def test_p15a_guarded_pool_single_step_opt_in_trials_nine(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as epoch_pool
    import zemosaic.core.zegrid.photometric_pair_pool as pair_pool

    from tests.core.test_core_zegrid_photometric_pair_epoch_pool import (
        FRAME_IDS, BBOXES, CANVAS, REFS, GiB, TOTAL_PHYS, TOTAL_COMMIT,
        MAX_BBOX_PX, FRAME_COUNT, PARENT_BYTES, STEP, RESERVE,
        ANCHOR, SAMPLE1, SAMPLE2, _sample, BASE_LIMIT_INPUTS, BASE_PLAN,
    )

    # ceiling == 9: plan_slots=12 capped by exactly 9 live slots -> room == 1.
    live9 = RESERVE + 9 * STEP + 5
    first9 = _sample(
        start=SAMPLE1.start_monotonic_ns, end=SAMPLE1.end_monotonic_ns,
        live=live9,
    )
    second9 = _sample(
        start=SAMPLE2.start_monotonic_ns, end=SAMPLE2.end_monotonic_ns,
        live=live9,
    )

    class FakeExecutor:
        instances = []

        def __init__(self, max_workers=None, mp_context=None,
                     initializer=None, initargs=None):
            self.max_workers = max_workers
            FakeExecutor.instances.append(self)

        def shutdown(self, wait=None, cancel_futures=None):
            pass

    FakeExecutor.instances = []
    monkeypatch.setattr(pair_pool, "ProcessPoolExecutor", FakeExecutor)

    it = iter([first9, second9])

    def fake_sample(*, live_available_bytes_fn):
        return next(it)

    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", fake_sample)

    clock_values = [2_500_000_000]
    clock_calls = []

    def fake_clock():
        value = clock_values[min(len(clock_calls), len(clock_values) - 1)]
        clock_calls.append(value)
        return value

    monkeypatch.setattr(epoch_pool.time, "monotonic_ns", fake_clock)

    limit_inputs = dict(BASE_LIMIT_INPUTS,
                        gauge_pairs_plan=dict(BASE_PLAN))

    state = epoch_pool.RampState(
        workers=8, baseline_rate=None, locked=False,
    )
    ram_budget9 = PARENT_BYTES + RESERVE + 12 * STEP  # plan_slots == 12

    with epoch_pool.open_guarded_pair_pool(
        frame_ids=FRAME_IDS,
        bboxes=BBOXES,
        canvas=CANVAS,
        refs=REFS,
        parent_bytes=PARENT_BYTES,
        ram_budget_bytes=ram_budget9,
        limit_inputs=limit_inputs,
        state=state,
        remaining_pairs=100_000,
        rates=(50.0, 50.0),
        qualified=True,
        drained=True,
        anchor=ANCHOR,
        live_available_bytes_fn=lambda: live9,
        allow_single_step=True,
    ) as opened:
        assert opened is not None
        pool, decision = opened
        assert decision.ceiling == 9
        assert decision.state.workers == 9
        assert decision.state.trial_step == 1
        assert decision.reason == "trial_grow"
        assert FakeExecutor.instances[-1].max_workers == 9
