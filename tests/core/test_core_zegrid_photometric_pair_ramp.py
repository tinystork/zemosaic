"""ZM-550 PERF-ADAPTIVE-P2 — deterministic cached-pair epoch ramp planner.

Pins resource ceilings + stable-window throughput logic on the published
M16 / NGC / PER memory tuples, refusal rules, commit boundaries, locking,
rollback, invalid inputs and purity. No spawning, no clocks, no I/O.
"""

from __future__ import annotations

import math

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

M16_MEM = dict(
    max_bbox_px=2279632, frame_count=632, parent_bytes=959426075,
    ram_budget_bytes=19289040076, live_available_bytes=22493474816,
)
PER_MEM = dict(
    max_bbox_px=8914455, frame_count=527, parent_bytes=1847085347,
    ram_budget_bytes=20050277990, live_available_bytes=17508143104,
)

M16_EST = estimate_cached_pair_memory(**M16_MEM)
PER_EST = estimate_cached_pair_memory(**PER_MEM)
M16_STEP = M16_EST.step_bytes
PER_STEP = PER_EST.step_bytes


def _m16_ctx(**overrides):
    ctx = dict(
        memory_inputs=dict(M16_MEM),
        cpu_limit=14,
        user_limit=14,
        policy_limit=14,
        remaining_pairs=100_000,
        legacy_workers=14,
        legacy_ram_only=False,
        parent_daemon=False,
        qualified=True,
        drained=True,
        commit_available_bytes=RESERVE + 20 * M16_STEP,
        pressure=False,
        rates=(),
    )
    ctx.update(overrides)
    return ctx


def _per_ctx(**overrides):
    ctx = dict(
        memory_inputs=dict(PER_MEM),
        cpu_limit=16,
        user_limit=16,
        policy_limit=16,
        remaining_pairs=100_000,
        legacy_workers=7,
        legacy_ram_only=True,
        parent_daemon=False,
        qualified=True,
        drained=True,
        commit_available_bytes=RESERVE + 15 * PER_STEP,
        pressure=False,
        rates=(),
    )
    ctx.update(overrides)
    return ctx


# ---------------------------------------------------------------------------
# Reference memory tuples and expected ceilings
# ---------------------------------------------------------------------------

def test_reference_memory_tuples():
    assert M16_EST.step_bytes == 853805112
    assert (M16_EST.plan_slots, M16_EST.live_slots) == (21, 26)
    assert PER_EST.step_bytes == 1599976243
    assert (PER_EST.plan_slots, PER_EST.live_slots) == (11, 10)


# ---------------------------------------------------------------------------
# Cold start and ramp on M16: 8 -> 10 -> 12 -> 14
# ---------------------------------------------------------------------------

def test_m16_cold_start_and_ramp_to_ceiling():
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx())
    assert dec.reason == "cold_start"
    assert dec.ceiling == 14
    assert dec.plan_slots == 21
    assert dec.live_slots == 26
    assert dec.state == RampState(workers=8, baseline_rate=None, locked=False)

    dec = plan_pair_epoch(state=dec.state, **_m16_ctx(rates=(100.0, 100.0)))
    assert dec.reason == "trial_grow"
    assert (dec.state.workers, dec.state.baseline_rate) == (10, 100.0)
    assert dec.state.locked is False

    dec = plan_pair_epoch(state=dec.state, **_m16_ctx(rates=(110.0, 110.0)))
    assert dec.reason == "trial_grow"
    assert (dec.state.workers, dec.state.baseline_rate) == (12, 110.0)

    dec = plan_pair_epoch(state=dec.state, **_m16_ctx(rates=(121.0, 121.0)))
    assert dec.reason == "trial_grow"
    assert (dec.state.workers, dec.state.baseline_rate) == (14, 121.0)

    # At the hard ceiling: successful stage cannot raise by a full 2.
    dec = plan_pair_epoch(state=dec.state, **_m16_ctx(rates=(133.1, 133.1)))
    assert dec.reason == "hold_no_room"
    assert dec.state == RampState(workers=14, baseline_rate=None, locked=False)


# ---------------------------------------------------------------------------
# PER: legacy RAM 7 ignored, 8 -> 10 max, never 12
# ---------------------------------------------------------------------------

def test_per_ramp_ignores_legacy_ram_only_and_stops_at_10():
    dec = plan_pair_epoch(state=RampState(), **_per_ctx())
    assert dec.reason == "cold_start"
    assert dec.ceiling == 10  # plan 11 / live 10, not legacy 7
    assert dec.state.workers == 8

    dec = plan_pair_epoch(state=dec.state, **_per_ctx(rates=(50.0, 50.0)))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.state.baseline_rate == 50.0

    dec = plan_pair_epoch(state=dec.state, **_per_ctx(rates=(60.0, 60.0)))
    assert dec.reason == "hold_no_room"
    assert dec.state == RampState(workers=10, baseline_rate=None, locked=False)


def test_per_ambiguous_legacy_cap_below_8_is_honoured():
    ctx = _per_ctx(legacy_ram_only=False, legacy_workers=7)
    dec = plan_pair_epoch(state=RampState(), **ctx)
    assert dec.reason == "cold_start"
    assert dec.ceiling == 7
    assert dec.state.workers == 7

    dec = plan_pair_epoch(state=dec.state, **{**ctx, "rates": (60.0, 60.0)})
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 7  # never above legacy 7


def test_explicit_user_limit_is_a_hard_cap():
    ctx = _per_ctx(user_limit=4)
    dec = plan_pair_epoch(state=RampState(), **ctx)
    assert dec.ceiling == 4
    assert dec.state.workers == 4
    dec = plan_pair_epoch(state=dec.state, **{**ctx, "rates": (60.0, 60.0)})
    assert dec.state.workers == 4


# ---------------------------------------------------------------------------
# Refusals: zero limits, daemon, no cache, pressure, work, legacy, slots
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field,reason", [
    ("cpu_limit", "cpu_limit_zero"),
    ("user_limit", "user_limit_zero"),
    ("policy_limit", "policy_limit_zero"),
])
def test_zero_hard_limits_refuse(field, reason):
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(**{field: 0}))
    assert dec.reason == reason
    assert dec.state == RampState()

    dec = plan_pair_epoch(
        state=RampState(workers=8, baseline_rate=None, locked=True),
        **_m16_ctx(**{field: 0}),
    )
    assert dec.reason == reason
    assert dec.state == RampState()


def test_daemon_parent_refuses():
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(parent_daemon=True))
    assert dec.reason == "daemon_parent"
    assert dec.state == RampState()


def test_unqualified_no_cache_refuses():
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(qualified=False))
    assert dec.reason == "not_qualified"
    assert dec.state == RampState()
    # Even an active state must stop when the snapshot is stale/unqualified.
    dec = plan_pair_epoch(
        state=RampState(workers=8, baseline_rate=100.0, locked=False),
        **_m16_ctx(qualified=False),
    )
    assert dec.reason == "not_qualified"
    assert dec.state == RampState()


def test_not_drained_still_resident_pool_refuses():
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(drained=False))
    assert dec.reason == "not_drained"
    dec = plan_pair_epoch(
        state=RampState(workers=8, baseline_rate=100.0, locked=False),
        **_m16_ctx(drained=False, rates=(100.0, 100.0)),
    )
    assert dec.reason == "not_drained"
    assert dec.state == RampState()


def test_pressure_true_and_unknown_refuse():
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(pressure=True))
    assert dec.reason == "pressure"
    assert dec.state == RampState()

    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(pressure=None))
    assert dec.reason == "pressure_unknown"
    assert dec.state == RampState()

    # Pressure is never skipped for an active or locked state.
    active = RampState(workers=8, baseline_rate=100.0, locked=True)
    dec = plan_pair_epoch(state=active, **_m16_ctx(pressure=True))
    assert dec.reason == "pressure"
    assert dec.state == RampState()


def test_fewer_than_two_remaining_refuses():
    for remaining in (0, 1):
        dec = plan_pair_epoch(state=RampState(), **_m16_ctx(remaining_pairs=remaining))
        assert dec.reason == "insufficient_work"
        assert dec.state == RampState()
    dec = plan_pair_epoch(
        state=RampState(workers=8, baseline_rate=100.0, locked=False),
        **_m16_ctx(remaining_pairs=1),
    )
    assert dec.reason == "insufficient_work"
    assert dec.state == RampState()


def test_legacy_workers_le_one_refuses_never_resurrects():
    for legacy in (0, 1):
        for ram_only in (False, True):
            dec = plan_pair_epoch(
                state=RampState(),
                **_m16_ctx(legacy_workers=legacy, legacy_ram_only=ram_only),
            )
            assert dec.reason == "legacy_disabled"
            assert dec.state == RampState()


def test_ceiling_below_two_refuses():
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(cpu_limit=1))
    assert dec.reason == "ceiling_below_two"
    assert dec.state == RampState()
    # commit slots below 2 also refuse without launching one worker.
    dec = plan_pair_epoch(
        state=RampState(),
        **_m16_ctx(commit_available_bytes=RESERVE + M16_STEP - 1),
    )
    assert dec.commit_slots == 0
    assert dec.reason == "ceiling_below_two"
    assert dec.state == RampState()


# ---------------------------------------------------------------------------
# Commit boundary, ceilings while locked/active
# ---------------------------------------------------------------------------

def test_commit_one_byte_boundary():
    exact = RESERVE + 14 * M16_STEP
    dec = plan_pair_epoch(state=RampState(), **_m16_ctx(commit_available_bytes=exact))
    assert dec.commit_slots == 14
    assert dec.ceiling == 14

    dec = plan_pair_epoch(
        state=RampState(), **_m16_ctx(commit_available_bytes=exact - 1),
    )
    assert dec.commit_slots == 13
    assert dec.ceiling == 13

    dec = plan_pair_epoch(
        state=RampState(), **_m16_ctx(commit_available_bytes=exact + 1),
    )
    assert dec.commit_slots == 14
    assert dec.ceiling == 14

    # Below the reserve the slot count floors at zero, never negative.
    dec = plan_pair_epoch(
        state=RampState(), **_m16_ctx(commit_available_bytes=1),
    )
    assert dec.commit_slots == 0
    assert dec.reason == "ceiling_below_two"


def test_locked_state_shrinks_to_lower_live_or_plan_ceiling():
    locked = RampState(workers=10, baseline_rate=100.0, locked=True)
    # live_slots forced to exactly 8 surviving slots.
    live = RESERVE + 8 * PER_STEP + 5
    dec = plan_pair_epoch(
        state=locked,
        **_per_ctx(memory_inputs={**PER_MEM, "live_available_bytes": live}),
    )
    assert dec.live_slots == 8
    assert dec.reason == "shrink_locked"
    assert dec.state.workers == 8
    assert dec.state.locked is True

    # plan_slots forced to exactly 6 surviving slots.
    budget = PER_MEM["parent_bytes"] + RESERVE + 6 * PER_STEP + 5
    dec = plan_pair_epoch(
        state=locked,
        **_per_ctx(memory_inputs={**PER_MEM, "ram_budget_bytes": budget}),
    )
    assert dec.plan_slots == 6
    assert dec.reason == "shrink_locked"
    assert dec.state.workers == 6
    assert dec.state.locked is True

    # Dropping below two slots removes the adaptive pool entirely.
    live_one = RESERVE + PER_STEP
    dec = plan_pair_epoch(
        state=locked,
        **_per_ctx(memory_inputs={**PER_MEM, "live_available_bytes": live_one}),
    )
    assert dec.reason == "ceiling_below_two"
    assert dec.state == RampState()


def test_locked_state_never_regrows():
    locked = RampState(workers=8, baseline_rate=100.0, locked=True)
    dec = plan_pair_epoch(
        state=locked, **_m16_ctx(rates=(1000.0, 1000.0)),
    )
    assert dec.reason == "locked_hold"
    assert dec.state == locked


# ---------------------------------------------------------------------------
# Throughput logic: rates, jitter, work threshold, rollback, odd ceiling
# ---------------------------------------------------------------------------

def test_bad_rates_hold_without_growth():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    bad_cases = [
        (),
        (1.0,),
        (1.0, 2.0, 3.0),
        None,
        "12",
        (float("nan"), 1.0),
        (1.0, float("inf")),
        (float("-inf"), 2.0),
        (True, 2.0),
        (2.0, True),
        ("a", "b"),
        (0.0, 2.0),
        (-1.0, 2.0),
    ]
    for rates in bad_cases:
        dec = plan_pair_epoch(state=state, **_m16_ctx(rates=rates))
        assert dec.reason == "hold_invalid_rates", rates
        assert dec.state == state


def test_jitter_threshold_and_baseline_retention():
    state = RampState(workers=8, baseline_rate=90.0, locked=False)
    # Exactly 10% spread relative to the lower value is still stable.
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(100.0, 110.0)))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.state.baseline_rate == 100.0

    # More than 10% is unstable: one bounded retry keeps the pending baseline.
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(100.0, 110.5)))
    assert dec.reason == "retry_unstable"
    assert dec.state == RampState(
        workers=8, baseline_rate=90.0, locked=False, unstable_retries=1,
    )
    assert dec.state.baseline_rate == 90.0


def test_insufficient_remaining_work_hold():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    dec = plan_pair_epoch(
        state=state, **_m16_ctx(remaining_pairs=32 * 8 - 1, rates=(100.0, 100.0)),
    )
    assert dec.reason == "hold_insufficient_work"
    assert dec.state == state

    dec = plan_pair_epoch(
        state=state, **_m16_ctx(remaining_pairs=32 * 8, rates=(100.0, 100.0)),
    )
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10


def test_plateau_rollback_and_lock():
    state = RampState(workers=10, baseline_rate=100.0, locked=False)
    # 4% improvement < 5%: rollback two and lock.
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(104.0, 104.0)))
    assert dec.reason == "rollback_locked"
    assert dec.state == RampState(workers=8, baseline_rate=100.0, locked=True)

    # Locked rollback never regrows even with excellent rates.
    dec = plan_pair_epoch(state=dec.state, **_m16_ctx(rates=(500.0, 500.0)))
    assert dec.reason == "locked_hold"
    assert dec.state.workers == 8
    assert dec.state.locked is True

    # Rollback never goes below two workers.
    low = RampState(workers=2, baseline_rate=100.0, locked=False)
    dec = plan_pair_epoch(state=low, **_m16_ctx(rates=(100.0, 100.0)))
    assert dec.reason == "rollback_locked"
    assert dec.state.workers == 2
    assert dec.state.locked is True


def test_odd_ceiling_holds_and_clears_baseline():
    state = RampState(workers=12, baseline_rate=100.0, locked=False)
    ctx = _m16_ctx(user_limit=13, rates=(133.1, 133.1))
    dec = plan_pair_epoch(state=state, **ctx)
    assert dec.ceiling == 13
    assert dec.reason == "hold_no_room"
    assert dec.state == RampState(workers=12, baseline_rate=None, locked=False)

    # Still no room: hold, baseline stays cleared.
    dec = plan_pair_epoch(state=dec.state, **{**ctx, "rates": (133.1, 133.1)})
    assert dec.reason == "hold_no_room"
    assert dec.state.baseline_rate is None

    # With room again (ceiling 14) the next trial starts from the new rate.
    dec = plan_pair_epoch(
        state=dec.state, **_m16_ctx(rates=(133.1, 133.1)),
    )
    assert dec.reason == "trial_grow"
    assert dec.state == RampState(workers=14, baseline_rate=133.1, locked=False)


# ---------------------------------------------------------------------------
# Input validation and fail-closed memory propagation
# ---------------------------------------------------------------------------

def test_negative_and_invalid_hard_inputs_reject_value_error():
    base = _m16_ctx()
    for name in ("cpu_limit", "user_limit", "policy_limit", "remaining_pairs",
                 "legacy_workers"):
        for bad in (-1, True, False, 1.5, "8", np.bool_(True)):
            with pytest.raises(ValueError):
                plan_pair_epoch(state=RampState(), **{**base, name: bad})


def test_numpy_integer_limits_accepted():
    dec = plan_pair_epoch(
        state=RampState(),
        **_m16_ctx(cpu_limit=np.int64(14), user_limit=np.uint32(14),
                   remaining_pairs=np.int64(100_000)),
    )
    assert dec.ceiling == 14
    assert dec.state.workers == 8


def test_malformed_state_and_flags_reject():
    base = _m16_ctx()
    with pytest.raises(ValueError):
        plan_pair_epoch(state=dict(workers=0), **base)
    with pytest.raises(ValueError):
        plan_pair_epoch(
            state=RampState(workers=1), **base,
        )
    with pytest.raises(ValueError):
        plan_pair_epoch(state=RampState(workers=-2), **base)
    with pytest.raises(ValueError):
        plan_pair_epoch(state=RampState(workers=True), **base)
    with pytest.raises(ValueError):
        plan_pair_epoch(state=RampState(workers=8, locked=1), **base)
    with pytest.raises(ValueError):
        plan_pair_epoch(
            state=RampState(workers=8, baseline_rate=float("nan")), **base,
        )
    with pytest.raises(ValueError):
        plan_pair_epoch(
            state=RampState(workers=8, baseline_rate=True), **base,
        )
    with pytest.raises(ValueError):
        plan_pair_epoch(
            state=RampState(workers=0, baseline_rate=10.0), **base,
        )
    with pytest.raises(ValueError):
        plan_pair_epoch(state=RampState(workers=0, locked=True), **base)
    for flag in ("qualified", "drained", "legacy_ram_only", "parent_daemon"):
        for bad in (0, 1, "true", None):
            with pytest.raises(ValueError):
                plan_pair_epoch(state=RampState(), **{**base, flag: bad})
    for bad in (0, 1, "false", 1.0):
        with pytest.raises(ValueError):
            plan_pair_epoch(state=RampState(), **{**base, "pressure": bad})


def test_memory_fail_closed_propagation():
    base = _m16_ctx()
    # Geometry error propagates as ValueError.
    with pytest.raises(ValueError):
        plan_pair_epoch(
            state=RampState(),
            **{**base, "memory_inputs": {**M16_MEM, "max_bbox_px": 0}},
        )
    # Missing required measurements fail closed with MemoryError.
    for missing in ("max_bbox_px", "frame_count", "parent_bytes",
                    "ram_budget_bytes", "live_available_bytes"):
        mem = {k: v for k, v in M16_MEM.items() if k != missing}
        with pytest.raises(MemoryError):
            plan_pair_epoch(state=RampState(), **{**base, "memory_inputs": mem})
    # Invalid budgets fail closed with MemoryError.
    for field in ("ram_budget_bytes", "live_available_bytes"):
        with pytest.raises(MemoryError):
            plan_pair_epoch(
                state=RampState(),
                **{**base, "memory_inputs": {**M16_MEM, field: 0}},
            )
    # parent > budget fails closed.
    with pytest.raises(MemoryError):
        plan_pair_epoch(
            state=RampState(),
            **{
                **base,
                "memory_inputs": {
                    **M16_MEM,
                    "parent_bytes": 19289040076 + 1,
                    "ram_budget_bytes": 19289040076,
                },
            },
        )
    # memory_inputs must be a mapping.
    with pytest.raises(ValueError):
        plan_pair_epoch(state=RampState(), **{**base, "memory_inputs": None})


@pytest.mark.parametrize("bad_commit", [0, -1, 1.5, True, False, "x", None])
def test_invalid_commit_fails_closed(bad_commit):
    with pytest.raises(MemoryError):
        plan_pair_epoch(
            state=RampState(), **_m16_ctx(commit_available_bytes=bad_commit),
        )


# ---------------------------------------------------------------------------
# Purity
# ---------------------------------------------------------------------------

def test_pure_no_state_mutation_or_side_effects():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    ctx = _m16_ctx(rates=(100.0, 100.0))
    snapshot = dict(ctx["memory_inputs"])
    first = plan_pair_epoch(state=state, **ctx)
    second = plan_pair_epoch(state=state, **ctx)
    assert first == second
    assert state == RampState(workers=8, baseline_rate=None, locked=False)
    assert ctx["memory_inputs"] == snapshot
    assert isinstance(first, PairRampDecision)
    with pytest.raises(Exception):
        first.reason = "x"  # frozen


# ---------------------------------------------------------------------------
# Rework-1 (r8): exact decimal rate boundaries and NumPy temporal scalars
# ---------------------------------------------------------------------------

def test_exact_ten_percent_spread_is_stable():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(1.0, 1.1)))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.state.baseline_rate == 1.0


def test_spread_just_above_ten_percent_is_unstable():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    high = math.nextafter(1.1, math.inf)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(1.0, high)))
    assert dec.reason == "retry_unstable"
    assert dec.state.workers == 8
    assert dec.state.unstable_retries == 1

    # Same just-above boundary preserving a pending baseline.
    pending = RampState(workers=8, baseline_rate=0.9, locked=False)
    dec = plan_pair_epoch(state=pending, **_m16_ctx(rates=(1.0, high)))
    assert dec.reason == "retry_unstable"
    assert dec.state.workers == 8
    assert dec.state.baseline_rate == 0.9
    assert dec.state.unstable_retries == 1


def test_exact_five_percent_gain_is_not_rolled_back():
    state = RampState(workers=10, baseline_rate=0.8, locked=False)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(0.84, 0.84)))
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 12
    assert dec.state.baseline_rate == 0.84

    state = RampState(workers=10, baseline_rate=0.9, locked=False)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(0.945, 0.945)))
    assert dec.reason == "trial_grow"
    dec = plan_pair_epoch(state=dec.state, **_m16_ctx(rates=(0.945, 0.945)))
    # Second identical stage: 0.945 vs 0.945 is 0% gain -> rollback.
    assert dec.reason == "rollback_locked"
    assert dec.state.workers == 10


def test_gain_just_below_five_percent_rolls_back():
    state = RampState(workers=10, baseline_rate=0.8, locked=False)
    low = math.nextafter(0.84, 0.0)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(low, low)))
    assert dec.reason == "rollback_locked"
    assert dec.state.workers == 8
    assert dec.state.locked is True


def test_numpy_temporal_scalars_rejected_in_rates():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    cases = [
        (np.timedelta64(4, "ns"), np.timedelta64(4, "ns")),
        (np.timedelta64(4, "s"), np.float64(4.0)),
        (np.datetime64("2027-01-01"), np.datetime64("2027-01-01")),
        (np.float64(100.0), np.timedelta64(100, "ns")),
    ]
    for rates in cases:
        dec = plan_pair_epoch(state=state, **_m16_ctx(rates=rates))
        assert dec.reason == "hold_invalid_rates", rates
        assert dec.state == state

    pending = RampState(workers=8, baseline_rate=90.0, locked=False)
    dec = plan_pair_epoch(
        state=pending,
        **_m16_ctx(rates=(np.timedelta64(90, "ns"), np.timedelta64(90, "ns"))),
    )
    assert dec.reason == "hold_invalid_rates"
    assert dec.state == pending
    assert dec.state.baseline_rate == 90.0


def test_numpy_temporal_scalars_rejected_in_state_baseline():
    for bad in (np.timedelta64(4, "ns"), np.timedelta64(4, "s"),
                np.datetime64("2027-01-01")):
        with pytest.raises(ValueError):
            plan_pair_epoch(
                state=RampState(workers=8, baseline_rate=bad, locked=False),
                **_m16_ctx(rates=(100.0, 100.0)),
            )


def test_genuine_numpy_numbers_still_accepted_as_rates():
    state = RampState(workers=8, baseline_rate=np.float64(90.0), locked=False)
    dec = plan_pair_epoch(
        state=state,
        **_m16_ctx(rates=(np.float64(100.0), np.int64(100))),
    )
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.state.baseline_rate == 100.0


def test_unordered_and_bytes_like_rate_containers_rejected():
    state = RampState(workers=8, baseline_rate=90.0, locked=False)
    bad_containers = [
        {100.0: 1, 100.0 + 1: 2},
        {100.0, 101.0},
        frozenset({100.0}),
        b"12",
        bytearray(b"12"),
        memoryview(b"12"),
        iter([100.0, 100.0]),
        [100.0],
        [100.0, 100.0, 100.0],
    ]
    # The iterator case is ordered and exactly two values, so accept it.
    for rates in bad_containers:
        dec = plan_pair_epoch(state=state, **_m16_ctx(rates=rates))
        if rates is bad_containers[6]:
            assert dec.reason == "trial_grow"
        else:
            assert dec.reason == "hold_invalid_rates", rates
            assert dec.state == state


def test_long_iterable_is_bounded_and_rejected():
    consumed = {"n": 0}

    class _Endless:
        def __iter__(self):
            while True:
                consumed["n"] += 1
                yield 100.0

    state = RampState(workers=8, baseline_rate=90.0, locked=False)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=_Endless()))
    assert dec.reason == "hold_invalid_rates"
    assert dec.state == state
    assert consumed["n"] <= 3


# ---------------------------------------------------------------------------
# P12 window-rate diagnostics exposed on PairRampDecision (no logic change)
# ---------------------------------------------------------------------------

def test_decision_exposes_rate_window_diagnostics():
    state = RampState(workers=8, baseline_rate=None, locked=False)

    dec = plan_pair_epoch(
        state=state, **_m16_ctx(rates=(100.0, 160.0), width=120,
                               timestamps=(10, 20, 30)),
    )
    # 1.60 spread is > 1.10: the unchanged threshold retries once first.
    assert dec.reason == "retry_unstable"
    assert dec.rates == (100.0, 160.0)
    assert dec.rate_ratio == 1.6
    assert dec.rate_delta_pct == 60.0
    assert dec.width == 120
    assert dec.timestamps == (10, 20, 30)

    grow = plan_pair_epoch(
        state=state, **_m16_ctx(rates=(100.0, 105.0)),
    )
    assert grow.reason == "trial_grow"
    assert grow.rates == (100.0, 105.0)
    assert grow.rate_ratio == 1.05
    assert grow.rate_delta_pct == pytest.approx(5.0)

    unstable = plan_pair_epoch(
        state=state, **_m16_ctx(rates=(100.0, 111.0)),
    )
    assert unstable.reason == "retry_unstable"
    assert unstable.rates == (100.0, 111.0)
    assert unstable.rate_ratio == 1.11

    empty = plan_pair_epoch(state=state, **_m16_ctx(rates=()))
    assert empty.rates == ()
    assert empty.rate_ratio is None
    assert empty.rate_delta_pct is None
    assert empty.width == 0
    assert empty.timestamps == ()


def test_rate_window_validation_rejects_bad_width_and_timestamps():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    for bad_width in (-1, True, "120", 1.5):
        with pytest.raises(ValueError):
            plan_pair_epoch(
                state=state, **_m16_ctx(rates=(100.0, 100.0),
                                        width=bad_width),
            )
    for bad_ts in ((1, 2), (3, 2, 1), [1, 2, 3], (1, True, 3),
                   (1, 2, 2), (1, 2, 3, 4)):
        with pytest.raises(ValueError):
            plan_pair_epoch(
                state=state, **_m16_ctx(rates=(100.0, 100.0),
                                        timestamps=bad_ts),
            )


def test_unstable_retry_once_then_grow():
    state = RampState(workers=8, baseline_rate=None, locked=False)
    dec = plan_pair_epoch(state=state, **_m16_ctx(rates=(100.0, 160.0)))
    assert dec.reason == "retry_unstable"
    assert dec.state == RampState(
        workers=8, baseline_rate=None, locked=False, unstable_retries=1,
    )

    retry = RampState(workers=8, baseline_rate=None, locked=False,
                      unstable_retries=1)
    dec = plan_pair_epoch(state=retry, **_m16_ctx(rates=(100.0, 105.0)))
    assert dec.reason == "trial_grow"
    assert dec.state == RampState(
        workers=10, baseline_rate=100.0, locked=False, unstable_retries=0,
    )


def test_unstable_retry_then_freeze():
    retry = RampState(workers=8, baseline_rate=None, locked=False,
                      unstable_retries=1)
    dec = plan_pair_epoch(state=retry, **_m16_ctx(rates=(100.0, 160.0)))
    assert dec.reason == "hold_unstable_rates"
    assert dec.state.locked is True
    assert dec.state.unstable_retries == 1
    assert dec.state.workers == 8


def test_invalid_rates_never_retry():
    for retries in (0, 1):
        state = RampState(
            workers=8, baseline_rate=None, locked=False,
            unstable_retries=retries,
        )
        dec = plan_pair_epoch(state=state, **_m16_ctx(rates=()))
        assert dec.reason == "hold_invalid_rates"
        assert dec.state == state
        assert dec.state.unstable_retries == retries
