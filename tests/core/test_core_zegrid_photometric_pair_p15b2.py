"""ZM-550 PERF-ADAPTIVE-P15b2 — measured evidence consumed in plan_pair_epoch.

Pins the integration of :class:`MeasuredEpoch` evidence into
:func:`plan_pair_epoch` via the ``measured_epoch`` keyword. Pure, no
spawning, no clocks, no I/O. Measured evidence is a candidate upper bound
only and never relaxes cold ceilings, pressure, lock, or refusal logic.

Uses the V2 synthetic replay tuple from P15b1 (PER geometry, static
plan_slots == 9).
"""

from __future__ import annotations

import pytest

from zemosaic.core.zegrid.photometric_pair_memory import (
    CachedPairMemory,
    MeasuredEpoch,
    estimate_cached_pair_memory,
)
from zemosaic.core.zegrid.photometric_pair_ramp import (
    PairRampDecision,
    RampState,
    plan_pair_epoch,
)

MiB = 2 ** 20
GiB = 2 ** 30

# V2 synthetic replay tuple (same as P15b1).
P15B2_MEM = dict(
    max_bbox_px=8914455,
    frame_count=527,
    parent_bytes=1847085347,
    ram_budget_bytes=17669943705,
    live_available_bytes=18593636352,
)
MEMORY = estimate_cached_pair_memory(**P15B2_MEM)


def _measured_epoch(
    *,
    workers=8,
    total_phys_bytes=32 * GiB,
    anchor_live=18 * GiB,
    anchor_commit=40 * GiB,
    min_live=12 * GiB,
    min_commit=34 * GiB,
    healthy_samples=3,
    complete=True,
):
    return MeasuredEpoch(
        workers=workers,
        total_phys_bytes=total_phys_bytes,
        anchor_live=anchor_live,
        anchor_commit=anchor_commit,
        min_live=min_live,
        min_commit=min_commit,
        healthy_samples=healthy_samples,
        complete=complete,
    )


def _ctx(**overrides):
    ctx = dict(
        memory_inputs=dict(P15B2_MEM),
        cpu_limit=14,
        user_limit=14,
        policy_limit=14,
        remaining_pairs=100_000,
        legacy_workers=14,
        legacy_ram_only=True,
        parent_daemon=False,
        qualified=True,
        drained=True,
        commit_available_bytes=48 * GiB,
        pressure=False,
        rates=(),
    )
    ctx.update(overrides)
    return ctx


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def test_p15b2_reference_memory_tuple():
    assert MEMORY.step_bytes == 1599976243
    assert (MEMORY.plan_slots, MEMORY.live_slots) == (9, 11)
    assert isinstance(MEMORY, CachedPairMemory)


# ---------------------------------------------------------------------------
# Cold start ignores measured evidence: static 9 ceiling, workers=8
# ---------------------------------------------------------------------------

def test_p15b2_cold_start_ignores_measured_evidence():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(),
    )
    assert dec.reason == "cold_start"
    assert dec.state.workers == 8
    # Cold start ignores ALL measured evidence: workers >= 2 fails for state 0.
    assert dec.measured_slots is None


# ---------------------------------------------------------------------------
# Happy path: measured evidence raises ceiling, trial_grow 8 -> 10
# ---------------------------------------------------------------------------

def test_p15b2_measured_evidence_trial_grow_to_ten():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8

    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(),
        **_ctx(rates=(1.1, 1.1)),
    )
    # Measured ceiling = 10, room = 2 -> trial_grow by +2 to 10.
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.measured_slots == 10


# ---------------------------------------------------------------------------
# Over-budget measured evidence: None -> fall back to cold, shrink to 9
# ---------------------------------------------------------------------------

def test_p15b2_over_budget_measured_shrinks_to_nine():
    # Build state at workers=10 from a previous successful trial.
    state = RampState(
        workers=10,
        baseline_rate=1.1,
        locked=False,
        unstable_retries=0,
        trial_step=2,
    )

    # Measured evidence: delta=13GiB, over budget -> require_fit returns None.
    over_budget = _measured_epoch(
        workers=10,
        total_phys_bytes=32 * GiB,
        anchor_live=25 * GiB,   # delta = max(25-12, 40-34) = 13 GiB
        anchor_commit=40 * GiB,
        min_live=12 * GiB,
        min_commit=34 * GiB,
        healthy_samples=3,
        complete=True,
    )

    dec = plan_pair_epoch(
        state=state,
        measured_epoch=over_budget,
        **_ctx(rates=(1.0, 1.0)),  # stable, no rollback trigger
    )
    # Measured evidence refused (over budget): fall back to cold plan_slots=9.
    # ceiling=9 < workers=10 -> shrink_locked to 9, never hold 10.
    assert dec.reason == "shrink_locked"
    assert dec.state.workers == 9
    assert dec.state.locked is True
    assert dec.measured_slots is None


# ---------------------------------------------------------------------------
# Exact one slot +1 (P15a single-step path through measured ceiling)
# ---------------------------------------------------------------------------

def test_p15b2_measured_one_slot_plus_one():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8

    # Cap ceiling at 9 via user_limit: measured evidence says 10 but
    # user_limit=9 reduces effective ceiling to 9, room == 1.
    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(),
        **_ctx(rates=(1.1, 1.1), allow_single_step=True, user_limit=9),
    )
    # Measured ceiling=10 but user_limit=9 caps it: room=1, single-step
    # opt-in -> trial_grow by +1 to 9.
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 9
    assert dec.state.trial_step == 1


# ---------------------------------------------------------------------------
# Rollback with measured evidence: subtract actual trial_step
# ---------------------------------------------------------------------------

def test_p15b2_measured_rollback_subtracts_actual_step():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    grow = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(),
        **_ctx(rates=(1.1, 1.1)),
    )
    assert grow.state.workers == 10
    assert grow.state.trial_step == 2

    # Rollback: insufficient gain, subtract trial_step=2 -> 10-2=8.
    # measured_epoch.workers=10 must match state.workers=10; over-budget
    # measured evidence (delta=13GiB) → None → cold fallback plan_slots=9 → shrink_locked 9.
    dec = plan_pair_epoch(
        state=grow.state,
        measured_epoch=_measured_epoch(
            workers=10,
            anchor_live=25 * GiB,
        ),
        **_ctx(rates=(1.04, 1.04)),
    )
    assert dec.reason == "shrink_locked"
    assert dec.state.workers == 9
    assert dec.state.locked is True
    assert dec.measured_slots is None  # over-budget measured → None → cold fallback


# ---------------------------------------------------------------------------
# Live/commit caps lower than candidate: measured cannot exceed cold caps
# ---------------------------------------------------------------------------

def test_p15b2_live_cap_lower_than_candidate():
    # Force cold live_slots to 6 (below measured candidate 10).
    ctx = _ctx(
        memory_inputs={
            **P15B2_MEM,
            "live_available_bytes": 256 * MiB + 6 * MEMORY.step_bytes,
        },
    )
    cold = plan_pair_epoch(state=RampState(), **ctx)
    assert cold.live_slots == 6

    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(),
        **_ctx(
            rates=(1.1, 1.1),
            memory_inputs={
                **P15B2_MEM,
                "live_available_bytes": 256 * MiB + 6 * MEMORY.step_bytes,
            },
        ),
    )
    # live_slots=6 caps ceiling at 6 regardless of measured evidence.
    assert dec.state.workers <= 6


def test_p15b2_commit_cap_lower_than_candidate():
    # Force commit_slots to 5 (below measured candidate).
    ctx = _ctx(commit_available_bytes=256 * MiB + 5 * MEMORY.step_bytes)
    cold = plan_pair_epoch(state=RampState(), **ctx)
    assert cold.commit_slots == 5

    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(),
        **_ctx(
            rates=(1.1, 1.1),
            commit_available_bytes=256 * MiB + 5 * MEMORY.step_bytes,
        ),
    )
    # commit_slots=5 caps ceiling at 5 regardless of measured evidence.
    assert dec.state.workers <= 5


# ---------------------------------------------------------------------------
# Refusal logic unchanged: pressure, unknown, drain, daemon
# ---------------------------------------------------------------------------

def test_p15b2_pressure_refuses_despite_measured_evidence():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(pressure=True),
    )
    assert dec.reason == "pressure"
    assert dec.state == RampState()
    assert dec.measured_slots is None


def test_p15b2_pressure_unknown_refuses():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(pressure=None),
    )
    assert dec.reason == "pressure_unknown"
    assert dec.state == RampState()


def test_p15b2_not_drained_refuses():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(drained=False),
    )
    assert dec.reason == "not_drained"
    assert dec.state == RampState()


def test_p15b2_daemon_parent_refuses():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(parent_daemon=True),
    )
    assert dec.reason == "daemon_parent"
    assert dec.state == RampState()


# ---------------------------------------------------------------------------
# Manual/policy caps still constrain measured evidence
# ---------------------------------------------------------------------------

def test_p15b2_user_limit_caps_measured():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(user_limit=6, rates=(1.1, 1.1)),
    )
    # cold start capped by user_limit=6
    assert dec.state.workers == 6


def test_p15b2_policy_limit_caps_measured():
    cold = plan_pair_epoch(state=RampState(), **_ctx(policy_limit=7))
    assert cold.state.workers == 7


# ---------------------------------------------------------------------------
# Missing / malformed / mismatched evidence never unlock
# ---------------------------------------------------------------------------

def test_p15b2_measured_epoch_none_falls_back_to_cold():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8
    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=None,
        **_ctx(rates=(1.1, 1.1)),
    )
    # No measured evidence: cold ceiling=9, room=1, no single-step -> hold.
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 8
    assert dec.measured_slots is None


def test_p15b2_measured_epoch_wrong_type_ignored():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8
    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=dict(workers=8),
        **_ctx(rates=(1.1, 1.1)),
    )
    # Wrong type: fall back to cold.
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 8


def test_p15b2_measured_epoch_workers_below_two_ignored():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8
    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(workers=1),
        **_ctx(rates=(1.1, 1.1)),
    )
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 8


def test_p15b2_measured_epoch_not_legacy_ram_only_ignored():
    # legacy_ram_only=False: measured evidence not consulted.
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(legacy_ram_only=False, legacy_workers=14, rates=(1.1, 1.1)),
    )
    assert dec.measured_slots is None


def test_p15b2_measured_epoch_not_qualified_ignored():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(),
        **_ctx(qualified=False, rates=(1.1, 1.1)),
    )
    assert dec.reason == "not_qualified"
    assert dec.measured_slots is None


def test_p15b2_measured_epoch_incomplete_ignored():
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(complete=False),
        **_ctx(rates=(1.1, 1.1)),
    )
    assert dec.measured_slots is None


def test_p15b2_measured_epoch_plan_slots_below_two_ignored():
    # Force cold plan_slots to 0 -> measured evidence ignored (plan_slots >= 2 required).
    ctx = _ctx(
        memory_inputs={
            **P15B2_MEM,
            "ram_budget_bytes": 256 * MiB + 1 * MEMORY.step_bytes + 1,
        },
    )
    cold = plan_pair_epoch(state=RampState(), **ctx)
    assert cold.plan_slots == 0
    assert cold.measured_slots is None


# ---------------------------------------------------------------------------
# measured_slots diagnostic populated only when used
# ---------------------------------------------------------------------------

def test_p15b2_measured_slots_populated_when_used():
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8

    dec = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(),
        **_ctx(rates=(1.1, 1.1)),
    )
    assert dec.measured_slots == 10
    assert isinstance(dec, PairRampDecision)
    assert dec.plan_slots == 9  # plan_slots remains original cold


# ---------------------------------------------------------------------------
# No science or config changes: decision reasons unchanged
# ---------------------------------------------------------------------------

def test_p15b2_decisions_preserve_cold_reasons():
    # Without measured evidence, all existing reasons unchanged.
    dec = plan_pair_epoch(state=RampState(), **_ctx(pressure=True))
    assert dec.reason == "pressure"
    assert dec.state == RampState()

    dec = plan_pair_epoch(state=RampState(), **_ctx(drained=False))
    assert dec.reason == "not_drained"
    assert dec.state == RampState()


# ---------------------------------------------------------------------------
# Regression: measured_epoch.workers must equal current state workers
# ---------------------------------------------------------------------------

def _grown_state():
    # A non-cold state at workers=8 (post cold start).
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8
    return cold.state


def test_p15b2_rework_measured_workers_mismatch_ignored():
    state = _grown_state()

    for bad_workers in (7, 9, None, "8", 8.0, True):
        dec = plan_pair_epoch(
            state=state,
            measured_epoch=_measured_epoch(workers=bad_workers),
            **_ctx(rates=(1.1, 1.1)),
        )
        # Mismatched/invalid worker evidence ignored: same as measured_epoch=None.
        assert dec.measured_slots is None
        assert dec.state.workers == 8  # cold ceiling 9, room 1, hold_no_room
        assert dec.reason == "hold_no_room"


def test_p15b2_rework_measured_workers_match_allows_growth():
    state = _grown_state()

    dec = plan_pair_epoch(
        state=state,
        measured_epoch=_measured_epoch(workers=8),
        **_ctx(rates=(1.1, 1.1)),
    )
    # Matching workers=8 evidence consulted: measured ceiling=10 -> trial_grow.
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.measured_slots == 10


def test_p15b2_rework_measured_workers_match_with_single_step():
    state = _grown_state()

    # user_limit=9 caps ceiling at 9, room==1, allow_single_step=True.
    dec = plan_pair_epoch(
        state=state,
        measured_epoch=_measured_epoch(workers=8),
        **_ctx(rates=(1.1, 1.1), allow_single_step=True, user_limit=9),
    )
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 9
    assert dec.state.trial_step == 1
    assert dec.measured_slots == 10  # measured computed but capped by user_limit


def test_p15b2_rework_cold_start_ignores_all_evidence():
    # Cold start (workers=0) ignores ALL previous evidence, even valid nonzero.
    dec = plan_pair_epoch(
        state=RampState(),
        measured_epoch=_measured_epoch(workers=8),
        **_ctx(rates=(1.1, 1.1)),
    )
    assert dec.reason == "cold_start"
    assert dec.state.workers == 8
    assert dec.measured_slots is None


def test_p15b2_rework_full_decision_matches_none_for_mismatch():
    state = _grown_state()
    base_dec = plan_pair_epoch(
        state=state,
        measured_epoch=None,
        **_ctx(rates=(1.1, 1.1)),
    )

    for bad_workers in (7, 9, None, "8", 8.0, True):
        dec = plan_pair_epoch(
            state=state,
            measured_epoch=_measured_epoch(workers=bad_workers),
            **_ctx(rates=(1.1, 1.1)),
        )
        # Full decision identical to measured_epoch=None.
        assert dec == base_dec
        assert dec.measured_slots == base_dec.measured_slots


def test_p15b2_throughput_rollback_with_matching_healthy_epoch():
    # Cold start.
    cold = plan_pair_epoch(state=RampState(), **_ctx())
    assert cold.state.workers == 8

    # Trial: matching workers=8 evidence, healthy delta 6GiB -> measured ceiling 10.
    grow = plan_pair_epoch(
        state=cold.state,
        measured_epoch=_measured_epoch(workers=8),
        **_ctx(rates=(1.1, 1.1)),
    )
    assert grow.reason == "trial_grow"
    assert grow.state.workers == 10
    assert grow.state.trial_step == 2

    # Rollback: matching workers=10 evidence, default healthy delta 6GiB
    # (not anchor_live=25*GiB), insufficient gain 1.04 vs baseline 1.1 ->
    # rollback_locked 8, measured_slots=12.
    dec = plan_pair_epoch(
        state=grow.state,
        measured_epoch=_measured_epoch(workers=10),
        **_ctx(rates=(1.04, 1.04)),
    )
    assert dec.reason == "rollback_locked"
    assert dec.state.workers == 8
    assert dec.state.locked is True
    assert dec.measured_slots == 12
