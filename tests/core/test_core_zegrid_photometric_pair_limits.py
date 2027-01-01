"""ZM-550 PERF-ADAPTIVE-P4 — auditable P2 limit provenance resolver.

Synthetic fixtures only: they simulate select-bundle facts and never claim
real Windows/driver provenance. Also feeds the resolved limits into the real
P2 ramp planner with healthy synthetic pressure/commit inputs.
"""

from __future__ import annotations

import pytest

from zemosaic.core.zegrid.parallel import adaptive_worker_count
from zemosaic.core.zegrid.photometric_pair_limits import (
    PairRampLimits,
    resolve_pair_ramp_limits,
)
from zemosaic.core.zegrid.photometric_pair_memory import (
    estimate_cached_pair_memory,
)
from zemosaic.core.zegrid.photometric_pair_ramp import (
    RampState,
    plan_pair_epoch,
)

PER_BUDGET = 20050277990
PER_WORKER_BUDGET = PER_BUDGET * 100 // 115  # synthetic margin-aware budget
PER_FOOTPRINT = PER_WORKER_BUDGET // 7       # synthetic exact-quotient footprint
PER_MEM = dict(  # P1 PER tuple (plan 11 / live 10)
    max_bbox_px=8914455, frame_count=527, parent_bytes=1847085347,
    ram_budget_bytes=20050277990, live_available_bytes=17508143104,
)
M16_MEM = dict(  # P1 M16 tuple (plan 21 / live 26)
    max_bbox_px=2279632, frame_count=632, parent_bytes=959426075,
    ram_budget_bytes=19289040076, live_available_bytes=22493474816,
)
PER_EST = estimate_cached_pair_memory(**PER_MEM)
M16_EST = estimate_cached_pair_memory(**M16_MEM)


def _disabled_plan(*, workers=7, requested=14, budget=PER_WORKER_BUDGET,
                   fallback="no_gain_vs_conservative", enabled=False):
    return {
        "enabled": enabled,
        "fallback_reason": fallback,
        "workers": workers,
        "conservative_workers": workers,
        "requested_workers": requested,
        "budget_bytes": budget,
    }


def _facts(**overrides):
    facts = dict(
        requested_workers=None,
        accessible_cpu_slots=16,
        worker_budget_bytes=PER_WORKER_BUDGET,
        footprint_bytes=PER_FOOTPRINT,
        bundle_workers=7,
        effective_workers=7,
        gauge_pairs_plan=_disabled_plan(),
        active_scheduler=True,
        credit_applied=False,
        credit_open=False,
    )
    facts.update(overrides)
    return facts


def _assert_ineligible(limits, reason_prefix=None):
    assert isinstance(limits, PairRampLimits)
    assert limits.eligible is False
    assert limits.legacy_ram_only is False
    assert (limits.cpu_limit, limits.user_limit, limits.policy_limit,
            limits.legacy_workers) == (0, 0, 0, 0)
    if reason_prefix is not None:
        assert limits.reason.startswith(reason_prefix)


# ---------------------------------------------------------------------------
# Reference provenance cases (synthetic PER 7, active disabled no_gain/inactive)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("active,plan,reason", [
    (True, _disabled_plan(), "legacy_ram_only_no_gain_plan"),
    (False, None, "legacy_ram_only_inactive_no_plan"),
])
def test_per_historical_7_legacy_ram_only_both_provenances(active, plan, reason):
    limits = resolve_pair_ramp_limits(
        **_facts(active_scheduler=active, gauge_pairs_plan=plan),
    )
    assert limits.eligible is True
    assert limits.legacy_ram_only is True
    assert limits.cpu_limit == 14
    assert limits.user_limit == 14
    assert limits.policy_limit == 14
    assert limits.legacy_workers == 7
    assert limits.reason == reason


def _run_p2(limits, memory_inputs, *, commit_bytes, state=None, rates=()):
    return plan_pair_epoch(
        state=RampState() if state is None else state,
        memory_inputs=dict(memory_inputs),
        cpu_limit=limits.cpu_limit,
        user_limit=limits.user_limit,
        policy_limit=limits.policy_limit,
        remaining_pairs=100_000,
        legacy_workers=limits.legacy_workers,
        legacy_ram_only=limits.legacy_ram_only,
        parent_daemon=False,
        qualified=True,
        drained=True,
        commit_available_bytes=commit_bytes,
        pressure=False,
        rates=rates,
    )


@pytest.mark.parametrize("active,plan", [
    (True, _disabled_plan()),
    (False, None),
])
def test_per_limits_feed_p2_cold_8_then_10(active, plan):
    # Synthetic provenance: not measured Windows bundle facts.
    limits = resolve_pair_ramp_limits(
        **_facts(active_scheduler=active, gauge_pairs_plan=plan),
    )
    commit = PER_EST.reserve_bytes + 15 * PER_EST.step_bytes
    dec = _run_p2(limits, PER_MEM, commit_bytes=commit, rates=(50.0, 50.0))
    assert dec.reason == "cold_start"
    assert dec.ceiling == 10  # PER P1 live ceiling
    assert dec.state.workers == 8

    dec = _run_p2(
        limits, PER_MEM, commit_bytes=commit, state=dec.state,
        rates=(60.0, 60.0),
    )
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    assert dec.state.baseline_rate == 60.0


# ---------------------------------------------------------------------------
# M16 ceiling 14 without bypass
# ---------------------------------------------------------------------------

def test_m16_bounded_by_cpu_limit_ceiling_14_no_bypass():
    footprint = 1_000_000
    budget = 14 * footprint  # exact q = 14 = bundle = effective
    facts = dict(
        requested_workers=None,
        accessible_cpu_slots=16,
        worker_budget_bytes=budget,
        footprint_bytes=footprint,
        bundle_workers=14,
        effective_workers=14,
        gauge_pairs_plan=_disabled_plan(
            workers=14, requested=14, budget=budget,
        ),
        active_scheduler=True,
        credit_applied=False,
        credit_open=False,
    )
    limits = resolve_pair_ramp_limits(**facts)
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "bounded_by_cpu_limit"
    assert limits.legacy_workers == 14
    assert limits.cpu_limit == 14

    commit = M16_EST.reserve_bytes + 20 * M16_EST.step_bytes
    dec = _run_p2(limits, M16_MEM, commit_bytes=commit)
    assert dec.ceiling == 14
    assert dec.state.workers == 8
    for rate in (100.0, 110.0, 121.0, 133.1):
        dec = _run_p2(
            limits, M16_MEM, commit_bytes=commit, state=dec.state,
            rates=(rate, rate),
        )
        assert dec.ceiling == 14
        assert dec.state.workers <= 14
    assert dec.state.workers == 14


# ---------------------------------------------------------------------------
# Affinity, manual pins
# ---------------------------------------------------------------------------

def test_affinity_8_caps_cpu_limit_to_6():
    limits = resolve_pair_ramp_limits(**_facts(
        accessible_cpu_slots=8,
        gauge_pairs_plan=_disabled_plan(requested=6),
    ))
    assert limits.eligible is True
    assert limits.cpu_limit == 6
    assert limits.legacy_ram_only is False
    assert limits.reason == "bounded_by_cpu_limit"
    commit = PER_EST.reserve_bytes + 15 * PER_EST.step_bytes
    dec = _run_p2(limits, PER_MEM, commit_bytes=commit)
    assert dec.ceiling == 6
    assert dec.state.workers == 6


def test_manual_cap_4_and_above_effective_count():
    limits = resolve_pair_ramp_limits(**_facts(requested_workers=4))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "manual_pin"
    assert limits.user_limit == 4
    assert limits.legacy_workers == 7
    commit = PER_EST.reserve_bytes + 15 * PER_EST.step_bytes
    dec = _run_p2(limits, PER_MEM, commit_bytes=commit)
    assert dec.ceiling == 4
    assert dec.state.workers == 4

    # Manual ceiling above the effective historical count never raises it,
    # and the manual setting itself is accepted.
    limits = resolve_pair_ramp_limits(
        **_facts(requested_workers=10, effective_workers=6),
    )
    assert limits.eligible is True
    assert limits.reason == "manual_pin"
    assert limits.user_limit == 10
    assert limits.legacy_workers == 6  # min(effective, bundle, q)
    dec = _run_p2(limits, PER_MEM, commit_bytes=commit)
    assert dec.ceiling == 6
    assert dec.state.workers == 6


@pytest.mark.parametrize("requested", [0, 1])
def test_explicit_disabled_user_limits(requested):
    limits = resolve_pair_ramp_limits(**_facts(requested_workers=requested))
    _assert_ineligible(limits, "disabled_user_limit")


@pytest.mark.parametrize("field", ["bundle_workers", "effective_workers"])
@pytest.mark.parametrize("value", [0, 1])
def test_legacy_zero_or_one_counts_ineligible(field, value):
    limits = resolve_pair_ramp_limits(**_facts(**{field: value}))
    _assert_ineligible(limits, "disabled_")


def test_credit_applied_or_open_ineligible():
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(credit_applied=True)),
        "gauge_credit_applied",
    )
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(credit_open=True)),
        "gauge_credit_open",
    )


# ---------------------------------------------------------------------------
# Enabled plan hard cap
# ---------------------------------------------------------------------------

def test_enabled_plan_workers_preserved_as_hard_policy_cap():
    footprint = 1_000_000
    budget = 10 * footprint  # q = 10, plan workers 9
    plan = {
        "enabled": True,
        "fallback_reason": None,
        "workers": 9,
        "conservative_workers": 7,
        "requested_workers": 14,
        "budget_bytes": budget,
    }
    limits = resolve_pair_ramp_limits(**_facts(
        worker_budget_bytes=budget,
        footprint_bytes=footprint,
        bundle_workers=9,
        effective_workers=9,
        gauge_pairs_plan=plan,
    ))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "enabled_plan_cap"
    assert limits.policy_limit == 9
    assert limits.legacy_workers == 9

    commit = PER_EST.reserve_bytes + 15 * PER_EST.step_bytes
    dec = _run_p2(limits, PER_MEM, commit_bytes=commit)
    assert dec.ceiling == 9
    assert dec.state.workers == 8


# ---------------------------------------------------------------------------
# Malformed / contradictory plan and budget facts
# ---------------------------------------------------------------------------

def test_missing_malformed_active_plan_ineligible():
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=None)),
        "active_plan_missing",
    )
    for bad in ("plan", 12, ["x"], {"enabled": 1}):
        if isinstance(bad, dict):
            _assert_ineligible(
                resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=bad)),
                "malformed_enabled_flag",
            )
        else:
            _assert_ineligible(
                resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=bad)),
                "malformed_active_plan",
            )
    for bad_enabled in (1, 0, "true", None):
        bad = _disabled_plan()
        bad["enabled"] = bad_enabled
        _assert_ineligible(
            resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=bad)),
            "malformed_enabled_flag",
        )
    bad = _disabled_plan()
    del bad["budget_bytes"]
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=bad)),
        "malformed_active_plan",
    )
    bad = _disabled_plan()
    bad["workers"] = True
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=bad)),
        "malformed_active_plan",
    )


def test_inactive_contradictory_plan_ineligible():
    _assert_ineligible(
        resolve_pair_ramp_limits(
            **_facts(active_scheduler=False, gauge_pairs_plan=_disabled_plan()),
        ),
        "unexpected_plan_inactive",
    )


def test_disabled_wrong_fallback_reason_not_ram_only():
    limits = resolve_pair_ramp_limits(**_facts(
        gauge_pairs_plan=_disabled_plan(fallback="gauge_model_missing"),
    ))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "fallback_reason_not_ram_only"
    assert limits.legacy_workers == 7


def test_disabled_wrong_requested_and_budget_and_counts_not_ram_only():
    limits = resolve_pair_ramp_limits(**_facts(
        gauge_pairs_plan=_disabled_plan(requested=13),
    ))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "plan_requested_mismatch"
    assert limits.legacy_workers == 7

    limits = resolve_pair_ramp_limits(**_facts(
        gauge_pairs_plan=_disabled_plan(budget=PER_WORKER_BUDGET + 1),
    ))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "plan_budget_mismatch"
    assert limits.legacy_workers == 7

    limits = resolve_pair_ramp_limits(**_facts(
        gauge_pairs_plan=_disabled_plan(workers=6),
    ))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "plan_counts_mismatch"
    assert limits.legacy_workers == 7


def test_reduction_not_matching_arithmetic_is_hard_bound():
    limits = resolve_pair_ramp_limits(**_facts(effective_workers=6))
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "mismatched_counts"
    assert limits.legacy_workers == 6
    commit = PER_EST.reserve_bytes + 15 * PER_EST.step_bytes
    dec = _run_p2(limits, PER_MEM, commit_bytes=commit)
    assert dec.ceiling == 6
    assert dec.state.workers == 6


def test_one_byte_budget_threshold():
    footprint = 1_000_000
    exact = 7 * footprint
    plan = _disabled_plan(workers=7, requested=14, budget=exact)
    base = dict(
        requested_workers=None,
        accessible_cpu_slots=16,
        worker_budget_bytes=exact,
        footprint_bytes=footprint,
        bundle_workers=7,
        effective_workers=7,
        gauge_pairs_plan=plan,
        active_scheduler=True,
        credit_applied=False,
        credit_open=False,
    )
    ok = resolve_pair_ramp_limits(**base)
    assert ok.eligible is True
    assert ok.legacy_ram_only is True
    assert ok.reason == "legacy_ram_only_no_gain_plan"

    below = resolve_pair_ramp_limits(
        **{**base, "worker_budget_bytes": exact - 1,
           "gauge_pairs_plan": _disabled_plan(
               workers=7, requested=14, budget=exact - 1)},
    )
    assert below.eligible is True
    assert below.legacy_ram_only is False
    assert below.reason == "mismatched_budget"
    assert below.legacy_workers == 6  # floor((7*F - 1) / F) == 6

    above = resolve_pair_ramp_limits(
        **{**base, "worker_budget_bytes": exact + 1,
           "gauge_pairs_plan": _disabled_plan(
               workers=7, requested=14, budget=exact + 1)},
    )
    # +1 byte keeps the same integer quotient 7: the exact case stays valid.
    assert above.legacy_ram_only is True
    assert above.reason == "legacy_ram_only_no_gain_plan"
    assert above.legacy_workers == 7


# ---------------------------------------------------------------------------
# Booleans / invalid types / remaining ineligible inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("field", [
    "active_scheduler", "credit_applied", "credit_open",
])
@pytest.mark.parametrize("bad", [1, 0, "true", None])
def test_malformed_flags_ineligible(field, bad):
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(**{field: bad})),
        "malformed_flag",
    )


@pytest.mark.parametrize("field", [
    "requested_workers", "accessible_cpu_slots", "worker_budget_bytes",
    "footprint_bytes", "bundle_workers", "effective_workers",
])
@pytest.mark.parametrize("bad", [True, False, 1.5, "8", -1])
def test_bool_and_invalid_scalars_ineligible(field, bad):
    limits = resolve_pair_ramp_limits(**_facts(**{field: bad}))
    _assert_ineligible(limits)


@pytest.mark.parametrize("bad", [0, -1, True, None])
def test_missing_or_bad_budget_and_footprint_ineligible(bad):
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(worker_budget_bytes=bad)),
        "invalid_worker_budget",
    )
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(footprint_bytes=bad)),
        "invalid_footprint",
    )


def test_cpu_accessibility_and_budget_floor_ineligible():
    for slots in (1, 2, 3):
        _assert_ineligible(
            resolve_pair_ramp_limits(**_facts(accessible_cpu_slots=slots)),
            "cpu_limit_below_two",
        )
    # Budget only supports one worker.
    footprint = 1_000_000
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(
            worker_budget_bytes=2 * footprint - 1,
            footprint_bytes=footprint,
            bundle_workers=2,
            effective_workers=2,
            gauge_pairs_plan=_disabled_plan(
                workers=2, budget=2 * footprint - 1,
            ),
        )),
        "worker_budget_below_two",
    )


def test_enabled_plan_below_two_and_mismatches_ineligible():
    footprint = 1_000_000
    budget0 = 10 * footprint
    below_two = {
        "enabled": True, "fallback_reason": None, "workers": 1,
        "conservative_workers": 1, "requested_workers": 14,
        "budget_bytes": budget0,
    }
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(
            worker_budget_bytes=budget0, footprint_bytes=footprint,
            bundle_workers=2, effective_workers=2,
            gauge_pairs_plan=below_two,
        )),
        "enabled_plan_below_two",
    )
    budget = 10 * footprint
    plan = {
        "enabled": True, "fallback_reason": None, "workers": 1,
        "conservative_workers": 1, "requested_workers": 14,
        "budget_bytes": budget,
    }
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(
            worker_budget_bytes=budget, footprint_bytes=footprint,
            bundle_workers=1, effective_workers=2,
            gauge_pairs_plan=plan,
        )),
        "disabled_bundle_workers",
    )
    plan["workers"] = 9
    plan["conservative_workers"] = 7
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(
            worker_budget_bytes=budget, footprint_bytes=footprint,
            bundle_workers=9, effective_workers=9,
            gauge_pairs_plan={**plan, "budget_bytes": budget + 1},
        )),
        "enabled_plan_budget_mismatch",
    )
    _assert_ineligible(
        resolve_pair_ramp_limits(**_facts(
            worker_budget_bytes=budget, footprint_bytes=footprint,
            bundle_workers=9, effective_workers=9,
            gauge_pairs_plan={**plan, "requested_workers": 13},
        )),
        "enabled_plan_requested_mismatch",
    )


# ---------------------------------------------------------------------------
# R16 agreement on representative valid Auto inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("slots", [4, 6, 8, 12, 16, 20])
def test_expected_plan_requested_matches_r16_adaptive_worker_count(slots):
    r16 = adaptive_worker_count(slots, None, None)
    expected = min(14, slots - 2)
    assert r16 == expected

    # Valid Auto legacy facts whose plan requested equals the R16 choice.
    footprint = 1_000_000
    if slots == 4:
        workers = 2  # q == cpu_limit: honest hard bound, never RAM-only
    else:
        workers = min(expected - 1, 5)
    budget = workers * footprint
    plan = _disabled_plan(
        workers=workers, requested=expected, budget=budget,
    )
    limits = resolve_pair_ramp_limits(
        requested_workers=None,
        accessible_cpu_slots=slots,
        worker_budget_bytes=budget,
        footprint_bytes=footprint,
        bundle_workers=workers,
        effective_workers=workers,
        gauge_pairs_plan=plan,
        active_scheduler=True,
        credit_applied=False,
        credit_open=False,
    )
    assert limits.eligible is True
    assert limits.cpu_limit == min(14, slots - 2)
    assert limits.legacy_workers == workers
    if slots == 4:
        assert limits.legacy_ram_only is False
        assert limits.reason == "bounded_by_cpu_limit"
    else:
        assert limits.legacy_ram_only is True


# ---------------------------------------------------------------------------
# Rework-1 (r12): enabled plans above the conservative quotient, positivity
# ---------------------------------------------------------------------------

def _witness_enabled_plan():
    """Real synthetic gauge_pairs_adaptive_plan witness (no mocks, no FITS)."""
    from collections import namedtuple
    from types import SimpleNamespace as NS
    from zemosaic.core.zegrid import photometric as p

    ID = namedtuple("ID", "logical_path")
    frames = [
        NS(frame_id=ID(str(i)), shape_hw=(2048, 2048)) for i in range(11)
    ]
    canvas = NS(width=4096, height=4096)
    bbox = {str(i): 4194304 if not i else 1048576 for i in range(11)}
    model = dict(
        mode=p._GAUGE_MEMORY_MODE_R32C,
        bounded_pairs=True,
        tiled_reference=True,
        normalization="sky_mean",
        weighting="none",
        max_frame_px=4194304,
        components=dict(process_baseline_bytes=340 * 2 ** 20),
    )
    footprint = model["footprint_bytes"] = p.gauge_pair_reservation_bytes(
        model, source_px=4194304, bbox_px=4194304,
    )
    budget = footprint * 7
    plan = p.gauge_pairs_adaptive_plan(
        model, frames, canvas, requested_workers=14,
        decision_budget_bytes=budget, conservative_workers=7,
        bbox_by_frame=bbox,
    )
    return footprint, budget, plan


def test_enabled_witness_above_quotient_keeps_plan_workers():
    footprint, budget, plan = _witness_enabled_plan()
    assert plan["enabled"] is True
    assert plan["workers"] == 10
    assert budget // footprint == 7
    assert plan["reservation_aggregate_bytes"] == 6740246528
    assert plan["budget_bytes"] == budget == 8602517504

    for effective, expected_legacy in ((10, 10), (8, 8)):
        limits = resolve_pair_ramp_limits(
            requested_workers=None,
            accessible_cpu_slots=16,
            worker_budget_bytes=budget,
            footprint_bytes=footprint,
            bundle_workers=plan["workers"],
            effective_workers=effective,
            gauge_pairs_plan=plan,
            active_scheduler=True,
            credit_applied=False,
            credit_open=False,
        )
        assert limits.eligible is True
        assert limits.legacy_ram_only is False
        assert limits.reason == "enabled_plan_cap"
        assert limits.policy_limit == 10
        assert limits.cpu_limit == 14
        assert limits.user_limit == 14
        assert limits.legacy_workers == expected_legacy


def test_enabled_witness_feeds_p2_up_to_10_never_more():
    footprint, budget, plan = _witness_enabled_plan()
    commit = PER_EST.reserve_bytes + 15 * PER_EST.step_bytes

    limits10 = resolve_pair_ramp_limits(
        requested_workers=None, accessible_cpu_slots=16,
        worker_budget_bytes=budget, footprint_bytes=footprint,
        bundle_workers=plan["workers"], effective_workers=10,
        gauge_pairs_plan=plan, active_scheduler=True,
        credit_applied=False, credit_open=False,
    )
    dec = _run_p2(limits10, PER_MEM, commit_bytes=commit, rates=(50.0, 50.0))
    assert dec.reason == "cold_start"
    assert dec.ceiling == 10
    assert dec.state.workers == 8
    dec = _run_p2(
        limits10, PER_MEM, commit_bytes=commit, state=dec.state,
        rates=(60.0, 60.0),
    )
    assert dec.reason == "trial_grow"
    assert dec.state.workers == 10
    dec = _run_p2(
        limits10, PER_MEM, commit_bytes=commit, state=dec.state,
        rates=(70.0, 70.0),
    )
    assert dec.reason == "hold_no_room"
    assert dec.state.workers == 10

    limits8 = resolve_pair_ramp_limits(
        requested_workers=None, accessible_cpu_slots=16,
        worker_budget_bytes=budget, footprint_bytes=footprint,
        bundle_workers=plan["workers"], effective_workers=8,
        gauge_pairs_plan=plan, active_scheduler=True,
        credit_applied=False, credit_open=False,
    )
    dec8 = _run_p2(limits8, PER_MEM, commit_bytes=commit, rates=(50.0, 50.0))
    assert dec8.ceiling == 8
    assert dec8.state.workers == 8
    dec8 = _run_p2(
        limits8, PER_MEM, commit_bytes=commit, state=dec8.state,
        rates=(60.0, 60.0),
    )
    assert dec8.reason == "hold_no_room"
    assert dec8.state.workers == 8


def _tampered_witness_plan():
    footprint, budget, plan = _witness_enabled_plan()
    return footprint, budget, dict(plan)


@pytest.mark.parametrize("mutation", [
    "schema", "fallback", "conservative", "peak", "aggregate_zero",
    "reservations_empty", "reservation_zero", "reservation_tamper",
    "task_count", "frame_ids", "reference_over_budget",
    "requested_mismatch", "missing_reservations",
])
def test_tampered_enabled_plan_above_quotient_is_ineligible(mutation):
    footprint, budget, plan = _tampered_witness_plan()
    if mutation == "schema":
        plan["schema"] = "wrong-v1"
    elif mutation == "fallback":
        plan["fallback_reason"] = "no_gain_vs_conservative"
    elif mutation == "conservative":
        plan["conservative_workers"] = 8  # > q = 7
    elif mutation == "peak":
        plan["peak_bytes"] = int(plan["peak_bytes"]) + 1
    elif mutation == "aggregate_zero":
        plan["reservation_aggregate_bytes"] = 0
    elif mutation == "reservations_empty":
        plan["reservations"] = {}
        plan["task_count"] = 0
        plan["frame_ids"] = []
    elif mutation == "reservation_zero":
        key = next(
            k for k, v in plan["reservations"].items()
            if v < max(plan["reservations"].values())
        )
        plan["reservations"][key] = 0
    elif mutation == "reservation_tamper":
        key = next(
            k for k, v in plan["reservations"].items()
            if v < max(plan["reservations"].values())
        )
        plan["reservations"][key] = int(plan["reservations"][key]) + 1
    elif mutation == "task_count":
        plan["task_count"] = int(plan["task_count"]) - 1
    elif mutation == "frame_ids":
        plan["frame_ids"] = list(plan["frame_ids"])[-1:]
    elif mutation == "reference_over_budget":
        plan["reference_peak_bytes"] = budget + 1
        plan["peak_bytes"] = max(budget + 1, plan["reservation_aggregate_bytes"])
    elif mutation == "requested_mismatch":
        plan["requested_workers"] = 13
    elif mutation == "missing_reservations":
        del plan["reservations"]

    limits = resolve_pair_ramp_limits(
        requested_workers=None, accessible_cpu_slots=16,
        worker_budget_bytes=budget, footprint_bytes=footprint,
        bundle_workers=plan["workers"], effective_workers=10,
        gauge_pairs_plan=plan, active_scheduler=True,
        credit_applied=False, credit_open=False,
    )
    _assert_ineligible(limits)


@pytest.mark.parametrize("field", [
    "requested_workers", "workers", "conservative_workers", "budget_bytes",
])
@pytest.mark.parametrize("bad", [0, -1])
def test_disabled_plan_nonpositive_fields_ineligible(field, bad):
    plan = _disabled_plan()
    plan[field] = bad
    limits = resolve_pair_ramp_limits(**_facts(gauge_pairs_plan=plan))
    _assert_ineligible(limits, "malformed_active_plan")


@pytest.mark.parametrize("field", [
    "requested_workers", "workers", "conservative_workers", "budget_bytes",
])
@pytest.mark.parametrize("bad", [0, -1])
def test_enabled_plan_nonpositive_fields_ineligible(field, bad):
    footprint = 1_000_000
    budget = 10 * footprint
    plan = {
        "enabled": True, "fallback_reason": None, "workers": 9,
        "conservative_workers": 7, "requested_workers": 14,
        "budget_bytes": budget,
    }
    plan[field] = bad
    limits = resolve_pair_ramp_limits(**_facts(
        worker_budget_bytes=budget, footprint_bytes=footprint,
        bundle_workers=plan["workers"] if plan["workers"] >= 1 else 9,
        effective_workers=9,
        gauge_pairs_plan=plan,
    ))
    _assert_ineligible(limits, "malformed_enabled_plan")


# ---------------------------------------------------------------------------
# Rework-2 (r13): budget bound, k < task_count, identity/summary evidence
# ---------------------------------------------------------------------------

def _resolved_enabled(plan, budget, footprint):
    return resolve_pair_ramp_limits(
        requested_workers=None, accessible_cpu_slots=16,
        worker_budget_bytes=budget, footprint_bytes=footprint,
        bundle_workers=plan["workers"], effective_workers=plan["workers"],
        gauge_pairs_plan=plan, active_scheduler=True,
        credit_applied=False, credit_open=False,
    )


def test_enabled_above_q_budget_equality_accepted_and_excess_refused():
    footprint, budget, plan = _witness_enabled_plan()
    results = {}
    for label, amount in (
        ("equality", budget), ("one_byte", budget + 1), ("double", budget * 2),
    ):
        vals = {
            key: amount // 10 + int(i < amount % 10)
            for i, key in enumerate(plan["frame_ids"])
        }
        pl = dict(
            plan,
            reservations=vals,
            reservation_min_bytes=min(vals.values()),
            reservation_max_bytes=max(vals.values()),
            all_reservations_aggregate_bytes=sum(vals.values()),
            reservation_aggregate_bytes=amount,
            peak_bytes=amount,
        )
        results[label] = _resolved_enabled(pl, budget, footprint)

    eq = results["equality"]
    assert eq.eligible is True
    assert eq.legacy_workers == 10
    assert eq.reason == "enabled_plan_cap"
    for label in ("one_byte", "double"):
        _assert_ineligible(results[label])


def test_enabled_above_q_requires_k_strictly_below_task_count():
    footprint, budget, plan = _witness_enabled_plan()
    keys = list(plan["frame_ids"])[:10]  # truncate to 10 frames, k stays 10
    vals = {k: plan["reservations"][k] for k in keys}
    aggregate = sum(vals.values())
    identity = dict(plan["identity"], frame_count=10)
    pl = dict(
        plan,
        reservations=vals,
        task_count=10,
        frame_ids=keys,
        reservation_min_bytes=min(vals.values()),
        reservation_max_bytes=max(vals.values()),
        all_reservations_aggregate_bytes=aggregate,
        reservation_aggregate_bytes=aggregate,
        peak_bytes=max(plan["reference_peak_bytes"], aggregate),
        identity=identity,
    )
    _assert_ineligible(_resolved_enabled(pl, budget, footprint))


def test_enabled_above_q_requires_fallback_reason_key_and_identity():
    footprint, budget, plan = _witness_enabled_plan()

    missing_fallback = dict(plan)
    del missing_fallback["fallback_reason"]
    _assert_ineligible(_resolved_enabled(missing_fallback, budget, footprint))

    missing_identity = dict(plan)
    del missing_identity["identity"]
    _assert_ineligible(_resolved_enabled(missing_identity, budget, footprint))

    bad_schema = dict(plan, identity=dict(plan["identity"], schema="wrong"))
    _assert_ineligible(_resolved_enabled(bad_schema, budget, footprint))

    bad_count = dict(plan, identity=dict(plan["identity"], frame_count=10))
    _assert_ineligible(_resolved_enabled(bad_count, budget, footprint))

    bool_count = dict(plan, identity=dict(plan["identity"], frame_count=True))
    _assert_ineligible(_resolved_enabled(bool_count, budget, footprint))

    str_count = dict(plan, identity=dict(plan["identity"], frame_count="11"))
    _assert_ineligible(_resolved_enabled(str_count, budget, footprint))

    _assert_ineligible(
        _resolved_enabled(dict(plan, identity=["not", "a", "dict"]),
                          budget, footprint)
    )


def test_enabled_above_q_corrupt_reservation_summaries_rejected():
    footprint, budget, plan = _witness_enabled_plan()
    vals = plan["reservations"]
    good_min = min(vals.values())
    good_max = max(vals.values())
    good_all = sum(vals.values())

    for overrides in (
        dict(reservation_min_bytes=good_min + 1),
        dict(reservation_min_bytes=good_min - 1),
        dict(reservation_min_bytes=0),
        dict(reservation_max_bytes=good_max + 1),
        dict(reservation_max_bytes=0),
        dict(all_reservations_aggregate_bytes=good_all + 1),
        dict(all_reservations_aggregate_bytes=0),
        dict(all_reservations_aggregate_bytes=True),
        dict(reservation_aggregate_bytes=0),
        dict(reference_peak_bytes=0),
    ):
        pl = dict(plan, **overrides)
        _assert_ineligible(_resolved_enabled(pl, budget, footprint))

    for missing in (
        "reservation_min_bytes", "reservation_max_bytes",
        "all_reservations_aggregate_bytes", "reference_peak_bytes",
        "peak_bytes", "reservation_aggregate_bytes", "identity",
    ):
        pl = dict(plan)
        del pl[missing]
        _assert_ineligible(_resolved_enabled(pl, budget, footprint))


def test_enabled_above_q_malformed_objects_fail_closed_without_raising():
    footprint, budget, plan = _witness_enabled_plan()
    for overrides in (
        dict(reservations={1: 100}),
        dict(reservations={"0": 1.5}),
        dict(reservations={"0": True}),
        dict(reservations={"0": 100}, task_count=1, frame_ids=["0"],
             identity=dict(plan["identity"], frame_count=1),
             reservation_min_bytes=100, reservation_max_bytes=100,
             all_reservations_aggregate_bytes=100,
             reservation_aggregate_bytes=100, peak_bytes=100),
        dict(task_count="11"),
        dict(frame_ids=123),
        dict(frame_ids=[1, 2, 3]),
        dict(reservations=["not", "dict"]),
        dict(identity=object()),
        dict(conservative_workers=True),
        dict(requested_workers=False),
        dict(reference_peak_bytes=True),
    ):
        pl = dict(plan, **overrides)
        _assert_ineligible(_resolved_enabled(pl, budget, footprint))
