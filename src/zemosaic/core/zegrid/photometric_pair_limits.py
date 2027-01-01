"""ZM-550 PERF-ADAPTIVE-P4 — auditable provenance of P2 ramp limits.

Pure resolver turning actual select-bundle / gauge-adaptive-plan facts into
the hard limits consumed by :func:`plan_pair_epoch` (P2). It performs no
host probe, imports no driver and adds no configuration. It has no
authority to spawn anything: eligibility here only means the limits are
coherent and auditable, not that a pool may start.

Provenance problem
------------------
A future production caller must not treat an arbitrary worker reduction as
"legacy RAM-only", which would let P2 ramp past the selected bundle. The
only legitimate RAM-only case is an Auto request with no gauge credit where
the active scheduler produced a disabled plan for the exact historical
no-gain fallback (or the scheduler was inactive with no plan) and the
effective historical count equals both the bundle count and the exact
budget/footprint quotient, strictly below the CPU limit.

Inputs (all mandatory)
----------------------
``requested_workers``
    ORIGINAL pre-plan gauge input (``_plan_request["gauge_workers"]``).
    ``None`` is explicitly Auto. A positive plain int is the user's HARD
    ceiling and is never reinterpreted as Auto.
``accessible_cpu_slots``
    Actual affinity-probe CPU count.
``worker_budget_bytes``
    Exact selected margin-adjusted worker budget.
``footprint_bytes``
    Selected ``bundle.gauge_memory_model["footprint_bytes"]``.
``bundle_workers``
    Selected bundle's gauge worker count.
``effective_workers``
    Final historical requested count passed to reuse (post-credit and
    ``_pass1_effective_pair_workers``), NOT a P1 or old live-admission
    result.
``gauge_pairs_plan``
    Selected bundle's plan: for an active scheduler a plain dict from
    :func:`zemosaic.core.zegrid.photometric.gauge_pairs_adaptive_plan`; for
    an inactive scheduler it must be ``None``.
``active_scheduler``, ``credit_applied``, ``credit_open``
    Strict bools. Any planned/open gauge credit is ineligible.

Limits returned
---------------
* ``cpu_limit = min(14, max(1, accessible_cpu_slots - 2))`` (always keep
  the 2-CPU reserve, even for a manual cap).
* ``user_limit = 14`` for Auto, else ``min(14, requested_workers)``.
* ``policy_limit = 14`` unless a valid enabled plan exists, whose workers
  are preserved as a hard cap (never reinterpreted as RAM-only).
* ``legacy_workers`` is the defensible historical count
  ``min(effective_workers, bundle_workers, worker_budget_bytes // footprint_bytes)``.
* ``legacy_ram_only`` is True only for the exact proven Auto no-gain
  fallback case; otherwise it is False with a specific reason and P2 still
  enforces the historical count as a hard cap.

Any invalid input (booleans as integers, unknown/disabled counts, missing
budget/footprint, malformed plan/provenance, enabled plan below two,
credits) returns an explicit ineligible result with ALL limits zero: no
bypass and never growth.

Caller qualification requirements
---------------------------------
This resolver can only audit the facts it is given. The caller must pass
the ACTUAL selected bundle's ``gauge_memory_model["footprint_bytes"]``,
``gauge_workers``, plan dict, the exact margin-adjusted budget, the real
affinity CPU slots and the original pre-plan requested input. An enabled
plan may legitimately exceed the conservative budget/footprint quotient
when it was built from per-frame reservations, so k > q requires credible
plan evidence (v1 schema, fallback_reason None, consistent reservations,
aggregates, peaks). The resolver does NOT verify the plan identity
binding (identity digest, frame ids/reservations against the actual
selected frames/canvas/bboxes) nor that the selected plan was
unmodified since the bundle was built: the runtime caller MUST pass the
unmodified selected plan and verify that identity binding outside this
resolver before trusting any above-quotient enabled cap. Any other
upstream safety constraint that cannot be proven from these facts is NOT
covered here (flagged to Junior); eligibility never grants a spawn
authority. Only P2 combined with a healthy, fresh, qualified P3 pressure
decision and a validated cache may later produce a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["PairRampLimits", "resolve_pair_ramp_limits"]

_HARD_CEILING = 14
_CPU_OS_RESERVE = 2
_FALLBACK_NO_GAIN = "no_gain_vs_conservative"
_PLAN_SCHEMA = "zemosaic-zegrid-gauge-pairs-adaptive-plan-v1"
_IDENTITY_SCHEMA = "zemosaic-zegrid-gauge-pairs-identity-v1"


@dataclass(frozen=True)
class PairRampLimits:
    """Immutable auditable limits for P2 (not a spawn authorization)."""

    cpu_limit: int
    user_limit: int
    policy_limit: int
    legacy_workers: int
    legacy_ram_only: bool
    reason: str
    eligible: bool


def _ineligible(reason: str) -> PairRampLimits:
    return PairRampLimits(
        cpu_limit=0,
        user_limit=0,
        policy_limit=0,
        legacy_workers=0,
        legacy_ram_only=False,
        reason=reason,
        eligible=False,
    )


def _is_plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _enabled_plan_above_quotient_ok(
    plan, *, plan_workers, quotient, worker_budget_bytes,
    auto, expected_plan_requested,
) -> bool:
    """Credible selected-plan evidence allowing an enabled k > q.

    Mirrors the real ``gauge_pairs_adaptive_plan`` v1 enabled payload:
    per-frame reservations are the truthful bound, so the conservative
    ``budget // footprint`` quotient may be lower than the plan workers.
    Only the top ``k`` reservations coexist, so the aggregate of the top
    ``k`` (and the reference peak) must fit the worker budget, while the
    sum of ALL reservations is a summary and may exceed it. The plan must
    also carry the v1 identity dict (schema and ``frame_count``), and
    ``k`` must be strictly below the task/reservation count because the
    planner uses ``max_k = min(requested, len(ordered) - 1)``. Any
    missing/contradictory field is rejected (never authorise > q).
    """
    if plan.get("schema") != _PLAN_SCHEMA:
        return False
    if "fallback_reason" not in plan or plan.get("fallback_reason") is not None:
        return False
    conservative = plan.get("conservative_workers")
    requested = plan.get("requested_workers")
    if not (
        _is_plain_int(conservative)
        and _is_plain_int(requested)
        and conservative <= quotient
        and conservative < plan_workers <= requested
    ):
        return False
    if plan.get("budget_bytes") != worker_budget_bytes:
        return False
    if auto and requested != expected_plan_requested:
        return False
    aggregate = plan.get("reservation_aggregate_bytes")
    reference = plan.get("reference_peak_bytes")
    peak = plan.get("peak_bytes")
    if (
        not _is_plain_int(aggregate)
        or aggregate <= 0
        or aggregate > worker_budget_bytes
    ):
        return False
    if (
        not _is_plain_int(reference)
        or reference <= 0
        or reference > worker_budget_bytes
    ):
        return False
    if (
        not _is_plain_int(peak)
        or peak != max(reference, aggregate)
        or peak > worker_budget_bytes
    ):
        return False
    identity = plan.get("identity")
    if type(identity) is not dict:
        return False
    if identity.get("schema") != _IDENTITY_SCHEMA:
        return False
    identity_frames = identity.get("frame_count")
    reservations = plan.get("reservations")
    task_count = plan.get("task_count")
    frame_ids = plan.get("frame_ids")
    if type(reservations) is not dict or not reservations:
        return False
    if not _is_plain_int(task_count) or task_count != len(reservations):
        return False
    if not _is_plain_int(identity_frames) or identity_frames != task_count:
        return False
    if not isinstance(frame_ids, (list, tuple)):
        return False
    if len(frame_ids) != len(reservations):
        return False
    if any(not isinstance(key, str) for key in reservations):
        return False
    if any(not isinstance(fid, str) for fid in frame_ids):
        return False
    if set(frame_ids) != set(reservations.keys()):
        return False
    values = []
    for value in reservations.values():
        if not _is_plain_int(value) or value <= 0:
            return False
        values.append(value)
    # The planner caps k at len(ordered) - 1, so k must be strictly below
    # the reservation count.
    if len(values) <= plan_workers:
        return False
    top = sorted(values, reverse=True)[:plan_workers]
    if sum(top) != aggregate:
        return False
    advertised_min = plan.get("reservation_min_bytes")
    advertised_max = plan.get("reservation_max_bytes")
    advertised_all = plan.get("all_reservations_aggregate_bytes")
    if (
        not _is_plain_int(advertised_min)
        or advertised_min <= 0
        or advertised_min != min(values)
    ):
        return False
    if (
        not _is_plain_int(advertised_max)
        or advertised_max <= 0
        or advertised_max != max(values)
    ):
        return False
    if (
        not _is_plain_int(advertised_all)
        or advertised_all <= 0
        or advertised_all != sum(values)
    ):
        return False
    return True


def resolve_pair_ramp_limits(
    *,
    requested_workers,
    accessible_cpu_slots,
    worker_budget_bytes,
    footprint_bytes,
    bundle_workers,
    effective_workers,
    gauge_pairs_plan,
    active_scheduler,
    credit_applied,
    credit_open,
) -> PairRampLimits:
    """Return auditable P2 limits from select-bundle provenance facts.

    See the module docstring for the full contract and caller qualification
    requirements. Failures never raise: they return an ineligible result
    with zero limits and an explicit reason.
    """
    if not isinstance(active_scheduler, bool):
        return _ineligible("malformed_flag:active_scheduler")
    if not isinstance(credit_applied, bool):
        return _ineligible("malformed_flag:credit_applied")
    if not isinstance(credit_open, bool):
        return _ineligible("malformed_flag:credit_open")

    auto = requested_workers is None
    if not auto:
        if not _is_plain_int(requested_workers):
            return _ineligible("invalid_requested_workers")
        if requested_workers < 0:
            return _ineligible("invalid_requested_workers")
        if requested_workers <= 1:
            return _ineligible("disabled_user_limit")

    if not _is_plain_int(accessible_cpu_slots) or accessible_cpu_slots < 1:
        return _ineligible("invalid_accessible_cpu_slots")
    cpu_limit = min(
        _HARD_CEILING, max(1, int(accessible_cpu_slots) - _CPU_OS_RESERVE)
    )
    if cpu_limit < 2:
        return _ineligible("cpu_limit_below_two")

    if not _is_plain_int(worker_budget_bytes) or worker_budget_bytes <= 0:
        return _ineligible("invalid_worker_budget")
    if not _is_plain_int(footprint_bytes) or footprint_bytes <= 0:
        return _ineligible("invalid_footprint")

    if not _is_plain_int(bundle_workers) or bundle_workers < 0:
        return _ineligible("invalid_bundle_workers")
    if bundle_workers <= 1:
        return _ineligible("disabled_bundle_workers")
    if not _is_plain_int(effective_workers) or effective_workers < 0:
        return _ineligible("invalid_effective_workers")
    if effective_workers <= 1:
        return _ineligible("disabled_effective_workers")

    quotient = worker_budget_bytes // footprint_bytes

    if credit_applied:
        return _ineligible("gauge_credit_applied")
    if credit_open:
        return _ineligible("gauge_credit_open")

    user_limit = (
        _HARD_CEILING if auto else min(_HARD_CEILING, int(requested_workers))
    )
    policy_limit = _HARD_CEILING
    plan_enabled = False
    plan_no_gain_ok = False
    plan_detail = None
    expected_plan_requested = min(
        _HARD_CEILING, int(accessible_cpu_slots) - _CPU_OS_RESERVE
    )

    plan = gauge_pairs_plan
    if active_scheduler:
        if type(plan) is not dict:
            return _ineligible(
                "active_plan_missing" if plan is None else "malformed_active_plan"
            )
        if "enabled" not in plan or not isinstance(plan["enabled"], bool):
            return _ineligible("malformed_enabled_flag")
        plan_enabled = plan["enabled"]
        if plan_enabled:
            for key in (
                "workers", "requested_workers", "conservative_workers",
                "budget_bytes",
            ):
                value = plan.get(key)
                if not _is_plain_int(value) or value <= 0:
                    return _ineligible("malformed_enabled_plan")
            plan_workers = plan["workers"]
            if plan_workers == 1:
                return _ineligible("enabled_plan_below_two")
            if plan["budget_bytes"] != worker_budget_bytes:
                return _ineligible("enabled_plan_budget_mismatch")
            if plan_workers != bundle_workers:
                return _ineligible("enabled_plan_counts_mismatch")
            if auto and plan["requested_workers"] != expected_plan_requested:
                return _ineligible("enabled_plan_requested_mismatch")
            if (
                plan["conservative_workers"] < 1
                or plan["conservative_workers"] > plan_workers
            ):
                return _ineligible("malformed_enabled_plan")
            # Enabled plans legitimately exceed the conservative quotient
            # (per-frame reservations). Only accept k > q with credible
            # selected-plan evidence; otherwise refuse (never clamp and
            # never authorise above q).
            if plan_workers > quotient and quotient >= 2:
                if not _enabled_plan_above_quotient_ok(
                    plan,
                    plan_workers=plan_workers,
                    quotient=quotient,
                    worker_budget_bytes=worker_budget_bytes,
                    auto=auto,
                    expected_plan_requested=expected_plan_requested,
                ):
                    return _ineligible(
                        "enabled_plan_above_quotient_unproven"
                    )
            # Preserve the enabled plan's workers as a hard policy cap.
            policy_limit = min(_HARD_CEILING, plan_workers)
        else:
            if not isinstance(plan.get("fallback_reason"), str):
                return _ineligible("malformed_active_plan")
            for key in (
                "requested_workers", "budget_bytes", "conservative_workers",
                "workers",
            ):
                value = plan.get(key)
                if not _is_plain_int(value) or value <= 0:
                    return _ineligible("malformed_active_plan")
            if plan["fallback_reason"] != _FALLBACK_NO_GAIN:
                plan_detail = "fallback_reason_not_ram_only"
            elif (
                auto
                and plan["requested_workers"] != expected_plan_requested
            ):
                plan_detail = "plan_requested_mismatch"
            elif plan["budget_bytes"] != worker_budget_bytes:
                plan_detail = "plan_budget_mismatch"
            elif (
                plan["conservative_workers"] != bundle_workers
                or plan["workers"] != bundle_workers
            ):
                plan_detail = "plan_counts_mismatch"
            else:
                plan_no_gain_ok = True
    else:
        if plan is not None:
            return _ineligible("unexpected_plan_inactive")
        plan_no_gain_ok = True

    quotient = worker_budget_bytes // footprint_bytes
    if quotient < 2:
        return _ineligible("worker_budget_below_two")

    if plan_enabled:
        # The per-frame enabled plan already accounts reservations beyond
        # the conservative quotient: preserve min(effective, bundle, k) and
        # never reapply q here.
        historical_count = min(
            effective_workers, bundle_workers, plan["workers"],
        )
    else:
        historical_count = min(
            effective_workers, bundle_workers, quotient,
        )

    counts_equal_under_cpu = (
        effective_workers == bundle_workers == quotient
        and quotient < cpu_limit
    )
    legacy_ram_only = bool(
        auto
        and not plan_enabled
        and plan_no_gain_ok
        and counts_equal_under_cpu
    )

    if legacy_ram_only:
        reason = (
            "legacy_ram_only_no_gain_plan"
            if active_scheduler
            else "legacy_ram_only_inactive_no_plan"
        )
        return PairRampLimits(
            cpu_limit=cpu_limit,
            user_limit=user_limit,
            policy_limit=policy_limit,
            legacy_workers=effective_workers,
            legacy_ram_only=True,
            reason=reason,
            eligible=True,
        )

    if plan_enabled:
        reason = "enabled_plan_cap"
    elif not auto:
        reason = "manual_pin"
    elif not plan_no_gain_ok:
        reason = plan_detail or "plan_provenance_mismatch"
    elif effective_workers != bundle_workers:
        reason = "mismatched_counts"
    elif quotient != bundle_workers:
        reason = "mismatched_budget"
    elif quotient >= cpu_limit:
        reason = "bounded_by_cpu_limit"
    else:
        reason = "not_legacy_ram_only"

    return PairRampLimits(
        cpu_limit=cpu_limit,
        user_limit=user_limit,
        policy_limit=policy_limit,
        legacy_workers=historical_count,
        legacy_ram_only=False,
        reason=reason,
        eligible=True,
    )
