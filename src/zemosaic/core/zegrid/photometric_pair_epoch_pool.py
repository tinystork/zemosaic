"""ZM-550 PERF-ADAPTIVE-P6 — guarded single obtained cached-pair epoch.

Isolated helper that opens ONE drained cached-projection epoch using the
existing P1 memory estimator, P2 ramp planner, P3 pressure decisions, P4
limit provenance and the real :class:`OrderedProjectionPairPool` lifecycle.
It is NOT wired into any driver, is NOT an admission authority of its own
and performs no spawning beyond the real pool's own (guarded) entry.

Caller trust boundary
---------------------
The trusted later caller must supply:

* ``frame_ids``, ``bboxes``, ``canvas``, ``refs`` — metadata of a complete,
  already validated projection cache, snapshotted here through the existing
  ``_validate_projection_metadata`` (at least two frames);
* ``parent_bytes`` and ``ram_budget_bytes`` — exact plain positive ints;
* ``limit_inputs`` — the frozen provenance kwargs of
  :func:`resolve_pair_ramp_limits` (NOT a limits object, NOT a cap override),
  defensively copied with only plain nested plan data;
* ``state`` — the exact previous immutable :class:`RampState`;
* ``remaining_pairs`` — plain int >= 2; ``rates`` — exact tuple (pre-qualified
  comparable count rates or ());
* strict bool ``qualified`` and ``drained`` flags;
* ``anchor`` — the post-drain :class:`PairPressureSample` taken at least one
  second before entry;
* ``live_available_bytes_fn`` — the mandatory live RAM probe.

It computes real P1/P2/P3/P4 decisions with their existing formulas (never
copies them), validates two fresh pressure samples against the same anchor,
and refuses (``yield None``) on any policy refusal or unknown telemetry.
An explicit pressure signal raises :class:`PairPressureBlocked` so a caller
can never mistake it for a harmless absence and fall back immediately.
``MemoryError``, metadata errors and probe exceptions propagate unchanged;
``BaseException`` is never caught.

Errors from the pool (entry, worker, body, shutdown) propagate unchanged and
the opener never retries or replays. No store ownership or cleanup is done.
"""

from __future__ import annotations

import multiprocessing
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

from .photometric_pair_limits import resolve_pair_ramp_limits
from .photometric_pair_pool import (
    OrderedProjectionPairPool,
    _validate_projection_metadata,
)
from .photometric_pair_pressure import (
    PairPressureSample,
    evaluate_pair_pressure,
    sample_pair_pressure,
)
from .photometric_pair_memory import MeasuredEpoch
from .photometric_pair_ramp import RampState, plan_pair_epoch
from .photometric_projection_store import projection_nbytes

__all__ = ["PairPressureBlocked", "open_guarded_pair_pool"]

_LIMIT_INPUT_KEYS = frozenset({
    "requested_workers",
    "accessible_cpu_slots",
    "worker_budget_bytes",
    "footprint_bytes",
    "bundle_workers",
    "effective_workers",
    "gauge_pairs_plan",
    "active_scheduler",
    "credit_applied",
    "credit_open",
})


class PairPressureBlocked(RuntimeError):
    """Explicit host pressure: caller must wait/reassess, not fall back."""


@dataclass(frozen=True)
class _EpochPlanInputs:
    """Private frozen record of validated epoch planning INPUTS (no workers)."""

    state: RampState
    remaining_pairs: int
    rates: tuple
    parent_bytes: int
    ram_budget_bytes: int
    live_available_bytes: int
    commit_available_bytes: int
    pressure: bool
    cpu_limit: int
    user_limit: int
    policy_limit: int
    legacy_workers: int
    legacy_ram_only: bool
    parent_daemon: bool
    qualified: bool
    drained: bool
    width: int
    timestamps: tuple
    allow_single_step: bool
    measured_epoch: Optional[MeasuredEpoch] = None


def _is_plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value, name: str) -> int:
    if not _is_plain_int(value) or value <= 0:
        raise ValueError(
            f"{name} must be a strict plain positive int, got {value!r}"
        )
    return int(value)


def _strict_bool(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a strict bool, got {value!r}")
    return value


def _freeze_plan(value):
    """Defensive plain-data copy of a nested plan (no arbitrary objects)."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)):
        return value
    if type(value) is dict:
        copied = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError(
                    f"plan dict keys must be plain strings, got {key!r}"
                )
            copied[key] = _freeze_plan(item)
        return copied
    if type(value) is list:
        return [_freeze_plan(item) for item in value]
    if type(value) is tuple:
        return tuple(_freeze_plan(item) for item in value)
    raise ValueError(
        f"plan contains a non-plain value of type {type(value).__name__}"
    )


def _freeze_limit_inputs(limit_inputs) -> dict:
    if type(limit_inputs) is not dict:
        raise ValueError(
            "limit_inputs must be a plain dict of provenance kwargs, got "
            f"{type(limit_inputs).__name__}"
        )
    keys = set(limit_inputs.keys())
    for key in keys:
        if type(key) is not str:
            raise ValueError(
                f"limit_inputs keys must be plain strings, got {key!r}"
            )
    if keys != _LIMIT_INPUT_KEYS:
        missing = sorted(_LIMIT_INPUT_KEYS - keys)
        extra = sorted(keys - _LIMIT_INPUT_KEYS)
        raise ValueError(
            "limit_inputs requires exactly the resolve_pair_ramp_limits "
            f"kwargs; missing={missing!r}, extra={extra!r}"
        )
    copied = dict(limit_inputs)
    copied["gauge_pairs_plan"] = _freeze_plan(
        copied.get("gauge_pairs_plan")
    )
    return copied


def _daemon_parent() -> bool:
    return bool(multiprocessing.current_process().daemon)


def _geometry_facts(ids, bboxes):
    frame_count = len(ids)
    max_bbox_px = max(projection_nbytes(b) // 13 for b in bboxes)
    return frame_count, int(max_bbox_px)


class _GuardedProjectionPairPool(OrderedProjectionPairPool):
    """Private subclass overriding ONLY ``_admit_cached_inputs``.

    Inherits the unchanged ``__init__``, scheduling, worker bootstrap and
    shutdown. The private record contains planning INPUTS, never raw worker
    counts or a proposal: the admission is recomputed from the constructor-
    validated metadata and the frozen inputs.
    """

    def _admit_cached_inputs(self, admission_inputs) -> int:
        if type(admission_inputs) is not _EpochPlanInputs:
            raise ValueError(
                "admission_inputs must be a private _EpochPlanInputs record"
            )
        record = admission_inputs
        frame_count, max_bbox_px = _geometry_facts(self._ids, self._bboxes)
        memory_inputs = {
            "max_bbox_px": max_bbox_px,
            "frame_count": frame_count,
            "parent_bytes": record.parent_bytes,
            "ram_budget_bytes": record.ram_budget_bytes,
            "live_available_bytes": record.live_available_bytes,
        }
        decision = plan_pair_epoch(
            state=record.state,
            memory_inputs=memory_inputs,
            cpu_limit=record.cpu_limit,
            user_limit=record.user_limit,
            policy_limit=record.policy_limit,
            remaining_pairs=record.remaining_pairs,
            legacy_workers=record.legacy_workers,
            legacy_ram_only=record.legacy_ram_only,
            parent_daemon=record.parent_daemon,
            qualified=record.qualified,
            drained=record.drained,
            commit_available_bytes=record.commit_available_bytes,
            pressure=record.pressure,
            rates=record.rates,
            width=record.width,
            timestamps=record.timestamps,
            allow_single_step=record.allow_single_step,
            measured_epoch=record.measured_epoch,
        )
        self._admission = decision
        if decision.state.workers < 2:
            raise ValueError(
                "guarded pair epoch admission refused: "
                f"reason={decision.reason!r}, "
                f"workers={decision.state.workers}"
            )
        return decision.state.workers


def _evaluate_both(anchor, sample1, sample2, now_ns):
    """Evaluate both samples with ONE common now_ns; True wins over None."""
    decision1 = evaluate_pair_pressure(
        anchor, sample1, now_ns=now_ns,
    )
    decision2 = evaluate_pair_pressure(
        anchor, sample2, now_ns=now_ns,
    )
    if decision1.pressure is True or decision2.pressure is True:
        reason = (
            decision1.reason if decision1.pressure is True
            else decision2.reason
        )
        raise PairPressureBlocked(
            f"host pressure signaled (reason={reason!r})"
        )
    if decision1.pressure is None or decision2.pressure is None:
        return None
    if decision1.pressure is not False or decision2.pressure is not False:
        return None
    return decision1, decision2


def _checked_now_ns():
    """Read one checkpoint timestamp; invalid clocks fail closed (None)."""
    now = time.monotonic_ns()
    if not _is_plain_int(now) or now < 0:
        return None
    return int(now)


def _totals_ok(anchor, sample1, sample2):
    total_phys = anchor.total_phys_bytes
    total_commit = anchor.total_commit_bytes
    for sample in (sample1, sample2):
        if (
            sample.total_phys_bytes != total_phys
            or sample.total_commit_bytes != total_commit
        ):
            return False
    # Ordered, non-overlapping samples (anchor -> sample1 -> sample2).
    if anchor.end_monotonic_ns > sample1.start_monotonic_ns:
        return False
    if sample1.end_monotonic_ns > sample2.start_monotonic_ns:
        return False
    return True


def _plan_refusal_code(decision, *, final: bool) -> str:
    """Map a plan refusal decision to a fixed reason token.

    For ``reason == 'ceiling_below_two'`` inspects cold ``plan_slots`` (or
    ``measured_slots`` if present), ``live_slots`` and ``commit_slots``; the
    first plain-int field below 2 wins with priority measured/cold-plan,
    then live, then commit. No cap values or external data are formatted.
    Pressure/unknown map to fixed pressure tokens. Any other reason keeps the
    generic ``first_plan_refused`` / ``final_plan_refused``.
    """
    prefix = "final_" if final else "first_"
    reason = decision.reason
    if reason == "ceiling_below_two":
        measured = getattr(decision, "measured_slots", None)
        if measured is not None:
            if type(measured) is int and measured < 2:
                return prefix + "measured_budget"
        plan_slots = getattr(decision, "plan_slots", None)
        if type(plan_slots) is int and plan_slots < 2:
            return prefix + "plan_budget"
        live_slots = getattr(decision, "live_slots", None)
        if type(live_slots) is int and live_slots < 2:
            return prefix + "live_budget"
        commit_slots = getattr(decision, "commit_slots", None)
        if type(commit_slots) is int and commit_slots < 2:
            return prefix + "commit_budget"
        return prefix + "plan_refused"
    if reason == "pressure":
        return prefix + "plan_pressure"
    if reason == "pressure_unknown":
        return prefix + "plan_pressure_unknown"
    return prefix + "plan_refused"


@contextmanager
def open_guarded_pair_pool(
    *,
    frame_ids,
    bboxes,
    canvas,
    refs,
    parent_bytes,
    ram_budget_bytes,
    limit_inputs,
    state,
    remaining_pairs,
    rates,
    qualified,
    drained,
    anchor,
    live_available_bytes_fn,
    width=0,
    timestamps=(),
    allow_single_step: bool = False,
    measured_epoch=None,
    _refusal_codes=None,
):
    """Open ONE guarded cached-projection epoch; yield (pool, decision) or None."""
    # ---- Structural validation (raises; no samples, no executor). ----
    ids, checked_bboxes, checked_refs = _validate_projection_metadata(
        frame_ids, bboxes, canvas, refs,
    )
    if len(ids) < 2:
        raise ValueError(
            f"guarded pair epoch requires at least two frames, got {len(ids)}"
        )
    parent_bytes = _positive_int(parent_bytes, "parent_bytes")
    ram_budget_bytes = _positive_int(ram_budget_bytes, "ram_budget_bytes")
    if parent_bytes > ram_budget_bytes:
        raise MemoryError(
            f"parent_bytes {parent_bytes} exceeds ram_budget_bytes "
            f"{ram_budget_bytes}"
        )
    if not _is_plain_int(remaining_pairs) or remaining_pairs < 2:
        raise ValueError(
            f"remaining_pairs must be a strict plain int >= 2, got "
            f"{remaining_pairs!r}"
        )
    remaining_pairs = int(remaining_pairs)
    qualified = _strict_bool(qualified, "qualified")
    drained = _strict_bool(drained, "drained")
    if type(state) is not RampState:
        raise ValueError(
            f"state must be an exact RampState, got {type(state).__name__}"
        )
    if type(rates) is not tuple:
        raise ValueError(
            f"rates must be an exact tuple, got {type(rates).__name__}"
        )
    if not _is_plain_int(width) or int(width) < 0:
        raise ValueError(
            f"width must be a strict plain int >= 0, got {width!r}"
        )
    width = int(width)
    if type(timestamps) is not tuple:
        raise ValueError(
            f"timestamps must be an exact tuple, got {type(timestamps).__name__}"
        )
    if type(anchor) is not PairPressureSample:
        raise ValueError(
            "anchor must be a PairPressureSample, got "
            f"{type(anchor).__name__}"
        )
    if not callable(live_available_bytes_fn):
        raise ValueError("live_available_bytes_fn must be callable")
    allow_single_step = _strict_bool(allow_single_step, "allow_single_step")
    if measured_epoch is not None and not isinstance(measured_epoch, MeasuredEpoch):
        raise ValueError(
            f"measured_epoch must be None or a MeasuredEpoch, got "
            f"{type(measured_epoch).__name__}"
        )
    frozen_limits = _freeze_limit_inputs(limit_inputs)

    # ---- Policy refusals before samples/executor. ----
    daemon = _daemon_parent()
    if daemon:
        if type(_refusal_codes) is list:
            _refusal_codes.append('guarded_daemon')
        yield None
        return
    if not qualified:
        if type(_refusal_codes) is list:
            _refusal_codes.append('not_qualified')
        yield None
        return
    if not drained:
        if type(_refusal_codes) is list:
            _refusal_codes.append('not_drained')
        yield None
        return
    limits = resolve_pair_ramp_limits(**frozen_limits)
    if not limits.eligible:
        if type(_refusal_codes) is list:
            _refusal_codes.append('guarded_limits')
        yield None
        return

    frame_count, max_bbox_px = _geometry_facts(ids, checked_bboxes)

    # ---- Two fresh pressure samples against the same post-drain anchor. ----
    sample1 = sample_pair_pressure(
        live_available_bytes_fn=live_available_bytes_fn,
    )
    sample2 = sample_pair_pressure(
        live_available_bytes_fn=live_available_bytes_fn,
    )
    now1 = _checked_now_ns()
    if now1 is None:
        if type(_refusal_codes) is list:
            _refusal_codes.append('first_clock')
        yield None
        return
    pressure = _evaluate_both(anchor, sample1, sample2, now1)
    if pressure is None:
        if type(_refusal_codes) is list:
            _refusal_codes.append('first_pressure_unknown')
        yield None
        return
    if not _totals_ok(anchor, sample1, sample2):
        if type(_refusal_codes) is list:
            _refusal_codes.append('first_totals')
        yield None
        return

    # ---- P2 with the first sample, then with both minima (no growth). ----
    memory_first = {
        "max_bbox_px": max_bbox_px,
        "frame_count": frame_count,
        "parent_bytes": parent_bytes,
        "ram_budget_bytes": ram_budget_bytes,
        "live_available_bytes": int(sample1.live_available_bytes),
    }
    first = plan_pair_epoch(
        state=state,
        memory_inputs=memory_first,
        cpu_limit=limits.cpu_limit,
        user_limit=limits.user_limit,
        policy_limit=limits.policy_limit,
        remaining_pairs=remaining_pairs,
        legacy_workers=limits.legacy_workers,
        legacy_ram_only=limits.legacy_ram_only,
        parent_daemon=daemon,
        qualified=qualified,
        drained=drained,
        commit_available_bytes=int(sample1.commit_available_bytes),
        pressure=False,
        rates=rates,
        width=width,
        timestamps=timestamps,
        allow_single_step=allow_single_step,
        measured_epoch=measured_epoch,
    )
    if first.state.workers < 2:
        if type(_refusal_codes) is list:
            _refusal_codes.append(_plan_refusal_code(first, final=False))
        yield None
        return

    live_min = min(
        int(sample1.live_available_bytes), int(sample2.live_available_bytes),
    )
    commit_min = min(
        int(sample1.commit_available_bytes),
        int(sample2.commit_available_bytes),
    )
    memory_final = dict(memory_first)
    memory_final["live_available_bytes"] = live_min
    policy_limit = limits.policy_limit
    final = plan_pair_epoch(
        state=state,
        memory_inputs=memory_final,
        cpu_limit=limits.cpu_limit,
        user_limit=limits.user_limit,
        policy_limit=policy_limit,
        remaining_pairs=remaining_pairs,
        legacy_workers=limits.legacy_workers,
        legacy_ram_only=limits.legacy_ram_only,
        parent_daemon=daemon,
        qualified=qualified,
        drained=drained,
        commit_available_bytes=commit_min,
        pressure=False,
        rates=rates,
        width=width,
        timestamps=timestamps,
        allow_single_step=allow_single_step,
        measured_epoch=measured_epoch,
    )
    if final.state.workers > first.state.workers:
        # Honor BOTH ceilings: a lower first decision (e.g. rollback to 8)
        # must not be overturned by a later shrink to 9. Recompute with the
        # stricter effective policy cap = first workers; the original
        # policy_limit is never widened elsewhere.
        policy_limit = min(limits.policy_limit, first.state.workers)
        final = plan_pair_epoch(
            state=state,
            memory_inputs=memory_final,
            cpu_limit=limits.cpu_limit,
            user_limit=limits.user_limit,
            policy_limit=policy_limit,
            remaining_pairs=remaining_pairs,
            legacy_workers=limits.legacy_workers,
            legacy_ram_only=limits.legacy_ram_only,
            parent_daemon=daemon,
            qualified=qualified,
            drained=drained,
            commit_available_bytes=commit_min,
            pressure=False,
            rates=rates,
            width=width,
            timestamps=timestamps,
            allow_single_step=allow_single_step,
            measured_epoch=measured_epoch,
        )
    if final.state.workers < 2:
        if type(_refusal_codes) is list:
            _refusal_codes.append(_plan_refusal_code(final, final=True))
        yield None
        return
    if final.state.workers > first.state.workers:
        raise RuntimeError(
            "guarded final plan grew beyond the first plan: "
            f"first={first.state.workers}, final={final.state.workers}"
        )

    record = _EpochPlanInputs(
        state=state,
        remaining_pairs=remaining_pairs,
        rates=rates,
        parent_bytes=parent_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes=live_min,
        commit_available_bytes=commit_min,
        pressure=False,
        cpu_limit=limits.cpu_limit,
        user_limit=limits.user_limit,
        policy_limit=policy_limit,
        legacy_workers=limits.legacy_workers,
        legacy_ram_only=limits.legacy_ram_only,
        parent_daemon=daemon,
        qualified=True,
        drained=True,
        width=width,
        timestamps=timestamps,
        allow_single_step=allow_single_step,
        measured_epoch=measured_epoch,
    )

    pool = _GuardedProjectionPairPool(
        ids, checked_bboxes, canvas, checked_refs, admission_inputs=record,
    )
    if pool._admission != final or pool._workers != final.state.workers:
        raise RuntimeError(
            "guarded pool admission does not match the external final "
            f"decision: expected {final!r}, got {pool._admission!r} "
            f"workers={pool._workers!r}"
        )

    # ---- Revalidate freshness/pressure and daemon immediately before entry. ----
    now2 = _checked_now_ns()
    if now2 is None:
        if type(_refusal_codes) is list:
            _refusal_codes.append('recheck_clock')
        yield None
        return
    if now2 < now1:
        if type(_refusal_codes) is list:
            _refusal_codes.append('recheck_clock')
        yield None
        return
    pressure_again = _evaluate_both(anchor, sample1, sample2, now2)
    if pressure_again is None:
        if type(_refusal_codes) is list:
            _refusal_codes.append('recheck_pressure_unknown')
        yield None
        return
    if not _totals_ok(anchor, sample1, sample2):
        if type(_refusal_codes) is list:
            _refusal_codes.append('recheck_totals')
        yield None
        return
    if _daemon_parent():
        if type(_refusal_codes) is list:
            _refusal_codes.append('recheck_daemon')
        yield None
        return

    with pool:
        yield pool, final
