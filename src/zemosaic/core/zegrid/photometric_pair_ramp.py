"""ZM-550 PERF-ADAPTIVE-P2 — deterministic cached-pair epoch ramp planner.

Pure, side-effect-free decision function for the *cached-pair* stage only.
It compares stable throughput windows and proposes the next worker count
for an epoch that starts only AFTER the previous executor has been fully
drained and exited. It never resizes an active pool, never spawns, performs
no OS calls, reads no clock and keeps no global state.

Caller contract
---------------
* ``state`` is the decision state returned for the previous epoch.
  ``RampState()`` (workers = 0, baseline_rate = None, locked = False) is
  the ONLY valid initial / idle state. Any other state must have
  ``workers >= 2``.
* A returned ``workers`` of 0 means "no adaptive pool". The caller then
  re-evaluates the unchanged legacy path (including a serial path where
  appropriate). A 0 result must never be used to recreate or resize an
  already active pool; only the previous epoch's ``state`` authorises an
  adaptive epoch, and only after full drain and exit.
* ``memory_inputs`` is the keyword dict for
  :func:`~zemosaic.core.zegrid.photometric_pair_memory.estimate_cached_pair_memory`
  built from a fresh post-shutdown snapshot. Geometry errors propagate as
  ``ValueError``; absent/invalid budgets or live bytes, parent > budget and
  invalid commit bytes fail closed with ``MemoryError``. A ``MemoryError``
  is never converted into a spawn proposal.
* ``qualified`` confirms (strict bool) a complete validated projection
  cache, the fast kernel, the supported domain and fresh coherent
  telemetry. ``drained`` confirms the previous executor has fully exited.
  ``parent_daemon`` marks a daemon parent. ``legacy_ram_only`` marks the
  historical RAM-only setting. All four are strict bools.
* ``cpu_limit``, ``user_limit``, ``policy_limit`` are plain positive
  integers already net of the CPU reserve; ``user_limit`` and
  ``policy_limit`` are explicit resolved hard caps (enabled gauge plan and
  credit included upstream; unknown values are never treated as "auto").
  ``legacy_workers`` is the historical RAM-restricted request, not an
  explicit user cap; it is ignored as a cap only when ``legacy_ram_only``
  is exactly True and ``qualified``. A zero hard limit or
  ``legacy_workers <= 1`` refuses instead of resurrecting a disabled
  setting. Negative or non-integer hard inputs raise ``ValueError``.
* ``commit_available_bytes`` is the commit headroom for this epoch;
  ``commit_slots`` is purely a ceiling and is never added to physical RAM.
  Observed RSS is never used to loosen a cap.
* ``pressure`` is True, False or None (unknown). True or None refuses an
  adaptive pool; pressure is never skipped for a hold or a lock. With
  pressure True the caller must wait/reassess before ANY fallback pool or
  restart. ``drained`` False means the previous executor is still resident:
  no adaptive pool and no other pool may be started. A returned state is a
  diagnostic state, never a spawn authorisation.
* ``rates`` are pairs/second over two consecutive equal-work windows from
  the caller (startup and drain excluded, sample length enforced by the
  caller). Only exactly two positive finite non-bool numeric rates are
  accepted for a growth decision.

The result is a proposal with explicit reasons. It is NOT an execution
authorisation: actual spawning, resource rechecks and cap enforcement stay
with the caller.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Mapping, Optional

import numpy as np

from .photometric_pair_memory import (
    MeasuredEpoch,
    estimate_cached_pair_memory,
    measured_trial_ceiling,
)

__all__ = ["RampState", "PairRampDecision", "plan_pair_epoch"]

_HARD_WORKER_CEILING = 14
_COLD_START_WORKERS = 8
_STEP = 2
_MIN_PAIRS_PER_WORKER = 32
_MAX_UNSTABLE_RETRIES = 1

_REQUIRED_MEMORY_INPUTS = (
    "max_bbox_px",
    "frame_count",
    "parent_bytes",
    "ram_budget_bytes",
    "live_available_bytes",
)


@dataclass(frozen=True)
class RampState:
    """Immutable adaptive-pair ramp state between epochs.

    ``workers`` is the worker count of the previous epoch (0 only for the
    default idle state, otherwise >= 2). ``baseline_rate`` is the stable
    min-rate of the stage before the pending trial (None when no trial is
    pending). ``locked`` means the ramp never regrows from this state.
    ``trial_step`` is the last growth step actually taken (1 or 2); it is
    preserved across an unstable retry and subtracted on rollback so a
    single-worker trial rolls back exactly one worker.
    """

    workers: int = 0
    baseline_rate: Optional[float] = None
    locked: bool = False
    unstable_retries: int = 0
    trial_step: int = 2


@dataclass(frozen=True)
class PairRampDecision:
    """Immutable epoch proposal and diagnostics (memory ceilings only)."""

    state: RampState
    reason: str
    ceiling: int
    plan_slots: int
    live_slots: int
    commit_slots: int
    rates: tuple = field(default=(), compare=False)
    rate_ratio: Optional[float] = field(default=None, compare=False)
    rate_delta_pct: Optional[float] = field(default=None, compare=False)
    width: int = field(default=0, compare=False)
    timestamps: tuple = field(default=(), compare=False)
    measured_slots: Optional[int] = field(default=None, compare=False)


def _as_plain_int(value, name: str, *, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a plain integer, got {value!r}")
    if isinstance(value, int):
        result = int(value)
    elif isinstance(value, np.integer) and value.dtype.kind in ("i", "u"):
        result = int(value)
    else:
        raise ValueError(f"{name} must be a plain integer, got {value!r}")
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result!r}")
    return result


def _commit_budget(value, name: str) -> int:
    if isinstance(value, bool):
        raise MemoryError(f"{name} must be a plain positive integer, got {value!r}")
    if isinstance(value, int):
        result = int(value)
    elif isinstance(value, np.integer) and value.dtype.kind in ("i", "u"):
        result = int(value)
    else:
        raise MemoryError(f"{name} must be a plain positive integer, got {value!r}")
    if result <= 0:
        raise MemoryError(f"{name} must be > 0, got {result!r}")
    return result


def _strict_bool(value, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a strict bool, got {value!r}")
    return value


def _rate_float(value):
    """Return a positive finite float for genuine numeric rates, else None.

    Rejects booleans and NumPy temporal scalars (``np.timedelta64``,
    ``np.datetime64``, which otherwise subclass ``np.integer``/``Real``)
    before any ``float()`` conversion. Genuine NumPy int/float scalars and
    Python numbers are accepted.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (np.timedelta64, np.datetime64)):
        return None
    if isinstance(value, np.generic):
        if value.dtype.kind not in ("i", "u", "f"):
            return None
        try:
            v = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    elif isinstance(value, numbers.Real):
        try:
            v = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        return None
    if not math.isfinite(v) or v <= 0.0:
        return None
    return v


def _rate_pair(rates):
    """Return the two positive finite rates in original order, else None."""
    if rates is None or isinstance(
        rates, (str, bytes, bytearray, memoryview, Mapping, set, frozenset)
    ):
        return None
    try:
        iterator = iter(rates)
    except TypeError:
        return None
    items = []
    try:
        for item in iterator:
            items.append(item)
            if len(items) > 2:
                return None
    except Exception:
        return None
    if len(items) != 2:
        return None
    values = []
    for value in items:
        f = _rate_float(value)
        if f is None:
            return None
        values.append(f)
    return (values[0], values[1])


def _validate_state(state):
    if not isinstance(state, RampState):
        raise ValueError(f"state must be a RampState, got {state!r}")
    workers = _as_plain_int(state.workers, "state.workers", minimum=0)
    if not isinstance(state.locked, bool):
        raise ValueError(f"state.locked must be a strict bool, got {state.locked!r}")
    unstable_retries = _as_plain_int(
        state.unstable_retries, "state.unstable_retries", minimum=0,
    )
    trial_step = state.trial_step
    if type(trial_step) is not int or trial_step not in (1, 2):
        raise ValueError(
            f"state.trial_step must be 1 or 2, got {trial_step!r}"
        )
    baseline = state.baseline_rate
    if baseline is not None:
        baseline_f = _rate_float(baseline)
        if baseline_f is None:
            raise ValueError(
                f"state.baseline_rate must be a positive finite number or None, "
                f"got {baseline!r}"
            )
        baseline = baseline_f
    if workers == 0:
        if (
            baseline is not None or state.locked
            or unstable_retries != 0 or trial_step != 2
        ):
            raise ValueError(
                "workers=0 is only valid for the default RampState() "
                "(baseline_rate=None, locked=False, unstable_retries=0, "
                "trial_step=2)"
            )
    elif workers == 1:
        raise ValueError("adaptive state requires workers == 0 or workers >= 2")
    return workers, baseline, state.locked, unstable_retries, trial_step


def _stable_min_rate(rates):
    """Return the stable min rate, or a reason string when not usable."""
    if rates is None or isinstance(
        rates, (str, bytes, bytearray, memoryview, Mapping, set, frozenset)
    ):
        return "hold_invalid_rates"
    try:
        iterator = iter(rates)
    except TypeError:
        return "hold_invalid_rates"
    items = []
    try:
        for item in iterator:
            items.append(item)
            if len(items) > 2:
                # Bound the consumption: a longer iterable is invalid.
                return "hold_invalid_rates"
    except Exception:
        return "hold_invalid_rates"
    if len(items) != 2:
        return "hold_invalid_rates"
    values = []
    for value in items:
        f = _rate_float(value)
        if f is None:
            return "hold_invalid_rates"
        values.append(f)
    low, high = values
    if low > high:
        low, high = high, low
    # Exact decimal round-trip comparison: high/low > 1.10 (inclusive 10%).
    if 10 * Fraction(str(high)) > 11 * Fraction(str(low)):
        return "hold_unstable_rates"
    return low


def plan_pair_epoch(
    *,
    state,
    memory_inputs,
    cpu_limit,
    user_limit,
    policy_limit,
    remaining_pairs,
    legacy_workers,
    legacy_ram_only,
    parent_daemon,
    qualified,
    drained,
    commit_available_bytes,
    pressure,
    rates=(),
    width=0,
    timestamps=(),
    allow_single_step: bool = False,
    measured_epoch=None,
) -> PairRampDecision:
    """Return the deterministic epoch proposal for the cached-pair stage.

    See the module docstring for the full caller contract. Inputs are
    validated in a fixed order: state, flags, hard limits, memory estimate
    (which propagates ``ValueError``/``MemoryError``), commit bytes, then
    refusal rules, the resource ceiling and finally throughput logic.
    """
    workers, baseline, locked, unstable_retries, trial_step = _validate_state(state)
    qualified = _strict_bool(qualified, "qualified")
    drained = _strict_bool(drained, "drained")
    legacy_ram_only = _strict_bool(legacy_ram_only, "legacy_ram_only")
    parent_daemon = _strict_bool(parent_daemon, "parent_daemon")
    if pressure is not None:
        pressure = _strict_bool(pressure, "pressure")

    cpu_limit = _as_plain_int(cpu_limit, "cpu_limit", minimum=0)
    user_limit = _as_plain_int(user_limit, "user_limit", minimum=0)
    policy_limit = _as_plain_int(policy_limit, "policy_limit", minimum=0)
    remaining_pairs = _as_plain_int(remaining_pairs, "remaining_pairs", minimum=0)
    legacy_workers = _as_plain_int(legacy_workers, "legacy_workers", minimum=0)
    width = _as_plain_int(width, "width", minimum=0)
    if type(timestamps) is not tuple:
        raise ValueError(
            f"timestamps must be an exact tuple, got {type(timestamps).__name__}"
        )
    if timestamps != ():
        if len(timestamps) != 3 or any(
            isinstance(t, bool) or not isinstance(t, int) for t in timestamps
        ):
            raise ValueError(
                "timestamps must be () or exactly 3 plain increasing ints, "
                f"got {timestamps!r}"
            )
        t1, t2, t3 = (int(t) for t in timestamps)
        if not (t1 < t2 < t3):
            raise ValueError(
                "timestamps must be strictly increasing, "
                f"got {timestamps!r}"
            )
    allow_single_step = _strict_bool(allow_single_step, "allow_single_step")

    if not isinstance(memory_inputs, Mapping):
        raise ValueError(
            f"memory_inputs must be a mapping of estimator kwargs, "
            f"got {type(memory_inputs).__name__}"
        )
    kwargs = dict(memory_inputs)
    missing = [k for k in _REQUIRED_MEMORY_INPUTS if k not in kwargs]
    if missing:
        raise MemoryError(
            "memory_inputs missing required measurement(s): " + ", ".join(missing)
        )
    memory = estimate_cached_pair_memory(**kwargs)
    commit_available_bytes = _commit_budget(
        commit_available_bytes, "commit_available_bytes"
    )
    commit_slots = max(
        0, (commit_available_bytes - memory.reserve_bytes) // memory.step_bytes
    )

    legacy_cap = None
    if not (legacy_ram_only and qualified):
        legacy_cap = legacy_workers
    effective_plan_slots = memory.plan_slots
    measured_slots = None
    if (
        type(measured_epoch) is MeasuredEpoch
        and type(measured_epoch.workers) is int
        and measured_epoch.workers == workers >= 2
        and legacy_ram_only
        and qualified
        and drained
        and pressure is False
        and not parent_daemon
        and memory.plan_slots >= 2
    ):
        measured_result = measured_trial_ceiling(
            memory=memory,
            workers=measured_epoch.workers,
            total_phys_bytes=measured_epoch.total_phys_bytes,
            anchor_live=measured_epoch.anchor_live,
            anchor_commit=measured_epoch.anchor_commit,
            min_live=measured_epoch.min_live,
            min_commit=measured_epoch.min_commit,
            healthy_samples=measured_epoch.healthy_samples,
            complete=measured_epoch.complete,
            require_fit=True,
        )
        if measured_result is not None:
            effective_plan_slots = measured_result
            measured_slots = measured_result
    ceiling_parts = [
        _HARD_WORKER_CEILING,
        cpu_limit,
        user_limit,
        policy_limit,
        remaining_pairs,
        effective_plan_slots,
        memory.live_slots,
        commit_slots,
    ]
    if legacy_cap is not None:
        ceiling_parts.append(legacy_cap)
    ceiling = min(ceiling_parts)

    pair = _rate_pair(rates)
    if pair is None:
        rates_recorded = ()
        rate_ratio = None
        rate_delta_pct = None
    else:
        rates_recorded = pair
        low = min(pair)
        high = max(pair)
        rate_ratio = high / low
        rate_delta_pct = ((high - low) / low) * 100.0

    def _decide(state_out, reason):
        return PairRampDecision(
            state=state_out,
            reason=reason,
            ceiling=ceiling,
            plan_slots=memory.plan_slots,
            live_slots=memory.live_slots,
            commit_slots=commit_slots,
            rates=rates_recorded,
            rate_ratio=rate_ratio,
            rate_delta_pct=rate_delta_pct,
            width=width,
            timestamps=timestamps,
            measured_slots=measured_slots,
        )

    def _refuse(reason):
        return PairRampDecision(
            state=RampState(),
            reason=reason,
            ceiling=ceiling,
            plan_slots=memory.plan_slots,
            live_slots=memory.live_slots,
            commit_slots=commit_slots,
            rates=rates_recorded,
            rate_ratio=rate_ratio,
            rate_delta_pct=rate_delta_pct,
            width=width,
            timestamps=timestamps,
            measured_slots=None,
        )

    # Global refusal rules: never bypassed by a hold or a lock.
    if not qualified:
        return _refuse("not_qualified")
    if parent_daemon:
        return _refuse("daemon_parent")
    if not drained:
        return _refuse("not_drained")
    if pressure is True:
        return _refuse("pressure")
    if pressure is None:
        return _refuse("pressure_unknown")
    if cpu_limit == 0:
        return _refuse("cpu_limit_zero")
    if user_limit == 0:
        return _refuse("user_limit_zero")
    if policy_limit == 0:
        return _refuse("policy_limit_zero")
    if legacy_workers <= 1:
        return _refuse("legacy_disabled")
    if remaining_pairs < 2:
        return _refuse("insufficient_work")
    if ceiling < 2:
        return _refuse("ceiling_below_two")

    # Cold start: initial state only, no rate history yet.
    if workers == 0:
        start = min(_COLD_START_WORKERS, ceiling)
        return _decide(
            RampState(workers=start, baseline_rate=None, locked=False),
            "cold_start",
        )

    # A lower ceiling always shrinks and locks, even when locked already.
    if ceiling < workers:
        return _decide(
            RampState(
                workers=ceiling, baseline_rate=baseline, locked=True,
                unstable_retries=0,
            ),
            "shrink_locked",
        )

    # Locked states never regrow.
    if locked:
        return _decide(state, "locked_hold")

    # Growth decisions require sufficient remaining work and stable windows.
    if remaining_pairs < _MIN_PAIRS_PER_WORKER * workers:
        return _decide(state, "hold_insufficient_work")
    rate_or_reason = _stable_min_rate(rates_recorded)
    if isinstance(rate_or_reason, str):
        if rate_or_reason == "hold_unstable_rates":
            if unstable_retries < _MAX_UNSTABLE_RETRIES:
                return _decide(
                    RampState(
                        workers=workers, baseline_rate=baseline,
                        locked=False,
                        trial_step=trial_step,
                        unstable_retries=unstable_retries + 1,
                    ),
                    "retry_unstable",
                )
            return _decide(
                RampState(
                    workers=workers, baseline_rate=baseline,
                    locked=True,
                    trial_step=trial_step,
                    unstable_retries=unstable_retries,
                ),
                "hold_unstable_rates",
            )
        return _decide(state, rate_or_reason)
    rate = rate_or_reason

    if baseline is not None and (
        20 * Fraction(str(rate)) < 21 * Fraction(str(baseline))
    ):
        rolled_back = max(2, workers - trial_step)
        return _decide(
            RampState(
                workers=rolled_back, baseline_rate=baseline, locked=True,
                trial_step=2, unstable_retries=0,
            ),
            "rollback_locked",
        )

    # Successful stage (or no pending trial): current rate becomes baseline.
    new_baseline = rate
    room = ceiling - workers
    trial_step_next = (
        2 if room >= 2 else (1 if (allow_single_step and room == 1) else 0)
    )
    if trial_step_next == 2:
        return _decide(
            RampState(
                workers=workers + 2,
                baseline_rate=new_baseline,
                locked=False,
                trial_step=2,
                unstable_retries=0,
            ),
            "trial_grow",
        )
    if trial_step_next == 1:
        return _decide(
            RampState(
                workers=workers + 1,
                baseline_rate=new_baseline,
                locked=False,
                trial_step=1,
                unstable_retries=0,
            ),
            "trial_grow",
        )
    # No room for a step (and single-step opt-in disabled or no room at all):
    # hold and clear the previous successful trial baseline.
    return _decide(
        RampState(
            workers=workers, baseline_rate=None, locked=False,
            trial_step=2, unstable_retries=0,
        ),
        "hold_no_room",
    )
