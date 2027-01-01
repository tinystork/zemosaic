"""ZM-550 PERF-MEMORY-P1 — cold memory cost estimate for cached RGB pairs.

Pure estimator for future D2 / D2 bis pair stages on a complete, validated
projection cache using the sparse-RGB fast kernel. It is *not* an admission
decision, does not spawn anything and is *not* a proof of a memory bound.
It performs no system probe, no allocation, no file access and has no
side effects.

Scope and separation
--------------------
This estimate covers only a *cached-pair* pool (complete preprojected cache
+ fast kernel). It is deliberately distinct from:

* direct-pair worker admission (no preprojection, decode/reprojection),
* prefill (preprojection children),
* cached weight jobs.

Those paths keep their own estimators; this module is not wired anywhere.

Model (bytes, MiB = 2**20)
--------------------------
Let A = max_bbox_px (largest projected plane), f = frame_count,
C = max_crop_px (default A), N = max_common_px (default C). ``C`` and ``N``
are safe MAXIMA over the whole workload, not averages and not the
``n_common`` of one task::

    fixed_bytes          = 512 MiB + 65536*f
    geometry_bytes       = 13*A + 35*C + 64*N
    empirical_floor_bytes = ceil(5*(300 MiB + 96*A) / 4)
    worker_bytes         = max(fixed_bytes + geometry_bytes,
                               empirical_floor_bytes)
    ipc_bytes            = 16 MiB + A + 4*ceil(A/8)
    reserve_bytes        = 256 MiB
    step_bytes           = worker_bytes + ipc_bytes
    plan_slots           = max(0, (ram_budget - parent - reserve) // step)
    live_slots           = max(0, (live_available - reserve) // step)

``geometry_bytes`` terms: 13 B per plane pixel for one full-plane mmap,
35 B per crop pixel (two crops 26 + mask 1 + validation margin 8),
64 B per common pixel for float64 selection/subtraction temporaries and
statistics. The 64 B/common-pixel term is an HYPOTHESIS to verify; it is not
a proven Astropy temporary bound.

``empirical_floor_bytes`` is a +25 % RSS-control envelope anchored
approximately on the M16 and NGC 7023 maxima of per-child means (496.73 MiB
and 1116.30 MiB respectively), not on individual peaks or committed memory.

Documented limits (future lots must handle these)
-------------------------------------------------
* A pool starts empty: slots are not an additive allowance for k workers
  already resident on top of an existing pool.
* The parent already covers serial loads; this estimate only bounds new
  pair-worker memory above the supplied parent figure.
* Do not use outside the observed domain as a sizing recommendation.
* Committed RAM, throughput, CPU/user/daemon caps, geometry validity and
  missing measurements are out of scope here.

Only the slot ceilings are returned; no authorised worker count is derived.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "CachedPairMemory",
    "MeasuredEpoch",
    "estimate_cached_pair_memory",
    "measured_trial_ceiling",
]

_MiB = 2 ** 20
_WORKER_FIXED_BYTES = 512 * _MiB
_FRAME_METADATA_BYTES = 65536
_PLANE_BYTES_PER_PX = 13
_CROP_BYTES_PER_PX = 35
_COMMON_BYTES_PER_PX = 64
_EMPIRICAL_BASE_BYTES = 300 * _MiB
_EMPIRICAL_AREA_BYTES_PER_PX = 96
_EMPIRICAL_NUMERATOR = 5
_EMPIRICAL_DENOMINATOR = 4
_IPC_FIXED_BYTES = 16 * _MiB
_RESERVE_BYTES = 256 * _MiB


@dataclass(frozen=True)
class CachedPairMemory:
    """Immutable cold memory estimate returned by :func:`estimate_cached_pair_memory`.

    All ``*_bytes`` fields are exact Python ints. ``plan_slots`` and
    ``live_slots`` are memory ceilings (not necessarily admissible worker
    counts); the remaining fields are the validated inputs and the exact
    integer terms used by the arithmetic.
    """

    max_bbox_px: int
    max_crop_px: int
    max_common_px: int
    frame_count: int
    parent_bytes: int
    ram_budget_bytes: int
    live_available_bytes: int
    fixed_bytes: int
    geometry_bytes: int
    empirical_floor_bytes: int
    worker_bytes: int
    ipc_bytes: int
    reserve_bytes: int
    step_bytes: int
    plan_slots: int
    live_slots: int


def _is_plain_integer(value) -> bool:
    """True for Python ints and genuine NumPy signed/unsigned integer scalars.

    NumPy time scalars (``np.timedelta64``, ``np.datetime64``) subclass
    ``np.integer`` but their dtype kind is ``m``/``M``; booleans, arrays and
    floats are excluded as well. The check runs before any ``int()``
    conversion.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, np.integer):
        return value.dtype.kind in ("i", "u")
    return False


def _plain_int(value, name: str, *, minimum: int) -> int:
    """Convert a Python/numpy integer (never bool) to int and range-check it."""
    if not _is_plain_integer(value):
        raise ValueError(f"{name} must be a plain integer, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result!r}")
    return result


def _budget(value, name: str) -> int:
    """Validate a positive memory budget, failing closed with MemoryError."""
    if not _is_plain_integer(value):
        raise MemoryError(f"{name} must be a plain positive integer, got {value!r}")
    result = int(value)
    if result <= 0:
        raise MemoryError(f"{name} must be > 0, got {result!r}")
    return result


def estimate_cached_pair_memory(
    *,
    max_bbox_px,
    frame_count,
    parent_bytes,
    ram_budget_bytes,
    live_available_bytes,
    max_crop_px=None,
    max_common_px=None,
) -> CachedPairMemory:
    """Return the cold memory estimate for a cached-pair stage.

    All numeric inputs may be Python ints or numpy integer scalars
    (booleans excluded) and are converted to Python ints before arithmetic,
    so no numpy overflow can occur.

    ``max_crop_px`` defaults to ``max_bbox_px``; ``max_common_px`` defaults to
    ``max_crop_px``. Missing values use those defaults, which are the safe
    upper bounds for the whole workload.

    Invalid geometry raises ``ValueError`` (``max_bbox_px <= 0``,
    ``frame_count < 2``, ``parent_bytes <= 0``, ``max_crop_px`` outside
    ``(0, max_bbox_px]``, ``max_common_px`` outside
    ``[0, max_crop_px]``, or any non-integer input).

    Budgets fail closed with ``MemoryError`` when non-integer or ``<= 0``,
    and when ``parent_bytes > ram_budget_bytes`` before any slot arithmetic.
    """
    a = _plain_int(max_bbox_px, "max_bbox_px", minimum=1)
    frame_count = _plain_int(frame_count, "frame_count", minimum=2)
    parent_bytes = _plain_int(parent_bytes, "parent_bytes", minimum=1)
    if max_crop_px is None:
        c = a
    else:
        c = _plain_int(max_crop_px, "max_crop_px", minimum=1)
        if c > a:
            raise ValueError(
                f"max_crop_px {c} must be <= max_bbox_px {a}"
            )
    if max_common_px is None:
        n = c
    else:
        n = _plain_int(max_common_px, "max_common_px", minimum=0)
        if n > c:
            raise ValueError(
                f"max_common_px {n} must be <= max_crop_px {c}"
            )

    ram_budget_bytes = _budget(ram_budget_bytes, "ram_budget_bytes")
    live_available_bytes = _budget(live_available_bytes, "live_available_bytes")
    if parent_bytes > ram_budget_bytes:
        raise MemoryError(
            f"parent_bytes {parent_bytes} exceeds "
            f"ram_budget_bytes {ram_budget_bytes}"
        )

    fixed_bytes = _WORKER_FIXED_BYTES + _FRAME_METADATA_BYTES * frame_count
    geometry_bytes = (
        _PLANE_BYTES_PER_PX * a
        + _CROP_BYTES_PER_PX * c
        + _COMMON_BYTES_PER_PX * n
    )
    empirical_floor_bytes = (
        _EMPIRICAL_NUMERATOR
        * (_EMPIRICAL_BASE_BYTES + _EMPIRICAL_AREA_BYTES_PER_PX * a)
        + _EMPIRICAL_DENOMINATOR
        - 1
    ) // _EMPIRICAL_DENOMINATOR
    worker_bytes = max(fixed_bytes + geometry_bytes, empirical_floor_bytes)
    ipc_bytes = _IPC_FIXED_BYTES + a + 4 * ((a + 7) // 8)
    reserve_bytes = _RESERVE_BYTES
    step_bytes = worker_bytes + ipc_bytes
    plan_slots = max(
        0, (ram_budget_bytes - parent_bytes - reserve_bytes) // step_bytes
    )
    live_slots = max(
        0, (live_available_bytes - reserve_bytes) // step_bytes
    )

    return CachedPairMemory(
        max_bbox_px=a,
        max_crop_px=c,
        max_common_px=n,
        frame_count=frame_count,
        parent_bytes=parent_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes=live_available_bytes,
        fixed_bytes=fixed_bytes,
        geometry_bytes=geometry_bytes,
        empirical_floor_bytes=empirical_floor_bytes,
        worker_bytes=worker_bytes,
        ipc_bytes=ipc_bytes,
        reserve_bytes=reserve_bytes,
        step_bytes=step_bytes,
        plan_slots=plan_slots,
        live_slots=live_slots,
    )


_GiB = 2 ** 30


@dataclass(frozen=True)
class MeasuredEpoch:
    """Immutable post-drain measured evidence for a cached-pair epoch.

    All fields are required plain values (no bool for integers).
    ``workers`` is the worker count of the drained epoch; ``total_phys_bytes``
    is the host physical RAM; ``anchor_live``/``anchor_commit`` are the live
    and commit samples at epoch start; ``min_live``/``min_commit`` are the
    minima of healthy active P3 samples over the epoch; ``healthy_samples``
    is the count of healthy samples (>= 3); ``complete`` is True only when
    the epoch was fully drained and coherent.
    """

    workers: int
    total_phys_bytes: int
    anchor_live: int
    anchor_commit: int
    min_live: int
    min_commit: int
    healthy_samples: int
    complete: bool


def _is_plain_positive_int(value, name: str) -> bool:
    """True only for a genuine Python int (not bool) strictly > 0."""
    if isinstance(value, bool) or not isinstance(value, int):
        return False
    return value > 0


def measured_trial_ceiling(
    *,
    memory,
    workers,
    total_phys_bytes,
    anchor_live,
    anchor_commit,
    min_live,
    min_commit,
    healthy_samples,
    complete,
    require_fit: bool = False,
) -> int | None:
    """Candidate upper bound on extra workers from a post-drain measured delta.

    This helper is *not* an admission authority. It computes a candidate
    ceiling from host deltas observed over a preceding drained epoch (the
    minima of healthy active P3 pressure samples). Those deltas are a proxy
    only: they do not supersede fresh live/commit checks, shrink/pressure,
    CPU, throughput, user, policy, budget or provenance checks, and the
    result must never be used to spawn directly.

    Returns an int in [workers, 14] when all preconditions hold, 0 when
    measured headroom is exhausted, or None when the inputs are missing,
    malformed, or insufficiently healthy (no permission to relax static
    planning).

    Arithmetic (all integer):
        GiB            = 2**30
        low_phys       = max(GiB, ceil(total_phys_bytes / 20))
        low_commit     = GiB
        head           = min(min_live - low_phys, min_commit - low_commit)
        if head <= 0: return 0
        delta          = max(anchor_live - min_live, anchor_commit - min_commit)
        used           = max(ceil(5*delta/4), workers * cold_per_worker)
        free_plan      = ram_budget - parent_bytes - reserve_bytes - used
        k              = max(0, min(2, free_plan // step_bytes, (head-1) // step_bytes))
        return min(14, workers + k)

    where cold_per_worker = 512 MiB + 65536*frame_count + ipc_bytes and
    extra workers pay the FULL cold cost.
    """
    # ---- complete must be literal True ----
    if complete is not True:
        return None
    # ---- require_fit: strict bool ----
    if not isinstance(require_fit, bool):
        return None

    # ---- memory must be a real CachedPairMemory ----
    if not isinstance(memory, CachedPairMemory):
        return None

    # ---- workers: plain int in 2..14 ----
    if isinstance(workers, bool) or not isinstance(workers, int):
        return None
    if workers < 2 or workers > 14:
        return None

    # ---- positive plain ints (no bool) ----
    for name, value in (
        ("total_phys_bytes", total_phys_bytes),
        ("anchor_live", anchor_live),
        ("anchor_commit", anchor_commit),
        ("min_live", min_live),
        ("min_commit", min_commit),
    ):
        if not _is_plain_positive_int(value, name):
            return None

    # ---- healthy_samples: plain int >= 3 ----
    if isinstance(healthy_samples, bool) or not isinstance(healthy_samples, int):
        return None
    if healthy_samples < 3:
        return None

    # ---- relational preconditions ----
    if min_live >= anchor_live or min_commit >= anchor_commit:
        return None
    if anchor_live > total_phys_bytes:
        return None

    # ---- Formula ----
    GiB = _GiB
    low_phys = max(GiB, (total_phys_bytes + 19) // 20)  # ceil(total_phys/20)
    low_commit = GiB
    head = min(min_live - low_phys, min_commit - low_commit)
    if head <= 0:
        return 0

    delta = max(anchor_live - min_live, anchor_commit - min_commit)
    cold_per_worker = (
        512 * (2 ** 20) + 65536 * memory.frame_count + memory.ipc_bytes
    )
    used = max((5 * delta + 3) // 4, workers * cold_per_worker)
    free_plan = (
        memory.ram_budget_bytes - memory.parent_bytes - memory.reserve_bytes - used
    )
    # With require_fit, an over-budget plan (free_plan < 0) is refused:
    # do not retain a measured count above the static ceiling.
    if require_fit and free_plan < 0:
        return None
    k = max(
        0,
        min(
            2,
            free_plan // memory.step_bytes,
            (head - 1) // memory.step_bytes,
        ),
    )
    return min(14, workers + k)
