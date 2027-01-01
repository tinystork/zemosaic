"""ZM-550-M3d7e — pure RAM/CPU admission sizing for cached pair planning.

This module is an isolated, deterministic decision function. It performs no
system read, no image allocation, no file access and no runtime wiring, and it
has no third-party dependency (numpy is used only so the shared validation
helpers accept/reject numpy integer scalars). Importing this module has no
side effect.

Contract
--------
The caller calls :func:`plan_cached_pair_admission` **before** spawning any
cached-pair worker, to size the stage purely from numbers:

* ``serial_peak_bytes`` is the parent serial peak handed off by the preflight.
* ``legacy_worker_limit`` is a caller-provided *trusted integer*: the selected
  bundle's effective worker ceiling. It is never re-derived here and never
  confused with an old per-frame reservation.
* Repeated edges may reuse the same largest frame, so sizing is per
  ``max_bbox_px`` and ``frame_count``, not per distinct edge.

Memory model (conservative, additive, NOT a measured RSS promise)
----------------------------------------------------------------
Let A = max_bbox_px (largest projected plane pixels). One planned worker::

    worker_peak_bytes = W = 512 MiB + 65536*frame_count + 80*A

(cached two 13 B/px crops, in-place sparse-RGB float64 difference + C sigma-clip
kernel, masks and weight pass; calibrated with headroom over M16/NGC7023 RSS).

One slot of parent-side IPC::

    ipc_per_slot_bytes = I = A + 4*ceil(A/8) + 16 MiB

A fixed reserve H = 256 MiB covers the parent side. For k >= 2 planned
workers::

    parallel_extra_bytes = H + k*(W + I)
    parallel_peak_bytes  = serial_peak_bytes + parallel_extra_bytes

Serial (pool_workers = 0) leaves the parent peak unchanged:
    parallel_extra_bytes = 0, parallel_peak_bytes = serial_peak_bytes.

The largest admissible k is
    min(requested_workers, legacy_worker_limit, cpu_slots, pair_count,
        61 portable spawn ceiling,
        max(0, (ram_budget_bytes - serial_peak_bytes - H) // (W + I)),
        max(0, (live_available_bytes - H) // (W + I))).

There is no fixed cap of 2. Equality with a budget is admitted, one byte
above is refused. Reduced live bytes can only reduce the planned worker count.
This is purely a sizing gate; later integration owns the trusted cap and the
recheck against live state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["CachedPairAdmission", "plan_cached_pair_admission"]

_MiB = 2 ** 20
_WORKER_FIXED_BYTES = 512 * _MiB
_FRAME_METADATA_BYTES = 65536
_CROP_BYTES_PER_PX = 80
_IPC_FIXED_BYTES = 16 * _MiB
_RESERVE_BYTES = 256 * _MiB
_PORTABLE_SPAWN_CEILING = 61


@dataclass(frozen=True)
class CachedPairAdmission:
    """Immutable sizing decision returned by :func:`plan_cached_pair_admission`.

    ``pool_workers`` is either ``0`` (keep the serial path, no pool) or the
    largest admissible worker count ``k`` (>= 2). ``reason`` names the single
    deciding rule. The remaining fields are the exact integer terms used by
    the decision, including the budget-derived ``plan_slots``/``live_slots``
    caps and the caller-provided input caps for diagnostics.
    """

    pool_workers: int
    reason: str
    serial_peak_bytes: int
    worker_peak_bytes: int
    ipc_per_slot_bytes: int
    parallel_extra_bytes: int
    parallel_peak_bytes: int
    ram_budget_bytes: int
    live_available_bytes: int
    plan_slots: int
    live_slots: int
    requested_workers: int
    legacy_worker_limit: int
    cpu_slots: int
    pair_count: int


def _plain_int(value, name: str, *, minimum: int) -> int:
    """Convert a Python/numpy integer (never bool) to int and range-check it."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a plain integer, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result!r}")
    return result


def _budget(value, name: str) -> int:
    """Validate a positive memory budget, failing closed with MemoryError."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise MemoryError(f"{name} must be a plain positive integer, got {value!r}")
    result = int(value)
    if result <= 0:
        raise MemoryError(f"{name} must be > 0, got {result!r}")
    return result


def plan_cached_pair_admission(
    *,
    serial_peak_bytes,
    max_bbox_px,
    frame_count,
    ram_budget_bytes,
    live_available_bytes,
    cpu_slots,
    requested_workers,
    legacy_worker_limit,
    pair_count,
    parent_daemon,
) -> CachedPairAdmission:
    """Return the deterministic cached-pair admission sizing decision.

    All numeric inputs may be Python ints or numpy integer scalars (booleans
    excluded) and are converted to Python ints before arithmetic, so no numpy
    overflow can occur. Invalid data is rejected explicitly.

    Memory budgets are validated first and fail closed with ``MemoryError``
    (including ``serial_peak_bytes > ram_budget_bytes``) before any selection,
    even when ``parent_daemon`` would otherwise force the serial path.
    ``legacy_worker_limit = 0`` means the legacy bundle is unavailable and
    forces the serial path with reason ``legacy_limit``.

    Serial-path reasons are checked in priority order:
    ``daemon``, ``insufficient_work``, ``worker_limit``, ``legacy_limit``,
    ``cpu_limit``, ``plan_budget``, ``live_budget``; otherwise the largest
    admissible worker count is returned with reason ``admitted``.
    """
    serial_peak_bytes = _plain_int(serial_peak_bytes, "serial_peak_bytes", minimum=1)
    max_bbox_px = _plain_int(max_bbox_px, "max_bbox_px", minimum=1)
    frame_count = _plain_int(frame_count, "frame_count", minimum=1)
    cpu_slots = _plain_int(cpu_slots, "cpu_slots", minimum=0)
    requested_workers = _plain_int(requested_workers, "requested_workers", minimum=0)
    legacy_worker_limit = _plain_int(
        legacy_worker_limit, "legacy_worker_limit", minimum=0
    )
    pair_count = _plain_int(pair_count, "pair_count", minimum=0)
    if not isinstance(parent_daemon, bool):
        raise ValueError(f"parent_daemon must be a strict bool, got {parent_daemon!r}")

    # Budget checks fail closed before any selection, even for a daemon parent.
    ram_budget_bytes = _budget(ram_budget_bytes, "ram_budget_bytes")
    live_available_bytes = _budget(live_available_bytes, "live_available_bytes")
    if serial_peak_bytes > ram_budget_bytes:
        raise MemoryError(
            f"serial_peak_bytes {serial_peak_bytes} exceeds "
            f"ram_budget_bytes {ram_budget_bytes}"
        )

    a = max_bbox_px
    worker_peak_bytes = (
        _WORKER_FIXED_BYTES
        + _FRAME_METADATA_BYTES * frame_count
        + _CROP_BYTES_PER_PX * a
    )
    ipc_per_slot_bytes = a + 4 * ((a + 7) // 8) + _IPC_FIXED_BYTES
    step_bytes = worker_peak_bytes + ipc_per_slot_bytes

    plan_slots = max(
        0, (ram_budget_bytes - serial_peak_bytes - _RESERVE_BYTES) // step_bytes
    )
    live_slots = max(
        0, (live_available_bytes - _RESERVE_BYTES) // step_bytes
    )

    k = min(
        requested_workers,
        legacy_worker_limit,
        cpu_slots,
        pair_count,
        _PORTABLE_SPAWN_CEILING,
        plan_slots,
        live_slots,
    )

    if parent_daemon:
        pool_workers, reason = 0, "daemon"
    elif frame_count < 2 or pair_count < 2:
        pool_workers, reason = 0, "insufficient_work"
    elif requested_workers < 2:
        pool_workers, reason = 0, "worker_limit"
    elif legacy_worker_limit < 2:
        pool_workers, reason = 0, "legacy_limit"
    elif cpu_slots < 2:
        pool_workers, reason = 0, "cpu_limit"
    elif plan_slots < 2:
        pool_workers, reason = 0, "plan_budget"
    elif live_slots < 2:
        pool_workers, reason = 0, "live_budget"
    else:
        pool_workers, reason = k, "admitted"

    if pool_workers == 0:
        parallel_extra_bytes = 0
        parallel_peak_bytes = serial_peak_bytes
    else:
        parallel_extra_bytes = _RESERVE_BYTES + pool_workers * step_bytes
        parallel_peak_bytes = serial_peak_bytes + parallel_extra_bytes

    return CachedPairAdmission(
        pool_workers=pool_workers,
        reason=reason,
        serial_peak_bytes=serial_peak_bytes,
        worker_peak_bytes=worker_peak_bytes,
        ipc_per_slot_bytes=ipc_per_slot_bytes,
        parallel_extra_bytes=parallel_extra_bytes,
        parallel_peak_bytes=parallel_peak_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes=live_available_bytes,
        plan_slots=plan_slots,
        live_slots=live_slots,
        requested_workers=requested_workers,
        legacy_worker_limit=legacy_worker_limit,
        cpu_slots=cpu_slots,
        pair_count=pair_count,
    )
