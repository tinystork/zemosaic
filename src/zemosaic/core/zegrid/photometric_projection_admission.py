"""ZM-550-M3d7j3 — pure RAM/CPU admission sizing for the projection cache.

This module is an isolated, deterministic decision function. It performs no
system read, no image allocation, no file access and no runtime wiring, and it
has no third-party dependency besides numpy (used only so the shared validation
helpers accept numpy integer scalars). Importing this module has no side
effect. No amount of work is proportional to the number of frames: only the
per-worker, per-slot and metadata-reserve linear terms use the caller-supplied
scalar inputs.

Contract
--------
The caller calls :func:`plan_projection_admission` **before** any allocation
for the J2 projection cache, to size the projection stage purely from numbers:

* ``serial_peak_bytes`` is the parent serial peak handed off by the preflight.
  It is never deducted from the budget; the budget must already accommodate it.
* ``legacy_worker_limit`` is a caller-provided *trusted integer*: the selected
  bundle's effective worker ceiling. It is never re-derived here.
* Sizing is per ``max_source_px`` (S), ``max_bbox_px`` (A) and ``frame_count``
  (n), not per distinct pose or pair.

Memory model (conservative, additive, NOT a measured RSS promise)
----------------------------------------------------------------
One planned projection worker::

    worker_bytes = W = 512 MiB + 64*S + 512*A

One parent-side slot (raw payload, 13 bytes per projected pixel)::

    slot_bytes   = 13*A
    ipc_per_slot_bytes = I = 16 MiB
    step_bytes   = W + slot_bytes + I

The parent metadata reserve scales with the frame count::

    reserve_bytes = H = 256 MiB + 65536*n

For an admitted pool of k >= 2 workers::

    parallel_extra_bytes = H + k*step_bytes
    parallel_peak_bytes  = serial_peak_bytes + parallel_extra_bytes

Serial (pool_workers = 0) leaves the parent peak unchanged:
    parallel_extra_bytes = 0, parallel_peak_bytes = serial_peak_bytes.

The largest admissible k is
    min(requested_workers, legacy_worker_limit, cpu_slots, frame_count,
        61 portable spawn ceiling,
        max(0, (ram_budget_bytes - serial_peak_bytes - H) // step_bytes),
        max(0, (live_available_bytes - H) // step_bytes)).

There is no fixed cap of 2. Equality with a budget is admitted, one byte above
is refused. Reduced live bytes can only reduce the planned worker count.

Documented assumptions and limits
---------------------------------
* **Planning model, not RSS.** Every term is a conservative planning allowance,
  not a measured RSS bound; allocator fragmentation, NumPy temporaries, OS
  page cache and native-library overhead are not modeled.
* **Projection and pairs not simultaneous.** The projection-cache sizing is
  the projection stage's own allowance; it does not add pair-stage worker or
  IPC costs, nor assume the projection pool and the pair pool coexist.
* **No allocation right.** This is purely a sizing gate. It grants no right to
  allocate; later integration owns the trusted cap and the live recheck.
* **Historical frame counts are inert.** Large ``frame_count`` values (for
  example 632, 6833 or 20000) only enter through the integer metadata reserve
  65536*n; no image, pose or pair is materialized.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ProjectionAdmission", "plan_projection_admission"]

_MiB = 2 ** 20
_WORKER_FIXED_BYTES = 512 * _MiB
_SOURCE_BYTES_PER_PX = 64
_BBOX_BYTES_PER_PX = 512
_SLOT_BYTES_PER_PX = 13
_IPC_FIXED_BYTES = 16 * _MiB
_RESERVE_FIXED_BYTES = 256 * _MiB
_FRAME_METADATA_BYTES = 65536
_PORTABLE_SPAWN_CEILING = 61

# Maximum output pixels reprojected in one shot during parallel prefill.
# Above this, _reproject_prefill tiles the output so the reprojection
# workspace stays bounded. Shared with photometric_provider to link
# execution and budget mechanically.
_PREFILL_CHUNK_PX = 2 ** 20

# Calibrated per-pixel provisions when prefill chunking is active (A > cap):
# - source: decoded float32 (12B) + single shared float64 CHW upcast (24B) + margin -> 48B
# - chunk workspace: bounded 1 MiPx window workspace (coords/interpolation) -> 256B
# - output: full-bbox float32 RGB (12B) + bool mask (1B) + margin -> 16B
_PREFILL_SOURCE_BYTES_PER_PX = 48
_PREFILL_CHUNK_BYTES_PER_PX = 256
_PREFILL_OUTPUT_BYTES_PER_PX = 16


@dataclass(frozen=True)
class ProjectionAdmission:
    """Immutable sizing decision returned by :func:`plan_projection_admission`.

    ``pool_workers`` is either ``0`` (keep the serial path, no pool) or the
    largest admissible worker count ``k`` (>= 2). ``reason`` names the single
    deciding rule. The remaining fields are the exact integer terms used by
    the decision, including the budget-derived ``plan_slots``/``live_slots``
    caps and the caller-provided input caps for diagnostics.
    """

    pool_workers: int
    reason: str
    serial_peak_bytes: int
    max_source_px: int
    max_bbox_px: int
    frame_count: int
    worker_bytes: int
    slot_bytes: int
    ipc_per_slot_bytes: int
    step_bytes: int
    reserve_bytes: int
    parallel_extra_bytes: int
    parallel_peak_bytes: int
    ram_budget_bytes: int
    live_available_bytes: int
    plan_slots: int
    live_slots: int
    requested_workers: int
    legacy_worker_limit: int
    cpu_slots: int
    prefill_chunked: bool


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


def plan_projection_admission(
    *,
    serial_peak_bytes,
    max_source_px,
    max_bbox_px,
    frame_count,
    ram_budget_bytes,
    live_available_bytes,
    cpu_slots,
    requested_workers,
    legacy_worker_limit,
    parent_daemon,
    prefill_chunked: bool = False,
) -> ProjectionAdmission:
    """Return the deterministic projection-cache admission sizing decision.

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
    max_source_px = _plain_int(max_source_px, "max_source_px", minimum=1)
    max_bbox_px = _plain_int(max_bbox_px, "max_bbox_px", minimum=1)
    frame_count = _plain_int(frame_count, "frame_count", minimum=1)
    cpu_slots = _plain_int(cpu_slots, "cpu_slots", minimum=0)
    requested_workers = _plain_int(requested_workers, "requested_workers", minimum=0)
    legacy_worker_limit = _plain_int(
        legacy_worker_limit, "legacy_worker_limit", minimum=0
    )
    if not isinstance(parent_daemon, bool):
        raise ValueError(f"parent_daemon must be a strict bool, got {parent_daemon!r}")
    if not isinstance(prefill_chunked, bool):
        raise ValueError(f"prefill_chunked must be a strict bool, got {prefill_chunked!r}")

    # Budget checks fail closed before any selection, even for a daemon parent.
    ram_budget_bytes = _budget(ram_budget_bytes, "ram_budget_bytes")
    live_available_bytes = _budget(live_available_bytes, "live_available_bytes")
    if serial_peak_bytes > ram_budget_bytes:
        raise MemoryError(
            f"serial_peak_bytes {serial_peak_bytes} exceeds "
            f"ram_budget_bytes {ram_budget_bytes}"
        )

    s = max_source_px
    a = max_bbox_px
    n = frame_count
    # Chunked prefill (P16b): when prefill_chunked and the bbox exceeds the
    # chunk cap, bound the per-worker temp at _PREFILL_CHUNK_PX pixels plus a
    # calibrated 16*A provision for the full worker output; otherwise keep the
    # exact historical formula.
    if prefill_chunked and a > _PREFILL_CHUNK_PX:
        worker_bytes = (
            _WORKER_FIXED_BYTES
            + _PREFILL_SOURCE_BYTES_PER_PX * s
            + _PREFILL_CHUNK_BYTES_PER_PX * _PREFILL_CHUNK_PX
            + _PREFILL_OUTPUT_BYTES_PER_PX * a
        )
    else:
        worker_bytes = (
            _WORKER_FIXED_BYTES + _SOURCE_BYTES_PER_PX * s + _BBOX_BYTES_PER_PX * a
        )
    slot_bytes = _SLOT_BYTES_PER_PX * a
    ipc_per_slot_bytes = _IPC_FIXED_BYTES
    step_bytes = worker_bytes + slot_bytes + ipc_per_slot_bytes
    reserve_bytes = _RESERVE_FIXED_BYTES + _FRAME_METADATA_BYTES * n

    plan_slots = max(
        0, (ram_budget_bytes - serial_peak_bytes - reserve_bytes) // step_bytes
    )
    live_slots = max(0, (live_available_bytes - reserve_bytes) // step_bytes)

    k = min(
        requested_workers,
        legacy_worker_limit,
        cpu_slots,
        n,
        _PORTABLE_SPAWN_CEILING,
        plan_slots,
        live_slots,
    )

    if parent_daemon:
        pool_workers, reason = 0, "daemon"
    elif n < 2:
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
        parallel_extra_bytes = reserve_bytes + pool_workers * step_bytes
        parallel_peak_bytes = serial_peak_bytes + parallel_extra_bytes

    return ProjectionAdmission(
        pool_workers=pool_workers,
        reason=reason,
        serial_peak_bytes=serial_peak_bytes,
        max_source_px=s,
        max_bbox_px=a,
        frame_count=n,
        worker_bytes=worker_bytes,
        slot_bytes=slot_bytes,
        ipc_per_slot_bytes=ipc_per_slot_bytes,
        step_bytes=step_bytes,
        reserve_bytes=reserve_bytes,
        parallel_extra_bytes=parallel_extra_bytes,
        parallel_peak_bytes=parallel_peak_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes=live_available_bytes,
        plan_slots=plan_slots,
        live_slots=live_slots,
        requested_workers=requested_workers,
        legacy_worker_limit=legacy_worker_limit,
        cpu_slots=cpu_slots,
        prefill_chunked=prefill_chunked,
    )
