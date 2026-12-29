"""ZM-550-M3d3d — pure RAM/CPU admission policy for the D2/D2 bis pair pool.

This module is an isolated, deterministic decision function. It performs no
system read, no image allocation, no file access and no runtime wiring; its
only optional dependency is imported lazily inside the function so importing
this module has no side effect and cannot create an import cycle with
:mod:`zemosaic.core.zegrid.photometric_provider`.

Contract (frozen for this lot)
------------------------------
The future caller calls :func:`plan_pair_admission` **after** the serial
preflight and **before** the first pair-pool allocation:

* ``serial_peak_bytes`` is the exact integer returned by
  ``photometric_provider._estimate_peak_bytes`` (source decode, per-bbox
  temporaries, masks, candidates/edges, dense solver matrices, hybrid sky
  zones, optional read cache -- i.e. the full serial A/B/C peak).
* ``ram_budget_bytes`` is the original preflight cap
  ``min(B_plan, enveloppe, live_ram_at_preflight)``.
* ``live_available_bytes`` is a second live reading taken as close as
  possible to pool creation. It is compared only against the *extra* parallel
  cost (spawned worker peak + IPC copies + reserve), never against the parent
  serial peak, so parent allocations are not subtracted twice.

Memory model (conservative, additive, NOT a universal RSS promise)
-----------------------------------------------------------------
The whole serial parent peak is kept unchanged. Two workers are then added
conservatively, each estimated as::

    worker_peak_bytes = 64*max_source_px + 512*max_bbox_px
                        + 512 MiB + 65536*frame_count

``64 B/px`` and ``512 B/px`` are the documented provider preflight factors
(imported lazily from ``photometric_provider``). ``512 MiB`` covers Python
interpreter startup/imports and the worker's working margin, and
``64 KiB/frame`` covers per-frame job metadata. The full source decode is
counted even when a worker only reads a crop, deliberately over-estimating.

IPC is estimated as::

    ipc_bytes = 2*max_bbox_px + 8*ceil(max_bbox_px/8) + 32 MiB

for the two jobs' packed common masks and parent-side transport copies, plus a
32 MiB transport margin. Two workers' peaks, IPC and a further 256 MiB reserve
form ``parallel_extra_bytes``; ``parallel_peak_bytes`` is the serial peak plus
that extra. Nothing is corrected downward, even if some serial buffers would
actually be released before the pool starts.

These are conservative estimates, not a measured RSS guarantee. They must be
measured against real processes before any activation on Windows or elsewhere;
equality with a budget is admitted, one byte above is refused.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PairAdmission", "plan_pair_admission"]

_MiB = 2 ** 20


@dataclass(frozen=True)
class PairAdmission:
    """Immutable decision returned by :func:`plan_pair_admission`.

    ``pool_workers`` is either ``0`` (keep the current serial path, no pool)
    or ``2`` (admitted two-worker pool). ``reason`` names the single deciding
    rule. The remaining fields are the exact integer terms used by the
    decision.
    """

    pool_workers: int
    reason: str
    serial_peak_bytes: int
    worker_peak_bytes: int
    ipc_bytes: int
    parallel_extra_bytes: int
    parallel_peak_bytes: int
    ram_budget_bytes: int
    live_available_bytes: int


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


def plan_pair_admission(
    *,
    serial_peak_bytes,
    max_source_px,
    max_bbox_px,
    frame_count,
    ram_budget_bytes,
    live_available_bytes,
    cpu_slots,
    requested_workers,
    pair_count,
    parent_daemon,
) -> PairAdmission:
    """Return the single deterministic admission decision for the pair pool.

    All numeric inputs may be Python ints or numpy integer scalars (booleans
    excluded) and are converted to Python ints before arithmetic, so no numpy
    overflow can occur. Invalid data is rejected explicitly.

    Memory budgets are validated first and fail closed with ``MemoryError``
    (including ``serial_peak_bytes > ram_budget_bytes``) before any selection,
    even when ``parent_daemon`` would otherwise force the serial path. A
    ``live_available_bytes`` of ``0`` is refused, never treated as "unlimited".
    ``serial_peak_bytes`` must be coherent with the source/bbox decode terms
    (``64*max_source_px + 512*max_bbox_px``), otherwise ``ValueError`` is
    raised.

    Serial-path reasons are checked in priority order: ``daemon``,
    ``insufficient_work``, ``worker_limit``, ``cpu_limit``, ``plan_budget``,
    ``live_budget``; otherwise two workers are ``admitted``.
    """
    serial_peak_bytes = _plain_int(serial_peak_bytes, "serial_peak_bytes", minimum=1)
    max_source_px = _plain_int(max_source_px, "max_source_px", minimum=1)
    max_bbox_px = _plain_int(max_bbox_px, "max_bbox_px", minimum=1)
    frame_count = _plain_int(frame_count, "frame_count", minimum=1)
    cpu_slots = _plain_int(cpu_slots, "cpu_slots", minimum=0)
    requested_workers = _plain_int(requested_workers, "requested_workers", minimum=0)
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

    # Local import: keeps module import side-effect free and avoids any future
    # import cycle with photometric_provider.
    from zemosaic.core.zegrid.photometric_provider import (
        _DECODE_BYTES_PER_SOURCE_PX,
        _REPROJECT_BYTES_PER_BBOX_PX,
    )

    decode_bytes = int(_DECODE_BYTES_PER_SOURCE_PX) * max_source_px
    reproject_bytes = int(_REPROJECT_BYTES_PER_BBOX_PX) * max_bbox_px
    if serial_peak_bytes < decode_bytes + reproject_bytes:
        raise ValueError(
            f"serial_peak_bytes {serial_peak_bytes} is below the incoherent "
            f"minimum {decode_bytes + reproject_bytes} implied by "
            f"max_source_px={max_source_px} and max_bbox_px={max_bbox_px}"
        )

    worker_peak_bytes = (
        int(_DECODE_BYTES_PER_SOURCE_PX) * max_source_px
        + int(_REPROJECT_BYTES_PER_BBOX_PX) * max_bbox_px
        + 512 * _MiB
        + 65536 * frame_count
    )
    packed_mask_bytes = (max_bbox_px + 7) // 8
    ipc_bytes = 2 * max_bbox_px + 8 * packed_mask_bytes + 32 * _MiB
    parallel_extra_bytes = 2 * worker_peak_bytes + ipc_bytes + 256 * _MiB
    parallel_peak_bytes = serial_peak_bytes + parallel_extra_bytes

    if parent_daemon:
        pool_workers, reason = 0, "daemon"
    elif frame_count < 2 or pair_count < 2:
        pool_workers, reason = 0, "insufficient_work"
    elif requested_workers < 2:
        pool_workers, reason = 0, "worker_limit"
    elif cpu_slots < 2:
        pool_workers, reason = 0, "cpu_limit"
    elif parallel_peak_bytes > ram_budget_bytes:
        pool_workers, reason = 0, "plan_budget"
    elif parallel_extra_bytes > live_available_bytes:
        pool_workers, reason = 0, "live_budget"
    else:
        pool_workers, reason = 2, "admitted"

    return PairAdmission(
        pool_workers=pool_workers,
        reason=reason,
        serial_peak_bytes=serial_peak_bytes,
        worker_peak_bytes=worker_peak_bytes,
        ipc_bytes=ipc_bytes,
        parallel_extra_bytes=parallel_extra_bytes,
        parallel_peak_bytes=parallel_peak_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes=live_available_bytes,
    )
