"""ZM-ZEGRID-AUTO-EXTERNAL-STREAMING M2 — exact external working set.

One Cell, one spatial tile: spool the per-frame PREPARED tile values to disk,
then reduce them with a column micro-batch that keeps the peak working set
``O(column_batch x N) + O(tile_area)`` instead of ``O(N x tile_area)``.

Why this is exact (not an approximation)
----------------------------------------
The canonical phase-2 math has two independent axes:

* per-frame preparation (normalization coefficients, validity, footprint
  taper) — already computed per frame by the RAM path;
* per-pixel-channel reduction across ALL N frames (sigma clip, winsor clip,
  mean/median combine, support) — every primitive is column-wise independent.

The spool stores, for every frame, the SAME float32 prepared tile the RAM path
builds (``images_t``: NaN outside the valid mask) and the float32 per-pixel
taper factor ``valid ? taper : 0``. The reducer reads ALL N frames for a
contiguous row range of the tile interior (never a subset of N) and calls the
same rejection/combine primitives on that slice. Because those primitives are
independent per column, slicing the column axis is bit-exact; slicing the N axis
would not be (quantiles/medians need the full N axis) and is never done.

The estimator prices every term explicitly and names the unknowns (filesystem
block rounding, metadata/journal amplification, page-cache residency) instead of
returning zero for them.

Scope (M2 only)
---------------
New module; nothing in the product path calls it. No scheduler/admission/GUI
change, no default change, no science/halo/floor/GPU change. The two small
``canonical_streaming`` helpers (``_finalize_phase2_outputs`` and
``finalize_streaming_result``) are pure extractions of existing code so the
external executor builds byte-identical results without duplicating science.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._spool_integrity import ReceiptError
from numpy.lib import format as np_format

from zemosaic.core.canonical_engine import (
    CanonicalStackRequest,
    CanonicalStackResult,
)
from zemosaic.core.canonical_stacking import (
    CanonicalStackValidationError,
    _as_host_numpy,
    _astype_float32,
    _axis_sum_f64,
    _combine_mean_native_guarded,
    _get_xp,
    _kappa_sigma_step,
    _kappa_sigma_step_native,
    _nan_axis_median,
    _resolve_backend,
    _safe_divide,
    _validate_max_iters,
    _validate_reject_sigma,
    _validate_winsor_limit,
    _winsorized_sigma_clip_step,
)
from zemosaic.core.canonical_support import make_footprint_taper
from zemosaic.core.canonical_streaming import (
    _COMBINE_METHODS,
    _Phase1,
    _fixed_phase1,
    _finalize_phase2_outputs,
    _iter_tiles,
    _resolve_method_token,
    _resolve_reject_token,
    _resolve_taper,
    _tile_dims,
    _validate_rejection_sink,
    finalize_streaming_result,
)
from zemosaic.core.zegrid.gpu import is_gpu_runtime_error, probe_gpu_backend
from zemosaic.core.zegrid import gpu_external as zgx
from zemosaic.core.zegrid import gpu_memory as zgm
from zemosaic.core.zegrid import resource_recovery as zrec
from zemosaic.core.zegrid import tile_checkpoints as ztcp

__all__ = [
    "SPOOL_SCHEMA",
    "SPOOL_MANIFEST_NAME",
    "SPOOL_OWNER_NAME",
    "COLUMN_BATCH_MIN",
    "REDUCTION_BYTES_PER_POSITION_FRAME",
    "EXTERNAL_BATCH_BYTES_PER_POSITION_FRAME",
    "EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME",
    "EXTERNAL_BATCH_FIXED_POSITION_BYTES",
    "external_batch_bytes",
    "external_equalize_peak_bytes_per_pixel",
    "EXTERNAL_BATCH_COMMON_BYTES_PER_POSITION_FRAME",
    "EXTERNAL_BATCH_REJECTION_BYTES_PER_POSITION_FRAME",
    "EXTERNAL_BATCH_COMBINE_BYTES_PER_POSITION_FRAME",
    "EXTERNAL_BATCH_WORST_BYTES_PER_POSITION_FRAME",
    "FINALIZE_WORKING_BYTES_PER_PIXEL",
    "EQUALIZE_RGB_BYTES_PER_PIXEL",
    "EXTERNAL_HOST_MODEL_SCHEMA",
    "RESULT_PLANE_BYTES_PER_POSITION",
    "RESULT_SUPPORT_BYTES_PER_PIXEL",
    "RESULT_N_EFF_BYTES_PER_PIXEL",
    "REJECTION_MASK_BYTES_PER_POSITION_FRAME",
    "WRITE_TILE_BYTES_PER_PIXEL_CHANNEL",
    "WRITE_TILE_AUX_BYTES_PER_PIXEL",
    "external_cell_host_components",
    "ExternalSpoolError",
    "ExternalSpoolPathError",
    "ExternalSpoolStaleError",
    "ExternalSpoolCorruptError",
    "ExternalPayloadIntegrityError",
    "ExternalSpoolWriteError",
    "ExternalDiskShortfall",
    "ExternalGpuDurableContractError",
    "ExternalSpoolLiveOwnerError",
    "ExternalSpoolCommittedError",
    "SPOOL_STATE_WRITING",
    "SPOOL_STATE_READY",
    "SPOOL_STATE_COMMITTED",
    "classify_attempt",
    "discard_stale_for_cell",
    "cleanup_after_commit",
    "scan_spool_root",
    "ExternalBudgetError",
    "ExternalSpoolSpec",
    "TileSpool",
    "ExternalSpool",
    "validate_tile",
    "estimate_external_working_set",
    "largest_admissible_column_batch",
    "shrink_frozen_column_batch",
    "reduce_spooled_tile",
    "reduce_spooled_extent_block",
    "plan_prepare_once_extents",
    "run_cell_prepare_once_external",
    "validate_prepare_once_gpu_admission",
    "PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA",
    "run_cell_streaming_external",
]

SPOOL_SCHEMA = "zemosaic-zegrid-external-spool-v1"
SPOOL_MANIFEST_NAME = "manifest.json"
SPOOL_OWNER_NAME = "ATTEMPT"
IMAGES_NAME = "images.npy"
WEIGHTS_NAME = "weights.npy"
# ZM-ZEGRID-EXTERNAL-REDUCE-HANG: per-cell phase breadcrumb inside the SAME
# spool attempt dir, so a HUNG cell still shows its last completed phase on disk.
PHASE_LOG_NAME = "phases.log"
QUARANTINE_MARKER_NAME = "QUARANTINED.json"

#: Transactional attempt states (M4). The spool is never reusable as a
#: completed Cell until the durable store commit exists; the caller marks it.
SPOOL_STATE_WRITING = "writing"
SPOOL_STATE_READY = "ready"
SPOOL_STATE_COMMITTED = "committed"
SPOOL_STATES = (SPOOL_STATE_WRITING, SPOOL_STATE_READY, SPOOL_STATE_COMMITTED)

#: RESULT planes per (pixel x channel) of one Cell: science f32 (4) +
#: estimator_weight_sum f64 (8) + valid_mask bool (1) + surviving int64 (8).
#: These are allocated over the FULL cell patch before the tile loop and held
#: until the durable commit releases them.
RESULT_PLANE_BYTES_PER_POSITION = 4 + 8 + 1 + 8  # 21
#: support_w1 f64 + support_w2 f64, per patch pixel.
RESULT_SUPPORT_BYTES_PER_PIXEL = 8 + 8  # 16
#: n_eff_support f64, per patch pixel, allocated at finalization.
RESULT_N_EFF_BYTES_PER_PIXEL = 8
#: Dense rejection mask bool per (frame x pixel x channel), allocated only when
#: NO bounded rejection sink is supplied. The product external path ALWAYS
#: supplies ``BoundedCountingRejectionSink``, so this term is 0 there.
REJECTION_MASK_BYTES_PER_POSITION_FRAME = 1

#: Spool-WRITE tile preparation, per tile pixel x channel: raw provider tile
#: f32 (4) + src f64 (8) + transformed f64 (8) + transformed f32 (4) +
#: output frame f32 (4) = 28c.
WRITE_TILE_BYTES_PER_PIXEL_CHANNEL = 4 + 8 + 8 + 4 + 4  # 28
#: Spool-WRITE taper/support auxiliaries per tile pixel (NOT per channel):
#: finite/pre/post bools (3) + taper f32 (4) + distance-transform f64 (8) +
#: frac f32 (4) + np.where f64 (8) + taper output f32 (4) = 31.
WRITE_TILE_AUX_BYTES_PER_PIXEL = 3 + 4 + 8 + 4 + 8 + 4  # 31

#: Common reduction-batch arrays per (position x frame), simultaneously live:
#:   img f32 4 + weights f64 8 + orig f64 8 + wmap f64 8
#:   finite/initial/survivor/rejection/eligible/degenerate bools 6
EXTERNAL_BATCH_COMMON_BYTES_PER_POSITION_FRAME = 4 + 8 + 8 + 8 + 6  # 34
#: Additional live bytes for each rejection/combine variant (rejection and
#: combine are SEQUENTIAL; the worst variant, not their sum, is added).
#:   kappa: masked 8 + median sort copy 8 + interval/equality/keep/degenerate/new2
#:          masks 5 = 21? -> conservative 24
#:   winsor: masked 8 + winsor 8 + quantile sort copy 8 + interval/equality/keep/
#:          degenerate/new2 masks 5 = 29 -> conservative 32
#:   mean: masked 8 + w_contrib 8 + product 8 = 24
#:   median: masked 8 + median sort copy 8 + output 8 + count/masks 2 = 26
EXTERNAL_BATCH_REJECTION_BYTES_PER_POSITION_FRAME = {
    "none": 0,
    "kappa_sigma": 24,
    "winsorized_sigma_clip": 32,
}
EXTERNAL_BATCH_COMBINE_BYTES_PER_POSITION_FRAME = {
    "mean": 24,
    "median": 26,
}
EXTERNAL_BATCH_WORST_BYTES_PER_POSITION_FRAME = (
    EXTERNAL_BATCH_COMMON_BYTES_PER_POSITION_FRAME
    + max(EXTERNAL_BATCH_REJECTION_BYTES_PER_POSITION_FRAME.values())
    + max(EXTERNAL_BATCH_COMBINE_BYTES_PER_POSITION_FRAME.values())
)  # 34 + 32 + 26 = 92
#: N-SCALED batch bytes per (position x frame). This is the worst-case sum of
#: the arrays shaped ``(n_frames, positions)`` plus headroom. It is an UPPER
#: bound for every supported rejection/combine pair (direct-shape tests).
EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME = 96
#: FIXED batch bytes per position, independent of n_frames. The quantile,
#: rejection and combine paths allocate many ``(positions,)`` arrays
#: (counts/effective counts/indices/low/high/fractions/selected values/
#: differences/results/conditions, interval bounds, active/degenerate masks).
#: 512 B/position is a conservative UPPER bound for their simultaneous live set,
#: including the quantile return/condition temporaries at low N.
EXTERNAL_BATCH_FIXED_POSITION_BYTES = 512
#: Backward-compatible name: the N-scaled component only. Admission MUST use
#: ``external_batch_bytes`` / the two-part formula, never this alone.
EXTERNAL_BATCH_BYTES_PER_POSITION_FRAME = (
    EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME
)

#: ZM-A1-MEMMAP-PRESSURE — conservative trigger for closing/reopening the two
#: read-only extent memmaps between already-completed reduction-block groups.
#: The mechanism is always armed, independent of DEBUG; it never consumes the
#: admission probes (live_ram_probe / cpu_count_probe / gpu_probe) and uses an
#: independent bounded host-capacity probe (resource_recovery.default_capacity_probe).
#:
#: A recycle is only considered when:
#:   * at least MEMMAP_RECYCLE_MIN_GROUP_BLOCKS reducible blocks completed
#:     since the last open (amortizes close/reopen cost and avoids thrashing);
#:   * at least MEMMAP_RECYCLE_MIN_GROUP_BLOCKS blocks (including the current
#:     one) remain in this extent (never reopen for the last block; restored
#:     checkpoint blocks bypass the decision entirely);
#:   * the payload mapping is at least MEMMAP_RECYCLE_MIN_MAPPING_BYTES;
#:   * live available RAM is below BOTH the mapping payload size and
#:     max(MEMMAP_RECYCLE_NEXT_BLOCK_FACTOR x one worst micro-batch workspace
#:     + MEMMAP_RECYCLE_SAFETY_CUSHION_BYTES, mapping_payload_bytes //
#:     MEMMAP_RECYCLE_MAPPING_FRACTION). The next-block term leaves margin to
#:     finish the following reduction block; the cushion absorbs pressure that
#:     is not attributable to the mapping itself; the mapping-fraction term
#:     keeps the trigger sensitive when a very large mapping (e.g. the M45
#:     17.16 GiB payload at 1.83 GiB available) dwarfs the next-block reserve
#:     while remaining conservative (available < a quarter of the mapping).
#: A missing/failed/invalid probe changes nothing: no RAM is invented and no
#: protection or budget is altered.
MEMMAP_RECYCLE_MIN_GROUP_BLOCKS = 2
MEMMAP_RECYCLE_MIN_MAPPING_BYTES = 1 << 20
MEMMAP_RECYCLE_NEXT_BLOCK_FACTOR = 2
MEMMAP_RECYCLE_SAFETY_CUSHION_BYTES = 256 * 1024 * 1024
MEMMAP_RECYCLE_MAPPING_FRACTION = 4

# RAM-02: target for logical bytes in horizontal bands touched per open
# mapping pair. Not an RSS cap: page alignment, read-ahead and the indivisible
# working set of a single band can exceed it. Never changes tile/batch shape.
READ_WINDOW_TARGET_BYTES = 4 * 1024**3

#: Equalization peak per patch pixel after the safe release of the mask/lum
#: arrays before the final product (see canonical_equalize.py). Mask stage:
#: out-of-place copy 12 (3 ch x 4) + finite/positive/and bools 9 + valid_rgb 1
#: + luminance 8 + mask/where bools 4 = 34. Product stage: copy 12 + product 12
#: + astype output 12 = 36. 48 is the conservative upper bound.
EQUALIZE_RGB_BYTES_PER_PIXEL = 48


def external_equalize_peak_bytes_per_pixel(channels: int = 3) -> int:
    """Conservative equalization peak B/px for the released-lifetime sequence."""
    c = int(channels)
    if c < 1:
        raise ExternalBudgetError(f"channels must be >= 1, got {channels!r}")
    copy = 4 * c
    mask_stage = copy + c + c + c + 1 + 8 + 4
    product_stage = copy + 4 * c + 4 * c
    return int(max(mask_stage, product_stage))


def external_batch_bytes(n_frames: int, positions: int) -> int:
    """Complete batch live-set bound: N-scaled + fixed per-position terms."""
    n = int(n_frames)
    pos = int(positions)
    if n < 1 or pos < 1:
        raise ExternalBudgetError(
            f"external batch bytes require n_frames>=1 and positions>=1, got "
            f"{n_frames!r}, {positions!r}"
        )
    return int(
        pos
        * (
            n * EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME
            + EXTERNAL_BATCH_FIXED_POSITION_BYTES
        )
    )

#: Finalization working set per patch pixel. The bounded
#: ``_compute_n_eff_bounded`` uses at most: n_eff/w1_sq f64 8 + sqrt f64 8 +
#: safe f64 8 + overflow/valid/bad/finite/negative bools 5 = 29; 40 leaves
#: headroom and covers the restore-shape copy for mono.
FINALIZE_WORKING_BYTES_PER_PIXEL = 40

#: Backwards-compatible public name: the truthful column-batch workspace.
REDUCTION_BYTES_PER_POSITION_FRAME = EXTERNAL_BATCH_BYTES_PER_POSITION_FRAME

#: Explicit external HOST model schema (not a disk model).
EXTERNAL_HOST_MODEL_SCHEMA = "zemosaic-external-host-components-v1"

#: Documented minimum batch: ONE interior tile row (its pixel-channel positions).
COLUMN_BATCH_MIN = 1

#: Cleanup margin on the spool peak (5 %, at least 1 MiB).
_CLEANUP_MARGIN_NUM = 5
_CLEANUP_MARGIN_DEN = 100
_CLEANUP_MARGIN_MIN_BYTES = 1 << 20

_UNKNOWN_DISK_TERMS = (
    "filesystem_block_rounding_bytes",
    "filesystem_metadata_journal_bytes",
    "page_cache_residency_bytes",
)

_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------------------
# Typed errors
# ---------------------------------------------------------------------------

class ExternalSpoolError(RuntimeError):
    """Base class for every external-working-set failure."""


class ExternalSpoolPathError(ExternalSpoolError, ValueError):
    """A caller-supplied path/component would escape the spool root."""


class ExternalSpoolStaleError(ExternalSpoolError):
    """An existing spool is not owned by (or not complete for) this attempt."""


class ExternalSpoolCorruptError(ExternalSpoolError):
    """A spool file/manifest is truncated, corrupted or inconsistent."""


class ExternalPayloadIntegrityError(ExternalSpoolCorruptError):
    """A spooled payload diverged from the trusted per-extent record (R2).

    Distinct, non-GPU-retryable corruption: it is routed into a dedicated
    quarantine by ``run_cell_prepare_once_external`` before any cleanup, so
    the whole attempt and its files are preserved for inspection. Ordinary
    ``ExternalSpoolCorruptError`` is not reclassified into this type.
    """


class ExternalSpoolWriteError(ExternalSpoolError):
    """Writing the spool failed (disk full, permission, I/O error)."""


class ExternalDiskShortfall(ExternalSpoolError):
    """A cell boundary refused to start: free space < the admitted envelope.

    Resumable: the run may be relaunched after freeing space; already-committed
    Cells remain valid and must not be recomputed.
    """

    resumable = True
    committed_cells_intact = True


class ExternalSpoolLiveOwnerError(ExternalSpoolError):
    """An existing spool is owned by a PROVABLY LIVE other owner (never steal)."""


class ExternalSpoolCommittedError(ExternalSpoolError):
    """The attempt belongs to a Cell already committed; clean it, do not reuse."""

    committed = True


class ExternalBudgetError(ExternalSpoolError, ValueError):
    """No admissible column batch fits the requested memory budget."""


class PrepareOnceCheckpointUnsupported(ExternalSpoolError):
    """A1 cannot preserve the legacy durable tile-checkpoint contract here."""


class ExternalGpuDurableContractError(ExternalSpoolError):
    """A durable GPU-frozen Cell cannot satisfy its frozen-GPU contract.

    Raised when a run is bound to a durable store whose frozen execution
    backend is ``"gpu"`` and GPU execution is refused or exhausted. In that
    mode ``run_store`` unconditionally rejects any ``backend_used="cpu"``
    commit, so degrading to sticky CPU would waste hours of CPU work and leave
    ``effective="cpu"`` checkpoints behind. Store-less calls keep their
    historical sticky-CPU fallback unchanged.
    """

    resumable = True
    committed_cells_intact = True

    def __init__(self, message: str, **fields) -> None:
        super().__init__(message)
        self.fields = dict(fields or {})


def _purge_external_gpu_pool(reason: str) -> dict | None:
    """Synchronize and purge unused CuPy pool blocks when CuPy is active.

    Never imports CuPy and never initializes CUDA when ``cupy`` is absent from
    ``sys.modules``. Also declines when ``_get_xp("gpu")`` is mocked to NumPy
    in unit tests. Never raises.
    """
    cp_mod = sys.modules.get("cupy")
    if cp_mod is None:
        return None
    try:
        xp_gpu = _get_xp("gpu")
    except Exception:  # noqa: BLE001
        return None
    if getattr(xp_gpu, "__name__", "") == "numpy":
        return None
    try:
        return zgm.gpu_cell_boundary_cleanup(cp_mod, reason=str(reason))
    except Exception:  # noqa: BLE001 - defensive; helper itself never raises
        return None


def _exc_chain_has_oom(exc: BaseException) -> bool:
    """True when ``exc`` or its cause/context chain is a CuPy OOM error."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        mod = (type(cur).__module__ or "").lower()
        if "cupy" in mod and type(cur).__name__ == "OutOfMemoryError":
            return True
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return False


def _validate_restored_tile_backend(
    cp_tile: dict,
    *,
    token: str,
    durable_gpu_required: bool,
    checkpoint_policy: str,
    cell_id: str,
    tile_index: int,
) -> tuple[str, bool]:
    """Validate a restored checkpoint tile's backend provenance.

    Returns ``(stored_effective, discard_for_gpu_recompute)``. Raises
    :class:`TileCheckpointIncompatible` when ``requested`` mismatches ``token``
    or when a durable GPU-frozen run sees a non-GPU effective tile under
    ``checkpoint_policy == "refuse_corrupt"``.
    """
    cp_backend = cp_tile.get("backend")
    if isinstance(cp_backend, dict):
        stored_req = str(cp_backend.get("requested") or "cpu")
        stored_eff = str(cp_backend.get("effective") or "cpu")
        if stored_req != str(token):
            raise ztcp.TileCheckpointIncompatible(
                "a stored tile was produced by requested backend "
                f"{stored_req!r} but this attempt requests {str(token)!r}; "
                "refusing to reuse a mixed-backend proof",
                reasons=[{
                    "section": "backend",
                    "stored": stored_req,
                    "current": str(token),
                }],
            )
    else:
        stored_eff = "cpu"
    if durable_gpu_required and stored_eff != "gpu":
        if str(checkpoint_policy) == "refuse_corrupt":
            raise ztcp.TileCheckpointIncompatible(
                "a stored tile checkpoint carries effective backend "
                f"{stored_eff!r} under a durable GPU-frozen run; refusing "
                "reuse that would violate the frozen GPU commit contract",
                reasons=[{
                    "section": "backend_effective",
                    "stored": stored_eff,
                    "current": "gpu",
                }],
            )
        logging.getLogger(__name__).warning(
            "ZeGrid: stored tile checkpoint for cell %s tile %s has effective "
            "backend %r under a durable GPU-frozen run; discarding and "
            "recomputing ONLY this tile on GPU",
            cell_id, tile_index, stored_eff,
        )
        return stored_eff, True
    return stored_eff, False


def _gpu02_device_key(probe):
    """Return comparable identity only for an unambiguous active device.

    A device name alone may identify several boards. Missing identity never
    authorizes growth; existing point-of-use and shrink guards still apply.
    """
    idx = probe.get("device_index")
    if type(idx) is not int or idx < 0 or probe.get("current_device_query_ok") is not True:
        return None
    for key in ("current_device_before", "current_device_after"):
        if type(probe.get(key)) is not int or probe[key] != idx:
            return None
    uid, pci = probe.get("uuid"), probe.get("pci_bus_id")
    if not any(isinstance(v, str) and v.strip() for v in (uid, pci)):
        return None
    return (idx, probe.get("device"), uid if isinstance(uid, str) else None,
            pci if isinstance(pci, str) else None)


def _resolve_durable_gpu_point_of_use(
    po_record: dict,
    *,
    cell_id: str,
    n_frames: int,
    interior_hw: tuple[int, int],
    channels: int,
    cur_column_batch: int,
    po_positions: int,
    orig_cap: int | None = None,
) -> int:
    """Clamp GPU ``column_batch`` (POSITIONS) on VRAM shortfall or fail closed.

    Used only when ``_durable_gpu_required`` is True and ``po_record["ok"]`` is
    False. Never enlarges ``cur_column_batch`` or ``orig_cap``, and never falls
    back to sticky CPU.
    """
    reason = str(po_record.get("reason") or "")
    budget_bytes = po_record.get("budget_bytes")
    residual = int(
        po_record.get("residual_bytes")
        or zgx.GPU_EXTERNAL_FIXED_RESIDUAL_BYTES
    )
    required_block = int(po_record.get("required_block_bytes") or 0)
    if (
        reason in ("vram_block_floor", "point_of_use_cap_not_admitted")
        and not isinstance(budget_bytes, bool)
        and isinstance(budget_bytes, int)
        and int(budget_bytes) > 0
    ):
        sub_cap = int(budget_bytes)
        if orig_cap is not None:
            sub_cap = min(int(orig_cap), sub_cap)
        sub_block_budget = max(0, sub_cap - residual)
        sub_pos = int(
            zgx.largest_device_block_positions(
                block_budget_bytes=sub_block_budget,
                n_frames=int(n_frames),
                interior_hw=(int(interior_hw[0]), int(interior_hw[1])),
                channels=int(channels),
            )
        )
        sub_pos = min(int(cur_column_batch), sub_pos)
        if sub_pos >= int(channels):
            po_record["durable_gpu_subbatch"] = {
                "from_positions": int(po_positions),
                "to_positions": int(sub_pos),
                "block_budget_bytes": int(sub_block_budget),
            }
            return int(sub_pos)
    raise ExternalGpuDurableContractError(
        f"durable GPU-frozen cell {cell_id!r} cannot execute on GPU at "
        f"point-of-use ({reason}: {po_record.get('detail')}); refusing "
        "uncommittable sticky-CPU fallback",
        cell_id=str(cell_id),
        reason=reason,
        detail=str(po_record.get("detail")),
        budget_bytes=(
            int(budget_bytes)
            if not isinstance(budget_bytes, bool)
            and isinstance(budget_bytes, int)
            else None
        ),
        required_block_bytes=required_block,
        residual_bytes=residual,
    )


def _retry_durable_gpu_oom(
    exc: BaseException,
    *,
    reduce_with_batch,
    cur_column_batch: int,
    channels: int,
    rejection_sink,
    sink_cp,
    cell_id: str,
    native_mode: bool = False,
) -> tuple[dict, int]:
    """Handle a classified GPU error under a durable GPU-frozen contract.

    Purges the CuPy pool and rolls back ``rejection_sink``. For CuPy OOM errors
    when ``cur_column_batch`` holds > 1 pixel, halves whole pixels up to 3
    times on ``backend="gpu"`` (never CPU). Raises
    :class:`ExternalGpuDurableContractError` if GPU execution still fails.

    ``native_mode`` (ZM-GPU-05 rework-c-1 point 8): when True the run uses the
    guarded native-GPU reductions WITHOUT a durable store; the error text names
    the native mode and what to do (disable the option or free VRAM) instead of
    the generic durable-GPU wording.
    """
    _purge_external_gpu_pool("external_gpu_error")
    if rejection_sink is not None:
        rejection_sink.rollback(sink_cp)
    _native = bool(native_mode)
    if not _exc_chain_has_oom(exc):
        raise ExternalGpuDurableContractError(
            (
                f"natively-GPU-required cell {cell_id!r} (gpu_native_reductions) "
                f"hit a non-OOM GPU runtime error ({type(exc).__name__}: {exc}); "
                "refusing CPU fallback; disable the native-GPU option or free "
                "VRAM"
            ) if _native else (
                f"durable GPU-frozen cell {cell_id!r} hit a non-OOM GPU runtime "
                f"error ({type(exc).__name__}: {exc}); refusing sticky-CPU fallback"
            ),
            cell_id=str(cell_id),
            reason=str(type(exc).__name__),
            detail=str(exc),
        ) from exc
    cur_px = max(1, int(cur_column_batch) // int(channels))
    next_batch = int(cur_column_batch)
    last_exc: BaseException = exc
    for _ in range(3):
        if cur_px <= 1:
            break
        cur_px = max(1, cur_px // 2)
        next_batch = int(cur_px * int(channels))
        _purge_external_gpu_pool("external_gpu_oom_retry")
        if rejection_sink is not None:
            rejection_sink.rollback(sink_cp)
        try:
            tile = reduce_with_batch(next_batch)
            return tile, next_batch
        except Exception as exc_retry:
            if not is_gpu_runtime_error(exc_retry):
                raise
            _purge_external_gpu_pool("external_gpu_error")
            if rejection_sink is not None:
                rejection_sink.rollback(sink_cp)
            last_exc = exc_retry
            if not _exc_chain_has_oom(exc_retry):
                raise ExternalGpuDurableContractError(
                    (
                        f"natively-GPU-required cell {cell_id!r} "
                        f"(gpu_native_reductions) hit a non-OOM GPU error during "
                        f"micro-batch retry ({type(exc_retry).__name__}: "
                        f"{exc_retry}); refusing CPU fallback; disable the "
                        "native-GPU option or free VRAM"
                    ) if _native else (
                        f"durable GPU-frozen cell {cell_id!r} hit a non-OOM GPU "
                        f"error during micro-batch retry "
                        f"({type(exc_retry).__name__}: {exc_retry})"
                    ),
                    cell_id=str(cell_id),
                    reason=str(type(exc_retry).__name__),
                    detail=str(exc_retry),
                ) from exc_retry
    raise ExternalGpuDurableContractError(
        (
            f"natively-GPU-required cell {cell_id!r} (gpu_native_reductions) "
            f"exhausted GPU micro-batch OOM retries (last_batch={next_batch}, "
            f"{type(last_exc).__name__}: {last_exc}); refusing CPU fallback; "
            "disable the native-GPU option or free VRAM"
        ) if _native else (
            f"durable GPU-frozen cell {cell_id!r} exhausted GPU micro-batch OOM "
            f"retries (last_batch={next_batch}, {type(last_exc).__name__}: "
            f"{last_exc}); refusing sticky-CPU fallback"
        ),
        cell_id=str(cell_id),
        reason=str(type(last_exc).__name__),
        detail=str(last_exc),
        last_column_batch=int(next_batch),
    ) from last_exc


# ---------------------------------------------------------------------------
# Small validators
# ---------------------------------------------------------------------------

def _require_int(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}={value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _require_component(value, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ExternalSpoolPathError(f"{name} must be a non-empty string")
    if "\x00" in value or "/" in value or "\\" in value:
        raise ExternalSpoolPathError(
            f"{name} must be a single path component (no separators): {value!r}"
        )
    if value in (".", "..") or os.path.isabs(value):
        raise ExternalSpoolPathError(f"{name} must not be '.'/'..'/absolute: {value!r}")
    if not _COMPONENT_RE.match(value):
        raise ExternalSpoolPathError(
            f"{name} contains unsupported characters: {value!r}"
        )
    return value


def _require_root(root) -> Path:
    if root is None:
        raise ExternalSpoolPathError("spool_root is required (never a hidden default)")
    path = Path(root)
    try:
        resolved = path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ExternalSpoolPathError(f"spool_root does not exist: {path}") from exc
    if not resolved.is_dir():
        raise ExternalSpoolPathError(f"spool_root is not a directory: {resolved}")
    return resolved


def _confined_child(root: Path, *parts: str) -> Path:
    child = root.joinpath(*parts)
    resolved = child.resolve(strict=False)
    if root != resolved and root not in resolved.parents:
        raise ExternalSpoolPathError(
            f"resolved path {resolved} escapes spool root {root}"
        )
    return child


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

def _canonical_json(payload) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _manifest_hash(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(_canonical_json(body)).hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    data = _canonical_json(payload)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _try_write_payload_quarantine_marker(spool, retained_tile_dir=None) -> bool:
    """Best-effort EXCLUSIVE write of the R2 payload-integrity quarantine marker.

    Uses ``open(path, "xb")`` (O_CREAT|O_EXCL) so it never follows or replaces
    an existing entry — including a third-party file or a broken symlink — and
    never clobbers a foreign file. Returns True ONLY when OUR marker was
    durably written; False on any failure (an occupied path — FileExistsError —
    an ENOSPC/IO error, a clock/serialization/fabrication error, or a logging
    failure), WITHOUT ever masking the primary error: the in-process
    quarantine holds regardless and the path-level :func:`_marker_present`
    guard still protects the attempt. The whole construction (path, payload,
    date, serialization, write) and every diagnostic ``logging`` call are
    protected inside the handler so no secondary exception can escape and
    replace the primary one.
    """
    path = None

    def _warn(message, path_str):
        try:
            logging.getLogger(__name__).warning(message, path_str)
        except Exception:  # noqa: BLE001 - a logging failure is never primary
            pass

    try:
        path = Path(spool.attempt_dir) / QUARANTINE_MARKER_NAME
        payload = {
            "schema": "zemosaic-a1-quarantine-v1",
            "cell_id": str(spool.cell_id),
            "attempt_id": str(spool.attempt_id),
            "retained_tile_dir": retained_tile_dir,
            "reason": "payload_integrity_mismatch",
            "created_unix_ns": int(time.time_ns()),
        }
        data = _canonical_json(payload)
        with open(path, "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        return True
    except FileExistsError:
        # An existing entry (a third party, or even a broken symlink) is never
        # followed or overwritten. This is NOT a successful write of our
        # marker: report non-persisted; the attempt is still protected by the
        # path-level marker-presence guard.
        _warn(
            "payload-integrity quarantine marker path already occupied, "
            "not overwritten: %s",
            str(path) if path is not None else "<unknown>",
        )
        return False
    except Exception:  # noqa: BLE001 - best effort, never mask the primary error
        _warn(
            "cannot persist payload-integrity quarantine marker %s",
            str(path) if path is not None else "<unknown>",
        )
        return False


def _marker_present(path) -> bool:
    """True when a quarantine marker entry exists at ``path`` (regular file or
    symlink, even a broken/dangling one); False ONLY on proven absence
    (``FileNotFoundError``). Any other inspection error returns True: never
    treat an uninspectable marker as absent, always protect.
    """
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True  # inspection uncertainty -> protect



# ---------------------------------------------------------------------------
# Spec / handles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExternalSpoolSpec:
    """Everything one Cell spool needs; no hidden defaults for geometry."""

    root: object
    n_frames: int
    height: int
    width: int
    channels: int = 3
    halo_px: int = 0
    tile_size: object | None = None
    cell_id: str = "cell"
    attempt_id: str = "attempt"
    frame_ids: tuple | None = None
    created_unix_ns: int | None = None
    # M4 transactional ownership. ``owner_token`` is an opaque run-level
    # identity; ``owner_record`` is the run-store owner document used by the
    # liveness predicate (never PID-only).
    owner_token: str | None = None
    owner_record: dict | None = None
    owner_liveness: object | None = None
    stale_policy: str = "discard"  # discard | refuse
    retain_on_failure: bool = False


@dataclass(frozen=True)
class TileSpool:
    """One written tile of the cell spool (paths + exact shapes)."""

    y0: int
    y1: int
    x0: int
    x1: int
    ey0: int
    ey1: int
    ex0: int
    ex1: int
    th: int
    tw: int
    images_path: str
    weights_path: str
    images_shape: tuple
    weights_shape: tuple
    images_bytes: int
    weights_bytes: int

    def to_dict(self) -> dict:
        return {
            "y0": int(self.y0), "y1": int(self.y1),
            "x0": int(self.x0), "x1": int(self.x1),
            "ey0": int(self.ey0), "ey1": int(self.ey1),
            "ex0": int(self.ex0), "ex1": int(self.ex1),
            "th": int(self.th), "tw": int(self.tw),
            "images_file": Path(self.images_path).name,
            "weights_file": Path(self.weights_path).name,
            "images_shape": [int(v) for v in self.images_shape],
            "weights_shape": [int(v) for v in self.weights_shape],
            "images_bytes": int(self.images_bytes),
            "weights_bytes": int(self.weights_bytes),
        }


# ---------------------------------------------------------------------------
# M4 — transactional attempt classification / stale-or-orphan handling
# ---------------------------------------------------------------------------

def _dir_bytes(path: Path) -> int:
    total = 0
    try:
        for entry in Path(path).rglob("*"):
            if entry.is_file():
                try:
                    total += int(entry.stat().st_size)
                except OSError:
                    pass
    except OSError:
        pass
    return int(total)


def _read_attempt_marker(attempt_dir: Path) -> dict | None:
    path = Path(attempt_dir) / SPOOL_OWNER_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - a missing/corrupt marker is stale
        return None
    return raw if isinstance(raw, dict) else None


def _owner_alive(record, liveness) -> bool:
    if record is None:
        return False
    if liveness is not None:
        try:
            return bool(liveness(record))
        except Exception:  # noqa: BLE001 - unprovable liveness is NOT alive
            return False
    try:
        from . import run_store as _run_store

        return bool(_run_store.owner_is_live(record))
    except Exception:  # noqa: BLE001
        return False


def _handle_existing_attempt(
    attempt_dir: Path,
    *,
    owner_token,
    owner_liveness,
    stale_policy: str,
) -> str:
    """Classify an existing attempt dir; return 'live' or 'discarded'.

    A committed attempt is never reused (raise); a same-owner incomplete
    attempt is discarded (a retry gets a fresh attempt); another owner's spool
    is only refused, never stolen.
    """
    marker = _read_attempt_marker(attempt_dir)
    if marker is None:
        if stale_policy == "refuse":
            raise ExternalSpoolStaleError(
                f"spool attempt has no valid owner marker: {attempt_dir}"
            )
        shutil.rmtree(attempt_dir, ignore_errors=True)
        return "discarded"
    state = str(marker.get("state") or "")
    if state == SPOOL_STATE_COMMITTED:
        raise ExternalSpoolCommittedError(
            f"spool attempt belongs to a committed Cell: {attempt_dir}"
        )
    existing_token = marker.get("owner_token")
    if owner_token is not None and existing_token == owner_token:
        if stale_policy == "refuse":
            raise ExternalSpoolStaleError(
                f"same-owner incomplete attempt is refused: {attempt_dir}"
            )
        shutil.rmtree(attempt_dir, ignore_errors=True)
        return "discarded"
    if _owner_alive(marker.get("owner_record"), owner_liveness):
        return "live"
    # Liveness that cannot be PROVEN from a recorded owner document is never
    # treated as death: stealing an unprovable owner's spool is forbidden.
    if marker.get("owner_record") is None:
        raise ExternalSpoolStaleError(
            "cannot prove the existing attempt owner is dead (no owner "
            f"record); refusing to steal it: {attempt_dir}"
        )
    if stale_policy == "refuse":
        raise ExternalSpoolStaleError(
            f"stale attempt from a dead owner is refused: {attempt_dir}"
        )
    shutil.rmtree(attempt_dir, ignore_errors=True)
    return "discarded"


def classify_attempt(attempt_dir, *, owner_liveness=None) -> dict:
    """Strict JSON-safe classification of ONE attempt directory."""
    path = Path(attempt_dir)
    marker = _read_attempt_marker(path)
    if marker is None:
        return {
            "path": str(path), "state": None, "owner_token": None,
            "cell_id": None, "attempt_id": None, "committed": False,
            "owner_alive": False, "has_manifest": (path / SPOOL_MANIFEST_NAME).exists(),
            "bytes": _dir_bytes(path),
        }
    state = str(marker.get("state") or "")
    return {
        "path": str(path),
        "state": state or None,
        "owner_token": marker.get("owner_token"),
        "cell_id": marker.get("cell_id"),
        "attempt_id": marker.get("attempt_id"),
        "committed": state == SPOOL_STATE_COMMITTED,
        "owner_alive": _owner_alive(marker.get("owner_record"), owner_liveness),
        "has_manifest": (path / SPOOL_MANIFEST_NAME).exists(),
        "bytes": _dir_bytes(path),
    }


def discard_stale_for_cell(
    root,
    cell_id: str,
    *,
    owner_token=None,
    owner_liveness=None,
    committed_cell_ids=(),
) -> dict:
    """Clean stale/orphan attempts of ONE Cell; never touch a live owner.

    A Cell already present in ``committed_cell_ids`` is authoritative: its
    leftover spool is cleaned WITHOUT touching the commit and MUST NOT be
    recomputed. A committed attempt is always cleaned. A same-owner incomplete
    attempt is discarded (fresh retry). Another live owner's attempt is skipped.
    """
    root_path = _require_root(root)
    cell = _require_component(cell_id, "cell_id")
    cell_dir = _confined_child(root_path, cell)
    report = {
        "schema": "zemosaic-zegrid-external-spool-scan-v1",
        "cell_id": cell,
        "committed_cell": cell in set(committed_cell_ids or ()),
        "attempts_seen": 0,
        "discarded_stale": 0,
        "discarded_same_owner": 0,
        "cleaned_committed": 0,
        "live_skipped": 0,
        "quarantine_preserved": 0,
        "bytes_freed": 0,
        "failures": [],
    }
    if not cell_dir.is_dir():
        return report
    for attempt in sorted(p for p in cell_dir.iterdir() if p.is_dir()):
        report["attempts_seen"] += 1
        if _marker_present(attempt / QUARANTINE_MARKER_NAME):
            # NEVER delete or recycle an attempt whose producer set was
            # quarantined while a provider thread may still hold references.
            report["quarantine_preserved"] += 1
            continue
        info = classify_attempt(attempt, owner_liveness=owner_liveness)
        state = info["state"]
        is_committed = bool(info["committed"] or report["committed_cell"])
        if is_committed:
            action = "cleaned_committed"
        elif owner_token is not None and info["owner_token"] == owner_token:
            action = "discarded_same_owner"
        elif info["owner_alive"]:
            action = "live_skipped"
        else:
            action = "discarded_stale"
        if action == "live_skipped":
            report["live_skipped"] += 1
            continue
        try:
            shutil.rmtree(attempt, ignore_errors=False)
            report[action] += 1
            report["bytes_freed"] += int(info["bytes"])
        except Exception as exc:  # noqa: BLE001 - accounted, never fatal
            report["failures"].append(
                {"path": str(attempt), "error": f"{type(exc).__name__}: {exc}"}
            )
    return report


def cleanup_after_commit(root, cell_id: str, *, owner_token=None) -> dict:
    """Post-commit spool cleanup for ONE Cell (commit is authoritative)."""
    report = discard_stale_for_cell(
        root,
        cell_id,
        owner_token=owner_token,
        committed_cell_ids=(cell_id,),
    )
    # M5: leave NO residue once every attempt of this Cell is gone. Only EMPTY
    # directories are pruned (rmdir never removes content), so a live/late
    # attempt or any foreign file blocks the prune instead of being destroyed.
    try:
        root_path = _require_root(root)
        cell_dir = root_path / str(cell_id)
        for candidate in (cell_dir, root_path):
            try:
                candidate.rmdir()
            except OSError:
                break
    except Exception:
        pass
    return report


def scan_spool_root(
    root,
    *,
    owner_token=None,
    owner_liveness=None,
    committed_cell_ids=(),
) -> dict:
    """Scan every Cell spool under ``root`` and clean stale/orphan attempts."""
    root_path = _require_root(root)
    totals = {
        "schema": "zemosaic-zegrid-external-spool-scan-root-v1",
        "cells_scanned": 0,
        "attempts_seen": 0,
        "discarded_stale": 0,
        "discarded_same_owner": 0,
        "cleaned_committed": 0,
        "live_skipped": 0,
        "quarantine_preserved": 0,
        "bytes_freed": 0,
        "failures": [],
    }
    try:
        cell_dirs = sorted(p for p in root_path.iterdir() if p.is_dir())
    except OSError as exc:
        totals["failures"].append({"path": str(root_path), "error": str(exc)})
        return totals
    for cell_dir in cell_dirs:
        totals["cells_scanned"] += 1
        report = discard_stale_for_cell(
            root_path,
            cell_dir.name,
            owner_token=owner_token,
            owner_liveness=owner_liveness,
            committed_cell_ids=committed_cell_ids,
        )
        for key in (
            "attempts_seen", "discarded_stale", "discarded_same_owner",
            "cleaned_committed", "live_skipped", "quarantine_preserved",
            "bytes_freed",
        ):
            totals[key] += int(report.get(key, 0))
        totals["failures"].extend(report.get("failures", []))
    return totals


# ---------------------------------------------------------------------------
# Per-frame preparation (ONE authoritative body for legacy and pipeline)
# ---------------------------------------------------------------------------

def prepare_external_frame(
    provider,
    p1: _Phase1,
    index: int,
    ey0: int,
    ey1: int,
    ex0: int,
    ex1: int,
    *,
    taper_kind: str,
    taper_px: float,
    taper_floor: float,
):
    """Prepare ONE extended tile frame exactly as the RAM path does.

    This is the SINGLE authoritative per-frame body: ``ExternalSpool.write_tile``
    (legacy, sequential) and the bounded two-producer pipeline call it. It keeps
    every cast, operation order, coefficient application, validity rule, taper
    and NaN rule unchanged. ``(None, None)`` means an inactive frame, for which
    the writer stores NaN images and zero weights (the historical scalar write).
    """
    i = int(index)
    c = int(p1.channels)
    th = int(ey1) - int(ey0)
    tw = int(ex1) - int(ex0)
    if not p1.norm_active[i]:
        return None, None
    raw_tile, pre_valid = provider.get_tile(
        i, int(ey0), int(ey1), int(ex0), int(ex1)
    )
    a = p1.coefficients[i]
    src64 = raw_tile.astype(np.float64)
    transformed = np.empty((th, tw, c), dtype=np.float64)
    for ch in range(c):
        transformed[:, :, ch] = a[ch, 0] * src64[:, :, ch] + a[ch, 1]
    with np.errstate(over="ignore", invalid="ignore"):
        transformed32 = transformed.astype(np.float32)
    finite_all = np.all(np.isfinite(transformed32), axis=-1)
    post_valid = pre_valid & finite_all
    frame = np.empty((th, tw, c), dtype=np.float32)
    frame[:] = np.nan
    frame[post_valid] = transformed32[post_valid]
    if taper_kind == "footprint":
        taper = make_footprint_taper(
            post_valid, feather_px=taper_px, floor=taper_floor
        ).astype(np.float32)
    else:
        taper = np.ones((th, tw), dtype=np.float32)
    wrow = np.where(post_valid, taper, np.float32(0.0)).astype(np.float32)
    return frame, wrow


class TileWriteSession:
    """ONE open tile payload (geometry, memmaps, publish/abort).

    The stale-directory refusal, extended geometry, memmap dtypes/shapes and the
    partial-tile cleanup are authoritative here so the legacy writer and the
    preparation pipeline can never diverge.
    """

    def __init__(self, *, spool: "ExternalSpool", y0: int, y1: int, x0: int,
                 x1: int, halo_px: int, n_frames=None, channels=None,
                 write_window_bytes=None, proof=None) -> None:
        self._proof = proof
        self.spool = spool
        self.y0 = int(y0)
        self.y1 = int(y1)
        self.x0 = int(x0)
        self.x1 = int(x1)
        self.ey0 = max(0, int(y0) - int(halo_px))
        self.ey1 = min(int(spool.height), int(y1) + int(halo_px))
        self.ex0 = max(0, int(x0) - int(halo_px))
        self.ex1 = min(int(spool.width), int(x1) + int(halo_px))
        self.th = int(self.ey1 - self.ey0)
        self.tw = int(self.ex1 - self.ex0)
        self.tile_dir = spool._tile_dir(y0, x0)
        if self.tile_dir.exists():
            raise ExternalSpoolStaleError(
                f"tile spool directory already exists: {self.tile_dir}"
            )
        if write_window_bytes is None:
            self.tile_dir.mkdir(parents=True, exist_ok=False)
        self.images_path = self.tile_dir / IMAGES_NAME
        self.weights_path = self.tile_dir / WEIGHTS_NAME
        self.images = None
        self.weights = None
        self._published = False
        self._closed = False
        self._n_frames = int(n_frames if n_frames is not None else spool.n_frames)
        self._channels = int(channels if channels is not None else spool.channels)
        # Windowed-write state (bounded A1 NPY write). When write_window_bytes
        # is set, both payload files are pre-created at full size with a NumPy
        # written header and NO integral mapping; frames are then stored window
        # by window through write_frame(). Both file handles are closed before
        # any window change or publication, so no mapping ever overlaps another,
        # even transiently.
        self._windowed = False
        self._max_frames_per_window = None
        self._im_fh = None
        self._w_fh = None
        self._cur_window = None
        self._data_start_images = 0
        self._data_start_weights = 0
        self._frame_bytes_images = 0
        self._frame_bytes_weights = 0
        self._written_indices = None
        self._frames_in_window = 0
        self._im_identity = None
        self._w_identity = None
        self._quarantined = False
        # Trusted identity (dev/ino) of the tile directory this session
        # created, captured before any payload exists (windowed path). Used by
        # the creation-failure handler to remove only the proven owned, empty
        # directory.
        self._tile_dir_identity = None
        if write_window_bytes is not None:
            try:
                self._open_windowed_payload(write_window_bytes)
                if proof is not None:
                    proof.bind(self)
            except ExternalSpoolCorruptError as exc:
                if proof is not None:
                    self._preserve_integrity_failure(exc)
                raise
        else:
            try:
                n = self._n_frames
                self.images = np.lib.format.open_memmap(
                    self.images_path, mode="w+", dtype=np.float32,
                    shape=(n, self.th, self.tw, self._channels),
                )
                self.weights = np.lib.format.open_memmap(
                    self.weights_path, mode="w+", dtype=np.float32,
                    shape=(n, self.th, self.tw),
                )
            except BaseException:
                # A partially opened payload must not leave a mapping behind.
                self._release_mapping(self.images)
                self._release_mapping(self.weights)
                self.images = self.weights = None
                shutil.rmtree(self.tile_dir, ignore_errors=True)
                raise

    def _open_windowed_payload(self, write_window_bytes) -> None:
        """Pre-create both NPY payloads at full size, with no mapping.

        Refuses explicitly (ExternalBudgetError) before creating any file or
        mapping when the budget cannot hold even one contribution. The maximum
        number of contributions per window is computed on the cumulative useful
        envelope images+weights float32 over the real extended geometry and
        channels.
        """
        if (
            isinstance(write_window_bytes, bool)
            or not isinstance(write_window_bytes, (int, np.integer))
            or write_window_bytes < 1
        ):
            raise ValueError(
                f"write_window_bytes must be an int >= 1, got {write_window_bytes!r}"
            )
        wb = int(write_window_bytes)
        bytes_per_frame = int(self.th) * int(self.tw) * (
            4 * int(self._channels) + 4
        )
        max_frames = wb // bytes_per_frame
        if max_frames < 1:
            raise ExternalBudgetError(
                "write_window_bytes budget cannot hold one frame contribution "
                f"({bytes_per_frame} B needed, {wb} B budget)"
            )
        # A refused budget must leave no tile or change in cleanup policy.
        self.tile_dir.mkdir(parents=True, exist_ok=False)
        # Capture the trusted identity of the tile directory this constructor
        # created, before any payload exists. On a later creation failure with
        # both payloads confirmed absent, only this same empty directory may be
        # removed; any replacement (incl. renamed-aside + recreated), foreign
        # entry, inspection/removal error or uncertainty is preserved +
        # quarantined.
        self._tile_dir_identity = _lstat_dir_identity(self.tile_dir)
        self.spool._used_w1 = True
        self._max_frames_per_window = int(max_frames)
        n = self._n_frames
        try:
            _result_images = _npy_create_full_file(
                self.images_path,
                (n, self.th, self.tw, self._channels),
                np.float32,
            )
            # _npy_create_full_file returns (data_start, identity). Refuse if
            # identity cannot be proven: no fallback to None.
            if not isinstance(_result_images, tuple) or len(_result_images) != 2:
                raise ExternalSpoolCorruptError(
                    "windowed images payload creation did not return identity"
                )
            self._data_start_images, self._im_identity = _result_images
            if self._im_identity is None:
                raise ExternalSpoolCorruptError(
                    "windowed images payload identity unverifiable at creation"
                )
            # R4: register the first payload before the second is created, so
            # a second-NPY failure leaves an owned, unchanged partial tile
            # backed by a registry proof: it may be cleaned (registry dropped)
            # without quarantining the attempt.
            self.spool.register_windowed_payload(
                self.images_path, self._im_identity
            )
            _result_weights = _npy_create_full_file(
                self.weights_path,
                (n, self.th, self.tw),
                np.float32,
            )
            if not isinstance(_result_weights, tuple) or len(_result_weights) != 2:
                raise ExternalSpoolCorruptError(
                    "windowed weights payload creation did not return identity"
                )
            self._data_start_weights, self._w_identity = _result_weights
            if self._w_identity is None:
                raise ExternalSpoolCorruptError(
                    "windowed weights payload identity unverifiable at creation"
                )
            self.spool.register_windowed_payload(
                self.weights_path, self._w_identity
            )
            self._frame_bytes_images = (
                int(self.th) * int(self.tw) * int(self._channels) * 4
            )
            self._frame_bytes_weights = int(self.th) * int(self.tw) * 4
            # Track which frame indices have been written (completeness at publish).
            self._written_indices = bytearray(self._n_frames)
            self._frames_in_window = 0
            # Open both verified handles: lstat + open + fstat identity check
            # on the actually-opened descriptor. Patches to builtins.open are
            # intercepted because we use the builtin open() primitive.
            self._im_fh = _open_verified(self.images_path, self._im_identity)
            self._w_fh = _open_verified(self.weights_path, self._w_identity)
            self._windowed = True
        except BaseException:
            # Close any handles opened so far; no mapping or handle survives a
            # failed creation.
            self._window_close_files()
            if not self._quarantined:
                images_path = Path(self.images_path)
                weights_path = Path(self.weights_path)
                # Distinguish confirmed absence from inspection failure via
                # lstat: FileNotFoundError = absent; any other OSError is an
                # inspection error -> uncertainty -> preserve + quarantine.
                im_presence = _path_presence(images_path)
                w_presence = _path_presence(weights_path)
                if im_presence == "error" or w_presence == "error":
                    # Cannot confirm presence/absence: preserve + quarantine,
                    # never delete; the original exception is re-raised below.
                    self._mark_quarantined()
                elif im_presence == "present" and w_presence == "absent":
                    # R4: failure creating the second NPY (weights). Clean only
                    # the first (images) payload, and only when it is proven
                    # owned and unchanged, the second payload is absent, and the
                    # tile dir holds no unexpected entry. Unregister (no stale
                    # registry) and do NOT quarantine: subsequent spool cleanup
                    # remains permitted. The original exception is re-raised
                    # below.
                    reg = self.spool._windowed_payloads.get(str(images_path))
                    if reg is None:
                        # Unowned partial payload: preserve, quarantine.
                        self._mark_quarantined()
                    elif not self.spool._scan_owned_tile_dir(self.tile_dir):
                        # Unexpected entry in the tile dir: preserve, quarantine.
                        self._mark_quarantined()
                    else:
                        try:
                            self.spool._guard_windowed(images_path, reg[0])
                        except ExternalSpoolCorruptError:
                            # Replaced/altered/unreadable first payload:
                            # preserve, quarantine.
                            self._mark_quarantined()
                        else:
                            try:
                                images_path.unlink()
                            except FileNotFoundError:
                                pass  # proven absence
                            except OSError:
                                # IO failure during removal: preserve,
                                # quarantine.
                                self._mark_quarantined()
                            else:
                                removed = False
                                try:
                                    self.tile_dir.rmdir()
                                    removed = True
                                except OSError:
                                    # Leave the (now empty) tile dir for
                                    # cleanup to remove; keep it registered
                                    # so cleanup does not treat it as an
                                    # intruder.
                                    pass
                                if removed:
                                    self.spool._unregister_tile(self.tile_dir)
                elif im_presence == "present" or w_presence == "present":
                    # Any other partial state is ambiguous: preserve everything,
                    # quarantine on suspect content, never blindly delete.
                    try:
                        if not self.spool._scan_owned_tile_dir(self.tile_dir):
                            self._mark_quarantined()
                    except OSError:
                        self._mark_quarantined()
                else:
                    # Both payloads confirmed absent (e.g. the first NPY
                    # creation failed before creating either file). Only a
                    # proven owned, empty tile directory (the one this
                    # constructor created, verified via non-following lstat)
                    # may be removed. Any replacement (including renamed-aside
                    # plus recreated empty directory), foreign entry,
                    # inspection/removal error or uncertainty is preserved +
                    # quarantined. The exact original exception is re-raised
                    # below regardless.
                    if self._tile_dir_identity is None:
                        self._mark_quarantined()
                    else:
                        try:
                            lst = os.lstat(self.tile_dir)
                        except Exception:
                            self._mark_quarantined()
                        else:
                            import stat as _stat
                            cur = (int(lst.st_dev), int(lst.st_ino))
                            empty = None
                            try:
                                empty = len(os.listdir(self.tile_dir)) == 0
                            except OSError:
                                empty = None
                            if (
                                not _stat.S_ISDIR(lst.st_mode)
                                or cur != self._tile_dir_identity
                                or empty is None
                                or not empty
                            ):
                                self._mark_quarantined()
                            else:
                                try:
                                    self.tile_dir.rmdir()
                                except OSError:
                                    self._mark_quarantined()
            raise

    # -- windowed writes --------------------------------------------------
    def _window_close_files(self) -> None:
        """Close both open windowed file handles (never leave them open).

        Both closes are attempted even if one fails; the primary (first)
        error is propagated and never masked at cleanup.
        """
        close_errors = []
        if self._im_fh is not None:
            try:
                self._im_fh.flush()
            except Exception as exc:  # noqa: BLE001 - captured, not masked
                close_errors.append(("images_flush", exc))
            try:
                self._im_fh.close()
            except Exception as exc:  # noqa: BLE001 - captured, not masked
                close_errors.append(("images_close", exc))
            self._im_fh = None
        if self._w_fh is not None:
            try:
                self._w_fh.flush()
            except Exception as exc:  # noqa: BLE001 - captured, not masked
                close_errors.append(("weights_flush", exc))
            try:
                self._w_fh.close()
            except Exception as exc:  # noqa: BLE001 - captured, not masked
                close_errors.append(("weights_close", exc))
            self._w_fh = None
        self._cur_window = None
        if close_errors:
            # Propagate the primary (first) error; do not mask it.
            raise close_errors[0][1]

    def _rotate_window(self) -> None:
        """Flush and close both file handles, then reopen for the next window.

        Both handles are closed before reopening: no mapping overlap,
        even transiently. Flush errors are accumulated and the primary
        error is propagated. Before reopening, the file identity is
        verified: a replaced or truncated payload raises
        :class:`ExternalSpoolCorruptError`.
        """
        assert self._im_fh is not None and self._w_fh is not None
        close_errors = []
        try:
            self._im_fh.flush()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("images_flush", exc))
        try:
            self._w_fh.flush()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("weights_flush", exc))
        try:
            self._im_fh.close()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("images_close", exc))
        try:
            self._w_fh.close()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("weights_close", exc))
        self._im_fh = None
        self._w_fh = None
        if close_errors:
            # Propagate the primary (first) error; do not mask it.
            raise close_errors[0][1]
        # Verify identity before reopening: refuse if payload was replaced.
        cur_im = _stable_file_identity(self.images_path)
        cur_w = _stable_file_identity(self.weights_path)
        if cur_im is None or cur_w is None:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed payload file identity became unverifiable before "
                f"rotation: {self.images_path} / {self.weights_path}"
            )
        if cur_im != self._im_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed images payload was replaced or modified before "
                f"rotation: {self.images_path}"
            )
        if cur_w != self._w_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed weights payload was replaced or modified before "
                f"rotation: {self.weights_path}"
            )
        # Reopen both verified payloads for the next window.
        try:
            self._im_fh = _open_verified(self.images_path, self._im_identity)
            self._w_fh = _open_verified(self.weights_path, self._w_identity)
        except ExternalSpoolCorruptError:
            self._mark_quarantined()
            raise
        self._frames_in_window = 0

    def _mark_quarantined(self) -> None:
        """Mark the spool attempt as quarantined in memory and durably.

        Sets the in-memory quarantine flag on the spool BEFORE any durable
        marker attempt, then tries to write QUARANTINE_MARKER_NAME. Never
        deletes anything; best-effort marker write must not mask the primary
        error. If the marker cannot be written (e.g. ENOSPC), the in-memory
        flag still prevents cleanup.
        """
        self._quarantined = True
        self.spool._quarantined = True
        if self._proof is not None:
            # R2a owns the exclusive marker; do not overwrite a prior marker.
            return
        try:
            _atomic_json(
                self.spool.attempt_dir / QUARANTINE_MARKER_NAME,
                {
                    "schema": "zemosaic-a1-quarantine-v1",
                    "cell_id": str(self.spool.cell_id),
                    "attempt_id": str(self.spool.attempt_id),
                    "reason": "identity_mismatch",
                    "created_unix_ns": int(time.time_ns()),
                },
            )
        except Exception:  # noqa: BLE001 - marking must not mask primary error
            pass

    def _verify_identity_before_write(self) -> None:
        """Verify both payload files still match their creation identity.

        Called before every write_frame and before rotation/reopen. If a file
        has been replaced or truncated externally, refuse immediately rather
        than writing into a third-party file. Checks both the path (lstat) and
        the live file descriptor (fstat) so that patches to builtins.open
        that redirect the opened descriptor are detected.
        """
        if self._im_identity is None or self._w_identity is None:
            return
        # Path-level check (lstat, no symlink following).
        cur_im = _stable_file_identity(self.images_path)
        cur_w = _stable_file_identity(self.weights_path)
        if cur_im is None or cur_w is None:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed payload file identity became unverifiable before "
                f"write: {self.images_path} / {self.weights_path}"
            )
        if cur_im != self._im_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed images payload was replaced or modified before "
                f"write: {self.images_path}"
            )
        if cur_w != self._w_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed weights payload was replaced or modified before "
                f"write: {self.weights_path}"
            )
        # Live file-descriptor check (fstat on the actually-opened handle).
        # Detects patches to builtins.open that return a different fd.
        if self._im_fh is not None:
            fd_im = _fstat_identity(self._im_fh.fileno())
            if fd_im is None or fd_im != self._im_identity:
                self._mark_quarantined()
                raise ExternalSpoolCorruptError(
                    f"windowed images fd identity diverged from creation: "
                    f"{self.images_path}"
                )
        if self._w_fh is not None:
            fd_w = _fstat_identity(self._w_fh.fileno())
            if fd_w is None or fd_w != self._w_identity:
                self._mark_quarantined()
                raise ExternalSpoolCorruptError(
                    f"windowed weights fd identity diverged from creation: "
                    f"{self.weights_path}"
                )

    def write_frame(self, index: int, frame, weights) -> None:
        """Store ONE prepared frame at its original index using bounded windows.

        Only usable when ``write_window_bytes`` was supplied (windowed mode).
        Frames are written at their original index via raw offset writes into
        the pre-created NPY payloads. Before every write, the stable file
        identity is verified against creation: a replaced or truncated payload
        raises :class:`ExternalSpoolCorruptError` and nothing is written.

        After ``_max_frames_per_window`` frames have been written since the
        last open, both file handles are flushed and closed and the payloads
        are reopened for the next window, so no mapping ever overlaps another,
        even transiently. No per-frame ``tobytes()`` copy and no per-frame
        ``fsync()``: data is written directly from the array buffer and
        flushed after each frame and before closing the handles. Inactive frames
        (``frame is None``) store NaN images and zero weights.

        Shape is validated exactly (images ``(th, tw, channels)``,
        weights ``(th, tw)``) before writing. The write counters must match
        the expected byte count for both images and weights before the index
        is counted as written; otherwise the error propagates and the tile is
        not published.
        """
        if not self._windowed:
            raise ExternalSpoolError(
                "write_frame requires windowed mode (write_window_bytes set)"
            )
        if self._closed or self._published:
            raise ExternalSpoolError("tile write session already closed")
        # Reject bool or non-int indices silently truncating.
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(
                f"frame index must be an int, got {type(index).__name__}={index!r}"
            )
        i = int(index)
        n = self._n_frames
        if i < 0 or i >= n:
            raise IndexError(
                f"frame index {i} outside [0, {n}) for windowed write"
            )
        if self._written_indices[i]:
            raise ExternalSpoolError(
                f"frame index {i} already written (duplicate contribution)"
            )
        # Verify identity before writing: refuse if payload was replaced.
        self._verify_identity_before_write()

        if frame is None:
            frame_img = np.full(
                (self.th, self.tw, self._channels), np.nan, dtype=np.float32
            )
            frame_w = np.zeros(
                (self.th, self.tw), dtype=np.float32
            )
        else:
            frame_img = np.ascontiguousarray(frame, dtype=np.float32)
            frame_w = np.ascontiguousarray(weights, dtype=np.float32)
            # Exact shape validation before writing.
            if frame_img.shape != (self.th, self.tw, self._channels):
                raise ExternalSpoolCorruptError(
                    f"images shape {frame_img.shape} != expected "
                    f"({self.th}, {self.tw}, {self._channels}) for frame {i}"
                )
            if frame_w.shape != (self.th, self.tw):
                raise ExternalSpoolCorruptError(
                    f"weights shape {frame_w.shape} != expected "
                    f"({self.th}, {self.tw}) for frame {i}"
                )

        im_offset = self._data_start_images + i * self._frame_bytes_images
        w_offset = self._data_start_weights + i * self._frame_bytes_weights
        assert self._im_fh is not None and self._w_fh is not None
        self._im_fh.seek(im_offset)
        n_written_im = self._im_fh.write(frame_img.data)
        self._w_fh.seek(w_offset)
        n_written_w = self._w_fh.write(frame_w.data)
        # Verify both write counters match expected byte counts before
        # counting the index. A short write must not be published.
        if n_written_im != self._frame_bytes_images:
            raise ExternalSpoolError(
                f"short write on images for frame {i}: wrote "
                f"{n_written_im} B, expected {self._frame_bytes_images} B"
            )
        if n_written_w != self._frame_bytes_weights:
            raise ExternalSpoolError(
                f"short write on weights for frame {i}: wrote "
                f"{n_written_w} B, expected {self._frame_bytes_weights} B"
            )
        self._im_fh.flush()
        self._w_fh.flush()
        if self._proof is not None:
            start = time.perf_counter()
            self._proof.table.record(i, frame_img, frame_w)
            self._proof.stats["record_s"] += time.perf_counter() - start
            self._proof.stats["recorded_frames"] += 1
        self._written_indices[i] = 1
        self._frames_in_window += 1
        # Window rotation: close both before opening the next window.
        if self._frames_in_window >= self._max_frames_per_window:
            self._rotate_window()

    def _read_npy_header_only(self, path: Path, expected_identity: dict | None = None) -> tuple:
        """Read only the NPY header (magic + array header 1.0) without mmap.

        Returns ``(shape, dtype, data_offset)``. Never loads the payload stack.
        Refuses Fortran-order arrays and versions other than 1.0.
        Opens the file through a verified descriptor (lstat + open + fstat
        identity check) so a substituted third-party file cannot be read.
        """
        fh = _open_verified(path, expected_identity)
        try:
            version = np_format.read_magic(fh)
            if version != (1, 0):
                raise ExternalSpoolCorruptError(
                    f"unsupported NPY version {version} for {path}"
                )
            shape, fortran_order, dtype = np_format.read_array_header_1_0(fh)
            if bool(fortran_order):
                raise ExternalSpoolCorruptError(
                    f"Fortran-order NPY refused for {path}"
                )
            data_offset = int(fh.tell())
        finally:
            fh.close()
        return tuple(int(s) for s in shape), np.dtype(dtype), data_offset

    def _windowed_publish_files(self) -> TileSpool:
        """Publish a windowed tile: integrity checks, close both, return handle.

        Before publication:
        * every one of the N frame indices must have been written exactly once
          (None/inactive frames included as NaN/zero contributions);
        * both payload files still match their creation identity (no
          replacement/truncation between creation and publication);
        * both NPY files exist at their full expected size;
        * both NPY headers (read header-only, no mmap, no full-stack load)
          match the expected shape/dtype/offset.
        Both file handles are flushed and closed before the handle is returned;
        no mapping overlaps publication. On any failure, both closes are
        attempted, nothing is added to ``_tiles``, and the primary error
        propagates.
        """
        n = self._n_frames
        expected_images_bytes = (
            self._data_start_images + n * self._frame_bytes_images
        )
        expected_weights_bytes = (
            self._data_start_weights + n * self._frame_bytes_weights
        )

        # Completeness: every index must have been written exactly once.
        if int(sum(self._written_indices)) != n:
            missing = [i for i in range(n) if not self._written_indices[i]]
            raise ExternalSpoolError(
                f"windowed tile publish: {len(missing)} unwritten frame "
                f"index(es) {missing[:8]}{'...' if len(missing) > 8 else ''}"
            )

        # Verify identity before publishing: refuse if payload was replaced.
        cur_im = _stable_file_identity(self.images_path)
        cur_w = _stable_file_identity(self.weights_path)
        if cur_im is None or cur_w is None:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed payload file identity became unverifiable before "
                f"publish: {self.images_path} / {self.weights_path}"
            )
        if cur_im != self._im_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed images payload was replaced or modified before "
                f"publish: {self.images_path}"
            )
        if cur_w != self._w_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed weights payload was replaced or modified before "
                f"publish: {self.weights_path}"
            )

        # Live file-descriptor check before publishing: detects patches to
        # builtins.open that redirected the opened descriptor.
        if self._im_fh is not None:
            fd_im = _fstat_identity(self._im_fh.fileno())
            if fd_im is None or fd_im != self._im_identity:
                self._mark_quarantined()
                raise ExternalSpoolCorruptError(
                    f"windowed images fd identity diverged before publish: "
                    f"{self.images_path}"
                )
        if self._w_fh is not None:
            fd_w = _fstat_identity(self._w_fh.fileno())
            if fd_w is None or fd_w != self._w_identity:
                self._mark_quarantined()
                raise ExternalSpoolCorruptError(
                    f"windowed weights fd identity diverged before publish: "
                    f"{self.weights_path}"
                )

        # Verify both payload files exist at full size before closing.
        images_path = self.images_path
        weights_path = self.weights_path
        for path, expected in (
            (images_path, expected_images_bytes),
            (weights_path, expected_weights_bytes),
        ):
            if not path.exists():
                raise ExternalSpoolError(
                    f"windowed tile publish: missing payload file {path}"
                )
            actual = int(path.stat().st_size)
            if actual != expected:
                raise ExternalSpoolError(
                    f"windowed tile publish: {path.name} size {actual} B "
                    f"!= expected {expected} B"
                )

        # Flush both files; capture errors but still attempt both closes.
        close_errors = []
        assert self._im_fh is not None and self._w_fh is not None
        try:
            self._im_fh.flush()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("images_flush", exc))
        try:
            self._w_fh.flush()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("weights_flush", exc))
        try:
            self._im_fh.close()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("images_close", exc))
        try:
            self._w_fh.close()
        except Exception as exc:  # noqa: BLE001 - captured, not masked
            close_errors.append(("weights_close", exc))
        self._im_fh = None
        self._w_fh = None
        if close_errors:
            # Propagate the primary (first) error; never mask it at cleanup.
            raise close_errors[0][1]

        # Validate NPY headers are readable and consistent (header-only read,
        # no mmap, no full-stack payload load). Open through verified
        # descriptors so a substituted third-party file cannot be read, and
        # re-verify path identity after reading both headers before publish.
        try:
            im_shape, im_dtype, im_offset = self._read_npy_header_only(
                images_path, self._im_identity
            )
            w_shape, w_dtype, w_offset = self._read_npy_header_only(
                weights_path, self._w_identity
            )
        except Exception as exc:  # noqa: BLE001 - typed below
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: cannot read NPY header: {exc}"
            ) from exc
        # Re-verify path identity after reading both headers: a file substituted
        # between the two reads must not be published.
        cur_im = _stable_file_identity(images_path)
        cur_w = _stable_file_identity(weights_path)
        if cur_im is None or cur_w is None:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed payload file identity became unverifiable before "
                f"publish: {images_path} / {weights_path}"
            )
        if cur_im != self._im_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed images payload was replaced before publish: "
                f"{images_path}"
            )
        if cur_w != self._w_identity:
            self._mark_quarantined()
            raise ExternalSpoolCorruptError(
                "windowed weights payload was replaced before publish: "
                f"{weights_path}"
            )
        if tuple(im_shape) != (n, self.th, self.tw, self._channels):
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: images shape "
                f"{tuple(im_shape)} != expected "
                f"({n}, {self.th}, {self.tw}, {self._channels})"
            )
        if im_dtype != np.dtype(np.float32):
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: images dtype {im_dtype} "
                f"!= float32"
            )
        if im_offset != self._data_start_images:
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: images data offset {im_offset} "
                f"!= expected {self._data_start_images}"
            )
        if tuple(w_shape) != (n, self.th, self.tw):
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: weights shape "
                f"{tuple(w_shape)} != expected "
                f"({n}, {self.th}, {self.tw})"
            )
        if w_dtype != np.dtype(np.float32):
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: weights dtype {w_dtype} "
                f"!= float32"
            )
        if w_offset != self._data_start_weights:
            raise ExternalSpoolCorruptError(
                f"windowed tile publish: weights data offset {w_offset} "
                f"!= expected {self._data_start_weights}"
            )

        handle = TileSpool(
            y0=self.y0, y1=self.y1, x0=self.x0, x1=self.x1,
            ey0=self.ey0, ey1=self.ey1, ex0=self.ex0, ex1=self.ex1,
            th=self.th, tw=self.tw,
            images_path=str(images_path),
            weights_path=str(weights_path),
            images_shape=(n, self.th, self.tw, self.channels),
            weights_shape=(n, self.th, self.tw),
            images_bytes=int(images_path.stat().st_size),
            weights_bytes=int(weights_path.stat().st_size),
        )
        self._closed = True
        self._published = True
        self.spool._tiles.append(handle)
        return handle

    @property
    def n_frames(self) -> int:
        return int(self._n_frames)

    @property
    def channels(self) -> int:
        return int(self._channels)

    @staticmethod
    def _release_mapping(arr) -> None:
        """Flush and CLOSE one memmap before any directory deletion.

        ``del`` alone is not deterministic: caller closures/loop variables can
        keep the mapping alive, which on Windows blocks ``rmtree`` (WinError
        32). The mapping is explicitly closed here.
        """
        if arr is None:
            return
        try:
            arr.flush()
        except Exception:  # noqa: BLE001 - cleanup must not mask the error
            pass
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:  # noqa: BLE001
                pass

    def publish(self) -> TileSpool:
        if self._published or self._closed:
            raise ExternalSpoolError("tile write session already closed")
        if self._windowed:
            if self._proof is not None:
                self._proof.check(self)
                self._proof.table.seal()
            return self._windowed_publish_files()
        images, weights = self.images, self.weights
        try:
            images.flush()
            weights.flush()
            n = int(images.shape[0])
            handle = TileSpool(
                y0=self.y0, y1=self.y1, x0=self.x0, x1=self.x1,
                ey0=self.ey0, ey1=self.ey1, ex0=self.ex0, ex1=self.ex1,
                th=self.th, tw=self.tw,
                images_path=str(self.images_path),
                weights_path=str(self.weights_path),
                images_shape=(n, self.th, self.tw, self.channels),
                weights_shape=(n, self.th, self.tw),
                images_bytes=int(self.images_path.stat().st_size),
                weights_bytes=int(self.weights_path.stat().st_size),
            )
        except BaseException:
            # Keep the session OPEN so the caller's abort() can close the
            # mappings and remove the partial tile. Never mark it closed here.
            raise
        self._release_mapping(images)
        self._release_mapping(weights)
        self.images = self.weights = None
        self._closed = True
        self._published = True
        self.spool._tiles.append(handle)
        del images, weights
        return handle

    def _preserve_integrity_failure(self, exc):
        self._quarantined = self.spool._quarantined = True
        try:
            self.close_without_delete()
        except Exception:  # retain the primary mismatch even on close failure
            pass
        if not isinstance(exc, ExternalPayloadIntegrityError):
            raise ExternalPayloadIntegrityError(str(exc)) from exc

    def abort_failed_write(self, exc):
        if self._proof is not None and isinstance(
            exc, (ExternalSpoolCorruptError, ReceiptError)
        ):
            self._preserve_integrity_failure(exc)
        else:
            self.abort()

    def abort(self) -> None:
        """Drop this tile; a partial payload must never survive an attempt.

        Idempotent and STILL effective after a FAILED publish(): the session is
        only marked closed on real success, and the mappings are closed before
        ``rmtree`` so a Windows proxy sees no open handle.
        When the attempt is quarantined (identity mismatch detected), the tile
        directory is NOT removed: the suspect files must be preserved.
        Before any deletion, the W1 ownership guard verifies each payload is
        still the verified regular file created at initialization.
        """
        if self._published:
            raise ExternalSpoolError("cannot abort a published tile")
        if getattr(self, "_aborted", False):
            return
        self._aborted = True
        if self._windowed:
            self._window_close_files()
            # W1 guard before deleting: scan the tile dir for unexpected
            # files or identity mismatches; never remove a suspect payload.
            if not self._quarantined:
                if not self.spool._scan_owned_tile_dir(self.tile_dir):
                    # Suspect content: quarantine and preserve the tile dir.
                    self._mark_quarantined()
                    self._closed = True
                    return
                shutil.rmtree(self.tile_dir, ignore_errors=True)
                # Only unregister if the directory was actually removed
                # (proven absence via lstat). If it still exists (e.g. files
                # could not be unlinked), keep registered so cleanup can handle
                # it rather than treating it as an intruder.
                try:
                    os.lstat(self.tile_dir)
                except FileNotFoundError:
                    self.spool._unregister_tile(self.tile_dir)
                except OSError:
                    pass
            self._closed = True
            return
        images, weights = self.images, self.weights
        self.images = self.weights = None
        self._release_mapping(images)
        self._release_mapping(weights)
        del images, weights
        shutil.rmtree(self.tile_dir, ignore_errors=True)
        self._closed = True

    def close_without_delete(self) -> None:
        """Release the memmaps WITHOUT deleting a payload still referenced.

        Used only when a producer survived the drain deadline: the Cell fails
        and the provider set is quarantined, so deleting anything it may still
        touch would be a use-after-free.
        """
        if self._closed:
            return
        if self._windowed:
            self._window_close_files()
            self._closed = True
            return
        images, weights = self.images, self.weights
        self.images = self.weights = None
        self._release_mapping(images)
        self._release_mapping(weights)
        del images, weights
        self._closed = True


# ---------------------------------------------------------------------------
# Spool writer / lifecycle
# ---------------------------------------------------------------------------

class ExternalSpool:
    """Owns ONE ``<root>/<cell_id>/<attempt_id>`` spool directory.

    The attempt directory is created fresh and stamped with an owner marker.
    Any pre-existing non-empty attempt directory is REFUSED as stale: a later
    attempt never silently reuses another attempt's (possibly partial) data.
    Tiles are written, validated, reduced and discarded one at a time, so the
    on-disk spool peak is exactly ONE worst tile, not the whole Cell.
    """

    def __init__(self, spec: ExternalSpoolSpec) -> None:
        if not isinstance(spec, ExternalSpoolSpec):
            raise ValueError(f"expected ExternalSpoolSpec, got {type(spec).__name__}")
        self.root = _require_root(spec.root)
        self.cell_id = _require_component(spec.cell_id, "cell_id")
        self.attempt_id = _require_component(spec.attempt_id, "attempt_id")
        self.n_frames = _require_int(spec.n_frames, "n_frames", minimum=1)
        self.height = _require_int(spec.height, "height", minimum=1)
        self.width = _require_int(spec.width, "width", minimum=1)
        self.channels = _require_int(spec.channels, "channels", minimum=1)
        self.halo_px = _require_int(spec.halo_px, "halo_px")
        self.tile_size = spec.tile_size
        if spec.frame_ids is not None:
            ids = tuple(str(v) for v in spec.frame_ids)
            if len(ids) != self.n_frames:
                raise ValueError("frame_ids length must equal n_frames")
            self.frame_ids = ids
        else:
            self.frame_ids = None
        self.created_unix_ns = int(spec.created_unix_ns or time.time_ns())
        self.owner_token = spec.owner_token
        self.owner_record = (None if spec.owner_record is None else dict(spec.owner_record))
        self._owner_liveness = spec.owner_liveness
        self.stale_policy = str(spec.stale_policy)
        if self.stale_policy not in ("discard", "refuse"):
            raise ValueError("stale_policy must be 'discard' or 'refuse'")
        self.retain_on_failure = bool(spec.retain_on_failure)
        self._tiles: list[TileSpool] = []
        self._finalized = False
        self._cleaned = False
        self.state = SPOOL_STATE_WRITING
        # W1 ownership invariant: registry of successfully created windowed
        # payloads with their fstat identities (dev/ino/size), plus an
        # in-memory quarantine flag set BEFORE any durable marker attempt.
        self._windowed_payloads: dict[str, tuple[dict, Path]] = {}
        # Tile directories created by this spool (owned tile dirs). Tracked
        # so that cleanup/abort/discard can verify content before deletion.
        self._owned_tile_dirs: set[str] = set()
        self._quarantined = False
        # True once this attempt has used W1 (windowed writes). Legacy pure
        # spools never set this and keep the historical cleanup behavior.
        self._used_w1 = False
        # W1 metadata ownership proofs: small scoped proofs (dev/ino/size +
        # content sha256) captured from the trusted creation/write of each
        # attempt metadata file (ATTEMPT, phases.log, manifest.json). Cleanup
        # verifies these proofs instead of trusting the path, so
        # replaced/unowned/altered metadata is refused even for same-size edits
        # or byte-identical replacements.
        self._metadata_proofs: dict[str, dict] = {}

        cell_dir = _confined_child(self.root, self.cell_id)
        self.cell_dir = cell_dir
        if cell_dir.is_dir():
            for _sibling in cell_dir.iterdir():
                if (
                    _sibling.is_dir()
                    and _marker_present(_sibling / QUARANTINE_MARKER_NAME)
                ):
                    raise ExternalSpoolLiveOwnerError(
                        "refusing to create/retry a cell spool attempt while "
                        f"a quarantined sibling attempt exists: {_sibling}"
                    )
        attempt_dir = _confined_child(cell_dir, self.attempt_id)
        if attempt_dir.exists():
            if any(attempt_dir.iterdir()):
                resolved = _handle_existing_attempt(
                    attempt_dir,
                    owner_token=self.owner_token,
                    owner_liveness=self._owner_liveness,
                    stale_policy=self.stale_policy,
                )
                if resolved == "live":
                    raise ExternalSpoolLiveOwnerError(
                        f"spool attempt {attempt_dir} belongs to a provably "
                        "live owner; refusing to steal it"
                    )
            else:
                attempt_dir.rmdir()
        attempt_dir.mkdir(parents=True, exist_ok=False)
        self.attempt_dir = attempt_dir
        marker = {
            "schema": SPOOL_SCHEMA,
            "cell_id": self.cell_id,
            "attempt_id": self.attempt_id,
            "created_unix_ns": int(self.created_unix_ns),
            "n_frames": int(self.n_frames),
            "height": int(self.height),
            "width": int(self.width),
            "channels": int(self.channels),
            "halo_px": int(self.halo_px),
            "state": SPOOL_STATE_WRITING,
            "owner_token": self.owner_token,
            "owner_record": self.owner_record,
        }
        _atomic_json(attempt_dir / SPOOL_OWNER_NAME, marker)
        self._record_metadata_proof(self.attempt_dir / SPOOL_OWNER_NAME)

    # -- transactional state -------------------------------------------------
    def mark_state(self, state: str) -> dict:
        if state not in SPOOL_STATES:
            raise ValueError(f"unknown spool state {state!r}")
        if self._cleaned:
            raise ExternalSpoolStaleError("spool already cleaned")
        marker_path = self.attempt_dir / SPOOL_OWNER_NAME
        # Verify the trusted previous proof BEFORE mutating the marker: an
        # unowned or replaced ATTEMPT (even a byte-identical copy on a new
        # inode) must be refused and quarantined, never silently overwritten.
        if not self._verify_metadata_proof(marker_path):
            self._quarantine_and_raise(
                ExternalSpoolLiveOwnerError(
                    f"refusing to update attempt marker: ownership proof failed "
                    f"(replaced or unowned): {marker_path}"
                )
            )
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ExternalSpoolCorruptError(
                f"cannot read attempt marker {marker_path}"
            ) from exc
        marker["state"] = str(state)
        marker["updated_unix_ns"] = int(time.time_ns())
        _atomic_json(marker_path, marker)
        # Legitimate rewrite of the attempt marker: refresh the ownership proof
        # so a later cleanup sees the current, producer-authored file instead of
        # refusing a real legitimate update.
        self._record_metadata_proof(marker_path)
        self.state = str(state)
        return marker

    def mark_ready(self) -> dict:
        return self.mark_state(SPOOL_STATE_READY)

    def mark_committed(self) -> dict:
        return self.mark_state(SPOOL_STATE_COMMITTED)

    # -- lifecycle ----------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.attempt_dir / SPOOL_MANIFEST_NAME

    def finalize_manifest(
        self,
        *,
        taper_kind: str,
        taper_px: float,
        taper_floor: float,
    ) -> dict:
        if self._cleaned:
            raise ExternalSpoolStaleError("spool already cleaned")
        manifest_path = self.manifest_path
        # Verify the trusted previous proof BEFORE mutating: never clobber an
        # unowned, replaced, symlinked or uninspectable manifest. Only
        # confirmed absence (lstat FileNotFoundError) permits first creation;
        # a present path (regular file, or a symlink — even dangling) must
        # already be owned by this trusted producer, and inspection
        # uncertainty fails closed. Path.exists() is deliberately not used: it
        # follows symlinks and reports a dangling link as absent.
        mp = _path_presence(manifest_path)
        if mp != "absent" and (
            mp == "error" or not self._verify_metadata_proof(manifest_path)
        ):
            self._quarantine_and_raise(
                ExternalSpoolLiveOwnerError(
                    f"refusing to write manifest: ownership proof failed "
                    f"(replaced, unowned, symlinked or uninspectable): "
                    f"{manifest_path}"
                )
            )
        tiles = [t.to_dict() for t in self._tiles]
        manifest = {
            "schema": SPOOL_SCHEMA,
            "cell_id": self.cell_id,
            "attempt_id": self.attempt_id,
            "created_unix_ns": int(self.created_unix_ns),
            "n_frames": int(self.n_frames),
            "height": int(self.height),
            "width": int(self.width),
            "channels": int(self.channels),
            "halo_px": int(self.halo_px),
            "frame_ids": list(self.frame_ids) if self.frame_ids else None,
            "taper": {
                "kind": str(taper_kind),
                "px": float(taper_px),
                "floor": float(taper_floor),
            },
            "tile_size": (
                None if self.tile_size is None else list(_tile_dims(self.tile_size))
            ),
            "dtypes": {"images": "float32", "weights": "float32"},
            "tiles": tiles,
            "tile_count": len(tiles),
            "images_bytes": int(sum(t["images_bytes"] for t in tiles)),
            "weights_bytes": int(sum(t["weights_bytes"] for t in tiles)),
            "total_payload_bytes": int(
                sum(t["images_bytes"] + t["weights_bytes"] for t in tiles)
            ),
        }
        manifest["manifest_sha256"] = _manifest_hash(manifest)
        _atomic_json(manifest_path, manifest)
        self._record_metadata_proof(manifest_path)
        self._finalized = True
        return manifest

    def load_manifest(self) -> dict:
        path = self.manifest_path
        try:
            raw = path.read_bytes()
        except FileNotFoundError as exc:
            raise ExternalSpoolCorruptError(
                f"spool manifest is missing: {path}"
            ) from exc
        try:
            manifest = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - typed corruption
            raise ExternalSpoolCorruptError(
                f"spool manifest is not valid JSON: {path}"
            ) from exc
        if not isinstance(manifest, dict):
            raise ExternalSpoolCorruptError("spool manifest must be a JSON object")
        if manifest.get("schema") != SPOOL_SCHEMA:
            raise ExternalSpoolCorruptError(
                f"spool manifest schema {manifest.get('schema')!r} != {SPOOL_SCHEMA!r}"
            )
        expected = manifest.get("manifest_sha256")
        actual = _manifest_hash(manifest)
        if not isinstance(expected, str) or expected != actual:
            raise ExternalSpoolCorruptError(
                "spool manifest SHA-256 mismatch (truncated/corrupted manifest)"
            )
        return manifest

    def _guard_windowed(self, path: Path, expected_identity: dict | None = None) -> None:
        """Common W1 ownership guard: refuse if path is not a verified regular file.

        Checks lstat (no symlink), stat.S_ISREG, and dev/ino/size against the
        creation identity when supplied. On any mismatch sets the in-memory
        quarantine flag and raises ExternalSpoolCorruptError.
        """
        try:
            lst = os.lstat(path)
        except Exception:
            self._quarantined = True
            raise ExternalSpoolCorruptError(
                f"windowed payload path unverifiable (lstat): {path}"
            )
        import stat as _stat
        if not _stat.S_ISREG(lst.st_mode):
            self._quarantined = True
            raise ExternalSpoolCorruptError(
                f"windowed payload is not a regular file (symlink or special): {path}"
            )
        identity = {
            "dev": int(lst.st_dev),
            "ino": int(lst.st_ino),
            "size": int(lst.st_size),
        }
        if expected_identity is not None and identity != expected_identity:
            self._quarantined = True
            raise ExternalSpoolCorruptError(
                f"windowed payload identity diverged from creation: {path}"
            )

    def register_windowed_payload(self, path: Path, identity: dict) -> None:
        """Register a successfully created windowed payload with its identity.

        The spool owns this registry so that any later deletion (abort,
        discard_tile, cleanup, constructor failure) is guarded against
        third-party substitution. Also records the owning tile directory.
        """
        self._windowed_payloads[str(path)] = (dict(identity), path)
        try:
            self._owned_tile_dirs.add(str(Path(path).parent))
        except Exception:
            pass

    def _record_metadata_proof(self, path: Path) -> None:
        """Best-effort ownership proof for one attempt metadata file.

        Binds dev/ino/size plus content sha256 captured from a trusted
        producer write (attempt marker, phases.log, manifest.json). The proof
        is intentionally small and scoped to this spool attempt; cleanup
        compares against it instead of trusting the path, which detects atomic
        replacement (different inode), truncation (different size) and same-size
        in-place edits (different content hash).
        """
        try:
            lst = os.lstat(path)
        except Exception:
            return
        import stat as _stat
        if not _stat.S_ISREG(lst.st_mode):
            return
        try:
            raw = path.read_bytes()
        except Exception:
            return
        self._metadata_proofs[str(path)] = {
            "dev": int(lst.st_dev),
            "ino": int(lst.st_ino),
            "size": int(lst.st_size),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    def _verify_metadata_proof(self, path: Path) -> bool:
        """Verify one metadata file against its trusted creation proof.

        Returns False when the file is uninspectable, not a regular file
        (symlink/special), unowned (no trusted proof recorded), replaced
        (dev/ino mismatch), resized (size mismatch) or altered in place at the
        same size (content sha256 mismatch).
        """
        proof = self._metadata_proofs.get(str(path))
        if proof is None:
            return False
        try:
            lst = os.lstat(path)
        except Exception:
            return False
        import stat as _stat
        if not _stat.S_ISREG(lst.st_mode):
            return False
        if (
            int(lst.st_dev),
            int(lst.st_ino),
            int(lst.st_size),
        ) != (int(proof["dev"]), int(proof["ino"]), int(proof["size"])):
            return False
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() != proof["sha256"]:
                return False
        except Exception:
            return False
        return True

    def _scan_owned_tile_dir(self, tile_dir: Path) -> bool:
        """Scan one owned tile dir for unexpected files or identity mismatches.

        Returns True if the tile dir is clean (only verified payloads present),
        False if any suspect content was found (in which case the spool is
        quarantined and the dir must be preserved).
        """
        import stat as _stat
        try:
            entries = sorted(tile_dir.iterdir())
        except Exception:
            # Cannot inspect the directory: never treat as clean. Quarantine
            # and preserve so no third-party file is silently deleted.
            self._quarantined = True
            return False
        for entry in entries:
            name = entry.name
            if name in (IMAGES_NAME, WEIGHTS_NAME):
                reg = self._windowed_payloads.get(str(entry))
                if reg is None:
                    # Payload exists but was never registered: suspect.
                    self._quarantined = True
                    return False
                expected = reg[0]
                try:
                    lst = os.lstat(entry)
                except Exception:
                    self._quarantined = True
                    return False
                if not _stat.S_ISREG(lst.st_mode):
                    self._quarantined = True
                    return False
                identity = {
                    "dev": int(lst.st_dev),
                    "ino": int(lst.st_ino),
                    "size": int(lst.st_size),
                }
                if identity != expected:
                    self._quarantined = True
                    return False
            else:
                # Any file that is not one of our two payloads is suspect.
                self._quarantined = True
                return False
        return True

    def _scan_attempt_root(self, target: Path) -> None:
        """Scan the attempt root for unexpected entries before deletion.

        Only legitimate entries may exist:
        - SPOOL_OWNER_NAME (ATTEMPT) regular file
        - SPOOL_MANIFEST_NAME (manifest.json) regular file, only if finalized
        - Registered owned tile directories (verified contents)

        Anything else (unknown file, sub-directory even empty, fake tile,
        symlink, scan/stat error) causes quarantine and preservation.
        """
        import stat as _stat

        try:
            entries = sorted(target.iterdir())
        except Exception:
            self._quarantine_and_raise(
                ExternalSpoolLiveOwnerError(
                    f"cannot inspect attempt root {target}: inspection error"
                )
            )

        for entry in entries:
            name = entry.name

            # Legitimate spool metadata files.
            if name in (SPOOL_OWNER_NAME, PHASE_LOG_NAME):
                try:
                    lst = os.lstat(entry)
                except Exception:
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"cannot stat root entry {entry}: inspection error"
                        )
                    )
                if not _stat.S_ISREG(lst.st_mode):
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"root entry {name} is not a regular file"
                        )
                    )
                    # Proof must match the trusted producer write:
                    # replaced/unowned/altered metadata is refused even for
                    # same-size edits or byte-identical replacements.
                if not self._verify_metadata_proof(entry):
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"root entry {name} failed metadata ownership "
                            f"proof: {entry}"
                        )
                    )
                continue

            if name == SPOOL_MANIFEST_NAME:
                if not self._finalized:
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"manifest present but attempt not finalized: {entry}"
                        )
                    )
                try:
                    lst = os.lstat(entry)
                except Exception:
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"cannot stat root entry {entry}: inspection error"
                        )
                    )
                if not _stat.S_ISREG(lst.st_mode):
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"root entry {SPOOL_MANIFEST_NAME} is not a regular file"
                        )
                    )
                    # Finalized manifest must match the trusted proof.
                if not self._verify_metadata_proof(entry):
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"root entry {SPOOL_MANIFEST_NAME} failed metadata "
                            f"ownership proof: {entry}"
                        )
                    )
                continue

            # Legitimate registered tile directories. Use lstat (no symlink
            # following): a symlink here is never ours.
            if str(entry) in self._owned_tile_dirs:
                try:
                    lst = os.lstat(entry)
                except Exception:
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"cannot stat tile dir {entry}: inspection error"
                        )
                    )
                if not _stat.S_ISDIR(lst.st_mode):
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"registered tile dir {entry} is not a directory"
                        )
                    )
                if not self._scan_owned_tile_dir(entry):
                    # Suspect content found: quarantine and preserve.
                    self._quarantine_and_raise(
                        ExternalSpoolLiveOwnerError(
                            f"refusing to clean spool attempt with suspect tile "
                            f"content: {entry}"
                        )
                    )
                continue

            # Anything else is suspect.
            self._quarantine_and_raise(
                ExternalSpoolLiveOwnerError(
                    f"unexpected entry in attempt root: {entry}"
                )
            )

    def _quarantine_and_raise(self, exc: Exception) -> None:
        """Central quarantine: memory flag + best-effort durable marker, then raise.

        Single point for all W1 ownership failures so every refusal produces:
        - in-memory quarantine flag set,
        - best-effort durable QUARANTINE_MARKER_NAME write,
        - the original exception raised (never masked by marker write).
        """
        self._quarantined = True
        try:
            _atomic_json(
                self.attempt_dir / QUARANTINE_MARKER_NAME,
                {
                    "schema": "zemosaic-a1-quarantine-v1",
                    "cell_id": str(self.cell_id),
                    "attempt_id": str(self.attempt_id),
                    "reason": "ownership_mismatch",
                    "created_unix_ns": int(time.time_ns()),
                },
            )
        except Exception:
            pass
        raise exc

    def cleanup(self) -> None:
        """Delete the attempt directory (only inside the resolved root).

        Refuses when the spool is quarantined (W1 identity mismatch detected):
        the suspect files must be preserved even if the durable quarantine
        marker could not be written (e.g. ENOSPC).
        Before any deletion, scans the attempt root and owned tile dirs for
        unexpected files or identity mismatches; any suspect content causes
        quarantine and preservation of the entire attempt directory.
        """
        if self._cleaned:
            return
        if self._quarantined:
            raise ExternalSpoolLiveOwnerError(
                "refusing to clean a quarantined spool attempt: "
                f"{self.attempt_dir}"
            )
        target = self.attempt_dir.resolve(strict=False)
        if self.root not in target.parents:
            raise ExternalSpoolPathError(
                f"refusing to delete {target}: outside spool root {self.root}"
            )
        if _marker_present(target / QUARANTINE_MARKER_NAME):
            raise ExternalSpoolLiveOwnerError(
                "refusing to clean a quarantined attempt whose producer set "
                f"may still be live: {target}"
            )
        # Legacy pure spools (never used W1) keep the historical cleanup
        # behavior: no root inspection, just remove the attempt dir.
        if not self._used_w1:
            shutil.rmtree(target, ignore_errors=False)
            self._cleaned = True
            return
        # W1 spool: scan the attempt root (includes owned tile dirs) before deletion.
        self._scan_attempt_root(target)
        shutil.rmtree(target, ignore_errors=False)
        self._cleaned = True

    discard = cleanup

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.cleanup()
        except Exception:
            if exc is None:
                raise
        return False

    # -- tile writing -------------------------------------------------------
    def _tile_dir(self, y0: int, x0: int) -> Path:
        name = f"tile_y{int(y0):06d}_x{int(x0):06d}"
        return _confined_child(self.attempt_dir, name)

    def open_tile_writer(self, y0: int, y1: int, x0: int, x1: int, *,
                         halo_px: int, n_frames=None, channels=None,
                         write_window_bytes=None, proof=None):
        """Open ONE tile payload for writing (shared by legacy and pipeline).

        The authoritative tile geometry, paths, memmap shapes/dtypes and the
        stale-directory refusal live here exactly once. The caller owns the
        returned :class:`TileWriteSession` and must publish or abort it.

        When ``write_window_bytes`` is set, the tile payload is pre-created at
        full size with a NumPy NPY header and NO integral mapping; frames are
        stored window by window via :meth:`TileWriteSession.write_frame`.
        """
        return TileWriteSession(
            spool=self, y0=y0, y1=y1, x0=x0, x1=x1, halo_px=halo_px,
            n_frames=n_frames, channels=channels,
            write_window_bytes=write_window_bytes, proof=proof,
        )

    def write_tile(
        self,
        provider,
        p1: _Phase1,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        *,
        taper_kind: str,
        taper_px: float,
        taper_floor: float,
        halo_px: int,
        progress_callback=None,
        write_window_bytes=None,
        proof=None,
    ) -> TileSpool:
        """Prepare and spool ONE extended tile, frame by frame, exactly as RAM.

        When ``write_window_bytes`` is set, frames are stored through bounded
        windows (at most ``max_frames_per_window`` per window) with no integral
        mapping ever resident; both NPY files are closed before any window
        change or publication, so no mapping overlaps another even
        transiently.
        """
        n = int(p1.n_frames)
        try:
            session = self.open_tile_writer(
                y0, y1, x0, x1, halo_px=halo_px,
                n_frames=n, channels=int(p1.channels),
                write_window_bytes=write_window_bytes, proof=proof,
            )
        except OSError as exc:
            # The payload files themselves could not be created (disk full /
            # permissions). Typed exactly like the historical writer.
            raise ExternalSpoolWriteError(
                f"failed to write tile spool {self._tile_dir(y0, x0)}: {exc}"
            ) from exc
        try:
            if session._windowed:
                # Windowed writes: store each frame through write_frame(),
                # which bounds resident memory per window and closes both
                # file handles before changing windows / publishing.
                for i in range(n):
                    frame, wrow = prepare_external_frame(
                        provider, p1, i,
                        session.ey0, session.ey1, session.ex0, session.ex1,
                        taper_kind=taper_kind, taper_px=taper_px,
                        taper_floor=taper_floor,
                    )
                    session.write_frame(i, frame, wrow)
                    if progress_callback is not None:
                        try:
                            progress_callback({
                                "phase": "write",
                                "frame_current": int(i + 1),
                                "frame_total": int(n),
                                "frame_prepared": int(i + 1),
                                "producers_effective": 1,
                            })
                        except Exception:  # noqa: BLE001 - telemetry never fails
                            pass
                return session.publish()
            images = session.images
            weights = session.weights
            for i in range(n):
                frame, wrow = prepare_external_frame(
                    provider, p1, i,
                    session.ey0, session.ey1, session.ex0, session.ex1,
                    taper_kind=taper_kind, taper_px=taper_px,
                    taper_floor=taper_floor,
                )
                if frame is None:
                    images[i] = np.nan
                    weights[i] = 0.0
                else:
                    images[i] = frame
                    weights[i] = wrow
                if progress_callback is not None:
                    try:
                        progress_callback({
                            "phase": "write",
                            "frame_current": int(i + 1),
                            "frame_total": int(n),
                            "frame_prepared": int(i + 1),
                            "producers_effective": 1,
                        })
                    except Exception:  # noqa: BLE001 - telemetry never fails
                        pass
            return session.publish()
        except OSError as exc:
            images = weights = None
            del images, weights
            session.abort()
            raise ExternalSpoolWriteError(
                f"failed to write tile spool {session.tile_dir}: {exc}"
            ) from exc
        except BaseException as exc:
            # Preserve suspect payloads before any abort can discard them.
            images = weights = None
            del images, weights
            session.abort_failed_write(exc)
            raise

    def open_tile(self, handle: TileSpool):
        """Open + validate the tile payload; return read-only memmaps."""
        validate_tile(handle)
        try:
            images = np.load(handle.images_path, mmap_mode="r")
            weights = np.load(handle.weights_path, mmap_mode="r")
        except Exception as exc:  # noqa: BLE001 - typed corruption
            raise ExternalSpoolCorruptError(
                f"cannot open tile spool files for {handle.y0},{handle.x0}: {exc}"
            ) from exc
        return images, weights

    def discard_tile(self, handle: TileSpool) -> None:
        tile_dir = Path(handle.images_path).parent
        if self.attempt_dir.resolve(strict=False) not in tile_dir.resolve(
            strict=False
        ).parents:
            raise ExternalSpoolPathError(
                f"refusing to delete tile outside the attempt dir: {tile_dir}"
            )
        # W1 path selected by persistent flag (not by registry emptiness):
        # legacy pure spools keep the historical idempotent rmtree behavior.
        if not self._used_w1:
            shutil.rmtree(tile_dir, ignore_errors=True)
            return
        # W1 ownership guard: if this tile dir is not registered as an owned
        # payload, it no longer belongs to us (e.g. recreated after a prior
        # discard, or symlink). Proven absence is a no-op; anything else is
        # fail-closed (quarantine).
        tile_dir_str = str(tile_dir)
        if tile_dir_str not in self._owned_tile_dirs:
            try:
                lst = os.lstat(tile_dir)
            except FileNotFoundError:
                # Directory already removed (e.g. by a prior discard): no-op.
                return
            except Exception:
                self._quarantined = True
                try:
                    _atomic_json(
                        self.attempt_dir / QUARANTINE_MARKER_NAME,
                        {
                            "schema": "zemosaic-a1-quarantine-v1",
                            "cell_id": str(self.cell_id),
                            "attempt_id": str(self.attempt_id),
                            "reason": "ownership_mismatch",
                            "created_unix_ns": int(time.time_ns()),
                        },
                    )
                except Exception:
                    pass
                raise ExternalSpoolLiveOwnerError(
                    f"cannot stat tile dir {tile_dir}: inspection error"
                )
            import stat as _stat
            if not _stat.S_ISDIR(lst.st_mode):
                self._quarantined = True
                try:
                    _atomic_json(
                        self.attempt_dir / QUARANTINE_MARKER_NAME,
                        {
                            "schema": "zemosaic-a1-quarantine-v1",
                            "cell_id": str(self.cell_id),
                            "attempt_id": str(self.attempt_id),
                            "reason": "ownership_mismatch",
                            "created_unix_ns": int(time.time_ns()),
                        },
                    )
                except Exception:
                    pass
                raise ExternalSpoolLiveOwnerError(
                    f"tile dir {tile_dir} is not a directory"
                )
            # Path exists but is not registered as an owned payload: suspect.
            self._quarantined = True
            try:
                _atomic_json(
                    self.attempt_dir / QUARANTINE_MARKER_NAME,
                    {
                        "schema": "zemosaic-a1-quarantine-v1",
                        "cell_id": str(self.cell_id),
                        "attempt_id": str(self.attempt_id),
                        "reason": "ownership_mismatch",
                        "created_unix_ns": int(time.time_ns()),
                    },
                )
            except Exception:
                pass
            return
        # W1 ownership guard: before scanning, check the tile dir actually
        # exists via lstat. Proven absence (FileNotFoundError) is a no-op;
        # any other inspection error is fail-closed (quarantine).
        try:
            lst = os.lstat(tile_dir)
        except FileNotFoundError:
            # Directory already removed (e.g. by a prior discard): no-op.
            self._unregister_tile(tile_dir)
            return
        except Exception:
            self._quarantined = True
            try:
                _atomic_json(
                    self.attempt_dir / QUARANTINE_MARKER_NAME,
                    {
                        "schema": "zemosaic-a1-quarantine-v1",
                        "cell_id": str(self.cell_id),
                        "attempt_id": str(self.attempt_id),
                        "reason": "ownership_mismatch",
                        "created_unix_ns": int(time.time_ns()),
                    },
                )
            except Exception:
                pass
            raise ExternalSpoolLiveOwnerError(
                f"cannot stat tile dir {tile_dir}: inspection error"
            )
        import stat as _stat
        if not _stat.S_ISDIR(lst.st_mode):
            self._quarantined = True
            try:
                _atomic_json(
                    self.attempt_dir / QUARANTINE_MARKER_NAME,
                    {
                        "schema": "zemosaic-a1-quarantine-v1",
                        "cell_id": str(self.cell_id),
                        "attempt_id": str(self.attempt_id),
                        "reason": "ownership_mismatch",
                        "created_unix_ns": int(time.time_ns()),
                    },
                )
            except Exception:
                pass
            raise ExternalSpoolLiveOwnerError(
                f"tile dir {tile_dir} is not a directory"
            )
        # W1 ownership guard: scan the tile dir for unexpected files or
        # identity mismatches before deleting.
        if not self._scan_owned_tile_dir(tile_dir):
            # Suspect content: mark quarantined and preserve the tile dir.
            self._quarantined = True
            try:
                _atomic_json(
                    self.attempt_dir / QUARANTINE_MARKER_NAME,
                    {
                        "schema": "zemosaic-a1-quarantine-v1",
                        "cell_id": str(self.cell_id),
                        "attempt_id": str(self.attempt_id),
                        "reason": "ownership_mismatch",
                        "created_unix_ns": int(time.time_ns()),
                    },
                )
            except Exception:
                pass
            return
        shutil.rmtree(tile_dir, ignore_errors=True)
        # Only unregister if the directory was actually removed (proven
        # absence via lstat). If it still exists (e.g. files could not be
        # unlinked), keep registered so cleanup can handle it rather than
        # treating it as an intruder.
        try:
            os.lstat(tile_dir)
        except FileNotFoundError:
            self._unregister_tile(tile_dir)
        except OSError:
            pass

    def _unregister_tile(self, tile_dir: Path) -> None:
        """Unregister a tile dir and its two payloads from W1 registries.

        Called only after successful removal (rmtree) or proven absence.
        Never masks errors: if unregistration fails, the registries keep
        their previous state so the tile remains protected.
        """
        tile_dir_str = str(tile_dir)
        self._owned_tile_dirs.discard(tile_dir_str)
        images_path = str(tile_dir / IMAGES_NAME)
        weights_path = str(tile_dir / WEIGHTS_NAME)
        self._windowed_payloads.pop(images_path, None)
        self._windowed_payloads.pop(weights_path, None)


def validate_tile(handle: TileSpool) -> None:
    """Validate existence/shape/dtype/size of one tile payload (typed errors)."""
    for attr, expected_shape in (
        ("images_path", tuple(handle.images_shape)),
        ("weights_path", tuple(handle.weights_shape)),
    ):
        path = Path(getattr(handle, attr))
        if not path.exists():
            raise ExternalSpoolCorruptError(f"missing spool file: {path}")
        try:
            arr = np.load(path, mmap_mode="r")
            got_shape = tuple(int(v) for v in arr.shape)
            got_dtype = np.dtype(arr.dtype)
            file_size = int(path.stat().st_size)
            payload_end = int(arr.offset) + int(arr.nbytes)
        except ExternalSpoolError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ExternalSpoolCorruptError(
                f"unreadable spool file {path}: {exc}"
            ) from exc
        if got_shape != expected_shape:
            raise ExternalSpoolCorruptError(
                f"spool shape {got_shape} != expected {expected_shape} ({path})"
            )
        if got_dtype != np.dtype(np.float32):
            raise ExternalSpoolCorruptError(
                f"spool dtype {got_dtype} != float32 ({path})"
            )
        if file_size < payload_end:
            raise ExternalSpoolCorruptError(
                f"truncated spool file {path}: {file_size} B < {payload_end} B"
            )
        del arr


# ---------------------------------------------------------------------------
# Honest resource pricing
# ---------------------------------------------------------------------------

def _tile_geometry(
    height: int, width: int, tile_size, halo_px: int
) -> tuple[list[tuple[int, int, int, int, int, int]], int, int]:
    """All interior tiles with their extended bounds; max ext dims."""
    tiles = []
    max_th = max_tw = 0
    for (y0, y1, x0, x1) in _iter_tiles(height, width, tile_size):
        ey0 = max(0, y0 - halo_px)
        ey1 = min(height, y1 + halo_px)
        ex0 = max(0, x0 - halo_px)
        ex1 = min(width, x1 + halo_px)
        tiles.append((y0, y1, x0, x1, ey1 - ey0, ex1 - ex0))
        max_th = max(max_th, ey1 - ey0)
        max_tw = max(max_tw, ex1 - ex0)
    return tiles, max_th, max_tw


def _max_interior_width(tiles) -> int:
    best = 0
    for (y0, y1, x0, x1, _th, _tw) in tiles:
        best = max(best, int(x1) - int(x0))
    return best


def _positions_per_row(interior_width: int, channels: int) -> int:
    return int(interior_width) * int(channels)


def batch_positions_for(
    column_batch: int, interior_width: int, channels: int
) -> tuple[int, int]:
    """Return ``(rows_per_batch, cols_per_batch)`` for the 2D micro-block policy.

    A batch is ``rows_per_batch`` interior rows by ``cols_per_batch`` interior
    columns (``positions = rows * cols * channels``). When ``column_batch``
    covers at least one full row, whole rows are batched. When it is smaller
    than one full row, a single row is split into column chunks (blocks narrower
    than a row), each at least one pixel wide, so the reduction workspace is
    bounded below one full row.
    """
    c = _require_int(channels, "channels", minimum=1)
    iw = _require_int(interior_width, "interior_width", minimum=1)
    req = _require_int(column_batch, "column_batch", minimum=1)
    ppr = iw * c  # positions per full row
    if req >= ppr:
        return req // ppr, iw
    cols = max(1, req // c)  # whole pixels that fit the request
    return 1, cols


def resolve_column_batch(
    column_batch: int, *, interior_hw: tuple[int, int], channels: int,
) -> dict:
    """Resolve a requested column batch against the REAL interior surface.

    Single source of truth for the batch clamp: the host model, the pricing
    function and the published cell record all read this. ``< 1`` is rejected
    (``ExternalBudgetError``); a value merely LARGER than the tile interior is
    normalized, never refused (a resumed run may carry one that never had an
    effect). ``clamped`` is True only when the interior bound actually reduced
    the batch; ordinary row/pixel quantization is not a clamp.
    """
    req = _require_int(column_batch, "column_batch", minimum=1)
    ih = _require_int(interior_hw[0], "interior_height", minimum=1)
    iw = _require_int(interior_hw[1], "interior_width", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    rows, cols = batch_positions_for(req, iw, c)
    rows_eff = min(int(rows), ih)
    cols_eff = min(int(cols), iw)
    positions = int(rows_eff * cols_eff * c)
    return {
        "requested_column_batch": int(req),
        # ``effective_column_batch`` is expressed in POSITIONS (the same unit a
        # caller passes as ``column_batch``), i.e. the real interior surface.
        "effective_column_batch": positions,
        "rows_per_batch": int(rows_eff),
        "cols_per_batch": int(cols_eff),
        "batch_positions": positions,
        "unclamped_batch_positions": int(rows * cols * c),
        "column_batch_clamped": bool(rows_eff != rows or cols_eff != cols),
    }


def external_batch_live_bytes_per_position_frame(
    rejection: str = "winsorized_sigma_clip", combine: str = "mean"
) -> int:
    """Conservative worst simultaneous batch bytes per (position x frame).

    The value is the common live set plus the MAX of the rejection and combine
    variant terms (the two stages are sequential). It is a UPPER bound for every
    supported pair; the admission coefficient is the global worst case across
    all pairs (``EXTERNAL_BATCH_BYTES_PER_POSITION_FRAME``).
    """
    rej = str(rejection).strip().lower()
    comb = str(combine).strip().lower()
    if rej not in EXTERNAL_BATCH_REJECTION_BYTES_PER_POSITION_FRAME:
        raise ExternalBudgetError(
            f"unsupported rejection {rejection!r} for the external batch model"
        )
    if comb not in EXTERNAL_BATCH_COMBINE_BYTES_PER_POSITION_FRAME:
        raise ExternalBudgetError(
            f"unsupported combine {combine!r} for the external batch model"
        )
    return int(
        EXTERNAL_BATCH_COMMON_BYTES_PER_POSITION_FRAME
        + EXTERNAL_BATCH_REJECTION_BYTES_PER_POSITION_FRAME[rej]
        + EXTERNAL_BATCH_COMBINE_BYTES_PER_POSITION_FRAME[comb]
    )


def external_cell_host_components(
    *,
    n_frames: int,
    patch_hw: tuple[int, int],
    tile_hw: tuple[int, int],
    interior_hw: tuple[int, int],
    channels: int,
    column_batch: int,
    rejection_sink: bool = True,
    equalize_rgb: bool = False,
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
) -> dict:
    """Explicit, integer HOST-RAM components of ONE external Cell.

    Lifetime model (all values are the REAL arrays inspected in
    ``run_cell_streaming_external`` / ``reduce_spooled_tile`` / ``write_tile``):

    * ``persistent`` — result planes allocated BEFORE the tile loop and held
      until the durable commit releases them: science f32, weight_sum f64,
      valid_mask bool, surviving int64 over the full patch, plus support_w1/w2
      f64 over the patch. The dense rejection mask is added only when no
      bounded sink is used (the product path always supplies one).
    * ``write`` — while the persistent planes are live, one tile is prepared
      from the provider: the provider window (one full prepared RGB f32 frame
      + bool support over the patch), the per-frame transformed planes, and the
      taper/distance transform. The PREVIOUS tile's output planes are still
      referenced until the next reduction rebinds them, so they are included.
    * ``reduce`` — while the persistent planes are live, the tile-local output
      planes (four f32/f64/bool/int64 planes + interior support_w1/w2) and the
      column-batch workspace coexist.
    * ``finalize`` — n_eff_support f64 is allocated after the tile loop while
      the persistent planes are still live.

    The returned ``peak_bytes`` is ``max(write, reduce, finalize)``: the
    sub-phases are SEQUENTIAL within one Cell. Spool bytes are deliberately
    absent — they belong to the DISK contract, never to host RAM. Final mosaic
    assembly is a LATER, separately admitted phase and is absent too.
    """
    n = _require_int(n_frames, "n_frames", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    th, tw = int(tile_hw[0]), int(tile_hw[1])
    ih, iw = int(interior_hw[0]), int(interior_hw[1])
    for name, value in (("patch_h", ph), ("patch_w", pw), ("tile_h", th),
                        ("tile_w", tw), ("interior_h", ih), ("interior_w", iw)):
        if value < 1:
            raise ExternalBudgetError(
                f"external host model requires a positive {name}, got {value}"
            )
    req = _require_int(column_batch, "column_batch", minimum=1)
    sink = bool(rejection_sink)

    patch_px = ph * pw
    tile_px = th * tw
    interior_px = ih * iw

    persistent = patch_px * (
        c * RESULT_PLANE_BYTES_PER_POSITION + RESULT_SUPPORT_BYTES_PER_PIXEL
    )
    dense_rejection = (
        0 if sink else n * patch_px * c * REJECTION_MASK_BYTES_PER_POSITION_FRAME
    )
    persistent += dense_rejection
    # The finalization is a bounded exact sequence (see
    # ``_compute_n_eff_bounded``). It still holds the persistent planes, the
    # n_eff/sqrt/safe working buffers and boolean masks; request-aware
    # equalization adds its own full-patch overlap.
    finalize_working = patch_px * FINALIZE_WORKING_BYTES_PER_PIXEL
    finalize_equalize = (
        patch_px * EQUALIZE_RGB_BYTES_PER_PIXEL if bool(equalize_rgb) else 0
    )
    finalize_restore = 4 * patch_px if int(c) == 1 else 0
    finalize_total = (
        int(finalize_working) + int(finalize_equalize) + int(finalize_restore)
    )

    provider_window = patch_px * (4 * c + 1)
    write_tile = tile_px * (
        c * WRITE_TILE_BYTES_PER_PIXEL_CHANNEL + WRITE_TILE_AUX_BYTES_PER_PIXEL
    )
    reduce_tile = (
        tile_px * c * RESULT_PLANE_BYTES_PER_POSITION
        + interior_px * RESULT_SUPPORT_BYTES_PER_PIXEL
    )

    # ZM-M33 lot 1: a batch can never hold more positions than the interior
    # tile actually has (``batch_positions_for`` sizes rows from the request
    # alone). The clamp is RECORDED, not silent: the caller publishes
    # requested/effective/clamped in the cell record.
    resolved = resolve_column_batch(req, interior_hw=(ih, iw), channels=c)
    rows = resolved["rows_per_batch"]
    cols = resolved["cols_per_batch"]
    positions = resolved["batch_positions"]
    batch = external_batch_bytes(n, positions)

    first_write = persistent + provider_window + write_tile
    # The previous tile's outputs stay referenced through the next write_tile.
    write_phase = persistent + reduce_tile + provider_window + write_tile
    reduce_phase = persistent + reduce_tile + batch
    finalize = persistent + finalize_total
    peak = max(first_write, write_phase, reduce_phase, finalize)

    # ZM-ZEGRID-PEAK-ATTRIBUTION: the spool tile and the source windows are
    # MEMORY-MAPPED. Their resident file-backed pages count in the process
    # working set (Windows ``peak_wset``, Linux ``RssFile``/``VmRSS``) but they
    # are NOT owned memory and are deliberately not part of ``peak_bytes``.
    # They are named here, additively, so a working-set peak can be compared
    # honestly: ``peak_bytes`` prices OWNED arrays only.
    #
    # sc: the spool payload is ``images (n, th, tw, c) f32`` + ``weights
    # (n, th, tw) f32`` = ``4*c + 4`` bytes per pixel per frame. The WRITE phase
    # maps (and dirties) the extended tile; the REDUCE phase maps only the
    # interior rows/columns it actually reads. The mapping is released per
    # tile, so the per-tile surface bounds the simultaneous residency.
    bytes_per_px_frame = 4 * c + 4
    mapped_write = n * tile_px * bytes_per_px_frame
    mapped_read = n * interior_px * bytes_per_px_frame

    return {
        "schema": EXTERNAL_HOST_MODEL_SCHEMA,
        "observation_domain": "net_available",
        "n_frames": int(n),
        "patch_hw": [int(ph), int(pw)],
        "tile_hw": [int(th), int(tw)],
        "interior_hw": [int(ih), int(iw)],
        "channels": int(c),
        "column_batch": int(req),
        "requested_column_batch": int(resolved["requested_column_batch"]),
        "effective_column_batch": int(resolved["batch_positions"]),
        "column_batch_clamped": bool(resolved["column_batch_clamped"]),
        "rows_per_batch": int(rows),
        "cols_per_batch": int(cols),
        "batch_positions": int(positions),
        "batch_sample_bytes_per_position_frame": int(
            EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME
        ),
        "batch_fixed_position_bytes": int(
            EXTERNAL_BATCH_FIXED_POSITION_BYTES
        ),
        "batch_total_bytes": int(batch),
        "persistent_result_bytes": int(persistent),
        "dense_rejection_mask_bytes": int(dense_rejection),
        "finalize_n_eff_output_bytes": int(
            patch_px * RESULT_N_EFF_BYTES_PER_PIXEL
        ),
        "finalize_working_bytes": int(finalize_working),
        "finalize_equalize_bytes": int(finalize_equalize),
        "finalize_restore_copy_bytes": int(finalize_restore),
        "finalize_total_bytes": int(finalize_total),
        "equalize_rgb": bool(equalize_rgb),
        "rejection": str(rejection),
        "combine": str(combine),
        "batch_live_bound_bytes_per_position_frame": int(
            external_batch_live_bytes_per_position_frame(rejection, combine)
        ),
        "batch_bytes_per_position_frame": int(
            EXTERNAL_BATCH_BYTES_PER_POSITION_FRAME
        ),
        "provider_window_bytes": int(provider_window),
        "write_tile_bytes": int(write_tile),
        "reduce_tile_outputs_bytes": int(reduce_tile),
        "reduction_batch_bytes": int(batch),
        "phases": {
            "first_write": int(first_write),
            "write": int(write_phase),
            "reduce": int(reduce_phase),
            "finalize": int(finalize),
        },
        "reduce_fixed_bytes": int(persistent + reduce_tile),
        "fixed_peak_bytes": int(max(write_phase, finalize, first_write)),
        "peak_bytes": int(peak),
        # Spool/disk bytes are intentionally NOT a host component.
        "disk_bytes_in_host_peak": 0,
        # Mapped file-backed surface (diagnostic, additive, never in the peak):
        # these pages live in the WORKING SET but are not owned memory.
        "priced_domain": "owned_anonymous_live_arrays",
        "mapped_spool_bytes_per_tile_read": int(mapped_read),
        "mapped_spool_bytes_per_tile_write": int(mapped_write),
        "mapped_pages_in_host_peak": 0,
    }


def estimate_external_working_set(
    *,
    n_frames: int,
    height: int,
    width: int,
    channels: int,
    tile_size,
    halo_px: int,
    column_batch: int,
    equalize_rgb: bool = False,
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
) -> dict:
    """Pure, geometry-derived pricing of the external working set.

    Every term is explicit. Unknown terms are NAMED (never returned as zero).
    ``equalize_rgb`` / ``rejection`` / ``combine`` select the request-aware HOST
    components (finalization equalization overlap and batch live-set bound).
    """
    n = _require_int(n_frames, "n_frames", minimum=1)
    h = _require_int(height, "height", minimum=1)
    w = _require_int(width, "width", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    halo = _require_int(halo_px, "halo_px")
    req = _require_int(column_batch, "column_batch", minimum=1)
    tiles, max_th, max_tw = _tile_geometry(h, w, tile_size, halo)
    per_px_frame = 4 * c + 4  # images f32 + weights f32

    worst_tile_bytes = n * max_th * max_tw * per_px_frame
    cumulative_writes = int(
        sum(n * th * tw * per_px_frame for (_y0, _y1, _x0, _x1, th, tw) in tiles)
    )
    amplification = 1.0  # contiguous row slices: each payload byte read once

    max_iw = _max_interior_width(tiles)
    max_ih = max(int(y1 - y0) for (y0, y1, _x0, _x1, _th, _tw) in tiles)
    # ZM-M33 lot 1: a batch never exceeds the real interior surface. Pricing
    # and host components read the SAME resolved positions so the published
    # telemetry cannot disagree.
    resolved = resolve_column_batch(req, interior_hw=(max_ih, max_iw), channels=c)
    rows = resolved["rows_per_batch"]
    cols = resolved["cols_per_batch"]
    positions = resolved["batch_positions"]
    reduction_bytes = external_batch_bytes(n, positions)

    # Inherent O(tile_area) planes: per-tile outputs + support, plus the
    # interior rejection block for one tile (only when no bounded sink is used).
    tile_area = max_th * max_tw
    output_bytes = tile_area * c * (4 + 8 + 1 + 8) + max_th * max_tw * 16
    rejection_block_bytes = n * tile_area * c
    host = external_cell_host_components(
        n_frames=n,
        patch_hw=(h, w),
        tile_hw=(max_th, max_tw),
        interior_hw=(max_ih, max_iw),
        channels=c,
        column_batch=req,
        rejection_sink=True,
        equalize_rgb=bool(equalize_rgb),
        rejection=str(rejection),
        combine=str(combine),
    )

    cleanup_margin = max(
        _CLEANUP_MARGIN_MIN_BYTES,
        (worst_tile_bytes * _CLEANUP_MARGIN_NUM) // _CLEANUP_MARGIN_DEN,
    )
    return {
        "schema": "zemosaic-zegrid-external-pricing-v1",
        "geometry": {
            "n_frames": n, "height": h, "width": w, "channels": c,
            "tile_size": None if tile_size is None else int(tile_size),
            "halo_px": halo, "tile_count": len(tiles),
            "max_extent_hw": [int(max_th), int(max_tw)],
            "max_interior_width": int(max_iw),
        },
        "ram": {
            "reduction_workspace_bytes": int(reduction_bytes),
            "column_batch": int(req),
            "requested_column_batch": int(resolved["requested_column_batch"]),
            "effective_column_batch": int(resolved["batch_positions"]),
            "column_batch_clamped": bool(resolved["column_batch_clamped"]),
            "rows_per_batch": int(rows),
            "cols_per_batch": int(cols),
            "batch_positions": int(positions),
            "positions_per_row": int(_positions_per_row(max_iw, c)),
            "bytes_per_position_frame": int(
                EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME
            ),
            "fixed_position_bytes": int(
                EXTERNAL_BATCH_FIXED_POSITION_BYTES
            ),
            "batch_total_bytes": int(reduction_bytes),
            "tile_output_temporaries_bytes": int(
                host["reduce_tile_outputs_bytes"]
            ),
            "rejection_block_bytes_if_dense": int(rejection_block_bytes),
            "persistent_result_bytes": int(host["persistent_result_bytes"]),
            "provider_window_bytes": int(host["provider_window_bytes"]),
            "write_tile_bytes": int(host["write_tile_bytes"]),
            "host_peak_bytes": int(host["peak_bytes"]),
            "host_fixed_peak_bytes": int(host["fixed_peak_bytes"]),
            "host_reduce_fixed_bytes": int(host["reduce_fixed_bytes"]),
            # ZM-ZEGRID-PEAK-ATTRIBUTION: what the peak does and does not price.
            "priced_domain": "owned_anonymous_live_arrays",
            "mapped_spool_bytes_per_tile_read": int(
                host["mapped_spool_bytes_per_tile_read"]
            ),
            "mapped_spool_bytes_per_tile_write": int(
                host["mapped_spool_bytes_per_tile_write"]
            ),
            "mapped_pages_in_host_peak": 0,
            "independent_of_patch_area": True,
            "host_peak_depends_on_patch_area": True,
            "depends_on": ["n_frames", "column_batch", "tile_area"],
        },
        "host": host,
        "disk": {
            "spool_peak_bytes_worst_tile": int(worst_tile_bytes),
            "cumulative_writes_bytes": int(cumulative_writes),
            "cumulative_reads_bytes": int(round(cumulative_writes * amplification)),
            "read_amplification": float(amplification),
            "cleanup_margin_bytes": int(cleanup_margin),
            "total_peak_bytes": int(worst_tile_bytes + cleanup_margin),
            "layout": "frame-major contiguous row slices",
            "unknown_terms": list(_UNKNOWN_DISK_TERMS),
            "unknown_bytes": None,
        },
        "io": {
            "write_bytes_per_cell": int(cumulative_writes),
            "read_bytes_per_cell": int(round(cumulative_writes * amplification)),
        },
    }


def shrink_frozen_column_batch(
    *,
    frozen_batch: int,
    phase_budget_bytes: int,
    n_frames: int,
    height: int,
    width: int,
    channels: int,
    tile_size,
    halo_px: int,
    equalize_rgb: bool = False,
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
) -> dict | None:
    """Largest STRICTLY SMALLER batch whose EXACT host peak fits the budget.

    ZM-ZEGRID-FROZEN-BATCH-SHRINK: a resumed ``external_spool`` run freezes its
    ``column_batch`` at creation. The batch is a STAGING parameter, not a
    science parameter (bit-identical payloads proven across 8/64/512 on real
    M106 data), so a resume may re-derive a SMALLER one when, and only when,
    the frozen value no longer fits the phase-local budget.

    The ladder is finite, deterministic and derived from the SAME accounting
    the ``frozen_batch_ram`` refusal already uses:

    1. the exact admissible-batch inversion
       (:func:`largest_admissible_column_batch`) over the residual budget
       ``phase_budget_bytes - reduce_fixed_bytes``;
    2. then the halving cascade of that candidate down to one pixel, always
       STRICTLY below ``frozen_batch``.

    Every candidate is priced with :func:`estimate_external_working_set` (the
    SAME host model as the refusal) and the FIRST (largest) candidate whose
    ``host.peak_bytes`` fits is accepted. Returns ``None`` when the frozen
    batch already fits (nothing to do, always the case for a fresh run) or
    when NO smaller batch fits (the caller keeps today's refusal byte-exact).
    It never returns a value >= ``frozen_batch``.
    """
    frozen = _require_int(frozen_batch, "frozen_batch", minimum=1)
    budget = _require_int(phase_budget_bytes, "phase_budget_bytes", minimum=1)
    n = _require_int(n_frames, "n_frames", minimum=1)
    h = _require_int(height, "height", minimum=1)
    w = _require_int(width, "width", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    halo = _require_int(halo_px, "halo_px")

    def _price(batch: int) -> dict:
        return estimate_external_working_set(
            n_frames=n,
            height=h,
            width=w,
            channels=c,
            tile_size=tile_size,
            halo_px=halo,
            column_batch=int(batch),
            equalize_rgb=bool(equalize_rgb),
            rejection=str(rejection),
            combine=str(combine),
        )

    frozen_pricing = _price(frozen)
    frozen_host = frozen_pricing["host"]
    frozen_peak = int(frozen_host["peak_bytes"])
    if frozen_peak <= budget:
        return None
    reduce_fixed = int(frozen_host["reduce_fixed_bytes"])
    residual = int(budget) - int(reduce_fixed)
    tiles, _max_th, _max_tw = _tile_geometry(h, w, tile_size, halo)
    max_ih = max(int(y1 - y0) for (y0, y1, _x0, _x1, _th, _tw) in tiles)
    max_iw = _max_interior_width(tiles)

    ladder: list[int] = []
    if residual >= 1:
        try:
            inversion = int(
                largest_admissible_column_batch(
                    budget_bytes=int(residual),
                    n_frames=int(n),
                    interior_width=int(max_iw),
                    channels=int(c),
                    fixed_position_bytes=int(
                        EXTERNAL_BATCH_FIXED_POSITION_BYTES
                    ),
                )
            )
        except ExternalBudgetError:
            inversion = 0
        if 1 <= inversion < frozen:
            ladder.append(int(inversion))
            candidate = int(inversion)
            while candidate > 1:
                candidate = max(1, candidate // 2)
                if candidate < frozen and candidate not in ladder:
                    ladder.append(int(candidate))
    if 1 < frozen and 1 not in ladder:
        # The declared floor: ONE pixel (``channels`` positions). It is only
        # reached when every larger rung failed the exact host pricing.
        ladder.append(1)
    trials: list[dict] = []
    for candidate in ladder:
        if not 1 <= int(candidate) < frozen:
            continue
        pricing = _price(candidate)
        host = pricing["host"]
        peak = int(host["peak_bytes"])
        fits = peak <= budget
        trials.append(
            {
                "column_batch": int(candidate),
                "host_peak_bytes": int(peak),
                "fits": bool(fits),
            }
        )
        if fits:
            return {
                "schema": "zemosaic-zegrid-frozen-batch-shrink-v1",
                "from_batch": int(frozen),
                "to_batch": int(candidate),
                "frozen_batch": int(frozen),
                "required_peak_bytes": int(frozen_peak),
                "admitted_peak_bytes": int(peak),
                "phase_budget_bytes": int(budget),
                "reduce_fixed_bytes": int(reduce_fixed),
                "residual_batch_budget_bytes": int(residual),
                "reason": (
                    "frozen column_batch "
                    f"{frozen} yields a host peak of {frozen_peak} B but only "
                    f"{budget} B remain in the phase-local budget; the "
                    "largest smaller admissible batch "
                    f"{candidate} fits at {peak} B (staging-only change, "
                    "identity unchanged)"
                ),
                "ladder": trials,
                "requested_column_batch": int(
                    host["requested_column_batch"]
                ),
                "effective_column_batch": int(
                    host["effective_column_batch"]
                ),
                "column_batch_clamped": bool(
                    host["column_batch_clamped"]
                ),
            }
    return None


def largest_admissible_column_batch(
    *,
    budget_bytes: int,
    n_frames: int,
    interior_width: int,
    channels: int,
    floor_positions: int = COLUMN_BATCH_MIN,
    fixed_position_bytes: int = 0,
) -> int:
    """Largest PIXEL-granular batch that fits ``budget_bytes``.

    The unit is one pixel (``channels`` positions), NOT one interior row. A
    batch is therefore any whole number of pixels and may be narrower than a
    row. :func:`batch_positions_for` already turns such a request into 2D
    micro-blocks of at least one pixel, and :func:`_gather_block` reduces them
    bit-exactly with the full-row path (documented 2D tiling), so the product
    decider may select a sub-line batch instead of refusing outright.

    ``interior_width`` no longer floors the batch: one full row is merely the
    natural upper shape the caller passes to
    :func:`estimate_external_working_set`. Above one full row the result stays
    a whole-row multiple (historical contiguous-slice behavior); below it, it
    stays a pixel multiple. Refuses when even ONE pixel (or
    ``floor_positions``, whichever is larger) does not fit.

    ``fixed_position_bytes`` is the allocation-independent ``(positions,)``
    term (quantile/rejection/combine temporaries). The per-position cost is
    ``n_frames * sample_bytes + fixed_position_bytes``; a fixed per-sample
    coefficient alone is NOT a valid inversion at low N.
    """
    budget = _require_int(budget_bytes, "budget_bytes", minimum=1)
    n = _require_int(n_frames, "n_frames", minimum=1)
    iw = _require_int(interior_width, "interior_width", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    floor = _require_int(floor_positions, "floor_positions", minimum=1)
    fixed = _require_int(fixed_position_bytes, "fixed_position_bytes")
    unit = max(c, floor)  # one pixel == ``channels`` positions
    # COMPLETE two-part cost: N-scaled sample arrays + fixed per-position
    # quantile/rejection/combine arrays. Never a fixed per-sample coefficient.
    per_position = (
        n * EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME + int(fixed)
    )
    if budget < unit * per_position:
        raise ExternalBudgetError(
            f"budget {budget} B cannot hold the minimum batch of {unit} "
            f"positions x {n} frames ({unit * per_position} B required: "
            f"{n} x {EXTERNAL_BATCH_SAMPLE_BYTES_PER_POSITION_FRAME} B/sample "
            f"+ {fixed} B/position fixed)"
        )
    positions = (budget // per_position // c) * c
    ppr = iw * c
    if positions >= ppr:
        # Above one full row keep the historical whole-row multiple, so the
        # reduction still reads contiguous row slices. Only the FLOOR moved
        # down to one pixel; the above-row granularity is unchanged.
        positions = (positions // ppr) * ppr
    return int(max(unit, positions))


# ---------------------------------------------------------------------------
# Exact column-batch reduction
# ---------------------------------------------------------------------------

def _gather_block(
    images,
    weights,
    n: int,
    tw: int,
    c: int,
    iy0: int,
    ix0: int,
    w_int: int,
    a: int,
    b: int,
    x0: int,
    x1: int,
):
    """All-N contiguous slices for one interior 2D block (+ raw weights).

    The block spans interior rows ``[a, b)`` and interior columns ``[x0, x1)``
    (``x0``/``x1`` are relative to the interior left edge ``ix0``). Positions are
    row-major over ``(row, column, channel)`` within the block — identical to the
    full-row gather restricted to the column window ``[x0, x1)``, so a 2D tiling
    is bit-exact with the full-row path.

    ZM-M33-EXT-GATHER: the two ``(n, positions)`` buffers are filled with grouped
    copies of 4-D views — ``images[:n, rows, cols, :]`` into the float32 buffer
    and ``weights[:n, rows, cols, None]`` broadcast over channels into the
    float64 buffer — instead of one Python loop that builds per-row slices,
    ``concatenate``s them and ``repeat``s the weights per frame. The values,
    dtypes, C order and ownership are identical: both destinations are fresh
    owning ``(n, positions)`` arrays written through C-contiguous reshapes, the
    weights widening float32 -> float64 is the same exact cast as
    ``np.asarray(..., dtype=np.float64)`` followed by ``np.repeat``, and the copy
    keeps no all-N temporary (a strided assignment is buffered by NumPy, not
    materialised).

    The inputs must be the shapes the product actually spools:
    ``images`` ``(N, th, tw, c)`` and ``weights`` ``(N, th, tw)``. They are
    checked before any copy so an incoherent request (fewer frames than ``n``,
    wrong ``tw``/``c``, empty span, block outside the tile) raises ``ValueError``
    instead of silently broadcasting one frame or one channel into a duplicated
    — hence false — stack.
    """
    img_shape = getattr(images, "shape", None)
    w_shape = getattr(weights, "shape", None)
    if img_shape is None or len(img_shape) != 4:
        raise ValueError(
            f"images must be a (N, th, tw, c) array, got shape {img_shape!r}"
        )
    if w_shape is None or len(w_shape) != 3:
        raise ValueError(
            f"weights must be a (N, th, tw) array, got shape {w_shape!r}"
        )
    if int(img_shape[0]) < int(n) or int(w_shape[0]) < int(n):
        raise ValueError(
            f"gather needs {n} frames, images has {int(img_shape[0])} and "
            f"weights has {int(w_shape[0])}"
        )
    if int(img_shape[2]) != int(tw) or int(img_shape[3]) != int(c):
        raise ValueError(
            f"images tile does not match tw={tw}, c={c}: {img_shape!r}"
        )
    if int(w_shape[1]) != int(img_shape[1]) or int(w_shape[2]) != int(tw):
        raise ValueError(
            f"weights tile {w_shape!r} does not match images {img_shape!r}"
        )
    if b <= a or x1 <= x0:
        raise ValueError(
            f"empty gather span rows [{a}, {b}) cols [{x0}, {x1})"
        )
    if a < 0 or x0 < 0 or x1 > int(w_int):
        raise ValueError(
            f"gather block rows [{a}, {b}) cols [{x0}, {x1}) outside the "
            f"interior of {int(w_int)} columns"
        )
    if iy0 < 0 or ix0 < 0 or int(iy0) + int(b) > int(img_shape[1]):
        raise ValueError(
            f"gather block rows [{iy0 + a}, {iy0 + b}) outside the tile of "
            f"{int(img_shape[1])} rows"
        )
    if int(ix0) + int(x1) > int(tw):
        raise ValueError(
            f"gather block cols [{ix0 + x0}, {ix0 + x1}) outside the tile of "
            f"{int(tw)} columns"
        )
    rows = b - a
    bw = x1 - x0
    positions = rows * bw * c
    img = np.empty((n, positions), dtype=np.float32)
    wt = np.empty((n, positions), dtype=np.float64)
    if n:
        row_slice = slice(iy0 + a, iy0 + b)
        col_slice = slice(ix0 + x0, ix0 + x1)
        # Exact grouped copies: (n, rows, bw, c) source views, no per-frame
        # Python loop and no concatenate/repeat/astype temporary.
        np.copyto(
            img.reshape(n, rows, bw, c),
            images[:n, row_slice, col_slice, :],
        )
        np.copyto(
            wt.reshape(n, rows, bw, c),
            weights[:n, row_slice, col_slice][..., None],
        )
    return img, wt

def _reduce_spooled_payload(
    images,
    weights,
    p1: _Phase1,
    request: CanonicalStackRequest,
    *,
    iy0: int,
    ix0: int,
    h_int: int,
    w_int: int,
    out_th: int,
    out_tw: int,
    global_y0: int,
    global_x0: int,
    column_batch: int,
    rejection_sink=None,
    rejection_mask=None,
    backend: str = "cpu",
    block_probe=None,
) -> dict:
    """Shared exact all-N reducer over one already-open spooled payload.

    ``images``/``weights`` are ``(N, out_th, out_tw, C)`` /
    ``(N, out_th, out_tw)`` arrays (or memmap VIEWS of them). The reduced
    interior is ``[iy0, iy0 + h_int) x [ix0, ix0 + w_int)`` inside that
    payload; ``global_y0/global_x0`` locate its upper-left pixel in the Cell
    for the rejection sink. Output planes are allocated at ``(out_th, out_tw)``
    exactly as the historical tile reducer did. This is the ONE authoritative
    reduction body shared by the per-tile route and the prepare-once extent
    route, so both execute identical arithmetic, N order and block bounds.
    """
    reject_token = _resolve_reject_token(request.rejection)
    combine_token = _resolve_method_token(
        request.combine, _COMBINE_METHODS, "combine"
    )
    s_low = _validate_reject_sigma(request.sigma_low, "sigma_low")
    s_high = _validate_reject_sigma(request.sigma_high, "sigma_high")
    iters = _validate_max_iters(request.max_iters)
    w_low = _validate_winsor_limit(request.winsor_limit_low, "winsor_limit_low")
    w_high = _validate_winsor_limit(request.winsor_limit_high, "winsor_limit_high")
    if w_low + w_high >= 1.0:
        raise CanonicalStackValidationError(
            f"winsor_limit_low + winsor_limit_high must be < 1, got {w_low} + {w_high}"
        )

    # ZM-GPU-05: guarded native-GPU reductions. Strict bool; ON requires the
    # gpu backend + kappa_sigma + mean (winsor/none/median refuse), else a clear
    # validation error. OFF keeps the strict path byte-identical.
    if not isinstance(request.gpu_native_reductions, bool):
        raise CanonicalStackValidationError(
            f"gpu_native_reductions must be a bool, got "
            f"{type(request.gpu_native_reductions).__name__}"
        )
    native_reductions = bool(request.gpu_native_reductions)
    if native_reductions:
        if str(backend).strip().lower() != "gpu":
            raise CanonicalStackValidationError(
                "gpu_native_reductions=True requires the gpu backend; got "
                f"{backend!r} (never silently falls back to CPU)"
            )
        if reject_token != "kappa_sigma":
            raise CanonicalStackValidationError(
                "gpu_native_reductions=True requires kappa_sigma rejection; "
                f"got {request.rejection!r} (winsor/none are refused)"
            )
        if combine_token != "mean":
            raise CanonicalStackValidationError(
                "gpu_native_reductions=True requires mean combine; got "
                f"{request.combine!r} (median is refused)"
            )

    # A3 — backend-neutral reduction: one shared xp-generic algorithm on NumPy
    # (CPU, default) or CuPy (GPU, opt-in). ``_resolve_backend`` raises for an
    # unavailable GPU (never a silent CPU fallback); the rejection step
    # primitives and the mean/median reductions are bit-exact across backends
    # (see canonical_stacking), so CPU and GPU produce identical host outputs.
    backend_token = _resolve_backend(backend)
    xp = _get_xp(backend_token)

    n = int(p1.n_frames)
    c = int(p1.channels)
    th, tw = int(out_th), int(out_tw)
    active = np.asarray(p1.weight_active, dtype=bool)
    q = np.asarray(p1.weights, dtype=np.float64)

    science_t = np.empty((th, tw, c), dtype=np.float32)
    weight_sum_t = np.empty((th, tw, c), dtype=np.float64)
    valid_mask_t = np.empty((th, tw, c), dtype=bool)
    surviving_t = np.empty((th, tw, c), dtype=np.int64)

    # --- support: exact sequential per-frame accumulation over the interior ---
    # (same order and same values as the RAM `w1_tile += wmap[i]` loop).
    support_w1 = np.zeros((h_int, w_int), dtype=np.float64)
    support_w2 = np.zeros((h_int, w_int), dtype=np.float64)
    for i in range(n):
        if active[i]:
            wi = q[i] * np.asarray(
                weights[i][iy0:iy0 + h_int, ix0:ix0 + w_int], dtype=np.float64
            )
            support_w1 += wi
            support_w2 += wi * wi
    # ZM-M33-EXT-LIFETIME: ``wi`` is ONLY the support-loop working map. Nothing
    # below reads it, so the last active frame's (h_int, w_int) float64 plane
    # would otherwise stay pinned in this frame for the whole block loop (it is
    # bound by the loop, never rebound). Dropping the reference here is a plain
    # rebind: when no frame was active the name was never bound, so this cannot
    # raise UnboundLocalError and the science path below is unchanged.
    wi = None

    rows_per_batch, cols_per_batch = batch_positions_for(
        column_batch, w_int, c
    )
    initial_count = 0
    rejected_count = 0
    low_n_count = 0
    degenerate_count = 0
    tile_iters = 0
    # ZM-GPU-05: bounded native-reduction counters (present only when ON).
    # ``native_std_columns`` / ``native_sum_columns`` count device-reduced
    # columns; ``host_full_block_reductions`` counts the kappa steps AND mean
    # combines where the WHOLE block was re-reduced on the host (all columns
    # guarded); ``guard_std_columns`` / ``guard_science_columns`` count the
    # columns re-reduced on the host; ``transfer_bytes`` the float64 bytes
    # downloaded for guard re-reductions; ``total_columns``/``steps`` the
    # device-reduced columns and executed kappa steps. All are really measured.
    native_agg = {
        "native_std_columns": 0,
        "native_sum_columns": 0,
        "host_full_block_reductions": 0,
        "guard_std_columns": 0,
        "guard_science_columns": 0,
        "transfer_bytes": 0,
        "total_columns": 0,
        "steps": 0,
    }
    # ZM-ZEGRID-BATCH-TRUTH-AND-USAGE: the EXECUTED block geometry is recorded
    # by the reducer itself (not re-derived by a caller). ``max_block_positions``
    # is the largest live column-batch block this tile actually formed.
    n_blocks = 0
    max_block_positions = 0
    # ZM-CELL-LIVE-OBS: the block TOTAL is known before the loop, so a probe can
    # publish an honest ``block=j/m`` (never a re-derived estimate).
    _total_blocks = (
        len(range(0, h_int, rows_per_batch))
        * len(range(0, w_int, cols_per_batch))
    )

    for a in range(0, h_int, rows_per_batch):
        b = min(h_int, a + rows_per_batch)
        for x0 in range(0, w_int, cols_per_batch):
            x1 = min(w_int, x0 + cols_per_batch)
            npos = (b - a) * (x1 - x0) * c
            n_blocks += 1
            if npos > max_block_positions:
                max_block_positions = int(npos)
            img_b, w_b = _gather_block(
                images, weights, n, tw, c, iy0, ix0, w_int, a, b, x0, x1
            )
            orig_b = img_b.astype(np.float64)
            finite_b = np.isfinite(img_b)
            # wmap = q * (valid ? taper : 0), zero outside valid (RAM expression).
            wmap_b = q[:, None] * w_b
            wmap_b = np.where(finite_b, wmap_b, 0.0)
            initial_b = active[:, None] & finite_b

            survivor_b = initial_b.copy()
            degenerate_b = np.zeros(npos, dtype=bool)
            orig2 = None
            if reject_token == "none":
                batch_iters = 0
            else:
                batch_iters = 0
                # xp-generic rejection: the step primitives use the bit-exact
                # host-side mean/std reductions, so the survivor mask is identical
                # CPU vs GPU. Upload once, iterate on the device, download once.
                orig2 = xp.asarray(orig_b)
                survivor2 = xp.asarray(survivor_b)
                degenerate_seen = xp.zeros(npos, dtype=bool)
                new2 = None
                degenerate = None
                count = None
                for _ in range(iters):
                    count = survivor2.sum(axis=0)
                    if native_reductions:
                        # ZM-GPU-05: guarded native kappa step (device nanstd +
                        # strict host re-reduce of the near-boundary columns).
                        new2, degenerate, _guard_std, _tbytes, _fullblk = (
                            _kappa_sigma_step_native(
                                orig2, survivor2, count, s_low, s_high, xp
                            )
                        )
                        native_agg["guard_std_columns"] += int(_guard_std)
                        native_agg["transfer_bytes"] += int(_tbytes)
                        native_agg["host_full_block_reductions"] += int(_fullblk)
                    elif reject_token == "kappa_sigma":
                        new2, degenerate = _kappa_sigma_step(
                            orig2, survivor2, count, s_low, s_high, xp
                        )
                    else:
                        new2, degenerate = _winsorized_sigma_clip_step(
                            orig2, survivor2, count, s_low, s_high,
                            w_low, w_high, xp,
                        )
                    batch_iters += 1
                    degenerate_seen |= degenerate
                    if bool(xp.array_equal(new2, survivor2)):
                        survivor2 = new2
                        break
                    survivor2 = new2
                survivor_b = _as_host_numpy(survivor2, xp)
                degenerate_b = _as_host_numpy(degenerate_seen, xp)
                survivor2 = degenerate_seen = new2 = degenerate = count = None
            tile_iters = max(tile_iters, batch_iters)
            if native_reductions:
                native_agg["steps"] += int(batch_iters)
                native_agg["native_std_columns"] += int(npos) * int(batch_iters)
                native_agg["total_columns"] += int(npos) * int(batch_iters)

            rejection_b = initial_b & ~survivor_b
            eligible_b = survivor_b & (wmap_b > 0.0) & finite_b

            images64_xp = orig2 if orig2 is not None else xp.asarray(orig_b)
            orig2 = None
            if native_reductions:
                # ZM-GPU-05: guarded native mean combine (device sum + strict
                # host re-reduce of float32-sensitive columns). The masked term
                # array and weight array are built on the device from the
                # already-uploaded block, so the bulk of the columns never leave
                # the device; only the guard columns are downloaded in ONE
                # grouped transfer and strictly reduced. The returned host
                # num/den are bit-identical to strict.
                wmap_xp = xp.asarray(wmap_b)
                eligible_xp = xp.asarray(eligible_b)
                masked = xp.where(eligible_xp, images64_xp, 0.0)
                images64_xp = None
                w_contrib = xp.where(eligible_xp, wmap_xp, 0.0)
                wmap_xp = eligible_xp = None
                numerator, denominator, _guard_sci, _tbytes, _fullblk = (
                    _combine_mean_native_guarded(masked, w_contrib, xp)
                )
                masked = w_contrib = None
                native_agg["native_sum_columns"] += int(npos) * 2
                native_agg["guard_science_columns"] += int(_guard_sci)
                native_agg["transfer_bytes"] += int(_tbytes)
                native_agg["host_full_block_reductions"] += int(_fullblk)
                den_valid = denominator > 0.0
                estimate64 = _safe_divide(numerator, denominator, np)
                science32 = _astype_float32(estimate64, np)
                final_finite = np.isfinite(estimate64) & np.isfinite(science32)
                valid_out = den_valid & final_finite
                science_b = np.where(valid_out, science32, np.nan)
                weight_sum_b = np.where(valid_out, denominator, 0.0)
            elif combine_token == "mean":
                wmap_xp = xp.asarray(wmap_b)
                eligible_xp = xp.asarray(eligible_b)
                masked = xp.where(eligible_xp, images64_xp, 0.0)
                images64_xp = None
                w_contrib = xp.where(eligible_xp, wmap_xp, 0.0)
                wmap_xp = eligible_xp = None
                # _axis_sum_f64 reduces on the host for the GPU backend (matching
                # np.sum), so the combined science is bit-identical CPU vs GPU.
                numerator = _axis_sum_f64(masked * w_contrib, xp)
                masked = None
                denominator = _axis_sum_f64(w_contrib, xp)
                w_contrib = None
                den_valid = denominator > 0.0
                estimate64 = _safe_divide(numerator, denominator, np)
                science32 = _astype_float32(estimate64, np)
                final_finite = np.isfinite(estimate64) & np.isfinite(science32)
                valid_out = den_valid & final_finite
                science_b = np.where(valid_out, science32, np.nan)
                weight_sum_b = np.where(valid_out, denominator, 0.0)
            else:  # median
                eligible_xp = xp.asarray(eligible_b)
                masked = xp.where(eligible_xp, images64_xp, xp.nan)
                images64_xp = eligible_xp = None
                median64 = _as_host_numpy(_nan_axis_median(masked, xp), xp)
                masked = None
                science32 = _astype_float32(median64, np)
                count_cells = eligible_b.sum(axis=0).astype(np.float64)
                den_valid = count_cells > 0.0
                final_finite = np.isfinite(median64) & np.isfinite(science32)
                valid_out = den_valid & final_finite
                science_b = np.where(valid_out, science32, np.nan)
                weight_sum_b = np.where(valid_out, count_cells, 0.0)

            surviving_b = eligible_b.sum(axis=0).astype(np.int64)
            valid_mask_b = weight_sum_b > 0.0

            # The interior is NOT contiguous in the extended tile's flat order:
            # write it into the exact interior window (row range × column range).
            tile_rows = slice(iy0 + a, iy0 + b)
            tile_cols = slice(ix0 + x0, ix0 + x1)
            science_t[tile_rows, tile_cols, :] = science_b.reshape(b - a, x1 - x0, c)
            weight_sum_t[tile_rows, tile_cols, :] = weight_sum_b.reshape(b - a, x1 - x0, c)
            valid_mask_t[tile_rows, tile_cols, :] = valid_mask_b.reshape(b - a, x1 - x0, c)
            surviving_t[tile_rows, tile_cols, :] = surviving_b.reshape(b - a, x1 - x0, c)

            block = rejection_b.reshape(n, b - a, x1 - x0, c)
            if rejection_sink is not None:
                rejection_sink[
                    :, global_y0 + a:global_y0 + b,
                    global_x0 + x0:global_x0 + x1, :,
                ] = block
            else:
                rejection_mask[
                    :, global_y0 + a:global_y0 + b,
                    global_x0 + x0:global_x0 + x1, :,
                ] = block

            init_sum = initial_b.sum(axis=0)
            initial_count += int(init_sum.sum())
            rejected_count += int(rejection_b.sum())
            low_n_count += int((init_sum < 3).sum())
            degenerate_count += int(degenerate_b.sum())
            if block_probe is not None:
                try:
                    block_probe(int(n_blocks), int(_total_blocks))
                except Exception:  # noqa: BLE001 - telemetry must never fail
                    pass

    return {
        "science": science_t,
        "weight_sum": weight_sum_t,
        "valid_mask": valid_mask_t,
        "surviving": surviving_t,
        "support_w1": support_w1,
        "support_w2": support_w2,
        "tile_iters": int(tile_iters),
        "initial_count": int(initial_count),
        "rejected_count": int(rejected_count),
        "low_n_count": int(low_n_count),
        "degenerate_count": int(degenerate_count),
        # ZM-GPU-05: native-reduction counters are present ONLY when ON; OFF
        # keeps the historical output dict byte-identical (no new key).
        **({"native_reductions": dict(native_agg)} if native_reductions else {}),
        # Executed (measured) block geometry: what this tile REALLY reduced.
        "batch_geometry": {
            "column_batch": int(column_batch),
            "interior_hw": [int(h_int), int(w_int)],
            "rows_per_batch": int(rows_per_batch),
            "cols_per_batch": int(cols_per_batch),
            "n_blocks": int(n_blocks),
            "max_block_positions": int(max_block_positions),
        },
    }


def reduce_spooled_tile(
    tile: TileSpool,
    p1: _Phase1,
    request: CanonicalStackRequest,
    *,
    column_batch: int,
    rejection_sink=None,
    rejection_mask=None,
    backend: str = "cpu",
    block_probe=None,
) -> dict:
    """Reduce ONE spooled tile with exact contiguous row micro-batches.

    Returns the tile-local planes and this tile's scalar diagnostics. Only the
    INTERIOR is reduced (the RAM path writes/counts only the interior); the
    extended border exists solely for the taper and is never consumed.

    ``block_probe`` (ZM-CELL-LIVE-OBS, optional) is ``callable(done, total)``
    invoked after each executed micro-block with two plain integers. It carries
    NO image/array/dtype and every failure is swallowed: it exists so a long
    reduction can say ``block=j/m`` instead of going silent, and it can never
    change the reduction.
    """
    validate_tile(tile)
    images = np.load(tile.images_path, mmap_mode="r")
    weights = np.load(tile.weights_path, mmap_mode="r")
    th, tw = int(tile.th), int(tile.tw)
    iy0 = int(tile.y0 - tile.ey0)
    ix0 = int(tile.x0 - tile.ex0)
    h_int = int(tile.y1 - tile.y0)
    w_int = int(tile.x1 - tile.x0)
    if h_int <= 0 or w_int <= 0:
        raise ExternalSpoolCorruptError("tile interior is empty")
    return _reduce_spooled_payload(
        images, weights, p1, request,
        iy0=iy0, ix0=ix0, h_int=h_int, w_int=w_int,
        out_th=th, out_tw=tw,
        global_y0=int(tile.y0), global_x0=int(tile.x0),
        column_batch=column_batch,
        rejection_sink=rejection_sink,
        rejection_mask=rejection_mask,
        backend=backend,
        block_probe=block_probe,
    )


def reduce_spooled_extent_block(
    extent: TileSpool,
    p1: _Phase1,
    request: CanonicalStackRequest,
    *,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    column_batch: int,
    rejection_sink=None,
    rejection_mask=None,
    backend: str = "cpu",
    block_probe=None,
    images=None,
    weights=None,
    proof=None,
) -> dict:
    """Reduce ONE spatial block inside a prepared preparation extent.

    The prepared extent is a full-N spool payload covering its interior
    ``[extent.y0, extent.y1) x [extent.x0, extent.x1)`` plus the taper halo.
    This reduces the sub-block ``[y0, y1) x [x0, x1)`` (which must lie inside
    that interior) through the SAME :func:`_reduce_spooled_payload` body used by
    :func:`reduce_spooled_tile`. Only zero-copy memmap views of the block are
    passed to the reducer: no duplicate disk staging, no N-axis split, and the
    returned planes are block-local (shape ``(y1-y0, x1-x0, C)`` for science/
    weight_sum/valid_mask/surviving and ``(y1-y0, x1-x0)`` for support_w1/w2).
    ``images``/``weights`` may be already-open read-only memmaps of the extent
    payload (shared across its blocks) to avoid reopening them per block.
    """
    y0, y1, x0, x1 = (int(y0), int(y1), int(x0), int(x1))
    if y0 < int(extent.y0) or y1 > int(extent.y1) or x0 < int(extent.x0) or x1 > int(extent.x1):
        raise ExternalSpoolCorruptError(
            f"reduction block [{y0},{y1})x[{x0},{x1}) is outside extent "
            f"interior [{extent.y0},{extent.y1})x[{extent.x0},{extent.x1})"
        )
    bh = int(y1 - y0)
    bw = int(x1 - x0)
    if bh <= 0 or bw <= 0:
        raise ExternalSpoolCorruptError("reduction block interior is empty")
    if images is None or weights is None:
        validate_tile(extent)
        images = np.load(extent.images_path, mmap_mode="r")
        weights = np.load(extent.weights_path, mmap_mode="r")
    iy0 = int(y0 - int(extent.ey0))
    ix0 = int(x0 - int(extent.ex0))
    if (
        iy0 < 0 or ix0 < 0
        or iy0 + bh > int(images.shape[1])
        or ix0 + bw > int(images.shape[2])
        or int(images.shape[3]) != int(p1.channels)
        or int(weights.shape[1]) != int(images.shape[1])
        or int(weights.shape[2]) != int(images.shape[2])
    ):
        raise ExternalSpoolCorruptError(
            "reduction block is outside the extent payload geometry"
        )
    img_view = images[:, iy0:iy0 + bh, ix0:ix0 + bw, :]
    w_view = weights[:, iy0:iy0 + bh, ix0:ix0 + bw]
    if proof is not None:
        try:
            proof.verify(extent, (y0, y1, x0, x1), img_view, w_view)
        except ReceiptError as exc:
            raise ExternalPayloadIntegrityError(str(exc)) from exc
    return _reduce_spooled_payload(
        img_view, w_view, p1, request,
        iy0=0, ix0=0, h_int=bh, w_int=bw,
        out_th=bh, out_tw=bw,
        global_y0=y0, global_x0=x0,
        column_batch=column_batch,
        rejection_sink=rejection_sink,
        rejection_mask=rejection_mask,
        backend=backend,
        block_probe=block_probe,
    )


# ---------------------------------------------------------------------------
# Prepare-once A1 — preparation extent plan and honest resource pricing
# ---------------------------------------------------------------------------

PREPARE_ONCE_PLAN_SCHEMA = "zemosaic-prepare-once-plan-v1"
PREPARE_ONCE_RUNTIME_SCHEMA = "zemosaic-prepare-once-runtime-v1"
PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA = (
    "zemosaic-prepare-once-preparation-resources-v1"
)
#: Conservative allowance for the two ``.npy`` headers of one extent payload
#: (images + weights). The payload shape/bytes remain exact; headers are tiny
#: but never silently assumed to be zero.
_NPY_HEADER_ALLOWANCE_BYTES = 256


def _normalize_reduction_block(reduction_block, height: int, width: int):
    """Resolve a reduction block extent to positive ``(block_h, block_w)``."""
    if reduction_block is None:
        return int(height), int(width)
    if isinstance(reduction_block, (int, np.integer)) and not isinstance(
        reduction_block, bool
    ):
        bh = bw = int(reduction_block)
    else:
        try:
            bh, bw = (int(reduction_block[0]), int(reduction_block[1]))
        except Exception as exc:  # noqa: BLE001 - typed validation error
            raise CanonicalStackValidationError(
                "reduction_block must be None, a positive int, or a (h, w) pair"
            ) from exc
    if bh < 1 or bw < 1:
        raise CanonicalStackValidationError(
            f"reduction_block must be positive, got {(bh, bw)!r}"
        )
    return int(bh), int(bw)


def _normalize_prepare_once_resources(resources) -> dict:
    """Validate the explicit truthful A1 preparation resource contract.

    The prepare-once host model must never guess that a provider only holds the
    extent window, nor omit the real source decode/reproject workspace,
    full-frame fallback, cache residency or O(N) metadata. The caller (product
    source context or an explicit internal test contract) supplies these
    facts. Anything missing/malformed fails closed before planning.
    """
    if resources is None:
        raise ExternalBudgetError(
            "prepare-once requires an explicit truthful "
            "preparation_resources contract (source_hw, source_roi_hw, "
            "provider_cache_bytes); refusing to guess provider footprint"
        )
    if not isinstance(resources, dict):
        raise ExternalBudgetError(
            "prepare-once preparation_resources must be a mapping"
        )
    schema = resources.get("schema")
    if schema != PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA:
        raise ExternalBudgetError(
            "unsupported prepare-once preparation_resources schema "
            f"{schema!r}; expected {PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA!r}"
        )

    def _pair(name: str) -> tuple[int, int]:
        value = resources.get(name)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ExternalBudgetError(
                f"preparation_resources.{name} must be a (height, width) pair"
            )
        out = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or item < 1:
                raise ExternalBudgetError(
                    f"preparation_resources.{name} entries must be positive "
                    f"integers, got {value!r}"
                )
            out.append(int(item))
        return out[0], out[1]

    source_hw = _pair("source_hw")
    source_roi_hw = _pair("source_roi_hw")
    if source_roi_hw[0] > source_hw[0] or source_roi_hw[1] > source_hw[1]:
        raise ExternalBudgetError(
            "preparation_resources.source_roi_hw cannot exceed source_hw: "
            f"{source_roi_hw!r} > {source_hw!r}"
        )
    cache = resources.get("provider_cache_bytes")
    if isinstance(cache, bool) or not isinstance(cache, int) or cache < 0:
        raise ExternalBudgetError(
            "preparation_resources.provider_cache_bytes must be a "
            f"non-negative integer, got {cache!r}"
        )
    producer_cache = resources.get("producer_cache_bytes", 0)
    if (
        isinstance(producer_cache, bool)
        or not isinstance(producer_cache, int)
        or producer_cache < 0
    ):
        raise ExternalBudgetError(
            "preparation_resources.producer_cache_bytes must be a "
            f"non-negative integer, got {producer_cache!r}"
        )
    return {
        "schema": PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(source_hw[0]), int(source_hw[1])],
        "source_roi_hw": [int(source_roi_hw[0]), int(source_roi_hw[1])],
        "provider_cache_bytes": int(cache),
        "producer_cache_bytes": int(producer_cache),
        "contract_policy": {
            "provider_window": "full_patch_conservative",
            "cfa_prescan": True,
            "full_frame_fallback": True,
            "metadata_bounds": "existing_preparation_grant_components",
        },
    }


def _preparation_grant_for_extent(
    resources: dict,
    *,
    n_frames: int,
    patch_hw,
    extent_hw,
    channels: int,
) -> dict:
    """Existing geometry-based preparation grant for ONE serial extent frame."""
    from . import prepare_pipeline as _prepare_pipeline

    grant = _prepare_pipeline.preparation_grant_components(
        patch_hw=(int(patch_hw[0]), int(patch_hw[1])),
        tile_hw=(int(extent_hw[0]), int(extent_hw[1])),
        source_hw=(int(resources["source_hw"][0]),
                   int(resources["source_hw"][1])),
        channels=int(channels),
        n_frames=int(n_frames),
        source_roi_hw=(int(resources["source_roi_hw"][0]),
                       int(resources["source_roi_hw"][1])),
        cfa_prescan=True,
        full_frame_fallback=True,
        provider_window=True,
    )
    if grant.get("unqualified_terms"):
        raise ExternalBudgetError(
            "prepare-once preparation grant has unqualified terms: "
            f"{grant['unqualified_terms']!r}"
        )
    return grant


def _prepare_once_host_components(
    *,
    n_frames: int,
    patch_hw,
    extent_hw,
    block_hw,
    channels: int,
    column_batch: int,
    preparation_grant: dict,
    provider_cache_bytes: int,
    producer_count: int = 1,
    producer_cache_bytes: int = 0,
    rejection_sink: bool = True,
    equalize_rgb: bool = False,
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
) -> dict:
    """Explicit owned-host-RAM model for prepare-once (extent write + block reduce).

    * write phase: persistent cell planes + the explicit provider cache lifetime
      budget + the existing geometry-based preparation grant for the EXTENT
      (full-patch provider window by default, real source decode/reproject,
      full-frame fallback, CFA prescan and O(N) metadata bounds);
    * reduce phase: persistent cell planes + the provider cache lifetime budget
      + the REDUCTION-BLOCK output planes + the exact all-N batch workspace for
      the block (same coefficients as :func:`external_cell_host_components`);
    * finalize phase: persistent cell planes + the provider cache lifetime
      budget + the bounded n_eff/equalize workspace over the full patch.
    The provider owns its decoded-frame cache until outer ``close()``, so the
    explicit cache budget is retained in ALL THREE sequential phases.
    Every sub-phase is sequential; the peak is their maximum.
    """
    n = _require_int(n_frames, "n_frames", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    eh, ew = int(extent_hw[0]), int(extent_hw[1])
    bh, bw = int(block_hw[0]), int(block_hw[1])
    cache = _require_int(
        provider_cache_bytes, "provider_cache_bytes", minimum=0
    )
    if isinstance(producer_count, bool) or int(producer_count) not in (1, 2):
        raise ExternalBudgetError(
            f"prepare-once host model producer_count must be 1 or 2, got {producer_count!r}"
        )
    producers = int(producer_count)
    producer_cache = _require_int(
        producer_cache_bytes, "producer_cache_bytes", minimum=0
    )
    for name, value in (
        ("patch_h", ph), ("patch_w", pw),
        ("extent_h", eh), ("extent_w", ew),
        ("block_h", bh), ("block_w", bw),
    ):
        if value < 1:
            raise ExternalBudgetError(
                f"prepare-once host model requires a positive {name}, got {value}"
            )
    patch_px = ph * pw
    block_px = bh * bw
    sink = bool(rejection_sink)
    persistent = patch_px * (
        c * RESULT_PLANE_BYTES_PER_POSITION + RESULT_SUPPORT_BYTES_PER_PIXEL
    )
    dense_rejection = (
        0 if sink else n * patch_px * c * REJECTION_MASK_BYTES_PER_POSITION_FRAME
    )
    persistent += dense_rejection
    finalize_total = patch_px * (
        FINALIZE_WORKING_BYTES_PER_PIXEL
        + (EQUALIZE_RGB_BYTES_PER_PIXEL if bool(equalize_rgb) else 0)
        + (4 if c == 1 else 0)
    )
    if not isinstance(preparation_grant, dict):
        raise ExternalBudgetError(
            "prepare-once host model requires the preparation grant record"
        )
    prep_peak = _require_int(
        preparation_grant.get("peak_bytes"),
        "preparation_grant.peak_bytes",
        minimum=0,
    )
    prep_components = dict(preparation_grant.get("components") or {})
    provider_window_bytes = _require_int(
        prep_components.get("provider_window_bytes", 0),
        "preparation_grant.provider_window_bytes",
        minimum=0,
    )
    metadata_bytes = _require_int(
        prep_components.get("metadata_cache_bytes", 0),
        "preparation_grant.metadata_cache_bytes",
        minimum=0,
    )
    reduce_tile = block_px * (
        c * RESULT_PLANE_BYTES_PER_POSITION + RESULT_SUPPORT_BYTES_PER_PIXEL
    )
    resolved = resolve_column_batch(
        int(column_batch), interior_hw=(bh, bw), channels=c
    )
    batch = external_batch_bytes(n, int(resolved["batch_positions"]))
    producer_provider_caches = producers * producer_cache if producers > 1 else 0
    base_provider_window = provider_window_bytes
    writer_state = metadata_bytes
    grant_total = producers * prep_peak
    if producers == 1:
        # Accepted serial model (r2): the single base provider IS the writer's
        # producer, so its window is already inside prep_peak. Serial geometry
        # selection stays unchanged.
        write_phase = persistent + cache + prep_peak
        reduce_phase = persistent + cache + reduce_tile + batch
        finalize = persistent + cache + finalize_total
    else:
        # Two independent factory producers PLUS the base provider/cache,
        # writer/state, producer-provider cache lifetime, persistent result
        # planes and the reduction/finalize workspaces. Producer providers are
        # closed by the pipeline before reduce; the base provider remains live
        # until the caller's outer close().
        write_phase = (
            persistent + cache + grant_total + producer_provider_caches
            + base_provider_window + writer_state
        )
        reduce_phase = (
            persistent + cache + base_provider_window + writer_state
            + reduce_tile + batch
        )
        finalize = (
            persistent + cache + base_provider_window + writer_state
            + finalize_total
        )
    peak = max(write_phase, reduce_phase, finalize)
    return {
        "schema": "zemosaic-prepare-once-host-v3",
        "n_frames": n,
        "patch_hw": [ph, pw],
        "extent_hw": [eh, ew],
        "block_hw": [bh, bw],
        "channels": c,
        "column_batch": int(column_batch),
        "requested_column_batch": int(resolved["requested_column_batch"]),
        "effective_column_batch": int(resolved["effective_column_batch"]),
        "column_batch_clamped": bool(resolved["column_batch_clamped"]),
        "rows_per_batch": int(resolved["rows_per_batch"]),
        "cols_per_batch": int(resolved["cols_per_batch"]),
        "batch_positions": int(resolved["batch_positions"]),
        "batch_bytes_per_position_frame": int(
            EXTERNAL_BATCH_BYTES_PER_POSITION_FRAME
        ),
        "fixed_position_bytes": int(EXTERNAL_BATCH_FIXED_POSITION_BYTES),
        "rejection": str(rejection),
        "combine": str(combine),
        "batch_live_bound_bytes_per_position_frame": int(
            external_batch_live_bytes_per_position_frame(rejection, combine)
        ),
        "persistent_result_bytes": int(persistent),
        "dense_rejection_mask_bytes": int(dense_rejection),
        "finalize_total_bytes": int(finalize_total),
        "preparation_grant_peak_bytes": int(prep_peak),
        "preparation_grant": dict(preparation_grant),
        "preparation_grant_components": {
            str(k): int(v) for k, v in prep_components.items()
        },
        "provider_window_bytes": int(provider_window_bytes),
        "metadata_cache_bytes": int(metadata_bytes),
        "provider_cache_bytes": int(cache),
        "provider_cache_retained_through": ["write", "reduce", "finalize"],
        "producer_count": int(producers),
        "producer_cache_bytes": int(producer_cache),
        "producer_provider_cache_total_bytes": int(producer_provider_caches),
        "preparation_grant_total_bytes": int(grant_total),
        "base_provider_window_bytes": int(base_provider_window),
        "writer_state_bytes": int(writer_state),
        "reduce_tile_outputs_bytes": int(reduce_tile),
        "batch_total_bytes": int(batch),
        "phases": {
            "write": int(write_phase),
            "reduce": int(reduce_phase),
            "finalize": int(finalize),
        },
        "peak_bytes": int(peak),
        "priced_domain": "owned_anonymous_live_arrays",
        "mapped_pages_in_host_peak": 0,
        "disk_bytes_in_host_peak": 0,
    }


def _price_prepare_once_producers_for_extents(
    *,
    extents,
    n_frames: int,
    height: int,
    width: int,
    channels: int,
    column_batch: int,
    rejection_sink: bool,
    equalize_rgb: bool,
    rejection: str,
    combine: str,
    preparation_resources,
    producer_count: int = 2,
    producer_cache_bytes: int = 0,
) -> dict:
    """Price the concurrent-producer host model on the ACTUAL planned extents."""
    resources = _normalize_prepare_once_resources(preparation_resources)
    if isinstance(producer_count, bool) or int(producer_count) not in (1, 2):
        raise ExternalBudgetError(
            f"producer_count must be 1 or 2, got {producer_count!r}"
        )
    producers = int(producer_count)
    pcache = _require_int(producer_cache_bytes, "producer_cache_bytes", minimum=0)
    worst_host = None
    worst_peak = -1
    grant_by_extent = []
    max_ext_hw = [0, 0]
    max_block_hw = [0, 0]
    for extent in extents:
        th, tw = (int(extent["extended_hw"][0]), int(extent["extended_hw"][1]))
        bh, bw = (
            int(extent["reduction_block_hw"][0]),
            int(extent["reduction_block_hw"][1]),
        )
        max_ext_hw = [max(max_ext_hw[0], th), max(max_ext_hw[1], tw)]
        max_block_hw = [max(max_block_hw[0], bh), max(max_block_hw[1], bw)]
        grant = _preparation_grant_for_extent(
            resources,
            n_frames=int(n_frames),
            patch_hw=(int(height), int(width)),
            extent_hw=(th, tw),
            channels=int(channels),
        )
        grant_by_extent.append(int(grant["peak_bytes"]))
        host = _prepare_once_host_components(
            n_frames=int(n_frames),
            patch_hw=(int(height), int(width)),
            extent_hw=(th, tw),
            block_hw=(bh, bw),
            channels=int(channels),
            column_batch=int(column_batch),
            preparation_grant=grant,
            provider_cache_bytes=int(resources["provider_cache_bytes"]),
            producer_count=producers,
            producer_cache_bytes=int(pcache),
            rejection_sink=bool(rejection_sink),
            equalize_rgb=bool(equalize_rgb),
            rejection=str(rejection),
            combine=str(combine),
        )
        if int(host["peak_bytes"]) > worst_peak:
            worst_peak = int(host["peak_bytes"])
            worst_host = host
    if worst_host is None:
        raise ExternalBudgetError("producer host pricing requires at least one extent")
    return {
        "schema": "zemosaic-prepare-once-producer-host-v1",
        "producer_count": int(producers),
        "producer_cache_bytes": int(pcache),
        "extent_count": int(len(extents)),
        "grant_bytes_by_extent": [int(v) for v in grant_by_extent],
        "max_grant_bytes": int(max(grant_by_extent)),
        "preparation_grant_total_bytes": int(
            worst_host["preparation_grant_total_bytes"]
        ),
        "producer_provider_cache_total_bytes": int(
            worst_host["producer_provider_cache_total_bytes"]
        ),
        "base_provider_window_bytes": int(
            worst_host["base_provider_window_bytes"]
        ),
        "writer_state_bytes": int(worst_host["writer_state_bytes"]),
        "max_extent_extended_hw": [int(max_ext_hw[0]), int(max_ext_hw[1])],
        "max_extent_reduction_block_hw": [int(max_block_hw[0]), int(max_block_hw[1])],
        "peak_bytes": int(worst_peak),
        "phases": dict(worst_host["phases"]),
        "host": dict(worst_host),
    }


def _price_prepare_once_candidate(
    *,
    band_rows: int,
    n_frames: int,
    height: int,
    width: int,
    channels: int,
    halo_px: int,
    reduction_block,
    column_batch: int,
    ram_budget_bytes: int,
    free_disk_bytes: int,
    resident_unit_bytes: int,
    result_unit_bytes: int,
    rejection_sink: bool,
    equalize_rgb: bool,
    rejection: str,
    combine: str,
    preparation_resources: dict,
) -> dict:
    n = int(n_frames)
    h = int(height)
    w = int(width)
    c = int(channels)
    halo = int(halo_px)
    rows_per_band = int(band_rows)
    if rows_per_band < 1 or rows_per_band > h:
        raise ValueError(f"band_rows {band_rows!r} outside [1, {h}]")
    rb_h, rb_w = _normalize_reduction_block(reduction_block, h, w)
    per_px_frame = 4 * c + 4
    base_payload = n * h * w * per_px_frame
    cache_bytes = int(preparation_resources["provider_cache_bytes"])
    extents = []
    cumulative_payload = 0
    cumulative_file = 0
    worst_host = None
    worst_peak = -1
    for index, by0 in enumerate(range(0, h, rows_per_band)):
        by1 = min(h, by0 + rows_per_band)
        ey0 = max(0, by0 - halo)
        ey1 = min(h, by1 + halo)
        ex0 = max(0, 0 - halo)
        ex1 = min(w, w + halo)
        th = int(ey1 - ey0)
        tw = int(ex1 - ex0)
        payload = int(n * th * tw * per_px_frame)
        file_bytes = int(payload + 2 * _NPY_HEADER_ALLOWANCE_BYTES)
        block_h = min(rb_h, int(by1 - by0))
        block_w = min(rb_w, int(w))
        prep_grant = _preparation_grant_for_extent(
            preparation_resources,
            n_frames=n,
            patch_hw=(h, w),
            extent_hw=(th, tw),
            channels=c,
        )
        host = _prepare_once_host_components(
            n_frames=n,
            patch_hw=(h, w),
            extent_hw=(th, tw),
            block_hw=(block_h, block_w),
            channels=c,
            column_batch=int(column_batch),
            preparation_grant=prep_grant,
            provider_cache_bytes=cache_bytes,
            rejection_sink=bool(rejection_sink),
            equalize_rgb=bool(equalize_rgb),
            rejection=str(rejection),
            combine=str(combine),
        )
        # Number of reduction blocks for this extent (row-major partition of its
        # interior by the reduction block extent).
        blocks_h = (int(by1 - by0) + block_h - 1) // block_h
        blocks_w = (int(w) + block_w - 1) // block_w
        cumulative_payload += payload
        cumulative_file += file_bytes
        if int(host["peak_bytes"]) > worst_peak:
            worst_peak = int(host["peak_bytes"])
            worst_host = host
        extents.append({
            "index": int(index),
            "y0": int(by0), "y1": int(by1),
            "x0": 0, "x1": int(w),
            "ey0": int(ey0), "ey1": int(ey1),
            "ex0": int(ex0), "ex1": int(ex1),
            "interior_hw": [int(by1 - by0), int(w)],
            "extended_hw": [th, tw],
            "payload_bytes": int(payload),
            "file_bytes": int(file_bytes),
            "reduction_block_hw": [int(block_h), int(block_w)],
            "reduction_block_count": int(blocks_h * blocks_w),
            "preparation_grant_peak_bytes": int(prep_grant["peak_bytes"]),
        })
    peak_file = max(int(e["file_bytes"]) for e in extents)
    cleanup_margin = max(
        _CLEANUP_MARGIN_MIN_BYTES,
        (peak_file * _CLEANUP_MARGIN_NUM) // _CLEANUP_MARGIN_DEN,
    )
    halo_overlap = int(max(0, cumulative_payload - base_payload))
    amplification = (
        float(cumulative_payload) / float(base_payload) if base_payload else 1.0
    )
    envelope = int(
        peak_file
        + cleanup_margin
        + int(resident_unit_bytes)
        + int(result_unit_bytes)
    )
    fits_disk = bool(envelope <= int(free_disk_bytes))
    fits_ram = bool(int(worst_peak) <= int(ram_budget_bytes))
    reasons = []
    if not fits_ram:
        reasons.append("ram_budget_insufficient")
    if not fits_disk:
        reasons.append("disk_envelope_unavailable")
    return {
        "band_rows": int(rows_per_band),
        "mode": "whole_cell" if len(extents) == 1 else "banded",
        "extent_count": int(len(extents)),
        "extents": extents,
        "admitted": bool(fits_ram and fits_disk),
        "reasons": reasons,
        "base_cell_payload_bytes": int(base_payload),
        "cumulative_payload_bytes": int(cumulative_payload),
        "cumulative_file_bytes": int(cumulative_file),
        "halo_overlap_bytes": int(halo_overlap),
        "amplification": float(amplification),
        "disk": {
            "schema": "zemosaic-prepare-once-disk-v1",
            "payload_peak_bytes": int(peak_file - 2 * _NPY_HEADER_ALLOWANCE_BYTES),
            "peak_extent_file_bytes": int(peak_file),
            "npy_header_allowance_bytes": int(2 * _NPY_HEADER_ALLOWANCE_BYTES),
            "cleanup_margin_bytes": int(cleanup_margin),
            "resident_unit_bytes": int(resident_unit_bytes),
            "result_unit_bytes": int(result_unit_bytes),
            "disk_envelope_bytes": int(envelope),
            "free_bytes": int(free_disk_bytes),
            "fits": bool(fits_disk),
            "cumulative_payload_bytes": int(cumulative_payload),
            "cumulative_file_bytes": int(cumulative_file),
            "cumulative_read_bytes": int(cumulative_payload),
            "read_amplification": float(amplification),
            "live_spool_policy": "one extent live at a time; discarded after its reduction blocks",
            "unknown_terms": list(_UNKNOWN_DISK_TERMS),
            "unknown_bytes": None,
        },
        "ram": {
            **dict(worst_host),
            "budget_bytes": int(ram_budget_bytes),
            "fits": bool(fits_ram),
        },
        "expected_preparations": int(n * len(extents)),
    }


def plan_prepare_once_extents(
    *,
    n_frames: int,
    height: int,
    width: int,
    channels: int = 3,
    halo_px: int = 0,
    reduction_block=None,
    column_batch: int,
    ram_budget_bytes: int,
    free_disk_bytes: int,
    resident_unit_bytes: int = 0,
    result_unit_bytes: int = 0,
    rejection_sink: bool = True,
    equalize_rgb: bool = False,
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
    max_extent_rows: int | None = None,
    preparation_resources=None,
) -> dict:
    """Choose the widest admissible preparation extent(s), or refuse honestly.

    Candidate policy: the WHOLE Cell when its disk envelope and modelled host
    peak fit; otherwise the widest band height (<= ``max_extent_rows`` when
    given) whose own envelope and peak fit. Every candidate prices the real
    extended (halo-inclusive) payloads, per-extent ``.npy`` headers, cleanup
    margin, explicit resident/result disk units, cumulative write amplification
    from halo overlap and the sequential write/reduce/finalize host phases.
    No directory, provider or spool file is touched here.
    """
    n = _require_int(n_frames, "n_frames", minimum=1)
    h = _require_int(height, "height", minimum=1)
    w = _require_int(width, "width", minimum=1)
    c = _require_int(channels, "channels", minimum=1)
    halo = _require_int(halo_px, "halo_px", minimum=0)
    cb = _require_int(column_batch, "column_batch", minimum=1)
    ram_budget = _require_int(ram_budget_bytes, "ram_budget_bytes", minimum=1)
    free_disk = _require_int(free_disk_bytes, "free_disk_bytes", minimum=0)
    resident = _require_int(resident_unit_bytes, "resident_unit_bytes", minimum=0)
    result_unit = _require_int(result_unit_bytes, "result_unit_bytes", minimum=0)
    resources = _normalize_prepare_once_resources(preparation_resources)
    # Validate the reduction block even when it is only used inside candidates.
    _normalize_reduction_block(reduction_block, h, w)
    max_rows = h
    if max_extent_rows is not None:
        max_rows = _require_int(max_extent_rows, "max_extent_rows", minimum=1)
        max_rows = min(h, max_rows)

    def _ev(rows):
        return _price_prepare_once_candidate(
            band_rows=int(rows),
            n_frames=n, height=h, width=w, channels=c, halo_px=halo,
            reduction_block=reduction_block, column_batch=cb,
            ram_budget_bytes=ram_budget, free_disk_bytes=free_disk,
            resident_unit_bytes=resident, result_unit_bytes=result_unit,
            rejection_sink=bool(rejection_sink),
            equalize_rgb=bool(equalize_rgb),
            rejection=str(rejection), combine=str(combine),
            preparation_resources=resources,
        )

    trials = []
    chosen = None
    whole_allowed = bool(max_extent_rows is None or max_rows >= h)
    if whole_allowed:
        whole = _ev(h)
        trials.append({
            "band_rows": h, "mode": whole["mode"],
            "admitted": whole["admitted"], "reasons": list(whole["reasons"]),
            "disk_envelope_bytes": whole["disk"]["disk_envelope_bytes"],
            "ram_peak_bytes": whole["ram"]["peak_bytes"],
        })
        if whole["admitted"]:
            chosen = whole
    if chosen is None:
        hi = min(max_rows, h - 1) if whole_allowed else max_rows
        lo = 1
        best = None
        smallest = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = _ev(mid)
            trials.append({
                "band_rows": mid, "mode": cand["mode"],
                "admitted": cand["admitted"], "reasons": list(cand["reasons"]),
                "disk_envelope_bytes": cand["disk"]["disk_envelope_bytes"],
                "ram_peak_bytes": cand["ram"]["peak_bytes"],
            })
            if mid == 1:
                smallest = cand
            if cand["admitted"]:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
        if best is None and smallest is None:
            # max_rows could be < 1 only if h == 1 and whole failed; use whole.
            smallest = whole if whole_allowed else _ev(1)
        chosen = best
        if chosen is None:
            assert smallest is not None
            reasons = list(smallest["reasons"])
            if len(reasons) > 1:
                reason = "ram_and_disk_insufficient"
            elif reasons:
                reason = reasons[0]
            else:
                reason = "no_admissible_extent"
            return {
                "schema": PREPARE_ONCE_PLAN_SCHEMA,
                "refused": True,
                "reason": str(reason),
                "reasons": reasons,
                "mode": None,
                "band_rows": None,
                "extent_count": 0,
                "extents": [],
                "smallest_unit": smallest,
                "trials": trials,
                "requested": {
                    "n_frames": n, "height": h, "width": w,
                    "channels": c, "halo_px": halo,
                    "reduction_block": reduction_block,
                    "column_batch": cb,
                    "ram_budget_bytes": ram_budget,
                    "free_disk_bytes": free_disk,
                    "resident_unit_bytes": resident,
                    "result_unit_bytes": result_unit,
                    "max_extent_rows": max_extent_rows,
                    "rejection_sink": bool(rejection_sink),
                    "equalize_rgb": bool(equalize_rgb),
                    "rejection": str(rejection),
                    "combine": str(combine),
                    "preparation_resources": dict(resources),
                },
            }
    assert chosen is not None
    _two_producer_ram = _price_prepare_once_producers_for_extents(
        extents=chosen["extents"],
        n_frames=n, height=h, width=w, channels=c,
        column_batch=cb,
        rejection_sink=bool(rejection_sink),
        equalize_rgb=bool(equalize_rgb),
        rejection=str(rejection), combine=str(combine),
        preparation_resources=resources,
        producer_count=2,
        producer_cache_bytes=int(resources.get("producer_cache_bytes", 0)),
    )
    return {
        "schema": PREPARE_ONCE_PLAN_SCHEMA,
        "refused": False,
        "reason": None,
        "reasons": [],
        "mode": str(chosen["mode"]),
        "band_rows": int(chosen["band_rows"]),
        "extent_count": int(chosen["extent_count"]),
        "extents": list(chosen["extents"]),
        "base_cell_payload_bytes": int(chosen["base_cell_payload_bytes"]),
        "cumulative_payload_bytes": int(chosen["cumulative_payload_bytes"]),
        "cumulative_file_bytes": int(chosen["cumulative_file_bytes"]),
        "halo_overlap_bytes": int(chosen["halo_overlap_bytes"]),
        "amplification": float(chosen["amplification"]),
        "expected_preparations": int(n * chosen["extent_count"]),
        "disk": dict(chosen["disk"]),
        "ram": dict(chosen["ram"]),
        "two_producer_ram": _two_producer_ram,
        "trials": trials,
        "preparation_resources": dict(resources),
        "requested": {
            "n_frames": n, "height": h, "width": w,
            "channels": c, "halo_px": halo,
            "reduction_block": reduction_block,
            "column_batch": cb,
            "ram_budget_bytes": ram_budget,
            "free_disk_bytes": free_disk,
            "resident_unit_bytes": resident,
            "result_unit_bytes": result_unit,
            "max_extent_rows": max_extent_rows,
            "rejection_sink": bool(rejection_sink),
            "equalize_rgb": bool(equalize_rgb),
            "rejection": str(rejection),
            "combine": str(combine),
            "preparation_resources": dict(resources),
        },
    }


def _observe_free_bytes_no_create(path) -> int:
    """Observe free bytes on the nearest existing ancestor, creating nothing."""
    if path is None:
        raise ExternalSpoolPathError("spool_root is required for disk observation")
    probe = Path(path)
    try:
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return int(shutil.disk_usage(str(probe)).free)
    except Exception as exc:  # noqa: BLE001 - typed refusal below
        raise ExternalDiskShortfall(
            f"cannot observe free space for {path!r}: {exc}"
        ) from exc


def _po_plain_int(value, name: str, *, minimum: int = 0) -> int | None:
    """Return a plain integer or None for malformed/boolean admission fields."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    value = int(value)
    if value < minimum:
        return None
    return value


def validate_prepare_once_gpu_admission(
    admission,
    *,
    n_frames: int,
    channels: int,
    actual_positions: int,
    actual_interior_hw,
    a1_host_peak_bytes: int,
    a1_ram_budget_bytes: int,
) -> dict:
    """Bind an originally admitted external GPU record to ACTUAL A1 geometry.

    The product's GPU admission was computed before the prepare-once plan knew
    its actual reduction-block/micro-batch geometry. This pure check rejects a
    missing/malformed/type-invalid record, a frame/channel mismatch, a
    microbatch larger than the admitted batch/device block, a required device
    workspace above the ORIGINALLY admitted cap (including residual), or an A1
    host peak above the admitted host phase/reserve budget. It never enlarges
    the admitted cap and never raises on hostile/malformed records.
    """
    rec: dict = {
        "schema": "zemosaic-prepare-once-gpu-admission-binding-v1",
        "ok": False,
        "reason": None,
        "detail": None,
        "actual_positions": int(actual_positions),
        "actual_interior_hw": [
            int(actual_interior_hw[0]), int(actual_interior_hw[1])
        ],
        "n_frames": int(n_frames),
        "channels": int(channels),
        "a1_host_peak_bytes": int(a1_host_peak_bytes),
        "a1_ram_budget_bytes": int(a1_ram_budget_bytes),
        "required_block_bytes": None,
        "required_block_with_residual_bytes": None,
        "original_device_budget_bytes": None,
        "original_block_budget_bytes": None,
        "original_batch_positions": None,
        "host_phase_budget_bytes": None,
        "host_headroom_bytes": None,
        "cap_not_enlarged": True,
    }

    def _decline(reason: str, detail: str) -> dict:
        rec["reason"] = str(reason)
        rec["detail"] = str(detail)
        return rec

    if admission is None:
        return _decline(
            "gpu_admission_missing",
            "prepare-once GPU execution requires the originally admitted "
            "external GPU admission record",
        )
    if not isinstance(admission, dict):
        return _decline(
            "gpu_admission_invalid_type",
            "external GPU admission record must be a mapping, got "
            f"{type(admission).__name__}",
        )
    if admission.get("schema") != zgx.GPU_EXTERNAL_SCHEMA:
        return _decline(
            "gpu_admission_schema_mismatch",
            f"admission schema {admission.get('schema')!r} != "
            f"{zgx.GPU_EXTERNAL_SCHEMA!r}",
        )
    if admission.get("admitted") is not True:
        return _decline(
            "gpu_admission_not_admitted",
            "the original GPU admission record is not admitted",
        )
    if (
        str(admission.get("selected_backend")) != "gpu"
        or str(admission.get("effective_backend")) != "gpu"
    ):
        return _decline(
            "gpu_admission_backend_mismatch",
            "the original admission does not select/execute GPU",
        )
    rec_n = _po_plain_int(admission.get("n_frames"), "n_frames", minimum=1)
    rec_c = _po_plain_int(admission.get("channels"), "channels", minimum=1)
    if rec_n != int(n_frames):
        return _decline(
            "gpu_admission_frames_mismatch",
            f"admission n_frames {rec_n!r} != actual {n_frames}",
        )
    if rec_c != int(channels):
        return _decline(
            "gpu_admission_channels_mismatch",
            f"admission channels {rec_c!r} != actual {channels}",
        )
    pos = _po_plain_int(actual_positions, "actual_positions", minimum=1)
    if pos is None or pos > int(actual_interior_hw[0]) * int(actual_interior_hw[1]) * int(channels):
        return _decline(
            "gpu_admission_invalid_actual_geometry",
            "actual A1 microbatch geometry is invalid",
        )
    batch = admission.get("batch")
    device = admission.get("device")
    host = admission.get("host")
    policy = admission.get("policy")
    if not isinstance(batch, dict) or not isinstance(device, dict):
        return _decline(
            "gpu_admission_malformed",
            "admission is missing its batch/device records",
        )
    admitted_batch = _po_plain_int(
        batch.get("selected"), "batch.selected", minimum=1
    )
    if admitted_batch is None:
        admitted_batch = _po_plain_int(
            batch.get("positions"), "batch.positions", minimum=1
        )
    if admitted_batch is None:
        return _decline(
            "gpu_admission_malformed",
            "admission batch selected/positions is invalid",
        )
    rec["original_batch_positions"] = int(admitted_batch)
    device_budget = _po_plain_int(
        device.get("budget_bytes"), "device.budget_bytes", minimum=1
    )
    block_budget = _po_plain_int(
        device.get("block_budget_bytes"),
        "device.block_budget_bytes",
        minimum=1,
    )
    if device_budget is None or block_budget is None:
        return _decline(
            "gpu_admission_malformed",
            "admission device cap fields are missing/invalid",
        )
    rec["original_device_budget_bytes"] = int(device_budget)
    rec["original_block_budget_bytes"] = int(block_budget)
    if pos > admitted_batch:
        return _decline(
            "gpu_admission_oversize_microbatch",
            f"actual A1 microbatch positions {pos} exceed originally "
            f"admitted batch {admitted_batch}",
        )
    device_positions = device.get("block_positions")
    if device_positions is not None:
        dp = _po_plain_int(
            device_positions, "device.block_positions", minimum=1
        )
        if dp is None or pos > dp:
            return _decline(
                "gpu_admission_oversize_device_block",
                f"actual A1 microbatch positions {pos} exceed admitted "
                f"device block positions {device_positions!r}",
            )
    required = zgx.external_gpu_block_bytes(
        n_frames=int(n_frames), positions=int(pos)
    )
    residual = int(zgx.GPU_EXTERNAL_FIXED_RESIDUAL_BYTES)
    if isinstance(policy, dict):
        _pr = _po_plain_int(
            policy.get("fixed_residual_bytes"),
            "policy.fixed_residual_bytes",
            minimum=0,
        )
        if _pr is not None:
            residual = int(_pr)
    required_with_residual = int(required) + int(residual)
    rec["required_block_bytes"] = int(required)
    rec["required_block_with_residual_bytes"] = int(required_with_residual)
    if required > block_budget or required_with_residual > device_budget:
        return _decline(
            "gpu_admission_exceeds_device_cap",
            f"actual A1 block {required} B (+ residual {residual} B = "
            f"{required_with_residual} B) exceeds originally admitted cap "
            f"(block {block_budget} B, budget {device_budget} B)",
        )
    host_phase_values = []
    if isinstance(host, dict):
        val = _po_plain_int(
            host.get("phase_budget_bytes"), "host.phase_budget_bytes",
            minimum=1,
        )
        if val is not None:
            host_phase_values.append(val)
    if isinstance(policy, dict):
        val = _po_plain_int(
            policy.get("host_phase_budget_bytes"),
            "policy.host_phase_budget_bytes",
            minimum=1,
        )
        if val is not None:
            host_phase_values.append(val)
    if not host_phase_values:
        return _decline(
            "gpu_admission_host_budget_missing",
            "admission has no host phase/reserve budget to bind A1 host peak",
        )
    host_phase = min(int(v) for v in host_phase_values)
    rec["host_phase_budget_bytes"] = int(host_phase)
    rec["host_headroom_bytes"] = int(host_phase) - int(a1_host_peak_bytes)
    if int(a1_host_peak_bytes) > int(a1_ram_budget_bytes):
        return _decline(
            "gpu_admission_host_budget_insufficient",
            f"A1 host peak {a1_host_peak_bytes} B exceeds A1 RAM budget "
            f"{a1_ram_budget_bytes} B",
        )
    if int(a1_host_peak_bytes) > host_phase:
        return _decline(
            "gpu_admission_host_budget_insufficient",
            f"A1 host peak {a1_host_peak_bytes} B exceeds originally admitted "
            f"host phase/reserve budget {host_phase} B",
        )
    rec["ok"] = True
    rec["reason"] = "gpu_admission_bound"
    rec["detail"] = (
        f"actual A1 microbatch {pos} positions ({required} B + residual "
        f"{residual} B) <= originally admitted cap; A1 host peak "
        f"{a1_host_peak_bytes} B <= host budget {host_phase} B"
    )
    return rec


def _release_memmap_pair(*arrays) -> None:
    for arr in arrays:
        if arr is None:
            continue
        try:
            arr.flush()
        except Exception:  # noqa: BLE001 - cleanup must not mask failure
            pass
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:  # noqa: BLE001
                pass


def _close_readonly_memmaps(*arrays) -> int:
    """Unmap read-only memmap arrays without a flush and without touching data.

    Callers must drop every ndarray/view reference to these mappings before
    calling and must never access the closed arrays afterwards. Returns the
    number of mappings whose ``close`` raised (cleanup is best effort, but the
    caller records the failure and never reads the old objects again).
    """
    failures = 0
    for arr in arrays:
        if arr is None:
            continue
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:  # noqa: BLE001 - unmap attempt must not mask
                failures += 1
    return failures


def _fstat_identity(fd) -> dict | None:
    """Bounded file identity from an open file descriptor (dev/ino/size).

    Captured via os.fstat() on the live handle: this is the identity of the
    file actually opened, not derived a posteriori from a path that may have
    been replaced between open and stat.
    """
    try:
        st = os.fstat(int(fd))
        identity = {
            "dev": int(st.st_dev),
            "ino": int(st.st_ino),
            "size": int(st.st_size),
        }
    except Exception:  # noqa: BLE001 - absent identity never invents values
        return None
    if int(identity["ino"]) <= 0 or int(identity["size"]) <= 0:
        return None
    return identity


def _open_verified(path, expected_identity):
    """Open one payload file with identity verification.

    Uses ``open(path, "r+b")`` so that patches to ``builtins.open`` (e.g. in
    tests that redirect the opened file descriptor) are intercepted. After
    opening, the live file descriptor identity (``os.fstat``) is compared
    against ``expected_identity`` (dev/ino/size), and the path itself is
    checked with ``os.lstat`` (regular file, not a symlink). On any mismatch
    the attempt is quarantined and :class:`ExternalSpoolCorruptError` is raised.
    """
    import stat as _stat
    try:
        lst = os.lstat(path)
    except Exception:
        raise ExternalSpoolCorruptError(
            f"windowed payload path unverifiable (lstat): {path}"
        )
    if not _stat.S_ISREG(lst.st_mode):
        raise ExternalSpoolCorruptError(
            f"windowed payload is not a regular file (symlink or special): {path}"
        )
    path_identity = {
        "dev": int(lst.st_dev),
        "ino": int(lst.st_ino),
        "size": int(lst.st_size),
    }
    fh = open(path, "r+b")
    try:
        fd_identity = _fstat_identity(fh.fileno())
    except Exception:
        fh.close()
        raise
    if fd_identity is None:
        fh.close()
        raise ExternalSpoolCorruptError(
            f"windowed payload fd identity unverifiable: {path}"
        )
    if expected_identity is not None and fd_identity != expected_identity:
        fh.close()
        raise ExternalSpoolCorruptError(
            f"windowed payload fd identity diverged from creation: {path}"
        )
    if expected_identity is not None and path_identity != expected_identity:
        fh.close()
        raise ExternalSpoolCorruptError(
            f"windowed payload path identity diverged from creation: {path}"
        )
    return fh


def _npy_create_full_file(path, shape, dtype):
    """Create one NPY payload file at full size with NO integral mapping.

    The file is created exclusively (``xb`` mode): if a payload already exists
    at the path, creation fails instead of silently truncating or replacing a
    third-party file. The header is written by NumPy's own
    :func:`numpy.lib.format.write_array_header_1_0` (no hand-rolled NPY header
    and no ``mmap.PAGESIZE`` alignment constant). The file is then extended to
    the full payload size by truncation only, so the array contents are never
    materialised and no mapping exists at initialisation.

    Returns ``(data_start, identity)`` where ``identity`` is the bounded
    file identity captured via os.fstat(fh.fileno()) AFTER truncate+flush
    and BEFORE closing the ``xb`` handle -- never derived a posteriori from
    a path that may have been replaced between creation and opening.
    """
    dtype = np.dtype(dtype)
    header = {
        "descr": dtype.str,
        "fortran_order": False,
        "shape": tuple(int(s) for s in shape),
    }
    with open(path, "xb") as fh:
        np_format.write_array_header_1_0(fh, header)
        data_start = int(fh.tell())
        nbytes = int(np.prod(shape)) * int(dtype.itemsize)
        fh.truncate(data_start + nbytes)
        fh.flush()
        os.fsync(fh.fileno())
        identity = _fstat_identity(fh.fileno())
    return data_start, identity


def _memmap_file_identity(path):
    """Bounded stat identity for one spool file, or ``None`` if unverifiable.

    The identity binds dev/inode + size + mtime_ns + ctime_ns. It deliberately
    excludes atime (Windows may update atime on read). On platforms/filesystems
    that do not expose a usable file index (``st_ino <= 0``) or metadata, the
    identity is ``None`` and the caller must not recycle. This detects atomic
    replacement and metadata/size changes without reading or hashing payload
    bytes; a hypothetical in-place rewrite preserving inode, size and
    timestamps remains a documented limit.
    """
    try:
        st = os.stat(path)
        identity = {
            "dev": int(st.st_dev),
            "ino": int(st.st_ino),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "ctime_ns": int(st.st_ctime_ns),
        }
    except Exception:  # noqa: BLE001 - absent identity never invents values
        return None
    if int(identity["ino"]) <= 0 or int(identity["size"]) <= 0:
        return None
    return identity


def _file_identity(path) -> dict | None:
    """Bounded stat identity for one file (dev/ino/size/mtime_ns/ctime_ns).

    Same bounded contract as :func:`_memmap_file_identity`: returns ``None``
    when the platform cannot verify the identity. Callers must refuse to
    proceed when identity cannot be proven.
    """
    return _memmap_file_identity(path)


def _stable_file_identity(path) -> dict | None:
    """Stable file identity for windowed writes (dev/ino/size only).

    Uses os.lstat() (never follows symlinks) and requires the path to be a
    regular file (stat.S_ISREG). Excludes mtime_ns and ctime_ns because they
    naturally change during active writes. Only dev, ino and size are stable
    across writes to the same file. This is sufficient to detect atomic
    replacement (different inode) or truncation (different size) between
    window rotations and publication. A symlink or special file returns None.
    """
    import stat as _stat
    try:
        st = os.lstat(path)
    except Exception:  # noqa: BLE001 - absent identity never invents values
        return None
    if not _stat.S_ISREG(st.st_mode):
        return None
    identity = {
        "dev": int(st.st_dev),
        "ino": int(st.st_ino),
        "size": int(st.st_size),
    }
    if int(identity["ino"]) <= 0 or int(identity["size"]) <= 0:
        return None
    return identity


def _path_presence(path) -> str:
    """Classify a path as ``"present"``, ``"absent"`` or ``"error"``.

    Uses ``os.lstat`` (never follows symlinks). ``FileNotFoundError`` is the
    only confirmed absence; any other OSError is an inspection failure
    (uncertainty), which callers must treat as preserve + quarantine rather
    than as a confirmed absence to delete.
    """
    try:
        os.lstat(path)
    except FileNotFoundError:
        return "absent"
    except OSError:
        return "error"
    return "present"


def _lstat_dir_identity(path) -> tuple | None:
    """Return ``(dev, ino)`` of a directory via ``os.lstat`` (never follows
    symlinks), or ``None`` when the path is not a directory or is
    uninspectable. Used to bind a tile directory to the one this constructor
    created, so an empty-directory cleanup on a creation failure can only
    remove the proven owned directory.
    """
    import stat as _stat
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not _stat.S_ISDIR(st.st_mode):
        return None
    return (int(st.st_dev), int(st.st_ino))


def _extent_memmap_identities(handle):
    return (
        _memmap_file_identity(handle.images_path),
        _memmap_file_identity(handle.weights_path),
    )


def _memmap_identities_match(expected, current) -> bool:
    if not isinstance(expected, tuple) or not isinstance(current, tuple):
        return False
    if len(expected) != 2 or len(current) != 2:
        return False
    if any(item is None for item in expected):
        return False
    if any(item is None for item in current):
        return False
    return current == expected


def _open_extent_memmap_pair(handle, expected=None):
    """Open the two read-only extent payload memmaps, releasing on failure.

    ``expected=None`` is the initial open: it returns the opened pair plus the
    bounded stat identities captured around that open (``(None, None)`` when
    the platform cannot verify them, which disables recycling). With an
    ``expected`` mapping (shapes/dtypes/identities from the initial open), this
    is a pressured reopen: the paths are stat-checked before and after opening
    and must match the SAME initial files; shape/dtype/header/size anomalies
    raise :class:`ExternalSpoolCorruptError`, every acquired mapping is closed
    before re-raising, and no partly-open pair survives.
    """
    is_reopen = expected is not None
    expected_shapes = None
    expected_dtypes = None
    expected_identities = None
    if is_reopen:
        if not isinstance(expected, dict):
            raise ExternalSpoolCorruptError(
                "reopened extent memmap expectation must be a mapping"
            )
        expected_shapes = expected.get("shapes")
        expected_dtypes = expected.get("dtypes")
        expected_identities = expected.get("identities")
    pre_ids = _extent_memmap_identities(handle)
    if is_reopen and not _memmap_identities_match(
        expected_identities, pre_ids
    ):
        raise ExternalSpoolCorruptError(
            "refusing to reopen extent memmaps: file identity changed or "
            "is unverifiable before open"
        )
    new_images = None
    new_weights = None
    identities = (None, None)
    try:
        try:
            new_images = np.load(handle.images_path, mmap_mode="r")
            new_weights = np.load(handle.weights_path, mmap_mode="r")
        except Exception as exc:  # noqa: BLE001 - typed refusal on reopen
            if is_reopen:
                raise ExternalSpoolCorruptError(
                    "reopened extent memmap is unreadable or has an invalid "
                    f"header/type/size: {type(exc).__name__}: {exc}"
                ) from exc
            raise
        got_shapes = (
            tuple(new_images.shape), tuple(new_weights.shape)
        )
        got_dtypes = (
            np.dtype(new_images.dtype), np.dtype(new_weights.dtype)
        )
        if expected_shapes is not None and got_shapes != expected_shapes:
            raise ExternalSpoolCorruptError(
                "reopened extent memmap geometry changed: expected "
                f"{expected_shapes!r}, got {got_shapes!r}"
            )
        if expected_dtypes is not None and got_dtypes != expected_dtypes:
            raise ExternalSpoolCorruptError(
                "reopened extent memmap dtype changed: expected "
                f"{expected_dtypes!r}, got {got_dtypes!r}"
            )
        float32 = np.dtype("float32")
        if got_dtypes != (float32, float32):
            raise ExternalSpoolCorruptError(
                "extent memmap dtype must be float32 for both payloads, got "
                f"{got_dtypes!r}"
            )
        post_ids = _extent_memmap_identities(handle)
        if is_reopen:
            if not _memmap_identities_match(expected_identities, post_ids):
                raise ExternalSpoolCorruptError(
                    "refusing reopened extent memmaps: file identity differs "
                    "from the initially verified extent files"
                )
            identities = expected_identities
        else:
            if (
                pre_ids[0] is not None
                and pre_ids[1] is not None
                and pre_ids == post_ids
            ):
                identities = post_ids
    except Exception:
        _close_readonly_memmaps(new_images, new_weights)
        new_images = new_weights = None
        raise
    return new_images, new_weights, identities


def _observe_memmap_capacity(probe):
    """Independent bounded host-capacity observation for memmap recycling.

    Returns ``(available_bytes, status)``. ``status`` is ``None`` on a valid
    observation, otherwise a bounded token (``probe_unavailable``,
    ``probe_error:<Type>`` or ``probe_invalid``). A missing/failed/invalid
    probe never fabricates RAM and never raises into the reduction path.
    """
    try:
        if probe is None:
            obs = zrec.default_capacity_probe()
        else:
            obs = probe()
    except Exception as exc:  # noqa: BLE001 - fail open, never invent RAM
        if probe is None and isinstance(exc, zrec.ObservationError):
            return None, "probe_unavailable"
        return None, f"probe_error:{type(exc).__name__}"
    if isinstance(obs, dict):
        val = obs.get("raw_available_bytes")
        if val is None:
            val = obs.get("available_bytes")
    else:
        val = obs
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, np.integer))
        or int(val) < 0
    ):
        return None, "probe_invalid"
    return int(val), None


class _ExtentProof:
    """One driver-owned table, borrowed synchronously by writer and reducers."""

    def __init__(self, spool, geometry, stats):
        from ._spool_integrity import ReceiptTable
        self.attempt = spool.attempt_dir
        self.geometry = geometry
        self.stats = stats
        self.binding = None
        self.table = ReceiptTable(**geometry, budget_bytes=stats["peak_bytes"])

    @staticmethod
    def _paths(tile):
        return (Path(tile.images_path), Path(tile.weights_path))

    def bind(self, session):
        if (self.binding is not None or not session._windowed
                or session.spool.attempt_dir != self.attempt):
            raise ExternalPayloadIntegrityError("invalid receipt writer binding")
        self.binding = (self._paths(session), (session._im_identity, session._w_identity))
        self.check(session)

    def check(self, tile):
        paths = self._paths(tile)
        ids = tuple(_stable_file_identity(path) for path in paths)
        if (None in ids or self.binding != (paths, ids)
                or (tile.y0, tile.y1, tile.x0, tile.x1) != self.geometry["interior"]
                or (tile.ey0, tile.ey1, tile.ex0, tile.ex1) != self.geometry["expanded"]):
            raise ExternalPayloadIntegrityError("A1 receipt extent or file identity changed")

    def verify(self, tile, rect, images, weights):
        self.check(tile)
        start = time.perf_counter()
        self.table.verify(rect, images, weights)
        self.stats["verify_s"] += time.perf_counter() - start
        # Counts checks, including rechecks on a GPU retry, not unique tiles.
        self.stats["verified_blocks"] += 1


def _proof_geometry(extent, n, c):
    return dict(
        n_frames=n, channels=c,
        interior=tuple(extent[k] for k in ("y0", "y1", "x0", "x1")),
        expanded=tuple(extent[k] for k in ("ey0", "ey1", "ex0", "ex1")),
        block_hw=tuple(extent["reduction_block_hw"]),
    )


def prepare_once_proof_bytes(extents, n_frames, channels, window_bytes):
    """One driver-owned receipt table at a time, shared pricing at plan/run."""
    from ._spool_integrity import required_bytes

    if (isinstance(window_bytes, bool)
            or not isinstance(window_bytes, (int, np.integer))
            or window_bytes < 1):
        raise ValueError("verified A1 requires positive integer write_window_bytes")
    peak = 0
    for extent in extents:
        h, w = extent["extended_hw"]
        frame = int(h) * int(w) * (int(channels) + 1) * 4
        if int(window_bytes) < frame:
            raise ExternalBudgetError(
                f"write_window_bytes must cover one contribution ({frame} B)"
            )
        peak = max(peak, required_bytes(**_proof_geometry(extent, n_frames, channels)))
    if not peak:
        raise ExternalBudgetError("cannot price A1 proofs without extents")
    return peak


def run_cell_prepare_once_external(
    provider,
    request: CanonicalStackRequest,
    *,
    spool_root,
    column_batch: int,
    reduction_block=None,
    ram_budget_bytes: int,
    free_disk_bytes: int | None = None,
    disk_free_probe=None,
    resident_unit_bytes: int = 0,
    result_unit_bytes: int = 0,
    max_extent_rows: int | None = None,
    preparation_resources=None,
    checkpoint_root=None,
    checkpoint_run_id=None,
    checkpoint_source_digest=None,
    checkpoint_policy: str = "recompute_corrupt",
    checkpoint_out: dict | None = None,
    checkpoint_tile_size=None,
    checkpoint_column_batch=None,
    checkpoint_a1_resume: bool = False,
    producers: int = 1,
    producer_factory=None,
    producer_drain_timeout_s: float = 5.0,
    live_ram_probe=None,
    cpu_count_probe=None,
    fixed=None,
    rejection_sink=None,
    cell_id: str = "cell",
    attempt_id: str = "attempt",
    keep_spool: bool = False,
    cleanup_on_success: bool = True,
    spool_out: dict | None = None,
    prepare_once_out: dict | None = None,
    owner_token: str | None = None,
    owner_record: dict | None = None,
    owner_liveness=None,
    stale_policy: str = "discard",
    retain_on_failure: bool = False,
    gpu_fallback_out: dict | None = None,
    memory_probe=None,
    progress_probe=None,
    provider_factory=None,
    preparation_budget: dict | None = None,
    preparation_gate=None,
    tile_gate=None,
    tile_observe=None,
    gpu_probe=None,
    gpu_admission=None,
    memmap_pressure_probe=None,
    memmap_recycle_out: dict | None = None,
    require_gpu_backend: bool | None = None,
    write_window_bytes: int | None = None,
    verify_spool_payload: bool = False,
) -> CanonicalStackResult:
    """Prepare each frame ONCE per admitted preparation extent, then reduce
    full-N spatial blocks from that single spooled extent.

    Inner guarded A1 mechanism: not selected by any default policy, scheduler or
    GUI setting. It reuses the exact canonical preparation, taper, transaction,
    spool, all-N reducer, finalization, backend guards and GPU fallback rules of
    the existing external route. Legacy M33 provider_factory/preparation_budget/
    preparation_gate are refused here (no stale old-tile grant); optional A1
    two-producer preparation uses an explicit independent ``producer_factory``
    and its own grant priced on the actual admitted extent geometry, with an
    explicit serial admission fallback. The unit of preparation is the whole
    Cell when admitted, otherwise the widest admitted horizontal band; the unit
    of reduction is an independent spatial block partition of that extent interior.
    Both extents and blocks are planned/priced BEFORE any result plane or spool
    materialization; disk refusal raises :class:`ExternalDiskShortfall`, host
    RAM refusal raises :class:`ExternalBudgetError`. GPU execution requires the
    originally admitted external GPU record re-bound to the actual A1
    microbatch geometry and host peak.
    """
    if not isinstance(verify_spool_payload, bool):
        raise ValueError("verify_spool_payload requires an explicit bool")
    if verify_spool_payload and (
        isinstance(write_window_bytes, bool)
        or not isinstance(write_window_bytes, (int, np.integer))
        or write_window_bytes < 1
    ):
        raise ValueError("verify_spool_payload requires positive integer write_window_bytes")
    if not isinstance(request, CanonicalStackRequest):
        raise CanonicalStackValidationError(
            f"request must be a CanonicalStackRequest, got {type(request).__name__}"
        )
    # ZM-GPU-05: gpu_native_reductions=True is only meaningful on the gpu
    # backend here. Refuse before ANY allocation/provider/plan work (never a
    # silent strict fallback), so a native request cannot accidentally run
    # strict on CPU.
    if not isinstance(request.gpu_native_reductions, bool):
        raise CanonicalStackValidationError(
            f"gpu_native_reductions must be a bool, got "
            f"{type(request.gpu_native_reductions).__name__}"
        )
    if request.gpu_native_reductions and str(request.backend).strip().lower() != "gpu":
        raise CanonicalStackValidationError(
            "gpu_native_reductions=True requires the gpu backend; got "
            f"{request.backend!r} (never falls back to CPU)"
        )
    # ZM-GPU-05 (rework-1): refuse winsor/none/median in ON BEFORE any
    # phase1/preparation/spool work (previously refused only inside the
    # reducer, after preparation).
    if request.gpu_native_reductions:
        _rej = str(request.rejection).strip().lower()
        _comb = str(request.combine).strip().lower()
        if _rej != "kappa_sigma":
            raise CanonicalStackValidationError(
                "gpu_native_reductions=True requires kappa_sigma rejection; "
                f"got {request.rejection!r} (winsor/none are refused before "
                "any work)"
            )
        if _comb != "mean":
            raise CanonicalStackValidationError(
                "gpu_native_reductions=True requires mean combine; got "
                f"{request.combine!r} (median is refused before any work)"
            )
    if (
        provider_factory is not None
        or preparation_budget is not None
        or preparation_gate is not None
    ):
        raise CanonicalStackValidationError(
            "prepare-once A1 accepts serial preparation only; "
            "provider_factory/preparation_budget/preparation_gate are "
            "refused before any allocation or provider work"
        )
    if (
        isinstance(producers, bool)
        or not isinstance(producers, int)
        or int(producers) not in (1, 2)
    ):
        raise CanonicalStackValidationError(
            f"producers must be 1 or 2, got {producers!r}"
        )
    if producer_factory is not None and not callable(producer_factory):
        raise CanonicalStackValidationError("producer_factory must be callable")
    if (
        isinstance(producer_drain_timeout_s, bool)
        or not isinstance(producer_drain_timeout_s, (int, float))
        or not np.isfinite(float(producer_drain_timeout_s))
        or float(producer_drain_timeout_s) <= 0.0
    ):
        raise CanonicalStackValidationError(
            "producer_drain_timeout_s must be a finite positive number, got "
            f"{producer_drain_timeout_s!r}"
        )
    if live_ram_probe is not None and not callable(live_ram_probe):
        raise CanonicalStackValidationError("live_ram_probe must be callable")
    if cpu_count_probe is not None and not callable(cpu_count_probe):
        raise CanonicalStackValidationError("cpu_count_probe must be callable")
    if memmap_pressure_probe is not None and not callable(memmap_pressure_probe):
        raise CanonicalStackValidationError("memmap_pressure_probe must be callable")
    if memmap_recycle_out is not None and not isinstance(memmap_recycle_out, dict):
        raise CanonicalStackValidationError("memmap_recycle_out must be a dict")
    token = _resolve_backend(request.backend)
    if checkpoint_root is not None:
        if rejection_sink is None:
            raise CanonicalStackValidationError(
                "durable tile checkpoints require a counting rejection sink; "
                "a dense (N,H,W,C) rejection mask cannot be reconstructed from "
                "reduced checkpoints (no N-axis mask is ever archived)"
            )
        if str(token) not in ("cpu", "gpu"):
            raise CanonicalStackValidationError(
                "durable tile checkpoints require the canonical cpu or gpu "
                f"backend; requested backend {token!r} is refused"
            )
        if (
            not isinstance(checkpoint_source_digest, str)
            or not checkpoint_source_digest
        ):
            raise CanonicalStackValidationError(
                "durable tile checkpoints require a strong frozen source "
                "binding digest (pixels + WCS/transforms + canvas/patch + "
                "mask/calibration); labels alone are not enough. Refusing "
                "activation instead of silently reusing or disabling"
            )
        if (
            isinstance(checkpoint_tile_size, bool)
            or not isinstance(checkpoint_tile_size, (int, np.integer))
            or int(checkpoint_tile_size) < 1
        ):
            raise CanonicalStackValidationError(
                "A1 durable tile checkpoints require an explicit positive "
                "checkpoint_tile_size (legacy canonical tile), got "
                f"{checkpoint_tile_size!r}"
            )
    effective_token = str(token)
    gpu_active = str(token) == "gpu"
    _durable_gpu_required = (
        bool(checkpoint_run_id is not None and str(token) == "gpu")
        if require_gpu_backend is None
        else bool(require_gpu_backend and str(token) == "gpu")
    )
    # ZM-GPU-05: gpu_native_reductions ON forbids ANY CPU fallback, with or
    # without a store. Reuse the durable-GPU machinery (point-of-use clamp,
    # bounded GPU sub-batch, then a clear error) so a native cell never silently
    # recomputes a block on CPU and never mixes native with strict blocks.
    _native_gpu_required = bool(request.gpu_native_reductions and str(token) == "gpu")
    if _native_gpu_required:
        _durable_gpu_required = True
    # Only a transient device clamp can be revisited. The host plan,
    # checkpoint identity and original admission remain immutable.
    _gpu02 = None
    _gpu02_band = None
    _gpu02_device = None
    _gpu_exec_column_batch = int(column_batch)
    for attr in ("n_frames", "height", "width", "channels", "original_mono"):
        if not hasattr(provider, attr):
            raise CanonicalStackValidationError(
                f"provider is missing attribute {attr!r}"
            )
    if provider.n_frames != len(request.images):
        raise CanonicalStackValidationError(
            f"provider.n_frames {provider.n_frames} != request.images length "
            f"{len(request.images)}"
        )
    c = int(provider.channels)
    n = int(provider.n_frames)
    h = int(provider.height)
    w = int(provider.width)
    if int(column_batch) < 1 or isinstance(column_batch, bool):
        raise CanonicalStackValidationError(
            f"column_batch must be an int >= 1, got {column_batch!r}"
        )
    taper_kind, taper_px, taper_floor, halo = _resolve_taper(request)
    if rejection_sink is not None:
        _validate_rejection_sink(rejection_sink, n, h, w, c)

    # ---- Plan and refuse BEFORE any phase-1/provider/result/spool work ----
    _live_free = free_disk_bytes
    if _live_free is None:
        if disk_free_probe is not None:
            _live_free = int(disk_free_probe())
        else:
            _live_free = _observe_free_bytes_no_create(spool_root)
    plan = plan_prepare_once_extents(
        n_frames=n,
        height=h,
        width=w,
        channels=c,
        halo_px=int(halo),
        reduction_block=reduction_block,
        column_batch=int(column_batch),
        ram_budget_bytes=int(ram_budget_bytes),
        free_disk_bytes=int(_live_free),
        resident_unit_bytes=int(resident_unit_bytes),
        result_unit_bytes=int(result_unit_bytes),
        rejection_sink=rejection_sink is not None,
        equalize_rgb=bool(request.equalize_rgb),
        rejection=str(request.rejection),
        combine=str(request.combine),
        max_extent_rows=max_extent_rows,
        preparation_resources=preparation_resources,
    )
    if plan.get("refused"):
        if prepare_once_out is not None:
            prepare_once_out.update({
                "schema": PREPARE_ONCE_RUNTIME_SCHEMA,
                "refused": True,
                "reason": str(plan.get("reason")),
                "plan": dict(plan),
                "preparations": 0,
                "extent_count": 0,
            })
        smallest = plan.get("smallest_unit") or {}
        disk = smallest.get("disk") or {}
        ram = smallest.get("ram") or {}
        msg = (
            f"prepare-once refused before materialization ({plan.get('reason')}): "
            f"smallest exact unit band_rows={smallest.get('band_rows')} "
            f"disk envelope {disk.get('disk_envelope_bytes')} B vs free "
            f"{disk.get('free_bytes')} B, host peak {ram.get('peak_bytes')} B "
            f"vs budget {ram.get('budget_bytes')} B, amplification "
            f"{smallest.get('amplification')}"
        )
        if "disk_envelope_unavailable" in (plan.get("reasons") or []):
            raise ExternalDiskShortfall(msg)
        raise ExternalBudgetError(msg)

    def _observe_live_ram():
        if live_ram_probe is None:
            return None, None
        try:
            obs = live_ram_probe()
        except Exception as exc:  # noqa: BLE001 - fail closed for two-producer only
            return None, f"live_ram_probe_error:{type(exc).__name__}"
        if isinstance(obs, dict):
            val = obs.get("raw_available_bytes")
            if val is None:
                val = obs.get("available_bytes")
        else:
            val = obs
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
            return None, "live_ram_probe_invalid"
        return int(val), None

    def _observe_cpu_count():
        try:
            if cpu_count_probe is not None:
                val = cpu_count_probe()
            else:
                val = os.cpu_count()
        except Exception as exc:  # noqa: BLE001
            return None, f"cpu_count_probe_error:{type(exc).__name__}"
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 0:
            return None, "cpu_count_invalid"
        return int(val), None

    _plan_resources = dict(plan.get("preparation_resources") or {})
    _producer_cache_bytes = int(
        _plan_resources.get("producer_cache_bytes", 0) or 0
    )
    _plan_extents = list(plan["extents"])
    _max_ext_ext_hw = [
        max(int(e["extended_hw"][0]) for e in _plan_extents),
        max(int(e["extended_hw"][1]) for e in _plan_extents),
    ]
    _max_ext_block_hw = [
        max(int(e["reduction_block_hw"][0]) for e in _plan_extents),
        max(int(e["reduction_block_hw"][1]) for e in _plan_extents),
    ]
    _serial_grant_geometry = {
        "max_extent_extended_hw": _max_ext_ext_hw,
        "max_extent_reduction_block_hw": _max_ext_block_hw,
        "grant_bytes_by_extent": [
            int(e.get("preparation_grant_peak_bytes", 0))
            for e in _plan_extents
        ],
    }
    _two_bound = plan.get("two_producer_ram")
    if not isinstance(_two_bound, dict):
        _two_bound = _price_prepare_once_producers_for_extents(
            extents=_plan_extents,
            n_frames=int(n), height=int(h), width=int(w), channels=int(c),
            column_batch=int(column_batch),
            rejection_sink=rejection_sink is not None,
            equalize_rgb=bool(request.equalize_rgb),
            rejection=str(request.rejection), combine=str(request.combine),
            preparation_resources=_plan_resources,
            producer_count=2,
            producer_cache_bytes=_producer_cache_bytes,
        )
    # Extents are sequential: at most one receipt table overlaps any
    # preparation or reduction peak. Keep the underlying plan unchanged.
    _proof_peak = 0
    _proof_stats = None
    if verify_spool_payload:
        _proof_peak = prepare_once_proof_bytes(
            _plan_extents, n, c, write_window_bytes
        )
        _proof_stats = {
            "peak_bytes": _proof_peak, "window_bytes": int(write_window_bytes),
            "verified_blocks": 0, "recorded_frames": 0,
            "record_s": 0.0, "verify_s": 0.0,
        }
    _serial_peak = int(plan["ram"]["peak_bytes"]) + _proof_peak
    if verify_spool_payload and _serial_peak > int(ram_budget_bytes):
        raise ExternalBudgetError(
            f"A1 payload proofs require {_proof_peak} B in addition to "
            f"the serial plan; total {_serial_peak} B exceeds {ram_budget_bytes} B"
        )
    _producer_admission = {
        "schema": "zemosaic-prepare-once-producer-admission-v1",
        "requested_producers": int(producers),
        "initial_effective_producers": 1,
        "effective_producers": 1,
        "mode": "serial",
        "fallback": False,
        "fallback_stage": None,
        "reason": None,
        "detail": None,
        "fallback_at_extent": None,
        "sticky_fallback_reason": None,
        "authorized_ram_bytes": int(ram_budget_bytes),
        "live_available_bytes": None,
        "cpu_count": None,
        "producer_factory_supplied": producer_factory is not None,
        "producer_cache_bytes": int(_producer_cache_bytes),
        "producer_grant_bytes": int(
            max(
                (int(e.get("preparation_grant_peak_bytes", 0))
                 for e in _plan_extents),
                default=0,
            )
        ),
        "grant_geometry": dict(_serial_grant_geometry),
        "two_producer_grant_geometry": {
            "max_extent_extended_hw": list(_two_bound["max_extent_extended_hw"]),
            "max_extent_reduction_block_hw": list(
                _two_bound["max_extent_reduction_block_hw"]
            ),
            "grant_bytes_by_extent": list(
                _two_bound.get("grant_bytes_by_extent") or []
            ),
        },
        "two_producer_ram": dict(_two_bound),
        "serial_host_peak_bytes": _serial_peak,
        "admitted_host_peak_bytes": _serial_peak,
        "effective_host_peak_bytes": _serial_peak,
    }
    _effective_producers = 1
    if int(producers) == 2:
        _cpu_count, _cpu_err = _observe_cpu_count()
        _live_val, _live_err = _observe_live_ram()
        _producer_admission["cpu_count"] = _cpu_count
        _producer_admission["live_available_bytes"] = _live_val
        _two_peak = int(_two_bound["peak_bytes"]) + _proof_peak
        _fallback_reason = None
        _fallback_detail = None
        if not callable(producer_factory):
            _fallback_reason = "producer_factory_missing"
            _fallback_detail = (
                "two producers requested without an independent producer_factory"
            )
        elif _cpu_err is not None:
            _fallback_reason = _cpu_err
            _fallback_detail = "CPU authorization probe failed"
        elif _cpu_count is None or _cpu_count < 2:
            _fallback_reason = "insufficient_cpu_count"
            _fallback_detail = (
                f"two producers need >=2 CPUs, observed {_cpu_count!r}"
            )
        elif _two_peak > int(ram_budget_bytes):
            _fallback_reason = "two_producer_ram_insufficient"
            _fallback_detail = (
                f"two-producer host peak {_two_peak} B exceeds authorized RAM "
                f"budget {int(ram_budget_bytes)} B"
            )
        elif live_ram_probe is not None:
            if _live_err is not None:
                _fallback_reason = _live_err
                _fallback_detail = "live available-RAM probe failed"
            elif _live_val is None:
                _fallback_reason = "live_ram_unknown"
                _fallback_detail = "live available RAM was not observed"
            elif _live_val < _two_peak:
                _fallback_reason = "live_ram_below_two_producer_bound"
                _fallback_detail = (
                    f"live available {_live_val} B < two-producer bound "
                    f"{_two_peak} B"
                )
        if _fallback_reason is not None:
            _producer_admission.update({
                "fallback": True,
                "fallback_stage": "start",
                "reason": str(_fallback_reason),
                "detail": str(_fallback_detail),
                "sticky_fallback_reason": str(_fallback_reason),
            })
        else:
            _effective_producers = 2
            _admitted_peak = max(_serial_peak, _two_peak)
            _producer_admission.update({
                "initial_effective_producers": 2,
                "effective_producers": 2,
                "mode": "two_producer",
                "reason": "two_producer_ram_and_cpu_admitted",
                "detail": (
                    f"two-producer peak {_two_peak} B <= authorized budget "
                    f"{int(ram_budget_bytes)} B; grant geometry "
                    f"{_two_bound['max_extent_extended_hw']}"
                ),
                "admitted_host_peak_bytes": int(_admitted_peak),
                "effective_host_peak_bytes": int(_admitted_peak),
            })
    else:
        _producer_admission.update({
            "reason": "requested_serial",
            "detail": "serial preparation explicitly requested",
        })
    _effective_host_peak_bytes = int(
        _producer_admission["effective_host_peak_bytes"]
    )

    # Actual A1 microbatch geometry is derived from the admitted plan BEFORE
    # phase-1/result/spool allocation, and GPU execution is bound to it + the
    # originally admitted GPU cap/host reserve before any GPU attempt.
    _max_block_h = max(
        (int(e["reduction_block_hw"][0]) for e in plan["extents"]), default=1
    )
    _max_block_w = max(
        (int(e["reduction_block_hw"][1]) for e in plan["extents"]), default=1
    )
    _po_resolved = resolve_column_batch(
        int(column_batch),
        interior_hw=(int(_max_block_h), int(_max_block_w)),
        channels=int(c),
    )
    _po_positions = int(_po_resolved["batch_positions"])
    _rb_h, _rb_w = _normalize_reduction_block(reduction_block, h, w)
    if checkpoint_root is not None:
        if (
            int(_rb_h) != int(checkpoint_tile_size)
            or int(_rb_w) != int(checkpoint_tile_size)
        ):
            raise PrepareOnceCheckpointUnsupported(
                "A1 durable tile checkpoints require the reduction block "
                f"extent to equal the legacy canonical tile "
                f"{int(checkpoint_tile_size)}x{int(checkpoint_tile_size)}, got "
                f"{_rb_h}x{_rb_w}; refusing to mix checkpoint geometries"
            )
        if plan.get("mode") != "whole_cell" or int(plan["extent_count"]) != 1:
            raise PrepareOnceCheckpointUnsupported(
                "A1 durable tile checkpoints require a whole-cell preparation "
                "extent so reduction blocks match the legacy canonical tile "
                f"grid (planned mode={plan.get('mode')!r}, extents="
                f"{plan.get('extent_count')!r}); falling back rather than "
                "silently disabling checkpoints"
            )
    _device_point = {"done": False, "fallback": None, "point_of_use": None}
    _gpu_admission_binding = None
    if str(token) == "gpu":
        _gpu_admission_binding = validate_prepare_once_gpu_admission(
            gpu_admission,
            n_frames=int(n),
            channels=int(c),
            actual_positions=int(_po_positions),
            actual_interior_hw=(int(_max_block_h), int(_max_block_w)),
            a1_host_peak_bytes=int(_effective_host_peak_bytes),
            a1_ram_budget_bytes=int(ram_budget_bytes),
        )
        if not bool(_gpu_admission_binding.get("ok")):
            if _durable_gpu_required:
                raise ExternalGpuDurableContractError(
                    f"durable GPU-frozen cell {cell_id!r} failed A1 GPU "
                    "admission binding before preparation "
                    f"({_gpu_admission_binding.get('reason')}: "
                    f"{_gpu_admission_binding.get('detail')})",
                    cell_id=str(cell_id),
                    reason=str(_gpu_admission_binding.get("reason")),
                    detail=str(_gpu_admission_binding.get("detail")),
                    record=dict(_gpu_admission_binding),
                )
            gpu_active = False
            effective_token = "cpu"
            _device_point["done"] = True
            _device_point["fallback"] = {
                "tile": 0,
                "reason": str(_gpu_admission_binding.get("reason")),
                "detail": str(_gpu_admission_binding.get("detail")),
                "record": dict(_gpu_admission_binding),
            }

    def _live(fields: dict) -> None:
        if progress_probe is None:
            return
        try:
            progress_probe(dict(fields))
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    _live({
        "phase": "phase1",
        "force": True,
        "prepare_once_mode": str(plan["mode"]),
        "extent_total": int(plan["extent_count"]),
    })
    p1 = _fixed_phase1(provider, request, fixed)

    science_c = np.empty((h, w, c), dtype=np.float32)
    weight_sum_c = np.zeros((h, w, c), dtype=np.float64)
    valid_mask_c = np.zeros((h, w, c), dtype=bool)
    surviving_c = np.zeros((h, w, c), dtype=np.int64)
    support_w1 = np.zeros((h, w), dtype=np.float64)
    support_w2 = np.zeros((h, w), dtype=np.float64)
    if rejection_sink is None:
        rejection_mask = np.zeros((n, h, w, c), dtype=bool)
        rejection_mask_out = rejection_mask
    else:
        rejection_mask = None
        rejection_mask_out = None

    iterations_used = 0
    initial_count = 0
    rejected_count = 0
    low_n_count = 0
    degenerate_count = 0
    # ZM-GPU-05: native-reduction counters aggregated across the executed
    # reduction blocks of this cell (present only when gpu_native_reductions ON).
    _native_run_agg = {
        "native_std_columns": 0,
        "native_sum_columns": 0,
        "host_full_block_reductions": 0,
        "guard_std_columns": 0,
        "guard_science_columns": 0,
        "transfer_bytes": 0,
        "total_columns": 0,
        "steps": 0,
    }
    # Reduction blocks covered by the counters above. Blocks restored from a
    # checkpoint execute no reduction and are deliberately NOT covered.
    _native_run_blocks = 0
    _native_run_active = bool(request.gpu_native_reductions)
    # Bounded streaming aggregates for executed reduction-block/micro-block
    # telemetry: no per-block dict list is ever accumulated.
    _batch_agg = {
        "reduction_blocks": 0,
        "micro_blocks": 0,
        "max_block_positions": 0,
        "max_block_interior_hw": None,
        "rows_per_batch_at_max": None,
        "cols_per_batch_at_max": None,
        "max_blocks_in_one_reduction_block": 0,
        "distinct_rows": set(),
        "distinct_cols": set(),
        "distinct_truncated": False,
    }

    def _record_batch_geometry(geo: dict) -> None:
        p = int(geo.get("max_block_positions", 0))
        n_blocks = int(geo.get("n_blocks", 0))
        rows_pb = int(geo.get("rows_per_batch", 0))
        cols_pb = int(geo.get("cols_per_batch", 0))
        ihw = geo.get("interior_hw") or [0, 0]
        _batch_agg["reduction_blocks"] += 1
        _batch_agg["micro_blocks"] += n_blocks
        if n_blocks > _batch_agg["max_blocks_in_one_reduction_block"]:
            _batch_agg["max_blocks_in_one_reduction_block"] = n_blocks
        if p > int(_batch_agg["max_block_positions"]):
            _batch_agg["max_block_positions"] = p
            _batch_agg["max_block_interior_hw"] = [int(ihw[0]), int(ihw[1])]
            _batch_agg["rows_per_batch_at_max"] = rows_pb
            _batch_agg["cols_per_batch_at_max"] = cols_pb
        for key, value in (("distinct_rows", rows_pb), ("distinct_cols", cols_pb)):
            bucket = _batch_agg[key]
            if value in bucket:
                continue
            if len(bucket) < 64:
                bucket.add(int(value))
            else:
                _batch_agg["distinct_truncated"] = True

    _backend_counts = {"gpu": 0, "cpu": 0}
    _checkpoint_store = None
    _checkpoint_info: dict = {}
    _checkpoint_tiles: list = []
    _checkpoint_restored_sticky_cpu = False
    _checkpoint_backend_counts = _backend_counts
    gpu_fallback_tiles = []
    _phase_acc = {"write": 0.0, "reduce": 0.0, "finalize": 0.0}
    _phase_started = set()
    # ZM-A1-MEMMAP-PRESSURE: bounded, in-memory aggregates only (never written
    # to durable logs outside DEBUG). The system probe is independent from the
    # injected admission probes and their call sequence is untouched.
    _memmap_recycle_trigger_bytes = int(
        int(MEMMAP_RECYCLE_NEXT_BLOCK_FACTOR)
        * external_batch_bytes(int(n), int(_po_positions))
        + int(MEMMAP_RECYCLE_SAFETY_CUSHION_BYTES)
    )
    _memmap_recycle_stats = {
        "schema": "zemosaic-prepare-once-memmap-recycle-v1",
        "enabled": True,
        "policy": "close_reopen_readonly_extent_memmaps",
        "min_group_blocks": int(MEMMAP_RECYCLE_MIN_GROUP_BLOCKS),
        "min_mapping_bytes": int(MEMMAP_RECYCLE_MIN_MAPPING_BYTES),
        "trigger_bytes": int(_memmap_recycle_trigger_bytes),
        "extents": 0,
        "max_mapping_bytes": 0,
        "probe_reads": 0,
        "probe_unavailable": 0,
        "probe_errors": 0,
        "probe_invalid": 0,
        "pressure_triggers": 0,
        "recycle_events": 0,
        "close_failures": 0,
        "reopen_failures": 0,
        "identity_checks": 0,
        "skip_identity": 0,
        "skip_group": 0,
        "skip_remaining": 0,
        "skip_small_mapping": 0,
        "skip_no_pressure": 0,
        "last_available_bytes": None,
        "max_blocks_since_reopen": 0,
        "recycle_seconds_total": 0.0,
    }

    _read_window = {
        "target_bytes": READ_WINDOW_TARGET_BYTES,
        "row_triggers": 0,
        "max_band_group_bytes": 0,
    }

    def _read_window_snapshot():
        # Keep the legacy memmap_recycle_out schema and probe counters intact.
        return {**_memmap_recycle_stats, **_read_window}

    def _memmap_recycle_publish() -> None:
        if memmap_recycle_out is not None:
            memmap_recycle_out.clear()
            memmap_recycle_out.update(_memmap_recycle_stats)

    _memmap_recycle_publish()
    preparations = 0
    expected_preparations = int(plan["expected_preparations"])
    extent_total = int(plan["extent_count"])
    reduction_blocks_total = int(sum(
        int(e.get("reduction_block_count", 0)) for e in plan["extents"]
    ))
    reduction_block_current = 0
    preparations_by_extent: list[int] = []
    spool_bytes_written = 0
    _pp_mod = None
    _producer_runtime = {
        "schema": "zemosaic-prepare-once-producer-runtime-v1",
        "requested_producers": int(producers),
        "effective_producers": int(_effective_producers),
        "extent_modes": [],
        "two_producer_extents": 0,
        "serial_extents": 0,
        "grant_bytes_by_extent": [],
        "two_producer_grant_bytes": [],
        "prepared": 0,
        "written": 0,
        "dropped": 0,
        "provider_opens": 0,
        "provider_closes": 0,
        "provider_close_failures": 0,
        "drain_incomplete": False,
        "quarantined": False,
        "max_inflight_bytes": 0,
        "ledger_capacity_bytes": 0,
        "ledger_peak_used_bytes": 0,
        "ledger_reservations": 0,
        "ledger_waits": 0,
        "ledger_wait_s": 0.0,
        "fallback_at_extent": None,
        "sticky_fallback_reason": None,
    }

    spec = ExternalSpoolSpec(
        root=spool_root,
        n_frames=n,
        height=h,
        width=w,
        channels=c,
        halo_px=halo,
        tile_size=None,
        cell_id=cell_id,
        attempt_id=attempt_id,
        frame_ids=tuple(provider.frame_ids) if hasattr(provider, "frame_ids") else None,
        owner_token=owner_token,
        owner_record=owner_record,
        owner_liveness=owner_liveness,
        stale_policy=stale_policy,
        retain_on_failure=retain_on_failure,
    )
    spool = ExternalSpool(spec)
    _phase_log_path = Path(spool.attempt_dir) / PHASE_LOG_NAME

    def _phase_line(kind: str, label: str, seconds=None) -> None:
        try:
            # Verify the trusted previous proof BEFORE appending: never follow
            # a link (even a dangling one) or append to (and thereby bless) a
            # replaced/unowned phases.log. Path.exists() is deliberately not
            # used: it follows symlinks and would report a dangling link as
            # absent, then open(..., "a") would create its target. On
            # uncertainty the write is skipped — telemetry is nonfatal and an
            # absent log stays legitimate.
            pl = _path_presence(_phase_log_path)
            if pl != "absent" and (
                pl == "error" or not spool._verify_metadata_proof(_phase_log_path)
            ):
                return
            suffix = "" if seconds is None else f" ({float(seconds):.3f}s)"
            with open(_phase_log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"ZeGrid: cell {spool.cell_id} phase={label} "
                    f"{kind.upper()}{suffix}\n"
                )
                f.flush()
                # Refresh the proof on each legitimate producer append so
                # cleanup accepts real updates while refusing tampering.
                spool._record_metadata_proof(_phase_log_path)
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    def _phase_start(label: str) -> None:
        if label not in _phase_started:
            _phase_started.add(label)
            _phase_line("start", label)

    def _probe(label: str) -> None:
        if memory_probe is None:
            return
        try:
            memory_probe(label)
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    if checkpoint_root is not None:
        _cp_tile_size = int(checkpoint_tile_size)
        _cp_geom, _cp_max_th, _cp_max_tw = _tile_geometry(
            h, w, _cp_tile_size, halo
        )
        _checkpoint_tiles = [
            (int(y0), int(y1), int(x0), int(x1))
            for (y0, y1, x0, x1, _th, _tw) in _cp_geom
        ]
        _cp_max_ih = max(
            int(y1 - y0) for (y0, y1, _x0, _x1) in _checkpoint_tiles
        )
        _cp_max_iw = max(
            int(x1 - x0) for (_y0, _y1, x0, x1) in _checkpoint_tiles
        )
        _cp_cb = int(
            checkpoint_column_batch
            if checkpoint_column_batch is not None
            else column_batch
        )
        _cp_resolved_batch = resolve_column_batch(
            _cp_cb, interior_hw=(_cp_max_ih, _cp_max_iw), channels=c
        )
        _cp_identity = ztcp.build_tile_identity(
            provider=provider, request=request, p1=p1,
            cell_id=str(cell_id), tile_size=_cp_tile_size,
            halo_px=int(halo), tiles=_checkpoint_tiles,
            backend=str(token),
            source_binding_digest=str(checkpoint_source_digest),
            column_batch=_cp_cb,
            resolved_batch=_cp_resolved_batch,
        )
        _checkpoint_store = ztcp.TileCheckpointStore(
            ztcp.cell_directory(checkpoint_root, str(cell_id)),
            identity=_cp_identity,
            run_id=(
                None if checkpoint_run_id is None
                else str(checkpoint_run_id)
            ),
            policy=str(checkpoint_policy),
            session_id=f"{cell_id}:{attempt_id}",
        )
        _checkpoint_store.open(
            restart_empty_unbound=(
                checkpoint_a1_resume is True and token == "gpu"
                and effective_token == "gpu"
            ),
        )
        if _checkpoint_store.restarted_empty_unbound:
            logging.getLogger(__name__).warning(
                "ZeGrid: A1 resume cell %s restarted an empty unbound checkpoint "
                "under run %s; no stored tiles reused", cell_id, checkpoint_run_id,
            )
        _checkpoint_info = {
            "schema": "zemosaic-zegrid-tile-checkpoint-runtime-v1",
            "root": str(_checkpoint_store.root),
            "identity_digest": str(_cp_identity["identity_digest"]),
            "source_binding_digest": str(checkpoint_source_digest),
            "run_id": (
                None if checkpoint_run_id is None
                else str(checkpoint_run_id)
            ),
            "policy": str(checkpoint_policy),
            "column_batch": int(column_batch),
            "checkpoint_column_batch": int(_cp_cb),
            "restarted_empty_unbound": _checkpoint_store.restarted_empty_unbound,
            "tile_total": int(len(_checkpoint_tiles)),
            "requested_backend": str(token),
            "effective_backend": str(effective_token),
            "sticky_cpu": False,
            "restored_sticky_cpu": False,
            "gpu_tiles": 0,
            "cpu_tiles": 0,
            "device_fallback": False,
            "device_fallback_reason": None,
            "reused_tiles": 0,
            "recomputed_tiles": 0,
            "corrupt_recomputed": 0,
            "saved_tiles": 0,
            "write_failures": 0,
            "runtime_complete": False,
            "durable_complete": False,
        }
        if checkpoint_out is not None:
            checkpoint_out.update(_checkpoint_info)

    def _publish_checkpoint_progress() -> None:
        if checkpoint_out is None or _checkpoint_store is None:
            return
        try:
            _checkpoint_info.update({
                "reused_tiles": int(_checkpoint_store.reused_tiles),
                "recomputed_tiles": int(_checkpoint_store.recomputed_tiles),
                "corrupt_recomputed": int(_checkpoint_store.corrupt_recomputed),
                "saved_tiles": int(_checkpoint_store.saved_tiles),
                "write_failures": int(_checkpoint_store.write_failures),
                "checkpointed_tiles": int(
                    _checkpoint_store.reused_tiles
                    + _checkpoint_store.saved_tiles
                ),
                "not_checkpointed_tiles": max(
                    0,
                    int(_checkpoint_info.get("tile_total", 0))
                    - int(
                        _checkpoint_store.reused_tiles
                        + _checkpoint_store.saved_tiles
                    ),
                ),
                "requested_backend": str(token),
                "effective_backend": str(effective_token),
                "sticky_cpu": bool(
                    str(token) == "gpu" and str(effective_token) == "cpu"
                ),
                "restored_sticky_cpu": bool(_checkpoint_restored_sticky_cpu),
                "gpu_tiles": int(_checkpoint_backend_counts.get("gpu", 0)),
                "cpu_tiles": int(_checkpoint_backend_counts.get("cpu", 0)),
                "device_fallback": bool(_device_point["fallback"]),
                "device_fallback_reason": (
                    None if _device_point["fallback"] is None
                    else str(_device_point["fallback"]["reason"])
                ),
            })
            checkpoint_out.update(_checkpoint_info)
        except Exception:  # noqa: BLE001 - telemetry never fails
            pass

    def _current_probe() -> dict:
        if isinstance(gpu_probe, dict):
            return dict(gpu_probe)
        try:
            if callable(gpu_probe):
                value = gpu_probe()
            else:
                value = probe_gpu_backend()
        except Exception as exc:  # noqa: BLE001 - unknown => decline
            return {
                "available": False,
                "reason": f"probe_error:{type(exc).__name__}",
            }
        return value if isinstance(value, dict) else {
            "available": False, "reason": "probe_invalid"
        }

    def _publish_backend_progress() -> None:
        if gpu_fallback_out is None:
            return
        try:
            gpu_fallback_out.update({
                "fallback_count": len(gpu_fallback_tiles),
                "fallback_tiles": list(gpu_fallback_tiles),
                "requested_backend": str(token),
                "effective_backend": str(effective_token),
                "sticky_cpu": bool(
                    str(token) == "gpu" and str(effective_token) == "cpu"
                ),
                "restored_sticky_cpu": False,
                "gpu_tiles": int(_backend_counts.get("gpu", 0)),
                "cpu_tiles": int(_backend_counts.get("cpu", 0)),
                "gpu_reduction_blocks": int(_backend_counts.get("gpu", 0)),
                "cpu_reduction_blocks": int(_backend_counts.get("cpu", 0)),
                "gpu_admission_binding": (
                    None
                    if _gpu_admission_binding is None
                    else dict(_gpu_admission_binding)
                ),
                "point_of_use": (
                    None
                    if _device_point.get("point_of_use") is None
                    else dict(_device_point["point_of_use"])
                ),
                "device_fallback": bool(_device_point["fallback"]),
                "device_fallback_reason": (
                    None if _device_point["fallback"] is None
                    else str(_device_point["fallback"]["reason"])
                ),
                "device_fallback_tile": (
                    None if _device_point["fallback"] is None
                    else int(_device_point["fallback"]["tile"])
                ),
            })
        except Exception:  # noqa: BLE001
            pass

    def _reduce_extra(extent_index: int, block_index: int, block_total: int) -> dict:
        if progress_probe is None:
            return {}

        def _probe_block(done: int, total: int) -> None:
            _live({
                "phase": "reduce",
                "extent_current": int(extent_index),
                "extent_total": int(extent_total),
                "block_current": int(block_index),
                "block_total": int(block_total),
                "micro_block_current": int(done),
                "micro_block_total": int(total),
            })

        return {"block_probe": _probe_block}

    _proof = None
    try:
        _phase_start("write")
        for _extent_index, extent in enumerate(plan["extents"], start=1):
            if tile_observe is not None:
                try:
                    tile_observe(_extent_index - 1, extent_total)
                except Exception:  # noqa: BLE001
                    pass
            if tile_gate is not None:
                tile_gate()
            # Live disk gate BEFORE materializing this extent.
            _live_disk = None
            if callable(disk_free_probe):
                _live_disk = int(disk_free_probe())
            elif free_disk_bytes is None:
                _live_disk = _observe_free_bytes_no_create(spool_root)
            if (
                _live_disk is not None
                and _live_disk < int(plan["disk"]["disk_envelope_bytes"])
            ):
                raise ExternalDiskShortfall(
                    "prepare-once extent refused before materialization: free "
                    f"{_live_disk} B < plan envelope "
                    f"{int(plan['disk']['disk_envelope_bytes'])} B on {spool_root}"
                )
            y0, y1 = int(extent["y0"]), int(extent["y1"])
            x0, x1 = int(extent["x0"]), int(extent["x1"])
            # Live RAM revalidation is an admission fallback at the extent
            # boundary (before any new provider/write), never a midstream error.
            if verify_spool_payload and live_ram_probe is not None:
                _re_live, _re_err = _observe_live_ram()
                if _re_err or _re_live is None or _re_live < _serial_peak:
                    raise ExternalBudgetError(
                        f"A1 proof-inclusive serial peak {_serial_peak} B "
                        f"not covered by live RAM {_re_live!r}"
                    )
            if _effective_producers == 2 and live_ram_probe is not None:
                if not verify_spool_payload:
                    _re_live, _re_err = _observe_live_ram()
                _re_reason = None
                _re_detail = None
                if _re_err is not None:
                    _re_reason = _re_err
                    _re_detail = "live available-RAM probe failed at extent boundary"
                elif _re_live is None:
                    _re_reason = "live_ram_unknown"
                    _re_detail = "live available RAM was not observed at extent boundary"
                elif int(_re_live) < _two_peak:
                    _re_reason = "live_ram_below_two_producer_bound"
                    _re_detail = (
                        f"live available {int(_re_live)} B < two-producer "
                        f"bound {_two_peak} B"
                    )
                if _re_reason is not None:
                    _effective_producers = 1
                    if int(_producer_runtime["two_producer_extents"]) == 0:
                        _producer_admission["effective_host_peak_bytes"] = int(
                            _producer_admission["serial_host_peak_bytes"]
                        )
                    _producer_admission.update({
                        "effective_producers": 1,
                        "mode": "serial",
                        "fallback": True,
                        "fallback_stage": f"extent_{int(_extent_index)}",
                        "fallback_at_extent": int(_extent_index),
                        "sticky_fallback_reason": str(_re_reason),
                        "reason": str(_re_reason),
                        "detail": str(_re_detail),
                    })
                    _producer_runtime["effective_producers"] = 1
                    _producer_runtime["fallback_at_extent"] = int(_extent_index)
                    _producer_runtime["sticky_fallback_reason"] = str(_re_reason)
            _live({
                "phase": "write",
                "extent_current": int(_extent_index),
                "extent_total": int(extent_total),
                "force": True,
            })
            _probe("write")
            _tw = time.perf_counter()
            if verify_spool_payload:
                _proof = _ExtentProof(spool, _proof_geometry(extent, n, c), _proof_stats)
            if _effective_producers == 2:
                from . import prepare_pipeline as _pp_mod
                try:
                    handle, _pstat = _pp_mod.write_tile_two_producers(
                        spool, producer_factory, p1,
                        y0, y1, x0, x1,
                        grant_bytes=int(
                            extent["preparation_grant_peak_bytes"]
                        ),
                        producers=2,
                        taper_kind=taper_kind,
                        taper_px=taper_px,
                        taper_floor=taper_floor,
                        write_window_bytes=write_window_bytes,
                        **({"proof": _proof} if _proof is not None else {}),
                        halo_px=halo,
                        drain_timeout_s=float(producer_drain_timeout_s),
                        progress_callback=(
                            (lambda fields, _ei=_extent_index: _live({
                                **fields,
                                "extent_current": _ei,
                                "extent_total": extent_total,
                            }))
                            if progress_probe is not None else None
                        ),
                    )
                except _pp_mod.PreparationQuarantineError:
                    _producer_runtime["quarantined"] = True
                    _producer_runtime["drain_incomplete"] = True
                    raise
                _extent_preps = int(_pstat.get("prepared", 0))
                if (
                    _extent_preps != n
                    or int(_pstat.get("written", 0)) != n
                    or int(_pstat.get("dropped", 0)) != 0
                ):
                    raise ExternalSpoolError(
                        "prepare-once two-producer extent incomplete: "
                        f"prepared={_extent_preps}/{n} "
                        f"written={_pstat.get('written')}/{n} "
                        f"dropped={_pstat.get('dropped')}"
                    )
                _grant = int(extent["preparation_grant_peak_bytes"])
                _producer_runtime["two_producer_extents"] += 1
                _producer_runtime["extent_modes"].append("two_producer")
                _producer_runtime["grant_bytes_by_extent"].append(_grant)
                _producer_runtime["two_producer_grant_bytes"].append(_grant)
                _producer_runtime["prepared"] += int(_pstat.get("prepared", 0))
                _producer_runtime["written"] += int(_pstat.get("written", 0))
                _producer_runtime["dropped"] += int(_pstat.get("dropped", 0))
                for _k in (
                    "provider_opens", "provider_closes",
                    "provider_close_failures",
                ):
                    _producer_runtime[_k] += int(_pstat.get(_k, 0) or 0)
                _producer_runtime["drain_incomplete"] = bool(
                    _producer_runtime["drain_incomplete"]
                    or _pstat.get("drain_incomplete", False)
                )
                _producer_runtime["quarantined"] = bool(
                    _producer_runtime["quarantined"]
                    or _pstat.get("quarantined", False)
                )
                _ledger = _pstat.get("ledger") or {}
                _producer_runtime["max_inflight_bytes"] = max(
                    int(_producer_runtime["max_inflight_bytes"]),
                    int(_pstat.get("max_inflight", 0) or 0),
                    int(_ledger.get("peak_used_bytes", 0) or 0),
                )
                _producer_runtime["ledger_capacity_bytes"] = max(
                    int(_producer_runtime["ledger_capacity_bytes"]),
                    int(_ledger.get("capacity_bytes", 0) or 0),
                )
                _producer_runtime["ledger_peak_used_bytes"] = max(
                    int(_producer_runtime["ledger_peak_used_bytes"]),
                    int(_ledger.get("peak_used_bytes", 0) or 0),
                )
                _producer_runtime["ledger_reservations"] += int(
                    _ledger.get("reservations", 0) or 0
                )
                _producer_runtime["ledger_waits"] += int(
                    _ledger.get("waits", 0) or 0
                )
                _producer_runtime["ledger_wait_s"] += float(
                    _ledger.get("wait_s", 0.0) or 0.0
                )
            else:
                _producer_runtime["serial_extents"] += 1
                _producer_runtime["extent_modes"].append("serial")
                _producer_runtime["grant_bytes_by_extent"].append(
                    int(extent.get("preparation_grant_peak_bytes", 0))
                )
                handle = spool.write_tile(
                    provider, p1, y0, y1, x0, x1,
                    taper_kind=taper_kind,
                    taper_px=taper_px,
                    taper_floor=taper_floor,
                    write_window_bytes=write_window_bytes,
                    **({"proof": _proof} if _proof is not None else {}),
                    halo_px=halo,
                    progress_callback=(
                        (lambda fields, _ei=_extent_index: _live({
                            **fields,
                            "extent_current": _ei,
                            "extent_total": extent_total,
                        }))
                        if progress_probe is not None else None
                    ),
                )
                _extent_preps = n
                _producer_runtime["prepared"] += n
                _producer_runtime["written"] += n
            _phase_acc["write"] += time.perf_counter() - _tw
            # Fail closed on any canonical geometry divergence from the plan.
            if (
                int(handle.y0) != y0 or int(handle.y1) != y1
                or int(handle.x0) != x0 or int(handle.x1) != x1
                or int(handle.ey0) != int(extent["ey0"])
                or int(handle.ey1) != int(extent["ey1"])
                or int(handle.ex0) != int(extent["ex0"])
                or int(handle.ex1) != int(extent["ex1"])
                or int(handle.th) != int(extent["extended_hw"][0])
                or int(handle.tw) != int(extent["extended_hw"][1])
            ):
                raise ExternalSpoolError(
                    "prepare-once extent geometry mismatch between plan and "
                    f"written spool: planned {extent!r} got "
                    f"(y[{handle.y0},{handle.y1}) x[{handle.x0},{handle.x1}) "
                    f"e(y[{handle.ey0},{handle.ey1}) x[{handle.ex0},{handle.ex1}) "
                    f"hw={handle.th}x{handle.tw})"
                )
            if int(_extent_preps) != n:
                raise ExternalSpoolError(
                    f"prepare-once extent prepared {_extent_preps} frames, "
                    f"expected exactly N={n}"
                )
            preparations += int(_extent_preps)
            preparations_by_extent.append(int(_extent_preps))
            spool_bytes_written += int(handle.images_bytes) + int(handle.weights_bytes)
            images = weights = None
            try:
                if _proof is not None:
                    _proof.check(handle)
                validate_tile(handle)
                images, weights, _map_identities = _open_extent_memmap_pair(
                    handle, None
                )
                if _proof is not None:
                    _proof.check(handle)
                    if None in _map_identities:
                        raise ExternalPayloadIntegrityError("unverifiable initial A1 mapping")
                _map_shapes = (
                    tuple(images.shape),
                    tuple(weights.shape),
                )
                _map_dtypes = (
                    np.dtype(images.dtype),
                    np.dtype(weights.dtype),
                )
                _map_payload_bytes = int(images.nbytes) + int(weights.nbytes)
                _memmap_recycle_stats["extents"] += 1
                if _map_payload_bytes > int(
                    _memmap_recycle_stats["max_mapping_bytes"]
                ):
                    _memmap_recycle_stats["max_mapping_bytes"] = int(
                        _map_payload_bytes
                    )
                _map_recycle_trigger_bytes = max(
                    int(_memmap_recycle_trigger_bytes),
                    int(_map_payload_bytes) // int(
                        MEMMAP_RECYCLE_MAPPING_FRACTION
                    ),
                )
                _memmap_recycle_stats["trigger_bytes"] = int(
                    _map_recycle_trigger_bytes
                )
                _recycle_blocks_since_open = 0
                _band_group_bytes = 0
                _last_band_start = None
                _memmap_recycle_publish()
                _extent_h = int(y1 - y0)
                _extent_w = int(x1 - x0)
                _eff_bh = min(int(_rb_h), _extent_h)
                _eff_bw = min(int(_rb_w), _extent_w)
                _block_total = int(extent["reduction_block_count"])
                _expected_blocks = (
                    ((_extent_h + _eff_bh - 1) // _eff_bh)
                    * ((_extent_w + _eff_bw - 1) // _eff_bw)
                )
                if _block_total != _expected_blocks:
                    raise ExternalSpoolError(
                        "prepare-once reduction block count mismatch: planned "
                        f"{extent['reduction_block_count']} got {_expected_blocks}"
                    )
                _local_block = 0
                for _local_block, (by0, by1, bx0, bx1) in enumerate(
                    (
                        (
                            y0 + int(ry0), y0 + int(ry1),
                            x0 + int(rx0), x0 + int(rx1),
                        )
                        for (ry0, ry1, rx0, rx1) in _iter_tiles(
                            _extent_h, _extent_w, (_rb_h, _rb_w)
                        )
                    ),
                    start=1,
                ):
                    by0, by1, bx0, bx1 = int(by0), int(by1), int(bx0), int(bx1)
                    reduction_block_current += 1
                    _live({
                        "phase": "reduce",
                        "extent_current": int(_extent_index),
                        "extent_total": int(extent_total),
                        "block_current": int(reduction_block_current),
                        "block_total": int(reduction_blocks_total),
                    })
                    _probe("reduce")
                    _phase_start("reduce")
                    if _checkpoint_store is not None:
                        _cp_idx = int(_local_block)
                        _cp_bounds = (by0, by1, bx0, bx1)
                        if (
                            _cp_idx < 1
                            or _cp_idx > len(_checkpoint_tiles)
                            or tuple(_checkpoint_tiles[_cp_idx - 1]) != _cp_bounds
                        ):
                            raise ExternalSpoolError(
                                "A1 checkpoint tile index/bounds diverge from "
                                "the legacy canonical tile grid: index "
                                f"{_cp_idx}, bounds {_cp_bounds}, expected "
                                f"{_checkpoint_tiles[_cp_idx - 1] if 1 <= _cp_idx <= len(_checkpoint_tiles) else None}"
                            )
                        try:
                            _cp_tile = _checkpoint_store.load_tile(
                                _cp_idx, _cp_bounds
                            )
                        except ztcp.TileCheckpointCorrupt as _cp_exc:
                            if str(checkpoint_policy) == "refuse_corrupt":
                                raise
                            logging.getLogger(__name__).warning(
                                "ZeGrid: corrupt tile checkpoint for cell %s "
                                "tile %s (%s); recomputing ONLY this tile",
                                cell_id, _cp_idx, _cp_exc,
                            )
                            _checkpoint_store.corrupt_recomputed += 1
                            _checkpoint_info["corrupt_recomputed"] = int(
                                _checkpoint_info.get("corrupt_recomputed", 0)
                            ) + 1
                            _cp_tile = None
                        if _cp_tile is not None:
                            _stored_eff, _discard_cp_for_gpu = (
                                _validate_restored_tile_backend(
                                    _cp_tile,
                                    token=str(token),
                                    durable_gpu_required=_durable_gpu_required,
                                    checkpoint_policy=str(checkpoint_policy),
                                    cell_id=str(cell_id),
                                    tile_index=int(_cp_idx),
                                )
                            )
                            if _discard_cp_for_gpu:
                                _checkpoint_store.corrupt_recomputed += 1
                                _checkpoint_info["corrupt_recomputed"] = int(
                                    _checkpoint_info.get(
                                        "corrupt_recomputed", 0
                                    )
                                ) + 1
                                _cp_tile = None
                            elif isinstance(_cp_tile.get("backend"), dict):
                                if _stored_eff == "cpu" and gpu_active:
                                    gpu_active = False
                                    effective_token = "cpu"
                                    _checkpoint_restored_sticky_cpu = True
                                    _publish_backend_progress()
                                _checkpoint_backend_counts[_stored_eff] = (
                                    _checkpoint_backend_counts.get(
                                        _stored_eff, 0
                                    ) + 1
                                )
                            else:
                                _checkpoint_backend_counts["cpu"] += 1
                        if _cp_tile is not None:
                            _cp_arrays = _cp_tile["arrays"]
                            science_c[by0:by1, bx0:bx1] = _cp_arrays["science"]
                            weight_sum_c[by0:by1, bx0:bx1] = _cp_arrays["weight_sum"]
                            valid_mask_c[by0:by1, bx0:bx1] = _cp_arrays["valid_mask"]
                            surviving_c[by0:by1, bx0:bx1] = _cp_arrays["surviving"]
                            support_w1[by0:by1, bx0:bx1] = _cp_arrays["support_w1"]
                            support_w2[by0:by1, bx0:bx1] = _cp_arrays["support_w2"]
                            _cp_ctr = _cp_tile["counters"]
                            iterations_used = max(
                                iterations_used, int(_cp_ctr["tile_iters"])
                            )
                            initial_count += int(_cp_ctr["initial_count"])
                            rejected_count += int(_cp_ctr["rejected_count"])
                            low_n_count += int(_cp_ctr["low_n_count"])
                            degenerate_count += int(_cp_ctr["degenerate_count"])
                            _record_batch_geometry(
                                dict(_cp_tile["batch_geometry"])
                            )
                            if rejection_sink is not None:
                                ztcp.apply_sink_delta(
                                    rejection_sink,
                                    _cp_tile.get("sink_delta"),
                                )
                                rejection_sink.flush_batch()
                            _checkpoint_store.reused_tiles += 1
                            _checkpoint_info["reused_tiles"] = int(
                                _checkpoint_info.get("reused_tiles", 0)
                            ) + 1
                            _publish_checkpoint_progress()
                            _live({
                                "phase": "reduce",
                                "extent_current": int(_extent_index),
                                "extent_total": int(extent_total),
                                "block_current": int(reduction_block_current),
                                "block_total": int(reduction_blocks_total),
                            })
                            del _cp_tile
                            continue
                    # ZM-A1-MEMMAP-PRESSURE: between completed reducible
                    # blocks, unmap and lazily reopen BOTH read-only extent
                    # memmaps under real host pressure. Restored checkpoint
                    # blocks `continue`d above, so they neither trigger nor
                    # count toward the amortization group. Safety: all
                    # consumers of the previous block have returned and its
                    # result planes are frozen; no mapping view is retained.
                    _remaining_including_current = int(
                        _block_total - _local_block + 1
                    )
                    # Contiguous row-major files: adjacent x tiles can touch
                    # the same pages in every frame. Charge their whole band
                    # once, only for actual reductions (not restored tiles).
                    # Pressure may independently force a mid-band rotation.
                    _band_bytes = (
                        int(n) * (by1 - by0) * int(images.shape[2])
                        * (int(c) + 1) * 4
                    )
                    _rotate_band = (
                        _proof is not None
                        and _last_band_start is not None
                        and by0 != _last_band_start
                        and _band_group_bytes + _band_bytes > READ_WINDOW_TARGET_BYTES
                    )
                    _avail = None
                    _recycle_now = _rotate_band
                    if _rotate_band:
                        _read_window["row_triggers"] += 1
                    elif _recycle_blocks_since_open < int(
                        MEMMAP_RECYCLE_MIN_GROUP_BLOCKS
                    ):
                        _memmap_recycle_stats["skip_group"] += 1
                    elif _remaining_including_current < int(
                        MEMMAP_RECYCLE_MIN_GROUP_BLOCKS
                    ):
                        _memmap_recycle_stats["skip_remaining"] += 1
                    elif _map_payload_bytes < int(
                        MEMMAP_RECYCLE_MIN_MAPPING_BYTES
                    ):
                        _memmap_recycle_stats["skip_small_mapping"] += 1
                    else:
                        _avail, _avail_status = _observe_memmap_capacity(
                            memmap_pressure_probe
                        )
                        _memmap_recycle_stats["probe_reads"] += 1
                        if _avail is None:
                            if _avail_status == "probe_unavailable":
                                _memmap_recycle_stats["probe_unavailable"] += 1
                            elif _avail_status == "probe_invalid":
                                _memmap_recycle_stats["probe_invalid"] += 1
                            else:
                                _memmap_recycle_stats["probe_errors"] += 1
                            _memmap_recycle_publish()
                        else:
                            _memmap_recycle_stats["last_available_bytes"] = int(
                                _avail
                            )
                            _memmap_recycle_publish()
                            if (
                                int(_avail) < int(_map_payload_bytes)
                                and int(_avail) < int(
                                    _map_recycle_trigger_bytes
                                )
                            ):
                                _recycle_now = True
                            else:
                                _memmap_recycle_stats[
                                    "skip_no_pressure"
                                ] += 1
                                _memmap_recycle_publish()
                    if _recycle_now:
                        if not _rotate_band:
                            _memmap_recycle_stats["pressure_triggers"] += 1
                        _memmap_recycle_stats["identity_checks"] += 1
                        _preclose_identities = _extent_memmap_identities(
                            handle
                        )
                        if not _memmap_identities_match(
                            _map_identities, _preclose_identities
                        ):
                            if _proof is not None:
                                raise ExternalPayloadIntegrityError("A1 identity changed before recycle")
                            # Identity cannot be proven for BOTH files before
                            # unmapping: do not recycle, keep the current
                            # already-open (and internally consistent) maps.
                            _memmap_recycle_stats["skip_identity"] += 1
                            _memmap_recycle_publish()
                            _recycle_now = False
                    if _recycle_now:
                        if _proof is not None:
                            _proof.check(handle)
                        _recycle_t0 = time.perf_counter()
                        # Drop our references before unmapping; no ndarray
                        # view or in-flight consumer exists at this boundary.
                        _old_images, _old_weights = images, weights
                        images = weights = None
                        _close_failures = _close_readonly_memmaps(
                            _old_images, _old_weights
                        )
                        _old_images = _old_weights = None
                        if _close_failures:
                            _memmap_recycle_stats["close_failures"] += int(
                                _close_failures
                            )
                            if _proof is not None:
                                _memmap_recycle_publish()
                                raise ExternalSpoolError(
                                    "cannot close verified A1 read window"
                                )
                        _new_images = _new_weights = None
                        try:
                            _new_images, _new_weights, _ = (
                                _open_extent_memmap_pair(
                                    handle,
                                    {
                                        "shapes": _map_shapes,
                                        "dtypes": _map_dtypes,
                                        "identities": _map_identities,
                                    },
                                )
                            )
                        except Exception:
                            # _open_extent_memmap_pair already released any
                            # partly-open new mapping; old mapping was closed.
                            _new_images = _new_weights = None
                            _memmap_recycle_stats["reopen_failures"] += 1
                            _memmap_recycle_publish()
                            raise
                        images, weights = _new_images, _new_weights
                        _new_images = _new_weights = None
                        if _proof is not None:
                            _proof.check(handle)
                        _memmap_recycle_stats["recycle_events"] += 1
                        _memmap_recycle_stats["recycle_seconds_total"] += float(
                            time.perf_counter() - _recycle_t0
                        )
                        _recycle_blocks_since_open = 0
                        _band_group_bytes = 0
                        _last_band_start = None
                        _memmap_recycle_publish()
                        _recycle_logger = logging.getLogger(__name__)
                        if _recycle_logger.isEnabledFor(logging.DEBUG):
                            _recycle_logger.debug(
                                "ZeGrid: A1 memmap recycle cell %s extent %s "
                                "block %s available=%s payload=%s trigger=%s",
                                cell_id, int(_extent_index),
                                int(_local_block), _avail,
                                int(_map_payload_bytes),
                                READ_WINDOW_TARGET_BYTES if _rotate_band
                                else int(_map_recycle_trigger_bytes),
                            )
                    if _proof is not None and _last_band_start != by0:
                        _last_band_start = by0
                        _band_group_bytes += _band_bytes
                        _read_window["max_band_group_bytes"] = max(
                            _read_window["max_band_group_bytes"], _band_group_bytes
                        )
                    sink_cp = (
                        rejection_sink.checkpoint()
                        if rejection_sink is not None else None
                    )
                    _tr = time.perf_counter()
                    try:
                        _refresh = (
                            _gpu02 is not None and not _gpu02["oom_locked"]
                            and by0 != _gpu02_band
                        )
                        if gpu_active and (not _device_point["done"] or _refresh):
                            _device_point["done"] = True
                            _prior_batch = _gpu_exec_column_batch
                            _orig_cap = (
                                None
                                if _gpu_admission_binding is None
                                else int(
                                    _gpu_admission_binding[
                                        "original_device_budget_bytes"
                                    ]
                                )
                            )
                            _pre_purge = _purge_external_gpu_pool(
                                "external_pre_point_of_use"
                            )
                            if _refresh:
                                _gpu02["rechecks"] += 1
                                _gpu02_band = by0
                            elif _pre_purge is not None:
                                _device_point["pre_point_of_use_cleanup"] = (
                                    dict(_pre_purge)
                                )
                            _fresh_probe = _current_probe()
                            _po_record = zgx.validate_external_gpu_point_of_use(
                                probe=_fresh_probe,
                                n_frames=int(n),
                                positions=int(_po_positions),
                                interior_hw=(int(_max_block_h), int(_max_block_w)),
                                channels=int(c),
                            )
                            if _refresh:
                                # A different or missing device must never authorize
                                # growth. Keep the first point-of-use record intact.
                                _now = _gpu02_device_key(_fresh_probe)
                                if (_now is not None and _gpu02_device is not None
                                        and _now != _gpu02_device):
                                    raise ExternalGpuDurableContractError(
                                        "GPU device changed during A1 batch recheck",
                                        cell_id=str(cell_id), reason="device_changed",
                                    )
                                if (not _pre_purge or not _pre_purge.get("sync_ok")
                                        or not _pre_purge.get("purge_ok")
                                        or _pre_purge.get("cleanup_failures")):
                                    _gpu02["cleanup_misses"] += 1
                                elif _now is not None and _gpu02_device is not None:
                                    # Reconsider only the already priced geometry.
                                    # The same point-of-use clamp/refusal below
                                    # still applies before any kernel is launched.
                                    _gpu_exec_column_batch = min(
                                        int(column_batch), int(_po_positions)
                                    )
                            if bool(_po_record.get("ok")) and _gpu_admission_binding is not None:
                                _point_budget = int(
                                    _po_record.get("budget_bytes") or 0
                                )
                                _effective_cap = min(_orig_cap, _point_budget)
                                _req_with_res = int(
                                    _gpu_admission_binding[
                                        "required_block_with_residual_bytes"
                                    ]
                                )
                                _po_record["original_admitted_cap_bytes"] = int(
                                    _orig_cap
                                )
                                _po_record["effective_cap_bytes"] = int(
                                    _effective_cap
                                )
                                _po_record["cap_not_enlarged"] = True
                                if _effective_cap < _req_with_res:
                                    _po_record["ok"] = False
                                    _po_record["reason"] = (
                                        "point_of_use_cap_not_admitted"
                                    )
                                    _po_record["detail"] = (
                                        f"effective cap {_effective_cap} B < "
                                        f"frozen block+residual {_req_with_res} B"
                                    )
                            if not _refresh:
                                _device_point["point_of_use"] = dict(_po_record)
                            if not bool(_po_record.get("ok")):
                                if _durable_gpu_required:
                                    _gpu_exec_column_batch = (
                                        _resolve_durable_gpu_point_of_use(
                                            _po_record,
                                            cell_id=str(cell_id),
                                            n_frames=int(n),
                                            interior_hw=(
                                                int(_max_block_h),
                                                int(_max_block_w),
                                            ),
                                            channels=int(c),
                                            cur_column_batch=int(
                                                _gpu_exec_column_batch
                                            ),
                                            po_positions=int(_po_positions),
                                            orig_cap=_orig_cap,
                                        )
                                    )
                                    if not _refresh:
                                        _device_point["point_of_use"] = dict(_po_record)
                                        if (_proof is not None and checkpoint_root is not None
                                                and (callable(gpu_probe) or gpu_probe is None)
                                                and _gpu_exec_column_batch < _po_positions):
                                            _gpu02_band = by0
                                            _gpu02_device = _gpu02_device_key(_fresh_probe)
                                            _gpu02 = {
                                                "ceiling": int(_po_positions),
                                                "initial": int(_gpu_exec_column_batch),
                                                "rechecks": 0, "increases": 0,
                                                "decreases": 0, "cleanup_misses": 0,
                                                "oom_locked": False,
                                            }
                                    _publish_backend_progress()
                                else:
                                    gpu_active = False
                                    effective_token = "cpu"
                                    _device_point["fallback"] = {
                                        "tile": int(reduction_block_current),
                                        "reason": str(_po_record.get("reason")),
                                        "detail": str(_po_record.get("detail")),
                                        "record": dict(_po_record),
                                    }
                                    _publish_backend_progress()
                            if _refresh:
                                _gpu02["increases"] += int(_gpu_exec_column_batch > _prior_batch)
                                _gpu02["decreases"] += int(_gpu_exec_column_batch < _prior_batch)
                                _gpu02["last_budget_bytes"] = int(_po_record["budget_bytes"])
                        _extra = _reduce_extra(
                            _extent_index, reduction_block_current,
                            reduction_blocks_total,
                        )
                        if _proof is not None:
                            _extra["proof"] = _proof
                        if gpu_active:
                            try:
                                tile = reduce_spooled_extent_block(
                                    handle, p1, request,
                                    y0=by0, y1=by1, x0=bx0, x1=bx1,
                                    column_batch=int(_gpu_exec_column_batch),
                                    rejection_sink=rejection_sink,
                                    rejection_mask=rejection_mask,
                                    backend="gpu",
                                    images=images, weights=weights,
                                    **_extra,
                                )
                            except Exception as exc:
                                if not is_gpu_runtime_error(exc):
                                    raise
                                if _durable_gpu_required:
                                    if _gpu02 is not None:
                                        _gpu02["oom_locked"] = True
                                    tile, _gpu_exec_column_batch = (
                                        _retry_durable_gpu_oom(
                                            exc,
                                            reduce_with_batch=lambda _cb: (
                                                reduce_spooled_extent_block(
                                                    handle, p1, request,
                                                    y0=by0, y1=by1,
                                                    x0=bx0, x1=bx1,
                                                    column_batch=int(_cb),
                                                    rejection_sink=rejection_sink,
                                                    rejection_mask=rejection_mask,
                                                    backend="gpu",
                                                    images=images,
                                                    weights=weights,
                                                    **_extra,
                                                )
                                            ),
                                            cur_column_batch=int(
                                                _gpu_exec_column_batch
                                            ),
                                            channels=int(c),
                                            rejection_sink=rejection_sink,
                                            sink_cp=sink_cp,
                                            cell_id=str(cell_id),
                                            # rework-c-1 point 8: without a
                                            # store the native mode names itself
                                            # in the OOM error.
                                            native_mode=bool(
                                                _native_gpu_required
                                                and checkpoint_run_id is None
                                            ),
                                        )
                                    )
                                else:
                                    _purge_external_gpu_pool(
                                        "external_gpu_error"
                                    )
                                    if rejection_sink is not None:
                                        rejection_sink.rollback(sink_cp)
                                    gpu_active = False
                                    effective_token = "cpu"
                                    tile = reduce_spooled_extent_block(
                                        handle, p1, request,
                                        y0=by0, y1=by1, x0=bx0, x1=bx1,
                                        column_batch=int(column_batch),
                                        rejection_sink=rejection_sink,
                                        rejection_mask=rejection_mask,
                                        backend="cpu",
                                        images=images, weights=weights,
                                        **_extra,
                                    )
                                    gpu_fallback_tiles.append(
                                        (int(by0), int(bx0))
                                    )
                                    _publish_backend_progress()
                        else:
                            tile = reduce_spooled_extent_block(
                                handle, p1, request,
                                y0=by0, y1=by1, x0=bx0, x1=bx1,
                                column_batch=int(column_batch),
                                rejection_sink=rejection_sink,
                                rejection_mask=rejection_mask,
                                backend="cpu",
                                images=images, weights=weights,
                                **_extra,
                            )
                        _block_backend = "gpu" if gpu_active else "cpu"
                        _backend_counts[_block_backend] = (
                            _backend_counts.get(_block_backend, 0) + 1
                        )
                        _publish_backend_progress()
                        bh, bw = int(by1 - by0), int(bx1 - bx0)
                        if (
                            tuple(tile["science"].shape) != (bh, bw, c)
                            or tuple(tile["support_w1"].shape) != (bh, bw)
                        ):
                            raise ExternalSpoolError(
                                "prepare-once block reducer returned a geometry "
                                "different from its requested spatial block"
                            )
                        science_c[by0:by1, bx0:bx1] = tile["science"]
                        weight_sum_c[by0:by1, bx0:bx1] = tile["weight_sum"]
                        valid_mask_c[by0:by1, bx0:bx1] = tile["valid_mask"]
                        surviving_c[by0:by1, bx0:bx1] = tile["surviving"]
                        support_w1[by0:by1, bx0:bx1] = tile["support_w1"]
                        support_w2[by0:by1, bx0:bx1] = tile["support_w2"]
                        iterations_used = max(
                            iterations_used, int(tile["tile_iters"])
                        )
                        initial_count += int(tile["initial_count"])
                        rejected_count += int(tile["rejected_count"])
                        low_n_count += int(tile["low_n_count"])
                        degenerate_count += int(tile["degenerate_count"])
                        if _native_run_active and "native_reductions" in tile:
                            _blk_nat = tile["native_reductions"]
                            for _nk in _native_run_agg:
                                _native_run_agg[_nk] += int(_blk_nat[_nk])
                            _native_run_blocks += 1
                        if "batch_geometry" in tile:
                            _record_batch_geometry(dict(tile["batch_geometry"]))
                        if _checkpoint_store is not None:
                            _checkpoint_store.recomputed_tiles += 1
                            _checkpoint_info["recomputed_tiles"] = int(
                                _checkpoint_info.get("recomputed_tiles", 0)
                            ) + 1
                            try:
                                _cp_delta = ztcp.sink_delta_between(
                                    sink_cp,
                                    (
                                        rejection_sink.checkpoint()
                                        if rejection_sink is not None else None
                                    ),
                                )
                                _checkpoint_store.save_tile(
                                    _cp_idx, _cp_bounds,
                                    arrays=ztcp.interior_arrays(
                                        tile, iy0=0, ix0=0,
                                        h_int=bh, w_int=bw,
                                    ),
                                    interior_origin=(0, 0),
                                    interior_shape=(bh, bw, c),
                                    extended_bounds=(
                                        max(0, by0 - int(halo)),
                                        min(h, by1 + int(halo)),
                                        max(0, bx0 - int(halo)),
                                        min(w, bx1 + int(halo)),
                                    ),
                                    counters={
                                        "tile_iters": int(tile["tile_iters"]),
                                        "initial_count": int(tile["initial_count"]),
                                        "rejected_count": int(tile["rejected_count"]),
                                        "low_n_count": int(tile["low_n_count"]),
                                        "degenerate_count": int(
                                            tile["degenerate_count"]
                                        ),
                                    },
                                    batch_geometry=dict(
                                        tile.get("batch_geometry") or {}
                                    ),
                                    sink_delta=_cp_delta,
                                    backend=(
                                        None
                                        if str(token) == "cpu"
                                        else {
                                            "requested": str(token),
                                            "effective": _block_backend,
                                        }
                                    ),
                                )
                            except Exception as _cp_write_exc:  # noqa: BLE001
                                _checkpoint_store.write_failures += 1
                                _checkpoint_info["write_failures"] = int(
                                    _checkpoint_info.get("write_failures", 0)
                                ) + 1
                                logging.getLogger(__name__).warning(
                                    "ZeGrid: could not checkpoint cell %s "
                                    "tile %s (%s: %s); keeping reduced "
                                    "science, tile recomputed on future "
                                    "attempt",
                                    cell_id, _cp_idx,
                                    type(_cp_write_exc).__name__,
                                    _cp_write_exc,
                                )
                            _publish_checkpoint_progress()
                        del tile
                    finally:
                        _phase_acc["reduce"] += time.perf_counter() - _tr
                    if rejection_sink is not None:
                        rejection_sink.flush_batch()
                    _recycle_blocks_since_open += 1
                    if _recycle_blocks_since_open > int(
                        _memmap_recycle_stats["max_blocks_since_reopen"]
                    ):
                        _memmap_recycle_stats["max_blocks_since_reopen"] = int(
                            _recycle_blocks_since_open
                        )
                    _memmap_recycle_publish()
                if int(_local_block) != int(_block_total):
                    raise ExternalSpoolError(
                        "prepare-once lazy traversal yielded "
                        f"{_local_block} reduction blocks, planned {_block_total}"
                    )
            finally:
                _release_memmap_pair(images, weights)
                images = weights = None
                del images, weights
            if _proof is not None:
                _proof.table.close()
                _proof = None
            spool.discard_tile(handle)

        if _checkpoint_store is not None:
            _checkpoint_store.mark_cell_complete()
            _checkpoint_info.update({
                "runtime_complete": True,
                "durable_complete": False,
                "requested_backend": str(token),
                "effective_backend": str(effective_token),
                "sticky_cpu": bool(
                    str(token) == "gpu" and str(effective_token) == "cpu"
                ),
                "restored_sticky_cpu": bool(
                    _checkpoint_restored_sticky_cpu
                ),
                "gpu_tiles": int(_checkpoint_backend_counts.get("gpu", 0)),
                "cpu_tiles": int(_checkpoint_backend_counts.get("cpu", 0)),
                "device_fallback": bool(_device_point["fallback"]),
                "device_fallback_reason": (
                    None if _device_point["fallback"] is None
                    else str(_device_point["fallback"]["reason"])
                ),
                "reused_tiles": int(_checkpoint_store.reused_tiles),
                "recomputed_tiles": int(_checkpoint_store.recomputed_tiles),
                "corrupt_recomputed": int(
                    _checkpoint_store.corrupt_recomputed
                ),
                "saved_tiles": int(_checkpoint_store.saved_tiles),
                "write_failures": int(_checkpoint_store.write_failures),
                "checkpointed_tiles": int(
                    _checkpoint_store.reused_tiles
                    + _checkpoint_store.saved_tiles
                ),
                "not_checkpointed_tiles": max(
                    0,
                    int(_checkpoint_info.get("tile_total", 0))
                    - int(
                        _checkpoint_store.reused_tiles
                        + _checkpoint_store.saved_tiles
                    ),
                ),
            })
            if checkpoint_out is not None:
                checkpoint_out.update(_checkpoint_info)
            _checkpoint_store.close()

        spool.finalize_manifest(
            taper_kind=taper_kind, taper_px=taper_px, taper_floor=taper_floor
        )
        if gpu_fallback_out is not None:
            _publish_backend_progress()
        spool.mark_ready()

        _executed_batch_summary = {
            "schema": "zemosaic-prepare-once-executed-batch-v1",
            "requested_column_batch": int(column_batch),
            "plan_worst_batch_positions": int(_po_resolved["batch_positions"]),
            "plan_worst_rows_per_batch": int(_po_resolved["rows_per_batch"]),
            "plan_worst_cols_per_batch": int(_po_resolved["cols_per_batch"]),
            "plan_worst_column_batch_clamped": bool(
                _po_resolved["column_batch_clamped"]
            ),
            "extent_count": int(plan["extent_count"]),
            "reduction_block_count": int(_batch_agg["reduction_blocks"]),
            "micro_block_count": int(_batch_agg["micro_blocks"]),
            "max_block_positions": int(_batch_agg["max_block_positions"]),
            "max_block_interior_hw": (
                None
                if _batch_agg["max_block_interior_hw"] is None
                else list(_batch_agg["max_block_interior_hw"])
            ),
            "rows_per_batch_at_max": _batch_agg["rows_per_batch_at_max"],
            "cols_per_batch_at_max": _batch_agg["cols_per_batch_at_max"],
            "max_blocks_in_one_reduction_block": int(
                _batch_agg["max_blocks_in_one_reduction_block"]
            ),
            "distinct_rows_per_batch": sorted(_batch_agg["distinct_rows"]),
            "distinct_cols_per_batch": sorted(_batch_agg["distinct_cols"]),
            "distinct_truncated": bool(_batch_agg["distinct_truncated"]),
            "max_reduction_block_interior_hw": [
                int(_max_block_h), int(_max_block_w)
            ],
        }
        if _gpu02 is not None:
            _executed_batch_summary["gpu02"] = {
                **_gpu02, "final": int(_gpu_exec_column_batch)
            }
        _two_extents = int(_producer_runtime["two_producer_extents"])
        _serial_extents = int(_producer_runtime["serial_extents"])
        if int(producers) == 1:
            _prep_mode = "serial"
        elif _two_extents > 0 and _serial_extents == 0:
            _prep_mode = "two_producer"
        elif _two_extents > 0 and _serial_extents > 0:
            _prep_mode = "two_producer_then_serial"
        else:
            _prep_mode = "serial"
        _producer_admission["effective_producers"] = int(_effective_producers)
        _producer_runtime["effective_producers"] = int(_effective_producers)
        runtime = {
            "schema": PREPARE_ONCE_RUNTIME_SCHEMA,
            "refused": False,
            "preparation_mode": str(_prep_mode),
            "producers_requested": int(producers),
            "producers_effective": int(_effective_producers),
            "producer_admission": dict(_producer_admission),
            "producer_runtime": dict(_producer_runtime),
            "effective_host_peak_bytes": int(
                _producer_admission["effective_host_peak_bytes"]
            ),
            "mode": str(plan["mode"]),
            "band_rows": int(plan["band_rows"]),
            "extent_count": int(plan["extent_count"]),
            "expected_preparations": int(expected_preparations),
            "preparations": int(preparations),
            "preparations_by_extent": list(preparations_by_extent),
            "preparations_match": bool(preparations == expected_preparations),
            "reduction_blocks": int(reduction_block_current),
            "reduction_blocks_expected": int(reduction_blocks_total),
            "reduction_block": reduction_block,
            "column_batch": int(column_batch),
            "executed_batch": dict(_executed_batch_summary),
            "plan": dict(plan),
            "requested_backend": str(token),
            "effective_backend": str(effective_token),
            "gpu_admission_binding": (
                None
                if _gpu_admission_binding is None
                else dict(_gpu_admission_binding)
            ),
            "gpu_blocks": int(_backend_counts.get("gpu", 0)),
            "cpu_blocks": int(_backend_counts.get("cpu", 0)),
            "bytes_written": int(spool_bytes_written),
        }
        if _native_run_active:
            runtime["native_reductions"] = {
                **_native_run_agg,
                "blocks_covered": int(_native_run_blocks),
            }
        if _proof_stats is not None:
            runtime["payload_proofs"] = dict(_proof_stats)
            runtime["read_window"] = _read_window_snapshot()
        if prepare_once_out is not None:
            prepare_once_out.update(runtime)
        if spool_out is not None:
            manifest = spool.load_manifest()
            payload = int(manifest.get("total_payload_bytes", 0))
            spool_out.update({
                "attempt_id": str(spool.attempt_id),
                "spool_root": str(spool.root),
                "attempt_dir": str(spool.attempt_dir),
                "state": SPOOL_STATE_READY,
                "bytes_written": int(payload),
                "bytes_read": int(payload),
                "tile_count": int(manifest.get("tile_count", 0)),
                "extent_count": int(plan["extent_count"]),
                "producer_admission": dict(_producer_admission),
                "producer_runtime": dict(_producer_runtime),
                "prepare_once": dict(runtime),
                "executed_batch": dict(_executed_batch_summary),
            })
        _phase_line("end", "write", _phase_acc["write"])
        if "reduce" in _phase_started:
            _phase_line("end", "reduce", _phase_acc["reduce"])
    except BaseException as _exc:
        _quarantined = False
        _retained_tile_dir = None
        if _pp_mod is not None:
            try:
                _quarantined = isinstance(
                    _exc, _pp_mod.PreparationQuarantineError
                )
            except Exception:  # noqa: BLE001
                _quarantined = False
        _payload_integrity = isinstance(_exc, ExternalPayloadIntegrityError) or (
            verify_spool_payload and isinstance(_exc, ExternalSpoolCorruptError)
        )
        _marker_persisted = False
        if _payload_integrity:
            # Integrity failures preserve the current extent and all completed
            # checkpoints, but do not imply a failed drain of producer threads.
            _quarantined = True
            spool._quarantined = True
            _producer_runtime["quarantined"] = True
            _retained_tile_dir = getattr(_exc, "retained_tile_dir", None)
            _marker_persisted = _try_write_payload_quarantine_marker(
                spool, _retained_tile_dir
            )
            _producer_runtime["quarantine_marker_persisted"] = _marker_persisted
            _producer_runtime["retained_attempt_dir"] = str(spool.attempt_dir)
        elif _quarantined:
            _retained_tile_dir = getattr(_exc, "retained_tile_dir", None)
            _producer_runtime["quarantined"] = True
            _producer_runtime["drain_incomplete"] = True
            try:
                _atomic_json(
                    Path(spool.attempt_dir) / QUARANTINE_MARKER_NAME,
                    {
                        "schema": "zemosaic-a1-quarantine-v1",
                        "cell_id": str(spool.cell_id),
                        "attempt_id": str(spool.attempt_id),
                        "retained_tile_dir": _retained_tile_dir,
                        "reason": "preparation_drain_incomplete",
                        "created_unix_ns": int(time.time_ns()),
                    },
                )
            except Exception:  # noqa: BLE001 - preservation still applies
                pass
        if prepare_once_out is not None:
            try:
                prepare_once_out.update({
                    "schema": PREPARE_ONCE_RUNTIME_SCHEMA,
                    "failed": True,
                    **({"read_window": _read_window_snapshot()}
                       if verify_spool_payload else {}),
                    **({
                        "quarantine_marker_persisted": _marker_persisted,
                        "retained_attempt_dir": str(spool.attempt_dir),
                    } if _payload_integrity else {}),
                    "quarantined": bool(_quarantined),
                    "retained_tile_dir": _retained_tile_dir,
                    "failure_type": (ExternalPayloadIntegrityError.__name__
                                     if _payload_integrity and verify_spool_payload
                                     else type(_exc).__name__),
                    "producer_admission": dict(_producer_admission),
                    "producer_runtime": dict(_producer_runtime),
                })
            except Exception:  # noqa: BLE001
                pass
        # NEVER delete an attempt/tile that a live producer may still reference.
        # A normal drained failure aborts its partial tile and is cleaned here;
        # a quarantined producer set preserves the whole attempt explicitly.
        if not retain_on_failure and not _quarantined:
            try:
                spool.cleanup()
            except Exception:
                pass
        if _payload_integrity and verify_spool_payload:
            # Release writer/reducer views retained by chained exceptions.
            # Do not traverse into unrelated ambient exceptions.
            import traceback
            cause = _exc
            seen_causes = set()
            while cause is not None and id(cause) not in seen_causes:
                seen_causes.add(id(cause))
                traceback.clear_frames(cause.__traceback__)
                if not isinstance(cause, ExternalPayloadIntegrityError):
                    break
                cause = cause.__cause__
            if not isinstance(_exc, ExternalPayloadIntegrityError):
                raise ExternalPayloadIntegrityError(str(_exc)) from _exc
        raise
    finally:
        if _proof is not None:
            _proof.table.close()
        if _checkpoint_store is not None:
            try:
                _checkpoint_store.close()
            except Exception:  # noqa: BLE001 - never mask primary failure
                pass
        if str(token) == "gpu":
            _cell_end_purge = _purge_external_gpu_pool("external_cell_end")
            if _cell_end_purge is not None:
                if gpu_fallback_out is not None:
                    gpu_fallback_out["gpu_boundary_cleanup"] = dict(
                        _cell_end_purge
                    )
                if prepare_once_out is not None:
                    prepare_once_out["gpu_boundary_cleanup"] = dict(
                        _cell_end_purge
                    )

    if cleanup_on_success and not keep_spool:
        spool.cleanup()

    _probe("finalize")
    _phase_start("finalize")
    _live({"phase": "finalize", "force": True})
    _tf = time.perf_counter()
    (science, weight_sum, valid_mask, surviving, support_w1, support_w2, n_eff, agg) = (
        _finalize_phase2_outputs(
            p1,
            science_c=science_c,
            weight_sum_c=weight_sum_c,
            valid_mask_c=valid_mask_c,
            surviving_c=surviving_c,
            support_w1=support_w1,
            support_w2=support_w2,
            iterations_used=iterations_used,
            initial_count=initial_count,
            rejected_count=rejected_count,
            low_n_count=low_n_count,
            degenerate_count=degenerate_count,
            rejection_mask_out=rejection_mask_out,
            prefetch_report=None,
        )
    )
    _result = finalize_streaming_result(
        provider, request, p1,
        science=science, weight_sum=weight_sum, valid_mask=valid_mask,
        surviving=surviving, support_w1=support_w1, support_w2=support_w2,
        n_eff=n_eff, agg=agg, backend_token=effective_token,
        backend_requested_token=token,
        tile_prefetch_plan={"requested": "off"},
    )
    _phase_acc["finalize"] = time.perf_counter() - _tf
    _phase_line("end", "finalize", _phase_acc["finalize"])
    _live({"phase": "finalize", "force": True})
    return _result


# ---------------------------------------------------------------------------
# Public executor
# ---------------------------------------------------------------------------

def run_cell_streaming_external(
    provider,
    request: CanonicalStackRequest,
    *,
    tile_size,
    column_batch: int,
    spool_root,
    fixed=None,
    rejection_sink=None,
    cell_id: str = "cell",
    attempt_id: str = "attempt",
    keep_spool: bool = False,
    cleanup_on_success: bool = True,
    spool_out: dict | None = None,
    owner_token: str | None = None,
    owner_record: dict | None = None,
    owner_liveness=None,
    stale_policy: str = "discard",
    retain_on_failure: bool = False,
    gpu_fallback_out: dict | None = None,
    memory_probe=None,
    progress_probe=None,
    provider_factory=None,
    preparation_budget: dict | None = None,
    preparation_gate=None,
    tile_gate=None,
    checkpoint_root=None,
    checkpoint_run_id=None,
    checkpoint_source_digest=None,
    checkpoint_policy: str = "recompute_corrupt",
    checkpoint_out: dict | None = None,
    gpu_probe=None,
    tile_observe=None,
    require_gpu_backend: bool | None = None,
) -> CanonicalStackResult:
    """External-working-set execution of ONE canonical request.

    Bit-equivalent to ``run_canonical_stack_streaming(..., tile_size=tile_size)``
    for the same provider/request/fixed/sink, but the per-tile N-axis values are
    spooled to disk and reduced in column rows.

    ``memory_probe`` (ZM-ZEGRID-PEAK-ATTRIBUTION) is an OPTIONAL phase hook: it
    is called as ``memory_probe(label)`` at the ``write`` / ``reduce`` /
    ``finalize`` phase boundaries so telemetry can attribute memory per phase.
    It defaults to ``None`` and can never change the computation.

    ``progress_probe`` (ZM-CELL-LIVE-OBS) is an OPTIONAL ``callable(fields)``
    receiving ONLY plain scalars: ``phase``, ``tile_current``/``tile_total``,
    ``block_current``/``block_total``, ``force``. It is called once per tile, once
    per executed micro-block and at the finalize boundaries — never per frame,
    never with an image, mask or dtype. The CALLER owns the rate limit/coalescing
    (see :mod:`zemosaic.core.zegrid.cell_status`); every call is wrapped so a
    telemetry failure can never change a single scientific value.

    ``tile_observe`` (ZM-ZEGRID-TILE-OBS): OPTIONAL ``(tile_index, tiles_total)
    -> None`` callback invoked once per tile boundary (monotonic, 0-based
    ``tile_index``) for lightweight own-process memory observation. Default
    ``None`` adds no work and never changes the science output.

    ``checkpoint_root`` (ZM-M33 lot 2, default ``None`` = historical path)
    enables durable completed-tile checkpoints in that explicit Cell directory.
    Only the REDUCED interior planes are stored; reuse requires the exact frozen
    identity (source order, request, gauge, backend, tile geometry). ``None``
    keeps every current byte of behaviour unchanged. Checkpointing requires a
    counting rejection sink (a dense ``(N,H,W,C)`` mask is refused explicitly)
    and never stores the N-axis tile pool.
    """
    if not isinstance(request, CanonicalStackRequest):
        raise CanonicalStackValidationError(
            f"request must be a CanonicalStackRequest, got {type(request).__name__}"
        )
    # ZM-GPU-05: gpu_native_reductions is A1-external-only. This per-tile
    # streaming route REFUSES True before any work (never a silent strict
    # fallback).
    if not isinstance(request.gpu_native_reductions, bool):
        raise CanonicalStackValidationError(
            f"gpu_native_reductions must be a bool, got "
            f"{type(request.gpu_native_reductions).__name__}"
        )
    if request.gpu_native_reductions:
        raise CanonicalStackValidationError(
            "gpu_native_reductions=True is only supported on the prepare-once "
            "A1 external route; this per-tile streaming executor refuses the "
            "flag before any work (never falls back to strict/CPU)"
        )
    # A3 — the external working set now runs CPU or GPU (opt-in). ``_resolve_backend``
    # validates the token and raises for an unavailable GPU (never a silent CPU
    # fallback INSIDE the executor — the ZeGrid orchestrator owns the loud degrade).
    token = _resolve_backend(request.backend)
    # F8: the REQUESTED backend is kept for provenance; the EFFECTIVE backend
    # starts identical and becomes "cpu" after the first classified GPU runtime
    # failure. From then on the whole Cell reduces on CPU (sticky fallback, one
    # GPU->CPU transition) and the published provenance names the real backend.
    effective_token = str(token)
    gpu_active = str(token) == "gpu"
    _durable_gpu_required = (
        bool(checkpoint_run_id is not None and str(token) == "gpu")
        if require_gpu_backend is None
        else bool(require_gpu_backend and str(token) == "gpu")
    )
    _gpu_exec_column_batch = int(column_batch)
    for attr in ("n_frames", "height", "width", "channels", "original_mono"):
        if not hasattr(provider, attr):
            raise CanonicalStackValidationError(f"provider is missing attribute {attr!r}")
    if provider.n_frames != len(request.images):
        raise CanonicalStackValidationError(
            f"provider.n_frames {provider.n_frames} != request.images length "
            f"{len(request.images)}"
        )
    c = int(provider.channels)
    n = int(provider.n_frames)
    h = int(provider.height)
    w = int(provider.width)
    if int(column_batch) < 1 or isinstance(column_batch, bool):
        raise CanonicalStackValidationError(
            f"column_batch must be an int >= 1, got {column_batch!r}"
        )

    taper_kind, taper_px, taper_floor, halo = _resolve_taper(request)
    if rejection_sink is not None:
        _validate_rejection_sink(rejection_sink, n, h, w, c)

    # ZM-M33-PREP-PIPELINE: the factory is the ONLY opt-in. Without it the
    # historical provider/executor path below is byte-identical. With it, the
    # per-tile preparation runs through the bounded two-producer pipeline and
    # the tile payload must still be bit-identical (same shared helper).
    _prepare_pipeline = None
    _prep_acc = None
    if provider_factory is not None:
        if not callable(provider_factory):
            raise CanonicalStackValidationError(
                "provider_factory must be callable"
            )
        if not isinstance(preparation_budget, dict):
            raise CanonicalStackValidationError(
                "provider_factory requires an explicit preparation_budget"
            )
        _grant = preparation_budget.get("producer_grant_bytes")
        _producers = preparation_budget.get("producers", 2)
        if not isinstance(_grant, int) or isinstance(_grant, bool) or _grant <= 0:
            raise CanonicalStackValidationError(
                "preparation_budget.producer_grant_bytes must be a positive int"
            )
        if not isinstance(_producers, int) or isinstance(_producers, bool):
            raise CanonicalStackValidationError(
                "preparation_budget.producers must be an int"
            )
        if _producers < 1:
            raise CanonicalStackValidationError(
                "preparation_budget.producers must be >= 1"
            )
        if preparation_gate is not None and not callable(preparation_gate):
            raise CanonicalStackValidationError(
                "preparation_gate must be callable"
            )
        from . import prepare_pipeline as _prepare_pipeline
        _prep_acc = {
            "mode": "pipeline",
            "effective_mode": str(preparation_budget.get("effective_mode", "auto")),
            "effective_mode_last": str(
                preparation_budget.get("effective_mode", "auto")
            ),
            "producers": int(_producers),
            "producer_grant_bytes": int(_grant),
            "tiles": 0,
            "prepared": 0,
            "written": 0,
            "dropped": 0,
            "max_inflight_bytes": 0,
            "provider_opens": 0,
            "provider_closes": 0,
            "provider_close_failures": 0,
            "provider_close_failures_detail": 0,
            "ledger_wait_s": 0.0,
            "ledger_waits": 0,
            "ledger_peak_bytes": 0,
            "drain_incomplete": False,
            "quarantined": False,
            "fallback_reason": preparation_budget.get("reason"),
            "tiles_pipeline": 0,
            "tiles_legacy": 0,
            "gate_probes": 0,
            "fallback_at_tile": None,
            "sticky_fallback_reason": None,
        }

    def _live(fields: dict) -> None:
        """Bounded live progress: plain scalars only, never fatal."""
        if progress_probe is None:
            return
        try:
            progress_probe(dict(fields))
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    _live({"phase": "phase1", "force": True})
    p1 = _fixed_phase1(provider, request, fixed)

    # ZM-M33-TILE-CHECKPOINTS (lot 2): opt-in durable completed-tile reuse.
    # ``checkpoint_root is None`` keeps the historical path byte-identical. The
    # lock is deliberately opened LATER, after every result allocation and the
    # spool constructor, so an allocation/MemoryError can never leak it.
    _checkpoint_store = None
    _checkpoint_tiles = []
    _checkpoint_info: dict = {}
    _backend_counts = {"gpu": 0, "cpu": 0}
    _checkpoint_backend_counts = _backend_counts
    _checkpoint_restored_sticky_cpu = False
    # ZM-M33 lot 3 rework-1: the run-start probe may be old by the time the
    # gauge finishes. The FIRST actual GPU reduction of EACH Cell revalidates
    # the FROZEN block policy against the CURRENT free VRAM. A Cell that only
    # reuses checkpoints never probes and never attempts a GPU allocation.
    _device_point = {"done": False, "fallback": None}

    def _current_probe() -> dict:
        """Fresh device observation; a probe failure is an unknown decline."""
        if isinstance(gpu_probe, dict):
            return dict(gpu_probe)
        try:
            if callable(gpu_probe):
                value = gpu_probe()
            else:
                value = probe_gpu_backend()
        except Exception as exc:  # noqa: BLE001 - unknown => decline
            return {
                "available": False,
                "reason": f"probe_error:{type(exc).__name__}",
            }
        return value if isinstance(value, dict) else {
            "available": False, "reason": "probe_invalid"
        }

    def _publish_backend_progress() -> None:
        """Persist backend provenance even if the Cell aborts mid-tiles."""
        if gpu_fallback_out is None:
            return
        try:
            gpu_fallback_out.update({
                "fallback_count": len(gpu_fallback_tiles),
                "fallback_tiles": list(gpu_fallback_tiles),
                "requested_backend": str(token),
                "effective_backend": str(effective_token),
                "sticky_cpu": bool(
                    str(token) == "gpu" and str(effective_token) == "cpu"
                ),
                "restored_sticky_cpu": bool(
                    _checkpoint_restored_sticky_cpu
                ),
                "gpu_tiles": int(_backend_counts.get("gpu", 0)),
                "cpu_tiles": int(_backend_counts.get("cpu", 0)),
                "device_fallback": bool(_device_point["fallback"]),
                "device_fallback_reason": (
                    None if _device_point["fallback"] is None
                    else str(_device_point["fallback"]["reason"])
                ),
                "device_fallback_tile": (
                    None if _device_point["fallback"] is None
                    else int(_device_point["fallback"]["tile"])
                ),
                "device_revalidation": (
                    None if _device_point["fallback"] is None
                    else dict(_device_point["fallback"]["record"])
                ),
            })
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    def _publish_checkpoint_progress() -> None:
        """Persist truthful checkpoint counters even if the Cell aborts."""
        if checkpoint_out is None or _checkpoint_store is None:
            return
        try:
            _checkpoint_info["reused_tiles"] = int(
                _checkpoint_store.reused_tiles
            )
            _checkpoint_info["recomputed_tiles"] = int(
                _checkpoint_store.recomputed_tiles
            )
            _checkpoint_info["corrupt_recomputed"] = int(
                _checkpoint_store.corrupt_recomputed
            )
            _checkpoint_info["saved_tiles"] = int(
                _checkpoint_store.saved_tiles
            )
            _checkpoint_info["write_failures"] = int(
                _checkpoint_store.write_failures
            )
            _checkpoint_info["checkpointed_tiles"] = int(
                _checkpoint_store.reused_tiles
                + _checkpoint_store.saved_tiles
            )
            _checkpoint_info["not_checkpointed_tiles"] = max(
                0,
                int(_checkpoint_info.get("tile_total", 0))
                - int(_checkpoint_info["checkpointed_tiles"]),
            )
            _checkpoint_info["requested_backend"] = str(token)
            _checkpoint_info["effective_backend"] = str(effective_token)
            _checkpoint_info["sticky_cpu"] = bool(
                str(token) == "gpu" and str(effective_token) == "cpu"
            )
            _checkpoint_info["restored_sticky_cpu"] = bool(
                _checkpoint_restored_sticky_cpu
            )
            _checkpoint_info["gpu_tiles"] = int(
                _backend_counts.get("gpu", 0)
            )
            _checkpoint_info["cpu_tiles"] = int(
                _backend_counts.get("cpu", 0)
            )
            _checkpoint_info["device_fallback"] = bool(
                _device_point["fallback"]
            )
            _checkpoint_info["device_fallback_reason"] = (
                None if _device_point["fallback"] is None
                else str(_device_point["fallback"]["reason"])
            )
            checkpoint_out.update(_checkpoint_info)
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass
    if checkpoint_root is not None:
        # Fail closed BEFORE any allocation/spool/lock. The lock itself is still
        # opened only after the result planes and spool constructor.
        if rejection_sink is None:
            raise CanonicalStackValidationError(
                "durable tile checkpoints require a counting rejection sink; "
                "a dense (N,H,W,C) rejection mask cannot be reconstructed from "
                "reduced checkpoints (no N-axis mask is ever archived)"
            )
        if str(token) not in ("cpu", "gpu"):
            raise CanonicalStackValidationError(
                "durable tile checkpoints require the canonical cpu or gpu "
                f"backend; requested backend {token!r} is refused"
            )
        if not isinstance(checkpoint_source_digest, str) or not checkpoint_source_digest:
            raise CanonicalStackValidationError(
                "durable tile checkpoints require a strong frozen source "
                "binding digest (pixels + WCS/transforms + canvas/patch + "
                "mask/calibration); labels alone are not enough. Refusing "
                "activation instead of silently reusing or disabling"
            )

    science_c = np.empty((h, w, c), dtype=np.float32)
    weight_sum_c = np.zeros((h, w, c), dtype=np.float64)
    valid_mask_c = np.zeros((h, w, c), dtype=bool)
    surviving_c = np.zeros((h, w, c), dtype=np.int64)
    support_w1 = np.zeros((h, w), dtype=np.float64)
    support_w2 = np.zeros((h, w), dtype=np.float64)

    if rejection_sink is None:
        rejection_mask = np.zeros((n, h, w, c), dtype=bool)
        rejection_mask_out = rejection_mask
    else:
        rejection_mask = None
        rejection_mask_out = None

    iterations_used = 0
    initial_count = 0
    rejected_count = 0
    low_n_count = 0
    degenerate_count = 0
    # ZM-ZEGRID-BATCH-TRUTH-AND-USAGE: the reducer reports the block geometry it
    # ACTUALLY formed for every tile; this is the executed batch truth, never a
    # re-derivation from the request.
    executed_tiles: list[dict] = []

    spec = ExternalSpoolSpec(
        root=spool_root,
        n_frames=n,
        height=h,
        width=w,
        channels=c,
        halo_px=halo,
        tile_size=tile_size,
        cell_id=cell_id,
        attempt_id=attempt_id,
        frame_ids=tuple(provider.frame_ids) if hasattr(provider, "frame_ids") else None,
        owner_token=owner_token,
        owner_record=owner_record,
        owner_liveness=owner_liveness,
        stale_policy=stale_policy,
        retain_on_failure=retain_on_failure,
    )
    spool = ExternalSpool(spec)
    gpu_fallback_tiles = []

    # ZM-ZEGRID-EXTERNAL-REDUCE-HANG: write/ reduce/ finalize breadcrumbs to the
    # cell's OWN spool attempt directory. Every write is swallowed (telemetry can
    # never fail a cell) and this file SURVIVES a hang, which the run log cannot
    # do from inside a child process.
    _phase_log_path = Path(spool.attempt_dir) / PHASE_LOG_NAME
    _phase_acc = {"write": 0.0, "reduce": 0.0, "finalize": 0.0}
    _phase_started = set()

    def _phase_line(kind: str, label: str, seconds=None) -> None:
        try:
            # Verify the trusted previous proof BEFORE appending: never follow
            # a link (even a dangling one) or append to (and thereby bless) a
            # replaced/unowned phases.log. Path.exists() is deliberately not
            # used: it follows symlinks and would report a dangling link as
            # absent, then open(..., "a") would create its target. On
            # uncertainty the write is skipped — telemetry is nonfatal and an
            # absent log stays legitimate.
            pl = _path_presence(_phase_log_path)
            if pl != "absent" and (
                pl == "error" or not spool._verify_metadata_proof(_phase_log_path)
            ):
                return
            suffix = "" if seconds is None else f" ({float(seconds):.3f}s)"
            with open(_phase_log_path, "a", encoding="utf-8") as f:
                f.write(
                    f"ZeGrid: cell {spool.cell_id} phase={label} "
                    f"{kind.upper()}{suffix}\n"
                )
                f.flush()
                # Refresh the proof on each legitimate producer append so
                # cleanup accepts real updates while refusing tampering.
                spool._record_metadata_proof(_phase_log_path)
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    def _phase_start(label: str) -> None:
        if label not in _phase_started:
            _phase_started.add(label)
            _phase_line("start", label)

    def _probe(label: str) -> None:
        # Additive diagnostics only: the hook may never affect the cell.
        if memory_probe is None:
            return
        try:
            memory_probe(label)
        except Exception:  # noqa: BLE001 - telemetry must never fail a cell
            pass

    _tile_total = sum(1 for _ in _iter_tiles(h, w, tile_size))
    # Frozen point-of-use geometry: the SAME resolved block the executor will
    # pass to the reducer. Never adapted at revalidation time.
    _po_ih, _po_iw, _po_positions = 1, 1, int(c)
    if str(token) == "gpu":
        _po_tiles, _po_max_th, _po_max_tw = _tile_geometry(
            h, w, tile_size, halo
        )
        _po_ih = max(int(y1 - y0) for (y0, y1, _x0, _x1, _th, _tw) in _po_tiles)
        _po_iw = _max_interior_width(_po_tiles)
        _po_positions = int(
            resolve_column_batch(
                int(column_batch),
                interior_hw=(int(_po_ih), int(_po_iw)),
                channels=int(c),
            )["batch_positions"]
        )

    def _reduce_extra(tile_index: int) -> dict:
        """Reducer keywords for ONE tile, empty when no probe is armed.

        R3 (rework-1): a BLOCK sample is SELF-CONTAINED — it carries its own
        phase/tile as well as the block counters, so the transport can never
        erase the current tile identity. The keyword is added ONLY when a probe
        is armed, so the historical OFF transport (and every test double of the
        reducer) keeps its exact call shape.
        """
        if progress_probe is None:
            return {}

        def _probe(done: int, total: int, _tile=int(tile_index)) -> None:
            _live({
                "phase": "reduce",
                "tile_current": _tile,
                "tile_total": _tile_total,
                "block_current": done,
                "block_total": total,
            })

        return {"block_probe": _probe}

    # ZM-M33-TILE-CHECKPOINTS (rework-1 H3): the lock is opened ONLY here,
    # after every result allocation and the spool constructor. The main
    # try/except/finally below owns it until the tile work and spool manifest
    # are complete; a MemoryError/constructor/finalizer failure can never leak
    # the lock into the next attempt.
    try:
        if checkpoint_root is not None:
            if rejection_sink is None:
                raise CanonicalStackValidationError(
                    "durable tile checkpoints require a counting rejection sink; "
                    "a dense (N,H,W,C) rejection mask cannot be reconstructed from "
                    "reduced checkpoints (no N-axis mask is ever archived)"
                )
            if str(token) not in ("cpu", "gpu"):
                raise CanonicalStackValidationError(
                    "durable tile checkpoints require the canonical cpu or gpu "
                    f"backend; requested backend {token!r} is refused"
                )
            if not isinstance(checkpoint_source_digest, str) or not checkpoint_source_digest:
                raise CanonicalStackValidationError(
                    "durable tile checkpoints require a strong frozen source "
                    "binding digest (pixels + WCS/transforms + canvas/patch + "
                    "mask/calibration); labels alone are not enough. Refusing "
                    "activation instead of silently reusing or disabling"
                )
            _cp_geom, _cp_max_th, _cp_max_tw = _tile_geometry(
                h, w, tile_size, halo
            )
            _checkpoint_tiles = [
                (int(y0), int(y1), int(x0), int(x1))
                for (y0, y1, x0, x1, _th, _tw) in _cp_geom
            ]
            _cp_max_ih = max(int(y1 - y0) for (y0, y1, _x0, _x1) in _checkpoint_tiles)
            _cp_max_iw = max(int(x1 - x0) for (_y0, _y1, x0, x1) in _checkpoint_tiles)
            _cp_resolved_batch = resolve_column_batch(
                int(column_batch), interior_hw=(_cp_max_ih, _cp_max_iw),
                channels=c,
            )
            _cp_identity = ztcp.build_tile_identity(
                provider=provider, request=request, p1=p1,
                cell_id=str(cell_id), tile_size=tile_size, halo_px=int(halo),
                tiles=_checkpoint_tiles, backend=str(token),
                source_binding_digest=str(checkpoint_source_digest),
                column_batch=int(column_batch),
                resolved_batch=_cp_resolved_batch,
            )
            _checkpoint_store = ztcp.TileCheckpointStore(
                ztcp.cell_directory(checkpoint_root, str(cell_id)),
                identity=_cp_identity,
                run_id=(None if checkpoint_run_id is None else str(checkpoint_run_id)),
                policy=str(checkpoint_policy),
                session_id=f"{cell_id}:{attempt_id}",
            )
            _checkpoint_store.open()
            _checkpoint_info = {
                "schema": "zemosaic-zegrid-tile-checkpoint-runtime-v1",
                "root": str(_checkpoint_store.root),
                "identity_digest": str(_cp_identity["identity_digest"]),
                "source_binding_digest": str(checkpoint_source_digest),
                "run_id": (
                    None if checkpoint_run_id is None else str(checkpoint_run_id)
                ),
                "policy": str(checkpoint_policy),
                "column_batch": int(column_batch),
                "tile_total": int(len(_checkpoint_tiles)),
                # ZM-M33 lot 3: requested vs per-tile EFFECTIVE backend. A GPU
                # run whose reduction fell back to CPU is persisted truthfully;
                # a resumed tile is never relabelled GPU.
                "requested_backend": str(token),
                "effective_backend": str(effective_token),
                "sticky_cpu": False,
                "restored_sticky_cpu": False,
                "gpu_tiles": 0,
                "cpu_tiles": 0,
                "device_fallback": False,
                "device_fallback_reason": None,
                "reused_tiles": 0,
                "recomputed_tiles": 0,
                "corrupt_recomputed": 0,
                "saved_tiles": 0,
                "write_failures": 0,
                "runtime_complete": False,
                "durable_complete": False,
            }
            if checkpoint_out is not None:
                checkpoint_out.update(_checkpoint_info)
            logging.getLogger(__name__).info(
                "ZeGrid: durable tile checkpoints armed for cell %s at %s "
                "(identity %s, source %s, %d tile(s))",
                cell_id, _checkpoint_store.root,
                _cp_identity["identity_digest"][:16],
                str(checkpoint_source_digest)[:16], len(_checkpoint_tiles),
            )

        _phase_start("write")
        _pipeline_active = _prepare_pipeline is not None
        for _tile_index, (y0, y1, x0, x1) in enumerate(
            _iter_tiles(h, w, tile_size), start=1
        ):
            # ZM-ZEGRID-TILE-OBS (R3): optional per-tile-boundary observer
            # (monotonic 0-based index, matching the RAM-stream executor). Pure
            # observation; a failure is never fatal and never changes science.
            if tile_observe is not None:
                try:
                    tile_observe(_tile_index - 1, _tile_total)
                except Exception:  # noqa: BLE001 - observer never fatal
                    pass
            # ZM-M33 REWORK2: revalidate the admission at EVERY tile boundary,
            # AFTER the previous reduce and BEFORE any new provider/pool. A
            # downgrade is STICKY: the remaining tiles run the historical
            # sequential writer (same science, same spool format).
            if (
                _pipeline_active
                and preparation_gate is not None
                and _tile_index > 1
            ):
                try:
                    _gate_decision = preparation_gate()
                    _prep_acc["gate_probes"] += 1
                    if str(_gate_decision.get("effective_mode")) != "auto":
                        _pipeline_active = False
                        _prep_acc["effective_mode_last"] = "legacy"
                        _prep_acc["fallback_at_tile"] = int(_tile_index)
                        _prep_acc["sticky_fallback_reason"] = str(
                            _gate_decision.get("reason")
                        )
                        logging.getLogger(__name__).warning(
                            "ZeGrid: M33 preparation AUTO -> legacy at tile %s: %s",
                            _tile_index, _gate_decision.get("reason"),
                        )
                except Exception as _gate_exc:  # noqa: BLE001 - fail closed
                    _pipeline_active = False
                    _prep_acc["effective_mode_last"] = "legacy"
                    _prep_acc["fallback_at_tile"] = int(_tile_index)
                    _prep_acc["sticky_fallback_reason"] = (
                        f"preparation_gate_error:{type(_gate_exc).__name__}"
                    )
            if tile_gate is not None:
                # Optional cooperative guard (witness/telemetry only). It can
                # abort BETWEEN tiles; it never changes a scientific value.
                tile_gate()
            # Exact interior window of THIS tile (identical to the spool handle
            # arithmetic; computed before the write so a reused tile needs no
            # spool handle at all).
            _ey0 = max(0, int(y0) - int(halo))
            _ex0 = max(0, int(x0) - int(halo))
            iy0 = int(y0 - _ey0)
            ix0 = int(x0 - _ex0)
            h_int = int(y1 - y0)
            w_int = int(x1 - x0)
            # ZM-M33-TILE-CHECKPOINTS: a validated completed tile is restored
            # BEFORE any provider read / spool write / reduction. The logical
            # Cell still uses the exact same frozen math and frame order.
            if _checkpoint_store is not None:
                try:
                    _cp_tile = _checkpoint_store.load_tile(
                        _tile_index, (y0, y1, x0, x1)
                    )
                except ztcp.TileCheckpointCorrupt as _cp_exc:
                    if str(checkpoint_policy) == "refuse_corrupt":
                        raise
                    logging.getLogger(__name__).warning(
                        "ZeGrid: corrupt tile checkpoint for cell %s tile %s "
                        "(%s); recomputing ONLY this tile",
                        cell_id, _tile_index, _cp_exc,
                    )
                    _checkpoint_store.corrupt_recomputed += 1
                    _checkpoint_info["corrupt_recomputed"] = int(
                        _checkpoint_info.get("corrupt_recomputed", 0)
                    ) + 1
                    _cp_tile = None
                if _cp_tile is not None:
                    # ZM-M33 lot 3: a persisted tile carries the backend that
                    # REALLY produced it. A GPU-requested Cell must restore the
                    # sticky CPU fallback from such a tile instead of resuming
                    # it as a false GPU result. Verified historical GPU tiles
                    # may still be restored after a CPU-recomputed hole; their
                    # provenance is retained without enabling new GPU work.
                    _stored_eff, _discard_cp_for_gpu = (
                        _validate_restored_tile_backend(
                            _cp_tile,
                            token=str(token),
                            durable_gpu_required=_durable_gpu_required,
                            checkpoint_policy=str(checkpoint_policy),
                            cell_id=str(cell_id),
                            tile_index=int(_tile_index),
                        )
                    )
                    if _discard_cp_for_gpu:
                        _checkpoint_store.corrupt_recomputed += 1
                        _checkpoint_info["corrupt_recomputed"] = int(
                            _checkpoint_info.get("corrupt_recomputed", 0)
                        ) + 1
                        _cp_tile = None
                    elif isinstance(_cp_tile.get("backend"), dict):
                        if _stored_eff == "cpu" and gpu_active:
                            gpu_active = False
                            effective_token = "cpu"
                            _checkpoint_restored_sticky_cpu = True
                            _publish_backend_progress()
                        # ZM-M33 lot 3 rework-2: a VALID historical GPU tile may
                        # be restored after a CPU-recomputed hole (e.g. tile 1
                        # was corrupt and recomputed on CPU, tiles 2..N are the
                        # previous GPU checkpoints). Historical per-tile
                        # provenance is distinct from the CURRENT sticky CPU
                        # state: restore the verified tile, keep gpu_active
                        # False for remaining NEW work, and never relabel it
                        # CPU. Requested-backend mismatches and malformed
                        # markers are still refused above.
                        _checkpoint_backend_counts[_stored_eff] = (
                            _checkpoint_backend_counts.get(_stored_eff, 0) + 1
                        )
                    else:
                        # Legacy CPU checkpoints have no per-tile backend field;
                        # the identity requested backend already proves CPU.
                        _checkpoint_backend_counts["cpu"] += 1
                if _cp_tile is not None:
                    _cp_arrays = _cp_tile["arrays"]
                    science_c[y0:y1, x0:x1] = _cp_arrays["science"]
                    weight_sum_c[y0:y1, x0:x1] = _cp_arrays["weight_sum"]
                    valid_mask_c[y0:y1, x0:x1] = _cp_arrays["valid_mask"]
                    surviving_c[y0:y1, x0:x1] = _cp_arrays["surviving"]
                    support_w1[y0:y1, x0:x1] = _cp_arrays["support_w1"]
                    support_w2[y0:y1, x0:x1] = _cp_arrays["support_w2"]
                    _cp_ctr = _cp_tile["counters"]
                    iterations_used = max(
                        iterations_used, int(_cp_ctr["tile_iters"])
                    )
                    initial_count += int(_cp_ctr["initial_count"])
                    rejected_count += int(_cp_ctr["rejected_count"])
                    low_n_count += int(_cp_ctr["low_n_count"])
                    degenerate_count += int(_cp_ctr["degenerate_count"])
                    executed_tiles.append(dict(_cp_tile["batch_geometry"]))
                    if rejection_sink is not None:
                        ztcp.apply_sink_delta(
                            rejection_sink, _cp_tile.get("sink_delta")
                        )
                        rejection_sink.flush_batch()
                    _checkpoint_store.reused_tiles += 1
                    _checkpoint_info["reused_tiles"] = int(
                        _checkpoint_info.get("reused_tiles", 0)
                    ) + 1
                    _publish_checkpoint_progress()
                    _live({
                        "phase": "reduce",
                        "tile_current": _tile_index,
                        "tile_total": _tile_total,
                    })
                    continue
            _write_progress = {
                "phase": "write",
                "tile_current": _tile_index,
                "tile_total": _tile_total,
            }
            if _prep_acc is not None and not _pipeline_active:
                # Legacy/fallback tile: exactly ONE writer-side producer. This
                # is a CURRENT-phase counter, cleared by any phase/tile change.
                _write_progress["producers_effective"] = 1
            _live(_write_progress)
            _probe("write")
            if _prep_acc is not None:
                _prep_acc["tiles"] += 1
            _tw = time.perf_counter()
            if _pipeline_active:
                try:
                    handle, _pstat = _prepare_pipeline.write_tile_two_producers(
                        spool, provider_factory, p1,
                        y0, y1, x0, x1,
                        grant_bytes=int(preparation_budget["producer_grant_bytes"]),
                        producers=int(preparation_budget.get("producers", 2)),
                        taper_kind=taper_kind,
                        taper_px=taper_px,
                        taper_floor=taper_floor,
                        halo_px=halo,
                        drain_timeout_s=float(
                            preparation_budget.get("drain_timeout_s", 5.0)
                        ),
                        progress_callback=(
                            (lambda fields, _ti=_tile_index: _live({
                                **fields,
                                "tile_current": _ti,
                                "tile_total": _tile_total,
                            }))
                            if progress_probe is not None else None
                        ),
                    )
                except _prepare_pipeline.PreparationQuarantineError:
                    # A live producer may still reference its provider and the
                    # uncommitted tile: the attempt MUST be retained, never
                    # cleaned as if the drain had succeeded.
                    raise
                _prep_acc["tiles_pipeline"] += 1
                _prep_acc["prepared"] += int(_pstat.get("prepared", 0))
                _prep_acc["written"] += int(_pstat.get("written", 0))
                _prep_acc["dropped"] += int(_pstat.get("dropped", 0))
                _prep_acc["provider_opens"] += int(_pstat.get("provider_opens", 0))
                _prep_acc["provider_closes"] += int(_pstat.get("provider_closes", 0))
                _prep_acc["provider_close_failures"] += int(
                    _pstat.get("provider_close_failures", 0)
                )
                _prep_acc["drain_incomplete"] = bool(
                    _prep_acc["drain_incomplete"]
                    or _pstat.get("drain_incomplete", False)
                )
                _prep_acc["quarantined"] = bool(
                    _prep_acc["quarantined"] or _pstat.get("quarantined", False)
                )
                _ledger = _pstat.get("ledger") or {}
                _prep_acc["ledger_wait_s"] += float(
                    _ledger.get("wait_s", 0.0) or 0.0
                )
                _prep_acc["ledger_waits"] += int(_ledger.get("waits", 0) or 0)
                _prep_acc["ledger_peak_bytes"] = max(
                    int(_prep_acc["ledger_peak_bytes"]),
                    int(_ledger.get("peak_used_bytes", 0) or 0),
                )
                _prep_acc["max_inflight_bytes"] = max(
                    int(_prep_acc["max_inflight_bytes"]),
                    int(_ledger.get("peak_used_bytes", 0) or 0),
                )
            else:
                if _prep_acc is not None:
                    _prep_acc["tiles_legacy"] += 1
                handle = spool.write_tile(
                    provider, p1, y0, y1, x0, x1,
                    taper_kind=taper_kind,
                    taper_px=taper_px,
                    taper_floor=taper_floor,
                    halo_px=halo,
                    progress_callback=(
                        (lambda fields, _ti=_tile_index: _live({
                            **fields,
                            "tile_current": _ti,
                            "tile_total": _tile_total,
                        }))
                        if progress_probe is not None else None
                    ),
                )
            _phase_acc["write"] += time.perf_counter() - _tw
            sink_cp = (
                rejection_sink.checkpoint() if rejection_sink is not None else None
            )
            _probe("reduce")
            _phase_start("reduce")
            _live({
                "phase": "reduce",
                "tile_current": _tile_index,
                "tile_total": _tile_total,
            })
            _tr = time.perf_counter()
            try:
                # ZM-M33 lot 3 rework-2: the point-of-use revalidation happens
                # HERE, AFTER the CPU spool write / producer join and
                # IMMEDIATELY BEFORE the first actual GPU reduce branch. It is
                # too late to change the write (already staged) and early
                # enough to avoid ANY GPU allocation. A failure is a sticky CPU
                # execution fallback for the remaining uncomputed tiles.
                if gpu_active and not _device_point["done"]:
                    _device_point["done"] = True
                    _pre_purge = _purge_external_gpu_pool(
                        "external_pre_point_of_use"
                    )
                    if _pre_purge is not None:
                        _device_point["pre_point_of_use_cleanup"] = dict(
                            _pre_purge
                        )
                    _po_record = zgx.validate_external_gpu_point_of_use(
                        probe=_current_probe(),
                        n_frames=int(n),
                        positions=int(_po_positions),
                        interior_hw=(int(_po_ih), int(_po_iw)),
                        channels=int(c),
                    )
                    _device_point["point_of_use"] = dict(_po_record)
                    if not bool(_po_record.get("ok")):
                        if _durable_gpu_required:
                            _gpu_exec_column_batch = (
                                _resolve_durable_gpu_point_of_use(
                                    _po_record,
                                    cell_id=str(cell_id),
                                    n_frames=int(n),
                                    interior_hw=(int(_po_ih), int(_po_iw)),
                                    channels=int(c),
                                    cur_column_batch=int(
                                        _gpu_exec_column_batch
                                    ),
                                    po_positions=int(_po_positions),
                                    orig_cap=None,
                                )
                            )
                            _device_point["point_of_use"] = dict(_po_record)
                            _publish_backend_progress()
                        else:
                            gpu_active = False
                            effective_token = "cpu"
                            _device_point["fallback"] = {
                                "tile": int(_tile_index),
                                "reason": str(_po_record.get("reason")),
                                "detail": str(_po_record.get("detail")),
                                "record": dict(_po_record),
                            }
                            logging.getLogger(__name__).warning(
                                "ZeGrid: external GPU point-of-use revalidation "
                                "declined for cell %s tile %s (%s: %s); the "
                                "already written staging tile is reduced on CPU "
                                "and remaining uncomputed tiles execute on CPU "
                                "with the FROZEN batch identity",
                                cell_id, _tile_index,
                                _po_record.get("reason"),
                                _po_record.get("detail"),
                            )
                            _publish_backend_progress()
                            _publish_checkpoint_progress()
                if gpu_active:
                    try:
                        tile = reduce_spooled_tile(
                            handle, p1, request,
                            column_batch=int(_gpu_exec_column_batch),
                            rejection_sink=rejection_sink,
                            rejection_mask=rejection_mask,
                            backend="gpu",
                            **_reduce_extra(_tile_index),
                        )
                    except Exception as exc:
                        # A3 — transactional fallback: a classified GPU runtime
                        # failure (OOM / CUDA error) re-reduces the SAME spooled
                        # tile on CPU (bit-exact across backends). The counting
                        # sink is rolled back to its pre-tile checkpoint so the
                        # replayed tile is counted exactly once. A science or
                        # programming error is NEVER reclassified: it propagates.
                        if not is_gpu_runtime_error(exc):
                            raise
                        if _durable_gpu_required:
                            tile, _gpu_exec_column_batch = (
                                _retry_durable_gpu_oom(
                                    exc,
                                    reduce_with_batch=lambda _cb: (
                                        reduce_spooled_tile(
                                            handle, p1, request,
                                            column_batch=int(_cb),
                                            rejection_sink=rejection_sink,
                                            rejection_mask=rejection_mask,
                                            backend="gpu",
                                            **_reduce_extra(_tile_index),
                                        )
                                    ),
                                    cur_column_batch=int(
                                        _gpu_exec_column_batch
                                    ),
                                    channels=int(c),
                                    rejection_sink=rejection_sink,
                                    sink_cp=sink_cp,
                                    cell_id=str(cell_id),
                                )
                            )
                        else:
                            _purge_external_gpu_pool("external_gpu_error")
                            if rejection_sink is not None:
                                rejection_sink.rollback(sink_cp)
                            # F8: sticky fallback — ONE GPU->CPU transition per
                            # Cell. Every following tile goes straight to CPU
                            # (no repeated GPU attempts), and the effective
                            # backend becomes CPU.
                            gpu_active = False
                            effective_token = "cpu"
                            tile = reduce_spooled_tile(
                                handle, p1, request,
                                column_batch=int(column_batch),
                                rejection_sink=rejection_sink,
                                rejection_mask=rejection_mask,
                                backend="cpu",
                                **_reduce_extra(_tile_index),
                            )
                            gpu_fallback_tiles.append((int(y0), int(x0)))
                            _publish_backend_progress()
                else:
                    tile = reduce_spooled_tile(
                        handle, p1, request,
                        column_batch=int(column_batch),
                        rejection_sink=rejection_sink,
                        rejection_mask=rejection_mask,
                        backend="cpu",
                        **_reduce_extra(_tile_index),
                    )
                # ZM-M33-TILE-CHECKPOINTS: publish the REDUCED tile durably
                # BEFORE the spool tile (its N-axis input) is discarded. A
                # checkpoint write failure is logged, never fatal: it only
                # loses this tile's future reuse, it can never forge a commit.
                _tile_effective_backend = "gpu" if gpu_active else "cpu"
                _backend_counts[_tile_effective_backend] = (
                    _backend_counts.get(_tile_effective_backend, 0) + 1
                )
                _publish_backend_progress()
                if _checkpoint_store is not None:
                    _checkpoint_store.recomputed_tiles += 1
                    _checkpoint_info["recomputed_tiles"] = int(
                        _checkpoint_info.get("recomputed_tiles", 0)
                    ) + 1
                    try:
                        _cp_delta = ztcp.sink_delta_between(
                            sink_cp,
                            (rejection_sink.checkpoint()
                             if rejection_sink is not None else None),
                        )
                        _checkpoint_store.save_tile(
                            _tile_index, (y0, y1, x0, x1),
                            arrays=ztcp.interior_arrays(
                                tile, iy0=iy0, ix0=ix0,
                                h_int=h_int, w_int=w_int,
                            ),
                            interior_origin=(iy0, ix0),
                            interior_shape=(h_int, w_int, c),
                            extended_bounds=(
                                _ey0, min(h, y1 + int(halo)),
                                _ex0, min(w, x1 + int(halo)),
                            ),
                            counters={
                                "tile_iters": int(tile["tile_iters"]),
                                "initial_count": int(tile["initial_count"]),
                                "rejected_count": int(tile["rejected_count"]),
                                "low_n_count": int(tile["low_n_count"]),
                                "degenerate_count": int(tile["degenerate_count"]),
                            },
                            batch_geometry=dict(tile.get("batch_geometry") or {}),
                            sink_delta=_cp_delta,
                            backend=(
                                None
                                if str(token) == "cpu"
                                else {
                                    "requested": str(token),
                                    "effective": _tile_effective_backend,
                                }
                            ),
                        )

                    except Exception as _cp_write_exc:  # noqa: BLE001
                        _checkpoint_store.write_failures += 1
                        _checkpoint_info["write_failures"] = int(
                            _checkpoint_info.get("write_failures", 0)
                        ) + 1
                        logging.getLogger(__name__).warning(
                            "ZeGrid: could not checkpoint cell %s tile %s "
                            "(%s: %s); keeping the reduced science, this tile "
                            "will be recomputed on a future attempt",
                            cell_id, _tile_index,
                            type(_cp_write_exc).__name__, _cp_write_exc,
                        )
                    _publish_checkpoint_progress()
            finally:
                spool.discard_tile(handle)
            _phase_acc["reduce"] += time.perf_counter() - _tr
            if rejection_sink is not None:
                rejection_sink.flush_batch()

            science_c[y0:y1, x0:x1] = tile["science"][
                iy0:iy0 + h_int, ix0:ix0 + w_int
            ]
            weight_sum_c[y0:y1, x0:x1] = tile["weight_sum"][
                iy0:iy0 + h_int, ix0:ix0 + w_int
            ]
            valid_mask_c[y0:y1, x0:x1] = tile["valid_mask"][
                iy0:iy0 + h_int, ix0:ix0 + w_int
            ]
            surviving_c[y0:y1, x0:x1] = tile["surviving"][
                iy0:iy0 + h_int, ix0:ix0 + w_int
            ]
            support_w1[y0:y1, x0:x1] = tile["support_w1"]
            support_w2[y0:y1, x0:x1] = tile["support_w2"]

            iterations_used = max(iterations_used, int(tile["tile_iters"]))
            initial_count += int(tile["initial_count"])
            rejected_count += int(tile["rejected_count"])
            low_n_count += int(tile["low_n_count"])
            degenerate_count += int(tile["degenerate_count"])
            if "batch_geometry" in tile:
                executed_tiles.append(dict(tile["batch_geometry"]))
            # ZM-M33-EXT-LIFETIME: every tile-local plane has been copied into
            # the persistent cell planes above and every counter/geometry
            # diagnostic consumed. Drop the reduction dict NOW so the previous
            # tile's extended-size arrays are not kept alive across the next
            # tile's write/reduce nor through the finalize phase. No GC is
            # forced and nothing scientific is recomputed.
            del tile

        if _checkpoint_store is not None:
            _checkpoint_store.mark_cell_complete()
            _checkpoint_info["runtime_complete"] = True
            _checkpoint_info["durable_complete"] = False
            _checkpoint_info["requested_backend"] = str(token)
            _checkpoint_info["effective_backend"] = str(effective_token)
            _checkpoint_info["sticky_cpu"] = bool(
                str(token) == "gpu" and str(effective_token) == "cpu"
            )
            _checkpoint_info["restored_sticky_cpu"] = bool(
                _checkpoint_restored_sticky_cpu
            )
            _checkpoint_info["gpu_tiles"] = int(
                _checkpoint_backend_counts.get("gpu", 0)
            )
            _checkpoint_info["cpu_tiles"] = int(
                _checkpoint_backend_counts.get("cpu", 0)
            )
            _checkpoint_info["device_fallback"] = bool(
                _device_point["fallback"]
            )
            _checkpoint_info["device_fallback_reason"] = (
                None if _device_point["fallback"] is None
                else str(_device_point["fallback"]["reason"])
            )
            _checkpoint_info["reused_tiles"] = int(
                _checkpoint_store.reused_tiles
            )
            _checkpoint_info["recomputed_tiles"] = int(
                _checkpoint_store.recomputed_tiles
            )
            _checkpoint_info["corrupt_recomputed"] = int(
                _checkpoint_store.corrupt_recomputed
            )
            _checkpoint_info["saved_tiles"] = int(
                _checkpoint_store.saved_tiles
            )
            _checkpoint_info["write_failures"] = int(
                _checkpoint_store.write_failures
            )
            _checkpoint_info["checkpointed_tiles"] = int(
                _checkpoint_store.reused_tiles
                + _checkpoint_store.saved_tiles
            )
            _checkpoint_info["not_checkpointed_tiles"] = max(
                0,
                int(_checkpoint_info["tile_total"])
                - int(_checkpoint_info["checkpointed_tiles"]),
            )
            if checkpoint_out is not None:
                checkpoint_out.update(_checkpoint_info)
            # Release the single-writer lock BEFORE the parent's post-commit
            # cleanup. The checkpoints themselves are NEVER deleted here: the
            # final durable Cell commit is the only cleanup authority.
            _checkpoint_store.close()

        spool.finalize_manifest(
            taper_kind=taper_kind, taper_px=taper_px, taper_floor=taper_floor
        )
        if gpu_fallback_out is not None:
            _publish_backend_progress()
        # M4: the attempt is READY (result computed) but NOT committed. The
        # caller commits the Cell durably first, then cleans it.
        spool.mark_ready()
        if spool_out is not None:
            manifest = spool.load_manifest()
            payload = int(manifest.get("total_payload_bytes", 0))
            _max_pos = max(
                (int(g["max_block_positions"]) for g in executed_tiles),
                default=0,
            )
            _max_tile = next(
                (g for g in executed_tiles
                 if int(g["max_block_positions"]) == _max_pos),
                None,
            )
            spool_out.update({
                "attempt_id": str(spool.attempt_id),
                "spool_root": str(spool.root),
                "attempt_dir": str(spool.attempt_dir),
                "state": SPOOL_STATE_READY,
                "bytes_written": int(payload),
                "bytes_read": int(payload),
                "tile_count": int(manifest.get("tile_count", 0)),
                "tile_checkpoints": (
                    dict(_checkpoint_info) if _checkpoint_store is not None else None
                ),
                "executed_batch": {
                    "schema": "zemosaic-zegrid-executed-batch-v1",
                    "requested_column_batch": int(column_batch),
                    "tiles": len(executed_tiles),
                    "max_block_positions": int(_max_pos),
                    "max_block_interior_hw": (
                        None if _max_tile is None
                        else [int(_max_tile["interior_hw"][0]),
                              int(_max_tile["interior_hw"][1])]
                    ),
                    "rows_per_batch_at_max": (
                        None if _max_tile is None
                        else int(_max_tile["rows_per_batch"])
                    ),
                    "cols_per_batch_at_max": (
                        None if _max_tile is None
                        else int(_max_tile["cols_per_batch"])
                    ),
                    "max_blocks_in_one_tile": max(
                        (int(g["n_blocks"]) for g in executed_tiles),
                        default=0,
                    ),
                    "distinct_rows_per_batch": sorted({
                        int(g["rows_per_batch"]) for g in executed_tiles
                    }),
                    "distinct_cols_per_batch": sorted({
                        int(g["cols_per_batch"]) for g in executed_tiles
                    }),
                },
                **({"preparation_pipeline": dict(_prep_acc)}
                   if _prep_acc is not None else {}),
            })
        _phase_line("end", "write", _phase_acc["write"])
        if "reduce" in _phase_started:
            _phase_line("end", "reduce", _phase_acc["reduce"])
    except BaseException as _exc:
        _quarantined = False
        if _prepare_pipeline is not None:
            try:
                _quarantined = isinstance(
                    _exc, _prepare_pipeline.PreparationQuarantineError
                )
            except Exception:  # noqa: BLE001
                _quarantined = False
        if not retain_on_failure and not _quarantined:
            try:
                spool.cleanup()
            except Exception:
                pass
        raise
    finally:
        # ZM-M33-TILE-CHECKPOINTS (rework-1 H3): ONE unconditional lifecycle
        # owner. Every exit (success, MemoryError, spool/contract error, manifest
        #/finalizer error) releases the single-writer lock; the primary
        # exception is never masked by a close failure.
        if _checkpoint_store is not None:
            try:
                _checkpoint_store.close()
            except Exception:  # noqa: BLE001 - never mask the primary failure
                pass
        if str(token) == "gpu":
            _cell_end_purge = _purge_external_gpu_pool("external_cell_end")
            if _cell_end_purge is not None and gpu_fallback_out is not None:
                gpu_fallback_out["gpu_boundary_cleanup"] = dict(
                    _cell_end_purge
                )

    if cleanup_on_success and not keep_spool:
        spool.cleanup()

    _probe("finalize")
    _phase_start("finalize")
    _live({"phase": "finalize", "force": True})
    _tf = time.perf_counter()
    (science, weight_sum, valid_mask, surviving, support_w1, support_w2, n_eff, agg) = (
        _finalize_phase2_outputs(
            p1,
            science_c=science_c,
            weight_sum_c=weight_sum_c,
            valid_mask_c=valid_mask_c,
            surviving_c=surviving_c,
            support_w1=support_w1,
            support_w2=support_w2,
            iterations_used=iterations_used,
            initial_count=initial_count,
            rejected_count=rejected_count,
            low_n_count=low_n_count,
            degenerate_count=degenerate_count,
            rejection_mask_out=rejection_mask_out,
            prefetch_report=None,
        )
    )
    _result = finalize_streaming_result(
        provider, request, p1,
        science=science, weight_sum=weight_sum, valid_mask=valid_mask,
        surviving=surviving, support_w1=support_w1, support_w2=support_w2,
        n_eff=n_eff, agg=agg, backend_token=effective_token,
        backend_requested_token=token,
        tile_prefetch_plan={"requested": "off"},
    )
    _phase_acc["finalize"] = time.perf_counter() - _tf
    _phase_line("end", "finalize", _phase_acc["finalize"])
    _live({"phase": "finalize", "force": True})
    return _result
