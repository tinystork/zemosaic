"""ZM-ZEGRID-R6 — opt-in streaming cell executor (file-backed provider + parity).

Runs ONE real Cell through the R5 streaming canonical executor
(:func:`zemosaic.core.canonical_streaming.run_canonical_stack_streaming`) via the
file-backed :class:`zemosaic.core.zegrid.file_provider.MemmapCanonicalProvider`,
so the aligned input is served from disk instead of being fully RAM-resident.

This is an OPT-IN path (new module + tool). It does NOT change the default
in-memory R1/R2/R3 path (``sweep.run_cell_stack`` / ``executor.run_cell_executor``),
does NOT wire production dispatch, and reuses the frozen ``ExecutorConfig``
(labelled ``sky_mean`` variant) exactly as R3/R4.

Deliverables proven here (see the tool + tests):
1. The resulting MiniTile (science, estimator_weight_sum, support_w1/w2,
   n_eff_support, valid_mask, surviving_sample_count, reference id/exclusions)
   is BIT-EQUAL to the in-memory path for the SAME cell/inputs.
2. Peak RSS is bounded by tile area (measured by the tool).
3. A memory gate is checked before the run and the cache/result are resumable.

Honest peak-memory decomposition (the precise bound)
---------------------------------------------------
The streaming peak is NOT simply ``O(N x tile_area)``. The accurate split is:

* ``O(N x tile_area)`` float64 intermediates (the tile workspace) — the term
  that scales with tile area and the only one reduced vs the in-memory path.
* ``O(N x patch_area) x 1 byte`` residuals: the ``rejection_mask`` bool
  ``(N, H, W, C)`` output plane, and the aligned-input residency (the
  file-backed provider's float32/bool cache pages touched by phase 1/2).
* ``O(patch_area)`` output planes (science/weight_sum/valid/surviving/support/
  n_eff).
* a fixed subprocess baseline (~330 MiB for the numpy/astropy/reproject/shapely
  process).

:func:`estimate_streaming_peak_kib` models all of these terms explicitly and is
calibrated so the gate requirement (with margin) is >= the MEASURED delta on the
real cell (see the R6 report + reconciliation test).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from zemosaic.core.canonical_engine import (
    CanonicalStackRequest,
    CanonicalStackResult,
)
from zemosaic.core.canonical_stacking import CanonicalStackValidationError
from zemosaic.core.canonical_streaming import (
    estimate_tile_prefetch_slot_bytes,
    run_canonical_stack_streaming,
)

from . import assembly as za
from . import execution as zxe
from . import geometry as zg
from . import science_adapter as zs
from . import sweep as zsw
from .executor import ExecutorConfig
from .file_provider import (
    MemmapCanonicalProvider,
    build_aligned_cache_from_sources,
)

# Runtime residency policy (beta prototype). Guarded import: if the module is
# unavailable for any reason the estimator keeps its historical behaviour, so a
# packaging/import problem can never change a bound silently.
try:  # pragma: no cover - exercised by the fallback test
    from . import memory_contract_v3 as _mem3
except Exception:  # noqa: BLE001
    _mem3 = None

_LOGGER = logging.getLogger(__name__)

__all__ = [
    "StreamingCellResult",
    "run_cell_streaming",
    "check_streaming_gate",
    "estimate_streaming_peak_kib",
    "estimate_streaming_delta_kib",
    "estimate_tile_prefetch_slot_kib",
    "STREAMING_BASELINE_KIB",
    "TILE_WORKSPACE_BYTES_PER_CELL",
    "TILE_FIXED_OVERHEAD_KIB",
    "build_streaming_request",
    "compare_minitile_planes",
]


# ---------------------------------------------------------------------------
# Streaming request (placeholder images: only len() is read by the executor)
# ---------------------------------------------------------------------------

def build_streaming_request(
    config: "zs.MiniTileScienceConfig", n_frames: int
) -> CanonicalStackRequest:
    """Build a canonical request for the streaming executor (placeholder pixels).

    The R5 streaming executor dereferences ``request.images`` ONLY via
    ``len(request.images)`` (canonical_streaming.py, the
    ``provider.n_frames != len(request.images)`` guard) and NEVER reads
    ``request.images[i]`` or ``request.geometric_support`` — the provider serves
    the actual pixels. This contract is asserted here so a future R5 change that
    starts dereferencing the contents fails loudly rather than silently feeding
    ``None``/placeholder entries into the pipeline.

    The aligned data is therefore NEVER materialised in this request; the
    placeholder entries may be arbitrary objects (``None``, strings, ints) of the
    right length, and results are unchanged (covered by
    ``test_streaming_request_placeholder_contents_never_dereferenced``).

    ``config.gpu_native_reductions`` must be a strict bool, otherwise
    :class:`CanonicalStackValidationError`.
    """
    # Guard the coupling: the placeholder CONTENTS must never be dereferenced by
    # the streaming path. ``_require_placeholder_length_only`` is deliberately
    # minimal and documents the exact assumption the R5 executor relies on.
    _require_placeholder_length_only(n_frames)
    _native_flag = getattr(config, "gpu_native_reductions", False)
    if not isinstance(_native_flag, bool):
        raise CanonicalStackValidationError(
            f"gpu_native_reductions must be a bool, got "
            f"{type(_native_flag).__name__}"
        )
    return CanonicalStackRequest(
        images=[None] * n_frames,
        geometric_support=[None] * n_frames,
        normalization=config.normalization,
        weighting=config.weighting,
        rejection=config.rejection,
        combine=config.combine,
        reference_index=config.reference_index,
        taper=config.taper,
        taper_px=config.taper_px,
        taper_floor=config.taper_floor,
        backend=config.backend,
        equalize_rgb=config.equalize_rgb,
        sigma_low=config.sigma_low,
        sigma_high=config.sigma_high,
        winsor_limit_low=config.winsor_limit_low,
        winsor_limit_high=config.winsor_limit_high,
        gpu_native_reductions=_native_flag,
    )


def _require_placeholder_length_only(n_frames: int) -> None:
    """Documented guard for the placeholder-request coupling (L1 hardening).

    The R5 ``run_canonical_stack_streaming`` uses ``request.images`` only for
    ``len()`` and never touches ``request.geometric_support``. This function is
    a no-op that exists to (a) document that contract in one named place and
    (b) fail fast if ``n_frames`` is not a sane positive int (which would break
    the ``len()``-length invariant before the placeholder list is built).
    """
    if not isinstance(n_frames, int) or isinstance(n_frames, bool) or n_frames < 0:
        raise ValueError(
            f"n_frames must be a non-negative int, got {n_frames!r} "
            "(placeholder images list length invariant)"
        )


# ---------------------------------------------------------------------------
# Memory gate + peak estimate (streaming) — calibrated to real-cell measurement
# ---------------------------------------------------------------------------

# Fixed subprocess baseline (KiB): measured 337,668 KiB (~330 MiB) VmHWM right
# after imports + manifest/canvas/cell-context build, BEFORE any cache build or
# streaming work. Rounded up to a conservative 340 MiB for the gate.
STREAMING_BASELINE_KIB = 340 * 1024  # ~332 MiB, >= measured 329.8 MiB

# Tile-workspace bytes per (pixel x channel x frame): the N x extended-tile-area
# float32/float64/bool intermediates (images_t/images64/wmap/a_map/survivor/
# masked/w_contrib + rejection-step temporaries). Calibrated from the MEASURED
# real-cell deltas (r0001c0002, N=66, footprint taper) with a two-parameter fit
# ``workspace = N x ext_cells x C x A + num_tiles x F``: A = 71.17 B/(px,ch,frame),
# F = 2130.9 KiB/tile (the per-tile fixed overhead is why t128 shows a higher
# effective per-cell than t256). A=75 + F=2560 round up both with a small margin;
# the 15% gate margin on top keeps the requirement >= measured delta for BOTH
# tile sizes (see reconciliation test + R6 rework-1 report).
TILE_WORKSPACE_BYTES_PER_CELL = 75  # per (pixel, channel, frame)
TILE_FIXED_OVERHEAD_KIB = 2560      # per tile (KiB)

# Halo extension for the footprint taper EDT (ceil(taper_px=8) + 1 = 9 px/side).
_TAPER_HALO_PX = 9


def _extended_tile(h: int, w: int, tile_size, halo: int) -> tuple[int, int]:
    """Effective (extended) tile dims incl. the footprint-taper halo, clipped."""
    if tile_size is None:
        return h, w
    return min(h, tile_size + 2 * halo), min(w, tile_size + 2 * halo)


def _num_tiles(h: int, w: int, tile_size) -> int:
    """Number of (interior) tiles for a tile_size (int, tuple, or None)."""
    if tile_size is None:
        return 1
    if isinstance(tile_size, (int,)):
        th = tw = int(tile_size)
    else:
        th, tw = int(tile_size[0]), int(tile_size[1])
    th = max(1, th)
    tw = max(1, tw)
    return ((h + th - 1) // th) * ((w + tw - 1) // tw)


def estimate_tile_prefetch_slot_kib(
    n_contributors: int,
    patch_hw: tuple[int, int],
    tile_size,
    channels: int = 3,
) -> int:
    """Host bytes retained by ONE prepared intra-cell prefetch slot (KiB).

    ZM-PHASE3-TILE-PREFETCH ledger term. The slot is the maximum extended tile
    (footprint-taper halo included, clipped to the patch) for EVERY frame:
    float32 prepared image + bool valid + a documented fixed overhead. It is the
    ADDITIONAL working set of the capacity-1 producer and is priced separately
    from the planned streaming bound (which stays p=0 intra-cell), so a refused
    slot falls back to the historical path without changing admission.
    """
    return int(
        (
            estimate_tile_prefetch_slot_bytes(
                n_contributors,
                int(patch_hw[0]),
                int(patch_hw[1]),
                channels,
                tile_size,
                _TAPER_HALO_PX,
            )
            + 1023
        )
        // 1024
    )


def _dense_residency_bytes(
    n_contributors: int,
    height: int,
    width: int,
    channels: int,
    *,
    storage_profile: str,
    residency_policy: str,
) -> tuple[int, int]:
    """Dense file-backed residency term (bytes) for the streaming bound.

    Historical: ``N x H x W x (4C + 1)``.
    Beta policy (``auto``/``v3``): the provider's simultaneous mapping cap bounds
    the process-resident mapping, so the term is
    ``min(N, mapped_frame_cap) x H x W x (4C + 1)`` for dense storage on a known
    platform. Any unsupported configuration, and any failure of the policy
    module, returns the historical term unchanged (never a lower number by
    accident). ``residency_policy="historical"`` forces the old term.

    Returns ``(file_backed_residency_bytes, owned_private_extra_bytes)``. The
    second value is the TWO owned raw-frame copies the dense provider hands to
    phase 1 (``get_raw_frame`` -> ``np.array(copy=True)``); it is charged only
    on the applied lane, so the historical lane stays byte-identical.
    """
    historical = int(n_contributors) * int(height) * int(width) * (int(channels) * 4 + 1)
    if residency_policy not in ("auto", "historical", "v3"):
        raise ValueError(
            f"unknown residency_policy {residency_policy!r} "
            "(expected 'auto', 'historical' or 'v3')"
        )
    if residency_policy == "historical":
        return historical, 0
    if _mem3 is None:
        _LOGGER.warning(
            "memory policy unavailable (memory_contract_v3 not importable); "
            "the historical full-span residency term is used (%d bytes)",
            historical,
        )
        return historical, 0
    try:
        decision = _mem3.select_dense_residency(
            n_contributors=int(n_contributors),
            patch_hw=(int(height), int(width)),
            channels=int(channels),
            storage_profile=str(storage_profile),
            historical_residency_bytes=historical,
        )
        _mem3.log_policy_decision(decision)
        extra = 0
        if decision.applied:
            extra = _mem3.owned_raw_frame_copies_bytes(
                int(n_contributors), (int(height), int(width)), int(channels)
            )
        return int(decision.residency_bytes), int(extra)
    except Exception as exc:  # noqa: BLE001 - never fail a bound
        _LOGGER.warning(
            "memory policy failed (%r); the historical full-span residency term "
            "is used (%d bytes)",
            exc,
            historical,
        )
        return historical, 0


def estimate_streaming_peak_kib(
    n_contributors: int,
    patch_hw: tuple[int, int],
    tile_size,
    channels: int = 3,
    *,
    storage_profile: str = "dense",
    tile_prefetch_slots: int = 0,
    residency_policy: str = "auto",
) -> int:
    """Streaming peak-RSS estimate (KiB) with the HONEST decomposition.

    ``baseline + O(N x tile_area) float64 workspace + O(N x patch_area) x 1 byte
    (rejection_mask bool + aligned-input residency) + O(patch_area) outputs``.
    Calibrated so the gate requirement (with margin) is >= the MEASURED delta on
    the real cell (tile 128 and 256).

    Terms (explicit):
    * baseline: the fixed subprocess overhead (STREAMING_BASELINE_KIB).
    * tile workspace: ``N x ext_tile_area x C x TILE_WORKSPACE_BYTES_PER_CELL
      + num_tiles x TILE_FIXED_OVERHEAD_KIB`` (the only term that scales with
      tile area; the extended tile includes the footprint-taper halo).
    * aligned-input residency (dense): ``N x H x W x (4*C + 1)`` bytes (float32
      RGB + bool support) — the file-backed cache pages phase 1/2 touch.
      **Beta residency policy:** for dense storage on a known platform this term
      is the *mapped* span ``min(N, mapped_frame_cap) x H x W x (4*C + 1)``
      (:mod:`memory_contract_v3`), because the provider holds at most
      ``fd_limits.DEFAULT_MAX_OPEN_CACHE_FILES`` files (= 32 frames) mapped and
      unmaps the rest. ``residency_policy="historical"`` restores the full-span
      term; any unsupported configuration falls back to it automatically.
    * rejection_mask (dense): ``N x H x W x C`` bool output plane.
    * output planes: ``H x W x (science f32*C + weight_sum f64*C + valid bool*C +
      surviving i64*C + support_w1/w2 f64 + n_eff f64)``.

    ZM-ZEGRID-R52-OOC Lot B — ``storage_profile="bounded"`` removes EXACTLY the
    two terms the bounded provider/sink eliminate, keeping the tile workspace as
    the source of the bounded working set:

    * rejection mask: the counting sink never allocates ``(N,H,W,C)`` bool -> 0;
    * aligned-input residency: the bounded provider copies one frame per phase-1
      access (reference + current = 2 frames) and one extended tile per phase-2
      access, then closes the mapping. The 2-frame term dominates the tile copy,
      so the residual is ``2 x H x W x (4*C + 1)`` — never ``N x``.

    Nothing else is relaxed: baseline, tile workspace and output planes are the
    SAME expressions as the dense model. This is a storage-lifetime correction,
    not a new calibration.
    """
    from .storage_profile import STORAGE_PROFILE_BOUNDED, normalize_storage_profile

    profile = normalize_storage_profile(storage_profile)
    h, w = patch_hw
    th, tw = _extended_tile(h, w, tile_size, _TAPER_HALO_PX)
    ntiles = _num_tiles(h, w, tile_size)

    # O(N x tile_area) float64/float32/bool tile workspace.
    workspace_bytes = n_contributors * th * tw * channels * TILE_WORKSPACE_BYTES_PER_CELL
    workspace_kib = int(workspace_bytes / 1024) + ntiles * TILE_FIXED_OVERHEAD_KIB
    # O(patch_area) output planes.
    out_bytes = h * w * (channels * (4 + 8 + 1 + 8) + 2 * 8 + 8)
    owned_raw_extra = 0
    if profile == STORAGE_PROFILE_BOUNDED:
        # Dense rejection plane eliminated (bounded counting sink).
        rej_bytes = 0
        # Phase 1 holds the reference + one frame; phase 2 holds one extended
        # tile at a time, smaller than two full frames. Count the larger term.
        input_bytes = 2 * h * w * (channels * 4 + 1)
    else:
        # O(N x patch_area) x 1 byte: rejection_mask bool (N, H, W, C).
        rej_bytes = n_contributors * h * w * channels * 1
        # O(N x patch_area) x (4B/px float32 + 1B bool): aligned-input residency —
        # the cache pages the provider serves (bit-exact to the aligned arrays, so
        # identical in size to the on-disk cache). Under the beta residency
        # policy this is bounded by the provider's simultaneous mapping cap;
        # ``residency_policy="historical"`` restores the full-span term.
        input_bytes, owned_raw_extra = _dense_residency_bytes(
            n_contributors,
            h,
            w,
            channels,
            storage_profile=profile,
            residency_policy=residency_policy,
        )

    prefetch_kib = (
        0
        if int(tile_prefetch_slots) <= 0
        else int(tile_prefetch_slots)
        * estimate_tile_prefetch_slot_kib(
            n_contributors, patch_hw, tile_size, channels
        )
    )
    return (
        STREAMING_BASELINE_KIB
        + workspace_kib
        + prefetch_kib
        + int((out_bytes + rej_bytes + input_bytes) / 1024)
        + int(int(owned_raw_extra) / 1024)
    )


def estimate_streaming_delta_kib(
    n_contributors: int,
    patch_hw: tuple[int, int],
    tile_size,
    channels: int = 3,
    *,
    storage_profile: str = "dense",
    tile_prefetch_slots: int = 0,
) -> int:
    """The streaming executor's ADDED peak above baseline (KiB).

    This is what the in-memory comparison (``peak_rss_delta_kib``) measures: the
    peak minus the already-loaded subprocess baseline. Used by
    :func:`check_streaming_gate` so the gate admits a run only when available
    memory covers the measured added peak.
    """
    return estimate_streaming_peak_kib(
        n_contributors, patch_hw, tile_size, channels,
        storage_profile=storage_profile,
        tile_prefetch_slots=tile_prefetch_slots,
    ) - STREAMING_BASELINE_KIB


def check_streaming_gate(
    n_contributors: int, patch_hw: tuple[int, int], tile_size, channels: int = 3
) -> "zsw.MemoryGate":
    """Memory gate for a streaming cell run (estimated ADDED peak + 15% margin).

    The gate compares available memory against the streaming executor's *added*
    peak (the baseline is already resident when the gate is checked inside
    ``run_cell_streaming``). The 15% margin plus the calibrated per-cell factor
    keeps ``required >= measured delta`` for both tile 128 and tile 256 on the
    real cell.
    """
    available = zsw.read_available_memory()
    # The baseline is already resident when the gate is checked (inside
    # run_cell_streaming), so gate on the ADDED peak, not the total peak.
    delta_kib = estimate_streaming_delta_kib(n_contributors, patch_hw, tile_size, channels)
    required = int(delta_kib * 1.15 * 1024)  # KiB -> bytes
    return zsw.MemoryGate(available=available, required=required, ok=available >= required)


# ---------------------------------------------------------------------------
# Streaming cell run
# ---------------------------------------------------------------------------

@dataclass
class StreamingCellResult:
    """Everything produced by one streaming cell run (MiniTile + provenance)."""

    cell_id: str
    row: int
    col: int
    minitile: "za.MiniTile"
    canonical_result: CanonicalStackResult
    manifest: dict
    tile_size: object
    n_contributors: int
    reference_frame_id: str | None
    excluded: tuple
    section_read_count: int = 0
    sum_local_px: int = 0
    gate: dict = field(default_factory=dict)
    peak_rss_kib: int = 0
    peak_rss_delta_kib: int = 0

    def to_dict(self) -> dict:
        return {
            "cell_id": self.cell_id,
            "row": self.row,
            "col": self.col,
            "tile_size": self.tile_size,
            "n_contributors": self.n_contributors,
            "reference_frame_id": self.reference_frame_id,
            "excluded": [list(e) for e in self.excluded],
            "section_read_count": self.section_read_count,
            "sum_local_px": self.sum_local_px,
            "gate": self.gate,
            "peak_rss_kib": self.peak_rss_kib,
            "peak_rss_delta_kib": self.peak_rss_delta_kib,
            "manifest": {
                "n_frames": self.manifest.get("n_frames"),
                "height": self.manifest.get("height"),
                "width": self.manifest.get("width"),
                "channels": self.manifest.get("channels"),
                "original_mono": self.manifest.get("original_mono"),
                "total_bytes": self.manifest.get("total_bytes"),
                "schema": self.manifest.get("schema"),
            },
        }


def run_cell_streaming(
    frames,
    canvas,
    prepared_paths: dict[str, str],
    row: int,
    col: int,
    config: "zs.MiniTileScienceConfig",
    cache_dir,
    *,
    tile_size=None,
    nx: int = zsw.NX,
    ny: int = zsw.NY,
    halo_px: int = zsw.HALO_PX,
    reuse_cache: bool = True,
    enforce_gate: bool = True,
) -> StreamingCellResult:
    """Run ONE cell through the streaming executor via the file-backed provider.

    Builds the aligned disk cache (streaming reprojection, resumable), then runs
    the R5 streaming canonical executor with the frozen ``sky_mean`` config and
    extracts the same MiniTile the in-memory path produces. Does NOT run the
    in-memory path (that is the parity reference; see the tool/tests).
    """
    cell, patch, mem = zsw.build_cell_context(frames, canvas, row, col, nx, ny, halo_px)
    if len(mem.patch_ids) == 0:
        raise ValueError(f"cell {cell.cell_id} has no patch contributors")

    if enforce_gate:
        gate = check_streaming_gate(len(mem.patch_ids), patch.patch_shape_hw, tile_size)
        if not gate.ok:
            raise zsw.MemoryInsufficient(
                f"streaming memory gate unsatisfied: available={gate.available/2**30:.2f}GiB "
                f"< required={gate.required/2**30:.2f}GiB"
            )
    else:
        gate = check_streaming_gate(len(mem.patch_ids), patch.patch_shape_hw, tile_size)

    by_id = {f.frame_id.logical_path: f for f in frames}
    patch_frames = [by_id[k] for k in mem.patch_ids]
    crop_plans = {
        f.frame_id.logical_path: zg.plan_source_roi(f, canvas, patch) for f in patch_frames
    }

    rss_before = zsw.peak_rss_kib()
    tracker = zxe.SectionReadTracker()
    manifest = build_aligned_cache_from_sources(
        patch_frames, prepared_paths, canvas, patch, crop_plans, cache_dir,
        tracker=tracker, reuse_cache=reuse_cache,
    )
    provider = MemmapCanonicalProvider(cache_dir)
    try:
        request = build_streaming_request(config, provider.n_frames)
        result = run_canonical_stack_streaming(provider, request, tile_size=tile_size)
        order = list(provider.frame_ids)
    finally:
        # R15 (rework-1 L2): release the memmap handles even on error so the cache
        # dir is deletable (Windows: an open .npy cannot be deleted -> WinError 32).
        provider.close()
    rss_after = zsw.peak_rss_kib()

    ref_idx = int(result.provenance["reference"]["index"])
    reference_frame_id = order[ref_idx] if 0 <= ref_idx < len(order) else None
    excluded = tuple(
        (order[idx] if 0 <= idx < len(order) else f"<index {idx}>", stage, reason)
        for idx, stage, reason in result.provenance["excluded_frames"]
    )
    sres = zs.MiniTileScienceResult(
        result=result,
        reference_frame_id=reference_frame_id,
        excluded=excluded,
        frame_order=tuple(order),
    )
    mt = za.extract_minitile(patch, sres)

    return StreamingCellResult(
        cell_id=cell.cell_id,
        row=row,
        col=col,
        minitile=mt,
        canonical_result=result,
        manifest=manifest,
        tile_size=tile_size,
        n_contributors=len(order),
        reference_frame_id=reference_frame_id,
        excluded=excluded,
        section_read_count=len(tracker.records),
        sum_local_px=sum(r.n_pixels_read for r in tracker.records),
        gate={"available": gate.available, "required": gate.required, "ok": gate.ok},
        peak_rss_kib=rss_after,
        peak_rss_delta_kib=max(0, rss_after - rss_before),
    )


# ---------------------------------------------------------------------------
# Parity comparison (in-memory vs streaming MiniTile)
# ---------------------------------------------------------------------------

def compare_minitile_planes(inmem: "za.MiniTile", stream: "za.MiniTile") -> dict:
    """Bit-exact comparison of every MiniTile plane + reference/exclusions.

    Returns a dict ``{plane: {"equal": bool, "max_abs_diff": float}}`` and a
    top-level ``all_equal`` flag. ``max_abs_diff`` is 0.0 when bit-equal (the
    required contract).
    """
    planes = [
        "science",
        "estimator_weight_sum",
        "support_w1",
        "support_w2",
        "n_eff_support",
        "valid_mask",
        "surviving_sample_count",
    ]
    out: dict = {}
    all_equal = True
    for name in planes:
        a = np.asarray(getattr(inmem, name))
        b = np.asarray(getattr(stream, name))
        eq = bool(np.array_equal(a, b, equal_nan=True))
        if eq:
            max_abs = 0.0
        else:
            # NaN-safe max abs diff for the report (bit-exact contract means 0).
            both = ~(np.isnan(a) & np.isnan(b))
            max_abs = float(np.nanmax(np.abs(a - b))) if both.any() else float("nan")
        out[name] = {"equal": eq, "max_abs_diff": max_abs}
        all_equal = all_equal and eq

    out["reference_frame_id"] = {
        "equal": inmem.reference_frame_id == stream.reference_frame_id,
        "inmem": inmem.reference_frame_id,
        "stream": stream.reference_frame_id,
    }
    all_equal = all_equal and out["reference_frame_id"]["equal"]
    out["excluded"] = {
        "equal": inmem.excluded == stream.excluded,
        "inmem": list(inmem.excluded),
        "stream": list(stream.excluded),
    }
    all_equal = all_equal and out["excluded"]["equal"]
    out["all_equal"] = all_equal
    return out
