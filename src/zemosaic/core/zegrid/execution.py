"""ZM-ZEGRID-R1 — execution: local section reads, local WCS reprojection.

Isolated R1 module. No production dispatch wiring.

Responsibilities:
* Read prepared RGB source sections locally (``hdu.section`` / true memmap
  slice), axis-aware, never a full-frame ``.data`` read.
* Reproject the cropped source to the EXACT patch shape with explicit
  interpolation order and validity convention.
* Carry an explicit geometric validity/support map (for prepared RGB with no
  ALPHA, support = the reprojected geometric source domain, not brightness).

Prepared RGB FITS contract (produced by ``tools/zegrid_r1/prepare_rgb_fixture.py``):
* Primary HDU, float32, ``NAXIS=3``, ``NAXIS1=W``, ``NAXIS2=H``, ``NAXIS3=3``,
  i.e. numpy shape ``(C, H, W)`` = ``(3, 1920, 1080)`` (channels-first on disk).
* The raw 2-D celestial WCS is preserved on axes 1-2; ``WCS(header).celestial``
  yields the exact 2-D WCS.
* Logical RGB is ``H x W x 3 = 1920 x 1080 x 3``; the reader transposes CHW -> HWC.
"""

from __future__ import annotations

import copy
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import pixel_to_pixel
from reproject import reproject_interp
from scipy.ndimage import map_coordinates as _scipy_map_coordinates

from . import coord_reuse as _coord_reuse
from .geometry import (
    FrameDescriptor,
    GlobalCanvas,
    ProcessingPatch,
    SourceBounds,
    SourceCropPlan,
)

# Interpolation order used for local reprojection (bilinear). Explicit.
REPROJECT_ORDER = "bilinear"

# Sentinel used outside the geometric support domain.
_INVALID = np.nan

# ---------------------------------------------------------------------------
# ZM-ZEGRID-R21 — fast reprojection path (bit-exact to ``reproject_interp``)
# ---------------------------------------------------------------------------
#
# ``reproject_interp`` is the dominant CPU cost of the engine. For a plain
# (undistorted) 2-D celestial TAN WCS its work decomposes into
#   1. output-grid -> world   (``all_pix2world``)
#   2. world -> input-pixel   (``all_world2pix``)
#   3. bilinear interpolation (``scipy.ndimage.map_coordinates``, order=1)
# and the mapping (1+2) is channel-independent, so it can be computed ONCE and
# reused across the 3 RGB channels.  The result is BIT-IDENTICAL to
# ``reproject_interp`` on undistorted TAN (verified by the R21 test matrix)
# when the input is fed to ``map_coordinates`` as float64 and the border/NaN
# policy below is reproduced exactly.  For SIP/distorted/non-TAN WCS we FALL
# BACK to ``reproject_interp`` (never silently change the science).

_LOGGER = logging.getLogger(__name__)

# A/B test hook: set ``ZEGRID_REPROJECT_FORCE_FALLBACK=1`` to force the fast path
# OFF (every reprojection uses ``reproject_interp``).  Read at import so it is
# inherited by forked/spawned workers.  Default (unset) = fast path enabled.
_REPROJECT_FORCE_FALLBACK = os.environ.get("ZEGRID_REPROJECT_FORCE_FALLBACK", "") in (
    "1", "true", "yes", "on",
)

# Reasons a reprojection took the fallback path (recorded, surfaced once).
_FALLBACK_REASON_NON_TAN = (
    "non-TAN/distorted WCS (fast path is restricted to undistorted RA---TAN/DEC--TAN)"
)
_FALLBACK_REASON_FORCED = "fast path disabled (ZEGRID_REPROJECT_FORCE_FALLBACK)"

# Process-local "warned once" flag so the fallback WARN is not spammed per call.
_FALLBACK_WARNED = False


class ReprojectPathStats:
    """Per-process accumulator for the reprojection path actually used.

    ``fast`` = the R21 fast path (map_coordinates); ``fallback`` = the
    ``reproject_interp`` path.  One instance lives per process (module
    singleton); the production orchestrator aggregates it across the main
    process and the per-cell/gauge worker processes.
    """

    def __init__(self) -> None:
        self.fast_calls = 0
        self.fallback_calls = 0
        self.fast_seconds = 0.0
        self.fallback_seconds = 0.0
        self.last_fallback_reason: str | None = None

    def record_fast(self, seconds: float) -> None:
        self.fast_calls += 1
        self.fast_seconds += float(seconds)

    def record_fallback(self, seconds: float, reason: str | None = None) -> None:
        self.fallback_calls += 1
        self.fallback_seconds += float(seconds)
        if reason is not None:
            self.last_fallback_reason = reason

    def to_dict(self) -> dict:
        if self.fast_calls == 0 and self.fallback_calls == 0:
            path = "unused"
        elif self.fallback_calls == 0:
            path = "fast"
        elif self.fast_calls == 0:
            path = "fallback"
        else:
            path = "mixed"
        return {
            "path": path,
            "fast_calls": int(self.fast_calls),
            "fallback_calls": int(self.fallback_calls),
            "fast_seconds": round(self.fast_seconds, 6),
            "fallback_seconds": round(self.fallback_seconds, 6),
            "fallback_reason": self.last_fallback_reason,
        }


_REPROJECT_STATS = ReprojectPathStats()


def reset_reproject_path_stats() -> None:
    """Zero the process-local reprojection-path accumulator."""
    global _REPROJECT_STATS, _FALLBACK_WARNED
    _REPROJECT_STATS = ReprojectPathStats()
    _FALLBACK_WARNED = False


def get_reproject_path_stats() -> ReprojectPathStats:
    """Return the process-local reprojection-path accumulator."""
    return _REPROJECT_STATS


def merge_reproject_stats(*dicts) -> dict:
    """Sum reproject-path stat dicts (from several processes) into one."""
    fast_calls = 0
    fallback_calls = 0
    fast_seconds = 0.0
    fallback_seconds = 0.0
    fallback_reason = None
    for d in dicts:
        if not d:
            continue
        fast_calls += int(d.get("fast_calls", 0))
        fallback_calls += int(d.get("fallback_calls", 0))
        fast_seconds += float(d.get("fast_seconds", 0.0))
        fallback_seconds += float(d.get("fallback_seconds", 0.0))
        if fallback_reason is None and d.get("fallback_reason"):
            fallback_reason = d.get("fallback_reason")
    if fast_calls == 0 and fallback_calls == 0:
        path = "unused"
    elif fallback_calls == 0:
        path = "fast"
    elif fast_calls == 0:
        path = "fallback"
    else:
        path = "mixed"
    return {
        "path": path,
        "fast_calls": int(fast_calls),
        "fallback_calls": int(fallback_calls),
        "fast_seconds": round(fast_seconds, 6),
        "fallback_seconds": round(fallback_seconds, 6),
        "fallback_reason": fallback_reason,
    }


def _warn_fallback(emit, reason: str) -> None:
    """Surface a fallback loudly (log always; emit WARN once per process)."""
    global _FALLBACK_WARNED
    _LOGGER.warning("[ZEGRID] reprojection fallback: %s", reason)
    if not _FALLBACK_WARNED and emit is not None:
        try:
            emit(f"reprojection using FALLBACK path (reproject_interp): {reason}", "WARN")
        except Exception:  # noqa: BLE001 - surfacing is never fatal
            pass
        _FALLBACK_WARNED = True


def _plain_tan_wcs(w: WCS) -> bool:
    """True when ``w`` is a plain undistorted 2-D celestial TAN WCS.

    The fast path is bit-exact to ``reproject_interp`` only for such WCS; any
    SIP / PV / lookup (CPDIS/DET2IM) distortion or non-TAN projection falls
    back.  Defensive: any exception -> not plain TAN (fallback).
    """
    try:
        if w.pixel_n_dim != 2:
            return False
        if not w.has_celestial:
            return False
        if tuple(w.wcs.ctype) != ("RA---TAN", "DEC--TAN"):
            return False
        if w.sip is not None:
            return False
        if w.has_distortion:
            return False
        if w.wcs.get_pv():
            return False
        for attr in ("cpdis1", "cpdis2", "det2im1", "det2im2"):
            if getattr(w, attr, None) is not None:
                return False
        return True
    except Exception:  # noqa: BLE001 - defensive; fall back
        return False


def _clip_coords(shape, coords: np.ndarray) -> np.ndarray:
    """Reproduce ``reproject``'s border-pixel clip (in-place on a copy).

    Maps coords in ``[-0.5, 0)`` to ``0`` and in ``[shape-1, shape-0.5)`` to
    ``shape-1`` so the outer half of a border pixel samples the pixel centre.
    NaN coordinates are left untouched (they are handled as NaN downstream).
    """
    coords = coords.copy()
    for i in range(coords.shape[0]):
        coords[i][(coords[i] < 0) & (coords[i] >= -0.5)] = 0
        coords[i][
            (coords[i] < shape[i] - 0.5) & (coords[i] >= shape[i] - 1)
        ] = shape[i] - 1
    return coords


def _window_rect(
    patch_shape_hw: tuple[int, int], window,
) -> tuple[int, int, int, int]:
    """Validate/normalize a patch sub-window ``(y0, y1, x0, x1)``.

    ``None`` means the FULL patch: ``(0, H, 0, W)``. The returned bounds are
    half-open, NumPy order, and always inside the patch grid. A sub-window is
    only a *subset* of the same output pixel grid, so every target pixel keeps
    the exact same byte value it had in the full-patch computation.
    """
    h, w = int(patch_shape_hw[0]), int(patch_shape_hw[1])
    if window is None:
        return 0, h, 0, w
    y0, y1, x0, x1 = (int(v) for v in window)
    if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w):
        raise ValueError(
            f"window {(y0, y1, x0, x1)} outside patch grid {(h, w)}"
        )
    return y0, y1, x0, x1


def _window_output_wcs(
    patch_wcs: WCS, patch_shape_hw: tuple[int, int], window
) -> WCS:
    """Sub-WCS of the patch whose pixel ``(x, y)`` is patch pixel ``(x+x0, y+y0)``.

    Only used by the ``reproject_interp`` fallback, which needs an output WCS.
    The CRPIX shift is an exact integer offset, and the SIP reference pixel (if
    any) is shifted identically, so this WCS reproduces the SAME world
    coordinate for every sub-window pixel as the full patch WCS does for the
    corresponding full-patch pixel (bit-exact; verified by the parity tests).
    """
    y0, y1, x0, x1 = _window_rect(patch_shape_hw, window)
    sub = copy.deepcopy(patch_wcs)
    shift = np.array([float(x0), float(y0)], dtype=float)
    sub.wcs.crpix = np.asarray(sub.wcs.crpix, dtype=float) - shift
    if sub.sip is not None:
        sub.sip = copy.deepcopy(sub.sip)
        sub.sip.crpix = np.asarray(sub.sip.crpix, dtype=float) - shift
    sub.array_shape = (y1 - y0, x1 - x0)
    return sub


def _compute_pixel_in(
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    window=None,
    timings: dict | None = None,
) -> np.ndarray:
    """Map the output pixel grid to input-pixel coordinates.

    Returns a float64 array of shape ``(2, H*W)`` where row 0 = input y (rows)
    and row 1 = input x (cols), matching ``scipy.ndimage.map_coordinates``'
    coordinate convention.

    Uses ``astropy.wcs.utils.pixel_to_pixel`` (``pixel_to_world`` +
    ``world_to_pixel``) — the EXACT transform ``reproject_interp`` uses — rather
    than the low-level ``all_pix2world``/``all_world2pix`` pair.  The two agree
    bit-for-bit on a plain CD-matrix TAN WCS, but for a PC+CDELT TAN WCS
    ``world_to_pixel`` (SkyCoord-based) differs from ``all_world2pix`` by ~0.01
    px, so using ``pixel_to_pixel`` is required for bit-equality with
    ``reproject_interp`` on the M16 corpus.  (The ``reproject`` roundtrip NaN
    check is a no-op for undistorted TAN, so it is intentionally omitted.)
    """
    y0, y1, x0, x1 = _window_rect(patch_shape_hw, window)
    # Same per-pixel transform on a SUBSET of the full output grid: the target
    # pixel values never depend on the other target pixels (no cross-talk), so
    # restricting the grid cannot change any retained value.
    #
    # ZM-PHOTO-WCS-P0: ``timings`` (default ``None``) is an OPTIONAL out-param.
    # When given, this function fills three already-defined sub-phases of the
    # same work, in order; the transforms, their arguments and their ORDER are
    # untouched, and no value is read back. ``None`` reads no clock at all.
    _t_grid0 = time.perf_counter() if timings is not None else 0.0
    x, y = np.meshgrid(
        np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float),
        indexing="xy",
    )
    if timings is not None:
        _t_grid1 = time.perf_counter()
        timings["grid_build_s"] = _t_grid1 - _t_grid0
    xi, yi = pixel_to_pixel(patch_wcs, cropped_wcs, x.ravel(), y.ravel())
    if timings is not None:
        _t_px1 = time.perf_counter()
        timings["pixel_transform_s"] = _t_px1 - _t_grid1
    coords = np.stack([yi, xi])
    if timings is not None:
        timings["coords_pack_s"] = time.perf_counter() - _t_px1
    return coords


def _coord_reuse_lookup(
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    src_shape_hw: tuple[int, int],
    window,
    frame_ref,
    timings=None,
):
    """(ZM-WCS-REUSE-R2) Return a VALIDATED stored ``(coords, reset)`` or None.

    Default OFF: with no store armed in this process the call is a single
    module-global read and returns ``None`` (the historical path byte for byte).

    Fail-closed: an ineligible pair (SIP / forced fallback / non-TAN), a
    missing frame reference, an incomplete identity or ANY store error yields
    ``None``, so the caller computes exactly as before.
    """
    store = _coord_reuse.active()
    if store is None or frame_ref is None or not store.reads:
        return None
    try:
        if not fast_path_eligible(cropped_wcs, patch_wcs):
            return None
        key, complete, _reason = _coord_reuse.frame_entry_key(
            frame_id=frame_ref,
            src_wcs=cropped_wcs,
            patch_wcs=patch_wcs,
            src_shape=src_shape_hw,
            out_shape=patch_shape_hw,
            window=window,
        )
        hit = store.load(key if complete else None)
    except Exception:  # noqa: BLE001 - reuse is advisory, never fatal
        return None
    if hit is not None and timings is not None:
        # Honest mark: the coordinate stage was a validated load, not a
        # recomputation. The five P0 child marks stay ABSENT (never forged 0).
        timings["coord_reuse_hit"] = True
    return hit


def _coord_reuse_offer(
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    src_shape_hw: tuple[int, int],
    window,
    frame_ref,
    coords: np.ndarray,
    reset: np.ndarray,
) -> None:
    """(ZM-WCS-REUSE-R2) Offer the JUST-COMPUTED arrays to the run scratch.

    The value returned to the caller is always the computed one; this only
    publishes an exact copy for a future pairs worker. Any failure is counted
    and ignored.
    """
    store = _coord_reuse.active()
    if store is None or frame_ref is None or not store.writes:
        return
    try:
        if not fast_path_eligible(cropped_wcs, patch_wcs):
            return
        key, complete, _reason = _coord_reuse.frame_entry_key(
            frame_id=frame_ref,
            src_wcs=cropped_wcs,
            patch_wcs=patch_wcs,
            src_shape=src_shape_hw,
            out_shape=patch_shape_hw,
            window=window,
        )
        store.store(key if complete else None, coords, reset)
    except Exception:  # noqa: BLE001 - reuse is advisory, never fatal
        return


def geometric_coords(
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    src_shape_hw: tuple[int, int],
    window=None,
    timings: dict | None = None,
    frame_ref=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Output->source coordinates plus the product border/reset mask.

    SINGLE SOURCE OF TRUTH for the coordinate stage shared by the RGB fast path
    (:func:`reproject_cropped_fast`) and the counts-only geometric support
    (:func:`geometric_support_mask`): same ``_compute_pixel_in`` arguments, same
    ``warnings`` suppression, same ``_clip_coords`` and the same ``reset`` bound
    rule (``< -0.5`` / ``> shape - 0.5``). Keeping one implementation prevents
    the counts branch from silently diverging if the fast path evolves.

    Returns ``(coords, reset)`` where ``coords`` is float64 ``(2, H*W)`` (the
    exact ``map_coordinates`` convention) and ``reset`` is a bool ``(H*W,)``
    mask of output pixels whose source coordinate falls outside the valid band.

    ZM-WCS-REUSE-R2 (PROTOTYPE, DEFAULT OFF): when a run-scoped coordinate
    scratch is armed in this process AND the pair is plain undistorted TAN AND
    ``frame_ref`` identifies the contributor, a VALIDATED stored pair is
    returned instead of recomputing. The stored pair is the byte-identical
    output of this same function for the same exact inputs, so no value can
    change. Everything below is unchanged for ``frame_ref=None`` (the default)
    and on any miss/reject/error.
    """
    _hit = _coord_reuse_lookup(
        cropped_wcs, patch_wcs, patch_shape_hw, src_shape_hw, window, frame_ref,
        timings=timings,
    )
    if _hit is not None:
        return _hit
    with warnings.catch_warnings():
        # Match the pre-R21 path, which silenced ``reproject_interp`` warnings
        # (e.g. TAN-singularity coordinate warnings).
        warnings.simplefilter("ignore")
        coords = _compute_pixel_in(
            cropped_wcs, patch_wcs, patch_shape_hw, window, timings=timings
        )
    _t_clip0 = time.perf_counter() if timings is not None else 0.0
    coords = _clip_coords(src_shape_hw, coords)
    if timings is not None:
        _t_clip1 = time.perf_counter()
        timings["coords_clip_s"] = _t_clip1 - _t_clip0
    reset = np.zeros(coords.shape[1], dtype=bool)
    for i in range(coords.shape[0]):
        reset |= coords[i] < -0.5
        reset |= coords[i] > src_shape_hw[i] - 0.5
    if timings is not None:
        timings["reset_mask_s"] = time.perf_counter() - _t_clip1
    _coord_reuse_offer(
        cropped_wcs, patch_wcs, patch_shape_hw, src_shape_hw, window, frame_ref,
        coords, reset,
    )
    return coords, reset


def geometric_support_mask(
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    src_shape_hw: tuple[int, int],
    window=None,
    timings: dict | None = None,
    frame_ref=None,
) -> np.ndarray:
    """Counts-only geometric support mask for a FINITE source (H1b).

    Reuses :func:`geometric_coords` (the exact fast-path coordinate/clip/reset
    stage) and interpolates a float64 ONES plane with the SAME scipy constants
    (``order=1, mode="constant", cval=NaN``). For a finite source the NaN set of
    ``map_coordinates`` is determined by the coordinates and the source shape,
    not by the values, so this mask reproduces the fast path's ``geom`` exactly
    while avoiding the 3-channel float64 source, the RGB output and the
    canonical prepare. The CALLER owns the finite-source/plain-TAN/structural
    domain gates; this helper performs no such gate and never decodes.

    NOT used by :func:`reproject_cropped_fast` (the RGB path still interpolates
    its three channels; calling this helper there would add a fourth map).
    """
    y0, y1, x0, x1 = _window_rect(patch_shape_hw, window)
    out_shape = (y1 - y0, x1 - x0)
    _t_coords0 = time.perf_counter() if timings is not None else 0.0
    coords, reset = geometric_coords(
        cropped_wcs, patch_wcs, patch_shape_hw, src_shape_hw, window,
        timings=timings, frame_ref=frame_ref,
    )
    if timings is not None:
        # Same outer total + derived signed residual convention as
        # ``reproject_cropped_fast`` (this route has no product timing dict).
        _wcs_coords_s = time.perf_counter() - _t_coords0
        _child_sum = sum(float(timings.get(k) or 0.0) for k in (
            "grid_build_s", "pixel_transform_s", "coords_pack_s",
            "coords_clip_s", "reset_mask_s",
        ))
        timings["wcs_coords_s"] = _wcs_coords_s
        timings["residual_s"] = _wcs_coords_s - _child_sum
    _t_ones0 = time.perf_counter() if timings is not None else 0.0
    ones = np.ones((int(src_shape_hw[0]), int(src_shape_hw[1])), dtype=np.float64)
    if timings is not None:
        _t_ones1 = time.perf_counter()
        timings["ones_alloc_s"] = _t_ones1 - _t_ones0
    values = _scipy_map_coordinates(
        ones, coords, order=1, mode="constant", cval=np.nan
    )
    if timings is not None:
        _t_map1 = time.perf_counter()
        timings["ones_map_s"] = _t_map1 - _t_ones1
    values[reset] = np.nan
    mask = ~np.isnan(values.reshape(out_shape))
    if timings is not None:
        timings["ones_mask_s"] = time.perf_counter() - _t_map1
    return mask


def fast_path_eligible(cropped_wcs: WCS, patch_wcs: WCS) -> bool:
    """True when the bit-exact fast path may be used for this WCS pair.

    Same gate as :func:`reproject_cropped` (forced-fallback switch + plain
    undistorted TAN on BOTH sides). ZM-PHOTO-2B (M2) reuses it so an experimental
    GPU interpolation can never widen the supported geometry domain.
    """
    try:
        return (
            not _REPROJECT_FORCE_FALLBACK
            and _plain_tan_wcs(cropped_wcs)
            and _plain_tan_wcs(patch_wcs)
        )
    except Exception:  # noqa: BLE001 - a gate error must never enable the path
        return False


def reproject_cropped_fast(
    cropped_chw: np.ndarray,
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    window=None,
    map_fn=None,
    timings: dict | None = None,
    map_stack_fn=None,
    frame_ref=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast bilinear reprojection (bit-exact to ``reproject_interp`` on plain TAN).

    Returns ``(h_w_c_rgb_float32, geometric_support_bool)`` with the EXACT same
    semantics as :func:`reproject_cropped`.  Raises on any unexpected error so
    the caller can fall back (this function never swallows an exception).

    ``map_fn`` (ZM-PHOTO-2B M2, default ``None``) is an OPTIONAL drop-in for the
    scipy ``map_coordinates`` call: an experimental GPU adapter must implement the
    same signature/semantics (float64 input/coords/output, order=1,
    mode="constant", cval=NaN). The rest of the function — coords, reset, channel-0
    geom, float32 cast, invalid masking — stays the product's own code, so the
    adapter can only replace the interpolation itself.

    ``timings`` (ZM-PHOTO-GPU-PROFILING-P3, default ``None``) is an OPTIONAL
    out-parameter filled IN PLACE with HOST ``time.perf_counter`` durations of
    this call's sub-phases::

        src_f64_s     ascontiguousarray(CHW -> float64) + window validation
        wcs_coords_s  geometric_coords (pixel_to_pixel + clip + reset mask)
        grid_build_s  the output meshgrid (arange + meshgrid), ZM-PHOTO-WCS-P0
        pixel_transform_s  the EXACT astropy ``pixel_to_pixel`` call only
        coords_pack_s      ``np.stack`` of the (2, N) coordinate array
        coords_clip_s      ``_clip_coords`` border clamp (a copy + 2 masks)
        reset_mask_s       the reset/valid-band bool mask
        residual_s         DERIVED signed remainder
                           ``wcs_coords_s - (the five children above)``; a
                           small value is call/timing overhead, never a claim
                           that the split covered the interval if it did not
        map_s         the per-channel interpolation CALLS only (summed); with a
                      ``map_stack_fn`` seam each per-plane adapter call (the
                      ``next`` that stages/waits/copies one channel) is timed
        post_s        reset-NaN / reshape / channel-0 footprint / float32 cast /
                      final invalid mask (summed)
        total_s       the whole call
        channels      number of interpolated channels
        map_impl      "scipy" | "gpu_client" | "custom_map_fn"
        clock         "host_perf_counter"

    For a GPU ``map_fn`` ``map_s`` is NOT kernel time: it contains worker
    staging, IPC submit, the wait and the result copy. ``timings=None`` reads no
    clock at all, so the default path is work-identical. No value below is
    altered by the instrumentation: every timer is a pure observation.

    ``map_stack_fn`` (ZM-PHOTO-GPU-COORDS-ONCE-P5, default ``None``) is a SECOND,
    ADDITIVE seam used ONLY by the experimental GPU adapter: it is called ONCE
    per pair with ``(src, coords, order=1, mode="constant", cval=np.nan)`` and
    must return an ITERATOR that yields exactly ``C`` FRESH one-dimensional
    float64 planes (``(n_out,)`` each), plane ``ch`` being bit-identical to
    ``map_fn(src[ch], coords, ...)``. Each yielded array is owned by this
    function and MAY BE MUTATED in place (the reset-NaN write below does exactly
    that), so an adapter must never hand back a buffer it still owns.

    The planes are consumed ONE AT A TIME and this loop drops its reference
    before asking for the next one, so the worker never holds more than ONE
    float64 plane (``8*A``, the priced ``staging_bytes``) instead of a
    ``(C, n_out)`` stack (``C*8*A``). The iterator is ALWAYS closed in a
    ``finally``: an early exit (error in the per-channel product work, a short
    adapter) must let the adapter release or quarantine whatever it holds.

    Every other step stays the product's own code: reset-NaN, reshape, channel-0
    footprint/geom, the float32 cast and the final invalid mask are applied per
    channel exactly as on the ``map_fn`` path. When both seams are given, the
    iterator wins; ``map_stack_fn=None`` makes this function byte-identical to
    the historical one.
    """
    _prof = timings is not None
    _t_call0 = time.perf_counter() if _prof else 0.0
    c = cropped_chw.shape[0]
    y0, y1, x0, x1 = _window_rect(patch_shape_hw, window)
    h, w = y1 - y0, x1 - x0
    # Contiguous float64 planes.  Bit-exactness requires float64: ``reproject``
    # interpolates into a float64 output array, and the float32->float64 upcast
    # is lossless, so feeding float64 to ``map_coordinates`` reproduces it.
    src = np.ascontiguousarray(cropped_chw, dtype=np.float64)  # (C, H_in, W_in)
    _t_src = time.perf_counter() if _prof else 0.0
    coords, reset = geometric_coords(
        cropped_wcs, patch_wcs, patch_shape_hw, src.shape[1:], window,
        timings=timings, frame_ref=frame_ref,
    )
    _t_coords = time.perf_counter() if _prof else 0.0

    out = np.empty((h, w, c), dtype=np.float32)
    geom: np.ndarray | None = None
    _map = _scipy_map_coordinates if map_fn is None else map_fn
    _map_s = 0.0
    _post_s = 0.0
    planes = None
    n_out = int(coords.shape[1])
    if map_stack_fn is not None:
        # ONE adapter call for the whole pair (the GPU adapter uploads the coords
        # once and then serves one plane per channel). The generator body starts
        # on the first ``next`` below, so its cost is timed there.
        planes = map_stack_fn(src, coords, order=1, mode="constant", cval=np.nan)
        if not hasattr(planes, "__next__"):
            raise ValueError("map_stack_fn must return an iterator of planes")
    try:
        for ch in range(c):
            if planes is None:
                _tm = time.perf_counter() if _prof else 0.0
                values = _map(
                    src[ch], coords, order=1, mode="constant", cval=np.nan
                )
                if _prof:
                    _tm1 = time.perf_counter()
                    _map_s += _tm1 - _tm
            else:
                _tm = time.perf_counter() if _prof else 0.0
                try:
                    values = next(planes)
                except StopIteration:
                    raise ValueError(
                        "map_stack_fn yielded too few planes"
                    ) from None
                if _prof:
                    _tm1 = time.perf_counter()
                    _map_s += _tm1 - _tm
                # Contract: a FRESH 1-D float64 plane we may mutate in place.
                if not isinstance(values, np.ndarray) or values.dtype != np.float64:
                    raise ValueError("map_stack_fn must yield float64 ndarrays")
                if values.shape != (n_out,):
                    raise ValueError("map_stack_fn yielded the wrong shape")
            values[reset] = np.nan
            values = values.reshape(h, w)
            if ch == 0:
                footprint = (~np.isnan(values)).astype(float)
                geom = footprint > 0.0
            out[..., ch] = np.asarray(values, dtype=np.float32)
            if _prof:
                _post_s += time.perf_counter() - _tm1
            if planes is not None:
                # Drop BOTH references to this plane (the reshaped view here, the
                # adapter's own in its resume path) BEFORE the next plane is
                # allocated: that is what keeps the worker's live float64 plane
                # count at ONE and the priced staging_bytes honest.
                del values
    finally:
        if planes is not None:
            _close = getattr(planes, "close", None)
            if callable(_close):
                try:
                    _close()
                except BaseException:  # noqa: BLE001 - never mask the real error
                    pass
    out[~geom] = _INVALID
    if _prof:
        _t_end = time.perf_counter()
        # ZM-PHOTO-WCS-P0: signed reconciliation of the ``wcs_coords_s`` total
        # against its measured children. ``residual_s`` is DERIVED (the outer
        # interval minus the children), never separately measured: a small
        # signed value is call/timing overhead, and a large or negative value
        # means the split did not cover the interval (a consumer must not
        # pretend it did).
        _wcs_children = (
            "grid_build_s", "pixel_transform_s", "coords_pack_s",
            "coords_clip_s", "reset_mask_s",
        )
        _wcs_coords_s = _t_coords - _t_src
        _wcs_child_sum = sum(
            float(timings.get(k) or 0.0) for k in _wcs_children
        )
        timings.update({
            "src_f64_s": _t_src - _t_call0,
            "wcs_coords_s": _wcs_coords_s,
            "residual_s": _wcs_coords_s - _wcs_child_sum,
            "map_s": _map_s,
            # per-channel post work + the final invalid mask
            "post_s": (_t_end - _t_coords) - _map_s,
            "total_s": _t_end - _t_call0,
            "channels": int(c),
            # "gpu_client" only for the shared-slot adapter (a BOUND method
            # whose owner exposes pop_call_stats); anything else is a custom
            # drop-in, never mislabelled as the product GPU path.
            "map_impl": (
                "scipy" if map_fn is None
                else "gpu_client"
                if hasattr(getattr(map_fn, "__self__", None), "pop_call_stats")
                else "custom_map_fn"
            ) if map_stack_fn is None else (
                "gpu_client"
                if hasattr(getattr(map_stack_fn, "__self__", None),
                           "pop_call_stats")
                else "custom_map_fn"
            ),
            "clock": "host_perf_counter",
        })
    return out, geom


@dataclass
class SectionReadRecord:
    """Instrumentation record proving locality of a prepared-source read."""

    path: str
    source_bounds: SourceBounds
    axis_layout: str
    channel_slice: tuple[int, int, int]
    n_pixels_read: int
    full_frame_pixels: int


class SectionReadTracker:
    """Records every section read so tests can prove no full-frame ``.data`` read."""

    def __init__(self) -> None:
        self.records: list[SectionReadRecord] = []

    def add(self, record: SectionReadRecord) -> None:
        self.records.append(record)


def _read_section_chw(
    path: str,
    bounds: SourceBounds,
    *,
    tracker: SectionReadTracker | None = None,
) -> np.ndarray:
    """Read a ``(C, H, W)`` section from a prepared RGB FITS (no full ``.data``).

    Uses ``hdu.section`` (lazy partial read, memmap-backed) with the channel
    axis explicit. Never calls ``hdu.data``.
    """
    with fits.open(path, memmap=True, do_not_scale_image_data=False) as hdul:
        hdu = hdul[0]
        # section indexing follows the in-memory (C, H, W) order.
        section = hdu.section[:, bounds.y0 : bounds.y1, bounds.x0 : bounds.x1]
        arr = np.ascontiguousarray(np.asarray(section, dtype=np.float32))
    if tracker is not None:
        full = int(np.prod(hdu.shape)) if hdu.shape else 0
        tracker.add(
            SectionReadRecord(
                path=path,
                source_bounds=bounds,
                axis_layout="CHW",
                channel_slice=(0, 3, 1),
                n_pixels_read=int(arr.size),
                full_frame_pixels=full,
            )
        )
    return arr


def slice_wcs(wcs_2d: WCS, bounds: SourceBounds) -> WCS:
    """Exact SIP-aware crop via ``WCS.slice``.

    ``WCS.slice`` produces the exact cropped WCS for BOTH plain TAN and
    SIP-distorted WCS (it propagates the SIP coefficients correctly). For a
    plain TAN WCS the result is IDENTICAL to the previous manual CRPIX shift
    (verified by the R10 regression test); for a SIP WCS the manual shift was
    INVALID (it ignored the distortion polynomial's reference frame), so this
    is the required correction. The cropped array's pixel ``(x,y)`` corresponds
    to source pixel ``(x + bounds.x0, y + bounds.y0)``.
    """
    sliced = wcs_2d.slice(
        (slice(bounds.x0, bounds.x1), slice(bounds.y0, bounds.y1)),
        numpy_order=False,
    )
    sliced.array_shape = (bounds.height, bounds.width)
    return sliced


def reproject_cropped(
    cropped_chw: np.ndarray,
    cropped_wcs: WCS,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
    *,
    window=None,
    emit=None,
    timings: dict | None = None,
    map_stack_fn=None,
    frame_ref=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproject a cropped ``(C,H,W)`` source to the exact patch shape.

    Returns ``(h_w_c_rgb, geometric_support)`` where ``geometric_support`` is a
    2-D bool map of the explicit reprojected geometric source domain
    (``footprint > 0``), independent of brightness. The RGB is HWC float32 with
    NaN outside the geometric support domain.

    ZM-ZEGRID-R21: uses the bit-exact fast path (:func:`reproject_cropped_fast`)
    for plain undistorted TAN WCS, and falls back to ``reproject_interp`` (the
    pre-R21 path) for SIP/distorted/non-TAN WCS or on any fast-path error. The
    path actually used is recorded in the process-local
    :func:`get_reproject_path_stats` accumulator and any fallback is surfaced
    loudly (log + ``emit`` WARN, once per process).

    ``window`` (ZM-M33 lot 1) restricts the OUTPUT to the half-open patch
    sub-window ``(y0, y1, x0, x1)``; ``None`` keeps the historical full patch.
    The window is a subset of the same output grid, so the returned pixels are
    bit-identical to slicing the full-patch result.

    ``timings`` (ZM-PHOTO-GPU-PROFILING-P3, default ``None``) is forwarded to
    :func:`reproject_cropped_fast`. On the ``reproject_interp`` fallback the dict
    is left EMPTY on purpose (that path has no sub-phase marks), so a consumer
    must treat missing keys as "unavailable", never as zero. Purely
    observational: no value changes.

    ``map_stack_fn`` (ZM-PHOTO-GPU-COORDS-ONCE-P5, default ``None``) is forwarded
    to :func:`reproject_cropped_fast` ONLY on the fast branch, so a pair lease can
    interpolate all channels under one coordinates transfer. On the
    ``reproject_interp`` fallback it is ignored (that path is the historical
    science and never takes an adapter).
    """
    c = cropped_chw.shape[0]
    y0, y1, x0, x1 = _window_rect(patch_shape_hw, window)
    out_shape = (y1 - y0, x1 - x0)
    eligible = fast_path_eligible(cropped_wcs, patch_wcs)
    fallback_reason: str | None = None

    if eligible:
        t0 = time.perf_counter()
        try:
            out, geom = reproject_cropped_fast(
                cropped_chw, cropped_wcs, patch_wcs, patch_shape_hw, window,
                timings=timings, map_stack_fn=map_stack_fn,
                frame_ref=frame_ref,
            )
            _REPROJECT_STATS.record_fast(time.perf_counter() - t0)
            return out, geom
        except Exception as exc:  # noqa: BLE001 - fast path failure must fall back
            fallback_reason = f"{type(exc).__name__}: {exc}"
            # ZM-PHOTO-WCS-P0: a fast-path failure leaves PARTIAL stage marks
            # (it may die inside ``pixel_to_pixel``). The fallback has no
            # sub-phase marks, so a consumer must see "unavailable", never a
            # half-filled block or a forged zero.
            if timings is not None:
                timings.clear()
            _warn_fallback(emit, f"fast reprojection failed ({fallback_reason})")
    elif _REPROJECT_FORCE_FALLBACK:
        fallback_reason = _FALLBACK_REASON_FORCED
    else:
        fallback_reason = _FALLBACK_REASON_NON_TAN

    # Fallback path — the pre-R21 implementation, unchanged science.
    out = np.empty((out_shape[0], out_shape[1], c), dtype=np.float32)
    support: np.ndarray | None = None
    out_wcs = (
        patch_wcs if window is None
        else _window_output_wcs(patch_wcs, patch_shape_hw, window)
    )
    t0 = time.perf_counter()
    for ch in range(c):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr, footprint = reproject_interp(
                (cropped_chw[ch], cropped_wcs),
                output_projection=out_wcs,
                shape_out=out_shape,
                order=REPROJECT_ORDER,
                return_footprint=True,
            )
        out[..., ch] = np.asarray(arr, dtype=np.float32)
        if support is None:
            support = np.asarray(footprint, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)
    geom = support > 0.0
    out[~geom] = _INVALID
    _REPROJECT_STATS.record_fallback(time.perf_counter() - t0, fallback_reason)
    return out, geom


@dataclass
class AlignedContributor:
    """One patch contributor: aligned RGB + explicit geometric support."""

    frame_id: str
    rgb: np.ndarray  # HWC float32, patch shape
    geometric_support: np.ndarray  # bool (H, W)
    crop: SourceCropPlan | None


def build_patch_contributors(
    frames: Sequence[FrameDescriptor],
    prepared_paths: dict[str, str],
    canvas: GlobalCanvas,
    patch: ProcessingPatch,
    crop_plans: dict[str, SourceCropPlan],
    *,
    tracker: SectionReadTracker | None = None,
) -> list[AlignedContributor]:
    """Read sections and reproject every patch contributor in stable order.

    ``frames`` must already be sorted by FrameId. ``prepared_paths`` maps a
    frame's logical path to its prepared RGB FITS path. ``crop_plans`` maps a
    frame's logical path to its precomputed :class:`SourceCropPlan`.
    """
    patch_wcs = patch.patch_wcs()
    contributors: list[AlignedContributor] = []
    # Stable sorted FrameId order — determinism regardless of input list order.
    for f in sorted(frames, key=lambda f: f.frame_id):
        key = f.frame_id.logical_path
        plan = crop_plans.get(key)
        if plan is None:
            continue
        prep = prepared_paths.get(key)
        if prep is None:
            raise ValueError(f"no prepared RGB for {key}")
        cropped = _read_section_chw(prep, plan.source_bounds, tracker=tracker)
        cropped_wcs = slice_wcs(f.wcs(), plan.source_bounds)
        rgb, geom = reproject_cropped(
            cropped, cropped_wcs, patch_wcs, patch.patch_shape_hw
        )
        contributors.append(
            AlignedContributor(frame_id=key, rgb=rgb, geometric_support=geom, crop=plan)
        )
    return contributors


def reproject_full_source(
    frame: FrameDescriptor,
    prepared_path: str,
    patch_wcs: WCS,
    patch_shape_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Full-source reprojection onto the same patch (oracle reference).

    Reads the FULL prepared RGB (CHW) and reprojects. Used only by the oracle
    test to prove the local crop covers every requested valid target pixel.
    """
    with fits.open(prepared_path, memmap=True) as hdul:
        hdu = hdul[0]
        full = np.ascontiguousarray(np.asarray(hdu.section[:], dtype=np.float32))
    wcs_2d = frame.wcs()
    c = full.shape[0]
    out = np.empty((patch_shape_hw[0], patch_shape_hw[1], c), dtype=np.float32)
    support = None
    for ch in range(c):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arr, footprint = reproject_interp(
                (full[ch], wcs_2d),
                output_projection=patch_wcs,
                shape_out=patch_shape_hw,
                order=REPROJECT_ORDER,
                return_footprint=True,
            )
        out[..., ch] = np.asarray(arr, dtype=np.float32)
        if support is None:
            support = np.asarray(footprint, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)
    geom = support > 0.0
    out[~geom] = _INVALID
    return out, geom
