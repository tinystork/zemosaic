"""ZM-550-M3a — bounded streaming photometric provider + FITS/WCS adapter.

Pass-1 (photometric plan construction) is currently solved by
:mod:`zemosaic.core.zegrid.photometric_graph_solver` (``global_graph``) and
:mod:`zemosaic.core.zegrid.photometric_hybrid_solver` (``hybrid_two_pass``) over
a sequence of :class:`AlignedFrameCrop` objects that each hold ``f.data`` in RAM.
On M106 (71 FITS) and a fortiori M45 (6833 FITS) keeping ``N`` float32 planes in
RAM at once is forbidden (``O(N x footprint)`` -> OOM).

This module provides the bounded, on-demand path:

* :func:`solve_provider_photometric_plan` — the generic entry point. It takes a
  *provider* exposing ``frame_ids`` / ``bboxes`` / ``read_crop`` (and optionally
  ``source_shapes_hw``) and drives the SAME solvers through their private
  ``_stream`` hook, so the produced :class:`PhotometricPlan` is bit-identical to
  the in-memory oracle while never holding more than ``O(1)`` decoded planes at
  a time.
* :class:`FitsWcsPhotometricProvider` — a provider that decodes a
  :class:`~zemosaic.core.zegrid.geometry.FrameDescriptor` once per read and
  reprojects it onto the requested canvas bbox via
  :func:`zemosaic.core.zegrid.execution.reproject_cropped`.
* :func:`build_fits_photometric_plan` — the FITS/WCS convenience wrapper.

The provider contract (frozen for M3a):

* ``provider.frame_ids`` — stable sequence of unique non-empty ``str``.
* ``provider.bboxes`` — stable sequence of ``(y0, y1, x0, x1)`` half-open canvas
  bboxes, same order as ``frame_ids``.
* ``provider.read_crop(index, bbox) -> (data_hwc_float32, valid_bool_2d)`` where
  ``bbox`` is a half-open canvas bbox fully contained in the frame's footprint,
  ``data`` is ``(H, W, 3)`` float32 with ``NaN`` outside ``valid``, and ``valid``
  is the raw ``(H, W)`` bool support mask.

Memory model (conservative, explicit — NOT a universal RSS promise): the peak is
bounded by ``O(1)`` decoded planes (Step A one frame at a time, Step C one pair
at a time) plus the compact per-frame photometric masks and the optional bounded
LRU read cache (at most 4 entries, cached only for Step C). Step A reads go
through ``_stream.read_frame`` and are never cached; Step C reads go through
``_stream.read_crop`` and are the only ones eligible for the cache. A
conservative preflight raises ``MemoryError`` before any read when the estimated
peak exceeds ``ram_budget_bytes``. Exact ``FitsWcsPhotometricProvider``
instances use the L9 serial planning budget (:func:`estimate_serial_budget`)
with their authoritative source shapes, strategy and effective mesh; generic
providers, including subclasses of the FITS provider, keep the conservative
quadratic ``_estimate_peak_bytes`` preflight. The FITS boundary matches the
exact-type guards used by the direct and reused pair pools.
"""

from __future__ import annotations

import contextlib
import copy
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from astropy.wcs import WCS

from zemosaic.core.zegrid import execution as zxe
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric as zph
from zemosaic.core.zegrid.photometric_progress import (
    Pass1IoMetrics,
    Pass1Progress,
)
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    _validate_int_pair,
    solve_hybrid_two_pass_photometric_plan,
)
from zemosaic.core.zegrid.photometric_plan import PhotometricPlan
from zemosaic.core.zegrid.photometric_serial_budget import (
    estimate_serial_budget,
)

__all__ = [
    "solve_provider_photometric_plan",
    "FitsWcsPhotometricProvider",
    "build_fits_photometric_plan",
    "SyntheticFrameProvider",
    "ProjectionReuseRequest",
]

# ---------------------------------------------------------------------------
# Conservative per-pixel byte factors for the preflight (documented upper bounds,
# not a universal RSS promise). Each factor is a deliberate over-estimate of the
# transient float32/float64/bool workspace the solvers allocate per pixel.
# ---------------------------------------------------------------------------

# Per-source-pixel decode + conversion factor (>= 64 B/px): decoded float32 RGB
# (12) + raw valid bool (1) + conversion/contiguous copies + transient luminance
# / high-pass float64 planes. Deliberately a documented upper bound, not a
# universal RSS promise.
_DECODE_BYTES_PER_SOURCE_PX = 64

# Per-bbox-pixel temporary budget (>= 512 B/px): reprojection workspace,
# sigma-clipped statistics, pair crops, masks and float64 conversions.
_REPROJECT_BYTES_PER_BBOX_PX = 512

# Candidate/edge Python structures (quadratic in the worst case): object
# headers, tuple slots, candidate list entries and per-edge dict entries.
_CANDIDATE_STRUCT_BYTES_PER_PAIR = 4096
_EDGE_STRUCT_BYTES_PER_FRAME = 8192

# Dense solver matrices (nf <= 512): eye/solve columns, LU working set and
# per-component dense covariance temporaries.
_DENSE_MATRIX_BYTES_PER_ENTRY = 24

# Hybrid sky zone mesh per-zone structures (lists/dicts per zone and per frame).
_ZONE_FIXED_BYTES = 256
_ZONE_BYTES_PER_FRAME = 128

# Maximum output pixels reprojected in one shot during parallel prefill.
# Above this, _reproject_prefill tiles the output deterministically so the
# reprojection workspace stays bounded while keeping every output pixel
# bit-identical to the full-shot computation.
# Defined in photometric_projection_admission and re-imported below to link
# execution and budget mechanically without import cycle.
from zemosaic.core.zegrid.photometric_projection_admission import (
    _PREFILL_CHUNK_PX,
)


def _reproject_prefill(
    chw,
    source_wcs,
    patch_wcs,
    patch_shape_hw,
    *,
    max_pixels=_PREFILL_CHUNK_PX,
):
    """Reproject (C,H,W) source to patch shape with bounded workspace.

    When H*W <= max_pixels, delegates to zxe.reproject_cropped unchanged.
    Otherwise allocates one HWC float32 output and one HxW bool mask, tiles
    the output into deterministic half-open rectangles
    (dx=min(W,max_pixels), dy=max(1,max_pixels//dx)), loops y then x bounded
    by H/W, and calls zxe.reproject_cropped with window=(y0,y1,x0,x1) for
    each tile, copying each result into the corresponding output slice.

    Same WCS and total shape are passed for every tile; no WCS or math is
    rewritten. Errors propagate unchanged; no retry.
    """
    h, w = int(patch_shape_hw[0]), int(patch_shape_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(
            f"patch_shape_hw must be positive, got {patch_shape_hw!r}"
        )
    if h * w <= max_pixels:
        return zxe.reproject_cropped(
            chw, source_wcs, patch_wcs, patch_shape_hw,
        )
    dx = min(w, max_pixels)
    dy = max(1, max_pixels // dx)
    out = np.empty((h, w, chw.shape[0]), dtype=np.float32)
    geom = np.zeros((h, w), dtype=np.bool_)
    # Pre-convert once to contiguous float64 when the plain-TAN fast path is
    # eligible so reproject_cropped_fast's ascontiguousarray(..., float64) is a
    # zero-copy no-op across all tiles instead of repeating per tile.
    chw_src = chw
    try:
        if (
            zxe.fast_path_eligible(source_wcs, patch_wcs)
            and not zxe._REPROJECT_FORCE_FALLBACK
        ):
            chw_src = np.ascontiguousarray(chw, dtype=np.float64)
        y0 = 0
        while y0 < h:
            y1 = min(y0 + dy, h)
            x0 = 0
            while x0 < w:
                x1 = min(x0 + dx, w)
                sub_rgb, sub_geom = zxe.reproject_cropped(
                    chw_src, source_wcs, patch_wcs, patch_shape_hw,
                    window=(y0, y1, x0, x1),
                )
                out[y0:y1, x0:x1, :] = sub_rgb
                geom[y0:y1, x0:x1] = sub_geom
                del sub_rgb, sub_geom
                x0 = x1
            y0 = y1
    finally:
        chw_src = None
    return out, geom


@dataclass(frozen=True)
class _StreamFrameDescriptor:
    """Minimal frame descriptor (identity + bbox only, no pixels)."""

    frame_id: str
    bbox: tuple[int, int, int, int]


def _validate_budget(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a plain int, got {value!r}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _validate_bbox(bbox) -> tuple[int, int, int, int]:
    if (not isinstance(bbox, (tuple, list)) or len(bbox) != 4
            or any(isinstance(v, bool) for v in bbox)
            or any(not isinstance(v, (int, np.integer)) for v in bbox)):
        raise ValueError(f"bbox must be a 4-tuple of plain ints, got {bbox!r}")
    y0, y1, x0, x1 = (int(v) for v in bbox)
    if not (y1 > y0 and x1 > x0):
        raise ValueError(f"bbox {bbox!r} must satisfy y1 > y0 and x1 > x0")
    return (y0, y1, x0, x1)


@dataclass(frozen=True)
class ProjectionReuseRequest:
    """Frozen opt-in request for the validated M3d7 projection cache + pool.

    ``root`` is an existing directory holding the ephemeral projection store.
    ``max_bytes`` is the positive plain-int hard disk budget for staged planes
    (projected planes, no pixel allocation at admission). ``reserve_bytes`` are
    spare bytes kept free beside every staged entry. ``legacy_worker_limit`` is
    the strictly positive plain-int worker ceiling for cached pair admission.
    A limit of one selects serial execution for cached pairs.
    ``on_status`` is an optional callable receiving plain-dict status reports
    (counters only, never path data).
    ``prefill`` (strict ``bool``, default ``False``) opts into one explicit J5
    prefill attempt through the private M3d7 batch dispatch before any read.
    """

    root: object
    max_bytes: object
    reserve_bytes: object
    legacy_worker_limit: object
    on_status: object = None
    prefill: bool = False

    def __post_init__(self) -> None:
        root = self.root
        if not isinstance(root, (str, os.PathLike)):
            raise ValueError(f"root must be a path, got {root!r}")
        if not os.fspath(root):
            raise ValueError("root must be a non-empty path")
        max_bytes = self.max_bytes
        if isinstance(max_bytes, bool) or not isinstance(
            max_bytes, (int, np.integer)
        ):
            raise ValueError(
                f"max_bytes must be a positive plain int, got {max_bytes!r}"
            )
        max_bytes = int(max_bytes)
        if max_bytes <= 0:
            raise ValueError(
                f"max_bytes must be a positive plain int, got {max_bytes!r}"
            )
        reserve_bytes = self.reserve_bytes
        if isinstance(reserve_bytes, bool) or not isinstance(
            reserve_bytes, (int, np.integer)
        ):
            raise ValueError(
                f"reserve_bytes must be a plain int, got {reserve_bytes!r}"
            )
        reserve_bytes = int(reserve_bytes)
        if reserve_bytes < 0:
            raise ValueError(
                f"reserve_bytes must be >= 0, got {reserve_bytes!r}"
            )
        legacy_worker_limit = self.legacy_worker_limit
        if type(legacy_worker_limit) is not int or legacy_worker_limit <= 0:
            raise ValueError(
                f"legacy_worker_limit must be a positive plain int, got "
                f"{legacy_worker_limit!r}"
            )
        on_status = self.on_status
        if on_status is not None and not callable(on_status):
            raise TypeError(
                f"on_status must be callable or None, got {on_status!r}"
            )
        prefill = self.prefill
        if type(prefill) is not bool:
            raise ValueError(
                f"prefill must be a bool, got {prefill!r}"
            )
        object.__setattr__(self, "root", os.fspath(root))
        object.__setattr__(self, "max_bytes", max_bytes)
        object.__setattr__(self, "reserve_bytes", reserve_bytes)
        object.__setattr__(self, "legacy_worker_limit", legacy_worker_limit)


def _estimate_peak_bytes(
    n: int,
    bboxes: Sequence[tuple[int, int, int, int]],
    source_shapes_hw: Sequence[tuple[int, int]],
    cache_bytes: int,
    *,
    strategy: str,
    solver_kwargs: dict,
) -> int:
    """Conservative upper bound of the solver's transient peak (bytes).

    This is the generic provider preflight for providers without confirmed
    FITS provenance. ``FitsWcsPhotometricProvider`` is admitted through the
    L9 serial planning budget (:func:`estimate_serial_budget`) instead; this
    quadratic candidate/edge model is deliberately not used for it.

    Terms (all documented upper bounds, never a universal RSS promise):

    * Source decode / conversion: ``max_source_px * 64`` B/px (decoded float32
      RGB, masks, conversion and luminance/high-pass workspaces).
    * Per-bbox temporary reprojection / statistics / pairs:
      ``max_bbox_px * 512`` B/px.
    * Masks: the compact per-frame ``phot_valid`` bool masks kept across A/B/C
      (``sum(area)`` bytes, 1 byte/px).
    * Candidates/edges and solver structures: ``4096*n^2 + 8192*n`` bytes.
    * Dense solver matrices for small components (``nf <= 512``):
      ``24 * nf^2`` bytes.
    * Hybrid sky zones (``hybrid_two_pass`` only): ``n_zones * (256 + 128*n)``
      with ``n_zones = ceil(H/zone_step) * ceil(W/zone_step)`` using the
      effective ``sky_shape_hw`` (or the bbox union) and effective
      ``zone_step_px``.
    * Cache: the optional bounded LRU read cache (``cache_bytes``).
    """
    areas = [(y1 - y0) * (x1 - x0) for (y0, y1, x0, x1) in bboxes]
    max_bbox_px = max(areas) if areas else 0
    total_area = sum(areas)
    max_source_px = max(int(h) * int(w) for (h, w) in source_shapes_hw)
    decode = max_source_px * _DECODE_BYTES_PER_SOURCE_PX
    reproject = max_bbox_px * _REPROJECT_BYTES_PER_BBOX_PX
    masks = total_area
    candidates = n * n * _CANDIDATE_STRUCT_BYTES_PER_PAIR + n * _EDGE_STRUCT_BYTES_PER_FRAME
    nf = min(max(n - 1, 0), 512)
    dense = nf * nf * _DENSE_MATRIX_BYTES_PER_ENTRY
    zones = 0
    if strategy == "hybrid_two_pass":
        try:
            zone_step = int(solver_kwargs.get("zone_step_px", 48))
        except (TypeError, ValueError):
            zone_step = 48
        if isinstance(solver_kwargs.get("zone_step_px", 48), bool) or zone_step <= 0:
            zone_step = 48
        sky_shape = solver_kwargs.get("sky_shape_hw")
        if sky_shape is not None:
            try:
                H_sky, W_sky = int(sky_shape[0]), int(sky_shape[1])
            except (TypeError, ValueError, IndexError):
                H_sky = W_sky = 0
        else:
            sky_origin = solver_kwargs.get("sky_origin_yx")
            if sky_origin is None:
                oy0 = min(b[0] for b in bboxes)
                ox0 = min(b[2] for b in bboxes)
            else:
                oy0, ox0 = _validate_int_pair(
                    sky_origin, "sky_origin_yx", positive=False,
                )
            H_sky = max(b[1] for b in bboxes) - oy0
            W_sky = max(b[3] for b in bboxes) - ox0
        if H_sky > 0 and W_sky > 0 and zone_step > 0:
            n_zr = (H_sky + zone_step - 1) // zone_step
            n_zc = (W_sky + zone_step - 1) // zone_step
            zones = n_zr * n_zc * (_ZONE_FIXED_BYTES + _ZONE_BYTES_PER_FRAME * n)
    return decode + reproject + masks + candidates + dense + zones + cache_bytes


def _validate_source_shapes_hw(source_shapes, n: int) -> list[tuple[int, int]]:
    """Validate a provider's per-frame source shapes as plain positive ints."""
    if len(source_shapes) != n:
        raise ValueError(
            f"provider.source_shapes_hw must have {n} entries, got "
            f"{len(source_shapes)}"
        )
    validated = []
    for shape in source_shapes:
        if (not isinstance(shape, (tuple, list)) or len(shape) != 2
                or any(isinstance(v, bool) for v in shape)
                or any(not isinstance(v, (int, np.integer)) for v in shape)):
            raise ValueError(
                f"provider.source_shapes_hw entries must be 2-tuples of "
                f"plain ints, got {shape!r}"
            )
        h, w = int(shape[0]), int(shape[1])
        if h <= 0 or w <= 0:
            raise ValueError(
                f"provider.source_shapes_hw entries must be positive, got "
                f"{shape!r}"
            )
        validated.append((h, w))
    return validated


def _fits_source_shapes_hw(provider, n: int) -> list[tuple[int, int]]:
    """Return authoritative FITS source shapes from the descriptor shape_hw.

    Missing, invalid or descriptor-inconsistent original shapes are refused;
    FITS plans never substitute the projected bbox for the source shape.
    The outer container must already be a concrete list or tuple: mappings
    (including tuple-keyed mappings), generators, iterators, ndarrays,
    strings, bytes and scalars are rejected without conversion or iteration.
    """
    raw_shapes = getattr(provider, "source_shapes_hw", None)
    if raw_shapes is None:
        raise ValueError(
            "FITS provider source_shapes_hw is missing; refusing to "
            "substitute bbox shapes"
        )
    if not isinstance(raw_shapes, (list, tuple)):
        raise ValueError(
            "FITS provider source_shapes_hw must be a list or tuple, got "
            f"{type(raw_shapes).__name__}"
        )
    source_shapes = _validate_source_shapes_hw(raw_shapes, n)

    frames = getattr(provider, "_frames", None)
    if not isinstance(frames, (list, tuple)) or len(frames) != n:
        raise ValueError(
            "FITS provider descriptor frames are missing or inconsistent "
            f"with frame_ids (expected {n})"
        )
    descriptor_shapes = []
    for frame in frames:
        shape = getattr(frame, "shape_hw", None)
        if (not isinstance(shape, (tuple, list)) or len(shape) != 2
                or any(isinstance(v, bool) for v in shape)
                or any(not isinstance(v, (int, np.integer)) for v in shape)):
            raise ValueError(
                "FITS provider descriptor shape_hw must be a 2-tuple of "
                f"plain ints, got {shape!r}"
            )
        h, w = int(shape[0]), int(shape[1])
        if h <= 0 or w <= 0:
            raise ValueError(
                f"FITS provider descriptor shape_hw must be positive, got "
                f"{shape!r}"
            )
        descriptor_shapes.append((h, w))
    if source_shapes != descriptor_shapes:
        raise ValueError(
            "FITS provider source_shapes_hw is inconsistent with descriptor "
            f"shape_hw: {source_shapes!r} != {descriptor_shapes!r}"
        )
    return descriptor_shapes


class _ValidatingStream:
    """Wrap a provider's ``read_crop`` and validate the returned contract.

    Step A uses :meth:`read_frame` (uncached by contract); Step C uses
    :meth:`read_crop` (the only path eligible for the bounded LRU cache).
    """

    def __init__(self, provider, metrics=None) -> None:
        self._provider = provider
        self._metrics = metrics
        self.pass1_io_metrics = metrics

    def _read(self, kind: str, index: int, bbox: tuple[int, int, int, int]):
        t0 = time.monotonic() if self._metrics is not None else None
        data, valid = self._provider.read_crop(index, bbox)
        if self._metrics is not None:
            elapsed = time.monotonic() - t0
            breakdown = getattr(self._provider, "last_read_breakdown", None)
            self._metrics.record_read(kind, elapsed, breakdown=breakdown)
        y0, y1, x0, x1 = bbox
        h, w = y1 - y0, x1 - x0
        data = np.asarray(data)
        if data.dtype != np.float32:
            raise TypeError(
                f"read_crop({index}, {bbox!r}) data must be float32, got "
                f"{data.dtype}"
            )
        if data.shape != (h, w, 3):
            raise ValueError(
                f"read_crop({index}, {bbox!r}) data shape {data.shape} != "
                f"{(h, w, 3)}"
            )
        valid = np.asarray(valid)
        if valid.dtype != np.bool_:
            raise TypeError(
                f"read_crop({index}, {bbox!r}) valid must be bool, got "
                f"{valid.dtype}"
            )
        if valid.shape != (h, w):
            raise ValueError(
                f"read_crop({index}, {bbox!r}) valid shape {valid.shape} != "
                f"{(h, w)}"
            )
        return data, valid

    def read_frame(self, index: int, bbox: tuple[int, int, int, int]):
        return self._read("A", index, bbox)

    def read_crop(self, index: int, bbox: tuple[int, int, int, int]):
        return self._read("C", index, bbox)


class _LruReadCache:
    """Strict byte-bounded LRU cache over ``read_crop`` results.

    ``cache_bytes == 0`` disables caching entirely (never cache without a bound).
    Entries are keyed by ``(index, bbox)`` and evicted least-recently-used first
    until BOTH the total retained bytes fit under ``cache_bytes`` AND at most 4
    entries are retained. Cache insertion copies arrays that are views of a
    larger backing store (never retain an arbitrary backing store via a view).
    A single entry larger than the budget is never cached (it is returned and
    immediately released by the caller).
    """

    _MAX_ENTRIES = 4

    def __init__(self, provider, cache_bytes: int) -> None:
        self._provider = provider
        self._cache_bytes = int(cache_bytes)
        self._cache: OrderedDict = OrderedDict()
        self._total = 0

    @property
    def pass1_io_metrics(self):
        return getattr(self._provider, "pass1_io_metrics", None)

    def read_frame(self, index: int, bbox: tuple[int, int, int, int]):
        if hasattr(self._provider, "read_frame"):
            return self._provider.read_frame(index, bbox)
        return self._provider.read_crop(index, bbox)

    def read_crop(self, index: int, bbox: tuple[int, int, int, int]):
        if self._cache_bytes <= 0:
            return self._provider.read_crop(index, bbox)
        key = (int(index), tuple(int(v) for v in bbox))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        data, valid = self._provider.read_crop(index, bbox)
        # Never retain an arbitrary backing store through a view.
        if not data.flags.owndata:
            data = np.array(data, copy=True)
        if not valid.flags.owndata:
            valid = np.array(valid, copy=True)
        size = int(data.nbytes) + int(valid.nbytes)
        if size <= self._cache_bytes:
            while ((self._total + size > self._cache_bytes
                    or len(self._cache) >= self._MAX_ENTRIES)
                   and self._cache):
                _k, (ed, ev) = self._cache.popitem(last=False)
                self._total -= int(ed.nbytes) + int(ev.nbytes)
            if (self._total + size <= self._cache_bytes
                    and len(self._cache) < self._MAX_ENTRIES):
                self._cache[key] = (data, valid)
                self._total += size
        return data, valid


@dataclass(frozen=True)
class _CanvasSnapshot:
    """Immutable canvas dimensions snapshot for P9 binding verification."""

    width: int
    height: int


def _strict_positive_plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True, init=False)
class _AdaptivePairRequest:
    """Private opt-in request attaching P7 adaptive pairs to Step C.

    The authoritative P4 facts are a detached construction snapshot kept
    privately (nested plan data included); the public ``limit_inputs``
    property always returns a fresh detached deep copy so mutable access can
    never change the request. Callbacks receive independent copies. This is
    an explicit P9 trust boundary: the later driver must prove the original
    selected plan identity, actual input facts, cache/kernel qualification
    and absence of overlapping pools through ``verify_binding``.
    """

    verify_binding: object
    on_epoch: object
    checkpoint: object = None

    def __init__(self, limit_inputs, verify_binding, on_epoch,
                 checkpoint=None, on_route=None):
        from .photometric_pair_epoch_pool import _freeze_limit_inputs
        snapshot = _freeze_limit_inputs(limit_inputs)
        if not callable(verify_binding):
            raise TypeError("verify_binding must be callable")
        if not callable(on_epoch):
            raise TypeError("on_epoch must be callable")
        if checkpoint is not None and not callable(checkpoint):
            raise TypeError("checkpoint must be callable or None")
        if on_route is not None and not callable(on_route):
            raise TypeError("on_route must be callable or None")
        object.__setattr__(self, "_limit_snapshot", copy.deepcopy(snapshot))
        object.__setattr__(self, "verify_binding", verify_binding)
        object.__setattr__(self, "on_epoch", on_epoch)
        object.__setattr__(self, "checkpoint", checkpoint)
        object.__setattr__(self, "on_route", on_route)

    def _authoritative_limit_inputs(self) -> dict:
        return copy.deepcopy(self._limit_snapshot)

    @property
    def limit_inputs(self) -> dict:
        # Detached construct shape for mutable access: never the private
        # authoritative snapshot.
        from .photometric_pair_epoch_pool import _freeze_limit_inputs
        return _freeze_limit_inputs(self._authoritative_limit_inputs())


def _prepare_adaptive_pair_context(
    *,
    req,
    reuse,
    pair_request,
    pair_frames,
    pair_factors,
    frame_ids,
    bboxes,
    pair_canvas,
    legacy_worker_limit,
    pair_count,
    ppr,
):
    """Return validated adaptive facts or None when ineligible.

    No P7 import happens here. Metadata corruption raises (fail closed);
    policy/binding ineligibility returns None so the caller uses the
    original cached context unchanged.
    """
    if pair_count < 512:
        return _adaptive_refusal(req, 'pair_count_low')
    if getattr(reuse, "_prefill_in_progress", False):
        return _adaptive_refusal(req, 'prefill_active')
    if not (getattr(reuse, "is_admitted", False)
            and getattr(reuse, "fallback_reason", "x") is None):
        return _adaptive_refusal(req, 'cache_not_ready')
    refs = tuple(reuse.refs)
    if (
        len(refs) != len(pair_frames)
        or len(refs) != len(frame_ids)
        or len(bboxes) != len(frame_ids)
        or len(frame_ids) == 0
    ):
        return _adaptive_refusal(req, 'frame_count')
    if any(ref is None for ref in refs):
        return _adaptive_refusal(req, 'refs_missing')
    if tuple(getattr(reuse, "frame_ids", ())) != tuple(frame_ids):
        return _adaptive_refusal(req, 'frame_ids')
    live_bboxes = tuple(
        tuple(int(v) for v in bbox)
        for bbox in getattr(reuse, "bboxes", ())
    )
    if live_bboxes != tuple(tuple(int(v) for v in b) for b in bboxes):
        return _adaptive_refusal(req, 'bboxes')

    canvas_snap = _CanvasSnapshot(
        width=int(pair_canvas.width), height=int(pair_canvas.height),
    )
    from .photometric_pair_epoch_pool import (
        _freeze_limit_inputs,
        _validate_projection_metadata,
    )
    ids, checked_bboxes, checked_refs = _validate_projection_metadata(
        frame_ids, bboxes, canvas_snap, refs,
    )
    if len(checked_refs) != len(pair_frames):
        return _adaptive_refusal(req, 'projection_count')

    # ONE authoritative private snapshot for this preparation; everything
    # below derives from it and the request is never re-read after callbacks.
    snapshot = req._authoritative_limit_inputs()
    frozen = snapshot
    effective = frozen.get("effective_workers")
    cpu_slots = frozen.get("accessible_cpu_slots")
    req_workers = getattr(pair_request, "requested_workers", None)
    req_cpu = getattr(pair_request, "cpu_slots", None)
    if not all(
        _strict_positive_plain_int(v)
        for v in (effective, req_workers, legacy_worker_limit, cpu_slots, req_cpu)
    ):
        return _adaptive_refusal(req, 'invalid_limits')
    if not (
        effective == req_workers == legacy_worker_limit >= 2
        and cpu_slots == req_cpu
    ):
        return _adaptive_refusal(req, 'worker_count_mismatch')

    from .photometric_pair_limits import resolve_pair_ramp_limits
    limits = resolve_pair_ramp_limits(
        **_freeze_limit_inputs(copy.deepcopy(snapshot)),
    )
    if not limits.eligible:
        return _adaptive_refusal(req, 'limits_ineligible')

    ppr._verify_parent_factors(pair_frames, pair_factors)
    callback_limits = _freeze_limit_inputs(copy.deepcopy(snapshot))
    result = req.verify_binding(
        frame_ids=tuple(ids),
        bboxes=tuple(tuple(b) for b in checked_bboxes),
        canvas=canvas_snap,
        limit_inputs=callback_limits,
    )
    # Recheck factors after the callback even when binding is False.
    ppr._verify_parent_factors(pair_frames, pair_factors)
    if result is not True:
        return _adaptive_refusal(req, 'binding_failed')

    p7_limits = _freeze_limit_inputs(copy.deepcopy(snapshot))
    return (
        tuple(ids), tuple(checked_bboxes), canvas_snap, tuple(checked_refs),
        p7_limits,
    )


def solve_provider_photometric_plan(
    provider,
    *,
    strategy: str,
    ram_budget_bytes: int,
    cache_bytes: int = 0,
    relative_photometry_sha256: str | None = None,
    pass1_progress=None,
    _pair_request=None,
    _projection_reuse=None,
    _adaptive_pairs=None,
    **solver_kwargs,
) -> PhotometricPlan:
    """Solve a photometric plan from a bounded on-demand provider.

    Parameters
    ----------
    provider:
        Object exposing ``frame_ids``, ``bboxes`` and ``read_crop(index, bbox)``
        (see the module docstring for the frozen contract).
    strategy:
        ``"global_graph"`` or ``"hybrid_two_pass"`` (explicit dispatch only).
    ram_budget_bytes:
        Conservative peak-RAM budget. A preflight raises ``MemoryError`` before
        any read when the estimated peak exceeds this budget.
    cache_bytes:
        Optional strict byte-bounded LRU cache over Step-C reads (``0`` disables).
    relative_photometry_sha256:
        Optional relative-photometry digest forwarded to provenance.
    **solver_kwargs:
        Forwarded verbatim to the selected solver (e.g. ``top_k`` for
        ``global_graph``; ``zone_step_px``/``zone_pad_px``/``sky_origin_yx``/
        ``sky_shape_hw`` for ``hybrid_two_pass``).

    Returns
    -------
    PhotometricPlan
        Frozen, content-addressed plan, bit-identical to the in-memory oracle for
        the same source pixels and solver parameters.
    """
    if strategy not in ("global_graph", "hybrid_two_pass"):
        raise ValueError(
            f"strategy must be 'global_graph' or 'hybrid_two_pass', got {strategy!r}"
        )
    ram_budget_bytes = _validate_budget(ram_budget_bytes, "ram_budget_bytes")
    cache_bytes = _validate_budget(cache_bytes, "cache_bytes")
    if _adaptive_pairs is not None:
        if type(_adaptive_pairs) is not _AdaptivePairRequest:
            raise TypeError(
                "_adaptive_pairs must be a private _AdaptivePairRequest, got "
                f"{type(_adaptive_pairs).__name__}"
            )
        if _pair_request is None or _projection_reuse is None:
            raise ValueError(
                "_adaptive_pairs requires both _pair_request and "
                "_projection_reuse"
            )

    frame_ids = list(provider.frame_ids)
    bboxes = list(provider.bboxes)
    n = len(frame_ids)
    if n < 1:
        raise ValueError("provider.frame_ids is empty")
    if len(bboxes) != n:
        raise ValueError(
            f"provider.frame_ids and provider.bboxes must have the same length, "
            f"got {n} and {len(bboxes)}"
        )
    if any(not isinstance(fid, str) or not fid for fid in frame_ids):
        raise ValueError("provider.frame_ids must be non-empty strings")
    if len(set(frame_ids)) != n:
        raise ValueError("provider.frame_ids contains duplicate values")
    bboxes = [_validate_bbox(b) for b in bboxes]
    # Match the exact-type provenance guards used by the pair pool paths:
    # subclasses stay on the generic conservative preflight.
    is_fits = type(provider) is FitsWcsPhotometricProvider
    if is_fits:
        source_shapes = _fits_source_shapes_hw(provider, n)
    else:
        source_shapes = getattr(provider, "source_shapes_hw", None)
        if source_shapes is None:
            source_shapes = [(b[1] - b[0], b[3] - b[2]) for b in bboxes]
        else:
            source_shapes = _validate_source_shapes_hw(
                list(source_shapes), n,
            )

    # Conservative preflight: refuse before any read when the estimate exceeds
    # the budget (never allocate out of budget). FITS/WCS plans use the L9
    # serial planning budget (real source shapes, strategy and effective mesh);
    # generic providers keep the conservative _estimate_peak_bytes model.
    if is_fits:
        fits_lower_bound = 2048 * n + cache_bytes
        if fits_lower_bound > ram_budget_bytes:
            raise MemoryError(
                "photometric provider preflight: FITS lower bound "
                f"{fits_lower_bound} bytes (preflight_scratch_bytes="
                f"{2048 * n}, cache_bytes={cache_bytes}) exceeds "
                f"ram_budget_bytes {ram_budget_bytes}"
            )
        serial_budget = estimate_serial_budget(
            bboxes,
            source_shapes,
            cache_bytes,
            strategy=strategy,
            solver_kwargs=solver_kwargs,
        )
        estimate = int(serial_budget.total_bytes)
        if estimate > ram_budget_bytes:
            raise MemoryError(
                f"photometric provider preflight: estimated peak {estimate} "
                f"bytes exceeds ram_budget_bytes {ram_budget_bytes} "
                f"(FITS serial breakdown: retained="
                f"{serial_budget.retained.subtotal_bytes}, source_decode="
                f"{serial_budget.source_decode_bytes}, reprojection="
                f"{serial_budget.reprojection_bytes}, cache="
                f"{serial_budget.cache_bytes}, preflight_scratch="
                f"{serial_budget.preflight_scratch_bytes}, sparse_assembly="
                f"{serial_budget.sparse_assembly_bytes}, factorization="
                f"{serial_budget.factorization_bytes}, covariance="
                f"{serial_budget.covariance_bytes})"
            )
    else:
        estimate = _estimate_peak_bytes(
            n, bboxes, source_shapes, cache_bytes,
            strategy=strategy, solver_kwargs=solver_kwargs,
        )
        if estimate > ram_budget_bytes:
            raise MemoryError(
                f"photometric provider preflight: estimated peak {estimate} "
                f"bytes exceeds ram_budget_bytes {ram_budget_bytes}"
            )

    # ------------------------------------------------------------------
    # Private opt-in: validated M3d7 projection cache + pair pool wiring.
    # ------------------------------------------------------------------
    reuse_request = None
    if _projection_reuse is not None:
        from zemosaic import zemosaic_zegrid_mode as zz  # local: opt-in only

        if type(_projection_reuse) is not ProjectionReuseRequest:
            raise TypeError(
                "_projection_reuse must be a ProjectionReuseRequest, got "
                f"{type(_projection_reuse).__name__}"
            )
        if _pair_request is None:
            raise ValueError(
                "projection reuse requires an explicit _pair_request"
            )
        if type(provider) is not FitsWcsPhotometricProvider:
            raise ValueError(
                "projection reuse requires an exact "
                "FitsWcsPhotometricProvider (no custom provider)"
            )
        if getattr(provider, "_decode_fn", None) is not zz._gauge_decode:
            raise ValueError(
                "projection reuse requires decode_fn is "
                "zemosaic_zegrid_mode._gauge_decode (no custom decoder)"
            )
        if cache_bytes != 0:
            raise ValueError(
                "projection reuse requires cache_bytes == 0, got "
                f"{cache_bytes!r}"
            )
        reuse_request = _projection_reuse

    # Explicit, private opt-in to the Step-C pair pool. Without a request this
    # block is skipped entirely: no runtime import, no result/log change.
    pair_factory = None
    pair_frames = None
    pair_factors = None
    pair_canvas = None
    if _pair_request is not None:
        from zemosaic import zemosaic_zegrid_mode as zz  # local: opt-in only
        from zemosaic.core.zegrid import (  # local: opt-in only, no cycle
            photometric_pair_runtime as ppr,
        )

        if not isinstance(_pair_request, ppr.PairPoolRequest):
            raise TypeError(
                "pair pool request must be a PairPoolRequest, got "
                f"{type(_pair_request).__name__}"
            )
        if type(provider) is not FitsWcsPhotometricProvider:
            raise ValueError(
                "pair pool request requires an exact "
                "FitsWcsPhotometricProvider (no custom provider)"
            )
        if getattr(provider, "_decode_fn", None) is not zz._gauge_decode:
            raise ValueError(
                "pair pool request requires decode_fn is "
                "zemosaic_zegrid_mode._gauge_decode (no custom decoder)"
            )
        if cache_bytes != 0:
            raise ValueError(
                "pair pool request requires cache_bytes == 0, got "
                f"{cache_bytes!r}"
            )
        # Freeze tuple(frames), canvas, IDs and the real parent-armed factors
        # snapshot AFTER the preflight and BEFORE Step A.
        pair_frames = tuple(provider._frames)
        if len(pair_frames) != n:
            raise ValueError(
                f"provider frames count {len(pair_frames)} != {n}"
            )
        pair_canvas = provider._canvas
        pair_factors = ppr._snapshot_parent_factors(pair_frames)
        max_source_px = max(int(h) * int(w) for (h, w) in source_shapes)
        max_bbox_px = max(
            (int(b[1]) - int(b[0])) * (int(b[3]) - int(b[2]))
            for b in bboxes
        )
        pair_factory = ppr._make_pair_pool_context(
            request=_pair_request,
            frames=pair_frames,
            canvas=pair_canvas,
            frame_ids=frame_ids,
            relative_factors=pair_factors,
            serial_peak_bytes=estimate,
            ram_budget_bytes=ram_budget_bytes,
            max_source_px=max_source_px,
            max_bbox_px=max_bbox_px,
            frame_count=n,
        )

    descriptors = [
        _StreamFrameDescriptor(fid, bbox)
        for fid, bbox in zip(frame_ids, bboxes)
    ]

    metrics = Pass1IoMetrics() if callable(pass1_progress) else None

    # Wrap the stream source for the entire solve, weighting included:
    # ProjectionReuseProvider stages each normalized plane exactly once and
    # serves every later Step-C read from the staged plane; None keeps the
    # unchanged direct source.
    if reuse_request is not None:
        from zemosaic.core.zegrid.photometric_projection_provider import (  # local: opt-in only
            ProjectionReuseProvider,
        )
        _reuse_cm = ProjectionReuseProvider(
            provider,
            root=reuse_request.root,
            max_bytes=reuse_request.max_bytes,
            reserve_bytes=reuse_request.reserve_bytes,
        )
    else:
        _reuse_cm = contextlib.nullcontext()

    with _reuse_cm as reuse:
        if reuse_request is not None and reuse_request.prefill:
            # Explicit, private one-shot J5 prefill: before the stream exists,
            # before any read and before any pair pool. Default (False) skips
            # this block entirely: no probe, no status event.
            # On an admitted complete cache the parent performs no reprojection;
            # use the reduced parent serial peak for the prefill admission.
            if reuse.is_admitted and reuse.fallback_reason is None:
                prefill_parent = _cached_pair_parent_bytes(
                    serial_peak_bytes=estimate,
                    reprojection_bytes=int(serial_budget.reprojection_bytes),
                    max_bbox_px=max_bbox_px,
                )
            else:
                prefill_parent = estimate
            _prefill_reuse_before_read(
                reuse=reuse,
                reuse_request=reuse_request,
                pair_request=_pair_request,
                pair_frames=pair_frames,
                pair_factors=pair_factors,
                serial_peak_bytes=prefill_parent,
                ram_budget_bytes=ram_budget_bytes,
                pass1_progress=pass1_progress,
            )
        stream_source = reuse if reuse is not None else provider
        stream = _ValidatingStream(stream_source, metrics=metrics)
        if cache_bytes > 0:
            stream = _LruReadCache(stream, cache_bytes)

        if _pair_request is not None:
            if reuse is not None:
                _factory_kwargs = dict(
                    reuse=reuse,
                    pair_request=_pair_request,
                    pair_frames=pair_frames,
                    pair_factors=pair_factors,
                    frame_ids=frame_ids,
                    bboxes=bboxes,
                    pair_canvas=pair_canvas,
                    serial_peak_bytes=estimate,
                    reprojection_bytes=int(serial_budget.reprojection_bytes),
                    ram_budget_bytes=ram_budget_bytes,
                    legacy_worker_limit=reuse_request.legacy_worker_limit,
                    direct_pair_pool_context=pair_factory,
                    on_status=reuse_request.on_status,
                )
                if _adaptive_pairs is not None:
                    _factory_kwargs["_adaptive_pairs"] = _adaptive_pairs
                stream.pair_pool_context = _make_reuse_pair_pool_context(
                    **_factory_kwargs
                )
                from zemosaic.core.zegrid.photometric_weight_pool import (  # noqa: PLC0415
                    _try_run_cached_weight_jobs,
                )

                def _cached_weight_hook(*, bboxes, offsets_rgb, eligible, consume):
                    if not reuse.is_admitted:
                        return False
                    refs = reuse.refs
                    for i in range(len(eligible)):
                        if eligible[i] and refs[i] is None:
                            return False
                    # On an admitted complete cache with every ref present, the
                    # parent performs no reprojection for weights either; use a
                    # reduced parent serial peak. Never apply twice: full
                    # estimate is used whenever any guard fails.
                    weight_parent = estimate
                    if (
                        reuse.fallback_reason is None
                        and len(refs) == n
                        and all(ref is not None for ref in refs)
                    ):
                        weight_parent = _cached_pair_parent_bytes(
                            serial_peak_bytes=estimate,
                            reprojection_bytes=int(
                                serial_budget.reprojection_bytes
                            ),
                            max_bbox_px=max_bbox_px,
                        )
                    decision = _try_run_cached_weight_jobs(
                        request=_pair_request,
                        frame_ids=frame_ids,
                        bboxes=bboxes,
                        canvas=pair_canvas,
                        refs=refs,
                        eligible=eligible,
                        offsets_rgb=offsets_rgb,
                        serial_peak_bytes=weight_parent,
                        ram_budget_bytes=ram_budget_bytes,
                        legacy_worker_limit=reuse_request.legacy_worker_limit,
                        consume=consume,
                    )
                    return decision.pool_workers > 0

                stream.cached_weight_hook = _cached_weight_hook
            else:
                stream.pair_pool_context = pair_factory
            # Re-check factor identity just before dispatch so Step A
            # (parent) and Step C (children) cannot see two different factor
            # states.
            ppr._verify_parent_factors(pair_frames, pair_factors)

        if strategy == "global_graph":
            plan = solve_global_graph_photometric_plan(
                descriptors,
                _stream=stream,
                relative_photometry_sha256=relative_photometry_sha256,
                pass1_progress=pass1_progress,
                **solver_kwargs,
            )
        else:
            plan = solve_hybrid_two_pass_photometric_plan(
                descriptors,
                _stream=stream,
                relative_photometry_sha256=relative_photometry_sha256,
                pass1_progress=pass1_progress,
                **solver_kwargs,
            )

        if _pair_request is not None and reuse is not None:
            if callable(reuse_request.on_status):
                _status_report(reuse_request.on_status, "after_solve", reuse)
            # Factor guard after every callback, immediately before return;
            # preserves default direct behavior (no postsolve check when
            # reuse is None).
            ppr._verify_parent_factors(pair_frames, pair_factors)
        return plan


class _StageFailedDecision:
    """Safe synthetic J3-style decision for the attested disk fallback."""

    pool_workers = 0
    reason = "stage_failed"


_STAGE_FAILED_DECISION = _StageFailedDecision()


def _fallback_code(reason: str | None, *, prefill_disk_failed: bool = False) -> str | None:
    """Map a raw fallback reason to a safe fixed code; never leak paths.

    ``None`` on success, ``"admission_refused"`` when admission was refused,
    ``"stage_failed"`` when staging failed (including the attested prefill
    disk fallback).
    """
    if reason is None:
        return None
    if prefill_disk_failed:
        return "stage_failed"
    if reason.startswith("stage failed"):
        return "stage_failed"
    return "admission_refused"


def _prefill_reuse_before_read(
    *,
    reuse,
    reuse_request,
    pair_request,
    pair_frames,
    pair_factors,
    serial_peak_bytes: int,
    ram_budget_bytes: int,
    pass1_progress=None,
):
    """Run one explicit J5 prefill attempt before the first read.

    Verifies the initial parent factors, calls ``reuse.try_prefill`` exactly
    once (single attempt, no retry; a J5 error propagates unchanged and the
    enclosing context exit abandons the cache) then reports the optional
    ``prefill`` status event and re-verifies the parent factors before any
    read, even when no callback is installed.

    When an observer is installed, the existing Pass-1 progress contract gets
    a ``prefill`` stage (auto-prefixed ``gauge:pass1:prefill``): ``start``
    before J4 with the real frame total, parent-side ``progress`` samples from
    actually staged refs (monotone written count, frame index as item), and a
    single truthful ``end`` after the lot is validated. The final N/N sample
    is never emitted as progress before validation: the last notification is
    retained for ``end``. Without callable progress no ``on_staged`` keyword
    is passed to J5 and no event is emitted. The final factor guard runs
    after the ``end`` callback and before any read.
    """
    from zemosaic.core.zegrid import (  # local: opt-in only, no cycle
        photometric_pair_runtime as ppr,
    )

    ppr._verify_parent_factors(pair_frames, pair_factors)
    observer = pass1_progress if callable(pass1_progress) else None
    progress = Pass1Progress(observer) if observer is not None else None
    total = len(pair_frames)
    if progress is not None:
        progress.start("prefill", total=total, detail="projection prefill")
        # Re-verify after the start callback and before J5/J4.
        ppr._verify_parent_factors(pair_frames, pair_factors)

    prefill_kwargs = dict(
        serial_peak_bytes=serial_peak_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes_fn=lambda: ppr._read_live_available_bytes(
            pair_request
        ),
        cpu_slots=pair_request.cpu_slots,
        requested_workers=pair_request.requested_workers,
        legacy_worker_limit=reuse_request.legacy_worker_limit,
    )
    if progress is not None:
        retained = {"last": None}

        def _on_staged(written, index):
            # Parent-side: written is the monotone count of refs actually
            # inserted into the proxy; index follows completion order. Hold
            # the final N/N sample for the validated ``end`` event.
            if written >= total:
                retained["last"] = (written, index)
                return
            progress.progress("prefill", written, total=total, item=index)

        prefill_kwargs["on_staged"] = _on_staged

    disk_fallback = False
    try:
        decision = reuse.try_prefill(**prefill_kwargs)
    except BaseException:
        if not getattr(reuse, "prefill_disk_failed", False):
            raise
        # Attested disk-only prefill failure: the J5 context already
        # bypassed the cache, invalidated refs and closed its store. Keep
        # this same reuse for a direct read path and the existing direct
        # pair-pool fallback; no second prefill and no partial cache.
        decision = _STAGE_FAILED_DECISION
        disk_fallback = True
    if callable(reuse_request.on_status):
        _prefill_status_report(reuse_request.on_status, reuse, decision)
    # Factor guard after the optional callback and before the first read.
    ppr._verify_parent_factors(pair_frames, pair_factors)
    if progress is not None:
        if disk_fallback:
            progress.end(
                "prefill",
                done=0,
                total=total,
                detail="code=stage_failed direct reason=stage_failed",
            )
        elif decision is None:
            progress.end(
                "prefill",
                done=0,
                total=total,
                detail=(
                    "code=disk_refused direct reason="
                    f"{_prefill_reason_code(decision)}"
                ),
            )
        elif int(decision.pool_workers) == 0:
            progress.end(
                "prefill",
                done=0,
                total=total,
                detail=(
                    "code=lazy reason="
                    f"{_prefill_reason_code(decision)}"
                ),
            )
        else:
            progress.end(
                "prefill",
                done=total,
                total=total,
                detail=f"workers={int(decision.pool_workers)}",
            )
        # Final factor guard AFTER the end callback and before any read.
        ppr._verify_parent_factors(pair_frames, pair_factors)
    return decision


def _prefill_reason_code(decision) -> str:
    """Safe fixed prefill reason code, never a path or raw message."""
    if decision is None:
        # Initial disk admission was refused: direct fallback, no J4 call.
        return "disk_refused"
    reason = getattr(decision, "reason", None)
    if not isinstance(reason, str) or not reason:
        raise RuntimeError(
            f"projection prefill: J3 decision has no reason code: {reason!r}"
        )
    return reason


def _adaptive_refusal(req, reason: str) -> None:
    """Best-effort route refusal event via req.on_route.

    Returns None so call sites can do ``return _adaptive_refusal(req, ...)``.
    Emits a single fixed-token route line when req.on_route is callable:
    'ZeGrid: Pass-1 adaptive pair route stage=provider status=refused
    reason=<internal token>' — no external text, paths, or exception data.
    MemoryError propagates; ordinary logger exceptions are suppressed.
    """
    if not callable(getattr(req, "on_route", None)):
        return None
    try:
        req.on_route(
            "ZeGrid: Pass-1 adaptive pair route stage=provider "
            f"status=refused reason={reason}"
        )
    except MemoryError:
        raise
    except Exception:
        pass
    return None


def _prefill_status_report(on_status, reuse, decision) -> None:
    """Report the single ``prefill`` status event (counters and codes only)."""
    workers = 0
    if decision is not None:
        workers = int(decision.pool_workers)
    on_status({
        "phase": "prefill",
        "cache_ready": reuse.is_admitted and reuse.fallback_reason is None,
        "fallback_reason": _fallback_code(
            reuse.fallback_reason,
            prefill_disk_failed=getattr(reuse, "prefill_disk_failed", False),
        ),
        "prefill_workers": workers,
        "prefill_reason": _prefill_reason_code(decision),
        "direct_reads": reuse.direct_reads,
        "cache_hits": reuse.cache_hits,
        "staged_bytes": reuse.staged_bytes,
        "required_bytes": reuse.required_bytes,
    })


def _status_report(on_status, phase: str, reuse) -> None:
    """Report an optional plain-dict status update (counters only, no paths).

    ``phase`` is ``"pair_selection"`` (before pair selection: cache readiness
    and fallback reason) or ``"after_solve"`` (post-solve counters). The
    opt-in prefill event is reported by :func:`_prefill_status_report`.
    ``fallback_reason`` is a safe fixed code (None / admission_refused /
    stage_failed), never a raw exception or path.
    """
    on_status({
        "phase": phase,
        "cache_ready": reuse.is_admitted and reuse.fallback_reason is None,
        "fallback_reason": _fallback_code(
            reuse.fallback_reason,
            prefill_disk_failed=getattr(reuse, "prefill_disk_failed", False),
        ),
        "direct_reads": reuse.direct_reads,
        "cache_hits": reuse.cache_hits,
        "staged_bytes": reuse.staged_bytes,
        "required_bytes": reuse.required_bytes,
    })


def _cached_pair_parent_bytes(
    *,
    serial_peak_bytes: int,
    reprojection_bytes: int,
    max_bbox_px: int,
) -> int:
    """Shared parent serial-peak allowance when reprojection does not occur
    in the parent concurrently.

    On the full cached path the parent performs no FITS decode or
    reprojection -- prefill children perform it, and pairs/weights use the
    complete preprojected cache -- so the obsolete serial reprojection term
    (512 B/px of the largest bbox) must not be imputed to the parent
    admission. Decode and every other serial term are kept, then substituted
    by a conservative residual: a 512 MiB process allowance (same magnitude as
    a cached worker) plus one largest RGB float32 plane and valid mask plane
    slack (13 B/px of the largest bbox, A). The result never grows the serial
    peak on small frames.

    This is a planning allowance, not a measured RSS bound.

    Unknown or inconsistent terms (nonpositive A,
    reprojection_bytes != 512 * A, or reprojection_bytes > serial_peak_bytes)
    leave serial_peak_bytes unchanged. Otherwise returns
    min(serial_peak_bytes, serial_peak_bytes - reprojection_bytes +
    512 * 1024**2 + 13 * A).
    """
    serial = int(serial_peak_bytes)
    reproj = int(reprojection_bytes)
    a = int(max_bbox_px)
    if a <= 0 or reproj != 512 * a or reproj > serial:
        return serial
    return min(serial, serial - reproj + 512 * 1024**2 + 13 * a)


def _make_reuse_pair_pool_context(
    *,
    reuse,
    pair_request,
    pair_frames,
    pair_factors,
    frame_ids,
    bboxes,
    pair_canvas,
    serial_peak_bytes: int,
    reprojection_bytes: int | None = None,
    ram_budget_bytes: int,
    legacy_worker_limit: int,
    direct_pair_pool_context,
    on_status,
    _adaptive_pairs=None,
):
    """Build the lazy ``stream.pair_pool_context(pair_count)`` factory.

    ``reuse.refs`` is evaluated only at Step C, after staging: an admitted
    complete cache (no fallback reason, every ref present) goes through
    :func:`cached_pair_pool_context` over the staged projections; a refused
    admission or stage failure falls back to the existing direct pair factory
    (workers capped at 2), never partial refs; an incomplete cache without an
    explicit fallback fails closed. No retry on corruption or errors.

    ``pair_selection`` status is reported here (after staging, before choosing
    the context manager) so it reflects the truthful post-staging readiness.
    """
    # Local imports: opt-in only, no import cycle.
    from zemosaic.core.zegrid.photometric_cached_pair_runtime import (  # noqa: PLC0415
        cached_pair_pool_context,
    )
    from zemosaic.core.zegrid import (  # noqa: PLC0415
        photometric_pair_runtime as ppr,
    )

    _adaptive_entry_lock = (
        threading.Lock() if _adaptive_pairs is not None else None
    )

    @contextlib.contextmanager
    def pair_pool_context(pair_count: int):
        if _adaptive_entry_lock is not None:
            if not _adaptive_entry_lock.acquire(blocking=False):
                raise RuntimeError(
                    "adaptive pair context factory is single-use; nested or "
                    "repeated entry is refused"
                )
        # Step C: staging has completed; refs / fallback_reason are final.
        refs = reuse.refs
        if callable(on_status):
            _status_report(on_status, "pair_selection", reuse)

        if (
            reuse.is_admitted
            and reuse.fallback_reason is None
            and all(ref is not None for ref in refs)
        ):
            # Admitted, complete cache: cached pair pool over staged planes.
            # Factor guard before entering the cached context.
            ppr._verify_parent_factors(pair_frames, pair_factors)
            serial_for_cache = serial_peak_bytes
            if reprojection_bytes is not None:
                max_bbox_px = max(
                    (int(y1) - int(y0)) * (int(x1) - int(x0))
                    for y0, y1, x0, x1 in bboxes
                )
                serial_for_cache = _cached_pair_parent_bytes(
                    serial_peak_bytes=serial_peak_bytes,
                    reprojection_bytes=reprojection_bytes,
                    max_bbox_px=max_bbox_px,
                )
            adapted = None
            if _adaptive_pairs is not None and isinstance(pair_count, int) \
                    and not isinstance(pair_count, bool):
                adapted = _prepare_adaptive_pair_context(
                    req=_adaptive_pairs,
                    reuse=reuse,
                    pair_request=pair_request,
                    pair_frames=pair_frames,
                    pair_factors=pair_factors,
                    frame_ids=frame_ids,
                    bboxes=bboxes,
                    pair_canvas=pair_canvas,
                    legacy_worker_limit=legacy_worker_limit,
                    pair_count=pair_count,
                    ppr=ppr,
                )
            elif _adaptive_pairs is not None:
                _adaptive_refusal(_adaptive_pairs, 'invalid_pair_count')
            if adapted is not None:
                (
                    adaptive_ids, adaptive_bboxes, adaptive_canvas,
                    adaptive_refs, adaptive_limits,
                ) = adapted
                from zemosaic.core.zegrid.photometric_adaptive_pairs import (  # noqa: PLC0415
                    adaptive_pair_context,
                )

                def _adaptive_on_epoch(*, start_ordinal, count, decision):
                    result = _adaptive_pairs.on_epoch(
                        start_ordinal=start_ordinal,
                        count=count,
                        decision=decision,
                    )
                    ppr._verify_parent_factors(pair_frames, pair_factors)
                    return result

                adaptive_checkpoint = None
                if _adaptive_pairs.checkpoint is not None:
                    def adaptive_checkpoint():
                        _adaptive_pairs.checkpoint()
                        ppr._verify_parent_factors(pair_frames, pair_factors)

                refusal_codes = []
                with adaptive_pair_context(
                    pair_count=pair_count,
                    frame_ids=adaptive_ids,
                    bboxes=adaptive_bboxes,
                    canvas=adaptive_canvas,
                    refs=adaptive_refs,
                    parent_bytes=serial_for_cache,
                    ram_budget_bytes=ram_budget_bytes,
                    limit_inputs=adaptive_limits,
                    qualified=True,
                    live_available_bytes_fn=(
                        lambda: ppr._read_live_available_bytes(pair_request)
                    ),
                    checkpoint=adaptive_checkpoint,
                    on_epoch=_adaptive_on_epoch,
                    _refusal_codes=refusal_codes,
                ) as adapted_facade:
                    if adapted_facade is not None:
                        ppr._verify_parent_factors(pair_frames, pair_factors)
                        yield adapted_facade
                        return
                _reason = refusal_codes[0] if refusal_codes else 'guarded_entry_refused'
                _adaptive_refusal(_adaptive_pairs, _reason)
                ppr._verify_parent_factors(pair_frames, pair_factors)
            cm = cached_pair_pool_context(
                request=pair_request,
                frame_ids=frame_ids,
                bboxes=bboxes,
                canvas=pair_canvas,
                refs=refs,
                serial_peak_bytes=serial_for_cache,
                ram_budget_bytes=ram_budget_bytes,
                legacy_worker_limit=legacy_worker_limit,
                pair_count=pair_count,
            )
            with cm as pool:
                # Factor guard after context entry (serial/callback) before
                # yield.
                ppr._verify_parent_factors(pair_frames, pair_factors)
                yield pool
        elif reuse.fallback_reason is not None:
            if _adaptive_pairs is not None:
                _adaptive_refusal(_adaptive_pairs, 'cache_fallback')
            # Refused disk/stage: existing direct factory (2 max), never
            # partial refs. Factor guard before entering the direct fallback
            # context.
            ppr._verify_parent_factors(pair_frames, pair_factors)
            with direct_pair_pool_context(pair_count) as pool:
                ppr._verify_parent_factors(pair_frames, pair_factors)
                yield pool
        else:
            # Incomplete without explicit fallback: fail closed.
            raise RuntimeError(
                "projection reuse cache is incomplete without an explicit "
                "fallback reason; refusing to mix staged and direct pixels"
            )

    return pair_pool_context


# ---------------------------------------------------------------------------
# Synthetic in-memory provider (parity / instrumentation)
# ---------------------------------------------------------------------------

class SyntheticFrameProvider:
    """Provider over a sequence of :class:`AlignedFrameCrop` (synthetic bench).

    ``read_crop`` returns a fresh copy of the requested bbox slice, so the solver
    never aliases the caller's stored planes and each read is independently
    traceable (fresh copies, weakref-friendly).
    """

    def __init__(self, frames: Sequence) -> None:
        self._frames = list(frames)
        self._frame_ids = [str(f.frame_id) for f in self._frames]
        self._bboxes = [tuple(int(v) for v in f.bbox) for f in self._frames]

    @property
    def frame_ids(self):
        return self._frame_ids

    @property
    def bboxes(self):
        return self._bboxes

    @property
    def source_shapes_hw(self):
        # Synthetic provider default: bbox footprint shape.
        return [(b[1] - b[0], b[3] - b[2]) for b in self._bboxes]

    def read_crop(self, index: int, bbox: tuple[int, int, int, int]):
        f = self._frames[int(index)]
        y0, y1, x0, x1 = f.bbox
        sy0, sy1, sx0, sx1 = bbox
        data = np.array(f.data[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0], copy=True)
        valid = np.array(f.valid[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0], copy=True)
        return data, valid


# ---------------------------------------------------------------------------
# FITS/WCS provider
# ---------------------------------------------------------------------------

class FitsWcsPhotometricProvider:
    """On-demand FITS/WCS provider over :class:`FrameDescriptor` + canvas.

    ``read_crop(index, bbox)`` decodes the frame exactly once (the
    ``relative_photometry`` factors are already applied by ``decode_fn`` — never
    re-applied here), then reprojects the decoded ``(C, H, W)`` plane onto the
    requested canvas bbox via :func:`zemosaic.core.zegrid.execution.reproject_cropped`
    using the sub-box WCS from :func:`zemosaic.core.zegrid.photometric._bbox_wcs_header`.
    The returned ``data`` is HWC float32 with ``NaN`` outside the geometric
    support, and ``valid`` is the raw geometric support mask (footprint > 0).

    When the private class attribute ``_prefill_chunked`` is ``True``,
    :meth:`read_crop` routes through :func:`_reproject_prefill` which tiles
    large outputs into bounded rectangles instead of one full-shot
    reprojection. The output pixels are bit-identical either way.
    """

    _prefill_chunked = False

    def __init__(self, frames: Sequence[zg.FrameDescriptor],
                 canvas: zg.GlobalCanvas,
                 decode_fn: Callable[[zg.FrameDescriptor], np.ndarray]) -> None:
        self._frames = list(frames)
        self._canvas = canvas
        self._decode_fn = decode_fn
        self._frame_ids = [f.frame_id.logical_path for f in self._frames]
        self._bboxes = [zph._footprint_bbox(f, canvas) for f in self._frames]
        self._source_shapes_hw = [
            (int(f.shape_hw[0]), int(f.shape_hw[1])) for f in self._frames
        ]
        self.last_read_breakdown = None

    @property
    def frame_ids(self):
        return self._frame_ids

    @property
    def bboxes(self):
        return self._bboxes

    @property
    def source_shapes_hw(self):
        return self._source_shapes_hw

    def read_crop(self, index: int, bbox: tuple[int, int, int, int]):
        f = self._frames[int(index)]
        self.last_read_breakdown = None
        t_decode = time.monotonic()
        chw = zph._decode_to_chw(self._decode_fn, f)
        decode_s = time.monotonic() - t_decode
        source_hw = tuple(int(v) for v in f.shape_hw)
        if tuple(int(v) for v in chw.shape[1:]) != source_hw:
            raise ValueError(
                f"decoded frame shape {chw.shape[1:]} does not match descriptor "
                f"shape_hw {source_hw} for {f.frame_id.logical_path!r}"
            )
        bbox_wcs_header = zph._bbox_wcs_header(self._canvas, bbox)
        patch_shape = (bbox[1] - bbox[0], bbox[3] - bbox[2])
        t_reproj = time.monotonic()
        if self._prefill_chunked:
            rgb, geom = _reproject_prefill(
                chw, f.wcs(), WCS(bbox_wcs_header), patch_shape,
            )
        else:
            rgb, geom = zxe.reproject_cropped(
                chw, f.wcs(), WCS(bbox_wcs_header), patch_shape,
            )
        reproject_s = time.monotonic() - t_reproj
        self.last_read_breakdown = {
            "decoded": 1,
            "decode_s": float(decode_s),
            "reprojected": 1,
            "reproject_s": float(reproject_s),
        }
        return rgb, geom


def build_fits_photometric_plan(
    frames: Sequence[zg.FrameDescriptor],
    canvas: zg.GlobalCanvas,
    decode_fn: Callable[[zg.FrameDescriptor], np.ndarray],
    *,
    strategy: str,
    ram_budget_bytes: int,
    cache_bytes: int = 0,
    relative_photometry_sha256: str | None = None,
    pass1_progress=None,
    _pair_request=None,
    _projection_reuse=None,
    _adaptive_pairs=None,
) -> PhotometricPlan:
    """Build a photometric plan from FITS/WCS frames via the bounded provider.

    The solver parameters are fixed per strategy and independent of the Pass-2
    layout: ``global_graph`` uses ``top_k=6``; ``hybrid_two_pass`` uses
    ``zone_step_px=1024``, ``zone_pad_px=256``, ``sky_origin_yx=(0, 0)`` and
    ``sky_shape_hw=(canvas.height, canvas.width)``. The synthetic-bench solver
    defaults (``zone_step_px=48`` / ``zone_pad_px=16``) are unchanged.
    """
    provider = FitsWcsPhotometricProvider(frames, canvas, decode_fn)
    if strategy == "global_graph":
        solver_kwargs = {"top_k": 6}
    elif strategy == "hybrid_two_pass":
        solver_kwargs = {
            "zone_step_px": 1024,
            "zone_pad_px": 256,
            "sky_origin_yx": (0, 0),
            "sky_shape_hw": (canvas.height, canvas.width),
        }
    else:
        raise ValueError(
            f"strategy must be 'global_graph' or 'hybrid_two_pass', got {strategy!r}"
        )
    _solve_kwargs = dict(
        strategy=strategy,
        ram_budget_bytes=ram_budget_bytes,
        cache_bytes=cache_bytes,
        relative_photometry_sha256=relative_photometry_sha256,
        pass1_progress=pass1_progress,
        _pair_request=_pair_request,
        _projection_reuse=_projection_reuse,
    )
    if _adaptive_pairs is not None:
        _solve_kwargs["_adaptive_pairs"] = _adaptive_pairs
    return solve_provider_photometric_plan(
        provider,
        **_solve_kwargs,
        **solver_kwargs,
    )