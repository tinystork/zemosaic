"""ZM-550-M2b — hybrid two-pass (D2 bis A) Pass-1 solver at full resolution.

Pure, deterministic, full-resolution (``ds = 1``) solver producing a frozen
:class:`zemosaic.core.zegrid.photometric_plan.PhotometricPlan` with
``strategy="hybrid_two_pass"``.

The ``D2 bis A`` construction replaces the global top-k acquisition graph with a
fixed Celestial / Sky zone mesh: the sky domain is tiled into ``zone_step_px``
zones (with ``zone_pad_px`` halo), each zone elects a deterministic provisional
reference acquisition (its ``zone_anchor``), and a three-tier certified
native-overlap graph is built:

* **Tier 1** — hub attachments (``acquisition <-> zone_anchor``);
* **Tier 2** — direct inter-zone reference harmonization (``zone_anchor_1 <->
  zone_anchor_2``);
* **Tier 3** — bounded within-zone Union-Find rescue for peripheral frames.

The pairwise RGB sky-difference observations, the sparse CSC ``splu`` weighted
least-squares solve, the exact recentered covariance ``T Sigma_0 T^T``, the
canonical post-offset historical noise-variance weights, and the support-weighted
zero point are identical to :mod:`zemosaic.core.zegrid.photometric_graph_solver`
(M2a). The sky domain is 100% independent of RAM / Pass-2 ``(nx, ny)`` layout /
``tile_px`` / ``halo_px``.

Public contract:
    solve_hybrid_two_pass_photometric_plan(frames, ...) -> PhotometricPlan
    measure_pair_offset_downsampled(...) -> np.ndarray
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import struct
import time
from collections import deque
from typing import Sequence

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.sparse import csc_matrix, diags, eye, vstack
from scipy.sparse.linalg import splu

from zemosaic.core.canonical_stacking import _compute_min_common
from zemosaic.core.zegrid.cell_offset import recenter_offsets_to_zero_point
from zemosaic.core.zegrid import photometric_stream_edges
from zemosaic.core.zegrid.photometric_graph_solver import (
    _build_entry,
    _digest_masks,
    _digest_source_aggregate,
    _NO_SATURATION,
    _RADEMACHER_SEED,
)
from zemosaic.core.zegrid.photometric_pair_kernel import measure_pair_observation
from zemosaic.core.zegrid.photometric_pair_dispatch import run_ordered_edges
from zemosaic.core.zegrid.photometric_packed_mask import PackedPhotometricMask
from zemosaic.core.zegrid.photometric_plan import (
    ADMISSION_ADMITTED,
    ADMISSION_EXCLUDED_DISCONNECTED,
    ADMISSION_EXCLUDED_WEIGHTING,
    ADMISSION_EXCLUDED_ZERO_SUPPORT,
    MIN_PHOTOMETRIC_COMMON_PX,
    PhotometricPlan,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_progress import Pass1Progress
from zemosaic.core.zegrid.photometric_weight_pass import measure_historical_weight_pass

__all__ = [
    "solve_hybrid_two_pass_photometric_plan",
    "measure_pair_offset_downsampled",
]


def _digest_parameters(
    zone_step_px: int,
    zone_pad_px: int,
    saturation_adu: float | None,
    sky_origin_yx: tuple[int, int] | None,
    sky_shape_hw: tuple[int, int] | None,
    parameters_tag: str,
) -> str:
    """SHA-256 over the hybrid solver's scalar/domain parameters."""
    h = hashlib.sha256()
    h.update(str(int(zone_step_px)).encode("utf-8"))
    h.update(str(int(zone_pad_px)).encode("utf-8"))
    sat = float(saturation_adu) if saturation_adu is not None else _NO_SATURATION
    h.update(struct.pack("<d", sat))
    if sky_origin_yx is None:
        h.update(b"origin:None")
    else:
        h.update(struct.pack("<2i", int(sky_origin_yx[0]), int(sky_origin_yx[1])))
    if sky_shape_hw is None:
        h.update(b"shape:None")
    else:
        h.update(struct.pack("<2i", int(sky_shape_hw[0]), int(sky_shape_hw[1])))
    h.update(str(parameters_tag).encode("utf-8"))
    return h.hexdigest()


def _validate_int_pair(value, name: str, *, positive: bool) -> tuple[int, int]:
    """Validate a 2-tuple of plain ints (reject bool); ``positive`` requires > 0."""
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or isinstance(value[0], bool) or isinstance(value[1], bool)
            or not isinstance(value[0], (int, np.integer))
            or not isinstance(value[1], (int, np.integer))):
        raise ValueError(
            f"{name} must be a 2-tuple of plain ints, got {value!r}"
        )
    a, b = int(value[0]), int(value[1])
    if positive and (a <= 0 or b <= 0):
        raise ValueError(f"{name} must be two positive ints, got {value!r}")
    return a, b


def _certify_pair_native(
    u: int,
    v: int,
    bboxes: Sequence[tuple[int, int, int, int]],
    phot_valid: Sequence[PackedPhotometricMask],
    support_px: np.ndarray,
) -> tuple[int, int, int, int, int, int, int] | None:
    """Certify the exact native overlap of ``(u, v)`` (``u < v``) once."""
    uy0, uy1, ux0, ux1 = bboxes[u]
    vy0, vy1, vx0, vx1 = bboxes[v]
    iy0 = max(uy0, vy0)
    iy1 = min(uy1, vy1)
    ix0 = max(ux0, vx0)
    ix1 = min(ux1, vx1)
    if iy1 <= iy0 or ix1 <= ix0:
        return None
    min_req = _compute_min_common(int(support_px[u]), int(support_px[v]))
    if (iy1 - iy0) * (ix1 - ix0) < min_req:
        return None
    n_common = phot_valid[u].intersection_count(
        phot_valid[v], (iy0, iy1, ix0, ix1),
    )
    if n_common >= min_req:
        return (n_common, u, v, iy0, iy1, ix0, ix1)
    return None


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def solve_hybrid_two_pass_photometric_plan(
    frames: Sequence,
    *,
    zone_step_px: int = 48,
    zone_pad_px: int = 16,
    saturation_adu: float | None = 64000.0,
    sky_origin_yx: tuple[int, int] | None = None,
    sky_shape_hw: tuple[int, int] | None = None,
    relative_photometry_sha256: str | None = None,
    parameters_tag: str = "d2bis-hybrid-two-pass-v1",
    _stream=None,
    pass1_progress=None,
) -> PhotometricPlan:
    """Solve the hybrid two-pass (D2 bis A) photometric plan at full resolution.

    Parameters
    ----------
    frames:
        Sequence of :class:`AlignedFrameCrop` (unique ``frame_id``, non-empty).
    zone_step_px:
        Sky-zone core size in pixels (>= 16).
    zone_pad_px:
        Sky-zone halo padding in pixels (>= 0).
    saturation_adu:
        Pixels at/above this level are excluded from photometry (None disables).
    sky_origin_yx:
        Optional explicit sky-domain origin ``(oy0, ox0)`` (plain ints).
    sky_shape_hw:
        Optional explicit sky-domain extent ``(H_sky, W_sky)`` (positive ints).
    relative_photometry_sha256:
        Optional relative-photometry digest forwarded to provenance.
    parameters_tag:
        Solver parameters tag bound into provenance.

    Returns
    -------
    PhotometricPlan
        Frozen, content-addressed plan (strategy ``"hybrid_two_pass"``).
    """
    frame_list = list(frames)
    n = len(frame_list)
    if n < 1:
        raise ValueError("frames is empty")
    frame_ids = [str(f.frame_id) for f in frame_list]
    if len(set(frame_ids)) != n:
        raise ValueError("frames contains duplicate frame_id values")

    # Strict input validation (types BEFORE int(...)).
    if (isinstance(zone_step_px, bool)
            or not isinstance(zone_step_px, (int, np.integer))
            or int(zone_step_px) < 16):
        raise ValueError(
            f"zone_step_px must be an int >= 16, got {zone_step_px!r}"
        )
    zone_step_px = int(zone_step_px)
    if (isinstance(zone_pad_px, bool)
            or not isinstance(zone_pad_px, (int, np.integer))
            or int(zone_pad_px) < 0):
        raise ValueError(
            f"zone_pad_px must be an int >= 0, got {zone_pad_px!r}"
        )
    zone_pad_px = int(zone_pad_px)

    # bbox validation: (y0, y1, x0, x1) with y1 > y0 and x1 > x0.
    bboxes: list[tuple[int, int, int, int]] = []
    for f in frame_list:
        y0, y1, x0, x1 = (int(v) for v in f.bbox)
        if not (y1 > y0 and x1 > x0):
            raise ValueError(
                f"frame {f.frame_id!r} bbox {f.bbox!r} must satisfy y1 > y0 and x1 > x0"
            )
        bboxes.append((y0, y1, x0, x1))

    # Sky domain (100% independent of RAM / Pass-2 layout / tile_px / halo_px).
    if sky_origin_yx is None:
        oy0 = min(b[0] for b in bboxes)
        ox0 = min(b[2] for b in bboxes)
    else:
        oy0, ox0 = _validate_int_pair(sky_origin_yx, "sky_origin_yx", positive=False)
        for f in frame_list:
            if int(f.bbox[0]) < oy0 or int(f.bbox[2]) < ox0:
                raise ValueError(
                    f"frame {f.frame_id!r} bbox {f.bbox!r} lies outside sky origin "
                    f"({oy0}, {ox0})"
                )
    if sky_shape_hw is None:
        H_sky = max(b[1] for b in bboxes) - oy0
        W_sky = max(b[3] for b in bboxes) - ox0
    else:
        H_sky, W_sky = _validate_int_pair(sky_shape_hw, "sky_shape_hw", positive=True)
        for f in frame_list:
            if int(f.bbox[1]) > oy0 + H_sky or int(f.bbox[3]) > ox0 + W_sky:
                raise ValueError(
                    f"frame {f.frame_id!r} bbox {f.bbox!r} exceeds sky extent "
                    f"({H_sky}, {W_sky}) at origin ({oy0}, {ox0})"
                )

    sat = float(saturation_adu) if saturation_adu is not None else None

    progress = Pass1Progress(pass1_progress)
    prog_enabled = progress.enabled
    io_metrics = (
        getattr(_stream, "pass1_io_metrics", None)
        if (prog_enabled and _stream is not None)
        else None
    )
    read_stats = (
        {
            "a_reads": 0,
            "a_read_s": 0.0,
            "c_reads": 0,
            "c_read_s": 0.0,
        }
        if prog_enabled
        else None
    )

    def _slice(i: int, bbox: tuple[int, int, int, int]):
        f = frame_list[i]
        y0, y1, x0, x1 = bboxes[i]
        sy0, sy1, sx0, sx1 = bbox
        data = np.asarray(f.data)[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        valid = np.asarray(f.valid)[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        return data, valid

    def _read_a(i: int, bbox: tuple[int, int, int, int]):
        """Step-A read: one frame at a time, never cached in the stream."""
        if not prog_enabled:
            if _stream is None:
                return _slice(i, bbox)
            return _stream.read_frame(i, bbox)
        t0 = time.monotonic()
        try:
            if _stream is None:
                return _slice(i, bbox)
            return _stream.read_frame(i, bbox)
        finally:
            read_stats["a_reads"] += 1
            read_stats["a_read_s"] += max(0.0, time.monotonic() - t0)

    def _read_c(i: int, bbox: tuple[int, int, int, int]):
        """Step-C read: one pair at a time, cache-eligible in the stream."""
        if not prog_enabled:
            if _stream is None:
                return _slice(i, bbox)
            return _stream.read_crop(i, bbox)
        t0 = time.monotonic()
        try:
            if _stream is None:
                return _slice(i, bbox)
            return _stream.read_crop(i, bbox)
        finally:
            read_stats["c_reads"] += 1
            read_stats["c_read_s"] += max(0.0, time.monotonic() - t0)


    if _stream is not None:
        _src_agg_h = hashlib.sha256()
        _masks_h = hashlib.sha256()

    # ------------------------------------------------------------------
    # Per-frame support, photometric mask and noise weights (full resolution).
    # ------------------------------------------------------------------
    support_px = np.zeros(n, dtype=np.int64)
    phot_valid: list[PackedPhotometricMask] = []

    if prog_enabled:
        progress.start(
            "frames", total=n,
            detail="A frames read/processed (exclusions included)",
        )
    zero_support_count = 0
    data = valid = data_arr = valid_i = pv = None
    for i in range(n):
        # Release every previous-frame plane reference BEFORE the next Step-A
        # read (including when the previous frame had zero support).
        data = valid = data_arr = valid_i = pv = None
        data, valid = _read_a(i, bboxes[i])
        if _stream is not None:
            _src_agg_h.update(str(frame_ids[i]).encode("utf-8"))
            _src_agg_h.update(struct.pack(
                "<4i", bboxes[i][0], bboxes[i][1], bboxes[i][2], bboxes[i][3],
            ))
            _d_f32 = (
                data
                if (
                    isinstance(data, np.ndarray)
                    and data.dtype == np.dtype(np.float32)
                    and data.flags.c_contiguous
                )
                else np.ascontiguousarray(np.asarray(data, dtype=np.float32))
            )
            _src_agg_h.update(memoryview(_d_f32).cast("B"))
            _d_f32 = None
            _v_b = (
                valid
                if (
                    isinstance(valid, np.ndarray)
                    and valid.dtype == np.dtype(np.bool_)
                    and valid.flags.c_contiguous
                )
                else np.ascontiguousarray(np.asarray(valid, dtype=np.bool_))
            )
            _masks_h.update(memoryview(_v_b).cast("B"))
            _v_b = None
        data_arr = np.asarray(data)
        valid_i = np.array(valid, dtype=bool, copy=True)
        if data_arr.ndim == 3:
            for _ch in range(data_arr.shape[2]):
                valid_i &= np.isfinite(data_arr[..., _ch])
        else:
            valid_i &= np.all(np.isfinite(data_arr), axis=-1)
        support_px[i] = int(np.count_nonzero(valid_i))
        if support_px[i] == 0:
            zero_support_count += 1
            pv = np.zeros_like(valid_i)
            phot_valid.append(PackedPhotometricMask(pv, bboxes[i]))
            pv = data = valid = data_arr = valid_i = None
            if prog_enabled:
                progress.progress(
                    "frames", i + 1, total=n, item=i,
                    extra=(zero_support_count,),
                    extra_labels=("zero_support",),
                )
            continue
        if sat is not None:
            if data_arr.ndim == 3:
                pv = valid_i.copy()
                for _ch in range(data_arr.shape[2]):
                    pv &= data_arr[..., _ch] < sat
            else:
                pv = valid_i & np.all(data_arr < sat, axis=-1)
        else:
            pv = valid_i
        phot_valid.append(PackedPhotometricMask(pv, bboxes[i]))
        pv = data_arr = None
        if prog_enabled:
            progress.progress(
                "frames", i + 1, total=n, item=i,
                extra=(zero_support_count,),
                extra_labels=("zero_support",),
            )

    if prog_enabled:
        progress.end(
            "frames", done=n, total=n,
            detail=f"zero_support={zero_support_count}",
        )

    # NIT-2: release the final full-resolution frame plane references.
    data = valid = data_arr = valid_i = pv = None

    # ------------------------------------------------------------------
    # Fixed Celestial / Sky zone mesh + provisional zone reference election.
    # ------------------------------------------------------------------
    n_zr = math.ceil(H_sky / zone_step_px)
    n_zc = math.ceil(W_sky / zone_step_px)
    n_zones_total = n_zr * n_zc

    zone_anchors: list[int | None] = []
    zone_unsat: list[dict[int, int]] = []
    if prog_enabled:
        _n_supported = int(np.count_nonzero(support_px > 0))
        _zone_total = n_zones_total * _n_supported
        _zone_done = 0
        progress.start(
            "zones", total=_zone_total,
            detail="B sky zone mesh election",
        )
    for zr in range(n_zr):
        for zc in range(n_zc):
            zy0 = oy0 + zr * zone_step_px
            zy1 = min(oy0 + H_sky, zy0 + zone_step_px)
            zx0 = ox0 + zc * zone_step_px
            zx1 = min(ox0 + W_sky, zx0 + zone_step_px)
            ey0 = max(oy0, zy0 - zone_pad_px)
            ey1 = min(oy0 + H_sky, zy1 + zone_pad_px)
            ex0 = max(ox0, zx0 - zone_pad_px)
            ex1 = min(ox0 + W_sky, zx1 + zone_pad_px)

            z_unsat_by_frame: dict[int, int] = {}
            for i in range(n):
                if support_px[i] == 0:
                    continue
                if prog_enabled:
                    _zone_done += 1
                    progress.progress(
                        "zones", _zone_done, total=_zone_total,
                        item=(zr, zc, i),
                    )
                y0, y1, x0, x1 = bboxes[i]
                iy0 = max(y0, ey0)
                iy1 = min(y1, ey1)
                ix0 = max(x0, ex0)
                ix1 = min(x1, ex1)
                if iy1 <= iy0 or ix1 <= ix0:
                    continue
                cnt = phot_valid[i].count((iy0, iy1, ix0, ix1))
                if cnt > 0:
                    z_unsat_by_frame[i] = cnt

            candidates_in_z = [
                i for i, cnt in z_unsat_by_frame.items()
                if cnt >= MIN_PHOTOMETRIC_COMMON_PX
            ]
            if not candidates_in_z:
                anchor_idx = None
            else:
                anchor_idx = max(
                    candidates_in_z,
                    key=lambda i: (z_unsat_by_frame[i], int(support_px[i]), -i),
                )
            zone_anchors.append(anchor_idx)
            zone_unsat.append(z_unsat_by_frame)

    n_zones_anchored = sum(1 for a in zone_anchors if a is not None)
    n_zones_unanchored = n_zones_total - n_zones_anchored
    unique_anchors = sorted({a for a in zone_anchors if a is not None})
    n_unique_zone_anchors = len(unique_anchors)
    if prog_enabled:
        progress.end(
            "zones", done=_zone_done, total=_zone_total,
            detail=f"zones={n_zones_total} anchored={n_zones_anchored} "
                   f"unanchored={n_zones_unanchored} "
                   f"unique_anchors={n_unique_zone_anchors}",
        )

    # ------------------------------------------------------------------
    # Three-tier certified native-overlap graph construction.
    #
    # Only tier-1/tier-2 success certificates and the accepted tier-3 rescue
    # forest are retained.  The zone memberships, the final output graph and
    # the photometric masks remain separate structures; only the tier-3
    # rescue path is streamed.
    # ------------------------------------------------------------------
    tier12_cert: dict[tuple[int, int], tuple] = {}
    failed_tier_memo: dict[tuple[int, int], None] = {}
    _FAILED_TIER_MEMO_LIMIT = 4096

    def _certify_native(u: int, v: int):
        """Compute one native-overlap certificate without caching it."""
        return _certify_pair_native(u, v, bboxes, phot_valid, support_px)

    def _certify_tier_pair(u: int, v: int):
        """Return a tier-1/tier-2 certificate; cache only its success tuple."""
        key = (u, v)
        cert = tier12_cert.get(key)
        if cert is not None:
            return cert
        if key in failed_tier_memo:
            return None
        cert = _certify_native(u, v)
        if cert is None:
            if len(failed_tier_memo) >= _FAILED_TIER_MEMO_LIMIT:
                failed_tier_memo.clear()
            failed_tier_memo[key] = None
        else:
            tier12_cert[key] = cert
        return cert

    tier1_pairs: set[tuple[int, int]] = set()
    tier2_pairs: set[tuple[int, int]] = set()
    tier3_pairs: set[tuple[int, int]] = set()

    if prog_enabled:
        _certify_done = 0
        progress.start(
            "certify", total=None,
            detail="B certification tier1+2",
        )
    # Tier 1 — hub attachments (acquisition <-> zone_anchor).
    for z_idx, anchor in enumerate(zone_anchors):
        if anchor is None:
            continue
        z_unsat = zone_unsat[z_idx]
        for i in range(n):
            if i == anchor:
                continue
            if z_unsat.get(i, 0) <= 0:
                continue
            u, v = (anchor, i) if anchor < i else (i, anchor)
            if (u, v) not in tier1_pairs:
                cert = _certify_tier_pair(u, v)
                if cert is not None:
                    tier1_pairs.add((u, v))
            if prog_enabled:
                _certify_done += 1
                progress.progress(
                    "certify", _certify_done, total=None, item=(u, v),
                )

    # Tier 2 — direct inter-zone reference harmonization.
    for a in range(len(unique_anchors)):
        for b in range(a + 1, len(unique_anchors)):
            r1, r2 = unique_anchors[a], unique_anchors[b]
            if (r1, r2) in tier1_pairs:
                continue
            cert = _certify_tier_pair(r1, r2)
            if prog_enabled:
                _certify_done += 1
                progress.progress(
                    "certify", _certify_done, total=None, item=(r1, r2),
                )
            if cert is not None:
                tier2_pairs.add((r1, r2))
    if prog_enabled:
        progress.end(
            "certify", done=_certify_done, total=None,
            detail=f"tier1={len(tier1_pairs)} tier2={len(tier2_pairs)}",
        )
    failed_tier_memo.clear()

    # Freeze the preconnection roots once; the rescue scan never mutates them.
    parent = list(range(n))
    rank = [0] * n

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True

    for (u, v) in tier1_pairs | tier2_pairs:
        union(u, v)
    frozen_root = [find(i) for i in range(n)]
    _supported_roots = {
        frozen_root[i] for i in range(n) if support_px[i] > 0
    }
    already_connected = len(_supported_roots) <= 1

    # Tier 3 — bounded streaming within-zone rescue.
    rescue: list[tuple[int, int, int, int, int, int, int]] = []
    _rescue_scan_retained = 0
    if prog_enabled:
        _rescue_scan_done = 0
        progress.start(
            "rescue_scan", total=None,
            detail="B tier3 rescue certification",
        )
    if not already_connected:
        # Per-frame references to the existing zone membership dicts.
        frame_zones: list[list[dict[int, int]]] = [[] for _ in range(n)]
        for z_unsat in zone_unsat:
            for i in z_unsat:
                frame_zones[i].append(z_unsat)
        selector = photometric_stream_edges.StreamingEdgeSelector(
            n, top_k=0, block_size=max(4096, n),
        )
        scratch = bytearray(n)
        for u in range(n):
            u_zones = frame_zones[u]
            if not u_zones:
                continue
            for z_unsat in u_zones:
                for v in z_unsat:
                    if v > u:
                        scratch[v] = 1
            ru = frozen_root[u]
            for v in range(u + 1, n):
                if not scratch[v]:
                    continue
                scratch[v] = 0
                if frozen_root[v] == ru:
                    continue
                cert = _certify_native(u, v)
                if cert is not None:
                    selector.add(cert)
                if prog_enabled:
                    _rescue_scan_done += 1
                    progress.progress(
                        "rescue_scan", _rescue_scan_done, total=None,
                        item=(u, v),
                    )
        del scratch
        del frame_zones
        _rescue_scan_retained = selector.candidates_added
        _selected_tier, rescue = selector.finish(
            preconnected=tuple(sorted(tier1_pairs | tier2_pairs)),
        )
        del selector
    if prog_enabled:
        if already_connected:
            progress.end(
                "rescue_scan", done=0, total=None,
                detail="scanned=0 retained=0 skipped=connected",
            )
        else:
            progress.end(
                "rescue_scan", done=_rescue_scan_done, total=None,
                detail=f"scanned={_rescue_scan_done} "
                       f"retained={_rescue_scan_retained}",
            )
    if prog_enabled:
        _rescue_sel_done = 0
        progress.start(
            "rescue_select", total=len(rescue),
            detail="B tier3 union-find rescue",
        )
    for cand in rescue:
        if prog_enabled:
            _rescue_sel_done += 1
            progress.progress(
                "rescue_select", _rescue_sel_done,
                total=len(rescue), item=(cand[1], cand[2]),
            )
        tier3_pairs.add((cand[1], cand[2]))

    cert_by_pair = dict(tier12_cert)
    for cand in rescue:
        cert_by_pair[(cand[1], cand[2])] = cand
    used_edges = [cert_by_pair[pair] for pair in sorted(cert_by_pair)]
    if prog_enabled:
        progress.end(
            "rescue_select", done=_rescue_sel_done,
            total=len(rescue),
            detail=f"tier3={len(tier3_pairs)} used_edges={len(used_edges)}",
        )

    # ------------------------------------------------------------------
    # Pairwise robust RGB sky-difference observations on native common pixels.
    # ------------------------------------------------------------------
    edge_delta: dict[tuple[int, int], np.ndarray] = {}
    edge_weight: dict[tuple[int, int], np.ndarray] = {}
    edge_ncommon: dict[tuple[int, int], int] = {}
    edge_var: dict[tuple[int, int], float] = {}
    kept_edges: list[tuple[int, int, int, int, int, int, int]] = []
    pair_done = 0
    pair_loop_s = 0.0
    pair_stats_s = 0.0

    def _pair_observation(cand):
        """Measure one pair on its exact intersection; release crops on exit."""
        n_common, u, v, iy0, iy1, ix0, ix1 = cand
        u_data = u_valid = v_data = v_valid = None
        common = None
        try:
            u_data, u_valid = _read_c(u, (iy0, iy1, ix0, ix1))
            v_data, v_valid = _read_c(v, (iy0, iy1, ix0, ix1))
            common = phot_valid[u].intersection_mask(
                phot_valid[v], (iy0, iy1, ix0, ix1),
            )
            return measure_pair_observation(u_data, v_data, common, n_common)
        finally:
            u_data = u_valid = v_data = v_valid = None
            common = None

    def _accept(cand, obs):
        u, v = cand[1], cand[2]
        if obs is not None:
            delta, w, edge_var_value = obs
            edge_delta[(u, v)] = delta
            edge_weight[(u, v)] = w
            edge_ncommon[(u, v)] = cand[0]
            edge_var[(u, v)] = edge_var_value
            kept_edges.append(cand)

    factory = getattr(_stream, "pair_pool_context", None)
    if factory is not None and len(used_edges) >= 2:
        _pair_ctx = factory(len(used_edges))
    else:
        _pair_ctx = contextlib.nullcontext(None)
    with _pair_ctx as _pair_pool:
        if _pair_pool is None:
            if prog_enabled:
                _pair_total = len(used_edges)
                _pair_loop_t0 = time.monotonic()
                progress.start(
                    "pairs", total=_pair_total,
                    detail="C pairs serial loop (independent of global workers)",
                )
            for cand in used_edges:
                u, v = cand[1], cand[2]
                if prog_enabled:
                    pair_done += 1
                    _pair_t0 = time.monotonic()
                    _pair_read_before = read_stats["c_read_s"]
                obs = _pair_observation(cand)
                _accept(cand, obs)
                if prog_enabled:
                    _pair_elapsed = time.monotonic() - _pair_t0
                    _pair_read_delta = read_stats["c_read_s"] - _pair_read_before
                    pair_stats_s += max(0.0, _pair_elapsed - _pair_read_delta)
                    progress.progress(
                        "pairs", pair_done, total=_pair_total, item=(u, v),
                        extra=(pair_done - len(kept_edges), len(kept_edges)),
                        extra_labels=("rejected", "kept"),
                    )
            if prog_enabled:
                pair_loop_s = time.monotonic() - _pair_loop_t0
                progress.end(
                    "pairs", done=pair_done, total=_pair_total,
                    detail=f"kept={len(kept_edges)} rejected="
                           f"{pair_done - len(kept_edges)} loop_s={pair_loop_s:.3f} "
                           f"stats_s={pair_stats_s:.3f}",
                )
        else:
            pair_done, pair_loop_s, pair_stats_s = run_ordered_edges(
                pool=_pair_pool,
                used_edges=used_edges,
                bboxes=bboxes,
                phot_valid=phot_valid,
                progress=progress,
                read_stats=read_stats,
                io_metrics=io_metrics,
                accept=_accept,
            )

    # ------------------------------------------------------------------
    # Connected components over frames with support > 0.
    # ------------------------------------------------------------------
    nodes_with_support = [i for i in range(n) if support_px[i] > 0]
    adj: dict[int, list[int]] = {i: [] for i in nodes_with_support}
    for cand in kept_edges:
        u, v = cand[1], cand[2]
        adj[u].append(v)
        adj[v].append(u)
    for i in adj:
        adj[i].sort()

    seen = set()
    components: list[list[int]] = []
    for start in nodes_with_support:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        components.append(sorted(comp))

    b_global = np.full((n, 3), np.nan, dtype=np.float64)
    sigma_global = np.full((n, 3), np.nan, dtype=np.float64)
    comp_id_of: dict[int, str] = {}
    max_common_px = np.zeros(n, dtype=np.int64)
    for cand in kept_edges:
        n_common, u, v = cand[0], cand[1], cand[2]
        if n_common > max_common_px[u]:
            max_common_px[u] = n_common
        if n_common > max_common_px[v]:
            max_common_px[v] = n_common

    # NIT-A: disconnected singletons (support > 0, degree 0). A lone frame with
    # enough unsaturated self-support is NOT a singleton; a lone frame with
    # < 256 unsaturated px IS a singleton (and produces n_components == 0).
    singleton_nodes: set[int] = set()
    if n > 1:
        for comp in components:
            if len(comp) == 1:
                singleton_nodes.add(comp[0])
    else:
        if support_px[0] > 0:
            n_unsat = phot_valid[0].count()
            if n_unsat >= MIN_PHOTOMETRIC_COMMON_PX:
                max_common_px[0] = n_unsat
            else:
                singleton_nodes.add(0)

    diag_components: list[dict] = []
    comp_index = 0
    if prog_enabled:
        _comp_total = sum(
            1 for comp in components
            if not (len(comp) == 1 and comp[0] in singleton_nodes)
        )
        _comp_done = 0
        progress.start(
            "components", total=_comp_total,
            detail="D component solve (sparse splu)",
        )
    for comp in sorted(components, key=lambda c: (
        -float(np.sum(support_px[list(c)])),
        min(frame_ids[i] for i in c),
    )):
        # NIT-A: skip any component whose sole node is a disconnected singleton.
        if len(comp) == 1 and comp[0] in singleton_nodes:
            continue
        comp_id = f"comp_{comp_index:04d}"
        comp_index += 1
        for i in comp:
            comp_id_of[i] = comp_id

        nodes = list(comp)
        node_position = {i: p for p, i in enumerate(nodes)}
        anchor = max(nodes, key=lambda i: (int(support_px[i]), -i))
        free = [i for i in nodes if i != anchor]
        free_index = {i: j for j, i in enumerate(free)}
        nf = len(free)

        raw_p = np.array([float(support_px[i]) for i in nodes], dtype=np.float64)
        p_sum = float(np.sum(raw_p))
        if np.isfinite(p_sum) and p_sum > 0.0:
            p_vec = raw_p / p_sum
        else:
            p_vec = np.full(len(nodes), 1.0 / len(nodes), dtype=np.float64)
        p_free = np.array([p_vec[node_position[i]] for i in free], dtype=np.float64)
        uncertainty_method = ""

        comp_edges = [cand for cand in kept_edges
                      if cand[1] in node_position and cand[2] in node_position]
        comp_edges.sort(key=lambda c: (c[1], c[2]))
        m = len(comp_edges)

        A = csc_matrix((m, nf), dtype=np.float64)
        if m > 0 and nf > 0:
            rows: list[int] = []
            cols: list[int] = []
            vals: list[float] = []
            for r, (n_common, u, v, _y0, _y1, _x0, _x1) in enumerate(comp_edges):
                if v != anchor:
                    rows.append(r)
                    cols.append(free_index[v])
                    vals.append(1.0)
                if u != anchor:
                    rows.append(r)
                    cols.append(free_index[u])
                    vals.append(-1.0)
            if rows:
                A = csc_matrix((vals, (rows, cols)), shape=(m, nf), dtype=np.float64)

        comp_offsets = np.zeros((len(nodes), 3), dtype=np.float64)
        weighted_rms_rgb = np.zeros(3, dtype=np.float64)
        cycle_max_rgb = np.zeros(3, dtype=np.float64)
        cycle_rms_rgb = np.zeros(3, dtype=np.float64)
        n_chords = 0

        tree_edge_set: set[tuple[int, int]] = set()
        b_tree: dict[int, np.ndarray] = {anchor: np.zeros(3, dtype=np.float64)}
        queue = deque([anchor])
        tree_seen = {anchor}
        while queue:
            u = queue.popleft()
            for v in adj[u]:
                if v in tree_seen:
                    continue
                tree_seen.add(v)
                key = (min(u, v), max(u, v))
                tree_edge_set.add(key)
                d = edge_delta[key]
                if key == (u, v):
                    b_tree[v] = b_tree[u] + d
                else:
                    b_tree[v] = b_tree[u] - d
                queue.append(v)

        for c in range(3):
            try:
                w_c = np.array([edge_weight[(cand[1], cand[2])][c] for cand in comp_edges],
                               dtype=np.float64)
                delta_c = np.array([edge_delta[(cand[1], cand[2])][c] for cand in comp_edges],
                                   dtype=np.float64)

                W_c = diags(w_c, format="csc")
                L_c = (A.T @ W_c @ A).tocsc()
                lu = splu(L_c)
                rhs = A.T @ (w_c * delta_c)
                if nf > 0:
                    sol = lu.solve(rhs)
                    for j, i in enumerate(free):
                        comp_offsets[node_position[i], c] = float(sol[j])

                if nf == 0:
                    sigma_global[anchor, c] = 0.0
                    uncertainty_method = "single_frame_exact_zero"
                else:
                    u_free = lu.solve(p_free)
                    s_quad = float(np.dot(p_free, u_free))
                    if nf <= 512:
                        inv_cols = lu.solve(np.eye(nf, dtype=np.float64))
                        diag_inv = np.diag(inv_cols)
                        uncertainty_method = "exact_recentered_splu"
                    else:
                        rng = np.random.default_rng(_RADEMACHER_SEED)
                        Z = rng.choice([-1.0, 1.0], size=(nf, 32))
                        X = lu.solve(Z)
                        ldiag = np.maximum(L_c.diagonal(), 1e-12)
                        diag_inv = np.maximum(np.mean(Z * X, axis=1), 1.0 / ldiag)
                        uncertainty_method = "rademacher_32_recentered"
                    var_anchor = max(s_quad, 0.0)
                    var_free = np.maximum(diag_inv - 2.0 * u_free + s_quad, 0.0)
                    sigma_global[anchor, c] = float(np.sqrt(var_anchor))
                    for j, i in enumerate(free):
                        sigma_global[i, c] = float(np.sqrt(var_free[j]))

                # Release the per-channel LU factor and covariance temporaries so
                # the next channel cannot overlap this channel's buffers.
                lu = None
                inv_cols = None
                diag_inv = None
                Z = None
                X = None
                ldiag = None
                L_c = None
                W_c = None

                if m > 0 and nf > 0:
                    resid = np.zeros(m, dtype=np.float64)
                    wsum = float(np.sum(w_c))
                    for r, (n_common, u, v, _y0, _y1, _x0, _x1) in enumerate(comp_edges):
                        bv = 0.0 if v == anchor else comp_offsets[node_position[v], c]
                        bu = 0.0 if u == anchor else comp_offsets[node_position[u], c]
                        resid[r] = (bv - bu) - delta_c[r]
                    if wsum > 0.0:
                        weighted_rms_rgb[c] = float(np.sqrt(float(np.sum(w_c * resid * resid)) / wsum))
                    else:
                        weighted_rms_rgb[c] = 0.0
                w_c = None
                delta_c = None
            finally:
                lu = None
                inv_cols = None
                diag_inv = None
                Z = None
                X = None
                ldiag = None
                L_c = None
                W_c = None
                w_c = None
                delta_c = None
                rhs = None
                sol = None
                u_free = None
                var_free = None
                resid = None

        chord_pairs = []
        for cand in comp_edges:
            key = (cand[1], cand[2])
            if key not in tree_edge_set:
                chord_pairs.append(cand)
        n_chords = len(chord_pairs)
        chord_sq_sum = np.zeros(3, dtype=np.float64)
        for cand in chord_pairs:
            n_common, u, v, _y0, _y1, _x0, _x1 = cand
            d = edge_delta[(u, v)]
            bu = b_tree[u]
            bv = b_tree[v]
            resid = d - (bv - bu)
            chord_sq_sum += np.square(resid)
            for c in range(3):
                cycle_max_rgb[c] = max(cycle_max_rgb[c], abs(float(resid[c])))
        cycle_rms_rgb = (
            np.sqrt(chord_sq_sum / n_chords)
            if n_chords > 0
            else np.zeros(3, dtype=np.float64)
        )

        comp_offsets_rec, _gauge = recenter_offsets_to_zero_point(
            comp_offsets,
            [frame_ids[i] for i in nodes],
            weights=np.array([support_px[i] for i in nodes], dtype=np.float64),
        )
        for p, i in enumerate(nodes):
            b_global[i] = comp_offsets_rec[p]

        diag_components.append({
            "component_id": comp_id,
            "size": len(nodes),
            "anchor_frame_id": frame_ids[anchor],
            "n_edges": m,
            "n_chord_cycles": n_chords,
            "uncertainty_method": uncertainty_method,
            "weighted_residual_rms_rgb": [float(v) for v in weighted_rms_rgb],
            "weighted_residual_rms": float(np.sqrt(np.mean(weighted_rms_rgb * weighted_rms_rgb))),
            "cycle_closure_max_abs_rgb": [float(v) for v in cycle_max_rgb],
            "cycle_closure_max_abs": float(np.max(cycle_max_rgb)),
            "cycle_closure_rms_rgb": [float(v) for v in cycle_rms_rgb],
            "cycle_closure_rms": float(np.sqrt(np.mean(cycle_rms_rgb * cycle_rms_rgb))),
        })
        if prog_enabled:
            _comp_done += 1
            progress.progress(
                "components", _comp_done, total=_comp_total, item=comp_id,
            )
    if prog_enabled:
        progress.end(
            "components", done=_comp_done, total=_comp_total,
            detail=f"components={len(diag_components)}",
        )

    # ------------------------------------------------------------------
    # Canonical post-offset historical weight pass: one read per eligible
    # frame on its full canvas bbox, one measure_frame_noise_weight call per
    # read, then a single global normalize_active_weights over the collected
    # raw weights (max 1.0 over active frames, exactly 0.0 elsewhere). No
    # per-component renormalization, no threshold, no fallback weight.
    # ------------------------------------------------------------------
    eligible = np.array(
        [support_px[i] > 0 and i not in singleton_nodes for i in range(n)],
        dtype=bool,
    )
    total = int(eligible.sum())
    result = None
    if total > 0:
        _weight_done = [0]
        if prog_enabled:
            progress.start(
                "weights", total=total,
                detail="canonical noise_variance per frame",
            )

        def _on_measured(i: int) -> None:
            _weight_done[0] += 1
            if prog_enabled:
                progress.progress(
                    "weights", _weight_done[0], total=total, item=i,
                )

        result = measure_historical_weight_pass(
            _read_a, bboxes, b_global, eligible, on_measured=_on_measured,
            _try_cached=getattr(_stream, "cached_weight_hook", None),
        )
        # Any helper error (read, measure, normalization) propagates unchanged:
        # end is emitted only on success, below.
        if prog_enabled:
            progress.end(
                "weights", done=total, total=total,
                detail="canonical noise_variance per frame",
            )
    elif prog_enabled:
        # Aucun eligible: aucune pose a mesurer, pas de normalisation ni de
        # poids fictif. Stage vide equilibre (start/end done=total=0), aucune
        # lecture supplémentaire ni callback de mesure sur total 0.
        progress.start(
            "weights", total=0,
            detail="canonical noise_variance per frame",
        )
        progress.end(
            "weights", done=0, total=0,
            detail="canonical noise_variance per frame",
        )

    # ------------------------------------------------------------------
    # Build the frozen plan entries.
    # ------------------------------------------------------------------
    if prog_enabled:
        _a_io = io_metrics.phase("A") if io_metrics is not None else {}
        _c_io = io_metrics.phase("C") if io_metrics is not None else {}
        _summary = (
            f"summary=hybrid_two_pass N={n} pairs={pair_done} "
            f"kept={len(kept_edges)} rej={pair_done - len(kept_edges)} "
            f"comps={len(diag_components)} "
            f"A[rd={read_stats['a_reads']} rs={read_stats['a_read_s']:.3f}s "
            f"dc={_a_io.get('decodes', 0)} ds={_a_io.get('decode_s', 0.0):.3f}s "
            f"rp={_a_io.get('reprojections', 0)} "
            f"rps={_a_io.get('reproject_s', 0.0):.3f}s] "
            f"C[rd={read_stats['c_reads']} rs={read_stats['c_read_s']:.3f}s "
            f"dc={_c_io.get('decodes', 0)} ds={_c_io.get('decode_s', 0.0):.3f}s "
            f"rp={_c_io.get('reprojections', 0)} "
            f"rps={_c_io.get('reproject_s', 0.0):.3f}s] "
            f"pair_loop_s={pair_loop_s:.3f} pair_stats_s={pair_stats_s:.3f}"
        )
        progress.start("finalize", total=n, detail=_summary)
    entries = []
    for i in range(n):
        if prog_enabled:
            progress.progress("finalize", i + 1, total=n, item=i)
        fid = frame_ids[i]
        if support_px[i] == 0:
            entries.append(_build_entry(
                frame_id=fid,
                admission_status=ADMISSION_EXCLUDED_ZERO_SUPPORT,
                offset_rgb=(float("nan"), float("nan"), float("nan")),
                scale_rgb=(float("nan"), float("nan"), float("nan")),
                weight=0.0,
                valid_support_px=0,
                common_support_px=int(max_common_px[i]),
                uncertainty_rgb=(float("nan"), float("nan"), float("nan")),
                component_id=None,
                noise_resolution_ds=1,
                exclusion_detail="zero_valid_support",
            ))
            continue
        if i in singleton_nodes:
            entries.append(_build_entry(
                frame_id=fid,
                admission_status=ADMISSION_EXCLUDED_DISCONNECTED,
                offset_rgb=(float("nan"), float("nan"), float("nan")),
                scale_rgb=(float("nan"), float("nan"), float("nan")),
                weight=0.0,
                valid_support_px=int(support_px[i]),
                common_support_px=int(max_common_px[i]),
                uncertainty_rgb=(float("nan"), float("nan"), float("nan")),
                component_id=None,
                noise_resolution_ds=1,
                exclusion_detail="disconnected_singleton",
            ))
            continue
        comp_id = comp_id_of.get(i)
        # Invariant: result is None uniquement quand total==0, ce qui implique
        # que chaque frame a ete exclue par l'une des deux branches ci-dessus
        # (continue). result.active n'est donc jamais accede avec result None.
        if result is None:
            raise RuntimeError(
                "photometric weight pass result unexpectedly None"
            )
        if result.active[i]:
            admission_status = ADMISSION_ADMITTED
            weight = float(result.weights[i])
            exclusion_detail = ""
        else:
            admission_status = ADMISSION_EXCLUDED_WEIGHTING
            weight = 0.0
            exclusion_detail = result.reasons[i]
        offset_rgb = tuple(float(v) for v in b_global[i])
        uncertainty_rgb = tuple(float(v) for v in sigma_global[i])
        entries.append(_build_entry(
            frame_id=fid,
            admission_status=admission_status,
            offset_rgb=offset_rgb,
            scale_rgb=(1.0, 1.0, 1.0),
            weight=weight,
            valid_support_px=int(support_px[i]),
            common_support_px=int(max_common_px[i]),
            uncertainty_rgb=uncertainty_rgb,
            component_id=comp_id,
            noise_resolution_ds=1,
            exclusion_detail=exclusion_detail,
        ))
    if prog_enabled:
        progress.end("finalize", done=n, total=n, detail="plan_finalized")

    # ------------------------------------------------------------------
    # Provenance (scientific identity only; no layout/execution keys).
    # ------------------------------------------------------------------
    cycle_max_all = 0.0
    cycle_rms_all = 0.0
    if diag_components:
        cycle_max_all = float(max(d["cycle_closure_max_abs"] for d in diag_components))
        cycle_rms_all = float(np.sqrt(np.mean(np.square(
            [d["cycle_closure_rms"] for d in diag_components]
        ))))

    solver_diagnostics = {
        "parameters_tag": str(parameters_tag),
        "zone_step_px": int(zone_step_px),
        "zone_pad_px": int(zone_pad_px),
        "n_frames": int(n),
        "n_frames_with_support": int(len(nodes_with_support)),
        "n_zones_total": int(n_zones_total),
        "n_zones_anchored": int(n_zones_anchored),
        "n_zones_unanchored": int(n_zones_unanchored),
        "n_unique_zone_anchors": int(n_unique_zone_anchors),
        "n_tier1_hub_edges": int(len(tier1_pairs)),
        "n_tier2_anchor_edges": int(len(tier2_pairs)),
        "n_tier3_rescue_edges": int(len(tier3_pairs)),
        "n_used_edges": int(len(kept_edges)),
        "n_components": int(len(diag_components)),
        "n_disconnected_singletons": int(len(singleton_nodes)),
        "cycle_closure_max_abs": cycle_max_all,
        "cycle_closure_rms": cycle_rms_all,
        "components": diag_components,
    }

    if _stream is not None:
        _masks_h.update(struct.pack(
            "<d", float(saturation_adu) if saturation_adu is not None else _NO_SATURATION,
        ))
        source_aggregate_sha256 = _src_agg_h.hexdigest()
        masks_sha256 = _masks_h.hexdigest()
    else:
        source_aggregate_sha256 = _digest_source_aggregate(frame_list)
        masks_sha256 = _digest_masks(frame_list, saturation_adu)

    provenance: dict = {
        "kind": "solved_hybrid_two_pass",
        "source_aggregate_sha256": source_aggregate_sha256,
        "parameters_sha256": _digest_parameters(
            zone_step_px, zone_pad_px, saturation_adu,
            sky_origin_yx, sky_shape_hw, parameters_tag,
        ),
        "masks_sha256": masks_sha256,
        "frame_weight_estimator": "canonical_noise_variance_v1",
        "solver_diagnostics": solver_diagnostics,
    }
    if relative_photometry_sha256 is not None:
        provenance["relative_photometry_sha256"] = str(relative_photometry_sha256)

    plan = PhotometricPlan(
        strategy="hybrid_two_pass",
        entries=tuple(entries),
        provenance=provenance,
    )
    return validate_photometric_plan(plan)


# ---------------------------------------------------------------------------
# r137-disciplined native-common-pixel downsampling comparison helper
# ---------------------------------------------------------------------------

def measure_pair_offset_downsampled(
    frame_u: np.ndarray,
    valid_u: np.ndarray,
    frame_v: np.ndarray,
    valid_v: np.ndarray,
    *,
    ds: int = 2,
    mode: str = "common_native_mask",
) -> np.ndarray:
    """Measure the pairwise RGB sky offset at ``ds`` downsampling.

    Pure scientific helper proving the ``ZM-550-PROTOCOL`` / ``r137`` rule for
    any future Pass-1 downsampling study (``ds >= 1``,
    ``mode in ("common_native_mask", "independent_masks")``).

    ``common_native_mask`` (THE ONLY VALID METHOD) builds the common native mask
    at ``ds = 1`` FIRST, then block-averages ``u`` and ``v`` ONLY over the common
    pixels inside each ``ds x ds`` block. ``independent_masks`` (diagnostic
    anti-pattern) block-averages ``u`` and ``v`` over their own masks
    independently, demonstrating the ``r137`` gradient bias when masks differ
    within a block.

    Returns a 3-channel ``sigma_clipped_stats`` mean of ``(u_ds - v_ds)``.
    """
    u = np.asarray(frame_u, dtype=np.float64)
    v = np.asarray(frame_v, dtype=np.float64)
    vu = np.asarray(valid_u, dtype=bool)
    vv = np.asarray(valid_v, dtype=bool)

    if u.ndim != 3 or u.shape[2] != 3:
        raise ValueError(f"frame_u must be (H, W, 3), got shape {u.shape}")
    if v.shape != u.shape:
        raise ValueError(f"frame_v shape {v.shape} != frame_u shape {u.shape}")
    if vu.shape != u.shape[:2]:
        raise ValueError(f"valid_u shape {vu.shape} != frame_u spatial shape {u.shape[:2]}")
    if vv.shape != u.shape[:2]:
        raise ValueError(f"valid_v shape {vv.shape} != frame_v spatial shape {u.shape[:2]}")

    if isinstance(ds, bool) or not isinstance(ds, (int, np.integer)) or int(ds) < 1:
        raise ValueError(f"ds must be an int >= 1, got {ds!r}")
    ds = int(ds)

    if mode not in ("common_native_mask", "independent_masks"):
        raise ValueError(
            f"mode must be 'common_native_mask' or 'independent_masks', got {mode!r}"
        )

    H, W = u.shape[:2]
    Hc = (H // ds) * ds
    Wc = (W // ds) * ds
    u = u[:Hc, :Wc]
    v = v[:Hc, :Wc]
    vu = vu[:Hc, :Wc]
    vv = vv[:Hc, :Wc]

    finite_u = np.all(np.isfinite(u), axis=-1)
    finite_v = np.all(np.isfinite(v), axis=-1)

    nbh = Hc // ds
    nbw = Wc // ds

    if mode == "common_native_mask":
        common = vu & vv & finite_u & finite_v
        if int(np.count_nonzero(common)) < MIN_PHOTOMETRIC_COMMON_PX:
            raise ValueError(
                f"common native mask has {int(np.count_nonzero(common))} px < "
                f"{MIN_PHOTOMETRIC_COMMON_PX}"
            )
        u_blocks = u.reshape(nbh, ds, nbw, ds, 3)
        v_blocks = v.reshape(nbh, ds, nbw, ds, 3)
        c_blocks = common.reshape(nbh, ds, nbw, ds)
        count = c_blocks.sum(axis=(1, 3))
        u_sum = np.where(c_blocks[..., None], u_blocks, 0.0).sum(axis=(1, 3))
        v_sum = np.where(c_blocks[..., None], v_blocks, 0.0).sum(axis=(1, 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            u_ds = u_sum / count[..., None]
            v_ds = v_sum / count[..., None]
        valid_blocks = count >= 1
        diff = (u_ds - v_ds)[valid_blocks]
    else:  # independent_masks
        u_valid = vu & finite_u
        v_valid = vv & finite_v
        u_blocks = u.reshape(nbh, ds, nbw, ds, 3)
        v_blocks = v.reshape(nbh, ds, nbw, ds, 3)
        uv_blocks = u_valid.reshape(nbh, ds, nbw, ds)
        vv_blocks = v_valid.reshape(nbh, ds, nbw, ds)
        u_count = uv_blocks.sum(axis=(1, 3))
        v_count = vv_blocks.sum(axis=(1, 3))
        u_sum = np.where(uv_blocks[..., None], u_blocks, 0.0).sum(axis=(1, 3))
        v_sum = np.where(vv_blocks[..., None], v_blocks, 0.0).sum(axis=(1, 3))
        with np.errstate(divide="ignore", invalid="ignore"):
            u_ds = u_sum / u_count[..., None]
            v_ds = v_sum / v_count[..., None]
        both = (u_count >= 1) & (v_count >= 1)
        diff = (u_ds - v_ds)[both]

    result = np.empty(3, dtype=np.float64)
    for c in range(3):
        mean, _med, _std = sigma_clipped_stats(
            diff[:, c], sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
        )
        result[c] = float(mean)
    return result