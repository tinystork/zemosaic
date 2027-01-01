"""ZM-550-M2a — minimal sparse direct acquisition-graph solver (D2, ds = 1).

Pure, deterministic, full-resolution (``ds = 1``) solver producing a frozen
:class:`zemosaic.core.zegrid.photometric_plan.PhotometricPlan` with
``strategy="global_graph"``.

Model (per channel ``c``, additive sky offsets): for every certified overlap
between acquisitions ``u`` and ``v``,

    b_v[c] - b_u[c] == delta_uv[c]

with ``delta_uv`` the robust (3-sigma clipped) mean of the per-pixel RGB sky
difference measured on the exact native common pixels. The offsets are solved by
weighted least squares over the sparse incidence graph with a per-component
gauge anchor, factored once per component with
``scipy.sparse.csc_matrix`` + ``scipy.sparse.linalg.splu`` (no dense
``O(N^2)`` normal equations). Offsets are finally recentered onto the
support-weighted zero point via
:func:`zemosaic.core.zegrid.cell_offset.recenter_offsets_to_zero_point`
(M1 gauge invariance).

Public contract:
    solve_global_graph_photometric_plan(frames, ...) -> PhotometricPlan
"""

from __future__ import annotations

import contextlib
import hashlib
import struct
import time
from collections import deque
from typing import Sequence

import numpy as np
from scipy.sparse import csc_matrix, diags, eye, vstack
from scipy.sparse.linalg import splu

from zemosaic.core.canonical_stacking import _compute_min_common
from zemosaic.core.zegrid.cell_offset import recenter_offsets_to_zero_point
from zemosaic.core.zegrid.photometric_pair_kernel import measure_pair_observation
from zemosaic.core.zegrid.photometric_pair_dispatch import run_ordered_edges
from zemosaic.core.zegrid.photometric_plan import (
    AcquisitionPhotometricEntry,
    ADMISSION_ADMITTED,
    ADMISSION_EXCLUDED_DISCONNECTED,
    ADMISSION_EXCLUDED_WEIGHTING,
    ADMISSION_EXCLUDED_ZERO_SUPPORT,
    MIN_PHOTOMETRIC_COMMON_PX,
    PhotometricPlan,
    plan_sha256,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_packed_mask import PackedPhotometricMask
from zemosaic.core.zegrid.photometric_progress import Pass1Progress
from zemosaic.core.zegrid.photometric_stream_edges import StreamingEdgeSelector
from zemosaic.core.zegrid.photometric_weight_pass import measure_historical_weight_pass

__all__ = ["solve_global_graph_photometric_plan"]

# Rec.709 luminance coefficients (mirrors zemosaic.core.canonical_stacking).
_REC709_R = 0.2126
_REC709_G = 0.7152
_REC709_B = 0.0722

# Deterministic Rademacher-probe seed for the large-component uncertainty fallback.
_RADEMACHER_SEED = 20261228

# Saturation sentinel packed into the masks digest when saturation_adu is None.
_NO_SATURATION = -1.0


def _luminance_plane(frame: np.ndarray) -> np.ndarray:
    """Rec.709 luminance plane of an (H, W, 3) frame; 2-D frames pass through."""
    a = np.asarray(frame, dtype=np.float64)
    if a.ndim == 2:
        return a
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"frame must be (H, W) or (H, W, 3), got shape {a.shape}")
    return (_REC709_R * a[:, :, 0]
            + _REC709_G * a[:, :, 1]
            + _REC709_B * a[:, :, 2])


def _digest_source_aggregate(frames: Sequence) -> str:
    """SHA-256 over frame_id, bbox and float32 data bytes, in frame order."""
    h = hashlib.sha256()
    for f in frames:
        h.update(str(f.frame_id).encode("utf-8"))
        h.update(struct.pack("<4i", int(f.bbox[0]), int(f.bbox[1]), int(f.bbox[2]), int(f.bbox[3])))
        h.update(np.ascontiguousarray(np.asarray(f.data, dtype=np.float32)).tobytes())
    return h.hexdigest()


def _digest_masks(frames: Sequence, saturation_adu: float | None) -> str:
    """SHA-256 over validity masks plus the saturation threshold."""
    h = hashlib.sha256()
    for f in frames:
        h.update(np.ascontiguousarray(np.asarray(f.valid, dtype=np.bool_)).tobytes())
    sat = float(saturation_adu) if saturation_adu is not None else _NO_SATURATION
    h.update(struct.pack("<d", sat))
    return h.hexdigest()


def _digest_parameters(top_k: int, saturation_adu: float | None, parameters_tag: str) -> str:
    """SHA-256 over the solver's scalar parameters."""
    h = hashlib.sha256()
    h.update(str(int(top_k)).encode("utf-8"))
    sat = float(saturation_adu) if saturation_adu is not None else _NO_SATURATION
    h.update(struct.pack("<d", sat))
    h.update(str(parameters_tag).encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

def solve_global_graph_photometric_plan(
    frames: Sequence,
    *,
    top_k: int = 6,
    saturation_adu: float | None = 64000.0,
    relative_photometry_sha256: str | None = None,
    parameters_tag: str = "d2-global-graph-v1",
    _stream=None,
    pass1_progress=None,
):
    """Solve the global acquisition graph photometric plan at full resolution.

    Parameters
    ----------
    frames:
        Sequence of :class:`AlignedFrameCrop` (unique ``frame_id``, non-empty).
    top_k:
        Max certified incident edges kept per frame before Union-Find rescue
        (>= 1).
    saturation_adu:
        Pixels at/above this level are excluded from photometry (None disables).
    relative_photometry_sha256:
        Optional relative-photometry digest forwarded to provenance (must be
        None or a non-empty str).
    parameters_tag:
        Solver parameters tag bound into provenance.

    Returns
    -------
    PhotometricPlan
        Frozen, content-addressed plan (strategy ``"global_graph"``).
    """
    frame_list = list(frames)
    n = len(frame_list)
    if n < 1:
        raise ValueError("frames is empty")
    frame_ids = [str(f.frame_id) for f in frame_list]
    if len(set(frame_ids)) != n:
        raise ValueError("frames contains duplicate frame_id values")
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValueError(f"top_k must be an int >= 1, got {top_k!r}")
    top_k = int(top_k)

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

    # Canvas bboxes (computed up-front so the streaming path can read each
    # frame's full footprint bbox in Step A).
    bboxes = [tuple(int(v) for v in f.bbox) for f in frame_list]  # (y0, y1, x0, x1)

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


    # Incremental scientific digests (streaming only): byte-identical to
    # ``_digest_source_aggregate`` / ``_digest_masks`` over the same frame order.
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
    # Sky/canvas bbox candidate overlaps: certified >= min_common (>= 256).
    # ------------------------------------------------------------------

    def _min_common(u: int, v: int) -> int:
        return _compute_min_common(int(support_px[u]), int(support_px[v]))

    selector = StreamingEdgeSelector(
        n, top_k, block_size=max(4096, n),
    )
    if prog_enabled:
        _n_supported = int(np.count_nonzero(support_px > 0))
        _cand_total = _n_supported * (_n_supported - 1) // 2
        _cand_done = 0
        progress.start(
            "graph_candidates", total=_cand_total,
            detail="B candidate overlap scan",
        )
    for u in range(n):
        if support_px[u] == 0:
            continue
        uy0, uy1, ux0, ux1 = bboxes[u]
        for v in range(u + 1, n):
            if support_px[v] == 0:
                continue
            if prog_enabled:
                _cand_done += 1
                progress.progress(
                    "graph_candidates", _cand_done,
                    total=_cand_total, item=(u, v),
                )
            vy0, vy1, vx0, vx1 = bboxes[v]
            iy0 = max(uy0, vy0)
            iy1 = min(uy1, vy1)
            ix0 = max(ux0, vx0)
            ix1 = min(ux1, vx1)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            min_req = _min_common(u, v)
            if (iy1 - iy0) * (ix1 - ix0) < min_req:
                continue
            n_common = phot_valid[u].intersection_count(
                phot_valid[v], (iy0, iy1, ix0, ix1),
            )
            if n_common >= min_req:
                selector.add((n_common, u, v, iy0, iy1, ix0, ix1))
    _n_certified = selector.candidates_added
    if prog_enabled:
        progress.end(
            "graph_candidates", done=_cand_done, total=_cand_total,
            detail=f"certified_candidates={_n_certified}",
        )

    # Streaming top-k selection plus union-find rescue: finish() returns the
    # selected candidates ordered by (u, v), then the rescue candidates in
    # strict priority order. No O(E) candidate list/pair set is retained.
    selected, rescue = selector.finish()
    del selector

    used_edges: list[tuple[int, int, int, int, int, int, int]] = []
    if prog_enabled:
        _select_done = 0
        progress.start(
            "graph_select", total=len(selected),
            detail="B top-k edge selection",
        )
    for cand in selected:
        if prog_enabled:
            _select_done += 1
            progress.progress(
                "graph_select", _select_done,
                total=len(selected), item=(cand[1], cand[2]),
            )
        used_edges.append(cand)
    if prog_enabled:
        progress.end(
            "graph_select", done=_select_done, total=len(selected),
            detail=f"selected_edges={len(selected)}",
        )
    if prog_enabled:
        _rescue_done = 0
        progress.start(
            "graph_rescue", total=len(rescue),
            detail="B union-find rescue",
        )
    for cand in rescue:
        if prog_enabled:
            _rescue_done += 1
            progress.progress(
                "graph_rescue", _rescue_done,
                total=len(rescue), item=(cand[1], cand[2]),
            )
        used_edges.append(cand)
    if prog_enabled:
        progress.end(
            "graph_rescue", done=_rescue_done, total=len(rescue),
            detail=f"used_edges={len(used_edges)}",
        )

    # ------------------------------------------------------------------
    # Pairwise robust RGB sky-difference observations on native common pixels.
    # delta_uv[c] satisfies b_v[c] - b_u[c] == delta_uv[c].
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
    edge_set = set()
    for cand in kept_edges:
        u, v = cand[1], cand[2]
        adj[u].append(v)
        adj[v].append(u)
        edge_set.add((u, v))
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

    # Frames with support > 0 but degree 0 are singletons: excluded as
    # disconnected (no fabricated bridge), unless they are the only frame.
    # ------------------------------------------------------------------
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

    # Mark disconnected singletons (support > 0, degree 0, more than one frame).
    singleton_nodes: set[int] = set()
    if n > 1:
        for comp in components:
            if len(comp) == 1:
                singleton_nodes.add(comp[0])
    else:
        # NIT-1: lone-frame policy (n == 1). A lone frame with enough unsaturated
        # self-support satisfies common_support_px >= 256; otherwise it is a
        # clean disconnected singleton (insufficient photometric support).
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
            1 for comp in components if not (len(comp) == 1 and n > 1)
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
        # Only multi-frame components (or the lone frame when n == 1) are solved.
        if len(comp) == 1 and n > 1:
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

        # F1: support-weighted zero-point recentering operator weights
        # T = I - 1 p^T, p = support_w / sum(support_w) (the SAME weights used by
        # recenter_offsets_to_zero_point below). Needed to propagate the
        # anchor-eliminated covariance Sigma_0 into the published recentered gauge.
        raw_p = np.array([float(support_px[i]) for i in nodes], dtype=np.float64)
        p_sum = float(np.sum(raw_p))
        if np.isfinite(p_sum) and p_sum > 0.0:
            p_vec = raw_p / p_sum
        else:
            p_vec = np.full(len(nodes), 1.0 / len(nodes), dtype=np.float64)
        p_free = np.array([p_vec[node_position[i]] for i in free], dtype=np.float64)
        uncertainty_method = ""

        comp_edges = [cand for cand in kept_edges if cand[1] in node_position and cand[2] in node_position]
        comp_edges.sort(key=lambda c: (c[1], c[2]))
        m = len(comp_edges)

        # Sparse incidence matrix (n_comp_edges x nf), CSC, built ONCE.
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

        # Spanning tree (BFS from anchor, deterministic order) for cycle closure.
        # edge_delta keys are stored ordered (u < v): delta = b_v - b_u.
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
                w_c = np.array([edge_weight[(cand[1], cand[2])][c] for cand in comp_edges], dtype=np.float64)
                delta_c = np.array([edge_delta[(cand[1], cand[2])][c] for cand in comp_edges], dtype=np.float64)

                W_c = diags(w_c, format="csc")
                L_c = (A.T @ W_c @ A).tocsc()
                lu = splu(L_c)
                rhs = A.T @ (w_c * delta_c)
                if nf > 0:
                    sol = lu.solve(rhs)
                    for j, i in enumerate(free):
                        comp_offsets[node_position[i], c] = float(sol[j])
                # anchor row stays exactly 0.0

                # Uncertainty: diagonal of the RECENTERED covariance T Sigma_0 T^T
                # (F1). Sigma_0 is the anchor-eliminated covariance (0 on anchor,
                # L_c^{-1} on free); T = I - 1 p^T. Exact O(1)-extra-solve formula:
                #   diag(T Sigma_0 T^T)_free = diag(Sigma_0)_free - 2 u_free + s_quad
                #   diag(T Sigma_0 T^T)_anchor = s_quad
                # with u_free = (Sigma_0 p)_free = lu.solve(p_free) and
                # s_quad = p^T Sigma_0 p = p_free^T u_free.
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

                # Weighted edge residual RMS.
                if m > 0 and nf > 0:
                    # pred[r] = b_v - b_u for edge r (anchor column is zero).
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

        # Cycle closure residuals over spanning-tree chords.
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

        # M1: recenter component offsets onto the support-weighted zero point.
        comp_offsets_rec, _gauge = recenter_offsets_to_zero_point(
            comp_offsets,
            [frame_ids[i] for i in nodes],
            weights=np.array([support_px[i] for i in nodes], dtype=np.float64),
        )
        for p, i in enumerate(nodes):
            b_global[i] = comp_offsets_rec[p]
        # Offsets AND uncertainties now both live in the recentered M1 gauge:
        # sigma_global was already propagated through T = I - 1 p^T (F1) above.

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
            f"summary=global_graph N={n} pairs={pair_done} "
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
        cycle_rms_all = float(np.sqrt(np.mean(np.square([d["cycle_closure_rms"] for d in diag_components]))))

    solver_diagnostics = {
        "parameters_tag": str(parameters_tag),
        "top_k": int(top_k),
        "n_frames": int(n),
        "n_frames_with_support": int(len(nodes_with_support)),
        "n_certified_candidates": int(_n_certified),
        "n_selected_edges": int(len(selected)),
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
        "kind": "solved_global_graph",
        "source_aggregate_sha256": source_aggregate_sha256,
        "parameters_sha256": _digest_parameters(top_k, saturation_adu, parameters_tag),
        "masks_sha256": masks_sha256,
        "frame_weight_estimator": "canonical_noise_variance_v1",
        "solver_diagnostics": solver_diagnostics,
    }
    if relative_photometry_sha256 is not None:
        provenance["relative_photometry_sha256"] = str(relative_photometry_sha256)

    plan = PhotometricPlan(
        strategy="global_graph",
        entries=tuple(entries),
        provenance=provenance,
    )
    return validate_photometric_plan(plan)


def _build_entry(
    *,
    frame_id: str,
    admission_status: str,
    offset_rgb: tuple[float, float, float],
    scale_rgb: tuple[float, float, float],
    weight: float,
    valid_support_px: int,
    common_support_px: int,
    uncertainty_rgb: tuple[float, float, float],
    component_id: str | None,
    noise_resolution_ds: int,
    exclusion_detail: str,
):
    return AcquisitionPhotometricEntry(
        frame_id=frame_id,
        admission_status=admission_status,
        offset_rgb=offset_rgb,
        scale_rgb=scale_rgb,
        weight=float(weight),
        valid_support_px=int(valid_support_px),
        common_support_px=(None if common_support_px is None else int(common_support_px)),
        uncertainty_rgb=uncertainty_rgb,
        component_id=component_id,
        noise_resolution_ds=int(noise_resolution_ds),
        exclusion_detail=exclusion_detail,
    )
