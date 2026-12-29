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

import hashlib
import struct
from collections import deque
from typing import Sequence

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.optimize import lsq_linear
from scipy.sparse import csc_matrix, diags, eye, vstack
from scipy.sparse.linalg import splu

from zemosaic.core.canonical_stacking import _compute_min_common, _noise_stats
from zemosaic.core.zegrid.cell_offset import recenter_offsets_to_zero_point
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


def _highpass_var_ds1(lum: np.ndarray, pv: np.ndarray) -> float:
    """Intrinsic single-frame 2nd-order finite-difference high-pass variance.

    Robusly estimates the per-pixel noise variance of a plane by sigma-clipping
    the (normalized) 2nd-order finite differences along x and y, which removes
    smooth gradients / large diffuse structure. Returns ``NaN`` when no valid
    difference is available.
    """
    mx = pv[:, :-2] & pv[:, 1:-1] & pv[:, 2:]
    my = pv[:-2, :] & pv[1:-1, :] & pv[2:, :]
    parts = []
    if bool(np.any(mx)):
        parts.append((lum[:, :-2] - 2.0 * lum[:, 1:-1] + lum[:, 2:])[mx] / np.sqrt(6.0))
    if bool(np.any(my)):
        parts.append((lum[:-2, :] - 2.0 * lum[1:-1, :] + lum[2:, :])[my] / np.sqrt(6.0))
    if not parts:
        return float("nan")
    diffs = np.concatenate(parts)
    _m, _med, std = sigma_clipped_stats(diffs, sigma_lower=3.0, sigma_upper=3.0, maxiters=5)
    if not np.isfinite(std) or float(std) < 0.0:
        return float("nan")
    return float(std) ** 2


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
        if _stream is None:
            return _slice(i, bbox)
        return _stream.read_frame(i, bbox)

    def _read_c(i: int, bbox: tuple[int, int, int, int]):
        """Step-C read: one pair at a time, cache-eligible in the stream."""
        if _stream is None:
            return _slice(i, bbox)
        return _stream.read_crop(i, bbox)

    # Incremental scientific digests (streaming only): byte-identical to
    # ``_digest_source_aggregate`` / ``_digest_masks`` over the same frame order.
    if _stream is not None:
        _src_agg_h = hashlib.sha256()
        _masks_h = hashlib.sha256()

    # ------------------------------------------------------------------
    # Per-frame support, photometric mask and noise weights (full resolution).
    # ------------------------------------------------------------------
    support_px = np.zeros(n, dtype=np.int64)
    phot_valid: list[np.ndarray] = []
    weight_ok = [False] * n
    weight_reason: list[str] = [""] * n
    frame_weight = np.zeros(n, dtype=np.float64)
    _hp_rgb_var = np.full(n, np.nan, dtype=np.float64)

    data = valid = lum = valid_i = None
    for i in range(n):
        # Release every previous-frame plane reference BEFORE the next Step-A
        # read (including when the previous frame had zero support).
        data = valid = lum = valid_i = None
        data, valid = _read_a(i, bboxes[i])
        if _stream is not None:
            _src_agg_h.update(str(frame_ids[i]).encode("utf-8"))
            _src_agg_h.update(struct.pack(
                "<4i", bboxes[i][0], bboxes[i][1], bboxes[i][2], bboxes[i][3],
            ))
            _src_agg_h.update(
                np.ascontiguousarray(np.asarray(data, dtype=np.float32)).tobytes()
            )
            _masks_h.update(
                np.ascontiguousarray(np.asarray(valid, dtype=np.bool_)).tobytes()
            )
        valid_i = np.asarray(valid, dtype=bool) & np.all(np.isfinite(data), axis=-1)
        support_px[i] = int(np.count_nonzero(valid_i))
        if support_px[i] == 0:
            phot_valid.append(np.zeros_like(valid_i))
            data = valid = lum = valid_i = None
            continue
        if sat is not None:
            pv = valid_i & np.all(data < sat, axis=-1)
        else:
            pv = valid_i
        phot_valid.append(pv)
        lum = _luminance_plane(data)
        # Intrinsic single-frame high-pass noise prior, expressed in the same
        # per-channel ADU^2 units as the pairwise edge variance (mean over RGB).
        hp_var_c = [
            _highpass_var_ds1(data[..., c].astype(np.float64), pv)
            for c in range(3)
        ]
        _hp_rgb_var[i] = float(np.mean(hp_var_c))
        med, sigma, reason = _noise_stats(lum, pv)
        if reason is None:
            frame_weight[i] = 1.0 / (float(sigma) ** 2)
            weight_ok[i] = True
        elif (int(np.count_nonzero(pv)) >= MIN_PHOTOMETRIC_COMMON_PX
              and bool(np.isfinite(lum[pv]).all())
              and float(np.std(lum[pv])) == 0.0):
            # Exact flat zero-noise fallback: unit weight, never excluded.
            frame_weight[i] = 1.0
            weight_ok[i] = True
        else:
            weight_reason[i] = str(reason)

    # NIT-2: release the final full-resolution frame plane references.
    data = valid = lum = valid_i = None

    # ------------------------------------------------------------------
    # Sky/canvas bbox candidate overlaps: certified >= min_common (>= 256).
    # ------------------------------------------------------------------

    def _min_common(u: int, v: int) -> int:
        return _compute_min_common(int(support_px[u]), int(support_px[v]))

    candidates: list[tuple[int, int, int, int, int, int, int]] = []
    for u in range(n):
        if support_px[u] == 0:
            continue
        uy0, uy1, ux0, ux1 = bboxes[u]
        for v in range(u + 1, n):
            if support_px[v] == 0:
                continue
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
            common_uv = (phot_valid[u][iy0 - uy0:iy1 - uy0, ix0 - ux0:ix1 - ux0]
                         & phot_valid[v][iy0 - vy0:iy1 - vy0, ix0 - vx0:ix1 - vx0])
            n_common = int(np.count_nonzero(common_uv))
            if n_common >= min_req:
                candidates.append((n_common, u, v, iy0, iy1, ix0, ix1))

    # Parsimonious top-k pruning: up to top_k incident candidates per frame
    # (ties broken by (u, v)), largest n_common first.
    incident: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {}
    for cand in candidates:
        incident.setdefault(cand[1], []).append(cand)
        incident.setdefault(cand[2], []).append(cand)
    selected: set[tuple[int, int]] = set()
    for lst in incident.values():
        lst.sort(key=lambda c: (-c[0], c[1], c[2]))
        for cand in lst[:top_k]:
            selected.add((cand[1], cand[2]))

    # Union-Find over the selected edges, then rescue: any remaining certified
    # candidate (descending n_common) merging two distinct sets is added, so
    # top-k pruning can never disconnect two acquisitions with a certified link.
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

    for (u, v) in selected:
        union(u, v)

    used_edges: list[tuple[int, int, int, int, int, int, int]] = []
    for (u, v) in sorted(selected):
        for cand in candidates:
            if cand[1] == u and cand[2] == v:
                used_edges.append(cand)
                break
    remaining = [c for c in candidates if (c[1], c[2]) not in selected]
    remaining.sort(key=lambda c: (-c[0], c[1], c[2]))
    for cand in remaining:
        n_common, u, v = cand[0], cand[1], cand[2]
        if find(u) != find(v):
            union(u, v)
            used_edges.append(cand)

    # ------------------------------------------------------------------
    # Pairwise robust RGB sky-difference observations on native common pixels.
    # delta_uv[c] satisfies b_v[c] - b_u[c] == delta_uv[c].
    # ------------------------------------------------------------------
    edge_delta: dict[tuple[int, int], np.ndarray] = {}
    edge_weight: dict[tuple[int, int], np.ndarray] = {}
    edge_ncommon: dict[tuple[int, int], int] = {}
    edge_var: dict[tuple[int, int], float] = {}
    kept_edges: list[tuple[int, int, int, int, int, int, int]] = []

    def _pair_observation(cand):
        """Measure one pair on its exact intersection; release crops on exit."""
        n_common, u, v, iy0, iy1, ix0, ix1 = cand
        uy0, _uy1, ux0, _ux1 = bboxes[u]
        vy0, _vy1, vx0, _vx1 = bboxes[v]
        u_data = u_valid = v_data = v_valid = None
        u_crop = v_crop = common = diff = None
        try:
            u_data, u_valid = _read_c(u, (iy0, iy1, ix0, ix1))
            v_data, v_valid = _read_c(v, (iy0, iy1, ix0, ix1))
            u_crop = np.asarray(u_data, dtype=np.float64)
            v_crop = np.asarray(v_data, dtype=np.float64)
            common = (phot_valid[u][iy0 - uy0:iy1 - uy0, ix0 - ux0:ix1 - ux0]
                      & phot_valid[v][iy0 - vy0:iy1 - vy0, ix0 - vx0:ix1 - vx0])
            delta = np.empty(3, dtype=np.float64)
            w = np.empty(3, dtype=np.float64)
            stds = np.empty(3, dtype=np.float64)
            ok = True
            for c in range(3):
                diff = (u_crop[common, c] - v_crop[common, c]).astype(np.float64)
                mean, _med, std = sigma_clipped_stats(
                    diff, sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
                )
                if not (np.isfinite(mean) and np.isfinite(std)):
                    ok = False
                    break
                delta[c] = float(mean)
                stds[c] = float(std)
                w[c] = float(n_common) / max(float(std) ** 2, 1.0e-6)
            if not ok:
                return None  # drop the edge (masked / non-finite statistics)
            # Scalar sky-noise observation on the native common pixels (signal
            # cancels in the difference): mean per-channel diff variance.
            edge_var_value = float(np.mean(stds * stds))
            return delta, w, edge_var_value
        finally:
            u_data = u_valid = v_data = v_valid = None
            u_crop = v_crop = common = diff = None

    for cand in used_edges:
        u, v = cand[1], cand[2]
        obs = _pair_observation(cand)
        if obs is None:
            continue
        delta, w, edge_var_value = obs
        edge_delta[(u, v)] = delta
        edge_weight[(u, v)] = w
        edge_ncommon[(u, v)] = cand[0]
        edge_var[(u, v)] = edge_var_value
        kept_edges.append(cand)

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
            n_unsat = int(np.count_nonzero(phot_valid[0]))
            if n_unsat >= MIN_PHOTOMETRIC_COMMON_PX:
                max_common_px[0] = n_unsat
            else:
                singleton_nodes.add(0)

    diag_components: list[dict] = []
    comp_index = 0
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

    # ------------------------------------------------------------------
    # Scalar sky-noise per frame (signal-cancelling): solve
    #     sigma_u^2 + sigma_v^2 == edge_var[(u, v)]
    # over each connected component's certified edges. The signal (gradient /
    # diffuse nebulosity / stars) cancels in the pairwise difference, so this is
    # the honest full-resolution noise-variance weight the protocol's ``weight``
    # field and the ``noise_variance`` stacking contract require. Frames with no
    # certified edge (n == 1 or excluded) keep their single-frame fallback.
    # ------------------------------------------------------------------
    noise_sq = np.full(n, np.nan, dtype=np.float64)
    for comp in components:
        if len(comp) == 1 and n > 1:
            continue
        comp_nodes = list(comp)
        pos = {i: p for p, i in enumerate(comp_nodes)}
        comp_edges = [e for e in kept_edges if e[1] in pos and e[2] in pos]
        if not comp_edges:
            continue
        k = len(comp_nodes)
        m = len(comp_edges)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        y_noise = np.zeros(m, dtype=np.float64)
        for r, cand in enumerate(comp_edges):
            _nc, u, v = cand[0], cand[1], cand[2]
            rows.append(r)
            cols.append(pos[u])
            data.append(1.0)
            rows.append(r)
            cols.append(pos[v])
            data.append(1.0)
            y_noise[r] = edge_var[(u, v)]
        # Exact noise-free scene: clean unit weights (no float32 rounding gain).
        if float(np.max(y_noise)) <= 1.0e-6:
            for i in comp_nodes:
                noise_sq[i] = 1.0
            continue
        A_noise = csc_matrix((data, (rows, cols)), shape=(m, k), dtype=np.float64)
        # Per-frame regularizer prior (same ADU^2 units as edge_var). Falls back to
        # half the measured median pairwise variance when the single-frame prior
        # is unavailable (flat / insufficient high-pass support).
        s_prior = np.array([
            float(_hp_rgb_var[i])
            if (np.isfinite(_hp_rgb_var[i]) and _hp_rgb_var[i] > 0.0)
            else float(np.median(y_noise)) * 0.5
            for i in comp_nodes
        ], dtype=np.float64)
        alpha_reg = 1.0e-2
        A_reg = vstack([A_noise, np.sqrt(alpha_reg) * eye(k, format="csc")], format="csc")
        y_reg = np.concatenate([y_noise, np.sqrt(alpha_reg) * s_prior])
        lb = np.maximum(0.05 * s_prior, 1.0e-4)
        res_lsq = lsq_linear(A_reg, y_reg, bounds=(lb, np.inf), method="trf", lsmr_tol=1.0e-8)
        for i in comp_nodes:
            noise_sq[i] = float(res_lsq.x[pos[i]])

    # ------------------------------------------------------------------
    # Build the frozen plan entries.
    # ------------------------------------------------------------------
    entries = []
    for i in range(n):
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
                exclusion_detail=weight_reason[i] or "disconnected_singleton",
            ))
            continue
        comp_id = comp_id_of.get(i)
        if weight_ok[i]:
            admission_status = ADMISSION_ADMITTED
            if np.isfinite(noise_sq[i]):
                weight = float(1.0 / noise_sq[i])
            else:
                weight = float(frame_weight[i])
            offset_rgb = tuple(float(v) for v in b_global[i])
            uncertainty_rgb = tuple(float(v) for v in sigma_global[i])
            exclusion_detail = ""
        else:
            admission_status = ADMISSION_EXCLUDED_WEIGHTING
            weight = 0.0
            offset_rgb = tuple(float(v) for v in b_global[i])
            uncertainty_rgb = tuple(float(v) for v in sigma_global[i])
            exclusion_detail = weight_reason[i] or "weighting_failed"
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
        "n_certified_candidates": int(len(candidates)),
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
