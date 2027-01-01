"""ZM-ZEGRID-MIXED-SCALES-20261222 — relative photometric normalization (opt-in).

Standalone extension that lets ZeGrid integrate heterogeneous LINEAR
acquisitions (e.g. raw CFA frames in ADU plus PixInsight RGB [0, 1] frames
from another instrument/site) under ONE explicit opt-in flag. It estimates a
MULTIPLICATIVE per-channel (R, G, B) coefficient per frame from the median
flux ratio of common NON-SATURATED stars in the overlapping zones, referenced
to ONE unique anchor frame. Coefficients are applied to the decoded frame
pixels exactly once; with the flag OFF this module is never armed and the
homogeneous pipeline stays bit-for-bit identical.

Design (proto ``.a2a-reports/.../c_prototype.py``, architecture
``feasibility_and_architecture.md``):

* **Anchor** — the first frame in stable (sorted-by-id) order is the unique
  photometric reference; its coefficients are exactly ``(1, 1, 1)`` and are
  NEVER estimated.
* **Linking** — every other frame is resolved by BFS over overlapping pairs:
  a direct link to the anchor when the pair satisfies the constraints, else a
  TRANSITIVE link through an already-resolved frame (factor(child) =
  factor(parent) * median(parent/child flux), i.e. the child factor brings
  the child to the anchor scale through its parent). No global graph solver:
  one anchor + direct/transitive overlaps only.
* **Constraints (fail closed)** — a pair is usable only when it has
  ``>= MIN_COMMON_STARS`` common stars in EVERY channel AND a footprint
  overlap fraction ``>= MIN_OVERLAP_FRACTION``. Any frame that cannot be
  linked to the anchor under these constraints makes the plan
  ``Unresolved``; the product wiring refuses the whole run explicitly.
* **Per-channel factor** — the ratio is estimated independently for R, G, B
  (different instruments/demosaics have a different colour response), with the
  robust median (MAD reported). Saturated stars are excluded before the
  ratio (linearity guard).
* **Apply once / noise** — ``apply_factors`` multiplies the decoded HWC
  float32 frame by the per-channel coefficients exactly once, BEFORE the
  gauge and the stack, so the existing inverse-variance weights and the
  kappa-sigma rejection measure the noise on the NORMALIZED data (equivalent
  to propagating sigma' = |a| * sigma; the two are never both applied).
* **Reproducibility / resume** — the plan serialises to a stable JSON block
  (``sha256`` over the canonical JSON of the rounded coefficients), is written
  into the run identity science parameters, the manifest and the journal; a
  resume reuses the frozen plan and never re-estimates, so a different factor
  is refused (identity mismatch).

Documented limitations (REWORK-1 r1, L1-L3 / P1):

* **L1 — clipping at zero** : a 0-1 frame whose floor was clipped at 0
  (PixInsight-style pedestal removal) biases the per-star flux ratio at low
  signal. This only matters in the UNDER-CONSTRAINED regime (few stars / low
  overlap), which this module REFUSES fail-closed; in the accepted regime the
  median over >= 30 UNIQUE stars is robust to such star-level outliers.
* **L2 — demosaic invariance scope** : the independent-SNR synthetic witness
  proves the noise behaviour for ONE IDENTICAL demosaic (the test's own
  bilinear kernel applied to both frames). The generalisation to a mixed
  OpenCV-vs-PixInsight product (raw CFA bilinear vs PixInsight debayer)
  rests on the REAL step-A measurements (``stepA_findings.md``: per-channel
  ratios flat vs magnitude, MAD ~25 % multi-field), NOT on the synthetic
  witness — the witness only rules out interpolation as the source of an
  apparent noise reduction.
* **L3 — saturation exclusion is per frame** : a star is excluded when its
  peak reaches 0.4 x the FRAME's own maximum (local threshold, scale-free).
  This is conservative (a bright star can never bias the ratio) but reduces
  ``n`` in bright-star fields — the guard simply refuses when ``n`` drops
  below 30 UNIQUE stars per channel.
* **P1 — anchor choice** : the anchor is the FIRST frame in stable
  frame-id order (deterministic and recorded, but otherwise arbitrary). All
  factors are RELATIVE to it; a different anchor yields different (still
  coherent) factors, and the frozen plan makes any resume unambiguous.

This module does NOT import any other ZeMosaic engine module (only numpy;
astropy is imported lazily inside the WCS-overlap helper), so it can be
imported and tested autonomously.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

SCHEMA = "zemosaic-zegrid-relative-photometry-v1"

#: Minimum number of common, non-saturated stars per channel (R AND G AND B)
#: required to accept an estimating pair (mission invariant 7).
MIN_COMMON_STARS = 30
#: Minimum footprint overlap fraction required to accept an estimating pair.
MIN_OVERLAP_FRACTION = 0.10
#: Cross-matching radius in pixels between the star lists of two frames.
MATCH_RADIUS_PX = 3.0
#: A star is "saturated" when its channel peak reaches this fraction of the
#: frame global maximum (excluded from the ratios, linearity guard).
SATURATION_FRACTION = 0.40
#: Detection threshold of a star candidate above the local sky, in sigma.
DETECTION_SIGMA = 5.0
#: Maximum stars retained per frame (brightest first).
MAX_STARS = 250
#: Margin (px) around the frame edges where no star is measured.
STAR_MARGIN_PX = 15
#: Decimal places kept on the coefficients (deterministic identity values).
COEFF_DECIMALS = 6
#: Maximum fraction of unresolved frames accepted as an explicit, bounded
#: exclusion in product mode (REWORK-11: <= 10 % allowed; > 10 % refuses
#: fail-closed to protect against split mosaic islands).
MAX_EXCLUDED_FRACTION = 0.10
#: Maximum BFS parent expansions per spatial sky bin on large corpora
#: (n_frames > _SPATIAL_BIN_CAP_MIN_FRAMES) — 1 primary + up to 4 backups.
_MAX_PARENTS_PER_SKY_BIN = 5
_SPATIAL_BIN_CAP_MIN_FRAMES = 128
#: Maximum number of unresolved frames that receive an exhaustive pairwise
#: refusal diagnostic (best_overlap / best_common_stars); beyond this cap,
#: remaining unresolved frames are still explicitly refused (fail-closed) with
#: a bounded summary note. Applies identically to build_plan and
#: build_plan_reference.
_MAX_DETAILED_REFUSALS = 64
#: Aperture photometry radii, as qualified in the prototype.
APERTURE_R = 5.0
APERTURE_SKY_R = 10.0

CHANNEL_NAMES = ("R", "G", "B")


class RelativePhotometryError(RuntimeError):
    """Base class for every explicit refusal of this extension."""


class UnderConstrainedError(RelativePhotometryError):
    """The photometric constraints (stars/overlap) are not satisfied.

    Raised by :meth:`RelativePhotometryPlan.assert_resolved`; the product
    wiring refuses the whole run (never a partial silent normalisation).
    """


# ---------------------------------------------------------------------------
# Star detection & photometry (ported from the qualified prototype)
# ---------------------------------------------------------------------------

_DEFAULT_SR_INT = int(APERTURE_SKY_R)
_DEFAULT_YY, _DEFAULT_XX = np.mgrid[
    -_DEFAULT_SR_INT:_DEFAULT_SR_INT + 1,
    -_DEFAULT_SR_INT:_DEFAULT_SR_INT + 1,
]
_DEFAULT_RR = np.hypot(_DEFAULT_XX, _DEFAULT_YY)
_DEFAULT_SKM = (_DEFAULT_RR >= APERTURE_R) & (_DEFAULT_RR <= APERTURE_SKY_R)
_DEFAULT_CM = _DEFAULT_RR <= APERTURE_R
_DEFAULT_SKM.setflags(write=False)
_DEFAULT_CM.setflags(write=False)


def aperture_flux(img2d, cx, cy, R: float = APERTURE_R,
                  sR: float = APERTURE_SKY_R):
    """Sky-subtracted aperture sum on ONE channel plane.

    ``R`` is the photometric radius, ``sR`` the sky annulus radius. Returns
    ``None`` when the annulus/aperture is too small locally.
    """
    H, W = img2d.shape
    sr = int(sR)
    icx = int(cx)
    icy = int(cy)
    x0 = max(0, icx - sr)
    x1 = min(W, icx + sr + 1)
    y0 = max(0, icy - sr)
    y1 = min(H, icy + sr + 1)
    box = img2d[y0:y1, x0:x1]
    if (
        R == APERTURE_R
        and sR == APERTURE_SKY_R
        and sr == _DEFAULT_SR_INT
        and cx == icx
        and cy == icy
        and x0 == icx - sr
        and x1 == icx + sr + 1
        and y0 == icy - sr
        and y1 == icy + sr + 1
    ):
        sky = float(np.median(box[_DEFAULT_SKM]))
        return float((box[_DEFAULT_CM] - sky).sum())
    r = int(R)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.hypot(xx - cx, yy - cy)
    skm = (rr >= r) & (rr <= sr)
    cm = rr <= r
    if int(skm.sum()) < 10 or int(cm.sum()) < 3:
        return None
    sky = float(np.median(box[skm]))
    return float((box[cm] - sky).sum())


def detect_stars(hwc, *, sat_frac: float = SATURATION_FRACTION,
                 det_sigma: float = DETECTION_SIGMA,
                 max_stars: int = MAX_STARS,
                 margin: int = STAR_MARGIN_PX):
    """Detect + measure NON-SATURATED stars on a decoded frame.

    Accepts BOTH layouts (REWORK-4 fix): the documented product layout HWC
    ``(H, W, 3)`` (what ``_decode_frame_hwc`` returns — the earlier releases
    misinterpreted it as ``(W, 3)`` in the product estimation path) and the
    synthetic CHW ``(3, H, W)`` used by the witnesses. A channel-last 3-D
    array is normalised to CHW first, so the whole function is layout-safe.

    Returns ``(pos, flux, peak)``:
      * ``pos``  ``(N, 2)`` float ``(x, y)`` pixel positions;
      * ``flux`` ``(N, 3)`` per-channel sky-subtracted aperture fluxes;
      * ``peak`` ``(N,)`` per-star peak value (max of the 5x5 box, all
        channels) used for the saturation exclusion.

    Deterministic: candidates are scanned in luminance-descending order with a
    stable sort; the first ``max_stars`` accepted are retained.
    """
    img = np.asarray(hwc, dtype=np.float64)
    if img.ndim == 2:
        img = img[None, ...]
    elif img.ndim == 3 and img.shape[2] == 3:
        img = np.moveaxis(img, -1, 0)  # HWC -> CHW (channel-last layout)
    # now CHW (C, H, W); a (3, H, 3) ambiguity resolves to HWC by contract
    H, W = img.shape[1], img.shape[2]
    lum = img.mean(axis=0)
    sky = float(np.median(lum))
    noise = 1.4826 * float(
        np.median(np.abs(np.diff(lum, axis=1)))
    ) / np.sqrt(2.0)
    if noise <= 0.0 or not np.isfinite(noise):
        noise = 1.0e-12
    thresh = sky + det_sigma * noise
    m_int = math.floor(float(margin))
    if (
        m_int >= 1
        and float(margin) == m_int
        and H > 2 * (m_int + 1)
        and W > 2 * (m_int + 1)
        and bool(np.isfinite(lum).all())
    ):
        # Zero-copy 2-D interior views: avoids 16 full-frame float64 np.roll
        # allocations while keeping bit-identical candidates on (margin, H-margin).
        # Historical m = lum.copy() + np.minimum(..., lum - neighbour) >= 0.0
        # also requires c0 >= 0.0 (rejecting negative local maxima).
        y0, y1 = m_int + 1, H - m_int
        x0, x1 = m_int + 1, W - m_int
        c0 = lum[y0:y1, x0:x1]
        cand_in = (c0 >= 0.0) & (c0 > thresh)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                cand_in &= (
                    c0 >= lum[y0 + di:y1 + di, x0 + dj:x1 + dj]
                )
        ys, xs = np.nonzero(cand_in)
        ys = ys + y0
        xs = xs + x0
    else:
        # Local-maximum mask: value >= every 8-neighbour (shift minimum trick).
        m = lum.copy()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                m = np.minimum(m, lum - np.roll(np.roll(lum, di, 0), dj, 1))
        cand = (m >= 0.0) & (lum > thresh)
        ys, xs = np.nonzero(cand)
        keep = (ys > margin) & (ys < H - margin) & (xs > margin) & (xs < W - margin)
        ys, xs = ys[keep], xs[keep]
    order = np.argsort(-lum[ys, xs], kind="stable")
    ys, xs = ys[order], xs[order]
    gmax = float(img.max())
    pos: list[tuple[float, float]] = []
    flux: list[list[float]] = []
    peak: list[float] = []
    for cy, cx in zip(ys, xs):
        pk = float(
            img[:, max(0, cy - 2):cy + 3, max(0, cx - 2):cx + 3].max()
        )
        if pk >= sat_frac * gmax:  # saturated -> excluded from the ratios
            continue
        f = []
        ok = True
        for c in range(3):
            fl = aperture_flux(img[c], int(cx), int(cy))
            if fl is None:
                ok = False
                break
            f.append(fl)
        if not ok:
            continue
        pos.append((float(cx), float(cy)))
        flux.append(f)
        peak.append(pk)
        if len(pos) >= max_stars:
            break
    if not pos:
        return (
            np.zeros((0, 2), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    return (
        np.asarray(pos, dtype=np.float64),
        np.asarray(flux, dtype=np.float64),
        np.asarray(peak, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Footprint overlap (WCS, lazy astropy import)
# ---------------------------------------------------------------------------

def footprint_overlap_fraction(wcs_a, shape_a, wcs_b, shape_b,
                               samples: int = 41,
                               *,
                               min_threshold: float | None = None) -> float:
    """Fraction of the SMALLER footprint covered by the other one (0..1).

    Samples the ``samples x samples`` pixel grid of B (plus the corners),
    projects the samples into A's pixel space with ``pixel_to_pixel`` and
    counts the finite projections inside A's bounds. The symmetric fraction of
    A inside B is computed the same way; the pair value is the MINIMUM of the
    two (conservative, never invents coverage).

    ``min_threshold`` (REWORK-8, optional): unidirectional short-circuit.
    Because the result is ``min(f_b_in_a, f_a_in_b)``, whenever ``f_b_in_a <
    min_threshold`` the second projection ``f_a_in_b`` cannot raise the minimum
    above ``min_threshold`` and is skipped, returning ``f_b_in_a`` directly.

    Any WCS failure (non-celestial transform, inversion failure, non-finite
    output) degrades that direction to 0.0 so an unlinkable pair is refused
    rather than guessed.
    """
    if wcs_a is None or wcs_b is None:
        raise ValueError(
            "footprint_overlap_fraction requires two WCS objects"
        )
    try:
        from astropy.wcs.utils import pixel_to_pixel
    except Exception as exc:  # pragma: no cover - astropy is a hard dep
        raise RelativePhotometryError(
            f"astropy unavailable for WCS overlap: {exc}"
        ) from exc

    def _frac_inside(wcs_from, shape_from, wcs_to, shape_to) -> float:
        h, w = int(shape_to[0]), int(shape_to[1])
        hh, ww = int(shape_from[0]), int(shape_from[1])
        if h <= 0 or w <= 0 or hh <= 0 or ww <= 0:
            return 0.0
        gx = np.linspace(0.0, ww - 1.0, samples)
        gy = np.linspace(0.0, hh - 1.0, samples)
        mx, my = np.meshgrid(gx, gy, indexing="xy")
        x = np.concatenate([mx.ravel(), [0.0, 0.0, ww - 1.0, ww - 1.0]])
        y = np.concatenate([my.ravel(), [0.0, hh - 1.0, 0.0, hh - 1.0]])
        try:
            tx, ty = pixel_to_pixel(wcs_from, wcs_to, x, y)
        except Exception:  # noqa: BLE001 - unprojectable pair -> 0 coverage
            return 0.0
        finite = np.isfinite(tx) & np.isfinite(ty)
        if not bool(finite.any()):
            return 0.0
        inside = (
            finite
            & (tx >= -0.5) & (tx <= w - 0.5)
            & (ty >= -0.5) & (ty <= h - 0.5)
        )
        return float(inside.sum()) / float(finite.sum())

    f_b_in_a = _frac_inside(wcs_b, shape_b, wcs_a, shape_a)
    if min_threshold is not None and f_b_in_a < float(min_threshold):
        return f_b_in_a
    f_a_in_b = _frac_inside(wcs_a, shape_a, wcs_b, shape_b)
    return min(f_b_in_a, f_a_in_b)


# ---------------------------------------------------------------------------
# Pair estimation (robust median of per-channel flux ratios)
# ---------------------------------------------------------------------------

def match_indices(pos_a, pos_b, match_r: float = MATCH_RADIUS_PX):
    """BIJECTIVE nearest-neighbour cross-match of B's stars into A's list.

    Every B star proposes ALL A stars within ``match_r`` px; the candidate
    pairs are then accepted GREEDILY in ascending distance order, and a pair
    is taken only when NEITHER of its two stars was already matched (B->A is
    injective AND A->B is injective). ``n`` is therefore the number of UNIQUE
    common stars: several B detections of the same A star (or vice versa)
    count ONCE and can never inflate the ``>= min_common_stars`` guard
    (REWORK-1 M1, Nono: the originally published ``argmin`` mapping let one A
    star be claimed by many B stars and over-estimated ``n``).

    Deterministic: ties in distance are resolved by stable pair order
    (smallest A index first, then smallest B index), so the result does not
    depend on the traversal order.

    Returns ``(n_unique, idx_a, idx_b)`` where ``(idx_a[k], idx_b[k])`` are
    the accepted pairs (both strictly increasing after a stable tie-break).
    """
    n_a = int(pos_a.shape[0])
    n_b = int(pos_b.shape[0])
    if n_a == 0 or n_b == 0:
        return 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    dx = pos_b[:, None, 0] - pos_a[None, :, 0]
    dy = pos_b[:, None, 1] - pos_a[None, :, 1]
    d2 = dx * dx + dy * dy  # (n_b, n_a): rows are B stars, columns A stars
    if not (d2 <= match_r * match_r).any():
        return 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    idx_b_row, idx_a_col = np.nonzero(d2 <= match_r * match_r)
    dist = d2[idx_b_row, idx_a_col]
    # greedy acceptance in ascending distance (stable tie-break: A then B)
    order = np.lexsort((idx_a_col, idx_b_row, dist))
    taken_a = np.zeros(n_a, dtype=bool)
    taken_b = np.zeros(n_b, dtype=bool)
    out_a: list[int] = []
    out_b: list[int] = []
    for k in order:
        a = int(idx_a_col[k])
        b = int(idx_b_row[k])
        if taken_a[a] or taken_b[b]:
            continue
        taken_a[a] = True
        taken_b[b] = True
        out_a.append(a)
        out_b.append(b)
    return (
        len(out_a),
        np.asarray(out_a, dtype=np.int64),
        np.asarray(out_b, dtype=np.int64),
    )


def full_overlap(a: FrameMeasurement, b: FrameMeasurement) -> float:
    """Overlap function for measurements that share the SAME geometry.

    Used by the synthetic witnesses (frames generated on one identical
    footprint, no WCS). The product never uses it: descriptors always carry a
    qualified WCS, so :func:`build_plan` defaults to the WCS-based overlap.
    """
    return 1.0


def _sky_unit_vectors_from_radec(ra_deg: np.ndarray,
                                 dec_deg: np.ndarray) -> np.ndarray:
    """Convert 1-D arrays of (RA, Dec) in degrees to ``(N, 3)`` unit vectors."""
    ra_r = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec_r = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cos_d = np.cos(dec_r)
    return np.column_stack((
        cos_d * np.cos(ra_r),
        cos_d * np.sin(ra_r),
        np.sin(dec_r),
    ))


def match_sky_indices(sky_u_a: np.ndarray, sky_u_b: np.ndarray,
                      match_rad: float):
    """BIJECTIVE nearest-neighbour cross-match on the 3-D celestial unit sphere.

    Uses squared chord distance ``d2 = ||u_b - u_a||^2 <= (2*sin(match_rad/2))^2``
    (exact geodesic equivalence, invariant to rotations, RA=0/360 wrap, and
    celestial poles). Greedy ascending-distance acceptance guarantees strict
    1-to-1 injectivity (A->B and B->A), with deterministic tie-breaking by
    ``(idx_a, idx_b)`` identical to :func:`match_indices`.

    Returns ``(n_unique, idx_a, idx_b)``.
    """
    ua = np.asarray(sky_u_a, dtype=np.float64)
    ub = np.asarray(sky_u_b, dtype=np.float64)
    n_a = int(ua.shape[0]) if ua.ndim == 2 else 0
    n_b = int(ub.shape[0]) if ub.ndim == 2 else 0
    if (
        n_a == 0
        or n_b == 0
        or not math.isfinite(float(match_rad))
        or float(match_rad) < 0.0
    ):
        return 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ang = min(math.pi, float(match_rad))
    chord = 2.0 * math.sin(0.5 * ang)
    chord2_max = chord * chord
    diff = ub[:, None, :] - ua[None, :, :]
    d2 = (
        diff[:, :, 0] * diff[:, :, 0]
        + diff[:, :, 1] * diff[:, :, 1]
        + diff[:, :, 2] * diff[:, :, 2]
    )
    hit = d2 <= chord2_max
    if not bool(hit.any()):
        return 0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    idx_b_row, idx_a_col = np.nonzero(hit)
    dist = d2[idx_b_row, idx_a_col]
    order = np.lexsort((idx_a_col, idx_b_row, dist))
    taken_a = np.zeros(n_a, dtype=bool)
    taken_b = np.zeros(n_b, dtype=bool)
    out_a: list[int] = []
    out_b: list[int] = []
    for k in order:
        a = int(idx_a_col[k])
        b = int(idx_b_row[k])
        if taken_a[a] or taken_b[b]:
            continue
        taken_a[a] = True
        taken_b[b] = True
        out_a.append(a)
        out_b.append(b)
    return (
        len(out_a),
        np.asarray(out_a, dtype=np.int64),
        np.asarray(out_b, dtype=np.int64),
    )


def _estimate_from_matched_flux(flux_a, flux_b, idx_a, idx_b,
                                *, min_n_required: int = 0) -> dict:
    """Shared per-channel flux-ratio / MAD / median estimator on matched pairs.

    ``min_n_required`` (optional fast-reject): when > 0, skips computing the
    9 ``np.median`` / MAD reductions whenever any channel has fewer than
    ``min_n_required`` positive-flux pairs (the pair is rejected by BFS).
    """
    n_match = int(len(idx_a))
    out = {
        "n_match": n_match,
        "n_unique": n_match,
        "channels": {},
    }
    if n_match == 0 or (min_n_required > 0 and n_match < min_n_required):
        for c in range(3):
            out["channels"][CHANNEL_NAMES[c]] = {
                "n": 0 if n_match == 0 else n_match,
                "median_ratio_b_over_a": None,
                "coeff_to_apply_to_child": None,
                "mad_ratio": None,
            }
        return out
    fa = np.asarray(flux_a, dtype=np.float64)[idx_a]
    fb = np.asarray(flux_b, dtype=np.float64)[idx_b]
    pos_all = (fa > 0.0) & (fb > 0.0)
    if min_n_required > 0 and int(pos_all.sum(axis=0).min()) < min_n_required:
        for c in range(3):
            out["channels"][CHANNEL_NAMES[c]] = {
                "n": int(pos_all[:, c].sum()),
                "median_ratio_b_over_a": None,
                "coeff_to_apply_to_child": None,
                "mad_ratio": None,
            }
        return out
    for c in range(3):
        posmask = pos_all[:, c]
        r = fb[posmask, c] / fa[posmask, c]
        q = fa[posmask, c] / fb[posmask, c]
        n = int(r.size)
        entry = {"n": n}
        if n == 0:
            entry.update(
                median_ratio_b_over_a=None,
                coeff_to_apply_to_child=None,
                mad_ratio=None,
            )
        else:
            med_r = float(np.median(r))
            med_q = float(np.median(q))
            mad_r = (
                float(np.median(np.abs(r - med_r))) if n > 1 else None
            )
            entry.update(
                median_ratio_b_over_a=med_r,
                coeff_to_apply_to_child=med_q,
                mad_ratio=mad_r,
            )
        out["channels"][CHANNEL_NAMES[c]] = entry
    return out


def _estimate_wcs_scale_rad_px(wcs, shape_hw=None) -> float | None:
    """Robust pixel angular scale in radians/pixel at the frame centre."""
    if wcs is None:
        return None
    try:
        if shape_hw is not None and len(shape_hw) >= 2:
            h, w = int(shape_hw[0]), int(shape_hw[1])
            cx, cy = (0.5 * w, 0.5 * h) if (h > 0 and w > 0) else (0.0, 0.0)
        else:
            ps = getattr(wcs, "pixel_shape", None)
            if ps is not None and len(ps) >= 2 and ps[0] and ps[1]:
                cx, cy = 0.5 * float(ps[0]), 0.5 * float(ps[1])
            else:
                crpix = getattr(getattr(wcs, "wcs", None), "crpix", None)
                if crpix is not None and len(crpix) >= 2:
                    cx, cy = float(crpix[0]) - 1.0, float(crpix[1]) - 1.0
                else:
                    cx, cy = 0.0, 0.0
        px = np.array([cx, cx + 1.0, cx], dtype=np.float64)
        py = np.array([cy, cy, cy + 1.0], dtype=np.float64)
        if _is_standard_celestial_wcs(wcs):
            ra, dec = wcs.all_pix2world(px, py, 0)
        else:
            inner = getattr(wcs, "wcs", None)
            lng = int(getattr(inner, "lng", -1)) if inner is not None else -1
            lat = int(getattr(inner, "lat", -1)) if inner is not None else -1
            cunit = getattr(inner, "cunit", None) if inner is not None else None
            deg_ok = (
                cunit is not None
                and len(cunit) >= 2
                and all(
                    str(u).strip().lower() in ("deg", "degree", "degrees", "")
                    for u in (cunit[0], cunit[1])
                )
            )
            if (
                int(getattr(wcs, "pixel_n_dim", 0)) == 2
                and int(getattr(wcs, "world_n_dim", 0)) == 2
                and bool(getattr(wcs, "has_celestial", False))
                and lng in (0, 1)
                and lat in (0, 1)
                and lng != lat
                and deg_ok
            ):
                world = wcs.all_pix2world(px, py, 0)
                ra, dec = world[lng], world[lat]
            else:
                sc = wcs.pixel_to_world(px, py)
                ra = np.asarray(sc.spherical.lon.deg, dtype=np.float64)
                dec = np.asarray(sc.spherical.lat.deg, dtype=np.float64)
        ra = np.asarray(ra, dtype=np.float64)
        dec = np.asarray(dec, dtype=np.float64)
        if not bool((np.isfinite(ra) & np.isfinite(dec)).all()):
            return None
        u = _sky_unit_vectors_from_radec(ra, dec)
        steps = []
        for k in (1, 2):
            du = float(np.linalg.norm(u[k] - u[0]))
            if math.isfinite(du) and du > 0.0:
                ang = 2.0 * math.asin(min(1.0, 0.5 * du))
                if ang > 0.0 and math.isfinite(ang):
                    steps.append(ang)
        if not steps:
            return None
        if len(steps) == 2:
            return math.sqrt(steps[0] * steps[1])
        return float(steps[0])
    except Exception:  # noqa: BLE001
        return None


def _project_stars_to_icrs_vectors(
    pos, wcs, *, cel_frame=None, std_ok: bool | None = None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Project star pixel positions ``(N, 2)`` to 3-D ICRS unit vectors.

    Returns ``(None, None)`` when ``wcs`` is non-standard (caller falls back to
    ``pixel_to_pixel``), or ``(u (K, 3), orig_idx (K,))`` for standard WCS.
    """
    pos_arr = np.asarray(pos, dtype=np.float64)
    if pos_arr.ndim != 2 or pos_arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    if wcs is None:
        return None, None
    try:
        from astropy.coordinates import ICRS, SkyCoord
        from astropy.wcs.utils import wcs_to_celestial_frame
    except Exception:  # noqa: BLE001
        return None, None
    if std_ok is None:
        std_ok = _is_standard_celestial_wcs(wcs)
    if not std_ok:
        return None, None
    if cel_frame is None:
        try:
            cel_frame = wcs_to_celestial_frame(wcs)
        except Exception:  # noqa: BLE001
            cel_frame = None
    if cel_frame is None:
        return None, None
    try:
        lon_s, lat_s = wcs.all_pix2world(pos_arr[:, 0], pos_arr[:, 1], 0)
        lon_s = np.asarray(lon_s, dtype=np.float64)
        lat_s = np.asarray(lat_s, dtype=np.float64)
        finite = np.isfinite(lon_s) & np.isfinite(lat_s)
        if not bool(finite.any()):
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int64)
        orig_idx = np.nonzero(finite)[0].astype(np.int64)
        if isinstance(cel_frame, ICRS):
            ra_s, dec_s = lon_s[finite], lat_s[finite]
        else:
            sc = SkyCoord(
                lon_s[finite], lat_s[finite], unit="deg", frame=cel_frame
            ).transform_to(ICRS())
            ra_s = np.asarray(sc.ra.deg, dtype=np.float64)
            dec_s = np.asarray(sc.dec.deg, dtype=np.float64)
        return _sky_unit_vectors_from_radec(ra_s, dec_s), orig_idx
    except Exception:  # noqa: BLE001
        return None, None


def estimate_pair(flux_a, pos_a, flux_b, pos_b,
                  match_r: float = MATCH_RADIUS_PX) -> dict:
    """Estimate B relative to A: per-channel ratio ``B/A`` and its inverse.

    Returns a dict with:
      * ``n_unique`` — number of UNIQUE common star pairs (bijective matching,
        REWORK-1 M1: several detections of the same star never over-count);
      * ``n_match`` — the same value (alias for backward clarity);
      * ``channels`` — per channel ``c``:
        ``n`` (UNIQUE common stars with positive flux in BOTH frames),
        ``median_ratio_b_over_a``, ``coeff_to_apply_to_child`` (the median of
        ``A/B``, i.e. the factor that brings B to A's scale),
        ``mad_ratio`` (robust dispersion of the ratio).
    ``None`` replaces the median when a channel has no usable star.
    """
    _n_match, idx_a, idx_b = match_indices(pos_a, pos_b, match_r)
    return _estimate_from_matched_flux(flux_a, flux_b, idx_a, idx_b)


def estimate_pair_wcs(
    flux_a, pos_a, wcs_a,
    flux_b, pos_b, wcs_b,
    match_r: float = MATCH_RADIUS_PX,
    *,
    shape_a=None,
    shape_b=None,
) -> dict:
    """WCS-aware bijective star matching & per-channel flux-ratio estimation.

    Matches stars on the celestial sphere using ``match_r * max(scale_a,
    scale_b)`` radians (or ``pixel_to_pixel`` projection when either WCS is
    non-standard, e.g. swapped axes). Falls back to pixel :func:`estimate_pair`
    when either WCS is ``None`` (WCS-less synthetic tests).
    """
    if wcs_a is None or wcs_b is None:
        return estimate_pair(flux_a, pos_a, flux_b, pos_b, match_r=match_r)
    pa = np.asarray(pos_a, dtype=np.float64)
    pb = np.asarray(pos_b, dtype=np.float64)
    if pa.ndim != 2 or pa.shape[0] == 0 or pb.ndim != 2 or pb.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.int64)
        return _estimate_from_matched_flux(flux_a, flux_b, empty, empty)

    sa = _estimate_wcs_scale_rad_px(wcs_a, shape_a)
    sb = _estimate_wcs_scale_rad_px(wcs_b, shape_b)
    ua, orig_a = _project_stars_to_icrs_vectors(pa, wcs_a)
    ub, orig_b = _project_stars_to_icrs_vectors(pb, wcs_b)
    if (
        ua is not None
        and ub is not None
        and sa is not None
        and sb is not None
    ):
        match_rad = float(match_r) * max(sa, sb)
        _n, ma, mb = match_sky_indices(ua, ub, match_rad)
        return _estimate_from_matched_flux(
            flux_a, flux_b, orig_a[ma], orig_b[mb]
        )

    # Non-standard WCS fallback: project B's stars into A's pixel space
    try:
        from astropy.wcs.utils import pixel_to_pixel

        bx_a, by_a = pixel_to_pixel(wcs_b, wcs_a, pb[:, 0], pb[:, 1])
        bx_a = np.asarray(bx_a, dtype=np.float64)
        by_a = np.asarray(by_a, dtype=np.float64)
        finite = np.isfinite(bx_a) & np.isfinite(by_a)
        if not bool(finite.any()):
            empty = np.zeros((0,), dtype=np.int64)
            return _estimate_from_matched_flux(flux_a, flux_b, empty, empty)
        orig_b_fin = np.nonzero(finite)[0].astype(np.int64)
        pb_in_a = np.column_stack((bx_a[finite], by_a[finite]))
        if sa is not None and sb is not None and sa > 0.0:
            match_r_eff = float(match_r) * max(sa, sb) / sa
        else:
            match_r_eff = float(match_r)
        _n, idx_a, mb_fin = match_indices(pa, pb_in_a, match_r=match_r_eff)
        return _estimate_from_matched_flux(
            flux_a, flux_b, idx_a, orig_b_fin[mb_fin]
        )
    except Exception:  # noqa: BLE001 - unprojectable pair -> 0 matches
        empty = np.zeros((0,), dtype=np.int64)
        return _estimate_from_matched_flux(flux_a, flux_b, empty, empty)


# ---------------------------------------------------------------------------
# Application & noise
# ---------------------------------------------------------------------------

def apply_factors(hwc, coeffs):
    """Multiply a decoded HWC float32 frame by the per-channel coefficients.

    Applied EXACTLY ONCE per frame at decode time, before the gauge and the
    stack: the existing noise-variance weights (1/sigma**2) and the kappa-sigma
    rejection then measure the noise on the NORMALIZED data (equivalent to
    propagating sigma' = |a| * sigma — the two are never both applied).
    Returns a NEW array (never mutates the input), float32-preserving.
    """
    arr = np.asarray(hwc, dtype=np.float32)
    a = np.asarray(coeffs, dtype=np.float64).reshape((1, 1, 3))
    if arr.ndim == 2:
        out = arr * float(a[0, 0, 0])
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        out = arr * a
    else:
        raise ValueError(
            f"apply_factors expects HWC (H,W,3) or 2-D, got shape {arr.shape}"
        )
    return np.ascontiguousarray(out, dtype=np.float32)


def scaled_sigma(sigma, coeffs) -> list[float]:
    """Noise after scaling: sigma'_c = |a_c| * sigma_c (equivalent to
    measuring the noise on the normalized data; never accumulated with it)."""
    a = np.asarray(coeffs, dtype=np.float64).reshape(-1)
    s = np.broadcast_to(np.asarray(sigma, dtype=np.float64), a.shape)
    return [float(abs(x) * y) for x, y in zip(a, s)]


# ---------------------------------------------------------------------------
# The plan: anchor + direct/transitive links + refusal + reproducibility
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameMeasurement:
    """Photometric measurement of ONE frame (stars + geometry)."""

    frame_id: str
    shape_hw: tuple  # (H, W)
    wcs: Any  # astropy WCS or None (None => overlap treated per overlap_fn)
    pos: np.ndarray  # (N, 2) x/y
    flux: np.ndarray  # (N, 3)
    peak: np.ndarray  # (N,)


@dataclass(frozen=True)
class LinkRecord:
    """One accepted estimating pair used to resolve a frame."""

    frame_id: str
    parent_frame_id: str
    depth: int
    overlap_fraction: float
    channels: Mapping  # name -> {"n", "median_ratio", "coeff", "mad"}


@dataclass(frozen=True)
class RefusalRecord:
    """One frame that could not be linked to the anchor under the constraints."""

    frame_id: str
    reason: str
    best_overlap: float | None = None
    best_common_stars: int | None = None


class RelativePhotometryPlan:
    """Frozen, reproducible relative-photometry normalisation for one run.

    The anchor frame's coefficients are exactly ``(1.0, 1.0, 1.0)``; every
    other frame's per-channel coefficient brings it to the anchor scale. The
    plan serialises to a stable JSON block (rounded coefficients) whose
    ``sha256`` is used for resume compatibility: a resumed run must use a plan
    with the SAME digest or be refused.
    """

    def __init__(self, *, anchor_frame_id, factors, links, refusals,
                 thresholds):
        object.__setattr__(self, "_anchor_frame_id", str(anchor_frame_id))
        object.__setattr__(self, "_factors", dict(factors))
        object.__setattr__(self, "_links", [dict(l) for l in links])
        object.__setattr__(self, "_refusals", [dict(r) for r in refusals])
        object.__setattr__(self, "_thresholds", dict(thresholds))

    # -- accessors ---------------------------------------------------------
    @property
    def anchor_frame_id(self) -> str:
        return self._anchor_frame_id

    @property
    def factors(self) -> dict:
        """``{frame_id: [a_r, a_g, a_b]}`` — coefficient to apply to the frame."""
        return dict(self._factors)

    @property
    def links(self) -> list:
        return [dict(l) for l in self._links]

    @property
    def refusals(self) -> list:
        return [dict(r) for r in self._refusals]

    @property
    def thresholds(self) -> dict:
        return dict(self._thresholds)

    def factors_for(self, frame_id: str):
        """Per-channel coefficients for ONE frame (``None`` if unknown)."""
        return self._factors.get(str(frame_id))

    def is_resolved(self) -> bool:
        """True when EVERY frame has a coefficient and NO refusal exists."""
        return not self._refusals and len(self._factors) > 0

    def unresolved(self) -> list[str]:
        """Frame ids without a coefficient (refused frames)."""
        return sorted(
            {str(r["frame_id"]) for r in self._refusals}
            - set(self._factors.keys())
        )

    def assert_resolved(self) -> None:
        """Fail-closed: raise :class:`UnderConstrainedError` on any refusal."""
        if self.is_resolved():
            return
        lines = [
            f"relative photometric normalization REFUSED: "
            f"{len(self._refusals)} frame(s) cannot be linked to the anchor "
            f"{self._anchor_frame_id!r} under min_common_stars="
            f"{self._thresholds.get('min_common_stars')} per channel and "
            f"min_overlap_fraction={self._thresholds.get('min_overlap_fraction')}"
        ]
        for r in self._refusals:
            lines.append(
                f"  - {r['frame_id']}: {r['reason']}"
            )
        raise UnderConstrainedError("\n".join(lines))

    def assert_acceptable(
        self, max_excluded_fraction: float = MAX_EXCLUDED_FRACTION
    ) -> None:
        """Fail-closed bounded-exclusion gate (REWORK-11, default <= 10 %).

        Allows up to ``max_excluded_fraction`` of unlinked frames to be
        explicitly excluded when a connected majority component can still be
        normalized around the anchor. Strictly refuses (raises
        :class:`UnderConstrainedError`) above ``max_excluded_fraction`` or when
        fewer than 2 frames remain resolved on a multi-frame corpus.
        """
        if self.is_resolved():
            return
        unresolved = self.unresolved()
        n_res = int(len(self._factors))
        n_exc = int(len(unresolved))
        total = n_res + n_exc
        if total <= 0 or n_res == 0 or (total >= 2 and n_res < 2):
            raise UnderConstrainedError(
                f"relative photometric normalization REFUSED: "
                f"{n_res}/{total} frame(s) resolved, {n_exc} excluded "
                f"(cannot form a photometric network around anchor "
                f"{self._anchor_frame_id!r})"
            )
        frac = float(n_exc) / float(total)
        limit = float(max_excluded_fraction)
        if frac > limit:
            pct = 100.0 * frac
            lim_pct = 100.0 * limit
            lines = [
                f"relative photometric normalization REFUSED: "
                f"{n_exc}/{total} frame(s) ({pct:.2f}%) could not be linked to "
                f"anchor {self._anchor_frame_id!r}, exceeding "
                f"max_excluded_fraction={limit:.2f} ({lim_pct:.1f}%)"
            ]
            for r in self._refusals[:12]:
                lines.append(f"  - {r['frame_id']}: {r['reason']}")
            if len(self._refusals) > 12:
                lines.append(f"  ... (+{len(self._refusals) - 12} more)")
            raise UnderConstrainedError("\n".join(lines))

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "anchor_frame_id": self._anchor_frame_id,
            "thresholds": dict(self._thresholds),
            "factors": {
                str(k): [float(v) for v in vals]
                for k, vals in sorted(self._factors.items())
            },
            "links": [
                {
                    "frame_id": str(l["frame_id"]),
                    "parent_frame_id": str(l["parent_frame_id"]),
                    "depth": int(l["depth"]),
                    "overlap_fraction": float(l["overlap_fraction"]),
                    "n_unique": int(l.get("n_unique", l["channels"]["R"]["n"])),
                    "channels": {
                        str(c): dict(e)
                        for c, e in sorted(l["channels"].items())
                    },
                }
                for l in sorted(self._links, key=lambda x: str(x["frame_id"]))
            ],
            "refusals": [
                {
                    "frame_id": str(r["frame_id"]),
                    "reason": str(r["reason"]),
                    "best_overlap": (
                        float(r["best_overlap"])
                        if r.get("best_overlap") is not None else None
                    ),
                    "best_common_stars": (
                        int(r["best_common_stars"])
                        if r.get("best_common_stars") is not None else None
                    ),
                }
                for r in sorted(
                    self._refusals, key=lambda x: str(x["frame_id"])
                )
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> "RelativePhotometryPlan":
        if not isinstance(payload, Mapping) or payload.get("schema") != SCHEMA:
            raise RelativePhotometryError(
                f"unreadable relative-photometry plan (schema mismatch): "
                f"{payload.get('schema') if isinstance(payload, Mapping) else type(payload).__name__}"
            )
        factors = {
            str(k): [float(v) for v in vals]
            for k, vals in (payload.get("factors") or {}).items()
        }
        links = [dict(l) for l in (payload.get("links") or [])]
        refusals = [dict(r) for r in (payload.get("refusals") or [])]
        thresholds = dict(payload.get("thresholds") or {})
        return cls(
            anchor_frame_id=str(payload["anchor_frame_id"]),
            factors=factors,
            links=links,
            refusals=refusals,
            thresholds=thresholds,
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def sha256(self) -> str:
        """Stable digest of the normalized (sorted) serialization."""
        payload = self.to_dict()
        payload = _json_safe(payload)
        blob = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def __eq__(self, other) -> bool:
        if not isinstance(other, RelativePhotometryPlan):
            return NotImplemented
        return self.sha256() == other.sha256()


def plans_compatible(frozen, candidate) -> bool:
    """Resume gate: the candidate plan must match the frozen one EXACTLY.

    A differing factor (or a different anchor/link set) changes the digest and
    the resume is refused (never silently re-normalised).
    """
    try:
        return frozen.sha256() == candidate.sha256()
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------

def _round_coeff(value) -> float:
    return float(round(float(value), COEFF_DECIMALS))


def _json_safe(value):
    """Recursively convert numpy scalars/arrays to JSON-safe plain types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    return str(value)


def build_plan(
    measurements: Sequence[FrameMeasurement],
    *,
    min_common_stars: int = MIN_COMMON_STARS,
    min_overlap_fraction: float = MIN_OVERLAP_FRACTION,
    match_radius_px: float = MATCH_RADIUS_PX,
    overlap_fn: Callable[[FrameMeasurement, FrameMeasurement], float] | None = None,
    progress_callback=None,
    stage_callback=None,
    workers: int | None = None,
) -> RelativePhotometryPlan:
    """Build the anchored relative-photometry plan for a set of measurements.

    * The first measurement in STABLE (sorted-by-frame-id) order is the anchor.
    * Frames are resolved breadth-first from the anchor: for every unresolved
      frame, the first already-resolved parent (in resolution order) whose pair
      satisfies ``min_common_stars`` per channel AND ``min_overlap_fraction``
      is used. Direct (parent is the anchor) and transitive (parent itself
      resolved) links are equivalent: the child factor is ``factor(parent) /
      median_ratio(child/parent)`` per channel, rounded to ``COEFF_DECIMALS``.
    * A frame with NO satisfying parent becomes a refusal record; ``assert
      _resolved`` then refuses the run.

    ``overlap_fn`` defaults to the WCS-based :func:`footprint_overlap_fraction`
    (measurements without a WCS then have zero overlap with everyone and are
    refused, unless the caller supplies an explicit function).

    REWORK-8 (Option A — exact bit-for-bit equivalence with
    :func:`build_plan_reference`): replaces the greedy O(K) precomputation
    from r7 with on-demand BFS + per-frame geometric precomputation:

    * 1x per-frame precomputation: celestial frame group, exact ``41x41 + 4
      corners`` cached ``(ra, dec)`` grids, conservative RA/Dec bounding box
      (full horizontal + vertical perimeter, +/- 360 deg wrap-safe), and
      3-D unit-sphere bounding disk (immune to RA wrap and celestial poles);
    * vectorized pre-filter over ONLY the unresolved mask using 3-D disk
      dot product + RA/Dec bounding box, preserving strictly stable order;
    * direct ``wcs_to.all_world2pix(ra_from, dec_from, 0)`` on the cached
      ``(ra, dec)`` grids when both frames share an equivalent celestial frame
      (automatic fallback to ``pixel_to_pixel`` otherwise or on non-convergence);
    * unidirectional short-circuit (``f_c_in_p < min_overlap_fraction``) +
      symmetric & directed exact overlap caching across BFS and ``refusals``;
    * ``estimate_pair`` is only called AFTER the overlap gate (and skipped
      when bijective positive-star upper bounds cannot reach the threshold).
    """
    return _build_plan_impl(
        measurements,
        min_common_stars=min_common_stars,
        min_overlap_fraction=min_overlap_fraction,
        match_radius_px=match_radius_px,
        overlap_fn=overlap_fn,
        _prefilter=True,
        progress_callback=progress_callback,
        stage_callback=stage_callback,
        workers=workers,
    )


def build_plan_reference(
    measurements: Sequence[FrameMeasurement],
    *,
    min_common_stars: int = MIN_COMMON_STARS,
    min_overlap_fraction: float = MIN_OVERLAP_FRACTION,
    match_radius_px: float = MATCH_RADIUS_PX,
    overlap_fn: Callable[[FrameMeasurement, FrameMeasurement], float] | None = None,
) -> RelativePhotometryPlan:
    """Pre-REWORK-6 algorithm (naive O(N^2) pair walk), kept ONLY for
    back-to-back equivalence tests against :func:`build_plan`. Never used by
    the product (see the REWORK-6 note in :func:`build_plan`)."""
    return _build_plan_impl(
        measurements,
        min_common_stars=min_common_stars,
        min_overlap_fraction=min_overlap_fraction,
        match_radius_px=match_radius_px,
        overlap_fn=overlap_fn,
        _prefilter=False,
    )


#: REWORK-6/8 bbox sampling: same grid + corners as
#: :func:`footprint_overlap_fraction`, plus the full image perimeter (both
#: horizontal ``0..w-1`` and vertical ``0..h-1`` edges, including endpoints)
#: and a small relative margin, so the box/disk is a conservative superset.
_WCS_BBOX_SAMPLES = 41
_WCS_BBOX_PERIMETER_POINTS = 128  # segments per edge (129 points incl. ends)
#: Relative margins (fraction of the box extent) + absolute floor (degrees).
_WCS_BBOX_MARGIN_REL = 0.002
_WCS_BBOX_MARGIN_MIN_DEG = 1e-6


def _sample_template_for_shape(h: int, w: int,
                               cache: dict | None = None):
    """Cached pixel coordinate templates for ``(h, w)``.

    Returns ``(x_all, y_all, n_41)`` where:
      * ``[:n_41]`` is the exact ``41x41 + 4 corners`` grid of
        :func:`footprint_overlap_fraction` (``samples=41``);
      * ``[n_41:]`` is the full perimeter (horizontal ``[0, w-1]`` and
        vertical ``[0, h-1]`` edges, including endpoints).
    """
    key = (int(h), int(w))
    if cache is not None and key in cache:
        return cache[key]
    gx41 = np.linspace(0.0, float(w - 1), _WCS_BBOX_SAMPLES)
    gy41 = np.linspace(0.0, float(h - 1), _WCS_BBOX_SAMPLES)
    mx41, my41 = np.meshgrid(gx41, gy41, indexing="xy")
    x41 = np.concatenate([mx41.ravel(), [0.0, 0.0, float(w - 1), float(w - 1)]])
    y41 = np.concatenate([my41.ravel(), [0.0, float(h - 1), 0.0, float(h - 1)]])
    n_41 = int(x41.size)

    # REWORK-8 fix: horizontal edges span [0, w - 1] and vertical edges span
    # [0, h - 1] independently, both including the endpoints w - 1 and h - 1.
    hx = np.linspace(0.0, float(w - 1), _WCS_BBOX_PERIMETER_POINTS + 1)
    vy = np.linspace(0.0, float(h - 1), _WCS_BBOX_PERIMETER_POINTS + 1)
    xp = np.concatenate([
        hx,
        hx,
        np.full(vy.shape, float(w - 1), dtype=np.float64),
        np.zeros(vy.shape, dtype=np.float64),
    ])
    yp = np.concatenate([
        np.zeros(hx.shape, dtype=np.float64),
        np.full(hx.shape, float(h - 1), dtype=np.float64),
        vy,
        vy,
    ])
    x_all = np.concatenate([x41, xp])
    y_all = np.concatenate([y41, yp])
    res = (x_all, y_all, n_41)
    if cache is not None:
        cache[key] = res
    return res


def _wcs_bbox_and_disk_from_sky(ra_sky: np.ndarray, dec_sky: np.ndarray):
    """Build ``(bbox, disk)`` from finite sky coordinates ``(ra, dec)`` in deg.

    * ``bbox = (ra_lo, ra_hi, dec_lo, dec_hi)`` (RA unwrapped relative to
      ``ra_sky[0]``; wide/polar boxes widen RA to ``[-360, 720]``).
    * ``disk = (ux, uy, uz, r_rad)`` on the 3-D unit sphere, with a safety
      margin ``>=`` the bbox margin (immune to RA wrap and celestial poles).
    """
    finite = np.isfinite(ra_sky) & np.isfinite(dec_sky)
    if not bool(finite.any()):
        return None, None
    ra = np.asarray(ra_sky[finite], dtype=np.float64)
    dec = np.asarray(dec_sky[finite], dtype=np.float64)
    ra0 = float(ra[0]) % 360.0
    ra_u = ra0 + ((ra - ra0 + 180.0) % 360.0 - 180.0)
    span_ra = float(np.max(ra_u) - np.min(ra_u))
    span_dec = float(np.max(dec) - np.min(dec))
    mra = max(_WCS_BBOX_MARGIN_MIN_DEG, _WCS_BBOX_MARGIN_REL * span_ra)
    mdec = max(_WCS_BBOX_MARGIN_MIN_DEG, _WCS_BBOX_MARGIN_REL * span_dec)
    if span_ra >= 175.0 or float(np.max(np.abs(dec))) >= 89.5:
        bbox = (
            -360.0,
            720.0,
            max(-90.0, float(np.min(dec)) - mdec),
            min(90.0, float(np.max(dec)) + mdec),
        )
    else:
        bbox = (
            float(np.min(ra_u)) - mra,
            float(np.max(ra_u)) + mra,
            float(np.min(dec)) - mdec,
            float(np.max(dec)) + mdec,
        )

    ra_r = np.radians(ra)
    dec_r = np.radians(dec)
    cos_d = np.cos(dec_r)
    px = cos_d * np.cos(ra_r)
    py = cos_d * np.sin(ra_r)
    pz = np.sin(dec_r)
    ux_m = float(px.mean())
    uy_m = float(py.mean())
    uz_m = float(pz.mean())
    norm = math.hypot(ux_m, math.hypot(uy_m, uz_m))
    if norm < 1e-12:
        disk = None
    else:
        ux_m /= norm
        uy_m /= norm
        uz_m /= norm
        dots = np.clip(px * ux_m + py * uy_m + pz * uz_m, -1.0, 1.0)
        max_ang = float(np.max(np.arccos(dots)))
        margin_rad = max(
            math.radians(_WCS_BBOX_MARGIN_MIN_DEG),
            0.005 * max_ang,
            math.radians(max(mra, mdec)),
        )
        r_rad = min(math.pi, max_ang + margin_rad)
        disk = (ux_m, uy_m, uz_m, r_rad)
    return bbox, disk


def _footprint_wcs_bbox(wcs, shape_hw):
    """Axis-aligned ``(ra_lo, ra_hi, dec_lo, dec_hi)`` sky bbox in DEGREES.

    Returns ``None`` when the WCS is absent/unusable (the pre-filter is then
    disabled for that frame — safe, just slower). Samples the full ``41x41``
    grid + corners + complete perimeter (both horizontal ``[0, w-1]`` and
    vertical ``[0, h-1]`` edges), unwrapped cleanly around ``ra[0]`` so the
    intersection test can compare with +/- 360 deg shifts.
    """
    if wcs is None:
        return None
    try:
        h, w = int(shape_hw[0]), int(shape_hw[1])
        if h <= 0 or w <= 0:
            return None
        x_all, y_all, _n41 = _sample_template_for_shape(h, w)
        ra, dec = wcs.all_pix2world(x_all, y_all, 0)
        bbox, _disk = _wcs_bbox_and_disk_from_sky(
            np.asarray(ra, dtype=np.float64),
            np.asarray(dec, dtype=np.float64),
        )
        return bbox
    except Exception:  # noqa: BLE001 - unreadable WCS -> no pre-filter
        return None


def _wcs_bboxes_may_intersect(a, b) -> bool:
    """Cheap RA/Dec interval overlap; RA wrap-safe via +/- 360 deg shifts.

    ``None`` (unknown geometry) never pre-rejects. The boxes include the
    conservative margin, so a False here means the real footprints are
    disjoint: overlap is provably 0 and the pair was rejected anyway.
    """
    if a is None or b is None:
        return True
    a_lo, a_hi, a_dl, a_dh = a
    b_lo, b_hi, b_dl, b_dh = b
    if b_dh < a_dl or a_dh < b_dl:
        return False
    for shift in (0.0, 360.0, -360.0):
        if (b_hi + shift) >= a_lo and (b_lo + shift) <= a_hi:
            return True
    return False


#: REWORK-7: console progress throttle for the plan build (resolved frames).
_PLAN_CONSOLE_THROTTLE = 50


def _is_standard_celestial_wcs(wcs) -> bool:
    """True when ``wcs`` is a plain 2-D celestial WCS with (lon, lat) in deg
    and no ``pixel_bounds`` clipping, matching direct ``all_world2pix``."""
    try:
        if int(getattr(wcs, "pixel_n_dim", 0)) != 2:
            return False
        if int(getattr(wcs, "world_n_dim", 0)) != 2:
            return False
        if not bool(getattr(wcs, "has_celestial", False)):
            return False
        if getattr(wcs, "pixel_bounds", None) is not None:
            return False
        inner = getattr(wcs, "wcs", None)
        if inner is None:
            return False
        if int(getattr(inner, "lng", -1)) != 0 or int(getattr(inner, "lat", -1)) != 1:
            return False
        cunit = getattr(inner, "cunit", None)
        if cunit is not None and len(cunit) >= 2:
            for u in (cunit[0], cunit[1]):
                token = str(u).strip().lower()
                if token not in ("deg", "degree", "degrees", ""):
                    return False
        return True
    except Exception:  # noqa: BLE001
        return False


def _build_plan_impl(
    measurements: Sequence[FrameMeasurement],
    *,
    min_common_stars: int,
    min_overlap_fraction: float,
    match_radius_px: float,
    overlap_fn,
    _prefilter: bool,
    progress_callback=None,
    stage_callback=None,
    workers: int | None = None,
) -> RelativePhotometryPlan:
    ordered = sorted(
        (m for m in measurements), key=lambda m: str(m.frame_id)
    )
    if not ordered:
        raise RelativePhotometryError(
            "relative photometric normalization needs at least one frame"
        )
    if min_common_stars < 2:
        raise RelativePhotometryError(
            f"min_common_stars must be >= 2, got {min_common_stars}"
        )
    thresholds = {
        "min_common_stars": int(min_common_stars),
        "min_overlap_fraction": float(min_overlap_fraction),
        "match_radius_px": float(match_radius_px),
    }
    n_frames = len(ordered)
    anchor = str(ordered[0].frame_id)
    factors: dict[str, list[float]] = {
        anchor: [1.0, 1.0, 1.0]  # the anchor is the reference: never estimated
    }
    links: list[dict] = []
    refusals: list[dict] = []
    links_depth: dict[str, int] = {anchor: 0}

    wcs_list = [m.wcs for m in ordered]
    shape_list = [(int(m.shape_hw[0]), int(m.shape_hw[1])) for m in ordered]
    id_list = [str(m.frame_id) for m in ordered]

    # Exact bijective upper bound on common positive stars per frame:
    # if a frame has fewer than ``min_common_stars`` positive stars in its
    # poorest channel, it can never satisfy ``estimate_pair``.
    pos_counts = np.zeros(n_frames, dtype=np.int64)
    for idx, m in enumerate(ordered):
        if m.flux is not None and m.flux.size > 0:
            pos_counts[idx] = int(np.min((m.flux > 0.0).sum(axis=0)))

    # REWORK-8: throttled console + stage progress helper
    _plan_state = [0.0]
    _geom_state = [0.0]

    def _geom_progress(done: int, total: int) -> None:
        if total < 64:
            return
        if progress_callback is None and stage_callback is None:
            return
        now = time.monotonic()
        if (now - _geom_state[0]) < 0.5 and done < total:
            return
        _geom_state[0] = now
        if stage_callback is not None:
            try:
                stage_callback(int(done), int(total))
            except Exception:  # noqa: BLE001
                pass
        if progress_callback is not None:
            try:
                progress_callback(
                    f"[ZEGRID] ZeGrid: building relative photometric plan — "
                    f"precomputing frame geometry {int(done)}/{int(total)}",
                    None, "INFO",
                )
            except Exception:  # noqa: BLE001
                pass

    def _plan_progress(resolved: int, total: int, *, force: bool = False) -> None:
        if progress_callback is None and stage_callback is None:
            return
        if stage_callback is not None:
            try:
                stage_callback(int(resolved), int(total))
            except Exception:  # noqa: BLE001 - progress never fatal
                pass
        if progress_callback is not None:
            now = time.monotonic()
            if not force and (now - _plan_state[0]) < 0.2 and resolved < total:
                return
            _plan_state[0] = now
            try:
                progress_callback(
                    f"[ZEGRID] ZeGrid: building relative photometric plan — "
                    f"resolved {int(resolved)}/{int(total)}",
                    None, "INFO",
                )
            except Exception:  # noqa: BLE001 - progress never fatal
                pass

    # REWORK-8: 1x per-frame geometry precomputation (WCS celestial frame,
    # cached (ra, dec) fine/coarse grids, ICRS RA/Dec bbox and 3D unit-sphere
    # bounding disk). Replaces the greedy O(K) precomputation from r7.
    ux = np.zeros(n_frames, dtype=np.float64)
    uy = np.zeros(n_frames, dtype=np.float64)
    uz = np.zeros(n_frames, dtype=np.float64)
    r_rad = np.full(n_frames, math.pi, dtype=np.float64)
    disk_valid = np.zeros(n_frames, dtype=bool)
    ra_lo = np.full(n_frames, -np.inf, dtype=np.float64)
    ra_hi = np.full(n_frames, np.inf, dtype=np.float64)
    dc_lo = np.full(n_frames, -np.inf, dtype=np.float64)
    dc_hi = np.full(n_frames, np.inf, dtype=np.float64)
    bbox_valid = np.zeros(n_frames, dtype=bool)
    frame_group = np.full(n_frames, -1, dtype=np.int64)
    grids_41: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n_frames
    # REWORK-10: per-frame ICRS star unit vectors + angular scale (rad/px)
    # precomputed 1x per frame for BOTH build_plan and build_plan_reference.
    star_u: list[np.ndarray | None] = [None] * n_frames
    star_orig_idx: list[np.ndarray | None] = [None] * n_frames
    scale_rad: list[float | None] = [None] * n_frames
    # REWORK-11: identical 5-point ICRS center + diagonal FOV for spatial
    # diversity binning (computed identically for _prefilter=True and False).
    center_ra: list[float | None] = [None] * n_frames
    center_dec: list[float | None] = [None] * n_frames
    fov_deg_list: list[float | None] = [None] * n_frames

    need_overlap_geom = bool(_prefilter and overlap_fn is None)
    need_any_wcs = any(w is not None for w in wcs_list)
    if need_any_wcs:
        try:
            from astropy.coordinates import ICRS, SkyCoord
            from astropy.wcs.utils import wcs_to_celestial_frame
        except Exception:  # noqa: BLE001
            ICRS = None
            SkyCoord = None
            wcs_to_celestial_frame = None

        shape_templates: dict[tuple[int, int], tuple] = {}
        unique_frames: list[Any] = []

        for i in range(n_frames):
            wcs = wcs_list[i]
            h, w = shape_list[i]
            m = ordered[i]
            if wcs is not None:
                try:
                    std_ok = _is_standard_celestial_wcs(wcs)
                    cel_frame = None
                    if wcs_to_celestial_frame is not None:
                        try:
                            cel_frame = wcs_to_celestial_frame(wcs)
                        except Exception:  # noqa: BLE001
                            cel_frame = None

                    pos_arr = (
                        np.asarray(m.pos, dtype=np.float64)
                        if m.pos is not None
                        else np.zeros((0, 2), dtype=np.float64)
                    )
                    n_stars_i = int(pos_arr.shape[0]) if pos_arr.ndim == 2 else 0

                    if std_ok and cel_frame is not None:
                        cx = 0.5 * w if (h > 0 and w > 0) else 0.0
                        cy = 0.5 * h if (h > 0 and w > 0) else 0.0
                        sx = np.array([cx, cx + 1.0, cx], dtype=np.float64)
                        sy = np.array([cy, cy, cy + 1.0], dtype=np.float64)
                        if need_overlap_geom and h > 0 and w > 0:
                            x_all, y_all, n_41 = _sample_template_for_shape(
                                h, w, shape_templates
                            )
                            x_comb = (
                                np.concatenate([x_all, pos_arr[:, 0], sx])
                                if n_stars_i > 0
                                else np.concatenate([x_all, sx])
                            )
                            y_comb = (
                                np.concatenate([y_all, pos_arr[:, 1], sy])
                                if n_stars_i > 0
                                else np.concatenate([y_all, sy])
                            )
                            lon_comb, lat_comb = wcs.all_pix2world(x_comb, y_comb, 0)
                            lon_comb = np.asarray(lon_comb, dtype=np.float64)
                            lat_comb = np.asarray(lat_comb, dtype=np.float64)
                            lon_all, lat_all = lon_comb[:n_41], lat_comb[:n_41]
                            lon_geom, lat_geom = (
                                lon_comb[:len(x_all)],
                                lat_comb[:len(x_all)],
                            )
                            lon_stars = lon_comb[len(x_all):len(x_all) + n_stars_i]
                            lat_stars = lat_comb[len(x_all):len(x_all) + n_stars_i]
                            lon_sc = lon_comb[-3:]
                            lat_sc = lat_comb[-3:]
                            # 4 corners sit at [n_41 - 4 : n_41] + center at sx[0]
                            lon_5 = np.concatenate([lon_sc[:1], lon_all[n_41 - 4:n_41]])
                            lat_5 = np.concatenate([lat_sc[:1], lat_all[n_41 - 4:n_41]])

                            grids_41[i] = (lon_all, lat_all)
                            grp = -1
                            for g_idx, rep in enumerate(unique_frames):
                                if type(cel_frame) is type(rep):
                                    try:
                                        if cel_frame.is_equivalent_frame(rep):
                                            grp = g_idx
                                            break
                                    except Exception:  # noqa: BLE001
                                        pass
                            if grp < 0:
                                grp = len(unique_frames)
                                unique_frames.append(cel_frame)
                            frame_group[i] = grp

                            ra_sky = None
                            dec_sky = None
                            if ICRS is not None and isinstance(cel_frame, ICRS):
                                ra_sky, dec_sky = lon_geom, lat_geom
                            elif SkyCoord is not None and ICRS is not None:
                                try:
                                    finite_g = np.isfinite(lon_geom) & np.isfinite(lat_geom)
                                    if bool(finite_g.any()):
                                        sc_g = SkyCoord(
                                            lon_geom[finite_g], lat_geom[finite_g],
                                            unit="deg", frame=cel_frame,
                                        ).transform_to(ICRS())
                                        ra_sky = np.asarray(sc_g.ra.deg, dtype=np.float64)
                                        dec_sky = np.asarray(sc_g.dec.deg, dtype=np.float64)
                                except Exception:  # noqa: BLE001
                                    ra_sky = None
                            if ra_sky is not None and dec_sky is not None:
                                bbox, disk = _wcs_bbox_and_disk_from_sky(ra_sky, dec_sky)
                                if bbox is not None:
                                    ra_lo[i], ra_hi[i], dc_lo[i], dc_hi[i] = bbox
                                    bbox_valid[i] = True
                                if disk is not None:
                                    ux[i], uy[i], uz[i], r_rad[i] = disk
                                    disk_valid[i] = True
                        else:
                            if h > 0 and w > 0:
                                cx4 = np.array([0.0, 0.0, float(w - 1), float(w - 1)], dtype=np.float64)
                                cy4 = np.array([0.0, float(h - 1), 0.0, float(h - 1)], dtype=np.float64)
                                x_comb = (
                                    np.concatenate([pos_arr[:, 0], cx4, sx])
                                    if n_stars_i > 0
                                    else np.concatenate([cx4, sx])
                                )
                                y_comb = (
                                    np.concatenate([pos_arr[:, 1], cy4, sy])
                                    if n_stars_i > 0
                                    else np.concatenate([cy4, sy])
                                )
                            else:
                                x_comb = (
                                    np.concatenate([pos_arr[:, 0], sx])
                                    if n_stars_i > 0
                                    else sx
                                )
                                y_comb = (
                                    np.concatenate([pos_arr[:, 1], sy])
                                    if n_stars_i > 0
                                    else sy
                                )
                            lon_comb, lat_comb = wcs.all_pix2world(x_comb, y_comb, 0)
                            lon_comb = np.asarray(lon_comb, dtype=np.float64)
                            lat_comb = np.asarray(lat_comb, dtype=np.float64)
                            lon_stars = lon_comb[:n_stars_i]
                            lat_stars = lat_comb[:n_stars_i]
                            lon_sc = lon_comb[-3:]
                            lat_sc = lat_comb[-3:]
                            if h > 0 and w > 0:
                                lon_5 = np.concatenate([lon_sc[:1], lon_comb[-7:-3]])
                                lat_5 = np.concatenate([lat_sc[:1], lat_comb[-7:-3]])
                            else:
                                lon_5 = None
                                lat_5 = None

                        # Identical 5-point ICRS center + diagonal FOV for binning
                        if lon_5 is not None and bool((np.isfinite(lon_5) & np.isfinite(lat_5)).all()):
                            if ICRS is not None and isinstance(cel_frame, ICRS):
                                ra_5, dec_5 = lon_5, lat_5
                            elif SkyCoord is not None and ICRS is not None:
                                sc_5 = SkyCoord(
                                    lon_5, lat_5, unit="deg", frame=cel_frame
                                ).transform_to(ICRS())
                                ra_5 = np.asarray(sc_5.ra.deg, dtype=np.float64)
                                dec_5 = np.asarray(sc_5.dec.deg, dtype=np.float64)
                            else:
                                ra_5, dec_5 = None, None
                            if ra_5 is not None and dec_5 is not None:
                                u5 = _sky_unit_vectors_from_radec(ra_5, dec_5)
                                max_half = max(
                                    2.0 * math.asin(min(1.0, 0.5 * float(np.linalg.norm(u5[k] - u5[0]))))
                                    for k in range(1, 5)
                                )
                                center_ra[i] = float(ra_5[0])
                                center_dec[i] = float(dec_5[0])
                                fov_deg_list[i] = float(2.0 * math.degrees(max_half))

                        # Scale from the 3 central pixels
                        if bool((np.isfinite(lon_sc) & np.isfinite(lat_sc)).all()):
                            u_sc = _sky_unit_vectors_from_radec(lon_sc, lat_sc)
                            steps = []
                            for k in (1, 2):
                                du = float(np.linalg.norm(u_sc[k] - u_sc[0]))
                                if math.isfinite(du) and du > 0.0:
                                    ang = 2.0 * math.asin(min(1.0, 0.5 * du))
                                    if ang > 0.0 and math.isfinite(ang):
                                        steps.append(ang)
                            if len(steps) == 2:
                                scale_rad[i] = math.sqrt(steps[0] * steps[1])
                            elif len(steps) == 1:
                                scale_rad[i] = float(steps[0])

                        # Star sky unit vectors (ICRS)
                        if n_stars_i == 0:
                            star_u[i] = np.zeros((0, 3), dtype=np.float64)
                            star_orig_idx[i] = np.zeros((0,), dtype=np.int64)
                        else:
                            fin_s = np.isfinite(lon_stars) & np.isfinite(lat_stars)
                            if not bool(fin_s.any()):
                                star_u[i] = np.zeros((0, 3), dtype=np.float64)
                                star_orig_idx[i] = np.zeros((0,), dtype=np.int64)
                            else:
                                orig_s = np.nonzero(fin_s)[0].astype(np.int64)
                                if ICRS is not None and isinstance(cel_frame, ICRS):
                                    ra_s, dec_s = lon_stars[fin_s], lat_stars[fin_s]
                                elif SkyCoord is not None and ICRS is not None:
                                    sc_s = SkyCoord(
                                        lon_stars[fin_s], lat_stars[fin_s],
                                        unit="deg", frame=cel_frame,
                                    ).transform_to(ICRS())
                                    ra_s = np.asarray(sc_s.ra.deg, dtype=np.float64)
                                    dec_s = np.asarray(sc_s.dec.deg, dtype=np.float64)
                                else:
                                    ra_s = None
                                    dec_s = None
                                if ra_s is not None and dec_s is not None:
                                    star_u[i] = _sky_unit_vectors_from_radec(ra_s, dec_s)
                                    star_orig_idx[i] = orig_s
                    else:
                        # Non-standard WCS (e.g. swapped axes): keep prefilter
                        # disabled (bbox_valid=False, disk_valid=False) and use
                        # scale + pixel_to_pixel fallback in star matching.
                        scale_rad[i] = _estimate_wcs_scale_rad_px(wcs, (h, w))
                except Exception:  # noqa: BLE001 - unusable WCS -> fallback/no pre-filter
                    pass
            if need_overlap_geom:
                _geom_progress(i + 1, n_frames)

    # REWORK-11: assign deterministic spatial bins (identical for _prefilter=True/False)
    bin_keys: list[Any] = [None] * n_frames
    if overlap_fn is None:
        valid_fovs = [f for f in fov_deg_list if f is not None and f > 0.0 and math.isfinite(f)]
        if valid_fovs:
            median_fov_deg = float(np.median(np.asarray(valid_fovs, dtype=np.float64)))
            bin_deg = max(0.05, 0.25 * median_fov_deg)
            for i in range(n_frames):
                ra_c = center_ra[i]
                dec_c = center_dec[i]
                if ra_c is not None and dec_c is not None and math.isfinite(ra_c) and math.isfinite(dec_c):
                    dec_clamped = max(-90.0, min(90.0, float(dec_c)))
                    dec_bin = int(round(dec_clamped / bin_deg))
                    ra_step = bin_deg / max(0.1, math.cos(math.radians(dec_clamped)))
                    ra_bin = int(math.floor((float(ra_c) % 360.0) / ra_step))
                    bin_keys[i] = (dec_bin, ra_bin)

    # Exact symmetric & directed overlap caches (lazy on-demand)
    exact_pair_ov: dict[tuple[int, int], float] = {}
    dir_ov: dict[tuple[int, int], float] = {}

    def _p2p_frac_dir(from_i: int, to_j: int) -> float:
        try:
            from astropy.wcs.utils import pixel_to_pixel
        except Exception:  # noqa: BLE001
            return 0.0
        wf, (hh, ww) = wcs_list[from_i], shape_list[from_i]
        wt, (h, w) = wcs_list[to_j], shape_list[to_j]
        if wf is None or wt is None or h <= 0 or w <= 0 or hh <= 0 or ww <= 0:
            return 0.0
        gx = np.linspace(0.0, float(ww - 1), _WCS_BBOX_SAMPLES)
        gy = np.linspace(0.0, float(hh - 1), _WCS_BBOX_SAMPLES)
        mx, my = np.meshgrid(gx, gy, indexing="xy")
        x = np.concatenate([mx.ravel(), [0.0, 0.0, float(ww - 1), float(ww - 1)]])
        y = np.concatenate([my.ravel(), [0.0, float(hh - 1), 0.0, float(hh - 1)]])
        try:
            tx, ty = pixel_to_pixel(wf, wt, x, y)
        except Exception:  # noqa: BLE001
            return 0.0
        finite = np.isfinite(tx) & np.isfinite(ty)
        if not bool(finite.any()):
            return 0.0
        inside = (
            finite
            & (tx >= -0.5) & (tx <= float(w) - 0.5)
            & (ty >= -0.5) & (ty <= float(h) - 0.5)
        )
        return float(inside.sum()) / float(finite.sum())

    def _exact_frac_dir(from_i: int, to_j: int) -> float:
        dkey = (from_i, to_j)
        if dkey in dir_ov:
            return dir_ov[dkey]
        gi = int(frame_group[from_i])
        if gi >= 0 and gi == int(frame_group[to_j]) and grids_41[from_i] is not None:
            ra_from, dec_from = grids_41[from_i]
            wt = wcs_list[to_j]
            h, w = shape_list[to_j]
            if wt is None or h <= 0 or w <= 0:
                f = 0.0
            else:
                try:
                    if (
                        not wt.has_distortion
                        and wt.sip is None
                        and getattr(wt, "wcs", None) is not None
                        and int(wt.wcs.naxis) == 2
                    ):
                        pix = wt.wcs.s2p(
                            np.column_stack((ra_from, dec_from)), 0
                        )["pixcrd"]
                        tx = pix[:, 0]
                        ty = pix[:, 1]
                    else:
                        tx, ty = wt.all_world2pix(ra_from, dec_from, 0)
                    finite = np.isfinite(tx) & np.isfinite(ty)
                    if not bool(finite.any()):
                        f = 0.0
                    else:
                        inside = (
                            finite
                            & (tx >= -0.5) & (tx <= float(w) - 0.5)
                            & (ty >= -0.5) & (ty <= float(h) - 0.5)
                        )
                        f = float(inside.sum()) / float(finite.sum())
                except Exception:  # noqa: BLE001 - e.g. NoConvergence -> fallback
                    f = _p2p_frac_dir(from_i, to_j)
        else:
            f = _p2p_frac_dir(from_i, to_j)
        dir_ov[dkey] = f
        rev = (to_j, from_i)
        if rev in dir_ov:
            skey = (from_i, to_j) if from_i < to_j else (to_j, from_i)
            exact_pair_ov[skey] = min(f, dir_ov[rev])
        return f

    def _pair_overlap_bfs(p_i: int, c_i: int) -> float:
        if overlap_fn is not None:
            return float(overlap_fn(ordered[p_i], ordered[c_i]))
        if wcs_list[p_i] is None or wcs_list[c_i] is None:
            return 0.0
        skey = (p_i, c_i) if p_i < c_i else (c_i, p_i)
        if skey in exact_pair_ov:
            return exact_pair_ov[skey]
        f_c_in_p = dir_ov.get((c_i, p_i))
        if f_c_in_p is not None and f_c_in_p < min_overlap_fraction:
            return f_c_in_p
        f_p_in_c = dir_ov.get((p_i, c_i))
        if f_p_in_c is not None and f_p_in_c < min_overlap_fraction:
            return f_p_in_c
        if f_c_in_p is None:
            f_c_in_p = _exact_frac_dir(c_i, p_i)
            if f_c_in_p < min_overlap_fraction:
                return f_c_in_p
        if f_p_in_c is None:
            f_p_in_c = _exact_frac_dir(p_i, c_i)
        return min(f_c_in_p, f_p_in_c)

    def _pair_overlap_refusal(p_i: int, m_i: int, cur_best_ov: float) -> float:
        if overlap_fn is not None:
            return float(overlap_fn(ordered[p_i], ordered[m_i]))
        if wcs_list[p_i] is None or wcs_list[m_i] is None:
            return 0.0
        skey = (p_i, m_i) if p_i < m_i else (m_i, p_i)
        if skey in exact_pair_ov:
            return exact_pair_ov[skey]
        f_m_in_p = dir_ov.get((m_i, p_i))
        f_p_in_m = dir_ov.get((p_i, m_i))
        if cur_best_ov < min_overlap_fraction:
            if f_m_in_p is not None and f_m_in_p <= cur_best_ov:
                return f_m_in_p
            if f_p_in_m is not None and f_p_in_m <= cur_best_ov:
                return f_p_in_m
        else:
            if f_m_in_p is not None and f_m_in_p < min_overlap_fraction:
                return f_m_in_p
            if f_p_in_m is not None and f_p_in_m < min_overlap_fraction:
                return f_p_in_m
        if f_m_in_p is None:
            f_m_in_p = _exact_frac_dir(m_i, p_i)
            if cur_best_ov < min_overlap_fraction:
                if f_m_in_p <= cur_best_ov:
                    return f_m_in_p
            elif f_m_in_p < min_overlap_fraction:
                return f_m_in_p
        if f_p_in_m is None:
            f_p_in_m = _exact_frac_dir(p_i, m_i)
        return min(f_m_in_p, f_p_in_m)

    def _filter_candidates_for(p_i: int, candidate_indices: np.ndarray) -> np.ndarray:
        """Vectorized 3D unit-sphere disk + RA/Dec bbox pre-filter."""
        if not _prefilter or overlap_fn is not None or candidate_indices.size == 0:
            return candidate_indices
        idx = candidate_indices
        if bool(disk_valid[p_i]):
            dvalid = disk_valid[idx]
            if bool(dvalid.any()):
                sub = idx[dvalid]
                dots = (
                    ux[p_i] * ux[sub]
                    + uy[p_i] * uy[sub]
                    + uz[p_i] * uz[sub]
                )
                cos_lim = np.cos(
                    np.minimum(math.pi, r_rad[p_i] + r_rad[sub] + 1e-12)
                )
                keep_valid = dots >= (cos_lim - 1e-12)
                keep_disk = np.ones(idx.size, dtype=bool)
                keep_disk[dvalid] = keep_valid
                idx = idx[keep_disk]
                if idx.size == 0:
                    return idx
        if bool(bbox_valid[p_i]):
            bvalid = bbox_valid[idx]
            if bool(bvalid.any()):
                sub = idx[bvalid]
                dec_ok = (dc_hi[sub] >= dc_lo[p_i]) & (dc_lo[sub] <= dc_hi[p_i])
                ra_ok = (
                    ((ra_hi[sub] + 0.0) >= ra_lo[p_i]) & ((ra_lo[sub] + 0.0) <= ra_hi[p_i])
                ) | (
                    ((ra_hi[sub] + 360.0) >= ra_lo[p_i]) & ((ra_lo[sub] + 360.0) <= ra_hi[p_i])
                ) | (
                    ((ra_hi[sub] - 360.0) >= ra_lo[p_i]) & ((ra_lo[sub] - 360.0) <= ra_hi[p_i])
                )
                keep_box = np.ones(idx.size, dtype=bool)
                keep_box[bvalid] = dec_ok & ra_ok
                idx = idx[keep_box]
        return idx

    def _estimate_pair_indices(a_i: int, b_i: int, *, min_n_required: int = 0) -> dict:
        if wcs_list[a_i] is None or wcs_list[b_i] is None:
            return estimate_pair(
                ordered[a_i].flux, ordered[a_i].pos,
                ordered[b_i].flux, ordered[b_i].pos,
                match_r=match_radius_px,
            )
        ua = star_u[a_i]
        ub = star_u[b_i]
        sa = scale_rad[a_i]
        sb = scale_rad[b_i]
        if ua is not None and ub is not None and sa is not None and sb is not None:
            match_rad = float(match_radius_px) * max(sa, sb)
            orig_a = star_orig_idx[a_i]
            orig_b = star_orig_idx[b_i]
            # Exact unit-sphere disk filter: any star in A matching any star in B
            # within match_rad MUST lie within (r_rad[B] + match_rad) of u_B.
            if bool(disk_valid[b_i]) and ua.shape[0] > 0:
                cos_b = math.cos(min(math.pi, r_rad[b_i] + match_rad)) - 1e-12
                keep_a = (ua @ np.array([ux[b_i], uy[b_i], uz[b_i]])) >= cos_b
                if min_n_required > 0 and int(keep_a.sum()) < min_n_required:
                    empty = np.zeros((0,), dtype=np.int64)
                    return _estimate_from_matched_flux(
                        ordered[a_i].flux, ordered[b_i].flux, empty, empty,
                        min_n_required=min_n_required,
                    )
                ua = ua[keep_a]
                orig_a = orig_a[keep_a]
            if bool(disk_valid[a_i]) and ub.shape[0] > 0:
                cos_a = math.cos(min(math.pi, r_rad[a_i] + match_rad)) - 1e-12
                keep_b = (ub @ np.array([ux[a_i], uy[a_i], uz[a_i]])) >= cos_a
                if min_n_required > 0 and int(keep_b.sum()) < min_n_required:
                    empty = np.zeros((0,), dtype=np.int64)
                    return _estimate_from_matched_flux(
                        ordered[a_i].flux, ordered[b_i].flux, empty, empty,
                        min_n_required=min_n_required,
                    )
                ub = ub[keep_b]
                orig_b = orig_b[keep_b]
            _n, ma, mb = match_sky_indices(ua, ub, match_rad)
            return _estimate_from_matched_flux(
                ordered[a_i].flux, ordered[b_i].flux,
                orig_a[ma], orig_b[mb],
                min_n_required=min_n_required,
            )
        return estimate_pair_wcs(
            ordered[a_i].flux, ordered[a_i].pos, wcs_list[a_i],
            ordered[b_i].flux, ordered[b_i].pos, wcs_list[b_i],
            match_r=match_radius_px,
            shape_a=shape_list[a_i], shape_b=shape_list[b_i],
        )

    all_indices = np.arange(n_frames, dtype=np.int64)
    _scan_state = [time.monotonic()]
    _popped_parents = [0]
    _cap_parents_per_bin = (n_frames > _SPATIAL_BIN_CAP_MIN_FRAMES)

    def _explore_component(start_idx: int, already_assigned: np.ndarray):
        """Run two-level spatial-diversity BFS starting from ``start_idx``."""
        comp_resolved = np.zeros(n_frames, dtype=bool)
        comp_resolved[start_idx] = True
        comp_anchor = id_list[start_idx]
        comp_factors: dict[str, list[float]] = {
            comp_anchor: [1.0, 1.0, 1.0]
        }
        comp_links: list[dict] = []
        comp_depth: dict[str, int] = {comp_anchor: 0}
        comp_count = 1

        primary_q: deque[int] = deque([start_idx])
        secondary_q: deque[int] = deque()
        seen_bins: set = set()
        bin_order: list = []
        bin_expansions: dict[Any, int] = {}
        bin_secondary: dict[Any, list[int]] = {}
        start_bk = bin_keys[start_idx]
        if start_bk is not None:
            seen_bins.add(start_bk)
            bin_order.append(start_bk)

        def _refill_secondary_queue() -> None:
            per_bin: list[list[int]] = []
            for bk in bin_order:
                cands = bin_secondary.pop(bk, None)
                if not cands:
                    continue
                used = bin_expansions.get(bk, 0)
                budget = (
                    max(0, _MAX_PARENTS_PER_SKY_BIN - used)
                    if _cap_parents_per_bin
                    else len(cands)
                )
                if budget <= 0:
                    continue
                cands.sort(key=lambda idx: (-int(pos_counts[idx]), int(idx)))
                per_bin.append(cands[:budget])
            if not per_bin:
                return
            max_len = max(len(t) for t in per_bin)
            for tier in range(max_len):
                for t in per_bin:
                    if tier < len(t):
                        secondary_q.append(t[tier])

        while True:
            if primary_q:
                parent_idx = primary_q.popleft()
            else:
                if not secondary_q:
                    _refill_secondary_queue()
                if not secondary_q:
                    break
                parent_idx = secondary_q.popleft()

            bk = bin_keys[parent_idx]
            if bk is not None:
                used = bin_expansions.get(bk, 0)
                if _cap_parents_per_bin and used >= _MAX_PARENTS_PER_SKY_BIN:
                    continue
                bin_expansions[bk] = used + 1

            _popped_parents[0] += 1
            if progress_callback is not None:
                _now = time.monotonic()
                if (_now - _scan_state[0]) >= 1.0:
                    _scan_state[0] = _now
                    try:
                        progress_callback(
                            f"[ZEGRID] ZeGrid: building relative photometric plan — "
                            f"resolved {int(comp_count)}/{int(n_frames)} "
                            f"(frontier {int(_popped_parents[0])}/{int(comp_count)})",
                            None, "INFO",
                        )
                    except Exception:  # noqa: BLE001
                        pass

            if int(pos_counts[parent_idx]) < min_common_stars:
                continue
            blocked = comp_resolved | already_assigned
            unresolved = np.nonzero(~blocked)[0]
            if unresolved.size == 0:
                break
            unresolved = unresolved[pos_counts[unresolved] >= min_common_stars]
            if unresolved.size == 0:
                continue
            parent_id = id_list[parent_idx]
            candidates = _filter_candidates_for(parent_idx, unresolved)
            for child_idx in candidates.tolist():
                if comp_resolved[child_idx] or already_assigned[child_idx]:
                    continue
                ov = _pair_overlap_bfs(parent_idx, child_idx)
                if ov < min_overlap_fraction:
                    continue
                est = _estimate_pair_indices(
                    parent_idx, child_idx, min_n_required=min_common_stars
                )
                channel_counts = {
                    str(c): int(est["channels"][c]["n"])
                    for c in CHANNEL_NAMES
                }
                if min(channel_counts.values()) < min_common_stars:
                    continue
                child_id = id_list[child_idx]
                pf = comp_factors[parent_id]
                coeffs = []
                for c in range(3):
                    q = est["channels"][CHANNEL_NAMES[c]]["coeff_to_apply_to_child"]
                    # ``q`` IS the factor to apply to the child to bring it to the
                    # parent's scale (median of parent/child flux). Applying the
                    # parent's own anchor factor afterwards gives the child's
                    # anchor factor: factor(child) = factor(parent) * q.
                    coeffs.append(_round_coeff(pf[c] * q))
                child_links = {}
                for c in CHANNEL_NAMES:
                    e = est["channels"][c]
                    child_links[str(c)] = {
                        "n": int(e["n"]),
                        "median_ratio_b_over_a": (
                            float(e["median_ratio_b_over_a"])
                            if e["median_ratio_b_over_a"] is not None else None
                        ),
                        "coeff_to_apply_to_child": (
                            float(e["coeff_to_apply_to_child"])
                            if e["coeff_to_apply_to_child"] is not None else None
                        ),
                        "mad_ratio": (
                            float(e["mad_ratio"])
                            if e["mad_ratio"] is not None else None
                        ),
                    }
                depth = int(comp_depth[parent_id]) + 1 if parent_id in comp_depth else 1
                comp_factors[child_id] = coeffs
                comp_links.append(
                    {
                        "frame_id": child_id,
                        "parent_frame_id": parent_id,
                        "depth": depth,
                        "overlap_fraction": float(ov),
                        # REWORK-1 M1: UNIQUE common-star count (bijective match),
                        # published in the plan and therefore in the manifest.
                        "n_unique": int(est["n_unique"]),
                        "channels": child_links,
                    }
                )
                comp_depth[child_id] = depth
                comp_resolved[child_idx] = True
                comp_count += 1
                cbk = bin_keys[child_idx]
                if cbk is None:
                    primary_q.append(child_idx)
                elif cbk not in seen_bins:
                    seen_bins.add(cbk)
                    bin_order.append(cbk)
                    primary_q.append(child_idx)
                else:
                    bin_secondary.setdefault(cbk, []).append(child_idx)
                _plan_progress(comp_count, n_frames)
        return comp_anchor, comp_factors, comp_links, comp_resolved

    # REWORK-11: robust majority connected-component anchor selection.
    # Fast-path: if ordered[0] resolves >= ceil(n_frames / 2), stop immediately!
    global_visited = np.zeros(n_frames, dtype=bool)
    best_anchor = anchor
    best_factors: dict[str, list[float]] = {anchor: [1.0, 1.0, 1.0]}
    best_links: list[dict] = []
    best_resolved = np.zeros(n_frames, dtype=bool)
    best_count = 0

    for seed_idx in range(n_frames):
        if global_visited[seed_idx]:
            continue
        remaining_unvisited = int((~global_visited).sum())
        if remaining_unvisited <= best_count:
            break
        if int(pos_counts[seed_idx]) < min_common_stars:
            global_visited[seed_idx] = True
            if best_count == 0:
                best_anchor = id_list[seed_idx]
                best_factors = {best_anchor: [1.0, 1.0, 1.0]}
                best_links = []
                best_resolved = np.zeros(n_frames, dtype=bool)
                best_resolved[seed_idx] = True
                best_count = 1
            if best_count * 2 >= n_frames:
                break
            continue
        c_anchor, c_factors, c_links, c_resolved = _explore_component(
            seed_idx, global_visited
        )
        c_count = int(len(c_factors))
        global_visited |= c_resolved
        if c_count > best_count:
            best_anchor = c_anchor
            best_factors = c_factors
            best_links = c_links
            best_resolved = c_resolved
            best_count = c_count
        # Fast-path: strict/ceil majority cannot be beaten by any remaining set
        if best_count * 2 >= n_frames:
            break

    anchor = best_anchor
    factors = best_factors
    links = best_links
    resolved_mask = best_resolved

    # Every measurement that got no coefficient is an explicit refusal.
    if not bool(resolved_mask.all()):
        unresolved_final = np.nonzero(~resolved_mask)[0]
        n_refused = int(unresolved_final.size)
        _ref_state = [0.0]

        def _refusal_progress(done: int, *, force: bool = False) -> None:
            if progress_callback is None:
                return
            now = time.monotonic()
            if not force and (now - _ref_state[0]) < 0.5 and done < n_refused:
                return
            _ref_state[0] = now
            try:
                progress_callback(
                    f"[ZEGRID] ZeGrid: building relative photometric plan — "
                    f"diagnosing refusals {int(done)}/{int(n_refused)}",
                    None, "INFO",
                )
            except Exception:  # noqa: BLE001
                pass

        for k_ref, m_idx in enumerate(unresolved_final.tolist()):
            fid = id_list[m_idx]
            if k_ref >= _MAX_DETAILED_REFUSALS:
                refusals.append(
                    {
                        "frame_id": fid,
                        "reason": (
                            f"insufficient photometric constraint (detailed pair "
                            f"diagnostic capped at first {_MAX_DETAILED_REFUSALS} "
                            f"of {n_refused} unresolved frame(s))"
                        ),
                        "best_overlap": None,
                        "best_common_stars": None,
                    }
                )
                continue
            best_ov = 0.0
            best_n = 0
            others = all_indices[all_indices != m_idx]
            cand_p = _filter_candidates_for(m_idx, others)
            if _cap_parents_per_bin and cand_p.size > _MAX_PARENTS_PER_SKY_BIN:
                by_bin: dict[Any, list[int]] = {}
                none_bin: list[int] = []
                for p_idx in cand_p.tolist():
                    pbk = bin_keys[p_idx]
                    if pbk is None:
                        none_bin.append(p_idx)
                    else:
                        by_bin.setdefault(pbk, []).append(p_idx)
                kept: list[int] = list(none_bin)
                for pbk in sorted(by_bin.keys()):
                    grp = by_bin[pbk]
                    if len(grp) > _MAX_PARENTS_PER_SKY_BIN:
                        grp.sort(
                            key=lambda idx: (
                                -int(resolved_mask[idx]),
                                -int(pos_counts[idx]),
                                int(idx),
                            )
                        )
                        grp = grp[:_MAX_PARENTS_PER_SKY_BIN]
                    kept.extend(grp)
                kept.sort()
                cand_p = np.asarray(kept, dtype=np.int64)
            for p_idx in cand_p.tolist():
                ov = _pair_overlap_refusal(p_idx, m_idx, best_ov)
                if ov > best_ov:
                    best_ov = ov
                if _prefilter and ov < min_overlap_fraction:
                    continue
                if _prefilter and min(int(pos_counts[p_idx]), int(pos_counts[m_idx])) <= best_n:
                    continue
                est = _estimate_pair_indices(p_idx, m_idx)
                n = min(int(est["channels"][c]["n"]) for c in CHANNEL_NAMES)
                if n > best_n:
                    best_n = n
            if best_ov < min_overlap_fraction and best_n < min_common_stars:
                reason = (
                    f"insufficient photometric constraint: best pair overlap "
                    f"{best_ov:.3f} (< {min_overlap_fraction}) and best common "
                    f"stars per channel {best_n} (< {min_common_stars})"
                )
            elif best_ov >= min_overlap_fraction and best_n < min_common_stars:
                reason = (
                    f"insufficient photometric constraint: best pair overlap "
                    f"{best_ov:.3f} (>= {min_overlap_fraction}, OK) but best "
                    f"common stars per channel {best_n} (< {min_common_stars})"
                )
            elif best_ov >= min_overlap_fraction and best_n >= min_common_stars:
                reason = (
                    f"disconnected from anchor component (best pair overlap "
                    f"{best_ov:.3f} >= {min_overlap_fraction}, best common "
                    f"stars per channel {best_n} >= {min_common_stars})"
                )
            else:
                reason = (
                    f"insufficient photometric constraint: best pair overlap "
                    f"{best_ov:.3f} (< {min_overlap_fraction}) (best common "
                    f"stars per channel {best_n} >= {min_common_stars})"
                )
            refusals.append(
                {
                    "frame_id": fid,
                    "reason": reason,
                    "best_overlap": float(best_ov),
                    "best_common_stars": int(best_n),
                }
            )
            _refusal_progress(k_ref + 1)
        _refusal_progress(n_refused, force=True)
    _plan_progress(n_frames, n_frames, force=True)  # always signal completion
    return RelativePhotometryPlan(
        anchor_frame_id=anchor,
        factors=factors,
        links=links,
        refusals=refusals,
        thresholds=thresholds,
    )


#: Minimum corpus size before the parallel measurement path is used
#: (REWORK-4). Below this, the sequential loop is faster and always used.
MIN_PARALLEL_FRAMES = 8


@dataclass(frozen=True)
class _MeasureFailure:
    """Fail-closed marker returned by the parallel worker for ONE frame."""

    frame_id: str
    reason: str

    def to_dict(self) -> dict:
        return {"frame_id": self.frame_id, "reason": self.reason}


def _measure_frames_worker(task) -> object:
    """Picklable per-frame measurement worker (REWORK-4 parallel path).

    ``task = (frame_desc, decode_fn)``; decodes the frame, detects the
    NON-SATURATED stars, reads the WCS and returns the COMPACT
    :class:`FrameMeasurement` (positions + fluxes + peak + WCS + shape) —
    never the decoded pixels, so memory stays O(1 frame) per worker. Any
    per-frame failure is returned as a :class:`_MeasureFailure` (the parent
    keeps the fail-closed ``failures`` list identical to the sequential path).
    Deterministic: identical per-frame logic to the sequential loop.
    """
    try:
        desc, decode_fn = task
        hwc = np.asarray(decode_fn(desc), dtype=np.float32)
        pos, flux, peak = detect_stars(hwc)
        wcs = None
        try:
            wcs = desc.wcs()
        except Exception:  # noqa: BLE001 - unreadable WCS -> overlap refused
            wcs = None
        shape = tuple(int(v) for v in desc.shape_hw)
        return FrameMeasurement(
            frame_id=str(desc.frame_id.logical_path),
            shape_hw=shape, wcs=wcs, pos=pos, flux=flux, peak=peak,
        )
    except Exception as exc:  # noqa: BLE001 - fail-closed per-frame failure
        fid = str(getattr(task[0], "frame_id", "?"))
        return _MeasureFailure(frame_id=fid, reason=f"measurement failed: {exc}")


def _measure_progress_note(done, total, ordered, progress_callback) -> None:
    """Parent-side per-completed-frame console progress (machine shape)."""
    if progress_callback is None:
        return
    try:
        fid = str(ordered[int(done) - 1].frame_id.logical_path)
        progress_callback(
            f"[ZEGRID] ZeGrid: estimating relative photometric "
            f"normalization — frame {int(done)}/{int(total)} ({fid})",
            None,
            "INFO",
        )
    except Exception:  # noqa: BLE001 - progress never fatal
        pass


def _measure_stage_note(done, total, stage_callback) -> None:
    """Parent-side per-completed-frame STAGE progress (REWORK-5).

    ``stage_callback(done, total)`` feeds the GUI phase/tile counter through
    the engine's 3-int progress wire (``progress_callback(stage, current,
    total)`` — see ``_stage_live`` in the orchestrator). Never fatal.
    """
    if stage_callback is None:
        return
    try:
        stage_callback(int(done), int(total))
    except Exception:  # noqa: BLE001 - progress never fatal
        pass


def measure_frames(descs, decode_fn,
                   progress_callback=None,
                   workers: int | None = None,
                   stage_callback=None) -> tuple[list, list]:
    """Measure every frame descriptor with an existing decoder.

    ``decode_fn(desc) -> HWC float32`` (the product decoder, called BEFORE the
    plan is armed, so the measurements use raw pixels). Returns
    ``(measurements, failures)`` where ``failures`` is a list of
    ``{frame_id, reason}`` for frames whose WCS/pixels could not be measured;
    failures become refusals in the plan.

    ``workers`` (REWORK-4): when ``> 1`` AND the corpus has at least
    :data:`MIN_PARALLEL_FRAMES` frames, the per-frame work (decode + star
    detection + WCS) runs through the engine's OWN parallel machinery
    (``parallel.pmap``, the same mechanism ``compute_global_gauge`` uses);
    every worker returns only the compact :class:`FrameMeasurement` (memory
    O(1 frame) per worker, never the decoded pixels), results are ordered in
    task order, and per-frame failures stay fail-closed in the same list.
    Any pmap unavailability, pickling failure or pool failure falls back to
    the deterministic sequential loop (same science, same failures). The
    plan derivation happens in the PARENT exactly as before, so the anchored
    plan (anchor = first frame in stable frame-id order, coefficients,
    digest) is bit-identical sequential vs parallel.

    ``progress_callback`` (REWORK-3): one call is emitted per completed
    frame — from the PARENT, as results arrive (``pmap``'s own progress hook),
    never from the workers — with the EXACT engine call shape
    ``(message, None, level)`` used by ``zemosaic_zegrid_mode._emit``
    (message tagged ``[ZEGRID]``, level an uppercase string). This keeps the
    GUI progress bar alive during the extra decode pass on large corpora
    (5019 frames on the real corpus); a failing callback is swallowed exactly
    like the engine does (progress must never fail the run).

    ``stage_callback`` (REWORK-5, optional): ``callable(done, total)`` invoked
    per completed frame — from the PARENT too — and forwarded by the product
    wiring to the engine's 3-int stage wire (``progress_callback(stage,
    current, total)``), so the GUI tile counter advances during the estimation
    instead of staying stuck at 0/N. Never fatal.
    """
    total = len(descs)
    ordered = list(descs)
    if (
        workers is not None
        and int(workers) > 1
        and total >= MIN_PARALLEL_FRAMES
    ):
        try:
            # Lazy import: the module stays importable without the engine;
            # ``parallel`` is already loaded by any product run.
            from zemosaic.core.zegrid import parallel as _zpar

            def _parallel_progress(done, _t):
                _measure_stage_note(done, _t, stage_callback)
                _measure_progress_note(done, _t, ordered, progress_callback)

            tasks = [(d, decode_fn) for d in ordered]
            results = _zpar.pmap(
                _measure_frames_worker, tasks, int(workers),
                progress_callback=(
                    _parallel_progress if (
                        progress_callback is not None
                        or stage_callback is not None
                    ) else None
                ),
            )
            measurements = [
                r for r in results if isinstance(r, FrameMeasurement)
            ]
            failures = [
                r.to_dict() for r in results
                if isinstance(r, _MeasureFailure)
            ]
            return measurements, failures
        except Exception:  # noqa: BLE001 - deterministic sequential fallback
            pass
    measurements: list[FrameMeasurement] = []
    failures: list[dict] = []
    for index, d in enumerate(ordered):
        fid = str(d.frame_id.logical_path)
        _measure_stage_note(index + 1, total, stage_callback)
        if progress_callback is not None:
            _measure_progress_note(index + 1, total, ordered, progress_callback)
        try:
            hwc = np.asarray(decode_fn(d), dtype=np.float32)
            pos, flux, peak = detect_stars(hwc)
            wcs = None
            try:
                wcs = d.wcs()
            except Exception:
                wcs = None
            shape = tuple(int(v) for v in d.shape_hw)
            measurements.append(
                FrameMeasurement(
                    frame_id=fid, shape_hw=shape, wcs=wcs,
                    pos=pos, flux=flux, peak=peak,
                )
            )
        except Exception as exc:  # noqa: BLE001 - fail-closed refusal
            failures.append(
                {"frame_id": fid, "reason": f"measurement failed: {exc}"}
            )
    return measurements, failures
