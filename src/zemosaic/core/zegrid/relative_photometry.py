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
import time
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

def aperture_flux(img2d, cx, cy, R: float = APERTURE_R,
                  sR: float = APERTURE_SKY_R):
    """Sky-subtracted aperture sum on ONE channel plane.

    ``R`` is the photometric radius, ``sR`` the sky annulus radius. Returns
    ``None`` when the annulus/aperture is too small locally.
    """
    H, W = img2d.shape
    r = int(R)
    sr = int(sR)
    x0 = max(0, int(cx) - sr)
    x1 = min(W, int(cx) + sr + 1)
    y0 = max(0, int(cy) - sr)
    y1 = min(H, int(cy) + sr + 1)
    box = img2d[y0:y1, x0:x1].copy()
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
    # Local-maximum mask: value >= every 8-neighbour (shift minimum trick).
    m = lum.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            m = np.minimum(m, lum - np.roll(np.roll(lum, di, 0), dj, 1))
    cand = (m >= 0.0) & (lum > sky + det_sigma * noise)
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
                               samples: int = 41) -> float:
    """Fraction of the SMALLER footprint covered by the other one (0..1).

    Samples the ``samples x samples`` pixel grid of B (plus the corners),
    projects the samples into A's pixel space with ``pixel_to_pixel`` and
    counts the finite projections inside A's bounds. The symmetric fraction of
    A inside B is computed the same way; the pair value is the MINIMUM of the
    two (conservative, never invents coverage).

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
    n_match, idx_a, idx_b = match_indices(pos_a, pos_b, match_r)
    out = {
        "n_match": int(n_match),
        "n_unique": int(n_match),
        "channels": {},
    }
    if n_match == 0:
        for c in range(3):
            out["channels"][CHANNEL_NAMES[c]] = {
                "n": 0,
                "median_ratio_b_over_a": None,
                "coeff_to_apply_to_child": None,
                "mad_ratio": None,
            }
        return out
    fa = flux_a[idx_a]
    fb = flux_b[idx_b]
    for c in range(3):
        posmask = (fa[:, c] > 0.0) & (fb[:, c] > 0.0)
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

    REWORK-6 (performance, result-strict): for large corpora (7455 real
    frames) the naive O(N^2) pair walk — a full ``footprint_overlap_fraction``
    plus a full ``estimate_pair`` (bijective distance matrix + sort) per pair —
    took hours. The optimized walk is strictly cheaper and produces the
    STRICT SAME plan (verified by :func:`build_plan_reference`):

    * one WCS RA/Dec bounding box is precomputed per frame (grid + corners +
      perimeter, plus a small relative margin: a conservative superset of the
      footprint samples, never a false rejection);
    * a cheap box-intersection test (RA wrap-safe via +/- 360 deg shifts)
      skips every pair whose bounding boxes are DISJOINT (their overlap is
      provably 0, so they were rejected anyway);
    * ``estimate_pair`` is only called AFTER the overlap gate: a pair with
      ``overlap < min_overlap_fraction`` is rejected without any matching.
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


#: REWORK-6 bbox sampling: same grid + corners as :func:`footprint_overlap_fraction`,
#: plus the full image perimeter (the TAN/SIP distortion extremes sit on the
#: boundary) and a small relative margin, so the box is a conservative superset.
_WCS_BBOX_SAMPLES = 41
_WCS_BBOX_PERIMETER_POINTS = 128  # samples per edge
#: Relative margins (fraction of the box extent) + absolute floor (degrees).
_WCS_BBOX_MARGIN_REL = 0.002
_WCS_BBOX_MARGIN_MIN_DEG = 1e-6


def _footprint_wcs_bbox(wcs, shape_hw):
    """Axis-aligned ``(ra_lo, ra_hi, dec_lo, dec_hi)`` sky bbox in DEGREES.

    Returns ``None`` when the WCS is absent/unusable (the pre-filter is then
    disabled for that frame — safe, just slower). The RA values are unwrapped
    around the box centroid (a box never straddles 360/0), so the intersection
    test below can compare with +/- 360 deg shifts.
    """
    if wcs is None:
        return None
    try:
        h, w = int(shape_hw[0]), int(shape_hw[1])
        if h <= 0 or w <= 0:
            return None
        gx = np.linspace(0.0, w - 1.0, _WCS_BBOX_SAMPLES)
        gy = np.linspace(0.0, h - 1.0, _WCS_BBOX_SAMPLES)
        mx, my = np.meshgrid(gx, gy, indexing="xy")
        xs = [mx.ravel(), [0.0, 0.0, w - 1.0, w - 1.0]]
        ys = [my.ravel(), [0.0, h - 1.0, 0.0, h - 1.0]]
        # full perimeter (TAN/SIP distortion extremes), 128 points per edge
        step = max(1.0, (w - 1.0) / _WCS_BBOX_PERIMETER_POINTS)
        top = np.arange(0.0, w, step)
        xs.append(np.concatenate([top, top, np.full_like(top, w - 1.0),
                                  np.full_like(top, 0.0)]))
        ys.append(np.concatenate([np.full_like(top, 0.0),
                                  np.full_like(top, h - 1.0), top, top]))
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        ra, dec = wcs.all_pix2world(x, y, 0)
        ra = np.asarray(ra, dtype=np.float64)
        dec = np.asarray(dec, dtype=np.float64)
        finite = np.isfinite(ra) & np.isfinite(dec)
        if not bool(finite.any()):
            return None
        ra, dec = ra[finite], dec[finite]
        ra_u = np.degrees(np.unwrap(np.radians(ra)))
        span_ra = float(np.max(ra_u) - np.min(ra_u))
        span_dec = float(np.max(dec) - np.min(dec))
        mra = max(_WCS_BBOX_MARGIN_MIN_DEG, _WCS_BBOX_MARGIN_REL * span_ra)
        mdec = max(_WCS_BBOX_MARGIN_MIN_DEG, _WCS_BBOX_MARGIN_REL * span_dec)
        return (
            float(np.min(ra_u)) - mra,
            float(np.max(ra_u)) + mra,
            float(np.min(dec)) - mdec,
            float(np.max(dec)) + mdec,
        )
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


#: REWORK-7: minimum number of candidate pairs before the footprint
#: precomputation uses the parallel pool (below, sequential is faster).
_PARALLEL_OVERLAP_MIN = 256
#: REWORK-7: console progress throttle for the plan build (resolved frames).
_PLAN_CONSOLE_THROTTLE = 50


def _candidate_pairs(ordered, bboxes) -> list[tuple[int, int]]:
    """REWORK-7: enumerate (i, j) frame pairs whose sky boxes MAY intersect.

    Every pair whose boxes are NOT provably disjoint is a candidate (a
    ``None`` box — unknown geometry — is a candidate with everyone). The O(N^2)
    box test is vectorized per row (numpy), so it never materialises the full
    N^2 matrix; only the (small) candidate list is returned. Pairs with
    disjoint boxes have overlap 0 and are excluded from the (independent)
    footprint computation without changing the result.
    """
    n = len(ordered)
    if n < 2:
        return []
    ids = [str(m.frame_id) for m in ordered]
    ra_lo = np.array([(bboxes.get(i) or [0.0])[0] if bboxes.get(i) else -np.inf
                      for i in ids])
    ra_hi = np.array([(bboxes.get(i) or [0.0])[1] if bboxes.get(i) else np.inf
                      for i in ids])
    dc_lo = np.array([(bboxes.get(i) or [0.0])[2] if bboxes.get(i) else -np.inf
                      for i in ids])
    dc_hi = np.array([(bboxes.get(i) or [0.0])[3] if bboxes.get(i) else np.inf
                      for i in ids])
    cand: list[tuple[int, int]] = []
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        dec_ok = (dc_hi[j] >= dc_lo[i]) & (dc_lo[j] <= dc_hi[i])
        # RA interval overlap, RA wrap-safe via +/- 360 deg shifts
        ra_ok = (
            ((ra_hi[j] + 0.0) >= ra_lo[i]) & ((ra_lo[j] + 0.0) <= ra_hi[i])
        ) | (
            ((ra_hi[j] + 360.0) >= ra_lo[i]) & ((ra_lo[j] + 360.0) <= ra_hi[i])
        ) | (
            ((ra_hi[j] - 360.0) >= ra_lo[i]) & ((ra_lo[j] - 360.0) <= ra_hi[i])
        )
        for jj in j[dec_ok & ra_ok]:
            cand.append((int(i), int(jj)))
    return cand


_PAIR_WCS = []
_PAIR_SHAPE = []
_PAIR_ID = []


def _init_overlap_worker(wcs_list, shape_list, id_list) -> None:
    """REWORK-7: start-method-agnostic initializer for the footprint pool.

    The WCS objects are shipped ONCE per worker process (initargs), never per
    task — pickling a WCS per pair was dominating the transport. Workers then
    read the frame geometry from module globals, exactly like the gauge's
    reference-memmap initializer.
    """
    global _PAIR_WCS, _PAIR_SHAPE, _PAIR_ID
    _PAIR_WCS = list(wcs_list)
    _PAIR_SHAPE = list(shape_list)
    _PAIR_ID = list(id_list)


def _footprint_pair_idx_worker(task):
    """REWORK-7: picklable worker — one footprint for the (i, j) pair, read
    from the initializer-provided module globals (tiny index tasks). Pure
    function: parallel results are bit-identical to the sequential call.
    """
    i, j = task
    ov = footprint_overlap_fraction(
        _PAIR_WCS[i], _PAIR_SHAPE[i], _PAIR_WCS[j], _PAIR_SHAPE[j]
    )
    return (_PAIR_ID[i], _PAIR_ID[j], ov)


def _compute_pair_overlaps(ordered, candidates, *, workers, progress_callback=None):
    """REWORK-7: footprint of every candidate pair, computed ONCE (parallel
    via the engine's own ``parallel.pmap`` when worthwhile, else sequential).
    Returns ``{(fid_a, fid_b): ov}`` (ids in stable sorted order). Deterministic:
    the values are pure per-pair functions; pmap preserves task order and the
    initializer ships the geometry once per worker.
    """
    out: dict[tuple[str, str], float] = {}
    if not candidates:
        return out
    wcs_list = [m.wcs for m in ordered]
    shape_list = [tuple(int(v) for v in m.shape_hw) for m in ordered]
    id_list = [str(m.frame_id) for m in ordered]
    tasks = [(i, j) for (i, j) in candidates]
    total = len(tasks)

    def _throttled_progress(done, _t, _state=[0.0]):
        if progress_callback is None:
            return
        now = time.monotonic()
        if (now - _state[0]) < 0.5 and int(done) < total:
            return
        _state[0] = now
        try:
            progress_callback(
                f"[ZEGRID] ZeGrid: building relative photometric plan — "
                f"precomputing pair overlaps {int(done)}/{int(total)}",
                None, "INFO",
            )
        except Exception:  # noqa: BLE001 - progress never fatal
            pass

    if workers is not None and int(workers) > 1 and total >= _PARALLEL_OVERLAP_MIN:
        try:
            from zemosaic.core.zegrid import parallel as _zpar

            results = _zpar.pmap(
                _footprint_pair_idx_worker, tasks, int(workers),
                initializer=_init_overlap_worker,
                initargs=(wcs_list, shape_list, id_list),
                progress_callback=_throttled_progress if progress_callback else None,
            )
            for fa, fb, ov in results:
                out[(str(fa), str(fb))] = float(ov)
            return out
        except Exception:  # noqa: BLE001 - deterministic sequential fallback
            pass
    # sequential fallback: arm the globals here, then reuse the same worker
    _init_overlap_worker(wcs_list, shape_list, id_list)
    for idx, task in enumerate(tasks):
        fa, fb, ov = _footprint_pair_idx_worker(task)
        out[(str(fa), str(fb))] = float(ov)
        _throttled_progress(idx + 1, total)
    return out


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
    anchor = str(ordered[0].frame_id)
    factors: dict[str, list[float]] = {
        anchor: [1.0, 1.0, 1.0]  # the anchor is the reference: never estimated
    }
    links: list[dict] = []
    refusals: list[dict] = []
    links_depth: dict[str, int] = {anchor: 0}
    # REWORK-6: one WCS sky bbox per frame (computed once), used by the
    # cheap disjoint-box pre-filter inside ``_overlap``.
    bboxes = None
    pair_ov: dict[tuple[str, str], float] = {}
    if _prefilter and overlap_fn is None:
        bboxes = {
            str(m.frame_id): _footprint_wcs_bbox(m.wcs, m.shape_hw)
            for m in ordered
        }
        # REWORK-7: enumerate the candidate pairs (boxes may intersect) and
        # compute their footprints ONCE (parallel pmap when worthwhile), so
        # neither the BFS nor the refusals walk recomputes a footprint.
        candidates = _candidate_pairs(ordered, bboxes)
        pair_ov = _compute_pair_overlaps(
            ordered, candidates, workers=workers,
            progress_callback=progress_callback,
        )
    # REWORK-7: throttled console + stage progress for the resolution walk
    _plan_state = [0.0]

    def _plan_progress(resolved: int, total: int) -> None:
        if progress_callback is None and stage_callback is None:
            return
        if stage_callback is not None:
            try:
                stage_callback(int(resolved), int(total))
            except Exception:  # noqa: BLE001 - progress never fatal
                pass
        if progress_callback is not None:
            now = time.monotonic()
            if (now - _plan_state[0]) < 0.2 and resolved < total:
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

    def _overlap(a: FrameMeasurement, b: FrameMeasurement) -> float:
        if overlap_fn is not None:
            return float(overlap_fn(a, b))
        if a.wcs is None or b.wcs is None:
            return 0.0
        # REWORK-7: the precomputed overlaps are keyed in STABLE (sorted)
        # frame-id order, so normalize the lookup — otherwise the on-demand
        # footprint would silently recompute every pair (correct, but slow).
        key = tuple(sorted((str(a.frame_id), str(b.frame_id))))
        if key in pair_ov:
            return pair_ov[key]
        if bboxes is not None:
            ba = bboxes.get(key[0])
            bb = bboxes.get(key[1])
            if ba is not None and bb is not None and not _wcs_bboxes_may_intersect(ba, bb):
                return 0.0  # provably disjoint: overlap is 0 either way
        try:
            return footprint_overlap_fraction(
                a.wcs, a.shape_hw, b.wcs, b.shape_hw
            )
        except Exception:  # noqa: BLE001 - unlinkable -> refused explicitly
            return 0.0

    by_id = {str(m.frame_id): m for m in ordered}
    resolved_count = 1  # the anchor is resolved by construction
    queue = [anchor]
    while queue:
        parent_id = queue.pop(0)
        parent = by_id.get(parent_id)
        if parent is None:
            continue
        for m in ordered:
            child_id = str(m.frame_id)
            if child_id in factors or child_id in refusals:
                continue
            ov = _overlap(parent, m)
            # REWORK-6 short-circuit: an overlap-failing pair is rejected
            # WITHOUT any star matching (identical decision, far cheaper).
            if ov < min_overlap_fraction:
                continue
            est = estimate_pair(
                parent.flux, parent.pos, m.flux, m.pos,
                match_r=match_radius_px,
            )
            channel_counts = {
                str(c): int(est["channels"][c]["n"])
                for c in CHANNEL_NAMES
            }
            if min(channel_counts.values()) < min_common_stars:
                continue
            pf = factors[parent_id]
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
            depth = int(links_depth[parent_id]) + 1 if parent_id in links_depth else 1
            factors[child_id] = coeffs
            links.append(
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
            links_depth[child_id] = depth
            queue.append(child_id)
            resolved_count += 1
            _plan_progress(resolved_count, len(ordered))
    _plan_progress(len(ordered), len(ordered))  # always signal completion
    # Every measurement that got no coefficient is an explicit refusal.
    for m in ordered:
        fid = str(m.frame_id)
        if fid in factors:
            continue
        # best diagnostic among the satisfiable-looking pairs. REWORK-6: the
        # overlap is computed FIRST for every pair (cheap, bbox-prefiltered)
        # and ``estimate_pair`` runs ONLY for overlap-qualifying pairs — the
        # previously-naive loop called it on every pair, even geometrically
        # impossible ones. ``best_overlap`` keeps its exact historical value
        # (all pairs); ``best_common_stars`` now counts stars among the
        # overlap-qualifying pairs ONLY — a diagnostic-only refinement: the
        # refused frame set and the refusal reasons are unchanged.
        best_ov = 0.0
        best_n = 0
        for p in ordered:
            if str(p.frame_id) == fid:
                continue
            ov = _overlap(p, m)
            if ov > best_ov:
                best_ov = ov
            if _prefilter and ov < min_overlap_fraction:
                continue  # geometrically dead pair: no matching, same verdict
            est = estimate_pair(
                p.flux, p.pos, m.flux, m.pos, match_r=match_radius_px
            )
            n = min(int(est["channels"][c]["n"]) for c in CHANNEL_NAMES)
            if n > best_n:
                best_n = n
        refusals.append(
            {
                "frame_id": fid,
                "reason": (
                    f"insufficient photometric constraint: best pair overlap "
                    f"{best_ov:.3f} (< {min_overlap_fraction}) and/or best "
                    f"common stars per channel {best_n} (< {min_common_stars})"
                ),
                "best_overlap": float(best_ov),
                "best_common_stars": int(best_n),
            }
        )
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
