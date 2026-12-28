"""ZM-550-M2a — pre-registered synthetic RGB mosaic scene generator + evaluator.

Implements the synthetic RGB mosaic scene generator and evaluator of
``docs/qualification/ZM-550-PROTOCOL-20261228.md``: a frozen scene generator
(``build_synthetic_rgb_mosaic_scene``) with a strict seed policy, plus a
truth-referenced evaluator (``evaluate_plan_against_truth``) and a multi-layout
Pass-2 runner (``stack_scene_with_plan``) over the canonical stacker.

Only public names are part of the pre-registered contract:

    DEV_SEEDS, RESERVED_VALIDATION_SEEDS, SyntheticSeedPolicyError,
    validate_benchmark_seed, AlignedFrameCrop, SyntheticMosaicScene,
    build_synthetic_rgb_mosaic_scene, evaluate_plan_against_truth,
    stack_scene_with_plan
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from astropy.stats import sigma_clipped_stats
from scipy.stats import spearmanr

from zemosaic.core.canonical_engine import CanonicalStackRequest
from zemosaic.core.canonical_streaming import (
    InMemoryCanonicalProvider,
    run_canonical_stack_streaming,
)
from zemosaic.core.zegrid.cell_offset import recenter_offsets_to_zero_point
from zemosaic.core.zegrid.geometry import GlobalCanvas, build_layout, cell_id
from zemosaic.core.zegrid.mosaic import assemble_canvas, verify_disjoint_exhaustive
from zemosaic.core.zegrid.photometric_plan import (
    ADMISSION_ADMITTED,
    DisconnectedPhotometricPlanError,
    PhotometricPlan,
    plan_sha256,
    plan_to_fixed_normalization,
    resolve_plan_cell_normalization,
)
from zemosaic.core.zegrid.seam import compute_boundary_step_metric

__all__ = [
    "DEV_SEEDS",
    "RESERVED_VALIDATION_SEEDS",
    "SyntheticSeedPolicyError",
    "validate_benchmark_seed",
    "AlignedFrameCrop",
    "SyntheticMosaicScene",
    "build_synthetic_rgb_mosaic_scene",
    "evaluate_plan_against_truth",
    "evaluate_residual_seam_against_truth",
    "stack_scene_with_plan",
]

# ---------------------------------------------------------------------------
# Constants & seed policy
# ---------------------------------------------------------------------------

DEV_SEEDS = (20261228, 20261229, 20261230)
RESERVED_VALIDATION_SEEDS = (20270101, 20270102, 20270103)


class SyntheticSeedPolicyError(ValueError):
    """Raised when a benchmark seed violates the pre-registered seed policy."""


def validate_benchmark_seed(seed: int, *, allow_reserved_validation: bool = False) -> int:
    """Validate and return a registered benchmark seed.

    Development/tuning may only use ``DEV_SEEDS``; ``RESERVED_VALIDATION_SEEDS``
    require ``allow_reserved_validation=True`` and are never used to build or
    solve scenes outside of that explicit opt-in.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SyntheticSeedPolicyError(
            f"seed {seed!r} is not an integer benchmark seed"
        )
    if seed in RESERVED_VALIDATION_SEEDS and not allow_reserved_validation:
        raise SyntheticSeedPolicyError(
            f"seed {seed} belongs to RESERVED_VALIDATION_SEEDS and is forbidden during development/tuning"
        )
    if seed not in DEV_SEEDS and seed not in RESERVED_VALIDATION_SEEDS:
        raise SyntheticSeedPolicyError(f"seed {seed} is not a registered benchmark seed")
    return int(seed)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AlignedFrameCrop:
    """One aligned frame crop on the synthetic canvas.

    ``bbox`` is ``(y0, y1, x0, x1)`` in canvas pixel indices (half-open).
    ``data`` holds ``float32`` raw ADU with ``NaN`` outside ``valid``.
    """

    frame_id: str
    bbox: tuple[int, int, int, int]  # (y0, y1, x0, x1)
    data: np.ndarray  # (y1-y0, x1-x0, 3) float32, NaN outside valid
    valid: np.ndarray  # (y1-y0, x1-x0) bool


@dataclass(frozen=True)
class SyntheticMosaicScene:
    """Pre-registered synthetic RGB mosaic scene and its ground truth."""

    seed: int
    canvas_shape_hw: tuple[int, int]  # (H, W)
    true_sky_rgb: np.ndarray  # (H, W, 3) float64
    frames: tuple[AlignedFrameCrop, ...]
    true_offset_rgb: np.ndarray  # (N, 3) float64, raw ~= sky - offset + noise
    true_sigma_sky: np.ndarray  # (N,) float64
    main_frame_ids: tuple[str, ...]
    isolated_frame_ids: tuple[str, ...]
    notch_frame_id: str


# ---------------------------------------------------------------------------
# Scene builder
# ---------------------------------------------------------------------------

_PANEL_PH = 56
_PANEL_PW = 56
_ROW_STARTS = (0, 40)
_COL_STARTS = (0, 36, 72)
_SATURATION_ADU = 65535.0
_COSMIC_RAY_ADU = 4500.0
_SATURATED_STAR_POSITIONS = ((24, 28), (48, 60), (70, 96))
_SATURATED_STAR_PEAK = 90000.0
_NON_SATURATED_STARS = 32
_SIGMA_PSF = 1.1


def _chamfer_mask(ph: int, pw: int) -> np.ndarray:
    """Valid mask with small corner chamfers (r + c < 3 -> False)."""
    valid = np.ones((ph, pw), dtype=bool)
    rr, cc = np.mgrid[0:ph, 0:pw]
    valid[rr + cc < 3] = False
    return valid


def _pick_cosmic_pixels(
    rng: np.random.Generator,
    valid: np.ndarray,
    n: int,
    keep_away_from: Sequence[tuple[int, int]],
    margin_px: int = 3,
) -> list[tuple[int, int]]:
    """Pick ``n`` deterministic valid pixels away from saturated star centers."""
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return []
    picks: list[tuple[int, int]] = []
    for idx in rng.integers(0, ys.size, size=max(10, 4 * n)):
        ry = int(ys[int(idx)])
        rx = int(xs[int(idx)])
        if all(abs(ry - cy) > margin_px or abs(rx - cx) > margin_px
               for (cy, cx) in keep_away_from):
            picks.append((ry, rx))
            if len(picks) >= n:
                break
    if len(picks) < n:
        for k in range(ys.size):
            picks.append((int(ys[k]), int(xs[k])))
            if len(picks) >= n:
                break
    return picks


def _make_frame(
    *,
    true_sky_rgb: np.ndarray,
    rng: np.random.Generator,
    frame_id: str,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    valid: np.ndarray,
    offset: np.ndarray,
    sigma: float,
    noise_free: bool,
) -> AlignedFrameCrop:
    """Build one AlignedFrameCrop: raw = sky - offset + noise (+ cosmic rays)."""
    ph, pw = y1 - y0, x1 - x0
    valid = np.asarray(valid, dtype=bool)
    sky_crop = true_sky_rgb[y0:y1, x0:x1]
    raw = sky_crop - offset[None, None, :]
    if not noise_free:
        raw = raw + rng.normal(0.0, sigma, size=raw.shape)
    # 2 deterministic cosmic-ray pixels per frame (+4500 ADU, all channels),
    # injected even when noise_free=True (outlier robustness is always tested).
    for (ry, rx) in _pick_cosmic_pixels(
        rng, valid, 2, _SATURATED_STAR_POSITIONS,
    ):
        raw[ry, rx, :] += _COSMIC_RAY_ADU
    raw = np.minimum(raw, _SATURATION_ADU)
    data = raw.astype(np.float32)
    data[~valid] = np.nan
    return AlignedFrameCrop(frame_id, (y0, y1, x0, x1), data, valid)


def build_synthetic_rgb_mosaic_scene(
    seed: int,
    *,
    noise_free: bool = False,
    include_isolated_component: bool = False,
    allow_reserved_validation: bool = False,
) -> SyntheticMosaicScene:
    """Build the pre-registered synthetic RGB mosaic scene for ``seed``."""
    seed = validate_benchmark_seed(seed, allow_reserved_validation=allow_reserved_validation)
    rng = np.random.default_rng(seed)

    H = 96
    W = 192 if include_isolated_component else 128

    # ------------------------------------------------------------------
    # True sky: normalized coordinates + per-channel gradients + nebulosity
    # + stellar field.
    # ------------------------------------------------------------------
    yy, xx = np.mgrid[0:H, 0:W]
    xn = xx / float(W)
    yn = yy / float(H)

    true_sky_rgb = np.empty((H, W, 3), dtype=np.float64)
    true_sky_rgb[:, :, 0] = (950.0 + 22.0 * xn + 14.0 * yn
                             + 8.0 * (xn - 0.5) * (yn - 0.5))
    true_sky_rgb[:, :, 1] = (1100.0 + 15.0 * xn + 20.0 * yn
                             - 6.0 * (xn - 0.5) ** 2)
    true_sky_rgb[:, :, 2] = (1250.0 + 10.0 * xn + 18.0 * yn
                             + 10.0 * (yn - 0.5) ** 2)

    # Diffuse nebulosity: 3 smooth 2-D Gaussian clouds, stronger in Blue (M45).
    for c, amp in enumerate((18.0, 28.0, 45.0)):
        cy = float(rng.uniform(0.15 * H, 0.85 * H))
        cx = float(rng.uniform(0.15 * W, 0.85 * W))
        sigma_px = float(rng.uniform(10.0, 18.0))
        cloud = amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2)
                               / (2.0 * sigma_px ** 2)))
        true_sky_rgb[:, :, c] += cloud

    # Stellar field: 35 Gaussian stars, sigma_psf = 1.1 px (FWHM ~ 2.6 px).
    for _k in range(_NON_SATURATED_STARS):
        cy = float(rng.uniform(4.0, H - 4.0))
        cx = float(rng.uniform(4.0, W - 4.0))
        peak = float(rng.uniform(400.0, 6000.0))
        color = np.asarray(rng.uniform(0.8, 1.3, size=3), dtype=np.float64)
        star = peak * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2)
                               / (2.0 * _SIGMA_PSF ** 2)))
        true_sky_rgb[:, :, :] += star[:, :, None] * color[None, None, :]
    for (cy, cx) in _SATURATED_STAR_POSITIONS:
        star = _SATURATED_STAR_PEAK * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2)
                                               / (2.0 * _SIGMA_PSF ** 2)))
        true_sky_rgb[:, :, :] += star[:, :, None]

    # ------------------------------------------------------------------
    # Frame layout: 18 main panels + 1 notch + 2 optional isolated islands.
    # ------------------------------------------------------------------
    offset_list: list[np.ndarray] = []
    sigma_list: list[float] = []
    frames: list[AlignedFrameCrop] = []
    main_frame_ids: list[str] = []

    for pr in (0, 1):
        for pc in (0, 1, 2):
            for d in (0, 1, 2):
                y0 = min(H - _PANEL_PH, _ROW_STARTS[pr] + 2 * d)
                x0 = min(128 - _PANEL_PW, _COL_STARTS[pc] + 2 * d)
                y1, x1 = y0 + _PANEL_PH, x0 + _PANEL_PW
                frame_id = f"main_r{pr}_c{pc}_d{d}"
                offset = rng.uniform(-35.0, 35.0, size=3)
                sigma = 0.0 if noise_free else float(rng.uniform(2.0, 11.0))
                frames.append(_make_frame(
                    true_sky_rgb=true_sky_rgb, rng=rng,
                    frame_id=frame_id, y0=y0, y1=y1, x0=x0, x1=x1,
                    valid=_chamfer_mask(_PANEL_PH, _PANEL_PW),
                    offset=offset, sigma=sigma, noise_free=noise_free,
                ))
                offset_list.append(offset)
                sigma_list.append(sigma)
                main_frame_ids.append(frame_id)

    # Edge / notch frame: 390 valid px, all overlapping main_r0_c0_d0, but only
    # 90 local pixels inside any 2x2 bottom-left extended patch.
    notch_frame_id = "main_notch"
    ny0, ny1, nx0, nx1 = 24, 54, 0, 25
    notch_valid = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
    notch_valid[0:12, 0:25] = True       # canvas y in [24, 36), x in [0, 25)
    notch_valid[24:30, 0:15] = True      # canvas y in [48, 54), x in [0, 15)
    offset = rng.uniform(-35.0, 35.0, size=3)
    sigma = 0.0 if noise_free else float(rng.uniform(2.0, 11.0))
    frames.append(_make_frame(
        true_sky_rgb=true_sky_rgb, rng=rng,
        frame_id=notch_frame_id, y0=ny0, y1=ny1, x0=nx0, x1=nx1,
        valid=notch_valid, offset=offset, sigma=sigma, noise_free=noise_free,
    ))
    offset_list.append(offset)
    sigma_list.append(sigma)

    isolated_frame_ids: list[str] = []
    if include_isolated_component:
        for k, (fy0, fy1, fx0, fx1) in enumerate(((16, 64, 140, 188),
                                                  (20, 68, 144, 192))):
            frame_id = f"iso_{k}"
            valid = np.ones((fy1 - fy0, fx1 - fx0), dtype=bool)
            offset = rng.uniform(-35.0, 35.0, size=3)
            sigma = 0.0 if noise_free else float(rng.uniform(2.0, 11.0))
            frames.append(_make_frame(
                true_sky_rgb=true_sky_rgb, rng=rng,
                frame_id=frame_id, y0=fy0, y1=fy1, x0=fx0, x1=fx1,
                valid=valid, offset=offset, sigma=sigma, noise_free=noise_free,
            ))
            offset_list.append(offset)
            sigma_list.append(sigma)
            isolated_frame_ids.append(frame_id)

    true_offset_rgb = np.asarray(offset_list, dtype=np.float64)
    true_sigma_sky = np.asarray(sigma_list, dtype=np.float64)

    return SyntheticMosaicScene(
        seed=seed,
        canvas_shape_hw=(H, W),
        true_sky_rgb=true_sky_rgb,
        frames=tuple(frames),
        true_offset_rgb=true_offset_rgb,
        true_sigma_sky=true_sigma_sky,
        main_frame_ids=tuple(main_frame_ids),
        isolated_frame_ids=tuple(isolated_frame_ids),
        notch_frame_id=notch_frame_id,
    )


# ---------------------------------------------------------------------------
# Evaluator & multi-layout Pass-2 runner
# ---------------------------------------------------------------------------

def _stack_request(
    images: Sequence[np.ndarray],
    support: Sequence[np.ndarray],
    *,
    taper_px: float = 8.0,
    taper_floor: float = 0.0,
    sigma_low: float = 3.0,
    sigma_high: float = 3.0,
) -> CanonicalStackRequest:
    return CanonicalStackRequest(
        images=list(images), geometric_support=list(support),
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean",
        reference_index=None, taper="footprint", taper_px=taper_px,
        taper_floor=taper_floor, sigma_low=sigma_low, sigma_high=sigma_high,
        backend="cpu", equalize_rgb=False, gpu_native_reductions=False,
    )


def evaluate_plan_against_truth(
    plan: PhotometricPlan,
    scene: SyntheticMosaicScene,
    *,
    component_id: str = "comp_0000",
) -> dict:
    """Evaluate a photometric plan against the synthetic scene ground truth.

    The comparison is strictly gauge-invariant: both ``b_est`` and ``b_true``
    are recentered with the same support-weighted zero point per channel.
    """
    entry_by_fid = {e.frame_id: e for e in plan.entries}
    fid_to_index = {f.frame_id: i for i, f in enumerate(scene.frames)}

    # All 19 main + notch frames.
    main_ids = list(scene.main_frame_ids) + [scene.notch_frame_id]

    admitted_ids: list[str] = []
    for fid in main_ids:
        e = entry_by_fid[fid]
        if e.admission_status == ADMISSION_ADMITTED and e.component_id == component_id:
            admitted_ids.append(fid)

    admitted_main_count = len(admitted_ids)
    b_est = np.array([entry_by_fid[fid].offset_rgb for fid in admitted_ids],
                     dtype=np.float64)
    b_true = np.array([scene.true_offset_rgb[fid_to_index[fid]] for fid in admitted_ids],
                      dtype=np.float64)
    support_w = np.array([entry_by_fid[fid].valid_support_px for fid in admitted_ids],
                         dtype=np.float64)

    # Same support-weighted zero point for both sides (gauge invariance).
    b_est_rec, _ = recenter_offsets_to_zero_point(
        b_est, admitted_ids, weights=support_w,
    )
    b_true_rec, _ = recenter_offsets_to_zero_point(
        b_true, admitted_ids, weights=support_w,
    )

    err = b_est_rec - b_true_rec  # (M, 3)

    max_abs_offset_err_rgb = [float(v) for v in np.max(np.abs(err), axis=0)]
    max_abs_offset_err = float(np.max(np.abs(err)))
    rms_offset_err_rgb = [float(v) for v in np.sqrt(np.mean(err ** 2, axis=0))]
    rms_offset_err = float(np.sqrt(np.mean(err ** 2)))

    chromatic_median_bias_rg = float(abs(np.median(err[:, 0] - err[:, 1])))
    chromatic_median_bias_gb = float(abs(np.median(err[:, 1] - err[:, 2])))

    true_sigma_main = np.array([scene.true_sigma_sky[fid_to_index[fid]] for fid in admitted_ids],
                               dtype=np.float64)
    expected_iv = 1.0 / np.maximum(true_sigma_main ** 2, 1e-12)
    if bool(np.all(true_sigma_main == 0.0)):
        weight_rank_spearman = None
    else:
        weights = np.array([float(entry_by_fid[fid].weight) for fid in admitted_ids],
                           dtype=np.float64)
        rho = spearmanr(weights, expected_iv)
        weight_rank_spearman = (float(rho.statistic)
                                if np.isfinite(rho.statistic) else None)

    return {
        "admitted_main_count": int(admitted_main_count),
        "max_abs_offset_err_rgb": max_abs_offset_err_rgb,
        "max_abs_offset_err": max_abs_offset_err,
        "rms_offset_err_rgb": rms_offset_err_rgb,
        "rms_offset_err": rms_offset_err,
        "chromatic_median_bias_rg": chromatic_median_bias_rg,
        "chromatic_median_bias_gb": chromatic_median_bias_gb,
        "weight_rank_spearman": weight_rank_spearman,
    }


def evaluate_residual_seam_against_truth(
    assembled,
    scene: SyntheticMosaicScene,
    *,
    nx: int,
    ny: int,
    strip_px: int = 8,
    saturation_adu: float = 60000.0,
) -> dict:
    """Known-truth ADU residual boundary-step evaluator (F2).

    Measures the assembled mosaic minus the exact known sky (all real stars,
    nebulosity and gradients cancel identically) across the internal cell
    boundaries, and expresses the boundary step relative to the per-channel
    stack noise ``sigma_stack``. This evaluates the pre-registered synthetic
    gate ``saut residuel <= 0.10 * sigma_stack`` honestly in ADU.

    Read-only: ``assembled`` is never mutated.
    """
    if not (nx > 1 or ny > 1):
        raise ValueError("residual seam evaluation requires nx > 1 or ny > 1")

    canvas = assembled.canvas
    H = int(canvas.height)
    W = int(canvas.width)

    unsat = (np.all(scene.true_sky_rgb < float(saturation_adu), axis=-1)
             & (~assembled.hole_mask)
             & np.all(np.isfinite(assembled.science), axis=-1))
    resid = assembled.science.astype(np.float64) - scene.true_sky_rgb

    sigma_stack_rgb = []
    for c in range(3):
        _m, _med, std = sigma_clipped_stats(
            resid[unsat, c], sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
        )
        sigma_stack_rgb.append(
            float(std) if (np.isfinite(std) and std > 0.0) else 0.0
        )

    layout = build_layout(canvas, nx, ny)
    x_cuts = sorted({b.x1 for _r, _c, b in layout.iter_cells(canvas)
                     if 0 < b.x1 < W})
    y_cuts = sorted({b.y1 for _r, _c, b in layout.iter_cells(canvas)
                     if 0 < b.y1 < H})

    steps_adu: list[float] = []
    steps_over_sigma: list[float] = []

    def _record(c: int, a_mask: np.ndarray, b_mask: np.ndarray,
                a_vals: np.ndarray, b_vals: np.ndarray):
        del a_mask, b_mask  # masks already consumed via fancy indexing
        mean_a, _ma, _sa = sigma_clipped_stats(
            a_vals, sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
        )
        mean_b, _mb, _sb = sigma_clipped_stats(
            b_vals, sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
        )
        step_adu = abs(float(mean_a) - float(mean_b))
        steps_adu.append(step_adu)
        if sigma_stack_rgb[c] > 0.0:
            steps_over_sigma.append(step_adu / sigma_stack_rgb[c])

    for c in range(3):
        for xb in x_cuts:
            a_mask = unsat[:, max(0, xb - strip_px):xb]
            b_mask = unsat[:, xb:min(W, xb + strip_px)]
            if int(np.count_nonzero(a_mask)) < 16 or int(np.count_nonzero(b_mask)) < 16:
                continue
            a_vals = resid[:, max(0, xb - strip_px):xb, c][a_mask]
            b_vals = resid[:, xb:min(W, xb + strip_px), c][b_mask]
            _record(c, a_mask, b_mask, a_vals, b_vals)
        for yb in y_cuts:
            a_mask = unsat[max(0, yb - strip_px):yb, :]
            b_mask = unsat[yb:min(H, yb + strip_px), :]
            if int(np.count_nonzero(a_mask)) < 16 or int(np.count_nonzero(b_mask)) < 16:
                continue
            a_vals = resid[max(0, yb - strip_px):yb, :, c][a_mask]
            b_vals = resid[yb:min(H, yb + strip_px), :, c][b_mask]
            _record(c, a_mask, b_mask, a_vals, b_vals)

    if steps_adu:
        median_step_adu = float(np.median(steps_adu))
        max_step_adu = float(np.max(steps_adu))
    else:
        median_step_adu = 0.0
        max_step_adu = 0.0

    return {
        "sigma_stack_rgb": [float(v) for v in sigma_stack_rgb],
        "n_boundary_channel_evals": len(steps_adu),
        "median_step_adu": median_step_adu,
        "max_step_adu": max_step_adu,
        "median_step_over_sigma_stack": (float(np.median(steps_over_sigma))
                                         if steps_over_sigma else None),
        "max_step_over_sigma_stack": (float(np.max(steps_over_sigma))
                                      if steps_over_sigma else None),
    }


def stack_scene_with_plan(
    scene: SyntheticMosaicScene,
    plan: PhotometricPlan,
    *,
    nx: int,
    ny: int,
    halo_px: int = 12,
    tile_size: tuple[int, int] = (32, 32),
    component_policy: str = "refuse",
    target_component_id: str | None = None,
) -> dict:
    """Run the plan over the scene in an ``nx`` x ``ny`` cell layout.

    Returns ``{"assembled", "admitted_id_sets", "seam_metrics", "plan_sha256"}``.
    """
    H, W = int(scene.canvas_shape_hw[0]), int(scene.canvas_shape_hw[1])

    canvas = GlobalCanvas(
        canvas_id=f"syn_{scene.seed}",
        wcs_header="SYNTHETIC",
        width=W,
        height=H,
        resolution_deg=0.001,
    )

    fixed, global_ids = plan_to_fixed_normalization(
        plan,
        component_policy=component_policy,
        target_component_id=target_component_id,
    )
    layout = build_layout(canvas, nx, ny)

    # admitted_id_sets[y][x] -> sorted tuple of frame_ids that are weight_active
    # AND valid at pixel (y, x) inside the owning cell's core (pre-rejection).
    admitted: list[list[list[str]]] = [[[] for _ in range(W)] for _ in range(H)]
    cores: dict[str, dict | None] = {}

    for row, col, bounds in layout.iter_cells(canvas):
        cid = cell_id(row, col)
        cy0, cy1, cx0, cx1 = bounds.y0, bounds.y1, bounds.x0, bounds.x1
        py0 = max(0, cy0 - halo_px)
        py1 = min(H, cy1 + halo_px)
        px0 = max(0, cx0 - halo_px)
        px1 = min(W, cx1 + halo_px)

        cell_frames = [
            f for f in scene.frames
            if f.bbox[0] < py1 and f.bbox[1] > py0 and f.bbox[2] < px1 and f.bbox[3] > px0
        ]
        cell_frames.sort(key=lambda f: f.frame_id)

        cell_fixed, _status, _reason = resolve_plan_cell_normalization(
            fixed, list(global_ids), [f.frame_id for f in cell_frames],
        )
        if cell_fixed is None:
            cores[cid] = None
            continue

        patch_h, patch_w = py1 - py0, px1 - px0
        sub_imgs: list[np.ndarray] = []
        sub_masks: list[np.ndarray] = []
        for f in cell_frames:
            img = np.full((patch_h, patch_w, 3), np.nan, dtype=np.float32)
            msk = np.zeros((patch_h, patch_w), dtype=bool)
            sy0 = max(f.bbox[0], py0)
            sy1 = min(f.bbox[1], py1)
            sx0 = max(f.bbox[2], px0)
            sx1 = min(f.bbox[3], px1)
            if sy1 > sy0 and sx1 > sx0:
                img[sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0, :] = f.data[
                    sy0 - f.bbox[0]:sy1 - f.bbox[0],
                    sx0 - f.bbox[2]:sx1 - f.bbox[2],
                    :,
                ]
                msk[sy0 - py0:sy1 - py0, sx0 - px0:sx1 - px0] = f.valid[
                    sy0 - f.bbox[0]:sy1 - f.bbox[0],
                    sx0 - f.bbox[2]:sx1 - f.bbox[2],
                ]
            sub_imgs.append(img)
            sub_masks.append(msk)

        # Pre-rejection admitted frame-ID sets over the cell core.
        cy0p, cy1p = cy0 - py0, cy1 - py0
        cx0p, cx1p = cx0 - px0, cx1 - px0
        for k, f in enumerate(cell_frames):
            if not bool(cell_fixed.weight_active[k]):
                continue
            vcore = sub_masks[k][cy0p:cy1p, cx0p:cx1p]
            if not bool(np.any(vcore)):
                continue
            ys, xs = np.nonzero(vcore)
            for yy, xx in zip(ys.tolist(), xs.tolist()):
                admitted[cy0 + yy][cx0 + xx].append(f.frame_id)

        res = run_canonical_stack_streaming(
            InMemoryCanonicalProvider(sub_imgs, sub_masks),
            _stack_request(sub_imgs, sub_masks, taper_px=8.0, taper_floor=0.0,
                           sigma_low=3.0, sigma_high=3.0),
            tile_size=tile_size,
            fixed=cell_fixed,
        )

        cores[cid] = {
            "science_core": np.ascontiguousarray(
                res.science[cy0p:cy1p, cx0p:cx1p, :]),

            "surviving_sample_count_core": np.ascontiguousarray(
                res.surviving_sample_count[cy0p:cy1p, cx0p:cx1p]),
            "n_eff_support_core": np.ascontiguousarray(
                res.n_eff_support[cy0p:cy1p, cx0p:cx1p]),
            "support_w1_core": np.ascontiguousarray(
                res.support_w1[cy0p:cy1p, cx0p:cx1p]),
            "support_w2_core": np.ascontiguousarray(
                res.support_w2[cy0p:cy1p, cx0p:cx1p]),
            "valid_mask_core": np.ascontiguousarray(
                res.valid_mask[cy0p:cy1p, cx0p:cx1p, :]),
        }

    for y in range(H):
        for x in range(W):
            admitted[y][x] = tuple(sorted(admitted[y][x]))

    assembled = assemble_canvas(canvas, nx, ny, cores)
    if assembled.incomplete_cells:
        ownership_ok = bool(np.all((assembled.owner == 1) == ~assembled.hole_mask))
        if not ownership_ok:
            raise AssertionError(
                "canvas placement inconsistent with hole mask "
                f"(nx={nx}, ny={ny})"
            )
    else:
        verify_disjoint_exhaustive(assembled)

    science_before = assembled.science.tobytes()
    seam_metrics = (compute_boundary_step_metric(canvas, assembled.science, nx, ny,
                                                 strip_px=4)
                    if (nx > 1 or ny > 1) else None)
    if science_before != assembled.science.tobytes():
        raise AssertionError("compute_boundary_step_metric mutated assembled.science")

    return {
        "assembled": assembled,
        "admitted_id_sets": admitted,
        "seam_metrics": seam_metrics,
        "residual_seam_metrics": (
            evaluate_residual_seam_against_truth(assembled, scene, nx=nx, ny=ny)
            if (nx > 1 or ny > 1) else None
        ),
        "plan_sha256": plan_sha256(plan),
    }
