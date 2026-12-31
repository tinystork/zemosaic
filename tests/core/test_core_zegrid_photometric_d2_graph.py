"""ZM-550-M2a — D2 global graph solver on the pre-registered synthetic bench.

Tests run ONLY on DEV_SEEDS (20261228, 20261229, 20261230). The reserved
validation seeds (20270101..20270103) are exercised solely through
``validate_benchmark_seed``; no scene is ever built or solved on them.

See :mod:`zemosaic.core.zegrid.photometric_synthetic_bench` and
:mod:`zemosaic.core.zegrid.photometric_graph_solver`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.canonical_stacking import CanonicalStackFailure
from zemosaic.core.zegrid.photometric_plan import (
    ADMISSION_ADMITTED,
    ADMISSION_EXCLUDED_DISCONNECTED,
    ADMISSION_EXCLUDED_ZERO_SUPPORT,
    DisconnectedPhotometricPlanError,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    AlignedFrameCrop,
    DEV_SEEDS,
    RESERVED_VALIDATION_SEEDS,
    SyntheticMosaicScene,
    SyntheticSeedPolicyError,
    build_synthetic_rgb_mosaic_scene,
    evaluate_plan_against_truth,
    stack_scene_with_plan,
    validate_benchmark_seed,
)

COMP_MAIN = "comp_0000"


def _entry_by_frame(plan):
    return {e.frame_id: e for e in plan.entries}


def _main_frame_ids(scene: SyntheticMosaicScene):
    """All 19 main + notch frames (protocol wording: "19 main+notch frames")."""
    return list(scene.main_frame_ids) + [scene.notch_frame_id]


# ---------------------------------------------------------------------------
# 1. Seed guard
# ---------------------------------------------------------------------------

def test_benchmark_seed_guard_protects_reserved_validation_seeds():
    for seed in DEV_SEEDS:
        assert validate_benchmark_seed(seed) == seed

    for seed in RESERVED_VALIDATION_SEEDS:
        with pytest.raises(SyntheticSeedPolicyError):
            validate_benchmark_seed(seed)
        # Explicit opt-in works (no scene is built on these seeds).
        assert validate_benchmark_seed(seed, allow_reserved_validation=True) == seed

    for bad in (True, False, "20261228", 20261228.0, None, 20261231, 20261232):
        with pytest.raises(SyntheticSeedPolicyError):
            validate_benchmark_seed(bad)

    # No scene is built or solved on RESERVED_VALIDATION_SEEDS here.


# ---------------------------------------------------------------------------
# 2. Noise-free exact recovery
# ---------------------------------------------------------------------------

def test_d2_global_graph_noise_free_exact_recovery_with_gradient_nebula_saturation_and_cosmics():
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=True, include_isolated_component=False,
    )
    plan = solve_global_graph_photometric_plan(scene.frames)

    entries = _entry_by_frame(plan)
    main_ids = _main_frame_ids(scene)
    admitted_ids = [fid for fid in main_ids
                    if entries[fid].admission_status == ADMISSION_ADMITTED
                    and entries[fid].component_id == COMP_MAIN]
    assert len(admitted_ids) == 19, (
        f"expected all 19 main+notch frames admitted, got {len(admitted_ids)}"
    )

    metrics = evaluate_plan_against_truth(plan, scene)
    assert metrics["admitted_main_count"] == 19
    assert metrics["max_abs_offset_err"] <= 1.0e-3
    for c in range(3):
        assert metrics["max_abs_offset_err_rgb"][c] <= 1.0e-3

    # Cycle closure residuals are zero (exact arithmetic, noise-free).
    diag = plan.provenance["solver_diagnostics"]
    assert diag["cycle_closure_max_abs"] <= 1.0e-3, diag
    assert diag["cycle_closure_rms"] <= 1.0e-3, diag
    assert diag["n_components"] >= 1
    assert diag["components"][0]["component_id"] == COMP_MAIN

    # F2: noise-free residual seam is exactly zero (all signal cancels).
    r22_nf = stack_scene_with_plan(scene, plan, nx=2, ny=2, halo_px=12)
    assert r22_nf["residual_seam_metrics"]["max_step_adu"] <= 1.0e-3


# ---------------------------------------------------------------------------
# 3. Noisy dev seeds meet the pre-registered protocol gates
# ---------------------------------------------------------------------------

def test_d2_global_graph_noisy_dev_seeds_meet_preregistered_protocol_gates():
    for seed in DEV_SEEDS:
        scene = build_synthetic_rgb_mosaic_scene(
            seed=seed, noise_free=False, include_isolated_component=False,
        )
        plan = solve_global_graph_photometric_plan(scene.frames)
        metrics = evaluate_plan_against_truth(plan, scene)

        sigma_med = float(np.median(scene.true_sigma_sky))
        assert sigma_med > 0.0

        # Admitted main+notch count: all 19.
        assert metrics["admitted_main_count"] == 19, (
            f"seed {seed}: admitted {metrics['admitted_main_count']} != 19"
        )

        # Rank correlation between plan weights and inverse variance >= 0.75.
        assert metrics["weight_rank_spearman"] is not None
        assert metrics["weight_rank_spearman"] >= 0.75, (
            f"seed {seed}: weight_rank_spearman = {metrics['weight_rank_spearman']}"
        )

        # Protocol gates (frozen thresholds, never weakened).
        bound = 2.5 * sigma_med / math.sqrt(800.0)
        for c in range(3):
            rms = metrics["rms_offset_err_rgb"][c]
            rms_bound = 2.5 * sigma_med / math.sqrt(390.0)
            assert rms <= rms_bound, (
                f"seed {seed} channel {c}: rms {rms} > bound {rms_bound}"
            )
            assert rms <= bound, (
                f"seed {seed} channel {c}: rms {rms} > n_common_eff bound {bound}"
            )
        assert metrics["chromatic_median_bias_rg"] <= 0.05 * sigma_med, (
            f"seed {seed}: chromatic rg bias "
            f"{metrics['chromatic_median_bias_rg']} > {0.05 * sigma_med}"
        )
        assert metrics["chromatic_median_bias_gb"] <= 0.05 * sigma_med, (
            f"seed {seed}: chromatic gb bias "
            f"{metrics['chromatic_median_bias_gb']} > {0.05 * sigma_med}"
        )

        # F2: frozen protocol gate on the residual boundary step.
        r22 = stack_scene_with_plan(scene, plan, nx=2, ny=2, halo_px=12)
        ms = r22["residual_seam_metrics"]
        assert ms["median_step_over_sigma_stack"] <= 0.10, (
            f"seed {seed}: median residual step over sigma_stack "
            f"{ms['median_step_over_sigma_stack']} > 0.10"
        )

        # Honest observation of the per-seed numbers (protocol constants kept).
        print(
            f"[seed={seed}] sigma_med={sigma_med:.4f} "
            f"rms_offset_err_rgb={metrics['rms_offset_err_rgb']} "
            f"max_abs={metrics['max_abs_offset_err']:.6e} "
            f"bias_rg={metrics['chromatic_median_bias_rg']:.6f} "
            f"bias_gb={metrics['chromatic_median_bias_gb']:.6f} "
            f"spearman={metrics['weight_rank_spearman']:.4f} "
            f"cycle_max_abs={plan.provenance['solver_diagnostics']['cycle_closure_max_abs']:.6e}"
        )


# ---------------------------------------------------------------------------
# 4. Isolated component detection: refuse / select_component
# ---------------------------------------------------------------------------

def test_d2_global_graph_isolated_component_detection_refuse_and_select():
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=True,
    )
    frames = list(scene.frames)
    H, W = scene.canvas_shape_hw  # 96 x 192

    nan_triplet = (float("nan"), float("nan"), float("nan"))
    blank_data = np.full((8, 8, 3), np.nan, dtype=np.float32)
    blank_valid = np.zeros((8, 8), dtype=bool)

    # 1 singleton isolated frame: support > 0, zero overlap with everything.
    # Finite flat data (valid mask all True) so support_px == 64 > 0.
    singleton_data = np.full((8, 8, 3), 1000.0, dtype=np.float32)
    singleton_valid = np.ones((8, 8), dtype=bool)
    frames.append(AlignedFrameCrop(
        frame_id="singleton_iso", bbox=(80, 88, 140, 148),
        data=singleton_data, valid=singleton_valid,
    ))
    # 1 zero-support frame (valid mask all False -> support_px == 0).
    frames.append(AlignedFrameCrop(
        frame_id="zero_support", bbox=(88, 96, 148, 152),
        data=blank_data.copy(), valid=blank_valid.copy(),
    ))
    assert len(frames) == 23

    plan = solve_global_graph_photometric_plan(tuple(frames))
    entries = _entry_by_frame(plan)
    statuses = {fid: e.admission_status for fid, e in entries.items()}
    comp_ids = {fid: e.component_id for fid, e in entries.items()}

    main_ids = set(_main_frame_ids(scene))
    assert len(main_ids) == 19
    assert all(entries[fid].admission_status == ADMISSION_ADMITTED
               and entries[fid].component_id == COMP_MAIN for fid in main_ids)

    # Two island frames form their own component.
    assert statuses["iso_0"] == ADMISSION_ADMITTED
    assert statuses["iso_1"] == ADMISSION_ADMITTED
    assert comp_ids["iso_0"] == "comp_0001"
    assert comp_ids["iso_1"] == "comp_0001"

    # Singleton and zero-support frames: excluded, no fabricated bridge.
    assert statuses["singleton_iso"] == ADMISSION_EXCLUDED_DISCONNECTED
    assert comp_ids["singleton_iso"] is None
    assert statuses["zero_support"] == ADMISSION_EXCLUDED_ZERO_SUPPORT
    assert comp_ids["zero_support"] is None
    assert entries["zero_support"].valid_support_px == 0
    assert all(math.isnan(v) for v in entries["zero_support"].offset_rgb)
    assert all(math.isnan(v) for v in entries["singleton_iso"].offset_rgb)

    diag = plan.provenance["solver_diagnostics"]
    sizes = sorted(int(c["size"]) for c in diag["components"])
    assert sizes == [2, 19], sizes
    assert diag["n_disconnected_singletons"] == 1

    # Fix A (rework-1): the island component (comp_0001) carries finite,
    # strictly-positive uncertainties, and the main component's uncertainty is
    # unchanged whether the island frames are present in the solve input list.
    for fid in ("iso_0", "iso_1"):
        u = entries[fid].uncertainty_rgb
        assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in u), (fid, u)

    main_only = tuple(f for f in scene.frames if f.frame_id not in ("iso_0", "iso_1"))
    plan_main = solve_global_graph_photometric_plan(main_only)
    baseline = _entry_by_frame(plan_main)["main_r0_c0_d0"]
    assert entries["main_r0_c0_d0"].uncertainty_rgb == baseline.uncertainty_rgb

    # Refuse: disconnected plan cannot be consumed as a single component.
    with pytest.raises(DisconnectedPhotometricPlanError):
        stack_scene_with_plan(
            scene, plan, nx=3, ny=2, component_policy="refuse",
        )

    # Select comp_0000: main region covered, isolated region left as explicit
    # holes (stack_depth == 0, hole_mask == True).
    result = stack_scene_with_plan(
        scene, plan, nx=3, ny=2,
        component_policy="select_component",
        target_component_id=COMP_MAIN,
    )
    assembled = result["assembled"]
    assert np.all(assembled.stack_depth[8:88, 8:120] > 0)
    iso_region = np.zeros((H, W), dtype=bool)
    iso_region[:, 140:] = True
    assert np.all(assembled.stack_depth[iso_region] == 0)
    assert np.all(assembled.hole_mask[iso_region])
    assert np.all(~np.isfinite(assembled.science[iso_region]))


# ---------------------------------------------------------------------------
# 5. End-to-end layout invariance: 1x1, 2x2, 3x2 + notch conservation
# ---------------------------------------------------------------------------

def test_d2_end_to_end_layout_invariance_1x1_2x2_3x2_and_notch_conservation():
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=False,
    )
    plan = solve_global_graph_photometric_plan(scene.frames)
    plan_sha = None  # computed per run from the same plan object

    runs = {}
    for (nx, ny) in ((1, 1), (2, 2), (3, 2)):
        result = stack_scene_with_plan(
            scene, plan, nx=nx, ny=ny, halo_px=12,
        )
        if plan_sha is None:
            plan_sha = result["plan_sha256"]
        assert result["plan_sha256"] == plan_sha
        runs[(nx, ny)] = result

    r11, r22, r32 = runs[(1, 1)], runs[(2, 2)], runs[(3, 2)]
    a11, a22, a32 = (r["admitted_id_sets"] for r in (r11, r22, r32))

    # Pixel-wise admitted frame-ID sets identical at 100% of pixels.
    H, W = scene.canvas_shape_hw
    for y in range(H):
        for x in range(W):
            assert a11[y][x] == a22[y][x] == a32[y][x], (y, x, a11[y][x], a22[y][x], a32[y][x])

    # The notch frame is admitted at (y=50, x=10) in all 3 layouts despite
    # only 90 < 256 local pixels in the 2x2 bottom-left patch.
    for (label, a) in (("1x1", a11), ("2x2", a22), ("3x2", a32)):
        assert "main_notch" in a[50][10], f"{label}: {a[50][10]}"

    assembled = {key: r["assembled"] for key, r in runs.items()}
    s11, s22, s32 = (assembled[k].science for k in ((1, 1), (2, 2), (3, 2)))
    d11, d22, d32 = (assembled[k].stack_depth for k in ((1, 1), (2, 2), (3, 2)))
    f11, f22, f32 = (assembled[k].valid_fraction for k in ((1, 1), (2, 2), (3, 2)))

    # Bit-for-bit exact parity across layouts (science has NaN holes, so the
    # NaN-placement-aware equality is the honest bit-for-bit check).
    assert np.array_equal(s11, s22, equal_nan=True)
    assert np.array_equal(s11, s32, equal_nan=True)
    assert np.array_equal(d11, d22)
    assert np.array_equal(d11, d32)
    assert np.array_equal(f11, f22, equal_nan=True)
    assert np.array_equal(f11, f32, equal_nan=True)

    # F2: seam metrics present for multi-cell layouts and frozen residual-step
    # gate satisfied.
    assert r22["seam_metrics"] is not None
    assert r32["seam_metrics"] is not None
    assert r22["residual_seam_metrics"]["median_step_over_sigma_stack"] <= 0.10
    assert r32["residual_seam_metrics"]["median_step_over_sigma_stack"] <= 0.10


# ---------------------------------------------------------------------------
# 6. Bounded noise-variance weight solver under extreme noise contrast
# ---------------------------------------------------------------------------

def test_d2_noise_weight_solver_bounded_under_extreme_noise_contrast():
    """A quiet frame overlapping two loud frames must be weighted higher, and
    the bounded solver must never blow up to ~10^12 from a negative LSQ sample."""
    rng = np.random.default_rng(20261228)
    H = W = 64

    def make(frame_id, sigma):
        data = np.full((H, W, 3), 1000.0, dtype=np.float64)
        if sigma > 0.0:
            data = data + rng.normal(0.0, sigma, size=data.shape)
        data = np.minimum(data, 65535.0)
        return AlignedFrameCrop(
            frame_id=frame_id,
            bbox=(0, H, 0, W),
            data=data.astype(np.float32),
            valid=np.ones((H, W), dtype=bool),
        )

    frames = (
        make("frame_quiet", 1.0),
        make("frame_noisy_a", 25.0),
        make("frame_noisy_b", 25.0),
    )
    plan = solve_global_graph_photometric_plan(frames)
    entries = _entry_by_frame(plan)

    assert all(entries[fid].admission_status == ADMISSION_ADMITTED
               for fid in ("frame_quiet", "frame_noisy_a", "frame_noisy_b"))

    wq = entries["frame_quiet"].weight
    wa = entries["frame_noisy_a"].weight
    wb = entries["frame_noisy_b"].weight

    # Quiet frame properly weighted higher than the loud frames.
    assert wq > wa * 10.0
    assert wq > wb * 10.0
    # NO unconstrained negative-LSQ weight explosion (~10^12).
    assert wq / min(wa, wb) < 5.0e4


# ---------------------------------------------------------------------------
# 7. Recentered uncertainty analytical checks (F1)
# ---------------------------------------------------------------------------

def _checkerboard(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return (-1.0) ** (yy + xx)  # ±1, exact mean 0 and std 1 (even sizes)


def _shifted_checkerboard(ch):
    """(H, W, 3) float32 frame = 1000 - (5 + checker) per channel."""
    data = np.full((ch.shape[0], ch.shape[1], 3), 1000.0, dtype=np.float64)
    data -= (5.0 + ch)[..., None]
    return data.astype(np.float32)


def test_d2_recentered_uncertainty_analytical_two_frame_equal_and_unequal_support():
    sigma_delta = 1.0 / math.sqrt(1024.0)  # 0.03125

    # Case 1: equal 32x32 supports (1024 px each).
    ch1 = _checkerboard(32, 32)
    u1 = AlignedFrameCrop(
        frame_id="u", bbox=(0, 32, 0, 32),
        data=np.full((32, 32, 3), 1000.0, dtype=np.float32),
        valid=np.ones((32, 32), dtype=bool),
    )
    v1 = AlignedFrameCrop(
        frame_id="v", bbox=(0, 32, 0, 32),
        data=_shifted_checkerboard(ch1),
        valid=np.ones((32, 32), dtype=bool),
    )
    plan1 = solve_global_graph_photometric_plan((u1, v1), saturation_adu=None)
    e1 = _entry_by_frame(plan1)
    assert e1["u"].offset_rgb == pytest.approx((-2.5, -2.5, -2.5), rel=1e-9)
    assert e1["v"].offset_rgb == pytest.approx((2.5, 2.5, 2.5), rel=1e-9)
    for fid in ("u", "v"):
        assert e1[fid].uncertainty_rgb == pytest.approx(
            (sigma_delta / 2.0, sigma_delta / 2.0, sigma_delta / 2.0), rel=1e-6,
        )

    # Case 2: unequal 3:1 supports (u = 32x96 = 3072, v = 32x32 = 1024).
    ch2 = _checkerboard(32, 32)
    u2 = AlignedFrameCrop(
        frame_id="u", bbox=(0, 32, 0, 96),
        data=np.full((32, 96, 3), 1000.0, dtype=np.float32),
        valid=np.ones((32, 96), dtype=bool),
    )
    v2 = AlignedFrameCrop(
        frame_id="v", bbox=(0, 32, 0, 32),
        data=_shifted_checkerboard(ch2),
        valid=np.ones((32, 32), dtype=bool),
    )
    plan2 = solve_global_graph_photometric_plan((u2, v2), saturation_adu=None)
    e2 = _entry_by_frame(plan2)
    assert e2["u"].offset_rgb == pytest.approx((-1.25, -1.25, -1.25), rel=1e-9)
    assert e2["v"].offset_rgb == pytest.approx((3.75, 3.75, 3.75), rel=1e-9)
    assert e2["u"].uncertainty_rgb == pytest.approx(
        (0.25 * sigma_delta,) * 3, rel=1e-6,
    )
    assert e2["v"].uncertainty_rgb == pytest.approx(
        (0.75 * sigma_delta,) * 3, rel=1e-6,
    )

    # Reversing the input order must not change per-frame_id results.
    plan2r = solve_global_graph_photometric_plan((v2, u2), saturation_adu=None)
    e2r = _entry_by_frame(plan2r)
    for fid in ("u", "v"):
        assert e2r[fid].offset_rgb == e2[fid].offset_rgb
        assert e2r[fid].uncertainty_rgb == e2[fid].uncertainty_rgb


# ---------------------------------------------------------------------------
# 8. Lone-frame policy and strict top_k validation (NIT-1 / NIT-3)
# ---------------------------------------------------------------------------

def test_d2_lone_frame_and_strict_top_k_validation():
    # Sufficient support but zero dispersion: reject rather than invent a weight.
    # The measurable lone-frame case is covered in the solver_weights tests.
    lone = AlignedFrameCrop(
        frame_id="lone", bbox=(0, 32, 0, 32),
        data=np.full((32, 32, 3), 1000.0, dtype=np.float32),
        valid=np.ones((32, 32), dtype=bool),
    )
    with pytest.raises(
        CanonicalStackFailure,
        match="no frame remains after quality weighting",
    ):
        solve_global_graph_photometric_plan((lone,))

    # Tiny 10x10 frame (100 < 256 px): clean disconnected singleton.
    tiny = AlignedFrameCrop(
        frame_id="tiny", bbox=(0, 10, 0, 10),
        data=np.full((10, 10, 3), 1000.0, dtype=np.float32),
        valid=np.ones((10, 10), dtype=bool),
    )
    plan2 = solve_global_graph_photometric_plan((tiny,))
    e2 = _entry_by_frame(plan2)["tiny"]
    assert e2.admission_status == ADMISSION_EXCLUDED_DISCONNECTED
    assert e2.component_id is None
    assert all(math.isnan(v) for v in e2.offset_rgb)

    # Strict top_k type validation (NIT-3).
    for bad_top_k in (True, False, 2.5, "6", 0, -1):
        with pytest.raises(ValueError):
            solve_global_graph_photometric_plan((lone,), top_k=bad_top_k)
