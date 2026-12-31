"""ZM-550-M2b — D2 bis hybrid two-pass solver on the pre-registered synthetic bench.

Tests run ONLY on DEV_SEEDS (20261228, 20261229, 20261230). The reserved
validation seeds (20270101..20270103) are never used to build or solve a scene.

See :mod:`zemosaic.core.zegrid.photometric_hybrid_solver` and
:mod:`zemosaic.core.zegrid.photometric_synthetic_bench`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    measure_pair_offset_downsampled,
    solve_hybrid_two_pass_photometric_plan,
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
    SyntheticMosaicScene,
    build_synthetic_rgb_mosaic_scene,
    evaluate_plan_against_truth,
    stack_scene_with_plan,
)

COMP_MAIN = "comp_0000"


def _entry_by_frame(plan):
    return {e.frame_id: e for e in plan.entries}


def _main_frame_ids(scene: SyntheticMosaicScene):
    """All 19 main + notch frames (protocol wording: "19 main+notch frames")."""
    return list(scene.main_frame_ids) + [scene.notch_frame_id]


# ---------------------------------------------------------------------------
# 1. Noise-free exact recovery + zero gradient/nebula absorption
# ---------------------------------------------------------------------------

def test_d2bis_hybrid_noise_free_exact_recovery_and_zero_gradient_nebula_absorption():
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=True, include_isolated_component=False,
    )
    plan = solve_hybrid_two_pass_photometric_plan(
        scene.frames, zone_step_px=48, zone_pad_px=16,
    )

    assert plan.strategy == "hybrid_two_pass"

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

    diag = plan.provenance["solver_diagnostics"]
    assert diag["cycle_closure_max_abs"] <= 1.0e-3, diag
    assert diag["cycle_closure_rms"] <= 1.0e-3, diag
    assert diag["n_components"] >= 1
    assert diag["components"][0]["component_id"] == COMP_MAIN

    r22_nf = stack_scene_with_plan(scene, plan, nx=2, ny=2, halo_px=12)
    assert r22_nf["residual_seam_metrics"]["max_step_adu"] <= 1.0e-3


# ---------------------------------------------------------------------------
# 2. Noisy dev seeds meet the pre-registered protocol gates
# ---------------------------------------------------------------------------

def test_d2bis_hybrid_noisy_dev_seeds_meet_all_preregistered_protocol_gates():
    for seed in DEV_SEEDS:
        scene = build_synthetic_rgb_mosaic_scene(
            seed=seed, noise_free=False, include_isolated_component=False,
        )
        plan = solve_hybrid_two_pass_photometric_plan(
            scene.frames, zone_step_px=48, zone_pad_px=16,
        )
        metrics = evaluate_plan_against_truth(plan, scene)

        sigma_med = float(np.median(scene.true_sigma_sky))
        assert sigma_med > 0.0

        assert metrics["admitted_main_count"] == 19, (
            f"seed {seed}: admitted {metrics['admitted_main_count']} != 19"
        )

        assert metrics["weight_rank_spearman"] is not None
        assert metrics["weight_rank_spearman"] >= 0.75, (
            f"seed {seed}: weight_rank_spearman = {metrics['weight_rank_spearman']}"
        )

        bound = 2.5 * sigma_med / math.sqrt(800.0)
        for c in range(3):
            rms = metrics["rms_offset_err_rgb"][c]
            assert rms <= bound, (
                f"seed {seed} channel {c}: rms {rms} > bound {bound}"
            )
        assert metrics["chromatic_median_bias_rg"] <= 0.05 * sigma_med, (
            f"seed {seed}: chromatic rg bias "
            f"{metrics['chromatic_median_bias_rg']} > {0.05 * sigma_med}"
        )
        assert metrics["chromatic_median_bias_gb"] <= 0.05 * sigma_med, (
            f"seed {seed}: chromatic gb bias "
            f"{metrics['chromatic_median_bias_gb']} > {0.05 * sigma_med}"
        )

        r22 = stack_scene_with_plan(scene, plan, nx=2, ny=2, halo_px=12)
        ms = r22["residual_seam_metrics"]
        assert ms["median_step_over_sigma_stack"] <= 0.10, (
            f"seed {seed}: median residual step over sigma_stack "
            f"{ms['median_step_over_sigma_stack']} > 0.10"
        )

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
# 3. Unanchored empty zone + isolated component refuse / select_component
# ---------------------------------------------------------------------------

def test_d2bis_unanchored_empty_zone_and_isolated_component_refuse_and_select():
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=True,
    )
    frames = list(scene.frames)
    H, W = scene.canvas_shape_hw  # 96 x 192

    nan_triplet = (float("nan"), float("nan"), float("nan"))
    blank_data = np.full((8, 8, 3), np.nan, dtype=np.float32)
    blank_valid = np.zeros((8, 8), dtype=bool)

    # 1 singleton isolated frame: support > 0, zero overlap with everything.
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

    plan = solve_hybrid_two_pass_photometric_plan(
        tuple(frames), zone_step_px=32, zone_pad_px=4,
    )
    entries = _entry_by_frame(plan)
    statuses = {fid: e.admission_status for fid, e in entries.items()}
    comp_ids = {fid: e.component_id for fid, e in entries.items()}

    diag = plan.provenance["solver_diagnostics"]
    assert diag["n_zones_unanchored"] >= 1, diag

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

    sizes = sorted(int(c["size"]) for c in diag["components"])
    assert sizes == [2, 19], sizes
    assert diag["n_disconnected_singletons"] == 1

    # Both solved components carry finite, strictly-positive uncertainties.
    for fid in ("iso_0", "iso_1"):
        u = entries[fid].uncertainty_rgb
        assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in u), (fid, u)
    for fid in main_ids:
        u = entries[fid].uncertainty_rgb
        assert all(math.isfinite(float(v)) and float(v) > 0.0 for v in u), (fid, u)

    # Refuse: disconnected plan cannot be consumed as a single component.
    with pytest.raises(DisconnectedPhotometricPlanError):
        stack_scene_with_plan(
            scene, plan, nx=3, ny=2, component_policy="refuse",
        )

    # Select comp_0000: main region covered, isolated region left as holes.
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
# 4. End-to-end layout invariance: 1x1, 2x2, 3x2 + notch conservation
# ---------------------------------------------------------------------------

def test_d2bis_end_to_end_layout_invariance_1x1_2x2_3x2_and_notch_conservation():
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=False,
    )
    plan = solve_hybrid_two_pass_photometric_plan(
        scene.frames, zone_step_px=48, zone_pad_px=16,
    )
    plan_sha = None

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

    H, W = scene.canvas_shape_hw
    for y in range(H):
        for x in range(W):
            assert a11[y][x] == a22[y][x] == a32[y][x], (y, x, a11[y][x], a22[y][x], a32[y][x])

    for (label, a) in (("1x1", a11), ("2x2", a22), ("3x2", a32)):
        assert "main_notch" in a[50][10], f"{label}: {a[50][10]}"

    assembled = {key: r["assembled"] for key, r in runs.items()}
    s11, s22, s32 = (assembled[k].science for k in ((1, 1), (2, 2), (3, 2)))
    d11, d22, d32 = (assembled[k].stack_depth for k in ((1, 1), (2, 2), (3, 2)))
    f11, f22, f32 = (assembled[k].valid_fraction for k in ((1, 1), (2, 2), (3, 2)))

    assert np.array_equal(s11, s22, equal_nan=True)
    assert np.array_equal(s11, s32, equal_nan=True)
    assert np.array_equal(d11, d22)
    assert np.array_equal(d11, d32)
    assert np.array_equal(f11, f22, equal_nan=True)
    assert np.array_equal(f11, f32, equal_nan=True)

    assert r22["seam_metrics"] is not None
    assert r32["seam_metrics"] is not None
    assert r22["residual_seam_metrics"]["median_step_over_sigma_stack"] <= 0.10
    assert r32["residual_seam_metrics"]["median_step_over_sigma_stack"] <= 0.10


# ---------------------------------------------------------------------------
# 5. Recentered uncertainty analytical checks + lone frame + strict validation
# ---------------------------------------------------------------------------

def _checkerboard(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return (-1.0) ** (yy + xx)


def _shifted_checkerboard(ch):
    data = np.full((ch.shape[0], ch.shape[1], 3), 1000.0, dtype=np.float64)
    data -= (5.0 + ch)[..., None]
    return data.astype(np.float32)


def test_d2bis_recentered_uncertainty_analytical_equal_unequal_reversal_and_lone_frame():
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
    plan1 = solve_hybrid_two_pass_photometric_plan((u1, v1), saturation_adu=None)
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
    plan2 = solve_hybrid_two_pass_photometric_plan((u2, v2), saturation_adu=None)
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
    plan2r = solve_hybrid_two_pass_photometric_plan((v2, u2), saturation_adu=None)
    e2r = _entry_by_frame(plan2r)
    for fid in ("u", "v"):
        assert e2r[fid].offset_rgb == e2[fid].offset_rgb
        assert e2r[fid].uncertainty_rgb == e2[fid].uncertainty_rgb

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
        solve_hybrid_two_pass_photometric_plan((lone,))

    # Tiny 10x10 frame (100 < 256 px): clean disconnected singleton, n_components == 0.
    tiny = AlignedFrameCrop(
        frame_id="tiny", bbox=(0, 10, 0, 10),
        data=np.full((10, 10, 3), 1000.0, dtype=np.float32),
        valid=np.ones((10, 10), dtype=bool),
    )
    plan2 = solve_hybrid_two_pass_photometric_plan((tiny,))
    e2 = _entry_by_frame(plan2)["tiny"]
    assert e2.admission_status == ADMISSION_EXCLUDED_DISCONNECTED
    assert e2.component_id is None
    assert all(math.isnan(v) for v in e2.offset_rgb)
    assert plan2.provenance["solver_diagnostics"]["n_components"] == 0

    # Strict zone_step_px / zone_pad_px validation (bool, float, < 16 rejected).
    for bad in (True, False, 2.5, "48", 15, 0, -1):
        with pytest.raises(ValueError):
            solve_hybrid_two_pass_photometric_plan((lone,), zone_step_px=bad)
    for bad in (True, False, 2.5, "16", -1):
        with pytest.raises(ValueError):
            solve_hybrid_two_pass_photometric_plan((lone,), zone_pad_px=bad)


# ---------------------------------------------------------------------------
# 6. Common-native-mask downsampling invariance vs independent-mask bias
# ---------------------------------------------------------------------------

def test_d2bis_common_native_mask_downsampling_invariance_vs_independent_bias():
    H = W = 64
    yy, xx = np.mgrid[0:H, 0:W]
    S = 1000.0 + 4.0 * yy + 3.0 * xx  # (H, W) float64
    offset = np.array([17.0, -9.5, 4.25], dtype=np.float64)

    u = np.repeat(S[..., None], 3, axis=-1)  # (H, W, 3)
    v = u - offset[None, None, :]

    # Staggered valid masks inside each 4x4 block.
    valid_u = np.zeros((H, W), dtype=bool)
    valid_v = np.zeros((H, W), dtype=bool)
    for by in range(H // 4):
        for bx in range(W // 4):
            y0, x0 = by * 4, bx * 4
            valid_u[y0:y0 + 2, x0:x0 + 4] = True  # top-left 2x4
            valid_v[y0:y0 + 3, x0:x0 + 4] = True  # all except row 3

    common = valid_u & valid_v
    assert int(np.count_nonzero(common)) == 8 * 256  # 2048 >= 256
    assert bool(np.any(valid_u != valid_v))

    res_common = measure_pair_offset_downsampled(
        u, valid_u, v, valid_v, ds=4, mode="common_native_mask",
    )
    assert res_common == pytest.approx(offset, abs=1e-10)

    res_indep = measure_pair_offset_downsampled(
        u, valid_u, v, valid_v, ds=4, mode="independent_masks",
    )
    bias = float(np.max(np.abs(res_indep - offset)))
    assert bias > 1.0, f"independent_masks bias {bias} should exceed 1.0 ADU"


# ---------------------------------------------------------------------------
# 7. Head-to-head: D2 global graph vs D2 bis hybrid two-pass
# ---------------------------------------------------------------------------

def _median_abs_diff_after_alignment(a, b, unsat):
    """Per-channel zero-point alignment then median abs diff on ``unsat``."""
    diff = a - b
    med = np.array([float(np.median(diff[unsat, c])) for c in range(3)])
    aligned = b + med[None, None, :]
    resid = a - aligned
    return float(np.median(np.abs(resid[unsat])))


def test_head_to_head_comparison_d2_global_graph_vs_d2bis_hybrid_two_pass_on_dev_seeds():
    for seed in DEV_SEEDS:
        scene = build_synthetic_rgb_mosaic_scene(
            seed=seed, noise_free=False, include_isolated_component=False,
        )
        plan_d2 = solve_global_graph_photometric_plan(scene.frames, top_k=6)
        plan_d2bis = solve_hybrid_two_pass_photometric_plan(
            scene.frames, zone_step_px=48, zone_pad_px=16,
        )

        d2_diag = plan_d2.provenance["solver_diagnostics"]
        d2bis_diag = plan_d2bis.provenance["solver_diagnostics"]

        # Zone-anchor hierarchy is well-formed.
        assert 1 <= d2bis_diag["n_unique_zone_anchors"] <= d2bis_diag["n_zones_anchored"] <= d2bis_diag["n_zones_total"]
        assert d2bis_diag["n_used_edges"] > 0
        assert d2_diag["n_used_edges"] > 0

        sigma_med = float(np.median(scene.true_sigma_sky))
        bound = 2.5 * sigma_med / math.sqrt(800.0)

        for label, plan in (("d2", plan_d2), ("d2bis", plan_d2bis)):
            metrics = evaluate_plan_against_truth(plan, scene)
            assert metrics["admitted_main_count"] == 19, (seed, label)
            assert metrics["weight_rank_spearman"] >= 0.75, (seed, label)
            for c in range(3):
                assert metrics["rms_offset_err_rgb"][c] <= bound, (seed, label, c)
            assert metrics["chromatic_median_bias_rg"] <= 0.05 * sigma_med, (seed, label)
            assert metrics["chromatic_median_bias_gb"] <= 0.05 * sigma_med, (seed, label)
            r22 = stack_scene_with_plan(scene, plan, nx=2, ny=2, halo_px=12)
            assert r22["residual_seam_metrics"]["median_step_over_sigma_stack"] <= 0.10, (seed, label)

        # Stack 2x2 with both plans and compare after per-channel alignment.
        r_d2 = stack_scene_with_plan(scene, plan_d2, nx=2, ny=2, halo_px=12)
        r_d2bis = stack_scene_with_plan(scene, plan_d2bis, nx=2, ny=2, halo_px=12)
        a = r_d2["assembled"].science.astype(np.float64)
        b = r_d2bis["assembled"].science.astype(np.float64)
        unsat = (np.all(scene.true_sky_rgb < 60000.0, axis=-1)
                 & (~r_d2["assembled"].hole_mask)
                 & (~r_d2bis["assembled"].hole_mask)
                 & np.all(np.isfinite(a), axis=-1)
                 & np.all(np.isfinite(b), axis=-1))
        med_abs = _median_abs_diff_after_alignment(a, b, unsat)
        assert med_abs <= 0.25, (
            f"seed {seed}: median abs diff {med_abs} > 0.25 ADU"
        )

        print(
            f"[seed={seed}] d2_edges={d2_diag['n_used_edges']} "
            f"d2bis_edges={d2bis_diag['n_used_edges']} "
            f"d2bis_anchors={d2bis_diag['n_unique_zone_anchors']} "
            f"med_abs_diff={med_abs:.6f}"
        )