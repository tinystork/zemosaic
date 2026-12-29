"""ZM-550-M1 — frozen photometric plan contract (Pass-2) tests.

Deterministic, seed ``20261228``. Covers the milestone-1 deliverables:

1. version bump to 5.5.0 beta
2. ``zegrid_photometric_strategy`` config key + fail-closed run policy
3. legacy science identity SHA unchanged + plan isolation
4. plan validation guards
5. JSON round-trip + tamper refusal
6. decisive M1 consumption witness (1x1 vs 2x1 parity, no <256 cut, oracle)
7. isolated component refuse / select_component empty cell
8. external CPU streaming checkpoint interrupt/resume + contamination refusal
9. legacy default stacking non-regression
10-12. additional contract surface (identity section, science config binding,
       source binding digest)

See :file:`src/zemosaic/core/zegrid/photometric_plan.py` for the contract.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import zemosaic
from zemosaic.core.canonical_engine import CanonicalStackRequest, run_canonical_stack
from zemosaic.core.canonical_support import make_footprint_taper
from zemosaic.core.canonical_stacking import CanonicalStackValidationError
from zemosaic.core.canonical_streaming import (
    FixedNormalization,
    InMemoryCanonicalProvider,
    run_canonical_stack_streaming,
    subset_fixed_normalization,
)
from zemosaic.core.zegrid import photometric_plan as pp
from zemosaic.core.zegrid.photometric_plan import (
    AcquisitionPhotometricEntry as E,
    PhotometricPlan,
    PhotometricPlanIntegrityError,
    PhotometricPlanValidationError,
    DisconnectedPhotometricPlanError,
    ADMISSION_ADMITTED,
    ADMISSION_EXCLUDED_NORMALIZATION,
    ADMISSION_EXCLUDED_WEIGHTING,
    ADMISSION_EXCLUDED_DISCONNECTED,
    ADMISSION_EXCLUDED_ZERO_SUPPORT,
    PHOTOMETRIC_STRATEGY_GLOBAL_GRAPH,
    PHOTOMETRIC_STRATEGY_HYBRID_TWO_PASS,
    build_plan_science_config,
    build_plan_source_binding,
    load_photometric_plan,
    plan_identity_section,
    plan_sha256,
    plan_to_fixed_normalization,
    resolve_plan_cell_normalization,
    save_photometric_plan,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.mosaic import assemble_canvas, verify_disjoint_exhaustive
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink
from zemosaic.core.zegrid.seam import compute_boundary_step_metric
from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig
from zemosaic.core.zegrid.tile_checkpoints import TileCheckpointIncompatible
from zemosaic.core.zegrid.external_stream import run_cell_streaming_external
import zemosaic.zemosaic_config as zconf
import zemosaic.zemosaic_zegrid_mode as zz

SEED = 20261228
CANVAS_H, CANVAS_W = 24, 48
REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _smooth_science(h: int, w: int) -> np.ndarray:
    """Deterministic non-integer RGB sky signal S(y, x, c), distinct per channel.

    Values stay in [20.0, 120.0] so the oracle exercises real float weights,
    taper, and per-channel gradients rather than an exact integer identity.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    S = np.empty((h, w, 3), dtype=np.float64)
    S[..., 0] = 20.3 + 0.4 * xx + 0.3 * yy
    S[..., 1] = 35.7 + 0.3 * xx + 0.5 * yy
    S[..., 2] = 50.1 + 0.2 * xx + 0.4 * yy
    # bright star (single pixel, away from cosmic-ray witness pixel (10, 35)).
    cy, cx = 8, 10
    S[cy, cx, 0] += 40.0
    S[cy, cx, 1] += 30.0
    S[cy, cx, 2] += 20.0
    # diffuse patch (integer).
    patch = (xx > 26) & (yy > 12)
    S[..., 0] += 12.0 * patch
    S[..., 1] += 9.0 * patch
    S[..., 2] += 6.0 * patch
    return S


def _witness_corpus():
    """Build the M1 consumption witness corpus on a 24x48x3 RGB canvas.

    Returns
    -------
    images : (8, 24, 48, 3) float64 raw frames (NaN where invalid)
    masks  : (8, 24, 48) bool valid masks
    S      : (24, 48, 3) true sky signal
    b_true : (8, 3) true per-frame offsets, raw[i] = S - b_true[i]
    frame_ids : tuple of 8 frame ids
    weights : (8,) distinct positive weights
    """
    h, w = CANVAS_H, CANVAS_W
    S = _smooth_science(h, w)
    n = 12
    # Distinct true per-frame offsets; b_R (frame 0) is non-zero (bookkeeping ref).
    b_true = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        b_true[i] = (2.15 + float(i), -1.35 + 0.7 * float(i), 1.05 - 0.45 * float(i))
    # Distinct positive weights (R highest).
    weights = np.array([5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0, 0.9, 0.8,
                        0.7, 0.6, 0.5], dtype=np.float64)

    images = np.empty((n, h, w, 3), dtype=np.float64)
    masks = np.zeros((n, h, w), dtype=bool)

    # f0 = R: valid only on [0:24, 0:14)  (336 px, highest weight, absent from right)
    masks[0, :, 0:14] = True
    # f1 = A: valid whole canvas
    masks[1] = True
    # f2 = B_1px: valid on [0:24, 0:14) + exactly (12, 36) in right core
    masks[2, :, 0:14] = True
    masks[2, 12, 36] = True
    # f3 = B_255px: valid on [0:24, 0:14) + exactly 255 px in [2:19, 28:43]
    masks[3, :, 0:14] = True
    masks[3, 2:19, 28:43] = True
    # f4 = C_outlier: valid whole canvas (+5000 cosmic ray at (10, 35))
    masks[4] = True
    # f5 = D: valid whole canvas
    masks[5] = True
    # f6 = E: valid whole canvas
    masks[6] = True
    # f7 = F: valid whole canvas
    masks[7] = True
    # f8 = G: valid whole canvas
    masks[8] = True
    # f9 = H: valid whole canvas
    masks[9] = True
    # f10 = I: valid whole canvas
    masks[10] = True
    # f11 = Z_zero: valid only on [0:24, 0:12)  (0 valid px in right sub-array)
    masks[11, :, 0:12] = True

    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        eps = np.stack(
            [0.25 * np.sin(0.53 * (i + 1) + 0.11 * yy + 0.07 * xx + 0.4 * c) for c in range(3)],
            axis=-1,
        )
        raw = (S + eps - b_true[i]).astype(np.float32)
        if i == 4:  # C_outlier: cosmic ray +5000 at (10, 35)
            raw[10, 35, :] += np.float32(5000.0)
        images[i] = np.where(masks[i][..., None], raw.astype(np.float64), np.nan)

    frame_ids = tuple(f"frame_{i}" for i in range(n))
    return images, masks, S, b_true, frame_ids, weights


def _make_plan(frame_ids, offsets, weights, common_support_px,
               strategy=PHOTOMETRIC_STRATEGY_GLOBAL_GRAPH,
               kind="imposed_synthetic", component_id="comp_main",
               admission_statuses=None):
    """Build an imposed_synthetic PhotometricPlan over ``frame_ids``."""
    if admission_statuses is None:
        admission_statuses = [ADMISSION_ADMITTED] * len(frame_ids)
    entries = []
    for i, fid in enumerate(frame_ids):
        entries.append(E(
            frame_id=fid,
            admission_status=admission_statuses[i],
            offset_rgb=tuple(offsets[i]),
            scale_rgb=(1.0, 1.0, 1.0),
            weight=float(weights[i]),
            valid_support_px=int(common_support_px[i]),
            common_support_px=int(common_support_px[i]),
            uncertainty_rgb=(0.01, 0.01, 0.01),
            component_id=component_id,
            noise_resolution_ds=1,
            exclusion_detail="",
        ))
    prov = {
        "kind": kind,
        "source_aggregate_sha256": "s" * 64,
        "parameters_sha256": "p" * 64,
        "masks_sha256": "m" * 64,
    }
    return PhotometricPlan(strategy=strategy, entries=tuple(entries), provenance=prov)


def _global_plan(images, masks, b_true, weights, frame_ids):
    """Global imposed plan: every frame admitted with its true offset."""
    n = len(frame_ids)
    common = np.full(n, 1000, dtype=int)  # >= 256, global overlap
    return _make_plan(frame_ids, b_true, weights, common,
                      component_id="comp_main",
                      admission_statuses=[ADMISSION_ADMITTED] * n)


def _request(h, w, n):
    return CanonicalStackRequest(
        images=[None] * n,
        geometric_support=[None] * n,
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean",
        reference_index=None, taper="footprint", taper_px=8.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.05, winsor_limit_high=0.05,
    )


# ---------------------------------------------------------------------------
# 1. version bump
# ---------------------------------------------------------------------------

def test_version_bump_550_beta():
    assert zemosaic.__version__ == "5.5.0"
    lines = (REPO_ROOT / "version.txt").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ZeMosaic 5.5.0"


# ---------------------------------------------------------------------------
# 2. config policy
# ---------------------------------------------------------------------------

def test_config_photometric_strategy_policy(tmp_path):
    assert zconf.DEFAULT_CONFIG["zegrid_photometric_strategy"] == "legacy"
    assert "zegrid_photometric_strategy" in zconf.ZEGRID_RUN_POLICY_KEYS

    for val in (None, "", "legacy", "global_graph", "hybrid_two_pass"):
        pol = zconf.validate_zegrid_run_policy({"zegrid_photometric_strategy": val})
        assert pol["zegrid_photometric_strategy"] == ("legacy" if val in (None, "") else val)

    for bad in ("two_pass", "d2", True, 123, 1.5):
        with pytest.raises(ValueError):
            zconf.validate_zegrid_run_policy({"zegrid_photometric_strategy": bad})

    # M3a: both opt-in strategies reach input validation, but neither can
    # construct a photometric plan from an empty FITS directory.
    inp = tmp_path / "zz_inp"
    inp.mkdir()
    for strategy in ("global_graph", "hybrid_two_pass"):
        with pytest.raises(RuntimeError, match="no eligible FITS frame found"):
            zz.run_zegrid_mode(
                str(inp), str(tmp_path / strategy),
                zconfig=SimpleNamespace(zegrid_photometric_strategy=strategy),
            )


# ---------------------------------------------------------------------------
# 3. legacy science identity unchanged + plan isolation
# ---------------------------------------------------------------------------

def test_legacy_science_identity_sha_unchanged_and_plan_isolated():
    c = MiniTileScienceConfig()
    sha = zz._r55_sha256_json(zz._r55_digest_tree(zz._r55_science_config_vars(c)))
    assert sha == "a5747e8f591e8c13e1de85552644c466572b47ab9239db8822b06360970583cd"

    images, masks, S, b_true, frame_ids, weights = _witness_corpus()
    plan = validate_photometric_plan(_global_plan(images, masks, b_true, weights, frame_ids))

    sc_legacy = MiniTileScienceConfig(normalization="sky_mean")
    base_sha = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(sc_legacy)))

    sc_plan = build_plan_science_config(sc_legacy, plan)
    plan_sha = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(sc_plan)))
    assert plan_sha != base_sha  # plan changes the science SHA

    # global_graph vs hybrid_two_pass produce different SHAs.
    plan_gg = validate_photometric_plan(PhotometricPlan(
        strategy="global_graph", entries=plan.entries, provenance=plan.provenance))
    plan_ht = validate_photometric_plan(PhotometricPlan(
        strategy="hybrid_two_pass", entries=plan.entries, provenance=plan.provenance))
    sc_gg = build_plan_science_config(sc_legacy, plan_gg)
    sc_ht = build_plan_science_config(sc_legacy, plan_ht)
    sha_gg = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(sc_gg)))
    sha_ht = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(sc_ht)))
    assert sha_gg != sha_ht
    assert sha_gg != base_sha and sha_ht != base_sha

    # Changing a single offset_rgb by 1e-5 changes plan_sha256 and config SHA.
    entries = list(plan.entries)
    off = list(entries[0].offset_rgb)
    off[0] += 1e-5
    entries[0] = E(
        frame_id=entries[0].frame_id, admission_status=entries[0].admission_status,
        offset_rgb=tuple(off), scale_rgb=entries[0].scale_rgb,
        weight=entries[0].weight, valid_support_px=entries[0].valid_support_px,
        common_support_px=entries[0].common_support_px,
        uncertainty_rgb=entries[0].uncertainty_rgb,
        component_id=entries[0].component_id,
        noise_resolution_ds=entries[0].noise_resolution_ds,
        exclusion_detail=entries[0].exclusion_detail,
    )
    plan2 = validate_photometric_plan(PhotometricPlan(
        strategy=plan.strategy, entries=tuple(entries), provenance=plan.provenance))
    assert plan_sha256(plan2) != plan_sha256(plan)
    sc2 = build_plan_science_config(sc_legacy, plan2)
    sha2 = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(sc2)))
    assert sha2 != plan_sha

    # Changing masks_sha256 at equal strategy changes plan_sha256 and config SHA.
    prov2 = dict(plan.provenance)
    prov2["masks_sha256"] = "n" * 64
    plan3 = validate_photometric_plan(PhotometricPlan(
        strategy=plan.strategy, entries=plan.entries, provenance=prov2))
    assert plan_sha256(plan3) != plan_sha256(plan)
    sc3 = build_plan_science_config(sc_legacy, plan3)
    sha3 = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(sc3)))
    assert sha3 != plan_sha


# ---------------------------------------------------------------------------
# 4. plan validation guards
# ---------------------------------------------------------------------------

def _base_entry():
    return E(frame_id="a", admission_status=ADMISSION_ADMITTED,
             offset_rgb=(0.1, 0.2, 0.3), scale_rgb=(1.0, 1.0, 1.0),
             weight=1.0, valid_support_px=300, common_support_px=300,
             uncertainty_rgb=(0.01, 0.01, 0.01), component_id="comp",
             noise_resolution_ds=1)


def _base_prov(kind="imposed_synthetic"):
    return {"kind": kind, "source_aggregate_sha256": "s" * 64,
            "parameters_sha256": "p" * 64, "masks_sha256": "m" * 64}


def test_plan_validation_guards():
    # scale_rgb != (1,1,1) on admitted entries -> double-application guard.
    bad = (E(**{**_base_entry().__dict__, "scale_rgb": (1.0, 1.0, 2.0)}),)
    plan = PhotometricPlan(strategy="global_graph", entries=bad, provenance=_base_prov())
    with pytest.raises(PhotometricPlanValidationError):
        validate_photometric_plan(plan)

    # noise_resolution_ds != 1 on admitted entries.
    bad = (E(**{**_base_entry().__dict__, "noise_resolution_ds": 2}),)
    plan = PhotometricPlan(strategy="global_graph", entries=bad, provenance=_base_prov())
    with pytest.raises(PhotometricPlanValidationError):
        validate_photometric_plan(plan)

    # common_support_px < 256 rejected unless imposed_synthetic (threshold never lowered).
    for kind in ("solved_global_graph", "solved_hybrid_two_pass"):
        bad = (E(**{**_base_entry().__dict__, "common_support_px": 100}),)
        plan = PhotometricPlan(strategy="global_graph", entries=bad, provenance=_base_prov(kind))
        with pytest.raises(PhotometricPlanValidationError):
            validate_photometric_plan(plan)
    # imposed_synthetic allows common_support_px=None and small values.
    for cs in (None, 0, 100):
        good = (E(**{**_base_entry().__dict__, "common_support_px": cs}),)
        plan = PhotometricPlan(strategy="global_graph", entries=good, provenance=_base_prov("imposed_synthetic"))
        validate_photometric_plan(plan)  # must not raise

    # component_id None on admitted entry -> forbidden.
    bad = (E(**{**_base_entry().__dict__, "component_id": None}),)
    plan = PhotometricPlan(strategy="global_graph", entries=bad, provenance=_base_prov())
    with pytest.raises(PhotometricPlanValidationError):
        validate_photometric_plan(plan)

    # Forbidden execution keys in provenance (top-level or nested).
    for fkey in ("nx", "layout", "ram_budget_bytes", "tile_px"):
        prov = dict(_base_prov()); prov[fkey] = 1
        plan = PhotometricPlan(strategy="global_graph", entries=(_base_entry(),), provenance=prov)
        with pytest.raises(PhotometricPlanValidationError):
            validate_photometric_plan(plan)
    prov = dict(_base_prov()); prov["nested"] = {"workers": 4}
    plan = PhotometricPlan(strategy="global_graph", entries=(_base_entry(),), provenance=prov)
    with pytest.raises(PhotometricPlanValidationError):
        validate_photometric_plan(plan)

    # Mismatched relative_photometry_sha256 in build_plan_science_config.
    base = MiniTileScienceConfig(normalization="sky_mean",
                                 relative_photometry={"sha256": "old"})
    plan = validate_photometric_plan(PhotometricPlan(
        strategy="global_graph", entries=(_base_entry(),), provenance=_base_prov()))
    with pytest.raises(PhotometricPlanValidationError):
        build_plan_science_config(base, plan)

    # Symmetric relative_photometry mismatch: plan carries rp_sha256 but base is None.
    base_none = MiniTileScienceConfig(normalization="sky_mean")
    prov_rp = dict(_base_prov())
    prov_rp["relative_photometry_sha256"] = "abc"
    plan_rp = validate_photometric_plan(PhotometricPlan(
        strategy="global_graph", entries=(_base_entry(),), provenance=prov_rp))
    with pytest.raises(PhotometricPlanValidationError):
        build_plan_science_config(base_none, plan_rp)

    # Duplicate cell_frame_ids in resolve_plan_cell_normalization -> double counting forbidden.
    plan_cm = validate_photometric_plan(PhotometricPlan(
        strategy="global_graph", entries=(_base_entry(),), provenance=_base_prov()))
    fixed_cm, ids_cm = plan_to_fixed_normalization(
        plan_cm, component_policy="select_component", target_component_id="comp")
    with pytest.raises(PhotometricPlanValidationError):
        resolve_plan_cell_normalization(fixed_cm, list(ids_cm), [ids_cm[0], ids_cm[0]])


# ---------------------------------------------------------------------------
# 5. JSON round-trip + tamper refusal
# ---------------------------------------------------------------------------

def test_plan_json_roundtrip_and_tamper_refusal(tmp_path):
    images, masks, S, b_true, frame_ids, weights = _witness_corpus()
    plan = validate_photometric_plan(_global_plan(images, masks, b_true, weights, frame_ids))
    path = tmp_path / "plan.json"
    digest = save_photometric_plan(path, plan)
    assert digest == plan_sha256(plan)

    raw = path.read_text(encoding="utf-8")
    assert "Infinity" not in raw
    # NaN may only appear as the encoded string "NaN".
    for token in ("NaN", "Infinity", "-Infinity"):
        assert f":{token}" not in raw and f",{token}" not in raw

    loaded = load_photometric_plan(path)
    assert plan_sha256(loaded) == digest
    assert loaded.strategy == plan.strategy
    assert len(loaded.entries) == len(plan.entries)

    # Tamper: mutate one offset in the file -> integrity error.
    data = json.loads(raw)
    data["plan"]["entries"][0]["offset_rgb"][0] += 1e-3
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PhotometricPlanIntegrityError):
        load_photometric_plan(tampered)

    # Malformed JSON missing required key -> PhotometricPlanIntegrityError (not KeyError).
    data = json.loads(raw)
    del data["plan"]["strategy"]
    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PhotometricPlanIntegrityError):
        load_photometric_plan(malformed)


# ---------------------------------------------------------------------------
# 6. decisive M1 consumption witness (1x1 vs 2x1 parity + oracle)
# ---------------------------------------------------------------------------

def test_rgb_imposed_plan_consumption_full_vs_two_subarrays_oracle_and_halos():
    images, masks, S, b_true, frame_ids, weights = _witness_corpus()
    h, w = CANVAS_H, CANVAS_W
    n = len(frame_ids)

    plan = validate_photometric_plan(_global_plan(images, masks, b_true, weights, frame_ids))
    fixed, _ = plan_to_fixed_normalization(
        plan, component_policy="refuse")

    # Global provider over all 8 frames.
    provider = InMemoryCanonicalProvider(
        [images[i] for i in range(n)], [masks[i] for i in range(n)])
    req = _request(h, w, n)
    # Replace the placeholder None images/support with real ones.
    req = CanonicalStackRequest(
        images=[images[i] for i in range(n)],
        geometric_support=[masks[i] for i in range(n)],
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean",
        reference_index=None, taper="footprint", taper_px=8.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.05, winsor_limit_high=0.05,
    )

    # ---- Run 1: 1x1 whole canvas ----
    whole_fixed, _, _ = resolve_plan_cell_normalization(
        fixed, list(frame_ids), list(frame_ids))
    res1 = run_canonical_stack_streaming(
        provider, req, tile_size=(12, 12), fixed=whole_fixed)

    # ---- Run 2: 2x1 two real sub-arrays, halo H=10 >= 9 ----
    left_ids = list(reversed(frame_ids))  # scrambled relative to frame_ids
    right_ids = [frame_ids[9], frame_ids[3], frame_ids[1], frame_ids[11],
                 frame_ids[4], frame_ids[2], frame_ids[7], frame_ids[5],
                 frame_ids[10], frame_ids[6], frame_ids[8]]  # scrambled, R absent

    left_fixed, _, _ = resolve_plan_cell_normalization(
        fixed, list(frame_ids), left_ids)
    right_fixed, _, _ = resolve_plan_cell_normalization(
        fixed, list(frame_ids), right_ids)

    def _cell_run(cell_ids, patch):
        """Run one cell over its extended patch (spatially cropped)."""
        y0, y1, x0, x1 = patch
        sub_images = [images[i][y0:y1, x0:x1] for i in range(n)]
        sub_masks = [masks[i][y0:y1, x0:x1] for i in range(n)]
        # Frames in cell_ids order, matching cell_fixed.frame_ids / coefficients.
        index_by_fid = {fid: i for i, fid in enumerate(frame_ids)}
        order = [index_by_fid[fid] for fid in cell_ids]
        sub_images = [sub_images[i] for i in order]
        sub_masks = [sub_masks[i] for i in order]
        cell_fixed, _, _ = resolve_plan_cell_normalization(
            fixed, list(frame_ids), cell_ids)
        cell_provider = InMemoryCanonicalProvider(sub_images, sub_masks)
        cell_req = CanonicalStackRequest(
            images=sub_images, geometric_support=sub_masks,
            normalization="sky_mean", weighting="noise_variance",
            rejection="kappa_sigma", combine="mean",
            reference_index=None, taper="footprint", taper_px=8.0,
            taper_floor=0.0, backend="cpu", equalize_rgb=False,
            sigma_low=3.0, sigma_high=3.0,
            winsor_limit_low=0.05, winsor_limit_high=0.05,
        )
        return run_canonical_stack_streaming(
            cell_provider, cell_req, tile_size=(12, 12), fixed=cell_fixed)

    # Left cell: core [0:24, 0:24], extended patch [0:24, 0:34].
    res_left = _cell_run(left_ids, (0, 24, 0, 34))
    # Right cell: core [0:24, 24:48], extended patch [0:24, 14:48].
    res_right = _cell_run(right_ids, (0, 24, 14, 48))

    # Extract disjoint core slices and assemble.
    # Left cell: core [0:24, 0:24] == canvas [0:24, 0:24].
    left_core = {
        "science_core": res_left.science[:, 0:24, :],
        "surviving_sample_count_core": res_left.surviving_sample_count[:, 0:24],
        "n_eff_support_core": res_left.n_eff_support[:, 0:24],
        "support_w1_core": res_left.support_w1[:, 0:24],
        "support_w2_core": res_left.support_w2[:, 0:24],
        "valid_mask_core": res_left.valid_mask[:, 0:24],
    }
    # Right cell: patch [0:24, 0:34] == canvas [0:24, 14:48] (patch x offset 14).
    #   core canvas [24:48] == patch [10:34].
    right_core = {
        "science_core": res_right.science[:, 10:34, :],
        "surviving_sample_count_core": res_right.surviving_sample_count[:, 10:34],
        "n_eff_support_core": res_right.n_eff_support[:, 10:34],
        "support_w1_core": res_right.support_w1[:, 10:34],
        "support_w2_core": res_right.support_w2[:, 10:34],
        "valid_mask_core": res_right.valid_mask[:, 10:34],
    }

    canvas = SimpleNamespace(
        canvas_id="m1", width=w, height=h,
        wcs_header="WCSLIB: synthetic", resolution_deg=0.001,
    )
    assembled = assemble_canvas(canvas, 2, 1, {
        "r0000c0000": left_core,
        "r0000c0001": right_core,
    })
    verify_disjoint_exhaustive(assembled)  # (a) exactly one owner per pixel

    # (b) exact parity 1x1 vs 2x1 assembled cores on ALL planes.
    # Integer/count planes are bit-exact; float planes agree to float32 precision
    # (~1 ulp) because the 1x1 run carries N=12 frames while each cell carries
    # the frames valid on its patch (e.g. R is absent from the right cell), so
    # float32 summation order differs by 1 ulp at a few pixels.
    assert np.allclose(res1.science, assembled.science, rtol=1e-6, atol=1e-8)
    # valid_mask is channel-invariant; compare channel 0 to valid_fraction>0.
    assert np.array_equal(res1.valid_mask[..., 0], assembled.valid_fraction > 0)
    assert np.array_equal(res1.surviving_sample_count[..., 0], assembled.stack_depth)
    joined_wsum = np.concatenate(
        [res_left.estimator_weight_sum[:, 0:24, :],
         res_right.estimator_weight_sum[:, 10:34, :]], axis=1)
    assert np.allclose(res1.estimator_weight_sum, joined_wsum, rtol=1e-6, atol=1e-12)
    joined_sw1 = np.concatenate(
        [res_left.support_w1[:, 0:24],
         res_right.support_w1[:, 10:34]], axis=1)
    assert np.allclose(res1.support_w1, joined_sw1, rtol=1e-6, atol=1e-12)
    joined_sw2 = np.concatenate(
        [res_left.support_w2[:, 0:24],
         res_right.support_w2[:, 10:34]], axis=1)
    assert np.allclose(res1.support_w2, joined_sw2, rtol=1e-6, atol=1e-12)
    full_vs_join_diff = float(np.max(np.abs(res1.science - assembled.science)))
    assert 0.0 <= full_vs_join_diff <= 1e-5, full_vs_join_diff

    # (c) surviving depth includes B_1px at (12, 36) and B_255px on [2:19, 28:43].
    surv = res1.surviving_sample_count[..., 0]
    assert surv[12, 36] >= 2  # B_1px present (with other frames)
    assert np.all(surv[2:19, 28:43] >= 2)  # B_255px present

    # (d) C_outlier rejected at (10, 35): surviving is N_present - 1.
    # 9 frames valid at (10, 35), the cosmic-ray frame is rejected -> 8 survive.
    assert int(surv[10, 35]) == 8
    # Predetermined RGB offsets were applied BEFORE rejection: science at
    # (10, 35) reflects S plus only the small per-frame eps residual (bounded
    # by ~0.25), and the +5000.0 cosmic ray did NOT contaminate the pixel.
    assert np.allclose(res1.science[10, 35, :], S[10, 35, :], atol=0.5)
    assert np.all(res1.science[10, 35, :] < 100.0)

    # (e) TRUE independent analytical weighted-taper RGB oracle.
    active_valid = np.broadcast_to(masks[..., None], (n, h, w, 3)).copy()
    active_valid[4, 10, 35, :] = False  # C_outlier rejected at (10, 35)
    q_norm = weights / np.max(weights)
    w_num = np.zeros((h, w, 3), dtype=np.float64)
    w_den = np.zeros((h, w, 3), dtype=np.float64)
    for i in range(n):
        raw32 = np.nan_to_num(images[i], nan=0.0).astype(np.float32)
        t32 = (raw32.astype(np.float64) + b_true[i]).astype(np.float32).astype(np.float64)
        a_taper = make_footprint_taper(masks[i], feather_px=8.0, floor=0.0).astype(np.float64)
        w_eff = np.where(active_valid[i], q_norm[i] * a_taper[..., None], 0.0)
        w_num += w_eff * t32
        w_den += w_eff
    oracle_rgb = (w_num / w_den).astype(np.float32)
    oracle_depth = active_valid[..., 0].sum(axis=0)
    max_abs_error = float(np.max(np.abs(res1.science - oracle_rgb)))
    assert 0.0 <= max_abs_error <= 1e-5, max_abs_error
    assert np.array_equal(res1.surviving_sample_count[..., 0], oracle_depth)

    # (f) boundary step metric across x=24 in read-only mode; science untouched.
    sci_before = res1.science.tobytes()
    metric = compute_boundary_step_metric(canvas, res1.science, 2, 1, strip_px=6)
    assert isinstance(metric, dict)
    assert res1.science.tobytes() == sci_before


# ---------------------------------------------------------------------------
# 7. isolated component refuse / select_component empty cell
# ---------------------------------------------------------------------------

def test_isolated_component_refuse_and_select_component_empty_cell():
    frame_ids = ("frame_0", "frame_1", "frame_2", "frame_iso")
    offsets = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.0],
                        [0.0, 0.1, 0.2], [float("nan"), float("nan"), float("nan")]])
    scales = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
                       [float("nan"), float("nan"), float("nan")]])
    weights = np.array([1.0, 1.0, 1.0, 0.0])
    common = np.array([300, 300, 300, 0])
    statuses = [ADMISSION_ADMITTED, ADMISSION_ADMITTED, ADMISSION_ADMITTED,
                ADMISSION_EXCLUDED_DISCONNECTED]
    plan = _make_plan(frame_ids, offsets, weights, common,
                      component_id="comp_main",
                      admission_statuses=statuses)
    # Override the disconnected frame's scale_rgb to NaN (exclusion rule).
    entries = list(plan.entries)
    entries[3] = E(frame_id="frame_iso", admission_status=ADMISSION_EXCLUDED_DISCONNECTED,
                   offset_rgb=(float("nan"), float("nan"), float("nan")),
                   scale_rgb=(float("nan"), float("nan"), float("nan")),
                   weight=0.0, valid_support_px=0, common_support_px=0,
                   uncertainty_rgb=(float("nan"), float("nan"), float("nan")),
                   component_id="comp_main", noise_resolution_ds=1,
                   exclusion_detail="isolated")
    plan = validate_photometric_plan(PhotometricPlan(
        strategy=plan.strategy, entries=tuple(entries), provenance=plan.provenance))

    # refuse -> disconnected.
    with pytest.raises(DisconnectedPhotometricPlanError):
        plan_to_fixed_normalization(plan, component_policy="refuse")

    # select comp_main -> frame_iso excluded (weight_active False, weight 0, coeffs NaN).
    fixed, ids = plan_to_fixed_normalization(
        plan, component_policy="select_component", target_component_id="comp_main")
    idx_iso = ids.index("frame_iso")
    assert not bool(fixed.weight_active[idx_iso])
    assert fixed.weights[idx_iso] == 0.0
    assert np.all(np.isnan(fixed.coefficients[idx_iso]))

    # resolve on a cell whose only contributor is frame_iso -> empty, never b=0.
    cell_fixed, status, reason = resolve_plan_cell_normalization(
        fixed, list(ids), ["frame_iso"])
    assert cell_fixed is None
    assert status == "empty"
    assert reason == "no_admitted_plan_frames_in_cell"

    # Multi-component plan: comp_main (frames 0..1) and comp_island (frames 2..3) both admitted.
    frame_ids_mc = ("frame_0", "frame_1", "frame_2", "frame_3")
    offsets_mc = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.0],
                           [0.5, 0.4, 0.3], [0.6, 0.5, 0.4]])
    weights_mc = np.array([1.0, 1.0, 1.0, 1.0])
    common_mc = np.full(4, 300)
    statuses_mc = [ADMISSION_ADMITTED] * 4
    plan_mc = validate_photometric_plan(_make_plan(
        frame_ids_mc, offsets_mc, weights_mc, common_mc,
        component_id="comp_main", admission_statuses=statuses_mc))
    # Make frames 2..3 belong to comp_island.
    entries_mc = list(plan_mc.entries)
    entries_mc[2] = E(**{**entries_mc[2].__dict__, "component_id": "comp_island"})
    entries_mc[3] = E(**{**entries_mc[3].__dict__, "component_id": "comp_island"})
    plan_mc = validate_photometric_plan(PhotometricPlan(
        strategy=plan_mc.strategy, entries=tuple(entries_mc),
        provenance=plan_mc.provenance))

    # refuse -> disconnected (two admitted components).
    with pytest.raises(DisconnectedPhotometricPlanError):
        plan_to_fixed_normalization(plan_mc, component_policy="refuse")

    # select comp_main -> frames 0..1 active, frames 2..3 inactive (disconnected_component).
    fixed_mc, ids_mc = plan_to_fixed_normalization(
        plan_mc, component_policy="select_component", target_component_id="comp_main")
    for i in (0, 1):
        assert bool(fixed_mc.weight_active[i]) is True
        assert fixed_mc.weights[i] > 0.0
    for i in (2, 3):
        assert bool(fixed_mc.weight_active[i]) is False
        assert fixed_mc.weights[i] == 0.0
        assert np.all(np.isnan(fixed_mc.coefficients[i]))
        ex = [x for x in fixed_mc.exclusions if x.index == i]
        assert len(ex) == 1
        assert ex[0].reason == "disconnected_component"


# ---------------------------------------------------------------------------
# 8. external CPU streaming checkpoint interrupt/resume + contamination refusal
# ---------------------------------------------------------------------------

def _small_plan_and_provider():
    h = w = 16
    n = 4
    S = _smooth_science(h, w)
    b_true = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.0],
                       [0.0, 0.1, 0.2], [0.3, 0.0, 0.1]])
    images = np.empty((n, h, w, 3), dtype=np.float64)
    masks = np.ones((n, h, w), dtype=bool)
    for i in range(n):
        images[i] = S - b_true[i]
    frame_ids = tuple(f"g{i}" for i in range(n))
    common = np.full(n, 300, dtype=int)
    plan = validate_photometric_plan(_make_plan(
        frame_ids, b_true, np.ones(n), common,
        component_id="comp_main",
        admission_statuses=[ADMISSION_ADMITTED] * n))
    fixed, ids = plan_to_fixed_normalization(plan, component_policy="refuse")
    provider = InMemoryCanonicalProvider([images[i] for i in range(n)],
                                         [masks[i] for i in range(n)])
    req = CanonicalStackRequest(
        images=[images[i] for i in range(n)],
        geometric_support=[masks[i] for i in range(n)],
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean", reference_index=None,
        taper="footprint", taper_px=8.0, taper_floor=0.0, backend="cpu",
        equalize_rgb=False, sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.05, winsor_limit_high=0.05,
    )
    return plan, fixed, ids, provider, req


def test_external_cpu_streaming_checkpoint_interrupt_resume_and_plan_contamination_refusal(tmp_path):
    plan, fixed, ids, provider, req = _small_plan_and_provider()
    n = len(ids)

    base_binding = {"schema": "test-binding", "canvas": "16x16x3",
                    "frame_ids": list(ids), "patch": [0, 16, 0, 16]}
    digest = build_plan_source_binding(base_binding, plan)

    cp_root = tmp_path / "cp"
    (tmp_path / "spool").mkdir()
    cp_root.mkdir()
    ref = run_cell_streaming_external(
        provider, req, tile_size=8, column_batch=16,
        spool_root=tmp_path / "spool", fixed=fixed,
        rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
        cell_id="cell", attempt_id="attempt",
        checkpoint_root=cp_root, checkpoint_run_id="run-m1",
        checkpoint_source_digest=digest,
    )
    assert ref.science.shape == (16, 16, 3)

    # Second run: fresh root, tile gate stops after tile index 1 (2 tiles committed).
    cp_root2 = tmp_path / "cp2"
    spool2 = tmp_path / "spool2"
    spool2.mkdir()
    cp_root2.mkdir()
    for _s in ("spool3", "spool4", "spool4b", "spool5", "spool6"):
        (tmp_path / _s).mkdir()
    gate = {"called": []}

    def tile_gate():
        gate["called"].append(1)
        if len(gate["called"]) >= 3:
            raise RuntimeError("simulated_stop")

    with pytest.raises(RuntimeError, match="simulated_stop"):
        run_cell_streaming_external(
            provider, req, tile_size=8, column_batch=16,
            spool_root=spool2, fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
            cell_id="cell", attempt_id="attempt",
            checkpoint_root=cp_root2, checkpoint_run_id="run-m1",
            checkpoint_source_digest=digest, tile_gate=tile_gate,
        )
    # Checkpoint files exist on disk for the committed tiles.
    assert any(p.name == "commit.json" for p in cp_root2.rglob("commit.json"))

    # Resume with the SAME plan.
    cp_info = {}
    resumed = run_cell_streaming_external(
        provider, req, tile_size=8, column_batch=16,
        spool_root=tmp_path / "spool3", fixed=fixed,
        rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
        cell_id="cell", attempt_id="attempt",
        checkpoint_root=cp_root2, checkpoint_run_id="run-m1",
        checkpoint_source_digest=digest, checkpoint_out=cp_info,
    )
    assert cp_info["reused_tiles"] == 2, cp_info
    assert cp_info["recomputed_tiles"] == 2, cp_info
    for plane in ("science", "estimator_weight_sum", "valid_mask",
                  "surviving_sample_count", "support_w1", "support_w2"):
        assert np.array_equal(getattr(resumed, plane), getattr(ref, plane)), plane

    # Contamination: same strategy, one offset changed by +1e-5 -> incompatible.
    entries = list(plan.entries)
    off = list(entries[0].offset_rgb)
    off[0] += 1e-5
    entries[0] = E(
        frame_id=entries[0].frame_id, admission_status=entries[0].admission_status,
        offset_rgb=tuple(off), scale_rgb=entries[0].scale_rgb,
        weight=entries[0].weight, valid_support_px=entries[0].valid_support_px,
        common_support_px=entries[0].common_support_px,
        uncertainty_rgb=entries[0].uncertainty_rgb,
        component_id=entries[0].component_id,
        noise_resolution_ds=entries[0].noise_resolution_ds,
        exclusion_detail=entries[0].exclusion_detail,
    )
    plan_mod = validate_photometric_plan(PhotometricPlan(
        strategy=plan.strategy, entries=tuple(entries), provenance=plan.provenance))
    fixed_mod, _ = plan_to_fixed_normalization(plan_mod)
    digest_mod = build_plan_source_binding(base_binding, plan_mod)
    # Gauge-section layer alone (digest unchanged) must be incompatible.
    with pytest.raises(TileCheckpointIncompatible):
        run_cell_streaming_external(
            provider, req, tile_size=8, column_batch=16,
            spool_root=tmp_path / "spool4", fixed=fixed_mod,
            rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
            cell_id="cell", attempt_id="attempt",
            checkpoint_root=cp_root2, checkpoint_run_id="run-m1",
            checkpoint_source_digest=digest,
        )
    # Both layers changed must be incompatible.
    with pytest.raises(TileCheckpointIncompatible):
        run_cell_streaming_external(
            provider, req, tile_size=8, column_batch=16,
            spool_root=tmp_path / "spool4b", fixed=fixed_mod,
            rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
            cell_id="cell", attempt_id="attempt",
            checkpoint_root=cp_root2, checkpoint_run_id="run-m1",
            checkpoint_source_digest=digest_mod,
        )

    # Contamination: same numeric offsets, masks_sha256 changed -> incompatible.
    prov_mod = dict(plan.provenance)
    prov_mod["masks_sha256"] = "q" * 64
    plan_mask = validate_photometric_plan(PhotometricPlan(
        strategy=plan.strategy, entries=plan.entries, provenance=prov_mod))
    digest_mask = build_plan_source_binding(base_binding, plan_mask)
    with pytest.raises(TileCheckpointIncompatible):
        run_cell_streaming_external(
            provider, req, tile_size=8, column_batch=16,
            spool_root=tmp_path / "spool5", fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
            cell_id="cell", attempt_id="attempt",
            checkpoint_root=cp_root2, checkpoint_run_id="run-m1",
            checkpoint_source_digest=digest_mask,
        )

    # Contamination: strategy switch global_graph -> hybrid_two_pass -> incompatible.
    plan_switch = validate_photometric_plan(PhotometricPlan(
        strategy=PHOTOMETRIC_STRATEGY_HYBRID_TWO_PASS, entries=plan.entries,
        provenance=plan.provenance))
    digest_switch = build_plan_source_binding(base_binding, plan_switch)
    with pytest.raises(TileCheckpointIncompatible):
        run_cell_streaming_external(
            provider, req, tile_size=8, column_batch=16,
            spool_root=tmp_path / "spool6", fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, 16, 16, 3)),
            cell_id="cell", attempt_id="attempt",
            checkpoint_root=cp_root2, checkpoint_run_id="run-m1",
            checkpoint_source_digest=digest_switch,
        )


# ---------------------------------------------------------------------------
# 9. legacy default stacking non-regression
# ---------------------------------------------------------------------------

def test_legacy_default_stacking_non_regression():
    rng = np.random.default_rng(SEED)
    h, w, c, n = 16, 16, 3, 3
    images = rng.normal(1000.0, 10.0, size=(n, h, w, c)).astype(np.float64)
    masks = np.ones((n, h, w), dtype=bool)
    provider = InMemoryCanonicalProvider([images[i] for i in range(n)],
                                         [masks[i] for i in range(n)])
    req = _request(h, w, n)
    req = CanonicalStackRequest(
        images=[images[i] for i in range(n)],
        geometric_support=[masks[i] for i in range(n)],
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean", reference_index=None,
        taper="footprint", taper_px=8.0, taper_floor=0.0, backend="cpu",
        equalize_rgb=False, sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.05, winsor_limit_high=0.05,
    )
    stream = run_canonical_stack_streaming(provider, req, fixed=None)
    batch = run_canonical_stack(req)
    assert np.array_equal(stream.science, batch.science)
    assert np.array_equal(stream.estimator_weight_sum, batch.estimator_weight_sum)
    assert np.array_equal(stream.valid_mask, batch.valid_mask)
    assert np.array_equal(stream.surviving_sample_count, batch.surviving_sample_count)


# ---------------------------------------------------------------------------
# 10. plan identity section
# ---------------------------------------------------------------------------

def test_plan_identity_section():
    images, masks, S, b_true, frame_ids, weights = _witness_corpus()
    plan = validate_photometric_plan(_global_plan(images, masks, b_true, weights, frame_ids))
    section = plan_identity_section(plan)
    assert section["schema"] == "zegrid-photometric-plan-v1"
    assert section["version"] == "1"
    assert section["strategy"] == "global_graph"
    assert section["plan_sha256"] == plan_sha256(plan)
    assert section["source_aggregate_sha256"] == "s" * 64
    assert section["parameters_sha256"] == "p" * 64
    assert section["masks_sha256"] == "m" * 64
    assert section["relative_photometry_sha256"] is None


# ---------------------------------------------------------------------------
# 11. build_plan_science_config normalization requirement
# ---------------------------------------------------------------------------

def test_build_plan_science_config_requires_sky_mean():
    images, masks, S, b_true, frame_ids, weights = _witness_corpus()
    plan = validate_photometric_plan(_global_plan(images, masks, b_true, weights, frame_ids))
    base = MiniTileScienceConfig(normalization="linear_fit")
    with pytest.raises(PhotometricPlanValidationError):
        build_plan_science_config(base, plan)


# ---------------------------------------------------------------------------
# 12. source binding digest changes with plan
# ---------------------------------------------------------------------------

def test_build_plan_source_binding_plan_sensitive():
    images, masks, S, b_true, frame_ids, weights = _witness_corpus()
    plan = validate_photometric_plan(_global_plan(images, masks, b_true, weights, frame_ids))
    base_binding = {"schema": "test-binding", "canvas": "24x48x3", "frame_ids": list(frame_ids)}
    d1 = build_plan_source_binding(base_binding, plan)
    # Caller dict must not be mutated.
    assert "photometric_plan" not in base_binding
    # Different plan -> different digest.
    entries = list(plan.entries)
    off = list(entries[0].offset_rgb)
    off[0] += 1e-6
    entries[0] = E(
        frame_id=entries[0].frame_id, admission_status=entries[0].admission_status,
        offset_rgb=tuple(off), scale_rgb=entries[0].scale_rgb,
        weight=entries[0].weight, valid_support_px=entries[0].valid_support_px,
        common_support_px=entries[0].common_support_px,
        uncertainty_rgb=entries[0].uncertainty_rgb,
        component_id=entries[0].component_id,
        noise_resolution_ds=entries[0].noise_resolution_ds,
        exclusion_detail=entries[0].exclusion_detail,
    )
    plan2 = validate_photometric_plan(PhotometricPlan(
        strategy=plan.strategy, entries=tuple(entries), provenance=plan.provenance))
    d2 = build_plan_source_binding(base_binding, plan2)
    assert d1 != d2
