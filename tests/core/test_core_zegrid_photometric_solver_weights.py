"""ZM-550-M3e2b — passe de poids historique post-offset commune aux deux solveurs.

Vérifie que le poids FINAL de chaque acquisition des deux solveurs
(``global_graph`` et ``hybrid_two_pass``) est issu de la passe commune validée
(``measure_frame_noise_weight`` M3e1 sur ``(frame.data, frame.valid,
entry.offset_rgb)`` puis normalisation max globale sur les actifs) et qu'aucun
ancien plan ne peut être repris sans le marqueur
``frame_weight_estimator="canonical_noise_variance_v1"``.

Aucun changement scientifique n'est introduit ici : ce fichier vérifie le
comportement imposé par M3e2b.
"""

from __future__ import annotations

import math
from dataclasses import replace as dataclasses_replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from zemosaic.core.zegrid import photometric_graph_solver as pgs_mod
from zemosaic.core.zegrid import photometric_hybrid_solver as phs_mod
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_historical_weights import (
    measure_frame_noise_weight,
    normalize_active_weights,
)
import zemosaic.core.zegrid.photometric_weight_pass as wp
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    solve_hybrid_two_pass_photometric_plan,
)
from zemosaic.core.zegrid.photometric_plan import (
    ADMISSION_ADMITTED,
    ADMISSION_EXCLUDED_DISCONNECTED,
    ADMISSION_EXCLUDED_WEIGHTING,
    ADMISSION_EXCLUDED_ZERO_SUPPORT,
    DisconnectedPhotometricPlanError,
    PhotometricPlan,
    plan_identity_section,
    plan_sha256,
    plan_to_fixed_normalization,
    save_photometric_plan,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    AlignedFrameCrop,
    build_synthetic_rgb_mosaic_scene,
)
from zemosaic.core.zegrid.photometric_runtime import (
    PHOTOMETRIC_PLAN_FILENAME,
    ResumeIncompatible,
    restore_run_photometric_plan,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    build_synthetic_rgb_mosaic_scene,
)

MARKER = "canonical_noise_variance_v1"
DEV_SEED = 20261228

STRATEGIES = [
    pytest.param(
        "global_graph",
        solve_global_graph_photometric_plan,
        {},
        id="global_graph",
    ),
    pytest.param(
        "hybrid_two_pass",
        solve_hybrid_two_pass_photometric_plan,
        {"zone_step_px": 48, "zone_pad_px": 16},
        id="hybrid_two_pass",
    ),
]


def _entry_by_frame(plan):
    return {e.frame_id: e for e in plan.entries}


def _main_frame_ids(scene):
    """All 19 main + notch frames (protocol wording: "19 main+notch frames")."""
    return list(scene.main_frame_ids) + [scene.notch_frame_id]


def _support_px(scene):
    return np.array(
        [
            int(
                np.count_nonzero(
                    np.asarray(f.valid, dtype=bool)
                    & np.all(np.isfinite(f.data), axis=-1)
                )
            )
            for f in scene.frames
        ],
        dtype=np.int64,
    )


def _solve(strategy, solver, kwargs, scene, **extra):
    return solver(scene.frames, **kwargs, **extra)


def _oracle(scene, plan):
    """Référence M3e1 directe : ``measure_frame_noise_weight`` par frame sur
    ``(frame.data, frame.valid, entry.offset_rgb)`` puis normalisation max
    globale sur les actifs.
    """
    eb = _entry_by_frame(plan)
    n = len(scene.frames)
    raw = np.full(n, np.nan, dtype=np.float64)
    active = np.zeros(n, dtype=bool)
    for i, f in enumerate(scene.frames):
        e = eb.get(f.frame_id)
        if e is None:
            continue
        result = measure_frame_noise_weight(f.data, f.valid, e.offset_rgb)
        raw[i] = result.raw_weight
        active[i] = result.reason is None
    return normalize_active_weights(raw, active), raw, active


# ---------------------------------------------------------------------------
# 1. Poids finis == oracle M3e1 bit exact, un appel par eligible, max=1,
#    heterogeneite, notch admis, provenance, poids 0 exclus.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_canonical_weights_match_m3e1_oracle_bit_exact(strategy, solver, kwargs):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEED, noise_free=False, include_isolated_component=False
    )
    plan = _solve(strategy, solver, kwargs, scene)

    assert plan.strategy == strategy
    assert plan.provenance.get("frame_weight_estimator") == MARKER, (
        f"{strategy}: missing frame_weight_estimator provenance marker"
    )

    oracle, raw, active = _oracle(scene, plan)
    entry_weights = np.array(
        [float(_entry_by_frame(plan)[f.frame_id].weight) for f in scene.frames],
        dtype=np.float64,
    )
    # Bit exacte vs normalisation max globale des actifs.
    assert np.array_equal(oracle, entry_weights, equal_nan=True)

    # Un appel par eligible, sur chaque frame avec support.
    support = _support_px(scene)
    assert int((support > 0).sum()) == len(scene.frames)  # DEV scene : pas de singleton
    # Heterogeneite et max == 1.0 sur les actifs.
    active_weights = entry_weights[active]
    assert active_weights.size > 0
    assert float(np.max(active_weights)) == 1.0
    assert len(set(round(float(v), 6) for v in active_weights)) > 1, (
        f"{strategy}: weights are not heterogeneous"
    )
    # Poids 0 pour les exclus (inventaire de l'invariant).
    for e in plan.entries:
        if e.admission_status != ADMISSION_ADMITTED:
            assert float(e.weight) == 0.0

    # Notch indirect admis.
    eb = _entry_by_frame(plan)
    assert "main_notch" in eb
    assert eb["main_notch"].admission_status == ADMISSION_ADMITTED

    # Tous les frames avec support sont actifs (poids > 0) sur la scene DEV.
    assert int(active.sum()) == len(scene.frames)
    assert all(float(w) > 0.0 for w in entry_weights[active])


@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_one_measure_call_per_eligible(strategy, solver, kwargs):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEED, noise_free=False, include_isolated_component=False
    )
    calls = []

    def counting_measure(data, valid, offset_rgb):
        calls.append((data.shape, tuple(np.round(offset_rgb, 6))))
        return measure_frame_noise_weight(data, valid, offset_rgb)

    with mock.patch.object(wp, "measure_frame_noise_weight", counting_measure):
        plan = _solve(strategy, solver, kwargs, scene)

    assert len(calls) == len(scene.frames), (
        f"{strategy}: expected {len(scene.frames)} measure calls, got {len(calls)}"
    )
    # Chaque appel porte l'offset_rgb de l'entree correspondante, en ordre de frame.
    eb = _entry_by_frame(plan)
    for i, f in enumerate(scene.frames):
        expected_offset = tuple(round(float(v), 6) for v in eb[f.frame_id].offset_rgb)
        assert calls[i][1] == expected_offset, (i, f.frame_id, calls[i], expected_offset)


@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_weights_progression_start_progress_end(strategy, solver, kwargs):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEED, noise_free=False, include_isolated_component=False
    )
    events = []

    def observer(event, stage, done, total, detail):
        events.append((event, stage, done, total, detail))

    _solve(strategy, solver, kwargs, scene, pass1_progress=observer)

    weight_events = [e for e in events if e[1] == "gauge:pass1:weights"]
    assert weight_events, f"{strategy}: no weights progression events"

    starts = [e for e in weight_events if e[0] == "start"]
    ends = [e for e in weight_events if e[0] == "end"]
    progresses = [e for e in weight_events if e[0] == "progress"]
    assert len(starts) == 1, f"{strategy}: expected one weights start"
    assert len(ends) == 1, f"{strategy}: expected one weights end"

    start = starts[0]
    assert start[3] == len(scene.frames), f"{strategy}: weights start total != frame count"
    assert start[4] == "canonical noise_variance per frame", f"{strategy}: {start[4]!r}"

    end = ends[0]
    assert end[2] == len(scene.frames), f"{strategy}: weights end done != frame count"
    assert end[4].startswith("canonical noise_variance per frame"), f"{strategy}: {end[4]!r}"

    # Progres (quand non throttle) : done monte de 1 a total, item = indice de frame.
    if progresses:
        done_values = [e[2] for e in progresses]
        assert done_values == sorted(done_values)
        assert min(done_values) >= 1
        assert max(done_values) <= len(scene.frames)
        details = " ".join(str(e[4]) for e in progresses)
        assert "item=" in details


# ---------------------------------------------------------------------------
# 2. Reprise de plan : refus sans marqueur / mauvais marqueur, acceptation
#    avec marqueur, pour chaque strategie.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_resume_refuses_without_and_with_wrong_marker(
    tmp_path, strategy, solver, kwargs
):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEED, noise_free=False, include_isolated_component=False
    )
    plan = _solve(strategy, solver, kwargs, scene)
    run_root = tmp_path / "run"
    run_root.mkdir()

    fixed, frame_ids = plan_to_fixed_normalization(plan, component_policy="refuse")
    gauge = dataclasses_replace(fixed, frame_ids=None)

    identity = {
        "science_contract": {
            "science": {
                "params": {
                    "photometric_strategy": strategy,
                    "photometric_plan": {},
                }
            }
        }
    }

    def _save(prov):
        p = validate_photometric_plan(
            PhotometricPlan(
                strategy=plan.strategy,
                entries=plan.entries,
                provenance=dict(prov),
            )
        )
        save_photometric_plan(run_root / PHOTOMETRIC_PLAN_FILENAME, p)

    # (a) Plan coherent SANS marqueur -> refus explicite.
    prov_no = dict(plan.provenance)
    prov_no.pop("frame_weight_estimator", None)
    _save(prov_no)
    with pytest.raises(
        ResumeIncompatible, match="incompatible frame_weight_estimator"
    ):
        restore_run_photometric_plan(
            run_root,
            identity=identity,
            strategy=strategy,
            gauge=gauge,
            frame_ids=frame_ids,
        )

    # (b) Plan coherent avec MAUVAIS marqueur -> refus explicite.
    prov_wrong = dict(plan.provenance)
    prov_wrong["frame_weight_estimator"] = "wrong_estimator"
    _save(prov_wrong)
    with pytest.raises(
        ResumeIncompatible, match="incompatible frame_weight_estimator"
    ):
        restore_run_photometric_plan(
            run_root,
            identity=identity,
            strategy=strategy,
            gauge=gauge,
            frame_ids=frame_ids,
        )


@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_resume_accepts_with_marker(tmp_path, strategy, solver, kwargs):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEED, noise_free=False, include_isolated_component=False
    )
    plan = _solve(strategy, solver, kwargs, scene)
    run_root = tmp_path / "run"
    run_root.mkdir()

    fixed, frame_ids = plan_to_fixed_normalization(plan, component_policy="refuse")
    gauge = dataclasses_replace(fixed, frame_ids=None)

    identity = {
        "science_contract": {
            "science": {
                "params": {
                    "photometric_strategy": strategy,
                    "photometric_plan": plan_identity_section(plan),
                }
            }
        }
    }

    save_photometric_plan(run_root / PHOTOMETRIC_PLAN_FILENAME, plan)
    restored = restore_run_photometric_plan(
        run_root,
        identity=identity,
        strategy=strategy,
        gauge=gauge,
        frame_ids=frame_ids,
    )
    assert restored is not None
    assert plan_sha256(restored) == plan_sha256(plan)
    assert restored.provenance.get("frame_weight_estimator") == MARKER


def test_seed_guard_no_scene_generated():
    """Le guard de seed autorise les seeds DEV sans construire de scene."""
    from zemosaic.core.zegrid.photometric_synthetic_bench import (
        RESERVED_VALIDATION_SEEDS,
        SyntheticSeedPolicyError,
        validate_benchmark_seed,
    )

    for seed in (DEV_SEED, 20261229, 20261230):
        assert validate_benchmark_seed(seed) == seed
    for seed in RESERVED_VALIDATION_SEEDS:
        with pytest.raises(SyntheticSeedPolicyError):
            validate_benchmark_seed(seed)


# ---------------------------------------------------------------------------
# REWORK-1 F1: cas AUCUN ELIGIBLE (total == 0)
# ---------------------------------------------------------------------------

def _make_disjoint_no_eligible_frames():
    tiny_data = np.full((10, 10, 3), 1000.0, dtype=np.float32)
    tiny_valid = np.ones((10, 10), dtype=bool)
    zero_data = np.full((32, 32, 3), np.nan, dtype=np.float32)
    zero_valid = np.zeros((32, 32), dtype=bool)
    return (
        AlignedFrameCrop(frame_id="tiny_a", bbox=(0, 10, 0, 10),
                         data=tiny_data, valid=tiny_valid),
        AlignedFrameCrop(frame_id="zero_b", bbox=(20, 52, 20, 52),
                         data=zero_data, valid=zero_valid),
        AlignedFrameCrop(frame_id="tiny_c", bbox=(60, 70, 60, 70),
                         data=tiny_data, valid=tiny_valid),
    )


@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_total_zero_no_eligible_no_pass_call(strategy, solver, kwargs):
    frames = _make_disjoint_no_eligible_frames()
    measure_calls = []

    def counting_measure(data, valid, offset_rgb):
        measure_calls.append(1)
        return measure_frame_noise_weight(data, valid, offset_rgb)

    events = []

    def observer(event, stage, done, total, detail):
        events.append((event, stage, done, total, detail))

    with mock.patch.object(wp, "measure_frame_noise_weight", counting_measure):
        plan = solver(frames, **kwargs, pass1_progress=observer)

    assert len(measure_calls) == 0, (
        f"{strategy}: aucune mesure ne doit etre appelee quand total==0, "
        f"got {len(measure_calls)}"
    )
    assert plan.provenance.get("frame_weight_estimator") == MARKER, (
        f"{strategy}: marqueur frame_weight_estimator manquant"
    )
    eb = _entry_by_frame(plan)
    assert all(e.admission_status != ADMISSION_ADMITTED for e in plan.entries)
    assert all(float(e.weight) == 0.0 for e in plan.entries)
    for fid in ("tiny_a", "tiny_c"):
        e = eb[fid]
        assert e.admission_status == ADMISSION_EXCLUDED_DISCONNECTED, (fid, e)
        assert e.exclusion_detail == "disconnected_singleton", (fid, e)
        assert float(e.weight) == 0.0
        assert all(math.isnan(v) for v in e.offset_rgb)
    e = eb["zero_b"]
    assert e.admission_status == ADMISSION_EXCLUDED_ZERO_SUPPORT, (e,)
    assert e.exclusion_detail == "zero_valid_support", (e,)
    assert e.valid_support_px == 0
    assert float(e.weight) == 0.0
    weight_events = [e for e in events if e[1] == "gauge:pass1:weights"]
    starts = [e for e in weight_events if e[0] == "start"]
    ends = [e for e in weight_events if e[0] == "end"]
    assert len(starts) == 1, f"{strategy}: un start attendu sur le stage vide"
    assert len(ends) == 1, f"{strategy}: un end attendu sur le stage vide"
    assert starts[0][2] == 0 and starts[0][3] == 0, (
        f"{strategy}: start total==0 attendu, got {starts[0][2:4]}"
    )
    assert ends[0][2] == 0 and ends[0][3] == 0, (
        f"{strategy}: end done==0 total==0 attendu, got {ends[0][2:4]}"
    )
    assert starts[0][4] == "canonical noise_variance per frame", (
        f"{strategy}: {starts[0][4]!r}"
    )


@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_total_zero_conversion_refused(strategy, solver, kwargs):
    frames = _make_disjoint_no_eligible_frames()
    plan = solver(frames, **kwargs)
    assert plan.provenance.get("frame_weight_estimator") == MARKER
    with pytest.raises(DisconnectedPhotometricPlanError):
        plan_to_fixed_normalization(plan, component_policy="refuse")


@pytest.mark.parametrize("strategy,solver,kwargs", STRATEGIES)
def test_total_gt_zero_noisy_admitted_identity_weight_one(strategy, solver, kwargs):
    rng = np.random.default_rng(42)
    data = (
        np.full((32, 32, 3), 1000.0, dtype=np.float64)
        + rng.normal(0.0, 1.0, size=(32, 32, 3))
    ).astype(np.float32)
    valid = np.ones((32, 32), dtype=bool)
    frame = AlignedFrameCrop(frame_id="noisy_lone", bbox=(0, 32, 0, 32),
                             data=data, valid=valid)
    plan = solver((frame,), **kwargs)
    eb = _entry_by_frame(plan)
    e = eb["noisy_lone"]
    assert e.admission_status == ADMISSION_ADMITTED, (strategy, e)
    assert e.offset_rgb == (0.0, 0.0, 0.0), (strategy, e.offset_rgb)
    assert float(e.weight) == 1.0, (strategy, e.weight)
    assert e.component_id == "comp_0000", (strategy, e.component_id)
    assert e.uncertainty_rgb == (0.0, 0.0, 0.0), (strategy, e.uncertainty_rgb)
    assert plan.provenance["solver_diagnostics"]["n_components"] == 1, (
        strategy,
        plan.provenance["solver_diagnostics"]["n_components"],
    )


@pytest.mark.parametrize(
    "strategy,mod", [
        pytest.param("global_graph", pgs_mod, id="global_graph"),
        pytest.param("hybrid_two_pass", phs_mod, id="hybrid_two_pass"),
    ]
)
def test_total_gt_zero_pass_exception_propagates(strategy, mod):
    solver = (
        mod.solve_global_graph_photometric_plan
        if strategy == "global_graph"
        else mod.solve_hybrid_two_pass_photometric_plan
    )
    rng = np.random.default_rng(42)
    data = (
        np.full((32, 32, 3), 1000.0, dtype=np.float64)
        + rng.normal(0.0, 1.0, size=(32, 32, 3))
    ).astype(np.float32)
    valid = np.ones((32, 32), dtype=bool)
    frame = AlignedFrameCrop(frame_id="noisy_lone", bbox=(0, 32, 0, 32),
                             data=data, valid=valid)
    with mock.patch.object(
        mod, "measure_historical_weight_pass",
        side_effect=RuntimeError("passe boom"),
    ):
        with pytest.raises(RuntimeError, match="passe boom"):
            solver((frame,))
