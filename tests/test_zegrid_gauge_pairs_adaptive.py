"""ZM-GAUGE-PAIRS-ADAPTIVE — per-frame gauge reservations under ONE admission.

Mission ``ZM-GAUGE-PAIRS-ADAPTIVE-20261128``. These regressions pin:

* the per-PAIR reservation is derived from THAT frame's source/bbox areas and
  the frozen source-derived sub-phase peaks (process baseline once, sequential
  sub-phases never summed);
* the parent reference construction + full-canvas canonical/weighting peak is
  priced as the SEQUENTIAL shared phase, never added to an in-flight sum;
* PLAN derives the largest in-flight count whose largest reservations fit the
  SAME margin-aware ceiling; unsuitable/strict/unknown/oversized shapes fail
  CLOSED with an explicit reason and the historical path is kept;
* mixed per-image costs admit MORE pairs than the worst-image count under the
  same budget; uniform/no-benefit layouts keep the conservative path;
* ACTIVE facts/requests/worker ladder publish the SAME envelope (and only
  shrink it), a restored gauge never prices it, counts and pairs stay
  sequential (max, never sum), and swap credit clamps to ONE worker;
* the runtime dispatcher preserves task order, science payload, initializer,
  reference cleanup and reports configured cap vs observed max in-flight with
  bounded telemetry.

No Windows, no GPU, no M33 dataset, no long benchmark.
"""

from __future__ import annotations

import copy
import multiprocessing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import test_zegrid_r19_pairs_parallel as R19
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric as zphot
from zemosaic.core.zegrid.executor import ExecutorConfig

MIB = 2 ** 20
GIB = 2 ** 30


# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------

def _tan_wcs(h, w, ra_deg, dec_deg, scale_deg=0.001):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra_deg, dec_deg]
    wcs.wcs.crpix = [w / 2.0, h / 2.0]
    wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale_deg
    wcs.array_shape = (h, w)
    return wcs


def _hetero_corpus(tmp: Path, n_large=4, n_small=12):
    """16 dithered TAN frames: 4 large (1024) + 12 small (256).

    Deliberately heterogeneous so the worst-image footprint is much larger than
    most per-frame reservations. Layout is feasible on this ~1 Mpx canvas.
    """
    descs = []
    rng = np.random.default_rng(11)
    for i in range(n_large + n_small):
        h = w = 1024 if i < n_large else 256
        wcs = _tan_wcs(h, w, 10.0 + (i % 4) * 0.004, 30.0 + (i // 4) * 0.004)
        data = rng.normal(100.0, 1.0, (h, w)).astype(np.float32)
        p = tmp / f"h{i}.npy"
        np.save(p, np.stack([data, data, data], axis=-1))
        descs.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(f"h{i}.fits"),
                source_path=str(p),
                shape_hw=(h, w),
                wcs_header=wcs.to_header(relax=True).tostring(),
                header_sha256="",
                instrument="",
            )
        )
    return descs


def _uniform_model(frames, canvas, normalization="sky_mean", weighting="noise_variance"):
    return zphot.gauge_memory_model(
        canvas,
        frames,
        normalization=normalization,
        weighting=weighting,
    )


def _bundle(descs, canvas, tmp, *, raw=6 * GIB, active=True, cpu=16):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zz.os, "cpu_count", lambda: cpu)
        mp.setattr(
            zz.shutil,
            "disk_usage",
            lambda _p: type("D", (), {"total": 8 * 2 ** 40, "used": 0,
                                      "free": 8 * 2 ** 40})(),
        )
        return zz._build_execution_bundle(
            canvas,
            descs,
            None,
            raw_available_bytes=int(raw),
            budget_bytes=int(int(raw) * 0.9),
            cpu_count=int(cpu),
            active_scheduler=bool(active),
            cache_root=str(tmp),
            output_dir=str(tmp),
            halo_px=16,
        )


def _fake_model(**overrides):
    model = {
        "schema": zphot._GAUGE_MEMORY_MODEL_SCHEMA,
        "mode": zphot._GAUGE_MEMORY_MODE_R32C,
        "bounded_pairs": True,
        "tiled_reference": True,
        "tile_px": 128,
        "canvas_px": 4 * 1024 * 1024,
        "max_frame_px": 6 * 1024 * 1024,
        "max_bbox_px": 4 * 1024 * 1024,
        "strict_reason": None,
        "zero_accounting": False,
        "normalization": "linear_fit",
        "weighting": "noise_fwhm",
        "components": {"process_baseline_bytes": 128 * MIB,
                       "peak_added_bytes": 1},
        "phase_peaks": {},
        "footprint_bytes": 129 * MIB,
    }
    model.update(overrides)
    return model


# ---------------------------------------------------------------------------
# 1. Model derivation
# ---------------------------------------------------------------------------

def test_pair_reservation_is_per_image_and_charges_baseline_once():
    model = _fake_model()
    baseline = model["components"]["process_baseline_bytes"]
    small = zphot.gauge_pair_reservation_bytes(
        model, source_px=256 * 256, bbox_px=256 * 256
    )
    big = zphot.gauge_pair_reservation_bytes(
        model, source_px=1024 * 1024, bbox_px=1024 * 1024
    )
    assert big > small > baseline
    peaks = zphot._gauge_phase_peaks(
        source_px=1024 * 1024,
        bbox_px=1024 * 1024,
        tile_px=1,
        normalization=model["normalization"],
        weighting=model["weighting"],
        strict=False,
    )
    expected_added = max(
        int(peaks[name]) for name in zphot._GAUGE_PAIRS_PEAK_NAMES
    )
    assert big == baseline + expected_added
    # Baseline is charged ONCE, never once per sequential sub-phase.
    assert big < baseline + sum(int(peaks[n]) for n in zphot._GAUGE_PAIRS_PEAK_NAMES)


def test_reference_peak_covers_full_canvas_canonical_and_weighting():
    model = _fake_model()
    baseline = model["components"]["process_baseline_bytes"]
    canvas_px = model["canvas_px"]
    ref = zphot.gauge_reference_peak_bytes(model, canvas_px)
    canon = zphot._gauge_canonical_coeff(model["normalization"])
    weight = zphot._gauge_weight_coeff(model["weighting"])
    decode = zphot._GAUGE_SOURCE_DECODE_BYTES_PER_PX * model["max_frame_px"]
    assert ref >= baseline + decode + canon * canvas_px
    assert ref >= baseline + decode + weight * canvas_px


# ---------------------------------------------------------------------------
# 2. PLAN envelope semantics / fail-closed
# ---------------------------------------------------------------------------

def test_plan_mixed_costs_admits_more_than_the_worst_image_count(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    model = _uniform_model(descs, canvas)
    budget = 4 * GIB
    plan = zphot.gauge_pairs_adaptive_plan(
        model,
        descs,
        canvas,
        requested_workers=14,
        decision_budget_bytes=budget,
        conservative_workers=4,
    )
    assert plan["enabled"] is True, plan["fallback_reason"]
    assert plan["workers"] > 4
    assert plan["workers"] <= 14
    assert plan["reservation_aggregate_bytes"] <= budget
    # Uniform worst-image pricing at that MANY workers would NOT fit.
    worst = plan["reservation_max_bytes"]
    assert plan["workers"] * worst > budget
    assert plan["peak_bytes"] == max(
        plan["reference_peak_bytes"], plan["reservation_aggregate_bytes"]
    )


def test_plan_uniform_corpus_has_no_gain_and_keeps_the_conservative_path(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=8)
    canvas = zg.build_canvas(descs)
    model = _uniform_model(descs, canvas)
    plan = zphot.gauge_pairs_adaptive_plan(
        model,
        descs,
        canvas,
        requested_workers=8,
        decision_budget_bytes=8 * GIB,
        conservative_workers=8,
    )
    assert plan["enabled"] is False
    assert plan["fallback_reason"] == "no_gain_vs_conservative"
    assert plan["workers"] == 8


def test_plan_tiny_budget_and_strict_models_fail_closed(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    tiny = zphot.gauge_pairs_adaptive_plan(
        _fake_model(),
        descs,
        canvas,
        requested_workers=14,
        decision_budget_bytes=16 * MIB,
        conservative_workers=2,
    )
    assert tiny["enabled"] is False
    assert tiny["fallback_reason"] == "reference_peak_exceeds_budget"

    strict = zphot.gauge_pairs_adaptive_plan(
        _fake_model(strict_reason="bbox area unknown",
                    mode=zphot._GAUGE_MEMORY_MODE_CANVAS),
        descs,
        canvas,
        requested_workers=14,
        decision_budget_bytes=8 * GIB,
        conservative_workers=2,
    )
    assert strict["enabled"] is False
    assert strict["fallback_reason"] == "gauge_model_not_bounded_tiled"

    zero = zphot.gauge_pairs_adaptive_plan(
        _fake_model(zero_accounting=True),
        descs,
        canvas,
        requested_workers=14,
        decision_budget_bytes=8 * GIB,
        conservative_workers=2,
    )
    assert zero["enabled"] is False
    assert zero["fallback_reason"] == "gauge_model_zero_accounting"

    missing = zphot.gauge_pairs_adaptive_plan(
        None,
        descs,
        canvas,
        requested_workers=14,
        decision_budget_bytes=8 * GIB,
        conservative_workers=2,
    )
    assert missing["enabled"] is False
    assert missing["fallback_reason"] == "gauge_model_missing"


def test_plan_fails_closed_when_even_one_pair_does_not_fit(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    model = _fake_model(max_frame_px=1, canvas_px=1)
    ref = zphot.gauge_reference_peak_bytes(
        model, int(canvas.width) * int(canvas.height)
    )
    plan = zphot.gauge_pairs_adaptive_plan(
        model,
        descs,
        canvas,
        requested_workers=14,
        decision_budget_bytes=int(ref) + 1,
        conservative_workers=2,
    )
    assert plan["enabled"] is False
    assert plan["fallback_reason"] == "reservation_exceeds_budget"


# 3. PLAN -> ACTIVE facts / requests
# ---------------------------------------------------------------------------

def test_active_bundle_publishes_the_plan_and_legacy_stays_absent(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    active = _bundle(descs, canvas, tmp_path, active=True)
    legacy = _bundle(descs, canvas, tmp_path, active=False)

    plan = active.gauge_pairs_plan
    assert isinstance(plan, dict) and plan["enabled"] is True, plan
    assert int(active.gauge_workers) == int(plan["workers"])
    assert legacy.gauge_pairs_plan is None
    # Legacy worker count is the historical coherent worst-image count.
    assert int(legacy.gauge_workers) <= int(plan["conservative_workers"])
    assert int(legacy.gauge_workers) < int(plan["workers"])


def test_active_plan_reuses_layout_footprints_without_reprojection(
    tmp_path, monkeypatch
):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    real = zg._source_polygon
    calls = []

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(zg, "_source_polygon", spy)
    bundle = _bundle(descs, canvas, tmp_path, active=True)
    assert bundle.gauge_pairs_plan["enabled"] is True
    # The layout projects each frame ONCE; the plan reuses those polygons.
    assert len(calls) == len(descs)


def test_active_facts_requests_and_shrink_use_the_same_envelope(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    bundle = _bundle(descs, canvas, tmp_path, active=True)
    plan = bundle.gauge_pairs_plan
    frame_ids = tuple(f.frame_id.logical_path for f in descs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zz.os, "cpu_count", lambda: 16)
        decision = zz._r55_active_decide(
            bundle=bundle,
            cell_ctxs=bundle.cell_ctxs,
            canvas=canvas,
            halo_px=16,
            cache_root=str(tmp_path),
            output_dir=str(tmp_path),
            frame_ids=frame_ids,
        )
    facts = decision.facts
    assert facts["gauge_pairs_adaptive"]["enabled"] is True
    assert int(facts["gauge_workers"]) == int(plan["workers"])
    assert int(facts["gauge_phase_bytes"]) == int(plan["peak_bytes"])
    assert int(zz._r55_gauge_phase_peak_bytes(facts)) == int(plan["peak_bytes"])
    request = next(
        r for r in zz._r55_active_phase_requests(facts) if r.phase == "gauge"
    )
    assert request.components == {
        "gauge_sequential_peak_bytes": int(plan["peak_bytes"])
    }
    assert int(request.units_in_flight) == int(plan["workers"])

    # A selection trial may only SHRINK; the peak follows the reservation sum.
    trial = zz._r55_trial_with_workers(facts, 2, facts["cache_workers"])
    costs = sorted(facts["gauge_pairs_reservations_bytes"], reverse=True)
    expected = max(int(plan["reference_peak_bytes"]), sum(costs[:2]))
    assert int(zz._r55_gauge_phase_peak_bytes(trial)) == expected
    assert expected <= int(plan["peak_bytes"])

    # No-growth: the published (bounded) diagnostic carries no frame map.
    public = facts["gauge_pairs_adaptive"]
    assert "reservations" not in public and "frame_ids" not in public
    assert public["workers"] == plan["workers"]


def test_restored_gauge_never_prices_the_adaptive_envelope(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    bundle = _bundle(descs, canvas, tmp_path, active=True)
    frame_ids = tuple(f.frame_id.logical_path for f in descs)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zz.os, "cpu_count", lambda: 16)
        decision = zz._r55_active_decide(
            bundle=bundle,
            cell_ctxs=bundle.cell_ctxs,
            canvas=canvas,
            halo_px=16,
            cache_root=str(tmp_path),
            output_dir=str(tmp_path),
            frame_ids=frame_ids,
            gauge_restored=True,
            restored_gauge_resident_bytes=64 * MIB,
        )
    facts = decision.facts
    assert facts["gauge_restored"] is True
    assert int(facts["gauge_phase_bytes"]) == 64 * MIB
    assert int(facts["gauge_workers"]) == 1
    assert int(zz._r55_gauge_phase_peak_bytes(facts)) == 64 * MIB
    assert "gauge_pairs_reservations_bytes" not in facts


def test_counts_and_adaptive_pairs_stay_sequential_max_never_sum():
    facts = {
        "gauge_restored": False,
        "gauge_workers": 5,
        "gauge_footprint_bytes": 500 * MIB,
        "gauge_pairs_adaptive": {
            "enabled": True,
            "workers": 5,
            "reference_peak_bytes": 300 * MIB,
        },
        "gauge_pairs_reservations_bytes": (200 * MIB,) * 16,
        "gauge_counts_workers": 7,
        "gauge_counts_footprint_bytes": 100 * MIB,
        "gauge_phase_bytes": 0,
        "cache_workers": 2,
        "cache_footprint_bytes": 1,
        "canvas_px": 1,
    }
    pairs_peak = max(300 * MIB, 5 * 200 * MIB)
    counts_peak = 7 * 100 * MIB
    assert zz._r55_gauge_phase_peak_bytes(facts) == max(pairs_peak, counts_peak)


def test_worker_adaptation_detail_exposes_cap_reservations_and_fallback():
    facts = {
        "gauge_restored": False,
        "gauge_workers": 6,
        "gauge_footprint_bytes": 500 * MIB,
        "gauge_pairs_adaptive": {
            "enabled": True,
            "workers": 6,
            "reference_peak_bytes": 300 * MIB,
            "reservation_min_bytes": 100,
            "reservation_max_bytes": 200,
            "reservation_aggregate_bytes": 900,
            "fallback_reason": None,
        },
        "gauge_pairs_reservations_bytes": (200,) * 6,
        "gauge_phase_bytes": 1200,
        "cache_workers": 2,
        "budget_bytes": 1,
        "margin_num": 15,
        "margin_den": 100,
        "cache_footprint_bytes": 1,
    }
    detail = zz._r55_worker_adaptation_detail(facts, [])
    block = detail["gauge_pairs_adaptive"]
    assert block["enabled"] is True
    assert block["workers"] == 6
    assert block["reservation_aggregate_bytes"] == 900
    assert "reservations" not in block


# ---------------------------------------------------------------------------
# 4. Runtime dispatch: order, parity, bounded telemetry, fallbacks, spawn
# ---------------------------------------------------------------------------

def _runtime_plan(
    descs,
    canvas,
    *,
    workers=3,
    budget=8 * GIB,
    conservative=1,
    normalization="sky_mean",
    weighting="noise_variance",
):
    model = zphot.gauge_memory_model(
        canvas,
        descs,
        normalization=normalization,
        weighting=weighting,
    )
    return zphot.gauge_pairs_adaptive_plan(
        model,
        descs,
        canvas,
        requested_workers=int(workers),
        decision_budget_bytes=int(budget),
        conservative_workers=int(conservative),
    )


def _serial_payload(descs, canvas, cache="__unused__"):
    config = ExecutorConfig().science_config()
    gauge, ids = zphot.compute_global_gauge(
        descs, canvas, R19._decode_disk, config, cache, workers=1
    )
    return R19._gauge_payload(gauge, ids)


def test_runtime_reserved_dispatch_preserves_order_and_science(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    assert plan["enabled"] is True, plan["fallback_reason"]

    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=3,
        pairs_plan=plan,
        pairs_budget_bytes=int(plan["budget_bytes"]),
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("reference_index", "ids", "exclusions"):
        assert got[key] == ref[key]
    for key in (
        "coefficients",
        "weights",
        "norm_active",
        "weight_active",
    ):
        np.testing.assert_array_equal(got[key], ref[key])

    block = diag["pairs_adaptive"]
    assert block["enabled"] is True
    assert block["effective_cap"] == 3
    assert 2 <= block["max_concurrent"] <= 3
    assert block["observed_peak_reserved_bytes"] <= plan["budget_bytes"]
    assert block["reservation_min_bytes"] <= block["reservation_max_bytes"]
    assert "reservations" not in block
    assert diag["pairs_effective_workers"] == 3


def test_runtime_disabled_plan_falls_back_to_conservative_workers(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    disabled = _runtime_plan(descs, canvas, workers=8, conservative=1)
    disabled = dict(disabled)
    disabled.update(
        {"enabled": False, "fallback_reason": "no_gain_vs_conservative",
         "conservative_workers": 2, "workers": 2}
    )
    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=8,
        pairs_plan=disabled,
        pairs_budget_bytes=int(disabled["budget_bytes"]),
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    assert diag["pairs_adaptive"]["enabled"] is False
    assert diag["pairs_adaptive"]["fallback_reason"] == "no_gain_vs_conservative"
    assert diag["pairs_effective_workers"] == 2


def test_runtime_swap_credit_clamps_the_reserved_pool_to_one(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=1,  # credited plan: exactly ONE gauge worker
        pairs_plan=plan,
        pairs_budget_bytes=int(plan["budget_bytes"]),
        diagnostics=diag,
    )
    assert R19._gauge_payload(gauge, ids)["reference_index"] is not None
    block = diag["pairs_adaptive"]
    # Rework-1: a single-worker (credit/pin/shrink) run does NOT use the
    # adaptive dispatcher; the historical singleton path runs instead.
    assert block["enabled"] is False
    assert block["fallback_reason"].startswith("runtime_cap_one_conservative")
    assert block["effective_cap"] == 1
    assert block["identity_bound"] is True


def test_runtime_stale_plan_frame_order_fails_closed(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    stale = dict(plan)
    stale["frame_ids"] = list(reversed(plan["frame_ids"]))
    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=3,
        pairs_plan=stale,
        pairs_budget_bytes=int(stale["budget_bytes"]),
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    assert diag["pairs_adaptive"]["enabled"] is False
    assert diag["pairs_adaptive"]["fallback_reason"].startswith(
        "plan_frame_mismatch"
    )
    # An ENABLED plan that fails transport is never trusted for a conservative
    # count: the historical path runs serially.
    assert diag["pairs_effective_workers"] == 1


def test_runtime_cleans_the_reference_files(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    cache = tmp_path / "cache"
    zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(cache),
        workers=3,
        pairs_plan=plan,
        pairs_budget_bytes=int(plan["budget_bytes"]),
    )
    ref_dir = cache / "__gauge__"
    assert not ref_dir.exists() or not any(ref_dir.iterdir())


def _adaptive_spawn_entry(q, descs, canvas, config, plan):
    multiprocessing.set_start_method("spawn", force=True)
    diag = {}
    try:
        gauge, ids = zphot.compute_global_gauge(
            descs,
            canvas,
            R19._decode_disk,
            config,
            None,
            workers=3,
            pairs_plan=plan,
            pairs_budget_bytes=int(plan["budget_bytes"]),
            diagnostics=diag,
        )
        q.put({"status": "ok", **R19._gauge_payload(gauge, ids),
               "diagnostics": diag})
    except BaseException as exc:  # noqa: BLE001
        q.put({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


def test_runtime_spawn_initializer_and_parity(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    config = ExecutorConfig().science_config()
    ref = _serial_payload(descs, canvas)

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(
        target=_adaptive_spawn_entry, args=(q, descs, canvas, config, plan)
    )
    p.start()
    p.join(timeout=300)
    assert p.exitcode == 0, "spawn child crashed"
    assert not q.empty(), "spawn child produced no result"
    payload = q.get()
    assert payload["status"] == "ok", payload.get("error")
    for key in ("reference_index", "ids", "exclusions"):
        assert payload[key] == ref[key]
    for key in (
        "coefficients",
        "weights",
        "norm_active",
        "weight_active",
    ):
        np.testing.assert_array_equal(payload[key], ref[key])
    assert payload["diagnostics"]["pairs_adaptive"]["enabled"] is True
    assert payload["diagnostics"]["executor"] in {"process", "serial", None}


# ---------------------------------------------------------------------------
# 5. Rework-1: explicit cap, credit singleton, identity binding, malformed plans
# ---------------------------------------------------------------------------

def test_explicit_gauge_workers_cap_is_respected_with_the_adaptive_plan(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    bundle = _bundle(descs, canvas, tmp_path, active=True)
    frame_ids = tuple(f.frame_id.logical_path for f in descs)

    def _facts(override):
        return zz._r55_active_facts(
            bundle=bundle,
            cell_ctxs=bundle.cell_ctxs,
            canvas=canvas,
            halo_px=16,
            cache_root=str(tmp_path),
            output_dir=str(tmp_path),
            frame_ids=frame_ids,
            gauge_workers=override,
        )

    pinned = _facts(1)
    plan = bundle.gauge_pairs_plan
    assert int(pinned["gauge_workers"]) == 1
    costs = sorted(pinned["gauge_pairs_reservations_bytes"], reverse=True)
    expected = max(int(plan["reference_peak_bytes"]), int(costs[0]))
    assert int(pinned["gauge_phase_bytes"]) == expected
    assert int(zz._r55_gauge_phase_peak_bytes(pinned)) == expected
    request = next(
        r for r in zz._r55_active_phase_requests(pinned) if r.phase == "gauge"
    )
    assert request.components == {"gauge_sequential_peak_bytes": expected}
    assert int(request.units_in_flight) == 1

    # An override ABOVE the plan cannot grow it either.
    high = _facts(999)
    assert int(high["gauge_workers"]) == int(plan["workers"])

    # A previously SELECTED (shrunk) bundle is never grown back by a later
    # reobserve/rebuild that passes no override.
    shrunk_bundle = replace(bundle, gauge_workers=3)
    shrunk = zz._r55_active_facts(
        bundle=shrunk_bundle,
        cell_ctxs=shrunk_bundle.cell_ctxs,
        canvas=canvas,
        halo_px=16,
        cache_root=str(tmp_path),
        output_dir=str(tmp_path),
        frame_ids=frame_ids,
    )
    assert int(shrunk["gauge_workers"]) == 3


class _CreditSession:
    def __init__(self):
        self.raw = []

    def decision_for_bundle(self, bundle, *, p_gauge_raw):
        self.raw.append(int(p_gauge_raw))
        return SimpleNamespace(granted=True), 1

    def grants_credit(self, decision):
        return True

    def plan_credit(self, decision, *, workers):
        return None


def test_credit_prices_the_adaptive_singleton_with_the_reference_peak(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    bundle = _bundle(descs, canvas, tmp_path, active=True)
    plan = bundle.gauge_pairs_plan
    frame_ids = tuple(f.frame_id.logical_path for f in descs)
    session = _CreditSession()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zz.os, "cpu_count", lambda: 16)
        decision = zz._r55_active_decide(
            bundle=bundle,
            cell_ctxs=bundle.cell_ctxs,
            canvas=canvas,
            halo_px=16,
            cache_root=str(tmp_path),
            output_dir=str(tmp_path),
            frame_ids=frame_ids,
            gauge_credit=session,
        )
    facts = decision.facts
    costs = sorted(facts["gauge_pairs_reservations_bytes"], reverse=True)
    expected = max(
        int(facts["gauge_footprint_bytes"]),
        int(plan["reference_peak_bytes"]),
        int(costs[0]),
    )
    assert facts["gauge_credit_applied"] is True
    assert int(facts["gauge_workers"]) == 1
    assert int(facts["gauge_phase_bytes"]) == expected
    assert int(zz._r55_gauge_phase_peak_bytes(facts)) == expected
    request = next(
        r for r in zz._r55_active_phase_requests(facts) if r.phase == "gauge"
    )
    assert request.components == {"gauge_sequential_peak_bytes": expected}
    # The credit decision was asked for the SAME conservative singleton.
    assert session.raw and session.raw[0] == expected


def test_runtime_identity_rejects_science_switch_mismatch(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    # Plan built for a DIFFERENT normalization/weighting than the run uses.
    plan = _runtime_plan(
        descs,
        canvas,
        workers=3,
        normalization="linear_fit",
        weighting="noise_fwhm",
    )
    assert plan["enabled"] is True
    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=3,
        pairs_plan=plan,
        pairs_budget_bytes=int(plan["budget_bytes"]),
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    block = diag["pairs_adaptive"]
    assert block["enabled"] is False
    assert block["fallback_reason"] == "plan_identity_mismatch_serial_safe"
    assert block["effective_cap"] == 1


def test_runtime_identity_rejects_strict_workload(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    ref_gauge, ref_ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "serial_strict"),
        workers=1,
        bounded_pairs=False,
    )
    ref = R19._gauge_payload(ref_gauge, ref_ids)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=3,
        pairs_plan=plan,
        pairs_budget_bytes=int(plan["budget_bytes"]),
        bounded_pairs=False,
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    block = diag["pairs_adaptive"]
    assert block["enabled"] is False
    assert block["fallback_reason"] == "plan_identity_mismatch_serial_safe"
    assert block["effective_cap"] == 1


def test_runtime_malformed_plan_list_falls_back_without_exception(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=3,
        pairs_plan=["bad"],
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    block = diag["pairs_adaptive"]
    assert block["enabled"] is False
    assert block["fallback_reason"] == "invalid_plan_serial_safe"
    assert block["effective_cap"] == 1


def test_plan_validator_refuses_bool_nan_zero_negative_and_partial(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    identity = plan["identity"]
    frame_ids = plan["frame_ids"]

    def check(bad, reason):
        got = zphot._validate_runtime_pairs_plan(
            bad,
            frame_ids=frame_ids,
            runtime_identity=identity,
            expected_plan=plan,
            trusted_budget_bytes=int(plan["budget_bytes"]),
        )
        assert got[0] == reason, got

    assert zphot._validate_runtime_pairs_plan(
        plan,
        frame_ids=frame_ids,
        runtime_identity=identity,
        expected_plan=plan,
        trusted_budget_bytes=int(plan["budget_bytes"]),
    )[0] is None

    bad = copy.deepcopy(plan)
    bad["workers"] = True
    check(bad, "plan_workers_invalid")

    bad = copy.deepcopy(plan)
    key = frame_ids[0]
    bad["reservations"][key] = float("nan")
    check(bad, "plan_reservation_invalid")

    bad = copy.deepcopy(plan)
    bad["reservations"][key] = 0
    check(bad, "plan_reservation_invalid")

    bad = copy.deepcopy(plan)
    bad["reservations"][key] = -1
    check(bad, "plan_reservation_invalid")

    bad = copy.deepcopy(plan)
    del bad["reservations"][key]
    check(bad, "plan_reservations_incomplete")

    bad = copy.deepcopy(plan)
    bad["peak_bytes"] = int(bad["peak_bytes"]) + 1
    check(bad, "plan_peak_inconsistent")

    bad = copy.deepcopy(plan)
    bad["reservation_aggregate_bytes"] = int(
        bad["reservation_aggregate_bytes"]
    ) + 1
    check(bad, "plan_aggregate_inconsistent")

    got = zphot._validate_runtime_pairs_plan(
        plan,
        frame_ids=list(reversed(frame_ids)),
        runtime_identity=identity,
        expected_plan=plan,
        trusted_budget_bytes=int(plan["budget_bytes"]),
    )
    assert got[0] == "plan_frame_mismatch"


def test_plan_identity_binds_frame_shape_and_wcs_not_only_ids(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    model = zphot.gauge_memory_model(
        canvas, descs, normalization="sky_mean", weighting="noise_variance"
    )
    bboxes = {
        str(f.frame_id.logical_path): zphot._bbox_area(
            zphot._footprint_bbox(f, canvas)
        )
        for f in sorted(descs, key=lambda f: f.frame_id)
    }
    identity = zphot._gauge_plan_identity(
        model, sorted(descs, key=lambda f: f.frame_id), canvas, bboxes
    )
    assert identity == plan["identity"]

    changed_shape = list(descs)
    first = changed_shape[0]
    changed_shape[0] = replace(
        first, shape_hw=(int(first.shape_hw[0]) + 1, int(first.shape_hw[1]))
    )
    shape_identity = zphot._gauge_plan_identity(
        model, sorted(changed_shape, key=lambda f: f.frame_id), canvas, bboxes
    )
    assert shape_identity != identity

    changed_wcs = list(descs)
    first = changed_wcs[0]
    changed_wcs[0] = replace(
        first, wcs_header=str(first.wcs_header) + "\n"
    )
    wcs_identity = zphot._gauge_plan_identity(
        model, sorted(changed_wcs, key=lambda f: f.frame_id), canvas, bboxes
    )
    assert wcs_identity != identity


def test_bundle_plan_identity_matches_runtime_recomputation(tmp_path):
    descs = _hetero_corpus(tmp_path)
    canvas = zg.build_canvas(descs)
    bundle = _bundle(descs, canvas, tmp_path, active=True)
    plan = bundle.gauge_pairs_plan
    assert plan["enabled"] is True
    # The runtime trusted budget is the CURRENT envelope's margin ceiling and
    # must equal the PLAN budget (no stale/raised budget on the normal path).
    assert int(zz._r55_margin_raw_ceiling(
        int(bundle.envelope.budget_bytes)
    )) == int(plan["budget_bytes"])
    model = zphot.gauge_memory_model(
        canvas,
        descs,
        bounded_pairs=True,
        tiled_reference=True,
        normalization="sky_mean",
        weighting="noise_variance",
    )
    ordered = sorted(descs, key=lambda f: f.frame_id)
    runtime_identity = zphot._gauge_plan_identity(
        model,
        ordered,
        canvas,
        {
            str(f.frame_id.logical_path): zphot._bbox_area(
                zphot._footprint_bbox(f, canvas)
            )
            for f in ordered
        },
    )
    # The layout's polygon bbox and the runtime direct projection must agree,
    # and the bundle's model digest must equal the runtime model digest.
    assert runtime_identity == plan["identity"]


# ---------------------------------------------------------------------------
# 6. Rework-2: GV-1/GV-2/GV-3 validator closure
# ---------------------------------------------------------------------------

def test_validator_gv1_reference_and_peak_must_fit_budget(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    identity = plan["identity"]
    ids = plan["frame_ids"]

    bad = copy.deepcopy(plan)
    bad["budget_bytes"] = 10
    bad["reference_peak_bytes"] = 100
    bad["peak_bytes"] = 100
    bad["workers"] = 1
    got = zphot._validate_runtime_pairs_plan(
        bad,
        frame_ids=ids,
        runtime_identity=identity,
        expected_plan=None,
        trusted_budget_bytes=10,
    )
    assert got[0] == "plan_reference_over_budget", got


def test_validator_gv2_frame_ids_are_total_for_both_slots(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    identity = plan["identity"]
    ids = plan["frame_ids"]

    for bad_ids in (7, {"a": 1}, "abcd", None):
        got = zphot._validate_runtime_pairs_plan(
            plan,
            frame_ids=bad_ids,
            runtime_identity=identity,
            expected_plan=None,
            trusted_budget_bytes=int(plan["budget_bytes"]),
        )
        assert got[0] == "plan_frame_ids_invalid", (bad_ids, got)

    for bad_value in (7, {"a": 1}, "abcd", None):
        bad = copy.deepcopy(plan)
        bad["frame_ids"] = bad_value
        got = zphot._validate_runtime_pairs_plan(
            bad,
            frame_ids=ids,
            runtime_identity=identity,
            expected_plan=None,
            trusted_budget_bytes=int(plan["budget_bytes"]),
        )
        assert got[0] == "plan_frame_ids_invalid", (bad_value, got)

    got = zphot._validate_runtime_pairs_plan(
        plan,
        frame_ids=ids,
        runtime_identity=None,
        expected_plan=None,
        trusted_budget_bytes=int(plan["budget_bytes"]),
    )
    assert got[0] == "plan_identity_unavailable"


def test_runtime_gv3_understated_costs_valid_identity_are_refused(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    tampered = copy.deepcopy(plan)
    ids = tampered["frame_ids"]
    k = int(tampered["workers"])
    tampered["reservations"] = {fid: 1 for fid in ids}
    tampered["reference_peak_bytes"] = 1
    tampered["peak_bytes"] = k
    tampered["reservation_aggregate_bytes"] = k
    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, got_ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=k,
        pairs_plan=tampered,
        pairs_budget_bytes=int(plan["budget_bytes"]),
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, got_ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    block = diag["pairs_adaptive"]
    assert block["enabled"] is False
    assert block["fallback_reason"].startswith("plan_rederivation_mismatch")
    assert block["effective_cap"] == 1
    # No reserved dispatch happened for the tampered proof.
    assert int(block.get("max_concurrent") or 0) == 0


def test_runtime_enabled_plan_without_trusted_budget_is_refused(tmp_path):
    descs = R19._build_corpus_disk(tmp_path, n=4)
    canvas = zg.build_canvas(descs)
    plan = _runtime_plan(descs, canvas, workers=3)
    ref = _serial_payload(descs, canvas)
    diag = {}
    gauge, ids = zphot.compute_global_gauge(
        descs,
        canvas,
        R19._decode_disk,
        ExecutorConfig().science_config(),
        str(tmp_path / "cache"),
        workers=3,
        pairs_plan=plan,
        diagnostics=diag,
    )
    got = R19._gauge_payload(gauge, ids)
    for key in ("coefficients", "weights", "norm_active", "weight_active"):
        np.testing.assert_array_equal(got[key], ref[key])
    block = diag["pairs_adaptive"]
    assert block["enabled"] is False
    assert block["fallback_reason"].startswith("plan_budget_untrusted")
    assert block["effective_cap"] == 1
