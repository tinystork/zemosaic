"""ZM-MEMORY-CONTRACT-P3B-SHADOW — T1..T6 focused tests (passive observer).

Covers the passive shadow observer only; it must never touch or change any
admission/reservation/execution/science decision. Probes:

* T1 — frozen V1 identity (MODEL_VERSION + stable coefficient fingerprint);
* T2 — pure/deterministic comparison, correct divergence classification, honest
  counterfactual labelling, explicit+conservative V1 decision rule;
* T3 — default OFF adds only a boolean check; shadow module is not imported by
  any scheduler/admission/execution path; wiring emits without mutating inputs;
* T4 — offline replay reconstructs per-cell comparisons + divergence table from
  manifest/deep-telemetry artifacts (synthetic + real when present);
* T5 — strict calibration/validation separation (per-role divergence table);
* T6 — decision invariance (byte-identical admitted facts ON vs OFF).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic.core.zegrid import memory_contract_v1 as mcv  # noqa: E402
from zemosaic.core.zegrid import shadow_contract as sc  # noqa: E402

MIB = 2 ** 20

# Observed M106 dense-run values (used as ground-truth fixture, never a new
# calibration): N=5 -> 499124224, N=40 -> 941622272, N=64 -> 1215987712.
_OBSERVED_BOUNDS = {
    5: 499124224,
    40: 941622272,
    64: 1215987712,
}


def _descriptor(n=5, patch=(719, 464), tile=128, workers=4, prefetch=0, backend="gpu"):
    return mcv.CellDescriptor(
        n_contributors=n, patch_hw=patch, tile_px=tile,
        storage_profile=mcv.STORAGE_DENSE, backend=backend,
        cache_workers=workers, cells_in_flight=1, prefetch_slots=prefetch,
    )


# ---------------------------------------------------------------------------
# T1 — frozen V1 identity + stable fingerprint
# ---------------------------------------------------------------------------

def test_model_version_is_v1():
    assert mcv.MODEL_VERSION == "v1"


def test_frozen_coefficients_cover_the_calibrated_and_legacy_values():
    required = {
        "process_baseline_bytes",
        "tile_workspace_bytes_per_px_ch_frame",
        "tile_fixed_overhead_bytes",
        "taper_halo_px",
        "worker_owned_peak_bytes",
        "legacy_cache_worker_footprint_bytes",
        "legacy_safety_margin_frac",
        "legacy_fitted_baseline_kib",
        "legacy_fitted_area_coeff_kib_per_px",
        "legacy_fitted_frame_coeff_kib_per_n_px",
    }
    assert required <= set(mcv.FROZEN_COEFFICIENTS)
    # The frozen table mirrors the single-source constants exactly.
    assert mcv.FROZEN_COEFFICIENTS["process_baseline_bytes"] == mcv.PROCESS_BASELINE_BYTES
    assert mcv.FROZEN_COEFFICIENTS["worker_owned_peak_bytes"] == mcv.WORKER_OWNED_PEAK_BYTES


def test_coefficient_fingerprint_is_stable_and_traceable():
    fp = mcv.COEFFICIENT_FINGERPRINT
    assert isinstance(fp, str) and len(fp) == 64
    assert all(c in "0123456789abcdef" for c in fp)
    assert mcv.coefficient_fingerprint() == fp
    # Deterministic across repeated recomputation.
    assert mcv.coefficient_fingerprint() == mcv.coefficient_fingerprint()


def test_coefficient_fingerprint_is_sensitive_to_coefficient_changes(monkeypatch):
    """A mutated coefficient must produce a DIFFERENT fingerprint (never V1)."""
    original = dict(mcv.FROZEN_COEFFICIENTS)
    mutated = dict(original)
    mutated["process_baseline_bytes"] = original["process_baseline_bytes"] + 1
    monkeypatch.setattr(mcv, "FROZEN_COEFFICIENTS", mutated)
    assert mcv.coefficient_fingerprint() != mcv.COEFFICIENT_FINGERPRINT
    monkeypatch.setattr(mcv, "FROZEN_COEFFICIENTS", original)
    assert mcv.coefficient_fingerprint() == mcv.COEFFICIENT_FINGERPRINT


# ---------------------------------------------------------------------------
# T2 — pure/deterministic comparison + divergence + counterfactual labelling
# ---------------------------------------------------------------------------

def test_compare_cell_is_deterministic_and_pure():
    d = _descriptor()
    a = sc.compare_cell(
        d, raw_available_bytes=1928196096, budget_bytes=1735376486,
        current_decision="ACCEPT", current_reservation_bytes=499124224,
    )
    b = sc.compare_cell(
        d, raw_available_bytes=1928196096, budget_bytes=1735376486,
        current_decision="ACCEPT", current_reservation_bytes=499124224,
    )
    assert a.to_dict() == b.to_dict()
    assert json.loads(json.dumps(a.to_dict())) == a.to_dict()
    # The input descriptor is a frozen record: the comparison cannot mutate it
    # and the comparison's own descriptor copy is byte-identical to the input.
    assert a.descriptor == d
    assert b.descriptor == d


def test_v1_reservation_reproduces_observed_bounds():
    for n, expected in _OBSERVED_BOUNDS.items():
        patch = (784, 529) if n > 5 else (719, 464)
        c = sc.compare_cell(
            dict(n_contributors=n, patch_hw=patch, tile_px=128,
                 storage_profile="dense", backend="cpu", cache_workers=4),
            raw_available_bytes=1928196096, budget_bytes=1735376486,
            current_decision="ACCEPT", current_reservation_bytes=expected,
        )
        assert c.v1_reservation_bytes == expected
        assert c.v1.consumer_bound_bytes == expected


def test_v1_decision_rule_is_explicit_and_conservative():
    # Big budget -> ACCEPT; tiny budget -> REFUSE (same reservation).
    d = _descriptor()
    accept = sc.compare_cell(
        d, raw_available_bytes=10_000_000_000, budget_bytes=9_000_000_000,
        current_decision="ACCEPT", current_reservation_bytes=499124224,
    )
    assert accept.v1_decision == sc.DECISION_ACCEPT
    assert accept.divergence == sc.DIVERGENCE_ACCEPT_ACCEPT
    refuse = sc.compare_cell(
        d, raw_available_bytes=100_000_000, budget_bytes=90_000_000,
        current_decision="REFUSE", current_reservation_bytes=None,
    )
    assert refuse.v1_decision == sc.DECISION_REFUSE
    assert refuse.divergence == sc.DIVERGENCE_REFUSE_REFUSE
    # The binding limit is named in the decision reason.
    assert "v1_host_peak" in refuse.v1_decision_reason
    assert "budget" in refuse.v1_decision_reason


def test_divergence_classification_all_four_quadrants():
    assert sc.classify_divergence("ACCEPT", "ACCEPT") == sc.DIVERGENCE_ACCEPT_ACCEPT
    assert sc.classify_divergence("ACCEPT", "REFUSE") == sc.DIVERGENCE_ACCEPT_REFUSE
    assert sc.classify_divergence("REFUSE", "ACCEPT") == sc.DIVERGENCE_REFUSE_ACCEPT
    assert sc.classify_divergence("REFUSE", "REFUSE") == sc.DIVERGENCE_REFUSE_REFUSE


def test_refuse_to_accept_counterfactual_is_explicitly_labelled():
    # Current REFUSEs (no reservation), V1 ACCEPTs under the same budget.
    d = _descriptor(n=5, patch=(719, 464))
    c = sc.compare_cell(
        d, raw_available_bytes=1_000_000_000, budget_bytes=900_000_000,
        current_decision="REFUSE", current_reservation_bytes=None,
        current_reason="AdmissionExhausted",
    )
    # V1 bound (499124224) fits 900_000_000 -> V1 accepts.
    assert c.v1_decision == sc.DECISION_ACCEPT
    assert c.divergence == sc.DIVERGENCE_REFUSE_ACCEPT
    assert c.counterfactual_label == sc.COUNTERFACTUAL_LABEL
    # And the label is carried in the durable record.
    assert c.to_dict()["counterfactual_label"] == sc.COUNTERFACTUAL_LABEL


def test_v1_vram_is_residual_unknown_and_current_vram_carried():
    c = sc.compare_cell(
        _descriptor(), raw_available_bytes=1_000_000_000, budget_bytes=900_000_000,
        current_decision="ACCEPT", current_reservation_bytes=499124224,
        vram_budget_bytes=1845559296, current_vram_reservation_bytes=123456,
    )
    assert c.v1_vram_model == sc.V1_VRAM_MODEL
    assert c.to_dict()["v1_vram_model"] == sc.V1_VRAM_MODEL
    assert c.current_vram_reservation_bytes == 123456
    assert c.resource_state.vram_budget_bytes == 1845559296


def test_qualification_summary_counts_components():
    p = mcv.predict_memory(_descriptor())
    summary = sc.qualification_summary(p)
    assert (
        summary["qualified"]
        + summary["partially_qualified"]
        + summary["residual_unknown"]
        == len(p.components)
    )
    # producer_consumer_overlap is residual; cache_workers is partially qualified.
    assert summary["residual_unknown"] >= 1
    assert summary["partially_qualified"] >= 1


# ---------------------------------------------------------------------------
# T3 — default OFF + no import on decision paths + wiring never mutates
# ---------------------------------------------------------------------------

def test_shadow_contract_disabled_by_default(monkeypatch):
    monkeypatch.delenv(sc.ENV_VAR, raising=False)
    assert sc.shadow_contract_enabled() is False


def test_shadow_contract_env_switch(monkeypatch):
    monkeypatch.setenv(sc.ENV_VAR, "1")
    assert sc.shadow_contract_enabled() is True
    monkeypatch.setenv(sc.ENV_VAR, "off")
    assert sc.shadow_contract_enabled() is False


def test_storage_profile_to_v1_distinguishes_bounded_source_and_cache():
    assert sc.storage_profile_to_v1("bounded_source") == mcv.STORAGE_BOUNDED_SOURCE
    assert sc.storage_profile_to_v1("bounded_cache") == mcv.STORAGE_BOUNDED_CACHE
    assert sc.storage_profile_to_v1("dense") == mcv.STORAGE_DENSE
    assert sc.storage_profile_to_v1(None) == mcv.STORAGE_DENSE


def test_storage_profile_to_v1_disambiguates_ambiguous_bounded_via_provider():
    # Windowed (source-backed) -> bounded_source.
    assert (
        sc.storage_profile_to_v1("bounded", provider_hint="WindowedCanonicalProvider")
        == mcv.STORAGE_BOUNDED_SOURCE
    )
    # Aligned-cache bounded -> bounded_cache.
    assert (
        sc.storage_profile_to_v1("bounded", provider_hint="BoundedMemmapCanonicalProvider")
        == mcv.STORAGE_BOUNDED_CACHE
    )


def test_storage_profile_to_v1_ambiguous_bounded_fails_closed_without_hint():
    # The defect was a silent cache default; now a missing hint must fail closed.
    with pytest.raises(ValueError):
        sc.storage_profile_to_v1("bounded")
    with pytest.raises(ValueError):
        sc.storage_profile_to_v1("bounded", provider_hint="SomeUnknownProvider")


def test_shadow_module_not_imported_by_decision_paths():
    decision_modules = [
        "scheduler.py", "executor.py", "execution.py", "parallel.py",
        "ram_contract.py", "auto_layout.py", "admission.py",
    ]
    core = REPO_ROOT / "src" / "zemosaic" / "core" / "zegrid"
    for name in decision_modules:
        path = core / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        assert "shadow_contract" not in text, f"{name} must not import shadow_contract"
    # The only importer is the product orchestrator (lazy, guarded, read-only).
    mode_text = (
        REPO_ROOT / "src" / "zemosaic" / "zemosaic_zegrid_mode.py"
    ).read_text(encoding="utf-8")
    assert "from .core.zegrid import shadow_contract" in mode_text


def _recording_recorder():
    events = []

    class Recorder:
        def emit(self, event, **facts):
            events.append((event, dict(facts)))

    return Recorder(), events


def test_wiring_emits_without_mutating_admitted_facts(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    class Patch:
        patch_shape_hw = (719, 464)

    class Mem:
        patch_ids = ["f1", "f2", "f3", "f4", "f5"]

    class Cell:
        cell_id = "r0000c0000"

    cell_ctxs = [(0, 0, Cell(), Patch(), Mem())]
    cell_specs = [(None,) * 7]
    # The historical 8-tuple aligned-cache task (NOT a windowed 9-tuple).
    cell_tasks = [("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid")]
    reservations = {"r0000c0000": 499124224}
    envelope = SimpleNamespace(prefetch_units=0)
    bundle = SimpleNamespace(
        storage_profile="dense",
        envelope=envelope,
        gpu_device_workspace_bytes=123456,
        cell_reservations=reservations,
    )
    recorder, events = _recording_recorder()

    before = json.dumps(reservations, sort_keys=True)
    zz._emit_shadow_contract_observations(
        recorder, bundle, cell_ctxs, cell_specs, cell_tasks,
        available_now=1928196096, per_cell_budget=1735376486,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=128,
        effective_backend="gpu", gpu_ctx={"vram_budget_bytes": 1845559296},
    )
    after = json.dumps(reservations, sort_keys=True)
    # Admitted facts are byte-identical (observer never mutates them).
    assert before == after
    assert bundle.cell_reservations == {"r0000c0000": 499124224}
    assert envelope.prefetch_units == 0
    # One bounded shadow_contract event was emitted with the right facts.
    assert len(events) == 1
    assert events[0][0] == "shadow_contract"
    facts = events[0][1]
    assert facts["cell_id"] == "r0000c0000"
    assert facts["current_decision"] == "ACCEPT"
    assert facts["current_reservation_bytes"] == 499124224
    assert facts["v1_reservation_bytes"] == 499124224
    assert facts["divergence"] == "ACCEPT/ACCEPT"
    assert facts["v1_vram_model"] == "residual-unknown"


def test_wiring_labels_source_backed_9tuple_cell_as_bounded_source():
    """A source-backed (windowed) product cell must be labelled bounded_source."""
    from zemosaic import zemosaic_zegrid_mode as zz

    class Patch:
        patch_shape_hw = (719, 464)

    class Mem:
        patch_ids = ["f1", "f2", "f3", "f4", "f5"]

    class Cell:
        cell_id = "r0000c0000"

    cell_ctxs = [(0, 0, Cell(), Patch(), Mem())]
    cell_specs = [(None,) * 7]
    # The 9-tuple source-backed task: task[8] == windowed_sources_v1.
    cell_tasks = [
        ("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid",
         zz._CELL_INPUT_WINDOWED)
    ]
    reservations = {"r0000c0000": 499124224}
    envelope = SimpleNamespace(prefetch_units=0)
    bundle = SimpleNamespace(
        storage_profile="bounded",
        envelope=envelope,
        gpu_device_workspace_bytes=None,
        cell_reservations=reservations,
    )
    recorder, events = _recording_recorder()
    zz._emit_shadow_contract_observations(
        recorder, bundle, cell_ctxs, cell_specs, cell_tasks,
        available_now=1928196096, per_cell_budget=1735376486,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=None,
        effective_backend="cpu", gpu_ctx={},
    )
    assert len(events) == 1
    assert events[0][0] == "shadow_contract"
    facts = events[0][1]
    assert facts["storage_profile"] == mcv.STORAGE_BOUNDED_SOURCE
    assert facts["divergence"] in sc.DIVERGENCES


def test_shadow_off_adds_only_a_boolean_check(monkeypatch):
    """OFF -> a single env-read boolean check; no import side effect."""
    monkeypatch.delenv(sc.ENV_VAR, raising=False)
    import os
    # The OFF predicate is a pure env read (no allocation, no prediction).
    before = sorted(os.environ.keys())
    assert sc.shadow_contract_enabled() is False
    after = sorted(os.environ.keys())
    assert before == after


# ---------------------------------------------------------------------------
# T4/T5 — offline replay + calibration/validation separation
# ---------------------------------------------------------------------------

def _synthetic_manifest(nx=2, ny=2):
    cells = []
    for r in range(ny):
        for c in range(nx):
            n = 5
            cells.append({
                "cell_id": f"r{r:04d}c{c:04d}",
                "status": "complete",
                "mode": "stream",
                "n_contributors": n,
                "patch_shape_hw": [719, 464],
                "backend_used": "gpu",
                "bound_bytes": _OBSERVED_BOUNDS[n],
            })
    return {
        "schema": "zemosaic-zegrid-r7-manifest-v1",
        "cells": cells,
        "storage": {"effective": "dense"},
        "cpu_streaming": {"selected_tile_size": 128},
        "r55_scheduler": {"run_id": "test-run-id"},
        "ram_contract": {
            "plan_observation": {
                "raw_available_bytes": 1928196096,
                "factor_num": 9,
                "factor_den": 10,
                "budget_bytes": 1735376486,
            },
            "admission_history": [{
                "cells_in_flight": 1,
                "cache_workers_per_cell": 4,
                "prefetch_units": 0,
            }],
        },
        "gpu": {"vram_budget_bytes": 1845559296},
    }


def test_offline_replay_reconstructs_comparisons_and_table():
    result = sc.replay_manifest_comparisons(
        _synthetic_manifest(), run_id="test-run-id",
        calibration_run_ids=["test-run-id"],
    )
    assert result.run_id == "test-run-id"
    assert len(result.comparisons) == 4
    table = result.divergence_table
    assert table.total == 4
    assert table.counts == {
        "ACCEPT/ACCEPT": 4, "ACCEPT/REFUSE": 0,
        "REFUSE/ACCEPT": 0, "REFUSE/REFUSE": 0,
    }
    assert table.counterfactual_count == 0
    # Calibration role was tagged from the run id.
    assert all(c.data_role == sc.DATA_ROLE_CALIBRATION for c in result.comparisons)


def test_offline_replay_labels_source_backed_cell_as_bounded_source():
    """A bounded manifest + WindowedCanonicalProvider consumer event -> source."""
    manifest = _synthetic_manifest(nx=1, ny=1)
    manifest["storage"]["effective"] = "bounded"
    cid = manifest["cells"][0]["cell_id"]
    deep_events = [
        {"event": "consumer_start", "data": {
            "cell_id": cid, "n_frames": 5, "patch_hw": "719x464",
            "tile_px": 128, "storage_profile": "bounded",
            "planned_provider": "WindowedCanonicalProvider",
        }},
    ]
    result = sc.replay_manifest_comparisons(manifest, deep_events=deep_events)
    assert len(result.comparisons) == 1
    comparison = result.comparisons[0]
    assert comparison.descriptor.storage_profile == mcv.STORAGE_BOUNDED_SOURCE
    # Bounded V1 residency: 2 frames (not N), zero rejection plane.
    dense = mcv.predict_memory(mcv.CellDescriptor(
        n_contributors=5, patch_hw=(719, 464), tile_px=128,
        storage_profile=mcv.STORAGE_DENSE, backend="gpu", cache_workers=4,
    ))
    assert comparison.v1_reservation_bytes < dense.consumer_bound_bytes
    rejection = next(
        c for c in comparison.v1.components if c.name == "rejection_mask"
    )
    assert rejection.bytes == 0


def test_offline_replay_labels_aligned_cache_cell_as_bounded_cache():
    """Bounded + BoundedMemmapCanonicalProvider consumer event -> cache."""
    manifest = _synthetic_manifest(nx=1, ny=1)
    manifest["storage"]["effective"] = "bounded"
    cid = manifest["cells"][0]["cell_id"]
    deep_events = [
        {"event": "consumer_start", "data": {
            "cell_id": cid, "n_frames": 5, "patch_hw": "719x464",
            "tile_px": 128, "storage_profile": "bounded",
            "planned_provider": "BoundedMemmapCanonicalProvider",
        }},
    ]
    result = sc.replay_manifest_comparisons(manifest, deep_events=deep_events)
    assert result.comparisons[0].descriptor.storage_profile == mcv.STORAGE_BOUNDED_CACHE


def test_replay_separates_calibration_from_validation():
    calib = sc.replay_manifest_comparisons(
        _synthetic_manifest(), run_id="calib-run",
        calibration_run_ids=["calib-run"], validation_run_ids=["val-run"],
    )
    valid = sc.replay_manifest_comparisons(
        _synthetic_manifest(), run_id="val-run",
        calibration_run_ids=["calib-run"], validation_run_ids=["val-run"],
    )
    assert all(c.data_role == sc.DATA_ROLE_CALIBRATION for c in calib.comparisons)
    assert all(c.data_role == sc.DATA_ROLE_VALIDATION for c in valid.comparisons)
    assert calib.divergence_table.by_role["calibration"]["ACCEPT/ACCEPT"] == 4
    assert valid.divergence_table.by_role["validation"]["ACCEPT/ACCEPT"] == 4


def test_build_divergence_table_per_role_and_counterfactual():
    d = _descriptor(n=5, patch=(719, 464))
    comps = [
        sc.compare_cell(
            d, raw_available_bytes=1_000_000_000, budget_bytes=900_000_000,
            current_decision="ACCEPT", current_reservation_bytes=499124224,
            data_role="calibration",
        ),
        sc.compare_cell(
            d, raw_available_bytes=1_000_000_000, budget_bytes=900_000_000,
            current_decision="REFUSE", current_reservation_bytes=None,
            current_reason="AdmissionExhausted", data_role="validation",
        ),
    ]
    table = sc.build_divergence_table(comps)
    assert table.total == 2
    assert table.counts["ACCEPT/ACCEPT"] == 1
    assert table.counts["REFUSE/ACCEPT"] == 1
    assert table.counterfactual_count == 1
    assert table.by_role["calibration"]["ACCEPT/ACCEPT"] == 1
    assert table.by_role["validation"]["REFUSE/ACCEPT"] == 1


def test_telemetry_facts_are_all_scalars():
    c = sc.compare_cell(
        _descriptor(), raw_available_bytes=1_000_000_000, budget_bytes=900_000_000,
        current_decision="ACCEPT", current_reservation_bytes=499124224,
    )
    facts = sc.telemetry_facts(c, cell_id="r0000c0000")
    assert facts["patch_hw"] == "719x464"
    assert facts["coefficient_fingerprint"] == mcv.COEFFICIENT_FINGERPRINT
    for key, value in facts.items():
        assert value is None or isinstance(value, (bool, int, float, str)), key


# ---------------------------------------------------------------------------
# Real-artifact replay (when the M106 observation data is present on this host)
# ---------------------------------------------------------------------------

_M106 = Path("/home/tristan/M106/OUT")


@pytest.mark.skipif(
    not (_M106 / "intru_expanded" / "zegrid_manifest.json").exists()
    or not (_M106 / "run_id" / "zegrid_manifest.json").exists(),
    reason="M106 observation artifacts not present on this host",
)
def test_offline_replay_runs_on_real_intru_expanded_and_run_id():
    for name in ("intru_expanded", "run_id"):
        manifest = json.loads(
            (_M106 / name / "zegrid_manifest.json").read_text(encoding="utf-8")
        )
        result = sc.replay_manifest_comparisons(
            manifest,
            calibration_run_ids=[],  # intru_expanded fed V1; run_id is validation
            validation_run_ids=["run_id-validation"],
        )
        assert result.comparisons
        table = result.divergence_table
        # All observed runs were ACCEPTed by the current contract; V1 reproduces
        # the reservation byte-for-byte so no REFUSE counterfactual may appear.
        assert table.counts["ACCEPT/ACCEPT"] == table.total
        assert table.counterfactual_count == 0
        for c in result.comparisons:
            assert c.v1_reservation_bytes == c.current.reservation_bytes
