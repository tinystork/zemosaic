"""ZM-ZEGRID-V2-NATIVE-SHADOW — focused tests for the passive V2 integration.

Covers the ONE bounded native integration: the per-cell tile fix (no global
tile leaked across cells), the frozen V2 wired PASSIVELY alongside V1 through
the SAME immutable shared snapshot, and the PLAN/ADMIT/RUN + revision /
comparability semantics.

Probes:

* frozen V2 identity (version + coefficient fingerprint) and honest UNKNOWN /
  REFUSE behaviour (no manufactured ACCEPT);
* per-cell HETEROGENEOUS tiles (312 vs 80) — the global-tile-before-loop defect;
* worker cap vs actual population, provider/sink/backend facts;
* ADMIT vs RUN phase, V0-different-phase => not-comparable, revision preserved;
* OFF adds only a boolean check and imports no V2 module; observer exception is
  contained; bounded record count;
* a SMALL real product-entry witness (routine corpus) where the actual
  observer hooks execute and emit ADMIT + RUN shadow events.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic.core.zegrid import memory_contract_v1 as mcv1  # noqa: E402
from zemosaic.core.zegrid import memory_contract_v2 as mcv2  # noqa: E402
from zemosaic.core.zegrid import native_shadow as znsh  # noqa: E402
from zemosaic.core.zegrid import shadow_contract as sc  # noqa: E402

MIB = 2 ** 20

TOOL = (
    REPO_ROOT / "tools" / "zegrid_routine" / "make_routine_corpus.py"
)
# The routine corpus (12 frames, 384px) with the PINNED 3x1 layout + the BOUNDED
# storage profile streams at ~437 MiB, so it plans comfortably and DETERMINISTICALLY
# (no RAM-sensitive auto-layout). We still skip honestly below a safe margin on
# this RAM-constrained host (never fake a PASS).
_WITNESS_MIN_AVAILABLE_BYTES = 550 * MIB




def _recording_recorder():
    events = []

    class Recorder:
        def emit(self, event, **facts):
            events.append((event, dict(facts)))

    return Recorder(), events


def _dense_bundle(*, reservations, profile="dense", prefetch=0):
    envelope = SimpleNamespace(
        prefetch_units=prefetch, factor_num=9, factor_den=10
    )
    return SimpleNamespace(
        storage_profile=profile,
        envelope=envelope,
        gpu_device_workspace_bytes=None,
        cell_reservations=reservations,
    )


def _cell(cid):
    class Cell:
        cell_id = cid

    return Cell()


def _patch(hw):
    class Patch:
        patch_shape_hw = hw

    return Patch()


def _mem(n=5):
    class Mem:
        patch_ids = [f"f{i}" for i in range(n)]

    return Mem()


# ---------------------------------------------------------------------------
# T1 — frozen V2 identity + honest decisions (no manufactured ACCEPT)
# ---------------------------------------------------------------------------

def test_v2_model_version_and_fingerprint_are_frozen_and_distinct():
    assert mcv2.MODEL_VERSION == "v2"
    assert mcv2.COEFFICIENT_FINGERPRINT != mcv1.COEFFICIENT_FINGERPRINT
    assert mcv2.coefficient_fingerprint() == mcv2.COEFFICIENT_FINGERPRINT
    # The exact frozen identity this implementation ships (durable traceability).
    assert (
        mcv2.COEFFICIENT_FINGERPRINT
        == "b789e5d21dc01b7ba8faf8ff7a6fddafc443502c506577ccfcf2cd7fb7fd6d01"
    )


def test_v2_never_manufactures_accept_with_residual_or_unknown():
    d = mcv2.CellDescriptor(
        n_contributors=5, patch_hw=(719, 464), tile_px=128,
        storage_profile=mcv1.STORAGE_DENSE, backend=mcv1.BACKEND_CPU,
        cache_workers=4, platform=mcv2.PLATFORM_LINUX,
    )
    p = mcv2.predict_memory(d)
    # producer_consumer_overlap is residual => overall qualification is not
    # qualified => full_host_decision can never be ACCEPT.
    assert p.overall_qualification != mcv2.QUALIFIED
    assert mcv2.full_host_decision(p, 10_000_000_000) == mcv2.DECISION_UNKNOWN
    # Device memory is explicitly not modelled.
    assert mcv2.device_decision(p) == mcv2.DECISION_UNKNOWN


def test_v2_windows_and_out_of_domain_worker_forecast_are_unknown():
    windows = mcv2.CellDescriptor(
        n_contributors=5, patch_hw=(719, 464), tile_px=128,
        storage_profile=mcv1.STORAGE_DENSE, backend=mcv1.BACKEND_CPU,
        cache_workers=4, platform=mcv2.PLATFORM_WINDOWS,
    )
    pw = mcv2.predict_memory(windows)
    assert pw.producer_owned_forecast_bytes is None
    # tile 80 is outside the documented Linux calibration domain.
    out_domain = mcv2.CellDescriptor(
        n_contributors=5, patch_hw=(719, 464), tile_px=80,
        storage_profile=mcv1.STORAGE_DENSE, backend=mcv1.BACKEND_CPU,
        cache_workers=4, platform=mcv2.PLATFORM_LINUX,
    )
    po = mcv2.predict_memory(out_domain)
    assert po.producer_owned_forecast_bytes is None
    assert "tile_px" in mcv2.linux_worker_owned_domain_reason(out_domain)


# ---------------------------------------------------------------------------
# T2 — ONE immutable shared context; V1 + V2 from the SAME snapshot
# ---------------------------------------------------------------------------

def _ctx(**overrides):
    base = dict(
        cell_id="r0000c0000", n_contributors=5, patch_hw=(719, 464),
        tile_px=128, tile_provenance=znsh.TILE_ADMITTED,
        storage_profile=mcv1.STORAGE_DENSE, backend=mcv1.BACKEND_CPU,
        cache_workers=None, worker_cap=4, cells_in_flight=1,
        prefetch_slots=0, halo_px=9, platform=mcv2.PLATFORM_LINUX,
        raw_available_bytes=1928196096, budget_bytes=1735376486,
        margin_num=9, margin_den=10, vram_budget_bytes=None,
        v0_decision="ACCEPT", v0_reservation_bytes=499124224,
        v0_reason="reserved (mode=stream)", v0_vram_reservation_bytes=None,
        v0_phase=znsh.PHASE_ADMIT, phase=znsh.PHASE_ADMIT,
        context_id="ctx", revision=0,
        v0_context_id="ctx", v0_revision=0,
    )
    base.update(overrides)
    return znsh.ShadowCellContext(**base)


def test_shared_context_feeds_same_tile_and_facts_to_v1_and_v2():
    ctx = _ctx()
    cmp = znsh.build_shadow_comparison(ctx)
    assert cmp.v1.descriptor.tile_px == 128
    assert cmp.v2.descriptor.tile_px == 128
    assert cmp.v1.descriptor.n_contributors == cmp.v2.descriptor.n_contributors == 5
    assert cmp.v1.descriptor.patch_hw == cmp.v2.descriptor.patch_hw == (719, 464)
    # V1 is the existing counterfactual; V2 is a distinct model.
    assert cmp.v1.resource_state.budget_bytes == 1735376486
    assert cmp.v2_decision in mcv2.DECISIONS
    assert cmp.v2_device_decision == mcv2.DECISION_UNKNOWN
    # Comparable: V0 decided at ADMIT and this is the ADMIT snapshot.
    assert cmp.comparability == znsh.COMPARABLE
    assert cmp.not_comparable_reason is None


def test_telemetry_facts_are_bounded_scalars_and_carry_v2():
    cmp = znsh.build_shadow_comparison(_ctx())
    facts = znsh.shadow_telemetry_facts(cmp, cell_id="r0000c0000")
    for key, value in facts.items():
        assert value is None or isinstance(value, (bool, int, float, str)), key
    assert facts["model_version"] == "v1"
    assert facts["v2_model_version"] == "v2"
    assert facts["v2_decision"] in mcv2.DECISIONS
    assert facts["v2_device_decision"] == "UNKNOWN"
    assert facts["phase"] == "ADMIT"
    assert facts["comparability"] == "comparable"


# ---------------------------------------------------------------------------
# T3 — per-cell HETEROGENEOUS tiles (the global-tile-before-loop defect)
# ---------------------------------------------------------------------------

def test_per_cell_heterogeneous_tiles_override_global():
    from zemosaic import zemosaic_zegrid_mode as zz

    cell_ctxs = [
        (0, 0, _cell("r0000c0000"), _patch((700, 500)), _mem(5)),
        (0, 1, _cell("r0000c0001"), _patch((200, 200)), _mem(5)),
    ]
    cell_specs = [(None,) * 7, (None,) * 7]
    cell_tasks = [
        ("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid"),
        ("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid"),
    ]
    bundle = _dense_bundle(
        reservations={"r0000c0000": 499124224, "r0000c0001": 99999999}
    )
    recorder, events = _recording_recorder()
    zz._emit_shadow_contract_observations(
        recorder, bundle, cell_ctxs, cell_specs, cell_tasks,
        available_now=1928196096, per_cell_budget=1735376486,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=128,
        effective_backend="cpu", gpu_ctx={},
        per_cell_tiles={"r0000c0000": 312, "r0000c0001": 80},
    )
    assert len(events) == 2
    by_cell = {f["cell_id"]: f for _, f in events}
    assert by_cell["r0000c0000"]["tile_px"] == 312
    assert by_cell["r0000c0001"]["tile_px"] == 80
    assert by_cell["r0000c0000"]["tile_scope"] == znsh.TILE_SCOPE_PER_CELL
    assert by_cell["r0000c0001"]["tile_scope"] == znsh.TILE_SCOPE_PER_CELL
    # The two cells must NOT share the same global tile.
    assert by_cell["r0000c0000"]["tile_px"] != by_cell["r0000c0001"]["tile_px"]


def test_admitted_per_cell_tiles_derived_from_authoritative_plan():
    from zemosaic import zemosaic_zegrid_mode as zz

    # The per-cell plan the GPU workers consume (two heterogeneous tiles).
    class Entry:
        def __init__(self, cid, tile):
            self.cell_id = cid
            self.tile_px = tile

    class Decision:
        percell_entries = (Entry("r0000c0000", 312), Entry("r0000c0001", 80))

    tiles = zz._shadow_admitted_per_cell_tiles(Decision())
    assert tiles == {"r0000c0000": 312, "r0000c0001": 80}
    # A homogeneous base plan (no per-Cell plan) yields an EMPTY map, so the
    # global fallback stays honest (never a fabricated per-Cell tile).
    assert zz._shadow_admitted_per_cell_tiles(None) == {}
    assert zz._shadow_admitted_per_cell_tiles(SimpleNamespace()) == {}


def test_admitted_per_cell_workspace_derived_from_typed_entries():
    from zemosaic import zemosaic_zegrid_mode as zz

    class Entry:
        def __init__(self, cid, tile, peak):
            self.cell_id = cid
            self.tile_px = tile
            self.device_peak_bytes = peak

    class Decision:
        percell_entries = (
            Entry("r0000c0000", 247, 165992704),
            Entry("r0000c0001", 255, 206442304),
            Entry("r0000c0002", 233, 218837824),
            Entry("r0000c0003", 248, 240070048),
        )

    ws = zz._shadow_admitted_per_cell_workspace(Decision())
    assert ws == {
        "r0000c0000": 165992704, "r0000c0001": 206442304,
        "r0000c0002": 218837824, "r0000c0003": 240070048,
    }
    # Homogeneous plan -> empty map (global reference labelled separately).
    assert zz._shadow_admitted_per_cell_workspace(None) == {}
    assert zz._shadow_admitted_per_cell_workspace(SimpleNamespace()) == {}


def test_global_tile_is_labelled_global_not_fabricated_per_cell():
    from zemosaic import zemosaic_zegrid_mode as zz

    cell_ctxs = [
        (0, 0, _cell("r0000c0000"), _patch((719, 464)), _mem(5)),
        (0, 1, _cell("r0000c0001"), _patch((719, 464)), _mem(5)),
    ]
    cell_specs = [(None,) * 7, (None,) * 7]
    cell_tasks = [
        ("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid"),
        ("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid"),
    ]
    bundle = _dense_bundle(
        reservations={"r0000c0000": 499124224, "r0000c0001": 499124224}
    )
    recorder, events = _recording_recorder()
    zz._emit_shadow_contract_observations(
        recorder, bundle, cell_ctxs, cell_specs, cell_tasks,
        available_now=1928196096, per_cell_budget=1735376486,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=128,
        effective_backend="cpu", gpu_ctx={},
    )
    assert len(events) == 2
    for _, f in events:
        assert f["tile_px"] == 128
        assert f["tile_scope"] == znsh.TILE_SCOPE_GLOBAL
        assert f["tile_provenance"] == znsh.TILE_ADMITTED


# ---------------------------------------------------------------------------
# T4 — worker cap vs actual, provider/sink/backend facts
# ---------------------------------------------------------------------------

def test_worker_cap_and_actual_population_are_distinct():
    ctx = _ctx(worker_cap=4, cache_workers=None)
    facts = znsh.shadow_telemetry_facts(znsh.build_shadow_comparison(ctx))
    assert facts["worker_cap"] == 4
    assert facts["cache_workers_actual"] is None
    # The model sees the CAP (historical shadow semantics), never a fabricated
    # actual population.
    assert facts["cache_workers"] == 4


def test_provider_sink_backend_facts_are_carried():
    ctx = _ctx(
        backend=mcv1.BACKEND_GPU, provider="MemmapCanonicalProvider",
        sink="dense_rejection_mask",
    )
    facts = znsh.shadow_telemetry_facts(znsh.build_shadow_comparison(ctx))
    assert facts["backend"] == "gpu"
    assert facts["provider"] == "MemmapCanonicalProvider"
    assert facts["sink"] == "dense_rejection_mask"


# ---------------------------------------------------------------------------
# T5 — phase / revision / comparability; shrink tile never stale
# ---------------------------------------------------------------------------

def test_run_phase_is_not_comparable_when_v0_decided_at_admit():
    ctx = _ctx(
        tile_px=32, tile_provenance=znsh.TILE_EXECUTED,
        phase=znsh.PHASE_RUN, v0_phase=znsh.PHASE_ADMIT,
    )
    cmp = znsh.build_shadow_comparison(ctx)
    assert cmp.comparability == znsh.NOT_COMPARABLE
    assert "ADMIT" in cmp.not_comparable_reason
    facts = znsh.shadow_telemetry_facts(cmp)
    assert facts["comparability"] == "not_comparable"
    assert facts["source_phase"] == "ADMIT"
    assert facts["phase"] == "RUN"


def test_revision_is_preserved_across_snapshots():
    r0 = znsh.build_shadow_comparison(_ctx(revision=0))
    r1 = znsh.build_shadow_comparison(_ctx(revision=1, tile_px=32))
    assert znsh.shadow_telemetry_facts(r0)["revision"] == 0
    assert znsh.shadow_telemetry_facts(r1)["revision"] == 1
    # A new revision must not mutate the old comparison (both frozen records).
    assert r0.context.revision == 0
    assert r1.context.revision == 1


def test_run_observer_uses_new_tile_after_shrink_not_stale(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import deep_telemetry as zdeep

    events = []

    class Recorder:
        def emit(self, event, **facts):
            events.append((event, dict(facts)))

    monkeypatch.setattr(zdeep, "current", lambda: Recorder())
    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    zz._set_shadow_run_context({
        "raw_available_bytes": 1928196096,
        "budget_bytes": 1735376486,
        "margin_num": 9, "margin_den": 10,
        "vram_budget_bytes": None,
        "v0_vram_reservation_bytes": None,
        "backend": "gpu", "cells_in_flight": 1, "worker_cap": 4,
        "cache_workers_actual": None, "prefetch_slots": 0,
        "platform": "linux", "context_id": "ctx", "revision": 0,
        "grid_halo_px": None,
        "cell_reservations": {"r0000c0000": 499124224},
    })
    zz._emit_shadow_run_observation(
        cell_id="r0000c0000", tile_px=128, storage_profile="dense",
        n_frames=5, patch_hw=[719, 464], backend="gpu",
        planned_provider="MemmapCanonicalProvider",
        planned_sink="dense_rejection_mask", mode="stream", bound=499124224,
    )
    # SHRINK: the same cell runs again with a smaller effective tile.
    zz._emit_shadow_run_observation(
        cell_id="r0000c0000", tile_px=32, storage_profile="dense",
        n_frames=5, patch_hw=[719, 464], backend="gpu",
        planned_provider="MemmapCanonicalProvider",
        planned_sink="dense_rejection_mask", mode="stream", bound=499124224,
    )
    assert len(events) == 2
    assert events[0][1]["tile_px"] == 128
    # The post-shrink RUN snapshot carries the NEW tile, never the stale 128.
    assert events[1][1]["tile_px"] == 32
    assert events[1][1]["tile_provenance"] == "executed"
    assert events[1][1]["phase"] == "RUN"
    assert events[1][1]["comparability"] == "not_comparable"


# ---------------------------------------------------------------------------
# T6 — OFF/ON import probes + exception containment + bounded record count
# ---------------------------------------------------------------------------

def test_off_path_imports_no_v2_module(monkeypatch):
    monkeypatch.delenv("ZEMOSAIC_SHADOW_CONTRACT", raising=False)
    for mod in (
        "zemosaic.core.zegrid.native_shadow",
        "zemosaic.core.zegrid.memory_contract_v2",
    ):
        sys.modules.pop(mod, None)
    from zemosaic import zemosaic_zegrid_mode as zz

    assert zz._shadow_contract_enabled() is False
    assert "zemosaic.core.zegrid.memory_contract_v2" not in sys.modules
    assert "zemosaic.core.zegrid.native_shadow" not in sys.modules


def test_observer_exception_is_contained_and_does_not_raise(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    recorder, events = _recording_recorder()
    # A bundle missing every expected attribute must never raise.
    bundle = SimpleNamespace()
    zz._emit_shadow_contract_observations(
        recorder, bundle, [(0, 0, _cell("c"), _patch((10, 10)), _mem(1))],
        [(None,) * 7], [("f",) * 8],
        available_now=1000000, per_cell_budget=900000,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=None,
        effective_backend="cpu", gpu_ctx={},
    )
    # The observer must not raise and must not have crashed the caller.
    assert True


def test_bounded_record_count_one_event_per_cell():
    from zemosaic import zemosaic_zegrid_mode as zz

    cell_ctxs = [
        (0, c, _cell(f"r0000c000{c}"), _patch((719, 464)), _mem(5))
        for c in range(4)
    ]
    cell_specs = [(None,) * 7] * 4
    cell_tasks = [
        ("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid")
        for _ in range(4)
    ]
    bundle = _dense_bundle(
        reservations={f"r0000c000{c}": 499124224 for c in range(4)}
    )
    recorder, events = _recording_recorder()
    zz._emit_shadow_contract_observations(
        recorder, bundle, cell_ctxs, cell_specs, cell_tasks,
        available_now=1928196096, per_cell_budget=1735376486,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=128,
        effective_backend="cpu", gpu_ctx={},
    )
    # Exactly ONE bounded shadow_contract event per active cell.
    assert len(events) == 4
    assert all(ev == "shadow_contract" for ev, _ in events)


# ---------------------------------------------------------------------------
# T6b — rework-1 corrections: immutable lifecycle, identity binding, PLAN,
#       provenance, fresh-process OFF import, containment.
# ---------------------------------------------------------------------------

def test_unknown_v0_phase_is_not_comparable():
    ctx = _ctx(v0_phase=None)
    cmp = znsh.build_shadow_comparison(ctx)
    assert cmp.comparability == znsh.NOT_COMPARABLE
    assert "unknown" in cmp.not_comparable_reason


def test_same_phase_different_context_identity_not_comparable():
    ctx = _ctx(v0_context_id="other", v0_revision=1)
    cmp = znsh.build_shadow_comparison(ctx)
    assert cmp.comparability == znsh.NOT_COMPARABLE
    assert "context_id" in cmp.not_comparable_reason


def test_shadow_run_context_is_immutable(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    zz._set_shadow_run_context({"worker_cap": 4, "budget_bytes": 123})
    snap = zz._shadow_run_context()
    assert snap["worker_cap"] == 4
    # The published snapshot is immutable: a caller cannot mutate the stored
    # admitted facts through the getter.
    with pytest.raises(TypeError):
        snap["worker_cap"] = 99
    assert zz._shadow_run_context()["worker_cap"] == 4
    zz._clear_shadow_run_context()
    assert zz._shadow_run_context() is None


def test_nested_reservations_are_deep_frozen(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    seed = {"cell_reservations": {"c": 1}}
    zz._set_shadow_run_context(seed)
    snap = zz._shadow_run_context()
    # Nested reservation map is immutable: a caller cannot mutate it through
    # the getter, and the caller's seed object stays untouched.
    with pytest.raises(TypeError):
        snap["cell_reservations"]["c"] = 99
    assert seed["cell_reservations"]["c"] == 1
    assert zz._shadow_run_context()["cell_reservations"]["c"] == 1
    zz._clear_shadow_run_context()


def test_all_missing_identity_not_comparable():
    ctx = _ctx(
        v0_phase=znsh.PHASE_ADMIT, phase=znsh.PHASE_ADMIT,
        v0_context_id=None, v0_revision=None,
        context_id=None, revision=None,
    )
    cmp = znsh.build_shadow_comparison(ctx)
    assert cmp.comparability == znsh.NOT_COMPARABLE
    assert "identity" in cmp.not_comparable_reason


def test_run_v0_workspace_uses_matching_percell_admit(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import deep_telemetry as zdeep

    events = []

    class Recorder:
        def emit(self, event, **facts):
            events.append((event, dict(facts)))

    monkeypatch.setattr(zdeep, "current", lambda: Recorder())
    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    zz._set_shadow_run_context({
        "raw_available_bytes": 1928196096,
        "budget_bytes": 1735376486,
        "margin_num": 9, "margin_den": 10,
        "vram_budget_bytes": None,
        "v0_vram_reservation_bytes": 240070048,  # global reference peak
        "per_cell_workspace": {
            "r0000c0000": 165992704, "r0000c0001": 206442304,
        },
        "backend": "gpu", "cells_in_flight": 1, "worker_cap": 6,
        "cache_workers_actual": None, "prefetch_slots": 1,
        "platform": "linux", "context_id": "attempt", "revision": 0,
        "grid_halo_px": None,
        "cell_reservations": {"r0000c0000": 499124224},
    })
    zz._emit_shadow_run_observation(
        cell_id="r0000c0000", tile_px=247, storage_profile="dense",
        n_frames=5, patch_hw=[719, 464], backend="gpu",
        planned_provider="MemmapCanonicalProvider",
        planned_sink="dense_rejection_mask", mode="stream", bound=499124224,
        revision=1,
    )
    f = events[0][1]
    # The RUN V0 reference reads the MATCHING cell's immutable ADMIT workspace,
    # not the global peak repeated across heterogeneous tiles.
    assert f["current_vram_reservation_bytes"] == 165992704
    assert f["vram_scope"] == "per_cell"


def test_aggregate_provenance_present_vs_absent(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import deep_telemetry as zdeep

    events = []

    class Recorder:
        def emit(self, event, **facts):
            events.append((event, dict(facts)))

    monkeypatch.setattr(zdeep, "current", lambda: Recorder())
    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    zz._set_shadow_run_context({
        "raw_available_bytes": 1928196096,
        "budget_bytes": 1735376486,
        "margin_num": 9, "margin_den": 10,
        "vram_budget_bytes": None, "v0_vram_reservation_bytes": None,
        "per_cell_workspace": {},
        "backend": "gpu", "cells_in_flight": 1, "worker_cap": 4,
        "cache_workers_actual": None, "prefetch_slots": 0,
        "platform": "linux", "context_id": "attempt", "revision": 0,
        "grid_halo_px": None,
        "cell_reservations": {"r0000c0000": 499124224},
    })
    zz._emit_shadow_run_observation(
        cell_id="r0000c0000", tile_px=32, storage_profile="dense",
        n_frames=5, patch_hw=[719, 464], backend="gpu",
        planned_provider="MemmapCanonicalProvider",
        planned_sink="dense_rejection_mask", mode="stream", bound=499124224,
        fresh_aggregate_bytes=123456789,
    )
    assert len(events) == 1
    f = events[0][1]
    # Present fresh aggregate -> run_revalidated with the exact value.
    assert f["aggregate_provenance"] == "run_revalidated"
    assert f["run_aggregate_bytes"] == 123456789


def test_revision_counter_lifecycle_and_reentry(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    # A fresh run starts at revision 0.
    zz._set_shadow_run_context({"context_id": "attempt1", "raw_available_bytes": 1,
                               "budget_bytes": 1, "cell_reservations": {}})
    assert zz._current_shadow_revision() == 0
    # Shrink/retry boundaries bump a monotonic counter that PERSISTS (module
    # level, not reinitialized by a controller reentry).
    assert zz._bump_shadow_revision() == 1
    assert zz._bump_shadow_revision() == 2
    assert zz._current_shadow_revision() == 2
    # A subsequent run resets it.
    zz._set_shadow_run_context({"context_id": "attempt2", "raw_available_bytes": 1,
                               "budget_bytes": 1, "cell_reservations": {}})
    assert zz._current_shadow_revision() == 0
    zz._clear_shadow_run_context()
    assert zz._current_shadow_revision() == 0
    assert zz._shadow_run_context() is None


def test_run_observer_uses_fresh_revision_and_facts(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import deep_telemetry as zdeep

    events = []

    class Recorder:
        def emit(self, event, **facts):
            events.append((event, dict(facts)))

    monkeypatch.setattr(zdeep, "current", lambda: Recorder())
    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    zz._set_shadow_run_context({
        "raw_available_bytes": 1928196096,
        "budget_bytes": 1735376486,
        "margin_num": 9, "margin_den": 10,
        "vram_budget_bytes": None,
        "v0_vram_reservation_bytes": 658155904,
        "per_cell_workspace": {},
        "backend": "gpu", "cells_in_flight": 1, "worker_cap": 4,
        "cache_workers_actual": None, "prefetch_slots": 0,
        "platform": "linux", "context_id": "attempt", "revision": 0,
        "grid_halo_px": None,
        "cell_reservations": {"r0000c0000": 499124224},
    })
    # Fresh controller facts (post-shrink): revision 2, fresh raw/budget/VRAM.
    zz._emit_shadow_run_observation(
        cell_id="r0000c0000", tile_px=32, storage_profile="dense",
        n_frames=5, patch_hw=[719, 464], backend="gpu",
        planned_provider="MemmapCanonicalProvider",
        planned_sink="dense_rejection_mask", mode="stream", bound=499124224,
        revision=2,
        fresh_raw_available_bytes=1000000000,
        fresh_host_budget_bytes=900000000,
        fresh_vram_budget_bytes=377487360,
        fresh_device_workspace_bytes=123456,
    )
    assert len(events) == 1
    f = events[0][1]
    assert f["revision"] == 2
    assert f["tile_px"] == 32
    assert f["resource_provenance"] == "mixed"
    assert f["raw_available_bytes"] == 1000000000
    assert f["budget_bytes"] == 900000000
    assert f["vram_budget_bytes"] == 377487360
    # B: the V0 ADMIT field stays ADMIT (658155904), the fresh RUN device
    # facts go to separate run_* fields (123456).
    assert f["current_vram_reservation_bytes"] == 658155904
    assert f["run_vram_reservation_bytes"] == 123456
    assert f["run_vram_budget_bytes"] == 377487360
    assert f["consumer_bound_bytes"] == 499124224
    assert f["worker_provenance"] == "cap_scenario"
    # Per-field provenance: fresh raw/host/VRAM/workspace, ADMIT-derived
    # prefetch/cells (no fresh concurrency measurement), explicit scopes.
    assert f["host_provenance"] == "run_revalidated"
    assert f["vram_provenance"] == "run_revalidated"
    assert f["workspace_provenance"] == "run_revalidated"
    assert f["bound_provenance"] == "run_revalidated"
    assert f["aggregate_provenance"] == "unknown"  # absent aggregate, no fallback
    assert f["run_aggregate_bytes"] is None
    assert f["prefetch_provenance"] == "admit_derived"
    assert f["cells_provenance"] == "admit_derived"
    assert f["vram_scope"] == "global_reference"


def _run_recovery_shadow(driver, corpus, out, receipt, *, target, fail_frame=3):
    """Drive the REAL product subprocess with shadow + deep telemetry ON."""
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ZE_CRASH_KILLPG"] = "1"
    env["ZEMOSAIC_SHADOW_CONTRACT"] = "1"
    env["ZEMOSAIC_DEEP_TELEMETRY"] = "1"
    env.pop("PYTHONHASHSEED", None)
    return subprocess.run(
        [
            sys.executable, str(driver), str(corpus), str(out), "recover",
            str(receipt), f"{target}:1", str(int(fail_frame)), "", "0",
            "allocation", "0", "0", "0", "3x3", "0",
        ],
        capture_output=True, text=True, timeout=900, env=env,
        start_new_session=True,
    )


def test_controller_reentry_bumps_revision_on_worker_recovery(tmp_path):
    """The REAL recovery path (same tile, adapted workers) gets a NEW revision.

    Reuses the cache-producer host-recovery harness (real product subprocess,
    fake GPU, labelled). A forced allocation failure in the cache worker
    re-enters the controller with a smaller worker set at the SAME tile; the
    retried Cell must record a revision > 0 while its ADMIT reference stays
    immutable (revision 0). This fails on the pre-rework code (revision stayed
    0 for worker-only retries).
    """
    from test_zegrid_cache_producer_host_recovery import (
        _diag_corpus, _deep_cell, _driver, _reference,
    )

    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)
    out = tmp_path / "recover_shadow"
    receipt = tmp_path / "rec_shadow.json"
    proc = _run_recovery_shadow(
        driver, corpus, out, receipt, target=target, fail_frame=3
    )
    assert proc.returncode == 0, proc.stderr[-6000:]
    # A real recovery (same tile, fewer workers) must have happened.
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 1}, state
    cap = state["cache_worker_capacity"]
    admitted = int(cap["admitted_workers"])
    override = int(cap["override_workers"])
    assert override < admitted, (override, admitted)
    # The retried cell's effective worker count is the override (the producer
    # re-admitted THIS cell with a strictly smaller worker set).
    target_effective = int(override)
    # Read the target's shadow events (chronological, by ts_mono).
    rows = []
    for attempt in (out / "deep-telemetry").glob("attempt-*"):
        for p in attempt.glob("events*.jsonl"):
            for line in p.read_text().splitlines():
                rec = json.loads(line)
                if (
                    rec.get("event") == "shadow_contract"
                    and rec["data"].get("cell_id") == target
                ):
                    rows.append(rec)
    rows.sort(key=lambda r: r.get("ts_mono", 0.0))
    admit_rows = [r["data"] for r in rows if r["data"].get("phase") == "ADMIT"]
    run_rows = [r["data"] for r in rows if r["data"].get("phase") == "RUN"]
    assert admit_rows and run_rows, f"missing ADMIT/RUN rows for {target}"
    admit = admit_rows[0]
    run = run_rows[0]
    # Same tile (worker-only retry, no shrink).
    assert run["tile_px"] == admit["tile_px"]
    # The retried cell carries the EFFECTIVE worker limit, not the cap.
    assert run["worker_limit"] == target_effective
    assert run["worker_cap"] == admitted
    assert run["worker_provenance"] == "effective_limit"
    # ADMIT source is immutable (revision 0) and the RUN gets a new revision.
    assert admit["revision"] == 0
    assert run["source_revision"] == 0
    assert int(run["revision"] or 0) >= 1
    # The V1/V2 model saw the EFFECTIVE count (worker_limit), not the cap.
    assert run["cache_workers"] == target_effective


def test_plan_and_admit_phases_emitted(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    cell_ctxs = [(0, 0, _cell("r0000c0000"), _patch((719, 464)), _mem(5))]
    cell_specs = [(None,) * 7]
    cell_tasks = [("frame", "bounds", "wcs", "shape", "rgb", "sup", "idx", "fid")]
    bundle = _dense_bundle(reservations={"r0000c0000": 499124224})
    plan_bundle = SimpleNamespace(
        storage_profile="dense",
        chosen_mode="stream",
        cpu_streaming_tile=128,
        gpu_streaming_tile=None,
        cells_in_flight=1,
        cache_workers_per_cell=4,
        envelope=SimpleNamespace(
            prefetch_units=0, raw_available_bytes=1928196096,
            budget_bytes=1735376486, factor_num=9, factor_den=10,
        ),
    )
    recorder, events = _recording_recorder()
    # Genuine PLAN snapshot at the planning boundary (separate function).
    zz._emit_shadow_plan_observations(
        recorder, plan_bundle, cell_ctxs, effective_backend="cpu",
        platform="linux", context_id="attempt1", revision=0,
    )
    # ADMIT snapshot at the accepted bundle.
    zz._emit_shadow_contract_observations(
        recorder, bundle, cell_ctxs, cell_specs, cell_tasks,
        available_now=1928196096, per_cell_budget=1735376486,
        chosen_mode="stream", cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=128,
        effective_backend="cpu", gpu_ctx={}, platform="linux",
        context_id="attempt1", revision=0,
    )
    phases = [f["phase"] for _, f in events]
    assert phases == ["PLAN", "ADMIT"]
    plan_facts = events[0][1]
    assert plan_facts["tile_provenance"] == "planned"
    assert plan_facts["comparability"] == "not_comparable"
    assert plan_facts["not_comparable_reason"] == "V0 decision not recorded at PLAN phase"
    assert plan_facts["worker_cap"] == 4
    assert plan_facts["provider_provenance"] == "planned"
    admit_facts = events[1][1]
    assert admit_facts["tile_provenance"] == "admitted"
    assert admit_facts["comparability"] == "comparable"
    # Per-cell context identity is attempt:cell.
    assert admit_facts["context_id"] == "attempt1:r0000c0000"
    assert admit_facts["source_context_id"] == "attempt1:r0000c0000"
    assert admit_facts["provider_provenance"] == "planned"
    assert admit_facts["sink_provenance"] == "planned"


def test_fresh_process_off_imports_no_v2(monkeypatch):
    monkeypatch.delenv("ZEMOSAIC_SHADOW_CONTRACT", raising=False)
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "from zemosaic import zemosaic_zegrid_mode as zz; "
        "assert zz._shadow_contract_enabled() is False; "
        "import sys as s; "
        "assert 'zemosaic.core.zegrid.memory_contract_v2' not in s.modules, 'V2 imported'; "
        "assert 'zemosaic.core.zegrid.native_shadow' not in s.modules, 'native_shadow imported'; "
        "print('OFF-IMPORT-OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120, cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "OFF-IMPORT-OK" in proc.stdout


def test_observer_prep_exception_contained_at_admit(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    # A failing platform helper must NOT escape the observer fence.
    def _boom():
        raise RuntimeError("controlled observer preparation failure")

    monkeypatch.setattr(zz, "_shadow_platform", _boom)
    monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    recorder, events = _recording_recorder()
    # The ADMIT observer block is not directly callable here (it lives inside
    # _run_single); assert the helper-level fence does not raise when inputs are
    # broken instead.
    zz._emit_shadow_contract_observations(
        recorder, SimpleNamespace(), [], [], [],
        available_now=1, per_cell_budget=1, chosen_mode="stream",
        cells_in_flight=1, cache_workers_per_cell=4,
        cpu_streaming_tile=128, gpu_streaming_tile=None,
        effective_backend="cpu", gpu_ctx={},
    )
    # No exception escaped.
    assert True


# ---------------------------------------------------------------------------
# T7 — real product-entry witness (routine corpus) + OFF/ON invariance
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def routine_corpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("routine_corpus_v2")
    proc = subprocess.run(
        [sys.executable, str(TOOL), str(out)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return out


def _run_product(input_dir, out, *, shadow_on, monkeypatch):
    import gc

    from zemosaic import zemosaic_zegrid_mode as zegrid

    if shadow_on:
        monkeypatch.setenv("ZEMOSAIC_SHADOW_CONTRACT", "1")
    else:
        monkeypatch.delenv("ZEMOSAIC_SHADOW_CONTRACT", raising=False)
    monkeypatch.setenv("ZEMOSAIC_DEEP_TELEMETRY", "1")
    # Q1: PIN the portable RAM probe so OFF and ON runs see the SAME budget and
    # therefore produce an IDENTICAL admission decision (the effective cache
    # worker count must not drift with host RAM). Truthful synthetic budget only.
    monkeypatch.setattr(zegrid, "available_memory_bytes", lambda: 800 * MIB)
    # PINNED 3x1 + BOUNDED storage profile + LEGACY scheduler: the routine corpus
    # geometry streams at ~437 MiB deterministically. The observer runs AFTER the
    # bundle is admitted, so it can never change the plan.
    zegrid.run_zegrid_mode(
        str(input_dir), str(out),
        zconfig=SimpleNamespace(
            zegrid_layout="3x1", zegrid_scheduler_mode="legacy"
        ),
        storage_profile="bounded",
    )
    gc.collect()
    return out


def _load_shadow_events(out):
    events = []
    for attempt in sorted((out / "deep-telemetry").glob("attempt-*")):
        for path in sorted(attempt.glob("events*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("event") == "shadow_contract":
                    events.append(rec)
    return events


def test_native_product_witness_and_off_on_invariance(
    tmp_path, routine_corpus, monkeypatch
):
    _avail = psutil.virtual_memory().available
    if _avail < _WITNESS_MIN_AVAILABLE_BYTES:
        pytest.skip(
            "insufficient free RAM for the tiny product witness on this host "
            f"({_avail / MIB:.0f} MiB available; needs "
            f">= {_WITNESS_MIN_AVAILABLE_BYTES / MIB:.0f} MiB)"
        )
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(routine_corpus.glob("*.fits")):
        (input_dir / p.name).write_bytes(p.read_bytes())
    (input_dir / "stack_plan.csv").write_text(
        routine_corpus.joinpath("stack_plan.csv").read_text(), encoding="utf-8"
    )

    out_off = tmp_path / "out_off"
    out_on = tmp_path / "out_on"
    _run_product(input_dir, out_off, shadow_on=False, monkeypatch=monkeypatch)
    _run_product(input_dir, out_on, shadow_on=True, monkeypatch=monkeypatch)

    # OFF/ON science output invariance: byte-identical science FITS. (The
    # observer runs AFTER the final bundle is admitted, so it can never change
    # admission; the per-cell execution MODE may differ stream/external with
    # host RAM, which is a plan-time fact, not an observer effect.)
    off_sci = (out_off / "mosaic_grid.fits").read_bytes()
    on_sci = (out_on / "mosaic_grid.fits").read_bytes()
    assert off_sci == on_sci, "shadow observer changed the science output"
    off_manifest = json.loads((out_off / "zegrid_manifest.json").read_text())
    on_manifest = json.loads((out_on / "zegrid_manifest.json").read_text())
    # Q1: the observer must not change the FROZEN admission/reservation/task
    # decision. Compare the STABLE admission fields (excluding only explicitly
    # volatile telemetry ids/times); the observer runs AFTER the bundle is
    # admitted so these must be byte-identical.
    _stable_cell_keys = (
        "cell_id", "status", "n_contributors", "n_patch_contributors",
        "bound_bytes", "storage_profile",
    )

    def _stable_cells(cells):
        return [
            {k: c.get(k) for k in _stable_cell_keys}
            for c in cells
        ]

    assert _stable_cells(off_manifest["cells"]) == _stable_cells(on_manifest["cells"])
    # Q1: with the RAM probe PINNED, the FULL ram_contract decision block must be
    # byte-identical OFF vs ON (the effective cache worker count, prefetch, cells,
    # backend, tiles, layout, host reservations/aggregates/margins are DECISIONS,
    # not volatile observations). Assert the required schema fields are present
    # (no .get(None) vacuity).
    off_rc = off_manifest["ram_contract"]
    on_rc = on_manifest["ram_contract"]
    _required_rc_keys = (
        "plan_factor", "admit_factor", "plan_observation",
        "admission_observations", "admission_history", "launch_observation",
        "final_envelope", "mode", "backend", "cpu_streaming_tile",
        "gpu_streaming_tile", "cache_build_workers", "cache_total_bytes",
        "stack_total_bytes", "shared_bytes", "aggregate_bytes",
    )
    for _k in _required_rc_keys:
        assert _k in off_rc, f"missing ram_contract.{_k}"
        assert _k in on_rc, f"missing ram_contract.{_k}"
    assert off_rc["admission_observations"], "empty admission_observations"
    assert off_rc["admission_history"], "empty admission_history"
    assert off_rc == on_rc, "ram_contract decision block differs OFF vs ON"
    # The observer is read-only: the ON run's ADMIT shadow events must RECORD
    # the same admitted reservation the manifest carries (never a changed one).
    admit_by_cell = {
        c["cell_id"]: c for c in on_manifest.get("cells", [])
        if c.get("cell_id") is not None
    }

    # OFF: no shadow events at all (the observer is default OFF).
    assert _load_shadow_events(out_off) == []

    # ON: the ACTUAL product hooks emitted ADMIT + RUN shadow events.
    events = _load_shadow_events(out_on)
    assert events, "no shadow_contract events emitted by the product path"

    phases = {e["data"].get("phase") for e in events}
    assert "ADMIT" in phases
    assert "RUN" in phases

    # ADMIT-phase snapshots are comparable and faithfully RECORD V0's actual
    # admission (ACCEPT) for every cell the manifest admitted (never a re-decide).
    admit_events = [e for e in events if e["data"].get("phase") == "ADMIT"]
    assert admit_events
    for rec in admit_events:
        data = rec["data"]
        assert data.get("comparability") == "comparable"
        assert data.get("tile_provenance") == "admitted"
        assert data.get("current_decision") == "ACCEPT"
        assert data.get("cell_id") in admit_by_cell

    # Every event carries the frozen V2 identity and an honest V2 decision.
    for rec in events:
        data = rec["data"]
        assert data.get("v2_model_version") == "v2"
        assert (
            data.get("v2_coefficient_fingerprint")
            == "b789e5d21dc01b7ba8faf8ff7a6fddafc443502c506577ccfcf2cd7fb7fd6d01"
        )
        assert data.get("v2_decision") in ("ACCEPT", "REFUSE", "UNKNOWN")
        # V2 device memory is always UNKNOWN (no VRAM model).
        assert data.get("v2_device_decision") == "UNKNOWN"
        assert data.get("tile_px") is not None

    # RUN-phase snapshots are explicitly not-comparable (V0 decided at ADMIT).
    run_events = [e for e in events if e["data"].get("phase") == "RUN"]
    assert run_events
    for rec in run_events:
        assert rec["data"].get("comparability") == "not_comparable"
        assert rec["data"].get("tile_provenance") == "executed"

    # Science produced by the real product path (coverage > 0).
    with fits.open(out_on / "mosaic_grid_coverage.fits") as hdul:
        cov = np.asarray(hdul[0].data)
    assert int(np.count_nonzero(cov > 0)) > 0


def test_product_run_observer_exception_contained(
    tmp_path, routine_corpus, monkeypatch
):
    """Q1: an observer exception in the REAL RUN preparation path is nonfatal.

    The RUN observer's provider helper is made to raise during an actual product
    run; the cell must still stack, science must be produced, and no core error
    may escape (the RUN observer block is fenced, the helper is never a decision
    input).
    """
    from zemosaic import zemosaic_zegrid_mode as zz

    if psutil.virtual_memory().available < _WITNESS_MIN_AVAILABLE_BYTES:
        pytest.skip("insufficient free RAM for the tiny product witness")
    input_dir = tmp_path / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(routine_corpus.glob("*.fits")):
        (input_dir / p.name).write_bytes(p.read_bytes())
    (input_dir / "stack_plan.csv").write_text(
        routine_corpus.joinpath("stack_plan.csv").read_text(), encoding="utf-8"
    )

    # The RUN observer runs in a forked cell worker, so a closure counter would
    # not be visible to the parent; use a filesystem marker instead.
    marker = tmp_path / "observer_injected.marker"

    def _boom(*_args, **_kwargs):
        marker.write_text("injected", encoding="utf-8")
        raise RuntimeError("controlled RUN observer preparation failure")

    # Inject the failure into the RUN observer's OWN entry (the fenced
    # observer block in _consume_stack_cell wraps its prep + emission).
    monkeypatch.setattr(zz, "_emit_shadow_run_observation", _boom)
    out = tmp_path / "out_exc"
    _run_product(input_dir, out, shadow_on=True, monkeypatch=monkeypatch)
    # The injection actually fired during the real product path.
    assert marker.exists(), "observer exception was never injected"
    # The cell stack completed and produced science despite the observer failure.
    assert (out / "mosaic_grid.fits").is_file()
    with fits.open(out / "mosaic_grid_coverage.fits") as hdul:
        cov = np.asarray(hdul[0].data)
    assert int(np.count_nonzero(cov > 0)) > 0
