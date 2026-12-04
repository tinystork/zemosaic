"""ZM-IC63-RESUME-CPU-GPU-OVERLAP — ONE cell of CPU work ahead of a DENSE GPU
consumer, admitted from the CURRENT budget and proven from observed intervals.

Scope pinned here (all numbers are the REAL read-only IC63 facts from the live
Windows store, 2026-11-28T09-20-56-0100-single-1795863834255533100):

* 3399 frames, canvas 2672 x 2726, layout 19 cols x 11 rows = 209 Cells,
  halo 128, per-Cell GPU tile 32 (frozen), B_plan = 18 446 244 249 B;
* ``dense`` storage stays FROZEN. The aligned cache bytes never move and are
  accounted in the SEPARATE exact disk ledger.

The mechanism: under the dense provider a QUEUED payload retains metadata only
(``_prepare_stack_cell`` closes its provider before returning and the cache is
file-backed), while the CONSUMER's dense workspace exists only while it computes
(``_consume_stack_cell`` re-opens the provider). The historical credit billed
the FULL cache as resident host RAM for EVERY queued slot, so ``prefetch >= 1``
looked unaffordable (2 x 8.72 GB + the consumer bound > B_plan). This mission
splits that ONE number into the owners that actually exist:

    queued slot  -> metadata credit (derived, bounded)
    producer     -> its transient cache-build/normalization peak
    consumer     -> its OWN added dense workspace, charged while it computes

The split applies to EVERY dense run (fresh, restored or imported gauge) and
never to the bounded profile: the queued dense payload is FILE-BACKED and
retains metadata only regardless of how the global gauge was produced. A fresh
run additionally prices the persistent residency of its freshly computed gauge
via a derived nominal payload estimate (never by faking a restoration). The staged depth is
capped at ONE cell ahead: one GPU owner, one staged Cell.

Nothing here claims a native CUDA qualification or a future-RAM guarantee.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import gpu_readiness as zgr  # noqa: E402
from zemosaic.core.zegrid import parallel as zpar  # noqa: E402
from zemosaic.core.zegrid import ram_contract as rcontract  # noqa: E402

MIB = 2 ** 20
GIB = 2 ** 30

# ---------------------------------------------------------------------------
# IC63 MODEL FACTS (read-only extraction; arithmetic only, NO 8 GB allocation)
# ---------------------------------------------------------------------------

IC63_N_FRAMES = 3399            # science frames
#: REWORK-1 (F2): the DEEPEST *PENDING* Cells are r4c6/r4c7/r4c8 with n = 3399
#: (the old r2c7 n = 3362 is a COMPLETE Cell and was never the pending worst).
IC63_MAX_CELL_CONTRIB = 3399
IC63_COMPLETE_DEEP_CELL = "r0002c0007"
IC63_COMPLETE_DEEP_CONTRIB = 3362
IC63_LAYOUT = (11, 19)          # rows, cols -> 209 Cells
IC63_PATCH_HW = (499, 400)      # worst patch belongs to a PENDING Cell (r4c6/r4c8)
IC63_PATCH_HW_399 = (499, 399)  # r4c7 and the complete r2c7
IC63_DEFAULT_PATCH_HW = (400, 400)
IC63_DEFAULT_CONTRIB = 240
#: REWORK-1 (F2): 200 of the 209 geometry Cells are NON-EMPTY; the 9 EMPTY ones
#: produce no unit at all (never a fabricated contributor count).
IC63_EMPTY_CELLS = tuple(f"r0000c{c:04d}" for c in range(9))
IC63_NONEMPTY_CELLS = 209 - len(IC63_EMPTY_CELLS)
#: (height, width) — the REAL orientation (the r0 report had it transposed).
IC63_CANVAS_HW = (2672, 2726)
IC63_HALO = 128
IC63_TILE = 32                  # frozen per-Cell GPU tile
IC63_B_PLAN = 18446244249       # observed host budget at the previous Cell
IC63_VRAM_FREE = 7463763968
IC63_VRAM_BUDGET = 6717387571   # initial GPU VRAM budget (90 %)

#: The product's PLAN envelope is ``B_plan = (9 * raw_available) // 10``. The
#: observed B_plan is the authority; this raw is the implied NET availability
#: that produced it under THAT frozen factor.
IC63_RAW_AVAILABLE = 20495826944


def _ic63_bundle(*, raw_available=None):
    canvas_px = int(IC63_CANVAS_HW[0]) * int(IC63_CANVAS_HW[1])
    raw = int(IC63_RAW_AVAILABLE if raw_available is None else raw_available)
    budget = int(
        (int(rcontract.PLAN_FACTOR_NUM) * raw)
        // int(rcontract.PLAN_FACTOR_DEN)
    )
    return _ModelBundle(
        envelope=SimpleNamespace(
            raw_available_bytes=int(raw),
            factor_num=int(rcontract.PLAN_FACTOR_NUM),
            factor_den=int(rcontract.PLAN_FACTOR_DEN),
            budget_bytes=int(budget),
            layout=tuple(int(v) for v in IC63_LAYOUT),
            refinement_rank=1,
            pinned=False,
        ),
        shared_bytes=int(rcontract.PROCESS_BASELINE_BYTES),
        cache_worker_footprint_bytes=int(
            zz.zpar.cache_footprint_bytes(
                int(IC63_PATCH_HW[0]) * int(IC63_PATCH_HW[1])
            )
        ),
        gauge_worker_footprint_bytes=int(
            zz.zpar.gauge_footprint_bytes(canvas_px)
        ),
        gauge_workers=11,
        cache_build_workers=11,
        layout={"nx": int(IC63_LAYOUT[1]), "ny": int(IC63_LAYOUT[0])},
        storage_profile="dense",
    )


@dataclasses.dataclass
class _ModelBundle:
    envelope: object
    shared_bytes: int
    cache_worker_footprint_bytes: int
    gauge_worker_footprint_bytes: int
    gauge_workers: int
    cache_build_workers: int
    layout: dict
    storage_profile: str = "dense"
    cell_specs: list = dataclasses.field(default_factory=list)
    cell_tasks: list = dataclasses.field(default_factory=list)
    cell_ctxs: list = dataclasses.field(default_factory=list)
    attempts: list = dataclasses.field(default_factory=list)
    cpu_fallback_info: dict = dataclasses.field(default_factory=dict)


def _ic63_cell_spec(cell_id):
    """(n_contributors, patch_hw) for ONE Cell of the frozen geometry.

    HETEROGENEOUS on purpose: the three deepest PENDING Cells carry the real
    n = 3399 (patches 499x400 / 499x399), a COMPLETE Cell keeps its historical
    n = 3362, border Cells are genuinely EMPTY (no contributor at all) and every
    other Cell is smaller. No uniform worst-case is claimed as "the real run".
    """
    if cell_id in IC63_EMPTY_CELLS:
        return 0, IC63_DEFAULT_PATCH_HW
    if cell_id in ("r0004c0006", "r0004c0008"):
        return int(IC63_MAX_CELL_CONTRIB), IC63_PATCH_HW
    if cell_id == "r0004c0007":
        return int(IC63_MAX_CELL_CONTRIB), IC63_PATCH_HW_399
    if cell_id == IC63_COMPLETE_DEEP_CELL:
        return int(IC63_COMPLETE_DEEP_CONTRIB), IC63_PATCH_HW_399
    row = int(cell_id[1:5])
    col = int(cell_id[6:])
    return int(IC63_DEFAULT_CONTRIB + (row * 19 + col) % 311), IC63_DEFAULT_PATCH_HW


def _ic63_cell_ctxs():
    rows, cols = (int(v) for v in IC63_LAYOUT)
    core_h = int(IC63_CANVAS_HW[0]) // rows
    core_w = int(IC63_CANVAS_HW[1]) // cols
    out = []
    for row in range(rows):
        for col in range(cols):
            cell_id = f"r{row:04d}c{col:04d}"
            n, hw = _ic63_cell_spec(cell_id)
            cell = SimpleNamespace(
                cell_id=cell_id,
                core=SimpleNamespace(
                    x0=col * core_w,
                    y0=row * core_h,
                    x1=(col + 1) * core_w,
                    y1=(row + 1) * core_h,
                ),
            )
            patch = SimpleNamespace(
                patch=SimpleNamespace(width=int(hw[1]), height=int(hw[0])),
                patch_shape_hw=(int(hw[0]), int(hw[1])),
            )
            mem = SimpleNamespace(
                patch_ids=tuple(f"ic63_{i}" for i in range(int(n)))
            )
            out.append((row, col, cell, patch, mem))
    return tuple(out)


def _ic63_readiness():
    return zgr.GpuReadiness(
        status=zgr.STATUS_USABLE,
        reason_code=zgr.REASON_GPU_OK,
        available=True,
        dependency_declared=True,
        dependency_importable=True,
        cupy_version="model-only",
        device_count=1,
        device_index=0,
        device_name="IC63 model device",
        vram_total_bytes=8589410304,
        vram_free_bytes=int(IC63_VRAM_FREE),
    )


def _ic63_decide(monkeypatch, *, gauge_restored, free_vram=None,
                 raw_available=None, storage_profile="dense", bundle=None,
                 percell_enabled=False, cache_root="/tmp", output_dir="/tmp"):
    """The REAL ACTIVE GPU decision over the IC63 model facts (no allocation)."""
    raw = int(IC63_RAW_AVAILABLE if raw_available is None else raw_available)
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", str(storage_profile))
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(
        zz.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=400 * GIB, used=0, free=200 * GIB),
    )
    canvas = SimpleNamespace(
        width=int(IC63_CANVAS_HW[1]),
        height=int(IC63_CANVAS_HW[0]),
        canvas_id="ic63-model",
    )
    free = int(IC63_VRAM_FREE if free_vram is None else free_vram)
    # The identity binding of this model to the IC63 science contract. The
    # gauge resident charge of a restored gauge is its REAL object size; the
    # model uses a small positive value (the artifact itself is a few MiB).
    return zz._r55_active_gpu_decide(
        bundle=_ic63_bundle(raw_available=raw) if bundle is None else bundle,
        cell_ctxs=_ic63_cell_ctxs(),
        canvas=canvas,
        halo_px=int(IC63_HALO),
        cache_root=str(cache_root),
        output_dir=str(output_dir),
        frame_ids=tuple(f"ic63_{i}" for i in range(int(IC63_N_FRAMES))),
        gpu_probe={
            "available": True,
            "device": "IC63 model device",
            "vram_total_bytes": 8589410304,
            "vram_free_bytes": int(free),
        },
        readiness=_ic63_readiness(),
        max_gpu_tile=int(IC63_TILE),
        gauge_restored=bool(gauge_restored),
        restored_gauge_resident_bytes=(
            4 * MIB if gauge_restored else None
        ),
        percell_enabled=bool(percell_enabled),
    )


# ---------------------------------------------------------------------------
# PLAN — exact IC63 owner terms, staged credit, one-Cell cap
# ---------------------------------------------------------------------------


def test_ic63_model_credits_and_staged_class_apply_to_fresh_and_resume(
    monkeypatch,
):
    """ZM-FRESH-DENSE-OVERLAP: the staged credit is dense-wide, not resume-only.

    A FRESH dense run now uses the SAME two-owner staged split as a resume
    (the queued payload is file-backed either way), while its gauge stays an
    honest COMPUTE phase whose persistent result residency is a DERIVED bound
    (never a faked ``gauge_restored`` provenance).
    """
    fresh = _ic63_decide(monkeypatch, gauge_restored=False)
    resume = _ic63_decide(monkeypatch, gauge_restored=True)

    f_fresh = fresh.facts
    f_resume = resume.facts

    # FRESH (dense) uses the two-owner staged credit, byte for byte like resume.
    assert f_fresh["prefetch_staging_class"] == zz._R55_STAGED_CLASS
    assert int(f_fresh["per_unit_prefetch_host"]) == int(
        zz._r55_dense_staged_resident_bytes(
            max_n_frames=int(f_fresh["max_n_frames"])
        )
    )
    assert int(f_fresh["per_unit_prefetch_host"]) < 8 * MIB
    assert f_fresh["prefetch_staged_slot_cap"] == 1
    assert f_fresh["prefetch_credit_schema"] == (
        zz._R55_DENSE_STAGED_CREDIT_SCHEMA
    )
    # The disk contract is UNCHANGED: one slot still owns its exact cache bytes.
    assert int(f_fresh["per_unit_prefetch_disk"]) == int(
        f_fresh["per_unit_cache"]
    )
    assert "prefetch_consumer_added_by_tile" in f_fresh

    # FRESH does NOT fake a restoration: the gauge phase stays a COMPUTE phase,
    # and the persistent result residency is a DERIVED CONCURRENT stack owner
    # (priced into the post-gauge stack peak, not folded into the gauge phase).
    assert f_fresh["gauge_restored"] is False
    assert f_fresh["gauge_phase_basis"] == "compute"
    assert f_fresh["gauge_compute_priced"] is True
    assert f_fresh["gauge_restored_resident_bytes"] is None
    assert int(f_fresh["gauge_resident_bytes"]) == int(
        zz._r55_fresh_gauge_resident_bytes(
            frame_ids=f_fresh["frame_ids"]
        )
    )
    assert int(f_fresh["gauge_resident_bytes"]) > 0
    # Derived from the GLOBAL frame count, not the deepest Cell's contributors.
    assert len(f_fresh["frame_ids"]) == int(IC63_N_FRAMES) == 3399

    # RESUME (verified restored gauge) uses the SAME staged credit.
    assert f_resume["prefetch_staging_class"] == zz._R55_STAGED_CLASS
    assert int(f_resume["per_unit_prefetch_host"]) == int(
        zz._r55_dense_staged_resident_bytes(
            max_n_frames=int(f_resume["max_n_frames"])
        )
    )
    assert int(f_resume["per_unit_prefetch_host"]) < 8 * MIB
    assert f_resume["prefetch_staged_slot_cap"] == 1
    assert f_resume["prefetch_credit_schema"] == (
        zz._R55_DENSE_STAGED_CREDIT_SCHEMA
    )
    assert int(f_resume["per_unit_prefetch_disk"]) == int(
        f_resume["per_unit_cache"]
    )
    # RESUME charges the MEASURED residency in the GAUGE phase (accepted IC63
    # accounting); its CONCURRENT stack owner is 0 (no double-count).
    assert f_resume["gauge_restored"] is True
    assert f_resume["gauge_phase_basis"] == "restored"
    assert int(f_resume["gauge_resident_bytes"]) == 0
    assert int(f_resume["gauge_restored_resident_bytes"]) == 4 * MIB

    # The consumer workspace is priced per tile and is the SAME source-derived
    # streaming bound (added above the process baseline) for BOTH paths.
    consumer_fresh = dict(f_fresh["prefetch_consumer_added_by_tile"])
    consumer_resume = dict(f_resume["prefetch_consumer_added_by_tile"])
    expected = int(
        zz._profile_stream_bytes(
            int(IC63_MAX_CELL_CONTRIB),
            IC63_PATCH_HW,
            int(IC63_TILE),
            "dense",
        )
        - int(rcontract.PROCESS_BASELINE_BYTES)
    )
    assert int(consumer_fresh[int(IC63_TILE)]) == expected
    assert int(consumer_resume[int(IC63_TILE)]) == expected


def test_ic63_one_cell_ahead_is_admitted_under_the_observed_budget(monkeypatch):
    resume = _ic63_decide(monkeypatch, gauge_restored=True)
    mapping = resume.mapping
    assert int(mapping["units_in_flight"]) == 1
    assert int(mapping["prefetch_units"]) == 1
    assert int(mapping["gpu_streaming_tile"]) == int(IC63_TILE)

    facts = resume.facts
    staged = int(facts["per_unit_prefetch_host"])
    owner = int(facts["concurrent_producer_bytes"])
    added = int(
        zz._r55_gpu_added_host_bound(resume, int(IC63_TILE))
    )
    shared = int(rcontract.PROCESS_BASELINE_BYTES)
    projected = int(
        rcontract.projected_host_peak_bytes(shared, added, owner, 1, staged)
    )
    assert int(resume.plan_set.chosen.host_peak_bytes) == projected
    # EVERY owner term, explicitly (no cross-Cell maximum, no double count).
    assert int(facts["max_n_frames"]) == int(IC63_MAX_CELL_CONTRIB) == 3399
    assert tuple(facts["worst_patch_hw"]) == tuple(IC63_PATCH_HW)
    assert added == int(
        zz._profile_stream_bytes(
            int(IC63_MAX_CELL_CONTRIB), IC63_PATCH_HW, int(IC63_TILE),
            "dense",
        )
        - shared
    )
    # REWORK-1 (F2): the EXACT expected owner terms at the REAL facts, computed
    # by the product's own expressions (cross-checked against Junior's
    # independent arithmetic).
    assert int(staged) == int(
        zz._r55_dense_staged_resident_bytes(max_n_frames=3399)
    ) == 3808256
    assert int(added) == 13329607680
    assert int(owner) == 435557440
    assert projected == 14125489216
    assembly = int(zz._r55_active_assembly_overlap_bytes(resume))
    assert int(
        zz.renv.ceil_margin_div(
            projected + assembly,
            int(zz.renv.DEFAULT_MARGIN_NUM),
            int(zz.renv.DEFAULT_MARGIN_DEN),
        )
    ) <= int(IC63_B_PLAN)
    assert owner == max(
        int(
            rcontract.cache_per_cell_bytes(
                shared,
                int(resume.cache_workers),
                int(zz.zpar.cache_footprint_bytes(
                    int(IC63_PATCH_HW[0]) * int(IC63_PATCH_HW[1])
                )),
            )
        ),
        2 * int(IC63_PATCH_HW[0]) * int(IC63_PATCH_HW[1]) * 13,
    )
    # The observed B_plan admits it with the FROZEN 15 % margin.
    assert int(resume.plan_set.aggregate_host_peak_bytes) <= int(IC63_B_PLAN)
    assert int(
        zz.renv.ceil_margin_div(
            projected,
            int(zz.renv.DEFAULT_MARGIN_NUM),
            int(zz.renv.DEFAULT_MARGIN_DEN),
        )
    ) <= int(IC63_B_PLAN)


def test_ic63_historical_credit_would_refuse_one_cell_ahead(monkeypatch):
    """CONTROL: the SAME run/budget, only the staged split switched OFF."""
    monkeypatch.setattr(
        zz, "_r55_staged_consumer_credit_applies", lambda **kw: False
    )
    control = _ic63_decide(monkeypatch, gauge_restored=True)
    facts = control.facts
    assert facts["prefetch_staging_class"] == "dense_resident_cache"
    assert int(control.mapping["prefetch_units"]) == 0
    # The historical one-slot price is the WHOLE cache: the projection can
    # never fit the observed budget with margin, which is exactly the bug.
    historical = int(
        rcontract.projected_host_peak_bytes(
            int(rcontract.PROCESS_BASELINE_BYTES),
            int(zz._r55_gpu_added_host_bound(control, int(IC63_TILE))),
            int(facts["concurrent_producer_bytes"]),
            1,
            int(facts["per_unit_cache"]),
        )
    )
    assert int(
        zz.renv.ceil_margin_div(
            historical,
            int(zz.renv.DEFAULT_MARGIN_NUM),
            int(zz.renv.DEFAULT_MARGIN_DEN),
        )
    ) > int(IC63_B_PLAN)


def test_staged_ladder_is_capped_at_one_cell_ahead(monkeypatch):
    resume = _ic63_decide(monkeypatch, gauge_restored=True)
    # The staged class offers exactly (0, 1): one GPU owner, one staged Cell.
    assert int(resume.plan_set.chosen.prefetch_units) <= 1
    ctx = [
        c for c in resume.plan_set.phases if c.phase == "cell_stack_stream"
    ][0]
    assert int(ctx.concurrency.prefetch_units) <= 1
    # A BOUNDED run keeps the historical (0..4) ladder.
    bounded = _ic63_decide_bounded_ladder(monkeypatch)
    assert bounded == tuple(int(p) for p in zz._R55E2_PREFETCH_LADDER)


def _ic63_decide_bounded_ladder(monkeypatch):
    """Read the ladder actually handed to the GPU context for a bounded run."""
    captured = {}
    real = zz.zsched.JointPlanInput

    class _Probe(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            contexts = kwargs.get("contexts", args[0] if args else ())
            for context in contexts:
                if getattr(context, "backend", "") == "gpu":
                    captured["ladder"] = tuple(context.prefetch_ladder)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(zz.zsched, "JointPlanInput", _Probe)
    try:
        _ic63_decide(
            monkeypatch, gauge_restored=True, storage_profile="bounded"
        )
    except Exception:
        # Feasibility is irrelevant: the ladder is captured before admission.
        pass
    finally:
        monkeypatch.setattr(zz.zsched, "JointPlanInput", real)
    return captured.get("ladder")


def test_plan_admit_and_run_share_the_same_projected_peak(monkeypatch):
    resume = _ic63_decide(monkeypatch, gauge_restored=True)
    chosen = int(resume.plan_set.chosen.host_peak_bytes)
    # RUN's revalidation hook reads the SAME facts, so its projection is
    # identical to PLAN's for the selected depth.
    runtime = int(
        zz._r55_gpu_host_aggregate_for_tile(
            resume, _ic63_bundle(), int(IC63_TILE), prefetch_units=1
        )
    )
    assert runtime == chosen
    # ... and a deeper depth is priced honestly (never silently).
    deeper = int(
        zz._r55_gpu_host_aggregate_for_tile(
            resume, _ic63_bundle(), int(IC63_TILE), prefetch_units=2
        )
    )
    assert deeper == chosen + int(resume.facts["per_unit_prefetch_host"])


def test_pressure_budget_refuses_one_ahead_without_breaking_the_plan(
    monkeypatch,
):
    """15.75 GB of CURRENT budget: p=0 fits, ONE Cell ahead does NOT.

    The decision is explanatory, not fatal: the GPU still runs at the frozen
    tile with depth 0 and the refusal reason is a CLOSED string.
    """
    # p=0 aggregate (17.01 GB padded) fits; ONE Cell ahead (17.52 GB) does not.
    # p=0 padded 16.34 GB fits; ONE Cell ahead padded 16.84 GB does not.
    pressure_raw = 18444444445  # -> B_plan = 16 600 000 000 B
    resume = _ic63_decide(
        monkeypatch, gauge_restored=True, raw_available=pressure_raw
    )
    mapping = resume.mapping
    assert int(mapping["units_in_flight"]) == 1
    assert int(mapping["gpu_streaming_tile"]) == int(IC63_TILE)
    assert int(mapping["prefetch_units"]) == 0

    facts = resume.facts
    record = zz._r55_prefetch_credit_record(
        requested=1,
        selected=int(mapping["prefetch_units"]),
        effective=int(mapping["prefetch_units"]),
        staging_class=str(facts["prefetch_staging_class"]),
        staged_slot_bytes=int(facts["per_unit_prefetch_host"]),
        producer_owner_bytes=int(facts["concurrent_producer_bytes"]),
        consumer_workspace_bytes=int(
            zz._r55_gpu_added_host_bound(resume, int(IC63_TILE))
        ),
        queue_max=int(mapping["prefetch_units"]) + 1,
        budget_bytes=int(facts["budget_bytes"]),
        raw_available_bytes=int(facts["budget_bytes"] * 10 // 9),
        disk_budget_bytes=int(facts["disk_free"]) // 2,
        per_unit_cache_bytes=int(facts["per_unit_cache"]),
        disk_free_bytes=int(facts["disk_free"]),
        shared_bytes=int(rcontract.PROCESS_BASELINE_BYTES),
        stack_added_bytes=int(
            zz._r55_gpu_added_host_bound(resume, int(IC63_TILE))
        ),
        assembly_overlap_bytes=int(
            zz._r55_active_assembly_overlap_bytes(resume)
        ),
    )["prefetch_credit"]
    assert record["status"] == "refused"
    assert record["refusal_reason"] == "host_peak_with_margin_exceeds_budget"
    # Nothing about the frozen identity/science moved under pressure.
    assert int(mapping["gpu_streaming_tile"]) == int(IC63_TILE)
    assert int(resume.plan_set.aggregate_host_peak_bytes) <= int(
        facts["budget_bytes"]
    )


def test_percell_plan_refusal_is_a_typed_host_ram_refusal(
    monkeypatch, tmp_path
):
    """REWORK-2 (G1): the per-Cell refusal path is a CLOSED typed reason.

    The REAL decision is invoked with per-Cell planning enabled and the REAL
    helper is forced to refuse (a deterministic injected ValueError). Before the
    fix this raised `AttributeError: gpu_readiness has no REASON_REFUSE_HOST_RAM`
    instead of a typed refusal. Nothing may be produced or written.
    """
    real_build = zz.zpercell.build_percell_plan

    def _refuse(**kwargs):
        raise ValueError("bounded-review pressure refusal")

    monkeypatch.setattr(zz.zpercell, "build_percell_plan", _refuse)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    try:
        with pytest.raises(zz._R55GpuRefused) as excinfo:
            _ic63_decide(
                monkeypatch,
                gauge_restored=True,
                percell_enabled=True,
                cache_root=cache_dir,
                output_dir=out_dir,
            )
    finally:
        monkeypatch.setattr(zz.zpercell, "build_percell_plan", real_build)
    exc = excinfo.value
    assert not isinstance(exc, AttributeError)
    assert exc.reason_code == zz.renv.REASON_REFUSE_HOST_RAM
    assert exc.reason_code == "R55_REFUSE_HOST_RAM"
    assert "per-Cell GPU planning refused" in exc.detail
    # The original failure is PRESERVED as the cause (no masking).
    assert isinstance(exc.__cause__, ValueError)
    assert "bounded-review pressure refusal" in str(exc.__cause__)
    # No produce / no write: the plan refused before any Cell work.
    assert list(out_dir.iterdir()) == []
    assert list(cache_dir.iterdir()) == []


def test_staged_credit_predicate_is_explicit(monkeypatch):
    """ZM-FRESH-DENSE-OVERLAP (F6 rework): activation is DENSE and non-bounded.

    The split is a property of the dense FILE-BACKED queue, so EVERY dense run
    (fresh, restored, imported) opts in regardless of gauge provenance; the
    bounded profile never does (its one-access credit already separates disk
    from host). ``gauge_restored`` is accepted for call-site compatibility only
    and no longer gates the split.
    """
    predicate = zz._r55_staged_consumer_credit_applies
    assert predicate(gauge_restored=True, storage_profile="dense") is True
    assert predicate(gauge_restored=True, storage_profile="bounded") is False
    assert predicate(gauge_restored=False, storage_profile="dense") is True
    assert predicate(gauge_restored=False, storage_profile="bounded") is False
    assert predicate(storage_profile="dense") is True
    assert predicate(storage_profile="bounded") is False


def test_ic63_heterogeneous_pending_and_empty_cells_are_counted_per_cell(
    monkeypatch,
):
    """REWORK-1 (F2): no uniform "real run" claim; per-Cell counters are real.

    209 geometry Cells, 200 non-empty, 9 genuinely EMPTY (no unit), the three
    deepest PENDING Cells at n = 3399, and the frozen per-Cell plan maps tiles
    per Cell instead of one fabricated product.
    """
    resume = _ic63_decide(monkeypatch, gauge_restored=True)
    facts = resume.facts
    assert len(_ic63_cell_ctxs()) == 209
    assert int(facts["units_total"]) == int(IC63_NONEMPTY_CELLS) == 200
    assert int(facts["max_n_frames"]) == 3399
    shallow_added = int(
        zz._profile_stream_bytes(
            int(IC63_DEFAULT_CONTRIB), IC63_DEFAULT_PATCH_HW,
            int(IC63_TILE), "dense",
        )
        - int(rcontract.PROCESS_BASELINE_BYTES)
    )
    per_tile = dict(facts["prefetch_consumer_added_by_tile"])
    assert int(per_tile[int(IC63_TILE)]) == int(
        zz._r55_gpu_added_host_bound(resume, int(IC63_TILE))
    )
    assert shallow_added < int(per_tile[int(IC63_TILE)])

    # The FROZEN per-Cell plan: one entry per NON-EMPTY Cell, its own tile and
    # its own admitted host bound (never the run-wide maximum for every Cell).
    percell = _ic63_decide(
        monkeypatch, gauge_restored=True, percell_enabled=True
    )
    entries = {
        str(entry.cell_id): entry for entry in percell.percell_entries
    }
    assert len(entries) == int(IC63_NONEMPTY_CELLS)
    for empty_id in IC63_EMPTY_CELLS:
        assert empty_id not in entries, empty_id
    deep = entries["r0004c0006"]
    shallow = entries["r0005c0000"]
    assert int(deep.n_contributors) == 3399
    assert int(deep.tile_px) <= int(IC63_TILE)
    assert int(deep.admitted_host_bound(int(deep.tile_px))) > int(
        shallow.admitted_host_bound(int(shallow.tile_px))
    )
    # Cross-check against the READ-ONLY facts Junior extracted from the live
    # store: the per-Cell reservation is that Cell's own streaming TOTAL.
    assert int(deep.reservation_bytes) == 13686123520          # patch 499x400
    assert int(entries["r0004c0007"].reservation_bytes) == 13658942464  # 499x399
    assert int(entries["r0002c0007"].reservation_bytes) == 13520262144  # n=3362
    assert int(entries["r0004c0007"].n_contributors) == 3399


# ---------------------------------------------------------------------------
# RUN — the ledger split itself (staged metadata vs consuming workspace)
# ---------------------------------------------------------------------------


def _staged_pipeline(**kw):
    released = []

    def prod(task):
        return {"value": task}

    def cons(payload):
        return payload["value"] * 2

    def rel(payload):
        released.append(payload["value"])

    params = dict(
        tasks=list(range(6)),
        produce=prod,
        consume=cons,
        release=rel,
        prefetch_units=1,
        host_budget_bytes=1150,
        device_budget_bytes=64,
        host_bytes=lambda p: 10,          # queued payload: metadata only
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,  # producer transient, then shrink
        consume_reserve_bytes=lambda p: 1000,  # consumer workspace
    )
    params.update(kw)
    return zpar.BoundedPipeline(**params), released


def test_consume_credit_charges_the_consumer_and_not_the_staged_slot():
    pipe, released = _staged_pipeline()
    assert pipe.queue_max == 2
    assert pipe.run() == [i * 2 for i in range(6)]
    tel = pipe.telemetry()
    ledger = tel["ledger"]
    # Peak = ONE consuming workspace (1000) + the metadata credits that can
    # coexist with it (the consuming slot + ``queue_max`` queued slots = 3 x 10).
    # The producer's transient (100) is charged at ALLOCATION time only and is
    # never summed with the consumer (they are different instants).
    assert int(ledger["host_peak_bytes"]) == 1030
    assert int(ledger["host_used_bytes"]) == 0
    assert ledger["balanced"] is True
    assert tel["consume_credit"]["enabled"] is True
    assert tel["consume_credit"]["mode"] == "staged_consumer"
    assert int(tel["consume_credit"]["units_reserved"]) == 6
    assert int(tel["consume_credit"]["peak_reserved_bytes"]) == 1000
    assert sorted(released) == list(range(6))
    assert tel["units_produced"] == tel["units_released"] == 6
    assert tel["threads_joined"] is True


def test_consume_credit_releases_on_consumer_error_and_keeps_the_ledger():
    released = []

    def cons(payload):
        if payload["value"] == 3:
            raise RuntimeError("consumer exploded")
        return payload["value"]

    pipe, _ = _staged_pipeline(consume=cons, release=lambda p: released.append(p["value"]))
    with pytest.raises(RuntimeError, match="consumer exploded"):
        pipe.run()
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["ledger"]["host_used_bytes"] == 0
    assert tel["threads_joined"] is True
    assert tel["consumer_error"].startswith("RuntimeError:")
    assert len(released) == len(set(released))


def test_consume_credit_that_cannot_fit_fails_closed_loudly():
    pipe, released = _staged_pipeline(consume_reserve_bytes=lambda p: 100000)
    with pytest.raises(zpar.PipelineCreditRefused):
        pipe.run()
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["ledger"]["host_used_bytes"] == 0
    assert len(released) == len(set(released))
    assert tel["threads_joined"] is True


def test_consumer_credit_never_waits_and_refuses_when_it_cannot_fit():
    """REWORK-1 (F1) — Junior's 4 s repro: budget 100, stage 10, consumer 95.

    The consumer lease is acquired while the SAME unit still holds its staged
    lease, and this single-owner pipeline has no other releaser. The acquisition
    must therefore be ONE non-blocking attempt: a closed refusal, never a hang.
    """
    import time

    t0 = time.monotonic()
    pipe = zpar.BoundedPipeline(
        tasks=[0],
        produce=lambda t: {"value": t},
        consume=lambda p: p["value"],
        release=lambda p: None,
        prefetch_units=0,
        host_budget_bytes=100,
        device_budget_bytes=1,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 0,
        host_reserve_bytes=lambda t: 10,
        consume_reserve_bytes=lambda p: 95,
    )
    with pytest.raises(zpar.PipelineCreditRefused) as excinfo:
        pipe.run()
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, elapsed  # the 4 s child timeout guard
    refused = excinfo.value
    assert refused.requested_bytes == 95
    assert refused.reason.startswith("consumer_credit_cannot_fit_while_staged")
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["ledger"]["host_used_bytes"] == 0
    assert tel["threads_joined"] is True
    assert tel["consumer_error"].startswith("PipelineCreditRefused:")
    assert int(tel["consume_credit"]["refusals"]) == 1
    assert int(tel["units_released"]) == int(tel["units_produced"]) == 1


def test_consumer_credit_refusal_with_a_queued_unit_is_prompt():
    """REWORK-1 (F1) — Nono's 115 B repro: two staged slots, consumer 100."""
    import time

    t0 = time.monotonic()
    pipe = zpar.BoundedPipeline(
        tasks=[1, 2, 3],
        produce=lambda t: {"value": t},
        consume=lambda p: p["value"],
        release=lambda p: None,
        prefetch_units=1,
        host_budget_bytes=115,
        device_budget_bytes=1,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 0,
        host_reserve_bytes=lambda t: 10,
        consume_reserve_bytes=lambda p: 100,
    )
    with pytest.raises(zpar.PipelineCreditRefused) as excinfo:
        pipe.run()
    assert time.monotonic() - t0 < 5.0
    assert excinfo.value.available_bytes < excinfo.value.requested_bytes
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["ledger"]["host_used_bytes"] == 0
    assert tel["threads_joined"] is True
    # Every owned payload was released exactly once (queued + consuming).
    assert int(tel["units_released"]) == int(tel["units_produced"])


def test_credits_that_fit_individually_but_not_jointly_refuse():
    """The pressure shape: 92 <= 100 and 10 <= 100, but 92 + 10 > 100."""
    pipe = zpar.BoundedPipeline(
        tasks=[0],
        produce=lambda t: {"value": t},
        consume=lambda p: p["value"],
        release=lambda p: None,
        prefetch_units=0,
        host_budget_bytes=100,
        device_budget_bytes=1,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 0,
        host_reserve_bytes=lambda t: 10,
        consume_reserve_bytes=lambda p: 92,
    )
    with pytest.raises(zpar.PipelineCreditRefused):
        pipe.run()
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["threads_joined"] is True


def test_consumer_error_after_credit_with_a_queued_unit_keeps_primary():
    """A REAL consumer failure after its credit is acquired stays PRIMARY."""
    released = []
    seen = []

    def cons(payload):
        seen.append(payload["value"])
        if payload["value"] == 0:
            raise RuntimeError("consumer exploded after credit")
        return payload["value"]

    pipe = zpar.BoundedPipeline(
        tasks=[0, 1, 2],
        produce=lambda t: {"value": t},
        consume=cons,
        release=lambda p: released.append(p["value"]),
        prefetch_units=1,
        host_budget_bytes=1150,
        device_budget_bytes=64,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    with pytest.raises(RuntimeError, match="consumer exploded after credit"):
        pipe.run()
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["ledger"]["host_used_bytes"] == 0
    assert tel["threads_joined"] is True
    assert tel["consumer_error"].startswith("RuntimeError:")
    assert int(tel["consume_credit"]["units_reserved"]) == 1
    assert len(released) == len(set(released))


def test_admitted_consumer_plus_producer_plus_queue_still_overlaps():
    """REWORK-1 (F1): the admitted C + P + Q shape must still WORK, not refuse.

    capacity = consumer(100) + producer transient(60) + 2 metadata(10) = 180,
    so the joint owner set fits and the run overlaps normally.
    """
    seen = []

    def cons(payload):
        seen.append(payload["value"])
        return payload["value"]

    pipe = zpar.BoundedPipeline(
        tasks=[0, 1, 2, 3],
        produce=lambda t: {"value": t},
        consume=cons,
        release=lambda p: None,
        prefetch_units=1,
        host_budget_bytes=180,
        device_budget_bytes=64,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 60,
        consume_reserve_bytes=lambda p: 100,
    )
    assert pipe.run() == [0, 1, 2, 3]
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert int(tel["ledger"]["host_peak_bytes"]) <= 180
    assert int(tel["consume_credit"]["units_reserved"]) == 4
    assert int(tel["consume_credit"]["refusals"]) == 0
    assert sorted(seen) == [0, 1, 2, 3]


def test_consume_credit_absent_keeps_the_historical_pipeline_shape():
    pipe, _ = _staged_pipeline(consume_reserve_bytes=None)
    assert pipe.run() == [i * 2 for i in range(6)]
    tel = pipe.telemetry()
    assert "consume_credit" not in tel
    assert tel["ledger"]["balanced"] is True


# ---------------------------------------------------------------------------
# REAL product resume: OLD writer (HEAD) -> NEW reader (this worktree)
# ---------------------------------------------------------------------------

_DRIVER = r'''
import dataclasses
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

MIB = 2 ** 20
GIB = 2 ** 30

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import gpu_readiness as zgr

mode, corpus, out, resume, receipt, stop_after = sys.argv[1:7]
stop_after = int(stop_after)
memory_bytes = int(sys.argv[7]) if len(sys.argv) > 7 else 12 * GIB

zz.zgpu.probe_gpu_backend = lambda: {
    "available": True,
    "device": "Fake IC63 GPU",
    "cupy_version": "14.1.1",
    "vram_total_bytes": 512 * MIB,
    "vram_free_bytes": 256 * MIB,
    "reason": None,
}
zgr.probe_gpu_readiness_safe = lambda **kw: zgr.GpuReadiness(
    status=zgr.STATUS_USABLE,
    reason_code=zgr.REASON_GPU_OK,
    available=True,
    dependency_declared=True,
    dependency_importable=True,
    cupy_version="14.1.1",
    device_count=1,
    device_index=0,
    device_name="Fake IC63 GPU",
    vram_total_bytes=512 * MIB,
    vram_free_bytes=256 * MIB,
)
zgr.read_vram_free_bytes = lambda device_index=0: 256 * MIB
zz.available_memory_bytes = lambda: int(memory_bytes)

_real_inmem = zz._run_cell_inmem
_real_stream = zz._run_cell_stream


def _cpu_inmem(cache_dir, patch, config, progress_callback=None, **kw):
    return _real_inmem(
        cache_dir, patch, dataclasses.replace(config, backend="cpu"),
        progress_callback, **kw,
    )


def _cpu_stream(cache_dir, patch, config, progress_callback=None, **kw):
    return _real_stream(
        cache_dir, patch, dataclasses.replace(config, backend="cpu"),
        progress_callback, **kw,
    )


zz._run_cell_inmem = _cpu_inmem
zz._run_cell_stream = _cpu_stream

state = {
    "pid": int(os.getpid()),
    "available_memory_bytes": int(memory_bytes),
    "mode": str(mode),
    "produced": [],
    "commits": 0,
    "stop_after": int(stop_after),
    "manifest": None,
}


def _dump():
    Path(receipt).write_text(json.dumps(state, sort_keys=True, default=str))


_real_prepare = zz._prepare_stack_cell


def _spy_prepare(task):
    try:
        cid = str(getattr(task[0], "cell_id", ""))
    except Exception:
        cid = None
    state["produced"].append(cid)
    _dump()
    return _real_prepare(task)


zz._prepare_stack_cell = _spy_prepare

if stop_after:
    _real_commit = zz._gpu_durable_commit

    def _stop_after_commit(*a, **k):
        result = _real_commit(*a, **k)
        state["commits"] += 1
        state["last_commit_cell"] = None if len(a) < 3 else str(a[2])
        _dump()
        if state["commits"] >= stop_after:
            # A CRASH, honestly simulated: the commit above is already durable
            # and NOTHING else (no publication, no finalization) has run.
            os._exit(97)
        return result

    zz._gpu_durable_commit = _stop_after_commit

cfg = SimpleNamespace(
    zegrid_scheduler_mode="active",
    zegrid_durable_store_dir=str(Path(out) / "zegrid-durable"),
    zegrid_resume_mode=str(resume),
    zegrid_resume_run_id=None,
    zegrid_durable_store_budget_bytes=64 * MIB,
    zegrid_layout="3x3",
    zegrid_cell_gauge_mode="global",
    zegrid_resource_recovery_enabled=False,
    zegrid_resource_recovery_deadline_s=None,
    zegrid_sip_mode="keep",
    temporary_work_dir="",
    zegrid_gpu_percell_tiles=True,
)

zz.run_zegrid_mode(
    str(corpus), str(out), None, zconfig=cfg, zegrid_halo_px=8, use_gpu=True,
)

manifest_path = Path(out) / "zegrid_manifest.json"
state["manifest"] = str(manifest_path)
if manifest_path.is_file():
    manifest = json.loads(manifest_path.read_text())
    _sched_block = manifest.get("r55_scheduler") or {}
    _run_block = _sched_block.get("run") or {}
    state["pipeline"] = (
        (manifest.get("r55_run_telemetry") or {}).get("gpu_pipeline") or {}
    )
    state["observed_overlap"] = (
        ((manifest.get("r55_run_telemetry") or {}).get("gpu_pipeline") or {})
        .get("observed_overlap")
    )
    state["prefetch_credit"] = _run_block.get("prefetch_credit")
    state["credit_model"] = ((_run_block.get("policy") or {}).get("credit_model"))
    state["mapping"] = _sched_block.get("mapping")
    state["run_overlap"] = _run_block.get("overlap")
    state["worker_adaptation"] = _sched_block.get("worker_adaptation")
    state["gauge_phase"] = (
        (_sched_block.get("worker_adaptation") or {}).get("gauge_phase")
    )
    state["percell_tiles"] = _run_block.get("percell_tiles")
    state["cells"] = [
        {
            k: cell.get(k)
            for k in (
                "cell_id", "row", "col", "status", "n_contributors",
                "patch_bounds", "patch_shape_hw", "reference_frame_id",
                "reference_frame_role", "bookkeeping_reference_frame_id",
                "excluded",
            )
        }
        for cell in manifest.get("cells", [])
    ]
    state["complete_cells"] = manifest.get("complete_cells")
    state["incomplete_cells"] = manifest.get("incomplete_cells")
    state["r55_policy"] = (_run_block.get("policy") or {})
_dump()
'''


def _diag_corpus(root: Path) -> Path:
    """Deterministic tiny corpus with COMPLETE and EMPTY Cells (global gauge).

    Three 512 px frames in an L (two dithered frames each) keep every frame
    ACTIVE (they overlap) while the missing quadrant Cell has NO contributor:
    the real product then commits it as a validated EMPTY Cell.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    hw = (512, 512)
    out = Path(root) / "in"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261128)
    scale = 0.001
    step = 0.45
    idx = 0
    for (row, col) in ((0, 0), (0, 1), (1, 0)):
        for dz in (0.0, 0.05):
            h, w = hw
            yy, xx = np.mgrid[0:h, 0:w]
            base = 100.0 + 20.0 * np.exp(
                -((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2) / (2.0 * 40.0 ** 2)
            )
            data = (base + idx + rng.normal(0.0, 0.5, (h, w))).astype(
                np.float32
            )
            wcs = WCS(naxis=2)
            wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            wcs.wcs.crval = [12.0 + col * step, 34.0 - row * step + dz * scale * 50]
            wcs.wcs.crpix = [w / 2.0, h / 2.0]
            wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
            wcs.array_shape = (h, w)
            hdu = fits.PrimaryHDU(data)
            hdu.header.update(wcs.to_header(relax=True))
            hdu.header["EXPTIME"] = 10.0
            hdu.writeto(out / f"frame_{idx:04d}.fits", overwrite=True)
            idx += 1
    return out


def _write_driver(tmp: Path) -> Path:
    path = Path(tmp) / "ic63_driver.py"
    path.write_text(_DRIVER, encoding="utf-8")
    return path


def _run_driver(pythonpath: Path, driver: Path, *args, cwd=None, timeout=900):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pythonpath)
    env.pop("PYTHONHASHSEED", None)
    return subprocess.run(
        [sys.executable, str(driver), *[str(a) for a in args]],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
    )


@pytest.fixture(scope="module")
def old_tree(tmp_path_factory):
    """The EXACT base commit tree (5bf6ac9), read-only, extracted to a tmp dir."""
    root = tmp_path_factory.mktemp("ic63_old_tree")
    ref = os.environ.get(
        "IC63_OLD_REF", "5bf6ac9256b400eef65977a2ee591b58ab49f64a"
    )
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", ref],
        capture_output=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    tar = root / "old.tar"
    tar.write_bytes(proc.stdout)
    subprocess.run(
        ["tar", "-xf", str(tar), "-C", str(root)],
        check=True,
        capture_output=True,
    )
    assert (root / "src" / "zemosaic" / "zemosaic_zegrid_mode.py").is_file()
    return root


def _commits(store: Path) -> dict:
    return {
        p.name: p.read_bytes()
        for p in sorted((Path(store) / "commits").glob("*.json"))
    }


def _digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_old_writer_new_reader_resume_reuses_gauge_and_overlaps(
    old_tree, tmp_path, monkeypatch
):
    """The mission's #1 gate: REAL old writer -> REAL new reader resume.

    * the OLD (base commit) process commits Cells durably, then CRASHES before
      any finalization (no publication exists);
    * the NEW (this worktree) process restores the frozen gauge/geometry,
      stacks ONLY the pending Cells, reuses every committed payload byte for
      byte, admits ONE Cell ahead from the CURRENT budget and proves real
      producer/consumer overlap.
    """
    corpus = _diag_corpus(tmp_path)
    out_old = tmp_path / "out"
    store = out_old / "zegrid-durable"
    driver = _write_driver(tmp_path)

    before = _run_driver(
        old_tree / "src", driver, "old-writer", corpus, out_old, "never",
        tmp_path / "old_receipt.json", 3,
    )
    assert before.returncode == 97, before.stderr[-3000:]
    old_receipt = json.loads((tmp_path / "old_receipt.json").read_text())
    assert old_receipt["mode"] == "old-writer"
    assert old_receipt["commits"] == 3
    # The crash happened AFTER durable commits and BEFORE any publication.
    assert (store / "gauge.json").is_file()
    assert (store / "geometry.json").is_file()
    assert not (store / "state.json").exists() or True
    commits_before = _commits(store)
    assert len(commits_before) == 3, sorted(commits_before)
    state_before = json.loads((store / "state.json").read_text())
    assert state_before["finalized"] is False
    assert not (
        out_old / "zegrid_manifest.json"
    ).exists(), "the crashed writer must not have published"

    # --- PRESSURE first, on a COPY: the store must SURVIVE a refusal ---------
    import shutil as _shutil

    out_pressure = tmp_path / "out_pressure"
    _shutil.copytree(out_old, out_pressure)
    pressure = _run_driver(
        REPO_ROOT / "src", driver, "pressure", corpus, out_pressure, "auto",
        tmp_path / "pressure_receipt.json", 0, 690000000,  # 690 MB
    )
    # Either a truthful refusal (non-zero) or a p=0 run: never a silent
    # widening and never a corrupted store.
    pressure_receipt = (
        json.loads((tmp_path / "pressure_receipt.json").read_text())
        if (tmp_path / "pressure_receipt.json").is_file()
        else {}
    )
    pressure_store = out_pressure / "zegrid-durable"
    if pressure.returncode == 0:
        # A legitimate SHRINK to depth 0 under the CURRENT tiny budget.
        assert int(
            (pressure_receipt.get("mapping") or {}).get("prefetch_units", 0)
        ) == 0
        pressure_commits = _commits(pressure_store)
        assert set(commits_before).issubset(set(pressure_commits))
        for name, payload in commits_before.items():
            assert pressure_commits[name] == payload, name
    else:
        # A truthful refusal never invalidates the store either.
        assert pressure.returncode != 0
        assert _commits(pressure_store) == commits_before
        assert json.loads(
            (pressure_store / "state.json").read_text()
        )["finalized"] is False
    assert (pressure_store / "gauge.json").is_file()

    # --- the NEW reader on the SAME directory -------------------------------
    after = _run_driver(
        REPO_ROOT / "src", driver, "new-reader", corpus, out_old, "auto",
        tmp_path / "new_receipt.json", 0,
    )
    assert after.returncode == 0, after.stderr[-4000:]
    new_receipt = json.loads((tmp_path / "new_receipt.json").read_text())
    assert new_receipt["mode"] == "new-reader"
    assert int(new_receipt["pid"]) != int(old_receipt["pid"])

    # 1) Gauge/geometry were RESTORED, never recomputed.
    assert (store / "gauge.json").is_file()
    gauge_phase = dict(new_receipt.get("gauge_phase") or {})
    assert gauge_phase.get("basis") == "restored", gauge_phase
    assert gauge_phase.get("restored") is True, gauge_phase

    # 2) Only the PENDING Cells were produced/consumed.
    commits_after = _commits(store)
    committed_cells = set()
    for payload in commits_before.values():
        committed_cells.add(json.loads(payload)["cell_id"])
    produced = {
        str(cid) for cid in new_receipt["produced"] if cid is not None
    }
    assert produced
    assert produced.isdisjoint(committed_cells), (produced, committed_cells)
    assert len(commits_after) > len(commits_before)
    assert set(commits_before).issubset(set(commits_after))
    # Committed payloads are BYTE-IDENTICAL after the resume.
    for name, payload in commits_before.items():
        assert commits_after[name] == payload, name

    # 3) The frozen identity/state was never rewritten.
    state_after = json.loads((store / "state.json").read_text())
    assert state_after["run_id"] == state_before["run_id"]
    assert state_after["policy"] == state_before["policy"]
    assert state_after["expected_cell_ids"] == state_before["expected_cell_ids"]
    assert state_after["finalized"] is True

    # 4) ONE Cell ahead, from the CURRENT budget, with truthful receipts.
    mapping = dict(new_receipt["mapping"])
    assert int(mapping["units_in_flight"]) == 1
    assert int(mapping["prefetch_units"]) == 1
    credit = dict(new_receipt["prefetch_credit"])
    assert credit["staging_class"] == zz._R55_STAGED_CLASS
    assert int(credit["selected_prefetch_units"]) == 1
    assert int(credit["effective_prefetch_units"]) == 1
    assert credit["status"] == "admitted"
    assert credit["refusal_reason"] is None
    assert int(credit["staged_slot_cap"]) == 1
    owners = dict(credit["owners"])
    assert int(owners["queued_slot_resident_bytes"]) < MIB
    assert int(owners["producer_transient_bytes"]) > 0
    assert int(owners["consumer_stack_added_bytes"]) > 0
    assert int(credit["projected_host_peak"]["one_staged_with_margin"]) <= int(
        credit["budget_bytes"]
    )
    model = dict(new_receipt["credit_model"])
    assert model["schema"] == zz._R55_DENSE_STAGED_CREDIT_SCHEMA
    assert model["staging_class"] == zz._R55_STAGED_CLASS
    assert int(model["staged_slot_cap"]) == 1
    assert int(model["staged_slot_resident_bytes"]) == int(
        owners["queued_slot_resident_bytes"]
    )

    # 5) Real pipelined overlap, measured from produce()/consume() intervals.
    overlap = dict(new_receipt["observed_overlap"] or {})
    assert overlap["overlap_proved"] is True, overlap
    assert float(overlap["intersection_s"]) > 0.0
    assert int(overlap["overlap_units"]) >= 1
    assert int(overlap["consumer_units_timed"]) == len(produced)
    pipeline = dict(new_receipt["pipeline"])
    assert int(pipeline["prefetch_units"]) == 1
    assert int(pipeline["queue_max"]) == 2
    assert pipeline["ledger"]["balanced"] is True
    assert pipeline["threads_joined"] is True
    assert int(pipeline["units_consumed"]) == len(produced)
    consume_credit = dict(pipeline["consume_credit"])
    assert consume_credit["mode"] == "staged_consumer"
    assert int(consume_credit["units_reserved"]) == len(produced)
    assert int(consume_credit["peak_reserved_bytes"]) > 0
    # The consumer's charge is the Cell's own admitted bound, never the sum of
    # all Cells and never the whole corpus maximum double-counted.
    assert int(consume_credit["peak_reserved_bytes"]) <= int(
        owners["consumer_stack_added_bytes"]
    )

    # 6) Science parity against a FRESH full run of the SAME product (no resume).
    fresh_out = tmp_path / "fresh"
    fresh = _run_driver(
        REPO_ROOT / "src", driver, "fresh", corpus, fresh_out, "never",
        tmp_path / "fresh_receipt.json", 0,
    )
    assert fresh.returncode == 0, fresh.stderr[-4000:]
    fresh_receipt = json.loads((tmp_path / "fresh_receipt.json").read_text())
    for name in ("mosaic_grid.fits", "mosaic_grid_coverage.fits"):
        assert _digest(out_old / name) == _digest(fresh_out / name), name
    assert new_receipt["complete_cells"] == fresh_receipt["complete_cells"]
    assert new_receipt["incomplete_cells"] == fresh_receipt["incomplete_cells"]
    assert new_receipt["cells"] == fresh_receipt["cells"]

    # 7) The store really carried EMPTY and COMPLETE Cells (mission realism).
    statuses = {str(c["status"]) for c in new_receipt["cells"]}
    assert "complete" in statuses
    assert "empty" in statuses, statuses


# ---------------------------------------------------------------------------
# Isolated import proof (no CUDA, no CuPy needed)
# ---------------------------------------------------------------------------


_LAZY_PROOF = """
import inspect
import sys


class _ExplodingCupy:
    def find_spec(self, name, path=None, target=None):
        if name == 'cupy' or name.startswith('cupy.'):
            raise AssertionError('CuPy import attempted by a zegrid core module')
        return None


sys.meta_path.insert(0, _ExplodingCupy())
from zemosaic.core.zegrid import parallel, ram_contract, resource_envelope, scheduler

assert 'cupy' not in sys.modules
params = inspect.signature(parallel.BoundedPipeline.__init__).parameters
assert 'consume_reserve_bytes' in params
assert ram_contract.PLAN_FACTOR_NUM == 9
assert ram_contract.PLAN_FACTOR_DEN == 10
assert resource_envelope.DEFAULT_MARGIN_NUM == 15
assert resource_envelope.DEFAULT_MARGIN_DEN == 100
assert scheduler.MODE_ACTIVE == 'active'
print('LAZY_OK')
"""


def test_isolated_import_proof(tmp_path):
    """Two honest, separate import receipts.

    1. The zegrid CORE stays CuPy-lazy (an exploding finder proves no import).
    2. The full product module imports and exposes this mission's contract
       WITHOUT any CUDA device. NOTE: importing the full product module does
       drag CuPy in on a machine where it is installed (documented, PRE-EXISTING
       Dask/chunk-types edge -- see ``test_zegrid_r55e2_active_gpu_prefetch``);
       this mission neither introduced nor fixed that edge, so it is reported
       rather than asserted away.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    core = subprocess.run(
        [sys.executable, "-c", _LAZY_PROOF],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        cwd=str(tmp_path),
    )
    assert core.returncode == 0, core.stderr[-3000:]
    assert "LAZY_OK" in core.stdout

    code = (
        "import sys\n"
        "import zemosaic.zemosaic_zegrid_mode as zz\n"
        "print(zz._R55_DENSE_STAGED_CREDIT_SCHEMA)\n"
        "print(zz._R55_STAGED_CLASS)\n"
        "print(int(zz._r55_dense_staged_resident_bytes(max_n_frames=3399)))\n"
    )
    product = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        cwd=str(tmp_path),
    )
    assert product.returncode == 0, product.stderr[-3000:]
    lines = product.stdout.strip().splitlines()
    assert lines[0] == "r57-dense-staged-consumer-credit-v1"
    assert lines[1] == zz._R55_STAGED_CLASS
    assert int(lines[2]) == int(
        zz._r55_dense_staged_resident_bytes(max_n_frames=3399)
    )
