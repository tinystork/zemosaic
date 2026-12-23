"""ZM-PER-CELL-GAUGE-PARALLEL: bounded RAM-accounting regressions.

These tests pin the Nono-confirmed F1/F2/F3/F5 defects:

* trial worker shrink recomputes ``concurrent_producer_bytes``;
* all producer-owner sites share one expression / no old 2-frame inline formula
  remains;
* global/auto-global never pays or reports a phantom per-cell gauge workspace;
* the priced per-cell gauge worker count is CPU-clamped exactly like runtime,
  while cache-worker pricing keeps the actual cache worker count.
* ACTIVE auto resolution rebuilds a final effective-mode authority before
  launch; auto->per_cell cannot retain cache-only facts/contexts.
"""

from __future__ import annotations

import inspect
import os
from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.canonical_streaming import (
    FixedNormalization,
    resolve_gauge_workers,
)
from zemosaic.core.zegrid import parallel as zpar
from zemosaic.core.zegrid import photometric as zphot
from zemosaic.core.zegrid import ram_contract as rcontract


def _bundle(*, budget_bytes=4 * 1024**3, gauge_workers=14, cache_build_workers=14):
    return SimpleNamespace(
        layout={"nx": 1, "ny": 1},
        envelope=SimpleNamespace(
            budget_bytes=int(budget_bytes),
            layout=(1, 1),
            refinement_rank=1,
            pinned=False,
        ),
        gauge_workers=int(gauge_workers),
        cache_build_workers=int(cache_build_workers),
        gauge_memory_model=None,
    )


def _cell_ctxs(px):
    side = int(round(px**0.5))
    cell = SimpleNamespace(
        cell_id="r0c0",
        core=SimpleNamespace(x0=0, y0=0, x1=side, y1=side),
    )
    patch = SimpleNamespace(
        patch=SimpleNamespace(x0=0, y0=0, x1=side, y1=side,
                              width=side, height=side),
        patch_shape_hw=(side, side),
    )
    mem = SimpleNamespace(patch_ids=("f0", "f1"), core_ids=("f0", "f1"))
    return [(0, 0, cell, patch, mem)]


def _canvas(px):
    side = int(round(px**0.5))
    return SimpleNamespace(width=side, height=side, canvas_id="c1")


def test_producer_owner_helper_modes_and_cpu_clamp(monkeypatch):
    px = 1_000_000
    channels = 3
    cache_w = 14
    cache_owner = int(
        rcontract.cache_per_cell_bytes(
            rcontract.PROCESS_BASELINE_BYTES,
            cache_w,
            int(zpar.cache_footprint_bytes(px)),
        )
    )

    # global / auto / None: cache owner only, no phantom per-cell workspace.
    for mode in ("global", "auto", None):
        assert zz._producer_owner_bytes(
            px, channels, cache_w, cell_gauge_mode=mode
        ) == cache_owner

    # per_cell: CPU-clamped gauge worker count; cache count stays actual.
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert resolve_gauge_workers(cache_w) == 4
    expected = max(
        cache_owner,
        zz._cell_norm_workspace_bytes(px, channels, 4),
    )
    got = zz._producer_owner_bytes(px, channels, cache_w, cell_gauge_mode="per_cell")
    assert got == int(expected)
    stale_unclamped = max(
        cache_owner,
        zz._cell_norm_workspace_bytes(px, channels, cache_w),
    )
    assert got != int(stale_unclamped)
    assert int(stale_unclamped) > got


@pytest.mark.parametrize("mode", ["per_cell", "global", "auto", None])
def test_trial_with_workers_recomputes_producer_bytes(mode):
    px = 1_000_000
    channels = 3
    base = {
        "worst_patch_px": int(px),
        "channels": int(channels),
        "cache_workers": 14,
        "gauge_workers": 14,
        "cell_gauge_mode": mode,
        "concurrent_producer_bytes": zz._producer_owner_bytes(
            px, channels, 14, cell_gauge_mode=mode
        ),
    }
    trial = zz._r55_trial_with_workers(base, 4, 4)
    expected = zz._producer_owner_bytes(
        px, channels, 4, cell_gauge_mode=mode
    )
    assert trial["gauge_workers"] == 4
    assert trial["cache_workers"] == 4
    assert trial["concurrent_producer_bytes"] == int(expected)
    # The stale pre-shrink value must have been replaced.
    assert trial["concurrent_producer_bytes"] != base["concurrent_producer_bytes"]


@pytest.mark.parametrize("mode", ["global", "auto", "per_cell"])
def test_active_facts_gates_per_cell_workspace_by_effective_mode(mode, tmp_path):
    px = 1_000_000
    facts = zz._r55_active_facts(
        bundle=_bundle(),
        cell_ctxs=_cell_ctxs(px),
        canvas=_canvas(px),
        halo_px=4,
        cache_root=str(tmp_path),
        output_dir=str(tmp_path),
        frame_ids=("f0", "f1"),
        cell_gauge_mode=mode,
    )
    assert facts["cell_gauge_mode"] == mode
    cache_w = int(facts["cache_workers"])
    cache_owner = int(
        rcontract.cache_per_cell_bytes(
            rcontract.PROCESS_BASELINE_BYTES,
            cache_w,
            int(zpar.cache_footprint_bytes(px)),
        )
    )
    if mode == "per_cell":
        expected = max(
            cache_owner,
            zz._cell_norm_workspace_bytes(px, 3, resolve_gauge_workers(cache_w)),
        )
        assert int(facts["concurrent_producer_bytes"]) == int(expected)
        assert int(facts["concurrent_producer_bytes"]) > cache_owner
    else:
        assert int(facts["concurrent_producer_bytes"]) == cache_owner


def test_all_producer_owner_sites_use_shared_helper():
    src = inspect.getsource(zz)
    # Old inline 2-frame producer-owner formulas must not exist anywhere.
    assert "2 * int(px) * (int(_channels) * 4 + 1)" not in src
    assert "2 * _px * (3 * 4 + 1)" not in src
    assert "2 * int(trial_facts[\"worst_patch_px\"])" not in src
    # The shared expression is called from all producer-owner sites:
    # active facts, trial recompute, GPU pair contexts, per-cell owner,
    # runtime reserve, retry helper (>= 6 call sites).
    assert src.count("_producer_owner_bytes(") >= 6


@pytest.mark.parametrize("effective_mode", ["per_cell", "global"])
def test_post_auto_lifecycle_rebuilds_effective_launch_facts(
    effective_mode, tmp_path, monkeypatch
):
    """preflight auto -> frozen verdict -> final launch facts, in order.

    This is the r2 regression: r1 had only the first facts object and launch
    reused it after auto froze.  The post-auto authority must be a new dict,
    retain the already-admitted worker ceilings, rebuild phase requests, and
    carry the effective producer owner into every later trial.
    """
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    px = 1_000_000
    pre_bundle = _bundle(gauge_workers=14, cache_build_workers=14)
    preflight = zz._r55_active_facts(
        bundle=pre_bundle,
        cell_ctxs=_cell_ctxs(px),
        canvas=_canvas(px),
        halo_px=4,
        cache_root=str(tmp_path),
        output_dir=str(tmp_path),
        frame_ids=("f0", "f1"),
        cell_gauge_mode="auto",
    )
    assert preflight["cell_gauge_mode"] == "auto"

    # Model a preflight admission that already shrank both worker ceilings.
    admitted = _bundle(gauge_workers=8, cache_build_workers=8)
    final = zz._r55_post_auto_facts(
        preflight, admitted, effective_mode
    )

    assert final is not preflight
    assert preflight["cell_gauge_mode"] == "auto"  # old authority immutable
    assert final["cell_gauge_mode"] == effective_mode
    assert final["gauge_workers"] == 8
    assert final["cache_workers"] == 8
    assert zz._r55_fact_gauge_ladder(final) == (8,)
    assert final["budget_bytes"] == admitted.envelope.budget_bytes
    assert final["requests"] == zz._r55_active_phase_requests(final)

    expected_owner = zz._producer_owner_bytes(
        px, 3, 8, cell_gauge_mode=effective_mode
    )
    assert final["concurrent_producer_bytes"] == expected_owner
    cache_only_same_workers = zz._producer_owner_bytes(
        px, 3, 8, cell_gauge_mode="auto"
    )
    if effective_mode == "per_cell":
        assert final["concurrent_producer_bytes"] > cache_only_same_workers
    else:
        assert final["concurrent_producer_bytes"] == cache_only_same_workers

    # A launch/retry worker shrink remains on the effective frozen mode; it
    # cannot fall back to the old auto/cache-only producer price.
    launch = zz._r55_trial_with_workers(final, 2, 2)
    assert launch["cell_gauge_mode"] == effective_mode
    assert launch["concurrent_producer_bytes"] == zz._producer_owner_bytes(
        px, 3, 2, cell_gauge_mode=effective_mode
    )


def test_post_auto_authority_rebuilds_decisions_not_one_facts_field():
    run_src = inspect.getsource(zz._run_single)
    assert "_r55_post_auto_facts" not in run_src  # decision owns the rebuild
    assert "facts_override=_post_auto_old_decision.facts" in run_src
    assert "_r55_cap_post_auto_cpu_decision" in run_src
    assert "_r55_assert_post_auto_gpu_reprice" in run_src
    assert "percell_tile_caps=_post_auto_percell_caps" in run_src
    assert "execution_ceiling=_post_auto_old_candidate" in run_src
    assert "_r55_active_gpu_admit" in run_src
    apply_src = inspect.getsource(zz._r55_active_apply)
    assert "_producer_owner_bytes(" in apply_src


@pytest.mark.parametrize("effective_mode", ["per_cell", "global"])
def test_effective_authority_validator_covers_cpu_gpu_and_retry_facts(
    effective_mode, tmp_path, monkeypatch
):
    """A stale GPU context or retry facts cannot pass final launch authority."""
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    px = 1_000_000
    preflight = zz._r55_active_facts(
        bundle=_bundle(),
        cell_ctxs=_cell_ctxs(px),
        canvas=_canvas(px),
        halo_px=4,
        cache_root=str(tmp_path),
        output_dir=str(tmp_path),
        frame_ids=("f0", "f1"),
        cell_gauge_mode="auto",
    )
    final = zz._r55_post_auto_facts(
        preflight, _bundle(gauge_workers=8, cache_build_workers=8),
        effective_mode,
    )
    owner = final["concurrent_producer_bytes"]

    cpu = SimpleNamespace(facts=final)
    assert zz._r55_validate_effective_active_authority(
        cpu, effective_mode
    ) == owner

    gpu = SimpleNamespace(
        facts=final,
        gpu_context=SimpleNamespace(concurrent_producer_bytes=owner),
    )
    assert zz._r55_validate_effective_active_authority(
        gpu, effective_mode
    ) == owner

    stale_gpu = SimpleNamespace(
        facts=final,
        gpu_context=SimpleNamespace(
            concurrent_producer_bytes=zz._producer_owner_bytes(
                px, 3, 8, cell_gauge_mode=(
                    "global" if effective_mode == "per_cell" else "per_cell"
                ),
            )
        ),
    )
    if stale_gpu.gpu_context.concurrent_producer_bytes == owner:
        stale_gpu.gpu_context.concurrent_producer_bytes += 1
    with pytest.raises(Exception, match="stale producer owner"):
        zz._r55_validate_effective_active_authority(
            stale_gpu, effective_mode
        )

    stale_retry = dict(final, cell_gauge_mode="auto")
    with pytest.raises(Exception, match="does not match"):
        zz._r55_validate_effective_active_authority(
            SimpleNamespace(facts=stale_retry), effective_mode
        )


class _MiniProvider:
    def __init__(self, frames, supports, frame_ids):
        self._frames = frames
        self._supports = supports
        self.frame_ids = tuple(frame_ids)
        self.n_frames = len(frames)
        self.height, self.width = frames[0].shape[:2]
        self.channels = frames[0].shape[2]
        self.original_mono = False
        self.original_ndim = 3
        self.original_shape = tuple(frames[0].shape)
        self.bytes_read = 0

    def get_raw_frame(self, i):
        return self._frames[i], self._supports[i]

    def close(self):
        return None


@pytest.mark.parametrize("mode", ["global", "auto"])
def test_prepare_non_per_cell_telemetry_has_zero_gauge_workers(mode, monkeypatch):
    from zemosaic.core.canonical_engine import CanonicalStackRequest

    h = w = 16
    rng = np.random.default_rng(3)
    frames = [
        (1000.0 + 10.0 * k + rng.normal(0, 2, (h, w, 3))).astype(np.float32)
        for k in range(4)
    ]
    supports = [np.ones((h, w), dtype=bool) for _ in range(4)]
    frame_ids = [f"f{k}" for k in range(4)]
    provider = _MiniProvider(frames, supports, frame_ids)
    req = CanonicalStackRequest(
        images=[None] * 4, geometric_support=[None] * 4,
        normalization="sky_mean", weighting="noise_variance",
        rejection="none", combine="mean", reference_index=None,
        taper="none", taper_px=0.0, taper_floor=0.0, backend="cpu",
        equalize_rgb=False, sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.05, winsor_limit_high=0.05,
    )
    config = SimpleNamespace(**{**req.__dict__, "cell_gauge_mode": mode})
    global_gauge = FixedNormalization(
        reference_index=0,
        coefficients=np.stack(
            [np.ones((4, 3), dtype=np.float64),
             np.zeros((4, 3), dtype=np.float64)],
            axis=-1,
        ),
        norm_active=np.ones(4, dtype=bool),
        weights=np.ones(4, dtype=np.float64),
        weight_active=np.ones(4, dtype=bool),
        exclusions=(),
        frame_ids=frame_ids,
    )
    monkeypatch.setattr(zz, "_STACK_CONFIG", config)
    monkeypatch.setattr(zz, "_STACK_GAUGE", global_gauge)
    monkeypatch.setattr(zz, "_STACK_GLOBAL_FRAME_IDS", list(frame_ids))
    monkeypatch.setattr(zz, "_STACK_DESCS", None)
    monkeypatch.setattr(zz, "_STACK_CANVAS", None)
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "dense")
    monkeypatch.setattr(zz, "_STACK_LIVE_TELEMETRY", None)
    monkeypatch.setattr(
        zz, "_build_one_cell_cache",
        lambda *a, **k: {"n_frames": 4, "total_bytes": 0},
    )
    monkeypatch.setattr(zz, "_make_cell_provider", lambda *a, **k: provider)
    monkeypatch.setattr(zz.zxe, "reset_reproject_path_stats", lambda: None)
    monkeypatch.setattr(
        zz.zxe, "get_reproject_path_stats",
        lambda: SimpleNamespace(to_dict=lambda: {}),
    )
    monkeypatch.setattr(
        zphot,
        "compute_cell_gauge",
        lambda *a, **k: pytest.fail("per-cell gauge called in non-per-cell mode"),
    )
    cell = SimpleNamespace(
        cell_id="r0c0", row=0, col=0,
        core=SimpleNamespace(x0=0, y0=0, x1=w, y1=h),
    )
    patch = SimpleNamespace(
        patch=SimpleNamespace(x0=0, y0=0, x1=w, y1=h, width=w, height=h),
        patch_shape_hw=(h, w),
    )
    mem = SimpleNamespace(patch_ids=tuple(frame_ids), core_ids=tuple(frame_ids),
                          cell_id="r0c0")
    prepared = zz._prepare_stack_cell(
        (cell, patch, mem, "/tmp/zm-gauge-accounting-test", "inmem", 1024),
        cache_workers=4,
    )
    assert prepared["cell_gauge_mode"] == mode
    assert prepared["gauge_workers"] == 0
    assert prepared["gauge_storage"]["gauge_workers"] == 0
    assert prepared["gauge_storage"]["gauge_compute_s"] >= 0.0
    assert prepared["cell_fixed"].frame_ids == tuple(frame_ids)


@pytest.mark.parametrize("percell_enabled", [False, True])
def test_post_auto_gpu_reprice_whole_run_and_percell_m45_witness(
    percell_enabled, tmp_path, monkeypatch
):
    """Regression for M45 S50 post-auto GPU refusal (13298932814 -> 13447165049).

    Proves on the REAL ``_r55_active_gpu_decide`` + ``_r55_active_gpu_admit``
    path (both whole-run and ``zegrid_gpu_percell_tiles=True``):

    1. ``auto -> per_cell`` legitimately raises ``host_peak_bytes`` by the
       exact producer-owner delta (+148,232,235 B on an 845x619 patch with 14
       workers and ``prefetch_units >= 1``) and is ADMITTED within ``B_plan``;
    2. In per-Cell GPU mode, heterogeneous Cells keep their own preflight tile
       ceiling (shallow Cell is NOT collapsed to the deep reference Cell's
       smaller tile), and recovered VRAM after the gauge cannot grow any Cell's
       tile above its preflight ceiling;
    3. ``facts_override`` freezes ``post_auto_effective_mode=True`` and the
       global-gauge worker ladder on BOTH whole-run and per-Cell GPU paths;
    4. ``auto -> global`` still strictly rejects any host byte growth, and
       ``auto -> per_cell`` still strictly rejects tile, VRAM, disk, worker or
       prefetch growth.
    """
    from dataclasses import replace
    from zemosaic.core.zegrid import gpu_readiness as zgr
    from zemosaic.core.zegrid import scheduler as zsched

    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    raw_ram = 22 * 1024**3
    plan_obs = rcontract.Observation.plan(raw_ram)
    vram_free_pre = 7_130_000_000
    vram_total = 8 * 1024**3

    # Cell 0: M45 15x10 interior patch (845 x 619 = 523,055 px), shallow (32 frames -> large tile)
    # Cell 1: slightly smaller patch (840 x 615), deep (1200 frames -> smaller tile)
    h0, w0, n0 = 845, 619, 32
    h1, w1, n1 = 840, 615, 1200
    fids = tuple(f"f{i:04d}" for i in range(n1))

    def _mk_cell(cid, r, c, h, w, n):
        cell = SimpleNamespace(
            cell_id=cid,
            row=r,
            col=c,
            core=SimpleNamespace(x0=0, y0=0, x1=w - 256, y1=h - 256),
        )
        patch = SimpleNamespace(
            patch=SimpleNamespace(x0=0, y0=0, x1=w, y1=h, width=w, height=h),
            patch_shape_hw=(h, w),
        )
        mem = SimpleNamespace(
            cell_id=cid, patch_ids=fids[:n], core_ids=fids[:n]
        )
        return (r, c, cell, patch, mem)

    c0 = _mk_cell("r0000c0000", 0, 0, h0, w0, n0)
    c1 = _mk_cell("r0000c0001", 0, 1, h1, w1, n1)
    cell_ctxs = [c0, c1] if percell_enabled else [c0]
    canvas = SimpleNamespace(width=5444, height=5885, canvas_id="m45_witness")

    cache_fp = int(zpar.cache_footprint_bytes(h0 * w0))
    shared = int(rcontract.PROCESS_BASELINE_BYTES)
    cell_specs = [
        (item[2], item[3], item[4], str(tmp_path / item[2].cell_id), "stream", 0, 0)
        for item in cell_ctxs
    ]
    cell_tasks = [
        zz._cell_task(
            item[2], item[3], item[4], str(tmp_path / item[2].cell_id), "stream", 0, "bounded"
        )
        for item in cell_ctxs
    ]
    base_env = rcontract.PlanEnvelope(
        phase=rcontract.PHASE_PLAN,
        raw_available_bytes=int(plan_obs.raw_available_bytes),
        factor_num=int(plan_obs.factor_num),
        factor_den=int(plan_obs.factor_den),
        budget_bytes=int(plan_obs.budget_bytes),
        layout=(len(cell_ctxs), 1),
        refinement_rank=1,
        cpu_tile=64,
        gpu_tile=None,
        backend=rcontract.BACKEND_CPU,
        cells_in_flight=1,
        cache_workers_per_cell=14,
        shared_bytes=shared,
        stack_total_bytes=shared + 1024,
        cache_total_bytes=shared + 1024,
        aggregate_bytes=shared + 2048,
        pinned=False,
        reason="test initial",
    )
    (tmp_path / "cache").mkdir()
    (tmp_path / "out").mkdir()
    initial_bundle = zz.ExecutionBundle(
        layout={"nx": len(cell_ctxs), "ny": 1},
        cell_ctxs=cell_ctxs,
        footprints={},
        cpu_streaming={"selected_tile_size": 64},
        cpu_streaming_tile=64,
        gpu_tile_size=None,
        gpu_streaming_tile=None,
        gpu_streaming_host_peak_bytes=None,
        gpu_used=False,
        gpu_pre_execution_fallback=None,
        cell_specs=cell_specs,
        cell_tasks=cell_tasks,
        plan={},
        chosen_mode="stream",
        cells_in_flight=1,
        cache_workers_per_cell=14,
        per_cell_footprint=shared + 1024,
        cpu_fallback_info={"feasible": True, "mode": "stream", "tile": 64, "cells_in_flight": 1, "cache_workers_per_cell": 14},
        cpu_fallback_plan={},
        cpu_fallback_tasks=cell_tasks,
        envelope=base_env,
        shared_bytes=shared,
        cache_worker_footprint_bytes=cache_fp,
        worst_patch_px=h0 * w0,
        gauge_workers=11,
        cache_build_workers=14,
        worker_budget_bytes=int(plan_obs.budget_bytes),
        attempts=[],
        gauge_memory_model=None,
        storage_profile="bounded",
    )
    zz._STACK_STORAGE_PROFILE = "bounded"

    readiness_pre = zgr.GpuReadiness(
        status="usable",
        reason_code="R55_GPU_OK",
        available=True,
        dependency_declared=True,
        dependency_importable=True,
        cupy_version="14.1.1",
        device_count=1,
        device_index=0,
        device_name="NVIDIA GeForce RTX 3070 Laptop GPU",
        vram_total_bytes=vram_total,
        vram_free_bytes=vram_free_pre,
    )
    gpu_probe_pre = {
        "available": True,
        "device": "NVIDIA GeForce RTX 3070 Laptop GPU",
        "vram_total_bytes": vram_total,
        "vram_free_bytes": vram_free_pre,
    }

    # 1. Preflight under unresolved 'auto'
    pre_dec = zz._r55_active_gpu_decide(
        bundle=initial_bundle,
        cell_ctxs=cell_ctxs,
        canvas=canvas,
        halo_px=128,
        cache_root=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "out"),
        frame_ids=fids,
        gpu_probe=gpu_probe_pre,
        readiness=readiness_pre,
        percell_enabled=percell_enabled,
        cell_gauge_mode="auto",
    )
    pre_bundle, pre_cand, pre_map, _, _ = zz._r55_active_gpu_admit(
        initial_bundle=initial_bundle,
        decision=pre_dec,
        available_fn=lambda: raw_ram,
        vram_free_fn=lambda: vram_free_pre,
    )
    assert pre_cand.prefetch_units >= 1
    assert pre_cand.workers_per_unit == 14

    old_percell = getattr(pre_dec, "percell_plan", None)
    percell_caps = (
        None
        if old_percell is None
        else {str(e.cell_id): int(e.tile_px) for e in old_percell.entries}
    )
    if percell_enabled:
        assert old_percell is not None
        # Shallow cell 0 gets a strictly larger GPU tile than deep cell 1.
        assert old_percell.entry_for("r0000c0000").tile_px > old_percell.entry_for("r0000c0001").tile_px

    # 2a. Exact M45 witness at constant VRAM: same tile_px, host_peak_bytes
    # increases by +148,232,235 B (where assert_joint_shrink_only failed).
    post_same_dec = zz._r55_active_gpu_decide(
        bundle=pre_bundle,
        cell_ctxs=pre_bundle.cell_ctxs,
        canvas=canvas,
        halo_px=128,
        cache_root=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "out"),
        frame_ids=fids,
        gpu_probe=gpu_probe_pre,
        readiness=readiness_pre,
        max_gpu_tile=(
            None if old_percell is not None else int(pre_map["gpu_streaming_tile"])
        ),
        percell_enabled=bool(old_percell is not None),
        percell_tile_caps=percell_caps,
        cell_gauge_mode="per_cell",
        facts_override=pre_dec.facts,
        execution_ceiling=pre_cand,
    )
    _, post_same_cand, _, _, _ = zz._r55_active_gpu_admit(
        initial_bundle=pre_bundle,
        decision=post_same_dec,
        available_fn=lambda: raw_ram,
        vram_free_fn=lambda: vram_free_pre,
    )
    assert post_same_cand.tile_px == pre_cand.tile_px
    assert post_same_cand.host_peak_bytes > pre_cand.host_peak_bytes
    if not percell_enabled:
        assert post_same_cand.host_peak_bytes - pre_cand.host_peak_bytes == 148_232_235
    same_active = (post_same_dec.facts or {}).get("active") or ()
    same_ref_cid = str(same_active[0][0].cell_id) if len(same_active) == 1 else None
    zz._r55_assert_post_auto_gpu_reprice(
        pre_cand,
        post_same_cand,
        effective_mode="per_cell",
        old_percell=old_percell,
        new_percell=getattr(post_same_dec, "percell_plan", None),
        new_ref_cell_id=same_ref_cid,
    )
    if percell_enabled:
        same_percell = post_same_dec.percell_plan
        assert same_percell.entry_for("r0000c0000").tile_px == old_percell.entry_for("r0000c0000").tile_px
        assert same_percell.entry_for("r0000c0001").tile_px == old_percell.entry_for("r0000c0001").tile_px
        assert same_percell.entry_for("r0000c0000").tile_px > same_percell.entry_for("r0000c0001").tile_px

    # ...while 'global' mode STILL rejects that host byte growth!
    with pytest.raises(zsched.GrowthRejected):
        zz._r55_assert_post_auto_gpu_reprice(
            pre_cand,
            post_same_cand,
            effective_mode="global",
            old_percell=old_percell,
            new_percell=getattr(post_same_dec, "percell_plan", None),
        )

    # 2b. Simulate VRAM recovery (+512 MiB) after the global gauge finishes:
    # must NOT buy tile growth in either whole-run or per-Cell GPU mode.
    vram_free_post = vram_free_pre + 512 * 1024 * 1024
    gpu_probe_post = dict(gpu_probe_pre, vram_free_bytes=vram_free_post)
    readiness_post = replace(readiness_pre, vram_free_bytes=vram_free_post)

    post_dec = zz._r55_active_gpu_decide(
        bundle=pre_bundle,
        cell_ctxs=pre_bundle.cell_ctxs,
        canvas=canvas,
        halo_px=128,
        cache_root=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "out"),
        frame_ids=fids,
        gpu_probe=gpu_probe_post,
        readiness=readiness_post,
        max_gpu_tile=(
            None if old_percell is not None else int(pre_map["gpu_streaming_tile"])
        ),
        percell_enabled=bool(old_percell is not None),
        percell_tile_caps=percell_caps,
        cell_gauge_mode="per_cell",
        facts_override=pre_dec.facts,
        execution_ceiling=pre_cand,
    )
    post_bundle, post_cand, post_map, _, _ = zz._r55_active_gpu_admit(
        initial_bundle=pre_bundle,
        decision=post_dec,
        available_fn=lambda: raw_ram,
        vram_free_fn=lambda: vram_free_post,
    )

    assert post_cand.tile_px <= pre_cand.tile_px
    post_active = (post_dec.facts or {}).get("active") or ()
    post_ref_cid = str(post_active[0][0].cell_id) if len(post_active) == 1 else None
    zz._r55_assert_post_auto_gpu_reprice(
        pre_cand,
        post_cand,
        effective_mode="per_cell",
        old_percell=old_percell,
        new_percell=getattr(post_dec, "percell_plan", None),
        new_ref_cell_id=post_ref_cid,
    )
    owner = zz._r55_validate_effective_active_authority(post_dec, "per_cell")
    assert owner == 768_367_795 if not percell_enabled else owner > 600_000_000
    assert post_dec.facts.get("post_auto_effective_mode") is True
    assert zz._r55_fact_gauge_ladder(post_dec.facts) == (post_dec.gauge_workers,)

    if percell_enabled:
        new_percell = post_dec.percell_plan
        # Shallow cell keeps a strictly larger tile and neither cell grew
        assert new_percell.entry_for("r0000c0000").tile_px <= old_percell.entry_for("r0000c0000").tile_px
        assert new_percell.entry_for("r0000c0001").tile_px <= old_percell.entry_for("r0000c0001").tile_px
        assert new_percell.entry_for("r0000c0000").tile_px > new_percell.entry_for("r0000c0001").tile_px

    # ...and 'per_cell' mode STILL rejects illegal tile / worker / prefetch / VRAM / disk growth!
    with pytest.raises(zsched.GrowthRejected):
        zz._r55_assert_post_auto_gpu_reprice(
            pre_cand,
            replace(post_cand, workers_per_unit=pre_cand.workers_per_unit + 1),
            effective_mode="per_cell",
            old_percell=old_percell,
            new_percell=getattr(post_dec, "percell_plan", None),
        )
    if not percell_enabled:
        with pytest.raises(zsched.GrowthRejected):
            zz._r55_assert_post_auto_gpu_reprice(
                pre_cand,
                replace(post_cand, device_peak_bytes=pre_cand.device_peak_bytes + 1),
                effective_mode="per_cell",
            )
        with pytest.raises(zsched.GrowthRejected):
            zz._r55_assert_post_auto_gpu_reprice(
                pre_cand,
                replace(post_cand, disk_bytes=pre_cand.disk_bytes + 1),
                effective_mode="per_cell",
            )


try:
    import cupy as _cp
    _HAS_CUDA_GPU = int(_cp.cuda.runtime.getDeviceCount()) > 0
except Exception:  # pragma: no cover - environment-dependent
    _HAS_CUDA_GPU = False


@pytest.mark.skipif(not _HAS_CUDA_GPU, reason="CUDA/CuPy GPU required for real GPU E2E run")
def test_run_zegrid_mode_gpu_active_percell_relphot_auto_to_per_cell_e2e(
    tmp_path, monkeypatch
):
    """Full unmocked E2E GPU run through ``run_zegrid_mode`` reproducing:
    - ``zegrid_relative_photometry=True`` (mixed ADU + [0, 1] frames)
    - ``zegrid_scheduler_mode='active'`` + real CUDA GPU
    - ``zegrid_gpu_percell_tiles=True`` + ``zegrid_gpu_native_reductions=True``
    - ``cell_gauge_mode='auto'`` resolving to ``'per_cell'`` after the global
      gauge because panel B is disjoint from the global reference in panel A,
      while ``norm_workspace > cache_owner`` increases ``host_peak_bytes``.
    """
    import json
    from pathlib import Path
    import astropy.io.fits as pyfits
    from astropy.wcs import WCS

    shape = (300, 300)
    H, W = shape
    rng = np.random.default_rng(20261223)
    # Well-separated jittered grid (~20 px spacing -> zero star blending, ~80
    # common stars in every ~45 % adjacent overlap zone).
    ra_grid, dec_grid = np.meshgrid(
        np.linspace(54.82, 55.42, 28),
        np.linspace(21.88, 22.12, 12),
    )
    sky_ra = ra_grid.ravel() + rng.uniform(-0.002, 0.002, ra_grid.size)
    sky_dec = dec_grid.ravel() + rng.uniform(-0.002, 0.002, dec_grid.size)
    sky_flux = rng.uniform(900.0, 1800.0, ra_grid.size)

    def _mk_wcs(ra0, dec0):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crpix = [W / 2.0, H / 2.0]
        w.wcs.crval = [float(ra0), float(dec0)]
        w.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        w.wcs.radesys = "ICRS"
        return w

    # Panel A (RA=54.95, 2 frames) + Bridge (RA=55.12, overlaps A ~48% and B ~45%)
    # + Panel B (RA=55.30, [0, 1] float scale, overlaps Bridge ~45% and A 0%!).
    specs = [
        ("f0_panelA_adu.fits", 54.95, 1.0),
        ("f1_panelA_adu.fits", 54.958, 1.0),
        ("f2_bridge_adu.fits", 55.12, 1.0),
        ("f3_panelB_unit.fits", 55.30, 1.0 / 65535.0),
    ]
    in_dir = tmp_path / "in_m45_like"
    in_dir.mkdir()
    yy, xx = np.mgrid[:H, :W]
    frames_info = []
    for fname, ra0, scale_factor in specs:
        wcs = _mk_wcs(ra0, 22.0)
        plane = np.full((H, W), 420.0, dtype=np.float32)
        sx, sy = wcs.all_world2pix(sky_ra, sky_dec, 0)
        for x0, y0, fl in zip(sx, sy, sky_flux):
            if 12.0 <= x0 <= W - 13.0 and 12.0 <= y0 <= H - 13.0:
                iy0, iy1 = max(0, int(y0) - 5), min(H, int(y0) + 6)
                ix0, ix1 = max(0, int(x0) - 5), min(W, int(x0) + 6)
                r2 = (xx[iy0:iy1, ix0:ix1] - x0) ** 2 + (yy[iy0:iy1, ix0:ix1] - y0) ** 2
                plane[iy0:iy1, ix0:ix1] += (
                    fl * np.exp(-r2 / (2.0 * 1.6 ** 2))
                ).astype(np.float32)
        # One bright star in each frame establishes the float32 dynamic range so
        # the 900..1800 catalog stars sit cleanly below the 85 % saturation cap.
        plane += (
            14000.0 * np.exp(-((xx - 30.0) ** 2 + (yy - 30.0) ** 2) / (2.0 * 1.6 ** 2))
        ).astype(np.float32)
        plane += rng.normal(0.0, 6.0, (H, W)).astype(np.float32)
        cube = np.stack([plane, plane, plane], axis=0) * np.float32(scale_factor)
        fpath = in_dir / fname
        pyfits.writeto(fpath, cube.astype(np.float32), wcs.to_header(), overwrite=True)
        frames_info.append(
            SimpleNamespace(path=str(fpath), mount=None, wcs=wcs, shape_hw=shape)
        )

    out_dir = tmp_path / "out_gpu_percell"
    out_dir.mkdir()
    logs: list[str] = []

    def _cb(msg, progress=None, level="INFO", **_kw):
        logs.append(f"[{level}] {msg}")

    zcfg = SimpleNamespace(
        zegrid_relative_photometry=True,
        zegrid_scheduler_mode="active",
        zegrid_gpu_percell_tiles=True,
        zegrid_gpu_native_reductions=True,
        zegrid_layout="2x1",
        use_gpu_grid=True,
        use_gpu_stack=True,
        stack_use_gpu=True,
        use_gpu_phase5=True,
    )
    try:
        zz.run_zegrid_mode(
            frames_info=frames_info,
            input_folder=str(in_dir),
            output_folder=str(out_dir),
            progress_callback=_cb,
            use_gpu=True,
            zconfig=zcfg,
            workers=4,
        )
    finally:
        zz._arm_relative_photometry_factors(None)

    joined = "\n".join(logs)
    assert "cell_gauge_mode=auto -> per_cell" in joined
    assert "post-auto ACTIVE authority ADMITTED before the stack" in joined
    assert "post-auto ACTIVE authority REFUSED" not in joined

    manifest_path = Path(out_dir) / "zegrid_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["gpu"]["actually_used"] is True
    fits_files = list(out_dir.glob("*.fits")) + list(out_dir.glob("*.fit"))
    assert fits_files
