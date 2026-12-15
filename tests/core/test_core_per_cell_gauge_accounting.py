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
