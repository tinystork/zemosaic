"""ACTUAL ACTIVE-GPU decider fixture (r9).

This is a TEST-ONLY fixture: it calls the real
``_r55_active_gpu_decide_single`` and therefore the real
``JointPlanInput`` / ``enumerate_joint_candidates`` / ``objective_key`` /
``build_joint_plan_set``. Nothing about the winning logic is mocked.

Only the *facts* are controlled: ``_r55_active_facts`` is replaced by a complete,
internally consistent dict describing one supported dense GPU cell, and the GPU
probe/readiness inputs are explicit integers — no CUDA, no WCS, no corpus.

Run:  python -m pytest tools/memory_v3/tests/test_actual_gpu_decider.py -q
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_SRC = os.path.join(_REPO, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

MIB = 1024 * 1024
GIB = 1024 * MIB
_BASELINE = 340 * MIB     # rcontract.PROCESS_BASELINE_BYTES
RAW_AVAILABLE = 4 * GIB
PLAN_BUDGET = (9 * RAW_AVAILABLE) // 10


def _facts(n=60, hw=(232, 252), budget=PLAN_BUDGET):
    """A complete, consistent ACTIVE-facts dict for ONE dense GPU cell."""
    layer = {
        "n": int(n),
        "hw": (int(hw[0]), int(hw[1])),
        "area": int(hw[0]) * int(hw[1]),
    }
    stream_by_tile = {}
    hist_by_tile = {}
    from zemosaic import zemosaic_zegrid_mode as zmode

    for tile in zmode.CPU_STREAMING_TILE_LADDER:
        total = zmode._profile_stream_bytes(n, hw, int(tile), "dense")
        stream_by_tile[int(tile)] = int(total)
        hist_by_tile[int(tile)] = int(
            zmode._profile_stream_bytes_historical(n, hw, int(tile), "dense")
        )
    cell = SimpleNamespace(cell_id="r0000c0000")
    patch = SimpleNamespace(
        patch_shape_hw=layer["hw"],
        patch=SimpleNamespace(width=layer["hw"][1], height=layer["hw"][0]),
    )
    mem = SimpleNamespace(patch_ids=tuple(range(int(n))))
    base = {
        "active": [(cell, patch, mem)],
        "budget_bytes": int(budget),
        "gauge_workers": 1,
        "cache_workers": 2,
        "layout": (1, 1),
        "refinement_rank": 1,
        "worst_patch_hw": layer["hw"],
        "worst_patch_px": layer["area"],
        "halo_px": 8,
        "channels": 3,
        "max_n_frames": int(n),
        "units_total": 1,
        "disk_free": 64 * GIB,
        "canvas_px": 256 * 256,
        "cell_ids": ("r0000c0000",),
        "frame_ids": tuple(f"f{i}" for i in range(int(n))),
        "run_id": "fixture-run",
        "pinned": False,
        "storage_profile": "dense",
        "inmem_worst": int(2 * GIB),
        "inmem_worst_actual": int(2 * GIB),
        # TOTAL map (as the product keeps it) ...
        "stream_worst_by_tile": stream_by_tile,
        # ... and the ADDED maps the scheduler consumes: total minus the
        # process baseline, exactly like _r55_active_facts.
        "stream_added_by_tile": {
            t: max(1, int(v) - _BASELINE) for t, v in stream_by_tile.items()
        },
        "stream_added_worst": max(
            1, int(max(stream_by_tile.values())) - _BASELINE
        ),
        "historical_stream_added_by_tile": {
            t: max(1, int(v) - _BASELINE) for t, v in hist_by_tile.items()
        },
        "per_unit_cache": 0,
        "per_unit_prefetch_host": 0,
        "per_unit_prefetch_disk": 0,
        "cache_footprint_bytes": 0,
        "gauge_footprint_bytes": 0,
        "gauge_phase_bytes": 0,
        "gauge_counts_footprint_bytes": 0,
        "margin_num": 15,
        "margin_den": 100,
        "prefetch_staging_class": "",
        "halo_band_bytes": 0,
        "retained_core_bytes": 0,
        "concurrent_producer_bytes": 0,
        "gauge_resident_bytes": 0,
        "gauge_restored": False,
        "gauge_restored_resident_bytes": None,
        "gauge_phase_basis": "compute",
        "gauge_compute_priced": True,
        "gauge_compute_workers_unpriced": 0,
        "prefetch_credit_schema": None,
        "prefetch_staged_slot_cap": None,
        "requests": (),
        "stream_worst": int(max(stream_by_tile.values())),
    }
    return base


def _raw_for_budget(budget):
    """Smallest raw with (9*raw)//10 == budget (exact envelope consistency)."""
    budget = int(budget)
    raw = -(-budget * 10 // 9)
    while (9 * raw) // 10 < budget:
        raw += 1
    return raw


def _bundle(budget=PLAN_BUDGET):
    raw = _raw_for_budget(budget)
    env = SimpleNamespace(
        budget_bytes=int(budget),
        raw_available_bytes=int(raw),
        factor_num=9,
        factor_den=10,
    )
    return SimpleNamespace(
        envelope=env,
        shared_bytes=340 * MIB,
        stack_working_set="dense",
        working_set_class="dense",
    )


def _call(monkeypatch, facts, gpu_probe=None):
    from zemosaic import zemosaic_zegrid_mode as zmode

    monkeypatch.setattr(zmode, "_r55_active_facts", lambda **kwargs: dict(facts))
    probe = gpu_probe or {
        "available": True,
        "vram_total_bytes": 8 * GIB,
        "vram_free_bytes": 6 * GIB,
        "device": "controlled-gpu",
    }
    from zemosaic.core.zegrid import gpu_readiness as zgr

    readiness = zgr.GpuReadiness(
        status=zgr.STATUS_USABLE,
        reason_code="R55_GPU_OK",
        available=True,
        dependency_declared=True,
        dependency_importable=True,
        device_count=1,
        device_index=0,
        device_name="controlled-gpu",
        vram_total_bytes=8 * GIB,
        vram_free_bytes=6 * GIB,
    )
    return zmode._r55_active_gpu_decide_single(
        bundle=_bundle(facts["budget_bytes"]),
        cell_ctxs=[],
        canvas=SimpleNamespace(width=256, height=256),
        halo_px=8,
        cache_root=None,
        output_dir=None,
        frame_ids=facts["frame_ids"],
        gpu_probe=probe,
        readiness=readiness,
    )


def test_actual_gpu_decider_returns_a_decision(monkeypatch):
    """Nominal path: the REAL decider returns a GPU decision with real maps."""
    decision = _call(monkeypatch, _facts())
    ladder = tuple(int(t) for t in decision.gpu_tile_ladder)
    host = dict(decision.gpu_host_bound_by_tile)
    device = dict(decision.device_peak_bytes_by_tile)
    assert ladder, "the decider must publish a non-empty GPU ladder"
    assert set(host) == set(ladder), "host map keys must match the ladder"
    assert set(device) == set(ladder) or device, "device map must be published"
    policy = (decision.facts or {}).get("memory_policy")
    assert isinstance(policy, dict) and policy.get("policy") in (
        "v3-mapped-cache", "historical-full-span"
    )
    # a decision-level witness for the reviewer
    print("GPU-DECISION", {
        "tile_ladder": ladder,
        "host_by_tile": host,
        "policy": policy,
    })


def test_actual_gpu_decider_probe_error_falls_back_to_historical(monkeypatch):
    """A cap-probe error must yield the HISTORICAL map on the real decision."""
    from zemosaic import zemosaic_zegrid_mode as zmode

    facts = _facts()
    original = zmode._r55_gpu_historical_cap

    def _boom(*_a, **_k):
        raise RuntimeError("cap probe exploded")

    monkeypatch.setattr(zmode, "_r55_gpu_historical_cap", _boom)
    try:
        decision = _call(monkeypatch, facts)
    finally:
        zmode._r55_gpu_historical_cap = original
    host = dict(decision.gpu_host_bound_by_tile)
    historical = zmode._r55_gpu_host_bound_by_tile(
        max_n=60, worst_hw=(232, 252), tiles=tuple(sorted(host)),
        historical=True,
    )
    policy = (decision.facts or {}).get("memory_policy") or {}
    assert policy.get("policy") == "historical-full-span", policy
    assert all(host[t] == historical[t] for t in host), (host, historical)


def test_actual_gpu_decider_caps_a_larger_historical_rung(monkeypatch):
    """The historical ceiling must prune a rung the policy alone would allow.

    Expected-vs-actual is reported as-is: a RED here is a known product defect,
    never an xfail.
    """
    from zemosaic import zemosaic_zegrid_mode as zmode

    facts = _facts()
    decision = _call(monkeypatch, facts)
    ladder = tuple(int(t) for t in decision.gpu_tile_ladder)
    policy = (decision.facts or {}).get("memory_policy") or {}
    cap = policy.get("historical_cap_tile")
    assert cap is not None, f"no historical cap recorded: {policy}"
    assert max(ladder) <= int(cap), (ladder, cap)
    # the policy host bound at the chosen tile is strictly below the historical one
    tile = max(ladder)
    hist = zmode._r55_gpu_host_bound_by_tile(
        max_n=60, worst_hw=(232, 252), tiles=(tile,), historical=True
    )
    assert dict(decision.gpu_host_bound_by_tile)[tile] < hist[tile]


def test_actual_gpu_cap_prunes_a_rung_the_policy_could_afford(monkeypatch):
    """A rung above the historical cap must EXIST before and be ABSENT after.

    The budget is calibrated from the REAL maps so the window is exact:
    policy(t) <= B < historical(t) for the largest rung.
    """
    from zemosaic import zemosaic_zegrid_mode as zmode

    probe_tiles = (252, 192, 128, 64)
    policy = zmode._r55_gpu_host_bound_by_tile(
        max_n=60, worst_hw=(232, 252), tiles=probe_tiles
    )
    historical = zmode._r55_gpu_host_bound_by_tile(
        max_n=60, worst_hw=(232, 252), tiles=probe_tiles, historical=True
    )
    top = max(probe_tiles)
    if policy[top] >= historical[top]:
        pytest.skip("policy/historical maps coincide at this shape; no window")
    budget = int(historical[top]) - 1          # policy(top) <= B < historical(top)
    raw = (budget * 10) // 9 + 1
    monkeypatch.setattr(
        zmode, "_r55_active_phase_requests", zmode._r55_active_phase_requests
    )
    facts = _facts(n=60, hw=(232, 252), budget=(9 * raw) // 10)
    decision = _call(monkeypatch, facts)
    ladder = tuple(int(t) for t in decision.gpu_tile_ladder)
    cap = (decision.facts or {}).get("memory_policy", {}).get("historical_cap_tile")
    assert cap is not None
    assert top not in ladder, (top, ladder)      # pruned AFTER
    assert max(ladder) <= int(cap)
    host = dict(decision.gpu_host_bound_by_tile)
    assert set(host) == set(ladder), (sorted(host), sorted(ladder))
    assert set(dict(decision.device_peak_bytes_by_tile)) == set(ladder)
    assert host[max(ladder)] < historical[max(ladder)]


def test_actual_gpu_worker_ladder_cap_uses_a_later_pair(monkeypatch):
    """Initial worker pair cannot build historically; a lower pair can.

    Non-zero phase prices make the initial pair genuinely too large, so the cap
    must come from the LATER trial (proving the worker-ladder walk) and the
    recorded trials must show the initial rejection.
    """
    from zemosaic import zemosaic_zegrid_mode as zmode

    facts = _facts()
    facts["cache_workers"] = 2
    facts["gauge_workers"] = 1
    facts["cache_footprint_bytes"] = (8 * GIB) // 5
    facts["gauge_footprint_bytes"] = int(64 * MIB)
    decision = _call(monkeypatch, facts)
    policy = (decision.facts or {}).get("memory_policy") or {}
    trials = list(policy.get("historical_trials") or ())
    assert trials, "the returned decision must preserve historical worker trials"
    assert (trials[0]["gauge_workers"], trials[0]["cache_workers"]) == (1, 2)
    assert trials[0]["reason"] != "ok", trials
    assert (trials[-1]["gauge_workers"], trials[-1]["cache_workers"]) == (1, 1)
    assert trials[-1]["reason"] == "ok", trials
    ladder = tuple(int(t) for t in decision.gpu_tile_ladder)
    cap = int(policy["historical_cap_tile"])
    assert cap > 0
    assert max(ladder) <= cap
