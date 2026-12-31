"""ZM-550-M3D7L3 — hybrid tier-3 streaming rescue tests.

These tests verify that the hybrid two-pass solver streams the tier-3 rescue
candidates through ``StreamingEdgeSelector`` without changing the plan SHA,
graph, output order or counters.  They are unit/bench evidence only, not
production qualification.
"""

from __future__ import annotations

import numpy as np
import pytest

from zemosaic.core.zegrid import photometric_hybrid_solver as phs
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    solve_hybrid_two_pass_photometric_plan,
)
from zemosaic.core.zegrid.photometric_plan import plan_sha256
from zemosaic.core.zegrid.photometric_stream_edges import StreamingEdgeSelector
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    DEV_SEEDS,
    AlignedFrameCrop,
    build_synthetic_rgb_mosaic_scene,
)

# Baseline SHAs captured before replacing the tier-3 materialized cache.
_EXPECTED_DEV_SHA = {
    (20261228, False): "8c412d6c470639e325939c7808013109521b4e92399bb7f32e4109323542743c",
    (20261228, True): "e4d06bd023a59a41097279ba9a4c06c4b1c58709d3b693ae220d27047089a8b3",
    (20261229, False): "aea60e8875b548ab6ab1580cc4904647f3f3eebd21b7909efeeb4aaaa2edb58c",
    (20261229, True): "83a74a8f150887f18a03fe47674d8d641898a295eff42dccbab9d45acfdb0ef6",
    (20261230, False): "c1f959921728807dfd8c4af21ca05b0773bd9b72034ae48c2537ce69b31ad547",
    (20261230, True): "082b4f832e9d162cc798f78ea1715dd47387e4dfaf4acb77360eabcac26338c6",
}
_DENSE_16_SHA = "763391d810125ffbf0692c92d4705c859cd2ade6750c2939573573eeb0bd8688"
_DENSE_48_SHA = "666c929ea0fc38ef9ddd633829f58e040eaddaa93c1992c6f0f9aa389b7cf8f2"


def _patch_selector(monkeypatch):
    created = []

    class _RecordingSelector(StreamingEdgeSelector):
        def __init__(self, n, top_k=4, block_size=4096):
            super().__init__(n, top_k, block_size)
            self.candidates = []
            self.add_calls = 0
            self.finish_calls = 0
            self.finish_preconnected = None
            self.result = None
            created.append(self)

        def add(self, cand):
            self.add_calls += 1
            self.candidates.append(tuple(cand))
            return super().add(cand)

        def finish(self, preconnected=()):
            self.finish_calls += 1
            self.finish_preconnected = tuple(preconnected)
            self.result = super().finish(preconnected)
            return self.result

    monkeypatch.setattr(
        phs.photometric_stream_edges, "StreamingEdgeSelector",
        _RecordingSelector,
    )
    return created


def _patch_certify_counter(monkeypatch):
    calls = []
    original = phs._certify_pair_native

    def counting(u, v, *args, **kwargs):
        calls.append((u, v))
        return original(u, v, *args, **kwargs)

    monkeypatch.setattr(phs, "_certify_pair_native", counting)
    return calls


def _stage_events(events):
    stages = {}
    for event in events:
        stages.setdefault(event[1], []).append(event)
    return stages


def _dense_frames():
    rng = np.random.default_rng(907)
    frames = [
        AlignedFrameCrop(
            "frame%03d" % i,
            (0, 24, 0, 24),
            rng.normal(100 + i, 3, (24, 24, 3)).astype("f4"),
            np.ones((24, 24), dtype=bool),
        )
        for i in range(100)
    ]
    for f in frames:
        f.valid[0, 0] = False
        f.data[0, 0] = np.nan
    return frames


def _bridge_frames():
    rng = np.random.default_rng(1)
    return (
        AlignedFrameCrop(
            "a", (0, 24, 0, 24),
            rng.normal(100, 2, (24, 24, 3)).astype("f4"),
            np.ones((24, 24), dtype=bool),
        ),
        AlignedFrameCrop(
            "b", (0, 24, 8, 32),
            rng.normal(101, 2, (24, 24, 3)).astype("f4"),
            np.ones((24, 24), dtype=bool),
        ),
        AlignedFrameCrop(
            "c", (0, 24, 16, 40),
            rng.normal(102, 2, (24, 24, 3)).astype("f4"),
            np.ones((24, 24), dtype=bool),
        ),
    )


@pytest.mark.parametrize("seed", DEV_SEEDS)
def test_hybrid_stream_dev_plans_match_baseline_sha_including_isolated(seed):
    for isolated in (False, True):
        scene = build_synthetic_rgb_mosaic_scene(
            seed=seed,
            noise_free=False,
            include_isolated_component=isolated,
        )
        plan = solve_hybrid_two_pass_photometric_plan(
            scene.frames, zone_step_px=48, zone_pad_px=16,
        )
        assert plan_sha256(plan) == _EXPECTED_DEV_SHA[(seed, isolated)]
        diag = plan.provenance["solver_diagnostics"]
        assert diag["n_tier3_rescue_edges"] == 0
        assert diag["n_used_edges"] == diag["n_tier1_hub_edges"] + (
            diag["n_tier2_anchor_edges"]
        )


def test_dense_multi_zone_streams_4950_unique_candidates_in_two_blocks(monkeypatch):
    created = _patch_selector(monkeypatch)
    frames = _dense_frames()
    events = []
    plan = solve_hybrid_two_pass_photometric_plan(
        frames,
        zone_step_px=16,
        zone_pad_px=0,
        pass1_progress=lambda *args: events.append(args),
    )
    diag = plan.provenance["solver_diagnostics"]

    assert plan_sha256(plan) == _DENSE_16_SHA
    assert diag["n_zones_total"] == 4
    assert diag["n_zones_unanchored"] == 4
    assert diag["n_tier1_hub_edges"] == 0
    assert diag["n_tier3_rescue_edges"] == 99
    assert diag["n_used_edges"] == 99

    assert len(created) == 1
    selector = created[0]
    assert selector.n == 100
    assert selector.top_k == 0
    assert selector.block_size == max(4096, 100)
    assert selector.add_calls == 4950
    assert selector.candidates_added == 4950
    assert selector.blocks_merged == 2
    pairs = [(cand[1], cand[2]) for cand in selector.candidates]
    assert len(set(pairs)) == 4950
    assert all(u < v for u, v in pairs)
    assert selector.finish_calls == 1
    assert selector.finish_preconnected == ()
    selected, rescue = selector.result
    assert selected == []
    assert len(rescue) == 99
    assert {(cand[1], cand[2]) for cand in rescue} <= set(pairs)

    end = _stage_events(events)["gauge:pass1:rescue_scan"][-1]
    assert end[0] == "end"
    assert "scanned=4950" in end[4]
    assert "retained=4950" in end[4]
    assert "skipped" not in end[4]


def test_dense_connected_skips_rescue_scan_and_rescue_certifications(monkeypatch):
    created = _patch_selector(monkeypatch)
    calls = _patch_certify_counter(monkeypatch)
    frames = _dense_frames()
    events = []
    plan = solve_hybrid_two_pass_photometric_plan(
        frames,
        zone_step_px=48,
        zone_pad_px=0,
        pass1_progress=lambda *args: events.append(args),
    )
    diag = plan.provenance["solver_diagnostics"]

    assert plan_sha256(plan) == _DENSE_48_SHA
    assert diag["n_tier1_hub_edges"] == 99
    assert diag["n_tier3_rescue_edges"] == 0
    assert created == []
    # 99 tier-1 certifications only: the connected rescue scan is skipped.
    assert len(calls) == 99

    stages = _stage_events(events)
    scan_start = stages["gauge:pass1:rescue_scan"][0]
    scan_end = stages["gauge:pass1:rescue_scan"][-1]
    assert scan_start[0] == "start"
    assert scan_end[0] == "end"
    assert "scanned=0" in scan_end[4]
    assert "retained=0" in scan_end[4]
    assert "skipped=connected" in scan_end[4]

    select_events = stages["gauge:pass1:rescue_select"]
    assert select_events[0][0] == "start"
    assert select_events[-1][0] == "end"
    assert select_events[0][3] == 0
    assert select_events[-1][2] == 0
    assert select_events[-1][3] == 0


def test_partial_preconnection_streams_cross_component_bridge(monkeypatch):
    created = _patch_selector(monkeypatch)
    calls = _patch_certify_counter(monkeypatch)
    frames = _bridge_frames()
    events = []
    plan = solve_hybrid_two_pass_photometric_plan(
        frames,
        zone_step_px=48,
        zone_pad_px=0,
        pass1_progress=lambda *args: events.append(args),
    )
    diag = plan.provenance["solver_diagnostics"]

    assert diag["n_zones_total"] == 1
    assert diag["n_zones_anchored"] == 1
    assert diag["n_unique_zone_anchors"] == 1
    assert diag["n_tier1_hub_edges"] == 1
    assert diag["n_tier2_anchor_edges"] == 0
    assert diag["n_tier3_rescue_edges"] == 1
    assert diag["n_used_edges"] == 2
    assert diag["n_components"] == 1

    assert len(created) == 1
    selector = created[0]
    assert selector.n == 3
    assert selector.top_k == 0
    assert selector.block_size == max(4096, 3)
    assert selector.finish_calls == 1
    assert selector.finish_preconnected == ((0, 1),)
    assert selector.add_calls == 1
    assert isinstance(selector.candidates[0], tuple)
    assert selector.candidates[0][0] == 384
    assert (selector.candidates[0][1], selector.candidates[0][2]) == (1, 2)
    selected, rescue = selector.result
    assert selected == []
    assert [(cand[1], cand[2]) for cand in rescue] == [(1, 2)]

    # Tier-1: (0,1) valid, (0,2) below min_common.  Frozen preconnection
    # skips (0,1) in the row scan; only (0,2) and (1,2) are certified there.
    assert calls == [(0, 1), (0, 2), (0, 2), (1, 2)]

    stages = _stage_events(events)
    scan_events = stages["gauge:pass1:rescue_scan"]
    assert scan_events[0][0] == "start"
    assert scan_events[0][3] is None
    assert scan_events[-1][0] == "end"
    assert scan_events[-1][2] == 2
    assert "scanned=2" in scan_events[-1][4]
    assert "retained=1" in scan_events[-1][4]
    select_events = stages["gauge:pass1:rescue_select"]
    assert select_events[0][0] == "start"
    assert select_events[0][3] == 1
    assert select_events[-1][0] == "end"
    assert select_events[-1][2] == 1
    assert select_events[-1][3] == 1
    assert "tier3=1" in select_events[-1][4]
    assert "used_edges=2" in select_events[-1][4]


def test_empty_rescue_stream_keeps_balanced_progress_stages(monkeypatch):
    created = _patch_selector(monkeypatch)
    data = np.full((64, 64, 3), 1000.0, dtype=np.float32)
    valid = np.ones((64, 64), dtype=bool)
    frames = (
        AlignedFrameCrop("left", (0, 64, 0, 64), data.copy(), valid.copy()),
        AlignedFrameCrop("right", (0, 64, 100, 164), data.copy(), valid.copy()),
    )
    events = []
    plan = solve_hybrid_two_pass_photometric_plan(
        frames,
        zone_step_px=48,
        zone_pad_px=0,
        pass1_progress=lambda *args: events.append(args),
    )
    diag = plan.provenance["solver_diagnostics"]

    assert diag["n_tier1_hub_edges"] == 0
    assert diag["n_tier2_anchor_edges"] == 0
    assert diag["n_tier3_rescue_edges"] == 0
    assert diag["n_used_edges"] == 0
    assert len(created) == 1
    selector = created[0]
    assert selector.add_calls == 0
    assert selector.candidates_added == 0
    assert selector.finish_preconnected == ()
    assert selector.result == ([], [])

    stages = _stage_events(events)
    scan_events = stages["gauge:pass1:rescue_scan"]
    assert scan_events[0][0] == "start"
    assert scan_events[-1][0] == "end"
    assert scan_events[-1][2] == 0
    assert "scanned=0" in scan_events[-1][4]
    assert "retained=0" in scan_events[-1][4]
    assert "skipped" not in scan_events[-1][4]
    select_events = stages["gauge:pass1:rescue_select"]
    assert select_events[0][0] == "start"
    assert select_events[-1][0] == "end"
    assert select_events[0][3] == 0
    assert select_events[-1][2] == 0
    assert select_events[-1][3] == 0
