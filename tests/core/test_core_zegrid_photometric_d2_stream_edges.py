"""D2 streaming edge-selection tests.

These tests verify that ``solve_global_graph_photometric_plan`` delegates
selection/rescue to the bounded ``StreamingEdgeSelector`` without changing
plan content, ordering, counters or progress stages.  They are unit/bench
evidence only, not production qualification.
"""

from __future__ import annotations

import itertools
import weakref

import numpy as np
import pytest

from zemosaic.core.zegrid import photometric_graph_solver as pgs
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_plan import plan_sha256
from zemosaic.core.zegrid.photometric_stream_edges import StreamingEdgeSelector
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    DEV_SEEDS,
    AlignedFrameCrop,
    build_synthetic_rgb_mosaic_scene,
)


_EXPECTED_DEV_MAIN_SHA = {
    (20261228, 1): "3c1eb243fd7f73b85c33b80444ffb822d6f2c24852fe4e495718fd78e0a9be1e",
    (20261228, 6): "568b54206fca919142ed2c23de37a4e06960db987a857f72e100706f15b4cc2a",
    (20261229, 1): "b9e0074f6790104a68d0a1476f26ce3c101c142faf95fc4b80cd0ffed2977996",
    (20261229, 6): "5efe0bd21efcd3dd97cab5619f3293ba7727906b7d2b128ccc0df7174e653d22",
    (20261230, 1): "4b9340d8377e1f7e1400d18628d6af3f8bc9933bdd577f2d3a371ad28ac379f2",
    (20261230, 6): "57f4173582d66501150a5c998d5b5dfe77aecc7756a2d0a07dd0fdd661a64739",
}

_EXPECTED_DEV_ISOLATED_SHA = {
    (20261228, 1): "4bde46e0e8cc573b34960bcd7c85d8c6785f9deee744b3fb472106eb820ceac3",
    (20261228, 6): "90df0ee4c86fe59e1efd7eac76796a9484792f7f1ddd89db3cb75a6ef3415b59",
    (20261229, 1): "b667944955fc87d5ff7b642b2455d1513066da84d524e7df0361a25eccaabdae",
    (20261229, 6): "2fbf33aada891d276d42658dcfc66b873c9d54262c1e228ca0156a49ef62e4d6",
    (20261230, 1): "8ab4b351d4c07bcead4e81d092bc1c2b28e681c7a23476f71b8c24d4c6543d19",
    (20261230, 6): "c278d4a79764b21739d6252f1620c3fd330d27b049318bab51155263a9a94054",
}


def _cand(n_common: int, u: int, v: int) -> tuple[int, int, int, int, int, int, int]:
    return (n_common, u, v, 2 * u, 2 * u + 1, 2 * v, 2 * v + 1)


def _reference_selection(n, candidates, top_k):
    """Independent, full-materialization reference for selection + rescue."""

    incident = {i: [] for i in range(n)}
    for cand in candidates:
        incident[cand[1]].append(cand)
        incident[cand[2]].append(cand)

    selected_pairs = set()
    for lst in incident.values():
        lst.sort(key=lambda c: (-c[0], c[1], c[2]))
        for cand in lst[:top_k]:
            selected_pairs.add((cand[1], cand[2]))

    by_pair = {(c[1], c[2]): c for c in candidates}
    selected = [by_pair[pair] for pair in sorted(selected_pairs)]

    parent = list(range(n))
    rank = [0] * n

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True

    for cand in selected:
        union(cand[1], cand[2])

    remaining = [
        cand for cand in candidates
        if (cand[1], cand[2]) not in selected_pairs
    ]
    remaining.sort(key=lambda c: (-c[0], c[1], c[2]))
    rescue = []
    for cand in remaining:
        if union(cand[1], cand[2]):
            rescue.append(cand)
    return selected, rescue


def _recorded_selector(monkeypatch):
    created = []

    class _RecordingSelector(StreamingEdgeSelector):
        def __init__(self, n, top_k=4, block_size=4096):
            super().__init__(n, top_k, block_size)
            self.candidates = []
            self.added = 0
            self.finish_calls = 0
            self.result = None
            self.init_args = (n, top_k, block_size)
            self.finish_preconnected = None
            created.append(self)

        def add(self, cand):
            self.candidates.append(tuple(cand))
            self.added += 1
            return super().add(cand)

        def finish(self, preconnected=()):
            self.finish_calls += 1
            self.finish_preconnected = tuple(preconnected)
            self.result = super().finish(preconnected)
            return self.result

    monkeypatch.setattr(pgs, "StreamingEdgeSelector", _RecordingSelector)
    return created


@pytest.mark.parametrize("seed", DEV_SEEDS)
def test_d2_dev_reference_parity_top_k_1_and_6_rescue_and_disconnection(
    seed, monkeypatch
):
    created = _recorded_selector(monkeypatch)

    for isolated in (False, True):
        scene = build_synthetic_rgb_mosaic_scene(
            seed=seed,
            noise_free=False,
            include_isolated_component=isolated,
        )
        frames = scene.frames
        n = len(frames)

        for top_k in (1, 6):
            created.clear()
            plan = solve_global_graph_photometric_plan(
                frames, top_k=top_k,
            )
            diag = plan.provenance["solver_diagnostics"]

            assert len(created) == 1
            selector = created[0]
            assert selector.init_args == (n, top_k, max(4096, n))
            assert selector.finish_calls == 1
            assert selector.finish_preconnected == ()
            assert selector.added == diag["n_certified_candidates"]

            expected_selected, expected_rescue = _reference_selection(
                n, selector.candidates, top_k,
            )
            assert selector.result == (expected_selected, expected_rescue)
            assert all(
                cand[1] < cand[2] for cand in selector.candidates
            )
            assert len({(c[1], c[2]) for c in selector.candidates}) == len(
                selector.candidates
            )
            assert diag["n_selected_edges"] == len(expected_selected)
            assert diag["n_used_edges"] == len(expected_selected) + len(
                expected_rescue
            )
            if top_k == 1:
                assert expected_rescue, "k=1 must exercise union-find rescue"
            if isolated:
                assert diag["n_components"] == 2
                component_ids = {
                    int(c["component_id"].split("_")[1])
                    for c in diag["components"]
                }
                assert component_ids == {0, 1}
                assert plan_sha256(plan) == _EXPECTED_DEV_ISOLATED_SHA[
                    (seed, top_k)
                ]
            else:
                assert plan_sha256(plan) == _EXPECTED_DEV_MAIN_SHA[
                    (seed, top_k)
                ]


def test_dense_small_many_ties_exact_expected_selected_edges():
    n = 6
    candidates = [
        _cand(10, u, v) for u, v in itertools.combinations(range(n), 2)
    ]
    expected_pairs = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
        (1, 2), (1, 3), (1, 4), (1, 5),
    ]
    expected_selected = [_cand(10, u, v) for u, v in expected_pairs]
    for block_size in (1, 2, 3, 5, 100):
        selector = StreamingEdgeSelector(n, 2, block_size)
        for cand in reversed(candidates):
            selector.add(cand)
        selected, rescue = selector.finish()
        assert selected == expected_selected
        assert rescue == []

    # Tied cliques joined by a strictly lower-priority bridge: top-1 keeps its
    # tied local choices and rescue emits exactly the bridge.
    bridge = _cand(9, 2, 3)
    tied = [
        _cand(10, 0, 1), _cand(10, 0, 2), _cand(10, 1, 2),
        bridge,
        _cand(10, 3, 4), _cand(10, 3, 5), _cand(10, 4, 5),
    ]
    expected_bridge_selected = [
        _cand(10, 0, 1), _cand(10, 0, 2),
        _cand(10, 3, 4), _cand(10, 3, 5),
    ]
    for block_size in (1, 2, 4, 100):
        selector = StreamingEdgeSelector(6, 1, block_size)
        for cand in reversed(tied):
            selector.add(cand)
        selected, rescue = selector.finish()
        assert selected == expected_bridge_selected
        assert rescue == [bridge]


def test_dense_small_bounded_selector_retention():
    n = 16
    top_k = 4
    block_size = 4
    candidates = [
        _cand((u * 7 + v * 3) % 11, u, v)
        for u, v in itertools.combinations(range(n), 2)
    ]
    selector = StreamingEdgeSelector(n, top_k, block_size)
    for cand in candidates:
        selector.add(cand)
        assert selector.retained_forest_count <= n - 1
        assert selector.diagnostics()["endpoint_heap_entries"] <= n * top_k

    selected, rescue = selector.finish()
    assert selector.candidates_added == len(candidates)
    assert selector.max_retained_forest_count <= n - 1
    assert selector.last_merge_retained_count <= n - 1
    assert len(selected) <= n * top_k
    assert len(rescue) <= n - 1
    assert selector.diagnostics()["endpoint_heap_entries"] <= n * top_k


def test_solver_uses_bounded_selector_and_releases_scratch(monkeypatch):
    probes = []

    class _ProbeSelector(StreamingEdgeSelector):
        def __init__(self, n, top_k=4, block_size=4096):
            super().__init__(n, top_k, block_size)
            record = {
                "args": (n, top_k, block_size),
                "adds": 0,
                "finish_calls": 0,
                "weakref": None,
            }
            record["weakref"] = weakref.ref(self)
            probes.append(record)
            self._probe = record

        def add(self, cand):
            self._probe["adds"] += 1
            return super().add(cand)

        def finish(self, preconnected=()):
            self._probe["finish_calls"] += 1
            return super().finish(preconnected)

    monkeypatch.setattr(pgs, "StreamingEdgeSelector", _ProbeSelector)
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=False,
    )
    plan = solve_global_graph_photometric_plan(scene.frames, top_k=6)
    diag = plan.provenance["solver_diagnostics"]

    assert len(probes) == 1
    record = probes[0]
    assert record["args"] == (
        len(scene.frames), 6, max(4096, len(scene.frames)),
    )
    assert record["adds"] == diag["n_certified_candidates"]
    assert record["finish_calls"] == 1
    assert record["weakref"]() is None


def _stage_events(events):
    stages = {}
    for event in events:
        stages.setdefault(event[1], []).append(event)
    return stages


@pytest.mark.parametrize("top_k", (1, 6))
def test_d2_pass1_progress_graph_stages_and_bounded_rescue_total(top_k):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=False,
    )
    events = []
    plan = solve_global_graph_photometric_plan(
        scene.frames,
        top_k=top_k,
        pass1_progress=lambda *args: events.append(args),
    )
    diag = plan.provenance["solver_diagnostics"]
    stages = _stage_events(events)

    for stage in (
        "gauge:pass1:graph_candidates",
        "gauge:pass1:graph_select",
        "gauge:pass1:graph_rescue",
    ):
        stage_events = stages[stage]
        assert stage_events[0][0] == "start"
        assert stage_events[-1][0] == "end"
        assert stage_events[0][2] == 0
        assert stage_events[-1][2] == stage_events[0][3]
        assert stage_events[-1][3] == stage_events[0][3]

    rescue_count = diag["n_used_edges"] - diag["n_selected_edges"]
    assert stages["gauge:pass1:graph_rescue"][0][3] == rescue_count
    assert stages["gauge:pass1:graph_select"][0][3] == diag["n_selected_edges"]
    if top_k == 1:
        assert rescue_count > 0
        remaining_count = (
            diag["n_certified_candidates"] - diag["n_selected_edges"]
        )
        assert rescue_count < remaining_count
    assert (
        f"certified_candidates={diag['n_certified_candidates']}"
        in stages["gauge:pass1:graph_candidates"][-1][4]
    )
    assert (
        f"selected_edges={diag['n_selected_edges']}"
        in stages["gauge:pass1:graph_select"][-1][4]
    )
    assert (
        f"used_edges={diag['n_used_edges']}"
        in stages["gauge:pass1:graph_rescue"][-1][4]
    )


def test_d2_pass1_progress_empty_graph_stages():
    data = np.full((64, 64, 3), 1000.0, dtype=np.float32)
    valid = np.ones((64, 64), dtype=bool)
    frames = (
        AlignedFrameCrop(
            frame_id="left", bbox=(0, 64, 0, 64),
            data=data.copy(), valid=valid.copy(),
        ),
        AlignedFrameCrop(
            frame_id="right", bbox=(0, 64, 100, 164),
            data=data.copy(), valid=valid.copy(),
        ),
    )
    events = []
    plan = solve_global_graph_photometric_plan(
        frames,
        pass1_progress=lambda *args: events.append(args),
    )
    diag = plan.provenance["solver_diagnostics"]
    assert diag["n_certified_candidates"] == 0
    assert diag["n_selected_edges"] == 0
    assert diag["n_used_edges"] == 0

    stages = _stage_events(events)
    candidates_events = stages["gauge:pass1:graph_candidates"]
    assert candidates_events[0][0] == "start"
    assert candidates_events[-1][0] == "end"
    assert candidates_events[0][2] == 0
    # The unique supported pair is scanned once even though no edge certifies.
    assert candidates_events[0][3] == 1
    assert candidates_events[-1][2] == 1
    assert candidates_events[-1][3] == 1
    assert "certified_candidates=0" in candidates_events[-1][4]
    for stage in (
        "gauge:pass1:graph_select",
        "gauge:pass1:graph_rescue",
    ):
        stage_events = stages[stage]
        assert stage_events[0][0] == "start"
        assert stage_events[-1][0] == "end"
        assert stage_events[0][2] == 0
        assert stage_events[-1][2] == 0
        assert stage_events[0][3] == 0
        assert stage_events[-1][3] == 0
