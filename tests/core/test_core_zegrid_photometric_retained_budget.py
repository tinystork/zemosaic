"""ZM-550-M3D7L7 — isolated retained-graph budget tests.

Unit and small-solver evidence only.  These tests exercise the pure budget
module against the real packed-mask payload, the real geometric counters, and
the actual D2 / D2 bis selected/kept edge outputs on small synthetic inputs.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import numpy as np
import pytest

from zemosaic.core.zegrid import photometric_graph_solver as pgs
from zemosaic.core.zegrid import photometric_hybrid_solver as phs
from zemosaic.core.zegrid.photometric_geometry_bounds import (
    count_bbox_overlaps,
    count_zone_memberships,
)
from zemosaic.core.zegrid.photometric_packed_mask import PackedPhotometricMask
from zemosaic.core.zegrid.photometric_retained_budget import (
    RetainedGraphBudget,
    estimate_retained_graph,
)
from zemosaic.core.zegrid.photometric_stream_edges import StreamingEdgeSelector
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    DEV_SEEDS,
    AlignedFrameCrop,
    build_synthetic_rgb_mosaic_scene,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _expected_packed_bytes(boxes):
    return sum(
        (y1 - y0) * ((x0 % 8 + (x1 - x0) + 7) // 8)
        for (y0, y1, x0, x1) in boxes
    )


def _expected_formula(
    *,
    n,
    p,
    z,
    i,
    h,
    e,
    b,
    f,
    m,
    packed,
):
    return (
        packed
        + 8192 * n
        + 4096 * (e + h + b + f + m)
        + 256 * z
        + 128 * i
    )


def _frames_for(bboxes, *, seed=17):
    rng = np.random.default_rng(seed)
    frames = []
    for idx, (y0, y1, x0, x1) in enumerate(bboxes):
        data = rng.normal(
            100.0 + idx, 2.5, size=(y1 - y0, x1 - x0, 3)
        ).astype("f4")
        valid = np.ones((y1 - y0, x1 - x0), dtype=bool)
        frames.append(AlignedFrameCrop(f"f{idx}", (y0, y1, x0, x1), data, valid))
    return frames


def _record_global_selector(monkeypatch):
    created = []

    class _Recording(StreamingEdgeSelector):
        def __init__(self, n, top_k=4, block_size=4096):
            super().__init__(n, top_k, block_size)
            self.finish_result = None
            created.append(self)

        def finish(self, preconnected=()):
            self.finish_result = super().finish(preconnected)
            return self.finish_result

    monkeypatch.setattr(pgs, "StreamingEdgeSelector", _Recording)
    return created


def _record_hybrid_selector(monkeypatch):
    created = []

    class _Recording(StreamingEdgeSelector):
        def __init__(self, n, top_k=4, block_size=4096):
            super().__init__(n, top_k, block_size)
            self.finish_result = None
            created.append(self)

        def finish(self, preconnected=()):
            self.finish_result = super().finish(preconnected)
            return self.finish_result

    monkeypatch.setattr(
        phs.photometric_stream_edges, "StreamingEdgeSelector", _Recording
    )
    return created


# ---------------------------------------------------------------------------
# Packed-mask payload exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bboxes",
    [
        [(0, 7, 0, 5)],                    # odd height and width, aligned x0
        [(0, 7, 0, 9)],                    # row-ceil differs from area-ceil
        [(-3, 4, 3, 5)],                   # unaligned / negative global x0
        [(10, 17, -5, 3)],                 # negative x0, odd width
        [(0, 3, 5, 6), (4, 9, 1, 12)],     # mixed alignments
    ],
)
def test_packed_mask_payload_is_exact_against_actual_packed_masks(bboxes):
    actual = 0
    for bbox in bboxes:
        y0, y1, x0, x1 = bbox
        mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        mask.reshape(-1)[::3] = True
        packed = PackedPhotometricMask(mask, bbox)
        actual += packed.nbytes

    budget = estimate_retained_graph(
        bboxes, strategy="global_graph", top_k=1
    )
    expected = _expected_packed_bytes(bboxes)
    assert expected == actual
    assert budget.packed_mask_bytes == actual
    # A single 7x7 odd-row mask is 7 * ceil(7/8) = 7, not ceil(49/8) = 7.
    if bboxes == [(0, 7, 0, 5)]:
        assert budget.packed_mask_bytes == 7
    if bboxes == [(0, 7, 0, 9)]:
        assert budget.packed_mask_bytes == 14


# ---------------------------------------------------------------------------
# Retained counts / formulas, duplicates and disjoint
# ---------------------------------------------------------------------------

def test_global_graph_formula_and_duplicate_counts():
    boxes = [(0, 10, 0, 10)] * 3
    p = count_bbox_overlaps(boxes)
    assert p == 3
    budget = estimate_retained_graph(
        boxes, strategy="global_graph", top_k=6
    )
    n = 3
    h = min(n * 6, 2 * p)
    e = min(p, h + n - 1)
    b = min(p, max(4096, n))
    f = min(p, n - 1)
    packed = _expected_packed_bytes(boxes)

    assert isinstance(budget, RetainedGraphBudget)
    assert is_dataclass(budget)
    assert budget.strategy == "global_graph"
    assert budget.n_frames == n
    assert budget.overlap_pairs == p
    assert budget.zone_count == 0
    assert budget.zone_incidences == 0
    assert budget.anchor_count_upper == 0
    assert budget.heap_slots == h
    assert budget.retained_edges == e
    assert budget.block_edges == b
    assert budget.forest_edges == f
    assert budget.failed_tier_memo_entries == 0
    assert budget.packed_mask_bytes == packed
    assert budget.frame_bytes == 8192 * n
    assert budget.edge_bytes == 4096 * (e + h + b + f + 0)
    assert budget.zone_bytes == 0
    assert budget.incidence_bytes == 0
    assert budget.subtotal_bytes == _expected_formula(
        n=n, p=p, z=0, i=0, h=h, e=e, b=b, f=f, m=0, packed=packed
    )


def test_global_graph_disjoint_counts():
    boxes = [(0, 4, 0, 4), (0, 4, 10, 14)]
    budget = estimate_retained_graph(
        boxes, strategy="global_graph", top_k=6
    )
    packed = _expected_packed_bytes(boxes)
    assert budget.overlap_pairs == 0
    assert budget.heap_slots == 0
    assert budget.retained_edges == 0
    assert budget.block_edges == 0
    assert budget.forest_edges == 0
    assert budget.failed_tier_memo_entries == 0
    assert budget.packed_mask_bytes == packed
    assert budget.frame_bytes == 8192 * 2
    assert budget.edge_bytes == 0
    assert budget.subtotal_bytes == packed + 8192 * 2


def test_hybrid_formula_duplicate_and_disjoint_counts():
    # Duplicate boxes: P=1, one anchored zone, two incidences.
    dup_boxes = [(0, 4, 0, 4)] * 2
    dup = estimate_retained_graph(
        dup_boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(4, 4),
        zone_step_px=4,
        zone_pad_px=0,
    )
    assert dup.overlap_pairs == 1
    assert (dup.zone_count, dup.zone_incidences) == (1, 2)
    assert dup.anchor_count_upper == min(2, 1, 2)
    assert dup.heap_slots == 0
    assert dup.retained_edges == min(1, 2 + 0 + 1)
    assert dup.block_edges == 1
    assert dup.forest_edges == 1
    assert dup.failed_tier_memo_entries == 4096
    assert dup.edge_bytes == 4096 * (
        dup.retained_edges + 0 + 1 + 1 + 4096
    )
    assert dup.subtotal_bytes == _expected_formula(
        n=2, p=1, z=dup.zone_count, i=dup.zone_incidences,
        h=0, e=dup.retained_edges, b=1, f=1, m=4096,
        packed=_expected_packed_bytes(dup_boxes),
    )

    # Disjoint boxes: P=0, two separate zones; memo is NOT capped by P.
    dis_boxes = [(0, 4, 0, 4), (0, 4, 8, 12)]
    dis = estimate_retained_graph(
        dis_boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(4, 16),
        zone_step_px=4,
        zone_pad_px=0,
    )
    assert dis.overlap_pairs == 0
    assert dis.zone_count == 4
    assert dis.zone_incidences == 2
    assert dis.retained_edges == 0
    assert dis.block_edges == 0
    assert dis.forest_edges == 0
    assert dis.failed_tier_memo_entries == 4096
    assert dis.edge_bytes == 4096 * 4096
    assert dis.subtotal_bytes == (
        _expected_packed_bytes(dis_boxes)
        + 8192 * 2
        + 4096 * 4096
        + 256 * 4
        + 128 * 2
    )


def test_frozen_budget_rejects_assignment_and_has_explicit_terms():
    budget = estimate_retained_graph(
        [(0, 4, 0, 4)], strategy="global_graph", top_k=2
    )
    with pytest.raises(FrozenInstanceError):
        budget.n_frames = 99
    names = {f.name for f in fields(RetainedGraphBudget)}
    assert {
        "n_frames",
        "overlap_pairs",
        "zone_count",
        "zone_incidences",
        "heap_slots",
        "retained_edges",
        "block_edges",
        "forest_edges",
        "failed_tier_memo_entries",
        "packed_mask_bytes",
        "frame_bytes",
        "edge_bytes",
        "zone_bytes",
        "incidence_bytes",
    } <= names
    assert budget.subtotal_bytes == (
        budget.packed_mask_bytes
        + budget.frame_bytes
        + budget.edge_bytes
        + budget.zone_bytes
        + budget.incidence_bytes
    )


# ---------------------------------------------------------------------------
# Validation, numpy integer support, huge-coordinate safety
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_bboxes",
    [
        [],
        (),
        np.empty((0, 4), dtype=np.int64),
        [(0, 0, 0, 1)],
        [(0, 1, 1, 1)],
        [(0, 1, 0, 1.0)],
        [(True, 1, 0, 1)],
        [(0, 1, 0, 1, 2)],
        "not-a-sequence",
        {"a": 1},
        iter([(0, 1, 0, 1)]),
        np.zeros((2, 3), dtype=np.int64),
    ],
)
def test_rejects_empty_and_malformed_bboxes(bad_bboxes):
    with pytest.raises(ValueError):
        estimate_retained_graph(bad_bboxes, strategy="global_graph", top_k=1)


@pytest.mark.parametrize(
    "strategy",
    ["", "global", "hybrid", "HYBRID_TWO_PASS", None, 0, True],
)
def test_rejects_invalid_strategy(strategy):
    with pytest.raises(ValueError):
        estimate_retained_graph(
            [(0, 1, 0, 1)], strategy=strategy, top_k=1
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, False, np.bool_(True), 1.0, "6", None],
)
def test_global_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        estimate_retained_graph(
            [(0, 1, 0, 1)], strategy="global_graph", top_k=top_k
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sky_origin_yx": None, "sky_shape_hw": (5, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": None},
        {"sky_origin_yx": (0,), "sky_shape_hw": (5, 5)},
        {"sky_origin_yx": (0.0, 0), "sky_shape_hw": (5, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5,)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (0, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_step_px": 0},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_step_px": -1},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_step_px": True},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_step_px": 16.0},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_pad_px": -1},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_pad_px": False},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 5), "zone_pad_px": 1.0},
    ],
)
def test_hybrid_rejects_missing_or_invalid_domain(kwargs):
    with pytest.raises(ValueError):
        estimate_retained_graph(
            [(0, 1, 0, 1)],
            strategy="hybrid_two_pass",
            **kwargs,
        )


def test_numpy_integer_inputs_are_accepted_and_fields_are_python_ints():
    boxes = np.array([[0, 6, 0, 6], [1, 7, 1, 7]], dtype=np.int64)
    budget = estimate_retained_graph(
        boxes,
        strategy="global_graph",
        top_k=np.int64(3),
    )
    assert budget.overlap_pairs == 1
    assert budget.top_k == 3
    assert all(
        type(value) is int
        for value in (
            budget.n_frames,
            budget.overlap_pairs,
            budget.zone_count,
            budget.zone_incidences,
            budget.heap_slots,
            budget.retained_edges,
            budget.block_edges,
            budget.forest_edges,
            budget.failed_tier_memo_entries,
            budget.packed_mask_bytes,
            budget.frame_bytes,
            budget.edge_bytes,
            budget.zone_bytes,
            budget.incidence_bytes,
            budget.subtotal_bytes,
        )
    )

    hybrid = estimate_retained_graph(
        [(np.int64(0), np.int64(5), np.int64(0), np.int64(5))],
        strategy="hybrid_two_pass",
        sky_origin_yx=(np.int32(0), np.int64(0)),
        sky_shape_hw=(np.int16(5), np.int8(5)),
        zone_step_px=np.int32(5),
        zone_pad_px=np.int8(0),
    )
    assert hybrid.zone_count == 1
    assert hybrid.zone_incidences == 1
    assert hybrid.anchor_count_upper == 1
    assert type(hybrid.zone_incidences) is int
    assert type(hybrid.subtotal_bytes) is int


def test_huge_coordinates_no_underflow_or_overflow():
    huge = 10**100
    boxes = [(0, huge, 0, huge), (0, huge, 0, huge)]

    single = estimate_retained_graph(
        [(0, 1, 0, 1)], strategy="global_graph", top_k=6
    )
    assert single.overlap_pairs == 0
    assert single.heap_slots == 0
    assert single.retained_edges == 0
    assert single.block_edges == 0
    assert single.forest_edges == 0
    assert single.subtotal_bytes > 0

    global_budget = estimate_retained_graph(
        boxes, strategy="global_graph", top_k=6
    )
    assert global_budget.overlap_pairs == 1
    assert global_budget.packed_mask_bytes == (
        2 * huge * ((huge + 7) // 8)
    )
    assert global_budget.retained_edges == 1
    assert global_budget.subtotal_bytes > 0

    step = 10**50
    pad = 10**40
    hybrid_budget = estimate_retained_graph(
        boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(-huge, -huge),
        sky_shape_hw=(2 * huge, 2 * huge),
        zone_step_px=step,
        zone_pad_px=pad,
    )
    expected_side = (2 * huge + step - 1) // step
    assert hybrid_budget.zone_count == expected_side * expected_side
    assert hybrid_budget.zone_incidences > 0
    assert hybrid_budget.zone_incidences <= 2 * (
        hybrid_budget.zone_count
    )
    assert hybrid_budget.subtotal_bytes > 0


# ---------------------------------------------------------------------------
# Bounds against the actual solvers
# ---------------------------------------------------------------------------

def test_global_bounds_cover_actual_solver_selected_and_kept_edges(monkeypatch):
    scene = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEEDS[0], include_isolated_component=True
    )
    created = _record_global_selector(monkeypatch)
    plan = pgs.solve_global_graph_photometric_plan(scene.frames, top_k=1)
    assert len(created) == 1
    selected, rescue = created[0].finish_result
    actual_selected = len(selected)
    actual_used = actual_selected + len(rescue)
    assert actual_used > 0
    assert len(rescue) > 0  # top_k=1 exercises the rescue certificate

    bboxes = [tuple(f.bbox) for f in scene.frames]
    budget = estimate_retained_graph(
        bboxes, strategy="global_graph", top_k=1
    )
    diag = plan.provenance["solver_diagnostics"]
    assert actual_selected <= budget.heap_slots
    assert actual_used <= budget.retained_edges
    assert actual_used <= budget.overlap_pairs
    assert diag["n_selected_edges"] == actual_selected
    assert diag["n_used_edges"] <= budget.retained_edges
    assert budget.heap_slots == min(
        budget.n_frames, 2 * budget.overlap_pairs
    )


def test_hybrid_bounds_cover_actual_rescue_solver_edges(monkeypatch):
    n = 8
    rng = np.random.default_rng(123)
    frames = []
    for i in range(n):
        data = rng.normal(100.0 + i, 2.5, size=(24, 24, 3)).astype("f4")
        valid = np.ones((24, 24), dtype=bool)
        valid[0, 0] = False
        data[0, 0] = np.nan
        frames.append(
            AlignedFrameCrop(f"f{i}", (0, 24, 0, 24), data, valid)
        )
    created = _record_hybrid_selector(monkeypatch)
    plan = phs.solve_hybrid_two_pass_photometric_plan(
        frames, zone_step_px=16, zone_pad_px=0
    )
    diag = plan.provenance["solver_diagnostics"]
    assert diag["n_tier1_hub_edges"] == 0
    assert diag["n_tier2_anchor_edges"] == 0
    assert diag["n_tier3_rescue_edges"] == n - 1
    assert len(created) == 1
    selected, rescue = created[0].finish_result
    assert selected == []
    assert len(rescue) == n - 1
    actual = len(selected) + len(rescue)

    budget = estimate_retained_graph(
        [(0, 24, 0, 24)] * n,
        strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(24, 24),
        zone_step_px=16,
        zone_pad_px=0,
    )
    assert budget.heap_slots == 0
    assert budget.failed_tier_memo_entries == 4096
    assert budget.retained_edges >= actual
    assert budget.overlap_pairs >= actual
    assert diag["n_used_edges"] <= budget.retained_edges
    assert budget.zone_incidences == n * 4


def test_actual_solvers_duplicate_and_disjoint_bounds(monkeypatch):
    duplicate_boxes = [(0, 24, 0, 24)] * 2
    duplicate_frames = _frames_for(duplicate_boxes, seed=31)

    created = _record_global_selector(monkeypatch)
    plan = pgs.solve_global_graph_photometric_plan(
        duplicate_frames, top_k=1
    )
    selected, rescue = created[-1].finish_result
    budget = estimate_retained_graph(
        duplicate_boxes, strategy="global_graph", top_k=1
    )
    assert budget.overlap_pairs == 1
    assert budget.retained_edges == 1
    assert len(selected) + len(rescue) <= budget.retained_edges
    assert plan.provenance["solver_diagnostics"]["n_used_edges"] <= budget.retained_edges

    disjoint_boxes = [(0, 24, 0, 24), (0, 24, 100, 124)]
    disjoint_frames = _frames_for(disjoint_boxes, seed=32)
    plan_dis = pgs.solve_global_graph_photometric_plan(
        disjoint_frames, top_k=1
    )
    selected_d, rescue_d = created[-1].finish_result
    budget_dis = estimate_retained_graph(
        disjoint_boxes, strategy="global_graph", top_k=1
    )
    assert budget_dis.overlap_pairs == 0
    assert budget_dis.retained_edges == 0
    assert selected_d == [] and rescue_d == []
    assert plan_dis.provenance["solver_diagnostics"]["n_used_edges"] == 0

    # Hybrid duplicate: one anchored tier-1 edge.
    plan_dup_h = phs.solve_hybrid_two_pass_photometric_plan(
        duplicate_frames,
        zone_step_px=16,
        zone_pad_px=0,
        sky_origin_yx=(0, 0),
        sky_shape_hw=(24, 24),
    )
    diag_dup_h = plan_dup_h.provenance["solver_diagnostics"]
    used_dup_h = (
        diag_dup_h["n_tier1_hub_edges"]
        + diag_dup_h["n_tier2_anchor_edges"]
        + diag_dup_h["n_tier3_rescue_edges"]
    )
    budget_dup_h = estimate_retained_graph(
        duplicate_boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(24, 24),
        zone_step_px=16,
        zone_pad_px=0,
    )
    assert budget_dup_h.overlap_pairs == 1
    assert used_dup_h <= budget_dup_h.retained_edges

    # Hybrid disjoint: two disconnected anchors, no certified edge.
    plan_dis_h = phs.solve_hybrid_two_pass_photometric_plan(
        disjoint_frames,
        zone_step_px=16,
        zone_pad_px=0,
        sky_origin_yx=(0, 0),
        sky_shape_hw=(24, 124),
    )
    diag_dis_h = plan_dis_h.provenance["solver_diagnostics"]
    used_dis_h = (
        diag_dis_h["n_tier1_hub_edges"]
        + diag_dis_h["n_tier2_anchor_edges"]
        + diag_dis_h["n_tier3_rescue_edges"]
    )
    budget_dis_h = estimate_retained_graph(
        disjoint_boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(24, 124),
        zone_step_px=16,
        zone_pad_px=0,
    )
    assert budget_dis_h.overlap_pairs == 0
    assert budget_dis_h.retained_edges == 0
    assert used_dis_h == 0


# ---------------------------------------------------------------------------
# 20k scale analytic counts and pathological many-zones dense worst case
# ---------------------------------------------------------------------------

def test_20k_dense_identical_and_sparse_disjoint_analytic_counts():
    n = 20000
    dense_boxes = [(0, 1080, 0, 1920)] * n
    dense_p = n * (n - 1) // 2

    for strategy in ("global_graph", "hybrid_two_pass"):
        budget = estimate_retained_graph(
            dense_boxes,
            strategy=strategy,
            top_k=6,
            sky_origin_yx=(0, 0),
            sky_shape_hw=(1080, 1920),
            zone_step_px=1024,
            zone_pad_px=256,
        )
        assert budget.n_frames == n
        assert budget.overlap_pairs == dense_p
        assert budget.packed_mask_bytes == n * 1080 * ((1920 + 7) // 8)
        if strategy == "global_graph":
            h = min(n * 6, 2 * dense_p)
            e = min(dense_p, h + n - 1)
            assert budget.zone_count == 0
            assert budget.zone_incidences == 0
            assert budget.heap_slots == h
            assert budget.retained_edges == e
            assert budget.failed_tier_memo_entries == 0
        else:
            z = (1080 + 1023) // 1024 * ((1920 + 1023) // 1024)
            i = n * z
            a = min(n, z, i)
            e = min(dense_p, i + a * (a - 1) // 2 + n - 1)
            assert budget.zone_count == z == 4
            assert budget.zone_incidences == i
            assert budget.anchor_count_upper == a
            assert budget.heap_slots == 0
            assert budget.retained_edges == e
            assert budget.failed_tier_memo_entries == 4096
        assert budget.block_edges == min(dense_p, max(4096, n))
        assert budget.forest_edges == min(dense_p, n - 1)
        assert budget.subtotal_bytes == _expected_formula(
            n=n,
            p=dense_p,
            z=budget.zone_count,
            i=budget.zone_incidences,
            h=budget.heap_slots,
            e=budget.retained_edges,
            b=budget.block_edges,
            f=budget.forest_edges,
            m=budget.failed_tier_memo_entries,
            packed=budget.packed_mask_bytes,
        )

    # Sparse disjoint: one 1x1 box centred in each of 100x200 zones of the
    # actual 1024-px mesh, with the 256-px halo far from every box.
    rows, cols = 100, 200
    sparse_boxes = [
        (r * 1024 + 512, r * 1024 + 513,
         c * 1024 + 512, c * 1024 + 513)
        for r in range(rows)
        for c in range(cols)
    ]
    assert len(sparse_boxes) == n
    assert count_bbox_overlaps(sparse_boxes) == 0
    sparse_z = rows * cols
    sparse_i = n
    for strategy in ("global_graph", "hybrid_two_pass"):
        budget = estimate_retained_graph(
            sparse_boxes,
            strategy=strategy,
            top_k=6,
            sky_origin_yx=(0, 0),
            sky_shape_hw=(rows * 1024, cols * 1024),
            zone_step_px=1024,
            zone_pad_px=256,
        )
        assert budget.overlap_pairs == 0
        assert budget.retained_edges == 0
        assert budget.heap_slots == 0
        assert budget.block_edges == 0
        assert budget.forest_edges == 0
        assert budget.packed_mask_bytes == n
        if strategy == "hybrid_two_pass":
            assert budget.zone_count == sparse_z
            assert budget.zone_incidences == sparse_i
            assert budget.anchor_count_upper == min(n, sparse_z, sparse_i)
            assert budget.failed_tier_memo_entries == 4096
        else:
            assert budget.zone_count == 0
            assert budget.zone_incidences == 0
            assert budget.failed_tier_memo_entries == 0


def test_pathological_many_zones_keep_dense_worst_case():
    n = 20
    huge = 10**9
    boxes = [(0, huge, 0, huge)] * n
    p = n * (n - 1) // 2
    budget = estimate_retained_graph(
        boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(huge, huge),
        zone_step_px=1,
        zone_pad_px=0,
    )
    assert budget.overlap_pairs == p
    assert budget.zone_count == huge * huge
    assert budget.zone_incidences == n * huge * huge
    assert budget.anchor_count_upper == n
    assert budget.retained_edges == p
    assert budget.zone_bytes == 256 * huge * huge
    assert budget.incidence_bytes == 128 * n * huge * huge


def test_zone_memberships_are_reused_via_l6_counters():
    boxes = [(0, 10, 0, 10), (5, 15, 5, 15)]
    expected_z, expected_i = count_zone_memberships(
        boxes,
        sky_origin_yx=(-2, -2),
        sky_shape_hw=(20, 20),
        zone_step_px=4,
        zone_pad_px=1,
    )
    budget = estimate_retained_graph(
        boxes,
        strategy="hybrid_two_pass",
        sky_origin_yx=(-2, -2),
        sky_shape_hw=(20, 20),
        zone_step_px=4,
        zone_pad_px=1,
    )
    assert (budget.zone_count, budget.zone_incidences) == (
        expected_z,
        expected_i,
    )
