"""ZM-550-M3D7L9 — isolated serial photometric planning-budget tests.

These tests are pure unit tests.  They exercise the serial planning model
against the L7 retained-graph subtotal, the hybrid solver's effective sky
domain, exact integer terms, edge cases (f = 0, 512, 513), validation and a
real tiny SciPy sparse factorization showing fill relative to input sparsity.
No solver, provider, guard or existing test is modified.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass

import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from zemosaic.core.zegrid.photometric_retained_budget import (
    RetainedGraphBudget,
    estimate_retained_graph,
)
from zemosaic.core.zegrid.photometric_serial_budget import (
    SerialPhotometricBudget,
    estimate_serial_budget,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _expected_total(budget: SerialPhotometricBudget) -> int:
    return (
        budget.retained.subtotal_bytes
        + budget.source_decode_bytes
        + budget.reprojection_bytes
        + budget.cache_bytes
        + budget.preflight_scratch_bytes
        + budget.sparse_assembly_bytes
        + budget.factorization_bytes
        + budget.covariance_bytes
    )


def _assert_exact_terms(
    budget: SerialPhotometricBudget,
    *,
    boxes,
    source_shapes,
    cache_bytes,
    retained_strategy="global_graph",
    top_k=None,
    **retained_kwargs,
):
    n = len(boxes)
    if retained_strategy == "global_graph":
        retained_kwargs = {"top_k": 6 if top_k is None else top_k}
    retained = estimate_retained_graph(
        boxes, strategy=retained_strategy, **retained_kwargs
    )
    assert budget.retained == retained
    assert isinstance(budget.retained, RetainedGraphBudget)

    max_source = max(h * w for h, w in source_shapes)
    max_bbox = max((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in boxes)
    edges = retained.retained_edges
    free_order = min(n - 1, edges)
    assert budget.free_order == free_order
    assert budget.source_decode_bytes == 64 * max_source
    assert budget.reprojection_bytes == 512 * max_bbox
    assert budget.cache_bytes == cache_bytes
    assert budget.preflight_scratch_bytes == 2048 * n
    assert budget.sparse_assembly_bytes == 512 * edges + 2048 * n
    assert budget.factorization_bytes == 32 * free_order * (free_order + 1)
    expected_cov = 24 * min(free_order, 512) ** 2
    if free_order > 512:
        expected_cov += 4 * 8 * 32 * free_order
    assert budget.covariance_bytes == expected_cov
    assert budget.total_bytes == _expected_total(budget)


# ---------------------------------------------------------------------------
# Formula / API
# ---------------------------------------------------------------------------


def test_global_exact_terms_and_frozen_dataclass():
    boxes = [(0, 10, 0, 10)] * 3
    shapes = [(10, 10), (20, 10), (10, 10)]
    budget = estimate_serial_budget(
        boxes,
        shapes,
        1234,
        strategy="global_graph",
        solver_kwargs={"top_k": 6},
    )
    assert isinstance(budget, SerialPhotometricBudget)
    assert is_dataclass(budget)
    assert budget.retained.strategy == "global_graph"
    _assert_exact_terms(
        budget,
        boxes=boxes,
        source_shapes=shapes,
        cache_bytes=1234,
        retained_strategy="global_graph",
        top_k=6,
    )
    assert {
        "retained",
        "free_order",
        "source_decode_bytes",
        "reprojection_bytes",
        "cache_bytes",
        "preflight_scratch_bytes",
        "sparse_assembly_bytes",
        "factorization_bytes",
        "covariance_bytes",
    } <= {field.name for field in fields(SerialPhotometricBudget)}
    assert "total_bytes" in {
        name for name in dir(SerialPhotometricBudget) if not name.startswith("_")
    }
    with pytest.raises(FrozenInstanceError):
        budget.cache_bytes = 0


def test_global_top_k_defaults_to_six_and_unrelated_kwargs_ignored():
    boxes = [(0, 10, 0, 10)] * 4
    shapes = [(10, 10)] * 4
    base = estimate_serial_budget(
        boxes, shapes, 0, strategy="global_graph", solver_kwargs={}
    )
    with_kwargs = {
        "saturation_adu": 1000.0,
        "zone_step_px": "nonsense",
        "sky_origin_yx": (1.0, 2.0),
        "relative_photometry_sha256": None,
        "junk": object(),
    }
    same = estimate_serial_budget(
        boxes, shapes, 0, strategy="global_graph", solver_kwargs=with_kwargs
    )
    assert base.retained.top_k == 6
    assert base == same
    # The mapping must not be mutated.
    assert with_kwargs["zone_step_px"] == "nonsense"
    assert with_kwargs["junk"].__class__ is object


def test_hybrid_explicit_implicit_and_earlier_origin_equivalence():
    boxes = [(0, 100, 0, 100), (20, 120, 30, 130)]
    shapes = [(100, 100), (90, 120)]

    implicit = estimate_serial_budget(
        boxes, shapes, 0, strategy="hybrid_two_pass", solver_kwargs={}
    )
    explicit_same_domain = estimate_serial_budget(
        boxes,
        shapes,
        0,
        strategy="hybrid_two_pass",
        solver_kwargs={
            "sky_origin_yx": (0, 0),
            "sky_shape_hw": (120, 130),
            "zone_step_px": 48,
            "zone_pad_px": 16,
        },
    )
    assert implicit == explicit_same_domain
    _assert_exact_terms(
        implicit,
        boxes=boxes,
        source_shapes=shapes,
        cache_bytes=0,
        retained_strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(120, 130),
        zone_step_px=48,
        zone_pad_px=16,
    )

    # Origin earlier than every bbox: the effective shape grows from the origin
    # exactly as in photometric_hybrid_solver.py.
    implicit_earlier = estimate_serial_budget(
        boxes,
        shapes,
        0,
        strategy="hybrid_two_pass",
        solver_kwargs={"sky_origin_yx": (-40, -50)},
    )
    explicit_earlier = estimate_serial_budget(
        boxes,
        shapes,
        0,
        strategy="hybrid_two_pass",
        solver_kwargs={
            "sky_origin_yx": (-40, -50),
            "sky_shape_hw": (160, 180),
        },
    )
    assert implicit_earlier == explicit_earlier
    _assert_exact_terms(
        implicit_earlier,
        boxes=boxes,
        source_shapes=shapes,
        cache_bytes=0,
        retained_strategy="hybrid_two_pass",
        sky_origin_yx=(-40, -50),
        sky_shape_hw=(160, 180),
        zone_step_px=48,
        zone_pad_px=16,
    )
    assert implicit_earlier.retained.zone_count == 16
    assert implicit_earlier.retained.zone_incidences > 0

    # Shared translation of boxes and implicit origin leaves the grid identical.
    shifted_boxes = [(y0 - 100, y1 - 100, x0 - 50, x1 - 50)
                     for y0, y1, x0, x1 in boxes]
    shifted = estimate_serial_budget(
        shifted_boxes, shapes, 0, strategy="hybrid_two_pass",
        solver_kwargs={},
    )
    assert shifted.retained.zone_count == implicit.retained.zone_count
    assert shifted.retained.zone_incidences == implicit.retained.zone_incidences
    assert shifted.total_bytes == implicit.total_bytes


def test_hybrid_accepts_production_mesh_and_ignores_unrelated_kwargs():
    boxes = [(0, 1080, 0, 1920)] * 3
    shapes = [(1080, 1920)] * 3
    clean = {
        "zone_step_px": 1024,
        "zone_pad_px": 256,
    }
    noisy = {
        "zone_step_px": 1024,
        "zone_pad_px": 256,
        "top_k": "ignored",
        "saturation_adu": None,
        "sky_origin_yx": None,
        "sky_shape_hw": None,
        "parameters_tag": "x",
    }
    first = estimate_serial_budget(
        boxes, shapes, 0, strategy="hybrid_two_pass", solver_kwargs=clean
    )
    second = estimate_serial_budget(
        boxes, shapes, 0, strategy="hybrid_two_pass", solver_kwargs=noisy
    )
    assert first == second
    _assert_exact_terms(
        first,
        boxes=boxes,
        source_shapes=shapes,
        cache_bytes=0,
        retained_strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(1080, 1920),
        zone_step_px=1024,
        zone_pad_px=256,
    )


def test_source_and_bbox_maxima_are_independent():
    # Largest bbox belongs to frame 1; largest source shape to frame 0.
    boxes = [(0, 10, 0, 10), (0, 50, 0, 20)]
    shapes = [(100, 100), (10, 10)]
    budget = estimate_serial_budget(
        boxes, shapes, 0, strategy="global_graph", solver_kwargs={}
    )
    assert budget.source_decode_bytes == 64 * (100 * 100)
    assert budget.reprojection_bytes == 512 * (50 * 20)
    assert budget.source_decode_bytes != 64 * (50 * 20)
    assert budget.reprojection_bytes != 512 * (100 * 100)

    # Reverse the dominance: largest source is frame 1 and largest bbox frame 0.
    boxes2 = [(0, 50, 0, 20), (0, 10, 0, 10)]
    shapes2 = [(10, 10), (100, 100)]
    budget2 = estimate_serial_budget(
        boxes2, shapes2, 0, strategy="global_graph", solver_kwargs={}
    )
    assert budget2.source_decode_bytes == 64 * (100 * 100)
    assert budget2.reprojection_bytes == 512 * (50 * 20)

    # Maxima, not sums: two equal areas must not double the terms.
    boxes3 = [(0, 10, 0, 10), (0, 10, 0, 10)]
    shapes3 = [(20, 10), (20, 10)]
    budget3 = estimate_serial_budget(
        boxes3, shapes3, 0, strategy="global_graph", solver_kwargs={}
    )
    assert budget3.source_decode_bytes == 64 * 200
    assert budget3.reprojection_bytes == 512 * 100


# ---------------------------------------------------------------------------
# Free-order boundaries and disconnected/dense behavior
# ---------------------------------------------------------------------------


def test_free_order_zero_for_single_and_disjoint_boxes():
    single = estimate_serial_budget(
        [(0, 10, 0, 10)],
        [(10, 10)],
        0,
        strategy="global_graph",
        solver_kwargs={},
    )
    assert single.free_order == 0
    assert single.retained.retained_edges == 0
    assert single.sparse_assembly_bytes == 2048
    assert single.factorization_bytes == 0
    assert single.covariance_bytes == 0

    disjoint = estimate_serial_budget(
        [(0, 10, 0, 10), (0, 10, 20, 30), (0, 10, 40, 50)],
        [(10, 10)] * 3,
        0,
        strategy="global_graph",
        solver_kwargs={},
    )
    assert disjoint.retained.overlap_pairs == 0
    assert disjoint.retained.retained_edges == 0
    assert disjoint.free_order == 0
    assert disjoint.factorization_bytes == 0
    assert disjoint.covariance_bytes == 0
    assert disjoint.sparse_assembly_bytes == 2048 * 3


def test_free_order_512_and_513_covariance_switch():
    boxes_512 = [(0, 4, 0, 4)] * 513
    shapes_512 = [(4, 4)] * 513
    budget_512 = estimate_serial_budget(
        boxes_512,
        shapes_512,
        0,
        strategy="global_graph",
        solver_kwargs={"top_k": 1},
    )
    assert budget_512.free_order == 512
    assert budget_512.factorization_bytes == 32 * 512 * 513
    assert budget_512.covariance_bytes == 24 * 512 * 512

    boxes_513 = [(0, 4, 0, 4)] * 514
    shapes_513 = [(4, 4)] * 514
    budget_513 = estimate_serial_budget(
        boxes_513,
        shapes_513,
        0,
        strategy="global_graph",
        solver_kwargs={"top_k": 1},
    )
    assert budget_513.free_order == 513
    assert budget_513.factorization_bytes == 32 * 513 * 514
    assert budget_513.covariance_bytes == 24 * 512 * 512 + 4 * 8 * 32 * 513


def test_disconnected_sparse_versus_dense_goes_through_retained_edges():
    sparse_boxes = [(0, 4, i * 8, i * 8 + 4) for i in range(8)]
    dense_boxes = [(0, 4, 0, 4)] * 8
    shapes = [(4, 4)] * 8

    sparse = estimate_serial_budget(
        sparse_boxes, shapes, 0, strategy="global_graph", solver_kwargs={}
    )
    dense = estimate_serial_budget(
        dense_boxes, shapes, 0, strategy="global_graph", solver_kwargs={}
    )
    assert sparse.retained.overlap_pairs == 0
    assert sparse.free_order == 0
    assert sparse.factorization_bytes == 0
    assert sparse.covariance_bytes == 0
    assert dense.retained.overlap_pairs > 0
    assert dense.retained.retained_edges > 0
    assert dense.free_order == min(7, dense.retained.retained_edges)
    assert dense.factorization_bytes > 0
    assert dense.covariance_bytes > 0
    assert dense.total_bytes > sparse.total_bytes

    # Hybrid disconnected sparse domains are still counted through L7 geometry.
    sparse_hybrid = estimate_serial_budget(
        sparse_boxes,
        shapes,
        0,
        strategy="hybrid_two_pass",
        solver_kwargs={
            "zone_step_px": 16,
            "zone_pad_px": 0,
            "sky_shape_hw": (4, 64),
        },
    )
    assert sparse_hybrid.retained.overlap_pairs == 0
    assert sparse_hybrid.retained.retained_edges == 0
    assert sparse_hybrid.free_order == 0
    _assert_exact_terms(
        sparse_hybrid,
        boxes=sparse_boxes,
        source_shapes=shapes,
        cache_bytes=0,
        retained_strategy="hybrid_two_pass",
        sky_origin_yx=(0, 0),
        sky_shape_hw=(4, 64),
        zone_step_px=16,
        zone_pad_px=0,
    )


# ---------------------------------------------------------------------------
# Validation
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
def test_rejects_invalid_bboxes(bad_bboxes):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            bad_bboxes,
            [(1, 1)],
            0,
            strategy="global_graph",
            solver_kwargs={},
        )


@pytest.mark.parametrize(
    "bad_shapes",
    [
        [],
        [(1, 1)],
        [(1, 1), (1, 1), (1, 1)],
        [(0, 1), (1, 1)],
        [(-1, 1), (1, 1)],
        [(1.0, 1), (1, 1)],
        [(True, 1), (1, 1)],
        [(1,), (1, 1)],
        [(1, 1, 1), (1, 1)],
        "not-a-sequence",
        {"a": 1},
        np.array([[1, 1]], dtype=np.float64),
        np.zeros((2, 3), dtype=np.int64),
    ],
)
def test_rejects_invalid_source_shapes(bad_shapes):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            [(0, 1, 0, 1), (0, 1, 0, 1)],
            bad_shapes,
            0,
            strategy="global_graph",
            solver_kwargs={},
        )


@pytest.mark.parametrize("strategy", ["", "global", "hybrid", "HYBRID_TWO_PASS", None, 0, True])
def test_rejects_invalid_strategy(strategy):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            [(0, 1, 0, 1)],
            [(1, 1)],
            0,
            strategy=strategy,
            solver_kwargs={},
        )


@pytest.mark.parametrize(
    "cache_bytes",
    [-1, True, False, np.bool_(True), 1.0, "0", None],
)
def test_rejects_invalid_cache_bytes(cache_bytes):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            [(0, 1, 0, 1)],
            [(1, 1)],
            cache_bytes,
            strategy="global_graph",
            solver_kwargs={},
        )


@pytest.mark.parametrize("solver_kwargs", [None, [], "kwargs", 1])
def test_rejects_invalid_solver_kwargs(solver_kwargs):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            [(0, 1, 0, 1)],
            [(1, 1)],
            0,
            strategy="global_graph",
            solver_kwargs=solver_kwargs,
        )


@pytest.mark.parametrize(
    "top_k", [0, -1, True, False, np.bool_(True), 1.0, "6", None]
)
def test_global_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            [(0, 1, 0, 1)],
            [(1, 1)],
            0,
            strategy="global_graph",
            solver_kwargs={"top_k": top_k},
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sky_origin_yx": (0,), "sky_shape_hw": (5, 5)},
        {"sky_origin_yx": (0.0, 0), "sky_shape_hw": (5, 5)},
        {"sky_origin_yx": (True, 0), "sky_shape_hw": (5, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5,)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (0, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (-5, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5.0, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (True, 5)},
        # Origin later than bbox.
        {"sky_origin_yx": (1, 0)},
        {"sky_origin_yx": (0, 1)},
        # Shape too small to contain bbox.
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (4, 5)},
        {"sky_origin_yx": (0, 0), "sky_shape_hw": (5, 4)},
        # Invalid zone mesh parameters.
        {"zone_step_px": 0},
        {"zone_step_px": 15},
        {"zone_step_px": -1},
        {"zone_step_px": True},
        {"zone_step_px": 16.0},
        {"zone_pad_px": -1},
        {"zone_pad_px": False},
        {"zone_pad_px": 1.0},
    ],
)
def test_hybrid_rejects_invalid_domain_and_mesh(kwargs):
    with pytest.raises(ValueError):
        estimate_serial_budget(
            [(0, 5, 0, 5)],
            [(5, 5)],
            0,
            strategy="hybrid_two_pass",
            solver_kwargs=kwargs,
        )


def test_numpy_integers_accepted_and_all_fields_plain_ints():
    boxes = np.array([[0, 6, 0, 6], [1, 7, 1, 7]], dtype=np.int64)
    shapes = np.array([[6, 6], [8, 6]], dtype=np.int32)
    budget = estimate_serial_budget(
        boxes,
        shapes,
        np.int64(17),
        strategy="global_graph",
        solver_kwargs={"top_k": np.int64(3)},
    )
    assert budget.retained.top_k == 3
    assert budget.source_decode_bytes == 64 * 48
    assert all(
        type(value) is int
        for value in (
            budget.free_order,
            budget.source_decode_bytes,
            budget.reprojection_bytes,
            budget.cache_bytes,
            budget.preflight_scratch_bytes,
            budget.sparse_assembly_bytes,
            budget.factorization_bytes,
            budget.covariance_bytes,
            budget.total_bytes,
        )
    )

    hybrid = estimate_serial_budget(
        [(np.int64(0), np.int64(5), np.int64(0), np.int64(5))],
        [(np.int32(5), np.int64(5))],
        np.int8(0),
        strategy="hybrid_two_pass",
        solver_kwargs={
            "zone_step_px": np.int32(16),
            "zone_pad_px": np.int8(0),
            "sky_origin_yx": (np.int16(0), np.int64(0)),
            "sky_shape_hw": np.array([5, 5], dtype=np.int64),
        },
    )
    assert hybrid.retained.zone_count == 1
    assert hybrid.retained.zone_incidences == 1
    assert type(hybrid.total_bytes) is int


# ---------------------------------------------------------------------------
# Huge coordinates and huge N without materialization
# ---------------------------------------------------------------------------


def test_huge_coordinates_do_not_overflow():
    huge = 10**100
    boxes = [(0, huge, 0, huge), (0, huge, 0, huge)]
    budget = estimate_serial_budget(
        boxes,
        [(huge, huge), (huge, huge)],
        0,
        strategy="global_graph",
        solver_kwargs={"top_k": 6},
    )
    assert budget.retained.overlap_pairs == 1
    assert budget.retained.retained_edges == 1
    assert budget.free_order == 1
    assert budget.source_decode_bytes == 64 * huge * huge
    assert budget.reprojection_bytes == 512 * huge * huge
    assert budget.factorization_bytes == 32 * 1 * 2
    assert type(budget.total_bytes) is int

    step = 10**50
    pad = 10**40
    hybrid = estimate_serial_budget(
        boxes,
        [(huge, huge), (huge, huge)],
        0,
        strategy="hybrid_two_pass",
        solver_kwargs={
            "sky_origin_yx": (-huge, -huge),
            "sky_shape_hw": (2 * huge, 2 * huge),
            "zone_step_px": step,
            "zone_pad_px": pad,
        },
    )
    expected_side = (2 * huge + step - 1) // step
    assert hybrid.retained.zone_count == expected_side * expected_side
    assert hybrid.total_bytes > 0


def test_20000_identical_boxes_no_materialization():
    n = 20000
    boxes = [(0, 1080, 0, 1920)] * n
    shapes = [(1080, 1920)] * n
    budget = estimate_serial_budget(
        boxes,
        shapes,
        0,
        strategy="global_graph",
        solver_kwargs={},
    )
    assert budget.retained.n_frames == n
    assert budget.retained.overlap_pairs == n * (n - 1) // 2
    assert budget.free_order == n - 1
    assert budget.factorization_bytes == 32 * (n - 1) * n
    assert budget.covariance_bytes == (
        24 * 512 * 512 + 4 * 8 * 32 * (n - 1)
    )
    assert budget.total_bytes == _expected_total(budget)


# ---------------------------------------------------------------------------
# Real tiny SciPy connected graph: fill exceeds input sparsity
# ---------------------------------------------------------------------------


def test_real_scipy_connected_graph_fill_exceeds_input_sparsity():
    # Star with 8 nodes: anchor is one leaf, the center is eliminated first,
    # turning the remaining leaves into a dense clique (classic fill-in).
    n = 8
    edges = [(0, leaf) for leaf in range(1, n)]
    anchor = n - 1
    free = [node for node in range(n) if node != anchor]
    free_index = {node: index for index, node in enumerate(free)}
    rows = []
    cols = []
    vals = []
    for row, (u, v) in enumerate(edges):
        for node, sign in ((u, 1.0), (v, -1.0)):
            if node != anchor:
                rows.append(row)
                cols.append(free_index[node])
                vals.append(sign)
    nf = n - 1
    A = csc_matrix((vals, (rows, cols)), shape=(len(edges), nf))
    L = (A.T @ A).tocsc()
    lu = splu(L)
    factor_nnz = lu.L.nnz + lu.U.nnz
    f = nf
    assert factor_nnz > L.nnz > 0
    assert factor_nnz > A.nnz > 0
    assert factor_nnz <= f * (f + 1)
    # The planning allowance reserves 32 bytes for every f*(f+1) logical slot.
    allowance_slots = 32 * f * (f + 1) // 32
    assert factor_nnz <= allowance_slots
    assert factor_nnz == 56
    assert L.nnz == 19
