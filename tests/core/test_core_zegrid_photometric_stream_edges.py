"""Tests for the bounded-memory streaming photometric edge selector.

These tests compare :class:`StreamingEdgeSelector` against an independent,
exhaustive reference implementation that materialises/sorts the full candidate
stream exactly like the historical solver.  They also exercise bounded
retention on dense small graphs and a generated sparse 20k-frame stream.
This is unit-level evidence, not production qualification.
"""

from __future__ import annotations

import itertools
import random

import pytest

from zemosaic.core.zegrid.photometric_stream_edges import StreamingEdgeSelector


# ---------------------------------------------------------------------------
# Independent reference (sort + union over the full candidate stream)
# ---------------------------------------------------------------------------

def _reference_selector(n, candidates, top_k, preconnected=()):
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
    for u, v in preconnected:
        union(u, v)

    remaining = [
        c for c in candidates if (c[1], c[2]) not in selected_pairs
    ]
    remaining.sort(key=lambda c: (-c[0], c[1], c[2]))
    rescue = []
    for cand in remaining:
        if union(cand[1], cand[2]):
            rescue.append(cand)
    return selected, rescue


def _candidate(n_common, u, v):
    # Full existing 7-int tuple layout:
    # (n_common, u, v, iy0, iy1, ix0, ix1)
    return (n_common, u, v, 2 * u, 2 * u + 1, 2 * v, 2 * v + 1)


def _random_candidate_list(n, rng, pair_count=None, n_common_choices=None):
    pairs = list(itertools.combinations(range(n), 2))
    rng.shuffle(pairs)
    if pair_count is None:
        pair_count = rng.randint(0, len(pairs))
    pairs = pairs[:pair_count]
    if n_common_choices is None:
        n_common_choices = (0, 1, 1, 2, 3, 5)
    candidates = [
        _candidate(rng.choice(n_common_choices), u, v)
        for (u, v) in pairs
    ]
    rng.shuffle(candidates)
    return candidates


# ---------------------------------------------------------------------------
# Exact agreement with exhaustive reference
# ---------------------------------------------------------------------------

def test_streaming_matches_reference_random_ties_shuffled_and_blocks():
    rng = random.Random(20261230)
    for n in range(2, 9):
        for top_k in (0, 1, 4):
            for block_size in (1, 2, 5, 1000):
                candidates = _random_candidate_list(n, rng)
                pairs = [(c[1], c[2]) for c in candidates]
                n_pre = rng.randint(0, min(3, len(pairs)))
                preconnected = rng.sample(pairs, n_pre) if pairs else []
                expected_selected, expected_rescue = _reference_selector(
                    n, candidates, top_k, preconnected
                )

                selector = StreamingEdgeSelector(n, top_k, block_size)
                for cand in candidates:
                    selector.add(cand)
                got_selected, got_rescue = selector.finish(preconnected)

                assert got_selected == expected_selected
                assert got_rescue == expected_rescue


def test_ties_are_resolved_by_strict_u_v_priority_and_selected_sorted_by_uv():
    candidates = [
        _candidate(10, 0, 3),
        _candidate(10, 1, 2),
        _candidate(10, 0, 2),
        _candidate(10, 2, 3),
        _candidate(9, 0, 1),
        _candidate(10, 1, 3),
    ]
    rng = random.Random(7)
    for block_size in (1, 3, 100):
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        expected = _reference_selector(6, candidates, 1)
        selector = StreamingEdgeSelector(6, 1, block_size)
        for cand in shuffled:
            selector.add(cand)
        assert selector.finish() == expected
        # One best incident edge per endpoint, deterministic on ties.
        assert selector.finish()[0] == [c for c in expected[0]]


def test_sparse_disconnected_and_bridge_components_exact():
    n = 8
    # Components {0,1,2}, {3,4,5}, {6,7}, joined only by the low-priority
    # bridge 2-3.  This exercises disconnected rescue certificates.
    candidates = [
        _candidate(50, 0, 1),
        _candidate(40, 0, 2),
        _candidate(30, 1, 2),
        _candidate(45, 3, 4),
        _candidate(35, 4, 5),
        _candidate(25, 3, 5),
        _candidate(5, 2, 3),   # bridge
        _candidate(10, 6, 7),
    ]
    for top_k in (0, 1, 4):
        for block_size in (1, 2, 100):
            for preconnected in ((), [(0, 1)], [(1, 2), (4, 5)]):
                expected = _reference_selector(
                    n, candidates, top_k, preconnected
                )
                selector = StreamingEdgeSelector(n, top_k, block_size)
                for cand in reversed(candidates):
                    selector.add(cand)
                assert selector.finish(preconnected) == expected


def test_k_zero_hybrid_preconnected_tier12_pairs():
    n = 6
    preconnected = [(0, 1), (2, 3)]
    candidates = [
        _candidate(9, 0, 2),
        _candidate(8, 1, 3),
        _candidate(7, 2, 4),
        _candidate(6, 4, 5),
        _candidate(5, 3, 5),
        _candidate(4, 0, 5),
        _candidate(4, 1, 4),
    ]
    expected_selected, expected_rescue = _reference_selector(
        n, candidates, 0, preconnected
    )
    assert expected_selected == []
    for block_size in (1, 2, 3, 100):
        selector = StreamingEdgeSelector(n, 0, block_size)
        for cand in candidates:
            selector.add(cand)
        selected, rescue = selector.finish(preconnected)
        assert selected == []
        assert rescue == expected_rescue


def test_empty_stream_and_no_candidates():
    for top_k in (0, 1, 4):
        selector = StreamingEdgeSelector(4, top_k, 1)
        assert selector.finish() == ([], [])
        assert selector.retained_forest_count == 0
        assert selector.blocks_merged == 0


# ---------------------------------------------------------------------------
# Validation / state
# ---------------------------------------------------------------------------

def test_constructor_validates_integer_bounds():
    bad = [
        (0, 1, 1),
        (-1, 1, 1),
        (True, 1, 1),
        (1.5, 1, 1),
        ("4", 1, 1),
        (4, -1, 1),
        (4, True, 1),
        (4, 1.5, 1),
        (4, 1, 0),
        (4, 1, -3),
        (4, 1, True),
        (4, 1, 2.5),
    ]
    for n, top_k, block_size in bad:
        with pytest.raises(ValueError):
            StreamingEdgeSelector(n, top_k, block_size)

    # n=1 is valid, with no possible u < v < n candidate.
    selector = StreamingEdgeSelector(1, 0, 1)
    assert selector.finish() == ([], [])


def test_add_validates_candidate_layout_and_bounds():
    selector = StreamingEdgeSelector(4, 1, 2)
    invalid = [
        (1, 0, 1),
        (1, 0, 1, 0, 1, 0),
        (1, 0, 1, 0, 1, 0, 1.0),
        (1, True, 1, 0, 1, 0, 1),
        (-1, 0, 1, 0, 1, 0, 1),
        (1, 0, 0, 0, 1, 0, 1),
        (1, 2, 1, 0, 1, 0, 1),
        (1, 0, 4, 0, 1, 0, 1),
        "not-a-candidate",
    ]
    for cand in invalid:
        with pytest.raises(ValueError):
            selector.add(cand)

    selector.add(_candidate(3, 0, 1))
    selector.finish()
    with pytest.raises(RuntimeError):
        selector.add(_candidate(3, 1, 2))


def test_finish_validates_preconnected_pairs():
    selector = StreamingEdgeSelector(4, 0, 2)
    selector.add(_candidate(1, 0, 1))
    for pair in [(0, 0), (1, 0), (0, 4), (-1, 2), (0,), (0, 1, 2), "x"]:
        with pytest.raises(ValueError):
            selector.finish([pair])


# ---------------------------------------------------------------------------
# Bounded retention / diagnostics
# ---------------------------------------------------------------------------

def test_dense_small_bounded_forest_and_heap_retention():
    n = 16
    top_k = 4
    block_size = 4
    candidates = [
        _candidate((u * 7 + v * 3) % 11, u, v)
        for u, v in itertools.combinations(range(n), 2)
    ]
    selector = StreamingEdgeSelector(n, top_k, block_size)
    for cand in candidates:
        selector.add(cand)
        assert selector.retained_forest_count <= n - 1
        assert selector.diagnostics()["endpoint_heap_entries"] <= n * top_k

    selected, rescue = selector.finish()
    assert selector.candidates_added == len(candidates)
    assert selector.blocks_merged == (
        (len(candidates) + block_size - 1) // block_size
    )
    assert selector.retained_forest_count <= n - 1
    assert selector.max_retained_forest_count <= n - 1
    assert selector.last_merge_retained_count <= n - 1
    assert len(selected) + len(rescue) <= len(candidates)
    assert len(rescue) <= n - 1
    assert selector.diagnostics()["endpoint_heap_entries"] <= n * top_k


def test_generated_sparse_20k_frames_uses_bounded_retention():
    n = 20000
    top_k = 4
    block_size = 2048
    rng = random.Random(20261230)

    # Sparse generated stream: chain plus near-neighbour chords.  We do not
    # enumerate the 200M possible pairs of a 20k-frame graph.
    edges = []
    seen = set()
    for u in range(n - 1):
        v = u + 1
        seen.add((u, v))
        edges.append(_candidate(1000 - (u % 97), u, v))
    while len(edges) < n + 4000:
        u = rng.randrange(n - 1)
        v = min(n - 1, u + 1 + rng.randrange(1, 128))
        if u == v or (u, v) in seen:
            continue
        seen.add((u, v))
        edges.append(_candidate(1000 - ((u + v) % 89), u, v))

    selector = StreamingEdgeSelector(n, top_k, block_size)
    for cand in edges:
        selector.add(cand)
        assert selector.retained_forest_count <= n - 1

    selected, rescue = selector.finish()
    assert selector.candidates_added == len(edges)
    assert selector.retained_forest_count <= n - 1
    assert selector.max_retained_forest_count <= n - 1
    assert selector.blocks_merged == (
        (len(edges) + block_size - 1) // block_size
    )
    assert selector.diagnostics()["endpoint_heap_entries"] <= n * top_k
    assert len(selected) <= n * top_k
    assert len(rescue) <= n - 1
