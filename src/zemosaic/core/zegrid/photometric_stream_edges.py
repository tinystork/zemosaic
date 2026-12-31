"""Streaming edge selection for the ZEGRID photometric graph.

This module is a pure-Python, memory-bounded companion for the edge selection
phase of :mod:`zemosaic.core.zegrid.photometric_graph_solver` and the tier-3
rescue phase of :mod:`zemosaic.core.zegrid.photometric_hybrid_solver`.

The historical implementation materialised every certified candidate edge
before selecting the best ``top_k`` incident edges per frame and before running
the union-find rescue scan.  ``StreamingEdgeSelector`` consumes a unique stream
of certified candidates instead, while producing exactly the same full
7-tuple candidate lists ``(n_common, u, v, iy0, iy1, ix0, ix1)``.

Algorithm
---------
Top-k selection
    For every endpoint ``u`` and ``v`` separately, retain the best ``top_k``
    incident candidates using the strict total priority
    ``(-n_common, u, v)``.  A candidate is selected when it survives in either
    endpoint's per-endpoint top-k set.  The selected union is emitted sorted by
    the pair ``(u, v)``.  Setting ``top_k == 0`` disables selected edges, which
    matches the hybrid solver's use of only tier-1/tier-2 preconnected pairs
    plus tier-3 rescue candidates.

Rescue certificate
    The rescue phase of the historical solver sorts every remaining candidate
    by the same priority and applies Kruskal over the graph whose components
    were already united by the selected edges (plus optional ``preconnected``
    tier-1/tier-2 pairs).  Instead of retaining all candidates, the selector
    maintains a maximum spanning forest certificate for the rescues seen so
    far.  For each incoming block, the previous forest and the bounded block
    are merged by deterministic Kruskal under the same priority and only the
    accepted forest edges (at most ``n - 1``) are retained.  Any discarded edge
    had both endpoints connected by an earlier, strictly higher-priority path
    at the moment of discarding; adding later edges can never remove that
    connectivity, so the discarded edge can never be accepted by rescue
    Kruskal.  This proves the retained forest preserves the rescue result.

    A final deterministic Kruskal over the retained forest, after uniting the
    selected edges and ``preconnected`` pairs, emits the accepted rescue edges
    in priority order.  Selected and preconnected edges are already united, so
    they are never emitted as rescue edges.

Complexity
----------
Resident state is ``O(n * (top_k + 1) + block_size)``: two bounded heaps per
vertex (at most ``top_k`` entries each), one forest of at most ``n - 1`` edges,
and one incoming block of at most ``block_size`` edges.  No global all-pairs
collection or global ``seen`` set is kept.  The implementation expects the
caller to provide unique candidate pairs, as the production drivers do.

Diagnostics
-----------
``retained_forest_count``, ``max_retained_forest_count``,
``last_merge_retained_count``, ``blocks_merged``, ``candidates_added`` and
``diagnostics()`` expose the retained-edge counts without changing results.
"""

from __future__ import annotations

import heapq
import operator
from typing import Any

__all__ = ["StreamingEdgeSelector"]


_CANDIDATE_FIELDS = 7


def _require_int(value: Any, name: str) -> int:
    """Return ``value`` as a plain int or raise ``ValueError``.

    ``bool`` is rejected even though it is an ``int`` subclass.  Integers from
    other Python implementations (for example numpy integers) are accepted
    through ``__index__`` so callers do not need to cast.
    """

    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int, got {value!r}")
    try:
        return int(operator.index(value))
    except TypeError:
        raise ValueError(f"{name} must be an int, got {value!r}") from None


def _priority(cand: tuple[int, ...]) -> tuple[int, int, int]:
    """Strict priority key: smaller is better (higher priority)."""

    return (-cand[0], cand[1], cand[2])


def _heap_key(cand: tuple[int, ...]) -> tuple[int, int, int]:
    """Negated priority key so a min-heap root is the worst retained edge."""

    return (cand[0], -cand[1], -cand[2])


class _UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, a: int) -> int:
        parent = self.parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


class StreamingEdgeSelector:
    """Bounded-memory top-k and rescue edge selector.

    Parameters
    ----------
    n:
        Number of frames/vertices, ``n >= 1``.
    top_k:
        Number of best incident candidates retained per endpoint, ``>= 0``.
        ``0`` disables selected edges (hybrid tier-3 mode).
    block_size:
        Maximum number of incoming candidate edges merged into the rescue
        forest at once, ``>= 1``.
    """

    def __init__(self, n: int, top_k: int = 4, block_size: int = 4096) -> None:
        n_int = _require_int(n, "n")
        if n_int < 1:
            raise ValueError(f"n must be >= 1, got {n!r}")
        k_int = _require_int(top_k, "top_k")
        if k_int < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k!r}")
        block_int = _require_int(block_size, "block_size")
        if block_int < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}")

        self.n = n_int
        self.top_k = k_int
        self.block_size = block_int

        # One bounded min-heap (of negated priorities) per endpoint.
        self._heaps: list[list[tuple[tuple[int, int, int], tuple[int, ...]]]] = [
            [] for _ in range(n_int)
        ]
        self._forest: list[tuple[int, ...]] = []
        self._block: list[tuple[int, ...]] = []
        self._finished = False

        self.candidates_added = 0
        self.blocks_merged = 0
        self._last_merge_retained_count = 0
        self._max_retained_forest_count = 0

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    @property
    def retained_forest_count(self) -> int:
        """Current number of edges retained in the rescue forest."""

        return len(self._forest)

    @property
    def last_merge_retained_count(self) -> int:
        """Number of forest edges retained by the most recent block merge."""

        return self._last_merge_retained_count

    @property
    def max_retained_forest_count(self) -> int:
        """Peak number of edges retained in the rescue forest."""

        return self._max_retained_forest_count

    def diagnostics(self) -> dict[str, int]:
        """Return explicit bounded-retention counters."""

        return {
            "candidates_added": self.candidates_added,
            "blocks_merged": self.blocks_merged,
            "retained_forest_count": len(self._forest),
            "last_merge_retained_count": self._last_merge_retained_count,
            "max_retained_forest_count": self._max_retained_forest_count,
            "endpoint_heap_entries": sum(len(h) for h in self._heaps),
        }

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------
    def _normalize_candidate(self, cand: Any) -> tuple[int, ...]:
        try:
            vals = tuple(cand)
        except TypeError:
            raise ValueError(
                f"candidate must be a 7-int sequence, got {cand!r}"
            ) from None
        if len(vals) != _CANDIDATE_FIELDS:
            raise ValueError(
                f"candidate must have {_CANDIDATE_FIELDS} ints, got {cand!r}"
            )
        out = tuple(
            _require_int(value, f"candidate[{idx}]")
            for idx, value in enumerate(vals)
        )
        n_common, u, v, iy0, iy1, ix0, ix1 = out
        if n_common < 0:
            raise ValueError(
                f"candidate n_common must be >= 0, got {n_common!r}"
            )
        if not (0 <= u < v < self.n):
            raise ValueError(
                "candidate endpoints must satisfy 0 <= u < v < n, "
                f"got u={u!r}, v={v!r}, n={self.n}"
            )
        return out

    def _normalize_pair(self, pair: Any) -> tuple[int, int]:
        try:
            vals = tuple(pair)
        except TypeError:
            raise ValueError(
                f"preconnected pair must be a 2-int sequence, got {pair!r}"
            ) from None
        if len(vals) != 2:
            raise ValueError(
                f"preconnected pair must have 2 ints, got {pair!r}"
            )
        u = _require_int(vals[0], "preconnected[u]")
        v = _require_int(vals[1], "preconnected[v]")
        if not (0 <= u < v < self.n):
            raise ValueError(
                "preconnected pair must satisfy 0 <= u < v < n, "
                f"got u={u!r}, v={v!r}, n={self.n}"
            )
        return u, v

    # ------------------------------------------------------------------
    # Streaming input
    # ------------------------------------------------------------------
    def add(self, cand: Any) -> None:
        """Consume one certified candidate edge."""

        if self._finished:
            raise RuntimeError("add() called after finish()")
        c = self._normalize_candidate(cand)
        self.candidates_added += 1

        if self.top_k > 0:
            key = _heap_key(c)
            for endpoint in (c[1], c[2]):
                heap = self._heaps[endpoint]
                entry = (key, c)
                if len(heap) < self.top_k:
                    heapq.heappush(heap, entry)
                elif key > heap[0][0]:
                    # The root is the worst retained candidate.  A strictly
                    # larger negated key means the incoming edge has strictly
                    # better priority (-n_common, u, v).
                    heapq.heapreplace(heap, entry)

        self._block.append(c)
        if len(self._block) >= self.block_size:
            self._merge_block()

    def _merge_block(self) -> None:
        """Merge current forest with the incoming block, retaining an MSF."""

        if not self._block:
            return
        edges = self._forest + self._block
        self._block.clear()
        edges.sort(key=_priority)

        uf = _UnionFind(self.n)
        kept: list[tuple[int, ...]] = []
        for cand in edges:
            if uf.union(cand[1], cand[2]):
                kept.append(cand)
                if len(kept) == self.n - 1:
                    # A forest cannot retain more than n - 1 edges.  All later
                    # edges in this sorted merge are cycle-closed.
                    break

        self._forest = kept
        self.blocks_merged += 1
        self._last_merge_retained_count = len(kept)
        if len(kept) > self._max_retained_forest_count:
            self._max_retained_forest_count = len(kept)

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------
    def _selected_edges(self) -> list[tuple[int, ...]]:
        by_pair: dict[tuple[int, int], tuple[int, ...]] = {}
        for heap in self._heaps:
            for _key, cand in heap:
                pair = (cand[1], cand[2])
                prev = by_pair.get(pair)
                if prev is None or _priority(cand) < _priority(prev):
                    by_pair[pair] = cand
        return [by_pair[pair] for pair in sorted(by_pair)]

    def finish(
        self, preconnected: Any = ()
    ) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
        """Finalize selection/rescue and return ``(selected, rescue)``.

        ``preconnected`` is an iterable of ``(u, v)`` tier-1/tier-2 pairs that
        are already connected before rescue Kruskal runs.  It is consumed once
        and never materialized by the selector.
        """

        if self._block:
            self._merge_block()
        self._finished = True

        selected = self._selected_edges()

        uf = _UnionFind(self.n)
        for cand in selected:
            uf.union(cand[1], cand[2])
        for pair in preconnected:
            u, v = self._normalize_pair(pair)
            uf.union(u, v)

        rescue: list[tuple[int, ...]] = []
        for cand in sorted(self._forest, key=_priority):
            if uf.union(cand[1], cand[2]):
                rescue.append(cand)

        return selected, rescue
