"""ZM-550-M3D7L7 — isolated conservative estimate of retained graph storage.

This module is a pure planning helper.  It estimates only the retained graph
and packed-mask *payload* sub-budget of the two ZEGRID photometric solvers,
using the exact geometric counters of
:mod:`zemosaic.core.zegrid.photometric_geometry_bounds` (L6).  It is not wired
into either solver, provider, admission, guard or legacy path and it changes no
solver behaviour.

What is estimated
-----------------
The model deliberately separates *counts* (integers) from *byte terms* so a
caller can audit every contribution:

* ``packed_mask_bytes``: exact payload bytes of the resident
  :class:`zemosaic.core.zegrid.photometric_packed_mask.PackedPhotometricMask`
  rows for every frame.  A packed row is globally byte-aligned to column
  ``x0`` (little bit order), so its exact row width is
  ``ceil(((x0 % 8) + (x1 - x0)) / 8)`` bytes; for a byte-aligned bbox this is
  the familiar ``ceil(width / 8)``.  The payload is ``height * row_bytes`` per
  frame, summed over all frames.  Python/NumPy object headers are covered by
  the per-frame term, not here.
* ``frame_bytes = 8192 * n``: documented per-frame Python object overhead.
* ``edge_bytes = 4096 * (E + H + B + F + M)``: retained edge/heap/block/forest
  and failed-certification memo entry storage.

  * ``H`` is the top-k heap-slot bound:
    ``min(n * top_k, 2 * P)`` for ``global_graph`` and ``0`` for
    ``hybrid_two_pass``.  Each endpoint heap holds at most ``top_k`` entries,
    and each unique certified pair can occupy at most two endpoint slots.
  * ``E`` is the unique retained output-edge count upper bound:
    ``min(P, H + n - 1)`` for ``global_graph`` (selected union plus a rescue
    forest of at most ``n - 1`` edges), and
    ``min(P, I + A * (A - 1) // 2 + n - 1)`` for ``hybrid_two_pass`` where
    ``A = min(n, Z, I)`` is the unique-anchor upper bound.  Tier-1 certified
    hub attachments are at most ``I``, tier-2 may examine every pair of the
    ``A`` distinct anchors (all ``A * (A - 1) // 2`` pairs are possible even
    when their bboxes do not overlap), and tier-3 rescue is a forest of at
    most ``n - 1`` edges.
  * ``B = min(P, max(4096, n))`` is the streaming selector's incoming block
    (its production block size is ``max(4096, n)`` unique candidates).
  * ``F = min(P, n - 1)`` is the retained rescue forest edge bound.
  * ``M`` is ``4096`` for ``hybrid_two_pass`` only: the failed tier-1/tier-2
    certification memo is capped at 4096 entries and cleared when full.  It
    is intentionally *not* capped by ``P`` because a failed certification can
    happen for a pair that is not a positive-area bbox overlap (for example
    two tier-2 anchors in disjoint zones).
* ``zone_bytes = 256 * Z``: per-zone hybrid mesh dictionaries/list storage.
* ``incidence_bytes = 128 * I``: per-bbox-zone incidence storage.

``subtotal_bytes`` is the sum of those five byte terms:
``packed_mask_bytes + 8192*n + 4096*(E+H+B+F+M) + 256*Z + 128*I``.

Rationale and hard limits
-------------------------
* These are **storage counts**, not work bounds.  ``P`` and ``I`` are geometric
  preflight counters: they bound unique certifiable overlaps and geometric
  zone memberships, not the number of pairs/zones actually examined (hybrid
  tier 2 may examine every pair of distinct anchors; zone election examines
  supported-frame/zone pairs).  No latency or throughput can be inferred.
* This is **not total RSS and not a full admission estimate**.  It excludes
  sparse LU fill and numeric factorization, source decode/reprojection workspaces,
  covariance matrices/workers, provider caches, image buffers, I/O, Python
  allocator fragmentation and any auxiliary preflight cost.  Those remain
  separate accounting terms.
* It is a conservative planning model only and must never be used to reduce
  or bypass current memory guards.  No observation here qualifies real FITS,
  holdout, high-RAM or Windows runs.
* The implementation uses Python ``int`` arithmetic throughout, accepts Python
  and NumPy integers (rejecting ``bool``), rejects malformed inputs rather than
  falling back, and performs no allocation proportional to the number of pairs
  or zones (L6 counters are used for the geometry).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from zemosaic.core.zegrid.photometric_geometry_bounds import (
    count_bbox_overlaps,
    count_zone_memberships,
)

__all__ = [
    "RetainedGraphBudget",
    "estimate_retained_graph",
]

# Documented conservative byte factors (mirroring the existing admission
# vocabulary while remaining isolated from it).
_FRAME_OVERHEAD_BYTES = 8192
_EDGE_TERM_BYTES = 4096
_ZONE_BYTES = 256
_INCIDENCE_BYTES = 128
_FAILED_TIER_MEMO_ENTRIES = 4096
_MIN_BLOCK_EDGES = 4096

_STRATEGIES = ("global_graph", "hybrid_two_pass")


@dataclass(frozen=True)
class RetainedGraphBudget:
    """Frozen named counts and byte terms for the retained graph sub-budget.

    The fields are the explicit counts (``n_frames``, ``overlap_pairs``,
    ``zone_count``, ``zone_incidences``, ``heap_slots``,
    ``anchor_count_upper``, ``retained_edges``, ``block_edges``,
    ``forest_edges``, ``failed_tier_memo_entries``) and the five byte terms
    (``packed_mask_bytes``, ``frame_bytes``, ``edge_bytes``, ``zone_bytes``,
    ``incidence_bytes``).  ``subtotal_bytes`` is the sum of the byte terms.
    """

    strategy: str
    n_frames: int
    overlap_pairs: int
    zone_count: int
    zone_incidences: int
    anchor_count_upper: int
    heap_slots: int
    retained_edges: int
    block_edges: int
    forest_edges: int
    failed_tier_memo_entries: int
    packed_mask_bytes: int
    frame_bytes: int
    edge_bytes: int
    zone_bytes: int
    incidence_bytes: int
    top_k: int = 0

    @property
    def subtotal_bytes(self) -> int:
        """Conservative retained-graph planning subtotal (see module docstring)."""
        return (
            self.packed_mask_bytes
            + self.frame_bytes
            + self.edge_bytes
            + self.zone_bytes
            + self.incidence_bytes
        )

    # Explicit short aliases make audit formulas easy to read in callers/tests
    # without changing the canonical frozen fields above.
    @property
    def n(self) -> int:
        return self.n_frames

    @property
    def P(self) -> int:
        return self.overlap_pairs

    @property
    def Z(self) -> int:
        return self.zone_count

    @property
    def I(self) -> int:
        return self.zone_incidences

    @property
    def A(self) -> int:
        return self.anchor_count_upper

    @property
    def H(self) -> int:
        return self.heap_slots

    @property
    def E(self) -> int:
        return self.retained_edges

    @property
    def B(self) -> int:
        return self.block_edges

    @property
    def F(self) -> int:
        return self.forest_edges

    @property
    def M(self) -> int:
        return self.failed_tier_memo_entries

    @property
    def overlap_pairs_count(self) -> int:
        return self.overlap_pairs

    @property
    def pair_count(self) -> int:
        return self.overlap_pairs

    @property
    def zones(self) -> int:
        return self.zone_count

    @property
    def incidences(self) -> int:
        return self.zone_incidences

    @property
    def heap_slot_count(self) -> int:
        return self.heap_slots

    @property
    def anchor_upper_bound(self) -> int:
        return self.anchor_count_upper

    @property
    def retained_edge_count(self) -> int:
        return self.retained_edges

    @property
    def block_edge_count(self) -> int:
        return self.block_edges

    @property
    def forest_edge_count(self) -> int:
        return self.forest_edges

    @property
    def failed_tier_memo_count(self) -> int:
        return self.failed_tier_memo_entries

    @property
    def packed_bytes(self) -> int:
        return self.packed_mask_bytes

    @property
    def per_frame_bytes(self) -> int:
        return self.frame_bytes

    @property
    def frame_term_bytes(self) -> int:
        return self.frame_bytes

    @property
    def edge_term_bytes(self) -> int:
        return self.edge_bytes

    @property
    def zone_term_bytes(self) -> int:
        return self.zone_bytes

    @property
    def incidence_term_bytes(self) -> int:
        return self.incidence_bytes

    @property
    def total_bytes(self) -> int:
        return self.subtotal_bytes


def _validate_top_k(value: Any) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
    ):
        raise ValueError(f"top_k must be a positive integral int, got {value!r}")
    value = int(value)
    if value < 1:
        raise ValueError(f"top_k must be a positive integral int, got {value!r}")
    return value


def _sequence_length(bboxes: Any) -> int:
    """Validate only the concrete container shape; L6 validates every bbox."""
    if isinstance(bboxes, (str, bytes, bytearray, dict)):
        raise ValueError("bboxes must be a non-empty sequence of 4-int bboxes")
    if isinstance(bboxes, np.ndarray):
        if bboxes.ndim != 2 or bboxes.shape[1] != 4:
            raise ValueError(
                "bboxes must be a non-empty sequence of 4-int bboxes, got "
                f"array shape {bboxes.shape!r}"
            )
        return int(bboxes.shape[0])
    if isinstance(bboxes, (list, tuple)):
        return len(bboxes)
    raise ValueError(
        "bboxes must be a non-empty sequence of 4-int bboxes "
        f"(list, tuple or ndarray), got {type(bboxes).__name__}"
    )


def _normalized_boxes(bboxes: Any) -> list[tuple[int, int, int, int]]:
    """Convert already L6-validated bboxes to plain Python-int tuples."""
    boxes: list[tuple[int, int, int, int]] = []
    for bbox in bboxes:
        if isinstance(bbox, np.ndarray):
            values = bbox.tolist()
        else:
            values = bbox
        y0, y1, x0, x1 = (int(v) for v in values)
        boxes.append((y0, y1, x0, x1))
    return boxes


def _packed_mask_payload_bytes(
    boxes: list[tuple[int, int, int, int]],
) -> int:
    """Exact packed-mask row payload bytes, including global x byte alignment."""
    total = 0
    for y0, y1, x0, x1 in boxes:
        height = y1 - y0
        width = x1 - x0
        prefix = x0 % 8
        row_bytes = (prefix + width + 7) // 8
        total += height * row_bytes
    return int(total)


def estimate_retained_graph(
    bboxes: Any,
    *,
    strategy: str,
    top_k: int = 6,
    sky_origin_yx: Any = None,
    sky_shape_hw: Any = None,
    zone_step_px: Any = 48,
    zone_pad_px: Any = 16,
) -> RetainedGraphBudget:
    """Estimate the retained graph/mask-payload sub-budget for a solver plan.

    Parameters
    ----------
    bboxes:
        Non-empty concrete sequence (list/tuple/2-D NumPy array) of half-open
        integer canvas bboxes ``(y0, y1, x0, x1)``.  Coordinates may be Python
        or NumPy integers (``bool`` and floats are rejected).  Validation is
        delegated to :func:`count_bbox_overlaps`, which also returns ``P``.
    strategy:
        ``"global_graph"`` (D2) or ``"hybrid_two_pass"`` (D2 bis A).
    top_k:
        Positive integral top-k for ``global_graph`` (required by that
        strategy); ignored by ``hybrid_two_pass`` because its tier-3 selector
        uses ``top_k=0``.
    sky_origin_yx, sky_shape_hw:
        Mandatory explicit sky origin and strictly positive shape for
        ``hybrid_two_pass``.  Both are validated by
        :func:`count_zone_memberships`.
    zone_step_px, zone_pad_px:
        Positive step and non-negative pad for the hybrid zone mesh, validated
        by :func:`count_zone_memberships`.

    Returns
    -------
    RetainedGraphBudget
        Frozen budget with explicit counts, byte terms and
        ``subtotal_bytes``.

    Notes
    -----
    This is a conservative planning model for retained storage, not a work,
    latency, total-RSS or full-admission estimate.  No allocation scaling with
    the number of pairs or zones is made.
    """
    if not isinstance(strategy, str) or strategy not in _STRATEGIES:
        raise ValueError(
            f"strategy must be one of {_STRATEGIES}, got {strategy!r}"
        )

    n = _sequence_length(bboxes)
    if n < 1:
        raise ValueError("bboxes must be non-empty")

    # L6 validation + exact geometric count of positive-area distinct pairs.
    overlap_pairs = count_bbox_overlaps(bboxes)
    boxes = _normalized_boxes(bboxes)

    if strategy == "global_graph":
        top_k_value = _validate_top_k(top_k)
        zone_count = 0
        zone_incidences = 0
        anchor_count_upper = 0
        heap_slots = min(n * top_k_value, 2 * overlap_pairs)
        retained_edges = min(
            overlap_pairs, heap_slots + (n - 1)
        )
        failed_tier_memo_entries = 0
    else:
        if sky_origin_yx is None or sky_shape_hw is None:
            raise ValueError(
                "sky_origin_yx and sky_shape_hw are mandatory for "
                "hybrid_two_pass"
            )
        zone_count, zone_incidences = count_zone_memberships(
            bboxes,
            sky_origin_yx=sky_origin_yx,
            sky_shape_hw=sky_shape_hw,
            zone_step_px=zone_step_px,
            zone_pad_px=zone_pad_px,
        )
        zone_count = int(zone_count)
        zone_incidences = int(zone_incidences)
        anchor_count_upper = min(n, zone_count, zone_incidences)
        heap_slots = 0
        retained_edges = min(
            overlap_pairs,
            zone_incidences
            + anchor_count_upper * (anchor_count_upper - 1) // 2
            + (n - 1),
        )
        failed_tier_memo_entries = _FAILED_TIER_MEMO_ENTRIES
        # top_k is not part of the hybrid contract; keep a plain int in the
        # frozen record but do not silently validate/use an unused value.
        top_k_value = 0

    block_edges = min(overlap_pairs, max(_MIN_BLOCK_EDGES, n))
    forest_edges = min(overlap_pairs, n - 1)

    packed_mask_bytes = _packed_mask_payload_bytes(boxes)
    frame_bytes = _FRAME_OVERHEAD_BYTES * n
    edge_bytes = _EDGE_TERM_BYTES * (
        retained_edges
        + heap_slots
        + block_edges
        + forest_edges
        + failed_tier_memo_entries
    )
    zone_bytes = _ZONE_BYTES * zone_count
    incidence_bytes = _INCIDENCE_BYTES * zone_incidences

    return RetainedGraphBudget(
        strategy=strategy,
        n_frames=int(n),
        overlap_pairs=int(overlap_pairs),
        zone_count=int(zone_count),
        zone_incidences=int(zone_incidences),
        anchor_count_upper=int(anchor_count_upper),
        heap_slots=int(heap_slots),
        retained_edges=int(retained_edges),
        block_edges=int(block_edges),
        forest_edges=int(forest_edges),
        failed_tier_memo_entries=int(failed_tier_memo_entries),
        packed_mask_bytes=int(packed_mask_bytes),
        frame_bytes=int(frame_bytes),
        edge_bytes=int(edge_bytes),
        zone_bytes=int(zone_bytes),
        incidence_bytes=int(incidence_bytes),
        top_k=int(top_k_value),
    )
