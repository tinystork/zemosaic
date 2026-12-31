"""ZM-550-M3D7L9 — isolated serial photometric planning budget.

This module is a pure planning helper.  It combines the retained-graph
sub-budget of :mod:`zemosaic.core.zegrid.photometric_retained_budget` (L7)
with explicit transient planning allowances for a single serial photometric
solve.  It is not wired into either solver, the provider, admission, guards or
the legacy path, and it changes no solver behaviour.

Model
-----
``estimate_serial_budget`` returns a frozen :class:`SerialPhotometricBudget`
whose ``total_bytes`` is::

    retained.subtotal_bytes
    + source_decode_bytes      # 64  * max(source area)   (one decoded plane)
    + reprojection_bytes       # 512 * max(bbox area)     (one bbox pair crop)
    + cache_bytes              # caller-supplied bounded LRU cache
    + preflight_scratch_bytes  # 2048 * n                 (L6 linear sweep)
    + sparse_assembly_bytes    # 512 * E + 2048 * n       (numeric assembly/residuals)
    + factorization_bytes      # 32 * f * (f + 1)         (logical L+U slots)
    + covariance_bytes         # 24 * min(f, 512)**2
                               #   + (4 * 8 * 32 * f if f > 512 else 0)

where ``n`` is the frame count, ``E`` is the L7 retained-edge bound and
``f = min(n - 1, E)`` bounds the free order of any connected component (k
nodes need at least k - 1 retained edges).  All terms are Python ``int``
arithmetic.

What this is and is not
-----------------------
This is a **planning model only**.  It is not a measured RSS prediction, not
an admission authorization and not a universal memory bound.  No term is
capped or reduced to fit a RAM budget, and this module never reads, decodes,
allocates or materializes images, sky zones, pairs or sparse/dense matrices.

Documented assumptions and limits
---------------------------------
* **Per-channel LU lifetime (L8).**  The solvers release the single-channel
  ``splu`` factor before the next channel starts; the factorization allowance
  is therefore for one channel at a time, not 3x.  The LU factor (L and U
  together) is allowed at most ``f * (f + 1)`` logical triangular slots, and
  each slot is charged 32 bytes for values, indices and workspace.  This is a
  planning allowance, not a proven SuperLU RSS bound.
* **Worst-case factorization is still quadratic.**  Sparse LU fill is not
  limited by the original edge count ``E``: a connected graph with only O(n)
  retained edges can produce O(n**2) factor entries.  The model deliberately
  charges the quadratic allowance even though typical fill is smaller.
* **Transient sums.**  All transient terms are summed even though some may not
  coexist in time (for example decode and factorization).  This is
  intentionally conservative.
* **No worker costs.**  Only the serial path is modeled; pair-pool workers,
  IPC copies and worker interpreter overhead are excluded.
* **Allocator and native caveats.**  Python allocator fragmentation, NumPy
  temporaries, SciPy/SuperLU internal workspaces, I/O buffers, OS page cache
  and any native-library overhead are not modeled.  Actual RSS can exceed this
  planning total.
* **Geometry only.**  The retained graph, zones, overlaps and incidence counts
  come from the L6/L7 pure geometry counters without pair, zone or matrix
  materialization.  Inputs are validated strictly (Python or NumPy integers,
  no bool/float coercion) and ``solver_kwargs`` is never mutated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from zemosaic.core.zegrid.photometric_retained_budget import (
    RetainedGraphBudget,
    estimate_retained_graph,
)

__all__ = [
    "SerialPhotometricBudget",
    "estimate_serial_budget",
]

_STRATEGIES = ("global_graph", "hybrid_two_pass")

# Conservative planning byte factors (documented in the module docstring).
_DECODE_BYTES_PER_SOURCE_PX = 64
_REPROJECT_BYTES_PER_BBOX_PX = 512
_PREFLIGHT_BYTES_PER_FRAME = 2048
_SPARSE_ASSEMBLY_BYTES_PER_EDGE = 512
_SPARSE_ASSEMBLY_BYTES_PER_FRAME = 2048
_FACTORIZATION_BYTES_PER_SLOT = 32
_DENSE_COVARIANCE_BYTES_PER_ENTRY = 24
_DENSE_COVARIANCE_FREE_LIMIT = 512
_STOCHASTIC_COVARIANCE_BYTES_PER_FREE = 4 * 8 * 32

# Hybrid solver defaults (keep in sync with photometric_hybrid_solver).
_DEFAULT_ZONE_STEP_PX = 48
_DEFAULT_ZONE_PAD_PX = 16
_MIN_ZONE_STEP_PX = 16
_DEFAULT_TOP_K = 6


@dataclass(frozen=True)
class SerialPhotometricBudget:
    """Frozen serial planning budget with explicit byte terms.

    ``retained`` is the L7 retained-graph sub-budget.  ``free_order`` is
    ``min(n - 1, E)``, a bound on the free order of any connected component.
    The remaining fields are the explicit byte allowances defined in the
    module docstring; ``total_bytes`` sums them with ``retained.subtotal_bytes``.
    """

    retained: RetainedGraphBudget
    free_order: int
    source_decode_bytes: int
    reprojection_bytes: int
    cache_bytes: int
    preflight_scratch_bytes: int
    sparse_assembly_bytes: int
    factorization_bytes: int
    covariance_bytes: int

    @property
    def total_bytes(self) -> int:
        """Conservative serial planning total (not a measured RSS bound)."""
        return (
            self.retained.subtotal_bytes
            + self.source_decode_bytes
            + self.reprojection_bytes
            + self.cache_bytes
            + self.preflight_scratch_bytes
            + self.sparse_assembly_bytes
            + self.factorization_bytes
            + self.covariance_bytes
        )


def _is_plain_int(value: Any) -> bool:
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, np.integer))
    )


def _validate_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if not _is_plain_int(value):
        raise ValueError(f"{name} must be a plain integer, got {value!r}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result!r}")
    return result


def _validate_bboxes(bboxes: Any) -> list[tuple[int, int, int, int]]:
    """Validate concrete non-empty bboxes and return Python-int tuples."""
    if isinstance(bboxes, (str, bytes, bytearray, dict)):
        raise ValueError("bboxes must be a non-empty sequence of 4-int bboxes")
    if isinstance(bboxes, np.ndarray):
        if bboxes.ndim != 2 or bboxes.shape[1] != 4:
            raise ValueError(
                "bboxes must be a non-empty sequence of 4-int bboxes, got "
                f"array shape {bboxes.shape!r}"
            )
        if bboxes.shape[0] < 1:
            raise ValueError("bboxes must be non-empty")
        raw: Any = bboxes
    elif isinstance(bboxes, (list, tuple)):
        if len(bboxes) < 1:
            raise ValueError("bboxes must be non-empty")
        raw = bboxes
    else:
        raise ValueError(
            "bboxes must be a non-empty concrete sequence of 4-int bboxes "
            f"(list, tuple or ndarray), got {type(bboxes).__name__}"
        )

    boxes: list[tuple[int, int, int, int]] = []
    for index, bbox in enumerate(raw):
        if isinstance(bbox, np.ndarray):
            if bbox.ndim != 1 or bbox.shape[0] != 4:
                raise ValueError(
                    f"bbox[{index}] must be a 4-element sequence, got shape "
                    f"{bbox.shape!r}"
                )
            values = bbox.tolist()
        elif isinstance(bbox, (tuple, list)) and len(bbox) == 4:
            values = bbox
        else:
            raise ValueError(
                f"bbox[{index}] must be a 4-element (y0, y1, x0, x1) sequence, "
                f"got {bbox!r}"
            )
        for value in values:
            if not _is_plain_int(value):
                raise ValueError(
                    f"bbox[{index}] coordinates must be plain integers, got "
                    f"{bbox!r}"
                )
        y0, y1, x0, x1 = (int(value) for value in values)
        if y1 <= y0 or x1 <= x0:
            raise ValueError(
                f"bbox[{index}] must satisfy y1 > y0 and x1 > x0, got {bbox!r}"
            )
        boxes.append((y0, y1, x0, x1))
    return boxes


def _validate_source_shapes(
    source_shapes_hw: Any, n: int
) -> list[tuple[int, int]]:
    """Validate strictly positive integer (H, W) source shapes of length n."""
    if isinstance(source_shapes_hw, (str, bytes, bytearray, dict)):
        raise ValueError(
            "source_shapes_hw must be a sequence of positive integer pairs"
        )
    if isinstance(source_shapes_hw, np.ndarray):
        if source_shapes_hw.ndim != 2 or source_shapes_hw.shape[1] != 2:
            raise ValueError(
                "source_shapes_hw must be a sequence of positive integer "
                f"pairs, got array shape {source_shapes_hw.shape!r}"
            )
        raw: Any = source_shapes_hw
    elif isinstance(source_shapes_hw, (list, tuple)):
        raw = source_shapes_hw
    else:
        raise ValueError(
            "source_shapes_hw must be a concrete sequence of positive integer "
            f"pairs (list, tuple or ndarray), got "
            f"{type(source_shapes_hw).__name__}"
        )
    if len(raw) != n:
        raise ValueError(
            f"source_shapes_hw must have {n} entries, got {len(raw)}"
        )

    shapes: list[tuple[int, int]] = []
    for index, shape in enumerate(raw):
        if isinstance(shape, np.ndarray):
            if shape.ndim != 1 or shape.shape[0] != 2:
                raise ValueError(
                    f"source_shapes_hw[{index}] must be a 2-tuple of ints, "
                    f"got shape {shape.shape!r}"
                )
            values = shape.tolist()
        elif isinstance(shape, (tuple, list)) and len(shape) == 2:
            values = shape
        else:
            raise ValueError(
                f"source_shapes_hw[{index}] must be a 2-tuple of positive "
                f"ints, got {shape!r}"
            )
        for value in values:
            if not _is_plain_int(value):
                raise ValueError(
                    f"source_shapes_hw[{index}] must contain plain integers, "
                    f"got {shape!r}"
                )
        height, width = (int(value) for value in values)
        if height <= 0 or width <= 0:
            raise ValueError(
                f"source_shapes_hw[{index}] must be positive, got {shape!r}"
            )
        shapes.append((height, width))
    return shapes


def _validate_pair(value: Any, name: str, *, positive: bool) -> tuple[int, int]:
    """Validate a 2-tuple of plain integers (bool/float rejected)."""
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape[0] != 2:
            raise ValueError(f"{name} must be a 2-tuple of ints, got {value!r}")
        raw = value.tolist()
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        raw = value
    else:
        raise ValueError(f"{name} must be a 2-tuple of ints, got {value!r}")
    for item in raw:
        if not _is_plain_int(item):
            raise ValueError(f"{name} must be a 2-tuple of ints, got {value!r}")
    first, second = int(raw[0]), int(raw[1])
    if positive and (first <= 0 or second <= 0):
        raise ValueError(
            f"{name} must be two positive ints, got {value!r}"
        )
    return first, second


def _validate_hybrid_mesh(solver_kwargs: Mapping[str, Any]) -> tuple[int, int]:
    zone_step_px = _validate_int(
        solver_kwargs.get("zone_step_px", _DEFAULT_ZONE_STEP_PX),
        "zone_step_px",
        minimum=_MIN_ZONE_STEP_PX,
    )
    zone_pad_px = _validate_int(
        solver_kwargs.get("zone_pad_px", _DEFAULT_ZONE_PAD_PX),
        "zone_pad_px",
        minimum=0,
    )
    return zone_step_px, zone_pad_px


def _effective_hybrid_domain(
    boxes: list[tuple[int, int, int, int]],
    solver_kwargs: Mapping[str, Any],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Effective origin/shape exactly as photometric_hybrid_solver.py."""
    origin_value = solver_kwargs.get("sky_origin_yx")
    if origin_value is None:
        oy0 = min(box[0] for box in boxes)
        ox0 = min(box[2] for box in boxes)
    else:
        oy0, ox0 = _validate_pair(
            origin_value, "sky_origin_yx", positive=False
        )
        for y0, _y1, x0, _x1 in boxes:
            if y0 < oy0 or x0 < ox0:
                raise ValueError(
                    f"bbox {(y0, _y1, x0, _x1)!r} lies outside sky origin "
                    f"({oy0}, {ox0})"
                )

    shape_value = solver_kwargs.get("sky_shape_hw")
    if shape_value is None:
        height = max(box[1] for box in boxes) - oy0
        width = max(box[3] for box in boxes) - ox0
    else:
        height, width = _validate_pair(
            shape_value, "sky_shape_hw", positive=True
        )
        for y0, y1, x0, x1 in boxes:
            if y1 > oy0 + height or x1 > ox0 + width:
                raise ValueError(
                    f"bbox {(y0, y1, x0, x1)!r} exceeds sky extent "
                    f"({height}, {width}) at origin ({oy0}, {ox0})"
                )
    if height <= 0 or width <= 0:
        raise ValueError(
            f"effective sky shape must be positive, got ({height}, {width})"
        )
    return (oy0, ox0), (height, width)


def estimate_serial_budget(
    bboxes: Any,
    source_shapes_hw: Any,
    cache_bytes: Any,
    *,
    strategy: str,
    solver_kwargs: Mapping[str, Any],
) -> SerialPhotometricBudget:
    """Estimate the frozen serial photometric planning budget.

    Parameters
    ----------
    bboxes:
        Concrete non-empty sequence (list, tuple or 2-D NumPy array) of
        half-open integer canvas bboxes ``(y0, y1, x0, x1)``.
    source_shapes_hw:
        Sequence of ``n`` positive integer ``(H, W)`` source shapes, same
        length and order as ``bboxes``.
    cache_bytes:
        Non-negative integer byte budget of the optional read cache (``0``
        disables it).
    strategy:
        ``"global_graph"`` (D2) or ``"hybrid_two_pass"`` (D2 bis A).
    solver_kwargs:
        Mapping of solver keyword arguments.  Only strategy-relevant keys are
        read (``top_k`` for ``global_graph``; ``zone_step_px``,
        ``zone_pad_px``, ``sky_origin_yx`` and ``sky_shape_hw`` for
        ``hybrid_two_pass``); unrelated keys are ignored and the mapping is
        never mutated.

    Returns
    -------
    SerialPhotometricBudget
        Frozen planning budget.  ``total_bytes`` is a planning model, not a
        measured RSS bound, not an admission authorization and not a universal
        guarantee.
    """
    boxes = _validate_bboxes(bboxes)
    n = len(boxes)

    if not isinstance(strategy, str) or strategy not in _STRATEGIES:
        raise ValueError(
            f"strategy must be one of {_STRATEGIES}, got {strategy!r}"
        )
    if not isinstance(solver_kwargs, Mapping):
        raise ValueError(
            "solver_kwargs must be a mapping, got "
            f"{type(solver_kwargs).__name__}"
        )
    cache_bytes_value = _validate_int(
        cache_bytes, "cache_bytes", minimum=0
    )
    source_shapes = _validate_source_shapes(source_shapes_hw, n)

    if strategy == "global_graph":
        top_k = solver_kwargs.get("top_k", _DEFAULT_TOP_K)
        retained = estimate_retained_graph(
            boxes, strategy="global_graph", top_k=top_k
        )
    else:
        zone_step_px, zone_pad_px = _validate_hybrid_mesh(solver_kwargs)
        effective_origin, effective_shape = _effective_hybrid_domain(
            boxes, solver_kwargs
        )
        retained = estimate_retained_graph(
            boxes,
            strategy="hybrid_two_pass",
            sky_origin_yx=effective_origin,
            sky_shape_hw=effective_shape,
            zone_step_px=zone_step_px,
            zone_pad_px=zone_pad_px,
        )

    max_source_px = max(height * width for height, width in source_shapes)
    max_bbox_px = max(
        (y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in boxes
    )
    edges = int(retained.retained_edges)
    free_order = min(n - 1, edges)

    source_decode_bytes = _DECODE_BYTES_PER_SOURCE_PX * max_source_px
    reprojection_bytes = _REPROJECT_BYTES_PER_BBOX_PX * max_bbox_px
    preflight_scratch_bytes = _PREFLIGHT_BYTES_PER_FRAME * n
    sparse_assembly_bytes = (
        _SPARSE_ASSEMBLY_BYTES_PER_EDGE * edges
        + _SPARSE_ASSEMBLY_BYTES_PER_FRAME * n
    )
    factorization_bytes = (
        _FACTORIZATION_BYTES_PER_SLOT * free_order * (free_order + 1)
    )
    covariance_bytes = _DENSE_COVARIANCE_BYTES_PER_ENTRY * min(
        free_order, _DENSE_COVARIANCE_FREE_LIMIT
    ) ** 2
    if free_order > _DENSE_COVARIANCE_FREE_LIMIT:
        covariance_bytes += (
            _STOCHASTIC_COVARIANCE_BYTES_PER_FREE * free_order
        )

    return SerialPhotometricBudget(
        retained=retained,
        free_order=int(free_order),
        source_decode_bytes=int(source_decode_bytes),
        reprojection_bytes=int(reprojection_bytes),
        cache_bytes=int(cache_bytes_value),
        preflight_scratch_bytes=int(preflight_scratch_bytes),
        sparse_assembly_bytes=int(sparse_assembly_bytes),
        factorization_bytes=int(factorization_bytes),
        covariance_bytes=int(covariance_bytes),
    )
