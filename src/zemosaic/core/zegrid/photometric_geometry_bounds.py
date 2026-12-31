"""ZM-550-M3D7L6 — pure geometry preflight bounds for photometric planning.

Two *counts only* helpers intended to inform a future RAM estimate before the
solver touches pixels.  They are deliberately independent of the provider,
admission code and solvers: no wiring, no pixel decode, no plan mutation.

Semantics and limits
--------------------
* :func:`count_bbox_overlaps` returns the exact number of unordered distinct
  index pairs whose half-open integer canvas bboxes ``(y0, y1, x0, x1)``
  intersect with **positive area** (touching edges/corners do not count).
  Duplicate rectangles count as distinct indices.
* :func:`count_zone_memberships` returns ``(total_zones,
  total_zone_bbox_incidences)`` for the hybrid sky-zone mesh: each zone core is
  clipped to the sky domain and padded by ``zone_pad_px``, then clipped to the
  sky domain again (the exact geometric padding rule used by
  :mod:`zemosaic.core.zegrid.photometric_hybrid_solver`).  A bbox is first
  clipped to the sky domain; every non-empty intersection with a padded zone
  contributes one incidence.

These quantities are **preflight bounds only**:

* ``count_bbox_overlaps`` bounds the number of *unique* bbox-overlap pairs
  (and therefore an upper bound on unique certified native edges); it says
  nothing about pixel validity. Hybrid tier 2 may examine every pair of
  distinct anchors, including non-overlapping pairs. Only certified edges
  are bounded by this count; even that bound can be quadratic in dense fields.
* ``count_zone_memberships`` bounds the *geometric* bbox-zone membership work
  (supported memberships are at most this, and only pixel-valid pixels can
  further reduce them); it is not a count of valid photometric supports.

No allocation proportional to the number of zones or pairs is performed: the
overlap sweep uses ``O(n)`` storage and the zone counts use closed-form integer
spans.  All arithmetic uses Python ``int`` and therefore also works for huge
coordinates, sky origins and sky shapes.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "count_bbox_overlaps",
    "count_zone_memberships",
]


def _is_plain_int(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, np.integer))
    )


def _validate_int(value: Any, name: str) -> int:
    if not _is_plain_int(value):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _validate_pair(value: Any, name: str, *, positive: bool) -> tuple[int, int]:
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape[0] != 2:
            raise ValueError(f"{name} must be a 2-tuple of ints, got {value!r}")
        raw = value.tolist()
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        raw = value
    else:
        raise ValueError(f"{name} must be a 2-tuple of ints, got {value!r}")
    a = _validate_int(raw[0], name)
    b = _validate_int(raw[1], name)
    if positive and (a <= 0 or b <= 0):
        raise ValueError(f"{name} must be two positive ints, got {value!r}")
    return a, b


def _validate_bbox(bbox: Any, index: int) -> tuple[int, int, int, int]:
    if isinstance(bbox, np.ndarray):
        if bbox.ndim != 1 or bbox.shape[0] != 4:
            raise ValueError(
                f"bbox[{index}] must be a 4-element (y0, y1, x0, x1) sequence, "
                f"got shape {bbox.shape!r}"
            )
        raw = bbox.tolist()
    elif isinstance(bbox, (tuple, list)) and len(bbox) == 4:
        raw = bbox
    else:
        raise ValueError(
            f"bbox[{index}] must be a 4-element (y0, y1, x0, x1) sequence, "
            f"got {bbox!r}"
        )
    for v in raw:
        if not _is_plain_int(v):
            raise ValueError(
                f"bbox[{index}] coordinates must be plain integers, got {bbox!r}"
            )
    y0, y1, x0, x1 = (int(v) for v in raw)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"bbox[{index}] must satisfy y1 > y0 and x1 > x0, got {bbox!r}"
        )
    return (y0, y1, x0, x1)


def _validate_bboxes(bboxes: Iterable[Any]) -> list[tuple[int, int, int, int]]:
    if isinstance(bboxes, (str, bytes, bytearray, dict)):
        raise ValueError("bboxes must be a sequence of 4-int bboxes")
    if isinstance(bboxes, np.ndarray):
        if bboxes.ndim != 2 or bboxes.shape[1] != 4:
            raise ValueError(
                "bboxes must be a sequence of 4-int bboxes, got array shape "
                f"{bboxes.shape!r}"
            )
        raw: Sequence[Any] = bboxes
    elif isinstance(bboxes, (list, tuple)):
        raw = bboxes
    else:
        raise ValueError("bboxes must be a sequence of 4-int bboxes")
    return [_validate_bbox(bbox, i) for i, bbox in enumerate(raw)]


class _Fenwick:
    """Fenwick tree storing active counts; ``prefix(k)`` sums indices < k."""

    __slots__ = ("n", "tree")

    def __init__(self, n: int) -> None:
        self.n = n
        self.tree = [0] * (n + 1)

    def add(self, index: int, delta: int) -> None:
        i = index + 1
        tree = self.tree
        n = self.n
        while i <= n:
            tree[i] += delta
            i += i & -i

    def prefix(self, k: int) -> int:
        s = 0
        tree = self.tree
        while k > 0:
            s += tree[k]
            k -= k & -k
        return s


def count_bbox_overlaps(bboxes: Iterable[Any]) -> int:
    """Exact count of unordered distinct pairs of bboxes with positive-area overlap.

    Parameters
    ----------
    bboxes:
        Sequence of half-open integer canvas bboxes ``(y0, y1, x0, x1)`` with
        ``y1 > y0`` and ``x1 > x0``.  Coordinates may be ``int`` or
        ``numpy.integer`` (``bool`` and floats are rejected).  Duplicates are
        treated as distinct indices and counted.

    Returns
    -------
    int
        Number of pairs ``i < j`` whose intersection has strictly positive
        area.  Pairs that only touch on an edge or corner are not counted.

    Notes
    -----
    Sweep line in ``y`` with *end events before start events* at equal ``y``
    (so touching ``y`` edges never overlap), maintaining two coordinate-
    compressed Fenwick trees of active ``x0``/``x1`` endpoints to subtract the
    non-overlapping active rectangles.  ``O(n log n)`` time and ``O(n)``
    storage.  This is a preflight bound on unique candidate edges, not a count
    of certified pixel-overlap edges; tier-2 unique anchors may still be dense.
    """
    rects = _validate_bboxes(bboxes)
    n = len(rects)
    if n < 2:
        return 0

    coords = sorted({r[2] for r in rects} | {r[3] for r in rects})
    index = {value: i for i, value in enumerate(coords)}
    m = len(coords)

    events: list[tuple[int, int, int]] = []
    for rid, (y0, y1, _x0, _x1) in enumerate(rects):
        events.append((y0, 1, rid))  # start
        events.append((y1, 0, rid))  # end
    # Equal y: ends (0) are processed before starts (1).
    events.sort(key=lambda e: (e[0], e[1]))

    starts = _Fenwick(m)
    ends = _Fenwick(m)
    active = 0
    total = 0
    for _y, kind, rid in events:
        _y0, _y1, x0, x1 = rects[rid]
        li = index[x0]
        ri = index[x1]
        if kind == 0:
            starts.add(li, -1)
            ends.add(ri, -1)
            active -= 1
        else:
            # Active rectangles with x1 <= x0 or x0 >= x1 do not overlap in x.
            non_overlap = ends.prefix(li + 1) + (active - starts.prefix(ri))
            total += active - non_overlap
            starts.add(li, 1)
            ends.add(ri, 1)
            active += 1
    return total


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def count_zone_memberships(
    bboxes: Iterable[Any],
    *,
    sky_origin_yx: Any,
    sky_shape_hw: Any,
    zone_step_px: Any,
    zone_pad_px: Any,
) -> tuple[int, int]:
    """Count hybrid sky zones and geometric bbox-zone incidences.

    Exact geometric replication of the hybrid solver's zone rule: the sky
    domain starts at ``sky_origin_yx = (oy0, ox0)`` with ``sky_shape_hw =
    (H, W)``; zone cores tile it in ``zone_step_px`` steps (the last tile is
    partial), each core is padded by ``zone_pad_px`` and clipped to the sky,
    and each bbox is clipped to the sky before testing positive-area
    intersection with the padded zone.

    Parameters
    ----------
    bboxes:
        Sequence of half-open integer canvas bboxes ``(y0, y1, x0, x1)``.
    sky_origin_yx:
        Two integers (may be negative).
    sky_shape_hw:
        Two strictly positive integers ``(H, W)``.
    zone_step_px:
        Strictly positive integer step.
    zone_pad_px:
        Non-negative integer pad.

    Returns
    -------
    tuple[int, int]
        ``(total_zones, total_bbox_zone_incidences)`` where ``total_zones =
        ceil(H / zone_step_px) * ceil(W / zone_step_px)``.

    Notes
    -----
    ``O(n)`` time and ``O(n)`` output-free storage: per bbox only the clipped
    integer row/column index spans of overlapping padded zones are computed, so
    there is no allocation proportional to the number of zones or pairs and no
    pixel work.  This bounds supported memberships geometrically; it is not a
    validity count.  Tier-2 unique anchors may still be dense.
    """
    rects = _validate_bboxes(bboxes)
    oy0, ox0 = _validate_pair(sky_origin_yx, "sky_origin_yx", positive=False)
    h_sky, w_sky = _validate_pair(sky_shape_hw, "sky_shape_hw", positive=True)
    step = _validate_int(zone_step_px, "zone_step_px")
    if step <= 0:
        raise ValueError(f"zone_step_px must be > 0, got {zone_step_px!r}")
    pad = _validate_int(zone_pad_px, "zone_pad_px")
    if pad < 0:
        raise ValueError(f"zone_pad_px must be >= 0, got {zone_pad_px!r}")

    n_zr = (h_sky + step - 1) // step
    n_zc = (w_sky + step - 1) // step
    total_zones = n_zr * n_zc

    sky_y1 = oy0 + h_sky
    sky_x1 = ox0 + w_sky
    total_incidences = 0
    for y0, y1, x0, x1 in rects:
        cy0 = y0 if y0 > oy0 else oy0
        cy1 = y1 if y1 < sky_y1 else sky_y1
        if cy1 <= cy0:
            continue
        cx0 = x0 if x0 > ox0 else ox0
        cx1 = x1 if x1 < sky_x1 else sky_x1
        if cx1 <= cx0:
            continue

        ly0 = cy0 - oy0
        ly1 = cy1 - oy0
        lx0 = cx0 - ox0
        lx1 = cx1 - ox0

        # Zone z overlaps in y iff (z*step - pad < ly1) and
        # ((z+1)*step + pad > ly0), clipped to [0, n_zr - 1].
        zr_min = _ceil_div(ly0 - step - pad + 1, step)
        zr_max = (ly1 + pad - 1) // step
        if zr_min < 0:
            zr_min = 0
        if zr_max >= n_zr:
            zr_max = n_zr - 1
        if zr_max < zr_min:
            continue
        zc_min = _ceil_div(lx0 - step - pad + 1, step)
        zc_max = (lx1 + pad - 1) // step
        if zc_min < 0:
            zc_min = 0
        if zc_max >= n_zc:
            zc_max = n_zc - 1
        if zc_max < zc_min:
            continue
        total_incidences += (zr_max - zr_min + 1) * (zc_max - zc_min + 1)

    return (total_zones, total_incidences)
