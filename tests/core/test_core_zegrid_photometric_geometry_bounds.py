"""ZM-550-M3D7L6 — tests for pure geometry preflight bounds.

Unit tests only: the module counts geometric bounds before any pixel work.
Independent brute-force oracles exercise random small inputs, touching edges,
duplicates, huge origins/shapes, and malformed inputs.  No production wiring
is touched by these tests.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_geometry_bounds import (
    count_bbox_overlaps,
    count_zone_memberships,
)


def _brute_overlaps(bboxes):
    n = len(bboxes)
    total = 0
    for i in range(n):
        ay0, ay1, ax0, ax1 = bboxes[i]
        for j in range(i + 1, n):
            by0, by1, bx0, bx1 = bboxes[j]
            iy0 = max(ay0, by0)
            iy1 = min(ay1, by1)
            ix0 = max(ax0, bx0)
            ix1 = min(ax1, bx1)
            if iy1 > iy0 and ix1 > ix0:
                total += 1
    return total


def _brute_zone_memberships(bboxes, *, origin_yx, shape_hw, step, pad):
    oy, ox = origin_yx
    h, w = shape_hw
    n_zr = math.ceil(h / step)
    n_zc = math.ceil(w / step)
    sky_y1 = oy + h
    sky_x1 = ox + w
    incidences = 0
    for zr in range(n_zr):
        zy0 = oy + zr * step
        zy1 = min(sky_y1, zy0 + step)
        ey0 = max(oy, zy0 - pad)
        ey1 = min(sky_y1, zy1 + pad)
        for zc in range(n_zc):
            zx0 = ox + zc * step
            zx1 = min(sky_x1, zx0 + step)
            ex0 = max(ox, zx0 - pad)
            ex1 = min(sky_x1, zx1 + pad)
            for y0, y1, x0, x1 in bboxes:
                cy0 = max(y0, oy)
                cy1 = min(y1, sky_y1)
                cx0 = max(x0, ox)
                cx1 = min(x1, sky_x1)
                if cy1 <= cy0 or cx1 <= cx0:
                    continue
                iy0 = max(cy0, ey0)
                iy1 = min(cy1, ey1)
                ix0 = max(cx0, ex0)
                ix1 = min(cx1, ex1)
                if iy1 > iy0 and ix1 > ix0:
                    incidences += 1
    return (n_zr * n_zc, incidences)


def test_overlaps_random_small_matches_bruteforce():
    rng = np.random.default_rng(20261230)
    for _ in range(200):
        n = int(rng.integers(0, 9))
        bboxes = []
        for _ in range(n):
            y0 = int(rng.integers(-4, 6))
            x0 = int(rng.integers(-4, 6))
            y1 = y0 + int(rng.integers(1, 6))
            x1 = x0 + int(rng.integers(1, 6))
            bboxes.append((y0, y1, x0, x1))
        expected = _brute_overlaps(bboxes)
        assert count_bbox_overlaps(bboxes) == expected
        assert count_bbox_overlaps(bboxes) == count_bbox_overlaps(bboxes)


def test_overlaps_touching_does_not_count_and_duplicates_do():
    bboxes = [
        (0, 2, 0, 2),      # A
        (2, 4, 0, 2),      # B touches A on y edge -> no overlap
        (0, 2, 2, 4),      # C touches A on x edge -> no overlap
        (0, 2, 0, 2),      # D duplicates A -> overlaps A
    ]
    # A-D overlap; B overlaps C only at corner (2,2) -> no; D-C touches x.
    assert count_bbox_overlaps(bboxes) == 1
    assert count_bbox_overlaps(bboxes) == _brute_overlaps(bboxes)

    assert count_bbox_overlaps([(0, 1, 0, 1), (0, 1, 0, 1)]) == 1
    assert count_bbox_overlaps([]) == 0
    assert count_bbox_overlaps([(0, 1, 0, 1)]) == 0


def test_overlaps_20000_identical_and_disjoint():
    identical = [(0, 100, 0, 100)] * 20000
    assert count_bbox_overlaps(identical) == 20000 * 19999 // 2 == 199990000

    disjoint = [(0, 1, i * 2, i * 2 + 1) for i in range(20000)]
    assert count_bbox_overlaps(disjoint) == 0


def test_overlaps_numpy_integer_and_array_inputs():
    bboxes = [
        (np.int64(0), np.int32(2), np.int16(0), np.int8(2)),
        (np.int64(1), np.int64(3), np.int64(1), np.int64(3)),
    ]
    assert count_bbox_overlaps(bboxes) == 1
    arr = np.array([[0, 2, 0, 2], [1, 3, 1, 3]], dtype=np.int64)
    assert count_bbox_overlaps(arr) == 1


@pytest.mark.parametrize(
    "bad",
    [
        [(0, 1, 0)],                  # invalid shape
        [(0, 1, 0, 1, 2)],            # invalid shape
        [(0, 0, 0, 1)],               # inverted y
        [(0, 1, 1, 1)],               # inverted x
        [(0, 1, 0, 1.0)],             # float coordinate
        [(True, 2, 0, 1)],            # bool coordinate
        [("0", 1, 0, 1)],             # string coordinate
        [(0, 1, 0, None)],            # None coordinate
        "not-a-sequence",
        {"a": 1},
        np.zeros((2, 3), dtype=np.int64),
    ],
)
def test_overlaps_rejects_malformed(bad):
    with pytest.raises(ValueError):
        count_bbox_overlaps(bad)


def test_zone_memberships_random_small_matches_bruteforce():
    rng = np.random.default_rng(20261231)
    for _ in range(120):
        origin = (int(rng.integers(-5, 5)), int(rng.integers(-5, 5)))
        shape = (int(rng.integers(1, 18)), int(rng.integers(1, 18)))
        step = int(rng.integers(1, 8))
        pad = int(rng.integers(0, 10))  # includes pad > step
        n = int(rng.integers(0, 8))
        bboxes = []
        oy, ox = origin
        h, w = shape
        for _ in range(n):
            y0 = int(rng.integers(oy - 4, oy + h + 4))
            x0 = int(rng.integers(ox - 4, ox + w + 4))
            y1 = y0 + int(rng.integers(1, 10))
            x1 = x0 + int(rng.integers(1, 10))
            bboxes.append((y0, y1, x0, x1))
        expected = _brute_zone_memberships(
            bboxes, origin_yx=origin, shape_hw=shape, step=step, pad=pad,
        )
        got = count_zone_memberships(
            bboxes,
            sky_origin_yx=origin,
            sky_shape_hw=shape,
            zone_step_px=step,
            zone_pad_px=pad,
        )
        assert got == expected


def test_zone_memberships_boundaries_outside_partial_pad_and_partial_tile():
    # Partial last tile: sky 10 wide, step 4 -> 3 tiles.
    assert count_zone_memberships(
        [(0, 10, 0, 10)],
        sky_origin_yx=(0, 0),
        sky_shape_hw=(10, 10),
        zone_step_px=4,
        zone_pad_px=0,
    ) == (9, 9)

    # Touching only the padded halo still counts; outside sky does not.
    assert count_zone_memberships(
        [(0, 1, 0, 1)],
        sky_origin_yx=(0, 0),
        sky_shape_hw=(10, 10),
        zone_step_px=4,
        zone_pad_px=2,
    ) == (9, 1)
    # pad > step widens the halo to a neighbouring zone.
    assert count_zone_memberships(
        [(0, 1, 0, 1)],
        sky_origin_yx=(0, 0),
        sky_shape_hw=(10, 10),
        zone_step_px=4,
        zone_pad_px=5,
    ) == (9, 4)

    # Bbox entirely outside the sky contributes nothing.
    assert count_zone_memberships(
        [(100, 110, 100, 110)],
        sky_origin_yx=(-5, -5),
        sky_shape_hw=(10, 10),
        zone_step_px=3,
        zone_pad_px=1,
    ) == (16, 0)

    # Negative origin with a partial clipped bbox: bbox starts left/top of sky.
    got = count_zone_memberships(
        [(-20, 0, -20, 0)],
        sky_origin_yx=(-4, -4),
        sky_shape_hw=(6, 7),
        zone_step_px=3,
        zone_pad_px=1,
    )
    assert got == _brute_zone_memberships(
        [(-20, 0, -20, 0)],
        origin_yx=(-4, -4), shape_hw=(6, 7), step=3, pad=1,
    )
    assert got[1] >= 1


def test_zone_memberships_huge_sky_counts_analytically_without_allocation():
    huge = 10**18
    total_zones, incidences = count_zone_memberships(
        [(0, huge, 0, huge)],
        sky_origin_yx=(0, 0),
        sky_shape_hw=(huge, huge),
        zone_step_px=1,
        zone_pad_px=0,
    )
    assert total_zones == huge * huge
    assert incidences == huge * huge

    # Huge negative origin, tiny partial bbox: arithmetic stays exact.
    origin = -(10**15)
    got = count_zone_memberships(
        [(origin - 5, origin + 1, origin - 5, origin + 1)],
        sky_origin_yx=(origin, origin),
        sky_shape_hw=(10**12, 10**12),
        zone_step_px=10**6,
        zone_pad_px=10**5,
    )
    assert got == ((10**6) * (10**6), 1)
    assert got[0] == (10**12 // 10**6) ** 2


def test_zone_memberships_numpy_integers():
    got = count_zone_memberships(
        [(np.int64(0), np.int64(5), np.int64(0), np.int64(5))],
        sky_origin_yx=(np.int32(0), np.int32(0)),
        sky_shape_hw=(np.int16(5), np.int64(5)),
        zone_step_px=np.int32(5),
        zone_pad_px=np.int8(0),
    )
    assert got == (1, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"zone_step_px": 0},
        {"zone_step_px": -1},
        {"zone_step_px": True},
        {"zone_step_px": 4.0},
        {"zone_pad_px": -1},
        {"zone_pad_px": False},
        {"zone_pad_px": 1.0},
        {"sky_shape_hw": (0, 5)},
        {"sky_shape_hw": (5, -1)},
        {"sky_shape_hw": (5,)},
        {"sky_shape_hw": (True, 5)},
        {"sky_origin_yx": (0,)},
        {"sky_origin_yx": (0.0, 0)},
        {"sky_origin_yx": (True, 0)},
    ],
)
def test_zone_memberships_rejects_invalid_parameters(kwargs):
    params = {
        "sky_origin_yx": (0, 0),
        "sky_shape_hw": (5, 5),
        "zone_step_px": 2,
        "zone_pad_px": 0,
    }
    params.update(kwargs)
    with pytest.raises(ValueError):
        count_zone_memberships([(0, 1, 0, 1)], **params)


def test_zone_memberships_rejects_malformed_bboxes():
    with pytest.raises(ValueError):
        count_zone_memberships(
            [(0, 0, 0, 1)],
            sky_origin_yx=(0, 0),
            sky_shape_hw=(5, 5),
            zone_step_px=2,
            zone_pad_px=0,
        )
    with pytest.raises(ValueError):
        count_zone_memberships(
            [("0", 1, 0, 1)],
            sky_origin_yx=(0, 0),
            sky_shape_hw=(5, 5),
            zone_step_px=2,
            zone_pad_px=0,
        )
