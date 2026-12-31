"""Tests for the isolated packed native photometric mask primitive.

These are unit-level tests against direct NumPy slices / ``count_nonzero``;
they do not wire the primitive into any solver.
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_packed_mask import PackedPhotometricMask


# ---------------------------------------------------------------------------
# Direct NumPy references
# ---------------------------------------------------------------------------

def _slice_mask(mask, bbox, box):
    y0, y1, x0, x1 = box
    by0, _by1, bx0, _bx1 = bbox
    return mask[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]


def _direct_count(mask, bbox, box):
    return int(np.count_nonzero(_slice_mask(mask, bbox, box)))


def _direct_intersection(mask_a, bbox_a, mask_b, bbox_b, box):
    return _slice_mask(mask_a, bbox_a, box) & _slice_mask(mask_b, bbox_b, box)


def _random_mask(rng, h, w):
    return rng.integers(0, 2, size=(h, w), dtype=np.uint8).astype(np.bool_)


# ---------------------------------------------------------------------------
# Count: all x alignments and widths, including negative global coords
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("width", [1, 2, 7, 8, 9, 15, 16, 23, 31, 37])
@pytest.mark.parametrize("align", list(range(8)))
def test_count_roundtrip_all_alignments_and_widths(width, align):
    rng = np.random.default_rng(1000 + 97 * align + 13 * width)
    height = 6
    y0 = -7
    x0 = align - 8  # x0 % 8 == align, negative global columns
    bbox = (y0, y0 + height, x0, x0 + width)
    mask = _random_mask(rng, height, width)

    packed = PackedPhotometricMask(mask, bbox)
    assert packed.bbox == bbox
    assert packed.count() == int(np.count_nonzero(mask))
    assert packed.count(bbox) == int(np.count_nonzero(mask))

    prefix = x0 % 8
    row_bytes = (prefix + width + 7) // 8
    assert packed.nbytes == height * row_bytes
    assert packed._rows.dtype == np.uint8
    assert packed._rows.shape == (height, row_bytes)
    assert packed._rows.flags.writeable is False

    # Unused padding bits in the final packed byte are zero.
    used_in_last = (prefix + width) % 8
    if used_in_last:
        pad_mask = np.uint8((0xFF << used_in_last) & 0xFF)
        assert np.all((packed._rows[:, -1] & pad_mask) == 0)

    x1 = x0 + width
    y1 = y0 + height
    windows = [
        bbox,
        (y0, y0 + 1, x0, x1),
        (y1 - 2, y1, x0, x1),
        (y0, y1, x0, x0 + 1),
        (y0, y1, x1 - 1, x1),
    ]
    if width >= 2:
        windows.append((y0 + 1, y1 - 1, x0 + 1, x1 - 1))
    if width > 8:
        windows.extend([
            (y0, y1, x0 + 3, x0 + 4),
            (y0, y1, x0 + 1, x0 + 9),
            (y0 + 2, y1, x0 + width // 2, x1),
        ])
    for box in windows:
        assert packed.count(box) == _direct_count(mask, bbox, box)


# ---------------------------------------------------------------------------
# Intersection: all x alignments of both operands and distinct shifts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("align_a", list(range(8)))
@pytest.mark.parametrize("align_b", list(range(8)))
def test_intersection_all_alignments_both_operands(align_a, align_b):
    rng = np.random.default_rng(5000 + 31 * align_a + align_b)
    ya0, ha = -4, 10
    yb0, hb = -2, 12
    xa0, wa = align_a - 8, 13
    xb0, wb = align_b - 8 + 5, 13  # distinct global shift from operand A
    bbox_a = (ya0, ya0 + ha, xa0, xa0 + wa)
    bbox_b = (yb0, yb0 + hb, xb0, xb0 + wb)
    mask_a = _random_mask(rng, ha, wa)
    mask_b = _random_mask(rng, hb, wb)

    pa = PackedPhotometricMask(mask_a, bbox_a)
    pb = PackedPhotometricMask(mask_b, bbox_b)

    y0 = max(ya0, yb0)
    y1 = min(ya0 + ha, yb0 + hb)
    x0 = max(xa0, xb0)
    x1 = min(xa0 + wa, xb0 + wb)
    assert y1 > y0 and x1 > x0

    boxes = [
        (y0, y1, x0, x1),
        (y0, y1, x0, min(x1, x0 + 1)),
        (y0, y1, max(x0, x1 - 1), x1),
        (y0, min(y1, y0 + 1), x0, x1),
        (max(y0, y1 - 1), y1, x0, x1),
    ]
    width = x1 - x0
    if width >= 2:
        boxes.append((y0 + 1, y1 - 1, x0 + 1, x1 - 1))
    if width >= 5:
        boxes.append((y0, y1, x0 + 2, x0 + 2 + 3))
    if width >= 10:
        boxes.append((y0, y1, x0 + 1, x0 + 10))

    for box in boxes:
        expected = _direct_intersection(mask_a, bbox_a, mask_b, bbox_b, box)
        assert pa.intersection_count(pb, box) == int(np.count_nonzero(expected))
        assert pb.intersection_count(pa, box) == int(np.count_nonzero(expected))

        out = pa.intersection_mask(pb, box)
        assert out.dtype == np.bool_
        assert out.shape == expected.shape
        assert out.flags.c_contiguous
        assert np.array_equal(out, expected)
        out_rev = pb.intersection_mask(pa, box)
        assert np.array_equal(out_rev, expected)
        assert out_rev.flags.c_contiguous


# ---------------------------------------------------------------------------
# Negative coordinates and asymmetric masks
# ---------------------------------------------------------------------------

def test_negative_bboxes_and_asymmetric_masks():
    bbox_a = (-900, -880, -1003, -951)  # height 20, width 52, x0 % 8 == 5
    bbox_b = (-895, -870, -980, -940)   # height 25, width 40, x0 % 8 == 4
    rng = np.random.default_rng(42)
    mask_a = _random_mask(rng, 20, 52)
    mask_b = _random_mask(rng, 25, 40)

    pa = PackedPhotometricMask(mask_a, bbox_a)
    pb = PackedPhotometricMask(mask_b, bbox_b)
    assert pa.bbox == bbox_a
    assert pb.bbox == bbox_b

    box = (-895, -880, -980, -951)
    expected = _direct_intersection(mask_a, bbox_a, mask_b, bbox_b, box)
    assert pa.count(box) == _direct_count(mask_a, bbox_a, box)
    assert pb.count(box) == _direct_count(mask_b, bbox_b, box)
    assert pa.intersection_count(pb, box) == int(np.count_nonzero(expected))
    assert np.array_equal(pa.intersection_mask(pb, box), expected)

    # Asymmetric: all-True vs random, all-False vs random.
    true_a = np.ones_like(mask_a)
    pt = PackedPhotometricMask(true_a, bbox_a)
    assert pt.intersection_count(pb, box) == pb.count(box)
    assert np.array_equal(
        pt.intersection_mask(pb, box),
        _slice_mask(mask_b, bbox_b, box),
    )

    false_b = np.zeros_like(mask_b)
    pf = PackedPhotometricMask(false_b, bbox_b)
    assert pa.intersection_count(pf, box) == 0
    assert not np.any(pa.intersection_mask(pf, box))


# ---------------------------------------------------------------------------
# Widths/values boundaries: 1/7/8/9/odd, zeros and ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("width", [1, 7, 8, 9, 17])
@pytest.mark.parametrize("value", [False, True])
def test_uniform_masks_widths(width, value):
    bbox = (-3, 4, -13, -13 + width)
    mask = np.full((7, width), value, dtype=np.bool_)
    packed = PackedPhotometricMask(mask, bbox)
    assert packed.count() == (7 * width if value else 0)
    for box in [
        bbox,
        (-3, 4, -13, -13 + 1),
        (-3, 4, -13 + width - 1, -13 + width),
        (-1, 2, -13 + width // 2, -13 + width),
    ]:
        assert packed.count(box) == (
            _direct_count(mask, bbox, box)
        )
        assert packed.intersection_count(packed, box) == _direct_count(
            mask, bbox, box
        )
        out = packed.intersection_mask(packed, box)
        assert np.array_equal(out, _slice_mask(mask, bbox, box))


# ---------------------------------------------------------------------------
# Non-contiguous input, weakref release, bounded size
# ---------------------------------------------------------------------------

def test_noncontiguous_input_is_copied_independently():
    base = np.zeros((40, 60), dtype=np.bool_)
    rng = np.random.default_rng(77)
    base[:, :] = _random_mask(rng, 40, 60)
    mask = base[::2, 1::2]  # 20 x 30 non-contiguous view (usually)
    assert not mask.flags.c_contiguous
    bbox = (-5, 15, -21, 9)  # height 20, width 30; x0 % 8 == 3

    packed = PackedPhotometricMask(mask, bbox)
    expected = mask.copy()
    assert packed.count() == int(np.count_nonzero(expected))
    assert packed.count(bbox) == int(np.count_nonzero(expected))

    # Mutating the original storage/view never changes the packed mask.
    before = packed.count()
    base[:, :] = ~base
    assert packed.count() == before
    assert np.array_equal(
        packed.intersection_mask(packed, bbox), expected
    )


def test_source_freed_weakref_and_size_bound():
    mask = np.ones((50, 100), dtype=np.bool_)
    ref = weakref.ref(mask)
    bbox = (-10, 40, 123, 223)  # x0 % 8 == 3 -> row_bytes = ceil(103/8)=13
    packed = PackedPhotometricMask(mask, bbox)
    assert packed.nbytes == 50 * 13
    del mask
    gc.collect()
    assert ref() is None
    assert packed.count() == 50 * 100

    # Global coordinates far from zero must not allocate a canvas.
    small = np.ones((3, 4), dtype=np.bool_)
    huge_bbox = (10_000_000, 10_000_003, -10_000_000, -9_999_996)
    huge = PackedPhotometricMask(small, huge_bbox)
    assert huge.nbytes == 3 * (((-10_000_000) % 8 + 4 + 7) // 8)
    assert huge.count() == 12


# ---------------------------------------------------------------------------
# Empty windows
# ---------------------------------------------------------------------------

def test_empty_windows():
    rng = np.random.default_rng(123)
    bbox_a = (-2, 5, -11, 4)
    bbox_b = (-1, 6, -7, 9)
    mask_a = _random_mask(rng, 7, 15)
    mask_b = _random_mask(rng, 7, 16)
    pa = PackedPhotometricMask(mask_a, bbox_a)
    pb = PackedPhotometricMask(mask_b, bbox_b)

    empty_boxes = [
        (-1, -1, -7, 4),   # zero height, contained in both
        (0, 3, 2, 2),      # zero width, contained in both
        (2, 2, 1, 1),      # both zero
    ]
    for box in empty_boxes:
        assert pa.count(box) == 0
        assert pa.intersection_count(pb, box) == 0
        out = pa.intersection_mask(pb, box)
        y0, y1, x0, x1 = box
        assert out.shape == (y1 - y0, x1 - x0)
        assert out.dtype == np.bool_
        assert out.flags.c_contiguous
        assert out.size == 0


# ---------------------------------------------------------------------------
# No input mutation
# ---------------------------------------------------------------------------

def test_does_not_mutate_inputs():
    rng = np.random.default_rng(9)
    mask_a = _random_mask(rng, 11, 19)
    mask_b = _random_mask(rng, 13, 23)
    orig_a = mask_a.copy()
    orig_b = mask_b.copy()
    bbox_a = (-3, 8, -18, 1)
    bbox_b = (-1, 12, -10, 13)
    pa = PackedPhotometricMask(mask_a, bbox_a)
    pb = PackedPhotometricMask(mask_b, bbox_b)
    box = (0, 6, -8, 1)
    pa.count(box)
    pa.intersection_count(pb, box)
    pa.intersection_mask(pb, box)
    assert np.array_equal(mask_a, orig_a)
    assert np.array_equal(mask_b, orig_b)


# ---------------------------------------------------------------------------
# Intersection mask independence / no aliasing
# ---------------------------------------------------------------------------

def test_intersection_mask_is_independent_no_aliasing():
    rng = np.random.default_rng(11)
    mask_a = _random_mask(rng, 9, 21)
    mask_b = _random_mask(rng, 9, 21)
    bbox = (0, 9, -5, 16)
    pa = PackedPhotometricMask(mask_a, bbox)
    pb = PackedPhotometricMask(mask_b, bbox)
    box = (1, 8, -2, 12)
    expected = _direct_intersection(mask_a, bbox, mask_b, bbox, box)

    out1 = pa.intersection_mask(pb, box)
    out1[:] = False
    out2 = pa.intersection_mask(pb, box)
    assert np.array_equal(out2, expected)
    assert out2 is not out1

    # The returned mask does not share memory with packed rows or operands.
    assert not np.shares_memory(out2, pa._rows)
    assert not np.shares_memory(out2, pb._rows)
    assert not np.shares_memory(out2, mask_a)
    assert not np.shares_memory(out2, mask_b)

    with pytest.raises(ValueError):
        pa._rows[0, 0] = 1


# ---------------------------------------------------------------------------
# count() must not use np.unpackbits
# ---------------------------------------------------------------------------

def test_count_does_not_use_unpackbits(monkeypatch):
    rng = np.random.default_rng(2026)
    mask_a = _random_mask(rng, 10, 27)
    mask_b = _random_mask(rng, 10, 27)
    bbox = (-2, 8, -10, 17)
    pa = PackedPhotometricMask(mask_a, bbox)
    pb = PackedPhotometricMask(mask_b, bbox)

    def _forbidden(*args, **kwargs):
        raise AssertionError("np.unpackbits was called by count/intersection_count")

    monkeypatch.setattr(np, "unpackbits", _forbidden)
    box = (-1, 6, -7, 12)
    assert pa.count() == int(np.count_nonzero(mask_a))
    assert pa.count(box) == _direct_count(mask_a, bbox, box)
    assert pa.intersection_count(pb, box) == int(np.count_nonzero(
        _direct_intersection(mask_a, bbox, mask_b, bbox, box)
    ))


# ---------------------------------------------------------------------------
# Invalid bounds and types
# ---------------------------------------------------------------------------

def test_invalid_mask_and_bbox():
    mask = np.zeros((3, 4), dtype=np.bool_)

    with pytest.raises(TypeError):
        PackedPhotometricMask([[True]], (0, 1, 0, 1))
    with pytest.raises(ValueError):
        PackedPhotometricMask(np.zeros((3,), dtype=np.bool_), (0, 1, 0, 3))
    with pytest.raises(ValueError):
        PackedPhotometricMask(
            np.zeros((1, 3, 4), dtype=np.bool_), (0, 1, 0, 4)
        )
    with pytest.raises(TypeError):
        PackedPhotometricMask(np.zeros((3, 4), dtype=np.uint8), (0, 3, 0, 4))

    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 3, 0))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 3, 0, 4, 5))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (True, 3, 0, 4))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 3, np.bool_(False), 4))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0.0, 3, 0, 4))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (2, 2, 0, 4))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 3, 4, 4))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 4, 4, 0))
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 3, 0, 5))  # shape mismatch
    with pytest.raises(ValueError):
        PackedPhotometricMask(mask, (0, 2, 0, 4))  # shape mismatch


def test_invalid_boxes_and_other_types():
    mask = np.ones((5, 10), dtype=np.bool_)
    bbox = (-2, 3, -4, 6)
    pa = PackedPhotometricMask(mask, bbox)
    pb = PackedPhotometricMask(mask, bbox)

    for bad_box in [
        (0, 1, 0),                 # wrong length
        (0, 1, 0, 1, 2),           # wrong length
        (True, 1, 0, 1),           # bool coord
        (0, 1, np.bool_(False), 1),  # numpy bool coord
        (0.0, 1, 0, 1),            # float coord
        (-3, 0, 0, 1),             # outside bbox
        (0, 1, -5, 1),             # outside bbox
        (2, 1, 0, 1),              # reversed
        (0, 1, 3, 2),              # reversed
    ]:
        with pytest.raises(ValueError):
            pa.count(bad_box)
        with pytest.raises(ValueError):
            pa.intersection_count(pb, bad_box)
        with pytest.raises(ValueError):
            pa.intersection_mask(pb, bad_box)

    with pytest.raises(TypeError):
        pa.intersection_count(mask, (0, 1, 0, 1))
    with pytest.raises(TypeError):
        pa.intersection_mask(object(), (0, 1, 0, 1))

    # Box contained in one bbox but not the other is rejected.
    other_bbox = (10, 15, 10, 20)
    pc = PackedPhotometricMask(
        np.ones((5, 10), dtype=np.bool_), other_bbox
    )
    with pytest.raises(ValueError):
        pa.intersection_count(pc, (0, 1, 0, 1))
    with pytest.raises(ValueError):
        pa.intersection_mask(pc, (0, 1, 0, 1))
