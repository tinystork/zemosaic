"""ZM-550-M3d7L4 — resident bit-packed native photometric valid masks (inactive).

This module provides an isolated primitive intended to replace the resident
full-resolution ``bool`` ``phot_valid`` masks currently held per acquisition,
without changing any scientific native pixel.  It is not wired into the
solvers yet.

:class:`PackedPhotometricMask` stores only independent, read-only packed
``uint8`` rows aligned to the **global** x byte boundary (little bitorder):
for a bbox ``(y0, y1, x0, x1)`` (half-open, global coordinates, possibly
negative) the first stored bit of every row sits at bit ``x0 % 8`` of the byte
containing global column ``x0``; row width in bytes is
``ceil(((x0 % 8) + (x1 - x0)) / 8)`` with zero padding in the unused bits.
No reference to the input mask (or any view of it) and no full canvas are
retained.

Public contract:
    PackedPhotometricMask(mask, bbox) -> packed mask
    .bbox, .nbytes, .count(box=None), .intersection_count(other, box),
    .intersection_mask(other, box)

All ``box`` arguments are global half-open ``(y0, y1, x0, x1)`` tuples that
must be contained in the involved bbox(es); empty contained slices are valid.
"""

from __future__ import annotations

import numpy as np

__all__ = ["PackedPhotometricMask"]

# Row chunk size for bounded scratch memory during packing/counting/unpacking.
_CHUNK_ROWS = 256

# 256-byte popcount lookup table, indexed by byte value.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_POPCOUNT.setflags(write=False)


def _coerce_int(value, name: str) -> int:
    """Validate a single plain/NumPy integer coordinate (reject bool)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a plain int, got bool {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise ValueError(
        f"{name} must be a plain int, got {type(value).__name__}"
    )


def _validate_bbox(value, name: str = "bbox") -> tuple[int, int, int, int]:
    """Validate a half-open ``(y0, y1, x0, x1)`` bbox with positive extent."""
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(
            f"{name} must be a 4-tuple (y0, y1, x0, x1), got {value!r}"
        )
    y0, y1, x0, x1 = (_coerce_int(v, name) for v in value)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"{name} must have y1 > y0 and x1 > x0, got {value!r}"
        )
    return y0, y1, x0, x1


def _validate_box(
    value,
    name: str = "box",
) -> tuple[int, int, int, int]:
    """Validate a global half-open box; empty (zero-extent) slices allowed."""
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(
            f"{name} must be a 4-tuple (y0, y1, x0, x1), got {value!r}"
        )
    y0, y1, x0, x1 = (_coerce_int(v, name) for v in value)
    if y1 < y0 or x1 < x0:
        raise ValueError(
            f"{name} must satisfy y1 >= y0 and x1 >= x0, got {value!r}"
        )
    return y0, y1, x0, x1


def _check_contained(
    box: tuple[int, int, int, int],
    outer: tuple[int, int, int, int],
    name: str = "box",
) -> None:
    by0, by1, bx0, bx1 = box
    oy0, oy1, ox0, ox1 = outer
    if by0 < oy0 or by1 > oy1 or bx0 < ox0 or bx1 > ox1:
        raise ValueError(
            f"{name} {box!r} is not contained in bbox {outer!r}"
        )


def _pack_rows(
    mask: np.ndarray,
    prefix: int,
    row_bytes: int,
) -> np.ndarray:
    """Pack a 2-D bool mask row-wise, shifted by ``prefix`` bits.

    Only a bounded row chunk of scratch bits is materialized at a time.
    """
    height = mask.shape[0]
    width = mask.shape[1]
    out = np.zeros((height, row_bytes), dtype=np.uint8)
    scratch_cols = row_bytes * 8
    for r0 in range(0, height, _CHUNK_ROWS):
        r1 = min(height, r0 + _CHUNK_ROWS)
        bits = np.zeros((r1 - r0, scratch_cols), dtype=np.uint8)
        bits[:, prefix:prefix + width] = mask[r0:r1]
        out[r0:r1] = np.packbits(bits, axis=1, bitorder="little")
        bits = None
    return out


def _first_byte_mask(x0: int) -> np.uint8:
    return np.uint8((0xFF << (x0 % 8)) & 0xFF)


def _last_byte_mask(x1: int) -> np.uint8:
    # Last included column is x1 - 1; keep bits 0..((x1 - 1) % 8).
    return np.uint8(0xFF >> (7 - ((x1 - 1) % 8)))


class PackedPhotometricMask:
    """Read-only globally byte-aligned packed native valid mask.

    Parameters
    ----------
    mask:
        Two-dimensional ``np.bool_`` array matching ``bbox`` shape exactly.
    bbox:
        Global half-open ``(y0, y1, x0, x1)`` region; coordinates may be
        negative.  The mask is copied into independent read-only packed rows;
        the input array and any view of it are never retained.
    """

    __slots__ = ("_bbox", "_rows", "_row_bytes", "_height", "_width")

    def __init__(self, mask, bbox):
        if not isinstance(mask, np.ndarray):
            raise TypeError(
                "mask must be a numpy boolean ndarray, got "
                f"{type(mask).__name__}"
            )
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
        if mask.dtype != np.bool_:
            raise TypeError(f"mask must have bool dtype, got {mask.dtype}")

        y0, y1, x0, x1 = _validate_bbox(bbox)
        height = y1 - y0
        width = x1 - x0
        if mask.shape != (height, width):
            raise ValueError(
                f"mask shape {mask.shape} does not match bbox shape "
                f"{(height, width)}"
            )

        prefix = x0 % 8
        row_bytes = (prefix + width + 7) // 8
        rows = _pack_rows(mask, prefix, row_bytes)
        rows.setflags(write=False)

        self._bbox = (y0, y1, x0, x1)
        self._rows = rows
        self._row_bytes = row_bytes
        self._height = height
        self._width = width

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Global half-open ``(y0, y1, x0, x1)`` bbox of this mask."""
        return self._bbox

    @property
    def nbytes(self) -> int:
        """Payload size in bytes of the packed rows (excluding Python overhead)."""
        return self._rows.nbytes

    # ------------------------------------------------------------------
    # Counting helpers (packed bytes only, no unpackbits)
    # ------------------------------------------------------------------
    @staticmethod
    def _count_byte_range(
        rows: np.ndarray,
        c0: int,
        c1: int,
        first_mask: np.uint8,
        last_mask: np.uint8,
        r0: int,
        r1: int,
    ) -> np.uint64:
        """Popcount a contiguous range of packed byte columns over rows.

        ``rows`` is the 2-D uint8 packed row array; ``r0:r1`` is the row
        slice and ``c0..c1`` (inclusive) the global-byte-aligned column byte
        range.  First/last bit masks are applied exactly (same-byte included).
        """
        total = np.uint64(0)
        if c0 == c1:
            mask = np.uint8(int(first_mask) & int(last_mask))
            for s in range(r0, r1, _CHUNK_ROWS):
                e = min(r1, s + _CHUNK_ROWS)
                total += np.sum(
                    _POPCOUNT[rows[s:e, c0] & mask], dtype=np.uint64,
                )
            return total

        for s in range(r0, r1, _CHUNK_ROWS):
            e = min(r1, s + _CHUNK_ROWS)
            total += np.sum(
                _POPCOUNT[rows[s:e, c0] & first_mask], dtype=np.uint64,
            )
            total += np.sum(
                _POPCOUNT[rows[s:e, c1] & last_mask], dtype=np.uint64,
            )
            if c1 > c0 + 1:
                total += np.sum(
                    _POPCOUNT[rows[s:e, c0 + 1:c1]], dtype=np.uint64,
                )
        return total

    def _count_box(self, box: tuple[int, int, int, int]) -> int:
        y0, y1, x0, x1 = box
        if y1 <= y0 or x1 <= x0:
            return 0
        by0, _by1, bx0, _bx1 = self._bbox
        r0 = y0 - by0
        r1 = y1 - by0
        base_byte = bx0 // 8
        b0 = x0 // 8
        b1 = (x1 - 1) // 8
        c0 = b0 - base_byte
        c1 = b1 - base_byte
        total = self._count_byte_range(
            self._rows, c0, c1,
            _first_byte_mask(x0), _last_byte_mask(x1),
            r0, r1,
        )
        return int(total)

    def _validate_box_against(self, box, name="box"):
        parsed = _validate_box(box, name)
        _check_contained(parsed, self._bbox, name)
        return parsed

    def count(self, box=None) -> int:
        """Count valid bits inside global ``box`` (default: whole bbox)."""
        if box is None:
            box = self._bbox
        else:
            box = self._validate_box_against(box)
        return self._count_box(box)

    # ------------------------------------------------------------------
    # Intersections
    # ------------------------------------------------------------------
    def _validate_other_and_box(self, other, box):
        if not isinstance(other, PackedPhotometricMask):
            raise TypeError(
                "other must be a PackedPhotometricMask, got "
                f"{type(other).__name__}"
            )
        parsed = _validate_box(box)
        _check_contained(parsed, self._bbox)
        _check_contained(parsed, other._bbox)
        return parsed

    def intersection_count(self, other, box) -> int:
        """Count bits set in both masks inside global ``box``.

        Operates on packed bytes only, using global byte alignment and exact
        first/last bit masks (including the same-byte case).
        """
        y0, y1, x0, x1 = self._validate_other_and_box(other, box)
        if y1 <= y0 or x1 <= x0:
            return 0

        sy0 = self._bbox[0]
        oy0 = other._bbox[0]
        sbase = self._bbox[2] // 8
        obase = other._bbox[2] // 8
        b0 = x0 // 8
        b1 = (x1 - 1) // 8
        sc0 = b0 - sbase
        sc1 = b1 - sbase
        oc0 = b0 - obase
        oc1 = b1 - obase

        first = _first_byte_mask(x0)
        last = _last_byte_mask(x1)
        n_bytes = b1 - b0 + 1
        total = np.uint64(0)

        for gy in range(y0, y1, _CHUNK_ROWS):
            ge = min(y1, gy + _CHUNK_ROWS)
            n = ge - gy
            s_rows = self._rows[gy - sy0:gy - sy0 + n, sc0:sc1 + 1]
            o_rows = other._rows[gy - oy0:gy - oy0 + n, oc0:oc1 + 1]
            both = s_rows & o_rows

            if n_bytes == 1:
                mask = np.uint8(int(first) & int(last))
                total += np.sum(
                    _POPCOUNT[both[:, 0] & mask], dtype=np.uint64,
                )
            else:
                total += np.sum(
                    _POPCOUNT[both[:, 0] & first], dtype=np.uint64,
                )
                total += np.sum(
                    _POPCOUNT[both[:, n_bytes - 1] & last], dtype=np.uint64,
                )
                if n_bytes > 2:
                    total += np.sum(
                        _POPCOUNT[both[:, 1:n_bytes - 1]], dtype=np.uint64,
                    )
            both = None
        return int(total)

    def intersection_mask(self, other, box) -> np.ndarray:
        """Return an independent C-contiguous bool array of ``box``.

        Only the packed bytes covering the requested box are unpacked; bit
        padding is removed by taking exactly ``box`` columns.  The result
        never aliases internal storage or the other mask.
        """
        y0, y1, x0, x1 = self._validate_other_and_box(other, box)
        height = y1 - y0
        width = x1 - x0
        out = np.empty((height, width), dtype=np.bool_, order="C")
        if height == 0 or width == 0:
            return out

        sy0 = self._bbox[0]
        oy0 = other._bbox[0]
        sbase = self._bbox[2] // 8
        obase = other._bbox[2] // 8
        b0 = x0 // 8
        b1 = (x1 - 1) // 8
        sc0 = b0 - sbase
        sc1 = b1 - sbase
        oc0 = b0 - obase
        oc1 = b1 - obase
        start_bit = x0 % 8
        stop_bit = start_bit + width

        for gy in range(y0, y1, _CHUNK_ROWS):
            ge = min(y1, gy + _CHUNK_ROWS)
            n = ge - gy
            s_rows = self._rows[gy - sy0:gy - sy0 + n, sc0:sc1 + 1]
            o_rows = other._rows[gy - oy0:gy - oy0 + n, oc0:oc1 + 1]
            both = s_rows & o_rows
            bits = np.unpackbits(both, axis=1, bitorder="little")
            out[gy - y0:gy - y0 + n, :] = bits[:, start_bit:stop_bit]
            both = bits = None
        return out
