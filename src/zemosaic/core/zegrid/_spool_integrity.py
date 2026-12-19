"""ZM-RAM-01 W2 R2b1 — isolated per-block spool payload integrity receipt.

Stand-alone, private building block: a single-writer, memory-bounded receipt
table that proves the exact bytes handed to the A1 windowed writer, verifiable
later on already-sliced read views (strided rows, read-only, memmap) before
reduction support. It is deliberately NOT wired to the engine here (the wiring,
budget-by-real-margin, attempt/cell/file binding, pre-abort guard, and
translation to ``ExternalPayloadIntegrityError`` are R2b2).

Guarantees / constraints:
* Only Python standard library + NumPy; NO import of the engine, no persistent
  data, no payload concatenation, no full-block ``tobytes``/``np.asarray``
  copy, no cache, registry or global state.
* ``record`` may be called in any original-index order, exactly once per index,
  after the frame is fully written; ``seal`` requires every frame; ``verify``
  recomputes all N receipts per call on one global block rectangle.
* Hashing feeds ``hashlib.sha256`` row by row via ``memoryview`` so no whole
  block is ever materialised; NaN payload and sign zero are preserved (raw
  bytes).
* ``required_bytes`` returns the exact variable storage ``32*N*B + N`` plus a
  65536-byte fixed control/hash-per-line provision (a design provision, not an
  RSS guarantee).
* ``ReceiptError(ValueError)`` for geometry/state/type/shape/divergence;
  ``MemoryError`` for a strictly insufficient budget, raised BEFORE any
  allocation (equality is admitted).

Input-reference release (R2b1 rework-1):
* On ANY failure of ``record``/``verify`` (shape/type/state error, divergent
  byte, non-contiguous row, or an error in an internal helper), the module's OWN
  stack frames clear their references to the caller-provided buffers before the
  exception escapes (``finally``-based clearing in the public methods and in
  every helper that touches the arrays, including row views and closures/loop
  aliases). A retained exception therefore does NOT keep the caller's arrays
  alive: after the caller drops its own references and runs ``gc.collect()``,
  the arrays become collectable even while the exception object is still held.
* The module never clears or mutates CALLER frames; it only clears its own
  frame locals.
* Caller limits (documented): the caller owns the buffers it passes in and must
  drop its own references to free them; the module cannot and does not free or
  copy them, and it cannot undo a reference the caller itself keeps. This
  module keeps no module-level reference to any payload buffer.
"""

from __future__ import annotations

import hashlib
import struct
import sys

import numpy as np

__all__ = ["ReceiptError", "required_bytes", "ReceiptTable"]

_UINT64_MAX = (1 << 64) - 1
_FIXED_PROVISION = 65536
_HEADER_PREFIX = b"ZMA1R2-v1"
_DTYPE_BYTES = np.dtype(np.float32).str.encode("ascii")


class ReceiptError(ValueError):
    """Invalid geometry/state/type/shape, or a receipt divergence."""


def _require_uint(name, value, *, allow_zero):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ReceiptError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value < 0 or value > _UINT64_MAX:
        raise ReceiptError(f"{name} out of uint64 range: {value}")
    if value == 0 and not allow_zero:
        raise ReceiptError(f"{name} must be non-zero")
    return value


def _require_rect(name, rect):
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        raise ReceiptError(f"{name} must be a (y0, y1, x0, x1) tuple")
    vals = tuple(
        _require_uint(f"{name}[{i}]", v, allow_zero=True) for i, v in enumerate(rect)
    )
    y0, y1, x0, x1 = vals
    if y0 >= y1 or x0 >= x1:
        raise ReceiptError(f"{name} must be a non-empty half-open rectangle")
    return vals


def _ceil_div(a, b):
    return -(-a // b)


def _validate_args(n_frames, channels, interior, expanded, block_hw):
    n = _require_uint("n_frames", n_frames, allow_zero=False)
    c = _require_uint("channels", channels, allow_zero=False)
    iy = _require_rect("interior", interior)
    ey = _require_rect("expanded", expanded)
    iy0, iy1, ix0, ix1 = iy
    ey0, ey1, ex0, ex1 = ey
    if not (ey0 <= iy0 and iy1 <= ey1 and ex0 <= ix0 and ix1 <= ex1):
        raise ReceiptError("expanded must contain interior")
    if not isinstance(block_hw, (tuple, list)) or len(block_hw) != 2:
        raise ReceiptError("block_hw must be a (h, w) tuple")
    bh = _require_uint("block_hw[0]", block_hw[0], allow_zero=False)
    bw = _require_uint("block_hw[1]", block_hw[1], allow_zero=False)
    return n, c, iy, ey, (bh, bw)


def _block_grid(iy, block_hw):
    iy0, iy1, ix0, ix1 = iy
    bh, bw = block_hw
    height = iy1 - iy0
    width = ix1 - ix0
    nrow = _ceil_div(height, bh)
    ncol = _ceil_div(width, bw)
    return nrow, ncol, nrow * ncol


def _check_representable(name, value):
    if value > _UINT64_MAX or value > sys.maxsize:
        raise ReceiptError(f"{name} not representable: {value}")


def required_bytes(*, n_frames, channels, interior, expanded, block_hw) -> int:
    """Exact required storage: ``32*N*B + N`` variable + 65536 fixed provision."""
    n, c, iy, ey, (bh, bw) = _validate_args(
        n_frames, channels, interior, expanded, block_hw
    )
    nrow, ncol, B = _block_grid(iy, (bh, bw))
    _check_representable("n_frames*blocks", n * B)
    var = 32 * (n * B) + n
    _check_representable("variable storage", var)
    total = var + _FIXED_PROVISION
    _check_representable("required size", total)
    return int(total)


class ReceiptTable:
    """Single-writer, memory-bounded per-block receipt table (one Cell frame)."""

    def __init__(
        self,
        *,
        n_frames,
        channels,
        interior,
        expanded,
        block_hw,
        budget_bytes,
    ) -> None:
        n, c, iy, ey, (bh, bw) = _validate_args(
            n_frames, channels, interior, expanded, block_hw
        )
        budget = _require_uint("budget_bytes", budget_bytes, allow_zero=True)
        need = required_bytes(
            n_frames=n, channels=c, interior=iy, expanded=ey, block_hw=(bh, bw)
        )
        # Strictly-insufficient margin -> MemoryError BEFORE any allocation.
        if budget < need:
            raise MemoryError(
                f"budget_bytes {budget} < required {need} "
                "(margin strictly insufficient)"
            )
        self._n_frames = n
        self._channels = c
        self._interior = iy
        self._expanded = ey
        self._block_hw = (bh, bw)
        self._nrow, self._ncol, self._B = _block_grid(iy, (bh, bw))
        self._budget_bytes = int(budget)
        self._required_bytes = int(need)
        # Contiguous SHA256 table: 32 bytes per (frame, block); N validity bytes.
        self._table = bytearray(32 * (n * self._B))
        self._valid = bytearray(n)
        self._sealed = False
        self._closed = False

    # -- internals ----------------------------------------------------------
    def _rect_to_block(self, rect):
        y0, y1, x0, x1 = _require_rect("rect", rect)
        iy0, iy1, ix0, ix1 = self._interior
        bh, bw = self._block_hw
        if y0 < iy0 or y1 > iy1 or x0 < ix0 or x1 > ix1:
            raise ReceiptError("rect must lie inside interior")
        if (y0 - iy0) % bh != 0 or (x0 - ix0) % bw != 0:
            raise ReceiptError("rect is not anchored to the interior origin")
        r = (y0 - iy0) // bh
        c = (x0 - ix0) // bw
        if r >= self._nrow or c >= self._ncol:
            raise ReceiptError("rect block is out of range")
        if y1 != min(iy0 + (r + 1) * bh, iy1) or x1 != min(
            ix0 + (c + 1) * bw, ix1
        ):
            raise ReceiptError("rect does not match a block edge (last edge)")
        return r * self._ncol + c, (y1 - y0, x1 - x0)

    @staticmethod
    def _row_mv(arr, what):
        # Always releases ``arr`` (a per-row view that references the caller's
        # buffer) from THIS frame before any exception escapes, so a retained
        # exception cannot pin the caller's array via this frame.
        try:
            if not isinstance(arr, np.ndarray) or not arr.flags.c_contiguous:
                raise ReceiptError(f"{what} row is not a C-contiguous buffer")
            return memoryview(arr)
        finally:
            arr = None

    def _update_rows(self, digest, block, what):
        """Feed one plane in order; never materialize or retain its payload."""
        try:
            # A plain view preserves strides and read-only status, avoiding
            # memmap finalization for every row. Standard ndarray rows have
            # identical shape/strides, even when spaced or in reverse order.
            if type(block) is np.memmap:
                block = block.view(np.ndarray)
            if not block[0].flags.c_contiguous:
                raise ReceiptError(f"{what} row is not a C-contiguous buffer")
            update = digest.update
            for row in block:
                update(memoryview(row))
        finally:
            row = block = None

    def _hash_frame_region(self, index, y0, y1, x0, x1, image, weights, r0, c0):
        """Hash one block region of a full expanded frame (record path)."""
        try:
            bh = y1 - y0
            bw = x1 - x0
            nb_image = bh * bw * self._channels * 4
            nb_weights = bh * bw * 4
            if nb_image > _UINT64_MAX or nb_weights > _UINT64_MAX:
                raise ReceiptError("block payload size not representable")
            h = hashlib.sha256()
            h.update(_HEADER_PREFIX)
            h.update(struct.pack(">Q", len(_DTYPE_BYTES)))
            h.update(_DTYPE_BYTES)
            h.update(
                struct.pack(
                    ">8Q",
                    int(index),
                    int(y0),
                    int(y1),
                    int(x0),
                    int(x1),
                    int(self._channels),
                    int(nb_image),
                    int(nb_weights),
                )
            )
            if (type(image) in (np.ndarray, np.memmap)
                    and type(weights) in (np.ndarray, np.memmap)):
                self._update_rows(h, image[r0:r0 + bh, c0:c0 + bw, :], "image")
                self._update_rows(h, weights[r0:r0 + bh, c0:c0 + bw], "weights")
            else:
                # Preserve indexed access for custom array subclasses.
                for rr in range(bh):
                    h.update(self._row_mv(image[r0 + rr, c0 : c0 + bw, :], "image"))
                for rr in range(bh):
                    h.update(self._row_mv(weights[r0 + rr, c0 : c0 + bw], "weights"))
            return h.digest()
        finally:
            image = None
            weights = None

    def _hash_view_region(self, index, y0, y1, x0, x1, images, weights):
        """Hash one block region of pre-sliced (N,bh,bw,C)/(N,bh,bw) views."""
        try:
            bh = y1 - y0
            bw = x1 - x0
            nb_image = bh * bw * self._channels * 4
            nb_weights = bh * bw * 4
            if nb_image > _UINT64_MAX or nb_weights > _UINT64_MAX:
                raise ReceiptError("block payload size not representable")
            h = hashlib.sha256()
            h.update(_HEADER_PREFIX)
            h.update(struct.pack(">Q", len(_DTYPE_BYTES)))
            h.update(_DTYPE_BYTES)
            h.update(
                struct.pack(
                    ">8Q",
                    int(index),
                    int(y0),
                    int(y1),
                    int(x0),
                    int(x1),
                    int(self._channels),
                    int(nb_image),
                    int(nb_weights),
                )
            )
            if (type(images) in (np.ndarray, np.memmap)
                    and type(weights) in (np.ndarray, np.memmap)):
                self._update_rows(h, images[index], "image")
                self._update_rows(h, weights[index], "weights")
            else:
                # Preserve indexed access for custom array subclasses.
                for rr in range(bh):
                    h.update(self._row_mv(images[index, rr, :, :], "image"))
                for rr in range(bh):
                    h.update(self._row_mv(weights[index, rr, :], "weights"))
            return h.digest()
        finally:
            images = None
            weights = None

    def _check_frame(self, index, image, weights):
        try:
            if not isinstance(image, np.ndarray) or not isinstance(
                weights, np.ndarray
            ):
                raise ReceiptError("record inputs must be numpy arrays")
            ey0, ey1, ex0, ex1 = self._expanded
            eyh = ey1 - ey0
            eyw = ex1 - ex0
            if image.shape != (eyh, eyw, self._channels):
                raise ReceiptError(
                    f"image shape {image.shape} != {(eyh, eyw, self._channels)}"
                )
            if weights.shape != (eyh, eyw):
                raise ReceiptError(
                    f"weights shape {weights.shape} != {(eyh, eyw)}"
                )
            for name, arr in (("image", image), ("weights", weights)):
                if arr.dtype != np.dtype(np.float32) or not arr.dtype.isnative:
                    raise ReceiptError(f"{name} must be native float32")
                if not arr.flags.c_contiguous:
                    raise ReceiptError(f"{name} must be C-contiguous")
        finally:
            # Release the buffers (and the loop alias ``arr``) from THIS frame
            # so a retained exception cannot pin them via this frame.
            image = None
            weights = None
            arr = None

    # -- lifecycle ----------------------------------------------------------
    def record(self, index, image, weights) -> None:
        """Record the receipt of one fully-written frame (any original index)."""
        try:
            if self._closed:
                raise ReceiptError("table is closed")
            if self._sealed:
                raise ReceiptError("table is already sealed")
            i = _require_uint("index", index, allow_zero=True)
            if i >= self._n_frames:
                raise ReceiptError(f"index {i} out of range [0, {self._n_frames})")
            if self._valid[i]:
                raise ReceiptError(f"frame index {i} already recorded")
            self._check_frame(i, image, weights)
            ey0, ex0 = self._expanded[0], self._expanded[2]
            iy0, iy1, ix0, ix1 = self._interior
            bh, bw = self._block_hw
            ncol = self._ncol
            for b in range(self._B):
                y0 = iy0 + (b // ncol) * bh
                y1 = min(y0 + bh, iy1)
                x0 = ix0 + (b % ncol) * bw
                x1 = min(x0 + bw, ix1)
                r0, c0 = y0 - ey0, x0 - ex0
                digest = self._hash_frame_region(
                    i, y0, y1, x0, x1, image, weights, r0, c0
                )
                off = (i * self._B + b) * 32
                self._table[off : off + 32] = digest
            # Validity is recorded only once the whole frame is complete.
            self._valid[i] = 1
            return None
        finally:
            image = None
            weights = None

    def seal(self) -> None:
        """Require every frame recorded; forbid any further record."""
        if self._closed:
            raise ReceiptError("table is closed")
        if self._sealed:
            raise ReceiptError("table is already sealed")
        for i in range(self._n_frames):
            if not self._valid[i]:
                raise ReceiptError(f"cannot seal: frame index {i} not recorded")
        self._sealed = True
        return None

    def verify(self, rect, images, weights) -> None:
        """Recompute all N receipts for one global block rectangle and compare."""
        try:
            if self._closed:
                raise ReceiptError("table is closed")
            if not self._sealed:
                raise ReceiptError("table is not sealed")
            block_index, (blk_bh, blk_bw) = self._rect_to_block(rect)
            if not isinstance(images, np.ndarray) or not isinstance(
                weights, np.ndarray
            ):
                raise ReceiptError("verify inputs must be ndarray/memmap")
            if images.shape != (self._n_frames, blk_bh, blk_bw, self._channels):
                raise ReceiptError(
                    f"images shape {images.shape} != "
                    f"{(self._n_frames, blk_bh, blk_bw, self._channels)}"
                )
            if weights.shape != (self._n_frames, blk_bh, blk_bw):
                raise ReceiptError(
                    f"weights shape {weights.shape} != "
                    f"{(self._n_frames, blk_bh, blk_bw)}"
                )
            for name, arr in (("images", images), ("weights", weights)):
                if arr.dtype != np.dtype(np.float32) or not arr.dtype.isnative:
                    raise ReceiptError(f"{name} must be native float32")
            y0, y1, x0, x1 = _require_rect("rect", rect)
            for n in range(self._n_frames):
                digest = self._hash_view_region(
                    n, y0, y1, x0, x1, images, weights
                )
                off = (n * self._B + block_index) * 32
                if self._table[off : off + 32] != digest:
                    raise ReceiptError(
                        f"payload integrity divergence at frame {n}, "
                        f"block {block_index}"
                    )
            return None
        finally:
            # Release the buffers (and the loop alias ``arr``) from THIS frame
            # so a retained exception cannot pin them via this frame.
            images = None
            weights = None
            arr = None

    def digest_at(self, index, rect) -> bytes:
        """Return the stored 32-byte receipt for one (frame, block), after seal."""
        if self._closed:
            raise ReceiptError("table is closed")
        if not self._sealed:
            raise ReceiptError("table is not sealed")
        i = _require_uint("index", index, allow_zero=True)
        if i >= self._n_frames:
            raise ReceiptError(f"index {i} out of range [0, {self._n_frames})")
        block_index, _ = self._rect_to_block(rect)
        off = (i * self._B + block_index) * 32
        return bytes(self._table[off : off + 32])

    def close(self) -> None:
        """Idempotent release; forbids record/seal/verify/digest_at."""
        self._closed = True
        self._table = None
        self._valid = None
        return None

    # -- read-only introspection (no buffers pinned) ------------------------
    @property
    def sealed(self) -> bool:
        return bool(self._sealed)

    @property
    def closed(self) -> bool:
        return bool(self._closed)