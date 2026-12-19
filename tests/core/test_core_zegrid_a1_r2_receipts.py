"""ZM-RAM-01-W2-20261218 R2b1 — adversarial conformance tests for the frozen
``zemosaic.core.zegrid._spool_integrity`` receipt contract.

The contract is fixed in
``.a2a-reports/ZM-RAM01-W2-20261218.junior.resume/R2b1.md`` and is NOT read
from the implementation: this suite is written purely from the contract text.
The implementation module is imported locally inside a fixture so that
``pytest --collect-only`` works without the delivery; no ``skip`` /
``importorskip`` is used. The suite is executed by Junior against the
delivery; this session never imports, reads or runs the implementation.

Oracle: the expected block digest is re-derived here from the exact contract
encoding (sha256 over ``b'ZMA1R2-v1'`` + ``>Q`` dtype-bytes length +
``np.dtype(np.float32).str`` + ``>8Q`` (index, y0, y1, x0, x1, C,
nb_image_bytes, nb_weight_bytes) + image bytes HWC C-order + weight bytes HW
C-order, hashed line-by-line via memoryview). ``tobytes()`` is used only on
tiny witnesses. NaN payload and -0.0 sign bits are preserved (raw bytes).

Run (once, tiny tmp fixtures, low RAM):
    PYTHONPATH=src:tests/core OPENBLAS_NUM_THREADS=1 \
        .venv/bin/python -B -m pytest -p no:cacheprovider \
        tests/core/test_core_zegrid_a1_r2_receipts.py

No product integration, no engine access, no existing-file edit, no commit.
"""

from __future__ import annotations

import gc
import hashlib
import struct
import weakref
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Independent oracle (contract-derived; never imports the implementation)
# ---------------------------------------------------------------------------

_DTYPE_BYTES = np.dtype(np.float32).str.encode("ascii")
_PROVISION_BYTES = 65536  # fixed control / per-row hashing provision


def _plan_blocks(interior, block_hw):
    """Regular tiling anchored at the interior origin, y then x, last edge
    truncated. Returns the global half-open block rectangles in y-then-x
    order (block index = r * ncols + c)."""
    iy0, iy1, ix0, ix1 = (int(v) for v in interior)
    bh, bw = (int(v) for v in block_hw)
    blocks = []
    for y0 in range(iy0, iy1, bh):
        y1 = min(y0 + bh, iy1)
        for x0 in range(ix0, ix1, bw):
            x1 = min(x0 + bw, ix1)
            blocks.append((y0, y1, x0, x1))
    return blocks


def _required_formula(n_frames, channels, interior, block_hw):
    """Contract formula: 32*N*B + N variable storage + fixed provision."""
    n = int(n_frames)
    c = int(channels)
    iy0, iy1, ix0, ix1 = (int(v) for v in interior)
    bh, bw = (int(v) for v in block_hw)
    b = -(-(iy1 - iy0) // bh) * -(-(ix1 - ix0) // bw)  # ceil * ceil
    return 32 * n * b + n + _PROVISION_BYTES


def _oracle_digest(index, rect, channels, img_block, wgt_block):
    """Expected SHA-256 for one (frame index, plan block) receipt.

    ``img_block`` (bh, bw, C) and ``wgt_block`` (bh, bw) may be any float32
    views whose ROWS are C-contiguous (strided rows / read-only allowed);
    each row is hashed via memoryview, so no payload concatenation happens.
    NaN payload and -0.0 sign bits are preserved (raw bytes).
    """
    y0, y1, x0, x1 = (int(v) for v in rect)
    bh = y1 - y0
    bw = x1 - x0
    c = int(channels)
    h = hashlib.sha256()
    h.update(b"ZMA1R2-v1")
    h.update(struct.pack(">Q", len(_DTYPE_BYTES)))
    h.update(_DTYPE_BYTES)
    h.update(
        struct.pack(
            ">8Q",
            int(index), y0, y1, x0, x1, c,
            bh * bw * c * 4,  # image bytes of the block
            bh * bw * 4,      # weight bytes of the block
        )
    )
    for r in range(bh):
        h.update(memoryview(img_block[r]).cast("B"))
    for r in range(bh):
        h.update(memoryview(wgt_block[r]).cast("B"))
    return h.digest()


def _frames(seed, n, c, eh, ew):
    """Deterministic expanded float32 frames with NaN / zeros / -0.0 bits."""
    rng = np.random.default_rng(seed)
    images = rng.standard_normal((n, eh, ew, c)).astype(np.float32)
    weights = rng.random((n, eh, ew)).astype(np.float32)
    images[0, 0, 0, 0] = np.nan
    images[-1, -1, -1, c - 1] = -0.0
    weights[0, 0, 0] = 0.0
    weights[-1, -1, -1] = -0.0
    return images, weights


# ---------------------------------------------------------------------------
# Local import of the delivery (fixture only -> isolated collection)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def integrity():
    from zemosaic.core.zegrid import _spool_integrity as _si

    return _si


# ---------------------------------------------------------------------------
# Oracle self-consistency (runs without the delivery)
# ---------------------------------------------------------------------------

def test_oracle_layout_matches_manual_bytes():
    """The oracle equals a hand-built sha256 over the exact contract byte
    layout on a tiny mono witness (tobytes allowed on tiny witness only)."""
    index, rect, c = 2, (5, 6, 7, 8), 1
    img = np.array([[[1.5]]], dtype=np.float32)
    wgt = np.array([[2.5]], dtype=np.float32)
    bh = bw = 1
    manual = (
        b"ZMA1R2-v1"
        + struct.pack(">Q", len(_DTYPE_BYTES))
        + _DTYPE_BYTES
        + struct.pack(">8Q", index, 5, 6, 7, 8, c, bh * bw * c * 4, bh * bw * 4)
        + img.tobytes()
        + wgt.tobytes()
    )
    assert _oracle_digest(index, rect, c, img, wgt) == hashlib.sha256(manual).digest()


def test_oracle_layout_rgb_and_truncated_block():
    """RGB block and a truncated (bh=1, bw=3) block: manual bytes match."""
    for c, rect, shape, wshape in (
        (3, (2, 4, 6, 8), (2, 2, 3), (2, 2)),
        (1, (4, 5, 6, 9), (1, 3, 1), (1, 3)),
    ):
        img = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        wgt = np.arange(np.prod(wshape), dtype=np.float32).reshape(wshape)
        y0, y1, x0, x1 = rect
        bh, bw = y1 - y0, x1 - x0
        manual = (
            b"ZMA1R2-v1"
            + struct.pack(">Q", len(_DTYPE_BYTES))
            + _DTYPE_BYTES
            + struct.pack(">8Q", 0, y0, y1, x0, x1, c, bh * bw * c * 4, bh * bw * 4)
            + img.tobytes()
            + wgt.tobytes()
        )
        assert _oracle_digest(0, rect, c, img, wgt) == hashlib.sha256(manual).digest()


def test_oracle_line_by_line_equals_concatenated_bytes():
    """Line-by-line memoryview hashing equals one-shot concatenation."""
    img = np.arange(2 * 2 * 3, dtype=np.float32).reshape(2, 2, 3)
    wgt = np.arange(2 * 2, dtype=np.float32).reshape(2, 2)
    rect = (0, 2, 0, 2)
    manual = (
        b"ZMA1R2-v1"
        + struct.pack(">Q", len(_DTYPE_BYTES))
        + _DTYPE_BYTES
        + struct.pack(">8Q", 0, 0, 2, 0, 2, 3, 2 * 2 * 3 * 4, 2 * 2 * 4)
        + img.tobytes()
        + wgt.tobytes()
    )
    assert _oracle_digest(0, rect, 3, img, wgt) == hashlib.sha256(manual).digest()


def test_oracle_preserves_nan_and_signed_zero_bits():
    """-0.0 vs +0.0 differ; NaN payload hashes from raw bytes."""
    rect = (0, 1, 0, 1)
    zero = np.array([[[0.0]]], dtype=np.float32)
    nzero = np.array([[[-0.0]]], dtype=np.float32)
    assert _oracle_digest(0, rect, 1, zero, zero) != _oracle_digest(0, rect, 1, nzero, zero)
    nan_a = np.array([[[np.nan]]], dtype=np.float32)
    nan_b = np.array([[[np.nan]]], dtype=np.float32)
    assert _oracle_digest(0, rect, 1, nan_a, zero) == _oracle_digest(0, rect, 1, nan_b, zero)


def test_oracle_plan_blocks_tiling():
    """Block plan: anchored at interior origin, y then x, edges truncated."""
    assert _plan_blocks((0, 5, 0, 7), (2, 3)) == [
        (0, 2, 0, 3), (0, 2, 3, 6), (0, 2, 6, 7),
        (2, 4, 0, 3), (2, 4, 3, 6), (2, 4, 6, 7),
        (4, 5, 0, 3), (4, 5, 3, 6), (4, 5, 6, 7),
    ]
    assert len(_plan_blocks((2, 4, 2, 6), (2, 2))) == 2
    assert _plan_blocks((2, 4, 2, 6), (2, 2)) == [(2, 4, 2, 4), (2, 4, 4, 6)]


def test_oracle_required_formula_ceil_product():
    assert _required_formula(3, 1, (0, 4, 0, 6), (2, 2)) == 32 * 3 * 6 + 3 + 65536
    assert _required_formula(2, 3, (2, 6, 3, 9), (2, 3)) == 32 * 2 * 4 + 2 + 65536
    assert _required_formula(1, 1, (0, 1, 0, 1), (2, 2)) == 32 * 1 * 1 + 1 + 65536


# ---------------------------------------------------------------------------
# required_bytes — exact formula and validation
# ---------------------------------------------------------------------------

def test_required_bytes_exact_formula(integrity):
    assert integrity.required_bytes(
        n_frames=3, channels=1, interior=(0, 4, 0, 6), expanded=(0, 4, 0, 6),
        block_hw=(2, 2),
    ) == 32 * 3 * 6 + 3 + 65536
    assert integrity.required_bytes(
        n_frames=2, channels=3, interior=(2, 6, 3, 9), expanded=(0, 8, 0, 11),
        block_hw=(2, 3),
    ) == 32 * 2 * 4 + 2 + 65536
    assert integrity.required_bytes(
        n_frames=1, channels=1, interior=(0, 1, 0, 1), expanded=(0, 1, 0, 1),
        block_hw=(2, 2),
    ) == 32 + 1 + 65536


def test_required_bytes_independent_of_halo(integrity):
    """expanded only bounds the interior; the required bytes do not depend on
    the halo (non-consumed halo is excluded)."""
    base = dict(n_frames=4, channels=3, interior=(2, 10, 3, 11), block_hw=(3, 4))
    tight = integrity.required_bytes(expanded=(2, 10, 3, 11), **base)
    halo = integrity.required_bytes(expanded=(0, 12, 0, 14), **base)
    assert tight == halo == 32 * 4 * 6 + 4 + 65536


def test_required_bytes_accepts_numpy_ints(integrity):
    val = integrity.required_bytes(
        n_frames=np.int64(3), channels=np.int64(1),
        interior=(np.int64(0), np.int64(4), np.int64(0), np.int64(6)),
        expanded=(0, 4, 0, 6), block_hw=(np.int64(2), np.int64(2)),
    )
    assert val == 32 * 3 * 6 + 3 + 65536


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_frames=0, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=-1, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=True, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2.5, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames="3", channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=0, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=True, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=1, interior=(0, 0, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 0), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=1, interior=(4, 0, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4), block_hw=(2, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4, 0), block_hw=(2, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(0, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 0)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(-1, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(True, 2)),
        dict(n_frames=2, channels=1, interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2,)),
    ],
)
def test_required_bytes_rejects_invalid_geometry(integrity, kwargs):
    with pytest.raises(integrity.ReceiptError):
        integrity.required_bytes(**kwargs)


@pytest.mark.parametrize(
    "expanded",
    [
        (0, 3, 0, 4),   # ey1 < iy1
        (1, 4, 0, 4),   # ey0 > iy0
        (0, 4, 0, 3),   # ex1 < ix1
        (0, 4, 1, 4),   # ex0 > ix0
        (-1, 3, 0, 4),  # negative coordinate, still not containing interior
    ],
)
def test_required_bytes_expanded_must_contain_interior(integrity, expanded):
    with pytest.raises(integrity.ReceiptError):
        integrity.required_bytes(
            n_frames=2, channels=1, interior=(0, 4, 0, 4),
            expanded=expanded, block_hw=(2, 2),
        )


def test_required_bytes_rejects_non_representable_sizes(integrity):
    # 32 * 2**40 * 2**80 far exceeds uint64 and sys.maxsize.
    with pytest.raises(integrity.ReceiptError):
        integrity.required_bytes(
            n_frames=2 ** 40, channels=1,
            interior=(0, 2 ** 40, 0, 2 ** 40),
            expanded=(0, 2 ** 40, 0, 2 ** 40),
            block_hw=(1, 1),
        )
    # n_frames beyond uint64 bound is refused.
    with pytest.raises(integrity.ReceiptError):
        integrity.required_bytes(
            n_frames=2 ** 64, channels=1,
            interior=(0, 4, 0, 4), expanded=(0, 4, 0, 4), block_hw=(2, 2),
        )


# ---------------------------------------------------------------------------
# ReceiptTable — budget gate
# ---------------------------------------------------------------------------

def test_table_budget_equality_accepted(integrity):
    table = integrity.ReceiptTable(
        n_frames=3, channels=1, interior=(0, 4, 0, 6), expanded=(0, 4, 0, 6),
        block_hw=(2, 2), budget_bytes=32 * 3 * 6 + 3 + 65536,
    )
    table.close()


def test_table_budget_insufficient_raises_memory_error(integrity):
    required = 32 * 3 * 6 + 3 + 65536
    for shortfall in (1, required):
        with pytest.raises(MemoryError):
            integrity.ReceiptTable(
                n_frames=3, channels=1, interior=(0, 4, 0, 6),
                expanded=(0, 4, 0, 6), block_hw=(2, 2),
                budget_bytes=required - shortfall,
            )


def test_table_budget_type_validation(integrity):
    with pytest.raises(integrity.ReceiptError):
        integrity.ReceiptTable(
            n_frames=3, channels=1, interior=(0, 4, 0, 6),
            expanded=(0, 4, 0, 6), block_hw=(2, 2), budget_bytes=True,
        )
    with pytest.raises(integrity.ReceiptError):
        integrity.ReceiptTable(
            n_frames=3, channels=1, interior=(0, 4, 0, 6),
            expanded=(0, 4, 0, 6), block_hw=(2, 2), budget_bytes=12.5,
        )


def test_table_constructor_geometry_validation(integrity):
    with pytest.raises(integrity.ReceiptError):
        integrity.ReceiptTable(
            n_frames=3, channels=1, interior=(0, 0, 0, 6),
            expanded=(0, 4, 0, 6), block_hw=(2, 2), budget_bytes=2 ** 20,
        )


# ---------------------------------------------------------------------------
# ReceiptTable — record
# ---------------------------------------------------------------------------

def _make_table(integrity, tmp_path=None, n=5, c=3, interior=(2, 10, 3, 11),
                expanded=(0, 12, 0, 14), block_hw=(3, 4)):
    table = integrity.ReceiptTable(
        n_frames=n, channels=c, interior=interior, expanded=expanded,
        block_hw=block_hw,
        budget_bytes=integrity.required_bytes(
            n_frames=n, channels=c, interior=interior, expanded=expanded,
            block_hw=block_hw,
        ),
    )
    return table


def test_record_any_order_then_seal(integrity):
    n, c = 5, 3
    eh, ew = 12, 14
    table = _make_table(integrity, n=n, c=c)
    images, weights = _frames(7, n, c, eh, ew)
    order = [4, 0, 3, 1, 2]
    for i in order:
        table.record(i, images[i], weights[i])
    assert table.seal() is None


def test_record_index_validation(integrity):
    n, c = 4, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    images, weights = _frames(11, n, c, eh, ew)
    for bad in (True, -1, n, n + 1, 1.5, "1"):
        with pytest.raises(integrity.ReceiptError):
            table.record(bad, images[0], weights[0])
    table.close()


def test_record_duplicate_index_rejected(integrity):
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    images, weights = _frames(13, n, c, eh, ew)
    table.record(0, images[0], weights[0])
    with pytest.raises(integrity.ReceiptError):
        table.record(0, images[0], weights[0])
    table.close()


@pytest.mark.parametrize(
    "bad_img,bad_wgt",
    [
        (np.zeros((9, 8, 1), np.float32), np.zeros((8, 8), np.float32)),   # img h
        (np.zeros((8, 9, 1), np.float32), np.zeros((8, 8), np.float32)),   # img w
        (np.zeros((8, 8, 1), np.float32), np.zeros((8, 8, 1), np.float32)),  # wgt rank
        (np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32)),      # img rank
        (np.zeros((8, 8, 1), np.float64), np.zeros((8, 8), np.float32)),   # img dtype
        (np.zeros((8, 8, 1), np.float32), np.zeros((8, 8), np.int32)),     # wgt dtype
        (np.zeros((8, 8, 1), ">f4"), np.zeros((8, 8), np.float32)),        # non-native img
        (np.asfortranarray(np.zeros((8, 8, 1), np.float32)), np.zeros((8, 8), np.float32)),  # img non-C
        ([0.0] * 64, np.zeros((8, 8), np.float32)),                        # img not ndarray
    ],
)
def test_record_rejects_non_conforming_payloads(integrity, bad_img, bad_wgt):
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    with pytest.raises(integrity.ReceiptError):
        table.record(0, bad_img, bad_wgt)
    table.close()


def test_record_does_not_mutate_inputs(integrity):
    n, c = 2, 3
    eh, ew = 8, 10
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 10),
                        expanded=(0, 8, 0, 10), block_hw=(2, 2))
    images, weights = _frames(17, n, c, eh, ew)
    img_before = images[0].tobytes()
    wgt_before = weights[0].tobytes()
    table.record(0, images[0], weights[0])
    assert images[0].tobytes() == img_before
    assert weights[0].tobytes() == wgt_before
    table.close()


def test_record_no_retention_digest_fixed_at_record(integrity):
    """The table stores digests, not buffers: mutating the input after record
    must not change the receipt."""
    n, c = 2, 3
    eh, ew = 8, 10
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 10),
                        expanded=(0, 8, 0, 10), block_hw=(2, 2))
    images, weights = _frames(19, n, c, eh, ew)
    table.record(0, images[0], weights[0])
    images[0][:] = -123.0  # mutate after record
    weights[0][:] = 0.25
    table.record(1, images[1], weights[1])
    table.seal()
    # The receipts still match the ORIGINAL frame-0 bytes.
    images2, weights2 = _frames(19, n, c, eh, ew)
    block = _plan_blocks((0, 8, 0, 10), (2, 2))[0]
    by0, by1, bx0, bx1 = block
    assert table.digest_at(0, block) == _oracle_digest(
        0, block, c, images2[0, by0:by1, bx0:bx1, :], weights2[0, by0:by1, bx0:bx1]
    )
    table.close()


# ---------------------------------------------------------------------------
# ReceiptTable — seal state machine
# ---------------------------------------------------------------------------

def test_seal_requires_all_frames(integrity):
    n, c = 3, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    images, weights = _frames(23, n, c, eh, ew)
    table.record(0, images[0], weights[0])
    table.record(1, images[1], weights[1])
    with pytest.raises(integrity.ReceiptError):
        table.seal()
    table.close()


def test_seal_once_only_and_record_after_seal_rejected(integrity):
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    images, weights = _frames(29, n, c, eh, ew)
    table.record(0, images[0], weights[0])
    table.record(1, images[1], weights[1])
    assert table.seal() is None
    with pytest.raises(integrity.ReceiptError):
        table.seal()
    with pytest.raises(integrity.ReceiptError):
        table.record(0, images[0], weights[0])
    table.close()


def test_verify_and_digest_at_require_seal(integrity):
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    images, weights = _frames(31, n, c, eh, ew)
    table.record(0, images[0], weights[0])
    block = _plan_blocks((0, 8, 0, 8), (2, 2))[0]
    by0, by1, bx0, bx1 = block
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, images[:, by0:by1, bx0:bx1, :],
                     weights[:, by0:by1, bx0:bx1])
    with pytest.raises(integrity.ReceiptError):
        table.digest_at(0, block)
    table.close()


# ---------------------------------------------------------------------------
# ReceiptTable — verify
# ---------------------------------------------------------------------------

def _sealed_table(integrity, n=3, c=3, interior=(2, 10, 3, 11),
                  expanded=(0, 12, 0, 14), block_hw=(3, 4), seed=37):
    table = _make_table(integrity, n=n, c=c, interior=interior,
                        expanded=expanded, block_hw=block_hw)
    eh = expanded[1] - expanded[0]
    ew = expanded[3] - expanded[2]
    images, weights = _frames(seed, n, c, eh, ew)
    for i in range(n):
        table.record(i, images[i], weights[i])
    table.seal()
    return table, images, weights


def test_verify_all_blocks_after_seal(integrity):
    n, c = 3, 3
    interior, expanded, block_hw = (2, 10, 3, 11), (0, 12, 0, 14), (3, 4)
    table, images, weights = _sealed_table(integrity, n=n, c=c)
    for block in _plan_blocks(interior, block_hw):
        by0, by1, bx0, bx1 = block
        assert table.verify(
            block, images[:, by0:by1, bx0:bx1, :], weights[:, by0:by1, bx0:bx1]
        ) is None


def test_verify_readonly_views(integrity):
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    img_ro = images[:, by0:by1, bx0:bx1, :].view()
    img_ro.flags.writeable = False
    wgt_ro = weights[:, by0:by1, bx0:bx1].view()
    wgt_ro.flags.writeable = False
    assert table.verify(block, img_ro, wgt_ro) is None


def test_verify_strided_rows(integrity):
    """Rows spaced (every other row) while each row stays C-contiguous."""
    table, images, weights = _sealed_table(integrity)
    block = (2, 5, 3, 7)  # 3x4 block
    by0, by1, bx0, bx1 = block
    bh = by1 - by0
    bw = bx1 - bx0
    n = images.shape[0]
    c = images.shape[3]
    img_base = np.zeros((n, 2 * bh, bw, c), np.float32)
    wgt_base = np.zeros((n, 2 * bh, bw), np.float32)
    img_strided = img_base[:, ::2, :, :]
    wgt_strided = wgt_base[:, ::2, :]
    img_strided[:] = images[:, by0:by1, bx0:bx1, :]
    wgt_strided[:] = weights[:, by0:by1, bx0:bx1]
    assert not img_strided.flags.c_contiguous
    assert table.verify(block, img_strided, wgt_strided) is None


def test_verify_memmap_views(integrity, tmp_path):
    table, images, weights = _sealed_table(integrity)
    block = (2, 5, 3, 7)
    by0, by1, bx0, bx1 = block
    bh, bw = by1 - by0, bx1 - bx0
    n = images.shape[0]
    c = images.shape[3]
    img_path = tmp_path / "img.dat"
    wgt_path = tmp_path / "wgt.dat"
    img_mm = np.memmap(img_path, dtype=np.float32, mode="w+", shape=(n, bh, bw, c))
    wgt_mm = np.memmap(wgt_path, dtype=np.float32, mode="w+", shape=(n, bh, bw))
    img_mm[:] = images[:, by0:by1, bx0:bx1, :]
    wgt_mm[:] = weights[:, by0:by1, bx0:bx1]
    img_mm.flush()
    wgt_mm.flush()
    del img_mm, wgt_mm
    img_ro = np.memmap(img_path, dtype=np.float32, mode="r", shape=(n, bh, bw, c))
    wgt_ro = np.memmap(wgt_path, dtype=np.float32, mode="r", shape=(n, bh, bw))
    assert table.verify(block, img_ro, wgt_ro) is None


def test_verify_bit_flip_image_and_weights(integrity):
    """Isolated single-bit corruption of image AND weights is refused.

    The injection mutates one byte of an actual C-contiguous row
    (``target[0, 0]`` — no copy, the underlying payload is modified) and
    flips exactly ONE bit. verify succeeds before and after restoring, and
    raises ReceiptError for each isolated mutation.
    """
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    img_v = images[:, by0:by1, bx0:bx1, :]
    wgt_v = weights[:, by0:by1, bx0:bx1]
    assert table.verify(block, img_v, wgt_v) is None

    # Image only: flip exactly one bit in a contiguous row of frame 0.
    img_row = img_v[0, 0]  # (bw, C), C-contiguous row, no copy
    img_buf = memoryview(img_row).cast("B")
    img_original = img_buf[0]
    img_buf[0] ^= 0x01
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, img_v, wgt_v)
    img_buf[0] = img_original  # restore
    assert table.verify(block, img_v, wgt_v) is None
    del img_buf, img_row

    # Weights only: flip exactly one bit in a contiguous row of frame 0.
    wgt_row = wgt_v[0, 0]  # (bw,), C-contiguous row, no copy
    wgt_buf = memoryview(wgt_row).cast("B")
    wgt_original = wgt_buf[0]
    wgt_buf[0] ^= 0x01
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, img_v, wgt_v)
    wgt_buf[0] = wgt_original  # restore
    assert table.verify(block, img_v, wgt_v) is None
    del wgt_buf, wgt_row


def _capture_retained(fn, *args):
    """Call ``fn(*args)``; return ``(error_or_None, weakrefs_of_ndarray_args)``.

    The error (with its traceback) is RETURNED, never re-raised, and every
    reference this helper frame could hold (callable + argument tuple) is
    deleted before returning, so the helper itself cannot pin the payloads.
    Callers must delete their own references (and aliases) before asserting
    the weakrefs are dead — pytest.raises is never used here because its
    exc_info would capture the caller's locals.
    """
    refs = tuple(weakref.ref(a) for a in args if isinstance(a, np.ndarray))
    err = None
    try:
        fn(*args)
    except BaseException as exc:  # noqa: BLE001 - returned for inspection
        err = exc
    finally:
        del fn, args
    return err, refs


def test_no_retention_after_successful_record(integrity):
    """A successful record stores digests, not buffers: once the caller
    drops every reference (including aliases), the payload arrays are freed
    (weakref/gc) while the table remains fully usable."""
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    img0 = np.ascontiguousarray(
        np.arange(eh * ew * c, dtype=np.float32).reshape(eh, ew, c)
    )
    wgt0 = np.ascontiguousarray(
        np.arange(eh * ew, dtype=np.float32).reshape(eh, ew)
    )
    img_ref = weakref.ref(img0)
    wgt_ref = weakref.ref(wgt0)
    assert table.record(0, img0, wgt0) is None
    img_alias = img0  # aliases must be dropped too
    wgt_alias = wgt0
    del img0, wgt0, img_alias, wgt_alias
    gc.collect()
    assert img_ref() is None, "image retained by the table after record"
    assert wgt_ref() is None, "weights retained by the table after record"
    # The table is still usable: receipts are digests, not retained buffers.
    img1 = np.ascontiguousarray(np.ones((eh, ew, c), dtype=np.float32))
    wgt1 = np.ascontiguousarray(np.ones((eh, ew), dtype=np.float32))
    table.record(1, img1, wgt1)
    assert table.seal() is None
    table.close()


def test_bad_record_error_retains_no_payload(integrity):
    """A refused record must not retain the payload: with the ReceiptError
    AND its traceback kept alive, dropping every caller reference (and
    closing the table) frees both arrays (weakref/gc). Any buffer kept by
    the table or by the error would keep the weakrefs alive."""
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    bad_img = np.ascontiguousarray(np.zeros((eh, ew, c), dtype=np.float64))
    wgt = np.ascontiguousarray(np.zeros((eh, ew), dtype=np.float32))
    err, (img_ref, wgt_ref) = _capture_retained(table.record, 0, bad_img, wgt)
    assert isinstance(err, integrity.ReceiptError)
    assert err.__traceback__ is not None  # exception + traceback retained
    img_alias = bad_img
    wgt_alias = wgt
    table.close()
    del bad_img, wgt, img_alias, wgt_alias, table
    gc.collect()
    assert err is not None
    assert img_ref() is None, "image retained by the table or the error"
    assert wgt_ref() is None, "weights retained by the table or the error"


def test_verify_divergence_error_retains_no_views(integrity):
    """A diverging verify (corrupted byte) must not retain the read views:
    with the ReceiptError AND its traceback alive, dropping every caller
    reference to the views (and closing the table) frees them (weakref/gc).
    Any internal view or closure the implementation captured would keep the
    weakrefs alive."""
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    img_v = images[:, by0:by1, bx0:bx1, :]
    wgt_v = weights[:, by0:by1, bx0:bx1]
    assert table.verify(block, img_v, wgt_v) is None
    row = img_v[0, 0]  # contiguous row, no copy
    buf = memoryview(row).cast("B")
    original = buf[0]
    buf[0] ^= 0x01  # corrupt exactly one bit -> divergence
    err, (img_ref, wgt_ref) = _capture_retained(table.verify, block, img_v, wgt_v)
    buf[0] = original  # restore before any further use
    del buf, row
    assert isinstance(err, integrity.ReceiptError)
    assert err.__traceback__ is not None
    img_alias = img_v
    wgt_alias = wgt_v
    table.close()
    del img_v, wgt_v, img_alias, wgt_alias, table
    gc.collect()
    assert img_ref() is None, "image view retained by the verify error"
    assert wgt_ref() is None, "weights view retained by the verify error"


def test_late_verify_byte_divergence(integrity):
    """A byte flipped LATE (after seal) in the source is refused: digests
    are fixed at record time and verify recomputes from the current bytes.
    Restoring the byte makes verify succeed again."""
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    img_v = images[:, by0:by1, bx0:bx1, :]
    wgt_v = weights[:, by0:by1, bx0:bx1]
    assert table.verify(block, img_v, wgt_v) is None

    row = img_v[0, 0]
    buf = memoryview(row).cast("B")
    original = buf[0]
    buf[0] ^= 0x01  # late single-bit divergence, after seal
    del buf, row
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, img_v, wgt_v)

    row2 = img_v[0, 0]
    buf2 = memoryview(row2).cast("B")
    buf2[0] = original  # restore
    del buf2, row2
    assert table.verify(block, img_v, wgt_v) is None
    table.close()


@pytest.mark.parametrize(
    "bad_rect",
    [
        (2, 3, 3, 7),   # half block height
        (1, 4, 3, 7),   # offset block
        (4, 8, 3, 7),   # crosses block rows
        (2, 5, 3, 6),   # half block width
        (10, 13, 3, 7),  # outside interior
    ],
)
def test_verify_refuses_wrong_rectangle(integrity, bad_rect):
    table, images, weights = _sealed_table(integrity)
    by0, by1, bx0, bx1 = bad_rect
    with pytest.raises(integrity.ReceiptError):
        table.verify(
            bad_rect, images[:, by0:by1, bx0:bx1, :], weights[:, by0:by1, bx0:bx1]
        )


def test_verify_refuses_permuted_frame_order(integrity):
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    img_v = images[:, by0:by1, bx0:bx1, :].copy()
    wgt_v = weights[:, by0:by1, bx0:bx1].copy()
    img_v[0] = images[1, by0:by1, bx0:bx1, :]
    img_v[1] = images[0, by0:by1, bx0:bx1, :]
    wgt_v[0] = weights[1, by0:by1, bx0:bx1]
    wgt_v[1] = weights[0, by0:by1, bx0:bx1]
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, img_v, wgt_v)


def test_verify_recomputes_each_call(integrity):
    """verify is recomputed per call, never cached."""
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    img_v = images[:, by0:by1, bx0:bx1, :]
    wgt_v = weights[:, by0:by1, bx0:bx1]
    assert table.verify(block, img_v, wgt_v) is None
    img_v[0, 0, 0, 0] += 1.0
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, img_v, wgt_v)


@pytest.mark.parametrize(
    "img_view,wgt_view",
    [
        (np.zeros((3, 3, 4, 3), np.float64), None),  # float64 images
        (np.zeros((3, 3, 4, 3), np.int32), None),    # int images
        (np.zeros((3, 3, 4), np.float32), None),     # wrong image rank
        (np.zeros((3, 3, 4, 3, 1), np.float32), None),  # extra axis
    ],
)
def test_verify_rejects_bad_view_shapes_and_dtypes(integrity, img_view, wgt_view):
    table, images, weights = _sealed_table(integrity)
    block = (2, 5, 3, 7)
    by0, by1, bx0, bx1 = block
    if wgt_view is None:
        wgt_view = weights[:, by0:by1, bx0:bx1]
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, img_view, wgt_view)


def test_verify_rejects_non_contiguous_rows(integrity):
    """Each row must be C-contiguous; a channel-reversed view (rows not
    contiguous) is refused. The exact refusal type is not pinned by the
    contract; refusal itself is required."""
    table, images, weights = _sealed_table(integrity)
    block = (2, 5, 3, 7)
    by0, by1, bx0, bx1 = block
    img_v = images[:, by0:by1, bx0:bx1, :][:, :, :, ::-1]
    wgt_v = weights[:, by0:by1, bx0:bx1]
    with pytest.raises((integrity.ReceiptError, ValueError, TypeError)):
        table.verify(block, img_v, wgt_v)


def test_verify_truncated_edge_block(integrity):
    """The last edge block is truncated; its views have the truncated shape
    and its digest matches the oracle with the actual block size."""
    n, c = 3, 1
    interior, expanded, block_hw = (0, 5, 0, 7), (0, 7, 0, 9), (2, 3)
    table = _make_table(integrity, n=n, c=c, interior=interior,
                        expanded=expanded, block_hw=block_hw)
    eh = expanded[1] - expanded[0]
    ew = expanded[3] - expanded[2]
    images, weights = _frames(41, n, c, eh, ew)
    for i in range(n):
        table.record(i, images[i], weights[i])
    table.seal()
    edge = (4, 5, 6, 7)  # truncated: bh=1, bw=1
    by0, by1, bx0, bx1 = edge
    img_v = images[:, by0:by1, bx0:bx1, :]
    wgt_v = weights[:, by0:by1, bx0:bx1]
    assert img_v.shape == (n, 1, 1, c)
    assert table.verify(edge, img_v, wgt_v) is None
    assert table.digest_at(0, edge) == _oracle_digest(0, edge, c, img_v[0], wgt_v[0])


# ---------------------------------------------------------------------------
# ReceiptTable — digest_at
# ---------------------------------------------------------------------------

def test_digest_at_matches_oracle_and_is_stable(integrity):
    n, c = 3, 3
    interior, expanded, block_hw = (2, 10, 3, 11), (0, 12, 0, 14), (3, 4)
    table, images, weights = _sealed_table(integrity, n=n, c=c)
    for idx in range(n):
        for block in _plan_blocks(interior, block_hw):
            by0, by1, bx0, bx1 = block
            expected = _oracle_digest(
                idx, block, c,
                images[idx, by0:by1, bx0:bx1, :],
                weights[idx, by0:by1, bx0:bx1],
            )
            got = table.digest_at(idx, block)
            assert isinstance(got, bytes)
            assert len(got) == 32
            assert got == expected
            assert table.digest_at(np.int64(idx), block) == got  # stable, numpy idx


def test_digest_at_refuses_bad_index_and_rect(integrity):
    table, images, weights = _sealed_table(integrity)
    good = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    with pytest.raises(integrity.ReceiptError):
        table.digest_at(-1, good)
    with pytest.raises(integrity.ReceiptError):
        table.digest_at(3, good)  # n == 3
    with pytest.raises(integrity.ReceiptError):
        table.digest_at(0, (2, 3, 3, 7))  # not a plan block


# ---------------------------------------------------------------------------
# ReceiptTable — close
# ---------------------------------------------------------------------------

def test_close_idempotent_and_forbids_everything(integrity):
    n, c = 2, 1
    eh, ew = 8, 8
    table = _make_table(integrity, n=n, c=c, interior=(0, 8, 0, 8),
                        expanded=(0, 8, 0, 8), block_hw=(2, 2))
    images, weights = _frames(43, n, c, eh, ew)
    block = _plan_blocks((0, 8, 0, 8), (2, 2))[0]
    by0, by1, bx0, bx1 = block
    table.record(0, images[0], weights[0])  # incomplete table
    assert table.close() is None
    assert table.close() is None  # idempotent
    with pytest.raises(integrity.ReceiptError):
        table.record(1, images[1], weights[1])
    with pytest.raises(integrity.ReceiptError):
        table.seal()
    with pytest.raises(integrity.ReceiptError):
        table.verify(block, images[:, by0:by1, bx0:bx1, :],
                     weights[:, by0:by1, bx0:bx1])
    with pytest.raises(integrity.ReceiptError):
        table.digest_at(0, block)


def test_no_persistent_files(integrity, tmp_path, monkeypatch):
    """The receipt table is purely in-memory: no file is created anywhere."""
    monkeypatch.chdir(tmp_path)
    table, images, weights = _sealed_table(integrity)
    block = _plan_blocks((2, 10, 3, 11), (3, 4))[0]
    by0, by1, bx0, bx1 = block
    assert table.verify(block, images[:, by0:by1, bx0:bx1, :],
                        weights[:, by0:by1, bx0:bx1]) is None
    table.close()
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# End-to-end lifecycle
# ---------------------------------------------------------------------------

def test_full_lifecycle_rgb_asymmetric_halo(integrity):
    """End-to-end: N=4, RGB, asymmetric halo, out-of-order records, every
    block verified and digest-equal to the independent oracle."""
    n, c = 4, 3
    interior, expanded, block_hw = (2, 10, 3, 11), (0, 12, 0, 14), (3, 4)
    table = _make_table(integrity, n=n, c=c, interior=interior,
                        expanded=expanded, block_hw=block_hw)
    eh = expanded[1] - expanded[0]
    ew = expanded[3] - expanded[2]
    images, weights = _frames(47, n, c, eh, ew)
    for i in (3, 0, 2, 1):  # out of order
        table.record(i, images[i], weights[i])
    assert table.seal() is None
    blocks = _plan_blocks(interior, block_hw)
    assert len(blocks) == 6
    for block in blocks:
        by0, by1, bx0, bx1 = block
        assert table.verify(block, images[:, by0:by1, bx0:bx1, :],
                            weights[:, by0:by1, bx0:bx1]) is None
        for idx in range(n):
            assert table.digest_at(idx, block) == _oracle_digest(
                idx, block, c,
                images[idx, by0:by1, bx0:bx1, :],
                weights[idx, by0:by1, bx0:bx1],
            )
    table.close()
    assert table.close() is None  # idempotent after full lifecycle