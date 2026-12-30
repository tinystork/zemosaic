"""ZM-550-M3D7A — isolated ephemeral disk store for decoded, projected planes.

Covers :mod:`zemosaic.core.zegrid.photometric_projection_store` only:
projection_nbytes, ProjectionStore staging/publishing/capacity and
read_projection_crop cropping, plus a real multiprocessing spawn round trip.

No existing file is touched by this module.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import struct
import weakref

import numpy as np
import pytest

import zemosaic.core.zegrid.photometric_projection_store as pstore
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    ProjectionStore,
    ProjectionStoreError,
    projection_nbytes,
    read_projection_crop,
)

WORLD_SEED = 20261230


def _plane(h: int, w: int, *, seed: int = WORLD_SEED):
    rng = np.random.default_rng(seed)
    rgb = (rng.standard_normal((h, w, 3)) * 1000.0).astype(np.float32)
    valid = rng.random((h, w)) > 0.3
    return rgb, valid


def _bits(pattern: int) -> np.float32:
    return np.frombuffer(struct.pack("<I", int(pattern)), dtype=np.float32)[0]


# ---------------------------------------------------------------------------
# 1. projection_nbytes
# ---------------------------------------------------------------------------

def test_projection_nbytes_uses_python_int_and_positive_count():
    n = projection_nbytes((0, 4, 0, 6))
    assert type(n) is int
    assert n == 4 * 6 * 13


def test_projection_nbytes_negative_origins_ok():
    assert projection_nbytes((-5, -1, -3, 2)) == 4 * 5 * 13


def test_projection_nbytes_odd_sizes():
    assert projection_nbytes((1, 6, -2, 5)) == 5 * 7 * 13


@pytest.mark.parametrize(
    "bad",
    [
        (0, 1, 0),            # too few coordinates
        (0, 1, 0, 1, 2),      # too many
        (0, 0, 0, 1),         # empty height
        (0, 1, 5, 5),         # empty width
        (0, 1, True, 1),      # bool coordinate
        (0, 1, 0.5, 1),       # float coordinate
        ("0", 1, 0, 1),       # str coordinate
        None,
        "bbox",               # string of length 4 but non-integral items
    ],
)
def test_projection_nbytes_rejects_invalid(bad):
    with pytest.raises(ProjectionStoreError):
        projection_nbytes(bad)


# ---------------------------------------------------------------------------
# 2. Store lifecycle, staging and ref shape
# ---------------------------------------------------------------------------

def test_store_requires_existing_root_and_positive_max_bytes(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ProjectionStoreError):
        ProjectionStore(missing, max_bytes=100)
    for bad in (True, 0, -1, 2.5, "10"):
        with pytest.raises(ProjectionStoreError):
            ProjectionStore(tmp_path, max_bytes=bad)


def test_staged_bytes_property_and_abs_ref_fields(tmp_path):
    rgb, valid = _plane(4, 5)
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        assert store.staged_bytes == 0
        ref = store.stage(0, (0, 4, 0, 5), rgb, valid)
        assert isinstance(ref, ProjectionRef)
        assert os.path.isabs(ref.path)
        assert ref.index == 0
        assert ref.bbox == (0, 4, 0, 5)
        assert ref.nbytes == 4 * 5 * 13
        assert store.staged_bytes == ref.nbytes


def test_default_root_forbidden():
    import inspect

    sig = inspect.signature(ProjectionStore.__init__)
    assert sig.parameters["root"].default is inspect.Parameter.empty


# ---------------------------------------------------------------------------
# 3. Nonzero origins, odd sizes, strided sources; full and partial reads
# ---------------------------------------------------------------------------

def test_nonzero_origin_odd_size_strided_source_roundtrip(tmp_path):
    h, w = 7, 5
    big_rgb = np.empty((h, w * 3, 3), dtype=np.float32)
    big_valid = np.empty((h, w * 3), dtype=bool)
    rng = np.random.default_rng(7)
    big_rgb[...] = rng.standard_normal((h, w * 3, 3))
    big_valid[...] = rng.random((h, w * 3)) > 0.4
    # Strided source: column step 3 -> rows are not contiguous.
    src_rgb = big_rgb[:, ::3, :]
    src_valid = big_valid[:, ::3]
    assert not src_rgb.flags.c_contiguous
    assert not src_valid.flags.c_contiguous

    y0, y1, x0, x1 = 2, 2 + h, -4, -4 + w  # negative origin, odd-ish sizes
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(0, (y0, y1, x0, x1), src_rgb, src_valid)
        # Full plane read: exact bytes, bitwise identical.
        rgb2, valid2 = read_projection_crop(ref, (y0, y1, x0, x1))
        assert rgb2.view(np.uint32).tobytes() == src_rgb.view(np.uint32).tobytes()
        assert valid2.tobytes() == src_valid.tobytes()
        # Partial crop read: exact bytes for the sub-box only.
        sub_rgb, sub_valid = read_projection_crop(ref, (3, 6, -2, 0))
        exp_rgb = np.ascontiguousarray(src_rgb[1:4, 2:4, :])
        exp_valid = np.ascontiguousarray(src_valid[1:4, 2:4])
        assert sub_rgb.view(np.uint32).tobytes() == exp_rgb.view(np.uint32).tobytes()
        assert sub_valid.tobytes() == exp_valid.tobytes()


# ---------------------------------------------------------------------------
# 4. Bit patterns: NaN payloads, signed zeros, nonfinites
# ---------------------------------------------------------------------------

def test_preserves_nan_payload_signed_zero_nonfinite(tmp_path):
    patterns = [
        0x7F800001,  # quiet NaN, payload 1
        0xFF800001,  # quiet NaN, sign bit, payload 1
        0x7FC00000,  # qNaN with different payload
        0x7F800000,  # +inf
        0xFF800000,  # -inf
        0x80000000,  # -0.0
        0x00000000,  # +0.0
        0x3F800000,  # 1.0
        0xBF800000,  # -1.0
    ]
    arr = np.empty((1, len(patterns), 3), dtype=np.float32)
    for i, pat in enumerate(patterns):
        arr[0, i, :] = _bits(pat)
    valid = np.ones((1, len(patterns)), dtype=bool)

    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(0, (0, 1, 0, len(patterns)), arr, valid)
        rgb2, valid2 = read_projection_crop(ref, (0, 1, 0, len(patterns)))
    assert rgb2.view(np.uint32).tobytes() == arr.view(np.uint32).tobytes()
    assert valid2.tobytes() == valid.tobytes()
    # NaN payloads survive even though == is meaningless for NaN.
    assert np.array_equal(rgb2, arr, equal_nan=True)


# ---------------------------------------------------------------------------
# 5. Independent copies and read-after-mutation
# ---------------------------------------------------------------------------

def test_read_returns_owned_independent_copies(tmp_path):
    rgb, valid = _plane(3, 3)
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(0, (0, 3, 0, 3), rgb, valid)
        a1, v1 = read_projection_crop(ref, (0, 3, 0, 3))
        a2, v2 = read_projection_crop(ref, (0, 3, 0, 3))
        assert a1.flags.c_contiguous and a1.flags.writeable
        assert v1.flags.c_contiguous and v1.flags.writeable
        assert a1.flags.owndata and v1.flags.owndata
        a1[:] = -999.0
        v1[:] = False
        a3, v3 = read_projection_crop(ref, (0, 3, 0, 3))
        # Staged bytes are untouched; copies are independent of each other.
        assert a3.view(np.uint32).tobytes() == rgb.view(np.uint32).tobytes()
        assert v3.tobytes() == valid.tobytes()
        assert not np.array_equal(a3, a1)
        assert not np.array_equal(v3, v1)


def test_read_after_source_mutation(tmp_path):
    rgb, valid = _plane(4, 4)
    kept_rgb = rgb.copy()
    kept_valid = valid.copy()
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(1, (0, 4, 0, 4), rgb, valid)
        # Mutating the source after staging must not change stored bytes.
        rgb[:] = 0.0
        valid[:] = False
        rgb2, valid2 = read_projection_crop(ref, (0, 4, 0, 4))
        assert rgb2.view(np.uint32).tobytes() == kept_rgb.view(np.uint32).tobytes()
        assert valid2.tobytes() == kept_valid.tobytes()
        # Mutating a read result must not affect subsequent reads.
        rgb2[0, 0, 0] = -5.0
        rgb3, _ = read_projection_crop(ref, (0, 4, 0, 4))
        assert rgb3.view(np.uint32).tobytes() == kept_rgb.view(np.uint32).tobytes()


# ---------------------------------------------------------------------------
# 6. Validation: bounds, types, shapes, duplicates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_index",
    [True, -1, 2.5, "7", None],
)
def test_stage_rejects_bad_indices(tmp_path, bad_index):
    rgb, valid = _plane(1, 1)
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        with pytest.raises(ProjectionStoreError):
            store.stage(bad_index, (0, 1, 0, 1), rgb, valid)
        assert store.staged_bytes == 0


def test_stage_rejects_duplicate_index(tmp_path):
    rgb, valid = _plane(2, 2)
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(5, (0, 2, 0, 2), rgb, valid)
        assert store.staged_bytes == ref.nbytes
        with pytest.raises(ProjectionStoreError):
            store.stage(5, (0, 2, 0, 2), rgb, valid)
        assert store.staged_bytes == ref.nbytes  # no counter change


@pytest.mark.parametrize(
    "rgb,valid",
    [
        (np.zeros((2, 2), dtype=np.float64), np.ones((2, 2), dtype=bool)),  # rgb dtype
        (
            np.zeros((2, 2, 3), dtype=np.float32),
            np.zeros((2, 2), dtype=np.uint8),
        ),  # valid dtype
        (
            np.zeros((3, 3, 3), dtype=np.float32),
            np.ones((2, 2), dtype=bool),
        ),  # rgb shape
        (
            np.zeros((2, 2, 3), dtype=np.float32),
            np.ones((3, 3), dtype=bool),
        ),  # valid shape
    ],
)
def test_stage_rejects_wrong_rgb_dtype_and_shape(tmp_path, rgb, valid):
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        with pytest.raises(ProjectionStoreError):
            store.stage(0, (0, 2, 0, 2), rgb, valid)
        assert store.staged_bytes == 0


def test_stage_rejects_closed_store(tmp_path):
    store = ProjectionStore(tmp_path, max_bytes=10**6)
    store.close()
    rgb, valid = _plane(1, 1)
    with pytest.raises(ProjectionStoreError):
        store.stage(0, (0, 1, 0, 1), rgb, valid)
    store.close()  # idempotent


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (4, 9, -3, 1),     # starts above origin
        (5, 10, -3, 1),    # ends below y1
        (5, 9, -4, 1),     # starts left of x0
        (5, 9, -3, 2),     # ends right of x1
        (6, 6, -3, 1),     # empty height
        (5, 9, 0, 0),      # empty width
        (5, 9, -3, 1, 2),  # wrong length
        (True, 9, -3, 1),  # bool coord
        (5.0, 9, -3, 1),   # float coord
        (None, 9, -3, 1),
        "crop",
    ],
)
def test_read_rejects_invalid_or_noncontained_crops(tmp_path, bad_bbox):
    rgb, valid = _plane(4, 4)
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(0, (5, 9, -3, 1), rgb, valid)
        with pytest.raises(ProjectionStoreError):
            read_projection_crop(ref, bad_bbox)


def test_read_rejects_wrong_ref_type(tmp_path):
    with pytest.raises(ProjectionStoreError):
        read_projection_crop(("not", "a", "ref"), (0, 1, 0, 1))


# ---------------------------------------------------------------------------
# 7. Exact budget and one byte over
# ---------------------------------------------------------------------------

def test_exact_budget_ok_one_byte_over_rejected(tmp_path):
    one_rgb = np.zeros((1, 1, 3), dtype=np.float32)
    one_valid = np.ones((1, 1), dtype=bool)
    full = 1 * 1 * 13

    with ProjectionStore(tmp_path, max_bytes=full) as store:
        ref = store.stage(0, (0, 1, 0, 1), one_rgb, one_valid)
        assert store.staged_bytes == full
        with pytest.raises(ProjectionStoreError):
            store.stage(1, (0, 1, 0, 1), one_rgb, one_valid)
        assert store.staged_bytes == full  # no counter change
        rgb2, v2 = read_projection_crop(ref, (0, 1, 0, 1))
        assert rgb2.shape == (1, 1, 3) and v2.shape == (1, 1)

    with ProjectionStore(tmp_path, max_bytes=full - 1) as store:
        with pytest.raises(ProjectionStoreError):
            store.stage(0, (0, 1, 0, 1), one_rgb, one_valid)
        assert store.staged_bytes == 0


# ---------------------------------------------------------------------------
# 8. Injected failure: no partial entry, no counter change, index reusable
# ---------------------------------------------------------------------------

def test_no_partial_after_injected_failure(tmp_path, monkeypatch):
    rgb, valid = _plane(2, 2)
    nbytes = 2 * 2 * 13
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        original = ProjectionStore._write_payload

        call_count = {"n": 0}

        def failing(self, tmp_path, height, width, rgb_arr, valid_arr):
            original(self, tmp_path, height, width, rgb_arr, valid_arr)
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise OSError("injected disk failure")

        monkeypatch.setattr(ProjectionStore, "_write_payload", failing)
        with pytest.raises(OSError, match="injected disk failure"):
            store.stage(0, (0, 2, 0, 2), rgb, valid)
        assert store.staged_bytes == 0
        tmp_name = f".{0:020d}.stage.tmp"
        final_name = f"{0:020d}.proj"
        assert not os.path.exists(os.path.join(store._dir, tmp_name))
        assert not os.path.exists(os.path.join(store._dir, final_name))
        # Same index is still stageable: nothing was retained or counted.
        ref = store.stage(0, (0, 2, 0, 2), rgb, valid)
        assert store.staged_bytes == nbytes
        rgb2, valid2 = read_projection_crop(ref, (0, 2, 0, 2))
        assert rgb2.view(np.uint32).tobytes() == rgb.view(np.uint32).tobytes()


# ---------------------------------------------------------------------------
# 9. Missing / truncated / extra bytes are rejected
# ---------------------------------------------------------------------------

def test_tampered_entry_size_rejected(tmp_path):
    rgb = np.full((2, 2, 3), 1.5, dtype=np.float32)
    valid = np.zeros((2, 2), dtype=bool)
    valid[0, 0] = True

    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(0, (0, 2, 0, 2), rgb, valid)
        os.unlink(ref.path)
        with pytest.raises(ProjectionStoreError, match="missing"):
            read_projection_crop(ref, (0, 2, 0, 2))

    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(1, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
        size = ref.nbytes
        with open(ref.path, "r+b") as handle:
            handle.truncate(size - 1)
        with pytest.raises(ProjectionStoreError):
            read_projection_crop(ref, (0, 1, 0, 1))

    # Extra bytes: fresh entry, file grown past nbytes.
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(2, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
        with open(ref.path, "ab") as handle:
            handle.write(b"\x00")
        with pytest.raises(ProjectionStoreError):
            read_projection_crop(ref, (0, 1, 0, 1))


# ---------------------------------------------------------------------------
# 10. Two stores, same index: no collision
# ---------------------------------------------------------------------------

def test_two_stores_same_index_do_not_collide(tmp_path):
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()
    rgb, valid = _plane(2, 2)
    with ProjectionStore(root_a, max_bytes=10**6) as sa, ProjectionStore(
        root_b, max_bytes=10**6
    ) as sb:
        ra = sa.stage(9, (0, 2, 0, 2), rgb, valid)
        rb = sb.stage(9, (0, 2, 0, 2), rgb, valid)
        assert ra.path != rb.path
        assert ra.index == rb.index == 9
        pa, va = read_projection_crop(ra, (0, 2, 0, 2))
        pb, vb = read_projection_crop(rb, (0, 2, 0, 2))
        assert pa.view(np.uint32).tobytes() == pb.view(np.uint32).tobytes()
        assert va.tobytes() == vb.tobytes()


# ---------------------------------------------------------------------------
# 11. Unrelated sentinel retained; only own folder removed
# ---------------------------------------------------------------------------

def test_only_own_temp_dir_is_removed_sentinel_retained(tmp_path):
    sentinel = tmp_path / "sentinel.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
        owned = store._dir
        assert os.path.isdir(owned)
    assert sentinel.is_file()
    assert sentinel.read_text(encoding="utf-8") == "keep me"
    assert not os.path.exists(owned)


# ---------------------------------------------------------------------------
# 12. Weakref: no image retained by the store
# ---------------------------------------------------------------------------

def test_store_retains_no_image_weakref_dies(tmp_path):
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        rgb, valid = _plane(2, 2)
        wrgb = weakref.ref(rgb)
        wvalid = weakref.ref(valid)
        store.stage(0, (0, 2, 0, 2), rgb, valid)
        del rgb, valid
        gc.collect()
        assert wrgb() is None
        assert wvalid() is None


# ---------------------------------------------------------------------------
# 13. Ref unusable after store exit (context cleanup)
# ---------------------------------------------------------------------------

def test_ref_unusable_after_store_exit(tmp_path):
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    with pytest.raises(ProjectionStoreError, match="missing"):
        read_projection_crop(ref, (0, 1, 0, 1))


# ---------------------------------------------------------------------------
# 14. Real multiprocessing spawn: child receives only the ref
# ---------------------------------------------------------------------------

def _spawn_child_read_entry(ref: ProjectionRef, bbox, queue) -> None:
    rgb, valid = read_projection_crop(ref, bbox)
    queue.put(
        (
            rgb.view(np.uint32).tobytes(),
            valid.tobytes(),
            int(rgb.shape[0]),
            int(rgb.shape[1]),
        )
    )


def test_spawn_child_reads_small_ref_and_crop_then_parent_cleanup(tmp_path):
    ctx = mp.get_context("spawn")
    rgb, valid = _plane(3, 3, seed=WORLD_SEED)
    rgb[1, 2, 0] = np.nan  # payload must survive the round trip
    with ProjectionStore(tmp_path, max_bytes=10**6) as store:
        ref = store.stage(42, (1, 4, 2, 5), rgb, valid)
        assert os.path.isabs(ref.path)
        queue = ctx.Queue()
        proc = ctx.Process(
            target=_spawn_child_read_entry,
            args=(ref, (1, 4, 2, 5), queue),
        )
        proc.start()
        proc.join(timeout=60)
        assert proc.is_alive() is False
        assert proc.exitcode == 0, f"spawn child exited with {proc.exitcode}"
        payload, vbytes, ch, cw = queue.get(timeout=10)
        assert payload == rgb.view(np.uint32).tobytes()
        assert vbytes == valid.tobytes()
        assert (ch, cw) == (3, 3)
    # Parent cleanup removed the owned temp dir; no os.kill involved.
    assert not os.path.exists(store._dir)


# ---------------------------------------------------------------------------
# 15. Rework-1: stage write/close failure handling
# ---------------------------------------------------------------------------


def test_write_all_zero_write_raises_once(tmp_path, monkeypatch):
    """os.write returning 0 must raise OSError immediately (no spin)."""
    calls = {"n": 0}

    def fake_write(fd, view):
        calls["n"] += 1
        if calls["n"] == 1:
            return 0  # zero write -> must raise, never retry
        raise RuntimeError("safety_stop_second_call")

    monkeypatch.setattr(pstore.os, "write", fake_write)
    fd = os.open(os.path.join(tmp_path, "w.bin"), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        with pytest.raises(OSError, match="zero or invalid"):
            pstore._write_all(fd, b"\x00" * 52)
        assert calls["n"] == 1  # second call never reached
    finally:
        os.close(fd)


def test_write_all_positive_short_write_completes(tmp_path, monkeypatch):
    """Legitimate positive short writes are retried until complete."""
    calls = {"n": 0, "total": 0}
    data = b"\x01" * 52
    real_write = os.write

    def fake_write(fd, view):
        calls["n"] += 1
        n = len(view)
        if calls["n"] == 1:
            n = n // 2  # positive short write
        real_write(fd, view[:n])
        calls["total"] += n
        return n

    monkeypatch.setattr(pstore.os, "write", fake_write)
    fd = os.open(os.path.join(tmp_path, "w.bin"), os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        pstore._write_all(fd, data)
        assert calls["total"] == len(data)
    finally:
        os.close(fd)


def test_stage_short_write_roundtrip_bit_exact(tmp_path, monkeypatch):
    """Positive short writes during stage still yield a bit-exact roundtrip."""
    h, w = 2, 3
    rgb, valid = _plane(h, w)
    nbytes = h * w * 13
    calls = {"n": 0}
    real_write = os.write

    def fake_write(fd, view):
        calls["n"] += 1
        n = len(view)
        if calls["n"] == 1:
            n = n // 2
        real_write(fd, view[:n])
        return n

    monkeypatch.setattr(pstore.os, "write", fake_write)
    with ProjectionStore(tmp_path, max_bytes=nbytes) as store:
        ref = store.stage(0, (0, h, 0, w), rgb, valid)
        assert store.staged_bytes == nbytes
        rgb2, valid2 = read_projection_crop(ref, (0, h, 0, w))
    assert rgb2.view(np.uint32).tobytes() == rgb.view(np.uint32).tobytes()
    assert valid2.tobytes() == valid.tobytes()


def test_exclusive_acquire_file_exists_never_unlinks(tmp_path):
    """FileExistsError on O_EXCL must leave the pre-existing file intact."""
    rgb = np.zeros((2, 3, 3), dtype=np.float32)
    valid = np.ones((2, 3), dtype=bool)
    with ProjectionStore(tmp_path, max_bytes=78) as store:
        sentinel = os.path.join(store._dir, f".{0:020d}.stage.tmp")
        with open(sentinel, "wb") as handle:
            handle.write(b"old")
        with pytest.raises(FileExistsError):
            store.stage(0, (-1, 1, 1, 4), rgb, valid)
        assert store.staged_bytes == 0
        assert os.path.exists(sentinel)
        with open(sentinel, "rb") as handle:
            assert handle.read() == b"old"


def test_write_failure_plus_close_failure_preserves_primary(tmp_path, monkeypatch):
    """Double failure: write error primary, close error attached as note."""
    rgb = np.zeros((2, 3, 3), dtype=np.float32)
    valid = np.ones((2, 3), dtype=bool)
    real_close = os.close

    def broken_close(fd):
        real_close(fd)
        raise OSError("secondary-close")

    def failing_write(fd, view):
        raise OSError("primary-write")

    monkeypatch.setattr(pstore.os, "write", failing_write)
    monkeypatch.setattr(pstore.os, "close", broken_close)
    excinfo = None
    with ProjectionStore(tmp_path, max_bytes=78) as store:
        try:
            with pytest.raises(OSError, match="primary-write") as einfo:
                store.stage(0, (-1, 1, 1, 4), rgb, valid)
            excinfo = einfo
        finally:
            # Restore os.close before the store's context exit cleans the
            # temp dir (tempfile closes its own dirfd via os.close).
            monkeypatch.undo()
        assert store.staged_bytes == 0
        assert excinfo is not None
        assert "secondary-close" in str(excinfo.value.__notes__ or [])
    tmp_name = f".{0:020d}.stage.tmp"
    assert not os.path.exists(os.path.join(store._dir, tmp_name))


def test_close_only_error_fails_and_cleans_partial(tmp_path, monkeypatch):
    """Write succeeds, close fails: fail stage, clean partial, index reusable."""
    rgb = np.zeros((2, 3, 3), dtype=np.float32)
    valid = np.ones((2, 3), dtype=bool)
    real_close = os.close

    def failing_close(fd):
        real_close(fd)
        raise OSError("close-only")

    monkeypatch.setattr(pstore.os, "close", failing_close)
    excinfo = None
    with ProjectionStore(tmp_path, max_bytes=78) as store:
        try:
            with pytest.raises(OSError, match="close-only") as einfo:
                store.stage(0, (-1, 1, 1, 4), rgb, valid)
            excinfo = einfo
        finally:
            monkeypatch.undo()
        assert store.staged_bytes == 0
        assert excinfo is not None
        tmp_name = f".{0:020d}.stage.tmp"
        assert not os.path.exists(os.path.join(store._dir, tmp_name))
        # Same index is still stageable: nothing retained or counted.
        ref = store.stage(0, (-1, 1, 1, 4), rgb, valid)
        assert store.staged_bytes == 78
        rgb2, valid2 = read_projection_crop(ref, (-1, 1, 1, 4))
        assert rgb2.shape == (2, 3, 3) and valid2.shape == (2, 3)


# ---------------------------------------------------------------------------
# 16. Rework-2: os.replace failure cleanup and Python 3.10 note compatibility
# ---------------------------------------------------------------------------


def test_replace_failure_cleans_own_tmp_and_allows_retry(tmp_path, monkeypatch):
    """os.replace failure: clean own tmp, preserve exact exception, allow retry."""
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    rgb = np.zeros((2, 3, 3), dtype=np.float32)
    valid = np.ones((2, 3), dtype=bool)

    def failing_replace(src, dst):
        raise PermissionError("replace blocked")

    monkeypatch.setattr(_pstore.os, "replace", failing_replace)
    excinfo = None
    store = ProjectionStore(tmp_path, max_bytes=78)
    tmp_name = f".{0:020d}.stage.tmp"
    tmp_full = os.path.join(store._dir, tmp_name)
    final_full = os.path.join(store._dir, "00000000000000000000.proj")
    try:
        with pytest.raises(PermissionError, match="replace blocked") as einfo:
            store.stage(0, (-1, 1, 1, 4), rgb, valid)
        excinfo = einfo
    finally:
        monkeypatch.undo()
        store.close()
    assert excinfo is not None
    assert type(excinfo.value) is PermissionError
    assert str(excinfo.value) == "replace blocked"
    assert not os.path.exists(tmp_full)  # temp absent before context exit
    assert not os.path.exists(final_full)  # no final entry published
    # Same-index retry succeeds after the patch is restored.
    store2 = ProjectionStore(tmp_path, max_bytes=78)
    try:
        ref = store2.stage(0, (-1, 1, 1, 4), rgb, valid)
        assert store2.staged_bytes == 78
        rgb2, valid2 = read_projection_crop(ref, (-1, 1, 1, 4))
        assert rgb2.shape == (2, 3, 3) and valid2.shape == (2, 3)
    finally:
        store2.close()


def test_legacy_add_note_preserves_primary_identity(tmp_path, monkeypatch):
    """Python < 3.11: add_note unavailable; attach __notes__ best effort, keep primary identity."""
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    rgb = np.zeros((2, 3, 3), dtype=np.float32)
    valid = np.ones((2, 3), dtype=bool)

    class LegacyError(OSError):
        @property
        def add_note(self):
            raise AttributeError("no add_note on Python 3.10")

    real_close = os.close

    def failing_close(fd):
        real_close(fd)
        raise OSError("close-only")

    def failing_write(fd, view):
        raise LegacyError("legacy-write")

    monkeypatch.setattr(_pstore.os, "write", failing_write)
    monkeypatch.setattr(_pstore.os, "close", failing_close)
    excinfo = None
    store = ProjectionStore(tmp_path, max_bytes=78)
    try:
        with pytest.raises(LegacyError, match="legacy-write") as einfo:
            store.stage(0, (-1, 1, 1, 4), rgb, valid)
        excinfo = einfo
    finally:
        # Restore patches before the store's context exit cleans the temp dir.
        monkeypatch.undo()
    store.close()
    primary = excinfo.value
    assert type(primary) is LegacyError  # identity preserved (bare raise)
    assert "close-only" in str(primary.__notes__ or [])
    tmp_name = f".{0:020d}.stage.tmp"
    assert not os.path.exists(os.path.join(store._dir, tmp_name))
    assert store.staged_bytes == 0
    # Index reusable after patches restored.
    store2 = ProjectionStore(tmp_path, max_bytes=78)
    try:
        ref = store2.stage(0, (-1, 1, 1, 4), rgb, valid)
        assert store2.staged_bytes == 78
        rgb2, valid2 = read_projection_crop(ref, (-1, 1, 1, 4))
        assert rgb2.shape == (2, 3, 3) and valid2.shape == (2, 3)
    finally:
        store2.close()


# ---------------------------------------------------------------------------
# 17. Rework-3 F1: read_projection_crop cleanup safety (mmap + fd)
# ---------------------------------------------------------------------------


def _wrap_mmap(monkeypatch, _pstore, factory):
    """Monkeypatch mmap.mmap to return ``factory(real_mmap)`` proxy."""
    import mmap as _mmap

    real_mmap = _mmap.mmap

    def counting_mmap(fd, length, *a, **k):
        return factory(real_mmap(fd, length, *a, **k))

    monkeypatch.setattr(_pstore.mmap, "mmap", counting_mmap)
    return real_mmap


def _counting_close(monkeypatch, _pstore, on_close=None):
    """Monkeypatch os.close to really close then optionally raise."""
    real_close = os.close
    calls = {"n": 0}

    def counting_close(fd):
        calls["n"] += 1
        real_close(fd)
        if on_close is not None:
            raise on_close()

    monkeypatch.setattr(_pstore.os, "close", counting_close)
    return real_close, calls


def test_mmap_close_failure_alone_closes_fd_and_preserves_mmap_error(tmp_path, monkeypatch):
    """mmap.close() raises after closing; fd still closed; mmap error is primary."""
    import pytest as _pytest

    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    real_mmap = _mmap.mmap if False else None  # placeholder, set below
    import mmap as _mmap_mod
    real_mmap = _mmap_mod.mmap

    class MmapProxy:
        def __init__(self, real):
            self._real = real
            self.close_called = False

        def __getitem__(self, key):
            return self._real[key]

        def close(self):
            self.close_called = True
            self._real.close()
            raise OSError("secondary-mm-close")

    def proxy_mmap(fd, length, *a, **k):
        return MmapProxy(real_mmap(fd, length, *a, **k))

    monkeypatch.setattr(_pstore.mmap, "mmap", proxy_mmap)
    _real_close, calls = _counting_close(monkeypatch, _pstore)

    store = ProjectionStore(tmp_path, max_bytes=13)
    ref = store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    calls["n"] = 0  # only count read-phase closes
    excinfo = None
    try:
        try:
            with _pytest.raises(OSError, match="secondary-mm-close") as einfo:
                read_projection_crop(ref, (0, 1, 0, 1))
            excinfo = einfo
        finally:
            monkeypatch.undo()
            store.close()
    finally:
        pass
    primary = excinfo.value
    assert type(primary) is OSError
    assert str(primary) == "secondary-mm-close"
    assert calls["n"] == 1  # fd closed even though mm.close failed


def test_read_error_plus_fd_close_error_preserves_primary(tmp_path, monkeypatch):
    """Read error primary; fd close really closes then raises secondary note."""
    import pytest as _pytest

    import mmap as _mmap_mod
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    real_mmap = _mmap_mod.mmap

    class FailingMmap:
        def __init__(self, real):
            self._real = real

        def __getitem__(self, key):
            raise RuntimeError("primary-read")

        def close(self):
            self._real.close()

    store = ProjectionStore(tmp_path, max_bytes=13)
    ref = store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    _real_close, calls = _counting_close(monkeypatch, _pstore, on_close=lambda: OSError("secondary-fd-close"))
    calls["n"] = 0  # only count read-phase closes

    def failing_mmap(fd, length, *a, **k):
        return FailingMmap(real_mmap(fd, length, *a, **k))

    monkeypatch.setattr(_pstore.mmap, "mmap", failing_mmap)
    excinfo = None
    try:
        try:
            with _pytest.raises(RuntimeError, match="primary-read") as einfo:
                read_projection_crop(ref, (0, 1, 0, 1))
            excinfo = einfo
        finally:
            monkeypatch.undo()
            store.close()
    finally:
        pass
    primary = excinfo.value
    assert type(primary) is RuntimeError
    assert str(primary) == "primary-read"
    assert calls["n"] == 1
    assert "secondary-fd-close" in str(primary.__notes__ or [])


def test_read_plus_both_closes_errors_secondaries_in_order(tmp_path, monkeypatch):
    """Read error primary; mm.close then fd.close secondaries attached in order."""
    import pytest as _pytest

    import mmap as _mmap_mod
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    real_mmap = _mmap_mod.mmap

    class BothFailingMmap:
        def __init__(self, real):
            self._real = real

        def __getitem__(self, key):
            raise RuntimeError("primary-read")

        def close(self):
            self._real.close()
            raise OSError("secondary-mm-close")

    store = ProjectionStore(tmp_path, max_bytes=13)
    ref = store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    _real_close, fd_calls = _counting_close(monkeypatch, _pstore, on_close=lambda: OSError("secondary-fd-close"))
    fd_calls["n"] = 0  # only count read-phase closes

    def failing_mmap(fd, length, *a, **k):
        return BothFailingMmap(real_mmap(fd, length, *a, **k))

    monkeypatch.setattr(_pstore.mmap, "mmap", failing_mmap)
    excinfo = None
    try:
        try:
            with _pytest.raises(RuntimeError, match="primary-read") as einfo:
                read_projection_crop(ref, (0, 1, 0, 1))
            excinfo = einfo
        finally:
            monkeypatch.undo()
            store.close()
    finally:
        pass
    primary = excinfo.value
    assert type(primary) is RuntimeError
    assert str(primary) == "primary-read"
    assert fd_calls["n"] == 1
    notes = primary.__notes__ or []
    assert "secondary-mm-close" in str(notes)
    assert "secondary-fd-close" in str(notes)


def test_both_closes_fail_no_read_error_first_cleanup_error_raised(tmp_path, monkeypatch):
    """No read error; mm.close fails first; both closes attempted; mm error raised."""
    import pytest as _pytest

    import mmap as _mmap_mod
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    real_mmap = _mmap_mod.mmap

    class MmapCloseFails:
        def __init__(self, real):
            self._real = real

        def __getitem__(self, key):
            return self._real[key]

        def close(self):
            self._real.close()
            raise OSError("secondary-mm-close")

    store = ProjectionStore(tmp_path, max_bytes=13)
    ref = store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    _real_close, fd_calls = _counting_close(monkeypatch, _pstore, on_close=lambda: OSError("secondary-fd-close"))
    fd_calls["n"] = 0  # only count read-phase closes

    def closing_mmap(fd, length, *a, **k):
        return MmapCloseFails(real_mmap(fd, length, *a, **k))

    monkeypatch.setattr(_pstore.mmap, "mmap", closing_mmap)
    excinfo = None
    try:
        try:
            with _pytest.raises(OSError, match="secondary-mm-close") as einfo:
                read_projection_crop(ref, (0, 1, 0, 1))
            excinfo = einfo
        finally:
            monkeypatch.undo()
            store.close()
    finally:
        pass
    primary = excinfo.value
    assert type(primary) is OSError
    assert str(primary) == "secondary-mm-close"
    assert fd_calls["n"] == 1  # fd close attempted even though mm.close failed


def test_mmap_creation_failure_including_fd_close_error(tmp_path, monkeypatch):
    """mmap.mmap raises primary; fd close also fails secondary; primary identity kept."""
    import pytest as _pytest

    import mmap as _mmap_mod
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        read_projection_crop,
    )

    real_mmap = _mmap_mod.mmap

    store = ProjectionStore(tmp_path, max_bytes=13)
    ref = store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    _real_close, fd_calls = _counting_close(monkeypatch, _pstore, on_close=lambda: OSError("secondary-fd-close"))
    fd_calls["n"] = 0  # only count read-phase closes

    def failing_mmap(fd, length, *a, **k):
        raise OSError("mmap-create-fail")

    monkeypatch.setattr(_pstore.mmap, "mmap", failing_mmap)
    excinfo = None
    try:
        try:
            with _pytest.raises(OSError, match="mmap-create-fail") as einfo:
                read_projection_crop(ref, (0, 1, 0, 1))
            excinfo = einfo
        finally:
            monkeypatch.undo()
            store.close()
    finally:
        pass
    primary = excinfo.value
    assert type(primary) is OSError
    assert str(primary) == "mmap-create-fail"
    assert fd_calls["n"] == 1  # fd closed even though mmap creation failed
    assert "secondary-fd-close" in str(primary.__notes__ or [])


# ---------------------------------------------------------------------------
# 18. Rework-3 F2: ProjectionStore.close() retry and body-exception safety
# ---------------------------------------------------------------------------


def test_close_cleanup_fail_once_then_success(tmp_path, monkeypatch):
    """Transient cleanup PermissionError; second close retries and deletes dir."""
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import ProjectionStore

    calls = {"n": 0}
    real_cleanup = _pstore.tempfile.TemporaryDirectory.cleanup

    def failing_then_success(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("injected-cleanup-busy")
        real_cleanup(self)

    monkeypatch.setattr(_pstore.tempfile.TemporaryDirectory, "cleanup", failing_then_success)
    store = ProjectionStore(tmp_path, max_bytes=78)
    store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
    dir_path = store._dir
    assert os.path.isdir(dir_path)
    try:
        with pytest.raises(PermissionError, match="injected-cleanup-busy"):
            store.close()
        assert not store._closed  # not closed after failed cleanup
        assert os.path.isdir(dir_path)  # dir still exists after failed cleanup
        # Second close retries and succeeds.
        store.close()
        assert store._closed
        assert not os.path.exists(dir_path)  # real dir deleted on success
    finally:
        monkeypatch.undo()


def test_close_cleanup_failure_rejects_staging(tmp_path, monkeypatch):
    """Staging rejected while cleanup is pending after a failed close()."""
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import (
        ProjectionStore,
        ProjectionStoreError,
    )

    def failing_cleanup(self):
        raise PermissionError("busy")

    monkeypatch.setattr(_pstore.tempfile.TemporaryDirectory, "cleanup", failing_cleanup)
    store = ProjectionStore(tmp_path, max_bytes=78)
    try:
        with pytest.raises(PermissionError, match="busy"):
            store.close()
        # Staging rejected while cleanup pending.
        with pytest.raises(ProjectionStoreError, match="store is closed"):
            store.stage(0, (0, 1, 0, 1), np.zeros((1, 1, 3), dtype=np.float32), np.ones((1, 1), dtype=bool))
        assert store.staged_bytes == 0
    finally:
        monkeypatch.undo()
        store.close()


def test_context_body_error_plus_cleanup_failure_preserves_body(tmp_path, monkeypatch):
    """Context body error + failed cleanup: exact body preserved, secondary attached, retry cleanup."""
    import zemosaic.core.zegrid.photometric_projection_store as _pstore
    from zemosaic.core.zegrid.photometric_projection_store import ProjectionStore

    calls = {"n": 0}

    def failing_cleanup(self):
        calls["n"] += 1
        raise PermissionError("injected-cleanup-busy")

    monkeypatch.setattr(_pstore.tempfile.TemporaryDirectory, "cleanup", failing_cleanup)
    store = ProjectionStore(tmp_path, max_bytes=78)
    body_exc = None
    try:
        with store:
            raise RuntimeError("body-error")
    except RuntimeError as exc:
        body_exc = exc
    finally:
        monkeypatch.undo()
    assert body_exc is not None
    assert type(body_exc) is RuntimeError
    assert str(body_exc) == "body-error"
    assert "injected-cleanup-busy" in str(body_exc.__notes__ or [])
    # Retry cleanup now that patches are restored.
    store.close()
    assert store._closed
    # cleanup was attempted at least once (failed in __exit__) then retried successfully.
