"""ZM-550-M3d7j1 — isolated child projection-worker tests.

Covers the frozen projection-worker contract on tiny temporary synthetic TAN
RGB FITS frames:

* equal-capacity caller-owned shared byte slots with guard tails and reuse;
* real ``multiprocessing.get_context("spawn")`` ProcessPoolExecutor execution
  through the production provider + ``_gauge_decode`` decoder, with OFF -> ON
  (non-unit RGB factors) -> OFF transitions in the same child PID and exact
  raw byte parity against serial provider reads;
* parent factor isolation, compact results, read-only parent slot views and a
  parent-only ``ProjectionStore.stage`` + ``read_projection_crop`` round trip;
* fail-closed validation before any decode/read for malformed jobs, capacity,
  slot overlap, stale state and uninitialized workers;
* decoder failure followed by recovery and factor disarm on both paths;
* bitwise preservation of float32 NaN payloads and untouched slot tails.

Only temporary synthetic FITS files under ``tmp_path`` are used. No production
runtime is activated and no existing files are modified by this module.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import multiprocessing as mp
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_projection_worker as ppw
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionStore,
    projection_nbytes,
    read_projection_crop,
)
from zemosaic.core.zegrid.photometric_projection_worker import (
    ProjectionJob,
    ProjectionResult,
    init_projection_worker,
    project_frame_job,
    projection_slot_views,
)

WORLD_SEED = 20261230
GUARD_BYTE = 0xA5


# ---------------------------------------------------------------------------
# Fixtures / helpers (self-contained, real temporary TAN RGB FITS)
# ---------------------------------------------------------------------------

def _make_tan_rgb_frames(folder: Path, *, n: int = 2, h: int = 64, w: int = 72):
    """Write real temporary CHW RGB TAN FITS frames + descriptors."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(WORLD_SEED + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"proj_w{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"proj_w{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


@contextlib.contextmanager
def _isolated_worker_state():
    """Save/clear/restore projection-worker globals and parent factors."""
    saved_worker = (
        ppw._WORKER_SLOTS,
        ppw._WORKER_CANVAS,
        ppw._WORKER_CAPACITY,
        zz._RELATIVE_PHOTOMETRY_FACTORS,
    )
    # Release any views inherited from an earlier test, then start clean.
    for mv in (ppw._WORKER_SLOTS or ()):
        try:
            mv.release()
        except Exception:
            pass
    ppw._WORKER_SLOTS = None
    ppw._WORKER_CANVAS = None
    ppw._WORKER_CAPACITY = None
    zz._arm_relative_photometry_factors(None)
    try:
        yield
    finally:
        for mv in (ppw._WORKER_SLOTS or ()):
            try:
                mv.release()
            except Exception:
                pass
        (
            ppw._WORKER_SLOTS,
            ppw._WORKER_CANVAS,
            ppw._WORKER_CAPACITY,
            saved_factors,
        ) = saved_worker
        zz._arm_relative_photometry_factors(saved_factors)


def _frame_bbox(desc, canvas):
    provider = zpp.FitsWcsPhotometricProvider([desc], canvas, zz._gauge_decode)
    return tuple(int(v) for v in provider.bboxes[0])


def _serial_plane(desc, canvas, bbox, factor):
    """Exact serial provider/decode reference bytes for one frame."""
    saved_factors = zz._RELATIVE_PHOTOMETRY_FACTORS
    try:
        if factor is None:
            zz._arm_relative_photometry_factors(None)
        else:
            zz._arm_relative_photometry_factors(
                {desc.frame_id.logical_path: factor}
            )
        provider = zpp.FitsWcsPhotometricProvider([desc], canvas, zz._gauge_decode)
        rgb, valid = provider.read_crop(0, bbox)
        rgb_out = np.array(rgb, dtype=np.float32, copy=True)
        valid_out = np.array(valid, dtype=np.bool_, copy=True)
    finally:
        zz._arm_relative_photometry_factors(saved_factors)
    return rgb_out, valid_out


def _fill_slot(slot, value=GUARD_BYTE):
    np.frombuffer(slot, dtype=np.uint8)[:] = value


def _slot_bytes(slot):
    return np.frombuffer(slot, dtype=np.uint8).tobytes()


def _expected_bytes(rgb, valid):
    return (
        np.ascontiguousarray(rgb, dtype=np.float32).tobytes()
        + np.ascontiguousarray(valid, dtype=np.bool_).tobytes()
    )


def _assert_slot_payload(slot, nbytes, rgb, valid):
    raw = _slot_bytes(slot)
    assert raw[:nbytes] == _expected_bytes(rgb, valid)
    assert raw[nbytes:] == bytes([GUARD_BYTE]) * (len(raw) - nbytes)


class _FakeProvider:
    """In-process provider double: records reads and returns fixed payload."""

    full_bbox = None
    payload = None
    read_calls = []

    def __init__(self, frames, canvas, decode_fn):
        self.frames = list(frames)
        self.canvas = canvas
        self.decode_fn = decode_fn
        self.last_read_breakdown = None
        self._bbox = tuple(int(v) for v in type(self).full_bbox)
        self._bboxes = [self._bbox]

    @property
    def frame_ids(self):
        return [f.frame_id.logical_path for f in self.frames]

    @property
    def bboxes(self):
        return list(self._bboxes)

    def read_crop(self, index, bbox):
        type(self).read_calls.append((int(index), tuple(int(v) for v in bbox)))
        payload = type(self).payload
        if payload is None:
            raise AssertionError("read_crop must not be called")
        rgb, valid = payload
        self.last_read_breakdown = {
            "decoded": 1,
            "decode_s": 0.125,
            "reprojected": 1,
            "reproject_s": 0.25,
        }
        return np.array(rgb, copy=True), np.array(valid, copy=True)


# ---------------------------------------------------------------------------
# 1. Fail-closed uninitialized worker and init/time validation
# ---------------------------------------------------------------------------

def test_uninitialized_worker_fails_closed(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    job = ProjectionJob(0, 0, descs[0], bbox, None)
    with _isolated_worker_state():
        assert ppw._WORKER_SLOTS is None
        with pytest.raises(RuntimeError, match="not initialized"):
            ppw.project_frame_job(job)


def test_init_validation_clears_stale_state_on_failure(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 32
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    job = ProjectionJob(0, 0, descs[0], bbox, None)

    with _isolated_worker_state():
        init_projection_worker(slots, canvas)
        assert ppw._WORKER_SLOTS is not None
        assert ppw._WORKER_CANVAS is canvas
        assert ppw._WORKER_CAPACITY == capacity

        bad_inits = [
            ((), canvas, ValueError),
            ([slots[0], slots[1]], canvas, TypeError),
            ((b"\x00" * capacity, b"\x00" * capacity), canvas, ValueError),
            ((slots[0], ctx.RawArray("B", capacity + 1)), canvas, ValueError),
            ((slots[0], slots[0]), canvas, ValueError),
            (slots, object(), TypeError),
        ]
        for bad_slots, bad_canvas, exc_type in bad_inits:
            with pytest.raises(exc_type):
                init_projection_worker(bad_slots, bad_canvas)
            assert ppw._WORKER_SLOTS is None
            assert ppw._WORKER_CANVAS is None
            assert ppw._WORKER_CAPACITY is None
            with pytest.raises(RuntimeError, match="not initialized"):
                ppw.project_frame_job(job)

        # A failed re-init after a valid state leaves the worker unusable.
        init_projection_worker(slots, canvas)
        with pytest.raises(ValueError):
            init_projection_worker((slots[0], slots[0]), canvas)
        assert ppw._WORKER_SLOTS is None

        # A subsequent valid init recovers.
        init_projection_worker(slots, canvas)
        assert ppw._WORKER_SLOTS is not None


# ---------------------------------------------------------------------------
# 2. Malformed jobs rejected before any read, capacity/overlap controls
# ---------------------------------------------------------------------------

def test_malformed_jobs_rejected_before_any_read(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 32
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    job = ProjectionJob(0, 0, descs[0], bbox, None)

    _FakeProvider.full_bbox = bbox
    _FakeProvider.payload = None
    _FakeProvider.read_calls = []
    monkeypatch.setattr(ppw, "FitsWcsPhotometricProvider", _FakeProvider)

    with _isolated_worker_state():
        init_projection_worker(slots, canvas)

        with pytest.raises(TypeError, match="ProjectionJob"):
            ppw.project_frame_job(object())
        for field, bad_value in (
            ("index", True), ("index", -1), ("index", 1.5),
            ("slot", True), ("slot", -1), ("slot", len(slots)),
        ):
            with pytest.raises(ValueError):
                ppw.project_frame_job(dataclasses.replace(job, **{field: bad_value}))
        with pytest.raises(TypeError, match="FrameDescriptor"):
            ppw.project_frame_job(dataclasses.replace(job, frame=None))
        empty_id_frame = dataclasses.replace(
            descs[0], frame_id=zg.FrameId("")
        )
        with pytest.raises(ValueError, match="logical path"):
            ppw.project_frame_job(
                dataclasses.replace(job, frame=empty_id_frame)
            )

        for bad_bbox in (
            (0, 0, 0, 0),
            (0, 1, 0),
            (True, 1, 0, 1),
            (0, 1, 0, 1.0),
            (bbox[0], canvas.height + 1, bbox[2], bbox[3]),
            (bbox[0], bbox[1], -1, bbox[3]),
        ):
            with pytest.raises(ValueError):
                ppw.project_frame_job(
                    dataclasses.replace(job, bbox=bad_bbox)
                )

        # A strict sub-box of the full provider bbox is rejected.
        if bbox[1] - bbox[0] > 1:
            subbox = (bbox[0] + 1, bbox[1], bbox[2], bbox[3])
            with pytest.raises(ValueError, match="full projected provider bbox"):
                ppw.project_frame_job(
                    dataclasses.replace(job, bbox=subbox)
                )

        for bad_factor in (
            (float("nan"), 1.0, 1.0),
            (1.0, float("inf"), 1.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 1.0),
            (True, 1.0, 1.0),
            (1.0, 1.0),
            "not-a-factor",
        ):
            with pytest.raises((TypeError, ValueError)):
                ppw.project_frame_job(
                    dataclasses.replace(job, relative_factor=bad_factor)
                )

        assert _FakeProvider.read_calls == [], (
            "invalid jobs must be rejected before any read"
        )


def test_too_small_capacity_rejected_before_read(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes - 1
    assert capacity > 0
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    job = ProjectionJob(0, 0, descs[0], bbox, None)

    _FakeProvider.full_bbox = bbox
    _FakeProvider.payload = None
    _FakeProvider.read_calls = []
    monkeypatch.setattr(ppw, "FitsWcsPhotometricProvider", _FakeProvider)

    with _isolated_worker_state():
        init_projection_worker(slots, canvas)
        with pytest.raises(ValueError, match="capacity"):
            ppw.project_frame_job(job)
        assert _FakeProvider.read_calls == []


# ---------------------------------------------------------------------------
# 3. Bitwise NaN payload copy, guard tail, read-only non-copy parent views
# ---------------------------------------------------------------------------

def test_nan_payload_exact_copy_guard_tail_and_readonly_views(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    h = bbox[1] - bbox[0]
    w = bbox[3] - bbox[2]
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 19
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    for slot in slots:
        _fill_slot(slot)

    bits = np.zeros((h, w, 3), dtype=np.uint32)
    bits[0, 0, 0] = 0x7FC00001  # quiet NaN payload
    bits[0, 0, 1] = 0xFFC12345  # negative quiet NaN payload
    bits[0, 0, 2] = 0x7F800001  # signaling NaN payload
    bits[0, 1, 0] = 0x80000000  # negative zero
    bits[0, 1, 1] = 0x3F800000  # one
    bits[0, 1, 2] = 0x7F7FFFFF  # max finite
    bits[1, 0, 0] = 0x00000001  # smallest subnormal
    rgb = bits.view(np.float32)
    valid = np.zeros((h, w), dtype=bool)
    valid[0, 0] = True
    valid[1, 1] = True

    _FakeProvider.full_bbox = bbox
    _FakeProvider.payload = (rgb, valid)
    _FakeProvider.read_calls = []
    monkeypatch.setattr(ppw, "FitsWcsPhotometricProvider", _FakeProvider)

    with _isolated_worker_state():
        init_projection_worker(slots, canvas)
        job = ProjectionJob(7, 0, descs[0], bbox, None)
        result = ppw.project_frame_job(job)

        assert result.index == 7
        assert result.slot == 0
        assert _FakeProvider.read_calls == [(0, bbox)]
        _assert_slot_payload(slots[0], nbytes, rgb, valid)
        assert _slot_bytes(slots[1]) == bytes([GUARD_BYTE]) * capacity

        rgb_view, mask_view = ppw.projection_slot_views(slots[0], bbox)
        assert rgb_view.dtype == np.float32
        assert rgb_view.shape == (h, w, 3)
        assert mask_view.dtype == np.bool_
        assert mask_view.shape == (h, w)
        assert rgb_view.tobytes() == rgb.tobytes()
        assert mask_view.tobytes() == valid.tobytes()
        assert rgb_view.flags.writeable is False
        assert mask_view.flags.writeable is False
        with pytest.raises(ValueError):
            rgb_view[0, 0, 0] = 0.0
        with pytest.raises(ValueError):
            mask_view[0, 0] = False

        slot_np = np.frombuffer(slots[0], dtype=np.uint8)
        assert np.shares_memory(rgb_view, slot_np)
        assert np.shares_memory(mask_view, slot_np)

        # Prove the views alias the slot (not copies) through a legal parent
        # mutation, while the view itself stays read-only.
        slot_np[:4] = np.array([0x00, 0x00, 0x80, 0x3F], dtype=np.uint8)
        assert float(rgb_view[0, 0, 0]) == 1.0


def test_slot_views_validation(tmp_path):
    bbox = (2, 4, 3, 6)
    h, w = 2, 3
    nbytes = projection_nbytes(bbox)
    assert nbytes == h * w * 13
    ctx = mp.get_context("spawn")
    slot = ctx.RawArray("B", nbytes + 5)

    with pytest.raises(ValueError):
        ppw.projection_slot_views(ctx.RawArray("B", nbytes - 1), bbox)
    with pytest.raises(ValueError):
        ppw.projection_slot_views(b"\x00" * nbytes, bbox)
    with pytest.raises(TypeError):
        ppw.projection_slot_views(None, bbox)
    with pytest.raises(ValueError):
        ppw.projection_slot_views(np.zeros(4, dtype=np.int32), bbox)
    noncontiguous = np.zeros((2, nbytes + 5), dtype=np.uint8)[:, 0]
    with pytest.raises(ValueError):
        ppw.projection_slot_views(noncontiguous, bbox)
    for bad_bbox in ((0, 0, 0, 0), (0, 1, 0), (False, 1, 0, 1)):
        with pytest.raises(ValueError):
            ppw.projection_slot_views(slot, bad_bbox)

    # Exact-size slot is accepted; views expose only the valid prefix.
    exact = ctx.RawArray("B", nbytes)
    np.frombuffer(exact, dtype=np.uint8)[:] = 0
    rgb_view, mask_view = ppw.projection_slot_views(exact, bbox)
    assert rgb_view.shape == (h, w, 3)
    assert mask_view.shape == (h, w)
    assert rgb_view.tobytes() == bytes(nbytes - h * w)
    assert mask_view.tobytes() == bytes(h * w)


# ---------------------------------------------------------------------------
# 4. Decoder error then recovery, no partial slot write, parent isolation
# ---------------------------------------------------------------------------

def test_failed_job_does_not_partially_write_slot_and_disarms_factors(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 32
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    _fill_slot(slots[0])
    before = _slot_bytes(slots[0])
    job = ProjectionJob(0, 0, descs[0], bbox, None)

    with _isolated_worker_state():
        init_projection_worker(slots, canvas)

        # Missing source path: same WCS/bbox, decode fails inside the child
        # primitive after arming the single-frame factor.
        bad_desc = dataclasses.replace(
            descs[0], source_path=str(tmp_path / "missing_source.fits")
        )
        bad_job = ProjectionJob(1, 0, bad_desc, bbox, (1.2, 1.1, 0.9))
        with pytest.raises(Exception):
            ppw.project_frame_job(bad_job)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        assert _slot_bytes(slots[0]) == before

        # The same worker recovers on the next valid job.
        ref_rgb, ref_valid = _serial_plane(descs[0], canvas, bbox, None)
        result = ppw.project_frame_job(job)
        assert result.pid == os.getpid()
        _assert_slot_payload(slots[0], nbytes, ref_rgb, ref_valid)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None


# ---------------------------------------------------------------------------
# 5. Real spawn ProcessPoolExecutor: OFF -> ON -> OFF, slots, PID, stage
# ---------------------------------------------------------------------------

def test_spawn_worker_off_on_off_slots_guards_and_parent_stage(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    bboxes = [_frame_bbox(d, canvas) for d in descs]
    nb0 = projection_nbytes(bboxes[0])
    nb1 = projection_nbytes(bboxes[1])
    capacity = max(nb0, nb1) + 64
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    for slot in slots:
        _fill_slot(slot)

    factor = (1.13, 0.91, 1.27)
    assert factor != (1.0, 1.0, 1.0)
    job_off0 = ProjectionJob(0, 0, descs[0], bboxes[0], None)
    job_off1 = ProjectionJob(1, 1, descs[1], bboxes[1], None)
    job_on0 = ProjectionJob(2, 0, descs[0], bboxes[0], factor)
    job_off0_again = ProjectionJob(3, 0, descs[0], bboxes[0], None)

    # Job objects stay compact metadata; no images travel over IPC.
    assert len(pickle.dumps(job_off0)) < 8192

    ref_off0 = _serial_plane(descs[0], canvas, bboxes[0], None)
    ref_off1 = _serial_plane(descs[1], canvas, bboxes[1], None)
    ref_on0 = _serial_plane(descs[0], canvas, bboxes[0], factor)
    assert ref_off0[0].tobytes() != ref_on0[0].tobytes(), (
        "ON factors must actually change decoded/reprojected pixels"
    )

    with _isolated_worker_state():
        sentinel = {d.frame_id.logical_path: (1.5, 1.25, 1.75) for d in descs}
        zz._arm_relative_photometry_factors(sentinel)
        parent_before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
        assert parent_before is not None

        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=ctx,
            initializer=init_projection_worker,
            initargs=(slots, canvas),
        ) as ex:
            child_pid = ex.submit(os.getpid).result(timeout=60)
            assert child_pid != os.getpid()

            off0 = ex.submit(project_frame_job, job_off0).result(timeout=120)
            assert off0.pid == child_pid
            _assert_slot_payload(slots[0], nb0, *ref_off0)
            assert _slot_bytes(slots[1]) == bytes([GUARD_BYTE]) * capacity

            off1 = ex.submit(project_frame_job, job_off1).result(timeout=120)
            assert off1.pid == child_pid
            _assert_slot_payload(slots[1], nb1, *ref_off1)
            _assert_slot_payload(slots[0], nb0, *ref_off0)

            on0 = ex.submit(project_frame_job, job_on0).result(timeout=120)
            on_payload = _slot_bytes(slots[0])
            assert on0.pid == child_pid
            _assert_slot_payload(slots[0], nb0, *ref_on0)
            assert on_payload[:nb0] != _expected_bytes(*ref_off0)
            # The other slot is untouched by this job.
            _assert_slot_payload(slots[1], nb1, *ref_off1)

            off_again = ex.submit(
                project_frame_job, job_off0_again
            ).result(timeout=120)
            assert off_again.pid == child_pid
            _assert_slot_payload(slots[0], nb0, *ref_off0)
            # The ON payload was overwritten by the reused OFF slot.
            assert _slot_bytes(slots[0])[:nb0] != on_payload[:nb0]

        # Compact result contract and frozen-ness.
        res = off0
        assert isinstance(res, ProjectionResult)
        with pytest.raises(dataclasses.FrozenInstanceError):
            res.index = 99
        assert [f.name for f in dataclasses.fields(ProjectionResult)] == [
            "index", "slot", "frame_id", "bbox", "nbytes", "pid",
            "decode_s", "reproject_s",
        ]
        assert res.index == job_off0.index
        assert res.slot == job_off0.slot
        assert res.frame_id == descs[0].frame_id.logical_path
        assert res.bbox == bboxes[0]
        assert res.nbytes == nb0
        assert type(res.pid) is int
        for value in (res.decode_s, res.reproject_s):
            assert isinstance(value, float) and math.isfinite(value) and value >= 0.0
        assert pickle.loads(pickle.dumps(res)) == res
        assert len(pickle.dumps(res)) < 512

        assert on0.bbox == bboxes[0]
        assert off1.bbox == bboxes[1]

        # Parent sentinel factors were never touched by any spawned child.
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before

        # Parent-only views -> existing ProjectionStore.stage -> contained crop.
        rgb_view, mask_view = projection_slot_views(slots[0], bboxes[0])
        assert rgb_view.flags.writeable is False
        assert mask_view.flags.writeable is False
        assert rgb_view.tobytes() == ref_off0[0].tobytes()
        assert mask_view.tobytes() == ref_off0[1].tobytes()
        with pytest.raises(ValueError):
            rgb_view[0, 0, 0] = 1.0

        store_root = tmp_path / "projection_store_root"
        store_root.mkdir()
        with ProjectionStore(store_root, max_bytes=nb0 * 4) as store:
            ref = store.stage(0, bboxes[0], rgb_view, mask_view)
            got_rgb, got_mask = read_projection_crop(ref, bboxes[0])
            assert got_rgb.tobytes() == ref_off0[0].tobytes()
            assert got_mask.tobytes() == ref_off0[1].tobytes()
            assert got_rgb.flags.writeable is True
            assert ref.nbytes == nb0


# ---------------------------------------------------------------------------
# 6. Rework-1: strict multiprocessing RawArray provenance for worker slots
# ---------------------------------------------------------------------------

def test_rework_rejects_ordinary_buffer_slot_types_and_mixed_tuples(tmp_path):
    import ctypes

    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    capacity = projection_nbytes(bbox) + 32
    ctx = mp.get_context("spawn")
    raw = ctx.RawArray("B", capacity)
    ns = np.zeros(capacity, dtype=np.uint8)
    plain = (ctypes.c_ubyte * capacity)()
    ba = bytearray(capacity)
    raw_bytes = bytes(capacity)

    bad_slots = (
        (ba,),
        (ns,),
        (plain,),
        (raw_bytes,),
        (raw, ns, ba),
        (raw, ba),
        (raw, ns),
        (raw, plain),
        (raw, raw_bytes),
        (raw, raw),
    )
    with _isolated_worker_state():
        for slots in bad_slots:
            with pytest.raises(ValueError):
                init_projection_worker(slots, canvas)
            assert ppw._WORKER_SLOTS is None
            assert ppw._WORKER_CANVAS is None
            assert ppw._WORKER_CAPACITY is None


def test_rework_failed_reinit_clears_state_and_recovers(tmp_path):
    import ctypes

    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 32
    ctx = mp.get_context("spawn")
    raw = ctx.RawArray("B", capacity)
    ns = np.zeros(capacity, dtype=np.uint8)
    plain = (ctypes.c_ubyte * capacity)()
    ba = bytearray(capacity)
    job = ProjectionJob(0, 0, descs[0], bbox, None)
    ref = _serial_plane(descs[0], canvas, bbox, None)

    with _isolated_worker_state():
        init_projection_worker((raw,), canvas)
        assert ppw._WORKER_SLOTS is not None

        for bad_slots in ((ns,), (ba,), (plain,), (raw, ns), (raw, ba), (raw, plain)):
            with pytest.raises(ValueError):
                init_projection_worker(bad_slots, canvas)
            assert ppw._WORKER_SLOTS is None
            assert ppw._WORKER_CANVAS is None
            assert ppw._WORKER_CAPACITY is None
            with pytest.raises(RuntimeError, match="not initialized"):
                project_frame_job(job)

        init_projection_worker((raw,), canvas)
        _fill_slot(raw)
        result = project_frame_job(job)
        assert result.pid == os.getpid()
        _assert_slot_payload(raw, nbytes, *ref)


def test_rework_valid_rawarray_real_spawn_path_still_passes(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 16
    ctx = mp.get_context("spawn")
    raw = ctx.RawArray("B", capacity)
    _fill_slot(raw)
    job = ProjectionJob(0, 0, descs[0], bbox, None)
    ref = _serial_plane(descs[0], canvas, bbox, None)

    with _isolated_worker_state():
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=ctx,
            initializer=init_projection_worker,
            initargs=((raw,), canvas),
        ) as ex:
            child_pid = ex.submit(os.getpid).result(timeout=60)
            result = ex.submit(project_frame_job, job).result(timeout=120)
            assert result.pid == child_pid
            assert result.pid != os.getpid()
    _assert_slot_payload(raw, nbytes, *ref)


def test_rework_parent_slot_views_still_accepts_ordinary_buffers(tmp_path):
    import ctypes

    bbox = (2, 4, 3, 6)
    h, w = 2, 3
    nbytes = projection_nbytes(bbox)
    for ordinary in (
        bytearray(nbytes),
        np.zeros(nbytes, dtype=np.uint8),
        (ctypes.c_ubyte * nbytes)(),
    ):
        rgb_view, mask_view = projection_slot_views(ordinary, bbox)
        assert rgb_view.shape == (h, w, 3)
        assert mask_view.shape == (h, w)
        assert rgb_view.flags.writeable is False
        assert mask_view.flags.writeable is False
    with pytest.raises(ValueError):
        projection_slot_views(bytes(nbytes), bbox)


# ---------------------------------------------------------------------------
# 7. Rework-2: parent provenance, factor disarm, result protocol, cleanup
# ---------------------------------------------------------------------------

def test_rework2_prepare_rejects_shallow_copy_and_foreign_wrapper(tmp_path):
    import ctypes

    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    capacity = projection_nbytes(bbox) + 32
    ctx = mp.get_context("spawn")
    donor = ctx.RawArray("B", capacity)
    _fill_slot(donor)
    donor_before = _slot_bytes(donor)

    shallow = copy.copy(donor)
    foreign = (ctypes.c_ubyte * capacity)()
    foreign._wrapper = donor._wrapper
    assert shallow._wrapper is donor._wrapper
    assert foreign._wrapper is donor._wrapper

    with _isolated_worker_state():
        for bad_slots in (
            (shallow,),
            (foreign,),
            (donor, shallow),
            (donor, foreign),
        ):
            with pytest.raises(ValueError):
                ppw.prepare_projection_initargs(bad_slots, canvas)
            assert ppw._WORKER_SLOTS is None
            assert ppw._WORKER_CANVAS is None
            assert ppw._WORKER_CAPACITY is None

            with pytest.raises(ValueError):
                init_projection_worker(bad_slots, canvas)
            assert ppw._WORKER_SLOTS is None
            assert ppw._WORKER_CANVAS is None
            assert ppw._WORKER_CAPACITY is None

        # Parent validation and failed local init never touched the donor.
        assert _slot_bytes(donor) == donor_before

        args = ppw.prepare_projection_initargs((donor,), canvas)
        assert args[0][0] is donor
        assert args[1] is canvas
        assert ppw._WORKER_SLOTS is None
        init_projection_worker(*args)
        assert ppw._WORKER_SLOTS is not None


def test_rework2_valid_spawn_via_prepare_canary_and_pixels(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    bboxes = [_frame_bbox(d, canvas) for d in descs]
    nb0 = projection_nbytes(bboxes[0])
    nb1 = projection_nbytes(bboxes[1])
    capacity = max(nb0, nb1) + 64
    ctx = mp.get_context("spawn")
    slots = tuple(ctx.RawArray("B", capacity) for _ in range(2))
    for slot in slots:
        _fill_slot(slot)

    factor = (1.17, 0.93, 1.21)
    job0 = ProjectionJob(0, 0, descs[0], bboxes[0], None)
    job1 = ProjectionJob(1, 1, descs[1], bboxes[1], factor)
    ref0 = _serial_plane(descs[0], canvas, bboxes[0], None)
    ref1 = _serial_plane(descs[1], canvas, bboxes[1], factor)
    ref1_off = _serial_plane(descs[1], canvas, bboxes[1], None)
    assert _expected_bytes(*ref1) != _expected_bytes(*ref1_off)

    initargs = ppw.prepare_projection_initargs(slots, canvas)
    assert initargs[0] is slots
    assert initargs[1] is canvas

    with _isolated_worker_state():
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=ctx,
            initializer=init_projection_worker,
            initargs=initargs,
        ) as ex:
            child_pid = ex.submit(os.getpid).result(timeout=60)
            assert child_pid != os.getpid()

            pid0, prior0, length0, addr0 = ex.submit(
                _child_probe_worker_slot_canary, 0, 0x11
            ).result(timeout=60)
            assert pid0 == child_pid
            assert prior0 == GUARD_BYTE
            assert length0 == capacity
            assert _slot_bytes(slots[0]) == bytes([0x11]) * capacity
            assert _slot_bytes(slots[1]) == bytes([GUARD_BYTE]) * capacity

            pid1, prior1, length1, addr1 = ex.submit(
                _child_probe_worker_slot_canary, 1, 0x22
            ).result(timeout=60)
            assert pid1 == child_pid
            assert prior1 == GUARD_BYTE
            assert length1 == capacity
            assert addr0 != addr1
            assert _slot_bytes(slots[0]) == bytes([0x11]) * capacity
            assert _slot_bytes(slots[1]) == bytes([0x22]) * capacity

            # Restore guards, then run the real jobs through the same child.
            for slot in slots:
                _fill_slot(slot)

            res0 = ex.submit(project_frame_job, job0).result(timeout=120)
            assert res0.pid == child_pid
            _assert_slot_payload(slots[0], nb0, *ref0)
            assert _slot_bytes(slots[1]) == bytes([GUARD_BYTE]) * capacity

            res1 = ex.submit(project_frame_job, job1).result(timeout=120)
            assert res1.pid == child_pid
            _assert_slot_payload(slots[1], nb1, *ref1)
            _assert_slot_payload(slots[0], nb0, *ref0)


def test_rework2_init_and_uninitialized_job_disarm_armed_factors(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 32
    ctx = mp.get_context("spawn")
    raw = ctx.RawArray("B", capacity)
    job = ProjectionJob(0, 0, descs[0], bbox, None)
    sentinel = {descs[0].frame_id.logical_path: (2.0, 3.0, 4.0)}
    ref = _serial_plane(descs[0], canvas, bbox, None)

    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(sentinel)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is not None
        with pytest.raises(ValueError):
            init_projection_worker((bytearray(capacity),), canvas)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        assert ppw._WORKER_SLOTS is None

        # Uninitialized job path must still disarm stale factors.
        zz._arm_relative_photometry_factors(sentinel)
        with pytest.raises(RuntimeError, match="not initialized"):
            project_frame_job(job)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None

        # Failed re-init after a valid init must also disarm factors.
        init_projection_worker((raw,), canvas)
        zz._arm_relative_photometry_factors(sentinel)
        with pytest.raises(ValueError):
            init_projection_worker((raw, bytearray(capacity)), canvas)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        assert ppw._WORKER_SLOTS is None

        # A subsequent decode is not contaminated by the stale sentinel.
        init_projection_worker((raw,), canvas)
        _fill_slot(raw)
        result = project_frame_job(job)
        assert result.pid == os.getpid()
        _assert_slot_payload(raw, nbytes, *ref)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None


def test_rework2_projection_result_views_requires_matching_success(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 16
    ctx = mp.get_context("spawn")
    slot = ctx.RawArray("B", capacity)
    _fill_slot(slot)
    job = ProjectionJob(7, 0, descs[0], bbox, None)
    result = ProjectionResult(
        index=7,
        slot=0,
        frame_id=descs[0].frame_id.logical_path,
        bbox=bbox,
        nbytes=nbytes,
        pid=os.getpid(),
        decode_s=0.1,
        reproject_s=0.2,
    )

    rgb_view, mask_view = ppw.projection_result_slot_views(job, result, slot)
    assert rgb_view.shape == (
        bbox[1] - bbox[0], bbox[3] - bbox[2], 3
    )
    assert mask_view.shape == (bbox[1] - bbox[0], bbox[3] - bbox[2])
    assert rgb_view.flags.writeable is False
    assert mask_view.flags.writeable is False

    with pytest.raises((TypeError, ValueError)):
        ppw.projection_result_slot_views(job, None, slot)
    with pytest.raises(TypeError):
        ppw.projection_result_slot_views(job, object(), slot)

    bad_results = (
        dataclasses.replace(result, index=8),
        dataclasses.replace(result, slot=1),
        dataclasses.replace(result, frame_id="other.fits"),
        dataclasses.replace(
            result, bbox=(bbox[0], bbox[1], bbox[2], bbox[3] + 1)
        ),
        dataclasses.replace(result, nbytes=nbytes + 1),
        dataclasses.replace(result, nbytes=True),
    )
    for bad in bad_results:
        with pytest.raises(ValueError):
            ppw.projection_result_slot_views(job, bad, slot)


def test_rework2_second_write_failure_no_result_and_full_rewrite(
    tmp_path, monkeypatch
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 32
    ctx = mp.get_context("spawn")
    raw = ctx.RawArray("B", capacity)
    _fill_slot(raw)
    before = _slot_bytes(raw)
    job = ProjectionJob(0, 0, descs[0], bbox, None)
    ref = _serial_plane(descs[0], canvas, bbox, None)

    with _isolated_worker_state():
        init_projection_worker((raw,), canvas)
        target_mv = ppw._WORKER_SLOTS[0]
        original_frombuffer = ppw.np.frombuffer
        created = []

        def intercept(*args, **kwargs):
            if (
                args
                and args[0] is target_mv
                and kwargs.get("dtype") is np.uint8
            ):
                proxy = _FailingSecondWrite(
                    original_frombuffer(*args, **kwargs)
                )
                created.append(proxy)
                return proxy
            return original_frombuffer(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(ppw.np, "frombuffer", intercept)
            with pytest.raises(
                RuntimeError, match="injected second slot write"
            ) as exc_info:
                project_frame_job(job)

        assert len(created) == 1
        assert created[0].write_calls == 2
        _assert_j1_traceback_locals_cleared(
            exc_info.value.__traceback__,
            (
                "slot_mv", "slot_array", "rgb", "valid", "rgb_c",
                "mask_c", "rgb_view", "mask_view", "stream", "provider",
            ),
        )
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        with pytest.raises((TypeError, ValueError)):
            ppw.projection_result_slot_views(job, None, raw)

        after = _slot_bytes(raw)
        assert after[:nbytes] != before[:nbytes]
        assert after[nbytes:] == bytes([GUARD_BYTE]) * (capacity - nbytes)

        # A failed slot is never published; a complete rewrite is valid.
        del exc_info
        created.clear()
        _fill_slot(raw)
        result = project_frame_job(job)
        assert result.pid == os.getpid()
        _assert_slot_payload(raw, nbytes, *ref)


def test_rework2_second_frombuffer_failure_clears_j1_frames(
    tmp_path, monkeypatch
):
    import sys

    bbox = (2, 4, 3, 6)
    nbytes = projection_nbytes(bbox)
    capacity = nbytes + 7
    ctx = mp.get_context("spawn")
    slot = ctx.RawArray("B", capacity)
    _fill_slot(slot)
    original_frombuffer = ppw.np.frombuffer
    calls = []
    first_rgb_readonly = []

    def intercept(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            caller = sys._getframe(1)
            first_rgb = caller.f_locals.get("rgb")
            first_rgb_readonly.append(
                isinstance(first_rgb, np.ndarray)
                and first_rgb.flags.writeable is False
            )
            raise RuntimeError("injected second frombuffer")
        return original_frombuffer(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(ppw.np, "frombuffer", intercept)
        with pytest.raises(
            RuntimeError, match="injected second frombuffer"
        ) as exc_info:
            projection_slot_views(slot, bbox)

    assert len(calls) == 2
    assert first_rgb_readonly == [True]
    _assert_j1_traceback_locals_cleared(
        exc_info.value.__traceback__, ("mv", "rgb", "mask", "slot")
    )


# ---------------------------------------------------------------------------
# Rework-2 test-only helpers
# ---------------------------------------------------------------------------

def _assert_j1_traceback_locals_cleared(tb, names):
    j1_path = Path(ppw.__file__).resolve()
    found = False
    while tb is not None:
        frame = tb.tb_frame
        if Path(frame.f_code.co_filename).resolve() == j1_path:
            found = True
            for name in names:
                assert frame.f_locals.get(name) is None, (
                    f"J1 frame {frame.f_code.co_name} retained {name}"
                )
        tb = tb.tb_next
    assert found, "expected at least one J1 traceback frame"


def _child_probe_worker_slot_canary(slot_index, write_value):
    import ctypes
    import os as _os
    import numpy as _np
    from zemosaic.core.zegrid import photometric_projection_worker as _ppw

    mv = _ppw._WORKER_SLOTS[slot_index]
    arr = _np.frombuffer(mv, dtype=_np.uint8)
    prior = int(arr[0])
    length = int(len(arr))
    addr = int(ctypes.addressof(ctypes.c_ubyte.from_buffer(mv)))
    arr[:] = int(write_value)
    return (_os.getpid(), prior, length, addr)


class _FailingSecondWrite:
    def __init__(self, array):
        self._array = array
        self.write_calls = 0

    def __setitem__(self, key, value):
        self.write_calls += 1
        if self.write_calls == 2:
            raise RuntimeError("injected second slot write")
        self._array[key] = value


def test_rework2_prepare_does_not_disarm_parent_factors(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    bbox = _frame_bbox(descs[0], canvas)
    capacity = projection_nbytes(bbox) + 16
    ctx = mp.get_context("spawn")
    raw = ctx.RawArray("B", capacity)
    sentinel = {descs[0].frame_id.logical_path: (1.5, 1.25, 1.75)}

    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(sentinel)
        before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
        args = ppw.prepare_projection_initargs((raw,), canvas)
        assert args[0][0] is raw
        assert args[1] is canvas
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == before

        shallow = copy.copy(raw)
        with pytest.raises(ValueError):
            ppw.prepare_projection_initargs((shallow,), canvas)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == before
