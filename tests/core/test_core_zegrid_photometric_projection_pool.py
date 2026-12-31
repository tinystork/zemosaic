"""ZM-550-M3d7j2 — bounded projection-cache pool tests.

The deterministic tests drive ``build_projection_batch`` with a scripted
``ProcessPoolExecutor`` replacement backed by real ``concurrent.futures``
futures. They cover slot reuse, reversed completion order, strict order of
returned ``ProjectionRef`` values, bounded one-job-per-slot submissions,
fail-closed future errors, discordant metadata, stage failure, parent-only
staging, exact view release and pre-spawn validation.

One additional test performs a real spawn ``ProcessPoolExecutor`` run with one
worker process over tiny temporary synthetic FITS frames. It verifies OFF/ON
factor transitions, bitwise parity with serial provider reads (including
masks), slot reuse, parent-only synchronous staging and untouched parent
factors. No production runtime, corpus, Windows path or existing file is used
or modified by this module.
"""

from __future__ import annotations

import contextlib
import copy
import multiprocessing as mp
import os
from concurrent.futures import Future

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_projection_pool as ppp
from zemosaic.core.zegrid import photometric_projection_worker as ppw
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    ProjectionStore,
    projection_nbytes,
    read_projection_crop,
)
from zemosaic.core.zegrid.photometric_projection_worker import (
    ProjectionJob,
    ProjectionResult,
    init_projection_worker,
)

WORLD_SEED = 20261231
GUARD_BYTE = 0xA5


# ---------------------------------------------------------------------------
# Synthetic descriptors / slots / fake executor / recording store
# ---------------------------------------------------------------------------

def _canvas(width: int = 16, height: int = 16):
    return zg.GlobalCanvas(
        canvas_id="pool-test",
        wcs_header="",
        width=width,
        height=height,
        resolution_deg=0.001,
    )


def _frame(name: str, h: int = 8, w: int = 8):
    return zg.FrameDescriptor(
        frame_id=zg.FrameId(name),
        source_path=f"/tmp/{name}",
        shape_hw=(h, w),
        wcs_header="",
        header_sha256="",
        instrument="",
    )


def _result_for(job: ProjectionJob, **overrides):
    values = dict(
        index=job.index,
        slot=job.slot,
        frame_id=job.frame.frame_id.logical_path,
        bbox=job.bbox,
        nbytes=projection_nbytes(job.bbox),
        pid=12345,
        decode_s=0.0,
        reproject_s=0.0,
    )
    values.update(overrides)
    return ProjectionResult(**values)


class _FakeExecutor:
    """Scripted stand-in for ProcessPoolExecutor using real Futures."""

    def __init__(
        self,
        *,
        max_workers,
        mp_context,
        initializer,
        initargs,
        on_submit=None,
    ):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.initializer = initializer
        self.initargs = initargs
        self.on_submit = on_submit
        self.submitted = []
        self.futures = []
        self.by_index = {}
        self.shutdown_calls = []

    def submit(self, fn, job):
        fut = Future()
        self.submitted.append((fn, job, fut))
        self.futures.append(fut)
        self.by_index[job.index] = (job, fut)
        if self.on_submit is not None:
            self.on_submit(self, job, fut)
        return fut

    def complete(self, index, result=None, exc=None):
        job, fut = self.by_index[index]
        if fut.done():
            return
        if exc is not None:
            fut.set_exception(exc)
        else:
            if result is None:
                result = _result_for(job)
            fut.set_result(result)

    def shutdown(self, wait=False, cancel_futures=False):
        self.shutdown_calls.append((wait, cancel_futures))
        if cancel_futures:
            for fut in self.futures:
                if not fut.done():
                    fut.cancel()


class _RecordingStore:
    """Parent-side store stub recording stage calls without touching disk."""

    def __init__(self, fail_at=None, boom=None):
        self.calls = []
        self.fail_at = fail_at
        self.boom = boom if boom is not None else RuntimeError("stage failed")
        self.closed = False
        self.cleared = False

    def stage(self, index, bbox, rgb, valid):
        self.calls.append({
            "index": index,
            "bbox": tuple(bbox),
            "rgb_shape": tuple(rgb.shape),
            "valid_shape": tuple(valid.shape),
            "rgb_dtype": rgb.dtype,
            "valid_dtype": valid.dtype,
            "rgb_writeable": rgb.flags.writeable,
            "valid_writeable": valid.flags.writeable,
        })
        if self.fail_at == index:
            raise self.boom
        return ProjectionRef(
            path=f"/tmp/pool-test-{index}.proj",
            index=index,
            bbox=tuple(bbox),
            nbytes=projection_nbytes(bbox),
        )

    def close(self):
        self.closed = True

    def clear(self):
        self.cleared = True


def _install_fake_executor(monkeypatch, on_submit):
    created = []

    def factory(**kwargs):
        executor = _FakeExecutor(on_submit=on_submit, **kwargs)
        created.append(executor)
        return executor

    monkeypatch.setattr(ppp, "ProcessPoolExecutor", factory)
    return created


def _install_failing_spawn(monkeypatch):
    calls = []

    def fail_spawn(**kwargs):
        calls.append(kwargs)
        raise AssertionError("ProcessPoolExecutor must not be created")

    monkeypatch.setattr(ppp, "ProcessPoolExecutor", fail_spawn)
    return calls


def _make_fake_inputs(n: int = 4, *, capacity: int = 64):
    canvas = _canvas()
    frames = tuple(_frame(f"f{i}") for i in range(n))
    bboxes = ((0, 2, 0, 2),) * n
    ctx = mp.get_context("spawn")
    return canvas, frames, bboxes, ctx


# ---------------------------------------------------------------------------
# Deterministic fake-executor tests
# ---------------------------------------------------------------------------

def test_fake_pool_reuses_two_slots_in_reversed_order(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(4)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(2))
    factor = (1.1, 0.9, 1.2)
    relative_factors = (None, factor, None, factor)
    store = _RecordingStore()

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append((job.index, result.index, id(slot)))
        assert slot is slots[job.slot]
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 1:
            executor.complete(1)
        elif job.index == 2:
            executor.complete(0)
        elif job.index == 3:
            executor.complete(2)
            executor.complete(3)

    created = _install_fake_executor(monkeypatch, on_submit)
    refs = ppp.build_projection_batch(
        frames=frames,
        bboxes=bboxes,
        relative_factors=relative_factors,
        canvas=canvas,
        store=store,
        slots=slots,
    )

    assert len(created) == 1
    executor = created[0]
    assert executor.max_workers == 2
    assert executor.mp_context.get_start_method() == "spawn"
    assert executor.initializer is init_projection_worker
    assert executor.initargs[0] is slots
    assert executor.initargs[1] is canvas
    assert executor.shutdown_calls == [(True, False)]

    submitted = [(job.index, job.slot) for _fn, job, _fut in executor.submitted]
    assert submitted == [(0, 0), (1, 1), (2, 1), (3, 0)]
    assert [call["index"] for call in store.calls] == [1, 0, 2, 3]
    assert [call[0] for call in view_calls] == [1, 0, 2, 3]
    assert tuple(ref.index for ref in refs) == (0, 1, 2, 3)
    assert all(ref.bbox == (0, 2, 0, 2) for ref in refs)
    for call in store.calls:
        assert call["rgb_dtype"] == np.float32
        assert call["valid_dtype"] == np.bool_
        assert call["rgb_shape"] == (2, 2, 3)
        assert call["valid_shape"] == (2, 2)
        assert call["rgb_writeable"] is False
        assert call["valid_writeable"] is False
    assert store.closed is False
    assert store.cleared is False


def test_fake_pool_partial_future_failure_stops_and_cancels_pending(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(4)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(2))
    store = _RecordingStore()
    boom = RuntimeError("future boom")

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append(job.index)
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 0:
            executor.complete(0)
        elif job.index == 2:
            executor.complete(1, exc=boom)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,) * 4,
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [job.index for _fn, job, _fut in executor.submitted] == [0, 1, 2]
    assert [call["index"] for call in store.calls] == [0]
    assert view_calls == [0]
    assert executor.shutdown_calls == [(True, True)]
    assert executor.by_index[2][1].cancelled()
    assert store.closed is False
    assert store.cleared is False


def test_fake_pool_failed_first_future_no_read_or_stage(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(3)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(2))
    store = _RecordingStore()
    boom = RuntimeError("first future boom")

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append(job.index)
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 1:
            executor.complete(1, exc=boom)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,) * 3,
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [job.index for _fn, job, _fut in executor.submitted] == [0, 1]
    assert store.calls == []
    assert view_calls == []
    assert executor.shutdown_calls == [(True, True)]
    assert executor.by_index[0][1].cancelled()
    assert store.closed is False
    assert store.cleared is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"index": 7},
        {"slot": 1},
        {"frame_id": "other.fits"},
        {"bbox": (0, 1, 0, 1)},
        {"nbytes": 999},
    ],
)
def test_fake_pool_discordant_metadata_rejected_before_stage(
    monkeypatch, overrides
):
    canvas, frames, bboxes, ctx = _make_fake_inputs(1)
    slots = (ctx.RawArray("B", 64),)
    store = _RecordingStore()

    slot_view_calls = []
    real_slot_views = ppw.projection_slot_views

    def recording_slot_views(slot, bbox):
        slot_view_calls.append((id(slot), bbox))
        return real_slot_views(slot, bbox)

    monkeypatch.setattr(ppw, "projection_slot_views", recording_slot_views)

    def on_submit(executor, job, fut):
        if job.index == 0:
            executor.complete(0, result=_result_for(job, **overrides))

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(ValueError):
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,),
            canvas=canvas,
            store=store,
            slots=slots,
        )

    executor = created[0]
    assert store.calls == []
    assert slot_view_calls == []
    assert executor.shutdown_calls == [(True, True)]


def test_fake_pool_stage_failure_preserves_exception_and_releases_views(
    monkeypatch,
):
    canvas, frames, bboxes, ctx = _make_fake_inputs(1)
    slots = (ctx.RawArray("B", 64),)
    boom = RuntimeError("stage boom")
    store = _RecordingStore(fail_at=0, boom=boom)

    captured_mvs = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        views = real_views(job, result, slot)
        for view in views:
            obj = view
            while obj is not None:
                if isinstance(obj, memoryview):
                    captured_mvs.append(obj)
                obj = getattr(obj, "base", None)
        return views

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 0:
            executor.complete(0)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,),
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [call["index"] for call in store.calls] == [0]
    assert executor.shutdown_calls == [(True, True)]
    assert store.closed is False
    assert store.cleared is False
    assert captured_mvs
    for mv in captured_mvs:
        with pytest.raises(ValueError):
            _ = mv.nbytes


def test_validation_rejects_copy_slots_and_insufficient_capacity_before_spawn(
    monkeypatch,
):
    canvas, frames, bboxes, ctx = _make_fake_inputs(1)
    calls = _install_failing_spawn(monkeypatch)

    good_slot = ctx.RawArray("B", 64)
    with pytest.raises(ValueError):
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,),
            canvas=canvas,
            store=_RecordingStore(),
            slots=(copy.copy(good_slot),),
        )
    assert calls == []

    small_slot = ctx.RawArray("B", 10)
    with pytest.raises(ValueError, match="capacity"):
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,),
            canvas=canvas,
            store=_RecordingStore(),
            slots=(small_slot,),
        )
    assert calls == []


def test_validation_rejects_empty_or_mismatched_sequences_before_spawn(
    monkeypatch,
):
    canvas = _canvas()
    frame = _frame("f0")
    bbox = (0, 1, 0, 1)
    ctx = mp.get_context("spawn")
    slot = ctx.RawArray("B", 64)
    calls = _install_failing_spawn(monkeypatch)

    with pytest.raises(ValueError, match="non-empty"):
        ppp.build_projection_batch(
            frames=(),
            bboxes=(),
            relative_factors=(),
            canvas=canvas,
            store=_RecordingStore(),
            slots=(slot,),
        )
    with pytest.raises(ValueError, match="bboxes length"):
        ppp.build_projection_batch(
            frames=(frame,),
            bboxes=(),
            relative_factors=(None,),
            canvas=canvas,
            store=_RecordingStore(),
            slots=(slot,),
        )
    with pytest.raises(ValueError, match="relative_factors length"):
        ppp.build_projection_batch(
            frames=(frame,),
            bboxes=(bbox,),
            relative_factors=(),
            canvas=canvas,
            store=_RecordingStore(),
            slots=(slot,),
        )
    with pytest.raises(ValueError, match="slots length"):
        ppp.build_projection_batch(
            frames=(frame,),
            bboxes=(bbox,),
            relative_factors=(None,),
            canvas=canvas,
            store=_RecordingStore(),
            slots=(slot, slot),
        )
    assert calls == []


# ---------------------------------------------------------------------------
# Real spawn test (one worker process, tiny temporary FITS)
# ---------------------------------------------------------------------------

def _make_tan_rgb_frames(folder, *, n=2, h=32, w=36):
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0011, 0.0], [0.0, 0.0011]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(WORLD_SEED + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(
            ((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))
        ):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 11.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"pool_w{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"pool_w{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


@contextlib.contextmanager
def _isolated_worker_state():
    saved_worker = (
        ppw._WORKER_SLOTS,
        ppw._WORKER_CANVAS,
        ppw._WORKER_CAPACITY,
        zz._RELATIVE_PHOTOMETRY_FACTORS,
    )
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
    saved_factors = zz._RELATIVE_PHOTOMETRY_FACTORS
    try:
        if factor is None:
            zz._arm_relative_photometry_factors(None)
        else:
            zz._arm_relative_photometry_factors(
                {desc.frame_id.logical_path: factor}
            )
        provider = zpp.FitsWcsPhotometricProvider(
            [desc], canvas, zz._gauge_decode
        )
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


class _ParentRecordingStore:
    def __init__(self, real_store, expected):
        self.real_store = real_store
        self.expected = expected
        self.parent_pid = os.getpid()
        self.stage_pids = []
        self.stage_records = []
        self.stage_payloads = []
        self.closed = False

    def stage(self, index, bbox, rgb, valid):
        exp_rgb, exp_valid = self.expected[index]
        rgb_bytes = np.ascontiguousarray(rgb, dtype=np.float32).tobytes()
        valid_bytes = np.ascontiguousarray(valid, dtype=np.bool_).tobytes()
        assert rgb_bytes == np.ascontiguousarray(
            exp_rgb, dtype=np.float32
        ).tobytes()
        assert valid_bytes == np.ascontiguousarray(
            exp_valid, dtype=np.bool_
        ).tobytes()
        assert rgb.flags.writeable is False
        assert valid.flags.writeable is False
        pid = os.getpid()
        assert pid == self.parent_pid
        self.stage_pids.append(pid)
        self.stage_records.append({
            "index": index,
            "bbox": tuple(bbox),
            "rgb_shape": tuple(rgb.shape),
            "valid_shape": tuple(valid.shape),
            "rgb_dtype": rgb.dtype,
            "valid_dtype": valid.dtype,
            "rgb_writeable": rgb.flags.writeable,
            "valid_writeable": valid.flags.writeable,
        })
        self.stage_payloads.append((rgb_bytes, valid_bytes))
        return self.real_store.stage(index, bbox, rgb, valid)

    def close(self):
        self.closed = True
        return self.real_store.close()

    def clear(self):
        self.closed = True
        return self.real_store.clear()


def test_real_spawn_batch_off_on_parity_store_and_parent_factors(
    tmp_path, monkeypatch
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=32, w=36)
    canvas = zg.build_canvas(descs)
    bboxes = tuple(_frame_bbox(desc, canvas) for desc in descs)
    capacity = max(projection_nbytes(bbox) for bbox in bboxes) + 64
    ctx = mp.get_context("spawn")
    slots = (ctx.RawArray("B", capacity),)
    _fill_slot(slots[0])

    factor = (1.17, 0.93, 1.21)
    frames = (descs[0], descs[1], descs[0], descs[1])
    batch_bboxes = (bboxes[0], bboxes[1], bboxes[0], bboxes[1])
    relative_factors = (None, factor, factor, None)

    expected = [
        _serial_plane(descs[0], canvas, bboxes[0], None),
        _serial_plane(descs[1], canvas, bboxes[1], factor),
        _serial_plane(descs[0], canvas, bboxes[0], factor),
        _serial_plane(descs[1], canvas, bboxes[1], None),
    ]
    assert expected[0][0].tobytes() != expected[2][0].tobytes()
    assert expected[1][0].tobytes() != expected[3][0].tobytes()

    store_root = tmp_path / "projection_store"
    store_root.mkdir()
    max_bytes = sum(projection_nbytes(bbox) for bbox in batch_bboxes) + 4096
    created = []
    real_executor = ppp.ProcessPoolExecutor

    def recording_executor(**kwargs):
        created.append(kwargs)
        return real_executor(**kwargs)

    monkeypatch.setattr(ppp, "ProcessPoolExecutor", recording_executor)

    with ProjectionStore(store_root, max_bytes=max_bytes) as store:
        recording_store = _ParentRecordingStore(store, expected)
        with _isolated_worker_state():
            sentinel = {
                desc.frame_id.logical_path: (1.5, 1.25, 1.75)
                for desc in descs
            }
            zz._arm_relative_photometry_factors(sentinel)
            parent_obj = zz._RELATIVE_PHOTOMETRY_FACTORS
            parent_before = copy.deepcopy(parent_obj)

            refs = ppp.build_projection_batch(
                frames=frames,
                bboxes=batch_bboxes,
                relative_factors=relative_factors,
                canvas=canvas,
                store=recording_store,
                slots=slots,
            )

            assert zz._RELATIVE_PHOTOMETRY_FACTORS is parent_obj
            assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before

        assert isinstance(refs, tuple)
        assert len(refs) == 4
        assert [ref.index for ref in refs] == [0, 1, 2, 3]
        for index, ref in enumerate(refs):
            assert isinstance(ref, ProjectionRef)
            assert ref.bbox == batch_bboxes[index]
            assert ref.nbytes == projection_nbytes(batch_bboxes[index])
            got_rgb, got_mask = read_projection_crop(
                ref, batch_bboxes[index]
            )
            exp_rgb, exp_mask = expected[index]
            assert got_rgb.dtype == np.float32
            assert got_mask.dtype == np.bool_
            assert got_rgb.tobytes() == np.ascontiguousarray(
                exp_rgb, dtype=np.float32
            ).tobytes()
            assert got_mask.tobytes() == np.ascontiguousarray(
                exp_mask, dtype=np.bool_
            ).tobytes()

        assert recording_store.parent_pid == os.getpid()
        assert recording_store.stage_pids == [os.getpid()] * 4
        assert [
            record["index"] for record in recording_store.stage_records
        ] == [0, 1, 2, 3]
        assert all(
            not record["rgb_writeable"]
            and not record["valid_writeable"]
            for record in recording_store.stage_records
        )
        assert recording_store.closed is False

    assert len(created) == 1
    kwargs = created[0]
    assert kwargs["max_workers"] == 1
    assert kwargs["initializer"] is init_projection_worker
    assert kwargs["mp_context"].get_start_method() == "spawn"
    initargs = kwargs["initargs"]
    assert initargs[0] is slots
    assert initargs[1] is canvas

    max_nbytes = max(projection_nbytes(bbox) for bbox in batch_bboxes)
    tail = _slot_bytes(slots[0])[max_nbytes:]
    assert tail == bytes([GUARD_BYTE]) * (capacity - max_nbytes)


# ---------------------------------------------------------------------------
# Rework-1: observe already-done failures before every submit and stage
# ---------------------------------------------------------------------------

def test_rework1_initial_submit_failure_stops_before_second_slot(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(4)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(2))
    store = _RecordingStore()
    boom = RuntimeError("initial submit boom")

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append(job.index)
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 0:
            executor.complete(0, exc=boom)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,) * 4,
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [job.index for _fn, job, _fut in executor.submitted] == [0]
    assert store.calls == []
    assert view_calls == []
    assert executor.shutdown_calls == [(True, True)]
    assert store.closed is False
    assert store.cleared is False


def test_rework1_simultaneous_success_and_error_no_stage(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(4)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(2))
    store = _RecordingStore()
    boom = RuntimeError("simultaneous boom")

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append(job.index)
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 1:
            executor.complete(0)
            executor.complete(1, exc=boom)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,) * 4,
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [job.index for _fn, job, _fut in executor.submitted] == [0, 1]
    assert store.calls == []
    assert view_calls == []
    assert executor.shutdown_calls == [(True, True)]
    assert store.closed is False
    assert store.cleared is False


def test_rework1_error_during_stage_stops_before_next_submit(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(4)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(2))
    boom = RuntimeError("during stage boom")
    trigger_state = {}

    class _TriggerStore(_RecordingStore):
        def stage(self, index, bbox, rgb, valid):
            ref = super().stage(index, bbox, rgb, valid)
            if index == 0:
                trigger_state["executor"].complete(1, exc=boom)
            return ref

    store = _TriggerStore()

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append(job.index)
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 1:
            trigger_state["executor"] = executor
            executor.complete(0)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,) * 4,
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [job.index for _fn, job, _fut in executor.submitted] == [0, 1]
    assert [call["index"] for call in store.calls] == [0]
    assert view_calls == [0]
    assert executor.shutdown_calls == [(True, True)]
    assert store.closed is False
    assert store.cleared is False


def test_rework1_error_at_submit_two_with_more_slots_to_fill(monkeypatch):
    canvas, frames, bboxes, ctx = _make_fake_inputs(6)
    slots = tuple(ctx.RawArray("B", 64) for _ in range(4))
    store = _RecordingStore()
    boom = RuntimeError("submit two boom")

    view_calls = []
    real_views = ppw.projection_result_slot_views

    def recording_views(job, result, slot):
        view_calls.append(job.index)
        return real_views(job, result, slot)

    monkeypatch.setattr(ppp, "projection_result_slot_views", recording_views)

    def on_submit(executor, job, fut):
        if job.index == 2:
            executor.complete(2, exc=boom)

    created = _install_fake_executor(monkeypatch, on_submit)
    with pytest.raises(RuntimeError) as excinfo:
        ppp.build_projection_batch(
            frames=frames,
            bboxes=bboxes,
            relative_factors=(None,) * 6,
            canvas=canvas,
            store=store,
            slots=slots,
        )

    assert excinfo.value is boom
    executor = created[0]
    assert [job.index for _fn, job, _fut in executor.submitted] == [0, 1, 2]
    assert store.calls == []
    assert view_calls == []
    assert executor.shutdown_calls == [(True, True)]
    assert store.closed is False
    assert store.cleared is False
