"""ZM-550-M3d7j2 — bounded parent-side pool for projection-cache builds.

This module is the isolated pool primitive for building D2 / D2 bis
projection-cache planes through the J1 projection worker. It is deliberately
*not* wired into any runtime, scheduler, RAM/CPU admission path or activation
path.

Contract
--------
``build_projection_batch`` receives already aligned sequences of
``FrameDescriptor`` objects, full projected canvas bboxes and per-frame
relative-photometry factors (``None`` or one RGB triplet), a parent-owned
``ProjectionStore`` and a non-empty tuple of already allocated, already
budgeted ``RawArray('B', capacity)`` slots. It returns a tuple of
``ProjectionRef`` in index order ``0..n-1``.

The pool uses only the J1 worker API. It validates all structural input and
slot/canvas provenance through ``prepare_projection_initargs`` before any
process spawn, and passes the *exact* tuple returned by that helper as
``initargs`` to ``ProcessPoolExecutor(..., mp_context=spawn,
initializer=init_projection_worker)``. At most one job per slot is in flight;
each slot is reused only after the parent synchronously staged the previous
job and released its views. No pixel-plane copy is made in the parent. All
staging happens in the parent; errors stop new submissions, cancel pending
futures, shut the pool down and propagate the original exception. The caller
owns the store and must discard it if this function raises.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_worker as _pair_worker
from zemosaic.core.zegrid.photometric_projection_store import projection_nbytes
from zemosaic.core.zegrid.photometric_projection_worker import (
    ProjectionJob,
    init_projection_worker,
    prepare_projection_initargs,
    project_frame_job,
    projection_result_slot_views,
)

__all__ = ["build_projection_batch"]

_POOL_STOP_ATTR = "_zemosaic_projection_pool_stopped"


def _record_pool_stop_state(exc, store, stopped: bool) -> None:
    """Record whether the pool was stopped, without masking the primary error.

    Primary channel: a boolean attribute on the exact primary exception.
    If that marking is impossible, a positive stop witness is recorded on the
    store object instead. The original exception always propagates unchanged.
    """
    value = bool(stopped)
    try:
        setattr(exc, _POOL_STOP_ATTR, value)
        return
    except BaseException:
        pass
    try:
        setattr(store, _POOL_STOP_ATTR, value)
    except BaseException:
        pass


def _is_plain_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_bbox(bbox, canvas):
    if not isinstance(canvas, zg.GlobalCanvas):
        raise TypeError(
            f"canvas must be a geometry.GlobalCanvas, got "
            f"{type(canvas).__name__}"
        )
    if (not isinstance(bbox, (tuple, list)) or len(bbox) != 4
            or any(not _is_plain_int(v) for v in bbox)):
        raise ValueError(
            "bbox must be a 4-tuple of integers (y0, y1, x0, x1), "
            f"got {bbox!r}"
        )
    y0, y1, x0, x1 = (int(v) for v in bbox)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"bbox must be nonempty (y1 > y0 and x1 > x0), got {bbox!r}"
        )
    height = int(canvas.height)
    width = int(canvas.width)
    if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
        raise ValueError(
            f"bbox {bbox!r} is not contained in canvas ({height}, {width})"
        )
    return (y0, y1, x0, x1)


def _validate_sequence_lengths(frames, bboxes, relative_factors):
    try:
        n = len(frames)
    except TypeError as exc:
        raise TypeError("frames must be a sized sequence") from exc
    if n == 0:
        raise ValueError("frames must be a non-empty sequence")
    try:
        n_bboxes = len(bboxes)
    except TypeError as exc:
        raise TypeError("bboxes must be a sized sequence") from exc
    if n_bboxes != n:
        raise ValueError(
            f"bboxes length {n_bboxes} != frames length {n}"
        )
    try:
        n_factors = len(relative_factors)
    except TypeError as exc:
        raise TypeError("relative_factors must be a sized sequence") from exc
    if n_factors != n:
        raise ValueError(
            f"relative_factors length {n_factors} != frames length {n}"
        )
    return n


def _validate_frame(frame, position):
    if not isinstance(frame, zg.FrameDescriptor):
        raise TypeError(
            f"frames[{position}] must be a FrameDescriptor, got "
            f"{type(frame).__name__}"
        )
    frame_id = getattr(getattr(frame, "frame_id", None), "logical_path", None)
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError(
            f"frames[{position}] carries an invalid logical path: {frame!r}"
        )
    return frame


def _validate_relative_factor(factor, frame_id, position):
    if factor is None:
        return None
    validated = _pair_worker._validate_relative_factors(
        {frame_id: factor}, [frame_id]
    )
    if validated is None:
        return None
    return validated[frame_id]


def _validate_slots_basic(slots, n):
    if not isinstance(slots, tuple):
        raise TypeError(
            "slots must be a tuple of writable byte buffers, got "
            f"{type(slots).__name__}"
        )
    if not slots:
        raise ValueError("slots must be a non-empty tuple")
    if len(slots) > n:
        raise ValueError(
            f"slots length {len(slots)} exceeds frames length {n}"
        )


def _release_projection_views(views):
    """Release every memoryview backing the returned slot views."""
    if views is None:
        return
    released = set()
    for view in views:
        obj = view
        while obj is not None:
            if isinstance(obj, memoryview):
                ident = id(obj)
                if ident not in released:
                    try:
                        obj.release()
                    except Exception:
                        pass
                    released.add(ident)
            obj = getattr(obj, "base", None)


def _raise_if_done_failed(pending):
    """Propagate the first already-finished failed/cancelled pending future.

    Inspects only futures that are already done (never blocks on running
    futures) in deterministic job-index order. A done success is not consumed
    by this check: its ``result()`` is simply re-read later when the normal
    parent staging path handles it. A done failure or cancellation propagates
    the original exception before any slot view or new submission.
    """
    for future in sorted(pending, key=lambda fut: pending[fut].index):
        if future.done():
            future.result()


def build_projection_batch(
    *,
    frames,
    bboxes,
    relative_factors,
    canvas,
    store,
    slots,
):
    """Build one bounded batch of projected planes into a parent-owned store.

    Parameters are already aligned by index: ``frames[i]`` is projected with
    ``bboxes[i]`` and ``relative_factors[i]`` (``None`` or an RGB triplet) into
    ``slots[i % len(slots)]`` for the first wave and then into whichever slot
    completes a job first. ``slots`` must be an existing tuple of equal-size
    ``RawArray('B', capacity)`` objects; this function never allocates, grows,
    budgets or closes them. ``store`` is an open parent-owned
    ``ProjectionStore``; this function never closes or clears it.

    Validation is entirely parent-side and completes before any spawn. The
    exact return of :func:`prepare_projection_initargs` is passed as
    ``initargs``. No relative-photometry factors are armed or modified in the
    parent process.

    Returns a tuple of ``ProjectionRef`` objects in index order ``0..n-1``.
    On any error, no partial tuple is returned: pending futures are cancelled,
    the pool is shut down with ``wait=True, cancel_futures=True`` and the
    original exception is propagated. The caller must discard the store after
    an error.
    """
    n = _validate_sequence_lengths(frames, bboxes, relative_factors)
    _validate_slots_basic(slots, n)
    if not callable(getattr(store, "stage", None)):
        raise TypeError("store must expose a callable stage(index, bbox, rgb, valid)")

    validated = []
    for position in range(n):
        frame = _validate_frame(frames[position], position)
        bbox = _validate_bbox(bboxes[position], canvas)
        factor = _validate_relative_factor(
            relative_factors[position],
            frame.frame_id.logical_path,
            position,
        )
        validated.append((frame, bbox, factor))

    # Exact J1 parent-side provenance validation and returned initargs.
    initargs = prepare_projection_initargs(slots, canvas)
    capacity = len(slots[0])
    for position, (_frame, bbox, _factor) in enumerate(validated):
        nbytes = projection_nbytes(bbox)
        if nbytes > capacity:
            raise ValueError(
                f"bboxes[{position}] requires {nbytes} bytes but slots "
                f"capacity is {capacity}"
            )

    def make_job(index, slot):
        frame, bbox, factor = validated[index]
        return ProjectionJob(index, slot, frame, bbox, factor)

    executor = ProcessPoolExecutor(
        max_workers=len(slots),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_projection_worker,
        initargs=initargs,
    )

    pending = {}
    refs = [None] * n
    next_index = 0
    slot_count = len(slots)

    try:
        # First wave: one job per slot, bounded by the slot count.
        for slot in range(min(slot_count, n)):
            _raise_if_done_failed(pending)
            job = make_job(next_index, slot)
            next_index += 1
            future = executor.submit(project_frame_job, job)
            pending[future] = job

        while pending:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            _raise_if_done_failed(pending)
            future = min(done, key=lambda fut: pending[fut].index)
            job = pending.pop(future)

            # A successful matching result is mandatory before any slot view.
            result = future.result()
            views = projection_result_slot_views(
                job, result, slots[job.slot]
            )
            rgb = valid = None
            try:
                rgb, valid = views
                ref = store.stage(job.index, job.bbox, rgb, valid)
            finally:
                rgb = valid = None
                _release_projection_views(views)
                views = None

            refs[job.index] = ref
            _raise_if_done_failed(pending)

            # Reuse only this freed slot, after synchronous parent staging.
            if next_index < n:
                _raise_if_done_failed(pending)
                next_job = make_job(next_index, job.slot)
                next_index += 1
                next_future = executor.submit(project_frame_job, next_job)
                pending[next_future] = next_job
    except BaseException as exc:
        for future in list(pending):
            try:
                future.cancel()
            except Exception:
                pass
        stopped = False
        try:
            executor.shutdown(wait=True, cancel_futures=True)
            stopped = True
        except BaseException:
            pass
        _record_pool_stop_state(exc, store, stopped)
        raise
    else:
        executor.shutdown(wait=True)

    return tuple(refs)
