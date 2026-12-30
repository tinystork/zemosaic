"""ZM-550-M3d3c — ordered parent-side pool over the isolated pair worker.

This module is the bounded parent-side manager intended to drive the
spawn-safe per-pair worker :mod:`zemosaic.core.zegrid.photometric_pair_worker`
for the D2 global-graph and D2 bis hybrid solvers. Explicit raw ``workers``
remain limited to 1 or 2. Only OrderedProjectionPairPool also accepts
``admission_inputs`` instead, delegating adaptive sizing to the cached-pair
planner. The caller must handle serial fallback and recheck live resources
before entry. The adaptive cached pool is not yet wired into the runtime.

Design rules (frozen for this lot):

* **Single-use context manager.** :class:`OrderedPairPool` validates and copies
  its descriptor sequence and relative-photometry factors at construction,
  refuses a daemonic parent, and creates one
  ``ProcessPoolExecutor(max_workers=workers, mp_context=spawn,
  initializer=init_pair_worker, initargs=(frames, canvas, relative_factors))``
  in ``__enter__``. Multiple sequential batches may run in that one context.
  The parent runtime is never initialized or mutated (no provider, no armed
  factors, no WCS pool/thread).
* **Ordered, bounded dispatch.** :meth:`OrderedPairPool.run_ordered` consumes
  a lazy iterable of :class:`PairJob` (never materialized), validates type and
  contiguous ordinals from the batch's first ordinal (not necessarily ``0``),
  submits only ``measure_pair_job`` and invokes the parent callback
  ``consume(result)`` in exact input order, including ``observation is None``.
  At most ``workers`` submitted-unconsumed jobs are kept in FIFO order and no
  further ``next()`` is pulled while a callback is running. Only lightweight
  ``ordinal, u, v`` metadata and the live future are retained.
* **Fail-closed lifecycle.** Any child, iterator, callback or ``tick`` error
  stops submission, cancels pending futures, marks the instance unusable,
  performs ``shutdown(wait=True, cancel_futures=True)`` and propagates the
  original exception without masking or replaying it. There is no silent
  fallback. A native computation in flight is not promised to be interrupted
  immediately.
* **Parent-only tick.** An optional ``tick`` callback runs in the parent while
  waiting for the head future, approximately every 0.5 s during a long wait.
  ``future.result()`` is only read after ``done()``; a worker ``TimeoutError``
  from ``result()`` propagates as the worker error and is never confused with
  a wait timeout.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait as _wait_futures

import numpy as np

from zemosaic.core.zegrid.photometric_pair_worker import (
    PairJob,
    PairResult,
    init_pair_worker,
    init_projection_pair_worker,
    measure_pair_job,
)

from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
)

from zemosaic.core.zegrid.photometric_cached_pair_admission import (
    plan_cached_pair_admission,
)

__all__ = ["OrderedPairPool", "OrderedProjectionPairPool"]

_WAIT_TICK_S = 0.5


def _wait_head(future, timeout: float) -> None:
    """Wait up to ``timeout`` on the head future without reading its result.

    Real ``concurrent.futures.Future`` has no ``wait`` method, so use the
    module-level ``wait`` helper; lightweight deterministic test futures may
    expose ``wait(timeout=...)`` directly.
    """
    wait_method = getattr(future, "wait", None)
    if callable(wait_method):
        wait_method(timeout=timeout)
    else:
        _wait_futures([future], timeout=timeout)

def _is_plain_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_workers(workers) -> int:
    if not _is_plain_int(workers):
        raise ValueError(
            f"workers must be a plain int (not bool), got {workers!r}"
        )
    value = int(workers)
    if value not in (1, 2):
        raise ValueError(f"workers must be 1 or 2, got {workers!r}")
    return value


def _copy_frames(frames) -> tuple:
    try:
        copied = tuple(frames)
    except TypeError as exc:
        raise TypeError(
            f"frames must be a sequence of descriptors, got {type(frames).__name__}"
        ) from exc
    if not copied:
        raise ValueError("frames must be a non-empty sequence")
    ids = []
    for frame in copied:
        frame_id = getattr(getattr(frame, "frame_id", None), "logical_path", None)
        if not isinstance(frame_id, str) or not frame_id:
            raise ValueError(
                f"frame descriptor carries an invalid logical path: {frame!r}"
            )
        ids.append(frame_id)
    if len(set(ids)) != len(ids):
        raise ValueError("frames must have unique logical frame ids")
    return copied, tuple(ids)


def _copy_relative_factors(relative_factors, frame_ids) -> dict | None:
    """Copy and validate factors without arming or initializing anything."""
    if relative_factors is None:
        return None
    if not isinstance(relative_factors, dict):
        raise TypeError(
            "relative_factors must be a plain dict or None, got "
            f"{type(relative_factors).__name__}"
        )
    expected = set(frame_ids)
    copied: dict[str, tuple[float, float, float]] = {}
    for key, value in relative_factors.items():
        if not isinstance(key, str) or not key:
            raise TypeError(
                f"relative_factors keys must be non-empty strings, got {key!r}"
            )
        if key not in expected:
            raise ValueError(
                f"relative_factors contains unknown frame id {key!r}"
            )
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError(
                f"relative_factors[{key!r}] must be an RGB triplet, got {value!r}"
            )
        triplet = []
        for component in value:
            if isinstance(component, bool) or not isinstance(
                component, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"relative_factors[{key!r}] components must be numbers, "
                    f"got {component!r}"
                )
            fval = float(component)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(
                    f"relative_factors[{key!r}] components must be finite "
                    f"positive floats, got {component!r}"
                )
            triplet.append(fval)
        copied[key] = (triplet[0], triplet[1], triplet[2])
    if len(copied) != len(expected):
        missing = sorted(expected - set(copied))
        raise ValueError(
            f"relative_factors must cover every descriptor id; missing {missing!r}"
        )
    return copied


def _validate_pool_job(job, expected_ordinal):
    """Validate one lazy job and return lightweight ``(ordinal, u, v)``."""
    if not isinstance(job, PairJob):
        raise TypeError(f"job must be a PairJob, got {type(job).__name__}")
    ordinal = job.ordinal
    if not _is_plain_int(ordinal):
        raise ValueError(
            f"job ordinal must be an integer (not bool), got {ordinal!r}"
        )
    ordinal = int(ordinal)
    if ordinal < 0:
        raise ValueError(f"job ordinal must be >= 0, got {ordinal!r}")
    if expected_ordinal is not None and ordinal != expected_ordinal:
        raise ValueError(
            f"job ordinals must be contiguous from the batch's first ordinal: "
            f"expected {expected_ordinal}, got {ordinal}"
        )
    candidate = job.candidate
    if (not isinstance(candidate, (tuple, list)) or len(candidate) != 7
            or any(not _is_plain_int(value) for value in candidate)):
        raise ValueError(
            "candidate must be a 7-tuple of integers "
            "(n_common, u, v, iy0, iy1, ix0, ix1), "
            f"got {candidate!r}"
        )
    _n_common, u, v = (int(candidate[0]), int(candidate[1]), int(candidate[2]))
    if not (0 <= u < v):
        raise ValueError(
            f"candidate requires 0 <= u < v, got u={u!r}, v={v!r}"
        )
    return ordinal, u, v


def _validate_result(result, ordinal, u, v) -> None:
    """Check one child result before handing it to the parent callback."""
    if not isinstance(result, PairResult):
        raise TypeError(
            f"measure_pair_job must return a PairResult, got "
            f"{type(result).__name__}"
        )
    r_ordinal = result.ordinal
    if not _is_plain_int(r_ordinal) or int(r_ordinal) != ordinal:
        raise ValueError(
            f"PairResult ordinal mismatch: expected {ordinal}, got {r_ordinal!r}"
        )
    r_u = result.u
    r_v = result.v
    if not _is_plain_int(r_u) or int(r_u) != u:
        raise ValueError(
            f"PairResult u mismatch for ordinal {ordinal}: expected {u}, "
            f"got {r_u!r}"
        )
    if not _is_plain_int(r_v) or int(r_v) != v:
        raise ValueError(
            f"PairResult v mismatch for ordinal {ordinal}: expected {v}, "
            f"got {r_v!r}"
        )
    pid = result.pid
    if not _is_plain_int(pid) or int(pid) <= 0:
        raise ValueError(
            f"PairResult pid must be a positive child pid, got {pid!r}"
        )
    if int(pid) == os.getpid():
        raise ValueError(
            f"PairResult pid {pid!r} must be a child pid, not the parent"
        )


class OrderedPairPool:
    """Single-use spawn context manager driving ordered pair measurements.

    ``workers`` is an explicit plain ``1`` or ``2`` already admitted by the
    caller; this class never selects it for production. ``frames`` and
    ``relative_factors`` are copied at construction (before any spawn) and the
    parent is never initialized or mutated.
    """

    def __init__(self, frames, canvas, relative_factors, *, workers):
        self._workers = _validate_workers(workers)
        self._frames, frame_ids = _copy_frames(frames)
        self._relative_factors = _copy_relative_factors(
            relative_factors, frame_ids,
        )
        self._canvas = canvas
        self._state = "new"  # new -> active -> closed/broken (single-use)
        self._in_run = False
        self._executor = None

    def _worker_bootstrap(self):
        """Return ``(initializer, initargs)`` for the spawn executor.

        Extracted from ``__enter__``: the certified child bootstrap built from
        the constructor-copied descriptor/factor state. The initializer runs
        only inside spawned children; the parent never initializes anything.
        Subclasses override this to change the child bootstrap while keeping
        the same spawn executor creation and lifecycle.
        """
        copied_factors = (
            None
            if self._relative_factors is None
            else {key: value for key, value in self._relative_factors.items()}
        )
        return init_pair_worker, (self._frames, self._canvas, copied_factors)

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError(
                "OrderedPairPool is single-use and cannot be entered again "
                f"(state={self._state!r})"
            )
        if multiprocessing.current_process().daemon:
            raise RuntimeError(
                "OrderedPairPool refuses to start from a daemonic parent process"
            )
        initializer, initargs = self._worker_bootstrap()
        try:
            self._executor = ProcessPoolExecutor(
                max_workers=self._workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=initializer,
                initargs=initargs,
            )
        except BaseException:
            self._state = "closed"
            self._executor = None
            raise
        self._state = "active"
        return self

    def _shutdown_executor(self, *, suppress_errors: bool) -> None:
        executor = self._executor
        self._executor = None
        if executor is None:
            return
        try:
            executor.shutdown(wait=True, cancel_futures=True)
        except BaseException:
            if not suppress_errors:
                raise

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self._state = "broken"
            self._shutdown_executor(suppress_errors=True)
        else:
            if self._state != "broken":
                self._state = "closed"
            self._shutdown_executor(suppress_errors=False)
        return False

    def run_ordered(self, jobs, consume, *, tick=None) -> int:
        """Run one lazy batch in exact input order and return consumed count.

        ``jobs`` is iterated lazily and never materialized. ``consume`` is a
        synchronous parent callback called with each :class:`PairResult` in
        input order. ``tick`` (optional) is a parent-only callback invoked
        approximately every 0.5 s while waiting for the head future.
        """
        if self._state != "active" or self._executor is None:
            raise RuntimeError(
                "OrderedPairPool is not active (use it inside its 'with' block)"
            )
        if self._in_run:
            raise RuntimeError("OrderedPairPool does not allow reentrant use")
        if not callable(consume):
            raise TypeError(f"consume must be callable, got {type(consume).__name__}")
        if tick is not None and not callable(tick):
            raise TypeError(f"tick must be callable or None, got {type(tick).__name__}")

        self._in_run = True
        pending = deque()
        consumed = 0
        expected_ordinal = None
        exhausted = False
        last_tick = time.monotonic()
        ready = None  # (ordinal, u, v, future, result) for a validated head
        try:
            iterator = iter(jobs)
            while True:
                # Resolve an already-done head ONCE, before any next(): an
                # error must propagate without pulling another job, and a
                # successful result is stored while the head stays in the FIFO
                # (counted toward the worker bound) until consume returns.
                if pending and ready is None and pending[0][3].done():
                    ordinal, u, v, future = pending[0]
                    # result() is only read after done(); a worker TimeoutError
                    # raised here propagates verbatim (never retried as a wait).
                    result = future.result()
                    _validate_result(result, ordinal, u, v)
                    ready = (ordinal, u, v, future, result)
                    del result, future

                # Fill the FIFO only up to the admitted worker count. This is
                # the only place next() is called, and only between consumes.
                # Before EACH next(), a done head must be resolved first.
                while not exhausted and len(pending) < self._workers:
                    if (pending and ready is None
                            and pending[0][3].done()):
                        break
                    try:
                        job = next(iterator)
                    except StopIteration:
                        exhausted = True
                        break
                    ordinal, u, v = _validate_pool_job(job, expected_ordinal)
                    expected_ordinal = ordinal + 1
                    future = self._executor.submit(measure_pair_job, job)
                    del job
                    pending.append((ordinal, u, v, future))
                    del future

                if pending and ready is None and pending[0][3].done():
                    continue

                if ready is not None:
                    ordinal, u, v, future, result = ready
                    consume(result)
                    consumed += 1
                    pending.popleft()
                    del result, future, ready
                    ready = None
                    continue

                if not pending:
                    break

                future = pending[0][3]
                while not future.done():
                    _wait_head(future, _WAIT_TICK_S)
                    if future.done():
                        break
                    now = time.monotonic()
                    if tick is not None and now - last_tick >= _WAIT_TICK_S:
                        tick()
                        last_tick = time.monotonic()
        except BaseException:
            ready = None
            for _ordinal, _u, _v, pending_future in pending:
                try:
                    pending_future.cancel()
                except BaseException:
                    pass
            pending.clear()
            self._state = "broken"
            self._shutdown_executor(suppress_errors=True)
            raise
        finally:
            self._in_run = False
        return consumed


def _validate_projection_metadata(frame_ids, bboxes, canvas, refs):
    """Parent-side pre-spawn validation for cached projection metadata.

    No disk reads and no initializer call: only string/tuple/int/shape and
    ProjectionRef handle checks. The child repeats the full detailed
    validation (including path existence via reads) in
    ``init_projection_pair_worker``.
    """
    try:
        ids = tuple(frame_ids)
    except TypeError as exc:
        raise TypeError(
            f"frame_ids must be a sequence, got {type(frame_ids).__name__}"
        ) from exc
    if not ids:
        raise ValueError("frame_ids must be a non-empty sequence")
    for position, fid in enumerate(ids):
        if not isinstance(fid, str) or not fid:
            raise ValueError(
                f"frame_ids[{position}] must be a non-empty string, "
                f"got {fid!r}"
            )
    if len(set(ids)) != len(ids):
        raise ValueError("frame_ids must be distinct")

    n = len(ids)
    try:
        bboxes = tuple(bboxes)
    except TypeError as exc:
        raise TypeError(
            f"bboxes must be a sequence, got {type(bboxes).__name__}"
        ) from exc
    if len(bboxes) != n:
        raise ValueError(
            f"bboxes length {len(bboxes)} != frame_ids length {n}"
        )
    try:
        refs = tuple(refs)
    except TypeError as exc:
        raise TypeError(
            f"refs must be a sequence, got {type(refs).__name__}"
        ) from exc
    if len(refs) != n:
        raise ValueError(f"refs length {len(refs)} != frame_ids length {n}")

    try:
        canvas_h = canvas.height
        canvas_w = canvas.width
    except AttributeError as exc:
        raise ValueError(
            f"canvas must expose integral height and width, got {canvas!r}"
        ) from exc
    for name, value in (("canvas.height", canvas_h), ("canvas.width", canvas_w)):
        if isinstance(value, bool) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(f"{name} must be an integer, got {value!r}")
    canvas_h = int(canvas_h)
    canvas_w = int(canvas_w)
    if canvas_h <= 0 or canvas_w <= 0:
        raise ValueError(
            f"canvas dimensions must be positive, got "
            f"({canvas_h}, {canvas_w})"
        )

    checked_bboxes = []
    for position, bbox in enumerate(bboxes):
        if (
            not isinstance(bbox, (tuple, list))
            or len(bbox) != 4
            or any(isinstance(v, bool) for v in bbox)
            or any(not isinstance(v, (int, np.integer)) for v in bbox)
        ):
            raise ValueError(
                f"bboxes[{position}] must be a 4-tuple of plain ints, "
                f"got {bbox!r}"
            )
        y0, y1, x0, x1 = (int(v) for v in bbox)
        if not (y1 > y0 and x1 > x0):
            raise ValueError(
                f"bboxes[{position}] {bbox!r} must be nonempty "
                "(y1 > y0 and x1 > x0)"
            )
        if not (
            0 <= y0 < y1 <= canvas_h and 0 <= x0 < x1 <= canvas_w
        ):
            raise ValueError(
                f"bboxes[{position}] {bbox!r} is not contained in canvas "
                f"({canvas_h}, {canvas_w})"
            )
        checked_bboxes.append((y0, y1, x0, x1))

    seen_paths = set()
    checked_refs = []
    for position, ref in enumerate(refs):
        if not isinstance(ref, ProjectionRef):
            raise TypeError(
                f"refs[{position}] must be a ProjectionRef, got "
                f"{type(ref).__name__}"
            )
        if not _is_plain_int(ref.index):
            raise ValueError(
                f"refs[{position}].index must be an integer, "
                f"got {ref.index!r}"
            )
        if ref.index != position:
            raise ValueError(
                f"refs[{position}].index {ref.index!r} != position {position}"
            )
        if tuple(int(v) for v in ref.bbox) != checked_bboxes[position]:
            raise ValueError(
                f"refs[{position}].bbox {ref.bbox!r} does not match "
                f"bboxes[{position}] {checked_bboxes[position]!r}"
            )
        if not _is_plain_int(ref.nbytes):
            raise ValueError(
                f"refs[{position}].nbytes must be an integer, "
                f"got {ref.nbytes!r}"
            )
        if ref.nbytes != projection_nbytes(ref.bbox):
            raise ValueError(
                f"refs[{position}].nbytes {ref.nbytes!r} != "
                f"projection_nbytes(bbox) "
                f"{projection_nbytes(ref.bbox)!r}"
            )
        path = ref.path
        if not isinstance(path, str) or not path:
            raise ValueError(
                f"refs[{position}].path must be a non-empty string, "
                f"got {path!r}"
            )
        if not os.path.isabs(path):
            raise ValueError(
                f"refs[{position}].path must be absolute, "
                f"got {path!r}"
            )
        if path in seen_paths:
            raise ValueError(
                f"refs[{position}].path {path!r} is not distinct"
            )
        seen_paths.add(path)
        checked_refs.append(ref)

    return ids, tuple(checked_bboxes), tuple(checked_refs)


class OrderedProjectionPairPool(OrderedPairPool):
    """Cache-backed variant of :class:`OrderedPairPool` over staged planes.

    Same scheduling, single-use lifecycle, daemon guard, error propagation,
    bounded pending window, shutdown, ordering and tick as
    :class:`OrderedPairPool`, but the child is initialized from metadata only:
    frame ids, canvas bboxes, the canvas and :class:`ProjectionRef` handles --
    no FITS frames, no relative-photometry factors, no pixel arrays. The
    parent owns the :class:`ProjectionStore` and the pool never closes it.

    ``workers`` keeps the raw admission cap (explicit plain ``1`` or ``2``).
    Adaptive sizing is available through ``admission_inputs``: exactly one of
    ``workers`` or ``admission_inputs`` must be provided. When
    ``admission_inputs`` is given, :func:`plan_cached_pair_admission` sizes
    the pool before any spawn and the trusted caller must recheck live state
    before entry.
    """

    def __init__(
        self, frame_ids, bboxes, canvas, refs, *, workers=None, admission_inputs=None
    ):
        # Exactly one sizing mode: explicit raw workers (1 or 2) or adaptive
        # admission via the cached-pair planner. Never both, never neither.
        if (workers is None) == (admission_inputs is None):
            raise ValueError(
                "exactly one of workers or admission_inputs must be provided; "
                f"got workers={workers!r}, admission_inputs={admission_inputs!r}"
            )
        self._canvas = canvas
        self._ids, self._bboxes, self._refs = _validate_projection_metadata(
            frame_ids, bboxes, canvas, refs,
        )
        self._admission = None
        if admission_inputs is not None:
            # Never mutates admission_inputs; frame_count/max_bbox_px are
            # derived from the validated metadata and injected into the
            # planner call, so the caller cannot override them. Serial plans
            # refuse here, before any executor is created.
            self._workers = self._admit_cached_inputs(admission_inputs)
        else:
            self._workers = _validate_workers(workers)
        self._state = "new"  # new -> active -> closed/broken (single-use)
        self._in_run = False
        self._executor = None

    _ADMISSION_KEYS = frozenset({
        "serial_peak_bytes", "ram_budget_bytes", "live_available_bytes",
        "cpu_slots", "requested_workers", "legacy_worker_limit", "pair_count",
        "parent_daemon",
    })

    def _admit_cached_inputs(self, admission_inputs) -> int:
        """Size the pool from ``admission_inputs`` via the cached-pair planner.

        ``admission_inputs`` is validated (plain dict, exact keys) and never
        mutated. ``frame_count`` and ``max_bbox_px`` are derived from the
        constructor-validated metadata and injected into the planner call, so
        the caller cannot override them. Returns the planned ``pool_workers``
        (>= 2).

        Raises :class:`ValueError` before any executor is created when the
        plan is serial (``pool_workers < 2``, e.g. daemon, insufficient work,
        worker/legacy/cpu limit, plan/live budget). The trusted caller must
        recheck live state before entry and handle the serial path separately.
        """
        if type(admission_inputs) is not dict:
            raise ValueError(
                f"admission_inputs must be a plain dict, got "
                f"{type(admission_inputs).__name__}"
            )
        keys = set(admission_inputs.keys())
        for key in keys:
            if type(key) is not str:
                raise ValueError(
                    f"admission_inputs keys must be strings, got "
                    f"{key!r} of type {type(key).__name__}"
                )
        if keys != self._ADMISSION_KEYS:
            missing = sorted(self._ADMISSION_KEYS - keys)
            extra = sorted(keys - self._ADMISSION_KEYS)
            raise ValueError(
                f"admission_inputs requires exactly the keys "
                f"{sorted(self._ADMISSION_KEYS)}; "
                f"missing={missing!r}, extra={extra!r}"
            )
        frame_count = len(self._ids)
        max_bbox_px = max(
            projection_nbytes(b) // 13 for b in self._bboxes
        )
        result = plan_cached_pair_admission(
            **admission_inputs,
            frame_count=frame_count,
            max_bbox_px=max_bbox_px,
        )
        # Immutable sizing decision (frozen dataclass).
        self._admission = result
        if result.pool_workers < 2:
            raise ValueError(
                f"cached pair admission refused pool spawn "
                f"(reason={result.reason!r}, pool_workers="
                f"{result.pool_workers}); the trusted caller must recheck "
                "live state before entry and handle the serial path separately"
            )
        return result.pool_workers

    def _worker_bootstrap(self):
        """Return ``(initializer, initargs)`` for the spawn executor.

        Metadata only: no FITS frames, no relative factors, no arrays. The
        child repeats detailed validation in
        ``init_projection_pair_worker`` before publishing its read state.
        """
        return (
            init_projection_pair_worker,
            (self._ids, self._bboxes, self._canvas, self._refs),
        )
