"""ZM-550-M3d3c — ordered parent-side pool over the isolated pair worker.

This module is the bounded parent-side manager intended to drive the
spawn-safe per-pair worker :mod:`zemosaic.core.zegrid.photometric_pair_worker`
for the D2 global-graph solver and the isolated D2 bis hybrid path. It is not
wired into the runtime yet and it does not choose the worker count on its own:
``workers`` must be an explicit ``1`` or ``2`` admitted by the future caller
(separate memory-admission policy).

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
    measure_pair_job,
)

__all__ = ["OrderedPairPool"]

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
        factors = (
            None
            if self._relative_factors is None
            else {key: value for key, value in self._relative_factors.items()}
        )
        try:
            self._executor = ProcessPoolExecutor(
                max_workers=self._workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=init_pair_worker,
                initargs=(self._frames, self._canvas, factors),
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
