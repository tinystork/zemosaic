"""ZM-550-M3d7k3 — cached photometric weight pool over read-only projections.

Bounded, ordered, single-shot parent-side runner for the cached per-pose
weight measurements of :mod:`zemosaic.core.zegrid.photometric_weight_pass`.

One :class:`concurrent.futures.ProcessPoolExecutor` (spawn context, no
initializer, no threads, never global) is created only when the K2 admission
plan spawns workers (``decision.pool_workers > 0``). Eligible references are
submitted one at a time in K2 order to
:func:`zemosaic.core.zegrid.photometric_weight_pass._measure_cached_frame_weight`,
at most ``pool_workers`` submitted-but-unconsumed futures are kept in a FIFO
:class:`collections.deque`, and the head is awaited alone so
:func:`consume` is invoked exactly once per job, in order, at the parent.
Any failure stops submission, cancels pending futures best-effort, shuts the
executor down and propagates the primary exception. There is no replay, no
fallback and no global state.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor

import multiprocessing

from zemosaic.core.zegrid.photometric_historical_weights import FrameNoiseWeight
from zemosaic.core.zegrid.photometric_pair_pool import _wait_head
from zemosaic.core.zegrid.photometric_weight_pass import (
    _measure_cached_frame_weight,
    _plan_cached_weight_workers,
    _validate_eligible,
    _validate_offsets,
)

__all__ = ()

_HEAD_WAIT_S = 0.5


def _try_run_cached_weight_jobs(
    *,
    request,
    frame_ids,
    bboxes,
    canvas,
    refs,
    eligible,
    offsets_rgb,
    serial_peak_bytes,
    ram_budget_bytes,
    legacy_worker_limit,
    consume,
    tick=None,
):
    """Run the admitted cached weight jobs in order and return the decision.

    Contract
    --------
    * ``consume`` must be callable and ``tick`` must be None or callable
      (:class:`TypeError` otherwise).
    * ``frame_ids`` is frozen as a tuple; ``n = len(frame_ids)``.
    * ``_validate_eligible(eligible, n)`` then
      ``_validate_offsets(offsets_rgb, n, eligible)`` run before any copy
      and without coercion.
    * ``offsets_rgb`` and ``eligible`` are copied with ``.copy()`` before the
      first probe; the copied mask is handed to
      ``_plan_cached_weight_workers`` exactly once with its 9 kwargs.
    * When ``decision.pool_workers == 0`` the decision is returned
      immediately: no execution, no ``consume``, no ``tick``, no pair
      callback, and no series weight computation.
    * Otherwise one
      ``ProcessPoolExecutor(max_workers=decision.pool_workers,
      mp_context=multiprocessing.get_context("spawn"))`` is created. Eligible
      references are submitted in K2 order, each as
      ``executor.submit(_measure_cached_frame_weight, ref,
      tuple(float(v) for v in offsets_rgb[ref.index]))`` with the copied
      offsets; nothing else (pixels, matrix, mask, callback) is transmitted.
      At most ``pool_workers`` submitted-unconsumed futures sit in a FIFO
      deque. Before each submission the head is checked: if it is done,
      filling stops. The head alone is awaited with
      ``_wait_head(future, 0.5)``, invoking the parent ``tick`` while it is
      still pending. ``future.result()`` is read exactly once after
      ``done()`` (no special ``TimeoutError`` handling). The return must be a
      2-tuple whose first item is a plain ``int`` strictly equal to the
      expected index and whose second item is a
      :class:`FrameNoiseWeight`, else :class:`RuntimeError`.
      ``consume(index, result)`` is called exactly once per job, in order,
      including when ``result.reason`` is not None; the deque pop happens
      only after ``consume`` succeeds, before refilling. No normalization and
      no ``request.on_decision`` callback.
    * On success: ``executor.shutdown(wait=True, cancel_futures=True)`` then
      return ``decision``.
    * On any :class:`BaseException` after executor creation (submit, wait,
      tick, result, consume): submissions stop immediately, every pending
      future is cancelled best-effort,
      ``shutdown(wait=True, cancel_futures=True)`` runs, the primary
      exception is kept even if cancellation or shutdown fails, and it is
      re-raised. No replay, no fallback, no global state. Construction or
      nominal shutdown errors propagate.
    """
    if not callable(consume):
        raise TypeError(
            f"consume must be callable, got {type(consume).__name__}"
        )
    if tick is not None and not callable(tick):
        raise TypeError(
            f"tick must be None or callable, got {type(tick).__name__}"
        )

    frame_ids = tuple(frame_ids)
    n = len(frame_ids)

    _validate_eligible(eligible, n)
    _validate_offsets(offsets_rgb, n, eligible)

    # Copy before the first probe: never hand the caller's arrays to the
    # planner or the workers unchanged.
    eligible = eligible.copy()
    offsets_rgb = offsets_rgb.copy()

    # Exactly one K2 admission probe, with the copied mask.
    decision, selected_refs = _plan_cached_weight_workers(
        request=request,
        frame_ids=frame_ids,
        bboxes=bboxes,
        canvas=canvas,
        refs=refs,
        eligible=eligible,
        serial_peak_bytes=serial_peak_bytes,
        ram_budget_bytes=ram_budget_bytes,
        legacy_worker_limit=legacy_worker_limit,
    )

    # Serial plan: nothing to run, nothing to consume.
    if decision.pool_workers == 0:
        return decision

    pool_workers = int(decision.pool_workers)
    executor = None
    pending: deque = deque()
    try:
        executor = ProcessPoolExecutor(
            max_workers=pool_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
        ref_iter = iter(selected_refs)
        exhausted = False
        while True:
            # Fill the bounded FIFO up to the admitted worker count. Stop
            # filling as soon as the head is done, before the next submit.
            while len(pending) < pool_workers and not exhausted:
                if pending and pending[0][1].done():
                    break
                ref = next(ref_iter, None)
                if ref is None:
                    exhausted = True
                    break
                offset_rgb = tuple(float(v) for v in offsets_rgb[ref.index])
                future = executor.submit(
                    _measure_cached_frame_weight, ref, offset_rgb
                )
                pending.append((ref.index, future))
            if not pending:
                break
            # Wait for the head alone; nothing else is resolved meanwhile.
            index, future = pending[0]
            while not future.done():
                _wait_head(future, _HEAD_WAIT_S)
                if not future.done() and tick is not None:
                    tick()
            # Read the result exactly once after done().
            result = future.result()
            if not isinstance(result, tuple) or len(result) != 2:
                raise RuntimeError(
                    "_measure_cached_frame_weight must return a 2-tuple, "
                    f"got {type(result).__name__}"
                )
            idx, weight = result
            if type(idx) is not int or idx != index:
                raise RuntimeError(
                    f"measured index must be a plain int equal to the "
                    f"expected index {index!r}, got {idx!r}"
                )
            if not isinstance(weight, FrameNoiseWeight):
                raise RuntimeError(
                    "_measure_cached_frame_weight must return a "
                    f"FrameNoiseWeight, got {type(weight).__name__}"
                )
            # Ordered parent callback, reasons included; pop only after it
            # succeeds, before refilling.
            consume(idx, weight)
            pending.popleft()
    except BaseException:
        # Fail closed: stop submitting, cancel pending best-effort, shut
        # down, and re-raise the primary exception whatever happens.
        for _index, pending_future in list(pending):
            try:
                pending_future.cancel()
            except BaseException:
                pass
        pending.clear()
        if executor is not None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except BaseException:
                pass
        raise
    executor.shutdown(wait=True, cancel_futures=True)
    return decision
