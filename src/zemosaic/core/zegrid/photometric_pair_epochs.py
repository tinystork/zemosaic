"""ZM-550 PERF-ADAPTIVE-P5 — ordered epoch transport adapter for P2 pools.

This module is a transport adapter usable as ``pool`` by the existing
:func:`zemosaic.core.zegrid.photometric_pair_dispatch.run_ordered_edges`.
It is NOT an admission authority: it never creates an executor, never
chooses worker counts and never bypasses P1-P4 policy. The caller's trusted
``open_epoch`` factory owns the real pool context, worker count and epoch
size; this adapter only validates them, keeps global lazy ordinals and
runs epochs strictly one after another.

Epoch contract
--------------
* ``open_epoch(*, start_ordinal, remaining_pairs, previous)`` returns a
  NON-SUPPRESSING context manager yielding ``(pool, workers, epoch_size)``.
  It is called exactly once per epoch AFTER the previous context has exited
  normally (real executor shutdown ``wait=True``) and BEFORE any job of the
  new epoch is fetched. ``previous`` is None for the first epoch, else the
  last immutable :class:`EpochSummary` only (no growing history).
* ``2 <= workers <= 14`` and ``1 <= epoch_size <= remaining_pairs`` are
  strict ints; an opener request that would leave a single-job tail
  (``remaining_pairs - epoch_size == 1``) is rejected. There is no implicit
  sizing. The returned pool must expose callable ``run_ordered``; if it
  exposes ``_workers`` that value must equal ``workers``.
* If the opener returns None, entry fails, or a pool/consumer/tick/observer
  fails, the exception propagates: no replay, no serial retry, no later
  epoch. A context manager that tries to suppress any exception
  (including ``BaseException``) is refused. Exit is always called after a
  successful entry and shutdown failures propagate.
* One lazy iterator spans the entire run. Each epoch gets a bounded
  generator over exactly ``epoch_size`` jobs (no prefetch or lookahead
  across epochs, no list/repacking). Jobs are validated for global
  contiguous ordinals with the existing ``_validate_pool_job``; a deque of
  lightweight ``(ordinal, u, v)`` tuples bounds outstanding pulls by
  ``workers`` and checks every result with the existing ``_validate_result``
  before it is forwarded. Premature exhaustion, missing/extra results,
  wrong return values (including bool) and duplicate/out-of-order jobs or
  results are rejected.
* An optional ``observe`` callback runs on each tick and on each consumption
  (before the user consumer) so future pressure checks or cancellation can
  throw; its exception stops all work immediately, consumes no further
  result, and never replays.

Rate contract
-------------
Rates are COUNT rates: two consecutive equal-size result-count windows after
the first ``workers`` results (startup excluded) and excluding the last
``workers`` results (drain)::

    width = (epoch_size - 2*workers) // 2
    t1 = monotonic_ns after consume #workers
    t2 = monotonic_ns after consume #workers + width
    t3 = monotonic_ns after consume #workers + 2*width
    rates = (width*1e9/(t2-t1), width*1e9/(t3-t2))

only when ``width >= 2*workers`` and the three sampled timestamps are valid,
strictly increasing plain integers; otherwise ``rates = ()``. Rates are
never inferred from heartbeat/tick calls. They are pair counts per second,
NOT pixel-cost corrected: the opener may discard them when workloads are
not comparable. No sleeps are performed here.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from .photometric_pair_pool import _validate_pool_job, _validate_result

__all__ = ["EpochSummary", "OrderedPairEpochs"]

_SENTINEL = object()


@dataclass(frozen=True)
class EpochSummary:
    """Immutable summary of the last completed epoch."""

    start_ordinal: int
    count: int
    workers: int
    rates: tuple
    width: int = field(default=0, compare=False)
    timestamps: tuple = field(default=(), compare=False)


def _is_plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sample_rates(timestamps, width, workers):
    """Compute the two count rates, or () for insufficient/invalid samples."""
    if width < 2 * workers:
        return ()
    t1 = timestamps.get(workers)
    t2 = timestamps.get(workers + width)
    t3 = timestamps.get(workers + 2 * width)
    if not (
        _is_plain_int(t1) and _is_plain_int(t2) and _is_plain_int(t3)
    ):
        return ()
    if not (t1 < t2 < t3):
        return ()
    dt1 = t2 - t1
    dt2 = t3 - t2
    if dt1 <= 0 or dt2 <= 0:
        return ()
    try:
        return (
            width * 1_000_000_000 / dt1,
            width * 1_000_000_000 / dt2,
        )
    except Exception:  # noqa: BLE001 - invalid rate samples are discarded
        return ()


class OrderedPairEpochs:
    """Single-use epoch transport adapter exposing ``run_ordered``.

    See the module docstring for the trusted opener contract, error
    semantics and count-rate definition. No global state is used.
    """

    def __init__(
        self,
        *,
        pair_count,
        open_epoch,
        clock_ns=time.monotonic_ns,
        observe=None,
    ):
        if not _is_plain_int(pair_count) or pair_count < 2:
            raise ValueError(
                f"pair_count must be a plain int >= 2, got {pair_count!r}"
            )
        if not callable(open_epoch):
            raise TypeError(
                f"open_epoch must be callable, got {type(open_epoch).__name__}"
            )
        if not callable(clock_ns):
            raise TypeError(
                f"clock_ns must be callable, got {type(clock_ns).__name__}"
            )
        if observe is not None and not callable(observe):
            raise TypeError(
                f"observe must be callable or None, "
                f"got {type(observe).__name__}"
            )
        self._pair_count = int(pair_count)
        self._open_epoch = open_epoch
        self._clock_ns = clock_ns
        self._observe = observe
        self._state = "new"

    def _call_observe(self):
        if self._observe is not None:
            self._observe()

    def _validate_epoch_value(self, value, remaining):
        if not isinstance(value, tuple) or len(value) != 3:
            raise TypeError(
                "open_epoch context must yield (pool, workers, epoch_size), "
                f"got {value!r}"
            )
        pool, workers, epoch_size = value
        if not _is_plain_int(workers) or not (2 <= workers <= 14):
            raise ValueError(
                f"epoch workers must be a plain int in [2, 14], got {workers!r}"
            )
        if not _is_plain_int(epoch_size) or epoch_size < 1:
            raise ValueError(
                f"epoch_size must be a plain int >= 1, got {epoch_size!r}"
            )
        if epoch_size > remaining:
            raise ValueError(
                f"epoch_size {epoch_size} exceeds remaining_pairs {remaining}"
            )
        if remaining - epoch_size == 1:
            raise ValueError(
                "epoch_size must not leave a single-job tail "
                f"(remaining={remaining}, epoch_size={epoch_size})"
            )
        run_ordered = getattr(pool, "run_ordered", None)
        if not callable(run_ordered):
            raise TypeError(
                "epoch pool must expose a callable run_ordered, got "
                f"{type(pool).__name__}"
            )
        if hasattr(pool, "_workers"):
            pool_workers = pool._workers
            if not _is_plain_int(pool_workers) or int(pool_workers) != workers:
                raise ValueError(
                    f"epoch pool _workers {pool_workers!r} does not match "
                    f"validated workers {workers}"
                )
        return pool, workers, epoch_size

    def run_ordered(self, jobs, consume, *, tick=None) -> int:
        """Run every global job through ordered epochs; return consumed count."""
        if self._state != "new":
            raise RuntimeError(
                "OrderedPairEpochs is single-use and was already started "
                f"(state={self._state!r})"
            )
        self._state = "running"
        failed = True
        try:
            result = self._run(jobs, consume, tick)
            failed = False
            return result
        finally:
            self._state = "failed" if failed else "done"

    def _run(self, jobs, consume, tick) -> int:
        if not callable(consume):
            raise TypeError(
                f"consume must be callable, got {type(consume).__name__}"
            )
        if tick is not None and not callable(tick):
            raise TypeError(
                f"tick must be callable or None, got {type(tick).__name__}"
            )
        iterator = iter(jobs)
        consumed_total = 0
        previous: Optional[EpochSummary] = None

        while consumed_total < self._pair_count:
            start = consumed_total
            remaining = self._pair_count - start
            context = self._open_epoch(
                start_ordinal=start,
                remaining_pairs=remaining,
                previous=previous,
            )
            if context is None:
                raise RuntimeError(
                    "open_epoch returned None for epoch starting at "
                    f"{start}"
                )
            if not (
                callable(getattr(context, "__enter__", None))
                and callable(getattr(context, "__exit__", None))
            ):
                raise TypeError(
                    "open_epoch must return a context manager, got "
                    f"{type(context).__name__}"
                )
            entered = False
            epoch_prev = previous  # opener already received this exact value
            rates = ()
            workers = epoch_size = pool = None
            pending_ids = deque()
            timestamps = {}
            epoch_consumed = 0
            width = 0
            targets = ()
            try:
                value = context.__enter__()
                entered = True
                pool, workers, epoch_size = self._validate_epoch_value(
                    value, remaining,
                )
                width = (epoch_size - 2 * workers) // 2
                if width >= 2 * workers:
                    targets = (
                        workers,
                        workers + width,
                        workers + 2 * width,
                    )

                def epoch_jobs():
                    for offset in range(epoch_size):
                        try:
                            job = next(iterator)
                        except StopIteration:
                            raise RuntimeError(
                                "job iterator was exhausted before epoch "
                                f"size {epoch_size} at ordinal "
                                f"{start + offset}"
                            ) from None
                        ordinal, u, v = _validate_pool_job(
                            job, start + offset,
                        )
                        pending_ids.append((ordinal, u, v))
                        if len(pending_ids) > workers:
                            raise RuntimeError(
                                "epoch pool pulled more than its admitted "
                                f"worker count {workers} outstanding jobs"
                            )
                        yield job

                def epoch_tick():
                    self._call_observe()
                    if tick is not None:
                        tick()

                def epoch_consume(result):
                    nonlocal epoch_consumed
                    if not pending_ids:
                        raise RuntimeError(
                            "epoch pool forwarded an unexpected extra result"
                        )
                    ordinal, u, v = pending_ids.popleft()
                    _validate_result(result, ordinal, u, v)
                    self._call_observe()
                    consume(result)
                    epoch_consumed += 1
                    if epoch_consumed in targets:
                        timestamps[epoch_consumed] = self._clock_ns()

                returned = pool.run_ordered(
                    epoch_jobs(), epoch_consume, tick=epoch_tick,
                )
                if not _is_plain_int(returned) or int(returned) != epoch_size:
                    raise RuntimeError(
                        "epoch pool returned an incorrect result count: "
                        f"expected {epoch_size}, got {returned!r}"
                    )
                if epoch_consumed != epoch_size:
                    raise RuntimeError(
                        "epoch pool returned without consuming every result: "
                        f"consumed {epoch_consumed}, expected {epoch_size}"
                    )
                if pending_ids:
                    raise RuntimeError(
                        "epoch pool left pulled jobs without results"
                    )
                rates = _sample_rates(timestamps, width, workers)
                if rates != ():
                    window_width = int(width)
                    window_timestamps = (
                        int(timestamps[workers]),
                        int(timestamps[workers + width]),
                        int(timestamps[workers + 2 * width]),
                    )
                else:
                    window_width = 0
                    window_timestamps = ()
            except BaseException:
                pending_ids.clear()
                timestamps.clear()
                if entered:
                    suppressed = context.__exit__(*sys.exc_info())
                    if suppressed:
                        raise RuntimeError(
                            "epoch context manager must not suppress "
                            "exceptions"
                        ) from None
                raise
            else:
                pending_ids.clear()
                timestamps.clear()
                exit_result = context.__exit__(None, None, None)
                if exit_result:
                    raise RuntimeError(
                        "epoch context manager must be non-suppressing"
                    )

            consumed_total += epoch_size
            previous = EpochSummary(
                start_ordinal=start,
                count=epoch_size,
                workers=workers,
                rates=rates,
                width=window_width,
                timestamps=window_timestamps,
            )

        # Bounded single sentinel check: no extra input after the final
        # epoch drained.
        try:
            extra = next(iterator)
        except StopIteration:
            extra = _SENTINEL
        if extra is not _SENTINEL:
            raise RuntimeError(
                "job iterator produced extra input after the final epoch "
                f"({self._pair_count} jobs expected)"
            )
        return consumed_total
