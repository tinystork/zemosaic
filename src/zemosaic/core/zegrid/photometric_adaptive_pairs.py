"""ZM-550 PERF-ADAPTIVE-P7 — adaptive cached-pair context (P5 + P6 glue).

Connects :class:`OrderedPairEpochs` (P5) with the guarded opener
:func:`open_guarded_pair_pool` (P6) into one single-use adaptive cached-pair
context exposing an ``OrderedPairEpochs``-compatible ``run_ordered`` facade
for the existing ``run_ordered_edges`` dispatcher. It is NOT called from the
provider yet and never creates a direct executor.

Trust boundary
--------------
The trusted caller verifies the complete validated cache, kernel domain,
plan identity, provenance, absence of active pools and the relative-factor
guard before entering. This module snapshots immutable metadata and a
defensive provenance copy via the P6 helpers, enforces strict flags/counts
and callables, and validates metadata, daemon and P4 eligibility before any
costly waiting. It reuses P1-P6 without a second scheduling loop, pressure
estimator or cap formula.

Epoch lifecycle
---------------
* No probes are taken when the cache is unqualified or ``pair_count < 512``.
* The first P6 epoch is entered through an ``ExitStack`` BEFORE yielding the
  facade; its closure is transferred with ``pop_all()`` to P5's first
  ``open_epoch`` so P5 fully exits it before the next anchor. It is closed
  even when unused or when entry/callback fails and is never reused.
* Each later epoch starts only after the previous context exited normally:
  a fresh post-drain anchor sample is checked with P3 (explicit low ->
  ``PairPressureBlocked``; missing/unknown telemetry -> explicit refusal, no
  adaptive opening), then waits >= 1 s after its end using a cancellable
  monotonic loop in <= 0.1 s sleep chunks (bounded iterations, checkpoint
  on each chunk, fail closed on clock regression/stall) before calling P6
  with the true remaining count, the actual previous ``RampState()`` and the
  guarded comparable count rates. Later P6 refusal/unknown is an explicit
  exception; nothing is replayed.
* Trial epochs are sized to ``32 * workers`` jobs (taking all remaining when
  it is less than two such windows to cancel a tiny tail). At most 5 pools
  are opened; the 5th, a locked decision, ``hold_no_room``/stalled or
  incomparable rates all take all remaining jobs. Reaching 14 is not a
  reason to skip its throughput validation.
* ``on_epoch`` (if supplied) is called once per successful P6 entry with
  ``start_ordinal``, ``count`` and ``decision`` keywords.
* Whatever the active pool, pressure is monitored through P5's ``observe``
  on ticks/consumes: each call runs ``checkpoint`` (cancellable), actual P3
  samples are throttled to >= 1 s; explicit pressure raises
  ``PairPressureBlocked`` and stops all work without replay; unknown during
  an active pool only inhibits further growth (the next pool still needs a
  fresh P6 approval). No resident-process RAM credit is ever granted.

Count-rate comparability
------------------------
P5 supplies count rates from its two exact windows (zero-based offsets
``workers .. workers+width-1`` and the following ``width``, with
``width=(count-2*workers)//2``). Jobs are wrapped lazily (no prefetch) and
only O(1) integer sums per window are kept for: common pixels, crop area and
the sum of both source bbox areas. Means of both current windows (and the
saved baseline windows while a P2 trial is pending) must satisfy
``max <= min * 1.10`` via integer cross-products; equal zeros are allowed.
No comparable proof -> ``()`` rates are passed (never fabricated, no growth,
finish without repeated trials). These are count comparability checks, not
pixel-cost speedups and never recalculate the kernel.
"""

from __future__ import annotations

import math
import sys
import time
from contextlib import ExitStack, contextmanager

from .photometric_pair_epoch_pool import (
    PairPressureBlocked,
    _daemon_parent,
    _freeze_limit_inputs,
    _is_plain_int,
    _positive_int,
    _strict_bool,
    _validate_projection_metadata,
    open_guarded_pair_pool,
)
from .photometric_pair_memory import MeasuredEpoch
from .photometric_pair_epochs import EpochSummary, OrderedPairEpochs
from .photometric_pair_limits import resolve_pair_ramp_limits
from .photometric_pair_pressure import (
    PairPressureSample,
    evaluate_pair_pressure,
    sample_pair_pressure,
)
from .photometric_pair_ramp import RampState

__all__ = ["adaptive_pair_context"]

_MIN_PAIR_COUNT = 512
_MAX_POOLS = 5
_TRIAL_JOBS_PER_WORKER = 32
_WAIT_NS = 1_000_000_000
_SLEEP_CHUNK_NS = 100_000_000
_MAX_WAIT_CHUNKS = 64
_MONITOR_NS = 1_000_000_000
_STOP_REASONS = frozenset({
    "hold_no_room",
    "hold_unstable_rates",
    "hold_invalid_rates",
    "hold_insufficient_work",
})
_WINDOW_METRICS = 3


def _read_clock_ns():
    now = time.monotonic_ns()
    if isinstance(now, bool) or not isinstance(now, int) or now < 0:
        return None
    return int(now)


def _check_anchor(anchor, checkpoint):
    """Validate one fresh anchor sample with P3; return True if usable."""
    if type(anchor) is not PairPressureSample:
        return False
    if checkpoint is not None:
        checkpoint()
    now = _read_clock_ns()
    if now is None:
        raise RuntimeError("monotonic clock returned an invalid timestamp")
    decision = evaluate_pair_pressure(None, anchor, now_ns=now)
    if decision.pressure is True:
        raise PairPressureBlocked(
            f"host pressure signaled at anchor (reason={decision.reason!r})"
        )
    # A healthy fresh anchor yields None with reason missing_previous and no
    # unknown sample reason. Anything else (stale/invalid/unknown telemetry,
    # including unavailable PDH) is not usable for an adaptive opening.
    if decision.pressure is not None:
        return False
    if decision.reason != "missing_previous":
        return False
    if anchor.reason is not None:
        return False
    return True


def _wait_after_anchor(anchor, checkpoint):
    """Wait >=1s after anchor end in cancellable <=0.1s chunks."""
    now = _read_clock_ns()
    if now is None:
        raise RuntimeError("monotonic clock returned an invalid timestamp")
    wait_until = int(anchor.end_monotonic_ns) + _WAIT_NS
    if now < int(anchor.end_monotonic_ns):
        raise RuntimeError("clock regression: now precedes anchor end")
    chunks = 0
    while now < wait_until:
        if checkpoint is not None:
            checkpoint()
        chunks += 1
        if chunks > _MAX_WAIT_CHUNKS:
            raise RuntimeError("clock stalled while waiting after anchor")
        remaining = wait_until - now
        sleep_ns = min(remaining, _SLEEP_CHUNK_NS)
        time.sleep(sleep_ns / 1_000_000_000)
        new_now = _read_clock_ns()
        if new_now is None:
            raise RuntimeError("monotonic clock returned an invalid timestamp")
        if new_now < now:
            raise RuntimeError("clock regression during anchor wait")
        now = new_now
    return now


def _epoch_size(remaining, workers, decision, *, pool_number, force_stop):
    stop = (
        force_stop
        or pool_number >= _MAX_POOLS
        or decision.state.locked
        or decision.reason in _STOP_REASONS
    )
    if stop:
        size = remaining
    else:
        target = _TRIAL_JOBS_PER_WORKER * workers
        if remaining < 2 * target:
            size = remaining
        else:
            size = target
    if remaining - size == 1:
        size = remaining
    if size < 1 or size > remaining:
        raise RuntimeError(
            f"invalid epoch size {size} for remaining {remaining}"
        )
    return size


class _WindowRecorder:
    """O(1) integer sums for P5's two exact count windows (no job storage)."""

    def __init__(self, bbox_areas):
        self._bbox_areas = tuple(int(a) for a in bbox_areas)
        self._configured = False
        self._valid = False
        self._offset = 0
        self._start = 0
        self._epoch_size = 0
        self._workers = 0
        self._width = 0
        self._sums = None
        self._counts = None
        self._finished = None

    def configure(self, *, start_ordinal, epoch_size, workers):
        width = (epoch_size - 2 * workers) // 2
        self._configured = True
        self._valid = (
            width >= 0 and epoch_size >= 1 and workers >= 1
            and 2 * workers + 2 * width <= epoch_size
        )
        self._offset = 0
        self._start = int(start_ordinal)
        self._epoch_size = int(epoch_size)
        self._workers = int(workers)
        self._width = int(width)
        self._sums = [[0] * _WINDOW_METRICS, [0] * _WINDOW_METRICS]
        self._counts = [0, 0]

    def _metrics(self, job):
        candidate = getattr(job, "candidate", None)
        if not isinstance(candidate, (tuple, list)) or len(candidate) != 7:
            return None
        for value in candidate:
            if isinstance(value, bool) or not isinstance(value, int):
                return None
        n_common, u, v, iy0, iy1, ix0, ix1 = (int(x) for x in candidate)
        if (
            n_common < 0
            or not (0 <= u < v < len(self._bbox_areas))
            or iy1 <= iy0 or ix1 <= ix0
        ):
            return None
        crop = (iy1 - iy0) * (ix1 - ix0)
        source = self._bbox_areas[u] + self._bbox_areas[v]
        return (n_common, crop, source)

    def record(self, job):
        if not self._configured:
            self._valid = False
            return
        offset = self._offset
        self._offset += 1
        if offset >= self._epoch_size:
            self._valid = False
            return
        metrics = self._metrics(job)
        if metrics is None:
            self._valid = False
            return
        width = self._width
        w1_start = self._workers
        w2_start = w1_start + width
        if w1_start <= offset < w2_start:
            index = 0
        elif w2_start <= offset < w2_start + width:
            index = 1
        else:
            return
        if not (0 <= offset and width > 0):
            self._valid = False
            return
        self._counts[index] += 1
        for m in range(_WINDOW_METRICS):
            self._sums[index][m] += int(metrics[m])

    def finish(self):
        if not self._configured or not self._valid:
            return None
        if self._offset != self._epoch_size:
            return None
        width = self._width
        if width <= 0:
            return None
        if self._counts[0] != width or self._counts[1] != width:
            return None
        return {
            "start": self._start,
            "epoch_size": self._epoch_size,
            "workers": self._workers,
            "width": width,
            "w1": tuple(self._sums[0]),
            "w2": tuple(self._sums[1]),
            "valid": True,
        }


def _comparable_rates(previous, stats, state_prev, baseline_stats):
    """Return (rates_to_pass, usable_bool). Never fabricates rates."""
    if not isinstance(previous, EpochSummary):
        return (), False
    if stats is None or stats.get("valid") is not True:
        return (), False
    if (
        stats["start"] != previous.start_ordinal
        or stats["epoch_size"] != previous.count
        or stats["workers"] != previous.workers
    ):
        return (), False
    width = stats["width"]
    workers = stats["workers"]
    if width < 2 * workers:
        return (), False
    rates = previous.rates
    if type(rates) is not tuple or len(rates) != 2:
        return (), False
    for value in rates:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return (), False
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            return (), False
    windows = [
        (stats["w1"], width),
        (stats["w2"], width),
    ]
    if state_prev.baseline_rate is not None:
        if baseline_stats is None or baseline_stats.get("valid") is not True:
            return (), False
        bwidth = baseline_stats["width"]
        if bwidth <= 0:
            return (), False
        windows.append((baseline_stats["w1"], bwidth))
        windows.append((baseline_stats["w2"], bwidth))
    for metric in range(_WINDOW_METRICS):
        for sums_i, width_i in windows:
            for sums_j, width_j in windows:
                if (
                    10 * int(sums_i[metric]) * int(width_j)
                    > 11 * int(sums_j[metric]) * int(width_i)
                ):
                    return (), False
    return rates, True


class _TransferredContext:
    """Context wrapper delegating to an already-entered ExitStack."""

    def __init__(self, stack, value, on_success):
        self._stack = stack
        self._value = value
        self._on_success = on_success

    def __enter__(self):
        return self._value

    def __exit__(self, exc_type, exc, tb):
        result = self._stack.__exit__(exc_type, exc, tb)
        if exc_type is None and not result:
            self._on_success()
        return result


class _LaterEpochContext:
    """Context wrapper entering a fresh P6 context for a later epoch."""

    def __init__(self, facade, p6_cm, anchor, start_ordinal, remaining,
                 pool_number, rates_usable, prev_stats):
        self._facade = facade
        self._p6_cm = p6_cm
        self._anchor = anchor
        self._start_ordinal = start_ordinal
        self._remaining = remaining
        self._pool_number = pool_number
        self._rates_usable = rates_usable
        self._prev_stats = prev_stats
        self._entered = False
        self._decision = None
        self._epoch_size = None
        self._workers = None

    def __enter__(self):
        try:
            value = self._p6_cm.__enter__()
            self._entered = True
            if value is None:
                raise RuntimeError(
                    "adaptive epoch refused or unavailable after prior work"
                )
            pool, decision = value
            workers = decision.state.workers
            force_stop = (
                not self._rates_usable
                or self._facade._monitor_unknown
            )
            epoch_size = _epoch_size(
                self._remaining, workers, decision,
                pool_number=self._pool_number, force_stop=force_stop,
            )
            self._decision = decision
            self._epoch_size = epoch_size
            self._workers = workers
            self._facade._configure_epoch(
                start_ordinal=self._start_ordinal,
                epoch_size=epoch_size,
                workers=workers,
                anchor=self._anchor,
            )
            self._facade._after_epoch_decision(
                decision, self._prev_stats,
            )
            if self._facade._on_epoch is not None:
                self._facade._on_epoch(
                    start_ordinal=self._start_ordinal,
                    count=epoch_size,
                    decision=decision,
                )
            return (pool, workers, epoch_size)
        except BaseException:
            if self._entered:
                suppressed = self._p6_cm.__exit__(*sys.exc_info())
                if suppressed:
                    raise RuntimeError(
                        "epoch context manager must not suppress exceptions"
                    ) from None
            raise

    def __exit__(self, exc_type, exc, tb):
        result = self._p6_cm.__exit__(exc_type, exc, tb)
        if exc_type is None and not result:
            self._facade._finish_epoch(
                self._start_ordinal, self._epoch_size, self._workers,
            )
        return result


class _AdaptiveFacade:
    def __init__(self, facade_impl):
        self._impl = facade_impl
        self._used = False
        self._closed = False

    def run_ordered(self, jobs, consume, *, tick=None) -> int:
        if self._closed:
            raise RuntimeError(
                "adaptive pair context facade is closed (outer context exited)"
            )
        if self._used:
            raise RuntimeError("adaptive pair context facade is single-use")
        self._used = True
        return self._impl(jobs, consume, tick)


@contextmanager
def adaptive_pair_context(
    *,
    pair_count,
    frame_ids,
    bboxes,
    canvas,
    refs,
    parent_bytes,
    ram_budget_bytes,
    limit_inputs,
    qualified,
    live_available_bytes_fn,
    checkpoint=None,
    on_epoch=None,
    _refusal_codes=None,
):
    """Yield None (no work) or a single-use run_ordered adaptive facade."""
    # ---- Structural validation (raises; no probes/executor). ----
    ids, checked_bboxes, checked_refs = _validate_projection_metadata(
        frame_ids, bboxes, canvas, refs,
    )
    if len(ids) < 2:
        raise ValueError(
            f"adaptive pair context requires at least two frames, "
            f"got {len(ids)}"
        )
    if isinstance(pair_count, bool) or not isinstance(pair_count, int) \
            or pair_count < 0:
        raise ValueError(
            f"pair_count must be a strict plain non-negative int, "
            f"got {pair_count!r}"
        )
    pair_count = int(pair_count)
    parent_bytes = _positive_int(parent_bytes, "parent_bytes")
    ram_budget_bytes = _positive_int(ram_budget_bytes, "ram_budget_bytes")
    if parent_bytes > ram_budget_bytes:
        raise MemoryError(
            f"parent_bytes {parent_bytes} exceeds ram_budget_bytes "
            f"{ram_budget_bytes}"
        )
    qualified = _strict_bool(qualified, "qualified")
    if not callable(live_available_bytes_fn):
        raise ValueError("live_available_bytes_fn must be callable")
    if checkpoint is not None and not callable(checkpoint):
        raise ValueError("checkpoint must be callable or None")
    if on_epoch is not None and not callable(on_epoch):
        raise ValueError("on_epoch must be callable or None")
    frozen_limit_inputs = _freeze_limit_inputs(limit_inputs)

    # ---- Eligibility and cheap gates before any probe or waiting. ----
    if not qualified:
        if type(_refusal_codes) is list:
            _refusal_codes.append('not_qualified')
        yield None
        return
    if pair_count < _MIN_PAIR_COUNT:
        if type(_refusal_codes) is list:
            _refusal_codes.append('pair_count_low')
        yield None
        return
    if _daemon_parent():
        if type(_refusal_codes) is list:
            _refusal_codes.append('adaptive_daemon')
        yield None
        return
    limits = resolve_pair_ramp_limits(**frozen_limit_inputs)
    if not limits.eligible:
        if type(_refusal_codes) is list:
            _refusal_codes.append('adaptive_limits')
        yield None
        return

    bbox_areas = [
        (int(b[1]) - int(b[0])) * (int(b[3]) - int(b[2]))
        for b in checked_bboxes
    ]
    recorder = _WindowRecorder(bbox_areas)
    state = {
        "monitor_unknown": False,
        "monitor_last_ns": None,
        "monitor_prev": None,
        "monitor_healthy_count": 0,
        "monitor_min_live": None,
        "monitor_min_commit": None,
        "monitor_anchor": None,
        "monitor_invalid": False,
        "measured_epoch": None,
        "epoch_index": 0,
        "last_decision": None,
        "last_finished": None,
        "baseline_stats": None,
        "active": True,
    }

    def sample_anchor_for_epoch():
        if checkpoint is not None:
            checkpoint()
        anchor = sample_pair_pressure(
            live_available_bytes_fn=live_available_bytes_fn,
        )
        if not _check_anchor(anchor, checkpoint):
            return None
        _wait_after_anchor(anchor, checkpoint)
        return anchor

    def monitor():
        if not state["active"]:
            raise RuntimeError("adaptive pair context is no longer active")
        if checkpoint is not None:
            checkpoint()
        now_pre = _read_clock_ns()
        if now_pre is None:
            raise RuntimeError(
                "monotonic clock returned an invalid timestamp during "
                "monitoring"
            )
        last = state["monitor_last_ns"]
        if last is not None:
            if now_pre < last:
                raise RuntimeError("clock regression during monitoring")
            # Throttle from the PREVIOUS COMPLETION timestamp (post-read),
            # never from the previous start, so variable acquisition
            # durations cannot produce P3 sub-second end-to-end intervals.
            if now_pre - last < _MONITOR_NS:
                return
        sample = sample_pair_pressure(
            live_available_bytes_fn=live_available_bytes_fn,
        )
        now_post = _read_clock_ns()
        if now_post is None:
            raise RuntimeError(
                "monotonic clock returned an invalid timestamp after "
                "monitoring sample"
            )
        if now_post < now_pre:
            raise RuntimeError(
                "clock regression during pressure monitoring"
            )
        state["monitor_last_ns"] = now_post
        previous = state["monitor_prev"]
        decision = evaluate_pair_pressure(previous, sample, now_ns=now_post)
        if decision.pressure is True:
            raise PairPressureBlocked(
                f"host pressure signaled during epoch "
                f"(reason={decision.reason!r})"
            )
        if decision.pressure is None:
            # Unknown during an active pool only inhibits further growth.
            state["monitor_unknown"] = True
            state["monitor_invalid"] = True
        else:
            # pressure is False: count healthy active sample and update minima
            live = sample.live_available_bytes
            commit = sample.commit_available_bytes
            anchor = state["monitor_anchor"]
            if (
                not _is_plain_int(live)
                or not _is_plain_int(commit)
                or sample.total_phys_bytes != anchor.total_phys_bytes
                or sample.total_commit_bytes != anchor.total_commit_bytes
            ):
                # Missing/invalid or inconsistent total invalidates evidence
                state["monitor_invalid"] = True
            else:
                state["monitor_healthy_count"] += 1
                if (
                    state["monitor_min_live"] is None
                    or live < state["monitor_min_live"]
                ):
                    state["monitor_min_live"] = live
                if (
                    state["monitor_min_commit"] is None
                    or commit < state["monitor_min_commit"]
                ):
                    state["monitor_min_commit"] = commit
        state["monitor_prev"] = sample

    def finish_epoch(start_ordinal, epoch_size, workers):
        stats = recorder.finish()
        if stats is None or stats["start"] != start_ordinal \
                or stats["epoch_size"] != epoch_size \
                or stats["workers"] != workers:
            raise RuntimeError(
                "epoch work statistics are missing or inconsistent with the "
                "P5 summary"
            )
        state["last_finished"] = stats
        # Seal frozen MeasuredEpoch only for matching completed stats workers
        # and >= 3 healthy samples; else None. Never throw on missing fields.
        anchor = state["monitor_anchor"]
        healthy_count = state["monitor_healthy_count"]
        min_live = state["monitor_min_live"]
        min_commit = state["monitor_min_commit"]
        invalid = state["monitor_invalid"]
        if (
            anchor is not None
            and not invalid
            and healthy_count >= 3
            and min_live is not None
            and min_commit is not None
            and stats["workers"] == workers
            and type(workers) is int
            and workers >= 2
        ):
            state["measured_epoch"] = MeasuredEpoch(
                workers=workers,
                total_phys_bytes=anchor.total_phys_bytes,
                anchor_live=anchor.live_available_bytes,
                anchor_commit=anchor.commit_available_bytes,
                min_live=min_live,
                min_commit=min_commit,
                healthy_samples=healthy_count,
                complete=True,
            )
        else:
            state["measured_epoch"] = None

    def after_epoch_decision(decision, prev_stats):
        state["last_decision"] = decision
        if decision.reason == "trial_grow":
            state["baseline_stats"] = prev_stats
        elif decision.state.baseline_rate is None or decision.state.locked:
            state["baseline_stats"] = None

    def configure_epoch(start_ordinal, epoch_size, workers, anchor):
        recorder.configure(
            start_ordinal=start_ordinal,
            epoch_size=epoch_size,
            workers=workers,
        )
        state["monitor_last_ns"] = None
        state["monitor_prev"] = anchor
        state["monitor_anchor"] = anchor
        state["monitor_healthy_count"] = 0
        state["monitor_min_live"] = None
        state["monitor_min_commit"] = None
        state["monitor_invalid"] = False

    def call_on_epoch(start_ordinal, count, decision):
        if on_epoch is not None:
            on_epoch(
                start_ordinal=start_ordinal, count=count, decision=decision,
            )

    # ---- First anchor + first guarded P6 entry BEFORE yielding the facade. ----
    first_anchor = sample_anchor_for_epoch()
    if first_anchor is None:
        if type(_refusal_codes) is list:
            _refusal_codes.append('first_anchor_unavailable')
        yield None
        return

    first_stack = ExitStack()
    first_open = open_guarded_pair_pool(
        frame_ids=ids,
        bboxes=checked_bboxes,
        canvas=canvas,
        refs=checked_refs,
        parent_bytes=parent_bytes,
        ram_budget_bytes=ram_budget_bytes,
        limit_inputs=frozen_limit_inputs,
        state=RampState(),
        remaining_pairs=pair_count,
        rates=(),
        qualified=qualified,
        drained=True,
        anchor=first_anchor,
        live_available_bytes_fn=live_available_bytes_fn,
        allow_single_step=True,
        _refusal_codes=_refusal_codes,
    )
    try:
        entered = first_stack.enter_context(first_open)
    except BaseException:
        first_stack.close()
        raise
    if entered is None:
        first_stack.close()
        yield None
        return
    first_pool, first_decision = entered
    first_workers = first_decision.state.workers
    first_size = _epoch_size(
        pair_count, first_workers, first_decision,
        pool_number=1, force_stop=False,
    )
    state["last_decision"] = first_decision
    try:
        call_on_epoch(0, first_size, first_decision)
    except BaseException:
        first_stack.close()
        raise

    # ---- P5 open_epoch implementation (transfers first closure). ----
    first_transferred = {"done": False}

    class _Opener:
        def __call__(self, *, start_ordinal, remaining_pairs, previous):
            if state["epoch_index"] == 0:
                if first_transferred["done"]:
                    raise RuntimeError("first epoch context reused")
                if (
                    start_ordinal != 0
                    or remaining_pairs != pair_count
                    or previous is not None
                ):
                    raise RuntimeError(
                        "inconsistent first P5 epoch summary/arguments"
                    )
                stack = first_stack.pop_all()
                first_transferred["done"] = True
                configure_epoch(
                    start_ordinal=0, epoch_size=first_size,
                    workers=first_workers, anchor=first_anchor,
                )
                state["epoch_index"] = 1

                def _on_success():
                    finish_epoch(0, first_size, first_workers)

                return _TransferredContext(
                    stack,
                    (first_pool, first_workers, first_size),
                    _on_success,
                )

            index = state["epoch_index"]
            if index >= _MAX_POOLS:
                raise RuntimeError(
                    "adaptive pair context exceeded the 5-pool bound"
                )
            last_decision = state["last_decision"]
            last_stats = state["last_finished"]
            if last_decision is None or last_stats is None:
                raise RuntimeError(
                    "adaptive epoch requested without a completed prior epoch"
                )
            if not isinstance(previous, EpochSummary):
                raise RuntimeError("previous P5 summary is missing")
            if (
                previous.start_ordinal != last_stats["start"]
                or previous.count != last_stats["epoch_size"]
                or previous.workers != last_stats["workers"]
                or previous.start_ordinal != last_stats["start"]
                or previous.start_ordinal + previous.count != start_ordinal
                or start_ordinal != pair_count - remaining_pairs
                or last_decision.state.workers != previous.workers
            ):
                raise RuntimeError(
                    "P5 summary is inconsistent with prior epoch: "
                    f"prev={previous!r} stats={last_stats!r} "
                    f"start={start_ordinal} remaining={remaining_pairs} "
                    f"pair_count={pair_count} "
                    f"decision_workers={last_decision.state.workers}"
                )
            rates_to_pass, usable = _comparable_rates(
                previous, last_stats, last_decision.state,
                state["baseline_stats"],
            )
            if state["monitor_unknown"]:
                # Unknown pressure during the active pool inhibits growth:
                # never pass a growth-enabling rate, still require fresh P6.
                rates_to_pass, usable = (), False
            anchor = sample_anchor_for_epoch()
            if anchor is None:
                raise RuntimeError(
                    "adaptive epoch telemetry unavailable after prior work"
                )
            state["epoch_index"] = index + 1
            # Consume measured evidence once for this epoch only; never
            # pass evidence for cold start, never stale across epochs.
            measured_for_epoch = state["measured_epoch"]
            state["measured_epoch"] = None
            p6_cm = open_guarded_pair_pool(
                frame_ids=ids,
                bboxes=checked_bboxes,
                canvas=canvas,
                refs=checked_refs,
                parent_bytes=parent_bytes,
                ram_budget_bytes=ram_budget_bytes,
                limit_inputs=frozen_limit_inputs,
                state=last_decision.state,
                remaining_pairs=remaining_pairs,
                rates=rates_to_pass,
                qualified=qualified,
                drained=True,
                anchor=anchor,
                live_available_bytes_fn=live_available_bytes_fn,
                width=previous.width,
                timestamps=previous.timestamps,
                allow_single_step=True,
                measured_epoch=measured_for_epoch,
            )
            return _LaterEpochContext(
                facade=context_impl,
                p6_cm=p6_cm,
                anchor=anchor,
                start_ordinal=start_ordinal,
                remaining=remaining_pairs,
                pool_number=index + 1,
                rates_usable=usable,
                prev_stats=last_stats,
            )

    def run_facade(jobs, consume, tick):
        def metric_jobs():
            for job in jobs:
                recorder.record(job)
                yield job

        epochs = OrderedPairEpochs(
            pair_count=pair_count,
            open_epoch=_Opener(),
            clock_ns=time.monotonic_ns,
            observe=monitor,
        )
        returned = epochs.run_ordered(
            metric_jobs(), consume, tick=tick,
        )
        if not isinstance(returned, int) or isinstance(returned, bool) \
                or returned != pair_count:
            raise RuntimeError(
                f"adaptive run consumed {returned!r} results, "
                f"expected {pair_count}"
            )
        return returned

    context_impl = _EpochCallbacks(
        state=state,
        on_epoch=on_epoch,
        configure_epoch=configure_epoch,
        after_epoch_decision=after_epoch_decision,
        finish_epoch=finish_epoch,
    )

    facade = _AdaptiveFacade(run_facade)
    try:
        yield facade
    finally:
        state["active"] = False
        first_stack.close()
        facade._closed = True


class _EpochCallbacks:
    """Lightweight callbacks shared with later epoch context wrappers."""

    def __init__(self, *, state, on_epoch, configure_epoch,
                 after_epoch_decision, finish_epoch):
        self._state = state
        self._on_epoch = on_epoch
        self._configure_epoch = configure_epoch
        self._after_epoch_decision = after_epoch_decision
        self._finish_epoch = finish_epoch

    @property
    def _monitor_unknown(self):
        return bool(self._state["monitor_unknown"])
