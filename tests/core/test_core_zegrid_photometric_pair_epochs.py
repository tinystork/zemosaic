"""ZM-550 PERF-ADAPTIVE-P5 — ordered epoch transport adapter.

Bounded fakes only: no process spawn, no real pools. One integration test
uses the REAL run_ordered_edges dispatch with tiny synthetic packed jobs.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_pair_dispatch import run_ordered_edges
from zemosaic.core.zegrid.photometric_pair_epochs import (
    EpochSummary,
    OrderedPairEpochs,
)
from zemosaic.core.zegrid.photometric_pair_worker import (
    PairJob,
    PairResult,
    pack_pair_job,
)

_FAKE_PID = os.getpid() + 4242


def _job(ordinal, *, u=None, v=None):
    if u is None:
        u = ordinal
    if v is None:
        v = u + 1
    cand = (1, u, v, 0, 1, 0, 1)
    return pack_pair_job(ordinal, cand, np.ones((1, 1), dtype=bool))


def _result_for(job, *, stats_s=0.05, reads=2):
    cand = job.candidate
    return PairResult(
        ordinal=job.ordinal, u=cand[1], v=cand[2], pid=_FAKE_PID,
        observation=None, reads=reads, decoded=0, reprojected=0,
        read_s=0.1, decode_s=0.0, reproject_s=0.0, stats_s=stats_s,
    )


def _jobs(n):
    return [_job(i) for i in range(n)]


class _FakePool:
    def __init__(self, workers, *, result_factory=None, tick_each=False,
                 return_override=None, stop_after=None, extra_results=0,
                 duplicate_result=False, raise_pull_at=None):
        self._workers = workers
        self.result_factory = result_factory or _result_for
        self.tick_each = tick_each
        self.return_override = return_override
        self.stop_after = stop_after
        self.extra_results = extra_results
        self.duplicate_result = duplicate_result
        self.raise_pull_at = raise_pull_at
        self.pulled = 0
        self.pulls = []

    def run_ordered(self, jobs, consume, *, tick=None):
        it = iter(jobs)
        pending = []
        consumed = 0
        while True:
            while len(pending) < self._workers:
                try:
                    job = next(it)
                except StopIteration:
                    break
                self.pulled += 1
                self.pulls.append(getattr(job, "ordinal", None))
                if (
                    self.raise_pull_at is not None
                    and self.pulled >= self.raise_pull_at
                ):
                    raise RuntimeError("pool pull failure")
                pending.append(job)
            if not pending:
                break
            if self.tick_each and tick is not None:
                tick()
            job = pending.pop(0)
            result = self.result_factory(job)
            consume(result)
            if self.duplicate_result:
                consume(result)
            consumed += 1
            if self.stop_after is not None and consumed >= self.stop_after:
                break
        for _ in range(self.extra_results):
            consume(None)
        if self.return_override is not None:
            return self.return_override(consumed)
        return consumed


class _CountIter:
    def __init__(self, items, events, label="pull"):
        self.items = list(items)
        self.events = events
        self.label = label
        self.i = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= len(self.items):
            raise StopIteration
        item = self.items[self.i]
        self.i += 1
        self.events.append((self.label, self.i))
        return item


class _World:
    """Opener/context tracker with lifecycle events and one active context."""

    def __init__(self, specs, events):
        self.specs = list(specs)
        self.events = events
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.exit_calls = []
        self.enter_exc_types = []

    def open_epoch(self, *, start_ordinal, remaining_pairs, previous):
        self.calls.append((start_ordinal, remaining_pairs, previous))
        spec = self.specs.pop(0)
        if spec.get("return_none"):
            return None
        workers = spec.get("workers")
        size = spec.get("epoch_size")
        pool = spec.get("pool")
        if pool is None:
            pool = _FakePool(
                workers if isinstance(workers, int) else 2,
                result_factory=spec.get("result_factory"),
                tick_each=spec.get("tick_each", False),
                return_override=spec.get("return_override"),
                stop_after=spec.get("stop_after"),
                extra_results=spec.get("extra_results", 0),
                duplicate_result=spec.get("duplicate_result", False),
                raise_pull_at=spec.get("raise_pull_at"),
            )
        if "value" in spec:
            value = spec["value"]
        else:
            value = (pool, workers, size)
        return _Ctx(self, spec, value, pool)


class _Ctx:
    def __init__(self, world, spec, value, pool):
        self.world = world
        self.spec = spec
        self.value = value
        self.pool = pool

    def __enter__(self):
        world = self.world
        world.active += 1
        world.max_active = max(world.max_active, world.active)
        world.events.append(("enter", self.spec.get("tag")))
        if self.spec.get("enter_exc") is not None:
            world.active -= 1
            raise self.spec["enter_exc"]
        return self.value

    def __exit__(self, exc_type, exc, tb):
        world = self.world
        world.active -= 1
        world.exit_calls.append((self.spec.get("tag"), exc_type))
        world.events.append(("exit", self.spec.get("tag"), exc_type))
        if self.spec.get("exit_exc") is not None:
            raise self.spec["exit_exc"]
        if self.spec.get("suppress"):
            return True
        return False


def _build(pair_count, specs, *, jobs=None, clock_ns=None, observe=None):
    events = []
    world = _World(specs, events)
    kwargs = dict(
        pair_count=pair_count, open_epoch=world.open_epoch,
    )
    if clock_ns is not None:
        kwargs["clock_ns"] = clock_ns
    if observe is not None:
        kwargs["observe"] = observe
    epochs = OrderedPairEpochs(**kwargs)
    return epochs, world, events


def _record_consumer():
    seen = []

    def consume(result):
        seen.append((result.ordinal, result.u, result.v))

    return seen, consume


# ---------------------------------------------------------------------------
# Ordered multi-epoch run, global identities, lifecycle
# ---------------------------------------------------------------------------

def test_ordered_epochs_2_4_2_global_identity_and_lifecycle():
    specs = [
        dict(tag=1, workers=2, epoch_size=2),
        dict(tag=2, workers=2, epoch_size=4),
        dict(tag=3, workers=2, epoch_size=2),
    ]
    epochs, world, events = _build(8, specs)
    jobs = _jobs(8)
    iterator = _CountIter(jobs, events, "pull")
    seen, consume = _record_consumer()

    returned = epochs.run_ordered(iterator, consume)
    assert returned == 8
    assert [s[0] for s in seen] == list(range(8))
    assert [s[1] for s in seen] == [i for i in range(8)]
    assert [s[2] for s in seen] == [i + 1 for i in range(8)]

    # Opener called once per epoch, correct starts/remainings/previous.
    assert [(c[0], c[1]) for c in world.calls] == [
        (0, 8), (2, 6), (6, 2),
    ]
    assert world.calls[0][2] is None
    assert world.calls[1][2] == EpochSummary(0, 2, 2, ())
    assert world.calls[2][2] == EpochSummary(2, 4, 2, ())
    assert world.calls[1][2] is not None
    assert world.calls[2][2] is not world.calls[1][2]

    # One active context at a time, closed in order, enter before any pull.
    assert world.max_active == 1
    assert world.active == 0
    assert [(t, exc) for t, exc in world.exit_calls] == [
        (1, None), (2, None), (3, None),
    ]
    assert events[0] == ("enter", 1)
    assert ("pull", 1) in events
    assert events.index(("enter", 1)) < events.index(("pull", 1))
    assert events.index(("exit", 1, None)) < events.index(("enter", 2))
    assert events.index(("exit", 2, None)) < events.index(("enter", 3))
    # Bounded iteration: no job of a later epoch pulled before its enter.
    assert events.index(("enter", 2)) < events.index(("pull", 3))
    assert events.index(("enter", 3)) < events.index(("pull", 7))


def test_previous_summary_is_immutable():
    summary = EpochSummary(0, 2, 2, ())
    with pytest.raises(Exception):
        summary.workers = 4


# ---------------------------------------------------------------------------
# Rate contract
# ---------------------------------------------------------------------------

def test_deterministic_count_rates_after_startup_before_drain():
    calls = []

    def clock():
        calls.append(len(calls) + 1)
        return (1000, 40_001_000, 60_001_000)[len(calls) - 1]

    specs = [dict(tag=1, workers=2, epoch_size=20)]
    epochs, world, _ = _build(20, specs, clock_ns=clock)
    seen, consume = _record_consumer()
    assert epochs.run_ordered(_jobs(20), consume) == 20
    assert len(seen) == 20
    assert len(calls) == 3  # sampled at consumes 2, 10, 18 only
    # width = (20 - 2*2) // 2 = 8
    expected = (
        8 * 1_000_000_000 / (40_001_000 - 1000),
        8 * 1_000_000_000 / (60_001_000 - 40_001_000),
    )
    summary = world.calls[0][2]
    assert summary is None
    # summary is only observable through the next opener; run a 2-epoch case
    # to inspect it.
    calls.clear()
    clock_returns = iter([1000, 40_001_000, 60_001_000])
    specs = [
        dict(tag=1, workers=2, epoch_size=20),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs2, world2, _ = _build(
        22, specs, clock_ns=lambda: next(clock_returns),
    )
    seen2, consume2 = _record_consumer()
    assert epochs2.run_ordered(_jobs(22), consume2) == 22
    prev = world2.calls[1][2]
    assert prev.start_ordinal == 0
    assert prev.count == 20
    assert prev.workers == 2
    assert prev.rates == pytest.approx(expected)


def test_insufficient_or_invalid_samples_yield_empty_rates():
    def _clock_boom():
        raise AssertionError("clock must not be sampled")

    # epoch_size 10, workers 2 -> width 3 < 2*workers (4): insufficient.
    specs = [dict(tag=1, workers=2, epoch_size=10)]
    epochs, world, _ = _build(10, specs, clock_ns=_clock_boom)
    seen, consume = _record_consumer()
    assert epochs.run_ordered(_jobs(10), consume) == 10
    assert len(seen) == 10

    # Backwards / invalid timestamps -> ().
    cases = [
        [1000, 2000, 2000],
        [1000, True, 3000],
        [1000, 2000, 1500],
        [1000, 2000.5, 3000],
    ]
    for values in cases:
        it = iter(values)
        specs = [
            dict(tag=1, workers=2, epoch_size=20),
            dict(tag=2, workers=2, epoch_size=2),
        ]
        epochs, world, _ = _build(
            22, specs, clock_ns=lambda it=it: next(it),
        )
        seen, consume = _record_consumer()
        assert epochs.run_ordered(_jobs(22), consume) == 22
        assert world.calls[1][2].rates == (), values


# ---------------------------------------------------------------------------
# Real run_ordered_edges integration
# ---------------------------------------------------------------------------

def test_integration_with_real_run_ordered_edges():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]
    used_edges = [(16, u, v, 0, 4, 0, 4) for u, v in pairs]
    bboxes = [(0, 4, 0, 4)] * 5
    phot_valid = [np.ones((4, 4), dtype=bool) for _ in range(5)]

    class _Progress:
        enabled = True

        def __init__(self):
            self.starts = []
            self.ends = []
            self.progress_calls = []

        def start(self, stage, total, detail=None):
            self.starts.append((stage, total))

        def progress(self, stage, done, total=None, **kw):
            self.progress_calls.append((stage, done, total, kw))

        def end(self, stage, **kw):
            self.ends.append((stage, kw))

    progress = _Progress()
    read_stats = {"c_reads": 0, "c_read_s": 0.0}
    slot = {}
    io_metrics = SimpleNamespace(by_phase={"C": slot})
    accepted = []

    def accept(cand, obs):
        accepted.append((cand, obs))

    specs = [
        dict(tag=1, workers=2, epoch_size=2),
        dict(tag=2, workers=2, epoch_size=3),
    ]
    events = []
    world = _World(specs, events)
    for spec in specs:
        spec["result_factory"] = lambda job: PairResult(
            ordinal=job.ordinal, u=job.candidate[1], v=job.candidate[2],
            pid=_FAKE_PID, observation=None, reads=1, decoded=2,
            reprojected=3, read_s=0.5, decode_s=0.25, reproject_s=0.125,
            stats_s=0.25,
        )
    epochs2 = OrderedPairEpochs(pair_count=5, open_epoch=world.open_epoch)
    pair_done, pair_loop_s, pair_stats_s = run_ordered_edges(
        pool=epochs2, used_edges=used_edges, bboxes=bboxes,
        phot_valid=phot_valid, progress=progress, read_stats=read_stats,
        io_metrics=io_metrics, accept=accept,
    )
    assert pair_done == 5
    assert len(accepted) == 5
    assert pair_stats_s == pytest.approx(1.25)
    assert pair_loop_s >= 0.0
    assert read_stats["c_reads"] == 5
    assert read_stats["c_read_s"] == pytest.approx(2.5)
    assert slot["reads"] == 5
    assert slot["decodes"] == 10
    assert slot["reprojections"] == 15
    assert slot["decode_s"] == pytest.approx(1.25)
    assert slot["reproject_s"] == pytest.approx(0.625)
    # Exactly one progress start and one end.
    assert len(progress.starts) == 1
    assert progress.starts[0][0] == "pairs"
    assert progress.starts[0][1] == 5
    assert len(progress.ends) == 1
    assert progress.ends[0][0] == "pairs"
    assert progress.ends[0][1]["done"] == 5
    # Opener saw the two epochs and one active context at a time.
    assert [(c[0], c[1]) for c in world.calls] == [(0, 5), (2, 3)]
    assert world.max_active == 1


# ---------------------------------------------------------------------------
# Job/result validation failures
# ---------------------------------------------------------------------------

def test_short_job_input_fails_without_replay():
    specs = [
        dict(tag=1, workers=2, epoch_size=2),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs, world, events = _build(4, specs)
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(3), events, "pull")
    with pytest.raises(RuntimeError, match="exhausted"):
        epochs.run_ordered(iterator, consume)
    assert len(seen) == 2  # first epoch only
    assert len(world.calls) == 2  # no later epoch
    assert world.active == 0
    assert world.exit_calls[-1][1] is RuntimeError


def test_extra_job_input_bounded_single_sentinel_check():
    specs = [dict(tag=1, workers=2, epoch_size=2)]
    epochs, world, events = _build(2, specs)
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(10), events, "pull")
    with pytest.raises(RuntimeError, match="extra input"):
        epochs.run_ordered(iterator, consume)
    assert len(seen) == 2
    # Only one bounded lookahead pull past the drained final epoch.
    assert iterator.i == 3


def test_duplicate_out_of_order_and_invalid_jobs_rejected():
    # Wrong ordinal at global position 0.
    specs = [dict(tag=1, workers=2, epoch_size=2)]
    epochs, _, _ = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises(ValueError, match="contiguous"):
        epochs.run_ordered([_job(1), _job(0)], consume)
    assert seen == []

    # Duplicate ordinal.
    epochs, _, _ = _build(2, [dict(tag=1, workers=2, epoch_size=2)])
    seen, consume = _record_consumer()
    with pytest.raises(ValueError, match="contiguous"):
        epochs.run_ordered([_job(0), _job(0)], consume)

    # Invalid candidate u >= v.
    bad_job = PairJob(
        ordinal=0, candidate=(1, 2, 1, 0, 1, 0, 1), common_bits=b"\x01",
    )
    epochs, _, _ = _build(2, [dict(tag=1, workers=2, epoch_size=2)])
    seen, consume = _record_consumer()
    with pytest.raises(ValueError, match="u < v"):
        epochs.run_ordered([bad_job, _job(1)], consume)


@pytest.mark.parametrize("kind", [
    "ordinal", "u", "v", "not_result", "bool_pid",
])
def test_invalid_results_rejected(kind):
    def factory(job):
        base = dict(
            ordinal=job.ordinal, u=job.candidate[1], v=job.candidate[2],
            pid=_FAKE_PID, observation=None, reads=2, decoded=0,
            reprojected=0, read_s=0.1, decode_s=0.0, reproject_s=0.0,
            stats_s=0.05,
        )
        if kind == "not_result":
            return "not a result"
        if kind == "ordinal":
            base["ordinal"] = job.ordinal + 1
        elif kind == "u":
            base["u"] = job.candidate[1] + 1
        elif kind == "v":
            base["v"] = job.candidate[2] + 1
        elif kind == "bool_pid":
            base["pid"] = True
        return PairResult(**base)

    specs = [dict(tag=1, workers=2, epoch_size=2, result_factory=factory)]
    epochs, world, _ = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises((ValueError, TypeError)):
        epochs.run_ordered(_jobs(2), consume)
    assert seen == []
    assert world.active == 0


def test_duplicate_and_extra_results_rejected():
    specs = [
        dict(tag=1, workers=2, epoch_size=2, duplicate_result=True),
    ]
    epochs, world, _ = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises((ValueError, RuntimeError)):
        epochs.run_ordered(_jobs(2), consume)
    assert len(seen) == 1

    specs = [
        dict(tag=1, workers=2, epoch_size=2, extra_results=1),
    ]
    epochs, world, _ = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises(RuntimeError, match="extra result"):
        epochs.run_ordered(_jobs(2), consume)
    assert len(seen) == 2  # real results consumed once, extra refused


@pytest.mark.parametrize("override", [
    lambda n: True,
    lambda n: n - 1,
    lambda n: n + 1,
    lambda n: "2",
    lambda n: None,
])
def test_incorrect_pool_return_count_rejected(override):
    specs = [
        dict(tag=1, workers=2, epoch_size=2, return_override=override),
    ]
    epochs, world, _ = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises(RuntimeError):
        epochs.run_ordered(_jobs(2), consume)
    assert world.active == 0


def test_missing_results_when_pool_lies_about_count():
    specs = [
        dict(
            tag=1, workers=2, epoch_size=2, stop_after=1,
            return_override=lambda n: 2,
        ),
    ]
    epochs, world, _ = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises(RuntimeError, match="without consuming every result"):
        epochs.run_ordered(_jobs(2), consume)
    assert len(seen) == 1


# ---------------------------------------------------------------------------
# Opener / context validation and lifecycle errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spec,exc", [
    (dict(workers=1, epoch_size=2), ValueError),
    (dict(workers=15, epoch_size=2), ValueError),
    (dict(workers=True, epoch_size=2), ValueError),
    (dict(workers="2", epoch_size=2), ValueError),
    (dict(workers=2, epoch_size=0), ValueError),
    (dict(workers=2, epoch_size=3), ValueError),  # > remaining 2
    (dict(workers=2, epoch_size=True), ValueError),
    (dict(workers=2, epoch_size=2), ValueError),  # leaves 1-job tail
])
def test_invalid_opener_values_rejected_before_any_pull(spec, exc):
    # One case has valid worker/size values but leaves a 1-job tail.
    pair_count = 3 if (
        spec.get("epoch_size") == 2 and spec.get("workers") == 2
    ) else 2
    specs = [dict(tag=1, **spec)]
    epochs, world, events = _build(pair_count, specs)
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(pair_count), events, "pull")
    with pytest.raises(exc):
        epochs.run_ordered(iterator, consume)
    assert seen == []
    assert iterator.i == 0  # no job fetched before validation
    assert world.active == 0


def test_invalid_opener_value_shapes_and_pool_workers():
    cases = [
        (dict(value=None, workers=2, epoch_size=2), TypeError),
        (dict(value=(object(), 2), workers=2, epoch_size=2), TypeError),
        (dict(value=(_FakePool(2), 2, 2, 2), workers=2, epoch_size=2), TypeError),
    ]
    for spec, exc in cases:
        epochs, world, events = _build(2, [dict(tag=1, **spec)])
        seen, consume = _record_consumer()
        iterator = _CountIter(_jobs(2), events, "pull")
        with pytest.raises(exc):
            epochs.run_ordered(iterator, consume)
        assert iterator.i == 0

    # Pool _workers mismatch.
    pool = _FakePool(3)
    epochs, world, events = _build(
        2, [dict(tag=1, workers=2, epoch_size=2, value=(pool, 2, 2))],
    )
    seen, consume = _record_consumer()
    with pytest.raises(ValueError, match="_workers"):
        epochs.run_ordered(
            _CountIter(_jobs(2), events, "pull"), consume,
        )
    assert pool.pulled == 0

    # Pool missing run_ordered.
    epochs, world, events = _build(
        2, [dict(tag=1, workers=2, epoch_size=2, value=(object(), 2, 2))],
    )
    seen, consume = _record_consumer()
    with pytest.raises(TypeError, match="run_ordered"):
        epochs.run_ordered(
            _CountIter(_jobs(2), events, "pull"), consume,
        )


def test_opener_returning_none_or_failing_entry_does_not_pull_or_exit():
    epochs, world, events = _build(2, [dict(tag=1, return_none=True)])
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(2), events, "pull")
    with pytest.raises(RuntimeError, match="returned None"):
        epochs.run_ordered(iterator, consume)
    assert iterator.i == 0
    assert world.exit_calls == []

    epochs, world, events = _build(
        2, [dict(tag=1, workers=2, epoch_size=2,
                 enter_exc=OSError("entry boom"))],
    )
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(2), events, "pull")
    with pytest.raises(OSError, match="entry boom"):
        epochs.run_ordered(iterator, consume)
    assert iterator.i == 0
    assert world.exit_calls == []  # exit only after successful entry


def test_worker_failure_propagates_exit_called_no_later_epoch():
    specs = [
        dict(tag=1, workers=2, epoch_size=2, raise_pull_at=1),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs, world, events = _build(4, specs)
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(4), events, "pull")
    with pytest.raises(RuntimeError, match="pull failure"):
        epochs.run_ordered(iterator, consume)
    assert seen == []
    assert world.active == 0
    assert len(world.calls) == 1
    assert world.exit_calls == [(1, RuntimeError)]
    assert iterator.i == 1  # no replay / later epoch pulls


def test_context_suppression_refused_for_exception_and_baseexception():
    for exc in (RuntimeError("consumer boom"), KeyboardInterrupt()):
        specs = [
            dict(tag=1, workers=2, epoch_size=2, suppress=True),
            dict(tag=2, workers=2, epoch_size=2),
        ]
        epochs, world, events = _build(4, specs)

        def consume(result, exc=exc):
            raise exc

        iterator = _CountIter(_jobs(4), events, "pull")
        with pytest.raises(RuntimeError, match="must not suppress"):
            epochs.run_ordered(iterator, consume)
        assert world.active == 0
        assert len(world.calls) == 1  # no later epoch
        assert world.exit_calls[0][1] is type(exc)


def test_shutdown_failure_propagates_and_stops_epochs():
    specs = [
        dict(tag=1, workers=2, epoch_size=2,
             exit_exc=OSError("shutdown boom")),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs, world, events = _build(4, specs)
    seen, consume = _record_consumer()
    iterator = _CountIter(_jobs(4), events, "pull")
    with pytest.raises(OSError, match="shutdown boom"):
        epochs.run_ordered(iterator, consume)
    assert len(seen) == 2
    assert len(world.calls) == 1
    assert iterator.i == 2


def test_consumer_failure_propagates_once():
    specs = [
        dict(tag=1, workers=2, epoch_size=2),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs, world, events = _build(4, specs)
    calls = []

    def consume(result):
        calls.append(result.ordinal)
        if result.ordinal == 0:
            raise RuntimeError("consumer boom")

    iterator = _CountIter(_jobs(4), events, "pull")
    with pytest.raises(RuntimeError, match="consumer boom"):
        epochs.run_ordered(iterator, consume)
    assert calls == [0]
    assert world.active == 0
    assert len(world.calls) == 1
    assert world.exit_calls == [(1, RuntimeError)]
    assert iterator.i == 2  # bounded pull, no later epoch


def test_observer_and_tick_failures_stop_work_without_replay():
    # Observer raises on second consumption: first consumed, second refused.
    observe_calls = []

    def observe():
        observe_calls.append(len(observe_calls) + 1)
        if len(observe_calls) == 2:
            raise RuntimeError("pressure stop")

    specs = [
        dict(tag=1, workers=2, epoch_size=2),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs, world, events = _build(4, specs, observe=observe)
    seen, consume = _record_consumer()
    with pytest.raises(RuntimeError, match="pressure stop"):
        epochs.run_ordered(_CountIter(_jobs(4), events, "pull"), consume)
    assert len(seen) == 1
    assert len(observe_calls) == 2
    assert len(world.calls) == 1
    assert world.active == 0

    # Observer raises on tick: no consumption at all.
    observe_calls.clear()

    def observe_tick():
        observe_calls.append(1)
        raise RuntimeError("tick stop")

    specs = [dict(tag=1, workers=2, epoch_size=2, tick_each=True)]
    epochs, world, events = _build(2, specs, observe=observe_tick)
    seen, consume = _record_consumer()
    with pytest.raises(RuntimeError, match="tick stop"):
        epochs.run_ordered(_CountIter(_jobs(2), events, "pull"), consume)
    assert seen == []
    assert world.active == 0

    # User tick raises: no consumption.
    ticks = []

    def bad_tick():
        ticks.append(1)
        raise ValueError("tick boom")

    specs = [dict(tag=1, workers=2, epoch_size=2, tick_each=True)]
    epochs, world, events = _build(2, specs)
    seen, consume = _record_consumer()
    with pytest.raises(ValueError, match="tick boom"):
        epochs.run_ordered(
            _CountIter(_jobs(2), events, "pull"), consume, tick=bad_tick,
        )
    assert ticks == [1]
    assert seen == []


# ---------------------------------------------------------------------------
# Single use / reentry
# ---------------------------------------------------------------------------

def test_single_use_and_no_rerun_after_success_or_failure():
    epochs, world, events = _build(2, [dict(tag=1, workers=2, epoch_size=2)])
    seen, consume = _record_consumer()
    assert epochs.run_ordered(_CountIter(_jobs(2), events, "pull"), consume) == 2

    iterator2 = _CountIter(_jobs(2), events, "pull2")
    with pytest.raises(RuntimeError, match="single-use"):
        epochs.run_ordered(iterator2, consume)
    assert iterator2.i == 0
    assert len(world.calls) == 1

    epochs, world, events = _build(2, [dict(tag=1, workers=2, epoch_size=2)])
    seen, consume = _record_consumer()

    def bad_consume(result):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        epochs.run_ordered(_CountIter(_jobs(2), events, "pull"), bad_consume)
    with pytest.raises(RuntimeError, match="single-use"):
        epochs.run_ordered(_CountIter(_jobs(2), events, "pull"), consume)


def test_reentrant_run_ordered_is_rejected():
    holder = {}

    def consume(result):
        with pytest.raises(RuntimeError, match="single-use"):
            holder["epochs"].run_ordered(_jobs(2), lambda r: None)

    epochs, world, events = _build(2, [dict(tag=1, workers=2, epoch_size=2)])
    holder["epochs"] = epochs
    assert epochs.run_ordered(
        _CountIter(_jobs(2), events, "pull"), consume,
    ) == 2
    assert len(world.calls) == 1


# ---------------------------------------------------------------------------
# Constructor / argument validation
# ---------------------------------------------------------------------------

def test_constructor_and_argument_validation():
    def opener(**_kwargs):
        raise AssertionError("must not open")

    for bad in (True, False, 1, 0, -2, 2.0, "2", None):
        with pytest.raises(ValueError):
            OrderedPairEpochs(pair_count=bad, open_epoch=opener)
    with pytest.raises(TypeError):
        OrderedPairEpochs(pair_count=2, open_epoch=None)
    with pytest.raises(TypeError):
        OrderedPairEpochs(pair_count=2, open_epoch=opener, clock_ns=None)
    with pytest.raises(TypeError):
        OrderedPairEpochs(pair_count=2, open_epoch=opener, observe=1)

    epochs = OrderedPairEpochs(pair_count=2, open_epoch=opener)
    with pytest.raises(TypeError):
        epochs.run_ordered([], None)
    epochs = OrderedPairEpochs(pair_count=2, open_epoch=opener)
    with pytest.raises(TypeError):
        epochs.run_ordered([], lambda r: None, tick=1)


# ---------------------------------------------------------------------------
# P12 window width/timestamps exposed on EpochSummary (diagnostic only)
# ---------------------------------------------------------------------------

def test_epoch_summary_exposes_window_width_and_timestamps():
    t1, t2, t3 = 1000, 40_001_000, 60_001_000
    values = iter([t1, t2, t3])
    specs = [
        dict(tag=1, workers=2, epoch_size=20),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs, world, _ = _build(
        22, specs, clock_ns=lambda: next(values),
    )
    seen, consume = _record_consumer()
    assert epochs.run_ordered(_jobs(22), consume) == 22
    prev = world.calls[1][2]
    assert prev.width == 8
    assert prev.timestamps == (t1, t2, t3)

    def _clock_boom():
        raise AssertionError("clock must not be sampled")

    # epoch_size 10, workers 2 -> width 3 < 2*workers: no rates/window.
    specs = [
        dict(tag=1, workers=2, epoch_size=10),
        dict(tag=2, workers=2, epoch_size=2),
    ]
    epochs2, world2, _ = _build(12, specs, clock_ns=_clock_boom)
    seen2, consume2 = _record_consumer()
    assert epochs2.run_ordered(_jobs(12), consume2) == 12
    prev2 = world2.calls[1][2]
    assert prev2.rates == ()
    assert prev2.width == 0
    assert prev2.timestamps == ()
