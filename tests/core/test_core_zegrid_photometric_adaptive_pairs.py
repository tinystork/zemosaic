"""ZM-550 PERF-ADAPTIVE-P7 — adaptive cached-pair context (P5 + P6 glue).

Fake clock/sleep, fake sensor and fake executor only: no real process, no
wall wait, no spawn. Uses real P1-P6 decisions and real OrderedPairEpochs /
OrderedProjectionPairPool code.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

import zemosaic.core.zegrid.photometric_adaptive_pairs as adaptive
import zemosaic.core.zegrid.photometric_pair_epoch_pool as epoch_pool
import zemosaic.core.zegrid.photometric_pair_pool as pair_pool
from zemosaic.core.zegrid.photometric_adaptive_pairs import (
    adaptive_pair_context,
)
from zemosaic.core.zegrid.photometric_pair_dispatch import run_ordered_edges
from zemosaic.core.zegrid.photometric_pair_epoch_pool import (
    PairPressureBlocked,
)
from zemosaic.core.zegrid.photometric_pair_memory import (
    estimate_cached_pair_memory,
)
from zemosaic.core.zegrid.photometric_pair_pressure import PairPressureSample
from zemosaic.core.zegrid.photometric_pair_ramp import RampState
from zemosaic.core.zegrid.photometric_pair_worker import (
    PairJob, PairResult,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef, projection_nbytes,
)

GiB = 1024 ** 3
MiB = 1024 ** 2

CANVAS = SimpleNamespace(width=1000, height=1000)
BBOX = (0, 1000, 0, 1000)
FRAME_IDS = ("f0", "f1")
BBOXES = (BBOX, BBOX)
REFS = tuple(
    ProjectionRef(
        path=f"/tmp/zemosaic_p7_proj_{i}.bin", index=i, bbox=BBOX,
        nbytes=projection_nbytes(BBOX),
    )
    for i in range(2)
)
PARENT_BYTES = 100_000_000
TOTAL_PHYS = 32 * GiB
TOTAL_COMMIT = 48 * GiB
BASE_LIVE = 20 * GiB
BASE_COMMIT = 30 * GiB
_EST = estimate_cached_pair_memory(
    max_bbox_px=1_000_000, frame_count=2, parent_bytes=PARENT_BYTES,
    ram_budget_bytes=10 ** 13, live_available_bytes=10 ** 13,
)
STEP = _EST.step_bytes
RESERVE = _EST.reserve_bytes
RAM_BUDGET = PARENT_BYTES + RESERVE + 16 * STEP + 5  # plan_slots = 16

BASE_PLAN = {
    "enabled": False,
    "fallback_reason": "no_gain_vs_conservative",
    "workers": 7,
    "conservative_workers": 7,
    "requested_workers": 14,
    "budget_bytes": 7_000_000,
}
BASE_LIMIT_INPUTS = {
    "requested_workers": None,
    "accessible_cpu_slots": 16,
    "worker_budget_bytes": 7_000_000,
    "footprint_bytes": 1_000_000,
    "bundle_workers": 7,
    "effective_workers": 7,
    "gauge_pairs_plan": BASE_PLAN,
    "active_scheduler": True,
    "credit_applied": False,
    "credit_open": False,
}
_FAKE_PID = os.getpid() + 4242


class FakeClock:
    def __init__(self, start=1_000_000_000):
        self.now = int(start)
        self.sleeps = []

    def monotonic_ns(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += int(round(seconds * 1_000_000_000))


class DoneFuture:
    def __init__(self, result):
        self._result = result

    def done(self):
        return True

    def result(self):
        return self._result

    def cancel(self):
        return False

    def wait(self, timeout=None):
        return True


class _ExecutorBase:
    instances = []
    clock = None
    events = None
    scaled = True
    job_cost = 8_000_000_000
    raise_on_init = None
    raise_on_shutdown = None
    active = 0

    def __init__(self, max_workers=None, mp_context=None,
                 initializer=None, initargs=None):
        self.max_workers = max_workers
        self.initializer = initializer
        self.initargs = initargs
        self.shutdown_calls = []
        self.submits = 0
        type(self).instances.append(self)
        type(self).active += 1
        if type(self).active > 1:
            raise AssertionError("overlapping executors")
        if type(self).events is not None:
            type(self).events.append(("init", max_workers, self.clock.now))
        if type(self).raise_on_init is not None:
            raise type(self).raise_on_init

    def submit(self, fn, job):
        self.submits += 1
        cost = type(self).job_cost
        step = cost // self.max_workers if type(self).scaled else cost
        type(self).clock.now += step
        cand = job.candidate
        result = PairResult(
            ordinal=job.ordinal, u=cand[1], v=cand[2], pid=_FAKE_PID,
            observation=None, reads=1, decoded=0, reprojected=0,
            read_s=0.0, decode_s=0.0, reproject_s=0.0, stats_s=0.01,
        )
        return DoneFuture(result)

    def shutdown(self, wait=None, cancel_futures=None):
        self.shutdown_calls.append((wait, cancel_futures))
        type(self).active -= 1
        if type(self).events is not None:
            type(self).events.append(("shutdown", self.max_workers,
                                      self.clock.now))
        if type(self).raise_on_shutdown is not None:
            raise type(self).raise_on_shutdown


class Sensor:
    def __init__(self, clock, events=None):
        self.clock = clock
        self.events = events
        self.calls = 0
        self.last_end = None
        self.modifier = None

    def __call__(self, *, live_available_bytes_fn):
        assert callable(live_available_bytes_fn)
        self.calls += 1
        now = self.clock.now
        if self.last_end is None or now <= self.last_end:
            start = now if self.last_end is None else self.last_end
            end = now if now >= start else start
        else:
            start = max(self.last_end, now - 500_000)
            end = now
        values = dict(
            start=start, end=end,
            total_phys=TOTAL_PHYS, live=BASE_LIVE,
            total_commit=TOTAL_COMMIT, commit=BASE_COMMIT,
            pages=1000, reason=None,
        )
        if self.modifier is not None:
            extra = self.modifier(self.calls, values)
            if extra:
                values.update(extra)
        sample = PairPressureSample(
            start_monotonic_ns=int(values["start"]),
            end_monotonic_ns=int(values["end"]),
            total_phys_bytes=values["total_phys"],
            live_available_bytes=values["live"],
            total_commit_bytes=values["total_commit"],
            commit_available_bytes=values["commit"],
            pages_out_total=values["pages"],
            reason=values["reason"],
        )
        self.last_end = int(values["end"])
        if self.events is not None:
            self.events.append(("sample", self.calls, self.clock.now))
        return sample


@pytest.fixture
def env(monkeypatch):
    clock = FakeClock()
    events = []
    monkeypatch.setattr(time, "monotonic_ns", clock.monotonic_ns)
    monkeypatch.setattr(time, "sleep", clock.sleep)

    class Executor(_ExecutorBase):
        pass

    Executor.instances = []
    Executor.clock = clock
    Executor.events = events
    Executor.scaled = True
    Executor.job_cost = 8_000_000_000
    Executor.raise_on_init = None
    Executor.raise_on_shutdown = None
    Executor.active = 0
    monkeypatch.setattr(pair_pool, "ProcessPoolExecutor", Executor)
    sensor = Sensor(clock, events)
    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", sensor)
    monkeypatch.setattr(adaptive, "sample_pair_pressure", sensor)
    return SimpleNamespace(
        clock=clock, events=events, executor=Executor, sensor=sensor,
    )


def _kwargs(**overrides):
    args = dict(
        pair_count=1408,
        frame_ids=FRAME_IDS,
        bboxes=BBOXES,
        canvas=CANVAS,
        refs=REFS,
        parent_bytes=PARENT_BYTES,
        ram_budget_bytes=RAM_BUDGET,
        limit_inputs=dict(
            BASE_LIMIT_INPUTS, gauge_pairs_plan=dict(BASE_PLAN),
        ),
        qualified=True,
        live_available_bytes_fn=lambda: BASE_LIVE,
    )
    args.update(overrides)
    return args


def _jobs(n, *, n_common=1):
    """PairJob sequence with deterministic (u,v) candidates."""
    out = []
    for i in range(n):
        out.append(PairJob(
            ordinal=i, candidate=(n_common, 0, 1, 0, 1, 0, 1),
            common_bits=b"\x01",
        ))
    return out


def _consume_results(store):
    def consume(result):
        assert isinstance(result, PairResult)
        store.append((result.ordinal, result.u, result.v))
    return consume


# ---------------------------------------------------------------------------
# Full integration: real run_ordered_edges, 8 -> 10 -> 12 -> 14
# ---------------------------------------------------------------------------

def test_integration_real_dispatch_ramp_8_10_12_14(env):
    pair_count = 1408
    used_edges = [(16, 0, 1, 0, 4, 0, 4) for _ in range(pair_count)]
    bboxes = [(0, 4, 0, 4)] * 2
    phot_valid = [np.ones((4, 4), dtype=bool) for _ in range(2)]

    class Progress:
        enabled = True

        def __init__(self):
            self.starts = []
            self.ends = []
            self.calls = []

        def start(self, stage, total, detail=None):
            self.starts.append((stage, total))

        def progress(self, stage, done, total=None, **kw):
            self.calls.append((stage, done, total, kw))

        def end(self, stage, **kw):
            self.ends.append((stage, kw))

    progress = Progress()
    read_stats = {"c_reads": 0, "c_read_s": 0.0}
    accepted = []
    epochs_seen = []

    with adaptive_pair_context(
        **_kwargs(pair_count=pair_count,
                  on_epoch=lambda **kw: epochs_seen.append(dict(kw))),
    ) as facade:
        assert facade is not None
        done, loop_s, stats_s = run_ordered_edges(
            pool=facade,
            used_edges=used_edges,
            bboxes=bboxes,
            phot_valid=phot_valid,
            progress=progress,
            read_stats=read_stats,
            io_metrics=None,
            accept=lambda cand, obs: accepted.append((cand, obs)),
        )
    assert done == pair_count
    assert len(accepted) == pair_count
    assert read_stats["c_reads"] == pair_count
    assert stats_s == pytest.approx(pair_count * 0.01)
    assert loop_s >= 0.0
    assert len(progress.starts) == 1
    assert progress.starts[0][:2] == ("pairs", pair_count)
    assert len(progress.ends) == 1
    assert progress.ends[0][1]["done"] == pair_count
    # Ordered exactly once.
    assert [cand[1:3] for cand, _ in accepted] == [
        used_edges[i][1:3] for i in range(pair_count)
    ]

    assert [e["decision"].state.workers for e in epochs_seen] == [8, 10, 12, 14]
    assert [e["decision"].reason for e in epochs_seen] == [
        "cold_start", "trial_grow", "trial_grow", "trial_grow",
    ]
    assert [e["start_ordinal"] for e in epochs_seen] == [0, 256, 576, 960]
    assert [e["count"] for e in epochs_seen] == [256, 320, 384, 448]

    executors = env.executor.instances
    assert [e.max_workers for e in executors] == [8, 10, 12, 14]
    assert all(calls == [(True, True)] for calls in
               (e.shutdown_calls for e in executors))
    assert env.executor.active == 0
    # Previous shutdown before next anchor sample / next init.
    events = env.events
    shutdowns = [i for i, ev in enumerate(events) if ev[0] == "shutdown"]
    inits = [i for i, ev in enumerate(events) if ev[0] == "init"]
    assert len(shutdowns) == 4 and len(inits) == 4
    for k in range(3):
        assert shutdowns[k] < inits[k + 1]
        assert any(
            events[i][0] == "sample"
            for i in range(shutdowns[k], inits[k + 1])
        )


# ---------------------------------------------------------------------------
# Plateau rollback, limits, incomparable workloads
# ---------------------------------------------------------------------------

def test_plateau_rolls_back_and_finishes_with_bounded_admission(env):
    env.executor.scaled = False  # flat per-job time: no throughput gain
    env.executor.job_cost = 1_000_000_000  # 1s per job keeps monitor fresh
    pair_count = 1408
    seen = []
    with adaptive_pair_context(
        **_kwargs(pair_count=pair_count,
                  on_epoch=lambda **kw: seen.append(dict(kw))),
    ) as facade:
        results = []
        assert facade.run_ordered(
            _jobs(pair_count), _consume_results(results),
        ) == pair_count
    assert len(results) == pair_count
    assert [e["decision"].state.workers for e in seen] == [8, 10, 8]
    assert seen[0]["decision"].reason == "cold_start"
    assert seen[1]["decision"].reason == "trial_grow"
    assert seen[2]["decision"].reason == "rollback_locked"
    assert seen[2]["decision"].state.locked is True
    # Final (locked) epoch covers all remaining jobs in one bounded pool.
    assert sum(e["count"] for e in seen) == pair_count
    assert seen[2]["count"] == pair_count - 256 - 320
    assert [e.max_workers for e in env.executor.instances] == [8, 10, 8]
    assert env.executor.active == 0


def test_different_pixel_loads_suppress_growth(env):
    pair_count = 1408
    seen = []
    # Epoch0 (256 jobs) light; epoch1 (320 jobs) much heavier common count.
    jobs = (
        _jobs(256, n_common=10)
        + _jobs(320, n_common=10_000)
        + _jobs(pair_count - 576, n_common=10_000)
    )
    for index, job in enumerate(jobs):
        jobs[index] = PairJob(
            ordinal=index, candidate=job.candidate, common_bits=job.common_bits,
        )
    with adaptive_pair_context(
        **_kwargs(pair_count=pair_count,
                  on_epoch=lambda **kw: seen.append(dict(kw))),
    ) as facade:
        results = []
        assert facade.run_ordered(jobs, _consume_results(results)) == pair_count
    assert [e["decision"].state.workers for e in seen] == [8, 10, 10]
    assert seen[2]["decision"].reason == "hold_invalid_rates"
    assert seen[2]["count"] == pair_count - 256 - 320
    assert [e.max_workers for e in env.executor.instances] == [8, 10, 10]


def test_user_limit_caps_workers_everywhere(env):
    limits = dict(
        BASE_LIMIT_INPUTS, gauge_pairs_plan=dict(BASE_PLAN),
    )
    limits["requested_workers"] = 4
    seen = []
    with adaptive_pair_context(
        **_kwargs(pair_count=600, limit_inputs=limits,
                  on_epoch=lambda **kw: seen.append(dict(kw))),
    ) as facade:
        results = []
        assert facade.run_ordered(
            _jobs(600), _consume_results(results),
        ) == 600
    assert seen
    assert all(e["decision"].state.workers <= 4 for e in seen)
    assert seen[0]["decision"].state.workers == 4
    assert all(e.max_workers <= 4 for e in env.executor.instances)
    assert env.executor.active == 0


# ---------------------------------------------------------------------------
# Refusals before work; initial/late unavailable
# ---------------------------------------------------------------------------

def test_no_probes_when_unqualified_or_small_count(env):
    # Unqualified: no sample, no sleep, no executor, yields None.
    calls = []
    env.sensor.modifier = lambda call, values: calls.append(call)
    with adaptive_pair_context(**_kwargs(qualified=False)) as facade:
        assert facade is None
    assert calls == [] and env.sensor.calls == 0
    assert env.clock.sleeps == []
    assert env.executor.instances == []

    # pair_count < 512: same.
    with adaptive_pair_context(**_kwargs(pair_count=511)) as facade:
        assert facade is None
    assert env.sensor.calls == 0 and env.clock.sleeps == []
    assert env.executor.instances == []

    # P4 ineligible: same.
    bad_limits = dict(BASE_LIMIT_INPUTS, credit_applied=True)
    with adaptive_pair_context(**_kwargs(limit_inputs=bad_limits)) as facade:
        assert facade is None
    assert env.sensor.calls == 0 and env.clock.sleeps == []


def test_initial_anchor_unknown_or_stale_yields_none(env):
    # Missing telemetry (unavailable PDH) on the first anchor.
    env.sensor.modifier = lambda call, values: dict(
        pages=None, reason="pages_out_unavailable",
    )
    with adaptive_pair_context(**_kwargs()) as facade:
        assert facade is None
    assert env.sensor.calls == 1
    assert env.clock.sleeps == []
    assert env.executor.instances == []

    # Stale anchor (older than 1s) is refused before waiting/P6.
    env2 = Sensor(env.clock, env.events)
    env2.modifier = lambda call, values: dict(
        end=env.clock.now - 2_000_000_000,
        start=env.clock.now - 2_100_000_000,
    )
    import zemosaic.core.zegrid.photometric_adaptive_pairs as adaptive_mod
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(epoch_pool, "sample_pair_pressure", env2)
        mp.setattr(adaptive_mod, "sample_pair_pressure", env2)
        with adaptive_pair_context(**_kwargs()) as facade:
            assert facade is None
    finally:
        mp.undo()
    assert env.executor.instances == []


def test_later_epoch_unavailable_raises_without_replay(env):
    # Epoch0 healthy; the post-shutdown anchor of epoch1 is unavailable.
    def modifier(call, values):
        done_pool = (
            env.executor.instances
            and env.executor.instances[0].shutdown_calls
            and env.executor.active == 0
        )
        if done_pool:
            return dict(pages=None, reason="pages_out_unavailable")
        return None

    env.sensor.modifier = modifier
    pair_count = 512
    with pytest.raises(RuntimeError, match="unavailable"):
        with adaptive_pair_context(**_kwargs(pair_count=pair_count)) as facade:
            facade.run_ordered(_jobs(pair_count), lambda r: None)
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0


# ---------------------------------------------------------------------------
# Explicit pressure, monitoring, cancellation
# ---------------------------------------------------------------------------

def test_explicit_pressure_at_start_raises_blocked(env):
    env.sensor.modifier = lambda call, values: dict(live=512 * MiB)
    with pytest.raises(PairPressureBlocked):
        with adaptive_pair_context(**_kwargs()):
            pass
    assert env.executor.instances == []


def test_explicit_pressure_during_pool_raises_and_stops(env):
    def modifier(call, values):
        if call == 4:  # first monitor consumption
            return dict(live=512 * MiB)
        return None

    env.sensor.modifier = modifier
    pair_count = 512
    results = []
    with pytest.raises(PairPressureBlocked):
        with adaptive_pair_context(**_kwargs(pair_count=pair_count)) as facade:
            facade.run_ordered(_jobs(pair_count), _consume_results(results))
    assert results == []  # monitor runs before the user consumer
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0


def test_monitor_unknown_inhibits_growth_not_launch(env):
    def modifier(call, values):
        if call == 4:  # monitor sample during first pool, unknown telemetry
            return dict(pages=None, reason="pages_out_unavailable")
        return None

    env.sensor.modifier = modifier
    pair_count = 512
    seen = []
    with adaptive_pair_context(
        **_kwargs(pair_count=pair_count,
                  on_epoch=lambda **kw: seen.append(dict(kw))),
    ) as facade:
        results = []
        assert facade.run_ordered(
            _jobs(pair_count), _consume_results(results),
        ) == pair_count
    # Growth suppressed: second epoch keeps 8 workers and takes remaining.
    assert seen[0]["decision"].state.workers == 8
    assert seen[1]["decision"].state.workers == 8
    assert [e.max_workers for e in env.executor.instances] == [8, 8]
    assert env.executor.active == 0


def test_checkpoint_cancels_during_wait_and_monitoring(env):
    pair_count = 512
    calls = {"n": 0}

    def checkpoint():
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("cancel during wait")

    with pytest.raises(KeyboardInterrupt):
        with adaptive_pair_context(
            **_kwargs(pair_count=pair_count, checkpoint=checkpoint),
        ):
            pass
    assert env.executor.instances == []

    # Cancellation during monitoring stops work and shuts the pool.
    calls["n"] = 0

    def checkpoint2():
        calls["n"] += 1
        if calls["n"] >= 15:
            raise KeyboardInterrupt("cancel during monitoring")

    results = []
    with pytest.raises(KeyboardInterrupt):
        with adaptive_pair_context(
            **_kwargs(pair_count=pair_count, checkpoint=checkpoint2),
        ) as facade:
            facade.run_ordered(_jobs(pair_count), _consume_results(results))
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0


# ---------------------------------------------------------------------------
# Unused context, single-use, exceptions, shutdown failure
# ---------------------------------------------------------------------------

def test_unused_context_closes_first_pool_and_facade_single_use(env):
    seen = []
    with adaptive_pair_context(
        **_kwargs(pair_count=512,
                  on_epoch=lambda **kw: seen.append(dict(kw))),
    ) as facade:
        assert facade is not None
        assert len(env.executor.instances) == 1
        assert env.executor.instances[0].shutdown_calls == []
        assert len(seen) == 1
        assert seen[0]["start_ordinal"] == 0
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.instances[0].submits == 0
    with pytest.raises(RuntimeError):
        facade.run_ordered(_jobs(512), lambda r: None)


def test_run_ordered_single_use_and_consume_exception_no_retry(env):
    pair_count = 512
    with adaptive_pair_context(**_kwargs(pair_count=pair_count)) as facade:
        def bad_consume(result):
            raise RuntimeError("consume boom")

        with pytest.raises(RuntimeError, match="consume boom"):
            facade.run_ordered(_jobs(pair_count), bad_consume)
        with pytest.raises(RuntimeError):
            facade.run_ordered(_jobs(pair_count), lambda r: None)
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0
    # No replay: the single pool did not execute the full job list twice.
    assert env.executor.instances[0].submits <= 8


def test_shutdown_failure_propagates(env):
    env.executor.raise_on_shutdown = OSError("shutdown boom")
    pair_count = 512
    with pytest.raises(OSError, match="shutdown boom"):
        with adaptive_pair_context(**_kwargs(pair_count=pair_count)) as facade:
            facade.run_ordered(
                _jobs(pair_count), lambda r: None,
            )
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0


def test_explicit_pressure_at_later_anchor_propagates(env):
    def modifier(call, values):
        done_pool = (
            env.executor.instances
            and env.executor.instances[0].shutdown_calls
            and env.executor.active == 0
        )
        if done_pool:
            return dict(live=512 * MiB)
        return None

    env.sensor.modifier = modifier
    pair_count = 512
    with pytest.raises(PairPressureBlocked):
        with adaptive_pair_context(**_kwargs(pair_count=pair_count)) as facade:
            facade.run_ordered(_jobs(pair_count), lambda r: None)
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0


def test_on_epoch_failure_closes_first_pool_and_propagates(env):
    def on_epoch(**_kwargs):
        raise RuntimeError("on_epoch boom")

    with pytest.raises(RuntimeError, match="on_epoch boom"):
        with adaptive_pair_context(
            **_kwargs(pair_count=512, on_epoch=on_epoch),
        ):
            raise AssertionError("should not yield")
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.instances[0].submits == 0
    assert env.executor.active == 0


# ---------------------------------------------------------------------------
# Rework-1 (r18): post-sample clock read and completion-based throttle
# ---------------------------------------------------------------------------

def _patch_timed_sensor(env, monkeypatch, advance_ns):
    real_sensor = env.sensor

    def timed(*, live_available_bytes_fn):
        env.clock.now += advance_ns
        return real_sensor(live_available_bytes_fn=live_available_bytes_fn)

    monkeypatch.setattr(adaptive, "sample_pair_pressure", timed)
    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", timed)
    return timed


def test_timed_acquisition_healthy_ramp_8_10_12_14(env, monkeypatch):
    _patch_timed_sensor(env, monkeypatch, 1_000_000)  # +1 ms per acquisition
    seen = []
    results = []
    with adaptive_pair_context(
        **_kwargs(pair_count=1408,
                  on_epoch=lambda **kw: seen.append(dict(kw))),
    ) as facade:
        assert facade.run_ordered(
            _jobs(1408), _consume_results(results),
        ) == 1408
    assert len(results) == 1408
    assert [r[0] for r in results] == list(range(1408))
    assert [e["decision"].state.workers for e in seen] == [8, 10, 12, 14]
    assert [e["count"] for e in seen] == [256, 320, 384, 448]
    assert [e.max_workers for e in env.executor.instances] == [8, 10, 12, 14]
    assert env.executor.active == 0


@pytest.mark.parametrize("mode,overrides", [
    ("low", dict(live=512 * MiB)),
    ("commit", dict(commit=1)),
])
def test_timed_monitor_explicit_pressure_aborts_pre_consumer(
    env, monkeypatch, mode, overrides,
):
    _patch_timed_sensor(env, monkeypatch, 1_000_000)
    env.sensor.modifier = lambda call, values: (
        dict(overrides) if call == 4 else None
    )
    results = []
    with pytest.raises(PairPressureBlocked):
        with adaptive_pair_context(**_kwargs(pair_count=512)) as facade:
            facade.run_ordered(_jobs(512), _consume_results(results))
    assert results == []
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.instances[0].submits <= 8
    assert env.executor.active == 0


def test_timed_monitor_rising_pages_is_diagnostic_not_blocking(env, monkeypatch):
    _patch_timed_sensor(env, monkeypatch, 1_000_000)
    env.sensor.modifier = lambda call, values: dict(
        pages=1000 + call * 1000,
    )
    results = []
    with adaptive_pair_context(**_kwargs(pair_count=512)) as facade:
        assert facade.run_ordered(
            _jobs(512), _consume_results(results),
        ) == 512
    assert len(results) == 512
    assert [r[0] for r in results] == list(range(512))
    assert env.executor.active == 0


def test_varying_durations_completion_throttle_keeps_p3_intervals_ge_1s(
    env, monkeypatch,
):
    env.executor.job_cost = 80_000_000  # 10 ms per job at 8 workers
    real_sensor = env.sensor

    def timed(*, live_available_bytes_fn):
        call = real_sensor.calls + 1
        if call == 4:
            duration = 950_000_000
        elif call == 5:
            duration = 50_000_000
        else:
            duration = 100_000_000
        env.clock.now += duration
        return real_sensor(live_available_bytes_fn=live_available_bytes_fn)

    monkeypatch.setattr(adaptive, "sample_pair_pressure", timed)
    monkeypatch.setattr(epoch_pool, "sample_pair_pressure", timed)
    real_eval = adaptive.evaluate_pair_pressure
    monitored = []

    def trace(previous, current, *, now_ns):
        decision = real_eval(previous, current, now_ns=now_ns)
        if previous is not None:
            monitored.append((
                current.end_monotonic_ns - previous.end_monotonic_ns,
                decision.reason,
            ))
        return decision

    monkeypatch.setattr(adaptive, "evaluate_pair_pressure", trace)
    results = []
    with adaptive_pair_context(**_kwargs(pair_count=512)) as facade:
        assert facade.run_ordered(
            _jobs(512), _consume_results(results),
        ) == 512
    assert len(monitored) >= 2
    for interval, reason in monitored:
        assert interval >= 1_000_000_000
        assert reason != "interval_out_of_range"
    assert env.executor.active == 0


def test_post_sample_clock_regression_fails_closed(env, monkeypatch):
    real_read = adaptive._read_clock_ns
    calls = {"n": 0}

    def regress():
        calls["n"] += 1
        value = real_read()
        if calls["n"] == 14:  # first monitor post-sample read
            return value - 1
        return value

    monkeypatch.setattr(adaptive, "_read_clock_ns", regress)
    results = []
    with pytest.raises(RuntimeError, match="clock regression"):
        with adaptive_pair_context(**_kwargs(pair_count=512)) as facade:
            facade.run_ordered(_jobs(512), _consume_results(results))
    assert results == []
    assert len(env.executor.instances) == 1
    assert env.executor.instances[0].shutdown_calls == [(True, True)]
    assert env.executor.active == 0
