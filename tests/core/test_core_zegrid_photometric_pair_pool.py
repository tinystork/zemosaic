"""ZM-550-M3d3c — ordered parent-side pair pool tests.

Covers the frozen M3d3c contract:

* deterministic fake executor: out-of-order completion, ``None`` observation,
  bounded lazy generator, ordinal offset, invalid result identity/pid,
  child/iterator/consume/tick errors (including worker ``TimeoutError``),
  daemon refusal, reentrance/single-use/reuse and shutdown paths;
* short real ``spawn`` 2-worker run on tiny TAN RGB FITS (tmp_path): multiple
  jobs and two sequential batches on the same pool, distinct parent masks,
  non-unit factors, bit-exact serial provider+kernel parity, child PIDs and
  parent-side ``consume``, parent state restored, no surviving children.

Only the DEV seed 20261229 is used. No production runtime is activated here.
"""

from __future__ import annotations

import contextlib
import copy
import multiprocessing as mp
import os
import struct
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import psutil
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_pool as pool_mod
from zemosaic.core.zegrid import photometric_pair_worker as pw
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_pair_kernel import (
    measure_pair_observation,
)
from zemosaic.core.zegrid.photometric_pair_pool import OrderedPairPool
from zemosaic.core.zegrid.photometric_pair_worker import (
    PairJob,
    PairResult,
    pack_pair_job,
)


# ---------------------------------------------------------------------------
# Fake executor (deterministic, no processes, no threads)
# ---------------------------------------------------------------------------

_DEFAULT_CHILD_PID = 2_000_000_000


def _fake_observation():
    return (
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        np.array([4.0, 5.0, 6.0], dtype=np.float64),
        0.25,
    )


def _default_result(job):
    _n, u, v = job.candidate[0], job.candidate[1], job.candidate[2]
    return PairResult(
        ordinal=job.ordinal,
        u=u,
        v=v,
        pid=_DEFAULT_CHILD_PID,
        observation=_fake_observation(),
        reads=2,
        decoded=2,
        reprojected=2,
        read_s=0.0,
        decode_s=0.0,
        reproject_s=0.0,
        stats_s=0.0,
    )


def _make_job(ordinal, u=0, v=1):
    return PairJob(
        ordinal=ordinal,
        candidate=(1, int(u), int(v), 0, 1, 0, 1),
        common_bits=b"\x01",
    )


class FakeFuture:
    def __init__(self, executor, index, fn, job, plan):
        self._executor = executor
        self.index = index
        self.fn = fn
        self.job = job
        self._plan = dict(plan)
        self.waits_needed = int(self._plan.get("waits_needed", 0))
        self._waits = 0
        self.cancel_called = False
        self.result_called = 0
        self._result = None
        self._exc = self._plan.get("exc")
        builder = self._plan.get("result_builder")
        if builder is not None:
            self._result = builder(job)
        else:
            self._result = _default_result(job)

    def done(self):
        return self._waits >= self.waits_needed

    def wait(self, timeout=None):
        assert timeout is not None and timeout > 0
        self._executor.wait_calls.append((self.index, timeout))
        if self._executor.clock is not None:
            self._executor.clock["t"] += 0.25
        self._waits += 1
        return self.done()

    def result(self):
        if not self.done():
            raise AssertionError("result() called before done()")
        self.result_called += 1
        self._executor.result_order.append(self.index)
        if self._exc is not None:
            raise self._exc
        return self._result

    def cancel(self):
        self.cancel_called = True
        return True


class FakeExecutor:
    """Deterministic stand-in for ProcessPoolExecutor."""

    plans: dict = {}
    clock = None
    instances: list = []

    @classmethod
    def reset(cls):
        cls.plans = {}
        cls.clock = None
        cls.instances = []

    def __init__(self, *, max_workers, mp_context, initializer, initargs):
        self.max_workers = max_workers
        self.mp_context = mp_context
        self.initializer = initializer
        self.initargs = initargs
        self.futures = []
        self.submitted = []
        self.wait_calls = []
        self.result_order = []
        self.shutdown_calls = []
        FakeExecutor.instances.append(self)

    def submit(self, fn, job):
        index = len(self.futures)
        plan = FakeExecutor.plans.get(index, {})
        future = FakeFuture(self, index, fn, job, plan)
        self.futures.append(future)
        self.submitted.append((fn, job))
        return future

    def shutdown(self, wait=None, cancel_futures=None):
        self.shutdown_calls.append((wait, cancel_futures))


@pytest.fixture(autouse=True)
def _reset_fake_executor():
    FakeExecutor.reset()
    yield
    FakeExecutor.reset()


@pytest.fixture
def fake_executor(monkeypatch):
    monkeypatch.setattr(pool_mod, "ProcessPoolExecutor", FakeExecutor)
    return FakeExecutor


def _fake_frames(n=3):
    return [
        SimpleNamespace(frame_id=SimpleNamespace(logical_path=f"frame{i}.fits"))
        for i in range(n)
    ]


def _fake_canvas():
    return SimpleNamespace(height=64, width=64)


def _fake_factors(frames):
    return {
        f.frame_id.logical_path: (1.0 + 0.1 * i, 0.9 + 0.02 * i, 1.2 - 0.05 * i)
        for i, f in enumerate(frames)
    }


# ---------------------------------------------------------------------------
# 1. Constructor validation / copies / parent not initialized
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_workers", [
    True, False, 0, 3, 1.0, "1", None, -1, (1,),
])
def test_workers_must_be_plain_int_1_or_2(bad_workers, fake_executor):
    frames = _fake_frames()
    with pytest.raises(ValueError):
        OrderedPairPool(frames, _fake_canvas(), None, workers=bad_workers)
    assert FakeExecutor.instances == []


@pytest.mark.parametrize("workers", [1, 2, np.int64(1), np.int64(2)])
def test_workers_accepts_1_and_2(workers, fake_executor):
    frames = _fake_frames()
    pool = OrderedPairPool(frames, _fake_canvas(), None, workers=workers)
    with pool:
        assert pool.run_ordered([], lambda _r: None) == 0
    ex = FakeExecutor.instances[0]
    assert ex.max_workers == int(workers)
    assert ex.mp_context == mp.get_context("spawn")
    assert ex.initializer is pool_mod.init_pair_worker
    assert ex.shutdown_calls == [(True, True)]


def test_frames_and_factors_copied_before_spawn_and_parent_untouched(fake_executor):
    frames = _fake_frames(3)
    canvas = _fake_canvas()
    factors = {
        f.frame_id.logical_path: [
            1.5 + i, 0.75, 1.25 - 0.1 * i,
        ]
        for i, f in enumerate(frames)
    }
    original_factors = copy.deepcopy(factors)
    original_ids = [f.frame_id.logical_path for f in frames]

    with _isolated_worker_state():
        sentinel = {fid: (2.0, 1.5, 3.0) for fid in original_ids}
        zz._arm_relative_photometry_factors(sentinel)
        parent_before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)

        pool = OrderedPairPool(frames, canvas, factors, workers=2)

        # Mutate caller-owned containers after construction but before spawn.
        frames.clear()
        factors.clear()
        factors["bogus.fits"] = [9.0, 9.0, 9.0]

        with pool:
            assert pool.run_ordered([], lambda _r: None) == 0

        assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before
        assert pw._WORKER_PROVIDER is None

    ex = FakeExecutor.instances[0]
    init_frames, init_canvas, init_factors = ex.initargs
    assert tuple(f.frame_id.logical_path for f in init_frames) == tuple(original_ids)
    assert init_canvas is canvas
    assert init_factors == {
        k: tuple(float(x) for x in v) for k, v in original_factors.items()
    }
    assert all(isinstance(v, tuple) for v in init_factors.values())
    assert init_factors is not factors
    # No parent initialization/arming happened inside the pool.
    assert pw._WORKER_PROVIDER is None


def test_parent_init_not_called_by_pool(fake_executor, monkeypatch):
    calls = []

    def spy_init(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(pool_mod, "init_pair_worker", spy_init)
    frames = _fake_frames()
    pool = OrderedPairPool(frames, _fake_canvas(), None, workers=1)
    with pool:
        assert pool.run_ordered([_make_job(0)], lambda _r: None) == 1
    assert calls == [], "init_pair_worker must only run inside spawned children"
    assert FakeExecutor.instances[0].initializer is spy_init


def test_factors_validation_rejects_incomplete_or_invalid(fake_executor):
    frames = _fake_frames(2)
    canvas = _fake_canvas()
    complete = _fake_factors(frames)
    ids = [f.frame_id.logical_path for f in frames]

    with pytest.raises(ValueError, match="cover every"):
        OrderedPairPool(
            frames, canvas,
            {ids[0]: (1.0, 1.0, 1.0)}, workers=1,
        )
    with pytest.raises(ValueError, match="unknown frame"):
        OrderedPairPool(
            frames, canvas,
            {**complete, "other.fits": (1.0, 1.0, 1.0)}, workers=1,
        )
    with pytest.raises(TypeError, match="plain dict"):
        OrderedPairPool(frames, canvas, list(complete.items()), workers=1)
    for bad in (
        (float("nan"), 1.0, 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 1.0),
        (True, 1.0, 1.0),
        (1.0, 1.0),
    ):
        with pytest.raises((ValueError, TypeError)):
            OrderedPairPool(
                frames, canvas,
                {**complete, ids[0]: bad}, workers=1,
            )
    assert FakeExecutor.instances == []


# ---------------------------------------------------------------------------
# 2. Fake run_ordered: ordering, None observation, ordinal offset, bound
# ---------------------------------------------------------------------------

def test_fake_out_of_order_none_observation_and_ordinal_offset(fake_executor):
    futures_plan = {
        0: {"waits_needed": 3},
        1: {"waits_needed": 0, "result_builder": lambda job: PairResult(
            ordinal=job.ordinal,
            u=job.candidate[1],
            v=job.candidate[2],
            pid=_DEFAULT_CHILD_PID,
            observation=None,
            reads=2,
            decoded=2,
            reprojected=2,
            read_s=0.0,
            decode_s=0.0,
            reproject_s=0.0,
            stats_s=0.0,
        )},
        2: {"waits_needed": 2},
        3: {"waits_needed": 0},
    }
    FakeExecutor.plans = futures_plan
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)

    consumed = []
    batch = [_make_job(o) for o in (5, 6, 7, 8)]
    with pool:
        count = pool.run_ordered(batch, consumed.append)

    assert count == 4
    assert [r.ordinal for r in consumed] == [5, 6, 7, 8]
    assert [r.u for r in consumed] == [0, 0, 0, 0]
    assert [r.v for r in consumed] == [1, 1, 1, 1]
    assert consumed[1].observation is None
    assert consumed[0].observation is not None
    ex = FakeExecutor.instances[0]
    # Every submitted job goes through measure_pair_job only.
    assert all(fn is pw.measure_pair_job for fn, _job in ex.submitted)
    assert [job.ordinal for _fn, job in ex.submitted] == [5, 6, 7, 8]
    # Result was read strictly in input order even though job 1 finished early.
    assert ex.result_order == [0, 1, 2, 3]
    assert ex.shutdown_calls == [(True, True)]


def test_fake_bounded_lazy_generator_and_reuse_two_batches(fake_executor):
    consumed_order = []
    submitted_counts = []
    consume_pids = []
    at_consume_by_batch = []

    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)

    def run_batch(start, count):
        state = {"created": 0, "consume_active": False, "at_consume": []}

        def generator():
            for i in range(count):
                assert not state["consume_active"]
                state["created"] += 1
                yield _make_job(start + i)

        def consume(result):
            ex = FakeExecutor.instances[-1]
            consumed_before = len(state["at_consume"])
            submitted_in_batch = len(ex.submitted) - total_submitted_before
            assert submitted_in_batch == state["created"]
            outstanding = submitted_in_batch - consumed_before
            submitted_counts.append(outstanding)
            state["consume_active"] = True
            state["at_consume"].append(state["created"])
            consume_pids.append(os.getpid())
            consumed_order.append(result.ordinal)
            # No extra next()/submit can happen while consume is running.
            assert (len(ex.submitted) - total_submitted_before
                    - len(state["at_consume"]) == outstanding - 1)
            assert state["created"] == state["at_consume"][-1]
            state["consume_active"] = False

        total_submitted_before = len(
            FakeExecutor.instances[-1].submitted if FakeExecutor.instances else []
        )
        n = pool.run_ordered(generator(), consume)
        at_consume_by_batch.append(list(state["at_consume"]))
        return n

    with pool:
        n1 = run_batch(0, 5)
        n2 = run_batch(20, 3)

    assert n1 == 5 and n2 == 3
    assert consumed_order == [0, 1, 2, 3, 4, 20, 21, 22]
    assert max(submitted_counts) <= 2
    # Before the first consume of a batch at most workers jobs were pulled.
    assert at_consume_by_batch == [[2, 3, 4, 5, 5], [2, 3, 3]]
    assert all(pid == os.getpid() for pid in consume_pids)
    # One executor for both batches inside the single context.
    assert len(FakeExecutor.instances) == 1
    ex = FakeExecutor.instances[0]
    assert len(ex.submitted) == 8
    assert ex.shutdown_calls == [(True, True)]


def test_fake_empty_batch_returns_zero_and_is_reusable(fake_executor):
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=1)
    seen = []
    with pool:
        assert pool.run_ordered([], seen.append) == 0
        assert pool.run_ordered([_make_job(3)], seen.append) == 1
    assert seen == [] or seen[0].ordinal == 3
    assert [r.ordinal for r in seen] == [3]


# ---------------------------------------------------------------------------
# 3. Fake validation / error paths / shutdown
# ---------------------------------------------------------------------------

def _bad_ordinal(job):
    return PairResult(
        ordinal=job.ordinal + 1, u=job.candidate[1], v=job.candidate[2],
        pid=_DEFAULT_CHILD_PID, observation=None, reads=2, decoded=2,
        reprojected=2, read_s=0.0, decode_s=0.0, reproject_s=0.0, stats_s=0.0,
    )


def _bad_u(job):
    return PairResult(
        ordinal=job.ordinal, u=job.candidate[1] + 1, v=job.candidate[2],
        pid=_DEFAULT_CHILD_PID, observation=None, reads=2, decoded=2,
        reprojected=2, read_s=0.0, decode_s=0.0, reproject_s=0.0, stats_s=0.0,
    )


def _bad_v(job):
    return PairResult(
        ordinal=job.ordinal, u=job.candidate[1], v=job.candidate[2] + 1,
        pid=_DEFAULT_CHILD_PID, observation=None, reads=2, decoded=2,
        reprojected=2, read_s=0.0, decode_s=0.0, reproject_s=0.0, stats_s=0.0,
    )


def _bad_pid(pid):
    def builder(job):
        return PairResult(
            ordinal=job.ordinal, u=job.candidate[1], v=job.candidate[2],
            pid=pid, observation=None, reads=2, decoded=2,
            reprojected=2, read_s=0.0, decode_s=0.0, reproject_s=0.0,
            stats_s=0.0,
        )
    return builder


@pytest.mark.parametrize("builder,exc_type", [
    (_bad_ordinal, ValueError),
    (_bad_u, ValueError),
    (_bad_v, ValueError),
    (_bad_pid(os.getpid()), ValueError),
    (_bad_pid(0), ValueError),
    (_bad_pid(-5), ValueError),
    (_bad_pid(True), ValueError),
    (lambda job: object(), TypeError),
])
def test_fake_invalid_result_identity_or_pid_rejected(
    fake_executor, builder, exc_type,
):
    FakeExecutor.plans = {
        0: {"waits_needed": 0, "result_builder": builder},
        1: {"waits_needed": 0},
    }
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(exc_type):
        with pool:
            pool.run_ordered([_make_job(0), _make_job(1)], consumed.append)
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert ex.shutdown_calls == [(True, True)]
    # All queued futures (head and pending) were cancelled.
    assert all(f.cancel_called for f in ex.futures)
    with pytest.raises(RuntimeError):
        pool.run_ordered([_make_job(0)], consumed.append)


def test_fake_invalid_job_type_and_noncontiguous_ordinals(fake_executor):
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(TypeError):
        with pool:
            pool.run_ordered([object()], consumed.append)
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert ex.shutdown_calls == [(True, True)]

    FakeExecutor.reset()
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    with pytest.raises(ValueError, match="contiguous"):
        with pool:
            pool.run_ordered([_make_job(3), _make_job(5)], consumed.append)
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert [j.ordinal for _f, j in ex.submitted] == [3]
    assert ex.shutdown_calls == [(True, True)]


@pytest.mark.parametrize("exc", [
    TimeoutError("WORKER_TIMEOUT"),
    RuntimeError("CHILD_BOOM"),
])
def test_fake_worker_error_propagates_without_replay(fake_executor, exc):
    FakeExecutor.plans = {
        0: {"waits_needed": 0, "exc": exc},
        1: {"waits_needed": 0},
        2: {"waits_needed": 0},
    }
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(type(exc)) as excinfo:
        with pool:
            pool.run_ordered(
                [_make_job(0), _make_job(1), _make_job(2)], consumed.append,
            )
    assert excinfo.value is exc
    assert str(excinfo.value) == str(exc)
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert ex.futures[0].result_called == 1, "worker result must not be replayed"
    assert all(f.cancel_called for f in ex.futures)
    assert ex.shutdown_calls == [(True, True)]  # shutdown exactly once
    with pytest.raises(RuntimeError):
        pool.run_ordered([_make_job(0)], consumed.append)


def test_fake_error_after_one_consumed_and_iterator_error(fake_executor):
    FakeExecutor.plans = {1: {"waits_needed": 0, "exc": ValueError("BAD_JOB")}}
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(ValueError, match="BAD_JOB"):
        with pool:
            pool.run_ordered([_make_job(0), _make_job(1)], consumed.append)
    assert [r.ordinal for r in consumed] == [0]
    ex = FakeExecutor.instances[0]
    assert ex.futures[1].result_called == 1
    assert ex.futures[1].cancel_called
    assert ex.shutdown_calls == [(True, True)]

    FakeExecutor.reset()

    def bad_iterator():
        yield _make_job(0)
        raise RuntimeError("ITER_BOOM")

    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(RuntimeError, match="ITER_BOOM"):
        with pool:
            pool.run_ordered(bad_iterator(), consumed.append)
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert len(ex.submitted) == 1
    assert all(f.cancel_called for f in ex.futures)
    assert ex.shutdown_calls == [(True, True)]


def test_real_future_completed_error_head_blocks_next(monkeypatch):
    """Regression: completed error head must win over refilling the FIFO."""

    class _CompletedFutureExecutor:
        instances = []

        def __init__(self, *, max_workers, mp_context, initializer, initargs):
            self.max_workers = max_workers
            self.mp_context = mp_context
            self.initializer = initializer
            self.initargs = initargs
            self.submitted = []
            self.shutdown_calls = []
            _CompletedFutureExecutor.instances.append(self)

        def submit(self, fn, job):
            index = len(self.submitted)
            self.submitted.append((fn, job))
            future = Future()
            if index == 0:
                n, u, v = job.candidate[0], job.candidate[1], job.candidate[2]
                future.set_result(PairResult(
                    ordinal=job.ordinal, u=u, v=v, pid=_DEFAULT_CHILD_PID,
                    observation=None, reads=2, decoded=2, reprojected=2,
                    read_s=0.0, decode_s=0.0, reproject_s=0.0, stats_s=0.0,
                ))
            elif index == 1:
                future.set_exception(worker_error)
            else:
                future.set_result(PairResult(
                    ordinal=job.ordinal, u=job.candidate[1], v=job.candidate[2],
                    pid=_DEFAULT_CHILD_PID, observation=None, reads=2,
                    decoded=2, reprojected=2, read_s=0.0, decode_s=0.0,
                    reproject_s=0.0, stats_s=0.0,
                ))
            return future

        def shutdown(self, wait=None, cancel_futures=None):
            self.shutdown_calls.append((wait, cancel_futures))

    worker_error = RuntimeError("ALREADY_FAILED_HEAD")
    pulls = []

    def jobs():
        for ordinal in (0, 1, 2):
            pulls.append(ordinal)
            yield _make_job(ordinal)

    monkeypatch.setattr(
        pool_mod, "ProcessPoolExecutor", _CompletedFutureExecutor,
    )
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(RuntimeError) as excinfo:
        with pool:
            pool.run_ordered(jobs(), consumed.append)

    assert excinfo.value is worker_error
    assert [r.ordinal for r in consumed] == [0]
    ex = _CompletedFutureExecutor.instances[0]
    assert [job.ordinal for _fn, job in ex.submitted] == [0, 1]
    assert pulls == [0, 1]
    assert all(fn is pw.measure_pair_job for fn, _job in ex.submitted)
    assert ex.shutdown_calls == [(True, True)]
    with pytest.raises(RuntimeError):
        pool.run_ordered([_make_job(0)], consumed.append)


@pytest.mark.parametrize("fail_rank", [0, 1, 2])
def test_real_future_completed_error_head_all_ranks(
    monkeypatch, fail_rank,
):
    """Regression: completed error head masks iterator errors at every rank."""

    class _CompletedFutureExecutor:
        instances = []

        def __init__(self, *, max_workers, mp_context, initializer, initargs):
            self.max_workers = max_workers
            self.mp_context = mp_context
            self.initializer = initializer
            self.initargs = initargs
            self.submitted = []
            self.shutdown_calls = []
            _CompletedFutureExecutor.instances.append(self)

        def submit(self, fn, job):
            index = len(self.submitted)
            self.submitted.append((fn, job))
            future = Future()
            if index == fail_rank:
                future.set_exception(worker_error)
            else:
                future.set_result(PairResult(
                    ordinal=job.ordinal,
                    u=job.candidate[1],
                    v=job.candidate[2],
                    pid=_DEFAULT_CHILD_PID,
                    observation=None,
                    reads=2,
                    decoded=2,
                    reprojected=2,
                    read_s=0.0,
                    decode_s=0.0,
                    reproject_s=0.0,
                    stats_s=0.0,
                ))
            return future

        def shutdown(self, wait=None, cancel_futures=None):
            self.shutdown_calls.append((wait, cancel_futures))

    worker_error = RuntimeError("worker failure")
    state = {"pulled": [], "past_error": False}

    def jobs():
        for ordinal in range(fail_rank + 1):
            state["pulled"].append(ordinal)
            yield _make_job(ordinal)
        state["past_error"] = True
        raise ValueError("iterator pulled past failure")

    monkeypatch.setattr(
        pool_mod, "ProcessPoolExecutor", _CompletedFutureExecutor,
    )
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []
    with pytest.raises(RuntimeError) as excinfo:
        with pool:
            pool.run_ordered(jobs(), consumed.append)

    assert excinfo.value is worker_error
    assert state["past_error"] is False
    assert state["pulled"] == list(range(fail_rank + 1))
    assert [r.ordinal for r in consumed] == list(range(fail_rank))
    ex = _CompletedFutureExecutor.instances[0]
    assert [job.ordinal for _fn, job in ex.submitted] == list(
        range(fail_rank + 1)
    )
    assert all(fn is pw.measure_pair_job for fn, _job in ex.submitted)
    assert ex.shutdown_calls == [(True, True)]
    with pytest.raises(RuntimeError):
        pool.run_ordered([_make_job(0)], consumed.append)


def test_fake_consume_error_propagates_and_aborts(fake_executor):
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    seen = []

    def consume(result):
        seen.append(result.ordinal)
        raise KeyError("CONSUME_BOOM")

    with pytest.raises(KeyError, match="CONSUME_BOOM"):
        with pool:
            pool.run_ordered([_make_job(0), _make_job(1)], consume)
    assert seen == [0]
    ex = FakeExecutor.instances[0]
    assert ex.futures[0].result_called == 1
    assert all(f.cancel_called for f in ex.futures)
    assert ex.shutdown_calls == [(True, True)]


def test_fake_tick_during_wait_and_tick_error(fake_executor, monkeypatch):
    # Success: long wait triggers tick roughly every 0.5 s in the parent.
    clock = {"t": 0.0}
    FakeExecutor.clock = clock
    FakeExecutor.plans = {0: {"waits_needed": 4}}
    monkeypatch.setattr(
        pool_mod, "time", SimpleNamespace(monotonic=lambda: clock["t"]),
    )
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=1)
    ticks = []
    consumed = []

    def tick():
        ticks.append((os.getpid(), clock["t"]))

    with pool:
        assert pool.run_ordered([_make_job(0)], consumed.append, tick=tick) == 1
    assert len(ticks) == 1
    assert ticks[0][0] == os.getpid()
    assert ticks[0][1] >= 0.5
    assert [r.ordinal for r in consumed] == [0]
    ex = FakeExecutor.instances[0]
    assert ex.wait_calls and all(timeout == 0.5 for _i, timeout in ex.wait_calls)

    # Tick error propagates, aborts pending, no consume and no replay.
    FakeExecutor.reset()
    clock = {"t": 0.0}
    FakeExecutor.clock = clock
    FakeExecutor.plans = {0: {"waits_needed": 10}}
    monkeypatch.setattr(
        pool_mod, "time", SimpleNamespace(monotonic=lambda: clock["t"]),
    )
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=2)
    consumed = []

    def bad_tick():
        raise RuntimeError("TICK_BOOM")

    with pytest.raises(RuntimeError, match="TICK_BOOM"):
        with pool:
            pool.run_ordered(
                [_make_job(0), _make_job(1)], consumed.append, tick=bad_tick,
            )
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert ex.futures[0].result_called == 0
    assert all(f.cancel_called for f in ex.futures)
    assert ex.shutdown_calls == [(True, True)]


def test_fake_daemon_parent_refused_before_executor_creation(
    fake_executor, monkeypatch,
):
    monkeypatch.setattr(
        pool_mod.multiprocessing,
        "current_process",
        lambda: SimpleNamespace(daemon=True),
    )
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=1)
    with pytest.raises(RuntimeError, match="daemonic"):
        with pool:
            pass
    assert FakeExecutor.instances == []


def test_fake_lifecycle_before_after_reentrance_and_single_use(fake_executor):
    pool = OrderedPairPool(_fake_frames(), _fake_canvas(), None, workers=1)
    consumed = []
    with pytest.raises(RuntimeError):
        pool.run_ordered([_make_job(0)], consumed.append)

    entered = pool.__enter__()
    assert entered is pool
    with pytest.raises(RuntimeError):
        pool.__enter__()

    def consume(result):
        consumed.append(result.ordinal)
        with pytest.raises(RuntimeError, match="reentrant"):
            pool.run_ordered([_make_job(99)], consumed.append)

    assert pool.run_ordered([_make_job(0)], consume) == 1
    assert consumed == [0]
    pool.__exit__(None, None, None)

    with pytest.raises(RuntimeError):
        pool.run_ordered([_make_job(1)], consumed.append)
    with pytest.raises(RuntimeError):
        pool.__enter__()
    ex = FakeExecutor.instances[0]
    assert ex.shutdown_calls == [(True, True)]  # single shutdown, reused context


# ---------------------------------------------------------------------------
# Real TAN RGB FITS helpers (copied from the frozen worker test contract)
# ---------------------------------------------------------------------------

def _make_tan_rgb_frames(folder: Path, *, n: int = 3, h: int = 64, w: int = 72):
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(20261229 + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"pp{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"pp{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


@contextlib.contextmanager
def _isolated_worker_state():
    saved = (
        pw._WORKER_PROVIDER,
        pw._WORKER_CANVAS,
        pw._WORKER_FRAME_IDS,
        pw._WORKER_BBOXES,
        zz._RELATIVE_PHOTOMETRY_FACTORS,
    )
    pw._WORKER_PROVIDER = None
    pw._WORKER_CANVAS = None
    pw._WORKER_FRAME_IDS = None
    pw._WORKER_BBOXES = None
    zz._arm_relative_photometry_factors(None)
    try:
        yield
    finally:
        (
            pw._WORKER_PROVIDER,
            pw._WORKER_CANVAS,
            pw._WORKER_FRAME_IDS,
            pw._WORKER_BBOXES,
            zz._RELATIVE_PHOTOMETRY_FACTORS,
        ) = saved


def _parent_phot_valid(descs, canvas):
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(None)
        provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
        masks = []
        for i, bbox in enumerate(provider.bboxes):
            data, valid = provider.read_crop(i, bbox)
            masks.append(
                np.asarray(valid, dtype=bool)
                & np.all(np.isfinite(data), axis=-1)
            )
        bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    return masks, bboxes


def _serial_reference(descs, canvas, u, v, bbox, common, n_common, factors):
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(factors)
        provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
        u_data, u_valid = provider.read_crop(u, bbox)
        v_data, v_valid = provider.read_crop(v, bbox)
        obs = measure_pair_observation(u_data, v_data, common, n_common)
        del u_data, u_valid, v_data, v_valid
    return obs


def _assert_obs_exact(got, expected):
    if expected is None:
        assert got is None
        return
    assert got is not None
    got_delta, got_w, got_edge = got
    exp_delta, exp_w, exp_edge = expected
    assert isinstance(got_delta, np.ndarray) and got_delta.dtype == np.float64
    assert isinstance(got_w, np.ndarray) and got_w.dtype == np.float64
    assert got_delta.shape == (3,) and got_w.shape == (3,)
    assert got_delta.tobytes() == np.asarray(exp_delta, dtype=np.float64).tobytes()
    assert got_w.tobytes() == np.asarray(exp_w, dtype=np.float64).tobytes()
    assert struct.pack("<d", float(got_edge)) == struct.pack("<d", float(exp_edge))


def _factors_for(descs):
    out = {}
    for i, f in enumerate(descs):
        a = 1.0 + 0.07 * (i + 1)
        out[f.frame_id.logical_path] = (
            round(a, 4),
            round(0.88 - 0.03 * i, 4),
            round(1.19 + 0.05 * i, 4),
        )
    return out


def _build_real_batch(descs, canvas, ordinals, *, mode: int):
    """Build one job per intersecting pair, with a mode-specific mask."""
    masks, bboxes = _parent_phot_valid(descs, canvas)
    out = []
    for u in range(len(bboxes)):
        for v in range(u + 1, len(bboxes)):
            uy0, uy1, ux0, ux1 = bboxes[u]
            vy0, vy1, vx0, vx1 = bboxes[v]
            iy0, iy1 = max(uy0, vy0), min(uy1, vy1)
            ix0, ix1 = max(ux0, vx0), min(ux1, vx1)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            h, w = iy1 - iy0, ix1 - ix0
            base = (
                masks[u][iy0 - uy0:iy1 - uy0, ix0 - ux0:ix1 - ux0]
                & masks[v][iy0 - vy0:iy1 - vy0, ix0 - vx0:ix1 - vx0]
            )
            yy, xx = np.mgrid[0:h, 0:w]
            if mode == 0:
                pattern = ((yy + 2 * xx) % 3) != 0
            else:
                pattern = ((2 * yy + xx) % 5) != 0
            common = base & pattern
            n_common = int(np.count_nonzero(common))
            if n_common < 32:
                continue
            bbox = (iy0, iy1, ix0, ix1)
            candidate = (n_common, u, v, iy0, iy1, ix0, ix1)
            job = pack_pair_job(ordinals[len(out)], candidate, common)
            out.append({
                "job": job,
                "u": u,
                "v": v,
                "bbox": bbox,
                "common": common,
                "common_copy": common.copy(),
                "n_common": n_common,
            })
            if len(out) == len(ordinals):
                return out
    raise AssertionError("test scene must yield enough intersecting pairs")


def _mem_available_bytes():
    return int(psutil.virtual_memory().available)


def _require_mem_available():
    available = _mem_available_bytes()
    limit = int(1.25 * 1024 ** 3)
    if available < limit:
        raise RuntimeError(
            f"MemAvailable {available} bytes < {limit} bytes: refusing real "
            "2-worker spawn test"
        )
    return available


def _pid_exists(pid: int) -> bool:
    return bool(psutil.pid_exists(int(pid)))


def _child_pids() -> set:
    return {int(child.pid) for child in mp.active_children()}


# ---------------------------------------------------------------------------
# 4. Real spawn: 2 workers, two batches, parity, pids, no survivors
# ---------------------------------------------------------------------------

def test_real_spawn_two_workers_two_batches_parity(tmp_path):
    _require_mem_available()
    preexisting_children = _child_pids()
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=3, h=64, w=72)
    canvas = zg.build_canvas(descs)
    factors = _factors_for(descs)

    batch1 = _build_real_batch(descs, canvas, [4, 5, 6], mode=0)
    batch2 = _build_real_batch(descs, canvas, [20, 21, 22], mode=1)
    assert len(batch1) == 3 and len(batch2) == 3
    # Distinct masks between the two batches for the same pairs.
    assert batch1[0]["job"].common_bits != batch2[0]["job"].common_bits
    assert all(
        np.array_equal(entry["common"], entry["common_copy"])
        for entry in batch1 + batch2
    )

    serial1 = [
        _serial_reference(
            descs, canvas, e["u"], e["v"], e["bbox"], e["common"],
            e["n_common"], factors,
        )
        for e in batch1
    ]
    serial2 = [
        _serial_reference(
            descs, canvas, e["u"], e["v"], e["bbox"], e["common"],
            e["n_common"], factors,
        )
        for e in batch2
    ]
    assert all(obs is not None for obs in serial1 + serial2)

    frames_list = list(descs)
    factors_original = copy.deepcopy(factors)
    parent_pid = os.getpid()

    with _isolated_worker_state():
        sentinel = {
            f.frame_id.logical_path: (1.5, 1.25, 1.75) for f in descs
        }
        zz._arm_relative_photometry_factors(sentinel)
        parent_before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)

        pool = OrderedPairPool(frames_list, canvas, factors, workers=2)
        # Caller-owned containers mutated after construction must not affect pool.
        frames_list.clear()
        factors.clear()
        factors["mutated.fits"] = (9.0, 9.0, 9.0)

        results1 = []
        consume1_pids = []

        def consume1(result):
            consume1_pids.append(os.getpid())
            results1.append(result)

        results2 = []
        consume2_pids = []

        def consume2(result):
            consume2_pids.append(os.getpid())
            results2.append(result)

        with pool:
            n1 = pool.run_ordered(
                (entry["job"] for entry in batch1), consume1,
            )
            n2 = pool.run_ordered(
                (entry["job"] for entry in batch2), consume2,
            )

        assert n1 == 3 and n2 == 3
        assert consume1_pids == [parent_pid] * 3
        assert consume2_pids == [parent_pid] * 3

        for results, batch, serial in (
            (results1, batch1, serial1),
            (results2, batch2, serial2),
        ):
            assert [r.ordinal for r in results] == [
                entry["job"].ordinal for entry in batch
            ]
            for result, entry, expected in zip(results, batch, serial):
                assert isinstance(result, PairResult)
                assert result.u == entry["u"] and result.v == entry["v"]
                assert result.reads == 2
                assert result.decoded == 2 and result.reprojected == 2
                assert isinstance(result.pid, int) and result.pid > 0
                assert result.pid != parent_pid
                _assert_obs_exact(result.observation, expected)

        child_pids = {r.pid for r in results1 + results2}
        assert len(child_pids) <= 2
        assert parent_pid not in child_pids
        # Parent state fully restored/untouched: sentinel factors, no provider.
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before
        assert pw._WORKER_PROVIDER is None
        assert pw._WORKER_CANVAS is None
        assert pw._WORKER_BBOXES is None
        # Parent masks were not mutated.
        for entry in batch1 + batch2:
            assert np.array_equal(entry["common"], entry["common_copy"])

    # Factors used for parity were the original non-unit copies.
    assert factors_original != factors

    # No surviving child worker processes after the context exits.
    deadline = time.monotonic() + 5.0
    while any(_pid_exists(pid) for pid in child_pids):
        if time.monotonic() > deadline:
            raise AssertionError(
                f"child worker pid(s) still alive: {sorted(child_pids)}"
            )
        time.sleep(0.05)
    # No new child processes vs the pre-existing snapshot (do not interfere
    # with children owned by other tests).
    deadline = time.monotonic() + 5.0
    while True:
        new_children = _child_pids() - preexisting_children
        if not new_children:
            break
        if time.monotonic() > deadline:
            raise AssertionError(
                f"new child process(es) survived: {sorted(new_children)}"
            )
        time.sleep(0.05)

    # Single-use pool cannot be re-entered after exit.
    with pytest.raises(RuntimeError):
        with pool:
            pass
