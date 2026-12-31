"""ZM-550-M3d4a — injectable ordered-edge pair dispatch tests (offline).

Synthetic, spawn-free tests of the private Step-C parallel dispatch path:

* synchronous pool/context doubles on a test stream that read real synthetic
  pixels and run the real pair kernel on the real packed jobs (unpackbits
  little, ordinal, PairResult);
* both D2 and D2 bis solvers via ``_stream`` compared to the exact serial plan
  (plan_sha256 + observations), with holed/saturated masks and shifted bboxes;
* progress enabled/disabled, refusal (factory yields ``None``), default without
  factory, context closure before components, no replay on error, bad
  order/count/identity, lazy job masks and metrics accounting.
"""

from __future__ import annotations

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic.core.zegrid import photometric_pair_worker as pw
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    solve_hybrid_two_pass_photometric_plan,
)
import zemosaic.core.zegrid.photometric_graph_solver as graph_mod
import zemosaic.core.zegrid.photometric_hybrid_solver as hybrid_mod
from zemosaic.core.zegrid.photometric_pair_dispatch import run_ordered_edges
from zemosaic.core.zegrid.photometric_pair_kernel import measure_pair_observation
from zemosaic.core.zegrid.photometric_pair_worker import PairResult, pack_pair_job
from zemosaic.core.zegrid.photometric_plan import plan_sha256
from zemosaic.core.zegrid.photometric_progress import Pass1IoMetrics, Pass1Progress
from zemosaic.core.zegrid.photometric_provider import (
    SyntheticFrameProvider,
    _ValidatingStream,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    AlignedFrameCrop,
    build_synthetic_rgb_mosaic_scene,
)


STRATEGIES = ("global_graph", "hybrid_two_pass")
_SEED = 20261228


def _solver(strategy):
    if strategy == "global_graph":
        return solve_global_graph_photometric_plan, graph_mod
    return solve_hybrid_two_pass_photometric_plan, hybrid_mod


def _modified_frames(k: int = 4):
    scene = build_synthetic_rgb_mosaic_scene(seed=_SEED)
    out = []
    for idx, f in enumerate(scene.frames[:k]):
        data = np.array(f.data, copy=True)
        valid = np.array(f.valid, copy=True)
        # Valid holes and saturation blocks.
        valid[::7, ::5] = False
        if idx % 2 == 0:
            data[2:5, 3:6, :] = 64000.0
        # Shifted bboxes (data shape preserved, canvas footprint shifted).
        y0, y1, x0, x1 = (int(v) for v in f.bbox)
        out.append(AlignedFrameCrop(
            f.frame_id,
            (y0 + idx % 3, y1 + idx % 3, x0 + idx % 2, x1 + idx % 2),
            data,
            valid,
        ))
    return out


class _Stream:
    """Test stream over real synthetic pixels (no factory attribute)."""

    def __init__(self, provider, metrics=None):
        self._inner = _ValidatingStream(provider, metrics=metrics)
        self.pass1_io_metrics = metrics
        self.read_frame_calls = []
        self.read_crop_calls = []

    def read_frame(self, index, bbox):
        self.read_frame_calls.append((int(index), tuple(bbox)))
        return self._inner.read_frame(index, bbox)

    def read_crop(self, index, bbox):
        self.read_crop_calls.append((int(index), tuple(bbox)))
        return self._inner.read_crop(index, bbox)


class _StreamWithFactory(_Stream):
    def __init__(self, provider, *, factory, metrics=None):
        super().__init__(provider, metrics=metrics)
        self._factory = factory
        self.factory_calls = []

    def pair_pool_context(self, n_edges):
        self.factory_calls.append(int(n_edges))
        return self._factory(int(n_edges))


class _PoolCtx:
    def __init__(self, pool, log, n_edges):
        self._pool = pool
        self._log = log
        self._n = n_edges

    def __enter__(self):
        self._log.append(("enter", self._n))
        return self._pool

    def __exit__(self, exc_type, exc, tb):
        self._log.append((
            "exit", self._n, None if exc_type is None else exc_type.__name__,
        ))
        return False


class _SyncRealPool:
    """Synchronous pool double: real packed jobs, real reads, real kernel."""

    def __init__(
        self, provider, *, kernel=None, log=None, pack_calls=None,
        fail_at=None, tick_calls=0,
    ):
        self._provider = provider
        self._kernel = kernel or measure_pair_observation
        self._log = log
        self._pack_calls = pack_calls
        self._fail_at = fail_at
        self._tick_calls = tick_calls
        self.results = []
        self.run_calls = 0
        self.pack_counts_at_consume = []
        self.ticks = []

    def run_ordered(self, jobs, consume, *, tick=None):
        self.run_calls += 1
        consumed = 0
        for job in jobs:
            if not isinstance(job, pw.PairJob):
                raise TypeError("jobs must be PairJob")
            if not isinstance(job.common_bits, bytes):
                raise TypeError("common_bits must be bytes")
            n_common, u, v, iy0, iy1, ix0, ix1 = job.candidate
            bits = (iy1 - iy0) * (ix1 - ix0)
            packed = np.frombuffer(job.common_bits, dtype=np.uint8)
            unpacked = np.unpackbits(packed, count=bits, bitorder="little")
            common = unpacked.reshape(iy1 - iy0, ix1 - ix0).astype(
                np.bool_, copy=False
            )
            assert int(np.count_nonzero(common)) == n_common
            if tick is not None:
                for _ in range(self._tick_calls):
                    tick()
                    self.ticks.append(consumed)
            t0 = time.monotonic()
            u_data, _uv = self._provider.read_crop(u, (iy0, iy1, ix0, ix1))
            read_s = time.monotonic() - t0
            t0 = time.monotonic()
            v_data, _vv = self._provider.read_crop(v, (iy0, iy1, ix0, ix1))
            read_s += time.monotonic() - t0
            t0 = time.monotonic()
            obs = self._kernel(u_data, v_data, common, n_common)
            stats_s = time.monotonic() - t0
            if obs is None:
                observation = None
            else:
                delta, w, edge_var_value = obs
                observation = (
                    np.ascontiguousarray(delta, dtype=np.float64).copy(),
                    np.ascontiguousarray(w, dtype=np.float64).copy(),
                    float(edge_var_value),
                )
            result = PairResult(
                ordinal=job.ordinal,
                u=u,
                v=v,
                pid=424242,
                observation=observation,
                reads=2,
                decoded=2,
                reprojected=2,
                read_s=float(max(0.0, read_s)),
                decode_s=0.002,
                reproject_s=0.003,
                stats_s=float(max(0.0, stats_s)),
            )
            if self._pack_calls is not None:
                self.pack_counts_at_consume.append(
                    (job.ordinal, len(self._pack_calls))
                )
            if self._fail_at is not None and job.ordinal == self._fail_at:
                raise RuntimeError("synthetic pool failure")
            consume(result)
            self.results.append(result)
            consumed += 1
        return consumed


def _factory(pool, log):
    def make(n_edges):
        return _PoolCtx(pool, log, n_edges)
    return make


def _record_kernel(module, record, *, none_at=None):
    real = module.measure_pair_observation
    state = {"n": 0}

    def wrapper(u_data, v_data, common, n_common):
        idx = state["n"]
        state["n"] += 1
        if none_at is not None and idx == none_at:
            record.append(None)
            return None
        obs = real(u_data, v_data, common, n_common)
        if obs is None:
            record.append(None)
        else:
            record.append((
                np.asarray(obs[0]).copy(),
                np.asarray(obs[1]).copy(),
                float(obs[2]),
            ))
        return obs

    return wrapper


def _pool_kernel(none_at=None):
    state = {"n": 0}

    def kernel(u_data, v_data, common, n_common):
        idx = state["n"]
        state["n"] += 1
        if none_at is not None and idx == none_at:
            return None
        return measure_pair_observation(u_data, v_data, common, n_common)
    return kernel


def _observations_equal(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not y:
                return False
            continue
        if not (np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1])
                and float(x[2]) == float(y[2])):
            return False
    return True


def _run_stream(solver, frames, stream, *, progress=None):
    kwargs = {"_stream": stream}
    if progress is not None:
        kwargs["pass1_progress"] = progress
    return solver(frames, **kwargs)


# ---------------------------------------------------------------------------
# 1. Both solvers: parallel path exact parity, observations, metrics, progress
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", STRATEGIES)
def test_solvers_pool_path_matches_serial_plan_and_observations(
    strategy, monkeypatch,
):
    solver, module = _solver(strategy)
    frames = _modified_frames()
    provider = SyntheticFrameProvider(frames)

    serial_obs = []
    monkeypatch.setattr(
        module, "measure_pair_observation",
        _record_kernel(module, serial_obs),
    )
    serial_plan = solver(frames)
    serial_sha = plan_sha256(serial_plan)

    # Reset graph/hybrid kernel wrapper call count is fresh per wrapper; the
    # serial record must match pool results one-for-one.
    monkeypatch.undo()
    monkeypatch.setattr(
        module, "measure_pair_observation",
        _record_kernel(module, []),
    )

    pack_calls = []
    real_pack = pw.pack_pair_job

    def tracked_pack(ordinal, candidate, common):
        assert isinstance(common, np.ndarray) and common.dtype == np.bool_
        pack_calls.append(int(ordinal))
        return real_pack(ordinal, candidate, common)

    monkeypatch.setattr(pw, "pack_pair_job", tracked_pack)

    metrics = Pass1IoMetrics()
    pack_calls.clear()
    events = []
    log = events
    pool = _SyncRealPool(
        provider, kernel=_pool_kernel(), pack_calls=pack_calls,
    )
    stream = _StreamWithFactory(
        provider, factory=_factory(pool, log), metrics=metrics,
    )
    pool_plan = _run_stream(
        solver, frames, stream, progress=lambda *a: events.append(a),
    )
    assert plan_sha256(pool_plan) == serial_sha
    pool_obs = [r.observation for r in pool.results]
    assert _observations_equal(serial_obs, pool_obs)

    # Exact ordered dispatch, one ordinal per edge, no item skipped.
    edges = len(pool.results)
    assert edges >= 2
    assert [r.ordinal for r in pool.results] == list(range(edges))
    assert pool.run_calls == 1
    ctx_events = [e for e in events if e[0] in ("enter", "exit")]
    assert ctx_events == [("enter", edges), ("exit", edges, None)]
    assert stream.factory_calls == [edges]
    # No parent Step-C reads on the pool path.
    assert stream.read_crop_calls == []
    # Step A reads every pose once on its full bbox; the canonical weight
    # pass then re-reads every eligible pose on its full bbox
    # (measure_historical_weight_pass, ascending eligible order). Verified for
    # this fixture: all 4 poses are eligible (support > 0, no isolated
    # component), so support_reads + weight_reads = 2 * len(frames) = 8.
    n = len(frames)
    support_reads = n
    weight_reads = n  # verified eligible set of this fixture: every pose
    assert len(stream.read_frame_calls) == support_reads + weight_reads
    assert stream.read_frame_calls == [
        (i, frames[i].bbox) for i in range(n)
    ] + [(i, frames[i].bbox) for i in range(n)]

    # Lazy jobs: exactly one new mask packed before each consume, never a batch.
    assert [n for _o, n in pool.pack_counts_at_consume] == list(
        range(1, edges + 1)
    )
    assert pack_calls == list(range(edges))

    # Metrics: real reads/durations per result recorded once in the parent.
    c_slot = metrics.by_phase["C"]
    assert c_slot["reads"] == 2 * edges
    assert c_slot["decodes"] == 2 * edges
    assert c_slot["reprojections"] == 2 * edges
    assert c_slot["read_s"] == pytest.approx(
        sum(r.read_s for r in pool.results), abs=1e-12,
    )
    assert c_slot["decode_s"] == pytest.approx(0.002 * edges, abs=1e-12)
    assert c_slot["reproject_s"] == pytest.approx(0.003 * edges, abs=1e-12)
    assert metrics.by_phase["A"]["reads"] == support_reads + weight_reads

    # Progress: parallel label, real total, kept/rejected, distinct timings.
    pair_events = [
        e for e in events if e[1] == "gauge:pass1:pairs"
    ]
    starts = [e for e in pair_events if e[0] == "start"]
    ends = [e for e in pair_events if e[0] == "end"]
    assert len(starts) == 1 and len(ends) == 1
    assert starts[0][2] == 0 and starts[0][3] == edges
    assert "parallel" in starts[0][4]
    end_detail = ends[0][4]
    assert "kept=" in end_detail and "rejected=" in end_detail
    assert "loop_s=" in end_detail and "stats_s=" in end_detail
    assert "(children_sum)" in end_detail
    assert ends[0][2] == edges and ends[0][3] == edges
    # Context closed before the components stage starts.
    close_idx = next(
        i for i, e in enumerate(events)
        if e[0] == "exit"
    )
    comp_idx = next(
        i for i, e in enumerate(events)
        if e[1] == "gauge:pass1:components" and e[0] == "start"
    )
    assert close_idx < comp_idx
    assert ctx_events[-1][0] == "exit"


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_solvers_pool_path_progress_disabled_and_none_observation(
    strategy, monkeypatch,
):
    solver, module = _solver(strategy)
    frames = _modified_frames()
    provider = SyntheticFrameProvider(frames)

    serial_obs = []
    monkeypatch.setattr(
        module, "measure_pair_observation",
        _record_kernel(module, serial_obs, none_at=1),
    )
    serial_sha = plan_sha256(solver(frames))
    monkeypatch.undo()
    monkeypatch.setattr(
        module, "measure_pair_observation",
        _record_kernel(module, []),
    )

    metrics = Pass1IoMetrics()
    pool = _SyncRealPool(provider, kernel=_pool_kernel(none_at=1))
    log = []
    stream = _StreamWithFactory(
        provider, factory=_factory(pool, log), metrics=metrics,
    )
    # No pass1_progress => progress disabled; no events possible.
    plan = _run_stream(solver, frames, stream)
    assert plan_sha256(plan) == serial_sha
    assert _observations_equal(
        serial_obs, [r.observation for r in pool.results],
    )
    assert any(r.observation is None for r in pool.results)
    assert stream.read_crop_calls == []
    # Metrics are only wired when progress is enabled in the solvers.
    assert metrics.by_phase["C"]["reads"] == 0
    assert log == [("enter", len(pool.results)), (
        "exit", len(pool.results), None,
    )]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_factory_yields_none_refusal_and_no_factory_default_serial(strategy):
    solver, _module = _solver(strategy)
    frames = _modified_frames()
    provider = SyntheticFrameProvider(frames)

    base_plan = solver(frames)
    base_sha = plan_sha256(base_plan)

    # Default: no factory attribute at all -> exact existing serial path.
    stream = _Stream(provider)
    plan = _run_stream(solver, frames, stream)
    assert plan_sha256(plan) == base_sha
    assert len(stream.read_crop_calls) == 2 * _plan_edges(base_plan)

    # Factory returns a context whose __enter__ yields None -> serial path.
    def refuse(_n_edges):
        class _RefuseCtx:
            def __enter__(self):
                return None

            def __exit__(self, *_a):
                return False
        return _RefuseCtx()

    stream2 = _StreamWithFactory(provider, factory=refuse)
    plan2 = _run_stream(solver, frames, stream2)
    assert plan_sha256(plan2) == base_sha
    assert len(stream2.read_crop_calls) == 2 * _plan_edges(base_plan)
    assert stream2.factory_calls == [_plan_edges(base_plan)]


def _plan_edges(plan):
    return int(plan.provenance["solver_diagnostics"]["n_used_edges"])


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_no_factory_call_when_fewer_than_two_edges(strategy):
    solver, _module = _solver(strategy)
    frames = _modified_frames(1)
    provider = SyntheticFrameProvider(frames)

    def boom(_n_edges):
        raise AssertionError("factory must not be called with < 2 edges")

    stream = _StreamWithFactory(provider, factory=boom)
    plan = _run_stream(solver, frames, stream)
    assert _plan_edges(plan) == 0
    assert stream.factory_calls == []
    assert stream.read_crop_calls == []


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_context_closed_on_error_no_serial_replay(strategy):
    solver, _module = _solver(strategy)
    frames = _modified_frames()
    provider = SyntheticFrameProvider(frames)
    ref_edges = _plan_edges(solver(frames))

    pool = _SyncRealPool(provider, kernel=_pool_kernel(), fail_at=1)
    log = []
    stream = _StreamWithFactory(
        provider, factory=_factory(pool, log),
    )
    with pytest.raises(RuntimeError, match="synthetic pool failure"):
        _run_stream(solver, frames, stream)
    assert pool.run_calls == 1
    assert stream.read_crop_calls == []  # no serial recovery
    assert log == [("enter", ref_edges), ("exit", ref_edges, "RuntimeError")]


# ---------------------------------------------------------------------------
# 2. Helper contract: progress tick, validation errors, None forwarding
# ---------------------------------------------------------------------------

def _helper_inputs(n_edges=2):
    bboxes = [(0, 4, 0, 4)] * (n_edges + 2)
    phot_valid = [np.ones((4, 4), dtype=bool) for _ in bboxes]
    used_edges = [
        (16, 0, 1, 0, 4, 0, 4),
        (16, 0, 2, 0, 4, 0, 4),
    ][:n_edges]
    return used_edges, bboxes, phot_valid


def _make_result(ordinal, cand, observation=None):
    return PairResult(
        ordinal=ordinal, u=cand[1], v=cand[2], pid=999999,
        observation=observation, reads=2, decoded=2, reprojected=2,
        read_s=0.01, decode_s=0.002, reproject_s=0.003, stats_s=0.02,
    )


class _DirectPool:
    def __init__(self, action):
        self._action = action
        self.run_calls = 0

    def run_ordered(self, jobs, consume, *, tick=None):
        self.run_calls += 1
        return self._action(jobs, consume, tick)


def test_helper_progress_tick_no_advance_and_no_duplicate_terminal():
    used_edges, bboxes, phot_valid = _helper_inputs(2)
    events = []
    progress = Pass1Progress(lambda *a: events.append(a), interval_s=0.0)
    accepted = []

    def action(jobs, consume, tick):
        consumed = 0
        for job in jobs:
            tick()  # waiting tick at current counter
            obs = None if job.ordinal == 0 else (
                np.array([1.0, 2.0, 3.0]),
                np.array([1.0, 1.0, 1.0]),
                0.5,
            )
            consume(_make_result(job.ordinal, job.candidate, obs))
            consumed += 1
        return consumed

    pool = _DirectPool(action)
    done, loop_s, stats_s = run_ordered_edges(
        pool=pool,
        used_edges=used_edges,
        bboxes=bboxes,
        phot_valid=phot_valid,
        progress=progress,
        read_stats=None,
        io_metrics=None,
        accept=lambda cand, obs: accepted.append((cand, obs)),
    )
    assert done == 2 and loop_s >= 0.0
    assert stats_s == pytest.approx(0.04)
    assert pool.run_calls == 1
    assert [obs for _c, obs in accepted][0] is None
    assert accepted[1][1] is not None
    pair_events = [e for e in events if e[1] == "gauge:pass1:pairs"]
    ends = [e for e in pair_events if e[0] == "end"]
    assert len(ends) == 1
    assert ends[0][2] == 2 and ends[0][3] == 2
    assert len([
        e for e in pair_events if e[0] == "progress" and e[2] == 2
    ]) == 1
    # Tick progress events never advance past the consumed count and never
    # fabricate a terminal event before the single end.
    seen_consumed = 0
    for e in pair_events:
        if e[0] == "progress":
            assert e[2] <= 2
        elif e[0] == "start":
            assert e[2] == 0
    assert "kept=1 rejected=1" in ends[0][4]


def test_helper_rejects_bad_result_identity_order_and_counts():
    used_edges, bboxes, phot_valid = _helper_inputs(2)
    progress = Pass1Progress(None)

    def run_with(action):
        pool = _DirectPool(action)
        return run_ordered_edges(
            pool=pool, used_edges=used_edges, bboxes=bboxes,
            phot_valid=phot_valid, progress=progress, read_stats=None,
            io_metrics=None, accept=lambda cand, obs: None,
        )

    # Wrong ordinal (out of order).
    def bad_ordinal(jobs, consume, tick):
        consume(_make_result(1, used_edges[0]))
        return 1

    with pytest.raises(ValueError, match="contiguous"):
        run_with(bad_ordinal)

    # Wrong u/v identity for the ordinal.
    def bad_identity(jobs, consume, tick):
        bad = (16, 0, 3, 0, 4, 0, 4)
        consume(_make_result(0, bad))
        return 1

    with pytest.raises(ValueError, match="identity mismatch"):
        run_with(bad_identity)

    # Short consumed count.
    def short(jobs, consume, tick):
        consume(_make_result(0, used_edges[0]))
        return 1

    with pytest.raises(RuntimeError, match="expected 2"):
        run_with(short)

    # Consumes all but reports a wrong pool return count.
    def wrong_return(jobs, consume, tick):
        for job in jobs:
            consume(_make_result(job.ordinal, job.candidate))
        return 1

    with pytest.raises(RuntimeError, match="consumed 1 results"):
        run_with(wrong_return)

    # Non PairResult object.
    def non_result(jobs, consume, tick):
        consume(SimpleNamespace(ordinal=0, u=0, v=1))
        return 1

    with pytest.raises(TypeError, match="non-PairResult"):
        run_with(non_result)

    # Too many results from the pool (returns 3 for 2 edges).
    def too_many(jobs, consume, tick):
        for job in jobs:
            consume(_make_result(job.ordinal, job.candidate))
        return 3

    with pytest.raises(RuntimeError, match="consumed 3 results"):
        run_with(too_many)


def test_helper_metrics_recorded_exactly_once():
    used_edges, bboxes, phot_valid = _helper_inputs(2)
    progress = Pass1Progress(None)
    metrics = Pass1IoMetrics()
    read_stats = {"a_reads": 0, "a_read_s": 0.0, "c_reads": 0, "c_read_s": 0.0}

    def action(jobs, consume, tick):
        consumed = 0
        for job in jobs:
            consume(_make_result(job.ordinal, job.candidate))
            consumed += 1
        return consumed

    run_ordered_edges(
        pool=_DirectPool(action), used_edges=used_edges, bboxes=bboxes,
        phot_valid=phot_valid, progress=progress, read_stats=read_stats,
        io_metrics=metrics, accept=lambda cand, obs: None,
    )
    slot = metrics.by_phase["C"]
    assert read_stats["c_reads"] == 4
    assert read_stats["c_read_s"] == pytest.approx(0.02)
    assert slot == {
        "reads": 4, "read_s": pytest.approx(0.02),
        "decodes": 4, "decode_s": pytest.approx(0.004),
        "reprojections": 4, "reproject_s": pytest.approx(0.006),
    }
