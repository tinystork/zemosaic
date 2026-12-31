"""ZM-550-M3d7h — private opt-in wiring of the validated M3d7 projection
cache + pool to the real FITS plan builder.

Only :func:`build_fits_photometric_plan` /
:func:`solve_provider_photometric_plan` private keywords are exercised:
no driver activation, no legacy, no solver/runtime/planner changes and no
other test edits. Real temporary TAN RGB FITS drive the plans (like the
existing pair_runtime tests). The relative-photometry global state is always
saved and restored.
"""

from __future__ import annotations

import contextlib
import copy
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import pytest
import psutil
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_cached_pair_runtime as cpruntime
from zemosaic.core.zegrid import photometric_pair_pool as pool_mod
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid import photometric_projection_provider as prov_mod
from zemosaic.core.zegrid import photometric_projection_store as store_mod
from zemosaic.core.zegrid.photometric_plan import (
    load_photometric_plan,
    plan_scientific_dict,
    plan_sha256,
    save_photometric_plan,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionStore,
    projection_nbytes,
)

_SEED = 20261230
_SPWN_MIN_AVAILABLE = int(1.25 * 1024 ** 3)
_ON_FACTORS_TEMPLATE = (
    (1.11, 0.87, 1.23),
    (0.93, 1.17, 0.81),
    (1.29, 0.91, 1.07),
    (0.84, 1.09, 1.31),
)


# ---------------------------------------------------------------------------
# Global-state hygiene
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _relative_photometry_restored():
    yield
    assert zz._RELATIVE_PHOTOMETRY_FACTORS is None, (
        "relative photometry globals were not restored")


@contextlib.contextmanager
def _armed(factors):
    saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    zz._arm_relative_photometry_factors(factors)
    try:
        yield
    finally:
        zz._arm_relative_photometry_factors(saved)


# ---------------------------------------------------------------------------
# Helpers (mirroring the existing pair_runtime test style)
# ---------------------------------------------------------------------------

class LiveProbe:
    """Deterministic zero-arg probe returning a scripted sequence of values."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        index = min(self.calls, len(self.values) - 1)
        self.calls += 1
        value = self.values[index]
        if isinstance(value, BaseException):
            raise value
        return value


def _require_spawn_resources():
    available = int(psutil.virtual_memory().available)
    if available < _SPWN_MIN_AVAILABLE:
        pytest.skip(
            f"MemAvailable {available} bytes < {_SPWN_MIN_AVAILABLE} bytes; "
            "refusing real 2-worker spawn test"
        )
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count() or 1
    if affinity < 2:
        pytest.skip(
            f"CPU affinity {affinity} < 2; refusing real 2-worker spawn test"
        )


def _child_pids():
    return {int(child.pid) for child in mp.active_children()}


def _wait_children_gone(child_pids, preexisting, timeout=15.0):
    deadline = time.monotonic() + timeout
    while any(psutil.pid_exists(int(pid)) for pid in child_pids):
        if time.monotonic() > deadline:
            raise AssertionError(
                f"child worker pid(s) still alive: {sorted(child_pids)}"
            )
        time.sleep(0.05)
    while True:
        new_children = _child_pids() - preexisting
        if not new_children:
            break
        if time.monotonic() > deadline:
            raise AssertionError(
                f"new child process(es) survived: {sorted(new_children)}"
            )
        time.sleep(0.05)


def _reuse_request(tmp_path, max_bytes=1024 ** 3, reserve_bytes=0,
                   legacy_worker_limit=2, on_status=None):
    """ProjectionReuseRequest over an existing scratch store root."""
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    return zpp.ProjectionReuseRequest(
        root=store, max_bytes=max_bytes, reserve_bytes=reserve_bytes,
        legacy_worker_limit=legacy_worker_limit, on_status=on_status,
    )


def _make_tan_rgb_frames(folder, n=4, h=128, w=160, seed=_SEED):
    """Write real temporary TAN RGB FITS files + descriptors."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(seed + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(
            ((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))
        ):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"rt{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"rt{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def _plan_kwargs(strategy):
    if strategy == "global_graph":
        return {"top_k": 6}
    return {
        "zone_step_px": 1024,
        "zone_pad_px": 256,
        "sky_origin_yx": (0, 0),
    }


def _build_plan(descs, canvas, strategy, budget, *, pair_request=None,
                projection_reuse=None):
    return zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=budget,
        cache_bytes=0,
        _pair_request=pair_request,
        _projection_reuse=projection_reuse,
    )


# ---------------------------------------------------------------------------
# 1. ProjectionReuseRequest dataclass
# ---------------------------------------------------------------------------

def test_projection_reuse_request_validation(tmp_path):
    req = zpp.ProjectionReuseRequest(
        root=tmp_path, max_bytes=1024, reserve_bytes=0,
        legacy_worker_limit=2, on_status=None,
    )
    assert req.root == str(tmp_path)
    assert req.max_bytes == 1024
    assert req.reserve_bytes == 0
    assert req.legacy_worker_limit == 2
    assert req.on_status is None
    # Frozen.
    with pytest.raises(Exception):
        req.max_bytes = 2048  # type: ignore[misc]

    # max_bytes: positive plain int only.
    for bad in (0, -1, True, False, 1.5, "1024", np.int64(0)):
        kwargs = dict(root=tmp_path, max_bytes=1024, reserve_bytes=0,
                      legacy_worker_limit=2)
        kwargs["max_bytes"] = bad
        with pytest.raises((ValueError, TypeError)):
            zpp.ProjectionReuseRequest(**kwargs)
    # np.integer scalars are accepted and converted (plain-int convention).
    assert zpp.ProjectionReuseRequest(
        root=tmp_path, max_bytes=np.int64(4096), reserve_bytes=0,
        legacy_worker_limit=2,
    ).max_bytes == 4096

    # reserve_bytes / legacy_worker_limit: plain int > 0 for legacy, >= 0 for
    # reserve. Use merged kwargs (no duplicate keywords) so validation runs.
    for field, bad in (("reserve_bytes", -1), ("reserve_bytes", True),
                       ("legacy_worker_limit", -1), ("legacy_worker_limit", 0),
                       ("legacy_worker_limit", True),
                       ("legacy_worker_limit", np.int64(5))):
        kwargs = dict(root=tmp_path, max_bytes=1024, reserve_bytes=0,
                      legacy_worker_limit=2)
        kwargs[field] = bad
        with pytest.raises((ValueError, TypeError)):
            zpp.ProjectionReuseRequest(**kwargs)

    # on_status: None or callable only.
    kwargs = dict(root=tmp_path, max_bytes=1024, reserve_bytes=0,
                  legacy_worker_limit=2, on_status=123)
    with pytest.raises(TypeError):
        zpp.ProjectionReuseRequest(**kwargs)
    cb = zpp.ProjectionReuseRequest(
        root=tmp_path, max_bytes=1024, reserve_bytes=0,
        legacy_worker_limit=2, on_status=lambda d: None,
    )
    assert callable(cb.on_status)


# ---------------------------------------------------------------------------
# 2. Refusals happen before any read
# ---------------------------------------------------------------------------

def test_projection_reuse_refusals_before_any_read(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=24, w=28)
    canvas = zg.build_canvas(descs)
    request = ppruntime.PairPoolRequest(2, 2, lambda: 10**13)

    read_calls = []
    orig_read_crop = zpp.FitsWcsPhotometricProvider.read_crop

    def spy_read_crop(self, index, bbox):
        read_calls.append((int(index), tuple(int(v) for v in bbox)))
        return orig_read_crop(self, index, bbox)

    monkeypatch.setattr(zpp.FitsWcsPhotometricProvider, "read_crop", spy_read_crop)

    def custom_decode(frame):
        raise AssertionError("decode must not be called on refusal")

    kwargs = dict(root=tmp_path, max_bytes=1024, reserve_bytes=0,
                  legacy_worker_limit=2)
    reuse = zpp.ProjectionReuseRequest(**kwargs)

    # Non-exact request type.
    with pytest.raises(TypeError, match="ProjectionReuseRequest"):
        _build_plan(descs, canvas, "global_graph", 50_000_000,
                    pair_request=request,
                    projection_reuse="not-a-request")
    assert read_calls == []

    # _pair_request is mandatory with projection reuse.
    with pytest.raises(ValueError, match="_pair_request"):
        _build_plan(descs, canvas, "global_graph", 50_000_000,
                    projection_reuse=reuse)
    assert read_calls == []

    # Custom provider refused.
    class _FakeProvider:
        frame_ids = ("a", "b")
        bboxes = ((0, 4, 0, 4), (0, 4, 0, 4))
        source_shapes_hw = ((4, 4), (4, 4))

        def read_crop(self, index, bbox):
            raise AssertionError("read_crop must not be called on refusal")

    with pytest.raises(ValueError, match="FitsWcsPhotometricProvider"):
        zpp.solve_provider_photometric_plan(
            _FakeProvider(), strategy="global_graph",
            ram_budget_bytes=50_000_000, cache_bytes=0, top_k=6,
            _pair_request=request, _projection_reuse=reuse,
        )
    assert read_calls == []

    # Custom decoder refused (before any read).
    with pytest.raises(ValueError, match="decode_fn"):
        zpp.build_fits_photometric_plan(
            descs, canvas, custom_decode,
            strategy="global_graph", ram_budget_bytes=50_000_000,
            cache_bytes=0, _pair_request=request, _projection_reuse=reuse,
        )
    assert read_calls == []

    # cache_bytes != 0 refused (before any read).
    with pytest.raises(ValueError, match="cache_bytes"):
        zpp.build_fits_photometric_plan(
            descs, canvas, zz._gauge_decode,
            strategy="global_graph", ram_budget_bytes=50_000_000,
            cache_bytes=1, _pair_request=request, _projection_reuse=reuse,
        )
    assert read_calls == []


# ---------------------------------------------------------------------------
# 3. Direct pair request: serial decision, unchanged path
# ---------------------------------------------------------------------------

def test_direct_pair_request_serial_decision_unchanged(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))

    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)

    decisions = []
    request = ppruntime.PairPoolRequest(
        2, 2, LiveProbe([1]), on_decision=decisions.append,
    )
    with _armed(None):
        plan = _build_plan(descs, canvas, "global_graph", budget,
                           pair_request=request)
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason in ("live_budget", "plan_budget")
    # No pool was spawned: serial path only.


# ---------------------------------------------------------------------------
# 4. Cached serial: admitted cache, serial pair pool, cache hits
# ---------------------------------------------------------------------------

def test_cached_serial_plan_matches_direct(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))

    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)
    n_edges = int(
        direct.provenance["solver_diagnostics"]["n_used_edges"]
    )
    assert n_edges >= 2

    probe = LiveProbe([1])
    events = []
    decisions = []
    request = ppruntime.PairPoolRequest(
        2, 2, probe, on_decision=decisions.append,
    )
    with _armed(None):
        plan = _build_plan(
            descs, canvas, "global_graph", budget, pair_request=request,
            projection_reuse=_reuse_request(tmp_path, on_status=events.append),
        )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha
    assert plan_scientific_dict(plan) == plan_scientific_dict(direct)

    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"
    assert probe.calls == 2  # pair admission + cached-weight admission probe

    assert len(events) == 2
    # pair_selection is reported after Step A / staging: direct reads = n,
    # no cache hits yet.
    assert events[0]["phase"] == "pair_selection"
    assert events[0]["cache_ready"] is True
    assert events[0]["fallback_reason"] is None
    assert events[0]["direct_reads"] == n
    assert events[0]["cache_hits"] == 0
    assert events[1]["phase"] == "after_solve"
    assert events[1]["direct_reads"] == n
    assert events[1]["cache_hits"] == 2 * n_edges + n
    assert events[1]["staged_bytes"] == events[1]["required_bytes"] > 0
    assert "path" not in events[0] and "path" not in events[1]


# ---------------------------------------------------------------------------
# 5. Cached admitted: real spawn, at most two live children
# ---------------------------------------------------------------------------

class SpyProjectionPool(pool_mod.OrderedProjectionPairPool):
    instances: list = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        SpyProjectionPool.instances.append(self)

    def run_ordered(self, jobs, consume, *, tick=None):
        captured = []

        def wrapped_consume(result):
            captured.append(result)
            return consume(result)

        count = super().run_ordered(jobs, wrapped_consume, tick=tick)
        SpyProjectionPool.last_captured = captured
        return count


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
@pytest.mark.parametrize("state", ["off", "on"])
def test_cached_admitted_real_spawn_plan_matches_direct(
    tmp_path, monkeypatch, strategy, state,
):
    _require_spawn_resources()
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = {
        fid: factor for fid, factor in zip(frame_ids, _ON_FACTORS_TEMPLATE)
    }
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    factors = None if state == "off" else on_factors

    SpyProjectionPool.instances = []
    SpyProjectionPool.last_captured = []
    captured_events = []
    reuse_instances = []
    store_dirs = []

    orig_provider_exit = prov_mod.ProjectionReuseProvider.__exit__

    def recording_provider_exit(self, exc_type, exc, tb):
        result = orig_provider_exit(self, exc_type, exc, tb)
        reuse_instances.append(self)
        return result

    orig_store_init = store_mod.ProjectionStore.__init__

    def recording_store_init(self, root, *, max_bytes):
        orig_store_init(self, root, max_bytes=max_bytes)
        store_dirs.append(self._temp.name)

    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", SpyProjectionPool)
    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "__exit__", recording_provider_exit,
    )
    monkeypatch.setattr(
        store_mod.ProjectionStore, "__init__", recording_store_init,
    )

    preexisting = _child_pids()
    decisions = []
    request = ppruntime.PairPoolRequest(
        2, 2,
        lambda: int(psutil.virtual_memory().available),
        on_decision=decisions.append,
    )
    with _armed(factors):
        direct = _build_plan(descs, canvas, strategy, budget)
        validate_photometric_plan(direct)
        direct_sha = plan_sha256(direct)
        n_edges = int(
            direct.provenance["solver_diagnostics"]["n_used_edges"]
        )
        assert n_edges >= 2

        plan = _build_plan(
            descs, canvas, strategy, budget, pair_request=request,
            projection_reuse=_reuse_request(
                tmp_path, on_status=captured_events.append,
            ),
        )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha
    assert plan_scientific_dict(plan) == plan_scientific_dict(direct)

    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.reason == "admitted"
    assert 1 <= decision.pool_workers <= 2  # legacy_worker_limit cap

    results = list(SpyProjectionPool.last_captured)
    assert len(results) == n_edges
    parent_pid = os.getpid()
    child_pids = {int(r.pid) for r in results}
    assert all(pid != parent_pid for pid in child_pids)
    assert 1 <= len(child_pids) <= 2  # at most two live children
    _wait_children_gone(child_pids, preexisting)

    assert len(captured_events) == 2
    assert captured_events[0]["phase"] == "pair_selection"
    assert captured_events[0]["cache_ready"] is True
    assert captured_events[0]["fallback_reason"] is None
    assert captured_events[0]["direct_reads"] == n
    assert captured_events[0]["cache_hits"] == 0
    assert captured_events[1]["phase"] == "after_solve"
    assert captured_events[1]["direct_reads"] == n
    assert captured_events[1]["cache_hits"] == 0
    assert captured_events[1]["staged_bytes"] > 0
    assert captured_events[1]["staged_bytes"] == captured_events[1][
        "required_bytes"]
    assert "path" not in captured_events[0]
    assert "path" not in captured_events[1]

    # Serialization round trip: saved plan digests match.
    p_direct = tmp_path / f"plan-{strategy}-{state}-direct.json"
    p_cached = tmp_path / f"plan-{strategy}-{state}-cached.json"
    save_photometric_plan(p_direct, direct)
    save_photometric_plan(p_cached, plan)
    assert plan_sha256(load_photometric_plan(p_direct)) == direct_sha
    assert plan_sha256(load_photometric_plan(p_cached)) == direct_sha

    # Pool closed before the store: reuse exited closed, store temp dir gone.
    assert reuse_instances and reuse_instances[-1].is_closed
    assert store_dirs
    assert not os.path.exists(store_dirs[-1])


# ---------------------------------------------------------------------------
# 6. Both strategies x relative OFF/ON: plan SHA and serialization parity
#    (serial pair pool only)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
@pytest.mark.parametrize("state", ["off", "on"])
def test_cached_parity_both_strategies_relative_off_on(
    tmp_path, strategy, state,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = {
        fid: factor for fid, factor in zip(frame_ids, _ON_FACTORS_TEMPLATE)
    }
    factors = None if state == "off" else on_factors

    with _armed(factors):
        direct = _build_plan(descs, canvas, strategy, budget)
        validate_photometric_plan(direct)
        direct_sha = plan_sha256(direct)
        direct_dict = plan_scientific_dict(direct)
        n_edges = int(
            direct.provenance["solver_diagnostics"]["n_used_edges"]
        )
        assert n_edges >= 2

        events = []
        cached = _build_plan(
            descs, canvas, strategy, budget,
            pair_request=ppruntime.PairPoolRequest(2, 2, LiveProbe([1])),
            projection_reuse=_reuse_request(tmp_path, on_status=events.append),
        )
        validate_photometric_plan(cached)

    assert plan_sha256(cached) == direct_sha
    assert plan_scientific_dict(cached) == direct_dict

    # Serialization round trip: saved plan digests match.
    p_direct = tmp_path / f"plan-{strategy}-{state}-direct.json"
    p_cached = tmp_path / f"plan-{strategy}-{state}-cached.json"
    save_photometric_plan(p_direct, direct)
    save_photometric_plan(p_cached, cached)
    assert plan_sha256(load_photometric_plan(p_direct)) == direct_sha
    assert plan_sha256(load_photometric_plan(p_cached)) == direct_sha

    assert len(events) == 2
    assert events[0]["cache_ready"] is True
    assert events[0]["fallback_reason"] is None
    assert events[1]["direct_reads"] == len(descs)
    assert events[1]["cache_hits"] == 2 * n_edges + len(descs)
    assert events[1]["staged_bytes"] == events[1]["required_bytes"] > 0


# ---------------------------------------------------------------------------
# 7. Low disk max_bytes: admission refused, direct fallback
# ---------------------------------------------------------------------------

def test_low_disk_max_bytes_admission_refused_direct_fallback(tmp_path,
                                                              monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)
    n = len(descs)
    n_edges = int(
        direct.provenance["solver_diagnostics"]["n_used_edges"]
    )

    events = []
    decisions = []
    request = ppruntime.PairPoolRequest(
        2, 2, LiveProbe([1]), on_decision=decisions.append,
    )
    with _armed(None):
        plan = _build_plan(
            descs, canvas, "global_graph", budget, pair_request=request,
            projection_reuse=_reuse_request(tmp_path, max_bytes=1,
                                            on_status=events.append),
        )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0

    assert len(events) == 2
    assert events[0]["phase"] == "pair_selection"
    assert events[0]["cache_ready"] is False
    assert events[0]["fallback_reason"] == "admission_refused"
    # pair_selection after Step A: all frames read direct.
    assert events[0]["direct_reads"] == n
    assert events[0]["cache_hits"] == 0
    assert events[1]["phase"] == "after_solve"
    assert events[1]["direct_reads"] == 2 * n + 2 * n_edges
    assert events[1]["cache_hits"] == 0


# ---------------------------------------------------------------------------
# 8. Failed SECOND stage: stage OSError on index 1, partial bytes,
#    truthful fallback, no leaked path, plan parity, cleanup
# ---------------------------------------------------------------------------

def test_failed_second_stage_direct_fallback(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)
    n = len(descs)
    n_edges = int(
        direct.provenance["solver_diagnostics"]["n_used_edges"]
    )

    stage_calls = []
    orig_stage = store_mod.ProjectionStore.stage

    def boom_stage(self, index, bbox, rgb, valid):
        stage_calls.append(int(index))
        # Fail on the SECOND staged frame (index 1), after the first succeeded.
        if index >= 1:
            raise OSError("STAGE_BOOM_SECOND")
        return orig_stage(self, index, bbox, rgb, valid)

    monkeypatch.setattr(store_mod.ProjectionStore, "stage", boom_stage)

    events = []
    request = ppruntime.PairPoolRequest(2, 2, LiveProbe([1]))
    with _armed(None):
        plan = _build_plan(
            descs, canvas, "global_graph", budget, pair_request=request,
            projection_reuse=_reuse_request(tmp_path, on_status=events.append),
        )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    # Exactly two stage attempts: index 0 succeeded, index 1 failed; no retry.
    assert len(stage_calls) == 2
    assert stage_calls == [0, 1]

    # Partial bytes: frame 0 staged, frame 1 failed.
    assert len(events) == 2
    assert events[0]["phase"] == "pair_selection"
    assert events[0]["cache_ready"] is False
    assert events[0]["fallback_reason"] == "stage_failed"
    # pair_selection after Step A: all frames read direct, partial staging.
    assert events[0]["direct_reads"] == n
    assert events[0]["cache_hits"] == 0
    assert 0 < events[0]["staged_bytes"] < events[0]["required_bytes"]
    assert "path" not in events[0]
    assert events[1]["phase"] == "after_solve"
    assert events[1]["cache_hits"] == 0
    assert events[1]["direct_reads"] == 2 * n + 2 * n_edges
    assert events[1]["fallback_reason"] == "stage_failed"
    assert "path" not in events[1]


# ---------------------------------------------------------------------------
# 9. Callback factor drift rejection
# ---------------------------------------------------------------------------

def test_callback_factor_drift_rejection(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = {
        fid: factor for fid, factor in zip(frame_ids, _ON_FACTORS_TEMPLATE)
    }

    probe = LiveProbe([1])
    decisions = []
    preexisting = _child_pids()

    def on_decision(decision):
        decisions.append(decision)
        # Drift: arm ON factors from inside the announcement callback.
        zz._arm_relative_photometry_factors(on_factors)

    request = ppruntime.PairPoolRequest(2, 1, probe, on_decision=on_decision)
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            _build_plan(descs, canvas, "global_graph", budget,
                        pair_request=request,
                        projection_reuse=_reuse_request(tmp_path),
                    )

    assert probe.calls == 1
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "cpu_limit"
    # No pool spawned: serial refusal before any executor, no children.
    assert _child_pids() == preexisting


def test_callback_drift_after_solve_runtime_error_cleanup(tmp_path,
                                                          monkeypatch):
    """after_solve callback arms factors: drift refused, cleanup, no retry."""
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = {
        fid: factor for fid, factor in zip(frame_ids, _ON_FACTORS_TEMPLATE)
    }

    # Establish n_edges >= 2 via a direct plan so pair_pool_context is reached.
    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    n_edges = int(
        direct.provenance["solver_diagnostics"]["n_used_edges"]
    )
    assert n_edges >= 2

    probe = LiveProbe([10**13])
    decisions = []
    preexisting = _child_pids()
    run_calls = 0

    def on_decision(decision):
        decisions.append(decision)

    def on_status(status):
        nonlocal run_calls
        if status["phase"] == "after_solve":
            run_calls += 1
            # Drift: arm ON factors from inside the after_solve callback.
            zz._arm_relative_photometry_factors(on_factors)

    # Admit the cache (ample live bytes) so pair_selection succeeds, but the
    # after_solve callback drifts factors -> RuntimeError before return.
    request = ppruntime.PairPoolRequest(
        2, 2, probe, on_decision=on_decision,
    )
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            _build_plan(
                descs, canvas, "global_graph", budget,
                pair_request=request,
                projection_reuse=_reuse_request(
                    tmp_path, on_status=on_status,
                ),
            )

    assert probe.calls >= 1
    assert len(decisions) == 1
    assert decisions[0].pool_workers >= 2  # admitted
    assert decisions[0].reason == "admitted"
    assert run_calls == 1  # after_solve callback invoked exactly once
    # Children are reaped by the solver before the callback runs.
    assert _child_pids() == preexisting


# ---------------------------------------------------------------------------
# 10. No retry and cleanup on exception in the pair step
# ---------------------------------------------------------------------------

class FakeAdmittedPool:
    """Non-spawning admitted pool double: run_ordered always raises."""

    instances: list = []
    exit_calls: list = []
    run_calls = 0

    def __init__(self, frame_ids, bboxes, canvas, refs, *,
                 admission_inputs=None):
        from zemosaic.core.zegrid.photometric_cached_pair_admission import (
            plan_cached_pair_admission,
        )
        frame_count = len(frame_ids)
        max_bbox_px = max(
            projection_nbytes(b) // 13 for b in bboxes
        )
        self._admission = plan_cached_pair_admission(
            **admission_inputs, frame_count=frame_count,
            max_bbox_px=max_bbox_px,
        )
        self._workers = self._admission.pool_workers
        FakeAdmittedPool.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        FakeAdmittedPool.exit_calls.append((exc_type, exc))
        return False

    def run_ordered(self, jobs, consume, *, tick=None):
        FakeAdmittedPool.run_calls += 1
        raise RuntimeError("POOL_BODY_BOOM")


def test_no_retry_cleanup_on_exception(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(2 * 1024 ** 3, int(psutil.virtual_memory().available))
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    available = int(psutil.virtual_memory().available)

    FakeAdmittedPool.instances = []
    FakeAdmittedPool.exit_calls = []
    FakeAdmittedPool.run_calls = 0
    reuse_instances = []

    orig_provider_exit = prov_mod.ProjectionReuseProvider.__exit__

    def recording_provider_exit(self, exc_type, exc, tb):
        result = orig_provider_exit(self, exc_type, exc, tb)
        reuse_instances.append(self)
        return result

    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool",
                        FakeAdmittedPool)
    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "__exit__", recording_provider_exit,
    )

    request = ppruntime.PairPoolRequest(2, 2, lambda: available)
    with _armed(None):
        with pytest.raises(RuntimeError, match="POOL_BODY_BOOM"):
            _build_plan(
                descs, canvas, "global_graph", budget,
                pair_request=request,
                projection_reuse=_reuse_request(tmp_path),
            )

    # Exactly one run_ordered attempt: no retry on error.
    assert FakeAdmittedPool.run_calls == 1
    assert len(FakeAdmittedPool.instances) == 1
    admission = FakeAdmittedPool.instances[0]._admission
    assert admission.pool_workers >= 2
    assert admission.reason == "admitted"
    # The pool context exited with the exception, then the store closed.
    assert FakeAdmittedPool.exit_calls[0][0] is RuntimeError
    assert reuse_instances and reuse_instances[-1].is_closed
