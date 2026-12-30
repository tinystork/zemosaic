"""ZM-550-M3d7d — cached parent-side pool over already-staged projection planes.

Covers the frozen M3d7d contract:

* :class:`OrderedProjectionPairPool` (extends :class:`OrderedPairPool`) validates
  nonempty equal lengths, distinct nonempty string ids, refs all
  :class:`ProjectionRef`, matching positions and bboxes, actual absolute distinct
  paths, matching ``projection_nbytes``, integer metadata without bool, rejects
  partial/None before spawn; no disk reads and no initializer call in the
  parent; the child repeats detailed validation.
* ``_worker_bootstrap`` returns ``(init_projection_pair_worker,
  (ids, bboxes, canvas, refs))`` -- no FITS frames, no factors, no arrays in
  the cached initializer.
* Real spawn: two-worker cached pool vs direct FITS baseline, OFF and ON
  non-unit RGB applied once before staging; exact bits of observations, exact
  order and ordinal, two logical reads per pair, decoded/reprojected zero on
  the cached path, no direct fallback (private temp inputs renamed during the
  cached run).
* Bad metadata before spawn, single use, shutdown on failure, truncation fails
  closed, cache remains readable after pool exit (other entry if truncated)
  then removed after owner exit.

Only the DEV seed 20261229 is used. No production runtime is activated.
"""

from __future__ import annotations

import contextlib
import dataclasses
import multiprocessing as mp
import os
import shutil
import struct
import tempfile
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
from zemosaic.core.zegrid import photometric_pair_worker as pw
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_pair_kernel import (
    measure_pair_observation,
)
from zemosaic.core.zegrid.photometric_pair_pool import (
    OrderedPairPool,
    OrderedProjectionPairPool,
)
from zemosaic.core.zegrid.photometric_pair_worker import (
    PairJob,
    PairResult,
    init_projection_pair_worker,
    measure_pair_job,
    pack_pair_job,
)
from zemosaic.core.zegrid.photometric_projection_provider import (
    ProjectionReuseProvider,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    ProjectionStore,
    ProjectionStoreError,
    projection_nbytes,
    read_projection_crop,
)

WORLD_SEED = 20261229


# ---------------------------------------------------------------------------
# Fake executor (deterministic, no processes, no threads)
# ---------------------------------------------------------------------------

_DEFAULT_CHILD_PID = 2_000_000_000


def _default_result(job):
    _n, u, v = job.candidate[0], job.candidate[1], job.candidate[2]
    return PairResult(
        ordinal=job.ordinal,
        u=u,
        v=v,
        pid=_DEFAULT_CHILD_PID,
        observation=(
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            np.array([4.0, 5.0, 6.0], dtype=np.float64),
            0.25,
        ),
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
    monkeypatch.setattr(
        "zemosaic.core.zegrid.photometric_pair_pool.ProcessPoolExecutor",
        FakeExecutor,
    )
    return FakeExecutor


# ---------------------------------------------------------------------------
# Fixtures / helpers (self-contained, real TAN RGB FITS; mirrors the cached
# worker and pair pool test patterns)
# ---------------------------------------------------------------------------

def _make_tan_rgb_frames(folder: Path, *, n: int = 3, h: int = 64, w: int = 72):
    """Write real temporary CHW RGB TAN FITS frames + descriptors."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(WORLD_SEED + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"cpp{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"cpp{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


@contextlib.contextmanager
def _isolated_worker_state():
    """Save/clear/restore the worker globals and the parent armed factors."""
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
    """Parent-side phot_valid planes + provider bboxes (OFF decode)."""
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
    """Exact serial provider+kernel reference measured in an isolated parent."""
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(factors)
        provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
        u_data, u_valid = provider.read_crop(u, bbox)
        v_data, v_valid = provider.read_crop(v, bbox)
        obs = measure_pair_observation(u_data, v_data, common, n_common)
        del u_data, u_valid, v_data, v_valid
    return obs


def _pack_edge(value) -> bytes:
    return struct.pack("<d", float(value))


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
    assert _pack_edge(got_edge) == _pack_edge(exp_edge)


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


def _store_root() -> Path:
    """Dedicated existing temp root per store so stores never collide."""
    return Path(tempfile.mkdtemp(prefix="cached-pair-pool-"))


def _remove_tree(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)


def _make_refs(canvas, bboxes, tmp_path: Path):
    """Build ProjectionRef handles over a temp dir (files need not exist yet)."""
    root = tmp_path / "staging-refs"
    root.mkdir(parents=True, exist_ok=True)
    refs = []
    for i, bbox in enumerate(bboxes):
        refs.append(ProjectionRef(
            path=str(root / f"{i:020d}.proj"),
            index=i,
            bbox=tuple(int(v) for v in bbox),
            nbytes=projection_nbytes(bbox),
        ))
    return refs


def _stage_planes(descs, canvas, factors, root: Path):
    """Stage every frame's full plane via an admitted ProjectionReuseProvider.

    The caller arms the factors before calling so staged planes already carry
    the relative-photometry normalization; the child never receives or applies
    factors. Returns (provider, wrapped, refs); the caller keeps the store
    alive until the pool shuts down and closes it.
    """
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    wrapped = ProjectionReuseProvider(
        provider, root=root, max_bytes=required, reserve_bytes=0
    )
    wrapped.__enter__()
    try:
        assert wrapped.is_admitted
        assert wrapped.fallback_reason is None
        for i, full in enumerate(provider.bboxes):
            data, valid = wrapped.read_crop(i, full)
            assert data.shape == (full[1] - full[0], full[3] - full[2], 3)
            assert valid.shape == (full[1] - full[0], full[3] - full[2])
        assert wrapped.direct_reads == len(provider.bboxes)
        assert wrapped.cache_hits == 0
        refs = wrapped.refs
        assert all(r is not None for r in refs)
        assert all(isinstance(r, ProjectionRef) for r in refs)
        return provider, wrapped, refs
    except BaseException:
        wrapped.close()
        raise


def _build_jobs(descs, canvas, masks, bboxes, ordinals, *, mode):
    """Build one job per intersecting pair, with a mode-specific mask."""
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
                "n_common": n_common,
            })
            if len(out) == len(ordinals):
                return out
    raise AssertionError("test scene must yield enough intersecting pairs")


def _assert_batch(results, batch, serial):
    assert [r.ordinal for r in results] == [e["job"].ordinal for e in batch]
    assert [r.u for r in results] == [e["u"] for e in batch]
    assert [r.v for r in results] == [e["v"] for e in batch]
    assert all(r.reads == 2 for r in results)
    assert all(isinstance(r.pid, int) and r.pid > 0 for r in results)
    for result, entry, expected in zip(results, batch, serial):
        assert isinstance(result, PairResult)
        assert result.u == entry["u"] and result.v == entry["v"]
        _assert_obs_exact(result.observation, expected)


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
# 1. Constructor validation: bad metadata rejected before any spawn
# ---------------------------------------------------------------------------

def test_constructor_rejects_bad_metadata_before_spawn(
    tmp_path, fake_executor,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    ids = [f.frame_id.logical_path for f in descs]
    _, bboxes = _parent_phot_valid(descs, canvas)
    refs = _make_refs(canvas, bboxes, tmp_path / "refs")

    def build(**overrides):
        kw = dict(frame_ids=ids, bboxes=bboxes, canvas=canvas, refs=refs, workers=2)
        kw.update(overrides)
        return OrderedProjectionPairPool(**kw)

    # frame_ids problems.
    with pytest.raises(TypeError, match="sequence"):
        build(frame_ids=None)
    with pytest.raises(ValueError, match="non-empty sequence"):
        build(frame_ids=[])
    with pytest.raises(ValueError, match="non-empty string"):
        build(frame_ids=[ids[0], 123])
    with pytest.raises(ValueError, match="non-empty string"):
        build(frame_ids=["", ids[1]])
    with pytest.raises(ValueError, match="distinct"):
        build(frame_ids=[ids[0], ids[0]])
    # Length mismatch (partial input).
    with pytest.raises(ValueError, match="bboxes length 1 != frame_ids length 2"):
        build(bboxes=bboxes[:1])
    with pytest.raises(ValueError, match="refs length 1 != frame_ids length 2"):
        build(refs=refs[:1])
    # Canvas problems.
    with pytest.raises(ValueError, match="canvas dimensions must be positive"):
        build(canvas=dataclasses.replace(canvas, height=0))
    with pytest.raises(ValueError, match="canvas.width must be an integer"):
        build(canvas=dataclasses.replace(canvas, width=True))
    # Bbox problems.
    bad = list(bboxes); bad[0] = (bboxes[0][0], bboxes[0][0], 0, 5)
    with pytest.raises(ValueError, match="nonempty"):
        build(bboxes=bad)
    bad = list(bboxes); bad[0] = (0.5, bboxes[0][1], bboxes[0][2], bboxes[0][3])
    with pytest.raises(ValueError, match="plain ints"):
        build(bboxes=bad)
    bad = list(bboxes); bad[0] = (canvas.height, canvas.height + 1, 0, 5)
    with pytest.raises(ValueError, match="not contained in canvas"):
        build(bboxes=bad)
    # Ref problems.
    bad = list(refs); bad[0] = "not-a-ref"
    with pytest.raises(TypeError, match="ProjectionRef"):
        build(refs=bad)
    bad = list(refs); bad[0] = dataclasses.replace(refs[0], index=1)
    with pytest.raises(ValueError, match="index .* != position"):
        build(refs=bad)
    bad = list(refs); bad[0] = dataclasses.replace(
        refs[0],
        bbox=(bboxes[0][0], bboxes[0][1], bboxes[0][2], bboxes[0][3] + 1),
    )
    with pytest.raises(ValueError, match="does not match"):
        build(refs=bad)
    bad = list(refs); bad[0] = dataclasses.replace(refs[0], nbytes=refs[0].nbytes + 1)
    with pytest.raises(ValueError, match="projection_nbytes"):
        build(refs=bad)
    bad = list(refs); bad[0] = dataclasses.replace(refs[0], path="relative/path.proj")
    with pytest.raises(ValueError, match="absolute"):
        build(refs=bad)
    bad = list(refs); bad[0] = dataclasses.replace(refs[0], path="")
    with pytest.raises(ValueError, match="non-empty string"):
        build(refs=bad)
    bad = list(refs); bad[1] = dataclasses.replace(refs[1], path=refs[0].path)
    with pytest.raises(ValueError, match="not distinct"):
        build(refs=bad)
    # workers problems.
    with pytest.raises(ValueError):
        build(workers=True)
    with pytest.raises(ValueError):
        build(workers=3)

    # Validation happens before any spawn: no executor was created.
    assert FakeExecutor.instances == []


# ---------------------------------------------------------------------------
# 2. Constructor snapshots tuples and lifecycle state
# ---------------------------------------------------------------------------

def test_constructor_snapshots_tuples_and_lifecycle(tmp_path, fake_executor):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    ids = [f.frame_id.logical_path for f in descs]
    _, bboxes = _parent_phot_valid(descs, canvas)
    refs = _make_refs(canvas, bboxes, tmp_path / "refs")

    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=2)
    assert pool._workers == 2
    assert pool._state == "new"
    assert pool._in_run is False
    assert pool._executor is None
    assert pool._canvas is canvas
    assert pool._ids == tuple(ids)
    assert isinstance(pool._ids, tuple)
    assert pool._bboxes == tuple(tuple(int(v) for v in b) for b in bboxes)
    assert isinstance(pool._bboxes, tuple)
    assert all(isinstance(b, tuple) for b in pool._bboxes)
    assert pool._refs == tuple(refs)
    assert isinstance(pool._refs, tuple)
    assert all(isinstance(r, ProjectionRef) for r in pool._refs)

    with pool:
        assert pool.run_ordered([], lambda _r: None) == 0
    ex = FakeExecutor.instances[0]
    assert ex.initializer is init_projection_pair_worker
    init_ids, init_bboxes, init_canvas, init_refs = ex.initargs
    assert init_ids == tuple(ids)
    assert init_bboxes == pool._bboxes
    assert init_canvas is canvas
    assert init_refs == pool._refs
    assert ex.shutdown_calls == [(True, True)]


# ---------------------------------------------------------------------------
# 3. Bootstrap sends metadata only (no frames, factors, arrays)
# ---------------------------------------------------------------------------

def test_worker_bootstrap_sends_metadata_only(tmp_path, fake_executor):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    ids = [f.frame_id.logical_path for f in descs]
    _, bboxes = _parent_phot_valid(descs, canvas)
    refs = _make_refs(canvas, bboxes, tmp_path / "refs")

    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=1)
    initializer, initargs = pool._worker_bootstrap()
    assert initializer is init_projection_pair_worker
    init_ids, init_bboxes, init_canvas, init_refs = initargs
    assert init_ids == tuple(ids)
    assert init_bboxes == pool._bboxes
    assert init_canvas is canvas
    assert init_refs == pool._refs
    # No FITS frames, no relative factors, no pixel arrays in the initializer.
    assert initargs[0] == tuple(ids)
    assert isinstance(initargs[3], tuple)
    assert all(isinstance(r, ProjectionRef) for r in initargs[3])


# ---------------------------------------------------------------------------
# 4. Real spawn: two-worker cached pool vs direct FITS baseline, OFF and ON
# ---------------------------------------------------------------------------

def test_real_spawn_two_workers_cached_vs_direct_parity_off_on(tmp_path):
    _require_mem_available()
    preexisting_children = _child_pids()
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=3)
    canvas = zg.build_canvas(descs)
    factors = _factors_for(descs)
    fits_paths = [str(f.source_path) for f in descs]
    ids = [f.frame_id.logical_path for f in descs]

    # Parent-side phot_valid masks + bboxes (OFF decode; validity masks do not
    # depend on the relative-photometry factors, so they serve OFF and ON).
    masks, bboxes = _parent_phot_valid(descs, canvas)

    batch1 = _build_jobs(descs, canvas, masks, bboxes, [4, 5, 6], mode=0)
    batch2 = _build_jobs(descs, canvas, masks, bboxes, [20, 21, 22], mode=1)
    assert len(batch1) == 3 and len(batch2) == 3
    jobs1 = [entry["job"] for entry in batch1]
    jobs2 = [entry["job"] for entry in batch2]

    # Serial references: OFF then ON non-unit RGB, applied once per reference.
    serial1_off = [
        _serial_reference(descs, canvas, e["u"], e["v"], e["bbox"], e["common"],
                          e["n_common"], None) for e in batch1
    ]
    serial1_on = [
        _serial_reference(descs, canvas, e["u"], e["v"], e["bbox"], e["common"],
                          e["n_common"], factors) for e in batch1
    ]
    serial2_off = [
        _serial_reference(descs, canvas, e["u"], e["v"], e["bbox"], e["common"],
                          e["n_common"], None) for e in batch2
    ]
    serial2_on = [
        _serial_reference(descs, canvas, e["u"], e["v"], e["bbox"], e["common"],
                          e["n_common"], factors) for e in batch2
    ]
    assert all(obs is not None
               for obs in serial1_off + serial1_on + serial2_off + serial2_on)
    # Non-unit factors really change the observation.
    assert serial1_off[0][0].tobytes() != serial1_on[0][0].tobytes()

    parent_pid = os.getpid()
    direct1_off, direct1_on, direct2_off, direct2_on = [], [], [], []

    def collect(collector):
        def consume(result):
            assert os.getpid() == parent_pid
            collector.append(result)
        return consume

    # Direct FITS baseline: OrderedPairPool decodes FITS in the child.
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(None)
        try:
            pool = OrderedPairPool(descs, canvas, None, workers=2)
            with pool:
                assert pool.run_ordered(iter(jobs1), collect(direct1_off)) == 3
                assert pool.run_ordered(iter(jobs2), collect(direct2_off)) == 3
        finally:
            zz._arm_relative_photometry_factors(None)

    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(factors)
        try:
            pool = OrderedPairPool(descs, canvas, factors, workers=2)
            with pool:
                assert pool.run_ordered(iter(jobs1), collect(direct1_on)) == 3
                assert pool.run_ordered(iter(jobs2), collect(direct2_on)) == 3
        finally:
            zz._arm_relative_photometry_factors(None)

    # Stage projection planes: the parent applies factors ONCE at staging time.
    root_off = _store_root()
    root_on = _store_root()
    wrapped_off = wrapped_on = None
    try:
        with _isolated_worker_state():
            zz._arm_relative_photometry_factors(None)
            try:
                _, wrapped_off, refs_off = _stage_planes(
                    descs, canvas, None, root_off,
                )
            finally:
                zz._arm_relative_photometry_factors(None)
        with _isolated_worker_state():
            zz._arm_relative_photometry_factors(factors)
            try:
                _, wrapped_on, refs_on = _stage_planes(
                    descs, canvas, factors, root_on,
                )
            finally:
                zz._arm_relative_photometry_factors(None)

        assert wrapped_off.is_admitted and wrapped_off.fallback_reason is None
        assert wrapped_on.is_admitted and wrapped_on.fallback_reason is None

        # Prove the cached child has no FITS dependency: drop the private temp
        # inputs for the entire cached run.
        for path in fits_paths:
            os.rename(path, path + ".nomfits")
        try:
            # Cached OFF.
            cached1_off, cached2_off = [], []
            pool = OrderedProjectionPairPool(
                ids, bboxes, canvas, refs_off, workers=2,
            )
            with pool:
                assert pool.run_ordered(iter(jobs1), cached1_off.append) == 3
                assert pool.run_ordered(iter(jobs2), cached2_off.append) == 3
            # Cached ON.
            cached1_on, cached2_on = [], []
            pool = OrderedProjectionPairPool(
                ids, bboxes, canvas, refs_on, workers=2,
            )
            with pool:
                assert pool.run_ordered(iter(jobs1), cached1_on.append) == 3
                assert pool.run_ordered(iter(jobs2), cached2_on.append) == 3
        finally:
            for path in fits_paths:
                os.rename(path + ".nomfits", path)

        # Exact bits: cached vs direct vs serial, order and ordinal preserved.
        cases = (
            ("1 OFF", cached1_off, direct1_off, serial1_off, batch1),
            ("1 ON", cached1_on, direct1_on, serial1_on, batch1),
            ("2 OFF", cached2_off, direct2_off, serial2_off, batch2),
            ("2 ON", cached2_on, direct2_on, serial2_on, batch2),
        )
        for label, cached, direct, serial, batch in cases:
            _assert_batch(cached, batch, serial)
            for cr, dr, expected in zip(cached, direct, serial):
                _assert_obs_exact(cr.observation, expected)
                _assert_obs_exact(dr.observation, expected)
                assert cr.reads == 2 and dr.reads == 2
                # Cached path: zero decodes/reprojects, two logical reads.
                assert cr.decoded == 0 and cr.reprojected == 0
                assert cr.decode_s == 0.0 and cr.reproject_s == 0.0
                # Direct FITS baseline: two decodes/reprojects.
                assert dr.decoded == 2 and dr.reprojected == 2
            # Exact order across batches and at most two worker children.
            child_pids = {r.pid for r in cached}
            assert len(child_pids) <= 2
            assert parent_pid not in child_pids
    finally:
        if wrapped_off is not None:
            wrapped_off.close()
        if wrapped_on is not None:
            wrapped_on.close()
        _remove_tree(root_off)
        _remove_tree(root_on)

    # After owner exit: staged ref paths are removed.
    assert all(not os.path.exists(r.path) for r in refs_off)
    assert all(not os.path.exists(r.path) for r in refs_on)

    # No surviving child worker processes vs the pre-existing snapshot.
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


# ---------------------------------------------------------------------------
# 5. Single use
# ---------------------------------------------------------------------------

def test_single_use_cannot_reenter_after_exit(tmp_path):
    _require_mem_available()
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    ids = [f.frame_id.logical_path for f in descs]
    _, bboxes = _parent_phot_valid(descs, canvas)
    root = _store_root()
    wrapped = None
    try:
        with _isolated_worker_state():
            zz._arm_relative_photometry_factors(None)
            try:
                _, wrapped, refs = _stage_planes(descs, canvas, None, root)
            finally:
                zz._arm_relative_photometry_factors(None)
        pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=1)

        # Not active yet.
        with pytest.raises(RuntimeError, match="not active"):
            pool.run_ordered([], lambda _r: None)

        with pool:
            assert pool.run_ordered([], lambda _r: None) == 0

        # Closed after exit: single-use, cannot run again or re-enter.
        with pytest.raises(RuntimeError, match="not active"):
            pool.run_ordered([], lambda _r: None)
        with pytest.raises(RuntimeError, match="cannot be entered again"):
            pool.__enter__()
    finally:
        if wrapped is not None:
            wrapped.close()
        _remove_tree(root)


# ---------------------------------------------------------------------------
# 6. Child failure shuts down and marks the pool broken
# ---------------------------------------------------------------------------

def test_child_failure_shuts_down_and_marks_broken(tmp_path, fake_executor):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    ids = [f.frame_id.logical_path for f in descs]
    _, bboxes = _parent_phot_valid(descs, canvas)
    refs = _make_refs(canvas, bboxes, tmp_path / "refs")

    pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=2)
    consumed = []

    # A child error (simulated via the deterministic executor) propagates,
    # shuts the executor down once, cancels pending futures and marks the pool
    # broken.
    FakeExecutor.plans = {0: {"waits_needed": 0, "exc": RuntimeError("CHILD_BOOM")}}
    with pytest.raises(RuntimeError, match="CHILD_BOOM"):
        with pool:
            pool.run_ordered([_make_job(0)], consumed.append)
    assert consumed == []
    ex = FakeExecutor.instances[0]
    assert ex.shutdown_calls == [(True, True)]
    assert all(f.cancel_called for f in ex.futures)

    # Broken: cannot run again or re-enter.
    with pytest.raises(RuntimeError, match="not active"):
        pool.run_ordered([_make_job(0)], consumed.append)
    with pytest.raises(RuntimeError, match="cannot be entered again"):
        pool.__enter__()


# ---------------------------------------------------------------------------
# 7. Truncation fails closed; cache readable after pool exit, then removed
# ---------------------------------------------------------------------------

def test_truncation_fails_closed_cache_readable_after_exit_then_removed(tmp_path):
    _require_mem_available()
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    ids = [f.frame_id.logical_path for f in descs]
    masks, bboxes = _parent_phot_valid(descs, canvas)

    entries = _build_jobs(descs, canvas, masks, bboxes, [7], mode=0)
    job = entries[0]["job"]
    u = entries[0]["u"]  # frame read first by the child

    root = _store_root()
    wrapped = None
    try:
        with _isolated_worker_state():
            zz._arm_relative_photometry_factors(None)
            try:
                _, wrapped, refs = _stage_planes(descs, canvas, None, root)
            finally:
                zz._arm_relative_photometry_factors(None)
        assert wrapped.is_admitted

        # No direct fallback: drop the private temp inputs for the cached run.
        fits_paths = [str(f.source_path) for f in descs]
        for path in fits_paths:
            os.rename(path, path + ".nomfits")
        try:
            # Truncate the entry the child reads first (frame u).
            target = refs[u].path
            size = os.path.getsize(target)
            assert size > 2
            os.truncate(target, size - 1)

            pool = OrderedProjectionPairPool(ids, bboxes, canvas, refs, workers=1)
            consumed = []
            with pytest.raises(ValueError, match="size changed"):
                with pool:
                    pool.run_ordered([job], consumed.append)
            assert consumed == []
            # Shutdown on failure: the pool is broken and cannot run again.
            with pytest.raises(RuntimeError, match="not active"):
                pool.run_ordered([job], consumed.append)
        finally:
            for path in fits_paths:
                os.rename(path + ".nomfits", path)

        # The store is still owned by the parent after pool exit: the other
        # entry remains readable while the truncated one fails closed.
        other = 1 - u
        out_rgb, out_valid = read_projection_crop(refs[other], bboxes[other])
        h, w = bboxes[other][1] - bboxes[other][0], bboxes[other][3] - bboxes[other][2]
        assert out_rgb.shape == (h, w, 3) and out_rgb.dtype == np.float32
        assert out_valid.shape == (h, w) and out_valid.dtype == np.bool_
        with pytest.raises(ProjectionStoreError, match="size changed"):
            read_projection_crop(refs[u], bboxes[u])
    finally:
        if wrapped is not None:
            wrapped.close()
        _remove_tree(root)

    # After owner exit: ref paths are removed.
    assert all(not os.path.exists(r.path) for r in refs)
