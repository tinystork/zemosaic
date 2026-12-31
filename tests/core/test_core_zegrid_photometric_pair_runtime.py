"""ZM-550-M3d4b — opt-in FITS provider -> Step-C pair pool runtime tests.

Deterministic unit tests of the internal admission/context policy using pool
and live-probe doubles, plus real temporary TAN RGB FITS parity tests
(``global_graph`` and ``hybrid_two_pass``, factors OFF then ON) driving the real
spawn-2 ``OrderedPairPool`` through the private ``_pair_request`` option.

Nothing here activates the production driver: only the explicit private request
is exercised, and the parent factor state is always restored in ``finally``.
"""

from __future__ import annotations

import contextlib
import copy
import multiprocessing as mp
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import psutil
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_admission as admission_mod
from zemosaic.core.zegrid import photometric_pair_pool as pool_mod
from zemosaic.core.zegrid import photometric_pair_runtime as runtime
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_plan import (
    plan_sha256,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_provider import (
    FitsWcsPhotometricProvider,
    build_fits_photometric_plan,
    solve_provider_photometric_plan,
)

_SEED = 20261229
_RUNTIME_MODULE = "zemosaic.core.zegrid.photometric_pair_runtime"


# ---------------------------------------------------------------------------
# Shared helpers / doubles
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _armed(factors):
    saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    zz._arm_relative_photometry_factors(factors)
    try:
        yield
    finally:
        zz._arm_relative_photometry_factors(saved)


def _fake_frames(n: int = 4):
    return [
        SimpleNamespace(
            frame_id=SimpleNamespace(logical_path=f"f{i}.fits"),
        )
        for i in range(n)
    ]


def _fake_canvas():
    return SimpleNamespace(height=64, width=64)


def _fake_factors(frames):
    out = {}
    for i, f in enumerate(frames):
        a = 1.0 + 0.07 * (i + 1)
        out[f.frame_id.logical_path] = (
            round(a, 4),
            round(0.88 - 0.031 * i, 4),
            round(1.19 + 0.053 * i, 4),
        )
    return out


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


class FakePool:
    """Non-spawning OrderedPairPool double recording lifecycle events."""

    instances: list = []
    events: list = []

    @classmethod
    def reset(cls):
        cls.instances = []
        cls.events = []

    def __init__(self, frames, canvas, relative_factors, *, workers):
        self.frames = frames
        self.canvas = canvas
        self.relative_factors = relative_factors
        self.workers = workers
        self.enter_calls = 0
        self.exit_calls = []
        self.run_calls = 0
        FakePool.instances.append(self)
        FakePool.events.append(("init", workers))

    def __enter__(self):
        self.enter_calls += 1
        FakePool.events.append("enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exit_calls.append((exc_type, exc, tb))
        FakePool.events.append((
            "exit", None if exc_type is None else exc_type.__name__,
        ))
        return False

    def run_ordered(self, jobs, consume, *, tick=None):
        self.run_calls += 1
        FakePool.events.append("run_ordered")
        return 0


@pytest.fixture(autouse=True)
def _reset_doubles():
    FakePool.reset()
    yield
    FakePool.reset()


def _patch_fake_pool(monkeypatch):
    monkeypatch.setattr(pool_mod, "OrderedPairPool", FakePool)
    return FakePool


def _base_context_kwargs(**overrides):
    frames = _fake_frames(4)
    kwargs = dict(
        request=runtime.PairPoolRequest(2, 2, lambda: 10**13),
        frames=frames,
        canvas=_fake_canvas(),
        frame_ids=tuple(f.frame_id.logical_path for f in frames),
        relative_factors=None,
        serial_peak_bytes=64 * 100 + 512 * 100,
        ram_budget_bytes=10**13,
        max_source_px=100,
        max_bbox_px=100,
        frame_count=4,
    )
    kwargs.update(overrides)
    return kwargs


def _make_context(**overrides):
    return runtime._make_pair_pool_context(**_base_context_kwargs(**overrides))


# Tiny TAN RGB FITS helper (unit tests only; real parity uses h=128 w=160).
def _make_tan_rgb_frames(
    folder: Path, *, n: int = 2, h: int = 32, w: int = 40, seed: int = _SEED,
):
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


# ---------------------------------------------------------------------------
# 1. No request: no runtime import, no pool, unchanged serial path
# ---------------------------------------------------------------------------

def test_no_request_imports_no_runtime_and_creates_no_pool(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=24, w=28)
    canvas = zg.build_canvas(descs)

    _patch_fake_pool(monkeypatch)
    import sys
    monkeypatch.delitem(sys.modules, _RUNTIME_MODULE, raising=False)
    try:
        with _armed(None):
            plan = build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy="global_graph",
                ram_budget_bytes=50_000_000,
                cache_bytes=0,
            )
        assert _RUNTIME_MODULE not in sys.modules
    finally:
        # Restore the original module object identity for later tests.
        sys.modules[_RUNTIME_MODULE] = runtime
    validate_photometric_plan(plan)
    assert FakePool.instances == []
    assert FakePool.events == []


# ---------------------------------------------------------------------------
# 2. Explicit-request gates: exact provider/decoder/cache, before any read
# ---------------------------------------------------------------------------

def test_request_refuses_custom_decoder_cache_and_provider(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=24, w=28)
    canvas = zg.build_canvas(descs)
    request = runtime.PairPoolRequest(2, 2, lambda: 10**13)

    called = []

    def custom_decode(frame):
        called.append(1)
        raise AssertionError("decode must not be called on refusal")

    with _armed(None):
        with pytest.raises(ValueError, match="decode_fn"):
            build_fits_photometric_plan(
                descs, canvas, custom_decode,
                strategy="global_graph",
                ram_budget_bytes=50_000_000,
                cache_bytes=0,
                _pair_request=request,
            )
    assert called == []

    # cache_bytes != 0 refused before any read (even with the gauge decoder).
    def boom_read(self, index, bbox):
        raise AssertionError("read_crop must not be called on cache refusal")

    monkeypatch.setattr(FitsWcsPhotometricProvider, "read_crop", boom_read)
    with _armed(None):
        with pytest.raises(ValueError, match="cache_bytes"):
            build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy="global_graph",
                ram_budget_bytes=50_000_000,
                cache_bytes=1,
                _pair_request=request,
            )

    # Non-exact provider type refused before any read.
    class _FakeProvider:
        frame_ids = ("a", "b")
        bboxes = ((0, 4, 0, 4), (0, 4, 0, 4))
        source_shapes_hw = ((4, 4), (4, 4))

        def read_crop(self, index, bbox):
            raise AssertionError("read_crop must not be called")

    with _armed(None):
        with pytest.raises(ValueError, match="FitsWcsPhotometricProvider"):
            solve_provider_photometric_plan(
                _FakeProvider(),
                strategy="global_graph",
                ram_budget_bytes=50_000_000,
                cache_bytes=0,
                top_k=6,
                _pair_request=request,
            )
    assert FakePool.instances == []


def test_request_budget_validation_and_preflight_unchanged(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=24, w=28)
    canvas = zg.build_canvas(descs)
    request = runtime.PairPoolRequest(2, 2, lambda: 10**13)

    with _armed(None):
        with pytest.raises(ValueError):
            build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy="global_graph",
                ram_budget_bytes="bad",
                _pair_request=request,
            )
        with pytest.raises(MemoryError):
            build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy="global_graph",
                ram_budget_bytes=1,
                _pair_request=request,
            )


# ---------------------------------------------------------------------------
# 3. Deterministic admission policy via doubles
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_probe", [
    None,
    123,
    lambda: True,
    lambda: False,
    lambda: 2.5,
    lambda: np.float64(1.0),
    lambda: "100",
    lambda: 0,
    lambda: -1,
    lambda: np.int64(0),
    lambda: (_ for _ in ()).throw(RuntimeError("PROBE_FAIL")),
])
def test_invalid_live_probe_is_memory_error_before_pool(
    bad_probe, monkeypatch,
):
    _patch_fake_pool(monkeypatch)
    admission_calls = []
    real_plan = admission_mod.plan_pair_admission

    def spy_plan(**kwargs):
        admission_calls.append(kwargs)
        return real_plan(**kwargs)

    monkeypatch.setattr(admission_mod, "plan_pair_admission", spy_plan)
    request = runtime.PairPoolRequest(2, 2, bad_probe)
    with _armed(None):
        with pytest.raises(MemoryError):
            with _make_context(request=request)(2):
                pass
    assert admission_calls == []
    assert FakePool.instances == []


def test_invalid_request_integer_fields_refused_before_pool(monkeypatch):
    _patch_fake_pool(monkeypatch)
    for bad_req in (
        runtime.PairPoolRequest(True, 2, lambda: 10**13),
        runtime.PairPoolRequest(2, -1, lambda: 10**13),
        runtime.PairPoolRequest(1.5, 2, lambda: 10**13),
    ):
        with _armed(None):
            with pytest.raises(ValueError):
                with _make_context(request=bad_req)(2):
                    pass
    assert FakePool.instances == []


def test_cpu_and_worker_limits_announce_serial_without_pool(monkeypatch):
    _patch_fake_pool(monkeypatch)
    for (rw, cpu, reason) in (
        (2, 1, "cpu_limit"),
        (1, 2, "worker_limit"),
        (0, 0, "worker_limit"),
    ):
        FakePool.reset()
        decisions = []
        request = runtime.PairPoolRequest(
            rw, cpu, lambda: 10**13, on_decision=decisions.append,
        )
        with _armed(None):
            with _make_context(request=request)(4) as yielded:
                assert yielded is None
        assert FakePool.instances == []
        assert len(decisions) == 1
        assert decisions[0].pool_workers == 0
        assert decisions[0].reason == reason


def test_daemon_parent_announces_serial_daemon_without_pool(monkeypatch):
    _patch_fake_pool(monkeypatch)
    monkeypatch.setattr(
        runtime.multiprocessing,
        "current_process",
        lambda: SimpleNamespace(daemon=True),
    )
    decisions = []
    request = runtime.PairPoolRequest(
        2, 2, lambda: 10**13, on_decision=decisions.append,
    )
    with _armed(None):
        with _make_context(request=request)(4) as yielded:
            assert yielded is None
    assert FakePool.instances == []
    assert [d.reason for d in decisions] == ["daemon"]


def test_low_ram_first_probe_serial_no_pool(monkeypatch):
    _patch_fake_pool(monkeypatch)
    decisions = []
    probe = LiveProbe([1])
    request = runtime.PairPoolRequest(
        2, 2, probe, on_decision=decisions.append,
    )
    with _armed(None):
        with _make_context(request=request)(4) as yielded:
            assert yielded is None
    assert probe.calls == 1
    assert FakePool.instances == []
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"


def test_second_probe_low_closes_pool_before_serial_without_submit(monkeypatch):
    _patch_fake_pool(monkeypatch)
    decisions = []
    probe = LiveProbe([10**13, 1])
    request = runtime.PairPoolRequest(
        2, 2, probe, on_decision=decisions.append,
    )
    with _armed(None):
        with _make_context(request=request)(4) as yielded:
            FakePool.events.append("body")
            assert yielded is None
    assert probe.calls == 2
    assert len(FakePool.instances) == 1
    pool = FakePool.instances[0]
    assert pool.workers == 2
    assert pool.enter_calls == 1
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is None
    assert pool.run_calls == 0
    # Context was closed strictly before the serial body ran.
    assert FakePool.events == [
        ("init", 2), "enter", ("exit", None), "body",
    ]
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"
    assert decisions[0].live_available_bytes == 1


def test_admitted_announces_single_decision_and_exact_terms(monkeypatch):
    _patch_fake_pool(monkeypatch)
    calls = []
    real_plan = admission_mod.plan_pair_admission

    def spy_plan(**kwargs):
        calls.append(dict(kwargs))
        return real_plan(**kwargs)

    monkeypatch.setattr(admission_mod, "plan_pair_admission", spy_plan)
    decisions = []
    request = runtime.PairPoolRequest(
        2, 2, lambda: 10**13, on_decision=decisions.append,
    )
    with _armed(None):
        with _make_context(request=request)(7) as yielded:
            FakePool.events.append("body")
            assert isinstance(yielded, FakePool)
    assert len(calls) == 2  # initial + pre-yield recheck
    for call in calls:
        assert call["serial_peak_bytes"] == 64 * 100 + 512 * 100
        assert call["max_source_px"] == 100
        assert call["max_bbox_px"] == 100
        assert call["frame_count"] == 4
        assert call["ram_budget_bytes"] == 10**13
        assert call["cpu_slots"] == 2
        assert call["requested_workers"] == 2
        assert call["pair_count"] == 7
        assert call["parent_daemon"] is False
        assert call["live_available_bytes"] == 10**13
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 2
    assert decisions[0].reason == "admitted"
    pool = FakePool.instances[0]
    assert pool.workers == 2
    assert pool.enter_calls == 1
    assert pool.exit_calls[0][0] is None
    assert pool.run_calls == 0
    assert FakePool.events == [
        ("init", 2), "enter", "body", ("exit", None),
    ]


def test_second_probe_error_is_memory_error_closes_pool_no_fallback(monkeypatch):
    _patch_fake_pool(monkeypatch)
    decisions = []
    probe = LiveProbe([10**13, RuntimeError("PROBE_FAIL")])
    request = runtime.PairPoolRequest(
        2, 2, probe, on_decision=decisions.append,
    )
    with _armed(None):
        with pytest.raises(MemoryError) as excinfo:
            with _make_context(request=request)(4):
                raise AssertionError("body must not be reached")
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert len(FakePool.instances) == 1
    pool = FakePool.instances[0]
    assert pool.enter_calls == 1
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is MemoryError
    assert pool.run_calls == 0
    assert decisions == []


def test_on_decision_error_propagates_closes_pool_no_fallback(monkeypatch):
    _patch_fake_pool(monkeypatch)

    def bad_decision(_decision):
        raise KeyError("DECISION_BOOM")

    request = runtime.PairPoolRequest(2, 2, lambda: 10**13, bad_decision)
    with _armed(None):
        with pytest.raises(KeyError, match="DECISION_BOOM"):
            with _make_context(request=request)(4):
                raise AssertionError("body must not be reached")
    pool = FakePool.instances[0]
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is KeyError
    assert pool.run_calls == 0


def test_error_in_body_propagates_once_and_closes(monkeypatch):
    _patch_fake_pool(monkeypatch)
    decisions = []
    probe = LiveProbe([10**13])
    request = runtime.PairPoolRequest(
        2, 2, probe, on_decision=decisions.append,
    )
    sentinel = ValueError("STEP_C_BOOM")
    with _armed(None):
        with pytest.raises(ValueError) as excinfo:
            with _make_context(request=request)(4) as yielded:
                assert isinstance(yielded, FakePool)
                raise sentinel
    assert excinfo.value is sentinel
    assert len(FakePool.instances) == 1
    pool = FakePool.instances[0]
    assert pool.enter_calls == 1
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is ValueError
    assert pool.exit_calls[0][1] is sentinel
    assert probe.calls == 2
    assert len(decisions) == 1
    assert pool.run_calls == 0


# ---------------------------------------------------------------------------
# 4. Relative-photometry factor snapshot / drift rejection
# ---------------------------------------------------------------------------

def test_snapshot_factors_off_complete_and_only_used_ids():
    frames = _fake_frames(4)
    ids = [f.frame_id.logical_path for f in frames]

    with _armed(None):
        assert runtime._snapshot_parent_factors(frames) is None

    factors = _fake_factors(frames)
    with_extra = {**factors, "excluded.fits": (2.0, 2.0, 2.0)}
    with _armed(with_extra):
        snap = runtime._snapshot_parent_factors(frames)
        assert snap == factors
        assert set(snap) == set(ids)
        assert "excluded.fits" not in snap
        # Changing an excluded key does not affect descriptor identity checks.
        zz._arm_relative_photometry_factors(
            {**with_extra, "excluded.fits": (3.0, 1.0, 1.0)}
        )
        runtime._verify_parent_factors(frames, snap)

    # Missing one used descriptor is refused (incomplete coverage).
    partial = {ids[0]: (1.1, 1.0, 1.0)}
    with _armed(partial):
        with pytest.raises(ValueError, match="missing"):
            runtime._snapshot_parent_factors(frames)

    for bad in (
        (float("nan"), 1.0, 1.0),
        (1.0, float("inf"), 1.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 1.0),
        (True, 1.0, 1.0),
        (1.0, 1.0),
    ):
        with _armed(None):
            # Bypass the public arm helper's float coercion to exercise the
            # snapshot validator directly on raw invalid entries.
            zz._RELATIVE_PHOTOMETRY_FACTORS = {ids[0]: bad}
            with pytest.raises((ValueError, TypeError)):
                runtime._snapshot_parent_factors(frames[:1])


def test_factor_change_before_entry_rejected_closes_pool(monkeypatch):
    _patch_fake_pool(monkeypatch)
    frames = _fake_frames(4)
    factors_a = _fake_factors(frames)
    factors_b = {
        fid: (v[1], v[2], v[0]) for fid, v in factors_a.items()
    }
    assert factors_a != factors_b
    decisions = []
    request = runtime.PairPoolRequest(
        2, 2, lambda: 10**13, on_decision=decisions.append,
    )
    with _armed(factors_a):
        snap = runtime._snapshot_parent_factors(frames)
        zz._arm_relative_photometry_factors(factors_b)
        with pytest.raises(RuntimeError, match="factors changed"):
            with _make_context(
                request=request,
                frames=frames,
                frame_ids=tuple(f.frame_id.logical_path for f in frames),
                relative_factors=snap,
            )(4):
                raise AssertionError("body must not be reached")
    assert len(decisions) == 1
    pool = FakePool.instances[0]
    assert pool.enter_calls == 1
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is RuntimeError
    assert pool.run_calls == 0


def test_factor_change_in_decision_callback_rejected_after_callback(monkeypatch):
    _patch_fake_pool(monkeypatch)
    frames = _fake_frames(4)
    factors_a = _fake_factors(frames)
    factors_b = {
        fid: (v[0] + 0.01, v[1], v[2]) for fid, v in factors_a.items()
    }
    decisions = []

    def on_decision(decision):
        decisions.append(decision)
        zz._arm_relative_photometry_factors(factors_b)

    request = runtime.PairPoolRequest(
        2, 2, lambda: 10**13, on_decision=on_decision,
    )
    with _armed(factors_a):
        snap = runtime._snapshot_parent_factors(frames)
        with pytest.raises(RuntimeError, match="factors changed"):
            with _make_context(
                request=request,
                frames=frames,
                frame_ids=tuple(f.frame_id.logical_path for f in frames),
                relative_factors=snap,
            )(4):
                raise AssertionError("body must not be reached")
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 2
    pool = FakePool.instances[0]
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is RuntimeError
    assert pool.run_calls == 0


def test_provider_pre_dispatch_factor_drift_refused_before_any_read(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=24, w=28)
    canvas = zg.build_canvas(descs)
    frames = tuple(descs)
    factors_a = {
        f.frame_id.logical_path: (1.11 + 0.02 * i, 0.9, 1.2)
        for i, f in enumerate(frames)
    }
    factors_b = {
        fid: (v[0] + 0.05, v[1], v[2]) for fid, v in factors_a.items()
    }
    real_snapshot = runtime._snapshot_parent_factors

    def snapshot_then_drift(used_frames):
        out = real_snapshot(used_frames)
        zz._arm_relative_photometry_factors(factors_b)
        return out

    monkeypatch.setattr(
        runtime, "_snapshot_parent_factors", snapshot_then_drift,
    )

    def boom_read(self, index, bbox):
        raise AssertionError("read_crop must not be called on factor drift")

    monkeypatch.setattr(FitsWcsPhotometricProvider, "read_crop", boom_read)
    _patch_fake_pool(monkeypatch)
    request = runtime.PairPoolRequest(2, 2, lambda: 10**13)

    with _armed(factors_a):
        with pytest.raises(RuntimeError, match="factors changed"):
            build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy="global_graph",
                ram_budget_bytes=50_000_000,
                cache_bytes=0,
                _pair_request=request,
            )
    assert FakePool.instances == []


# ---------------------------------------------------------------------------
# 5. Real spawn parity on temporary TAN RGB FITS (h=128 w=160 n=4)
# ---------------------------------------------------------------------------

_ON_FACTORS_TEMPLATE = (
    (1.11, 0.87, 1.23),
    (0.93, 1.17, 0.81),
    (1.29, 0.91, 1.07),
    (0.84, 1.09, 1.31),
)


def _require_real_spawn_resources():
    available = int(psutil.virtual_memory().available)
    limit = int(1.25 * 1024 ** 3)
    if available < limit:
        raise RuntimeError(
            f"BLOCKED: MemAvailable {available} bytes < {limit} bytes; "
            "refusing real 2-worker spawn test"
        )
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count() or 1
    if affinity < 2:
        raise RuntimeError(
            f"BLOCKED: CPU affinity {affinity} < 2; refusing real 2-worker "
            "spawn test"
        )
    return available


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


def test_real_spawn_both_strategies_off_on_parity(tmp_path, monkeypatch):
    available = _require_real_spawn_resources()
    budget = min(2 * 1024 ** 3, available)
    preexisting_children = _child_pids()

    descs = _make_tan_rgb_frames(
        tmp_path / "fits", n=4, h=128, w=160, seed=_SEED,
    )
    canvas = zg.build_canvas(descs)
    frame_ids = [f.frame_id.logical_path for f in descs]
    on_factors = {
        fid: factor
        for fid, factor in zip(frame_ids, _ON_FACTORS_TEMPLATE)
    }
    assert len(set(on_factors.values())) == 4
    assert all(
        any(abs(component - 1.0) > 1e-9 for component in factor)
        for factor in on_factors.values()
    )

    provider_view = FitsWcsPhotometricProvider(
        descs, canvas, zz._gauge_decode,
    )
    bboxes = [tuple(int(v) for v in b) for b in provider_view.bboxes]
    source_shapes = [
        (int(f.shape_hw[0]), int(f.shape_hw[1])) for f in descs
    ]

    parent_reads = []
    orig_read_crop = FitsWcsPhotometricProvider.read_crop

    def spy_parent_read(self, index, bbox):
        parent_reads.append((
            os.getpid(), int(index), tuple(int(v) for v in bbox),
        ))
        return orig_read_crop(self, index, bbox)

    monkeypatch.setattr(FitsWcsPhotometricProvider, "read_crop", spy_parent_read)

    captured_results = []
    orig_run_ordered = pool_mod.OrderedPairPool.run_ordered

    def spy_run_ordered(self, jobs, consume, *, tick=None):
        def wrapped_consume(result):
            captured_results.append(result)
            return consume(result)

        return orig_run_ordered(self, jobs, wrapped_consume, tick=tick)

    monkeypatch.setattr(
        pool_mod.OrderedPairPool, "run_ordered", spy_run_ordered,
    )

    saved_factors = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    try:
        for strategy in ("global_graph", "hybrid_two_pass"):
            if strategy == "global_graph":
                strategy_kwargs = {"top_k": 6}
            else:
                strategy_kwargs = {
                    "zone_step_px": 1024,
                    "zone_pad_px": 256,
                    "sky_origin_yx": (0, 0),
                    "sky_shape_hw": (canvas.height, canvas.width),
                }
            expected_estimate = zpp.estimate_serial_budget(
                bboxes, source_shapes, 0,
                strategy=strategy, solver_kwargs=strategy_kwargs,
            ).total_bytes

            for state in ("off", "on"):
                factors = None if state == "off" else on_factors
                zz._arm_relative_photometry_factors(factors)
                assert zz._RELATIVE_PHOTOMETRY_FACTORS == (
                    None if factors is None else {
                        k: list(v) for k, v in factors.items()
                    }
                )

                parent_reads.clear()
                captured_results.clear()
                serial_plan = build_fits_photometric_plan(
                    descs, canvas, zz._gauge_decode,
                    strategy=strategy,
                    ram_budget_bytes=budget,
                    cache_bytes=0,
                )
                validate_photometric_plan(serial_plan)
                serial_sha = plan_sha256(serial_plan)
                assert captured_results == []
                n_edges = int(
                    serial_plan.provenance["solver_diagnostics"]["n_used_edges"]
                )
                assert n_edges >= 2

                parent_reads.clear()
                captured_results.clear()
                decisions = []
                events = []
                request = runtime.PairPoolRequest(
                    2, 2,
                    lambda: int(psutil.virtual_memory().available),
                    on_decision=decisions.append,
                )
                factors_before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
                parallel_plan = build_fits_photometric_plan(
                    descs, canvas, zz._gauge_decode,
                    strategy=strategy,
                    ram_budget_bytes=budget,
                    cache_bytes=0,
                    pass1_progress=lambda *a: events.append(a),
                    _pair_request=request,
                )
                validate_photometric_plan(parallel_plan)
                assert plan_sha256(parallel_plan) == serial_sha
                assert zz._RELATIVE_PHOTOMETRY_FACTORS == factors_before

                assert len(decisions) == 1
                decision = decisions[0]
                if decision.pool_workers != 2 or decision.reason != "admitted":
                    raise RuntimeError(
                        "BLOCKED: pair pool was not admitted under the required "
                        f"real conditions: {decision!r}"
                    )
                assert decision.ram_budget_bytes == budget
                assert decision.serial_peak_bytes == expected_estimate

                results = list(captured_results)
                assert len(results) == n_edges
                parent_pid = os.getpid()
                child_pids = set()
                for result in results:
                    assert result.reads == 2
                    assert result.decoded == 2
                    assert result.reprojected == 2
                    assert isinstance(result.pid, int) and result.pid > 0
                    assert result.pid != parent_pid
                    child_pids.add(result.pid)
                assert 1 <= len(child_pids) <= 2
                # Never force both PIDs to split the work.

                # Parent did Step A (one full-bbox read per pose) then the
                # canonical weight pass re-read every eligible pose on its
                # full bbox (measure_historical_weight_pass, ascending order).
                # Verified for this fixture: all 4 poses eligible in both
                # modes and both strategies; no Step-C read in the parent,
                # zero reads beyond support + weights.
                assert parent_reads == [
                    (parent_pid, i, bboxes[i]) for i in range(len(descs))
                ] + [
                    (parent_pid, i, bboxes[i]) for i in range(len(descs))
                ]

                # Parallel progress label and child-summed counters.
                pair_events = [
                    e for e in events
                    if len(e) >= 2 and e[1] == "gauge:pass1:pairs"
                ]
                starts = [e for e in pair_events if e[0] == "start"]
                ends = [e for e in pair_events if e[0] == "end"]
                assert len(starts) == 1 and len(ends) == 1
                assert starts[0][2] == 0 and starts[0][3] == n_edges
                assert "parallel" in str(starts[0][4])
                end_detail = str(ends[0][4])
                assert "kept=" in end_detail and "rejected=" in end_detail
                assert "(children_sum)" in end_detail
                assert ends[0][2] == n_edges and ends[0][3] == n_edges

                _wait_children_gone(child_pids, preexisting_children)
    finally:
        zz._arm_relative_photometry_factors(saved_factors)


# ---------------------------------------------------------------------------
# 6. REWORK-1 regressions
# ---------------------------------------------------------------------------

def test_snapshot_active_map_without_any_matching_key_is_not_off():
    frames = _fake_frames(3)
    ids = [f.frame_id.logical_path for f in frames]

    with _armed({"other": (1.0, 1.0, 1.0)}):
        # Active table without ANY common descriptor key is not OFF; complete
        # coverage is still mandatory.
        with pytest.raises(ValueError, match="missing"):
            runtime._snapshot_parent_factors(frames)

    # Empty / absent / None retain the real OFF semantics.
    with _armed({}):
        assert runtime._snapshot_parent_factors(frames) is None
    with _armed({ids[0]: (1.1, 1.0, 1.0)}):
        with pytest.raises(ValueError, match="missing"):
            runtime._snapshot_parent_factors(frames)


def test_provider_rejects_active_map_without_common_key_before_read(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=24, w=28)
    canvas = zg.build_canvas(descs)

    def boom_read(self, index, bbox):
        raise AssertionError("read_crop must not be called")

    monkeypatch.setattr(FitsWcsPhotometricProvider, "read_crop", boom_read)
    request = runtime.PairPoolRequest(2, 2, lambda: 10**13)
    with _armed({"other": (1.0, 1.0, 1.0)}):
        with pytest.raises(ValueError, match="missing"):
            build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy="global_graph",
                ram_budget_bytes=50_000_000,
                cache_bytes=0,
                _pair_request=request,
            )


def test_callback_drift_after_first_serial_refusal_raises_before_yield(
    monkeypatch,
):
    _patch_fake_pool(monkeypatch)
    frames = _fake_frames(4)
    on_factors = _fake_factors(frames)
    decisions = []

    def on_decision(decision):
        decisions.append(decision)
        zz._arm_relative_photometry_factors(on_factors)

    probe = LiveProbe([1])
    request = runtime.PairPoolRequest(
        2, 2, probe, on_decision=on_decision,
    )
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            with _make_context(request=request)(4) as yielded:
                raise AssertionError(
                    f"serial yield must not be reached (got {yielded!r})"
                )
    assert probe.calls == 1
    assert FakePool.instances == []
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"


def test_callback_drift_after_second_serial_refusal_raises_and_pool_closed(
    monkeypatch,
):
    _patch_fake_pool(monkeypatch)
    frames = _fake_frames(4)
    on_factors = _fake_factors(frames)
    decisions = []

    def on_decision(decision):
        decisions.append(decision)
        zz._arm_relative_photometry_factors(on_factors)

    probe = LiveProbe([10**13, 1])
    request = runtime.PairPoolRequest(
        2, 2, probe, on_decision=on_decision,
    )
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            with _make_context(request=request)(4) as yielded:
                raise AssertionError(
                    f"serial yield must not be reached (got {yielded!r})"
                )
    assert probe.calls == 2
    assert len(FakePool.instances) == 1
    pool = FakePool.instances[0]
    assert pool.enter_calls == 1
    assert len(pool.exit_calls) == 1
    assert pool.exit_calls[0][0] is None
    assert pool.run_calls == 0
    assert FakePool.events == [("init", 2), "enter", ("exit", None)]
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_integration_off_to_on_callback_drift_and_stable_serial_sha(
    strategy, tmp_path, monkeypatch,
):
    _require_real_spawn_resources()
    available = int(psutil.virtual_memory().available)
    budget = min(2 * 1024 ** 3, available)

    descs = _make_tan_rgb_frames(
        tmp_path / "fits", n=4, h=128, w=160, seed=_SEED,
    )
    canvas = zg.build_canvas(descs)
    frame_ids = [f.frame_id.logical_path for f in descs]
    on_factors = {
        fid: factor
        for fid, factor in zip(frame_ids, _ON_FACTORS_TEMPLATE)
    }
    provider_view = FitsWcsPhotometricProvider(
        descs, canvas, zz._gauge_decode,
    )
    bboxes = [tuple(int(v) for v in b) for b in provider_view.bboxes]

    parent_reads = []
    orig_read_crop = FitsWcsPhotometricProvider.read_crop

    def spy_parent_read(self, index, bbox):
        parent_reads.append((
            os.getpid(), int(index), tuple(int(v) for v in bbox),
        ))
        return orig_read_crop(self, index, bbox)

    monkeypatch.setattr(FitsWcsPhotometricProvider, "read_crop", spy_parent_read)
    saved_factors = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    try:
        parent_pid = os.getpid()

        # Drift: parent starts OFF; the serial-refusal callback arms ON.
        with _armed(None):
            parent_reads.clear()
            drift_decisions = []
            drift_request = runtime.PairPoolRequest(
                2, 1,
                lambda: budget,
                on_decision=lambda d: (
                    drift_decisions.append(d),
                    zz._arm_relative_photometry_factors(on_factors),
                ),
            )
            with pytest.raises(RuntimeError, match="factors changed"):
                build_fits_photometric_plan(
                    descs, canvas, zz._gauge_decode,
                    strategy=strategy,
                    ram_budget_bytes=budget,
                    cache_bytes=0,
                    _pair_request=drift_request,
                )
            # Only Step A parent reads happened: no Step-C read.
            assert parent_reads == [
                (parent_pid, i, bboxes[i]) for i in range(len(descs))
            ]
            assert len(drift_decisions) == 1
            assert drift_decisions[0].pool_workers == 0
            assert drift_decisions[0].reason == "cpu_limit"

        # Stable: ON factors unchanged through the callback; serial path SHA
        # equals the no-request serial plan bit for bit.
        with _armed(on_factors):
            serial_plan = build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy=strategy,
                ram_budget_bytes=budget,
                cache_bytes=0,
            )
            serial_sha = plan_sha256(serial_plan)
            stable_decisions = []
            stable_request = runtime.PairPoolRequest(
                2, 1,
                lambda: budget,
                on_decision=stable_decisions.append,
            )
            stable_plan = build_fits_photometric_plan(
                descs, canvas, zz._gauge_decode,
                strategy=strategy,
                ram_budget_bytes=budget,
                cache_bytes=0,
                _pair_request=stable_request,
            )
            validate_photometric_plan(stable_plan)
            assert plan_sha256(stable_plan) == serial_sha
            assert len(stable_decisions) == 1
            assert stable_decisions[0].pool_workers == 0
            assert stable_decisions[0].reason == "cpu_limit"
            assert zz._RELATIVE_PHOTOMETRY_FACTORS == {
                k: list(v) for k, v in on_factors.items()
            }
    finally:
        zz._arm_relative_photometry_factors(saved_factors)
