"""ZM-550-M3d4c — driver wiring tests for the opt-in Step-C pair pool.

Covers the LOCAL ZeGrid driver wiring only: the CPU-affinity helper, the single
Pass-1 pair-execution decision summary (GUI callback + zegrid_run.log), serial
and refusal paths driven through the real engine with non-spawning doubles, and
a real-spawn witness comparing workers=1 (serial) versus workers=2 (admitted)
for both opt-in strategies (same plan SHA, bit-exact science/coverage pixels).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import photometric_pair_pool as pool_mod
from zemosaic.core.zegrid import photometric_pair_runtime as runtime_mod
from zemosaic.core.zegrid import photometric_provider as zpp


MIB = 2 ** 20
_AVAILABLE_BYTES = 4 * 2 ** 30
_SUMMARY_PREFIX = "ZeGrid: Pass-1 pair execution"
_SUMMARY_KEYS = (
    "mode",
    "workers",
    "reason",
    "requested_workers",
    "cpu_slots",
    "parallel_peak_bytes",
    "ram_budget_bytes",
    "parallel_extra_bytes",
    "live_available_bytes",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_tan_rgb_corpus(folder: Path, *, n: int = 4, h: int = 384,
                         w: int = 384, seed: int = 20261228) -> Path:
    """Write real CHW RGB FITS TAN frames with spatial RGB noise/gradients."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale = 0.001
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [
            12.0 + (i % 2) * 0.4 * w * scale,
            34.0 - (i // 2) * 0.4 * h * scale,
        ]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
        wcs.array_shape = (h, w)
        base = np.empty((3, h, w), dtype=np.float32)
        for c, (basev, nx, ny, sig) in enumerate(
            ((1000.0, 0.05, 0.02, 5.0),
             (1500.0, 0.03, 0.04, 7.0),
             (2000.0, -0.02, 0.05, 9.0))
        ):
            spatial = 8.0 * np.sin(xx / 23.0 + i) + 6.0 * np.cos(yy / 31.0 - c)
            base[c] = (
                basev + 15.0 * (i + 1) + nx * xx + ny * yy + spatial
                + rng.normal(0.0, sig, size=(h, w))
            )
        hdu = fits.PrimaryHDU(base)
        hdu.header.update(wcs.to_header(relax=True))
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(folder / f"frame_{i:04d}.fits", overwrite=True)
    return folder


def _zconfig(layout: str, strategy: str, **extra) -> SimpleNamespace:
    values = dict(
        zegrid_layout=layout,
        zegrid_cell_gauge_mode="global",
        zegrid_photometric_strategy=strategy,
        zegrid_sip_mode="keep",
        temporary_work_dir="",
        zegrid_scheduler_mode="legacy",
    )
    values.update(extra)
    return SimpleNamespace(**values)


def _run(inp: Path, out: Path, zconfig, *, logs=None, workers: int = 1):
    callback = None
    if logs is not None:
        def callback(*args, **kwargs):  # noqa: ANN001
            logs.append(str(args[0]) if args else "")
    zz.run_zegrid_mode(
        str(inp),
        str(out),
        progress_callback=callback,
        zconfig=zconfig,
        use_gpu=False,
        workers=workers,
        zegrid_halo_px=16,
        zegrid_halo_px_user_selected=True,
        stack_norm_method="sky_mean",
    )


def _manifest(out: Path) -> dict:
    import json

    return json.loads(
        (out / "zegrid_manifest.json").read_text(encoding="utf-8")
    )


def _summary_lines(lines):
    extracted = []
    for line in lines:
        idx = line.find(_SUMMARY_PREFIX)
        if idx >= 0:
            extracted.append(line[idx:])
    return extracted


def _parse_summary(line: str) -> dict:
    values = dict(re.findall(r"(\w+)=([^\s]+)", line))
    for key in _SUMMARY_KEYS:
        assert key in values, f"missing {key}= in summary line: {line!r}"
    return values


def _log_lines(out: Path):
    path = out / "zegrid_run.log"
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


class _ForbiddenPool:
    def __init__(self, *args, **kwargs):
        raise AssertionError(
            "OrderedPairPool must not be instantiated on this refusal path"
        )


class _FakePool:
    instances: list = []
    events: list = []

    @classmethod
    def reset(cls):
        cls.instances = []
        cls.events = []

    def __init__(self, frames, canvas, relative_factors, *, workers):
        self.workers = workers
        self.run_calls = 0
        _FakePool.instances.append(self)
        _FakePool.events.append(("init", workers))

    def __enter__(self):
        _FakePool.events.append("enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        _FakePool.events.append((
            "exit", None if exc_type is None else exc_type.__name__,
        ))
        return False

    def run_ordered(self, jobs, consume, *, tick=None):
        self.run_calls += 1
        _FakePool.events.append("run_ordered")
        return 0


@pytest.fixture(autouse=True)
def _reset_doubles():
    _FakePool.reset()
    yield
    _FakePool.reset()


def _spy_announce(monkeypatch):
    decisions = []
    original = runtime_mod._announce

    def spy(request, decision):
        decisions.append(decision)
        return original(request, decision)

    monkeypatch.setattr(runtime_mod, "_announce", spy)
    return decisions


def _assert_summary_matches(decision, summary, *, mode, workers,
                             requested_workers, reason):
    assert summary["mode"] == mode
    assert summary["workers"] == str(workers)
    assert summary["reason"] == reason
    assert summary["requested_workers"] == str(requested_workers)
    assert decision.reason == reason
    assert int(decision.pool_workers) == (2 if mode == "parallel" else 0)
    assert summary["parallel_peak_bytes"] == str(
        int(decision.parallel_peak_bytes)
    )
    assert summary["ram_budget_bytes"] == str(int(decision.ram_budget_bytes))
    assert summary["parallel_extra_bytes"] == str(
        int(decision.parallel_extra_bytes)
    )
    assert summary["live_available_bytes"] == str(
        int(decision.live_available_bytes)
    )


# ---------------------------------------------------------------------------
# 1. CPU affinity helper (doubles only)
# ---------------------------------------------------------------------------

def test_pass1_pair_cpu_slots_affinity_and_safe_defaults(monkeypatch):
    class _Proc:
        def __init__(self, value=None, *, error=None):
            self._value = value
            self._error = error

        def cpu_affinity(self):
            if self._error is not None:
                raise self._error
            return self._value

    class _NoAffinity:
        pass

    monkeypatch.setattr(zz.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(
        zz.psutil, "Process", lambda: _Proc([0, 1, 2, 3]),
    )
    assert zz._pass1_pair_cpu_slots() == 2

    monkeypatch.setattr(zz.psutil, "Process", lambda: _Proc([0]))
    assert zz._pass1_pair_cpu_slots() == 1

    monkeypatch.setattr(zz.os, "cpu_count", lambda: 1)
    monkeypatch.setattr(
        zz.psutil, "Process", lambda: _Proc([0, 1, 2, 3]),
    )
    assert zz._pass1_pair_cpu_slots() == 1

    # Affinity API absent: os.cpu_count alone, still bounded to 2.
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(zz.psutil, "Process", lambda: _NoAffinity())
    assert zz._pass1_pair_cpu_slots() == 2

    # Safe defaults: unknown count or any probe error -> 1.
    monkeypatch.setattr(zz.os, "cpu_count", lambda: None)
    monkeypatch.setattr(
        zz.psutil, "Process", lambda: _Proc([0, 1, 2, 3]),
    )
    assert zz._pass1_pair_cpu_slots() == 1

    monkeypatch.setattr(zz.os, "cpu_count", lambda: True)
    assert zz._pass1_pair_cpu_slots() == 1

    def _boom():
        raise OSError("CPU_PROBE_FAIL")

    monkeypatch.setattr(zz.os, "cpu_count", _boom)
    assert zz._pass1_pair_cpu_slots() == 1

    monkeypatch.setattr(zz.os, "cpu_count", lambda: 8)
    monkeypatch.setattr(
        zz.psutil, "Process",
        lambda: _Proc(error=OSError("AFFINITY_FAIL")),
    )
    assert zz._pass1_pair_cpu_slots() == 1

    monkeypatch.setattr(
        zz.psutil, "Process", lambda: _Proc([]),
    )
    assert zz._pass1_pair_cpu_slots() == 1


# ---------------------------------------------------------------------------
@pytest.fixture
def direct_pair_path(monkeypatch):
    # Tests the direct bridge, not the reuse path.
    monkeypatch.setattr(
        zz,
        "_pass1_projection_reuse_request",
        lambda cache_root, worker_limit, on_status: (None, "insufficient_budget"),
    )


@pytest.fixture
def direct_pair_no_spawn(monkeypatch, direct_pair_path):
    spawned: list = []

    def _forbid_start(self,
        *args, **kwargs):
        spawned.append((self, args, kwargs))
        raise AssertionError("FORBIDDEN_REAL_SPAWN")

    monkeypatch.setattr(mp.process.BaseProcess, "start", _forbid_start)

    orig_pmap = zz.zpar.pmap

    def serial_cell_cache(worker, tasks, workers, *args, **kwargs):
        return orig_pmap(
            worker,
            tasks,
            1 if worker is zz._cell_cache_frame_worker else workers,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(zz.zpar, "pmap", serial_cell_cache)

    yield

    assert not spawned, (
        "real process spawn attempted under simulated RAM: "
        f"{len(spawned)}"
    )

# 2. Driver decision summary / serial path (real engine, no spawn)
# ---------------------------------------------------------------------------

def test_driver_workers_one_reports_serial_without_pool(tmp_path, monkeypatch, direct_pair_no_spawn):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    decisions = _spy_announce(monkeypatch)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(
        inp, out, _zconfig("1x1", "global_graph"),
        logs=logs, workers=1,
    )

    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    log_summary = _summary_lines(_log_lines(out))
    assert log_summary == summary_lines
    line = summary_lines[0]
    assert len(line) < 320
    assert "/" not in line and "\\" not in line
    summary = _parse_summary(line)
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=1,
        reason="worker_limit",
    )
    assert summary["cpu_slots"] in {"1", "2"}


def test_driver_second_probe_ram_refusal_no_spawn_no_submit(
    tmp_path, monkeypatch, direct_pair_no_spawn
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _FakePool)
    decisions = _spy_announce(monkeypatch)
    probes = iter([10 ** 12, 1])
    probe_calls = []

    def scripted_probe(request):
        probe_calls.append(request)
        return next(probes)

    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", scripted_probe,
    )
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(
        inp, out, _zconfig("1x1", "global_graph"),
        logs=logs, workers=2,
    )

    assert len(probe_calls) == 2
    assert len(_FakePool.instances) == 1
    assert _FakePool.instances[0].run_calls == 0
    assert "run_ordered" not in _FakePool.events
    assert _FakePool.events[0] == ("init", 2)
    assert _FakePool.events[1] == "enter"
    assert _FakePool.events[-1][0] == "exit"
    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    assert _summary_lines(_log_lines(out)) == summary_lines
    summary = _parse_summary(summary_lines[0])
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=2,
        reason="live_budget",
    )


def test_driver_bridge_error_propagates_once_without_replay(
    tmp_path, monkeypatch, direct_pair_no_spawn
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    calls = []

    def boom(request):
        calls.append(request)
        raise MemoryError("PROBE_FAIL")

    monkeypatch.setattr(runtime_mod, "_read_live_available_bytes", boom)
    build_calls = []
    real_build = zpp.build_fits_photometric_plan

    def build_spy(*args, **kwargs):
        build_calls.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", build_spy)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    with pytest.raises(MemoryError, match="PROBE_FAIL"):
        _run(
            inp, tmp_path / "out", _zconfig("1x1", "global_graph"),
            workers=2,
        )
    assert len(calls) == 1
    assert len(build_calls) == 1


@pytest.mark.parametrize(
    "refusal_kind,expected_reason",
    [("daemon", "daemon"), ("cpu_limit", "cpu_limit")],
)
def test_driver_daemon_or_cpu_limit_refuses_without_pool(
    tmp_path, monkeypatch, refusal_kind, expected_reason, direct_pair_no_spawn
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    decisions = _spy_announce(monkeypatch)
    if refusal_kind == "daemon":
        monkeypatch.setattr(
            runtime_mod,
            "multiprocessing",
            SimpleNamespace(
                current_process=lambda: SimpleNamespace(daemon=True)
            ),
        )
    else:
        monkeypatch.setattr(zz, "_pass1_pair_cpu_slots", lambda: 1)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(
        inp, out, _zconfig("1x1", "global_graph"),
        logs=logs, workers=2,
    )
    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    assert _summary_lines(_log_lines(out)) == summary_lines
    summary = _parse_summary(summary_lines[0])
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=2,
        reason=expected_reason,
    )
    if refusal_kind == "cpu_limit":
        assert summary["cpu_slots"] == "1"


# ---------------------------------------------------------------------------
# 3. Legacy and durable plan reuse never call the pair bridge
# ---------------------------------------------------------------------------

def test_legacy_run_does_not_call_pair_bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)

    def _boom(*args, **kwargs):
        raise AssertionError("pair bridge must not be called on legacy")

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", _boom)
    monkeypatch.setattr(runtime_mod, "_make_pair_pool_context", _boom)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out-legacy"
    _run(inp, out, _zconfig("1x1", "legacy"))
    assert "photometric_plan" not in _manifest(out)
    assert not (out / "photometric_plan.json").exists()


def test_durable_plan_reuse_does_not_call_pair_bridge(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=320, w=320)
    out = tmp_path / "out"
    store = tmp_path / "store"

    def active_cfg(mode: str):
        return _zconfig(
            "2x2",
            "global_graph",
            zegrid_scheduler_mode="active",
            zegrid_durable_store_dir=str(store),
            zegrid_resume_mode=mode,
            zegrid_resume_run_id=None,
            zegrid_durable_store_budget_bytes=64 * MIB,
            zegrid_resource_recovery_enabled=False,
            zegrid_resource_recovery_deadline_s=None,
        )

    real_commit = zz._cpu_durable_commit
    first_commits: list[str] = []

    def interrupt_after_first(store_state, registry, cell_id, receipt, **kw):
        result = real_commit(store_state, registry, cell_id, receipt, **kw)
        first_commits.append(str(cell_id))
        if len(first_commits) == 1:
            raise RuntimeError("PROBE_INTERRUPT")
        return result

    monkeypatch.setattr(zz, "_cpu_durable_commit", interrupt_after_first)
    with pytest.raises(RuntimeError, match="PROBE_INTERRUPT"):
        _run(inp, out, active_cfg("never"))
    assert len(first_commits) == 1

    monkeypatch.setattr(zz, "_cpu_durable_commit", real_commit)

    def _boom(*args, **kwargs):
        raise AssertionError("pair bridge must not be called on plan reuse")

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", _boom)
    monkeypatch.setattr(runtime_mod, "_make_pair_pool_context", _boom)
    resume_logs: list[str] = []
    _run(inp, out, active_cfg("auto"), logs=resume_logs)
    man = _manifest(out)
    assert (
        man["gauge_diagnostics"]["photometric_plan"]["origin"] == "restored"
    )
    assert _summary_lines(resume_logs) == []


# ---------------------------------------------------------------------------
# 4. Real-spawn witness (workers=1 serial vs workers=2 admitted)
# ---------------------------------------------------------------------------

def _proc_child_pids():
    return {int(child.pid) for child in mp.active_children()}


def _wait_children_gone(child_pids, preexisting, timeout=30.0):
    deadline = time.monotonic() + timeout
    while any(psutil.pid_exists(int(pid)) for pid in child_pids):
        if time.monotonic() > deadline:
            raise AssertionError(
                f"child worker pid(s) still alive: {sorted(child_pids)}"
            )
        time.sleep(0.05)
    while True:
        new_children = _proc_child_pids() - preexisting
        if not new_children:
            break
        if time.monotonic() > deadline:
            raise AssertionError(
                f"new child process(es) survived: {sorted(new_children)}"
            )
        time.sleep(0.05)


def test_driver_pair_pool_real_witness(tmp_path, monkeypatch, direct_pair_path):
    available = int(psutil.virtual_memory().available)
    min_available = int(1.25 * 1024 ** 3)
    if available < min_available:
        raise RuntimeError(
            f"BLOCKED: psutil available {available} B < {min_available} B"
        )
    try:
        accessible_cpu = len(psutil.Process().cpu_affinity())
    except Exception:
        accessible_cpu = os.cpu_count() or 1
    if accessible_cpu < 2:
        raise RuntimeError(
            f"BLOCKED: accessible CPU {accessible_cpu} < 2"
        )

    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    preexisting_children = _proc_child_pids()
    decisions = _spy_announce(monkeypatch)

    captured_results: list = []
    original_run_ordered = pool_mod.OrderedPairPool.run_ordered

    def spy_run_ordered(self, jobs, consume, *, tick=None):
        def wrapped_consume(result):
            captured_results.append(result)
            return consume(result)

        return original_run_ordered(self, jobs, wrapped_consume, tick=tick)

    monkeypatch.setattr(
        pool_mod.OrderedPairPool, "run_ordered", spy_run_ordered,
    )

    expected_cpu = zz._pass1_pair_cpu_slots()
    parent_pid = os.getpid()

    for strategy in ("global_graph", "hybrid_two_pass"):
        outputs = {}
        summaries = {}
        for workers in (1, 2):
            out = tmp_path / f"out-{strategy}-w{workers}"
            logs: list[str] = []
            decisions.clear()
            captured_results.clear()
            _run(
                inp, out, _zconfig("1x1", strategy),
                logs=logs, workers=workers,
            )
            assert len(decisions) == 1
            summary_lines = _summary_lines(logs)
            assert len(summary_lines) == 1
            assert _summary_lines(_log_lines(out)) == summary_lines
            line = summary_lines[0]
            assert len(line) < 320
            assert "/" not in line and "\\" not in line
            summary = _parse_summary(line)
            assert summary["cpu_slots"] == str(expected_cpu)
            decision = decisions[0]
            if workers == 1:
                _assert_summary_matches(
                    decision, summary,
                    mode="serial", workers=1, requested_workers=1,
                    reason="worker_limit",
                )
                assert captured_results == []
            else:
                if (
                    int(decision.pool_workers) != 2
                    or decision.reason != "admitted"
                ):
                    raise RuntimeError(
                        "BLOCKED: real pair pool not admitted for "
                        f"{strategy}: decision={decision!r} "
                        f"available={psutil.virtual_memory().available} "
                        f"accessible_cpu={accessible_cpu}"
                    )
                _assert_summary_matches(
                    decision, summary,
                    mode="parallel", workers=2, requested_workers=2,
                    reason="admitted",
                )
                results = list(captured_results)
                assert len(results) >= 2
                child_pids = set()
                for result in results:
                    assert result.reads == 2
                    assert result.decoded == 2
                    assert result.reprojected == 2
                    assert isinstance(result.pid, int) and result.pid > 0
                    assert result.pid != parent_pid
                    child_pids.add(result.pid)
                assert 1 <= len(child_pids) <= 2
                _wait_children_gone(child_pids, preexisting_children)
            outputs[workers] = out
            summaries[workers] = summary

        man1 = _manifest(outputs[1])
        man2 = _manifest(outputs[2])
        assert (
            man1["photometric_plan"]["plan_sha256"]
            == man2["photometric_plan"]["plan_sha256"]
        )
        for name in ("mosaic_grid.fits", "mosaic_grid_coverage.fits"):
            data1 = np.asarray(fits.getdata(outputs[1] / name))
            data2 = np.asarray(fits.getdata(outputs[2] / name))
            assert np.array_equal(data1, data2), (
                f"{strategy} {name} differs between workers=1 and workers=2"
            )
