"""ZM-550-M3d7i — driver activation tests for the validated M3d7 projection reuse.

The accepted ``ProjectionReuseRequest`` is activated automatically ONLY at the
fresh D2/D2bis plan call; legacy and loaded (resumed) plans never touch it.
Covers: plan/coverage pixel parity between the cached run and a forced direct
bypass, truthful bounded status counters (parent-only cache hits, direct reads,
staged/required bytes, no paths), uncapped CPU/worker forwarding (mocked, never
a real large pool), disk probe failures and budget arithmetic, one-worker /
credit serial behavior, and no Legacy/resume reuse attempts.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from test_core_zegrid_photometric_fits_reuse import _require_spawn_resources
from test_core_zegrid_photometric_pair_driver import (
    _AVAILABLE_BYTES,
    _ForbiddenPool,
    _assert_summary_matches,
    _log_lines,
    _make_tan_rgb_corpus,
    _manifest,
    _parse_summary,
    _proc_child_pids,
    _run,
    _spy_announce,
    _summary_lines,
    _wait_children_gone,
    _zconfig,
)
from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import photometric_cached_pair_runtime as cpruntime
from zemosaic.core.zegrid import photometric_pair_pool as pool_mod
from zemosaic.core.zegrid import photometric_pair_runtime as runtime_mod
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid import photometric_provider as zpp

MIB = 2 ** 20
GIB = 2 ** 30
_REUSE_STATUS_MARK = "Pass-1 projection reuse phase="
_REUSE_BYPASS_MARK = "Pass-1 projection reuse bypass "
_PAIR_MARK = "ZeGrid: Pass-1 pair execution"


def _reuse_status_lines(lines):
    """Extract the bounded projection-reuse status lines (never the pair line)."""
    out = []
    for line in lines:
        idx = line.find(_REUSE_STATUS_MARK)
        if idx >= 0:
            out.append(line[idx:])
    return out


def _reuse_bypass_lines(lines):
    out = []
    for line in lines:
        idx = line.find(_REUSE_BYPASS_MARK)
        if idx >= 0:
            out.append(line[idx:])
    return out


def _fields(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


# ---------------------------------------------------------------------------
# 1. Fresh D2/D2bis: cached run vs forced bypass parity, status, cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_fresh_plan_cache_vs_bypass_parity_status_and_cleanup(
    tmp_path, monkeypatch, strategy
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    n = 4
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=n, h=160, w=200)

    out_cache = tmp_path / f"out-cache-{strategy}"
    logs_cache: list[str] = []
    _run(
        inp, out_cache, _zconfig("1x1", strategy),
        logs=logs_cache, workers=1,
    )

    status_lines = _reuse_status_lines(logs_cache)
    assert len(status_lines) == 2
    for line in status_lines:
        assert len(line) <= 320
        assert "/" not in line and "\\" not in line
    # The bounded status is also written to the run log verbatim.
    log_status = [
        l[l.find(_REUSE_STATUS_MARK):]
        for l in _log_lines(out_cache) if _REUSE_STATUS_MARK in l
    ]
    assert log_status == status_lines

    pair_selection = _fields(status_lines[0])
    assert pair_selection["phase"] == "pair_selection"
    assert pair_selection["cache_ready"] == "1"
    assert pair_selection["fallback"] == "none"
    # Parent-only direct reads: one staged read per frame.
    assert pair_selection["direct_reads"] == str(n)
    assert pair_selection["cache_hits"] == "0"
    assert int(pair_selection["staged_bytes"]) == int(
        pair_selection["required_bytes"]
    ) > 0

    after_solve = _fields(status_lines[1])
    assert after_solve["phase"] == "after_solve"
    assert after_solve["direct_reads"] == str(n)
    assert int(after_solve["cache_hits"]) > 0
    assert after_solve["staged_bytes"] == after_solve["required_bytes"]

    # The ephemeral projection store is cleaned: only the cache owner marker
    # remains under the ZeGrid cache root after the run.
    cache_root = out_cache / zz.CACHE_DIR_NAME
    assert sorted(p.name for p in cache_root.iterdir()) == [
        zz.CACHE_OWNER_FILENAME
    ]

    # Forced bypass: same fresh plan call, no projection reuse request.
    monkeypatch.setattr(
        zz,
        "_pass1_projection_reuse_request",
        lambda cache_root, worker_limit, on_status: (
            None, "forced_bypass",
        ),
    )
    out_bypass = tmp_path / f"out-bypass-{strategy}"
    logs_bypass: list[str] = []
    _run(
        inp, out_bypass, _zconfig("1x1", strategy),
        logs=logs_bypass, workers=1,
    )
    assert _reuse_status_lines(logs_bypass) == []
    bypass_lines = _reuse_bypass_lines(logs_bypass)
    assert len(bypass_lines) == 1
    bypass = _fields(bypass_lines[0])
    assert bypass["reason"] == "forced_bypass"
    assert bypass["requested_workers"] == "1"
    assert bypass["cpu_slots"] in {"1", "2"}
    assert len(_summary_lines(logs_bypass)) == 1

    # Identical plan hash and final science/coverage pixels.
    man_cache = _manifest(out_cache)
    man_bypass = _manifest(out_bypass)
    assert (
        man_cache["photometric_plan"]["plan_sha256"]
        == man_bypass["photometric_plan"]["plan_sha256"]
    )
    for name in ("mosaic_grid.fits", "mosaic_grid_coverage.fits"):
        data_cache = np.asarray(fits.getdata(out_cache / name))
        data_bypass = np.asarray(fits.getdata(out_bypass / name))
        assert np.array_equal(data_cache, data_bypass), (
            f"{strategy} {name} differs between cache and bypass"
        )


# ---------------------------------------------------------------------------
# 2. Uncapped CPU affinity / effective workers forwarding (mocked only)
# ---------------------------------------------------------------------------


def test_cpu_affinity_and_effective_workers_forwarded_without_two_cap(
    tmp_path, monkeypatch
):
    # Larger budget so the effective legacy gauge workers are 12 (not clamped).
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 32 * GIB)
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(zz, "_pass1_accessible_cpu_slots", lambda: 16)
    # Never a real large pool: both pool classes are forbidden and the live
    # RAM probe forces the serial (live_budget) decision.
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", lambda request: 1,
    )
    helper_calls: list[int] = []
    real_helper = zz._pass1_projection_reuse_request

    def spy(cache_root, worker_limit, on_status):
        helper_calls.append(int(worker_limit))
        return real_helper(cache_root, worker_limit, on_status)

    monkeypatch.setattr(zz, "_pass1_projection_reuse_request", spy)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=12)

    # Effective legacy workers (12) forwarded as the reuse worker limit.
    assert helper_calls == [12]
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    summary = _parse_summary(summary_lines[0])
    assert summary["requested_workers"] == "12"
    assert summary["cpu_slots"] == "16"
    assert summary["mode"] == "serial"
    assert summary["reason"] == "live_budget"
    assert summary["workers"] == "1"


# ---------------------------------------------------------------------------
# 3. One worker / credit stays serial on the cached path
# ---------------------------------------------------------------------------


def test_one_worker_credit_remains_serial_on_cached_path(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    decisions = _spy_announce(monkeypatch)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=1)

    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    summary = _parse_summary(summary_lines[0])
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=1,
        reason="worker_limit",
    )
    # The cache is active; the serial reason is still the worker limit.
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["cache_ready"] == "1"
    assert _fields(status[0])["fallback"] == "none"


# ---------------------------------------------------------------------------
# 4. Legacy and loaded plans never touch the reuse helper
# ---------------------------------------------------------------------------


def test_legacy_run_never_attempts_projection_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)

    def _boom(*args, **kwargs):
        raise AssertionError(
            "projection reuse must not be attempted on a legacy run"
        )

    monkeypatch.setattr(zz, "_pass1_projection_reuse_request", _boom)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out-legacy"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "legacy"), logs=logs)
    assert _reuse_status_lines(logs) == []
    assert _reuse_bypass_lines(logs) == []
    assert "photometric_plan" not in _manifest(out)
    assert not (out / "photometric_plan.json").exists()


def test_loaded_plan_resume_never_attempts_projection_reuse(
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
    reuse_calls: list = []
    orig_helper = zz._pass1_projection_reuse_request

    def spy(*args, **kwargs):
        reuse_calls.append(1)
        return orig_helper(*args, **kwargs)

    monkeypatch.setattr(zz, "_pass1_projection_reuse_request", spy)

    def _boom(*args, **kwargs):
        raise AssertionError(
            "the fresh plan must not be rebuilt on a loaded-plan resume"
        )

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", _boom)
    _run(inp, out, active_cfg("auto"))
    man = _manifest(out)
    assert (
        man["gauge_diagnostics"]["photometric_plan"]["origin"] == "restored"
    )
    assert reuse_calls == []


# ---------------------------------------------------------------------------
# 5. Disk probe failures / shortfall / cap-reserve arithmetic (pure helper)
# ---------------------------------------------------------------------------


def test_reuse_helper_disk_failures_and_budget_arithmetic(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    # Invalid (missing) path: safe code, nothing created by the helper.
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 4, None,
    )
    assert request is None and reason == "invalid_cache_root"
    assert not cache_root.exists()

    cache_root.mkdir()
    sentinel = cache_root / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")

    # OS probe failure: safe code, no path, no directory mutation.
    def _raise_os(path):
        raise OSError("DISK_PROBE_FAIL")

    monkeypatch.setattr(zz.shutil, "disk_usage", _raise_os)
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 4, None,
    )
    assert request is None and reason == "disk_probe_failed"
    assert "DISK_PROBE_FAIL" not in str(reason)
    assert sorted(p.name for p in cache_root.iterdir()) == ["keep.txt"]

    # Only OS probe failures are caught: another error propagates unchanged.
    def _raise_bug(path):
        raise RuntimeError("PROBE_BUG")

    monkeypatch.setattr(zz.shutil, "disk_usage", _raise_bug)
    with pytest.raises(RuntimeError, match="PROBE_BUG"):
        zz._pass1_projection_reuse_request(cache_root, 4, None)

    # free = 10 GiB -> reserve = 1 GiB, max_bytes = free - reserve = 9 GiB.
    free_10 = 10 * GIB
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=free_10, total=free_10 * 2),
    )
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 4, None,
    )
    assert reason is None and request is not None
    assert request.root == str(cache_root)
    assert request.reserve_bytes == 1 * GIB
    assert request.max_bytes == 9 * GIB
    assert request.legacy_worker_limit == 4
    assert request.on_status is None
    assert sorted(p.name for p in cache_root.iterdir()) == ["keep.txt"]

    # Huge free space: reserve = 1 GiB, max_bytes = free - reserve = 399 GiB.
    free_big = 400 * GIB
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=free_big, total=free_big * 2),
    )
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 0, None,
    )
    assert reason is None and request is not None
    assert request.reserve_bytes == 1 * GIB
    assert request.max_bytes == 399 * GIB
    assert request.legacy_worker_limit == 1

    # Small free space: reserve floor is 1 GiB.
    free_small = GIB + GIB // 4
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=free_small, total=free_small * 2),
    )
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 2, None,
    )
    assert reason is None and request is not None
    assert request.reserve_bytes == 1 * GIB
    assert request.max_bytes == GIB // 4

    # Shortfall (free <= 1 GiB): no positive budget -> safe bypass code.
    for tiny in (0, GIB // 2, GIB):
        monkeypatch.setattr(
            zz.shutil, "disk_usage",
            lambda path, tiny=tiny: SimpleNamespace(free=tiny, total=tiny * 2),
        )
        request, reason = zz._pass1_projection_reuse_request(
            cache_root, 2, None,
        )
        assert request is None, f"tiny={tiny}"
        assert reason == "insufficient_budget", f"tiny={tiny}"
    assert sorted(p.name for p in cache_root.iterdir()) == ["keep.txt"]
    assert sentinel.read_text(encoding="utf-8") == "untouched"


def test_reuse_helper_low_disk_warning(tmp_path, monkeypatch, caplog):
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    caplog.set_level(logging.WARNING, logger="ZeMosaicWorker")

    # 4% free (< 5%): WARNING logged, request still returned.
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=4 * GIB, total=100 * GIB),
    )
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 2, None,
    )
    assert reason is None and request is not None
    assert any(
        rec.levelno == logging.WARNING
        and "low disk space" in rec.getMessage()
        for rec in caplog.records
    ), caplog.records

    # 50% free (>= 5%): no warning.
    caplog.clear()
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=50 * GIB, total=100 * GIB),
    )
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 2, None,
    )
    assert reason is None and request is not None
    assert not any(
        rec.levelno == logging.WARNING
        and "low disk space" in rec.getMessage()
        for rec in caplog.records
    )


def test_reuse_request_never_targets_tmp_or_raw_input(tmp_path, monkeypatch):
    """The store root is the existing ZeGrid cache_root passed by the driver."""
    cache_root = tmp_path / "zegrid-cache"
    cache_root.mkdir()
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: SimpleNamespace(free=8 * GIB, total=16 * GIB),
    )
    request, reason = zz._pass1_projection_reuse_request(
        cache_root, 3, None,
    )
    assert reason is None and request is not None
    assert request.root == str(cache_root)
    assert request.root != "/tmp"

    # And the live driver passes its ZeGrid cache root, never the raw input.
    captured: list[str] = []
    real_helper = zz._pass1_projection_reuse_request

    def spy(cache_root_arg, worker_limit, on_status):
        captured.append(str(cache_root_arg))
        return real_helper(cache_root_arg, worker_limit, on_status)

    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(zz, "_pass1_projection_reuse_request", spy)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=[])

    assert len(captured) == 1
    assert captured[0] == str(out / zz.CACHE_DIR_NAME)
    assert str(inp) not in captured[0]


# ---------------------------------------------------------------------------
# 6. Effective pair workers: pure helper and bypass non-increase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "workers,plan,expected",
    [
        (12, {"enabled": True, "workers": 1}, 1),
        (12, {"enabled": True, "workers": 0}, 0),
        (12, {"enabled": True, "workers": 7}, 7),
        (12, {"enabled": True, "workers": 12}, 12),
        (12, {"enabled": True, "workers": 99}, 12),  # never grows
        (12, {"enabled": True, "workers": None}, 0),  # invalid -> 0
        (12, {"enabled": True, "workers": True}, 0),  # bool invalid
        (12, {"enabled": True, "workers": "7"}, 0),  # non-int invalid
        (12, {"enabled": True, "workers": -1}, 0),
        (12, {"enabled": True}, 0),  # missing workers -> 0
        (12, {"enabled": False, "workers": 1}, 12),  # disabled unchanged
        (12, None, 12),  # no plan unchanged
        (12, {}, 12),  # plan without enabled unchanged
        (1, {"enabled": True, "workers": 7}, 1),  # credit=1 stays 1
        (1, None, 1),  # credit=1 stays 1
        (0, {"enabled": False}, 0),
        (0, {"enabled": True, "workers": 4}, 0),
        (-3, None, 0),
    ],
)
def test_effective_pair_workers_pure_helper(workers, plan, expected):
    assert zz._pass1_effective_pair_workers(workers, plan) == expected
    # Pure: the inputs are never mutated and the result is a plain int.
    assert type(zz._pass1_effective_pair_workers(workers, plan)) is int
    assert isinstance(zz._pass1_effective_pair_workers(workers, plan), int)


def test_driver_bypass_cannot_increase_reduced_one_worker(
    tmp_path, monkeypatch
):
    # Effective legacy workers would be 12; the gauge pairs plan reduces the
    # effective count to 1 (new pure helper returns 1).
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 32 * GIB)
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(
        zz, "_pass1_effective_pair_workers", lambda workers, plan: 1,
    )
    monkeypatch.setattr(
        zz,
        "_pass1_projection_reuse_request",
        lambda cache_root, worker_limit, on_status: (None, "forced_bypass"),
    )
    # Never a real large pool: both pool classes are forbidden and the live
    # RAM probe forces the serial decision.
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", lambda request: 1,
    )
    requests = []
    real_pool_request = runtime_mod.PairPoolRequest

    class SpyRequest(real_pool_request):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            requests.append(self)

    monkeypatch.setattr(runtime_mod, "PairPoolRequest", SpyRequest)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=12)

    assert len(requests) == 1
    assert requests[0].requested_workers == 1
    assert requests[0].cpu_slots == zz._pass1_pair_cpu_slots()
    assert requests[0].cpu_slots <= 2
    bypass_lines = _reuse_bypass_lines(logs)
    assert len(bypass_lines) == 1
    bypass = _fields(bypass_lines[0])
    assert bypass["reason"] == "forced_bypass"
    assert bypass["requested_workers"] == "1"
    summary = _parse_summary(_summary_lines(logs)[0])
    assert summary["requested_workers"] == "1"
    assert summary["mode"] == "serial"
    assert summary["reason"] == "worker_limit"


# ---------------------------------------------------------------------------
# 7. Cached driver guards mirroring the old pair_driver refusal semantics
# ---------------------------------------------------------------------------


def test_cached_path_daemon_refuses_serial_no_executor(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    # Simulate a daemon parent at BOTH the cached pair runtime's and the
    # projection dispatch's multiprocessing references. ZM-550-M3d7j10: the
    # prefill admission reads multiprocessing.current_process().daemon from the
    # dispatch module (a distinct import), so patching only the cached runtime
    # would let J4 admit 2 workers from the fictitious 4 GiB RAM and spawn real
    # processes. Patching both keeps the prefill on the serial daemon path
    # (no spawn) while preserving the pair-pool daemon assertion. The global
    # multiprocessing module is never changed.
    monkeypatch.setattr(
        cpruntime,
        "multiprocessing",
        SimpleNamespace(
            current_process=lambda: SimpleNamespace(daemon=True)
        ),
    )
    monkeypatch.setattr(
        ppd,
        "multiprocessing",
        SimpleNamespace(
            current_process=lambda: SimpleNamespace(daemon=True)
        ),
    )
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    decisions = _spy_announce(monkeypatch)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=2)

    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    summary = _parse_summary(summary_lines[0])
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=2,
        reason="daemon",
    )
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["cache_ready"] == "1"


def test_cached_path_single_cpu_slot_refuses_serial_no_executor(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(zz, "_pass1_accessible_cpu_slots", lambda: 1)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    decisions = _spy_announce(monkeypatch)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=2)

    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    summary = _parse_summary(summary_lines[0])
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=2,
        reason="cpu_limit",
    )
    assert summary["cpu_slots"] == "1"
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["cache_ready"] == "1"


def test_cached_path_second_live_probe_collapse_refuses_serial_no_executor(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    # ZM-550-M3d7j10: the prefill's own double-probe admission consumes two
    # live RAM reads before the pair pool runs its double-probe. K5 adds one
    # cached-weight admission probe (live RAM read) after the pair pool. The
    # scripted iterator must provide five values so the pair pool still
    # observes its second-probe collapse (10**12 -> 1) and refuses serial
    # no-executor; the fifth low value keeps the cached-weight admission
    # serial (pool_workers == 0 -> series fallback).
    probes = iter([10 ** 12, 1, 10 ** 12, 1, 1])
    probe_calls: list = []

    def scripted_probe(request):
        probe_calls.append(request)
        return next(probes)

    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", scripted_probe,
    )
    decisions = _spy_announce(monkeypatch)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=2)

    assert len(probe_calls) == 5
    assert len(decisions) == 1
    summary_lines = _summary_lines(logs)
    assert len(summary_lines) == 1
    summary = _parse_summary(summary_lines[0])
    _assert_summary_matches(
        decisions[0], summary,
        mode="serial", workers=1, requested_workers=2,
        reason="live_budget",
    )
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["cache_ready"] == "1"


# ---------------------------------------------------------------------------
# 8. Resource-guarded actual driver cached two-worker parity (both strategies)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_cached_two_worker_driver_parity_resource_guarded(
    tmp_path, monkeypatch, strategy
):
    _require_spawn_resources()
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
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
        pool_mod.OrderedProjectionPairPool, "run_ordered", spy_run_ordered,
    )
    outputs = {}
    parent_pid = os.getpid()
    for workers in (1, 2):
        out = tmp_path / f"out-{strategy}-w{workers}"
        logs: list[str] = []
        decisions.clear()
        captured_results.clear()
        _run(inp, out, _zconfig("1x1", strategy), logs=logs, workers=workers)
        assert len(decisions) == 1
        summary_lines = _summary_lines(logs)
        assert len(summary_lines) == 1
        summary = _parse_summary(summary_lines[0])
        if workers == 1:
            _assert_summary_matches(
                decisions[0], summary,
                mode="serial", workers=1, requested_workers=1,
                reason="worker_limit",
            )
            assert captured_results == []
        else:
            if (
                int(decisions[0].pool_workers) != 2
                or decisions[0].reason != "admitted"
            ):
                raise RuntimeError(
                    "BLOCKED: cached pair pool not admitted for "
                    f"{strategy}: decision={decisions[0]!r}"
                )
            _assert_summary_matches(
                decisions[0], summary,
                mode="parallel", workers=2, requested_workers=2,
                reason="admitted",
            )
            results = list(captured_results)
            assert len(results) >= 2
            child_pids = {int(r.pid) for r in results}
            assert all(pid != parent_pid for pid in child_pids)
            assert 1 <= len(child_pids) <= 2
            _wait_children_gone(child_pids, preexisting_children)

        status = _reuse_status_lines(logs)
        assert len(status) == 2
        pair_selection = _fields(status[0])
        assert pair_selection["phase"] == "pair_selection"
        assert pair_selection["cache_ready"] == "1"
        assert pair_selection["fallback"] == "none"
        # ZM-550-M3d7j10: with prefill active on the cached two-worker path,
        # all projections are staged up front so the pair phase reads from
        # cache (0 direct reads); the serial one-worker path still reads the
        # four projections directly.
        if workers == 1:
            assert pair_selection["direct_reads"] == "4"
        else:
            assert pair_selection["direct_reads"] == "0"
        outputs[workers] = out

    man_serial = _manifest(outputs[1])
    man_parallel = _manifest(outputs[2])
    assert (
        man_serial["photometric_plan"]["plan_sha256"]
        == man_parallel["photometric_plan"]["plan_sha256"]
    )
    for name in ("mosaic_grid.fits", "mosaic_grid_coverage.fits"):
        data_serial = np.asarray(fits.getdata(outputs[1] / name))
        data_parallel = np.asarray(fits.getdata(outputs[2] / name))
        assert np.array_equal(data_serial, data_parallel), (
            f"{strategy} {name} differs between serial and cached parallel"
        )
    # Ephemeral store cleaned on both runs: only the owner marker remains.
    for workers in (1, 2):
        cache_root = outputs[workers] / zz.CACHE_DIR_NAME
        assert sorted(p.name for p in cache_root.iterdir()) == [
            zz.CACHE_OWNER_FILENAME
        ]


def test_auto_mode_cached_ceiling_escapes_legacy_gauge_cap(monkeypatch):
    """Auto (user_workers=None) lifts cached ceiling to Auto CPU cap (14 on 16c)
    even when legacy compute_global_gauge priced only 7 workers; explicit user
    caps, zero/disabled plans and swap credit remain strictly enforced."""
    monkeypatch.setattr(zz.zpar, "choose_workers", lambda w, n, b: 14)
    monkeypatch.setattr(zz, "_pass1_accessible_cpu_slots", lambda: 16)

    # Auto mode, no credit: legacy 7 -> lifted to 14.
    assert zz._pass1_cached_worker_ceiling(
        user_workers=None, effective_legacy_workers=7, credit_active=False,
    ) == 14

    # Affinity smaller than 14 binds Auto mode cleanly.
    monkeypatch.setattr(zz, "_pass1_accessible_cpu_slots", lambda: 10)
    assert zz._pass1_cached_worker_ceiling(
        user_workers=None, effective_legacy_workers=7, credit_active=False,
    ) == 10
    monkeypatch.setattr(zz, "_pass1_accessible_cpu_slots", lambda: 16)

    # Explicit user request, swap credit, and zero plan never expand.
    assert zz._pass1_cached_worker_ceiling(
        user_workers=1, effective_legacy_workers=1, credit_active=False,
    ) == 1
    assert zz._pass1_cached_worker_ceiling(
        user_workers=5, effective_legacy_workers=5, credit_active=False,
    ) == 5
    assert zz._pass1_cached_worker_ceiling(
        user_workers=None, effective_legacy_workers=7, credit_active=True,
    ) == 1
    assert zz._pass1_cached_worker_ceiling(
        user_workers=None, effective_legacy_workers=0, credit_active=False,
    ) == 0
