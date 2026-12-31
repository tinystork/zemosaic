"""ZM-550-M3d7j10 — driver activation tests for the explicit J5 prefill.

The fresh D2/D2bis plan request now opts into one explicit J5 projection
prefill when the effective parallelism ceiling is > 1. A ceiling <= 1 keeps
the historical lazy read path. Legacy and loaded (resumed) plans never reach
the fresh-plan request and must never call J5.

Real-spawn tests use the real ``psutil.virtual_memory().available`` capped at
2 GiB (never a fictitious RAM value to launch processes) and at most two
spawned workers. Refusals are reported as explicit BLOCKED errors, never
skipped and never retried.
"""

from __future__ import annotations

import dataclasses
import multiprocessing as mp
import os
import re
from pathlib import Path

import numpy as np
import psutil
import pytest
from astropy.io import fits

from test_core_zegrid_photometric_pair_driver import (
    _AVAILABLE_BYTES,
    _ForbiddenPool,
    _make_tan_rgb_corpus,
    _manifest,
    _proc_child_pids,
    _run,
    _wait_children_gone,
    _zconfig,
)
from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import photometric_pair_pool as pool_mod
from zemosaic.core.zegrid import photometric_pair_runtime as runtime_mod
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid import photometric_projection_pool as ppool_mod
from zemosaic.core.zegrid import photometric_projection_provider as prov_mod
from zemosaic.core.zegrid import photometric_projection_store as store_mod
from zemosaic.core.zegrid import photometric_provider as zpp

MIB = 2 ** 20
GIB = 2 ** 30
_PREFILL_MARK = "ZeGrid: Pass-1 projection prefill "
_REUSE_STATUS_MARK = "Pass-1 projection reuse phase="
_PAIR_MARK = "ZeGrid: Pass-1 pair execution"


def _prefill_lines(lines):
    out = []
    for line in lines:
        idx = line.find(_PREFILL_MARK)
        if idx >= 0:
            out.append(line[idx:])
    return out


def _reuse_status_lines(lines):
    out = []
    for line in lines:
        idx = line.find(_REUSE_STATUS_MARK)
        if idx >= 0:
            out.append(line[idx:])
    return out


def _fields(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def _first_index(lines, needle):
    for index, line in enumerate(lines):
        if needle in line:
            return index
    return None


# ---------------------------------------------------------------------------
# 1. Request flag tracks the effective ceiling (pure helper)
# ---------------------------------------------------------------------------


def test_reuse_helper_prefill_flag_tracks_effective_ceiling(
    tmp_path, monkeypatch
):
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: type("U", (), {"free": 20 * GIB, "total": 40 * GIB})(),
    )
    for worker_limit, expected_prefill in (
        (0, False),
        (1, False),
        (2, True),
        (4, True),
    ):
        request, reason = zz._pass1_projection_reuse_request(
            cache_root, worker_limit, None,
        )
        assert reason is None and request is not None
        assert request.prefill is expected_prefill
        assert request.legacy_worker_limit == max(1, int(worker_limit))


# ---------------------------------------------------------------------------
# 2. One worker stays on the lazy path: J5 never called, no prefill line
# ---------------------------------------------------------------------------


def test_one_worker_ceiling_never_calls_j5(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    calls: list = []
    original = prov_mod.ProjectionReuseProvider.try_prefill

    def spy(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "try_prefill", spy,
    )
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=1)

    assert calls == []
    assert _prefill_lines(logs) == []
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["phase"] == "pair_selection"
    assert _fields(status[0])["direct_reads"] == "4"


# ---------------------------------------------------------------------------
# 3. Real spawn: prefilled vs in-memory prefill=False witness parity
# ---------------------------------------------------------------------------


def _real_capped_available():
    return min(int(psutil.virtual_memory().available), 2 * GIB)


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_prefilled_vs_witness_parity_real_spawn(
    tmp_path, monkeypatch, strategy
):
    live_now = int(psutil.virtual_memory().available)
    capped = min(live_now, 2 * GIB)
    try:
        accessible_cpu = len(psutil.Process().cpu_affinity())
    except Exception:
        accessible_cpu = os.cpu_count() or 1
    if capped < 1536 * MIB or accessible_cpu < 2:
        raise RuntimeError(
            f"BLOCKED: available={live_now} B capped={capped} B "
            f"cpu={accessible_cpu}; cannot attempt real 2-worker prefill"
        )

    # Real available memory, capped at 2 GiB, for every probe/budget.
    monkeypatch.setattr(zz, "available_memory_bytes", _real_capped_available)

    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    preexisting_children = _proc_child_pids()
    parent_pid = os.getpid()

    prefill_pids: list[int] = []
    original_views = ppool_mod.projection_result_slot_views

    def spy_views(job, result, slot):
        prefill_pids.append(int(result.pid))
        return original_views(job, result, slot)

    monkeypatch.setattr(
        ppool_mod, "projection_result_slot_views", spy_views,
    )

    # --- Prefilled run ----------------------------------------------------
    out_pre = tmp_path / f"out-prefill-{strategy}"
    logs_pre: list[str] = []
    _run(
        inp, out_pre, _zconfig("1x1", strategy),
        logs=logs_pre, workers=2,
    )
    prefill_lines = _prefill_lines(logs_pre)
    assert len(prefill_lines) == 1
    assert len(prefill_lines[0]) <= 320
    assert "/" not in prefill_lines[0] and "\\" not in prefill_lines[0]
    pre = _fields(prefill_lines[0])
    if (
        pre.get("mode") != "parallel"
        or pre.get("workers") != "2"
        or pre.get("reason") != "admitted"
    ):
        raise RuntimeError(
            "BLOCKED: prefill not admitted for "
            f"{strategy}: {prefill_lines[0]!r}"
        )
    assert int(pre["staged_bytes"]) == int(pre["required_bytes"]) > 0

    # Real spawn happened and stayed bounded by two workers.
    assert prefill_pids, "no real projection worker pid observed"
    assert parent_pid not in prefill_pids
    assert 1 <= len(set(prefill_pids)) <= 2

    # Prefill stage log precedes frames and pairs, and its summary precedes
    # the pair-execution decision line.
    i_pre = _first_index(logs_pre, "gauge:pass1:prefill")
    i_frames = _first_index(logs_pre, "gauge:pass1:frames")
    i_pairs = _first_index(logs_pre, "gauge:pass1:pairs")
    assert i_pre is not None and i_frames is not None and i_pairs is not None
    assert i_pre < i_frames < i_pairs
    i_prefill_summary = _first_index(logs_pre, _PREFILL_MARK)
    i_pair_line = _first_index(logs_pre, _PAIR_MARK)
    assert i_prefill_summary is not None and i_pair_line is not None
    assert i_prefill_summary < i_pair_line
    i_pre_end = _first_index(logs_pre, "substep SUMMARY: gauge:pass1:prefill")
    assert i_pre_end is not None and i_pre_end < i_frames

    # Zero direct reads on the prefilled path.
    status_pre = _reuse_status_lines(logs_pre)
    assert len(status_pre) == 2
    pair_selection = _fields(status_pre[0])
    after_solve = _fields(status_pre[1])
    assert pair_selection["phase"] == "pair_selection"
    assert pair_selection["direct_reads"] == "0"
    assert after_solve["direct_reads"] == "0"
    assert int(after_solve["cache_hits"]) > 0
    assert pair_selection["staged_bytes"] == pair_selection["required_bytes"]

    _wait_children_gone(set(prefill_pids), preexisting_children)

    # --- Witness run: same config, only prefill=False in memory ----------
    real_helper = zz._pass1_projection_reuse_request
    witness_requests: list = []

    def witness_helper(cache_root, worker_limit, on_status):
        request, reason = real_helper(cache_root, worker_limit, on_status)
        if request is not None:
            request = dataclasses.replace(request, prefill=False)
        witness_requests.append(request)
        return request, reason

    monkeypatch.setattr(
        zz, "_pass1_projection_reuse_request", witness_helper,
    )
    out_w = tmp_path / f"out-witness-{strategy}"
    logs_w: list[str] = []
    _run(
        inp, out_w, _zconfig("1x1", strategy),
        logs=logs_w, workers=2,
    )
    assert len(witness_requests) == 1
    assert witness_requests[0] is not None
    assert witness_requests[0].prefill is False
    assert _prefill_lines(logs_w) == []
    status_w = _reuse_status_lines(logs_w)
    assert len(status_w) == 2
    witness_selection = _fields(status_w[0])
    assert witness_selection["phase"] == "pair_selection"
    assert witness_selection["direct_reads"] == "4"
    assert witness_selection["staged_bytes"] == witness_selection[
        "required_bytes"
    ]

    _wait_children_gone(set(), preexisting_children)

    # --- Parity: plan identity and bit-exact science/coverage pixels -----
    man_pre = _manifest(out_pre)
    man_w = _manifest(out_w)
    assert (
        man_pre["photometric_plan"]["plan_sha256"]
        == man_w["photometric_plan"]["plan_sha256"]
    )
    for name in ("mosaic_grid.fits", "mosaic_grid_coverage.fits"):
        data_pre = np.asarray(fits.getdata(out_pre / name))
        data_w = np.asarray(fits.getdata(out_w / name))
        assert data_pre.dtype == data_w.dtype
        assert data_pre.shape == data_w.shape
        assert (
            np.ascontiguousarray(data_pre).tobytes()
            == np.ascontiguousarray(data_w).tobytes()
        ), f"{strategy} {name} differs between prefill and witness"

    # Ephemeral stores cleaned on both runs: only the owner marker remains.
    for out in (out_pre, out_w):
        cache_root = out / zz.CACHE_DIR_NAME
        assert sorted(p.name for p in cache_root.iterdir()) == [
            zz.CACHE_OWNER_FILENAME
        ]


# ---------------------------------------------------------------------------
# 4. Lazy fallback: J4 serial decision announced as lazy, no spawn
# ---------------------------------------------------------------------------


def test_prefill_lazy_fallback_announced_without_spawn(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", lambda request: 1,
    )

    def _no_build(**kwargs):
        raise AssertionError("J2 must not run on a serial J4 decision")

    monkeypatch.setattr(ppd, "build_projection_batch", _no_build)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=2)

    lines = _prefill_lines(logs)
    assert len(lines) == 1
    fields = _fields(lines[0])
    assert fields["mode"] == "lazy"
    assert fields["workers"] == "1"
    assert fields["reason"] == "live_budget"
    assert fields["staged_bytes"] == "0"
    assert int(fields["required_bytes"]) > 0
    joined = "\n".join(logs)
    assert "code=lazy reason=live_budget" in joined
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["cache_ready"] == "1"


# ---------------------------------------------------------------------------
# 5. Direct fallback: initial disk refusal announced as direct
# ---------------------------------------------------------------------------


def test_prefill_direct_on_disk_refusal_announced(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    # free = 1 GiB + 1 byte -> reserve 1 GiB, max_bytes 1 byte: the helper
    # returns a request whose initial disk admission is refused.
    monkeypatch.setattr(
        zz.shutil, "disk_usage",
        lambda path: type(
            "U", (), {"free": GIB + 1, "total": 2 * (GIB + 1)}
        )(),
    )
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)
    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", lambda request: 1,
    )
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=2)

    lines = _prefill_lines(logs)
    assert len(lines) == 1
    fields = _fields(lines[0])
    assert fields["mode"] == "direct"
    assert fields["workers"] == "1"
    assert fields["reason"] == "disk_refused"
    assert fields["staged_bytes"] == "0"
    assert int(fields["required_bytes"]) > 0
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["fallback"] == "admission_refused"
    assert _fields(status[0])["cache_ready"] == "0"


# ---------------------------------------------------------------------------
# 6. Direct fallback: attested disk stage failure announced as direct
# ---------------------------------------------------------------------------


def test_prefill_direct_on_stage_failed_announced(tmp_path, monkeypatch):
    # No real process: J2 is substituted by the in-parent serial projection
    # and the pair pool is forbidden + forced serial after the prefill probes.
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.setattr(pool_mod, "OrderedPairPool", _ForbiddenPool)
    monkeypatch.setattr(pool_mod, "OrderedProjectionPairPool", _ForbiddenPool)

    big = 10 ** 13
    probe_calls = {"n": 0}

    def scripted_probe(request):
        probe_calls["n"] += 1
        return big if probe_calls["n"] <= 2 else 1

    monkeypatch.setattr(
        runtime_mod, "_read_live_available_bytes", scripted_probe,
    )

    original_read_crop = zpp.FitsWcsPhotometricProvider.read_crop

    def serial_build(*, frames, bboxes, relative_factors, canvas, store,
                     slots):
        n = len(frames)
        refs = [None] * n
        for index in range(n):
            frame = frames[index]
            bbox = tuple(int(v) for v in bboxes[index])
            provider = zpp.FitsWcsPhotometricProvider(
                [frame], canvas, zz._gauge_decode,
            )
            rgb, valid = original_read_crop(provider, 0, bbox)
            refs[index] = store.stage(index, bbox, rgb, valid)
        return tuple(refs)

    monkeypatch.setattr(ppd, "build_projection_batch", serial_build)

    original_stage = store_mod.ProjectionStore.stage
    write_count = {"n": 0}

    def failing_stage(self, index, bbox, rgb, valid):
        write_count["n"] += 1
        if write_count["n"] == 2:
            raise OSError("prefill disk write failed")
        return original_stage(self, index, bbox, rgb, valid)

    monkeypatch.setattr(store_mod.ProjectionStore, "stage", failing_stage)

    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=160, w=200)
    out = tmp_path / "out"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "global_graph"), logs=logs, workers=2)

    lines = _prefill_lines(logs)
    assert len(lines) == 1
    fields = _fields(lines[0])
    assert fields["mode"] == "direct"
    assert fields["workers"] == "1"
    assert fields["reason"] == "stage_failed"
    assert fields["staged_bytes"] == "0"
    assert int(fields["required_bytes"]) > 0
    assert "code=stage_failed direct reason=stage_failed" in "\n".join(logs)
    status = _reuse_status_lines(logs)
    assert len(status) == 2
    assert _fields(status[0])["fallback"] == "stage_failed"


# ---------------------------------------------------------------------------
# 7. Legacy and loaded-plan resume never call J5
# ---------------------------------------------------------------------------


def test_legacy_and_resume_never_call_j5(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    calls: list = []

    def spy_prefill(self, *args, **kwargs):
        calls.append(1)
        raise AssertionError("J5 prefill must never run on legacy/resume")

    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "try_prefill", spy_prefill,
    )

    # Legacy run.
    inp_legacy = _make_tan_rgb_corpus(tmp_path / "in-legacy", n=4,
                                      h=160, w=200)
    logs_legacy: list[str] = []
    _run(
        inp_legacy, tmp_path / "out-legacy",
        _zconfig("1x1", "legacy"), logs=logs_legacy, workers=1,
    )
    assert calls == []
    assert _prefill_lines(logs_legacy) == []

    # Loaded-plan resume: interrupt after first durable commit, then resume.
    inp = _make_tan_rgb_corpus(tmp_path / "in-resume", n=4, h=320, w=320)
    out = tmp_path / "out-resume"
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
        _run(inp, out, active_cfg("never"), workers=1)
    assert len(first_commits) == 1

    monkeypatch.setattr(zz, "_cpu_durable_commit", real_commit)
    calls.clear()

    def _boom(*args, **kwargs):
        raise AssertionError(
            "the fresh plan must not be rebuilt on a loaded-plan resume"
        )

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", _boom)
    logs_resume: list[str] = []
    _run(inp, out, active_cfg("auto"), logs=logs_resume, workers=1)

    assert calls == []
    assert _prefill_lines(logs_resume) == []
    man = _manifest(out)
    assert (
        man["gauge_diagnostics"]["photometric_plan"]["origin"] == "restored"
    )
