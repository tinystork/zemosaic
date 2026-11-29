"""Product-level ZM-HOST-OVERHEAD-TOLERANCE-RECOVERY integration.

Four bounded subprocess scenarios on a tiny real FITS corpus, a qualified fake
GPU probe (CPU science) and a REAL durable store:

1. unpressured reference (science/commit baseline);
2. recovery with a NON-ZERO overhead need, injected at the REAL canonical
   reduction point (`_np_nanstd_cols`) after a temporary array exists; weakref
   proves the failed attempt's temporary is released before the retry;
3. two DIFFERENT Cells each get their own per-Cell retry quota;
4. a real partial durable run (crash after N commits) resumed with recovery on
   a pending Cell; previous commit bytes stay unchanged.

No large allocation, no real OOM, no Windows runtime/store access.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GIB = 2 ** 30
MIB = 2 ** 20

_DRIVER = r'''
import dataclasses
import gc
import json
import os
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

GIB = 2 ** 30
import numpy as np
from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core import canonical_stacking as cs
from zemosaic.core.zegrid import gpu_readiness as zgr

(
    corpus, out, mode, receipt, target_spec, initial_gib, retry_gib, stop_after,
) = sys.argv[1:9]
initial_bytes = int(float(initial_gib) * GIB)
retry_bytes = int(float(retry_gib) * GIB)
stop_after = int(stop_after)
targets = {}
if target_spec.strip():
    for item in target_spec.split(","):
        index, fails = item.split(":")
        targets[int(index)] = int(fails)

zz.zgpu.probe_gpu_backend = lambda: {
    "available": True,
    "device": "Fake Recovery GPU",
    "cupy_version": "14.1.1",
    "vram_total_bytes": 8 * GIB,
    "vram_free_bytes": 8 * GIB,
    "reason": None,
}
zgr.probe_gpu_readiness_safe = lambda **kw: zgr.GpuReadiness(
    status=zgr.STATUS_USABLE,
    reason_code=zgr.REASON_GPU_OK,
    available=True,
    dependency_declared=True,
    dependency_importable=True,
    cupy_version="14.1.1",
    device_count=1,
    device_index=0,
    device_name="Fake Recovery GPU",
    vram_total_bytes=8 * GIB,
    vram_free_bytes=8 * GIB,
)
zgr.read_vram_free_bytes = lambda device_index=0: 8 * GIB
_mem = {"bytes": initial_bytes}
zz.available_memory_bytes = lambda: int(_mem["bytes"])


def _sim_observation():
    """TEST-ONLY documented host observation; the product does not see this.

    The pipeline, ledger, store and CPU science remain real. The fake GPU probe
    is clearly labelled above. No physical swap/pagefile/OS value is used, so
    the tolerance branch is deterministic on any test host.
    """
    state["sim_calls"] = int(state.get("sim_calls", 0)) + 1
    call = int(state["sim_calls"])
    # R2 proof: the first governing observation after the failure must already
    # see the 16 MiB temporary dead.
    if _failed_ref is not None and not state.get(
        "released_at_first_fresh_observation"
    ):
        gc.collect()
        state["released_at_first_fresh_observation"] = _failed_ref() is None
    avail = max(0, min(int(_mem["bytes"]), 14 * GIB))
    if mode == "no-page-windows":
        return zz.zho.windows_observation(
            total_ram_bytes=8 * GIB,
            available_bytes=min(avail, 1 * GIB + 200 * 2 ** 20),
            commit_limit_bytes=8 * GIB,
            committed_bytes=1 * GIB,
            pagefile_present=False,
            source="test:simulated-windows-no-pagefile",
        )
    if mode == "no-page":
        return zz.zho.linux_observation(
            total_ram_bytes=8 * GIB,
            available_bytes=1 * GIB + 200 * 2 ** 20,
            commit_limit_bytes=40 * GIB,
            committed_bytes=8 * GIB,
            swap_total_bytes=0,
            swap_free_bytes=0,
            overcommit_mode=0,
            cgroup_ram_status=zz.zho.STATUS_UNLIMITED,
            cgroup_swap_status=zz.zho.STATUS_UNLIMITED,
            source="test:simulated-linux-no-swap",
        )
    swap_free = 8 * GIB
    if mode == "r1-change" and call >= 2:
        # The preparation/cache build takes time; the commit/page capacity has
        # changed while physical RAM is unchanged.
        swap_free = 0
    return zz.zho.linux_observation(
        total_ram_bytes=8 * GIB,
        available_bytes=min(avail, 8 * GIB),
        commit_limit_bytes=40 * GIB,
        committed_bytes=8 * GIB,
        swap_total_bytes=8 * GIB,
        swap_free_bytes=swap_free,
        overcommit_mode=0,
        cgroup_ram_status=zz.zho.STATUS_UNLIMITED,
        cgroup_swap_status=zz.zho.STATUS_UNLIMITED,
        source="test:simulated-linux",
    )


zz.zho.collect_host_observation = _sim_observation

_real_inmem = zz._run_cell_inmem
_real_stream = zz._run_cell_stream


def _cpu_inmem(cache_dir, patch, config, progress_callback=None, **kw):
    return _real_inmem(
        cache_dir, patch, dataclasses.replace(config, backend="cpu"),
        progress_callback, **kw,
    )


def _cpu_stream(cache_dir, patch, config, progress_callback=None, **kw):
    return _real_stream(
        cache_dir, patch, dataclasses.replace(config, backend="cpu"),
        progress_callback, **kw,
    )


zz._run_cell_inmem = _cpu_inmem
zz._run_cell_stream = _cpu_stream

try:
    from numpy._core._exceptions import _ArrayMemoryError
except Exception:  # pragma: no cover - NumPy 1.x
    from numpy.core._exceptions import _ArrayMemoryError

state = {
    "mode": mode,
    "initial_gib": float(initial_gib),
    "retry_gib": float(retry_gib),
    "targets": {str(k): int(v) for k, v in targets.items()},
    "calls": [],
    "nonempty_order": [],
    "ordinal_by_cell": {},
    "target_cells": {},
    "fail_counts": {},
    "injected": 0,
    "released_before_retry": False,
    "released_at_first_fresh_observation": False,
    "sim_calls": 0,
    "commits": 0,
    "manifest_ok": False,
}


def _dump():
    Path(receipt).write_text(json.dumps(state, sort_keys=True, default=str))


_real_consume = zz._consume_stack_cell
_real_nanstd = cs._np_nanstd_cols
_current = {"cell_id": None, "tile_px": None}
_call_index = 0
_failed_ref = None


def _spy_consume(prepared, tile_size=None):
    global _call_index, _failed_ref
    cell = prepared.get("cell")
    cid = None if cell is None else str(getattr(cell, "cell_id", ""))
    tile = prepared.get("_stack_tile_size") if tile_size is None else tile_size
    _call_index += 1
    state["calls"].append(
        {
            "call": int(_call_index),
            "cell_id": cid,
            "tile_px": None if tile is None else int(tile),
        }
    )
    _current["cell_id"] = cid
    _current["tile_px"] = None if tile is None else int(tile)
    if mode in (
        "recover",
        "resume-recover",
        "wrapped-science",
        "r1-change",
        "no-page",
        "no-page-windows",
        "store-format",
    ) and cid:
        if cid not in state["ordinal_by_cell"]:
            state["nonempty_order"].append(cid)
            ordinal = len(state["nonempty_order"])
            state["ordinal_by_cell"][cid] = ordinal
            if ordinal in targets:
                state["target_cells"][cid] = int(targets[ordinal])
                state["fail_counts"].setdefault(cid, 0)
    _dump()
    try:
        result = _real_consume(prepared, tile_size=tile_size)
    finally:
        _current["cell_id"] = None
        _current["tile_px"] = None
    if cid in state["target_cells"]:
        # A target Cell that has just completed its successful attempt: restore
        # the normal budget for every later Cell.
        _mem["bytes"] = initial_bytes
    return result


zz._consume_stack_cell = _spy_consume


def _injecting_nanstd(host):
    global _failed_ref
    cid = _current["cell_id"]
    need_failures = int(state["target_cells"].get(cid, 0))
    done = int(state["fail_counts"].get(cid, 0))
    # Prove the PREVIOUS failed attempt's temporary was released BEFORE this
    # new reduction call. The weakref does not keep the array alive.
    if _failed_ref is not None:
        gc.collect()
        _alive = _failed_ref()
        if _alive is None:
            state["released_before_retry"] = True
        else:
            try:
                state["ref_referrers"] = [
                    type(x).__name__
                    for x in gc.get_referrers(_alive)[:12]
                ]
            except Exception:
                pass
    if cid and done < need_failures:
        # A REAL temporary exists in this reduction frame, so the traceback can
        # retain it; 16 MiB is enough to observe release without pressure.
        temp = np.empty((2 * 1024 * 1024,), dtype=np.float64)
        _failed_ref = weakref.ref(temp)
        state["fail_counts"][cid] = done + 1
        state["injected"] += 1
        # The retry will be re-admitted under this lower fresh budget, which is
        # what makes the bounded overhead need > 0 for the larger Cell.
        _mem["bytes"] = retry_bytes
        _dump()
        if mode == "wrapped-science":
            raise RuntimeError("science wrapper around a MemoryError") from MemoryError(
                "inner science allocation"
            )
        raise _ArrayMemoryError((433, 121203), np.dtype("float64"))
    return _real_nanstd(host)


cs._np_nanstd_cols = _injecting_nanstd

if mode == "commit-memory":
    def _commit_memory_error(*a, **k):
        raise MemoryError("durable commit allocation")

    zz._gpu_durable_commit = _commit_memory_error

if mode == "store-format":
    _real_commit_record = zz.zrs.RunCellStore.commit_record

    def _ambiguous_commit_record(self, cell_id, attempt_id=None):
        if state["injected"] and str(cell_id) in state["target_cells"]:
            raise zz.zrs.StoreFormatError(
                "ambiguous attempt for the target cell"
            )
        return _real_commit_record(self, cell_id, attempt_id)

    zz.zrs.RunCellStore.commit_record = _ambiguous_commit_record

if stop_after:
    _real_commit = zz._gpu_durable_commit

    def _stop_after_commit(*a, **k):
        result = _real_commit(*a, **k)
        state["commits"] += 1
        state["last_commit_cell"] = None if len(a) < 3 else str(a[2])
        _dump()
        if state["commits"] >= stop_after:
            os._exit(97)  # crash AFTER durable commits, BEFORE publication
        return result

    zz._gpu_durable_commit = _stop_after_commit

cfg = SimpleNamespace(
    zegrid_scheduler_mode="active",
    zegrid_durable_store_dir=str(Path(out) / "zegrid-durable"),
    zegrid_resume_mode=("auto" if mode == "resume-recover" else "never"),
    zegrid_resume_run_id=None,
    zegrid_durable_store_budget_bytes=512 * 2 ** 20,
    zegrid_layout="3x3",
    zegrid_cell_gauge_mode="global",
    zegrid_resource_recovery_enabled=False,
    zegrid_resource_recovery_deadline_s=None,
    zegrid_sip_mode="keep",
    temporary_work_dir="",
    zegrid_gpu_percell_tiles=True,
)

try:
    zz.run_zegrid_mode(
        str(corpus), str(out), None, zconfig=cfg, zegrid_halo_px=8, use_gpu=True,
    )
except BaseException as _run_exc:
    state["exception_type"] = type(_run_exc).__name__
    state["exception_message"] = str(_run_exc)
    state["exception_telemetry"] = getattr(_run_exc, "telemetry", None)
    state["exception_record"] = getattr(_run_exc, "record", None)
    _dump()
    raise

manifest_path = Path(out) / "zegrid_manifest.json"
state["manifest"] = str(manifest_path)
if manifest_path.is_file():
    manifest = json.loads(manifest_path.read_text())
    state["manifest_ok"] = True
    sched = manifest.get("r55_scheduler") or {}
    run = sched.get("run") or {}
    state["backend"] = (run.get("policy") or {}).get("backend")
    state["host_allocation_recovery"] = run.get("host_allocation_recovery")
    state["telemetry_recovery"] = (
        (manifest.get("r55_run_telemetry") or {}).get(
            "host_allocation_recovery"
        )
    )
    state["complete_cells"] = manifest.get("complete_cells")
    state["incomplete_cells"] = manifest.get("incomplete_cells")
_dump()
'''


def _diag_corpus(root: Path, hw=(512, 512)) -> Path:
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    hw = (int(hw[0]), int(hw[1]))
    out = Path(root) / "in"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261129)
    scale = 0.001
    step = 0.45
    idx = 0
    for (row, col) in ((0, 0), (0, 1), (1, 0)):
        for dz in (0.0, 0.05):
            h, w = hw
            yy, xx = np.mgrid[0:h, 0:w]
            base = 100.0 + 20.0 * np.exp(
                -((yy - h / 2.0) ** 2 + (xx - w / 2.0) ** 2)
                / (2.0 * 40.0 ** 2)
            )
            data = (base + idx + rng.normal(0.0, 0.5, (h, w))).astype(
                np.float32
            )
            wcs = WCS(naxis=2)
            wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            wcs.wcs.crval = [12.0 + col * step, 34.0 - row * step + dz * scale * 50]
            wcs.wcs.crpix = [w / 2.0, h / 2.0]
            wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
            wcs.array_shape = (h, w)
            hdu = fits.PrimaryHDU(data)
            hdu.header.update(wcs.to_header(relax=True))
            hdu.header["EXPTIME"] = 10.0
            hdu.writeto(out / f"frame_{idx:04d}.fits", overwrite=True)
            idx += 1
    return out


def _driver(tmp_path: Path) -> Path:
    path = tmp_path / "recovery_driver.py"
    path.write_text(_DRIVER, encoding="utf-8")
    return path


def _run(
    driver: Path,
    corpus: Path,
    out: Path,
    mode: str,
    receipt: Path,
    *,
    targets: str = "",
    initial_gib: float = 12.0,
    retry_gib: float = 12.0,
    stop_after: int = 0,
):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env.pop("PYTHONHASHSEED", None)
    return subprocess.run(
        [
            sys.executable,
            str(driver),
            str(corpus),
            str(out),
            str(mode),
            str(receipt),
            str(targets),
            str(initial_gib),
            str(retry_gib),
            str(stop_after),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )


def _commits(store: Path) -> dict[str, dict]:
    out = {}
    for path in sorted((Path(store) / "commits").glob("*.json")):
        payload = json.loads(path.read_text())
        out[str(payload["cell_id"])] = payload
    return out


def _commit_hashes(store: Path) -> dict[str, str]:
    return {
        cid: str(payload["payload_sha256"])
        for cid, payload in _commits(store).items()
    }


def _commit_files(store: Path) -> dict[str, bytes]:
    return {
        p.name: p.read_bytes()
        for p in sorted((Path(store) / "commits").glob("*.json"))
    }


def _reference(tmp_path: Path, corpus: Path, driver: Path) -> dict:
    out = tmp_path / "ref"
    proc = _run(driver, corpus, out, "reference", tmp_path / "ref.json")
    assert proc.returncode == 0, proc.stderr[-6000:]
    return {
        "out": out,
        "state": json.loads((tmp_path / "ref.json").read_text()),
        "hashes": _commit_hashes(out / "zegrid-durable"),
    }


def test_reduction_point_failure_recovers_with_nonzero_overhead_need(tmp_path):
    corpus = _diag_corpus(tmp_path, hw=(1024, 1024))
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)

    out = tmp_path / "recover"
    receipt = tmp_path / "rec.json"
    # The initial plan is built with 32 GiB so the target Cell is large; after
    # the REAL reduction failure the retry is re-admitted under 1.2 GiB with a
    # TEST-ONLY simulated Linux observation (8 GiB total, 8 GiB disk swap). The
    # pipeline/ledger/store/science remain real; no host swap is assumed.
    proc = _run(
        driver,
        corpus,
        out,
        "recover",
        receipt,
        targets="1:1",
        initial_gib=32.0,
        retry_gib=1.2,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    assert state["injected"] == 1
    assert state["released_before_retry"] is True
    assert state["released_at_first_fresh_observation"] is True
    target_cell = state["nonempty_order"][0]
    calls = [c for c in state["calls"] if c["cell_id"] == target_cell]
    assert len(calls) >= 2
    assert calls[1]["tile_px"] < calls[0]["tile_px"]
    record = state.get("host_allocation_recovery") or state.get(
        "telemetry_recovery"
    )
    assert record is not None, state
    assert record["origin"] == "host_allocation"
    assert record["attempts_used"] >= 1
    assert record["cpu_fallback"] is False
    assert record["overhead_granted_total_bytes"] > 0, record
    assert record["overhead_outstanding_bytes"] == 0
    assert record["paging_permitted"] is True
    assert record["paging_observed_bytes"] is None
    assert record["attempts"][0]["fresh"]["hard_capacity_bytes"] is not None
    assert any(
        (item.get("fresh") or {}).get("overhead_needed_bytes", 0) > 0
        for item in record["attempts"]
    )
    assert _commit_hashes(out / "zegrid-durable") == ref["hashes"]
    assert state.get("incomplete_cells") in ([], None) or set(
        state.get("incomplete_cells") or []
    ) <= set(state["complete_cells"] or [])


def test_two_cells_each_get_their_own_retry_quota(tmp_path):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)

    out = tmp_path / "two_cells"
    receipt = tmp_path / "two.json"
    # Ordinal 1 fails twice, ordinal 2 fails once. A GLOBAL quota would exhaust
    # before the third retry; a per-Cell quota succeeds.
    proc = _run(
        driver,
        corpus,
        out,
        "recover",
        receipt,
        targets="1:2,2:1",
        initial_gib=12.0,
        retry_gib=12.0,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    assert state["injected"] == 3
    record = state.get("host_allocation_recovery") or state.get(
        "telemetry_recovery"
    )
    assert record is not None, state
    assert record["attempts_used"] == 3, record
    by_cell = record["retries_by_cell"]
    assert sorted(by_cell.values())[-2:] == [1, 2], by_cell
    assert len([item for item in record["attempts"] if item["cell_id"] == state["nonempty_order"][0]]) == 2
    assert len([item for item in record["attempts"] if item["cell_id"] == state["nonempty_order"][1]]) == 1
    assert _commit_hashes(out / "zegrid-durable") == ref["hashes"]


def test_partial_durable_run_resumes_and_recovers_a_pending_cell(tmp_path):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)

    out = tmp_path / "partial"
    store = out / "zegrid-durable"
    proc = _run(
        driver,
        corpus,
        out,
        "write-partial",
        tmp_path / "partial.json",
        initial_gib=12.0,
        stop_after=3,
    )
    assert proc.returncode == 97, proc.stderr[-8000:]
    partial_state = json.loads((tmp_path / "partial.json").read_text())
    assert partial_state["commits"] == 3
    before_files = _commit_files(store)
    assert len(before_files) == 3
    before_hashes = _commit_hashes(store)

    receipt = tmp_path / "resume.json"
    proc2 = _run(
        driver,
        corpus,
        out,
        "resume-recover",
        receipt,
        targets="1:1",
        initial_gib=12.0,
        retry_gib=12.0,
    )
    assert proc2.returncode == 0, proc2.stderr[-10000:]
    state = json.loads(receipt.read_text())
    assert state["manifest_ok"] is True
    assert state["injected"] == 1
    record = state.get("host_allocation_recovery") or state.get(
        "telemetry_recovery"
    )
    assert record is not None, state
    assert record["attempts_used"] >= 1
    # The previous commits are byte-identical; the gauge/geometry are present.
    after_files = _commit_files(store)
    for name, data in before_files.items():
        assert after_files[name] == data, name
    assert (store / "gauge.json").is_file()
    assert (store / "geometry.json").is_file()
    assert _commit_hashes(store) == ref["hashes"]
    assert any(
        item["cell_id"] in state["nonempty_order"]
        for item in record["attempts"]
    )


def test_memoryerror_in_durable_commit_is_not_a_retryable_consumer_failure(
    tmp_path,
):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    out = tmp_path / "commit_memory"
    receipt = tmp_path / "commit.json"
    proc = _run(
        driver,
        corpus,
        out,
        "commit-memory",
        receipt,
        initial_gib=12.0,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["injected"] == 0
    assert state["exception_type"] == "_R55RunRefused"
    record = state.get("exception_record") or {}
    recovery = record.get("host_allocation_recovery") or {}
    assert recovery.get("retry_eligible") is False
    assert recovery.get("exhausted") is True
    assert recovery.get("capture_stage") is None
    assert recovery.get("reason") == "non_consumer_origin"
    # The primary origin is the commit/persistence failure, not a retried
    # consumer allocation.
    assert record.get("cpu_fallback") is False
    assert "durable commit" in str(record.get("detail"))


def test_wrapped_science_memoryerror_is_not_retried_as_consumer_allocation(
    tmp_path,
):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    out = tmp_path / "wrapped"
    receipt = tmp_path / "wrapped.json"
    proc = _run(
        driver,
        corpus,
        out,
        "wrapped-science",
        receipt,
        targets="2:1",
        initial_gib=12.0,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["injected"] == 1
    # Exactly one attempt of the target Cell: no host-allocation retry.
    target = state["nonempty_order"][1]
    assert len([c for c in state["calls"] if c["cell_id"] == target]) == 1
    diagnostics = out / "zegrid_gpu_failure.json"
    assert diagnostics.is_file()
    failure = json.loads(diagnostics.read_text())
    assert failure["category"] == "consumer_error"
    assert failure["reason_code"] == "R55_GPU_PIPELINE_FAILED"
    assert failure["exception"]["type"] == "RuntimeError"
    assert (failure.get("extra") or {}).get("host_allocation") is None
    chain_types = [item["type"] for item in failure["exception_chain"]]
    assert "MemoryError" in chain_types


def _expect_terminal_no_cpu(state: dict, reason: str) -> dict:
    assert state["exception_type"] == "_R55RunRefused"
    record = state.get("exception_record") or {}
    recovery = record.get("host_allocation_recovery") or {}
    assert record.get("cpu_fallback") is False
    assert recovery.get("exhausted") is True
    assert recovery.get("retry_eligible") is False
    assert recovery.get("reason") == reason
    return record


def test_fresh_consume_revalidation_refuses_changed_commit_capacity(tmp_path):
    corpus = _diag_corpus(tmp_path, hw=(1024, 1024))
    driver = _driver(tmp_path)
    _reference(tmp_path, corpus, driver)
    out = tmp_path / "r1_change"
    receipt = tmp_path / "r1.json"
    proc = _run(
        driver,
        corpus,
        out,
        "r1-change",
        receipt,
        targets="2:1",
        initial_gib=32.0,
        retry_gib=1.2,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["injected"] == 1
    assert state["sim_calls"] >= 2
    target = state["nonempty_order"][1]
    # The failed attempt is the ONLY consume of the target: the fresh gate
    # refused before a retry allocation.
    assert len([c for c in state["calls"] if c["cell_id"] == target]) == 1
    record = _expect_terminal_no_cpu(
        state, "fresh_consume_revalidation_refused"
    )
    assert record["durable_complete_cells"] >= 1
    assert not list(
        (out / "zegrid-durable" / "commits").glob(f"{target}__*.json")
    )


def test_no_page_capacity_refuses_the_loan_before_retry_execution(tmp_path):
    corpus = _diag_corpus(tmp_path, hw=(1024, 1024))
    driver = _driver(tmp_path)
    _reference(tmp_path, corpus, driver)
    out = tmp_path / "no_page"
    receipt = tmp_path / "nopage.json"
    proc = _run(
        driver,
        corpus,
        out,
        "no-page",
        receipt,
        targets="2:1",
        initial_gib=32.0,
        retry_gib=1.2,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["injected"] == 1
    target = state["nonempty_order"][1]
    assert len([c for c in state["calls"] if c["cell_id"] == target]) == 1
    record = _expect_terminal_no_cpu(state, "host_overhead_credit_refused")
    credit = (record.get("host_overhead_credit") or {})
    assert credit.get("status") in (
        "HOST_OVERHEAD_NO_PAGE_CAPACITY",
        "HOST_OVERHEAD_COMMIT_INSUFFICIENT",
        "HOST_OVERHEAD_COMMIT_CAPACITY_UNKNOWN",
    )


def test_no_pagefile_windows_observation_refuses_the_loan(tmp_path):
    corpus = _diag_corpus(tmp_path, hw=(1024, 1024))
    driver = _driver(tmp_path)
    _reference(tmp_path, corpus, driver)
    out = tmp_path / "no_page_windows"
    receipt = tmp_path / "nopagewin.json"
    proc = _run(
        driver,
        corpus,
        out,
        "no-page-windows",
        receipt,
        targets="2:1",
        initial_gib=32.0,
        retry_gib=1.2,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["injected"] == 1
    target = state["nonempty_order"][1]
    assert len([c for c in state["calls"] if c["cell_id"] == target]) == 1
    record = _expect_terminal_no_cpu(state, "host_overhead_credit_refused")
    credit = (record.get("host_overhead_credit") or {})
    assert credit.get("status") == "HOST_OVERHEAD_NO_PAGE_CAPACITY"


def test_store_format_ambiguity_is_terminal_and_preserves_prior_bytes(
    tmp_path,
):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    out = tmp_path / "store_format"
    receipt = tmp_path / "storeformat.json"
    proc = _run(
        driver,
        corpus,
        out,
        "store-format",
        receipt,
        targets="1:1",
        initial_gib=12.0,
        retry_gib=12.0,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["injected"] == 1
    record = _expect_terminal_no_cpu(state, "store_state_ambiguous")
    assert (record.get("host_allocation_recovery") or {}).get(
        "store_error_type"
    ) == "StoreFormatError"
    store = out / "zegrid-durable"
    # The target Cell has no commit; the previous (empty) Cell commit remains
    # readable and valid.
    target = state["nonempty_order"][0]
    assert not list((store / "commits").glob(f"{target}__*.json"))
    assert list((store / "commits").glob("*.json"))
