"""ZM-CACHE-PRODUCER-HOST-RECOVERY — bounded CPU cache-preparation recovery.

The incident this mission fixes is a REAL host allocation failure raised in a
CPU cache-build worker (``_cell_cache_frame_worker`` -> child decode/normalize),
transported to the parent through ``ParallelTaskError.original``:

    NumPy _ArrayMemoryError: Unable to allocate 7.91 MiB for an array with
    shape (1920, 1080) and data type float32

The previous recovery was deliberately consumer-direct-only, so this producer
path escaped as a generic ``R55_GPU_PIPELINE_FAILED``.

These tests use the REAL product modules. No large allocation is performed: the
exact NumPy exception type is constructed with its shape/dtype (and its real
allocation size), and the product subprocess uses a labelled fake GPU probe and
a documented simulated host observation. No Windows host, store or node is
touched.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zemosaic.core.zegrid import host_allocation_recovery as har
from zemosaic.core.zegrid import parallel as zpar
from zemosaic.core.zegrid import ram_contract as rcontract

REPO_ROOT = Path(__file__).resolve().parents[1]
ArrayMemoryError = __import__(
    "numpy._core._exceptions", fromlist=["_ArrayMemoryError"]
)._ArrayMemoryError

INCIDENT_SHAPE = (1920, 1080)
INCIDENT_DTYPE = np.dtype("float32")
INCIDENT_BYTES = int(np.prod(INCIDENT_SHAPE)) * 4  # 7.91 MiB


# ---------------------------------------------------------------------------
# Unit-level: trustworthy typed provenance + transport
# ---------------------------------------------------------------------------


def _incident_error() -> BaseException:
    err = ArrayMemoryError(INCIDENT_SHAPE, INCIDENT_DTYPE)
    # NumPy exposes the requested size; pin it so the fact is exact and small.
    try:
        err._total_size = INCIDENT_BYTES
    except Exception:  # pragma: no cover - older NumPy
        pass
    return err


def _wrapper(**overrides):
    facts = har.HostAllocationFailure(
        kind=har.KIND_NUMPY_ARRAY,
        error_type="numpy._core._exceptions._ArrayMemoryError",
        message="Unable to allocate 7.91 MiB for an array with shape "
        "(1920, 1080) and data type float32",
        requested_bytes=INCIDENT_BYTES,
        shape=INCIDENT_SHAPE,
        dtype="float32",
    ).to_dict()
    kwargs = {
        "failure": facts,
        "cell_id": "r0004c0018",
        "frame_index": 3,
        "frame_id": "frame_0742.fits",
        "stage": har.CACHE_STAGE_SOURCE_FRAME_PREPARE,
        "worker": har.CACHE_WORKER_NAME,
        "cache_workers": 14,
        "pool_shutdown": {"wait": True, "cancel_futures": True, "completed": True},
    }
    kwargs.update(overrides)
    return har.CachePreparationAllocationError(
        "cache frame 3 host allocation failed", **kwargs
    )


def test_incident_facts_are_preserved_and_classified():
    record = har.classify_cache_preparation_failure(_wrapper())
    assert record is not None
    facts = record.to_dict()
    assert facts["origin"] == har.ORIGIN_CACHE_PREPARATION
    assert facts["cell_id"] == "r0004c0018"
    assert facts["inner_frame_index"] == 3
    assert facts["inner_frame_id"] == "frame_0742.fits"
    assert facts["stage"] == har.CACHE_STAGE_SOURCE_FRAME_PREPARE
    assert facts["cache_workers"] == 14
    assert facts["pool_shutdown"]["completed"] is True
    failure = facts["failure"]
    assert failure["kind"] == har.KIND_NUMPY_ARRAY
    assert failure["requested_bytes"] == INCIDENT_BYTES
    assert tuple(failure["shape"]) == INCIDENT_SHAPE
    assert failure["dtype"] == "float32"


def test_wrapper_survives_real_spawn_serialization_and_keeps_provenance():
    """The child-extracted facts must cross a real process boundary intact."""
    payload = pickle.dumps(_wrapper(transported=True))
    restored = pickle.loads(payload)
    assert isinstance(restored, har.CachePreparationAllocationError)
    assert restored.cell_id == "r0004c0018"
    assert restored.frame_index == 3
    assert restored.cache_workers == 14
    assert restored.stage == har.CACHE_STAGE_SOURCE_FRAME_PREPARE
    record = har.classify_cache_preparation_failure(restored)
    assert record is not None and record.transported is True


def test_unverified_pool_join_is_never_treated_as_proof():
    """Missing/failed/unknown join proof must never authorize a retry."""
    for shutdown in (
        None,
        {},
        {"wait": True},
        {"wait": True, "completed": False},
        {"completed": "true"},
        {"completed": 1},
    ):
        record = har.classify_cache_preparation_failure(
            _wrapper(pool_shutdown=shutdown)
        )
        assert record is not None
        assert record.pool_join_verified is False
        assert record.to_dict()["pool_join_verified"] is False
    good = har.classify_cache_preparation_failure(
        _wrapper(
            pool_shutdown={"wait": True, "cancel_futures": True, "completed": True}
        )
    )
    assert good is not None and good.pool_join_verified is True


def test_known_pmap_transport_is_unwrapped_but_arbitrary_chains_are_not():
    wrapper = _wrapper()
    transported = zpar.ParallelTaskError(
        7,
        None,
        wrapper,
        worker=har.CACHE_WORKER_NAME,
        transported=True,
    )
    record = har.classify_cache_preparation_failure(transported)
    assert record is not None and record.frame_index == 3

    # A science RuntimeError whose CAUSE happens to be a MemoryError is never a
    # cache-production allocation failure.
    try:
        raise RuntimeError("science wrapper") from _incident_error()
    except RuntimeError as exc:
        science = exc
    assert har.classify_cache_preparation_failure(science) is None
    assert (
        har.classify_cache_preparation_failure(
            zpar.ParallelTaskError(0, None, science, worker="x.y")
        )
        is None
    )

    # A plain builtin MemoryError is not producer cache provenance either.
    assert har.classify_cache_preparation_failure(MemoryError("x")) is None
    # Nor is a pipeline/credit/disk/store wrapper around the real type.
    assert (
        har.classify_cache_preparation_failure(
            zpar.ParallelPoolError("executor failed", index=3)
        )
        is None
    )
    assert (
        har.classify_cache_preparation_failure(RuntimeError(str(wrapper)))
        is None
    )


def test_cuda_oom_and_foreign_stage_are_refused():
    class OutOfMemoryError(RuntimeError):
        pass

    OutOfMemoryError.__module__ = "cupy.cuda.memory"
    cuda = _wrapper(failure={"kind": har.KIND_BUILTIN, "error_type": "x", "message": "y"})
    cuda.__cause__ = OutOfMemoryError("CUDA out of memory")
    assert har.classify_cache_preparation_failure(cuda) is None
    assert (
        har.classify_cache_preparation_failure(
            _wrapper(stage="some_other_stage")
        )
        is None
    )
    assert (
        har.classify_cache_preparation_failure(_wrapper(worker="other.module.fn"))
        is None
    )
    malformed = _wrapper()
    malformed.failure = {"kind": "science_error", "error_type": "X", "message": "m"}
    assert har.classify_cache_preparation_failure(malformed) is None


def test_worker_reduction_is_strictly_decreasing_and_bounded():
    step = har.plan_worker_reduction(current_workers=14, attempts_used=0)
    assert (step.from_workers, step.to_workers) == (14, 7)
    step = har.plan_worker_reduction(current_workers=3, attempts_used=1)
    assert step.to_workers == 1
    with pytest.raises(har.RetryWorkerFloorError):
        har.plan_worker_reduction(current_workers=1, attempts_used=0)
    with pytest.raises(har.RetryWorkerFloorError):
        har.plan_worker_reduction(current_workers=2, attempts_used=0, floor_workers=2)
    with pytest.raises(har.RetryExhaustedError):
        har.plan_worker_reduction(current_workers=8, attempts_used=2)


def test_producer_and_consumer_origins_share_one_per_cell_quota():
    """One per-Cell counter (<=2) across BOTH recovery origins."""
    assert har.MAX_RETRIES == 2
    # A consumer-origin attempt already consumed one unit of the quota.
    step = har.plan_decreasing_retry(
        current_tile_px=256,
        executed_tile_px=None,
        ladder=(256, 128, 64, 32),
        attempts_used=1,
    )
    assert step.attempt == 2
    # The producer planner must refuse immediately at the SAME shared 2.
    with pytest.raises(har.RetryExhaustedError):
        har.plan_worker_reduction(current_workers=8, attempts_used=2)
    with pytest.raises(har.RetryExhaustedError):
        har.plan_decreasing_retry(
            current_tile_px=256,
            executed_tile_px=None,
            ladder=(256, 128, 64, 32),
            attempts_used=2,
        )


def test_real_nested_numpy_error_is_created_by_the_real_cache_worker():
    """The REAL worker turns the REAL NumPy error into the typed wrapper."""
    from zemosaic import zemosaic_zegrid_mode as zz

    original = zz._prepare_cell_source_frame

    def _boom(*_a, **_k):
        raise _incident_error()

    task = (
        None,
        None,
        "PATCH-HEADER",
        (8, 8),
        "/tmp/never_written_rgb.npy",
        "/tmp/never_written_support.npy",
        3,
        "frame_0742.fits",
    )
    zz._prepare_cell_source_frame = _boom
    try:
        with pytest.raises(har.CachePreparationAllocationError) as excinfo:
            zz._cell_cache_frame_worker(task)
    finally:
        zz._prepare_cell_source_frame = original
    wrapper = excinfo.value
    assert wrapper.frame_index == 3
    assert wrapper.frame_id == "frame_0742.fits"
    assert wrapper.stage == har.CACHE_STAGE_SOURCE_FRAME_PREPARE
    assert wrapper.worker == har.CACHE_WORKER_NAME
    assert wrapper.failure["requested_bytes"] == INCIDENT_BYTES
    assert wrapper.transported is False


def _init_failing_prepare():
    """Module-level initializer: picklable by reference under spawn."""
    from zemosaic import zemosaic_zegrid_mode as zz

    def _boom(*_a, **_k):
        raise _incident_error()

    zz._prepare_cell_source_frame = _boom


def test_real_pmap_serializes_the_typed_wrapper_from_a_spawn_child():
    """A REAL spawn child error keeps the typed facts (no textual inference)."""
    import multiprocessing as mp

    from zemosaic import zemosaic_zegrid_mode as zz

    task = (
        None,
        None,
        "PATCH-HEADER",
        (8, 8),
        "/tmp/never_written_rgb.npy",
        "/tmp/never_written_support.npy",
        3,
        "frame_0742.fits",
    )
    meta: dict = {}
    previous = mp.get_start_method()
    mp.set_start_method("spawn", force=True)
    try:
        with pytest.raises(zpar.ParallelTaskError) as excinfo:
            zpar.pmap(
                zz._cell_cache_frame_worker,
                [task, task],
                2,
                initializer=_init_failing_prepare,
                meta=meta,
            )
    finally:
        mp.set_start_method(previous, force=True)
    err = excinfo.value
    assert err.worker == har.CACHE_WORKER_NAME
    assert isinstance(err.original, har.CachePreparationAllocationError)
    assert err.original.frame_index == 3
    assert err.original.stage == har.CACHE_STAGE_SOURCE_FRAME_PREPARE
    transfer = meta.get("pool_shutdown") or {}
    assert transfer.get("wait") is True
    assert transfer.get("completed") is True
    record = har.classify_cache_preparation_failure(err)
    assert record is not None
    assert record.failure.requested_bytes == INCIDENT_BYTES


# ---------------------------------------------------------------------------
# Product-level: real FITS corpus, REAL durable store, real cache workers
# ---------------------------------------------------------------------------

_DRIVER = r'''
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

GIB = 2 ** 30
import numpy as np
from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import gpu_readiness as zgr

(
    corpus, out, mode, receipt, target_spec, fail_frame, slow_cell, stop_after,
    inject_kind, pressure_after, commit_limited, pressure_clear_after, layout,
    commit_headroom_bytes,
) = sys.argv[1:15]
fail_frame = int(fail_frame)
stop_after = int(stop_after)
pressure_after = str(pressure_after) == "1"
commit_limited = str(commit_limited) == "1"
pressure_clear_after = int(pressure_clear_after)
commit_headroom_bytes = int(commit_headroom_bytes)
targets = {}
if target_spec.strip():
    for item in target_spec.split(","):
        key, fails = item.split(":")
        targets[key] = int(fails)

zz.zgpu.probe_gpu_backend = lambda: {
    "available": True,
    "device": "Fake Producer Recovery GPU",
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
    device_name="Fake Producer Recovery GPU",
    vram_total_bytes=8 * GIB,
    vram_free_bytes=8 * GIB,
)
zgr.read_vram_free_bytes = lambda device_index=0: 8 * GIB
_mem = {"bytes": 12 * GIB}
zz.available_memory_bytes = lambda: int(_mem["bytes"])


def _sim_observation():
    """TEST-ONLY documented host observation (no real swap/commit pressure)."""
    _marker_present = _inject_root.is_dir() and any(_inject_root.glob("*/a*"))
    if commit_limited and _marker_present:
        # TEST-ONLY simulation of the OBSERVED Windows commit-limit condition
        # (STATUS_COMMITMENT_LIMIT): physical RAM is plentiful, the OS commit
        # headroom is exhausted. No OS/pagefile change is made.
        _headroom = (
            int(commit_headroom_bytes)
            if commit_headroom_bytes > 0
            else 64 * 2 ** 20
        )
        _committed = 1 * GIB
        return zz.zho.windows_observation(
            total_ram_bytes=8 * GIB,
            available_bytes=8 * GIB,
            commit_limit_bytes=(
                _committed + int(zz.zho.COMMIT_RESERVE_BYTES) + _headroom
            ),
            committed_bytes=_committed,
            pagefile_present=True,
            swap_total_bytes=8 * GIB,
            swap_free_bytes=8 * GIB,
            source="test:simulated-windows-commit-limit",
        )
    _pressure_active = bool(pressure_after and _marker_present)
    if _pressure_active and pressure_clear_after > 0:
        # The pressure has CLEARED once this many Cells were consumed.
        _pressure_active = len(state["consumes"]) < int(pressure_clear_after)
    if _pressure_active:
        # ONGOING pressure witness: the OBSERVED available room is below the
        # physical reserve, so no credible capacity exists for a producer
        # re-increase. TEST-ONLY numbers; the strict RUN checkpoint source
        # (``available_memory_bytes``) is deliberately unchanged so the run
        # itself keeps executing and only the boundary decision is affected.
        return zz.zho.linux_observation(
            total_ram_bytes=8 * GIB,
            available_bytes=400 * 2 ** 20,
            commit_limit_bytes=40 * GIB,
            committed_bytes=8 * GIB,
            swap_total_bytes=0,
            swap_free_bytes=0,
            overcommit_mode=0,
            cgroup_ram_status=zz.zho.STATUS_UNLIMITED,
            cgroup_swap_status=zz.zho.STATUS_UNLIMITED,
            source="test:simulated-linux-no-headroom",
        )
    return zz.zho.linux_observation(
        total_ram_bytes=8 * GIB,
        available_bytes=min(int(_mem["bytes"]), 8 * GIB),
        commit_limit_bytes=40 * GIB,
        committed_bytes=8 * GIB,
        swap_total_bytes=8 * GIB,
        swap_free_bytes=8 * GIB,
        overcommit_mode=0,
        cgroup_ram_status=zz.zho.STATUS_UNLIMITED,
        cgroup_swap_status=zz.zho.STATUS_UNLIMITED,
        source="test:simulated-linux",
    )


zz.zho.collect_host_observation = _sim_observation
if commit_limited:
    # The simulated refusal class is Windows STATUS_COMMITMENT_LIMIT; make the
    # read-only commit-fact capture see the simulated Windows platform. TEST ONLY.
    zz.zho.current_platform = lambda: zz.zho.PLATFORM_WINDOWS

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
except Exception:  # pragma: no cover
    from numpy.core._exceptions import _ArrayMemoryError

_inject_root = Path(out) / "inject"
state = {
    "mode": mode,
    "consumes": [],
    "targets": dict(targets),
    "fail_frame": int(fail_frame),
    "inject_kind": str(inject_kind),
    "commits": 0,
    "slow_cell": str(slow_cell),
}


def _dump():
    Path(receipt).write_text(
        json.dumps(
            {
                **state,
                "markers": (
                    {
                        str(p.name): len(list(p.glob("a*")))
                        for p in sorted(_inject_root.glob("*"))
                    }
                    if _inject_root.is_dir()
                    else {}
                ),
            },
            sort_keys=True,
            default=str,
        )
    )


def _markers(cell):
    d = _inject_root / str(cell)
    return len(list(d.glob("a*"))) if d.is_dir() else 0


def _add_marker(cell):
    d = _inject_root / str(cell)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"a{time.time_ns()}_{os.getpid()}").write_text("x")


_real_consume = zz._consume_stack_cell


def _spy_consume(prepared, tile_size=None):
    cell = prepared.get("cell")
    cid = None if cell is None else str(getattr(cell, "cell_id", ""))
    state["consumes"].append(cid)
    _dump()
    if state["slow_cell"] and cid == state["slow_cell"]:
        # Deterministic producer/consumer overlap: the producer fails while
        # this VALID consume is in flight.
        time.sleep(2.0)
    return _real_consume(prepared, tile_size=tile_size)


zz._consume_stack_cell = _spy_consume

_real_worker = zz._cell_cache_frame_worker
_tasks_log = Path(out) / "tasks.log"


def _injecting_worker(task):
    cell_dir = Path(task[4]).parent.name
    idx = int(task[6])
    # Test-only witness of which (Cell, inner frame) pairs the REAL cache
    # workers prepared, across processes.
    with open(_tasks_log, "a", encoding="utf-8") as fh:
        fh.write(f"{cell_dir} {idx}\n")
    need = int(state["targets"].get(str(cell_dir), 0))
    if need > 0 and idx == int(state["fail_frame"]) and _markers(cell_dir) < need:
        _add_marker(cell_dir)
        _orig = zz._prepare_cell_source_frame

        if state["inject_kind"] == "science":
            def _boom(*a, **k):
                raise RuntimeError("cache science failure (not an allocation)")
        else:
            def _boom(*a, **k):
                raise _ArrayMemoryError((1920, 1080), np.dtype("float32"))

        zz._prepare_cell_source_frame = _boom
        try:
            return _real_worker(task)
        finally:
            zz._prepare_cell_source_frame = _orig
    return _real_worker(task)


zz._cell_cache_frame_worker = _injecting_worker

if mode == "join-failure":
    # Bounded NEGATIVE witness: the failing pool's shutdown/join raises, so the
    # transport can only report completed=False. TEST-ONLY. The REAL pool is
    # drained shortly after in a helper thread so the child pipes cannot keep
    # this subprocess alive; the product decision must already have treated the
    # join as UNVERIFIED (no cache cleanup, no retry).
    import concurrent.futures as _cf
    import threading as _threading

    _real_pool_shutdown = _cf.ProcessPoolExecutor.shutdown

    def _failing_shutdown(self, wait=True, *, cancel_futures=False):
        if _inject_root.is_dir() and any(_inject_root.glob("*/a*")):
            def _late_real_shutdown():
                time.sleep(0.25)
                try:
                    _real_pool_shutdown(
                        self, wait=True, cancel_futures=cancel_futures
                    )
                except Exception:
                    pass

            _threading.Thread(
                target=_late_real_shutdown, daemon=True
            ).start()
            raise RuntimeError("simulated pool join failure")
        return _real_pool_shutdown(
            self, wait=wait, cancel_futures=cancel_futures
        )

    _cf.ProcessPoolExecutor.shutdown = _failing_shutdown

if mode == "store-ambiguous":
    # The producer-origin recovery MUST use the SAME uncommitted proof: an
    # ambiguous store answer is terminal, never "not committed".
    _real_commit_record = zz.zrs.RunCellStore.commit_record

    def _ambiguous_commit_record(self, cell_id, attempt_id=None):
        if str(cell_id) in state["targets"] and _markers(str(cell_id)) > 0:
            raise zz.zrs.StoreFormatError(
                "ambiguous attempt for the target cell"
            )
        return _real_commit_record(self, cell_id, attempt_id)

    zz.zrs.RunCellStore.commit_record = _ambiguous_commit_record

if stop_after:
    import signal

    _real_commit = zz._gpu_durable_commit

    def _stop_after_commit(*a, **k):
        result = _real_commit(*a, **k)
        state["commits"] += 1
        _dump()
        if state["commits"] >= stop_after:
            # Hard crash AFTER the durable commits and BEFORE publication. The
            # driver owns its process group (start_new_session), so killing it
            # also reaps any forked cache worker that still holds a stdio pipe.
            if os.environ.get("ZE_CRASH_KILLPG") == "1":
                os.killpg(os.getpgid(0), signal.SIGKILL)
            os._exit(97)
        return result

    zz._gpu_durable_commit = _stop_after_commit

cfg = SimpleNamespace(
    zegrid_scheduler_mode="active",
    zegrid_durable_store_dir=str(Path(out) / "zegrid-durable"),
    zegrid_resume_mode=("auto" if mode == "resume" else "never"),
    zegrid_resume_run_id=None,
    zegrid_durable_store_budget_bytes=512 * 2 ** 20,
    zegrid_layout=str(layout),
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
state["manifest_ok"] = manifest_path.is_file()
if state["manifest_ok"]:
    manifest = json.loads(manifest_path.read_text())
    sched = manifest.get("r55_scheduler") or {}
    run = sched.get("run") or {}
    state["host_allocation_recovery"] = run.get("host_allocation_recovery")
    state["telemetry_recovery"] = (
        (manifest.get("r55_run_telemetry") or {}).get("host_allocation_recovery")
    )
    state["final_execution"] = run.get("final_execution")
    state["runtime_cache_workers"] = run.get("cache_workers_effective")
    state["runtime_cache_workers_by_cell"] = run.get(
        "cache_workers_effective_by_cell"
    )
    state["cache_worker_capacity"] = run.get("cache_worker_capacity")
    state["complete_cells"] = manifest.get("complete_cells")
    state["incomplete_cells"] = manifest.get("incomplete_cells")
_dump()
'''


def _diag_corpus(root: Path, hw=(512, 512)) -> Path:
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
            data = (base + idx + rng.normal(0.0, 0.5, (h, w))).astype(np.float32)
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
    path = tmp_path / "producer_recovery_driver.py"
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
    fail_frame: int = 2,
    slow_cell: str = "",
    stop_after: int = 0,
    inject_kind: str = "allocation",
    pressure_after: bool = False,
    commit_limited: bool = False,
    pressure_clear_after: int = 0,
    layout: str = "3x3",
    commit_headroom_bytes: int = 0,
):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env["ZE_CRASH_KILLPG"] = "1"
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
            str(int(fail_frame)),
            str(slow_cell),
            str(int(stop_after)),
            str(inject_kind),
            "1" if pressure_after else "0",
            "1" if commit_limited else "0",
            str(int(pressure_clear_after)),
            str(layout),
            str(int(commit_headroom_bytes)),
        ],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
        start_new_session=True,
    )


def _commits(store: Path) -> dict[str, dict]:
    return {
        str(payload["cell_id"]): payload
        for payload in (
            json.loads(p.read_text())
            for p in sorted((Path(store) / "commits").glob("*.json"))
        )
    }


def _hashes(store: Path) -> dict[str, str]:
    return {cid: str(p["payload_sha256"]) for cid, p in _commits(store).items()}


def _files(store: Path) -> dict[str, bytes]:
    return {
        p.name: p.read_bytes()
        for p in sorted((Path(store) / "commits").glob("*.json"))
    }


def _frames_by_cell(out: Path) -> dict[str, set[int]]:
    frames: dict[str, set[int]] = {}
    log = Path(out) / "tasks.log"
    if not log.is_file():
        return frames
    for line in log.read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        cell, index = parts
        frames.setdefault(cell, set()).add(int(index))
    return frames


def _reference(
    tmp_path: Path, corpus: Path, driver: Path, *, layout: str = "3x3"
) -> dict:
    out = tmp_path / "ref"
    proc = _run(
        driver, corpus, out, "reference", tmp_path / "ref.json", layout=layout
    )
    assert proc.returncode == 0, proc.stderr[-6000:]
    state = json.loads((tmp_path / "ref.json").read_text())
    return {
        "out": out,
        "state": state,
        "hashes": _hashes(out / "zegrid-durable"),
        "frames": _frames_by_cell(out),
    }


def _deep_cell(ref: dict, minimum: int = 4) -> str:
    """The consumed Cell with at least ``minimum`` source frames."""
    for cell in ref["state"]["consumes"]:
        if cell and len(ref["frames"].get(cell, ())) >= minimum:
            return cell
    raise AssertionError(f"no Cell with >= {minimum} frames: {ref['frames']}")


def _recovery_record(state: dict) -> dict:
    record = state.get("telemetry_recovery") or state.get(
        "host_allocation_recovery"
    )
    assert record is not None, state
    return record


def test_product_cache_worker_failure_recovers_with_fewer_workers(tmp_path):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "recover"
    receipt = tmp_path / "rec.json"
    proc = _run(
        driver, corpus, out, "recover", receipt, targets=f"{target}:1",
        fail_frame=3,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 1}, state
    record = _recovery_record(state)
    assert record["exhausted"] is False
    assert record["cpu_fallback"] is False
    assert record["attempts_used"] == 1
    attempts = record["attempts"]
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["origin"] == har.ORIGIN_CACHE_PREPARATION
    assert attempt["cell_id"] == target
    assert attempt["cache_stage"] == har.CACHE_STAGE_SOURCE_FRAME_PREPARE
    assert attempt["inner_frame_index"] == 3
    assert attempt["to_cache_workers"] < attempt["from_cache_workers"]
    assert record["cache_workers_by_cell"] == {target: attempt["to_cache_workers"]}
    # The REAL pool was drained and joined before the partial cache cleanup.
    shutdown = attempt["cache_pool_shutdown"] or {}
    assert shutdown.get("wait") is True and shutdown.get("completed") is True
    failure = attempt["failure"]
    assert failure["kind"] == har.KIND_NUMPY_ARRAY
    assert failure["requested_bytes"] == INCIDENT_BYTES
    assert tuple(failure["shape"]) == INCIDENT_SHAPE
    assert failure["dtype"] == "float32"
    # Distinct identities: outer staged unit vs inner frame.
    assert attempt["outer_unit_index"] is not None
    assert attempt["inner_frame_index"] != attempt["outer_unit_index"]
    # The retried Cell is consumed ONCE (no whole-wave scientific rerun) and the
    # admitted worker depth of the run is NOT permanently lowered.
    assert state["consumes"].count(target) == 1
    assert int(state["final_execution"]["workers_per_unit"]) == int(
        attempt["from_cache_workers"]
    )
    # The product diagnostics keep the SAME origin/stage and a BALANCED ledger
    # (no hanging futures, no double release) for the failed attempt.
    diag = json.loads((out / "zegrid_gpu_failure.json").read_text())
    assert diag["category"] == "host_allocation_failure"
    assert (diag["extra"].get("ledger") or {}).get("balanced") is True
    prepared = diag["extra"]["cache_preparation"]
    assert prepared["transported"] is True
    assert prepared["pool_shutdown"]["completed"] is True
    assert prepared["outer_unit_index"] != prepared["inner_frame_index"]
    # Byte parity with the unpressured reference at the same science/geometry.
    assert _hashes(out / "zegrid-durable") == ref["hashes"]


def test_two_failures_use_two_decreasing_steps_then_succeed(tmp_path):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "two"
    receipt = tmp_path / "two.json"
    proc = _run(
        driver, corpus, out, "recover", receipt, targets=f"{target}:2",
        fail_frame=3,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 2}, state
    record = _recovery_record(state)
    assert record["attempts_used"] == 2
    assert record["retries_by_cell"] == {target: 2}
    steps = [
        (item["from_cache_workers"], item["to_cache_workers"])
        for item in record["attempts"]
    ]
    assert steps[0][0] > steps[0][1] >= steps[1][1]
    assert steps[1][0] == steps[0][1]  # the second step starts where the 1st ended
    assert steps[1][1] == 1  # the floor is reachable
    assert state["consumes"].count(target) == 1
    assert _hashes(out / "zegrid-durable") == ref["hashes"]


def test_three_failures_are_terminal_without_cpu_fallback(tmp_path):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "exhaust"
    receipt = tmp_path / "exhaust.json"
    proc = _run(
        driver, corpus, out, "recover", receipt, targets=f"{target}:3",
        fail_frame=3,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 3}, state
    assert state["exception_type"] == "_R55RunRefused"
    recovery = (state.get("exception_record") or {}).get(
        "host_allocation_recovery"
    ) or {}
    assert recovery.get("exhausted") is True
    assert recovery.get("retry_eligible") is False
    assert recovery.get("allocation_origin") == har.ORIGIN_CACHE_PREPARATION
    assert recovery.get("retries_by_cell") == {target: 2}
    assert recovery.get("reason") == "cache_worker_floor_or_quota"
    # Exactly initial + 2 retries, never a third automatic retry.
    assert len(recovery.get("attempts") or []) == 2
    # No CPU fallback, no partial manifest publication.
    assert (state.get("exception_record") or {}).get("cpu_fallback") is False
    assert not (out / "zegrid_manifest.json").exists()


def test_non_allocation_cache_failure_is_never_retried(tmp_path):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "science"
    receipt = tmp_path / "science.json"
    proc = _run(
        driver,
        corpus,
        out,
        "recover",
        receipt,
        targets=f"{target}:1",
        fail_frame=3,
        inject_kind="science",
    )
    # A non-allocation producer failure keeps the historical terminal path
    # (bounded refusal / conserved results). What matters here: NO host-
    # allocation retry is ever attempted for it.
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 1}
    record = state.get("telemetry_recovery") or {}
    assert not (record.get("attempts") or []), record
    assert record.get("attempts_used", 0) == 0
    # The science failure is NOT a host-allocation origin.
    diagnostics = out / "zegrid_gpu_failure.json"
    assert diagnostics.is_file()
    failure = json.loads(diagnostics.read_text())
    assert failure["category"] == "producer_error"
    assert (failure.get("extra") or {}).get("host_allocation") is None
    assert (failure.get("extra") or {}).get("cache_preparation") is None


def test_producer_origin_store_ambiguity_is_terminal_and_never_retried(
    tmp_path,
):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "store_ambiguous"
    receipt = tmp_path / "store_ambiguous.json"
    proc = _run(
        driver,
        corpus,
        out,
        "store-ambiguous",
        receipt,
        targets=f"{target}:1",
        fail_frame=3,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 1}
    assert state["exception_type"] == "_R55RunRefused"
    record = state.get("exception_record") or {}
    assert record.get("cpu_fallback") is False
    recovery = record.get("host_allocation_recovery") or {}
    assert recovery.get("exhausted") is True
    assert recovery.get("retry_eligible") is False
    assert recovery.get("reason") == "store_state_ambiguous"
    assert recovery.get("store_error_type") == "StoreFormatError"
    assert recovery.get("allocation_origin") == har.ORIGIN_CACHE_PREPARATION
    # No retry, no second cache build, no commit for the ambiguous Cell.
    assert not (recovery.get("attempts") or [])
    assert state["consumes"].count(target) == 0
    store = out / "zegrid-durable"
    assert not list((store / "commits").glob(f"{target}__*.json"))
    # Every earlier durable commit stays valid.
    assert _files(store)


def test_late_valid_consumer_commit_is_preserved_when_the_producer_fails(
    tmp_path,
):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    cells = [c for c in ref["state"]["consumes"] if c]
    first, second = cells[0], cells[1]
    assert 1 in ref["frames"].get(second, ()), ref["frames"]

    out = tmp_path / "late"
    receipt = tmp_path / "late.json"
    proc = _run(
        driver,
        corpus,
        out,
        "recover",
        receipt,
        targets=f"{second}:1",
        fail_frame=1,
        slow_cell=first,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    record = _recovery_record(state)
    retried_cells = {item["cell_id"] for item in record["attempts"]}
    assert retried_cells == {second}, record
    # The first Cell's VALID durable result is retained byte for byte and it is
    # never re-consumed/re-run.
    assert state["consumes"].count(first) == 1
    assert state["consumes"].count(second) == 1
    # The retained commit carries the SAME payload (hash + bytes) as the
    # unpressured reference; only the run-scoped metadata (run_id/created_ns)
    # differs, which is not payload identity.
    ref_commits = _commits(ref["out"] / "zegrid-durable")
    out_commits = _commits(out / "zegrid-durable")
    assert out_commits[first]["payload_sha256"] == ref_commits[first]["payload_sha256"]
    assert out_commits[first]["logical_bytes"] == ref_commits[first]["logical_bytes"]
    assert _hashes(out / "zegrid-durable") == ref["hashes"]


def test_partial_durable_resume_recovers_a_pending_cell_and_keeps_prior_bytes(
    tmp_path,
):
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)

    out = tmp_path / "partial"
    store = out / "zegrid-durable"
    proc = _run(
        driver, corpus, out, "write-partial", tmp_path / "partial.json",
        stop_after=2,
    )
    # A hard crash (SIGKILL of its own process group) AFTER the durable commits.
    assert proc.returncode != 0, proc.stderr[-8000:]
    partial_state = json.loads((tmp_path / "partial.json").read_text())
    assert partial_state["commits"] == 2
    before_files = _files(store)
    assert len(before_files) == 2, before_files
    before_hashes = _hashes(store)

    pending_target = None
    # The LAST pending Cell: the crash stopped the sequential producer shortly
    # after the second commit, so this Cell cannot have a complete cache and a
    # real cache rebuild (with the real worker pool) is required.
    for cell in reversed([c for c in ref["state"]["consumes"] if c]):
        if not list((store / "commits").glob(f"{cell}__*.json")):
            pending_target = cell
            break
    assert pending_target, "no pending cell found"

    receipt = tmp_path / "resume.json"
    proc2 = _run(
        driver, corpus, out, "resume", receipt, targets=f"{pending_target}:1",
        fail_frame=0,
    )
    assert proc2.returncode == 0, proc2.stderr[-10000:]
    state = json.loads(receipt.read_text())
    assert state["markers"] == {pending_target: 1}
    record = _recovery_record(state)
    assert record["exhausted"] is False
    assert [item["cell_id"] for item in record["attempts"]] == [pending_target]
    assert record["attempts"][0]["origin"] == har.ORIGIN_CACHE_PREPARATION
    # Previous durable commits are byte-identical, all target contributors kept.
    after_files = _files(store)
    for name, data in before_files.items():
        assert after_files[name] == data, name
    assert _hashes(store) == ref["hashes"]
    assert set(before_hashes) <= set(_hashes(store))
    assert (store / "gauge.json").is_file()
    assert (store / "geometry.json").is_file()

    # R2: the STAGED (resume) batch that runs AFTER the retry must size its
    # ledger ceiling with the ADMITTED worker ceiling (not the reduced effective
    # count), priced with the real frozen per-Cell geometry. This is where a
    # later boundary re-increase must remain inside the ceiling.
    capacity = state.get("cache_worker_capacity")
    assert capacity, state
    ceiling = int(record["cpu_worker_ceiling"])
    channels = int(record["attempts"][0]["fresh"]["producer_channels"])
    px_max = 0
    for payload in _commits(store).values():
        meta = (payload.get("payload_meta") or {}).get("record") or {}
        hw = meta.get("patch_shape_hw")
        if hw:
            px_max = max(px_max, int(hw[0]) * int(hw[1]))
    assert px_max > 1
    assert int(capacity["admitted_workers"]) == ceiling
    assert int(capacity["override_workers"]) < ceiling
    assert int(capacity["producer_price_ceiling_bytes"]) == _producer_price(
        px_max, ceiling, channels
    )
    # Discriminating: pricing at the REDUCED count would be a different number,
    # so this assertion fails with the pre-R2 sizing.
    assert int(capacity["producer_price_ceiling_bytes"]) != _producer_price(
        px_max, int(capacity["override_workers"]), channels
    )
    assert int(capacity["host_budget_bytes"]) >= int(
        capacity["producer_price_ceiling_bytes"]
    )


def _boundary_steps(record: dict) -> list[tuple[str, int, int]]:
    return [
        (
            str(item.get("decision")),
            int(item.get("effective_workers_before")),
            int(item.get("effective_workers_after")),
        )
        for item in (record.get("cpu_worker_boundaries") or [])
    ]


def test_cpu_worker_reduction_recovers_per_cell_and_is_never_permanent(tmp_path):
    """One rung per successful Cell; held while pressed; recovers later.

    The CPU cache worker count is a runtime knob. The failed Cell retries with
    strictly fewer workers (never growing inside itself). At EACH following Cell
    boundary the existing admission model is re-evaluated and at most ONE
    existing ladder rung is recovered, never above the admitted ceiling, and the
    admitted plan identity is never rewritten.
    """
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    # A 4x4 grid leaves several later Cells after the deep retried Cell, so the
    # per-Cell boundary can take SEVERAL one-rung steps up to the ceiling.
    ref = _reference(tmp_path, corpus, driver, layout="4x4")
    target = _deep_cell(ref)

    # (a) released pressure: successive boundaries recover to the admitted ceiling.
    out = tmp_path / "adaptive"
    receipt = tmp_path / "adaptive.json"
    proc = _run(
        driver, corpus, out, "recover", receipt, targets=f"{target}:1",
        fail_frame=3, layout="4x4",
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    record = _recovery_record(state)
    attempt = record["attempts"][0]
    reduced = int(attempt["to_cache_workers"])
    ceiling = int(record["cpu_worker_ceiling"])
    assert reduced < ceiling
    assert record["cpu_worker_within_cell_growth"] is False
    steps = _boundary_steps(record)
    raises = [s for s in steps if s[0] == "raise_one_rung"]
    # 3 -> 4 -> 5 -> 6 (the admitted ceiling is 6 on this host); each step is ONE
    # rung, never more, and never above the ceiling.
    assert raises, steps
    assert [r[2] for r in raises] == list(
        range(reduced + 1, min(ceiling, reduced + len(raises)) + 1)
    )
    assert all(r[2] - r[1] == 1 for r in raises), raises
    assert all(r[2] <= ceiling for r in raises), raises
    assert max(r[2] for r in raises) == ceiling
    assert record["cpu_worker_effective"] == ceiling
    # The REAL per-Cell RUN evidence follows the boundary decisions.
    by_cell = {
        str(k): int(v)
        for k, v in (state.get("runtime_cache_workers_by_cell") or {}).items()
    }
    assert by_cell, state
    assert min(by_cell.values()) == reduced + 1
    assert max(by_cell.values()) == ceiling
    # The ADMITTED mapping/plan identity keeps the ceiling.
    assert int(state["final_execution"]["workers_per_unit"]) == ceiling
    assert _hashes(out / "zegrid-durable") == ref["hashes"]
    # No committed Cell is ever executed twice.
    nonempty = [c for c in state["consumes"] if c]
    assert len(nonempty) == len(set(nonempty))

    # (b) sustained pressure: every boundary holds and the count stays lower.
    out2 = tmp_path / "still_pressed"
    receipt2 = tmp_path / "still_pressed.json"
    proc2 = _run(
        driver, corpus, out2, "recover", receipt2, targets=f"{target}:1",
        fail_frame=3, pressure_after=True, layout="4x4",
    )
    assert proc2.returncode == 0, proc2.stderr[-8000:]
    state2 = json.loads(receipt2.read_text())
    record2 = _recovery_record(state2)
    reduced2 = int(record2["attempts"][0]["to_cache_workers"])
    steps2 = _boundary_steps(record2)
    assert steps2 and all(s[0] == "hold" for s in steps2), steps2
    assert all(s[2] == reduced2 for s in steps2), steps2
    assert record2["cpu_worker_effective"] == reduced2
    by_cell2 = (state2.get("runtime_cache_workers_by_cell") or {})
    assert by_cell2 and set(int(v) for v in by_cell2.values()) == {reduced2}
    assert int(state2["final_execution"]["workers_per_unit"]) == int(
        record2["cpu_worker_ceiling"]
    )
    assert _hashes(out2 / "zegrid-durable") == ref["hashes"]

    # (c) pressure HELD at first, then CLEARED: a later boundary recovers.
    out3 = tmp_path / "clears_later"
    receipt3 = tmp_path / "clears_later.json"
    clear_after = list(ref["state"]["consumes"]).index(target) + 3
    proc3 = _run(
        driver, corpus, out3, "recover", receipt3, targets=f"{target}:1",
        fail_frame=3, pressure_after=True, pressure_clear_after=clear_after,
        layout="4x4",
    )
    assert proc3.returncode == 0, proc3.stderr[-8000:]
    state3 = json.loads(receipt3.read_text())
    record3 = _recovery_record(state3)
    steps3 = _boundary_steps(record3)
    assert any(s[0] == "hold" for s in steps3), steps3
    assert any(s[0] == "raise_one_rung" for s in steps3), steps3
    first_hold = next(i for i, s in enumerate(steps3) if s[0] == "hold")
    later_raise = next(
        (
            s
            for s in steps3[first_hold + 1 :]
            if s[0] == "raise_one_rung"
        ),
        None,
    )
    assert later_raise is not None, steps3
    assert later_raise[2] == reduced + 1
    assert record3["cpu_worker_effective"] > reduced
    assert _hashes(out3 / "zegrid-durable") == ref["hashes"]


def test_commit_limited_host_refuses_the_retry_without_guarantee(tmp_path):
    """An OS COMMIT limit is respected: no loan assertion, no guaranteed run.

    Simulated TEST-ONLY Windows observation (physical RAM plentiful, commit
    headroom exhausted). The reduced producer footprint is re-checked against
    the FRESH commit headroom; when it does not fit, the retry is refused
    instead of attempted.
    """
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "commit_limited"
    receipt = tmp_path / "commit_limited.json"
    proc = _run(
        driver, corpus, out, "recover", receipt, targets=f"{target}:1",
        fail_frame=3, commit_limited=True,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 1}
    assert state["exception_type"] == "_R55RunRefused"
    record = state.get("exception_record") or {}
    assert record.get("cpu_fallback") is False
    recovery = record.get("host_allocation_recovery") or {}
    assert recovery.get("allocation_origin") == har.ORIGIN_CACHE_PREPARATION
    assert recovery.get("exhausted") is True
    assert recovery.get("retry_eligible") is False
    assert recovery.get("reason") == "cache_producer_does_not_fit_fresh_capacity"
    assert recovery.get("commit_gate_used") is True
    # The planned reduction is strictly smaller than the admitted count.
    assert 1 <= int(recovery.get("cache_workers")) < 6
    assert int(recovery.get("producer_owner_bytes")) > int(
        recovery.get("hard_capacity_bytes")
    )
    # No retry was executed at all (no second cache build, no commit).
    assert not (recovery.get("attempts") or [])
    assert not list(
        (out / "zegrid-durable" / "commits").glob(f"{target}__*.json")
    )
    # The failure diagnostics keep the observed commit facts and the honest
    # rationale (no unconditional loan, no guaranteed success).
    diagnostics = out / "zegrid_gpu_failure.json"
    assert diagnostics.is_file()
    failure = json.loads(diagnostics.read_text())
    host_alloc = failure["extra"]["host_allocation"]
    observation = host_alloc["host_observation_at_failure"]
    assert observation["commit_headroom_status"] == "measured"
    assert observation["commit_headroom_bytes"] is not None
    assert observation["read_only_observation_status"] == "fresh_sample"
    rationale = host_alloc["commit_limit_rationale"]
    assert rationale["possible_os_commit_limit"] is True
    assert rationale["unconditional_overhead_loan"] is False
    assert rationale["success_guaranteed"] is False
    assert rationale["private_commit_per_child_measured"] is False


def test_unverified_pool_join_blocks_cleanup_and_retry(tmp_path):
    """No cleanup and no retry while a failed child may still be writing.

    TEST-ONLY: the failing pool's shutdown/join raises, so the transport reports
    `completed=False`. The failing Cell's cache must survive (never wiped) and
    the episode must be terminal with `pool_join_unverified`.
    """
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "join_failure"
    receipt = tmp_path / "join_failure.json"
    proc = _run(
        driver, corpus, out, "join-failure", receipt, targets=f"{target}:1",
        fail_frame=3,
    )
    assert proc.returncode != 0
    state = json.loads(receipt.read_text())
    assert state["markers"] == {target: 1}
    assert state["exception_type"] == "_R55RunRefused"
    record = state.get("exception_record") or {}
    assert record.get("cpu_fallback") is False
    recovery = record.get("host_allocation_recovery") or {}
    assert recovery.get("allocation_origin") == har.ORIGIN_CACHE_PREPARATION
    assert recovery.get("exhausted") is True
    assert recovery.get("retry_eligible") is False
    assert recovery.get("reason") == "pool_join_unverified"
    assert recovery.get("pool_join_verified") is False
    assert recovery.get("cache_pool_shutdown", {}).get("completed") is False
    # No retry attempt record and no commit for the Cell.
    assert not (recovery.get("attempts") or [])
    assert not list(
        (out / "zegrid-durable" / "commits").glob(f"{target}__*.json")
    )
    # The failing Cell's partial cache was NOT wiped (a child may still write).
    matches = [
        p
        for p in (out / "zegrid-cache").rglob(target)
        if p.is_dir()
    ]
    assert matches, list((out / "zegrid-cache").rglob("*"))
    assert any(m.glob("frame_*_rgb.npy") for m in matches), matches


def _producer_price(px: int, workers: int, channels: int = 3) -> int:
    """The RUN producer-cost expression (same as _producer_host_reserve)."""
    return max(
        int(
            rcontract.cache_per_cell_bytes(
                int(rcontract.PROCESS_BASELINE_BYTES),
                int(workers),
                int(zpar.cache_footprint_bytes(int(px))),
            )
        ),
        2 * int(px) * (int(channels) * 4 + 1),
    )


def test_retry_price_equals_the_run_cost_and_gates_on_the_real_geometry(
    tmp_path,
):
    """F1: the fresh producer/commit gate prices the ACTUAL retried Cell.

    * the published `producer_owner_bytes` equals the RUN producer cost for the
      same Cell patch geometry and the same reduced worker count (no 1-px, no
      corpus-max substitution for the retried Cell);
    * a commit headroom BETWEEN the old (1-px) wrong price and the real price
      refuses the retry BEFORE execution — the exact class the wrong price let
      through.
    """
    corpus = _diag_corpus(tmp_path)
    driver = _driver(tmp_path)
    ref = _reference(tmp_path, corpus, driver)
    target = _deep_cell(ref)

    out = tmp_path / "price_equality"
    receipt = tmp_path / "price_equality.json"
    proc = _run(
        driver, corpus, out, "recover", receipt, targets=f"{target}:1",
        fail_frame=3,
    )
    assert proc.returncode == 0, proc.stderr[-8000:]
    state = json.loads(receipt.read_text())
    record = _recovery_record(state)
    attempt = record["attempts"][0]
    fresh = attempt["fresh"]
    workers = int(attempt["to_cache_workers"])
    channels = int(fresh["producer_channels"])
    # R4 anchor: the geometry must match the DURABLE COMMIT's patch dims (an
    # independent artifact), not the telemetry field it is compared to.
    commit = _commits(out / "zegrid-durable")[target]
    patch_hw = (commit.get("payload_meta") or {}).get("record", {}).get(
        "patch_shape_hw"
    )
    assert patch_hw, commit
    px = int(patch_hw[0]) * int(patch_hw[1])
    assert px > 1
    assert int(fresh["producer_patch_area_px"]) == px, fresh
    expected = _producer_price(px, workers, channels)
    assert int(fresh["producer_owner_bytes"]) == expected, fresh
    assert fresh["origin"] == har.ORIGIN_CACHE_PREPARATION
    # The old (wrong) 1-pixel price is strictly BELOW the real one.
    wrong = _producer_price(1, workers, channels)
    assert wrong < expected

    # R1: no phantom (empty-key) per-Cell entry and no phantom boundary record.
    by_cell = state.get("runtime_cache_workers_by_cell") or {}
    assert by_cell and "" not in by_cell
    assert all(str(key) for key in by_cell)
    boundaries = record.get("cpu_worker_boundaries") or []
    assert boundaries
    for boundary in boundaries:
        assert (boundary.get("fresh") or {}).get(
            "pricing_source"
        ) == "next_cell_plan_patch_area", boundary

    headroom = (wrong + expected) // 2
    out2 = tmp_path / "price_gate"
    receipt2 = tmp_path / "price_gate.json"
    proc2 = _run(
        driver, corpus, out2, "recover", receipt2, targets=f"{target}:1",
        fail_frame=3, commit_limited=True, commit_headroom_bytes=headroom,
    )
    assert proc2.returncode != 0
    state2 = json.loads(receipt2.read_text())
    assert state2["markers"] == {target: 1}
    assert state2["exception_type"] == "_R55RunRefused"
    recovery = (state2.get("exception_record") or {}).get(
        "host_allocation_recovery"
    ) or {}
    assert recovery.get("reason") == "cache_producer_does_not_fit_fresh_capacity"
    assert recovery.get("commit_gate_used") is True
    assert int(recovery.get("producer_owner_bytes")) == expected
    assert int(recovery.get("producer_patch_area_px")) == px
    assert int(recovery.get("hard_capacity_bytes")) == int(headroom)
    # The guard fired on the REAL price, i.e. between the old wrong price and it.
    assert int(recovery.get("producer_owner_bytes")) > int(
        recovery.get("hard_capacity_bytes")
    ) > wrong
    # No retry was executed and no commit exists for the Cell.
    assert not (recovery.get("attempts") or [])
    assert not list(
        (out2 / "zegrid-durable" / "commits").glob(f"{target}__*.json")
    )


def test_vetoed_cache_dir_refuses_reentry_before_reuse_or_wipe(tmp_path):
    """F3: same-process re-entry on an unverified-join directory fails closed.

    No reuse check, no wipe, no new pool, no bytes touched: a child from the
    unjoined pool may still be writing. The veto is NOT cleared by asking again.
    """
    from types import SimpleNamespace

    from zemosaic import zemosaic_zegrid_mode as zz

    cache_dir = tmp_path / "zegrid-cache" / "r0001c0001"
    cache_dir.mkdir(parents=True)
    sentinel = cache_dir / "PARTIAL_MARKER.bin"
    sentinel.write_bytes(b"partial-bytes")
    partial = cache_dir / "frame_0003_rgb.npy"
    partial.write_bytes(b"unjoined-child-may-still-write")

    zz._CACHE_JOIN_UNVERIFIED_DIRS.add(str(cache_dir))
    calls = {"pmap": 0}
    real_pmap = zz.zpar.pmap

    def _counting_pmap(*a, **k):
        calls["pmap"] += 1
        return real_pmap(*a, **k)

    zz.zpar.pmap = _counting_pmap
    try:
        with pytest.raises(har.CacheDirJoinUnverifiedError) as excinfo:
            zz._build_one_cell_cache(
                None,
                None,
                SimpleNamespace(cell_id="r0001c0001"),
                None,
                None,
                cache_dir,
            )
        # A second re-entry must still refuse (the veto is not cleared).
        with pytest.raises(har.CacheDirJoinUnverifiedError):
            zz._build_one_cell_cache(
                None,
                None,
                SimpleNamespace(cell_id="r0001c0001"),
                None,
                None,
                cache_dir,
            )
    finally:
        zz.zpar.pmap = real_pmap
        zz._CACHE_JOIN_UNVERIFIED_DIRS.discard(str(cache_dir))

    assert str(cache_dir) in str(excinfo.value.cache_dir)
    assert calls["pmap"] == 0
    assert sentinel.read_bytes() == b"partial-bytes"
    assert partial.read_bytes() == b"unjoined-child-may-still-write"
