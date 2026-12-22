"""ZM-ZEGRID-MIXED-SCALES-20261222 — REWORK-9 (Lot 2) tests.

Real-process verification (by actual child PIDs) of:
1. ``pmap`` ``KeyboardInterrupt`` bounded teardown (no orphan pool children,
   no serial fallback, ``ZM-M33-DRAIN-DURABLE`` preserved on ``Exception``).
2. ``pmap_reserved`` ``KeyboardInterrupt`` bounded teardown (no ``wait=True``
   hang in ``finally``).
3. ``measure_frames`` ``KeyboardInterrupt`` propagation (no sequential
   fallback).
4. ``ParentWatchdog`` installed inside ``pmap`` / ``pmap_reserved`` child
   processes (abrupt ``SIGKILL`` of parent -> grandchildren self-exit).
5. ``ZeMosaicQtWorker.stop`` / ``_terminate_process_tree`` cleans up the
   worker + descendant process tree (forced and escalated graceful stops).
6. ``pmap`` ``future_to_index`` O(K) collection order & ``ParallelTaskError`` /
   ``ResultConsumeError`` drain regression.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import parallel as zpar
from zemosaic.core.zegrid import relative_photometry as rp


# ---------------------------------------------------------------------------
# Helpers & module-level picklable workers
# ---------------------------------------------------------------------------

def _pid_alive(pid: int) -> bool:
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running():
            return False
        return proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _wait_pids_dead(pids: list[int], timeout_s: float = 8.0) -> list[int]:
    deadline = time.monotonic() + float(timeout_s)
    alive = [int(p) for p in pids]
    while alive and time.monotonic() < deadline:
        alive = [p for p in alive if _pid_alive(p)]
        if alive:
            time.sleep(0.05)
    return [p for p in alive if _pid_alive(p)]


def _force_kill_pids(pids: list[int]) -> None:
    for p in pids:
        try:
            psutil.Process(int(p)).kill()
        except Exception:
            pass


def _slow_pid_worker(payload):
    pid_dir_str, idx = payload
    pid_dir = Path(pid_dir_str)
    (pid_dir / f"worker_{os.getpid()}_{idx}.pid").write_text(
        str(os.getpid()), encoding="utf-8"
    )
    for _ in range(150):  # 15s total if uninterrupted
        time.sleep(0.1)
    return int(idx)


def _slow_measure_decode(desc):
    pid_dir = Path(desc.source_path)
    fid = str(desc.frame_id.logical_path)
    (pid_dir / f"decode_{fid}_{os.getpid()}.pid").write_text(
        str(os.getpid()), encoding="utf-8"
    )
    if fid == "f00.fits":
        time.sleep(0.05)
    else:
        for _ in range(120):  # 12s total if uninterrupted
            time.sleep(0.1)
    return np.full((64, 64, 3), 900.0, dtype=np.float32)


def _varied_delay_worker(payload):
    idx, fail_idx = payload
    if fail_idx is not None and int(idx) == int(fail_idx):
        time.sleep(0.02)
        raise ValueError(f"boom at {idx}")
    # Reverse duration so later indices finish BEFORE index 0
    time.sleep(0.01 * max(1, 10 - (int(idx) % 10)))
    return int(idx) * 10


def _read_pids(pid_dir: Path, pattern: str = "*.pid") -> list[int]:
    out: set[int] = set()
    for p in pid_dir.glob(pattern):
        try:
            val = int(p.read_text(encoding="utf-8").strip())
            if val > 0:
                out.add(val)
        except Exception:
            pass
    return sorted(out)


# ---------------------------------------------------------------------------
# 1. pmap KeyboardInterrupt bounded cleanup
# ---------------------------------------------------------------------------

def test_pmap_keyboard_interrupt_cleans_up_children_bounded(tmp_path):
    assert not zpar._parent_is_daemonic()
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    tasks = [(str(pid_dir), i) for i in range(6)]
    meta: dict = {}

    def _observe():
        if len(_read_pids(pid_dir)) >= 2:
            raise KeyboardInterrupt("simulated user interrupt")

    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt, match="simulated user interrupt"):
            zpar.pmap(
                _slow_pid_worker,
                tasks,
                workers=2,
                meta=meta,
                observe=_observe,
                observe_interval_s=0.05,
                serial_fallback=True,
            )
        elapsed = time.perf_counter() - t0
        pids = _read_pids(pid_dir)
        assert len(pids) >= 2
        assert elapsed < 5.0, f"pmap interrupt took {elapsed:.2f}s"
        assert _wait_pids_dead(pids, timeout_s=2.0) == []
        assert meta["executor"] == "process"
        assert meta["fallback"] is False
        assert meta["pool_shutdown"]["aborted_on_interrupt"] is True
        assert meta["pool_shutdown"]["wait"] is False
        assert meta["pool_shutdown"]["cancel_futures"] is True
    finally:
        _force_kill_pids(_read_pids(pid_dir))


# ---------------------------------------------------------------------------
# 2. pmap_reserved KeyboardInterrupt bounded cleanup
# ---------------------------------------------------------------------------

def test_pmap_reserved_keyboard_interrupt_cleans_up_children_bounded(tmp_path):
    assert not zpar._parent_is_daemonic()
    pid_dir = tmp_path / "pids_resv"
    pid_dir.mkdir()
    tasks = [(str(pid_dir), i) for i in range(6)]
    reservations = [100] * len(tasks)
    meta: dict = {}

    def _heartbeat():
        if len(_read_pids(pid_dir)) >= 2:
            raise KeyboardInterrupt("simulated reserved interrupt")

    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt, match="simulated reserved interrupt"):
            zpar.pmap_reserved(
                _slow_pid_worker,
                tasks,
                reservations,
                shared_bytes=0,
                decision_budget_bytes=1000,
                workers=2,
                meta=meta,
                heartbeat=_heartbeat,
                heartbeat_interval_s=0.08,
                serial_fallback=True,
            )
        elapsed = time.perf_counter() - t0
        pids = _read_pids(pid_dir)
        assert len(pids) >= 2
        assert elapsed < 5.0, f"pmap_reserved interrupt took {elapsed:.2f}s"
        assert _wait_pids_dead(pids, timeout_s=2.0) == []
        assert meta["executor"] == "process"
        assert meta["pool_shutdown"]["aborted_on_interrupt"] is True
        assert meta["pool_shutdown"]["wait"] is False
    finally:
        _force_kill_pids(_read_pids(pid_dir))


# ---------------------------------------------------------------------------
# 3. measure_frames KeyboardInterrupt propagates without serial fallback
# ---------------------------------------------------------------------------

def test_measure_frames_keyboard_interrupt_no_serial_fallback(tmp_path):
    pid_dir = tmp_path / "measure_pids"
    pid_dir.mkdir()
    descs = [
        zg.FrameDescriptor(
            frame_id=zg.FrameId(f"f{i:02d}.fits"),
            source_path=str(pid_dir),
            shape_hw=(64, 64),
            wcs_header="",
            header_sha256="",
            instrument="",
        )
        for i in range(10)  # >= MIN_PARALLEL_FRAMES (8)
    ]

    def _on_progress(msg, _extra, _lvl):
        raise KeyboardInterrupt("abort during measure_frames")

    t0 = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt, match="abort during measure_frames"):
            rp.measure_frames(
                descs,
                _slow_measure_decode,
                progress_callback=_on_progress,
                workers=2,
            )
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0, f"measure_frames fell back to serial ({elapsed:.2f}s)"
        # Only a subset of frames started; definitely NOT all 10 run serially
        marker_files = list(pid_dir.glob("decode_*.pid"))
        assert len(marker_files) < 10
        pids = _read_pids(pid_dir, "decode_*.pid")
        assert _wait_pids_dead(pids, timeout_s=2.0) == []
    finally:
        _force_kill_pids(_read_pids(pid_dir, "decode_*.pid"))


# ---------------------------------------------------------------------------
# 4. ParentWatchdog inside pmap child processes on abrupt parent SIGKILL
# ---------------------------------------------------------------------------

def test_pmap_worker_parent_watchdog_exits_when_parent_dies(tmp_path):
    pid_dir = tmp_path / "watchdog_pids"
    pid_dir.mkdir()
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    script = f"""
import os, sys, time
from pathlib import Path
sys.path.insert(0, {repo_src!r})
from zemosaic.core.zegrid import parallel as zpar

def _child_sleep(arg):
    d, idx = arg
    Path(d, f"gc_{{os.getpid()}}_{{idx}}.pid").write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(30.0)
    return idx

if __name__ == "__main__":
    zpar.pmap(_child_sleep, [({str(pid_dir)!r}, 0), ({str(pid_dir)!r}, 1)], workers=2)
"""
    # Note: _child_sleep must be importable for spawn, or inherited for fork;
    # putting it in a temporary module file works for BOTH fork and spawn.
    helper_mod = tmp_path / "watchdog_helper.py"
    helper_mod.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "def child_sleep(arg):\n"
        "    d, idx = arg\n"
        "    Path(d, f'gc_{os.getpid()}_{idx}.pid').write_text(str(os.getpid()), encoding='utf-8')\n"
        "    time.sleep(30.0)\n"
        "    return idx\n",
        encoding="utf-8",
    )
    runner = (
        f"import sys; sys.path.insert(0, {repo_src!r}); sys.path.insert(0, {str(tmp_path)!r}); "
        f"from zemosaic.core.zegrid import parallel as zpar; "
        f"from watchdog_helper import child_sleep; "
        f"zpar.pmap(child_sleep, [({str(pid_dir)!r}, 0), ({str(pid_dir)!r}, 1)], workers=2)"
    )
    del script
    parent = subprocess.Popen([sys.executable, "-c", runner])
    grandchild_pids: list[int] = []
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            grandchild_pids = _read_pids(pid_dir, "gc_*.pid")
            if len(grandchild_pids) >= 2:
                break
            time.sleep(0.05)
        assert len(grandchild_pids) == 2, f"grandchildren did not start: {grandchild_pids}"
        assert all(_pid_alive(p) for p in grandchild_pids)

        # Abrupt parent death (SIGKILL -> parent pmap finally/except never runs)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5.0)

        # ParentWatchdog (poll_interval=0.5s) in each child must terminate them
        survivors = _wait_pids_dead(grandchild_pids, timeout_s=8.0)
        assert survivors == [], f"orphan grandchildren survived parent SIGKILL: {survivors}"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=2.0)
        _force_kill_pids(grandchild_pids)


# ---------------------------------------------------------------------------
# 5. ZeMosaicQtWorker.stop() + _terminate_process_tree cleans full tree
# ---------------------------------------------------------------------------

class _SubprocessAdapter:
    """Minimal multiprocessing.Process-like wrapper around subprocess.Popen."""

    def __init__(self, popen: subprocess.Popen):
        self._popen = popen
        self.pid = int(popen.pid)

    def is_alive(self) -> bool:
        return self._popen.poll() is None

    def terminate(self) -> None:
        self._popen.terminate()

    def kill(self) -> None:
        self._popen.kill()

    def join(self, timeout: float | None = None) -> None:
        try:
            self._popen.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass


def _spawn_parent_with_child(tmp_path: Path, *, ignore_sigterm: bool = False):
    child_pid_file = tmp_path / "child.pid"
    sig_code = "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_sigterm else ""
    script = (
        "import os, signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        f"{sig_code}"
        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        f"Path({str(child_pid_file)!r}).write_text(str(c.pid), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", script])
    deadline = time.monotonic() + 8.0
    child_pid = None
    while time.monotonic() < deadline:
        if child_pid_file.is_file():
            try:
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                break
            except Exception:
                pass
        time.sleep(0.05)
    assert child_pid is not None and _pid_alive(child_pid)
    return parent, child_pid


def test_gui_stop_terminates_worker_process_tree(tmp_path):
    from PySide6.QtWidgets import QApplication
    import zemosaic.zemosaic_gui_qt as gui

    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    # Case A: forced stop (graceful=False) kills parent + child
    p1, c1 = _spawn_parent_with_child(tmp_path / "a" if False else tmp_path)
    try:
        worker = gui.ZeMosaicQtWorker()
        worker._process = _SubprocessAdapter(p1)  # type: ignore[assignment]
        t0 = time.perf_counter()
        worker.stop(graceful=False)
        assert time.perf_counter() - t0 < 4.0
        assert _wait_pids_dead([p1.pid, c1], timeout_s=2.0) == []
    finally:
        _force_kill_pids([p1.pid, c1])

    # Case B: graceful=True where parent ignores SIGTERM -> escalates & cleans tree
    sub_b = tmp_path / "b"
    sub_b.mkdir()
    p2, c2 = _spawn_parent_with_child(sub_b, ignore_sigterm=True)
    try:
        worker2 = gui.ZeMosaicQtWorker()
        worker2._process = _SubprocessAdapter(p2)  # type: ignore[assignment]
        t0 = time.perf_counter()
        worker2.stop(graceful=True, wait_timeout=0.5)
        assert time.perf_counter() - t0 < 4.0
        assert _wait_pids_dead([p2.pid, c2], timeout_s=2.0) == []
    finally:
        _force_kill_pids([p2.pid, c2])


# ---------------------------------------------------------------------------
# 6. future_to_index O(K) order & ZM-M33-DRAIN-DURABLE regression
# ---------------------------------------------------------------------------

def test_pmap_future_to_index_order_and_drain_regression():
    # 1. Exact task order preserved despite reversed finish durations
    tasks = [(i, None) for i in range(20)]
    meta_ok: dict = {}
    res = zpar.pmap(_varied_delay_worker, tasks, workers=3, meta=meta_ok)
    assert res == [i * 10 for i in range(20)]
    assert meta_ok["executor"] == "process"

    # 2. ParallelTaskError drains started siblings & consumes them (ZM-M33-DRAIN-DURABLE)
    consumed: list[int] = []
    meta_err: dict = {}
    with pytest.raises(zpar.ParallelTaskError) as exc_info:
        zpar.pmap(
            _varied_delay_worker,
            [(i, 2) for i in range(6)],
            workers=3,
            meta=meta_err,
            consume=lambda idx, val: consumed.append(idx) or val,
        )
    assert exc_info.value.index == 2
    assert isinstance(exc_info.value.original, ValueError)
    assert meta_err["drain"]["started"] is True
    assert meta_err["pool_shutdown"]["wait"] is True
    assert meta_err["pool_shutdown"]["completed"] is True
    assert 2 not in consumed
    assert len(consumed) >= 1  # started siblings were drained & consumed

    # 3. ResultConsumeError propagates original exception type after drain
    meta_cons: dict = {}

    def _bad_consume(idx, val):
        if idx == 3:
            raise RuntimeError("durable store boom")
        return val

    with pytest.raises(RuntimeError, match="durable store boom"):
        zpar.pmap(
            _varied_delay_worker,
            [(i, None) for i in range(6)],
            workers=3,
            meta=meta_cons,
            consume=_bad_consume,
        )
    assert meta_cons["drain"]["started"] is True
