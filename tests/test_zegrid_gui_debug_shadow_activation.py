"""ZM-GUI-DEBUG-V2-WIRING — GUI logging Debug activates the passive V1/V2 observer.

Owner request (2026-12-06): selecting the EXISTING logging dropdown value
``Debug`` must activate the complete passive native V1/V2 instrumentation for
that run with NO environment preparation, and the next INFO run in the SAME
process must be inert again.

The defect this file locks closed: the worker already transported
``logging_level_config == "DEBUG"`` into ``run_zegrid_mode(deep_telemetry=True)``
and the deep recorder ran, but every PLAN / ADMIT / RUN / shrink / recovery
shadow gate still read ONLY the expert ``ZEMOSAIC_SHADOW_CONTRACT`` env switch,
so nothing native was observed.

Contract proved end to end (expert env switches ABSENT):

    real QComboBox (labels unchanged) -> real _collect_config_from_widgets
      -> real _build_worker_invocation transport (logging_level="DEBUG")
      -> real run_hierarchical_mosaic_process (GUI -> worker boundary)
      -> real run_zegrid_mode (ZeGrid branch)
      -> _run_single recorder carries the run-scoped opt-in
      -> PLAN / ADMIT / RUN shadow gates active, incl. forked cell workers

Also proved here, bounded: no activation leak into a following INFO run in the
same process, science + frozen admission decisions identical between the two
runs, expert env opt-in still honoured (and NOT implicitly widened by the deep
env switch alone), a worker THREAD sees the run activation, a SPAWN child is
honestly OFF (never a stale activation), and the observer stays bounded to one
event per (cell, phase).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from zemosaic import zemosaic_config as zconfig_mod  # noqa: E402
from zemosaic import zemosaic_worker as zw  # noqa: E402
from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402

import test_zegrid_resume_complete_gpu_rerun as RERUN  # noqa: E402

SHADOW_ENV = "ZEMOSAIC_SHADOW_CONTRACT"
MIB = 2 ** 20
V2_FINGERPRINT = "b789e5d21dc01b7ba8faf8ff7a6fddafc443502c506577ccfcf2cd7fb7fd6d01"
# Captured before any test monkeypatches the engine boundary (the real product
# entry this file redirects folders into).
_REAL_RUN_ZEGRID = zz.run_zegrid_mode


@pytest.fixture(autouse=True)
def _no_expert_env(monkeypatch):
    """No environment preparation: the only intent is the GUI dropdown."""
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    monkeypatch.delenv(SHADOW_ENV, raising=False)
    monkeypatch.delenv("ZEMOSAIC_LOG_LEVEL", raising=False)
    zdeep.close_all("test_setup")
    yield
    zdeep.close_all("test_teardown")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_window(tmp_path, monkeypatch):
    import zemosaic.zemosaic_gui_qt as gui

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), app


def _gui_invocation_for_level(window, level: str) -> dict:
    combo = window.log_level_combo
    combo.setCurrentIndex(combo.findData(level))
    window._collect_config_from_widgets()
    _args, worker_kwargs = window._build_worker_invocation(skip_filter_ui=True)
    assert worker_kwargs["logging_level"] == level
    return worker_kwargs


def _run_via_real_worker(monkeypatch, gui_kwargs, corpus, out, store):
    """Cross the REAL GUI -> worker boundary, then the real ZeGrid engine.

    The worker entry is untouched (it derives the run intent from the already
    transported logging level). Only the run's folders/config are redirected to
    this test's tiny corpus, exactly like a user picking a different output
    folder.
    """
    real_run = _REAL_RUN_ZEGRID
    seen: list = []

    def _redirect(**kwargs):
        seen.append(kwargs.get("deep_telemetry"))
        kwargs["input_folder"] = str(corpus)
        kwargs["output_folder"] = str(out)
        kwargs["zconfig"] = RERUN._zconfig(store)
        kwargs["use_gpu"] = False
        kwargs["zegrid_halo_px"] = 8
        kwargs["zegrid_halo_px_user_selected"] = True
        return real_run(**kwargs)

    monkeypatch.setattr(zz, "run_zegrid_mode", _redirect)
    monkeypatch.setattr(zw, "ZEMOSAIC_CONFIG_AVAILABLE", True)
    monkeypatch.setattr(
        zw,
        "zemosaic_config",
        SimpleNamespace(load_config=lambda: {"zegrid_mode_enabled": True}),
    )

    kwargs = dict(gui_kwargs)
    kwargs.pop("progress_queue", None)
    kwargs["filter_overrides"] = {"processing_mode": "zegrid"}
    # GUI config names (renamed by the worker transport) AND the worker names.
    kwargs["input_dir"] = str(corpus)
    kwargs["output_dir"] = str(out)
    kwargs["input_folder"] = str(corpus)
    kwargs["output_folder"] = str(out)
    zw.run_hierarchical_mosaic_process(_Queue(), **kwargs)
    return seen


class _Queue:
    """Minimal progress-queue stand-in (the worker only calls ``put``)."""

    def __init__(self):
        self.items: list = []

    def put(self, item, *args, **kwargs):
        self.items.append(item)

    def get_nowait(self):
        raise __import__("queue").Empty

    def empty(self):
        return not self.items


def _all_events(out: Path):
    rows = []
    for attempt in sorted((out / "deep-telemetry").glob("attempt-*")):
        for path in sorted(attempt.glob("events*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append((path, json.loads(line)))
    return rows


def _shadow_events(out: Path):
    return [(p, r) for p, r in _all_events(out) if r.get("event") == "shadow_contract"]


def _science_bytes(out: Path) -> bytes:
    return (out / "mosaic_grid.fits").read_bytes()


def _stable_manifest_view(out: Path) -> dict:
    """Frozen admission/decision facts only (never volatile observation ids)."""
    manifest = json.loads((out / "zegrid_manifest.json").read_text(encoding="utf-8"))
    keys = (
        "cell_id", "status", "n_contributors", "n_patch_contributors",
        "bound_bytes", "storage_profile",
    )
    return {
        "cells": [{k: c.get(k) for k in keys} for c in manifest.get("cells", [])],
        "ram_contract": manifest.get("ram_contract"),
    }


# ---------------------------------------------------------------------------
# 1. GUI Debug -> worker -> real product run -> bounded native V1/V2 events
# ---------------------------------------------------------------------------

def test_gui_debug_activates_plan_admit_run_without_expert_env(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "debug_run"

    gui_kwargs = _gui_invocation_for_level(window, "DEBUG")
    seen = _run_via_real_worker(
        monkeypatch, gui_kwargs, corpus, out, out / "zegrid-durable"
    )

    # The worker really derived the run-scoped intent from the dropdown value.
    assert seen == [True], seen
    # ... and no expert env switch was involved.
    assert zdeep.ENV_VAR not in os.environ
    assert SHADOW_ENV not in os.environ

    events = _shadow_events(out)
    assert events, "GUI Debug produced no native V1/V2 shadow events"

    phases = {r["data"].get("phase") for _p, r in events}
    assert {"PLAN", "ADMIT", "RUN"} <= phases, phases

    # Truthful, bounded per-cell facts with the frozen V2 identity.
    counts: dict = {}
    for _path, rec in events:
        data = rec["data"]
        assert data.get("cell_id")
        assert data.get("tile_px") is not None
        assert data.get("v2_model_version") == "v2"
        assert data.get("v2_coefficient_fingerprint") == V2_FINGERPRINT
        assert data.get("v2_decision") in ("ACCEPT", "REFUSE", "UNKNOWN")
        counts[(data["cell_id"], data.get("phase"))] = (
            counts.get((data["cell_id"], data.get("phase")), 0) + 1
        )
    assert all(n == 1 for n in counts.values()), counts
    cells = {c for c, _phase in counts}
    assert len(events) <= 3 * len(cells), (len(events), len(cells))

    # ADMIT records V0's real decision (never a re-decision) and the RUN tile is
    # the ACTUAL executed tile of the same cell (no shrink in this tiny corpus).
    admit_tile = {
        r["data"]["cell_id"]: r["data"]["tile_px"]
        for _p, r in events
        if r["data"].get("phase") == "ADMIT"
    }
    run_events = [r["data"] for _p, r in events if r["data"].get("phase") == "RUN"]
    assert run_events
    for data in run_events:
        assert data.get("comparability") == "not_comparable"
        assert data.get("tile_provenance") == "executed"
        assert data["tile_px"] == admit_tile[data["cell_id"]]
    for _p, rec in events:
        if rec["data"].get("phase") == "ADMIT":
            assert rec["data"].get("comparability") == "comparable"
            assert rec["data"].get("current_decision") == "ACCEPT"

    # Every emitted context belongs to THIS attempt (never a stale inherited id).
    attempt_id = next((out / "deep-telemetry").glob("attempt-*")).name[len("attempt-"):]
    for _path, rec in events:
        cid = rec["data"].get("context_id")
        if cid is not None:
            assert str(cid).startswith(attempt_id), (cid, attempt_id)

    # NOTE: on this RAM-constrained host the admitted plan executes cells
    # sequentially in the run process (`wave:serial`, cells_in_flight=1), which
    # is still the REAL cell execution function (``_consume_stack_cell``). The
    # propagation of the same run-scoped activation to THREAD and SPAWN worker
    # contexts is proved separately below.


# ---------------------------------------------------------------------------
# 2. Same process: INFO after DEBUG is inert, and nothing observable changed
# ---------------------------------------------------------------------------

def test_info_after_debug_in_same_process_is_inert_and_invariant(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    corpus = RERUN._corpus(tmp_path)
    # PIN the portable RAM probe so both runs see the SAME budget (the DEBUG
    # observer must never change admission; a drifting host budget would be a
    # plan-time fact, not an observer effect).
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)

    dbg_out = tmp_path / "debug_run"
    _run_via_real_worker(
        monkeypatch,
        _gui_invocation_for_level(window, "DEBUG"),
        corpus,
        dbg_out,
        dbg_out / "zegrid-durable",
    )
    assert _shadow_events(dbg_out), "debug run was not observed"

    info_out = tmp_path / "info_run"
    _run_via_real_worker(
        monkeypatch,
        _gui_invocation_for_level(window, "INFO"),
        corpus,
        info_out,
        info_out / "zegrid-durable",
    )

    # No recorder, no folder, no shadow event: no inherited activation.
    assert not (info_out / "deep-telemetry").exists()
    assert zz._shadow_contract_enabled() is False
    assert zdeep.current() is None

    # Observer never changes science or the frozen admission decision.
    assert _science_bytes(info_out) == _science_bytes(dbg_out)
    with fits.open(info_out / "mosaic_grid_coverage.fits") as hdul:
        cov = np.asarray(hdul[0].data)
    assert int(np.count_nonzero(cov > 0)) > 0
    assert _stable_manifest_view(info_out) == _stable_manifest_view(dbg_out)


# ---------------------------------------------------------------------------
# 3. Activation sources stay explicit and run-scoped
# ---------------------------------------------------------------------------

def test_expert_env_opt_in_preserved_and_deep_env_alone_does_not_widen():
    # No run recorder, no env: OFF.
    assert zz._shadow_contract_enabled() is False

    # Expert shadow env still works exactly as before.
    os.environ[SHADOW_ENV] = "1"
    try:
        assert zz._shadow_contract_enabled() is True
    finally:
        os.environ.pop(SHADOW_ENV, None)

    # The deep env switch keeps enabling the recorder but does NOT silently
    # turn the shadow observer on: its opt-in stays explicit/run-scoped.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        rec = zdeep.DeepTelemetryRecorder(td, attempt_id="expertenv")
        zdeep.register(rec)
        try:
            assert zz._shadow_contract_enabled() is False
        finally:
            zdeep.close_all("test")
    assert zz._shadow_contract_enabled() is False


def test_thread_context_sees_run_activation_and_off_after_close():
    from concurrent.futures import ThreadPoolExecutor
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        rec = zdeep.DeepTelemetryRecorder(
            td, attempt_id="threadrun", shadow_contract_opt_in=True
        )
        zdeep.register(rec)
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                assert ex.submit(zz._shadow_contract_enabled).result() is True
            # The RUN helper resolves the same recorder in that thread and emits
            # an explicit bounded UNKNOWN (no run context inherited here).
            with ThreadPoolExecutor(max_workers=1) as ex:
                ex.submit(
                    zz._emit_shadow_run_observation,
                    cell_id="c0",
                    tile_px=128,
                    storage_profile="dense",
                    n_frames=3,
                    patch_hw=(64, 64),
                    backend="cpu",
                    planned_provider="cache",
                    planned_sink="ram",
                    mode="inmem",
                    bound=None,
                ).result()
        finally:
            zdeep.close_all("test")

        rows = [
            json.loads(line)
            for line in (
                Path(td) / "deep-telemetry" / "attempt-threadrun" / "events.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    shadow = [r for r in rows if r["event"] == "shadow_contract"]
    assert shadow and shadow[-1]["data"]["phase"] == "RUN"
    assert shadow[-1]["data"]["v2_decision"] == "UNKNOWN"
    assert zz._shadow_contract_enabled() is False


def test_spawn_child_without_activation_spec_stays_off():
    """OFF transport stays absent: a spawn child that never received the product
    initializer's activation spec reports OFF and imports no V2 module.

    This is the OFF half of the spawn contract; the ON half (spec handed over
    through the REAL product initializer/transport) is proved by
    ``test_spawn_product_pool_emits_run_events`` below.
    """
    import multiprocessing as mp
    import tempfile

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as td:
        rec = zdeep.DeepTelemetryRecorder(
            td, attempt_id="parentrun", shadow_contract_opt_in=True
        )
        zdeep.register(rec)
        try:
            assert zz._shadow_contract_enabled() is True
            q = ctx.Queue()
            proc = ctx.Process(target=_spawn_child_gate_probe, args=(q,))
            proc.start()
            proc.join(120)
            assert proc.exitcode == 0, proc.exitcode
            observed, v2_imported = q.get(timeout=30)
        finally:
            zdeep.close_all("test")

    assert observed is False
    assert v2_imported is False


def test_forked_worker_inherits_run_activation_and_emits():
    """The run-scoped activation travels with the recorder into a FORKED cell
    worker (the real product worker transport on POSIX), which then emits its
    own pid-scoped RUN fact — no env mutation, no re-import needed."""
    import multiprocessing as mp
    import tempfile
    from concurrent.futures import ProcessPoolExecutor

    if "fork" not in mp.get_all_start_methods():
        pytest.skip("platform has no fork start method")

    parent_pid = os.getpid()
    with tempfile.TemporaryDirectory() as td:
        rec = zdeep.DeepTelemetryRecorder(
            td, attempt_id="forkrun", shadow_contract_opt_in=True
        )
        zdeep.register(rec)
        try:
            with ProcessPoolExecutor(
                max_workers=1, mp_context=mp.get_context("fork")
            ) as ex:
                gate, child_pid = ex.submit(_fork_child_gate_probe).result()
        finally:
            zdeep.close_all("test")

        assert gate is True
        assert child_pid != parent_pid
        child_events = Path(td) / "deep-telemetry" / "attempt-forkrun" / (
            f"events-{child_pid}.jsonl"
        )
        assert child_events.is_file(), sorted(
            p.name for p in child_events.parent.glob("*")
        )
        rows = [
            json.loads(line)
            for line in child_events.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        shadow = [r for r in rows if r["event"] == "shadow_contract"]
        assert shadow and shadow[-1]["data"]["phase"] == "RUN"
        assert shadow[-1]["data"].get("context_id") in (None, "forkrun:forkcell")


def _fork_child_gate_probe():
    from zemosaic import zemosaic_zegrid_mode as child_zz

    gate = child_zz._shadow_contract_enabled()
    if gate:
        child_zz._emit_shadow_run_observation(
            cell_id="forkcell",
            tile_px=128,
            storage_profile="dense",
            n_frames=3,
            patch_hw=(64, 64),
            backend="cpu",
            planned_provider="cache",
            planned_sink="ram",
            mode="inmem",
            bound=None,
        )
    return gate, os.getpid()


def _spawn_child_gate_probe(q):
    from zemosaic import zemosaic_zegrid_mode as child_zz

    gate = child_zz._shadow_contract_enabled()
    v2_imported = (
        "zemosaic.core.zegrid.memory_contract_v2" in sys.modules
        or "zemosaic.core.zegrid.native_shadow" in sys.modules
    )
    q.put((gate, v2_imported))


# ---------------------------------------------------------------------------
# 4. REAL spawn product pool: product initializer/transport + actual
#    _consume_stack_cell, GUI-derived activation, expert env absent.
# ---------------------------------------------------------------------------
#
# The driver runs in its own interpreter with the SPAWN start method forced, so
# the product CPU wave (`_run_cell_batch` -> pmap_reserved -> _stack_cell ->
# _consume_stack_cell) really executes in spawned children. The activation value
# (`deep_telemetry=True`) is exactly what the GUI worker transports; the GUI ->
# worker -> engine transport itself is proved by test 1 above. A synthetic
# pinned RAM probe makes the wave admit several cells deterministically, so the
# process pool is really used (truthful synthetic budget, never a fake result).

SPAWN_DRIVER = r'''
import json, os, sys, multiprocessing as mp, pathlib


def probe_gate():
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import deep_telemetry as zd
    rec = zd.current()
    return [bool(zz._shadow_contract_enabled()), None if rec is None else rec.attempt_id]


def main():
    mp.set_start_method("spawn", force=True)
    src, corpus, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
    sys.path.insert(0, src)
    for key in ("ZEMOSAIC_DEEP_TELEMETRY", "ZEMOSAIC_SHADOW_CONTRACT",
                "ZEMOSAIC_LOG_LEVEL"):
        os.environ.pop(key, None)
    from types import SimpleNamespace
    from concurrent.futures import ProcessPoolExecutor
    import functools
    from zemosaic import zemosaic_zegrid_mode as zz

    MIB = 2 ** 20
    # Truthful synthetic budget: the tiny corpus plans ~400 MiB per cell, so this
    # admits a multi-worker wave deterministically instead of drifting with host RAM.
    zz.available_memory_bytes = lambda: 2500 * MIB

    def cfg(store):
        return SimpleNamespace(
            zegrid_scheduler_mode="active",
            zegrid_durable_store_dir=str(store),
            zegrid_resume_mode="never",
            zegrid_resume_run_id=None,
            zegrid_durable_store_budget_bytes=64 * MIB,
            zegrid_layout="2x2",
            zegrid_cell_gauge_mode="global",
            zegrid_resource_recovery_enabled=False,
            zegrid_resource_recovery_deadline_s=None,
            zegrid_sip_mode="keep",
            temporary_work_dir="",
        )

    on = out / "on"
    zz.run_zegrid_mode(str(corpus), str(on), None, zconfig=cfg(on / "store"),
                       zegrid_halo_px=8, use_gpu=False, deep_telemetry=True)
    attempt = next((on / "deep-telemetry").glob("attempt-*"))

    children = {}
    for path in sorted(attempt.glob("events-*.jsonl")):
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        run_shadow = [
            {"attempt_id": r["attempt_id"], "data": r["data"]}
            for r in rows
            if r["event"] == "shadow_contract" and r["data"].get("phase") == "RUN"
        ]
        if run_shadow:
            children[path.name] = run_shadow

    parent_shadow = []
    for line in (attempt / "events.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["event"] == "shadow_contract":
                parent_shadow.append(rec["data"])

    off = out / "off"
    zz.run_zegrid_mode(str(corpus), str(off), None, zconfig=cfg(off / "store"),
                       zegrid_halo_px=8, use_gpu=False, deep_telemetry=False)

    # A fresh spawned worker initialized without a spec stays OFF. The main
    # driver above exercises DEBUG then OFF in the same run process.
    init = functools.partial(zz._init_stack_worker, None, None, None, None, None, None)
    with ProcessPoolExecutor(max_workers=1, initializer=init, initargs=()) as ex:
        off_probe = ex.submit(probe_gate).result()

    print("RESULT " + json.dumps({
        "attempt": attempt.name,
        "children": children,
        "parent_shadow": parent_shadow,
        "off_has_deep": (off / "deep-telemetry").exists(),
        "off_probe": off_probe,
    }))


if __name__ == "__main__":
    main()
'''


def test_spawn_product_pool_emits_run_events(tmp_path, monkeypatch):
    import multiprocessing as mp
    import subprocess

    if "spawn" not in mp.get_all_start_methods():
        pytest.skip("platform has no spawn start method")

    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "spawn_out"
    driver = tmp_path / "spawn_driver.py"
    driver.write_text(SPAWN_DRIVER, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(driver), str(REPO_ROOT / "src"), str(corpus), str(out)],
        capture_output=True, text=True, timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    result_line = next(
        (l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None
    )
    assert result_line is not None, proc.stdout[-2000:]
    data = json.loads(result_line[len("RESULT "):])

    attempt_id = data["attempt"][len("attempt-"):]
    children = data["children"]
    # A REAL process pool ran the cells: several spawned pids, each writing its
    # OWN pid-scoped file (the parent's events.jsonl is never touched).
    assert len(children) >= 2, sorted(children)
    assert all(name.startswith("events-") for name in children)

    admit_by_cell = {
        d["cell_id"]: d for d in data["parent_shadow"] if d.get("phase") == "ADMIT"
    }
    assert admit_by_cell, "no ADMIT fact in the parent attempt file"
    run_cells = set()
    per_cell_runs = 0
    for name, records in children.items():
        for rec in records:
            d, rec_attempt = rec["data"], rec["attempt_id"]
            per_cell_runs += 1
            assert rec_attempt == attempt_id
            assert d["phase"] == "RUN"
            assert d["cell_id"] in admit_by_cell
            run_cells.add(d["cell_id"])
            # Truthful effective tile + attempt-scoped admission binding.
            assert d["tile_px"] == admit_by_cell[d["cell_id"]]["tile_px"]
            assert d["tile_provenance"] == "executed"
            assert d["comparability"] == "not_comparable"
            assert d["source_phase"] == "ADMIT"
            assert d["revision"] == 0
            assert str(d["context_id"]).startswith(attempt_id + ":")
            assert d["context_id"] == d["source_context_id"]
            assert (
                d["current_reservation_bytes"]
                == admit_by_cell[d["cell_id"]]["current_reservation_bytes"]
            )
            assert d["current_decision"] == "ACCEPT"
            # Frozen V1/V2 identity; V2 stays a passive opinion.
            assert d["v2_model_version"] == "v2"
            assert d["v2_coefficient_fingerprint"] == V2_FINGERPRINT
            assert d["v2_decision"] in ("ACCEPT", "REFUSE", "UNKNOWN")
            assert d["v1_decision"] in ("ACCEPT", "REFUSE", "UNKNOWN")
    assert run_cells == set(admit_by_cell), (run_cells, set(admit_by_cell))
    # Bounded: exactly ONE RUN observation per admitted cell (no duplicate).
    assert per_cell_runs == len(admit_by_cell), (per_cell_runs, len(admit_by_cell))

    # The parent attempt file still carries PLAN + ADMIT (never overwritten).
    parent_phases = {d.get("phase") for d in data["parent_shadow"]}
    assert {"PLAN", "ADMIT"} <= parent_phases

    # OFF: no folder after the subsequent OFF run in the same driver process;
    # a fresh spawned worker initialized without a spec also attaches nothing.
    assert data["off_has_deep"] is False
    assert data["off_probe"] == [False, None]
