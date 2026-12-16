"""P1 — ZeGrid validated cell counter / telemetry source-state alignment.

Offscreen Qt witnesses (real PhaseReporter + ResourceTelemetryController
producer -> worker-shaped queue payloads -> real queue listener -> Qt worker
signals -> window slots -> widgets) plus bounded engine helpers. No physical
M45 run or Windows installation is touched; all events are minimal synthetic
inputs with an injected/forced cadence.
"""
from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic import progress_contract as zprogress  # noqa: E402
from zemosaic.core.zegrid import observability as zobs  # noqa: E402
from zemosaic import zemosaic_resource_telemetry as ztel  # noqa: E402


# ---------------------------------------------------------------------------
# Realistic producer -> queue -> listener -> Qt worker -> window chain
# ---------------------------------------------------------------------------

def _new_window(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import zemosaic.zemosaic_config as zconfig_mod
    import zemosaic.zemosaic_gui_qt as gui
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), app, gui


class _Harness:
    """A real producer feeding the real Qt queue-listener/controller path."""

    def __init__(self, window, gui, *, cycle_id=None):
        self.window = window
        self.gui = gui
        self.queue: "queue.Queue" = queue.Queue()
        if cycle_id is None:
            cycle_id = window.worker_controller.active_listener_cycle
        self._cycle_id = cycle_id
        self._listener = gui._WorkerQueueListener(
            self.queue, lambda: False, cycle_id=cycle_id
        )
        self._listener.payload_received.connect(
            window.worker_controller._handle_payload
        )

    # worker.py queue_callback contract (3-int stage / log+stats forms)
    def callback(self, *args, **kwargs):
        if (
            len(args) == 3
            and not kwargs
            and isinstance(args[0], str)
            and isinstance(args[1], int)
            and isinstance(args[2], int)
        ):
            self.queue.put(
                ("STAGE_PROGRESS", args[0], args[1], {"total": args[2]})
            )
            return
        msg = args[0] if args else ""
        prog = args[1] if len(args) > 1 else None
        lvl = args[2] if len(args) > 2 else kwargs.pop("level", "INFO")
        if "lvl" in kwargs:
            lvl = kwargs.pop("lvl")
        self.queue.put((msg, prog, lvl, dict(kwargs)))

    def flush(self):
        self._listener._drain_remaining()

    def flush_queued(self):
        """Emit the listener signal from a worker thread (Qt queues it)."""
        thread = threading.Thread(target=self._listener._drain_remaining)
        thread.start()
        thread.join()

    def stage(self, name: str, current: int, total: int, *, run_id=None):
        if run_id is not None:
            # Same STAGE_PROGRESS tuple, with the optional additive run_id.
            self.queue.put((
                "STAGE_PROGRESS", f"zegrid:{name}", int(current),
                {"total": int(total), "run_id": str(run_id)},
            ))
        else:
            # Real product PhaseReporter emits zegrid:<stable-name> stages.
            rep = zobs.PhaseReporter(
                emit=lambda _msg, _lvl="INFO": None,
                stage=self.callback,
                interval_s=0.0,
            )
            rep.start(name, total=int(total), unit="cells")
            if int(current) != 0:
                rep.progress(int(current), force=True)
        self.flush()

    def stats(self, *, phase_name: str, phase_index: int,
              tiles_done: int, tiles_total: int, **extra):
        resource_keys = (
            "cpu_percent", "ram_used_mb", "ram_total_mb", "ram_available_mb",
            "gpu_used_mb", "gpu_total_mb", "gpu_util_percent",
        )
        sampled = {
            k: extra.pop(k) for k in resource_keys if k in extra
        }
        original_sample = ztel._sample_runtime_resources_for_telemetry
        ztel._sample_runtime_resources_for_telemetry = lambda: dict(sampled)
        ctrl = ztel.ResourceTelemetryController(
            enabled=True,
            interval_sec=0.0,
            callback=self.callback,
            csv_path=None,
            log_and_callback=lambda key, progress_value=None, level="INFO",
            callback=None, **payload: callback(
                key, progress_value, level, **payload
            ),
        )
        ctx = {
            "phase_name": phase_name,
            "phase_index": int(phase_index),
            "tiles_done": int(tiles_done),
            "tiles_total": int(tiles_total),
            **extra,
        }
        try:
            ctrl.emit_stats(ctx, force=True)
        finally:
            ztel._sample_runtime_resources_for_telemetry = original_sample
        self.flush()

    def raw(self, payload):
        self.queue.put(payload)
        self.flush()


def _start_processing(window, *, zegrid: bool = True, run_id=None) -> int:
    """Equivalent to a fresh run start: new listener cycle + clean reset."""
    cycle = window.worker_controller.begin_listener_cycle()
    window._active_run_is_zegrid = bool(zegrid)
    window._set_processing_state(True)
    window._bind_progress_cycle(cycle, run_id=run_id)
    return cycle


def _old_cycle_harness(window, gui):
    """Create a listener belonging to an earlier cycle (before a new reset)."""
    cycle = window.worker_controller.begin_listener_cycle()
    return _Harness(window, gui, cycle_id=cycle)


def _feed_stack_sequence(h, *, n_cells: int = 192):
    """Layout 0/N -> imported gauge (full) -> stack 0,1,2,3,4."""
    h.stage("layout", 0, n_cells)
    # Imported/restored gauge completes the gauge phase without computing.
    h.stage("gauge", 0, 2 * n_cells - 1)
    h.stage("gauge", 2 * n_cells - 1, 2 * n_cells - 1)
    h.stage("per_cell_stack", 0, n_cells)


def test_real_chain_sequence_keeps_validated_cells_and_ignores_stale_stats(
    tmp_path, monkeypatch
):
    window, _app, gui = _new_window(tmp_path, monkeypatch)
    _start_processing(window)
    h = _Harness(window, gui)
    n = 192

    _feed_stack_sequence(h, n_cells=n)
    assert window.tiles_value_label.text() == "0 / 192"

    h.stage("per_cell_stack", 1, n)
    h.stage("per_cell_stack", 2, n)
    # generation 0 -> 1 transition: no extra cell is credited.
    h.stage("per_cell_stack", 3, n)
    assert window.tiles_value_label.text() == "3 / 192"

    # Stale Layout stats (the Windows M45 bug) arrive repeatedly.
    h.stats(
        phase_name="Layout", phase_index=1, tiles_done=0, tiles_total=n,
        cpu_percent=12.5, ram_used_mb=4096, ram_total_mb=8192,
    )
    assert window.tiles_value_label.text() == "3 / 192"
    res = window.resource_monitor_label.text()
    assert "CPU 12.5%" in res and "RAM" in res

    # generation 1 -> 2, then the 4th validated cell.
    h.stage("per_cell_stack", 4, n)
    assert window.tiles_value_label.text() == "4 / 192"

    h.stats(
        phase_name="Layout", phase_index=1, tiles_done=0, tiles_total=n,
        cpu_percent=22.0, ram_used_mb=5120, ram_total_mb=8192,
        gpu_util_percent=33.0, gpu_used_mb=2048, gpu_total_mb=8192,
    )
    res = window.resource_monitor_label.text()
    assert "CPU 22.0%" in res and "GPU" in res
    h.stats(
        phase_name="Layout", phase_index=1, tiles_done=0, tiles_total=n,
        cpu_percent=25.0, ram_used_mb=6144, ram_total_mb=8192,
    )
    assert window.tiles_value_label.text() == "4 / 192"
    res = window.resource_monitor_label.text()
    assert "CPU 25.0%" in res and "RAM" in res

    # The UI global percent is untouched by P1: 5 + 15 + 25 + 30*4/192.
    assert zprogress.ZEGRID_PLAN.stage("zegrid:per_cell_stack").weight == 30.0
    expected_global = 5.0 + 15.0 + 25.0 + 30.0 * 4 / 192.0
    assert window._last_global_progress == pytest.approx(expected_global)
    assert window.progress_bar.value() == 45


def test_counter_ignores_inverted_cache_build_and_stale_phase_events(
    tmp_path, monkeypatch
):
    window, _app, gui = _new_window(tmp_path, monkeypatch)
    _start_processing(window)
    h = _Harness(window, gui)
    n = 192

    _feed_stack_sequence(h, n_cells=n)
    for value in (1, 2, 3):
        h.stage("per_cell_stack", value, n)
    assert window.tiles_value_label.text() == "3 / 192"

    # Diagnostic frame counter (cache_build) must never leak into cells.
    h.stage("cache_build", 256, 2679)
    assert window.tiles_value_label.text() == "3 / 192"

    # Inverted / out-of-order event for the same phase.
    h.stage("per_cell_stack", 2, n)
    assert window.tiles_value_label.text() == "3 / 192"

    # A late event from an earlier phase (different unit) is stale.
    h.stage("gauge", 10, 2 * n - 1)
    h.stage("layout", 5, n)
    assert window.tiles_value_label.text() == "3 / 192"
    # The stale gauge event must not regress the phase label floor either.
    assert "IV" in window.phase_value_label.text() or window._zegrid_phase_floor >= 4

    # Forward phase change resets the counter to the new phase units
    # (never a global max across different units).
    h.stage("finalize", 0, 1)
    assert window.tiles_value_label.text() == "0 / 1"
    h.stage("finalize", 1, 1)
    assert window.tiles_value_label.text() == "1 / 1"
    # A late stack event after the phase change is stale.
    h.stage("per_cell_stack", 4, n)
    assert window.tiles_value_label.text() == "1 / 1"


def test_non_contiguous_resume_terminal_and_new_run(tmp_path, monkeypatch):
    window, _app, gui = _new_window(tmp_path, monkeypatch)
    _start_processing(window)
    h = _Harness(window, gui)
    n = 192

    # Partial resume: 3 validated cells already committed, 1 pending -> 4.
    h.stage("layout", 0, n)
    h.stage("gauge", 2 * n - 1, 2 * n - 1)
    h.stage("per_cell_stack", 0, n)
    h.stage("per_cell_stack", 3, n)
    assert window.tiles_value_label.text() == "3 / 192"
    h.stage("per_cell_stack", 4, n)
    assert window.tiles_value_label.text() == "4 / 192"

    # Terminal success freezes the counter; later stale events are ignored.
    window._on_worker_finished(True, "done")
    h.raw(("STAGE_PROGRESS", "zegrid:per_cell_stack", 2, {"total": n}))
    assert window.tiles_value_label.text() == "4 / 192"
    h.stats(
        phase_name="Layout", phase_index=1, tiles_done=0, tiles_total=n,
        cpu_percent=10.0, ram_used_mb=1024, ram_total_mb=8192,
    )
    assert window.tiles_value_label.text() == "4 / 192"
    assert "CPU" in window.resource_monitor_label.text()

    # New run on the same window: clean reset, no stale previous-run leakage.
    _start_processing(window, run_id="current-run-a")
    assert window.tiles_value_label.text() == "0 / 0"
    h = _Harness(window, gui)
    h.stage("layout", 0, 192, run_id="current-run-a")
    h.stage("per_cell_stack", 0, 192, run_id="current-run-a")
    h.stage("per_cell_stack", 2, 192, run_id="current-run-a")
    assert window.tiles_value_label.text() == "2 / 192"
    # A late event tagged with a previous run's id is ignored.
    h.stage("per_cell_stack", 3, 192, run_id="previous-run-a")
    assert window.tiles_value_label.text() == "2 / 192"

    _start_processing(window)
    h = _Harness(window, gui)
    h.stats(
        phase_name="Layout", phase_index=1, tiles_done=0, tiles_total=192,
        run_id="previous-run", cpu_percent=5.0, ram_used_mb=1024,
        ram_total_mb=8192,
    )
    assert window.tiles_value_label.text() == "0 / 0"
    h.stage("layout", 0, 96)
    h.stage("gauge", 191, 191)
    h.stage("per_cell_stack", 0, 96)
    h.stage("per_cell_stack", 1, 96)
    assert window.tiles_value_label.text() == "1 / 96"


def test_witness_cases_gpu_cpu_and_non_zegrid_modes(tmp_path, monkeypatch):
    window, _app, gui = _new_window(tmp_path, monkeypatch)

    # ZeGrid path is identical for GPU-resident / CPU / computed gauge: once
    # the canonical stack phase is active, only validated cell events move it.
    for mode in ("gpu-resident", "cpu", "computed-gauge"):
        _start_processing(window)
        h = _Harness(window, gui)
        h.stage("layout", 0, 4)
        if mode == "computed-gauge":
            h.stage("gauge", 0, 7)
            h.stage("gauge", 3, 7)
        else:
            h.stage("gauge", 7, 7)
        h.stage("per_cell_stack", 0, 4)
        h.stage("per_cell_stack", 1, 4)
        h.stage("per_cell_stack", 2, 4)
        h.stats(
            phase_name="Gauge" if mode == "computed-gauge" else "Layout",
            phase_index=2 if mode == "computed-gauge" else 1,
            tiles_done=0, tiles_total=4, cpu_percent=1.0,
            ram_used_mb=100, ram_total_mb=200,
        )
        assert window.tiles_value_label.text() == "2 / 4", mode

    # Classic mode: unchanged stats-driven counter and legacy stage path.
    _start_processing(window, zegrid=False)
    h = _Harness(window, gui)
    h.stats(
        phase_name="Phase 2", phase_index=2,
        tiles_done=5, tiles_total=10, cpu_percent=1.0,
        ram_used_mb=100, ram_total_mb=200,
    )
    assert window.tiles_value_label.text() == "5 / 10"

    # SDS mode: unchanged files/tiles counter path.
    _start_processing(window, zegrid=False)
    h = _Harness(window, gui)
    h.stats(
        sds_mode=True, phase_name="SDS", phase_index=1,
        files_done=3, files_total=10, tiles_done=0, tiles_total=0,
    )
    assert window._sds_progress_active is True


# ---------------------------------------------------------------------------
# Real engine producer path (A1 external GPU, imported gauge, durable store):
# stats source state must follow the canonical stack phase and validated cells.
# ---------------------------------------------------------------------------

def _existing_e2e_fixture():
    import importlib.util

    path = REPO_ROOT / "tests" / "core" / "test_core_zegrid_prepare_once.py"
    spec = importlib.util.spec_from_file_location(
        "_zm_p1_fixture_module", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_engine_stats_follow_stack_phase_and_validated_cells_on_a1_external(
    tmp_path, monkeypatch
):
    fixture_mod = _existing_e2e_fixture()
    fx = fixture_mod._e2e_multi_cell_fixture(
        tmp_path, monkeypatch, durable_store_dir=tmp_path / "store"
    )
    fixture_mod._mock_numpy_gpu_backend(monkeypatch, fx)

    stages: list = []
    stats: list = []

    def progress_cb(*args, **kwargs):
        if (
            len(args) == 3
            and isinstance(args[0], str)
            and isinstance(args[1], int)
            and isinstance(args[2], int)
        ):
            stages.append((args[0], args[1], args[2]))
        elif args and str(args[0]).upper() == "STATS_UPDATE":
            stats.append(dict(kwargs))

    controller = ztel.ResourceTelemetryController(
        enabled=True,
        interval_sec=10.0,
        callback=progress_cb,
        csv_path=None,
        log_and_callback=lambda key, progress_value=None, level="INFO",
        callback=None, **payload: callback(
            key, progress_value, level, **payload
        ),
    )
    # Exercise every validated-commit source-state update in the bounded test
    # run without waiting for the production cadence.
    controller.interval_sec = 0.0
    original = fx.zz._run_single

    def wrapped(*args, **kwargs):
        kwargs["progress_callback"] = progress_cb
        kwargs["telemetry"] = controller
        return original(*args, **kwargs)

    monkeypatch.setattr(fx.zz, "_run_single", wrapped)
    result = fx.run()
    assert Path(result).is_file()

    stack_starts = [
        i for i, row in enumerate(stages)
        if row == ("zegrid:per_cell_stack", 0, 9)
    ]
    assert stack_starts, stages[:20]
    stack_stats = [
        row for row in stats
        if row.get("phase_name") == "Per-cell stacking"
    ]
    assert stack_stats, "no Per-cell stacking stats emitted"
    # The stack phase opens with the run-level 0/9 state, not stale Layout 0/9.
    assert any(
        int(row.get("phase_index")) == 3
        and int(row.get("tiles_done")) == 0
        and int(row.get("tiles_total")) == 9
        for row in stack_stats
    ), stack_stats[:10]
    assert all(
        int(row.get("tiles_total")) == 9 for row in stack_stats
    ), stack_stats[-5:]
    stack_done = {
        int(row.get("tiles_done")) for row in stack_stats
    }
    assert {1, 2, 3, 4}.issubset(stack_done), sorted(stack_done)
    assert 9 in stack_done, sorted(stack_done)
    # After the stack opens, no stale Layout/Gauge stats may overwrite it.
    stack_start_index = stats.index(stack_stats[0])
    later_phases = {
        row.get("phase_name") for row in stats[stack_start_index:]
    }
    assert "Layout" not in later_phases, later_phases


def test_validated_credit_helper_durable_and_non_durable_semantics():
    from types import SimpleNamespace

    from zemosaic import zemosaic_zegrid_mode as zz

    def receipt(status, *, accepted=True, idempotent=False):
        return SimpleNamespace(
            status=status, accepted=accepted, idempotent=idempotent
        )

    complete = receipt("COMPLETE")
    empty = receipt("EMPTY_VALIDATED")
    dup = receipt("COMPLETE", idempotent=True)
    computed = receipt("COMPUTED")
    committing = receipt("COMMITTING")
    failed = receipt("COMPLETE", accepted=False)

    # Durable: only unique validated ids AFTER a verified commit.
    assert zz._zegrid_credit_validated_progress(
        durable_store=True, committed=True, receipt=complete,
        already_credited=False,
    )
    assert zz._zegrid_credit_validated_progress(
        durable_store=True, committed=True, receipt=empty,
        already_credited=False,
    )
    assert not zz._zegrid_credit_validated_progress(
        durable_store=True, committed=False, receipt=complete,
        already_credited=False,
    )
    for bad in (computed, committing, dup, failed):
        assert not zz._zegrid_credit_validated_progress(
            durable_store=True, committed=True, receipt=bad,
            already_credited=False,
        ), bad
    assert not zz._zegrid_credit_validated_progress(
        durable_store=True, committed=True, receipt=complete,
        already_credited=True,
    )

    # Non-durable: historical in-memory acceptance semantics are preserved:
    # a new unique accepted result credits; an idempotent duplicate does not.
    assert zz._zegrid_credit_validated_progress(
        durable_store=False, committed=False, receipt=complete,
        already_credited=False,
    )
    assert not zz._zegrid_credit_validated_progress(
        durable_store=False, committed=False, receipt=dup,
        already_credited=False,
    )


# ---------------------------------------------------------------------------
# REWORK-1 (F1/F2): old-run/stale-cycle events must have zero effect before
# any mutation (aggregator, authority, progress bar, ETA, stats, counter).
# ---------------------------------------------------------------------------

def test_f1_stale_old_finalize_interleaved_does_not_poison_aggregator(
    tmp_path, monkeypatch
):
    window, _app, gui = _new_window(tmp_path, monkeypatch)
    _start_processing(window, run_id="new")
    h = _Harness(window, gui)
    n = 192

    h.stage("layout", 0, n, run_id="new")
    h.stage("gauge", 2 * n - 1, 2 * n - 1, run_id="new")
    h.stage("per_cell_stack", 0, n, run_id="new")
    h.stage("per_cell_stack", 2, n, run_id="new")
    assert window.tiles_value_label.text() == "2 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.3125)

    # Interleaved stale finalize from an old run: must be rejected BEFORE
    # agg.on_stage/authority/bar/ETA mutations.
    h.stage("finalize", 1, 1, run_id="old")
    assert window.tiles_value_label.text() == "2 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.3125)

    h.stage("per_cell_stack", 3, n, run_id="new")
    assert window.tiles_value_label.text() == "3 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.46875)
    assert window._progress_agg.current_stage_id == "zegrid:per_cell_stack"
    assert window._progress_agg.global_percent == pytest.approx(45.46875)


def test_f2_first_stale_event_after_reset_is_rejected_not_learned(
    tmp_path, monkeypatch
):
    window, _app, gui = _new_window(tmp_path, monkeypatch)
    _start_processing(window)
    h = _Harness(window, gui)

    # First event after reset carries an explicit old run_id with no startup
    # binding: fail closed, do not learn it, mutate nothing.
    h.stage("finalize", 1, 1, run_id="old")
    assert window.tiles_value_label.text() == "0 / 0"
    assert window.progress_bar.value() == 0
    assert window._last_global_progress == 0.0
    assert window._zegrid_run_id is None

    # Startup-bound expected identity accepts only that identity.
    _start_processing(window, run_id="new")
    h = _Harness(window, gui)
    h.stage("finalize", 1, 1, run_id="old")
    assert window.tiles_value_label.text() == "0 / 0"
    assert window.progress_bar.value() == 0
    assert window._zegrid_run_id == "new"
    h.stats(
        phase_name="Layout", phase_index=1, tiles_done=0, tiles_total=192,
        run_id="old", cpu_percent=99.0, ram_used_mb=10, ram_total_mb=20,
    )
    assert window.tiles_value_label.text() == "0 / 0"
    assert window.resource_monitor_label.text() == ""
    h.stage("layout", 0, 192, run_id="new")
    h.stage("gauge", 383, 383, run_id="new")
    h.stage("per_cell_stack", 3, 192, run_id="new")
    assert window.tiles_value_label.text() == "3 / 192"
    assert window.progress_bar.value() == 45


def test_old_listener_event_after_reset_does_not_activate_classic(
    tmp_path, monkeypatch
):
    window, app, gui = _new_window(tmp_path, monkeypatch)

    old = _old_cycle_harness(window, gui)
    # New Classic run active in a new listener cycle.
    _start_processing(window, zegrid=False)
    h = _Harness(window, gui)
    assert window._active_run_is_zegrid is False
    assert window._zegrid_active is False

    # Delayed ZeGrid stage + stats from the old listener cycle (no run_id).
    old.queue.put(("STAGE_PROGRESS", "zegrid:finalize", 1, {"total": 1}))
    old.queue.put((
        "STATS_UPDATE", None, "INFO",
        {
            "phase_name": "Layout", "phase_index": 1,
            "tiles_done": 0, "tiles_total": 192,
            "cpu_percent": 99.0, "ram_used_mb": 10, "ram_total_mb": 20,
        },
    ))
    old.flush_queued()
    app.processEvents()

    assert window.tiles_value_label.text() == "0 / 0"
    assert window.progress_bar.value() == 0
    assert window._zegrid_active is False
    assert window._progress_agg_mode is None
    assert window.resource_monitor_label.text() == ""

    # Classic stats via the active cycle still work unchanged.
    h.stats(
        phase_name="Phase 2", phase_index=2,
        tiles_done=5, tiles_total=10, cpu_percent=1.0,
        ram_used_mb=100, ram_total_mb=200,
    )
    assert window.tiles_value_label.text() == "5 / 10"


def test_queued_old_listener_event_without_run_id_after_reset_is_ignored(
    tmp_path, monkeypatch
):
    window, app, gui = _new_window(tmp_path, monkeypatch)
    old = _old_cycle_harness(window, gui)

    # New run/cycle starts after the old listener was created.
    _start_processing(window)
    h = _Harness(window, gui)

    # Old queued signal emits from a worker thread (Qt queues it to the GUI).
    old.queue.put(("STAGE_PROGRESS", "zegrid:finalize", 1, {"total": 1}))
    old.flush_queued()
    # Not delivered yet: Qt queued it to the GUI thread.
    assert window.tiles_value_label.text() == "0 / 0"
    app.processEvents()

    assert window.tiles_value_label.text() == "0 / 0"
    assert window.progress_bar.value() == 0
    assert window._last_global_progress == 0.0
    assert window._zegrid_active is False
    assert window._progress_agg_mode is None

    # New cycle's queued real signals still drive the canonical counter/bar.
    h.queue.put(("STAGE_PROGRESS", "zegrid:layout", 0, {"total": 192}))
    h.queue.put(("STAGE_PROGRESS", "zegrid:gauge", 383, {"total": 383}))
    h.queue.put(("STAGE_PROGRESS", "zegrid:per_cell_stack", 0, {"total": 192}))
    h.queue.put(("STAGE_PROGRESS", "zegrid:per_cell_stack", 3, {"total": 192}))
    h.flush_queued()
    # Still queued: nothing received/mutated before the event loop runs.
    assert window.tiles_value_label.text() == "0 / 0"
    app.processEvents()
    assert window.tiles_value_label.text() == "3 / 192"
    assert window.progress_bar.value() == 45


def test_two_listener_cycles_queued_no_run_id_interleaved_and_first_after_reset(
    tmp_path, monkeypatch
):
    window, app, gui = _new_window(tmp_path, monkeypatch)
    old = _old_cycle_harness(window, gui)
    _start_processing(window)
    new = _Harness(window, gui)

    # New cycle: layout 0/192 -> imported gauge -> stack 2/192.
    new.stage("layout", 0, 192)
    new.stage("gauge", 383, 383)
    new.stage("per_cell_stack", 0, 192)
    new.stage("per_cell_stack", 2, 192)
    assert window.tiles_value_label.text() == "2 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.3125)

    # Old cycle finalize queued from the worker thread; reject before mutation.
    old.queue.put(("STAGE_PROGRESS", "zegrid:finalize", 1, {"total": 1}))
    old.flush_queued()
    app.processEvents()
    assert window.tiles_value_label.text() == "2 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.3125)
    assert window._progress_agg.current_stage_id == "zegrid:per_cell_stack"

    new.stage("per_cell_stack", 3, 192)
    assert window.tiles_value_label.text() == "3 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.46875)

    # Reset; old-cycle finalize arriving first must also be rejected.
    _start_processing(window)
    new = _Harness(window, gui)
    old.queue.put(("STAGE_PROGRESS", "zegrid:finalize", 1, {"total": 1}))
    old.flush_queued()
    app.processEvents()
    assert window.tiles_value_label.text() == "0 / 0"
    assert window.progress_bar.value() == 0
    assert window._last_global_progress == 0.0
    assert window._zegrid_active is False

    new.stage("layout", 0, 192)
    new.stage("gauge", 383, 383)
    new.stage("per_cell_stack", 3, 192)
    assert window.tiles_value_label.text() == "3 / 192"
    assert window.progress_bar.value() == 45
    assert window._last_global_progress == pytest.approx(45.46875)
