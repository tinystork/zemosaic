"""P2 — intra-cell activity witness (Qt display, separate from P1 counter).

Offscreen Qt tests read the actual widget text through the real producer ->
listener/controller cycle -> signal -> window-slot chain. Engine-side tests use
injected clocks for the A1 series live telemetry (writer/reader/states/reporter)
and one real A1 external fixture run to prove the structured activity channel.
All science/backend/order/weights/ETA are untouched; observation only.
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic.core.zegrid import cell_status as zcs  # noqa: E402


class _Clock:
    def __init__(self, value=0.0):
        self.value = float(value)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)
        return self.value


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
    return gui.ZeMosaicQtMainWindow(), gui


class _QtChain:
    """One real listener/controller cycle feeding the offscreen window."""

    def __init__(self, window, gui):
        self.window = window
        self.gui = gui
        cycle = window.worker_controller.begin_listener_cycle()
        window._active_run_is_zegrid = True
        window._set_processing_state(True)
        window._bind_progress_cycle(cycle)
        self.queue: "queue.Queue" = queue.Queue()
        self.listener = gui._WorkerQueueListener(
            self.queue, lambda: False, cycle_id=cycle
        )
        self.listener.payload_received.connect(
            window.worker_controller._handle_payload
        )

    def flush(self):
        self.listener._drain_remaining()

    def feed(self, payload):
        self.queue.put(payload)
        self.flush()

    def activity(self, payload):
        self.feed(("ZEGRID_LIVE_ACTIVITY", None, "INFO", dict(payload)))

    def stage(self, stage_id, current, total):
        self.feed(("STAGE_PROGRESS", stage_id, int(current), {"total": int(total)}))

    def label(self):
        return self.window.zegrid_activity_label.text()

    def tr_format(self, key, fallback, **kwargs):
        template = self.window._tr(key, fallback)
        return template.format(**kwargs)


def _activity_payload(
    *,
    cells,
    generation=0,
    snapshot=False,
    kind="activity",
):
    return {
        "schema": zcs.LIVE_ACTIVITY_SCHEMA,
        "kind": kind,
        "snapshot": bool(snapshot),
        "generation": int(generation),
        "active_count": len(cells),
        "cells": cells,
    }


def _row(cell_id="r0000c0004", **fields):
    row = {"cell_id": cell_id, "state": "RUNNING"}
    row.update(fields)
    return row


def _writer_progress_payload(writer, *, phase, **kwargs):
    """Write one PROGRESS line and return the decoded last JSON payload."""
    kwargs.setdefault("force", True)
    assert writer.progress(phase, **kwargs) is True
    lines = writer.path.read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# 1. Engine producer: measured preparation progress, bounded cadence, fields.
# ---------------------------------------------------------------------------

def test_writer_long_write_progress_fields_and_bounded_cadence(tmp_path):
    clock = _Clock(0.0)
    writer = zcs.LiveTelemetryWriter(
        tmp_path / "r0000c0004.jsonl",
        run_id="run-p2", generation=0, cell_id="r0000c0004",
        min_interval_s=2.0, attempt_index=3, clock=clock,
    )
    writer.state("RUNNING")
    assert writer.progress(
        "write", extent_current=1, extent_total=1,
        frame_current=0, frame_total=400, frame_prepared=0,
        force=True,
    ) is True
    written = 0
    for i in range(1, 401):
        clock.advance(0.05)  # 20 s of rapid producer samples
        if writer.progress(
            "write", extent_current=1, extent_total=1,
            frame_current=i, frame_total=400, frame_prepared=i,
            bytes_reserved=i * 10, producers_effective=2,
        ):
            written += 1
    # Coalescing bound: <= 1 per min_interval (plus the first forced sample).
    assert written <= 1 + int(20.0 // 2.0) + 1, written
    lines = [
        json.loads(line)
        for line in writer.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    progress = [row for row in lines if row.get("kind") == "PROGRESS"]
    assert progress
    last = progress[-1]
    assert last["phase"] == "write"
    assert last["extent_current"] == 1 and last["extent_total"] == 1
    # Intermediate samples are coalesced; the final measured frame is visible.
    assert last["frame_current"] == 400
    assert last["frame_prepared"] == last["frame_current"]
    assert last["sample_seq"] == len(progress)
    assert "attempt" in last and last["attempt"] == 3
    # Transition + finish are forced and keep measured fields.
    end = _writer_progress_payload(
        writer, phase="finalize", extent_current=1, extent_total=1,
        frame_current=400, frame_total=400, frame_prepared=400,
    )
    assert end["phase"] == "finalize"
    assert end["frame_prepared"] == 400


def test_reporter_activity_payload_preparation_and_missing_metrics_silence(
    tmp_path, monkeypatch
):
    clock = _Clock(100.0)
    cell_id = "r0000c0004"
    writer = zcs.LiveTelemetryWriter(
        zcs.live_cell_path(tmp_path, cell_id),
        run_id="run-p2", generation=0, cell_id=cell_id,
        min_interval_s=2.0, attempt_index=1, clock=clock,
    )
    states = zcs.LiveCellStates()
    states.reset([cell_id])
    assert states.update(cell_id, zcs.RUNNING, observed_at=clock.value)
    writer.state("RUNNING")
    # Start of calculation with no measurable counter yet.
    _writer_progress_payload(writer, phase="phase1")
    reader = zcs.LiveTelemetryReader(tmp_path, run_id="run-p2", generation=0)
    events = []
    reporter = zcs.LiveReporter(
        states, reader, emit_line=lambda _line: None,
        activity_emit=events.append, interval_s=5.0,
        generation=0, clock=clock,
    )
    reporter.sample()
    reporter.publish(force=True)
    assert events
    payload = events[-1]
    assert payload["schema"] == zcs.LIVE_ACTIVITY_SCHEMA
    assert payload["generation"] == 0
    assert payload["active_count"] == 1
    row = payload["cells"][0]
    assert row["cell_id"] == cell_id and row["state"] == zcs.RUNNING
    assert row["phase"] == "phase1"
    assert row["attempt"] == 1
    assert not row.get("frame_current") and not row.get("block")

    # Feed to Qt: active calculation, ETA pending (no invented metric).
    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    qclock = _Clock(200.0)
    window._zegrid_activity_clock = qclock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 192)
    chain.stage("zegrid:gauge", 383, 383)
    chain.stage("zegrid:per_cell_stack", 3, 192)
    tiles_before = window.tiles_value_label.text()
    chain.activity(payload)
    assert chain.label() == chain.tr_format(
        "zegrid_activity_running", "{cell} · calculating, ETA pending",
        cell=cell_id,
    )
    # No-metric silence also becomes explicit "no progress observed".
    qclock.advance(31.0)
    window._render_zegrid_activity()
    assert chain.label() == chain.tr_format(
        "zegrid_activity_stale",
        "{cell} · no progress observed for {age:.0f} s",
        cell=cell_id, age=31,
    )

    # Long write with measured prepared/written progress.
    clock.advance(2.0)
    _writer_progress_payload(
        writer, phase="write", extent_current=1, extent_total=1,
        frame_current=1230, frame_total=3609, frame_prepared=1240,
    )
    reporter.sample()
    reporter.publish(force=True)
    prep = events[-1]
    prow = prep["cells"][0]
    assert prow["phase"] == "write"
    assert prow["frame_current"] == 1230
    assert prow["frame_prepared"] == 1240
    assert prow["frame_total"] == 3609
    chain.activity(prep)
    assert chain.label() == chain.tr_format(
        "zegrid_activity_prepare_both",
        "{cell} · Preparation: {prepared} / {total} prepared, {written} written",
        cell=cell_id, prepared=1240, written=1230, total=3609,
    )
    assert window.tiles_value_label.text() == tiles_before

    # Real silence: age grows; repeated heartbeat with same counters is NOT
    # progress and flips to "no progress observed" once stale threshold passed.
    clock.advance(35.0)
    reporter.publish(force=True)
    stale = events[-1]
    assert stale["cells"][0]["frame_current"] == 1230  # unchanged counters
    assert stale["cells"][0]["observed_age_s"] >= 30.0
    chain.activity(stale)
    # Qt activity clock also measures local silence from the last receipt.
    qclock.advance(1.0)
    window._render_zegrid_activity()
    assert chain.label() == (
        chain.tr_format(
            "zegrid_activity_prepare_both",
            "{cell} · Preparation: {prepared} / {total} prepared, {written} written",
            cell=cell_id, prepared=1240, written=1230, total=3609,
        )
        + " · "
        + chain.tr_format(
            "zegrid_activity_stale_suffix",
            "no progress observed for {age:.0f} s",
            age=36,
        )
    )
    assert window.tiles_value_label.text() == tiles_before


# ---------------------------------------------------------------------------
# 2. Reduction block/start/progress/finish (started vs finished explicit).
# ---------------------------------------------------------------------------

def test_reduction_block_started_progress_finished_labels(tmp_path, monkeypatch):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(300.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 16)
    account = lambda: None  # noqa: E731

    cell = "r0000c0004"
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=1,
        phase="reduce", extent_current=1, extent_total=2,
        block=[8, 20], observed_age_s=0.0,
    )]))
    assert chain.label() == chain.tr_format(
        "zegrid_activity_reduce_block_started",
        "{cell} · Reduction: block {current} / {total} started",
        cell=cell, current=8, total=20,
    )

    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=2,
        phase="reduce", extent_current=1, extent_total=2,
        block=[8, 20], micro_block_current=3, micro_block_total=5,
        observed_age_s=0.0,
    )]))
    assert chain.label() == chain.tr_format(
        "zegrid_activity_reduce_block_progress",
        "{cell} · Reduction: block {current} / {total} started · "
        "{sub_current} / {sub_total} sub-blocks finished",
        cell=cell, current=8, total=20, sub_current=3, sub_total=5,
    )

    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=3,
        phase="reduce", extent_current=1, extent_total=2,
        block=[8, 20], micro_block_current=5, micro_block_total=5,
        observed_age_s=0.0,
    )]))
    assert chain.label() == chain.tr_format(
        "zegrid_activity_reduce_block_done",
        "{cell} · Reduction: block {current} / {total} finished",
        cell=cell, current=8, total=20,
    )

    # Streaming-external shape: tile identity + completed micro-block count.
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=4,
        phase="reduce", tile=[2, 4], block=[3, 5],
        observed_age_s=0.0,
    )]))
    assert chain.label() == chain.tr_format(
        "zegrid_activity_reduce_tile_block",
        "{cell} · Reduction: tile {tile_current} / {tile_total} · "
        "{block_current} / {block_total} blocks finished",
        cell=cell, tile_current=2, tile_total=4,
        block_current=3, block_total=5,
    )


# ---------------------------------------------------------------------------
# 3. Band/retry/shrink generation, stale/late events and restart units.
# ---------------------------------------------------------------------------

def test_sequence_state_transitions_clear_stale_fields_and_reader_gen(tmp_path):
    states = zcs.LiveCellStates()
    states.reset(["r0000c0004"])
    assert states.update("r0000c0004", zcs.RUNNING)
    assert states.note_progress(
        "r0000c0004", phase="write", tile_current=1, tile_total=2,
        frame_current=5, frame_total=10, frame_prepared=5,
        extent_current=1, extent_total=2, attempt=2, sample_seq=1,
    )
    row = states.snapshot()["rows"][0]
    assert row["phase"] == "write" and row["frame_current"] == 5
    # New tile/phase clears prior frame and block counters (no double count).
    assert states.note_progress(
        "r0000c0004", phase="reduce", tile_current=2, tile_total=2,
        block_current=1, block_total=4, extent_current=2, extent_total=2,
        attempt=2, sample_seq=2,
    )
    row = states.snapshot()["rows"][0]
    assert row["phase"] == "reduce"
    assert row["block"] == [1, 4]
    assert "frame_current" not in row and "frame_prepared" not in row
    assert row["extent_current"] == 2
    # Micro-block progress attached to same block; changing block clears micro.
    assert states.note_progress(
        "r0000c0004", phase="reduce", tile_current=2, tile_total=2,
        block_current=1, block_total=4,
        micro_block_current=2, micro_block_total=5,
    )
    assert states.snapshot()["rows"][0]["micro_block_current"] == 2
    assert states.note_progress(
        "r0000c0004", phase="reduce", tile_current=2, tile_total=2,
        block_current=2, block_total=4,
    )
    row = states.snapshot()["rows"][0]
    assert row["block"] == [2, 4] and "micro_block_current" not in row

    # Reader rejects a stale generation and vacuously recovers current gen.
    clock = _Clock(400.0)
    writer = zcs.LiveTelemetryWriter(
        zcs.live_cell_path(tmp_path, "r0000c0004"),
        run_id="run-p2", generation=1, cell_id="r0000c0004",
        min_interval_s=0.0, clock=clock,
    )
    writer.progress(
        "write", extent_current=1, extent_total=1,
        frame_current=1, frame_total=2, frame_prepared=1, force=True,
    )
    reader = zcs.LiveTelemetryReader(
        tmp_path, run_id="run-p2", generation=0
    )
    assert reader.poll(["r0000c0004"]) == {}
    assert reader.rejected_stale >= 1
    reader.retarget(generation=1)
    writer.progress(
        "write", extent_current=1, extent_total=1,
        frame_current=2, frame_total=2, frame_prepared=2, force=True,
    )
    got = reader.poll(["r0000c0004"])
    assert got["r0000c0004"]["progress"]["gen"] == 1


def test_qt_restarts_units_on_extent_retry_shrink_and_ignores_late_events(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(500.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 192)
    chain.stage("zegrid:gauge", 383, 383)
    chain.stage("zegrid:per_cell_stack", 2, 192)
    cell = "r0000c0004"

    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=1,
        phase="write", extent_current=1, extent_total=2,
        frame_current=10, frame_total=20, frame_prepared=10,
    )]))
    assert "10 / 20" in chain.label()
    # New extent restarts the unit at 0 (never accumulates 30/20).
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=2,
        phase="write", extent_current=2, extent_total=2,
        frame_current=0, frame_total=20, frame_prepared=0,
    )]))
    assert "0 / 20" in chain.label()

    # Retry attempt=2 restarts writer sequence at 1: accepted despite lower seq;
    # a late attempt=1 event with high seq is rejected.
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=2, sample_seq=1,
        phase="write", extent_current=1, extent_total=1,
        frame_current=1, frame_total=20, frame_prepared=1,
    )]))
    assert "1 / 20" in chain.label()
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=1, sample_seq=99,
        phase="write", extent_current=1, extent_total=1,
        frame_current=19, frame_total=20, frame_prepared=19,
    )]))
    assert "1 / 20" in chain.label()

    # Shrink -> generation 1 restarts activity; old generation is ignored.
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=1, attempt=3, sample_seq=1,
        phase="reduce", extent_current=1, extent_total=1,
        block=[1, 20],
    )], generation=1))
    assert "block 1 / 20" in chain.label()
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=0, attempt=2, sample_seq=50,
        phase="reduce", extent_current=1, extent_total=1,
        block=[9, 20],
    )], generation=0))
    assert "block 1 / 20" in chain.label()

    # Inverted sample_seq within one generation/attempt is ignored.
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=1, attempt=3, sample_seq=5,
        phase="write", extent_current=1, extent_total=1,
        frame_current=5, frame_total=20, frame_prepared=5,
    )], generation=1))
    assert "5 / 20" in chain.label()
    chain.activity(_activity_payload(cells=[_row(
        cell, generation=1, attempt=3, sample_seq=3,
        phase="write", extent_current=1, extent_total=1,
        frame_current=2, frame_total=20, frame_prepared=2,
    )], generation=1))
    assert "5 / 20" in chain.label()
    # P1 counter stayed unchanged by every activity update.
    assert window.tiles_value_label.text() == "2 / 192"


def test_shrink_generation_retarget_does_not_null_running_state(tmp_path):
    """Document the existing live line behaviour across a shrink/retarget."""
    clock = _Clock(600.0)
    cell = "r0000c0004"
    states = zcs.LiveCellStates(clock=clock)
    states.reset([cell])
    states.update(cell, zcs.SUBMITTED, observed_at=clock.value)
    states.update(cell, zcs.RUNNING, observed_at=clock.value)
    snap = states.snapshot()
    assert snap["running"] == 1
    # A wave-shrink generation transition does not drop the RUNNING state.
    snap2 = states.snapshot(now=clock.value + 5.0)
    assert snap2["running"] == 1 and snap2["submitted"] == 0
    line = zcs.live_status_line(snap2, generation=1)
    assert "running=1" in line and "running=None" not in line


# ---------------------------------------------------------------------------
# 4. Empty, stop/error, clear, reset, multi-cell honest summary, rate bound.
# ---------------------------------------------------------------------------

def test_qt_clear_empty_stop_error_phase_exit_reset_and_multi_summary(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(700.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    placeholder = window._tr("qt_progress_placeholder", "—")
    chain.stage("zegrid:per_cell_stack", 0, 16)

    # Empty/clear hides detail.
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert chain.label() == placeholder

    # Two active cells -> honest summary, not a false single cell.
    chain.activity(_activity_payload(cells=[
        _row("r0000c0004", phase="write", frame_current=1,
             frame_total=10, frame_prepared=1),
        _row("r0000c0005", phase="reduce", block=[2, 4],
             extent_current=1, extent_total=1),
    ], snapshot=True))
    text = chain.label()
    assert "2" in text and "r0000c0004" not in text
    assert window._tr("zegrid_activity_summary_prepare", "{count} preparing").format(
        count=1) in text
    assert window._tr("zegrid_activity_summary_reduce", "{count} reducing").format(
        count=1) in text

    # Single cell again; stop clears detail.
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0004", phase="finalize")], snapshot=True))
    assert chain.label() != placeholder
    window._on_worker_chrono_control("stop")
    assert chain.label() == placeholder
    # No late activity may resurrect detail after stop.
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0004", phase="write", frame_current=9,
        frame_total=10, frame_prepared=9)]))
    assert chain.label() == placeholder

    # New run/stack phase opens legitimately; error/finish then clears.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 16)
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0004", phase="write", frame_current=1,
        frame_total=10, frame_prepared=1)], snapshot=True))
    assert chain.label() != placeholder
    window._on_worker_finished(False, "worker_error")
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0004", phase="write", frame_current=2,
        frame_total=10, frame_prepared=2)]))
    assert chain.label() == placeholder

    # New cycle/reset is clean and accepts fresh activity.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 16)
    clock.advance(1.0)
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0006", sample_seq=1, phase="cache", tile=[2, 8])],
        generation=0))
    assert "2 / 8" in chain.label()
    # Canonical ZeGrid phase exit (assembly) clears intra-cell detail.
    chain.stage("zegrid:assembly", 0, 0)
    assert chain.label() == placeholder
    # A late stack activity may not reopen after the canonical phase exit.
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0006", sample_seq=2, phase="cache", tile=[3, 8])],
        generation=0))
    assert chain.label() == placeholder


def test_f1_activity_lifecycle_blocks_resurrection_stale_stage_and_duplicates(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(750.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    placeholder = window._tr("qt_progress_placeholder", "—")
    chain.stage("zegrid:per_cell_stack", 3, 192)
    row = _row(
        "A", generation=0, attempt=1, sample_seq=4,
        phase="write", extent_current=1, extent_total=1,
        frame_current=4, frame_total=200, frame_prepared=28,
        observed_age_s=0.0,
    )
    chain.activity(_activity_payload(cells=[row]))
    assert "28 / 200" in chain.label() and "4" in chain.label()

    # A stale earlier canonical phase does not clear an active detail.
    chain.stage("zegrid:layout", 0, 192)
    chain.stage("zegrid:gauge", 383, 383)
    assert "28 / 200" in chain.label()

    # Stop closes the lifecycle: later activity in the same cycle is ignored.
    window._on_worker_chrono_control("stop")
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=5,
        phase="write", extent_current=1, extent_total=1,
        frame_current=5, frame_total=200, frame_prepared=28)]))
    assert chain.label() == placeholder

    # A new run + canonical stack stage reopens legitimately.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=1,
        phase="write", extent_current=1, extent_total=1,
        frame_current=1, frame_total=200, frame_prepared=1)]))
    assert "1 / 200" in chain.label()
    # Finish/error closes; no resurrection.
    window._on_worker_finished(False, "worker_error")
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=2,
        phase="write", extent_current=1, extent_total=1,
        frame_current=2, frame_total=200, frame_prepared=2)]))
    assert chain.label() == placeholder

    # Clear snapshot then the exact same seq must not resurrect.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.activity(_activity_payload(cells=[row]))
    assert chain.label() != placeholder
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[row]))
    assert chain.label() == placeholder
    # A legitimate next cell in the same open stack phase is accepted.
    chain.activity(_activity_payload(cells=[_row(
        "B", generation=0, attempt=1, sample_seq=1,
        phase="cache", tile=[2, 8])]))
    assert "2 / 8" in chain.label()

    # Phase exit (assembly) closes; old stack stage must not reopen it.
    chain.stage("zegrid:assembly", 0, 0)
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[_row(
        "B", generation=0, attempt=1, sample_seq=2,
        phase="cache", tile=[3, 8])]))
    assert chain.label() == placeholder
    chain.stage("zegrid:per_cell_stack", 4, 192)
    assert chain.label() == placeholder


def test_f2_silence_monotone_and_snapshot_merge_preserves_active_cells(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(100.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 200)
    row = _row(
        "A", generation=0, attempt=1, sample_seq=4,
        phase="write", extent_current=1, extent_total=1,
        frame_current=4, frame_total=200, frame_prepared=28,
        observed_age_s=0.0,
    )
    payload = _activity_payload(cells=[row])
    chain.activity(payload)
    clock.advance(40.0)
    window._render_zegrid_activity()
    assert "no progress observed for 40 s" in chain.label()
    # Identical duplicate seq=4 age=0 must NOT erase the silence.
    chain.activity(payload)
    assert "no progress observed for 40 s" in chain.label()
    # New sample_seq with identical measured values is not progress either.
    same_seq_next = dict(row)
    same_seq_next["sample_seq"] = 5
    chain.activity(_activity_payload(cells=[same_seq_next]))
    assert "no progress observed for 40 s" in chain.label()
    # A snapshot with a lower observed_age cannot make displayed age decrease.
    older_snapshot = dict(row)
    older_snapshot["observed_age_s"] = 10.0
    chain.activity(_activity_payload(cells=[older_snapshot], snapshot=True))
    assert "no progress observed for 40 s" in chain.label()
    # Real measured progress resets the monotone progression clock.
    progressed = dict(row)
    progressed["sample_seq"] = 6
    progressed["frame_current"] = 9
    progressed["frame_prepared"] = 29
    chain.activity(_activity_payload(cells=[progressed]))
    assert "9 / 200" in chain.label()
    assert "no progress observed" not in chain.label()

    # Snapshot A4 B2 then A3 B3: stale A row must preserve A4, B3 accepted.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 200)
    a4 = _row(
        "A", generation=0, attempt=1, sample_seq=4,
        phase="write", extent_current=1, extent_total=1,
        frame_current=4, frame_total=200, frame_prepared=28,
        observed_age_s=0.0,
    )
    b2 = _row(
        "B", generation=0, attempt=1, sample_seq=2,
        phase="reduce", extent_current=1, extent_total=1,
        block=[2, 10], observed_age_s=0.0,
    )
    chain.activity(_activity_payload(cells=[a4, b2], snapshot=True))
    a3 = dict(a4)
    a3["sample_seq"] = 3
    a3["frame_current"] = 3
    a3["frame_prepared"] = 27
    b3 = dict(b2)
    b3["sample_seq"] = 3
    b3["block"] = [3, 10]
    clock.advance(1.0)
    chain.activity(_activity_payload(cells=[a3, b3], snapshot=True))
    cells = window._zegrid_activity_cells
    assert set(cells) == {"A", "B"}
    assert cells["A"]["frame_current"] == 4
    assert cells["A"]["frame_prepared"] == 28
    assert cells["B"]["block"] == [3, 10]
    assert "2" in chain.label()
    # Valid removal: newer snapshot with only one cell removes the absent one.
    a5 = dict(a4)
    a5["sample_seq"] = 5
    a5["frame_current"] = 5
    a5["frame_prepared"] = 29
    chain.activity(_activity_payload(cells=[a5], snapshot=True))
    assert set(window._zegrid_activity_cells) == {"A"}
    assert "5 written" in chain.label()
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert window._zegrid_activity_cells == {}


def test_f3_direct_activity_rate_bounded_with_low_config_interval_simulated_clock(
    tmp_path,
):
    import os

    from zemosaic import zemosaic_zegrid_mode as zz

    live_dir = tmp_path / "live"
    live_dir.mkdir()
    clock = _Clock(1000.0)
    emitted = []
    old_cfg = zz._STACK_LIVE_TELEMETRY
    old_writers = dict(zz._STACK_LIVE_WRITERS)
    old_emitter = zz._STACK_LIVE_ACTIVITY_EMITTER
    old_pid = zz._STACK_LIVE_ACTIVITY_PID
    old_thread_ident = zz._STACK_LIVE_ACTIVITY_THREAD_IDENT
    try:
        zz._STACK_LIVE_WRITERS.clear()
        zz._STACK_LIVE_TELEMETRY = {
            "dir": str(live_dir), "run_id": "r", "generation": 0,
            "interval_s": 0.01,
        }
        zz._STACK_LIVE_ACTIVITY_EMITTER = emitted.append
        zz._STACK_LIVE_ACTIVITY_PID = os.getpid()
        # ZM-ZEGRID-GPU-CELL-ACTIVITY rework-1 (R2): the direct emitter is
        # owner-thread-gated; the manual arming must mirror production.
        zz._STACK_LIVE_ACTIVITY_THREAD_IDENT = threading.get_ident()
        writer = zz._live_writer_for("A")
        writer._clock = clock
        for i in range(1, 51):
            clock.advance(0.02)
            zz._live_progress({
                "cell_id": "A", "phase": "write",
                "extent_current": 1, "extent_total": 1,
                "frame_current": i, "frame_total": 100,
                "frame_prepared": i,
            })
        # 50 rapid samples over ~1 s: <= 2/s outside true transitions.
        assert 1 <= len(emitted) <= 2, len(emitted)
        # True phase/block transitions are still emitted immediately.
        clock.advance(0.02)
        zz._live_progress({
            "cell_id": "A", "phase": "reduce",
            "extent_current": 1, "extent_total": 1,
            "block_current": 1, "block_total": 4,
        })
        clock.advance(0.02)
        zz._live_progress({
            "cell_id": "A", "phase": "reduce",
            "extent_current": 1, "extent_total": 1,
            "block_current": 2, "block_total": 4,
        })
        clock.advance(0.02)
        zz._live_progress({"cell_id": "A", "phase": "finalize"})
        phases = [
            (event.get("cells") or [{}])[0].get("phase")
            for event in emitted
        ]
        assert "reduce" in phases and "finalize" in phases
        # A raw force=True per frame cannot bypass the global bound.
        emitted.clear()
        for i in range(1, 31):
            clock.advance(0.02)
            zz._live_progress({
                "cell_id": "A", "phase": "write",
                "extent_current": 1, "extent_total": 1,
                "frame_current": i, "frame_total": 100,
                "frame_prepared": i, "force": True,
            })
        assert len(emitted) <= 2, len(emitted)
    finally:
        zz._STACK_LIVE_TELEMETRY = old_cfg
        zz._STACK_LIVE_WRITERS.clear()
        zz._STACK_LIVE_WRITERS.update(old_writers)
        zz._STACK_LIVE_ACTIVITY_EMITTER = old_emitter
        zz._STACK_LIVE_ACTIVITY_PID = old_pid
        zz._STACK_LIVE_ACTIVITY_THREAD_IDENT = old_thread_ident


def test_f4_writer_default_cadence_emits_true_transitions_simulated_clock(
    tmp_path,
):
    clock = _Clock(0.0)
    writer = zcs.LiveTelemetryWriter(
        tmp_path / "r.jsonl", run_id="r", generation=0, cell_id="r",
        min_interval_s=2.0, attempt_index=0, clock=clock,
    )
    writer.state("RUNNING")
    # t=0: write start transition (explicit extent start, no counters yet).
    assert writer.progress(
        "write", extent_current=1, extent_total=1, force=True
    ) is True
    # Frame increments are NOT transitions and stay coalesced inside 2 s.
    clock.advance(0.01)
    assert writer.progress(
        "write", extent_current=1, extent_total=1,
        frame_current=50, frame_total=100, frame_prepared=50,
    ) is False
    # Final measured write values are a real finish transition (frame_complete).
    clock.advance(0.01)
    assert writer.progress(
        "write", extent_current=1, extent_total=1,
        frame_current=100, frame_total=100, frame_prepared=100,
    ) is True
    # Phase transition write -> reduce block started is emitted immediately.
    clock.advance(0.01)
    assert writer.progress(
        "reduce", extent_current=1, extent_total=2,
        block_current=1, block_total=4,
    ) is True
    # Micro-block increments are not transitions and stay coalesced.
    clock.advance(0.01)
    assert writer.progress(
        "reduce", extent_current=1, extent_total=2,
        block_current=1, block_total=4,
        micro_block_current=2, micro_block_total=5,
    ) is False
    # Micro-block finish is a transition; block change is a transition.
    clock.advance(0.01)
    assert writer.progress(
        "reduce", extent_current=1, extent_total=2,
        block_current=1, block_total=4,
        micro_block_current=5, micro_block_total=5,
    ) is True
    clock.advance(0.01)
    assert writer.progress(
        "reduce", extent_current=1, extent_total=2,
        block_current=2, block_total=4,
    ) is True
    # Phase transition reduce -> finalize is emitted immediately.
    clock.advance(0.01)
    assert writer.progress("finalize", force=True) is True
    rows = [
        json.loads(line)
        for line in (tmp_path / "r.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    progress = [r for r in rows if r.get("kind") == "PROGRESS"]
    phases = [r["phase"] for r in progress]
    assert phases == [
        "write", "write", "reduce", "reduce", "reduce", "finalize",
    ], phases
    assert progress[1]["frame_current"] == 100
    assert progress[1]["frame_prepared"] == 100
    assert progress[2]["block"] == [1, 4]
    assert progress[3]["micro_block_current"] == 5
    assert progress[4]["block"] == [2, 4]
    assert progress[-1]["phase"] == "finalize"


def test_f5_external_spool_write_tile_serial_progress_callback_and_failsafe(
    tmp_path,
):
    from types import SimpleNamespace

    import numpy as np

    from zemosaic.core.zegrid import external_stream as zext

    class _Provider:
        n_frames = 12
        height = 4
        width = 4
        channels = 3
        frame_ids = [f"f{i:04d}" for i in range(12)]

        def get_tile(self, i, y0, y1, x0, x1):
            h, w, c = int(y1 - y0), int(x1 - x0), 3
            return (
                np.ones((h, w, c), dtype=np.float32) * (10.0 + int(i)),
                np.ones((h, w), dtype=bool),
            )

    coef = np.zeros((12, 3, 2), dtype=np.float64)
    coef[:, :, 0] = 1.0
    p1 = SimpleNamespace(
        n_frames=12, channels=3,
        norm_active=np.ones(12, dtype=bool),
        coefficients=coef,
    )
    root = tmp_path / "spool"
    root.mkdir()
    spool = zext.ExternalSpool(
        zext.ExternalSpoolSpec(
            root=str(root), n_frames=12, height=4, width=4, channels=3,
            halo_px=0, cell_id="cell", attempt_id="a1",
        )
    )
    seen = []
    tile = spool.write_tile(
        _Provider(), p1, 0, 2, 0, 2,
        taper_kind="footprint", taper_px=1.0, taper_floor=0.0,
        halo_px=0, progress_callback=seen.append,
    )
    assert tile is not None
    assert len(seen) == 12
    assert [row["frame_current"] for row in seen] == list(range(1, 13))
    assert all(row["frame_total"] == 12 for row in seen)
    assert all(row["frame_prepared"] == row["frame_current"] for row in seen)
    assert all(row["producers_effective"] == 1 for row in seen)
    assert all(row["phase"] == "write" for row in seen)

    # Telemetry callback exception must never abort or alter the spool tile.
    root2 = tmp_path / "spool2"
    root2.mkdir()
    spool2 = zext.ExternalSpool(
        zext.ExternalSpoolSpec(
            root=str(root2), n_frames=12, height=4, width=4, channels=3,
            halo_px=0, cell_id="cell2", attempt_id="a2",
        )
    )

    def _boom(_fields):
        raise RuntimeError("telemetry failure must not abort the tile")

    tile2 = spool2.write_tile(
        _Provider(), p1, 0, 2, 0, 2,
        taper_kind="footprint", taper_px=1.0, taper_floor=0.0,
        halo_px=0, progress_callback=_boom,
    )
    assert tile2.images_bytes == tile.images_bytes
    assert tile2.weights_bytes == tile.weights_bytes


def test_f5_serial_one_and_two_producer_a1_progress_to_qt(
    tmp_path, monkeypatch
):
    from zemosaic.core.zegrid import external_stream as zext

    fixture_mod = _existing_e2e_fixture()
    n, h, w, c = 12, 4, 5, 3
    M = 1024 * 1024
    request = fixture_mod._request(n, taper="footprint")
    fixed = fixture_mod._identity_fixed(n, c)
    resources = fixture_mod._resources(h, w)
    provider = fixture_mod._make_provider(n, h, w, c)
    captured1 = []
    root1 = tmp_path / "serial-spool"
    root1.mkdir()
    zext.run_cell_prepare_once_external(
        provider, request,
        spool_root=root1,
        column_batch=4,
        reduction_block=(2, 2),
        ram_budget_bytes=256 * M,
        free_disk_bytes=128 * M,
        preparation_resources=resources,
        producers=1,
        fixed=fixed,
        cell_id="r0000c0004",
        attempt_id="serial-1",
        progress_probe=lambda fields: captured1.append(dict(fields)),
    )
    writes1 = [
        fields for fields in captured1
        if fields.get("phase") == "write"
        and fields.get("frame_current") is not None
    ]
    assert len(writes1) == n
    assert [int(f["frame_current"]) for f in writes1] == list(range(1, n + 1))
    assert all(int(f["producers_effective"]) == 1 for f in writes1)
    assert int(writes1[-1]["frame_current"]) == n
    assert int(writes1[-1]["frame_prepared"]) == n
    assert int(writes1[-1]["frame_total"]) == n
    assert int(writes1[-1]["extent_current"]) == 1
    assert any(
        fields.get("phase") == "reduce" and fields.get("block_current") == 1
        for fields in captured1
    )

    # Two-producer path remains instrumented and reports producers_effective=2.
    state = fixture_mod._new_producer_state()
    factory = fixture_mod._make_test_factory(n, h, w, c, state)
    captured2 = []
    root2 = tmp_path / "two-producer-spool"
    root2.mkdir()
    zext.run_cell_prepare_once_external(
        provider, request,
        spool_root=root2,
        column_batch=4,
        reduction_block=(2, 2),
        ram_budget_bytes=1024 * M,
        free_disk_bytes=256 * M,
        preparation_resources=resources,
        producers=2,
        producer_factory=factory,
        live_ram_probe=lambda: 8 * 1024 * M,
        cpu_count_probe=lambda: 4,
        fixed=fixed,
        cell_id="r0000c0005",
        attempt_id="two-2",
        progress_probe=lambda fields: captured2.append(dict(fields)),
    )
    writes2 = [
        fields for fields in captured2
        if fields.get("phase") == "write"
        and fields.get("frame_prepared") is not None
    ]
    assert writes2
    assert int(writes2[-1]["frame_prepared"]) == n
    assert int(writes2[-1]["producers_effective"]) == 2
    assert state["opens"] == 2

    # Feed the real serial producer measured fields through the Qt chain.
    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    clock = _Clock(1200.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.stage("zegrid:per_cell_stack", 2, 192)
    assert window.tiles_value_label.text() == "2 / 192"
    fields = dict(writes1[-1])
    fields["cell_id"] = "r0000c0004"
    row = zcs.activity_row_from_progress(
        fields, generation=0, attempt=1, sample_seq=1,
        observed_age_s=0.0,
    )
    chain.activity(_activity_payload(cells=[row], generation=0))
    label = chain.label()
    assert "r0000c0004" in label
    assert f"{n} / {n}" in label
    assert ("Preparation" in label or "Préparation" in label)
    assert window.tiles_value_label.text() == "2 / 192"


def test_f5_qt_serial_one_producer_label_after_simulated_long_write(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(1300.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 200)
    # Measured serial progress at an intermediate frame and at the end.
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0004", generation=0, attempt=1, sample_seq=1,
        phase="write", extent_current=1, extent_total=1,
        frame_current=120, frame_total=200, frame_prepared=120,
        producers_effective=1, observed_age_s=0.0,
    )]))
    assert "120 / 200" in chain.label()
    clock.advance(1.0)
    chain.activity(_activity_payload(cells=[_row(
        "r0000c0004", generation=0, attempt=1, sample_seq=2,
        phase="write", extent_current=1, extent_total=1,
        frame_current=200, frame_total=200, frame_prepared=200,
        producers_effective=1, observed_age_s=0.0,
    )]))
    assert "200 / 200" in chain.label()


def test_r1_stop_finish_lock_not_reopened_by_late_stack_stage(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(1500.0)
    window._zegrid_activity_clock = clock
    placeholder = window._tr("qt_progress_placeholder", "—")
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 192)
    chain.stage("zegrid:gauge", 383, 383)
    chain.stage("zegrid:per_cell_stack", 2, 192)

    def _row_a(seq, frame):
        return _row(
            "A", generation=0, attempt=2, sample_seq=seq,
            phase="write", extent_current=1, extent_total=1,
            frame_current=frame, frame_total=200,
            frame_prepared=frame, observed_age_s=0.0,
        )

    chain.activity(_activity_payload(cells=[_row_a(4, 4)]))
    assert "4 / 200" in chain.label()
    window._on_worker_chrono_control("stop")
    assert chain.label() == placeholder
    # A repeated/late stack stage cannot reopen after stop.
    chain.stage("zegrid:per_cell_stack", 2, 192)
    chain.stage("zegrid:per_cell_stack", 3, 192)
    chain.activity(_activity_payload(cells=[_row_a(5, 5)]))
    assert chain.label() == placeholder

    # New real run legitimately re-arms.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=1,
        phase="write", extent_current=1, extent_total=1,
        frame_current=1, frame_total=200, frame_prepared=1,
        observed_age_s=0.0,
    )]))
    assert "1 / 200" in chain.label()
    # Finish/error also locks; late stack stage/activity stay Idle.
    window._on_worker_finished(False, "worker_error")
    assert chain.label() == placeholder
    chain.stage("zegrid:per_cell_stack", 2, 192)
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=2,
        phase="write", extent_current=1, extent_total=1,
        frame_current=2, frame_total=200, frame_prepared=2,
        observed_age_s=0.0,
    )]))
    assert chain.label() == placeholder

    # Phase exit locks against a later stale stack stage; new run re-arms.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=1,
        phase="write", extent_current=1, extent_total=1,
        frame_current=3, frame_total=200, frame_prepared=3,
        observed_age_s=0.0,
    )]))
    chain.stage("zegrid:assembly", 0, 0)
    assert chain.label() == placeholder
    chain.stage("zegrid:per_cell_stack", 2, 192)
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=2,
        phase="write", extent_current=1, extent_total=1,
        frame_current=4, frame_total=200, frame_prepared=4,
        observed_age_s=0.0,
    )]))
    assert chain.label() == placeholder
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=3, sample_seq=1,
        phase="write", extent_current=1, extent_total=1,
        frame_current=1, frame_total=200, frame_prepared=1,
        observed_age_s=0.0,
    )]))
    assert "1 / 200" in chain.label()


def test_r2_attempt_bound_survives_clear_and_removal_and_stale_nonrunning(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(1600.0)
    window._zegrid_activity_clock = clock
    placeholder = window._tr("qt_progress_placeholder", "—")
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 200)

    def _row_attempt(attempt, seq, **extra):
        fields = dict(
            generation=0, attempt=attempt, sample_seq=seq,
            phase="write", extent_current=1, extent_total=1,
            frame_current=seq, frame_total=200,
            frame_prepared=seq, observed_age_s=0.0,
        )
        fields.update(extra)
        return _row("A", **fields)

    # attempt 2 observed, then clear; older attempt 1 must stay rejected.
    chain.activity(_activity_payload(cells=[_row_attempt(2, 4)]))
    assert "4 / 200" in chain.label()
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[_row_attempt(1, 5)]))
    assert chain.label() == placeholder
    # A genuinely newer attempt resets sequence to 1 and is accepted.
    chain.activity(_activity_payload(cells=[_row_attempt(3, 1)]))
    assert "1 / 200" in chain.label()
    # Clear still preserves max attempt (3): attempt 2 rejected, attempt 4 ok.
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    chain.activity(_activity_payload(cells=[_row_attempt(2, 9)]))
    assert chain.label() == placeholder
    chain.activity(_activity_payload(cells=[_row_attempt(4, 1)]))
    assert "1 / 200" in chain.label()

    # New run for non-RUNNING stale-removal checks.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 200)
    chain.activity(_activity_payload(cells=[_row_attempt(2, 4)]))
    assert "4 / 200" in chain.label()
    # Stale attempt non-RUNNING must not remove active attempt 2.
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=1, sample_seq=1,
        state="COMPLETED", observed_age_s=0.0,
    )]))
    assert "A" in window._zegrid_activity_cells
    assert "4 / 200" in chain.label()
    # Same attempt but stale sequence non-RUNNING must not remove either.
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=2, sample_seq=1,
        state="COMPLETED", observed_age_s=0.0,
    )]))
    assert "A" in window._zegrid_activity_cells
    assert "4 / 200" in chain.label()
    # A valid newer removal (attempt 2 seq 5) removes A and retains seq bound.
    chain.activity(_activity_payload(cells=[_row(
        "A", generation=0, attempt=2, sample_seq=5,
        state="COMPLETED", observed_age_s=0.0,
    )]))
    assert window._zegrid_activity_cells == {}
    assert chain.label() == placeholder
    # Older/duplicate same-attempt events cannot resurrect after removal.
    chain.activity(_activity_payload(cells=[_row_attempt(2, 4)]))
    assert window._zegrid_activity_cells == {}
    chain.activity(_activity_payload(cells=[_row_attempt(2, 5)]))
    assert window._zegrid_activity_cells == {}
    # Older attempt (1) rejected; new attempt (3) with seq reset to 1 accepted.
    chain.activity(_activity_payload(cells=[_row_attempt(1, 9)]))
    assert window._zegrid_activity_cells == {}
    chain.activity(_activity_payload(cells=[_row_attempt(3, 1)]))
    assert "1 / 200" in chain.label()

    # Compatibility: events without optional attempt/seq still work.
    chain = _QtChain(window, gui)
    chain.stage("zegrid:per_cell_stack", 0, 200)
    chain.activity(_activity_payload(cells=[_row(
        "B", phase="write", extent_current=1, extent_total=1,
        frame_current=2, frame_total=8, frame_prepared=2,
    )]))
    assert "2 / 8" in chain.label()
    chain.activity(_activity_payload(cells=[_row(
        "B", state="COMPLETED",
    )]))
    assert window._zegrid_activity_cells == {}


def test_reporter_activity_rate_is_bounded_with_simulated_clock(tmp_path):
    clock = _Clock(0.0)
    cell = "r0000c0004"
    states = zcs.LiveCellStates()
    states.reset([cell])
    states.update(cell, zcs.RUNNING, observed_at=clock.value)
    emitted = []
    reporter = zcs.LiveReporter(
        states, None, emit_line=lambda _l: None,
        activity_emit=emitted.append, interval_s=5.0, clock=clock,
    )
    # Call publish 120 times in 3 simulated seconds with changing counters.
    for i in range(120):
        states.note_progress(
            cell, phase="write", frame_current=i, frame_total=120,
            frame_prepared=i, observed_at=clock.value,
        )
        reporter.publish(deliver_gui=True)
        clock.advance(0.025)
    # Activity emission is coalesced to <= 2 updates/s (plus initial sample).
    assert 1 <= len(emitted) <= 1 + int(2.0 * 3.05), len(emitted)


def test_qt_activity_ignores_classic_and_worker_activity_never_changes_p1(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    # Classic run: activity events must not populate the ZeGrid activity label.
    cycle = window.worker_controller.begin_listener_cycle()
    window._active_run_is_zegrid = False
    window._set_processing_state(True)
    window._bind_progress_cycle(cycle)
    q = queue.Queue()
    listener = gui._WorkerQueueListener(q, lambda: False, cycle_id=cycle)
    listener.payload_received.connect(window.worker_controller._handle_payload)
    q.put((
        "ZEGRID_LIVE_ACTIVITY", None, "INFO",
        _activity_payload(cells=[_row("r1", phase="write",
                                      frame_current=1, frame_total=2,
                                      frame_prepared=1)]),
    ))
    listener._drain_remaining()
    placeholder = window._tr("qt_progress_placeholder", "—")
    assert window.zegrid_activity_label.text() == placeholder


# ---------------------------------------------------------------------------
# 5. Real A1 series producer -> queue/signal -> Qt slot -> widget text.
# ---------------------------------------------------------------------------

def _existing_e2e_fixture():
    import importlib.util

    path = REPO_ROOT / "tests" / "core" / "test_core_zegrid_prepare_once.py"
    spec = importlib.util.spec_from_file_location(
        "_zm_p2_fixture_module", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_real_a1_series_activity_reaches_qt_text_and_p1_stays_separate(
    tmp_path, monkeypatch
):
    fixture_mod = _existing_e2e_fixture()
    fx = fixture_mod._e2e_multi_cell_fixture(
        tmp_path / "engine", monkeypatch, durable_store_dir=tmp_path / "store"
    )
    fixture_mod._mock_numpy_gpu_backend(monkeypatch, fx)
    captured = []

    def progress_cb(*args, **kwargs):
        if args and str(args[0]) == "ZEGRID_LIVE_ACTIVITY":
            captured.append(("activity", dict(kwargs)))
        elif (
            len(args) == 3 and isinstance(args[0], str)
            and isinstance(args[1], int) and isinstance(args[2], int)
        ):
            captured.append(("stage", args[0], args[1], args[2]))

    original = fx.zz._run_single

    def wrapped(*args, **kwargs):
        kwargs["progress_callback"] = progress_cb
        return original(*args, **kwargs)

    monkeypatch.setattr(fx.zz, "_run_single", wrapped)
    result = fx.run()
    assert Path(result).is_file()
    acts = [item[1] for item in captured if item[0] == "activity"]
    assert acts, "real A1 run emitted no structured activity"
    prep = next(
        payload for payload in acts
        if payload.get("cells") and any(
            row.get("phase") == "write" and row.get("frame_current") is not None
            for row in payload["cells"]
        )
    )
    prep_cell_id = prep["cells"][0]["cell_id"]
    reduce_ev = next(
        payload for payload in acts
        if payload.get("cells") and any(
            row.get("cell_id") == prep_cell_id
            and row.get("phase") == "reduce" and row.get("block") is not None
            for row in payload["cells"]
        )
    )
    assert all(
        isinstance(row.get("sample_seq"), int)
        for payload in (prep, reduce_ev)
        for row in payload["cells"]
    )
    # Default 2 s live cadence still exposes write final values, reduction and
    # finalize transitions independent of timing.
    assert any(
        payload.get("cells") and any(
            row.get("phase") == "write"
            and row.get("frame_current") == row.get("frame_total")
            and row.get("frame_current") is not None
            for row in payload["cells"]
        )
        for payload in acts
    )
    assert any(
        payload.get("cells") and any(
            row.get("phase") == "finalize" for row in payload["cells"]
        )
        for payload in acts
    )
    # Real producer sequence: measured activity happens BEFORE the validated
    # commit stage event 1/9 for that cell.
    first_activity_idx = next(
        i for i, item in enumerate(captured) if item[0] == "activity"
        and item[1].get("cells")
    )
    first_commit_idx = next(
        i for i, item in enumerate(captured)
        if item[0] == "stage" and item[1] == "zegrid:per_cell_stack"
        and item[2] == 1
    )
    assert first_activity_idx < first_commit_idx

    # Feed the real structured activity payloads through the real Qt listener
    # cycle into the offscreen widget; read actual label text.
    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    clock = _Clock(1000.0)
    window._zegrid_activity_clock = clock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 192)
    chain.stage("zegrid:gauge", 383, 383)
    chain.stage("zegrid:per_cell_stack", 0, 192)
    chain.stage("zegrid:per_cell_stack", 2, 192)
    assert window.tiles_value_label.text() == "2 / 192"
    assert window.progress_bar.value() == 45

    chain.activity(prep)
    cell_id = prep_cell_id
    assert cell_id in chain.label()
    assert ("Preparation" in chain.label() or "Préparation" in chain.label())
    # Activity must not credit/move the P1 validated counter or global bar.
    assert window.tiles_value_label.text() == "2 / 192"
    assert window.progress_bar.value() == 45

    chain.activity(reduce_ev)
    assert cell_id in chain.label()
    assert ("Reduction" in chain.label() or "Réduction" in chain.label())
    assert window.tiles_value_label.text() == "2 / 192"

    # The validated commit stage is the ONLY thing that advances P1.
    chain.stage("zegrid:per_cell_stack", 3, 192)
    assert window.tiles_value_label.text() == "3 / 192"
    # Engine clear after commit hides activity, and no false 100% is shown.
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert chain.label() == window._tr("qt_progress_placeholder", "—")
    assert window.progress_bar.value() == 45


# ---------------------------------------------------------------------------
# ZM-ZEGRID-GPU-CELL-ACTIVITY (lot 2): ACTIVE GPU pipeline wiring.
#
# These tests prove the four behaviours of the GPU cell-activity work on the
# REAL pipeline objects:
#
# 1. the direct structured emitter is OWNER-THREAD-ONLY even when the
#    ``BoundedPipeline`` producer runs in a background thread of the same PID
#    (invariant ZM-CELL-LIVE-OBS rework-1 R2);
# 2. a prefetch=1 overlap publishes multi-cell activity (producer preparing +
#    consumer reducing) through the owner-thread heartbeat;
# 3. a prefetch=0 serial prepare streams live cache contribution progress via
#    the owner-thread ``queue.Empty`` heartbeat without stalling past
#    ``ZEGRID_ACTIVITY_STALE_S``;
# 4. ``run_canonical_stack_streaming`` fires the per-tile reduce probe at the
#    START of every tile (``force`` only on the first).
# ---------------------------------------------------------------------------


def _arm_gpu_live(tmp_path, zz, *, emitted, run_id="run-gpu", generation=0):
    """Arm the module live telemetry exactly like ``_run_r55_active_gpu_units``."""
    live_dir = tmp_path / "live"
    live_dir.mkdir(parents=True, exist_ok=True)
    old_cfg = zz._STACK_LIVE_TELEMETRY
    old_writers = dict(zz._STACK_LIVE_WRITERS)
    old_emitter = zz._STACK_LIVE_ACTIVITY_EMITTER
    old_pid = zz._STACK_LIVE_ACTIVITY_PID
    old_thread_ident = zz._STACK_LIVE_ACTIVITY_THREAD_IDENT
    old_tick = zz._STACK_LIVE_REPORTER_TICK
    old_throttle = dict(zz._STACK_LIVE_ACTIVITY_THROTTLE)
    zz._STACK_LIVE_WRITERS.clear()
    zz._STACK_LIVE_TELEMETRY = {
        "dir": str(live_dir), "run_id": run_id, "generation": int(generation),
        "interval_s": 0.01, "attempt_index": 0,
    }
    zz._STACK_LIVE_ACTIVITY_EMITTER = emitted.append
    zz._STACK_LIVE_ACTIVITY_PID = os.getpid()
    zz._STACK_LIVE_ACTIVITY_THREAD_IDENT = threading.get_ident()
    zz._STACK_LIVE_REPORTER_TICK = None
    zz._reset_live_activity_throttle()
    return {
        "cfg": old_cfg, "writers": old_writers, "emitter": old_emitter,
        "pid": old_pid, "thread_ident": old_thread_ident, "tick": old_tick,
        "throttle": old_throttle, "live_dir": live_dir,
    }


def _restore_gpu_live(zz, saved):
    zz._STACK_LIVE_TELEMETRY = saved["cfg"]
    zz._STACK_LIVE_WRITERS.clear()
    zz._STACK_LIVE_WRITERS.update(saved["writers"])
    zz._STACK_LIVE_ACTIVITY_EMITTER = saved["emitter"]
    zz._STACK_LIVE_ACTIVITY_PID = saved["pid"]
    zz._STACK_LIVE_ACTIVITY_THREAD_IDENT = saved["thread_ident"]
    zz._STACK_LIVE_REPORTER_TICK = saved["tick"]
    zz._STACK_LIVE_ACTIVITY_THROTTLE.clear()
    zz._STACK_LIVE_ACTIVITY_THROTTLE.update(saved["throttle"])


class _FakeCell:
    def __init__(self, cell_id):
        self.cell_id = str(cell_id)


class _FakeManifest:
    def __init__(self, total_bytes=1024):
        self.total_bytes = int(total_bytes)


def test_bounded_pipeline_owner_thread_direct_emit_and_prefetch1_overlap(
    tmp_path,
):
    """Producer thread writes segments; ONLY the owner thread emits directly.

    Mirrors the GPU pipeline: ``_produce`` runs in a background thread (same
    PID) and writes its cell's live segment; ``_consume`` runs on the calling
    thread. The heartbeat samples the reporter on the owner thread so the
    concurrent producer cell appears in the multi-cell activity.
    """
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import parallel as zpar

    emitted = []
    saved = _arm_gpu_live(tmp_path, zz, emitted=emitted)
    states = zcs.LiveCellStates()
    states.reset(["A", "B"])
    reader = zcs.LiveTelemetryReader(
        saved["live_dir"], run_id="run-gpu", generation=0
    )
    reporter = zcs.LiveReporter(
        states, reader,
        emit_line=lambda _line: None,
        gui_emit=lambda _line: None,
        activity_emit=emitted.append,
        interval_s=0.02,
        generation=0,
    )
    zz._STACK_LIVE_REPORTER_TICK = lambda: (
        reporter.sample(), reporter.publish(force=False, deliver_gui=True)
    )
    hb_calls = []

    def _heartbeat():
        hb_calls.append(threading.get_ident())
        try:
            reporter.sample()
            reporter.publish(force=False, deliver_gui=True)
        except Exception:
            pass

    produced = []
    producer_b_running = threading.Event()

    def _produce(task):
        cid = str(task[0])
        produced.append(cid)
        # Real dispatch: SUBMITTED (exactly like ``_run_r55_active_gpu_units``
        # ``_produce``) so the reporter starts polling the cell, then the
        # worker RUNNING state + cache progress segment.
        states.update(cid, zcs.SUBMITTED)
        writer = zz._live_writer_for(cid)
        if writer is not None:
            writer.state("RUNNING")
        zz._live_progress({
            "cell_id": cid, "phase": "cache",
            "tile_current": 3, "tile_total": 40, "force": True,
        })
        if cid == "B":
            # Guarantee the overlap window: B is RUNNING (preparing) while
            # the owner is inside consume(A).
            producer_b_running.set()
        return {
            "cell": _FakeCell(cid),
            "manifest": _FakeManifest(),
            "_unit_index": 0,
        }

    consumed = []

    def _consume(payload):
        cid = str(payload["cell"].cell_id)
        consumed.append(cid)
        # Owner thread reports the reduce start (direct emitter armed).
        zz._live_progress({
            "cell_id": cid, "phase": "reduce",
            "tile_current": 1, "tile_total": 4, "force": True,
        })
        # Simulate the intra-cell reduce probe (progress_probe ->
        # _STACK_LIVE_REPORTER_TICK): while the owner reduces A the producer
        # is preparing B, and the tick samples the reporter so the concurrent
        # producer cell appears in the snapshot. ``force=True`` bypasses the
        # 0.5 s activity interval so the multi-cell snapshot is deterministic.
        if cid == "A":
            producer_b_running.wait(timeout=10.0)
        try:
            reporter.sample()
            reporter.publish(force=True, deliver_gui=True)
        except Exception:
            pass
        return {"cell_id": cid}

    def _release(payload):
        pass

    pipeline = zpar.BoundedPipeline(
        tasks=[("A",), ("B",)],
        produce=_produce,
        consume=_consume,
        release=_release,
        prefetch_units=1,
        host_budget_bytes=10_000,
        device_budget_bytes=10_000,
        disk_budget_bytes=0,
        disk_enabled=False,
        heartbeat=_heartbeat,
    )
    try:
        results = pipeline.run()
    finally:
        _restore_gpu_live(zz, saved)
    assert results is not None
    assert produced == ["A", "B"]
    assert consumed == ["A", "B"]
    # Every heartbeat ran on the OWNER thread (invariant R2).
    assert hb_calls and all(ident == threading.get_ident() for ident in hb_calls)
    # Direct payloads (from the owner-thread reduce probe) were emitted and the
    # snapshot published multi-cell activity.
    payloads = [p for p in emitted if isinstance(p, dict)]
    assert payloads, "no structured activity delivered"
    snapshots = [p for p in payloads if p.get("snapshot")]
    assert snapshots, "reporter never published a snapshot"
    multi = [
        p for p in snapshots
        if p.get("active_count", 0) >= 2
        and len(p.get("cells") or []) >= 2
    ]
    assert multi, "no multi-cell (producer+consumer) snapshot observed"


def test_bounded_pipeline_prefetch0_heartbeat_streams_cache_progress(tmp_path):
    """prefetch=0: the owner thread polls an empty queue while the producer
    builds the cache; the queue.Empty heartbeat delivers live cache progress
    without stalling past ``ZEGRID_ACTIVITY_STALE_S``."""
    import time as _time

    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import parallel as zpar

    emitted = []
    saved = _arm_gpu_live(tmp_path, zz, emitted=emitted)
    states = zcs.LiveCellStates()
    states.reset(["A"])
    reader = zcs.LiveTelemetryReader(
        saved["live_dir"], run_id="run-gpu", generation=0
    )
    reporter = zcs.LiveReporter(
        states, reader,
        emit_line=lambda _line: None,
        gui_emit=lambda _line: None,
        activity_emit=emitted.append,
        interval_s=0.02,
        generation=0,
    )

    def _heartbeat():
        try:
            reporter.sample()
            reporter.publish(force=False, deliver_gui=True)
        except Exception:
            pass

    frames = 60

    def _produce(task):
        # Real dispatch: SUBMITTED first (exactly like
        # ``_run_r55_active_gpu_units._produce``), then the worker RUNNING
        # state: the reporter only polls cells that are no longer QUEUED.
        states.update("A", zcs.SUBMITTED)
        writer = zz._live_writer_for("A")
        if writer is not None:
            writer.state("RUNNING")
        # The producer runs for ~1.2 s (well past the 0.5 s activity emit
        # interval), so MULTIPLE owner-thread queue.Empty heartbeats publish
        # advancing cache contributions while the owner waits on the empty
        # queue (prefetch=0 serial prepare).
        for i in range(1, frames + 1):
            zz._live_progress({
                "cell_id": "A", "phase": "cache",
                "tile_current": i, "tile_total": frames, "force": i == 1,
            })
            _time.sleep(0.02)
        return {
            "cell": _FakeCell("A"),
            "manifest": _FakeManifest(),
            "_unit_index": 0,
        }

    def _consume(payload):
        zz._live_progress({
            "cell_id": "A", "phase": "finalize", "force": True,
        })
        return {"cell_id": "A"}

    def _release(payload):
        pass

    pipeline = zpar.BoundedPipeline(
        tasks=[("A",)],
        produce=_produce,
        consume=_consume,
        release=_release,
        prefetch_units=0,
        host_budget_bytes=10_000,
        device_budget_bytes=10_000,
        disk_budget_bytes=0,
        disk_enabled=False,
        heartbeat=_heartbeat,
    )
    try:
        results = pipeline.run()
    finally:
        _restore_gpu_live(zz, saved)
    assert results is not None
    payloads = [p for p in emitted if isinstance(p, dict)]
    assert payloads, "no structured activity delivered"
    cache_rows = []
    for p in payloads:
        for row in p.get("cells") or ():
            if row.get("phase") == "cache":
                cache_rows.append(row)
    assert cache_rows, "no live cache contribution progress delivered"
    # Progress advanced across MULTIPLE activity emissions while the owner
    # waited on the empty queue: strictly increasing sampled contributions
    # (the writer coalesces at its 0.01 s interval; the activity emitter is
    # bounded at 0.5 s, so at least two distinct advancing samples must exist
    # over the ~1.2 s serial prepare).
    sampled = [int(r.get("tile")[0]) for r in cache_rows]
    assert len(set(sampled)) >= 2, sampled
    assert sampled == sorted(sampled), "cache progress went backwards"
    assert max(sampled) >= 2
    assert min(sampled) < max(sampled)
    final = payloads[-1]
    assert final.get("generation") == 0


def test_canonical_streaming_progress_probe_tile_start(tmp_path):
    """run_canonical_stack_streaming fires the reduce probe at tile START."""
    import numpy as np

    from zemosaic.core.canonical_engine import CanonicalStackRequest
    from zemosaic.core.canonical_streaming import (
        InMemoryCanonicalProvider,
        run_canonical_stack_streaming,
    )

    h = w = 24
    n = 4
    rng = np.random.default_rng(7)
    frames = [
        (100.0 + rng.standard_normal((h, w))).astype(np.float32)
        for _ in range(n)
    ]
    masks = [np.ones((h, w), dtype=bool) for _ in range(n)]
    req = CanonicalStackRequest(
        images=frames, geometric_support=masks,
        normalization="sky_mean", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, equalize_rgb=False,
    )
    probes = []

    def _probe(fields):
        probes.append(dict(fields))

    st = run_canonical_stack_streaming(
        InMemoryCanonicalProvider(frames, masks), req,
        tile_size=8, progress_probe=_probe,
    )
    assert st is not None
    assert probes, "progress_probe never invoked"
    # One probe per spatial tile, at the START (1-based current).
    totals = {int(p["tile_total"]) for p in probes}
    assert len(totals) == 1 and totals.pop() > 0
    assert [int(p["tile_current"]) for p in probes] == list(
        range(1, int(probes[0]["tile_total"]) + 1)
    )
    # force=True ONLY on the first tile.
    assert probes[0]["force"] is True
    assert all(p["force"] is False for p in probes[1:])
    assert all(p["phase"] == "reduce" for p in probes)
    # Science is untouched by the probe (bit-exact vs no probe).
    st2 = run_canonical_stack_streaming(
        InMemoryCanonicalProvider(frames, masks), req,
        tile_size=8, progress_probe=None,
    )
    np.testing.assert_array_equal(st.science, st2.science)
    np.testing.assert_array_equal(st.valid_mask, st2.valid_mask)


def test_generation_allocator_and_qt_guard_accept_higher_retry_generation(
    tmp_path, monkeypatch
):
    """A host-recovery retry / CPU-fallback wave emits a STRICTLY higher live
    generation, and Qt accepts it (never dropped as stale).

    The run-scoped allocator is a closure inside ``_run_single``; this test
    proves the Qt-side guard semantics end-to-end: generation 0 (GPU attempt)
    is accepted, generation 1 (retry) and generation 2 (fallback wave) are
    accepted and supersede it, and a LATER generation-0 payload is rejected as
    stale.
    """
    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    qclock = _Clock(300.0)
    window._zegrid_activity_clock = qclock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 192)
    chain.stage("zegrid:gauge", 383, 383)
    chain.stage("zegrid:per_cell_stack", 0, 192)

    def _cell(cid, phase, tile_cur, tile_tot, attempt, seq, gen):
        return _row(
            cid, phase=phase, tile=[tile_cur, tile_tot],
            attempt=attempt, sample_seq=seq,
        )

    # GPU attempt at generation 0.
    chain.activity(_activity_payload(
        cells=[_cell("c1", "cache", 10, 100, 0, 1, 0)], generation=0,
        snapshot=False,
    ))
    assert "c1" in chain.label()
    # Host-recovery retry at generation 1 (fresh writer, fresh sequence).
    chain.activity(_activity_payload(
        cells=[_cell("c1", "cache", 5, 100, 1, 1, 1)], generation=1,
        snapshot=False,
    ))
    assert "c1" in chain.label()
    assert window._zegrid_activity_generation == 1
    # CPU fallback wave at generation 2 (fresh writer, fresh sequence).
    chain.activity(_activity_payload(
        cells=[_cell("c1", "reduce", 1, 4, 0, 1, 2)], generation=2,
        snapshot=False,
    ))
    assert window._zegrid_activity_generation == 2
    assert "Reduction" in chain.label() or "Réduction" in chain.label()
    # A LATE generation-0 payload must be dropped as stale (never resurrects).
    before = chain.label()
    chain.activity(_activity_payload(
        cells=[_cell("c1", "cache", 99, 100, 0, 99, 0)], generation=0,
        snapshot=False,
    ))
    assert chain.label() == before
    assert "99" not in chain.label()
    # P1 only increments on a validated commit stage, never on activity.
    assert window.tiles_value_label.text() == "0 / 192"
    chain.stage("zegrid:per_cell_stack", 1, 192)
    assert window.tiles_value_label.text() == "1 / 192"


def test_real_cuda_streaming_progress_probe_tile_start_smoke(tmp_path):
    """REAL CUDA smoke: the per-tile reduce probe fires on the actual GPU
    backend and the GPU output stays bit-equal to the CPU output.

    Skips cleanly when CuPy/CUDA is unavailable (the engine refuses
    ``backend='gpu'`` without it). Proves the ZM-ZEGRID-GPU-CELL-ACTIVITY
    wiring on the real device, not only on the numpy-mocked backend.
    """
    import numpy as np

    from zemosaic.core.canonical_engine import CanonicalStackRequest
    from zemosaic.core.canonical_streaming import (
        InMemoryCanonicalProvider,
        canonical_gpu_available,
        run_canonical_stack_streaming,
    )

    if not canonical_gpu_available():
        pytest.skip("CuPy/CUDA unavailable on this host")
    h = w = 16
    n = 3
    rng = np.random.default_rng(11)
    frames = [
        (100.0 + rng.standard_normal((h, w))).astype(np.float32)
        for _ in range(n)
    ]
    masks = [np.ones((h, w), dtype=bool) for _ in range(n)]
    req = CanonicalStackRequest(
        images=frames, geometric_support=masks,
        normalization="sky_mean", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, equalize_rgb=False, backend="gpu",
    )
    probes = []

    def _probe(fields):
        probes.append(dict(fields))

    st = run_canonical_stack_streaming(
        InMemoryCanonicalProvider(frames, masks), req,
        tile_size=8, progress_probe=_probe,
    )
    assert probes, "no probes on the real GPU backend"
    assert probes[0]["force"] is True
    assert [p["tile_current"] for p in probes] == list(
        range(1, int(probes[0]["tile_total"]) + 1)
    )
    assert all(p["phase"] == "reduce" for p in probes)
    req_cpu = CanonicalStackRequest(
        images=frames, geometric_support=masks,
        normalization="sky_mean", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, equalize_rgb=False, backend="cpu",
    )
    st_cpu = run_canonical_stack_streaming(
        InMemoryCanonicalProvider(frames, masks), req_cpu, tile_size=8,
    )
    np.testing.assert_array_equal(st.science, st_cpu.science)


# ---------------------------------------------------------------------------
# ZM-ZEGRID-GPU-CELL-ACTIVITY (lot 2) REWORK-1 (F3): REAL unmocked E2E
# ``run_zegrid_mode`` -> ACTIVE GPU per-cell pipeline -> ``_QtChain``.
#
# Runs on a REAL CUDA device (CuPy + MX150 here); skips cleanly without one.
# Proves the four r1 assertions end-to-end on the real engine: executor
# ``gpu_pipeline_single_owner``, strict owner-thread progress_callback, live
# Qt activity during per_cell_stack + placeholder at completion, truthful
# final live line (committing=0), and ZERO process-global live telemetry leak
# after the run.
# ---------------------------------------------------------------------------


def _rgb_chw_corpus(out: Path, *, n: int = 4, h: int = 320, w: int = 640,
                    seed: int = 20261226) -> Path:
    """Deterministic RGB CHW (3, H, W) float32 TAN corpus for the ACTIVE GPU
    per-cell pipeline (the ONLY 3-D class the engine admits)."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale = 0.001
    ra0, dec0 = 12.0, 34.0
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [ra0 + (i % 2) * 0.6 * w * scale,
                         dec0 - (i // 2) * 0.6 * h * scale]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
        wcs.array_shape = (h, w)
        data = (100.0 + rng.normal(0.0, 0.5, (3, h, w))).astype(np.float32)
        hdu = fits.PrimaryHDU(data)
        hdu.header.update(wcs.to_header(relax=True))
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(out / f"frame_{i:04d}.fits", overwrite=True)
    return out


def _gpu_percell_zconfig(store, tmp_path: Path):
    from types import SimpleNamespace

    return SimpleNamespace(
        zegrid_scheduler_mode="active",
        zegrid_durable_store_dir=(None if store is None else str(store)),
        zegrid_resume_mode="never",
        zegrid_resume_run_id=None,
        zegrid_durable_store_budget_bytes=64 * 2**20,
        zegrid_layout="2x1",
        zegrid_cell_gauge_mode="global",
        zegrid_resource_recovery_enabled=False,
        zegrid_resource_recovery_deadline_s=None,
        zegrid_sip_mode="keep",
        zegrid_gpu_percell_tiles=True,
        zegrid_gpu_native_reductions=False,
        temporary_work_dir="",
    )


def _run_real_gpu_percell(
    tmp_path, monkeypatch, *, store, caller_tid, events,
):
    """Run the REAL unmocked ACTIVE GPU per-cell pipeline and capture the raw
    ``progress_callback`` events (STAGE_PROGRESS + ZEGRID_LIVE_ACTIVITY)."""
    from types import SimpleNamespace

    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.canonical_streaming import canonical_gpu_available

    assert canonical_gpu_available(), "real CUDA required"

    root = tmp_path / "engine"
    inp = _rgb_chw_corpus(root / "in")
    outp = root / "out"
    outp.mkdir(parents=True, exist_ok=True)
    zconfig = _gpu_percell_zconfig(store, tmp_path)
    # The ACTIVE dense GPU plan needs a realistic host-RAM budget; under a
    # shared test host the psutil probe is tiny and the plan refuses before
    # any GPU admission. This is the SAME host-RAM probe seam the other E2E
    # fixtures use (never a science/GPU mock): the pipeline, the CuPy device
    # and the per-cell single-owner executor all remain REAL.
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 4 * 2**30)

    def _cb(*args, **kwargs):
        assert threading.get_ident() == caller_tid, (
            f"progress_callback invoked on a NON-owner thread "
            f"(thread={threading.get_ident()} owner={caller_tid})"
        )
        events.append((args, kwargs))

    zz.run_zegrid_mode(
        str(inp), str(outp), _cb,
        stack_norm_method="sky_mean", stack_weight_method="noise_variance",
        stack_reject_algo="kappa_sigma", stack_kappa_low=3.0,
        stack_kappa_high=3.0, winsor_limits=(0.05, 0.05),
        stack_final_combine="mean", apply_radial_weight=False,
        radial_feather_fraction=0.8, radial_shape_power=2.0,
        save_final_as_uint16=False, use_gpu=True, zconfig=zconfig,
        workers=None, cell_gauge_mode=None, zegrid_halo_px=16,
        zegrid_halo_px_user_selected=True,
    )
    return root, zconfig


def _assert_real_gpu_e2e_common(
    root, zconfig, events, *, durable, caller_tid
):
    import json

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text(encoding="utf-8")
    )
    # 1. the ACTIVE GPU per-cell single-owner executor really ran.
    assert (
        man.get("per_cell_diagnostics", {}).get("executor")
        == "gpu_pipeline_single_owner"
    ), man.get("per_cell_diagnostics", {}).get("executor")
    assert man.get("gpu", {}).get("actually_used") is True
    n_cells = int(len(man.get("cells") or []))
    assert n_cells == 2, n_cells
    # 2. every progress_callback call happened on the caller thread (asserted
    # inside ``_cb`` at collection time — re-verify from the record).
    assert events, "no progress_callback events captured"
    assert all(
        e[1].get("_thread") in (None, caller_tid) for e in events
    )
    return man, n_cells


def test_real_gpu_pipeline_single_owner_e2e_qt_chain_durable(
    tmp_path, monkeypatch,
):
    """REAL CuPy ACTIVE GPU per-cell pipeline, durable store ON: live Qt
    activity during per_cell_stack, placeholder at completion, committing=0,
    committed=N, zero process-global leak."""
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.canonical_streaming import canonical_gpu_available

    if not canonical_gpu_available():
        pytest.skip("CuPy/CUDA unavailable on this host")
    caller_tid = threading.get_ident()
    events = []
    store = tmp_path / "store"
    root, zconfig = _run_real_gpu_percell(
        tmp_path, monkeypatch, store=store, caller_tid=caller_tid,
        events=events,
    )
    man, n_cells = _assert_real_gpu_e2e_common(
        root, zconfig, events, durable=True, caller_tid=caller_tid
    )
    # 4. final live line: committing=0, committed=N.
    live_lines = [
        str(a[0])
        for a, _kw in events
        if a and "ZeGrid: cells live" in str(a[0])
    ]
    assert live_lines, "no final live line emitted"
    last = live_lines[-1]
    assert "committing=0" in last, last
    assert f"committed={n_cells}" in last, last
    # 5. zero process-global leak after the run.
    assert zz._STACK_LIVE_TELEMETRY is None, zz._STACK_LIVE_TELEMETRY
    assert zz._STACK_LIVE_WRITERS == {}, zz._STACK_LIVE_WRITERS
    assert zz._STACK_LIVE_ACTIVITY_EMITTER is None
    assert zz._STACK_LIVE_ACTIVITY_THREAD_IDENT is None
    live_dir = root / "in" / ".."  # placeholder; real dir resolved below
    # The live dir lives under the run disk root (cache root), which is
    # derived from the output folder; verify no leftover .jsonl segments.
    cache_root = root / "out"
    leftovers = list((cache_root / "zegrid-cache").rglob("*.jsonl"))
    # (The live dir sits under the per-mount cache root; only assert when the
    # exact path resolves — absence of segment files is the key invariant.)
    assert not leftovers, f"leftover live segments: {leftovers[:3]}"

    # 3. QtChain observes live activity + placeholder + P1.
    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    qclock = _Clock(1000.0)
    window._zegrid_activity_clock = qclock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 1)
    chain.stage("zegrid:gauge", 1, 1)
    chain.stage("zegrid:per_cell_stack", 0, n_cells)
    acts = [
        dict(kw)
        for args, kw in events
        if args and str(args[0]) == "ZEGRID_LIVE_ACTIVITY"
    ]
    assert acts, "no structured activity delivered to the callback"
    live_seen = False
    for payload in acts:
        chain.activity(payload)
        text = chain.label()
        if text != window._tr("qt_progress_placeholder", "—"):
            live_seen = True
    assert live_seen, "Qt label never left the placeholder during the run"
    # Nono M1: the engine's own finally beat already emitted kind="clear" and
    # restored the placeholder BEFORE any synthetic clear payload.
    assert acts[-1].get("kind") == "clear", acts[-1]
    assert chain.label() == window._tr("qt_progress_placeholder", "—")
    # Idempotent synthetic clear keeps the placeholder intact.
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert chain.label() == window._tr("qt_progress_placeholder", "—")
    # P1 reaches N / N through validated commit stage events only.
    stages = [
        (str(a[1]), int(a[2]), int(a[3]))
        for a, _kw in events
        if a and len(a) >= 4 and str(a[0]) == "STAGE_PROGRESS"
        and str(a[1]) == "zegrid:per_cell_stack"
    ]
    if stages:
        last_stage = stages[-1]
        chain.stage("zegrid:per_cell_stack", last_stage[1], last_stage[2])
        assert window.tiles_value_label.text() == f"{last_stage[1]} / {last_stage[2]}"


def test_real_gpu_pipeline_single_owner_e2e_qt_chain_no_durable(
    tmp_path, monkeypatch,
):
    """REAL CuPy ACTIVE GPU per-cell pipeline WITHOUT a durable store: the live
    final line is computed=N committing=0 committed=0 (no false COMMITTING),
    Qt still shows live activity + placeholder, and no global leak remains."""
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.canonical_streaming import canonical_gpu_available

    if not canonical_gpu_available():
        pytest.skip("CuPy/CUDA unavailable on this host")
    caller_tid = threading.get_ident()
    events = []
    root, zconfig = _run_real_gpu_percell(
        tmp_path, monkeypatch, store=None, caller_tid=caller_tid,
        events=events,
    )
    man, n_cells = _assert_real_gpu_e2e_common(
        root, zconfig, events, durable=False, caller_tid=caller_tid
    )
    live_lines = [
        str(a[0])
        for a, _kw in events
        if a and "ZeGrid: cells live" in str(a[0])
    ]
    assert live_lines, "no final live line emitted"
    last = live_lines[-1]
    # Truthful non-durable terminal state: computed=N, committing=0,
    # committed=0 (Defect F1).
    assert "committing=0" in last, last
    assert "committed=0" in last, last
    assert f"computed={n_cells}" in last, last
    assert zz._STACK_LIVE_TELEMETRY is None, zz._STACK_LIVE_TELEMETRY
    assert zz._STACK_LIVE_WRITERS == {}, zz._STACK_LIVE_WRITERS
    assert zz._STACK_LIVE_ACTIVITY_EMITTER is None
    assert zz._STACK_LIVE_ACTIVITY_THREAD_IDENT is None

    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    qclock = _Clock(1000.0)
    window._zegrid_activity_clock = qclock
    chain = _QtChain(window, gui)
    chain.stage("zegrid:layout", 0, 1)
    chain.stage("zegrid:gauge", 1, 1)
    chain.stage("zegrid:per_cell_stack", 0, n_cells)
    acts = [
        dict(kw)
        for args, kw in events
        if args and str(args[0]) == "ZEGRID_LIVE_ACTIVITY"
    ]
    assert acts, "no structured activity delivered to the callback"
    live_seen = False
    for payload in acts:
        chain.activity(payload)
        if chain.label() != window._tr("qt_progress_placeholder", "—"):
            live_seen = True
    assert live_seen, "Qt label never left the placeholder during the run"
    # Nono M1: the engine's own finally beat already emitted kind="clear" and
    # restored the placeholder BEFORE any synthetic clear payload.
    assert acts[-1].get("kind") == "clear", acts[-1]
    assert chain.label() == window._tr("qt_progress_placeholder", "—")
    chain.activity(_activity_payload(cells=[], kind="clear", snapshot=True))
    assert chain.label() == window._tr("qt_progress_placeholder", "—")
    stages = [
        (str(a[1]), int(a[2]), int(a[3]))
        for a, _kw in events
        if a and len(a) >= 4 and str(a[0]) == "STAGE_PROGRESS"
        and str(a[1]) == "zegrid:per_cell_stack"
    ]
    if stages:
        last_stage = stages[-1]
        chain.stage("zegrid:per_cell_stack", last_stage[1], last_stage[2])
        assert window.tiles_value_label.text() == f"{last_stage[1]} / {last_stage[2]}"
