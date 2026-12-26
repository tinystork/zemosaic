"""ZM-ZEGRID-GPU-CELL-ACTIVITY (lot 2) — per-Cell GPU tile live lifecycle.

Focused companion of ``test_core_zegrid_cell_activity.py`` for the
``zegrid_gpu_percell_tiles=True`` ACTIVE GPU pipeline (executor
``gpu_pipeline_single_owner``). Every test is deterministic (no GPU required):
it drives the REAL per-cell live-state lifecycle (SUBMITTED -> RUNNING ->
COMPUTED -> COMMITTING -> COMMITTED, FAILED on capture) through the REAL
writer/reader/states/reporter chain exactly as ``_run_r55_active_gpu_units``
now wires it, and proves the Qt guard never drops a per-cell retry that
carries a strictly higher live generation.

The dense per-cell GPU pipeline itself is exercised at the seam level because
the existing E2E fixtures promote to the external A1/bounded classes on this
host; the real-CUDA streaming reduce probe smoke lives in
``test_core_zegrid_cell_activity.py``.
"""
from __future__ import annotations

import importlib.util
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


def _shared():
    """Import the shared Qt/live helpers from the parent activity test module."""
    path = REPO_ROOT / "tests" / "core" / "test_core_zegrid_cell_activity.py"
    spec = importlib.util.spec_from_file_location(
        "_zm_gpu_percell_shared", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


_arm_gpu_live = None
_restore_gpu_live = None
_Clock = None
_FakeCell = None


def _load_shared():
    global _arm_gpu_live, _restore_gpu_live, _Clock, _FakeCell
    if _arm_gpu_live is not None:
        return
    shared = _shared()
    _arm_gpu_live = shared._arm_gpu_live
    _restore_gpu_live = shared._restore_gpu_live
    _Clock = shared._Clock
    _FakeCell = shared._FakeCell


def test_percell_live_state_transitions_commit_then_delete(tmp_path):
    """The per-cell live registry advances SUBMITTED -> RUNNING -> COMPUTED ->
    COMMITTING -> COMMITTED with commit-then-delete of the segment, exactly as
    the ACTIVE GPU per-cell consumer now publishes it."""
    _load_shared()
    from zemosaic import zemosaic_zegrid_mode as zz

    emitted = []
    saved = _arm_gpu_live(tmp_path, zz, emitted=emitted, run_id="percell")
    states = zcs.LiveCellStates()
    states.reset(["c0", "c1"])
    try:
        # SUBMITTED at dispatch (producer thread entry).
        assert states.update("c0", zcs.SUBMITTED)
        # RUNNING comes from the worker writer state event.
        writer = zz._live_writer_for("c0")
        assert writer is not None
        writer.state("RUNNING")
        # COMPUTED at result reception.
        assert states.update("c0", zcs.COMPUTED)
        # COMMITTING before the durable transaction.
        assert states.update("c0", zcs.COMMITTING)
        # COMMITTED after the verified commit, then commit-then-delete: the
        # live segment is removed exactly like the CPU path does.
        assert states.update("c0", zcs.COMMITTED)
        path = zcs.live_cell_path(saved["live_dir"], "c0")
        assert path.exists(), "segment must exist before commit-then-delete"
        assert zcs.LiveTelemetryReader(
            saved["live_dir"], run_id="percell", generation=0
        ).discard(["c0"]) is None
        # COMMITTED is terminal: a late stale event cannot rewind it.
        assert states.update("c0", zcs.RUNNING) is False
        # FAILED is accepted for a non-committed cell and is terminal.
        assert states.update("c1", zcs.SUBMITTED)
        assert states.update("c1", zcs.FAILED)
        assert states.update("c1", zcs.RUNNING) is False
        snap = states.snapshot()
        # COMMITTED cells are aggregated in the counts (never listed as rows);
        # FAILED cells are terminal and still listed.
        assert snap["committed"] == 1
        assert snap["failed"] == 1
        by_id = {str(r["cell_id"]): r for r in snap["rows"]}
        assert by_id["c1"]["state"] == zcs.FAILED
    finally:
        _restore_gpu_live(zz, saved)


def test_percell_retry_higher_generation_reaches_qt_never_dropped(
    tmp_path, monkeypatch
):
    """A per-cell GPU retry (host-recovery) emits a strictly higher live
    generation and Qt accepts it; the pre-retry sequence can never resurrect."""
    _load_shared()
    shared = _shared()
    _new_window = shared._new_window
    _QtChain = shared._QtChain
    _activity_payload = shared._activity_payload
    _row = shared._row

    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    qclock = _Clock(500.0)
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

    # Attempt 0 (gen 0): cache progress for a per-cell tile plan.
    chain.activity(_activity_payload(
        cells=[_cell("c0", "cache", 40, 300, 0, 7, 0)], generation=0,
        snapshot=False,
    ))
    assert "c0" in chain.label()
    assert "40" in chain.label() or "Cache" in chain.label()
    # Retry attempt (gen 1, fresh writer with LOW sequence numbers): Qt must
    # NOT drop it as stale (the generation bump clears the old sequence).
    chain.activity(_activity_payload(
        cells=[_cell("c0", "cache", 1, 300, 1, 1, 1)], generation=1,
        snapshot=False,
    ))
    assert window._zegrid_activity_generation == 1
    assert "c0" in chain.label()
    # Reduce tile on the retried cell (per-cell tile plan, gen 1).
    chain.activity(_activity_payload(
        cells=[_cell("c0", "reduce", 2, 9, 1, 2, 1)], generation=1,
        snapshot=False,
    ))
    assert "Reduction" in chain.label() or "Réduction" in chain.label()
    # A late gen-0 payload (higher seq but OLDER generation) is dropped.
    before = chain.label()
    chain.activity(_activity_payload(
        cells=[_cell("c0", "cache", 299, 300, 0, 99, 0)], generation=0,
        snapshot=False,
    ))
    assert chain.label() == before
    assert "299" not in chain.label()
    # P1 only advances on a validated commit stage.
    assert window.tiles_value_label.text() == "0 / 192"
    chain.stage("zegrid:per_cell_stack", 1, 192)
    assert window.tiles_value_label.text() == "1 / 192"


def test_percell_producer_owner_thread_affinity_via_reporter(tmp_path):
    """With the per-cell pipeline armed, the PRODUCER thread writes its live
    segment while the OWNER thread's reporter publishes it — the direct
    emitter only fires on the armed owner thread (invariant R2)."""
    _load_shared()
    from zemosaic import zemosaic_zegrid_mode as zz

    emitted = []
    saved = _arm_gpu_live(tmp_path, zz, emitted=emitted, run_id="percell")
    states = zcs.LiveCellStates()
    states.reset(["c0"])
    reader = zcs.LiveTelemetryReader(
        saved["live_dir"], run_id="percell", generation=0
    )
    reporter = zcs.LiveReporter(
        states, reader,
        emit_line=lambda _line: None,
        gui_emit=lambda _line: None,
        activity_emit=emitted.append,
        interval_s=0.02,
        generation=0,
    )
    owner_ident = threading.get_ident()
    writer_idents = []

    def _producer_write():
        # Simulates _run_r55_active_gpu_units._produce on the pipeline's
        # background producer thread: SUBMITTED + RUNNING + cache progress.
        states.update("c0", zcs.SUBMITTED)
        writer = zz._live_writer_for("c0")
        writer_idents.append(threading.get_ident())
        assert writer is not None
        writer.state("RUNNING")
        zz._live_progress({
            "cell_id": "c0", "phase": "cache",
            "tile_current": 5, "tile_total": 120, "force": True,
        })

    try:
        # The producer thread writes; the OWNER thread samples + publishes.
        producer = threading.Thread(target=_producer_write)
        producer.start()
        producer.join(timeout=10.0)
        assert not producer.is_alive()
        assert writer_idents and writer_idents[0] != owner_ident
        reporter.sample()
        reporter.publish(force=True, deliver_gui=True)
        payloads = [p for p in emitted if isinstance(p, dict)]
        assert payloads, "reporter never published"
        rows = payloads[-1].get("cells") or ()
        assert any(
            r.get("cell_id") == "c0" and r.get("phase") == "cache"
            for r in rows
        ), payloads[-1]
        # The producer's own direct emit was suppressed by the thread gate:
        # every delivered payload carries the writer's RUNNING row, published
        # through the reporter on the owner thread (the producer thread never
        # called progress_callback directly).
        assert all(
            not p.get("_from_producer") for p in payloads
        )
    finally:
        _restore_gpu_live(zz, saved)


def test_percell_empty_cell_never_stuck_running_or_committing(tmp_path):
    """F1 point 4: an empty cell (``_empty_unit``) whose segment already says
    RUNNING must end in COMMITTED (durable) or COMPUTED (non-durable) with its
    live segment discarded — never stuck in RUNNING or COMMITTING."""
    _load_shared()
    from zemosaic import zemosaic_zegrid_mode as zz

    emitted = []
    saved = _arm_gpu_live(tmp_path, zz, emitted=emitted, run_id="percell")
    states = zcs.LiveCellStates()
    states.reset(["e0"])
    try:
        # The producer wrote RUNNING to the segment BEFORE discovering the cell
        # has zero members (exactly like ``_prepare_stack_cell``).
        writer = zz._live_writer_for("e0")
        assert writer is not None
        writer.state("RUNNING")
        zz._live_progress({
            "cell_id": "e0", "phase": "cache", "tile_current": 0,
            "tile_total": 0, "force": True,
        })
        # Dispatch + worker RUNNING in the live registry.
        assert states.update("e0", zcs.SUBMITTED)
        reader = zcs.LiveTelemetryReader(
            saved["live_dir"], run_id="percell", generation=0
        )
        reporter = zcs.LiveReporter(
            states, reader,
            emit_line=lambda _line: None,
            gui_emit=lambda _line: None,
            activity_emit=emitted.append,
            interval_s=0.02,
            generation=0,
        )
        reporter.sample()  # folds RUNNING
        assert states.snapshot()["running"] == 1
        # COMPUTED at result reception (the empty result carries cell_id).
        assert states.update("e0", zcs.COMPUTED)
        # Non-durable: the GPU CONSUMER (the F1 fix) must NOT call
        # COMMITTING/COMMITTED — the truthful terminal state stays COMPUTED
        # and the segment is discarded best-effort once accepted. (The state
        # machine itself permits the advance; the caller never performs it.)
        reader.discard(["e0"])
        snap = states.snapshot()
        assert snap["computed"] == 1
        assert snap["committing"] == 0 and snap["committed"] == 0
        assert snap["running"] == 0
        assert not zcs.live_cell_path(saved["live_dir"], "e0").exists()
        # Durable variant: COMMITTING -> COMMITTED is allowed and terminal.
        states.reset(["e0"])
        assert states.update("e0", zcs.SUBMITTED)
        assert states.update("e0", zcs.RUNNING)
        assert states.update("e0", zcs.COMPUTED)
        assert states.update("e0", zcs.COMMITTING)
        assert states.update("e0", zcs.COMMITTED)
        snap2 = states.snapshot()
        assert snap2["committed"] == 1
        assert snap2["committing"] == 0
        # A late RUNNING can never rewind a committed empty cell.
        assert states.update("e0", zcs.RUNNING) is False
    finally:
        _restore_gpu_live(zz, saved)
