"""Focused unit tests for the deep-telemetry recorder + sweep (default OFF)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_env_and_registry(monkeypatch):
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    zdeep.close_all("test_teardown")
    yield
    zdeep.close_all("test_teardown")


def _make(tmp_path, **kw):
    kw.setdefault("attempt_id", "a1")
    return zdeep.DeepTelemetryRecorder(tmp_path, **kw)


def _records(rec):
    rec.close("done")
    events = rec.attempt_dir / "events.jsonl"
    if not events.is_file():
        return []
    return [
        json.loads(x)
        for x in events.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def test_disabled_by_default():
    assert zdeep.deep_telemetry_enabled() is False
    assert zdeep.current() is None


def test_enabled_env_values(monkeypatch):
    for value in ("1", "true", "yes", "on", "ON"):
        monkeypatch.setenv(zdeep.ENV_VAR, value)
        assert zdeep.deep_telemetry_enabled() is True
    for value in ("0", "false", "off", "", "no"):
        monkeypatch.setenv(zdeep.ENV_VAR, value)
        assert zdeep.deep_telemetry_enabled() is False


def test_emit_scalar_facts_and_allowlist(tmp_path):
    rec = _make(tmp_path)
    rec.emit("phase", phase_name="Setup", phase_index=0, tiles_done=3)
    rows = _records(rec)
    assert len(rows) == 1
    assert rows[0]["event"] == "phase"
    assert rows[0]["attempt_id"] == "a1"
    assert rows[0]["data"]["phase_name"] == "Setup"
    assert rows[0]["data"]["phase_index"] == 0
    assert rows[0]["seq"] == 1


def test_unknown_fields_dropped_and_counted(tmp_path):
    rec = _make(tmp_path)
    rec.emit(
        "phase",
        phase_name="Setup",
        phase_index=0,
        api_key="fake-secret-123",
        arbitrary_field="nope",
        nested={"x": 1},
    )
    rows = _records(rec)
    data = rows[0]["data"]
    assert data["phase_name"] == "Setup"
    assert data["phase_index"] == 0
    assert "api_key" not in data
    assert "arbitrary_field" not in data
    assert "nested" not in data
    assert rec._dropped_fields >= 3


def test_fake_api_key_not_exported(tmp_path):
    rec = _make(tmp_path)
    rec.emit("run_start", attempt_id="a1", api_key="FAKEKEY123", pass_label="p")
    rows = _records(rec)
    data = rows[0]["data"]
    assert "api_key" not in data
    assert data["pass_label"] == "p"


def test_path_redacted_in_allowed_field(tmp_path):
    rec = _make(tmp_path)
    rec.emit("phase", phase_name="/home/tristan/secret.fits", phase_index=0)
    rows = _records(rec)
    assert rows[0]["data"]["phase_name"] == "<path-redacted>"


def test_bounded_retention_max_events(tmp_path):
    rec = _make(tmp_path, max_events=5)
    for i in range(20):
        rec.emit("phase", phase_index=i)
    rec.close("done")
    assert rec.events_written == 5
    assert rec.truncated is True
    assert rec.truncated_reason == "max_events"
    summary = json.loads((rec.attempt_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["truncated"] is True
    assert summary["events_written"] == 5


def test_bounded_retention_max_bytes(tmp_path):
    rec = _make(tmp_path, max_bytes=400)
    for i in range(50):
        rec.emit("phase", phase_index=i)
    rec.close("done")
    assert rec.truncated is True
    assert rec.truncated_reason == "max_bytes"
    assert rec.bytes_written <= rec._max_bytes
    rows = _records(rec)
    # Every retained row is a valid, parseable record (never a half-write).
    assert rows
    assert all(r["event"] == "phase" for r in rows)
    assert rows[0]["seq"] == 1


def test_env_max_events_override_propagates(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.MAX_EVENTS_ENV_VAR, "7")
    rec = _make(tmp_path)
    assert rec._max_events == 7
    for i in range(20):
        rec.emit("phase", phase_index=i)
    rec.close("done")
    assert rec.events_written == 7
    assert rec.truncated is True


def test_env_max_bytes_override_propagates(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.MAX_BYTES_ENV_VAR, "300")
    rec = _make(tmp_path)
    assert rec._max_bytes == 300


def test_explicit_arg_not_overridden_by_env(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.MAX_EVENTS_ENV_VAR, "7")
    monkeypatch.setenv(zdeep.MAX_BYTES_ENV_VAR, "300")
    rec = _make(tmp_path, max_events=5, max_bytes=400)
    assert rec._max_events == 5
    assert rec._max_bytes == 400


def test_invalid_env_falls_back_to_default(tmp_path, monkeypatch):
    for bad in ("", "abc", "0", "-5", "1.5", "  "):
        monkeypatch.setenv(zdeep.MAX_EVENTS_ENV_VAR, bad)
        monkeypatch.setenv(zdeep.MAX_BYTES_ENV_VAR, bad)
        rec = _make(tmp_path)
        assert rec._max_events == zdeep.DEFAULT_MAX_EVENTS, bad
        assert rec._max_bytes == zdeep.DEFAULT_MAX_BYTES, bad


def test_summary_reports_effective_limits(tmp_path):
    rec = _make(tmp_path, max_events=5, max_bytes=400)
    rec.emit("phase", phase_index=0)
    rec.close("done")
    summary = json.loads(
        (rec.attempt_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["max_events"] == 5
    assert summary["max_bytes"] == 400


def test_default_limits_are_raised_not_unbounded():
    assert zdeep.DEFAULT_MAX_EVENTS == 250000
    assert zdeep.DEFAULT_MAX_BYTES == 256 * 1024 * 1024


def test_limit_env_alone_does_not_enable(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.MAX_EVENTS_ENV_VAR, "100")
    monkeypatch.setenv(zdeep.MAX_BYTES_ENV_VAR, "100000")
    assert zdeep.deep_telemetry_enabled() is False
    assert not (tmp_path / "deep-telemetry").exists()


def test_unique_attempt_folder_no_seq_reset(tmp_path):
    rec1 = _make(tmp_path, attempt_id="a1")
    rec1.emit("phase", phase_index=1)
    rec1.emit("phase", phase_index=2)
    rec1.close("done")

    rec2 = _make(tmp_path, attempt_id="a2")
    rec2.emit("phase", phase_index=1)
    rec2.close("done")

    assert rec1.attempt_dir.name == "attempt-a1"
    assert rec2.attempt_dir.name == "attempt-a2"
    rows1 = _records(rec1)
    assert [r["seq"] for r in rows1] == [1, 2]
    rows2 = _records(rec2)
    assert [r["seq"] for r in rows2] == [1]
    # summary.json accounts for its own attempt folder, not the other's.
    assert (rec1.attempt_dir / "summary.json").is_file()
    assert (rec2.attempt_dir / "summary.json").is_file()


def test_noop_when_closed(tmp_path):
    rec = _make(tmp_path)
    rec.emit("phase", phase_index=0)
    rec.close("done")
    n = rec.events_written
    rec.emit("phase", phase_index=1)
    assert rec.events_written == n


def test_registry_close_all(tmp_path):
    rec = _make(tmp_path)
    zdeep.register(rec)
    assert zdeep.current() is rec
    zdeep.close_all("run_exit")
    assert zdeep.current() is None
    assert (rec.attempt_dir / "summary.json").is_file()


def test_set_run_id(tmp_path):
    rec = _make(tmp_path, run_id_reason="pending_durable_run")
    assert rec.run_id is None
    rec.set_run_id("zegrid-123")
    assert rec.run_id == "zegrid-123"
    rec.emit("phase", phase_index=0)
    rows = _records(rec)
    assert rows[0]["run_id"] == "zegrid-123"
    assert rows[0]["run_id_reason"] is None


def test_three_way_identity_canvas_vs_durable_run(tmp_path):
    """T1: canvas_id (geometric) and run_id (durable) are DISTINCT identities."""
    rec = _make(tmp_path, run_id_reason="pending_durable_run")
    assert rec.canvas_id is None
    assert rec.run_id is None

    # Geometric canvas identity is bound first, BEFORE the durable run exists.
    rec.set_canvas_id("f91da261c99509cb")
    assert rec.canvas_id == "f91da261c99509cb"
    assert rec.run_id is None  # canvas id must NEVER become the run id

    # The durable run identity is bound later (registry/store), distinct value.
    rec.set_run_id("zegrid-2026-12-03T21-31-35-0100-single-123")
    assert rec.run_id == "zegrid-2026-12-03T21-31-35-0100-single-123"
    assert rec.canvas_id == "f91da261c99509cb"  # canvas id is preserved
    assert rec.run_id != rec.canvas_id

    rec.emit("phase", phase_index=0)
    rows = _records(rec)
    assert rows[0]["canvas_id"] == "f91da261c99509cb"
    assert rows[0]["run_id"] == "zegrid-2026-12-03T21-31-35-0100-single-123"
    assert rows[0]["run_id_reason"] is None


def test_durable_run_id_preferred_over_canvas_id(tmp_path):
    """T1: the durable run id is the ``run_id``; canvas id is only ``canvas_id``."""
    rec = _make(tmp_path, run_id_reason="pending_durable_run")
    rec.set_canvas_id("canvas-abc")
    rec.set_run_id("durable-xyz")
    rec.emit("run_identity", attempt_id="a1", canvas_id="canvas-abc",
             run_id="durable-xyz", run_id_reason=None)
    rec.close("done")

    summary = json.loads(
        (rec.attempt_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["canvas_id"] == "canvas-abc"
    assert summary["run_id"] == "durable-xyz"
    assert summary["run_id"] != summary["canvas_id"]
    assert summary["run_id_reason"] is None
    # The durable id is what ``run_id`` carries; the canvas id is never
    # substituted for it.
    assert summary["run_id"] == "durable-xyz"


def test_run_identity_event_carries_canvas_id(tmp_path):
    """T1: the run_identity event carries canvas_id + run_id + reason + attempt."""
    rec = _make(tmp_path, run_id_reason="pending_durable_run")
    rec.set_canvas_id("canvas-abc")
    rec.emit("run_identity", attempt_id="a1", canvas_id="canvas-abc",
             run_id=None, run_id_reason="pending_durable_run")
    rows = _records(rec)
    assert rows[0]["event"] == "run_identity"
    assert rows[0]["canvas_id"] == "canvas-abc"
    assert rows[0]["run_id"] is None
    assert rows[0]["run_id_reason"] == "pending_durable_run"


def test_sample_process_tree_labels(tmp_path):
    sweep = zdeep.sample_process_tree(planned_worker_cap=2, executor="process")
    assert sweep["parent_pid"] == os.getpid()
    assert isinstance(sweep["processes"], list)
    assert sweep["planned_worker_cap"] == 2
    assert sweep["executor"] == "process"
    assert sweep["sum_rss_label"] == "sum_of_process_rss_double_counts_shared_pages"
    assert sweep["rss_total_count"] == sweep["processes_total"]
    assert sweep["rss_readable_count"] >= 1
    pids = [p["pid"] for p in sweep["processes"]]
    assert os.getpid() in pids
    for row in sweep["processes"]:
        assert set(row) <= {
            "pid", "ppid", "create_time", "relation", "is_parent",
            "rss_bytes", "pss_bytes", "uss_bytes", "private_bytes", "num_fds",
            "rss_source", "pss_source", "uss_source", "private_source",
            "fds_source", "unavailable_reason",
        }


def test_sweep_cap_marks_partial():
    sweep = zdeep.sample_process_tree(max_processes=1, include_children=True)
    # The list is bounded by the cap; the honest total is reported separately;
    # the capped flag is consistent with that total.
    assert len(sweep["processes"]) <= 1
    assert sweep["processes_total"] >= len(sweep["processes"])
    assert sweep["processes_capped"] == (sweep["processes_total"] > 1)


def _sleep_worker(x):
    import time

    time.sleep(0.2)
    return x * 2


def test_pmap_observe_samples_during_long_window():
    """The pmap ``observe`` hook fires MULTIPLE times during a long pool window
    (bounded wait-time cadence), not only at start/end, and sees live children."""
    from zemosaic.core.zegrid import parallel as zpar

    observed: list[dict] = []

    def _cb():
        observed.append(zdeep.sample_process_tree())

    meta: dict = {}
    results = zpar.pmap(
        _sleep_worker, [1, 2, 3, 4], 2, meta=meta,
        observe=_cb, observe_interval_s=0.05,
    )
    assert results == [2, 4, 6, 8]
    assert meta["executor"] == "process"
    # A long window must yield more than start/end samples.
    assert len(observed) >= 2, observed
    child_pids: set[int] = set()
    for sweep in observed:
        for row in sweep["processes"]:
            if not row["is_parent"]:
                child_pids.add(int(row["pid"]))
    assert child_pids, "no live child process observed during the pool window"


def test_off_recorder_allocates_no_folder(tmp_path):
    assert zdeep.deep_telemetry_enabled() is False
    assert not (tmp_path / "deep-telemetry").exists()
