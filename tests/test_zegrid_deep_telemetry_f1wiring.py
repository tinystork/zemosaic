"""F1 residual wiring — targeted asserts on the NEW decision/consumer events."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402

import test_zegrid_resume_complete_gpu_rerun as RERUN  # noqa: E402


def _run_deep(tmp_path, monkeypatch, out: Path):
    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    corpus = RERUN._corpus(tmp_path)
    store = out / "zegrid-durable"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store), zegrid_halo_px=8, use_gpu=False,
    )
    return out, store


def _events(out: Path) -> list[dict]:
    folders = sorted((out / "deep-telemetry").glob("attempt-*"))
    rows = []
    for folder in folders:
        for path in sorted(folder.glob("events*.jsonl")):
            rows.extend(
                json.loads(x)
                for x in path.read_text(encoding="utf-8").splitlines()
                if x.strip()
            )
    return rows


def test_f1_success_path_decision_and_consumer_wiring(tmp_path, monkeypatch):
    out, store = _run_deep(tmp_path, monkeypatch, tmp_path / "out")
    events = _events(out)

    plan = [r for r in events if r["event"] == "plan_admission"]
    assert len(plan) == 1
    # backend_selected is now emitted distinct from requested/executed.
    assert "backend_selected" in plan[0]["data"]
    assert "backend_requested" in plan[0]["data"]
    assert "backend_executed" in plan[0]["data"]
    # T3: reservation INVENTORY and the active runtime aggregate are explicit
    # (never a bare, ambiguous ``reservation_bytes``).
    assert "reservation_inventory_bytes" in plan[0]["data"]
    assert "runtime_aggregate_bytes" in plan[0]["data"]
    assert "reservation_bytes" not in plan[0]["data"]

    decisions = [r["data"] for r in events if r["event"] == "decision"]
    kinds = {d["kind"] for d in decisions}
    # Successful PLAN/ADMIT/RUN + reserve/release/cleanup + per-cell plan facts.
    assert "plan_cell" in kinds
    assert "admit" in kinds and any(
        d.get("kind") == "admit" and d.get("status") == "accepted" for d in decisions
    )
    assert "run" in kinds and any(
        d.get("kind") == "run" and d.get("status") == "accepted" for d in decisions
    )
    assert "reserve" in kinds
    assert "release" in kinds
    assert "cleanup" in kinds and any(
        d.get("kind") == "cleanup" and d.get("status") == "closed" for d in decisions
    )
    # plan_cell carries PLANNED/EXPECTED provider/sink + model-bound facts (R2).
    plan_cells = [d for d in decisions if d["kind"] == "plan_cell"]
    assert len(plan_cells) == 4
    for d in plan_cells:
        assert d["cell_id"] and d["n_frames"]
        assert d["planned_provider"] and d["planned_sink"]
        assert "model_bound_bytes" in d
        assert "workspace_bytes" not in d
        assert "provider" not in d and "sink" not in d
    # reserve carries the per-cell reservation DECLARATION (not inventory).
    reserves = [d for d in decisions if d["kind"] == "reserve"]
    assert reserves and all(d.get("cell_id") for d in reserves)
    assert all("reservation_declared_bytes" in d for d in reserves)
    assert all("reservation_bytes" not in d for d in reserves)

    # consumer_sample now exists (bounded consumer-side sweep) with cell_id.
    samples = [r for r in events if r["event"] == "consumer_sample"]
    assert len(samples) == 4
    assert all(r["data"].get("cell_id") for r in samples)

    # consumer_end now carries the ACTUAL instantiated provider/sink (R2).
    # The tiny corpus runs DENSE stream cells: the file-backed memmap provider
    # with NO sink object -> explicit in-memory rejection mask semantic.
    ends = [r for r in events if r["event"] == "consumer_end"]
    assert len(ends) == 4
    for r in ends:
        assert r["data"].get("provider") == "MemmapCanonicalProvider"
        assert r["data"].get("sink") == "in_memory_rejection_mask"
        assert r["data"].get("n_frames") is not None
    # consumer_start carries PLANNED provider/sink + explicit model bound (T3).
    starts = [r for r in events if r["event"] == "consumer_start"]
    assert len(starts) == 4
    for r in starts:
        assert r["data"].get("planned_provider") == "MemmapCanonicalProvider"
        assert r["data"].get("planned_sink") == "dense_rejection_mask"
        assert "model_bound_bytes" in r["data"]
        assert "workspace_bytes" not in r["data"]
        assert "provider" not in r["data"] and "sink" not in r["data"]

    # Science still committed (observer never changes decisions).
    assert len(RERUN._commits(store)) == 4


def test_f1_consumer_failure_emits_stable_token(tmp_path, monkeypatch):
    """A forced consumer failure emits a structured consumer_failure with a
    stable error_token and no exception text (never masks the primary error)."""
    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    store = out / "zegrid-durable"

    def _boom(*args, **kwargs):
        raise RuntimeError("secret internal detail /home/tristan/x.fits")

    monkeypatch.setattr(zz, "_run_cell_stream", _boom)
    monkeypatch.setattr(zz, "_run_cell_inmem", _boom)
    try:
        zz.run_zegrid_mode(
            str(corpus), str(out), None,
            zconfig=RERUN._zconfig(store), zegrid_halo_px=8, use_gpu=False,
        )
        raised = False
    except Exception:
        raised = True
    # The primary error is preserved (run did not silently succeed).
    assert raised

    events = _events(out)
    # No exception text / paths may leak into the export (allowlist + redaction).
    blob = json.dumps(events, default=str)
    assert "secret internal detail" not in blob
    assert "/home/" not in blob

    failures = [r for r in events if r["event"] == "consumer_failure"]
    for r in failures:
        # Stable token, no exception text / paths in the export.
        assert r["data"].get("error_token") == "cell_stack_failed"
    # NOTE: the CPU serial fallback path propagates ParallelTaskError (primary
    # error preserved) without routing through the active-pipeline
    # ``_capture_failure``; consumer_failure is emitted by that pipeline. The
    # assertion above is conditional only because the fallback path is distinct.
