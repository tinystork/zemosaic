"""F4 short qualification — bounded evidence probes (passive observer).

Four probes, all evidence-gathering (no code correction unless a probe proves a
defect):
1. frozen-resource scheduler decision equivalence (OFF vs ON);
2. observer error/stop/resume parity;
3. portable counter API coverage (Linux labeled + pure Windows/macOS stubs);
4. OFF/ON overhead (one small measured comparison).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402
from zemosaic.core.zegrid import run_publication as zpub  # noqa: E402

import test_zegrid_resume_complete_gpu_rerun as RERUN  # noqa: E402


def _run(out: Path, monkeypatch, deep: bool, corpus: Path, store: Path, resume="never"):
    if deep:
        monkeypatch.setenv(zdeep.ENV_VAR, "1")
    else:
        monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store, resume),
        zegrid_halo_px=8,
        use_gpu=False,
    )
    return out, store


def _manifest(out: Path) -> dict:
    products = json.loads(
        (out / zpub.PRODUCTS_JSON_FILENAME).read_text(encoding="utf-8")
    )
    gen_dir = Path(products["generation_dir"])
    return json.loads(
        (gen_dir / "zegrid_manifest.json").read_text(encoding="utf-8")
    )


def _attempt_dirs(out: Path) -> list[Path]:
    return sorted((out / "deep-telemetry").glob("attempt-*"))


# ---------------------------------------------------------------------------
# Probe 1 — frozen-resource scheduler decision equivalence
# ---------------------------------------------------------------------------


def test_probe1_scheduler_decision_equivalence_off_on(tmp_path, monkeypatch):
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)
    off_out = tmp_path / "off"
    off_store = off_out / "zegrid-durable"
    _run(off_out, monkeypatch, deep=False, corpus=corpus, store=off_store)

    on_out = tmp_path / "on"
    on_store = on_out / "zegrid-durable"
    _run(on_out, monkeypatch, deep=True, corpus=corpus, store=on_store)

    off_m = _manifest(off_out)
    on_m = _manifest(on_out)
    # Compare the scheduler/admission DECISION facts (not raw resource
    # observations, which are legitimately noisy between two live runs).
    off_gpu = off_m["gpu"]
    on_gpu = on_m["gpu"]
    for key in ("actually_used", "final_backend", "gpu_streaming_tile", "executed_this_attempt"):
        assert off_gpu.get(key) == on_gpu.get(key), key
    off_diag = off_m["per_cell_diagnostics"]
    on_diag = on_m["per_cell_diagnostics"]
    for key in ("executed_this_attempt", "reused_durable_cells"):
        assert off_diag.get(key) == on_diag.get(key), key
    assert off_m["cache"]["rebuilt_cells"] == on_m["cache"]["rebuilt_cells"]
    if "storage" in off_m or "storage" in on_m:
        assert off_m.get("storage", {}).get("mode") == on_m.get("storage", {}).get("mode")
    # Same committed cell identity.
    assert [p.stem.split("__")[0] for p in sorted((off_store / "commits").glob("*.json"))] == [
        p.stem.split("__")[0] for p in sorted((on_store / "commits").glob("*.json"))
    ]
    # OFF allocated no observer folder; ON did.
    assert not (off_out / "deep-telemetry").exists()
    assert (on_out / "deep-telemetry").is_dir()


# ---------------------------------------------------------------------------
# Probe 2 — observer error/stop/resume parity
# ---------------------------------------------------------------------------


def test_probe2a_observer_open_failure_science_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.ENV_VAR, "1")

    def _boom(self):
        raise OSError("forced open failure")

    monkeypatch.setattr(zdeep.DeepTelemetryRecorder, "_open", _boom)
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    store = out / "zegrid-durable"
    _run(out, monkeypatch, deep=True, corpus=corpus, store=store)
    products = json.loads(
        (out / zpub.PRODUCTS_JSON_FILENAME).read_text(encoding="utf-8")
    )
    assert zpub.ROLE_SCIENCE in products["products"]
    assert len(RERUN._commits(store)) == 4


def test_probe2b_close_idempotent(tmp_path):
    rec = zdeep.DeepTelemetryRecorder(tmp_path, attempt_id="a1")
    rec.emit("phase", phase_index=0)
    rec.close("run_end")
    rec.close("run_end")  # second close must be a no-op
    rec.close("run_exit")
    # Summary written once and stable.
    summary = json.loads(
        (rec.attempt_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["close_reason"] == "run_end"


def test_probe2c_resume_creates_new_attempt_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    store = out / "zegrid-durable"
    _run(out, monkeypatch, deep=True, corpus=corpus, store=store)
    RERUN._break_finalization(out, store)
    # Resume (a new observer attempt must open a NEW attempt folder, leaving the
    # prior attempt intact, each with its own seq starting at 1).
    _run(out, monkeypatch, deep=True, corpus=corpus, store=store, resume="auto")
    folders = _attempt_dirs(out)
    assert len(folders) == 2, folders
    for folder in folders:
        rows = [
            json.loads(x)
            for x in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        assert rows, folder
        assert rows[0]["seq"] == 1  # independent seq per attempt (no reset/overwrite)


# ---------------------------------------------------------------------------
# Probe 3 — portable counter API coverage
# ---------------------------------------------------------------------------


def test_probe3_counter_labeling_linux():
    lab = zdeep.counter_labeling("linux")
    assert lab["owned"]["available"] is True
    assert lab["owned"]["source"] == "proc_status_RssAnon"
    assert lab["pss"]["source"] == "smaps_Pss_per_mapping"
    assert lab["peak"]["source"] == "proc_status_VmHWM"
    for k in ("owned", "file_backed", "shared", "swap", "pss", "uss", "peak"):
        assert lab[k]["unit"] == "bytes", k


def test_probe3_counter_labeling_windows_private_vs_working_set():
    lab = zdeep.counter_labeling("win32")
    # Private COMMIT is the owned upper-bound; working set is a separate counter.
    assert lab["owned"]["source"] == "PROCESS_MEMORY_COUNTERS_EX_PrivateUsage"
    assert lab["working_set"]["source"] == "PROCESS_MEMORY_COUNTERS_EX_WorkingSetSize"
    assert lab["peak"]["source"] == "PROCESS_MEMORY_COUNTERS_EX_PeakWorkingSetSize"
    # file-backed is a DERIVED bound, never a valid residency; pss/uss unsupported.
    assert "never a valid residency" in lab["file_backed"]["note"]
    assert lab["pss"]["available"] is False
    assert lab["uss"]["available"] is False


def test_probe3_counter_labeling_macos_unsupported():
    lab = zdeep.counter_labeling("darwin")
    assert lab["owned"]["source"] == "psutil_uss"
    assert lab["file_backed"]["available"] is False
    assert lab["pss"]["available"] is False
    assert lab["swap"]["available"] is False


def test_probe3_linux_sweep_labels_and_null_not_zero():
    sweep = zdeep.sample_process_tree(planned_worker_cap=2, executor="process")
    assert sweep["sum_rss_label"] == "sum_of_process_rss_double_counts_shared_pages"
    assert sweep["rss_total_count"] == sweep["processes_total"]
    assert sweep["rss_readable_count"] >= 1
    for row in sweep["processes"]:
        assert "rss_source" in row and "relation" in row
        # A readable RSS is an int; an unreadable one is None+reason (never 0).
        if row["rss_bytes"] is None:
            assert row["unavailable_reason"] is not None


# ---------------------------------------------------------------------------
# Probe 4 — OFF/ON overhead (one small measured comparison)
# ---------------------------------------------------------------------------


def test_probe4_off_on_overhead(tmp_path, monkeypatch):
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)

    t0 = time.perf_counter()
    off_out = tmp_path / "off"
    _run(off_out, monkeypatch, deep=False, corpus=corpus, store=off_out / "zegrid-durable")
    off_wall = time.perf_counter() - t0

    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    t1 = time.perf_counter()
    on_out = tmp_path / "on"
    _run(on_out, monkeypatch, deep=True, corpus=corpus, store=on_out / "zegrid-durable")
    on_wall = time.perf_counter() - t1

    off_bytes = 0
    off_files = 0
    on_bytes = sum(p.stat().st_size for p in (on_out / "deep-telemetry").rglob("*") if p.is_file())
    on_files = len(list((on_out / "deep-telemetry").rglob("*")))
    assert not (off_out / "deep-telemetry").exists()

    # Print the real measured numbers (captured in the qualification report).
    print(
        f"\nF4_OVERHEAD off_wall={off_wall:.3f}s on_wall={on_wall:.3f}s "
        f"delta={on_wall - off_wall:+.3f}s off_bytes={off_bytes} off_files={off_files} "
        f"on_deep_bytes={on_bytes} on_deep_files={on_files}"
    )
    # Bounded: the observer must add a SMALL, bounded amount of output.
    assert on_bytes < 1 * 1024 * 1024, on_bytes  # < 1 MiB
    assert on_files < 64, on_files
