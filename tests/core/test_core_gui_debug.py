"""Compact current-product core: GUI/worker launch + Debug V1/V2, INFO inert.

This is the bounded successor of the historical GUI Debug activation witness.
It proves the REAL contract, not a copied assertion:

    real QComboBox Debug -> real _collect_config_from_widgets
      -> real _build_worker_invocation transport (logging_level="DEBUG")
      -> real run_hierarchical_mosaic_process (GUI -> worker boundary)
      -> real run_zegrid_mode (ZeGrid branch)
      -> PLAN / ADMIT / RUN passive V1/V2 shadow events

and that a following INFO run in the SAME process is inert: no recorder, no
deep-telemetry folder, no shadow events, and identical science/admission facts.

Expert environment switches stay absent for the whole module.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from zemosaic import zemosaic_config as zconfig_mod  # noqa: E402
from zemosaic import zemosaic_worker as zw  # noqa: E402
from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402

SHADOW_ENV = "ZEMOSAIC_SHADOW_CONTRACT"
MIB = 2 ** 20
V2_FINGERPRINT = "b789e5d21dc01b7ba8faf8ff7a6fddafc443502c506577ccfcf2cd7fb7fd6d01"
_REAL_RUN_ZEGRID = zz.run_zegrid_mode
TINY_CORPUS_TOOL = REPO_ROOT / "tools" / "zegrid_m6" / "make_tiny_corpus.py"


@pytest.fixture(autouse=True)
def _no_expert_env(monkeypatch):
    """No environment preparation: the only intent is the GUI dropdown."""
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    monkeypatch.delenv(SHADOW_ENV, raising=False)
    monkeypatch.delenv("ZEMOSAIC_LOG_LEVEL", raising=False)
    zdeep.close_all("test_setup")
    yield
    zdeep.close_all("test_teardown")


def _corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "in"
    if not corpus.exists():
        proc = subprocess.run(
            [sys.executable, str(TINY_CORPUS_TOOL), str(corpus)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr[-2000:]
    return corpus


def _zconfig(store: Path) -> SimpleNamespace:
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
    """Cross the REAL GUI -> worker boundary, then the real ZeGrid engine."""
    seen: list = []

    def _redirect(**kwargs):
        seen.append(kwargs.get("deep_telemetry"))
        kwargs["input_folder"] = str(corpus)
        kwargs["output_folder"] = str(out)
        kwargs["zconfig"] = _zconfig(store)
        kwargs["use_gpu"] = False
        kwargs["zegrid_halo_px"] = 8
        kwargs["zegrid_halo_px_user_selected"] = True
        return _REAL_RUN_ZEGRID(**kwargs)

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


def _shadow_events(out: Path):
    rows = []
    for attempt in sorted((out / "deep-telemetry").glob("attempt-*")):
        for path in sorted(attempt.glob("events*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("event") == "shadow_contract":
                    rows.append(record)
    return rows


def _science_bytes(out: Path) -> bytes:
    return (out / "mosaic_grid.fits").read_bytes()


def _stable_manifest_view(out: Path) -> dict:
    """Frozen admission/decision facts only (never volatile observation ids)."""
    manifest = json.loads((out / "zegrid_manifest.json").read_text(encoding="utf-8"))
    keys = (
        "cell_id",
        "status",
        "n_contributors",
        "n_patch_contributors",
        "bound_bytes",
        "storage_profile",
    )
    return {
        "cells": [{k: c.get(k) for k in keys} for c in manifest.get("cells", [])],
        "ram_contract": manifest.get("ram_contract"),
    }


def test_gui_debug_activates_plan_admit_run_without_expert_env(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)
    out = tmp_path / "debug_run"

    gui_kwargs = _gui_invocation_for_level(window, "DEBUG")
    seen = _run_via_real_worker(
        monkeypatch, gui_kwargs, corpus, out, out / "zegrid-durable"
    )

    # The real GUI -> worker transport derived the run intent from the dropdown.
    assert seen == [True], seen
    assert zdeep.ENV_VAR not in os.environ
    assert SHADOW_ENV not in os.environ

    events = _shadow_events(out)
    assert events, "GUI Debug produced no native V1/V2 shadow events"

    phases = {record["data"].get("phase") for record in events}
    assert {"PLAN", "ADMIT", "RUN"} <= phases, phases

    counts: dict = {}
    for record in events:
        data = record["data"]
        assert data.get("cell_id")
        assert data.get("tile_px") is not None
        assert data.get("v2_model_version") == "v2"
        assert data.get("v2_coefficient_fingerprint") == V2_FINGERPRINT
        assert data.get("v2_decision") in ("ACCEPT", "REFUSE", "UNKNOWN")
        key = (data["cell_id"], data.get("phase"))
        counts[key] = counts.get(key, 0) + 1
    assert all(n == 1 for n in counts.values()), counts
    cells = {cell for cell, _phase in counts}
    assert len(events) <= 3 * len(cells), (len(events), len(cells))

    admit_tile = {
        record["data"]["cell_id"]: record["data"]["tile_px"]
        for record in events
        if record["data"].get("phase") == "ADMIT"
    }
    run_events = [
        record["data"] for record in events if record["data"].get("phase") == "RUN"
    ]
    assert run_events
    for data in run_events:
        assert data.get("comparability") == "not_comparable"
        assert data.get("tile_provenance") == "executed"
        assert data["tile_px"] == admit_tile[data["cell_id"]]
    for record in events:
        if record["data"].get("phase") == "ADMIT":
            assert record["data"].get("comparability") == "comparable"
            assert record["data"].get("current_decision") == "ACCEPT"


def test_info_after_debug_in_same_process_is_inert_and_invariant(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)
    # Pin the portable RAM probe so both runs see the SAME budget.
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)

    debug_out = tmp_path / "debug_run"
    _run_via_real_worker(
        monkeypatch,
        _gui_invocation_for_level(window, "DEBUG"),
        corpus,
        debug_out,
        debug_out / "zegrid-durable",
    )
    assert _shadow_events(debug_out), "debug run was not observed"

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

    # The passive observer never changes science or admission decisions.
    assert _science_bytes(info_out) == _science_bytes(debug_out)
    with fits.open(info_out / "mosaic_grid_coverage.fits") as hdul:
        coverage = np.asarray(hdul[0].data)
    assert int(np.count_nonzero(coverage > 0)) > 0
    assert _stable_manifest_view(info_out) == _stable_manifest_view(debug_out)
