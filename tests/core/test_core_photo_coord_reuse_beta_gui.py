"""ZM-WCS-REUSE-R6 — experimental WCS reuse, ordinary beta GUI opt-in.

This is the BOUNDED integration witness of the accepted coordinate-reuse
prototype (R2–R4). It proves the REAL contract, not a copied assertion:

    real expert QCheckBox (ZeGrid advanced / photometry area)
      -> real _effective_zegrid_transport / _build_worker_invocation
      -> real run_hierarchical_mosaic_process (GUI -> worker boundary,
         including the generic inspect.signature propagation filter)
      -> real run_zegrid_mode -> real _run_single
      -> real photometric.compute_global_gauge(coord_reuse=...)

and that

* OFF (default, and after a fresh process) sends NO key, builds NO request,
  publishes NO diagnostic and creates NO scratch, with byte-identical science;
* ON transports the boolean intent only, produces a request with the FIXED
  8 GiB cap / 16 GiB margin and the R4 GPU extra opt-in;
* a host that cannot prove the volume/free-space bound is refused visibly and
  runs the historical path (fail-closed), never a partial admission;
* the ONE-RUN scope is real: the control resets when the run is handed off and
  is never persisted;
* DEBUG alone never activates the prototype.

No environment preparation, no debug flag and no hidden toggle is used: the
only intent is the GUI control. The real Windows/NTFS/GPU qualification is
STILL PENDING (see the R5 blocker) and is NOT claimed here.
"""

from __future__ import annotations

import glob
import inspect
import json
import os
import subprocess
import sys
import tempfile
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
from zemosaic import zemosaic_gui_qt as gui  # noqa: E402
from zemosaic import zemosaic_worker as zw  # noqa: E402
from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import coord_reuse as zcr  # noqa: E402
from zemosaic.core.zegrid import photometric as zphot  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
_TRANSPORT_KEY = "zegrid_coord_reuse_beta"
_REAL_RUN_ZEGRID = zz.run_zegrid_mode
_TINY_CORPUS_TOOL = REPO_ROOT / "tools" / "zegrid_m6" / "make_tiny_corpus.py"


# ---------------------------------------------------------------------------
# Fixtures / harness
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_expert_env(monkeypatch):
    """No environment preparation: the only intent is the GUI control."""
    monkeypatch.delenv("ZEMOSAIC_DEEP_TELEMETRY", raising=False)
    monkeypatch.delenv("ZEMOSAIC_SHADOW_CONTRACT", raising=False)
    monkeypatch.delenv("ZEMOSAIC_LOG_LEVEL", raising=False)


class _Queue:
    """Minimal progress-queue stand-in (the worker only calls ``put``)."""

    def __init__(self) -> None:
        self.items: list = []

    def put(self, item, *args, **kwargs):
        self.items.append(item)

    def get_nowait(self):
        raise __import__("queue").Empty

    def empty(self):
        return not self.items


def _corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "in"
    if not corpus.exists():
        proc = subprocess.run(
            [sys.executable, str(_TINY_CORPUS_TOOL), str(corpus)],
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


def _new_window(tmp_path: Path, monkeypatch, cfg_name: str = "zemosaic_config.json"):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / cfg_name
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), app, cfg_path


def _scratch_dirs():
    return sorted(
        glob.glob(os.path.join(tempfile.gettempdir(), "zm-wcs-reuse-*"))
    )


def _run_via_real_worker(
    monkeypatch,
    gui_kwargs,
    corpus: Path,
    out: Path,
    store: Path,
    captured: dict,
):
    """Cross the REAL GUI -> worker boundary, then the real ZeGrid engine.

    ``captured`` receives the EXACT ``coord_reuse`` kwarg and the diagnostics
    dict the product handed to ``photometric.compute_global_gauge``, plus the
    scratch directories that existed at that moment.
    """
    real_gauge = zphot.compute_global_gauge

    def _gauge(*args, **kwargs):
        captured["coord_reuse"] = kwargs.get("coord_reuse")
        captured["gauge_kwargs"] = dict(kwargs)
        diagnostics = kwargs.get("diagnostics")
        if diagnostics is not None:
            diagnostics["__test_seen__"] = sorted(diagnostics)
        captured["diagnostics"] = diagnostics
        captured["scratch_during"] = _scratch_dirs()
        return real_gauge(*args, **kwargs)

    monkeypatch.setattr(zphot, "compute_global_gauge", _gauge)

    def _redirect(**kwargs):
        captured.setdefault("engine_kwargs", dict(kwargs))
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


def _science_bytes(out: Path) -> bytes:
    return (out / "mosaic_grid.fits").read_bytes()


def _manifest(out: Path) -> dict:
    return json.loads(
        (out / "zegrid_manifest.json").read_text(encoding="utf-8")
    )


def _coord_diag(out: Path):
    return (_manifest(out).get("gauge_diagnostics") or {}).get("coord_reuse")


# ---------------------------------------------------------------------------
# 1. Policy: the FIXED beta numbers are engine-owned, never user-editable
# ---------------------------------------------------------------------------

def test_beta_policy_is_fixed_and_strict():
    assert zcr.BETA_MAX_SCRATCH_BYTES == 8 * GIB
    assert zcr.BETA_FREE_SPACE_MARGIN_BYTES == 16 * GIB

    request = zcr.beta_request()
    assert request.enabled is True
    assert request.max_scratch_bytes == 8 * GIB
    assert request.free_space_margin_bytes == 16 * GIB
    assert request.scratch_root is None  # R3 PLAN resolves + re-qualifies it
    assert request.experimental_gpu_reuse is True
    assert request.entry_overhead_bytes == 4096


def test_beta_transport_normalisation_is_strict():
    assert zcr.normalize_beta_transport(None) is None
    assert zcr.normalize_beta_transport({"opted_in": True}) == {"opted_in": True}

    for bad in (
        {"opted_in": 1},
        {"opted_in": "yes"},
        {"opted_in": False},
        {},
        {"opted_in": True, "max_scratch_bytes": 1 << 40},  # cap is NOT settable
        {"opted_in": True, "scratch_root": "/tmp/elsewhere"},
        ["opted_in"],
        True,
    ):
        with pytest.raises(ValueError):
            zcr.normalize_beta_transport(bad)

    # The engine-side authority refuses the same payloads.
    assert zz._normalize_coord_reuse_beta_option(None) is None
    assert zz._normalize_coord_reuse_beta_option({"opted_in": True}) == {
        "opted_in": True
    }
    with pytest.raises(ValueError):
        zz._normalize_coord_reuse_beta_option({"opted_in": True, "budget": 1})


# ---------------------------------------------------------------------------
# 2. GUI: default OFF, not persisted, one-run scoped, exact transport
# ---------------------------------------------------------------------------

def test_gui_control_default_off_and_not_persisted(tmp_path, monkeypatch):
    window, _app, cfg_path = _new_window(tmp_path, monkeypatch)
    checkbox = window._zegrid_coord_reuse_beta_checkbox

    assert checkbox.isChecked() is False
    assert checkbox.text() == "Réutilisation WCS expérimentale (jauge)"
    assert window._coord_reuse_beta_transport() is None

    _args, worker_kwargs = window._build_worker_invocation(skip_filter_ui=True)
    assert _TRANSPORT_KEY not in worker_kwargs
    assert "coord_reuse" not in window.config
    assert _TRANSPORT_KEY not in window.config

    # ON -> the boolean intent only, in the ONE transport, the worker kwargs
    # and the run snapshot.
    checkbox.setChecked(True)
    assert window._coord_reuse_beta_transport() == {"opted_in": True}
    transport = window._effective_zegrid_transport()
    assert transport[_TRANSPORT_KEY] == {"opted_in": True}
    _args, worker_kwargs = window._build_worker_invocation(skip_filter_ui=True)
    assert worker_kwargs[_TRANSPORT_KEY] == {"opted_in": True}
    snapshot = window._snapshot_for_run()
    assert snapshot[_TRANSPORT_KEY] == {"opted_in": True}

    # ... and it is NEVER written to the config file.
    window._save_config()
    if cfg_path.is_file():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert _TRANSPORT_KEY not in saved
        assert "coord_reuse" not in saved

    # A NEW window/process reading the SAME config file starts OFF.
    window2, _app2, _cfg2 = _new_window(
        tmp_path, monkeypatch, cfg_name="zemosaic_config.json"
    )
    assert window2._zegrid_coord_reuse_beta_checkbox.isChecked() is False
    assert window2._coord_reuse_beta_transport() is None
    _args2, worker_kwargs2 = window2._build_worker_invocation(skip_filter_ui=True)
    assert _TRANSPORT_KEY not in worker_kwargs2


def test_one_run_scope_resets_control_after_handoff(tmp_path, monkeypatch):
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    checkbox = window._zegrid_coord_reuse_beta_checkbox
    checkbox.setChecked(True)

    # Consuming with no opt-in is a no-op (never a spurious reset log).
    window._consume_zegrid_coord_reuse_opt_in(False)
    assert checkbox.isChecked() is True

    window._consume_zegrid_coord_reuse_opt_in(True)
    assert checkbox.isChecked() is False
    assert window._coord_reuse_beta_transport() is None
    _args, worker_kwargs = window._build_worker_invocation(skip_filter_ui=True)
    assert _TRANSPORT_KEY not in worker_kwargs


def test_debug_alone_never_activates_the_prototype(tmp_path, monkeypatch):
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    combo = window.log_level_combo
    combo.setCurrentIndex(combo.findData("DEBUG"))
    window._collect_config_from_widgets()
    _args, worker_kwargs = window._build_worker_invocation(skip_filter_ui=True)
    assert worker_kwargs["logging_level"] == "DEBUG"
    assert _TRANSPORT_KEY not in worker_kwargs
    assert window._zegrid_coord_reuse_beta_checkbox.isChecked() is False


# ---------------------------------------------------------------------------
# 3. GUI -> worker seam: the generic signature filter can never drop it
# ---------------------------------------------------------------------------

def test_worker_signature_guard_keeps_the_transport():
    params = inspect.signature(zw.run_hierarchical_mosaic).parameters
    assert _TRANSPORT_KEY in params
    # The ``_config`` suffix rule must not rename the transport key: there is
    # no ``..._config`` counterpart in the signature, so the GUI name survives.
    assert f"{_TRANSPORT_KEY}_config" not in params
    # It is NOT a run-policy key: it must never leak into the persisted zconfig
    # namespace (which would make it sticky across launches).
    assert _TRANSPORT_KEY not in zw._ZEGRID_POLICY_TRANSPORT_KEYS

    # The production filter rule (only signature params survive) applied to a
    # payload that also carries junk.
    payload = {
        _TRANSPORT_KEY: {"opted_in": True},
        "zegrid_gauge_import": None,
        "not_a_real_worker_kwarg": 1,
    }
    kept = {k: v for k, v in payload.items() if k in params}
    assert kept == {
        _TRANSPORT_KEY: {"opted_in": True},
        "zegrid_gauge_import": None,
    }


# ---------------------------------------------------------------------------
# 4. Real GUI -> backend runs (OFF / ON refused / ON admitted plumbing)
# ---------------------------------------------------------------------------

def test_real_run_off_is_historical_and_on_is_visible(tmp_path, monkeypatch):
    # Pin the portable RAM probe so both runs see the SAME admission context.
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)
    before = set(_scratch_dirs())

    # ---- baseline: default OFF, never touched by the experiment ----
    base_out = tmp_path / "base_run"
    captured_off: dict = {}
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        base_out,
        base_out / "zegrid-durable",
        captured_off,
    )
    assert captured_off["coord_reuse"] is None
    assert "__test_seen__" in captured_off["diagnostics"]
    assert "coord_reuse" not in captured_off["diagnostics"]
    assert captured_off["scratch_during"] == []
    assert _coord_diag(base_out) is None
    base_science = _science_bytes(base_out)

    # ---- explicit OFF (control exists and is unchecked) ----
    assert window._zegrid_coord_reuse_beta_checkbox.isChecked() is False
    off_out = tmp_path / "off_run"
    captured_explicit_off: dict = {}
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        off_out,
        off_out / "zegrid-durable",
        captured_explicit_off,
    )
    assert captured_explicit_off["coord_reuse"] is None
    assert "coord_reuse" not in captured_explicit_off["diagnostics"]
    assert _science_bytes(off_out) == base_science

    # ---- ON: the real fixed policy is transported... ----
    window._zegrid_coord_reuse_beta_checkbox.setChecked(True)
    on_out = tmp_path / "on_run"
    captured_on: dict = {}
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        on_out,
        on_out / "zegrid-durable",
        captured_on,
    )
    # The EXACT object that reached photometric.compute_global_gauge.
    request = captured_on["coord_reuse"]
    assert isinstance(request, zcr.CoordReuseRequest)
    assert request.enabled is True
    assert request.max_scratch_bytes == 8 * GIB
    assert request.free_space_margin_bytes == 16 * GIB
    assert request.scratch_root is None
    assert request.experimental_gpu_reuse is True
    # No unexpected kwarg reached the gauge: the known seam only.
    assert set(captured_on["gauge_kwargs"]) <= {
        "workers",
        "counts_workers",
        "pairs_plan",
        "pairs_budget_bytes",
        "progress_callback",
        "emit",
        "diagnostics",
        "coord_reuse",
        "gpu_photometry",
        "wcs_profile",
    }

    # ... and the diagnostic block is published in the manifest.
    diag = _coord_diag(on_out)
    assert diag is not None
    assert diag["prototype"] is True
    assert diag["budget_bytes"] == 8 * GIB
    assert diag["free_space_margin_bytes"] == 16 * GIB
    assert diag["platform"] in ("posix", "nt")
    assert diag["gpu"] in (
        "not_qualified_prototype",
        "experimental_opt_in_unqualified",
    )

    # The scratch is ALWAYS cleaned up, whatever the decision was.
    assert _scratch_dirs() == sorted(before)

    # Science is byte-identical whether the prototype is OFF or ON (the store
    # is advisory; a hit returns the byte-identical coords the product computes).
    assert _science_bytes(on_out) == base_science

    # The decision is HOST-INDEPENDENT in shape and must be internally
    # consistent: an admitted plan really wrote/reused entries, a refused plan
    # ran the historical path with NO entry at all. Never a partial admission.
    if diag["enabled"]:
        assert diag["reason"] is None
        assert diag["planned_worst_case_bytes"] <= 8 * GIB
        assert diag["entries_written"] >= 1
        assert diag["hits"] >= 1
        assert diag["degraded"] == 0
        assert diag["ledger_damaged"] is False
        assert diag["gpu"] == "not_qualified_prototype"  # no GPU in this run
        assert diag["scratch_removed"] is True
    else:
        assert diag["reason"] in (
            "insufficient_free_space",
            "free_space_unknown",
            "filesystem_not_qualified",
            "network_filesystem",
            "volume_info_unavailable",
            "budget_below_worst_case",
        ), diag
        assert diag["entries_written"] == 0
        assert diag["hits"] == 0
        # A refused PLAN never calls ``begin``: no session existed to remove.
        assert diag["scratch_removed"] is False
    assert (on_out / "mosaic_grid.fits").is_file()


def test_real_run_refuses_when_worst_case_exceeds_the_cap(tmp_path, monkeypatch):
    """Fail-closed: an unprovable bound is refused VISIBLY, science unchanged.

    The cap is the engine-owned fixed policy; here it is REDUCED so the worst
    case of this corpus provably exceeds it. The GUI/transport chain is the
    real one, and the run must fall back to the historical path without
    creating any scratch and without changing the science.
    """
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)
    monkeypatch.setattr(zcr, "BETA_MAX_SCRATCH_BYTES", 1)

    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)
    before = set(_scratch_dirs())

    ref_out = tmp_path / "ref_run"
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        ref_out,
        ref_out / "zegrid-durable",
        {},
    )
    ref_science = _science_bytes(ref_out)

    window._zegrid_coord_reuse_beta_checkbox.setChecked(True)
    on_out = tmp_path / "on_run"
    captured: dict = {}
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        on_out,
        on_out / "zegrid-durable",
        captured,
    )

    assert isinstance(captured["coord_reuse"], zcr.CoordReuseRequest)
    assert captured["coord_reuse"].max_scratch_bytes == 1
    diag = _coord_diag(on_out)
    assert diag is not None
    assert diag["enabled"] is False
    assert diag["reason"] == "budget_below_worst_case"
    assert diag["entries_written"] == 0
    # A refused PLAN never calls ``begin``: no session existed to remove.
    assert diag["scratch_removed"] is False
    # No scratch was created at all.
    assert captured["scratch_during"] == []
    assert _scratch_dirs() == sorted(before)
    assert _science_bytes(on_out) == ref_science


def test_plan_refuses_unqualified_volume_and_oversized_footprint(monkeypatch):
    """Unit witness of the two refusals the beta GUI relies on."""
    request = zcr.beta_request()
    entries = [1024]

    monkeypatch.setattr(
        zcr, "scratch_location_qualified", lambda path: (False, "network_volume", None)
    )
    plan = zcr.plan_coord_reuse(request, entry_bytes=entries)
    assert plan.enabled is False
    assert plan.reason == "network_volume"

    monkeypatch.undo()
    # Oversized footprint (worst case above the fixed 8 GiB cap).
    plan = zcr.plan_coord_reuse(request, entry_bytes=[9 * GIB])
    assert plan.enabled is False
    assert plan.reason == "budget_below_worst_case"

    # Free space that cannot cover the cap AND the margin.
    monkeypatch.setattr(
        zcr.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(total=1 << 40, used=1 << 40, free=8 * GIB),
    )
    plan = zcr.plan_coord_reuse(request, entry_bytes=entries)
    assert plan.enabled is False
    assert plan.reason == "insufficient_free_space"


def test_engine_refuses_malformed_transport_before_creating_anything(tmp_path):
    """An impossible GUI payload is refused by the engine authority."""
    with pytest.raises(ValueError):
        _REAL_RUN_ZEGRID(
            input_folder=str(tmp_path / "nope"),
            output_folder=str(tmp_path / "out"),
            zegrid_coord_reuse_beta={"opted_in": True, "experimental_gpu_reuse": True},
        )
    assert not (tmp_path / "out").exists()
