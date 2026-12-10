"""ZM-WCS-REUSE-R7 — default-on ZeGrid WCS coordinate reuse.

This is the bounded product-path witness of the accepted coordinate-reuse
prototype (R2–R6) after it became the DEFAULT policy:

    real ZeGrid GUI worker invocation (no control, no transport key)
      -> real run_hierarchical_mosaic_process (GUI -> worker boundary)
      -> real run_zegrid_mode (env policy resolved in the ENGINE process)
      -> real _run_single
      -> real photometric.compute_global_gauge(coord_reuse=...)

and that

* with no environment variable the DYNAMIC request is built (no fixed cap: the
  budget is the exact worst case of the run) and reaches the real gauge; the
  manifest publishes the decision;
* ``ZEMOSAIC_ZEGRID_WCS_REUSE=0`` restores the historical path byte for byte:
  no request, no scratch, no ``coord_reuse`` diagnostic, identical science;
* a malformed value fails CLOSED to the historical path and is reported
  visibly (it can never enable the scratch);
* a refusal (worst case above the cap) is visible, creates no scratch and
  does not change the science or abort the run;
* the experimental GUI checkbox / one-run transport / snapshot key are GONE.

The real Windows/NTFS/GPU qualification is still PENDING and is NOT claimed.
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

import pytest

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
def _clean_env(monkeypatch):
    """The default policy is the product; tests opt out explicitly."""
    for name in (
        "ZEMOSAIC_ZEGRID_WCS_REUSE",
        "ZEMOSAIC_DEEP_TELEMETRY",
        "ZEMOSAIC_SHADOW_CONTRACT",
        "ZEMOSAIC_LOG_LEVEL",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def scratch_home(tmp_path, monkeypatch):
    """A scratch root on the REAL big local volume (pytest tmp is tmpfs)."""
    root = Path(tempfile.mkdtemp(prefix="zm-wcs-r7-", dir=str(Path.home())))
    # ``coord_reuse`` resolves a ``None`` scratch root to ``tempfile.gettempdir``.
    monkeypatch.setattr(zcr.tempfile, "gettempdir", lambda: str(root))
    try:
        yield root
    finally:
        import shutil

        shutil.rmtree(root, ignore_errors=True)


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


def _new_window(tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), app, cfg_path


def _scratch_dirs(root: Path):
    return sorted(glob.glob(os.path.join(str(root), "zm-wcs-reuse-*")))


def _run_via_real_worker(
    monkeypatch,
    gui_kwargs,
    corpus: Path,
    out: Path,
    store: Path,
    captured: dict,
):
    """Cross the REAL GUI -> worker boundary, then the real ZeGrid engine."""
    real_gauge = zphot.compute_global_gauge

    def _gauge(*args, **kwargs):
        captured["coord_reuse"] = kwargs.get("coord_reuse")
        captured["gauge_kwargs"] = dict(kwargs)
        diagnostics = kwargs.get("diagnostics")
        if diagnostics is not None:
            diagnostics["__test_seen__"] = sorted(diagnostics)
        captured["diagnostics"] = diagnostics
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

    queue = _Queue()
    kwargs = dict(gui_kwargs)
    kwargs.pop("progress_queue", None)
    kwargs["filter_overrides"] = {"processing_mode": "zegrid"}
    kwargs["input_dir"] = str(corpus)
    kwargs["output_dir"] = str(out)
    kwargs["input_folder"] = str(corpus)
    kwargs["output_folder"] = str(out)
    zw.run_hierarchical_mosaic_process(queue, **kwargs)
    captured["queue"] = list(queue.items)


def _science_bytes(out: Path) -> bytes:
    return (out / "mosaic_grid.fits").read_bytes()


def _manifest(out: Path) -> dict:
    return json.loads(
        (out / "zegrid_manifest.json").read_text(encoding="utf-8")
    )


def _coord_diag(out: Path):
    return (_manifest(out).get("gauge_diagnostics") or {}).get("coord_reuse")


# ---------------------------------------------------------------------------
# 1. Policy contract
# ---------------------------------------------------------------------------

def test_default_policy_is_on_and_dynamic():
    policy = zcr.resolve_reuse_policy({})
    assert policy.enabled is True
    assert policy.source == "default"

    request = zcr.default_request(policy)
    assert isinstance(request, zcr.CoordReuseRequest)
    assert request.enabled is True
    # R8: NO fixed aggregate cap. The PLAN derives the budget from this run.
    assert request.max_scratch_bytes is None
    assert request.free_space_margin_bytes == 16 * GIB
    assert request.scratch_root is None  # R3 PLAN resolves + re-qualifies it
    assert request.experimental_gpu_reuse is True
    assert request.entry_overhead_bytes == 4096
    assert request.policy_source == "default"
    assert request.policy_env_var == "ZEMOSAIC_ZEGRID_WCS_REUSE"
    assert not hasattr(zcr, "DEFAULT_MAX_SCRATCH_BYTES")


def test_default_request_keeps_gpu_parity_unqualified(scratch_home):
    request = zcr.default_request()
    assert request.experimental_gpu_reuse is True
    plan = zcr.plan_coord_reuse(
        request,
        entry_bytes=[zcr.entry_bytes_for((32, 32))],
        gpu_requested=True,
    )
    assert plan.enabled is True
    assert plan.gpu_experimental is True
    block = zcr.diagnostic(
        plan, {}, scratch_removed=None, request=request
    )
    assert block["gpu"] == "experimental_parity_unqualified"
    assert block["policy_source"] == "default"


def test_env_tokens_and_fail_closed_contract():
    for raw in ("1", "true", "YES", " on ", "y", "T"):
        policy = zcr.resolve_reuse_policy({"ZEMOSAIC_ZEGRID_WCS_REUSE": raw})
        assert policy.enabled is True, raw
        assert policy.source == "env"
        assert zcr.default_request(policy) is not None

    for raw in ("0", "false", "NO", " off ", "n", "F"):
        policy = zcr.resolve_reuse_policy({"ZEMOSAIC_ZEGRID_WCS_REUSE": raw})
        assert policy.enabled is False, raw
        assert policy.source == "env"
        assert zcr.default_request(policy) is None

    for raw in ("", "  ", "banana", "2", "maybe"):
        policy = zcr.resolve_reuse_policy({"ZEMOSAIC_ZEGRID_WCS_REUSE": raw})
        assert policy.enabled is False, raw
        assert policy.source == "env_invalid"
        assert policy.reason == "invalid_value"
        assert zcr.default_request(policy) is None


def test_decision_line_labels_default_policy_not_qualification():
    diag = {
        "enabled": True,
        "budget_bytes": 1024,
        "planned_worst_case_bytes": 1024,
        "free_space_margin_bytes": 16 * GIB,
        "free_bytes_at_plan": 40 * GIB,
        "scratch_fs": "ext4",
        "entries_written": 3,
        "planned_entries": 4,
        "hits": 3,
        "misses": 0,
        "degraded": 0,
        "gpu": "not_applicable",
        "scratch_removed": True,
    }
    line = zz._coord_reuse_decision_line(diag, {"source": "default"})
    assert "ADMITTED" in line
    assert "default-on policy default" in line
    assert f"free_at_plan={40 * GIB}" in line
    assert "qualif" not in line.lower()
    refused = dict(
        diag, enabled=False, reason="insufficient_free_space",
        refusal_domain="disk",
    )
    line = zz._coord_reuse_decision_line(refused, {"source": "env"})
    assert "REFUSED" in line
    assert "reason=insufficient_free_space" in line
    # R8: a disk refusal is labelled, and never reads as a GPU fallback.
    assert "domain=disk" in line


# ---------------------------------------------------------------------------
# 2. The experimental GUI control / transport is GONE
# ---------------------------------------------------------------------------

def test_gui_has_no_control_no_transport_and_no_persistence(tmp_path, monkeypatch):
    window, _app, cfg_path = _new_window(tmp_path, monkeypatch)

    assert not hasattr(window, "_zegrid_coord_reuse_beta_checkbox")
    assert not hasattr(window, "_coord_reuse_beta_transport")
    assert _TRANSPORT_KEY not in window.config

    _args, worker_kwargs = window._build_worker_invocation(skip_filter_ui=True)
    assert _TRANSPORT_KEY not in worker_kwargs
    assert "coord_reuse" not in worker_kwargs

    snapshot = window._snapshot_for_run()
    assert _TRANSPORT_KEY not in snapshot
    assert "coord_reuse" not in snapshot

    window._save_config()
    if cfg_path.is_file():
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert _TRANSPORT_KEY not in saved
        assert "coord_reuse" not in saved


def test_no_dead_transport_in_any_worker_signature():
    for fn in (zw.run_hierarchical_mosaic, zz.run_zegrid_mode, zz._run_single):
        params = inspect.signature(fn).parameters
        assert _TRANSPORT_KEY not in params, fn
        assert "coord_reuse_beta" not in params, fn
    # The engine entry owns the decision; the gauge seam takes the built request.
    assert "coord_reuse" in inspect.signature(zz._run_single).parameters
    assert "coord_reuse" in inspect.signature(
        zphot.compute_global_gauge
    ).parameters


# ---------------------------------------------------------------------------
# 3. Real GUI -> worker -> engine -> gauge runs
# ---------------------------------------------------------------------------

def test_real_run_default_on_and_env_opt_out(
    tmp_path, monkeypatch, scratch_home
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)
    assert _scratch_dirs(scratch_home) == []

    # ---- default policy: no GUI control, no env var ----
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
    request = captured_on["coord_reuse"]
    assert isinstance(request, zcr.CoordReuseRequest)
    # R8: dynamic budget -- no fixed cap anywhere in the product request.
    assert request.max_scratch_bytes is None
    assert request.free_space_margin_bytes == 16 * GIB
    assert request.scratch_root is None
    assert request.experimental_gpu_reuse is True
    assert request.policy_source == "default"

    diag = _coord_diag(on_out)
    assert diag is not None
    assert diag["policy_source"] == "default"
    assert diag["policy_env_var"] == "ZEMOSAIC_ZEGRID_WCS_REUSE"
    assert diag["policy_default_enabled"] is True
    assert diag["budget_mode"] == "dynamic"
    # The ledger budget IS the exact worst case of this run, not 8 GiB and not
    # the volume's free space.
    assert diag["budget_bytes"] == diag["planned_worst_case_bytes"]
    assert 0 < diag["budget_bytes"] < 8 * GIB
    assert diag["free_space_margin_bytes"] == 16 * GIB
    assert diag["free_bytes_at_plan"] is not None
    assert diag["refusal_domain"] is None
    # This host has a qualified local filesystem and enough free space: the
    # default path must really admit, write and reuse, not merely "not crash".
    assert diag["enabled"] is True, diag
    assert diag["reason"] is None
    assert diag["entries_written"] >= 1
    assert diag["hits"] >= 1
    assert diag["degraded"] == 0
    assert diag["ledger_damaged"] is False
    assert diag["scratch_removed"] is True
    assert diag["gpu"] == "not_applicable"
    assert _scratch_dirs(scratch_home) == []
    on_science = _science_bytes(on_out)

    # ---- explicit technical opt-out: byte-identical historical path ----
    monkeypatch.setenv("ZEMOSAIC_ZEGRID_WCS_REUSE", "0")
    off_out = tmp_path / "off_run"
    captured_off: dict = {}
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        off_out,
        off_out / "zegrid-durable",
        captured_off,
    )
    assert captured_off["coord_reuse"] is None
    assert "coord_reuse" not in captured_off["diagnostics"]
    assert _coord_diag(off_out) is None
    assert _scratch_dirs(scratch_home) == []
    assert _science_bytes(off_out) == on_science


def test_malformed_env_value_fails_closed_visibly(
    tmp_path, monkeypatch, scratch_home
):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)
    monkeypatch.setenv("ZEMOSAIC_ZEGRID_WCS_REUSE", "banana")
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)

    out = tmp_path / "bad_env_run"
    captured: dict = {}
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        out,
        out / "zegrid-durable",
        captured,
    )
    assert captured["coord_reuse"] is None
    assert "coord_reuse" not in captured["diagnostics"]
    assert _coord_diag(out) is None
    assert _scratch_dirs(scratch_home) == []
    joined = "\n".join(str(item) for item in captured["queue"])
    assert "FAIL-CLOSED" in joined
    assert "ZEMOSAIC_ZEGRID_WCS_REUSE" in joined


def test_real_run_refuses_when_the_volume_has_no_room(
    tmp_path, monkeypatch, scratch_home
):
    """Fail-closed: a full/unmeasurable volume is refused visibly, science unchanged.

    R8: the refusal is a DISK admission refusal on the exact worst case of this
    run, not a fixed 8 GiB cap. The gauge keeps its own GPU/RAM admission: a
    cache refusal never forces a GPU->CPU fallback by itself.
    """
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)

    # Reference: the exact historical path.
    monkeypatch.setenv("ZEMOSAIC_ZEGRID_WCS_REUSE", "0")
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

    # Default policy ON, but the qualified volume reports zero free bytes.
    monkeypatch.delenv("ZEMOSAIC_ZEGRID_WCS_REUSE")
    monkeypatch.setattr(zcr, "scratch_free_bytes", lambda *a, **k: 0)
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
    assert captured["coord_reuse"].max_scratch_bytes is None
    diag = _coord_diag(on_out)
    assert diag is not None
    assert diag["enabled"] is False
    assert diag["reason"] == "insufficient_free_space"
    assert diag["refusal_domain"] == "disk"
    assert diag["budget_mode"] == "dynamic"
    assert diag["free_bytes_at_plan"] == 0
    assert diag["planned_worst_case_bytes"] > 0
    assert diag["entries_written"] == 0
    # A refused PLAN never calls ``begin``: no session existed to remove.
    assert diag["scratch_removed"] is False
    assert _scratch_dirs(scratch_home) == []
    assert _science_bytes(on_out) == ref_science


def test_real_run_refuses_when_free_space_is_unknown(
    tmp_path, monkeypatch, scratch_home
):
    """Unknown free space is a refusal, never an assumption (R8)."""
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 800 * MIB)
    window, _app, _cfg = _new_window(tmp_path, monkeypatch)
    corpus = _corpus(tmp_path)

    monkeypatch.setenv("ZEMOSAIC_ZEGRID_WCS_REUSE", "0")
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

    monkeypatch.delenv("ZEMOSAIC_ZEGRID_WCS_REUSE")
    monkeypatch.setattr(zcr, "scratch_free_bytes", lambda *a, **k: None)
    out = tmp_path / "unknown_run"
    _run_via_real_worker(
        monkeypatch,
        dict(window._build_worker_invocation(skip_filter_ui=True)[1]),
        corpus,
        out,
        out / "zegrid-durable",
        {},
    )
    diag = _coord_diag(out)
    assert diag["enabled"] is False
    assert diag["reason"] == "free_space_unknown"
    assert diag["refusal_domain"] == "disk"
    assert diag["free_bytes_at_plan"] is None
    assert _scratch_dirs(scratch_home) == []
    assert _science_bytes(out) == ref_science


def test_mount_segregated_refusal_is_visible_and_safe():
    """EQ+ALTZ: one aggregate budget cannot describe two passes.

    The engine refuses the default policy for the whole run (visible WARN,
    both passes on the historical path). This unit witness pins the decision
    line shape; the end-to-end mount branch is covered by the existing
    mount-segregation product tests.
    """
    policy = zcr.resolve_reuse_policy({})
    request = zcr.default_request(policy)
    assert request is not None
    line = zz._coord_reuse_decision_line(
        {"enabled": False, "reason": "mount_segregated_two_passes"},
        {"source": policy.source, "enabled": False},
    )
    assert "REFUSED" in line
    assert "mount_segregated_two_passes" in line
