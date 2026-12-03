"""ZM-DEBUG-DEEP-TELEMETRY-GUI — GUI logging level DEBUG implies deep instrumentation.

Product decision (Tristan): the EXISTING GUI logging dropdown stays exactly
``ERROR / WARN / INFO / DEBUG``. Selecting ``DEBUG`` implicitly enables the new
native deep instrumentation for that run. No checkbox, no new entry, no label
note, no ZeAlfie change. The implication is documented only in code comments.

This module locks the contract end to end:

    real QComboBox (ERROR/WARN/INFO/DEBUG, labels unchanged)
      -> real ``_build_worker_invocation`` transport (``logging_level``)
      -> real ``run_hierarchical_mosaic`` ZeGrid branch
      -> ``run_zegrid_mode(deep_telemetry=...)`` (captured at the engine boundary)
      -> real ``_run_single`` activation (``deep_telemetry OR env``)

It also proves, over the REAL tiny product corpus:

* GUI DEBUG (``deep_telemetry=True``) creates ``<output>/deep-telemetry/attempt-<id>/``
  with a parent ``events.jsonl`` + ``summary.json`` and correlated worker events;
* GUI INFO/WARN/ERROR (``deep_telemetry=False``) leave deep telemetry OFF;
* the explicit ``ZEMOSAIC_DEEP_TELEMETRY=1`` expert/headless override still works;
* activation is run-scoped: a DEBUG run then an INFO run in the SAME process
  cannot leak (first has a deep folder, second does not);
* science pixel data and committed cell identity are identical DEBUG vs INFO
  (the observer never changes science or decisions);
* no transported key reaches a backend signature that rejects it.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from astropy.io import fits  # noqa: E402

from zemosaic import zemosaic_config as zconfig_mod  # noqa: E402
from zemosaic import zemosaic_worker as zw  # noqa: E402
from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402
from zemosaic.core.zegrid import run_publication as zpub  # noqa: E402

import test_zegrid_resume_complete_gpu_rerun as RERUN  # noqa: E402
from test_zegrid_r55e4_gui_gpu_toggle import _worker_required_kwargs  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_deep_env(monkeypatch):
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    monkeypatch.delenv("ZEMOSAIC_LOG_LEVEL", raising=False)
    zdeep.close_all("test_teardown")
    yield
    zdeep.close_all("test_teardown")


# ---------------------------------------------------------------------------
# 1. GUI dropdown is byte-for-byte unchanged and DEBUG travels verbatim
# ---------------------------------------------------------------------------

def _new_window(tmp_path, monkeypatch):
    import zemosaic.zemosaic_gui_qt as gui

    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), cfg_path


def test_gui_logging_dropdown_labels_unchanged_and_debug_transport(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except Exception:  # pragma: no cover - Qt not installed
        pytest.skip("PySide6 unavailable")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    win, _cfg_path = _new_window(tmp_path, monkeypatch)

    combo = win.log_level_combo
    values = [combo.itemData(i) for i in range(combo.count())]
    labels = [combo.itemText(i) for i in range(combo.count())]
    # Values and labels are byte-for-byte the historical product surface.
    assert values == ["ERROR", "WARN", "INFO", "DEBUG"]
    assert labels == ["Error", "Warn", "Info", "Debug"]

    # Select DEBUG and collect the real GUI snapshot.
    combo.setCurrentIndex(combo.findData("DEBUG"))
    win._collect_config_from_widgets()
    assert win.config["logging_level"] == "DEBUG"

    # The worker invocation payload transports the value verbatim (no rewrite,
    # no extra key, no checkbox, no note).
    _args, worker_kwargs = win._build_worker_invocation(skip_filter_ui=True)
    assert worker_kwargs["logging_level"] == "DEBUG"
    assert worker_kwargs["worker_logging_level"] == "DEBUG"


# ---------------------------------------------------------------------------
# 2. Worker -> engine handoff: DEBUG implies deep telemetry, INFO/WARN/ERROR off
# ---------------------------------------------------------------------------

def _drive_worker_to_engine(monkeypatch, *, logging_level: str) -> dict:
    captured: dict = {}

    def _capture(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(zz, "run_zegrid_mode", _capture)
    monkeypatch.setattr(zw, "ZEMOSAIC_CONFIG_AVAILABLE", True)
    from types import SimpleNamespace

    monkeypatch.setattr(
        zw,
        "zemosaic_config",
        SimpleNamespace(
            load_config=lambda: {"zegrid_mode_enabled": True}
        ),
    )

    kwargs = _worker_required_kwargs("/tmp/zmdbg-in", "/tmp/zmdbg-out")
    kwargs["filter_overrides"] = {"processing_mode": "zegrid"}
    kwargs["logging_level_config"] = logging_level
    zw.run_hierarchical_mosaic(**kwargs)

    assert captured, "ZeGrid engine was not reached"
    return captured


@pytest.mark.parametrize("level,expected", [("DEBUG", True), ("INFO", False),
                                             ("WARN", False), ("ERROR", False)])
def test_worker_logging_level_drives_deep_telemetry_flag(monkeypatch, level, expected):
    captured = _drive_worker_to_engine(monkeypatch, logging_level=level)
    assert "deep_telemetry" in captured, "worker did not transport deep_telemetry"
    assert captured["deep_telemetry"] is expected


def test_worker_transports_deep_telemetry_case_insensitive(monkeypatch):
    captured = _drive_worker_to_engine(monkeypatch, logging_level="debug")
    assert captured["deep_telemetry"] is True
    captured = _drive_worker_to_engine(monkeypatch, logging_level="  INFO  ")
    assert captured["deep_telemetry"] is False


# ---------------------------------------------------------------------------
# 3. Real tiny product path: DEBUG creates an attempt folder, INFO creates none,
#    science + commit identity identical (observer never changes anything).
# ---------------------------------------------------------------------------

def _run_product(tmp_path, monkeypatch, out: Path, *, deep: bool, env: bool):
    if env:
        monkeypatch.setenv(zdeep.ENV_VAR, "1")
    else:
        monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)
    store = out / "zegrid-durable"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store),
        zegrid_halo_px=8,
        use_gpu=False,
        deep_telemetry=deep,
    )
    return out, store


def _science_data(out: Path):
    products = json.loads(
        (out / zpub.PRODUCTS_JSON_FILENAME).read_text(encoding="utf-8")
    )
    gen_dir = Path(products["generation_dir"])
    sci_name = products["products"][zpub.ROLE_SCIENCE]["file"]
    with fits.open(gen_dir / sci_name, memmap=False) as hdul:
        return hdul[0].data


def _commit_cids(store: Path):
    return sorted(p.stem.split("__")[0] for p in (store / "commits").glob("*.json"))


def _attempt_dir(out: Path) -> Path:
    folders = sorted((out / "deep-telemetry").glob("attempt-*"))
    assert len(folders) == 1, folders
    return folders[0]


def test_real_product_debug_creates_attempt_folder_and_info_creates_none(
    tmp_path, monkeypatch
):
    """DEBUG creates a real bounded attempt folder; INFO creates none, and
    science + committed cell identity are byte-identical between the two runs
    (the observer never changes science or decisions)."""
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)

    info_out, info_store = _run_product(
        tmp_path, monkeypatch, tmp_path / "info", deep=False, env=False
    )
    assert not (info_out / "deep-telemetry").exists()

    dbg_out, dbg_store = _run_product(
        tmp_path, monkeypatch, tmp_path / "dbg", deep=True, env=False
    )

    # Real attempt folder with parent events + summary (and any pid-suffixed
    # worker event files are enumerated in the summary).
    attempt = _attempt_dir(dbg_out)
    parent_events = attempt / "events.jsonl"
    summary = attempt / "summary.json"
    assert parent_events.is_file() and parent_events.stat().st_size > 0
    assert summary.is_file()

    rows = [
        json.loads(x)
        for x in parent_events.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    kinds = {r["event"] for r in rows}
    assert "run_start" in kinds
    assert "phase" in kinds
    assert all(r["attempt_id"] for r in rows)

    # The summary accounts for the parent file; child files are enumerated
    # separately and are a superset proof that real worker processes ran.
    summary_data = json.loads(summary.read_text(encoding="utf-8"))
    assert summary_data["events_written"] == len(rows)
    assert summary_data["truncated"] is False
    # ``close()`` enumerates child files in OS-glob order, so compare as sets.
    assert sorted(summary_data["child_event_files"]) == sorted(
        p.name for p in attempt.glob("events-*.jsonl")
    )

    # Science pixel data and committed cell identity are identical.
    info_sci = _science_data(info_out)
    dbg_sci = _science_data(dbg_out)
    assert info_sci.shape == dbg_sci.shape
    assert (info_sci == dbg_sci).all()
    assert _commit_cids(info_store) == _commit_cids(dbg_store)


def test_same_process_debug_then_info_no_bleed(tmp_path, monkeypatch):
    """Run-scoped activation: a DEBUG run then an INFO run in the SAME process
    cannot leak deep telemetry into the second run."""
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)

    dbg_out = tmp_path / "dbg"
    zz.run_zegrid_mode(
        str(corpus), str(dbg_out), None,
        zconfig=RERUN._zconfig(dbg_out / "zegrid-durable"),
        zegrid_halo_px=8, use_gpu=False, deep_telemetry=True,
    )
    assert (dbg_out / "deep-telemetry").is_dir()

    info_out = tmp_path / "info"
    zz.run_zegrid_mode(
        str(corpus), str(info_out), None,
        zconfig=RERUN._zconfig(info_out / "zegrid-durable"),
        zegrid_halo_px=8, use_gpu=False, deep_telemetry=False,
    )
    assert not (info_out / "deep-telemetry").exists()


def test_env_override_still_enables_deep_for_non_debug(tmp_path, monkeypatch):
    """The explicit ZEMOSAIC_DEEP_TELEMETRY=1 expert/headless override still
    enables deep telemetry for a non-DEBUG (deep_telemetry=False) run."""
    out, _store = _run_product(
        tmp_path, monkeypatch, tmp_path / "out", deep=False, env=True
    )
    assert (out / "deep-telemetry").is_dir()
    attempt = _attempt_dir(out)
    assert (attempt / "events.jsonl").is_file()
    assert (attempt / "summary.json").is_file()


# ---------------------------------------------------------------------------
# 4. Generic kwargs / backend signature guard (the durable GUI->engine lesson)
# ---------------------------------------------------------------------------

def test_no_transported_key_can_reach_a_rejecting_backend_signature():
    """``deep_telemetry`` is declared on the product entry and the pass entry,
    neither forwards through a ``**kwargs`` catch-all, and it never appears on a
    backend signature — so no transported key can reach a backend that rejects
    it."""
    entry = inspect.signature(zz.run_zegrid_mode).parameters
    single = inspect.signature(zz._run_single).parameters

    # Declared (consumed) at the product and pass boundaries.
    assert "deep_telemetry" in entry and "deep_telemetry" in single
    # No var-keyword catch-all on either boundary: an unknown key fails loudly
    # instead of being silently forwarded to a backend.
    assert "kwargs" not in entry and "kwargs" not in single

    # The real stacking backends have explicit signatures (no **kwargs) and do
    # NOT accept ``deep_telemetry`` — so it MUST be consumed upstream, which the
    # real-product tests above prove end to end (no TypeError in either run).
    for fn in (zz._run_cell_stream, zz._run_cell_inmem):
        params = inspect.signature(fn).parameters
        assert "deep_telemetry" not in params
        assert "kwargs" not in params
