"""ZM-550-GUI-LAUNCH-PROFILE — GUI Assembly-profile launch dialog (r0, Coco).

Replaces the pre-launch Yes/No filter popup with a unified, beginner-friendly
"ZeGrid launch options" dialog offering a 4-option Assembly profile that always
defaults to Standard. These witnesses prove, without any real corpus or worker
spawn:

  a) the GUI -> worker transport seam carries the frozen
     ``(zegrid_photometric_strategy, zegrid_relative_photometry)`` pair and the
     generic signature guard stays closed;
  b) every one of the 7 locale files carries all new ``qt_zegrid_launch_*`` /
     ``qt_zegrid_profile_*`` keys;
  c) the real ``QDialog`` widgets (combo reset to index 0, live description,
     offer_filter button set, Cancel -> None);
  d) end-to-end ``_start_processing`` propagation into ``worker_kwargs`` AND
     ``run_config_snapshot.json`` while ``zemosaic_config.json`` stays
     ``(legacy, False)``, the "filter" action runs the filter once, the Filter
     button prompts with ``offer_filter=False``, and a durable Resume restores
     its frozen profile.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from zemosaic import zemosaic_config as zconfig_mod  # noqa: E402
from zemosaic import zemosaic_worker as zw  # noqa: E402
from zemosaic import zemosaic_gui_qt as gui  # noqa: E402

NEW_KEYS = (
    "qt_zegrid_launch_title",
    "qt_zegrid_launch_intro",
    "qt_zegrid_profile_standard_label",
    "qt_zegrid_profile_standard_desc",
    "qt_zegrid_profile_multi_label",
    "qt_zegrid_profile_multi_desc",
    "qt_zegrid_profile_mosaic_label",
    "qt_zegrid_profile_mosaic_desc",
    "qt_zegrid_profile_mosaic_multi_label",
    "qt_zegrid_profile_mosaic_multi_desc",
    "qt_zegrid_launch_open_filter",
    "qt_zegrid_launch_start_direct",
    "qt_zegrid_launch_start_now",
)

LOCALES = ("en", "fr", "de", "es", "is", "nl", "pl")

# token -> (strategy, relative_photometry) frozen pair
EXPECTED = {
    "standard": ("legacy", False),
    "multi_instrument": ("legacy", True),
    "large_mosaic": ("hybrid_two_pass", False),
    "large_mosaic_multi": ("hybrid_two_pass", True),
}


def _new_window(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), app


def _enable_zegrid(window):
    window._mode_checkboxes["zegrid"].setChecked(True)
    window._collect_config_from_widgets()


# ---------------------------------------------------------------------------
# a) Generic signature guard + explicit transport
# ---------------------------------------------------------------------------

def test_transport_keys_subset_of_signature_and_preserved():
    sig = set(inspect.signature(zw.run_hierarchical_mosaic).parameters)
    assert set(zw._ZEGRID_POLICY_TRANSPORT_KEYS) <= sig

    kwargs = {
        "zegrid_photometric_strategy": "hybrid_two_pass",
        "zegrid_relative_photometry": True,
    }
    # mirror the run_hierarchical_mosaic_process signature filter
    filtered = {k: v for k, v in kwargs.items() if k in sig}
    assert filtered == kwargs, "both keys must survive signature filtering"
    # and _zegrid_explicit_policy_transport preserves explicit values
    explicit = zw._zegrid_explicit_policy_transport(**kwargs)
    assert explicit == kwargs

    # UNSET is dropped (absence vs explicit semantics preserved)
    unset = zw._zegrid_explicit_policy_transport(
        zegrid_photometric_strategy=zw._ZEGRID_POLICY_UNSET,
        zegrid_relative_photometry=zw._ZEGRID_POLICY_UNSET,
    )
    assert "zegrid_photometric_strategy" not in unset
    assert "zegrid_relative_photometry" not in unset


# ---------------------------------------------------------------------------
# b) All 7 locale files carry every new key
# ---------------------------------------------------------------------------

def test_all_locales_have_new_keys():
    locales = Path(zconfig_mod.__file__).resolve().parent / "locales"
    for lang in LOCALES:
        data = json.loads((locales / f"{lang}.json").read_text(encoding="utf-8"))
        for key in NEW_KEYS:
            assert key in data, (lang, key)


# ---------------------------------------------------------------------------
# c) Real QDialog widget tests
# ---------------------------------------------------------------------------

def _run_dialog_widget_test(window, monkeypatch, offer_filter):
    from PySide6.QtWidgets import QComboBox, QDialog, QLabel, QPushButton

    def fake_exec(self):
        combo = self.findChild(QComboBox, "zegridLaunchProfileCombo")
        desc = self.findChild(QLabel, "zegridLaunchProfileDescription")
        assert combo is not None
        assert desc is not None
        assert combo.count() == 4
        assert combo.currentIndex() == 0  # ALWAYS resets to Standard
        assert combo.itemData(0) == "standard"
        # changing the index live-updates the description for all 4 items
        texts = []
        for i in range(4):
            combo.setCurrentIndex(i)
            texts.append(desc.text())
        assert all(t for t in texts)
        assert len(set(texts)) == 4  # each profile has a distinct description

        start = self.findChild(QPushButton, "zegridLaunchStartButton")
        cancel = self.findChild(QPushButton, "zegridLaunchCancelButton")
        filter_btn = self.findChild(QPushButton, "zegridLaunchFilterButton")
        assert start is not None
        assert cancel is not None
        assert start.isDefault()
        if offer_filter:
            assert filter_btn is not None
        else:
            assert filter_btn is None
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    result = window._ask_zegrid_launch_dialog(offer_filter=offer_filter)
    assert result is None  # Cancel -> None


def test_launch_dialog_widgets_offer_filter_true(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    try:
        _run_dialog_widget_test(window, monkeypatch, offer_filter=True)
    finally:
        window.close()


def test_launch_dialog_widgets_offer_filter_false(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    try:
        _run_dialog_widget_test(window, monkeypatch, offer_filter=False)
    finally:
        window.close()


def test_launch_dialog_never_sticky(tmp_path, monkeypatch):
    """A subsequent open always resets the combo back to index 0 (Standard)."""
    from PySide6.QtWidgets import QComboBox, QDialog

    window, _app = _new_window(tmp_path, monkeypatch)
    seen: list[int] = []

    def fake_exec(self):
        combo = self.findChild(QComboBox, "zegridLaunchProfileCombo")
        seen.append(combo.currentIndex())
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    try:
        window._ask_zegrid_launch_dialog(offer_filter=True)
        window._ask_zegrid_launch_dialog(offer_filter=True)
        assert seen == [0, 0]  # never sticky
    finally:
        window.close()


# ---------------------------------------------------------------------------
# d) End-to-end _start_processing propagation
# ---------------------------------------------------------------------------

def _configure_zegrid_start(window, tmp_path):
    _enable_zegrid(window)
    out = tmp_path / "out"
    # Set both the config value AND the backing QLineEdit, because
    # _start_processing calls _collect_config_from_widgets() which would
    # otherwise clobber a config-only value back to "".
    for key, val in (
        ("input_dir", str(tmp_path / "in")),
        ("output_dir", str(out)),
    ):
        window.config[key] = val
        widget = window._config_fields.get(key, {}).get("widget")
        if widget is not None and hasattr(widget, "setText"):
            widget.setText(val)
    return out


def _force_legacy_graceful(window, monkeypatch):
    """Avoid the durable resume store (and its modal safety dialogs) for the
    pure profile-propagation witnesses; capability is irrelevant to the frozen
    (strategy, relative_photometry) transport pair."""
    monkeypatch.setattr(
        window,
        "_resolve_stop_capability",
        lambda: window.STOP_CAPABILITY_LEGACY_GRACEFUL,
    )


def test_start_processing_profile_propagation(tmp_path, monkeypatch):
    """Each of the 4 profiles -> worker_kwargs AND snapshot, config stays default."""
    window, _app = _new_window(tmp_path, monkeypatch)
    out = _configure_zegrid_start(window, tmp_path)

    captured: dict = {}

    def _fake_begin(args, kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(window, "_begin_async_worker_start", _fake_begin)
    _force_legacy_graceful(window, monkeypatch)

    try:
        for token in EXPECTED:
            captured.clear()
            calls: list = []

            def _fake_ask(offer_filter):
                calls.append(offer_filter)
                return ("start", token)

            monkeypatch.setattr(window, "_ask_zegrid_launch_dialog", _fake_ask)

            window._start_processing(
                skip_filter_prompt=False, predecided_skip_filter_ui=None
            )

            strategy, relphot = EXPECTED[token]
            kwargs = captured["kwargs"]
            assert kwargs["zegrid_photometric_strategy"] == strategy, token
            assert kwargs["zegrid_relative_photometry"] is relphot, token
            assert calls == [True], "exactly one offer_filter=True prompt"

            snap = json.loads((out / "run_config_snapshot.json").read_text())
            assert snap["zegrid_photometric_strategy"] == strategy, token
            assert snap["zegrid_relative_photometry"] is relphot, token

            cfg = json.loads((tmp_path / "zemosaic_config.json").read_text())
            assert cfg["zegrid_photometric_strategy"] == "legacy", token
            assert cfg["zegrid_relative_photometry"] is False, token
    finally:
        window.close()


def test_filter_action_runs_filter_once_no_second_prompt(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    _configure_zegrid_start(window, tmp_path)

    captured: dict = {}

    def _fake_begin(args, kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(window, "_begin_async_worker_start", _fake_begin)
    _force_legacy_graceful(window, monkeypatch)

    ask_calls: list = []
    filter_calls: list = []

    def _fake_ask(offer_filter):
        ask_calls.append(offer_filter)
        return ("filter", "large_mosaic")

    def _fake_launch_filter():
        filter_calls.append(True)
        return True

    monkeypatch.setattr(window, "_ask_zegrid_launch_dialog", _fake_ask)
    monkeypatch.setattr(window, "_launch_filter_dialog", _fake_launch_filter)

    try:
        window._start_processing(
            skip_filter_prompt=False, predecided_skip_filter_ui=None
        )
        assert ask_calls == [True], "no second offer_filter=False prompt"
        assert filter_calls == [True], "_launch_filter_dialog called exactly once"
        assert captured["kwargs"]["zegrid_photometric_strategy"] == "hybrid_two_pass"
        assert captured["kwargs"]["zegrid_relative_photometry"] is False
    finally:
        window.close()


def test_on_filter_clicked_prompts_offer_filter_false(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    _configure_zegrid_start(window, tmp_path)

    captured: dict = {}

    def _fake_begin(args, kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(window, "_begin_async_worker_start", _fake_begin)
    _force_legacy_graceful(window, monkeypatch)

    ask_calls: list = []

    def _fake_ask(offer_filter):
        ask_calls.append(offer_filter)
        return ("start", "multi_instrument")

    monkeypatch.setattr(window, "_ask_zegrid_launch_dialog", _fake_ask)
    monkeypatch.setattr(window, "_launch_filter_dialog", lambda: True)

    try:
        window._on_filter_clicked()
        assert ask_calls == [False], "Filter button prompts with offer_filter=False"
        assert captured["kwargs"]["zegrid_photometric_strategy"] == "legacy"
        assert captured["kwargs"]["zegrid_relative_photometry"] is True
    finally:
        window.close()


def test_on_filter_clicked_fresh_durable_auto_still_prompts_profile(tmp_path, monkeypatch):
    """REWORK-1: a FRESH durable run on an empty store (mode=="auto", run_id None)
    must still prompt for the Assembly profile when started via the Filter button.
    The post-filter prompt is skipped ONLY for an explicit checkpoint resume
    (run_id is not None), not merely because mode == "auto"."""
    window, _app = _new_window(tmp_path, monkeypatch)
    _configure_zegrid_start(window, tmp_path)

    captured: dict = {}

    def _fake_begin(args, kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(window, "_begin_async_worker_start", _fake_begin)
    monkeypatch.setattr(
        window,
        "_resolve_stop_capability",
        lambda: window.STOP_CAPABILITY_ZEGRID_DURABLE,
    )

    def _fake_prepare():
        # fresh durable run: mode == "auto" but NO specific checkpoint run_id
        window._pending_zegrid_resume = {
            "mode": "auto",
            "run_id": None,
            "store_dir": str(tmp_path / "store"),
        }
        return True

    monkeypatch.setattr(window, "_prepare_zegrid_resume_for_start", _fake_prepare)

    ask_calls: list = []

    def _fake_ask(offer_filter):
        ask_calls.append(offer_filter)
        return ("start", "large_mosaic_multi")

    monkeypatch.setattr(window, "_ask_zegrid_launch_dialog", _fake_ask)
    monkeypatch.setattr(window, "_launch_filter_dialog", lambda: True)

    try:
        window._on_filter_clicked()
        assert ask_calls == [False], "fresh durable auto run must still prompt"
        assert captured["kwargs"]["zegrid_photometric_strategy"] == "hybrid_two_pass"
        assert captured["kwargs"]["zegrid_relative_photometry"] is True
    finally:
        window.close()


def test_durable_resume_restores_frozen_profile(tmp_path, monkeypatch):
    window, _app = _new_window(tmp_path, monkeypatch)
    out = _configure_zegrid_start(window, tmp_path)

    discovery_root = tmp_path / "store"
    run_dir = discovery_root / "run123"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "science_contract": {
                    "science": {
                        "params": {
                            "photometric_strategy": "hybrid_two_pass",
                            "relative_photometry": {
                                "factors": {"a": [1.0, 1.0, 1.0]},
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    captured: dict = {}

    def _fake_begin(args, kwargs):
        captured["kwargs"] = kwargs

    monkeypatch.setattr(window, "_begin_async_worker_start", _fake_begin)
    monkeypatch.setattr(
        window,
        "_resolve_stop_capability",
        lambda: window.STOP_CAPABILITY_ZEGRID_DURABLE,
    )

    def _fake_prepare():
        window._pending_zegrid_resume = {
            "mode": "auto",
            "run_id": "run123",
            "store_dir": str(discovery_root),
        }
        window._restore_frozen_zegrid_launch_profile(str(discovery_root), "run123")
        return True

    monkeypatch.setattr(window, "_prepare_zegrid_resume_for_start", _fake_prepare)

    ask_calls: list = []

    def _fake_ask(offer_filter):
        ask_calls.append(offer_filter)
        return ("start", "standard")  # dialog left on Standard

    monkeypatch.setattr(window, "_ask_zegrid_launch_dialog", _fake_ask)

    try:
        window._start_processing(
            skip_filter_prompt=False, predecided_skip_filter_ui=None
        )
        kwargs = captured["kwargs"]
        assert kwargs["zegrid_photometric_strategy"] == "hybrid_two_pass"
        assert kwargs["zegrid_relative_photometry"] is True
        # the resume path never re-prompts the launch dialog with offer_filter=False
        assert ask_calls == [True]
    finally:
        window.close()
