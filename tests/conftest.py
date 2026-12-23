"""Pytest bootstrap for the compact product core.

The historical suite is archived under ``archives/tests/`` and is never read,
extracted, imported, or collected by pytest, CI, startup, or packaging. Only
``tests/core/`` is the default test path.

Also hosts the two autouse isolation guards that the historical suite used:

* ETA history is forced into pytest temp storage, never the user's HOME file.
* The module-level ZeGrid storage profile is restored after each test.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Stable headless Qt for the GUI/worker launch checks (CI also sets this).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from zemosaic import eta_service as zeta  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _isolate_eta_history(tmp_path_factory):
    """Force EVERY test's ETA history into pytest temp storage.

    Sets the documented override seam (``ZEMOSAIC_ETA_HISTORY_PATH``) before any
    test runs, so a real product run under pytest never appends to the user's
    ``~/.zemosaic_eta_history.json``. It never mutates ``HOME`` and never
    disables history: production paths are untouched when pytest is not running.
    """
    target = tmp_path_factory.mktemp("eta_history") / ".zemosaic_eta_history.json"
    previous = os.environ.get(zeta.ETA_HISTORY_ENV_VAR)
    os.environ[zeta.ETA_HISTORY_ENV_VAR] = str(target)
    try:
        yield target
    finally:
        if previous is None:
            os.environ.pop(zeta.ETA_HISTORY_ENV_VAR, None)
        else:
            os.environ[zeta.ETA_HISTORY_ENV_VAR] = previous


@pytest.fixture(autouse=True)
def _isolate_zegrid_storage_profile():
    """Undo cross-test leakage of the module-level storage profile."""
    try:
        from zemosaic import zemosaic_zegrid_mode as _zz
    except Exception:  # pragma: no cover - import-time platform guards
        yield
        return
    saved = getattr(_zz, "_STACK_STORAGE_PROFILE", None)
    try:
        yield
    finally:
        if saved is not None:
            _zz._STACK_STORAGE_PROFILE = saved
        if hasattr(_zz, "_arm_relative_photometry_factors"):
            _zz._arm_relative_photometry_factors(None)
