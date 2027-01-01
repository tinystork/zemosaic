"""
╔═══════════════════════════════════════════════════════════════════════════════════╗
║ ZeMosaic / ZeSeestarStacker Project                                               ║
║                                                                                   ║
║ Auteur  : Tinystork, seigneur des couteaux à beurre (aka Tristan Nauleau)         ║
║ Partenaire : J.A.R.V.I.S. (/ˈdʒɑːrvɪs/) — Just a Rather Very Intelligent System   ║
║              (aka ChatGPT, Grand Maître du ciselage de code)                      ║
║                                                                                   ║
║ Licence : GNU General Public License v3.0 (GPL-3.0)                               ║
║                                                                                   ║
║ Description :                                                                     ║
║   Ce programme a été forgé à la lueur des pixels et de la caféine,                ║
║   dans le but noble de transformer des nuages de photons en art                   ║
║   astronomique. Si vous l’utilisez, pensez à dire “merci”,                        ║
║   à lever les yeux vers le ciel, ou à citer Tinystork et J.A.R.V.I.S.             ║
║   (le karma des développeurs en dépend).                                          ║
║                                                                                   ║
║ Avertissement :                                                                   ║
║   Aucune IA ni aucun couteau à beurre n’a été blessé durant le                    ║
║   développement de ce code.                                                       ║
╚═══════════════════════════════════════════════════════════════════════════════════╝


╔═══════════════════════════════════════════════════════════════════════════════════╗
║ ZeMosaic / ZeSeestarStacker Project                                               ║
║                                                                                   ║
║ Author  : Tinystork, Lord of the Butter Knives (aka Tristan Nauleau)              ║
║ Partner : J.A.R.V.I.S. (/ˈdʒɑːrvɪs/) — Just a Rather Very Intelligent System      ║
║           (aka ChatGPT, Grand Master of Code Chiseling)                           ║
║                                                                                   ║
║ License : GNU General Public License v3.0 (GPL-3.0)                               ║
║                                                                                   ║
║ Description:                                                                      ║
║   This program was forged under the sacred light of pixels and                    ║
║   caffeine, with the noble intent of turning clouds of photons into               ║
║   astronomical art. If you use it, please consider saying “thanks,”               ║
║   gazing at the stars, or crediting Tinystork and J.A.R.V.I.S. —                  ║
║   developer karma depends on it.                                                  ║
║                                                                                   ║
║ Disclaimer:                                                                       ║
║   No AIs or butter knives were harmed in the making of this code.                 ║
╚═══════════════════════════════════════════════════════════════════════════════════╝


PySide6-based ZeMosaic main window.

The Qt interface is optional and can be launched from the regular
``run_zemosaic.py`` entry point by either setting the environment
variable ``ZEMOSAIC_GUI_BACKEND=qt`` or by passing the ``--qt-gui``
command-line flag. When neither of those are supplied the application
falls back to the classic Tk interface, ensuring existing workflows
continue to operate without PySide6. Passing ``--tk-gui`` explicitly
selects the Tk interface even if the environment variable requests Qt.
"""
from __future__ import annotations

import base64
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import shutil
import subprocess
import signal
import sys
import tempfile
import sysconfig
import multiprocessing
import queue
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, MutableMapping, Optional, Sequence, Tuple

from ._resources import resource_path_optional
from . import progress_contract as zprogress
from . import eta_service as zeta
from . import zegrid_weighted_progress as zpw
from .zegrid_halo import ZEGRID_HALO_DEFAULT_PX
from .zegrid_halo import (
    ZEGRID_HALO_ALLOWED_PX,
    ZeGridHaloError,
    resolve_halo_user_selected,
    resolve_zegrid_halo_px,
)
from .core.zegrid import scheduler as zsched
from .core.zegrid import deep_telemetry as zdeep

#: Exact recorder folder name the GUI must treat as its OWN diagnostic residue
#: (a stopped deep-telemetry run leaves ``deep-telemetry/attempt-*/...`` at the
#: output root). References the recorder's single source of truth; falls back to
#: the literal only if the module cannot be imported.
_ZEGRID_DEEP_TELEMETRY_DIRNAME = getattr(zdeep, "FOLDER_NAME", "deep-telemetry")

# ZM-ZEGRID-M6-QT-STOP-RESUME: spawn-safe cooperative stop endpoint plus the
# read-only resume discovery/inspection used to OFFER (never to bless) a
# durable candidate. The engine remains the authority for selection, identity,
# state, compatibility and locking.
try:  # pragma: no cover - import guard keeps a partial install usable
    from .core.zegrid import run_registry as zrunreg
    from .core.zegrid import run_resume as zresume
    from .core.zegrid import run_store as zrunstore
    from .core.zegrid import run_publication as zpublication
except Exception:  # pragma: no cover
    zrunreg = None
    zresume = None
    zrunstore = None
    zpublication = None

# ZM-ZEGRID-M6-QT-POLICY: the strict run-policy validator is the single
# authority for the six declared keys. Import it directly (not through the
# mutable ``zemosaic_config`` module attribute) so GUI tests that fake the
# config module still exercise the real validator.
try:  # pragma: no cover - import guard mirrors the optional config import
    from .zemosaic_config import ZEGRID_RUN_POLICY_KEYS as _ZEGRID_RUN_POLICY_KEYS
    from .zemosaic_config import validate_zegrid_run_policy as _validate_zegrid_run_policy
except Exception:  # pragma: no cover - defensive
    _validate_zegrid_run_policy = None
    _ZEGRID_RUN_POLICY_KEYS = (
        "zegrid_resource_recovery_enabled",
        "zegrid_resource_recovery_deadline_s",
        "zegrid_durable_store_budget_bytes",
        "zegrid_cell_gauge_mode",
        "zegrid_layout",
        "zegrid_sip_mode",
        "zegrid_gauge_memory_policy",
        "zegrid_stack_phase_profiling",
        "zegrid_gauge_counts_decoupling",
        # ZM-GPU-05-NATIVE-REDUCTIONS: declared run-policy key (fallback mirror
        # of ZEGRID_RUN_POLICY_KEYS, used only if the config import fails).
        "zegrid_gpu_native_reductions",
        # ZM-ZEGRID-MIXED-SCALES: declared run-policy key (same fallback
        # mirror contract as above, default OFF).
        "zegrid_relative_photometry",
        # ZM-550-M1: frozen photometric plan strategy (closed enum, default
        # "legacy"). Declared here too so the fallback tuple is complete.
        "zegrid_photometric_strategy",
    )

_ZEGRID_POLICY_VALID_DEFAULTS = {
    "zegrid_resource_recovery_enabled": False,
    "zegrid_resource_recovery_deadline_s": None,
    "zegrid_durable_store_budget_bytes": None,
    "zegrid_cell_gauge_mode": None,
    "zegrid_layout": None,
    "zegrid_sip_mode": "keep",
    # ZM-GAUGE-SWAP-G2b: closed enum, default RAM-only.
    "zegrid_gauge_memory_policy": "ram_only",
    # ZM-STACK-INSTRUMENTATION: boolean, historical default OFF. Missing here
    # made the strict-policy RECOVERY path fail on a sanitised ``None`` (a
    # pre-existing debt); declared so recovery is testable again.
    "zegrid_stack_phase_profiling": False,
    # ZM-GAUGE-COUNTS-DECOUPLING: default ON since beta 5.1.4, no GUI control.
    "zegrid_gauge_counts_decoupling": True,
    # ZM-GPU-PERCELL-PRODUCT: experimental, default OFF.
    "zegrid_gpu_percell_tiles": False,
    # ZM-GPU-05-NATIVE-REDUCTIONS: experimental, default OFF.
    "zegrid_gpu_native_reductions": False,
    # ZM-ZEGRID-MIXED-SCALES: experimental relative photometric normalization,
    # default OFF.
    "zegrid_relative_photometry": False,
    # ZM-550-M1: frozen photometric plan strategy (closed enum, default
    # "legacy"). The Assembly Profile is a per-launch choice that always
    # resets to Standard, so the persisted default is always "legacy".
    "zegrid_photometric_strategy": "legacy",
}

# ZM-550-GUI-LAUNCH-PROFILE: the four beginner-friendly Assembly profiles for
# the unified ZeGrid launch dialog. Each token maps to the exact frozen
# (strategy, relative_photometry) pair the engine must receive for this run.
# The launch dialog ALWAYS resets to index 0 ("standard") on every open; the
# chosen profile is a per-launch value, never persisted to disk.
_ZEGRID_LAUNCH_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "token": "standard",
        "strategy": "legacy",
        "relative_photometry": False,
        "label_key": "qt_zegrid_profile_standard_label",
        "label_fallback": (
            "Standard — Single target, same instrument (Fast — recommended)"
        ),
        "desc_key": "qt_zegrid_profile_standard_desc",
        "desc_fallback": (
            "Best for 90% of runs: a single target captured with the same "
            "setup. Fastest processing time."
        ),
    },
    {
        "token": "multi_instrument",
        "strategy": "legacy",
        "relative_photometry": True,
        "label_key": "qt_zegrid_profile_multi_label",
        "label_fallback": (
            "Multi-session / Multi-instrument — Same target (+10% time)"
        ),
        "desc_key": "qt_zegrid_profile_multi_desc",
        "desc_fallback": (
            "Harmonizes RGB scales across different cameras, filters, or "
            "software (e.g. raw frames + pre-processed images) on the same "
            "target. Requires at least 30 common stars per channel and 10% "
            "overlap."
        ),
    },
    {
        "token": "large_mosaic",
        "strategy": "hybrid_two_pass",
        "relative_photometry": False,
        "label_key": "qt_zegrid_profile_mosaic_label",
        "label_fallback": (
            "Large multi-panel mosaic — Same instrument (+50% time)"
        ),
        "desc_key": "qt_zegrid_profile_mosaic_desc",
        "desc_fallback": (
            "Two-pass global photometric solver for large multi-panel "
            "mosaics: preserves faint borders and prevents edge notches or "
            "seams between panels (~50% longer)."
        ),
    },
    {
        "token": "large_mosaic_multi",
        "strategy": "hybrid_two_pass",
        "relative_photometry": True,
        "label_key": "qt_zegrid_profile_mosaic_multi_label",
        "label_fallback": (
            "Complex large mosaic & multi-instrument (+60% time)"
        ),
        "desc_key": "qt_zegrid_profile_mosaic_multi_desc",
        "desc_fallback": (
            "Combines multi-instrument RGB calibration and the two-pass "
            "global mosaic solver for complex multi-sensor wide-field "
            "mosaics (~60% longer). Requires at least 30 common stars per "
            "channel and 10% overlap."
        ),
    },
)

# ZM-GAUGE-SWAP-G2b: the two policy tokens the checkbox maps to. The engine
# re-validates the closed enum, so the GUI never invents a third value.
_GAUGE_SWAP_POLICY_RAM_ONLY = "ram_only"
_GAUGE_SWAP_POLICY_BOUNDED_SWAP = "bounded_swap"


def _zegrid_gauge_swap_platform_supported() -> bool:
    """True only where the bounded gauge-swap credit exists (Linux).

    The engine's own §4.7 eligibility also requires Linux; this helper exists so
    the GUI can show the SAME rule as a visible, testable control state instead
    of letting a user tick a checkbox that can never take effect.
    """
    return sys.platform.startswith("linux")

logger = logging.getLogger(__name__)

try:  # pragma: no cover - optional dependency guard
    from .zemosaic_utils import get_app_base_dir  # type: ignore
    from .zemosaic_time_utils import ETACalculator, format_eta_hms
    from .core.path_helpers import safe_path_isdir
except Exception:  # pragma: no cover - fallback when utils missing
    def get_app_base_dir() -> Path:  # type: ignore
        return Path(__file__).resolve().parent

    def safe_path_isdir(pathish: str | os.PathLike | None, *, expanduser: bool = True) -> bool:
        """Fallback minimaliste pour éviter un crash si path_helpers n'est pas dispo."""
        if pathish is None:
            return False
        try:
            text = os.path.expanduser(str(pathish)) if expanduser else str(pathish)
            return os.path.isdir(text)
        except Exception:
            return False

CPU_HELPER_OVERRIDE_TTL = 5.0
#: Intra-cell activity older than this is shown as "no progress observed".
ZEGRID_ACTIVITY_STALE_S = 30.0

try:
    from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, QByteArray
    from PySide6.QtGui import (
        QBrush,
        QCloseEvent,
        QColor,
        QIcon,
        QPainter,
        QPalette,
        QPen,
        QResizeEvent,
        QShowEvent,
        QTextCharFormat,
        QTextCursor,
    )
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDoubleSpinBox,
        QFrame,
        QGraphicsScene,
        QGraphicsView,
        QFileDialog,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QInputDialog,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSpinBox,
        QTabWidget,
        QVBoxLayout,
        QWidget,
        QSizePolicy,
        QSplitter,
    )
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Unable to import PySide6 which is required for the ZeMosaic Qt interface. "
        "Install the optional dependency with `pip install PySide6`."
    ) from exc

SYSTEM_NAME = platform.system().lower()
IS_WINDOWS = SYSTEM_NAME == "windows"
FITS_EXTENSIONS = {".fit", ".fits"}


def _expand_to_path(value: Any) -> Optional[Path]:
    """Expand ``value`` to a ``Path`` relative to the user's home directory."""

    if value is None:
        return None
    if isinstance(value, Path):
        return value
    try:
        text_value = str(value).strip()
    except Exception:
        return None
    if not text_value:
        return None
    try:
        return Path(text_value).expanduser()
    except Exception:
        return None


from typing import Literal, Tuple

AnalysisBackend = Literal["none", "zeanalyser", "beforehand"]

# ZeAnalyser public launch contract (interop rules 2, 6, 19, 20): discovery goes
# exclusively through installed distribution metadata plus the declared
# gui_scripts entry point, and launch goes through the installed entry-point
# script or the documented ``python -m zeanalyser`` module entry point.
# ZeAnalyser is never imported, its checkout is never inspected and sys.path is
# never touched; ZeMosaic remains fully usable without ZeAnalyser.
ZEANALYSER_DISTRIBUTION = "ZeAnalyser"
ZEANALYSER_ENTRY_POINT_GROUP = "gui_scripts"
ZEANALYSER_ENTRY_POINT_NAME = "zeanalyser"
ZEANALYSER_MODULE = "zeanalyser"

_ZeAnalyserDiscoveryState = Literal["not_installed", "available", "unhealthy"]


def _discover_zeanalyser() -> Tuple[_ZeAnalyserDiscoveryState, Optional[str]]:
    """Lazily discover the installed ZeAnalyser distribution (public contract).

    Uses only standard-library package metadata: the ``ZeAnalyser``
    distribution must be installed and must declare the ``zeanalyser``
    ``gui_scripts`` entry point.  Never inspects sibling checkouts, never
    mutates ``sys.path`` and never imports ``zeanalyser`` (interop rule 19).

    Returns ``(state, diagnostic)`` where ``state`` distinguishes:

    - ``not_installed``: the distribution is absent;
    - ``available``: installed with the expected entry point;
    - ``unhealthy``: installed but broken (metadata unreadable, entry point
      missing).  Unhealthy is treated as unavailable with a diagnostic so the
      failure stays local to the analysis integration (interop rule 20).

    Never raises.
    """
    try:
        importlib.metadata.distribution(ZEANALYSER_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed", None
    except Exception as exc:  # pragma: no cover - defensive
        return (
            "unhealthy",
            "cannot inspect the ZeAnalyser installation metadata: "
            f"{type(exc).__name__}: {exc}",
        )

    try:
        matches = importlib.metadata.entry_points(
            group=ZEANALYSER_ENTRY_POINT_GROUP, name=ZEANALYSER_ENTRY_POINT_NAME
        )
    except Exception as exc:  # pragma: no cover - defensive
        return (
            "unhealthy",
            "cannot read installed entry points while checking ZeAnalyser: "
            f"{type(exc).__name__}: {exc}",
        )

    if matches:
        return "available", None

    return (
        "unhealthy",
        "the ZeAnalyser distribution is installed but does not declare the "
        f"{ZEANALYSER_ENTRY_POINT_NAME!r} {ZEANALYSER_ENTRY_POINT_GROUP!r} "
        "entry point (broken or too-old installation); reinstall ZeAnalyser.",
    )


def _resolve_zeanalyser_launch_command() -> List[str]:
    """Resolve the command that launches the installed ZeAnalyser GUI.

    Resolution order, always inside the same Python environment as ZeMosaic:

    1. the current environment's entry-point script
       (``sysconfig.get_path("scripts")/<zeanalyser[.exe]>``) when that file
       exists and is executable;
    2. otherwise ``[sys.executable, "-m", "zeanalyser"]`` (the stable,
       documented ``python -m zeanalyser`` module entry point).

    ``shutil.which`` is deliberately not used alone (it could pick up an
    unrelated checkout binary from ``PATH``) and no working directory is
    assumed: the installed ZeAnalyser must not depend on the launch CWD
    (interop rule 18).
    """
    try:
        scripts_dir = sysconfig.get_path("scripts")
    except Exception:  # pragma: no cover - defensive
        scripts_dir = None

    if scripts_dir:
        script_name = "zeanalyser.exe" if IS_WINDOWS else "zeanalyser"
        candidate = Path(scripts_dir) / script_name
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return [str(candidate)]
        except OSError:  # pragma: no cover - defensive
            pass

    return [sys.executable, "-m", ZEANALYSER_MODULE]


def _detect_analysis_backend() -> Tuple[AnalysisBackend, Optional[Path], Optional[str]]:
    """
    Detect the available analysis backend.

    - ZeAnalyser: discovered lazily through the *installed* distribution and
      its public ``zeanalyser`` gui_scripts entry point (interop rule 19).
      No sibling checkout, no sys.path, no private import.  An installed but
      broken ZeAnalyser is treated as unavailable and reported through the
      returned diagnostic (interop rule 20).
    - Beforehand (ZeSeestarStacker): legacy sibling-folder detection, kept
      exactly as-is (deferred M1-3B scope).
    - Otherwise: "none".

    Returns ``(backend, root, diagnostic)`` where ``root`` is only meaningful
    for the "beforehand" backend and ``diagnostic`` explains why an installed
    ZeAnalyser was reported unavailable (or is None).
    """
    state, diagnostic = _discover_zeanalyser()
    if state == "available":
        return "zeanalyser", None, None

    # ZeAnalyser absent or broken: fall through to the legacy Beforehand
    # detection (an alternative backend is preserved, interop rule 6).  An
    # unhealthy installation keeps its diagnostic even when Beforehand wins.
    try:
        base_dir = get_app_base_dir()
    except Exception:
        return "none", None, diagnostic

    toolbox_root = base_dir.parent
    beforehand_dir = toolbox_root / "seestar" / "beforehand"

    if safe_path_isdir(beforehand_dir):
        return "beforehand", beforehand_dir, diagnostic

    return "none", None, diagnostic

if IS_WINDOWS:
    try:  # pragma: no cover - optional dependency for GPU detection
        import wmi  # type: ignore
    except ImportError:  # pragma: no cover - wmi unavailable on non-Windows
        wmi = None  # type: ignore[assignment]
else:
    wmi = None  # type: ignore[assignment]

CUPY_AVAILABLE = importlib.util.find_spec("cupy") is not None

if importlib.util.find_spec("zemosaic.zemosaic_config") is not None:
    from . import zemosaic_config  # type: ignore
else:  # pragma: no cover - optional dependency guard
    zemosaic_config = None  # type: ignore[assignment]

if importlib.util.find_spec("zemosaic.solver_settings") is not None:
    from .solver_settings import SolverSettings  # type: ignore
else:  # pragma: no cover - optional dependency guard
    SolverSettings = None  # type: ignore[assignment]

if importlib.util.find_spec("zemosaic.zemosaic_worker") is not None:
    from .zemosaic_worker import run_hierarchical_mosaic_process  # type: ignore
else:  # pragma: no cover - optional dependency guard
    run_hierarchical_mosaic_process = None  # type: ignore[assignment]

if importlib.util.find_spec("zemosaic.locales.zemosaic_localization") is not None:
    from .locales.zemosaic_localization import ZeMosaicLocalization  # type: ignore
else:  # pragma: no cover - optional dependency guard
    ZeMosaicLocalization = None  # type: ignore[assignment]

if importlib.util.find_spec("zemosaic.zemosaic_astrometry") is not None:
    from .zemosaic_astrometry import (  # type: ignore
        compute_astap_recommended_max_instances,
        set_astap_max_concurrent_instances,
    )
else:  # pragma: no cover - optional dependency guard
    compute_astap_recommended_max_instances = None  # type: ignore[assignment]
    set_astap_max_concurrent_instances = None  # type: ignore[assignment]


# Phase 4.5 / super-tiles configuration UI is intentionally hidden for this release.
# The worker-side implementation and overlays remain available, but users must not
# be able to toggle Phase 4.5 from the Qt main window.
ENABLE_PHASE45_UI = False

QT_MAIN_WINDOW_GEOMETRY_KEY = "qt_main_window_geometry"
QT_MAIN_COLUMNS_STATE_KEY = "qt_main_columns_state"
QT_MAIN_LEFT_STATE_KEY = "qt_main_left_state"

LANGUAGE_OPTION_DEFINITIONS = [
    ("en", "language_name_en", "English (EN)"),
    ("fr", "language_name_fr", "Français (FR)"),
    ("es", "language_name_es", "Español (ES)"),
    ("pl", "language_name_pl", "Polski (PL)"),
    ("de", "language_name_de", "Deutsch (DE)"),
    ("nl", "language_name_nl", "Nederlands (NL)"),
    ("is", "language_name_is", "Íslenska (IS)"),
]


def _load_zemosaic_qicon() -> QIcon | None:
    """Return a QIcon for ZeMosaic using the best available icon file."""
    icon_names = (
        "zemosaic.ico",
        "zemosaic_64x64.png",
        "zemosaic_icon.png",
        "zemosaic.png",
    )

    # 1. Bundled package resource (install-safe).
    for name in icon_names:
        try:
            path = resource_path_optional("icon", name)
            if path is None:
                continue
            if not path.is_file():
                continue
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
        except Exception:
            continue

    # 2. Legacy checkout layout (get_app_base_dir / "icon").
    try:
        icon_dir = get_app_base_dir() / "icon"
    except Exception:
        icon_dir = None
    if icon_dir is not None:
        for name in icon_names:
            path = icon_dir / name
            try:
                if not path.is_file():
                    continue
                icon = QIcon(str(path))
                if not icon.isNull():
                    return icon
            except Exception:
                continue

    print("[QtMain] Aucune icône ZeMosaic trouvée.")
    return None


def _coerce_gpu_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        if not normalized:
            return default
    if value is None:
        return default
    return bool(value)


def _ensure_legacy_gpu_defaults_on_config_module() -> None:
    if zemosaic_config is None:
        return
    defaults = getattr(zemosaic_config, "DEFAULT_CONFIG", None)
    if not isinstance(defaults, dict):
        return

    defaults["use_gpu_phase5"] = _coerce_gpu_bool(defaults.get("use_gpu_phase5"), False)
    canonical = defaults["use_gpu_phase5"]
    for key in ("use_gpu_grid", "stack_use_gpu", "use_gpu_stack"):
        defaults[key] = _coerce_gpu_bool(defaults.get(key, canonical), canonical)


_ensure_legacy_gpu_defaults_on_config_module()


class _FallbackLocalizer:
    """Very small localization shim when the real helper is unavailable."""

    def __init__(self, language_code: str = "en") -> None:
        self.language_code = language_code

    def get(self, key: str, default_text: str | None = None, **_: Any) -> str:
        return default_text if default_text is not None else key

    def set_language(self, language_code: str) -> None:
        self.language_code = language_code


class _ListenerCycleEnvelope:
    """Source-stamped payload emitted by one listener/controller cycle.

    The cycle id is captured when the listener is created and travels with the
    queued Qt signal, so delayed delivery can never be mistaken for an event of
    the currently active run.
    """

    __slots__ = ("cycle_id", "payload")

    def __init__(self, cycle_id: int, payload: object) -> None:
        self.cycle_id = cycle_id
        self.payload = payload


class _WorkerQueueListener(QObject):
    """Background queue listener that runs inside a dedicated ``QThread``."""

    payload_received = Signal(object)
    finished = Signal()

    def __init__(
        self,
        queue_obj: multiprocessing.Queue,
        process_alive_checker,
        parent: QObject | None = None,
        *,
        cycle_id: int | None = None,
    ) -> None:
        super().__init__(parent)
        self._queue = queue_obj
        self._process_alive_checker = process_alive_checker
        self._stop_requested = False
        self._cycle_id = cycle_id

    def request_stop(self) -> None:
        self._stop_requested = True

    def _emit_payload(self, payload: object) -> None:
        if self._cycle_id is None:
            self.payload_received.emit(payload)
        else:
            self.payload_received.emit(
                _ListenerCycleEnvelope(self._cycle_id, payload)
            )

    def _drain_remaining(self) -> None:
        while not self._stop_requested:
            try:
                payload = self._queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            else:
                self._emit_payload(payload)

    def run(self) -> None:
        try:
            while not self._stop_requested:
                try:
                    payload = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if not self._process_alive_checker():
                        self._drain_remaining()
                        break
                    continue
                except Exception:
                    break
                self._emit_payload(payload)
        finally:
            self.finished.emit()


def _snapshot_process_descendants(pid: int | None) -> list[Any]:
    """Best-effort recursive snapshot of ``pid``'s child processes (fail-open)."""
    if pid is None:
        return []
    try:
        pid_int = int(pid)
    except Exception:
        return []
    if pid_int <= 0:
        return []
    try:
        import psutil

        return list(psutil.Process(pid_int).children(recursive=True))
    except Exception:
        return []


def _terminate_process_tree(
    pid: int | None,
    *,
    wait_s: float = 0.5,
    descendants: Sequence[Any] | None = None,
) -> None:
    """REWORK-9: best-effort bounded cleanup of ``pid``'s descendant tree.

    Accepts a pre-captured ``descendants`` snapshot (essential on Windows where
    ``TerminateProcess`` hides children immediately) merged with any remaining
    recursive children of ``pid``. Terminates, waits up to ``wait_s`` via
    ``psutil.wait_procs``, then kills survivors. Never raises.
    """
    try:
        import psutil
    except Exception:
        return
    combined: list[Any] = []
    seen_pids: set[int] = set()
    try:
        self_pid = int(pid) if pid is not None else None
    except Exception:
        self_pid = None
    for candidate in list(descendants or ()) + _snapshot_process_descendants(pid):
        try:
            cpid = int(candidate.pid)
        except Exception:
            continue
        if (self_pid is not None and cpid == self_pid) or cpid in seen_pids:
            continue
        seen_pids.add(cpid)
        combined.append(candidate)
    if not combined:
        return
    for child in combined:
        try:
            if child.is_running():
                child.terminate()
        except Exception:
            pass
    try:
        _gone, alive = psutil.wait_procs(
            combined, timeout=max(0.0, float(wait_s))
        )
    except Exception:
        alive = list(combined)
    for child in alive:
        try:
            if child.is_running():
                child.kill()
        except Exception:
            pass
    if alive:
        try:
            psutil.wait_procs(alive, timeout=0.5)
        except Exception:
            pass


class ZeMosaicQtWorker(QObject):
    """Manage the background ZeMosaic worker process using a queue listener thread."""

    log_message_emitted = Signal(str, object, dict)
    progress_changed = Signal(float)
    stage_progress = Signal(str, int, int)
    # Optional additive form carrying a run identity (ignored by legacy paths).
    stage_progress_meta = Signal(str, int, int, str)
    phase_changed = Signal(str, dict)
    gpu_helper_event = Signal(str, dict)
    stats_updated = Signal(dict)
    zegrid_activity = Signal(dict)
    zegrid_progress_fact = Signal(dict)
    phase45_event = Signal(str, dict, str)
    eta_updated = Signal(str)
    chrono_control = Signal(str)
    raw_file_count_updated = Signal(int, int)
    master_tile_count_updated = Signal(int, int)
    cluster_override = Signal(dict)
    finished = Signal(bool, str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._queue: multiprocessing.Queue | None = None
        self._process: multiprocessing.Process | None = None
        self._listener_thread: QThread | None = None
        self._listener: _WorkerQueueListener | None = None
        self._listener_cycle_seq: int = 0
        self._active_listener_cycle: int | None = None
        self._stop_requested = False
        self._had_error = False
        self._last_error: str = ""
        self._finished_emitted = False
        self._cancelled = False
        self._sds_stage_total = 0
        self._worker_output_dir: str | None = None
        self._process_done_seen = False
        # ZM-ZEGRID-M6-QT-STOP-RESUME: cooperative stop endpoint shared with the
        # spawned worker (same mp context as its queue/process). It is created
        # before ``Process.start`` so a stop request during a pending spawn is
        # still delivered to the worker.
        self._stop_channel: Any | None = None
        self._stop_requested_at: float | None = None
        # REWORK-2: the LAST observed cooperative snapshot, retained across the
        # fast worker-exit/listener-finalisation race so the GUI never loses an
        # acknowledgement that arrived just before PROCESS_DONE.
        self._last_stop_snapshot: dict | None = None
        self._active_step = "idle"

    # ------------------------------------------------------------------
    # Lifecycle management
    # ------------------------------------------------------------------
    def is_running(self) -> bool:
        return bool(self._process and self._process.is_alive())

    def start(
        self,
        worker_args: Sequence[Any],
        worker_kwargs: Dict[str, Any],
    ) -> bool:
        spawn_result = self.spawn_worker_process(worker_args, worker_kwargs)
        if spawn_result is None:
            return False
        queue_obj, process = spawn_result
        self.finalize_spawn(queue_obj, process)
        return True

    def spawn_worker_process(
        self,
        worker_args: Sequence[Any],
        worker_kwargs: Dict[str, Any],
    ) -> tuple[multiprocessing.Queue, multiprocessing.Process] | None:
        if run_hierarchical_mosaic_process is None:
            raise RuntimeError("Worker backend is unavailable")
        if self.is_running():
            return None

        try:
            out_dir = worker_kwargs.get("output_dir") or worker_kwargs.get("output_folder")
            self._worker_output_dir = str(out_dir) if out_dir else None
        except Exception:
            self._worker_output_dir = None

        queue_obj: multiprocessing.Queue | None = None
        process: multiprocessing.Process | None = None
        try:
            # On POSIX, prefer "spawn" so the worker does not inherit a live
            # CUDA/CuPy state from the Qt process after GPU probing.
            mp_ctx: Any = multiprocessing
            if platform.system().lower() != "windows":
                try:
                    mp_ctx = multiprocessing.get_context("spawn")
                except Exception:
                    mp_ctx = multiprocessing

            queue_obj = mp_ctx.Queue()
            # ZM-ZEGRID-M6-QT-STOP-RESUME: the cooperative stop endpoint MUST be
            # created with the SAME spawn context as the queue/process; a
            # thread-local CooperativeStopChannel cannot cross this boundary.
            stop_channel = None
            try:
                stop_channel = zrunreg.SpawnStopChannel.create(mp_ctx)
            except Exception:
                stop_channel = None
            self._stop_channel = stop_channel
            self._stop_requested_at = None
            effective_kwargs = dict(worker_kwargs)
            if stop_channel is not None:
                effective_kwargs["zegrid_stop_channel"] = stop_channel
            else:  # never leave a stale channel/kwarg behind
                effective_kwargs.pop("zegrid_stop_channel", None)
            # ZM-ZEGRID-R16: NON-DAEMON worker so the ZeGrid engine may spawn a
            # real PROCESS pool (a daemonic process may not create children).
            # "Dies with the GUI" is restored by a parent watchdog inside the
            # worker (zemosaic_process_guard), NOT by the daemon flag.
            process = mp_ctx.Process(
                target=run_hierarchical_mosaic_process,
                args=(queue_obj, *worker_args),
                kwargs=effective_kwargs,
                daemon=False,
                name="ZeMosaicWorkerProcessQt",
            )
            process.start()
        except Exception as exc:
            if process is not None and process.is_alive():
                try:
                    process.terminate()
                except Exception:
                    pass
            if queue_obj is not None:
                try:
                    queue_obj.close()
                except Exception:
                    pass
            self._stop_channel = None
            self._stop_requested_at = None
            raise RuntimeError(str(exc)) from exc
        return queue_obj, process

    # ------------------------------------------------------------------
    # Cooperative stop-and-save (ZM-ZEGRID-M6-QT-STOP-RESUME)
    # ------------------------------------------------------------------
    def request_cooperative_stop(self, reason: str = "stop and save requested") -> str:
        """Ask the worker to stop at its next SAFE boundary. Never terminates.

        Returns one of ``requested`` (first request), ``already_requested`` or
        ``unavailable`` (no channel / not running). A request is NOT a save: the
        caller must wait for the engine's acknowledgement.
        """
        channel = self._stop_channel
        if channel is None or not self.is_running():
            return "unavailable"
        try:
            first = bool(channel.request(str(reason)))
        except Exception:
            return "unavailable"
        if first:
            self._stop_requested_at = time.monotonic()
        return "requested" if first else "already_requested"

    def cooperative_stop_snapshot(self) -> dict | None:
        channel = self._stop_channel
        if channel is not None:
            try:
                snap = channel.snapshot()
            except Exception:
                snap = None
            if snap is not None:
                self._last_stop_snapshot = dict(snap)
                return snap
        # Channel already released (fast exit): return the retained snapshot.
        return None if self._last_stop_snapshot is None else dict(self._last_stop_snapshot)

    def wait_for_exit(self, timeout: float) -> bool:
        """Wait for the worker process to exit. Never terminates it."""
        proc = self._process
        if proc is None:
            return True
        try:
            proc.join(timeout=max(0.0, float(timeout)))
            return not proc.is_alive()
        except Exception:
            return False

    def finalize_spawn(
        self,
        queue_obj: multiprocessing.Queue,
        process: multiprocessing.Process,
    ) -> None:
        self._queue = queue_obj
        self._process = process
        self._stop_requested = False
        self._had_error = False
        self._last_error = ""
        self._finished_emitted = False
        self._cancelled = False
        self._sds_stage_total = 0
        self._process_done_seen = False
        # A new spawn starts with no retained acknowledgement.
        self._last_stop_snapshot = None

        listener_thread = QThread()
        cycle_id = self.begin_listener_cycle()
        listener = _WorkerQueueListener(
            queue_obj,
            lambda: bool(self._process and self._process.is_alive()),
            cycle_id=cycle_id,
        )
        listener.moveToThread(listener_thread)
        listener.payload_received.connect(self._handle_payload)  # type: ignore[arg-type]
        listener.finished.connect(self._on_listener_finished)  # type: ignore[arg-type]
        listener_thread.started.connect(listener.run)  # type: ignore[arg-type]

        try:
            listener_thread.start()
        except Exception as exc:
            try:
                listener_thread.quit()
                listener_thread.wait(200)
            except Exception:
                pass
            listener.deleteLater()
            if self._process and self._process.is_alive():
                try:
                    self._process.terminate()
                    self._process.join(timeout=0.5)
                except Exception:
                    pass
            if self._queue is not None:
                try:
                    self._queue.close()
                except Exception:
                    pass
            self._queue = None
            self._process = None
            raise RuntimeError(str(exc)) from exc

        self._listener_thread = listener_thread
        self._listener = listener

    @property
    def active_listener_cycle(self) -> int | None:
        return self._active_listener_cycle

    def begin_listener_cycle(self) -> int:
        """Establish a new listener/controller cycle id for one worker spawn."""
        self._listener_cycle_seq += 1
        self._active_listener_cycle = self._listener_cycle_seq
        return self._active_listener_cycle

    def stop(self, *, graceful: bool = False, wait_timeout: float = 4.0) -> None:
        self._stop_requested = True
        if self._listener is not None:
            try:
                self._listener.request_stop()
            except Exception:
                pass
        proc = self._process
        if proc and proc.is_alive():
            try:
                raw_pid = getattr(proc, "pid", None)
                pid = int(raw_pid) if raw_pid else None
            except Exception:
                pid = None
            try:
                if graceful:
                    # On Windows SIGTERM == TerminateProcess, so snapshot
                    # descendants BEFORE signalling the parent.
                    win_descendants = (
                        _snapshot_process_descendants(pid)
                        if (pid is not None and os.name == "nt")
                        else []
                    )
                    try:
                        if pid is not None:
                            os.kill(pid, signal.SIGTERM)
                        else:
                            proc.terminate()
                    except Exception:
                        proc.terminate()
                    proc.join(timeout=max(0.5, float(wait_timeout)))
                    if proc.is_alive():
                        descendants = _snapshot_process_descendants(pid)
                        if win_descendants:
                            descendants = win_descendants + descendants
                        proc.terminate()
                        proc.join(timeout=0.5)
                        if proc.is_alive():
                            try:
                                proc.kill()
                                proc.join(timeout=0.5)
                            except Exception:
                                pass
                        if pid is not None:
                            _terminate_process_tree(
                                pid, wait_s=0.5, descendants=descendants
                            )
                    elif os.name == "nt" and pid is not None and win_descendants:
                        _terminate_process_tree(
                            pid, wait_s=0.5, descendants=win_descendants
                        )
                else:
                    descendants = _snapshot_process_descendants(pid)
                    proc.terminate()
                    proc.join(timeout=0.5)
                    if proc.is_alive():
                        try:
                            proc.kill()
                            proc.join(timeout=0.5)
                        except Exception:
                            pass
                    if pid is not None:
                        _terminate_process_tree(
                            pid, wait_s=0.5, descendants=descendants
                        )
            except Exception:
                pass
        # Finalization happens once the listener thread finishes and emits its signal.
        if self._listener_thread is None:
            self._finalize(success=False, message="qt_log_processing_cancelled")

    # ------------------------------------------------------------------
    # Queue processing
    # ------------------------------------------------------------------
    def _handle_payload(self, payload: object) -> None:
        source_cycle = None
        if isinstance(payload, _ListenerCycleEnvelope):
            source_cycle = payload.cycle_id
            payload = payload.payload
        active_cycle = self._active_listener_cycle
        if active_cycle is not None:
            if source_cycle is None or source_cycle != active_cycle:
                return
        elif source_cycle is not None:
            return
        try:
            msg_key, prog, lvl, kwargs = payload  # type: ignore[misc]
        except Exception:
            return
        kwargs = kwargs or {}
        if isinstance(msg_key, str) and msg_key == "log_key_processing_cancelled":
            self._cancelled = True

        if msg_key == "STAGE_PROGRESS":
            stage_name = str(prog)
            try:
                current_val = int(lvl)
            except Exception:
                current_val = 0
            try:
                total_val = int(kwargs.get("total", 0))
            except Exception:
                total_val = 0
            # ZM-PROGRESS-CONTRACT-R29: route the structured stage event ONCE to
            # the stage aggregator. Do NOT emit a raw local percent via
            # progress_changed here — a phase reaching 100% locally must never
            # drive the GLOBAL progress bar to 100%. The non-stage legacy numeric
            # progress path (message_key + progress_value) is preserved unchanged.
            phase_payload = {"current": current_val, "total": total_val}
            run_id = kwargs.get("run_id")
            if run_id is not None and str(run_id):
                phase_payload["run_id"] = str(run_id)
                self.phase_changed.emit(stage_name, phase_payload)
                self.stage_progress_meta.emit(
                    stage_name, current_val, total_val, str(run_id)
                )
            else:
                self.phase_changed.emit(stage_name, phase_payload)
                self.stage_progress.emit(stage_name, current_val, total_val)
            return

        if isinstance(msg_key, str) and msg_key.startswith("PHASE_UPDATE:"):
            phase_id = msg_key.split(":", 1)[1].strip() if ":" in msg_key else ""
            self.phase_changed.emit("PHASE_UPDATE", {"phase_id": phase_id})
            return

        if msg_key == "PROCESS_ERROR":
            error_text = str(kwargs.get("error") or prog or "")
            self._had_error = True
            self._last_error = error_text or "qt_worker_error_generic"
            level = str(lvl or "ERROR")
            payload: Dict[str, Any] = {}
            if isinstance(kwargs, dict):
                payload.update(kwargs)
            if error_text and "error" not in payload:
                payload["error"] = error_text
            # For Qt, treat PROCESS_ERROR as a raw error string for display,
            # while still exposing the structured payload for logs or tooling.
            message_key_or_raw: Any = error_text or "qt_worker_error_generic"
            self.log_message_emitted.emit(level, message_key_or_raw, payload)
            return

        if msg_key == "PROCESS_DONE":
            # Process will terminate shortly; finalization occurs in the listener finished handler.
            self._process_done_seen = True
            return

        # High-priority control and counter messages mirrored from Tk GUI.
        if isinstance(msg_key, str):
            if msg_key == "p4_global_coadd_progress":
                self._handle_sds_phase_progress(kwargs)
            elif msg_key == "p4_global_coadd_finished":
                self._handle_sds_phase_finish(kwargs)
            if msg_key.startswith("ETA_UPDATE:"):
                eta_str = msg_key.split(":", 1)[1].strip() if ":" in msg_key else ""
                self.eta_updated.emit(eta_str)
                return
            if msg_key == "CHRONO_START_REQUEST":
                self.chrono_control.emit("start")
                return
            if msg_key == "CHRONO_STOP_REQUEST":
                self.chrono_control.emit("stop")
                return
            if msg_key.startswith("RAW_FILE_COUNT_UPDATE:"):
                counts = msg_key.split(":", 1)[1] if ":" in msg_key else ""
                cur_val = 0
                tot_val = 0
                try:
                    cur_str, tot_str = counts.split("/", 1)
                    cur_val = int(cur_str.strip())
                    tot_val = int(tot_str.strip())
                except Exception:
                    cur_val = 0
                    tot_val = 0
                self.raw_file_count_updated.emit(cur_val, tot_val)
                return
            if msg_key.startswith("MASTER_TILE_COUNT_UPDATE:"):
                counts = msg_key.split(":", 1)[1] if ":" in msg_key else ""
                cur_val = 0
                tot_val = 0
                try:
                    cur_str, tot_str = counts.split("/", 1)
                    cur_val = int(cur_str.strip())
                    tot_val = int(tot_str.strip())
                except Exception:
                    cur_val = 0
                    tot_val = 0
                self.master_tile_count_updated.emit(cur_val, tot_val)
                return
            if msg_key.startswith("CLUSTER_OVERRIDE:"):
                payload_str = msg_key.split(":", 1)[1] if ":" in msg_key else ""
                overrides: Dict[str, Any] = {}
                try:
                    parts = [segment.strip() for segment in payload_str.split(";") if segment.strip()]
                    for part in parts:
                        if part.startswith("panel="):
                            try:
                                overrides["cluster_panel_threshold"] = float(part.split("=", 1)[1])
                            except Exception:
                                pass
                        elif part.startswith("target="):
                            try:
                                overrides["cluster_target_groups"] = int(part.split("=", 1)[1])
                            except Exception:
                                pass
                except Exception:
                    overrides = {}
                self.cluster_override.emit(overrides)
                return

        if isinstance(msg_key, str):
            if msg_key == "global_coadd_info_helper_path":
                payload_dict: Dict[str, Any] = {}
                if isinstance(kwargs, dict):
                    payload_dict.update(kwargs)
                # Mirror Tk behavior: always surface helper start payload;
                # downstream UI can interpret the helper name as needed.
                self.gpu_helper_event.emit("start", payload_dict)
            elif msg_key == "p4_global_coadd_finished":
                payload_dict = {}
                if isinstance(kwargs, dict):
                    payload_dict.update(kwargs)
                # Mirror Tk behavior: always surface helper finish payload.
                self.gpu_helper_event.emit("finish", payload_dict)
            elif msg_key in {"global_coadd_warn_helper_fallback", "global_coadd_warn_helper_unavailable"}:
                payload_dict = {}
                if isinstance(kwargs, dict):
                    payload_dict.update(kwargs)
                helper_name = str(payload_dict.get("helper") or "")
                if helper_name and "gpu" in helper_name.lower():
                    payload_dict.setdefault("reason_key", msg_key)
                    self.gpu_helper_event.emit("abort", payload_dict)

        if isinstance(msg_key, str) and msg_key.startswith("p45_"):
            payload_dict: Dict[str, Any] = {}
            if isinstance(kwargs, dict):
                payload_dict.update(kwargs)
            if prog not in (None, "") and "message" not in payload_dict:
                payload_dict["message"] = prog
            level_text = str(lvl or "INFO")
            try:
                self.phase45_event.emit(msg_key, payload_dict, level_text)
            except Exception:
                pass
            return

        if isinstance(msg_key, str) and msg_key.upper() == "STATS_UPDATE":
            if isinstance(kwargs, dict):
                self.stats_updated.emit(kwargs)
            return

        if isinstance(msg_key, str) and msg_key == "ZEGRID_LIVE_ACTIVITY":
            if isinstance(kwargs, dict):
                self.zegrid_activity.emit(dict(kwargs))
            return

        if isinstance(msg_key, str) and msg_key == "ZEGRID_PROGRESS_FACT":
            if isinstance(kwargs, dict):
                self.zegrid_progress_fact.emit(dict(kwargs))
            return

        level = str(lvl or "INFO")
        payload: Dict[str, Any] = {}
        if isinstance(kwargs, dict):
            payload.update(kwargs)
        if isinstance(msg_key, str):
            message_key_or_raw: Any = msg_key
        else:
            message_key_or_raw = self._stringify_message(msg_key, prog, payload)
        self.log_message_emitted.emit(level, message_key_or_raw, payload)

    def _handle_sds_phase_progress(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        self._sds_progress_active = True
        try:
            total_val = int(payload.get("total", 0))
        except (TypeError, ValueError):
            total_val = 0
        if total_val <= 0:
            return
        try:
            done_val = int(payload.get("done", 0))
        except (TypeError, ValueError):
            done_val = 0
        done_val = max(0, min(done_val, total_val))
        self._sds_stage_total = total_val
        percent = (done_val / float(total_val)) * 100.0 if total_val else 0.0
        percent = max(0.0, min(100.0, percent))
        phase_payload: Dict[str, Any] = {
            "current": done_val,
            "total": total_val,
            "sds_phase": True,
        }
        self.progress_changed.emit(percent)
        self.phase_changed.emit("phase4_grid", phase_payload)
        self.stage_progress.emit("phase4_grid", done_val, total_val)

    def _handle_sds_phase_finish(self, payload: Dict[str, Any]) -> None:
        payload_dict = payload if isinstance(payload, dict) else {}
        self._sds_progress_active = True
        total_val = self._sds_stage_total
        if total_val <= 0:
            try:
                total_val = int(payload_dict.get("images", 0))
            except (TypeError, ValueError):
                total_val = 0
        if total_val <= 0:
            return
        self._sds_stage_total = 0
        phase_payload: Dict[str, Any] = {
            "current": total_val,
            "total": total_val,
            "sds_phase": True,
            "sds_final": True,
        }
        self.progress_changed.emit(100.0)
        self.phase_changed.emit("phase4_grid", phase_payload)
        self.stage_progress.emit("phase4_grid", total_val, total_val)

    def _on_listener_finished(self) -> None:
        sender = self.sender()
        if isinstance(sender, _WorkerQueueListener):
            sender_cycle = sender._cycle_id
            if (
                sender_cycle is not None
                and self._active_listener_cycle is not None
                and sender_cycle != self._active_listener_cycle
            ):
                return
        exitcode = None
        if self._process is not None:
            try:
                exitcode = self._process.exitcode
            except Exception:
                exitcode = None

        if (
            exitcode not in (None, 0)
            and not self._stop_requested
            and not self._cancelled
            and not self._had_error
        ):
            # If the worker was killed (OOM/crash), the queue listener finishes quietly;
            # mark the run as failed so the GUI cannot emit a false SUCCESS.
            crash_payload: Dict[str, Any] = {"exitcode": exitcode}
            ctx_bits: list[str] = []
            try:
                if self._worker_output_dir:
                    from pathlib import Path as _Path
                    import json as _json

                    st_path = _Path(self._worker_output_dir) / "worker_last_state.json"
                    if st_path.exists():
                        with st_path.open("r", encoding="utf-8") as _f:
                            state = _json.load(_f)
                        if isinstance(state, dict):
                            crash_payload["last_state"] = state
                            for k in ("phase", "operation", "tile_id", "event"):
                                if k in state and state.get(k) not in (None, ""):
                                    ctx_bits.append(f"{k}={state.get(k)}")
                            crash_payload["last_state_path"] = str(st_path)
            except Exception:
                pass

            suffix = f" Last state: {', '.join(ctx_bits)}." if ctx_bits else ""
            if self._is_soft_success_after_teardown_crash(crash_payload):
                self.log_message_emitted.emit(
                    "WARN",
                    (
                        f"Worker exited with non-zero code after completion "
                        f"(exitcode={exitcode}). Treating run as SUCCESS because "
                        f"WORKER_DONE and final outputs are present.{suffix}"
                    ),
                    crash_payload,
                )
            else:
                self._had_error = True
                self._last_error = (
                    f"Worker process terminated unexpectedly (exitcode={exitcode}). "
                    f"Likely native crash (not necessarily OOM).{suffix}"
                )
                self.log_message_emitted.emit(
                    "ERROR",
                    self._last_error,
                    crash_payload,
                )

        success = not self._had_error and not self._stop_requested and not self._cancelled
        if success:
            message = ""
        else:
            if not self._last_error:
                message = "qt_log_processing_cancelled"
            else:
                message = self._last_error
        self._finalize(success=success, message=message)

    def _has_final_output_artifacts(self) -> bool:
        out_dir = self._worker_output_dir
        if not out_dir:
            return False
        try:
            root = Path(out_dir)
            if not root.is_dir():
                return False
            patterns = (
                "zemosaic_*_science.fits",
                "zemosaic_*_aesthetic.fits",
                "zemosaic_*_preview.png",
                "global_mosaic_wcs.fits",
            )
            for pat in patterns:
                if next(root.glob(pat), None) is not None:
                    return True
        except Exception:
            return False
        return False

    def _is_soft_success_after_teardown_crash(self, crash_payload: Dict[str, Any]) -> bool:
        if self._stop_requested or self._cancelled or self._had_error:
            return False

        state = crash_payload.get("last_state")
        event = ""
        if isinstance(state, dict):
            event = str(state.get("event") or "")

        if event != "WORKER_DONE" and not self._process_done_seen:
            return False

        return self._has_final_output_artifacts()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _cleanup_listener(self) -> None:
        listener = self._listener
        thread = self._listener_thread
        self._listener = None
        self._listener_thread = None

        if thread is not None:
            if listener is not None:
                try:
                    listener.request_stop()
                except Exception:
                    pass
            if thread.isRunning():
                try:
                    thread.quit()
                    thread.wait(500)
                except Exception:
                    pass
            if listener is not None:
                listener.deleteLater()
            thread.deleteLater()
        elif listener is not None:
            try:
                listener.request_stop()
            except Exception:
                pass
            listener.deleteLater()

    def _finalize(self, *, success: bool, message: str) -> None:
        self._cleanup_listener()
        if self._process is not None:
            try:
                if self._process.is_alive():
                    self._process.join(timeout=0.5)
            except Exception:
                pass
        # Capture the final cooperative snapshot BEFORE the channel is dropped.
        if self._stop_channel is not None:
            try:
                snap = self._stop_channel.snapshot()
            except Exception:
                snap = None
            if snap is not None:
                self._last_stop_snapshot = dict(snap)
        self._process = None
        self._stop_channel = None
        self._stop_requested_at = None
        if self._queue is not None:
            try:
                self._queue.close()
            except Exception:
                pass
        self._queue = None
        if not self._finished_emitted:
            self._finished_emitted = True
            self.finished.emit(success, message)

    def _stringify_message(self, msg_key: Any, prog: Any, kwargs: Dict[str, Any]) -> str:
        parts: List[str] = []
        if isinstance(msg_key, str):
            parts.append(msg_key)
        elif msg_key is not None:
            parts.append(str(msg_key))
        if prog not in (None, ""):
            parts.append(str(prog))
        if kwargs:
            kv_pairs = ", ".join(f"{key}={value}" for key, value in kwargs.items())
            if kv_pairs:
                parts.append(kv_pairs)
        return " | ".join(parts) if parts else "qt_worker_generic_update"

# ZM-ZEGRID-MANIFEST-RSS-AND-GUI-VERSION (2026-11-11): the window title must
# DERIVE its version from the package metadata, never hardcode it. Locales carry
# a ``{version}`` placeholder; the product name and each locale's own wording /
# suffix stay untouched.
_WINDOW_TITLE_KEY = "qt_window_title_preview"
_WINDOW_TITLE_FALLBACK_TEMPLATE = "ZeMosaic V{version}, Tesserae Compositae"


def _zemosaic_version() -> str:
    """Current package version, read at call time (patchable in tests)."""
    try:
        from . import __version__ as version
    except Exception:  # pragma: no cover - defensive
        return "unknown"
    text = str(version).strip()
    return text or "unknown"


def _format_window_title(template: Any, version: str) -> str:
    """Render a localized title template with ``version``, never raising.

    A template without ``{version}`` (e.g. es/pl have no version today) is
    returned verbatim with its own wording. A template with a malformed
    placeholder falls back to the canonical English title so raw braces are
    never shown.
    """
    text = template if isinstance(template, str) and template.strip() else ""
    if not text:
        return _WINDOW_TITLE_FALLBACK_TEMPLATE.format(version=version)
    if "{version}" in text:
        try:
            return text.format(version=version)
        except (KeyError, IndexError, ValueError, AttributeError):
            return _WINDOW_TITLE_FALLBACK_TEMPLATE.format(version=version)
    if "{" in text or "}" in text:
        # Any other/odd placeholder cannot be rendered safely.
        return _WINDOW_TITLE_FALLBACK_TEMPLATE.format(version=version)
    return text


class ZeMosaicQtMainWindow(QMainWindow):
    """Initial Qt main window skeleton with placeholder panels."""

    # ZM-UNIFIED-STOP-SAVE-CAPABILITY: ONE frozen stop capability per launch.
    # ZEGRID_DURABLE is the only capability whose run owns a durable store, a
    # cooperative stop channel and a resumable acknowledgement. Everything else
    # (Classic/SDS/existing-master, ZeGrid legacy/observe, ZeGrid active with
    # checkpoint saving OFF) keeps the historical graceful SIGTERM route and
    # never reads/creates the durable store, offers a resume prompt or claims
    # that the run was saved/resumable.
    STOP_CAPABILITY_ZEGRID_DURABLE = "zegrid_durable"
    STOP_CAPABILITY_LEGACY_GRACEFUL = "legacy_graceful"

    def __init__(self) -> None:
        super().__init__()
        icon = _load_zemosaic_qicon()
        if icon is not None:
            self.setWindowIcon(icon)

        self._config_path: Optional[Path] = self._determine_config_path()
        self._config_load_notes: List[Tuple[str, str, str, Dict[str, Any]]] = []
        self._loaded_config_snapshot: Dict[str, Any] = {}
        self._persisted_config_keys: set[str] = set()
        self.analysis_backend: AnalysisBackend = "none"
        self.analysis_backend_root: Optional[Path] = None
        self.analysis_backend_diagnostic: Optional[str] = None
        self.analysis_button: QPushButton | None = None
        self.language_combo: QComboBox | None = None
        self.backend_combo: QComboBox | None = None
        self._default_config_values: Dict[str, Any] = self._baseline_default_config()
        self.config: Dict[str, Any] = self._load_config()
        # Phase 4.5 (inter-master merge) must not be user-activable from Qt.
        # Force the flag off regardless of persisted config so the worker never
        # receives an enabled state from this GUI.
        self._disable_phase45_config()
        (
            self.analysis_backend,
            self.analysis_backend_root,
            self.analysis_backend_diagnostic,
        ) = _detect_analysis_backend()
        self.localizer = self._create_localizer(self.config.get("language", "en"))
        self.setWindowTitle(self._window_title())
        self._gpu_devices: List[Tuple[str, int | None]] = self._detect_gpus()
        if self._gpu_devices:
            self.config.setdefault("gpu_selector", self._gpu_devices[0][0])
        else:
            self.config.setdefault("gpu_selector", "CPU (no GPU)")
        self._initialize_log_level_prefixes()
        if self.analysis_backend_diagnostic:
            self._append_log(
                f"[ZeAnalyser] {self.analysis_backend_diagnostic}",
                level="warning",
            )
        for path_key in (
            "astap_executable_path",
            "astap_data_directory_path",
            "coadd_memmap_dir",
            "input_dir",
            "output_dir",
        ):
            value = self.config.get(path_key)
            if isinstance(value, str) and value:
                expanded = _expand_to_path(value)
                if expanded:
                    self.config[path_key] = str(expanded)
        for key, fallback in self._default_config_values.items():
            self.config.setdefault(key, fallback)
        self.config.setdefault("qt_theme_mode", "system")
        self._config_fields: Dict[str, Dict[str, Any]] = {}
        self.solver_choice_combo: QComboBox | None = None
        self._solver_panels: Dict[str, QWidget] = {}
        self._solver_none_hint: QLabel | None = None
        self.theme_mode_combo: QComboBox | None = None
        self.tab_widget: QTabWidget | None = None
        self._tab_layouts: Dict[str, QVBoxLayout] = {}
        self._legacy_layout: QVBoxLayout | None = None

        self._main_columns_splitter: QSplitter | None = None
        self._main_left_splitter: QSplitter | None = None
        self._splitter_states_restored = False
        self._intertile_group: QGroupBox | None = None
        self._poststack_group: QGroupBox | None = None
        self._mosaic_group: QGroupBox | None = None
        self._existing_master_tiles_checkbox: QCheckBox | None = None

        self._last_filter_overrides: Dict[str, Any] | None = None
        self._last_filtered_header_items: List[Any] | None = None
        self._worker_start_thread: threading.Thread | None = None
        self._worker_start_result: tuple[bool, str | None] | None = None
        self._closing: bool = False
        self._worker_start_pending: bool = False
        # ZM-ZEGRID-M6-QT-STOP-RESUME: the frozen mode of the run that is
        # starting/active, and the honest state of a cooperative stop request.
        self._pending_run_is_zegrid: bool = False
        self._active_run_is_zegrid: bool = False
        # ZM-UNIFIED-STOP-SAVE-CAPABILITY (A3): the capability is resolved ONCE
        # after validation and frozen with the run. ``None`` means "not
        # resolved yet"; routing then falls back to the historical flag so
        # manually constructed windows/tests keep their meaning.
        self._pending_stop_capability: str | None = None
        self._active_stop_capability: str | None = None
        self._active_zegrid_store_root: str | None = None
        self._pending_zegrid_resume: Dict[str, Any] | None = None
        # ZM-550-GUI-LAUNCH-PROFILE: the per-launch Assembly profile (frozen
        # (strategy, relative_photometry)). Never persisted; resets every launch.
        self._pending_zegrid_launch_profile: Dict[str, Any] | None = None
        self._save_stop_state: str = "idle"
        self._save_stop_ack_state: str | None = None
        self._save_stop_when_spawned: bool = False
        self._close_after_safe_stop: bool = False
        self._save_stop_timer = QTimer(self)
        self._save_stop_timer.setInterval(150)
        self._save_stop_timer.timeout.connect(self._poll_zegrid_save_stop)  # type: ignore[arg-type]

        self._stage_aliases = {
            "phase1_scan": "phase1",
            "phase2_cluster": "phase2",
            "phase3_master_tiles": "phase3",
            "phase4_grid": "phase4",
            "phase4_5": "phase4_5",
            "phase5_intertile": "phase5",
            "phase5_incremental": "phase5",
            "phase5_reproject": "phase5",
        }
        self._stage_order = [
            "phase1",
            "phase2",
            "phase3",
            "phase4",
            "phase4_5",
            "phase5",
            "phase6",
            "phase7",
        ]
        self._stage_weights = {
            "phase1": 30.0,
            "phase2": 5.0,
            "phase3": 35.0,
            "phase4": 5.0,
            "phase4_5": 6.0,
            "phase5": 9.0,
            "phase6": 8.0,
            "phase7": 2.0,
        }
        self._stage_progress_values: Dict[str, float] = {
            key: 0.0 for key in self._stage_order
        }
        self._stage_times: Dict[str, Dict[str, Any]] = {}
        self._progress_start_time: float | None = None
        self._last_global_progress: float = 0.0
        self._eta_seconds_smoothed: float | None = None
        # ZM-PROGRESS-CONTRACT-R29: the pure deterministic aggregator is the
        # single authority for structured STAGE_PROGRESS global progress. It is
        # (re)created lazily per mode; reset clears run state.
        self._progress_agg: zprogress.ProgressAggregator | None = None
        self._progress_agg_mode: str | None = None
        self._zegrid_active: bool = False
        self._zegrid_phase_floor: int = 0
        # P1: canonical ZeGrid tile-counter state (phase-scoped, never a
        # global max across phases of different units), reset per run.
        self._zegrid_counter_position: int | None = None
        self._zegrid_counter_stage: str | None = None
        self._zegrid_counter_done: int = 0
        self._zegrid_counter_total: int = 0
        # Run/cycle identity is bound at run startup only; never learned from
        # an incoming payload.
        self._progress_cycle_id: int | None = None
        self._zegrid_run_id: str | None = None
        # ZM-ETA-SERVICE-R30: the ZeGrid hybrid ETA authority (separate from the
        # R29 progress aggregator). Created/reset on the first ZeGrid stable
        # stage, fed from structured stage events, and ticked by the elapsed
        # timer. Raw sanitized history records are cached ONCE per run and
        # priors are reselected (not reread from disk) whenever a newly observed
        # exact stage total changes.
        self._zegrid_eta: zeta.HybridEtaEstimator | None = None
        self._zegrid_eta_records: list | None = None
        self._zegrid_stage_totals: Dict[str, int] = {}
        self._zegrid_n_frames: int | None = None
        self._zegrid_cell_count: int | None = None
        # ZM-ETA-INTEGRITY-R32: EFFECTIVE backend + sanitized workload geometry.
        # Learned from the engine's structured ETA-context message (the only
        # component that knows the effective backend after GPU fallback/frozen
        # plans). Unknown -> selection fails closed (calibrating/live), never a
        # CPU/GPU mixed or tiny-workload prior.
        self._zegrid_backend: str | None = None
        self._zegrid_workload: Dict[str, int] = {}
        # ZM-ETA-ALLMODES-R31: legacy/SDS hybrid ETA authorities (same pure
        # HybridEtaEstimator reused per mode, distinct from the R29 progress
        # aggregator and from the ZeGrid authority). Created/reset lazily per
        # mode, fed from structured events, ticked by the elapsed timer, and
        # persisted success-only from the GUI (worker v1 append already ran).
        self._legacy_eta: zeta.HybridEtaEstimator | None = None
        self._legacy_eta_records: list | None = None
        self._legacy_stage_totals: Dict[str, int] = {}
        self._legacy_n_frames: int | None = None
        self._legacy_master_tiles: int | None = None
        self._legacy_eta_active: bool = False
        self._legacy_eta_written: bool = False
        self._sds_eta: zeta.HybridEtaEstimator | None = None
        self._sds_eta_records: list | None = None
        self._sds_stage_totals: Dict[str, int] = {}
        self._sds_eta_active: bool = False
        self._sds_eta_written: bool = False
        self._sds_phase_floor: int = 0
        self._legacy_phase_floor: int = 0
        self._eta_calc: ETACalculator | None = None
        self._last_eta_seconds_update_mono: float | None = None
        self._last_eta_seconds_value: float | None = None
        self._cpu_eta_override_deadline: float | None = None
        self._weighted_progress_active = False
        self._sds_progress_active = False
        self._sds_total_phases = 7  # SDS phases: 1=Preprocess, 2=Cluster, 3=MasterTiles, 4=GlobalCoadd, 5=Polish, 6=Save, 7=Cleanup
        self._sds_current_phase_index = 0
        self._phase_label_floor = 0
        self._sds_files_done = 0
        self._sds_files_total = 0
        self._sds_last_eta_str = ""
        self._sds_global_progress_0_1 = 0.0
        self._sds_completed = False
        self._sds_phase_active = False
        self._sds_phase_done = 0
        self._sds_phase_total = 0
        self._sds_phase_progress: Dict[int, float] = {}

        self._gpu_eta_override: Dict[str, Any] | None = None
        self._gpu_helper_active: Dict[str, Any] | None = None
        gpu_eta_profiles = self.config.get("gpu_eta_profiles")
        if not isinstance(gpu_eta_profiles, dict):
            gpu_eta_profiles = {}
        self._gpu_eta_profiles: Dict[str, Any] = gpu_eta_profiles
        self.config["gpu_eta_profiles"] = self._gpu_eta_profiles
        try:
            default_gpu_rate = float(self.config.get("gpu_eta_default_rate", 0.85))
            if default_gpu_rate <= 0:
                raise ValueError
        except Exception:
            default_gpu_rate = 0.85
            self.config["gpu_eta_default_rate"] = default_gpu_rate
        self._gpu_eta_default_rate: float = default_gpu_rate

        self._gpu_eta_timer = QTimer(self)
        self._gpu_eta_timer.setInterval(1000)
        self._gpu_eta_timer.timeout.connect(self._tick_gpu_eta_override)  # type: ignore[arg-type]

        self._phase45_groups: Dict[int, Dict[str, Any]] = {}
        self._phase45_group_progress: Dict[int, Dict[str, Any]] = {}
        self._phase45_active: Optional[int] = None
        self._phase45_last_out: Optional[str] = None
        self._phase45_overlay_enabled: bool = False
        self._zegrid_activity_label: Optional[QLabel] = None
        self._zegrid_activity_cells: Dict[str, Dict[str, Any]] = {}
        self._zegrid_activity_accepting: bool = False
        self._zegrid_activity_closed: bool = False
        self._zegrid_activity_generation: int | None = None
        self._zegrid_activity_max_attempt: Dict[tuple, int] = {}
        self._zegrid_activity_last_seq: Dict[tuple, int] = {}
        self._zegrid_activity_received: Dict[str, Dict[str, float]] = {}
        self._zegrid_activity_clock = time.monotonic
        self._zegrid_activity_last_text = ""
        # P3: weighted, phase-aware ZeGrid progress model (display only). It is
        # inactive until the engine publishes a P3 structured fact, so legacy
        # paths (including P1/P2 witnesses without the contract) are unchanged.
        self._p3_progress = zpw.WeightedProgressModel()
        self._zegrid_priors: Dict[str, float] = {}
        self._zegrid_priors_comparable: int = 0
        self._zegrid_p3_label: Optional[QLabel] = None
        self._p3_clock = time.monotonic
        self._p3_last_result: Dict[str, Any] | None = None
        self.resource_monitor_label: Optional[QLabel] = None
        self.phase45_status_label: Optional[QLabel] = None
        self.phase45_overlay_scene: Optional[QGraphicsScene] = None
        self.phase45_overlay_view: Optional[QGraphicsView] = None
        self.phase45_overlay_toggle: Optional[QCheckBox] = None

        self.is_processing = False

        self._setup_ui()
        self._apply_theme(self.config.get("qt_theme_mode", "system"))
        self._emit_config_notes()
        self.worker_controller = ZeMosaicQtWorker(self)
        self.worker_controller.log_message_emitted.connect(self._on_worker_log_message)  # type: ignore[arg-type]
        self.worker_controller.progress_changed.connect(self._on_worker_progress_changed)  # type: ignore[arg-type]
        self.worker_controller.stage_progress.connect(self._on_worker_stage_progress)  # type: ignore[arg-type]
        self.worker_controller.stage_progress_meta.connect(self._on_worker_stage_progress_meta)  # type: ignore[arg-type]
        self.worker_controller.phase_changed.connect(self._on_worker_phase_changed)  # type: ignore[arg-type]
        self.worker_controller.stats_updated.connect(self._on_worker_stats_updated)  # type: ignore[arg-type]
        self.worker_controller.zegrid_activity.connect(self._on_worker_zegrid_activity)  # type: ignore[arg-type]
        self.worker_controller.zegrid_progress_fact.connect(self._on_worker_zegrid_progress_fact)  # type: ignore[arg-type]
        self.worker_controller.phase45_event.connect(self._on_worker_phase45_event)  # type: ignore[arg-type]
        self.worker_controller.gpu_helper_event.connect(self._on_worker_gpu_helper_event)  # type: ignore[arg-type]
        self.worker_controller.eta_updated.connect(self._on_worker_eta_updated)  # type: ignore[arg-type]
        self.worker_controller.chrono_control.connect(self._on_worker_chrono_control)  # type: ignore[arg-type]
        self.worker_controller.raw_file_count_updated.connect(self._on_worker_raw_file_count_updated)  # type: ignore[arg-type]
        self.worker_controller.master_tile_count_updated.connect(self._on_worker_master_tile_count_updated)  # type: ignore[arg-type]
        self.worker_controller.cluster_override.connect(self._on_worker_cluster_override)  # type: ignore[arg-type]
        self.worker_controller.finished.connect(self._on_worker_finished)  # type: ignore[arg-type]

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._on_elapsed_timer_tick)  # type: ignore[arg-type]
        self._run_started_monotonic: float | None = None

    # ------------------------------------------------------------------
    # UI construction helpers
    # ------------------------------------------------------------------
    def _setup_ui(self) -> None:
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)

        outer_layout = QVBoxLayout(central_widget)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        scroll = QScrollArea(central_widget)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        outer_layout.addWidget(scroll, 1)

        tabs_container = QWidget(scroll)
        scroll.setWidget(tabs_container)
        tab_container_layout = QVBoxLayout(tabs_container)
        tab_container_layout.setContentsMargins(0, 0, 0, 0)
        tab_container_layout.setSpacing(10)

        self.tab_widget = QTabWidget(tabs_container)
        tab_container_layout.addWidget(self.tab_widget)

        self._initialize_tab_pages()

        self._legacy_layout = None
        legacy_widget = QWidget(tabs_container)
        legacy_layout = QVBoxLayout(legacy_widget)
        legacy_layout.setContentsMargins(0, 0, 0, 0)
        legacy_layout.setSpacing(10)
        self._legacy_layout = legacy_layout
        if self._populate_legacy_placeholder_sections():
            tab_container_layout.addWidget(legacy_widget)
        else:
            legacy_widget.deleteLater()
            self._legacy_layout = None

        logging_group = self._create_logging_group()
        outer_layout.addWidget(logging_group)

        button_row = self._build_command_row()
        outer_layout.addLayout(button_row)

        self._apply_saved_window_geometry()
        self._apply_existing_master_tiles_mode()

    def _apply_saved_window_geometry(self) -> None:
        geometry_value = self.config.get(QT_MAIN_WINDOW_GEOMETRY_KEY)
        geometry = self._normalize_geometry_value(geometry_value)
        if geometry is None:
            return
        x, y, width, height = geometry
        try:
            self.setGeometry(x, y, width, height)
        except Exception:
            pass

    def _apply_saved_splitter_states(self) -> None:
        columns_state = self._deserialize_splitter_state(
            self.config.get(QT_MAIN_COLUMNS_STATE_KEY)
        )
        left_state = self._deserialize_splitter_state(
            self.config.get(QT_MAIN_LEFT_STATE_KEY)
        )
        if columns_state is not None and self._main_columns_splitter is not None:
            try:
                self._main_columns_splitter.restoreState(columns_state)
            except Exception:
                pass
        if left_state is not None and self._main_left_splitter is not None:
            try:
                self._main_left_splitter.restoreState(left_state)
            except Exception:
                pass

    def showEvent(self, event: QShowEvent) -> None:  # type: ignore[override]
        super().showEvent(event)
        if not self._splitter_states_restored:
            QTimer.singleShot(0, self._deferred_splitter_restore)

    def _deferred_splitter_restore(self) -> None:
        if self._splitter_states_restored:
            return
        self._apply_saved_splitter_states()
        self._splitter_states_restored = True

    def _record_splitter_states(self) -> None:
        if self._main_columns_splitter is not None:
            encoded_columns = self._serialize_splitter_state(
                self._main_columns_splitter.saveState()
            )
            if encoded_columns is not None:
                self.config[QT_MAIN_COLUMNS_STATE_KEY] = encoded_columns
        if self._main_left_splitter is not None:
            encoded_left = self._serialize_splitter_state(
                self._main_left_splitter.saveState()
            )
            if encoded_left is not None:
                self.config[QT_MAIN_LEFT_STATE_KEY] = encoded_left

    def _serialize_splitter_state(self, state: QByteArray) -> str | None:
        if state.isEmpty():
            return None
        try:
            encoded = bytes(state.toBase64()).decode("ascii")
        except Exception:
            return None
        return encoded

    @staticmethod
    def _deserialize_splitter_state(value: Any) -> QByteArray | None:
        if not isinstance(value, str) or not value:
            return None
        try:
            decoded = base64.b64decode(value)
        except Exception:
            return None
        return QByteArray(decoded)

    def _record_window_geometry(self) -> None:
        if not hasattr(self, "config"):
            return
        rect = self.normalGeometry() if self.isMaximized() else self.geometry()
        normalized = self._normalize_geometry_value(
            (rect.x(), rect.y(), rect.width(), rect.height())
        )
        if normalized is None:
            return
        self.config[QT_MAIN_WINDOW_GEOMETRY_KEY] = list(normalized)

    @staticmethod
    def _normalize_geometry_value(value: Any) -> tuple[int, int, int, int] | None:
        if not isinstance(value, (list, tuple)):
            return None
        if len(value) < 4:
            return None
        try:
            coords = [int(float(entry)) for entry in value[:4]]
        except Exception:
            return None
        width = max(1, coords[2])
        height = max(1, coords[3])
        if width <= 0 or height <= 0:
            return None
        return coords[0], coords[1], width, height

    def _build_command_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        self.filter_button = QPushButton(self._tr("qt_button_filter", "Filter…"))
        self.filter_button.clicked.connect(self._on_filter_clicked)  # type: ignore[attr-defined]
        self.start_button = QPushButton(self._tr("qt_button_start", "Start"))
        self.stop_button = QPushButton(self._tr("qt_button_stop", "Stop"))
        self.quit_save_button = QPushButton(self._tr("qt_button_stop_save_progress", "Stop and Save Progress"))
        self.start_button.clicked.connect(self._on_start_clicked)  # type: ignore[attr-defined]
        self.stop_button.clicked.connect(self._on_stop_clicked)  # type: ignore[attr-defined]
        self.quit_save_button.clicked.connect(self._on_quit_save_clicked)  # type: ignore[attr-defined]

        # Bouton "Analyse" uniquement si un backend est détecté
        self.analysis_button = None
        if self.analysis_backend != "none":
            label = self._tr("qt_button_analyse", "Analyse")
            self.analysis_button = QPushButton(label)
            self.analysis_button.clicked.connect(self._on_analysis_clicked)  # type: ignore[attr-defined]

            # Optionnel : tooltip indiquant le backend choisi
            if self.analysis_backend == "zeanalyser":
                self.analysis_button.setToolTip("Launch ZeAnalyser (quality analysis)")
            elif self.analysis_backend == "beforehand":
                self.analysis_button.setToolTip("Launch Beforehand analysis")

        row.addWidget(self.filter_button)
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.quit_save_button)
        if self.analysis_button is not None:
            row.addWidget(self.analysis_button)
        return row

    def _initialize_tab_pages(self) -> None:
        if self.tab_widget is None:
            return
        self._tab_layouts = {}
        tab_definitions = [
            ("main", "qt_tab_main_title", "Main"),
            ("solver", "qt_tab_solver_title", "Solver"),
            ("system", "qt_tab_system_title", "System"),
            ("advanced", "qt_tab_advanced_title", "Advanced"),
            ("skin", "qt_tab_skin_title", "Skin"),
            ("language", "qt_tab_language_title", "Language"),
        ]
        for key, label_key, fallback in tab_definitions:
            tab = QWidget(self.tab_widget)
            layout = QVBoxLayout(tab)
            layout.setContentsMargins(10, 10, 10, 10)
            layout.setSpacing(10)
            self._tab_layouts[key] = layout
            self.tab_widget.addTab(tab, self._tr(label_key, fallback))
        self._populate_main_tab(self._tab_layouts["main"])
        self._populate_solver_tab(self._tab_layouts["solver"])
        self._populate_system_tab(self._tab_layouts["system"])
        self._populate_advanced_tab(self._tab_layouts["advanced"])
        self._populate_skin_tab(self._tab_layouts["skin"])
        self._populate_language_tab(self._tab_layouts["language"])

    def _populate_main_tab(self, layout: QVBoxLayout) -> None:
        parent_widget = layout.parentWidget() or self

        # central horizontal splitter dividing the two columns
        columns_splitter = QSplitter(Qt.Horizontal, parent_widget)
        columns_splitter.setChildrenCollapsible(False)

        # left column: folders, mosaic, intertile, post-stack review, and instrument groups
        left_splitter = QSplitter(Qt.Vertical, columns_splitter)
        left_splitter.setChildrenCollapsible(False)
        folders_group = self._create_folders_group()
        mosaic_group = self._create_mosaic_group()
        self._mosaic_group = mosaic_group
        instrument_group = self._create_instrument_group()
        intertile_group = self._intertile_group
        poststack_group = self._poststack_group
        left_splitter.addWidget(folders_group)
        left_splitter.addWidget(mosaic_group)
        if intertile_group is not None:
            left_splitter.addWidget(intertile_group)
        if poststack_group is not None:
            left_splitter.addWidget(poststack_group)
        left_splitter.addWidget(instrument_group)

        # non-collapsible panels
        left_splitter.setCollapsible(0, False)  # folders
        left_splitter.setCollapsible(1, False)  # mosaic
        index = 2
        if intertile_group is not None:
            left_splitter.setCollapsible(index, False)
            index += 1
        if poststack_group is not None:
            left_splitter.setCollapsible(index, False)
            index += 1
        left_splitter.setCollapsible(index, False)  # instrument

        # initial stretch: folders slightly taller, others balanced
        left_splitter.setStretchFactor(0, 3)
        left_splitter.setStretchFactor(1, 2)
        index = 2
        if intertile_group is not None:
            left_splitter.setStretchFactor(index, 2)
            index += 1
        if poststack_group is not None:
            left_splitter.setStretchFactor(index, 2)
            index += 1
        left_splitter.setStretchFactor(index, 2)

        # right column: final assembly output (without intertile)
        right_container = QWidget(columns_splitter)
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        final_group = self._create_final_assembly_group(right_container)
        right_layout.addWidget(final_group)
        right_layout.addStretch(1)

        columns_splitter.addWidget(left_splitter)
        columns_splitter.addWidget(right_container)
        columns_splitter.setCollapsible(0, False)
        columns_splitter.setCollapsible(1, False)
        columns_splitter.setStretchFactor(0, 1)
        columns_splitter.setStretchFactor(1, 1)

        self._main_columns_splitter = columns_splitter
        self._main_left_splitter = left_splitter

        layout.addWidget(columns_splitter)
        layout.addStretch(1)

    def _populate_solver_tab(self, layout: QVBoxLayout) -> None:
        layout.addWidget(self._create_astap_group())
        layout.addStretch(1)

    def _populate_system_tab(self, layout: QVBoxLayout) -> None:
        layout.addWidget(self._create_system_resources_group())
        layout.addWidget(self._create_gpu_group())
        layout.addStretch(1)

    def _populate_advanced_tab(self, layout: QVBoxLayout) -> None:
        layout.addWidget(self._create_zegrid_scheduler_group())
        layout.addWidget(self._create_zegrid_policy_group())
        layout.addWidget(self._create_quality_group())
        layout.addWidget(self._create_stacking_group())
        layout.addWidget(self._create_aesthetic_output_group())
        layout.addStretch(1)

    def _populate_skin_tab(self, layout: QVBoxLayout) -> None:
        layout.addWidget(self._create_skin_group())
        layout.addStretch(1)

    def _populate_language_tab(self, layout: QVBoxLayout) -> None:
        layout.addWidget(self._create_language_group())
        layout.addStretch(1)

    def _add_placeholder_to_tab(self, tab_key: str) -> None:
        layout = self._tab_layouts.get(tab_key)
        if layout is None:
            return
        placeholder_key = f"qt_tab_placeholder_{tab_key}"
        placeholder_text = self._tr(
            placeholder_key,
            "This tab is under construction.",
        )
        placeholder = QLabel(placeholder_text, self.tab_widget)
        placeholder.setWordWrap(True)
        layout.addWidget(placeholder)
        layout.addStretch(1)

    def _populate_legacy_placeholder_sections(self) -> bool:
        """Temporarily keep unmigrated groups visible under the tab widget."""
        if self._legacy_layout is None:
            return False
        builders = []
        added_any = False
        for builder in builders:
            try:
                widget = builder()
            except Exception:
                continue
            self._legacy_layout.addWidget(widget)
            added_any = True
        if added_any:
            self._legacy_layout.addStretch(1)
        return added_any

    def _resolve_available_languages(self) -> List[str]:
        available_langs: List[str] = ["en", "fr"]
        locales_dir = getattr(self.localizer, "locales_dir_abs_path", None)
        locales_path = _expand_to_path(locales_dir) if locales_dir else None
        if locales_path and locales_path.is_dir():
            try:
                detected = sorted(
                    entry.stem
                    for entry in locales_path.iterdir()
                    if entry.is_file() and entry.suffix.lower() == ".json"
                )
            except Exception:
                detected = []
            if detected:
                available_langs = detected
        return available_langs

    def _create_folders_group(self) -> QGroupBox:
        group = QGroupBox(self._tr("qt_group_folders", "Folders"), self)
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_directory_picker(
            "input_dir",
            layout,
            self._tr("qt_field_input_dir", "Input folder"),
            dialog_title=self._tr(
                "qt_dialog_select_input_dir", "Select Input Folder (raw files)"
            ),
        )
        self._register_directory_picker(
            "output_dir",
            layout,
            self._tr("qt_field_output_dir", "Output folder"),
            dialog_title=self._tr(
                "qt_dialog_select_output_dir", "Select Output Folder"
            ),
        )
        master_tiles_checkbox = self._register_checkbox(
            "use_existing_master_tiles",
            layout,
            self._tr(
                "qt_use_existing_master_tiles_label",
                "I'm using master tiles",
            ),
        )
        master_tiles_checkbox.setToolTip(
            self._tr(
                "qt_use_existing_master_tiles_tip",
                "Photometric normalization is limited in this mode.\n"
                "Geometry will be correct, but residual brightness differences between tiles may remain.\n"
                "For best photometric quality, build master tiles inside ZeMosaic.",
            )
        )
        self._existing_master_tiles_checkbox = master_tiles_checkbox

        # ZM-ZEGRID-R35A: the pipeline choices are promoted to the top group so
        # they are IMMEDIATELY visible and mutually exclusive. SDS used to live
        # deep in the Instrument group where it could be invisible at the normal
        # window size.
        sds_checkbox = self._register_checkbox(
            "sds_mode_default",
            layout,
            self._tr("qt_field_sds_mode_short", "Enable ZeSupaDupStack (SDS)"),
        )
        sds_checkbox.setToolTip(
            self._tr(
                "qt_field_sds_mode_tip",
                "Stack redundant short exposures into coverage batches before the final mosaic.",
            )
        )
        self._sds_mode_checkbox = sds_checkbox

        zegrid_checkbox = self._register_checkbox(
            "zegrid_mode_enabled",
            layout,
            self._tr("qt_field_zegrid_mode", "Let me use ZeGrid"),
        )
        zegrid_checkbox.setToolTip(
            self._tr(
                "qt_field_zegrid_mode_tip",
                "Process the FITS folder with the ZeGrid engine (disk-backed, large-dataset oriented).",
            )
        )
        self._zegrid_mode_checkbox = zegrid_checkbox

        # ZM-ZEGRID-R53C: non-editable halo selector directly below the ZeGrid
        # checkbox. Items are built from the shared engine contract; Qt item data
        # stays an int, localized labels are display-only.
        zegrid_halo_label = QLabel(
            self._tr("qt_field_zegrid_halo_label", "Anti-checkerboard smoothing")
        )
        zegrid_halo_combo = QComboBox()
        zegrid_halo_combo.setEditable(False)
        zegrid_halo_combo.setInsertPolicy(QComboBox.NoInsert)
        zegrid_halo_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        zegrid_halo_combo.setMinimumContentsLength(18)
        for _halo_px in ZEGRID_HALO_ALLOWED_PX:
            zegrid_halo_combo.addItem(
                self._zegrid_halo_item_label(int(_halo_px)), int(_halo_px)
            )
        self._zegrid_halo_label = zegrid_halo_label
        self._zegrid_halo_combo = zegrid_halo_combo
        halo_tip = self._zegrid_halo_tooltip()
        zegrid_halo_label.setToolTip(halo_tip)
        zegrid_halo_combo.setToolTip(halo_tip)
        try:
            zegrid_halo_label.setBuddy(zegrid_halo_combo)
        except Exception:
            pass
        layout.addRow(zegrid_halo_label, zegrid_halo_combo)
        self._config_fields["zegrid_halo_px"] = {
            "kind": "combobox",
            "widget": zegrid_halo_combo,
            "type": int,
            "value_getter": self._zegrid_halo_combo_value,
        }
        self._sync_zegrid_halo_combo_from_config()
        zegrid_halo_combo.currentIndexChanged.connect(
            lambda _=None: self._on_zegrid_halo_selection_changed()
        )

        # One logical state, three mutually exclusive checkboxes.
        self._mode_checkboxes = {
            "existing_master_tiles": master_tiles_checkbox,
            "sds": sds_checkbox,
            "zegrid": zegrid_checkbox,
        }
        self._mode_sync_guard = False
        for _mode_name, _cb in self._mode_checkboxes.items():
            _cb.toggled.connect(
                lambda checked, m=_mode_name: self._on_processing_mode_toggled(m, bool(checked))
            )  # type: ignore[arg-type]
        self._sync_mode_config_keys()
        self._apply_existing_master_tiles_mode()
        self._apply_zegrid_halo_control_state()
        return group

    def _create_zegrid_scheduler_group(self) -> QGroupBox:
        # ZM-ZEGRID-R56: the scheduler selector moved from Main to Advanced
        # (product decision). The anti-checkerboard halo stays in Main; the
        # widget, its callbacks and its ``_config_fields`` key are unchanged.
        # Item data is the EXACT engine token (``legacy``/``observe``/
        # ``active``); localized text is display-only. ``active`` is the
        # product default; an explicit ``legacy``/``observe`` token always
        # wins. ``active`` does NOT enable the GPU by itself: the existing GPU
        # toggle remains necessary.
        group = QGroupBox(
            self._tr("qt_group_zegrid_scheduler", "ZeGrid scheduler"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        # ZM-ZEGRID-R55-E3/R56: explicit, persistent scheduler selector. Item
        # data is the EXACT engine token (``legacy``/``observe``/``active``);
        # localized text is display-only. ``active`` is the product default and
        # does NOT enable the GPU by itself: the existing GPU toggle remains
        # necessary.
        zegrid_scheduler_label = QLabel(
            self._tr(
                "qt_field_zegrid_scheduler_label",
                "ZeGrid scheduler (advanced)",
            )
        )
        zegrid_scheduler_combo = QComboBox()
        zegrid_scheduler_combo.setEditable(False)
        zegrid_scheduler_combo.setInsertPolicy(QComboBox.NoInsert)
        zegrid_scheduler_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        zegrid_scheduler_combo.setMinimumContentsLength(24)
        for _scheduler_mode in zsched.MODES:
            zegrid_scheduler_combo.addItem(
                self._zegrid_scheduler_item_label(_scheduler_mode),
                _scheduler_mode,
            )
        self._zegrid_scheduler_label = zegrid_scheduler_label
        self._zegrid_scheduler_combo = zegrid_scheduler_combo
        scheduler_tip = self._zegrid_scheduler_tooltip()
        zegrid_scheduler_label.setToolTip(scheduler_tip)
        zegrid_scheduler_combo.setToolTip(scheduler_tip)
        try:
            zegrid_scheduler_label.setBuddy(zegrid_scheduler_combo)
        except Exception:
            pass
        layout.addRow(zegrid_scheduler_label, zegrid_scheduler_combo)

        zegrid_scheduler_warning = QLabel(
            self._tr(
                "qt_zegrid_scheduler_active_warning",
                "Beta: 'active' grants the R55 plan execution authority. It was "
                "qualified on a synthetic 5,000-image corpus, one cell, bounded "
                "profile, on GPU, with no fallback. The GPU toggle is still "
                "required for GPU execution. No performance promise is made "
                "for real-world or Caldwell data.",
            )
        )
        zegrid_scheduler_warning.setWordWrap(True)
        zegrid_scheduler_warning.setStyleSheet("color: #b36b00; font-size: 11px;")
        zegrid_scheduler_warning.setVisible(False)
        self._zegrid_scheduler_warning = zegrid_scheduler_warning
        layout.addRow(QLabel(""), zegrid_scheduler_warning)

        self._config_fields["zegrid_scheduler_mode"] = {
            "kind": "combobox",
            "widget": zegrid_scheduler_combo,
            "type": str,
            "value_getter": self._zegrid_scheduler_combo_value,
        }
        self._sync_zegrid_scheduler_combo_from_config()
        zegrid_scheduler_combo.currentIndexChanged.connect(
            lambda _=None: self._on_zegrid_scheduler_selection_changed()
        )

        self._apply_zegrid_halo_control_state()
        return group

    # ------------------------------------------------------------------
    # ZeGrid run policy (ZM-ZEGRID-M6-QT-POLICY)
    # ------------------------------------------------------------------
    _ZEGRID_GAUGE_OPTIONS = (
        (None, "qt_zegrid_gauge_opt_default", "Engine default (auto today)"),
        ("auto", "qt_zegrid_gauge_opt_auto", "Auto (explicit)"),
        ("global", "qt_zegrid_gauge_opt_global", "Global (one gauge)"),
        ("per_cell", "qt_zegrid_gauge_opt_per_cell", "Per cell"),
    )
    _ZEGRID_SIP_OPTIONS = (
        ("keep", "qt_zegrid_sip_opt_keep", "Keep SIP (default)"),
        ("strip", "qt_zegrid_sip_opt_strip", "Strip SIP (legacy TAN)"),
    )

    def _create_zegrid_policy_group(self) -> QGroupBox:
        """Editable Advanced controls for the six ZeGrid run-policy keys.

        Every widget value is converted to its exact typed value; an invalid
        persisted value is kept visible (raw text / empty combo + warning) and
        blocks a ZeGrid start, never silently replaced by a default. All
        controls are disabled outside an effective ZeGrid mode or while a run
        is active, without erasing their persisted values.
        """
        group = QGroupBox(
            self._tr("qt_group_zegrid_policy", "ZeGrid run policy"), self
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._zegrid_policy_invalid_values = {}
        # F2: a persisted value keeps its raw type/value until the user edits
        # the field. ``None`` and numeric strings must not be "repaired" by
        # merely loading/collecting/saving/building an invocation.
        self._zegrid_policy_raw_values = {}
        self._zegrid_policy_edited_keys = set()

        recovery = QCheckBox(
            self._tr(
                "qt_field_zegrid_recovery_label",
                "Wait for resources during the run",
            )
        )
        recovery.setToolTip(
            self._tr(
                "qt_field_zegrid_recovery_tip",
                "When enabled, ZeGrid waits for memory/disk pressure to ease "
                "during the SAME run instead of failing immediately. This is "
                "resource recovery, NOT restart resume: it never resumes an "
                "interrupted run after the application restarts.",
            )
        )
        layout.addRow(recovery)
        self._zegrid_recovery_checkbox = recovery

        deadline_label = QLabel(
            self._tr(
                "qt_field_zegrid_recovery_deadline_label",
                "Recovery deadline (seconds)",
            )
        )
        deadline_edit = QLineEdit()
        deadline_edit.setPlaceholderText(
            self._tr(
                "qt_field_zegrid_recovery_deadline_placeholder",
                "empty = no deadline",
            )
        )
        deadline_tip = self._tr(
            "qt_field_zegrid_recovery_deadline_tip",
            "Maximum wait, in seconds, for resources to become available during "
            "this run. Fractions are accepted (for example 12.5). Leave empty "
            "for no deadline. Only used when resource recovery is enabled.",
        )
        deadline_label.setToolTip(deadline_tip)
        deadline_edit.setToolTip(deadline_tip)
        try:
            deadline_label.setBuddy(deadline_edit)
        except Exception:
            pass
        layout.addRow(deadline_label, deadline_edit)
        self._zegrid_recovery_deadline_label = deadline_label
        self._zegrid_recovery_deadline_edit = deadline_edit

        # ZM-GPU-PERCELL-PRODUCT: EXPERIMENTAL, default OFF. Relevant only for
        # ZeGrid ACTIVE with GPU. A user GPU OFF always wins (the control is
        # disabled), and disabling never erases the saved choice.
        gpu_percell = QCheckBox(
            self._tr(
                "qt_field_zegrid_gpu_percell_label",
                "Adaptive GPU tiles per Cell — experimental",
            )
        )
        gpu_percell.setToolTip(
            self._tr(
                "qt_field_zegrid_gpu_percell_tip",
                "Experimental and OFF by default. When enabled on a ZeGrid "
                "ACTIVE run with GPU, every Cell is planned on its own GPU "
                "tile ladder and starts at its own memory-admitted tile; a "
                "Cell may only shrink during the run, never grow. OFF keeps "
                "the historical whole-run GPU plan unchanged. It does not "
                "change the science, geometry, halo, gauge or outputs; it is "
                "ignored when GPU is OFF or the scheduler is not Active.",
            )
        )
        layout.addRow(gpu_percell)
        self._zegrid_gpu_percell_checkbox = gpu_percell

        # ZM-GPU-05-NATIVE-REDUCTIONS: EXPERIMENTAL, default OFF. Relevant only
        # for ZeGrid ACTIVE with an admitted external GPU on the prepare-once
        # A1 route with a global gauge, kappa_sigma rejection and mean combine.
        # A user GPU OFF always wins (the control is disabled); disabling never
        # erases the saved choice. It never enables the GPU by itself.
        gpu_native = QCheckBox(
            self._tr(
                "qt_field_zegrid_gpu_native_label",
                "Native GPU reductions — experimental",
            )
        )
        gpu_native.setToolTip(
            self._tr(
                "qt_field_zegrid_gpu_native_tip",
                "Experimental and OFF by default. Computes the standard "
                "deviations and sums directly on the GPU; pixels close to a "
                "threshold are recomputed with the strict method. Applies only "
                "to ZeGrid ACTIVE with GPU, when the external prepare-once "
                "processing is admitted, with a global gauge, Kappa-Sigma "
                "rejection and the mean. In other cases the strict computation "
                "is used and the log says why. The weight sum may differ by a "
                "tiny rounding. A run started with this option must be resumed "
                "with it, and conversely. On a GPU failure the run stops "
                "instead of falling back to the CPU.",
            )
        )
        layout.addRow(gpu_native)
        self._zegrid_gpu_native_checkbox = gpu_native

        budget_label = QLabel(
            self._tr(
                "qt_field_zegrid_store_budget_label",
                "Durable store budget (bytes)",
            )
        )
        budget_edit = QLineEdit()
        budget_edit.setPlaceholderText(
            self._tr("qt_field_zegrid_store_budget_placeholder", "engine default")
        )
        budget_tip = self._tr(
            "qt_field_zegrid_store_budget_tip",
            "Exact disk budget for the ZeGrid durable store, in bytes. "
            "Example: 1 GiB = 1073741824; 6 GiB = 6442450944. The value is "
            "stored and transmitted exactly (no rounding, no clamping); values "
            "above 2 GiB are supported. Leave empty for the engine default.",
        )
        budget_label.setToolTip(budget_tip)
        budget_edit.setToolTip(budget_tip)
        try:
            budget_label.setBuddy(budget_edit)
        except Exception:
            pass
        layout.addRow(budget_label, budget_edit)
        self._zegrid_store_budget_label = budget_label
        self._zegrid_store_budget_edit = budget_edit

        # ZM-ZEGRID-M6-QT-STOP-RESUME: explicit opt-in checkpoint saving, and
        # the deterministic store used by BOTH first-run commits and resume.
        # Default OFF; the engine/CLI defaults are untouched (a store is opened
        # only when this GUI resolves a store directory for the run).
        save_checkpoints = QCheckBox(
            self._tr(
                "qt_field_zegrid_save_checkpoints_label",
                "Save resumable checkpoints during the run",
            )
        )
        save_checkpoints.setToolTip(
            self._tr(
                "qt_field_zegrid_save_checkpoints_tip",
                "Commits each completed ZeGrid cell to a durable store as the "
                "run progresses, so Stop and Save Progress can stop at a safe "
                "boundary and a later restart can Resume without recomputing "
                "committed cells. Off by default. This does not change other "
                "modes.",
            )
        )
        layout.addRow(save_checkpoints)
        self._zegrid_save_checkpoints_checkbox = save_checkpoints

        store_label = QLabel(
            self._tr(
                "qt_field_zegrid_checkpoint_store_label",
                "Checkpoint store folder",
            )
        )
        store_edit = QLineEdit()
        store_edit.setPlaceholderText(
            self._tr(
                "qt_field_zegrid_checkpoint_store_placeholder",
                "empty = <output folder>/zegrid-durable",
            )
        )
        store_tip = self._tr(
            "qt_field_zegrid_checkpoint_store_tip",
            "Folder that holds ZeGrid run generations and their committed "
            "cells. Leave empty for a deterministic default inside the "
            "selected output folder. An existing folder with resumable runs is "
            "discovered on start and offered for Resume; invalid, mismatched "
            "or active stores are refused by the engine, never blessed here.",
        )
        store_label.setToolTip(store_tip)
        store_edit.setToolTip(store_tip)
        try:
            store_label.setBuddy(store_edit)
        except Exception:
            pass
        layout.addRow(store_label, store_edit)
        self._zegrid_checkpoint_store_label = store_label
        self._zegrid_checkpoint_store_edit = store_edit

        checkpoint_info = QLabel("")
        checkpoint_info.setWordWrap(True)
        checkpoint_info.setStyleSheet("color: #555555; font-size: 11px;")
        layout.addRow(QLabel(""), checkpoint_info)
        self._zegrid_checkpoint_info_label = checkpoint_info

        # ZM-ZEGRID-GAUGE-IMPORT-GUI: compact opt-in block. Default OFF; the
        # engine (a757f8b) verifies the artifact deeply, so the GUI only asks
        # for the two files and pre-checks readability.
        gauge_import_check = QCheckBox(
            self._tr(
                "qt_field_zegrid_gauge_import_label",
                "Import an existing gauge artifact (fresh run)",
            )
        )
        gauge_import_check.setToolTip(
            self._tr(
                "qt_field_zegrid_gauge_import_tip",
                "Reuse the global photometric gauge computed by another run "
                "instead of recomputing it (hours on a 20k-frame corpus). The "
                "origin must use the SAME frames (ids and content), canvas and "
                "photometric parameters; the halo and layout MAY differ. The "
                "output folder must be NEW. Off by default.",
            )
        )
        layout.addRow(gauge_import_check)
        self._zegrid_gauge_import_checkbox = gauge_import_check

        gauge_import_label = QLabel(
            self._tr("qt_field_zegrid_gauge_import_path_label", "Gauge artifact (gauge.json)")
        )
        gauge_import_edit = QLineEdit()
        gauge_import_edit.setPlaceholderText(
            self._tr("qt_field_zegrid_gauge_import_path_placeholder", "path to gauge.json")
        )
        gauge_import_browse = QPushButton(self._tr("qt_browse", "Browse…"))
        gauge_import_row = QWidget()
        gauge_import_row_layout = QHBoxLayout(gauge_import_row)
        gauge_import_row_layout.setContentsMargins(0, 0, 0, 0)
        gauge_import_row_layout.addWidget(gauge_import_edit, 1)
        gauge_import_row_layout.addWidget(gauge_import_browse, 0)
        try:
            gauge_import_label.setBuddy(gauge_import_edit)
        except Exception:
            pass
        layout.addRow(gauge_import_label, gauge_import_row)
        self._zegrid_gauge_import_label = gauge_import_label
        self._zegrid_gauge_import_edit = gauge_import_edit
        self._zegrid_gauge_import_browse = gauge_import_browse

        gauge_origin_label = QLabel(
            self._tr("qt_field_zegrid_gauge_origin_label", "Origin run identity (run.json)")
        )
        gauge_origin_edit = QLineEdit()
        gauge_origin_edit.setPlaceholderText(
            self._tr("qt_field_zegrid_gauge_origin_placeholder", "path to the origin run.json")
        )
        gauge_origin_browse = QPushButton(self._tr("qt_browse", "Browse…"))
        gauge_origin_row = QWidget()
        gauge_origin_row_layout = QHBoxLayout(gauge_origin_row)
        gauge_origin_row_layout.setContentsMargins(0, 0, 0, 0)
        gauge_origin_row_layout.addWidget(gauge_origin_edit, 1)
        gauge_origin_row_layout.addWidget(gauge_origin_browse, 0)
        try:
            gauge_origin_label.setBuddy(gauge_origin_edit)
        except Exception:
            pass
        layout.addRow(gauge_origin_label, gauge_origin_row)
        self._zegrid_gauge_origin_label = gauge_origin_label
        self._zegrid_gauge_origin_edit = gauge_origin_edit
        self._zegrid_gauge_origin_browse = gauge_origin_browse

        gauge_import_help = QLabel(
            self._tr(
                "qt_field_zegrid_gauge_import_help",
                "The origin must share the frames, canvas and photometric "
                "parameters. Halo and layout may differ. Use a NEW output folder.",
            )
        )
        gauge_import_help.setWordWrap(True)
        gauge_import_help.setStyleSheet("color: #555555; font-size: 11px;")
        layout.addRow(QLabel(""), gauge_import_help)
        self._zegrid_gauge_import_help = gauge_import_help

        def _browse_gauge_artifact():
            path, _ = QFileDialog.getOpenFileName(
                self,
                self._tr("qt_field_zegrid_gauge_import_path_label", "Gauge artifact (gauge.json)"),
                str(Path(gauge_import_edit.text() or ".").expanduser()),
                "JSON (*.json);;All files (*)",
            )
            if path:
                gauge_import_edit.setText(path)
                self._on_zegrid_policy_text_edited(
                    "zegrid_gauge_import_path", user_edit=True
                )

        def _browse_gauge_origin():
            path, _ = QFileDialog.getOpenFileName(
                self,
                self._tr("qt_field_zegrid_gauge_origin_label", "Origin run identity (run.json)"),
                str(Path(gauge_origin_edit.text() or ".").expanduser()),
                "JSON (*.json);;All files (*)",
            )
            if path:
                gauge_origin_edit.setText(path)
                self._on_zegrid_policy_text_edited(
                    "zegrid_gauge_origin_run_json", user_edit=True
                )

        gauge_import_browse.clicked.connect(_browse_gauge_artifact)  # type: ignore[arg-type]
        gauge_origin_browse.clicked.connect(_browse_gauge_origin)  # type: ignore[arg-type]

        self._config_fields["zegrid_gauge_import_enabled"] = {
            "kind": "checkbox",
            "widget": gauge_import_check,
            "type": bool,
        }
        self._config_fields["zegrid_gauge_import_path"] = {
            "kind": "line_edit",
            "widget": gauge_import_edit,
            "type": str,
            "value_getter": lambda: (gauge_import_edit.text().strip() or None),
        }
        self._config_fields["zegrid_gauge_origin_run_json"] = {
            "kind": "line_edit",
            "widget": gauge_origin_edit,
            "type": str,
            "value_getter": lambda: (gauge_origin_edit.text().strip() or None),
        }
        gauge_import_check.toggled.connect(  # type: ignore[arg-type]
            lambda _checked=None: self._on_zegrid_gauge_import_toggled()
        )
        gauge_import_edit.textEdited.connect(
            lambda _text=None: self._on_zegrid_policy_text_edited(
                "zegrid_gauge_import_path", user_edit=True
            )
        )
        gauge_origin_edit.textEdited.connect(
            lambda _text=None: self._on_zegrid_policy_text_edited(
                "zegrid_gauge_origin_run_json", user_edit=True
            )
        )

        # Persisted values are restored EXPLICITLY here (additive keys; absent
        # keys mean disabled/empty, never a silently reused path).
        _cfg_gauge_enabled = bool(
            self.config.get("zegrid_gauge_import_enabled", False)
        )
        gauge_import_check.setChecked(_cfg_gauge_enabled)
        gauge_import_edit.setText(
            str(self.config.get("zegrid_gauge_import_path") or "")
        )
        gauge_origin_edit.setText(
            str(self.config.get("zegrid_gauge_origin_run_json") or "")
        )
        self._apply_zegrid_gauge_import_control_state()

        # ZM-WCS-REUSE-R7: coordinate reuse is the engine's DEFAULT policy for
        # the ZeGrid gauge, with a technical opt-out through the
        # ZEMOSAIC_ZEGRID_WCS_REUSE environment variable. There is deliberately
        # NO GUI control and NO persisted preference here.

        # ZM-GAUGE-SWAP-G2b: opt-in bounded gauge-swap credit. EXECUTION-ONLY:
        # it can never finance the stack/cache/assembly/export and never changes
        # the science, the identity or the durable stores. Linux-only; on any
        # other platform the control stays visible but DISABLED with the reason
        # spelled out on the same row (never a silently ignored checkbox).
        gauge_swap_check = QCheckBox(
            self._tr(
                "qt_field_zegrid_gauge_memory_policy_label",
                "Autoriser un secours swap limité pour la jauge ; peut ralentir ; "
                "aucun crédit pour le stack",
            )
        )
        gauge_swap_tip = self._tr(
            "qt_field_zegrid_gauge_memory_policy_tip",
            "Off (default): the gauge must fit host RAM, exactly as before. On: "
            "a bounded share of the effective disk swap (never more than 90 % "
            "of it) may finance the ONE gauge worker, so a fresh gauge that "
            "does not fit RAM can still run — slower. No credit is ever given "
            "to the stack, the cache, the assembly or the export. No effect "
            "outside an ACTIVE-CPU run that computes a FRESH global gauge: the "
            "GPU backend, a restored or imported gauge and a per-cell gauge "
            "stay strictly RAM-only. Turning it off again is strictly RAM-only "
            "and never touches the durable stores.",
        )
        gauge_swap_check.setToolTip(gauge_swap_tip)
        layout.addRow(gauge_swap_check)
        self._zegrid_gauge_swap_checkbox = gauge_swap_check
        self._zegrid_gauge_swap_tip = gauge_swap_tip

        gauge_swap_note = QLabel("")
        gauge_swap_note.setWordWrap(True)
        gauge_swap_note.setStyleSheet("color: #555555; font-size: 11px;")
        layout.addRow(QLabel(""), gauge_swap_note)
        self._zegrid_gauge_swap_note = gauge_swap_note

        self._config_fields["zegrid_gauge_memory_policy"] = {
            "kind": "checkbox",
            "widget": gauge_swap_check,
            "type": str,
            # The checkbox maps to the CLOSED enum, never to a boolean: the
            # persisted config keeps an explicit, re-validated token.
            "value_getter": lambda: (
                _GAUGE_SWAP_POLICY_BOUNDED_SWAP
                if gauge_swap_check.isChecked()
                else _GAUGE_SWAP_POLICY_RAM_ONLY
            ),
        }
        _cfg_gauge_swap = str(
            self.config.get("zegrid_gauge_memory_policy", _GAUGE_SWAP_POLICY_RAM_ONLY)
            or _GAUGE_SWAP_POLICY_RAM_ONLY
        ).strip().lower()
        gauge_swap_check.setChecked(
            _cfg_gauge_swap == _GAUGE_SWAP_POLICY_BOUNDED_SWAP
        )
        gauge_swap_check.toggled.connect(  # type: ignore[arg-type]
            lambda _checked=None: self._on_zegrid_gauge_memory_policy_toggled()
        )
        self._apply_zegrid_gauge_swap_control_state()

        gauge_label = QLabel(
            self._tr("qt_field_zegrid_cell_gauge_label", "Cell gauge mode")
        )
        gauge_combo = QComboBox()
        gauge_combo.setEditable(False)
        gauge_combo.setInsertPolicy(QComboBox.NoInsert)
        for _token, _key, _fallback in self._ZEGRID_GAUGE_OPTIONS:
            gauge_combo.addItem(self._tr(_key, _fallback), _token)
        gauge_tip = self._tr(
            "qt_field_zegrid_cell_gauge_tip",
            "'Engine default' is the absent-value sentinel (None); it currently "
            "resolves to the engine's auto strategy but is stored distinctly. "
            "'Auto (explicit)' stores the literal token 'auto'. Both use one "
            "global gauge when it serves every cell and otherwise switch the "
            "whole run to per-cell gauges. 'Global' forces the single-gauge "
            "path; 'Per cell' forces each cell to self-anchor. No choice is "
            "rewritten to None or to a blank/default here.",
        )
        gauge_label.setToolTip(gauge_tip)
        gauge_combo.setToolTip(gauge_tip)
        try:
            gauge_label.setBuddy(gauge_combo)
        except Exception:
            pass
        layout.addRow(gauge_label, gauge_combo)
        self._zegrid_cell_gauge_label = gauge_label
        self._zegrid_cell_gauge_combo = gauge_combo

        layout_label = QLabel(
            self._tr("qt_field_zegrid_layout_label", "Layout (NXxNY)")
        )
        layout_edit = QLineEdit()
        layout_edit.setPlaceholderText(
            self._tr("qt_field_zegrid_layout_placeholder", "empty = automatic")
        )
        layout_tip = self._tr(
            "qt_field_zegrid_layout_tip",
            "Pin the cell grid as NXxNY (for example 2x2) for a reproducible "
            "run. Leave empty to let the engine choose the RAM-adaptive layout. "
            "Width and height must be positive integers.",
        )
        layout_label.setToolTip(layout_tip)
        layout_edit.setToolTip(layout_tip)
        try:
            layout_label.setBuddy(layout_edit)
        except Exception:
            pass
        layout.addRow(layout_label, layout_edit)
        self._zegrid_layout_label = layout_label
        self._zegrid_layout_edit = layout_edit

        sip_label = QLabel(self._tr("qt_field_zegrid_sip_label", "SIP mode"))
        sip_combo = QComboBox()
        sip_combo.setEditable(False)
        sip_combo.setInsertPolicy(QComboBox.NoInsert)
        for _token, _key, _fallback in self._ZEGRID_SIP_OPTIONS:
            sip_combo.addItem(self._tr(_key, _fallback), _token)
        sip_tip = self._tr(
            "qt_field_zegrid_sip_tip",
            "Keep SIP applies the distortion coefficients correctly (default). "
            "Strip SIP falls back to legacy-consistent plain TAN handling and "
            "is only for compatibility with older results.",
        )
        sip_label.setToolTip(sip_tip)
        sip_combo.setToolTip(sip_tip)
        try:
            sip_label.setBuddy(sip_combo)
        except Exception:
            pass
        layout.addRow(sip_label, sip_combo)
        self._zegrid_sip_label = sip_label
        self._zegrid_sip_combo = sip_combo

        policy_error = QLabel("")
        policy_error.setWordWrap(True)
        policy_error.setStyleSheet("color: #b00020; font-size: 11px;")
        policy_error.setVisible(False)
        layout.addRow(QLabel(""), policy_error)
        self._zegrid_policy_error_label = policy_error

        self._config_fields["zegrid_resource_recovery_enabled"] = {
            "kind": "checkbox",
            "widget": recovery,
            "type": bool,
            "value_getter": self._zegrid_recovery_enabled_value,
        }
        self._config_fields["zegrid_resource_recovery_deadline_s"] = {
            "kind": "line_edit",
            "widget": deadline_edit,
            "type": float,
            "value_getter": self._zegrid_recovery_deadline_value,
        }
        self._config_fields["zegrid_durable_store_budget_bytes"] = {
            "kind": "line_edit",
            "widget": budget_edit,
            "type": int,
            "value_getter": self._zegrid_store_budget_value,
        }
        self._config_fields["zegrid_qt_save_checkpoints_enabled"] = {
            "kind": "checkbox",
            "widget": save_checkpoints,
            "type": bool,
        }
        self._config_fields["zegrid_gpu_percell_tiles"] = {
            "kind": "checkbox",
            "widget": gpu_percell,
            "type": bool,
        }
        self._config_fields["zegrid_gpu_native_reductions"] = {
            "kind": "checkbox",
            "widget": gpu_native,
            "type": bool,
        }
        self._config_fields["zegrid_durable_store_dir"] = {
            "kind": "line_edit",
            "widget": store_edit,
            "type": str,
            "value_getter": self._zegrid_checkpoint_store_value,
        }
        self._config_fields["zegrid_cell_gauge_mode"] = {
            "kind": "combobox",
            "widget": gauge_combo,
            "type": str,
            "value_getter": self._zegrid_gauge_combo_value,
        }
        self._config_fields["zegrid_layout"] = {
            "kind": "line_edit",
            "widget": layout_edit,
            "type": str,
            "value_getter": self._zegrid_layout_value,
        }
        self._config_fields["zegrid_sip_mode"] = {
            "kind": "combobox",
            "widget": sip_combo,
            "type": str,
            "value_getter": self._zegrid_sip_combo_value,
        }

        recovery.toggled.connect(self._on_zegrid_recovery_toggled)  # type: ignore[arg-type]
        gpu_percell.toggled.connect(
            lambda _checked=False: self._sync_config_key_from_widget(
                "zegrid_gpu_percell_tiles"
            )
        )
        gpu_native.toggled.connect(
            lambda _checked=False: self._sync_config_key_from_widget(
                "zegrid_gpu_native_reductions"
            )
        )
        deadline_edit.textEdited.connect(
            lambda _text=None: self._on_zegrid_policy_text_edited(
                "zegrid_resource_recovery_deadline_s", user_edit=True
            )
        )
        budget_edit.textEdited.connect(
            lambda _text=None: self._on_zegrid_policy_text_edited(
                "zegrid_durable_store_budget_bytes", user_edit=True
            )
        )
        layout_edit.textEdited.connect(
            lambda _text=None: self._on_zegrid_policy_text_edited(
                "zegrid_layout", user_edit=True
            )
        )
        deadline_edit.editingFinished.connect(
            lambda: self._on_zegrid_policy_text_edited(
                "zegrid_resource_recovery_deadline_s"
            )
        )
        budget_edit.editingFinished.connect(
            lambda: self._on_zegrid_policy_text_edited(
                "zegrid_durable_store_budget_bytes"
            )
        )
        layout_edit.editingFinished.connect(
            lambda: self._on_zegrid_policy_text_edited("zegrid_layout")
        )
        gauge_combo.currentIndexChanged.connect(
            lambda _=None: self._on_zegrid_policy_combo_changed(
                "zegrid_cell_gauge_mode"
            )
        )
        sip_combo.currentIndexChanged.connect(
            lambda _=None: self._on_zegrid_policy_combo_changed("zegrid_sip_mode")
        )

        save_checkpoints.toggled.connect(
            self._on_zegrid_save_checkpoints_toggled  # type: ignore[arg-type]
        )
        store_edit.textEdited.connect(
            lambda _text=None: self._on_zegrid_checkpoint_store_edited(
                user_edit=True
            )
        )
        store_edit.editingFinished.connect(
            lambda: self._on_zegrid_checkpoint_store_edited()
        )

        self._sync_zegrid_policy_from_config()
        self._apply_zegrid_policy_control_state()
        return group

    # ------------------------------------------------------------------
    # ZeGrid anti-checkerboard smoothing (ZM-ZEGRID-R53C)
    # ------------------------------------------------------------------
    _ZEGRID_HALO_ITEM_FALLBACKS = {
        8: "Fast / compatibility",
        16: "Light",
        32: "Moderate",
        64: "Recommended (default)",
        128: "Large gaps / very heterogeneous data",
        256: "Experimental",
    }

    def _zegrid_halo_item_label(self, value: int) -> str:
        fallback = self._ZEGRID_HALO_ITEM_FALLBACKS.get(value, str(value))
        text = self._tr(f"qt_zegrid_halo_opt_{int(value)}", fallback)
        return f"{int(value)} px — {text}"

    def _zegrid_halo_tooltip(self) -> str:
        return self._tr(
            "qt_field_zegrid_halo_tip",
            "Larger values make Cell transitions more progressive on "
            "heterogeneous acquisitions, but they raise processing time, disk "
            "and memory use. They do NOT remove gradients already present in "
            "the images. Values are output-canvas pixels. 64 px is the "
            "recommended default; 256 px is experimental.",
        )

    def _zegrid_halo_invalid_message(self, raw_value: Any) -> str:
        template = self._tr(
            "qt_zegrid_halo_invalid_value",
            "Invalid ZeGrid anti-checkerboard smoothing value {value}. "
            "Allowed values: {allowed}. Select a valid value before starting a run.",
        )
        try:
            return template.format(
                value=repr(raw_value),
                allowed=", ".join(str(v) for v in ZEGRID_HALO_ALLOWED_PX),
            )
        except Exception:
            return str(template)

    # ------------------------------------------------------------------
    # ZeGrid scheduler mode (ZM-ZEGRID-R55-E3)
    # ------------------------------------------------------------------
    _ZEGRID_SCHEDULER_ITEM_FALLBACKS = {
        "legacy": "Standard (legacy)",
        "observe": "Observe only (records predictions)",
        "active": "Active — experimental beta",
    }

    def _zegrid_scheduler_item_label(self, mode: str) -> str:
        fallback = self._ZEGRID_SCHEDULER_ITEM_FALLBACKS.get(str(mode), str(mode))
        return self._tr(f"qt_zegrid_scheduler_opt_{mode}", fallback)

    def _zegrid_scheduler_tooltip(self) -> str:
        return self._tr(
            "qt_field_zegrid_scheduler_tip",
            "Choose how the ZeGrid engine schedules cell stacking. "
            "'Standard (legacy)' is the historical, fully supported path. "
            "'Observe only' records a predicted R55 plan without changing "
            "execution. 'Active' is the default beta path that grants "
            "execution authority to the R55 plan; it does NOT enable the GPU "
            "by itself — the GPU toggle must also be enabled. Active was "
            "qualified on a synthetic 5,000-image corpus, one cell, bounded "
            "profile, on GPU, with no fallback, and makes no speed promise.",
        )

    def _zegrid_scheduler_invalid_message(self, raw_value: Any) -> str:
        template = self._tr(
            "qt_zegrid_scheduler_invalid_value",
            "Invalid ZeGrid scheduler value {value}. Allowed values: {allowed}. "
            "Select a valid value before starting a run.",
        )
        try:
            return template.format(
                value=repr(raw_value),
                allowed=", ".join(zsched.MODES),
            )
        except Exception:
            return str(template)

    def _zegrid_scheduler_combo_value(self) -> Any:
        """Return the exact valid token, or preserve an invalid raw config value."""
        combo = getattr(self, "_zegrid_scheduler_combo", None)
        if combo is not None:
            data = combo.currentData()
            if isinstance(data, str):
                try:
                    return zsched.normalize_scheduler_mode(data)
                except zsched.InvalidSchedulerMode:
                    pass
        return self.config.get("zegrid_scheduler_mode", zsched.DEFAULT_MODE)

    def _sync_zegrid_scheduler_combo_from_config(self) -> bool:
        """Select the config value when valid; keep an invalid value untouched."""
        combo = getattr(self, "_zegrid_scheduler_combo", None)
        if combo is None:
            return False
        raw_value = self.config.get("zegrid_scheduler_mode", zsched.DEFAULT_MODE)
        try:
            value = zsched.normalize_scheduler_mode(raw_value)
        except (zsched.InvalidSchedulerMode, TypeError, ValueError):
            combo.blockSignals(True)
            try:
                combo.setCurrentIndex(-1)
            finally:
                combo.blockSignals(False)
            combo.setProperty("zegrid_scheduler_invalid", True)
            self._update_zegrid_scheduler_warning()
            return False
        index = combo.findData(value)
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(index if index >= 0 else -1)
        finally:
            combo.blockSignals(False)
        combo.setProperty("zegrid_scheduler_invalid", False)
        self.config["zegrid_scheduler_mode"] = str(value)
        self._update_zegrid_scheduler_warning()
        return True

    def _on_zegrid_scheduler_selection_changed(self) -> None:
        combo = getattr(self, "_zegrid_scheduler_combo", None)
        if combo is None:
            return
        data = combo.currentData()
        if not isinstance(data, str):
            # The transient "invalid" index (-1) must not overwrite the raw
            # invalid config value; a real selection is required to clear it.
            return
        try:
            value = zsched.normalize_scheduler_mode(data)
        except zsched.InvalidSchedulerMode:
            return
        self.config["zegrid_scheduler_mode"] = str(value)
        combo.setProperty("zegrid_scheduler_invalid", False)
        self._update_zegrid_scheduler_warning()

    def _update_zegrid_scheduler_warning(self) -> None:
        warning = getattr(self, "_zegrid_scheduler_warning", None)
        if warning is None:
            return
        combo = getattr(self, "_zegrid_scheduler_combo", None)
        selected = combo.currentData() if combo is not None else None
        try:
            warning.setVisible(selected == zsched.MODE_ACTIVE)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # ZeGrid run policy helpers (ZM-ZEGRID-M6-QT-POLICY)
    # ------------------------------------------------------------------
    @staticmethod
    def _zegrid_combo_index_for_data(combo: QComboBox, value: Any) -> int:
        for index in range(combo.count()):
            data = combo.itemData(index)
            if value is None:
                if data is None:
                    return index
            elif data == value:
                return index
        return -1

    @staticmethod
    def _parse_zegrid_layout_text(value: Any) -> tuple[int, int] | None:
        """Parse ``NXxNY`` exactly like the engine, requiring positive dims.

        ``None``/empty -> ``None`` (automatic layout). Raises ``ValueError`` for
        anything unparseable or non-positive; nothing is rounded or dropped.
        """
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError(f"invalid pinned layout {value!r} (expected 'NXxNY')")
        text = str(value).strip()
        if not text:
            return None
        for separator in ("x", "X", "*", ","):
            if separator in text:
                parts = text.split(separator)
                if len(parts) == 2:
                    try:
                        nx, ny = int(parts[0]), int(parts[1])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"invalid pinned layout {value!r} (expected 'NXxNY')"
                        ) from exc
                    if nx <= 0 or ny <= 0:
                        raise ValueError(
                            f"invalid pinned layout {value!r} (dimensions must be > 0)"
                        )
                    return nx, ny
        raise ValueError(f"invalid pinned layout {value!r} (expected 'NXxNY')")

    def _zegrid_recovery_enabled_value(self) -> Any:
        invalid = getattr(self, "_zegrid_policy_invalid_values", {})
        if "zegrid_resource_recovery_enabled" in invalid:
            return invalid["zegrid_resource_recovery_enabled"]
        checkbox = getattr(self, "_zegrid_recovery_checkbox", None)
        if checkbox is None:
            return self.config.get("zegrid_resource_recovery_enabled", False)
        return bool(checkbox.isChecked())

    def _zegrid_policy_raw_or_edited(self, key: str, getter):
        """Return the persisted raw value until the user deliberately edits it.

        Loading widgets, collecting, saving, changing mode/language or building
        an invocation is NOT an edit. This is what stops an invalid persisted
        JSON type (for example ``"12.5"``) from being silently repaired into a
        valid float/int.
        """
        edited = getattr(self, "_zegrid_policy_edited_keys", set())
        raw_values = getattr(self, "_zegrid_policy_raw_values", {})
        if key not in edited and key in raw_values:
            return raw_values[key]
        return getter()

    def _zegrid_recovery_deadline_value(self) -> Any:
        key = "zegrid_resource_recovery_deadline_s"

        def _typed():
            edit = getattr(self, "_zegrid_recovery_deadline_edit", None)
            if edit is None:
                return self.config.get(key)
            text = edit.text().strip()
            if not text:
                return None
            try:
                return float(text)
            except (TypeError, ValueError):
                # Keep the invalid raw text visible; the common validator refuses it.
                return text

        return self._zegrid_policy_raw_or_edited(key, _typed)

    def _zegrid_store_budget_value(self) -> Any:
        key = "zegrid_durable_store_budget_bytes"

        def _typed():
            edit = getattr(self, "_zegrid_store_budget_edit", None)
            if edit is None:
                return self.config.get(key)
            text = edit.text().strip()
            if not text:
                return None
            try:
                # Python ints are unbounded: multi-GiB budgets never overflow int32.
                return int(text, 10)
            except (TypeError, ValueError):
                return text

        return self._zegrid_policy_raw_or_edited(key, _typed)

    def _zegrid_gauge_combo_value(self) -> Any:
        combo = getattr(self, "_zegrid_cell_gauge_combo", None)
        if combo is None:
            return self.config.get("zegrid_cell_gauge_mode")
        index = combo.currentIndex()
        if index < 0:
            invalid = getattr(self, "_zegrid_policy_invalid_values", {})
            return invalid.get(
                "zegrid_cell_gauge_mode",
                self.config.get("zegrid_cell_gauge_mode"),
            )
        return combo.itemData(index)

    def _zegrid_layout_value(self) -> Any:
        key = "zegrid_layout"

        def _typed():
            edit = getattr(self, "_zegrid_layout_edit", None)
            if edit is None:
                return self.config.get(key)
            text = edit.text().strip()
            return text or None

        return self._zegrid_policy_raw_or_edited(key, _typed)

    def _zegrid_sip_combo_value(self) -> Any:
        combo = getattr(self, "_zegrid_sip_combo", None)
        if combo is None:
            return self.config.get("zegrid_sip_mode", "keep")
        index = combo.currentIndex()
        if index < 0:
            invalid = getattr(self, "_zegrid_policy_invalid_values", {})
            return invalid.get(
                "zegrid_sip_mode", self.config.get("zegrid_sip_mode", "keep")
            )
        return combo.itemData(index)

    # ------------------------------------------------------------------
    # ZeGrid durable checkpoint helpers (ZM-ZEGRID-M6-QT-STOP-RESUME)
    # ------------------------------------------------------------------
    # ZM-ZEGRID-VISIBLE-ARTIFACTS-20261031: new runs use the VISIBLE name.
    # The legacy dot-prefixed directory is DISCOVERED read-only (never moved,
    # renamed or deleted) so an existing run keeps resuming.
    ZEGRID_DEFAULT_STORE_DIRNAME = "zegrid-durable"
    ZEGRID_LEGACY_STORE_DIRNAME = ".zegrid-durable"

    def _zegrid_checkpoint_store_value(self) -> Any:
        edit = getattr(self, "_zegrid_checkpoint_store_edit", None)
        if edit is None:
            return self.config.get("zegrid_durable_store_dir")
        text = edit.text().strip()
        return text or None

    def _zegrid_save_checkpoints_enabled(self) -> bool:
        checkbox = getattr(self, "_zegrid_save_checkpoints_checkbox", None)
        if checkbox is None:
            return bool(self.config.get("zegrid_qt_save_checkpoints_enabled", False))
        return bool(checkbox.isChecked())

    def _zegrid_checkpoint_store_root(self, output_dir: Any = None) -> str | None:
        """Deterministic store root: explicit folder else <output>/zegrid-durable.

        Pure path resolution: nothing is created or read here.
        """
        explicit = self.config.get("zegrid_durable_store_dir")
        if isinstance(explicit, str) and explicit.strip():
            return str(Path(explicit).expanduser())
        output = output_dir if output_dir is not None else self.config.get("output_dir")
        if not output:
            return None
        try:
            return str(Path(str(output)).expanduser() / self.ZEGRID_DEFAULT_STORE_DIRNAME)
        except Exception:
            return None

    def _zegrid_store_discovery_root(self, output_dir: Any = None) -> str | None:
        """The store root to DISCOVER runs in: visible first, legacy fallback.

        New runs always write ``zegrid-durable``. An existing legacy
        ``.zegrid-durable`` directory is only READ (never moved, renamed or
        deleted) so an existing durable run keeps resuming.
        """
        visible = self._zegrid_checkpoint_store_root(output_dir)
        if visible is None:
            return None
        try:
            if Path(visible).is_dir():
                return visible
        except OSError:
            return visible
        output = (
            output_dir if output_dir is not None else self.config.get("output_dir")
        )
        if not output:
            return visible
        try:
            legacy = (
                Path(str(output)).expanduser()
                / self.ZEGRID_LEGACY_STORE_DIRNAME
            )
        except Exception:
            return visible
        try:
            if legacy.is_dir():
                return str(legacy)
        except OSError:
            return visible
        return visible

    def _zegrid_generic_resume_intent(self) -> str:
        """Effective GENERIC resume intent for THIS launch (``auto`` | ``off``).

        The product's generic ``resume`` key (``off``/``auto``/``force``) is the
        user-visible resume promise. For an effective ZeGrid launch it must never
        be contradicted by a ``zegrid_resume_mode=never`` + no-store transport.
        Unknown values are treated as ``off`` exactly like the worker's own
        ``_normalize_resume_mode``; ``force`` is a non-off resume request and is
        honoured as ``auto`` on ZeGrid (there is no ZeGrid force mode).
        """
        try:
            token = str(self.config.get("resume")).strip().lower()
        except Exception:
            return "off"
        return "auto" if token in ("auto", "force") else "off"

    def _validate_zegrid_resume_intent_for_start(self) -> bool:
        """Refuse a resume promise the effective launch cannot keep.

        Runs BEFORE the capability freeze and before any worker spawn. Criterion:
        a user-visible generic resume request on an effective ZeGrid launch must
        either be honoured as durable recovery or be refused with an actionable
        message; it is NEVER silently downgraded to a fresh/non-resumable run.
        """
        if self._selected_processing_mode() != "zegrid":
            return True
        intent = self._zegrid_generic_resume_intent()
        if intent == "off":
            return True
        raw_scheduler = self.config.get(
            "zegrid_scheduler_mode", zsched.DEFAULT_MODE
        )
        try:
            scheduler_mode = zsched.normalize_scheduler_mode(raw_scheduler)
        except Exception:
            scheduler_mode = str(raw_scheduler)
        if scheduler_mode == zsched.MODE_ACTIVE:
            return True
        return self._refuse_zegrid_launch(
            self._tr(
                "qt_zegrid_resume_needs_active",
                "Resume was requested (resume={intent}) for ZeGrid, but the "
                "effective ZeGrid scheduler is {scheduler!r}. Durable "
                "checkpoint resume and crash recovery require the 'active' "
                "scheduler. Nothing was started. Set the ZeGrid scheduler to "
                "'active', or set resume=off if you accept a non-resumable run.",
            ).format(intent=intent, scheduler=scheduler_mode)
        )

    def _effective_zegrid_transport(self) -> Dict[str, Any]:
        """The ONE per-launch ZeGrid transport (snapshot and worker agree).

        ``_snapshot_for_run`` and ``_build_worker_invocation`` BOTH consume this
        method, so the run snapshot can never claim a different store/resume/stop
        capability than the child actually receives.

        A durable capability always carries a store (explicit or deterministic
        under the output folder). A non-durable capability always transports
        ``never`` with NO store, so a child can never discover one the GUI
        refused.
        """
        capability = getattr(self, "_pending_stop_capability", None)
        plan = getattr(self, "_pending_zegrid_resume", None)
        if capability is None:
            # Direct/internal caller outside ``_start_processing``: keep the
            # historical transport rule (ZeGrid => durable-capable). An explicit
            # per-launch plan is authoritative even on a partial caller object.
            durable = isinstance(plan, dict) or (
                self._selected_processing_mode() == "zegrid"
            )
        else:
            durable = capability == self.STOP_CAPABILITY_ZEGRID_DURABLE
        if durable and isinstance(plan, dict):
            store_dir = plan.get("store_dir")
            mode = plan.get("mode")
            run_id = plan.get("run_id")
        elif durable:
            store_dir = self.config.get("zegrid_durable_store_dir")
            mode = self.config.get("zegrid_resume_mode")
            run_id = self.config.get("zegrid_resume_run_id")
        else:
            store_dir, mode, run_id = None, "never", None

        # ZM-550-GUI-LAUNCH-PROFILE: the per-launch Assembly profile (frozen
        # (strategy, relative_photometry)) crosses the SAME transport boundary.
        launch_profile = getattr(self, "_pending_zegrid_launch_profile", None)
        if (
            self._selected_processing_mode() == "zegrid"
            and isinstance(launch_profile, dict)
        ):
            photometric_strategy = launch_profile.get(
                "zegrid_photometric_strategy", "legacy"
            )
            relative_photometry = launch_profile.get(
                "zegrid_relative_photometry", False
            )
        else:
            photometric_strategy = "legacy"
            relative_photometry = False

        return {
            "zegrid_stop_capability": (
                self.STOP_CAPABILITY_ZEGRID_DURABLE
                if durable
                else self.STOP_CAPABILITY_LEGACY_GRACEFUL
            ),
            "zegrid_durable_store_dir": store_dir,
            "zegrid_resume_mode": mode,
            "zegrid_resume_run_id": run_id,
            "zegrid_photometric_strategy": photometric_strategy,
            "zegrid_relative_photometry": relative_photometry,
            # ZM-ZEGRID-GAUGE-IMPORT-GUI: the ONE transport the worker kwargs
            # and the snapshot both consume. None = toggle OFF => no key sent.
            "zegrid_gauge_import": self._gauge_import_transport(),
            "resume": (
                self._zegrid_generic_resume_intent()
                if self._selected_processing_mode() == "zegrid"
                else self.config.get("resume")
            ),
        }

    def _resolve_stop_capability(self) -> str:
        """Resolve the ONE stop capability of this launch (no side effects).

        Runs AFTER the effective processing mode and scheduler were validated and
        BEFORE resume preflight/spawn. It never reads, creates or mutates the
        durable store: it only decides which capability the run owns.

        ``ZEGRID_DURABLE`` requires effective mode ZeGrid, an explicit/effective
        scheduler ``active``, AND a durable promise: checkpoint saving ON **or**
        a non-off generic resume intent (``resume=auto``/``force``). The generic
        resume promise is a user-visible contract, so it makes the launch
        durable instead of being silently transported as ``never`` with no
        store. Any other combination (Classic/SDS/existing-master, ZeGrid
        legacy/observe, ZeGrid active with checkpoints OFF and resume off) is
        ``LEGACY_GRACEFUL``.
        """
        if self._selected_processing_mode() != "zegrid":
            return self.STOP_CAPABILITY_LEGACY_GRACEFUL
        raw_scheduler = self.config.get(
            "zegrid_scheduler_mode", zsched.DEFAULT_MODE
        )
        try:
            scheduler_mode = zsched.normalize_scheduler_mode(raw_scheduler)
        except Exception:
            # Validation already refused an invalid value for a ZeGrid start;
            # never grant a durable capability on an unproven scheduler.
            return self.STOP_CAPABILITY_LEGACY_GRACEFUL
        if scheduler_mode != zsched.MODE_ACTIVE:
            return self.STOP_CAPABILITY_LEGACY_GRACEFUL
        if (
            not self._zegrid_save_checkpoints_enabled()
            and self._zegrid_generic_resume_intent() == "off"
        ):
            return self.STOP_CAPABILITY_LEGACY_GRACEFUL
        return self.STOP_CAPABILITY_ZEGRID_DURABLE

    def _pending_capability_is_durable(self) -> bool:
        capability = getattr(self, "_pending_stop_capability", None)
        if capability is not None:
            return capability == self.STOP_CAPABILITY_ZEGRID_DURABLE
        # Historic/manual state: the old flag only ever meant a ZeGrid run.
        return bool(getattr(self, "_pending_run_is_zegrid", False))

    def _active_capability_is_durable(self) -> bool:
        capability = getattr(self, "_active_stop_capability", None)
        if capability is not None:
            return capability == self.STOP_CAPABILITY_ZEGRID_DURABLE
        # Historic/manual state: the old flag only ever meant a ZeGrid run.
        return bool(getattr(self, "_active_run_is_zegrid", False))

    def _log_stop_capability(self, capability: str) -> None:
        """Make the effective capability explicit (never silently rewritten)."""
        if self._selected_processing_mode() != "zegrid":
            return
        raw_scheduler = self.config.get(
            "zegrid_scheduler_mode", zsched.DEFAULT_MODE
        )
        try:
            scheduler_mode = zsched.normalize_scheduler_mode(raw_scheduler)
        except Exception:
            scheduler_mode = str(raw_scheduler)
        checkpoints_on = self._zegrid_save_checkpoints_enabled()
        if capability == self.STOP_CAPABILITY_ZEGRID_DURABLE:
            self._append_log(
                self._tr(
                    "qt_zegrid_capability_durable",
                    "ZeGrid stop capability: durable (scheduler=active, "
                    "checkpoint saving {state}, resume intent {intent}). Stop "
                    "and Save waits for the engine's acknowledged safe boundary "
                    "before claiming the run is resumable; crash recovery after "
                    "a worker exit is available from the durable store.",
                ).format(
                    state="ON" if checkpoints_on else "OFF",
                    intent=self._zegrid_generic_resume_intent(),
                ),
                level="info",
            )
            return
        if scheduler_mode != zsched.MODE_ACTIVE:
            self._append_log(
                self._tr(
                    "qt_zegrid_capability_non_durable_scheduler",
                    "ZeGrid stop capability: graceful (scheduler={scheduler}, "
                    "checkpoint saving {state}). Durable ZeGrid resume requires "
                    "scheduler 'active'; this run uses the existing graceful "
                    "stop, writes no durable checkpoint and is never reported as "
                    "saved/resumable. CRASH RECOVERY AFTER A WORKER EXIT IS "
                    "UNAVAILABLE for this run.",
                ).format(
                    scheduler=scheduler_mode,
                    state="ON" if checkpoints_on else "OFF",
                ),
                level="warning",
            )
            return
        self._append_log(
            self._tr(
                "qt_zegrid_capability_non_durable_checkpoints",
                "ZeGrid stop capability: graceful (scheduler=active, checkpoint "
                "saving OFF, resume intent off). No durable store is used and "
                "the stop is never reported as saved/resumable. CRASH RECOVERY "
                "AFTER A WORKER EXIT IS UNAVAILABLE for this run: accepted "
                "cells exist only in memory and are lost when the worker exits.",
            ),
            level="warning",
        )

    def _on_zegrid_save_checkpoints_toggled(self, _checked: bool = False) -> None:
        self._sync_config_key_from_widget("zegrid_qt_save_checkpoints_enabled")
        self._refresh_zegrid_checkpoint_info()

    def _on_zegrid_checkpoint_store_edited(self, *, user_edit: bool = False) -> None:
        if user_edit:
            self._zegrid_policy_edited_keys.add("zegrid_durable_store_dir")
        self._sync_config_key_from_widget("zegrid_durable_store_dir")
        self._refresh_zegrid_checkpoint_info()

    def _refresh_zegrid_checkpoint_info(self) -> None:
        """Show the exact disks/budget the next ZeGrid run would use."""
        label = getattr(self, "_zegrid_checkpoint_info_label", None)
        if label is None:
            return
        if self._selected_processing_mode() != "zegrid":
            label.setText("")
            return
        output_dir = self.config.get("output_dir")
        store_root = self._zegrid_checkpoint_store_root(output_dir)
        enabled = self._zegrid_save_checkpoints_enabled()
        parts = [
            self._tr(
                "qt_zegrid_checkpoint_info_state",
                "Checkpoint saving: {state}",
            ).format(
                state=self._tr("qt_common_on", "ON")
                if enabled
                else self._tr("qt_common_off", "OFF")
            ),
            self._tr(
                "qt_zegrid_checkpoint_info_store",
                "Store: {path}",
            ).format(path=store_root or self._tr("qt_common_none", "(no output folder)")),
        ]
        budget = self.config.get("zegrid_durable_store_budget_bytes")
        parts.append(
            self._tr(
                "qt_zegrid_checkpoint_info_budget",
                "Store budget: {budget}",
            ).format(
                budget=(
                    str(budget)
                    if budget not in (None, "")
                    else self._tr("qt_zegrid_checkpoint_info_budget_default", "engine default")
                )
            )
        )
        # ZM-UNIFIED-STOP-SAVE-CAPABILITY (F): never let the checkbox imply a
        # durable resume the effective scheduler cannot provide. The persisted
        # legacy/observe value is shown and explained, never rewritten.
        try:
            scheduler_mode = zsched.normalize_scheduler_mode(
                self.config.get("zegrid_scheduler_mode", zsched.DEFAULT_MODE)
            )
        except Exception:
            scheduler_mode = None
        if enabled and scheduler_mode is not None and scheduler_mode != zsched.MODE_ACTIVE:
            parts.append(
                self._tr(
                    "qt_zegrid_checkpoint_not_durable",
                    "Durable resume unavailable with scheduler '{scheduler}': "
                    "no durable checkpoint is written and the graceful stop is "
                    "used. Select scheduler 'active' for durable resume.",
                ).format(scheduler=scheduler_mode)
            )
        try:
            if store_root and Path(store_root).exists():
                usage = self._zegrid_store_usage_text(store_root)
                if usage:
                    parts.append(usage)
        except Exception:
            pass
        try:
            label.setText(" | ".join(str(p) for p in parts))
        except Exception:
            label.setText("")

    @staticmethod
    def _zegrid_store_usage_text(store_root: str) -> str | None:
        """Best-effort READ-ONLY disk usage of an existing store folder."""
        try:
            total = 0
            files = 0
            for path in Path(store_root).rglob("*"):
                try:
                    if path.is_file():
                        total += int(path.stat().st_size)
                        files += 1
                except OSError:
                    continue
                if files > 20000:  # bounded scan; never a hard claim
                    return None
            mib = total / (1024 * 1024)
            return f"{mib:.1f} MiB / {files} file(s)"
        except Exception:
            return None

    def _sync_zegrid_policy_from_config(self) -> None:
        """Load all six widgets from config, keeping invalid raws visible."""
        invalid: dict[str, Any] = {}
        self._zegrid_policy_raw_values = {}
        self._zegrid_policy_edited_keys = set()
        recovery_raw = self.config.get("zegrid_resource_recovery_enabled", False)
        checkbox = getattr(self, "_zegrid_recovery_checkbox", None)
        if checkbox is not None:
            checkbox.blockSignals(True)
            try:
                if recovery_raw is None:
                    checkbox.setChecked(False)
                    checkbox.setProperty("zegrid_policy_invalid", False)
                elif isinstance(recovery_raw, bool):
                    checkbox.setChecked(recovery_raw)
                    checkbox.setProperty("zegrid_policy_invalid", False)
                else:
                    checkbox.setChecked(False)
                    checkbox.setProperty("zegrid_policy_invalid", True)
                    invalid["zegrid_resource_recovery_enabled"] = recovery_raw
            finally:
                checkbox.blockSignals(False)

        deadline_raw = self.config.get("zegrid_resource_recovery_deadline_s")
        self._zegrid_policy_raw_values[
            "zegrid_resource_recovery_deadline_s"
        ] = deadline_raw
        deadline_edit = getattr(self, "_zegrid_recovery_deadline_edit", None)
        if deadline_edit is not None:
            deadline_edit.setText("" if deadline_raw is None else str(deadline_raw))

        budget_raw = self.config.get("zegrid_durable_store_budget_bytes")
        self._zegrid_policy_raw_values[
            "zegrid_durable_store_budget_bytes"
        ] = budget_raw
        budget_edit = getattr(self, "_zegrid_store_budget_edit", None)
        if budget_edit is not None:
            budget_edit.setText("" if budget_raw is None else str(budget_raw))

        save_raw = self.config.get("zegrid_qt_save_checkpoints_enabled", False)
        if not isinstance(save_raw, bool):
            # Never coerce a persisted non-boolean into an enabled opt-in.
            save_raw = False
            invalid["zegrid_qt_save_checkpoints_enabled"] = True
        save_checkbox = getattr(self, "_zegrid_save_checkpoints_checkbox", None)
        if save_checkbox is not None:
            save_checkbox.blockSignals(True)
            try:
                save_checkbox.setChecked(bool(save_raw))
            finally:
                save_checkbox.blockSignals(False)

        percell_raw = self.config.get("zegrid_gpu_percell_tiles", False)
        if not isinstance(percell_raw, bool):
            percell_raw = False
            invalid["zegrid_gpu_percell_tiles"] = True
        percell_checkbox = getattr(self, "_zegrid_gpu_percell_checkbox", None)
        if percell_checkbox is not None:
            percell_checkbox.blockSignals(True)
            try:
                percell_checkbox.setChecked(bool(percell_raw))
            finally:
                percell_checkbox.blockSignals(False)

        # ZM-GPU-05-NATIVE-REDUCTIONS: sync the native checkbox from config;
        # a non-boolean persisted value is signalled invalid and treated OFF
        # (never coerced, never silently re-enabled).
        native_raw = self.config.get("zegrid_gpu_native_reductions", False)
        if not isinstance(native_raw, bool):
            native_raw = False
            invalid["zegrid_gpu_native_reductions"] = True
        native_checkbox = getattr(self, "_zegrid_gpu_native_checkbox", None)
        if native_checkbox is not None:
            native_checkbox.blockSignals(True)
            try:
                native_checkbox.setChecked(bool(native_raw))
            finally:
                native_checkbox.blockSignals(False)

        # ZM-550-GUI-LAUNCH-PROFILE: the relative-photometry checkbox and the
        # main-panel photometric-strategy control no longer exist. A legacy
        # persisted value (from an older zemosaic_config.json) can no longer be
        # fixed through the UI, so it is normalized back to the safe default
        # (OFF / "legacy") here — never signalled invalid, never re-enabled.
        self.config["zegrid_relative_photometry"] = False
        self.config["zegrid_photometric_strategy"] = "legacy"

        store_dir_raw = self.config.get("zegrid_durable_store_dir")
        store_edit = getattr(self, "_zegrid_checkpoint_store_edit", None)
        if store_edit is not None:
            store_edit.setText("" if store_dir_raw is None else str(store_dir_raw))

        self._refresh_zegrid_checkpoint_info()

        gauge_combo = getattr(self, "_zegrid_cell_gauge_combo", None)
        if gauge_combo is not None:
            gauge_raw = self.config.get("zegrid_cell_gauge_mode")
            gauge_index = (
                0
                if gauge_raw is None
                else self._zegrid_combo_index_for_data(gauge_combo, gauge_raw)
            )
            gauge_combo.blockSignals(True)
            try:
                gauge_combo.setCurrentIndex(gauge_index)
            finally:
                gauge_combo.blockSignals(False)
            gauge_combo.setProperty("zegrid_policy_invalid", gauge_index < 0)
            if gauge_index < 0:
                invalid["zegrid_cell_gauge_mode"] = gauge_raw

        layout_raw = self.config.get("zegrid_layout")
        self._zegrid_policy_raw_values["zegrid_layout"] = layout_raw
        layout_edit = getattr(self, "_zegrid_layout_edit", None)
        if layout_edit is not None:
            layout_edit.setText("" if layout_raw is None else str(layout_raw))

        sip_combo = getattr(self, "_zegrid_sip_combo", None)
        if sip_combo is not None:
            sip_raw = self.config.get("zegrid_sip_mode", "keep")
            if sip_raw is None:
                sip_raw = "keep"
            sip_index = self._zegrid_combo_index_for_data(sip_combo, sip_raw)
            sip_combo.blockSignals(True)
            try:
                sip_combo.setCurrentIndex(sip_index)
            finally:
                sip_combo.blockSignals(False)
            sip_combo.setProperty("zegrid_policy_invalid", sip_index < 0)
            if sip_index < 0:
                invalid["zegrid_sip_mode"] = sip_raw

        self._zegrid_policy_invalid_values = invalid
        self._refresh_zegrid_policy_invalid_state()

    def _refresh_zegrid_policy_invalid_state(self) -> None:
        """Surface every invalid value inline (no silent default substitution).

        The common validator is applied to the EFFECTIVE widget values, so an
        unedited persisted ``"12.5"`` remains invalid even though the text
        itself could be parsed as a float.
        """
        invalid_keys = set(getattr(self, "_zegrid_policy_invalid_values", {}))
        if _validate_zegrid_run_policy is not None:
            candidate = dict(self.config)
            candidate.update(
                {
                    "zegrid_resource_recovery_enabled": self._zegrid_recovery_enabled_value(),
                    "zegrid_resource_recovery_deadline_s": self._zegrid_recovery_deadline_value(),
                    "zegrid_durable_store_budget_bytes": self._zegrid_store_budget_value(),
                    "zegrid_cell_gauge_mode": self._zegrid_gauge_combo_value(),
                    "zegrid_layout": self._zegrid_layout_value(),
                    "zegrid_sip_mode": self._zegrid_sip_combo_value(),
                }
            )
            try:
                _validate_zegrid_run_policy(candidate)
            except ValueError as exc:
                message = str(exc)
                matched = False
                for key in _ZEGRID_RUN_POLICY_KEYS:
                    if key in message:
                        invalid_keys.add(key)
                        matched = True
                if not matched:
                    invalid_keys.add("zegrid_policy")
        try:
            self._parse_zegrid_layout_text(self._zegrid_layout_value())
        except ValueError:
            invalid_keys.add("zegrid_layout")

        label = getattr(self, "_zegrid_policy_error_label", None)
        if label is None:
            return
        if invalid_keys:
            template = self._tr(
                "qt_zegrid_policy_invalid_summary",
                "Invalid value(s): {keys}. Fix them in Advanced before starting "
                "a ZeGrid run; nothing is silently reset to a default.",
            )
            try:
                label.setText(template.format(keys=", ".join(sorted(invalid_keys))))
            except Exception:
                label.setText(str(template))
            label.setVisible(True)
        else:
            label.setText("")
            label.setVisible(False)

    def _on_zegrid_recovery_toggled(self, _checked: bool = False) -> None:
        invalid = getattr(self, "_zegrid_policy_invalid_values", {})
        invalid.pop("zegrid_resource_recovery_enabled", None)
        checkbox = getattr(self, "_zegrid_recovery_checkbox", None)
        if checkbox is not None:
            checkbox.setProperty("zegrid_policy_invalid", False)
        self._sync_config_key_from_widget("zegrid_resource_recovery_enabled")
        self._apply_zegrid_policy_control_state()
        self._refresh_zegrid_policy_invalid_state()

    def _on_zegrid_policy_text_edited(
        self, key: str, *, user_edit: bool = False
    ) -> None:
        if user_edit:
            # Only a real user edit authorises typed parsing; programmatic
            # setText (load, translation rebuild, tests) does not.
            self._zegrid_policy_edited_keys.add(key)
        self._sync_config_key_from_widget(key)
        self._refresh_zegrid_policy_invalid_state()

    def _on_zegrid_policy_combo_changed(self, key: str) -> None:
        invalid = getattr(self, "_zegrid_policy_invalid_values", {})
        invalid.pop(key, None)
        widget = self._config_fields.get(key, {}).get("widget")
        if widget is not None:
            widget.setProperty("zegrid_policy_invalid", False)
        self._sync_config_key_from_widget(key)
        self._refresh_zegrid_policy_invalid_state()

    def _on_zegrid_gauge_import_toggled(self) -> None:
        self._sync_config_key_from_widget("zegrid_gauge_import_enabled")
        self._apply_zegrid_gauge_import_control_state()

    def _apply_zegrid_gauge_import_control_state(self) -> None:
        checkbox = getattr(self, "_zegrid_gauge_import_checkbox", None)
        enabled = bool(checkbox is not None and checkbox.isChecked())
        for name in (
            "_zegrid_gauge_import_edit",
            "_zegrid_gauge_import_browse",
            "_zegrid_gauge_import_label",
            "_zegrid_gauge_origin_edit",
            "_zegrid_gauge_origin_browse",
            "_zegrid_gauge_origin_label",
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(enabled)

    def _on_zegrid_gauge_memory_policy_toggled(self) -> None:
        """Persist the checkbox as the closed enum token (never a bool)."""
        try:
            self._sync_config_key_from_widget("zegrid_gauge_memory_policy")
        except Exception:
            pass

    def _apply_zegrid_gauge_swap_control_state(self) -> None:
        """Enable the bounded gauge-swap opt-in only where it can take effect.

        Requirement (contract §10.4 U2): the control is disabled/masked on an
        unqualified platform WITH the reason visible, and its explanation also
        states why the policy has no effect outside an ACTIVE-CPU run with a
        fresh computed gauge (Q2). Unchecking it is strictly RAM-only and never
        touches the durable stores.
        """
        checkbox = getattr(self, "_zegrid_gauge_swap_checkbox", None)
        if checkbox is None:
            return
        supported = _zegrid_gauge_swap_platform_supported()
        tip = str(getattr(self, "_zegrid_gauge_swap_tip", "") or "")
        note = getattr(self, "_zegrid_gauge_swap_note", None)
        try:
            checkbox.setEnabled(bool(supported))
        except Exception:
            pass
        if supported:
            help_text = self._tr(
                "qt_field_zegrid_gauge_memory_policy_help",
                "Applies only to an ACTIVE ZeGrid CPU run that computes a fresh "
                "global gauge. A GPU backend, a restored or imported gauge and "
                "a per-cell gauge stay strictly RAM-only, and the stack, cache, "
                "assembly and export are never credited. Off = the historical "
                "RAM-only behaviour.",
            )
            if tip:
                try:
                    checkbox.setToolTip(tip)
                except Exception:
                    pass
        else:
            help_text = self._tr(
                "qt_field_zegrid_gauge_memory_policy_unsupported",
                "Not available on this platform ({platform}): the bounded "
                "gauge-swap credit is Linux-only. This run stays strictly "
                "RAM-only and nothing in the durable stores is changed.",
            ).format(platform=SYSTEM_NAME)
            try:
                checkbox.setToolTip(help_text)
            except Exception:
                pass
        if note is not None:
            try:
                note.setText(help_text)
            except Exception:
                pass

    def _effective_gauge_memory_policy(self) -> str:
        """The gauge memory policy THIS launch actually uses.

        The persisted value is the user's choice; the engine re-validates the
        closed enum. On a platform where the credit does not exist the
        EFFECTIVE value is ``ram_only`` (the control is disabled and the reason
        is shown), so the worker/snapshot can never announce a policy this host
        cannot honour. No durable store is read or written here.
        """
        raw_value: Any = _GAUGE_SWAP_POLICY_RAM_ONLY
        try:
            raw_value = self.config.get(
                "zegrid_gauge_memory_policy", _GAUGE_SWAP_POLICY_RAM_ONLY
            )
        except Exception:
            raw_value = _GAUGE_SWAP_POLICY_RAM_ONLY
        if raw_value is None:
            raw = _GAUGE_SWAP_POLICY_RAM_ONLY
        elif isinstance(raw_value, str):
            raw = raw_value.strip().lower() or _GAUGE_SWAP_POLICY_RAM_ONLY
        else:
            # Unsupported type: hand the raw value to the engine, whose single
            # validator is the authority (it refuses instead of guessing).
            return raw_value  # type: ignore[return-value]
        if raw == _GAUGE_SWAP_POLICY_BOUNDED_SWAP and not (
            _zegrid_gauge_swap_platform_supported()
        ):
            return _GAUGE_SWAP_POLICY_RAM_ONLY
        return raw

    def _gauge_import_transport(self):
        """The opt-in gauge-import mapping, or None when disabled/incomplete."""
        try:
            enabled = bool(self.config.get("zegrid_gauge_import_enabled", False))
        except Exception:
            enabled = False
        if not enabled:
            return None
        gauge_path = str(self.config.get("zegrid_gauge_import_path") or "").strip()
        origin = str(
            self.config.get("zegrid_gauge_origin_run_json") or ""
        ).strip()
        if not gauge_path or not origin:
            return None
        return {"gauge_path": gauge_path, "origin_run_json": origin}

    def _validate_gauge_import_for_start(self):
        """Pre-launch pre-check only: empty / unreadable / directory paths."""
        try:
            enabled = bool(self.config.get("zegrid_gauge_import_enabled", False))
        except Exception:
            enabled = False
        if not enabled:
            return None
        for key, label, label_key in (
            ("zegrid_gauge_import_path", "Gauge artifact (gauge.json)",
             "qt_field_zegrid_gauge_import_path_label"),
            ("zegrid_gauge_origin_run_json", "Origin run identity (run.json)",
             "qt_field_zegrid_gauge_origin_label"),
        ):
            raw = str(self.config.get(key) or "").strip()
            shown = self._tr(label_key, label)
            if not raw:
                return self._tr(
                    "qt_zegrid_gauge_import_missing",
                    "Gauge import is enabled but {field} is empty. Select the file "
                    "or turn the import off.",
                ).format(field=shown)
            path = Path(raw).expanduser()
            if path.is_dir():
                return self._tr(
                    "qt_zegrid_gauge_import_is_dir",
                    "Gauge import: {field} points to a folder ({path}). Select "
                    "the JSON file itself.",
                ).format(field=shown, path=str(path))
            if not path.is_file():
                return self._tr(
                    "qt_zegrid_gauge_import_unreadable",
                    "Gauge import: {field} does not exist or is not a file "
                    "({path}).",
                ).format(field=shown, path=str(path))
            try:
                with path.open("rb") as handle:
                    handle.read(1)
            except OSError:
                return self._tr(
                    "qt_zegrid_gauge_import_unreadable",
                    "Gauge import: {field} is not readable ({path}).",
                ).format(field=shown, path=str(path))
        # REWORK-1: an undecided cell-gauge mode cannot import a global-gauge
        # artifact (the engine default may resolve to per_cell), and the engine
        # would only say so after the whole corpus was hashed. Refuse BEFORE
        # any worker is spawned, with the same actionable advice.
        requested_mode = self.config.get("zegrid_cell_gauge_mode")
        if requested_mode is None or str(requested_mode).strip() in ("", "auto"):
            return self._tr(
                "qt_zegrid_gauge_import_mode_undecided",
                "Gauge import: 'Cell gauge mode' is left at the engine default "
                "(auto), which may resolve to per_cell. Select 'Global (one "
                "gauge)' explicitly to reuse this global gauge artifact.",
            )
        return None

    def _zegrid_gpu_percell_relevant(self) -> bool:
        """True only where the option can take effect (ZeGrid ACTIVE + GPU)."""
        try:
            if self._selected_processing_mode() != "zegrid":
                return False
            raw_sched = self.config.get(
                "zegrid_scheduler_mode", zsched.DEFAULT_MODE
            )
            if str(raw_sched) != str(zsched.MODE_ACTIVE):
                return False
            gpu_raw = self.config.get("use_gpu_phase5")
            if not isinstance(gpu_raw, bool):
                # Legacy aliases are already normalized into the config by the
                # loader; an absent canonical key is conservatively GPU ON.
                for key in ("use_gpu_grid", "stack_use_gpu", "use_gpu_stack"):
                    if isinstance(self.config.get(key), bool):
                        gpu_raw = self.config.get(key)
                        break
            return bool(gpu_raw) if isinstance(gpu_raw, bool) else True
        except Exception:
            return False

    def _apply_zegrid_policy_control_state(self, running: bool | None = None) -> None:
        """Disable the policy controls outside ZeGrid / while running.

        Disabling never clears a persisted value: the widgets keep their text,
        selection and checkbox state so re-enabling restores the exact choice.
        """
        if running is None:
            running = bool(getattr(self, "is_processing", False))
        enabled = self._selected_processing_mode() == "zegrid" and not bool(running)
        checkbox = getattr(self, "_zegrid_recovery_checkbox", None)
        if checkbox is not None:
            checkbox.setEnabled(enabled)
        recovery_on = bool(checkbox.isChecked()) if checkbox is not None else False
        deadline_enabled = enabled and recovery_on
        for widget in (
            getattr(self, "_zegrid_recovery_deadline_edit", None),
            getattr(self, "_zegrid_recovery_deadline_label", None),
        ):
            if widget is not None:
                widget.setEnabled(deadline_enabled)
        for widget in (
            getattr(self, "_zegrid_store_budget_edit", None),
            getattr(self, "_zegrid_store_budget_label", None),
            getattr(self, "_zegrid_cell_gauge_combo", None),
            getattr(self, "_zegrid_cell_gauge_label", None),
            getattr(self, "_zegrid_layout_edit", None),
            getattr(self, "_zegrid_layout_label", None),
            getattr(self, "_zegrid_sip_combo", None),
            getattr(self, "_zegrid_sip_label", None),
            getattr(self, "_zegrid_save_checkpoints_checkbox", None),
            getattr(self, "_zegrid_checkpoint_store_edit", None),
            getattr(self, "_zegrid_checkpoint_store_label", None),
        ):
            if widget is not None:
                widget.setEnabled(enabled)
        percell_box = getattr(self, "_zegrid_gpu_percell_checkbox", None)
        if percell_box is not None:
            # Relevant only for ZeGrid ACTIVE + GPU. Disabling keeps the saved
            # value untouched (a later GPU/Active launch restores it).
            percell_box.setEnabled(bool(enabled and self._zegrid_gpu_percell_relevant()))
        native_box = getattr(self, "_zegrid_gpu_native_checkbox", None)
        if native_box is not None:
            # ZM-GPU-05-NATIVE-REDUCTIONS: same ACTIVE + GPU gating as the
            # per-Cell GPU option; disabling never erases the saved choice.
            native_box.setEnabled(bool(enabled and self._zegrid_gpu_percell_relevant()))

    def _validate_zegrid_policy_for_start(self) -> bool:
        """Strictly validate the six keys; block only an effective ZeGrid run.

        The common config validator is the authority (no truthy coercion, no
        silent default). Layout format is additionally checked with the same
        NXxNY rule the engine uses, before any worker is spawned.
        """
        message: str | None = None
        if _validate_zegrid_run_policy is None:  # pragma: no cover - defensive
            message = self._tr(
                "qt_zegrid_policy_validator_unavailable",
                "ZeGrid run-policy validation is unavailable; refusing to start "
                "a ZeGrid run.",
            )
        else:
            try:
                _validate_zegrid_run_policy(self.config)
            except ValueError as exc:
                template = self._tr(
                    "qt_zegrid_policy_invalid_value",
                    "Invalid ZeGrid run-policy value: {error}. Fix it in Advanced "
                    "before starting a ZeGrid run.",
                )
                try:
                    message = template.format(error=str(exc))
                except Exception:
                    message = str(template)
            if message is None:
                raw_layout = self.config.get("zegrid_layout")
                try:
                    self._parse_zegrid_layout_text(raw_layout)
                except ValueError:
                    template = self._tr(
                        "qt_zegrid_layout_invalid_value",
                        "Invalid ZeGrid layout {value}. Use NXxNY with positive "
                        "dimensions (for example 2x2), or leave it empty for the "
                        "automatic layout.",
                    )
                    try:
                        message = template.format(value=repr(raw_layout))
                    except Exception:
                        message = str(template)

        if message is None:
            message = self._validate_gauge_import_for_start()
        if message is not None:
            if not getattr(self, "_zegrid_policy_start_warning_logged", False):
                self._append_log(message, level="warning")
                self._zegrid_policy_start_warning_logged = True
            if self._selected_processing_mode() != "zegrid":
                return True
            QMessageBox.warning(
                self,
                self._tr("qt_error_invalid_config_title", "Invalid configuration"),
                message,
            )
            return False
        return True

    # ------------------------------------------------------------------
    # Durable resume discovery / explicit choice (ZM-ZEGRID-M6-QT-STOP-RESUME)
    # ------------------------------------------------------------------
    # The GUI only OFFERS candidates found by read-only inspection. The engine
    # (run_resume + the durable store) remains the authority for identity,
    # state, compatibility and locking; a candidate the engine refuses is never
    # "blessed" here.

    def _zegrid_new_run_store_unsafe_reason(
        self, store_root: str | None, output_dir: Any
    ) -> str | None:
        """Reason a NEW run must not use this store/output pair, or None."""
        if not store_root:
            return self._tr(
                "qt_zegrid_checkpoint_no_store",
                "No checkpoint store folder is available (select an output "
                "folder first).",
            )
        try:
            store_path = Path(store_root).expanduser()
            output_path = Path(str(output_dir)).expanduser() if output_dir else None
        except Exception:
            return self._tr(
                "qt_zegrid_checkpoint_bad_path",
                "The checkpoint store path is not a usable filesystem path.",
            )
        if output_path is not None:
            try:
                if store_path.resolve() == output_path.resolve():
                    return self._tr(
                        "qt_zegrid_checkpoint_store_is_output",
                        "The checkpoint store folder must differ from the output "
                        "folder; choose a separate store folder or output folder.",
                    )
            except Exception:
                pass
            input_dir = self.config.get("input_dir")
            if input_dir:
                try:
                    store_path.resolve().relative_to(
                        Path(str(input_dir)).expanduser().resolve()
                    )
                except ValueError:
                    pass
                except Exception:
                    pass
                else:
                    return self._tr(
                        "qt_zegrid_checkpoint_store_in_input",
                        "The checkpoint store folder is inside the input folder; "
                        "choose a store outside the inputs.",
                    )
        if store_path.exists() and store_path.is_symlink():
            return self._tr(
                "qt_zegrid_checkpoint_store_symlink",
                "The checkpoint store path is a symlink; the engine refuses a "
                "symlinked store root. Choose a real folder.",
            )
        if store_path.exists() and not store_path.is_dir():
            return self._tr(
                "qt_zegrid_checkpoint_store_not_dir",
                "The checkpoint store path exists but is not a folder.",
            )
        return None

    @staticmethod
    def _zegrid_store_is_actively_locked(run_root: str) -> bool:
        """READ-ONLY probe: is a live writer holding this generation's LOCK?

        The owner record alone is NOT evidence (it survives a clean close); the
        OS lock is the authority. A non-blocking exclusive flock is taken on a
        private descriptor and released immediately, without writing a byte.
        """
        lock_path = Path(run_root) / "LOCK"
        try:
            if not lock_path.is_file():
                return False
        except OSError:
            return False
        if os.name == "nt":  # pragma: no cover - no Windows claim is made
            try:
                owner = zrunstore.StoreLock.peek_owner(run_root) if zrunstore else None
                return bool(owner and owner.get("pid") and zrunstore.pid_alive(owner["pid"]))
            except Exception:
                return False
        try:
            import fcntl

            fd = os.open(str(lock_path), os.O_RDWR)
        except Exception:
            return False
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            else:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                return False
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def _classify_zegrid_durable_candidates(self, store_root: str) -> dict:
        """READ-ONLY classification of every recognized generation.

        Never creates, deletes, locks or modifies a store. A directory that is
        merely present (or a generic log) is NOT a candidate: only a readable
        ``run.json`` counts, and the resume state decides completeness.
        """
        info: dict[str, Any] = {
            "store_root": store_root,
            "candidates": [],
            "error": None,
        }
        if zresume is None or zrunstore is None:  # pragma: no cover - defensive
            info["error"] = "resume support unavailable in this installation"
            return info
        try:
            entries = zresume.discover_runs(store_root)
        except Exception as exc:
            info["error"] = f"{type(exc).__name__}: {exc}"
            return info
        for entry in entries:
            item: dict[str, Any] = {
                "run_id": entry.get("run_id"),
                "path": entry.get("path"),
                "status": None,
                "detail": None,
                "expected_cells": None,
            }
            if entry.get("identity_error"):
                item["status"] = "corrupt"
                item["detail"] = str(entry["identity_error"])
            else:
                try:
                    state = zresume.read_state(entry["path"])
                except zresume.ResumeError as exc:
                    item["status"] = "corrupt"
                    item["detail"] = f"{type(exc).__name__}: {exc}"
                else:
                    item["status"] = "complete" if state["finalized"] else "resumable"
                    item["expected_cells"] = len(state["expected_cell_ids"])
            # An actually held writer lock is surfaced, never resumed blindly.
            if self._zegrid_store_is_actively_locked(entry["path"]):
                item["owner"] = {"lock": "held"}
                if item["status"] in ("resumable", "complete"):
                    item["status"] = "locked"
            info["candidates"].append(item)
        info["candidates"].sort(
            key=lambda c: (str(c.get("run_id") or ""), str(c.get("path") or ""))
        )
        return info

    @staticmethod
    def _zegrid_durable_candidate_label(item: dict) -> str:
        status = str(item.get("status") or "unknown")
        run_id = str(item.get("run_id") or "<unknown run>")
        cells = item.get("expected_cells")
        suffix = f" ({cells} cell(s))" if cells is not None else ""
        return f"{run_id} — {status}{suffix}"

    def _ask_zegrid_resume_choice(
        self,
        resumable: Sequence[dict],
        *,
        new_run_safe: bool,
        unsafe_reason: str | None,
        other: Sequence[dict] = (),
    ) -> tuple[str, str | None]:
        """Explicit Resume / Start new / Cancel. Never auto-selects a run."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(
            self._tr(
                "qt_zegrid_resume_title",
                "Unfinished ZeGrid run found",
            )
        )
        lines = [
            self._tr(
                "qt_zegrid_resume_intro",
                "A recognized unfinished durable run exists in the checkpoint "
                "store. Resume keeps its committed cells; Start new creates a "
                "new generation and never overwrites the old one.",
            )
        ]
        for item in resumable:
            lines.append(f"• {self._zegrid_durable_candidate_label(item)}")
        for item in other:
            lines.append(f"• {self._zegrid_durable_candidate_label(item)}")
        if not new_run_safe and unsafe_reason:
            lines.append(unsafe_reason)
        box.setText("\n".join(lines))
        resume_button = box.addButton(
            self._tr("qt_zegrid_resume_action", "Resume…"),
            QMessageBox.AcceptRole,
        )
        fresh_button = None
        if new_run_safe:
            fresh_button = box.addButton(
                self._tr("qt_zegrid_start_new_action", "Start new run"),
                QMessageBox.ActionRole,
            )
        cancel_button = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is resume_button:
            if len(resumable) == 1:
                selected = resumable[0]
            else:
                labels = [self._zegrid_durable_candidate_label(i) for i in resumable]
                choice, ok = QInputDialog.getItem(
                    self,
                    self._tr(
                        "qt_zegrid_resume_select_title",
                        "Select the run generation to resume",
                    ),
                    self._tr(
                        "qt_zegrid_resume_select_label",
                        "Each generation is listed explicitly; nothing is "
                        "chosen by creation date:",
                    ),
                    labels,
                    0,
                    False,
                )
                if not ok:
                    return ("cancel", None)
                selected = resumable[labels.index(choice)]
            run_id = selected.get("run_id")
            return ("resume", None if run_id is None else str(run_id))
        if fresh_button is not None and clicked is fresh_button:
            return ("fresh", None)
        return ("cancel", None)

    def _zegrid_publication_payload(self) -> Optional[dict]:
        """The parsed visible-products marker, or ``None`` without publication.

        Reads the small ``zemosaic_products.json`` entry point written by the
        engine at the output root AFTER the atomic publication pointer is
        durable. Its presence (with a generation and/or delivered root files)
        is what makes a run a published ZeGrid run.
        """
        output_dir = str(self.config.get("output_dir", "") or "")
        if not output_dir:
            return None
        root = _expand_to_path(output_dir)
        if root is None:
            return None
        marker = root / "zemosaic_products.json"
        try:
            if not marker.is_file():
                return None
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if not payload.get("generation_dir") and not payload.get("root_files"):
            return None
        return payload

    def _zegrid_products_dir(self) -> Optional[Path]:
        """The OUTPUT ROOT that actually CONTAINS the current products.

        ZM-ZEGRID-ROOT-DELIVERABLES: the finished FITS are delivered at the
        output root (Classic/SDS consistency), so the root — not the immutable
        generation directory — is what the user opens. Returns ``None`` when no
        publication exists (Classic/SDS/legacy paths).
        """
        if self._zegrid_publication_payload() is None:
            return None
        return _expand_to_path(str(self.config.get("output_dir", "") or ""))

    def _zegrid_root_file_names(self, payload: dict) -> list[str]:
        """The delivered root product names, in product order (may be empty)."""
        root_files = payload.get("root_files")
        if not isinstance(root_files, dict):
            return []
        names: list[str] = []
        for role in ("science", "aesthetic", "coverage", "uint16", "manifest"):
            row = root_files.get(role)
            if not isinstance(row, dict):
                continue
            path = row.get("path")
            if isinstance(path, str) and path:
                names.append(Path(path).name)
        return names

    def _completion_message_text(self) -> str:
        """The terminal success message, naming the delivered root products."""
        message = self._tr(
            "qt_log_processing_completed", "Processing completed successfully."
        )
        payload = (
            self._zegrid_publication_payload() if self._zegrid_active else None
        )
        if payload is not None:
            products = self._zegrid_products_dir()
            if products is not None:
                message = (
                    f"{message} "
                    + self._tr(
                        "qt_log_products_location", "Products: {folder}"
                    ).format(folder=str(products))
                )
                names = self._zegrid_root_file_names(payload)
                if names:
                    message = f"{message} ({', '.join(names)})"
        return message

    def _completion_open_target(self) -> Optional[Path]:
        """Where the completion prompt opens: the OUTPUT ROOT of a publication.

        A published ZeGrid run opens the output root, which now contains the
        delivered FITS; every other case keeps today's behaviour (the
        configured output folder).
        """
        products = (
            self._zegrid_products_dir() if self._zegrid_active else None
        )
        if products is not None:
            return products
        return _expand_to_path(self.config.get("output_dir", "") or "")

    def _zegrid_owned_output_names(
        self, output_dir: Any, store_root: str | None
    ) -> list[str]:
        """GUI-owned output artifacts that are NOT foreign user content."""
        names = [
            "resource_telemetry.csv",
            "run_config_snapshot.json",
            "worker_last_state.json",
            "worker_crash_breadcrumbs.jsonl",
            "zegrid_run.log",
            # Product-owned terminal diagnostics: a crashed GPU/producer run
            # leaves these at the output root, and they must never make the
            # interrupted run look like foreign user content on relaunch.
            "zegrid_gpu_failure.json",
            "zegrid_gpu_failure.jsonl",
            "zegrid_publications",
            ".zegrid_publications",
            "zegrid-cache",
            "__zegrid_cache__",
            # ZM-FRESH-DENSE-OVERLAP (resume-telemetry): the deep recorder's
            # own diagnostic folder (attempt-* JSONL + summary) is product
            # residue of a stopped run, never foreign user content.
            _ZEGRID_DEEP_TELEMETRY_DIRNAME,
        ]
        # ZM-ZEGRID-OUTPUT-OWN-ARTIFACTS-20261110: ZeMosaic's own global-WCS
        # descriptor (fits + its .json sibling) is product metadata, never
        # foreign user content, and never deleted.
        names.extend(self._zegrid_global_wcs_owned_names(output_dir))
        if output_dir and store_root:
            try:
                rel = Path(store_root).expanduser().resolve().relative_to(
                    Path(str(output_dir)).expanduser().resolve()
                )
            except Exception:
                pass
            else:
                parts = rel.parts
                # Only a DIRECT child of the output is safely ignorable by name.
                # For a nested store, ignoring parts[0] would hide unrelated
                # siblings under that ancestor; the precise subtree check below
                # handles it instead.
                if len(parts) == 1:
                    names.append(parts[0])
        return names

    def _zegrid_global_wcs_owned_names(self, output_dir: Any) -> list[str]:
        """Exact basenames of our global-WCS pair directly in ``output_dir``.

        Derived from the configured ``global_wcs_output_path`` through the
        writer's own resolver (``fits.with_suffix(".json")``). Empty on any
        error, and empty for a configured path outside this output. These names
        are product metadata; they are the ONLY extras the nested-store subtree
        check may tolerate (never a publication or the rest of the GUI list).
        """
        try:
            from .zemosaic_utils import global_wcs_owned_output_names

            return global_wcs_owned_output_names(
                output_dir,
                self.config.get(
                    "global_wcs_output_path", "global_mosaic_wcs.fits"
                ),
            )
        except Exception:
            return []

    @staticmethod
    def _zegrid_subtree_only_store(
        directory: Path,
        parts: tuple[str, ...],
        extra_owned: Iterable[str] = (),
    ) -> bool:
        """True only when ``directory`` contains exactly the store chain.

        GUI-owned artifacts are tolerated at each level; ANY unrelated sibling
        (a file, a publication, another folder) makes the ancestor foreign.
        ``extra_owned`` lets the caller declare additional exact names that are
        product-owned metadata (e.g. the global-WCS descriptor pair); it never
        widens matching beyond those exact names.
        """
        owned = {
            "resource_telemetry.csv",
            "run_config_snapshot.json",
            "worker_last_state.json",
            "worker_crash_breadcrumbs.jsonl",
            "zegrid_run.log",
            "zegrid_gpu_failure.json",
            "zegrid_gpu_failure.jsonl",
            # Both cache generations are scratch, never store content.
            "zegrid-cache",
            "__zegrid_cache__",
            # ZM-FRESH-DENSE-OVERLAP (resume-telemetry): the deep recorder's
            # own folder is product residue beside a nested store too.
            _ZEGRID_DEEP_TELEMETRY_DIRNAME,
            # A PUBLICATION beside a nested store is NOT part of the store
            # chain (it stays unrelated content for this strict subtree check).
        }
        if extra_owned:
            owned = owned | {str(name) for name in extra_owned}
        current = directory
        for index, part in enumerate(parts):
            try:
                entries = {entry.name for entry in current.iterdir()}
            except OSError:
                return False
            allowed = owned | {part}
            if any(name not in allowed for name in entries):
                return False
            current = current / part
            if not current.is_dir():
                return False
        return True

    def _zegrid_precise_foreign(
        self,
        out_path: Path,
        foreign: list[str],
        store_root: str | None,
    ) -> list[str]:
        """Drop ONLY a nested store's exact ancestor chain from the foreign list."""
        remaining: list[str] = []
        store_rel = None
        if store_root:
            try:
                store_rel = Path(store_root).expanduser().resolve().relative_to(
                    out_path.resolve()
                )
            except Exception:
                store_rel = None
        for name in foreign or []:
            if (
                store_rel is not None
                and len(store_rel.parts) > 1
                and name == store_rel.parts[0]
                and self._zegrid_subtree_only_store(
                    out_path / name,
                    tuple(store_rel.parts[1:]),
                    # ONLY product metadata safe beside a nested store. Passing
                    # the full owned list here would tolerate a publication
                    # beside the store, which this strict check excludes.
                    self._zegrid_global_wcs_owned_names(out_path),
                )
            ):
                continue
            remaining.append(name)
        return remaining

    def _zegrid_resume_publication_ok(
        self,
        out_path: Path,
        status: dict,
        run_id: str,
    ) -> tuple[bool, str | None]:
        """Allow ONLY a verified publication generation of the SELECTED run.

        This preserves the legitimate crash-after-CURRENT-before-finalized-ack
        reconciliation: the engine's own verifier decides whether that same-run
        generation is readable/complete. Any other run's publication, a
        root-level publication, or a corrupt same-run generation is refused.
        """
        if zpublication is None:  # pragma: no cover - defensive
            return False, self._tr(
                "qt_zegrid_output_check_unavailable",
                "Output safety checking is unavailable in this installation.",
            )
        # F2 (REWORK-4): publication-root ownership is checked for BOTH the
        # committed-pointer and staged-only branches. Another run's staging or
        # any foreign entry is refused even beside a valid CURRENT.json.
        ownership = zpublication.inspect_publication_root_ownership(
            out_path, str(run_id)
        )
        if not ownership.get("ok"):
            return False, self._tr(
                "qt_zegrid_resume_publication_ownership",
                "The publication root contains content that does not belong to "
                "the selected run ({reason}). Choose another output folder; "
                "nothing was modified.",
            ).format(reason=ownership.get("reason") or "unknown")
        evidence = [str(item) for item in (status.get("evidence") or [])]
        _publication_prefixes = tuple(
            name + "/" for name in zpublication.PUBLICATION_DIRNAMES
        )
        other_evidence = [
            item
            for item in evidence
            if not item.startswith(_publication_prefixes)
        ]
        if other_evidence:
            return False, self._tr(
                "qt_zegrid_resume_publication_unrelated",
                "The output folder holds publication evidence that is not a "
                "run-scoped generation of the selected run ({evidence}). "
                "Choose another output folder; nothing was modified.",
            ).format(evidence=", ".join(other_evidence))
        my_root = zpublication.run_publication_root(out_path, run_id)
        publications_root = zpublication.discover_publication_root(out_path)[0]
        try:
            pointers = sorted(publications_root.glob("*/CURRENT.json"))
        except OSError as exc:
            return False, self._tr(
                "qt_zegrid_output_check_error",
                "Output folder inspection failed: {error}",
            ).format(error=f"{type(exc).__name__}: {exc}")
        if not pointers:
            # Objective 1 (REWORK-3): a same-run crash staging generation with
            # NO CURRENT.json is legitimately resumable when its ownership can
            # be proven read-only (dead owner, same run, declared plain members,
            # no foreign/other-run content, no symlink/path escape). The staged
            # bytes are never treated as COMPLETE: the engine still verifies
            # identity/commits and publishes.
            staging = zpublication.inspect_same_run_staging(out_path, str(run_id))
            if staging.get("ok"):
                residue = [
                    str(name) for name in staging.get("pre_marker_residue") or []
                ]
                if residue:
                    # ZM-WINDOWS-PUBLICATION-RESUME-20261103: a plain, strictly
                    # EMPTY generation before its first marker is resumable
                    # residue, never a publication. Nothing is deleted and the
                    # engine publishes a NEW generation after verifying the
                    # commits.
                    self._append_log(
                        self._tr(
                            "qt_zegrid_resume_pre_marker_residue",
                            "Same-run empty pre-marker residue found "
                            "({generations}, no CURRENT.json): resuming. It is "
                            "never treated as a complete publication; nothing "
                            "is deleted or modified, and the engine publishes "
                            "a NEW generation.",
                        ).format(generations=", ".join(residue)),
                        level="info",
                    )
                    return True, None
                self._append_log(
                    self._tr(
                        "qt_zegrid_resume_staging_recovery",
                        "Same-run crash staging found (no CURRENT.json): "
                        "resuming. The engine verifies identity/commits and "
                        "publishes; staged bytes are not treated as complete.",
                    ),
                    level="info",
                )
                return True, None
            return False, self._tr(
                "qt_zegrid_resume_staging_refused",
                "No verified publication generation exists for the selected "
                "run, and the same-run staging cannot be proven safe ({reason}). "
                "Nothing was modified.",
            ).format(reason=staging.get("reason") or "unknown")
        for pointer in pointers:
            try:
                payload = json.loads(pointer.read_bytes().decode("utf-8"))
                pointer_run_id = str(payload.get("run_id"))
            except Exception as exc:
                return False, self._tr(
                    "qt_zegrid_output_check_error",
                    "Output folder inspection failed: {error}",
                ).format(error=f"{type(exc).__name__}: {exc}")
            if pointer_run_id != str(run_id):
                return False, self._tr(
                    "qt_zegrid_resume_publication_other_run",
                    "The output folder contains a publication of another run "
                    "({other}). Resuming {run_id} here would mix unrelated "
                    "publications; choose another output folder. Nothing was "
                    "modified.",
                ).format(other=pointer_run_id, run_id=run_id)
        try:
            resolved = zpublication.resolve_current(str(out_path), str(run_id))
        except Exception as exc:
            return False, self._tr(
                "qt_zegrid_resume_publication_unverified",
                "The same-run publication in this output could not be verified "
                "({error}); refusing to resume over it. Nothing was modified.",
            ).format(error=f"{type(exc).__name__}: {exc}")
        if Path(resolved.generation_dir).parent != my_root:
            return False, self._tr(
                "qt_zegrid_resume_publication_unrelated",
                "The output publication does not belong to the selected "
                "run root; refusing. Nothing was modified.",
            )
        return True, None

    def _zegrid_output_preflight(
        self,
        output_dir: Any,
        store_root: str | None,
        *,
        resume_run_id: str | None = None,
    ) -> tuple[bool, str | None]:
        """Fail-closed output check (same semantics as the CLI, no overwrite).

        Pure read-only: nothing is created, deleted or modified on refusal.
        """
        if not output_dir or not str(output_dir).strip():
            return False, self._tr(
                "qt_zegrid_output_missing",
                "No output folder is selected.",
            )
        try:
            out_path = Path(str(output_dir)).expanduser()
            input_dir = self.config.get("input_dir")
            input_path = Path(str(input_dir)).expanduser() if input_dir else None
        except Exception:
            return False, self._tr(
                "qt_zegrid_output_invalid_path",
                "The output folder is not a usable filesystem path.",
            )
        if out_path.exists() and not out_path.is_dir():
            return False, self._tr(
                "qt_zegrid_output_is_file",
                "The output path exists but is not a folder: {path}",
            ).format(path=out_path)
        if input_path is not None:
            try:
                if input_path.resolve() == out_path.resolve():
                    return False, self._tr(
                        "qt_zegrid_output_is_input",
                        "The output folder must differ from the input folder.",
                    )
                out_path.resolve().relative_to(input_path.resolve())
            except ValueError:
                pass
            except Exception:
                pass
            else:
                return False, self._tr(
                    "qt_zegrid_output_in_input",
                    "The output folder must not be inside the input folder.",
                )
        if zpublication is None:  # pragma: no cover - defensive
            return False, self._tr(
                "qt_zegrid_output_check_unavailable",
                "Output safety checking is unavailable in this installation.",
            )
        try:
            status = zpublication.detect_previous_publication(
                out_path,
                ignore_names=self._zegrid_owned_output_names(
                    output_dir, store_root
                ),
            )
        except Exception as exc:
            return False, self._tr(
                "qt_zegrid_output_check_error",
                "Output folder inspection failed: {error}",
            ).format(error=f"{type(exc).__name__}: {exc}")
        foreign = self._zegrid_precise_foreign(
            out_path, list(status.get("foreign") or []), store_root
        )
        if foreign:
            return False, self._tr(
                "qt_zegrid_output_foreign",
                "The output folder holds content that is not a ZeGrid "
                "publication ({names}); those files are not ours to delete. "
                "Choose a new output folder.",
            ).format(names=", ".join(foreign))
        if status.get("found"):
            if resume_run_id is not None:
                return self._zegrid_resume_publication_ok(
                    out_path, status, str(resume_run_id)
                )
            return False, self._tr(
                "qt_zegrid_output_previous_publication",
                "The output folder already contains a previous ZeGrid "
                "publication ({evidence}). Choose a new output folder; nothing "
                "was overwritten.",
            ).format(evidence=", ".join(status.get("evidence") or []))
        return True, None

    def _refuse_zegrid_launch(self, message: str) -> bool:
        """Report an actionable refusal; never mutates anything."""
        self._append_log(message, level="error")
        QMessageBox.warning(
            self,
            self._tr(
                "qt_zegrid_launch_refused_title",
                "Cannot start ZeGrid here",
            ),
            message,
        )
        return False

    def _prepare_zegrid_resume_for_start(self) -> bool:
        """Decide fresh vs explicit resume BEFORE the worker is spawned.

        Runs for every effective ZeGrid start (never for other modes), even if
        the checkpoint checkbox is now OFF: a durable run left by a previous
        session is still offered. Fail-closed: a fresh launch is refused for an
        unsafe store (only when checkpoint saving is ON) and for ANY unsafe or
        previously-published output. Returns False on cancel/refusal.
        """
        if self._selected_processing_mode() != "zegrid":
            return True
        output_dir = self.config.get("output_dir")
        store_root = self._zegrid_checkpoint_store_root(output_dir)
        discovery_root = self._zegrid_store_discovery_root(output_dir)
        enabled = self._zegrid_save_checkpoints_enabled()
        resume_intent = self._zegrid_generic_resume_intent()
        durable_requested = bool(enabled or resume_intent != "off")
        # F2: the store path is only relevant when this run would use it.
        store_unsafe = (
            self._zegrid_new_run_store_unsafe_reason(store_root, output_dir)
            if durable_requested
            else None
        )
        # F3: output safety applies to EVERY fresh ZeGrid launch, including
        # checkbox-OFF and a leftover store from an older run.
        output_safe, output_reason = self._zegrid_output_preflight(
            output_dir, store_root
        )
        resumable: list[dict] = []
        other: list[dict] = []
        info: dict[str, Any] = {"candidates": [], "error": None}
        if discovery_root and Path(discovery_root).is_dir():
            info = self._classify_zegrid_durable_candidates(discovery_root)
            for item in info["candidates"]:
                if item.get("status") == "resumable":
                    resumable.append(item)
                else:
                    other.append(item)
        if info.get("error"):
            message = self._tr(
                "qt_zegrid_resume_discovery_error",
                "Checkpoint store inspection failed: {error}. Resume cannot be "
                "offered for this folder; choose another store/output folder.",
            ).format(error=info["error"])
            self._append_log(message, level="warning")
            if durable_requested:
                return self._refuse_zegrid_launch(message)
        if resumable:
            new_run_safe = bool(output_safe and store_unsafe is None)
            unsafe_reason = output_reason or store_unsafe
            choice, run_id = self._ask_zegrid_resume_choice(
                resumable,
                new_run_safe=new_run_safe,
                unsafe_reason=unsafe_reason,
                other=other,
            )
            if choice == "cancel":
                self._append_log(
                    self._tr(
                        "qt_zegrid_resume_cancelled",
                        "ZeGrid start cancelled: no run was selected.",
                    ),
                    level="warning",
                )
                return False
            if choice == "resume":
                # REWORK-2: output safety applies to RESUME too, before dispatch.
                # A verified publication generation of the SELECTED run is
                # legitimate (crash-after-CURRENT-before-finalized-ack
                # reconciliation); another run's publication or foreign content
                # is refused without modifying a byte.
                resume_safe, resume_reason = self._zegrid_output_preflight(
                    output_dir, store_root, resume_run_id=run_id
                )
                if not resume_safe:
                    return self._refuse_zegrid_launch(str(resume_reason))
                # Per-launch decision only: NEVER persisted into the config file,
                # so a stale "auto" value can never hijack a later launch and
                # the engine/CLI config contract on disk stays untouched.
                self._pending_zegrid_resume = {
                    "mode": "auto",
                    "run_id": run_id,
                    "store_dir": discovery_root,
                }
                # ZM-550-GUI-LAUNCH-PROFILE: restore the EXACT frozen Assembly
                # profile of the interrupted checkpoint so a resume never
                # silently falls back to Standard (or the launch-dialog choice).
                # Best-effort READ-ONLY read; the store is never mutated.
                self._restore_frozen_zegrid_launch_profile(
                    discovery_root, run_id
                )
                self._append_log(
                    self._tr(
                        "qt_zegrid_resume_selected",
                        "ZeGrid resume selected explicitly: run {run_id} in {store}.",
                    ).format(run_id=run_id, store=discovery_root),
                    level="info",
                )
                return True
            # Fresh was chosen explicitly: it still has to pass BOTH preflights.
            if not output_safe:
                return self._refuse_zegrid_launch(str(output_reason))
            if durable_requested and store_unsafe:
                return self._refuse_zegrid_launch(
                    self._tr(
                        "qt_zegrid_store_unsafe",
                        "Checkpoint store refused: {reason}. Nothing was created.",
                    ).format(reason=store_unsafe)
                )
            # An EXPLICIT fresh choice with a durable promise creates a NEW
            # generation (``never``) and KEEPS the store: durable recovery is
            # still available for the new run, and ``never``-with-no-store is
            # reserved for a genuinely non-durable launch.
            self._pending_zegrid_resume = {
                "mode": "never",
                "run_id": None,
                "store_dir": store_root if durable_requested else None,
            }
            self._append_log(
                self._tr(
                    "qt_zegrid_fresh_selected",
                    "ZeGrid fresh run selected; existing generations are kept "
                    "and never overwritten.",
                ),
                level="info",
            )
            return True
        for item in other:
            status = item.get("status")
            if status == "complete":
                self._append_log(
                    self._tr(
                        "qt_zegrid_complete_run_not_offered",
                        "Durable run {run_id} is already complete; it is not "
                        "offered as unfinished.",
                    ).format(run_id=item.get("run_id")),
                    level="info",
                )
            elif status in ("corrupt", "locked"):
                self._append_log(
                    self._tr(
                        "qt_zegrid_bad_run_not_offered",
                        "Durable run {run_id} is not offered ({status}): {detail}",
                    ).format(
                        run_id=item.get("run_id"),
                        status=status,
                        detail=item.get("detail") or "store in use by a live writer",
                    ),
                    level="warning",
                )
        # F2: every durable launch validates the store path, even when no
        # candidate was found.
        if durable_requested and store_unsafe:
            return self._refuse_zegrid_launch(
                self._tr(
                    "qt_zegrid_store_unsafe",
                    "Checkpoint store refused: {reason}. Nothing was created.",
                ).format(reason=store_unsafe)
            )
        # F3: never overwrite a previous publication or foreign content.
        if not output_safe:
            return self._refuse_zegrid_launch(str(output_reason))
        if durable_requested:
            # A non-off generic resume intent honours the user-visible promise
            # as durable recovery for THIS launch. ``auto`` is used ONLY when the
            # store holds no candidate at all (the engine then starts a NEW
            # durable generation and logs it). When non-resumable candidates
            # exist (complete/corrupt/locked), a fresh generation (``never``) is
            # the only honest choice: ``auto`` would silently select that other
            # run. The store is kept either way, so the new run is checkpointed
            # and a later crash/relaunch can resume it.
            _has_candidates = bool(info["candidates"])
            self._pending_zegrid_resume = {
                "mode": (
                    "auto"
                    if (resume_intent != "off" and not _has_candidates)
                    else "never"
                ),
                "run_id": None,
                "store_dir": store_root,
            }
            self._append_log(
                self._tr(
                    "qt_zegrid_checkpoint_fresh_store",
                    "ZeGrid checkpoint saving is ON: durable commits will start "
                    "with this run in {store}.",
                ).format(store=store_root),
                level="info",
            )
        else:
            # OFF means the GUI run uses no durable store. This is a launch-only
            # decision: the persisted config file (and therefore the CLI) keeps
            # its own value exactly as it was.
            self._pending_zegrid_resume = {
                "mode": "never",
                "run_id": None,
                "store_dir": None,
            }
        return True

    def _validate_zegrid_scheduler_for_start(self) -> bool:
        """Sync/validate the scheduler mode and block only an effective ZeGrid run.

        An invalid raw value is never repaired or saved over. It blocks a
        ZeGrid spawn, while an unrelated Classic/SDS/master-tiles run still
        starts and merely keeps the warning in the log.
        """
        combo = getattr(self, "_zegrid_scheduler_combo", None)
        if combo is not None:
            data = combo.currentData()
            if isinstance(data, str):
                try:
                    value = zsched.normalize_scheduler_mode(data)
                except zsched.InvalidSchedulerMode:
                    pass
                else:
                    self.config["zegrid_scheduler_mode"] = str(value)
                    combo.setProperty("zegrid_scheduler_invalid", False)
        raw_value = self.config.get("zegrid_scheduler_mode", zsched.DEFAULT_MODE)
        try:
            value = zsched.normalize_scheduler_mode(raw_value)
        except (zsched.InvalidSchedulerMode, TypeError, ValueError):
            message = self._zegrid_scheduler_invalid_message(raw_value)
            if not getattr(self, "_zegrid_scheduler_start_warning_logged", False):
                self._append_log(message, level="warning")
                self._zegrid_scheduler_start_warning_logged = True
            if self._selected_processing_mode() != "zegrid":
                return True
            QMessageBox.warning(
                self,
                self._tr("qt_error_invalid_config_title", "Invalid configuration"),
                message,
            )
            return False
        self.config["zegrid_scheduler_mode"] = str(value)
        if value == zsched.MODE_ACTIVE and self._selected_processing_mode() == "zegrid":
            if not getattr(self, "_zegrid_scheduler_start_warning_logged", False):
                self._append_log(
                    self._tr(
                        "qt_zegrid_scheduler_active_run_warning",
                        "ZeGrid scheduler 'active' grants execution authority to "
                        "the R55 plan (qualified on a synthetic 5,000-image "
                        "corpus, one cell, bounded profile, on GPU, with no "
                        "fallback). No performance promise is made. Keep the "
                        "GPU toggle off to run on CPU.",
                    ),
                    level="warning",
                )
                self._zegrid_scheduler_start_warning_logged = True
        self._update_zegrid_scheduler_warning()
        return True

    def _zegrid_halo_combo_value(self) -> Any:
        """Return the valid integer item data, or preserve an invalid config value."""
        combo = getattr(self, "_zegrid_halo_combo", None)
        if combo is not None:
            data = combo.currentData()
            if data is not None and not isinstance(data, bool):
                try:
                    return int(resolve_zegrid_halo_px(data))
                except (ZeGridHaloError, TypeError, ValueError):
                    pass
        return self.config.get("zegrid_halo_px", ZEGRID_HALO_DEFAULT_PX)

    def _sync_zegrid_halo_combo_from_config(self) -> bool:
        """Select the config value when valid; keep an invalid value untouched."""
        combo = getattr(self, "_zegrid_halo_combo", None)
        if combo is None:
            return False
        raw_value = self.config.get("zegrid_halo_px", ZEGRID_HALO_DEFAULT_PX)
        try:
            value = resolve_zegrid_halo_px(raw_value)
        except (ZeGridHaloError, TypeError, ValueError):
            combo.blockSignals(True)
            try:
                combo.setCurrentIndex(-1)
            finally:
                combo.blockSignals(False)
            combo.setProperty("zegrid_halo_invalid", True)
            return False
        index = combo.findData(int(value))
        combo.blockSignals(True)
        try:
            combo.setCurrentIndex(index if index >= 0 else -1)
        finally:
            combo.blockSignals(False)
        combo.setProperty("zegrid_halo_invalid", False)
        self.config["zegrid_halo_px"] = int(value)
        return True

    def _on_zegrid_halo_selection_changed(self) -> None:
        combo = getattr(self, "_zegrid_halo_combo", None)
        if combo is None:
            return
        data = combo.currentData()
        if data is None or isinstance(data, bool):
            # The transient "invalid" index (-1) must not overwrite the raw
            # invalid config value; a real selection is required to clear it.
            return
        try:
            value = resolve_zegrid_halo_px(data)
        except (ZeGridHaloError, TypeError, ValueError):
            return
        self.config["zegrid_halo_px"] = int(value)
        # ZM-HALO-EXECUTION-DECOUPLING REWORK-1: a REAL combo selection (including
        # 64) is user intent. The sync helpers block signals, so this only fires
        # for a genuine user/programmatic selection, never for a config load.
        self.config["zegrid_halo_px_user_selected"] = True
        combo.setProperty("zegrid_halo_invalid", False)
        self._apply_zegrid_halo_control_state()

    def _apply_zegrid_halo_control_state(self, running: bool | None = None) -> None:
        """Single source of truth for the combo/label enabled state.

        Enabled iff the effective selected mode is ZeGrid and no processing is
        running. A disabled combo keeps its selected value.
        """
        combo = getattr(self, "_zegrid_halo_combo", None)
        label = getattr(self, "_zegrid_halo_label", None)
        if combo is None:
            return
        if running is None:
            running = bool(getattr(self, "is_processing", False))
        enabled = self._selected_processing_mode() == "zegrid" and not bool(running)
        try:
            combo.setEnabled(enabled)
        except Exception:
            pass
        if label is not None:
            try:
                label.setEnabled(enabled)
            except Exception:
                pass
        scheduler_combo = getattr(self, "_zegrid_scheduler_combo", None)
        scheduler_label = getattr(self, "_zegrid_scheduler_label", None)
        if scheduler_combo is not None:
            try:
                scheduler_combo.setEnabled(enabled)
            except Exception:
                pass
        if scheduler_label is not None:
            try:
                scheduler_label.setEnabled(enabled)
            except Exception:
                pass
        self._apply_zegrid_policy_control_state(running=running)
        self._update_zegrid_scheduler_warning()

    def _validate_zegrid_halo_for_start(self) -> bool:
        """Sync/validate the halo and block only an effective ZeGrid run.

        An invalid raw value is never repaired or saved over. It blocks a
        ZeGrid spawn, but an unrelated Classic/SDS/master-tiles run still
        starts and merely keeps the warning in the log. Callers invoke this
        again after Filter/mode handling, immediately before snapshot/save.
        """
        combo = getattr(self, "_zegrid_halo_combo", None)
        if combo is not None:
            data = combo.currentData()
            if data is not None and not isinstance(data, bool):
                try:
                    value = resolve_zegrid_halo_px(data)
                except (ZeGridHaloError, TypeError, ValueError):
                    pass
                else:
                    self.config["zegrid_halo_px"] = int(value)
                    combo.setProperty("zegrid_halo_invalid", False)
        raw_value = self.config.get("zegrid_halo_px", ZEGRID_HALO_DEFAULT_PX)
        try:
            value = resolve_zegrid_halo_px(raw_value)
        except (ZeGridHaloError, TypeError, ValueError):
            message = self._zegrid_halo_invalid_message(raw_value)
            if not getattr(self, "_zegrid_halo_start_warning_logged", False):
                self._append_log(message, level="warning")
                self._zegrid_halo_start_warning_logged = True
            if self._selected_processing_mode() != "zegrid":
                return True
            QMessageBox.warning(
                self,
                self._tr(
                    "qt_error_invalid_config_title",
                    "Invalid configuration",
                ),
                message,
            )
            return False
        self.config["zegrid_halo_px"] = int(value)
        return True

    def _selected_processing_mode(self) -> str:
        """Return the single selected pipeline mode (classic when none)."""
        for mode_name, checkbox in getattr(self, "_mode_checkboxes", {}).items():
            try:
                if checkbox.isChecked():
                    return mode_name
            except Exception:
                continue
        return "classic"

    def _sync_mode_config_keys(self) -> None:
        """Keep the three booleans + ``processing_mode`` coherent (single state)."""
        if getattr(self, "_mode_sync_guard", False):
            return
        self._mode_sync_guard = True
        try:
            mode = self._selected_processing_mode()
            for mode_name, checkbox in self._mode_checkboxes.items():
                key = {
                    "existing_master_tiles": "use_existing_master_tiles",
                    "sds": "sds_mode_default",
                    "zegrid": "zegrid_mode_enabled",
                }[mode_name]
                self.config[key] = mode == mode_name
                try:
                    if checkbox.isChecked() != (mode == mode_name):
                        checkbox.blockSignals(True)
                        checkbox.setChecked(mode == mode_name)
                        checkbox.blockSignals(False)
                except Exception:
                    pass
            self.config["processing_mode"] = mode
        finally:
            self._mode_sync_guard = False

    def _on_processing_mode_toggled(self, mode_name: str, checked: bool) -> None:
        """Enforce mutual exclusion between master tiles / SDS / ZeGrid."""
        if getattr(self, "_mode_sync_guard", False):
            return
        if checked:
            for other_name, other_cb in self._mode_checkboxes.items():
                if other_name == mode_name:
                    continue
                try:
                    if other_cb.isChecked():
                        other_cb.blockSignals(True)
                        other_cb.setChecked(False)
                        other_cb.blockSignals(False)
                except Exception:
                    pass
        self._sync_mode_config_keys()
        self._apply_existing_master_tiles_mode()
        self._apply_zegrid_halo_control_state()

    def _existing_master_tiles_enabled(self) -> bool:
        enabled = self._normalize_config_bool(
            self.config.get("use_existing_master_tiles", False), False
        )
        self.config["use_existing_master_tiles"] = enabled
        return enabled

    def _apply_existing_master_tiles_mode(self, enabled: bool | None = None) -> None:
        if enabled is None:
            enabled = self._existing_master_tiles_enabled()
        if self._mosaic_group is not None:
            self._mosaic_group.setEnabled(not enabled)
        if hasattr(self, "filter_button") and self.filter_button is not None:
            self.filter_button.setEnabled((not enabled) and not self.is_processing)

    def _on_existing_master_tiles_toggled(self, checked: bool) -> None:
        self._apply_existing_master_tiles_mode(bool(checked))

    def _postprocess_cleanup_temp_artifacts(self, value: Any) -> bool:
        """Drive the legacy ``coadd_cleanup_memmap`` flag from the single
        user-visible 'delete temporary working files' intention (R35A)."""
        try:
            enabled = bool(value)
        except Exception:
            enabled = True
        self.config["coadd_cleanup_memmap"] = enabled
        return enabled

    def _create_instrument_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("qt_group_instrument", "Instrument / Seestar"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_checkbox(
            "auto_detect_seestar",
            layout,
            self._tr("qt_field_auto_detect_seestar", "Auto-detect Seestar frames"),
        )
        self._register_checkbox(
            "force_seestar_mode",
            layout,
            self._tr("qt_field_force_seestar", "Force Seestar workflow"),
        )
        # ZM-ZEGRID-R35A: the SDS pipeline choice moved up to the Folders group
        # (next to the other pipeline modes). Only genuinely INSTRUMENTAL settings
        # remain here.
        self._register_double_spinbox(
            "sds_coverage_threshold",
            layout,
            self._tr("qt_field_sds_threshold", "SDS coverage threshold"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.01,
            decimals=2,
        )

        return group

    def _create_astap_group(self) -> QGroupBox:
        group = QGroupBox(self._tr("qt_group_solver", "Plate solving"), self)
        outer_layout = QVBoxLayout(group)
        outer_layout.setContentsMargins(8, 8, 8, 8)
        outer_layout.setSpacing(10)

        selection_box = QGroupBox(
            self._tr("qt_group_solver_choice", "Solver selection"), group
        )
        selection_layout = QFormLayout(selection_box)
        selection_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        solver_combo = QComboBox(selection_box)
        solver_options = [
            ("ASTAP", self._tr("qt_solver_astap", "ASTAP (recommended)")),
            ("ASTROMETRY", self._tr("qt_solver_astrometry", "Astrometry.net")),
            ("ANSVR", self._tr("qt_solver_ansvr", "ANSVR (local server)")),
            ("ZESOLVER", self._tr("qt_solver_zesolver", "ZeSolver (optional)")),
            ("NONE", self._tr("qt_solver_none", "None (WCS already present)")),
        ]
        for value, label in solver_options:
            solver_combo.addItem(label, value)
        current_solver = str(self.config.get("solver_method", "ASTAP") or "ASTAP").upper()
        solver_index = next(
            (idx for idx, (value, _label) in enumerate(solver_options) if value == current_solver),
            0,
        )
        solver_combo.setCurrentIndex(solver_index)
        resolved_solver = solver_options[solver_index][0]
        self.config["solver_method"] = resolved_solver
        selection_layout.addRow(
            QLabel(self._tr("qt_field_solver_choice", "Preferred solver"), selection_box),
            solver_combo,
        )
        self.solver_choice_combo = solver_combo
        self._config_fields["solver_method"] = {
            "kind": "combobox",
            "widget": solver_combo,
            "type": str,
            "value_getter": solver_combo.currentData,
        }

        outer_layout.addWidget(selection_box)

        astap_box = QGroupBox(
            self._tr("qt_group_astap", "ASTAP configuration"), group
        )
        astap_layout = QFormLayout(astap_box)
        astap_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_line_edit(
            "astap_executable_path",
            astap_layout,
            self._tr("qt_field_astap_executable", "ASTAP executable"),
            browse_action="file",
            dialog_title=self._tr(
                "qt_dialog_select_astap_executable", "Select ASTAP Executable"
            ),
        )
        self._register_line_edit(
            "astap_data_directory_path",
            astap_layout,
            self._tr("qt_field_astap_data_dir", "ASTAP data directory"),
            browse_action="directory",
            dialog_title=self._tr(
                "qt_dialog_select_astap_data_dir", "Select ASTAP Data Directory"
            ),
        )
        self._register_double_spinbox(
            "astap_default_search_radius",
            astap_layout,
            self._tr("qt_field_astap_search_radius", "Default search radius (°)"),
            minimum=0.1,
            maximum=180.0,
            single_step=0.1,
        )
        self._register_spinbox(
            "astap_default_downsample",
            astap_layout,
            self._tr("qt_field_astap_downsample", "Default downsample"),
            minimum=0,
            maximum=4,
        )
        self._register_spinbox(
            "astap_default_sensitivity",
            astap_layout,
            self._tr("qt_field_astap_sensitivity", "Default sensitivity"),
            minimum=-25,
            maximum=500,
        )
        astap_cap = self._compute_astap_cap()
        self._register_spinbox(
            "astap_max_instances",
            astap_layout,
            self._tr("qt_field_astap_max_instances", "Max ASTAP instances"),
            minimum=1,
            maximum=astap_cap,
        )
        self._register_checkbox(
            "astap_drizzled_fallback_enabled",
            astap_layout,
            self._tr(
                "qt_field_astap_drizzled_fallback",
                "Stacked/drizzled datasets: retry with auto FOV on failure",
            ),
        )

        outer_layout.addWidget(astap_box)

        astrometry_box = QGroupBox(
            self._tr("qt_group_astrometry", "Astrometry.net configuration"), group
        )
        astrometry_layout = QFormLayout(astrometry_box)
        astrometry_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_line_edit(
            "astrometry_api_key",
            astrometry_layout,
            self._tr("qt_field_astrometry_api_key", "API key"),
        )
        self._register_spinbox(
            "astrometry_timeout",
            astrometry_layout,
            self._tr("qt_field_astrometry_timeout", "Timeout (s)"),
            minimum=10,
            maximum=600,
        )
        self._register_spinbox(
            "astrometry_downsample",
            astrometry_layout,
            self._tr("qt_field_astrometry_downsample", "Blind-solve downsample"),
            minimum=1,
            maximum=16,
        )

        outer_layout.addWidget(astrometry_box)

        ansvr_box = QGroupBox(
            self._tr("qt_group_ansvr", "ANSVR notes"),
            group,
        )
        ansvr_layout = QVBoxLayout(ansvr_box)
        ansvr_layout.setContentsMargins(8, 8, 8, 8)
        ansvr_hint = QLabel(
            self._tr(
                "qt_ansvr_hint",
                "ANSVR uses the local Ansvr service (Astrometry.net server).\n"
                "Ensure it is installed and running on your system.",
            ),
            ansvr_box,
        )
        ansvr_hint.setWordWrap(True)
        ansvr_layout.addWidget(ansvr_hint)

        outer_layout.addWidget(ansvr_box)

        zesolver_box = QGroupBox(
            self._tr("qt_group_zesolver", "ZeSolver configuration"),
            group,
        )
        zesolver_layout = QFormLayout(zesolver_box)
        zesolver_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        zesolver_hint = QLabel(
            self._tr(
                "qt_zesolver_hint",
                "ZeSolver is an optional solver. It is only used when installed "
                "and its public API v1 is available; otherwise the legacy solvers "
                "remain untouched.",
            ),
            zesolver_box,
        )
        zesolver_hint.setWordWrap(True)
        zesolver_layout.addRow(zesolver_hint)
        self._register_line_edit(
            "zesolver_resources_path",
            zesolver_layout,
            self._tr(
                "qt_field_zesolver_resources_path",
                "Catalog resources path (optional)",
            ),
            browse_action="directory",
            dialog_title=self._tr(
                "qt_dialog_select_zesolver_resources",
                "Select ZeSolver catalog resources directory",
            ),
        )

        zesolver_gpu_combo = QComboBox(zesolver_box)
        gpu_options = [
            ("auto", self._tr("qt_zesolver_gpu_auto", "Auto")),
            ("disabled", self._tr("qt_zesolver_gpu_disabled", "Disabled")),
            ("required", self._tr("qt_zesolver_gpu_required", "Required")),
        ]
        for value, label in gpu_options:
            zesolver_gpu_combo.addItem(label, value)
        current_gpu = str(self.config.get("zesolver_gpu_policy", "auto") or "auto").lower()
        gpu_index = next(
            (idx for idx, (value, _label) in enumerate(gpu_options) if value == current_gpu),
            0,
        )
        zesolver_gpu_combo.setCurrentIndex(gpu_index)
        zesolver_layout.addRow(
            QLabel(self._tr("qt_field_zesolver_gpu_policy", "GPU policy"), zesolver_box),
            zesolver_gpu_combo,
        )
        self._config_fields["zesolver_gpu_policy"] = {
            "kind": "combobox",
            "widget": zesolver_gpu_combo,
            "type": str,
            "value_getter": zesolver_gpu_combo.currentData,
        }

        outer_layout.addWidget(zesolver_box)

        none_hint = QLabel(
            self._tr(
                "qt_solver_none_hint",
                "No plate solving will be performed. Existing WCS headers must be present.",
            ),
            group,
        )
        none_hint.setWordWrap(True)
        outer_layout.addWidget(none_hint)

        self._solver_panels = {
            "ASTAP": astap_box,
            "ASTROMETRY": astrometry_box,
            "ANSVR": ansvr_box,
            "ZESOLVER": zesolver_box,
        }
        self._solver_none_hint = none_hint

        solver_combo.currentIndexChanged.connect(self._on_solver_choice_changed)  # type: ignore[arg-type]
        self._update_solver_visibility(resolved_solver)

        return group

    def _on_solver_choice_changed(self) -> None:
        if self.solver_choice_combo is None:
            return
        data = self.solver_choice_combo.currentData()
        if data is None:
            data = self.solver_choice_combo.currentText()
        if not isinstance(data, str):
            data = str(data)
        normalized = data.upper().strip()
        if not normalized:
            normalized = "ASTAP"
        self.config["solver_method"] = normalized
        self._update_solver_visibility(normalized)

    def _update_solver_visibility(self, solver_choice: str | None = None) -> None:
        if solver_choice is None:
            solver_choice = str(self.config.get("solver_method", "ASTAP") or "ASTAP")
        normalized = solver_choice.upper().strip()
        if normalized not in self._solver_panels and normalized != "NONE":
            normalized = "ASTAP"
            self.config["solver_method"] = normalized
        for key, panel in self._solver_panels.items():
            panel.setVisible(normalized == key)
        if self._solver_none_hint is not None:
            self._solver_none_hint.setVisible(normalized == "NONE")

    def _create_mosaic_group(self) -> QGroupBox:
        group = QGroupBox(self._tr("qt_group_mosaic", "Mosaic / clustering"), self)
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        group.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)

        self._register_double_spinbox(
            "cluster_panel_threshold",
            layout,
            self._tr("qt_field_cluster_threshold", "Cluster threshold"),
            minimum=0.01,
            maximum=5.0,
            single_step=0.01,
            decimals=2,
        )
        self._register_spinbox(
            "cluster_target_groups",
            layout,
            self._tr("qt_field_cluster_target", "Target groups"),
            minimum=0,
            maximum=999,
        )
        self._register_double_spinbox(
            "cluster_orientation_split_deg",
            layout,
            self._tr("qt_field_cluster_orientation", "Orientation split (°)"),
            minimum=0.0,
            maximum=180.0,
            single_step=1.0,
            decimals=1,
        )

        if ENABLE_PHASE45_UI:
            phase45_box = QGroupBox(
                self._tr("qt_group_phase45", "Phase 4.5 / Super-tiles"),
                group,
            )
            phase45_layout = QFormLayout(phase45_box)
            phase45_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

            self._register_checkbox(
                "inter_master_merge_enable",
                phase45_layout,
                self._tr("qt_checkbox_phase45_enable", "Enable inter-master merge"),
            )

            overlap_spinbox = QDoubleSpinBox()
            overlap_spinbox.setRange(0.0, 100.0)
            overlap_spinbox.setDecimals(1)
            overlap_spinbox.setSingleStep(0.5)
            overlap_fraction = float(self.config.get("inter_master_overlap_threshold", 0.60))
            if not 0.0 <= overlap_fraction <= 1.0:
                overlap_fraction = 0.60
                self.config["inter_master_overlap_threshold"] = overlap_fraction
            overlap_spinbox.setValue(overlap_fraction * 100.0)
            phase45_layout.addRow(
                QLabel(self._tr("qt_field_phase45_overlap", "Overlap ≥ (%)")),
                overlap_spinbox,
            )
            self._config_fields["inter_master_overlap_threshold"] = {
                "kind": "double_spinbox",
                "widget": overlap_spinbox,
                "type": float,
                "value_getter": overlap_spinbox.value,
                "postprocess": lambda value: max(0.0, min(1.0, float(value) / 100.0)),
            }

            method_combo = QComboBox()
            method_options = [
                ("winsor", self._tr("qt_phase45_method_winsor", "Winsorized")),
                ("mean", self._tr("qt_phase45_method_mean", "Mean")),
                ("median", self._tr("qt_phase45_method_median", "Median")),
            ]
            for value, label in method_options:
                method_combo.addItem(label, value)
            current_method = str(self.config.get("inter_master_stack_method", "winsor")).lower()
            method_index = next(
                (idx for idx, (value, _label) in enumerate(method_options) if value == current_method),
                0,
            )
            method_combo.setCurrentIndex(method_index)
            phase45_layout.addRow(
                QLabel(self._tr("qt_field_phase45_method", "Stack method")),
                method_combo,
            )
            self._config_fields["inter_master_stack_method"] = {
                "kind": "combobox",
                "widget": method_combo,
                "type": str,
            }

            self._register_spinbox(
                "inter_master_min_group_size",
                phase45_layout,
                self._tr("qt_field_phase45_min_group", "Minimum group size"),
                minimum=2,
                maximum=512,
            )
            self._register_spinbox(
                "inter_master_max_group",
                phase45_layout,
                self._tr("qt_field_phase45_max_group", "Maximum group size"),
                minimum=2,
                maximum=2048,
            )

            memmap_combo = QComboBox()
            memmap_options = [
                ("auto", self._tr("qt_phase45_memmap_auto", "Auto")),
                ("always", self._tr("qt_phase45_memmap_always", "Always")),
                ("never", self._tr("qt_phase45_memmap_never", "Never")),
            ]
            for value, label in memmap_options:
                memmap_combo.addItem(label, value)
            current_policy = str(self.config.get("inter_master_memmap_policy", "auto")).lower()
            memmap_index = next(
                (idx for idx, (value, _label) in enumerate(memmap_options) if value == current_policy),
                0,
            )
            memmap_combo.setCurrentIndex(memmap_index)
            phase45_layout.addRow(
                QLabel(self._tr("qt_field_phase45_memmap", "Memmap policy")),
                memmap_combo,
            )
            self._config_fields["inter_master_memmap_policy"] = {
                "kind": "combobox",
                "widget": memmap_combo,
                "type": str,
            }

            scale_combo = QComboBox()
            scale_options = [
                ("final", self._tr("qt_phase45_scale_final", "Final scale")),
                ("native", self._tr("qt_phase45_scale_native", "Native scale")),
            ]
            for value, label in scale_options:
                scale_combo.addItem(label, value)
            current_scale = str(self.config.get("inter_master_local_scale", "final")).lower()
            scale_index = next(
                (idx for idx, (value, _label) in enumerate(scale_options) if value == current_scale),
                0,
            )
            scale_combo.setCurrentIndex(scale_index)
            phase45_layout.addRow(
                QLabel(self._tr("qt_field_phase45_local_scale", "Local scale")),
                scale_combo,
            )
            self._config_fields["inter_master_local_scale"] = {
                "kind": "combobox",
                "widget": scale_combo,
                "type": str,
            }

            self._register_checkbox(
                "inter_master_photometry_intragroup",
                phase45_layout,
                self._tr("qt_field_phase45_intragroup", "Intra-group photometry"),
            )
            self._register_checkbox(
                "inter_master_photometry_intersuper",
                phase45_layout,
                self._tr("qt_field_phase45_intersuper", "Inter-super photometry"),
            )
            self._register_double_spinbox(
                "inter_master_photometry_clip_sigma",
                phase45_layout,
                self._tr("qt_field_phase45_clip_sigma", "Photometry clip σ"),
                minimum=0.1,
                maximum=10.0,
                single_step=0.1,
                decimals=2,
            )

            layout.addRow(phase45_box)

        return group

    def _create_quality_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("qt_group_quality", "Cropping / quality / Alt-Az"),
            self,
        )
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        tile_crop_group = QGroupBox(
            self._tr("qt_group_master_tile_crop", "Master tile crop"),
            group,
        )
        tile_crop_layout = QFormLayout(tile_crop_group)
        tile_crop_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._register_checkbox(
            "apply_master_tile_crop",
            tile_crop_layout,
            self._tr("qt_field_apply_master_tile_crop", "Apply master tile crop"),
        )
        self._register_double_spinbox(
            "master_tile_crop_percent",
            tile_crop_layout,
            self._tr("qt_field_master_tile_crop_percent", "Crop percent per edge"),
            minimum=0.0,
            maximum=25.0,
            single_step=0.5,
            decimals=1,
        )
        layout.addWidget(tile_crop_group)

        crop_group = QGroupBox(
            self._tr("qt_group_quality_crop", "Quality crop"),
            group,
        )
        crop_layout = QFormLayout(crop_group)
        crop_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._register_checkbox(
            "quality_crop_enabled",
            crop_layout,
            self._tr("qt_field_quality_crop_enabled", "Enable quality crop"),
        )
        self._register_spinbox(
            "quality_crop_band_px",
            crop_layout,
            self._tr("qt_field_quality_crop_band", "Band width (px)"),
            minimum=4,
            maximum=256,
            single_step=4,
        )
        self._register_double_spinbox(
            "quality_crop_k_sigma",
            crop_layout,
            self._tr("qt_field_quality_crop_k_sigma", "K-sigma"),
            minimum=0.5,
            maximum=5.0,
            single_step=0.1,
            decimals=1,
        )
        self._register_spinbox(
            "quality_crop_min_run",
            crop_layout,
            self._tr("qt_field_quality_crop_min_run", "Minimum run"),
            minimum=1,
            maximum=32,
        )
        self._register_spinbox(
            "quality_crop_margin_px",
            crop_layout,
            self._tr("qt_field_quality_crop_margin", "Margin (px)"),
            minimum=0,
            maximum=64,
        )
        self._register_checkbox(
            "crop_follow_signal",
            crop_layout,
            self._tr("qt_field_crop_follow_signal", "Follow signal when cropping"),
        )
        layout.addWidget(crop_group)

        altaz_group = QGroupBox(
            self._tr("qt_group_altaz_cleanup", "Alt-Az cleanup"),
            group,
        )
        altaz_layout = QFormLayout(altaz_group)
        altaz_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._register_checkbox(
            "altaz_cleanup_enabled",
            altaz_layout,
            self._tr("qt_field_altaz_enabled", "Enable Alt-Az cleanup"),
        )
        self._register_double_spinbox(
            "altaz_margin_percent",
            altaz_layout,
            self._tr("qt_field_altaz_margin", "Margin (%)"),
            minimum=0.0,
            maximum=50.0,
            single_step=0.5,
            decimals=1,
        )
        self._register_double_spinbox(
            "altaz_decay",
            altaz_layout,
            self._tr("qt_field_altaz_decay", "Decay"),
            minimum=0.0,
            maximum=2.0,
            single_step=0.05,
            decimals=2,
        )
        self._register_checkbox(
            "altaz_nanize",
            altaz_layout,
            self._tr("qt_field_altaz_nanize", "Convert Alt-Az gaps to NaN"),
        )
        self._register_double_spinbox(
            "altaz_nanize_threshold",
            altaz_layout,
            self._tr("qt_field_altaz_nanize_threshold", "ALT-AZ nanize threshold"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.01,
            decimals=3,
        )
        binding = self._config_fields.get("altaz_nanize_threshold")
        if binding and binding.get("widget"):
            binding["widget"].setToolTip(
                self._tr(
                    "qt_field_altaz_nanize_threshold_tooltip",
                    "Pixels where the ALT-AZ mask opacity is <= this threshold are treated as invalid (NaN/0). Increase to remove more border ramps.",
                )
            )
        layout.addWidget(altaz_group)

        quality_gate_group = QGroupBox(
            self._tr("qt_group_quality_gate", "Master tile quality gate"),
            group,
        )
        quality_gate_layout = QFormLayout(quality_gate_group)
        quality_gate_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._register_checkbox(
            "quality_gate_enabled",
            quality_gate_layout,
            self._tr("qt_field_quality_gate_enabled", "Enable quality gate"),
        )
        self._register_checkbox(
            "quality_gate_move_rejects",
            quality_gate_layout,
            self._tr("qt_field_quality_gate_move", "Move rejected frames to subfolder"),
        )
        self._register_double_spinbox(
            "quality_gate_threshold",
            quality_gate_layout,
            self._tr("qt_field_quality_gate_threshold", "Threshold"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.01,
            decimals=2,
        )
        self._register_spinbox(
            "quality_gate_edge_band_px",
            quality_gate_layout,
            self._tr("qt_field_quality_gate_edge", "Edge band (px)"),
            minimum=0,
            maximum=4096,
        )
        self._register_double_spinbox(
            "quality_gate_k_sigma",
            quality_gate_layout,
            self._tr("qt_field_quality_gate_k_sigma", "K-sigma"),
            minimum=0.0,
            maximum=10.0,
            single_step=0.1,
            decimals=1,
        )
        self._register_spinbox(
            "quality_gate_erode_px",
            quality_gate_layout,
            self._tr("qt_field_quality_gate_erode", "Erode (px)"),
            minimum=0,
            maximum=512,
        )
        layout.addWidget(quality_gate_group)

        coverage_group = QGroupBox(
            self._tr("qt_group_two_pass", "Two-pass coverage renormalization"),
            group,
        )
        coverage_layout = QFormLayout(coverage_group)
        coverage_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._register_checkbox(
            "two_pass_coverage_renorm",
            coverage_layout,
            self._tr(
                "qt_field_two_pass_enabled",
                "Enable two-pass coverage renormalization",
            ),
        )
        self._register_spinbox(
            "two_pass_cov_sigma_px",
            coverage_layout,
            self._tr("qt_field_two_pass_sigma", "Sigma radius (px)"),
            minimum=0,
            maximum=512,
            single_step=5,
        )

        gain_widget = QWidget(coverage_group)
        gain_layout = QHBoxLayout(gain_widget)
        gain_layout.setContentsMargins(0, 0, 0, 0)
        gain_layout.setSpacing(6)

        gain_min_spin = QDoubleSpinBox(gain_widget)
        gain_min_spin.setRange(0.1, 5.0)
        gain_min_spin.setSingleStep(0.01)
        gain_min_spin.setDecimals(2)
        gain_max_spin = QDoubleSpinBox(gain_widget)
        gain_max_spin.setRange(0.1, 5.0)
        gain_max_spin.setSingleStep(0.01)
        gain_max_spin.setDecimals(2)

        gain_clip = self.config.get("two_pass_cov_gain_clip", [0.85, 1.18])
        if not (
            isinstance(gain_clip, (list, tuple))
            and len(gain_clip) >= 2
        ):
            gain_clip = [0.85, 1.18]
            self.config["two_pass_cov_gain_clip"] = list(gain_clip)
        gain_min_spin.setValue(float(gain_clip[0]))
        gain_max_spin.setValue(float(gain_clip[1]))

        gain_layout.addWidget(gain_min_spin)
        gain_layout.addWidget(QLabel("→", gain_widget))
        gain_layout.addWidget(gain_max_spin)

        coverage_layout.addRow(
            QLabel(self._tr("qt_field_two_pass_gain", "Gain clip range")),
            gain_widget,
        )
        self._config_fields["two_pass_cov_gain_clip"] = {
            "kind": "composite",
            "widget": (gain_min_spin, gain_max_spin),
            "type": list,
            "value_getter": lambda: [
                float(gain_min_spin.value()),
                float(gain_max_spin.value()),
            ],
        }

        layout.addWidget(coverage_group)

        return group

    def _create_stacking_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("stacking_options_frame_title", "Stacking Options (Master Tiles)"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        norm_combo = QComboBox(group)
        norm_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        norm_options = [
            ("none", self._tr("norm_method_none", "None")),
            ("linear_fit", self._tr("norm_method_linear_fit", "Linear Fit (Sky)")),
            ("sky_mean", self._tr("norm_method_sky_mean", "Sky Mean Subtraction")),
        ]
        for value, label in norm_options:
            norm_combo.addItem(label, value)
        current_norm = str(self.config.get("stacking_normalize_method", "linear_fit"))
        norm_index = next(
            (idx for idx, (value, _label) in enumerate(norm_options) if value == current_norm),
            0,
        )
        norm_combo.setCurrentIndex(norm_index)
        layout.addRow(QLabel(self._tr("stacking_norm_method_label", "Normalization:")), norm_combo)
        self._config_fields["stacking_normalize_method"] = {
            "kind": "combobox",
            "widget": norm_combo,
            "type": str,
            "value_getter": norm_combo.currentData,
        }

        weight_combo = QComboBox(group)
        weight_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        weight_options = [
            ("none", self._tr("weight_method_none", "None")),
            ("noise_variance", self._tr("weight_method_noise_variance", "Noise Variance (1/σ²)")),
            ("noise_fwhm", self._tr("weight_method_noise_fwhm", "Noise + FWHM")),
        ]
        for value, label in weight_options:
            weight_combo.addItem(label, value)
        current_weight = str(self.config.get("stacking_weighting_method", "noise_variance"))
        weight_index = next(
            (idx for idx, (value, _label) in enumerate(weight_options) if value == current_weight),
            0,
        )
        weight_combo.setCurrentIndex(weight_index)
        layout.addRow(QLabel(self._tr("stacking_weight_method_label", "Weighting:")), weight_combo)
        self._config_fields["stacking_weighting_method"] = {
            "kind": "combobox",
            "widget": weight_combo,
            "type": str,
            "value_getter": weight_combo.currentData,
        }

        reject_combo = QComboBox(group)
        reject_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        reject_options = [
            ("none", self._tr("reject_algo_none", "None")),
            ("kappa_sigma", self._tr("reject_algo_kappa_sigma", "Kappa-Sigma Clip")),
            (
                "winsorized_sigma_clip",
                self._tr("reject_algo_winsorized_sigma_clip", "Winsorized Sigma Clip"),
            ),
        ]
        for value, label in reject_options:
            reject_combo.addItem(label, value)
        current_reject = str(
            self.config.get("stacking_rejection_algorithm", "winsorized_sigma_clip")
        )
        reject_index = next(
            (idx for idx, (value, _label) in enumerate(reject_options) if value == current_reject),
            0,
        )
        reject_combo.setCurrentIndex(reject_index)
        layout.addRow(QLabel(self._tr("stacking_reject_algo_label", "Rejection Algorithm:")), reject_combo)
        self._config_fields["stacking_rejection_algorithm"] = {
            "kind": "combobox",
            "widget": reject_combo,
            "type": str,
            "value_getter": reject_combo.currentData,
        }

        self._register_double_spinbox(
            "stacking_kappa_low",
            layout,
            self._tr("stacking_kappa_low_label", "Kappa Low:"),
            minimum=0.1,
            maximum=10.0,
            single_step=0.1,
            decimals=2,
        )
        self._register_double_spinbox(
            "stacking_kappa_high",
            layout,
            self._tr("stacking_kappa_high_label", "Kappa High:"),
            minimum=0.1,
            maximum=10.0,
            single_step=0.1,
            decimals=2,
        )

        winsor_value = self.config.get("stacking_winsor_limits", (0.05, 0.05))

        def _format_winsor_pair(low: float, high: float) -> str:
            def _fmt(value: float) -> str:
                text = f"{value:.3f}"
                if "." in text:
                    text = text.rstrip("0").rstrip(".")
                return text or "0"

            return f"{_fmt(low)},{_fmt(high)}"

        def _parse_winsor_value(value: Any) -> Tuple[float, float]:
            if isinstance(value, str):
                parts = [segment.strip() for segment in value.split(",") if segment.strip()]
                if len(parts) >= 2:
                    try:
                        return float(parts[0]), float(parts[1])
                    except ValueError:
                        return (0.05, 0.05)
                return (0.05, 0.05)
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                try:
                    return float(value[0]), float(value[1])
                except (TypeError, ValueError):
                    return (0.05, 0.05)
            return (0.05, 0.05)

        parsed_winsor = _parse_winsor_value(winsor_value)
        self.config["stacking_winsor_limits"] = _format_winsor_pair(
            parsed_winsor[0], parsed_winsor[1]
        )

        winsor_container = QWidget(group)
        winsor_layout = QHBoxLayout(winsor_container)
        winsor_layout.setContentsMargins(0, 0, 0, 0)
        winsor_layout.setSpacing(6)

        winsor_low = QDoubleSpinBox(winsor_container)
        winsor_low.setRange(0.0, 0.49)
        winsor_low.setDecimals(3)
        winsor_low.setSingleStep(0.01)
        winsor_low.setValue(parsed_winsor[0])

        winsor_high = QDoubleSpinBox(winsor_container)
        winsor_high.setRange(0.0, 0.49)
        winsor_high.setDecimals(3)
        winsor_high.setSingleStep(0.01)
        winsor_high.setValue(parsed_winsor[1])

        winsor_layout.addWidget(winsor_low)
        winsor_layout.addWidget(QLabel("→", winsor_container))
        winsor_layout.addWidget(winsor_high)

        layout.addRow(
            QLabel(self._tr("stacking_winsor_limits_label", "Winsor Limits (low,high):")),
            winsor_container,
        )

        winsor_note = QLabel(
            self._tr("stacking_winsor_note", "(e.g., 0.05,0.05 for 5% each side)"),
            group,
        )
        winsor_note.setWordWrap(True)
        layout.addRow(QLabel(""), winsor_note)

        self._config_fields["stacking_winsor_limits"] = {
            "kind": "composite",
            "widget": (winsor_low, winsor_high),
            "type": str,
            "value_getter": lambda: _format_winsor_pair(
                float(winsor_low.value()), float(winsor_high.value())
            ),
        }

        combine_combo = QComboBox(group)
        combine_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        combine_options = [
            ("mean", self._tr("combine_method_mean", "Mean")),
            ("median", self._tr("combine_method_median", "Median")),
        ]
        for value, label in combine_options:
            combine_combo.addItem(label, value)
        current_combine = str(self.config.get("stacking_final_combine_method", "mean"))
        combine_index = next(
            (idx for idx, (value, _label) in enumerate(combine_options) if value == current_combine),
            0,
        )
        combine_combo.setCurrentIndex(combine_index)
        layout.addRow(
            QLabel(self._tr("stacking_final_combine_label", "Final Combine:")),
            combine_combo,
        )
        self._config_fields["stacking_final_combine_method"] = {
            "kind": "combobox",
            "widget": combine_combo,
            "type": str,
            "value_getter": combine_combo.currentData,
        }

        # Global mosaic coadd method (Phase 4)
        global_coadd_combo = QComboBox(group)
        global_coadd_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        global_coadd_options = [
            ("kappa_sigma", self._tr("global_coadd_method_kappa_sigma", "Global coadd: Kappa-Sigma")),
            ("winsorized", self._tr("global_coadd_method_winsorized", "Global coadd: Winsorized")),
            ("mean", self._tr("global_coadd_method_mean", "Global coadd: Mean")),
            ("median", self._tr("global_coadd_method_median", "Global coadd: Median")),
        ]
        for value, label in global_coadd_options:
            global_coadd_combo.addItem(label, value)
        current_global_coadd = (
            str(self.config.get("global_coadd_method", "kappa_sigma") or "kappa_sigma")
            .strip()
            .lower()
        )
        global_coadd_index = next(
            (
                idx
                for idx, (value, _label) in enumerate(global_coadd_options)
                if value == current_global_coadd
            ),
            0,
        )
        global_coadd_combo.setCurrentIndex(global_coadd_index)
        layout.addRow(
            QLabel(
                self._tr(
                    "global_coadd_method_label",
                    "Global mosaic coadd method:",
                )
            ),
            global_coadd_combo,
        )
        self._config_fields["global_coadd_method"] = {
            "kind": "combobox",
            "widget": global_coadd_combo,
            "type": str,
            "value_getter": global_coadd_combo.currentData,
        }

        self._register_checkbox(
            "poststack_equalize_rgb",
            layout,
            self._tr("stacking_post_equalize_rgb_label", "Equalize RGB (per sub-stack):"),
        )

        # --- Canonical Coverage controls (decision K; replaces legacy radial) ---
        self._register_checkbox(
            "coverage_support_taper",
            layout,
            self._tr("stacking_coverage_support_taper_label", "Coverage support taper:"),
            default=True,
        )
        taper_note = QLabel(
            self._tr(
                "stacking_coverage_support_taper_note",
                "Smoothly fades stacking support at the coverage boundary.",
            ),
            group,
        )
        taper_note.setWordWrap(True)
        layout.addRow(QLabel(""), taper_note)

        self._register_checkbox(
            "coverage_aware_reconstruction",
            layout,
            self._tr("stacking_coverage_reconstruction_label", "Coverage-aware reconstruction:"),
        )
        recon_note = QLabel(
            self._tr(
                "stacking_coverage_reconstruction_note",
                "Preview coverage-aware final reconstruction (OFF by default).",
            ),
            group,
        )
        recon_note.setWordWrap(True)
        layout.addRow(QLabel(""), recon_note)

        return group

    def _create_aesthetic_output_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("qt_group_aesthetic_output", "Aesthetic output (advanced)"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        hole_fill_checkbox = self._register_checkbox(
            "aesthetic_hole_fill_enabled",
            layout,
            self._tr("qt_field_aesthetic_hole_fill_enabled", "Aesthetic hole fill"),
        )
        hole_fill_checkbox.setToolTip(
            self._tr(
                "qt_field_aesthetic_hole_fill_tip",
                "Fill residual visual holes in the aesthetic FITS branch only.",
            )
        )
        self._register_spinbox(
            "aesthetic_hole_fill_max_radius_px",
            layout,
            self._tr("qt_field_aesthetic_hole_fill_radius", "Hole fill radius (px)"),
            minimum=4,
            maximum=512,
            single_step=4,
        )
        self._register_double_spinbox(
            "aesthetic_hole_fill_blend",
            layout,
            self._tr("qt_field_aesthetic_hole_fill_blend", "Hole fill blend / feather"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.05,
            decimals=2,
        )
        self._register_checkbox(
            "aesthetic_hole_fill_only_near_seams",
            layout,
            self._tr("qt_field_aesthetic_hole_fill_near_seams", "Only fill near seams"),
        )
        guard_checkbox = self._register_checkbox(
            "aesthetic_hole_fill_protect_stars_details",
            layout,
            self._tr(
                "qt_field_aesthetic_hole_fill_guard",
                "Protect stars and fine details during fill",
            ),
        )
        guard_checkbox.setToolTip(
            self._tr(
                "qt_field_aesthetic_hole_fill_guard_tip",
                "Reduces hole-fill influence over bright stars and high-detail regions.",
            )
        )

        return group

    def _create_final_assembly_group(self, parent: QWidget | None = None) -> QFrame:
        container = parent or self
        header_text = self._tr("qt_group_final_assembly", "Final assembly & output")
        group_frame = QFrame(container)
        group_frame.setFrameShape(QFrame.StyledPanel)
        group_frame.setFrameShadow(QFrame.Raised)
        layout = QVBoxLayout(group_frame)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        title_label = QLabel(header_text, group_frame)
        title_font = title_label.font()
        title_font.setBold(True)
        title_label.setFont(title_font)
        layout.addWidget(title_label)

        general_box = QWidget(group_frame)
        general_layout = QFormLayout(general_box)
        general_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        method_combo = QComboBox(general_box)
        method_options = [
            (
                "reproject_coadd",
                self._tr("qt_final_method_reproject", "Reproject co-add"),
            ),
            (
                "incremental",
                self._tr("qt_final_method_incremental", "Incremental assembly"),
            ),
        ]
        for value, label in method_options:
            method_combo.addItem(label, value)
        current_method = str(self.config.get("final_assembly_method", "reproject_coadd"))
        method_index = next(
            (idx for idx, (value, _label) in enumerate(method_options) if value == current_method),
            0,
        )
        method_combo.setCurrentIndex(method_index)
        general_layout.addRow(
            QLabel(self._tr("qt_field_final_assembly_method", "Assembly method")),
            method_combo,
        )
        self._config_fields["final_assembly_method"] = {
            "kind": "combobox",
            "widget": method_combo,
            "type": str,
            "value_getter": method_combo.currentData,
        }

        self._register_checkbox(
            "match_background_for_final",
            general_layout,
            self._tr("qt_field_match_background", "Match background in final mosaic"),
        )
        tile_weight_checkbox = self._register_checkbox(
            "enable_tile_weighting",
            general_layout,
            self._tr("qt_field_tile_weighting", "Tile weighting (recommended)"),
        )
        self._register_checkbox(
            "save_final_as_uint16",
            general_layout,
            self._tr("qt_field_save_final_uint16", "Save final mosaic as uint16"),
        )
        self._register_checkbox(
            "legacy_rgb_cube",
            general_layout,
            self._tr("qt_field_legacy_rgb_cube", "Legacy RGB cube layout"),
        )

        export_aesthetic_checkbox = self._register_checkbox(
            "export_aesthetic_fits",
            general_layout,
            self._tr("qt_field_export_aesthetic_fits", "Export dual FITS (science + aesthetic)"),
        )
        export_aesthetic_checkbox.setToolTip(
            self._tr(
                "qt_field_export_aesthetic_fits_tip",
                "When enabled, ZeMosaic writes both scientific and aesthetic FITS outputs in one run.",
            )
        )
        self._register_line_edit(
            "scientific_fits_suffix",
            general_layout,
            self._tr("qt_field_scientific_fits_suffix", "Scientific FITS suffix"),
        )
        self._register_line_edit(
            "aesthetic_fits_suffix",
            general_layout,
            self._tr("qt_field_aesthetic_fits_suffix", "Aesthetic FITS suffix"),
        )

        dbe_checkbox = self._register_checkbox(
            "final_mosaic_dbe_enabled",
            general_layout,
            self._tr(
                "qt_field_final_mosaic_dbe",
                "Dynamic Background Extraction (DBE) on final mosaic",
            ),
        )
        dbe_strength_label = QLabel(
            self._tr("qt_field_final_mosaic_dbe_strength", "DBE strength"),
            general_box,
        )
        dbe_strength_combo = QComboBox(general_box)
        dbe_strength_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        dbe_strength_options = [
            ("weak", self._tr("qt_dbe_strength_weak", "Weak")),
            ("normal", self._tr("qt_dbe_strength_normal", "Normal")),
            ("strong", self._tr("qt_dbe_strength_strong", "Strong")),
        ]
        for value, label in dbe_strength_options:
            dbe_strength_combo.addItem(label, value)

        stored_strength = str(self.config.get("final_mosaic_dbe_strength", "normal") or "normal").strip().lower()
        known_strength_values = {value for value, _ in dbe_strength_options}
        initial_custom_strength = stored_strength == "custom"
        if stored_strength in known_strength_values:
            strength_index = next(
                (idx for idx, (value, _label) in enumerate(dbe_strength_options) if value == stored_strength),
                1,
            )
        else:
            strength_index = 1
        dbe_strength_combo.setCurrentIndex(strength_index)
        general_layout.addRow(dbe_strength_label, dbe_strength_combo)

        dbe_strength_state = {"user_changed": False}

        def _dbe_strength_getter(
            combo_ref: QComboBox = dbe_strength_combo,
            state_ref: Dict[str, bool] = dbe_strength_state,
            preserve_custom: bool = initial_custom_strength,
        ) -> str:
            if preserve_custom and not state_ref.get("user_changed", False):
                return "custom"
            data = combo_ref.currentData()
            if isinstance(data, str) and data:
                return data
            return "normal"

        self._config_fields["final_mosaic_dbe_strength"] = {
            "kind": "combobox",
            "widget": dbe_strength_combo,
            "type": str,
            "value_getter": _dbe_strength_getter,
        }

        def _on_dbe_strength_changed(_index: int) -> None:
            dbe_strength_state["user_changed"] = True
            self._sync_config_key_from_widget("final_mosaic_dbe_strength")

        dbe_strength_combo.currentIndexChanged.connect(_on_dbe_strength_changed)  # type: ignore[arg-type]

        def _update_dbe_strength_enabled(enabled: bool) -> None:
            dbe_strength_combo.setEnabled(enabled)
            dbe_strength_label.setEnabled(enabled)

        _update_dbe_strength_enabled(bool(dbe_checkbox.isChecked()))
        dbe_checkbox.toggled.connect(_update_dbe_strength_enabled)  # type: ignore[arg-type]

        self._register_checkbox(
            "incremental_feather_parity",
            general_layout,
            self._tr("qt_field_incremental_parity", "Force incremental feather parity"),
        )
        self._register_checkbox(
            "auto_limit_frames_per_master_tile",
            general_layout,
            self._tr("qt_field_auto_limit_frames", "Auto-limit frames per master tile"),
        )
        num_workers_label = QLabel(
            self._tr("num_workers_label", "Processing Threads:"),
            general_box,
        )
        num_workers_spinbox = QSpinBox(general_box)
        cpu_cores = os.cpu_count() or 0
        max_spin_workers = 16
        if cpu_cores:
            max_spin_workers = max(1, cpu_cores) * 2
            if max_spin_workers > 32:
                max_spin_workers = 32
        num_workers_spinbox.setRange(0, max_spin_workers)
        raw_num_workers = self.config.get("num_processing_workers", 0)
        try:
            parsed_num_workers = int(raw_num_workers)
        except (TypeError, ValueError):
            parsed_num_workers = 0
        if parsed_num_workers < 0:
            parsed_num_workers = 0
        if parsed_num_workers > max_spin_workers:
            parsed_num_workers = max_spin_workers
        num_workers_spinbox.setValue(parsed_num_workers)
        self.config["num_processing_workers"] = parsed_num_workers
        threads_row = QWidget(general_box)
        threads_layout = QHBoxLayout(threads_row)
        threads_layout.setContentsMargins(0, 0, 0, 0)
        threads_layout.setSpacing(8)
        threads_layout.addWidget(num_workers_spinbox, 0)
        num_workers_note = QLabel(
            self._tr(
                "num_workers_note", "(0 = auto, based on CPU cores)"
            ),
            threads_row,
        )
        num_workers_note.setWordWrap(True)
        num_workers_note.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        threads_layout.addWidget(num_workers_note, 1)
        general_layout.addRow(num_workers_label, threads_row)
        self._config_fields["num_processing_workers"] = {
            "kind": "spinbox",
            "widget": num_workers_spinbox,
            "type": int,
        }

        self._register_spinbox(
            "assembly_process_workers",
            general_layout,
            self._tr("qt_field_assembly_workers", "Assembly workers (0 = auto)"),
            minimum=0,
            maximum=64,
        )
        self._register_spinbox(
            "winsor_max_frames_per_pass",
            general_layout,
            self._tr("qt_field_winsor_max_frames", "Winsor max frames / pass (0 = auto)"),
            minimum=0,
            maximum=9999,
        )
        self._register_spinbox(
            "winsor_worker_limit",
            general_layout,
            self._tr("qt_field_winsor_worker_limit", "Winsor worker limit"),
            minimum=0,
            maximum=64,
        )
        self._register_spinbox(
            "max_raw_per_master_tile",
            general_layout,
            self._tr("qt_field_max_raw_per_tile", "Max raw frames per master tile (0 = unlimited)"),
            minimum=0,
            maximum=9999,
        )

        layout.addWidget(general_box)

        intertile_box = QGroupBox(
            self._tr("qt_group_intertile", "Intertile blending"),
            group_frame,
        )
        intertile_layout = QFormLayout(intertile_box)
        intertile_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_checkbox(
            "intertile_photometric_match",
            intertile_layout,
            self._tr("qt_field_intertile_match", "Photometric match between tiles"),
        )
        self._register_checkbox(
            "use_auto_intertile",
            intertile_layout,
            self._tr("qt_field_use_auto_intertile", "Auto-adjust intertile parameters"),
        )
        patchwork_checkbox = self._register_checkbox(
            "patchwork_suppressor_enabled",
            intertile_layout,
            self._tr("qt_field_patchwork_suppressor", "Patchwork suppressor"),
        )
        patchwork_checkbox.setToolTip(
            self._tr(
                "qt_field_patchwork_suppressor_tip",
                "Reduce visible tile imprint in overlaps when master tiles have different depth or background.",
            )
        )
        self._register_spinbox(
            "intertile_preview_size",
            intertile_layout,
            self._tr("qt_field_intertile_preview", "Preview size (px)"),
            minimum=128,
            maximum=4096,
            single_step=64,
        )
        self._register_double_spinbox(
            "intertile_overlap_min",
            intertile_layout,
            self._tr("qt_field_intertile_overlap", "Minimum overlap"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.01,
            decimals=2,
        )
        self._register_double_pair(
            "intertile_sky_percentile",
            intertile_layout,
            self._tr("qt_field_intertile_sky", "Sky percentile range"),
            minimum=0.0,
            maximum=100.0,
            single_step=0.5,
            decimals=1,
            default=(30.0, 70.0),
        )
        self._register_double_spinbox(
            "intertile_robust_clip_sigma",
            intertile_layout,
            self._tr("qt_field_intertile_clip", "Robust clip σ"),
            minimum=0.1,
            maximum=10.0,
            single_step=0.1,
            decimals=2,
        )
        self._register_checkbox(
            "intertile_global_recenter",
            intertile_layout,
            self._tr("qt_field_intertile_recenter", "Global recenter after stacking"),
        )
        self._register_double_pair(
            "intertile_recenter_clip",
            intertile_layout,
            self._tr("qt_field_intertile_recenter_clip", "Recenter clip range"),
            minimum=0.1,
            maximum=5.0,
            single_step=0.01,
            decimals=2,
            default=(0.85, 1.18),
        )
        self._intertile_group = intertile_box
        layout.addWidget(intertile_box)

        center_box = QGroupBox(
            self._tr("qt_group_center_out", "Center-out normalization"),
            group_frame,
        )
        center_layout = QFormLayout(center_box)
        center_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_checkbox(
            "center_out_normalization_p3",
            center_layout,
            self._tr("qt_field_center_out_enable", "Enable center-out normalization"),
        )
        self._register_spinbox(
            "p3_center_preview_size",
            center_layout,
            self._tr("qt_field_center_preview", "Preview size (px)"),
            minimum=64,
            maximum=2048,
            single_step=32,
        )
        self._register_double_spinbox(
            "p3_center_min_overlap_fraction",
            center_layout,
            self._tr("qt_field_center_overlap", "Minimum overlap fraction"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.01,
            decimals=2,
        )
        self._register_double_pair(
            "p3_center_sky_percentile",
            center_layout,
            self._tr("qt_field_center_sky", "Sky percentile range"),
            minimum=0.0,
            maximum=100.0,
            single_step=1.0,
            decimals=1,
            default=(25.0, 60.0),
        )
        self._register_double_spinbox(
            "p3_center_robust_clip_sigma",
            center_layout,
            self._tr("qt_field_center_clip", "Robust clip σ"),
            minimum=0.1,
            maximum=10.0,
            single_step=0.1,
            decimals=2,
        )

        anchor_mode_combo = QComboBox(center_box)
        anchor_mode_options = [
            (
                "auto_central_quality",
                self._tr("qt_center_anchor_auto", "Auto central quality"),
            ),
            (
                "central_only",
                self._tr("qt_center_anchor_central", "Central only"),
            ),
        ]
        for value, label in anchor_mode_options:
            anchor_mode_combo.addItem(label, value)
        current_anchor_mode = str(self.config.get("center_out_anchor_mode", "auto_central_quality"))
        anchor_mode_index = next(
            (idx for idx, (value, _label) in enumerate(anchor_mode_options) if value == current_anchor_mode),
            0,
        )
        anchor_mode_combo.setCurrentIndex(anchor_mode_index)
        center_layout.addRow(
            QLabel(self._tr("qt_field_center_anchor_mode", "Anchor mode")),
            anchor_mode_combo,
        )
        self._config_fields["center_out_anchor_mode"] = {
            "kind": "combobox",
            "widget": anchor_mode_combo,
            "type": str,
            "value_getter": anchor_mode_combo.currentData,
        }

        self._register_spinbox(
            "anchor_quality_probe_limit",
            center_layout,
            self._tr("qt_field_anchor_probe_limit", "Anchor probe limit"),
            minimum=1,
            maximum=50,
        )
        self._register_double_pair(
            "anchor_quality_span_range",
            center_layout,
            self._tr("qt_field_anchor_span", "Anchor span range"),
            minimum=0.0,
            maximum=20.0,
            single_step=0.01,
            decimals=3,
            default=(0.02, 6.0),
        )
        self._register_double_spinbox(
            "anchor_quality_median_clip_sigma",
            center_layout,
            self._tr("qt_field_anchor_clip", "Anchor median clip σ"),
            minimum=0.1,
            maximum=10.0,
            single_step=0.1,
            decimals=2,
        )

        layout.addWidget(center_box)

        post_box = QGroupBox(
            self._tr("qt_group_poststack", "Post-stack anchor review"),
            group_frame,
        )
        post_layout = QFormLayout(post_box)
        post_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_checkbox(
            "enable_poststack_anchor_review",
            post_layout,
            self._tr("qt_field_poststack_enable", "Enable post-stack review"),
        )
        self._register_spinbox(
            "poststack_anchor_probe_limit",
            post_layout,
            self._tr("qt_field_poststack_probe", "Probe limit"),
            minimum=1,
            maximum=20,
        )
        self._register_double_pair(
            "poststack_anchor_span_range",
            post_layout,
            self._tr("qt_field_poststack_span", "Span range"),
            minimum=0.0,
            maximum=20.0,
            single_step=0.01,
            decimals=3,
            default=(0.004, 10.0),
        )
        self._register_double_spinbox(
            "poststack_anchor_median_clip_sigma",
            post_layout,
            self._tr("qt_field_poststack_clip", "Median clip σ"),
            minimum=0.1,
            maximum=10.0,
            single_step=0.1,
            decimals=2,
        )
        self._register_double_spinbox(
            "poststack_anchor_min_improvement",
            post_layout,
            self._tr("qt_field_poststack_min_improve", "Min. improvement"),
            minimum=0.0,
            maximum=1.0,
            single_step=0.01,
            decimals=2,
        )
        self._register_checkbox(
            "poststack_anchor_use_overlap_affine",
            post_layout,
            self._tr("qt_field_poststack_use_overlap", "Use overlap affine adjustment"),
        )
        self._poststack_group = post_box
        layout.addWidget(post_box)

        return group_frame

    def _create_system_resources_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr(
                "qt_group_system_resources",
                "System resources & temporary storage",
            ),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        # ZM-ZEGRID-R35A: plain-language storage UX (implementation jargon such as
        # "memmap"/"coadd intermediates" is hidden; the engine still uses memmap).
        self._register_checkbox(
            "coadd_use_memmap",
            layout,
            self._tr(
                "qt_field_use_disk_backed",
                "Use disk-backed intermediates to reduce RAM usage",
            ),
        )

        self._register_directory_picker(
            "temporary_work_dir",
            layout,
            self._tr("qt_field_temporary_work_dir", "Temporary working directory"),
            dialog_title=self._tr(
                "qt_dialog_select_temporary_work_dir", "Select temporary working directory"
            ),
        )
        try:
            _temp_hint = QLabel(
                self._tr(
                    "qt_hint_temporary_work_dir",
                    "Leave empty to use the output folder. Large temporary files go here; "
                    "final results always stay in the output folder.",
                )
            )
            _temp_hint.setWordWrap(True)
            layout.addRow(_temp_hint)
        except Exception:
            pass

        cleanup_cb = self._register_checkbox(
            "cleanup_temp_artifacts",
            layout,
            self._tr(
                "qt_field_cleanup_temp_artifacts",
                "Delete temporary working files after the run",
            ),
        )
        # The historical ``coadd_cleanup_memmap`` intent is driven by the SAME
        # user-visible checkbox so no capability is lost.
        try:
            self._config_fields["cleanup_temp_artifacts"]["postprocess"] = (
                self._postprocess_cleanup_temp_artifacts
            )
            self.config["coadd_cleanup_memmap"] = bool(self.config.get("cleanup_temp_artifacts", True))
        except Exception:
            pass

        telemetry_box = QGroupBox(
            self._tr("qt_resource_telemetry_group_title", "Resource Telemetry"),
            group,
        )
        telemetry_layout = QFormLayout(telemetry_box)
        telemetry_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self._register_checkbox(
            "enable_resource_telemetry",
            telemetry_layout,
            self._tr("qt_enable_resource_telemetry_label", "Enable resource telemetry (CPU/GPU monitor)"),
        )
        self.resource_monitor_label = QLabel("")
        self.resource_monitor_label.setObjectName("resource_monitor_label")
        self.resource_monitor_label.setWordWrap(True)
        telemetry_layout.addRow(self.resource_monitor_label)
        layout.addRow(telemetry_box)

        cache_combo = QComboBox(group)
        cache_options = [
            ("run_end", self._tr("qt_cache_retention_run_end", "Release caches at run end")),
            ("per_tile", self._tr("qt_cache_retention_per_tile", "Clear caches after each tile")),
            ("keep", self._tr("qt_cache_retention_keep", "Keep caches between runs")),
        ]
        for value, label in cache_options:
            cache_combo.addItem(label, value)
        current_cache_mode = str(self.config.get("cache_retention", "run_end")).lower()
        cache_index = next(
            (idx for idx, (value, _label) in enumerate(cache_options) if value == current_cache_mode),
            0,
        )
        cache_combo.setCurrentIndex(cache_index)
        layout.addRow(
            QLabel(self._tr("qt_field_cache_retention", "Cache retention")),
            cache_combo,
        )
        self._config_fields["cache_retention"] = {
            "kind": "combobox",
            "widget": cache_combo,
            "type": str,
        }

        return group

    def _create_skin_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("qt_group_skin_theme", "Theme"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        combo = QComboBox(group)
        combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        options = [
            ("system", self._tr("qt_theme_option_system", "System default")),
            ("dark", self._tr("qt_theme_option_dark", "Dark")),
            ("light", self._tr("qt_theme_option_light", "Light")),
        ]
        for value, label in options:
            combo.addItem(label, value)
        current_mode = str(self.config.get("qt_theme_mode", "system") or "system").lower()
        index = next(
            (idx for idx, (value, _label) in enumerate(options) if value == current_mode),
            0,
        )
        combo.setCurrentIndex(index)
        layout.addRow(
            QLabel(self._tr("qt_field_theme_mode", "Theme mode"), group),
            combo,
        )
        self.theme_mode_combo = combo
        combo.currentIndexChanged.connect(self._on_theme_mode_changed)  # type: ignore[arg-type]
        self._config_fields["qt_theme_mode"] = {
            "kind": "combobox",
            "widget": combo,
            "type": str,
            "value_getter": combo.currentData,
        }

        return group

    def _create_language_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("qt_group_language_title", "Language"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        language_label = QLabel(self._tr("language_selector_label", "Language:"), group)

        combo = QComboBox(group)
        available_langs = set(self._resolve_available_languages())
        option_entries: List[Tuple[str, str]] = []
        for code, key, fallback in LANGUAGE_OPTION_DEFINITIONS:
            if code in available_langs or not available_langs:
                option_entries.append((code, self._tr(key, fallback)))
        if not option_entries:
            option_entries = [
                ("en", self._tr("language_name_en", "English (EN)")),
                ("fr", self._tr("language_name_fr", "Français (FR)")),
            ]
        for code, label_text in option_entries:
            combo.addItem(label_text, code)

        current_lang = str(self.config.get("language", "en"))
        option_codes = [code for code, _ in option_entries]
        if current_lang not in option_codes:
            current_lang = option_codes[0]
            self.config["language"] = current_lang

        combo.blockSignals(True)
        combo.setCurrentIndex(option_codes.index(current_lang))
        combo.blockSignals(False)

        layout.addRow(language_label, combo)

        notice_label = QLabel(
            self._tr(
                "language_change_notice",
                "Language also applies to the classic Tk interface and will be remembered.",
            ),
            group,
        )
        notice_label.setWordWrap(True)
        layout.addRow(notice_label)

        combo.currentIndexChanged.connect(self._on_language_combo_changed)  # type: ignore[arg-type]
        self.language_combo = combo

        return group

    def _create_gpu_group(self) -> QGroupBox:
        group = QGroupBox(
            self._tr("qt_group_gpu", "GPU and acceleration"),
            self,
        )
        layout = QFormLayout(group)
        layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        self._register_checkbox(
            "use_gpu_phase5",
            layout,
            self._tr("qt_field_use_gpu_phase5", "Use GPU acceleration when available"),
        )
        checkbox_binding = self._config_fields.get("use_gpu_phase5")
        checkbox_widget: QCheckBox | None = None
        if isinstance(checkbox_binding, dict):
            widget_candidate = checkbox_binding.get("widget")
            if isinstance(widget_candidate, QCheckBox):
                checkbox_widget = widget_candidate
        self._register_gpu_selector(
            layout,
            self._tr("qt_field_gpu_selector", "GPU selector"),
            checkbox=checkbox_widget,
        )

        phase5_group = QGroupBox(
            self._tr("qt_phase5_chunk_group", "Phase 5 (Reproject)"),
            group,
        )
        phase5_layout = QFormLayout(phase5_group)
        phase5_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

        chunk_auto_checkbox = QCheckBox(
            self._tr("qt_phase5_chunk_auto", "Auto (recommended)"),
            phase5_group,
        )
        chunk_auto_checked = self._normalize_config_bool(
            self.config.get("phase5_chunk_auto", True), True
        )
        chunk_auto_checkbox.setChecked(chunk_auto_checked)
        phase5_layout.addRow(chunk_auto_checkbox)
        self._config_fields["phase5_chunk_auto"] = {
            "kind": "checkbox",
            "widget": chunk_auto_checkbox,
            "type": bool,
        }

        chunk_spin = QSpinBox(phase5_group)
        chunk_spin.setRange(64, 1024)
        chunk_spin.setSingleStep(64)
        chunk_spin.setValue(int(self.config.get("phase5_chunk_mb", 128)))
        chunk_spin.setEnabled(not chunk_auto_checked)
        phase5_layout.addRow(
            QLabel(self._tr("qt_phase5_chunk_mb_label", "Phase 5 chunk (MB)"), phase5_group),
            chunk_spin,
        )
        self._config_fields["phase5_chunk_mb"] = {
            "kind": "spinbox",
            "widget": chunk_spin,
            "type": int,
        }

        warning_label = QLabel(
            self._tr(
                "qt_phase5_chunk_warning",
                "⚠ May cause instability on some laptops / hybrid GPUs. Use with caution.",
            ),
            phase5_group,
        )
        warning_label.setWordWrap(True)
        warning_label.setStyleSheet("color: gray; font-size: 11px;")
        phase5_layout.addRow(warning_label)

        hybrid_guard_checkbox = QCheckBox(
            self._tr(
                "qt_phase5_hybrid_guard",
                "Hybrid GPU stability guard (recommended)",
            ),
            phase5_group,
        )
        hybrid_guard_checked = self._normalize_config_bool(
            self.config.get("gpu_hybrid_vram_guard", True), True
        )
        hybrid_guard_checkbox.setChecked(hybrid_guard_checked)
        hybrid_guard_checkbox.setToolTip(
            self._tr(
                "qt_phase5_hybrid_guard_tooltip",
                "May reduce effective chunk size to keep VRAM headroom and prevent freezes on hybrid laptops.",
            )
        )
        phase5_layout.addRow(hybrid_guard_checkbox)
        self._config_fields["gpu_hybrid_vram_guard"] = {
            "kind": "checkbox",
            "widget": hybrid_guard_checkbox,
            "type": bool,
        }
        hybrid_guard_checkbox.toggled.connect(
            lambda _=None: self._sync_config_key_from_widget("gpu_hybrid_vram_guard")
        )  # type: ignore[arg-type]

        def _on_chunk_auto_toggled(state: bool) -> None:
            chunk_spin.setDisabled(state)
            self._sync_config_key_from_widget("phase5_chunk_auto")

        chunk_auto_checkbox.toggled.connect(_on_chunk_auto_toggled)  # type: ignore[arg-type]
        chunk_spin.valueChanged.connect(lambda _=None: self._sync_config_key_from_widget("phase5_chunk_mb"))  # type: ignore[arg-type]

        layout.addRow(phase5_group)

        return group

    def _on_theme_mode_changed(self, index: int) -> None:
        if self.theme_mode_combo is None:
            return
        data = self.theme_mode_combo.itemData(index)
        if not isinstance(data, str):
            data = str(data or "")
        mode = data.strip().lower() or "system"
        self.config["qt_theme_mode"] = mode
        self._apply_theme(mode)

    def _on_language_combo_changed(self, index: int) -> None:
        if self.language_combo is None:
            return
        data = self.language_combo.itemData(index)
        lang = str(data or "").strip()
        if not lang or lang == str(self.config.get("language", "en")).strip():
            return
        self._apply_language_selection(lang)

    def _apply_theme(self, mode: str | None) -> None:
        mode = (mode or "system").strip().lower()
        palette = QApplication.instance().style().standardPalette()
        stylesheet = ""
        if mode == "dark":
            palette = QPalette()
            palette.setColor(QPalette.Window, QColor(45, 45, 45))
            palette.setColor(QPalette.WindowText, QColor(220, 220, 220))
            palette.setColor(QPalette.Base, QColor(35, 35, 35))
            palette.setColor(QPalette.AlternateBase, QColor(55, 55, 55))
            palette.setColor(QPalette.Text, QColor(220, 220, 220))
            palette.setColor(QPalette.Button, QColor(55, 55, 55))
            palette.setColor(QPalette.ButtonText, QColor(220, 220, 220))
            palette.setColor(QPalette.Highlight, QColor(100, 150, 255))
            palette.setColor(QPalette.HighlightedText, QColor(0, 0, 0))
            palette.setColor(QPalette.Link, QColor(80, 140, 255))
        elif mode == "light":
            palette = QApplication.instance().style().standardPalette()
            palette.setColor(QPalette.Window, QColor(250, 250, 250))
            palette.setColor(QPalette.Base, QColor(255, 255, 255))
            palette.setColor(QPalette.Button, QColor(245, 245, 245))
            palette.setColor(QPalette.Highlight, QColor(80, 120, 255))
            palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
        QApplication.setPalette(palette)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(stylesheet)

    def _create_logging_group(self) -> QGroupBox:
        group = QGroupBox(self._tr("qt_group_logging", "Logging / progress"), self)
        layout = QVBoxLayout(group)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        options_layout = QHBoxLayout()
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.setSpacing(6)

        log_level_label = QLabel(self._tr("qt_logging_level", "Logging level:"))
        options_layout.addWidget(log_level_label)

        log_level_combo = QComboBox(group)
        level_options = [
            ("ERROR", self._tr("logging_level_error", "Error")),
            ("WARN", self._tr("logging_level_warn", "Warn")),
            ("INFO", self._tr("logging_level_info", "Info")),
            ("DEBUG", self._tr("logging_level_debug", "Debug")),
        ]
        for value, label in level_options:
            log_level_combo.addItem(label, value)
        current_level = str(self.config.get("logging_level", "INFO")).upper()
        current_index = next(
            (idx for idx, (value, _label) in enumerate(level_options) if value == current_level),
            2,
        )
        log_level_combo.setCurrentIndex(current_index)

        def _on_level_changed(index: int) -> None:
            selected = log_level_combo.itemData(index)
            if not selected:
                selected = "INFO"
            self.config["logging_level"] = str(selected)

        log_level_combo.currentIndexChanged.connect(_on_level_changed)  # type: ignore[arg-type]
        options_layout.addWidget(log_level_combo)
        options_layout.addStretch(1)

        clear_log_button = QPushButton(self._tr("qt_button_clear_log", "Clear log"), group)
        clear_log_button.clicked.connect(self._clear_log)  # type: ignore[arg-type]
        options_layout.addWidget(clear_log_button)

        layout.addLayout(options_layout)

        self.progress_bar = QProgressBar(group)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        stats_layout = QGridLayout()
        stats_layout.setContentsMargins(0, 0, 0, 0)
        stats_layout.setHorizontalSpacing(12)
        stats_layout.setVerticalSpacing(4)

        eta_label = QLabel(self._tr("qt_progress_eta_label", "ETA:"), group)
        self.eta_value_label = QLabel(self._tr("qt_progress_placeholder", "—"), group)
        stats_layout.addWidget(eta_label, 0, 0)
        stats_layout.addWidget(self.eta_value_label, 0, 1)

        elapsed_label = QLabel(self._tr("qt_progress_elapsed_label", "Elapsed:"), group)
        self.elapsed_value_label = QLabel(self._tr("qt_progress_placeholder", "—"), group)
        stats_layout.addWidget(elapsed_label, 0, 2)
        stats_layout.addWidget(self.elapsed_value_label, 0, 3)

        tiles_label = QLabel(self._tr("qt_progress_tiles_label", "Tiles:"), group)
        self.tiles_value_label = QLabel(
            self._tr("qt_progress_count_placeholder", "0 / 0"),
            group,
        )
        stats_layout.addWidget(tiles_label, 0, 4)
        stats_layout.addWidget(self.tiles_value_label, 0, 5)

        files_label = QLabel(
            self._tr("qt_progress_files_label", "Files remaining:"),
            group,
        )
        self.files_value_label = QLabel("", group)
        stats_layout.addWidget(files_label, 1, 0)
        stats_layout.addWidget(self.files_value_label, 1, 1)

        phase_label = QLabel(self._tr("qt_progress_phase_label", "Phase:"), group)
        self.phase_value_label = QLabel(self._tr("qt_progress_placeholder", "Idle"), group)
        stats_layout.addWidget(phase_label, 1, 2)
        stats_layout.addWidget(self.phase_value_label, 1, 3)

        activity_label = QLabel(
            self._tr("qt_progress_activity_label", "Cell activity:"), group
        )
        self.zegrid_activity_label = QLabel(
            self._tr("qt_progress_placeholder", "—"), group
        )
        self.zegrid_activity_label.setObjectName("zegrid_activity_label")
        self.zegrid_activity_label.setWordWrap(True)
        self._zegrid_activity_label = self.zegrid_activity_label
        stats_layout.addWidget(activity_label, 2, 0)
        stats_layout.addWidget(self.zegrid_activity_label, 2, 1, 1, 5)

        weighted_label = QLabel(
            self._tr("qt_progress_weighted_label", "Weighted progress:"), group
        )
        self.zegrid_p3_label = QLabel(
            self._tr("qt_progress_placeholder", "—"), group
        )
        self.zegrid_p3_label.setObjectName("zegrid_p3_label")
        self.zegrid_p3_label.setWordWrap(True)
        self._zegrid_p3_label = self.zegrid_p3_label
        stats_layout.addWidget(weighted_label, 3, 0)
        stats_layout.addWidget(self.zegrid_p3_label, 3, 1, 1, 5)

        layout.addLayout(stats_layout)

        self.log_output = QPlainTextEdit(group)
        self.log_output.setReadOnly(True)
        self.log_output.setPlaceholderText(
            self._tr(
                "qt_log_placeholder",
                "Worker output will appear here once the integration is complete.",
            )
        )
        self.log_output.setMinimumHeight(180)
        layout.addWidget(self.log_output)

        self.log_level_combo = log_level_combo
        self.clear_log_button = clear_log_button
        self._config_fields["logging_level"] = {
            "kind": "combobox",
            "widget": log_level_combo,
            "type": str,
            "value_getter": log_level_combo.currentData,
        }

        self._phase45_overlay_enabled = False
        self._phase45_reset_overlay()

        return group

    # ------------------------------------------------------------------
    # Configuration handling
    # ------------------------------------------------------------------
    def _detect_gpus(self) -> List[Tuple[str, int | None]]:
        """Return detected GPU devices as ``(label, index)`` tuples."""

        controllers: List[str] = []
        if IS_WINDOWS and wmi is not None:
            try:  # pragma: no cover - hardware/OS specific code
                wmi_client = wmi.WMI()  # type: ignore[attr-defined]
                controllers = [str(entry.Name) for entry in wmi_client.Win32_VideoController()]
            except Exception:
                controllers = []

        if not controllers and shutil.which("nvidia-smi"):
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                controllers = [line.strip() for line in output.splitlines() if line.strip()]
            except Exception:
                controllers = []

        cuda_names: List[str] = []
        if CUPY_AVAILABLE:
            try:  # pragma: no cover - optional dependency
                import cupy  # type: ignore[import]
                from cupy.cuda.runtime import getDeviceCount, getDeviceProperties  # type: ignore[attr-defined]

                for idx in range(getDeviceCount()):
                    props = getDeviceProperties(idx)
                    name = props.get("name")
                    if isinstance(name, bytes):
                        name = name.decode(errors="ignore")
                    cuda_names.append(str(name))
            except Exception:
                cuda_names = []

        def _simplify(name: str) -> str:
            return name.lower().replace("laptop gpu", "").strip()

        simple_cuda = [_simplify(name) for name in cuda_names]
        gpus: List[Tuple[str, int | None]] = []

        for display in controllers:
            simplified = _simplify(display)
            index = simple_cuda.index(simplified) if simplified in simple_cuda else None
            gpus.append((display, index))

        if not gpus and cuda_names:
            gpus = [(name, idx) for idx, name in enumerate(cuda_names)]

        cpu_label = "CPU (no GPU)"
        gpus.insert(0, (cpu_label, None))

        unique: List[Tuple[str, int | None]] = []
        seen: set[Tuple[str, int | None]] = set()
        for entry in gpus:
            if entry in seen:
                continue
            seen.add(entry)
            unique.append(entry)
        return unique

    def _register_directory_picker(
        self,
        key: str,
        layout: QFormLayout,
        label_text: str,
        *,
        dialog_title: str,
    ) -> None:
        container = QWidget()
        row_layout = QHBoxLayout(container)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        line_edit = QLineEdit()
        current_value = str(self.config.get(key) or "")
        line_edit.setText(current_value)

        browse_button = QPushButton(self._tr("qt_button_browse", "Browse…"))

        def _on_browse_clicked() -> None:
            start_dir = line_edit.text().strip() or current_value or str(Path.cwd())
            selected_dir = QFileDialog.getExistingDirectory(
                self,
                dialog_title,
                start_dir,
            )
            if selected_dir:
                line_edit.setText(selected_dir)
                self.config[key] = selected_dir

        browse_button.clicked.connect(_on_browse_clicked)  # type: ignore[arg-type]

        row_layout.addWidget(line_edit)
        row_layout.addWidget(browse_button)
        layout.addRow(QLabel(label_text), container)

        self._config_fields[key] = {
            "kind": "line_edit",
            "widget": line_edit,
            "type": str,
        }
        line_edit.editingFinished.connect(lambda k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]

    def _register_line_edit(
        self,
        key: str,
        layout: QFormLayout,
        label_text: str,
        *,
        browse_action: str | None = None,
        dialog_title: str | None = None,
    ) -> None:
        widget = QLineEdit()
        current_value = self.config.get(key)
        widget.setText("" if current_value is None else str(current_value))

        if browse_action is not None:
            container = QWidget()
            row_layout = QHBoxLayout(container)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)
            row_layout.addWidget(widget)
            browse_button = QPushButton(self._tr("qt_button_browse", "Browse…"))

            def _on_browse() -> None:
                start_path = widget.text().strip() or str(current_value or "")
                if not start_path:
                    start_path = str(Path.cwd())
                if browse_action == "file":
                    selected = QFileDialog.getOpenFileName(
                        self,
                        dialog_title
                        or self._tr("qt_dialog_select_file", "Select File"),
                        start_path,
                    )[0]
                else:
                    selected = QFileDialog.getExistingDirectory(
                        self,
                        dialog_title
                        or self._tr("qt_dialog_select_directory", "Select Directory"),
                        start_path,
                    )
                if selected:
                    widget.setText(selected)
                    self.config[key] = selected
                    self._sync_config_key_from_widget(key)

            browse_button.clicked.connect(_on_browse)  # type: ignore[arg-type]
            row_layout.addWidget(browse_button)
            layout.addRow(QLabel(label_text), container)
        else:
            layout.addRow(QLabel(label_text), widget)

        type_source = self._default_config_values.get(key, current_value)
        if type_source is None:
            value_type = str
        else:
            value_type = type(type_source)
        self._config_fields[key] = {
            "kind": "line_edit",
            "widget": widget,
            "type": value_type,
        }
        widget.editingFinished.connect(lambda k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]

    def _register_checkbox(self, key: str, layout: QFormLayout, label_text: str, *, default: bool = False) -> QCheckBox:
        checkbox = QCheckBox(label_text)
        checkbox.setChecked(self._normalize_config_bool(self.config.get(key, default), default))
        layout.addRow(checkbox)
        self._config_fields[key] = {
            "kind": "checkbox",
            "widget": checkbox,
            "type": bool,
        }
        checkbox.toggled.connect(lambda _=None, k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]
        return checkbox

    def _register_spinbox(
        self,
        key: str,
        layout: QFormLayout,
        label_text: str,
        *,
        minimum: int,
        maximum: int,
        single_step: int | None = None,
    ) -> None:
        spinbox = QSpinBox()
        spinbox.setRange(minimum, maximum)
        if single_step is not None:
            spinbox.setSingleStep(single_step)
        current_value = int(self.config.get(key, minimum))
        spinbox.setValue(current_value)
        layout.addRow(QLabel(label_text), spinbox)
        self._config_fields[key] = {
            "kind": "spinbox",
            "widget": spinbox,
            "type": int,
        }
        spinbox.valueChanged.connect(lambda _=None, k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]

    def _register_double_spinbox(
        self,
        key: str,
        layout: QFormLayout,
        label_text: str,
        *,
        minimum: float,
        maximum: float,
        single_step: float,
        decimals: int | None = None,
    ) -> None:
        spinbox = QDoubleSpinBox()
        spinbox.setRange(minimum, maximum)
        spinbox.setSingleStep(single_step)
        if decimals is not None:
            spinbox.setDecimals(decimals)
        else:
            spinbox.setDecimals(1 if single_step < 1 else 0)
        current_value = float(self.config.get(key, minimum))
        spinbox.setValue(current_value)
        layout.addRow(QLabel(label_text), spinbox)
        self._config_fields[key] = {
            "kind": "double_spinbox",
            "widget": spinbox,
            "type": float,
        }
        spinbox.valueChanged.connect(lambda _=None, k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]

    def _register_double_pair(
        self,
        key: str,
        layout: QFormLayout,
        label_text: str,
        *,
        minimum: float,
        maximum: float,
        single_step: float,
        decimals: int = 2,
        default: Sequence[float] | None = None,
        separator_text: str = "→",
    ) -> None:
        container = QWidget()
        row_layout = QHBoxLayout(container)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(6)

        first_spin = QDoubleSpinBox(container)
        first_spin.setRange(minimum, maximum)
        first_spin.setSingleStep(single_step)
        first_spin.setDecimals(decimals)

        second_spin = QDoubleSpinBox(container)
        second_spin.setRange(minimum, maximum)
        second_spin.setSingleStep(single_step)
        second_spin.setDecimals(decimals)

        pair_value = self.config.get(key, default if default is not None else (minimum, minimum))
        if not (
            isinstance(pair_value, (list, tuple))
            and len(pair_value) >= 2
        ):
            pair_value = default if default is not None else (minimum, minimum)
            self.config[key] = list(pair_value)

        first_spin.setValue(float(pair_value[0]))
        second_spin.setValue(float(pair_value[1]))

        row_layout.addWidget(first_spin)
        if separator_text:
            row_layout.addWidget(QLabel(separator_text, container))
        row_layout.addWidget(second_spin)

        layout.addRow(QLabel(label_text), container)

        self._config_fields[key] = {
            "kind": "composite",
            "widget": (first_spin, second_spin),
            "type": list,
            "value_getter": lambda fs=first_spin, ss=second_spin: [
                float(fs.value()),
                float(ss.value()),
            ],
        }
        first_spin.valueChanged.connect(lambda _=None, k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]
        second_spin.valueChanged.connect(lambda _=None, k=key: self._sync_config_key_from_widget(k))  # type: ignore[arg-type]

    def _register_gpu_selector(
        self,
        layout: QFormLayout,
        label_text: str,
        *,
        checkbox: QCheckBox | None = None,
    ) -> None:
        combo = QComboBox()
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.NoInsert)

        cpu_canonical = "CPU (no GPU)"
        entries: List[Dict[str, Any]] = []
        devices = self._gpu_devices or [(cpu_canonical, None)]

        seen: set[Tuple[str, int | None]] = set()
        for display, idx in devices:
            canonical = display or cpu_canonical
            display_text = display
            if idx is None and display.strip().lower() == cpu_canonical.lower():
                display_text = self._tr("qt_gpu_option_cpu", cpu_canonical)
                canonical = cpu_canonical
            key = (canonical, idx)
            if key in seen:
                continue
            seen.add(key)
            entries.append({"display": display_text, "selector": canonical, "id": idx})

        for entry in entries:
            combo.addItem(entry["display"], entry)

        stored_selector = str(self.config.get("gpu_selector") or "").strip()
        stored_id = self.config.get("gpu_id_phase5")
        target_index = -1
        for row in range(combo.count()):
            payload = combo.itemData(row)
            if isinstance(payload, dict):
                selector = str(payload.get("selector") or "")
                if stored_selector and selector == stored_selector:
                    target_index = row
                    break
        if target_index < 0 and isinstance(stored_id, int):
            for row in range(combo.count()):
                payload = combo.itemData(row)
                if isinstance(payload, dict) and payload.get("id") == stored_id:
                    target_index = row
                    break
        if target_index < 0 and combo.count() > 0:
            target_index = 0
        if target_index >= 0:
            combo.setCurrentIndex(target_index)
            payload = combo.itemData(target_index)
            if isinstance(payload, dict) and payload.get("selector"):
                self.config.setdefault("gpu_selector", str(payload["selector"]))

        label = QLabel(label_text)
        layout.addRow(label, combo)

        def _selector_getter(combo_ref: QComboBox = combo) -> str:
            payload = combo_ref.currentData()
            if isinstance(payload, dict) and payload.get("selector") is not None:
                return str(payload["selector"])
            text = combo_ref.currentText().strip()
            return text

        def _gpu_id_getter(combo_ref: QComboBox = combo) -> int | None:
            payload = combo_ref.currentData()
            if isinstance(payload, dict):
                value = payload.get("id")
                if isinstance(value, int):
                    return value
                if value in (None, ""):
                    return None
            text = combo_ref.currentText().strip()
            if not text:
                return None
            try:
                return int(text)
            except ValueError:
                return None

        self._config_fields["gpu_selector"] = {
            "kind": "combobox",
            "widget": combo,
            "type": str,
            "value_getter": _selector_getter,
        }
        self._config_fields["gpu_id_phase5"] = {
            "kind": "combobox",
            "widget": combo,
            "type": int,
            "value_getter": _gpu_id_getter,
        }
        combo.currentIndexChanged.connect(lambda _=None: self._sync_config_keys(["gpu_selector", "gpu_id_phase5"]))  # type: ignore[arg-type]
        combo.editTextChanged.connect(lambda _=None: self._sync_config_keys(["gpu_selector", "gpu_id_phase5"]))  # type: ignore[arg-type]

        def _update_enabled(state: bool) -> None:
            combo.setEnabled(state)
            label.setEnabled(state)

        if checkbox is not None:
            _update_enabled(bool(checkbox.isChecked()))
            checkbox.toggled.connect(_update_enabled)  # type: ignore[arg-type]
        else:
            _update_enabled(True)

    @staticmethod
    def _normalize_config_bool(value: Any, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value != 0
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"1", "true", "yes", "on"}:
                return True
            if normalized in {"0", "false", "no", "off"}:
                return False
            if not normalized:
                return default
        if value is None:
            return default
        return bool(value)

    def _synchronize_gpu_config_keys(
        self, mapping: MutableMapping[str, Any] | None = None
    ) -> bool:
        target = mapping if mapping is not None else getattr(self, "config", None)
        if target is None:
            return False

        # ``use_gpu_phase5`` is the canonical Qt checkbox value and is
        # authoritative whenever it is present. Only a genuinely absent
        # canonical key falls back to the legacy aliases (never the reverse):
        # an obsolete grid/stack key can therefore never contradict the
        # checkbox. See ``_normalize_gpu_flags`` for the persisted-config
        # equivalent of this priority.
        canonical_value: Any = target.get("use_gpu_phase5")
        if canonical_value in (None, ""):
            # Same legacy order as `_normalize_gpu_flags` and the ZeGrid engine:
            # grid alias first, then the stacking aliases.
            for legacy_key in ("use_gpu_grid", "stack_use_gpu", "use_gpu_stack"):
                legacy_val = target.get(legacy_key)
                if legacy_val not in (None, ""):
                    canonical_value = legacy_val
                    break

        gpu_enabled = self._normalize_config_bool(canonical_value, False)
        changed = False
        for key in ("use_gpu_phase5", "use_gpu_grid", "stack_use_gpu", "use_gpu_stack"):
            previous = target.get(key)
            if previous != gpu_enabled or not isinstance(previous, bool):
                changed = True
            target[key] = gpu_enabled
        return changed

    def _disable_phase45_config(
        self, mapping: MutableMapping[str, Any] | None = None
    ) -> None:
        """
        Ensure the Qt GUI never enables Phase 4.5 / super-tiles.

        Even if a config file or legacy Tk session left ``inter_master_merge_enable``
        enabled, the Qt backend must force it off so the worker never receives a
        True value from this interface (Task O regression guard).
        """
        target = mapping if mapping is not None else getattr(self, "config", None)
        if target is None:
            return
        target["inter_master_merge_enable"] = False

    def _sync_config_key_from_widget(self, key: str) -> None:
        binding = self._config_fields.get(key)
        if not binding:
            return
        try:
            kind = binding.get("kind")
            widget = binding.get("widget")
            expected_type = binding.get("type", str)
            value_getter = binding.get("value_getter")
            if callable(value_getter):
                raw_value = value_getter()
            elif kind == "checkbox":
                raw_value = bool(widget.isChecked())
            elif kind == "spinbox":
                raw_value = int(widget.value())
            elif kind == "double_spinbox":
                raw_value = float(widget.value())
            elif kind == "combobox":
                data = widget.currentData()
                raw_value = data if data is not None else widget.currentText()
            else:
                raw_text = ""
                try:
                    raw_text = widget.text().strip()
                except Exception:
                    raw_text = str(getattr(widget, "text", "") or "").strip()
                if expected_type in {int, float}:
                    try:
                        raw_value = expected_type(raw_text)  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        raw_value = self.config.get(key)
                elif expected_type is bool:
                    normalized = raw_text.lower()
                    if normalized in {"1", "true", "yes", "on"}:
                        raw_value = True
                    elif normalized in {"0", "false", "no", "off"}:
                        raw_value = False
                    else:
                        raw_value = self.config.get(key, False)
                else:
                    raw_value = raw_text

            postprocess = binding.get("postprocess")
            if callable(postprocess):
                try:
                    raw_value = postprocess(raw_value)
                except Exception:
                    raw_value = self.config.get(key, raw_value)

            self.config[key] = raw_value
            if key in {
                "use_gpu_phase5",
                "use_gpu_grid",
                "stack_use_gpu",
                "use_gpu_stack",
            }:
                self._synchronize_gpu_config_keys()
        except Exception:
            self.config[key] = self.config.get(key)

    def _sync_config_keys(self, keys: Sequence[str]) -> None:
        for key in keys:
            try:
                self._sync_config_key_from_widget(str(key))
            except Exception:
                continue

    def _collect_config_from_widgets(self) -> None:
        for key, binding in self._config_fields.items():
            kind = binding["kind"]
            widget = binding["widget"]
            expected_type = binding["type"]
            value_getter = binding.get("value_getter")
            if value_getter is not None:
                raw_value = value_getter()
            elif kind == "checkbox":
                raw_value = bool(widget.isChecked())
            elif kind == "spinbox":
                raw_value = int(widget.value())
            elif kind == "double_spinbox":
                raw_value = float(widget.value())
            elif kind == "combobox":
                data = widget.currentData()
                raw_value = data if data is not None else widget.currentText()
            else:
                raw_text = widget.text().strip()
                if expected_type in {int, float}:
                    try:
                        raw_value = expected_type(raw_text)  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        raw_value = self.config.get(key)
                elif expected_type is bool:
                    normalized = raw_text.lower()
                    if normalized in {"1", "true", "yes", "on"}:
                        raw_value = True
                    elif normalized in {"0", "false", "no", "off"}:
                        raw_value = False
                    else:
                        raw_value = self.config.get(key, False)
                else:
                    raw_value = raw_text

            postprocess = binding.get("postprocess")
            if callable(postprocess):
                try:
                    raw_value = postprocess(raw_value)
                except Exception:
                    raw_value = self.config.get(key, raw_value)

            self.config[key] = raw_value
        self._synchronize_gpu_config_keys()
        self._disable_phase45_config()

    def _baseline_default_config(self) -> Dict[str, Any]:
        defaults: Dict[str, Any] = {}
        if zemosaic_config is not None and hasattr(zemosaic_config, "DEFAULT_CONFIG"):
            try:
                defaults.update(dict(getattr(zemosaic_config, "DEFAULT_CONFIG")))
            except Exception:
                defaults = {}
        fallback_defaults: Dict[str, Any] = {
            "input_dir": "",
            "output_dir": "",
            "processing_mode": "auto",
            "use_existing_master_tiles": False,
            "zegrid_mode_enabled": False,
            "zegrid_halo_px": ZEGRID_HALO_DEFAULT_PX,
            "zegrid_halo_px_user_selected": False,
            "zegrid_scheduler_mode": zsched.DEFAULT_MODE,
            "global_wcs_output_path": "global_mosaic_wcs.fits",
            "coadd_memmap_dir": "",
            "temporary_work_dir": "",
            "coadd_use_memmap": True,
            "coadd_cleanup_memmap": True,
            "auto_detect_seestar": True,
            "force_seestar_mode": False,
            "sds_mode_default": False,
            "sds_coverage_threshold": 0.92,
            "solver_method": "ansvr",
            "astrometry_api_key": "",
            "astrometry_timeout": 60,
            "astrometry_downsample": 2,
            "zesolver_resources_path": "",
            "zesolver_gpu_policy": "auto",
            "zesolver_backend_policy": "auto",
            "zesolver_timeout_s": 300,
            "astap_executable_path": "",
            "astap_data_directory_path": "",
            "astap_default_search_radius": 3.0,
            "astap_default_downsample": 2,
            "astap_default_sensitivity": 100,
            "astap_max_instances": 1,
            "stacking_normalize_method": "linear_fit",
            "stacking_weighting_method": "noise_variance",
            "stacking_rejection_algorithm": "winsorized_sigma_clip",
            "stacking_kappa_low": 3.0,
            "stacking_kappa_high": 3.0,
            "stacking_winsor_limits": "0.05,0.05",
            "stacking_final_combine_method": "mean",
            "poststack_equalize_rgb": False,
            "coverage_support_taper": True,
            "coverage_aware_reconstruction": False,
            "apply_radial_weight": False,
            "radial_feather_fraction": 0.8,
            "min_radial_weight_floor": 0.0,
            "radial_shape_power": 2.0,
            "cluster_panel_threshold": 0.03,
            "cluster_target_groups": 0,
            "cluster_orientation_split_deg": 0.0,
            "inter_master_merge_enable": False,
            "inter_master_overlap_threshold": 0.60,
            "inter_master_stack_method": "winsor",
            "inter_master_min_group_size": 2,
            "inter_master_max_group": 64,
            "inter_master_memmap_policy": "auto",
            "inter_master_local_scale": "final",
            "inter_master_photometry_intragroup": True,
            "inter_master_photometry_intersuper": True,
            "inter_master_photometry_clip_sigma": 3.0,
            "cache_retention": "run_end",
            "quality_crop_enabled": False,
            "quality_crop_band_px": 32,
            "quality_crop_k_sigma": 2.0,
            "quality_crop_margin_px": 8,
            "quality_crop_min_run": 2,
            "crop_follow_signal": True,
            "altaz_cleanup_enabled": False,
            "altaz_margin_percent": 5.0,
            "altaz_decay": 0.15,
            "altaz_nanize": True,
            "altaz_nanize_threshold": 0.001,
            "quality_gate_enabled": False,
            "quality_gate_threshold": 0.48,
            "quality_gate_edge_band_px": 64,
            "quality_gate_k_sigma": 2.5,
            "quality_gate_erode_px": 3,
            "quality_gate_move_rejects": True,
            "qt_main_window_geometry": None,
            "qt_main_columns_state": None,
            "qt_main_left_state": None,
            "two_pass_coverage_renorm": False,
            "two_pass_cov_sigma_px": 50,
            "two_pass_cov_gain_clip": [0.85, 1.18],
            "patchwork_suppressor_enabled": False,
            "patchwork_suppressor_strength": "normal",
            "patchwork_suppressor_sigma_px": 64.0,
            "patchwork_suppressor_seam_band_px": 160,
            "patchwork_suppressor_max_delta": 0.20,
            "patchwork_suppressor_protect_stars": True,
            "patchwork_suppressor_only_near_seams": True,
            "export_aesthetic_fits": False,
            "scientific_fits_suffix": "_science",
            "aesthetic_fits_suffix": "_aesthetic",
            "aesthetic_fits_use_patchwork": True,
            "aesthetic_hole_fill_enabled": True,
            "aesthetic_hole_fill_max_radius_px": 64,
            "aesthetic_hole_fill_blend": 0.70,
            "aesthetic_hole_fill_only_near_seams": True,
            "aesthetic_hole_fill_protect_stars_details": True,
            "apply_master_tile_crop": True,
            "master_tile_crop_percent": 3.0,
            "match_background_for_final": True,
            "enable_tile_weighting": True,
            "tile_weight_mode": "n_frames",
            "final_mosaic_dbe_enabled": True,
            "final_mosaic_dbe_strength": "normal",
            "final_mosaic_dbe_obj_k": 3.0,
            "final_mosaic_dbe_obj_dilate_px": 3,
            "final_mosaic_dbe_sample_step": 24,
            "final_mosaic_dbe_smoothing": 0.6,
            "incremental_feather_parity": False,
            "intertile_photometric_match": True,
            "intertile_preview_size": 512,
            "intertile_overlap_min": 0.05,
            "intertile_sky_percentile": [30.0, 70.0],
            "intertile_robust_clip_sigma": 2.5,
            "intertile_global_recenter": True,
            "intertile_recenter_clip": [0.85, 1.18],
            "use_auto_intertile": False,
            "center_out_normalization_p3": True,
            "p3_center_preview_size": 256,
            "p3_center_min_overlap_fraction": 0.03,
            "p3_center_sky_percentile": [25.0, 60.0],
            "p3_center_robust_clip_sigma": 2.5,
            "center_out_anchor_mode": "auto_central_quality",
            "anchor_quality_probe_limit": 12,
            "anchor_quality_span_range": [0.02, 6.0],
            "anchor_quality_median_clip_sigma": 2.5,
            "enable_poststack_anchor_review": True,
            "poststack_anchor_probe_limit": 8,
            "poststack_anchor_span_range": [0.004, 10.0],
            "poststack_anchor_median_clip_sigma": 3.5,
            "poststack_anchor_min_improvement": 0.12,
            "poststack_anchor_use_overlap_affine": True,
            "save_final_as_uint16": False,
            "legacy_rgb_cube": False,
            "assembly_process_workers": 0,
            "auto_limit_frames_per_master_tile": True,
            "winsor_max_frames_per_pass": 0,
            "winsor_worker_limit": 0,
            "max_raw_per_master_tile": 0,
            "use_gpu_phase5": False,
            "use_gpu_grid": False,
            "stack_use_gpu": False,
            "use_gpu_stack": False,
            "gpu_selector": "CPU (no GPU)",
            "gpu_id_phase5": 0,
            "logging_level": "INFO",
        }
        defaults.update(fallback_defaults)
        defaults.setdefault("language", "en")
        defaults.setdefault("qt_theme_mode", "system")
        return defaults

    def _determine_config_path(self) -> Optional[Path]:
        if zemosaic_config is None:
            return None
        get_path = getattr(zemosaic_config, "get_config_path", None)
        if callable(get_path):
            try:
                path = get_path()
            except Exception:
                return None
            expanded = _expand_to_path(path)
            if expanded:
                return expanded
        return None

    def _recover_config_after_policy_value_error(
        self, exc: BaseException
    ) -> Dict[str, Any]:
        """Recover the six raw policy values without bypassing normal loading.

        The strict loader refuses an invalid persisted policy value. To keep it
        visible/editable, this helper loads a sanitised COPY of the file (the
        six keys replaced by valid defaults) through the SAME loader, so every
        unrelated migration and validation still runs, then overlays the raw
        six values verbatim. Any other load failure keeps the old defaults-only
        behaviour.
        """
        message = str(exc)
        if not any(key in message for key in _ZEGRID_RUN_POLICY_KEYS):
            return {}
        if zemosaic_config is None or not hasattr(zemosaic_config, "load_config"):
            return {}
        config_path = self._config_path
        if not config_path or not Path(str(config_path)).is_file():
            return {}
        try:
            raw_payload = json.loads(
                Path(str(config_path)).read_text(encoding="utf-8")
            )
        except Exception:
            return {}
        if not isinstance(raw_payload, dict):
            return {}
        sanitized = dict(raw_payload)
        for key in _ZEGRID_RUN_POLICY_KEYS:
            sanitized[key] = _ZEGRID_POLICY_VALID_DEFAULTS.get(key)
        tmp_path: str | None = None
        try:
            handle, tmp_path = tempfile.mkstemp(
                prefix="zemosaic-policy-recovery-", suffix=".json"
            )
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(sanitized, stream, indent=2, ensure_ascii=False)
            loaded = zemosaic_config.load_config(tmp_path)
        except Exception:
            return {}
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        if not isinstance(loaded, dict):
            return {}
        for key in _ZEGRID_RUN_POLICY_KEYS:
            if key in raw_payload:
                loaded[key] = raw_payload[key]
        return loaded

    def _load_config(self) -> Dict[str, Any]:
        config_data: Dict[str, Any] = {}
        notes: List[Tuple[str, str, str, Dict[str, Any]]] = []
        config_path = self._config_path

        if zemosaic_config is not None and hasattr(zemosaic_config, "load_config"):
            load_func = getattr(zemosaic_config, "load_config")
            try:
                loaded_config = load_func()
            except Exception as exc:  # pragma: no cover - defensive guard
                notes.append(
                    (
                        "error",
                        "qt_log_config_load_failed",
                        "Failed to read configuration: {error}",
                        {"error": str(exc)},
                    )
                )
                # ZM-ZEGRID-M6-QT-POLICY: when the strict loader refuses a
                # run-policy value, recover ONLY those six raw values. The rest
                # of the file still goes through the normal loader (sanitised
                # copy), so unrelated migrations/validation are not bypassed.
                loaded_config = self._recover_config_after_policy_value_error(exc)
            else:
                if not isinstance(loaded_config, dict):
                    notes.append(
                        (
                            "warning",
                            "qt_log_config_invalid_type",
                            "Configuration file contained unexpected data. Using defaults.",
                            {},
                        )
                    )
                    loaded_config = {}
            config_data.update(loaded_config)
        else:  # pragma: no cover - minimal fallback
            notes.append(
                (
                    "warning",
                    "qt_log_config_fallback",
                    "Using in-memory defaults because zemosaic_config.load_config is unavailable.",
                    {},
                )
            )

        if config_path:
            config_path_str = str(config_path)
            if config_path.exists():
                notes.append(
                    (
                        "info",
                        "qt_log_config_loaded_from",
                        "Loaded configuration from {path}",
                        {"path": config_path_str},
                    )
                )
            else:
                notes.append(
                    (
                        "warning",
                        "qt_log_config_missing",
                        "No configuration file found at {path}; defaults will be used until saved.",
                        {"path": config_path_str},
                    )
                )

        merged_config = dict(self._default_config_values)
        merged_config.update(config_data)
        merged_config.setdefault("language", "en")

        # ZM-ZEGRID-R53C migration: absent -> shared default 64; a valid
        # explicit value (including a legacy numeric string) -> normalized int;
        # anything invalid stays visible as-is and blocks a start until fixed.
        try:
            merged_config["zegrid_halo_px"] = int(
                resolve_zegrid_halo_px(merged_config.get("zegrid_halo_px"))
            )
        except (ZeGridHaloError, TypeError, ValueError):
            _halo_raw = merged_config.get("zegrid_halo_px")
            merged_config["zegrid_halo_px"] = _halo_raw
            notes.append(
                (
                    "warning",
                    "qt_zegrid_halo_invalid_value",
                    "Invalid ZeGrid anti-checkerboard smoothing value {value}. "
                    "Allowed values: {allowed}. Select a valid value before starting a run.",
                    {
                        "value": repr(_halo_raw),
                        "allowed": ", ".join(
                            str(v) for v in ZEGRID_HALO_ALLOWED_PX
                        ),
                    },
                )
            )

        # ZM-HALO-EXECUTION-DECOUPLING REWORK-1: resolve the halo USER-SELECTION
        # intent HERE, from the loader output (``config_data``) rather than from
        # ``merged_config`` (which already carries the default). The real loader
        # migrates it; a minimal/stub loader may omit the key, in which case the
        # value-based migration applies (non-default -> user intent; default 64 ->
        # untouched product default).
        merged_config["zegrid_halo_px_user_selected"] = resolve_halo_user_selected(
            merged_config.get("zegrid_halo_px_user_selected"),
            merged_config.get("zegrid_halo_px"),
            intent_persisted=("zegrid_halo_px_user_selected" in config_data),
        )

        canonical_gpu_pref: Any = merged_config.get("use_gpu_phase5")
        if canonical_gpu_pref in (None, ""):
            for legacy_key in ("use_gpu_grid", "stack_use_gpu", "use_gpu_stack"):
                if legacy_key in merged_config:
                    canonical_gpu_pref = merged_config[legacy_key]
                    break
        gpu_enabled = self._normalize_config_bool(canonical_gpu_pref, False)
        merged_config["use_gpu_phase5"] = gpu_enabled
        merged_config["stack_use_gpu"] = self._normalize_config_bool(
            merged_config.get("stack_use_gpu"), gpu_enabled
        )
        merged_config["use_gpu_stack"] = self._normalize_config_bool(
            merged_config.get("use_gpu_stack"), gpu_enabled
        )
        self._synchronize_gpu_config_keys(merged_config)
        self._disable_phase45_config(merged_config)

        loaded_snapshot = dict(config_data)
        self._synchronize_gpu_config_keys(loaded_snapshot)
        self._disable_phase45_config(loaded_snapshot)
        self._loaded_config_snapshot = loaded_snapshot
        self._persisted_config_keys = set(config_data.keys()) | set(
            self._default_config_values.keys()
        )

        self._config_load_notes = notes
        return merged_config

    def _emit_config_notes(self) -> None:
        if not self._config_load_notes:
            return
        try:
            for level, key, fallback, params in self._config_load_notes:
                message = self._tr(key, fallback)
                try:
                    formatted = message.format(**params)
                except Exception:
                    formatted = message
                self._append_log(formatted, level=level)
        finally:
            self._config_load_notes = []

    def _json_safe_config_value(self, value: Any) -> Any:
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if hasattr(value, "__fspath__"):
            try:
                return os.fspath(value)
            except TypeError:
                pass
        if isinstance(value, dict):
            safe_dict: Dict[str, Any] = {}
            for key, nested_value in value.items():
                safe_key = str(key)
                safe_dict[safe_key] = self._json_safe_config_value(nested_value)
            return safe_dict
        if isinstance(value, (list, tuple, set)):
            return [self._json_safe_config_value(item) for item in value]
        return str(value)

    def _serialize_config_for_save(self) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {}

        self._synchronize_gpu_config_keys()

        keys_to_consider: set[str] = set(self._persisted_config_keys)
        keys_to_consider.update(self.config.keys())
        keys_to_consider.update(self._loaded_config_snapshot.keys())

        for key in keys_to_consider:
            if key in self.config:
                snapshot[key] = self._json_safe_config_value(self.config[key])
            elif key in self._loaded_config_snapshot:
                snapshot[key] = self._json_safe_config_value(
                    self._loaded_config_snapshot[key]
                )
        self._synchronize_gpu_config_keys(snapshot)
        # Phase 4.5 remains disabled for this release; never persist an enabled
        # state from the Qt GUI, even if an older config file contained True.
        self._disable_phase45_config(snapshot)
        # ZM-550-GUI-LAUNCH-PROFILE: the Assembly Profile is a PER-LAUNCH
        # choice that always resets to Standard. It must never be persisted to
        # disk, so the serialized config always carries the safe defaults.
        snapshot["zegrid_relative_photometry"] = False
        snapshot["zegrid_photometric_strategy"] = "legacy"
        return snapshot

    def _save_config(self) -> None:
        snapshot = self._serialize_config_for_save()
        if not snapshot:
            return

        saved = False
        last_error: str | None = None

        if zemosaic_config is not None and hasattr(zemosaic_config, "save_config"):
            try:
                result = zemosaic_config.save_config(snapshot)
            except Exception as exc:  # pragma: no cover - log instead of raising
                last_error = str(exc)
            else:
                saved = bool(result) or result is None

        if not saved and self._config_path:
            try:
                self._config_path.parent.mkdir(parents=True, exist_ok=True)
                with self._config_path.open("w", encoding="utf-8") as handle:
                    json.dump(snapshot, handle, indent=4, ensure_ascii=False)
            except Exception as exc:  # pragma: no cover - disk errors are rare
                last_error = str(exc)
            else:
                saved = True

        if saved:
            self.config.update(snapshot)
            normalized_snapshot = dict(snapshot)
            self._synchronize_gpu_config_keys(normalized_snapshot)
            self._loaded_config_snapshot = normalized_snapshot
            self._persisted_config_keys = set(snapshot.keys())
        else:
            if last_error is None and not self._config_path:
                last_error = self._tr(
                    "qt_log_config_path_missing",
                    "configuration path is not available",
                )
            template = self._tr(
                "qt_log_save_config_error",
                "Failed to save configuration: {error}",
            )
            self._append_log(template.format(error=last_error or "unknown"), level="error")

    def _create_localizer(self, language_code: str) -> Any:
        if ZeMosaicLocalization is not None:
            return ZeMosaicLocalization(language_code=language_code)
        return _FallbackLocalizer(language_code=language_code)

    def _tr(self, key: str, fallback: str) -> str:
        return self.localizer.get(key, fallback)

    def _window_title(self) -> str:
        """ONE derivation for both window-title call sites."""
        template = self._tr(_WINDOW_TITLE_KEY, _WINDOW_TITLE_FALLBACK_TEMPLATE)
        return _format_window_title(template, _zemosaic_version())

    def _initialize_log_level_prefixes(self) -> None:
        self._log_level_prefixes = {
            "debug": self._tr("qt_log_prefix_debug", "[DEBUG] "),
            "info": self._tr("qt_log_prefix_info", "[INFO] "),
            "success": self._tr("qt_log_prefix_success", "[SUCCESS] "),
            "warning": self._tr("qt_log_prefix_warning", "[WARNING] "),
            "error": self._tr("qt_log_prefix_error", "[ERROR] "),
        }

    def _refresh_translated_ui(self) -> None:
        self.setWindowTitle(self._window_title())
        previous_log = ""
        if hasattr(self, "log_output"):
            try:
                previous_log = self.log_output.toPlainText()
            except Exception:
                previous_log = ""
        old_widget = self.takeCentralWidget()
        if old_widget is not None:
            old_widget.deleteLater()
        self._config_fields = {}
        self._zegrid_policy_invalid_values = {}
        self._zegrid_policy_raw_values = {}
        self._zegrid_policy_edited_keys = set()
        self.language_combo = None
        self.backend_combo = None
        self._setup_ui()
        if previous_log and hasattr(self, "log_output"):
            try:
                self.log_output.setPlainText(previous_log)
            except Exception:
                pass
        self._initialize_log_level_prefixes()

    def _apply_language_selection(self, lang: str) -> None:
        if self.is_processing:
            return
        if hasattr(self.localizer, "set_language"):
            try:
                self.localizer.set_language(lang)
            except Exception:
                pass
        self.config["language"] = lang
        self._refresh_translated_ui()

    # ------------------------------------------------------------------
    # Events & callbacks
    # ------------------------------------------------------------------
    def _append_log(
        self,
        message: str,
        level: str = "info",
        *,
        gpu_highlight: bool = False,
    ) -> None:
        normalized_level = level.lower().strip()
        prefix = self._log_level_prefixes.get(normalized_level)
        if prefix is None and normalized_level:
            prefix = f"[{normalized_level.upper()}] "
        formatted_message = f"{prefix}{message}" if prefix else message
        if hasattr(self, "log_output"):
            if gpu_highlight:
                cursor = self.log_output.textCursor()
                cursor.movePosition(QTextCursor.End)
                self.log_output.setTextCursor(cursor)
                fmt = QTextCharFormat()
                fmt.setForeground(QColor("#40E0D0"))
                cursor.insertText(formatted_message + "\n", fmt)
                self.log_output.setTextCursor(cursor)
            else:
                self.log_output.appendPlainText(formatted_message)
        else:  # pragma: no cover - initialization guard
            print(formatted_message)

    def _clear_log(self) -> None:
        if hasattr(self, "log_output"):
            self.log_output.clear()

    # ------------------------------------------------------------------
    # GPU helper + ETA override helpers
    # ------------------------------------------------------------------
    def _is_gpu_eta_override_active(self) -> bool:
        return bool(self._gpu_eta_override)

    def _is_cpu_eta_override_active(self) -> bool:
        deadline = self._cpu_eta_override_deadline
        if not deadline:
            return False
        if time.monotonic() >= deadline:
            self._cpu_eta_override_deadline = None
            return False
        return True

    def _is_eta_override_active(self) -> bool:
        return self._is_gpu_eta_override_active() or self._is_cpu_eta_override_active()

    def _set_eta_display(self, text: str, *, force: bool = False) -> None:
        label = getattr(self, "eta_value_label", None)
        if label is None:
            return
        if not force and self._is_gpu_eta_override_active():
            return
        label.setText(text)

    def _set_eta_label_from_seconds(self, seconds: float, *, prefix: str = "") -> None:
        formatted = format_eta_hms(seconds, prefix=prefix)
        self._set_eta_display(formatted, force=True)

    def _update_eta_from_progress(self, global_progress: float) -> None:
        # ZM-ETA-ALLMODES-R31: while ANY hybrid ETA authority is active
        # (ZeGrid|legacy|SDS), the percent-derived ETA must never overwrite it
        # (exactly one writer).
        if self._structured_eta_active():
            return
        if self._eta_calc is None or self._is_eta_override_active():
            return
        try:
            bounded = max(0.0, min(100.0, float(global_progress)))
        except Exception:
            return
        try:
            self._eta_calc.update(int(bounded))
        except Exception:
            return
        eta_seconds = self._eta_calc.get_eta_seconds()
        if eta_seconds is None:
            return
        if self._eta_seconds_smoothed is None:
            smoothed = eta_seconds
        else:
            smoothed = (0.3 * eta_seconds) + (0.7 * float(self._eta_seconds_smoothed))
        self._eta_seconds_smoothed = smoothed
        self._set_eta_display(format_eta_hms(smoothed))

    def _start_gpu_eta_override(self, seconds: float, helper_name: str) -> None:
        # ZM-ETA-ALLMODES-R31: while ANY hybrid ETA authority is active
        # (ZeGrid|legacy|SDS), do not arm a CPU/GPU helper override that would
        # overwrite it.
        if self._structured_eta_active():
            return
        try:
            predicted = float(seconds)
        except Exception:
            return
        if predicted <= 0:
            return
        self._gpu_eta_override = {
            "helper": helper_name,
            "predicted": predicted,
            "started": time.monotonic(),
        }
        if not self._gpu_eta_timer.isActive():
            self._gpu_eta_timer.start()
        self._tick_gpu_eta_override()

    def _tick_gpu_eta_override(self) -> None:
        state = self._gpu_eta_override
        if not state:
            if self._gpu_eta_timer.isActive():
                self._gpu_eta_timer.stop()
            return
        started = float(state.get("started", time.monotonic()))
        predicted = float(state.get("predicted", 0.0))
        elapsed = max(0.0, time.monotonic() - started)
        remaining = predicted - elapsed
        if remaining >= 0:
            self._set_eta_label_from_seconds(remaining)
        else:
            self._set_eta_label_from_seconds(abs(remaining), prefix="+")

    def _stop_gpu_eta_override(self) -> None:
        self._gpu_eta_override = None
        if self._gpu_eta_timer.isActive():
            self._gpu_eta_timer.stop()

    def _estimate_gpu_eta_seconds(
        self, helper_name: str, frames: int, channels: int, width: int, height: int
    ) -> Optional[float]:
        try:
            width_val = float(width)
            height_val = float(height)
        except Exception:
            return None
        if width_val <= 0 or height_val <= 0:
            return None
        grid_mp = max(1.0, (width_val * height_val) / 1_000_000.0)
        try:
            frames_val = int(frames or 0)
        except Exception:
            frames_val = 0
        frames_val = max(1, frames_val)
        try:
            channels_val = int(channels or 0)
        except Exception:
            channels_val = 0
        channels_val = max(1, channels_val)
        units = grid_mp * frames_val * max(1.0, channels_val / 3.0)
        if units <= 0:
            return None
        profile = self._gpu_eta_profiles.get(helper_name)
        rate: float | None = None
        if isinstance(profile, dict):
            try:
                rate = float(profile.get("avg_rate") or 0.0)
            except Exception:
                rate = None
        if not rate or rate <= 0:
            rate = float(self._gpu_eta_default_rate or 0.85)
        seconds = rate * units
        return max(10.0, seconds)

    def _record_gpu_eta_sample(
        self,
        helper_name: str,
        frames: int,
        channels: int,
        width: int,
        height: int,
        elapsed_seconds: float,
    ) -> None:
        try:
            elapsed = float(elapsed_seconds)
        except Exception:
            return
        if elapsed <= 0:
            return
        try:
            width_val = float(width)
            height_val = float(height)
        except Exception:
            return
        if width_val <= 0 or height_val <= 0:
            return
        grid_mp = max(1.0, (width_val * height_val) / 1_000_000.0)
        try:
            frames_val = int(frames or 0)
        except Exception:
            frames_val = 0
        frames_val = max(1, frames_val)
        try:
            channels_val = int(channels or 0)
        except Exception:
            channels_val = 0
        channels_val = max(1, channels_val)
        units = grid_mp * frames_val * max(1.0, channels_val / 3.0)
        if units <= 0:
            return
        sample_rate = elapsed / units
        profile = self._gpu_eta_profiles.setdefault(
            helper_name, {"avg_rate": sample_rate, "samples": 0}
        )
        samples = int(profile.get("samples", 0))
        existing_rate = profile.get("avg_rate")
        alpha = 0.35
        if existing_rate and samples > 0:
            new_rate = (1 - alpha) * float(existing_rate) + alpha * sample_rate
        else:
            new_rate = sample_rate
        profile["avg_rate"] = float(new_rate)
        profile["samples"] = min(50, samples + 1)
        profile["last_seconds"] = float(elapsed)
        profile["last_units"] = float(units)
        if zemosaic_config is not None and hasattr(zemosaic_config, "save_config"):
            try:
                self.config["gpu_eta_profiles"] = self._gpu_eta_profiles
                zemosaic_config.save_config(self.config)
            except Exception:
                pass

    def _handle_gpu_helper_start(self, payload: Dict[str, Any]) -> None:
        data = payload or {}
        helper_name = str(data.get("helper") or "gpu_reproject")
        frames_val = data.get("frames") or data.get("images") or 0
        channels_val = data.get("channels") or 0
        width_val = data.get("grid_w") or data.get("W") or 0
        height_val = data.get("grid_h") or data.get("H") or 0
        try:
            frames_int = int(frames_val)
        except Exception:
            frames_int = 0
        try:
            channels_int = int(channels_val)
        except Exception:
            channels_int = 0
        try:
            width_int = int(width_val)
        except Exception:
            width_int = 0
        try:
            height_int = int(height_val)
        except Exception:
            height_int = 0
        self._gpu_helper_active = {
            "helper": helper_name,
            "frames": frames_int,
            "channels": channels_int,
            "grid_w": width_int,
            "grid_h": height_int,
        }
        predicted = self._estimate_gpu_eta_seconds(
            helper_name, frames_int, channels_int, width_int, height_int
        )
        if predicted:
            self._start_gpu_eta_override(predicted, helper_name)

    def _handle_gpu_helper_finish(self, payload: Dict[str, Any]) -> None:
        data = payload or {}
        active = self._gpu_helper_active or {}
        helper_ref = data.get("helper") or active.get("helper")
        helper_name = str(helper_ref) if helper_ref else None
        frames_val = (
            data.get("images")
            or data.get("frames")
            or active.get("frames")
            or 0
        )
        channels_val = data.get("channels") or active.get("channels") or 0
        width_val = data.get("W") or data.get("grid_w") or active.get("grid_w") or 0
        height_val = data.get("H") or data.get("grid_h") or active.get("grid_h") or 0
        elapsed_val = data.get("elapsed_s")
        self._stop_gpu_eta_override()
        self._gpu_helper_active = None
        if helper_name and width_val and height_val and elapsed_val is not None:
            self._record_gpu_eta_sample(
                helper_name,
                frames_val,
                channels_val,
                width_val,
                height_val,
                elapsed_val,
            )

    def _handle_gpu_helper_abort(self) -> None:
        self._stop_gpu_eta_override()
        self._gpu_helper_active = None

    def _on_worker_gpu_helper_event(self, event: str, payload: Dict[str, Any]) -> None:
        event_type = (event or "").lower()
        data = payload if isinstance(payload, dict) else {}
        if event_type == "start":
            self._handle_gpu_helper_start(dict(data))
        elif event_type == "finish":
            self._handle_gpu_helper_finish(dict(data))
        elif event_type == "abort":
            self._handle_gpu_helper_abort()

    # ------------------------------------------------------------------
    # Phase 4.5 overlay helpers
    # ------------------------------------------------------------------
    def _phase45_log_translated(self, key: str, payload: Dict[str, Any], level: str) -> None:
        template = self._tr(key, key)
        try:
            message = template.format(**payload)
        except Exception:
            message = template
        self._append_log(message, level=level)

    def _phase45_reset_overlay(self, clear_groups: bool = True) -> None:
        if clear_groups:
            self._phase45_groups = {}
            self._phase45_last_out = None
        self._phase45_group_progress = {}
        self._phase45_active = None
        self._update_phase45_status()
        self._redraw_phase45_overlay()

    def _update_phase45_status(self, status_override: Optional[str] = None) -> None:
        label = self.phase45_status_label
        if label is None:
            return
        text = status_override
        if not text:
            total_groups = len(self._phase45_groups)
            if total_groups == 0:
                text = self._tr("phase45_status_idle", "Phase 4.5 idle")
            else:
                parts: List[str] = [f"Groups: {total_groups}"]
                if self._phase45_active is not None:
                    progress = self._phase45_group_progress.get(self._phase45_active)
                    if progress and progress.get("total"):
                        parts.append(
                            f"Active: G{self._phase45_active} ({progress.get('done', 0)}/{progress.get('total', 0)})"
                        )
                    else:
                        parts.append(f"Active: G{self._phase45_active}")
                if self._phase45_last_out:
                    parts.append(f"Super: {self._phase45_last_out}")
                text = " | ".join(parts)
        label.setText(text)

    def _phase45_show_message(self, message: str) -> None:
        scene = self.phase45_overlay_scene
        view = self.phase45_overlay_view
        if scene is None or view is None:
            return
        width = max(view.viewport().width(), 10)
        height = max(view.viewport().height(), 10)
        scene.setSceneRect(0, 0, width, height)
        scene.clear()
        text_item = scene.addText(message)
        text_item.setDefaultTextColor(QColor("#6f7177"))
        rect = text_item.boundingRect()
        text_item.setPos((width - rect.width()) / 2.0, (height - rect.height()) / 2.0)

    def _redraw_phase45_overlay(self) -> None:
        scene = self.phase45_overlay_scene
        view = self.phase45_overlay_view
        if scene is None or view is None:
            return
        width = max(view.viewport().width(), 10)
        height = max(view.viewport().height(), 10)
        scene.setSceneRect(0, 0, width, height)
        scene.clear()
        if not self._phase45_overlay_enabled:
            self._phase45_show_message(
                self._tr("phase45_overlay_hidden", "Overlay hidden")
            )
            return
        groups = self._phase45_groups or {}
        if not groups:
            self._phase45_show_message(
                self._tr("phase45_overlay_waiting", "Waiting for Phase 4.5...")
            )
            return
        bboxes = [entry.get("bbox") for entry in groups.values() if entry.get("bbox")]
        if not bboxes:
            self._phase45_show_message(
                self._tr("phase45_overlay_no_geo", "No WCS footprints")
            )
            return
        try:
            ra_min = min(float(entry["ra_min"]) for entry in bboxes)
            ra_max = max(float(entry["ra_max"]) for entry in bboxes)
            dec_min = min(float(entry["dec_min"]) for entry in bboxes)
            dec_max = max(float(entry["dec_max"]) for entry in bboxes)
        except Exception:
            self._phase45_show_message(
                self._tr("phase45_overlay_no_geo", "No WCS footprints")
            )
            return
        ra_span = max(ra_max - ra_min, 1e-6)
        dec_span = max(dec_max - dec_min, 1e-6)
        pad = 8.0
        drawable_w = max(width - (pad * 2.0), 1.0)
        drawable_h = max(height - (pad * 2.0), 1.0)
        for gid in sorted(groups):
            entry = groups[gid]
            bbox = entry.get("bbox")
            if not bbox:
                continue
            try:
                ra0 = float(bbox["ra_min"])
                ra1 = float(bbox["ra_max"])
                dec0 = float(bbox["dec_min"])
                dec1 = float(bbox["dec_max"])
            except Exception:
                continue
            x0 = pad + ((ra0 - ra_min) / ra_span) * drawable_w
            x1 = pad + ((ra1 - ra_min) / ra_span) * drawable_w
            y0 = pad + ((dec_max - dec1) / dec_span) * drawable_h
            y1 = pad + ((dec_max - dec0) / dec_span) * drawable_h
            rect_w = max(1.0, x1 - x0)
            rect_h = max(1.0, y1 - y0)
            is_active = gid == self._phase45_active
            pen = QPen(QColor("#E53935" if is_active else "#8E44AD"))
            pen.setWidth(2 if is_active else 1)
            if not is_active:
                pen.setStyle(Qt.DashLine)
            brush = QBrush(QColor("#FFCDD2")) if is_active else QBrush(Qt.NoBrush)
            rect_item = scene.addRect(x0, y0, rect_w, rect_h, pen, brush)
            if is_active:
                rect_item.setBrush(brush)
            label = f"G{gid}"
            progress = self._phase45_group_progress.get(gid)
            if is_active and progress and progress.get("total"):
                label = f"G{gid} {progress.get('done', 0)}/{progress.get('total', 0)}"
            text_item = scene.addText(label)
            text_item.setDefaultTextColor(QColor("#2E2E2E" if is_active else "#424242"))
            font = text_item.font()
            if is_active:
                font.setBold(True)
            else:
                font.setBold(False)
            text_item.setFont(font)
            text_item.setPos(x0 + 4.0, y0 + 4.0)

    def _phase45_handle_groups_layout(self, payload: Dict[str, Any], level: str) -> None:
        groups_payload = payload.get("groups") or []
        new_groups: Dict[int, Dict[str, Any]] = {}
        for entry in groups_payload:
            try:
                gid = int(entry.get("group_id"))
            except Exception:
                continue
            new_groups[gid] = {
                "bbox": entry.get("bbox"),
                "members": entry.get("members") or [],
                "repr": entry.get("repr"),
            }
        self._phase45_groups = new_groups
        self._phase45_group_progress = {}
        self._phase45_active = None
        self._phase45_last_out = None
        total = payload.get("total_groups", len(new_groups))
        self._update_phase45_status()
        self._redraw_phase45_overlay()
        self._append_log(
            f"[P4.5] Overlap layout ready ({len(new_groups)}/{total})",
            level=level,
        )

    def _phase45_handle_group_started(self, payload: Dict[str, Any], level: str) -> None:
        gid = payload.get("group_id")
        try:
            gid_int = int(gid)
        except Exception:
            gid_int = None
        chunk = payload.get("chunk")
        chunks = payload.get("chunks") or payload.get("total")
        size = payload.get("size")
        if gid_int is not None:
            try:
                total_chunks = int(chunks) if chunks is not None else 0
            except Exception:
                total_chunks = 0
            self._phase45_active = gid_int
            self._phase45_group_progress[gid_int] = {
                "done": int(payload.get("done", 0) or 0),
                "total": total_chunks,
                "size": size,
            }
        self._update_phase45_status()
        self._redraw_phase45_overlay()
        if gid_int is not None:
            chunk_txt = (
                f"{chunk}/{chunks}" if chunk and chunks else str(chunk) if chunk else "-"
            )
            size_txt = f"{size} tiles" if size else "tiles"
            self._append_log(
                f"[P4.5] Group G{gid_int} started chunk {chunk_txt} ({size_txt})",
                level=level,
            )

    def _phase45_handle_group_progress(self, payload: Dict[str, Any], level: str) -> None:
        gid = payload.get("group_id")
        try:
            gid_int = int(gid)
        except Exception:
            gid_int = None
        done = payload.get("done", 0)
        total = payload.get("total", 0)
        size = payload.get("size")
        try:
            done_int = int(done)
        except Exception:
            done_int = 0
        try:
            total_int = int(total)
        except Exception:
            total_int = 0
        if gid_int is not None:
            progress_entry = self._phase45_group_progress.setdefault(
                gid_int,
                {"done": 0, "total": total_int, "size": size},
            )
            progress_entry["done"] = done_int
            if total_int:
                progress_entry["total"] = total_int
            if size is not None:
                progress_entry["size"] = size
            self._phase45_group_progress[gid_int] = progress_entry
            self._phase45_active = gid_int
        self._update_phase45_status()
        self._redraw_phase45_overlay()
        if gid_int is not None and total_int:
            self._append_log(
                f"[P4.5] Group G{gid_int} progress {done_int}/{total_int}",
                level=level,
            )

    def _phase45_handle_group_result(self, payload: Dict[str, Any]) -> None:
        last_out = payload.get("out")
        if last_out:
            try:
                self._phase45_last_out = Path(str(last_out)).name
            except Exception:
                self._phase45_last_out = str(last_out)
        gid = payload.get("group_id")
        try:
            gid_int = int(gid)
        except Exception:
            gid_int = None
        if gid_int is not None:
            self._phase45_active = gid_int
        self._update_phase45_status()
        self._redraw_phase45_overlay()

    def _phase45_handle_finish(self, payload: Dict[str, Any]) -> None:
        completion_text = self._tr(
            "phase45_status_complete",
            "Phase 4.5 complete",
        )
        if self._phase45_last_out:
            completion_text = f"{completion_text} | Super: {self._phase45_last_out}"
        self._phase45_active = None
        self._update_phase45_status(status_override=completion_text)
        self._redraw_phase45_overlay()

    def _on_phase45_overlay_toggled(self, checked: bool) -> None:
        self._phase45_overlay_enabled = bool(checked)
        self._redraw_phase45_overlay()

    def _reset_progress_tracking(self) -> None:
        self._stage_progress_values = {key: 0.0 for key in self._stage_order}
        self._stage_times.clear()
        self._progress_start_time = None
        self._last_global_progress = 0.0
        self._eta_seconds_smoothed = None
        self._cpu_eta_override_deadline = None
        # ZM-PROGRESS-CONTRACT-R29 F3: clear the ETA countdown state so a stale
        # legacy ETA cannot reappear between runs.
        self._last_eta_seconds_value = None
        self._last_eta_seconds_update_mono = None
        self._weighted_progress_active = False
        self._sds_progress_active = False
        self._sds_current_phase_index = 0
        self._phase_label_floor = 0
        self._sds_files_done = 0
        self._sds_files_total = 0
        self._sds_last_eta_str = ""
        self._sds_global_progress_0_1 = 0.0
        self._sds_completed = False
        self._sds_phase_active = False
        self._sds_phase_done = 0
        self._sds_phase_total = 0
        self._sds_phase_progress.clear()
        # ZM-PROGRESS-CONTRACT-R29: reset the pure aggregator + mode/ZeGrid state
        # so a new run starts clean (no stale fractions, terminal state or mode).
        if self._progress_agg is not None:
            self._progress_agg.reset()
        self._progress_agg_mode = None
        self._zegrid_active = False
        self._zegrid_phase_floor = 0
        self._zegrid_counter_position = None
        self._zegrid_counter_stage = None
        self._zegrid_counter_done = 0
        self._zegrid_counter_total = 0
        self._progress_cycle_id = None
        self._zegrid_run_id = None
        self._zegrid_activity_cells = {}
        self._zegrid_activity_accepting = False
        self._zegrid_activity_closed = False
        self._zegrid_activity_generation = None
        self._zegrid_activity_max_attempt = {}
        self._zegrid_activity_last_seq = {}
        self._zegrid_activity_received = {}
        self._zegrid_activity_last_text = ""
        if self._zegrid_activity_label is not None:
            try:
                self._zegrid_activity_label.setText(
                    self._tr("qt_progress_placeholder", "—")
                )
            except Exception:
                pass
        # P3: fully reset the weighted progress model/priors for a new run.
        self._p3_progress.reset()
        self._zegrid_priors = {}
        self._zegrid_priors_comparable = 0
        self._p3_last_result = None
        if self._zegrid_p3_label is not None:
            try:
                self._zegrid_p3_label.setText(
                    self._tr("qt_progress_placeholder", "—")
                )
            except Exception:
                pass
        # ZM-ETA-SERVICE-R30: reset the ZeGrid hybrid ETA authority + prior state
        # so a new run starts clean (no stale estimate/priors/countdown).
        self._zegrid_eta = None
        self._zegrid_eta_records = None
        self._zegrid_stage_totals = {}
        self._zegrid_n_frames = None
        self._zegrid_cell_count = None
        self._zegrid_backend = None
        self._zegrid_workload = {}
        # ZM-ETA-ALLMODES-R31 F: reset the legacy/SDS hybrid ETA authorities,
        # records/totals/write-once flags, and Roman label floors so no stale
        # estimator, ETA, or write-once state leaks run-to-run.
        self._legacy_eta = None
        self._legacy_eta_records = None
        self._legacy_stage_totals = {}
        self._legacy_n_frames = None
        self._legacy_master_tiles = None
        self._legacy_eta_active = False
        self._legacy_eta_written = False
        self._legacy_phase_floor = 0
        self._sds_eta = None
        self._sds_eta_records = None
        self._sds_stage_totals = {}
        self._sds_eta_active = False
        self._sds_eta_written = False
        self._sds_phase_floor = 0

    def _maybe_detect_sds(self, payload: Dict[str, Any]) -> bool:
        if self._sds_progress_active:
            return True
        if not isinstance(payload, dict):
            return False
        was_active = self._sds_progress_active
        if bool(payload.get("sds_mode")):
            self._sds_progress_active = True
        else:
            phase_name = str(payload.get("phase_name") or "")
            if phase_name and any(tag in phase_name.lower() for tag in ("sds", "supadup")):
                self._sds_progress_active = True
        if self._sds_progress_active and not was_active:
            # ZM-ETA-ALLMODES-R31 C.2: SDS just detected -> replace/reset any
            # provisional legacy authority (never blend modes/histories).
            self._on_sds_detected()
        if self._sds_progress_active and self._sds_current_phase_index <= 0:
            self._sds_current_phase_index = 1
        return self._sds_progress_active

    def _compute_sds_progress_fraction(
        self,
        phase_index: Optional[int],
        files_done: Optional[int],
        files_total: Optional[int],
    ) -> float:
        total_phases = self._sds_total_phases or 7
        current_phase = self._sds_current_phase_index or 1
        if isinstance(phase_index, int) and phase_index > 0:
            current_phase = phase_index
            self._sds_current_phase_index = current_phase

        phase_progress = self._sds_phase_progress.get(current_phase, 0.0)
        if current_phase == 1:
            total_val = files_total if isinstance(files_total, int) else self._sds_files_total
            done_val = files_done if isinstance(files_done, int) else self._sds_files_done
            if isinstance(total_val, int) and total_val > 0:
                total_val_int = max(1, total_val)
                done_val_int = max(0, int(done_val))
                if done_val_int > total_val_int:
                    done_val_int = total_val_int
                self._sds_files_total = total_val_int
                self._sds_files_done = done_val_int
                phase_progress = done_val_int / float(total_val_int)
                self._sds_phase_progress[current_phase] = phase_progress
        elif current_phase == 4:
            total_val = self._sds_phase_total
            done_val = self._sds_phase_done
            if isinstance(total_val, int) and total_val > 0:
                total_val_int = max(1, total_val)
                done_val_int = max(0, min(int(done_val), total_val_int))
                self._sds_phase_progress[current_phase] = done_val_int / float(total_val_int)
                phase_progress = self._sds_phase_progress[current_phase]
        else:
            phase_progress = max(0.0, min(1.0, phase_progress))

        global_fraction = ((current_phase - 1) + phase_progress) / float(total_phases)
        global_fraction = max(0.0, min(1.0, global_fraction))
        return max(self._sds_global_progress_0_1, global_fraction)

    def _mark_sds_phase_complete(self, phase_index: int, *, advance_to: Optional[int] = None) -> None:
        if phase_index <= 0:
            return
        self._sds_progress_active = True
        self._sds_phase_progress[phase_index] = 1.0
        target_phase = advance_to if isinstance(advance_to, int) and advance_to > 0 else phase_index
        if target_phase > (self._sds_current_phase_index or 0):
            self._sds_current_phase_index = target_phase
        self._apply_sds_progress(self._compute_sds_progress_fraction(target_phase, None, None))

    def _update_sds_eta_placeholder(self, current_phase: int) -> bool:
        if self._sds_progress_active and not self._sds_completed and current_phase == 5:
            neutral_eta = self._tr("initial_eta_value", "--:--:--")
            self._set_eta_display(neutral_eta, force=True)
            return True
        return False

    def _update_sds_tiles_counter(self) -> None:
        if not self._sds_progress_active:
            return
        total_val = self._sds_files_total
        done_val = self._sds_files_done
        if isinstance(total_val, int) and total_val > 0:
            done_val = max(0, min(done_val, total_val))
            self.tiles_value_label.setText(f"{done_val} / {total_val}")
        elif isinstance(done_val, int) and done_val > 0:
            self.tiles_value_label.setText(str(done_val))
        else:
            self.tiles_value_label.setText(self._tr("qt_progress_count_placeholder", "0 / 0"))

    def _apply_sds_progress(self, fraction: float) -> None:
        bounded = max(self._sds_global_progress_0_1, max(0.0, min(1.0, fraction)))
        self._sds_global_progress_0_1 = bounded
        percent = bounded * 100.0
        self._last_global_progress = percent
        self.progress_bar.setValue(int(percent))
        if self._sds_completed and percent >= 100.0:
            self._eta_seconds_smoothed = 0.0
            self._set_eta_display("00:00:00", force=True)

    def _set_processing_state(self, running: bool) -> None:
        self._stop_gpu_eta_override()
        self._gpu_helper_active = None
        if running:
            self._reset_progress_tracking()
        else:
            self._eta_calc = None
            self._eta_seconds_smoothed = None
            self._cpu_eta_override_deadline = None
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        try:
            self.quit_save_button.setEnabled(running)
        except Exception:
            pass
        self.filter_button.setEnabled((not running) and (not self._existing_master_tiles_enabled()))
        if running:
            self.progress_bar.setValue(0)
            self.phase_value_label.setText(self._tr("qt_progress_placeholder", "Idle"))
            self._set_eta_display(self._tr("qt_progress_placeholder", "—"), force=True)
            self.elapsed_value_label.setText("00:00:00")
            self.files_value_label.setText("")
            self.tiles_value_label.setText(self._tr("qt_progress_count_placeholder", "0 / 0"))
            if self._zegrid_activity_label is not None:
                self._zegrid_activity_label.setText(
                    self._tr("qt_progress_placeholder", "—")
                )
            if self._zegrid_p3_label is not None:
                self._zegrid_p3_label.setText(
                    self._tr("qt_progress_placeholder", "—")
                )
        if self.resource_monitor_label is not None:
            self.resource_monitor_label.setText("")
        else:
            self.progress_bar.setValue(0)
            self.phase_value_label.setText(self._tr("qt_progress_placeholder", "Idle"))
            self._set_eta_display(self._tr("qt_progress_placeholder", "—"), force=True)
            self.elapsed_value_label.setText(self._tr("qt_progress_placeholder", "—"))
            self.files_value_label.setText("")
            self.tiles_value_label.setText(self._tr("qt_progress_count_placeholder", "0 / 0"))
            self._reset_progress_tracking()
        if self.language_combo is not None:
            self.language_combo.setEnabled(not running)
        self._apply_zegrid_halo_control_state(running=running)

    def _normalize_log_level(self, level: str | None) -> str:
        if not level:
            return "info"
        normalized = level.strip().lower()
        mapping = {
            "warn": "warning",
            "warning": "warning",
            "error": "error",
            "err": "error",
            "success": "success",
            "debug": "debug",
        }
        return mapping.get(normalized, "info")

    def _is_gpu_log_entry(
        self, key_candidate: Any, log_text: str, params: Dict[str, Any] | None
    ) -> bool:
        def _contains_gpu(value: Any) -> bool:
            return isinstance(value, str) and "gpu" in value.lower()

        if _contains_gpu(key_candidate):
            return True
        if isinstance(log_text, str) and _contains_gpu(log_text):
            return True
        if isinstance(params, dict):
            for val in params.values():
                if _contains_gpu(val):
                    return True
        return False

    def _translate_worker_message(
        self,
        message_key_or_raw: Any,
        params: Dict[str, Any] | None,
        level: str | None,
    ) -> str:
        params = params or {}
        # Preserve existing behaviour for raw error strings.
        if isinstance(message_key_or_raw, str) and level and level.upper() == "ERROR":
            if not message_key_or_raw.startswith("log_key_") and " " in message_key_or_raw:
                return message_key_or_raw

        level_str = level.upper() if isinstance(level, str) else "INFO"
        user_facing_levels = {
            "INFO",
            "WARN",
            "ERROR",
            "SUCCESS",
            "CRITICAL",
            "INFO_DETAIL",
            "DEBUG_DETAIL",
        }

        if level_str in user_facing_levels:
            if isinstance(message_key_or_raw, str):
                text = self.localizer.get(
                    message_key_or_raw,
                    message_key_or_raw,
                    **params,
                )
                if text == f"_{message_key_or_raw}_" and not params:
                    text = message_key_or_raw
            else:
                text = str(message_key_or_raw)
        else:
            text = str(message_key_or_raw)
            if params:
                try:
                    text = text.format(**params)
                except Exception:
                    pass

        if isinstance(text, str) and (
            text.startswith("  [Z") or text.startswith("      [Z")
        ):
            try:
                text = text.split("] ", 1)[1]
            except Exception:
                pass
        return text

    def _on_worker_log_message(
        self, level: str, message_key_or_raw: Any, params: Dict[str, Any]
    ) -> None:
        # ZM-ETA-INTEGRITY-R32: adopt the engine's effective ZeGrid ETA context
        # (backend + workload geometry) BEFORE the generic log rendering.
        if isinstance(params, dict):
            _eta_ctx = params.get("zegrid_eta_context")
            if isinstance(_eta_ctx, dict):
                self._note_zegrid_eta_context(_eta_ctx)
        level_str = str(level) if isinstance(level, str) else str(level)
        if isinstance(message_key_or_raw, str):
            normalized_key = message_key_or_raw.strip()
            if normalized_key == "sds_global_finalize_done":
                # ZM-ETA-ALLMODES-R31 F1: EXPLICIT SDS evidence may activate SDS
                # exactly once (resetting any provisional legacy authority), then
                # mark the polish phase (5) complete. Duplicate resets are avoided
                # when SDS is already active.
                self._activate_sds_once()
                self._mark_sds_phase_complete(5, advance_to=6)
                self._feed_sds_phase_complete(5)
            elif self._sds_progress_active:
                # Generic phase6/save/success keys are emitted by ordinary legacy
                # runs too; they may only feed SDS when it is ALREADY active. They
                # must never activate SDS, discard a legacy authority, or set
                # 100%/ETA 0 for a legacy run.
                if normalized_key == "run_info_phase6_started":
                    self._mark_sds_phase_complete(5, advance_to=6)
                    self._feed_sds_phase_complete(5)
                elif normalized_key == "run_success_mosaic_saved" or normalized_key.startswith("run_success_preview_saved"):
                    self._mark_sds_phase_complete(6, advance_to=7)
                    self._feed_sds_phase_complete(6)
                elif normalized_key == "run_success_processing_completed":
                    self._sds_completed = True
                    self._apply_sds_progress(1.0)
                    # ZM-ETA-ALLMODES-R31 rework-2: output-confirmed SDS success
                    # terminates the estimator at THIS instant (sticky), closing
                    # its phase timing and preventing any later timer tick from
                    # overwriting 00:00:00 before _on_worker_finished. No mode
                    # (re)classification happens in this guarded branch.
                    if self._sds_eta is not None:
                        try:
                            self._render_hybrid_eta(self._sds_eta.mark_success())
                        except Exception:
                            self._set_eta_display("00:00:00", force=True)
                    else:
                        self._set_eta_display("00:00:00", force=True)
        translated_message = self._translate_worker_message(
            message_key_or_raw, params, level_str
        )
        normalized_level = self._normalize_log_level(level_str)
        gpu_highlight = self._is_gpu_log_entry(
            message_key_or_raw, translated_message, params
        )
        self._append_log(translated_message, level=normalized_level, gpu_highlight=gpu_highlight)

    def _on_worker_progress_changed(self, percent: float) -> None:
        if self._weighted_progress_active or self._sds_progress_active:
            return
        bounded = int(max(0.0, min(100.0, percent)))
        self._last_global_progress = float(bounded)
        self.progress_bar.setValue(bounded)
        self._update_eta_from_progress(float(bounded))
        if bounded >= 100:
            self._eta_seconds_smoothed = 0.0
            self._set_eta_display("00:00:00", force=True)

    def _on_worker_stage_progress(self, stage: str, current: int, total: int) -> None:
        self._update_stage_progress(stage, current, total)

    def _on_worker_stage_progress_meta(
        self, stage: str, current: int, total: int, run_id: str
    ) -> None:
        self._update_stage_progress(stage, current, total, run_id=run_id)

    def _update_stage_progress(
        self, stage: str, current: int, total: int, *, run_id: str | None = None
    ) -> None:
        # Identity/freshness guard BEFORE any mutation (including authority,
        # aggregator, phase label, progress bar, ETA and counter).
        if not self._zegrid_run_id_allowed(run_id):
            return
        if self._sds_progress_active:
            return
        self._weighted_progress_active = True

        stage_name = str(stage or "")
        is_zegrid = stage_name.startswith("zegrid:")
        if is_zegrid:
            self._zegrid_active = True

        # Single authority: a mode-aware pure aggregator keyed on stable ids.
        # A phase reaching its local 100% never drives the GLOBAL bar to 100%.
        mode = "zegrid" if is_zegrid else "legacy"
        if self._progress_agg is None or self._progress_agg_mode != mode:
            self._progress_agg = zprogress.ProgressAggregator(zprogress.plan_for_mode(mode))
            self._progress_agg_mode = mode
        agg = self._progress_agg

        try:
            current_val = int(current)
        except (TypeError, ValueError):
            current_val = 0
        try:
            total_val = int(total)
        except (TypeError, ValueError):
            total_val = 0
        if total_val < 0:
            total_val = 0
        if total_val > 0:
            current_val = max(0, min(current_val, total_val))
        else:
            current_val = max(0, current_val)

        result = agg.on_stage(stage_name, current_val, total_val)

        if not result.known:
            # Unknown/diagnostic stage (e.g. the FRAME-counted cache_build): never
            # map its local current/total to global progress, the tiles counter or
            # the ETA. This is what kept a 0/1751 cache counter masquerading as
            # 0/9 cells.
            return

        # Tiles/item counter remains separate from the global progress bar and
        # only ever shows a CANONICAL stage's units (cells/frames of that phase).
        if is_zegrid:
            self._update_zegrid_counter(result, current_val, total_val)
        elif total_val > 0:
            self.tiles_value_label.setText(f"{current_val} / {total_val}")

        if is_zegrid and self._p3_progress.active:
            # P3 observes the same canonical stage facts; its own model owns the
            # displayed global percent (never the legacy fixed plan weights).
            self._p3_progress.observe_stage(
                str(result.normalized_id or ""),
                float(result.local_fraction or 0.0),
                result.position,
                now=float(self._p3_clock()),
            )
        else:
            global_percent = float(result.global_percent)
            self._last_global_progress = global_percent
            self.progress_bar.setValue(int(global_percent))

        if is_zegrid:
            self._set_zegrid_phase_label(result)
            normalized_id = str(result.normalized_id or "")
            if result.terminal_state is not None:
                self._close_zegrid_activity()
            elif normalized_id == "zegrid:per_cell_stack":
                ordinal = result.ordinal
                if (
                    isinstance(ordinal, int)
                    and int(self._zegrid_phase_floor or 0) <= ordinal
                    and not self._zegrid_activity_closed
                ):
                    self._zegrid_activity_accepting = True
            else:
                pos = result.position
                if isinstance(pos, int) and pos > 3:
                    # Canonical phase advanced past per_cell_stack.
                    self._close_zegrid_activity()
            # ZM-ETA-SERVICE-R30: feed the hybrid ETA authority from the stable
            # structured stage event (never the UI global percentage) and render
            # its honest estimate. Until it is ready, show the localized
            # 'estimation en cours' placeholder.
            self._feed_zegrid_eta(result, current_val, total_val)
            if self._p3_progress.active:
                self._render_zegrid_p3_progress()
        else:
            # ZM-ETA-ALLMODES-R31: legacy structured stage event feeds the hybrid
            # ETA authority (never the percent-derived path while it is active).
            self._set_legacy_phase_label(result)
            self._feed_legacy_eta(result, current_val, total_val)

    def _set_legacy_phase_label(self, result: zprogress.StageResult) -> None:
        """Roman legacy phase label (I–VIII) with a monotonic floor."""
        ordinal = result.ordinal
        if not isinstance(ordinal, int) or ordinal <= 0:
            return
        self._set_roman_phase_label(ordinal, result.display_key or "", "_legacy_phase_floor")

    def _set_zegrid_phase_label(self, result: zprogress.StageResult) -> None:
        ordinal = result.ordinal
        if not isinstance(ordinal, int) or ordinal <= 0:
            return
        if ordinal < (self._zegrid_phase_floor or 0):
            return  # never move the label backwards
        self._zegrid_phase_floor = ordinal
        roman = zprogress.roman_ordinal(ordinal)
        operation = self._tr(result.display_key or "", "")
        template = self._tr(
            zprogress.ZEGRID_PHASE_LABEL_FORMAT, "{roman} — {operation}"
        )
        try:
            label = template.format(roman=roman, operation=operation)
        except Exception:
            label = f"{roman} — {operation}" if operation else roman
        self.phase_value_label.setText(label)

    def _zegrid_run_id_allowed(self, run_id: str | None) -> bool:
        """Fail-closed run-id guard; identity is bound at startup, never learned."""
        if run_id is None:
            return True
        rid = str(run_id)
        if not rid:
            return True
        expected = self._zegrid_run_id
        return expected is not None and rid == expected

    def _bind_progress_cycle(
        self, cycle_id: int | None, *, run_id: str | None = None
    ) -> None:
        """Bind THIS run's listener/controller cycle and optional expected run id."""
        self._progress_cycle_id = None if cycle_id is None else int(cycle_id)
        self._zegrid_run_id = (
            None if run_id is None or not str(run_id) else str(run_id)
        )

    def _zegrid_counter_is_authority(self) -> bool:
        """True while ZeGrid canonical stage events own the Tiles counter."""
        return bool(self._zegrid_active or self._active_run_is_zegrid)

    def _update_zegrid_counter(
        self, result: zprogress.StageResult, current_val: int, total_val: int
    ) -> None:
        """Apply one canonical ZeGrid stage event to the Tiles counter.

        The counter is phase-scoped: advancing to a new canonical phase adopts
        that phase's own units (never a global max across different phases).
        Stale previous-phase events, inverted/out-of-order values for the same
        phase, non-comparable totals and post-terminal events are ignored.
        """
        if result.terminal_state is not None:
            return
        if not result.known:
            return
        position = result.position
        if position is None:
            position = result.ordinal
        if position is None or int(position) < 0:
            return
        position = int(position)
        current_position = self._zegrid_counter_position
        if current_position is not None and position < int(current_position):
            return
        normalized = str(result.normalized_id or "")
        if current_position is not None and position == int(current_position):
            if normalized != self._zegrid_counter_stage:
                return
            if (
                total_val > 0
                and self._zegrid_counter_total > 0
                and total_val != self._zegrid_counter_total
            ):
                return
            if total_val > 0 and current_val < self._zegrid_counter_done:
                return
        # New forward phase (or first event): adopt its units, resetting the
        # previous phase's values rather than taking a cross-phase maximum.
        if current_position is None or position > int(current_position):
            self._zegrid_counter_position = position
            self._zegrid_counter_stage = normalized
            self._zegrid_counter_done = 0
            self._zegrid_counter_total = 0
            if total_val <= 0:
                # Phase transition without measurable units: keep the last
                # counter text, but older phases are now stale.
                return
        elif total_val <= 0:
            return
        self._zegrid_counter_done = int(current_val)
        self._zegrid_counter_total = int(total_val)
        self.tiles_value_label.setText(f"{current_val} / {total_val}")

    # ------------------------------------------------------------------
    # P2: intra-cell activity (separate from the validated-cell counter).
    # ------------------------------------------------------------------
    def _clear_zegrid_activity(self, *, reset_state: bool = False) -> None:
        self._zegrid_activity_cells = {}
        self._zegrid_activity_received = {}
        if reset_state:
            self._zegrid_activity_generation = None
            self._zegrid_activity_max_attempt = {}
            self._zegrid_activity_last_seq = {}
        text = self._tr("qt_progress_placeholder", "—")
        self._zegrid_activity_last_text = text
        if self._zegrid_activity_label is not None:
            try:
                self._zegrid_activity_label.setText(text)
            except Exception:
                pass

    def _close_zegrid_activity(self, *, reset_state: bool = False) -> None:
        """Close the activity lifecycle (stop/finish/phase exit) and clear."""
        self._zegrid_activity_closed = True
        self._zegrid_activity_accepting = False
        self._clear_zegrid_activity(reset_state=reset_state)
        if self._p3_progress.active:
            self._p3_progress.update_activity_rows([])

    @staticmethod
    def _activity_progress_fingerprint(row: dict) -> tuple:
        def _pair(value):
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                return (value[0], value[1])
            return None
        return (
            str(row.get("phase") or ""),
            _pair(row.get("tile")),
            _pair(row.get("block")),
            row.get("extent_current"),
            row.get("extent_total"),
            row.get("micro_block_current"),
            row.get("micro_block_total"),
            row.get("frame_current"),
            row.get("frame_total"),
            row.get("frame_prepared"),
            row.get("attempt"),
        )

    @staticmethod
    def _activity_current_age(
        received_map: Dict[str, Dict[str, float]],
        cid: str,
        now: float,
    ) -> float:
        info = received_map.get(cid) or {}
        base = float(info.get("age", 0.0))
        mono = info.get("mono")
        if mono is None:
            return base
        return base + max(0.0, float(now) - float(mono))

    def _on_worker_zegrid_activity(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        if not self._zegrid_run_id_allowed(payload.get("run_id")):
            return
        if not (self._active_run_is_zegrid or self._zegrid_active):
            return
        if self._zegrid_activity_closed or not self._zegrid_activity_accepting:
            return
        now = float(self._zegrid_activity_clock())
        gen_val = payload.get("generation")
        gen = None
        if isinstance(gen_val, int) and not isinstance(gen_val, bool):
            gen = gen_val
        if gen is not None:
            current_gen = self._zegrid_activity_generation
            if current_gen is not None and gen < current_gen:
                return
            if current_gen is None or gen > current_gen:
                self._zegrid_activity_cells.clear()
                self._zegrid_activity_received.clear()
                self._zegrid_activity_last_seq.clear()
                self._zegrid_activity_max_attempt.clear()
                self._zegrid_activity_generation = gen
        snapshot = bool(payload.get("snapshot", True))
        kind = str(payload.get("kind") or "activity").lower()
        raw_cells = payload.get("cells")
        if not isinstance(raw_cells, list):
            raw_cells = []
        if (
            kind == "clear"
            or payload.get("clear") is True
            or (snapshot and not raw_cells)
        ):
            self._clear_zegrid_activity()
            if self._p3_progress.active:
                self._p3_progress.update_activity_rows([])
                self._render_zegrid_p3_progress()
            return
        old_cells = dict(self._zegrid_activity_cells)
        old_received = dict(self._zegrid_activity_received)
        new_cells: Dict[str, Dict[str, Any]] = dict(old_cells)
        new_received: Dict[str, Dict[str, float]] = dict(old_received)
        raw_by_cid: Dict[str, dict] = {}
        for row in raw_cells:
            if not isinstance(row, dict):
                continue
            row_cid = str(row.get("cell_id") or "")
            if row_cid:
                raw_by_cid[row_cid] = row
        if snapshot:
            for cid in list(new_cells):
                if cid not in raw_by_cid:
                    new_cells.pop(cid, None)
                    new_received.pop(cid, None)
        accepted_any = False
        for cid, row in raw_by_cid.items():
            state = str(row.get("state") or "RUNNING").upper()
            attempt_val = row.get("attempt")
            attempt = (
                attempt_val
                if isinstance(attempt_val, int)
                and not isinstance(attempt_val, bool)
                else None
            )
            existing = old_cells.get(cid)
            seq_gen = gen if gen is not None else self._zegrid_activity_generation
            attempt_key = (cid, seq_gen)
            max_attempt = self._zegrid_activity_max_attempt.get(attempt_key)
            # Attempt bound is checked BEFORE any state mutation/removal and
            # survives clear/removal until run reset or generation change.
            if (
                attempt is not None
                and max_attempt is not None
                and attempt < int(max_attempt)
            ):
                continue
            if (
                isinstance(existing, dict)
                and isinstance(existing.get("attempt"), int)
                and attempt is None
            ):
                # Cannot prove freshness without optional attempt metadata.
                continue
            seq_val = row.get("sample_seq")
            seq = (
                seq_val
                if isinstance(seq_val, int) and not isinstance(seq_val, bool)
                else None
            )
            seq_key = None
            prev_seq = None
            if seq is not None:
                seq_key = (cid, seq_gen, attempt)
                prev_seq = self._zegrid_activity_last_seq.get(seq_key)
                if prev_seq is not None and seq < int(prev_seq):
                    continue
                if (
                    existing is None
                    and prev_seq is not None
                    and seq <= int(prev_seq)
                ):
                    # Duplicate of a cleared sample never resurrects a cell.
                    continue
            if state != "RUNNING":
                # Freshness of the removal is validated first; only a newer
                # attempt/sequence (or a metadata-free legacy row) may remove.
                if seq_key is not None and seq is not None:
                    self._zegrid_activity_last_seq[seq_key] = (
                        int(prev_seq)
                        if prev_seq is not None and int(prev_seq) > seq
                        else int(seq)
                    )
                if attempt is not None:
                    self._zegrid_activity_max_attempt[attempt_key] = (
                        int(max_attempt)
                        if max_attempt is not None
                        and int(max_attempt) > attempt
                        else int(attempt)
                    )
                new_cells.pop(cid, None)
                new_received.pop(cid, None)
                accepted_any = True
                continue
            if attempt is not None:
                self._zegrid_activity_max_attempt[attempt_key] = (
                    int(max_attempt)
                    if max_attempt is not None
                    and int(max_attempt) > attempt
                    else int(attempt)
                )
            copied = dict(row)
            copied["cell_id"] = cid
            copied["state"] = "RUNNING"
            age_val = row.get("observed_age_s")
            try:
                age_f = (
                    max(0.0, float(age_val))
                    if isinstance(age_val, (int, float))
                    and not isinstance(age_val, bool)
                    else 0.0
                )
            except Exception:
                age_f = 0.0
            existing_fp = (
                self._activity_progress_fingerprint(existing)
                if isinstance(existing, dict) else None
            )
            incoming_fp = self._activity_progress_fingerprint(row)
            duplicate = (
                isinstance(existing, dict)
                and (
                    incoming_fp == existing_fp
                    or (
                        seq is not None
                        and prev_seq is not None
                        and seq == int(prev_seq)
                    )
                )
            )
            if seq_key is not None and seq is not None:
                self._zegrid_activity_last_seq[seq_key] = (
                    int(prev_seq)
                    if prev_seq is not None and int(prev_seq) > seq
                    else int(seq)
                )
            if isinstance(existing, dict) and duplicate:
                # No measured progression: keep row values and a monotone age.
                current_age = self._activity_current_age(
                    old_received, cid, now
                )
                kept_age = max(current_age, age_f)
                new_received[cid] = {"mono": now, "age": kept_age}
                accepted_any = True
                continue
            copied["observed_age_s"] = age_f
            new_cells[cid] = copied
            new_received[cid] = {
                "mono": now,
                "age": age_f,
            }
            accepted_any = True
        if snapshot and raw_cells and not accepted_any:
            # An entirely stale snapshot never clears newer state.
            return
        self._zegrid_activity_cells = new_cells
        self._zegrid_activity_received = new_received
        self._render_zegrid_activity(now=now)
        self._sync_p3_activity()

    @staticmethod
    def _act_int(value: Any) -> int | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _act_pair(cls, value: Any) -> tuple[int, int] | None:
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            return None
        first = cls._act_int(value[0])
        second = cls._act_int(value[1])
        if first is None or second is None:
            return None
        return first, second

    def _activity_format(self, key: str, fallback: str, **kwargs) -> str:
        template = self._tr(key, fallback)
        try:
            return template.format(**kwargs)
        except Exception:
            return fallback.format(**kwargs)

    def _format_zegrid_activity_row(self, row: dict, age: float) -> str:
        cid = str(row.get("cell_id") or "")
        phase = str(row.get("phase") or "")
        tile = self._act_pair(row.get("tile"))
        block = self._act_pair(row.get("block"))
        frame = self._act_pair(row.get("frame"))
        frame_cur = self._act_int(row.get("frame_current"))
        frame_tot = self._act_int(row.get("frame_total"))
        frame_prep = self._act_int(row.get("frame_prepared"))
        if frame is not None:
            if frame_cur is None:
                frame_cur = frame[0]
            if frame_tot is None:
                frame_tot = frame[1]
        ext_cur = self._act_int(row.get("extent_current"))
        ext_tot = self._act_int(row.get("extent_total"))
        micro_cur = self._act_int(row.get("micro_block_current"))
        micro_tot = self._act_int(row.get("micro_block_total"))
        detail = ""
        has_metrics = False
        if phase == "write":
            if frame_cur is not None or frame_prep is not None:
                total = frame_tot if frame_tot is not None else 0
                if (
                    frame_prep is not None
                    and frame_cur is not None
                    and frame_prep != frame_cur
                ):
                    detail = self._activity_format(
                        "zegrid_activity_prepare_both",
                        "{cell} · Preparation: {prepared} / {total} "
                        "contributions prepared, "
                        "{written} written",
                        cell=cid, prepared=frame_prep, written=frame_cur,
                        total=total,
                    )
                elif frame_cur is not None:
                    detail = self._activity_format(
                        "zegrid_activity_prepare_written",
                        "{cell} · Preparation: {written} / {total} "
                        "contributions written",
                        cell=cid, written=frame_cur, total=total,
                    )
                else:
                    detail = self._activity_format(
                        "zegrid_activity_prepare_prepared",
                        "{cell} · Preparation: {prepared} / {total} "
                        "contributions prepared",
                        cell=cid, prepared=frame_prep, total=total,
                    )
                has_metrics = True
            elif ext_cur is not None:
                detail = self._activity_format(
                    "zegrid_activity_write_extent",
                    "{cell} · Preparation: extent {current} / {total} started",
                    cell=cid, current=ext_cur,
                    total=ext_tot if ext_tot is not None else 0,
                )
                has_metrics = True
        elif phase == "cache":
            if tile is not None:
                detail = self._activity_format(
                    "zegrid_activity_cache",
                    "{cell} · Cache preparation: {current} / {total} "
                    "contributions",
                    cell=cid, current=tile[0], total=tile[1],
                )
                has_metrics = True
        elif phase == "reduce":
            if block is not None:
                bc, bt = block
                if ext_cur is not None:
                    if (
                        micro_cur is not None
                        and micro_tot is not None
                        and micro_tot > 0
                        and micro_cur >= micro_tot
                    ):
                        detail = self._activity_format(
                            "zegrid_activity_reduce_block_done",
                            "{cell} · Reduction: block {current} / {total} "
                            "finished",
                            cell=cid, current=bc, total=bt,
                        )
                    elif micro_cur is not None:
                        detail = self._activity_format(
                            "zegrid_activity_reduce_block_progress",
                            "{cell} · Reduction: block {current} / {total} "
                            "started · {sub_current} / {sub_total} sub-blocks "
                            "finished",
                            cell=cid, current=bc, total=bt,
                            sub_current=micro_cur,
                            sub_total=micro_tot if micro_tot is not None else 0,
                        )
                    else:
                        detail = self._activity_format(
                            "zegrid_activity_reduce_block_started",
                            "{cell} · Reduction: block {current} / {total} "
                            "started",
                            cell=cid, current=bc, total=bt,
                        )
                    has_metrics = True
                elif tile is not None:
                    detail = self._activity_format(
                        "zegrid_activity_reduce_tile_block",
                        "{cell} · Reduction: tile {tile_current} / "
                        "{tile_total} · {block_current} / {block_total} blocks "
                        "finished",
                        cell=cid,
                        tile_current=tile[0], tile_total=tile[1],
                        block_current=bc, block_total=bt,
                    )
                    has_metrics = True
                else:
                    detail = self._activity_format(
                        "zegrid_activity_reduce_block_started",
                        "{cell} · Reduction: block {current} / {total} started",
                        cell=cid, current=bc, total=bt,
                    )
                    has_metrics = True
            elif tile is not None:
                detail = self._activity_format(
                    "zegrid_activity_reduce_tile",
                    "{cell} · Reduction: tile {tile_current} / {tile_total} "
                    "started",
                    cell=cid,
                    tile_current=tile[0], tile_total=tile[1],
                )
                has_metrics = True
        elif phase == "finalize":
            detail = self._activity_format(
                "zegrid_activity_finalize",
                "{cell} · Finalization in progress",
                cell=cid,
            )
            has_metrics = True
        stale = age >= ZEGRID_ACTIVITY_STALE_S
        if stale:
            if has_metrics and detail:
                suffix = self._activity_format(
                    "zegrid_activity_stale_suffix",
                    "no progress observed for {age:.0f} s",
                    age=age,
                )
                return f"{detail} · {suffix}"
            return self._activity_format(
                "zegrid_activity_stale",
                "{cell} · no progress observed for {age:.0f} s",
                cell=cid, age=age,
            )
        if has_metrics and detail:
            return detail
        return self._activity_format(
            "zegrid_activity_running",
            "{cell} · calculating, ETA pending",
            cell=cid,
        )

    def _format_multi_activity(self, rows: list) -> str:
        preparing = 0
        reducing = 0
        other = 0
        oldest_age = 0.0
        for _cid, row, age in rows:
            oldest_age = max(oldest_age, float(age))
            phase = str(row.get("phase") or "")
            if phase in ("cache", "write", "phase1"):
                preparing += 1
            elif phase == "reduce":
                reducing += 1
            else:
                other += 1
        parts = []
        if preparing:
            parts.append(self._activity_format(
                "zegrid_activity_summary_prepare",
                "{count} preparing", count=preparing,
            ))
        if reducing:
            parts.append(self._activity_format(
                "zegrid_activity_summary_reduce",
                "{count} reducing", count=reducing,
            ))
        if other:
            parts.append(self._activity_format(
                "zegrid_activity_summary_other",
                "{count} other", count=other,
            ))
        text = self._activity_format(
            "zegrid_activity_multi",
            "{count} active cells — {details}",
            count=len(rows), details=", ".join(parts) if parts else "—",
        )
        if oldest_age >= ZEGRID_ACTIVITY_STALE_S:
            suffix = self._activity_format(
                "zegrid_activity_stale_suffix",
                "no progress observed for {age:.0f} s",
                age=oldest_age,
            )
            text = f"{text} · {suffix}"
        return text

    def _render_zegrid_activity(self, *, now: float | None = None) -> None:
        label = self._zegrid_activity_label
        if label is None:
            return
        cells = self._zegrid_activity_cells
        if not cells:
            text = self._tr("qt_progress_placeholder", "—")
        else:
            stamp = (
                float(self._zegrid_activity_clock())
                if now is None else float(now)
            )
            rows = []
            for cid in sorted(cells):
                row = cells[cid]
                info = self._zegrid_activity_received.get(cid) or {}
                base_age = float(info.get("age", 0.0))
                mono = info.get("mono")
                local_age = (
                    max(0.0, stamp - float(mono))
                    if mono is not None else 0.0
                )
                rows.append((cid, row, base_age + local_age))
            if len(rows) == 1:
                _cid, row, age = rows[0]
                text = self._format_zegrid_activity_row(row, age)
            else:
                text = self._format_multi_activity(rows)
        if text == self._zegrid_activity_last_text:
            return
        self._zegrid_activity_last_text = text
        try:
            label.setText(text)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # P3: representative weighted progress (display only; separate from the
    # legacy aggregator and from the ETA authorities).
    # ------------------------------------------------------------------
    def _on_worker_zegrid_progress_fact(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        if not self._zegrid_run_id_allowed(payload.get("run_id")):
            return
        if not (self._active_run_is_zegrid or self._zegrid_active):
            return
        if self._sds_progress_active:
            return
        was_active = self._p3_progress.active
        self._p3_progress.apply_fact(payload)
        if self._p3_progress.contract_disabled:
            # Explicit non-contractual path (no nominative validated IDs):
            # restore the legacy aggregator before the stack; never infer IDs
            # from rank/offset.
            self._restore_legacy_zegrid_progress()
            return
        if not self._p3_progress.active:
            return
        self._zegrid_active = True
        self._weighted_progress_active = True
        if not was_active and self._p3_progress.active:
            # P3 is authoritative from its start: never keep a legacy fixed-plan
            # accumulation before the budget/grid is known.
            self.progress_bar.setValue(0)
            self._last_global_progress = 0.0
        if self._p3_progress.active:
            self._render_zegrid_p3_progress()

    def _restore_legacy_zegrid_progress(self) -> None:
        self._p3_last_result = None
        if self._zegrid_p3_label is not None:
            try:
                self._zegrid_p3_label.setText(
                    self._tr("qt_progress_placeholder", "—")
                )
            except Exception:
                pass
        agg = self._progress_agg
        if agg is not None:
            pct = float(agg.global_percent or 0.0)
            self._last_global_progress = pct
            self.progress_bar.setValue(int(max(0.0, min(100.0, pct))))

    def _p3_reason_text(self, reason: Any) -> str:
        key = str(reason or "").strip()
        if not key:
            return ""
        mapping = {
            "areas_incomplete": (
                "zegrid_p3_fallback_areas",
                "areas incomplete: contributions fallback for the whole stack",
            ),
            "identity_or_contributions_unknown": (
                "zegrid_p3_fallback_unknown",
                "cell identities or contributions unknown — waiting",
            ),
            "zero_total": (
                "zegrid_p3_fallback_zero",
                "total stack work is zero — waiting",
            ),
            "no_cells": (
                "zegrid_p3_fallback_no_cells",
                "no planned cells — waiting",
            ),
            "invalid_workload": (
                "zegrid_p3_fallback_invalid",
                "workload data invalid — waiting",
            ),
            "plan_conflict": (
                "zegrid_p3_fallback_conflict",
                "conflicting workload plan — waiting",
            ),
            "attribution_unreliable": (
                "zegrid_p3_fallback_attribution",
                "cell attribution unreliable — recognized IDs only",
            ),
            "gauge_pending": (
                "zegrid_p3_fallback_gauge_pending",
                "gauge mode pending",
            ),
            "gauge_verification_pending": (
                "zegrid_p3_fallback_gauge_verify",
                "gauge verification pending",
            ),
            "gauge_conflict": (
                "zegrid_p3_fallback_gauge_conflict",
                "gauge mode conflict — waiting",
            ),
            "no_global_cost": (
                "zegrid_p3_fallback_no_cost",
                "global phase costs unavailable — waiting",
            ),
            "awaiting_workload": (
                "zegrid_p3_fallback_awaiting_workload",
                "workload pending",
            ),
            "cost_selection_pending": (
                "zegrid_p3_fallback_cost_selection",
                "waiting for initial phase-cost selection",
            ),
        }
        key_name, fallback = mapping.get(
            key, ("zegrid_p3_fallback_generic", key)
        )
        try:
            template = str(self._tr(key_name, fallback))
            if key_name == "zegrid_p3_fallback_generic":
                return template.format(reason=key)
            return template
        except Exception:
            return fallback

    def _p3_gauge_text(self, mode: Any) -> str:
        mode_s = str(mode or "").strip().lower()
        if mode_s == "imported":
            return str(self._tr(
                "zegrid_p3_gauge_imported",
                "gauge imported — verification measured once",
            ))
        if mode_s == "restored":
            return str(self._tr(
                "zegrid_p3_gauge_restored",
                "gauge restored — verification measured once",
            ))
        if mode_s == "computed":
            return str(self._tr(
                "zegrid_p3_gauge_computed",
                "gauge computed",
            ))
        return ""

    def _p3_join(self, base: str, suffix: str) -> str:
        if not suffix:
            return base
        try:
            template = self._tr("zegrid_p3_join", "{base} · {suffix}")
            return str(template).format(base=base, suffix=suffix)
        except Exception:
            return f"{base} · {suffix}"

    def _p3_format_result(self, res: Dict[str, Any]) -> str:
        mode = str(res.get("mode") or "pending")
        fallback = res.get("fallback")
        if mode == "global":
            pct = float(res.get("global_percent") or 0.0)
            dimension = str(res.get("dimension") or "relative")
            if dimension == "seconds":
                base = str(self._tr(
                    "zegrid_p3_global_seconds",
                    "{percent:.1f} % — comparable phase costs (seconds)",
                )).format(percent=pct)
            else:
                base = str(self._tr(
                    "zegrid_p3_global_relative",
                    "{percent:.1f} % — relative work units (non-temporal fallback)",
                )).format(percent=pct)
            gauge_txt = self._p3_gauge_text(res.get("gauge_mode"))
            if gauge_txt:
                base = self._p3_join(base, gauge_txt)
            if fallback and fallback != "relative_no_history":
                reason = self._p3_reason_text(fallback)
                if reason:
                    base = self._p3_join(base, reason)
            return base
        if mode == "stack_only":
            stack_pct = float(res.get("stack_percent") or 0.0)
            base = str(self._tr(
                "zegrid_p3_stack_only",
                "Stack only: {percent:.1f} % — global progress awaiting a "
                "reliable estimate",
            )).format(percent=stack_pct)
            reason = self._p3_reason_text(fallback)
            if reason:
                base = self._p3_join(base, reason)
            return base
        base = str(self._tr(
            "zegrid_p3_pending",
            "Global progress pending — phase and units shown above",
        ))
        reason = self._p3_reason_text(fallback)
        if reason and fallback != "awaiting_workload":
            base = self._p3_join(base, reason)
        return base

    def _render_zegrid_p3_progress(self) -> None:
        if not self._p3_progress.active:
            return
        res = self._p3_progress.evaluate(now=float(self._p3_clock()))
        self._p3_last_result = res
        label = self._zegrid_p3_label
        terminal = res.get("terminal")
        if terminal == "success":
            if label is not None:
                try:
                    label.setText(str(self._tr(
                        "zegrid_p3_complete", "100.0 % — run complete"
                    )))
                except Exception:
                    pass
            self.progress_bar.setValue(100)
            self._last_global_progress = 100.0
            return
        if terminal in ("fail", "cancel"):
            # Immutable terminal state: display the frozen snapshot; never move
            # the bar or invent a new percent after failure/cancellation.
            text = self._p3_format_result(res)
            frozen = str(self._tr("zegrid_p3_terminal_frozen", "frozen"))
            text = self._p3_join(text, frozen)
            if label is not None:
                try:
                    label.setText(text)
                except Exception:
                    pass
            return
        text = self._p3_format_result(res)
        if label is not None:
            try:
                label.setText(text)
            except Exception:
                pass
        if str(res.get("mode") or "") == "global":
            pct = max(0.0, min(zpw.TERMINAL_CAP_PCT, float(res.get("global_percent") or 0.0)))
            self.progress_bar.setValue(int(pct))
            self._last_global_progress = float(pct)

    def _sync_p3_activity(self) -> None:
        if not self._p3_progress.active:
            return
        rows = []
        for row in self._zegrid_activity_cells.values():
            if not isinstance(row, dict):
                continue
            item = dict(row)
            if (
                item.get("generation") is None
                and self._zegrid_activity_generation is not None
            ):
                item["generation"] = int(
                    self._zegrid_activity_generation
                )
            rows.append(item)
        self._p3_progress.update_activity_rows(rows)
        self._render_zegrid_p3_progress()

    # ------------------------------------------------------------------
    # ZM-ETA-SERVICE-R30: ZeGrid hybrid ETA authority (separate from R29
    # progress aggregator; never fed from the UI global percentage).
    # ------------------------------------------------------------------
    def _ensure_zegrid_eta(self) -> zeta.HybridEtaEstimator | None:
        """Create the ZeGrid ETA estimator on first stable stage; cache records.

        Raw sanitized history records are read from disk ONCE per run and cached
        in ``_zegrid_eta_records`` (never reread per event). Priors are then
        (re)selected from that cache via :meth:`_reselect_zegrid_priors`.
        """
        if self._zegrid_eta is not None:
            return self._zegrid_eta
        est = zeta.HybridEtaEstimator(zprogress.ZEGRID_PLAN)
        self._zegrid_eta = est
        if self._zegrid_eta_records is None:
            try:
                self._zegrid_eta_records = zeta.load_eta_history()
            except Exception:
                self._zegrid_eta_records = []
        self._reselect_zegrid_priors()
        return est

    def _reselect_zegrid_priors(self) -> None:
        """Reselect estimator priors from cached records + learned stage totals.

        Uses exact per-stage totals (``_zegrid_stage_totals``) with
        ``n_frames``/``cell_count`` as fallback for older records. Best-effort
        (never fatal); called whenever a newly observed exact stage total changes
        so the gauge/per-cell priors are rescaled as totals become known.
        """
        est = self._zegrid_eta
        signature = zeta.build_workload_signature(
            n_frames=self._zegrid_n_frames,
            cell_count=self._zegrid_cell_count,
            input_pixels_total=self._zegrid_workload.get(
                "input_pixels_total"
            ),
            stack_work_px=self._zegrid_workload.get("stack_work_px"),
            canvas_px=self._zegrid_workload.get("canvas_px"),
        )
        selection_ready = bool(
            self._zegrid_backend is not None
            and all(
                int(signature.get(key) or 0) > 0
                for key in (
                    "n_frames",
                    "cell_count",
                    "input_pixels_total",
                    "stack_work_px",
                    "canvas_px",
                )
            )
        )
        priors: Dict[str, float] = {}
        comparable = 0
        if self._zegrid_eta_records is None:
            # Selection must see the real cached history before it is declared
            # complete (never a premature no-history fallback).
            try:
                self._zegrid_eta_records = zeta.load_eta_history()
            except Exception:
                self._zegrid_eta_records = []
        try:
            records = self._zegrid_eta_records or []
            priors, comparable = zeta.select_zegrid_priors(
                records,
                n_frames=self._zegrid_n_frames,
                cell_count=self._zegrid_cell_count,
                stage_totals=self._zegrid_stage_totals or None,
                backend=self._zegrid_backend,
                workload=signature,
            )
        except Exception:
            priors, comparable = {}, 0
        self._zegrid_priors = dict(priors or {})
        self._zegrid_priors_comparable = int(comparable or 0)
        # P3 update is isolated: a P3 exception must never skip the ETA
        # estimator prior update below.
        try:
            self._p3_progress.set_priors(
                self._zegrid_priors,
                self._zegrid_priors_comparable,
                selection_ready=selection_ready,
            )
            if self._p3_progress.active:
                self._render_zegrid_p3_progress()
        except Exception:
            pass
        if est is not None:
            try:
                est.set_priors(priors, comparable_histories=comparable)
            except Exception:
                pass

    def _note_zegrid_eta_context(self, payload: dict) -> None:
        """Adopt the engine's effective backend/workload ETA context.

        ZM-ETA-INTEGRITY-R32: the GUI runs the engine out-of-process, so it
        cannot otherwise know the EFFECTIVE backend (a requested GPU may be
        frozen off, unavailable or fall back) or the canvas geometry. The engine
        publishes one plain log message with structured kwargs; this is the
        bounded bridge. Anything missing stays unknown and selection fails
        closed — a mode/workload guess is never made here.
        """
        if not isinstance(payload, dict):
            return
        changed = False
        if "backend" in payload:
            # An EXPLICIT backend fact always wins: an unrecognized/unknown
            # value must clear the previous backend (and its priors) rather
            # than silently retaining a GPU prior after a CPU fallback.
            backend = zeta.normalize_backend(payload.get("backend"))
            if backend != self._zegrid_backend:
                self._zegrid_backend = backend
                changed = True
                if self._zegrid_eta is not None:
                    # HARD invalidation before any reselect.
                    try:
                        self._zegrid_eta.set_priors({}, comparable_histories=0)
                    except Exception:
                        pass
        for key in (
            "n_frames",
            "cell_count",
            "input_pixels_total",
            "stack_work_px",
            "canvas_px",
        ):
            try:
                val = int(payload.get(key) or 0)
            except (TypeError, ValueError):
                val = 0
            if val > 0 and self._zegrid_workload.get(key) != val:
                self._zegrid_workload[key] = val
                changed = True
        if self._zegrid_n_frames is None:
            nf = self._zegrid_workload.get("n_frames")
            if nf:
                self._zegrid_n_frames = int(nf)
                changed = True
        if self._zegrid_cell_count is None:
            cc = self._zegrid_workload.get("cell_count")
            if cc:
                self._zegrid_cell_count = int(cc)
                changed = True
        if changed:
            self._reselect_zegrid_priors()

    def _observe_zegrid_stage_total(self, normalized: str, total: int) -> None:
        """Record a newly learned exact stage total; reselect priors on change.

        setup/gauge/per_cell_stack/finalize have exact totals; setup also drives
        ``n_frames`` and per_cell_stack drives ``cell_count``. A change triggers a
        prior reselection (per-cell rescale when cell_count arrives, exact gauge
        total when gauge total arrives).
        """
        stage_total_key = None
        if normalized == "zegrid:setup" and total > 0:
            self._zegrid_n_frames = int(total)
            stage_total_key = "setup"
        elif normalized == "zegrid:gauge" and total > 0:
            stage_total_key = "gauge"
        elif normalized == "zegrid:per_cell_stack" and total > 0:
            self._zegrid_cell_count = int(total)
            stage_total_key = "per_cell_stack"
        elif normalized == "zegrid:finalize" and total > 0:
            stage_total_key = "finalize"
        if stage_total_key is None:
            return
        new_total = int(total)
        if self._zegrid_stage_totals.get(stage_total_key) != new_total:
            self._zegrid_stage_totals[stage_total_key] = new_total
            self._reselect_zegrid_priors()

    def _feed_zegrid_eta(self, result: zprogress.StageResult, current: int, total: int) -> None:
        """Feed one stable ZeGrid stage event to the estimator and render its ETA."""
        # Capture workload context / exact stage totals BEFORE creating the
        # estimator, so the very first (setup) event already scales priors.
        normalized = result.normalized_id
        self._observe_zegrid_stage_total(normalized, int(total))
        est = self._ensure_zegrid_eta()
        if est is None:
            return
        try:
            est.set_context(
                n_frames=self._zegrid_n_frames,
                cell_count=self._zegrid_cell_count,
                backend=self._zegrid_backend,
            )
            eta = est.on_stage(normalized, int(current), int(total))
        except Exception:
            eta = None
        self._render_hybrid_eta(eta)

    def _render_hybrid_eta(self, eta) -> None:
        """Render a hybrid EtaResult as a localized honest label (all modes).

        Not-ready -> ``estimation en cours``; ready -> ``≈ HH:MM:SS``; stalled
        localized; terminal success -> ``00:00:00``; fail/cancel -> neutral.
        """
        if eta is None:
            self._set_eta_display(
                self._tr(zprogress.ETA_ESTIMATION_IN_PROGRESS, "estimation en cours"),
                force=True,
            )
            return
        terminal = getattr(eta, "terminal", None)
        if terminal == "success":
            self._set_eta_display("00:00:00", force=True)
            return
        if terminal in ("fail", "cancel"):
            self._set_eta_display(self._tr("initial_eta_value", "--:--:--"), force=True)
            return
        if not getattr(eta, "ready", False):
            self._set_eta_display(
                self._tr(zprogress.ETA_ESTIMATION_IN_PROGRESS, "estimation en cours"),
                force=True,
            )
            return
        remaining = getattr(eta, "remaining_seconds", None)
        if remaining is None:
            self._set_eta_display(
                self._tr(zprogress.ETA_ESTIMATION_IN_PROGRESS, "estimation en cours"),
                force=True,
            )
            return
        approx = self._tr("zegrid_eta_approx_format", "≈ {eta}").format(
            eta=format_eta_hms(float(remaining))
        )
        if getattr(eta, "stalled", False):
            stalled = self._tr("zegrid_eta_stalled", "stalled")
            approx = f"{approx} ({stalled})"
        self._set_eta_display(approx, force=True)

    # ------------------------------------------------------------------
    # ZM-ETA-ALLMODES-R31: legacy/SDS hybrid ETA authorities (same pure
    # HybridEtaEstimator as ZeGrid, one per mode; never blend modes/history).
    # ------------------------------------------------------------------
    def _ensure_legacy_eta(self) -> zeta.HybridEtaEstimator | None:
        """Create the legacy hybrid ETA authority on first structured event.

        Records are read from disk ONCE per run (``_legacy_eta_records``) and
        priors are (re)selected from that cache as learned totals change.
        """
        if self._legacy_eta is not None:
            return self._legacy_eta
        # Never create a legacy authority once SDS owns the run.
        if self._sds_eta is not None or self._sds_eta_active:
            return None
        est = zeta.HybridEtaEstimator(zprogress.LEGACY_PLAN)
        self._legacy_eta = est
        if self._legacy_eta_records is None:
            try:
                self._legacy_eta_records = zeta.load_eta_history()
            except Exception:
                self._legacy_eta_records = []
        self._reselect_legacy_priors()
        return est

    def _reselect_legacy_priors(self) -> None:
        """Reselect legacy priors (v2 preferred, v1 bootstrap fallback).

        ``phase1`` total -> ``n_frames``, ``phase3`` total -> ``master_tiles``,
        with exact per-stage totals preferred. Best-effort; never fatal.
        """
        est = self._legacy_eta
        if est is None:
            return
        try:
            records = self._legacy_eta_records or []
            priors, comparable = zeta.select_mode_priors(
                records,
                mode="legacy",
                n_frames=self._legacy_n_frames,
                master_tiles=self._legacy_master_tiles,
                stage_totals=self._legacy_stage_totals or None,
            )
            est.set_priors(priors, comparable_histories=comparable)
        except Exception:
            pass

    def _observe_legacy_stage_total(self, normalized: str, total: int) -> None:
        """Learn legacy exact stage totals (phase1=n_frames, phase3=master tiles,
        phase5=exact steps) and reselect priors on change."""
        key = None
        if normalized == "phase1" and total > 0:
            self._legacy_n_frames = int(total)
            key = "phase1"
        elif normalized == "phase3" and total > 0:
            self._legacy_master_tiles = int(total)
            key = "phase3"
        elif normalized == "phase5" and total > 0:
            key = "phase5"
        if key is None:
            return
        new_total = int(total)
        if self._legacy_stage_totals.get(key) != new_total:
            self._legacy_stage_totals[key] = new_total
            self._reselect_legacy_priors()

    def _feed_legacy_eta(self, result: zprogress.StageResult, current: int, total: int) -> None:
        """Feed one stable legacy stage event to the estimator and render its ETA."""
        normalized = result.normalized_id
        self._observe_legacy_stage_total(normalized, int(total))
        est = self._ensure_legacy_eta()
        if est is None:
            return
        self._legacy_eta_active = True
        try:
            est.set_context(
                n_frames=self._legacy_n_frames,
                master_tiles=self._legacy_master_tiles,
            )
            eta = est.on_stage(normalized, int(current), int(total))
        except Exception:
            eta = None
        self._render_hybrid_eta(eta)

    def _feed_legacy_phase_transition(self, phase_id: str) -> None:
        """Feed a legacy ``PHASE_UPDATE:<id>`` transition as an unknown-total
        phase start (so phases lacking STAGE_PROGRESS still get timed/estimated)."""
        stage_id = zprogress.legacy_phase_id_to_stage(phase_id)
        if stage_id is None:
            return
        est = self._ensure_legacy_eta()
        if est is None:
            return
        self._legacy_eta_active = True
        try:
            eta = est.on_stage(stage_id, 0, 0)
        except Exception:
            eta = None
        self._render_hybrid_eta(eta)

    def _discard_legacy_eta(self) -> None:
        """Reset any provisional legacy authority (mode switch to SDS)."""
        self._legacy_eta = None
        self._legacy_eta_records = None
        self._legacy_stage_totals = {}
        self._legacy_n_frames = None
        self._legacy_master_tiles = None
        self._legacy_eta_active = False
        self._legacy_eta_written = False
        self._legacy_phase_floor = 0

    def _on_sds_detected(self) -> None:
        """SDS detected: replace/reset any provisional legacy authority."""
        self._discard_legacy_eta()

    def _activate_sds_once(self) -> None:
        """ZM-ETA-ALLMODES-R31 F1: activate SDS exactly once from explicit evidence.

        Sets ``_sds_progress_active`` and resets any provisional legacy authority
        on the FIRST activation only; no duplicate reset when SDS is already
        active. Sets the initial phase index if not yet set.
        """
        if self._sds_progress_active:
            return
        self._sds_progress_active = True
        self._on_sds_detected()
        if self._sds_current_phase_index <= 0:
            self._sds_current_phase_index = 1

    def _ensure_sds_eta(self) -> zeta.HybridEtaEstimator | None:
        """Create the SDS hybrid ETA authority on first SDS event."""
        if self._sds_eta is not None:
            return self._sds_eta
        # SDS replaces any provisional legacy authority; never blend modes.
        self._discard_legacy_eta()
        est = zeta.HybridEtaEstimator(zprogress.SDS_PLAN)
        self._sds_eta = est
        if self._sds_eta_records is None:
            try:
                self._sds_eta_records = zeta.load_eta_history()
            except Exception:
                self._sds_eta_records = []
        self._reselect_sds_priors()
        return est

    def _reselect_sds_priors(self) -> None:
        """Reselect SDS priors (v2 only, never v1, never cross-mode)."""
        est = self._sds_eta
        if est is None:
            return
        try:
            records = self._sds_eta_records or []
            priors, comparable = zeta.select_mode_priors(
                records,
                mode="sds",
                stage_totals=self._sds_stage_totals or None,
            )
            est.set_priors(priors, comparable_histories=comparable)
        except Exception:
            pass

    def _observe_sds_stage_total(self, stage_id: str, total: int) -> None:
        """Learn an SDS exact stage total and reselect priors on change."""
        if stage_id not in zeta.SDS_STAGE_NAMES or total <= 0:
            return
        new_total = int(total)
        if self._sds_stage_totals.get(stage_id) != new_total:
            self._sds_stage_totals[stage_id] = new_total
            self._reselect_sds_priors()

    def _feed_sds_stage(self, stage_id: str, current: int, total: int) -> None:
        """Feed one stable SDS stage event (files / coadd) to the estimator."""
        self._observe_sds_stage_total(stage_id, int(total))
        est = self._ensure_sds_eta()
        if est is None:
            return
        self._sds_eta_active = True
        try:
            eta = est.on_stage(stage_id, int(current), int(total))
        except Exception:
            eta = None
        self._render_hybrid_eta(eta)

    def _feed_sds_phase_transition(self, phase_index: int) -> None:
        """Feed an SDS numeric phase transition as an unknown-total phase start."""
        stage_id = zprogress.sds_phase_id_to_stage(phase_index)
        if stage_id is None:
            return
        est = self._ensure_sds_eta()
        if est is None:
            return
        self._sds_eta_active = True
        try:
            eta = est.on_stage(stage_id, 0, 0)
        except Exception:
            eta = None
        self._render_hybrid_eta(eta)

    def _feed_sds_phase_complete(self, phase_index: int) -> None:
        """Mark an SDS phase complete (polish/save/cleanup log transitions)."""
        stage_id = zprogress.sds_phase_id_to_stage(phase_index)
        if stage_id is None:
            return
        est = self._ensure_sds_eta()
        if est is None:
            return
        self._sds_eta_active = True
        try:
            eta = est.on_stage(stage_id, 1, 1)
        except Exception:
            eta = None
        self._render_hybrid_eta(eta)

    def _structured_eta_active(self) -> bool:
        """True when ANY hybrid ETA authority owns the display (any mode)."""
        return bool(self._zegrid_active or self._legacy_eta_active or self._sds_eta_active)

    def _set_roman_phase_label(self, ordinal: int, display_key: str, floor_attr: str) -> None:
        """Set the phase label as ``{roman} — {operation}`` with a monotonic floor."""
        if not isinstance(ordinal, int) or ordinal <= 0:
            return
        floor = getattr(self, floor_attr, 0) or 0
        if ordinal < floor:
            return  # never move the label backwards
        setattr(self, floor_attr, ordinal)
        roman = zprogress.roman_ordinal(ordinal)
        operation = self._tr(display_key or "", "")
        template = self._tr(zprogress.PHASE_LABEL_FORMAT, "{roman} — {operation}")
        try:
            label = template.format(roman=roman, operation=operation)
        except Exception:
            label = f"{roman} — {operation}" if operation else roman
        self.phase_value_label.setText(label)

    def _set_sds_phase_label(self, phase_index: int) -> None:
        """Roman SDS phase label (I–VII) with a monotonic floor."""
        desc = zprogress.SDS_PLAN.stage(zprogress.sds_phase_id_to_stage(phase_index) or "")
        if desc is None:
            return
        self._set_roman_phase_label(desc.ordinal, desc.display_key, "_sds_phase_floor")

    def _on_worker_phase45_event(self, key: str, payload: Dict[str, Any], level: str) -> None:
        data = payload if isinstance(payload, dict) else {}
        normalized_level = self._normalize_log_level(level)
        if key == "p45_start":
            self._phase45_reset_overlay()
            self._phase45_log_translated(key, data, normalized_level)
            return
        if key == "p45_groups_layout":
            self._phase45_handle_groups_layout(data, normalized_level)
            return
        if key == "p45_group_started":
            self._phase45_handle_group_started(data, normalized_level)
            return
        if key == "p45_group_progress":
            self._phase45_handle_group_progress(data, normalized_level)
            return
        if key == "p45_group_result":
            self._phase45_handle_group_result(data)
            return
        if key == "p45_finished":
            self._phase45_handle_finish(data)
            self._phase45_log_translated(key, data, normalized_level)
            return
        self._phase45_log_translated(key, data, normalized_level)

    def _on_worker_phase_changed(self, stage: str, payload: Dict[str, Any]) -> None:
        payload_dict = payload if isinstance(payload, dict) else {}
        if not self._zegrid_run_id_allowed(payload_dict.get("run_id")):
            return
        phase_id = payload_dict.get("phase_id")
        if isinstance(phase_id, str):
            normalized_id = phase_id.strip()
            if self._sds_progress_active:
                # SDS numeric phase transition (1..7).
                idx = self._phase_id_to_index(normalized_id)
                self._bump_phase_label_floor(idx)
                self._apply_sds_progress(self._compute_sds_progress_fraction(idx, None, None))
                # ZM-ETA-ALLMODES-R31: feed the SDS hybrid ETA authority + Roman label.
                if isinstance(idx, int) and idx > 0:
                    self._feed_sds_phase_transition(idx)
                    self._set_sds_phase_label(idx)
                return
            # Legacy PHASE_UPDATE transition (1..7 / 4.5): feed as unknown-total
            # phase start; present the Roman label for known structured ids.
            self._feed_legacy_phase_transition(normalized_id)
            stage_id = zprogress.legacy_phase_id_to_stage(normalized_id)
            desc = zprogress.LEGACY_PLAN.stage(stage_id) if stage_id else None
            if desc is not None:
                self._set_roman_phase_label(desc.ordinal, desc.display_key, "_legacy_phase_floor")
                return
            # Unknown/old raw phase id: safe existing formatting.
            phase_idx = self._phase_id_to_index(normalized_id)
            self._bump_phase_label_floor(phase_idx)
            stage_label = self._format_phase_display_from_id(normalized_id)
            self.phase_value_label.setText(stage_label)
            return

        sds_phase = bool(payload_dict.get("sds_phase"))
        # Defensive default: the SDS branch below does not necessarily assign a
        # label, and the trailing `if isinstance(stage_label, str)` must never
        # raise UnboundLocalError (SDS runs hit this path on every phase change).
        stage_label: str | None = None
        if sds_phase:
            current_val = payload_dict.get("current")
            total_val = payload_dict.get("total")
            if isinstance(current_val, int):
                self._sds_phase_done = current_val
            if isinstance(total_val, int):
                self._sds_phase_total = total_val
            self._sds_phase_active = not payload_dict.get("sds_final", False)
            # ZM-ETA-ALLMODES-R31: SDS global-coadd (phase 4) current/total payload
            # feeds the hybrid authority; equal global percent is NOT the ETA.
            if isinstance(current_val, int):
                self._feed_sds_stage(
                    "sds_phase_4", current_val, total_val if isinstance(total_val, int) else 0
                )
            self._set_sds_phase_label(4)
            self._apply_sds_progress(
                self._compute_sds_progress_fraction(4, None, None)
            )
        else:
            if stage == "phase4_grid":
                self._sds_phase_active = False
            # ZM-PROGRESS-CONTRACT-R29: ZeGrid stage ids are owned by the stage
            # aggregator path (_on_worker_stage_progress), not this label writer.
            if str(stage).startswith("zegrid:"):
                stage_label = None
            else:
                stage_idx = self._infer_phase_index_from_stage(stage)
                floor_idx = int(self._phase_label_floor or 0)
                if isinstance(stage_idx, int) and stage_idx > 0 and stage_idx < floor_idx:
                    stage_label = None
                else:
                    self._bump_phase_label_floor(stage_idx)
                    stage_label = self._format_stage_name(stage)
        if isinstance(stage_label, str):
            self.phase_value_label.setText(stage_label)

        current = payload_dict.get("current")
        total = payload_dict.get("total")
        if (
            not str(stage or "").startswith("zegrid:")
            and isinstance(current, int)
            and isinstance(total, int)
            and total > 0
        ):
            self.tiles_value_label.setText(f"{current} / {total}")

    def _on_worker_stats_updated(self, payload: Dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        if not self._zegrid_run_id_allowed(payload.get("run_id")):
            return
        sds_active = self._maybe_detect_sds(payload)
        phase_idx_val = payload.get("phase_index")
        phase_idx = int(phase_idx_val) if isinstance(phase_idx_val, int) else None
        if sds_active:
            files_done = payload.get("files_done") if isinstance(payload.get("files_done"), int) else None
            files_total = payload.get("files_total") if isinstance(payload.get("files_total"), int) else None
            fraction = self._compute_sds_progress_fraction(phase_idx, files_done, files_total)
            self._apply_sds_progress(fraction)
            # ZM-ETA-ALLMODES-R31: SDS phase transition + phase-1 files feed the
            # hybrid ETA authority (never the equal global percent).
            if isinstance(phase_idx, int) and phase_idx > 0:
                self._feed_sds_phase_transition(phase_idx)
                self._set_sds_phase_label(phase_idx)
            if (
                phase_idx == 1
                and isinstance(files_done, int)
                and isinstance(files_total, int)
                and files_total > 0
            ):
                self._feed_sds_stage("sds_phase_1", files_done, files_total)
            self._update_sds_tiles_counter()
        files_done = payload.get("files_done")
        files_total = payload.get("files_total")
        if isinstance(files_done, int) and isinstance(files_total, int) and files_total >= 0:
            done = max(0, files_done)
            remaining = max(0, files_total - done)
            self.files_value_label.setText(str(remaining))
        tiles_done = payload.get("tiles_done")
        tiles_total = payload.get("tiles_total")
        if sds_active:
            self._update_sds_tiles_counter()
        elif (
            not self._zegrid_counter_is_authority()
            and isinstance(tiles_done, int)
            and isinstance(tiles_total, int)
            and tiles_total >= 0
        ):
            self.tiles_value_label.setText(f"{tiles_done} / {tiles_total}")
        eta_seconds = payload.get("eta_seconds")
        current_phase_idx = phase_idx if isinstance(phase_idx, int) else (self._sds_current_phase_index or 1)
        neutral_eta = self._update_sds_eta_placeholder(current_phase_idx)
        if isinstance(eta_seconds, (int, float)) and eta_seconds >= 0 and not neutral_eta:
            eta_text = format_eta_hms(eta_seconds)
            if self._zegrid_active:
                # ZM-PROGRESS-CONTRACT-R29 F3: ZeGrid shows 'estimation en cours';
                # the legacy worker eta_seconds must not overwrite it. Clear the
                # stale countdown state so it cannot reappear.
                self._last_eta_seconds_value = None
                self._last_eta_seconds_update_mono = None
            elif self._legacy_eta_active or self._sds_eta_active:
                # ZM-ETA-ALLMODES-R31: a legacy/SDS hybrid ETA authority owns the
                # display; the worker eta_seconds must not overwrite it either.
                self._last_eta_seconds_value = None
                self._last_eta_seconds_update_mono = None
            else:
                self._last_eta_seconds_value = float(eta_seconds)
                self._last_eta_seconds_update_mono = time.monotonic()
                if sds_active and not self._sds_completed:
                    self._sds_last_eta_str = eta_text
                    self._set_eta_display(eta_text)
                elif not sds_active:
                    self._set_eta_display(eta_text)

        cpu_percent = payload.get("cpu_percent")
        ram_used_mb = payload.get("ram_used_mb")
        ram_total_mb = payload.get("ram_total_mb")
        gpu_used_mb = payload.get("gpu_used_mb")
        gpu_total_mb = payload.get("gpu_total_mb")
        gpu_util_percent = payload.get("gpu_util_percent")
        parts: List[str] = []
        if isinstance(cpu_percent, (int, float)):
            parts.append(f"CPU {cpu_percent:4.1f}%")
        if isinstance(ram_used_mb, (int, float)) and isinstance(ram_total_mb, (int, float)) and ram_total_mb > 0:
            used_gib = ram_used_mb / 1024.0
            total_gib = ram_total_mb / 1024.0
            parts.append(f"RAM {used_gib:4.1f} / {total_gib:4.1f} GiB")
        if isinstance(gpu_used_mb, (int, float)) and isinstance(gpu_total_mb, (int, float)) and gpu_total_mb > 0:
            used_gib = gpu_used_mb / 1024.0
            total_gib = gpu_total_mb / 1024.0
            if isinstance(gpu_util_percent, (int, float)):
                parts.append(
                    f"GPU {float(gpu_util_percent):4.1f}% ({used_gib:4.1f} / {total_gib:4.1f} GiB)"
                )
            else:
                gpu_percent = 100.0 * (gpu_used_mb / gpu_total_mb)
                parts.append(f"GPU {gpu_percent:4.1f}% ({used_gib:4.1f} / {total_gib:4.1f} GiB)")
        if self.resource_monitor_label is not None:
            self.resource_monitor_label.setText(" | ".join(parts) if parts else "")

    def _on_worker_eta_updated(self, eta_text: str) -> None:
        if not isinstance(eta_text, str):
            return
        # ZM-PROGRESS-CONTRACT-R29 F3: while ZeGrid is active, the textual ETA
        # update must not overwrite 'estimation en cours' (and no CPU helper
        # override may be armed). Clear stale countdown state instead.
        if self._zegrid_active:
            self._cpu_eta_override_deadline = None
            self._last_eta_seconds_value = None
            self._last_eta_seconds_update_mono = None
            return
        # ZM-ETA-ALLMODES-R31: while a legacy/SDS hybrid ETA authority is active,
        # the textual ETA_UPDATE must not overwrite it either.
        if self._legacy_eta_active or self._sds_eta_active:
            self._cpu_eta_override_deadline = None
            self._last_eta_seconds_value = None
            self._last_eta_seconds_update_mono = None
            return
        # Prefer structured ETA from STATS_UPDATE when available recently.
        # This avoids regressions to phase-local textual ETA pulses.
        try:
            last_eta_sec_ts = self._last_eta_seconds_update_mono
            if last_eta_sec_ts is not None and (time.monotonic() - float(last_eta_sec_ts)) < 3.0:
                return
        except Exception:
            pass
        self._cpu_eta_override_deadline = time.monotonic() + CPU_HELPER_OVERRIDE_TTL
        text = eta_text.strip()
        if not text:
            placeholder = self._tr("qt_progress_placeholder", "—")
            self._set_eta_display(placeholder, force=True)
            return

        eta_seconds_text: float | None = None
        try:
            raw = text.strip()
            sign = -1.0 if raw.startswith("+") else 1.0
            if raw.startswith(("+", "-")):
                raw = raw[1:]
            parts = raw.split(":")
            if len(parts) == 3:
                h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
                if h >= 0 and 0 <= m < 60 and 0 <= s < 60:
                    eta_seconds_text = sign * float(h * 3600 + m * 60 + s)
        except Exception:
            eta_seconds_text = None

        # Guard against phase-local textual ETA pulses collapsing to 0 while
        # global ETA is still much larger (observed around intertile pairing).
        try:
            prev_eta = self._last_eta_seconds_value
            if (
                eta_seconds_text is not None
                and prev_eta is not None
                and float(prev_eta) >= 120.0
                and float(eta_seconds_text) <= 1.0
            ):
                return
        except Exception:
            pass

        if eta_seconds_text is not None:
            self._last_eta_seconds_value = float(eta_seconds_text)
            self._last_eta_seconds_update_mono = time.monotonic()

        current_phase = self._sds_current_phase_index or 1
        if self._update_sds_eta_placeholder(current_phase):
            return
        if self._sds_progress_active and not self._sds_completed:
            self._sds_last_eta_str = text
            self._set_eta_display(text)
            return
        self._set_eta_display(text)

    def _on_worker_chrono_control(self, action: str) -> None:
        if not isinstance(action, str):
            return
        normalized = action.strip().lower()
        if normalized == "start":
            self._run_started_monotonic = time.monotonic()
            self._last_eta_seconds_update_mono = None
            self._last_eta_seconds_value = None
            self.elapsed_value_label.setText(
                self._tr("initial_elapsed_time", "00:00:00")
            )
            if not self._elapsed_timer.isActive():
                self._elapsed_timer.start()
        elif normalized == "stop":
            self._elapsed_timer.stop()
            self._close_zegrid_activity()

    def _on_worker_raw_file_count_updated(self, current: int, total: int) -> None:
        try:
            cur = int(current)
        except Exception:
            cur = 0
        try:
            tot = int(total)
        except Exception:
            tot = 0
        if tot < 0:
            tot = 0
        if cur < 0:
            cur = 0
        if tot > 0 and cur > tot:
            cur = tot
        remaining = max(0, tot - cur)
        self.files_value_label.setText(str(remaining))
        if self._sds_progress_active:
            if self._sds_current_phase_index <= 0:
                self._sds_current_phase_index = 1
            fraction = self._compute_sds_progress_fraction(
                self._sds_current_phase_index, cur, tot
            )
            self._apply_sds_progress(fraction)
            self._update_sds_tiles_counter()

    def _on_worker_master_tile_count_updated(self, current: int, total: int) -> None:
        try:
            cur = int(current)
        except Exception:
            cur = 0
        try:
            tot = int(total)
        except Exception:
            tot = 0
        if tot < 0:
            tot = 0
        if tot > 0:
            cur = max(0, min(cur, tot))
        else:
            cur = max(0, cur)
        self.tiles_value_label.setText(f"{cur} / {tot}")

    def _on_worker_cluster_override(self, overrides: Dict[str, Any]) -> None:
        if not isinstance(overrides, dict):
            return
        self._apply_filter_overrides_to_config(overrides)

    def _on_worker_finished(self, success: bool, message: str) -> None:
        self.is_processing = False
        # REWORK-2: consume the FINAL cooperative snapshot before dropping the
        # per-run state, so a fast PROCESS_DONE cannot hide an acknowledgement.
        try:
            self._poll_zegrid_save_stop()
        except Exception:
            pass
        self._elapsed_timer.stop()
        self._close_zegrid_activity()
        # ZM-ETA-ALLMODES-R31 D.1: capture the GUI-observed wall duration BEFORE
        # clearing the run start (needed for the legacy/SDS success-only record).
        wall_duration: float | None = None
        if self._run_started_monotonic is not None:
            wall_duration = max(0.0, time.monotonic() - self._run_started_monotonic)
        self._run_started_monotonic = None
        self._last_eta_seconds_update_mono = None
        self._last_eta_seconds_value = None
        self._set_processing_state(False)
        self.stop_button.setEnabled(False)
        try:
            self.quit_save_button.setEnabled(False)
        except Exception:
            pass
        # ZM-ZEGRID-M6-QT-STOP-RESUME: this run is over. Stop polling and drop
        # the frozen per-run state; an unacknowledged save stays reported as
        # not saved (never upgraded after the fact).
        try:
            self._save_stop_timer.stop()
        except Exception:
            pass
        self._active_run_is_zegrid = False
        self._active_stop_capability = None
        self._active_zegrid_store_root = None
        self._pending_run_is_zegrid = False
        self._pending_stop_capability = None
        if self._save_stop_state == "stopping" and self._save_stop_ack_state is None:
            self._save_stop_state = "error"
        self._maybe_complete_deferred_close()

        # Distinguish clean completion from user cancellation and errors.
        is_cancel = (not success) and (
            not message
            or message == "qt_log_processing_cancelled"
            or message == "log_key_processing_cancelled"
        )

        if is_cancel:
            # Mirror Tk semantics: treat user-triggered stops as a warning-style
            # cancellation using the shared log key, reset the progress panel,
            # and avoid hard-error dialogs.
            cancel_key = "log_key_processing_cancelled"
            translated = self._translate_worker_message(cancel_key, {}, "WARN")
            self._append_log(translated, level="warning")
            # ZM-PROGRESS-CONTRACT-R29: a cancel never reaches 100%.
            if self._progress_agg is not None:
                self._progress_agg.mark_cancel()
            if self._p3_progress.active:
                self._p3_progress.mark_terminal("cancel")
                self._render_zegrid_p3_progress()
            # ZM-ETA-SERVICE-R30: a cancel produces no completed ETA.
            if self._zegrid_eta is not None:
                try:
                    self._zegrid_eta.mark_cancel()
                except Exception:
                    pass
            # ZM-ETA-ALLMODES-R31: legacy/SDS cancel -> neutral (no record, no 0).
            if self._legacy_eta is not None:
                try:
                    self._legacy_eta.mark_cancel()
                except Exception:
                    pass
            if self._sds_eta is not None:
                try:
                    self._sds_eta.mark_cancel()
                except Exception:
                    pass
            # ZM-PROGRESS-CONTRACT-R29 F3: a ZeGrid cancel must not retain a
            # deceptive active countdown; use the neutral placeholder (never
            # 00:00:00, which would imply successful completion).
            if self._structured_eta_active():
                self._set_eta_display(self._tr("initial_eta_value", "--:--:--"), force=True)
            return

        if success:
            if self._sds_progress_active:
                self._sds_completed = True
                self._apply_sds_progress(1.0)
                # ZM-ETA-ALLMODES-R31: SDS terminal success -> ETA exactly 0.
                if self._sds_eta is not None:
                    try:
                        self._sds_eta.mark_success()
                    except Exception:
                        pass
                self._set_eta_display("00:00:00", force=True)
                # ZM-ETA-ALLMODES-R31 D: success-only SDS history persistence
                # (GUI-observed; the ZeGrid worker persists its own record).
                self._persist_hybrid_history_success("sds", wall_duration)
            else:
                # ZM-PROGRESS-CONTRACT-R29: explicit terminal success is the ONLY
                # path to 100% for structured (legacy/ZeGrid) progress.
                if self._progress_agg is not None:
                    self._progress_agg.mark_success()
                    self.progress_bar.setValue(int(self._progress_agg.global_percent))
                    self._last_global_progress = float(self._progress_agg.global_percent)
                if self._p3_progress.active:
                    self._p3_progress.mark_terminal("success")
                    self._render_zegrid_p3_progress()
                # ZM-ETA-SERVICE-R30: terminal success -> ETA exactly 0.
                if self._zegrid_eta is not None:
                    try:
                        self._zegrid_eta.mark_success()
                    except Exception:
                        pass
                # ZM-ETA-ALLMODES-R31: legacy terminal success -> ETA exactly 0.
                if self._legacy_eta is not None:
                    try:
                        self._legacy_eta.mark_success()
                    except Exception:
                        pass
                    self._eta_seconds_smoothed = 0.0
                    self._set_eta_display("00:00:00", force=True)
                    # ZM-ETA-ALLMODES-R31 D: success-only legacy history persistence.
                    self._persist_hybrid_history_success("legacy", wall_duration)
                # ZM-PROGRESS-CONTRACT-R29 F3: ZeGrid terminal success resolves the
                # ETA display to 00:00:00 (never a stale countdown).
                if self._zegrid_active:
                    self._eta_seconds_smoothed = 0.0
                    self._set_eta_display("00:00:00", force=True)
            # r4: a published ZeGrid run NAMES where its products are (the
            # immutable generation directory; the output root only carries the
            # small discovery entry point).
            completion_message = self._completion_message_text()
            self._append_log(completion_message, level="success")
            if self.isVisible():
                QMessageBox.information(
                    self,
                    self._tr("qt_processing_finished_title", "Processing complete"),
                    completion_message,
                )
            # Optional post-run prompt to open the output folder, mirroring Tk.
            # r4: for a published ZeGrid run this resolves to the generation
            # directory that CONTAINS the products, never the bare output root.
            output_dir_path = self._completion_open_target()
            if (
                output_dir_path
                and output_dir_path.is_dir()
                and self.isVisible()
            ):
                output_dir = str(output_dir_path)
                title = self.localizer.get(
                    "q_open_output_folder_title",
                    "Open Output Folder?",
                )
                prompt = self.localizer.get(
                    "q_open_output_folder_msg",
                    "Do you want to open the output folder '{folder}'?",
                    folder=output_dir,
                )
                answer = QMessageBox.question(
                    self,
                    title,
                    prompt,
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if answer == QMessageBox.Yes:
                    try:
                        folder_arg = str(output_dir_path)
                        if os.name == "nt":
                            os.startfile(folder_arg)  # type: ignore[arg-type]
                        elif sys.platform == "darwin":
                            subprocess.Popen(["open", folder_arg])
                        else:
                            subprocess.Popen(["xdg-open", folder_arg])
                    except Exception as exc:
                        log_msg = self.localizer.get(
                            "log_key_error_opening_folder",
                            "Error opening output folder: {error}",
                            error=str(exc),
                        )
                        self._append_log(log_msg, level="error")
                        error_title = self.localizer.get(
                            "error_title",
                            "Error",
                        )
                        error_body = self.localizer.get(
                            "error_cannot_open_folder",
                            "Could not open output folder:\n{error}",
                            error=str(exc),
                        )
                        QMessageBox.critical(self, error_title, error_body)
            return

        # Non-success, non-cancellation path: treat as an error reported by the worker.
        message_key = message or "qt_worker_error_generic"
        translated = self._translate_worker_message(message_key, {}, "ERROR")
        self._append_log(translated, level="error")
        # ZM-PROGRESS-CONTRACT-R29: a failed run never reaches 100%.
        if self._progress_agg is not None:
            self._progress_agg.mark_fail()
        if self._p3_progress.active:
            self._p3_progress.mark_terminal("fail")
            self._render_zegrid_p3_progress()
        # ZM-ETA-SERVICE-R30: a failure produces no completed ETA.
        if self._zegrid_eta is not None:
            try:
                self._zegrid_eta.mark_fail()
            except Exception:
                pass
        # ZM-ETA-ALLMODES-R31: legacy/SDS failure -> neutral (no record, no 0).
        if self._legacy_eta is not None:
            try:
                self._legacy_eta.mark_fail()
            except Exception:
                pass
        if self._sds_eta is not None:
            try:
                self._sds_eta.mark_fail()
            except Exception:
                pass
        # ZM-PROGRESS-CONTRACT-R29 F3: a ZeGrid failure must not retain a
        # deceptive active countdown; use the neutral placeholder (never
        # 00:00:00, which would imply successful completion).
        if self._structured_eta_active():
            self._set_eta_display(self._tr("initial_eta_value", "--:--:--"), force=True)
        if self.isVisible():
            QMessageBox.warning(
                self,
                self._tr("qt_processing_stopped_title", "Processing stopped"),
                translated,
            )

    def _persist_hybrid_history_success(self, mode: str, wall_duration: float | None) -> None:
        """ZM-ETA-ALLMODES-R31 D: success-only legacy/SDS v2 history persistence.

        Closes the estimator's active timing, exports the sanitized observed
        per-stage seconds, builds a v2 mode record, and atomically appends it
        EXACTLY ONCE per successful run. Never called for ZeGrid (whose worker
        already persists). No write on cancel/fail/start-failure. History failure
        is nonfatal. If no valid observed stage was seen, nothing is appended
        (partial/empty is tolerated by the selector).
        """
        if mode not in ("legacy", "sds"):
            return
        est = self._legacy_eta if mode == "legacy" else self._sds_eta
        written_flag = "_legacy_eta_written" if mode == "legacy" else "_sds_eta_written"
        if est is None or getattr(self, written_flag):
            return
        # Write-once guard (set before any side effect; a failure is not retried).
        setattr(self, written_flag, True)
        try:
            observed = est.export_observed_stage_seconds()
        except Exception:
            return
        if not observed:
            return  # no valid observed stage -> do not append
        try:
            total_s = float(wall_duration) if wall_duration else 0.0
            if total_s <= 0.0:
                total_s = float(sum(observed.values()))
            rec = zeta.build_mode_history_record(
                mode=mode,
                total_duration_s=total_s,
                stage_seconds=observed,
                stage_totals=(
                    self._legacy_stage_totals if mode == "legacy" else self._sds_stage_totals
                ) or None,
                n_frames=self._legacy_n_frames if mode == "legacy" else None,
                master_tiles=self._legacy_master_tiles if mode == "legacy" else None,
            )
            # ZM-ETA-ALLMODES-R31 D.2: the worker's v1 append already ran before
            # this finished callback; append_mode_history RELOADS the file and
            # appends v2, preserving v1 (never a stale in-memory cache).
            zeta.append_mode_history(rec)
        except Exception:
            pass

    def _on_elapsed_timer_tick(self) -> None:
        if not self.is_processing or self._run_started_monotonic is None:
            self._elapsed_timer.stop()
            return
        now = time.monotonic()
        elapsed = max(0.0, now - self._run_started_monotonic)
        elapsed_h, remainder = divmod(int(elapsed + 0.5), 3600)
        elapsed_m, elapsed_s = divmod(remainder, 60)
        self.elapsed_value_label.setText(f"{elapsed_h:02d}:{elapsed_m:02d}:{elapsed_s:02d}")
        if self._zegrid_activity_cells:
            try:
                self._render_zegrid_activity()
            except Exception:
                pass

        # ZM-ETA-SERVICE-R30 F3: while ZeGrid is active, the ETA display is owned
        # by the hybrid ETA authority. Tick it (fresh countdown / stale hold) but
        # keep the elapsed time updating above; never let a stale legacy ETA
        # overwrite it.
        if self._zegrid_active:
            est = self._zegrid_eta
            if est is not None:
                try:
                    self._render_hybrid_eta(est.tick())
                except Exception:
                    pass
            return

        # ZM-ETA-ALLMODES-R31: legacy/SDS hybrid ETA authorities own the display
        # while active; tick them (never the stale legacy countdown).
        if self._legacy_eta_active:
            est = self._legacy_eta
            if est is not None:
                try:
                    self._render_hybrid_eta(est.tick())
                except Exception:
                    pass
            return
        if self._sds_eta_active:
            est = self._sds_eta
            if est is not None:
                try:
                    self._render_hybrid_eta(est.tick())
                except Exception:
                    pass
            return

        # Keep ETA as a visible countdown between worker updates.
        if self._is_eta_override_active():
            return
        try:
            eta0 = self._last_eta_seconds_value
            t0 = self._last_eta_seconds_update_mono
            if eta0 is None or t0 is None:
                return
            remaining_signed = float(eta0) - max(0.0, now - float(t0))
            if remaining_signed >= 0.0:
                self._set_eta_display(format_eta_hms(remaining_signed), force=True)
            else:
                self._set_eta_display(format_eta_hms(abs(remaining_signed), prefix="+"), force=True)
        except Exception:
            return

    def resizeEvent(self, event: QResizeEvent) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._redraw_phase45_overlay()

    def _format_phase_display_from_id(self, phase_id: str) -> str:
        normalized = (phase_id or "").strip()
        if not normalized:
            return self._tr("qt_progress_placeholder", "Idle")
        template = self._tr("phase_display_format", "P{num} - {name}")
        if normalized.isdigit():
            phase_num = int(normalized)
            phase_name = self._tr(f"phase_name_{phase_num}", normalized)
            return template.format(num=phase_num, name=phase_name)
        normalized_key = normalized.replace(".", "_")
        phase_name = self._tr(f"phase_name_{normalized_key}", normalized)
        return template.format(num=normalized, name=phase_name)

    def _phase_id_to_index(self, phase_id: str) -> int | None:
        normalized = (phase_id or "").strip()
        if not normalized:
            return None
        if normalized.isdigit():
            try:
                idx = int(normalized)
                return idx if idx > 0 else None
            except Exception:
                return None
        try:
            as_float = float(normalized)
            idx = int(as_float)
            return idx if idx > 0 else None
        except Exception:
            return None

    def _infer_phase_index_from_stage(self, stage: str) -> int | None:
        s = str(stage or "").strip().lower()
        if not s:
            return None
        if s.startswith("phase"):
            tail = s[5:]
            num_chars: list[str] = []
            for ch in tail:
                if ch.isdigit() or ch == ".":
                    num_chars.append(ch)
                else:
                    break
            if num_chars:
                try:
                    idx = int(float("".join(num_chars)))
                    if idx > 0:
                        return idx
                except Exception:
                    pass
        if "master_tile" in s or "phase3" in s:
            return 3
        if "calcgrid" in s or "phase4" in s:
            return 4
        if "assemble" in s or "intertile" in s or "phase5" in s:
            return 5
        return None

    def _bump_phase_label_floor(self, phase_index: int | None) -> None:
        if not isinstance(phase_index, int) or phase_index <= 0:
            return
        if phase_index > (self._phase_label_floor or 0):
            self._phase_label_floor = phase_index

    def _format_sds_phase_label(self, done: Any, total: Any) -> str:
        try:
            done_val = int(done)
        except (TypeError, ValueError):
            done_val = 0
        try:
            total_val = int(total)
        except (TypeError, ValueError):
            total_val = 0
        if total_val <= 0:
            total_for_display = max(done_val, 0)
        else:
            total_for_display = total_val
        base_text = self._tr(
            "p4_global_coadd_progress",
            "P4 - Mosaic-First global coadd progress: {done}/{total} image(s) processed.",
        )
        template = self._tr("p4_global_coadd_phase_label", base_text)
        try:
            formatted = template.format(done=done_val, total=total_for_display)
        except Exception:
            formatted = template
        if ":" in formatted:
            formatted = formatted.split(":", 1)[0]
        formatted = formatted.strip()
        if formatted:
            return formatted
        fallback_template = self._tr("phase_display_format", "P{num} - {name}")
        fallback_name = self._tr("phase_name_4", "Grid")
        return fallback_template.format(num=4, name=fallback_name)

    def _format_stage_name(self, stage: str) -> str:
        if not stage:
            return self._tr("qt_progress_placeholder", "Idle")
        key = f"qt_stage_{stage.lower()}"
        fallback = stage.replace("_", " ").strip().title()
        return self._tr(key, fallback)

    def _build_worker_invocation(
        self, *, skip_filter_ui: bool
    ) -> tuple[Tuple[Any, ...], Dict[str, Any]]:
        cfg = self.config
        self._disable_phase45_config(cfg)

        snapshot = self._serialize_config_for_save()
        worker_kwargs = snapshot.copy()

        try:
            level_val = str(worker_kwargs.get("logging_level", "INFO") or "INFO").upper()
            os.environ["ZEMOSAIC_LOG_LEVEL"] = level_val
            worker_kwargs["worker_logging_level"] = level_val
            worker_kwargs["logging_level"] = level_val
        except Exception:
            pass

        solver_settings_dict = self._build_solver_settings_dict()
        worker_kwargs["solver_settings_dict"] = solver_settings_dict
        
        if skip_filter_ui:
            worker_kwargs["skip_filter_ui"] = True
            if self._last_filter_overrides is not None or self._last_filtered_header_items is not None:
                worker_kwargs["filter_invoked"] = True
            if isinstance(self._last_filter_overrides, dict):
                worker_kwargs["filter_overrides"] = self._last_filter_overrides
            if isinstance(self._last_filtered_header_items, list):
                worker_kwargs["filtered_header_items"] = self._last_filtered_header_items
            worker_kwargs["early_filter_enabled"] = False

        # FILTER_HANDOFF boundary: what the GUI actually builds into the worker
        # invocation (the payload that crosses the process boundary next).
        build_total, build_valid = self._count_filter_handoff_wcs(worker_kwargs.get("filtered_header_items"))
        self._log_filter_handoff("worker_build_count", build_total)
        self._log_filter_handoff("worker_build_valid_wcs_count", build_valid)

        # ZM-UNIFIED-STOP-SAVE-CAPABILITY (A2/E) + ZM-P0 resume integrity: ONE
        # transport computed from the frozen capability + per-launch plan. Only
        # ZEGRID_DURABLE may carry a durable store/resume plan; every other
        # capability sends an explicit never/no-store payload so the child can
        # never independently discover or enable a store the GUI refused. The
        # run snapshot consumes the SAME method, so snapshot == transport.
        transport = self._effective_zegrid_transport()
        worker_kwargs["zegrid_stop_capability"] = transport[
            "zegrid_stop_capability"
        ]
        worker_kwargs["zegrid_durable_store_dir"] = transport[
            "zegrid_durable_store_dir"
        ]
        worker_kwargs["zegrid_resume_mode"] = transport["zegrid_resume_mode"]
        worker_kwargs["zegrid_resume_run_id"] = transport[
            "zegrid_resume_run_id"
        ]
        # ZM-550-GUI-LAUNCH-PROFILE: the per-launch Assembly profile crosses the
        # SAME boundary, so snapshot == worker_kwargs structurally.
        worker_kwargs["zegrid_photometric_strategy"] = transport[
            "zegrid_photometric_strategy"
        ]
        worker_kwargs["zegrid_relative_photometry"] = transport[
            "zegrid_relative_photometry"
        ]
        # ZM-ZEGRID-GAUGE-IMPORT-GUI: the mapping is transported ONLY when the
        # toggle is ON and both files are set; OFF sends no key at all.
        gauge_import = transport.get("zegrid_gauge_import")
        if gauge_import is not None:
            worker_kwargs["zegrid_gauge_import"] = dict(gauge_import)
            try:
                self._append_log(
                    "ZeGrid: gauge_source=imported_artifact — imported gauge "
                    f"artifact {gauge_import['gauge_path']} (origin identity "
                    f"{gauge_import['origin_run_json']})",
                    level="info",
                )
            except Exception:
                pass
        # ZM-GAUGE-SWAP-G2b: the EFFECTIVE gauge memory policy crosses the
        # boundary explicitly (SEAM_ONLY_KWARGS lesson) and is the SAME value
        # the run snapshot publishes. The engine's strict validator stays the
        # single authority; this is transport, not validation.
        worker_kwargs["zegrid_gauge_memory_policy"] = (
            self._effective_gauge_memory_policy()
        )

        return (), worker_kwargs

    def _apply_effective_zegrid_resume_to_snapshot(
        self, snapshot: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Record the EFFECTIVE per-launch transport in the snapshot.

        ``zegrid_resume_mode`` is deliberately NOT persisted in the config file
        (a stale ``auto`` must never hijack a later launch), so the saved config
        still holds the historical default. The run snapshot, however, must
        describe the run that is actually about to start, so it is written from
        the ONE transport method the worker invocation also consumes. This makes
        the invariant structural: snapshot == transport for the durable store,
        the resume mode/run id and the stop capability.
        """
        resolver = getattr(self, "_effective_zegrid_transport", None)
        transport = resolver() if callable(resolver) else None
        if transport is None:
            plan = getattr(self, "_pending_zegrid_resume", None)
            if not isinstance(plan, dict):
                return snapshot
            transport = {
                "zegrid_stop_capability": (
                    ZeMosaicQtMainWindow.STOP_CAPABILITY_ZEGRID_DURABLE
                ),
                "zegrid_durable_store_dir": plan.get("store_dir"),
                "zegrid_resume_mode": plan.get("mode"),
                "zegrid_resume_run_id": plan.get("run_id"),
                "resume": plan.get("mode"),
                "zegrid_photometric_strategy": (
                    (getattr(self, "_pending_zegrid_launch_profile", None) or {})
                    .get("zegrid_photometric_strategy", "legacy")
                ),
                "zegrid_relative_photometry": (
                    (getattr(self, "_pending_zegrid_launch_profile", None) or {})
                    .get("zegrid_relative_photometry", False)
                ),
            }
        snapshot["zegrid_stop_capability"] = transport[
            "zegrid_stop_capability"
        ]
        snapshot["zegrid_durable_store_dir"] = transport[
            "zegrid_durable_store_dir"
        ]
        snapshot["zegrid_resume_mode"] = transport["zegrid_resume_mode"]
        snapshot["zegrid_resume_run_id"] = transport[
            "zegrid_resume_run_id"
        ]
        # ZM-550-GUI-LAUNCH-PROFILE: snapshot == transport for the per-launch
        # Assembly profile too (structural parity with worker_kwargs).
        snapshot["zegrid_photometric_strategy"] = transport[
            "zegrid_photometric_strategy"
        ]
        snapshot["zegrid_relative_photometry"] = transport[
            "zegrid_relative_photometry"
        ]
        # ZM-GAUGE-SWAP-G2b: snapshot == transport for the gauge memory policy
        # too. The value is the EFFECTIVE one (platform-gated), so a snapshot
        # can never advertise a bounded-swap run this host cannot honour.
        snapshot["zegrid_gauge_memory_policy"] = (
            self._effective_gauge_memory_policy()
        )
        # The effective generic resume intent is part of the same promise. For
        # ZeGrid it is normalised to auto/off; other modes keep the historical
        # raw value (force/off semantics are theirs, not ZeGrid's).
        try:
            if self._selected_processing_mode() == "zegrid":
                snapshot["resume"] = transport["resume"]
        except AttributeError:
            pass
        return snapshot

    def _snapshot_for_run(self) -> Dict[str, Any]:
        """The run snapshot written for THIS launch (persisted config + plan).

        The saved CONFIG keeps its historical default (``zegrid_resume_mode`` is
        never persisted from a per-launch decision); the SNAPSHOT must describe
        the run that is actually about to start, so the effective per-launch
        resume transport is applied here, in ONE production call site.
        """
        snapshot = self._serialize_config_for_save()
        self._apply_effective_zegrid_resume_to_snapshot(snapshot)
        # ZM-GAUGE-SWAP-G2b: the EFFECTIVE gauge memory policy is part of the
        # snapshot of the run that is actually about to start (platform-gated,
        # engine re-validated). Written unconditionally so the early-return path
        # of the resume helper can never publish a stale persisted value.
        snapshot["zegrid_gauge_memory_policy"] = (
            self._effective_gauge_memory_policy()
        )
        gauge_import = self._gauge_import_transport()
        if gauge_import is not None:
            # Additive, only when the feature is used: a later reader of the
            # snapshot must never think the gauge was computed.
            snapshot["zegrid_gauge_import"] = dict(gauge_import)
            snapshot["gauge_source"] = "imported_artifact"
        return snapshot

    def _log_run_config_snapshot(self, snapshot: Dict[str, Any]) -> None:
        keys_of_interest = [
            "quality_crop_enabled",
            "apply_master_tile_crop",
            "master_tile_crop_percent",
            "altaz_cleanup_enabled",
            "altaz_nanize",
            "global_wcs_autocrop_enabled",
            "final_assembly_method",
            "sds_mode_default",
        ]
        summary_parts = [f"{key}={snapshot.get(key)}" for key in keys_of_interest]
        message = f"RUN CONFIG SNAPSHOT: {', '.join(summary_parts)}"
        try:
            self._append_log(message, level="info")
        except Exception:
            pass

        output_dir = snapshot.get("output_dir")
        if not output_dir:
            return
        try:
            target_dir = Path(str(output_dir)).expanduser()
        except Exception:
            return
        if not safe_path_isdir(target_dir):
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                return
        target_path = target_dir / "run_config_snapshot.json"
        try:
            with target_path.open("w", encoding="utf-8") as handle:
                json.dump(snapshot, handle, indent=2, ensure_ascii=False)
        except Exception:
            return

    def _build_solver_settings_dict(self) -> Dict[str, Any]:
        astap_exe = str(self.config.get("astap_executable_path", "") or "")
        astap_data = str(self.config.get("astap_data_directory_path", "") or "")
        search_radius = float(self.config.get("astap_default_search_radius", 3.0) or 3.0)
        astap_downsample = int(self.config.get("astap_default_downsample", 2) or 2)
        astap_sensitivity = int(self.config.get("astap_default_sensitivity", 100) or 100)
        astap_max_instances = self._resolve_astap_max_instances()
        astap_drizzled_fallback_enabled = bool(
            self.config.get("astap_drizzled_fallback_enabled", False)
        )
        solver_choice = str(self.config.get("solver_method", "ASTAP") or "ASTAP")
        api_key = str(self.config.get("astrometry_api_key", "") or "")
        zesolver_resources_path = str(
            self.config.get("zesolver_resources_path", "") or ""
        )
        zesolver_gpu_policy = str(
            self.config.get("zesolver_gpu_policy", "auto") or "auto"
        )
        zesolver_backend_policy = str(
            self.config.get("zesolver_backend_policy", "auto") or "auto"
        )
        zesolver_timeout_s = self.config.get("zesolver_timeout_s")

        if SolverSettings is None:
            return {
                "solver_choice": solver_choice,
                "api_key": api_key,
                "timeout": int(self.config.get("astrometry_timeout", 60) or 60),
                "downsample": int(self.config.get("astrometry_downsample", astap_downsample) or astap_downsample),
                "force_lum": False,
                "astap_executable_path": astap_exe,
                "astap_data_directory_path": astap_data,
                "astap_search_radius_deg": search_radius,
                "astap_downsample": astap_downsample,
                "astap_sensitivity": astap_sensitivity,
                "astap_max_instances": astap_max_instances,
                "astap_drizzled_fallback_enabled": astap_drizzled_fallback_enabled,
                "zesolver_resources_path": zesolver_resources_path,
                "zesolver_gpu_policy": zesolver_gpu_policy,
                "zesolver_backend_policy": zesolver_backend_policy,
                "zesolver_timeout_s": zesolver_timeout_s,
            }

        try:
            settings = SolverSettings.load_default()
        except Exception:
            settings = SolverSettings()

        settings.solver_choice = solver_choice or settings.solver_choice
        settings.api_key = api_key or settings.api_key
        timeout_value = self.config.get("astrometry_timeout")
        if timeout_value is not None:
            try:
                settings.timeout = int(timeout_value)
            except (TypeError, ValueError):
                pass
        downsample_value = self.config.get("astrometry_downsample")
        if downsample_value is not None:
            try:
                settings.downsample = int(downsample_value)
            except (TypeError, ValueError):
                pass
        settings.astap_executable_path = astap_exe or settings.astap_executable_path
        settings.astap_data_directory_path = astap_data or settings.astap_data_directory_path
        settings.astap_search_radius_deg = search_radius
        settings.astap_downsample = astap_downsample
        settings.astap_sensitivity = astap_sensitivity
        settings.astap_drizzled_fallback_enabled = astap_drizzled_fallback_enabled
        payload = asdict(settings)
        payload["astap_max_instances"] = astap_max_instances
        payload["zesolver_resources_path"] = zesolver_resources_path
        payload["zesolver_gpu_policy"] = zesolver_gpu_policy
        payload["zesolver_backend_policy"] = zesolver_backend_policy
        if zesolver_timeout_s is not None:
            try:
                payload["zesolver_timeout_s"] = float(zesolver_timeout_s)
            except (TypeError, ValueError):
                payload["zesolver_timeout_s"] = 300.0
        return payload

    def _on_start_clicked(self) -> None:
        self._start_processing(skip_filter_prompt=False)

    def _on_stop_clicked(self) -> None:
        if not self.is_processing:
            self._append_log(
                self._tr("qt_log_stop_ignored", "No processing is currently running."),
                level="warning",
            )
            return

        self._append_log(
            self._tr("qt_log_stop_requested", "Stop requested."),
            level="warning",
        )
        try:
            self.worker_controller.stop(graceful=False)
        except Exception as exc:  # pragma: no cover - defensive
            template = self._tr(
                "qt_log_stop_failure", "Failed to stop worker cleanly: {error}"
            )
            self._append_log(template.format(error=exc), level="error")
        self.stop_button.setEnabled(False)
        try:
            self.quit_save_button.setEnabled(False)
        except Exception:
            pass

    def _on_quit_save_clicked(self) -> None:
        if not self.is_processing:
            # A spawn may still be in flight (the worker process is created on a
            # background thread). Arm the request so the cooperative stop is
            # delivered as soon as the controller has the channel, instead of
            # pretending nothing is running or force-terminating later.
            if getattr(self, "_worker_start_pending", False):
                if not self._pending_capability_is_durable():
                    # Other modes keep the historical meaning: nothing is
                    # running yet, so there is nothing to stop-and-save.
                    self._append_log(
                        self._tr(
                            "qt_log_stop_ignored",
                            "No processing is currently running.",
                        ),
                        level="warning",
                    )
                    return
                self._save_stop_when_spawned = True
                self._append_log(
                    self._tr(
                        "qt_zegrid_stop_armed",
                        "A worker is still being spawned; Stop and Save will be "
                        "requested as soon as it is running.",
                    ),
                    level="warning",
                )
                try:
                    self.quit_save_button.setEnabled(False)
                except Exception:
                    pass
                return
            self._append_log(
                self._tr("qt_log_stop_ignored", "No processing is currently running."),
                level="warning",
            )
            return

        # ZM-ZEGRID-M6-QT-STOP-RESUME: for a FROZEN ZeGrid run this is a
        # COOPERATIVE stop at the engine's next safe boundary. The worker and
        # the queue listener stay alive until the engine acknowledges; nothing
        # is terminated and a request alone is never reported as "saved".
        if self._active_capability_is_durable():
            self._begin_zegrid_save_stop()
            return

        # Every other mode keeps the historical Quit-and-Save behaviour.
        self._append_log(
            self._tr("qt_log_quit_save_requested", "Quit and Save requested."),
            level="warning",
        )
        try:
            self.worker_controller.stop(graceful=True)
        except Exception as exc:  # pragma: no cover - defensive
            template = self._tr(
                "qt_log_stop_failure", "Failed to stop worker cleanly: {error}"
            )
            self._append_log(template.format(error=exc), level="error")
        self.stop_button.setEnabled(False)
        try:
            self.quit_save_button.setEnabled(False)
        except Exception:
            pass

    def _begin_zegrid_save_stop(self) -> None:
        """Request a cooperative ZeGrid stop; keep the UI responsive."""
        if (
            self._save_stop_state in ("stopping", "acknowledged")
            or self._save_stop_ack_state is not None
        ):
            self._append_log(
                self._tr(
                    "qt_zegrid_stop_already_pending",
                    "Stop and Save is already pending; waiting for the engine's "
                    "safe boundary.",
                ),
                level="info",
            )
            self._save_stop_timer.start()
            return
        result = self.worker_controller.request_cooperative_stop(
            "GUI Stop and Save Progress"
        )
        if result == "unavailable":
            # Never guess and never silently terminate: report the truth.
            if self._worker_start_pending or self._save_stop_when_spawned:
                # The save-and-close intent is LATCHED: the request is applied
                # once when the controller/channel is ready. Do not drop it.
                self._save_stop_when_spawned = True
                self._append_log(
                    self._tr(
                        "qt_zegrid_stop_armed",
                        "A worker is still being spawned; Stop and Save will be "
                        "requested as soon as it is running.",
                    ),
                    level="warning",
                )
                return
            self._close_after_safe_stop = False
            self._append_log(
                self._tr(
                    "qt_zegrid_stop_unavailable",
                    "Stop and Save is unavailable for this worker (no cooperative "
                    "channel). Nothing was stopped or saved; use Stop to force "
                    "termination.",
                ),
                level="error",
            )
            return
        self._save_stop_state = "stopping"
        self._save_stop_ack_state = None
        # The ordinary Stop (force) button stays USABLE: it is the explicit
        # human escape hatch while a cooperative save waits for a boundary.
        try:
            self.quit_save_button.setEnabled(False)
        except Exception:
            pass
        self._append_log(
            self._tr(
                "qt_zegrid_stop_requested",
                "ZeGrid stop requested. The worker keeps running until the "
                "engine reaches a safe boundary and acknowledges (no forced "
                "termination).",
            ),
            level="warning",
        )
        self._save_stop_timer.start()

    def _poll_zegrid_save_stop(self) -> None:
        if (
            not self.is_processing
            and not self._close_after_safe_stop
            and self._save_stop_state != "stopping"
        ):
            self._save_stop_timer.stop()
            return
        snap = self.worker_controller.cooperative_stop_snapshot()
        if snap is None:
            self._save_stop_timer.stop()
            return
        if snap.get("acknowledged") and self._save_stop_ack_state is None:
            ack_state = str(snap.get("ack_state") or "")
            self._save_stop_ack_state = ack_state
            detail = snap.get("ack_detail") or ""
            if ack_state == "STOPPED_RESUMABLE":
                self._save_stop_state = "resumable"
                self._append_log(
                    self._tr(
                        "qt_zegrid_stop_saved",
                        "ZeGrid stopped at a safe boundary: completed cells are "
                        "committed and resumable. {detail}",
                    ).format(detail=detail),
                    level="success",
                )
            elif ack_state == "STOPPED_IN_MEMORY":
                self._save_stop_state = "not_resumable"
                self._append_log(
                    self._tr(
                        "qt_zegrid_stop_in_memory",
                        "ZeGrid stopped at a safe boundary, but NOT resumable "
                        "(no durable checkpoint store was active). {detail}",
                    ).format(detail=detail),
                    level="warning",
                )
            else:
                self._save_stop_state = "error"
                self._append_log(
                    self._tr(
                        "qt_zegrid_stop_unknown_ack",
                        "ZeGrid acknowledged an unknown stop state {state!r}; "
                        "treat this run as not saved. {detail}",
                    ).format(state=ack_state, detail=detail),
                    level="error",
                )
        if not self.worker_controller.is_running():
            self._save_stop_timer.stop()
            if self._save_stop_ack_state is None and self.is_processing:
                self._save_stop_state = "error"
                self._append_log(
                    self._tr(
                        "qt_zegrid_stop_exit_without_ack",
                        "The worker exited without a cooperative stop "
                        "acknowledgement. This run is NOT saved; check the log "
                        "and the checkpoint store before resuming.",
                    ),
                    level="error",
                )
            self._maybe_complete_deferred_close()

    def closeEvent(self, event: QCloseEvent) -> None:  # type: ignore[override]
        """Close without blocking the GUI thread on a ZeGrid cooperative save.

        * ZeGrid run/pending spawn: ask for an explicit choice once (Stop and
          Save then close / Force stop / Cancel). Saving DEFERS the close
          (event ignored) until the engine acknowledged AND the worker exited;
          the event loop and queue listener stay alive. No automatic kill.
        * Classic/SDS/existing-master (and a pending legacy spawn): the
          historical SIGTERM/graceful path is preserved exactly.
        """
        if self._closing:
            # A real, fully accepted close is already in progress.
            super().closeEvent(event)
            return

        zegrid_run = bool(
            self._active_capability_is_durable()
            or self._pending_capability_is_durable()
        )
        busy = bool(self.is_processing or self._worker_start_pending)
        if busy and zegrid_run:
            if not self._close_after_safe_stop:
                choice = self._ask_zegrid_close_choice()
                if choice == "cancel":
                    self._append_log(
                        self._tr(
                            "qt_zegrid_close_cancelled",
                            "Close cancelled; the ZeGrid run continues.",
                        ),
                        level="info",
                    )
                    event.ignore()
                    return
                if choice == "force":
                    self._append_log(
                        self._tr(
                            "qt_zegrid_close_force",
                            "Closing: the worker is force-stopped now; this run "
                            "is NOT reported as saved.",
                        ),
                        level="warning",
                    )
                    try:
                        self.worker_controller.stop(graceful=False)
                    except Exception:
                        pass
                    self._discard_pending_worker_start()
                else:
                    self._close_after_safe_stop = True
                    self._append_log(
                        self._tr(
                            "qt_zegrid_close_while_saving",
                            "Close deferred until the engine acknowledges a safe "
                            "stop and the worker exits. The window stays "
                            "responsive; use Stop to force termination.",
                        ),
                        level="warning",
                    )
                    if self._worker_start_pending or not self.worker_controller.is_running():
                        # REWORK-2: the channel/controller may not be ready yet.
                        # LATCH the request; it is delivered exactly once when
                        # the spawn attaches (or cleaned up if the spawn fails).
                        self._save_stop_when_spawned = True
                        self._append_log(
                            self._tr(
                                "qt_zegrid_stop_armed",
                                "A worker is still being spawned; Stop and Save "
                                "will be requested as soon as it is running.",
                            ),
                            level="warning",
                        )
                        self._save_stop_timer.start()
                    elif self._save_stop_state not in (
                        "stopping",
                        "resumable",
                        "not_resumable",
                        "error",
                    ):
                        self._begin_zegrid_save_stop()
                    else:
                        self._save_stop_timer.start()
                    event.ignore()
                    return
            else:
                # Already deferred: keep ignoring until ack AND exit.
                self._maybe_complete_deferred_close()
                event.ignore()
                return
        elif busy:
            # Classic/SDS/existing-master (or a pending legacy spawn): unchanged.
            try:
                self.worker_controller.stop(graceful=True)
            except Exception:
                pass
            self._discard_pending_worker_start()

        # Mark closing before any async decision completes so a pending spawn can
        # never finalize/attach after the window has started shutting down.
        self._closing = True
        self._close_after_safe_stop = False
        self._save_stop_when_spawned = False
        self._record_splitter_states()
        self._record_window_geometry()
        self._collect_config_from_widgets()
        self._apply_astap_concurrency_setting()
        self._save_config()

        # Explicitly clean up GPU resources before the application fully closes.
        # This prevents CUDA errors during interpreter shutdown.
        if CUPY_AVAILABLE and "cupy" in sys.modules:
            print("[ZeMosaicQt] Cleaning up GPU resources on exit...")
            try:
                import cupy
                cupy.get_default_memory_pool().free_all_blocks()
                print("[ZeMosaicQt] GPU resources cleaned up successfully.")
            except Exception as e:
                print(f"[ZeMosaicQt] Error during GPU cleanup: {e}")

        # Safely shut down matplotlib to prevent draw_idle calls on deleted canvases
        try:
            import matplotlib.pyplot as plt
            plt.close("all")
        except Exception:
            pass

        super().closeEvent(event)

    def _ask_zegrid_launch_dialog(
        self, *, offer_filter: bool
    ) -> tuple[str, str] | None:
        """Unified, beginner-friendly ZeGrid launch-options dialog.

        Replaces the old Yes/No filter popup for a ZeGrid start. The 4-option
        Assembly-profile combo ALWAYS opens on index 0 ("standard") and is a
        per-launch choice (never persisted). Returns ``(action, profile_token)``
        on accept (``action`` is "filter" or "start"), or ``None`` on cancel.
        """
        dialog = QDialog(self)
        dialog.setModal(True)
        dialog.setWindowTitle(
            self._tr("qt_zegrid_launch_title", "ZeGrid launch options")
        )

        layout = QVBoxLayout(dialog)

        intro = QLabel(
            self._tr(
                "qt_zegrid_launch_intro",
                "Choose the assembly profile matching your images:",
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        combo = QComboBox()
        combo.setObjectName("zegridLaunchProfileCombo")
        combo.setEditable(False)
        combo.setInsertPolicy(QComboBox.NoInsert)
        for profile in _ZEGRID_LAUNCH_PROFILES:
            combo.addItem(
                self._tr(profile["label_key"], profile["label_fallback"]),
                profile["token"],
            )
        # ALWAYS reset to "standard" on every open (never sticky).
        combo.setCurrentIndex(0)
        layout.addWidget(combo)

        desc = QLabel()
        desc.setObjectName("zegridLaunchProfileDescription")
        desc.setWordWrap(True)

        def _refresh_description() -> None:
            idx = combo.currentIndex()
            if 0 <= idx < len(_ZEGRID_LAUNCH_PROFILES):
                profile = _ZEGRID_LAUNCH_PROFILES[idx]
                desc.setText(
                    self._tr(profile["desc_key"], profile["desc_fallback"])
                )
            else:
                desc.setText("")

        combo.currentIndexChanged.connect(  # type: ignore[attr-defined]
            lambda _index: _refresh_description()
        )
        _refresh_description()
        layout.addWidget(desc)

        buttons = QHBoxLayout()
        if offer_filter:
            filter_button = QPushButton(
                self._tr("qt_zegrid_launch_open_filter", "Open filter first…")
            )
            filter_button.setObjectName("zegridLaunchFilterButton")
            start_button = QPushButton(
                self._tr("qt_zegrid_launch_start_direct", "Start directly")
            )
            start_button.setObjectName("zegridLaunchStartButton")
            start_button.setDefault(True)
        else:
            filter_button = None
            start_button = QPushButton(
                self._tr("qt_zegrid_launch_start_now", "Start")
            )
            start_button.setObjectName("zegridLaunchStartButton")
            start_button.setDefault(True)
        cancel_button = QPushButton(self._tr("filter_cancel", "Cancel"))
        cancel_button.setObjectName("zegridLaunchCancelButton")

        result: dict[str, Any] = {"action": None}

        if filter_button is not None:
            filter_button.clicked.connect(
                lambda: (result.__setitem__("action", "filter"), dialog.accept())
            )
        start_button.clicked.connect(
            lambda: (result.__setitem__("action", "start"), dialog.accept())
        )
        cancel_button.clicked.connect(dialog.reject)

        buttons.addStretch(1)
        if filter_button is not None:
            buttons.addWidget(filter_button)
        buttons.addWidget(start_button)
        buttons.addWidget(cancel_button)
        layout.addLayout(buttons)

        if dialog.exec() != QDialog.Accepted:
            return None
        action = result.get("action")
        if action not in ("filter", "start"):
            return None
        token = combo.itemData(combo.currentIndex())
        if not isinstance(token, str):
            token = _ZEGRID_LAUNCH_PROFILES[0]["token"]
        return (action, token)

    def _zegrid_launch_profile_payload(self, token: str | None) -> dict[str, Any]:
        """Map an Assembly-profile token to the frozen transport pair."""
        for profile in _ZEGRID_LAUNCH_PROFILES:
            if profile["token"] == token:
                return {
                    "zegrid_photometric_strategy": profile["strategy"],
                    "zegrid_relative_photometry": profile["relative_photometry"],
                }
        return {
            "zegrid_photometric_strategy": "legacy",
            "zegrid_relative_photometry": False,
        }

    def _restore_frozen_zegrid_launch_profile(
        self, discovery_root: str | None, run_id: str | None
    ) -> None:
        """Restore the frozen Assembly profile of a resumed checkpoint.

        Best-effort READ-ONLY read of ``<discovery_root>/<run_id>/run.json``;
        the store is never mutated. On any absence/parse error it falls back to
        Standard (legacy / False).
        """
        frozen_strategy: Any = "legacy"
        frozen_relphot: Any = False
        try:
            run_json_path = Path(discovery_root) / str(run_id) / "run.json"
            if run_json_path.is_file():
                data = json.loads(run_json_path.read_text(encoding="utf-8"))
                params = (
                    ((data.get("science_contract") or {}).get("science") or {})
                    .get("params")
                    or {}
                )
                frozen_strategy = (
                    params.get("photometric_strategy")
                    or (params.get("photometric_plan") or {}).get("strategy")
                    or "legacy"
                )
                frozen_relphot = bool(params.get("relative_photometry"))
        except Exception:
            frozen_strategy = "legacy"
            frozen_relphot = False
        # A blank or non-string strategy (e.g. a stray dict/int in the frozen
        # run.json) falls back to Standard cleanly instead of leaking a bad value.
        if not isinstance(frozen_strategy, str) or not frozen_strategy.strip():
            frozen_strategy = "legacy"
        self._pending_zegrid_launch_profile = {
            "zegrid_photometric_strategy": str(frozen_strategy),
            "zegrid_relative_photometry": bool(frozen_relphot),
        }

    def _ask_zegrid_close_choice(self) -> str:
        """Explicit close choice for a ZeGrid run. Never auto-selects force."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle(
            self._tr("qt_zegrid_close_title", "ZeGrid is still running")
        )
        box.setText(
            self._tr(
                "qt_zegrid_close_message",
                "Stop at a safe boundary and save committed cells, then close? "
                "The window stays open until the engine acknowledges and the "
                "worker exits. You can also force-stop (the run is then not "
                "saved) or cancel.",
            )
        )
        save_button = box.addButton(
            self._tr("qt_zegrid_close_save_action", "Stop and Save, then close"),
            QMessageBox.AcceptRole,
        )
        force_button = box.addButton(
            self._tr("qt_zegrid_close_force_action", "Force stop and close"),
            QMessageBox.DestructiveRole,
        )
        cancel_button = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(cancel_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is save_button:
            return "save"
        if clicked is force_button:
            return "force"
        return "cancel"

    def _maybe_complete_deferred_close(self) -> None:
        """Finish a deferred close only after ack AND worker exit."""
        if not self._close_after_safe_stop:
            return
        if self.worker_controller.is_running():
            return
        # Ack-before-exit already waited; an exit without ack stays honestly
        # recorded as NOT saved by the poll/finish handlers.
        QTimer.singleShot(0, self._complete_deferred_close)

    def _complete_deferred_close(self) -> None:
        if not self._close_after_safe_stop:
            return
        if self.worker_controller.is_running():
            return
        self._close_after_safe_stop = False
        self.close()

    # ------------------------------------------------------------------
    # Filter integration helpers
    # ------------------------------------------------------------------
    def _start_processing(
        self,
        *,
        skip_filter_prompt: bool,
        predecided_skip_filter_ui: bool | None = None,
    ) -> None:
        if self._closing:
            return
        if self.is_processing:
            QMessageBox.warning(
                self,
                self._tr("qt_warning_already_running_title", "Processing in progress"),
                self._tr(
                    "qt_warning_already_running_message",
                    "A processing run is already active.",
                ),
            )
            return

        if run_hierarchical_mosaic_process is None:
            QMessageBox.critical(
                self,
                self._tr("qt_error_worker_missing_title", "Worker unavailable"),
                self._tr(
                    "qt_error_worker_missing_message",
                    "The processing backend is not available. Ensure zemosaic_worker is installed.",
                ),
            )
            return

        self._collect_config_from_widgets()
        # ZM-550-GUI-LAUNCH-PROFILE: every launch resets to Standard and forgets
        # any previous per-launch profile; the profile prompt is shown at most
        # once per launch.
        self._pending_zegrid_launch_profile = {
            "zegrid_photometric_strategy": "legacy",
            "zegrid_relative_photometry": False,
        }
        _zegrid_profile_prompted = False
        # One warning per start attempt; the dialog is shown only when the
        # effective mode actually needs the ZeGrid halo.
        self._zegrid_halo_start_warning_logged = False
        self._zegrid_scheduler_start_warning_logged = False
        if not self._validate_zegrid_halo_for_start():
            return
        if not self._validate_zegrid_scheduler_for_start():
            return
        if not self._validate_zegrid_policy_for_start():
            return
        use_existing_master_tiles = self._existing_master_tiles_enabled()

        skip_filter_ui_for_run = bool(predecided_skip_filter_ui) if predecided_skip_filter_ui is not None else False

        if use_existing_master_tiles:
            skip_filter_ui_for_run = True
            self._clear_filter_results()
        elif not skip_filter_prompt and predecided_skip_filter_ui is None:
            if self._selected_processing_mode() == "zegrid":
                # ZM-550-GUI-LAUNCH-PROFILE: replace the old Yes/No filter popup
                # with the unified launch-options dialog for a ZeGrid start.
                launch_choice = self._ask_zegrid_launch_dialog(offer_filter=True)
                if launch_choice is None:
                    return
                action, profile_token = launch_choice
                self._pending_zegrid_launch_profile = (
                    self._zegrid_launch_profile_payload(profile_token)
                )
                _zegrid_profile_prompted = True
                if action == "start":
                    skip_filter_ui_for_run = True
                    self._clear_filter_results()
                else:  # "filter"
                    filter_result = self._launch_filter_dialog()
                    if filter_result is True:
                        skip_filter_ui_for_run = True
                        self._collect_config_from_widgets()
                    elif filter_result is False:
                        return
                    else:
                        skip_filter_ui_for_run = True
            else:
                answer = QMessageBox.question(
                    self,
                    self._tr("qt_filter_prompt_title", "Filter range and set clustering?"),
                    self._tr(
                        "qt_filter_prompt_message",
                        "Do you want to open the filter window to adjust the range and clustering before processing?",
                    ),
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if answer == QMessageBox.No:
                    skip_filter_ui_for_run = True
                    self._clear_filter_results()
                else:
                    filter_result = self._launch_filter_dialog()
                    if filter_result is True:
                        skip_filter_ui_for_run = True
                        self._collect_config_from_widgets()
                    elif filter_result is False:
                        return
                    else:
                        skip_filter_ui_for_run = True

        # The Filter or a mode override can change the effective mode after
        # the first preflight. Revalidate unconditionally at the last point
        # before snapshot/save/spawn.
        if not self._validate_zegrid_halo_for_start():
            return
        if not self._validate_zegrid_scheduler_for_start():
            return
        if not self._validate_zegrid_policy_for_start():
            return

        # ZM-UNIFIED-STOP-SAVE-CAPABILITY (A + A3): resolve the ONE stop
        # capability of THIS launch now, after the effective mode/scheduler were
        # validated and BEFORE the resume preflight/spawn, then freeze it with
        # the run. ``_pending_run_is_zegrid`` keeps its historic name but now
        # means "the frozen capability is ZEGRID_DURABLE".
        # ZM-P0-RESUME-INTEGRITY: a user-visible generic resume request must be
        # honoured or refused BEFORE any spawn -- never silently downgraded.
        if not self._validate_zegrid_resume_intent_for_start():
            return
        stop_capability = self._resolve_stop_capability()
        self._pending_stop_capability = stop_capability
        self._pending_run_is_zegrid = (
            stop_capability == self.STOP_CAPABILITY_ZEGRID_DURABLE
        )
        self._log_stop_capability(stop_capability)

        if stop_capability == self.STOP_CAPABILITY_ZEGRID_DURABLE:
            # ZM-ZEGRID-M6-QT-STOP-RESUME: discover recognized unfinished durable
            # candidates in the chosen output/store and require an EXPLICIT
            # Resume / Start new / Cancel decision before any worker is spawned.
            # This runs ONLY for the durable capability.
            if not self._prepare_zegrid_resume_for_start():
                return
        else:
            # B: no .zegrid-durable inspection/creation/mutation and no ZeGrid
            # resume prompt outside the durable capability. Strip any stale
            # per-launch durable plan so nothing durable is transported (A2).
            self._pending_zegrid_resume = {
                "mode": "never",
                "run_id": None,
                "store_dir": None,
            }

        # ZM-550-GUI-LAUNCH-PROFILE: resolve the per-launch Assembly profile
        # AFTER the durable resume check (a resume restores its frozen profile
        # inside ``_prepare_zegrid_resume_for_start``), and only for a ZeGrid
        # launch that did NOT already go through the offer_filter=True dialog
        # and is not resuming a specific checkpoint (e.g. started via the Filter
        # button or by enabling ZeGrid inside ``zemosaic_filter_gui_qt``).
        if self._selected_processing_mode() != "zegrid":
            self._pending_zegrid_launch_profile = {
                "zegrid_photometric_strategy": "legacy",
                "zegrid_relative_photometry": False,
            }
        elif (
            not (self._pending_zegrid_resume or {}).get("run_id")
            and not _zegrid_profile_prompted
            and not use_existing_master_tiles
        ):
            launch_choice = self._ask_zegrid_launch_dialog(offer_filter=False)
            if launch_choice is None:
                return
            self._pending_zegrid_launch_profile = (
                self._zegrid_launch_profile_payload(launch_choice[1])
            )

        # ZM-ZEGRID-ACTIVE-RESUME-PARITY: the snapshot must agree with the
        # engine. The per-launch resume decision is not persisted in the config
        # file, so it is applied to the SNAPSHOT (effective value) only.
        run_snapshot = self._snapshot_for_run()
        self._log_run_config_snapshot(run_snapshot)
        self._save_config()

        try:
            worker_args, worker_kwargs = self._build_worker_invocation(skip_filter_ui=skip_filter_ui_for_run)
        except ValueError as exc:
            QMessageBox.warning(self, self._tr("qt_error_invalid_config_title", "Invalid configuration"), str(exc))
            return
        except Exception as exc:  # pragma: no cover - unexpected preparation failure
            message = self._tr("qt_error_prepare_worker", "Unable to prepare worker arguments.")
            self._append_log(f"{message} {exc}", level="error")
            QMessageBox.critical(self, self._tr("qt_error_prepare_worker_title", "Worker preparation failed"), str(exc))
            return

        self._eta_calc = ETACalculator(total_items=100)
        self._eta_seconds_smoothed = None
        self._cpu_eta_override_deadline = None

        # The capability was frozen before the preflight/spawn above; the flags
        # below only reset the honest stop/save state of the new run.
        self._save_stop_state = "idle"
        self._save_stop_ack_state = None

        self._begin_async_worker_start(worker_args, worker_kwargs)

    def _begin_async_worker_start(
        self,
        worker_args: Sequence[Any],
        worker_kwargs: Dict[str, Any],
    ) -> None:
        if self._closing:
            return
        if self._worker_start_thread is not None:
            return
        self._worker_start_pending = True
        self._worker_start_result = None
        self.start_button.setEnabled(False)
        self.filter_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self._append_log(
            self._tr("qt_log_start_worker_pending", "Spawning worker process…"),
            level="info",
        )

        def _runner() -> None:
            try:
                spawn_result = self.worker_controller.spawn_worker_process(worker_args, worker_kwargs)
            except Exception as exc:  # pragma: no cover - start failures are rare
                if self._closing:
                    self._worker_start_result = (False, None)
                    self._worker_start_pending = False
                    return
                self._worker_start_result = (False, str(exc))
            else:
                if spawn_result is None:
                    if self._closing:
                        self._worker_start_result = (False, None)
                        self._worker_start_pending = False
                        return
                    self._worker_start_result = (False, None)
                else:
                    if self._closing:
                        queue_obj, process = spawn_result
                        self._discard_spawned_worker(queue_obj, process)
                        self._worker_start_result = (False, None)
                        self._worker_start_pending = False
                        return
                    self._worker_start_result = (True, spawn_result)

        thread = threading.Thread(target=_runner, daemon=True)
        self._worker_start_thread = thread
        thread.start()
        QTimer.singleShot(50, self._poll_worker_start_result)

    def _poll_worker_start_result(self) -> None:
        thread = self._worker_start_thread
        if thread is None:
            return
        if thread.is_alive():
            QTimer.singleShot(100, self._poll_worker_start_result)
            return
        self._worker_start_thread = None
        self._worker_start_pending = False
        result = self._worker_start_result or (False, self._tr("qt_error_start_worker_generic", "Failed to start worker process."))
        self._worker_start_result = None
        started, payload = result
        if self._closing:
            # Shutdown began while the spawn was pending.  Never finalize/attach,
            # never re-enable buttons or show startup-failure UI.  If a process
            # was returned, terminate and clean it up immediately.
            if started:
                queue_obj, process = payload  # type: ignore[misc]
                self._discard_spawned_worker(queue_obj, process)
            return
        if started:
            queue_obj, process = payload  # type: ignore[misc]
            try:
                self.worker_controller.finalize_spawn(queue_obj, process)
            except Exception as exc:
                self._handle_worker_start_failure(str(exc))
                return
            self._finalize_successful_worker_start()
        else:
            error_message = payload
            self._handle_worker_start_failure(error_message if isinstance(error_message, str) else None)

    def _discard_spawned_worker(self, queue_obj: Any, process: Any) -> None:
        """Terminate and clean up a worker process spawned during shutdown."""
        if process is not None:
            try:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=0.5)
            except Exception:
                pass
            try:
                close_proc = getattr(process, "close", None)
                if callable(close_proc):
                    close_proc()
            except Exception:
                pass
        if queue_obj is not None:
            try:
                queue_obj.close()
            except Exception:
                pass

    def _discard_pending_worker_start(self) -> None:
        """Best-effort cleanup for a worker spawn that completed during shutdown.

        The background spawn thread may finish between the moment closing starts
        and the next Qt timer poll.  Closing the window can also stop the event
        loop before that poll runs, so cleanup cannot rely on
        ``_poll_worker_start_result`` alone.
        """
        result = self._worker_start_result
        if result is not None:
            self._worker_start_result = None
            try:
                started, payload = result
            except Exception:
                started, payload = False, None
            if started:
                try:
                    queue_obj, process = payload  # type: ignore[misc]
                    self._discard_spawned_worker(queue_obj, process)
                except Exception:
                    pass
        thread = self._worker_start_thread
        if thread is not None:
            try:
                if not thread.is_alive():
                    self._worker_start_thread = None
            except Exception:
                self._worker_start_thread = None
        if self._worker_start_thread is None:
            self._worker_start_pending = False

    def _finalize_successful_worker_start(self) -> None:
        if self._closing:
            return
        self.is_processing = True
        # A3: freeze the capability resolved BEFORE the spawn. Later widget or
        # config edits can never reroute this run's stop.
        self._active_stop_capability = self._pending_stop_capability
        self._active_run_is_zegrid = bool(self._pending_run_is_zegrid)
        plan = self._pending_zegrid_resume or {}
        self._active_zegrid_store_root = (
            plan.get("store_dir") if self._active_run_is_zegrid else None
        )
        self._run_started_monotonic = time.monotonic()
        self._elapsed_timer.start()
        self._set_processing_state(True)
        self._bind_progress_cycle(
            self.worker_controller.active_listener_cycle,
            run_id=(
                plan.get("run_id")
                if self._active_run_is_zegrid else None
            ),
        )
        if getattr(self, "_save_stop_when_spawned", False):
            self._save_stop_when_spawned = False
            self._begin_zegrid_save_stop()
        if self._active_run_is_zegrid:
            # A cooperative stop request made during a pending spawn is already
            # visible in the shared channel; keep the honest state.
            snap = self.worker_controller.cooperative_stop_snapshot()
            if snap and snap.get("requested"):
                self._save_stop_state = "stopping"
                try:
                    self.quit_save_button.setEnabled(False)
                except Exception:
                    pass
                self._save_stop_timer.start()
        self._append_log(
            self._tr("qt_log_processing_started", "Processing started."),
            level="info",
        )

    def _handle_worker_start_failure(self, error_message: str | None) -> None:
        if self._closing:
            return
        # REWORK-2: a failed spawn must not leave a latched save/close intent.
        was_deferred_close = bool(self._close_after_safe_stop)
        self._save_stop_when_spawned = False
        self._close_after_safe_stop = False
        if was_deferred_close:
            # Nothing is running; the user's close intent is now safe to apply.
            QTimer.singleShot(0, self.close)
        self.start_button.setEnabled(True)
        self.filter_button.setEnabled(not self._existing_master_tiles_enabled())
        self.stop_button.setEnabled(False)
        self._pending_run_is_zegrid = False
        self._pending_zegrid_resume = None
        self._save_stop_when_spawned = False
        self._eta_calc = None
        self._eta_seconds_smoothed = None
        self._cpu_eta_override_deadline = None
        if error_message:
            log_template = self._tr(
                "qt_log_start_worker_failure", "Failed to start worker: {error}"
            )
            self._append_log(log_template.format(error=error_message), level="error")
            message_template = self._tr(
                "qt_error_start_worker_generic", "Failed to start worker process."
            )
            QMessageBox.critical(
                self,
                self._tr("qt_error_start_worker_title", "Unable to start worker"),
                f"{message_template}\n{error_message}",
            )
        else:
            self._append_log(
                self._tr(
                    "qt_log_worker_running", "Worker is already running."
                ),
                level="warning",
            )

    def _on_filter_clicked(self) -> None:
        if self.is_processing:
            QMessageBox.warning(
                self,
                self._tr("qt_warning_already_running_title", "Processing in progress"),
                self._tr(
                    "qt_warning_already_running_message",
                    "A processing run is already active.",
                ),
            )
            return

        self._collect_config_from_widgets()
        result = self._launch_filter_dialog()
        if result is True:
            self._collect_config_from_widgets()
            self._start_processing(skip_filter_prompt=True, predecided_skip_filter_ui=True)

    def _launch_analysis_backend(self) -> None:
        """
        Launch the selected analysis backend in a separate process (non-blocking).

        - If backend == "zeanalyser": launch the *installed* ZeAnalyser through
          the current environment's entry-point script, falling back to
          ``python -m zeanalyser`` (public launch contract; no checkout CWD).
        - If backend == "beforehand": for now, only show an informational message.
        - If no backend: show an informative message (including any ZeAnalyser
          discovery diagnostic) and return gracefully.
        """
        backend = getattr(self, "analysis_backend", "none")
        root = getattr(self, "analysis_backend_root", None)

        if backend == "zeanalyser":
            self._launch_installed_zeanalyser()
            return

        if backend == "beforehand":
            if root is None:
                QMessageBox.information(
                    self,
                    "Analysis",
                    "No analysis backend is available near this ZeMosaic installation.",
                )
            else:
                # For now, we do not auto-launch Beforehand, just inform the user.
                QMessageBox.information(
                    self,
                    "Beforehand detected",
                    f"A 'beforehand' analysis workflow was detected here:\n\n{root}\n\n"
                    "Automatic launch is not wired yet. "
                    "You can still run your Beforehand tools manually from this folder.",
                )
            return

        if backend == "none":
            diagnostic = getattr(self, "analysis_backend_diagnostic", None)
            if diagnostic:
                QMessageBox.information(
                    self,
                    "Analysis",
                    "ZeAnalyser is installed but cannot be used:\n\n" + str(diagnostic),
                )
            else:
                QMessageBox.information(
                    self,
                    "Analysis",
                    "No analysis backend is available near this ZeMosaic installation.",
                )
            return

        QMessageBox.warning(
            self,
            "Analysis",
            f"Unknown analysis backend: {backend}",
        )

    def _launch_installed_zeanalyser(self) -> None:
        """Launch the installed ZeAnalyser GUI in the current Python environment.

        The command is resolved by :func:`_resolve_zeanalyser_launch_command`
        (installed entry-point script first, ``python -m zeanalyser``
        fallback).  No checkout working directory is passed: the installed
        ZeAnalyser must not depend on the launch CWD.  The launch is
        non-blocking so ZeMosaic stays responsive, and a launch failure is
        reported through a critical dialog without affecting ZeMosaic itself
        (failure stays local to the analysis integration).
        """
        cmd = _resolve_zeanalyser_launch_command()

        # Optional: log the command for debugging purposes
        try:
            self._append_log(f"[INFO] [Analysis] Launching ZeAnalyser: {' '.join(cmd)}")
        except Exception:
            # Never fail just because logging failed
            pass

        try:
            # Non-blocking launch; ZeMosaic stays responsive.
            subprocess.Popen(
                cmd,
                close_fds=False,  # portable, safe default
                shell=False,      # avoid shell injection issues
                creationflags=0,  # let OS decide; we keep it simple/portable
            )
        except Exception as exc:  # pragma: no cover - defensive
            QMessageBox.critical(
                self,
                "Analysis launch failed",
                "Failed to launch ZeAnalyser.\n\n"
                f"Command: {' '.join(cmd)}\n"
                f"Error: {exc}",
            )

    def _on_analysis_clicked(self) -> None:
        """Slot called when the 'Analyse' button is clicked."""
        self._launch_analysis_backend()

    def _launch_filter_dialog(self) -> bool | None:
        input_dir_raw = self.config.get("input_dir", "") or ""
        input_dir_path = _expand_to_path(str(input_dir_raw).strip())
        if not (input_dir_path and input_dir_path.is_dir()):
            QMessageBox.warning(
                self,
                self._tr("qt_error_invalid_input_dir", "Please select a valid input folder before filtering."),
                self._tr("qt_error_invalid_input_dir", "Please select a valid input folder before filtering."),
            )
            return None

        if not self._input_dir_contains_fits(input_dir_path):
            QMessageBox.warning(
                self,
                self._tr("qt_error_no_fits", "No FITS files found in the selected input folder."),
                self._tr("qt_error_no_fits", "No FITS files found in the selected input folder."),
            )
            return None

        import_error: Exception | None = None
        try:
            from .zemosaic_filter_gui_qt import launch_filter_interface_qt
        except Exception as exc:
            import_error = exc
            try:
                from .zemosaic_filter_gui_qt import launch_filter_interface_qt  # type: ignore[import-not-found]
            except Exception as nested_exc:
                import_error = nested_exc
        if import_error is not None:
            QMessageBox.warning(
                self,
                self._tr("qt_error_filter_unavailable", "Qt filter interface is not available."),
                str(import_error),
            )
            return None

        initial_overrides: Dict[str, Any] | None = None
        try:
            initial_overrides = {
                "cluster_panel_threshold": float(self.config.get("cluster_panel_threshold", 0.05)),
                "cluster_target_groups": int(self.config.get("cluster_target_groups", 0)),
                "cluster_orientation_split_deg": float(self.config.get("cluster_orientation_split_deg", 0.0)),
                # Synchroniser l’état de la case "Enable SDS mode by default" vers le Filter Qt
                "sds_mode": bool(self.config.get("sds_mode_default", False)),
                # ZM-ZEGRID-R35A: same single logical state for the ZeGrid choice.
                "zegrid_mode": bool(self.config.get("zegrid_mode_enabled", False)),
            }
        except Exception:
            initial_overrides = None

        solver_payload = self._build_solver_settings_dict()
        try:
            global_coadd_k_value = float(self.config.get("global_coadd_k", 2.0) or 2.0)
        except Exception:
            global_coadd_k_value = 2.0
        try:
            global_wcs_padding_value = float(self.config.get("global_wcs_padding_percent", 2.0) or 2.0)
        except Exception:
            global_wcs_padding_value = 2.0

        config_overrides = {
            "astap_executable_path": str(self.config.get("astap_executable_path", "") or ""),
            "astap_data_directory_path": str(self.config.get("astap_data_directory_path", "") or ""),
            "astap_default_search_radius": float(self.config.get("astap_default_search_radius", 3.0) or 3.0),
            "astap_default_downsample": int(self.config.get("astap_default_downsample", 2) or 2),
            "astap_default_sensitivity": int(self.config.get("astap_default_sensitivity", 100) or 100),
            "output_dir": str(self.config.get("output_dir", "") or ""),
            "auto_detect_seestar": bool(self.config.get("auto_detect_seestar", True)),
            "force_seestar_mode": bool(self.config.get("force_seestar_mode", False)),
            "sds_mode_default": bool(self.config.get("sds_mode_default", False)),
            "zegrid_mode_enabled": bool(self.config.get("zegrid_mode_enabled", False)),
            # Read-only transport of the single main-window value: the Filter has
            # no duplicate halo control and must never become a second authority.
            "zegrid_halo_px": self._json_safe_config_value(
                self.config.get("zegrid_halo_px", ZEGRID_HALO_DEFAULT_PX)
            ),
            "global_coadd_method": str(self.config.get("global_coadd_method", "kappa_sigma") or "kappa_sigma"),
            "global_coadd_k": global_coadd_k_value,
            "global_wcs_output_path": str(
                self.config.get("global_wcs_output_path", "global_mosaic_wcs.fits")
                or "global_mosaic_wcs.fits"
            ),
            "global_wcs_pixelscale_mode": str(self.config.get("global_wcs_pixelscale_mode", "median") or "median"),
            "global_wcs_padding_percent": global_wcs_padding_value,
            "global_wcs_orientation": str(self.config.get("global_wcs_orientation", "north_up") or "north_up"),
            "global_wcs_res_override": self.config.get("global_wcs_res_override"),
            "apply_master_tile_crop": bool(self.config.get("apply_master_tile_crop", True)),
            "master_tile_crop_percent": float(self.config.get("master_tile_crop_percent", 3.0) or 3.0),
            "quality_crop_enabled": bool(self.config.get("quality_crop_enabled", False)),
            "quality_crop_band_px": int(self.config.get("quality_crop_band_px", 32) or 32),
            "quality_crop_k_sigma": float(self.config.get("quality_crop_k_sigma", 2.0) or 2.0),
            "quality_crop_margin_px": int(self.config.get("quality_crop_margin_px", 8) or 8),
            "quality_crop_min_run": int(self.config.get("quality_crop_min_run", 2) or 2),
            "altaz_cleanup_enabled": bool(self.config.get("altaz_cleanup_enabled", False)),
            "altaz_margin_percent": float(self.config.get("altaz_margin_percent", 5.0) or 5.0),
            "altaz_decay": float(self.config.get("altaz_decay", 0.15) or 0.15),
            "altaz_nanize": bool(self.config.get("altaz_nanize", True)),
            "altaz_nanize_threshold": float(self.config.get("altaz_nanize_threshold", 0.001) or 0.001),
            "quality_gate_enabled": bool(self.config.get("quality_gate_enabled", False)),
            "quality_gate_threshold": float(self.config.get("quality_gate_threshold", 0.48) or 0.48),
            "quality_gate_edge_band_px": int(self.config.get("quality_gate_edge_band_px", 64) or 64),
            "quality_gate_k_sigma": float(self.config.get("quality_gate_k_sigma", 2.5) or 2.5),
            "quality_gate_erode_px": int(self.config.get("quality_gate_erode_px", 3) or 3),
            "quality_gate_move_rejects": bool(self.config.get("quality_gate_move_rejects", True)),
            "auto_limit_frames_per_master_tile": bool(self.config.get("auto_limit_frames_per_master_tile", True)),
            "max_raw_per_master_tile": int(self.config.get("max_raw_per_master_tile", 0) or 0),
        }

        try:
            filter_result = launch_filter_interface_qt(
                str(input_dir_path),
                initial_overrides,
                stream_scan=True,
                scan_recursive=True,
                batch_size=200,
                preview_cap=1500,
                solver_settings_dict=solver_payload,
                config_overrides=config_overrides,
            )
        except Exception as exc:  # pragma: no cover - defensive guard
            template = self._tr(
                "qt_log_filter_error", "Filter UI error: {error}"
            )
            self._append_log(template.format(error=exc), level="warning")
            QMessageBox.warning(
                self,
                self._tr("qt_error_filter_launch", "The filter interface could not be opened."),
                str(exc),
            )
            return None

        # Keep the main Qt config's notion of the filter window geometry in
        # sync with the latest value written by the filter dialog so that
        # saving the main configuration does not overwrite it with a stale
        # snapshot on application shutdown.
        try:
            from . import zemosaic_config as _zem_cfg  # type: ignore[import]
        except Exception:
            _zem_cfg = None  # type: ignore[assignment]
        if _zem_cfg is not None and hasattr(_zem_cfg, "load_config"):
            try:
                latest_cfg = _zem_cfg.load_config()
            except Exception:
                latest_cfg = None
            if isinstance(latest_cfg, dict) and "qt_filter_window_geometry" in latest_cfg:
                self.config["qt_filter_window_geometry"] = latest_cfg.get("qt_filter_window_geometry")

        filtered_list: Any = None
        accepted = True
        overrides: Dict[str, Any] | None = None
        if isinstance(filter_result, tuple) and len(filter_result) >= 1:
            filtered_list = filter_result[0]
            if len(filter_result) >= 2:
                try:
                    accepted = bool(filter_result[1])
                except Exception:
                    accepted = True
            if len(filter_result) >= 3 and isinstance(filter_result[2], dict):
                overrides = filter_result[2]
        else:
            filtered_list = filter_result

        if not accepted:
            self._append_log(self._tr("qt_log_filter_cancelled", "Filter cancelled by user."), level="warning")
            self._clear_filter_results()
            return False

        kept_count = 0
        total_count = None
        if isinstance(filtered_list, list):
            kept_count = len(filtered_list)
        if isinstance(overrides, dict):
            try:
                total_count = int(overrides.get("resolved_wcs_count"))
            except Exception:
                total_count = None

        summary = self._tr("qt_log_filter_summary", "Filter validated: kept {kept} files.")
        try:
            if total_count is not None:
                summary = self._tr(
                    "qt_log_filter_summary_total",
                    "Filter validated: kept {kept} of {total} files.",
                ).format(kept=kept_count, total=total_count)
            else:
                summary = summary.format(kept=kept_count)
        except Exception:
            pass
        self._append_log(summary, level="info")

        self._last_filter_overrides = overrides if isinstance(overrides, dict) else None
        self._last_filtered_header_items = filtered_list if isinstance(filtered_list, list) else None
        self._apply_filter_overrides_to_config(self._last_filter_overrides)

        # FILTER_HANDOFF boundary: what the GUI received from the Filter dialog.
        gui_total, gui_valid = self._count_filter_handoff_wcs(self._last_filtered_header_items)
        self._log_filter_handoff("gui_received_count", gui_total)
        self._log_filter_handoff("gui_valid_wcs_count", gui_valid)

        return True

    def _apply_filter_overrides_to_config(self, overrides: Dict[str, Any] | None) -> None:
        if not overrides:
            return
        for key in (
            "cluster_panel_threshold",
            "cluster_target_groups",
            "cluster_orientation_split_deg",
        ):
            if key in overrides:
                self._update_widget_from_config(key, overrides[key])

        # ZM-ZEGRID-R35A: the Filter's SDS/ZeGrid choice is the SAME single logical
        # state as the main window's checkboxes (never an independent copy).
        if "zegrid_mode" in overrides:
            _zegrid_enabled = bool(overrides["zegrid_mode"])
            self._update_widget_from_config("zegrid_mode_enabled", _zegrid_enabled)
            if _zegrid_enabled:
                self._update_widget_from_config("sds_mode_default", False)
                self._update_widget_from_config("use_existing_master_tiles", False)
        if "sds_mode" in overrides:
            _sds_enabled = bool(overrides["sds_mode"])
            self._update_widget_from_config("sds_mode_default", _sds_enabled)
            if _sds_enabled:
                self._update_widget_from_config("zegrid_mode_enabled", False)
                self._update_widget_from_config("use_existing_master_tiles", False)
        try:
            self._sync_mode_config_keys()
            self._apply_existing_master_tiles_mode()
            self._apply_zegrid_halo_control_state()
        except Exception:
            pass

        if "astap_max_instances" in overrides:
            self._update_widget_from_config("astap_max_instances", overrides["astap_max_instances"])
            self._apply_astap_concurrency_setting()

    def _update_widget_from_config(self, key: str, value: Any) -> None:
        if key == "astap_max_instances":
            value = self._clamp_astap_instances_value(value)
        self.config[key] = value
        binding = self._config_fields.get(key)
        if not binding:
            return
        widget = binding.get("widget")
        kind = binding.get("kind")
        if key == "zegrid_gauge_memory_policy":
            # ZM-GAUGE-SWAP-G2b: the widget is a CHECKBOX but the stored value is
            # a closed-enum token; a plain ``bool(value)`` would tick "ram_only".
            checked = (
                str(value or "").strip().lower()
                == _GAUGE_SWAP_POLICY_BOUNDED_SWAP
            )
            self.config[key] = (
                _GAUGE_SWAP_POLICY_BOUNDED_SWAP
                if checked
                else _GAUGE_SWAP_POLICY_RAM_ONLY
            )
            try:
                widget.setChecked(checked)
            except Exception:
                pass
            return
        try:
            if kind == "checkbox":
                widget.setChecked(bool(value))
            elif kind == "spinbox":
                widget.setValue(int(value))
            elif kind == "double_spinbox":
                widget.setValue(float(value))
            elif kind == "combobox":
                idx = widget.findData(value)
                if idx < 0:
                    idx = widget.findText(str(value))
                if idx >= 0:
                    widget.setCurrentIndex(idx)
                if key == "solver_method":
                    self._update_solver_visibility(str(value))
            else:
                widget.setText(str(value))
        except Exception:
            pass
        if key == "zegrid_halo_px":
            self._sync_zegrid_halo_combo_from_config()
            self._apply_zegrid_halo_control_state()

    def _clear_filter_results(self) -> None:
        self._last_filter_overrides = None
        self._last_filtered_header_items = None

    @staticmethod
    def _count_filter_handoff_wcs(items: Any) -> tuple[int, int]:
        """Return ``(total, valid_wcs)`` for a list of Filter handoff items."""
        try:
            from .solver_port import (  # type: ignore
                count_filter_handoff_wcs as _count,
                header_carries_wcs_material as _has,
            )
        except Exception:  # pragma: no cover - defensive
            _count = _has = None
        if _count is not None:
            try:
                return _count(items)
            except Exception:  # pragma: no cover - defensive
                pass
        total = len(items) if isinstance(items, (list, tuple)) else 0
        valid = 0
        if isinstance(items, (list, tuple)):
            for item in items:
                if (
                    isinstance(item, dict)
                    and _has is not None
                    and _has(item.get("header") or item.get("header_subset"))
                ):
                    valid += 1
        return total, valid

    @staticmethod
    def _log_filter_handoff(metric: str, value: Any) -> None:
        """Emit a single FILTER_HANDOFF diagnostic line (best-effort)."""
        try:
            logger.info("FILTER_HANDOFF %s=%s", metric, value)
        except Exception:  # pragma: no cover - logging must never raise
            pass

    @staticmethod
    def _input_dir_contains_fits(input_dir: Path | str) -> bool:
        if isinstance(input_dir, Path):
            path_obj = input_dir
        else:
            path_obj = _expand_to_path(input_dir)
            if path_obj is None:
                return False
        if not path_obj.is_dir():
            return False
        try:
            for entry in path_obj.iterdir():
                if entry.is_file() and entry.suffix.lower() in FITS_EXTENSIONS:
                    return True
        except Exception:
            return False
        return False

    def _compute_astap_cap(self) -> int:
        fallback_cap = 16
        if compute_astap_recommended_max_instances is None:
            return fallback_cap
        try:
            recommended = int(compute_astap_recommended_max_instances())
        except Exception:
            return fallback_cap
        return max(1, recommended)

    def _clamp_astap_instances_value(self, value: Any) -> int:
        try:
            parsed = int(value)
        except Exception:
            parsed = 1
        cap = self._compute_astap_cap()
        return min(max(1, parsed), cap)

    def _resolve_astap_max_instances(self) -> int:
        try:
            value = int(self.config.get("astap_max_instances", 1) or 1)
        except Exception:
            value = 1
        clamped = self._clamp_astap_instances_value(value)
        self.config["astap_max_instances"] = clamped
        return clamped

    def _apply_astap_concurrency_setting(self) -> None:
        instances = self._resolve_astap_max_instances()
        os.environ["ZEMOSAIC_ASTAP_MAX_PROCS"] = str(instances)
        if set_astap_max_concurrent_instances is not None:
            try:
                set_astap_max_concurrent_instances(instances)
            except Exception:
                pass


def run_qt_main() -> int:
    """Launch the Qt main window, creating a QApplication if needed."""

    app = QApplication.instance()
    owns_app = False
    if app is None:
        app = QApplication(sys.argv)
        owns_app = True
    else:
        try:
            prelaunch_flag = bool(app.property("zemosaic_prelaunch_owner"))
        except Exception:
            prelaunch_flag = False
        if prelaunch_flag:
            owns_app = True
            try:
                app.setProperty("zemosaic_prelaunch_owner", False)
            except Exception:
                pass

    window = ZeMosaicQtMainWindow()
    window.show()

    if owns_app:
        return app.exec()

    # If another part of the application owns the QApplication, keep the
    # existing event loop running and signal success to the caller.
    return 0


__all__ = ["run_qt_main", "ZeMosaicQtMainWindow"]
