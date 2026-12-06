"""ZM-ZEGRID-INSTRUMENTED-BETA — deep native observation (passive, default OFF).

A bounded, sanitized, transferable diagnostic export emitted ONLY when deep
observation is explicitly enabled via the ``ZEMOSAIC_DEEP_TELEMETRY`` env switch
(``1`` / ``true`` / ``yes`` / ``on``). Default OFF allocates nothing: no folder,
no sampler thread, no periodic work, and the existing ``ResourceTelemetryController``
CSV / legacy callbacks are untouched.

Invariants (Observer NEVER decides):

* Every recorded fact is a COPY of an already-computed scalar. Nothing here is
  consulted by planning/admission/execution, and no exception from this module
  may change scientific or admission behaviour (callers guard every call).
* The export uses an EXPLICIT per-event-family allowlist (see ``EVENT_SCHEMAS``);
  unknown fields are dropped and counted, never written. No science arrays, no
  raw paths/WCS/headers, no commandlines/env, no usernames/home paths, no
  credentials are written by this module.
* Bounded retention independent of run length: max events, max bytes per attempt
  folder, bounded process-row count, bounded string/depth. On overflow the
  recorder marks itself ``truncated`` with an explicit reason and stops appending
  (never a science failure).
* Lifecycle: one unique attempt subfolder per observer attempt; a forked child
  process never shares the parent's open file (it writes a pid-suffixed file),
  so resume/append can never reset ``seq`` or overwrite a previous summary.

This module is stdlib-only except for the optional ``psutil`` process-tree sweep
(imported lazily; absence is a reason, not a crash). It creates NO CUDA context
and performs NO device synchronization.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = (
    "ENV_VAR",
    "deep_telemetry_enabled",
    "shadow_contract_opt_in_active",
    "active_attempt_id",
    "attach_run_activation",
    "counter_labeling",
    "DeepTelemetryRecorder",
    "sample_process_tree",
    "sample_parent_rss",
    "register",
    "close_all",
    "current",
)

ENV_VAR = "ZEMOSAIC_DEEP_TELEMETRY"

# Expert per-limit overrides (positive integers only; invalid values fall back
# to the safe default so an optional observer can never abort science).
MAX_EVENTS_ENV_VAR = "ZEMOSAIC_DEEP_TELEMETRY_MAX_EVENTS"
MAX_BYTES_ENV_VAR = "ZEMOSAIC_DEEP_TELEMETRY_MAX_BYTES"

# Bounded retention (hard limits, independent of run length). These are the
# DEFAULT per-recorder/per-file limits, raised (Owner-authorized) for long debug
# runs; a finite cap is always kept (never unbounded). Child process files have
# their own cap.
DEFAULT_MAX_EVENTS = 250000
DEFAULT_MAX_BYTES = 256 * 1024 * 1024
FLUSH_EVERY_EVENTS = 50


def _resolve_limit_env(name: str, default: int) -> int:
    """Resolve a positive-integer expert env override, else ``default``.

    Empty / non-integer / zero / negative values fall back to ``default`` so the
    optional observer never aborts science. A valid positive integer is used
    VERBATIM (never silently clamped).
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return int(default)
    if value <= 0:
        return int(default)
    return int(value)

# Sanitizer bounds.
_MAX_STR_LEN = 256
MAX_PROCESS_ROWS = 128
_MAX_LIST_LEN = 128
_MAX_KEYS = 64
# Bounded field-name diagnostics: at most this many distinct dropped field
# names are retained in the summary (a single "<more>" bucket absorbs overflow).
_DROPPED_FIELD_NAME_CAP = 64

_FOLDER_NAME = "deep-telemetry"
#: Public alias of the exact recorder folder name. Referenced by the GUI
#: output-ownership preflight so the recorder's OWN diagnostic residue
#: (attempt-* JSONL + summary) is never mistaken for foreign user content on
#: a stop-and-resume relaunch.
FOLDER_NAME = _FOLDER_NAME
_EVENTS_FILE = "events.jsonl"
_SUMMARY_FILE = "summary.json"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

# Stable error/close reason tokens (never raw exception text, paths or secrets).
TOKEN_RUN_END = "run_end"
TOKEN_RUN_EXIT = "run_exit"
TOKEN_TRUNCATED_EVENTS = "max_events"
TOKEN_TRUNCATED_BYTES = "max_bytes"
TOKEN_OPEN_FAILED = "open_failed"
TOKEN_WRITE_FAILED = "write_failed"
TOKEN_SERIALIZE_FAILED = "serialize_failed"
TOKEN_NOT_YET_AVAILABLE = "not_yet_available"

# ---------------------------------------------------------------------------
# Explicit per-event-family allowlist (top-level scalar/identity fields).
# ``sample``/``*_sample`` events additionally allow the structured sweep payload
# (see ``SWEEP_KEYS`` / ``PROCESS_KEYS`` / ``SYSTEM_KEYS``), validated by
# ``sample_process_tree`` itself.
# ---------------------------------------------------------------------------

_RUN_START_KEYS = frozenset(
    {"attempt_id", "pass_label", "scheduler_mode", "halo_px", "canvas_id", "run_id", "run_id_reason"}
)
_RUN_IDENTITY_KEYS = frozenset({"attempt_id", "canvas_id", "run_id", "run_id_reason"})

# VRAM high-water fields are attached to the final per-cell phase record AND to
# every periodic cadence record; shared so the two schemas cannot diverge.
_VRAM_HIGH_WATER_KEYS = frozenset(
    {
        "vram_high_water_sampled_mb", "vram_high_water_label",
        "vram_high_water_sample_count", "vram_high_water_interval_s",
        "vram_reservation_mb", "vram_high_water_source",
        "vram_high_water_effective_cadence_degraded",
        "vram_high_water_unavailable_reason",
    }
)
# Resume telemetry-truth fields attached to the final per-cell phase record.
_RESUME_TRUTH_KEYS = frozenset(
    {"executed_this_attempt", "restored_durable_cells", "historical_restored_cells"}
)
_PHASE_KEYS = frozenset(
    {"phase_name", "phase_index", "tiles_done", "tiles_total", "use_gpu", "cell_id"}
).union(_VRAM_HIGH_WATER_KEYS).union(_RESUME_TRUTH_KEYS)
_PLAN_ADMISSION_KEYS = frozenset(
    {
        "backend_requested", "backend_selected", "backend_executed",
        "available_now_bytes", "per_cell_budget_bytes", "cells_total",
        "cell_reservations_count", "gpu_tile_px", "vram_budget_bytes",
        "mode", "cells_in_flight", "cache_workers_per_cell",
        "reservation_inventory_bytes", "runtime_aggregate_bytes",
    }
)

# Lightweight per-tile-boundary observation (T5): OWN-process RSS only, never a
# process-tree PSS/USS sweep. ``tile_index`` is monotonically increasing within
# one cell's stacking window; ``parent_rss_*`` states clearly it is the stacking
# process's own resident set, not an allocation measurement.
_TILE_SAMPLE_KEYS = frozenset(
    {
        "cell_id", "tile_index", "tiles_total",
        "parent_rss_bytes", "parent_rss_source", "parent_rss_label",
        "parent_rss_unavailable_reason",
    }
)

# The existing ~1.5 s periodic cadence (VRAM high-water sampler) publishes this
# instead of a null-only ``phase`` record: active cell/tile correlation plus the
# parent's OWN lightweight RSS and the sampled VRAM high-water fields.
_PERIODIC_KEYS = frozenset(
    {
        "cell_id", "tile_index", "tiles_total",
        "parent_rss_bytes", "parent_rss_source", "parent_rss_label",
        "parent_rss_unavailable_reason",
    }
).union(_VRAM_HIGH_WATER_KEYS)
_PRODUCER_KEYS = frozenset(
    {"cell_id", "n_frames", "patch_hw", "cache_workers_cap", "recovery_attempt", "storage_profile"}
)
_PRODUCER_END_KEYS = frozenset({"cell_id", "cache_build_s", "n_frames"})
_CONSUMER_START_KEYS = frozenset(
    {
        "cell_id", "backend", "mode", "tile_px", "storage_profile",
        "n_frames", "patch_hw", "core_hw",
        "planned_provider", "planned_sink", "model_bound_bytes",
    }
)
_CONSUMER_END_KEYS = frozenset(
    {"cell_id", "stack_s", "backend", "n_frames", "provider", "sink"}
)
_CONSUMER_FAILURE_KEYS = frozenset({"cell_id", "stage", "error_token"})
_DECISION_KEYS = frozenset(
    {
        "cell_id", "kind", "status", "reason_code", "tile_px",
        "reservation_declared_bytes", "reservation_inventory_bytes",
        "runtime_aggregate_bytes", "model_bound_bytes",
        "backend", "attempt", "retry_count",
        "n_frames", "patch_hw", "core_hw",
        "planned_provider", "planned_sink",
        "reservation_source", "plan_budget_bytes", "admit_budget_bytes",
        "cells_total", "mode", "run_id",
    }
)

# ZM-MEMORY-CONTRACT-P3B-SHADOW: the passive shadow-observer comparison event.
# Every field is a bounded scalar (int/str/None) flattened from the immutable
# ShadowCellComparison record; the rich component detail lives in the record's
# own to_dict (durable replay), never in this allowlist. Observation only — no
# field here is consumed by any decision path.
_SHADOW_CONTRACT_KEYS = frozenset(
    {
        "model_version", "coefficient_fingerprint", "data_role", "cell_id",
        "n_contributors", "patch_hw", "tile_px", "storage_profile",
        "backend", "cache_workers", "cells_in_flight", "prefetch_slots",
        "raw_available_bytes", "budget_bytes", "margin_num", "margin_den",
        "vram_budget_bytes",
        "current_decision", "current_reservation_bytes", "current_reason",
        "current_vram_reservation_bytes",
        "v1_decision", "v1_reservation_bytes", "v1_aggregate_bytes",
        "v1_dominant_constraint", "v1_decision_reason", "v1_vram_model",
        "v1_producer_owned_bytes", "v1_producer_owner_bytes",
        "qualified_count", "partially_qualified_count", "residual_unknown_count",
        "divergence", "counterfactual_label",
        # ZM-ZEGRID-V2-NATIVE-SHADOW: phase/correlation + shared context + V2
        # (additive; the V1 field names above are preserved verbatim).
        "phase", "source_phase", "context_id", "revision",
        "source_context_id", "source_revision",
        "tile_provenance", "tile_scope",
        "comparability", "not_comparable_reason",
        "platform", "halo_px", "grid_halo_px",
        "worker_cap", "worker_limit", "cache_workers_actual",
        "provider", "provider_provenance", "sink", "sink_provenance",
        "resource_provenance",
        "run_vram_budget_bytes", "run_vram_reservation_bytes",
        "consumer_bound_bytes", "run_aggregate_bytes", "worker_provenance",
        "host_provenance", "vram_provenance", "workspace_provenance",
        "bound_provenance", "aggregate_provenance", "prefetch_provenance",
        "cells_provenance", "vram_scope",
        "v2_model_version", "v2_coefficient_fingerprint",
        "v2_decision", "v2_device_decision",
        "v2_required_host_reservation_bytes", "v2_consumer_bound_bytes",
        "v2_worker_reservation_bytes", "v2_producer_owned_forecast_bytes",
        "v2_conservative_owner_inventory_bytes", "v2_overall_qualification",
        "v2_platform", "v2_worker_domain_reason",
    }
)

EVENT_SCHEMAS: dict[str, frozenset[str]] = {
    "run_start": _RUN_START_KEYS,
    "run_identity": _RUN_IDENTITY_KEYS,
    "phase": _PHASE_KEYS,
    "plan_admission": _PLAN_ADMISSION_KEYS,
    "producer_start": _PRODUCER_KEYS,
    "producer_end": _PRODUCER_END_KEYS,
    "consumer_start": _CONSUMER_START_KEYS,
    "consumer_end": _CONSUMER_END_KEYS,
    "consumer_failure": _CONSUMER_FAILURE_KEYS,
    "decision": _DECISION_KEYS,
    "shadow_contract": _SHADOW_CONTRACT_KEYS,
    "tile_sample": _TILE_SAMPLE_KEYS,
    "periodic": _PERIODIC_KEYS,
}

# Events that carry the structured sweep payload in addition to scalar fields.
_SWEEP_EVENTS = frozenset({"sample", "producer_sample", "consumer_sample"})

SWEEP_KEYS = frozenset(
    {
        "cell_id", "ts_unix", "ts_mono", "parent_pid", "include_children",
        "system", "processes", "processes_total", "processes_capped",
        "processes_cap_reason", "sum_rss_bytes", "sum_rss_label",
        "rss_readable_count", "rss_total_count", "rss_partial",
        "planned_worker_cap", "executor", "unavailable_reason",
        "sweep_start_mono", "sweep_end_mono", "sweep_duration_s",
    }
)
PROCESS_KEYS = frozenset(
    {
        "pid", "ppid", "create_time", "relation", "is_parent",
        "rss_bytes", "pss_bytes", "uss_bytes", "private_bytes", "num_fds",
        "rss_source", "pss_source", "uss_source", "private_source", "fds_source",
        "unavailable_reason",
    }
)
SYSTEM_KEYS = frozenset(
    {
        "ram_total_bytes", "ram_available_bytes", "ram_used_bytes",
        "swap_total_bytes", "swap_used_bytes", "unavailable_reason",
    }
)


def deep_telemetry_enabled() -> bool:
    """Whether deep observation is explicitly opted in via the env switch."""
    return os.environ.get(ENV_VAR, "").strip().lower() in _TRUE_VALUES


def counter_labeling(platform: str) -> dict:
    """Pure per-platform counter labeling (source/unit/availability), no hardware.

    Documents the labeling contract that :func:`sample_process_tree` follows on
    Linux, and that a real Windows/macOS capture MUST follow. A counter that a
    platform cannot measure is ``unavailable`` (emitted as ``None`` + reason,
    never a synthetic 0). This is a pure reference + test seam, not a sampler.
    """
    plat = str(platform or "").lower()
    common = {
        "rss": {"unit": "bytes", "source": "process_resident_set", "available": True},
        "num_fds": {"unit": "count", "source": "open_file_descriptors", "available": True},
    }
    if plat.startswith("linux"):
        return {
            **common,
            "owned": {"unit": "bytes", "source": "proc_status_RssAnon", "available": True},
            "file_backed": {"unit": "bytes", "source": "proc_status_RssFile", "available": True},
            "shared": {"unit": "bytes", "source": "proc_status_RssShmem", "available": True},
            "swap": {"unit": "bytes", "source": "proc_status_VmSwap", "available": True},
            "pss": {"unit": "bytes", "source": "smaps_Pss_per_mapping", "available": True},
            "uss": {"unit": "bytes", "source": "smaps_Private_Clean_plus_Dirty", "available": True},
            "peak": {"unit": "bytes", "source": "proc_status_VmHWM", "available": True},
        }
    if plat.startswith(("win", "win32", "cygwin")):
        return {
            **common,
            "owned": {
                "unit": "bytes",
                "source": "PROCESS_MEMORY_COUNTERS_EX_PrivateUsage",
                "available": True,
                "note": "private COMMIT, an upper bound of resident private bytes",
            },
            "working_set": {
                "unit": "bytes",
                "source": "PROCESS_MEMORY_COUNTERS_EX_WorkingSetSize",
                "available": True,
            },
            "peak": {
                "unit": "bytes",
                "source": "PROCESS_MEMORY_COUNTERS_EX_PeakWorkingSetSize",
                "available": True,
            },
            "file_backed": {
                "unit": "bytes",
                "source": "derived_WorkingSet_minus_PrivateCommit",
                "available": True,
                "note": "bound that also absorbs shareable non-file pages; never a valid residency",
            },
            "pss": {"unit": None, "source": None, "available": False},
            "uss": {"unit": None, "source": None, "available": False},
            "shared": {"unit": None, "source": None, "available": False},
            "swap": {"unit": None, "source": None, "available": False},
        }
    if plat.startswith("darwin"):
        return {
            **common,
            "owned": {"unit": "bytes", "source": "psutil_uss", "available": True},
            "file_backed": {"unit": None, "source": None, "available": False},
            "shared": {"unit": None, "source": None, "available": False},
            "pss": {"unit": None, "source": None, "available": False},
            "swap": {"unit": None, "source": None, "available": False},
            "peak": {"unit": None, "source": None, "available": False},
        }
    return {
        **common,
        "owned": {"unit": None, "source": None, "available": False},
        "file_backed": {"unit": None, "source": None, "available": False},
        "shared": {"unit": None, "source": None, "available": False},
        "pss": {"unit": None, "source": None, "available": False},
        "uss": {"unit": None, "source": None, "available": False},
        "swap": {"unit": None, "source": None, "available": False},
        "peak": {"unit": None, "source": None, "available": False},
    }


def _looks_like_path(value: str) -> bool:
    """Cheap defense-in-depth for absolute/local paths in string scalars."""
    s = value
    if s.startswith(("/", "~", "\\\\", "//")):
        return True
    if len(s) >= 2 and s[1:3] == ":\\":
        return True
    if len(s) >= 3 and s[1:3] == ":/":
        return True
    if s.endswith((".fits", ".fit", ".npy", ".json", ".csv", ".log")):
        return True
    return False


def _scalar(value: Any) -> Any:
    """Return a bounded scalar (None for non-scalar / non-finite / path-like)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        if _looks_like_path(value):
            return "<path-redacted>"
        if len(value) > _MAX_STR_LEN:
            return value[:_MAX_STR_LEN] + "<truncated>"
        return value
    return None


class DeepTelemetryRecorder:
    """One bounded, sanitized diagnostic export for one observer attempt.

    Every attempt writes to a unique ``<root>/deep-telemetry/attempt-<id>/``
    folder. A forked child process that inherits this recorder switches to a
    pid-suffixed events file so it never appends to the parent's file.
    """

    def __init__(
        self,
        root_dir: str | os.PathLike,
        *,
        attempt_id: str,
        run_id: str | None = None,
        run_id_reason: str | None = None,
        canvas_id: str | None = None,
        pass_label: str | None = None,
        # Run-scoped passive-observation opt-in (GUI logging level DEBUG). The
        # recorder is the ONE per-run object every execution context already
        # sees, so it carries that intent instead of a process-global flag or
        # an env mutation. Observation only: it is never a decision input.
        shadow_contract_opt_in: bool = False,
        # ``True`` for a recorder created INSIDE a spawned cell worker that was
        # handed this attempt by the parent dispatch: it writes pid-suffixed
        # files even though it is the owner of its own process, so it can never
        # append to (or overwrite) the parent's ``events.jsonl``/``summary.json``.
        # Child event rows are flushed eagerly; a child summary is only emitted
        # if the child explicitly closes its recorder.
        pid_scoped: bool = False,
        # ``None`` resolves the positive-integer expert env override, else the
        # default. An EXPLICIT int is used verbatim (deterministic small tests),
        # never overridden by the env.
        max_events: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        self._root = Path(root_dir) / _FOLDER_NAME
        self._attempt_id = str(attempt_id)
        self._attempt_dir = self._root / f"attempt-{self._attempt_id}"
        self.shadow_contract_opt_in = bool(shadow_contract_opt_in)
        self._pid_scoped = bool(pid_scoped)
        self._canvas_id = None if canvas_id is None else str(canvas_id)
        self._run_id = None if run_id is None else str(run_id)
        self._run_id_reason = None if self._run_id is not None else (
            str(run_id_reason)[:_MAX_STR_LEN] if run_id_reason else TOKEN_NOT_YET_AVAILABLE
        )
        self._pass_label = None if pass_label is None else str(pass_label)[:_MAX_STR_LEN]
        self._max_events = (
            _resolve_limit_env(MAX_EVENTS_ENV_VAR, DEFAULT_MAX_EVENTS)
            if max_events is None
            else int(max_events)
        )
        self._max_bytes = (
            _resolve_limit_env(MAX_BYTES_ENV_VAR, DEFAULT_MAX_BYTES)
            if max_bytes is None
            else int(max_bytes)
        )
        self._owner_pid = os.getpid()
        self._lock = threading.Lock()
        self._events_written = 0
        self._bytes_written = 0
        self._dropped_fields = 0
        self._dropped_field_names: dict[str, int] = {}
        self._truncated = False
        self._truncated_reason: str | None = None
        self._closed = False
        self._started_mono = time.monotonic()
        self._started_unix = time.time()
        self._fh = None
        self._fh_pid = None
        self._last_seq = 0
        self._error_token: str | None = None

    def _note_dropped_field(self, name: str) -> None:
        """Count one dropped/unmapped field with a bounded name diagnostic."""
        self._dropped_fields += 1
        try:
            key = str(name)[:_MAX_STR_LEN]
            if len(self._dropped_field_names) < _DROPPED_FIELD_NAME_CAP:
                self._dropped_field_names[key] = (
                    self._dropped_field_names.get(key, 0) + 1
                )
            else:
                self._dropped_field_names["<more>"] = (
                    self._dropped_field_names.get("<more>", 0) + 1
                )
        except Exception:  # noqa: BLE001 - observer never fatal
            pass

    # -- identity ----------------------------------------------------------
    def set_run_id(self, run_id: str | None) -> None:
        """Bind the DURABLE run id (registry/store) once it exists.

        Distinct from :meth:`set_canvas_id`: ``canvas_id`` is the geometric
        canvas identity (stable per canvas, shared by every run of the same
        corpus), while ``run_id`` is the unique durable run identity
        (``r55_result_registry.run_id`` / ``r55_durable_store.store.run_id``).
        Binding the durable id clears the pending reason; clearing it restores
        the explicit not-yet-available reason.
        """
        if self._closed:
            return
        self._run_id = None if run_id is None else str(run_id)
        self._run_id_reason = None if self._run_id is not None else TOKEN_NOT_YET_AVAILABLE

    def set_canvas_id(self, canvas_id: str | None) -> None:
        """Bind the GEOMETRIC canvas identity (``canvas.canvas_id``).

        Always available once the canvas is built, but never the durable run
        identity: it is stable per canvas and shared by every run of the same
        corpus, so it must never be emitted as ``run_id``.
        """
        if self._closed:
            return
        self._canvas_id = None if canvas_id is None else str(canvas_id)

    @property
    def attempt_id(self) -> str:
        return self._attempt_id

    @property
    def canvas_id(self) -> str | None:
        return self._canvas_id

    @property
    def run_id(self) -> str | None:
        return self._run_id

    # -- file paths (fork-aware) ------------------------------------------
    def _paths(self) -> tuple[Path, Path]:
        if not self._pid_scoped and os.getpid() == self._owner_pid:
            return self._attempt_dir / _EVENTS_FILE, self._attempt_dir / _SUMMARY_FILE
        # Forked child (or an explicitly pid-scoped spawn attachment): never
        # touch the parent's file/summary.
        return (
            self._attempt_dir / f"events-{os.getpid()}.jsonl",
            self._attempt_dir / f"summary-{os.getpid()}.json",
        )

    def _open(self) -> None:
        if self._closed or self._truncated:
            return
        if self._fh is not None and self._fh_pid == os.getpid():
            return
        # Either never opened, or inherited from a different (forked) pid: an
        # inherited buffered handle is unsafe (never flushed/closed on child
        # exit). Close it and open a fresh, pid-scoped file.
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:  # noqa: BLE001
                pass
            self._fh = None
        try:
            self._attempt_dir.mkdir(parents=True, exist_ok=True)
            self._fh = open(self._paths()[0], "a", encoding="utf-8")
            self._fh_pid = os.getpid()
        except Exception:  # noqa: BLE001 - observer never fatal
            self._fh = None
            self._error_token = TOKEN_OPEN_FAILED

    def emit(self, event: str, **facts: Any) -> None:
        """Append one allowlist-validated event record (no-op off/closed/truncated)."""
        if self._closed:
            return
        try:
            with self._lock:
                self._open()
                if self._fh is None or self._truncated:
                    return
                if event in _SWEEP_EVENTS:
                    # Structured sweep payload, validated by its own schema.
                    data = _validate_sweep(facts)
                else:
                    allowed = EVENT_SCHEMAS.get(event)
                    if allowed is None:
                        # Unknown event family: drop entirely, never invent.
                        self._note_dropped_field(f"event:{event}")
                        return
                    data = {}
                    for key, value in facts.items():
                        if key not in allowed:
                            self._note_dropped_field(key)
                            continue
                        scalar = _scalar(value)
                        if scalar is None and value is not None:
                            self._note_dropped_field(key)
                            continue
                        data[key] = scalar
                self._last_seq += 1
                record = {
                    "seq": self._last_seq,
                    "ts_unix": time.time(),
                    "ts_mono": time.monotonic(),
                    "event": str(event)[:64],
                    "attempt_id": self._attempt_id,
                    "canvas_id": self._canvas_id,
                    "run_id": self._run_id,
                    "run_id_reason": self._run_id_reason,
                    "data": data,
                }
                line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
                line_bytes = len(line.encode("utf-8"))
                if (
                    self._events_written >= self._max_events
                    or self._bytes_written + line_bytes > self._max_bytes
                ):
                    self._truncated = True
                    self._truncated_reason = (
                        TOKEN_TRUNCATED_EVENTS
                        if self._events_written >= self._max_events
                        else TOKEN_TRUNCATED_BYTES
                    )
                    return
                self._fh.write(line)
                self._events_written += 1
                self._bytes_written += line_bytes
                # Flush eagerly: a forked child inherits the open handle, and an
                # empty buffer at fork time prevents duplicated buffered rows in
                # the parent's file (and lost rows in the child).
                try:
                    self._fh.flush()
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001 - observer never fatal
            self._error_token = TOKEN_WRITE_FAILED

    def sample(self, label: str, *, cell_id: str | None = None, **facts: Any) -> None:
        """Emit a sampling-sweep record (label + structured sweep payload)."""
        if label not in ("producer_sample", "consumer_sample", "sample"):
            label = "sample"
        self.emit(label, cell_id=cell_id, **facts)

    def flush(self) -> None:
        try:
            with self._lock:
                if self._fh is not None:
                    self._fh.flush()
        except Exception:  # noqa: BLE001
            pass

    def close(self, reason: str = TOKEN_RUN_END) -> None:
        if self._closed:
            return
        self._closed = True
        summary = {
            "schema": "zemosaic-deep-telemetry-summary-v1",
            "attempt_id": self._attempt_id,
            "canvas_id": self._canvas_id,
            "run_id": self._run_id,
            "run_id_reason": self._run_id_reason,
            "pass_label": self._pass_label,
            "owner_pid": self._owner_pid,
            "pid": os.getpid(),
            "events_written": self._events_written,
            "bytes_written": self._bytes_written,
            # Effective per-recorder limits (env-resolved or explicit), so a
            # collector can see the exact cap this attempt ran under.
            "max_events": int(self._max_events),
            "max_bytes": int(self._max_bytes),
            "dropped_fields": self._dropped_fields,
            "dropped_fields_by_name": dict(self._dropped_field_names),
            "truncated": self._truncated,
            "truncated_reason": self._truncated_reason,
            "error_token": self._error_token,
            "close_reason": str(reason)[:64],
            "started_unix": self._started_unix,
            "started_mono": self._started_mono,
            "ended_mono": time.monotonic(),
            "ended_iso": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self.flush()
        finally:
            try:
                if self._fh is not None:
                    self._fh.close()
            except Exception:  # noqa: BLE001
                pass
            self._fh = None
        # Forked children that inherited this recorder write pid-suffixed files
        # in the same attempt folder; enumerate them so a collector knows.
        child_files = []
        try:
            for child in self._attempt_dir.glob("events-*.jsonl"):
                child_files.append(child.name)
        except Exception:  # noqa: BLE001
            child_files = []
        summary["child_event_files"] = child_files
        try:
            self._attempt_dir.mkdir(parents=True, exist_ok=True)
            self._paths()[1].write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001
            pass

    # -- introspection -----------------------------------------------------
    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def truncated_reason(self) -> str | None:
        return self._truncated_reason

    @property
    def events_written(self) -> int:
        return self._events_written

    @property
    def bytes_written(self) -> int:
        return self._bytes_written

    @property
    def root_dir(self) -> Path:
        return self._root

    @property
    def attempt_dir(self) -> Path:
        return self._attempt_dir


def _validate_sweep(facts: dict) -> dict:
    """Validate a structured sweep payload against its explicit sub-schemas."""
    out: dict = {}
    for key in SWEEP_KEYS:
        if key not in facts:
            continue
        value = facts[key]
        if key in ("system",):
            if isinstance(value, dict):
                out[key] = {k: _scalar(v) for k, v in value.items() if k in SYSTEM_KEYS}
        elif key == "processes":
            if isinstance(value, list):
                rows = []
                for row in value:
                    if not isinstance(row, dict):
                        continue
                    rows.append(
                        {k: _scalar(v) for k, v in row.items() if k in PROCESS_KEYS}
                    )
                    if len(rows) >= MAX_PROCESS_ROWS:
                        break
                out[key] = rows
        else:
            out[key] = _scalar(value)
    return out


# ---------------------------------------------------------------------------
# Process-tree sweep (optional psutil; read-only, no CUDA, no sync).
# ---------------------------------------------------------------------------


def sample_process_tree(
    *,
    include_children: bool = True,
    max_processes: int = MAX_PROCESS_ROWS,
    planned_worker_cap: int | None = None,
    executor: str | None = None,
) -> dict:
    """One quasi-simultaneous sweep across this process and its live children.

    Bounded: at most ``max_processes`` process rows; a larger live set marks
    ``processes_capped`` with a reason (never silently truncates). Per-process
    counters carry explicit source labels; an unreadable counter is ``None`` with
    a per-row ``unavailable_reason`` (never a synthetic 0). ``sum_rss_bytes`` is
    ``None`` when NO process RSS could be read, and ``rss_partial=true`` when some
    rows are unreadable (RSS sums double-count shared pages).
    """
    sweep_start = time.monotonic()
    out: dict = {
        "ts_unix": time.time(),
        "ts_mono": time.monotonic(),
        "parent_pid": os.getpid(),
        "include_children": bool(include_children),
        "system": {},
        "processes": [],
        "processes_total": 0,
        "processes_capped": False,
        "processes_cap_reason": None,
        "sum_rss_bytes": None,
        "sum_rss_label": "sum_of_process_rss_double_counts_shared_pages",
        "rss_readable_count": 0,
        "rss_total_count": 0,
        "rss_partial": False,
        "planned_worker_cap": planned_worker_cap,
        "executor": executor,
        "unavailable_reason": None,
    }
    try:
        import psutil  # local import: absent psutil is a reason, not a crash
    except Exception as exc:  # noqa: BLE001
        out["unavailable_reason"] = f"psutil_unavailable:{type(exc).__name__}"
        out["sweep_start_mono"] = sweep_start
        out["sweep_end_mono"] = time.monotonic()
        out["sweep_duration_s"] = out["sweep_end_mono"] - sweep_start
        return out

    # -- system counters (best effort, explicit) ---------------------------
    try:
        vm = psutil.virtual_memory()
        out["system"]["ram_total_bytes"] = int(vm.total)
        out["system"]["ram_available_bytes"] = int(vm.available)
        out["system"]["ram_used_bytes"] = int(vm.total - vm.available)
    except Exception:  # noqa: BLE001
        pass
    try:
        swap = getattr(psutil, "swap_memory", lambda: None)()
        if swap is not None:
            out["system"]["swap_total_bytes"] = int(swap.total)
            out["system"]["swap_used_bytes"] = int(swap.used)
    except Exception:  # noqa: BLE001
        pass

    # -- process tree (bounded, relation-labelled) -------------------------
    try:
        parent = psutil.Process()
        procs = [parent]
        if include_children:
            try:
                children = parent.children(recursive=True)
            except Exception:  # noqa: BLE001
                children = []
            for child in children:
                procs.append(child)
        out["processes_total"] = len(procs)
        if len(procs) > int(max_processes):
            out["processes_capped"] = True
            out["processes_cap_reason"] = f"max_processes:{int(max_processes)}"
            procs = procs[: int(max_processes)]

        rss_sum = 0
        rss_readable = 0
        for p in procs:
            row: dict = {
                "pid": int(p.pid),
                "ppid": None,
                "create_time": None,
                "relation": "parent" if p.pid == os.getpid() else "descendant",
                "is_parent": p.pid == os.getpid(),
                "rss_bytes": None,
                "pss_bytes": None,
                "uss_bytes": None,
                "private_bytes": None,
                "num_fds": None,
                "rss_source": None,
                "pss_source": None,
                "uss_source": None,
                "private_source": None,
                "fds_source": None,
                "unavailable_reason": None,
            }
            try:
                row["ppid"] = int(p.ppid())
            except Exception:  # noqa: BLE001
                pass
            try:
                row["create_time"] = p.create_time()
            except Exception:  # noqa: BLE001
                pass
            try:
                mi = p.memory_info()
                row["rss_bytes"] = int(mi.rss)
                row["rss_source"] = "psutil_memory_info_rss"
                priv = getattr(mi, "private", None)
                row["private_bytes"] = int(priv) if priv is not None else None
                row["private_source"] = "psutil_memory_info_private"
            except Exception as exc:  # noqa: BLE001
                row["unavailable_reason"] = f"memory_info:{type(exc).__name__}"
            try:
                full = p.memory_full_info()
                pss = getattr(full, "pss", None)
                uss = getattr(full, "uss", None)
                row["pss_bytes"] = int(pss) if pss is not None else None
                row["pss_source"] = "psutil_memory_full_info_pss"
                row["uss_bytes"] = int(uss) if uss is not None else None
                row["uss_source"] = "psutil_memory_full_info_uss"
            except Exception:  # noqa: BLE001
                pass
            try:
                row["num_fds"] = int(p.num_fds())
                row["fds_source"] = "psutil_num_fds"
            except Exception:  # noqa: BLE001
                pass
            if row["rss_bytes"] is not None:
                rss_sum += int(row["rss_bytes"])
                rss_readable += 1
            out["processes"].append(row)

        out["rss_total_count"] = int(out["processes_total"])
        out["rss_readable_count"] = int(rss_readable)
        out["rss_partial"] = int(rss_readable) < int(out["processes_total"])
        if rss_readable > 0:
            out["sum_rss_bytes"] = int(rss_sum)
        else:
            out["sum_rss_bytes"] = None
            if not out["processes"]:
                out["unavailable_reason"] = "no_processes_observed"
    except Exception as exc:  # noqa: BLE001
        out["unavailable_reason"] = f"{type(exc).__name__}: {exc}"

    out["sweep_start_mono"] = sweep_start
    out["sweep_end_mono"] = time.monotonic()
    out["sweep_duration_s"] = out["sweep_end_mono"] - sweep_start
    return out


def sample_parent_rss() -> dict:
    """Lightweight OWN-process RSS (never a process-tree PSS/USS sweep).

    This is the per-tile-boundary memory observation (T5). It reads ONLY the
    calling process's resident set via ``psutil`` (one call, no child scan, no
    ``/proc/*/smaps`` walk) and labels it explicitly as the process's own RSS —
    not process-tree consumption and not an allocation measurement. An
    unavailable counter is ``None`` + reason, never a synthetic 0.
    """
    out: dict = {
        "parent_rss_bytes": None,
        "parent_rss_source": None,
        "parent_rss_label": "process_own_rss_not_process_tree_consumption",
        "parent_rss_unavailable_reason": None,
    }
    try:
        import psutil  # local import: absent psutil is a reason, not a crash

        mi = psutil.Process().memory_info()
        out["parent_rss_bytes"] = int(mi.rss)
        out["parent_rss_source"] = "psutil_memory_info_rss_own_process"
    except Exception as exc:  # noqa: BLE001
        out["parent_rss_unavailable_reason"] = f"psutil_unavailable:{type(exc).__name__}"
    return out


# ---------------------------------------------------------------------------
# Module registry — mirrors the existing per-run sampler registry pattern so a
# run-exit finally can boundedly close any recorder the run opened.
# ---------------------------------------------------------------------------

_registry: list[DeepTelemetryRecorder] = []
_registry_lock = threading.Lock()
_active: DeepTelemetryRecorder | None = None


def register(recorder: DeepTelemetryRecorder) -> None:
    global _active
    with _registry_lock:
        _registry.append(recorder)
        _active = recorder


def current() -> DeepTelemetryRecorder | None:
    with _registry_lock:
        return _active


def shadow_contract_opt_in_active() -> bool:
    """Whether the LIVE run carries the run-scoped passive-observation opt-in.

    Lock-free read of the single per-run recorder reference (assigned once,
    after construction, under ``_registry_lock``), so it is safe in hot gates
    and in forked children that inherited the parent's registry. ``False`` when
    no run recorder exists — the off path, or a spawned child BEFORE the product
    initializer hands it the run's activation spec. Never a stale activation.
    """
    recorder = _active
    return bool(getattr(recorder, "shadow_contract_opt_in", False))


def active_attempt_id() -> str | None:
    """Lock-free attempt id of the live run recorder (``None`` when there is none).

    Used by a freshly started pooled worker to decide whether it ALREADY holds
    this run's recorder (parent / forked child / thread). Lock-free on purpose:
    a forked child must not touch an inherited registry lock at startup.
    """
    recorder = _active
    if recorder is None:
        return None
    return str(getattr(recorder, "attempt_id", "")) or None


def attach_run_activation(spec: Any) -> DeepTelemetryRecorder | None:
    """Attach THIS process to an already-open run attempt (spawn-safe handoff).

    ``spec`` is the small plain-picklable diagnostic dict the authorized parent
    dispatch transported through the EXISTING worker initializer: ``output_dir``
    (the run output directory), ``attempt_id``, optional
    ``run_id``/``run_id_reason``/``pass_label`` and the run-scoped
    ``shadow_contract_opt_in`` flag. No recorder object, lock, array, science
    fact or environment value travels here.

    Reuse rules (safe for parent / fork / thread / spawn):

    * a live recorder for the SAME attempt (parent process, forked child that
      inherited the registry, or a pooled thread) is returned untouched — no
      second writer, no registry reset, no duplicate run_start;
    * otherwise one bounded recorder is created for the SAME attempt identity
      with ``pid_scoped=True`` (its own ``events-<pid>.jsonl``), so it can never
      append to the parent's files;
    * a different attempt id never reuses the previous recorder.

    A spawned cell worker reaches this through the product worker initializer
    (``_init_stack_worker`` -> ``_install_worker_deep_telemetry``), the only
    caller that supplies a spec in a process without an inherited registry.

    Returns ``None`` on any problem (observer never fatal).
    """
    try:
        if not isinstance(spec, Mapping):
            return None
        attempt_id = str(spec.get("attempt_id") or "")
        root_dir = spec.get("output_dir")
        if not attempt_id or not root_dir:
            return None
        with _registry_lock:
            existing = _active
            if existing is not None and str(getattr(existing, "attempt_id", "")) == attempt_id:
                return existing
        recorder = DeepTelemetryRecorder(
            root_dir,
            attempt_id=attempt_id,
            run_id=spec.get("run_id"),
            run_id_reason=spec.get("run_id_reason"),
            pass_label=spec.get("pass_label"),
            shadow_contract_opt_in=bool(spec.get("shadow_contract_opt_in")),
            pid_scoped=True,
        )
        register(recorder)
        return recorder
    except Exception:  # noqa: BLE001 - observer never fatal
        return None


def close_all(reason: str = TOKEN_RUN_EXIT) -> None:
    """Boundedly close every registered recorder (idempotent per recorder)."""
    global _active
    with _registry_lock:
        recorders = list(_registry)
        _active = None
        _registry.clear()
    for recorder in recorders:
        try:
            recorder.close(reason)
        except Exception:  # noqa: BLE001 - observer never fatal
            pass
