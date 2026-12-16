"""ZM-ZEGRID-PROGRESS-A1 P3 — weighted, honest progress model (stdlib only).

Display / observability only. This module changes no science, backend, routing,
planning, grid, storage, ETA model or history. It turns the measured ZeGrid
workload (per-cell ``N x patch_area``) plus validated unique cell IDs, observed
intra-cell activity and comparable phase costs into a representative progress
fraction.

Design rules (approved P3 model):

* The ZeGrid stacking unit is ``W_i = N_i * patch_area_px`` (the same unit the
  existing ETA uses), never a cell count. If every identity and N is known but
  areas are incomplete, the WHOLE stack explicitly falls back to N
  (contributions), never mixed units. Unknown identities / N or a zero total
  never divide: they surface reliable units + waiting / fallback.
* Validated credit is by TRUE cell IDs from the verified plan (unique set, no
  offsets or prefix inference). Duplicates, retries, shrink, activity->commit
  replacement never cumulate. Activity credit applies only to non-validated
  active cells and is capped strictly below completion (never a full fraction
  before validation). Attribution errors are explicit, never invented.
* Global progress is budgeted from the start with comparable phase costs in
  seconds (priors selected by the existing fail-closed ETA service + observed
  monotonic stage times). Without usable comparable history it falls back to
  explicit RELATIVE work units (non-temporal, labelled, never mixed with
  seconds, no new magic 95%). An imported/restored gauge has zero computation
  cost; its verification is measured once and used as its seconds cost, never
  the historical compute prior. If global cannot be estimated the model shows
  the weighted stacking fraction only and reports global progress as pending;
  it never fabricates a global percent.
* Recalibration is monotonic (display floor). Non-terminal progress is capped
  below 100 (so even one-decimal rounding cannot reach 100); only explicit
  terminal success reaches 100. Failure/cancel freeze the display immutably.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # stdlib-only fallback cost shares (documented non-temporal work shares)
    from .eta_service import ZEGRID_COST_MODEL as _FALLBACK_WORK_SHARES
except Exception:  # pragma: no cover - defensive import guard
    _FALLBACK_WORK_SHARES = {
        "zegrid:setup": 1.0,
        "zegrid:layout": 8.0,
        "zegrid:gauge": 16.0,
        "zegrid:per_cell_stack": 50.0,
        "zegrid:assembly": 4.0,
        "zegrid:finalize": 1.0,
    }

P3_SCHEMA = "zemosaic-zegrid-weighted-progress-v1"
STACK_UNIT_PX = "stack_work_px"
STACK_UNIT_CONTRIB = "stack_contributions"
TERMINAL_CAP_PCT = 99.0
ACTIVE_FRACTION_CAP = 0.99
#: Explicit two-pass proxy: preparation/write and reduction are two
#: contribution-pixel passes assumed to carry the SAME volume when both are
#: measured. This is a work proxy, never a duration/ETA estimate. A pass that
#: has not started/completed contributes 0; no pass alone ever reaches 1.0.
WRITE_PASS_SHARE = 0.5
REDUCE_PASS_SHARE = 0.5

ZEGRID_STAGE_ORDER = (
    "zegrid:setup",
    "zegrid:layout",
    "zegrid:gauge",
    "zegrid:per_cell_stack",
    "zegrid:assembly",
    "zegrid:finalize",
)
STACK_STAGE_POSITION = ZEGRID_STAGE_ORDER.index("zegrid:per_cell_stack")
GAUGE_MODES = ("imported", "restored", "computed")
GAUGE_IMPORTED_MODES = ("imported", "restored")


def _int_or_none(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
    except Exception:
        return None
    return None


def _float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def build_stack_workload_from_rows(rows: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Build the measured per-cell stack workload from rows.

    Each row is ``{"cell_id": str|None, "n": int|None, "area": int|None}``.
    Returns a plain JSON-serialisable dict consumed by the GUI model and tests.
    """
    row_list: List[Mapping[str, Any]] = list(rows or [])
    counts = {
        "cells": 0,
        "identities_known": 0,
        "n_known": 0,
        "area_known": 0,
        "zero_work": 0,
    }
    if not row_list:
        return {
            "schema": P3_SCHEMA,
            "unit": None,
            "cells": {},
            "total": 0,
            "reliable": False,
            "fallback": None,
            "reason": "no_cells",
            "counts": counts,
        }

    clean: List[Dict[str, Any]] = []
    seen: set = set()
    identity_bad = False
    n_bad = False
    area_bad = False
    for row in row_list:
        counts["cells"] += 1
        if not isinstance(row, Mapping):
            identity_bad = True
            n_bad = True
            area_bad = True
            continue
        cid = row.get("cell_id")
        if not isinstance(cid, str) or not cid.strip():
            identity_bad = True
        else:
            cid = cid.strip()
            if cid in seen:
                identity_bad = True
            seen.add(cid)
            counts["identities_known"] += 1
        n_val = _int_or_none(row.get("n"))
        if n_val is None or n_val < 0:
            n_bad = True
            n_val = None
        else:
            counts["n_known"] += 1
        area_val = _int_or_none(row.get("area"))
        if area_val is None or area_val <= 0:
            area_bad = True
            area_val = None
        else:
            counts["area_known"] += 1
        clean.append({"cell_id": cid, "n": n_val, "area": area_val})

    if identity_bad or n_bad:
        return {
            "schema": P3_SCHEMA,
            "unit": None,
            "cells": {},
            "total": 0,
            "reliable": False,
            "fallback": None,
            "reason": "identity_or_contributions_unknown",
            "counts": counts,
        }

    if area_bad:
        unit = STACK_UNIT_CONTRIB
        fallback = "areas_incomplete"
        weights = {row["cell_id"]: int(row["n"]) for row in clean}
    else:
        unit = STACK_UNIT_PX
        fallback = None
        weights = {
            row["cell_id"]: int(row["n"]) * int(row["area"]) for row in clean
        }
    total = int(sum(weights.values()))
    zero_work = sum(1 for w in weights.values() if w == 0)
    counts["zero_work"] = int(zero_work)
    reliable = total > 0
    return {
        "schema": P3_SCHEMA,
        "unit": unit,
        "cells": weights if reliable else {},
        "total": int(total),
        "reliable": bool(reliable),
        "fallback": fallback,
        "reason": None if reliable else "zero_total",
        "counts": counts,
    }


def build_stack_workload_from_ctxs(cell_ctxs: Iterable[Any]) -> Dict[str, Any]:
    """Extract workloads from the engine's final-bundle ``cell_ctxs``.

    Mirrors the existing ETA workload semantics: identity = ``cell.cell_id``,
    N = ``len(mem.patch_ids)``, area = ``patch.patch.width * height``. No FITS
    read, no array access, best-effort on malformed entries (which make the
    workload unreliable instead of guessing).
    """
    rows: List[Dict[str, Any]] = []
    for ctx in cell_ctxs or []:
        try:
            _row, _col, cell, patch, mem = ctx
        except Exception:
            rows.append({"cell_id": None, "n": None, "area": None})
            continue
        cid = getattr(cell, "cell_id", None)
        n_val = None
        try:
            patch_ids = getattr(mem, "patch_ids", None)
            if patch_ids is not None:
                n_val = len(patch_ids)
        except Exception:
            n_val = None
        area_val = None
        try:
            width = int(patch.patch.width)
            height = int(patch.patch.height)
            if width > 0 and height > 0:
                area_val = width * height
        except Exception:
            area_val = None
        rows.append({"cell_id": cid, "n": n_val, "area": area_val})
    return build_stack_workload_from_rows(rows)


def _row_pair(
    row: Mapping[str, Any],
    name: str,
    current_key: Optional[str] = None,
    total_key: Optional[str] = None,
) -> Optional[Tuple[int, int]]:
    """Read a P2 pair ``[current, total]`` first, then scalar fallbacks.

    P2 activity rows carry real pairs ``frame``/``block``/``tile`` and scalar
    counters (``frame_current``/``frame_total``, ``extent_current/total``...).
    Pair values are authoritative; scalars are the documented legacy/direct
    shape. Invalid or non-positive totals return ``None`` (not comparable).
    """
    value = row.get(name)
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        cur = _int_or_none(value[0])
        total = _int_or_none(value[1])
        if (
            cur is not None and total is not None
            and total > 0 and 0 <= cur <= total
        ):
            return (int(cur), int(total))
    cur_key = current_key or f"{name}_current"
    tot_key = total_key or f"{name}_total"
    cur = _int_or_none(row.get(cur_key))
    total = _int_or_none(row.get(tot_key))
    if (
        cur is not None and total is not None
        and total > 0 and 0 <= cur <= total
    ):
        return (int(cur), int(total))
    return None


def _micro_fraction(row: Mapping[str, Any]) -> Optional[float]:
    pair = _row_pair(
        row, "micro_block", "micro_block_current", "micro_block_total"
    )
    if pair is None:
        return None
    cur, total = pair
    return max(0.0, min(1.0, cur / float(total)))


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _combine_two_pass(write_fraction: float, reduce_fraction: float) -> float:
    combined = (
        WRITE_PASS_SHARE * _clip01(write_fraction)
        + REDUCE_PASS_SHARE * _clip01(reduce_fraction)
    )
    return max(0.0, min(ACTIVE_FRACTION_CAP, combined))


def activity_pass_fractions(
    row: Mapping[str, Any],
    write_fraction: float = 0.0,
    reduce_fraction: float = 0.0,
) -> Tuple[float, float, str]:
    """Update the two independent pass fractions from ONE activity row.

    Returns ``(write_fraction, reduce_fraction, layout_mode)``.

    * **A1 extent layout** (``extent_current/extent_total`` present):
      write counter uses written contributions per extent:
      ``((extent - 1) + written_in_extent / N) / extent_total``; an extent
      merely STARTED before any frame credits only the proven previous extents
      (``(extent - 1) / E``, zero for extent 1). Reduction blocks are numbered
      GLOBALLY across all extents: when block ``b`` is started,
      ``((b - 1) + micro_completed_in_block / micro_total) / block_total``;
      micro counts are treated as completed micro-blocks. A started block with
      no micro counter credits only the completed blocks ``(b - 1) / B``.
      A reduce row for extent ``e`` proves that extent ``e``'s write finished
      (``e / E``), never more.
    * **Streaming tile layout** (``tile_current/tile_total``, no extent):
      write/reduce alternate per tile. The tile pair is 1-based; a tile
      STARTED credits only completed previous tiles. During write,
      ``((tile - 1) + written_frames / N) / tile_total``; during reduce, the
      proven write for that tile is ``tile / tile_total`` and block counters
      are completed blocks within that tile:
      ``((tile - 1) + blocks_completed / blocks_total) / tile_total``.
    * **Plain layout** (no extent/tile): write uses the frame pair ratio;
      reduction uses conservative started-block semantics ``(b - 1 + micro) /
      B``. Unknown/incomparable metrics leave the proven fraction unchanged.
    * **cache / phase1 / finalize**: these phases never by themselves credit a
      pass; write/reduce stays at the proven fraction. Cache alone is not the
      stack work and the end of writing is not the whole cell.
    """
    w = _clip01(write_fraction)
    r = _clip01(reduce_fraction)
    if not isinstance(row, Mapping):
        return w, r, "unknown"
    phase = str(row.get("phase") or "").strip().lower()
    extent = _row_pair(row, "extent", "extent_current", "extent_total")
    tile = _row_pair(row, "tile", "tile_current", "tile_total")
    frame = _row_pair(row, "frame", "frame_current", "frame_total")
    block = _row_pair(row, "block", "block_current", "block_total")
    micro = _micro_fraction(row)

    if phase in ("cache", "phase1", "finalize", ""):
        mode = "extent" if extent is not None else (
            "tile" if tile is not None else "unknown"
        )
        return w, r, mode

    if extent is not None:
        e, e_total = extent
        e = max(1, min(int(e), int(e_total)))
        if phase == "write":
            completed_extents = e - 1
            within = 0.0
            if frame is not None:
                cur, total = frame
                within = _clip01(cur / float(total))
            w = max(w, _clip01((completed_extents + within) / float(e_total)))
        elif phase == "reduce":
            # Reducing extent e proves write extent e is finished.
            w = max(w, _clip01(e / float(e_total)))
            if block is not None:
                b, b_total = block
                b = max(0, min(int(b), int(b_total)))
                completed_blocks = max(0, b - 1)
                micro_frac = 0.0 if micro is None else _clip01(micro)
                if b <= 0:
                    progress_blocks = 0.0
                else:
                    progress_blocks = completed_blocks + micro_frac
                r = max(r, _clip01(progress_blocks / float(b_total)))
        return w, r, "extent"

    if tile is not None:
        t, t_total = tile
        t = max(1, min(int(t), int(t_total)))
        if phase == "write":
            completed_tiles = t - 1
            within = 0.0
            if frame is not None:
                cur, total = frame
                within = _clip01(cur / float(total))
            w = max(w, _clip01((completed_tiles + within) / float(t_total)))
        elif phase == "reduce":
            # Reducing tile t proves write tile t is finished.
            w = max(w, _clip01(t / float(t_total)))
            if block is not None:
                b, b_total = block
                # Streaming block_probe reports completed blocks within tile.
                within_blocks = _clip01(b / float(b_total))
                r = max(
                    r,
                    _clip01(((t - 1) + within_blocks) / float(t_total)),
                )
        return w, r, "tile"

    # Plain/unknown layout: no extent/tile indices to prove bands.
    if phase == "write":
        if frame is not None:
            cur, total = frame
            w = max(w, _clip01(cur / float(total)))
        return w, r, "plain"
    if phase == "reduce":
        if block is not None:
            b, b_total = block
            b = max(0, min(int(b), int(b_total)))
            completed_blocks = max(0, b - 1)
            micro_frac = 0.0 if micro is None else _clip01(micro)
            r = max(
                r,
                _clip01((completed_blocks + micro_frac) / float(b_total)),
            )
        return w, r, "plain"
    return w, r, "unknown"


def activity_measured_fraction(row: Mapping[str, Any]) -> Optional[float]:
    """Stateless two-pass proxy fraction for ONE fresh active row.

    Kept as a pure convenience helper for tests/callers that need one row in
    isolation: the model itself keeps the proven write and reduce passes
    separately across interleaved bands. Returns ``None`` for phases with no
    new measurable pass metric (keep the proven fraction).
    """
    if not isinstance(row, Mapping):
        return None
    phase = str(row.get("phase") or "").strip().lower()
    if phase not in ("write", "reduce"):
        return None
    w, r, _mode = activity_pass_fractions(row, 0.0, 0.0)
    return _combine_two_pass(w, r)


def _sanitize_workload(payload: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    unit = payload.get("unit")
    if unit not in (None, STACK_UNIT_PX, STACK_UNIT_CONTRIB):
        return None
    reliable = payload.get("reliable")
    if not isinstance(reliable, bool):
        return None
    if reliable and unit not in (STACK_UNIT_PX, STACK_UNIT_CONTRIB):
        return None
    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, Mapping):
        return None
    weights: Dict[str, int] = {}
    for key, value in raw_cells.items():
        if not isinstance(key, str) or not key.strip():
            return None
        w = _int_or_none(value)
        if w is None or w < 0:
            return None
        if key in weights:
            return None
        weights[key] = int(w)
    total = int(sum(weights.values()))
    claimed_total = _int_or_none(payload.get("total"))
    if reliable:
        if claimed_total is None or claimed_total != total or total <= 0:
            return None
    fallback = payload.get("fallback")
    if fallback is not None and not isinstance(fallback, str):
        return None
    reason = payload.get("reason")
    if reason is not None and not isinstance(reason, str):
        return None
    return {
        "schema": P3_SCHEMA,
        "unit": unit,
        "cells": weights,
        "total": total,
        "reliable": reliable,
        "fallback": fallback,
        "reason": reason,
        "counts": dict(payload.get("counts") or {}),
    }


def _same_workload(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return (
        a.get("unit") == b.get("unit")
        and a.get("reliable") == b.get("reliable")
        and a.get("total") == b.get("total")
        and dict(a.get("cells") or {}) == dict(b.get("cells") or {})
    )


class WeightedProgressModel:
    """Deterministic state for P3 weighted progress (no Qt, no IO)."""

    def __init__(self) -> None:
        self.reset()

    # -- lifecycle ----------------------------------------------------------

    def reset(self) -> None:
        self._contract_active = False
        self._contract_disabled = False
        self._workload: Optional[Dict[str, Any]] = None
        self._plan_conflict = False
        self._invalid_workload = False
        self._validated: set = set()
        self._pending_base_ids: List[str] = []
        self._pending_commit_ids: List[str] = []
        self._attribution_unreliable = False
        # Current active tracks (write/reduce proven separately across bands)
        # and persistent per-cell bounds (last accepted generation/attempt/seq
        # so stale attempts/generations can never resurrect after removal).
        self._active_tracks: Dict[str, Dict[str, Any]] = {}
        self._activity_bounds: Dict[str, Dict[str, Any]] = {}
        self._active_fractions: Dict[str, float] = {}
        self._gauge_mode: Optional[str] = None
        self._gauge_verification_s: Optional[float] = None
        self._gauge_conflict = False
        self._stage_fractions: Dict[str, float] = {}
        self._stage_started: Dict[str, Optional[float]] = {}
        self._observed_seconds: Dict[str, float] = {}
        self._active_stage_id: Optional[str] = None
        self._last_position = -1
        self._stack_completed = False
        self._priors: Dict[str, float] = {}
        self._priors_comparable = 0
        self._cost_selection_ready = False
        self._terminal: Optional[str] = None
        self._terminal_result: Optional[Dict[str, Any]] = None
        self._last_result: Optional[Dict[str, Any]] = None
        # ONE monotonic floor for the displayed global percent across ALL
        # cost dimensions once a global percent has been published. The
        # initial cost-selection gate still prevents any floor BEFORE the
        # first selection; after publication no rescale or dimension switch
        # (relative <-> seconds) may make the displayed global percent drop.
        self._pct_floor: float = 0.0

    @property
    def active(self) -> bool:
        return bool(self._contract_active)

    @property
    def contract_disabled(self) -> bool:
        return bool(self._contract_disabled)

    @property
    def cost_selection_ready(self) -> bool:
        return bool(self._cost_selection_ready)

    @property
    def terminal(self) -> Optional[str]:
        return self._terminal

    @property
    def validated_ids(self) -> frozenset:
        return frozenset(self._validated)

    @property
    def workload(self) -> Optional[Dict[str, Any]]:
        return self._workload

    @property
    def gauge_mode(self) -> Optional[str]:
        return self._gauge_mode

    @property
    def priors_dimension(self) -> Optional[str]:
        return "seconds" if self._priors else None

    # -- structured facts ---------------------------------------------------

    def apply_fact(self, payload: Mapping[str, Any]) -> bool:
        """Apply one structured P3 fact. Returns True if state changed."""
        if not isinstance(payload, Mapping):
            return False
        if self._terminal is not None:
            return False
        kind = str(payload.get("kind") or "").strip().lower()
        if not kind:
            return False
        schema = payload.get("schema")
        if schema not in (None, "", P3_SCHEMA):
            return False
        if kind not in (
            "run_start",
            "contract",
            "workload",
            "validated_base",
            "commit",
            "gauge",
        ):
            return False
        if kind == "contract":
            available = payload.get("available")
            if available is False:
                self._contract_active = False
                self._contract_disabled = True
                self._terminal_result = None
                self._last_result = None
                self._active_tracks = {}
                self._active_fractions = {}
                return True
            if available is True:
                if self._contract_disabled:
                    return False
                self._contract_active = True
                return True
            return False
        if self._contract_disabled:
            return False
        self._contract_active = True
        if kind == "run_start":
            return True
        if kind == "workload":
            sanitized = _sanitize_workload(payload)
            if sanitized is None:
                self._contract_active = True
                self._invalid_workload = True
                return True
            if self._workload is None:
                self._workload = sanitized
                self._apply_pending()
                return True
            if self._workload.get("reliable"):
                if not _same_workload(self._workload, sanitized):
                    self._plan_conflict = True
                return True
            if sanitized.get("reliable"):
                # First unreliable plan may be replaced by a later reliable one.
                self._workload = sanitized
                self._invalid_workload = False
                self._apply_pending()
                return True
            if not _same_workload(self._workload, sanitized):
                self._plan_conflict = True
            return True
        if kind == "validated_base":
            raw_ids = payload.get("cell_ids")
            if not isinstance(raw_ids, (list, tuple)):
                self._attribution_unreliable = True
                return True
            ids: List[str] = []
            for item in raw_ids:
                if not isinstance(item, str) or not item.strip():
                    self._attribution_unreliable = True
                    continue
                cid = item.strip()
                if cid not in ids:
                    ids.append(cid)
            if self._plan_ready():
                self._credit_ids(ids, base=True)
            else:
                for cid in ids:
                    if cid not in self._pending_base_ids:
                        self._pending_base_ids.append(cid)
            return True
        if kind == "commit":
            cid = payload.get("cell_id")
            if not isinstance(cid, str) or not cid.strip():
                self._attribution_unreliable = True
                return True
            cid = cid.strip()
            if self._plan_ready():
                self._credit_ids([cid], base=False)
            else:
                if cid not in self._pending_commit_ids:
                    self._pending_commit_ids.append(cid)
            return True
        if kind == "gauge":
            mode = str(payload.get("mode") or "").strip().lower()
            if mode not in GAUGE_MODES:
                return True
            verification = payload.get("verification_seconds")
            verification_f = None
            if verification is not None:
                verification_f = _float_or_none(verification)
                if verification_f is None or verification_f < 0.0:
                    return True
            if mode in GAUGE_IMPORTED_MODES and verification is None:
                # Imported/restored verification is measured once; a missing
                # measurement stays pending (never a historical compute prior).
                self._gauge_mode = mode
                self._gauge_verification_s = None
                return True
            if self._gauge_mode is None:
                self._gauge_mode = mode
                self._gauge_verification_s = verification_f
                return True
            if self._gauge_mode == mode and self._gauge_verification_s == verification_f:
                return False
            if self._gauge_mode != mode:
                self._gauge_conflict = True
            return True
        return False

    def _plan_ready(self) -> bool:
        return bool(
            isinstance(self._workload, Mapping)
            and self._workload.get("reliable")
            and not self._plan_conflict
            and not self._invalid_workload
        )

    def _credit_ids(self, ids: Sequence[str], *, base: bool) -> None:
        if not self._plan_ready():
            return
        weights = self._workload.get("cells") or {}
        for cid in ids:
            if cid not in weights:
                # True IDs only: an unknown attribution is explicit and never
                # invents a plan weight.
                self._attribution_unreliable = True
                continue
            if cid not in self._validated:
                self._validated.add(cid)
            self._active_fractions.pop(cid, None)
            self._active_tracks.pop(cid, None)

    def _apply_pending(self) -> None:
        if not self._plan_ready():
            return
        pending = list(self._pending_base_ids)
        self._pending_base_ids = []
        if pending:
            self._credit_ids(pending, base=True)
        commits = list(self._pending_commit_ids)
        self._pending_commit_ids = []
        if commits:
            self._credit_ids(commits, base=False)

    # -- stage / priors / activity -----------------------------------------

    def set_priors(
        self,
        priors: Optional[Mapping[str, Any]],
        comparable: int = 0,
        *,
        selection_ready: bool = True,
    ) -> None:
        clean: Dict[str, float] = {}
        if isinstance(priors, Mapping):
            for key in ZEGRID_STAGE_ORDER:
                value = _float_or_none(priors.get(key))
                if value is not None and value > 0.0:
                    clean[key] = value
        self._priors = clean
        try:
            self._priors_comparable = max(0, int(comparable or 0))
        except (TypeError, ValueError):
            self._priors_comparable = 0
        self._cost_selection_ready = bool(selection_ready)

    def observe_stage(
        self,
        stage_id: str,
        fraction: float,
        position: Optional[int] = None,
        *,
        now: Optional[float] = None,
    ) -> None:
        if self._terminal is not None:
            return
        normalized = str(stage_id or "")
        if normalized not in ZEGRID_STAGE_ORDER:
            return
        if position is None:
            position = ZEGRID_STAGE_ORDER.index(normalized)
        try:
            position = int(position)
        except (TypeError, ValueError):
            return
        if position < 0 or position >= len(ZEGRID_STAGE_ORDER):
            return
        if position < self._last_position:
            return  # stale earlier-phase event never regresses P3 state
        now_f = _float_or_none(now)
        if position > self._last_position:
            for idx in range(0, position):
                prior_id = ZEGRID_STAGE_ORDER[idx]
                self._stage_fractions[prior_id] = 1.0
            if position > STACK_STAGE_POSITION:
                self._stack_completed = True
            if (
                self._active_stage_id is not None
                and now_f is not None
                and self._stage_started.get(self._active_stage_id) is not None
                and position > self._last_position
            ):
                elapsed = max(
                    0.0,
                    now_f - float(self._stage_started[self._active_stage_id]),
                )
                self._observed_seconds[self._active_stage_id] = max(
                    float(self._observed_seconds.get(self._active_stage_id, 0.0)),
                    elapsed,
                )
            self._stage_started.setdefault(normalized, now_f)
            self._active_stage_id = normalized
            self._last_position = position
        else:
            self._stage_started.setdefault(normalized, now_f)
            if self._active_stage_id != normalized:
                self._active_stage_id = normalized
        try:
            frac = float(fraction)
        except (TypeError, ValueError):
            return
        if not math.isfinite(frac):
            return
        frac = max(0.0, min(1.0, frac))
        self._stage_fractions[normalized] = max(
            float(self._stage_fractions.get(normalized, 0.0)), frac
        )

    def update_activity_rows(self, rows: Iterable[Mapping[str, Any]]) -> None:
        """Replace the current active-cell rows (validated cells excluded).

        Passes are tracked independently per cell and kept across interleaved
        A1 extend/reduce bands. New attempt or generation resets that cell's
        sequence bound and active credit (no cumulation); stale attempts,
        generations and decreasing sequences are ignored.
        """
        if self._terminal is not None:
            return
        rows = list(rows or [])
        if not self._plan_ready():
            self._active_fractions = {}
            self._active_tracks = {}
            return
        weights = self._workload.get("cells") or {}
        present: set = set()
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            cid = row.get("cell_id")
            if not isinstance(cid, str) or not cid.strip():
                continue
            cid = cid.strip()
            state = str(row.get("state") or "RUNNING").upper()
            if state and state != "RUNNING":
                continue
            if cid in self._validated:
                continue
            if cid not in weights:
                # Activity for an unknown cell: explicit attribution fallback,
                # never invented credit.
                self._attribution_unreliable = True
                continue
            generation = _int_or_none(row.get("generation"))
            attempt = _int_or_none(row.get("attempt"))
            seq = _int_or_none(row.get("sample_seq"))
            bound = self._activity_bounds.get(cid) or {}
            prev_gen = bound.get("generation")
            prev_attempt = bound.get("attempt")
            prev_seq = bound.get("seq")
            # Freshness priority: GENERATION > ATTEMPT > SEQUENCE.
            # A higher generation starts its OWN attempt/sequence/credit
            # bounds even when its attempt number is lower than the previous
            # generation's; an older generation is rejected first.
            if (
                generation is not None
                and prev_gen is not None
                and generation < prev_gen
            ):
                # Stale older generation never credits or resurrects, even if
                # its attempt/sequence numbers are higher.
                continue
            gen_changed = (
                generation is not None
                and prev_gen is not None
                and generation > prev_gen
            )
            if gen_changed:
                identity_changed = True
                new_gen = int(generation)
                # Generation owns fresh bounds: do NOT inherit an older
                # attempt or sequence from the prior generation.
                new_attempt = attempt if attempt is not None else None
                new_seq = int(seq) if seq is not None else None
            else:
                if (
                    attempt is not None
                    and prev_attempt is not None
                    and attempt < prev_attempt
                ):
                    # Same generation: stale attempt never credits.
                    continue
                att_changed = (
                    attempt is not None
                    and prev_attempt is not None
                    and attempt > prev_attempt
                )
                identity_changed = bool(att_changed)
                if (
                    seq is not None
                    and prev_seq is not None
                    and not identity_changed
                    and seq < prev_seq
                ):
                    # Decreasing sequence of the SAME generation/attempt.
                    continue
                new_gen = (
                    generation if generation is not None else prev_gen
                )
                new_attempt = (
                    attempt if attempt is not None else prev_attempt
                )
                if seq is not None:
                    if identity_changed or prev_seq is None:
                        new_seq = int(seq)
                    else:
                        new_seq = max(int(prev_seq), int(seq))
                else:
                    new_seq = None if identity_changed else prev_seq
            track = self._active_tracks.get(cid)
            if track is None or identity_changed:
                # New attempt/generation: reset both pass credits and sequence
                # bound (no cumulation of the previous attempt).
                track = {
                    "write_fraction": 0.0,
                    "reduce_fraction": 0.0,
                    "fraction": 0.0,
                    "mode": "unknown",
                }
            self._activity_bounds[cid] = {
                "generation": new_gen,
                "attempt": new_attempt,
                "seq": new_seq,
            }
            w, r, mode = activity_pass_fractions(
                row,
                float(track.get("write_fraction", 0.0)),
                float(track.get("reduce_fraction", 0.0)),
            )
            track["write_fraction"] = float(w)
            track["reduce_fraction"] = float(r)
            track["mode"] = str(mode)
            track["fraction"] = float(_combine_two_pass(w, r))
            self._active_tracks[cid] = track
            present.add(cid)
        if rows and not present:
            # Every row was stale/invalid: keep the currently active proven
            # credit rather than dropping it on a rejected sample.
            return
        self._active_fractions = {
            cid: float(track["fraction"])
            for cid, track in self._active_tracks.items()
            if cid in present and cid not in self._validated
        }

    # -- computation --------------------------------------------------------

    def _stack_fraction_raw(self) -> Optional[float]:
        if not isinstance(self._workload, Mapping):
            return None
        if not self._workload.get("reliable"):
            return None
        if self._stack_completed:
            return 1.0
        weights = self._workload.get("cells") or {}
        total = float(self._workload.get("total") or 0)
        if total <= 0.0:
            return None
        validated_sum = 0.0
        for cid in self._validated:
            weight = weights.get(cid)
            if weight is not None:
                validated_sum += float(weight)
        active_sum = 0.0
        for cid, frac in self._active_fractions.items():
            if cid in self._validated:
                continue
            weight = weights.get(cid)
            if weight is None:
                continue
            active_sum += float(weight) * max(
                0.0, min(ACTIVE_FRACTION_CAP, float(frac))
            )
        return max(0.0, min(1.0, (validated_sum + active_sum) / total))

    def stack_fraction(self) -> Optional[float]:
        if not self._plan_ready():
            return None
        return self._stack_fraction_raw()

    def _gauge_seconds_cost(self) -> Optional[float]:
        if self._gauge_mode is None:
            return None
        if self._gauge_mode in GAUGE_IMPORTED_MODES:
            return self._gauge_verification_s
        if self._gauge_conflict:
            return None
        return None  # computed gauge uses prior/observed below

    def _stage_cost_seconds(self, stage_id: str) -> Optional[float]:
        if stage_id == "zegrid:gauge" and self._gauge_mode in GAUGE_IMPORTED_MODES:
            return self._gauge_seconds_cost()
        observed = _float_or_none(self._observed_seconds.get(stage_id))
        completed = (
            stage_id == "zegrid:per_cell_stack" and self._stack_completed
        ) or (
            self._stage_fractions.get(stage_id, 0.0) >= 1.0
        )
        if completed and observed is not None and observed > 0.0:
            return observed
        prior = _float_or_none(self._priors.get(stage_id))
        if prior is not None and prior > 0.0:
            return prior
        if completed and observed is not None and observed >= 0.0:
            return observed
        return None

    def _compute_live(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "active": bool(self._contract_active),
            "mode": "pending",
            "dimension": None,
            "global_percent": None,
            "stack_percent": None,
            "stack_fraction": None,
            "stack_reliable": False,
            "fallback": None,
            "gauge_mode": self._gauge_mode,
            "gauge_verification_seconds": self._gauge_verification_s,
            "terminal": None,
            "at_cap": False,
            "validated_count": len(self._validated),
            "priors_comparable": self._priors_comparable,
            "unit": None if self._workload is None else self._workload.get("unit"),
        }
        if not self._contract_active:
            return result
        if self._invalid_workload:
            result["fallback"] = "invalid_workload"
            return result
        if self._workload is None:
            result["fallback"] = "awaiting_workload"
            return result
        if not self._workload.get("reliable"):
            reason = self._workload.get("reason") or "workload_unreliable"
            result["fallback"] = reason
            return result
        if self._plan_conflict:
            raw_stack = self._stack_fraction_raw()
            if raw_stack is not None:
                result["stack_fraction"] = float(raw_stack)
                result["stack_percent"] = float(
                    min(TERMINAL_CAP_PCT, raw_stack * 100.0)
                )
                result["stack_reliable"] = True
                result["mode"] = "stack_only"
            result["fallback"] = "plan_conflict"
            return result
        stack_fraction = self.stack_fraction()
        if stack_fraction is None:
            result["fallback"] = "zero_total"
            return result
        result["stack_fraction"] = float(stack_fraction)
        # Pre-terminal display cap also covers stack-only mode (never a rounded
        # 100 % before explicit success).
        result["stack_percent"] = float(
            min(TERMINAL_CAP_PCT, stack_fraction * 100.0)
        )
        result["stack_reliable"] = True
        if self._workload.get("fallback"):
            # Explicit all-stack N fallback (areas incomplete), not mixed units.
            result["fallback"] = str(self._workload.get("fallback"))
        if self._attribution_unreliable or self._plan_conflict:
            result["fallback"] = (
                "attribution_unreliable"
                if self._attribution_unreliable
                else "plan_conflict"
            )
            result["mode"] = "stack_only"
            return result
        if self._gauge_mode is None:
            # Gauge mode unknown: wait for a gauge fact before claiming a global
            # budget (phase/units and stack progress remain visible).
            result["mode"] = "stack_only"
            result["fallback"] = "gauge_pending"
            return result
        if self._gauge_mode in GAUGE_IMPORTED_MODES:
            verification = self._gauge_verification_s
            if verification is None or verification < 0.0:
                result["mode"] = "stack_only"
                result["fallback"] = "gauge_verification_pending"
                return result
        elif self._gauge_conflict:
            result["mode"] = "stack_only"
            result["fallback"] = "gauge_conflict"
            return result
        if not self._cost_selection_ready:
            # Wait for the INITIAL cost selection on a complete ETA context
            # before publishing any global percent. This prevents a premature
            # relative floor (e.g. 14.0625 %) from blocking the seconds result
            # (e.g. 0.020987 %) that arrives on the real context/workload order.
            result["mode"] = "stack_only"
            result["fallback"] = "cost_selection_pending"
            return result

        # Phase fractions: weighted stack fraction replaces the cell-count
        # fraction; later-phase evidence marks the stack complete.
        fractions: Dict[str, float] = {}
        for stage_id in ZEGRID_STAGE_ORDER:
            if stage_id == "zegrid:per_cell_stack":
                fractions[stage_id] = (
                    1.0 if self._stack_completed else float(stack_fraction)
                )
            else:
                fractions[stage_id] = max(
                    0.0,
                    min(1.0, float(self._stage_fractions.get(stage_id, 0.0))),
                )

        # Dimension 1: comparable phase costs in seconds (priors + observed).
        costs_seconds: Dict[str, float] = {}
        seconds_ok = True
        for stage_id in ZEGRID_STAGE_ORDER:
            cost = self._stage_cost_seconds(stage_id)
            if cost is None or not math.isfinite(cost) or cost < 0.0:
                seconds_ok = False
                break
            if (
                stage_id == "zegrid:gauge"
                and self._gauge_mode in GAUGE_IMPORTED_MODES
            ):
                # zero computation is legitimate; only verification is measured
                pass
            elif cost <= 0.0:
                seconds_ok = False
                break
            costs_seconds[stage_id] = float(cost)
        total_seconds = sum(costs_seconds.values()) if seconds_ok else 0.0
        if seconds_ok and total_seconds > 0.0:
            dimension = "seconds"
            costs = costs_seconds
            total_cost = total_seconds
        else:
            # Dimension 2: explicit RELATIVE work units (non-temporal fallback).
            dimension = "relative"
            costs = {}
            for stage_id in ZEGRID_STAGE_ORDER:
                share = _float_or_none(_FALLBACK_WORK_SHARES.get(stage_id))
                if share is None or share <= 0.0:
                    share = 1.0
                if (
                    stage_id == "zegrid:gauge"
                    and self._gauge_mode in GAUGE_IMPORTED_MODES
                ):
                    # Imported/restored gauge has zero computation share; its
                    # measured verification stays a reported fact (not mixed).
                    share = 0.0
                costs[stage_id] = float(share)
            total_cost = sum(costs.values())
            if total_cost <= 0.0:
                result["mode"] = "stack_only"
                result["fallback"] = "no_global_cost"
                return result
            # Signal the explicit non-temporal fallback (visible, distinct from
            # seconds; never mixes dimensions).
            if result["fallback"] is None:
                result["fallback"] = "relative_no_history"
        raw_pct = (
            100.0
            * sum(costs[s] * fractions[s] for s in ZEGRID_STAGE_ORDER)
            / total_cost
        )
        raw_pct = max(0.0, min(TERMINAL_CAP_PCT, raw_pct))
        prev_floor = float(self._pct_floor)
        new_floor = max(prev_floor, raw_pct)
        self._pct_floor = new_floor
        display_pct = min(TERMINAL_CAP_PCT, new_floor)
        result["mode"] = "global"
        result["dimension"] = dimension
        result["global_percent"] = float(display_pct)
        result["at_cap"] = bool(display_pct >= TERMINAL_CAP_PCT - 1e-9)
        return result

    def evaluate(self, *, now: Optional[float] = None) -> Dict[str, Any]:
        """Return the immutable result snapshot for display/tests."""
        if self._terminal is not None and self._terminal_result is not None:
            snapshot = dict(self._terminal_result)
            snapshot["terminal"] = self._terminal
            return snapshot
        result = self._compute_live()
        self._last_result = dict(result)
        return result

    def mark_terminal(self, state: str) -> None:
        """Explicit terminal signal: success=100 only; fail/cancel immutable."""
        state = str(state or "").strip().lower()
        if state not in ("success", "fail", "cancel"):
            return
        if self._terminal is not None:
            return
        if state == "success":
            self._terminal = "success"
            snapshot = self._compute_live()
            snapshot["mode"] = "global"
            snapshot["dimension"] = snapshot.get("dimension") or "relative"
            snapshot["global_percent"] = 100.0
            snapshot["stack_percent"] = 100.0
            snapshot["stack_fraction"] = 1.0
            snapshot["at_cap"] = False
            snapshot["terminal"] = "success"
            self._terminal_result = snapshot
            return
        snapshot = (
            dict(self._last_result)
            if self._last_result is not None
            else self._compute_live()
        )
        snapshot["terminal"] = state
        self._terminal = state
        self._terminal_result = snapshot
