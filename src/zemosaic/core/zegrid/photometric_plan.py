"""ZM-550-M1 — frozen per-acquisition photometric plan contract (Pass-2).

Implements the immutable, content-addressed photometric plan contract and the
Pass-2 consumption interface that turns a predetermined plan into a
:class:`FixedNormalization` for :func:`run_canonical_stack_streaming`.

M1 scope: this module only CONSUMES imposed plans (``global_graph`` /
``hybrid_two_pass``). It does NOT implement the Pass-1 solvers that produce
them (those are out of scope for M1). ``legacy`` is the only strategy that does
not use :class:`PhotometricPlan`.

The plan is content-addressed by SHA-256 over a strict JSON encoding (no pickle;
``NaN`` is encoded as the explicit string ``"NaN"``). A plan is bound to a
source binding digest so checkpoint resume detects any plan contamination.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from zemosaic.core.canonical_stacking import CanonicalStackValidationError
from zemosaic.core.canonical_streaming import (
    FixedNormalization,
    FrameExclusion,
    subset_fixed_normalization,
)
from zemosaic.core.zegrid.run_store import atomic_write_bytes, canonical_json
from zemosaic.core.zegrid.tile_checkpoints import source_binding_digest
from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PHOTOMETRIC_PLAN_SCHEMA = "zegrid-photometric-plan-v1"
PHOTOMETRIC_PLAN_VERSION = "1"

PHOTOMETRIC_STRATEGY_LEGACY = "legacy"
PHOTOMETRIC_STRATEGY_GLOBAL_GRAPH = "global_graph"
PHOTOMETRIC_STRATEGY_HYBRID_TWO_PASS = "hybrid_two_pass"

PHOTOMETRIC_STRATEGIES = ("legacy", "global_graph", "hybrid_two_pass")
PLAN_STRATEGIES = ("global_graph", "hybrid_two_pass")

PROVENANCE_KINDS = ("imposed_synthetic", "solved_global_graph", "solved_hybrid_two_pass")

FORBIDDEN_EXECUTION_PROVENANCE_KEYS = frozenset({
    "nx", "ny", "layout", "tile_px", "tile_size",
    "ram_budget_bytes", "vram_budget_bytes", "column_batch", "workers",
    "cells_in_flight",
})

ADMISSION_ADMITTED = "admitted"
ADMISSION_EXCLUDED_NORMALIZATION = "excluded_normalization"
ADMISSION_EXCLUDED_WEIGHTING = "excluded_weighting"
ADMISSION_EXCLUDED_DISCONNECTED = "excluded_disconnected"
ADMISSION_EXCLUDED_ZERO_SUPPORT = "excluded_zero_support"

ADMISSION_STATUSES = (
    ADMISSION_ADMITTED,
    ADMISSION_EXCLUDED_NORMALIZATION,
    ADMISSION_EXCLUDED_WEIGHTING,
    ADMISSION_EXCLUDED_DISCONNECTED,
    ADMISSION_EXCLUDED_ZERO_SUPPORT,
)

COMPONENT_POLICY_REFUSE = "refuse"
COMPONENT_POLICY_SELECT = "select_component"
COMPONENT_POLICIES = (COMPONENT_POLICY_REFUSE, COMPONENT_POLICY_SELECT)

MIN_PHOTOMETRIC_COMMON_PX = 256

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PhotometricPlanError(CanonicalStackValidationError):
    """Base class for photometric plan contract errors."""


class PhotometricPlanValidationError(PhotometricPlanError):
    """Raised when a photometric plan violates the frozen v1 contract."""


class DisconnectedPhotometricPlanError(PhotometricPlanError):
    """Raised when a plan cannot be consumed as a single connected component."""


class PhotometricPlanIntegrityError(PhotometricPlanError):
    """Raised when a persisted plan fails its integrity (SHA-256) check."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_real_number(value: Any) -> bool:
    """True for int/float that is not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_rgb_triplet(value: Any, what: str) -> tuple[float, float, float]:
    """Validate a 3-tuple of real numbers that are never +/-inf (NaN allowed)."""
    if not isinstance(value, tuple) or len(value) != 3:
        raise PhotometricPlanValidationError(
            f"{what} must be a 3-tuple, got {value!r}"
        )
    out = []
    for v in value:
        if not _is_real_number(v):
            raise PhotometricPlanValidationError(
                f"{what} components must be real numbers (not bool), got {value!r}"
            )
        fv = float(v)
        if math.isinf(fv):
            raise PhotometricPlanValidationError(
                f"{what} must never be +/-inf, got {value!r}"
            )
        out.append(fv)
    return (out[0], out[1], out[2])


def _check_forbidden_keys(obj: Any) -> None:
    """Reject any forbidden execution key, top-level or nested in a dict."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key in FORBIDDEN_EXECUTION_PROVENANCE_KEYS:
                raise PhotometricPlanValidationError(
                    f"provenance contains forbidden execution key {key!r}"
                )
            _check_forbidden_keys(val)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_forbidden_keys(item)


# NaN is encoded as the explicit string "NaN" (strict JSON rejects bare NaN).
def _encode_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return value
    if isinstance(value, dict):
        return {str(k): _encode_value(val) for k, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_value(item) for item in value]
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, str) and value == "NaN":
        return float("nan")
    if isinstance(value, dict):
        return {k: _decode_value(val) for k, val in value.items()}
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    return value


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"strict JSON: invalid constant {constant!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AcquisitionPhotometricEntry:
    """One acquisition's frozen photometric entry in a plan."""

    frame_id: str
    admission_status: str
    offset_rgb: tuple[float, float, float]
    scale_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    weight: float = 0.0
    valid_support_px: int = 0
    common_support_px: int | None = None
    uncertainty_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    component_id: str | None = None
    noise_resolution_ds: int = 1
    exclusion_detail: str = ""


@dataclass(frozen=True)
class PhotometricPlan:
    """Frozen per-acquisition photometric plan (content-addressed by SHA-256)."""

    strategy: str
    entries: tuple[AcquisitionPhotometricEntry, ...]
    provenance: Mapping[str, Any]
    channels: int = 3
    schema: str = PHOTOMETRIC_PLAN_SCHEMA
    version: str = PHOTOMETRIC_PLAN_VERSION


# ---------------------------------------------------------------------------
# Strict validation
# ---------------------------------------------------------------------------

def validate_photometric_plan(plan: PhotometricPlan) -> PhotometricPlan:
    """Strictly validate a :class:`PhotometricPlan` against the frozen v1 contract.

    Returns the plan unchanged on success; raises
    :class:`PhotometricPlanValidationError` on any violation.
    """
    # 1. schema / version
    if plan.schema != PHOTOMETRIC_PLAN_SCHEMA or plan.version != PHOTOMETRIC_PLAN_VERSION:
        raise PhotometricPlanValidationError(
            f"plan schema/version must be {PHOTOMETRIC_PLAN_SCHEMA!r}/"
            f"{PHOTOMETRIC_PLAN_VERSION!r}, got {plan.schema!r}/{plan.version!r}"
        )

    # 2. strategy must be a plan strategy ("legacy" does not use PhotometricPlan)
    if not isinstance(plan.strategy, str) or plan.strategy not in PLAN_STRATEGIES:
        raise PhotometricPlanValidationError(
            f"plan.strategy must be one of {PLAN_STRATEGIES}, got {plan.strategy!r}"
        )

    # 3. channels must be a plain int == 3 (reject bool)
    if type(plan.channels) is not int or plan.channels != 3:
        raise PhotometricPlanValidationError(
            f"plan.channels must be int 3 (RGB v1), got {type(plan.channels).__name__}={plan.channels!r}"
        )

    # 4. entries: non-empty tuple, unique non-empty string frame ids
    if not isinstance(plan.entries, tuple) or len(plan.entries) < 1:
        raise PhotometricPlanValidationError(
            "plan.entries must be a non-empty tuple"
        )
    seen_frame_ids: set[str] = set()
    for e in plan.entries:
        if not isinstance(e.frame_id, str) or not e.frame_id:
            raise PhotometricPlanValidationError(
                f"entry frame_id must be a non-empty str, got {e.frame_id!r}"
            )
        if e.frame_id in seen_frame_ids:
            raise PhotometricPlanValidationError(
                f"duplicate frame_id in plan.entries: {e.frame_id!r}"
            )
        seen_frame_ids.add(e.frame_id)

    # 5. provenance: Mapping with required keys
    if not isinstance(plan.provenance, Mapping):
        raise PhotometricPlanValidationError(
            f"plan.provenance must be a Mapping, got {type(plan.provenance).__name__}"
        )
    prov = plan.provenance
    if prov.get("kind") not in PROVENANCE_KINDS:
        raise PhotometricPlanValidationError(
            f"provenance['kind'] must be one of {PROVENANCE_KINDS}, got {prov.get('kind')!r}"
        )
    for key in ("source_aggregate_sha256", "parameters_sha256", "masks_sha256"):
        val = prov.get(key)
        if not isinstance(val, str) or not val:
            raise PhotometricPlanValidationError(
                f"provenance[{key!r}] must be a non-empty str, got {val!r}"
            )
    rel_phot = prov.get("relative_photometry_sha256")
    if rel_phot is not None and (not isinstance(rel_phot, str) or not rel_phot):
        raise PhotometricPlanValidationError(
            "provenance['relative_photometry_sha256'] must be None or a non-empty str"
        )

    # 6. execution/layout separation guard (top-level or nested dict)
    _check_forbidden_keys(prov)

    # 7. kind vs strategy consistency
    kind = prov["kind"]
    if kind == "solved_global_graph" and plan.strategy != "global_graph":
        raise PhotometricPlanValidationError(
            f"provenance kind 'solved_global_graph' requires strategy 'global_graph', "
            f"got {plan.strategy!r}"
        )
    if kind == "solved_hybrid_two_pass" and plan.strategy != "hybrid_two_pass":
        raise PhotometricPlanValidationError(
            f"provenance kind 'solved_hybrid_two_pass' requires strategy 'hybrid_two_pass', "
            f"got {plan.strategy!r}"
        )

    # 8. per-entry rules
    for e in plan.entries:
        # admission status
        if e.admission_status not in ADMISSION_STATUSES:
            raise PhotometricPlanValidationError(
                f"entry {e.frame_id!r} admission_status {e.admission_status!r} not in "
                f"{ADMISSION_STATUSES}"
            )

        # RGB triplets: real numbers, never +/-inf (NaN allowed generically)
        offset_rgb = _validate_rgb_triplet(e.offset_rgb, f"entry {e.frame_id!r} offset_rgb")
        scale_rgb = _validate_rgb_triplet(e.scale_rgb, f"entry {e.frame_id!r} scale_rgb")
        uncertainty_rgb = _validate_rgb_triplet(
            e.uncertainty_rgb, f"entry {e.frame_id!r} uncertainty_rgb"
        )

        # valid_support_px: plain int >= 0 (reject bool)
        if type(e.valid_support_px) is not int or e.valid_support_px < 0:
            raise PhotometricPlanValidationError(
                f"entry {e.frame_id!r} valid_support_px must be a plain int >= 0, "
                f"got {type(e.valid_support_px).__name__}={e.valid_support_px!r}"
            )

        # noise_resolution_ds: plain int >= 1 (reject bool)
        if type(e.noise_resolution_ds) is not int or e.noise_resolution_ds < 1:
            raise PhotometricPlanValidationError(
                f"entry {e.frame_id!r} noise_resolution_ds must be a plain int >= 1, "
                f"got {type(e.noise_resolution_ds).__name__}={e.noise_resolution_ds!r}"
            )

        # common_support_px: None or plain int >= 0 (reject bool)
        if e.common_support_px is not None:
            if type(e.common_support_px) is not int or e.common_support_px < 0:
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} common_support_px must be None or a plain int >= 0, "
                    f"got {type(e.common_support_px).__name__}={e.common_support_px!r}"
                )

        # weight: real, finite, >= 0
        if (not isinstance(e.weight, (int, float)) or isinstance(e.weight, bool)
                or not math.isfinite(float(e.weight)) or float(e.weight) < 0.0):
            raise PhotometricPlanValidationError(
                f"entry {e.frame_id!r} weight must be a finite real >= 0, got {e.weight!r}"
            )

        norm_calibrated = e.admission_status in (
            ADMISSION_ADMITTED, ADMISSION_EXCLUDED_WEIGHTING,
        )
        if norm_calibrated:
            # All 3 offset_rgb finite
            if not all(math.isfinite(float(v)) for v in offset_rgb):
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} offset_rgb must be finite when "
                    f"admission_status is {e.admission_status!r}"
                )
            # All 3 scale_rgb MUST be exact (1.0, 1.0, 1.0)
            if not all(float(v) == 1.0 for v in scale_rgb):
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} scale_rgb must be exactly (1.0, 1.0, 1.0) "
                    f"for additive sky_mean compatibility, got {scale_rgb!r}"
                )
            # All 3 uncertainty_rgb finite and >= 0
            if not all(math.isfinite(float(v)) and float(v) >= 0.0 for v in uncertainty_rgb):
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} uncertainty_rgb must be finite and >= 0"
                )
            # component_id MUST be non-empty str
            if not isinstance(e.component_id, str) or not e.component_id:
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} component_id must be a non-empty str on a "
                    f"norm-calibrated entry, got {e.component_id!r}"
                )
            # common_support_px must be int >= MIN_PHOTOMETRIC_COMMON_PX unless imposed_synthetic
            if kind != "imposed_synthetic":
                if (type(e.common_support_px) is not int
                        or e.common_support_px < MIN_PHOTOMETRIC_COMMON_PX):
                    raise PhotometricPlanValidationError(
                        f"entry {e.frame_id!r} common_support_px must be an int >= "
                        f"{MIN_PHOTOMETRIC_COMMON_PX} for kind {kind!r}, got "
                        f"{e.common_support_px!r}"
                    )

        if e.admission_status == ADMISSION_ADMITTED:
            if float(e.weight) <= 0.0:
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} admitted weight must be > 0"
                )
            if e.valid_support_px < 1:
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} admitted valid_support_px must be >= 1"
                )
            if e.noise_resolution_ds != 1:
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} admitted noise_resolution_ds must be 1"
                )

        if e.admission_status != ADMISSION_ADMITTED:
            if float(e.weight) != 0.0:
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} excluded weight must be == 0.0"
                )

        if e.admission_status in (
            ADMISSION_EXCLUDED_NORMALIZATION,
            ADMISSION_EXCLUDED_DISCONNECTED,
            ADMISSION_EXCLUDED_ZERO_SUPPORT,
        ):
            if not all(math.isnan(float(v)) for v in offset_rgb):
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} offset_rgb must be NaN for {e.admission_status!r}"
                )
            if not all(math.isnan(float(v)) for v in scale_rgb):
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} scale_rgb must be NaN for {e.admission_status!r}"
                )
            if not all(math.isnan(float(v)) for v in uncertainty_rgb):
                raise PhotometricPlanValidationError(
                    f"entry {e.frame_id!r} uncertainty_rgb must be NaN for {e.admission_status!r}"
                )
            if e.admission_status == ADMISSION_EXCLUDED_ZERO_SUPPORT:
                if e.valid_support_px != 0:
                    raise PhotometricPlanValidationError(
                        f"entry {e.frame_id!r} excluded_zero_support valid_support_px must be 0"
                    )

    return plan


# ---------------------------------------------------------------------------
# Scientific identity & JSON persistence
# ---------------------------------------------------------------------------

def plan_scientific_dict(plan: PhotometricPlan) -> dict:
    """Canonical JSON-safe dict of a plan (NaN -> \"NaN\" string)."""
    plan = validate_photometric_plan(plan)
    entries = []
    for e in plan.entries:
        entries.append({
            "frame_id": e.frame_id,
            "admission_status": e.admission_status,
            "offset_rgb": _encode_value([float(v) for v in e.offset_rgb]),
            "scale_rgb": _encode_value([float(v) for v in e.scale_rgb]),
            "weight": float(e.weight),
            "valid_support_px": int(e.valid_support_px),
            "common_support_px": None if e.common_support_px is None else int(e.common_support_px),
            "uncertainty_rgb": _encode_value([float(v) for v in e.uncertainty_rgb]),
            "component_id": e.component_id,
            "noise_resolution_ds": int(e.noise_resolution_ds),
            "exclusion_detail": e.exclusion_detail,
        })
    return {
        "schema": plan.schema,
        "version": plan.version,
        "strategy": plan.strategy,
        "channels": plan.channels,
        "provenance": _encode_value(dict(plan.provenance)),
        "entries": entries,
    }


def plan_sha256(plan: PhotometricPlan) -> str:
    """Content SHA-256 of a validated plan (strict JSON bytes)."""
    return hashlib.sha256(canonical_json(plan_scientific_dict(plan))).hexdigest()


def plan_identity_section(plan: PhotometricPlan) -> dict:
    """Durable identity section bound into a science config / source binding."""
    plan = validate_photometric_plan(plan)
    prov = plan.provenance
    return {
        "schema": plan.schema,
        "version": plan.version,
        "strategy": plan.strategy,
        "plan_sha256": plan_sha256(plan),
        "source_aggregate_sha256": str(prov["source_aggregate_sha256"]),
        "parameters_sha256": str(prov["parameters_sha256"]),
        "masks_sha256": str(prov["masks_sha256"]),
        "relative_photometry_sha256": prov.get("relative_photometry_sha256"),
    }


def build_plan_science_config(base_config: MiniTileScienceConfig, plan: PhotometricPlan) -> MiniTileScienceConfig:
    """Bind a validated plan into a science config (sky_mean normalization)."""
    plan = validate_photometric_plan(plan)
    if base_config.normalization != "sky_mean":
        raise PhotometricPlanValidationError(
            f"build_plan_science_config requires normalization='sky_mean', got "
            f"{base_config.normalization!r}"
        )
    # Double-application guard: relative_photometry factor must match the plan's.
    rp = base_config.relative_photometry
    plan_rp_sha = plan.provenance.get("relative_photometry_sha256")
    if rp is None:
        if plan_rp_sha is not None:
            raise PhotometricPlanValidationError(
                "plan carries relative_photometry_sha256 but base_config.relative_photometry is None"
            )
    else:
        if not isinstance(rp, Mapping) or not isinstance(rp.get("sha256"), str) or not rp.get("sha256"):
            raise PhotometricPlanValidationError(
                "base_config.relative_photometry must carry a non-empty 'sha256' string"
            )
        if plan_rp_sha != rp["sha256"]:
            raise PhotometricPlanValidationError(
                "plan relative_photometry_sha256 does not match base_config relative_photometry sha256"
            )
    return dataclasses.replace(base_config, photometric_strategy=plan.strategy,
                               photometric_plan=plan_identity_section(plan))


def build_plan_source_binding(base_binding: Mapping[str, Any], plan: PhotometricPlan) -> str:
    """Attach a plan identity section to a caller's binding copy and return its digest."""
    plan = validate_photometric_plan(plan)
    merged = dict(base_binding)
    merged["photometric_plan"] = plan_identity_section(plan)
    return source_binding_digest(merged)


def save_photometric_plan(path: str | Path, plan: PhotometricPlan) -> str:
    """Validate, digest, and atomically write a plan (strict JSON, no NaN tokens)."""
    plan = validate_photometric_plan(plan)
    digest = plan_sha256(plan)
    payload = {"plan": plan_scientific_dict(plan), "plan_sha256": digest}
    data = canonical_json(payload)
    p = Path(path)
    atomic_write_bytes(p, data, tmp_dir=p.parent)
    return digest


def load_photometric_plan(path: str | Path) -> PhotometricPlan:
    """Read a plan strictly, validate, and confirm its stored SHA-256."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=_reject_json_constant)
    if not isinstance(data, dict) or "plan" not in data or "plan_sha256" not in data:
        raise PhotometricPlanIntegrityError(
            f"persisted plan payload is missing 'plan'/'plan_sha256' in {p}"
        )
    stored_digest = data["plan_sha256"]
    if not isinstance(stored_digest, str) or not stored_digest:
        raise PhotometricPlanIntegrityError(
            f"persisted plan_sha256 is invalid in {p}"
        )
    plan = _reconstruct_plan(data["plan"])
    validate_photometric_plan(plan)
    computed = plan_sha256(plan)
    if computed != stored_digest:
        raise PhotometricPlanIntegrityError(
            f"plan SHA-256 mismatch in {p}: stored {stored_digest} != computed {computed}"
        )
    return plan


def _reconstruct_plan(data: Any) -> PhotometricPlan:
    if not isinstance(data, dict):
        raise PhotometricPlanIntegrityError("persisted 'plan' is not an object")
    decoded = _decode_value(data)
    try:
        entries = tuple(_entry_from_dict(ed) for ed in decoded.get("entries", []))
        return PhotometricPlan(
            strategy=decoded["strategy"],
            entries=entries,
            provenance=decoded["provenance"],
            channels=int(decoded["channels"]),
            schema=decoded["schema"],
            version=decoded["version"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PhotometricPlanIntegrityError(
            f"malformed persisted photometric plan: {exc}"
        ) from exc


def _entry_from_dict(ed: dict) -> AcquisitionPhotometricEntry:
    try:
        return AcquisitionPhotometricEntry(
            frame_id=ed["frame_id"],
            admission_status=ed["admission_status"],
            offset_rgb=tuple(_decode_rgb(ed["offset_rgb"])),
            scale_rgb=tuple(_decode_rgb(ed["scale_rgb"])),
            weight=ed["weight"],
            valid_support_px=ed["valid_support_px"],
            common_support_px=ed["common_support_px"],
            uncertainty_rgb=tuple(_decode_rgb(ed["uncertainty_rgb"])),
            component_id=ed["component_id"],
            noise_resolution_ds=ed["noise_resolution_ds"],
            exclusion_detail=ed["exclusion_detail"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise PhotometricPlanIntegrityError(
            f"malformed persisted photometric plan: {exc}"
        ) from exc


def _decode_rgb(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) != 3:
        raise PhotometricPlanIntegrityError("persisted RGB triplet is invalid")
    return [float(_decode_value(v)) for v in value]


# ---------------------------------------------------------------------------
# Pass-2 consumption interface
# ---------------------------------------------------------------------------

def plan_to_fixed_normalization(
    plan: PhotometricPlan,
    *,
    component_policy: str = COMPONENT_POLICY_REFUSE,
    target_component_id: str | None = None,
) -> tuple[FixedNormalization, tuple[str, ...]]:
    """Convert a validated plan into a :class:`FixedNormalization` (Pass-2).

    No local re-estimation, no <256 local cut, layout-independent. The returned
    gauge carries the predetermined coefficients/weights verbatim.
    """
    plan = validate_photometric_plan(plan)

    if component_policy not in COMPONENT_POLICIES:
        raise PhotometricPlanValidationError(
            f"component_policy must be one of {COMPONENT_POLICIES}, got {component_policy!r}"
        )

    admitted_components = sorted({
        e.component_id for e in plan.entries
        if e.admission_status == ADMISSION_ADMITTED and e.component_id is not None
    })
    has_disconnected_exclusions = any(
        e.admission_status == ADMISSION_EXCLUDED_DISCONNECTED for e in plan.entries
    )

    if component_policy == COMPONENT_POLICY_REFUSE:
        if target_component_id is not None:
            raise PhotometricPlanValidationError(
                "target_component_id requires component_policy='select_component'"
            )
        if has_disconnected_exclusions or len(admitted_components) > 1:
            raise DisconnectedPhotometricPlanError(
                "photometric plan is disconnected or multi-component under "
                f"component_policy='refuse' (admitted={admitted_components}, "
                f"has_disconnected_exclusions={has_disconnected_exclusions})"
            )
        if len(admitted_components) == 0:
            raise PhotometricPlanValidationError(
                "photometric plan has no admitted acquisitions"
            )
        selected_comp = admitted_components[0]
    else:  # COMPONENT_POLICY_SELECT
        if not isinstance(target_component_id, str) or not target_component_id:
            raise PhotometricPlanValidationError(
                "select_component requires a non-empty target_component_id"
            )
        if target_component_id not in admitted_components:
            raise DisconnectedPhotometricPlanError(
                f"target_component_id {target_component_id!r} has no admitted "
                f"acquisitions (available: {admitted_components})"
            )
        selected_comp = target_component_id

    n = len(plan.entries)
    c = 3
    frame_ids = tuple(e.frame_id for e in plan.entries)
    coefficients = np.full((n, c, 2), np.nan, dtype=np.float64)
    norm_active = np.zeros((n,), dtype=bool)
    weight_active = np.zeros((n,), dtype=bool)
    raw_weights = np.zeros((n,), dtype=np.float64)

    norm_exclusions: list[FrameExclusion] = []
    weight_exclusions: list[FrameExclusion] = []

    reason_map = {
        ADMISSION_EXCLUDED_NORMALIZATION: "plan_excluded_normalization",
        ADMISSION_EXCLUDED_DISCONNECTED: "disconnected_component",
        ADMISSION_EXCLUDED_ZERO_SUPPORT: "zero_valid_support",
        ADMISSION_EXCLUDED_WEIGHTING: "disconnected_component",
    }

    for i, e in enumerate(plan.entries):
        if e.admission_status == ADMISSION_ADMITTED and e.component_id == selected_comp:
            norm_active[i] = True
            weight_active[i] = True
            raw_weights[i] = float(e.weight)
            coefficients[i, :, 0] = np.asarray(e.scale_rgb, dtype=np.float64)
            coefficients[i, :, 1] = np.asarray(e.offset_rgb, dtype=np.float64)
        elif e.admission_status == ADMISSION_ADMITTED and e.component_id != selected_comp:
            norm_exclusions.append(FrameExclusion(
                index=i, stage="normalization", reason="disconnected_component",
                detail=f"component={e.component_id} != {selected_comp}",
            ))
        elif e.admission_status == ADMISSION_EXCLUDED_WEIGHTING and e.component_id == selected_comp:
            norm_active[i] = True
            weight_active[i] = False
            raw_weights[i] = 0.0
            coefficients[i, :, 0] = np.asarray(e.scale_rgb, dtype=np.float64)
            coefficients[i, :, 1] = np.asarray(e.offset_rgb, dtype=np.float64)
            weight_exclusions.append(FrameExclusion(
                index=i, stage="weighting", reason="plan_excluded_weighting",
                detail=e.exclusion_detail,
            ))
        else:
            norm_exclusions.append(FrameExclusion(
                index=i, stage="normalization",
                reason=reason_map[e.admission_status],
                detail=e.exclusion_detail,
            ))

    norm_exclusions.sort(key=lambda ex: ex.index)
    weight_exclusions.sort(key=lambda ex: ex.index)
    exclusions = tuple(norm_exclusions + weight_exclusions)

    max_w = float(np.max(raw_weights[weight_active]))
    weights = np.where(weight_active, raw_weights / max_w, 0.0)
    reference_index = int(np.argmax(np.where(weight_active, weights, -np.inf)))

    fixed = FixedNormalization(
        reference_index=reference_index,
        coefficients=np.ascontiguousarray(coefficients),
        norm_active=norm_active,
        weights=weights,
        weight_active=weight_active,
        exclusions=exclusions,
        frame_ids=frame_ids,
    )
    return fixed, frame_ids


def resolve_plan_cell_normalization(
    fixed: FixedNormalization,
    global_frame_ids: Sequence[str],
    cell_frame_ids: Sequence[str],
) -> tuple[FixedNormalization | None, str, str | None]:
    """Resolve the cell-local fixed normalization from a plan gauge.

    Never fabricates ``b = 0``: a cell with zero weight-active contributors
    returns ``(None, "empty", ...)`` and the caller must treat it as a hole.
    """
    if not isinstance(fixed, FixedNormalization):
        raise PhotometricPlanValidationError(
            f"fixed must be a FixedNormalization, got {type(fixed).__name__}"
        )
    if len(cell_frame_ids) == 0:
        return (None, "empty", "no_cell_contributors")

    norm_cell_ids = [str(fid) for fid in cell_frame_ids]
    if len(set(norm_cell_ids)) != len(norm_cell_ids):
        raise PhotometricPlanValidationError(
            "cell_frame_ids contains duplicate frame_id entries (double counting forbidden)"
        )

    gidx = {str(fid): i for i, fid in enumerate(global_frame_ids)}
    for fid in cell_frame_ids:
        if str(fid) not in gidx:
            raise PhotometricPlanValidationError(
                f"cell frame {fid!r} is not present in the global gauge frame order"
            )

    if not any(
        bool(fixed.weight_active[gidx[str(fid)]]) for fid in cell_frame_ids
    ):
        return (None, "empty", "no_admitted_plan_frames_in_cell")

    cell_fixed = subset_fixed_normalization(
        fixed, list(global_frame_ids), list(cell_frame_ids),
        require_identity_reference=False,
    )
    return (cell_fixed, "ok", None)
