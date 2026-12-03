"""ZM-MEMORY-CONTRACT-P3B-SHADOW — passive, optional shadow observer of V1.

This module is a **passive, optional, non-blocking shadow observer**. It NEVER
decides: the current contract (``ram_contract`` + ``streaming`` + the scheduler)
remains the SOLE decision-maker. This module only recomputes, from the SAME
resource state and the SAME execution parameters, what the frozen offline
``memory_contract_v1`` would have predicted/decided, and records the comparison.

Hard invariants (enforced by design, proven by tests):

* **Pure / deterministic** — no I/O, no psutil, no CUDA, no product import.
  Every public entry point is a pure function of its inputs (stdlib only, plus
  :mod:`memory_contract_v1` and :mod:`ram_contract`).
* **Read-only** — it returns a NEW immutable comparison record; it never mutates
  the descriptor, the resource state, the current-contract decision facts, or any
  admission/reservation/execution/science value.
* **Default OFF** — :func:`shadow_contract_enabled` reads the explicit opt-in
  ``ZEMOSAIC_SHADOW_CONTRACT`` env switch; OFF adds only a single boolean check
  and no prediction, no log, no allocation, no import.
* **Frozen reference** — every record carries :data:`memory_contract_v1.
  MODEL_VERSION` and :data:`memory_contract_v1.COEFFICIENT_FINGERPRINT`, so a
  comparison is always traceable to the frozen V1 coefficients. V1 is never
  recalibrated here (any recalibration is a distinct V2).
* **Honest counterfactual** — a REFUSE(current) -> ACCEPT(V1) divergence is
  explicitly labelled ``not-experimentally-validated`` (no real execution exists
  to prove V1 right).
* **Strict calibration/validation separation** — every comparison carries a
  ``data_role`` (``calibration`` / ``validation`` / ``unknown``) and the four-way
  divergence table is computed PER ROLE so a later recalibration can never claim
  predictive success on data it already fitted.

V1 simulated decision rule (explicit + conservative)
----------------------------------------------------
V1 does not run the product admission controller. Its simulated decision applies
the SAME 90 % budget the current contract used to a conservative V1 host peak::

    v1_host_peak = consumer_bound_bytes
                   + (producer_owner_bytes  if prefetch_slots >= 1 else 0)

    v1_decision = ACCEPT iff v1_host_peak <= budget_bytes else REFUSE

* ``consumer_bound_bytes`` already includes the 340 MiB process baseline and
  reproduces the wired streaming bound byte-for-byte (see the V1 tests), so the
  same-budget comparison is apples-to-apples with the current contract's
  ``projected_host_peak_v1`` (``shared + stack_added`` == ``consumer_bound``).
* The producer owner (residual-unknown) is charged conservatively whenever
  ``prefetch_slots >= 1`` (assumes real producer/consumer coexistence), matching
  the current contract's projected rule.
* V1 does NOT model the current contract's ``prefetch_resident_per_slot`` term
  nor any VRAM; both gaps are recorded explicitly (``residual-unknown``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import memory_contract_v1 as mcv
from . import ram_contract as rcontract

__all__ = [
    "ENV_VAR",
    "shadow_contract_enabled",
    "DECISION_ACCEPT",
    "DECISION_REFUSE",
    "DECISIONS",
    "normalize_decision",
    "DIVERGENCE_ACCEPT_ACCEPT",
    "DIVERGENCE_ACCEPT_REFUSE",
    "DIVERGENCE_REFUSE_ACCEPT",
    "DIVERGENCE_REFUSE_REFUSE",
    "DIVERGENCES",
    "classify_divergence",
    "V1_VRAM_MODEL",
    "COUNTERFACTUAL_LABEL",
    "DATA_ROLE_CALIBRATION",
    "DATA_ROLE_VALIDATION",
    "DATA_ROLE_UNKNOWN",
    "DATA_ROLES",
    "normalize_data_role",
    "ResourceState",
    "CurrentDecisionFacts",
    "ShadowCellComparison",
    "DivergenceTable",
    "ReplayResult",
    "v1_host_peak_bytes",
    "v1_dominant_constraint",
    "qualification_summary",
    "compare_cell",
    "build_divergence_table",
    "telemetry_facts",
    "storage_profile_to_v1",
    "replay_manifest_comparisons",
    "load_replay_events",
]

ENV_VAR = "ZEMOSAIC_SHADOW_CONTRACT"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def shadow_contract_enabled() -> bool:
    """Whether the shadow observer is explicitly opted in (default OFF)."""
    return os.environ.get(ENV_VAR, "").strip().lower() in _TRUE_VALUES


# ---------------------------------------------------------------------------
# Closed vocabularies
# ---------------------------------------------------------------------------

DECISION_ACCEPT = "ACCEPT"
DECISION_REFUSE = "REFUSE"
DECISIONS = (DECISION_ACCEPT, DECISION_REFUSE)

DIVERGENCE_ACCEPT_ACCEPT = "ACCEPT/ACCEPT"
DIVERGENCE_ACCEPT_REFUSE = "ACCEPT/REFUSE"
DIVERGENCE_REFUSE_ACCEPT = "REFUSE/ACCEPT"
DIVERGENCE_REFUSE_REFUSE = "REFUSE/REFUSE"
DIVERGENCES = (
    DIVERGENCE_ACCEPT_ACCEPT,
    DIVERGENCE_ACCEPT_REFUSE,
    DIVERGENCE_REFUSE_ACCEPT,
    DIVERGENCE_REFUSE_REFUSE,
)

# V1 does not model device memory; this is the explicit honest token.
V1_VRAM_MODEL = "residual-unknown"

# The counterfactual label applied to REFUSE(current) -> ACCEPT(V1): there is no
# real execution to prove V1 right, so the divergence is never presented as
# experimentally validated.
COUNTERFACTUAL_LABEL = "not-experimentally-validated"

DATA_ROLE_CALIBRATION = "calibration"
DATA_ROLE_VALIDATION = "validation"
DATA_ROLE_UNKNOWN = "unknown"
DATA_ROLES = (DATA_ROLE_CALIBRATION, DATA_ROLE_VALIDATION, DATA_ROLE_UNKNOWN)


def normalize_decision(token) -> str:
    """Fail-closed decision normalization: only ACCEPT/REFUSE are valid."""
    if isinstance(token, str):
        t = token.strip().upper()
        if t in ("ACCEPT", "ACCEPTED", "ADMIT", "ADMITTED", "RESERVED"):
            return DECISION_ACCEPT
        if t in ("REFUSE", "REFUSED", "REJECT", "REJECTED"):
            return DECISION_REFUSE
        if t in DECISIONS:
            return t
    raise ValueError(
        f"decision must be one of ACCEPT/REFUSE, got {token!r}"
    )


def normalize_data_role(role) -> str:
    """Fail-closed data-role normalization (calibration/validation/unknown)."""
    if role is None:
        return DATA_ROLE_UNKNOWN
    if not isinstance(role, str):
        raise ValueError(f"data_role must be a string, got {type(role).__name__}")
    t = role.strip().lower()
    if t in ("calibration", "cal", "fit", "train"):
        return DATA_ROLE_CALIBRATION
    if t in ("validation", "val", "test", "holdout", "held_out", "held-out"):
        return DATA_ROLE_VALIDATION
    if t in ("unknown", "", "none"):
        return DATA_ROLE_UNKNOWN
    raise ValueError(f"unknown data_role {role!r} (expected {DATA_ROLES})")


def _require_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}={value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive, got {value}")
    return int(value)


def _require_nonneg_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}={value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return int(value)


def _optional_nonneg_int(value, name: str):
    if value is None:
        return None
    return _require_nonneg_int(value, name)


def classify_divergence(current_decision, v1_decision) -> str:
    """Map (current, v1) decisions onto the four-way divergence quadrant."""
    c = normalize_decision(current_decision)
    v = normalize_decision(v1_decision)
    if c == DECISION_ACCEPT and v == DECISION_ACCEPT:
        return DIVERGENCE_ACCEPT_ACCEPT
    if c == DECISION_ACCEPT and v == DECISION_REFUSE:
        return DIVERGENCE_ACCEPT_REFUSE
    if c == DECISION_REFUSE and v == DECISION_ACCEPT:
        return DIVERGENCE_REFUSE_ACCEPT
    return DIVERGENCE_REFUSE_REFUSE


# ---------------------------------------------------------------------------
# V1 prediction helpers (pure)
# ---------------------------------------------------------------------------

def v1_host_peak_bytes(prediction: mcv.MemoryContractV1) -> int:
    """The V1 admission-relevant host peak (documented, conservative).

    ``consumer_bound_bytes`` (which already includes the 340 MiB baseline) plus
    the ONE producer owner that coexists with the consumer when
    ``prefetch_slots >= 1``. At ``prefetch_slots == 0`` the producer is blocked
    during the stack, so no concurrent owner is charged (same as V1's own
    coexistence rule).
    """
    peak = int(prediction.consumer_bound_bytes)
    if int(prediction.descriptor.prefetch_slots) >= 1:
        peak += int(prediction.producer_owner_bytes)
    return int(peak)


def v1_dominant_constraint(prediction: mcv.MemoryContractV1) -> str:
    """The single largest component (binding component) of the V1 prediction."""
    largest = max(prediction.components, key=lambda c: int(c.bytes))
    return str(largest.name)


def _descriptor_to_dict(d: mcv.CellDescriptor) -> dict:
    """JSON-safe serialization of a V1 CellDescriptor (no method on the frozen type)."""
    return {
        "n_contributors": int(d.n_contributors),
        "patch_hw": [int(d.patch_hw[0]), int(d.patch_hw[1])],
        "tile_px": int(d.tile_px),
        "channels": int(d.channels),
        "storage_profile": str(d.storage_profile),
        "backend": str(d.backend),
        "cache_workers": int(d.cache_workers),
        "cells_in_flight": int(d.cells_in_flight),
        "prefetch_slots": int(d.prefetch_slots),
        "halo_px": int(d.halo_px),
    }


def qualification_summary(prediction: mcv.MemoryContractV1) -> dict:
    """Count of qualified / partially-qualified / residual-unknown components."""
    return {
        "qualified": sum(
            1 for c in prediction.components
            if c.qualification == mcv.QUALIFIED
        ),
        "partially_qualified": sum(
            1 for c in prediction.components
            if c.qualification == mcv.PARTIALLY_QUALIFIED
        ),
        "residual_unknown": sum(
            1 for c in prediction.components
            if c.qualification == mcv.RESIDUAL_UNKNOWN
        ),
    }


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResourceState:
    """The SAME resource state the current contract saw (read-only)."""

    raw_available_bytes: int
    budget_bytes: int
    margin_num: int
    margin_den: int
    vram_budget_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "raw_available_bytes",
            _require_positive_int(self.raw_available_bytes, "raw_available_bytes"),
        )
        object.__setattr__(
            self, "budget_bytes",
            _require_nonneg_int(self.budget_bytes, "budget_bytes"),
        )
        object.__setattr__(
            self, "margin_num",
            _require_nonneg_int(self.margin_num, "margin_num"),
        )
        object.__setattr__(
            self, "margin_den",
            _require_positive_int(self.margin_den, "margin_den"),
        )
        object.__setattr__(
            self, "vram_budget_bytes",
            _optional_nonneg_int(self.vram_budget_bytes, "vram_budget_bytes"),
        )

    def to_dict(self) -> dict:
        return {
            "raw_available_bytes": int(self.raw_available_bytes),
            "budget_bytes": int(self.budget_bytes),
            "margin_num": int(self.margin_num),
            "margin_den": int(self.margin_den),
            "vram_budget_bytes": (
                None if self.vram_budget_bytes is None else int(self.vram_budget_bytes)
            ),
        }


@dataclass(frozen=True)
class CurrentDecisionFacts:
    """The current contract's decision facts (copied in, never mutated)."""

    decision: str
    reservation_bytes: int | None = None
    reason: str | None = None
    vram_reservation_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision", normalize_decision(self.decision))
        object.__setattr__(
            self, "reservation_bytes",
            _optional_nonneg_int(self.reservation_bytes, "reservation_bytes"),
        )
        object.__setattr__(
            self, "vram_reservation_bytes",
            _optional_nonneg_int(self.vram_reservation_bytes, "vram_reservation_bytes"),
        )
        if self.reason is not None and not isinstance(self.reason, str):
            raise ValueError(f"reason must be a str or None, got {self.reason!r}")

    def to_dict(self) -> dict:
        return {
            "decision": str(self.decision),
            "reservation_bytes": (
                None if self.reservation_bytes is None else int(self.reservation_bytes)
            ),
            "reason": self.reason,
            "vram_reservation_bytes": (
                None
                if self.vram_reservation_bytes is None
                else int(self.vram_reservation_bytes)
            ),
        }


@dataclass(frozen=True)
class ShadowCellComparison:
    """One cell-level comparison: current contract vs frozen V1 (read-only)."""

    descriptor: mcv.CellDescriptor
    resource_state: ResourceState
    current: CurrentDecisionFacts
    v1: mcv.MemoryContractV1
    v1_decision: str
    v1_reservation_bytes: int
    v1_aggregate_bytes: int
    v1_dominant_constraint: str
    v1_decision_reason: str
    v1_vram_model: str
    current_vram_reservation_bytes: int | None
    qualification_summary: dict
    divergence: str
    counterfactual_label: str | None
    data_role: str = DATA_ROLE_UNKNOWN

    def to_dict(self) -> dict:
        return {
            "schema": "zemosaic-memory-contract-shadow-v1",
            "model_version": mcv.MODEL_VERSION,
            "coefficient_fingerprint": mcv.COEFFICIENT_FINGERPRINT,
            "data_role": str(self.data_role),
            "descriptor": _descriptor_to_dict(self.descriptor),
            "resource_state": self.resource_state.to_dict(),
            "current": self.current.to_dict(),
            "v1": {
                "consumer_bound_bytes": int(self.v1.consumer_bound_bytes),
                "producer_owned_bytes": int(self.v1.producer_owned_bytes),
                "producer_owner_bytes": int(self.v1.producer_owner_bytes),
                "global_bound_bytes": int(self.v1.global_bound_bytes),
                "coexistence_rule": self.v1.coexistence_rule,
            },
            "v1_decision": str(self.v1_decision),
            "v1_reservation_bytes": int(self.v1_reservation_bytes),
            "v1_aggregate_bytes": int(self.v1_aggregate_bytes),
            "v1_dominant_constraint": self.v1_dominant_constraint,
            "v1_decision_reason": self.v1_decision_reason,
            "v1_vram_model": self.v1_vram_model,
            "current_vram_reservation_bytes": (
                None
                if self.current_vram_reservation_bytes is None
                else int(self.current_vram_reservation_bytes)
            ),
            "qualification_summary": dict(self.qualification_summary),
            "divergence": str(self.divergence),
            "counterfactual_label": self.counterfactual_label,
        }


@dataclass(frozen=True)
class DivergenceTable:
    """The four-way divergence table (optionally split per data role)."""

    counts: dict
    by_role: dict
    total: int
    counterfactual_count: int

    def to_dict(self) -> dict:
        return {
            "schema": "zemosaic-memory-contract-shadow-divergence-v1",
            "model_version": mcv.MODEL_VERSION,
            "coefficient_fingerprint": mcv.COEFFICIENT_FINGERPRINT,
            "total": int(self.total),
            "counts": dict(self.counts),
            "by_role": {k: dict(v) for k, v in self.by_role.items()},
            "counterfactual_count": int(self.counterfactual_count),
            "counterfactual_label": COUNTERFACTUAL_LABEL,
        }


@dataclass(frozen=True)
class ReplayResult:
    """Offline replay output: comparisons + the role-separated divergence table."""

    run_id: str | None
    comparisons: tuple
    divergence_table: DivergenceTable

    def to_dict(self) -> dict:
        return {
            "schema": "zemosaic-memory-contract-shadow-replay-v1",
            "run_id": self.run_id,
            "comparisons": [c.to_dict() for c in self.comparisons],
            "divergence_table": self.divergence_table.to_dict(),
        }


# ---------------------------------------------------------------------------
# Core comparison (pure)
# ---------------------------------------------------------------------------

def compare_cell(
    descriptor,
    *,
    raw_available_bytes: int,
    budget_bytes: int,
    margin_num: int = rcontract.PLAN_FACTOR_NUM,
    margin_den: int = rcontract.PLAN_FACTOR_DEN,
    current_decision=DECISION_ACCEPT,
    current_reservation_bytes: int | None = None,
    current_reason: str | None = None,
    vram_budget_bytes: int | None = None,
    current_vram_reservation_bytes: int | None = None,
    data_role=DATA_ROLE_UNKNOWN,
) -> ShadowCellComparison:
    """Compute ONE cell-level shadow comparison (pure + deterministic).

    Reads the descriptor, the SAME resource state the current contract saw, and
    the current-contract decision facts; recomputes V1's prediction + simulated
    decision under the SAME budget/margin rule; returns an immutable comparison
    record. Nothing here mutates any input and nothing here decides.
    """
    d = descriptor if isinstance(descriptor, mcv.CellDescriptor) else mcv.CellDescriptor(
        **descriptor
    )
    resource = ResourceState(
        raw_available_bytes=raw_available_bytes,
        budget_bytes=budget_bytes,
        margin_num=margin_num,
        margin_den=margin_den,
        vram_budget_bytes=vram_budget_bytes,
    )
    current = CurrentDecisionFacts(
        decision=current_decision,
        reservation_bytes=current_reservation_bytes,
        reason=current_reason,
        vram_reservation_bytes=current_vram_reservation_bytes,
    )
    v1 = mcv.predict_memory(d)
    v1_peak = v1_host_peak_bytes(v1)
    v1_decision = (
        DECISION_ACCEPT if v1_peak <= resource.budget_bytes else DECISION_REFUSE
    )
    divergence = classify_divergence(current.decision, v1_decision)
    counterfactual = (
        COUNTERFACTUAL_LABEL
        if divergence == DIVERGENCE_REFUSE_ACCEPT
        else None
    )
    v1_reason = (
        f"v1_host_peak={v1_peak} > budget={resource.budget_bytes}"
        if v1_decision == DECISION_REFUSE
        else f"v1_host_peak={v1_peak} <= budget={resource.budget_bytes}"
    )
    return ShadowCellComparison(
        descriptor=d,
        resource_state=resource,
        current=current,
        v1=v1,
        v1_decision=v1_decision,
        v1_reservation_bytes=int(v1.consumer_bound_bytes),
        v1_aggregate_bytes=int(v1_peak),
        v1_dominant_constraint=v1_dominant_constraint(v1),
        v1_decision_reason=v1_reason,
        v1_vram_model=V1_VRAM_MODEL,
        current_vram_reservation_bytes=current.vram_reservation_bytes,
        qualification_summary=qualification_summary(v1),
        divergence=divergence,
        counterfactual_label=counterfactual,
        data_role=normalize_data_role(data_role),
    )


def build_divergence_table(comparisons: Iterable[ShadowCellComparison]) -> DivergenceTable:
    """Four-way divergence table over comparisons, split per data role.

    The per-role split enforces strict calibration/validation separation: a
    later recalibration can read its own calibration quadrant without ever
    claiming predictive success on validation (or unknown) data.
    """
    comps = list(comparisons)
    counts: dict = {d: 0 for d in DIVERGENCES}
    by_role: dict = {}
    counterfactual = 0
    for c in comps:
        counts[c.divergence] += 1
        by_role.setdefault(c.data_role, {d: 0 for d in DIVERGENCES})
        by_role[c.data_role][c.divergence] += 1
        if c.counterfactual_label is not None:
            counterfactual += 1
    return DivergenceTable(
        counts=counts,
        by_role=by_role,
        total=len(comps),
        counterfactual_count=counterfactual,
    )


# ---------------------------------------------------------------------------
# Deep-telemetry flattening (bounded scalar facts only)
# ---------------------------------------------------------------------------

def telemetry_facts(comparison: ShadowCellComparison, *, cell_id: str | None = None) -> dict:
    """Flatten one comparison into bounded scalar facts for deep telemetry.

    Only scalars (int/str/None/bool) are emitted; the tuple/component detail
    stays in :meth:`ShadowCellComparison.to_dict` (durable replay). This is the
    single source of the ``shadow_contract`` event field set.
    """
    d = comparison.descriptor
    return {
        "model_version": mcv.MODEL_VERSION,
        "coefficient_fingerprint": mcv.COEFFICIENT_FINGERPRINT,
        "data_role": comparison.data_role,
        "cell_id": (None if cell_id is None else str(cell_id)),
        "n_contributors": int(d.n_contributors),
        "patch_hw": f"{int(d.patch_hw[0])}x{int(d.patch_hw[1])}",
        "tile_px": int(d.tile_px),
        "storage_profile": str(d.storage_profile),
        "backend": str(d.backend),
        "cache_workers": int(d.cache_workers),
        "cells_in_flight": int(d.cells_in_flight),
        "prefetch_slots": int(d.prefetch_slots),
        "raw_available_bytes": int(comparison.resource_state.raw_available_bytes),
        "budget_bytes": int(comparison.resource_state.budget_bytes),
        "margin_num": int(comparison.resource_state.margin_num),
        "margin_den": int(comparison.resource_state.margin_den),
        "vram_budget_bytes": comparison.resource_state.vram_budget_bytes,
        "current_decision": comparison.current.decision,
        "current_reservation_bytes": comparison.current.reservation_bytes,
        "current_reason": comparison.current.reason,
        "current_vram_reservation_bytes": comparison.current_vram_reservation_bytes,
        "v1_decision": comparison.v1_decision,
        "v1_reservation_bytes": int(comparison.v1_reservation_bytes),
        "v1_aggregate_bytes": int(comparison.v1_aggregate_bytes),
        "v1_dominant_constraint": comparison.v1_dominant_constraint,
        "v1_decision_reason": comparison.v1_decision_reason,
        "v1_vram_model": comparison.v1_vram_model,
        "v1_producer_owned_bytes": int(comparison.v1.producer_owned_bytes),
        "v1_producer_owner_bytes": int(comparison.v1.producer_owner_bytes),
        "qualified_count": int(comparison.qualification_summary["qualified"]),
        "partially_qualified_count": int(
            comparison.qualification_summary["partially_qualified"]
        ),
        "residual_unknown_count": int(
            comparison.qualification_summary["residual_unknown"]
        ),
        "divergence": comparison.divergence,
        "counterfactual_label": comparison.counterfactual_label,
    }


# ---------------------------------------------------------------------------
# Offline replay (T4/T5) — manifest + deep-telemetry, never re-runs anything
# ---------------------------------------------------------------------------

# Provider type names (the truthful deep-observer vocabulary) used to
# disambiguate the AMBIGUOUS product ``bounded`` token. These mirror
# ``zemosaic_zegrid_mode._cell_provider_type_name`` without importing the
# product module (this module stays pure).
_WINDOWED_PROVIDER_HINTS = frozenset({
    "windowedcanonicalprovider", "windowed", "windowed_sources_v1",
    "source", "source_backed", "source-backed",
})
_BOUNDED_CACHE_PROVIDER_HINTS = frozenset({
    "boundedmemmapcanonicalprovider", "bounded_cache", "bounded-cache",
    "cache", "aligned", "aligned-cache", "aligned_cache",
})


def _disambiguate_bounded(provider_hint) -> str:
    """Resolve the ambiguous ``bounded`` product token from the frozen task /
    ``planned_provider`` fact (never a silent cache default).

    ``WindowedCanonicalProvider`` -> source-backed (``bounded_source``);
    ``BoundedMemmapCanonicalProvider`` -> aligned-cache (``bounded_cache``).
    An absent/unrecognised hint fails closed (raises) rather than guessing.
    """
    if provider_hint is None:
        raise ValueError(
            "ambiguous 'bounded' storage profile requires a provider/task fact "
            "(WindowedCanonicalProvider -> bounded_source, "
            "BoundedMemmapCanonicalProvider -> bounded_cache)"
        )
    token = str(provider_hint).strip().lower()
    if token in _WINDOWED_PROVIDER_HINTS:
        return mcv.STORAGE_BOUNDED_SOURCE
    if token in _BOUNDED_CACHE_PROVIDER_HINTS:
        return mcv.STORAGE_BOUNDED_CACHE
    raise ValueError(
        f"cannot disambiguate 'bounded' from provider/task fact {provider_hint!r}"
    )


def storage_profile_to_v1(profile, *, provider_hint=None) -> str:
    """Map a product storage-profile token onto the V1 closed vocabulary.

    * ``dense`` -> ``STORAGE_DENSE``;
    * ``bounded_source`` -> ``STORAGE_BOUNDED_SOURCE``;
    * ``bounded_cache`` -> ``STORAGE_BOUNDED_CACHE``;
    * the AMBIGUOUS product ``bounded`` (and its ``ooc`` aliases) is
      disambiguated ONLY via the frozen task / ``planned_provider`` fact
      (``WindowedCanonicalProvider`` -> source, ``BoundedMemmapCanonicalProvider``
      -> cache); a missing hint fails closed instead of silently defaulting to
      cache.
    """
    if profile is None:
        return mcv.STORAGE_DENSE
    token = str(profile).strip().lower()
    if token in ("dense", mcv.STORAGE_DENSE):
        return mcv.STORAGE_DENSE
    if token in (mcv.STORAGE_BOUNDED_SOURCE, "bounded_source"):
        return mcv.STORAGE_BOUNDED_SOURCE
    if token in (mcv.STORAGE_BOUNDED_CACHE, "bounded_cache"):
        return mcv.STORAGE_BOUNDED_CACHE
    if token in ("bounded", "ooc", "out-of-core", "out_of_core"):
        return _disambiguate_bounded(provider_hint)
    raise ValueError(f"unknown storage profile {profile!r}")


def _manifest_raw_budget(manifest: Mapping) -> tuple:
    """Extract (raw_available_bytes, budget_bytes, factor_num, factor_den)."""
    ram = manifest.get("ram_contract") or {}
    obs = ram.get("plan_observation") or {}
    raw = obs.get("raw_available_bytes")
    budget = obs.get("budget_bytes")
    num = obs.get("factor_num", rcontract.PLAN_FACTOR_NUM)
    den = obs.get("factor_den", rcontract.PLAN_FACTOR_DEN)
    if raw is None or budget is None:
        layout = manifest.get("layout") or {}
        raw = layout.get("available_bytes")
        budget = layout.get("ram_budget_bytes")
        num = num or rcontract.PLAN_FACTOR_NUM
        den = den or rcontract.PLAN_FACTOR_DEN
    return int(raw), int(budget), int(num), int(den)


def _manifest_vram_budget(manifest: Mapping):
    gpu = manifest.get("gpu") or {}
    vram = gpu.get("vram_budget_bytes")
    if vram is None:
        return None
    return int(vram)


def _manifest_tile_px(manifest: Mapping) -> int:
    cpu = manifest.get("cpu_streaming") or {}
    tile = cpu.get("selected_tile_size")
    if tile is None:
        # fall back to the working-set tile
        ws = manifest.get("working_set") or {}
        tile = ws.get("tile_size")
    if tile is None:
        raise ValueError("manifest carries no resolvable streaming tile size")
    return int(tile)


def _manifest_plan_geometry(manifest: Mapping) -> tuple[int, int, int]:
    """Extract (cells_in_flight, cache_workers, prefetch_units) from the
    final admission-history plan envelope (the ADMITTED values)."""
    ram = manifest.get("ram_contract") or {}
    history = ram.get("admission_history") or []
    last = history[-1] if history else {}
    cells = int(last.get("cells_in_flight", 1))
    workers = int(last.get("cache_workers_per_cell", 4))
    prefetch = int(last.get("prefetch_units", 0))
    return cells, workers, prefetch


def _manifest_run_id(manifest: Mapping, run_id=None) -> str | None:
    if run_id is not None:
        return str(run_id)
    scheduler = manifest.get("r55_scheduler") or {}
    rid = scheduler.get("run_id")
    return None if rid is None else str(rid)


def replay_manifest_comparisons(
    manifest: Mapping,
    deep_events: Sequence[Mapping] | None = None,
    *,
    run_id: str | None = None,
    calibration_run_ids: Iterable[str] = (),
    validation_run_ids: Iterable[str] = (),
    margin_num: int = rcontract.PLAN_FACTOR_NUM,
    margin_den: int = rcontract.PLAN_FACTOR_DEN,
) -> ReplayResult:
    """Reconstruct per-cell shadow comparisons from a run's manifest + telemetry.

    Never re-runs anything: it reads the already-collected ``zegrid_manifest.json``
    (cells, layout, ram_contract, storage, gpu) and (optionally) the run's
    deep-telemetry events (plan_admission/decision/consumer_start) to rebuild, for
    each cell, the SAME descriptor + resource state + current-contract decision
    facts, then runs the pure :func:`compare_cell`.

    Calibration/validation separation: the caller names which run ids fed the V1
    calibration and which are held out for validation. Every comparison is tagged
    ``data_role`` accordingly and the divergence table is computed per role.

    ``deep_events`` is a sequence of already-parsed deep-telemetry records (the
    JSONL rows); see :func:`load_replay_events` for loading them from disk.
    """
    raw, budget, num, den = _manifest_raw_budget(manifest)
    num = margin_num if margin_num is not None else num
    den = margin_den if margin_den is not None else den
    vram_budget = _manifest_vram_budget(manifest)
    tile_px = _manifest_tile_px(manifest)
    run_id_value = _manifest_run_id(manifest, run_id)

    calib = {str(r) for r in calibration_run_ids}
    valid = {str(r) for r in validation_run_ids}

    # Optional telemetry enrichment (per-cell facts override manifest defaults).
    per_cell_extra: dict = {}
    plan_vram = None
    plan_available = None
    plan_budget = None
    if deep_events:
        for rec in deep_events:
            if not isinstance(rec, Mapping):
                continue
            event = rec.get("event")
            data = rec.get("data") or {}
            if event == "plan_admission":
                if data.get("vram_budget_bytes") is not None:
                    plan_vram = int(data["vram_budget_bytes"])
                if data.get("available_now_bytes") is not None:
                    plan_available = int(data["available_now_bytes"])
                if data.get("per_cell_budget_bytes") is not None:
                    plan_budget = int(data["per_cell_budget_bytes"])
            elif event == "consumer_start":
                cid = data.get("cell_id")
                if cid is not None:
                    per_cell_extra[str(cid)] = {
                        "n_frames": data.get("n_frames"),
                        "patch_hw": data.get("patch_hw"),
                        "tile_px": data.get("tile_px"),
                        "storage_profile": data.get("storage_profile"),
                        "planned_provider": data.get("planned_provider"),
                    }
            elif event == "decision":
                cid = data.get("cell_id")
                if cid is not None:
                    per_cell_extra.setdefault(str(cid), {})
                    per_cell_extra[str(cid)]["reservation_declared_bytes"] = data.get(
                        "reservation_declared_bytes"
                    )
    if plan_vram is not None:
        vram_budget = plan_vram
    if plan_available is not None and plan_budget is not None:
        raw, budget = plan_available, plan_budget

    def _role() -> str:
        if run_id_value is None:
            return DATA_ROLE_UNKNOWN
        if run_id_value in calib:
            return DATA_ROLE_CALIBRATION
        if run_id_value in valid:
            return DATA_ROLE_VALIDATION
        return DATA_ROLE_UNKNOWN

    cells_in_flight, cache_workers, prefetch_units = _manifest_plan_geometry(manifest)

    comparisons = []
    for cell in manifest.get("cells", []):
        if not isinstance(cell, Mapping):
            continue
        cid = cell.get("cell_id")
        n = cell.get("n_contributors")
        hw = cell.get("patch_shape_hw")
        if n is None or hw is None or not isinstance(hw, (tuple, list)) or len(hw) != 2:
            continue
        extra = per_cell_extra.get(str(cid), {}) if cid is not None else {}
        n = extra.get("n_frames", n)
        if extra.get("patch_hw"):
            hw = _parse_patch_hw(extra["patch_hw"]) or hw
        cell_tile = extra.get("tile_px", tile_px)
        if cell_tile is None:
            cell_tile = tile_px
        profile = extra.get("storage_profile") or (
            (manifest.get("storage") or {}).get("effective")
        )
        provider_hint = extra.get("planned_provider")
        backend = cell.get("backend_used") or "cpu"
        bound = cell.get("bound_bytes")
        if bound is None:
            bound = extra.get("reservation_declared_bytes")
        status = str(cell.get("status", "")).lower()
        mode = str(cell.get("mode", "")).lower()

        # Current-contract decision facts reconstructed from the manifest: a cell
        # with a declared bound (reservation) was ACCEPTed; a cell without one
        # (or not complete) is reconstructed as REFUSE with an explicit reason.
        if bound is not None:
            current_decision = DECISION_ACCEPT
            current_reservation = int(bound)
            current_reason = f"reserved (mode={mode})" if mode else "reserved"
        else:
            current_decision = DECISION_REFUSE
            current_reservation = None
            current_reason = f"not reserved (status={status or 'unknown'})"

        descriptor = mcv.CellDescriptor(
            n_contributors=int(n),
            patch_hw=(int(hw[0]), int(hw[1])),
            tile_px=int(cell_tile),
            channels=3,
            storage_profile=storage_profile_to_v1(profile, provider_hint=provider_hint),
            backend="gpu" if str(backend).lower() == "gpu" else mcv.BACKEND_CPU,
            cache_workers=int(cache_workers),
            cells_in_flight=int(cells_in_flight),
            prefetch_slots=int(prefetch_units),
        )
        comparisons.append(
            compare_cell(
                descriptor,
                raw_available_bytes=int(raw),
                budget_bytes=int(budget),
                margin_num=int(num),
                margin_den=int(den),
                current_decision=current_decision,
                current_reservation_bytes=current_reservation,
                current_reason=current_reason,
                vram_budget_bytes=vram_budget,
                data_role=_role(),
            )
        )

    return ReplayResult(
        run_id=run_id_value,
        comparisons=tuple(comparisons),
        divergence_table=build_divergence_table(comparisons),
    )


def _parse_patch_hw(text) -> tuple[int, int] | None:
    """Parse a ``"HxW"`` patch string (as emitted by deep telemetry)."""
    if not isinstance(text, str):
        return None
    for sep in ("x", "*", ","):
        if sep in text:
            parts = text.split(sep)
            if len(parts) == 2:
                try:
                    return int(parts[0]), int(parts[1])
                except ValueError:
                    return None
    return None


def load_replay_events(attempt_dir: str | os.PathLike) -> list[dict]:
    """Load + parse every event JSONL file in a deep-telemetry attempt folder.

    Mirrors the collector's fork-aware layout: the parent ``events.jsonl`` plus
    any pid-suffixed ``events-*.jsonl`` child files, sorted by (ts_unix, seq).
    Never raises on a malformed row (it is skipped); returns the valid records.
    """
    import json

    root = Path(attempt_dir)
    rows = []
    for path in sorted(root.glob("events*.jsonl")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except (ValueError, TypeError):
                continue
    rows.sort(key=lambda r: (r.get("ts_unix", 0.0), r.get("seq", 0)))
    return rows
