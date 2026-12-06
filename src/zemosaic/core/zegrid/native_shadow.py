"""ZM-ZEGRID-V2-NATIVE-SHADOW — ONE immutable shared context, passive V1+V2 shadow.

This tiny adapter holds the SINGLE immutable per-cell snapshot that the product
orchestrator builds from authoritative admitted/executed facts, and feeds that
SAME snapshot to:

* **V0** — the ACTUAL controller decision (admission ACCEPT/REFUSE + reservation)
  recorded at the phase where V0 actually decided (V0 is never a frozen model);
* **V1** — the frozen ``memory_contract_v1`` prediction (the existing shadow);
* **V2** — the frozen ``memory_contract_v2`` prediction (passive, distinct model).

Nothing here decides, mutates, or feeds back into any admission/reservation/
execution/science value. It is pure (stdlib + the frozen pure modules) and is
imported ONLY inside the guarded ON path of the product orchestrator, so the
default-OFF path performs no import and no prediction.

Phase / provenance vocab (explicit, never a stale "RUN" label)
--------------------------------------------------------------
* ``PLAN`` — the plan's chosen tile before admission.
* ``ADMIT`` — the final admitted bundle (V0 decides here).
* ``RUN`` — the effective execution parameters are known (post shrink / backend
  recovery / worker adaptation) and the snapshot is taken BEFORE the measured
  stacking operation.

``tile_provenance`` is ``planned`` / ``admitted`` / ``executed`` and is never
guessed: a RUN snapshot carries ``executed``; an ADMIT snapshot carries
``admitted`` (per-Cell when a per-Cell plan governs the cell, else the global
admitted tile, labelled ``tile_scope`` accordingly). A global plan candidate is
never relabelled as an executed per-Cell tile.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import memory_contract_v1 as mcv1
from . import memory_contract_v2 as mcv2
from . import shadow_contract as zshadow

__all__ = [
    "PHASE_PLAN", "PHASE_ADMIT", "PHASE_RUN", "PHASES",
    "TILE_PLANNED", "TILE_ADMITTED", "TILE_EXECUTED", "TILE_PROVENANCES",
    "TILE_SCOPE_GLOBAL", "TILE_SCOPE_PER_CELL",
    "COMPARABLE", "NOT_COMPARABLE",
    "DEFAULT_HALO_PX",
    "ShadowCellContext",
    "ShadowComparison",
    "comparability",
    "build_shadow_comparison",
    "shadow_telemetry_facts",
    "plan_telemetry_facts",
]

PHASE_PLAN = "PLAN"
PHASE_ADMIT = "ADMIT"
PHASE_RUN = "RUN"
PHASES = (PHASE_PLAN, PHASE_ADMIT, PHASE_RUN)

TILE_PLANNED = "planned"
TILE_ADMITTED = "admitted"
TILE_EXECUTED = "executed"
TILE_PROVENANCES = (TILE_PLANNED, TILE_ADMITTED, TILE_EXECUTED)

TILE_SCOPE_GLOBAL = "global"
TILE_SCOPE_PER_CELL = "per_cell"

COMPARABLE = "comparable"
NOT_COMPARABLE = "not_comparable"

# Footprint-taper halo consumed by the frozen V1/V2 models (identical to their
# own default). The product "grid halo" is a SEPARATE fact carried as
# ``grid_halo_px`` and never feeds the frozen model halo.
DEFAULT_HALO_PX = 9


def _require_platform(token) -> str:
    t = str(token).strip().lower()
    if t in mcv2.PLATFORMS:
        return t
    return mcv2.PLATFORM_UNKNOWN


def _worker_count(ctx: "ShadowCellContext") -> int:
    """The cache-build worker count the frozen models see.

    Precedence (most truthful first): the EFFECTIVE configured executor worker
    limit (the real producer/controller fact), then the actual observed live
    population when known, then the ADMITTED cap as an explicitly-labelled
    scenario forecast (never presented as the live population).
    """
    if ctx.worker_limit is not None:
        return int(ctx.worker_limit)
    if ctx.cache_workers is not None:
        return int(ctx.cache_workers)
    if ctx.worker_cap is not None:
        return int(ctx.worker_cap)
    return 0


@dataclass(frozen=True)
class ShadowCellContext:
    """ONE immutable per-cell snapshot shared by V0/V1/V2 (read-only)."""

    cell_id: str | None
    n_contributors: int
    patch_hw: tuple[int, int]
    tile_px: int
    tile_provenance: str
    storage_profile: str          # V1 closed vocab
    backend: str                  # cpu | gpu
    cache_workers: int | None     # ACTUAL population when known
    worker_cap: int | None        # planned/admitted cap (distinct)
    cells_in_flight: int
    prefetch_slots: int
    halo_px: int                  # footprint-taper halo (frozen-model input)
    platform: str
    raw_available_bytes: int
    budget_bytes: int
    margin_num: int
    margin_den: int
    vram_budget_bytes: int | None
    v0_decision: str | None       # V0 actual controller decision
    v0_reservation_bytes: int | None
    v0_reason: str | None
    v0_vram_reservation_bytes: int | None
    v0_phase: str | None          # phase at which V0 actually decided
    phase: str                    # this observation's phase
    context_id: str | None
    revision: int | None
    worker_limit: int | None = None  # effective configured executor worker limit
    v0_context_id: str | None = None   # context identity where V0 decided
    v0_revision: int | None = None     # revision where V0 decided
    data_role: str = zshadow.DATA_ROLE_UNKNOWN
    tile_scope: str | None = None
    grid_halo_px: int | None = None
    provider: str | None = None   # provider type name
    provider_provenance: str | None = None  # planned | actual | None (unknown)
    sink: str | None = None       # sink type name
    sink_provenance: str | None = None      # planned | actual | None (unknown)
    resource_provenance: str | None = None  # admit_derived | mixed | run_revalidated | None
    # Fresh RUN-only device facts (kept SEPARATE from the V0 ADMIT-sourced
    # v0_vram_reservation_bytes / vram_budget_bytes so a RUN value never mixes
    # into an ADMIT-sourced field).
    run_vram_budget_bytes: int | None = None
    run_vram_reservation_bytes: int | None = None
    # Consumer model bound vs host aggregate/reservation (distinct domains).
    consumer_bound_bytes: int | None = None
    run_aggregate_bytes: int | None = None
    # Worker provenance: cap_scenario | actual | unknown.
    worker_provenance: str | None = None
    # Per-field/domain provenance (bounded scalars): run_revalidated |
    # admit_derived | unknown. Never rely on the scalar resource_provenance alone.
    host_provenance: str | None = None
    vram_provenance: str | None = None
    workspace_provenance: str | None = None
    bound_provenance: str | None = None
    aggregate_provenance: str | None = None
    prefetch_provenance: str | None = None
    cells_provenance: str | None = None
    # V0 ADMIT VRAM workspace scope: per_cell | global_reference | unknown.
    vram_scope: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {self.phase!r}")
        if self.tile_provenance not in TILE_PROVENANCES:
            raise ValueError(
                f"tile_provenance must be one of {TILE_PROVENANCES}, "
                f"got {self.tile_provenance!r}"
            )
        object.__setattr__(self, "platform", _require_platform(self.platform))
        object.__setattr__(self, "storage_profile", str(self.storage_profile))
        object.__setattr__(
            self, "backend",
            "gpu" if str(self.backend).lower() == "gpu" else mcv1.BACKEND_CPU,
        )
        object.__setattr__(
            self, "halo_px",
            DEFAULT_HALO_PX if self.halo_px is None else int(self.halo_px),
        )


def comparability(ctx: ShadowCellContext) -> tuple[str, str | None]:
    """Comparable only when V0 decided at THIS SAME phase AND context identity.

    A three-way V0/V1/V2 comparison is honest only when V0's decision was
    recorded at the same phase AND the same context identity (context_id +
    revision) that V1/V2 are predicting against. An unknown V0 phase (None) is
    NOT comparable (never assume same-phase); a same phase with a missing or
    different V0 snapshot identity is NOT comparable either. At RUN, V0 decided
    at ADMIT, so the RUN snapshot is explicitly not-comparable (never a fake
    three-way match).
    """
    if ctx.v0_decision is None:
        return NOT_COMPARABLE, "no V0 decision recorded for this cell"
    if ctx.v0_phase is None:
        return NOT_COMPARABLE, "V0 decision phase is unknown (missing source phase)"
    if ctx.v0_phase != ctx.phase:
        return NOT_COMPARABLE, (
            f"V0 decision recorded at phase {ctx.v0_phase}; "
            f"observation phase is {ctx.phase}"
        )
    # Same phase is not enough: the V0 snapshot identity (context id + revision)
    # must be PRESENT and must match this observation's identity. An all-missing
    # (unbound) identity is NOT comparable.
    if ctx.v0_context_id is None or ctx.v0_revision is None:
        return NOT_COMPARABLE, "V0 snapshot identity is missing (context_id/revision)"
    if ctx.context_id is None or ctx.revision is None:
        return NOT_COMPARABLE, (
            "observation snapshot identity is missing (context_id/revision)"
        )
    if ctx.v0_context_id != ctx.context_id:
        return NOT_COMPARABLE, (
            f"V0 decision context_id {ctx.v0_context_id!r} != "
            f"observation context_id {ctx.context_id!r}"
        )
    if ctx.v0_revision != ctx.revision:
        return NOT_COMPARABLE, (
            f"V0 decision revision {ctx.v0_revision} != "
            f"observation revision {ctx.revision}"
        )
    return COMPARABLE, None


@dataclass(frozen=True)
class ShadowComparison:
    """The immutable comparison bundle for ONE cell snapshot."""

    context: ShadowCellContext
    v1: zshadow.ShadowCellComparison
    v2: mcv2.MemoryContractV2
    v2_decision: str
    v2_device_decision: str
    comparability: str
    not_comparable_reason: str | None


def build_shadow_comparison(ctx: ShadowCellContext) -> ShadowComparison:
    """Compute V1 + V2 from the SAME snapshot; carry V0 facts read-only.

    V0's recorded decision/reservation travels verbatim (never re-decided). The
    frozen V1 counterfactual and the frozen V2 prediction are both computed from
    the SAME descriptor + resource facts, so no model gets its own reconstructed
    context.
    """
    workers = _worker_count(ctx)
    descriptor = dict(
        n_contributors=int(ctx.n_contributors),
        patch_hw=(int(ctx.patch_hw[0]), int(ctx.patch_hw[1])),
        tile_px=int(ctx.tile_px),
        channels=3,
        storage_profile=str(ctx.storage_profile),
        backend=ctx.backend,
        cache_workers=workers,
        cells_in_flight=int(ctx.cells_in_flight),
        prefetch_slots=int(ctx.prefetch_slots),
        halo_px=int(ctx.halo_px),
    )
    v1 = zshadow.compare_cell(
        descriptor,
        raw_available_bytes=int(ctx.raw_available_bytes),
        budget_bytes=int(ctx.budget_bytes),
        margin_num=int(ctx.margin_num),
        margin_den=int(ctx.margin_den),
        current_decision=(ctx.v0_decision or zshadow.DECISION_REFUSE),
        current_reservation_bytes=ctx.v0_reservation_bytes,
        current_reason=ctx.v0_reason,
        vram_budget_bytes=ctx.vram_budget_bytes,
        current_vram_reservation_bytes=ctx.v0_vram_reservation_bytes,
        data_role=ctx.data_role,
    )
    v2 = mcv2.predict_memory(
        mcv2.CellDescriptor(
            **descriptor,
            platform=ctx.platform,
        )
    )
    v2_decision = mcv2.full_host_decision(v2, int(ctx.budget_bytes))
    v2_device_decision = mcv2.device_decision(v2)
    comp, reason = comparability(ctx)
    return ShadowComparison(
        context=ctx,
        v1=v1,
        v2=v2,
        v2_decision=v2_decision,
        v2_device_decision=v2_device_decision,
        comparability=comp,
        not_comparable_reason=reason,
    )


def plan_telemetry_facts(
    *,
    cell_id,
    n_contributors,
    patch_hw,
    tile_px,
    storage_profile,
    backend,
    cache_workers,
    cells_in_flight,
    prefetch_slots,
    halo_px,
    platform,
    raw_available_bytes,
    budget_bytes,
    margin_num,
    margin_den,
    vram_budget_bytes,
    context_id,
    revision,
) -> dict:
    """PLAN-phase PREDICTION facts (V1/V2 only; V0 has not decided yet).

    A PLAN snapshot records what the frozen V1/V2 models would predict/decide
    from the PLANNED tile + budget, WITHOUT a V0 decision (which only exists at
    ADMIT). It is therefore always ``not_comparable`` with reason
    ``v0_decision_not_recorded_at_plan`` — never a fabricated ADMIT decision.
    """
    descriptor = dict(
        n_contributors=int(n_contributors),
        patch_hw=(int(patch_hw[0]), int(patch_hw[1])),
        tile_px=int(tile_px),
        channels=3,
        storage_profile=str(storage_profile),
        backend="gpu" if str(backend).lower() == "gpu" else mcv1.BACKEND_CPU,
        cache_workers=int(cache_workers),
        cells_in_flight=int(cells_in_flight),
        prefetch_slots=int(prefetch_slots),
        halo_px=int(halo_px),
    )
    v1 = mcv1.predict_memory(mcv1.CellDescriptor(**descriptor))
    v1_peak = zshadow.v1_host_peak_bytes(v1)
    v1_decision = (
        zshadow.DECISION_ACCEPT if v1_peak <= int(budget_bytes)
        else zshadow.DECISION_REFUSE
    )
    v2 = mcv2.predict_memory(
        mcv2.CellDescriptor(**descriptor, platform=platform)
    )
    v2_decision = mcv2.full_host_decision(v2, int(budget_bytes))
    return {
        "phase": PHASE_PLAN,
        "source_phase": None,
        "context_id": context_id,
        "revision": revision,
        "tile_provenance": TILE_PLANNED,
        "tile_scope": TILE_SCOPE_GLOBAL,
        "comparability": NOT_COMPARABLE,
        "not_comparable_reason": "V0 decision not recorded at PLAN phase",
        "model_version": mcv1.MODEL_VERSION,
        "coefficient_fingerprint": mcv1.COEFFICIENT_FINGERPRINT,
        "data_role": zshadow.DATA_ROLE_UNKNOWN,
        "cell_id": (None if cell_id is None else str(cell_id)),
        "n_contributors": int(n_contributors),
        "patch_hw": f"{int(patch_hw[0])}x{int(patch_hw[1])}",
        "tile_px": int(tile_px),
        "storage_profile": str(storage_profile),
        "backend": descriptor["backend"],
        "cache_workers": int(cache_workers),
        "worker_cap": int(cache_workers),
        "provider_provenance": "planned",
        "sink_provenance": "planned",
        "cells_in_flight": int(cells_in_flight),
        "prefetch_slots": int(prefetch_slots),
        "raw_available_bytes": int(raw_available_bytes),
        "budget_bytes": int(budget_bytes),
        "margin_num": int(margin_num),
        "margin_den": int(margin_den),
        "vram_budget_bytes": vram_budget_bytes,
        "v1_decision": v1_decision,
        "v1_reservation_bytes": int(v1.consumer_bound_bytes),
        "v1_aggregate_bytes": int(v1_peak),
        "v1_vram_model": zshadow.V1_VRAM_MODEL,
        "v2_model_version": mcv2.MODEL_VERSION,
        "v2_coefficient_fingerprint": mcv2.COEFFICIENT_FINGERPRINT,
        "v2_decision": v2_decision,
        "v2_device_decision": mcv2.DECISION_UNKNOWN,
        "v2_required_host_reservation_bytes": int(
            v2.required_host_reservation_bytes
        ),
        "v2_consumer_bound_bytes": int(v2.consumer_bound_bytes),
        "v2_overall_qualification": v2.overall_qualification,
        "v2_platform": _require_platform(platform),
    }


def shadow_telemetry_facts(
    comparison: ShadowComparison, *, cell_id: str | None = None
) -> dict:
    """Flatten ONE comparison into bounded scalar facts (V1 superset + V2 + phase).

    The V1 field names are preserved verbatim (backward compatible with the
    existing ``shadow_contract`` event); V2 and phase/correlation fields are
    ADDITIVE. Every value is a bounded scalar (int/str/bool/None).
    """
    ctx = comparison.context
    v2 = comparison.v2
    facts = zshadow.telemetry_facts(comparison.v1, cell_id=cell_id)
    facts.update({
        # Phase / correlation / revision semantics.
        "phase": ctx.phase,
        "source_phase": ctx.v0_phase,
        "context_id": ctx.context_id,
        "revision": ctx.revision,
        "tile_provenance": ctx.tile_provenance,
        "tile_scope": ctx.tile_scope,
        "comparability": comparison.comparability,
        "not_comparable_reason": comparison.not_comparable_reason,
        "source_context_id": ctx.v0_context_id,
        "source_revision": ctx.v0_revision,
        # Shared context facts not already carried by the V1 flatten.
        "platform": ctx.platform,
        "halo_px": int(ctx.halo_px),
        "grid_halo_px": ctx.grid_halo_px,
        "worker_cap": ctx.worker_cap,
        "worker_limit": ctx.worker_limit,
        "cache_workers_actual": ctx.cache_workers,
        "provider": ctx.provider,
        "provider_provenance": ctx.provider_provenance,
        "sink": ctx.sink,
        "sink_provenance": ctx.sink_provenance,
        "resource_provenance": ctx.resource_provenance,
        "run_vram_budget_bytes": ctx.run_vram_budget_bytes,
        "run_vram_reservation_bytes": ctx.run_vram_reservation_bytes,
        "consumer_bound_bytes": ctx.consumer_bound_bytes,
        "run_aggregate_bytes": ctx.run_aggregate_bytes,
        "worker_provenance": ctx.worker_provenance,
        "host_provenance": ctx.host_provenance,
        "vram_provenance": ctx.vram_provenance,
        "workspace_provenance": ctx.workspace_provenance,
        "bound_provenance": ctx.bound_provenance,
        "aggregate_provenance": ctx.aggregate_provenance,
        "prefetch_provenance": ctx.prefetch_provenance,
        "cells_provenance": ctx.cells_provenance,
        "vram_scope": ctx.vram_scope,
        # Frozen V2 prediction / honest host+device decision.
        "v2_model_version": mcv2.MODEL_VERSION,
        "v2_coefficient_fingerprint": mcv2.COEFFICIENT_FINGERPRINT,
        "v2_decision": comparison.v2_decision,
        "v2_device_decision": comparison.v2_device_decision,
        "v2_required_host_reservation_bytes": int(v2.required_host_reservation_bytes),
        "v2_consumer_bound_bytes": int(v2.consumer_bound_bytes),
        "v2_worker_reservation_bytes": int(v2.worker_reservation_bytes),
        "v2_producer_owned_forecast_bytes": v2.producer_owned_forecast_bytes,
        "v2_conservative_owner_inventory_bytes": int(
            v2.conservative_owner_inventory_bytes
        ),
        "v2_overall_qualification": v2.overall_qualification,
        "v2_platform": ctx.platform,
        "v2_worker_domain_reason": mcv2.linux_worker_owned_domain_reason(
            v2.descriptor
        ),
    })
    return facts
