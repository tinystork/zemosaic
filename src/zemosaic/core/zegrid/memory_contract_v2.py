"""ZM-MEMORY-CONTRACT-V2 — OFFLINE, deterministic V2-candidate memory contract.

This module is an **offline, deterministic, INCOMPLETE preparation result** —
not a qualified release. It is a distinct V2 candidate with its OWN model
version, coefficient fingerprint, provenance, qualification and domain
metadata. It does NOT replace, mutate, or rewire anything: nothing here is
imported by any execution / admission / scheduler / PLAN / ADMIT / RUN path,
and no coefficient here changes a wired decision.

Relationship to V1 (read-only)
------------------------------
:mod:`memory_contract_v1` remains the frozen V1 reference and is imported
READ-ONLY (its numeric legacy constants are reused verbatim so the two models
stay traceable; V1's file and fingerprint are never edited). V2 differs in the
following bounded, evidence-driven ways:

* **Explicit platform dimension.** The descriptor now carries a ``platform``
  token (``linux`` / ``windows`` / ``unknown``) so the same geometry is never
  silently predicted with a single-host Linux coefficient.
* **Platform-aware + domain-limited cache-worker cost.** The Linux calibrated
  owned peak (280 MiB/worker) is kept as a ``PARTIALLY_QUALIFIED`` NOMINAL
  observation forecast ONLY inside the observed Linux domain (cache_workers <=
  4, the MX150 host/geometry family). Outside that domain the owned forecast is
  ``RESIDUAL_UNKNOWN`` (None) — the additive W>4 scaling is unverified. The
  Windows owned worker peak is ``PROVISIONAL`` (reported 5.69/5.54 GiB
  cumulative USS, ~416 MiB/worker mean at collective peak, 598499328 B ~=
  570.8 MiB individual USS max) and is NOT fitted. In every case the required
  worker reservation is the legacy resident-set footprint, never lowered.
* **Phase-aware host reservation (no consumer-only fit).** The host reservation
  is the MAX across the disjoint cache-build (producer) phase and the
  consumption (consumer) phase, plus the coexistence phase when prefetch>=1 —
  so a big sequential worker phase can never be silently dropped by a
  consumer-only bound. Components are never blindly summed across owners.
* **Nominal observation forecast vs required reservation.** Every component
  records both ``bytes`` (nominal forecast, may be ``None`` when unqualified)
  and ``reservation_bytes`` (the conservative required reservation, always an
  int). The worker owned 280 MiB is a *forecast*, not a reservation.
* **Explicit device (VRAM) component.** V2 does not model GPU memory; the
  device component is ``RESIDUAL_UNKNOWN`` and documents the known stale-shadow
  VRAM-field contamination rule (never fit GPU from the shadow
  ``gpu_device_workspace_bytes`` field).
* **Private-commit accounting domain.** Windows ``Private Bytes`` is a distinct
  domain (``private_commit_bytes``) that is never added to USS/RSS and never
  treated as physical RAM.
* **Honest host decision.** ``full_host_decision`` returns ``UNKNOWN`` (not a
  placeholder ACCEPT) whenever a critical residual is unqualified, and REFUSE
  is reserved for the conservative reservation exceeding the budget.

No coefficient here is invented to manufacture a "V2 improvement". Unsupported
Windows numeric fit stays PROVISIONAL until a controlled raw import exists.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from . import memory_contract_v1 as _v1

__all__ = [
    "SCHEMA",
    "MODEL_VERSION",
    "FROZEN_COEFFICIENTS",
    "COEFFICIENT_FINGERPRINT",
    "coefficient_fingerprint",
    # qualification
    "QUALIFIED",
    "PARTIALLY_QUALIFIED",
    "RESIDUAL_UNKNOWN",
    "PROVISIONAL",
    "QUALIFICATION_LEVELS",
    # sources
    "SOURCE_ANALYTICAL",
    "SOURCE_CALIBRATED",
    "SOURCE_LEGACY",
    "SOURCE_REPORTED",
    # domains
    "DOMAIN_OWNED_ANON",
    "DOMAIN_FILE_BACKED",
    "DOMAIN_RESIDENT_SET",
    "DOMAIN_PRIVATE_COMMIT",
    "DOMAIN_DEVICE_VRAM",
    # platforms
    "PLATFORM_LINUX",
    "PLATFORM_WINDOWS",
    "PLATFORM_UNKNOWN",
    "PLATFORMS",
    # decisions
    "DECISION_ACCEPT",
    "DECISION_REFUSE",
    "DECISION_UNKNOWN",
    "DECISIONS",
    # storage / backend closed vocab (reused from V1)
    "STORAGE_PROFILES",
    "BACKENDS",
    # records
    "CellDescriptor",
    "ComponentPrediction",
    "VramPrediction",
    "MemoryContractV2",
    "ResidualParameter",
    "predict_memory",
    "full_host_decision",
    "forecast_reservation_summary",
    "LINUX_WORKER_OWNED_MAX_SUPPORTED_WORKERS",
    "linux_worker_owned_domain_reason",
    "device_decision",
    "RESIDUAL_PARAMETERS",
]

SCHEMA = "zemosaic-memory-contract-v2"
MODEL_VERSION = "v2"

# ---------------------------------------------------------------------------
# Qualification levels (V2 adds PROVISIONAL)
# ---------------------------------------------------------------------------

QUALIFIED = "qualified"
PARTIALLY_QUALIFIED = "partially-qualified"
RESIDUAL_UNKNOWN = "residual-unknown"
PROVISIONAL = "provisional"
QUALIFICATION_LEVELS = (QUALIFIED, PARTIALLY_QUALIFIED, RESIDUAL_UNKNOWN, PROVISIONAL)

# ---------------------------------------------------------------------------
# Coefficient sources (V2 adds REPORTED for quoted unverified summaries)
# ---------------------------------------------------------------------------

SOURCE_ANALYTICAL = "analytical"
SOURCE_CALIBRATED = "calibrated"
SOURCE_LEGACY = "legacy"
SOURCE_REPORTED = "reported"

# ---------------------------------------------------------------------------
# Accounting domains (V2 adds private-commit + device VRAM)
# ---------------------------------------------------------------------------

DOMAIN_OWNED_ANON = "owned_anonymous_rss"
DOMAIN_FILE_BACKED = "file_backed_mapped_pages"
DOMAIN_RESIDENT_SET = "process_resident_set_rss"
DOMAIN_PRIVATE_COMMIT = "private_commit_bytes"
DOMAIN_DEVICE_VRAM = "device_vram_bytes"

# ---------------------------------------------------------------------------
# Platforms (explicit dimension)
# ---------------------------------------------------------------------------

PLATFORM_LINUX = "linux"
PLATFORM_WINDOWS = "windows"
PLATFORM_UNKNOWN = "unknown"
PLATFORMS = (PLATFORM_LINUX, PLATFORM_WINDOWS, PLATFORM_UNKNOWN)

# ---------------------------------------------------------------------------
# Host decisions
# ---------------------------------------------------------------------------

DECISION_ACCEPT = "ACCEPT"
DECISION_REFUSE = "REFUSE"
DECISION_UNKNOWN = "UNKNOWN"
DECISIONS = (DECISION_ACCEPT, DECISION_REFUSE, DECISION_UNKNOWN)

# The Linux 280 MiB/worker owned forecast is calibrated on the M106 intru_expanded
# run (MX150 Linux, ~719x464-784x529 patches, tile 128, halo 9, dense, W==4,
# N=5..64). The owned peak is GEOMETRY-DEPENDENT (M106 run_id/shadow at
# 1703x865 show 439.88/425.14 MiB/worker), so the forecast domain is bounded by
# the full documented tuple (geometry/N/tile/halo/storage/W), NOT by W alone.
LINUX_WORKER_OWNED_MAX_SUPPORTED_WORKERS = 4
LINUX_WORKER_OWNED_MAX_PATCH_AREA_PX = 414736   # 784 x 529 (largest observed patch)
LINUX_WORKER_OWNED_MAX_N_CONTRIBUTORS = 64
LINUX_WORKER_OWNED_TILE_PX = 128
LINUX_WORKER_OWNED_HALO_PX = 9

# Closed vocabularies reused read-only from V1 (identical tokens).
STORAGE_PROFILES = _v1.STORAGE_PROFILES
BACKENDS = _v1.BACKENDS

_MIB = 1024 * 1024
_KIB = 1024


def _require_int(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}={value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


# ---------------------------------------------------------------------------
# Frozen V2 coefficient table (independent identity + fingerprint)
#
# Values are read from the frozen V1 reference constants (single-source) for the
# terms V2 does NOT change; the NEW platform-split worker terms are V2's own.
# ``worker_owned_peak_bytes_windows`` is ``None`` (= unfitted/provisional), which
# the fingerprint serializes distinctly so the unfitted state is auditable.
# ---------------------------------------------------------------------------

FROZEN_COEFFICIENTS: dict[str, object] = {
    "process_baseline_bytes": _v1.PROCESS_BASELINE_BYTES,
    "tile_workspace_bytes_per_px_ch_frame": _v1.TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME,
    "tile_fixed_overhead_bytes": _v1.TILE_FIXED_OVERHEAD_BYTES,
    "taper_halo_px": 9,
    "worker_owned_peak_bytes_linux": _v1.WORKER_OWNED_PEAK_BYTES,
    "worker_owned_peak_bytes_windows": None,
    "legacy_cache_worker_footprint_bytes": _v1.LEGACY_CACHE_WORKER_FOOTPRINT_BYTES,
    "legacy_safety_margin_frac": _v1.LEGACY_SAFETY_MARGIN_FRAC,
    "legacy_fitted_baseline_kib": _v1.LEGACY_FITTED_BASELINE_KIB,
    "legacy_fitted_area_coeff_kib_per_px": _v1.LEGACY_FITTED_AREA_COEFF_KIB_PER_PX,
    "legacy_fitted_frame_coeff_kib_per_n_px": _v1.LEGACY_FITTED_FRAME_COEFF_KIB_PER_N_PX,
}

# Frozen V2 provenance: which evidence justified which fitted value (metadata
# only; not part of the numeric fingerprint but always carried in the report).
PROVENANCE: dict[str, str] = {
    "process_baseline_bytes": (
        "carried from V1: measured 329.8 MiB VmHWM after imports + context "
        "build (M106 deep-telemetry), rounded up to 340 MiB"
    ),
    "tile_workspace_bytes_per_px_ch_frame": (
        "carried from V1: A=75 B/(px,ch,frame) from M106 r0001c0002 N=66 "
        "two-parameter fit (rounded up from 71.17)"
    ),
    "tile_fixed_overhead_bytes": (
        "carried from V1: F=2560 KiB/tile (M106); kept conservatively — the "
        "Windows cyclic+progressive consumer RSS does NOT prove a new per-tile law"
    ),
    "worker_owned_peak_bytes_linux": (
        "carried from V1: 280 MiB/worker owned, M106 intru_expanded producer "
        "samples (4 workers, MX150 Linux, ~719x464 patches, N=5..64), "
        "PARTIALLY-QUALIFIED single host; real local JSONL max descendant USS "
        "279.18 MiB (median 219.67 MiB)"
    ),
    "worker_owned_peak_bytes_windows": (
        "UNFITTED. Windows NGC7023 N527 worker USS is REPORTED only "
        "(cumulative 5.69/5.54 GiB, ~416 MiB/worker mean at collective peak, "
        "598499328 B ~= 570.8 MiB individual USS max); raw not imported, so no "
        "coefficient fitted"
    ),
    "legacy_cache_worker_footprint_bytes": (
        "carried from V1: wired resident-set worker footprint (baseline + "
        "512x512x3x8); conservative Windows/unknown/out-of-domain fallback, never lowered"
    ),
    "legacy_safety_margin_frac": "carried from V1: wired auto-layout 15% margin",
    "legacy_fitted_baseline_kib": "carried from V1: frozen OLS fit (R^2=0.9799)",
    "legacy_fitted_area_coeff_kib_per_px": "carried from V1: frozen OLS fit",
    "legacy_fitted_frame_coeff_kib_per_n_px": "carried from V1: frozen OLS fit",
}


def _fingerprint_value(value: object) -> object:
    if value is None:
        return "unfitted"
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return repr(value)
    return str(value)


def coefficient_fingerprint() -> str:
    """Stable SHA-256 fingerprint of the frozen V2 coefficient table.

    Distinct from V1's fingerprint by construction (different table + the
    explicit ``unfitted`` Windows worker marker). Any silent coefficient change
    between fit and evaluate produces a different fingerprint.
    """
    payload = json.dumps(
        {k: _fingerprint_value(v) for k, v in sorted(FROZEN_COEFFICIENTS.items())},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


COEFFICIENT_FINGERPRINT: str = coefficient_fingerprint()


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellDescriptor:
    """Explicit per-cell/run descriptor (the model's ONLY inputs).

    Adds ``platform`` to the V1 descriptor. ``patch_hw`` is ``(height, width)``;
    ``tile_px`` the square streaming tile; ``storage_profile`` one of
    :data:`STORAGE_PROFILES`; ``backend`` one of :data:`BACKENDS`;
    ``cache_workers`` the cache-build worker count; ``prefetch_slots`` the
    producer/consumer coexistence count (>=1 means a producer owner coexists);
    ``halo_px`` the footprint-taper halo.
    """

    n_contributors: int
    patch_hw: tuple[int, int]
    tile_px: int
    channels: int = 3
    storage_profile: str = _v1.STORAGE_DENSE
    backend: str = _v1.BACKEND_CPU
    cache_workers: int = 4
    cells_in_flight: int = 1
    prefetch_slots: int = 0
    halo_px: int = 9
    platform: str = PLATFORM_UNKNOWN

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "n_contributors",
            _require_int(self.n_contributors, "n_contributors", minimum=1),
        )
        if not isinstance(self.patch_hw, (tuple, list)) or len(self.patch_hw) != 2:
            raise ValueError(f"patch_hw must be (height, width), got {self.patch_hw!r}")
        object.__setattr__(
            self, "patch_hw",
            (
                _require_int(self.patch_hw[0], "patch_hw[0]", minimum=1),
                _require_int(self.patch_hw[1], "patch_hw[1]", minimum=1),
            ),
        )
        object.__setattr__(self, "tile_px", _require_int(self.tile_px, "tile_px", minimum=1))
        object.__setattr__(self, "channels", _require_int(self.channels, "channels", minimum=1))
        if self.storage_profile not in STORAGE_PROFILES:
            raise ValueError(
                f"storage_profile must be one of {STORAGE_PROFILES}, got {self.storage_profile!r}"
            )
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        object.__setattr__(
            self, "cache_workers",
            _require_int(self.cache_workers, "cache_workers", minimum=0),
        )
        object.__setattr__(
            self, "cells_in_flight",
            _require_int(self.cells_in_flight, "cells_in_flight", minimum=1),
        )
        object.__setattr__(
            self, "prefetch_slots",
            _require_int(self.prefetch_slots, "prefetch_slots", minimum=0),
        )
        object.__setattr__(self, "halo_px", _require_int(self.halo_px, "halo_px", minimum=0))
        if self.platform not in PLATFORMS:
            raise ValueError(f"platform must be one of {PLATFORMS}, got {self.platform!r}")

    @property
    def patch_area_px(self) -> int:
        h, w = self.patch_hw
        return int(h) * int(w)

    @property
    def extended_tile_hw(self) -> tuple[int, int]:
        h, w = self.patch_hw
        halo = int(self.halo_px)
        return (
            min(h, int(self.tile_px) + 2 * halo),
            min(w, int(self.tile_px) + 2 * halo),
        )

    @property
    def num_tiles(self) -> int:
        h, w = self.patch_hw
        t = int(self.tile_px)
        return ((h + t - 1) // t) * ((w + t - 1) // t)

    @property
    def is_bounded(self) -> bool:
        return self.storage_profile in (_v1.STORAGE_BOUNDED_CACHE, _v1.STORAGE_BOUNDED_SOURCE)

    def to_v1_descriptor(self) -> _v1.CellDescriptor:
        """The equivalent V1 descriptor (V2 has no platform dimension in V1)."""
        return _v1.CellDescriptor(
            n_contributors=self.n_contributors,
            patch_hw=self.patch_hw,
            tile_px=self.tile_px,
            channels=self.channels,
            storage_profile=self.storage_profile,
            backend=self.backend,
            cache_workers=self.cache_workers,
            cells_in_flight=self.cells_in_flight,
            prefetch_slots=self.prefetch_slots,
            halo_px=self.halo_px,
        )


@dataclass(frozen=True)
class ComponentPrediction:
    """One component: nominal forecast + required reservation + provenance.

    ``bytes`` is the NOMINAL observation forecast (may be ``None`` when no
    fitted/analytic value is justified). ``reservation_bytes`` is the
    CONSERVATIVE required reservation (always an int, never lowered below the
    wired fallback). The two are distinct on purpose.
    """

    name: str
    bytes: int | None
    reservation_bytes: int
    source: str
    qualification: str
    accounting_domain: str
    reservation_domain: str
    note: str = ""

    def __post_init__(self) -> None:
        if self.bytes is not None:
            object.__setattr__(self, "bytes", _require_int(self.bytes, f"{self.name}.bytes"))
        object.__setattr__(
            self, "reservation_bytes",
            _require_int(self.reservation_bytes, f"{self.name}.reservation_bytes"),
        )
        if self.qualification not in QUALIFICATION_LEVELS:
            raise ValueError(f"unknown qualification {self.qualification!r}")
        if self.source not in (SOURCE_ANALYTICAL, SOURCE_CALIBRATED, SOURCE_LEGACY, SOURCE_REPORTED):
            raise ValueError(f"unknown source {self.source!r}")
        for d in (self.accounting_domain, self.reservation_domain):
            if d not in (
                DOMAIN_OWNED_ANON, DOMAIN_FILE_BACKED, DOMAIN_RESIDENT_SET,
                DOMAIN_PRIVATE_COMMIT, DOMAIN_DEVICE_VRAM,
            ):
                raise ValueError(f"unknown accounting_domain {d!r}")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "bytes": (None if self.bytes is None else int(self.bytes)),
            "reservation_bytes": int(self.reservation_bytes),
            "source": self.source,
            "qualification": self.qualification,
            "accounting_domain": self.accounting_domain,
            "reservation_domain": self.reservation_domain,
            "note": self.note,
        }


@dataclass(frozen=True)
class VramPrediction:
    """Device (GPU) memory: explicitly NOT modeled by V2.

    Documents the known stale-shadow VRAM contamination rule: the shadow
    ``_emit_shadow_contract_observations`` field copies the initial bundle's
    ``gpu_device_workspace_bytes`` (192-px candidate, 6697515904 B) alongside
    the admitted tile 128 workspace (3239451520 B). V2 must never fit a GPU
    coefficient from that stale field; only an authoritative per-cell admitted
    plan (tile + workspace with provenance) may resolve it.
    """

    qualification: str = RESIDUAL_UNKNOWN
    reservation_bytes: int | None = None
    nominal_bytes: int | None = None
    accounting_domain: str = DOMAIN_DEVICE_VRAM
    note: str = (
        "V2 does not model GPU memory. The known shadow VRAM field is "
        "contaminated (stale 192-px candidate workspace 6697515904 B vs admitted "
        "128-px workspace 3239451520 B); never fit GPU from it. Resolve only from "
        "the authoritative per-cell admitted plan with provenance."
    )

    def to_dict(self) -> dict:
        return {
            "qualification": self.qualification,
            "reservation_bytes": self.reservation_bytes,
            "nominal_bytes": self.nominal_bytes,
            "accounting_domain": self.accounting_domain,
            "note": self.note,
        }


@dataclass(frozen=True)
class MemoryContractV2:
    """The complete component-wise V2 prediction for ONE cell descriptor."""

    descriptor: CellDescriptor
    components: tuple[ComponentPrediction, ...]
    vram: VramPrediction
    # Required consumer (stack) phase reservation (reproduces the V1/wired
    # streaming bound).
    consumer_bound_bytes: int
    # Worker owned nominal forecast (Linux 280/worker inside domain; None outside).
    producer_owned_forecast_bytes: int | None
    # Worker required reservation (W x legacy resident-set footprint).
    worker_reservation_bytes: int
    # Legacy producer owner (the parent owner that coexists at prefetch>=1, and
    # is present during the cache-build phase whenever workers > 0).
    producer_owner_bytes: int
    # Conservative owner INVENTORY (intentional non-disjoint fallback sum):
    # worker_reservation + producer_owner. This is NOT a pure disjoint phase
    # peak — the per-worker base + patch workspace appear in both terms on
    # purpose (safety margin). A separated phase model needs a geometry/N-aware
    # per-worker bound first, so this conservative number is kept as-is.
    conservative_owner_inventory_bytes: int
    # Conservative required host reservation = MAX of the consumer phase, the
    # conservative owner inventory, and the coexistence phase.
    required_host_reservation_bytes: int
    coexistence_rule: str

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "model_version": MODEL_VERSION,
            "coefficient_fingerprint": COEFFICIENT_FINGERPRINT,
            "v1_reference_fingerprint": _v1.COEFFICIENT_FINGERPRINT,
            "descriptor": {
                "n_contributors": int(self.descriptor.n_contributors),
                "patch_hw": [int(self.descriptor.patch_hw[0]), int(self.descriptor.patch_hw[1])],
                "patch_area_px": int(self.descriptor.patch_area_px),
                "tile_px": int(self.descriptor.tile_px),
                "channels": int(self.descriptor.channels),
                "storage_profile": self.descriptor.storage_profile,
                "backend": self.descriptor.backend,
                "cache_workers": int(self.descriptor.cache_workers),
                "cells_in_flight": int(self.descriptor.cells_in_flight),
                "prefetch_slots": int(self.descriptor.prefetch_slots),
                "halo_px": int(self.descriptor.halo_px),
                "platform": self.descriptor.platform,
            },
            "components": [c.to_dict() for c in self.components],
            "vram": self.vram.to_dict(),
            "consumer_bound_bytes": int(self.consumer_bound_bytes),
            "producer_owned_forecast_bytes": (
                None if self.producer_owned_forecast_bytes is None
                else int(self.producer_owned_forecast_bytes)
            ),
            "worker_reservation_bytes": int(self.worker_reservation_bytes),
            "producer_owner_bytes": int(self.producer_owner_bytes),
            "conservative_owner_inventory_bytes": int(self.conservative_owner_inventory_bytes),
            "required_host_reservation_bytes": int(self.required_host_reservation_bytes),
            "coexistence_rule": self.coexistence_rule,
        }

    @property
    def overall_qualification(self) -> str:
        levels = {c.qualification for c in self.components}
        if RESIDUAL_UNKNOWN in levels:
            return RESIDUAL_UNKNOWN
        if PROVISIONAL in levels:
            return PROVISIONAL
        if PARTIALLY_QUALIFIED in levels:
            return PARTIALLY_QUALIFIED
        return QUALIFIED


@dataclass(frozen=True)
class ResidualParameter:
    """One parameter still to qualify (explicit STOP output)."""

    name: str
    current_fallback: str
    what_would_qualify_it: str
    why_not_qualified_yet: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "current_fallback": self.current_fallback,
            "what_would_qualify_it": self.what_would_qualify_it,
            "why_not_qualified_yet": self.why_not_qualified_yet,
        }


# ---------------------------------------------------------------------------
# Pure geometric helpers (identical to V1)
# ---------------------------------------------------------------------------

def _extended_tile(h: int, w: int, tile: int, halo: int) -> tuple[int, int]:
    return (min(h, tile + 2 * halo), min(w, tile + 2 * halo))


def _num_tiles(h: int, w: int, tile: int) -> int:
    t = int(tile)
    return ((h + t - 1) // t) * ((w + t - 1) // t)


# ---------------------------------------------------------------------------
# Component prediction (the model itself)
# ---------------------------------------------------------------------------

def _worker_owned_forecast(descriptor: CellDescriptor) -> tuple[int | None, int, str, str, str]:
    """Return (nominal_forecast, reservation, source, qualification, domain).

    Linux INSIDE the documented calibration domain (geometry/N/tile/halo/storage/W):
    nominal = W x 280 MiB owned (PARTIALLY-QUALIFIED).
    Linux OUTSIDE the domain: nominal = None (RESIDUAL_UNKNOWN); reservation = legacy.
    Windows: nominal = None (PROVISIONAL, reported not raw); reservation = legacy.
    Unknown: nominal = None (RESIDUAL_UNKNOWN); reservation = legacy.
    """
    w = int(descriptor.cache_workers)
    legacy = w * _v1.LEGACY_CACHE_WORKER_FOOTPRINT_BYTES if w > 0 else 0
    if descriptor.platform == PLATFORM_LINUX:
        if linux_worker_owned_domain_reason(descriptor) is None:
            owned = w * _v1.WORKER_OWNED_PEAK_BYTES
            return (
                owned, legacy,
                SOURCE_CALIBRATED, PARTIALLY_QUALIFIED, DOMAIN_OWNED_ANON,
            )
        return (
            None, legacy,
            SOURCE_LEGACY, RESIDUAL_UNKNOWN, DOMAIN_OWNED_ANON,
        )
    if descriptor.platform == PLATFORM_WINDOWS:
        return (
            None, legacy,
            SOURCE_REPORTED, PROVISIONAL, DOMAIN_OWNED_ANON,
        )
    return (None, legacy, SOURCE_LEGACY, RESIDUAL_UNKNOWN, DOMAIN_OWNED_ANON)


def linux_worker_owned_domain_reason(descriptor: CellDescriptor) -> str | None:
    """None if the Linux 280 MiB/worker owned forecast is inside its documented
    calibration domain, else a human-readable reason it is OUTSIDE (=> unknown).

    The domain is the full tuple (geometry/N/tile/halo/storage/W) from the M106
    intru_expanded calibration; the owned peak is geometry-dependent, so any
    out-of-domain dimension yields an UNKNOWN owned forecast (the legacy
    resident-set reservation is still applied and never lowered).
    """
    if descriptor.platform != PLATFORM_LINUX:
        return f"platform {descriptor.platform!r} != linux"
    if descriptor.cache_workers > LINUX_WORKER_OWNED_MAX_SUPPORTED_WORKERS:
        return (
            f"cache_workers {descriptor.cache_workers} > "
            f"{LINUX_WORKER_OWNED_MAX_SUPPORTED_WORKERS}"
        )
    if descriptor.patch_area_px > LINUX_WORKER_OWNED_MAX_PATCH_AREA_PX:
        return (
            f"patch_area {descriptor.patch_area_px} > "
            f"{LINUX_WORKER_OWNED_MAX_PATCH_AREA_PX}"
        )
    if descriptor.n_contributors > LINUX_WORKER_OWNED_MAX_N_CONTRIBUTORS:
        return (
            f"n_contributors {descriptor.n_contributors} > "
            f"{LINUX_WORKER_OWNED_MAX_N_CONTRIBUTORS}"
        )
    if descriptor.tile_px != LINUX_WORKER_OWNED_TILE_PX:
        return f"tile_px {descriptor.tile_px} != {LINUX_WORKER_OWNED_TILE_PX}"
    if descriptor.halo_px != LINUX_WORKER_OWNED_HALO_PX:
        return f"halo_px {descriptor.halo_px} != {LINUX_WORKER_OWNED_HALO_PX}"
    if descriptor.storage_profile != _v1.STORAGE_DENSE:
        return f"storage_profile {descriptor.storage_profile!r} != dense"
    return None


def predict_memory(descriptor) -> MemoryContractV2:
    """Return the deterministic, component-wise V2 memory contract.

    Pure: no I/O, no psutil, no CUDA, no product import; every input validated
    fail-closed. It must NOT be called by any execution/admission/scheduler path.
    """
    d = descriptor if isinstance(descriptor, CellDescriptor) else CellDescriptor(**descriptor)
    n = int(d.n_contributors)
    h, w = d.patch_hw
    c = int(d.channels)
    area = d.patch_area_px
    th, tw = _extended_tile(h, w, d.tile_px, d.halo_px)
    ntiles = _num_tiles(h, w, d.tile_px)

    components: list[ComponentPrediction] = []

    # 1. Permanent base — CALIBRATED (measured baseline, conservative round-up).
    components.append(ComponentPrediction(
        name="permanent_base",
        bytes=_v1.PROCESS_BASELINE_BYTES,
        reservation_bytes=_v1.PROCESS_BASELINE_BYTES,
        source=SOURCE_CALIBRATED,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_RESIDENT_SET,
        reservation_domain=DOMAIN_RESIDENT_SET,
        note=(
            "measured 329.8 MiB VmHWM after imports + manifest/canvas/cell-context "
            "build, rounded up to 340 MiB; identical to the wired process baseline"
        ),
    ))

    # 2. Spatial (tile) workspace — CALIBRATED (A=75 B/(px,ch,frame)).
    workspace = n * th * tw * c * _v1.TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME
    components.append(ComponentPrediction(
        name="spatial_workspace",
        bytes=workspace,
        reservation_bytes=workspace,
        source=SOURCE_CALIBRATED,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        reservation_domain=DOMAIN_OWNED_ANON,
        note=(
            f"N x ext_tile_area x C x {_v1.TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME} "
            "B/(px,ch,frame); ext tile includes the footprint-taper halo"
        ),
    ))

    # 3. Per-tile fixed overhead — CALIBRATED (F=2560 KiB/tile), kept conservatively.
    tile_fixed = ntiles * _v1.TILE_FIXED_OVERHEAD_BYTES
    components.append(ComponentPrediction(
        name="per_tile_term",
        bytes=tile_fixed,
        reservation_bytes=tile_fixed,
        source=SOURCE_CALIBRATED,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        reservation_domain=DOMAIN_OWNED_ANON,
        note=(
            "M106 tile samples confirm NO linear per-tile accumulation; the "
            "Windows cyclic+progressive consumer RSS is NOT proof of a new "
            "per-tile law, so the fixed term is retained conservatively"
        ),
    ))

    # 4. Dense cache residency (private vs file-backed) — ANALYTICAL.
    if d.storage_profile == _v1.STORAGE_DENSE:
        input_bytes = n * area * (c * 4 + 1)
        cache_note = "dense aligned-input residency (N frames, file-backed mapped pages)"
    else:
        input_bytes = 2 * area * (c * 4 + 1)
        cache_note = (
            "bounded provider keeps reference + one frame resident (2 frames, not N); "
            "file-backed mapped pages"
        )
    components.append(ComponentPrediction(
        name="dense_cache_residency",
        bytes=input_bytes,
        reservation_bytes=input_bytes,
        source=SOURCE_ANALYTICAL,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_FILE_BACKED,
        reservation_domain=DOMAIN_FILE_BACKED,
        note=cache_note + "; file-backed pages are NOT owned and require no owned reservation",
    ))

    # 5. Rejection mask — ANALYTICAL.
    if d.storage_profile == _v1.STORAGE_DENSE:
        rej_bytes = n * area * c * 1
        rej_note = "dense (N,H,W,C) bool rejection plane"
    else:
        rej_bytes = 0
        rej_note = "bounded counting sink allocates no (N,H,W,C) bool plane"
    components.append(ComponentPrediction(
        name="rejection_mask",
        bytes=rej_bytes,
        reservation_bytes=rej_bytes,
        source=SOURCE_ANALYTICAL,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        reservation_domain=DOMAIN_OWNED_ANON,
        note=rej_note,
    ))

    # 6. Output planes — ANALYTICAL.
    out_bytes = area * (c * (4 + 8 + 1 + 8) + 2 * 8 + 8)
    components.append(ComponentPrediction(
        name="output_planes",
        bytes=out_bytes,
        reservation_bytes=out_bytes,
        source=SOURCE_ANALYTICAL,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        reservation_domain=DOMAIN_OWNED_ANON,
        note=(
            "H x W x (science f32*C + weight f64*C + valid bool*C + surviving i64*C "
            "+ support_w1/w2 f64 + n_eff f64)"
        ),
    ))

    # 7. Cache workers — platform-aware + domain-limited (the V2 delta).
    worker_forecast, worker_reservation, worker_src, worker_qual, worker_dom = \
        _worker_owned_forecast(d)
    linux_domain_reason = linux_worker_owned_domain_reason(d)
    if d.platform == PLATFORM_LINUX and linux_domain_reason is None:
        worker_note = (
            "Linux calibrated peak worker USS 279.2 MiB (rounded 280 MiB) x "
            "cache_workers (M106 intru_expanded, MX150, ~719x464 patches); "
            "OWNED/private only. PARTIALLY-QUALIFIED: single host/geometry, "
            "inside the documented calibration domain (geometry/N/tile/halo/storage/W). "
            "NOMINAL forecast, not a reservation; the legacy resident-set footprint "
            "is the required reservation."
        )
    elif d.platform == PLATFORM_LINUX:
        worker_note = (
            f"Linux worker owned forecast OUTSIDE documented calibration domain "
            f"({linux_domain_reason}); owned forecast None (RESIDUAL_UNKNOWN). "
            f"Required reservation is the legacy resident-set footprint (never lowered)."
        )
    elif d.platform == PLATFORM_WINDOWS:
        worker_note = (
            "Windows worker owned peak is PROVISIONAL (reported, raw not imported): "
            "cumulative USS 5.69 GiB (no consumer) / 5.54 GiB (during consumption), "
            "~416 MiB/worker mean at collective peak, 598499328 B (~570.8 MiB) "
            "individual USS max, Private Bytes > 20 GiB (separate commit domain, "
            "NOT RAM). No coefficient fitted; required reservation is the legacy "
            "resident-set footprint."
        )
    else:
        worker_note = (
            "platform unknown: no owned worker forecast; required reservation is "
            "the legacy resident-set footprint (never lowered)."
        )
    components.append(ComponentPrediction(
        name="cache_workers",
        bytes=worker_forecast,
        reservation_bytes=worker_reservation,
        source=worker_src,
        qualification=worker_qual,
        accounting_domain=worker_dom,
        reservation_domain=DOMAIN_RESIDENT_SET,
        note=worker_note,
    ))

    # 8. Producer/consumer coexistence overlap — LEGACY producer owner (residual).
    if d.cache_workers > 0:
        legacy_footprint = _v1.PROCESS_BASELINE_BYTES + area * (3 * 8 + 3 * 4)
        legacy_owner = _v1.PROCESS_BASELINE_BYTES + d.cache_workers * max(
            0, legacy_footprint - _v1.PROCESS_BASELINE_BYTES
        )
        norm_workspace = 2 * area * (c * 4 + 1)
        producer_owner = max(legacy_owner, norm_workspace)
    else:
        producer_owner = 0
    components.append(ComponentPrediction(
        name="producer_consumer_overlap",
        bytes=producer_owner,
        reservation_bytes=producer_owner,
        source=SOURCE_LEGACY,
        qualification=RESIDUAL_UNKNOWN,
        accounting_domain=DOMAIN_RESIDENT_SET,
        reservation_domain=DOMAIN_RESIDENT_SET,
        note=(
            "the legacy producer-owner term that coexists with the consumer at "
            "prefetch>=1 and is present during the cache-build phase (W-scaled "
            "legacy expression kept verbatim, residual-unknown). Overlap "
            "EXISTENCE is now observed (native Windows resumed run), but the "
            "reservation COST remains unqualified."
        ),
    ))

    # Reproduce the wired streaming bound EXACTLY (KiB-floor aggregation) so the
    # V2 consumer bound matches V1 and the manifest per-cell ``bound_bytes``.
    workspace_kib = (workspace // 1024) + ntiles * (_v1.TILE_FIXED_OVERHEAD_BYTES // 1024)
    consumer_kib = (
        (_v1.PROCESS_BASELINE_BYTES // 1024)
        + workspace_kib
        + ((out_bytes + rej_bytes + input_bytes) // 1024)
    )
    consumer_bound = consumer_kib * 1024

    # Phase-aware host reservation (no consumer-only fit):
    #   consumer phase = streaming bound
    #   conservative owner inventory = workers (W x legacy) + parent owner
    #       (intentional non-disjoint fallback sum, kept as the safety margin)
    #   coexistence phase = consumer + producer owner (only charged at prefetch>=1)
    # Required = MAX across these (never a blind sum of the same pages twice;
    # the inventory itself may intentionally overlap — see the note).
    producer_phase = worker_reservation + producer_owner
    coexistence_phase = consumer_bound + producer_owner if int(d.prefetch_slots) >= 1 else 0
    required_reservation = max(consumer_bound, producer_phase, coexistence_phase)

    coexistence_rule = (
        "prefetch_slots>=1: ONE producer owner coexists with the consumer "
        "(producer_owner charged on top of consumer_bound); prefetch_slots==0: "
        "producer is blocked during the stack, phases are sequential and the host "
        "peak is MAX(conservative owner inventory, consumer phase). The owner "
        "inventory is an intentional non-disjoint fallback sum (per-worker base + "
        "patch workspace appear in both terms) kept as a safety margin, NOT a "
        "separated phase peak."
    )

    return MemoryContractV2(
        descriptor=d,
        components=tuple(components),
        vram=VramPrediction(),
        consumer_bound_bytes=consumer_bound,
        producer_owned_forecast_bytes=worker_forecast,
        worker_reservation_bytes=worker_reservation,
        producer_owner_bytes=producer_owner,
        conservative_owner_inventory_bytes=producer_phase,
        required_host_reservation_bytes=required_reservation,
        coexistence_rule=coexistence_rule,
    )


# ---------------------------------------------------------------------------
# Honest host decision
# ---------------------------------------------------------------------------

def full_host_decision(prediction: MemoryContractV2, budget_bytes: int) -> str:
    """ACCEPT / REFUSE / UNKNOWN for the required HOST reservation (HOST ONLY).

    This is the host-RAM decision; it does NOT cover device (GPU) memory, which
    is always RESIDUAL_UNKNOWN in V2 (see :func:`device_decision`).

    * REFUSE: the conservative required reservation (MAX across the consumer
      phase / conservative owner inventory / coexistence phase) exceeds the
      budget — safe refuse regardless of qualification.
    * UNKNOWN: the aggregate is NOT fully qualified (any residual-unknown /
      provisional / partially-qualified critical component, incl. the
      producer-owner/coexistence residual) — ACCEPT cannot be certified even
      when the conservative reservation fits.
    * ACCEPT: only when the whole prediction is QUALIFIED (no residual), which
      is not reachable while the producer-owner/coexistence residual remains.
    """
    budget = _require_int(budget_bytes, "budget_bytes")
    if int(prediction.required_host_reservation_bytes) > budget:
        return DECISION_REFUSE
    if prediction.overall_qualification != QUALIFIED:
        return DECISION_UNKNOWN
    return DECISION_ACCEPT


def device_decision(_prediction: MemoryContractV2) -> str:
    """Device (GPU) memory decision: always UNKNOWN in V2 (no VRAM model).

    The known stale-shadow VRAM field is contaminated and excluded; V2 never
    fits GPU from it. A host ACCEPT must NOT be read as a run admission while
    device memory is unqualified.
    """
    return DECISION_UNKNOWN


def forecast_reservation_summary(prediction: MemoryContractV2) -> dict:
    """Distinguish nominal forecast from required reservation, per domain.

    Returns per-domain sums of nominal ``bytes`` and ``reservation_bytes`` so a
    caller can see the two quantities separately WITHOUT adding across domains.
    The headline ``required_host_reservation_bytes`` is the phase-aware MAX, not
    a cross-domain sum. Host-only; the device decision is separate (UNKNOWN).
    """
    forecast: dict = {}
    reservation: dict = {}
    for c in prediction.components:
        if c.bytes is not None:
            forecast[c.accounting_domain] = forecast.get(c.accounting_domain, 0) + int(c.bytes)
        reservation[c.reservation_domain] = (
            reservation.get(c.reservation_domain, 0) + int(c.reservation_bytes)
        )
    return {
        "nominal_forecast_by_domain": forecast,
        "required_reservation_by_domain": reservation,
        "consumer_phase_reservation_bytes": int(prediction.consumer_bound_bytes),
        "conservative_owner_inventory_bytes": int(prediction.conservative_owner_inventory_bytes),
        "required_host_reservation_bytes": int(prediction.required_host_reservation_bytes),
        "decision_scope": "host-only; device (VRAM) decision is separately UNKNOWN",
    }


# ---------------------------------------------------------------------------
# Residual parameters (explicit STOP output)
# ---------------------------------------------------------------------------

RESIDUAL_PARAMETERS: tuple[ResidualParameter, ...] = (
    ResidualParameter(
        name="windows_worker_owned_cost",
        current_fallback=(
            "legacy resident-set cache-worker footprint "
            "(baseline + 512x512x3x8 per worker)"
        ),
        what_would_qualify_it=(
            "a controlled raw import of the NGC7023 Windows producer samples with "
            "per-worker USS/PrivateBytes/RSS split, worker identity and phase "
            "completeness; then a separate-calibration fit, never from the "
            "reported 416 MiB collective mean alone"
        ),
        why_not_qualified_yet=(
            "Windows raw was NOT imported (remote read-only extraction failed with "
            "an unknown line-break error; not auto-rerun). Only REPORTED aggregates "
            "(5.69/5.54 GiB cumulative USS, 416 MiB mean, 598499328 B ~= 570.8 MiB "
            "individual max) exist; unpaired individual max and collective mean "
            "must not be mixed"
        ),
    ),
    ResidualParameter(
        name="linux_worker_owned_scaling_w_gt_4",
        current_fallback=(
            "owned forecast None for cache_workers > 4; required reservation = "
            "legacy resident-set footprint per worker (never lowered)"
        ),
        what_would_qualify_it=(
            "high-W Linux cells (W > 4) proving whether the 280 MiB/worker owned "
            "peak is additive or partially shared (copy-on-write)"
        ),
        why_not_qualified_yet=(
            "the 280 MiB owned peak is calibrated on W==4 (M106 intru_expanded); "
            "additive W>4 scaling is unverified"
        ),
    ),
    ResidualParameter(
        name="producer_owner_reservation",
        current_fallback=(
            "legacy cache_per_cell = baseline + W*max(0, footprint-baseline)"
        ),
        what_would_qualify_it=(
            "a decomposition of the observed producer-phase parent USS into "
            "cache-owner vs consumer-context vs allocator retention"
        ),
        why_not_qualified_yet=(
            "deep-telemetry sweeps report cumulative USS/PSS/RSS, which is NOT a "
            "reservation domain; the owned/file-backed split is unavailable"
        ),
    ),
    ResidualParameter(
        name="producer_consumer_coexistence_cost",
        current_fallback="prefetch>=1 charges ONE producer owner; prefetch==0 charges none",
        what_would_qualify_it=(
            "quantify the RESERVATION COST of the now-observed producer/consumer "
            "overlap (the producer owner's required resident-set bytes during real "
            "coexistence)"
        ),
        why_not_qualified_yet=(
            "overlap EXISTENCE is now observed (native Windows resumed run: "
            "40m producer work overlapped ~40m consumption, 99.57% mask), but the "
            "reservation COST of that overlap remains unqualified"
        ),
    ),
    ResidualParameter(
        name="bounded_source_backed_residency",
        current_fallback="2 x H x W x (4C+1) file-backed (reference + one frame)",
        what_would_qualify_it=(
            "bounded source-backed windowed provider under load, sampling "
            "file-backed (RssFile) vs owned (RssAnon) during phase-1/phase-2"
        ),
        why_not_qualified_yet=(
            "the observed dense run exercises the dense memmap provider, not the "
            "windowed source-backed provider; the 2-frame term is analytical"
        ),
    ),
    ResidualParameter(
        name="windows_private_commit",
        current_fallback=(
            "private_commit_bytes is reported separately and NEVER added to "
            "USS/RSS; no reservation is made from it"
        ),
        what_would_qualify_it=(
            "a controlled raw import distinguishing Private Bytes (commit) from "
            "resident USS/RSS per worker, so the commit/residency gap is explicit"
        ),
        why_not_qualified_yet=(
            "only a REPORTED aggregate (>20 GiB workers Private Bytes) exists; "
            "commit is not physical RAM and must not be mixed with residency"
        ),
    ),
    ResidualParameter(
        name="device_vram_reservation",
        current_fallback=(
            "no V2 VRAM model; the shadow VRAM field is contaminated and excluded"
        ),
        what_would_qualify_it=(
            "an authoritative per-cell admitted GPU plan (tile + workspace with "
            "provenance), NOT the stale shadow gpu_device_workspace_bytes field"
        ),
        why_not_qualified_yet=(
            "the known shadow VRAM bug copies the stale 192-px candidate workspace "
            "(6697515904 B) alongside the admitted 128-px tile (3239451520 B)"
        ),
    ),
)
