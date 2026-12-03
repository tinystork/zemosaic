"""ZM-MEMORY-CONTRACT-V1 — OFFLINE, executable per-cell memory contract (V1).

This module is an **offline, deterministic, partially-qualified** model that
predicts per-cell host-memory needs from first inputs. It is NOT wired into the
scheduler, admission, PLAN/ADMIT/RUN, margin, global-bound, layout, tile,
concurrency or prefetch policy: nothing here is imported by any execution /
admission / scheduler path, and no coefficient here changes a wired decision.

Purpose (one bounded consolidation mission)
-------------------------------------------
The owner will run the 500/2000-frame MSI observations in parallel; this module
consolidates the data ALREADY available, in three parts:

* **calibrated** components — where the M106 deep-telemetry observations support
  a value (worker owned cost, per-tile term, dense-cache residency, streaming
  consumer bound);
* **conservative fallbacks** — where no observation qualifies a component, the
  CURRENT wired value is kept verbatim (never removed, never lowered);
* **residual parameters** — the explicit STOP list of what still needs the
  500/2000-frame MSI (or Windows / high-N / bounded-source / prefetch) runs.

Accounting domains are stated PER COMPONENT. USS/PSS/RSS are never presented as
a required reservation: an owned/private observation is labelled ``owned``, a
mapped-file residency is labelled ``file_backed``, and a resident-set bound is
labelled ``resident_set``. Only the legacy fallbacks claim a reservation
semantics, and they claim it in the resident-set domain exactly as they do in
the wired path.

The public API is a single deterministic function :func:`predict_memory` plus
the :data:`RESIDUAL_PARAMETERS` list. Everything else is supporting records.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping, Sequence

__all__ = [
    "MODEL_VERSION",
    "FROZEN_COEFFICIENTS",
    "COEFFICIENT_FINGERPRINT",
    "coefficient_fingerprint",
    "SCHEMA",
    "QUALIFIED",
    "PARTIALLY_QUALIFIED",
    "RESIDUAL_UNKNOWN",
    "SOURCE_ANALYTICAL",
    "SOURCE_CALIBRATED",
    "SOURCE_LEGACY",
    "DOMAIN_OWNED_ANON",
    "DOMAIN_FILE_BACKED",
    "DOMAIN_RESIDENT_SET",
    "STORAGE_DENSE",
    "STORAGE_BOUNDED_CACHE",
    "STORAGE_BOUNDED_SOURCE",
    "BACKEND_CPU",
    "BACKEND_GPU",
    "CellDescriptor",
    "ComponentPrediction",
    "MemoryContractV1",
    "ResidualParameter",
    "predict_memory",
    "RESIDUAL_PARAMETERS",
]

SCHEMA = "zemosaic-memory-contract-v1"

# ---------------------------------------------------------------------------
# Qualification levels (per component)
# ---------------------------------------------------------------------------

QUALIFIED = "qualified"
PARTIALLY_QUALIFIED = "partially-qualified"
RESIDUAL_UNKNOWN = "residual-unknown"

# ---------------------------------------------------------------------------
# Coefficient sources
# ---------------------------------------------------------------------------

SOURCE_ANALYTICAL = "analytical"
SOURCE_CALIBRATED = "calibrated"
SOURCE_LEGACY = "legacy"

# ---------------------------------------------------------------------------
# Accounting domains (never a bare "reservation" without one of these)
# ---------------------------------------------------------------------------

DOMAIN_OWNED_ANON = "owned_anonymous_rss"
DOMAIN_FILE_BACKED = "file_backed_mapped_pages"
DOMAIN_RESIDENT_SET = "process_resident_set_rss"

# ---------------------------------------------------------------------------
# Storage profiles / backends (closed vocabularies)
# ---------------------------------------------------------------------------

STORAGE_DENSE = "dense"
STORAGE_BOUNDED_CACHE = "bounded_cache"     # bounded, cache-backed
STORAGE_BOUNDED_SOURCE = "bounded_source"   # bounded, source-backed (windowed)
STORAGE_PROFILES = (STORAGE_DENSE, STORAGE_BOUNDED_CACHE, STORAGE_BOUNDED_SOURCE)

BACKEND_CPU = "cpu"
BACKEND_GPU = "gpu"
BACKENDS = (BACKEND_CPU, BACKEND_GPU)

_MIB = 1024 * 1024
_KIB = 1024


def _require_int(value, name: str, *, minimum: int = 0) -> int:
    """Fail closed on bool / non-int / out-of-range (never a silent 1-byte bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}={value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


# ---------------------------------------------------------------------------
# Calibrated / legacy coefficients (documented provenance, never removed)
# ---------------------------------------------------------------------------

# Permanent process baseline. SOURCE: calibrated — measured 329.8 MiB VmHWM
# right after imports + manifest/canvas/cell-context build (M106 deep-telemetry
# qualification), rounded UP to a conservative 340 MiB. This is the SAME value
# as the wired ``ram_contract.PROCESS_BASELINE_BYTES`` /
# ``streaming.STREAMING_BASELINE_KIB``; kept identical so the offline model
# degrades to the wired behavior exactly.
PROCESS_BASELINE_BYTES = 340 * _MIB

# Per-tile spatial workspace. SOURCE: calibrated — two-parameter fit
# ``workspace = N x ext_tile_area x C x A + num_tiles x F`` on the measured
# real-cell deltas (M106 r0001c0002, N=66): A = 71.17 B/(px,ch,frame),
# F = 2130.9 KiB/tile; rounded up to A = 75, F = 2560 KiB with the 15% gate
# margin keeping required >= measured for tile 128 and 256. Same as the wired
# ``streaming.TILE_WORKSPACE_BYTES_PER_CELL`` / ``TILE_FIXED_OVERHEAD_KIB``.
TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME = 75
TILE_FIXED_OVERHEAD_BYTES = 2560 * _KIB

# Footprint-taper halo (ceil(taper_px=8) + 1 = 9 px/side). Same as the wired
# ``streaming._TAPER_HALO_PX``.
_TAPER_HALO_PX = 9

# Per-cache-worker OWNED (private) cost. SOURCE: calibrated — M106
# ``intru_expanded`` producer samples (4 cache workers, MX150 Linux host,
# N=5..64 contributors, ~719x464 patches, dense storage). Observed peak worker
# USS = 279.2 MiB (median 219.7 MiB); rounded UP to 280 MiB. This is an OWNED
# (private/unique) observation, NOT a required reservation and NOT process-tree
# consumption: shared library pages (already resident in the parent's baseline)
# are excluded by construction. Qualification: PARTIALLY-QUALIFIED — one host,
# one geometry family; the 500/2000-frame MSI must widen it.
WORKER_OWNED_PEAK_BYTES = 280 * _MIB

# Legacy per-cache-worker footprint (RESIDENT-SET domain), kept verbatim as the
# conservative FALLBACK for the worker component where no owned observation
# applies (Windows workers, other geometries). Same as the wired
# ``parallel._CACHE_PER_WORKER_FOOTPRINT_BYTES`` = baseline + (512*512*3*8).
LEGACY_CACHE_WORKER_FOOTPRINT_BYTES = PROCESS_BASELINE_BYTES + (512 * 512 * 3 * 8)

# Legacy safety margin fraction (relative) of the auto-layout two-term model,
# kept verbatim for the cell-boundary global-bound reproduction. Same as the
# wired ``auto_layout.DEFAULT_SAFETY_MARGIN_FRAC``.
LEGACY_SAFETY_MARGIN_FRAC = 0.15

# Legacy auto-layout two-term OLS fit (R^2=0.9799 on the combined R3 + R4-tight
# set). Kept verbatim to reproduce the cell-boundary global bound when no
# streaming geometry is supplied. These are FLOATS on purpose: they are the
# frozen derived fit, documented as such, never a serialized reservation.
LEGACY_FITTED_BASELINE_KIB = 355080.2365954309
LEGACY_FITTED_AREA_COEFF_KIB_PER_PX = 1.0397652126
LEGACY_FITTED_FRAME_COEFF_KIB_PER_N_PX = 0.1367872099


# ---------------------------------------------------------------------------
# T1 — frozen V1 identity (version + coefficient fingerprint)
# ---------------------------------------------------------------------------

# The explicit immutable identity of this model generation. Any future
# recalibration MUST produce a DISTINCT version (``"v2"``, ``"v3"``, ...) with
# its OWN coefficient table; V1 is never mutated in place. A recalibrated model
# is a different deliverable, never a patch over these constants.
MODEL_VERSION = "v1"

# The FROZEN coefficient table (the immutable reference for V1). It holds the
# calibrated/legacy VALUES only (never the provenance prose), so a content
# fingerprint over this table is stable and traceable. Values are read from the
# single-source constants above at import time; mutating any constant above
# (which no future mission may do) would change both the behaviour and the
# fingerprint.
FROZEN_COEFFICIENTS: dict[str, object] = {
    "process_baseline_bytes": PROCESS_BASELINE_BYTES,
    "tile_workspace_bytes_per_px_ch_frame": TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME,
    "tile_fixed_overhead_bytes": TILE_FIXED_OVERHEAD_BYTES,
    "taper_halo_px": _TAPER_HALO_PX,
    "worker_owned_peak_bytes": WORKER_OWNED_PEAK_BYTES,
    "legacy_cache_worker_footprint_bytes": LEGACY_CACHE_WORKER_FOOTPRINT_BYTES,
    "legacy_safety_margin_frac": LEGACY_SAFETY_MARGIN_FRAC,
    "legacy_fitted_baseline_kib": LEGACY_FITTED_BASELINE_KIB,
    "legacy_fitted_area_coeff_kib_per_px": LEGACY_FITTED_AREA_COEFF_KIB_PER_PX,
    "legacy_fitted_frame_coeff_kib_per_n_px": LEGACY_FITTED_FRAME_COEFF_KIB_PER_N_PX,
}


def _fingerprint_value(value: object) -> object:
    """Canonical, JSON-safe representation of one coefficient value."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # ``repr`` keeps the exact decimal of the frozen derived fit without
        # platform-dependent float formatting.
        return repr(value)
    return str(value)


def coefficient_fingerprint() -> str:
    """Stable SHA-256 fingerprint of the frozen V1 coefficient table.

    A canonical (sorted-key) JSON digest of the coefficient VALUES (never the
    provenance comments), so identical coefficient sets produce an identical
    fingerprint and ANY mutation of a calibrated/legacy coefficient produces a
    different one. It travels with every shadow record so a comparison is always
    traceable to this frozen reference.
    """
    payload = json.dumps(
        {k: _fingerprint_value(v) for k, v in sorted(FROZEN_COEFFICIENTS.items())},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Precomputed at import: the fingerprint is a pure function of the immutable
# constants, so it is stable for the lifetime of this module (and across
# processes) as long as V1 is never recalibrated in place.
COEFFICIENT_FINGERPRINT: str = coefficient_fingerprint()


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CellDescriptor:
    """Explicit per-cell/run descriptor (the model's ONLY inputs).

    ``patch_hw`` is ``(height, width)`` in pixels. ``tile_px`` is the square
    streaming tile. ``storage_profile`` is one of :data:`STORAGE_PROFILES`.
    ``backend`` is one of :data:`BACKENDS`. ``cache_workers`` is the cache-build
    worker count. ``cells_in_flight`` / ``prefetch_slots`` describe the
    coexistence geometry (prefetch_slots >= 1 means a producer owner coexists
    with the consumer). ``halo_px`` is the footprint-taper halo.
    """

    n_contributors: int
    patch_hw: tuple[int, int]
    tile_px: int
    channels: int = 3
    storage_profile: str = STORAGE_DENSE
    backend: str = BACKEND_CPU
    cache_workers: int = 4
    cells_in_flight: int = 1
    prefetch_slots: int = 0
    halo_px: int = _TAPER_HALO_PX

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "n_contributors",
            _require_int(self.n_contributors, "n_contributors", minimum=1),
        )
        if (
            not isinstance(self.patch_hw, (tuple, list))
            or len(self.patch_hw) != 2
        ):
            raise ValueError(f"patch_hw must be (height, width), got {self.patch_hw!r}")
        object.__setattr__(
            self, "patch_hw",
            (
                _require_int(self.patch_hw[0], "patch_hw[0]", minimum=1),
                _require_int(self.patch_hw[1], "patch_hw[1]", minimum=1),
            ),
        )
        object.__setattr__(
            self, "tile_px", _require_int(self.tile_px, "tile_px", minimum=1)
        )
        object.__setattr__(
            self, "channels", _require_int(self.channels, "channels", minimum=1)
        )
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
        object.__setattr__(
            self, "halo_px", _require_int(self.halo_px, "halo_px", minimum=0)
        )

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
        return self.storage_profile in (STORAGE_BOUNDED_CACHE, STORAGE_BOUNDED_SOURCE)

    @property
    def is_source_backed(self) -> bool:
        return self.storage_profile == STORAGE_BOUNDED_SOURCE


@dataclass(frozen=True)
class ComponentPrediction:
    """One component: predicted bytes + source + qualification + domain."""

    name: str
    bytes: int
    source: str
    qualification: str
    accounting_domain: str
    note: str = ""
    # Conservative fallback (bytes) used when ``qualification`` is not
    # QUALIFIED. Equal to ``bytes`` when the qualified value is also the
    # conservative value.
    fallback_bytes: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bytes", _require_int(self.bytes, f"{self.name}.bytes"))
        if self.fallback_bytes is not None:
            object.__setattr__(
                self, "fallback_bytes",
                _require_int(self.fallback_bytes, f"{self.name}.fallback_bytes"),
            )
        if self.qualification not in (QUALIFIED, PARTIALLY_QUALIFIED, RESIDUAL_UNKNOWN):
            raise ValueError(f"unknown qualification {self.qualification!r}")
        if self.source not in (SOURCE_ANALYTICAL, SOURCE_CALIBRATED, SOURCE_LEGACY):
            raise ValueError(f"unknown source {self.source!r}")
        if self.accounting_domain not in (
            DOMAIN_OWNED_ANON, DOMAIN_FILE_BACKED, DOMAIN_RESIDENT_SET
        ):
            raise ValueError(f"unknown accounting_domain {self.accounting_domain!r}")

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "bytes": int(self.bytes),
            "source": self.source,
            "qualification": self.qualification,
            "accounting_domain": self.accounting_domain,
            "note": self.note,
            "fallback_bytes": (
                None if self.fallback_bytes is None else int(self.fallback_bytes)
            ),
        }


@dataclass(frozen=True)
class MemoryContractV1:
    """The complete component-wise prediction for ONE cell descriptor."""

    descriptor: CellDescriptor
    components: tuple[ComponentPrediction, ...]
    # Consumer-side subtotal (the streaming bound reproduced at the cell
    # boundary). This is the SUM of the owned + file-backed consumer components
    # and equals the scheduler's per-cell ``bound_bytes`` for the streaming path.
    consumer_bound_bytes: int
    # Producer-side owned subtotal (worker owned + producer owner) — NOT summed
    # into consumer_bound_bytes; they coexist only under the stated rule.
    producer_owned_bytes: int
    # The one producer owner that coexists with the consumer at prefetch>=1.
    producer_owner_bytes: int
    # The cell-boundary GLOBAL BOUND (the ceiling the scheduler applies). Equal
    # to consumer_bound_bytes on the streaming path; never summed on top of it.
    global_bound_bytes: int
    # Coexistence rule text (human + machine token).
    coexistence_rule: str

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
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
            },
            "components": [c.to_dict() for c in self.components],
            "consumer_bound_bytes": int(self.consumer_bound_bytes),
            "producer_owned_bytes": int(self.producer_owned_bytes),
            "producer_owner_bytes": int(self.producer_owner_bytes),
            "global_bound_bytes": int(self.global_bound_bytes),
            "coexistence_rule": self.coexistence_rule,
        }

    @property
    def overall_qualification(self) -> str:
        levels = {c.qualification for c in self.components}
        if RESIDUAL_UNKNOWN in levels:
            return RESIDUAL_UNKNOWN
        if PARTIALLY_QUALIFIED in levels:
            return PARTIALLY_QUALIFIED
        return QUALIFIED


@dataclass(frozen=True)
class ResidualParameter:
    """One parameter still to qualify (the explicit STOP output, T5)."""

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
# Pure geometric helpers
# ---------------------------------------------------------------------------

def _extended_tile(h: int, w: int, tile: int, halo: int) -> tuple[int, int]:
    return (min(h, tile + 2 * halo), min(w, tile + 2 * halo))


def _num_tiles(h: int, w: int, tile: int) -> int:
    t = int(tile)
    return ((h + t - 1) // t) * ((w + t - 1) // t)


# ---------------------------------------------------------------------------
# Component prediction (the model itself)
# ---------------------------------------------------------------------------

def predict_memory(descriptor: CellDescriptor) -> MemoryContractV1:
    """Return the deterministic, component-wise per-cell memory contract.

    This is the single public entry point. It is pure: no I/O, no psutil, no
    CUDA, no product import, and every input is validated fail-closed. It must
    NOT be called by any execution/admission/scheduler path.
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
        bytes=PROCESS_BASELINE_BYTES,
        source=SOURCE_CALIBRATED,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_RESIDENT_SET,
        note=(
            "measured 329.8 MiB VmHWM after imports + manifest/canvas/cell-context "
            "build, rounded up to 340 MiB; identical to the wired process baseline"
        ),
        fallback_bytes=PROCESS_BASELINE_BYTES,
    ))

    # 2. Spatial (tile) workspace — CALIBRATED (A=75 B/(px,ch,frame)).
    workspace = n * th * tw * c * TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME
    components.append(ComponentPrediction(
        name="spatial_workspace",
        bytes=workspace,
        source=SOURCE_CALIBRATED,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        note=(
            f"N x ext_tile_area x C x {TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME} "
            "B/(px,ch,frame); ext tile includes the footprint-taper halo"
        ),
        fallback_bytes=workspace,
    ))

    # 3. Per-tile fixed overhead — CALIBRATED (F=2560 KiB/tile).
    tile_fixed = ntiles * TILE_FIXED_OVERHEAD_BYTES
    components.append(ComponentPrediction(
        name="per_tile_term",
        bytes=tile_fixed,
        source=SOURCE_CALIBRATED,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        note=(
            "M106 tile samples confirm NO linear per-tile accumulation: deepest-cell "
            "RSS slopes are ~-2.9..+0.03 MiB/tile (cyclic plateau ~490-820 MiB), so "
            "the fixed per-tile term is bounded and NOT growing with tile count"
        ),
        fallback_bytes=tile_fixed,
    ))

    # 4. Dense cache residency (private vs file-backed) — ANALYTICAL.
    if d.storage_profile == STORAGE_DENSE:
        # N x H x W x (4B/px float32 + 1B bool): aligned-input residency, the
        # file-backed cache pages the provider serves (bit-exact to the aligned
        # arrays, so identical in size to the on-disk cache).
        input_bytes = n * area * (c * 4 + 1)
        cache_note = "dense aligned-input residency (N frames, file-backed mapped pages)"
        cache_qual = QUALIFIED
    else:
        # Bounded provider: one frame per phase-1 access (reference + current =
        # 2 frames); phase-2 holds one extended tile at a time. 2-frame term
        # dominates; never N x.
        input_bytes = 2 * area * (c * 4 + 1)
        cache_note = (
            "bounded provider keeps reference + one frame resident (2 frames, not N); "
            "file-backed mapped pages"
        )
        cache_qual = QUALIFIED
    components.append(ComponentPrediction(
        name="dense_cache_residency",
        bytes=input_bytes,
        source=SOURCE_ANALYTICAL,
        qualification=cache_qual,
        accounting_domain=DOMAIN_FILE_BACKED,
        note=cache_note + "; file-backed pages are NOT owned and do not require an owned reservation",
        fallback_bytes=input_bytes,
    ))

    # 5. Rejection mask — ANALYTICAL (dense bool plane; bounded counting sink = 0).
    if d.storage_profile == STORAGE_DENSE:
        rej_bytes = n * area * c * 1
        rej_note = "dense (N,H,W,C) bool rejection plane"
    else:
        rej_bytes = 0
        rej_note = "bounded counting sink allocates no (N,H,W,C) bool plane"
    components.append(ComponentPrediction(
        name="rejection_mask",
        bytes=rej_bytes,
        source=SOURCE_ANALYTICAL,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        note=rej_note,
        fallback_bytes=rej_bytes,
    ))

    # 6. Output planes — ANALYTICAL (science/weight/valid/surviving/support/n_eff).
    out_bytes = area * (c * (4 + 8 + 1 + 8) + 2 * 8 + 8)
    components.append(ComponentPrediction(
        name="output_planes",
        bytes=out_bytes,
        source=SOURCE_ANALYTICAL,
        qualification=QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        note=(
            "H x W x (science f32*C + weight f64*C + valid bool*C + surviving i64*C "
            "+ support_w1/w2 f64 + n_eff f64)"
        ),
        fallback_bytes=out_bytes,
    ))

    # 7. Workers (count x per-worker, real coexistence) — CALIBRATED owned /
    # LEGACY resident-set fallback.
    worker_owned = d.cache_workers * WORKER_OWNED_PEAK_BYTES
    legacy_worker = (
        d.cache_workers * LEGACY_CACHE_WORKER_FOOTPRINT_BYTES
        if d.cache_workers > 0
        else 0
    )
    components.append(ComponentPrediction(
        name="cache_workers",
        bytes=worker_owned,
        source=SOURCE_CALIBRATED,
        qualification=PARTIALLY_QUALIFIED,
        accounting_domain=DOMAIN_OWNED_ANON,
        note=(
            "calibrated peak worker USS 279.2 MiB (rounded 280 MiB) x cache_workers, "
            "M106 producer samples (4 workers, MX150 Linux); OWNED/private only — "
            "shared library pages stay in the parent baseline. The legacy "
            "resident-set fallback (baseline + 512x512x3x8 per worker) remains for "
            "Windows / other geometries."
        ),
        fallback_bytes=legacy_worker,
    ))

    # 8. Producer/consumer coexistence overlap — LEGACY producer owner
    # (residual-unknown; kept verbatim, never lowered).
    if d.cache_workers > 0:
        # Legacy cache producer owner: cache_per_cell = baseline + W * max(0,
        # footprint - baseline) with footprint = baseline + patch_px*(24+12).
        legacy_footprint = PROCESS_BASELINE_BYTES + area * (3 * 8 + 3 * 4)
        legacy_owner = PROCESS_BASELINE_BYTES + d.cache_workers * max(
            0, legacy_footprint - PROCESS_BASELINE_BYTES
        )
        norm_workspace = 2 * area * (c * 4 + 1)
        producer_owner = max(legacy_owner, norm_workspace)
    else:
        producer_owner = 0
    components.append(ComponentPrediction(
        name="producer_consumer_overlap",
        bytes=producer_owner,
        source=SOURCE_LEGACY,
        qualification=RESIDUAL_UNKNOWN,
        accounting_domain=DOMAIN_RESIDENT_SET,
        note=(
            "the ONE producer owner that coexists with the consumer at prefetch>=1 "
            "(max(cache per-cell bytes, cell-normalization working set)). Residual: "
            "the observed producer-phase parent USS (median ~432 MiB, peak ~579 MiB) "
            "and 4-worker cumulative USS (~1640 MiB) are NOT yet a validated "
            "reservation; the legacy expression is kept verbatim."
        ),
        fallback_bytes=producer_owner,
    ))

    # Reproduce the wired streaming bound EXACTLY (KiB-floor aggregation, same
    # as ``streaming.estimate_streaming_peak_kib``), so ``global_bound_bytes``
    # matches the manifest per-cell ``bound_bytes`` byte-for-byte on the
    # streaming path. The individual components above remain exact-byte values.
    workspace_kib = (workspace // 1024) + ntiles * (TILE_FIXED_OVERHEAD_BYTES // 1024)
    consumer_kib = (
        (PROCESS_BASELINE_BYTES // 1024)
        + workspace_kib
        + ((out_bytes + rej_bytes + input_bytes) // 1024)
    )
    consumer_bound = consumer_kib * 1024
    producer_owned = worker_owned

    coexistence_rule = (
        "prefetch_slots>=1: ONE producer owner coexists with the consumer "
        "(producer_owner charged on top of consumer_bound); prefetch_slots==0: "
        "producer is blocked during the stack, no concurrent owner is charged."
    )

    return MemoryContractV1(
        descriptor=d,
        components=tuple(components),
        consumer_bound_bytes=consumer_bound,
        producer_owned_bytes=producer_owned,
        producer_owner_bytes=producer_owner,
        global_bound_bytes=consumer_bound,
        coexistence_rule=coexistence_rule,
    )


# ---------------------------------------------------------------------------
# T5 — residual parameters (the explicit STOP output)
# ---------------------------------------------------------------------------

RESIDUAL_PARAMETERS: tuple[ResidualParameter, ...] = (
    ResidualParameter(
        name="worker_owned_cost",
        current_fallback=(
            "legacy resident-set cache-worker footprint "
            "(baseline + 512x512x3x8 per worker)"
        ),
        what_would_qualify_it=(
            "500/2000-frame MSI producer samples on the SAME host geometry; "
            "Windows workers (private COMMIT vs USS); high-N cells"
        ),
        why_not_qualified_yet=(
            "only ONE Linux MX150 host and ONE geometry family (~719x464 patches, "
            "N=5..64) was observed; the 280 MiB/worker owned value is single-host"
        ),
    ),
    ResidualParameter(
        name="producer_owner_reservation",
        current_fallback=(
            "legacy cache_per_cell = baseline + W*max(0, footprint-baseline)"
        ),
        what_would_qualify_it=(
            "a decomposition of the observed producer-phase parent USS (~579 MiB "
            "peak) into cache-owner vs consumer-context vs allocator retention"
        ),
        why_not_qualified_yet=(
            "the deep-telemetry sweep reports cumulative USS/PSS/RSS, which is NOT "
            "a reservation domain; the producer owner cannot be isolated without "
            "the owned/file-backed split (memory_peak) at the producer instant"
        ),
    ),
    ResidualParameter(
        name="producer_consumer_coexistence",
        current_fallback=(
            "prefetch>=1 charges ONE producer owner; prefetch==0 charges none"
        ),
        what_would_qualify_it=(
            "prefetch under load: bounded source-backed windowed provider + "
            "prefetch>=1 producer samples proving real coexistence vs blocking"
        ),
        why_not_qualified_yet=(
            "the observed run used prefetch OFF (0), so the coexistence overlap "
            "is asserted, not measured"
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
        name="private_memory_concurrency",
        current_fallback=(
            "per-worker owned cost is additive (count x per-worker)"
        ),
        what_would_qualify_it=(
            "private-memory concurrency: high-N cells with W>=4 to confirm whether "
            "worker owned peaks are additive or partially shared (copy-on-write)"
        ),
        why_not_qualified_yet=(
            "the observed producer samples show 4 workers at ~255-279 MiB USS each, "
            "but whether that scales linearly to W>4 / other geometries is unverified"
        ),
    ),
    ResidualParameter(
        name="global_bound_reproduction",
        current_fallback=(
            "consumer-side subtotal reproduces the streaming bound (matches the "
            "manifest per-cell bound_bytes on the observed dense run)"
        ),
        what_would_qualify_it=(
            "a cross-check against the 500/2000-frame MSI manifest bound_bytes for "
            "both dense and bounded source-backed cells"
        ),
        why_not_qualified_yet=(
            "only the dense 6x5 grid (30 cells, N=5..64, tile 128) was verified; "
            "the bounded path and other tile sizes are unverified"
        ),
    ),
)
