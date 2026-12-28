"""ZM-ZEGRID-R1 — science adapter: build ONE CanonicalStackRequest + run it.

Thin adapter over SCI-05. No copied/reimplemented science. Imports
``run_canonical_stack`` and the frozen ``CanonicalStackRequest`` /
``CanonicalStackResult`` dataclasses.

Determinism contract:
* All patch contributors are passed in STABLE sorted FrameId order.
* ``reference_index=None`` so the engine auto-selects the greatest valid-support
  frame; the stable ordering makes the index tie deterministic.
* Explicit normalization / weighting / rejection / combine tokens, backend
  ``"cpu"``, taper ``"footprint"`` with ``taper_px=8``, ``taper_floor=0``.
* ``equalize_rgb=False`` (isolate spatial stacking; no per-patch equalization).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Sequence

from zemosaic.core.canonical_engine import (
    CanonicalStackRequest,
    CanonicalStackResult,
    run_canonical_stack,
)
from zemosaic.core.canonical_stacking import CanonicalStackValidationError

# Frozen default science configuration for R1. Explicit, not silent defaults.
# NOTE (R2 finding, TWO mechanisms): ``linear_fit`` (this frozen default) rejects
# EVERY non-reference frame on the M106 corpus -> an effectively single-frame
# witness, for two distinct reasons:
#   (a) most contributors overlap only in thin / low-variance common strips, whose
#       raw OLS slope on the common mask is ALREADY ~0 (median |slope| 0.0075,
#       common px 10,550-95,038; < the 0.25 gate) -- an ill-conditioned fit
#       INDEPENDENT of the MAD step;
#   (b) for near-full-overlap contributors, the MAD robust refinement rejects the
#       brightest (high-leverage) core pixels first, collapsing the slope to noise
#       and tripping the gate (measured on r0002c0000: raw 0.4528 -> 0.153 ->
#       0.0726 while removing only ~0.65% of pixels; brightest-1%/5% OLS 0.648).
# Mechanism (b) is demonstrated on NEAR-FULL contributors, not on the thin ones.
# Either way ``linear_fit`` yields a single-frame witness here.
# The R2 rework therefore runs an EXPLICIT per-run, Tristan-approved ``sky_mean``
# variant (additive offset, a=1) via ``MiniTileScienceConfig(normalization=
# "sky_mean")`` -- WITHOUT changing this frozen default. CAVEAT (hypothesis, not a
# proven science claim): ``sky_mean`` (a=1 additive offset) is valid only if the
# frames share gain/exposure and no flat-fielding/vignetting scaling is required;
# it is not a substitute for a photometrically correct multiplicative
# normalization when those assumptions break. No claim about which normalization
# is "correct".
DEFAULT_NORMALIZATION = "linear_fit"
DEFAULT_WEIGHTING = "noise_variance"
DEFAULT_REJECTION = "kappa_sigma"
DEFAULT_COMBINE = "mean"
DEFAULT_BACKEND = "cpu"
DEFAULT_TAPER = "footprint"
DEFAULT_TAPER_PX = 8.0
DEFAULT_TAPER_FLOOR = 0.0
# Rejection parameters (frozen canonical defaults; overridable per-run via the
# R16 rejection mapping so the user's sigma/winsor choice is actually honoured).
DEFAULT_SIGMA_LOW = 3.0
DEFAULT_SIGMA_HIGH = 3.0
DEFAULT_WINSOR_LOW = 0.05
DEFAULT_WINSOR_HIGH = 0.05
# ZM-550-M1: frozen photometric plan strategy closed enum (Pass-2 only).
PHOTOMETRIC_STRATEGIES = ("legacy", "global_graph", "hybrid_two_pass")


@dataclass(frozen=True)
class MiniTileScienceConfig:
    """Explicit canonical tokens for one MiniTile stack."""

    normalization: str = DEFAULT_NORMALIZATION
    weighting: str = DEFAULT_WEIGHTING
    rejection: str = DEFAULT_REJECTION
    combine: str = DEFAULT_COMBINE
    backend: str = DEFAULT_BACKEND
    taper: str = DEFAULT_TAPER
    taper_px: float = DEFAULT_TAPER_PX
    taper_floor: float = DEFAULT_TAPER_FLOOR
    reference_index: int | None = None
    equalize_rgb: bool = False
    # Rejection parameters (ZM-ZEGRID-R16): forwarded to the canonical engine so
    # kappa_sigma / winsorized_sigma_clip honour the user's sigma/winsor values.
    sigma_low: float = DEFAULT_SIGMA_LOW
    sigma_high: float = DEFAULT_SIGMA_HIGH
    winsor_limit_low: float = DEFAULT_WINSOR_LOW
    winsor_limit_high: float = DEFAULT_WINSOR_HIGH
    # ZM-CELL-PHOTOMETRY-R34B/R34F: per-Cell photometric gauge strategy. "auto"
    # (PRODUCTION DEFAULT, R34F) resolves to "global" when the global gauge serves
    # every non-empty Cell (R11 path, byte-identical) else to "per_cell" (each Cell
    # self-anchors on its OWN best frame, + R34c offsets + R34d feather); "global"/
    # "per_cell" remain explicit opt-outs. Resolution order is the caller's:
    # explicit keyword > config key > this default.
    cell_gauge_mode: str = "auto"
    # ZM-GPU-05: guarded native-GPU reductions (A1 external only). OFF by default.
    # A strict bool; anything else raises CanonicalStackValidationError in the
    # request builders (never silently coerced). This field is deliberately
    # EXCLUDED from the durable identity when it is False (see the identity
    # helper in zemosaic_zegrid_mode), so adding it does not change the SHA of
    # an OFF run.
    gpu_native_reductions: bool = False
    # ZM-ZEGRID-MIXED-SCALES: opt-in relative photometric normalization plan
    # (JSON-safe dict from ``relative_photometry.RelativePhotometryPlan``, or
    # ``None`` = extension OFF). When not None it travels with the science
    # config to every decode context (the decode hooks apply the per-channel
    # factors once, so the gauge and the stack measure the noise on the
    # NORMALIZED data). Like ``gpu_native_reductions``, the field is EXCLUDED
    # from the durable identity when it is None, so an OFF run keeps its
    # historical identity SHA byte-for-byte.
    relative_photometry: dict | None = None
    # ZM-550-M1: frozen photometric plan strategy (closed enum, default
    # "legacy"). "legacy" keeps the historical pipeline; "global_graph" and
    # "hybrid_two_pass" consume a predetermined imposed plan via
    # zemosaic.core.zegrid.photometric_plan (Pass-2 only; M1 does NOT implement
    # the Pass-1 solvers). Dropped from the durable science identity when it is
    # the default "legacy" (see _r55_science_config_vars).
    photometric_strategy: str = "legacy"
    photometric_plan: dict | None = None


def build_request(
    images: Sequence[object],
    geometric_support: Sequence[object],
    config: MiniTileScienceConfig,
) -> CanonicalStackRequest:
    """Build a canonical request from aligned arrays + geometric support.

    ``images`` and ``geometric_support`` must already be in STABLE sorted
    FrameId order (the caller's responsibility; this adapter does not reorder).
    ``config.gpu_native_reductions`` must be a strict bool (``True``/``False``),
    otherwise :class:`CanonicalStackValidationError`.
    """
    strategy = getattr(config, "photometric_strategy", "legacy")
    if not isinstance(strategy, str) or strategy not in PHOTOMETRIC_STRATEGIES:
        raise CanonicalStackValidationError(
            f"photometric_strategy must be one of {PHOTOMETRIC_STRATEGIES}, got {strategy!r}"
        )
    plan_meta = getattr(config, "photometric_plan", None)
    if plan_meta is not None and not isinstance(plan_meta, Mapping):
        raise CanonicalStackValidationError(
            f"photometric_plan must be a mapping or None, got {type(plan_meta).__name__}"
        )
    if strategy == "legacy" and plan_meta is not None:
        raise CanonicalStackValidationError(
            "photometric_plan cannot be combined with photometric_strategy='legacy'"
        )
    if not isinstance(getattr(config, "gpu_native_reductions", False), bool):
        raise CanonicalStackValidationError(
            f"gpu_native_reductions must be a bool, got "
            f"{type(getattr(config, 'gpu_native_reductions', False)).__name__}"
        )
    return CanonicalStackRequest(
        images=list(images),
        geometric_support=list(geometric_support),
        normalization=config.normalization,
        weighting=config.weighting,
        rejection=config.rejection,
        combine=config.combine,
        reference_index=config.reference_index,
        taper=config.taper,
        taper_px=config.taper_px,
        taper_floor=config.taper_floor,
        backend=config.backend,
        equalize_rgb=config.equalize_rgb,
        sigma_low=config.sigma_low,
        sigma_high=config.sigma_high,
        winsor_limit_low=config.winsor_limit_low,
        winsor_limit_high=config.winsor_limit_high,
        gpu_native_reductions=bool(getattr(config, "gpu_native_reductions", False)),
    )


@dataclass(frozen=True)
class MiniTileScienceResult:
    """Canonical result + FrameId-resolved reference/exclusions provenance."""

    result: CanonicalStackResult
    reference_frame_id: str | None
    excluded: tuple[tuple[str, str, str], ...]  # (frame_id, stage, reason)
    frame_order: tuple[str, ...]


def run_minitile_stack(
    images: Sequence[object],
    geometric_support: Sequence[object],
    frame_order: Sequence[str],
    config: MiniTileScienceConfig,
) -> MiniTileScienceResult:
    """Run one canonical stack over all patch contributors in stable order.

    Resolves the engine's integer reference index and exclusion indices back to
    stable FrameIds, so the result carries identity provenance (not just index).
    """
    request = build_request(images, geometric_support, config)
    result = run_canonical_stack(request)

    order = list(frame_order)
    ref_idx = int(result.provenance["reference"]["index"])
    reference_frame_id = order[ref_idx] if 0 <= ref_idx < len(order) else None

    excluded: list[tuple[str, str, str]] = []
    for idx, stage, reason in result.provenance["excluded_frames"]:
        fid = order[idx] if 0 <= idx < len(order) else f"<index {idx}>"
        excluded.append((fid, stage, reason))

    return MiniTileScienceResult(
        result=result,
        reference_frame_id=reference_frame_id,
        excluded=tuple(excluded),
        frame_order=tuple(order),
    )
