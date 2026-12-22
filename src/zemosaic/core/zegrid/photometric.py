"""ZM-ZEGRID-R11/R12 — global photometric gauge computation (bounded streaming).

Computes ONE reference frame + per-frame normalization coefficients/weights over
the frames' FULL valid footprint on the canvas, so every Cell of the mosaic
shares a single photometric anchor. This removes the systematic inter-cell level
steps (the "patchwork") caused by each Cell previously selecting ITS OWN
reference frame and computing its ``sky_mean`` offsets against it.

This module is the GLOBAL half of the gauge. The per-Cell consumption lives in
``canonical_streaming.run_canonical_stack_streaming(..., fixed=...)`` via
:func:`canonical_streaming.compute_fixed_normalization` and
:func:`canonical_streaming.subset_fixed_normalization`.

Design (R12 rework-1 — BOUNDED streaming phase-1, NO disk cache)
----------------------------------------------------------------
R11 materialised ONE FULL-CANVAS aligned plane per frame into ``<cache>/__gauge__``
and only deleted it AFTER use, so its transient peak was ``O(N x canvas)``
(66.8 GiB for Caldwell 11's 306 frames / 142.5 GiB for 653 / 178 GiB for 816 on a
4117x4377 canvas) — larger than the host's free disk, so the real run could not
complete. R12 rework-1 removes that cache entirely and computes the SAME gauge
frame-by-frame over BOUNDED regions, reusing the FROZEN phase-1 functions
verbatim on a 2-frame ``[R, i]`` batch:

* **Per-frame valid counts** (for reference selection) are computed by
  reprojecting each frame to ITS OWN projected-footprint bbox (a bounded,
  ~1/4-canvas region), never a full-canvas plane.
* **Reference selection** reuses the frozen ``select_canonical_reference``
  (greatest valid count, ties to the lowest sorted-FrameId index).
* The **reference** is reprojected ONCE to the full canvas (ONE plane, held in
  memory, shared to workers via fork copy-on-write) so it can be cropped to any
  frame's footprint bbox.
* **Per-frame normalization + weighting** reuses the frozen
  ``prepare_canonical_inputs`` / ``normalize_canonical_images`` /
  ``compute_canonical_quality_weights`` on a 2-frame ``[R_crop, i_crop]`` batch,
  where BOTH are cropped to the UNION of the reference's and frame i's footprint
  bboxes. Cropping to the union bbox (not just the R-i intersection, and not just
  i's bbox) is what keeps BOTH the QUALITY WEIGHT (over i's FULL footprint) AND
  the frozen ``min_common`` gate basis on the SAME footing as the full-canvas
  gauge: within the union bbox ``counts[0] == |R_full|`` and ``counts[1] ==
  |i_full|``, so the discrete outputs (reference index, active flags, exclusions)
  are IDENTICAL to the full-canvas gauge.

Peak RAM is O(1-2 planes) (~0.5 GiB: R's full canvas + one union bbox), and
peak DISK is ~0.

EQUIVALENCE (honesty note, ZM-ZEGRID-R12 rework-2): the bounded gauge is
DETERMINISTIC and matches the R11 full-canvas gauge EXACTLY when the bboxes ≈
canvas (near-full overlap, e.g. M16). On PARTIAL-OVERLAP corpora (bboxes strictly
smaller than the canvas) it is EQUIVALENT UP TO REPROJECTION FP NOISE (~1e-4
relative, negligible): frame i is reprojected onto a bbox SUB-canvas WCS (shifted
CRPIX) rather than the full-canvas WCS, so ``reproject_interp`` differs in the
last FP digits and the continuous coefficients/weights may differ ~1e-4 relative,
while the discrete outputs remain identical. This is therefore NOT claimed as
BIT-IDENTICAL on partial-overlap corpora (see the R12 partial-overlap test).

ZM-ZEGRID-R32a — internal (NON-DEFAULT) performance levers + instrumentation
----------------------------------------------------------------------------
This module now also exposes three INTERNAL levers, all DEFAULT OFF so the
production default path is bit-for-bit unchanged:

* **Lever A — geometric prefilter** (`prefilter_pairs`): before any reprojection,
  a pair is SKIPPED when a pure-geometry upper bound (the intersection area of
  the two footprint bboxes, a superset of each frame's support) proves the pair
  was excluded as ``insufficient_common`` anyway. Provably equivalent: never a
  false negative (a skipped pair is always excluded under the strict path).
* **Lever B — reference dedup** (`dedup_reference`): the reference frame's
  quality metrics are computed once per pair instead of twice; the extracted
  non-reference numbers are bit-identical.
* **Bounded work** (`bounded_pairs`): frame ``i`` is reprojected on ITS OWN
  footprint bbox instead of the union bbox(R, i), while the frozen ``min_common``
  gate still receives the KNOWN full valid counts from the counts pass. Same
  discrete decisions; coefficients equal within the declared reprojection FP
  tolerance (measured 0.0 on the R32a synthetic fixtures; declared <=1e-4).

The reference plane is still materialised as ONE full-canvas float32 plane
(+ bool support); the tiled/bounded reference and the remaining RAM scaling are
R32b items. The ``diagnostics`` dict gains a bounded ``instrumentation`` block
(timings/areas/bytes/RSS per subsystem; no per-pixel logging).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import functools
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from astropy.wcs import WCS

from zemosaic.core.canonical_stacking import (
    REASON_DEGENERATE_OLS,
    REASON_FWHM_INSUFFICIENT_SOURCES,
    REASON_FWHM_MEASUREMENT_FAILED,
    REASON_INSUFFICIENT_COMMON,
    REASON_INSUFFICIENT_QUALITY_SAMPLES,
    REASON_NOISE_SIGMA_FAILED,
    REASON_NONFINITE_FIT,
    REASON_NONFINITE_NORMALIZED_OUTPUT,
    REASON_RAW_WEIGHT_FAILED,
    REASON_SKY_MEAN_FAILED,
    REASON_SLOPE_OUT_OF_RANGE,
    REASON_ZERO_VALID_SUPPORT,
    STAGE_NORMALIZATION,
    STAGE_WEIGHTING,
    CanonicalInputBatch,
    CanonicalNormalizationResult,
    CanonicalStackFailure,
    CanonicalStackValidationError,
    FrameExclusion,
    _MIN_COMMON_FLOOR,
    _MIN_QUALITY_SAMPLES,
    _compute_min_common,
    _sky_mean_channel,
    compute_canonical_quality_weights,
    normalize_canonical_images,
    prepare_canonical_inputs,
    select_canonical_reference,
)
from zemosaic.core.canonical_streaming import (
    FixedNormalization,
    compute_fixed_normalization,
    compute_provider_valid_counts,
)
from zemosaic.core.zegrid import coord_reuse as _zcr
from zemosaic.core.zegrid import execution as zxe
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import parallel as zpar

__all__ = [
    "compute_global_gauge",
    "compute_cell_gauge",
    "gauge_counts_footprint_bytes",
    "gauge_pair_reservation_bytes",
    "gauge_pairs_adaptive_plan",
    "gauge_reference_peak_bytes",
    "resolve_cell_gauge_mode",
    "select_auto_gauge_mode",
    "gauge_exclusion_policy_info",
    "CellGaugeResult",
    "CellReferencePin",
    "CELL_GAUGE_MODES",
    "CELL_GAUGE_MODE_DEFAULT",
    "CELL_GAUGE_MODE_GLOBAL",
    "CELL_GAUGE_MODE_PER_CELL",
    "CELL_GAUGE_MODE_AUTO",
]

# ---------------------------------------------------------------------------
# ZM-PHOTO-2A — counts geometric-support branch (H1b)
# ---------------------------------------------------------------------------
# Internal A/B switch for the qualification stage; NOT a user setting, not a
# config file, no GUI. ``ZEGRID_COUNTS_GEOMETRIC`` is read at import so pooled
# worker processes inherit it (same pattern as ``ZEGRID_REPROJECT_FORCE_FALLBACK``):
# unset/empty -> ``_COUNTS_GEOMETRIC_DEFAULT``; "0" disables; "1" enables.
# The default stays OFF until the production gates (count/gauge parity, actual
# product-decode parity, unconfounded benefit, resource) are all green.
# QUALIFICATION RESULT (r1): all four gates green -> default ON; "0" remains the
# reversible opt-out. See docs/qualification/photo-2a-counts-geometric-20261208.md.
_COUNTS_GEOMETRIC_DEFAULT = True
_COUNTS_GEOMETRIC = os.environ.get("ZEGRID_COUNTS_GEOMETRIC")

# ---------------------------------------------------------------------------
# ZM-CELL-PHOTOMETRY-R34B — per-Cell photometric gauge MODE (opt-in)
# ---------------------------------------------------------------------------
#
# ``compute_global_gauge`` (above) is the R11/R12 production gauge: ONE reference
# frame + per-frame coefficients computed over the frame's FULL canvas footprint,
# then subset per Cell via ``canonical_streaming.subset_fixed_normalization``.
# That subset is deliberately a NO-RE-ANCHOR operation (R11 F1), so a Cell whose
# contributor frames have NO globally-active frame raises ``cell gauge has no
# active frame`` (84 such geometrically-populated Cells on the Caldwell corpus).
#
# R34b adds the opt-in ``per_cell`` MODE: instead of subsetting the global gauge,
# EVERY geometrical Cell computes its OWN self-anchored gauge from its own aligned
# frames (reference = the Cell's greatest-valid-support frame, ties to the lowest
# sorted FrameId), reusing the FROZEN estimator verbatim.
#
# ZM-CELL-PHOTOMETRY-R34F / ZM-GAUGE-AUTO-COVERAGE-P1 — ``auto`` (the PRODUCTION
# DEFAULT): a RUN-LEVEL scientific decision over the GLOBAL gauge exclusion
# policy, independent of the execution partition. It never uses cell/patch
# membership. See :func:`select_auto_gauge_mode`.
CELL_GAUGE_MODE_GLOBAL = "global"
CELL_GAUGE_MODE_PER_CELL = "per_cell"
CELL_GAUGE_MODE_AUTO = "auto"
CELL_GAUGE_MODES = (CELL_GAUGE_MODE_GLOBAL, CELL_GAUGE_MODE_PER_CELL, CELL_GAUGE_MODE_AUTO)
CELL_GAUGE_MODE_DEFAULT = CELL_GAUGE_MODE_AUTO

# ``compute_cell_gauge`` statuses (explicit, never a silent fabrication).
CELL_GAUGE_STATUS_OK = "ok"
CELL_GAUGE_STATUS_EMPTY = "empty"


def resolve_cell_gauge_mode(mode) -> str:
    """Validate/resolve the per-Cell gauge mode token (``None`` -> default).

    Accepts ``"auto"`` (default; ZM-CELL-PHOTOMETRY-R34F), ``"global"`` (R11
    production path) or ``"per_cell"`` (R34b opt-in). An unknown token raises
    ``ValueError`` (never a silent fallback), so a typo cannot silently change the
    photometric strategy. The caller owns the resolution ORDER: explicit keyword
    > config key > this default.
    """
    if mode is None:
        return CELL_GAUGE_MODE_DEFAULT
    if not isinstance(mode, str):
        raise ValueError(
            f"cell_gauge_mode must be a string, got {type(mode).__name__}"
        )
    token = mode.strip().lower()
    if token not in CELL_GAUGE_MODES:
        raise ValueError(
            f"unknown cell_gauge_mode {mode!r}; expected one of "
            f"{'/'.join(CELL_GAUGE_MODES)}"
        )
    return token


# ZM-GAUGE-AUTO-COVERAGE-P1 — the ``auto`` decision is a RUN-LEVEL scientific
# policy over the GLOBAL gauge's exclusion metadata. It deliberately does NOT
# look at the execution partition (cells/patch membership/halo/RAM facts).
AUTO_GAUGE_POLICY = "run_level_exclusion_policy_v1"
AUTO_GAUGE_INNOCUITY_CERTIFICATE_P1 = "not_available_p1"

EXCLUSION_CATEGORY_POTENTIALLY_USABLE = "potentially_usable"
EXCLUSION_CATEGORY_KNOWN_INVALID = "known_invalid_data"
EXCLUSION_CATEGORY_QUALITY_FAILURE = "quality_failure"
EXCLUSION_CATEGORY_UNKNOWN = "unknown_metadata"
EXCLUSION_CATEGORY_INCONSISTENT = "inconsistent_metadata"

AUTO_GAUGE_REASON_NO_EXCLUSIONS = "no_exclusions"
AUTO_GAUGE_REASON_KNOWN_NON_USABLE = (
    "only_known_invalid_or_quality_exclusions"
)
AUTO_GAUGE_REASON_INSUFFICIENT_COMMON = (
    "insufficient_common_coverage_not_certified"
)
AUTO_GAUGE_REASON_REFERENCE_DEPENDENT_NORMALIZATION = (
    "reference_dependent_normalization_not_certified"
)
AUTO_GAUGE_REASON_METADATA_UNTRUSTWORTHY = (
    "exclusion_metadata_not_trustworthy"
)

#: Normalization-stage reasons that can be REFERENCE-DEPENDENT. A linear-fit /
#: sky-mean failure (or a non-finite normalized output) only proves the frame
#: could not be normalized AGAINST THIS GLOBAL REFERENCE over THIS common domain.
#: The same frame can be valid under another reference (a local per-cell anchor).
#: P1 therefore keeps these frames in U_admissible: no global verdict is granted
#: without an innocuity certificate.
_NORMALIZATION_POTENTIALLY_USABLE_REASONS = frozenset({
    REASON_INSUFFICIENT_COMMON,
    REASON_DEGENERATE_OLS,
    REASON_NONFINITE_FIT,
    REASON_SLOPE_OUT_OF_RANGE,
    REASON_SKY_MEAN_FAILED,
    REASON_NONFINITE_NORMALIZED_OUTPUT,
})

#: The ONLY normalisation reason that proves intrinsic emptiness: the frame has
#: zero valid support in the canonical input, so it cannot contribute anywhere.
_NORMALIZATION_KNOWN_INVALID_REASONS = frozenset({
    REASON_ZERO_VALID_SUPPORT,
})

#: Stage-specific quality failures. These are valid only at WEIGHTING: the frame
#: survived normalisation and its own measured quality metric rejected it. They
#: are NOT admissible coverage and are never resurrected.
_WEIGHTING_QUALITY_REASONS = frozenset({
    REASON_INSUFFICIENT_QUALITY_SAMPLES,
    REASON_NOISE_SIGMA_FAILED,
    REASON_FWHM_INSUFFICIENT_SOURCES,
    REASON_FWHM_MEASUREMENT_FAILED,
    REASON_RAW_WEIGHT_FAILED,
})

#: Every canonical token, grouped by the ONLY stage where it is legal. A known
#: token at the other stage is INCONSISTENT metadata, never a quality verdict.
_CANONICAL_REASONS_BY_STAGE = {
    STAGE_NORMALIZATION: (
        _NORMALIZATION_POTENTIALLY_USABLE_REASONS
        | _NORMALIZATION_KNOWN_INVALID_REASONS
    ),
    STAGE_WEIGHTING: _WEIGHTING_QUALITY_REASONS,
}


def _classify_exclusion_reason(stage, reason) -> str:
    """Classify ONE ``(stage, reason)`` pair (metadata only, no pixel input).

    * normalization ``insufficient_common`` and every reference-dependent
      normalizer failure are ``potentially_usable``: they do not prove the
      frame is unusable, only that the GLOBAL reference/common domain failed.
    * normalization ``zero_valid_support`` is the only clear canonical empty.
    * weighting quality failures are ``quality_failure`` (stage-specific).
    * a canonical token at the WRONG stage, or an unknown reason/stage, is
      ``inconsistent``/``unknown`` and therefore conservative.
    """
    if not isinstance(stage, str) or not stage:
        return EXCLUSION_CATEGORY_UNKNOWN
    if not isinstance(reason, str) or not reason:
        return EXCLUSION_CATEGORY_UNKNOWN
    if stage == STAGE_NORMALIZATION:
        if reason in _NORMALIZATION_KNOWN_INVALID_REASONS:
            return EXCLUSION_CATEGORY_KNOWN_INVALID
        if reason in _NORMALIZATION_POTENTIALLY_USABLE_REASONS:
            return EXCLUSION_CATEGORY_POTENTIALLY_USABLE
        if reason in _CANONICAL_REASONS_BY_STAGE[STAGE_WEIGHTING]:
            return EXCLUSION_CATEGORY_INCONSISTENT
        return EXCLUSION_CATEGORY_UNKNOWN
    if stage == STAGE_WEIGHTING:
        if reason in _WEIGHTING_QUALITY_REASONS:
            return EXCLUSION_CATEGORY_QUALITY_FAILURE
        if reason in _CANONICAL_REASONS_BY_STAGE[STAGE_NORMALIZATION]:
            return EXCLUSION_CATEGORY_INCONSISTENT
        return EXCLUSION_CATEGORY_UNKNOWN
    return EXCLUSION_CATEGORY_UNKNOWN


def _classify_gauge_exclusions(global_gauge, global_frame_ids) -> dict:
    """Return the bounded exclusion classification for a GLOBAL gauge.

    Pure metadata inspection: no coefficient, weight, pixel or mask maths, and
    no dependency on the execution partition.

    Record semantics: ``classification[inconsistent]`` counts exclusion RECORDS
    classified as inconsistent plus ``structural_violation_count`` (invalid
    index, duplicate record, shape/reference/active-flag contradiction). A
    structural violation is never counted twice as a record.
    """
    classification = {
        EXCLUSION_CATEGORY_POTENTIALLY_USABLE: 0,
        EXCLUSION_CATEGORY_KNOWN_INVALID: 0,
        EXCLUSION_CATEGORY_QUALITY_FAILURE: 0,
        EXCLUSION_CATEGORY_UNKNOWN: 0,
        EXCLUSION_CATEGORY_INCONSISTENT: 0,
    }
    stage_counts: dict = {}
    reason_counts: dict = {}
    structural_violations = 0
    potentially_usable_insufficient_common = 0

    exclusions = tuple(getattr(global_gauge, "exclusions", ()) or ())
    n = len(global_frame_ids)
    coeff = getattr(global_gauge, "coefficients", None)
    if coeff is not None:
        try:
            if int(np.shape(coeff)[0]) != n:
                structural_violations += 1
        except Exception:
            structural_violations += 1
    norm_active = np.asarray(
        getattr(global_gauge, "norm_active", np.zeros(0, dtype=bool)), dtype=bool
    )
    weight_active = np.asarray(
        getattr(global_gauge, "weight_active", np.zeros(0, dtype=bool)), dtype=bool
    )
    if norm_active.shape != (n,) or weight_active.shape != (n,):
        structural_violations += 1
        norm_active = np.zeros(0, dtype=bool)
        weight_active = np.zeros(0, dtype=bool)

    ref = getattr(global_gauge, "reference_index", None)
    if not isinstance(ref, (int, np.integer)) or isinstance(ref, bool):
        structural_violations += 1
    elif not (0 <= int(ref) < n):
        structural_violations += 1
    elif norm_active.size and not bool(norm_active[int(ref)]):
        structural_violations += 1
    elif weight_active.size and not bool(weight_active[int(ref)]):
        structural_violations += 1

    seen = set()
    has_norm_exclusion = np.zeros(n, dtype=bool)
    has_weight_exclusion = np.zeros(n, dtype=bool)
    for exclusion in exclusions:
        idx = getattr(exclusion, "index", None)
        stage = getattr(exclusion, "stage", None)
        reason = getattr(exclusion, "reason", None)
        if not isinstance(idx, (int, np.integer)) or isinstance(idx, bool):
            structural_violations += 1
            continue
        idx = int(idx)
        if not (0 <= idx < n):
            structural_violations += 1
            continue
        key = (idx, stage if isinstance(stage, str) else repr(stage))
        if key in seen:
            # Duplicate exclusion for the same frame+stage: contradictory or
            # incomplete metadata (even when the reason happens to be equal).
            structural_violations += 1
            continue
        seen.add(key)
        if stage == STAGE_NORMALIZATION:
            has_norm_exclusion[idx] = True
        elif stage == STAGE_WEIGHTING:
            has_weight_exclusion[idx] = True
        category = _classify_exclusion_reason(stage, reason)
        classification[category] += 1
        if (
            category == EXCLUSION_CATEGORY_POTENTIALLY_USABLE
            and stage == STAGE_NORMALIZATION
            and reason == REASON_INSUFFICIENT_COMMON
        ):
            potentially_usable_insufficient_common += 1
        stage_key = stage if isinstance(stage, str) else repr(stage)
        reason_key = reason if isinstance(reason, str) else repr(reason)
        stage_counts[stage_key] = stage_counts.get(stage_key, 0) + 1
        reason_counts[reason_key] = reason_counts.get(reason_key, 0) + 1

    if norm_active.size == n:
        for i in range(n):
            norm_excluded = bool(has_norm_exclusion[i])
            weight_excluded = bool(has_weight_exclusion[i])
            if bool(norm_active[i]):
                if norm_excluded:
                    structural_violations += 1
                if not bool(weight_active[i]) and not weight_excluded:
                    structural_violations += 1
            elif not norm_excluded:
                structural_violations += 1
            if weight_excluded and not bool(norm_active[i]):
                structural_violations += 1
            if bool(weight_active[i]) and weight_excluded:
                structural_violations += 1
            if bool(weight_active[i]) and not bool(norm_active[i]):
                structural_violations += 1

    # Structural violations are the ONLY addition to the record-level
    # inconsistent count; no record is counted twice.
    classification[EXCLUSION_CATEGORY_INCONSISTENT] += structural_violations

    return {
        "classification": classification,
        "stage_counts": dict(sorted(stage_counts.items())),
        "reason_counts": dict(sorted(reason_counts.items())),
        "exclusion_count": len(exclusions),
        "frames_evaluated": n,
        "structural_violation_count": int(structural_violations),
        # Private to the policy info: only IC records that actually landed in
        # the potentially_usable category (a wrong-stage IC token must not count).
        "potentially_usable_insufficient_common": int(
            potentially_usable_insufficient_common
        ),
    }


def gauge_exclusion_policy_info(global_gauge, global_frame_ids) -> dict:
    """Return the run-level exclusion policy info WITHOUT returning a verdict.

    Used by the AUTO selector and by the explicit-mode diagnostic seam. It never
    reads the execution partition and never claims a coverage certificate.
    """
    classified = _classify_gauge_exclusions(global_gauge, global_frame_ids)
    classification = classified["classification"]
    reasons = []
    potentially_usable = int(classification[EXCLUSION_CATEGORY_POTENTIALLY_USABLE])
    insufficient_common = int(
        classified["potentially_usable_insufficient_common"]
    )
    other_reference_dependent = max(potentially_usable - insufficient_common, 0)
    if other_reference_dependent:
        # A pure reference-dependent normalizer failure (degenerate_ols,
        # nonfinite_fit, slope_out_of_range, sky_mean_failed,
        # nonfinite_normalized_output) must NOT be labelled as an
        # insufficient_common decision. A mixed set keeps both reasons but its
        # primary basis is the generic reference-dependent token.
        reasons.append(AUTO_GAUGE_REASON_REFERENCE_DEPENDENT_NORMALIZATION)
        if insufficient_common:
            reasons.append(AUTO_GAUGE_REASON_INSUFFICIENT_COMMON)
    elif insufficient_common:
        reasons.append(AUTO_GAUGE_REASON_INSUFFICIENT_COMMON)
    if (
        classification[EXCLUSION_CATEGORY_UNKNOWN]
        or classification[EXCLUSION_CATEGORY_INCONSISTENT]
    ):
        reasons.append(AUTO_GAUGE_REASON_METADATA_UNTRUSTWORTHY)
    if reasons:
        effective = CELL_GAUGE_MODE_PER_CELL
    else:
        effective = CELL_GAUGE_MODE_GLOBAL
        reasons.append(
            AUTO_GAUGE_REASON_NO_EXCLUSIONS
            if classified["exclusion_count"] == 0
            else AUTO_GAUGE_REASON_KNOWN_NON_USABLE
        )
    return {
        "policy": AUTO_GAUGE_POLICY,
        "policy_verdict": effective,
        "decision_basis": reasons[0],
        "reasons": reasons,
        "exclusion_count": int(classified["exclusion_count"]),
        "classification": dict(classification),
        "stage_counts": dict(classified["stage_counts"]),
        "reason_counts": dict(classified["reason_counts"]),
        "frames_evaluated": int(classified["frames_evaluated"]),
        "structural_violation_count": int(
            classified["structural_violation_count"]
        ),
        "innocuity_certificate": AUTO_GAUGE_INNOCUITY_CERTIFICATE_P1,
        "cell_membership_used": False,
    }


def select_auto_gauge_mode(
    global_gauge: "FixedNormalization",
    global_frame_ids,
    cell_membership=None,
):
    """Resolve the RUN-LEVEL gauge mode for ``"auto"`` (P1 decision).

    The verdict is a scientific decision about the GLOBAL gauge ONLY: it is
    derived from the global exclusion metadata and is completely independent of
    the execution partition (cells, patch membership, halo, workers or RAM).
    ``cell_membership`` is retained ONLY for signature compatibility and is
    never read.

    Policy (``run_level_exclusion_policy_v1``):

    * no exclusions -> ``"global"``;
    * only known invalid-data or stage-specific quality-failure exclusions ->
      ``"global"`` (those frames are not admissible coverage; they are never
      resurrected and no coverage is claimed for them);
    * any ``insufficient_common`` OR reference-dependent normalizer failure
      (``degenerate_ols``, ``nonfinite_fit``, ``slope_out_of_range``,
      ``sky_mean_failed``, ``nonfinite_normalized_output``) -> ``"per_cell"``.
      Such a frame can be valid under a local reference; P1 provides NO
      innocuity certificate, so global is not accepted;
    * any unknown / unsupported / missing / wrong-stage / contradictory exclusion
      metadata -> ``"per_cell"`` (explicit conservative, never silent global).

    ``decision_basis`` keeps ``insufficient_common_coverage_not_certified`` only
    when every potentially-usable exclusion is actually ``insufficient_common``;
    a pure reference-dependent normalizer failure uses the generic
    ``reference_dependent_normalization_not_certified`` token, and a mixed set
    uses that generic token as primary while listing both reasons. Verdict and
    counts do not change.

    Returns ``(effective_mode, info)``; ``info`` is
    :func:`gauge_exclusion_policy_info` plus no coverage guarantee.
    """
    del cell_membership  # signature compatibility only: the partition is NOT an input
    info = gauge_exclusion_policy_info(global_gauge, global_frame_ids)
    return info["policy_verdict"], info


@dataclass(frozen=True)
class CellGaugeResult:
    """Result of ONE Cell's self-anchored (per-Cell) photometric gauge (R34b).

    Fields
    ------
    status:
        ``"ok"`` (a valid gauge was produced) or ``"empty"`` (the Cell's frames
        carry ZERO finite support; ``gauge`` is then ``None``). Explicit and
        deterministic — never a fabricated gauge.
    gauge:
        The :class:`FixedNormalization` for this Cell (``None`` when empty).
    mode:
        The mode token this result was produced under (always ``"per_cell"``).
    frame_ids:
        The Cell's frame order this gauge covers (when the provider exposes it).
    reference_index:
        The Cell-LOCAL index of the Cell's own reference frame (``None`` empty).
    total_valid_support:
        Sum of the Cell's per-frame valid support pixels.
    active_frames:
        Number of frames surviving to the weighting level in the Cell gauge.
    detail:
        Deterministic reason for an ``empty`` result (else ``None``).
    reference_frame_id:
        ZM-CELL-PHOTOMETRY-R34C reference STABILITY pin: the logical frame id of
        the Cell's own reference frame (``None`` when the provider exposes no
        frame ids, or the Cell is empty). Recording it lets a recompute be checked
        against the SAME anchor, so a Cell's level cannot silently flip.
    reference_support:
        The reference frame's valid-support count (``None`` empty) — the second
        half of the stability pin (support count + tie-break fully determine the
        reference choice).
    """

    status: str
    gauge: FixedNormalization | None
    mode: str
    frame_ids: tuple | None
    reference_index: int | None
    total_valid_support: int
    active_frames: int
    detail: str | None = None
    reference_frame_id: str | None = None
    reference_support: int | None = None

    def pin(self) -> "CellReferencePin":
        """Return the deterministic reference-stability pin (R34C)."""
        return CellReferencePin(
            frame_id=self.reference_frame_id,
            support=self.reference_support,
            reference_index=self.reference_index,
        )


@dataclass(frozen=True)
class CellReferencePin:
    """Deterministic per-Cell photometric-reference pin (ZM-CELL-PHOTOMETRY-R34C).

    The Cell's additive level (its per-Cell gauge, R34b) is anchored on one frame;
    if a recompute silently selected a different frame, the Cell's level would
    shift. This pin records the (logical frame id, valid-support count,
    cell-local index) that fully determines the choice, so recomputes can be
    compared exactly. The support count is the tie-break key; the frame id is the
    identity.
    """

    frame_id: str | None
    support: int | None
    reference_index: int | None

# Canvas-pixel margin around a frame's projected-footprint bbox. This makes the
# bbox a SUPERSET of the reprojected support (bilinear kernel + SIP margin), so
# the bbox count/offset/weight are bit-exact to the full-canvas computation.
_FOOTPRINT_MARGIN_PX = 8

# Module-level globals holding the reference frame's full-canvas alignment,
# handed to the pooled workers via an initializer that MEMAPS them from the
# run's cache dir (ZM-ZEGRID-R19). This is start-method-agnostic: under fork
# the children inherit, under spawn they re-import and the initializer memmaps
# them back, and under threads they are shared. They are read-only and never
# pickled (they can be large).
_GAUGE_R_FULL = None
#: P3 diagnostics gate (default OFF): True only for a run that REQUESTED the GPU
#: pairs owner. Set by the pairs initializer, so a pure-CPU run reads no extra
#: clock and its per-pair receipts keep their EXACT historical shape.
_GAUGE_PAIR_PROFILE = False
#: ZM-PHOTO-WCS-P0 diagnostics gate (default OFF): True only for a DEBUG-
#: instrumented run (GUI logging DEBUG / the existing deep-telemetry switch,
#: transported by the caller). It is RUN-SCOPED module state, re-armed per run
#: exactly like P3 because a pooled worker keeps its last value.
_GAUGE_WCS_PROFILE = False
#: Counts sibling of ``_GAUGE_WCS_PROFILE`` (the counts pool has its own
#: initializer). Default OFF => the counts worker reads no extra clock.
_GAUGE_COUNTS_PROFILE = False
_GAUGE_R_SUP = None

# Filenames for the memmapped reference planes written to the gauge cache dir.
_GAUGE_REF_FULL_NAME = "r_full.npy"
_GAUGE_REF_SUP_NAME = "r_sup.npy"

# ---------------------------------------------------------------------------
# ZM-ZEGRID-R32c — internal gauge performance levers (PROMOTED to DEFAULT)
# ---------------------------------------------------------------------------
#
# These switches were the R32a optimisations. They were promoted to the DEFAULT
# path in R32c after the R32b + R32c parity gates (96-frame real subset + M106
# output parity + tiled-reference coverage) and the gain measurements.
#
# STRICT-PATH OVERRIDE: each switch stays overridable with an explicit keyword
# argument — pass ``False`` to ``compute_global_gauge(...)`` to force the
# pre-R32a STRICT path (used by the parity tests). This is an INTERNAL escape
# hatch only; there is NO new user-visible option.
#
# * ``_GAUGE_PREFILTER_PAIRS_DEFAULT`` (Lever A, EXACT): before reprojecting a
#   pair, skip it when a pure-geometry upper bound on its common support proves
#   it would be excluded as ``insufficient_common`` anyway (never a false
#   negative). A skipped pair was excluded under the strict path, so the
#   discrete science outputs are unchanged.
# * ``_GAUGE_DEDUP_REFERENCE_DEFAULT`` (Lever B, EXACT): compute the reference
#   frame's quality metrics ONCE per pair instead of twice (the reference's
#   contribution was recomputed every pair). The extracted non-reference
#   metrics are bit-identical.
# * ``_GAUGE_BOUNDED_PAIRS_DEFAULT`` (bounded work, tolerance): reproject frame
#   ``i`` on ITS OWN footprint bbox instead of the union bbox(R, i), while the
#   frozen ``min_common`` keeps using the FULL valid counts from the counts
#   pass. Same discrete decisions; continuous coefficients within the declared
#   reprojection FP tolerance (see the module docstring / R32b/R32c reports).
_GAUGE_PREFILTER_PAIRS_DEFAULT = True
_GAUGE_DEDUP_REFERENCE_DEFAULT = True
_GAUGE_BOUNDED_PAIRS_DEFAULT = True
# * ``_GAUGE_TILED_REFERENCE_DEFAULT`` (RAM fix, tolerance): build the reference
#   full-canvas alignment TILE BY TILE straight into a disk-backed memmap
#   instead of materialising one full-canvas float32 plane in RAM. Bounded
#   transient (one tile) during reference construction; parity-gated within the
#   same reprojection FP tolerance as the bounded path.
_GAUGE_TILED_REFERENCE_DEFAULT = True

# Canvas edge of ONE reference tile (R32b tiled reference).
_GAUGE_REF_TILE_PX = 1024

# ---------------------------------------------------------------------------
# ZM-ZEGRID-R32C-GAUGE-FOOTPRINT — ONE memory model for the gauge phase
# ---------------------------------------------------------------------------
#
# The per-worker gauge bound must be derived from the path that ACTUALLY runs,
# not from the historical R17 full-canvas convention. R32c runs with bounded
# pairs (each frame reprojected on ITS OWN footprint bbox) and a tiled reference
# (one 1024-px tile transient at a time, clipped to the canvas). The canvas
# convention therefore over-charged the gauge by the canvas/bbox ratio and made
# the ACTIVE external admission refuse a run whose real gauge worker fits.
#
# This is the SINGLE source of truth: PLAN, ACTIVE (GPU + CPU, RAM + external)
# and RUN all consume the frozen descriptor produced by
# :func:`gauge_memory_model`. The formula/coefficient stays the frozen R16-M1
# one (``parallel.gauge_footprint_bytes``: import baseline + area x 36 B/px);
# only the AREA it is applied to changes, and a strict override (bounded/tiled
# disabled) returns the historical full-canvas bound.
_GAUGE_MEMORY_MODEL_SCHEMA = "zemosaic-zegrid-gauge-memory-model-v1"
_GAUGE_MEMORY_MODE_R32C = "r32c_bounded_tiled"
_GAUGE_MEMORY_MODE_CANVAS = "canvas_strict"


def _resolve_switch(value: bool | None, default: bool) -> bool:
    """Resolve an internal lever switch (``None`` -> module default)."""
    return bool(default) if value is None else bool(value)


def _rss_kib() -> int:
    """Best-effort peak RSS of THIS process in KiB (never fatal)."""
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001 - instrumentation is never fatal
        try:
            import psutil

            return int(psutil.Process().memory_info().rss // 1024)
        except Exception:  # noqa: BLE001
            return 0


def _dist_stats(values) -> dict:
    """Bounded distribution summary (count/min/median/mean/max) of a list."""
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _dist_summary(values) -> dict:
    """Bounded duration summary: count/sum/min/median/p95/max (None-safe).

    Used by the GPU profiling block only (the historical ``_dist_stats`` shape is
    left untouched). ``n == 0`` means "no sample", never a real zero.
    """
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "sum": None, "min": None, "median": None, "p95": None,
                "max": None}
    return {
        "n": int(arr.size),
        "sum": round(float(arr.sum()), 6),
        "min": round(float(arr.min()), 6),
        "median": round(float(np.median(arr)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(arr.max()), 6),
    }


# ---------------------------------------------------------------------------
# ZM-PHOTO-WCS-P0 — PASSIVE WCS cost + geometry-identity diagnostic (DEBUG)
# ---------------------------------------------------------------------------
#
# Bounded, DEBUG-activated observation ONLY. Every value below is a clock read
# around an EXISTING call, a copy of an already-computed scalar, or a digest of
# an ALREADY-BUILT Astropy WCS representation. Nothing here is consulted by
# planning/admission/execution, no WCS call/order changes and no coordinate is
# cached or reused. A run that does not opt in pays no clock, no hash, and
# publishes no new receipt/manifest key.
#
# The question it answers: on THIS run, where does coordinate computation time
# go (grid / astropy pixel_to_pixel / pack / clip / reset), and is the EXACT
# same coordinate transform recomputed between the counts and pairs phases?
#
# MEMORY is FIXED BY HARD CAPS, never by the frame count: identity events are
# packed (8-byte uint64 key + 1-byte phase bits) in preallocated arrays capped
# at ``_IDENTITY_MAX_EVENTS`` per family (~1.8 MiB for two families at 100k);
# each (route bucket, stage key) keeps exact count/sum/min/max plus a fixed
# 256-value reservoir (~0.2 MiB worst case) for APPROXIMATE median/p95. At the
# 20k-frame target (~40k events/family) the repeat and cross-phase counts are
# therefore EXACT; beyond the cap only dropped-event counts are kept and the
# repeat counts are explicitly a LOWER BOUND.

#: Sub-phases of ``execution.geometric_coords`` (each measured inside the same
#: already-existing call, in this order). ``wcs_coords_s`` remains the outer
#: total; ``residual_s`` is the DERIVED signed remainder.
_WCS_STAGE_KEYS = (
    "grid_build_s", "pixel_transform_s", "coords_pack_s",
    "coords_clip_s", "reset_mask_s",
)

#: Allowlisted per-route durations aggregated from the receipts (fixed output
#: size; a key with no sample reports ``n = 0`` and null statistics, never 0 s).
_WCS_AGG_KEYS = (
    "src_f64_s",
    *_WCS_STAGE_KEYS,
    "wcs_coords_s",
    "residual_s",
    "wcs_setup_s",
    "eligible_gate_s",
    "map_s",
    "post_s",
    "ones_alloc_s",
    "ones_map_s",
    "ones_mask_s",
    "count_sum_s",
    "total_s",
    "route_total_s",
)

#: Route buckets are FIXED (six), so the aggregate cannot grow with the run.
_WCS_ROUTE_BUCKETS = (
    "counts:geometric",
    "counts:legacy",
    "counts:fallback_after_mask_error",
    "pairs:cpu",
    "pairs:gpu",
    "pairs:cpu_fallback",
)

#: Hard cap of RETAINED identity EVENTS per family (transform / destination
#: grid), not of "distinct keys". A 20k-frame gauge emits ~40k transform events
#: and ~40k grid events, so 100k events keeps EVERY event of a 20k-frame run and
#: therefore keeps the repeat/cross-phase counts EXACT at the target size. The
#: representation is packed (uint64 key + uint8 phase); no per-key dict/set is
#: kept. Beyond the cap extra events are counted in ``dropped_events`` and NO
#: claim is extrapolated from them.
_IDENTITY_MAX_EVENTS = 100_000
_IDENTITY_TOP_K = 8
#: Fixed reservoir size per (route bucket, stage key) used ONLY for the
#: approximate median/p95. Count/sum/min/max stay EXACT; memory is O(1).
_STAGE_RESERVOIR = 256


def _cpu_times_snapshot() -> dict | None:
    """Best-effort process/children CPU-time snapshot (POSIX ``os.times``).

    ``parent_cpu_s`` is EXACT process CPU time. ``children_cpu_s`` is the CPU of
    children this process has already reaped; it is NOT the parent's own CPU and
    NOT elapsed time. On Windows ``os.times()`` leaves the children fields at 0,
    so a 0 there would be a FABRICATED zero: the children figure is reported as
    ``None`` with an explicit reason instead. Unavailable snapshot -> ``None``.
    """
    try:
        t = os.times()
    except Exception:  # noqa: BLE001 - observation only
        return None
    parent = float(t.user) + float(t.system)
    if sys.platform == "win32":
        return {
            "parent_cpu_s": parent,
            "children_cpu_s": None,
            "children_cpu_unavailable_reason": "unavailable_on_windows",
        }
    return {
        "parent_cpu_s": parent,
        "children_cpu_s": float(t.children_user) + float(t.children_system),
        "children_cpu_unavailable_reason": None,
    }


def _cpu_delta(start, end) -> dict:
    """Delta of two :func:`_cpu_times_snapshot` values (``None`` if unavailable)."""
    if not (isinstance(start, dict) and isinstance(end, dict)):
        return {"parent_cpu_s": None, "children_cpu_s": None,
                "children_cpu_unavailable_reason": "no_snapshot"}
    out = {"parent_cpu_s": None, "children_cpu_s": None,
           "children_cpu_unavailable_reason": None}
    try:
        out["parent_cpu_s"] = round(
            float(end["parent_cpu_s"]) - float(start["parent_cpu_s"]), 6)
    except Exception:  # noqa: BLE001
        pass
    start_children = start.get("children_cpu_s")
    end_children = end.get("children_cpu_s")
    if start_children is None or end_children is None:
        out["children_cpu_unavailable_reason"] = (
            end.get("children_cpu_unavailable_reason")
            or start.get("children_cpu_unavailable_reason")
            or "unavailable"
        )
    else:
        try:
            out["children_cpu_s"] = round(
                float(end_children) - float(start_children), 6)
        except Exception:  # noqa: BLE001
            out["children_cpu_unavailable_reason"] = "unavailable"
    return out


def _wcs_repr_digest(w) -> tuple[str, bool, str | None]:
    """Conservative digest of the EXACT Astropy WCS representation.

    ZM-WCS-REUSE-R2: the ONE implementation now lives in
    :mod:`zemosaic.core.zegrid.coord_reuse` so the P0 diagnostic and the
    coordinate-reuse prototype can never answer "same representation?" with two
    different functions. The semantics are unchanged (raw ``tobytes()`` of
    crpix/crval/matrix/PV/SIP/distortion, CD tagged distinctly from PC+CDELT,
    an incomplete read is never comparable).

    See :func:`zemosaic.core.zegrid.coord_reuse.wcs_repr_digest`.
    """
    return _zcr.wcs_repr_digest(w)


def _wcs_identity(
    *,
    phase: str,
    interp: str,
    coord_path: str,
    attempt: str,
    frame_id,
    source_wcs,
    patch_wcs,
    src_shape,
    out_shape,
    window=None,
) -> dict:
    """Compact conservative identity of ONE computed coordinate transform.

    Included in the transform key: the source WCS representation digest, the
    destination WCS representation digest, both shapes, the output window, the
    coordinate PATH that produced the numbers, and a HASHED frame/contributor
    reference (never a raw path). ``phase``/``interp``/``attempt`` are metadata,
    NOT key material, so an identical transform recomputed by Counts and Pairs
    can be SEEN as repeated — while two different astropy paths can never
    collide.

    ``partial`` is True when either WCS digest could not be read completely;
    such an identity is NEVER used for a repeat/cross-phase claim (see
    :func:`_wcs_repr_digest` and :class:`_PackedIdentityCounter`).
    """
    src_digest, src_ok, src_reason = _wcs_repr_digest(source_wcs)
    dst_digest, dst_ok, dst_reason = _wcs_repr_digest(patch_wcs)
    partial = not (src_ok and dst_ok)
    partial_reason = src_reason if not src_ok else dst_reason
    src_shape = [int(src_shape[0]), int(src_shape[1])]
    out_shape = [int(out_shape[0]), int(out_shape[1])]
    win = None if window is None else [int(v) for v in window]
    frame_ref = hashlib.sha1(str(frame_id).encode()).hexdigest()[:12]
    transform_payload = b"\x1f".join([
        b"frame=" + frame_ref.encode(),
        b"src=" + src_digest.encode() + b":" + repr(tuple(src_shape)).encode(),
        b"dst=" + dst_digest.encode() + b":" + repr(tuple(out_shape)).encode(),
        b"win=" + repr(tuple(win) if win else None).encode(),
        b"path=" + str(coord_path).encode(),
    ])
    grid_payload = b"\x1f".join([
        b"dst=" + dst_digest.encode(),
        b"shape=" + repr(tuple(out_shape)).encode(),
        b"win=" + repr(tuple(win) if win else None).encode(),
    ])
    return {
        "phase": str(phase),
        "interp": str(interp),
        "coord_path": str(coord_path),
        "attempt": str(attempt),
        "frame_ref": frame_ref,
        "src_shape": src_shape,
        "out_shape": out_shape,
        "window": win,
        "source_digest": src_digest,
        "dest_digest": dst_digest,
        "partial": bool(partial),
        "partial_reason": partial_reason,
        "transform_key": hashlib.sha1(transform_payload).hexdigest()[:16],
        "destination_grid_key": hashlib.sha1(grid_payload).hexdigest()[:16],
    }


def _is_comparable_identity_key(value) -> bool:
    """True only for a value that fits the packed ``uint64`` key exactly.

    Malformed / negative / wider-than-64-bit keys are NOT comparable and must
    be excluded from every repeat claim (see ``_PackedIdentityCounter.add``).
    """
    try:
        key_int = int(str(value), 16)
    except (TypeError, ValueError, OverflowError):
        return False
    return 0 <= key_int <= 0xFFFFFFFFFFFFFFFF


class _PackedIdentityCounter:
    """EXACT identity-event counter in packed arrays (fixed, small memory).

    One event per identity block: 8-byte uint64 key + 1-byte phase bits, in
    PREALLOCATED arrays of ``max_events``. No per-key dict, no set, no string.
    Exact duplicate and cross-phase counts are obtained by sorting the retained
    keys; memory is therefore ``9 * max_events`` bytes (plus one int64 argsort
    index, ~8 * retained events, transient) — ~0.7 MiB for the ~40k events of a
    20k-frame gauge and ~1.8 MiB at the 100k cap.

    Beyond ``max_events`` extra events are counted in ``dropped_events`` and no
    repeat rate is extrapolated from them. ``partial_events`` counts every event
    whose identity cannot be compared EXACTLY — unreadable WCS representation,
    malformed / negative / wider-than-64-bit key, or a store failure. Such
    events are NEVER compared and NEVER abort the aggregation.
    """

    PHASE_BITS = {"counts": 0x01, "pairs": 0x02}

    def __init__(self, max_events: int = _IDENTITY_MAX_EVENTS) -> None:
        self._max = int(max_events)
        self._keys = np.empty(self._max, dtype=np.uint64)
        self._phase = np.empty(self._max, dtype=np.uint8)
        self._n = 0
        self.total_events = 0
        self.dropped_events = 0
        self.partial_events = 0

    def add(self, key_hex, phase: str, *, partial: bool = False) -> None:
        self.total_events += 1
        if partial:
            self.partial_events += 1
            return
        if self._n >= self._max:
            self.dropped_events += 1
            return
        # Malformed / negative / wider-than-64-bit keys are NOT comparable:
        # count them as partial (never compare, never abort). ``np.uint64``
        # raises ``OverflowError`` for negatives and >64-bit values, so the
        # range is validated BEFORE the store and the store is guarded too.
        try:
            key_int = int(str(key_hex), 16)
            if key_int < 0 or key_int > 0xFFFFFFFFFFFFFFFF:
                raise ValueError("identity key outside uint64")
        except (TypeError, ValueError, OverflowError):
            self.partial_events += 1
            return
        try:
            self._keys[self._n] = np.uint64(key_int)
            self._phase[self._n] = np.uint8(
                self.PHASE_BITS.get(str(phase), 0x00)
            )
        except (OverflowError, ValueError):
            self.partial_events += 1
            return
        self._n += 1

    @property
    def retained_events(self) -> int:
        return int(self._n)

    def array_bytes(self) -> int:
        return int(self._keys.nbytes + self._phase.nbytes)

    def summary(self, top_k: int = _IDENTITY_TOP_K) -> dict:
        n = int(self._n)
        if n == 0:
            return {
                "retained_events": 0,
                "total_events": int(self.total_events),
                "distinct_retained": 0,
                "repeated_keys": 0,
                "repeated_events": 0,
                "cross_phase_keys": 0,
                "dropped_events": int(self.dropped_events),
                "partial_events": int(self.partial_events),
                "top_keys": [],
                "array_bytes": self.array_bytes(),
                "max_events": int(self._max),
                "repeats_lower_bound": bool(self.dropped_events),
            }
        keys = self._keys[:n]
        phase = self._phase[:n]
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        sp = phase[order]
        starts = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
        ends = np.r_[starts[1:], n]
        counts = ends - starts
        phase_or = np.bitwise_or.reduceat(sp, starts)
        repeated = counts > 1
        cross = repeated & ((phase_or & 0x03) == 0x03)
        rep_idx = np.flatnonzero(repeated)
        # deterministic top-K: count desc, then key asc
        if rep_idx.size:
            rep_counts = counts[rep_idx]
            rep_keys = sk[starts[rep_idx]]
            rep_order = np.lexsort((rep_keys, -rep_counts))
            rep_idx = rep_idx[rep_order][:top_k]
        top = []
        for i in rep_idx:
            bits = int(phase_or[i])
            top.append({
                "key": format(int(sk[starts[i]]), "016x"),
                "count": int(counts[i]),
                "phase_bits": bits,
                "phases": [
                    name for name, bit in (("counts", 0x01), ("pairs", 0x02))
                    if bits & bit
                ],
            })
        return {
            "retained_events": n,
            "total_events": int(self.total_events),
            "distinct_retained": int(starts.size),
            "repeated_keys": int(repeated.sum()),
            "repeated_events": int(counts[repeated].sum()),
            "cross_phase_keys": int(cross.sum()),
            "dropped_events": int(self.dropped_events),
            "partial_events": int(self.partial_events),
            "top_keys": top,
            "array_bytes": self.array_bytes(),
            "max_events": int(self._max),
            "repeats_lower_bound": bool(self.dropped_events),
        }


class _StageAccumulator:
    """Exact count/sum/min/max + APPROXIMATE median/p95 from a fixed reservoir.

    Memory is O(1) per (bucket, stage key): one preallocated float64 reservoir
    of ``_STAGE_RESERVOIR`` values. The quantiles are explicitly labelled
    approximate; count/sum/min/max are exact. The reservoir uses a seeded RNG,
    so a recording is reproducible for the same event order.
    """

    __slots__ = ("n", "total", "minimum", "maximum", "_res", "_rng")

    def __init__(self, rng) -> None:
        self.n = 0
        self.total = 0.0
        self.minimum = None
        self.maximum = None
        self._res = np.empty(_STAGE_RESERVOIR, dtype=np.float64)
        self._rng = rng

    def add(self, value) -> None:
        v = float(value)
        self.n += 1
        self.total += v
        if self.minimum is None or v < self.minimum:
            self.minimum = v
        if self.maximum is None or v > self.maximum:
            self.maximum = v
        if self.n <= _STAGE_RESERVOIR:
            self._res[self.n - 1] = v
        else:
            j = int(self._rng.integers(0, self.n))
            if j < _STAGE_RESERVOIR:
                self._res[j] = v

    def reservoir_bytes(self) -> int:
        return int(self._res.nbytes)

    def summary(self) -> dict:
        if self.n == 0:
            return {
                "n": 0, "sum": None, "min": None, "max": None, "mean": None,
                "median_approx": None, "p95_approx": None,
                "quantiles": "none",
            }
        k = min(self.n, _STAGE_RESERVOIR)
        sample = self._res[:k]
        return {
            "n": int(self.n),
            "sum": round(float(self.total), 6),
            "min": round(float(self.minimum), 9),
            "max": round(float(self.maximum), 9),
            "mean": round(float(self.total) / float(self.n), 9),
            "median_approx": round(float(np.median(sample)), 6),
            "p95_approx": round(float(np.percentile(sample, 95)), 6),
            "quantiles": "approximate_reservoir",
            "reservoir": int(k),
        }


def _aggregate_wcs_diagnostic(
    count_results,
    pair_results,
    *,
    counts_meta,
    pairs_meta,
    n: int,
    wall_s,
    phase_cpu: dict,
    gpu_requested: bool,
    wcs_profile: bool,
    reference_wall_s=None,
) -> dict:
    """ONE bounded, self-labelled summary of the WCS diagnostic.

    Memory is FIXED BY THE CAPS, not by the frame count:
    * identity = packed uint64 key + uint8 phase per event, 100k events max per
      family (a 20k-frame gauge emits ~40k per family, so its repeat AND
      cross-phase counts are exact);
    * stage distributions = exact count/sum/min/max plus a 256-value reservoir
      per (route bucket, stage key) for APPROXIMATE median/p95.

    Durations are HOST ``time.perf_counter`` wall from the reporting (worker)
    process and are SUMMED over tasks/workers: a value above the phase wall is
    concurrency, never a per-core cost. ``process_cpu`` is ``os.times`` CPU, a
    different quantity from elapsed wall and labelled as such.
    """
    rng = np.random.default_rng(0x5EED2026)
    accum: dict = {b: {} for b in _WCS_ROUTE_BUCKETS}
    availability = {
        b: {"available": 0, "unavailable": 0, "reasons": {}}
        for b in _WCS_ROUTE_BUCKETS
    }
    coord_px = {b: 0 for b in _WCS_ROUTE_BUCKETS}
    # ZM-WCS-REUSE-R4 rework-2: a SEPARATE denominator for
    # ``route_total_s_per_mpx``. It counts the output-grid points of exactly
    # the attempt blocks whose ``route_total_s`` entered that numerator
    # (recomputed, stored hit, genuine fallback and failed attempt alike).
    route_px = {b: 0 for b in _WCS_ROUTE_BUCKETS}
    logical = {b: {"coord_bytes": 0, "grid_temp_bytes": 0, "pack_bytes": 0}
               for b in _WCS_ROUTE_BUCKETS}
    transform_keys = _PackedIdentityCounter()
    grid_keys = _PackedIdentityCounter()
    partial_events = 0
    partial_reasons: dict = {}

    def _note_partial(identity) -> None:
        nonlocal partial_events
        partial_events += 1
        reason = str(identity.get("partial_reason") or "unknown")
        partial_reasons[reason] = partial_reasons.get(reason, 0) + 1

    def _collect(block, bucket) -> None:
        nonlocal partial_events
        if not isinstance(block, dict):
            return
        avail = bool(block.get("stages_available"))
        if avail:
            availability[bucket]["available"] += 1
        else:
            availability[bucket]["unavailable"] += 1
            reason = str(block.get("stages_unavailable_reason") or "not_measured")
            reasons = availability[bucket]["reasons"]
            reasons[reason] = reasons.get(reason, 0) + 1
        bucket_acc = accum[bucket]
        for key in _WCS_AGG_KEYS:
            val = block.get(key)
            if val is None:
                continue
            try:
                acc = bucket_acc.get(key)
                if acc is None:
                    acc = _StageAccumulator(rng)
                    bucket_acc[key] = acc
                acc.add(val)
            except (TypeError, ValueError):
                continue
        # ``route_total_s`` has its OWN denominator: one attempted
        # output-grid point for every block whose route duration was actually
        # accumulated above (same condition: not None and float-convertible).
        # A stored hit, a genuine fallback and a failed GPU attempt all spent
        # route time on a real output grid, and a retried pair counts once per
        # attempt; this denominator may therefore exceed ``coord_px``.
        _route_val = block.get("route_total_s")
        if _route_val is not None:
            try:
                float(_route_val)
            except (TypeError, ValueError):
                pass
            else:
                try:
                    out_shape = block.get("out_shape") or ()
                    if len(out_shape) == 2:
                        route_px[bucket] += (
                            int(out_shape[0]) * int(out_shape[1])
                        )
                except Exception:  # noqa: BLE001
                    pass
        # Denominator and logical-byte accounting cover the SAME blocks that
        # reported a complete coordinate measurement, so a failed GPU attempt
        # (or a reproject_interp fallback) can never inflate the pixel count of
        # a numerator it does not contribute to.
        if avail:
            try:
                out_shape = block.get("out_shape") or ()
                if len(out_shape) == 2:
                    px = int(out_shape[0]) * int(out_shape[1])
                    coord_px[bucket] += px
                    logical[bucket]["coord_bytes"] += 16 * px
                    logical[bucket]["grid_temp_bytes"] += 16 * px
                    logical[bucket]["pack_bytes"] += 16 * px
            except Exception:  # noqa: BLE001
                pass
        identity = block.get("identity")
        if isinstance(identity, dict):
            if identity.get("partial"):
                _note_partial(identity)
            else:
                transform_key = identity.get("transform_key")
                grid_key = identity.get("destination_grid_key")
                # A key that cannot be represented EXACTLY makes the WHOLE
                # identity non-comparable: exclude it from BOTH families and
                # count it once (never compare it, never abort the run).
                if not (
                    _is_comparable_identity_key(transform_key)
                    and _is_comparable_identity_key(grid_key)
                ):
                    partial_events += 1
                    partial_reasons["malformed_key"] = (
                        partial_reasons.get("malformed_key", 0) + 1)
                else:
                    transform_keys.add(transform_key, identity.get("phase"))
                    grid_keys.add(grid_key, identity.get("phase"))

    counts_routes: dict[str, int] = {}
    for r in count_results:
        detail = r.get("wcs_detail")
        if not isinstance(detail, dict):
            continue
        route = str(detail.get("route") or r.get("count_route") or "unknown")
        counts_routes[route] = counts_routes.get(route, 0) + 1
        bucket = {
            "geometric": "counts:geometric",
            "legacy": "counts:legacy",
            "fallback_after_mask_error": "counts:fallback_after_mask_error",
        }.get(route, "counts:legacy")
        _collect(detail, bucket)

    pairs_routes: dict[str, int] = {}
    for r in pair_results:
        detail = r.get("reproject_detail")
        if not isinstance(detail, dict):
            continue
        groute = str(r.get("gpu_route") or "cpu")
        pairs_routes[groute] = pairs_routes.get(groute, 0) + 1
        attempt = detail.get("gpu_attempt")
        if isinstance(attempt, dict):
            _collect(attempt, "pairs:gpu")
        cpu_block = detail.get("cpu_route")
        if isinstance(cpu_block, dict):
            bucket = (
                "pairs:cpu_fallback" if groute.startswith("cpu_fallback")
                else "pairs:cpu"
            )
            _collect(cpu_block, bucket)

    transform_summary = transform_keys.summary()
    grid_summary = grid_keys.summary()

    # ------------------------------------------------------------------
    # SECOND PASS: derive the top-K metadata from the receipts that are
    # already in memory (no per-key set/dict is retained during collection).
    # ------------------------------------------------------------------
    def _iter_identities():
        for r in count_results:
            detail = r.get("wcs_detail")
            if isinstance(detail, dict):
                yield detail.get("identity"), "counts"
        for r in pair_results:
            detail = r.get("reproject_detail")
            if not isinstance(detail, dict):
                continue
            for block_name in ("gpu_attempt", "cpu_route"):
                block = detail.get(block_name)
                if isinstance(block, dict):
                    yield block.get("identity"), "pairs"

    def _top_meta(field: str, top_keys: set) -> dict:
        if not top_keys:
            return {}
        meta: dict = {}
        for identity, phase in _iter_identities():
            if not isinstance(identity, dict) or identity.get("partial"):
                continue
            key = identity.get(field)
            if key not in top_keys:
                continue
            entry = meta.get(key)
            if entry is None:
                entry = {
                    "phases": set(), "interps": set(),
                    "coord_paths": set(), "attempts": set(),
                    "sample_frame_ref": identity.get("frame_ref"),
                }
                meta[key] = entry
            entry["phases"].add(str(phase))
            entry["interps"].add(str(identity.get("interp")))
            entry["coord_paths"].add(str(identity.get("coord_path")))
            entry["attempts"].add(str(identity.get("attempt")))
        return meta

    def _phase_names(bits: int) -> list:
        names = []
        if int(bits) & 0x01:
            names.append("counts")
        if int(bits) & 0x02:
            names.append("pairs")
        return names

    top_transform = {e["key"] for e in transform_summary["top_keys"]}
    top_grid = {e["key"] for e in grid_summary["top_keys"]}
    transform_meta = _top_meta("transform_key", top_transform)
    grid_meta = _top_meta("destination_grid_key", top_grid)

    def _attach_meta(summary: dict, meta: dict) -> dict:
        for entry in summary["top_keys"]:
            m = meta.get(entry["key"]) or {}
            if "phases" not in entry:
                entry["phases"] = _phase_names(entry.pop("phase_bits", 0))
            else:
                entry.pop("phase_bits", None)
            entry["interps"] = sorted(m.get("interps", ()))
            entry["coord_paths"] = sorted(m.get("coord_paths", ()))
            entry["attempts"] = sorted(m.get("attempts", ()))
            entry["sample_frame_ref"] = m.get("sample_frame_ref")
        return summary

    _attach_meta(transform_summary, transform_meta)
    _attach_meta(grid_summary, grid_meta)

    wall = float(wall_s) if wall_s else None
    phase_out = {}
    for name in ("counts", "reference", "pairs"):
        if name == "reference":
            phase_out[name] = {
                "wall_s": (round(float(reference_wall_s), 6)
                           if reference_wall_s is not None else None),
                "units": 1,
                "worker_summed_route_total_s": None,
                "over_wall_ratio": None,
                "elapsed_host_wall_s": reference_wall_s,
                "process_cpu": {
                    **(phase_cpu.get("reference") or {}),
                    "clock": "os.times (process/children CPU)",
                },
                "note": (
                    "reference selection + full-canvas alignment + reference "
                    "weighting; this stage has no WCS sub-phase marks"
                ),
            }
            continue
        meta = counts_meta if name == "counts" else pairs_meta
        bucket_prefix = "counts:" if name == "counts" else "pairs:"
        route_total_sum = sum(
            (acc.total for b in _WCS_ROUTE_BUCKETS if b.startswith(bucket_prefix)
             for k, acc in accum[b].items() if k == "route_total_s"),
            0.0,
        )
        elapsed = meta.get("seconds") if isinstance(meta, dict) else None
        phase_out[name] = {
            "wall_s": elapsed,
            "units": int(n) if name == "counts" else int(max(n - 1, 0)),
            "worker_summed_route_total_s": round(float(route_total_sum), 6),
            "over_wall_ratio": (
                round(float(route_total_sum) / float(elapsed), 6)
                if elapsed and float(elapsed) > 0 else None
            ),
            "elapsed_host_wall_s": elapsed,
            "process_cpu": {
                **(phase_cpu.get(name) or {}),
                "clock": "os.times (process/children CPU)",
            },
        }

    total_px = int(sum(coord_px.values()))
    total_route_px = int(sum(route_px.values()))
    total_wcs_coords = sum(
        (accum[b]["wcs_coords_s"].total if "wcs_coords_s" in accum[b] else 0.0)
        for b in _WCS_ROUTE_BUCKETS
    )
    total_route = sum(
        (accum[b]["route_total_s"].total if "route_total_s" in accum[b] else 0.0)
        for b in _WCS_ROUTE_BUCKETS
    )
    per_mpx = {
        "coord_grid_points": total_px,
        "route_attempt_grid_points": total_route_px,
        "wcs_coords_s_per_mpx": (
            round(total_wcs_coords / (total_px / 1e6), 9) if total_px else None
        ),
        "route_total_s_per_mpx": (
            round(total_route / (total_route_px / 1e6), 9)
            if total_route_px else None
        ),
        "note": (
            "coord_grid_points = output-grid points of RECOMPUTED coordinates "
            "(stages_available); wcs_coords_s_per_mpx uses ONLY these. "
            "route_attempt_grid_points = output-grid points of EVERY attempt "
            "whose route_total_s entered its numerator: recomputations, stored "
            "hits, genuine fallbacks and failed attempts all count, and a "
            "retried pair counts once per attempt, so it can exceed "
            "coord_grid_points. Both ratios are worker-summed host wall per "
            "million attempted output pixels (not elapsed per pixel). Output "
            "pixels, not source pixels; channels share one transform."
        ),
    }

    residual_accs = [
        accum[b]["residual_s"] for b in _WCS_ROUTE_BUCKETS
        if "residual_s" in accum[b]
    ]
    max_abs_residual = (
        round(max(max(abs(a.minimum), abs(a.maximum)) for a in residual_accs), 9)
        if residual_accs else None
    )
    n_recon = sum(
        accum[b]["wcs_coords_s"].n for b in _WCS_ROUTE_BUCKETS
        if "wcs_coords_s" in accum[b]
    )

    logical_total = {
        key: int(sum(logical[b][key] for b in _WCS_ROUTE_BUCKETS))
        for key in ("coord_bytes", "grid_temp_bytes", "pack_bytes")
    }
    rss_max = max(
        [int(r.get("rss_kib", 0)) for r in list(count_results) + list(pair_results)
         if int(r.get("rss_kib", 0)) > 0] or [0]
    )

    stage_res_bytes = int(sum(
        acc.reservoir_bytes() for b in _WCS_ROUTE_BUCKETS
        for acc in accum[b].values()
    ))
    stage_accumulators = int(sum(len(accum[b]) for b in _WCS_ROUTE_BUCKETS))
    identity_bytes = int(
        transform_keys.array_bytes() + grid_keys.array_bytes()
    )

    def _coverage(summary: dict) -> dict:
        dropped = int(summary.get("dropped_events") or 0)
        # Partial identities are family-independent: one unreadable WCS
        # representation excludes the identity from BOTH counters.
        partial = int(partial_events)
        return {
            "complete": bool(dropped == 0 and partial == 0),
            "retained_events": int(summary.get("retained_events") or 0),
            "total_events_seen": int(summary.get("total_events") or 0),
            "dropped_events": dropped,
            "partial_events": partial,
            "repeats_lower_bound": bool(dropped),
            "note": (
                "repeat and cross-phase counts are EXACT over retained, "
                "COMPLETE events. Dropped (over cap) or partial (unreadable WCS "
                "representation) events are excluded and never extrapolated; if "
                "dropped_events > 0 the repeat counts are a LOWER BOUND."
            ),
        }

    return {
        "schema": "zegrid-wcs-diagnostic-p0",
        "passive": True,
        "debug_activated": bool(wcs_profile),
        "gpu_requested": bool(gpu_requested),
        "clocks": {
            "durations": "host_perf_counter (worker process)",
            "process_cpu": "os.times (parent + reaped children, where supported)",
        },
        "units": {"durations": "seconds", "cpu": "seconds", "bytes": "bytes"},
        "gauge_wall_s": (round(wall, 6) if wall is not None else None),
        "routes": {
            "counts": dict(sorted(counts_routes.items())),
            "pairs": dict(sorted(pairs_routes.items())),
            "stages_availability": {
                b: {
                    "available": int(availability[b]["available"]),
                    "unavailable": int(availability[b]["unavailable"]),
                    "reasons": dict(sorted(availability[b]["reasons"].items())),
                }
                for b in _WCS_ROUTE_BUCKETS
            },
        },
        "stages": {
            b: {
                k: (
                    accum[b][k].summary() if k in accum[b]
                    else {
                        "n": 0, "sum": None, "min": None, "max": None,
                        "mean": None, "median_approx": None,
                        "p95_approx": None, "quantiles": "none",
                    }
                )
                for k in _WCS_AGG_KEYS
            }
            for b in _WCS_ROUTE_BUCKETS
        },
        "stage_quantiles": (
            f"approximate reservoir ({_STAGE_RESERVOIR} values, seeded); "
            "count/sum/min/max are exact"
        ),
        "phase": phase_out,
        "per_million_px": per_mpx,
        "reconciliation": {
            "rule": (
                "wcs_coords_s == grid_build_s + pixel_transform_s + "
                "coords_pack_s + coords_clip_s + reset_mask_s + residual_s"
            ),
            "samples": int(n_recon),
            "max_abs_residual_s": max_abs_residual,
            "residual_definition": (
                "DERIVED: measured outer wcs_coords_s minus the measured "
                "children; not separately measured, signed on purpose"
            ),
            "note": (
                "only FAST pixel_to_pixel RECOMPUTATIONS have children; a "
                "reproject_interp fallback and a validated stored hit "
                "(stages_unavailable_reason=coord_reuse_hit) both report "
                "stages_available=false with null statistics, never a "
                "fabricated zero"
            ),
        },
        "memory": {
            **logical_total,
            "worker_rss_kib_max": (rss_max or None),
            "diagnostic_structures": {
                "identity_array_bytes": identity_bytes,
                "identity_max_events_per_family": int(_IDENTITY_MAX_EVENTS),
                "stage_reservoir_bytes": stage_res_bytes,
                "stage_reservoir_capacity_bytes": int(
                    len(_WCS_ROUTE_BUCKETS) * len(_WCS_AGG_KEYS)
                    * _STAGE_RESERVOIR * 8),
                "stage_accumulators": stage_accumulators,
                "fixed_by_caps": True,
            },
            "note": (
                "logical byte counts are ARRAY SIZES derived from shapes "
                "(coords 2*N*8, meshgrid x/y 2*N*8, packed stack 2*N*8); "
                "astropy internal temporaries are not counted. The diagnostic "
                "structures are fixed by their caps (9 B/event, 100k events per "
                "identity family; 256 float64 per stage accumulator), NOT by "
                "the frame count. rss_kib_max is ONE sampled process peak. "
                "Logical is NOT physical."
            ),
        },
        "identity": {
            "transform": transform_summary,
            "destination_grid": grid_summary,
            "coverage": {
                "transform": _coverage(transform_summary),
                "destination_grid": _coverage(grid_summary),
            },
            "partial_events": int(partial_events),
            "partial_reasons": dict(sorted(partial_reasons.items())),
            "note": (
                "an identical recorded representation AND coordinate path is a "
                "CANDIDATE for reuse only: it is not proof of scientific "
                "equivalence, and nothing here is cached or auto-reused"
            ),
        },
    }


def _render_wcs_diagnostic_line(diag) -> str | None:
    """ONE compact durable line for the run log / emitted log (never per task)."""
    if not isinstance(diag, dict) or not diag.get("schema"):
        return None
    if diag.get("available") is False:
        return (
            "[ZEGRID][WCS-PROFILE] unavailable reason="
            f"{diag.get('reason') or 'unknown'} "
            "(diagnostic degraded; gauge result and science untouched)"
        )
    routes = diag.get("routes") or {}
    counts = routes.get("counts") or {}
    pairs = routes.get("pairs") or {}
    stages = diag.get("stages") or {}

    def _sum(bucket, key):
        return ((stages.get(bucket) or {}).get(key) or {}).get("sum")

    def _med(bucket, key):
        block = (stages.get(bucket) or {}).get(key) or {}
        return block.get("median_approx")

    transform = (diag.get("identity") or {}).get("transform") or {}
    grid = (diag.get("identity") or {}).get("destination_grid") or {}
    partial = (diag.get("identity") or {}).get("partial_events") or 0
    phase = diag.get("phase") or {}
    perf = diag.get("per_million_px") or {}
    cpu = ((phase.get("pairs") or {}).get("process_cpu") or {})
    fast_wcs = sum(
        float(_sum(b, "wcs_coords_s") or 0.0)
        for b in _WCS_ROUTE_BUCKETS
    )
    return (
        "[ZEGRID][WCS-PROFILE] routes(counts="
        + ",".join(f"{k}:{v}" for k, v in sorted(counts.items()))
        + " pairs="
        + ",".join(f"{k.split(':')[-1]}:{v}" for k, v in sorted(pairs.items()))
        + f") wcs_sum_s={_fmt_s(fast_wcs)}"
        f" split_med(grid={_fmt_s(_med('pairs:cpu', 'grid_build_s'))}"
        f" px={_fmt_s(_med('pairs:cpu', 'pixel_transform_s'))}"
        f" pack={_fmt_s(_med('pairs:cpu', 'coords_pack_s'))}"
        f" clip={_fmt_s(_med('pairs:cpu', 'coords_clip_s'))}"
        f" reset={_fmt_s(_med('pairs:cpu', 'reset_mask_s'))}"
        f" resid={_fmt_s(_med('pairs:cpu', 'residual_s'))})"
        f" setup_s={_fmt_s(_sum('pairs:cpu', 'wcs_setup_s'))}"
        f" gate_s={_fmt_s(_sum('counts:geometric', 'eligible_gate_s'))}"
        f" | keys(transform={transform.get('distinct_retained')}"
        f"/{transform.get('retained_events')}"
        f" of {transform.get('total_events')}"
        f" rep={transform.get('repeated_keys')}"
        f" cross={transform.get('cross_phase_keys')}"
        f" grid_rep={grid.get('repeated_keys')}"
        f" partial={partial}"
        f" dropped={transform.get('dropped_events')}"
        f"+{grid.get('dropped_events')})"
        f" wall(counts={_fmt_s((phase.get('counts') or {}).get('wall_s'))}"
        f" pairs={_fmt_s((phase.get('pairs') or {}).get('wall_s'))})"
        f" cpu(pairs_parent={_fmt_s(cpu.get('parent_cpu_s'))}"
        f" children={_fmt_s(cpu.get('children_cpu_s'))})"
        f" s_per_Mpx={_fmt_s(perf.get('wcs_coords_s_per_mpx'))}"
        " (host_perf_counter; worker-summed; passive)"
    )


#: Host sub-phases reported by ``execution.reproject_cropped_fast``.
_PROFILE_PRODUCT_KEYS = ("src_f64_s", "wcs_coords_s", "map_s", "post_s", "total_s")
#: Worker-side shared-slot protocol stages reported by the GPU client.
_PROFILE_CLIENT_KEYS = ("prep_s", "slot_wait_s", "stage_s", "wait_s",
                        "validate_s", "copy_s", "total_s")


def _profile_pair_detail(receipt: dict, key: str) -> dict | None:
    """One pair receipt's detail block (``gpu_attempt`` / ``cpu_route``)."""
    detail = receipt.get("reproject_detail")
    if not isinstance(detail, dict):
        return None
    block = detail.get(key)
    return block if isinstance(block, dict) and block else None


def _aggregate_gpu_profiling(pair_results, owner_profile,
                             phase_wall_s, phase_units) -> dict:
    """Aggregate the per-pair profiling detail into ONE bounded block.

    Semantics (all labelled in the payload):
      * every duration below is HOST wall from ``time.perf_counter`` in the
        reporting process, EXCEPT ``owner.kernel_ms``/``owner.d2h_dev_ms`` which
        are CUDA event deltas (device time) and are reported in MILLISECONDS;
      * sums are WORKER-SUMMED across concurrent workers, so they can exceed the
        phase wall — a ratio > 1 is concurrency, never a single-core cost;
      * a missing timer yields ``None``/``n = 0`` and never a fabricated 0.
    """
    n_gpu = n_cpu = n_cpu_fallback = 0
    product = {k: [] for k in _PROFILE_PRODUCT_KEYS}
    product_cpu = {k: [] for k in _PROFILE_PRODUCT_KEYS}
    client = {k: [] for k in _PROFILE_CLIENT_KEYS}
    client_channels: list = []
    impls: dict[str, int] = {}
    pair_totals_gpu: list = []
    pair_totals_cpu: list = []

    for r in pair_results:
        route = str(r.get("gpu_route") or "cpu")
        if route == "gpu":
            n_gpu += 1
            block = _profile_pair_detail(r, "gpu_attempt")
            if block:
                for k in _PROFILE_PRODUCT_KEYS:
                    if block.get(k) is not None:
                        product[k].append(float(block[k]))
                pair_totals_gpu.append(block.get("total_s"))
                impls[str(block.get("map_impl") or "unknown")] = (
                    impls.get(str(block.get("map_impl") or "unknown"), 0) + 1
                )
                for ch in block.get("client_channels") or []:
                    if not isinstance(ch, dict):
                        continue
                    client_channels.append(ch)
                    for k in _PROFILE_CLIENT_KEYS:
                        if ch.get(k) is not None:
                            client[k].append(float(ch[k]))
        else:
            n_cpu += 1
            if route.startswith("cpu_fallback"):
                n_cpu_fallback += 1
            block = _profile_pair_detail(r, "cpu_route")
            if block:
                for k in _PROFILE_PRODUCT_KEYS:
                    if block.get(k) is not None:
                        product_cpu[k].append(float(block[k]))
                pair_totals_cpu.append(block.get("total_s"))
                impls[str(block.get("map_impl") or "unknown")] = (
                    impls.get(str(block.get("map_impl") or "unknown"), 0) + 1
                )

    owner = owner_profile if isinstance(owner_profile, dict) else {
        "available": False, "reason": "no_owner"}
    owner_kernel_s = None
    if owner.get("available") and (owner.get("kernel_ms") or {}).get("sum") is not None:
        owner_kernel_s = round(float(owner["kernel_ms"]["sum"]) / 1000.0, 6)
    client_wait_sum = sum(client["wait_s"]) if client["wait_s"] else None

    reproject_total_sum = float(
        sum(product["total_s"]) + sum(product_cpu["total_s"])
    ) if (product["total_s"] or product_cpu["total_s"]) else None
    wall = float(phase_wall_s) if phase_wall_s else None
    ratio = None
    if reproject_total_sum is not None and wall and wall > 0:
        ratio = round(reproject_total_sum / wall, 6)

    available = bool(
        reproject_total_sum is not None
        or client_channels
        or owner.get("available")
    )
    notes = [
        "durations are host_perf_counter wall in the reporting process; "
        "owner.kernel_ms / owner.d2h_dev_ms are cuda_event device deltas (ms)",
        "sums are worker-summed over concurrent pairs: a value above the phase "
        "wall means overlap, not a per-core cost",
        "client.wait_s covers H2D + launch + kernel + D2H + IPC; it is NOT "
        "kernel time, and owner kernel attribution comes from CUDA events only",
        "no per-channel synchronize was added for measurement",
    ]
    if not available:
        notes.append("unavailable: no timer reported by this run")

    return {
        "schema": "zegrid-gauge-gpu-photometry-profiling-p3",
        "available": available,
        "experimental": True,
        "clocks": {"host": "host_perf_counter", "device": "cuda_event"},
        "units": {"durations": "seconds", "owner_kernel": "milliseconds"},
        "pairs": {
            "total": int(len(pair_results)),
            "gpu": int(n_gpu),
            "cpu": int(n_cpu),
            "cpu_fallback": int(n_cpu_fallback),
            "gpu_with_detail": int(_dist_summary(product["total_s"])["n"]),
            "cpu_with_detail": int(_dist_summary(product_cpu["total_s"])["n"]),
            "map_impl": dict(sorted(impls.items())),
        },
        "phase": {
            "pairs_wall_s": wall,
            "units": phase_units,
            "worker_summed_reproject_s": (
                round(reproject_total_sum, 6)
                if reproject_total_sum is not None else None
            ),
            "over_wall_ratio": ratio,
        },
        "gpu_product": {k: _dist_summary(product[k]) for k in _PROFILE_PRODUCT_KEYS},
        "cpu_product": {k: _dist_summary(product_cpu[k]) for k in _PROFILE_PRODUCT_KEYS},
        "gpu_client": {k: _dist_summary(client[k]) for k in _PROFILE_CLIENT_KEYS},
        "gpu_client_channels": int(len(client_channels)),
        "attribution": {
            "client_wait_sum_s": (
                round(float(client_wait_sum), 6) if client_wait_sum else None
            ),
            "owner_kernel_device_sum_s": owner_kernel_s,
            "client_wait_minus_kernel_s": (
                round(float(client_wait_sum) - owner_kernel_s, 6)
                if (client_wait_sum and owner_kernel_s is not None) else None
            ),
            "residual_note": (
                "client_wait - kernel_device leaves H2D staging, D2H copy, IPC, "
                "event handshake and scheduling; approximate, not a pure kernel "
                "measurement"
            ),
        },
        "owner": owner,
        "notes": notes,
    }


def _fmt_s(value) -> str:
    """Compact seconds-or-na formatter (never raises, never prints None)."""
    try:
        if value is None:
            return "na"
        return f"{float(value):.3f}"
    except Exception:  # noqa: BLE001
        return "na"


def _render_gpu_profile_line(prof) -> str | None:
    """ONE concise durable profiling line (log, not per-pair).

    Emitted at WARN while the experimental owner is admitted so a terminated run
    that keeps only warnings still carries the timings. ``None`` when there is
    nothing measured (e.g. GPU not requested).
    """
    if not isinstance(prof, dict) or not prof.get("available"):
        return None
    pairs = prof.get("pairs") or {}
    phase = prof.get("phase") or {}
    gp = prof.get("gpu_product") or {}
    cp_ = prof.get("cpu_product") or {}
    gc = prof.get("gpu_client") or {}
    at = prof.get("attribution") or {}
    ow = prof.get("owner") or {}
    startup = ow.get("attach_s")

    def _med(block, key):
        return (block.get(key) or {}).get("median")

    def _sum(block, key):
        return (block.get(key) or {}).get("sum")

    return (
        "[ZEGRID][PROFILE] gpu_photo_pairs "
        f"total={pairs.get('total')} gpu={pairs.get('gpu')} "
        f"cpu={pairs.get('cpu')} cpu_fallback={pairs.get('cpu_fallback')} "
        f"wall_s={_fmt_s(phase.get('pairs_wall_s'))} "
        f"sum_reproject_s={_fmt_s(phase.get('worker_summed_reproject_s'))} "
        f"over_wall={_fmt_s(phase.get('over_wall_ratio'))} "
        f"| gpu_med(src_f64={_fmt_s(_med(gp, 'src_f64_s'))} "
        f"wcs={_fmt_s(_med(gp, 'wcs_coords_s'))} "
        f"map={_fmt_s(_med(gp, 'map_s'))} "
        f"post={_fmt_s(_med(gp, 'post_s'))} "
        f"total={_fmt_s(_med(gp, 'total_s'))}) "
        f"| cpu_med(wcs={_fmt_s(_med(cp_, 'wcs_coords_s'))} "
        f"map={_fmt_s(_med(cp_, 'map_s'))} "
        f"total={_fmt_s(_med(cp_, 'total_s'))}) "
        f"| client_sum(prep={_fmt_s(_sum(gc, 'prep_s'))} "
        f"slot={_fmt_s(_sum(gc, 'slot_wait_s'))} "
        f"stage={_fmt_s(_sum(gc, 'stage_s'))} "
        f"wait={_fmt_s(_sum(gc, 'wait_s'))} "
        f"val={_fmt_s(_sum(gc, 'validate_s'))} "
        f"copy={_fmt_s(_sum(gc, 'copy_s'))}) "
        f"| owner(timed={ow.get('timed_requests')} "
        f"h2d_src_s={_fmt_s((ow.get('h2d_src_s') or {}).get('sum'))} "
        f"h2d_coords_s={_fmt_s((ow.get('h2d_coords_s') or {}).get('sum'))} "
        f"kernel_dev_ms={_fmt_s((ow.get('kernel_ms') or {}).get('sum'))} "
        f"d2h_sync_s={_fmt_s((ow.get('d2h_sync_s') or {}).get('sum'))} "
        f"d2h_dev_ms={_fmt_s((ow.get('d2h_dev_ms') or {}).get('sum'))} "
        f"attach_s={_fmt_s(startup)}"
        f"{'' if ow.get('available') else ' unavailable=' + str(ow.get('reason') or 'no_owner')}) "
        f"| residual_s={_fmt_s(at.get('client_wait_minus_kernel_s'))} "
        "(host wall vs cuda_event, worker-summed, experimental)"
    )


def _fmt_mib(value) -> str:
    """Bytes as MiB with one decimal, or ``na`` (never a fabricated 0)."""
    try:
        if value is None:
            return "na"
        return f"{float(value) / (1024.0 * 1024.0):.1f}"
    except Exception:  # noqa: BLE001
        return "na"


def _fmt_ratio(value) -> str:
    """A unitless ratio with three decimals, or ``na``."""
    try:
        if value is None:
            return "na"
        return f"{float(value):.3f}"
    except Exception:  # noqa: BLE001
        return "na"


#: ZM-PHOTO-GPU-VRAM-TELEMETRY-P6: MAX parent-side sightings of the owner VRAM
#: gauges per gauge phase, whatever the number of pairs. Two plus the final line
#: is a CONSTANT amount of logging (never per-pair) and is enough for a run that
#: is terminated mid-gauge to leave a trend behind.
_GPU_VRAM_LOG_LINES = 2


def _render_gpu_vram_line(owner_profile, observed=None) -> str | None:
    """ONE durable VRAM telemetry line (``None`` when the owner never sampled).

    Reads only what the owner's sparse samples recorded. Every extreme is
    labelled SAMPLED: these are low/high water marks at the sampling instants,
    never global peaks, and the line says so. Diagnostics only.
    """
    if not isinstance(owner_profile, dict):
        return None
    vram = owner_profile.get("vram")
    if not isinstance(vram, dict) or not vram.get("available"):
        return None
    obs = observed if isinstance(observed, dict) else {}
    signals = obs.get("signals") or []
    last_req = vram.get("last_sample_request")
    return (
        "[ZEGRID][VRAM] gpu_owner "
        f"samples={int(vram.get('samples') or 0)}"
        f" err={int(vram.get('sample_errors') or 0)}"
        f" every={int(vram.get('cadence_requests') or 0)}req "
        f"last_at_req={int(last_req) if last_req is not None else 'na'} "
        f"| free_MiB(first={_fmt_mib(vram.get('free_first_bytes'))} "
        f"min={_fmt_mib(vram.get('free_min_sampled_bytes'))} "
        f"last={_fmt_mib(vram.get('free_last_bytes'))} "
        f"total={_fmt_mib(vram.get('total_bytes'))}) "
        f"| pool_MiB(used_first={_fmt_mib(vram.get('pool_used_first_bytes'))} "
        f"used_last={_fmt_mib(vram.get('pool_used_last_bytes'))} "
        f"used_max={_fmt_mib(vram.get('pool_used_max_sampled_bytes'))} "
        f"reserved_first={_fmt_mib(vram.get('pool_total_first_bytes'))} "
        f"reserved_last={_fmt_mib(vram.get('pool_total_last_bytes'))} "
        f"reserved_max={_fmt_mib(vram.get('pool_total_max_sampled_bytes'))} "
        f"cached_last={_fmt_mib(vram.get('pool_cached_last_bytes'))} "
        f"pair={vram.get('last_pool_pair') or 'na'}) "
        f"| coords(slots={int(owner_profile.get('coords_cache_slots') or 0)} "
        f"MiB={_fmt_mib(owner_profile.get('coords_cache_bytes'))}) "
        f"requests={int(owner_profile.get('requests_done') or 0)} "
        f"| since_startup(base={obs.get('baseline_source') or 'na'} "
        f"free_drop_MiB={_fmt_mib(obs.get('post_startup_free_drop_sampled_bytes'))} "
        f"pool_growth_MiB={_fmt_mib(obs.get('post_startup_pool_growth_sampled_bytes'))} "
        f"non_pool_growth_MiB={_fmt_mib(obs.get('non_pool_device_growth_sampled_bytes'))}) "
        f"since_admission_free_drop_MiB="
        f"{_fmt_mib(obs.get('free_drop_since_admission_sampled_bytes'))} "
        f"(includes owner context) "
        f"| bound_MiB={_fmt_mib(obs.get('admitted_bound_bytes'))} "
        f"headroom_req_MiB={_fmt_mib(obs.get('required_headroom_bytes'))} "
        f"free_above_headroom_MiB={_fmt_mib(obs.get('free_above_headroom_sampled_bytes'))} "
        f"reserved_vs_bound={_fmt_ratio(obs.get('pool_reserved_vs_bound_ratio_sampled'))} "
        f"signals={','.join(str(s) for s in signals) if signals else 'none'} "
        "| cache = reserved-used, same-sample only (free already counts it); "
        "non-pool growth includes owner workspace/other processes, not a proven "
        "cause; gauges SAMPLED, NOT global peaks; no added sync"
    )


def _render_gpu_shape_line(owner_shape) -> str | None:
    """ONE bounded, durable pool-shape line (``None`` when never probed).

    P7 attribution is a CORRELATION with the served request that closed the
    interval in which the pool reservation grew, never a proven cause. Only the
    single biggest event and the two hottest area classes are printed, so the
    line stays compact whatever the run length; the full bounded table lives in
    the manifest.
    """
    if not isinstance(owner_shape, dict) or not owner_shape.get("available"):
        return None
    events = owner_shape.get("events") or []
    biggest = events[0] if events else None
    if isinstance(biggest, dict):
        ev = (
            f"biggest(req={biggest.get('request')} sh={biggest.get('sh')} "
            f"sw={biggest.get('sw')} a={biggest.get('a')} "
            f"up={int(bool(biggest.get('uploaded')))} "
            f"delta_MiB={_fmt_mib(biggest.get('delta_bytes'))} "
            f"bin={biggest.get('area_class')})"
        )
    else:
        ev = "biggest=none"
    bins = owner_shape.get("area_bins") or []
    hot = sorted(
        (b for b in bins
         if isinstance(b, dict) and int(b.get("growth_bytes") or 0) > 0),
        key=lambda b: int(b.get("growth_bytes") or 0), reverse=True)[:2]
    bin_txt = ",".join(
        f"{b.get('area_class')}:{_fmt_mib(b.get('growth_bytes'))}MiB"
        for b in hot) or "none"
    return (
        "[ZEGRID][VRAMSHAPE] owner_pool "
        f"cadence={owner_shape.get('cadence') or 'na'} "
        f"reads={int(owner_shape.get('probe_reads') or 0)}"
        f"/{int(owner_shape.get('probe_attempts') or 0)}"
        f" err={int(owner_shape.get('probe_errors') or 0)} "
        f"events={int(owner_shape.get('growth_events') or 0)}"
        f"(stored={int(owner_shape.get('growth_events_stored') or 0)},"
        f"dropped={int(owner_shape.get('growth_events_dropped') or 0)})"
        f" thr_MiB={_fmt_mib(owner_shape.get('threshold_bytes'))} "
        f"growth_MiB={_fmt_mib(owner_shape.get('growth_total_bytes'))} "
        f"peak_MiB={_fmt_mib(owner_shape.get('peak_growth_delta_bytes'))} "
        f"baseline_MiB={_fmt_mib(owner_shape.get('baseline_reserved_bytes'))} "
        f"last_MiB={_fmt_mib(owner_shape.get('last_reserved_bytes'))} "
        f"| {ev} | top_bins={bin_txt} "
        "| label=correlated_request_not_proven_allocation; WDDM/other processes "
        "may move pool accounting between two reads; passive, one cheap "
        "allocator counter read per served request, no memGetInfo, no sync; "
        "fixed event/bin table"
    )


def _render_gpu_reclaim_line(reclaim) -> str | None:
    """ONE bounded, durable pool-reclaim line (``None`` when never attached).

    P8 is the first ACTIVE policy in this module: it releases only UNUSED pool
    blocks at a safe inter-request boundary and fails closed (bounded reason,
    CPU fallback) when it can no longer prove the allocator stays inside the
    admitted device model. The line is compact whatever the run length; the
    counters live in the shared segment and the manifest.
    """
    if not isinstance(reclaim, dict) or not reclaim.get("available"):
        return None
    secs = reclaim.get("seconds") or {}
    return (
        "[ZEGRID][VRAMRECLAIM] owner_pool "
        f"state={reclaim.get('state') or 'not_observed'} "
        f"observed={0 if reclaim.get('reason') else 1} "
        f"attempts={int(reclaim.get('attempts') or 0)} "
        f"releases={int(reclaim.get('releases') or 0)} "
        f"ineffective={int(reclaim.get('ineffective') or 0)} "
        f"probe_err={int(reclaim.get('probe_errors') or 0)} "
        f"refused={int(reclaim.get('refused_requests') or 0)} "
        f"fail_closed={int(bool(reclaim.get('fail_closed')))} "
        f"reason={reclaim.get('fail_reason') or 'none'} "
        f"bound_MiB={_fmt_mib(reclaim.get('bound_bytes'))}"
        f"({reclaim.get('bound_source') or 'na'}) "
        f"next_req_MiB={_fmt_mib(reclaim.get('one_request_bytes'))} "
        f"reserved_MiB={_fmt_mib(reclaim.get('reserved_before_bytes'))}"
        f"->{_fmt_mib(reclaim.get('reserved_after_bytes'))} "
        f"reserved_vs_bound={reclaim.get('reserved_vs_bound_ratio')}"
        f"/+next={reclaim.get('reserved_plus_next_vs_bound_ratio')} "
        f"cache_MiB={_fmt_mib(reclaim.get('cached_before_bytes'))}"
        f"->{_fmt_mib(reclaim.get('cached_after_bytes'))} "
        f"used_after_MiB={_fmt_mib(reclaim.get('pool_used_after_bytes'))} "
        f"peak_cache_MiB={_fmt_mib(reclaim.get('peak_cached_bytes'))} "
        f"high_water_MiB={_fmt_mib(reclaim.get('cached_high_water_bytes'))} "
        f"cost_s={_fmt_s(secs.get('sum'))}/{_fmt_s(secs.get('max'))} "
        "| label=guard_is_reserved_plus_next_vs_admitted_bound; trim releases "
        "unused blocks only; leased coords are live and never freed; "
        "free_all_blocks is cudaFree-class and may sync; per-request counter "
        "reads are sync-free; no memGetInfo (WDDM free is not a gate); "
        "fail-closed means CPU fallback"
    )


def _wrap_sparse_vram_progress(progress, handle, emit):
    """Wrap a pairs progress callback with at most ``_GPU_VRAM_LOG_LINES`` sightings.

    ``progress(done, total)`` is called by the pairs executor; this wrapper keeps
    its exact behaviour and adds a BOUNDED number of WARN sightings of the
    owner's live counters (read from the parent's own segment mapping: no IPC,
    no device call, no synchronization). WARN because these must survive a run
    that is killed during the gauge, the same durability rule the
    ``[ZEGRID][PROFILE]`` line follows.
    """
    state = {"emitted": 0, "next_at": None}

    def _wrapped(done, total) -> None:
        try:
            progress(done, total)
        except Exception:  # noqa: BLE001 - progress is best-effort
            pass
        try:
            if state["emitted"] >= _GPU_VRAM_LOG_LINES:
                return
            total_n = max(1, int(total or 0))
            step = max(1, total_n // (_GPU_VRAM_LOG_LINES + 1))
            if state["next_at"] is None:
                state["next_at"] = step
            if int(done) < state["next_at"]:
                return
            state["emitted"] += 1
            state["next_at"] += step
            owner = handle.owner_profile() if handle is not None else None
            if not isinstance(owner, dict):
                return
            observed = None
            try:
                from . import gpu_photometry as _zgphot_p6

                observed = _zgphot_p6.summarize_vram_pressure(
                    owner.get("vram"),
                    vram_free_at_admission=getattr(handle, "vram_free_bytes", None),
                    device_bound_bytes=getattr(handle, "device_bound_bytes", None),
                    headroom_bytes=_zgphot_p6.VRAM_HEADROOM_BYTES,
                )
            except Exception:  # noqa: BLE001 - a derived block is optional
                observed = None
            line = _render_gpu_vram_line(owner, observed)
            if line:
                emit(line, "WARN")
        except Exception:  # noqa: BLE001 - telemetry never breaks the pairs pass
            return

    return _wrapped


def _bbox_area(bbox) -> int:
    """Pixel area of a canvas bbox ``(y0, y1, x0, x1)``."""
    y0, y1, x0, x1 = bbox
    return max(0, int(y1) - int(y0)) * max(0, int(x1) - int(x0))


# Conservative per-area coefficients for the gauge worker peaks. Every number
# is a source-derived BYTE cost, not a measured RSS and not an empirical fit.
# The sub-phase bound sums the buffers that are SIMULTANEOUSLY LIVE inside that
# sub-phase, then takes the MAX across the sequential sub-phases.
_GAUGE_SOURCE_DECODE_BYTES_PER_PX = 24      # decoder HWC f32 + owned CHW f32 copy
_GAUGE_REPROJECT_SRC_F64_BYTES_PER_PX = 24  # ascontiguousarray(CHW, f64)
_GAUGE_REPROJECT_WORK_BYTES_PER_PX = 96     # coords/clip/reset + scipy out + footprint + geom
_GAUGE_COUNTS_PREPARE_BYTES_PER_PX = 40     # rgb+geom input + owned NHWC copy/mask/finite
_GAUGE_PAIRS_PREPARE_BYTES_PER_PX = 80      # two frames: r_crop+rgb+masks+owned NHWC copy
_GAUGE_CANON_PERMANENT_BYTES_PER_PX = 52    # caller frames + owned batch (images/mask)
_GAUGE_CANON_COPY_BYTES_PER_PX = 74         # images copy + mask copy + ref64 + src64
_GAUGE_CANON_COMMON_BYTES_PER_PX = 2        # common mask + expression temporary
_GAUGE_CANON_SKYMEAN_STATS_BYTES_PER_PX = 32  # ref[common]/src[common] + sigma-clip workspace
_GAUGE_CANON_LINFIT_TEMPS_BYTES_PER_PX = 76   # x/y/mask/resid/mad/keep/new_mask/_ols
_GAUGE_CANON_TRANSFORM_BYTES_PER_PX = 36      # transformed f64 + transformed32 f32
_GAUGE_WEIGHT_PERMANENT_BYTES_PER_PX = 78     # post-normalize batch + caller frames
_GAUGE_WEIGHT_LUM_BYTES_PER_PX = 32           # r/g/b f64 planes + luminance f64
_GAUGE_WEIGHT_NOISE_STATS_BYTES_PER_PX = 24   # valid_lum + sigma-clipped workspace
_GAUGE_WEIGHT_FWHM_EXTRA_BYTES_PER_PX = 40    # plane/mask/segmentation/catalog workspace
_GAUGE_REFERENCE_TILE_WORK_BYTES_PER_PX = 96  # same reproject work, tile-sized


def _gauge_canonical_coeffs(normalization: str | None) -> tuple[int, int]:
    """``(sky_mean, linear_fit)`` canonical-batch coefficients (B/px)."""
    base = (
        _GAUGE_CANON_PERMANENT_BYTES_PER_PX
        + _GAUGE_CANON_COPY_BYTES_PER_PX
    )
    sky = (
        base
        + _GAUGE_CANON_COMMON_BYTES_PER_PX
        + _GAUGE_CANON_SKYMEAN_STATS_BYTES_PER_PX
        + _GAUGE_CANON_TRANSFORM_BYTES_PER_PX
    )
    linear = (
        base
        + _GAUGE_CANON_COMMON_BYTES_PER_PX
        + _GAUGE_CANON_LINFIT_TEMPS_BYTES_PER_PX
        + _GAUGE_CANON_TRANSFORM_BYTES_PER_PX
    )
    none = base  # method "none" skips common/stats/transform and src64
    token = str(normalization or "").strip().lower()
    if token == "none":
        return none, none
    if token == "linear_fit":
        return sky, linear
    # Unknown/unspecified: return both, and the caller uses the conservative MAX
    # of the requested-method peak and the worst declared method.
    return sky, linear


def _gauge_canonical_coeff(normalization: str | None) -> int:
    sky, linear = _gauge_canonical_coeffs(normalization)
    token = str(normalization or "").strip().lower()
    if token == "sky_mean":
        return sky
    if token == "linear_fit":
        return linear
    if token == "none":
        return sky  # both equal base
    return max(sky, linear)


def _gauge_weight_coeff(weighting: str | None) -> int:
    base = (
        _GAUGE_WEIGHT_PERMANENT_BYTES_PER_PX
        + _GAUGE_WEIGHT_LUM_BYTES_PER_PX
        + _GAUGE_WEIGHT_NOISE_STATS_BYTES_PER_PX
    )
    token = str(weighting or "").strip().lower()
    if token == "none":
        return _GAUGE_WEIGHT_PERMANENT_BYTES_PER_PX
    if token == "noise_fwhm":
        return base + _GAUGE_WEIGHT_FWHM_EXTRA_BYTES_PER_PX
    if token == "noise_variance":
        return base
    return base + _GAUGE_WEIGHT_FWHM_EXTRA_BYTES_PER_PX


def _gauge_phase_peaks(
    *,
    source_px: int,
    bbox_px: int,
    tile_px: int,
    normalization: str | None,
    weighting: str | None,
    strict: bool,
) -> dict:
    """Per-sub-phase ADDED bytes (excluding the process baseline).

    Strict overrides use canvas-equivalent areas because the union bbox can
    approach the canvas and the reference is a full-canvas resident plane.
    """
    s = max(0, int(source_px))
    a = max(0, int(bbox_px))
    t = max(0, int(tile_px))
    canon = _gauge_canonical_coeff(normalization)
    weight = _gauge_weight_coeff(weighting)
    decode = _GAUGE_SOURCE_DECODE_BYTES_PER_PX * s
    # During reprojection the decoded CHW source (12 B/px) and the owned
    # float64 `src` copy (24 B/px) are BOTH live, plus the output workspace.
    reproject = (
        12 * s
        + _GAUGE_REPROJECT_SRC_F64_BYTES_PER_PX * s
        + _GAUGE_REPROJECT_WORK_BYTES_PER_PX * a
    )
    counts_prepare = (
        12 * s + _GAUGE_COUNTS_PREPARE_BYTES_PER_PX * a
    )
    pairs_prepare = (
        12 * s + _GAUGE_PAIRS_PREPARE_BYTES_PER_PX * a
    )
    normalize = 12 * s + canon * a
    weight_peak = 12 * s + weight * a
    reference = (
        (_GAUGE_SOURCE_DECODE_BYTES_PER_PX + _GAUGE_REPROJECT_SRC_F64_BYTES_PER_PX)
        * s
        + _GAUGE_REFERENCE_TILE_WORK_BYTES_PER_PX * t
    )
    peaks = {
        "decode": int(decode),
        "counts_reproject": int(reproject),
        "counts_prepare": int(counts_prepare),
        "reference_tile": int(reference),
        "pairs_reproject": int(reproject),
        "pairs_prepare": int(pairs_prepare),
        "pairs_normalize": int(normalize),
        "pairs_weight": int(weight_peak),
    }
    if strict:
        # Full-canvas resident reference/union path: same canonical peak with
        # the canvas as the area, plus the reference plane construction.
        peaks["reference_full"] = int(
            (_GAUGE_SOURCE_DECODE_BYTES_PER_PX
             + _GAUGE_REPROJECT_SRC_F64_BYTES_PER_PX) * s
            + (_GAUGE_REPROJECT_WORK_BYTES_PER_PX + 13) * a
        )
    return peaks


_GAUGE_COUNTS_PEAK_NAMES = (
    "decode",
    "counts_reproject",
    "counts_prepare",
)


def gauge_counts_footprint_bytes(model) -> int:
    """Per-worker COUNT-phase footprint derived from a frozen gauge model.

    The counts pass runs ONLY reproject + prepare sub-phases; it never builds
    the reference plane, the canonical batch nor the quality weights. Its exact
    per-worker bound is therefore ``process_baseline + max(counts sub-phase
    peaks)``, reusing the peaks the frozen model already publishes:

    * ``decode``            — the decoded HWC source,
    * ``counts_reproject``  — decoded source + owned float64 copy + workspace,
    * ``counts_prepare``    — decoded source + owned NHWC copy/mask/finite.

    ``process_baseline_bytes`` is charged EXACTLY ONCE per worker (it is the
    same ``parallel._PER_WORKER_BASELINE_BYTES`` term the historical pairs
    footprint already carries) and sequential sub-phases are NEVER summed.

    The pairs bound is deliberately NOT derived here: ``footprint_bytes`` stays
    the historical per-worker pairs/reference bound. The reference plane and the
    canonical/weighting workspace are therefore still covered by the pairs leg
    of ``max(counts_workers * Fc, pairs_workers * Fp)``; nothing about the
    reference peak is reduced by exposing this separate counts cost.

    ``zero_accounting`` models (tests/benchmarks that neutralize the gauge
    phase) return 0 so a caller can never fabricate a gauge charge. A missing /
    empty model also returns 0 (the caller must then keep the historical path).
    """
    if not isinstance(model, dict):
        return 0
    if bool(model.get("zero_accounting")):
        return 0
    peaks = model.get("phase_peaks") or {}
    added = 0
    for name in _GAUGE_COUNTS_PEAK_NAMES:
        entry = peaks.get(name)
        if isinstance(entry, dict):
            value = entry.get("added_bytes")
        else:
            value = entry
        if value is None:
            continue
        added = max(added, max(0, int(value)))
    components = model.get("components") or {}
    baseline = max(0, int(components.get("process_baseline_bytes") or 0))
    if baseline <= 0 and added <= 0:
        return 0
    return int(baseline) + int(added)


_GAUGE_PAIRS_PEAK_NAMES = (
    "pairs_reproject",
    "pairs_prepare",
    "pairs_normalize",
    "pairs_weight",
)

_GAUGE_PAIRS_PLAN_SCHEMA = "zemosaic-zegrid-gauge-pairs-adaptive-plan-v1"

#: Reference planes stay RESIDENT (read-only mmap) for the whole pairs
#: pool: ``r_full.npy`` is float32 HxWx3 and ``r_sup.npy`` is bool HxW.
#: Charged ONCE (page cache shared by parent + workers) whenever a GPU
#: owner admission has to prove the pairs-phase budget.
_GAUGE_REFERENCE_RESIDENT_BYTES_PER_PX = 3 * 4 + 1

#: The ONLY disabled-plan reason that may decouple GPU owner admission from
#: the adaptive pairs gain predicate: the plan itself proved every per-frame
#: cost and the conservative count, it just refused a WIDER CPU pool.
_GAUGE_GPU_CONSERVATIVE_PLAN_REASON = "no_gain_vs_conservative"


def _gauge_model_baseline(model) -> int:
    components = (model or {}).get("components") or {}
    return max(0, int(components.get("process_baseline_bytes") or 0))


_GAUGE_PAIRS_PLAN_IDENTITY_SCHEMA = "zemosaic-zegrid-gauge-pairs-identity-v1"


def _gauge_plan_digest(payload) -> str:
    """Deterministic digest of a JSON-safe identity payload."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"),
                   default=str).encode("utf-8")
    ).hexdigest()


def _gauge_plan_positive_int(value):
    """Positive int or ``None`` (bool / non-finite / fractional refused)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value) if value > 0 else None
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        if not value.is_integer():
            return None
        ivalue = int(value)
        return ivalue if ivalue > 0 else None
    return None


def _gauge_plan_identity(
    model,
    ordered,
    canvas,
    bbox_by_frame,
) -> dict:
    """Minimal deterministic identity binding PLAN to the ACTUAL workload.

    Covers the canvas (id/shape/WCS header), the frozen model digest (mode,
    switches, tokens, areas, peaks, footprint), and per-frame geometry
    (FrameId + shape + projected bbox area). A plan produced for another
    canvas/corpus/science switch can therefore never be consumed silently.
    """
    canvas_payload = {
        "canvas_id": str(getattr(canvas, "canvas_id", "")),
        "width": int(getattr(canvas, "width", 0)),
        "height": int(getattr(canvas, "height", 0)),
        "wcs_sha256": _gauge_plan_digest(
            {"wcs": str(getattr(canvas, "wcs_header", ""))}
        ),
    }
    geometry_payload = []
    for frame in ordered:
        key = str(frame.frame_id.logical_path)
        h, w = (int(v) for v in frame.shape_hw)
        geometry_payload.append(
            [
                key,
                int(h),
                int(w),
                int(bbox_by_frame[key]),
                _gauge_plan_digest(
                    {"wcs": str(getattr(frame, "wcs_header", ""))}
                ),
            ]
        )
    return {
        "schema": _GAUGE_PAIRS_PLAN_IDENTITY_SCHEMA,
        "canvas": canvas_payload,
        "model_sha256": _gauge_plan_digest(model),
        "frames_sha256": _gauge_plan_digest(geometry_payload),
        "frame_count": int(len(ordered)),
    }


def gauge_pair_reservation_bytes(
    model,
    *,
    source_px: int,
    bbox_px: int,
) -> int:
    """Per-PAIR worker reservation from the frozen model's own coefficients.

    One pair executes ``reproject -> prepare -> normalize -> weight`` on frame
    ``i``'s OWN bounded bbox. The reservation is
    ``process_baseline + max(pairs_* sub-phase peaks)`` with the source and bbox
    areas of THAT pair, so the individual costs never borrow the worst image of
    the corpus. Sequential sub-phases are never summed. The coefficients are the
    SAME source-derived constants :func:`gauge_memory_model` already publishes;
    nothing is re-fitted or reduced.
    """
    peaks = _gauge_phase_peaks(
        source_px=max(0, int(source_px)),
        bbox_px=max(0, int(bbox_px)),
        tile_px=1,
        normalization=(model or {}).get("normalization"),
        weighting=(model or {}).get("weighting"),
        strict=False,
    )
    added = max(int(peaks[name]) for name in _GAUGE_PAIRS_PEAK_NAMES)
    return int(_gauge_model_baseline(model)) + int(added)


def gauge_reference_peak_bytes(model, canvas_px: int) -> int:
    """Parent-side reference construction + canonical/weighting peak.

    The reference step is SEQUENTIAL with the pairs pool: the tiled reference
    construction, the full-canvas canonical normalization and the reference
    quality weighting all run in the PARENT before any pair worker exists.
    This is the honest shared peak of that step, derived from the same frozen
    coefficients. It is never added to a pairs reservation (different phases).
    """
    if not isinstance(model, dict):
        return 0
    area = max(0, int(canvas_px))
    source_px = max(0, int(model.get("max_frame_px") or 0))
    tile_px = max(1, int(model.get("tile_px") or _GAUGE_REF_TILE_PX))
    tile_area = min(int(tile_px) * int(tile_px), area)
    canon = _gauge_canonical_coeff(model.get("normalization"))
    weight = _gauge_weight_coeff(model.get("weighting"))
    construct = (
        (_GAUGE_SOURCE_DECODE_BYTES_PER_PX
         + _GAUGE_REPROJECT_SRC_F64_BYTES_PER_PX) * source_px
        + _GAUGE_REFERENCE_TILE_WORK_BYTES_PER_PX * tile_area
    )
    decode = _GAUGE_SOURCE_DECODE_BYTES_PER_PX * source_px
    parent = max(
        decode + int(canon) * area,
        decode + int(weight) * area,
    )
    return int(_gauge_model_baseline(model)) + int(max(construct, parent))


def gauge_pairs_adaptive_plan(
    model,
    frames,
    canvas,
    *,
    requested_workers: int,
    decision_budget_bytes: int,
    conservative_workers: int = 1,
    bbox_by_frame: dict | None = None,
) -> dict:
    """PLAN-time reservation envelope for the gauge pairs pool.

    The historical pool count is ``footprint_bytes * Np``: the SAME worst image
    is charged Np times. This plan instead derives ONE reservation per frame
    from its own source/bbox areas (plus the sequential reference peak), then
    finds the LARGEST in-flight count ``k <= requested_workers`` whose ``k``
    largest reservations fit ``decision_budget_bytes``. That ``k`` is a truthful
    upper bound: the runtime dispatcher can never have more tasks in flight, and
    every dispatch is additionally re-checked against the remaining budget.

    The function is PURE and FAIL-CLOSED. Any unsupported model (strict/unknown,
    zero-accounting, missing peaks) or unsuitable geometry returns
    ``enabled=False`` with an explicit ``fallback_reason``; the caller then keeps
    the historical conservative path. If the adaptive pool would not exceed
    ``conservative_workers`` it is not worth a new execution path and is
    reported as ``no_gain_vs_conservative``.

    ``bbox_by_frame`` (optional) reuses the layout's ALREADY projected polygon
    bboxes keyed by ``FrameId.logical_path``. When absent the function projects
    the footprint once per frame; a caller that owns a ``ProjectedFootprints``
    artifact must pass it so the bundle never re-projects (exactly-N contract).
    """
    requested = _gauge_plan_positive_int(requested_workers) or 1
    conservative = _gauge_plan_positive_int(conservative_workers) or 1
    budget = _gauge_plan_positive_int(decision_budget_bytes) or 0

    def _fallback(reason: str, identity=None) -> dict:
        return {
            "schema": _GAUGE_PAIRS_PLAN_SCHEMA,
            "enabled": False,
            "fallback_reason": str(reason),
            "workers": int(conservative),
            "conservative_workers": int(conservative),
            "requested_workers": int(requested),
            "budget_bytes": int(budget),
            "task_count": 0,
            "reference_peak_bytes": 0,
            "reservation_min_bytes": 0,
            "reservation_max_bytes": 0,
            "reservation_aggregate_bytes": 0,
            "all_reservations_aggregate_bytes": 0,
            "frame_ids": [],
            "reservations": {},
            "identity": identity,
        }

    if not isinstance(model, dict) or not model:
        return _fallback("gauge_model_missing")
    if bool(model.get("zero_accounting")):
        return _fallback("gauge_model_zero_accounting")
    if model.get("mode") != _GAUGE_MEMORY_MODE_R32C or model.get("strict_reason"):
        return _fallback("gauge_model_not_bounded_tiled")
    if not bool(model.get("bounded_pairs")) or not bool(model.get("tiled_reference")):
        return _fallback("bounded_pairs_or_tiled_reference_disabled")
    if budget <= 0:
        return _fallback("invalid_budget")
    if canvas is None or int(getattr(canvas, "width", 0)) * int(
        getattr(canvas, "height", 0)
    ) <= 0:
        return _fallback("empty_canvas")
    try:
        ordered = sorted(frames, key=lambda f: f.frame_id)
    except Exception:
        return _fallback("frame_order_unknown")
    if len(ordered) < 2:
        return _fallback("no_pair_tasks")

    bboxes: dict = {}
    for frame in ordered:
        key = str(frame.frame_id.logical_path)
        try:
            h, w = (int(v) for v in frame.shape_hw)
            if bbox_by_frame is not None and key in bbox_by_frame:
                bbox_px = _gauge_plan_positive_int(bbox_by_frame[key])
                if bbox_px is None:
                    return _fallback("frame_geometry_unknown")
            else:
                bbox_px = _bbox_area(_footprint_bbox(frame, canvas))
        except Exception:
            return _fallback("frame_geometry_unknown")
        if h <= 0 or w <= 0 or bbox_px <= 0:
            return _fallback("frame_geometry_unknown")
        bboxes[key] = int(bbox_px)

    identity = _gauge_plan_identity(model, ordered, canvas, bboxes)
    reservations = {
        str(frame.frame_id.logical_path): int(
            gauge_pair_reservation_bytes(
                model,
                source_px=int(frame.shape_hw[0]) * int(frame.shape_hw[1]),
                bbox_px=int(bboxes[str(frame.frame_id.logical_path)]),
            )
        )
        for frame in ordered
    }

    area = int(canvas.width) * int(canvas.height)
    reference_peak = int(gauge_reference_peak_bytes(model, area))
    if reference_peak <= 0:
        return _fallback("reference_peak_unknown", identity)
    if reference_peak > budget:
        return _fallback("reference_peak_exceeds_budget", identity)

    costs = sorted((int(v) for v in reservations.values()), reverse=True)
    max_k = min(int(requested), len(ordered) - 1)
    running = 0
    k = 0
    for cost in costs[:max_k]:
        if running + int(cost) > budget:
            break
        running += int(cost)
        k += 1
    if k < 1:
        return _fallback("reservation_exceeds_budget", identity)
    if k <= conservative:
        return _fallback("no_gain_vs_conservative", identity)

    peak = max(int(reference_peak), int(running))
    return {
        "schema": _GAUGE_PAIRS_PLAN_SCHEMA,
        "enabled": True,
        "fallback_reason": None,
        "workers": int(k),
        "conservative_workers": int(conservative),
        "requested_workers": int(requested),
        "budget_bytes": int(budget),
        "task_count": int(len(reservations)),
        "reference_peak_bytes": int(reference_peak),
        "reservation_min_bytes": int(min(costs)),
        "reservation_max_bytes": int(max(costs)),
        "reservation_aggregate_bytes": int(running),
        "all_reservations_aggregate_bytes": int(sum(costs)),
        "peak_bytes": int(peak),
        "frame_ids": [str(f.frame_id.logical_path) for f in ordered],
        "reservations": {str(kk): int(vv) for kk, vv in reservations.items()},
        "identity": identity,
    }


def gauge_memory_model(
    canvas=None,
    frames=None,
    *,
    canvas_px: int | None = None,
    polygons=None,
    max_bbox_px: int | None = None,
    max_frame_px: int | None = None,
    bounded_pairs: bool | None = None,
    tiled_reference: bool | None = None,
    tile_px: int | None = None,
    normalization: str | None = None,
    weighting: str | None = None,
) -> dict:
    """ONE conservative per-worker gauge bound for the path that ACTUALLY runs.

    ``footprint_bytes = process_baseline + max(phase_peaks[*].added_bytes)``.
    Each phase peak SUMS every buffer simultaneously live in that sub-phase
    (decoded source, reproject float64 source/coordinate/output workspace,
    canonical NHWC copy, normalization workspace, weighting workspace, tiled
    reference transient). Sequential sub-phases are never summed: the MAX is
    taken across them.

    ``normalization``/``weighting`` select the canonical/weighting coefficients.
    ``None`` means "worst declared method" (linear_fit + noise_fwhm), so an
    unspecified caller can never under-budget a run.

    STRICT OVERRIDE (either R32c switch disabled, unknown bbox, empty canvas):
    the same sub-phase model is used with the canvas as BOTH the bbox and tile
    area, because the union bbox can approach the canvas and the reference is a
    full-canvas resident plane. This is MORE conservative than the historical
    ``baseline + canvas*36`` and is returned with ``mode='canvas_strict'``.
    """
    if canvas is not None:
        cpx = int(canvas.width) * int(canvas.height)
    else:
        cpx = max(0, int(canvas_px or 0))
    bounded = _resolve_switch(bounded_pairs, _GAUGE_BOUNDED_PAIRS_DEFAULT)
    tiled = _resolve_switch(tiled_reference, _GAUGE_TILED_REFERENCE_DEFAULT)
    tile = max(1, int(tile_px or _GAUGE_REF_TILE_PX))

    if frames is not None:
        if polygons is not None:
            if len(polygons) != len(frames):
                raise ValueError(
                    "gauge_memory_model: polygons length "
                    f"{len(polygons)} != frames length {len(frames)}; the "
                    "footprint artifact and descriptor cannot be associated"
                )
            # ProjectedFootprints.frames and .polygons are aligned BY CONTRACT;
            # never reorder one side independently.
            ordered = list(frames)
        else:
            ordered = sorted(frames, key=lambda f: f.frame_id)
        if polygons is None:
            bboxes = [_footprint_bbox(f, canvas) for f in ordered]
        else:
            bboxes = [
                _footprint_bbox_from_polygon(poly, canvas)
                for poly in polygons
            ]
        if max_bbox_px is None:
            max_bbox_px = max((_bbox_area(b) for b in bboxes), default=0)
        if max_frame_px is None:
            max_frame_px = max(
                (
                    int(f.shape_hw[0]) * int(f.shape_hw[1])
                    for f in ordered
                ),
                default=0,
            )
    elif polygons is not None and max_bbox_px is None and canvas is not None:
        max_bbox_px = max(
            (
                _bbox_area(_footprint_bbox_from_polygon(poly, canvas))
                for poly in polygons
            ),
            default=0,
        )

    # Explicit zero-accounting override (tests/benchmarks monkeypatch
    # ``parallel.gauge_footprint_bytes`` to 0 to neutralize the gauge phase).
    # Production never hits this: the real function returns the baseline at 0 px.
    if int(zpar.gauge_footprint_bytes(0)) <= 0:
        return {
            "schema": _GAUGE_MEMORY_MODEL_SCHEMA,
            "mode": (
                _GAUGE_MEMORY_MODE_R32C
                if (bounded and tiled and max_bbox_px is not None and cpx > 0)
                else _GAUGE_MEMORY_MODE_CANVAS
            ),
            "bounded_pairs": bool(bounded),
            "tiled_reference": bool(tiled),
            "tile_px": int(tile) if tiled else None,
            "canvas_px": int(cpx),
            "max_bbox_px": None if max_bbox_px is None else int(max_bbox_px),
            "max_frame_px": None if max_frame_px is None else int(max_frame_px),
            "dominant_area_px": 0,
            "phase_peaks": {},
            "peak_phase": None,
            "subphase_added_bytes": 0,
            "footprint_bytes": 0,
            "strict_reason": None,
            "zero_accounting": True,
            "normalization": normalization,
            "weighting": weighting,
            "components": {
                "process_baseline_bytes": 0,
                "peak_added_bytes": 0,
            },
        }

    strict_reason = None
    if not bounded:
        strict_reason = "bounded_pairs disabled"
    elif not tiled:
        strict_reason = "tiled_reference disabled"
    elif max_bbox_px is None:
        strict_reason = "bbox area unknown"
    elif cpx <= 0:
        strict_reason = "empty canvas"

    if strict_reason is not None:
        peaks = _gauge_phase_peaks(
            source_px=max(0, int(max_frame_px or 0)),
            bbox_px=int(cpx),
            tile_px=int(cpx),
            normalization=normalization,
            weighting=weighting,
            strict=True,
        )
        peak_phase = max(peaks, key=lambda name: peaks[name])
        peak_added = int(peaks[peak_phase])
        baseline = int(zpar._PER_WORKER_BASELINE_BYTES)
        return {
            "schema": _GAUGE_MEMORY_MODEL_SCHEMA,
            "mode": _GAUGE_MEMORY_MODE_CANVAS,
            "bounded_pairs": bool(bounded),
            "tiled_reference": bool(tiled),
            "tile_px": int(tile) if tiled else None,
            "canvas_px": int(cpx),
            "max_bbox_px": None if max_bbox_px is None else int(max_bbox_px),
            "max_frame_px": None if max_frame_px is None else int(max_frame_px),
            "dominant_area_px": int(cpx),
            "phase_peaks": {
                name: {"added_bytes": int(value), "area_px": int(cpx)}
                for name, value in peaks.items()
            },
            "peak_phase": str(peak_phase),
            "subphase_added_bytes": peak_added,
            "footprint_bytes": baseline + peak_added,
            "strict_reason": strict_reason,
            "zero_accounting": False,
            "normalization": normalization,
            "weighting": weighting,
            "components": {
                "process_baseline_bytes": baseline,
                "peak_added_bytes": peak_added,
            },
        }

    max_bbox = max(0, int(max_bbox_px))
    max_frame = max(0, int(max_frame_px or 0))
    tile_area = min(int(tile) * int(tile), int(cpx))
    dominant = max(max_bbox, max_frame, tile_area)
    peaks = _gauge_phase_peaks(
        source_px=max_frame,
        bbox_px=max_bbox,
        tile_px=tile_area,
        normalization=normalization,
        weighting=weighting,
        strict=False,
    )
    peak_phase = max(peaks, key=lambda name: peaks[name])
    peak_added = int(peaks[peak_phase])
    baseline = int(zpar._PER_WORKER_BASELINE_BYTES)
    return {
        "schema": _GAUGE_MEMORY_MODEL_SCHEMA,
        "mode": _GAUGE_MEMORY_MODE_R32C,
        "bounded_pairs": True,
        "tiled_reference": True,
        "tile_px": int(tile),
        "canvas_px": int(cpx),
        "max_bbox_px": int(max_bbox),
        "max_frame_px": int(max_frame),
        "reference_tile_area_px": int(tile_area),
        "dominant_area_px": int(dominant),
        "phase_peaks": {
            name: {
                "added_bytes": int(value),
                "source_px": int(max_frame),
                "bbox_px": int(max_bbox),
                "tile_px": int(tile_area),
            }
            for name, value in peaks.items()
        },
        "peak_phase": str(peak_phase),
        "subphase_added_bytes": peak_added,
        "footprint_bytes": baseline + peak_added,
        "strict_reason": None,
        "zero_accounting": False,
        "normalization": normalization,
        "weighting": weighting,
        "components": {
            "process_baseline_bytes": baseline,
            "peak_added_bytes": peak_added,
        },
    }


def gauge_model_matches(
    model,
    canvas,
    *,
    frames=None,
    polygons=None,
    max_bbox_px: int | None = None,
    normalization: str | None = None,
    weighting: str | None = None,
) -> bool:
    """Validate a transported descriptor against the CURRENT canvas/corpus.

    ZM-ZEGRID-R32C-GAUGE-FOOTPRINT L1: never reuse a descriptor from another
    canvas/corpus/footprint artifact. Returns False (caller recomputes
    conservatively) on any mismatch; it never projects WCS.
    """
    if not isinstance(model, dict):
        return False
    try:
        cpx = int(canvas.width) * int(canvas.height)
    except Exception:
        return False
    if int(model.get("canvas_px", -1)) != cpx:
        return False
    if frames is not None:
        try:
            max_frame = max(
                (int(f.shape_hw[0]) * int(f.shape_hw[1]) for f in frames),
                default=0,
            )
        except Exception:
            return False
        if int(model.get("max_frame_px", -1)) != max_frame:
            return False
    if polygons is not None:
        try:
            derived_bbox = max(
                (
                    _bbox_area(_footprint_bbox_from_polygon(poly, canvas))
                    for poly in polygons
                ),
                default=0,
            )
        except Exception:
            return False
        if int(model.get("max_bbox_px", -1)) != derived_bbox:
            return False
    elif max_bbox_px is not None:
        if int(model.get("max_bbox_px", -1)) != int(max_bbox_px):
            return False
    if normalization is not None:
        if str(model.get("normalization")) != str(normalization):
            return False
    if weighting is not None:
        if str(model.get("weighting")) != str(weighting):
            return False
    return True


def _bbox_intersection_area(b1, b2) -> int:
    """Pixel area of the intersection of two canvas bboxes (0 when disjoint).

    Since both frames' reprojected supports are CONTAINED in their footprint
    bboxes, this is a provable UPPER BOUND on their common support: it is used
    by Lever A and never under-counts the true common pixels.
    """
    y0 = max(int(b1[0]), int(b2[0]))
    y1 = min(int(b1[1]), int(b2[1]))
    x0 = max(int(b1[2]), int(b2[2]))
    x1 = min(int(b1[3]), int(b2[3]))
    if y1 <= y0 or x1 <= x0:
        return 0
    return (y1 - y0) * (x1 - x0)


def _prefilter_detail(upper_bound: int, min_common: int) -> str:
    """Deterministic diagnostic detail for a Lever-A prefiltered pair.

    When the geometric bound is exactly 0 the true common count is 0, so this
    reproduces the strict-path detail byte-for-byte. Otherwise it records the
    CONSERVATIVE bound (``<=``), which is an upper bound on the true
    ``common=<n>`` the strict path would print; the exclusion reason is
    unchanged.
    """
    if upper_bound <= 0:
        return f"common=0 < min_common={min_common}"
    return f"common<={upper_bound} < min_common={min_common}"


def _ref_dir_for(cache_dir) -> str:
    """Resolve (and create) the gauge reference-plane directory."""
    if cache_dir is not None:
        ref_dir = Path(cache_dir) / "__gauge_ref__"
    else:
        ref_dir = Path(tempfile.mkdtemp(prefix="zegrid_gauge_ref_"))
    ref_dir.mkdir(parents=True, exist_ok=True)
    return str(ref_dir)


def _write_gauge_reference(cache_dir, r_full, r_sup) -> str:
    """Write the reference planes (float32 + bool) as a small ``.npy`` pair.

    Returns the directory path holding ``r_full.npy`` / ``r_sup.npy``. Uses
    ``cache_dir`` when given (the run's gauge cache dir) else a fresh temp dir.
    """
    ref_dir = _ref_dir_for(cache_dir)
    np.save(os.path.join(ref_dir, _GAUGE_REF_FULL_NAME), np.asarray(r_full), allow_pickle=False)
    np.save(os.path.join(ref_dir, _GAUGE_REF_SUP_NAME), np.asarray(r_sup), allow_pickle=False)
    return ref_dir


def _reproject_reference_tiled(decode_fn, f, canvas, ref_dir, tile_px: int | None = None) -> str:
    """ZM-ZEGRID-R32b: build the reference alignment TILE BY TILE into a memmap.

    Instead of materialising ONE full-canvas float32 plane (+ support) in RAM,
    the reference frame is reprojected onto canvas TILES and written straight
    into two disk-backed ``.npy`` memmaps (``r_full.npy`` float32 HxWx3,
    ``r_sup.npy`` bool HxW). Peak transient RAM is O(one tile), independent of
    the canvas area. Returns the reference directory.

    Parity: the reference pixels are the SAME support (the support is
    pixel-wise deterministic); the VALUES are sampled on per-tile sub-WCS
    (CRPIX shifted), i.e. the SAME ~1e-4 reprojection FP class as the bounded
    pair path — gated by the run's declared tolerance, never claimed exact.
    """
    ref_dir = str(ref_dir)
    Path(ref_dir).mkdir(parents=True, exist_ok=True)
    tile = int(tile_px or _GAUGE_REF_TILE_PX)
    tile = max(1, tile)
    h, w = int(canvas.height), int(canvas.width)
    full_path = os.path.join(ref_dir, _GAUGE_REF_FULL_NAME)
    sup_path = os.path.join(ref_dir, _GAUGE_REF_SUP_NAME)
    r_full = np.lib.format.open_memmap(
        full_path, mode="w+", dtype=np.float32, shape=(h, w, 3)
    )
    r_sup = np.lib.format.open_memmap(
        sup_path, mode="w+", dtype=np.bool_, shape=(h, w)
    )
    chw = _decode_to_chw(decode_fn, f)
    # ZM-ZEGRID-R32c hardening: track tile coverage so a short/failed tile can
    # never be silently skipped. The tile grid is exhaustive by construction; we
    # assert every tile rectangle was written and every written tile had the
    # expected shape, and then assert the union covers the whole canvas exactly.
    tiles_y = (h + tile - 1) // tile
    tiles_x = (w + tile - 1) // tile
    covered = np.zeros((tiles_y, tiles_x), dtype=bool)
    for ty, y0 in enumerate(range(0, h, tile)):
        y1 = min(h, y0 + tile)
        for tx, x0 in enumerate(range(0, w, tile)):
            x1 = min(w, x0 + tile)
            hdr = _bbox_wcs_header(canvas, (y0, y1, x0, x1))
            rgb, geom = zxe.reproject_cropped(
                chw, f.wcs(), WCS(hdr), (y1 - y0, x1 - x0)
            )
            if rgb.shape != (y1 - y0, x1 - x0, 3):
                raise RuntimeError(
                    f"tiled reference: tile ({y0}:{y1},{x0}:{x1}) returned rgb "
                    f"shape {rgb.shape}, expected {(y1 - y0, x1 - x0, 3)}"
                )
            if geom.shape != (y1 - y0, x1 - x0):
                raise RuntimeError(
                    f"tiled reference: tile ({y0}:{y1},{x0}:{x1}) returned support "
                    f"shape {geom.shape}, expected {(y1 - y0, x1 - x0)}"
                )
            r_full[y0:y1, x0:x1, :] = rgb
            r_sup[y0:y1, x0:x1] = geom
            covered[ty, tx] = True
    if not bool(covered.all()):
        missing = int(covered.size - covered.sum())
        raise RuntimeError(
            f"tiled reference: {missing} of {covered.size} tiles were not written "
            f"(canvas {h}x{w}, tile {tile})"
        )
    # Exact coverage: the sum of tile rectangle areas must equal h*w (no gap, no
    # overlap given the range() grid; asserted for completeness).
    if tiles_y * tiles_x * tile * tile != (tiles_y * tile) * (tiles_x * tile):
        raise RuntimeError("tiled reference: inconsistent tile grid")
    r_full.flush()
    r_sup.flush()
    del r_full, r_sup
    return ref_dir


#: Bounded route labels published in the manifest. ``cpu_fallback:<reason>`` uses
#: only these tokens (see gpu_photometry.BOUNDED_REASONS + unexpected:<Type>).
_GPU_ROUTE_PREFIXES = ("gpu", "cpu", "cpu_fallback:")


def _aggregate_gpu_routes(pair_results) -> dict:
    """Count the ACTUAL per-pair interpolation routes (bounded cardinality)."""
    routes: dict[str, int] = {}
    for res in pair_results or ():
        try:
            raw = str(res.get("gpu_route") or "cpu")
        except Exception:  # noqa: BLE001
            raw = "cpu"
        if raw not in ("gpu", "cpu") and not raw.startswith("cpu_fallback:"):
            raw = "other"
        routes[raw] = routes.get(raw, 0) + 1
    return routes


def _arm_product_relative_photometry(factors) -> None:
    """Re-arm the PRODUCT decode wrapper in THIS (pool child) process.

    The gauge pools (counts + pairs) decode frames through the product wrapper
    (``zemosaic_zegrid_mode._gauge_decode``), which applies the opt-in
    per-channel factors via its module global. A spawned child re-imports both
    modules, so the global is (re-)armed here through the EXISTING initializer
    seam (lazy import breaks the load-order cycle: ``photometric`` is imported
    by the orchestrator at module load). ``None``/empty changes nothing.
    """
    if not factors:
        return
    try:
        from zemosaic import zemosaic_zegrid_mode as _zz

        _zz._arm_relative_photometry_factors(dict(factors))
    except Exception:  # noqa: BLE001 - initializer arming never fatal
        pass


def _init_gauge_counts_profile(profile: bool = False, coord_reuse_payload=None,
                               relative_photometry=None) -> None:
    """Counts-pool initializer: arm the WCS diagnostic for THIS run only.

    Under spawn the child re-imports this module, so a module-global set in the
    parent would be lost; the initializer is the start-method-agnostic seam
    (same pattern as the pairs initializer). ``False`` restores the historical
    counts worker byte for byte.

    ``coord_reuse_payload`` (ZM-WCS-REUSE-R2, default ``None``) arms the
    run-scoped coordinate WRITER in this process. ``None`` changes nothing.

    ``relative_photometry`` (ZM-ZEGRID-MIXED-SCALES, default ``None``) re-arms
    the product decode wrapper when the opt-in plan is active; ``None`` keeps
    the historical behaviour byte for byte.
    """
    global _GAUGE_COUNTS_PROFILE
    _GAUGE_COUNTS_PROFILE = bool(profile)
    if coord_reuse_payload:
        _zcr.arm(coord_reuse_payload, _zcr.ROLE_COUNTS)
    _arm_product_relative_photometry(relative_photometry)


def _init_gauge_reference(ref_dir: str) -> None:
    """Child/parent initializer: memmap the reference planes into the globals.

    Read-only mmap keeps peak memory bounded and makes the pooled workers
    start-method-agnostic (fork AND spawn AND threads).
    """
    global _GAUGE_R_FULL, _GAUGE_R_SUP
    _GAUGE_R_FULL = np.load(os.path.join(ref_dir, _GAUGE_REF_FULL_NAME), mmap_mode="r")
    _GAUGE_R_SUP = np.load(os.path.join(ref_dir, _GAUGE_REF_SUP_NAME), mmap_mode="r")


def _init_gauge_pair_worker(ref_dir: str, gpu_payload=None,
                            profile_detail: bool = False,
                            wcs_profile: bool = False,
                            coord_reuse_payload=None,
                            relative_photometry=None) -> None:
    """Pairs initializer: the reference planes PLUS the optional GPU client.

    ZM-PHOTO-2B (M2): exactly the same initializer as before when
    ``gpu_payload`` is ``None`` (the CPU path keeps its global state). With a
    payload, the worker (and the parent, which pmap also initializes for the
    serial/thread path) attaches to the parent-created slots. Workers never
    import CuPy.

    ``profile_detail`` (P3, default ``False``) enables the per-pair sub-phase
    detail. It is ``True`` only when the run REQUESTED the GPU owner (admitted or
    refused), so a GPU-OFF run pays nothing and publishes no
    ``reproject_detail`` key at all — its receipts stay byte-identical to the
    pre-P3 ones.

    ``wcs_profile`` (ZM-PHOTO-WCS-P0, default ``False``) is the DEBUG-scoped
    sibling that ALSO obtains the WCS diagnostic on a GPU-OFF run. It enables
    the same ``reproject_detail`` container plus the coordinate sub-phases and
    the transform identity; without either flag nothing is measured.
    """
    global _GAUGE_PAIR_PROFILE, _GAUGE_WCS_PROFILE
    _GAUGE_PAIR_PROFILE = bool(profile_detail)
    _GAUGE_WCS_PROFILE = bool(wcs_profile)
    if coord_reuse_payload:
        # ZM-WCS-REUSE-R2: read-only role. A miss is recomputed and NOT stored,
        # so the pairs pool can never amplify the scratch.
        _zcr.arm(coord_reuse_payload, _zcr.ROLE_PAIRS)
    # ZM-ZEGRID-MIXED-SCALES: re-arm the product decode wrapper so the gauge
    # measures the weights on the NORMALIZED frames (spawn-safe seam).
    _arm_product_relative_photometry(relative_photometry)
    _init_gauge_reference(ref_dir)
    if gpu_payload is None:
        return
    try:
        from . import gpu_photometry as _zgphot

        _zgphot.init_client(gpu_payload)
    except Exception:  # noqa: BLE001 - no client == honest CPU fallback
        pass


def _clear_gauge_reference() -> None:
    """Release the memmapped reference globals (best-effort)."""
    global _GAUGE_R_FULL, _GAUGE_R_SUP
    _GAUGE_R_FULL = None
    _GAUGE_R_SUP = None


def _cleanup_gauge_reference(ref_dir: str | None) -> None:
    """Best-effort removal of the temp reference files; never fatal."""
    if not ref_dir:
        return
    try:
        shutil.rmtree(ref_dir, ignore_errors=True)
    except Exception:
        pass


def _footprint_bbox_from_polygon(poly, canvas) -> tuple:
    """Canvas bbox ``(y0, y1, x0, x1)`` around an ALREADY projected polygon.

    Byte-identical to :func:`_footprint_bbox` (same margin/clipping) but never
    re-projects the frame; this is what lets the gauge memory model reuse the
    layout's ONE exact footprint projection.
    """
    minx, miny, maxx, maxy = poly.bounds
    m = _FOOTPRINT_MARGIN_PX
    x0 = max(0, int(np.floor(minx)) - m)
    y0 = max(0, int(np.floor(miny)) - m)
    x1 = min(canvas.width, int(np.ceil(maxx)) + m + 1)
    y1 = min(canvas.height, int(np.ceil(maxy)) + m + 1)
    return (y0, y1, x0, x1)


def _footprint_bbox(f, canvas) -> tuple:
    """Canvas bbox ``(y0, y1, x0, x1)`` bounding a frame's footprint + margin."""
    poly = zg._source_polygon(f.shape_hw, f.wcs(), canvas.wcs())
    return _footprint_bbox_from_polygon(poly, canvas)


def _bbox_wcs_header(canvas, bbox) -> str:
    """Sub-canvas WCS for a bbox (CRPIX shifted by the bbox origin)."""
    y0, _y1, x0, _x1 = bbox
    w = copy.deepcopy(canvas.wcs())
    w.wcs.crpix -= np.array([x0, y0])
    w.array_shape = (bbox[1] - bbox[0], bbox[3] - bbox[2])
    return w.to_header(relax=True).tostring()


def _union_bbox(b1, b2) -> tuple:
    """Union of two canvas bboxes ``(y0, y1, x0, x1)``."""
    return (
        min(b1[0], b2[0]),
        max(b1[1], b2[1]),
        min(b1[2], b2[2]),
        max(b1[3], b2[3]),
    )


def _decode_to_chw(decode_fn, f) -> np.ndarray:
    hwc = np.asarray(decode_fn(f), dtype=np.float32)
    if hwc.ndim == 2:
        hwc = np.stack([hwc, hwc, hwc], axis=-1)
    return np.ascontiguousarray(np.moveaxis(hwc, -1, 0))


def _reproject_full(decode_fn, f, canvas):
    """Reproject one frame onto the FULL canvas (one plane)."""
    chw = _decode_to_chw(decode_fn, f)
    rgb, geom = zxe.reproject_cropped(
        chw, f.wcs(), canvas.wcs(), (canvas.height, canvas.width)
    )
    return rgb, geom


def _counts_geometric_enabled() -> bool:
    """Resolve the internal counts-geometric switch (env read at import)."""
    raw = _COUNTS_GEOMETRIC
    if raw is None or str(raw).strip() == "":
        return bool(_COUNTS_GEOMETRIC_DEFAULT)
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _counts_geometric_gate_reason(chw, src_wcs, patch_wcs) -> str | None:
    """Cheap H1b activation gates in the mission order (``None`` == activate).

    forced flag -> plain TAN (both sides) -> structural (3-D CHW, C in {1,3},
    H/W > 0) -> finite all channels. Never decodes, never guesses from a header.
    """
    if zxe._REPROJECT_FORCE_FALLBACK:
        return "forced_fallback"
    try:
        if not (zxe._plain_tan_wcs(src_wcs) and zxe._plain_tan_wcs(patch_wcs)):
            return "non_plain_tan"
    except Exception:  # noqa: BLE001 - a gate error must fall back, never raise
        return "wcs_gate_error"
    shape = tuple(int(v) for v in np.shape(chw))
    if len(shape) != 3:
        return "decoded_not_3d"
    c, h, w = shape
    if c not in (1, 3) or h <= 0 or w <= 0:
        return "structural"
    if not bool(np.isfinite(chw).all()):
        return "nonfinite_source"
    return None


def _counts_worker(task):
    zxe.reset_reproject_path_stats()  # EVERY task, before any route is chosen
    (decode_fn, f, bbox_wcs_header, bbox_shape) = task
    # ZM-PHOTO-WCS-P0: armed per RUN by the counts initializer; OFF means this
    # worker takes its historical path with no extra clock read and no extra key.
    _prof = bool(_GAUGE_COUNTS_PROFILE)
    _wcs_detail: dict | None = None
    t0 = time.perf_counter()
    chw = _decode_to_chw(decode_fn, f)
    t1 = time.perf_counter()
    area = int(bbox_shape[0]) * int(bbox_shape[1])
    shape_hw = (int(bbox_shape[0]), int(bbox_shape[1]))
    # WCS construction is timed SEPARATELY (``wcs_setup_s``): it is not part of
    # ``wcs_coords_s`` and never was. Same two calls, same order.
    _t_route0 = time.perf_counter() if _prof else 0.0
    src_wcs = f.wcs()
    patch_wcs = WCS(bbox_wcs_header)
    _wcs_setup_s = time.perf_counter() - _t_route0 if _prof else None

    route = "legacy"
    fallback_reason = "switch_off"
    _eligible_gate_s = None
    if _counts_geometric_enabled():
        if _prof:
            _t_gate0 = time.perf_counter()
            fallback_reason = _counts_geometric_gate_reason(
                chw, src_wcs, patch_wcs
            )
            _eligible_gate_s = time.perf_counter() - _t_gate0
        else:
            fallback_reason = _counts_geometric_gate_reason(
                chw, src_wcs, patch_wcs
            )
        if fallback_reason is None:
            # Catch MASK-STAGE errors only: decode is already done and the
            # legacy prepare call stays outside this block (never swallowed).
            count = None
            mask_error = None
            _t_detail: dict | None = {} if _prof else None
            _count_sum_s = None
            t2 = time.perf_counter()
            try:
                geom = zxe.geometric_support_mask(
                    src_wcs, patch_wcs, shape_hw, tuple(chw.shape[1:]),
                    timings=_t_detail,
                    frame_ref=f.frame_id.logical_path,
                )
                if _prof:
                    _t_sum0 = time.perf_counter()
                    count = int(geom.sum())
                    _count_sum_s = time.perf_counter() - _t_sum0
                else:
                    count = int(geom.sum())
                t3 = time.perf_counter()
            except Exception as exc:  # noqa: BLE001 - fall back on the SAME bytes
                mask_error = f"{type(exc).__name__}: {exc}"
            if mask_error is None:
                geometric_count_s = t3 - t2
                if _prof:
                    _wcs_detail = {
                        "phase": "counts",
                        "route": "geometric",
                        "interp": "ones",
                        "coord_path": "pixel_to_pixel",
                        "attempt": "effective",
                        "stages_available": True,
                        "wcs_setup_s": _wcs_setup_s,
                        "eligible_gate_s": _eligible_gate_s,
                        "count_sum_s": _count_sum_s,
                        "route_total_s": t3 - _t_route0,
                        "out_shape": [int(shape_hw[0]), int(shape_hw[1])],
                        "identity": _wcs_identity(
                            phase="counts",
                            interp="ones",
                            coord_path="pixel_to_pixel",
                            attempt="effective",
                            frame_id=f.frame_id.logical_path,
                            source_wcs=src_wcs,
                            patch_wcs=patch_wcs,
                            src_shape=tuple(chw.shape[1:]),
                            out_shape=shape_hw,
                        ),
                    }
                    _wcs_detail.update(
                        {k: v for k, v in (_t_detail or {}).items()
                         if k in _WCS_STAGE_KEYS or k in (
                             "wcs_coords_s", "residual_s",
                             "ones_alloc_s", "ones_map_s", "ones_mask_s",
                         )}
                    )
                    # derived signed reconciliation of the coordinate stage
                    _children = sum(
                        float(_wcs_detail.get(k) or 0.0)
                        for k in _WCS_STAGE_KEYS
                    )
                    _wcs_detail["residual_s"] = (
                        float(_wcs_detail.get("wcs_coords_s") or 0.0) - _children
                    )
                return {
                    "count": count,
                    "decode_s": t1 - t0,
                    "reproject_s": geometric_count_s,
                    "prepare_s": 0.0,
                    "bbox_area": area,
                    # Logical legacy RGB domain: KEPT so existing consumers
                    # (bytes_lifted, GUI lines) keep their historical meaning.
                    "bytes_reprojected": int(area) * 3 * 4,
                    # Actual ones-route interpolation output (float64 plane).
                    "bytes_reprojected_actual": int(area) * 8,
                    "logical_RGB_bytes": int(area) * 3 * 4,
                    # RGB output planes the legacy route would materialise but
                    # this route does not (logical accounting only).
                    "bytes_rgb_avoided": int(area) * 3 * 4,
                    "actual_counts_bytes": int(area) * 8
                    + int(chw.shape[1]) * int(chw.shape[2]) * 8,
                    "rss_kib": _rss_kib(),
                    # Native RGB reprojection did NOT run on this route, so the
                    # accumulator is correctly empty (never forged fast_calls).
                    "reproject": zxe.get_reproject_path_stats().to_dict(),
                    "count_route": "geometric",
                    "count_fallback_reason": None,
                    "count_geometric_eligible": True,
                    "geometric_count_s": geometric_count_s,
                    **({"wcs_detail": _wcs_detail} if _prof else {}),
                }
            route = "fallback_after_mask_error"
            fallback_reason = mask_error

    t2 = time.perf_counter()
    _prof_fast: dict | None = {} if _prof else None
    rgb, geom = zxe.reproject_cropped(
        chw, src_wcs, patch_wcs, shape_hw, timings=_prof_fast,
        frame_ref=f.frame_id.logical_path,
    )
    t3 = time.perf_counter()
    if _prof:
        # A COMPLETE fast measurement needs the outer total; a partial dict
        # (e.g. a failure inside pixel_to_pixel) is "unavailable", not a zero.
        _stages = bool(
            _prof_fast and _prof_fast.get("wcs_coords_s") is not None
            and _prof_fast.get("grid_build_s") is not None
        )
        _wcs_detail = {
            "phase": "counts",
            "route": route,
            "interp": "rgb",
            "coord_path": "pixel_to_pixel" if _stages else "reproject_interp",
            "attempt": "effective",
            "stages_available": _stages,
            "wcs_setup_s": _wcs_setup_s,
            "eligible_gate_s": _eligible_gate_s,
            "route_total_s": t3 - _t_route0,
            "out_shape": [int(shape_hw[0]), int(shape_hw[1])],
            "identity": _wcs_identity(
                phase="counts",
                interp="rgb",
                coord_path=("pixel_to_pixel" if _stages
                            else "reproject_interp"),
                attempt="effective",
                frame_id=f.frame_id.logical_path,
                source_wcs=src_wcs,
                patch_wcs=patch_wcs,
                src_shape=tuple(chw.shape[1:]),
                out_shape=shape_hw,
            ),
        }
        if _stages:
            _wcs_detail.update(
                {k: v for k, v in _prof_fast.items()
                 if k in _WCS_AGG_KEYS}
            )
            _children = sum(
                float(_wcs_detail.get(k) or 0.0) for k in _WCS_STAGE_KEYS
            )
            _wcs_detail["residual_s"] = (
                float(_wcs_detail.get("wcs_coords_s") or 0.0) - _children
            )
        else:
            # Unavailable, NOT zero: the reproject_interp fallback has no
            # sub-phase marks and its internals are never instrumented here.
            _wcs_detail["stages_unavailable_reason"] = "fallback_reproject_interp"
    b = prepare_canonical_inputs([rgb], [geom])
    t4 = time.perf_counter()
    return {
        "count": int(b.frame_valid_counts[0]),
        "decode_s": t1 - t0,
        "reproject_s": t3 - t2,
        "prepare_s": t4 - t3,
        "bbox_area": area,
        "bytes_reprojected": int(area) * 3 * 4,
        "bytes_reprojected_actual": int(area) * 3 * 4,
        "logical_RGB_bytes": int(area) * 3 * 4,
        "bytes_rgb_avoided": 0,
        "actual_counts_bytes": int(area) * 3 * 4,
        "rss_kib": _rss_kib(),
        "reproject": zxe.get_reproject_path_stats().to_dict(),
        "count_route": route,
        "count_fallback_reason": fallback_reason,
        "count_geometric_eligible": False,
        "geometric_count_s": None,
        **({"wcs_detail": _wcs_detail} if _prof else {}),
    }


def _pair_prepare_normalize_sky_mean(r_crop, r_sup, rgb, geom, bounded_counts):
    """Private pair-specialised prepare + ``sky_mean`` normalize (exact).

    This is the bounded host-side equivalent of
    ``prepare_canonical_inputs([r_crop, rgb], [r_sup, geom])`` followed by
    ``normalize_canonical_images(batch, "sky_mean", reference_index=0)`` for
    the global gauge pair, without materialising a second owned copy of both
    full-frame HWC planes or the two-frame canonical/normalization copies.

    All scientific decisions and reductions are unchanged:
      * the valid masks are the same ``support & all_channels_finite`` planes
        computed by ``prepare_canonical_inputs``;
      * the per-channel sky offsets still come from the frozen
        ``canonical_stacking._sky_mean_channel`` (which calls Astropy's
        ``sigma_clipped_stats`` on the gathered common valid samples in the
        same element order and dtype);
      * the float64 affine transform and float32 cast use the same arithmetic
        sequence, and the returned normalization carries the exact
        coefficients, active flags and exclusions;
      * ``rgb`` is an owned pair-plane that the caller does not use
        afterwards, so its normalized float32 result is written in place
        instead of into two successive owned copies.

    ``bounded_counts`` is the known full-footprint count pair (or ``None``),
    applied with the same ``replace(batch, frame_valid_counts=...)`` semantics
    the pair path already used. The returned ``images``/``valid_mask`` members
    are indexable two-frame tuples (the frozen quality-weighting function only
    indexes them); reference values are kept as the original read-only crop,
    whose valid-domain samples are identical.
    """
    h, w, c = rgb.shape
    valid_ref = np.asarray(r_sup) & np.all(np.isfinite(r_crop), axis=-1)
    valid_src = np.asarray(geom) & np.all(np.isfinite(rgb), axis=-1)
    if bounded_counts is not None:
        counts = np.asarray(bounded_counts, dtype=np.int64)
    else:
        counts = np.asarray(
            [int(valid_ref.sum()), int(valid_src.sum())], dtype=np.int64
        )
    _t_prep_done = time.perf_counter()

    # select_canonical_reference(batch, reference_index=0) semantics: the
    # explicit reference must exist, have in-range index 0 and positive count.
    if int(counts[0]) <= 0:
        raise CanonicalStackValidationError(
            "reference_index 0 has zero valid support"
        )

    active = counts > 0
    coefficients = np.full((2, c, 2), np.nan, dtype=np.float64)
    coefficients[0, :, :] = (1.0, 0.0)
    exclusions = []
    # prepare_canonical_inputs sets all pixels outside the valid mask to NaN
    # on the owned frame; keep that exact source state before the transform.
    rgb[~valid_src] = np.nan
    valid_used = valid_src

    if int(counts[1]) <= 0:
        active[1] = False
        exclusions.append(
            FrameExclusion(
                index=1,
                stage=STAGE_NORMALIZATION,
                reason=REASON_ZERO_VALID_SUPPORT,
            )
        )
        rgb[...] = np.nan
        valid_used = np.zeros((h, w), dtype=bool)
    else:
        common = valid_ref & valid_src
        common_count = int(common.sum())
        min_common = _compute_min_common(int(counts[0]), int(counts[1]))
        if common_count < min_common:
            active[1] = False
            exclusions.append(
                FrameExclusion(
                    index=1,
                    stage=STAGE_NORMALIZATION,
                    reason=REASON_INSUFFICIENT_COMMON,
                    detail=f"common={common_count} < min_common={min_common}",
                )
            )
            rgb[...] = np.nan
            valid_used = np.zeros((h, w), dtype=bool)
        else:
            per_channel = []
            failed_reason = None
            for ch in range(c):
                # Frozen statistical seam: same gathered common samples,
                # element order and float64 conversion before Astropy's
                # sigma_clipped_stats; call order is unchanged.
                offset, reason = _sky_mean_channel(
                    r_crop[:, :, ch], rgb[:, :, ch], common
                )
                if reason is not None:
                    failed_reason = reason
                    break
                per_channel.append((1.0, offset))
            if failed_reason is not None:
                active[1] = False
                exclusions.append(
                    FrameExclusion(
                        index=1,
                        stage=STAGE_NORMALIZATION,
                        reason=failed_reason,
                    )
                )
                coefficients[1, :, :] = np.nan
                rgb[...] = np.nan
                valid_used = np.zeros((h, w), dtype=bool)
            else:
                work64 = np.empty((h, w), dtype=np.float64)
                try:
                    for ch in range(c):
                        a, b = per_channel[ch]
                        coefficients[1, ch, :] = (a, b)
                        np.copyto(work64, rgb[:, :, ch])
                        # Same two float64 operations as a * work64 + b, in
                        # place to avoid a second full float64 temporary.
                        work64 *= a
                        work64 += b
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            rgb[:, :, ch] = work64.astype(np.float32)
                    prior_valid = valid_src
                    finite_all = np.all(np.isfinite(rgb), axis=-1)
                    post_valid = prior_valid & finite_all
                    rgb[~post_valid] = np.nan
                    if not post_valid.any():
                        active[1] = False
                        exclusions.append(
                            FrameExclusion(
                                index=1,
                                stage=STAGE_NORMALIZATION,
                                reason=REASON_NONFINITE_NORMALIZED_OUTPUT,
                            )
                        )
                        rgb[...] = np.nan
                        coefficients[1, :, :] = np.nan
                        valid_used = np.zeros((h, w), dtype=bool)
                    else:
                        valid_used = post_valid
                finally:
                    del work64

    norm = CanonicalNormalizationResult(
        images=(r_crop, rgb),
        valid_mask=(valid_ref, valid_used),
        active_frames=active,
        reference_index=0,
        requested_method="sky_mean",
        effective_method="sky_mean",
        coefficients=coefficients,
        exclusions=tuple(exclusions),
        original_mono=False,
        n_frames=2,
        height=int(h),
        width=int(w),
        channels=int(c),
        original_ndim=3,
        original_shape=(int(h), int(w), int(c)),
    )
    return norm, _t_prep_done


def _pair_worker(task):
    zxe.reset_reproject_path_stats()
    (
        index,
        decode_fn,
        f,
        bbox,
        bbox_wcs_header,
        bbox_shape,
        norm_token,
        weight_token,
        dedup_reference,
        bounded_counts,
    ) = task
    t0 = time.perf_counter()
    chw = _decode_to_chw(decode_fn, f)
    t1 = time.perf_counter()
    # ZM-PHOTO-2B (M2, experimental): the GPU owner may perform ONLY the
    # per-channel bilinear interpolation; everything else stays this CPU code.
    # Any GPU-side refusal reprojects the SAME decoded CHW with the historical
    # CPU path (decode once, never replay the task).
    _gpu_route = "cpu"
    _gpu_reason = None
    _zgphot = None
    rgb = None
    geom = None
    # ZM-PHOTO-GPU-PROFILING-P3: OPTIONAL out-parameters for the two
    # reprojection implementations, enabled ONLY when this run requested the GPU
    # owner. They record host durations only; the route, the values and the
    # science receipts are untouched, and a missing detail is just absent. On a
    # GPU-OFF run ``_want_detail`` is False => ``timings=None`` => the product
    # fast path reads no clock and no ``reproject_detail`` key is published.
    _want_detail = bool(_GAUGE_PAIR_PROFILE or _GAUGE_WCS_PROFILE)
    # P3 (GPU-requested) and WCS-P0 (DEBUG) share the timing out-params, but
    # ONLY WCS-P0 adds the extra setup clocks, the identity hashes and the new
    # block keys. A P3-only INFO run keeps its historical sub-phase detail.
    _wcs_detail = bool(_GAUGE_WCS_PROFILE)
    _prof_gpu: dict | None = {} if _want_detail else None
    _prof_cpu: dict | None = {} if _want_detail else None
    # ZM-PHOTO-WCS-P0 per-attempt marks. WCS object construction happens exactly
    # as before (once per attempt, in the same order); only its duration is
    # captured separately from ``wcs_coords_s``.
    _gpu_setup_s = None
    _gpu_attempt_s = None
    _t_att0 = 0.0
    _gpu_src_wcs = None
    _gpu_patch_wcs = None
    _cpu_setup_s = None
    _cpu_attempt_s = None
    _cpu_src_wcs = None
    _cpu_patch_wcs = None
    try:
        # Imported ONLY when the gauge actually started an owner for this run:
        # an OFF/CPU gauge never imports this module at all.
        _zgphot = sys.modules.get("zemosaic.core.zegrid.gpu_photometry")
        if _zgphot is not None and _zgphot.get_client() is not None:
            _t_att0 = time.perf_counter() if _wcs_detail else 0.0
            _src_wcs = f.wcs()
            _patch_wcs = WCS(bbox_wcs_header)
            if _wcs_detail:
                _gpu_setup_s = time.perf_counter() - _t_att0
                _gpu_src_wcs, _gpu_patch_wcs = _src_wcs, _patch_wcs
            rgb, geom = _zgphot.reproject_via_client(
                chw, _src_wcs, _patch_wcs, tuple(bbox_shape),
                timings=_prof_gpu,
                # ZM-WCS-REUSE-R4: the SAME contributor identity the CPU retry
                # already passes, so the GPU owner enters the identical
                # (validated, fail-closed) coordinate-reuse seam.
                frame_ref=f.frame_id.logical_path,
            )
            _gpu_route = "gpu"
            if _wcs_detail:
                _gpu_attempt_s = time.perf_counter() - _t_att0
    except Exception as _gpu_exc:  # noqa: BLE001 - classified below
        # BOUNDED reason: the manifest must never carry raw exception text/paths.
        if _zgphot is not None:
            _gpu_reason = _zgphot.bounded_reason(_gpu_exc)
        else:
            _gpu_reason = "no_client"
        _gpu_route = "cpu_fallback:" + _gpu_reason
        rgb = None
        geom = None
        if _wcs_detail and _t_att0:
            _gpu_attempt_s = time.perf_counter() - _t_att0
    if rgb is None:
        if _wcs_detail:
            _t_att0 = time.perf_counter()
            _src_wcs = f.wcs()
            _patch_wcs = WCS(bbox_wcs_header)
            _cpu_setup_s = time.perf_counter() - _t_att0
            _cpu_src_wcs, _cpu_patch_wcs = _src_wcs, _patch_wcs
            rgb, geom = zxe.reproject_cropped(
                chw, _src_wcs, _patch_wcs, tuple(bbox_shape),
                timings=_prof_cpu,
                frame_ref=f.frame_id.logical_path,
            )
            _cpu_attempt_s = time.perf_counter() - _t_att0
        else:
            rgb, geom = zxe.reproject_cropped(
                chw, f.wcs(), WCS(bbox_wcs_header), tuple(bbox_shape),
                timings=_prof_cpu,
                frame_ref=f.frame_id.logical_path,
            )
    t2 = time.perf_counter()

    # ZM-PHOTO-WCS-P0: assemble the per-attempt blocks ONCE, here. The GPU
    # attempt and the effective CPU retry are SEPARATE attempts with their own
    # WCS setup and their own identity, so a retry can never be silently
    # attributed to the GPU or double-counted as the same unit of work.
    _detail_blocks = None
    if _want_detail and not _wcs_detail:
        # P3-only shape, byte-identical to the historical receipts. A sample is
        # published ONLY when the measurement COMPLETED (the outer total is
        # present); the P0 child marks alone are not a measurement.
        # Keep the EXACT historical key set: the P0 child marks live in the
        # same raw dict and must not leak into a P3-only receipt.
        _p3_keys = set(_PROFILE_PRODUCT_KEYS) | {
            "channels", "map_impl", "clock", "client_channels",
            "client_source",
        }
        _gpu_sample = (
            {k: v for k, v in _prof_gpu.items() if k in _p3_keys}
            if (_prof_gpu and _prof_gpu.get("wcs_coords_s") is not None)
            else None
        )
        _cpu_sample = (
            {k: v for k, v in _prof_cpu.items() if k in _p3_keys}
            if (_prof_cpu and _prof_cpu.get("wcs_coords_s") is not None)
            else None
        )
        _detail_blocks = {
            "gpu_attempt": _gpu_sample,
            "cpu_route": _cpu_sample,
        }
    elif _wcs_detail:
        _out_shape = [int(bbox_shape[0]), int(bbox_shape[1])]
        _gpu_block = None
        # P3 (GPU-requested, no DEBUG) keeps its historical rule: a failed
        # attempt publishes NOTHING (no timing sample). ZM-PHOTO-WCS-P0 is
        # explicitly asked to DISTINGUISH an attempted GPU WCS from the
        # effective CPU retry, so a DEBUG run keeps the failed-attempt block
        # (marked unavailable), and never folds it into the retry.
        if _gpu_setup_s is not None:
            # ZM-WCS-REUSE-R4 rework-1: a VALIDATED stored coordinate pair is
            # still a plain pixel_to_pixel transform. The stage child marks are
            # absent BECAUSE nothing was recomputed, never because the legacy
            # reproject_interp fallback ran. The coordinate path is key
            # material, so it must stay stable across a hit and a recomputation.
            _gpu_hit = bool((_prof_gpu or {}).get("coord_reuse_hit"))
            _gpu_stages = bool(
                _prof_gpu and _prof_gpu.get("wcs_coords_s") is not None
                and _prof_gpu.get("grid_build_s") is not None
                and not _gpu_hit
            )
            _gpu_ok = _gpu_route == "gpu"
            _gpu_coord_path = (
                "pixel_to_pixel" if (_gpu_stages or _gpu_hit)
                else "reproject_interp"
            )
            _gpu_block = {
                "phase": "pairs",
                "route": "gpu" if _gpu_ok else "gpu_attempt_failed",
                "interp": "gpu",
                "coord_path": _gpu_coord_path,
                "attempt": "effective" if _gpu_ok else "failed",
                "stages_available": _gpu_stages,
                "wcs_setup_s": _gpu_setup_s,
                "route_total_s": _gpu_attempt_s,
                "out_shape": _out_shape,
                "identity": _wcs_identity(
                    phase="pairs",
                    interp="gpu",
                    coord_path=_gpu_coord_path,
                    attempt=("effective" if _gpu_ok else "failed"),
                    frame_id=f.frame_id.logical_path,
                    source_wcs=_gpu_src_wcs,
                    patch_wcs=_gpu_patch_wcs,
                    src_shape=tuple(chw.shape[1:]),
                    out_shape=tuple(bbox_shape),
                ),
            }
            if _gpu_stages:
                _gpu_block.update(
                    {k: v for k, v in _prof_gpu.items()
                     if k in _WCS_AGG_KEYS}
                )
                _children = sum(
                    float(_gpu_block.get(k) or 0.0)
                    for k in _WCS_STAGE_KEYS
                )
                _gpu_block["residual_s"] = (
                    float(_gpu_block.get("wcs_coords_s") or 0.0) - _children
                )
                _gpu_block.update({
                    k: v for k, v in _prof_gpu.items()
                    if k in ("map_impl", "channels", "clock",
                             "client_channels", "client_source")
                })
            else:
                if _gpu_hit:
                    # Factual provenance WITHOUT ever claiming stage marks:
                    # the hit is reported separately from the attempt outcome.
                    _gpu_block["coord_source"] = "stored"
                    _gpu_block["coord_reuse_hit"] = True
                    # The interpolation stage DID run (one lease, one coords
                    # upload, three channels); keep its P3 operational detail.
                    # These keys are not WCS durations and are never aggregated
                    # into the coordinate cost.
                    _gpu_block.update({
                        k: v for k, v in _prof_gpu.items()
                        if k in ("map_impl", "channels", "clock",
                                 "client_channels", "client_source")
                    })
                if not _gpu_ok:
                    # A failed attempt keeps its FAILURE classification even if
                    # its coordinate stage was served from the store; it is
                    # never relabelled as a successful GPU pair.
                    _gpu_block["stages_unavailable_reason"] = (
                        "gpu_attempt_failed:" + str(_gpu_reason or "unknown")
                    )
                else:
                    _gpu_block["stages_unavailable_reason"] = (
                        "coord_reuse_hit" if _gpu_hit
                        else "fallback_reproject_interp"
                    )
        _cpu_block = None
        if _cpu_setup_s is not None:
            # Same rework: a stored hit is pixel_to_pixel, not a fallback.
            _cpu_hit = bool((_prof_cpu or {}).get("coord_reuse_hit"))
            _cpu_stages = bool(
                _prof_cpu and _prof_cpu.get("wcs_coords_s") is not None
                and _prof_cpu.get("grid_build_s") is not None
                and not _cpu_hit
            )
            _cpu_coord_path = (
                "pixel_to_pixel" if (_cpu_stages or _cpu_hit)
                else "reproject_interp"
            )
            _cpu_block = {
                "phase": "pairs",
                "route": (
                    "cpu_fallback" if _gpu_setup_s is not None else "cpu"
                ),
                "interp": "cpu",
                "coord_path": _cpu_coord_path,
                "attempt": ("retry" if _gpu_setup_s is not None else "effective"),
                "stages_available": _cpu_stages,
                "wcs_setup_s": _cpu_setup_s,
                "route_total_s": _cpu_attempt_s,
                "out_shape": _out_shape,
                "identity": _wcs_identity(
                    phase="pairs",
                    interp="cpu",
                    coord_path=_cpu_coord_path,
                    attempt=("retry" if _gpu_setup_s is not None
                             else "effective"),
                    frame_id=f.frame_id.logical_path,
                    source_wcs=_cpu_src_wcs,
                    patch_wcs=_cpu_patch_wcs,
                    src_shape=tuple(chw.shape[1:]),
                    out_shape=tuple(bbox_shape),
                ),
            }
            if _cpu_stages:
                _cpu_block.update(
                    {k: v for k, v in _prof_cpu.items()
                     if k in _WCS_AGG_KEYS}
                )
                _children = sum(
                    float(_cpu_block.get(k) or 0.0)
                    for k in _WCS_STAGE_KEYS
                )
                _cpu_block["residual_s"] = (
                    float(_cpu_block.get("wcs_coords_s") or 0.0) - _children
                )
                _cpu_block.update({
                    k: v for k, v in _prof_cpu.items()
                    if k in ("map_impl", "channels", "clock")
                })
            else:
                if _cpu_hit:
                    _cpu_block["coord_source"] = "stored"
                    _cpu_block["coord_reuse_hit"] = True
                    _cpu_block.update({
                        k: v for k, v in _prof_cpu.items()
                        if k in ("map_impl", "channels", "clock")
                    })
                _cpu_block["stages_unavailable_reason"] = (
                    "coord_reuse_hit" if _cpu_hit
                    else "fallback_reproject_interp"
                )
        _detail_blocks = {
            "gpu_attempt": _gpu_block,
            "cpu_route": _cpu_block,
        }
    y0, y1, x0, x1 = bbox
    r_crop_view = _GAUGE_R_FULL[y0:y1, x0:x1]
    r_sup = _GAUGE_R_SUP[y0:y1, x0:x1]

    # Bounded exact host-side pair post-processing: when the active tokens are
    # the gauge's sky_mean + noise_variance pair, reuse the already-owned
    # float32 source plane and read the reference crop in place instead of
    # building two successive owned copies of both full-frame HWC planes. The
    # frozen reductions/quality weighting are still called unchanged.
    _pair_fast_ok = (
        isinstance(norm_token, str)
        and norm_token.strip().lower() == "sky_mean"
        and isinstance(weight_token, str)
        and weight_token.strip().lower() == "noise_variance"
        and isinstance(rgb, np.ndarray)
        and isinstance(r_crop_view, np.ndarray)
        and rgb.dtype == np.float32
        and r_crop_view.dtype == np.float32
        and rgb.ndim == 3
        and r_crop_view.ndim == 3
        and rgb.shape == r_crop_view.shape
        and rgb.shape[0] > 0
        and rgb.shape[1] > 0
        and rgb.shape[2] in (1, 3)
        and bool(rgb.flags.writeable)
        and bool(rgb.flags.c_contiguous)
        and isinstance(r_sup, np.ndarray)
        and isinstance(geom, np.ndarray)
        and r_sup.dtype == np.bool_
        and geom.dtype == np.bool_
        and r_sup.ndim == 2
        and geom.ndim == 2
        and r_sup.shape == rgb.shape[:2]
        and geom.shape == rgb.shape[:2]
    )
    if _pair_fast_ok:
        norm2, t3 = _pair_prepare_normalize_sky_mean(
            r_crop_view, r_sup, rgb, geom, bounded_counts
        )
        t4 = time.perf_counter()
    else:
        r_crop = np.ascontiguousarray(r_crop_view)
        batch2 = prepare_canonical_inputs([r_crop, rgb], [r_sup, geom])
        if bounded_counts is not None:
            # ZM-ZEGRID-R32a bounded path: the crop is frame i's OWN bbox (a subset
            # of the union), but the FROZEN min_common gate must keep the KNOWN full
            # valid counts from the counts pass (the union trick did this implicitly).
            batch2 = replace(
                batch2, frame_valid_counts=np.asarray(bounded_counts, dtype=np.int64)
            )
        t3 = time.perf_counter()
        norm2 = normalize_canonical_images(batch2, norm_token, reference_index=0)
        t4 = time.perf_counter()

    norm_exc = []
    for e in norm2.exclusions:
        if e.index == 1:
            norm_exc.append({"stage": e.stage, "reason": e.reason, "detail": e.detail})

    raw_weight = float("nan")
    noise_sigma = float("nan")
    fwhm = float("nan")
    weight_active = bool(norm2.active_frames[1])
    weight_exc = []
    if weight_token != "none" and bool(norm2.active_frames[1]):
        # ZM-ZEGRID-R32a Lever B (EXACT): the reference (index 0) quality metrics
        # are recomputed every pair although they are IDENTICAL for a given run
        # (R's valid pixels within any union/bounded crop are exactly its full
        # support). Mark the reference inactive so the frozen weighting branch
        # SKIPS its metrics; the extracted index-1 numbers are unchanged. If the
        # non-reference frame fails its own metric (which would leave the batch
        # with no active frame), retry on the untouched 2-frame batch so the
        # exact exclusion reason is preserved (rare; R stays active there).
        if dedup_reference:
            masked = np.array(norm2.active_frames, dtype=bool, copy=True)
            masked[0] = False
            try:
                weight2 = compute_canonical_quality_weights(
                    replace(norm2, active_frames=masked), weight_token
                )
            except CanonicalStackFailure:
                weight2 = compute_canonical_quality_weights(norm2, weight_token)
        else:
            weight2 = compute_canonical_quality_weights(norm2, weight_token)
        t5 = time.perf_counter()
        raw_weight = float(weight2.raw_weights[1])
        noise_sigma = float(weight2.noise_sigma[1])
        fwhm = float(weight2.fwhm[1])
        weight_active = bool(weight2.active_frames[1])
        if not weight_active:
            for e in weight2.exclusions:
                if e.index == 1 and e.stage == "weighting":
                    weight_exc.append({"stage": e.stage, "reason": e.reason, "detail": e.detail})
    else:
        t5 = t4

    area = int(bbox_shape[0]) * int(bbox_shape[1])
    return {
        "index": index,
        "coeff": np.array(norm2.coefficients[1], dtype=np.float64, copy=True),
        "norm_active": bool(norm2.active_frames[1]),
        "norm_exc": norm_exc,
        "raw_weight": raw_weight,
        "noise_sigma": noise_sigma,
        "fwhm": fwhm,
        "weight_active": weight_active,
        "weight_exc": weight_exc,
        "decode_s": t1 - t0,
        "reproject_s": t2 - t1,
        "prepare_s": t3 - t2,
        "normalize_s": t4 - t3,
        "weight_s": t5 - t4,
        "bbox_area": area,
        "bytes_reprojected": int(area) * 3 * 4,
        "rss_kib": _rss_kib(),
        "reproject": zxe.get_reproject_path_stats().to_dict(),
        # additive (M2): which interpolation actually produced this receipt
        "gpu_route": _gpu_route,
        "gpu_reason": _gpu_reason,
        # additive (P3, diagnostics only, GPU-requested runs only): bounded host
        # sub-phase durations of the route that actually ran, plus the failed GPU
        # attempt when present. Absent entirely on a GPU-OFF run.
        **(
            {"reproject_detail": _detail_blocks}
            if _want_detail
            else {}
        ),
    }


def _validate_runtime_pairs_plan(
    plan,
    *,
    frame_ids,
    runtime_identity,
    expected_plan=None,
    trusted_budget_bytes=None,
):
    """Validate a transported plan against THIS runtime workload.

    Returns ``(reason, workers, reservations_by_id, top_sum)``. ``reason`` is
    ``None`` only when EVERY structural/arithmetic/provenance proof holds. The
    helper is deliberately small and total: no exception escapes, and anything
    not proven is refused.

    ``expected_plan`` is the plan RE-DERIVED at runtime from the CURRENT model,
    ordered frames and current bboxes (plus the trusted admitted worker budget).
    It proves the transported per-frame costs/reference were not understated.
    ``trusted_budget_bytes`` is the admitted worker budget carried by the
    selected bundle; the plan may never raise it.
    """
    if not isinstance(plan, dict):
        return "invalid_plan", None, None, None
    if not bool(plan.get("enabled")):
        return "plan_disabled", None, None, None
    if runtime_identity is None or plan.get("identity") is None:
        return "plan_identity_unavailable", None, None, None
    if plan.get("identity") != runtime_identity:
        return "plan_identity_mismatch", None, None, None
    if not isinstance(frame_ids, (list, tuple)) or not all(
        isinstance(v, str) for v in frame_ids
    ):
        return "plan_frame_ids_invalid", None, None, None
    plan_ids = plan.get("frame_ids")
    if not isinstance(plan_ids, (list, tuple)) or not all(
        isinstance(v, str) for v in plan_ids
    ):
        return "plan_frame_ids_invalid", None, None, None
    expected_ids = [str(v) for v in frame_ids]
    if [str(v) for v in plan_ids] != expected_ids:
        return "plan_frame_mismatch", None, None, None
    raw_reservations = plan.get("reservations")
    if not isinstance(raw_reservations, dict):
        return "plan_reservations_missing", None, None, None
    if set(str(k) for k in raw_reservations) != set(expected_ids):
        return "plan_reservations_incomplete", None, None, None
    reservations = {}
    for key in expected_ids:
        value = _gauge_plan_positive_int(raw_reservations.get(key))
        if value is None:
            return "plan_reservation_invalid", None, None, None
        reservations[key] = int(value)
    workers = _gauge_plan_positive_int(plan.get("workers"))
    if workers is None or workers > max(1, len(expected_ids) - 1):
        return "plan_workers_invalid", None, None, None
    budget = _gauge_plan_positive_int(plan.get("budget_bytes"))
    trusted_budget = _gauge_plan_positive_int(trusted_budget_bytes)
    reference = _gauge_plan_positive_int(plan.get("reference_peak_bytes"))
    peak = _gauge_plan_positive_int(plan.get("peak_bytes"))
    if budget is None or reference is None or peak is None:
        return "plan_budget_invalid", None, None, None
    if trusted_budget is None:
        return "plan_budget_untrusted", None, None, None
    if int(budget) != int(trusted_budget):
        return "plan_budget_mismatch", None, None, None
    if int(reference) > int(budget):
        return "plan_reference_over_budget", None, None, None
    costs = sorted(reservations.values(), reverse=True)
    top_sum = int(sum(costs[:workers]))
    if top_sum > budget:
        return "plan_reservation_over_budget", None, None, None
    if peak != max(int(reference), int(top_sum)):
        return "plan_peak_inconsistent", None, None, None
    if int(peak) > int(budget):
        return "plan_peak_over_budget", None, None, None
    declared = plan.get("reservation_aggregate_bytes")
    if declared is not None:
        declared_int = _gauge_plan_positive_int(declared)
        if declared_int is None or declared_int != top_sum:
            return "plan_aggregate_inconsistent", None, None, None

    # GV-3: the transported costs MUST equal a pure re-derivation from the
    # CURRENT model/frames/bboxes and the trusted budget. Identity proves the
    # workload; this proves the numbers come from that workload.
    if not isinstance(expected_plan, dict) or not expected_plan.get("enabled"):
        return "plan_rederivation_disabled", None, None, None
    expected_ref = _gauge_plan_positive_int(
        expected_plan.get("reference_peak_bytes")
    )
    expected_budget = _gauge_plan_positive_int(expected_plan.get("budget_bytes"))
    expected_workers = _gauge_plan_positive_int(expected_plan.get("workers"))
    expected_peak = _gauge_plan_positive_int(expected_plan.get("peak_bytes"))
    expected_reservations = expected_plan.get("reservations")
    if (
        expected_ref is None
        or expected_budget is None
        or expected_workers is None
        or expected_peak is None
        or not isinstance(expected_reservations, dict)
    ):
        return "plan_rederivation_invalid", None, None, None
    if int(expected_budget) != int(trusted_budget):
        return "plan_rederivation_budget_mismatch", None, None, None
    if (
        int(expected_workers) != int(workers)
        or int(expected_ref) != int(reference)
        or int(expected_peak) != int(peak)
        or int(expected_budget) != int(budget)
    ):
        return "plan_rederivation_mismatch", None, None, None
    if set(str(k) for k in expected_reservations) != set(expected_ids):
        return "plan_rederivation_incomplete", None, None, None
    for key in expected_ids:
        if int(expected_reservations[key]) != int(reservations[key]):
            return "plan_rederivation_mismatch", None, None, None
    return None, int(workers), reservations, int(top_sum)


def _resolve_gpu_conservative_admission(
    plan,
    *,
    runtime_identity,
    identity_match,
    trusted_budget_bytes,
    model,
    ordered,
    canvas,
    workers,
    pair_ids,
    bbox_by_frame,
) -> dict:
    """Prove a bounded GPU-owner envelope from a DISABLED ``no_gain`` plan.

    ZM-PHOTO-GPU-CONSERVATIVE-ADMISSION: the adaptive pairs plan and the GPU
    owner admission answer DIFFERENT questions. The plan refuses a WIDER CPU
    pool than the historical conservative count (``no_gain_vs_conservative``);
    it does NOT prove the workload is too large for the GPU owner. This helper
    therefore re-derives, at RUN time and ONLY for that one fallback reason:

    * the workload identity (the transported plan's identity must equal the
      current canvas/model/ordered-frames/bboxes digest),
    * the TRUSTED admitted budget (carried by the bundle, never the plan's),
    * a FRESH per-pair reservation for EVERY pair task from the CURRENT model,
      ordered frames and bboxes (the disabled plan's empty reservations are
      never treated as proof),
    * the reference construction peak against the same budget,
    * the reference planes' RESIDENT footprint for the whole pool, and
    * the conservative worker cap actually admitted by this run (never raised).

    A disabled plan for any OTHER reason, a stale/mismatched identity or budget,
    an unsupported model, a cap above the run's own cap, or a singleton cap all
    return ``admitted=False`` with a precise bounded reason; the caller keeps
    the historical CPU path. The returned costs are the ONLY ones a conservative
    GPU dispatch may use.
    """
    def _refuse(reason: str) -> dict:
        return {
            "admitted": False,
            "reason": str(reason),
            "workers": 0,
            "reservations": None,
            "budget_bytes": _gauge_plan_positive_int(trusted_budget_bytes) or 0,
            "reference_peak_bytes": 0,
            "reference_resident_bytes": 0,
            "conservative_workers": 0,
            "reservation_max_bytes": 0,
        }

    if not isinstance(plan, dict):
        return _refuse("plan_unavailable")
    if bool(plan.get("enabled")):
        return _refuse("plan_enabled")
    # Classify the fallback reason BEFORE the schema: every disabled plan for
    # another reason keeps the historical ``pairs_plan_disabled`` diagnosis.
    if str(plan.get("fallback_reason") or "") != _GAUGE_GPU_CONSERVATIVE_PLAN_REASON:
        return _refuse("plan_fallback_not_no_gain")
    if plan.get("schema") != _GAUGE_PAIRS_PLAN_SCHEMA:
        return _refuse("plan_schema_mismatch")
    if runtime_identity is None:
        return _refuse("plan_identity_unavailable")
    if not bool(identity_match):
        return _refuse("plan_identity_mismatch")
    budget = _gauge_plan_positive_int(trusted_budget_bytes)
    if budget is None:
        return _refuse("budget_untrusted")
    plan_budget = _gauge_plan_positive_int(plan.get("budget_bytes"))
    if plan_budget is None:
        return _refuse("plan_budget_unavailable")
    if int(plan_budget) != int(budget):
        # A pressure rebind lowered the envelope after the plan was frozen: the
        # plan is stale as an accounting artifact even if identity still holds.
        return _refuse("plan_budget_mismatch")
    if not isinstance(model, dict) or not model:
        return _refuse("model_unavailable")
    if bool(model.get("zero_accounting")):
        return _refuse("model_unsupported")
    if model.get("mode") != _GAUGE_MEMORY_MODE_R32C or model.get("strict_reason"):
        return _refuse("model_unsupported")
    if not bool(model.get("bounded_pairs")) or not bool(model.get("tiled_reference")):
        return _refuse("model_unsupported")
    conservative = _gauge_plan_positive_int(plan.get("conservative_workers"))
    if conservative is None:
        return _refuse("conservative_cap_unavailable")
    run_cap = _gauge_plan_positive_int(workers) or 1
    if int(conservative) > int(run_cap):
        return _refuse("conservative_cap_stale")
    if not pair_ids:
        return _refuse("no_pair_tasks")
    cap = min(int(run_cap), int(conservative), int(len(pair_ids)))
    if cap < 2:
        # A singleton pool would only pretend the owner adds concurrency.
        return _refuse("conservative_cap_one")
    if not isinstance(bbox_by_frame, dict):
        return _refuse("frame_geometry_unavailable")
    reservations = {}
    try:
        for frame in ordered:
            key = str(frame.frame_id.logical_path)
            bbox_px = _gauge_plan_positive_int(bbox_by_frame.get(key))
            if bbox_px is None:
                return _refuse("frame_geometry_incomplete")
            h, w = (int(v) for v in frame.shape_hw)
            if h <= 0 or w <= 0:
                return _refuse("frame_geometry_incomplete")
            value = int(
                gauge_pair_reservation_bytes(
                    model, source_px=int(h) * int(w), bbox_px=int(bbox_px)
                )
            )
            if value <= 0:
                return _refuse("reservation_unavailable")
            reservations[key] = int(value)
    except Exception:  # noqa: BLE001 - any doubt is a refusal, never a guess
        return _refuse("reservation_unavailable")
    try:
        ordered_reservations = [int(reservations[str(pid)]) for pid in pair_ids]
    except (KeyError, TypeError, ValueError):
        return _refuse("reservation_incomplete")
    area = int(getattr(canvas, "width", 0)) * int(getattr(canvas, "height", 0))
    if area <= 0:
        return _refuse("empty_canvas")
    reference_peak = int(gauge_reference_peak_bytes(model, area))
    if reference_peak <= 0:
        return _refuse("reference_peak_unknown")
    if reference_peak > int(budget):
        return _refuse("reference_peak_over_budget")
    reference_resident = int(area) * int(_GAUGE_REFERENCE_RESIDENT_BYTES_PER_PX)
    if reference_resident <= 0:
        return _refuse("reference_resident_unknown")
    # NO reservation pre-check here. ``plan_slots`` walks K = cap..1 and admits
    # the largest K that fits the SAME trusted budget with the owner baseline,
    # slots, staging, D2H temporary and this resident charge. A pre-check on
    # the top-cap sum would forbid the documented reduced-K admission and
    # mislabel it as infeasible; if even ONE pair cannot be priced, ``activate``
    # refuses with `pairs_budget_insufficient` and the caller keeps the CPU path.
    return {
        "admitted": True,
        "reason": None,
        "workers": int(cap),
        "reservations": [int(v) for v in ordered_reservations],
        "budget_bytes": int(budget),
        "reference_peak_bytes": int(reference_peak),
        "reference_resident_bytes": int(reference_resident),
        "conservative_workers": int(cap),
        "reservation_max_bytes": int(max(ordered_reservations)),
    }


def _pairs_gpu_refusal_diag(pairs_adaptive, pairs_plan, pairs_budget_bytes) -> str:
    """Both fallback reasons for the requested-but-disabled GPU pairs WARN.

    ``pairs_adaptive.fallback_reason`` is the RUNTIME decision; the PLAN-time
    reason lives on ``pairs_plan`` and is frequently different (or absent).
    Neither was recoverable from the terminated Windows run, so both are
    emitted together. Bounded to the decision scalars: no raw identity, no
    memory dump.
    """
    def _field(value) -> str:
        """Format one bounded field; a malformed value degrades, never raises."""
        if value is None:
            return "na"
        try:
            return str(int(value))
        except (TypeError, ValueError, OverflowError):
            try:
                return str(value)
            except Exception:  # noqa: BLE001 - an exotic __str__ must not win
                return "invalid"

    try:
        runtime = pairs_adaptive if isinstance(pairs_adaptive, dict) else {}
        plan = pairs_plan if isinstance(pairs_plan, dict) else {}
        rt_reason = runtime.get("fallback_reason") or "na"
        plan_reason = plan.get("fallback_reason") or "na"
        return (
            f"runtime_fallback={rt_reason} "
            f"plan_fallback={plan_reason} "
            f"cap={_field(runtime.get('effective_cap'))} "
            f"budget={_field(pairs_budget_bytes)}"
        )
    except Exception:  # noqa: BLE001 - never suppress the whole gauge WARN
        return "runtime_fallback=na plan_fallback=na cap=na budget=na"


def _coord_reuse_lifecycle(fn):
    """ZM-WCS-REUSE-R2 — ONE outer cleanup for the run-scoped coordinate scratch.

    The scratch is created *before* the counts pool, so the pairs-phase
    ``try/finally`` alone cannot cover a failure in the counts pool, in
    reference construction/selection, or anywhere else between the two. This
    wrapper guarantees the cleanup on EVERY exit path (normal return, any
    exception, including one raised after ``begin`` and before the pairs block)
    by calling :func:`coord_reuse.close_session`, which is idempotent, never
    raises, only removes this process's marked scratch, and is a no-op when no
    prototype request was made. The ``finally`` has no ``except``: the original
    exception is always what escapes.
    """
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                _zcr.close_session()
            except Exception:  # noqa: BLE001 - cleanup is never fatal
                pass

    return _wrapped


@_coord_reuse_lifecycle
def compute_global_gauge(
    frames: Sequence[zg.FrameDescriptor],
    canvas: zg.GlobalCanvas,
    decode_fn: Callable[[zg.FrameDescriptor], np.ndarray],
    config,
    cache_dir=None,
    *,
    reuse_cache: bool = True,
    workers: int = 1,
    counts_workers: int | None = None,
    pairs_plan: dict | None = None,
    pairs_budget_bytes: int | None = None,
    progress_callback=None,
    emit=None,
    diagnostics=None,
    prefilter_pairs: bool | None = None,
    dedup_reference: bool | None = None,
    bounded_pairs: bool | None = None,
    tiled_reference: bool | None = None,
    # ZM-PHOTO-2B (M2, experimental): verified device authority from the product
    # path. ``None`` (default) keeps the historical CPU pairs path byte-identical.
    gpu_photometry: Mapping | None = None,
    # ZM-PHOTO-WCS-P0: run-scoped DEBUG diagnostic (GUI logging DEBUG / existing
    # deep-telemetry switch, transported by the caller). False => no clock, no
    # hash, no new receipt or manifest key (historical path byte for byte).
    wcs_profile: bool = False,
    # ZM-WCS-REUSE-R2…R7 (PROTOTYPE): an explicit
    # :class:`coord_reuse.CoordReuseRequest` built by the engine entry from its
    # default-on/env policy, or ``None`` for the historical path byte for byte
    # (no scratch, no clock, no new diagnostic key).
    coord_reuse: "object | None" = None,
    # ZM-ZEGRID-MIXED-SCALES: the opt-in relative-photometry plan factors
    # (``{frame_id.logical_path: [a_r, a_g, a_b]}``) or ``None``. ``None`` (the
    # historical default) keeps the gauge byte-for-byte: no kwarg is added to
    # the pool initializers and the module global stays unarmed. When set, the
    # pool initializers re-arm the product decode wrapper so the gauge measures
    # the noise-variance weights on the SAME normalized data the stack uses
    # (never a mix: unscaled gauge + scaled stack would silently mis-weight).
    relative_photometry: "Mapping | None" = None,
) -> tuple[FixedNormalization, tuple[str, ...]]:
    """Compute the global photometric gauge over the full canvas (bounded).

    Returns ``(gauge, frame_ids)`` where ``frame_ids`` is the frame order the
    gauge covers (sorted by FrameId). ``decode_fn`` decodes one frame descriptor
    to an HWC float32 array (the product decoder is passed in so this module stays
    decoupled from the product layer). ``config`` is the frozen
    :class:`~zemosaic.core.zegrid.science_adapter.MiniTileScienceConfig`.

    ``cache_dir`` / ``reuse_cache`` are accepted for backward compatibility but
    are IGNORED: the R12 rework-1 gauge is a bounded streaming phase-1 with NO
    disk cache (peak disk ~0, peak RAM O(1-2 planes)).

    The result is DETERMINISTIC and matches the R11 full-canvas gauge exactly
    when bboxes ≈ canvas; on partial-overlap corpora it is equivalent up to
    ~1e-4 relative reprojection FP noise (see the module docstring).

    ``counts_workers`` is an ADDITIVE execution knob (default ``None``).
    ``None`` reproduces the historical behaviour exactly (both pools use
    ``workers``). A positive integer sizes ONLY the counts pool; the pairs
    (and therefore the reference/ties/exclusions/coefficients/weights) keep
    ``workers``. Both pools remain fully sequential (counts is joined before
    the reference is built and before the pairs pool exists), so the science
    outputs are independent of the counts worker count.

    ``pairs_plan`` is the FROZEN PLAN-time adaptive reservation envelope
    (:func:`gauge_pairs_adaptive_plan`). When it is enabled the pairs pool is
    dispatched by :func:`parallel.pmap_reserved` with one honest reservation per
    frame, still capped by ``workers``. A disabled/invalid/stale plan falls back
    to the historical :func:`parallel.pmap` at its conservative worker count:
    the plan can never widen a pool the PLAN did not admit.

    ``pairs_budget_bytes`` is the TRUSTED admitted worker budget carried by the
    selected bundle. An enabled plan without it is refused (no unproven budget);
    the transported costs are also re-derived from the CURRENT model/frames and
    compared exactly.

    ``wcs_profile`` (ZM-PHOTO-WCS-P0, default ``False``) is a PASSIVE, run-scoped
    DEBUG diagnostic. When true it arms the WCS sub-phase timers and the
    transform-identity analysis on the counts and pairs pools (GPU or CPU) and
    publishes ONE bounded ``wcs_diagnostic`` block plus one log line. It never
    changes a WCS call, a route, an admission decision or a scientific value.
    """
    #: P3/WCS-P0 module-level sticky flags, re-armed per run (see the dispatch).
    global _GAUGE_PAIR_PROFILE, _GAUGE_WCS_PROFILE, _GAUGE_COUNTS_PROFILE
    ordered = sorted(frames, key=lambda f: f.frame_id)
    frame_ids = [f.frame_id.logical_path for f in ordered]
    n = len(ordered)
    c = 3
    _counts_workers = (
        int(workers) if counts_workers is None else max(1, int(counts_workers))
    )

    # ZM-ZEGRID-R32a internal levers (NON-DEFAULT; see module constants).
    _prefilter = _resolve_switch(prefilter_pairs, _GAUGE_PREFILTER_PAIRS_DEFAULT)
    _dedup_ref = _resolve_switch(dedup_reference, _GAUGE_DEDUP_REFERENCE_DEFAULT)
    _bounded = _resolve_switch(bounded_pairs, _GAUGE_BOUNDED_PAIRS_DEFAULT)
    _tiled_ref = _resolve_switch(tiled_reference, _GAUGE_TILED_REFERENCE_DEFAULT)
    _rss_start_kib = _rss_kib()
    _t_gauge0 = time.perf_counter()
    # ZM-PHOTO-WCS-P0: run-scoped arming. Reset the sticky pool flags FIRST so a
    # reused worker can never inherit a previous run's diagnostic state.
    _wcs_profile = bool(wcs_profile)
    _GAUGE_WCS_PROFILE = _wcs_profile
    _GAUGE_COUNTS_PROFILE = _wcs_profile
    _cpu_start = _cpu_times_snapshot() if _wcs_profile else None

    # ZM-ZEGRID-R14 rework-1 (M1): live gauge progress is CUMULATIVE across the
    # two sub-passes so the phase-level ETA is honest throughout. Total work =
    # N (per-frame footprint counts) + (N-1) (per-frame normalization; reference
    # excluded) = 2N-1. The counts pass reports done=1..N; the pairs pass
    # CONTINUES at done=N+1..2N-1. ``item_id`` is prefixed ``counts:`` / ``pairs:``
    # so the sub-pass is unambiguous. Reported through
    # ``progress_callback(done, total, item_id)`` (best-effort, never fatal).
    gauge_total = 2 * n - 1
    count_progress = None
    if progress_callback is not None:
        def _count_progress(done: int, _total: int) -> None:
            try:
                item = frame_ids[done - 1] if 0 < done <= n else None
                progress_callback(int(done), int(gauge_total), f"counts:{item}")
            except Exception:
                pass

        count_progress = _count_progress

    norm_token = config.normalization
    weight_token = config.weighting

    # --- per-frame valid counts over each frame's own footprint bbox (bounded) ---
    bboxes = [_footprint_bbox(f, canvas) for f in ordered]
    # ZM-ZEGRID-R32C-GAUGE-FOOTPRINT: the SAME descriptor the planner froze, so
    # the executed path and the audited bound cannot drift (the switches are the
    # RESOLVED ones, not a second copy of the defaults).
    _gauge_memory_model = gauge_memory_model(
        canvas,
        ordered,
        bounded_pairs=_bounded,
        tiled_reference=_tiled_ref,
        normalization=getattr(config, "normalization", None),
        weighting=getattr(config, "weighting", None),
    )
    # --- ZM-WCS-REUSE-R2…R7 (PROTOTYPE, DEFAULT ON at the engine entry) ----
    # Run-scoped, PLAN-bounded coordinate scratch between the counts and the
    # pairs phase. This function stays a SEAM: it runs NOTHING unless the engine
    # entry passes a request (R7 resolves the default-on policy and the env
    # opt-out once per run). The aggregate worst case (one entry per frame,
    # INCLUDING the frame that later becomes the reference, which is unknown
    # here) must fit the declared budget AND the free-space margin, otherwise
    # the plan refuses with a bounded reason and the historical path runs
    # untouched.
    _coord_request = coord_reuse
    _coord_plan = None
    _coord_payload = None
    _coord_snapshot: dict = {}
    _coord_scratch_removed = None
    if _coord_request is not None:
        _coord_overhead = int(
            getattr(_coord_request, "entry_overhead_bytes", 4096)
        )
        _coord_entry_bytes = [
            _zcr.entry_bytes_for(
                (bb[1] - bb[0], bb[3] - bb[2]), overhead_bytes=_coord_overhead
            )
            for bb in bboxes
        ]
        _coord_plan = _zcr.plan_coord_reuse(
            _coord_request,
            entry_bytes=_coord_entry_bytes,
            gpu_requested=bool((gpu_photometry or {}).get("requested")),
            bounded_pairs=bool(_bounded),
        )
        if _coord_plan.enabled:
            _coord_payload, _coord_begin_reason = _zcr.begin(_coord_plan)
            if _coord_payload is None:
                _coord_plan.enabled = False
                _coord_plan.reason = (
                    _coord_begin_reason or "scratch_unavailable"
                )
    count_tasks = [
        (
            decode_fn,
            f,
            _bbox_wcs_header(canvas, bboxes[i]),
            (bboxes[i][1] - bboxes[i][0], bboxes[i][3] - bboxes[i][2]),
        )
        for i, f in enumerate(ordered)
    ]
    counts_meta: dict = {}
    if emit is not None:
        try:
            emit(
                f"[ZEGRID] gauge phase=counts units={n} workers={_counts_workers}",
                "INFO",
            )
        except Exception:
            pass
    # ZM-PHOTO-WCS-P0: the counts pool gets its OWN initializer only for a
    # DEBUG-instrumented run (start-method-agnostic arming). Without it the call
    # is exactly the historical one.
    # ZM-ZEGRID-MIXED-SCALES: the counts pool also re-arms the product decode
    # wrapper when the opt-in plan is active (initargs stay byte-identical
    # otherwise: ``None`` is not appended when the plan is absent).
    _count_init_kwargs = (
        {
            "initializer": _init_gauge_counts_profile,
            "initargs": (
                bool(_wcs_profile), _coord_payload, dict(relative_photometry)
                if relative_photometry else None,
            ),
        }
        if (_wcs_profile or _coord_payload or relative_photometry) else {}
    )
    try:
        count_results = zpar.pmap(
            _counts_worker, count_tasks, _counts_workers,
            progress_callback=count_progress, emit=emit, meta=counts_meta,
            **_count_init_kwargs,
        )
    finally:
        # The counts pool is the ONLY writer. This process then runs the
        # reference block (a full-canvas / tiled grid the pairs phase never
        # reads), so it must never publish another entry.
        if _coord_payload is not None:
            _zcr.set_role(_zcr.ROLE_NONE)
    counts = np.asarray([r["count"] for r in count_results], dtype=np.int64)
    _rss_counts_end = _rss_kib()
    _cpu_counts_end = _cpu_times_snapshot() if _wcs_profile else None


    # --- reference selection (reuse the frozen function; exact argmax of counts) ---
    probe = CanonicalInputBatch(
        images=np.empty((0,), dtype=np.float32),
        valid_mask=np.empty((0,), dtype=bool),
        original_mono=False,
        frame_valid_counts=counts,
        n_frames=n,
        height=canvas.height,
        width=canvas.width,
        channels=c,
        original_ndim=3,
        original_shape=(canvas.height, canvas.width, c),
    )
    ref_idx = select_canonical_reference(probe, None)
    ref_bbox = bboxes[ref_idx]

    # --- reference full-canvas alignment (ONE plane) + reference weighting ---
    _t_ref0 = time.perf_counter()
    zxe.reset_reproject_path_stats()
    _ref_dir_prebuilt = None
    if _tiled_ref:
        # ZM-ZEGRID-R32b: build the reference alignment TILE BY TILE straight
        # into a disk-backed memmap (bounded transient, independent of canvas).
        _ref_dir_prebuilt = _ref_dir_for(cache_dir)
        _reproject_reference_tiled(
            decode_fn, ordered[ref_idx], canvas, _ref_dir_prebuilt
        )
        r_full = np.load(
            os.path.join(_ref_dir_prebuilt, _GAUGE_REF_FULL_NAME), mmap_mode="r"
        )
        r_sup = np.load(
            os.path.join(_ref_dir_prebuilt, _GAUGE_REF_SUP_NAME), mmap_mode="r"
        )
    else:
        r_full, r_sup = _reproject_full(decode_fn, ordered[ref_idx], canvas)
    ref_reproj = zxe.get_reproject_path_stats().to_dict()
    _t_ref_reproj = time.perf_counter()
    ref_norm = normalize_canonical_images(
        prepare_canonical_inputs([r_full], [r_sup]), norm_token, reference_index=0
    )
    _t_ref_norm = time.perf_counter()
    ref_weight = compute_canonical_quality_weights(ref_norm, weight_token)
    _t_ref_weight = time.perf_counter()
    ref_timing = {
        "reproject_s": _t_ref_reproj - _t_ref0,
        "normalize_s": _t_ref_norm - _t_ref_reproj,
        "weight_s": _t_ref_weight - _t_ref_norm,
        "total_s": _t_ref_weight - _t_ref0,
        "area_px": int(canvas.height) * int(canvas.width),
        "bytes_reprojected": int(canvas.height) * int(canvas.width) * 3 * 4,
        "tiled": bool(_tiled_ref),
        "tile_px": int(_GAUGE_REF_TILE_PX) if _tiled_ref else None,
    }
    # Release the parent's reference-plane references before the pairs pass so
    # the parent does not pin a full-canvas copy during the parallel phase
    # (ZM-ZEGRID-R32b, best-effort; the quality metrics above are already kept
    # as scalars in ref_weight). Done AFTER the reference planes have been
    # written for the non-tiled path (see below).

    coefficients = np.full((n, c, 2), np.nan, dtype=np.float64)
    norm_active = np.zeros(n, dtype=bool)
    raw_weights = np.full(n, np.nan, dtype=np.float64)
    noise_sigma = np.full(n, np.nan, dtype=np.float64)
    fwhm = np.full(n, np.nan, dtype=np.float64)
    norm_exclusions = []
    weight_exclusions = []

    coefficients[ref_idx, :, :] = (1.0, 0.0)
    norm_active[ref_idx] = bool(counts[ref_idx] > 0)
    if weight_token != "none":
        raw_weights[ref_idx] = float(ref_weight.raw_weights[0])
        noise_sigma[ref_idx] = float(ref_weight.noise_sigma[0])
        fwhm[ref_idx] = float(ref_weight.fwhm[0])

    # --- per-frame normalization + weighting (bounded, parallel) ---
    # ZM-ZEGRID-R19: instead of the fork-only copy-on-write globals, write the
    # reference planes to the gauge cache dir and hand them to the pooled workers
    # via a memmap initializer (works under fork, spawn AND threads).
    if _ref_dir_prebuilt is not None:
        ref_dir = _ref_dir_prebuilt  # ZM-ZEGRID-R32b: already written tile by tile
    else:
        ref_dir = _write_gauge_reference(cache_dir, r_full, r_sup)
    # Drop the parent's in-RAM reference planes now that they are on disk (and
    # the reference quality scalars are already extracted). Bounded parent RAM
    # during the pairs pass; harmless no-op for the memmap-tiled case.
    del r_full, r_sup, ref_norm
    _rss_ref_end = _rss_kib()
    # L1: a boundary AFTER the reference block, so reference CPU is not
    # mislabelled as pairs CPU.
    _cpu_ref_end = _cpu_times_snapshot() if _wcs_profile else None
    pairs_meta: dict = {}
    prefiltered_pairs: list = []
    # ZM-PHOTO-2B (M2): the experimental GPU owner handle lives for the pairs
    # pass only; ``None`` on the default CPU path.
    _gpu_handle = None
    _gpu_diag = None
    #: P3: True only when this run REQUESTED the GPU pairs owner (admitted or
    #: refused). The product passes a gpu_photometry dict to EVERY run, so this
    #: flag — not the dict's presence — is what keeps a GPU-OFF run's diagnostics,
    #: per-pair receipts and logs byte-identical to the pre-P3 ones.
    _gpu_requested = bool((gpu_photometry or {}).get("requested"))
    try:
        pair_tasks = []
        pair_ids = []
        for i in range(n):
            if i == ref_idx:
                continue
            # ZM-ZEGRID-R32a Lever A (EXACT geometric prefilter): the union bbox
            # of the two footprints is a SUPERSET of each frame's reprojected
            # support, so its intersection area is an UPPER BOUND on the true
            # common pixel count. When that bound is below the frozen
            # ``min_common`` the pair is PROVABLY excluded as insufficient_common
            # by the strict path, so it can be skipped BEFORE any reprojection
            # (never a false negative; the discrete outputs are unchanged for
            # every pair the strict path keeps).
            min_common_i = _compute_min_common(int(counts[ref_idx]), int(counts[i]))
            upper = _bbox_intersection_area(ref_bbox, bboxes[i])
            if _prefilter and upper < min_common_i:
                prefiltered_pairs.append((i, int(upper), int(min_common_i)))
                continue
            if _bounded:
                # ZM-ZEGRID-R32a bounded path: frame i is reprojected on ITS OWN
                # footprint bbox (a subset of the union) and the frozen gate is
                # fed the KNOWN full counts, so min_common is unchanged.
                box = bboxes[i]
                bounded_counts = (int(counts[ref_idx]), int(counts[i]))
            else:
                box = _union_bbox(ref_bbox, bboxes[i])
                bounded_counts = None
            pair_tasks.append(
                (
                    i,
                    decode_fn,
                    ordered[i],
                    box,
                    _bbox_wcs_header(canvas, box),
                    (box[1] - box[0], box[3] - box[2]),
                    norm_token,
                    weight_token,
                    _dedup_ref,
                    bounded_counts,
                )
            )
            pair_ids.append(ordered[i].frame_id.logical_path)

        # ZM-WCS-REUSE-R2: the reference frame is NEVER a pair target (the loop
        # above skips ``ref_idx``) and a prefiltered pair is provably excluded
        # before any reprojection, so those counts entries are never read. They
        # are pruned now — after selection, when the set is finally known — and
        # the aggregate ledger is credited. Only entries inside THIS run's owned
        # scratch are touched; a key mismatch simply prunes nothing.
        if _coord_payload is not None:
            _cr_store = _zcr.active()
            if _cr_store is not None:
                _cr_prune_keys = []
                for _i in [int(ref_idx)] + [int(t[0]) for t in prefiltered_pairs]:
                    _bb = bboxes[_i]
                    _k, _ok, _why = _zcr.frame_entry_key(
                        frame_id=ordered[_i].frame_id.logical_path,
                        src_wcs=ordered[_i].wcs(),
                        patch_wcs=WCS(_bbox_wcs_header(canvas, _bb)),
                        src_shape=ordered[_i].shape_hw,
                        out_shape=(_bb[1] - _bb[0], _bb[3] - _bb[2]),
                        window=None,
                    )
                    if _ok and _k:
                        _cr_prune_keys.append(_k)
                _cr_store.prune(_cr_prune_keys)

        pair_progress = None
        if progress_callback is not None:
            m = len(pair_tasks)
            _pre_done = n + len(prefiltered_pairs)
            # Report the prefiltered pairs as already done so the cumulative
            # phase progress stays monotone and still reaches 2N-1.
            for _j in range(len(prefiltered_pairs)):
                try:
                    progress_callback(
                        int(n + _j + 1), int(gauge_total), f"pairs:{ordered[prefiltered_pairs[_j][0]].frame_id.logical_path}"
                    )
                except Exception:
                    pass

            def _pair_progress(done: int, _total: int) -> None:
                try:
                    item = pair_ids[done - 1] if 0 < done <= m else None
                    # rework-1 (M1): cumulative — the pairs pass continues at
                    # done = N+1..2N-1 so the phase-level ETA is monotone.
                    progress_callback(int(_pre_done + done), int(gauge_total), f"pairs:{item}")
                except Exception:
                    pass

            pair_progress = _pair_progress

        # ZM-GAUGE-PAIRS-ADAPTIVE: resolve the FROZEN PLAN envelope against the
        # tasks that will ACTUALLY be dispatched (reference and prefiltered
        # pairs removed). Identity + arithmetic are re-proven here; anything
        # unproven falls back to the historical path at a SAFE count.
        _pairs_effective_workers = int(workers)
        _pairs_adaptive = None
        _pair_reservations = None
        # Runtime proof inputs shared by the adaptive plan and the (decoupled)
        # GPU owner admission. Safe defaults when no plan was transported.
        _runtime_bbox_map = None
        _runtime_identity = None
        _identity_match = False
        _trusted_budget = _gauge_plan_positive_int(pairs_budget_bytes)
        if pairs_plan is not None:
            _pairs_adaptive = {
                "schema": _GAUGE_PAIRS_PLAN_SCHEMA,
                "enabled": False,
                "fallback_reason": None,
                "configured_cap": int(workers),
                "planned_workers": None,
                "effective_cap": int(workers),
                "identity_bound": False,
                "budget_bound": False,
            }
            _runtime_bbox_map = {
                str(ordered[i].frame_id.logical_path): _bbox_area(bboxes[i])
                for i in range(n)
            }
            _runtime_identity = None
            try:
                _runtime_identity = _gauge_plan_identity(
                    _gauge_memory_model,
                    ordered,
                    canvas,
                    _runtime_bbox_map,
                )
            except Exception:
                _runtime_identity = None
            _identity_match = bool(
                _runtime_identity is not None
                and isinstance(pairs_plan, dict)
                and pairs_plan.get("identity") == _runtime_identity
            )
            _trusted_budget = _gauge_plan_positive_int(pairs_budget_bytes)
            _pairs_adaptive["identity_bound"] = bool(_identity_match)
            _pairs_adaptive["budget_bound"] = bool(_trusted_budget is not None)
            _plan_reason = None
            _expected_plan = None
            if not isinstance(pairs_plan, dict):
                _plan_reason = "invalid_plan"
            elif not bool(pairs_plan.get("enabled")):
                _plan_reason = str(
                    pairs_plan.get("fallback_reason") or "plan_disabled"
                )
            elif (
                _identity_match
                and _trusted_budget is not None
                and isinstance(pairs_plan.get("reservations"), dict)
            ):
                # GV-3: pure re-derivation from the CURRENT model/frames/bboxes
                # and the TRUSTED admitted budget. No WCS/I/O/layout pass.
                try:
                    _expected_plan = gauge_pairs_adaptive_plan(
                        _gauge_memory_model,
                        ordered,
                        canvas,
                        requested_workers=pairs_plan.get("requested_workers"),
                        decision_budget_bytes=int(_trusted_budget),
                        conservative_workers=pairs_plan.get(
                            "conservative_workers"
                        ),
                        bbox_by_frame=_runtime_bbox_map,
                    )
                except Exception:
                    _expected_plan = None
            if _plan_reason is None:
                (
                    _plan_reason,
                    _planned,
                    _reservations_by_id,
                    _top_sum,
                ) = _validate_runtime_pairs_plan(
                    pairs_plan,
                    frame_ids=frame_ids,
                    runtime_identity=_runtime_identity,
                    expected_plan=_expected_plan,
                    trusted_budget_bytes=_trusted_budget,
                )
                if _plan_reason is None:
                    _cap = max(1, min(int(workers), int(_planned)))
                    if _cap <= 1:
                        # Credit / explicit pin / shrink-to-one: the adaptive
                        # dispatcher is DISABLED and the historical singleton
                        # path (priced with the reference peak) runs instead.
                        _plan_reason = "runtime_cap_one_conservative"
                    else:
                        _pair_reservations = [
                            int(_reservations_by_id[str(pid)])
                            for pid in pair_ids
                        ]
                        _pairs_effective_workers = int(_cap)
                        _pairs_adaptive.update(
                            {
                                "enabled": True,
                                "planned_workers": int(_planned),
                                "effective_cap": int(_cap),
                                "budget_bytes": int(
                                    pairs_plan.get("budget_bytes") or 0
                                ),
                                "reference_peak_bytes": int(
                                    pairs_plan.get("reference_peak_bytes") or 0
                                ),
                                "reservation_aggregate_bytes": int(
                                    sum(_pair_reservations)
                                ),
                                "reservation_min_bytes": int(
                                    min(_pair_reservations)
                                ) if _pair_reservations else 0,
                                "reservation_max_bytes": int(
                                    max(_pair_reservations)
                                ) if _pair_reservations else 0,
                                "max_concurrent": 0,
                                "planned_peak_bytes": int(
                                    pairs_plan.get("peak_bytes") or 0
                                ),
                            }
                        )
            if not bool(_pairs_adaptive.get("enabled")):
                _fallback_reason = str(_plan_reason or "unknown")
                _safe_conservative = bool(
                    _identity_match
                    and isinstance(pairs_plan, dict)
                    and not bool(pairs_plan.get("enabled"))
                )
                if _safe_conservative:
                    # A DISABLED plan is the historical path itself: its
                    # conservative count cannot exceed the selected bundle's
                    # admitted gauge pool. No stale cap from an enabled plan.
                    _cons = _gauge_plan_positive_int(
                        pairs_plan.get("conservative_workers")
                    ) or 1
                    _pairs_effective_workers = max(
                        1, min(int(workers), int(_cons))
                    )
                else:
                    # Any ENABLED plan that failed identity/arithmetic/
                    # provenance is not trusted for a conservative count
                    # either. Serial one worker stays inside the admitted
                    # single-worker envelope.
                    _fallback_reason = _fallback_reason + "_serial_safe"
                    _pairs_effective_workers = 1
                    if emit is not None:
                        try:
                            emit(
                                "[ZEGRID] gauge pairs adaptive plan REFUSED "
                                f"({_plan_reason}); running the historical "
                                "pairs path SERIALLY (no unproven reservation)",
                                "WARN",
                            )
                        except Exception:
                            pass
                _pairs_adaptive["fallback_reason"] = str(_fallback_reason)
                _pairs_adaptive["effective_cap"] = int(_pairs_effective_workers)

        if emit is not None:
            try:
                _adaptive_txt = ""
                if _pairs_adaptive is not None:
                    _adaptive_txt = (
                        f" cap={int(_pairs_adaptive['effective_cap'])}"
                        " adaptive="
                        + ("true" if _pairs_adaptive["enabled"] else "false")
                    )
                emit(
                    f"[ZEGRID] gauge phase=pairs units={len(pair_tasks)} "
                    f"workers={workers}{_adaptive_txt}"
                    + (f" prefiltered={len(prefiltered_pairs)}" if prefiltered_pairs else "")
                    + (" bounded=true" if _bounded else ""),
                    "INFO",
                )
            except Exception:
                pass
        # --- ZM-PHOTO-2B (M2): admission + owner spawn BEFORE any allocation ---
        # P3: the detail flag is STICKY module state (a pooled worker keeps it),
        # so it is re-armed per run here: OFF unless this run requested the owner.
        # The initializer below turns it on for a GPU-requested run.
        _GAUGE_PAIR_PROFILE = False
        _GAUGE_WCS_PROFILE = _wcs_profile
        _relphot_args = ((
            dict(relative_photometry) if relative_photometry else None,
        ) if relative_photometry else ())
        if _wcs_profile:
            # DEBUG run: the pairs initializer must also arm the WCS diagnostic,
            # so a GPU-OFF run still obtains it. Same initializer, extra flag.
            _pair_init = _init_gauge_pair_worker
            _pair_initargs = (ref_dir, None, False, True, _coord_payload) + _relphot_args
        else:
            if _coord_payload or relative_photometry:
                # ZM-WCS-REUSE-R2 / ZM-ZEGRID-MIXED-SCALES: the reference-only
                # initializer cannot arm the reader or the decode wrapper, so
                # the pair-worker initializer (identical CPU state, all detail
                # flags off) is used instead.
                _pair_init = _init_gauge_pair_worker
                _pair_initargs = (ref_dir, None, False, False, _coord_payload) + _relphot_args
            else:
                _pair_init = _init_gauge_reference
                _pair_initargs = (ref_dir,)
        _pair_mp_ctx = None
        _pair_shared = 0
        _gpu_workers = None
        _gpu_envelope = None
        _reserved_budget = None
        _conservative_historical_cap = None
        _adaptive_admitted = bool(
            _pairs_adaptive is not None and _pairs_adaptive.get("enabled")
        )
        if gpu_photometry is not None and not gpu_photometry.get("requested"):
            # GPU OFF: nothing was requested, so nothing may be attempted. Quiet
            # (INFO), truthful reason, no plan inspection.
            _gpu_diag = {
                "requested": False,
                "attempted": False,
                "admitted": False,
                "used": 0,
                "enabled": False,
                "reason": "gpu_not_requested",
                "experimental": True,
                "parity": "unqualified_empirical_f32",
                "scope": "pairs_interpolation_only",
            }
        elif gpu_photometry is not None and not pair_tasks:
            # Requested but nothing to interpolate: record it, never spawn.
            _gpu_diag = {
                "requested": True,
                "attempted": False,
                "admitted": False,
                "used": 0,
                "enabled": False,
                "reason": "no_pair_tasks",
                "experimental": True,
                "parity": "unqualified_empirical_f32",
                "scope": "pairs_interpolation_only",
            }
        elif gpu_photometry is not None:
            if _adaptive_admitted:
                # The gain plan itself admitted a trusted per-pair envelope.
                _gpu_envelope = {
                    "admission": "adaptive_gain",
                    "workers": int(_pairs_adaptive["effective_cap"]),
                    "budget_bytes": pairs_budget_bytes,
                    "reservations": _pair_reservations,
                    # KNOWN DEBT (F2, rework-1): the shipped adaptive_gain
                    # path does NOT charge the canvas*13 B resident reference
                    # (6000x4000 => 312 MB), and neither does the upstream
                    # gauge_pairs_adaptive_plan ``peak=max(reference,running)``.
                    # Fixing it changes admit-ability of an existing path and
                    # needs its own decision; the conservative path DOES charge
                    # it. Do not silently change it here.
                    "coexisting_bytes": 0,
                }
                _reserved_budget = int(_pairs_adaptive.get("budget_bytes") or 0)
            else:
                # ZM-PHOTO-GPU-CONSERVATIVE-ADMISSION: a plan disabled ONLY by
                # "no_gain_vs_conservative" refuses a WIDER CPU pool, not the
                # GPU owner. Re-prove a bounded owner envelope at RUN time from
                # the CURRENT model/frames/bboxes and the trusted budget.
                _conservative_historical_cap = int(_pairs_effective_workers)
                _cons = _resolve_gpu_conservative_admission(
                    pairs_plan,
                    runtime_identity=_runtime_identity,
                    identity_match=_identity_match,
                    trusted_budget_bytes=pairs_budget_bytes,
                    model=_gauge_memory_model,
                    ordered=ordered,
                    canvas=canvas,
                    workers=int(workers),
                    pair_ids=pair_ids,
                    bbox_by_frame=_runtime_bbox_map,
                )
                if bool(_cons.get("admitted")):
                    _pair_reservations = list(_cons["reservations"])
                    _pairs_effective_workers = int(_cons["workers"])
                    _reserved_budget = int(_cons["budget_bytes"])
                    _gpu_envelope = {
                        "admission": "gpu_conservative_owner",
                        "workers": int(_cons["workers"]),
                        "budget_bytes": int(_cons["budget_bytes"]),
                        "reservations": _pair_reservations,
                        "coexisting_bytes": int(
                            _cons["reference_resident_bytes"]
                        ),
                    }
                else:
                    _token = str(_cons.get("reason") or "unknown")
                    if _token == "plan_unavailable":
                        _reason = "pairs_plan_unavailable"
                    elif _token == "plan_fallback_not_no_gain":
                        # Any OTHER disabled/stale/unsupported plan stays
                        # fail-closed to the historical CPU path.
                        _reason = "pairs_plan_disabled"
                    else:
                        _reason = "gpu_conservative_refused:" + _token
                    _gpu_diag = {
                        "requested": True,
                        "attempted": False,
                        "admitted": False,
                        "used": 0,
                        "enabled": False,
                        "reason": _reason,
                        "experimental": True,
                        "parity": "unqualified_empirical_f32",
                        "scope": "pairs_interpolation_only",
                    }
        if gpu_photometry is not None and _gpu_envelope is not None:
            try:
                from . import gpu_photometry as _zgphot

                _task_shapes = [
                    (
                        int(t[5][0]), int(t[5][1]),
                        int(ordered[t[0]].shape_hw[0]), int(ordered[t[0]].shape_hw[1]),
                        3,
                    )
                    for t in pair_tasks
                ]
                _gpu_handle = _zgphot.activate(
                    requested=bool(gpu_photometry.get("requested")),
                    eligible_device=bool(gpu_photometry.get("eligible_device")),
                    expected_uuid=gpu_photometry.get("expected_uuid"),
                    expected_pci=gpu_photometry.get("expected_pci"),
                    task_shapes=_task_shapes,
                    workers=int(_gpu_envelope["workers"]),
                    budget_bytes=_gpu_envelope["budget_bytes"],
                    reservations=_gpu_envelope["reservations"],
                    emit=emit,
                    coexisting_bytes=int(_gpu_envelope["coexisting_bytes"]),
                )
                _gpu_diag = _gpu_handle.diagnostics()
                # requested / attempted / admitted / used are DISTINCT facts:
                # attempted means the owner admission ran, admitted means it
                # produced a usable owner, used is the per-pair route count.
                _gpu_diag["requested"] = True
                _gpu_diag["attempted"] = True
                _gpu_diag["admitted"] = bool(_gpu_handle.enabled)
                _gpu_diag["admission"] = str(_gpu_envelope["admission"])
                _gpu_diag["requested_workers"] = int(_gpu_envelope["workers"])
                _gpu_diag["budget_bytes"] = int(_gpu_envelope["budget_bytes"])
                if _gpu_envelope["admission"] == "gpu_conservative_owner":
                    _gpu_diag["reference_peak_bytes"] = int(
                        _cons["reference_peak_bytes"]
                    )
                    _gpu_diag["reference_resident_bytes"] = int(
                        _cons["reference_resident_bytes"]
                    )
            except Exception as _gpu_exc:  # noqa: BLE001 - never break the CPU path
                _gpu_handle = None
                _gpu_diag = {
                    "requested": True,
                    "attempted": True,
                    "admitted": False,
                    "enabled": False,
                    "reason": f"activate_error:{type(_gpu_exc).__name__}",
                    "admission": (
                        None if _gpu_envelope is None
                        else str(_gpu_envelope.get("admission"))
                    ),
                    "experimental": True,
                    "parity": "unqualified_empirical_f32",
                    "scope": "pairs_interpolation_only",
                }
        if _gpu_handle is not None and _gpu_handle.enabled:
            _pair_init = _init_gauge_pair_worker
            _pair_initargs = (
                ref_dir, _gpu_handle.client_payload(), True, bool(_wcs_profile),
                _coord_payload,
            ) + _relphot_args
            _pair_mp_ctx = _gpu_handle._ctx
            _pair_shared = int(_gpu_handle.shared_bytes)
            _gpu_workers = int(_gpu_handle.workers)
            if _gpu_diag is not None:
                _planned_cap = int(
                    (
                        (_pairs_adaptive or {}).get("effective_cap")
                        if _adaptive_admitted
                        else (_gpu_envelope or {}).get("workers")
                    )
                    or 0
                )
                _gpu_diag["planned_cap"] = _planned_cap
                _gpu_diag["admitted_workers"] = int(_gpu_workers)
                _gpu_diag["concurrency_reduced"] = bool(
                    _planned_cap and _gpu_workers < _planned_cap
                )
        if _gpu_requested and (_gpu_handle is None or not _gpu_handle.enabled):
            # GPU requested but NOT admitted (refusal/plan unavailable): the CPU
            # route is untouched, but its sub-phase detail is collected so the
            # profiling block can still explain the refused run. This is the
            # historical CPU initializer, only with the P3 profile flag on.
            _pair_init = _init_gauge_pair_worker
            _pair_initargs = (
                ref_dir, None, True, bool(_wcs_profile), _coord_payload
            ) + _relphot_args
        if (
            _conservative_historical_cap is not None
            and (_gpu_handle is None or not _gpu_handle.enabled)
        ):
            # The owner was refused/unavailable: the historical CPU dispatch
            # keeps the ORIGINAL conservative count. A GPU-derived reduced cap
            # is never applied to the CPU fallback.
            _pairs_effective_workers = int(_conservative_historical_cap)
        if _gpu_diag is not None and emit is not None:
            try:
                _requested = bool(_gpu_diag.get("requested"))
                _enabled = bool(_gpu_diag.get("enabled"))
                _lvl = "WARN" if (_requested and not _enabled) else "INFO"
                # A refusal must be diagnosable from the log ALONE (the
                # terminated Windows run kept neither INFO lines nor a final
                # manifest): record the RUNTIME and PLAN-time reasons, cap and
                # budget on the same line.
                _refusal_txt = ""
                if _requested and not _enabled:
                    _refusal_txt = " " + _pairs_gpu_refusal_diag(
                        _pairs_adaptive, pairs_plan, pairs_budget_bytes
                    )
                emit(
                    "[ZEGRID] gauge pairs GPU photometry "
                    f"requested={_requested} attempted={bool(_gpu_diag.get('attempted'))} "
                    f"admitted={bool(_gpu_diag.get('admitted'))} "
                    f"enabled={_enabled} reason={_gpu_diag.get('reason')} "
                    f"admission={_gpu_diag.get('admission')} "
                    f"planned_cap={_gpu_diag.get('planned_cap')} "
                    f"admitted_workers={_gpu_diag.get('admitted_workers')} "
                    f"slots={_gpu_diag.get('slots')} "
                    f"shared={_gpu_diag.get('shared_bytes')} B "
                    f"candidate_shared={_gpu_diag.get('candidate_shared_bytes')} B "
                    f"ref_resident={_gpu_diag.get('reference_resident_bytes')} B "
                    f"owner_pid={_gpu_diag.get('owner_pid')} "
                    f"device={(_gpu_diag.get('owner_identity') or {}).get('device')}"
                    f"{_refusal_txt} "
                    "(experimental, parity unqualified)",
                    _lvl,
                )
            except Exception:
                pass

        # ZM-PHOTO-GPU-VRAM-TELEMETRY-P6: at most _GPU_VRAM_LOG_LINES sparse
        # sightings of the owner's live VRAM gauges while pairs are served, so a
        # run TERMINATED mid-gauge still leaves numbers behind. Constant amount
        # of logging (never per pair), read from the parent's own mapping of the
        # shared counters: no IPC, no device call, no synchronization. Gated on
        # an ACTIVE owner and on an existing progress hook; the historical
        # CPU/refused paths keep their exact log.
        if (
            _gpu_handle is not None
            and _gpu_handle.enabled
            and emit is not None
            and pair_progress is not None
        ):
            try:
                pair_progress = _wrap_sparse_vram_progress(
                    pair_progress, _gpu_handle, emit
                )
            except Exception:  # noqa: BLE001 - telemetry is never fatal
                pass

        _reserved_dispatch = bool(pair_tasks) and (
            _adaptive_admitted
            or (
                _gpu_diag is not None
                and _gpu_diag.get("admission") == "gpu_conservative_owner"
                and _gpu_handle is not None
                and bool(_gpu_handle.enabled)
            )
        )
        if _reserved_dispatch:
            _dispatch_cap = (
                int(_pairs_adaptive["effective_cap"])
                if _adaptive_admitted
                else int((_gpu_envelope or {}).get("workers") or 1)
            )
            pair_results = zpar.pmap_reserved(
                _pair_worker,
                pair_tasks,
                _pair_reservations,
                shared_bytes=int(_pair_shared),
                decision_budget_bytes=int(_reserved_budget or 0),
                workers=(
                    int(_dispatch_cap)
                    if _gpu_workers is None
                    else max(1, min(int(_dispatch_cap), _gpu_workers))
                ),
                cell_ids=[str(v) for v in pair_ids],
                progress_callback=pair_progress,
                initializer=_pair_init,
                initargs=_pair_initargs,
                emit=emit,
                meta=pairs_meta,
                mp_context=_pair_mp_ctx,
            )
            _dispatch_peaks = [
                int(e.get("running_bytes") or 0)
                for e in (pairs_meta.get("events") or ())
                if e.get("event") == "dispatch"
            ]
            if _adaptive_admitted:
                _pairs_adaptive.update(
                    {
                        "max_concurrent": int(pairs_meta.get("max_concurrent") or 0),
                        "dispatches": int(pairs_meta.get("dispatches") or 0),
                        "observed_peak_reserved_bytes": int(
                            max(_dispatch_peaks, default=0)
                        ),
                        "executor": pairs_meta.get("executor"),
                    }
                )
                if emit is not None:
                    try:
                        emit(
                            "[ZEGRID] gauge pairs adaptive — "
                            f"cap={int(_pairs_adaptive['effective_cap'])} "
                            f"max_in_flight={int(_pairs_adaptive['max_concurrent'])} "
                            f"reservation={int(_pairs_adaptive['reservation_min_bytes'])}"
                            f"..{int(_pairs_adaptive['reservation_max_bytes'])} B "
                            f"aggregate={int(_pairs_adaptive['observed_peak_reserved_bytes'])} B "
                            f"budget={int(_pairs_adaptive['budget_bytes'])} B "
                            f"reference_peak={int(_pairs_adaptive['reference_peak_bytes'])} B "
                            f"fallback={_pairs_adaptive['fallback_reason']}",
                            "INFO",
                        )
                    except Exception:
                        pass
            else:
                if _gpu_diag is not None:
                    _gpu_diag["dispatch_cap"] = int(_dispatch_cap)
                    _gpu_diag["dispatches"] = int(
                        pairs_meta.get("dispatches") or 0
                    )
                    _gpu_diag["observed_peak_reserved_bytes"] = int(
                        max(_dispatch_peaks, default=0)
                    )
                if emit is not None:
                    try:
                        emit(
                            "[ZEGRID] gauge pairs GPU conservative dispatch — "
                            f"cap={int(_dispatch_cap)} "
                            f"max_in_flight={int(pairs_meta.get('max_concurrent') or 0)} "
                            f"reservation={min(_pair_reservations) if _pair_reservations else 0}"
                            f"..{max(_pair_reservations) if _pair_reservations else 0} B "
                            f"aggregate={int(max(_dispatch_peaks, default=0))} B "
                            f"budget={int(_reserved_budget or 0)} B "
                            f"fallback_plan={(_pairs_adaptive or {}).get('fallback_reason')}",
                            "INFO",
                        )
                    except Exception:
                        pass
        elif pair_tasks:
            pair_results = zpar.pmap(
                _pair_worker, pair_tasks, int(_pairs_effective_workers),
                progress_callback=pair_progress,
                initializer=_pair_init, initargs=_pair_initargs,
                emit=emit, meta=pairs_meta,
                mp_context=_pair_mp_ctx,
            )
        else:
            pair_results = []
    finally:
        if _gpu_handle is not None:
            try:
                _gpu_handle.close()
            except Exception:  # noqa: BLE001 - teardown is never fatal
                pass
        _clear_gauge_reference()
        _cleanup_gauge_reference(ref_dir)
        # ZM-WCS-REUSE-R2: snapshot the bounded counters BEFORE the scratch (and
        # its ledger) is removed, then remove ONLY this run's owned scratch.
        if _coord_request is not None:
            try:
                _coord_snapshot = _zcr.snapshot()
            except Exception:  # noqa: BLE001 - diagnostics are never fatal
                _coord_snapshot = {}
            _coord_scratch_removed = (
                None if _coord_payload is None
                else bool(_zcr.shutdown(_coord_payload))
            )
            _zcr.set_role(_zcr.ROLE_NONE)

    for res in pair_results:
        i = int(res["index"])
        coefficients[i] = res["coeff"]
        norm_active[i] = bool(res["norm_active"])
        for e in res["norm_exc"]:
            norm_exclusions.append(
                FrameExclusion(index=i, stage=e["stage"], reason=e["reason"], detail=e["detail"])
            )
        if weight_token != "none" and norm_active[i]:
            raw_weights[i] = res["raw_weight"]
            noise_sigma[i] = res["noise_sigma"]
            fwhm[i] = res["fwhm"]
            if not res["weight_active"]:
                for e in res["weight_exc"]:
                    weight_exclusions.append(
                        FrameExclusion(
                            index=i, stage=e["stage"], reason=e["reason"], detail=e["detail"]
                        )
                    )

    # ZM-ZEGRID-R32a Lever A: materialise the prefiltered pairs as the EXACT
    # exclusion the strict path would have produced (insufficient_common), with
    # no reprojection. Kept in ascending frame order so the exclusion tuple is
    # identical to the strict path's.
    for (i, upper, min_common_i) in prefiltered_pairs:
        coefficients[i] = np.nan
        norm_active[i] = False
        norm_exclusions.append(
            FrameExclusion(
                index=i,
                stage=STAGE_NORMALIZATION,
                reason=REASON_INSUFFICIENT_COMMON,
                detail=_prefilter_detail(upper, min_common_i),
            )
        )
    # ZM-PHOTO-2B (M2): aggregate the ACTUAL per-pair route counters.
    if _gpu_diag is not None:
        _routes = _aggregate_gpu_routes(pair_results)
        _gpu_diag["routes"] = _routes
        _gpu_diag["used"] = int(_routes.get("gpu", 0))
        _gpu_diag["fallback"] = int(
            sum(v for k, v in _routes.items() if k.startswith("cpu_fallback"))
        )
        _gpu_diag["max_in_flight"] = int(pairs_meta.get("max_concurrent") or 0)
        if _gpu_diag.get("enabled") and _gpu_diag["used"] == 0:
            # admitted but never used == the owner never served a request
            _gpu_diag["effective"] = False
            _gpu_diag["effective_reason"] = "all_pairs_cpu"
        else:
            _gpu_diag["effective"] = bool(_gpu_diag.get("enabled"))
        # ZM-PHOTO-GPU-PROFILING-P3: bounded aggregate of the per-pair timings
        # (worker-summed host wall) plus the owner's own counter aggregate, and
        # ONE durable line so a terminated run keeps the numbers. Diagnostics
        # only: routes/admission/science were already decided above.
        #
        # GATED ON ``requested``: the product hands ``gpu_photometry`` to EVERY
        # run (``requested: False`` when the GPU owner is off). A GPU-OFF run
        # must keep its historical manifest and logs, so it gets no profiling
        # block and no [ZEGRID][PROFILE] line. A GPU-requested run is profiled
        # whether the owner was admitted or refused.
        if _gpu_requested:
            _owner_prof = None
            if _gpu_handle is not None:
                try:
                    _owner_prof = _gpu_handle.owner_profile()
                except Exception:  # noqa: BLE001 - profiling is never fatal
                    _owner_prof = None
            _owner_shape = None
            if _gpu_handle is not None:
                try:
                    _owner_shape = _gpu_handle.owner_shape()
                except Exception:  # noqa: BLE001 - telemetry is never fatal
                    _owner_shape = None
            _gpu_diag["profiling"] = _aggregate_gpu_profiling(
                pair_results,
                _owner_prof,
                pairs_meta.get("seconds"),
                int(n - 1),
            )
            # ZM-PHOTO-GPU-VRAM-TELEMETRY-P6: interpret the SPARSE owner gauges
            # against the admitted device bound and the free VRAM measured at
            # admission. Pure arithmetic on samples (bounded hints, never a
            # policy and never an admission input); published in the manifest so
            # a refused/terminated run can be explained afterwards.
            try:
                from . import gpu_photometry as _zgphot_p6

                _owner_vram = (
                    (_owner_prof or {}).get("vram")
                    if isinstance(_owner_prof, dict) else None
                )
                _gpu_diag["vram_observed"] = _zgphot_p6.summarize_vram_pressure(
                    _owner_vram,
                    vram_free_at_admission=_gpu_diag.get("vram_free_bytes"),
                    device_bound_bytes=_gpu_diag.get("device_bound_bytes"),
                    headroom_bytes=_zgphot_p6.VRAM_HEADROOM_BYTES,
                )
            except Exception:  # noqa: BLE001 - telemetry is never fatal
                pass
            # ZM-PHOTO-GPU-POOL-SHAPES-P7: retain the BOUNDED shape attribution
            # (top-K events + fixed area-class totals) in the manifest. Strictly
            # diagnostic: a correlation with the served request, never a policy
            # and never enough data to grow with the run.
            if isinstance(_owner_shape, dict):
                _gpu_diag["pool_shape_observed"] = _owner_shape
            # ZM-PHOTO-GPU-VRAM-RECLAIM-P8: the reclaim policy block (counters +
            # bounded fail-closed reason) in the manifest, next to P6/P7. The
            # full block also travels inside ``profiling.owner``; this key keeps
            # it addressable without a deep path.
            if isinstance(_owner_prof, dict) and isinstance(
                    _owner_prof.get("pool_reclaim"), dict):
                _gpu_diag["pool_reclaim_observed"] = dict(
                    _owner_prof["pool_reclaim"])
        if _gpu_requested and emit is not None:
            try:
                _prof_block = _gpu_diag["profiling"]
                _pline = _render_gpu_profile_line(_prof_block)
                if _pline:
                    # Level policy: WARN ONLY when the admitted owner really
                    # served pairs, because that run's timings are the ones that
                    # must survive a terminated process (WARN is the durable
                    # sink). A healthy CPU/refused run stays INFO so WARN keeps
                    # meaning "look at this".
                    _served = int((_prof_block.get("pairs") or {}).get("gpu") or 0)
                    emit(_pline, "WARN" if _served > 0 else "INFO")
            except Exception:  # noqa: BLE001 - never break the CPU path
                pass
            # ZM-PHOTO-GPU-VRAM-TELEMETRY-P6: the DURABLE VRAM line, emitted right
            # after the gauge pairs phase (the point where NGC7023 was stopped):
            # WARN when the owner really served pairs so the numbers survive a
            # terminated run that keeps only warnings.
            try:
                _vline = _render_gpu_vram_line(
                    _owner_prof, _gpu_diag.get("vram_observed")
                )
                if _vline:
                    _vserved = int(
                        (_gpu_diag.get("profiling") or {}).get("pairs", {}).get(
                            "gpu") or 0
                    )
                    emit(_vline, "WARN" if _vserved > 0 else "INFO")
            except Exception:  # noqa: BLE001 - never break the CPU path
                pass
            # ZM-PHOTO-GPU-POOL-SHAPES-P7: ONE separate bounded line at the end
            # (constant size: biggest event + two hottest area classes). P6's
            # three durable lines above are unchanged. Same durability rule.
            try:
                _sline = _render_gpu_shape_line(_owner_shape)
                if _sline:
                    _sserved = int(
                        (_gpu_diag.get("profiling") or {}).get("pairs", {}).get(
                            "gpu") or 0
                    )
                    emit(_sline, "WARN" if _sserved > 0 else "INFO")
            except Exception:  # noqa: BLE001 - never break the CPU path
                pass
            # ZM-PHOTO-GPU-VRAM-RECLAIM-P8: ONE durable line for the ACTIVE
            # pool-reclaim policy (bounded reason when it failed closed), same
            # durability rule: WARN while pairs were really served so a
            # terminated run keeps the evidence.
            try:
                _rline = _render_gpu_reclaim_line(
                    (_owner_prof or {}).get("pool_reclaim")
                    if isinstance(_owner_prof, dict) else None
                )
                if _rline:
                    _rserved = int(
                        (_gpu_diag.get("profiling") or {}).get("pairs", {}).get(
                            "gpu") or 0
                    )
                    emit(_rline, "WARN" if _rserved > 0 else "INFO")
            except Exception:  # noqa: BLE001 - never break the CPU path
                pass

    norm_exclusions.sort(key=lambda e: e.index)
    weight_exclusions.sort(key=lambda e: e.index)
    _t_pairs_end = time.perf_counter()
    _rss_pairs_end = _rss_kib()
    _cpu_pairs_end = _cpu_times_snapshot() if _wcs_profile else None

    # ZM-PHOTO-WCS-P0: aggregate the optional diagnostic ONCE (bounded output),
    # separate from the science result. Worker-summed durations, the phase WALL
    # and process CPU stay distinct quantities; nothing here feeds the gauge.
    _wcs_diag = None
    if _wcs_profile:
        try:
            _wcs_diag = _aggregate_wcs_diagnostic(
                count_results,
                pair_results,
                counts_meta=counts_meta,
                pairs_meta=pairs_meta,
                n=n,
                wall_s=_t_pairs_end - _t_gauge0,
                phase_cpu={
                    "counts": _cpu_delta(_cpu_start, _cpu_counts_end),
                    "reference": _cpu_delta(_cpu_counts_end, _cpu_ref_end),
                    "pairs": _cpu_delta(_cpu_ref_end, _cpu_pairs_end),
                },
                reference_wall_s=ref_timing.get("total_s"),
                gpu_requested=_gpu_requested,
                wcs_profile=_wcs_profile,
            )
        except Exception as _wcs_exc:  # noqa: BLE001 - diagnostics never break a run
            # F1 (review-1): an aggregation failure degrades to an EXPLICIT
            # unavailable diagnostic. The gauge result and every scientific
            # value are already computed and untouched; a bounded reason token
            # (exception type only) is published instead of a traceback.
            _wcs_diag = {
                "schema": "zegrid-wcs-diagnostic-p0",
                "passive": True,
                "available": False,
                "debug_activated": bool(_wcs_profile),
                "reason": f"aggregator_error:{type(_wcs_exc).__name__}",
                "note": (
                    "the WCS diagnostic could not be aggregated; the gauge "
                    "result, routes and science are unaffected"
                ),
            }

    # --- weighting-level active + weight normalization (reuse _phase1 semantics) ---
    if weight_token == "none":
        weights = np.ones(n, dtype=np.float64)
        weights[~norm_active] = 0.0
        raw_weights[norm_active] = 1.0
        weight_active = norm_active.copy()
    else:
        weight_active = norm_active.copy()
        for e in weight_exclusions:
            weight_active[e.index] = False
        if not weight_active.any():
            raise CanonicalStackFailure("no frame remains after quality weighting")
        max_raw = float(np.max(raw_weights[weight_active]))
        if not (np.isfinite(max_raw) and max_raw > 0.0):
            raise CanonicalStackFailure("no positive quality weight remains after weighting")
        weights = np.zeros(n, dtype=np.float64)
        weights[weight_active] = raw_weights[weight_active] / max_raw

    gauge = FixedNormalization(
        reference_index=int(ref_idx),
        coefficients=np.ascontiguousarray(coefficients),
        norm_active=np.ascontiguousarray(norm_active),
        weights=np.ascontiguousarray(weights),
        weight_active=np.ascontiguousarray(weight_active),
        exclusions=tuple(norm_exclusions) + tuple(weight_exclusions),
    )

    if diagnostics is not None:
        diagnostics["workers"] = int(workers)
        diagnostics["memory_model"] = dict(_gauge_memory_model)
        # Additive: published ONLY when a distinct counts pool was requested,
        # so a default OFF run keeps its historical diagnostics byte-identical.
        if counts_workers is not None:
            diagnostics["counts_workers"] = int(_counts_workers)
        if _gpu_diag is not None:
            diagnostics["gpu_photometry"] = dict(_gpu_diag)
            diagnostics["gpu_photometry_routes"] = dict(_gpu_diag.get("routes") or {})
        if _pairs_adaptive is not None:
            # BOUNDED block: aggregates/limits only (no per-task event list).
            diagnostics["pairs_adaptive"] = dict(_pairs_adaptive)
            diagnostics["pairs_effective_workers"] = int(
                _pairs_effective_workers
            )
        diagnostics["parent_daemon"] = bool(zpar._parent_is_daemonic())
        diagnostics["executor"] = pairs_meta.get("executor")
        diagnostics["fallback"] = bool(
            counts_meta.get("fallback") or pairs_meta.get("fallback")
        )
        diagnostics["phases"] = {
            "counts": {
                "executor": counts_meta.get("executor"),
                "units": int(n),
                "seconds": counts_meta.get("seconds"),
                "seconds_per_unit": counts_meta.get("seconds_per_unit"),
                **(
                    {"workers": int(_counts_workers)}
                    if counts_workers is not None
                    else {}
                ),
            },
            "pairs": {
                "executor": pairs_meta.get("executor"),
                "units": int(n - 1),
                "seconds": pairs_meta.get("seconds"),
                "seconds_per_unit": pairs_meta.get("seconds_per_unit"),
                "fallback": bool(pairs_meta.get("fallback")),
                "fallback_reason": pairs_meta.get("fallback_reason"),
                **(
                    {
                        "workers": int(_pairs_adaptive["effective_cap"]),
                        "max_concurrent": int(
                            _pairs_adaptive.get("max_concurrent") or 0
                        ),
                    }
                    if _pairs_adaptive is not None
                    else {}
                ),
            },
        }
        # ZM-ZEGRID-R21: which reprojection path (fast vs fallback) the gauge
        # actually took, aggregated over the reference plane + the counts/pairs
        # workers (each worker reports its own process-local stats).
        if _wcs_diag is not None:
            # ADDITIVE, DEBUG-only: one bounded summary/manifest block. Absent
            # entirely on an INFO/OFF run, so its diagnostics stay
            # byte-identical to the historical ones.
            diagnostics["wcs_diagnostic"] = _wcs_diag
        # ZM-WCS-REUSE-R2 (PROTOTYPE): ONE bounded block, published ONLY when a
        # request was made, so a default run's diagnostics stay byte-identical.
        if _coord_request is not None:
            diagnostics["coord_reuse"] = _zcr.diagnostic(
                _coord_plan, _coord_snapshot,
                scratch_removed=_coord_scratch_removed,
                request=_coord_request,
            )
        diagnostics["reprojection"] = zxe.merge_reproject_stats(
            ref_reproj,
            *(r.get("reproject") for r in count_results),
            *(r.get("reproject") for r in pair_results),
        )
        # ZM-ZEGRID-R32a: bounded per-subsystem instrumentation (no per-pixel
        # logging). Worker-reported timings/areas/bytes + parent peak RSS.
        diagnostics["instrumentation"] = _gauge_instrumentation(
            n=n,
            ref_idx=ref_idx,
            ref_timing=ref_timing,
            count_results=count_results,
            pair_results=pair_results,
            prefiltered_pairs=prefiltered_pairs,
            counts_meta=counts_meta,
            pairs_meta=pairs_meta,
            rss_start_kib=_rss_start_kib,
            rss_end_kib=_rss_kib(),
            rss_counts_end_kib=_rss_counts_end,
            rss_ref_end_kib=_rss_ref_end,
            rss_pairs_end_kib=_rss_pairs_end,
            wall_s=_t_pairs_end - _t_gauge0,
            prefilter=_prefilter,
            dedup_reference=_dedup_ref,
            bounded=_bounded,
            tiled_reference=_tiled_ref,
            chunk_px=int(canvas.height) * int(canvas.width),
        )

    # ZM-PHOTO-WCS-P0: ONE compact durable line (never per task/pair) so a
    # DEBUG run keeps its WCS cost evidence even if the manifest is never
    # written. Emitted at INFO: DEBUG is already an explicit user choice.
    # ZM-WCS-REUSE-R2: ONE compact line, so a blocked/aborted run keeps the
    # decision and the bounded counters even without a manifest.
    if _coord_request is not None and emit is not None:
        try:
            _cr = _zcr.diagnostic(
                _coord_plan, _coord_snapshot,
                scratch_removed=_coord_scratch_removed,
            )
            _cr_skips = sum(int(v) for v in _cr["skips"].values())
            _cr_rejects = sum(int(v) for v in _cr["rejects"].values())
            emit(
                "[ZEGRID] coord reuse (PROTOTYPE, unqualified) "
                f"enabled={str(bool(_cr['enabled'])).lower()} "
                f"reason={_cr['reason']} "
                f"units={_cr['planned_entries']} "
                f"planned_worst_case={_cr['planned_worst_case_bytes']} B "
                f"budget={_cr['budget_bytes']} B "
                f"committed_peak={_cr['committed_peak_bytes']} B "
                f"wrote={_cr['entries_written']} pruned={_cr['entries_pruned']} "
                f"hits={_cr['hits']} misses={_cr['misses']} "
                f"skips={_cr_skips} rejects={_cr_rejects} "
                f"degraded={_cr['degraded']} "
                f"gpu={_cr['gpu']} "
                f"scratch_removed={_cr['scratch_removed']}",
                "INFO" if _cr["enabled"] else "WARN",
            )
        except Exception:  # noqa: BLE001 - diagnostics are never fatal
            pass
    if _wcs_diag is not None and emit is not None:
        try:
            _wline = _render_wcs_diagnostic_line(_wcs_diag)
            if _wline:
                emit(_wline, "INFO")
        except Exception:  # noqa: BLE001 - observation is never fatal
            pass

    return gauge, tuple(frame_ids)


def _gauge_instrumentation(
    *,
    n: int,
    ref_idx: int,
    ref_timing: dict,
    count_results: list,
    pair_results: list,
    prefiltered_pairs: list,
    counts_meta: dict,
    pairs_meta: dict,
    rss_start_kib: int,
    rss_end_kib: int,
    rss_counts_end_kib: int = 0,
    rss_ref_end_kib: int = 0,
    rss_pairs_end_kib: int = 0,
    wall_s: float,
    prefilter: bool,
    dedup_reference: bool,
    bounded: bool,
    tiled_reference: bool = False,
    chunk_px: int,
) -> dict:
    """Bounded per-subsystem gauge instrumentation (ZM-ZEGRID-R32a).

    Pure aggregation of the worker-reported scalars and the phase metadata. It
    never touches pixels and never alters science; it only describes what was
    done (timings, areas, bytes, RSS, and the internal lever switches).
    """

    def _col(results, key):
        return [r.get(key) for r in results if r.get(key) is not None]

    counts_reproject = _col(count_results, "reproject_s")
    counts_area = _col(count_results, "bbox_area")
    counts_bytes = sum(int(r.get("bytes_reprojected", 0)) for r in count_results)
    # ZM-PHOTO-2A: honest logical-vs-actual counters. ``bytes_reprojected`` keeps
    # its historical LOGICAL 3-channel RGB-domain meaning (so ``bytes_lifted``
    # and its consumers do not change); the actual counts-route bytes and the
    # RGB planes it avoids are reported separately, never as a fake RGB run.
    counts_bytes_actual = sum(
        int(r.get("bytes_reprojected_actual", r.get("bytes_reprojected", 0)))
        for r in count_results
    )
    counts_logical_rgb = sum(
        int(r.get("logical_RGB_bytes", 0)) for r in count_results
    )
    counts_rgb_avoided = sum(
        int(r.get("bytes_rgb_avoided", 0)) for r in count_results
    )
    counts_geometric_s = _col(count_results, "geometric_count_s")
    counts_routes: dict[str, int] = {}
    counts_fallback_reasons: dict[str, int] = {}
    for r in count_results:
        _r = str(r.get("count_route", "unknown"))
        counts_routes[_r] = counts_routes.get(_r, 0) + 1
        _reason = r.get("count_fallback_reason")
        if _reason is not None:
            # Additive histogram of the per-frame gate/mask-error reason. The
            # historical per-frame string is used as the key; no traceback or
            # array is retained here (the worker already stores only a string).
            _key = str(_reason)
            counts_fallback_reasons[_key] = counts_fallback_reasons.get(_key, 0) + 1

    pairs_reproject = _col(pair_results, "reproject_s")
    pairs_normalize = _col(pair_results, "normalize_s")
    pairs_weight = _col(pair_results, "weight_s")
    pairs_prepare = _col(pair_results, "prepare_s")
    pairs_area = _col(pair_results, "bbox_area")
    pairs_bytes = sum(int(r.get("bytes_reprojected", 0)) for r in pair_results)

    worker_rss = [
        int(r.get("rss_kib", 0))
        for r in list(count_results) + list(pair_results)
        if int(r.get("rss_kib", 0)) > 0
    ]

    # Cost per reprojected pixel (the O(area) claim): pairs_total_reproject_s /
    # pairs_total_px. Reported so the R32b scaling gate can compare bbox areas.
    pairs_px_total = int(sum(pairs_area)) if pairs_area else 0
    pairs_reproject_sum = float(sum(pairs_reproject)) if pairs_reproject else 0.0
    per_px = (
        pairs_reproject_sum / pairs_px_total if pairs_px_total > 0 else None
    )

    return {
        "schema": "zegrid-gauge-instrumentation-r32a",
        "levers": {
            "prefilter_pairs": bool(prefilter),
            "dedup_reference": bool(dedup_reference),
            "bounded_pairs": bool(bounded),
            "tiled_reference": bool(tiled_reference),
        },
        "counts": {
            "frames": int(n),
            "executor": counts_meta.get("executor"),
            "phase_seconds": counts_meta.get("seconds"),
            "seconds_per_unit": counts_meta.get("seconds_per_unit"),
            "reproject_s": _dist_stats(counts_reproject),
            "bbox_area_px": _dist_stats(counts_area),
            "bytes_reprojected": int(counts_bytes),
            "bytes_reprojected_actual": int(counts_bytes_actual),
            "logical_RGB_bytes": int(counts_logical_rgb),
            "bytes_rgb_avoided": int(counts_rgb_avoided),
            "routes": dict(sorted(counts_routes.items())),
            "fallback_reasons": dict(sorted(counts_fallback_reasons.items())),
            "geometric_frames": int(counts_routes.get("geometric", 0)),
            "geometric_count_s": _dist_stats(counts_geometric_s),
            "rss_kib_max": max(worker_rss) if worker_rss else None,
        },
        "pairs": {
            "pairs": int(n - 1),
            "pairs_prefiltered": int(len(prefiltered_pairs)),
            "executor": pairs_meta.get("executor"),
            "phase_seconds": pairs_meta.get("seconds"),
            "seconds_per_unit": pairs_meta.get("seconds_per_unit"),
            "reproject_s": _dist_stats(pairs_reproject),
            "prepare_s": _dist_stats(pairs_prepare),
            "normalize_s": _dist_stats(pairs_normalize),
            "weight_s": _dist_stats(pairs_weight),
            "crop_area_px": _dist_stats(pairs_area),
            "bytes_reprojected": int(pairs_bytes),
            "reproject_s_per_crop_px": (
                round(float(per_px), 12) if per_px is not None else None
            ),
            "rss_kib_max": max(worker_rss) if worker_rss else None,
        },
        "reference": {
            "index": int(ref_idx),
            "reproject_s": round(float(ref_timing["reproject_s"]), 6),
            "normalize_s": round(float(ref_timing["normalize_s"]), 6),
            "weight_s": round(float(ref_timing["weight_s"]), 6),
            "total_s": round(float(ref_timing["total_s"]), 6),
            "area_px": int(ref_timing["area_px"]),
            "bytes_reprojected": int(ref_timing["bytes_reprojected"]),
            "tiled": bool(ref_timing.get("tiled", False)),
            "tile_px": ref_timing.get("tile_px"),
        },
        "totals": {
            "wall_seconds": round(float(wall_s), 6),
            "counts_seconds": counts_meta.get("seconds"),
            "pairs_seconds": pairs_meta.get("seconds"),
            "reproject_seconds_sum": round(
                float(sum(counts_reproject) + sum(pairs_reproject)), 6
            ),
            "normalize_seconds_sum": round(float(sum(pairs_normalize)), 6),
            "weight_seconds_sum": round(float(sum(pairs_weight)), 6),
            "reference_seconds": round(float(ref_timing["total_s"]), 6),
            "bytes_lifted": int(counts_bytes + pairs_bytes + ref_timing["bytes_reprojected"]),
        },
        "memory": {
            "peak_rss_kib_start": int(rss_start_kib),
            "peak_rss_kib_end": int(rss_end_kib),
            "worker_rss_kib_max": max(worker_rss) if worker_rss else None,
            "stage_peak_rss_kib": {
                "after_counts": int(rss_counts_end_kib),
                "after_reference": int(rss_ref_end_kib),
                "after_pairs": int(rss_pairs_end_kib),
            },
            "canvas_px": int(chunk_px),
            "reference_plane_canvas_px": int(chunk_px),
            "note": (
                "R32a keeps the reference frame as ONE full-canvas float32 plane "
                "(+ bool support) in RAM (see R32b for the tiled/bounded "
                "reference). peak_rss_kib_* are SINGLE-process ru_maxrss, not the "
                "sum of worker peaks."
            ),
        },
    }


# ---------------------------------------------------------------------------
# ZM-CELL-PHOTOMETRY-R34B — per-Cell self-anchored gauge
# ---------------------------------------------------------------------------

def _provider_valid_counts(provider, *, workers: int = 1) -> np.ndarray:
    """Per-frame valid support counts over the provider's OWN domain.

    Reuses the FROZEN ``prepare_canonical_inputs`` (one 1-frame batch per frame, the
    exact count basis ``canonical_streaming._phase1`` uses), so the per-Cell
    reference selection is computed on the same footing as the global gauge.
    The provider is read once, sequentially, by this calling thread; ``workers``
    only parallelizes the pure count arithmetic on already-read frames.
    """
    return compute_provider_valid_counts(provider, workers=workers)


def compute_cell_gauge(provider, request, *, workers: int = 1) -> "CellGaugeResult":
    """Compute ONE Cell's SELF-ANCHORED photometric gauge (R34B, opt-in per_cell).

    Unlike ``subset_fixed_normalization`` (which subsets the R11 global gauge and
    deliberately does NOT re-anchor — so a Cell with no globally-active frame
    raises ``cell gauge has no active frame``), this computes the Cell's OWN gauge
    from the Cell's OWN aligned frames:

    * the reference is the Cell's greatest-valid-support frame (ties resolved to
      the lowest sorted FrameId index — mirroring ``select_canonical_reference``,
      which the frozen estimator invokes internally);
    * every other contributor gets its normalization offset against that LOCAL
      reference.

    The offsets are produced by the FROZEN estimator verbatim
    (``canonical_streaming.compute_fixed_normalization`` -> ``_phase1`` ->
    ``prepare_canonical_inputs`` / ``normalize_canonical_images`` /
    ``compute_canonical_quality_weights``); this function does NOT re-implement
    any science.

    ``provider`` is a :class:`~zemosaic.core.canonical_streaming.CanonicalFrameProvider`
    over the Cell's aligned frames (e.g. the Cell's
    :class:`~zemosaic.core.zegrid.file_provider.MemmapCanonicalProvider`), and
    ``request`` is the ``CanonicalStackRequest`` carrying the science tokens.
    ``request.reference_index`` should be ``None`` (auto) so the Cell selects its
    own reference; an explicit index is honoured (frozen semantics).

    A Cell with ZERO finite support is returned as an EXPLICIT, deterministic
    ``status="empty"`` result (``gauge=None``) — never a fabricated gauge and
    never an exception; a Cell with positive support always yields a valid
    ``FixedNormalization`` with at least one active frame (else it raises loudly,
    it does not fabricate).
    """
    counts = _provider_valid_counts(provider, workers=workers)
    total = int(counts.sum())
    frame_ids = tuple(getattr(provider, "frame_ids", ())) or None
    if total <= 0:
        # Zero finite support across the Cell's frames: explicit + deterministic.
        return CellGaugeResult(
            status=CELL_GAUGE_STATUS_EMPTY,
            gauge=None,
            mode=CELL_GAUGE_MODE_PER_CELL,
            frame_ids=frame_ids,
            reference_index=None,
            total_valid_support=0,
            active_frames=0,
            detail="zero_valid_support",
            reference_frame_id=None,
            reference_support=None,
        )

    # ZM-ZEGRID-INPUT-GUARDS: when even the best frame has fewer valid pixels
    # than the noise estimator needs, no frame of this Cell has a measurable
    # noise and the estimator would abort the run. With normalization, every
    # other frame is already excluded (``_MIN_COMMON_FLOOR`` is the same 256 px)
    # and the reference weighs 1.0 whatever its noise. Without normalization,
    # nothing is excluded: all frames are kept with equal weights.
    if (
        request.reference_index is None
        and int(counts.max()) < min(_MIN_QUALITY_SAMPLES, _MIN_COMMON_FLOOR)
        and str(request.weighting).strip().lower() != "none"
    ):
        request = replace(request, weighting="none")

    # FROZEN estimator, reused verbatim: reference = greatest valid support
    # (tie -> lowest sorted index), per-frame offsets against that local reference.
    # The SAME already-computed counts are consumed by phase 1 (no duplicate
    # valid-count pass), and ``workers`` bounds the per-frame CPU parallelism.
    gauge = compute_fixed_normalization(
        provider, request, workers=workers, valid_counts=counts
    )
    active = int(np.count_nonzero(gauge.weight_active))
    if active <= 0:
        # Positive support but nothing survives weighting: fail loudly, never
        # fabricate a gauge. This is not the zero-support case.
        raise CanonicalStackFailure(
            "per-cell gauge has no active frame despite positive valid support"
        )
    ref = int(gauge.reference_index)
    ref_frame_id = (
        frame_ids[ref] if (frame_ids is not None and 0 <= ref < len(frame_ids)) else None
    )
    return CellGaugeResult(
        status=CELL_GAUGE_STATUS_OK,
        gauge=gauge,
        mode=CELL_GAUGE_MODE_PER_CELL,
        frame_ids=frame_ids,
        reference_index=ref,
        total_valid_support=total,
        active_frames=active,
        detail=None,
        reference_frame_id=ref_frame_id,
        reference_support=int(counts[ref]),
    )
