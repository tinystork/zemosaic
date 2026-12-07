"""ZM-GAUGE-AUTO-COVERAGE-P1 — run-level AUTO gauge decision.

The ``auto`` verdict must be a scientific decision about the GLOBAL gauge's
exclusion metadata ONLY. It must never depend on the execution partition
(cells / patch membership / halo / RAM). These checks use real canonical
normalisation and the real selector; no production maths is re-implemented here.
"""

from __future__ import annotations

import numpy as np
import pytest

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
    FrameExclusion,
    normalize_canonical_images,
    prepare_canonical_inputs,
)
from zemosaic.core.canonical_streaming import FixedNormalization
from zemosaic.core.zegrid import photometric as zphot


class _BoomMembership:
    """Iterable that must never be touched by the scientific selector."""

    def __iter__(self):  # pragma: no cover - failure path only
        raise AssertionError("cell membership was read by the scientific verdict")

    def __len__(self):  # pragma: no cover - failure path only
        raise AssertionError("cell membership was read by the scientific verdict")


def _gauge(n=4, *, exclusions=(), norm_active=None, weight_active=None, ref=0):
    if norm_active is None:
        norm_active = np.ones(n, dtype=bool)
    if weight_active is None:
        weight_active = np.array(norm_active, dtype=bool)
    return FixedNormalization(
        reference_index=int(ref),
        coefficients=np.zeros((n, 1, 2), dtype=np.float64),
        norm_active=np.asarray(norm_active, dtype=bool),
        weights=np.ones(n, dtype=np.float64),
        weight_active=np.asarray(weight_active, dtype=bool),
        exclusions=tuple(exclusions),
        frame_ids=tuple(f"f{i}" for i in range(n)),
    )


def _inactive_at(n, index, *exclusions):
    norm = np.ones(n, dtype=bool)
    norm[index] = False
    return _gauge(n, exclusions=exclusions, norm_active=norm, weight_active=norm)


def _real_linear_fit_relative_failure():
    """Real canonical 32x64 RGB case from the confirmed P1 review.

    A is valid only on the left 32 columns (1024 px). B is valid on the whole
    32x64 frame (2048 px), but is CONSTANT on the common left domain and textured
    only on its unique right half. With A as the global linear_fit reference, B
    is excluded as ``degenerate_ols`` even though B has 1024 unique valid pixels
    and is a valid local reference.
    """
    h, w, c = 32, 64, 3
    rng = np.random.default_rng(20261207)
    valid_a = np.zeros((h, w), dtype=bool)
    valid_a[:, : w // 2] = True
    valid_b = np.ones((h, w), dtype=bool)

    yy, xx = np.mgrid[0:h, 0:w]
    a = np.empty((h, w, c), dtype=np.float32)
    a[...] = 50.0 + (xx + yy)[..., None] * 0.25
    b = np.empty((h, w, c), dtype=np.float32)
    b[...] = 100.0  # constant on BOTH frames' common left domain
    b[:, w // 2 :, :] = 100.0 + rng.normal(0.0, 5.0, (h, w - w // 2, c))

    batch = prepare_canonical_inputs([a, b], [valid_a, valid_b])
    norm = normalize_canonical_images(batch, "linear_fit", reference_index=0)
    reasons = [
        (e.index, e.stage, e.reason)
        for e in norm.exclusions
        if e.index == 1
    ]
    assert (1, STAGE_NORMALIZATION, REASON_DEGENERATE_OLS) in reasons
    gauge = FixedNormalization(
        reference_index=int(norm.reference_index),
        coefficients=np.array(norm.coefficients, dtype=np.float64, copy=True),
        norm_active=np.array(norm.active_frames, dtype=bool, copy=True),
        weights=np.ones(2, dtype=np.float64),
        weight_active=np.array(norm.active_frames, dtype=bool, copy=True),
        exclusions=tuple(norm.exclusions),
        frame_ids=("A", "B"),
    )
    b_unique = int(np.count_nonzero(valid_b & ~valid_a))
    assert int(batch.frame_valid_counts[1]) == 2048
    assert b_unique == 1024
    local = normalize_canonical_images(batch, "linear_fit", reference_index=1)
    assert bool(local.active_frames[1]) is True
    assert not any(e.index == 1 for e in local.exclusions)
    return gauge


def test_no_exclusions_is_global_and_never_reads_membership():
    gauge = _gauge(4)
    effective, info = zphot.select_auto_gauge_mode(
        gauge, list(gauge.frame_ids), _BoomMembership()
    )
    assert effective == "global"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_NO_EXCLUSIONS
    assert info["exclusion_count"] == 0
    assert info["cell_membership_used"] is False
    assert info["innocuity_certificate"] == "not_available_p1"


def test_insufficient_common_forces_per_cell_without_certificate():
    gauge = _inactive_at(
        4,
        2,
        FrameExclusion(index=2, stage=STAGE_NORMALIZATION, reason=REASON_INSUFFICIENT_COMMON),
    )
    effective, info = zphot.select_auto_gauge_mode(
        gauge, list(gauge.frame_ids), _BoomMembership()
    )
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_INSUFFICIENT_COMMON
    assert info["classification"][zphot.EXCLUSION_CATEGORY_POTENTIALLY_USABLE] == 1
    assert info["innocuity_certificate"] == "not_available_p1"


def test_real_linear_fit_reference_dependent_failure_is_not_quality_global():
    """Confirmed review regression: degenerate_ols is reference-dependent."""
    gauge = _real_linear_fit_relative_failure()
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == "per_cell"
    assert info["decision_basis"] == (
        zphot.AUTO_GAUGE_REASON_REFERENCE_DEPENDENT_NORMALIZATION
    )
    assert info["classification"][zphot.EXCLUSION_CATEGORY_POTENTIALLY_USABLE] == 1
    assert info["classification"][zphot.EXCLUSION_CATEGORY_QUALITY_FAILURE] == 0


def test_mixed_insufficient_common_and_degenerate_uses_generic_basis_and_keeps_both():
    gauge = _gauge(
        4,
        exclusions=(
            FrameExclusion(index=1, stage=STAGE_NORMALIZATION, reason=REASON_INSUFFICIENT_COMMON),
            FrameExclusion(index=2, stage=STAGE_NORMALIZATION, reason=REASON_DEGENERATE_OLS),
        ),
        norm_active=np.array([True, False, False, True]),
        weight_active=np.array([True, False, False, True]),
    )
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == "per_cell"
    assert info["decision_basis"] == (
        zphot.AUTO_GAUGE_REASON_REFERENCE_DEPENDENT_NORMALIZATION
    )
    assert zphot.AUTO_GAUGE_REASON_INSUFFICIENT_COMMON in info["reasons"]
    assert info["reason_counts"] == {
        "degenerate_ols": 1,
        "insufficient_common": 1,
    }
    assert info["classification"][zphot.EXCLUSION_CATEGORY_POTENTIALLY_USABLE] == 2


def test_only_zero_valid_support_is_known_invalid_and_quality_is_weighting_only():
    gauge = _gauge(
        5,
        exclusions=(
            FrameExclusion(index=1, stage=STAGE_NORMALIZATION, reason=REASON_ZERO_VALID_SUPPORT),
            FrameExclusion(index=2, stage=STAGE_WEIGHTING, reason=REASON_NOISE_SIGMA_FAILED),
            FrameExclusion(index=3, stage=STAGE_WEIGHTING, reason=REASON_RAW_WEIGHT_FAILED),
        ),
        norm_active=np.array([True, False, True, True, True]),
        weight_active=np.array([True, False, False, False, True]),
    )
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == "global"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_KNOWN_NON_USABLE
    assert info["classification"][zphot.EXCLUSION_CATEGORY_KNOWN_INVALID] == 1
    assert info["classification"][zphot.EXCLUSION_CATEGORY_QUALITY_FAILURE] == 2
    assert info["classification"][zphot.EXCLUSION_CATEGORY_POTENTIALLY_USABLE] == 0


_NORMALIZATION_POTENTIALLY_USABLE = (
    REASON_INSUFFICIENT_COMMON,
    REASON_DEGENERATE_OLS,
    REASON_NONFINITE_FIT,
    REASON_SLOPE_OUT_OF_RANGE,
    REASON_SKY_MEAN_FAILED,
    REASON_NONFINITE_NORMALIZED_OUTPUT,
)
_NORMALIZATION_KNOWN_INVALID = (REASON_ZERO_VALID_SUPPORT,)
_WEIGHTING_QUALITY = (
    REASON_INSUFFICIENT_QUALITY_SAMPLES,
    REASON_NOISE_SIGMA_FAILED,
    REASON_FWHM_INSUFFICIENT_SOURCES,
    REASON_FWHM_MEASUREMENT_FAILED,
    REASON_RAW_WEIGHT_FAILED,
)


@pytest.mark.parametrize(
    "stage,reason,expected_category,expected_verdict",
    [
        *[
            (STAGE_NORMALIZATION, r, zphot.EXCLUSION_CATEGORY_POTENTIALLY_USABLE, "per_cell")
            for r in _NORMALIZATION_POTENTIALLY_USABLE
        ],
        *[
            (STAGE_NORMALIZATION, r, zphot.EXCLUSION_CATEGORY_KNOWN_INVALID, "global")
            for r in _NORMALIZATION_KNOWN_INVALID
        ],
        *[
            (STAGE_WEIGHTING, r, zphot.EXCLUSION_CATEGORY_QUALITY_FAILURE, "global")
            for r in _WEIGHTING_QUALITY
        ],
    ],
)
def test_all_known_stage_reason_pairs(stage, reason, expected_category, expected_verdict):
    if stage == STAGE_NORMALIZATION:
        gauge = _inactive_at(4, 1, FrameExclusion(index=1, stage=stage, reason=reason))
    else:
        norm = np.ones(4, dtype=bool)
        weight = np.ones(4, dtype=bool)
        weight[1] = False
        gauge = _gauge(
            4,
            exclusions=(FrameExclusion(index=1, stage=stage, reason=reason),),
            norm_active=norm,
            weight_active=weight,
        )
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == expected_verdict
    assert info["classification"][expected_category] == 1


@pytest.mark.parametrize(
    "stage,reason",
    [
        *[(STAGE_NORMALIZATION, r) for r in _WEIGHTING_QUALITY],
        *[
            (STAGE_WEIGHTING, r)
            for r in _NORMALIZATION_POTENTIALLY_USABLE + _NORMALIZATION_KNOWN_INVALID
        ],
    ],
)
def test_every_wrong_stage_token_is_inconsistent_per_cell(stage, reason):
    if stage == STAGE_NORMALIZATION:
        gauge = _inactive_at(4, 1, FrameExclusion(index=1, stage=stage, reason=reason))
    else:
        norm = np.ones(4, dtype=bool)
        weight = np.ones(4, dtype=bool)
        weight[1] = False
        gauge = _gauge(
            4,
            exclusions=(FrameExclusion(index=1, stage=stage, reason=reason),),
            norm_active=norm,
            weight_active=weight,
        )
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_METADATA_UNTRUSTWORTHY
    assert info["classification"][zphot.EXCLUSION_CATEGORY_INCONSISTENT] == 1


def test_mixed_insufficient_common_with_bad_quality_forces_per_cell_and_keeps_counts():
    gauge = _gauge(
        5,
        exclusions=(
            FrameExclusion(index=1, stage=STAGE_NORMALIZATION, reason=REASON_INSUFFICIENT_COMMON),
            FrameExclusion(index=2, stage=STAGE_NORMALIZATION, reason=REASON_ZERO_VALID_SUPPORT),
            FrameExclusion(index=3, stage=STAGE_WEIGHTING, reason=REASON_NOISE_SIGMA_FAILED),
        ),
        norm_active=np.array([True, False, False, True, True]),
        weight_active=np.array([True, False, False, False, True]),
    )
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_INSUFFICIENT_COMMON
    assert info["classification"][zphot.EXCLUSION_CATEGORY_KNOWN_INVALID] == 1
    assert info["classification"][zphot.EXCLUSION_CATEGORY_QUALITY_FAILURE] == 1
    assert info["exclusion_count"] == 3


def test_unknown_reason_and_unknown_stage_are_conservative():
    unknown_reason = _inactive_at(
        4,
        1,
        FrameExclusion(index=1, stage=STAGE_NORMALIZATION, reason="not_a_canonical_reason"),
    )
    effective, info = zphot.select_auto_gauge_mode(
        unknown_reason, list(unknown_reason.frame_ids)
    )
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_METADATA_UNTRUSTWORTHY
    assert info["classification"][zphot.EXCLUSION_CATEGORY_UNKNOWN] == 1

    unknown_stage = _inactive_at(
        4,
        1,
        FrameExclusion(index=1, stage="assembly", reason=REASON_INSUFFICIENT_COMMON),
    )
    effective, info = zphot.select_auto_gauge_mode(
        unknown_stage, list(unknown_stage.frame_ids)
    )
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_METADATA_UNTRUSTWORTHY
    assert info["classification"][zphot.EXCLUSION_CATEGORY_UNKNOWN] == 1


def test_missing_and_contradictory_metadata_are_conservative():
    missing = _gauge(
        4,
        norm_active=np.array([True, False, True, True]),
        weight_active=np.array([True, False, True, True]),
    )
    effective, info = zphot.select_auto_gauge_mode(missing, list(missing.frame_ids))
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_METADATA_UNTRUSTWORTHY
    assert info["classification"][zphot.EXCLUSION_CATEGORY_INCONSISTENT] >= 1

    contradictory = _gauge(
        4,
        exclusions=(
            FrameExclusion(index=1, stage=STAGE_NORMALIZATION, reason=REASON_INSUFFICIENT_COMMON),
        ),
        norm_active=np.array([True, True, True, True]),
        weight_active=np.array([True, True, True, True]),
    )
    effective, info = zphot.select_auto_gauge_mode(
        contradictory, list(contradictory.frame_ids)
    )
    assert effective == "per_cell"
    assert info["decision_basis"] == zphot.AUTO_GAUGE_REASON_INSUFFICIENT_COMMON
    assert info["classification"][zphot.EXCLUSION_CATEGORY_INCONSISTENT] >= 1


def test_structural_violation_is_not_double_counted():
    """One invalid record must contribute exactly one inconsistent unit."""
    gauge = _gauge(
        2,
        exclusions=(FrameExclusion(index=99, stage=STAGE_NORMALIZATION,
                                   reason=REASON_INSUFFICIENT_COMMON),),
    )
    effective, info = zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids))
    assert effective == "per_cell"
    assert info["exclusion_count"] == 1
    assert info["structural_violation_count"] == 1
    assert info["classification"][zphot.EXCLUSION_CATEGORY_INCONSISTENT] == 1


def test_partition_never_changes_the_scientific_verdict():
    """P0 counterexamples: 1-cell vs 2-cell / repacked / halo / RAM facts."""
    insufficient = _inactive_at(
        4,
        2,
        FrameExclusion(index=2, stage=STAGE_NORMALIZATION, reason=REASON_INSUFFICIENT_COMMON),
    )
    partitions = [
        ("one_cell", [("c0", ["f0", "f1", "f2", "f3"])]),
        ("two_cells", [("c0", ["f0", "f1"]), ("c1", ["f2", "f3"])]),
        ("shuffled", [("c1", ["f3", "f0"]), ("c0", ["f2", "f1"])]),
        ("halo0", [("c0", ["f0"])]),
        ("halo8", [("c0", ["f0", "f2"])]),
        ("halo128", [("c0", ["f1", "f2"])]),
        ("halo256", [("c0", ["f3"])]),
        ("ram_small", []),
    ]
    verdicts = [
        zphot.select_auto_gauge_mode(insufficient, list(insufficient.frame_ids), part)[0]
        for _name, part in partitions
    ]
    assert verdicts == ["per_cell"] * len(partitions)

    # Empty canonical support at the right bbox: known invalid, never resurrected.
    empty_support = _inactive_at(
        4,
        2,
        FrameExclusion(index=2, stage=STAGE_NORMALIZATION, reason=REASON_ZERO_VALID_SUPPORT),
    )
    verdicts = [
        zphot.select_auto_gauge_mode(empty_support, list(empty_support.frame_ids), part)[0]
        for _name, part in partitions
    ]
    assert verdicts == ["global"] * len(partitions)


def test_selector_does_not_mutate_the_gauge():
    gauge = _inactive_at(
        4,
        2,
        FrameExclusion(index=2, stage=STAGE_NORMALIZATION, reason=REASON_INSUFFICIENT_COMMON),
    )
    coeff_before = gauge.coefficients.copy()
    norm_before = gauge.norm_active.copy()
    weight_before = gauge.weight_active.copy()
    exclusions_before = tuple(gauge.exclusions)
    zphot.select_auto_gauge_mode(gauge, list(gauge.frame_ids), _BoomMembership())
    assert np.array_equal(gauge.coefficients, coeff_before)
    assert np.array_equal(gauge.norm_active, norm_before)
    assert np.array_equal(gauge.weight_active, weight_before)
    assert tuple(gauge.exclusions) == exclusions_before


def test_forced_modes_are_preserved():
    assert zphot.resolve_cell_gauge_mode("global") == "global"
    assert zphot.resolve_cell_gauge_mode("per_cell") == "per_cell"
    assert zphot.resolve_cell_gauge_mode(None) == "auto"
    with pytest.raises(ValueError):
        zphot.resolve_cell_gauge_mode("cell")
