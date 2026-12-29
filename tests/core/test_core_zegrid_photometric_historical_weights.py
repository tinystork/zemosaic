"""zm-550-m3e1 — parity oracle for historical per-frame weights helper.

The oracle is built independently with the canonical 5.4.0 pipeline
(``prepare_canonical_inputs`` -> ``normalize_canonical_images(...,"sky_mean",
reference_index=0)`` -> ``compute_canonical_quality_weights(..., "noise_variance")``)
on real synthetic DEV pairs/multi-pose sets. The helper receives only source
images, initial validity masks and historical per-channel offsets from the
oracle coefficients. Comparisons are exact float64, not tolerances.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zemosaic.core import canonical_stacking as cs
from zemosaic.core.canonical_stacking import (
    CanonicalNormalizationResult,
    CanonicalStackFailure,
    CanonicalStackValidationError,
    compute_canonical_quality_weights,
    normalize_canonical_images,
    prepare_canonical_inputs,
)
from zemosaic.core.zegrid import photometric_historical_weights as hw


def _oracle(images, masks):
    batch = prepare_canonical_inputs(images, masks)
    normalization = normalize_canonical_images(
        batch, "sky_mean", reference_index=0
    )
    weights = compute_canonical_quality_weights(
        normalization, "noise_variance"
    )
    return normalization, weights


def _assert_helpers_match_oracle(normalization, weights, images, masks):
    n = len(images)
    active = np.zeros(n, dtype=bool)
    raw = np.full(n, np.nan, dtype=np.float64)
    for index in range(n):
        offsets = normalization.coefficients[index, :, 1]
        result = hw.measure_frame_noise_weight(
            images[index], masks[index], offsets
        )
        assert result.reason is None
        assert isinstance(result.noise_sigma, float)
        assert isinstance(result.raw_weight, float)
        # Exact float64 identity, no tolerance.
        assert result.noise_sigma == float(weights.noise_sigma[index])
        assert result.raw_weight == float(weights.raw_weights[index])
        active[index] = True
        raw[index] = result.raw_weight
    assert np.array_equal(active, weights.active_frames)
    normalized = hw.normalize_active_weights(raw, active)
    assert normalized.dtype == np.float64
    assert normalized.shape == (n,)
    assert np.array_equal(normalized, weights.weights)
    return raw


def _pair_with_offsets(seed=11):
    rng = np.random.default_rng(seed)
    h, w = 24, 32
    frame0 = (100.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    frame1 = (120.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    frame1[:, :, 0] += np.float32(3.3)
    frame1[:, :, 1] -= np.float32(2.1)
    frame1[:, :, 2] += np.float32(0.7)
    mask0 = np.ones((h, w), dtype=bool)
    mask0[:2, :2] = False
    mask1 = np.ones((h, w), dtype=bool)
    mask1[-3:, :4] = False
    return [frame0, frame1], [mask0, mask1]


def test_oracle_parity_real_pair_with_nontrivial_rgb_offsets():
    images, masks = _pair_with_offsets()
    normalization, weights = _oracle(images, masks)
    assert normalization.reference_index == 0
    assert normalization.active_frames.tolist() == [True, True]
    offsets = normalization.coefficients[1, :, 1]
    assert len(set(offsets.tolist())) > 1
    assert np.all(np.abs(offsets) > 1e-6)
    raw = _assert_helpers_match_oracle(
        normalization, weights, images, masks
    )
    assert raw[0] != raw[1]


def test_oracle_parity_multiple_poses_heterogeneous_weights_and_channels():
    rng = np.random.default_rng(101)
    h, w = 24, 48
    shifts = [
        (0.0, 0.0, 0.0),
        (4.5, -2.7, 1.3),
        (-3.1, 5.2, -0.9),
    ]
    base_means = (100.0, 92.0, 108.0)
    noise_scales = (0.6, 1.4, 2.2)
    images = []
    masks = []
    for index in range(3):
        channel_noise = noise_scales[index] * np.array([1.0, 1.3, 0.7])
        noise = rng.normal(size=(h, w, 3)) * channel_noise
        frame = (
            base_means[index]
            + noise
            + np.asarray(shifts[index], dtype=np.float64)
        ).astype(np.float32)
        images.append(frame)
        mask = np.ones((h, w), dtype=bool)
        if index == 1:
            mask[:2, :3] = False
        if index == 2:
            mask[:, -2:] = False
        masks.append(mask)

    normalization, weights = _oracle(images, masks)
    assert normalization.reference_index == 0
    raw = _assert_helpers_match_oracle(
        normalization, weights, images, masks
    )
    assert len(set(raw.tolist())) == 3
    assert np.all(np.diff(raw) != 0.0)
    assert np.max(weights.weights) == 1.0
    assert np.all(weights.weights > 0.0)


def test_asymmetric_validity_uses_noise_outside_intersection():
    rng = np.random.default_rng(202)
    h, w = 24, 40
    frame0 = (100.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    frame1 = (95.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    frame1[:, :, 0] += np.float32(3.0)
    frame1[:, :, 1] -= np.float32(2.0)
    frame1[:, :, 2] += np.float32(1.0)
    # Noise confined to each pose-exclusive region, outside the intersection.
    frame0[:, :12, :] += rng.normal(0.0, 8.0, (h, 12, 3)).astype(np.float32)
    frame1[:, 24:36, :] += rng.normal(0.0, 20.0, (h, 12, 3)).astype(np.float32)
    mask0 = np.zeros((h, w), dtype=bool)
    mask0[:, :24] = True
    mask1 = np.zeros((h, w), dtype=bool)
    mask1[:, 12:] = True
    intersection = mask0 & mask1
    assert intersection.sum() >= 256

    images = [frame0, frame1]
    masks = [mask0, mask1]
    normalization, weights = _oracle(images, masks)
    _assert_helpers_match_oracle(normalization, weights, images, masks)

    offsets1 = normalization.coefficients[1, :, 1]
    full = hw.measure_frame_noise_weight(frame1, mask1, offsets1)
    intersection_only = hw.measure_frame_noise_weight(
        frame1, intersection, offsets1
    )
    assert full.reason is None
    assert intersection_only.reason is None
    assert full.noise_sigma != intersection_only.noise_sigma
    assert full.noise_sigma == float(weights.noise_sigma[1])


def test_float32_rounding_after_correction_is_discriminating():
    rng = np.random.default_rng(23)
    h, w = 24, 32
    base = (
        0.15
        + np.linspace(0.0, 0.05, h * w * 3).reshape(h, w, 3)
        + rng.normal(0.0, 2e-4, (h, w, 3))
    ).astype(np.float32)
    channel_offsets = np.array(
        [0.123456789, -0.0987654321, 0.0512345678], dtype=np.float64
    )
    frame0 = base
    frame1 = (base.astype(np.float64) + channel_offsets).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    images = [frame0, frame1]
    masks = [mask, mask]

    normalization, weights = _oracle(images, masks)
    offset1 = normalization.coefficients[1, :, 1]
    result = hw.measure_frame_noise_weight(frame1, mask, offset1)
    assert result.reason is None
    assert result.noise_sigma == float(weights.noise_sigma[1])
    assert result.raw_weight == float(weights.raw_weights[1])

    # Independent canonical estimator run on an unrounded float64 correction.
    frame64 = frame1.astype(np.float64)
    for channel in range(3):
        frame64[:, :, channel] = (
            1.0 * frame1[:, :, channel].astype(np.float64) + offset1[channel]
        )
    coefficients = np.zeros((1, 3, 2), dtype=np.float64)
    coefficients[:, :, 0] = 1.0
    unrounded = CanonicalNormalizationResult(
        images=frame64[np.newaxis, :, :, :],
        valid_mask=mask[np.newaxis, :, :],
        active_frames=np.array([True], dtype=bool),
        reference_index=0,
        requested_method="none",
        effective_method="none",
        coefficients=coefficients,
        exclusions=(),
        original_mono=False,
        n_frames=1,
        height=h,
        width=w,
        channels=3,
        original_ndim=3,
        original_shape=(h, w, 3),
    )
    unrounded_weights = compute_canonical_quality_weights(
        unrounded, "noise_variance"
    )
    assert result.noise_sigma != float(unrounded_weights.noise_sigma[0])
    assert result.raw_weight != float(unrounded_weights.raw_weights[0])


def test_nonfinite_source_pixels_excluded_like_oracle():
    rng = np.random.default_rng(303)
    h, w = 24, 32
    frame0 = (100.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    frame1 = (90.0 + rng.normal(0.0, 1.5, (h, w, 3))).astype(np.float32)
    frame1[0:2, :, :] = np.nan
    frame1[2:4, :, 1] = np.inf
    frame1[5, 7, 2] = -np.inf
    mask = np.ones((h, w), dtype=bool)
    images = [frame0, frame1]
    masks = [mask, mask]
    normalization, weights = _oracle(images, masks)
    assert normalization.active_frames.tolist() == [True, True]
    assert normalization.valid_mask[1].sum() < (h * w)
    _assert_helpers_match_oracle(normalization, weights, images, masks)


def test_post_correction_float32_overflow_excluded_like_oracle():
    rng = np.random.default_rng(7)
    h, w = 24, 32
    reference = (
        3.0e38 + rng.normal(0.0, 1e36, (h, w, 3))
    ).astype(np.float32)
    source = rng.normal(0.0, 2e37, (h, w, 3)).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    images = [reference, source]
    masks = [mask, mask]
    batch = prepare_canonical_inputs(images, masks)
    normalization = normalize_canonical_images(
        batch, "sky_mean", reference_index=0
    )
    weights = compute_canonical_quality_weights(
        normalization, "noise_variance"
    )
    assert normalization.active_frames.tolist() == [True, True]
    # Overflowed pixels were finite before correction and became non-finite.
    assert normalization.valid_mask[1].sum() < int(batch.valid_mask[1].sum())
    _assert_helpers_match_oracle(normalization, weights, images, masks)


def test_channel_offsets_are_applied_per_channel():
    rng = np.random.default_rng(404)
    h, w = 24, 32
    frame = (10.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    result_a = hw.measure_frame_noise_weight(
        frame, mask, (0.25, -1.75, 3.5)
    )
    result_b = hw.measure_frame_noise_weight(
        frame, mask, (3.5, -1.75, 0.25)
    )
    assert result_a.reason is None
    assert result_b.reason is None
    assert result_a.noise_sigma != result_b.noise_sigma
    assert result_a.raw_weight != result_b.raw_weight


def test_empty_or_too_small_support_fails_explicitly_never_weight_one():
    rng = np.random.default_rng(505)
    h, w = 16, 16
    frame = (50.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    empty = np.zeros((h, w), dtype=bool)
    result_empty = hw.measure_frame_noise_weight(frame, empty, (0.0, 0.0, 0.0))
    assert result_empty.reason == cs.REASON_INSUFFICIENT_QUALITY_SAMPLES
    assert result_empty.reason
    assert math.isnan(result_empty.noise_sigma)
    assert math.isnan(result_empty.raw_weight)

    too_small = empty.copy()
    too_small.ravel()[:255] = True
    result_small = hw.measure_frame_noise_weight(
        frame, too_small, (0.0, 0.0, 0.0)
    )
    assert result_small.reason == cs.REASON_INSUFFICIENT_QUALITY_SAMPLES
    assert math.isnan(result_small.noise_sigma)
    assert math.isnan(result_small.raw_weight)

    all_nonfinite = frame.copy()
    all_nonfinite[...] = np.nan
    result_nonfinite = hw.measure_frame_noise_weight(
        all_nonfinite, np.ones((h, w), dtype=bool), (0.0, 0.0, 0.0)
    )
    assert result_nonfinite.reason == cs.REASON_INSUFFICIENT_QUALITY_SAMPLES
    assert math.isnan(result_nonfinite.noise_sigma)
    assert math.isnan(result_nonfinite.raw_weight)


def test_constant_frame_reports_canonical_noise_failure():
    frame = np.full((24, 32, 3), 5.0, dtype=np.float32)
    mask = np.ones((24, 32), dtype=bool)
    result = hw.measure_frame_noise_weight(frame, mask, (0.0, 0.0, 0.0))
    assert result.reason == cs.REASON_NOISE_SIGMA_FAILED
    assert math.isnan(result.noise_sigma)
    assert math.isnan(result.raw_weight)
    assert result.raw_weight != 1.0


@pytest.mark.parametrize(
    "data, valid, offsets",
    [
        (np.ones((8, 8, 3), dtype=np.int32), np.ones((8, 8), dtype=bool), np.zeros(3)),
        (np.ones((8, 8), dtype=np.float32), np.ones((8, 8), dtype=bool), np.zeros(3)),
        (np.ones((8, 8, 1), dtype=np.float32), np.ones((8, 8), dtype=bool), np.zeros(3)),
        (np.ones((8, 8, 4), dtype=np.float32), np.ones((8, 8), dtype=bool), np.zeros(3)),
        (np.ones((0, 8, 3), dtype=np.float32), np.ones((0, 8), dtype=bool), np.zeros(3)),
        (np.ones((8, 8, 3), dtype=np.complex64), np.ones((8, 8), dtype=bool), np.zeros(3)),
        ([[1.0]], np.ones((8, 8), dtype=bool), np.zeros(3)),
        (np.ones((8, 8, 3), dtype=np.float32), [[True]], np.zeros(3)),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=np.int8), np.zeros(3)),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8, 1), dtype=bool), np.zeros(3)),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 7), dtype=bool), np.zeros(3)),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.zeros(2)),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.zeros(4)),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.zeros((1, 3))),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.array([0.0, np.nan, 0.0])),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.array([0.0, np.inf, 0.0])),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.array([True, False, True])),
        (np.ones((8, 8, 3), dtype=np.float32), np.ones((8, 8), dtype=bool), np.array([1.0, 2.0, 3.0], dtype=np.complex128)),
    ],
)
def test_measure_invalid_contract_rejected(data, valid, offsets):
    with pytest.raises(CanonicalStackValidationError):
        hw.measure_frame_noise_weight(data, valid, offsets)


def test_measure_does_not_mutate_readonly_noncontiguous_inputs():
    rng = np.random.default_rng(606)
    big = (20.0 + rng.normal(0.0, 1.0, (48, 64, 3))).astype(np.float32)
    data = big[::2, ::2, :]
    assert data.shape == (24, 32, 3)
    assert not data.flags.c_contiguous
    data.setflags(write=False)
    big_mask = np.ones((48, 64), dtype=bool)
    big_mask[1::2, :] = False
    big_mask[:, 1::2] = False
    mask = big_mask[::2, ::2]
    assert mask.shape == (24, 32)
    assert not mask.flags.c_contiguous
    mask.setflags(write=False)
    off_big = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    offsets = off_big[::2]
    assert not offsets.flags.c_contiguous
    offsets.setflags(write=False)

    data_before = data.copy()
    mask_before = mask.copy()
    offsets_before = offsets.copy()
    result = hw.measure_frame_noise_weight(data, mask, offsets)
    assert result.reason is None
    assert np.array_equal(data, data_before)
    assert np.array_equal(mask, mask_before)
    assert np.array_equal(offsets, offsets_before)
    assert data.flags.writeable is False
    assert mask.flags.writeable is False
    assert offsets.flags.writeable is False
    assert isinstance(result.noise_sigma, float)
    assert isinstance(result.raw_weight, float)


def test_measure_uses_canonical_estimator_on_valid_singleton(monkeypatch):
    rng = np.random.default_rng(707)
    h, w = 24, 32
    frame = (60.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    offsets = (0.25, -0.5, 1.25)
    captured = {}
    real = hw.compute_canonical_quality_weights

    def spy(normalization, method):
        captured["normalization"] = normalization
        captured["method"] = method
        return real(normalization, method)

    monkeypatch.setattr(hw, "compute_canonical_quality_weights", spy)
    result = hw.measure_frame_noise_weight(frame, mask, offsets)
    assert result.reason is None
    assert captured["method"] == "noise_variance"
    normalization = captured["normalization"]
    assert isinstance(normalization, CanonicalNormalizationResult)
    assert normalization.n_frames == 1
    assert normalization.reference_index == 0
    assert normalization.requested_method == "none"
    assert normalization.effective_method == "none"
    assert normalization.active_frames.tolist() == [True]
    assert normalization.exclusions == ()
    assert normalization.original_mono is False
    assert normalization.height == h
    assert normalization.width == w
    assert normalization.channels == 3
    assert normalization.original_ndim == 3
    assert normalization.original_shape == (h, w, 3)
    assert normalization.images.dtype == np.float32
    assert normalization.images.shape == (1, h, w, 3)
    assert normalization.valid_mask.dtype == np.bool_
    assert normalization.valid_mask.shape == (1, h, w)
    assert normalization.coefficients.shape == (1, 3, 2)
    assert np.all(normalization.coefficients[:, :, 0] == 1.0)
    assert np.all(normalization.coefficients[:, :, 1] == 0.0)
    valid0 = normalization.valid_mask[0]
    image0 = normalization.images[0]
    assert np.all(np.isnan(image0[~valid0]))
    assert np.all(np.isfinite(image0[valid0]))


@pytest.mark.parametrize(
    "exception",
    [
        RuntimeError("unexpected"),
        MemoryError("oom"),
        CanonicalStackValidationError("validation"),
    ],
)
def test_unexpected_errors_propagate(monkeypatch, exception):
    frame = np.ones((24, 32, 3), dtype=np.float32) * np.arange(
        24 * 32 * 3, dtype=np.float32
    ).reshape(24, 32, 3) % 7.0
    frame = frame + 10.0
    mask = np.ones((24, 32), dtype=bool)

    def raiser(normalization, method):
        raise exception

    monkeypatch.setattr(hw, "compute_canonical_quality_weights", raiser)
    with pytest.raises(type(exception)):
        hw.measure_frame_noise_weight(frame, mask, (0.0, 0.0, 0.0))


def test_normalize_active_weights_heterogeneous_and_inactive_exact_zero():
    raw = np.array([np.nan, 1e308, np.inf, 2.0, 8.0], dtype=np.float64)
    active = np.array([False, False, False, True, True], dtype=bool)
    weights = hw.normalize_active_weights(raw, active)
    assert weights.dtype == np.float64
    assert weights.shape == (5,)
    assert np.array_equal(weights, np.array([0.0, 0.0, 0.0, 0.25, 1.0]))
    assert np.all(weights[~active] == 0.0)

    raw2 = np.array([10.0, 2.0, 1.0], dtype=np.float64)
    active2 = np.array([False, True, True], dtype=bool)
    weights2 = hw.normalize_active_weights(raw2, active2)
    assert np.array_equal(weights2, np.array([0.0, 1.0, 0.5]))


@pytest.mark.parametrize(
    "raw, active",
    [
        (np.array([], dtype=np.float64), np.array([], dtype=bool)),
        (np.array([1.0, 2.0]), np.array([False, False], dtype=bool)),
        (np.array([np.nan, 5.0]), np.array([True, True], dtype=bool)),
        (np.array([np.inf, 5.0]), np.array([True, True], dtype=bool)),
        (np.array([0.0, 5.0]), np.array([True, True], dtype=bool)),
        (np.array([-1.0, 5.0]), np.array([True, True], dtype=bool)),
    ],
)
def test_normalize_active_weights_refuses_no_active_or_invalid_active(raw, active):
    with pytest.raises(CanonicalStackFailure):
        hw.normalize_active_weights(raw, active)


@pytest.mark.parametrize(
    "raw, active",
    [
        (np.ones((2, 2)), np.ones(4, dtype=bool)),
        (np.ones(4, dtype=np.complex128), np.ones(4, dtype=bool)),
        (np.ones(4, dtype=bool), np.ones(4, dtype=bool)),
        (np.array([1.0, 2.0]), [True, False]),
        (np.array([1.0, 2.0]), np.array([1, 0])),
        (np.array([1.0, 2.0]), np.array([1.0, 0.0])),
        (np.array([1.0, 2.0]), np.array([[True, False]])),
        (np.array([1.0, 2.0]), np.array([True, False, True], dtype=bool)),
    ],
)
def test_normalize_active_weights_invalid_contract(raw, active):
    with pytest.raises(CanonicalStackValidationError):
        hw.normalize_active_weights(raw, active)


def test_normalize_active_weights_does_not_mutate_or_alias_readonly_inputs():
    raw_big = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    active_big = np.array(
        [True, False, True, False, False, False], dtype=bool
    )
    raw = raw_big[::2]
    active = active_big[::2]
    assert not raw.flags.c_contiguous
    assert not active.flags.c_contiguous
    raw.setflags(write=False)
    active.setflags(write=False)
    raw_before = raw.copy()
    active_before = active.copy()
    weights = hw.normalize_active_weights(raw, active)
    assert np.array_equal(weights, np.array([1.0 / 3.0, 1.0, 0.0]))
    assert np.array_equal(raw, raw_before)
    assert np.array_equal(active, active_before)
    assert raw.flags.writeable is False
    assert active.flags.writeable is False
    assert not np.shares_memory(weights, raw)
