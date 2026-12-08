"""PHOTO-1A targeted regression: sky_mean gathers float32 reference pixels.

Locks the narrow reference-gather change in
:func:`zemosaic.core.canonical_stacking.normalize_canonical_images`:

* the canonical sigma-clipped statistics for ``sky_mean`` receive exactly the
  same float64 values as the previous full-reference float64 conversion
  (float32 -> float64 is exact; boolean gather order is identical);
* caller inputs stay unmutated and outputs are owned (no aliasing);
* ``linear_fit`` still sees a full float64 reference and recovers the expected
  affine relation.

No randomness with global seeds, no filesystem writes, no network.
"""

from __future__ import annotations

import numpy as np
import pytest

import zemosaic.core.canonical_stacking as cs

_SIGMA = dict(sigma_lower=3.0, sigma_upper=3.0, maxiters=5)


def _rgb_pair(h=32, w=32, seed=11):
    rng = np.random.default_rng(seed)
    frame0 = (500.0 + rng.normal(0, 4, (h, w, 3))).astype(np.float32)
    frame1 = (540.0 + rng.normal(0, 4, (h, w, 3))).astype(np.float32)
    mask0 = np.zeros((h, w), dtype=bool)
    mask0[:, :24] = True
    mask1 = np.zeros((h, w), dtype=bool)
    mask1[:, 8:] = True  # overlapping common mask, different supports
    return [frame0, frame1], [mask0, mask1]


def _sigma_mean(data):
    from astropy.stats import sigma_clipped_stats

    return float(sigma_clipped_stats(np.asarray(data, dtype=np.float64), **_SIGMA)[0])


def test_sky_mean_coefficients_match_float64_gather_reference():
    images, masks = _rgb_pair()
    batch = cs.prepare_canonical_inputs(images, masks)
    norm = cs.normalize_canonical_images(batch, "sky_mean", reference_index=0)

    common = batch.valid_mask[0] & batch.valid_mask[1]
    assert int(common.sum()) >= 256  # default min_common floor
    for ch in range(3):
        # oracle = previous full float64 reference conversion then gather
        ref64 = batch.images[0].astype(np.float64)
        src64 = batch.images[1].astype(np.float64)
        expected = _sigma_mean(ref64[:, :, ch][common]) - _sigma_mean(
            src64[:, :, ch][common]
        )
        assert norm.coefficients[1, ch, 0] == 1.0
        assert norm.coefficients[1, ch, 1] == expected


def test_float32_gather_equals_float64_gather_bitwise():
    images, masks = _rgb_pair(seed=5)
    batch = cs.prepare_canonical_inputs(images, masks)
    common = batch.valid_mask[0] & batch.valid_mask[1]
    for ch in range(3):
        ref32 = batch.images[0][:, :, ch]
        gathered32 = ref32[common]
        assert gathered32.dtype == np.float32
        old = batch.images[0].astype(np.float64)[:, :, ch][common]
        new = np.asarray(gathered32, dtype=np.float64)
        assert new.dtype == np.float64
        assert np.array_equal(new.view(np.uint64), old.view(np.uint64))
        assert _sigma_mean(gathered32) == _sigma_mean(old)


def test_sky_mean_no_input_mutation_and_owned_outputs():
    images, masks = _rgb_pair(seed=7)
    before = [a.copy() for a in images]
    before_masks = [m.copy() for m in masks]
    batch = cs.prepare_canonical_inputs(images, masks)
    batch_before = batch.images.copy()
    mask_before = batch.valid_mask.copy()

    norm = cs.normalize_canonical_images(batch, "sky_mean", reference_index=0)

    for a, b in zip(images, before):
        assert np.array_equal(a, b)
    for m, b in zip(masks, before_masks):
        assert np.array_equal(m, b)
    assert np.array_equal(batch.images, batch_before, equal_nan=True)
    assert np.array_equal(batch.valid_mask, mask_before)
    assert not np.shares_memory(norm.images, batch.images)
    assert not np.shares_memory(norm.valid_mask, batch.valid_mask)
    assert norm.images.dtype == np.float32 and norm.images.flags["C_CONTIGUOUS"]


def test_linear_fit_still_recovers_affine_relation():
    h, w = 32, 32
    rng = np.random.default_rng(3)
    frame0 = (300.0 + rng.normal(0, 3, (h, w, 3))).astype(np.float32)
    frame1 = (np.float32(0.9) * frame0 + np.float32(20.0)).astype(np.float32)
    masks = [np.ones((h, w), dtype=bool), np.ones((h, w), dtype=bool)]
    batch = cs.prepare_canonical_inputs([frame0, frame1], masks)
    norm = cs.normalize_canonical_images(batch, "linear_fit", reference_index=0)
    assert norm.active_frames.all()
    assert not norm.exclusions
    for ch in range(3):
        a, b = norm.coefficients[1, ch]
        assert a == pytest.approx(1.0 / 0.9, rel=1e-6)
        assert b == pytest.approx(-20.0 / 0.9, rel=1e-5, abs=1e-3)
