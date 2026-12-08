"""PHOTO-1CD targeted regression: normalizer conversion/lifetime + in-place buffer.

Locks the public contracts at risk in the C+D candidate (no implementation replica):

* a float32 overflow in ONE channel invalidates that pixel in ALL channels (NaN,
  ``valid=False``) while other pixels stay valid;
* a late-channel (channel 2) linear-fit failure excludes the whole frame with all
  coefficients NaN and never leaves a partial write or mutates the input batch;
* ``none`` with N=3 and reference index 2 preserves bytes/masks and writes identity
  coefficients for every frame;
* repeated calls on the same batch are deterministic, results are disjoint owned
  buffers, and mutating a returned result cannot touch the batch or another result;
* read-only non-contiguous caller frames are accepted and never mutated.
"""

from __future__ import annotations

import hashlib

import numpy as np

import zemosaic.core.canonical_stacking as cs


def _h(arr) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def _batch(frames, masks):
    return cs.prepare_canonical_inputs(frames, masks)


def test_one_channel_float32_overflow_invalidates_all_channels():
    h = w = 24
    src2 = np.linspace(0.0, 3.0e38, h * w, dtype=np.float64).reshape(h, w).astype(np.float32)
    small = (1000.0 + (np.arange(h * w) % 17).reshape(h, w)).astype(np.float32)
    src = np.stack([small, small.copy(), src2], axis=-1)
    ref = np.empty_like(src)
    ref[..., 0] = 1010.0
    ref[..., 1] = 1010.0
    ref[..., 2] = 3.39e38
    mask = np.ones((h, w), dtype=bool)
    batch = _batch([ref, src], [mask, mask])
    pre = (_h(batch.images), _h(batch.valid_mask))

    res = cs.normalize_canonical_images(batch, "sky_mean", reference_index=0)

    offset = float(res.coefficients[1, 2, 1])
    assert np.isfinite(offset)
    projected = src2.astype(np.float64) + offset
    overflow = projected > np.finfo(np.float32).max
    assert overflow.any() and (~overflow).any(), "expected genuine, non-vacuous overflow"

    out = res.images[1]
    assert np.isnan(out[overflow]).all(), "every channel must be NaN at an overflow pixel"
    assert np.isfinite(out[~overflow]).all(), "non-overflow pixels must stay finite"
    assert np.array_equal(res.valid_mask[1], ~overflow)
    assert np.isnan(out[overflow, 0]).all() and np.isnan(out[overflow, 2]).all()
    assert np.array_equal(np.isnan(out).any(axis=-1), overflow)
    assert pre == (_h(batch.images), _h(batch.valid_mask))


def test_late_channel_degenerate_fit_excludes_frame_without_partial_coefficients():
    h = w = 24
    rng = np.random.default_rng(7)
    src = np.empty((h, w, 3), dtype=np.float32)
    src[..., 0] = 900.0 + rng.normal(0.0, 4.0, (h, w))
    src[..., 1] = 950.0 + rng.normal(0.0, 4.0, (h, w))
    src[..., 2] = 500.0  # constant -> OLS degenerate only on the last channel
    ref = (1.1 * src.astype(np.float64) + 5.0).astype(np.float32)
    ref[..., 2] = 600.0
    mask = np.ones((h, w), dtype=bool)
    batch = _batch([ref, src], [mask, mask])
    pre = _h(batch.images)

    res = cs.normalize_canonical_images(batch, "linear_fit", reference_index=0)

    assert [e.index for e in res.exclusions] == [1]
    assert res.exclusions[0].reason == cs.REASON_DEGENERATE_OLS
    assert not res.active_frames[1]
    assert np.isnan(res.coefficients[1]).all(), "no partial ch0/ch1 coefficients may survive"
    assert np.isnan(res.images[1]).all()
    assert not res.valid_mask[1].any()
    assert _h(batch.images) == pre


def test_none_n3_reference_2_preserves_bytes_masks_and_identity_coefficients():
    rng = np.random.default_rng(13)
    frames = [(1000.0 + 20.0 * k + rng.normal(0, 3, (20, 22, 3))).astype(np.float32) for k in range(3)]
    masks = [np.ones((20, 22), dtype=bool) for _ in range(3)]
    masks[1][:, :4] = False
    batch = _batch(frames, masks)
    pre = (_h(batch.images), _h(batch.valid_mask))

    res = cs.normalize_canonical_images(batch, "none", reference_index=2)

    assert res.reference_index == 2
    assert _h(res.images) == pre[0]
    assert _h(res.valid_mask) == pre[1]
    assert np.array_equal(res.images, batch.images, equal_nan=True)
    assert np.array_equal(res.valid_mask, batch.valid_mask)
    assert bool(res.active_frames.all()) and res.exclusions == ()
    expected = np.zeros((3, 3, 2), dtype=np.float64)
    expected[:, :, 0] = 1.0
    assert np.array_equal(res.coefficients, expected)
    assert not np.shares_memory(res.images, batch.images)


def test_repeated_calls_are_deterministic_and_results_are_isolated():
    rng = np.random.default_rng(3)
    frames = [(1000.0 + 40.0 * k + rng.normal(0, 5, (32, 32, 3))).astype(np.float32) for k in range(2)]
    masks = [np.ones((32, 32), dtype=bool) for _ in range(2)]
    masks[0][:, :5] = False
    batch = _batch(frames, masks)
    pre = (_h(batch.images), _h(batch.valid_mask))

    r1 = cs.normalize_canonical_images(batch, "sky_mean", reference_index=0)
    r2 = cs.normalize_canonical_images(batch, "sky_mean", reference_index=0)

    for name in ("images", "valid_mask", "coefficients", "active_frames"):
        a, b = getattr(r1, name), getattr(r2, name)
        assert _h(a) == _h(b), f"{name} not deterministic"
        assert not np.shares_memory(a, b), f"{name} shared across results"
    assert not np.shares_memory(r1.images, batch.images)
    assert not np.shares_memory(r2.images, batch.images)
    assert not np.shares_memory(r1.valid_mask, batch.valid_mask)
    assert not np.shares_memory(r2.valid_mask, batch.valid_mask)

    before2 = (_h(r2.images), _h(r2.valid_mask), _h(r2.coefficients))
    r1.images[...] = -12345.0
    r1.valid_mask[...] = False
    r1.coefficients[...] = 7.0
    r1.active_frames[...] = True
    assert (_h(r2.images), _h(r2.valid_mask), _h(r2.coefficients)) == before2
    assert pre == (_h(batch.images), _h(batch.valid_mask))
    assert not np.shares_memory(r1.images, batch.images)


def test_readonly_noncontiguous_inputs_supported_and_unmodified():
    h, w = 24, 30
    base0 = np.zeros((h, 2 * w, 3), dtype=np.float32)
    base1 = np.zeros((h, 2 * w, 3), dtype=np.float32)
    base0[:, :w, :] = 1000.0
    base1[:, :w, :] = 1040.0
    view0, view1 = base0[:, :w, :], base1[:, :w, :]
    view0.setflags(write=False)
    view1.setflags(write=False)
    pre = (_h(view0), _h(view1))
    mask = np.ones((h, w), dtype=bool)
    batch = _batch([view0, view1], [mask, mask])
    pre_batch = (_h(batch.images), _h(batch.valid_mask))

    res = cs.normalize_canonical_images(batch, "sky_mean", reference_index=0)

    assert bool(res.active_frames.all()) and res.exclusions == ()
    assert np.isfinite(res.coefficients[1]).all()
    assert pre == (_h(view0), _h(view1))
    assert pre_batch == (_h(batch.images), _h(batch.valid_mask))
