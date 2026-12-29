"""ZM-550-M3 — exact M3e1 parity for the common post-offset weight pass.

The oracle is the canonical 5.4.0 pipeline
(``prepare_canonical_inputs`` -> ``normalize_canonical_images(...,"sky_mean",
reference_index=0)`` -> ``compute_canonical_quality_weights(..., "noise_variance")``),
i.e. the same estimator M3e1 wraps in ``measure_frame_noise_weight``.
Comparisons are exact float64, never tolerances.

This pass performs no science of its own: one read per eligible frame on the
full bbox, exactly one ``measure_frame_noise_weight`` call per read, one
global ``normalize_active_weights`` at the end.
"""

from __future__ import annotations

import weakref

import numpy as np
import pytest

from zemosaic.core import canonical_stacking as cs
from zemosaic.core.canonical_stacking import (
    CanonicalStackFailure,
    CanonicalStackValidationError,
    compute_canonical_quality_weights,
    normalize_canonical_images,
    prepare_canonical_inputs,
)
from zemosaic.core.zegrid import photometric_historical_weights as hw
from zemosaic.core.zegrid import photometric_weight_pass as wp

__all__ = []


def _oracle(images, masks):
    batch = prepare_canonical_inputs(images, masks)
    normalization = normalize_canonical_images(
        batch, "sky_mean", reference_index=0
    )
    weights = compute_canonical_quality_weights(
        normalization, "noise_variance"
    )
    return normalization, weights


def _make_poses():
    """Four synthetic poses: non-trivial RGB offsets, asymmetric masks,
    pose 0 and pose 2 have disjoint supports."""
    rng = np.random.default_rng(4242)
    h, w = 32, 48
    specs = [
        # mean, per-channel noise scale
        (100.0, np.array([1.0, 1.0, 1.0])),
        (108.0, np.array([1.4, 1.0, 2.2])),
        (95.0, np.array([0.8, 1.6, 1.0])),
        (120.0, np.array([2.2, 0.6, 1.4])),
    ]
    images, masks = [], []
    for index, (mean, scale) in enumerate(specs):
        noise = rng.normal(size=(h, w, 3)) * scale
        frame = (mean + noise).astype(np.float32)
        mask = np.zeros((h, w), dtype=bool)
        if index == 0:
            # Pose 0: full frame (reference, overlaps every other pose).
            mask[:, :] = True
        elif index == 1:
            # Pose 1: left half.
            mask[:, :w // 2] = True
        elif index == 2:
            # Pose 2: right half, disjoint from pose 1.
            mask[:, w // 2:] = True
        else:
            # Pose 3: asymmetric band.
            mask[:, w // 4:3 * w // 4] = True
            mask[:6, :] = True
        assert int(mask.sum()) >= 256
        images.append(frame)
        masks.append(mask)
    assert (masks[1] & masks[2]).sum() == 0  # deux poses disjointes
    return images, masks


def _full_bboxes(images):
    return [(0, img.shape[0], 0, img.shape[1]) for img in images]


def _counting_reader(images, masks):
    calls = []

    def read_frame(i, bbox):
        calls.append((i, tuple(int(v) for v in bbox)))
        return images[i], masks[i]

    return read_frame, calls


def test_pass_matches_m3e1_oracle_exact_nontrivial_offsets_asymmetric_masks():
    images, masks = _make_poses()
    bboxes = _full_bboxes(images)
    eligible = np.ones(4, dtype=bool)
    read_frame, calls = _counting_reader(images, masks)

    normalization, oracle_weights = _oracle(images, masks)
    assert normalization.active_frames.tolist() == [True, True, True, True]
    # Offsets come from the canonical estimator (M3e1 parity setup): they are
    # non-trivial per-channel RGB offsets.
    offsets = normalization.coefficients[:, :, 1].astype(np.float64, copy=False)
    assert offsets.shape == (4, 3)
    # The reference row is zero by construction; the other offsets are the
    # non-trivial per-channel RGB offsets of the historical relative
    # photometry.
    assert len(set(tuple(o) for o in offsets[1:])) == 3
    assert np.all(np.abs(offsets[1:]) > 1e-6)

    res = wp.measure_historical_weight_pass(
        read_frame, bboxes, offsets, eligible
    )

    # Exact float64 parity with M3e1, no tolerance.
    assert res.noise_sigma.dtype == np.float64
    assert res.raw_weights.dtype == np.float64
    assert res.weights.dtype == np.float64
    assert res.active.dtype == np.bool_
    assert res.noise_sigma.shape == (4,)
    assert res.raw_weights.shape == (4,)
    assert res.weights.shape == (4,)
    assert res.active.shape == (4,)
    assert np.array_equal(res.noise_sigma, oracle_weights.noise_sigma)
    assert np.array_equal(res.raw_weights, oracle_weights.raw_weights)
    assert np.array_equal(res.weights, oracle_weights.weights)
    assert np.array_equal(res.active, oracle_weights.active_frames)
    assert all(reason is None for reason in res.reasons)
    assert isinstance(res.reasons, tuple)
    assert len(res.reasons) == 4

    # Global normalization: denominator on active frames only, max == 1.
    active_raw = oracle_weights.raw_weights[oracle_weights.active_frames]
    expected = np.zeros(4, dtype=np.float64)
    expected[oracle_weights.active_frames] = (
        active_raw / float(np.max(active_raw))
    )
    assert np.array_equal(res.weights, expected)
    assert np.max(res.weights) == 1.0
    assert len(set(res.weights.tolist())) > 1  # poids différents

    # One read per eligible frame, ascending, full bbox, no intersection.
    assert calls == [(i, bboxes[i]) for i in range(4)]


def test_pass_matches_m3e1_oracle_two_disjoint_poses_only():
    """Two disjoint poses within a stack: exact M3e1 parity on the sub-stack
    containing both disjoint poses plus the full reference pose."""
    images, masks = _make_poses()
    # Poses 1 and 2 are disjoint from each other (guaranteed by the maker);
    # both overlap the full reference pose 0.
    assert (masks[1] & masks[2]).sum() == 0  # deux poses disjointes
    sub = [0, 1, 2]
    images_s = [images[i] for i in sub]
    masks_s = [masks[i] for i in sub]
    normalization, oracle_weights = _oracle(images_s, masks_s)
    assert normalization.active_frames.tolist() == [True, True, True]
    offsets = normalization.coefficients[:, :, 1].astype(np.float64, copy=False)
    assert offsets.shape == (3, 3)
    assert np.all(np.abs(offsets[1:]) > 1e-6)
    bboxes = _full_bboxes(images_s)
    eligible = np.ones(3, dtype=bool)
    read_frame, calls = _counting_reader(images_s, masks_s)

    res = wp.measure_historical_weight_pass(
        read_frame, bboxes, offsets, eligible
    )
    assert np.array_equal(res.noise_sigma, oracle_weights.noise_sigma)
    assert np.array_equal(res.raw_weights, oracle_weights.raw_weights)
    assert np.array_equal(res.weights, oracle_weights.weights)
    assert np.array_equal(res.active, np.array([True, True, True]))
    assert res.reasons == (None, None, None)
    assert np.max(res.weights) == 1.0
    assert len(set(res.weights.tolist())) > 1  # poids différents
    assert calls == [(i, bboxes[i]) for i in range(3)]


def test_constant_insufficient_support_non_eligible_nan_offsets():
    """Constant frame, insufficient support, non-eligible frame with NaN offsets."""
    rng = np.random.default_rng(123)
    h, w = 16, 16

    images = [
        np.full((h, w, 3), 5.0, dtype=np.float32),  # constant -> noise failure
        (60.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32),  # tiny support
        (55.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32),  # success
    ]
    masks = [
        np.ones((h, w), dtype=bool),
        np.zeros((h, w), dtype=bool),  # 10x10 = 100 px < 256
        np.ones((h, w), dtype=bool),
    ]
    masks[1][:10, :10] = True
    # Non-eligible 4th frame with NaN offsets (permitted).
    images.append((70.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32))
    masks.append(np.ones((h, w), dtype=bool))

    offsets = np.zeros((4, 3), dtype=np.float64)
    offsets[3] = np.nan
    eligible = np.array([True, True, True, False], dtype=bool)
    bboxes = _full_bboxes(images)
    read_frame, calls = _counting_reader(images, masks)

    res = wp.measure_historical_weight_pass(
        read_frame, bboxes, offsets, eligible
    )

    expected_active = np.array([False, False, True, False], dtype=bool)
    assert np.array_equal(res.active, expected_active)
    assert res.reasons[0] == cs.REASON_NOISE_SIGMA_FAILED
    assert res.reasons[1] == cs.REASON_INSUFFICIENT_QUALITY_SAMPLES
    assert res.reasons[2] is None
    assert res.reasons[3] is None
    assert np.isnan(res.noise_sigma[0])
    assert np.isnan(res.raw_weights[0])
    assert np.isnan(res.noise_sigma[1])
    assert np.isnan(res.raw_weights[1])
    assert np.isnan(res.noise_sigma[3])
    assert np.isnan(res.raw_weights[3])
    assert res.noise_sigma[2] > 0.0
    assert res.raw_weights[2] > 0.0
    assert res.weights[2] == 1.0  # single active frame: denominator is itself
    assert np.array_equal(res.weights, np.array([0.0, 0.0, 1.0, 0.0]))

    # Exact M3e1 parity per eligible frame via the helper itself.
    for i in (0, 1, 2):
        ref = hw.measure_frame_noise_weight(images[i], masks[i], offsets[i])
        assert ref.reason == res.reasons[i]
        if ref.reason is None:
            assert res.noise_sigma[i] == ref.noise_sigma
            assert res.raw_weights[i] == ref.raw_weight
        else:
            assert np.isnan(ref.noise_sigma) and np.isnan(ref.raw_weight)

    # Non-eligible frame is never read.
    assert calls == [(0, bboxes[0]), (1, bboxes[1]), (2, bboxes[2])]


def test_no_active_frame_fails_without_inventing_weight():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(1).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    read_frame, calls = _counting_reader([img, img], [mask, mask])

    # Aucun eligible: aucune lecture, pas d'actif.
    with pytest.raises(CanonicalStackFailure):
        wp.measure_historical_weight_pass(
            read_frame, [bbox, bbox], np.zeros((2, 3)), np.array([False, False])
        )
    assert calls == []

    # Tous les echoues en qualite: lectures faites, puis echec sur la normalisation.
    constant = np.full((h, w, 3), 5.0, dtype=np.float32)
    read_frame3, calls3 = _counting_reader([constant, constant], [mask, mask])
    with pytest.raises(CanonicalStackFailure):
        wp.measure_historical_weight_pass(
            read_frame3, [bbox, bbox], np.zeros((2, 3)), np.array([True, True])
        )
    assert calls3 == [(0, bbox), (1, bbox)]


def test_on_measured_called_once_per_measurement_quality_failures_included():
    h, w = 16, 16
    rng = np.random.default_rng(21)
    normal = (50.0 + rng.normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    constant = np.full((h, w, 3), 7.0, dtype=np.float32)
    mask = np.ones((h, w), dtype=bool)
    images = [normal, constant, normal, normal]
    masks = [mask, mask, mask, mask]
    offsets = np.zeros((4, 3), dtype=np.float64)
    eligible = np.ones(4, dtype=bool)
    bboxes = _full_bboxes(images)
    read_frame, calls = _counting_reader(images, masks)
    notified = []

    def on_measured(i):
        notified.append(i)

    res = wp.measure_historical_weight_pass(
        read_frame, bboxes, offsets, eligible, on_measured=on_measured
    )
    assert calls == [(i, bboxes[i]) for i in range(4)]
    assert notified == [0, 1, 2, 3]
    assert np.array_equal(res.active, np.array([True, False, True, True]))
    assert res.reasons[0] is None
    assert res.reasons[1] == cs.REASON_NOISE_SIGMA_FAILED
    assert np.isnan(res.raw_weights[1])
    assert res.reasons[2] is None
    assert res.reasons[3] is None


def test_on_measured_not_called_for_non_eligible():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(5).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets = np.zeros((3, 3), dtype=np.float64)
    eligible = np.array([True, False, True], dtype=bool)
    read_frame, calls = _counting_reader([img, img, img], [mask, mask, mask])
    notified = []

    res = wp.measure_historical_weight_pass(
        read_frame, [bbox, bbox, bbox], offsets, eligible,
        on_measured=lambda i: notified.append(i),
    )
    assert calls == [(0, bbox), (2, bbox)]
    assert notified == [0, 2]
    assert np.array_equal(res.active, np.array([True, False, True]))


def test_validation_before_any_io():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(6).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)

    def counting_reader(i, bb):
        raise AssertionError("read_frame must not be called after validation failure")

    invalid_offsets = [
        "not an array",
        np.zeros((2, 3), dtype=np.int32),
        np.zeros((2, 2), dtype=np.float64),
        np.zeros((2, 4), dtype=np.float64),
        np.array([[0.0, 0.0], [0.0, 0.0]]),
    ]
    for bad in invalid_offsets:
        with pytest.raises(CanonicalStackValidationError):
            wp.measure_historical_weight_pass(
                counting_reader, [bbox, bbox], bad,
                np.array([True, True], dtype=bool),
            )

    # Eligible row with NaN offset is rejected; non-eligible NaN row is fine.
    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            counting_reader, [bbox, bbox],
            np.array([[0.0, 0.0, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float64),
            np.array([True, True], dtype=bool),
        )
    real_reader, real_calls = _counting_reader([img, img], [mask, mask])
    wp.measure_historical_weight_pass(
        real_reader, [bbox, bbox],
        np.array([[np.nan, np.nan, np.nan], [0.0, 0.0, 0.0]], dtype=np.float64),
        np.array([False, True], dtype=bool),
    )
    assert real_calls == [(1, bbox)]

    for bad_eligible in (
        [True, False],
        np.zeros(2, dtype=np.int8),
        np.zeros(3, dtype=bool),
        np.array([[True, False]]),
    ):
        with pytest.raises(CanonicalStackValidationError):
            wp.measure_historical_weight_pass(
                counting_reader, [bbox, bbox], np.zeros((2, 3)), bad_eligible,
            )

    for bad_bboxes in (
        None,
        "nope",
        [bbox],
        [(0, h, 0, w), (0, h, 0)],
        [(0, h, 0, w), ("a", h, 0, w)],
        [(0, 0, 0, w), (0, h, 0, w)],
        [(0, h, w, 0), (0, h, 0, w)],
        [(0.0, h, 0, w), (0.0, h, 0, w)],
    ):
        with pytest.raises(CanonicalStackValidationError):
            wp.measure_historical_weight_pass(
                counting_reader, bad_bboxes, np.zeros((2, 3)),
                np.array([True, True], dtype=bool),
            )

    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            None, [bbox, bbox], np.zeros((2, 3)), np.array([True, True])
        )


def test_reader_exception_propagates_without_retry_or_next_read():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(8).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets = np.zeros((3, 3), dtype=np.float64)
    eligible = np.array([True, True, True], dtype=bool)
    calls = []

    def read_frame(i, bb):
        calls.append(i)
        if i == 1:
            raise RuntimeError("reader boom")
        return img, mask

    with pytest.raises(RuntimeError, match="reader boom"):
        wp.measure_historical_weight_pass(
            read_frame, [bbox, bbox, bbox], offsets, eligible
        )
    assert calls == [0, 1]  # index 2 never read, no retry


def test_measure_exception_propagates_without_retry():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(9).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets = np.zeros((3, 3), dtype=np.float64)
    eligible = np.array([True, True, True], dtype=bool)
    calls = []

    def read_frame(i, bb):
        calls.append(i)
        if i == 1:
            # Non-float data: measure_frame_noise_weight rejects it.
            return np.ones((8, 8, 3), dtype=np.int32), np.ones((8, 8), dtype=bool)
        return img, mask

    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            read_frame, [bbox, bbox, bbox], offsets, eligible
        )
    assert calls == [0, 1]  # no retry, no next read


def test_callback_exception_propagates_without_retry():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(10).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets = np.zeros((3, 3), dtype=np.float64)
    eligible = np.array([True, True, True], dtype=bool)
    calls = []
    notified = []

    def read_frame(i, bb):
        calls.append(i)
        return img, mask

    def on_measured(i):
        notified.append(i)
        if i == 1:
            raise ValueError("callback boom")

    with pytest.raises(ValueError, match="callback boom"):
        wp.measure_historical_weight_pass(
            read_frame, [bbox, bbox, bbox], offsets, eligible,
            on_measured=on_measured,
        )
    assert calls == [0, 1]
    assert notified == [0, 1]  # index 2 never measured


def test_inputs_readonly_and_not_mutated():
    images, masks = _make_poses()
    normalization, _ = _oracle(images, masks)
    offsets = normalization.coefficients[:, :, 1].astype(np.float64, copy=False)
    offsets_before = offsets.copy()
    eligible = np.ones(4, dtype=bool)
    eligible.setflags(write=False)
    offsets.setflags(write=False)
    for img in images:
        img.setflags(write=False)
    for msk in masks:
        msk.setflags(write=False)
    bboxes = _full_bboxes(images)
    bboxes_before = [tuple(b) for b in bboxes]
    read_frame, calls = _counting_reader(images, masks)

    res = wp.measure_historical_weight_pass(read_frame, bboxes, offsets, eligible)

    assert offsets.flags.writeable is False
    assert eligible.flags.writeable is False
    assert np.array_equal(offsets, offsets_before)
    assert [tuple(b) for b in bboxes] == bboxes_before
    for img in images:
        assert img.flags.writeable is False
    for msk in masks:
        assert msk.flags.writeable is False
    assert calls == [(i, bboxes[i]) for i in range(4)]
    assert res.active.all()


def test_result_contract_dtypes_and_reasons():
    h, w = 16, 16
    img = (50.0 + np.random.default_rng(11).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets = np.zeros((2, 3), dtype=np.float64)
    eligible = np.array([True, False], dtype=bool)
    read_frame, _ = _counting_reader([img, img], [mask, mask])

    res = wp.measure_historical_weight_pass(read_frame, [bbox, bbox], offsets, eligible)
    assert isinstance(res.noise_sigma, np.ndarray) and res.noise_sigma.dtype == np.float64
    assert isinstance(res.raw_weights, np.ndarray) and res.raw_weights.dtype == np.float64
    assert isinstance(res.weights, np.ndarray) and res.weights.dtype == np.float64
    assert isinstance(res.active, np.ndarray) and res.active.dtype == np.bool_
    assert isinstance(res.reasons, tuple)
    assert res.reasons == (None, None)
    assert all(isinstance(r, (type(None), str)) for r in res.reasons)


def test_on_demand_arrays_released_before_callback_and_next_read():
    """Weakrefs on arrays built on demand by the reader must be dead before
    the callback and before the next read: the pass retains nothing."""
    h, w = 16, 20
    base = (50.0 + np.random.default_rng(12).normal(0.0, 1.0, (h, w, 3))).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    n = 3
    offsets = np.zeros((n, 3), dtype=np.float64)
    eligible = np.ones(n, dtype=bool)

    refs = []
    events = []

    def read_frame(i, bb):
        events.append(("read", i))
        # Arrays from the previous read must be gone before a new read.
        assert all(ref() is None for ref in refs), f"frame {i - 1} retained"
        refs.clear()
        data = base.astype(np.float32).copy()
        valid = mask.copy()
        refs.append(weakref.ref(data))
        refs.append(weakref.ref(valid))
        return data, valid

    def on_measured(i):
        events.append(("cb", i))
        assert all(ref() is None for ref in refs), f"frame {i} retained at callback"

    res = wp.measure_historical_weight_pass(
        read_frame, [bbox] * n, offsets, eligible, on_measured=on_measured
    )
    assert all(ref() is None for ref in refs), "last frame retained after pass"
    expected = []
    for i in range(n):
        expected.append(("read", i))
        expected.append(("cb", i))
    assert events == expected
    assert res.active.all()


def test_no_intersection_no_threshold_per_component():
    """The pass reads the full bbox and applies no intersection, no
    threshold, no per-component renormalization: output is the raw M3e1
    measurement normalized globally by the active maximum."""
    rng = np.random.default_rng(55)
    h, w = 24, 32
    images = []
    masks = []
    for index in range(3):
        frame = (
            100.0 + index * 7.0
            + rng.normal(0.0, 1.0 + index, (h, w, 3))
            + np.array([index, -index, 0.0])
        ).astype(np.float32)
        mask = np.ones((h, w), dtype=bool)
        mask[index, :] = False
        mask[:, index] = False
        images.append(frame)
        masks.append(mask)
    normalization, oracle_weights = _oracle(images, masks)
    offsets = normalization.coefficients[:, :, 1].astype(np.float64, copy=False)
    bboxes = _full_bboxes(images)
    eligible = np.ones(3, dtype=bool)
    read_frame, calls = _counting_reader(images, masks)

    res = wp.measure_historical_weight_pass(
        read_frame, bboxes, offsets, eligible
    )
    assert np.array_equal(res.raw_weights, oracle_weights.raw_weights)
    assert np.array_equal(res.weights, oracle_weights.weights)
    assert calls == [(i, bboxes[i]) for i in range(3)]
    assert np.max(res.weights) == 1.0
    assert res.weights[np.argmax(res.raw_weights)] == 1.0


@pytest.mark.parametrize(
    "bad_offsets",
    [
        np.zeros((2, 3), dtype=np.float16),
        np.zeros((2, 3), dtype=np.float32),
        np.zeros((2, 3), dtype=np.complex128),
        np.zeros((2, 3), dtype=np.int32),
    ],
)
def test_offsets_must_be_exact_float64(bad_offsets):
    """REWORK-1 : seuls les offsets float64 natifs sont acceptés ; f16/f32/
    extended/entiers sont refusés par CanonicalStackValidationError avant
    toute lecture, aucune conversion silencieuse."""
    h, w = 16, 16
    img = (
        50.0 + np.random.default_rng(31).normal(0.0, 1.0, (h, w, 3))
    ).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    read_frame, calls = _counting_reader([img, img], [mask, mask])

    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            read_frame, [bbox, bbox], bad_offsets,
            np.array([True, True], dtype=bool),
        )
    assert calls == []  # lecteur jamais appelé


def test_offsets_witness_f32_refused_not_converted():
    """Témoin REWORK-1 : offsets f32 refusés, jamais convertis en f64 — le
    poids brut diffère (36790.16358631763 en f32 vs 36790.163904432244 en
    f64) et ne doit pas se produire par conversion."""
    rng = np.random.default_rng(42)
    h, w = 40, 40
    img = rng.normal(100.0, 0.007, (h, w, 3)).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets_f32 = np.array(
        [[-99.982123, -100.001254, -100.123567]], dtype=np.float32
    )
    read_frame, calls = _counting_reader([img], [mask])

    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            read_frame, [bbox], offsets_f32, np.array([True], dtype=bool)
        )
    assert calls == []


def test_offsets_float64_witness_exact_weight():
    """Témoin REWORK-1 : offsets float64 acceptés, poids brut exact
    36790.163904432244 (pas de conversion f32)."""
    rng = np.random.default_rng(42)
    h, w = 40, 40
    img = rng.normal(100.0, 0.007, (h, w, 3)).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets_f64 = np.array(
        [[-99.982123, -100.001254, -100.123567]], dtype=np.float64
    )
    read_frame, calls = _counting_reader([img], [mask])

    res = wp.measure_historical_weight_pass(
        read_frame, [bbox], offsets_f64, np.array([True], dtype=bool)
    )
    assert calls == [(0, bbox)]
    assert res.active[0]
    assert res.reasons[0] is None
    assert res.raw_weights[0] == 36790.163904432244


@pytest.mark.parametrize(
    "bad_callback",
    [123, False, "nope", [1, 2], np.array([1, 2])],
)
def test_on_measured_must_be_none_or_callable(bad_callback):
    """REWORK-1 : on_measured doit être None ou callable, vérifié à l'entrée
    avant toute lecture. Une erreur de callback valide n'est pas interceptée."""
    h, w = 16, 16
    img = (
        50.0 + np.random.default_rng(32).normal(0.0, 1.0, (h, w, 3))
    ).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    read_frame, calls = _counting_reader([img, img], [mask, mask])

    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            read_frame,
            [bbox, bbox],
            np.zeros((2, 3), dtype=np.float64),
            np.array([True, True], dtype=bool),
            on_measured=bad_callback,
        )
    assert calls == []  # aucun appel au lecteur avant validation


def test_on_measured_valid_callback_error_not_intercepted():
    h, w = 16, 16
    img = (
        50.0 + np.random.default_rng(35).normal(0.0, 1.0, (h, w, 3))
    ).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = (0, h, 0, w)
    offsets = np.zeros((2, 3), dtype=np.float64)
    eligible = np.array([True, True], dtype=bool)
    read_frame, calls = _counting_reader([img, img], [mask, mask])
    notified = []

    def on_measured(i):
        notified.append(i)
        if i == 1:
            raise ValueError("callback boom")

    with pytest.raises(ValueError, match="callback boom"):
        wp.measure_historical_weight_pass(
            read_frame, [bbox, bbox], offsets, eligible,
            on_measured=on_measured,
        )
    assert calls == [(0, bbox), (1, bbox)]
    assert notified == [0, 1]  # index 2 jamais mesuré


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (False, 40, 0, 40),
        (0, False, 0, 40),
        (0, 40, False, 40),
        (0, 40, 0, False),
    ],
)
def test_bbox_bool_coordinate_rejected(bad_bbox):
    """REWORK-1 : False/np.bool_ en coordinate de bbox refusé avant conversion
    et avant toute lecture (isinstance(False, int) est True par ailleurs)."""
    h, w = 40, 40
    img = (
        50.0 + np.random.default_rng(33).normal(0.0, 1.0, (h, w, 3))
    ).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    read_frame, calls = _counting_reader([img], [mask])

    with pytest.raises(CanonicalStackValidationError):
        wp.measure_historical_weight_pass(
            read_frame, [bad_bbox], np.zeros((1, 3), dtype=np.float64),
            np.array([True], dtype=bool),
        )
    assert calls == []  # lecteur jamais appelé, même si seule une ligne est incorrecte


def test_valid_float64_bool_mask_np_int64_bbox():
    h, w = 16, 16
    img = (
        50.0 + np.random.default_rng(34).normal(0.0, 1.0, (h, w, 3))
    ).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    bbox = [np.int64(0), np.int64(h), np.int64(0), np.int64(w)]
    offsets = np.zeros((1, 3), dtype=np.float64)
    read_frame, calls = _counting_reader([img], [mask])

    res = wp.measure_historical_weight_pass(
        read_frame, [bbox], offsets, np.array([True], dtype=bool)
    )
    assert calls == [(0, (0, h, 0, w))]
    assert res.active[0]
    assert res.reasons[0] is None
