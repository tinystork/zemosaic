"""Exact parity tests for the private pair-specialised host post-processing.

The global gauge pairs worker historically built a two-frame canonical
``CanonicalInputBatch`` and then a second owned copy inside
``normalize_canonical_images``. The private pair seam reuses the already-owned
float32 source plane and reads the reference crop in place while still calling
the frozen ``_sky_mean_channel`` (Astropy/bottleneck ``sigma_clipped_stats``)
and ``compute_canonical_quality_weights`` unchanged.

These tests compare the historical pipeline and the private seam on
deterministic and randomized finite/NaN/support/degenerate inputs and require
bit-exact receipt/image/mask/coefficient/exclusion equality.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core import canonical_stacking as cs  # noqa: E402
from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import geometry as zg  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402


def _weight_from_norm(norm2, dedup_reference=True):
    raw_weight = float("nan")
    noise_sigma = float("nan")
    fwhm = float("nan")
    weight_active = bool(norm2.active_frames[1])
    weight_exc = []
    if bool(norm2.active_frames[1]):
        if dedup_reference:
            masked = np.array(norm2.active_frames, dtype=bool, copy=True)
            masked[0] = False
            try:
                weight2 = cs.compute_canonical_quality_weights(
                    replace(norm2, active_frames=masked), "noise_variance"
                )
            except cs.CanonicalStackFailure:
                weight2 = cs.compute_canonical_quality_weights(
                    norm2, "noise_variance"
                )
        else:
            weight2 = cs.compute_canonical_quality_weights(
                norm2, "noise_variance"
            )
        raw_weight = float(weight2.raw_weights[1])
        noise_sigma = float(weight2.noise_sigma[1])
        fwhm = float(weight2.fwhm[1])
        weight_active = bool(weight2.active_frames[1])
        if not weight_active:
            for e in weight2.exclusions:
                if e.index == 1 and e.stage == "weighting":
                    weight_exc.append(
                        {"stage": e.stage, "reason": e.reason, "detail": e.detail}
                    )
    return raw_weight, noise_sigma, fwhm, weight_active, weight_exc


def _receipt_from_norm(norm2, dedup_reference=True):
    norm_exc = [
        {"stage": e.stage, "reason": e.reason, "detail": e.detail}
        for e in norm2.exclusions
        if e.index == 1
    ]
    raw_weight, noise_sigma, fwhm, weight_active, weight_exc = _weight_from_norm(
        norm2, dedup_reference
    )
    return {
        "coeff": np.array(norm2.coefficients[1], dtype=np.float64, copy=True),
        "norm_active": bool(norm2.active_frames[1]),
        "norm_exc": norm_exc,
        "raw_weight": raw_weight,
        "noise_sigma": noise_sigma,
        "fwhm": fwhm,
        "weight_active": weight_active,
        "weight_exc": weight_exc,
    }


def _historical_post(r_full, r_sup_full, rgb0, geom, bbox, bounded_counts,
                     dedup_reference=True):
    y0, y1, x0, x1 = bbox
    r_crop = np.ascontiguousarray(r_full[y0:y1, x0:x1])
    r_sup = r_sup_full[y0:y1, x0:x1]
    batch2 = cs.prepare_canonical_inputs([r_crop, rgb0], [r_sup, geom])
    if bounded_counts is not None:
        batch2 = replace(
            batch2, frame_valid_counts=np.asarray(bounded_counts, dtype=np.int64)
        )
    norm2 = cs.normalize_canonical_images(batch2, "sky_mean", reference_index=0)
    receipt = _receipt_from_norm(norm2, dedup_reference)
    return receipt, norm2, np.array(norm2.images[1], copy=True), \
        np.array(norm2.valid_mask[1], copy=True), \
        np.array(norm2.coefficients, copy=True)


def _optimized_post(r_full, r_sup_full, rgb0, geom, bbox, bounded_counts,
                    dedup_reference=True):
    y0, y1, x0, x1 = bbox
    rgb = np.array(rgb0, dtype=np.float32, copy=True)
    norm2, _t = zph._pair_prepare_normalize_sky_mean(
        r_full[y0:y1, x0:x1], r_sup_full[y0:y1, x0:x1],
        rgb, geom, bounded_counts,
    )
    receipt = _receipt_from_norm(norm2, dedup_reference)
    return receipt, norm2, rgb, np.array(norm2.valid_mask[1], copy=True), \
        np.array(norm2.coefficients, copy=True)


def _assert_receipt_bit_exact(hist, fast, label):
    assert hist["coeff"].tobytes() == fast["coeff"].tobytes(), (label, "coeff")
    assert hist["norm_active"] == fast["norm_active"], (label, "norm_active")
    assert hist["norm_exc"] == fast["norm_exc"], (label, "norm_exc")
    for key in ("raw_weight", "noise_sigma", "fwhm"):
        hv, fv = hist[key], fast[key]
        assert np.array([hv], dtype=np.float64).tobytes() == \
            np.array([fv], dtype=np.float64).tobytes(), (label, key)
    assert hist["weight_active"] == fast["weight_active"], (label, "weight_active")
    assert hist["weight_exc"] == fast["weight_exc"], (label, "weight_exc")


def _assert_pipeline_bit_exact(r_full, r_sup_full, rgb, geom, bbox,
                               bounded_counts, dedup_reference, label):
    hist, hnorm, himg, hvalid, hcoeff = _historical_post(
        r_full, r_sup_full, rgb.copy(), geom, bbox, bounded_counts,
        dedup_reference,
    )
    fast, f_norm, fimg, fvalid, fcoeff = _optimized_post(
        r_full, r_sup_full, rgb, geom, bbox, bounded_counts, dedup_reference,
    )
    _assert_receipt_bit_exact(hist, fast, label)
    assert himg.tobytes() == fimg.tobytes(), (label, "normalized image bytes")
    assert hvalid.tobytes() == fvalid.tobytes(), (label, "valid mask bytes")
    assert hcoeff.tobytes() == fcoeff.tobytes(), (label, "full coeff bytes")
    assert tuple((e.index, e.stage, e.reason, e.detail) for e in hnorm.exclusions) == \
        tuple((e.index, e.stage, e.reason, e.detail) for e in f_norm.exclusions), \
        (label, "full exclusions")
    return hist, fast


def _base_case(h=64, w=64, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (1.0 + 0.2 * np.sin(xx / 7.0) * np.cos(yy / 9.0)).astype(np.float32)
    ref = np.stack([base, 0.9 * base, 1.1 * base], axis=-1).astype(np.float32)
    ref = (ref + rng.normal(0.0, 0.03, (h, w, 3)).astype(np.float32)).astype(np.float32)
    src = (0.95 * ref + 0.05 + rng.normal(0.0, 0.01, (h, w, 3)).astype(np.float32)).astype(np.float32)
    r_sup = np.ones((h, w), dtype=bool)
    r_sup[:5, :] = False
    geom = np.ones((h, w), dtype=bool)
    geom[-5:, :] = False
    return ref, r_sup, src, geom, (0, h, 0, w)


@pytest.mark.parametrize("dedup_reference", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_randomized_finite_cases_bit_exact(seed, dedup_reference):
    ref, r_sup, src, geom, bbox = _base_case(seed=seed)
    rng = np.random.default_rng(1000 + seed)
    # random support holes, NaNs and Infs in both planes
    r_sup[rng.random(ref.shape[:2]) < 0.02] = False
    geom[rng.random(src.shape[:2]) < 0.02] = False
    ref[rng.random(ref.shape[:2]) < 0.005, 0] = np.nan
    src[rng.random(src.shape[:2]) < 0.005, 1] = np.nan
    src[rng.random(src.shape[:2]) < 0.002, 2] = np.inf
    _assert_pipeline_bit_exact(
        ref, r_sup, src, geom, bbox, None, dedup_reference, f"seed{seed}"
    )


@pytest.mark.parametrize("dedup_reference", [True, False])
def test_edge_cases_bit_exact(dedup_reference):
    ref, r_sup, src, geom, bbox = _base_case(seed=9)

    # 1. zero source valid support -> normalization exclusion
    _assert_pipeline_bit_exact(
        ref, r_sup, np.full_like(src, np.nan), geom, bbox, None,
        dedup_reference, "zero_source_support",
    )

    # 2. disjoint supports -> insufficient_common exclusion with detail
    geom2 = np.zeros_like(geom)
    geom2[:20, :] = True
    r_sup2 = np.zeros_like(r_sup)
    r_sup2[20:, :] = True
    _assert_pipeline_bit_exact(
        ref, r_sup2, src, geom2, bbox, None, dedup_reference,
        "insufficient_common",
    )

    # 3. bounded full-footprint counts override
    bounded = (int((64 - 5) * 64), int((64 - 5) * 64))
    _assert_pipeline_bit_exact(
        ref, r_sup, src, geom, bbox, bounded, dedup_reference, "bounded_counts"
    )

    # 4. constant normalized source -> weighting noise_sigma_failed
    _assert_pipeline_bit_exact(
        ref, r_sup, np.full_like(src, 2.0), geom, bbox, None,
        dedup_reference, "weight_sigma_failed",
    )

    # 5. constant reference -> weighting failure raises identically
    ref_const = np.full_like(ref, 1.0)
    src_const = np.full_like(src, 2.0)
    hist_exc = fast_exc = None
    try:
        _historical_post(
            ref_const, r_sup, src_const.copy(), geom, bbox, None, dedup_reference
        )
    except Exception as exc:  # noqa: BLE001
        hist_exc = (type(exc).__name__, str(exc))
    try:
        _optimized_post(
            ref_const, r_sup, src_const, geom, bbox, None, dedup_reference
        )
    except Exception as exc:  # noqa: BLE001
        fast_exc = (type(exc).__name__, str(exc))
    assert hist_exc == fast_exc, "constant reference exception parity"
    assert hist_exc is not None


def test_nonfinite_normalized_output_branch_bit_exact(monkeypatch):
    ref, r_sup, src, geom, bbox = _base_case(seed=11)

    def _huge_offset(ref_channel, src_channel, common):
        return 1.0e39, None

    # Both the historical normalize loop and the pair seam must dispatch to the
    # same frozen statistical seam; patch both module globals identically.
    monkeypatch.setattr(cs, "_sky_mean_channel", _huge_offset)
    monkeypatch.setattr(zph, "_sky_mean_channel", _huge_offset)
    for dedup in (True, False):
        _assert_pipeline_bit_exact(
            ref, r_sup, src, geom, bbox, None, dedup,
            "nonfinite_normalized_output",
        )


@pytest.mark.parametrize("constant_source", [False, True])
def test_sigma_clipped_stats_calls_inputs_and_order_bit_exact(
        monkeypatch, constant_source):
    ref, r_sup, src, geom, bbox = _base_case(seed=23)
    if constant_source:
        src = np.full_like(src, 2.0)
    calls = []
    real = cs.sigma_clipped_stats

    def _spy(data, **kwargs):
        arr = np.asarray(data)
        calls.append((
            arr.dtype.str,
            arr.shape,
            arr.tobytes(),
            tuple(sorted(kwargs.items())),
        ))
        return real(data, **kwargs)

    monkeypatch.setattr(cs, "sigma_clipped_stats", _spy)
    calls.clear()
    _historical_post(ref, r_sup, src.copy(), geom, bbox, None, True)
    hist_calls = list(calls)
    calls.clear()
    _optimized_post(ref, r_sup, src.copy(), geom, bbox, None, True)
    fast_calls = list(calls)
    assert hist_calls == fast_calls
    assert len(hist_calls) > 0


def test_float_edge_bit_patterns_after_normalization_exact():
    ref, r_sup, src, geom, bbox = _base_case(seed=29)
    # Exercise signed zero, subnormals, very small/large finite float32 values
    # in valid pixels; normalized float32 bytes (including NaN payloads where
    # invalid) must match bit for bit.
    flat = src.reshape(-1, 3)
    flat[::97, 0] = np.float32(-0.0)
    flat[1::97, 1] = np.float32(np.finfo(np.float32).smallest_subnormal)
    flat[2::97, 2] = np.float32(np.finfo(np.float32).tiny)
    flat[3::97, 0] = np.float32(1.0e11)
    flat[4::97, 1] = np.float32(-1.0e-11)
    _assert_pipeline_bit_exact(
        ref, r_sup, src, geom, bbox, None, True, "float_edges"
    )


def test_pair_worker_fast_path_matches_historical_receipt(monkeypatch):
    from astropy.wcs import WCS

    h = w = 48
    rng = np.random.default_rng(17)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (1.0 + 0.25 * np.sin(xx / 5.0) * np.cos(yy / 6.0)).astype(np.float32)
    ref_plane = np.stack([base, 0.9 * base, 1.1 * base], axis=-1).astype(np.float32)
    ref_plane = (
        ref_plane + rng.normal(0.0, 0.02, (h, w, 3)).astype(np.float32)
    ).astype(np.float32)
    src_wcs = WCS(naxis=2)
    src_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src_wcs.wcs.crpix = [24.5, 24.5]
    src_wcs.wcs.crval = [210.0, 54.0]
    src_wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    src_wcs.array_shape = (h, w)
    pat = WCS(src_wcs.to_header(relax=True))
    pat.wcs.crpix = [48.4, 48.3]
    pat.array_shape = (h, w)
    header = pat.to_header(relax=True).tostring()
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("pair"),
        source_path="pair",
        shape_hw=(h, w),
        wcs_header=src_wcs.to_header(relax=True).tostring(),
    )
    r_sup = np.ones((h, w), dtype=bool)
    r_sup[:3, :] = False
    monkeypatch.setattr(zph, "_GAUGE_R_FULL", np.ascontiguousarray(ref_plane))
    monkeypatch.setattr(zph, "_GAUGE_R_SUP", r_sup)
    decode_fn = lambda _f: ref_plane  # noqa: E731
    chw = zph._decode_to_chw(decode_fn, frame)
    rgb, geom = zxe.reproject_cropped(
        chw, frame.wcs(), WCS(header), (h, w), frame_ref="pair"
    )
    bbox = (0, h, 0, w)
    bounded = (int(r_sup.sum()), int(geom.sum()))
    task = (
        1, decode_fn, frame, bbox, header, (h, w),
        "sky_mean", "noise_variance", True, bounded,
    )

    calls = {"n": 0}
    real_seam = zph._pair_prepare_normalize_sky_mean

    def _spy(*a, **k):
        calls["n"] += 1
        return real_seam(*a, **k)

    monkeypatch.setattr(zph, "_pair_prepare_normalize_sky_mean", _spy)
    receipt = zph._pair_worker(task)
    assert calls["n"] == 1
    hist, _hnorm, _himg, _hvalid, _hcoeff = _historical_post(
        ref_plane, r_sup, rgb, geom, bbox, bounded, True
    )
    for key in (
        "coeff", "norm_active", "norm_exc", "raw_weight",
        "noise_sigma", "fwhm", "weight_active", "weight_exc",
    ):
        hv, fv = hist[key], receipt[key]
        if key == "coeff":
            assert hv.tobytes() == fv.tobytes()
        elif key in ("raw_weight", "noise_sigma", "fwhm"):
            assert np.array([hv], dtype=np.float64).tobytes() == \
                np.array([fv], dtype=np.float64).tobytes()
        else:
            assert hv == fv, key


def test_unsupported_token_pair_keeps_historical_path(monkeypatch):
    from astropy.wcs import WCS

    h = w = 32
    rgb = np.ones((h, w, 3), dtype=np.float32)
    src_wcs = WCS(naxis=2)
    src_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src_wcs.wcs.crpix = [16.5, 16.5]
    src_wcs.wcs.crval = [210.0, 54.0]
    src_wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    src_wcs.array_shape = (h, w)
    pat = WCS(src_wcs.to_header(relax=True))
    pat.wcs.crpix = [32.5, 32.4]
    pat.array_shape = (h, w)
    header = pat.to_header(relax=True).tostring()
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("u"),
        source_path="u",
        shape_hw=(h, w),
        wcs_header=src_wcs.to_header(relax=True).tostring(),
    )
    monkeypatch.setattr(zph, "_GAUGE_R_FULL", np.ascontiguousarray(rgb))
    monkeypatch.setattr(zph, "_GAUGE_R_SUP", np.ones((h, w), dtype=bool))

    def _must_not_call(*a, **k):
        raise AssertionError("fast seam used for unsupported token")

    monkeypatch.setattr(zph, "_pair_prepare_normalize_sky_mean", _must_not_call)
    task = (
        1, lambda _f: rgb, frame, (0, h, 0, w), header, (h, w),
        "sky_mean", "none", True, None,
    )
    receipt = zph._pair_worker(task)
    assert receipt["norm_active"] in (True, False)
    assert receipt["coeff"].shape == (3, 2)
