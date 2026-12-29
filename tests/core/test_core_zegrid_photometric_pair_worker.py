"""ZM-550-M3d3b — isolated per-pair photometric worker tests.

Covers the frozen M3d3b contract on real synthetic TAN RGB FITS frames:

* ``pack_pair_job`` validation/normalization and exact little-endian packing;
* child-side validation of identity/order, exact provider intersection bbox,
  packed length, zero padding bits and popcount BEFORE any decode/read;
* real ``multiprocessing.get_context("spawn")`` ProcessPoolExecutor execution
  (dedicated initializer) with exact serial provider+kernel bit parity for OFF
  and ON (non-unit distinct per-channel factors via real ``zz._gauge_decode``);
* worker isolation: parent runtime/factors untouched, stale state cleared on
  failed re-init and OFF re-init, uninitialized fail-closed;
* ``None`` kernel rejection, kernel error propagation and temporary-release
  checks (weakrefs).

Only the DEV seed 20261229 is used. No production runtime is activated here.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import multiprocessing as mp
import os
import pickle
import struct
import weakref
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_worker as pw
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_pair_kernel import (
    measure_pair_observation,
)
from zemosaic.core.zegrid.photometric_pair_worker import (
    PairJob,
    PairResult,
    init_pair_worker,
    measure_pair_job,
    pack_pair_job,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers (self-contained, real TAN RGB FITS)
# ---------------------------------------------------------------------------

def _make_tan_rgb_frames(folder: Path, *, n: int = 3, h: int = 64, w: int = 72):
    """Write real temporary CHW RGB TAN FITS frames + descriptors."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(20261229 + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"pw{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"pw{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


@contextlib.contextmanager
def _isolated_worker_state():
    """Save/clear/restore the worker globals and the parent armed factors.

    Product ``init_pair_worker`` is child-only; parent-side unit tests must use
    this guard so the parent runtime is never left mutated.
    """
    saved = (
        pw._WORKER_PROVIDER,
        pw._WORKER_CANVAS,
        pw._WORKER_FRAME_IDS,
        pw._WORKER_BBOXES,
        zz._RELATIVE_PHOTOMETRY_FACTORS,
    )
    pw._WORKER_PROVIDER = None
    pw._WORKER_CANVAS = None
    pw._WORKER_FRAME_IDS = None
    pw._WORKER_BBOXES = None
    zz._arm_relative_photometry_factors(None)
    try:
        yield
    finally:
        (
            pw._WORKER_PROVIDER,
            pw._WORKER_CANVAS,
            pw._WORKER_FRAME_IDS,
            pw._WORKER_BBOXES,
            zz._RELATIVE_PHOTOMETRY_FACTORS,
        ) = saved


def _parent_phot_valid(descs, canvas):
    """Parent-side phot_valid planes + provider bboxes (OFF decode)."""
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(None)
        provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
        masks = []
        for i, bbox in enumerate(provider.bboxes):
            data, valid = provider.read_crop(i, bbox)
            masks.append(
                np.asarray(valid, dtype=bool)
                & np.all(np.isfinite(data), axis=-1)
            )
        bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    return masks, bboxes


def _build_job(descs, canvas):
    """Build one deterministic non-trivial job from parent phot_valid slices."""
    masks, bboxes = _parent_phot_valid(descs, canvas)
    chosen = None
    for u in range(len(bboxes)):
        for v in range(u + 1, len(bboxes)):
            uy0, uy1, ux0, ux1 = bboxes[u]
            vy0, vy1, vx0, vx1 = bboxes[v]
            iy0, iy1 = max(uy0, vy0), min(uy1, vy1)
            ix0, ix1 = max(ux0, vx0), min(ux1, vx1)
            if iy1 <= iy0 or ix1 <= ix0:
                continue
            h, w = iy1 - iy0, ix1 - ix0
            if (h * w) % 8 == 0 or h < 4 or w < 4:
                continue
            base = (
                masks[u][iy0 - uy0:iy1 - uy0, ix0 - ux0:ix1 - ux0]
                & masks[v][iy0 - vy0:iy1 - vy0, ix0 - vx0:ix1 - vx0]
            )
            if int(base.sum()) < 64:
                continue
            yy, xx = np.mgrid[0:h, 0:w]
            # Subset of valid parent pixels, non-contiguous pattern.
            pattern = ((yy + 2 * xx) % 3) != 0
            common = base & pattern
            if int(common.sum()) < 32:
                continue
            if not np.any(base & ~common):
                continue
            chosen = (u, v, (iy0, iy1, ix0, ix1), common, base)
            break
        if chosen is not None:
            break
    assert chosen is not None, "test scene must yield a suitable pair"
    u, v, bbox, common, base = chosen
    h, w = bbox[1] - bbox[0], bbox[3] - bbox[2]
    # Nontrivial packed mask: non-byte-aligned, non-contiguous and a strict
    # subset of the parent valid intersection.
    assert (h * w) % 8 != 0
    assert np.any(base & ~common)
    assert np.count_nonzero(common[:, 1:] != common[:, :-1]) > 0
    n_common = int(np.count_nonzero(common))
    candidate = (n_common, u, v, bbox[0], bbox[1], bbox[2], bbox[3])
    job = pack_pair_job(3, candidate, common)
    return job, u, v, bbox, common, n_common


def _serial_reference(descs, canvas, u, v, bbox, common, n_common, factors):
    """Exact serial provider+kernel reference measured in an isolated parent."""
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(factors)
        provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
        u_data, u_valid = provider.read_crop(u, bbox)
        v_data, v_valid = provider.read_crop(v, bbox)
        obs = measure_pair_observation(u_data, v_data, common, n_common)
        del u_data, u_valid, v_data, v_valid
    return obs


def _assert_obs_exact(got, expected):
    if expected is None:
        assert got is None
        return
    assert got is not None
    got_delta, got_w, got_edge = got
    exp_delta, exp_w, exp_edge = expected
    assert isinstance(got_delta, np.ndarray) and got_delta.dtype == np.float64
    assert isinstance(got_w, np.ndarray) and got_w.dtype == np.float64
    assert got_delta.shape == (3,) and got_w.shape == (3,)
    assert got_delta.tobytes() == np.asarray(exp_delta, dtype=np.float64).tobytes()
    assert got_w.tobytes() == np.asarray(exp_w, dtype=np.float64).tobytes()
    assert struct.pack("<d", float(got_edge)) == struct.pack("<d", float(exp_edge))


def _factors_for(descs):
    out = {}
    for i, f in enumerate(descs):
        a = 1.0 + 0.07 * (i + 1)
        out[f.frame_id.logical_path] = (
            round(a, 4),
            round(0.88 - 0.03 * i, 4),
            round(1.19 + 0.05 * i, 4),
        )
    return out


class _NumpyWeakrefSpy:
    """Delegate numpy while weakref-tracking the mask arrays (no strong refs)."""

    def __init__(self, real):
        self._real = real
        self.refs = {"frombuffer": [], "unpackbits": [], "count_nonzero": []}

    def __getattr__(self, name):
        return getattr(self._real, name)

    def frombuffer(self, *args, **kwargs):
        out = self._real.frombuffer(*args, **kwargs)
        self.refs["frombuffer"].append(weakref.ref(out))
        return out

    def unpackbits(self, *args, **kwargs):
        out = self._real.unpackbits(*args, **kwargs)
        self.refs["unpackbits"].append(weakref.ref(out))
        return out

    def count_nonzero(self, a, *args, **kwargs):
        self.refs["count_nonzero"].append(weakref.ref(a))
        return self._real.count_nonzero(a, *args, **kwargs)


class _NoReadProvider:
    """Fake private provider state: validation must never call read_crop."""

    def __init__(self):
        self.read_calls = 0

    def read_crop(self, index, bbox):
        self.read_calls += 1
        raise AssertionError("read_crop must not be called")


def _install_fake_512_state(provider):
    pw._WORKER_PROVIDER = provider
    pw._WORKER_CANVAS = SimpleNamespace(height=512, width=512)
    pw._WORKER_FRAME_IDS = ("a", "b")
    pw._WORKER_BBOXES = ((0, 512, 0, 512), (0, 512, 0, 512))


def _mask_512_popcount_three():
    mask = np.zeros((512, 512), dtype=bool)
    mask[0, 0] = True
    mask[1, 7] = True
    mask[511, 511] = True
    assert int(np.count_nonzero(mask)) == 3
    packed = np.packbits(
        np.ascontiguousarray(mask, dtype=np.bool_),
        axis=None,
        bitorder="little",
    ).tobytes()
    assert len(packed) == (512 * 512 + 7) // 8 == 32768
    return packed


# ---------------------------------------------------------------------------
# 1. Packing / PairJob validation and exact encoding
# ---------------------------------------------------------------------------

def test_pack_pair_job_normalizes_and_packs_exactly():
    common = np.zeros((3, 5), dtype=bool)
    common[0, 0] = True
    common[1, 2] = True
    common[2, 4] = True
    candidate = (np.int64(3), np.int64(0), np.int64(2),
                 np.int64(10), np.int64(13), np.int64(7), np.int64(12))

    job = pack_pair_job(np.int64(0), candidate, common)

    assert isinstance(job, PairJob)
    assert type(job.ordinal) is int and job.ordinal == 0
    assert type(job.candidate) is tuple
    assert job.candidate == (3, 0, 2, 10, 13, 7, 12)
    assert all(type(v) is int for v in job.candidate)
    assert type(job.common_bits) is bytes
    expected_len = (3 * 5 + 7) // 8
    assert len(job.common_bits) == expected_len
    # Unused padding bits must be zero.
    bits = 3 * 5
    assert bits % 8 != 0
    pad_mask = (~((1 << (bits % 8)) - 1)) & 0xFF
    assert (job.common_bits[-1] & pad_mask) == 0
    # Decodes back to the exact mask in C order, little bit order.
    unpacked = np.unpackbits(
        np.frombuffer(job.common_bits, dtype=np.uint8),
        count=bits, bitorder="little",
    ).reshape(3, 5).astype(bool)
    assert np.array_equal(unpacked, common)
    # Frozen and pickleable round-trip.
    assert pickle.loads(pickle.dumps(job)) == job
    with pytest.raises(dataclasses.FrozenInstanceError):
        job.ordinal = 1


@pytest.mark.parametrize("bad_ordinal", [True, False, -1, 1.5, "0", None])
def test_pack_pair_job_rejects_bad_ordinal(bad_ordinal):
    common = np.zeros((2, 2), dtype=bool)
    common[0, 0] = True
    with pytest.raises(ValueError):
        pack_pair_job(bad_ordinal, (1, 0, 1, 0, 2, 0, 2), common)


@pytest.mark.parametrize("bad_candidate", [
    (1, 0, 1, 0, 2, 0, 2, 9),          # wrong length
    (1, 0, 1, 0, 2, 0),                # short
    (0, 0, 1, 0, 2, 0, 2),             # n_common <= 0
    (1, 1, 1, 0, 2, 0, 2),             # u == v
    (1, 2, 1, 0, 2, 0, 2),             # u > v
    (1, -1, 1, 0, 2, 0, 2),            # u < 0
    (1, 0, 1, 2, 2, 0, 2),             # zero bbox height
    (1, 0, 1, 0, 2, 3, 3),             # zero bbox width
    (True, 0, 1, 0, 2, 0, 2),          # bool n_common
    (1, 0, True, 0, 2, 0, 2),          # bool v
    (1, 0, 1, 0, 2, 0, 2.0),           # float offset
    "not-a-candidate",
])
def test_pack_pair_job_rejects_bad_candidate(bad_candidate):
    common = np.zeros((2, 2), dtype=bool)
    common[0, 0] = True
    with pytest.raises(ValueError):
        pack_pair_job(0, bad_candidate, common)


def test_pack_pair_job_rejects_bad_common():
    common = np.zeros((2, 2), dtype=bool)
    common[0, 0] = True
    cand = (1, 0, 1, 0, 2, 0, 2)

    with pytest.raises(TypeError):
        pack_pair_job(0, cand, [[True, False], [False, False]])
    with pytest.raises(TypeError):
        pack_pair_job(0, cand, np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        pack_pair_job(0, cand, np.zeros((2, 3), dtype=bool))
    with pytest.raises(ValueError):
        pack_pair_job(0, cand, np.zeros((2, 2), dtype=bool))
    two = np.zeros((2, 2), dtype=bool)
    two[0, 0] = two[1, 1] = True
    with pytest.raises(ValueError):
        pack_pair_job(0, cand, two)


# ---------------------------------------------------------------------------
# 2. Child-side job validation (malformed inputs rejected before any read)
# ---------------------------------------------------------------------------

def test_malformed_job_rejected_before_any_read(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, u, v, bbox, common, n_common = _build_job(descs, canvas)

    with _isolated_worker_state():
        init_pair_worker(descs, canvas, None)
        provider = pw._WORKER_PROVIDER
        calls = []
        original = provider.read_crop

        def counting_read(index, crop_bbox):
            calls.append((int(index), tuple(int(x) for x in crop_bbox)))
            return original(index, crop_bbox)

        provider.read_crop = counting_read

        iy0, iy1, ix0, ix1 = bbox
        bits = (iy1 - iy0) * (ix1 - ix0)
        assert bits % 8 != 0

        # Wrong packed byte length.
        bad_len_short = dataclasses.replace(job, common_bits=job.common_bits[:-1])
        with pytest.raises(ValueError, match="length"):
            measure_pair_job(bad_len_short)
        bad_len_long = dataclasses.replace(job, common_bits=job.common_bits + b"\x00")
        with pytest.raises(ValueError, match="length"):
            measure_pair_job(bad_len_long)

        # Non-zero unused padding bit in last byte.
        padded = bytearray(job.common_bits)
        padded[-1] |= 0x80
        pad_mask = (~((1 << (bits % 8)) - 1)) & 0xFF
        assert padded[-1] & pad_mask
        bad_pad = dataclasses.replace(job, common_bits=bytes(padded))
        with pytest.raises(ValueError, match="padding"):
            measure_pair_job(bad_pad)

        # Popcount mismatch (candidate n_common differs from packed mask).
        bad_count = dataclasses.replace(
            job, candidate=(n_common + 1, u, v, iy0, iy1, ix0, ix1),
        )
        with pytest.raises(ValueError, match="popcount"):
            measure_pair_job(bad_count)

        # Malformed job type / ordinal / candidate types.
        with pytest.raises(TypeError, match="PairJob"):
            measure_pair_job(object())
        with pytest.raises(ValueError):
            measure_pair_job(dataclasses.replace(job, ordinal=True))
        with pytest.raises(ValueError):
            measure_pair_job(dataclasses.replace(
                job, candidate=(True, u, v, iy0, iy1, ix0, ix1),
            ))

        # Invalid frame ids/order.
        with pytest.raises(ValueError):
            measure_pair_job(dataclasses.replace(
                job, candidate=(n_common, u, u, iy0, iy1, ix0, ix1),
            ))
        with pytest.raises(ValueError):
            measure_pair_job(dataclasses.replace(
                job, candidate=(n_common, u, len(descs), iy0, iy1, ix0, ix1),
            ))
        with pytest.raises(ValueError):
            measure_pair_job(dataclasses.replace(
                job, candidate=(n_common, v, u, iy0, iy1, ix0, ix1),
            ))

        # Arbitrary sub-box (not the exact certified provider intersection).
        subbox = dataclasses.replace(
            job,
            candidate=(n_common, u, v, iy0 + 1, iy1, ix0, ix1),
            common_bits=b"",
        )
        with pytest.raises(ValueError, match="exact provider intersection"):
            measure_pair_job(subbox)

        # Huge fabricated bbox must be rejected before any unpack attempt.
        huge = dataclasses.replace(
            job,
            candidate=(n_common, u, v, 0, 10**9, 0, 10**9),
            common_bits=b"\x00",
        )
        with pytest.raises(ValueError, match="intersection"):
            measure_pair_job(huge)

        assert calls == [], "malformed jobs must never trigger a read"

        # Sanity: the validated job itself still reads exactly u then v.
        result = measure_pair_job(job)
        assert calls == [(u, bbox), (v, bbox)]
        assert result.ordinal == job.ordinal
        assert result.u == u and result.v == v
        assert result.reads == 2
        assert result.decoded == 2 and result.reprojected == 2


# ---------------------------------------------------------------------------
# 2b. Validation/stream-failure mask retention regressions (weakrefs)
# ---------------------------------------------------------------------------

def test_bad_count_validation_releases_mask_during_exception_retention(monkeypatch):
    job = PairJob(
        ordinal=0,
        candidate=(4, 0, 1, 0, 512, 0, 512),
        common_bits=_mask_512_popcount_three(),
    )
    with _isolated_worker_state():
        provider = _NoReadProvider()
        _install_fake_512_state(provider)
        spy = _NumpyWeakrefSpy(np)
        monkeypatch.setattr(pw, "np", spy)

        captured = None
        retained_tb = None
        try:
            measure_pair_job(job)
        except ValueError as exc:
            captured = exc
            retained_tb = exc.__traceback__

        # Keep the exception AND its traceback alive across collection.
        assert isinstance(captured, ValueError)
        assert "popcount" in str(captured)
        assert retained_tb is not None
        assert captured.__traceback__ is retained_tb
        gc.collect()

        assert provider.read_calls == 0
        assert len(spy.refs["frombuffer"]) == 1
        assert len(spy.refs["unpackbits"]) == 1
        assert len(spy.refs["count_nonzero"]) == 1
        assert all(
            ref() is None
            for refs in spy.refs.values()
            for ref in refs
        ), (
            "packed, unpacked and common arrays must all be dead while the "
            "popcount ValueError and its traceback are retained"
        )


def test_stream_construction_failure_releases_validated_mask(monkeypatch):
    job = PairJob(
        ordinal=0,
        candidate=(3, 0, 1, 0, 512, 0, 512),
        common_bits=_mask_512_popcount_three(),
    )

    class _BoomStream:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("STREAM_BOOM")

    with _isolated_worker_state():
        provider = _NoReadProvider()
        _install_fake_512_state(provider)
        spy = _NumpyWeakrefSpy(np)
        monkeypatch.setattr(pw, "np", spy)
        monkeypatch.setattr(pw, "_ValidatingStream", _BoomStream)

        captured = None
        retained_tb = None
        try:
            measure_pair_job(job)
        except RuntimeError as exc:
            captured = exc
            retained_tb = exc.__traceback__

        # Validated mask must already be released even though stream creation
        # failed after validation and the exception keeps its traceback.
        assert isinstance(captured, RuntimeError)
        assert "STREAM_BOOM" in str(captured)
        assert retained_tb is not None
        assert captured.__traceback__ is retained_tb
        gc.collect()

        assert provider.read_calls == 0
        assert len(spy.refs["frombuffer"]) == 1
        assert len(spy.refs["unpackbits"]) == 1
        assert len(spy.refs["count_nonzero"]) == 1
        assert all(
            ref() is None
            for refs in spy.refs.values()
            for ref in refs
        ), (
            "packed, unpacked and common arrays must all be dead while the "
            "stream-construction exception and its traceback are retained"
        )


# ---------------------------------------------------------------------------
# 3. Worker init: factors, stale state, uninitialized fail-closed
# ---------------------------------------------------------------------------

def test_uninitialized_worker_fails_closed(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, *_ = _build_job(descs, canvas)
    with _isolated_worker_state():
        assert pw._WORKER_PROVIDER is None
        with pytest.raises(RuntimeError, match="not initialized"):
            measure_pair_job(job)


def test_init_validates_factors_and_clears_stale_state(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, *_ = _build_job(descs, canvas)
    factors = _factors_for(descs)
    ids = [f.frame_id.logical_path for f in descs]

    with _isolated_worker_state():
        # Successful ON init arms the factors in the worker only.
        init_pair_worker(descs, canvas, factors)
        assert pw._WORKER_PROVIDER is not None
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is not None
        assert set(zz._RELATIVE_PHOTOMETRY_FACTORS) == set(ids)

        # Missing factor for one descriptor id: rejected, stale state cleared.
        missing = dict(factors)
        missing.pop(ids[0])
        with pytest.raises(ValueError, match="cover every"):
            init_pair_worker(descs, canvas, missing)
        assert pw._WORKER_PROVIDER is None
        assert pw._WORKER_CANVAS is None
        assert pw._WORKER_BBOXES is None
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        with pytest.raises(RuntimeError, match="not initialized"):
            measure_pair_job(job)

        # Extra unknown key rejected and cleared.
        extra = dict(factors)
        extra["not-a-frame.fits"] = (1.0, 1.0, 1.0)
        with pytest.raises(ValueError, match="unknown frame"):
            init_pair_worker(descs, canvas, extra)
        assert pw._WORKER_PROVIDER is None
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None

        # Non-plain mapping type rejected.
        with pytest.raises(TypeError, match="plain dict"):
            init_pair_worker(descs, canvas, list(factors.items()))
        assert pw._WORKER_PROVIDER is None
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None

        # Non-finite / non-positive / malformed triplets rejected and cleared.
        for bad_value in (
            (float("nan"), 1.0, 1.0),
            (1.0, float("inf"), 1.0),
            (1.0, 1.0, 0.0),
            (-1.0, 1.0, 1.0),
            (True, 1.0, 1.0),
        ):
            bad = dict(factors)
            bad[ids[0]] = bad_value
            with pytest.raises((ValueError, TypeError)):
                init_pair_worker(descs, canvas, bad)
            assert pw._WORKER_PROVIDER is None
            assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        bad = dict(factors)
        bad[ids[0]] = (1.0, 1.0)
        with pytest.raises(ValueError):
            init_pair_worker(descs, canvas, bad)
        assert pw._WORKER_PROVIDER is None

        # Duplicate frame ids asserted before constructing the provider.
        dup = list(descs)
        dup[1] = dataclasses.replace(dup[1], frame_id=dup[0].frame_id)
        with pytest.raises(ValueError, match="unique"):
            init_pair_worker(dup, canvas, None)
        assert pw._WORKER_PROVIDER is None
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None

        # OFF re-init disarms stale ON factors and is usable.
        init_pair_worker(descs, canvas, factors)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is not None
        init_pair_worker(descs, canvas, None)
        assert pw._WORKER_PROVIDER is not None
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        result = measure_pair_job(job)
        assert result.reads == 2


# ---------------------------------------------------------------------------
# 4. In-process worker result semantics, None rejection, errors, release
# ---------------------------------------------------------------------------

def test_measure_pair_job_result_semantics_and_release(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, u, v, bbox, common, n_common = _build_job(descs, canvas)
    expected = _serial_reference(descs, canvas, u, v, bbox, common, n_common, None)

    with _isolated_worker_state():
        init_pair_worker(descs, canvas, None)
        provider = pw._WORKER_PROVIDER
        original = provider.read_crop
        live = []
        call_order = []

        def tracking_read(index, crop_bbox):
            call_order.append((int(index), tuple(int(x) for x in crop_bbox)))
            data, valid = original(index, crop_bbox)
            live.append((weakref.ref(data), weakref.ref(valid)))
            return data, valid

        provider.read_crop = tracking_read

        result = measure_pair_job(job)

        assert isinstance(result, PairResult)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.u = 0
        assert result.ordinal == 3
        assert result.u == u and result.v == v
        assert result.pid == os.getpid()
        assert call_order == [(u, bbox), (v, bbox)]
        assert result.reads == 2
        assert result.decoded == 2 and result.reprojected == 2
        for value in (result.read_s, result.decode_s, result.reproject_s,
                      result.stats_s):
            assert isinstance(value, float) and np.isfinite(value) and value >= 0.0
        _assert_obs_exact(result.observation, expected)

        # Result carries no image arrays / masks / provider state: only the
        # tiny float64 RGB vectors.
        assert [f.name for f in dataclasses.fields(PairResult)] == [
            "ordinal", "u", "v", "pid", "observation", "reads", "decoded",
            "reprojected", "read_s", "decode_s", "reproject_s", "stats_s",
        ]
        assert isinstance(result.observation, tuple) and len(result.observation) == 3
        assert result.observation[0].size == 3
        assert result.observation[1].size == 3
        assert isinstance(result.observation[2], float)

        # Temporary crops are released once the call returns.
        gc.collect()
        assert live and all(ref() is None for pair in live for ref in pair)

        # Controlled kernel rejection (None) is preserved.
        import zemosaic.core.zegrid.photometric_pair_worker as pw_mod
        saved_kernel = pw_mod.measure_pair_observation
        try:
            pw_mod.measure_pair_observation = lambda *a, **k: None
            rejected = measure_pair_job(job)
            assert rejected.observation is None
            assert rejected.reads == 2
            assert rejected.decoded == 2 and rejected.reprojected == 2
        finally:
            pw_mod.measure_pair_observation = saved_kernel

        # Kernel/provider errors propagate.
        def boom(*args, **kwargs):
            raise RuntimeError("BOOM_KERNEL")

        try:
            pw_mod.measure_pair_observation = boom
            with pytest.raises(RuntimeError, match="BOOM_KERNEL"):
                measure_pair_job(job)
        finally:
            pw_mod.measure_pair_observation = saved_kernel


# ---------------------------------------------------------------------------
# 5. Real spawn ProcessPoolExecutor: PID, exact parity OFF/ON, parent isolation
# ---------------------------------------------------------------------------

def test_spawn_worker_off_on_parity_and_isolation(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, u, v, bbox, common, n_common = _build_job(descs, canvas)
    factors = _factors_for(descs)

    # Job must be pure metadata/mask bytes (no images over IPC).
    assert isinstance(job, PairJob)
    assert type(job.ordinal) is int
    assert type(job.candidate) is tuple and all(
        type(x) is int for x in job.candidate
    )
    assert type(job.common_bits) is bytes
    assert len(pickle.dumps(job)) < 4096

    serial_off = _serial_reference(
        descs, canvas, u, v, bbox, common, n_common, None,
    )
    serial_on = _serial_reference(
        descs, canvas, u, v, bbox, common, n_common, factors,
    )
    assert serial_on is not None
    assert serial_off is not None
    assert serial_off[0].tobytes() != serial_on[0].tobytes()

    with _isolated_worker_state():
        # Arm a parent sentinel: dedicated children must never touch it.
        sentinel = {f.frame_id.logical_path: (1.5, 1.25, 1.75) for f in descs}
        zz._arm_relative_photometry_factors(sentinel)
        parent_before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
        assert parent_before is not None

        ctx = mp.get_context("spawn")

        # ---- OFF pool -----------------------------------------------------
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=ctx,
            initializer=init_pair_worker,
            initargs=(descs, canvas, None),
        ) as ex:
            worker_pid = ex.submit(os.getpid).result(timeout=60)
            off = ex.submit(measure_pair_job, job).result(timeout=120)

            # Malformed jobs are independently rejected in the child too.
            padded = bytearray(job.common_bits)
            padded[-1] |= 0x80
            bad_pad = dataclasses.replace(job, common_bits=bytes(padded))
            with pytest.raises(ValueError, match="padding"):
                ex.submit(measure_pair_job, bad_pad).result(timeout=60)
            with pytest.raises(ValueError, match="length"):
                ex.submit(
                    measure_pair_job,
                    dataclasses.replace(job, common_bits=job.common_bits[:-1]),
                ).result(timeout=60)
            # Worker process survives the rejected jobs and stays the same PID.
            again = ex.submit(measure_pair_job, job).result(timeout=120)
            assert again.pid == worker_pid

        assert worker_pid != os.getpid()
        assert off.pid == worker_pid
        assert off.ordinal == job.ordinal
        assert off.u == u and off.v == v
        assert off.reads == 2
        assert off.decoded == 2 and off.reprojected == 2
        _assert_obs_exact(off.observation, serial_off)
        # Parent sentinel factors untouched by the child.
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before

        # ---- ON pool (non-unit distinct per-channel factors) --------------
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=ctx,
            initializer=init_pair_worker,
            initargs=(descs, canvas, factors),
        ) as ex:
            on_pid = ex.submit(os.getpid).result(timeout=60)
            on = ex.submit(measure_pair_job, job).result(timeout=120)

        assert on_pid != os.getpid()
        assert on.pid == on_pid
        assert on.ordinal == job.ordinal
        assert on.reads == 2
        assert on.decoded == 2 and on.reprojected == 2
        _assert_obs_exact(on.observation, serial_on)
        # ON differs from OFF with real per-channel factors.
        assert on.observation is not None and off.observation is not None
        assert (
            on.observation[0].tobytes() != off.observation[0].tobytes()
        ) or (
            on.observation[1].tobytes() != off.observation[1].tobytes()
        )
        # Parent sentinel factors still restored/untouched after ON child.
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before
