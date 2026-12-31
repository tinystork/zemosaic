"""ZM-550-M3a — bounded streaming photometric provider + FITS/WCS adapter tests.

Covers the three pre-registered M3a gates:

* ``test_stream_plan_sha256_matches_in_memory`` — the streaming/provider path
  produces a ``PhotometricPlan`` bit-identical (``plan_sha256`` equal) to the
  in-memory oracle, for both strategies, with the read cache disabled and
  enabled.
* ``test_provider_bounded_reads`` — the provider path reads each frame exactly
  once in Step A, reads only pair intersections in Step C, never collects all
  ``N`` planes, refuses an insufficient budget before any read, and returns
  fresh copies.
* ``test_fits_tan_provider`` — the FITS/WCS provider decodes once per read,
  reprojects onto the requested bbox (bit-exact vs the full-canvas reference),
  exposes logical-path IDs, and yields validated plans for both strategies.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic.core.zegrid import execution as zxe
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric as zph
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    solve_hybrid_two_pass_photometric_plan,
)
from zemosaic.core.zegrid.photometric_plan import (
    plan_sha256,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_provider import (
    FitsWcsPhotometricProvider,
    SyntheticFrameProvider,
    _LruReadCache,
    _estimate_peak_bytes,
    build_fits_photometric_plan,
    solve_provider_photometric_plan,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    build_synthetic_rgb_mosaic_scene,
)


# ---------------------------------------------------------------------------
# 1. Streaming parity (bit-identical plan_sha256 vs the in-memory oracle)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_stream_plan_sha256_matches_in_memory(strategy):
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    assert len(scene.frames) == 19
    provider = SyntheticFrameProvider(scene.frames)

    if strategy == "global_graph":
        oracle = solve_global_graph_photometric_plan(scene.frames)
    else:
        oracle = solve_hybrid_two_pass_photometric_plan(scene.frames)
    oracle_sha = plan_sha256(oracle)

    # Same solver kwargs as the oracle (defaults), cache disabled and enabled.
    for cache_bytes in (0, 1_000_000):
        stream = solve_provider_photometric_plan(
            provider,
            strategy=strategy,
            ram_budget_bytes=10_000_000,
            cache_bytes=cache_bytes,
        )
        assert plan_sha256(stream) == oracle_sha


# ---------------------------------------------------------------------------
# 2. Bounded reads
# ---------------------------------------------------------------------------

class _InstrumentedProvider:
    """Trace ``read_crop`` calls and keep weakrefs to the returned data."""

    def __init__(self, frames):
        self._inner = SyntheticFrameProvider(frames)
        self.calls: list[tuple[int, tuple[int, int, int, int]]] = []
        self._live: list[weakref.ReferenceType] = []

    @property
    def frame_ids(self):
        return self._inner.frame_ids

    @property
    def bboxes(self):
        return self._inner.bboxes

    def read_crop(self, index, bbox):
        data, valid = self._inner.read_crop(index, bbox)
        self.calls.append((int(index), tuple(int(v) for v in bbox)))
        self._live.append(weakref.ref(data))
        return data, valid


def test_provider_bounded_reads():
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    provider = _InstrumentedProvider(scene.frames)
    n = len(scene.frames)

    # Insufficient budget is refused before any read.
    with pytest.raises(MemoryError):
        solve_provider_photometric_plan(
            provider, strategy="global_graph", ram_budget_bytes=1, cache_bytes=0,
        )
    assert len(provider.calls) == 0

    plan = solve_provider_photometric_plan(
        provider, strategy="global_graph", ram_budget_bytes=10_000_000, cache_bytes=0,
    )
    validate_photometric_plan(plan)

    bboxes = provider.bboxes

    # Step A: exactly one full-bbox read per frame, in frame order.
    assert provider.calls[:n] == [(i, bboxes[i]) for i in range(n)]

    # Step C: every remaining read is a sub-region (intersection) of its frame's
    # full bbox — never a full-frame reload beyond the pair intersection.
    assert len(provider.calls) > n
    for (idx, bbox) in provider.calls[n:]:
        fy0, fy1, fx0, fx1 = bboxes[idx]
        y0, y1, x0, x1 = bbox
        assert fy0 <= y0 and y1 <= fy1 and fx0 <= x0 and x1 <= fx1

    # No collection of N images: the float32 data copies are released.
    gc.collect()
    alive = sum(1 for r in provider._live if r() is not None)
    assert alive < n


class _PeakTrackingProvider(SyntheticFrameProvider):
    """Record live RGB copies at every read entry, then track the new copy."""

    def __init__(self, frames):
        super().__init__(frames)
        self.entry_live_refs: list[int] = []
        self.entry_live_arrays: list[int] = []
        self._refs: list[weakref.ReferenceType] = []

    def read_crop(self, index, bbox):
        live = [r() for r in self._refs if r() is not None]
        self.entry_live_refs.append(len(live))
        self.entry_live_arrays.append(len({id(a) for a in live}))
        data, valid = super().read_crop(index, bbox)
        self._refs.append(weakref.ref(data))
        return data, valid


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
@pytest.mark.parametrize("cache_bytes", [0, 2**24])
def test_provider_no_retention_peak(strategy, cache_bytes):
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    n = len(scene.frames)
    provider = _PeakTrackingProvider(scene.frames)
    plan = solve_provider_photometric_plan(
        provider,
        strategy=strategy,
        ram_budget_bytes=2**29,
        cache_bytes=cache_bytes,
    )
    validate_photometric_plan(plan)

    # Step A: zero previous RGB copies alive at each of the N reads.
    assert provider.entry_live_arrays[:n] == [0] * n
    assert provider.entry_live_refs[:n] == [0] * n

    # Step C: at most 4 cached payloads + the 2 active pair crops.
    c_peak = max(provider.entry_live_arrays[n:])
    assert c_peak <= 6
    if cache_bytes == 0:
        assert c_peak <= 2


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_provider_step_c_reads_are_exact_intersections(strategy):
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    n = len(scene.frames)
    provider = _InstrumentedProvider(scene.frames)
    plan = solve_provider_photometric_plan(
        provider,
        strategy=strategy,
        ram_budget_bytes=2**29,
        cache_bytes=0,
    )
    validate_photometric_plan(plan)

    bboxes = provider.bboxes
    assert provider.calls[:n] == [(i, bboxes[i]) for i in range(n)]

    # Step-C flow with cache_bytes=0: full support A, pair intersections C,
    # then one full-bbox weight re-read per eligible frame through
    # measure_historical_weight_pass (ascending eligible index order, no
    # cache, no intersection criterion). Eligibility verified in both
    # solvers and photometric_weight_pass.py for this fixture
    # (seed 20261228): support_px > 0 on all frames and no disconnected
    # singleton, so every frame of the scene is eligible in both solvers;
    # no call is truncated or filtered.
    weight_indices = list(range(n))  # verified eligible set of this fixture
    assert weight_indices, "fixture must expose at least one eligible frame"
    weight_suffix = [(i, bboxes[i]) for i in weight_indices]
    assert provider.calls[-len(weight_indices):] == weight_suffix

    # Step C is strictly the middle segment between the Step-A prefix and the
    # weight-re-read suffix.
    c_calls = provider.calls[n:len(provider.calls) - len(weight_indices)]
    assert len(c_calls) > 0
    assert len(c_calls) % 2 == 0
    for k in range(0, len(c_calls), 2):
        (u, bu), (v, bv) = c_calls[k], c_calls[k + 1]
        assert bu == bv
        uy0, uy1, ux0, ux1 = bboxes[u]
        vy0, vy1, vx0, vx1 = bboxes[v]
        expected = (
            max(uy0, vy0), min(uy1, vy1),
            max(ux0, vx0), min(ux1, vx1),
        )
        assert bu == expected


def test_provider_fresh_copies():
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    provider = SyntheticFrameProvider(scene.frames)
    bbox = provider.bboxes[0]
    d1, v1 = provider.read_crop(0, bbox)
    d2, v2 = provider.read_crop(0, bbox)
    assert d1 is not d2
    assert v1 is not v2
    d1[0, 0, 0] = -12345.0
    assert d2[0, 0, 0] != -12345.0  # independent copies


def test_lru_read_cache_bounded():
    class _Fake:
        def __init__(self):
            self.calls = 0

        def read_crop(self, index, bbox):
            self.calls += 1
            h, w = bbox[1] - bbox[0], bbox[3] - bbox[2]
            return np.zeros((h, w, 3), dtype=np.float32), np.zeros((h, w), dtype=bool)

    # Disabled: cache_bytes=0 -> every read hits the provider (never cache
    # without a bound).
    fake = _Fake()
    cache = _LruReadCache(fake, 0)
    cache.read_crop(0, (0, 4, 0, 4))
    cache.read_crop(0, (0, 4, 0, 4))
    assert fake.calls == 2

    # Bounded: total retained bytes never exceed the budget (8*8*3*4 + 8*8 = 832
    # bytes per entry; a 1000-byte budget holds exactly one).
    fake = _Fake()
    cache = _LruReadCache(fake, 1000)
    for i in range(20):
        cache.read_crop(i, (0, 8, 0, 8))
    assert cache._total <= 1000
    assert len(cache._cache) == 1

    # Entry-count bound holds even with an enormous byte budget.
    fake = _Fake()
    cache = _LruReadCache(fake, 10**12)
    for i in range(20):
        cache.read_crop(i, (0, 8, 0, 8))
    assert len(cache._cache) == 4
    assert cache._total <= 4 * 832

    # Views into a larger backing store are copied, never retained via the view.
    backing = np.ones((64, 64, 3), dtype=np.float32)

    class _ViewFake:
        def read_crop(self, index, bbox):
            return backing[:8, :8], np.zeros((8, 8), dtype=bool)

    cache = _LruReadCache(_ViewFake(), 10**6)
    d, v = cache.read_crop(0, (0, 8, 0, 8))
    cached_d, cached_v = cache._cache[(0, (0, 8, 0, 8))]
    assert cached_d.base is None
    assert cached_v.base is None
    assert d.base is None
    assert v.base is None


# ---------------------------------------------------------------------------
# 2b. Conservative preflight (source shape, zones, cache)
# ---------------------------------------------------------------------------

class _SourceShapeSpyProvider(_InstrumentedProvider):
    def __init__(self, frames, shapes):
        super().__init__(frames)
        self._shapes = list(shapes)

    @property
    def source_shapes_hw(self):
        return self._shapes


def test_preflight_source_shape_dominates_small_bbox():
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    n = len(scene.frames)
    provider = _SourceShapeSpyProvider(scene.frames, [(4096, 4096)] * n)
    with pytest.raises(MemoryError):
        solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=300_000_000,
            cache_bytes=0,
        )
    assert provider.calls == []


def test_preflight_hybrid_sky_shape_zones_refused_before_reads():
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    provider = _InstrumentedProvider(scene.frames)
    with pytest.raises(MemoryError):
        solve_provider_photometric_plan(
            provider,
            strategy="hybrid_two_pass",
            ram_budget_bytes=10_000_000,
            cache_bytes=0,
            zone_step_px=16,
            zone_pad_px=0,
            sky_origin_yx=(0, 0),
            sky_shape_hw=(200_000, 200_000),
        )
    assert provider.calls == []


def test_preflight_cache_bytes_counted_in_budget():
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    # A small cache still fits in the 10 MB budget and reads normally.
    provider = _InstrumentedProvider(scene.frames)
    plan = solve_provider_photometric_plan(
        provider,
        strategy="global_graph",
        ram_budget_bytes=10_000_000,
        cache_bytes=1_000_000,
    )
    validate_photometric_plan(plan)
    assert len(provider.calls) > 0

    # A cache that pushes the estimate over the budget is refused before reads.
    provider = _InstrumentedProvider(scene.frames)
    with pytest.raises(MemoryError):
        solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=10_000_000,
            cache_bytes=10_000_000,
        )
    assert provider.calls == []


def test_hybrid_preflight_origin_without_shape():
    bbox = (100000, 100040, 100000, 100040)

    class _FakeProvider:
        frame_ids = ("f0",)
        bboxes = (bbox,)
        source_shapes_hw = ((40, 40),)

        def __init__(self):
            self.read_calls = 0

        def read_crop(self, index, bbox):
            self.read_calls += 1
            raise AssertionError("read_crop must not be called")

    provider = _FakeProvider()
    with pytest.raises(MemoryError):
        solve_provider_photometric_plan(
            provider,
            strategy="hybrid_two_pass",
            ram_budget_bytes=10_000_000,
            cache_bytes=0,
            zone_step_px=16,
            zone_pad_px=0,
            sky_origin_yx=(0, 0),
        )
    assert provider.read_calls == 0

    base_kwargs = {
        "zone_step_px": 16,
        "zone_pad_px": 0,
        "sky_origin_yx": (0, 0),
    }
    implicit = _estimate_peak_bytes(
        1, [bbox], [(40, 40)], 0,
        strategy="hybrid_two_pass", solver_kwargs=base_kwargs,
    )
    explicit = _estimate_peak_bytes(
        1, [bbox], [(40, 40)], 0,
        strategy="hybrid_two_pass",
        solver_kwargs={**base_kwargs, "sky_shape_hw": (100040, 100040)},
    )
    assert implicit == explicit == 15_015_338_944


# ---------------------------------------------------------------------------
# 3. FITS/WCS provider
# ---------------------------------------------------------------------------

def _make_fits_frames(tmp_path, n=3, h=40, w=40, ra_step=0.02):
    """Write real temporary FITS files (TAN WCS, shifted in RA) + descriptors."""
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * ra_step, 30.0]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        wcs.array_shape = (h, w)
        hdr = wcs.to_header(relax=True)
        rng = np.random.default_rng(1000 + i)
        data = (1000.0 + 10.0 * rng.standard_normal((h, w))).astype(np.float32)
        path = tmp_path / f"f{i}.fits"
        fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"f{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def test_fits_tan_provider(tmp_path):
    descs = _make_fits_frames(tmp_path)
    canvas = zg.build_canvas(descs)

    decode_calls = {"n": 0}

    def decode_fn(f):
        decode_calls["n"] += 1
        d = fits.getdata(f.source_path).astype(np.float32)
        return np.stack([d, d, d], axis=-1)

    provider = FitsWcsPhotometricProvider(descs, canvas, decode_fn)

    # IDs are the stable logical paths.
    assert provider.frame_ids == [f.frame_id.logical_path for f in descs]

    # Crops are bit-exact vs the full-canvas reference projection cropped to the
    # same bbox (plain TAN fast path is exact under the shifted-CRPIX sub-box).
    for i in range(len(descs)):
        chw = zph._decode_to_chw(decode_fn, descs[i])
        rgb_full, geom_full = zxe.reproject_cropped(
            chw, descs[i].wcs(), canvas.wcs(), (canvas.height, canvas.width),
        )
        bbox = provider.bboxes[i]
        y0, y1, x0, x1 = bbox
        data, valid = provider.read_crop(i, bbox)
        assert np.array_equal(data, rgb_full[y0:y1, x0:x1], equal_nan=True)
        assert np.array_equal(valid, geom_full[y0:y1, x0:x1])

    # decode_fn is called exactly once per read (never per channel / pixel).
    decode_calls["n"] = 0
    provider.read_crop(0, provider.bboxes[0])
    assert decode_calls["n"] == 1

    # Plans are validated for both strategies.
    for strategy in ("global_graph", "hybrid_two_pass"):
        plan = build_fits_photometric_plan(
            descs, canvas, decode_fn,
            strategy=strategy, ram_budget_bytes=50_000_000,
        )
        validate_photometric_plan(plan)
        assert plan.strategy == strategy


def _make_fits_rgb_frames(tmp_path, n=3, h=40, w=46, ra_step=0.02):
    """Write real temporary CHW RGB FITS files (distinct channels, TAN WCS)."""
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * ra_step, 30.0 + 0.01 * i]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        yy, xx = np.mgrid[0:h, 0:w]
        rng = np.random.default_rng(5000 + i)
        chw = np.empty((3, h, w), dtype=np.float32)
        chw[0] = (800.0 + 20.0 * xx / w + 5.0 * yy / h
                  + rng.normal(0.0, 2.0, size=(h, w)))
        chw[1] = (1400.0 + 30.0 * yy / h + 7.0 * (xx / w) ** 2
                  + rng.normal(0.0, 3.0, size=(h, w)))
        chw[2] = (2100.0 - 25.0 * xx / w + 11.0 * yy / h
                  + rng.normal(0.0, 4.0, size=(h, w)))
        path = tmp_path / f"rgb{i}.fits"
        fits.PrimaryHDU(
            data=chw.astype(np.float32),
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"rgb{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def test_fits_tan_rgb_provider_decoder_and_intersections(tmp_path):
    descs = _make_fits_rgb_frames(tmp_path)
    canvas = zg.build_canvas(descs)
    factors = np.array([1.07, 0.93, 1.15], dtype=np.float32)
    decode_calls = {"n": 0}

    def decode_fn(f):
        decode_calls["n"] += 1
        chw = np.asarray(fits.getdata(f.source_path), dtype=np.float32)
        hwc = np.moveaxis(chw, 0, -1).copy()
        return (hwc * factors[None, None, :]).astype(np.float32)

    provider = FitsWcsPhotometricProvider(descs, canvas, decode_fn)
    assert provider.frame_ids == [f.frame_id.logical_path for f in descs]
    assert provider.source_shapes_hw == [tuple(f.shape_hw) for f in descs]

    refs = []
    for i in range(len(descs)):
        chw_ref = zph._decode_to_chw(decode_fn, descs[i])
        assert not np.array_equal(chw_ref[0], chw_ref[1])
        assert not np.array_equal(chw_ref[1], chw_ref[2])
        rgb_full, geom_full = zxe.reproject_cropped(
            chw_ref, descs[i].wcs(), canvas.wcs(),
            (canvas.height, canvas.width),
        )
        refs.append((rgb_full, geom_full))
        bbox = provider.bboxes[i]
        y0, y1, x0, x1 = bbox
        data, valid = provider.read_crop(i, bbox)
        assert np.array_equal(data, rgb_full[y0:y1, x0:x1], equal_nan=True)
        assert np.array_equal(valid, geom_full[y0:y1, x0:x1])
        assert np.all(np.isnan(data[~valid]))

    # Pairwise intersections are also exact vs the full-canvas reference.
    for i in range(len(descs)):
        for j in range(i + 1, len(descs)):
            bi, bj = provider.bboxes[i], provider.bboxes[j]
            inter = (
                max(bi[0], bj[0]), min(bi[1], bj[1]),
                max(bi[2], bj[2]), min(bi[3], bj[3]),
            )
            if inter[1] <= inter[0] or inter[3] <= inter[2]:
                continue
            y0, y1, x0, x1 = inter
            for idx in (i, j):
                rgb_full, geom_full = refs[idx]
                data, valid = provider.read_crop(idx, inter)
                assert np.array_equal(
                    data, rgb_full[y0:y1, x0:x1], equal_nan=True,
                )
                assert np.array_equal(valid, geom_full[y0:y1, x0:x1])

    # Decoder is applied exactly once per read (non-unit factors included).
    decode_calls["n"] = 0
    provider.read_crop(0, provider.bboxes[0])
    assert decode_calls["n"] == 1

    # Validated plans for both strategies.
    for strategy in ("global_graph", "hybrid_two_pass"):
        plan = build_fits_photometric_plan(
            descs, canvas, decode_fn,
            strategy=strategy, ram_budget_bytes=50_000_000,
        )
        validate_photometric_plan(plan)
        assert plan.strategy == strategy

    # Decoded H/W is checked against the descriptor before reprojection.
    bad = replace(
        descs[0],
        shape_hw=(descs[0].shape_hw[0], descs[0].shape_hw[1] + 3),
    )
    bad_provider = FitsWcsPhotometricProvider([bad], canvas, decode_fn)
    with pytest.raises(ValueError, match="shape"):
        bad_provider.read_crop(0, bad_provider.bboxes[0])
