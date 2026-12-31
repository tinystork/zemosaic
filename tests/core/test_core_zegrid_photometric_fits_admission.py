"""ZM-550-M3d7l11 — FITS admission through the L9 serial planning budget.

Only the FITS provider preflight is exercised here: synthetic temporary TAN
RGB FITS frames drive ``build_fits_photometric_plan`` and the private
``solve_provider_photometric_plan`` path.  The generic non-FITS provider keeps
the existing conservative ``_estimate_peak_bytes`` preflight.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_cached_pair_runtime as cpruntime
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_plan import (
    plan_sha256,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_serial_budget import (
    estimate_serial_budget,
)

_SEED = 20261230
_SOURCE_GT_BBOX_SEED = 20261231


def _make_tan_rgb_frames(
    folder,
    n=4,
    h=128,
    w=160,
    seed=_SEED,
    *,
    scale_x=0.0008,
    scale_y=0.0008,
    ra_step=0.017,
):
    """Write real temporary TAN RGB FITS files + descriptors."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * ra_step, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-scale_x, 0.0], [0.0, scale_y]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(seed + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(
            ((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))
        ):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"rt{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"rt{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def _fits_solver_kwargs(strategy, canvas):
    if strategy == "global_graph":
        return {"top_k": 6}
    return {
        "zone_step_px": 1024,
        "zone_pad_px": 256,
        "sky_origin_yx": (0, 0),
        "sky_shape_hw": (canvas.height, canvas.width),
    }


def _fixture(tmp_path, *, source_gt_bbox=False):
    if source_gt_bbox:
        descs = _make_tan_rgb_frames(
            tmp_path / "fits",
            n=3,
            h=64,
            w=80,
            seed=_SOURCE_GT_BBOX_SEED,
            scale_x=0.0002,
            scale_y=0.0014,
        )
    else:
        descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(
        descs, canvas, zz._gauge_decode,
    )
    return descs, canvas, provider


def _l9_total(provider, cache_bytes, strategy, canvas):
    bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    shapes = [
        (int(f.shape_hw[0]), int(f.shape_hw[1]))
        for f in provider._frames
    ]
    return estimate_serial_budget(
        bboxes,
        shapes,
        cache_bytes,
        strategy=strategy,
        solver_kwargs=_fits_solver_kwargs(strategy, canvas),
    ).total_bytes


def _forbid_geometry(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError(
            "L9 geometry sweep must not run after the cheap FITS lower-bound "
            "refusal",
        )

    monkeypatch.setattr(zpp, "estimate_serial_budget", _boom)


# ---------------------------------------------------------------------------
# 1. FITS budget uses the L9 total, source>bbox and the full LRU cache term
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_fits_budget_matches_l9_oracle_and_refuses_before_reads(
    tmp_path, monkeypatch, strategy,
):
    descs, canvas, provider = _fixture(tmp_path, source_gt_bbox=True)
    bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    shapes = [tuple(f.shape_hw) for f in descs]
    assert max(h * w for h, w in shapes) > max(
        (b[1] - b[0]) * (b[3] - b[2]) for b in bboxes
    )
    cache_bytes = 123456
    expected = _l9_total(provider, cache_bytes, strategy, canvas)

    read_calls = []
    orig_read_crop = zpp.FitsWcsPhotometricProvider.read_crop

    def spy_read_crop(self, index, bbox):
        read_calls.append((int(index), tuple(int(v) for v in bbox)))
        return orig_read_crop(self, index, bbox)

    monkeypatch.setattr(
        zpp.FitsWcsPhotometricProvider, "read_crop", spy_read_crop,
    )

    cache_creations = []
    orig_cache_init = zpp._LruReadCache.__init__

    def spy_cache_init(self, *args, **kwargs):
        cache_creations.append((args, kwargs))
        return orig_cache_init(self, *args, **kwargs)

    monkeypatch.setattr(zpp._LruReadCache, "__init__", spy_cache_init)

    pair_factory_calls = []

    def spy_pair_factory(**kwargs):
        pair_factory_calls.append(kwargs)
        return lambda pair_count: contextlib.nullcontext(None)

    monkeypatch.setattr(
        ppruntime, "_make_pair_pool_context", spy_pair_factory,
    )

    request = ppruntime.PairPoolRequest(
        2, 2, lambda: 10 ** 13,
    )
    with pytest.raises(MemoryError, match="photometric provider preflight"):
        zpp.build_fits_photometric_plan(
            descs,
            canvas,
            zz._gauge_decode,
            strategy=strategy,
            ram_budget_bytes=expected - 1,
            cache_bytes=cache_bytes,
            _pair_request=request,
        )
    assert read_calls == []
    assert cache_creations == []
    assert pair_factory_calls == []

    # Equality is admitted and reaches at least the first read.
    plan = zpp.build_fits_photometric_plan(
        descs,
        canvas,
        zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=expected,
        cache_bytes=cache_bytes,
    )
    validate_photometric_plan(plan)
    assert read_calls[:len(descs)] == [
        (i, tuple(int(v) for v in provider.bboxes[i]))
        for i in range(len(descs))
    ]
    assert len(read_calls) >= len(descs)
    assert len(cache_creations) == 1


# ---------------------------------------------------------------------------
# 2. Missing / invalid / inconsistent FITS original shapes are refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda p, f, n: setattr(p, "_source_shapes_hw", None), "missing"),
        (
            lambda p, f, n: setattr(p, "_source_shapes_hw", [(0, 160)] * n),
            "positive",
        ),
        (
            lambda p, f, n: setattr(p, "_source_shapes_hw", [(True, 160)] * n),
            "plain ints",
        ),
        (
            lambda p, f, n: setattr(
                p, "_source_shapes_hw", [(128, 161)] * n,
            ),
            "inconsistent",
        ),
    ],
)
def test_fits_missing_invalid_inconsistent_shapes_refused(
    tmp_path, mutate, match,
):
    descs, canvas, provider = _fixture(tmp_path)
    mutate(provider, descs, len(descs))
    with pytest.raises(ValueError, match=match):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=10 ** 9,
            cache_bytes=0,
            top_k=6,
        )


# ---------------------------------------------------------------------------
# 3. Generic non-FITS provider keeps the old quadratic preflight unchanged
# ---------------------------------------------------------------------------

class _StopRead(Exception):
    pass


class _GenericProvider:
    frame_ids = ("a", "b", "c")
    bboxes = ((0, 8, 0, 8),) * 3
    source_shapes_hw = ((8, 8),) * 3

    def __init__(self):
        self.read_calls = []

    def read_crop(self, index, bbox):
        self.read_calls.append((int(index), tuple(int(v) for v in bbox)))
        raise _StopRead


def test_generic_provider_keeps_estimate_peak_bytes_preflight():
    provider = _GenericProvider()
    n = len(provider.frame_ids)
    expected = zpp._estimate_peak_bytes(
        n,
        list(provider.bboxes),
        list(provider.source_shapes_hw),
        0,
        strategy="global_graph",
        solver_kwargs={"top_k": 6},
    )
    with pytest.raises(MemoryError, match="photometric provider preflight"):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=expected - 1,
            cache_bytes=0,
            top_k=6,
        )
    assert provider.read_calls == []

    with pytest.raises(_StopRead):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=expected,
            cache_bytes=0,
            top_k=6,
        )
    assert provider.read_calls == [(0, (0, 8, 0, 8))]


# ---------------------------------------------------------------------------
# 4. Direct and reused pair contexts receive the exact same FITS estimate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_fits_serial_peak_bytes_propagates_to_direct_and_reused_contexts(
    tmp_path, monkeypatch, strategy,
):
    descs, canvas, provider = _fixture(tmp_path)
    expected = _l9_total(provider, 0, strategy, canvas)

    direct_calls = []
    direct_context_calls = []

    def spy_direct_factory(**kwargs):
        direct_calls.append(kwargs["serial_peak_bytes"])

        @contextlib.contextmanager
        def _ctx(pair_count):
            direct_context_calls.append(pair_count)
            yield None

        return _ctx

    monkeypatch.setattr(
        ppruntime, "_make_pair_pool_context", spy_direct_factory,
    )

    request = ppruntime.PairPoolRequest(
        2, 2, lambda: 10 ** 13,
    )
    direct = zpp.build_fits_photometric_plan(
        descs,
        canvas,
        zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=expected,
        cache_bytes=0,
        _pair_request=request,
    )
    validate_photometric_plan(direct)
    assert direct_calls and all(v == expected for v in direct_calls)
    assert len(direct_context_calls) == 1

    reused_factory_calls = []
    cached_context_calls = []

    orig_make_reuse = zpp._make_reuse_pair_pool_context

    def spy_make_reuse(**kwargs):
        reused_factory_calls.append(kwargs["serial_peak_bytes"])
        return orig_make_reuse(**kwargs)

    monkeypatch.setattr(
        zpp, "_make_reuse_pair_pool_context", spy_make_reuse,
    )

    @contextlib.contextmanager
    def fake_cached_context(**kwargs):
        cached_context_calls.append(kwargs["serial_peak_bytes"])
        yield None

    monkeypatch.setattr(
        cpruntime, "cached_pair_pool_context", fake_cached_context,
    )

    reuse = zpp.ProjectionReuseRequest(
        root=tmp_path,
        max_bytes=1024 ** 3,
        reserve_bytes=0,
        legacy_worker_limit=2,
    )
    reused = zpp.build_fits_photometric_plan(
        descs,
        canvas,
        zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=expected,
        cache_bytes=0,
        _pair_request=request,
        _projection_reuse=reuse,
    )
    validate_photometric_plan(reused)
    assert plan_sha256(reused) == plan_sha256(direct)
    assert reused_factory_calls and all(v == expected for v in reused_factory_calls)
    assert cached_context_calls and all(v == expected for v in cached_context_calls)


# ---------------------------------------------------------------------------
# 5. Preflight-only stop for huge identical rectangles (no L9 geometry sweep)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [6833, 20000])
@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_fits_large_identical_rectangles_stop_at_lower_bound(
    monkeypatch, strategy, n,
):
    cache_bytes = 4096
    provider = zpp.FitsWcsPhotometricProvider.__new__(
        zpp.FitsWcsPhotometricProvider,
    )
    shape = (1080, 1920)
    bbox = (0, 1080, 0, 1920)
    provider._frame_ids = [f"f{i}" for i in range(n)]
    provider._bboxes = [bbox] * n
    provider._source_shapes_hw = [shape] * n
    provider._frames = [SimpleNamespace(shape_hw=shape)] * n
    provider._canvas = None
    provider._decode_fn = None
    provider.last_read_breakdown = None
    provider.read_crop = lambda index, bbox: (_ for _ in ()).throw(
        AssertionError("read_crop must not be called on preflight refusal"),
    )
    _forbid_geometry(monkeypatch)

    lower_bound = 2048 * n + cache_bytes
    with pytest.raises(MemoryError, match="photometric provider preflight"):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy=strategy,
            ram_budget_bytes=lower_bound - 1,
            cache_bytes=cache_bytes,
        )


# ---------------------------------------------------------------------------
# 6. Small admitted FITS plans remain exact vs the pre-change baseline SHA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "strategy, expected_sha",
    [
        (
            "global_graph",
            "3ff8496765ce33a018343790aaff63f5298affdeb4795de0fcac68fc0994964a",
        ),
        (
            "hybrid_two_pass",
            "3341da62655ce3fd944e4fc99b1eab8908181804db7134e52aabda57b63f07a4",
        ),
    ],
)
def test_small_admitted_fits_plans_match_baseline(
    tmp_path, strategy, expected_sha,
):
    descs, canvas, _provider = _fixture(tmp_path)
    plan = zpp.build_fits_photometric_plan(
        descs,
        canvas,
        zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=10 ** 9,
        cache_bytes=0,
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == expected_sha


# ---------------------------------------------------------------------------
# 7. Rework-1: exact FITS provenance matches the pool type boundary
# ---------------------------------------------------------------------------

class _ReadSentinel(Exception):
    pass


class _FitsSubclass(zpp.FitsWcsPhotometricProvider):
    pass


def _make_preflight_provider(n, shape, *, cls=None, bbox=None):
    cls = zpp.FitsWcsPhotometricProvider if cls is None else cls
    provider = cls.__new__(cls)
    if bbox is None:
        bbox = (0, shape[0], 0, shape[1])
    provider._frame_ids = [f"f{i}" for i in range(n)]
    provider._bboxes = [bbox] * n
    provider._source_shapes_hw = [shape] * n
    provider._frames = [SimpleNamespace(shape_hw=shape)] * n
    provider._canvas = None
    provider._decode_fn = None
    provider.last_read_breakdown = None
    read_calls = []

    def _read_crop(index, crop_bbox):
        read_calls.append((int(index), tuple(int(v) for v in crop_bbox)))
        raise _ReadSentinel()

    provider.read_crop = _read_crop
    return provider, read_calls


def test_fits_exact_type_only_uses_l9_d2_subclass_stays_generic():
    shape = (8, 8)
    bbox = (0, 8, 0, 8)
    l9 = estimate_serial_budget(
        [bbox], [shape], 0,
        strategy="global_graph",
        solver_kwargs={"top_k": 6},
    ).total_bytes
    old = zpp._estimate_peak_bytes(
        1, [bbox], [shape], 0,
        strategy="global_graph",
        solver_kwargs={"top_k": 6},
    )
    assert (l9, old) == (49160, 49216)
    assert l9 < old

    exact, exact_reads = _make_preflight_provider(1, shape)
    with pytest.raises(_ReadSentinel):
        zpp.solve_provider_photometric_plan(
            exact,
            strategy="global_graph",
            ram_budget_bytes=l9,
            cache_bytes=0,
            top_k=6,
        )
    assert exact_reads == [(0, bbox)]

    subclass, subclass_reads = _make_preflight_provider(
        1, shape, cls=_FitsSubclass,
    )
    with pytest.raises(MemoryError, match="photometric provider preflight"):
        zpp.solve_provider_photometric_plan(
            subclass,
            strategy="global_graph",
            ram_budget_bytes=l9,
            cache_bytes=0,
            top_k=6,
        )
    assert subclass_reads == []


def test_fits_exact_type_only_uses_l9_hybrid_subclass_stays_generic():
    n = 16
    shape = (1080, 1920)
    bbox = (0, 1080, 0, 1920)
    kwargs = {
        "zone_step_px": 1024,
        "zone_pad_px": 256,
        "sky_origin_yx": (0, 0),
        "sky_shape_hw": (1080, 1920),
    }
    l9 = estimate_serial_budget(
        [bbox] * n, [shape] * n, 0,
        strategy="hybrid_two_pass",
        solver_kwargs=kwargs,
    ).total_bytes
    old = zpp._estimate_peak_bytes(
        n, [bbox] * n, [shape] * n, 0,
        strategy="hybrid_two_pass",
        solver_kwargs=kwargs,
    )
    assert (l9, old) == (1216481560, 1228765464)
    assert l9 < old

    exact, exact_reads = _make_preflight_provider(
        n, shape, bbox=bbox,
    )
    with pytest.raises(_ReadSentinel):
        zpp.solve_provider_photometric_plan(
            exact,
            strategy="hybrid_two_pass",
            ram_budget_bytes=l9,
            cache_bytes=0,
            **kwargs,
        )
    assert exact_reads == [(0, bbox)]

    subclass, subclass_reads = _make_preflight_provider(
        n, shape, cls=_FitsSubclass, bbox=bbox,
    )
    with pytest.raises(MemoryError, match="photometric provider preflight"):
        zpp.solve_provider_photometric_plan(
            subclass,
            strategy="hybrid_two_pass",
            ram_budget_bytes=l9,
            cache_bytes=0,
            **kwargs,
        )
    assert subclass_reads == []


@pytest.mark.parametrize(
    "bad_container",
    [
        {(8, 8): "x"},
        8,
        np.array([[8, 8]]),
        "ab",
        b"ab",
    ],
)
def test_fits_invalid_shape_containers_rejected_before_reads_and_cache(
    monkeypatch, bad_container,
):
    provider, read_calls = _make_preflight_provider(1, (8, 8))
    provider._source_shapes_hw = bad_container
    cache_creations = []
    orig_init = zpp._LruReadCache.__init__

    def spy_init(self, *args, **kwargs):
        cache_creations.append((args, kwargs))
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(zpp._LruReadCache, "__init__", spy_init)
    with pytest.raises(ValueError, match="list or tuple"):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=10 ** 9,
            cache_bytes=1024,
            top_k=6,
        )
    assert read_calls == []
    assert cache_creations == []


def test_fits_generator_shape_container_rejected_without_iteration():
    provider, read_calls = _make_preflight_provider(1, (8, 8))
    iterated = []

    def _generator():
        iterated.append("iterated")
        yield (8, 8)

    provider._source_shapes_hw = _generator()
    with pytest.raises(ValueError, match="list or tuple"):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=10 ** 9,
            cache_bytes=0,
            top_k=6,
        )
    assert iterated == []
    assert read_calls == []


@pytest.mark.parametrize("container", [list, tuple])
def test_fits_valid_list_and_tuple_shapes_accepted(container):
    shape = (np.int64(8), np.int32(8))
    provider, read_calls = _make_preflight_provider(1, (8, 8))
    provider._source_shapes_hw = container([shape])
    with pytest.raises(_ReadSentinel):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=49160,
            cache_bytes=0,
            top_k=6,
        )
    assert read_calls == [(0, (0, 8, 0, 8))]


def test_generic_non_fits_provider_shape_behavior_unchanged():
    provider = _GenericProvider()
    expected = zpp._estimate_peak_bytes(
        len(provider.frame_ids),
        list(provider.bboxes),
        list(provider.source_shapes_hw),
        0,
        strategy="global_graph",
        solver_kwargs={"top_k": 6},
    )
    with pytest.raises(MemoryError, match="photometric provider preflight"):
        zpp.solve_provider_photometric_plan(
            provider,
            strategy="global_graph",
            ram_budget_bytes=expected - 1,
            cache_bytes=0,
            top_k=6,
        )
    assert provider.read_calls == []
