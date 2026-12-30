"""ZM-550-M3d7b — projection reuse provider tests.

Covers: admission (exact / one-byte-short budget and reserve), direct fallback
with explicit fallback_reason, one underlying call per full frame, cache hits
for pairs/weights, exact crops + masks, stats, no retained arrays, injected
stage OSError vs provider OSError, early partial reads, corrupt/truncated cache
read fail-closed, low free space mid-run, cleanup/teardown, and plan_sha256 /
plan_scientific_dict parity direct vs wrapped for both strategies.

Only two new files are in scope for M3d7b:
src/zemosaic/core/zegrid/photometric_projection_provider.py and this file.
No existing store/test file is modified.
"""

from __future__ import annotations

import gc
import os
import shutil
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid.photometric_plan import (
    plan_sha256,
    plan_scientific_dict,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_provider import (
    FitsWcsPhotometricProvider,
    SyntheticFrameProvider,
    solve_provider_photometric_plan,
)
from zemosaic.core.zegrid.photometric_projection_provider import (
    ProjectionReuseProvider,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    ProjectionStore,
    ProjectionStoreError,
    projection_nbytes,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    build_synthetic_rgb_mosaic_scene,
)

# 20261228 is a registered DEV seed (strict seed policy in the synthetic bench).
SEED = 20261228
RAM_BUDGET = 2 ** 32


def _scene_frames(n=None):
    scene = build_synthetic_rgb_mosaic_scene(seed=SEED)
    return scene, scene.frames if n is None else scene.frames[:n]


def _required_bytes(provider) -> int:
    return sum(projection_nbytes(b) for b in provider.bboxes)


def _make_fits_frames(tmp_path, n=3, h=40, w=40):
    """Small deterministic TAN FITS fixtures (shifted RA, constant CD)."""
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.02, 30.0]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        wcs.array_shape = (h, w)
        hdr = wcs.to_header(relax=True)
        rng = np.random.default_rng(1000 + i)
        data = (1000.0 + 10.0 * rng.standard_normal((h, w))).astype(np.float32)
        path = tmp_path / f"reuse_fits_{i}.fits"
        fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"reuse_fits_{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=hdr.tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


class _CountingProvider:
    """Wrap a provider counting read_crop invocations (weakref-friendly)."""

    def __init__(self, inner):
        self._inner = inner
        self.read_calls = 0
        self.calls: list = []

    @property
    def frame_ids(self):
        return self._inner.frame_ids

    @property
    def bboxes(self):
        return self._inner.bboxes

    @property
    def source_shapes_hw(self):
        return getattr(self._inner, "source_shapes_hw", None)

    def read_crop(self, index, bbox):
        index = int(index)
        bbox = tuple(int(v) for v in bbox)
        self.read_calls += 1
        self.calls.append((index, bbox))
        return self._inner.read_crop(index, bbox)


# ---------------------------------------------------------------------------
# Construction and admission
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_kwargs", [
    {"max_bytes": True, "reserve_bytes": 0},
    {"max_bytes": -1, "reserve_bytes": 0},
    {"max_bytes": 10, "reserve_bytes": True},
    {"max_bytes": 10, "reserve_bytes": -1},
    {"max_bytes": 1.5, "reserve_bytes": 0},
    {"max_bytes": 10, "reserve_bytes": "x"},
])
def test_constructor_rejects_bad_budgets(tmp_path, bad_kwargs):
    _, frames = _scene_frames(2)
    with pytest.raises(ValueError):
        ProjectionReuseProvider(
            SyntheticFrameProvider(frames), root=tmp_path, **bad_kwargs,
        )


def test_constructor_rejects_missing_root():
    with pytest.raises(ValueError):
        ProjectionReuseProvider(
            SyntheticFrameProvider([]),
            root="/nonexistent/root/xyz", max_bytes=10, reserve_bytes=0,
        )


def test_admission_exact_budget_stages_everything(tmp_path):
    _, frames = _scene_frames(4)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    assert required > 0
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        assert wrapped.is_admitted
        assert wrapped.fallback_reason is None
        assert wrapped.required_bytes == required
        for i in range(len(frames)):
            full = inner.bboxes[i]
            d1, v1 = wrapped.read_crop(i, full)
            d2, v2 = inner.read_crop(i, full)
            assert np.array_equal(d1, d2, equal_nan=True)
            assert np.array_equal(v1, v2)
        assert len(wrapped.refs) == len(frames)
        assert all(r is not None for r in wrapped.refs)
        assert all(isinstance(r, ProjectionRef) for r in wrapped.refs)
        assert wrapped.staged_bytes == required
        assert wrapped.direct_reads == len(frames)
        assert wrapped.cache_hits == 0


def test_admission_one_byte_short_budget(tmp_path):
    _, frames = _scene_frames(4)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required - 1, reserve_bytes=0,
    ) as wrapped:
        assert not wrapped.is_admitted
        assert wrapped.fallback_reason is not None
        assert "required_bytes" in wrapped.fallback_reason
        assert "max_bytes" in wrapped.fallback_reason
        assert wrapped.refs == (None,) * len(frames)
        assert wrapped.staged_bytes == 0
        for i in range(len(frames)):
            full = inner.bboxes[i]
            d1, v1 = wrapped.read_crop(i, full)
            d2, v2 = inner.read_crop(i, full)
            assert np.array_equal(d1, d2, equal_nan=True)
            assert np.array_equal(v1, v2)
        assert wrapped.direct_reads == len(frames)
        assert wrapped.cache_hits == 0
        plan_wrapped = solve_provider_photometric_plan(
            wrapped, strategy="global_graph",
            ram_budget_bytes=RAM_BUDGET, cache_bytes=0,
        )
    plan_direct = solve_provider_photometric_plan(
        inner, strategy="global_graph",
        ram_budget_bytes=RAM_BUDGET, cache_bytes=0,
    )
    validate_photometric_plan(plan_wrapped)
    assert plan_sha256(plan_wrapped) == plan_sha256(plan_direct)
    assert plan_scientific_dict(plan_wrapped) == plan_scientific_dict(plan_direct)
    # fallback mode: every read, including Step C intersections, is direct.
    assert wrapped.cache_hits == 0
    assert wrapped.direct_reads > len(frames)


def test_admission_reserve_one_byte_short_refused(tmp_path, monkeypatch):
    _, frames = _scene_frames(4)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    reserve = 1

    def fake_disk_usage(path):
        return SimpleNamespace(free=required + reserve - 1)

    monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=reserve,
    ) as wrapped:
        assert not wrapped.is_admitted
        assert wrapped.fallback_reason is not None
        assert "reserve_bytes" in wrapped.fallback_reason


def test_admission_exact_reserve_admitted(tmp_path, monkeypatch):
    _, frames = _scene_frames(4)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    reserve = 7

    def fake_disk_usage(path):
        return SimpleNamespace(free=required + reserve)

    monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=reserve,
    ) as wrapped:
        assert wrapped.is_admitted
        assert wrapped.fallback_reason is None


# ---------------------------------------------------------------------------
# Disk free recheck mid-run
# ---------------------------------------------------------------------------

def test_low_free_space_mid_run_sticky_fallback(tmp_path, monkeypatch):
    _, frames = _scene_frames(3)
    inner = SyntheticFrameProvider(frames)
    bboxes = inner.bboxes
    required = _required_bytes(inner)
    entry_bytes = [projection_nbytes(b) for b in bboxes]
    reserve = 0

    free_schedule = [
        required + 10 ** 6,   # admission: ok
        10 ** 9,              # stage frame 0: ok
        entry_bytes[1] - 1,   # stage frame 1: not enough -> fallback
    ]
    schedule = iter(free_schedule)
    sentinel = free_schedule[-1]

    def fake_disk_usage(path):
        return SimpleNamespace(free=next(schedule, sentinel))

    monkeypatch.setattr(shutil, "disk_usage", fake_disk_usage)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=reserve,
    ) as wrapped:
        assert wrapped.is_admitted
        assert wrapped.fallback_reason is None

        d0, v0 = wrapped.read_crop(0, bboxes[0])
        d0b, v0b = inner.read_crop(0, bboxes[0])
        assert np.array_equal(d0, d0b, equal_nan=True)
        assert np.array_equal(v0, v0b)
        assert wrapped.refs[0] is not None   # frame 0 staged

        d1, v1 = wrapped.read_crop(1, bboxes[1])
        d1b, v1b = inner.read_crop(1, bboxes[1])
        assert np.array_equal(d1, d1b, equal_nan=True)
        assert np.array_equal(v1, v1b)
        assert wrapped.fallback_reason is not None
        assert "stage" in wrapped.fallback_reason.lower()
        assert all(r is None for r in wrapped.refs)   # invalidated

        # bypass: every later read is direct, no cache hits.
        d0c, v0c = wrapped.read_crop(0, bboxes[0])
        assert np.array_equal(d0c, d0b, equal_nan=True)
        assert wrapped.cache_hits == 0
        assert wrapped.direct_reads == 3


# ---------------------------------------------------------------------------
# Injected stage OSError vs provider OSError
# ---------------------------------------------------------------------------

def test_injected_stage_oserror_sticky_bypass(tmp_path, monkeypatch):
    _, frames = _scene_frames(3)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    real_stage = ProjectionStore.stage
    calls = {"n": 0}

    def failing_stage(store_self, index, bbox, rgb, valid):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("injected stage failure")
        return real_stage(store_self, index, bbox, rgb, valid)

    monkeypatch.setattr(ProjectionStore, "stage", failing_stage)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        assert wrapped.is_admitted
        dir_path = wrapped._store._dir

        d1, v1 = wrapped.read_crop(0, inner.bboxes[0])
        d2, v2 = inner.read_crop(0, inner.bboxes[0])
        assert np.array_equal(d1, d2, equal_nan=True)
        assert np.array_equal(v1, v2)
        assert wrapped.fallback_reason is not None
        assert "injected stage failure" in wrapped.fallback_reason
        assert wrapped.refs == (None, None, None)   # invalidated
        assert wrapped.direct_reads == 1
        assert wrapped.cache_hits == 0

        # no further stage attempts; everything direct.
        wrapped.read_crop(1, inner.bboxes[1])
        wrapped.read_crop(0, inner.bboxes[0])
        assert calls["n"] == 1
        assert wrapped.cache_hits == 0
        assert wrapped.direct_reads == 3
    assert not os.path.isdir(dir_path)   # store cleaned at exit


def test_provider_oserror_propagates_never_swallowed(tmp_path):
    _, frames = _scene_frames(3)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)

    class _BoomProvider:
        def __init__(self, inner):
            self._inner = inner

        @property
        def frame_ids(self):
            return self._inner.frame_ids

        @property
        def bboxes(self):
            return self._inner.bboxes

        @property
        def source_shapes_hw(self):
            return self._inner.source_shapes_hw

        def read_crop(self, index, bbox):
            if int(index) == 1:
                raise OSError("provider read failure")
            return self._inner.read_crop(index, bbox)

    boom = _BoomProvider(inner)
    with ProjectionReuseProvider(
        boom, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        wrapped.read_crop(0, inner.bboxes[0])   # staged
        with pytest.raises(OSError, match="provider read failure"):
            wrapped.read_crop(1, inner.bboxes[1])


# ---------------------------------------------------------------------------
# Early partial reads go direct; once staged everything is a cache hit
# ---------------------------------------------------------------------------

def test_early_partial_before_full_goes_direct(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        full = inner.bboxes[0]
        fy0, fy1, fx0, fx1 = full
        part = (fy0, min(fy0 + 2, fy1), fx0, min(fx0 + 2, fx1))
        assert part[1] > part[0] and part[3] > part[2]

        d1, v1 = wrapped.read_crop(0, part)
        d2, v2 = inner.read_crop(0, part)
        assert np.array_equal(d1, d2, equal_nan=True)
        assert np.array_equal(v1, v2)
        assert wrapped.refs[0] is None      # not marked full, not staged
        assert wrapped.direct_reads == 1
        assert wrapped.cache_hits == 0

        d3, v3 = wrapped.read_crop(0, full)
        assert wrapped.refs[0] is not None
        assert wrapped.direct_reads == 2

        d4, v4 = wrapped.read_crop(0, part)
        assert np.array_equal(d4, d1, equal_nan=True)
        assert np.array_equal(v4, v1)
        assert wrapped.cache_hits == 1
        assert wrapped.last_read_breakdown == {
            "decoded": 0, "decode_s": 0.0,
            "reprojected": 0, "reproject_s": 0.0,
        }


# ---------------------------------------------------------------------------
# Corrupt / truncated cache read: fail closed
# ---------------------------------------------------------------------------

def test_truncated_cache_read_fail_closed(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        wrapped.read_crop(0, inner.bboxes[0])
        ref = wrapped.refs[0]
        assert isinstance(ref, ProjectionRef)
        with open(ref.path, "r+b") as handle:
            handle.truncate(ref.nbytes - 1)
        with pytest.raises(ProjectionStoreError, match="size changed"):
            wrapped.read_crop(0, inner.bboxes[0])
        # fail closed: the ref is not discarded on read errors, so the next
        # read fails again instead of silently falling back to direct.
        assert wrapped.refs[0] is not None


# ---------------------------------------------------------------------------
# Breakdown pass-through and hit zeros
# ---------------------------------------------------------------------------

def test_last_read_breakdown_passthrough_and_hit_zeros(tmp_path):
    descs = _make_fits_frames(tmp_path, n=2)
    canvas = zg.build_canvas(descs)
    decode_calls = {"n": 0}

    def decode_fn(f):
        decode_calls["n"] += 1
        d = fits.getdata(f.source_path).astype(np.float32)
        return np.stack([d, d, d], axis=-1)

    inner = FitsWcsPhotometricProvider(descs, canvas, decode_fn)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        full = inner.bboxes[0]
        d1, v1 = wrapped.read_crop(0, full)
        bd = wrapped.last_read_breakdown
        assert set(bd) == {"decoded", "decode_s", "reprojected", "reproject_s"}
        assert bd["decoded"] == 1 and bd["reprojected"] == 1
        assert isinstance(bd["decode_s"], float)
        assert isinstance(bd["reproject_s"], float)

        d2, v2 = wrapped.read_crop(0, full)
        assert np.array_equal(d1, d2, equal_nan=True)
        assert np.array_equal(v1, v2)
        assert wrapped.last_read_breakdown == {
            "decoded": 0, "decode_s": 0.0,
            "reprojected": 0, "reproject_s": 0.0,
        }
        assert wrapped.cache_hits == 1
        assert wrapped.direct_reads == 1


# ---------------------------------------------------------------------------
# Strict index / bbox validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_index", [True, -1, 5, 2.5, "0"])
def test_read_crop_rejects_bad_index(tmp_path, bad_index):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        with pytest.raises(ValueError):
            wrapped.read_crop(bad_index, inner.bboxes[0])


@pytest.mark.parametrize("bad_bbox", [
    (0.5, 1, 0, 1), (True, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0),
    (0, 1, 0, 1, 2), (0, 1), (-1, 1, 0, 1), (0, 2, 0, 1000),
])
def test_read_crop_rejects_bad_bbox(tmp_path, bad_bbox):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        with pytest.raises(ValueError):
            wrapped.read_crop(0, bad_bbox)


# ---------------------------------------------------------------------------
# Delegation unchanged
# ---------------------------------------------------------------------------

def test_delegation_unchanged(tmp_path):
    _, frames = _scene_frames(3)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        assert list(wrapped.frame_ids) == list(inner.frame_ids)
        assert [tuple(map(int, b)) for b in wrapped.bboxes] == [
            tuple(map(int, b)) for b in inner.bboxes
        ]
        assert list(wrapped.source_shapes_hw) == list(inner.source_shapes_hw)


# ---------------------------------------------------------------------------
# Stats and no retained image arrays
# ---------------------------------------------------------------------------

def test_stats_and_no_retained_arrays(tmp_path):
    _, frames = _scene_frames(4)
    base = SyntheticFrameProvider(frames)
    inner = _CountingProvider(base)
    required = _required_bytes(base)
    n = len(frames)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        for i in range(n):
            wrapped.read_crop(i, base.bboxes[i])
        assert inner.read_calls == n
        assert inner.calls == [(i, base.bboxes[i]) for i in range(n)]
        assert wrapped.direct_reads == n

        for i in range(n):
            fy0, fy1, fx0, fx1 = base.bboxes[i]
            part = (fy0, fy0 + 1, fx0, fx0 + 1)
            assert part[1] > part[0] and part[3] > part[2]
            wrapped.read_crop(i, part)
        assert inner.read_calls == n     # cache hits, no underlying calls
        assert wrapped.cache_hits == n
        assert wrapped.staged_bytes == required
        assert all(r is not None for r in wrapped.refs)

        # No retained image arrays: only ProjectionRefs are held.
        data, valid = wrapped.read_crop(0, base.bboxes[0])
        ref_data = weakref.ref(data)
        ref_valid = weakref.ref(valid)
        del data, valid
        gc.collect()
        assert ref_data() is None
        assert ref_valid() is None


# ---------------------------------------------------------------------------
# Plan parity: direct vs wrapped, both strategies, cache_bytes=0, no pair pool
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_plan_parity_synthetic_direct_vs_wrapped(tmp_path, strategy):
    _, frames = _scene_frames()
    base = SyntheticFrameProvider(frames)
    inner = _CountingProvider(base)
    required = _required_bytes(base)
    n = len(frames)
    assert required > 0
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        plan_wrapped = solve_provider_photometric_plan(
            wrapped, strategy=strategy,
            ram_budget_bytes=RAM_BUDGET, cache_bytes=0,
        )
    plan_direct = solve_provider_photometric_plan(
        base, strategy=strategy,
        ram_budget_bytes=RAM_BUDGET, cache_bytes=0,
    )
    validate_photometric_plan(plan_wrapped)
    assert plan_sha256(plan_wrapped) == plan_sha256(plan_direct)
    assert plan_scientific_dict(plan_wrapped) == plan_scientific_dict(plan_direct)

    # One underlying call per full frame, full reads in frame order.
    assert inner.read_calls == n
    assert inner.calls == [(i, base.bboxes[i]) for i in range(n)]
    # Step C reads are cache hits; stats.
    assert wrapped.cache_hits > 0
    assert wrapped.direct_reads == n
    assert all(r is not None for r in wrapped.refs)
    assert wrapped.staged_bytes == required


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_plan_parity_fits_tan_direct_vs_wrapped(tmp_path, strategy):
    descs = _make_fits_frames(tmp_path, n=3)
    canvas = zg.build_canvas(descs)
    decode_calls = {"n": 0}

    def decode_fn(f):
        decode_calls["n"] += 1
        d = fits.getdata(f.source_path).astype(np.float32)
        return np.stack([d, d, d], axis=-1)

    inner = FitsWcsPhotometricProvider(descs, canvas, decode_fn)
    required = _required_bytes(inner)
    assert required > 0
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        plan_wrapped = solve_provider_photometric_plan(
            wrapped, strategy=strategy,
            ram_budget_bytes=RAM_BUDGET, cache_bytes=0,
        )
        decodes_while_wrapped = decode_calls["n"]
    plan_direct = solve_provider_photometric_plan(
        inner, strategy=strategy,
        ram_budget_bytes=RAM_BUDGET, cache_bytes=0,
    )
    validate_photometric_plan(plan_wrapped)
    assert plan_sha256(plan_wrapped) == plan_sha256(plan_direct)
    assert plan_scientific_dict(plan_wrapped) == plan_scientific_dict(plan_direct)

    # One decode per full frame: no duplicate decode / normalization work.
    assert decodes_while_wrapped == len(descs)
    assert wrapped.direct_reads == len(descs)
    assert wrapped.cache_hits > 0
    assert wrapped.staged_bytes == required


# ---------------------------------------------------------------------------
# Context manager teardown
# ---------------------------------------------------------------------------

def test_context_teardown_removes_store_and_preserves_exceptions(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)

    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        wrapped.read_crop(0, inner.bboxes[0])
        dir_path = wrapped._store._dir
        assert os.path.isdir(dir_path)
    assert not os.path.isdir(dir_path)

    with pytest.raises(RuntimeError, match="body failure"):
        with ProjectionReuseProvider(
            inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
        ) as wrapped:
            wrapped.read_crop(0, inner.bboxes[0])
            dir_path = wrapped._store._dir
            raise RuntimeError("body failure")
    assert not os.path.isdir(dir_path)


# ---------------------------------------------------------------------------
# Rework-1: single-use context, idempotent close, cleanup-failure retry
# ---------------------------------------------------------------------------

import tempfile  # noqa: E402  (appended regression-test helper import)


def test_single_use_nested_enter_rejected(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    with ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as wrapped:
        wrapped.read_crop(0, inner.bboxes[0])
        with pytest.raises(RuntimeError, match="single-use"):
            wrapped.__enter__()


def test_single_use_subsequent_enter_rejected(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    with adapter:
        adapter.read_crop(0, inner.bboxes[0])
    with pytest.raises(RuntimeError, match="single-use"):
        adapter.__enter__()


def test_direct_fallback_context_single_use(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required - 1, reserve_bytes=0,
    )  # admission refused: direct fallback, no store
    with adapter:
        assert adapter.fallback_reason is not None
        adapter.read_crop(0, inner.bboxes[0])  # direct read
    with pytest.raises(RuntimeError, match="single-use"):
        adapter.__enter__()


def test_post_exit_stats_and_refs_preserved(tmp_path):
    _, frames = _scene_frames(3)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    with adapter:
        adapter.read_crop(0, inner.bboxes[0])
        adapter.read_crop(0, inner.bboxes[0])  # cache hit
    # Post-exit: stats/refs preserved for diagnostics only.
    assert adapter.refs[0] is not None
    assert isinstance(adapter.refs[0], ProjectionRef)
    assert adapter.direct_reads == 1
    assert adapter.cache_hits == 1
    assert adapter.staged_bytes == projection_nbytes(inner.bboxes[0])
    assert adapter.is_admitted is True
    assert adapter.fallback_reason is None
    assert adapter.is_active is False
    # Cache deactivated outside active context: reads go direct, not hits.
    adapter.read_crop(0, inner.bboxes[0])
    assert adapter.cache_hits == 1   # unchanged: outside read was direct
    assert adapter.direct_reads == 2


def test_close_idempotent_and_removes_store(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    with adapter:
        adapter.read_crop(0, inner.bboxes[0])
        dir_path = adapter._store._dir
        assert os.path.isdir(dir_path)
    assert not os.path.isdir(dir_path)
    # Repeated close is harmless after successful teardown.
    adapter.close()
    adapter.close()
    assert adapter.is_closed is True


def test_cleanup_failure_retains_store_for_retry(tmp_path, monkeypatch):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    real_cleanup = tempfile.TemporaryDirectory.cleanup
    cleanup_calls = {"n": 0}

    def failing_cleanup(self):
        cleanup_calls["n"] += 1
        if cleanup_calls["n"] == 1:
            raise PermissionError("simulated cleanup failure")
        return real_cleanup(self)

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", failing_cleanup)

    # cleanup() fails on exit and the error propagates (no body failure).
    with pytest.raises(PermissionError, match="simulated cleanup failure"):
        with adapter:
            adapter.read_crop(0, inner.bboxes[0])
            dir_path = adapter._store._dir
            assert os.path.isdir(dir_path)
    # cleanup() raised: store retained, not closed, cache deactivated.
    assert adapter._store is not None
    assert adapter.is_closed is False
    assert adapter.is_active is False
    assert os.path.isdir(dir_path)   # directory still present
    assert cleanup_calls["n"] == 1

    # No stale hits/staging while pending: reads go direct.
    adapter.read_crop(0, inner.bboxes[0])
    assert adapter.cache_hits == 0
    assert adapter.direct_reads == 2

    # Explicit retry (cleanup now succeeds) removes the owned directory.
    adapter.close()
    assert adapter.is_closed is True
    assert adapter._store is None
    assert not os.path.isdir(dir_path)
    assert cleanup_calls["n"] == 2


def test_cleanup_failure_body_priority(tmp_path, monkeypatch):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )

    cleanup_calls = {"n": 0}

    def failing_cleanup(self):
        cleanup_calls["n"] += 1
        if cleanup_calls["n"] == 1:
            raise PermissionError("simulated cleanup failure")

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", failing_cleanup)

    with pytest.raises(RuntimeError, match="body failure"):
        with adapter:
            adapter.read_crop(0, inner.bboxes[0])
            raise RuntimeError("body failure")
    # Body error wins; store retained for explicit retry.
    assert adapter._store is not None
    assert adapter.is_closed is False
    assert cleanup_calls["n"] == 1
    adapter.close()   # retry: cleanup now succeeds
    assert adapter.is_closed is True
    assert adapter._store is None
    assert cleanup_calls["n"] == 2


def test_outer_cache_still_works_inner_enter_rejected(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    with adapter:
        adapter.read_crop(0, inner.bboxes[0])
        assert adapter.refs[0] is not None
        # Nested enter rejected while the outer context is active.
        with pytest.raises(RuntimeError, match="single-use"):
            adapter.__enter__()
        # Outer cache still works after the rejected nested enter.
        d1, v1 = adapter.read_crop(0, inner.bboxes[0])
        d2, v2 = inner.read_crop(0, inner.bboxes[0])
        assert np.array_equal(d1, d2, equal_nan=True)
        assert adapter.cache_hits == 1


def test_direct_read_outside_context_allowed(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    with adapter:
        adapter.read_crop(0, inner.bboxes[0])
    # Outside the context: direct reads still allowed, no cache use.
    assert adapter.is_active is False
    d1, v1 = adapter.read_crop(0, inner.bboxes[0])
    d2, v2 = inner.read_crop(0, inner.bboxes[0])
    assert np.array_equal(d1, d2, equal_nan=True)
    assert adapter.cache_hits == 0
    # One direct read inside the context + one direct read outside it.
    assert adapter.direct_reads == 2


# ---------------------------------------------------------------------------
# Rework-2: enter after close is rejected before any probe/allocation
# ---------------------------------------------------------------------------


def test_close_then_enter_rejected_before_probe(tmp_path, monkeypatch):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )

    probe_calls = {"n": 0}

    def counting_disk_usage(path):
        probe_calls["n"] += 1
        return SimpleNamespace(free=10**12)

    monkeypatch.setattr(shutil, "disk_usage", counting_disk_usage)

    # Close without ever entering: no store, no files, becomes closed.
    adapter.close()
    assert adapter.is_closed is True
    assert adapter.is_active is False
    assert adapter._store is None

    # Enter after close must be rejected before any disk probe / allocation.
    with pytest.raises(RuntimeError, match="single-use"):
        adapter.__enter__()
    assert probe_calls["n"] == 0   # no probe happened
    assert not any(
        name.startswith("0000000000") and name.endswith(".proj")
        for name in os.listdir(tmp_path)
    )
    assert adapter.is_closed is True
    assert adapter.is_active is False


def test_close_twice_idempotent_after_exit(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    with adapter:
        adapter.read_crop(0, inner.bboxes[0])
        assert adapter._store is not None
    # Store cleaned on exit.
    assert adapter._store is None
    assert adapter.is_closed is True
    assert adapter.is_active is False
    # Repeated close is harmless.
    adapter.close()
    adapter.close()
    assert adapter.is_closed is True


def test_enter_after_close_inactive_closed_no_store(tmp_path):
    _, frames = _scene_frames(2)
    inner = SyntheticFrameProvider(frames)
    required = _required_bytes(inner)
    adapter = ProjectionReuseProvider(
        inner, root=tmp_path, max_bytes=required, reserve_bytes=0,
    )
    adapter.close()
    assert adapter.is_closed is True
    assert adapter.is_active is False
    assert adapter._store is None
    # Re-entry after close is rejected with no probe and no store.
    with pytest.raises(RuntimeError, match="single-use"):
        adapter.__enter__()
    assert adapter.is_closed is True
    assert adapter.is_active is False
    assert adapter._store is None
    assert not os.listdir(tmp_path)
