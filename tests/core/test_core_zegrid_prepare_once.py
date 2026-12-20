"""ZM-M45-A1 prepare-once bounded mechanism — compact product-path tests.

These tests prove the A1 seam only:
* the actual product WindowedCanonicalProvider drives preparation;
* the real ExternalSpool / exact all-N reducer / rejection sink / pricing run;
* preparation extent (whole Cell or wide bands) is decoupled from reduction
  spatial blocks;
* the seven product planes (and dense rejection mask where tested) are
  bit-exact against the existing canonical engine / old external route;
* exact preparation counts, truthful RAM/disk refusal before materialization,
  unique-attempt interruption/resume and post-commit cleanup contracts.

They do NOT qualify Windows/GPU execution or a full 20 000-image product run.
The N=20 000 case below is an ordered synthetic contributor corpus on a small
spatial domain (bounded CPU), never a heavy real cell.
"""

from __future__ import annotations

import logging
import os
import time
import types
from pathlib import Path

import numpy as np
import pytest

from zemosaic.core.canonical_engine import CanonicalStackRequest, run_canonical_stack
from zemosaic.core.canonical_streaming import FixedNormalization
from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.zegrid import gpu_external as zgx
from zemosaic.core.zegrid import auto_layout as zal
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import gpu as zgpu
from zemosaic.core.zegrid import parallel as zpar
from zemosaic.core.zegrid import ram_contract as rcontract
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink


# ---------------------------------------------------------------------------
# Deterministic synthetic source provider (bit-exact full/window preparation)
# ---------------------------------------------------------------------------

def _gen_frame(i, y0, y1, x0, x1, *, h, w, c, n_mod=17):
    """Absolute-coordinate deterministic RGB frame; windows are exact slices."""
    yy, xx = np.mgrid[y0:y1, x0:x1]
    base = (
        100.0
        + 0.1 * ((int(i) * 13) % 97)
        + yy * 0.9
        + xx * 0.4
    ).astype(np.float32)
    arr = np.empty((int(y1 - y0), int(x1 - x0), int(c)), dtype=np.float32)
    for ch in range(int(c)):
        arr[:, :, ch] = base + ch * 2.0 + ((int(i) * 7 + ch) % 3) * 0.25
    if int(i) % 17 == 2:
        arr[(yy == min(1, h - 1)) & (xx == min(2, w - 1)), :] = np.nan
    if int(i) % 23 == 3:
        arr[(yy == min(3, h - 1)) & (xx == min(4, w - 1)), :] += 15.0
    if int(i) % 29 == 5:
        arr[(yy == min(0, h - 1)) & (xx == min(1, w - 1)), :] -= 12.0
    return arr


def _gen_support(i, y0, y1, x0, x1, *, h, w):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = np.ones((int(y1 - y0), int(x1 - x0)), dtype=bool)
    if int(i) % 11 == 1:
        m &= ~((yy < min(2, h)) & (xx < min(2, w)))
    if int(i) % 31 == 0:
        m &= ~((yy == min(1, h - 1)) & (xx >= max(0, w - 2)))
    return m


def _make_provider(n, h, w, c, *, n_mod=17):
    def prepare(i):
        return (
            _gen_frame(i, 0, h, 0, w, h=h, w=w, c=c, n_mod=n_mod),
            _gen_support(i, 0, h, 0, w, h=h, w=w),
        )

    def prepare_window(i, y0, y1, x0, x1):
        return (
            _gen_frame(i, y0, y1, x0, x1, h=h, w=w, c=c, n_mod=n_mod),
            _gen_support(i, y0, y1, x0, x1, h=h, w=w),
        )

    return WindowedCanonicalProvider(
        prepare, n,
        frame_ids=[f"f{i:05d}" for i in range(n)],
        expected_hw=(h, w),
        prepare_window=prepare_window,
        expected_channels=c,
    )


def _identity_fixed(n, c, *, frame_ids=None, inactive=()):
    coef = np.zeros((n, c, 2), dtype=np.float64)
    coef[:, :, 0] = 1.0
    norm_active = np.ones(n, dtype=bool)
    weight_active = np.ones(n, dtype=bool)
    weights = np.ones(n, dtype=np.float64)
    for idx in inactive:
        norm_active[int(idx)] = False
        weight_active[int(idx)] = False
        weights[int(idx)] = 0.0
    return FixedNormalization(
        reference_index=0,
        coefficients=coef,
        norm_active=norm_active,
        weights=weights,
        weight_active=weight_active,
        exclusions=(),
        frame_ids=(None if frame_ids is None else tuple(frame_ids)),
    )


def _varying_fixed(n, c, *, seed=7, inactive=(), frame_ids=None):
    rng = np.random.default_rng(seed)
    coef = np.zeros((n, c, 2), dtype=np.float64)
    coef[:, :, 0] = 1.0 + 0.01 * rng.standard_normal((n, c))
    coef[:, :, 1] = 0.05 * rng.standard_normal((n, c))
    norm_active = np.ones(n, dtype=bool)
    weight_active = np.ones(n, dtype=bool)
    weights = np.linspace(0.7, 1.0, n).astype(np.float64)
    for idx in inactive:
        norm_active[int(idx)] = False
        weight_active[int(idx)] = False
        weights[int(idx)] = 0.0
    return FixedNormalization(
        reference_index=0,
        coefficients=coef,
        norm_active=norm_active,
        weights=weights,
        weight_active=weight_active,
        exclusions=(),
        frame_ids=(None if frame_ids is None else tuple(frame_ids)),
    )


def _request(n, *, rejection="winsorized_sigma_clip", combine="median",
             taper="footprint", taper_px=1.0, taper_floor=0.0, max_iters=2,
             equalize_rgb=False):
    return CanonicalStackRequest(
        images=[None] * n,
        geometric_support=[None] * n,
        normalization="none",
        weighting="none",
        rejection=rejection,
        combine=combine,
        taper=taper,
        taper_px=taper_px,
        taper_floor=taper_floor,
        backend="cpu",
        equalize_rgb=equalize_rgb,
        max_iters=max_iters,
    )


def _resources(
    h, w, *, source_hw=None, source_roi_hw=None, cache_bytes=0,
    producer_cache_bytes=0,
):
    sh, sw = source_hw if source_hw is not None else (h, w)
    rh, rw = source_roi_hw if source_roi_hw is not None else (h, w)
    return {
        "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(sh), int(sw)],
        "source_roi_hw": [int(rh), int(rw)],
        "provider_cache_bytes": int(cache_bytes),
        "producer_cache_bytes": int(producer_cache_bytes),
    }


def _nan_equal(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return bool(np.array_equal(a, b))


def _assert_seven_planes_equal(a, b):
    assert _nan_equal(a.science, b.science)
    assert _nan_equal(a.estimator_weight_sum, b.estimator_weight_sum)
    assert np.array_equal(a.valid_mask, b.valid_mask)
    assert np.array_equal(a.surviving_sample_count, b.surviving_sample_count)
    assert _nan_equal(a.support_w1, b.support_w1)
    assert _nan_equal(a.support_w2, b.support_w2)
    assert _nan_equal(a.n_eff_support, b.n_eff_support)


class _CountingBombProvider:
    """Minimal provider that records calls and fails if touched."""

    def __init__(self, n, h, w, c):
        self.n_frames = n
        self.height = h
        self.width = w
        self.channels = c
        self.original_mono = (c == 1)
        self.original_ndim = 2 if c == 1 else 3
        self.original_shape = (h, w) if c == 1 else (h, w, c)
        self.frame_ids = tuple(f"bomb{i}" for i in range(n))
        self.calls = 0

    def get_raw_frame(self, i):
        self.calls += 1
        raise AssertionError("provider touched during refused planning")

    def get_tile(self, i, y0, y1, x0, x1):
        self.calls += 1
        raise AssertionError("provider touched during refused planning")

    def close(self):
        pass


class _TrackedProvider:
    """Wrap a real product provider to observe producer frame ownership/order."""

    def __init__(
        self, inner, state, *, owner_idx, delay_by_index=None,
        fail_index=None, fail_first_after=None, hang_first=None,
    ):
        self._inner = inner
        self._state = state
        self.owner_idx = int(owner_idx)
        self.delay_by_index = dict(delay_by_index or {})
        self.fail_index = fail_index
        self.fail_first_after = fail_first_after
        self.hang_first = hang_first
        self.closed = False
        self.prepared = []
        self._first = True

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def get_tile(self, *args, **kwargs):
        index = int(args[0])
        if self.hang_first is not None and self._first:
            time.sleep(float(self.hang_first))
        if self.fail_first_after is not None and self._first:
            time.sleep(float(self.fail_first_after))
            raise RuntimeError("injected producer first-frame failure")
        self._first = False
        delay = self.delay_by_index.get(index)
        if delay:
            time.sleep(float(delay))
        if self.fail_index is not None and index == int(self.fail_index):
            raise RuntimeError("injected producer frame failure")
        result = self._inner.get_tile(*args, **kwargs)
        self.prepared.append(index)
        self._state["prepared"].append((self.owner_idx, index))
        self._state["completion"].append(index)
        return result

    def close(self):
        if not self.closed:
            self.closed = True
            self._state["closes"] += 1
            self._inner.close()


def _make_test_factory(n, h, w, c, state, *, behaviors=None, bomb=None):
    counter = {"idx": 0}

    def factory():
        if bomb is not None:
            bomb["calls"] += 1
            raise AssertionError("producer_factory must not be opened")
        idx = counter["idx"]
        counter["idx"] += 1
        beh = {}
        if behaviors is not None and idx < len(behaviors):
            beh = dict(behaviors[idx] or {})
        provider = _TrackedProvider(
            _make_provider(n, h, w, c), state, owner_idx=idx, **beh
        )
        state["providers"].append(provider)
        state["opens"] += 1
        return provider

    return factory


def _new_producer_state():
    return {
        "providers": [],
        "prepared": [],
        "completion": [],
        "opens": 0,
        "closes": 0,
    }


# ---------------------------------------------------------------------------
# N=20 000 ordered-contributor fixture (deliberately small spatial domain)
# ---------------------------------------------------------------------------

_BIG_N = 20000
_BIG_H = 4
_BIG_W = 5
_BIG_C = 3
_BIG_TAPER_PX = 1.0


@pytest.fixture(scope="module")
def big_case(tmp_path_factory):
    """One bounded N=20 000 corpus + independent canonical-engine oracle."""
    n, h, w, c = _BIG_N, _BIG_H, _BIG_W, _BIG_C
    images = [
        _gen_frame(i, 0, h, 0, w, h=h, w=w, c=c)
        for i in range(n)
    ]
    supports = [
        _gen_support(i, 0, h, 0, w, h=h, w=w)
        for i in range(n)
    ]
    oracle_request = CanonicalStackRequest(
        images=images,
        geometric_support=supports,
        normalization="none",
        weighting="none",
        rejection="winsorized_sigma_clip",
        combine="median",
        taper="footprint",
        taper_px=_BIG_TAPER_PX,
        taper_floor=0.0,
        backend="cpu",
        max_iters=2,
    )
    oracle = run_canonical_stack(oracle_request)
    del images, supports, oracle_request
    fixed = _identity_fixed(
        n, c, frame_ids=[f"f{i:05d}" for i in range(n)]
    )
    request = _request(
        n,
        rejection="winsorized_sigma_clip",
        combine="median",
        taper="footprint",
        taper_px=_BIG_TAPER_PX,
        max_iters=2,
    )
    return {
        "n": n, "h": h, "w": w, "c": c,
        "fixed": fixed,
        "request": request,
        "oracle": oracle,
        "oracle_rejected": int(np.count_nonzero(oracle.rejection_mask)),
    }


class _InterruptingProvider:
    """Wrap a real product provider and fail after ``fail_after`` tile reads."""

    def __init__(self, inner, fail_after):
        self._inner = inner
        self._fail_after = int(fail_after)
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def get_tile(self, *args, **kwargs):
        self.calls += 1
        if self.calls >= self._fail_after:
            raise RuntimeError("injected prepare-once write interruption")
        return self._inner.get_tile(*args, **kwargs)

    def close(self):
        return self._inner.close()


def test_n20000_ordered_prepare_once_oracle_and_interrupted_resume(big_case, tmp_path):
    n, h, w, c = (
        big_case["n"], big_case["h"], big_case["w"], big_case["c"]
    )
    oracle = big_case["oracle"]
    fixed = big_case["fixed"]
    request = big_case["request"]
    spool_root = tmp_path / "external-spool"
    spool_root.mkdir()

    # 1) Interrupted write: a partial extent must be aborted and the attempt
    #    directory removed (no partial spool reuse on the retry).
    interrupted_provider = _InterruptingProvider(
        _make_provider(n, h, w, c), fail_after=3
    )
    with pytest.raises(RuntimeError, match="injected prepare-once write interruption"):
        zext.run_cell_prepare_once_external(
            interrupted_provider, request,
            spool_root=spool_root,
            column_batch=6,
            reduction_block=(2, 3),
            preparation_resources=_resources(h, w),
            ram_budget_bytes=512 * 1024 * 1024,
            free_disk_bytes=512 * 1024 * 1024,
            fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, h, w, c)),
            cell_id="bigcell",
            attempt_id="attempt-interrupted",
        )
    assert not (spool_root / "bigcell" / "attempt-interrupted").exists()
    assert interrupted_provider.calls == 3

    # 2) Resume with a UNIQUE new attempt: full-cell extent, N preparations.
    provider = _make_provider(n, h, w, c)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    runtime, spool_info = {}, {}
    result = zext.run_cell_prepare_once_external(
        provider, request,
        spool_root=spool_root,
        column_batch=6,
        reduction_block=(2, 3),
        preparation_resources=_resources(h, w),
        ram_budget_bytes=512 * 1024 * 1024,
        free_disk_bytes=512 * 1024 * 1024,
        fixed=fixed,
        rejection_sink=sink,
        cell_id="bigcell",
        attempt_id="attempt-resumed",
        prepare_once_out=runtime,
        spool_out=spool_info,
    )
    assert runtime["mode"] == "whole_cell"
    assert runtime["extent_count"] == 1
    assert runtime["preparations"] == n
    assert runtime["expected_preparations"] == n
    assert runtime["preparations_match"] is True
    assert runtime["preparations_by_extent"] == [n]
    assert runtime["reduction_blocks"] == 4
    assert provider.prepared_count == n
    assert spool_info["prepare_once"]["preparations"] == n
    _assert_seven_planes_equal(oracle, result)
    assert result.iterations_used == oracle.iterations_used
    assert result.initial_sample_count == oracle.initial_sample_count
    assert result.rejected_sample_count == oracle.rejected_sample_count
    assert result.low_n_cell_count == oracle.low_n_cell_count
    assert result.degenerate_cell_count == oracle.degenerate_cell_count
    assert sink.true_count == big_case["oracle_rejected"]
    # Success cleanup removed the attempt; no partial staging remains.
    assert not (spool_root / "bigcell" / "attempt-resumed").exists()


def test_n20000_banded_prepare_once_counts_and_oracle(big_case, tmp_path):
    n, h, w, c = (
        big_case["n"], big_case["h"], big_case["w"], big_case["c"]
    )
    oracle = big_case["oracle"]
    spool_root = tmp_path / "external-spool"
    spool_root.mkdir()
    provider = _make_provider(n, h, w, c)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    runtime, spool_info = {}, {}
    result = zext.run_cell_prepare_once_external(
        provider, big_case["request"],
        spool_root=spool_root,
        column_batch=5,
        reduction_block=(3, 3),
        max_extent_rows=2,
        preparation_resources=_resources(h, w),
        ram_budget_bytes=512 * 1024 * 1024,
        free_disk_bytes=512 * 1024 * 1024,
        fixed=big_case["fixed"],
        rejection_sink=sink,
        cell_id="bigcell-band",
        attempt_id="band-attempt",
        prepare_once_out=runtime,
        spool_out=spool_info,
    )
    plan = runtime["plan"]
    assert runtime["mode"] == "banded"
    assert runtime["band_rows"] == 2
    assert runtime["extent_count"] == 2
    assert runtime["preparations"] == n * 2
    assert runtime["expected_preparations"] == n * 2
    assert runtime["preparations_match"] is True
    assert runtime["preparations_by_extent"] == [n, n]
    assert provider.prepared_count == n * 2
    assert plan["base_cell_payload_bytes"] == n * h * w * (4 * c + 4)
    assert plan["cumulative_payload_bytes"] == n * 2 * h * w * (4 * c + 4)
    assert plan["halo_overlap_bytes"] == n * h * w * (4 * c + 4)
    assert plan["amplification"] == pytest.approx(2.0)
    assert plan["disk"]["disk_envelope_bytes"] <= 512 * 1024 * 1024
    assert plan["disk"]["disk_envelope_bytes"] == (
        plan["disk"]["peak_extent_file_bytes"]
        + plan["disk"]["cleanup_margin_bytes"]
        + plan["disk"]["resident_unit_bytes"]
        + plan["disk"]["result_unit_bytes"]
    )
    _assert_seven_planes_equal(oracle, result)
    assert sink.true_count == big_case["oracle_rejected"]
    assert spool_info["prepare_once"]["reduction_blocks"] == 4


def test_n20000_plan_refusals_and_wide_band_selection(tmp_path):
    n, h, w, c, halo = 20000, 12, 5, 3, 2
    rb = (3, 3)
    cb = 6
    huge = 8 * 1024 * 1024 * 1024
    full = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=halo, reduction_block=rb, column_batch=cb,
        ram_budget_bytes=huge, free_disk_bytes=huge,
        resident_unit_bytes=4096, result_unit_bytes=8192,
        preparation_resources=_resources(h, w),
    )
    assert full["refused"] is False
    assert full["mode"] == "whole_cell"
    assert full["extent_count"] == 1
    assert full["expected_preparations"] == n
    assert full["disk"]["disk_envelope_bytes"] == (
        full["disk"]["peak_extent_file_bytes"]
        + full["disk"]["cleanup_margin_bytes"]
        + 4096 + 8192
    )

    # Free disk between the full-cell envelope and smaller band envelopes must
    # choose the widest admitted bands, and still price halo overlap/margins.
    free_band = full["disk"]["disk_envelope_bytes"] - 1
    band = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=halo, reduction_block=rb, column_batch=cb,
        ram_budget_bytes=huge, free_disk_bytes=free_band,
        resident_unit_bytes=4096, result_unit_bytes=8192,
        preparation_resources=_resources(h, w),
    )
    assert band["refused"] is False
    assert band["mode"] == "banded"
    assert band["extent_count"] > 1
    assert band["expected_preparations"] == n * band["extent_count"]
    assert band["disk"]["disk_envelope_bytes"] <= free_band
    assert band["amplification"] > 1.0
    assert band["halo_overlap_bytes"] > 0

    # Disk refusal even for the smallest exact unit.
    disk_refused = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=halo, reduction_block=rb, column_batch=cb,
        ram_budget_bytes=huge, free_disk_bytes=1,
        preparation_resources=_resources(h, w),
    )
    assert disk_refused["refused"] is True
    assert disk_refused["reason"] == "disk_envelope_unavailable"
    assert disk_refused["smallest_unit"]["band_rows"] == 1
    assert disk_refused["smallest_unit"]["disk"]["fits"] is False
    assert disk_refused["smallest_unit"]["amplification"] > 1.0

    # RAM refusal even when disk is plentiful.
    ram_refused = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=halo, reduction_block=rb, column_batch=cb,
        ram_budget_bytes=1, free_disk_bytes=huge,
        preparation_resources=_resources(h, w),
    )
    assert ram_refused["refused"] is True
    assert ram_refused["reason"] == "ram_budget_insufficient"
    assert ram_refused["smallest_unit"]["ram"]["fits"] is False

    # Both refusals in the executor happen BEFORE provider/result/spool work.
    spool_root = tmp_path / "refusal-spool"
    spool_root.mkdir()
    provider = _CountingBombProvider(200, 4, 5, 3)
    request = _request(200)
    with pytest.raises(zext.ExternalBudgetError, match="before materialization"):
        zext.run_cell_prepare_once_external(
            provider, request,
            spool_root=spool_root,
            column_batch=6,
            reduction_block=(2, 2),
            preparation_resources=_resources(4, 5),
            ram_budget_bytes=1,
            free_disk_bytes=huge,
        )
    with pytest.raises(zext.ExternalDiskShortfall, match="before materialization"):
        zext.run_cell_prepare_once_external(
            provider, request,
            spool_root=spool_root,
            column_batch=6,
            reduction_block=(2, 2),
            preparation_resources=_resources(4, 5),
            ram_budget_bytes=huge,
            free_disk_bytes=1,
        )
    assert provider.calls == 0
    assert list(spool_root.iterdir()) == []


def test_small_parity_seams_multiple_blocks_and_determinism(tmp_path):
    n, h, w, c = 12, 9, 7, 3
    fixed = _varying_fixed(
        n, c, seed=11, inactive=(4,),
        frame_ids=[f"f{i:05d}" for i in range(n)],
    )
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.5, taper_floor=0.05, max_iters=2,
    )
    # Old tiled external route with dense mask is the existing-route oracle.
    old_root = tmp_path / "old"
    old_root.mkdir()
    old_provider = _make_provider(n, h, w, c)
    old_result = zext.run_cell_streaming_external(
        old_provider, request,
        tile_size=4, column_batch=5, spool_root=old_root,
        fixed=fixed, rejection_sink=None,
        cell_id="cell", attempt_id="old-a",
    )
    # The historical tiled route re-prepares each frame once per spatial tile
    # (3x2 tiles here); the prepare-once route must not do that.
    assert old_provider.prepared_count == (n - 1) * 6

    # New prepare-once route across reduction block sizes and a banded extent.
    baseline = None
    for reduction_block, max_rows in [
        ((2, 2), None),
        ((4, 3), None),
        ((3, 5), None),
        ((2, 2), 4),
    ]:
        run_root = tmp_path / f"new-{reduction_block[0]}x{reduction_block[1]}-{max_rows}"
        run_root.mkdir()
        provider = _make_provider(n, h, w, c)
        runtime, spool_info = {}, {}
        result = zext.run_cell_prepare_once_external(
            provider, request,
            spool_root=run_root,
            column_batch=5,
            reduction_block=reduction_block,
            max_extent_rows=max_rows,
            preparation_resources=_resources(h, w),
            ram_budget_bytes=256 * 1024 * 1024,
            free_disk_bytes=256 * 1024 * 1024,
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="new-a",
            prepare_once_out=runtime,
            spool_out=spool_info,
        )
        expected_extents = 1 if max_rows is None else 3
        assert runtime["extent_count"] == expected_extents
        assert runtime["preparations"] == n * expected_extents
        assert runtime["preparations_match"] is True
        assert runtime["expected_preparations"] == n * expected_extents
        assert provider.prepared_count == (n - 1) * expected_extents
        _assert_seven_planes_equal(old_result, result)
        assert result.rejection_mask is not None
        assert np.array_equal(old_result.rejection_mask, result.rejection_mask)
        assert result.initial_sample_count == old_result.initial_sample_count
        assert result.rejected_sample_count == old_result.rejected_sample_count
        assert result.iterations_used == old_result.iterations_used
        if baseline is None:
            baseline = result
        else:
            for attr in (
                "science", "estimator_weight_sum", "valid_mask",
                "surviving_sample_count", "support_w1", "support_w2",
                "n_eff_support", "rejection_mask",
            ):
                assert np.array_equal(getattr(baseline, attr), getattr(result, attr))


def test_pipeline_kwargs_refused_before_allocation(tmp_path):
    n, h, w, c = 4, 3, 4, 1
    spool_root = tmp_path / "serial-only"
    spool_root.mkdir()
    provider = _CountingBombProvider(n, h, w, c)
    request = _request(n)
    for extra in (
        {"provider_factory": lambda: None},
        {"preparation_budget": {
            "producer_grant_bytes": 1 << 20, "producers": 2,
        }},
        {"preparation_gate": lambda: {"effective_mode": "auto"}},
    ):
        with pytest.raises(
            zext.CanonicalStackValidationError,
            match="serial preparation only",
        ):
            zext.run_cell_prepare_once_external(
                provider, request,
                spool_root=spool_root,
                column_batch=2,
                reduction_block=(2, 2),
                preparation_resources=_resources(h, w),
                ram_budget_bytes=10 ** 9,
                free_disk_bytes=10 ** 9,
                **extra,
            )
    assert provider.calls == 0
    assert list(spool_root.iterdir()) == []


def test_resource_contract_nonwindowed_banded_and_ram_refusal(tmp_path):
    n, h, w, c = 10, 6, 5, 3
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(
        h, w, source_hw=(10, 9), source_roi_hw=(h, w), cache_bytes=7777
    )
    huge = 8 * 1024 * 1024 * 1024
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 3), column_batch=4,
        max_extent_rows=3,
        ram_budget_bytes=huge, free_disk_bytes=huge,
        preparation_resources=resources,
    )
    assert plan["mode"] == "banded"
    assert plan["extent_count"] == 2
    assert plan["ram"]["provider_window_bytes"] == h * w * (4 * c + 1)
    assert plan["ram"]["metadata_cache_bytes"] >= 2 * 1024 * 1024 + n * 1024
    assert plan["ram"]["provider_cache_bytes"] == 7777
    assert plan["ram"]["preparation_grant_components"][
        "full_frame_decode_bytes"
    ] == 10 * 9 * (3 * 4 + 8 + 4)
    assert plan["ram"]["phases"]["write"] == (
        plan["ram"]["persistent_result_bytes"]
        + 7777
        + plan["ram"]["preparation_grant_peak_bytes"]
    )
    assert plan["ram"]["phases"]["reduce"] == (
        plan["ram"]["persistent_result_bytes"]
        + 7777
        + plan["ram"]["reduce_tile_outputs_bytes"]
        + plan["ram"]["batch_total_bytes"]
    )
    assert plan["ram"]["phases"]["finalize"] == (
        plan["ram"]["persistent_result_bytes"]
        + 7777
        + plan["ram"]["finalize_total_bytes"]
    )

    # Missing/malformed truthful resource contract fails closed before plan.
    for bad_resources, match in (
        (None, "explicit truthful"),
        ({"schema": "bad"}, "unsupported"),
        ({
            "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
            "source_hw": [h, w],
            "source_roi_hw": [h + 1, w],
            "provider_cache_bytes": 0,
        }, "cannot exceed"),
    ):
        with pytest.raises(zext.ExternalBudgetError, match=match):
            zext.plan_prepare_once_extents(
                n_frames=n, height=h, width=w, channels=c,
                halo_px=2, reduction_block=(2, 3), column_batch=4,
                ram_budget_bytes=huge, free_disk_bytes=huge,
                preparation_resources=bad_resources,
            )

    # Constrained RAM refusal is exclusive of the provider/source footprint
    # grant and happens before provider or spool materialization.
    tight = dict(plan["ram"])
    tight.pop("budget_bytes")
    tight.pop("fits")
    tight_budget = int(plan["ram"]["peak_bytes"]) - 1
    refused_plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 3), column_batch=4,
        max_extent_rows=3,
        ram_budget_bytes=tight_budget, free_disk_bytes=huge,
        preparation_resources=resources,
    )
    assert refused_plan["refused"] is True
    assert refused_plan["reason"] == "ram_budget_insufficient"
    spool_root = tmp_path / "nonwindowed"
    spool_root.mkdir()
    bomb = _CountingBombProvider(n, h, w, c)
    with pytest.raises(zext.ExternalBudgetError, match="before materialization"):
        zext.run_cell_prepare_once_external(
            bomb, request,
            spool_root=spool_root,
            column_batch=4,
            reduction_block=(2, 3),
            max_extent_rows=3,
            preparation_resources=resources,
            ram_budget_bytes=tight_budget,
            free_disk_bytes=huge,
        )
    assert bomb.calls == 0
    assert list(spool_root.iterdir()) == []

    # Non-windowed provider (no prepare_window) falls back to full-cell
    # preparation for every band; science is identical and the host model
    # still priced the full patch provider window + explicit cache/grant.
    old_root = tmp_path / "old-full"
    old_root.mkdir()
    def _make_full_provider():
        return WindowedCanonicalProvider(
            lambda i: (
                _gen_frame(i, 0, h, 0, w, h=h, w=w, c=c),
                _gen_support(i, 0, h, 0, w, h=h, w=w),
            ),
            n,
            frame_ids=[f"f{i:05d}" for i in range(n)],
            expected_hw=(h, w),
            expected_channels=c,
        )
    old_result = zext.run_cell_streaming_external(
        _make_full_provider(), request,
        tile_size=None, column_batch=4, spool_root=old_root,
        fixed=fixed, rejection_sink=None,
        cell_id="cell", attempt_id="old",
    )
    run_root = tmp_path / "nonwindowed-run"
    run_root.mkdir()
    provider = _make_full_provider()
    runtime = {}
    result = zext.run_cell_prepare_once_external(
        provider, request,
        spool_root=run_root,
        column_batch=4,
        reduction_block=(2, 3),
        max_extent_rows=3,
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="nonwindowed",
        prepare_once_out=runtime,
    )
    assert runtime["extent_count"] == 2
    assert runtime["preparations"] == n * 2
    assert provider.full_prepared_count == n * 2
    _assert_seven_planes_equal(old_result, result)


def test_f2r_cache_retained_in_reduce_finalize_and_gpu_host_cap():
    # Reduction-dominant, single-extent height (no band fallback). The decoded
    # provider cache is live until outer close(), so it must be priced in
    # write, reduce AND finalize; 310 MB admitted the old write-only model.
    n, h, w, c = 100, 1, 30000, 1
    cache = 12_000_000
    resources = _resources(h, w, cache_bytes=cache)
    common = dict(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=0, reduction_block=None, column_batch=30000,
        free_disk_bytes=10 ** 12, preparation_resources=resources,
    )
    refused = zext.plan_prepare_once_extents(
        ram_budget_bytes=310_000_000, **common
    )
    assert refused["refused"] is True
    assert refused["reason"] == "ram_budget_insufficient"
    assert refused["smallest_unit"]["ram"]["peak_bytes"] == 317_580_000
    assert refused["smallest_unit"]["ram"]["fits"] is False

    accepted = zext.plan_prepare_once_extents(
        ram_budget_bytes=320_000_000, **common
    )
    assert accepted["refused"] is False
    assert accepted["mode"] == "whole_cell"
    ram = accepted["ram"]
    assert ram["phases"]["reduce"] == (
        ram["persistent_result_bytes"] + cache
        + ram["reduce_tile_outputs_bytes"] + ram["batch_total_bytes"]
    )
    assert ram["phases"]["finalize"] == (
        ram["persistent_result_bytes"] + cache + ram["finalize_total_bytes"]
    )
    assert ram["phases"]["write"] == (
        ram["persistent_result_bytes"] + cache
        + ram["preparation_grant_peak_bytes"]
    )
    assert ram["peak_bytes"] == 317_580_000
    assert ram["peak_bytes"] == ram["phases"]["reduce"]
    assert ram["phases"]["reduce"] > (
        ram["persistent_result_bytes"]
        + ram["reduce_tile_outputs_bytes"] + ram["batch_total_bytes"]
    )
    assert ram["phases"]["finalize"] > (
        ram["persistent_result_bytes"] + ram["finalize_total_bytes"]
    )
    assert ram["provider_cache_retained_through"] == [
        "write", "reduce", "finalize"
    ]

    # Reviewer geometry (N=100, 100x100 RGB, huge column_batch, whole reduction
    # block): the corrected whole candidate peak is 316,940,000 B, not
    # 304,940,000 B.
    report_res = _resources(100, 100, cache_bytes=12_000_000)
    report_cand = zext._price_prepare_once_candidate(
        band_rows=100,
        n_frames=100, height=100, width=100, channels=3, halo_px=0,
        reduction_block=None, column_batch=30000,
        ram_budget_bytes=310_000_000, free_disk_bytes=10 ** 12,
        resident_unit_bytes=0, result_unit_bytes=0,
        rejection_sink=True, equalize_rgb=False,
        rejection="winsorized_sigma_clip", combine="mean",
        preparation_resources=zext._normalize_prepare_once_resources(report_res),
    )
    assert report_cand["admitted"] is False
    assert report_cand["ram"]["peak_bytes"] == 316_940_000
    assert report_cand["ram"]["phases"]["reduce"] == 316_940_000
    assert report_cand["ram"]["phases"]["finalize"] == 13_190_000

    # Downstream GPU host-cap binding consumes the corrected peak: a record
    # admitted under the old 304,940,000-like host phase budget (310 MB) is
    # rejected; a wider 320 MB host budget binds cleanly.
    probe = {
        "available": True, "device": "fake0", "cupy_version": "fake",
        "vram_total_bytes": 1024 * 1024 * 1024,
        "vram_free_bytes": 512 * 1024 * 1024,
    }
    def _gpu_record(host_phase):
        return zgx.plan_external_gpu(
            requested=True, probe=probe,
            host_phase_budget_bytes=host_phase,
            host_batch=30000, n_frames=n,
            interior_hw=(h, w), channels=c, tile_size=1,
            cells_in_flight=1, active_scheduler=True,
        )
    rec_tight = _gpu_record(310_000_000)
    assert rec_tight["admitted"] is True
    bind_tight = zext.validate_prepare_once_gpu_admission(
        rec_tight,
        n_frames=n, channels=c,
        actual_positions=30000, actual_interior_hw=(h, w),
        a1_host_peak_bytes=accepted["ram"]["peak_bytes"],
        a1_ram_budget_bytes=320_000_000,
    )
    assert bind_tight["ok"] is False
    assert bind_tight["reason"] == "gpu_admission_host_budget_insufficient"
    rec_wide = _gpu_record(320_000_000)
    assert rec_wide["admitted"] is True
    bind_wide = zext.validate_prepare_once_gpu_admission(
        rec_wide,
        n_frames=n, channels=c,
        actual_positions=30000, actual_interior_hw=(h, w),
        a1_host_peak_bytes=accepted["ram"]["peak_bytes"],
        a1_ram_budget_bytes=320_000_000,
    )
    assert bind_wide["ok"] is True


def test_telemetry_separates_extents_blocks_microblocks_and_is_bounded(tmp_path):
    n, h, w, c = 10, 9, 6, 3
    fixed = _varying_fixed(n, c, seed=17)
    request = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    spool_root = tmp_path / "telemetry"
    spool_root.mkdir()
    runtime, spool_info = {}, {}
    zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=spool_root,
        column_batch=3,
        reduction_block=(1, 2),
        max_extent_rows=4,
        preparation_resources=_resources(h, w),
        ram_budget_bytes=512 * 1024 * 1024,
        free_disk_bytes=512 * 1024 * 1024,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="telemetry",
        prepare_once_out=runtime,
        spool_out=spool_info,
    )
    eb = runtime["executed_batch"]
    assert eb["schema"] == "zemosaic-prepare-once-executed-batch-v1"
    assert eb["requested_column_batch"] == 3
    assert eb["extent_count"] == runtime["extent_count"] == 3
    assert eb["reduction_block_count"] == 27
    assert eb["micro_block_count"] == 54
    assert eb["max_blocks_in_one_reduction_block"] == 2
    assert eb["max_block_positions"] == 3
    assert eb["max_block_interior_hw"] == [1, 2]
    assert eb["rows_per_batch_at_max"] == 1
    assert eb["cols_per_batch_at_max"] == 1
    assert eb["max_reduction_block_interior_hw"] == [1, 2]
    assert eb["distinct_rows_per_batch"] == [1]
    assert eb["distinct_cols_per_batch"] == [1]
    assert eb["distinct_truncated"] is False
    assert "tiles" not in eb
    assert "max_blocks_in_one_tile" not in eb
    assert spool_info["executed_batch"] == eb
    assert runtime["preparation_mode"] == "serial"
    assert "preparation_pipeline" not in spool_info


def test_all_invalid_nan_and_partial_validity_parity(tmp_path):
    n, h, w, c = 9, 6, 5, 3
    fixed = _varying_fixed(n, c, seed=19)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    def _provider():
        def _sup(i, y0, y1, x0, x1):
            m = _gen_support(i, y0, y1, x0, x1, h=h, w=w)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m &= ~((yy == 1) & (xx == 1))
            return m
        def _prep_w(i, y0, y1, x0, x1):
            return (
                _gen_frame(i, y0, y1, x0, x1, h=h, w=w, c=c),
                _sup(i, y0, y1, x0, x1),
            )
        return WindowedCanonicalProvider(
            lambda i: _prep_w(i, 0, h, 0, w), n,
            frame_ids=[f"f{i:05d}" for i in range(n)],
            expected_hw=(h, w),
            prepare_window=_prep_w,
            expected_channels=c,
        )
    old_root = tmp_path / "old-nan"
    old_root.mkdir()
    old_result = zext.run_cell_streaming_external(
        _provider(), request,
        tile_size=3, column_batch=4, spool_root=old_root,
        fixed=fixed, rejection_sink=None,
        cell_id="cell", attempt_id="old",
    )
    new_root = tmp_path / "new-nan"
    new_root.mkdir()
    result = zext.run_cell_prepare_once_external(
        _provider(), request,
        spool_root=new_root,
        column_batch=4,
        reduction_block=(2, 2),
        max_extent_rows=3,
        preparation_resources=_resources(h, w),
        ram_budget_bytes=512 * 1024 * 1024,
        free_disk_bytes=512 * 1024 * 1024,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="nan",
    )
    _assert_seven_planes_equal(old_result, result)
    assert np.array_equal(old_result.rejection_mask, result.rejection_mask)
    assert np.isnan(result.science[1, 1, :]).all()
    assert np.isnan(old_result.science[1, 1, :]).all()
    assert not result.valid_mask[1, 1, :].any()
    assert result.surviving_sample_count[1, 1, :].sum() == 0
    assert result.support_w1[1, 1] == 0.0
    assert result.support_w2[1, 1] == 0.0


def test_gpu_admission_binding_and_logical_fallback(tmp_path, monkeypatch):
    from dataclasses import replace
    n, h, w, c = 8, 4, 5, 3
    fixed = _varying_fixed(n, c, seed=23)
    request_cpu = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    request_gpu = replace(request_cpu, backend="gpu")
    resources = _resources(h, w)
    huge = 8 * 1024 * 1024 * 1024
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 3), column_batch=6,
        ram_budget_bytes=huge, free_disk_bytes=huge,
        preparation_resources=resources,
    )
    max_bh, max_bw = plan["ram"]["block_hw"]
    resolved = zext.resolve_column_batch(
        6, interior_hw=(max_bh, max_bw), channels=c
    )
    positions = int(resolved["batch_positions"])
    probe_small = {
        "available": True, "device": "fake0", "cupy_version": "fake",
        "vram_total_bytes": 1024 * 1024 * 1024,
        "vram_free_bytes": 512 * 1024 * 1024,
    }
    admitted = zgx.plan_external_gpu(
        requested=True,
        probe=probe_small,
        host_phase_budget_bytes=huge,
        host_batch=positions,
        n_frames=n,
        interior_hw=(max_bh, max_bw),
        channels=c,
        tile_size=1,
        cells_in_flight=1,
        active_scheduler=True,
    )
    assert admitted["admitted"] is True
    kwargs = dict(
        n_frames=n, channels=c,
        actual_positions=positions,
        actual_interior_hw=(max_bh, max_bw),
        a1_host_peak_bytes=plan["ram"]["peak_bytes"],
        a1_ram_budget_bytes=huge,
    )
    ok = zext.validate_prepare_once_gpu_admission(admitted, **kwargs)
    assert ok["ok"] is True
    assert ok["reason"] == "gpu_admission_bound"
    assert ok["cap_not_enlarged"] is True
    assert zext.validate_prepare_once_gpu_admission(None, **kwargs)["reason"] == (
        "gpu_admission_missing"
    )
    for bad in ("x", [1], 3, True):
        rec = zext.validate_prepare_once_gpu_admission(bad, **kwargs)
        assert rec["ok"] is False
        assert rec["reason"] == "gpu_admission_invalid_type"
    over_pos = zext.validate_prepare_once_gpu_admission(
        admitted,
        **{**kwargs, "actual_positions": positions + 1},
    )
    assert over_pos["ok"] is False
    assert over_pos["reason"] == "gpu_admission_oversize_microbatch"
    tight_cap = dict(admitted)
    tight_cap["device"] = dict(admitted["device"])
    tight_cap["device"]["block_budget_bytes"] = (
        int(ok["required_block_bytes"]) - 1
    )
    cap_rec = zext.validate_prepare_once_gpu_admission(tight_cap, **kwargs)
    assert cap_rec["ok"] is False
    assert cap_rec["reason"] == "gpu_admission_exceeds_device_cap"
    host_rec = zext.validate_prepare_once_gpu_admission(
        admitted,
        **{**kwargs, "a1_host_peak_bytes": huge + 1,
           "a1_ram_budget_bytes": huge + 2},
    )
    assert host_rec["ok"] is False
    assert host_rec["reason"] == "gpu_admission_host_budget_insufficient"
    frame_rec = zext.validate_prepare_once_gpu_admission(
        {**admitted, "n_frames": n + 1}, **kwargs
    )
    assert frame_rec["ok"] is False
    assert frame_rec["reason"] == "gpu_admission_frames_mismatch"

    # Old CPU oracle.
    old_root = tmp_path / "old-gpu"
    old_root.mkdir()
    old_result = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request_cpu,
        tile_size=None, column_batch=6, spool_root=old_root,
        fixed=fixed, rejection_sink=None,
        cell_id="cell", attempt_id="old",
    )
    orig_resolve = zext._resolve_backend
    monkeypatch.setattr(
        zext, "_resolve_backend",
        lambda backend: (
            "gpu" if str(backend).strip().lower() == "gpu"
            else orig_resolve(backend)
        ),
    )

    # Missing/mismatched admission rejects GPU BEFORE any GPU attempt and
    # records truthful sticky-CPU provenance.
    for admission, expected_reason in (
        (None, "gpu_admission_missing"),
        ("not-a-dict", "gpu_admission_invalid_type"),
        ({**admitted, "batch": {**admitted["batch"],
                                "selected": positions - 1,
                                "positions": positions - 1}},
         "gpu_admission_oversize_microbatch"),
    ):
        run_root = tmp_path / f"gpu-reject-{expected_reason}"
        run_root.mkdir()
        runtime, fallback = {}, {}
        sink = BoundedCountingRejectionSink((n, h, w, c))
        result = zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c), request_gpu,
            spool_root=run_root,
            column_batch=6,
            reduction_block=(2, 3),
            preparation_resources=resources,
            ram_budget_bytes=huge,
            free_disk_bytes=huge,
            fixed=fixed,
            rejection_sink=sink,
            cell_id="cell",
            attempt_id="gpu-reject",
            gpu_probe=probe_small,
            gpu_admission=admission,
            gpu_fallback_out=fallback,
            prepare_once_out=runtime,
        )
        assert runtime["requested_backend"] == "gpu"
        assert runtime["effective_backend"] == "cpu"
        assert runtime["gpu_blocks"] == 0
        assert runtime["cpu_blocks"] > 0
        assert runtime["gpu_admission_binding"]["reason"] == expected_reason
        assert fallback["effective_backend"] == "cpu"
        assert fallback["sticky_cpu"] is True
        assert fallback["device_fallback"] is True
        assert fallback["device_fallback_reason"] == expected_reason
        _assert_seven_planes_equal(old_result, result)
        assert sink.true_count == int(
            np.count_nonzero(old_result.rejection_mask)
        )

    # Valid admission + logical GPU runtime failure: one GPU attempt, sink
    # rollback, sticky CPU for remaining blocks, point-of-use cap not enlarged.
    class _FakeGpuError(RuntimeError):
        pass

    calls = []
    orig_reduce = zext.reduce_spooled_extent_block
    def _fake_reduce(*args, **kwargs):
        if kwargs.get("backend") == "gpu":
            calls.append("gpu")
            raise _FakeGpuError("simulated GPU runtime failure")
        calls.append("cpu")
        return orig_reduce(*args, **kwargs)
    monkeypatch.setattr(zext, "reduce_spooled_extent_block", _fake_reduce)
    monkeypatch.setattr(
        zext, "is_gpu_runtime_error",
        lambda exc: isinstance(exc, _FakeGpuError),
    )
    run_root = tmp_path / "gpu-fallback"
    run_root.mkdir()
    runtime, fallback = {}, {}
    sink = BoundedCountingRejectionSink((n, h, w, c))
    probe_big = {
        "available": True, "device": "fake0", "cupy_version": "fake",
        "vram_total_bytes": 8 * 1024 * 1024 * 1024,
        "vram_free_bytes": 6 * 1024 * 1024 * 1024,
    }
    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request_gpu,
        spool_root=run_root,
        column_batch=6,
        reduction_block=(2, 3),
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=sink,
        cell_id="cell",
        attempt_id="gpu-fallback",
        gpu_probe=probe_big,
        gpu_admission=admitted,
        gpu_fallback_out=fallback,
        prepare_once_out=runtime,
    )
    assert calls.count("gpu") == 1
    assert calls.count("cpu") == runtime["executed_batch"]["reduction_block_count"]
    assert runtime["requested_backend"] == "gpu"
    assert runtime["effective_backend"] == "cpu"
    assert runtime["gpu_admission_binding"]["ok"] is True
    assert fallback["fallback_count"] == 1
    assert fallback["effective_backend"] == "cpu"
    assert fallback["sticky_cpu"] is True
    assert fallback["point_of_use"]["ok"] is True
    assert fallback["point_of_use"]["cap_not_enlarged"] is True
    assert fallback["point_of_use"]["effective_cap_bytes"] == (
        admitted["device"]["budget_bytes"]
    )
    _assert_seven_planes_equal(old_result, result)
    assert sink.true_count == int(
        np.count_nonzero(old_result.rejection_mask)
    )


def test_product_integration_seam_scratch_root_accounting_and_retain(tmp_path, monkeypatch):
    import zemosaic.zemosaic_zegrid_mode as zz

    n, h, w, c = 8, 5, 6, 1
    fixed = _varying_fixed(n, c, seed=5)
    config = types.SimpleNamespace(
        normalization="none", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, taper="footprint", taper_px=1.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2, max_iters=1,
    )
    patch = types.SimpleNamespace(
        patch=types.SimpleNamespace(height=h, width=w), halo_px=2
    )
    old_make = zz._make_cell_provider
    old_extract = zz.za.extract_minitile
    old_resolve_m33 = zz._resolve_m33_preparation_pipeline
    monkeypatch.setattr(
        zz, "_make_cell_provider",
        lambda *args, **kwargs: _make_provider(n, h, w, c),
    )
    monkeypatch.setattr(zz.za, "extract_minitile", lambda patch_, sres: sres)
    try:
        # Existing product route (no option) stays byte-identical.
        root_old = tmp_path / "cache-old"
        spool_old = tmp_path / "external-spool-old"
        spool_old.mkdir()
        info_old = {}
        _, sres_old = zz._run_cell_external(
            root_old, patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(spool_old),
            fixed=fixed, storage_info=info_old,
            cell_id="cell", attempt_id="old",
            required_free_bytes=0,
        )
        assert "prepare_once" not in info_old
        assert "prepare_once" not in info_old["external"]

        # Guarded prepare-once seam: explicit scratch root is the passed
        # spool_root; accounting includes computed result/resident disk units.
        root_new = tmp_path / "cache-new"
        spool_new = tmp_path / "external-spool-new"
        spool_new.mkdir()
        info_new = {}
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline",
            lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("M33 pipeline must be skipped in prepare-once")
            ),
        )
        _, sres_new = zz._run_cell_external(
            root_new, patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(spool_new),
            fixed=fixed, storage_info=info_new,
            cell_id="cell", attempt_id="new-retain",
            required_free_bytes=0,
            retain_for_commit=True,
            prepare_once_options={
                "ram_budget_bytes": 256 * 1024 * 1024,
                "free_disk_bytes": 128 * 1024 * 1024,
                "reduction_block": (2, 3),
                "max_extent_rows": 2,
                "preparation_resources": _resources(h, w),
            },
        )
        po = info_new["external"]["prepare_once"]
        assert po["preparation_mode"] == "serial"
        assert po["mode"] == "banded"
        assert po["extent_count"] == 3
        assert po["preparations"] == n * 3
        assert po["preparations_match"] is True
        disk = po["plan"]["disk"]
        assert disk["result_unit_bytes"] > 0
        assert disk["resident_unit_bytes"] >= 0
        assert disk["disk_envelope_bytes"] == (
            disk["peak_extent_file_bytes"]
            + disk["cleanup_margin_bytes"]
            + disk["resident_unit_bytes"]
            + disk["result_unit_bytes"]
        )
        assert info_new["external_spool"]["prepare_once"]["preparations"] == n * 3
        assert info_new["prepare_once"]["preparations"] == n * 3
        assert "preparation_pipeline" not in info_new["external_spool"]
        assert "preparation_pipeline" not in info_new["external"]
        eb = po["executed_batch"]
        assert eb["schema"] == "zemosaic-prepare-once-executed-batch-v1"
        assert eb["extent_count"] == 3
        assert eb["reduction_block_count"] > 0
        assert eb["micro_block_count"] > 0
        ext = info_new["external"]
        assert ext["column_batch"] == 3
        assert ext["requested_column_batch"] == eb["requested_column_batch"]
        assert ext["effective_column_batch"] == eb["plan_worst_batch_positions"]
        assert ext["executed_column_batch"] == eb["max_block_positions"]
        assert ext["executed_rows_per_batch"] == eb["rows_per_batch_at_max"]
        assert ext["executed_cols_per_batch"] == eb["cols_per_batch_at_max"]
        assert ext["executed_batch_positions"] == eb["max_block_positions"]
        # Proves the published geometry is the A1 actual geometry, not the old
        # tile_size=2 legacy geometry (which would resolve cols=2, positions=2).
        assert ext["executed_cols_per_batch"] == 3
        assert ext["executed_batch_positions"] == 3
        _assert_seven_planes_equal(sres_old.result, sres_new.result)

        # retain_for_commit kept the READY attempt for the caller's durable
        # commit; cleanup_after_commit is the only authority that removes it.
        attempt_dir = spool_new / "cell" / "new-retain"
        assert attempt_dir.is_dir()
        assert (attempt_dir / zext.SPOOL_MANIFEST_NAME).is_file()
        report = zext.cleanup_after_commit(spool_new, "cell")
        assert report["cleaned_committed"] == 1
        assert not attempt_dir.exists()
    finally:
        monkeypatch.setattr(zz, "_make_cell_provider", old_make)
        monkeypatch.setattr(zz.za, "extract_minitile", old_extract)
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline", old_resolve_m33
        )


def test_product_source_context_derives_resource_contract_and_refuses_pipeline(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    n, h, w, c = 8, 5, 6, 3
    fixed = _varying_fixed(n, c, seed=29)
    config = types.SimpleNamespace(
        normalization="none", weighting="none",
        rejection="kappa_sigma", combine="mean",
        reference_index=0, taper="footprint", taper_px=1.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2, max_iters=1,
    )
    patch = types.SimpleNamespace(
        patch=types.SimpleNamespace(height=h, width=w), halo_px=2
    )
    frame = types.SimpleNamespace(shape_hw=(12, 10))
    bounds = types.SimpleNamespace(y0=2, y1=7, x0=1, x1=6)
    source_context = zz._CellSourceContext(
        planned=((frame, bounds),),
        patch_wcs_header="synthetic-header",
        patch_hw=(h, w),
    )
    provider = _make_provider(n, h, w, c)
    provider.source_frame_cache = types.SimpleNamespace(
        enabled=True, frame_bytes=321, n_frames=n
    )
    old_make = zz._make_cell_provider
    old_extract = zz.za.extract_minitile
    old_resolve_m33 = zz._resolve_m33_preparation_pipeline
    monkeypatch.setattr(
        zz, "_make_cell_provider",
        lambda *args, **kwargs: provider,
    )
    monkeypatch.setattr(zz.za, "extract_minitile", lambda patch_, sres: sres)
    monkeypatch.setattr(
        zz, "_resolve_m33_preparation_pipeline",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("M33 pipeline must be skipped in prepare-once")
        ),
    )
    try:
        spool_root = tmp_path / "ctx-spool"
        spool_root.mkdir()
        info = {}
        zz._run_cell_external(
            tmp_path / "cache", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(spool_root),
            fixed=fixed, storage_info=info,
            cell_id="cell", attempt_id="ctx",
            required_free_bytes=0,
            source_context=source_context,
            prepare_once_options={
                "ram_budget_bytes": 256 * 1024 * 1024,
                "free_disk_bytes": 128 * 1024 * 1024,
                "reduction_block": (2, 3),
            },
        )
        resources = info["prepare_once"]["plan"]["preparation_resources"]
        assert resources["source_hw"] == [12, 10]
        assert resources["source_roi_hw"] == [5, 5]
        assert resources["provider_cache_bytes"] == 321 * n
        assert info["prepare_once"]["plan"]["ram"][
            "preparation_grant_components"
        ]["provider_window_bytes"] == h * w * (4 * c + 1)
        assert info["prepare_once"]["plan"]["ram"]["provider_cache_bytes"] == 321 * n

        # Product source_context also derives the A1 independent-provider
        # factory for two-producer opt-in (no M33 grant/pipeline).
        state = _new_producer_state()
        monkeypatch.setattr(
            zz._CellSourceContext, "pipeline_provider_factory",
            lambda self, **kwargs: _make_test_factory(n, h, w, c, state),
        )
        spool_root2 = tmp_path / "ctx-spool-2"
        spool_root2.mkdir()
        info2 = {}
        zz._run_cell_external(
            tmp_path / "cache2", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(spool_root2),
            fixed=fixed, storage_info=info2,
            cell_id="cell", attempt_id="ctx2",
            required_free_bytes=0,
            source_context=source_context,
            prepare_once_options={
                "ram_budget_bytes": 512 * 1024 * 1024,
                "free_disk_bytes": 256 * 1024 * 1024,
                "reduction_block": (2, 3),
                "producers": 2,
                "live_ram_probe": lambda: 8 * 1024 * 1024 * 1024,
                "cpu_count_probe": lambda: 4,
            },
        )
        adm2 = info2["prepare_once"]["producer_admission"]
        assert adm2["effective_producers"] == 2
        assert adm2["fallback"] is False
        assert info2["prepare_once"]["preparation_mode"] == "two_producer"
        assert state["opens"] == 2 * info2["prepare_once"]["extent_count"]
        assert state["closes"] == state["opens"]
        assert all(p.closed for p in state["providers"])

        # Product seam refuses pipeline kwargs in prepare_once options.
        bad_spool = tmp_path / "bad-spool"
        bad_spool.mkdir()
        with pytest.raises(ValueError, match="serial-preparation only"):
            zz._run_cell_external(
                tmp_path / "cache-bad", patch, config, None,
                tile_size=2, column_batch=3,
                spool_root=str(bad_spool),
                fixed=fixed, storage_info={},
                cell_id="cell", attempt_id="bad",
                required_free_bytes=0,
                source_context=source_context,
                prepare_once_options={
                    "ram_budget_bytes": 256 * 1024 * 1024,
                    "free_disk_bytes": 128 * 1024 * 1024,
                    "preparation_budget": {
                        "producer_grant_bytes": 1 << 20, "producers": 2,
                    },
                },
            )
        assert list(bad_spool.iterdir()) == []
    finally:
        monkeypatch.setattr(zz, "_make_cell_provider", old_make)
        monkeypatch.setattr(zz.za, "extract_minitile", old_extract)
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline", old_resolve_m33
        )


def _assert_full_parity(a, b):
    _assert_seven_planes_equal(a, b)
    assert np.array_equal(a.rejection_mask, b.rejection_mask)
    assert a.initial_sample_count == b.initial_sample_count
    assert a.rejected_sample_count == b.rejected_sample_count
    assert a.iterations_used == b.iterations_used
    assert a.low_n_cell_count == b.low_n_cell_count
    assert a.degenerate_cell_count == b.degenerate_cell_count


def test_parallel_two_producers_exact_whole_banded_and_accounting(tmp_path):
    n, h, w, c = 10, 9, 6, 3
    fixed = _varying_fixed(n, c, seed=31)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(
        h, w, cache_bytes=1234, producer_cache_bytes=1111
    )
    huge = 2 * 1024 * 1024 * 1024
    for max_rows in (None, 4):
        serial_root = tmp_path / f"serial-{max_rows}"
        serial_root.mkdir()
        serial_rt = {}
        serial_provider = _make_provider(n, h, w, c)
        serial = zext.run_cell_prepare_once_external(
            serial_provider, request,
            spool_root=serial_root,
            column_batch=4,
            reduction_block=(3, 2),
            max_extent_rows=max_rows,
            preparation_resources=resources,
            ram_budget_bytes=huge,
            free_disk_bytes=huge,
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="serial",
            prepare_once_out=serial_rt,
        )
        extents = int(serial_rt["extent_count"])
        assert serial_provider.prepared_count == n * extents
        assert serial_rt["producer_admission"]["effective_producers"] == 1
        assert serial_rt["preparation_mode"] == "serial"

        par_root = tmp_path / f"parallel-{max_rows}"
        par_root.mkdir()
        state = _new_producer_state()
        factory = _make_test_factory(n, h, w, c, state)
        base_provider = _make_provider(n, h, w, c)
        par_rt, par_spool = {}, {}
        parallel = zext.run_cell_prepare_once_external(
            base_provider, request,
            spool_root=par_root,
            column_batch=4,
            reduction_block=(3, 2),
            max_extent_rows=max_rows,
            preparation_resources=resources,
            producers=2,
            producer_factory=factory,
            live_ram_probe=lambda: huge,
            cpu_count_probe=lambda: 4,
            ram_budget_bytes=huge,
            free_disk_bytes=huge,
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="parallel",
            prepare_once_out=par_rt,
            spool_out=par_spool,
        )
        _assert_full_parity(serial, parallel)
        assert base_provider.prepared_count == 0
        plan = par_rt["plan"]
        assert plan["mode"] == serial_rt["plan"]["mode"]
        assert plan["extent_count"] == extents
        assert par_rt["preparation_mode"] == "two_producer"
        adm = par_rt["producer_admission"]
        assert adm["requested_producers"] == 2
        assert adm["effective_producers"] == 2
        assert adm["fallback"] is False
        assert adm["reason"] == "two_producer_ram_and_cpu_admitted"
        assert adm["effective_host_peak_bytes"] == max(
            plan["ram"]["peak_bytes"],
            plan["two_producer_ram"]["peak_bytes"],
        )
        assert plan["two_producer_ram"]["peak_bytes"] > plan["ram"]["peak_bytes"]
        two = plan["two_producer_ram"]
        host = two["host"]
        assert host["producer_count"] == 2
        assert host["producer_provider_cache_total_bytes"] == 2 * 1111
        assert two["peak_bytes"] == max(host["phases"].values())
        assert host["phases"]["write"] == (
            host["persistent_result_bytes"]
            + 1234
            + 2 * host["preparation_grant_peak_bytes"]
            + 2 * 1111
            + host["base_provider_window_bytes"]
            + host["writer_state_bytes"]
        )
        assert host["phases"]["reduce"] == (
            host["persistent_result_bytes"]
            + 1234
            + host["base_provider_window_bytes"]
            + host["writer_state_bytes"]
            + host["reduce_tile_outputs_bytes"]
            + host["batch_total_bytes"]
        )
        assert host["phases"]["finalize"] == (
            host["persistent_result_bytes"]
            + 1234
            + host["base_provider_window_bytes"]
            + host["writer_state_bytes"]
            + host["finalize_total_bytes"]
        )
        expected_grants = [
            int(e["preparation_grant_peak_bytes"]) for e in plan["extents"]
        ]
        assert two["grant_bytes_by_extent"] == expected_grants
        assert adm["two_producer_grant_geometry"][
            "max_extent_extended_hw"
        ] == two["max_extent_extended_hw"]
        assert two["max_extent_extended_hw"] == [
            max(int(e["extended_hw"][0]) for e in plan["extents"]),
            max(int(e["extended_hw"][1]) for e in plan["extents"]),
        ]
        pr = par_rt["producer_runtime"]
        assert pr["effective_producers"] == 2
        assert pr["two_producer_extents"] == extents
        assert pr["serial_extents"] == 0
        assert pr["prepared"] == n * extents
        assert pr["written"] == n * extents
        assert pr["dropped"] == 0
        assert pr["provider_opens"] == 2 * extents
        assert pr["provider_closes"] == 2 * extents
        assert pr["provider_close_failures"] == 0
        assert pr["extent_modes"] == ["two_producer"] * extents
        assert pr["grant_bytes_by_extent"] == expected_grants
        assert pr["two_producer_grant_bytes"] == expected_grants
        assert pr["ledger_capacity_bytes"] == 2 * max(expected_grants)
        assert 0 < pr["ledger_peak_used_bytes"] <= pr["ledger_capacity_bytes"]
        assert pr["max_inflight_bytes"] <= pr["ledger_capacity_bytes"]
        assert pr["ledger_reservations"] == n * extents
        assert par_spool["producer_admission"]["effective_producers"] == 2
        assert par_spool["prepare_once"]["producer_runtime"]["prepared"] == (
            n * extents
        )
        prepared_indices = [idx for _owner, idx in state["prepared"]]
        assert len(prepared_indices) == n * extents
        for idx in range(n):
            assert prepared_indices.count(idx) == extents
        assert state["opens"] == 2 * extents
        assert state["closes"] == 2 * extents
        assert all(p.closed for p in state["providers"])


def test_ordered_completion_writer_credits_and_real_grant_geometry(tmp_path):
    n, h, w, c = 8, 10, 6, 3
    fixed = _varying_fixed(n, c, seed=37)
    request = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(h, w)
    huge = 2 * 1024 * 1024 * 1024
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 3), column_batch=4,
        ram_budget_bytes=int(huge), free_disk_bytes=int(huge),
        preparation_resources=resources,
    )
    assert plan["refused"] is False
    old_root = tmp_path / "old"
    old_root.mkdir()
    oracle = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request,
        tile_size=None, column_batch=4, spool_root=old_root,
        fixed=fixed, rejection_sink=None, cell_id="cell", attempt_id="old",
    )
    state = _new_producer_state()
    factory = _make_test_factory(
        n, h, w, c, state,
        behaviors=[
            {"delay_by_index": {0: 0.08}},
            {"delay_by_index": {0: 0.08}},
        ],
    )
    root = tmp_path / "ordered"
    root.mkdir()
    rt = {}
    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root,
        column_batch=4,
        reduction_block=(2, 3),
        preparation_resources=resources,
        producers=2,
        producer_factory=factory,
        live_ram_probe=lambda: huge,
        cpu_count_probe=lambda: 4,
        ram_budget_bytes=int(huge),
        free_disk_bytes=int(huge),
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="ordered",
        prepare_once_out=rt,
    )
    _assert_full_parity(oracle, result)
    completion = state["completion"]
    assert completion.index(1) < completion.index(0)
    prepared = [idx for _owner, idx in state["prepared"]]
    assert sorted(prepared) == list(range(n))
    owners = {owner for owner, _idx in state["prepared"]}
    assert owners == {0, 1}
    for owner in (0, 1):
        own = [idx for o, idx in state["prepared"] if o == owner]
        assert len(own) == len(set(own))
    assert state["opens"] == 2 and state["closes"] == 2
    assert all(p.closed for p in state["providers"])
    adm = rt["producer_admission"]
    two = adm["two_producer_ram"]
    assert adm["grant_geometry"]["max_extent_extended_hw"] == [h, w]
    assert adm["grant_geometry"]["grant_bytes_by_extent"] == [
        int(e["preparation_grant_peak_bytes"]) for e in rt["plan"]["extents"]
    ]
    assert two["grant_bytes_by_extent"][0] == plan["extents"][0][
        "preparation_grant_peak_bytes"
    ]
    pr = rt["producer_runtime"]
    assert pr["ledger_capacity_bytes"] == 2 * two["grant_bytes_by_extent"][0]
    assert pr["ledger_peak_used_bytes"] <= pr["ledger_capacity_bytes"]
    assert pr["ledger_reservations"] == n
    assert pr["max_inflight_bytes"] <= pr["ledger_capacity_bytes"]


def test_two_producer_admission_fallbacks_published_without_double_work(tmp_path):
    n, h, w, c = 10, 8, 6, 3
    fixed = _varying_fixed(n, c, seed=41)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(h, w)
    huge = 2 * 1024 * 1024 * 1024
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 3), column_batch=4,
        ram_budget_bytes=int(huge), free_disk_bytes=int(huge),
        rejection_sink=False,
        preparation_resources=resources,
    )
    serial_peak = int(plan["ram"]["peak_bytes"])
    two_peak = int(plan["two_producer_ram"]["peak_bytes"])
    assert two_peak > serial_peak
    mid_budget = serial_peak + (two_peak - serial_peak) // 2
    assert serial_peak <= mid_budget < two_peak
    old_root = tmp_path / "old"
    old_root.mkdir()
    oracle = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request,
        tile_size=None, column_batch=4, spool_root=old_root,
        fixed=fixed, rejection_sink=None, cell_id="cell", attempt_id="old",
    )

    def _live_error():
        raise RuntimeError("live probe failed")

    cases = [
        ("low_ram", {
            "ram_budget_bytes": mid_budget,
            "live_ram_probe": lambda: huge,
            "cpu_count_probe": lambda: 4,
            "use_bomb_factory": True,
        }, "two_producer_ram_insufficient"),
        ("live_low", {
            "ram_budget_bytes": huge,
            "live_ram_probe": lambda: two_peak - 1,
            "cpu_count_probe": lambda: 4,
            "use_bomb_factory": True,
        }, "live_ram_below_two_producer_bound"),
        ("live_error", {
            "ram_budget_bytes": huge,
            "live_ram_probe": _live_error,
            "cpu_count_probe": lambda: 4,
            "use_bomb_factory": True,
        }, "live_ram_probe_error:RuntimeError"),
        ("cpu_low", {
            "ram_budget_bytes": huge,
            "live_ram_probe": lambda: huge,
            "cpu_count_probe": lambda: 1,
            "use_bomb_factory": True,
        }, "insufficient_cpu_count"),
        ("factory_missing", {
            "ram_budget_bytes": huge,
            "live_ram_probe": lambda: huge,
            "cpu_count_probe": lambda: 4,
            "use_bomb_factory": False,
        }, "producer_factory_missing"),
    ]
    for label, opts, expected_reason in cases:
        root = tmp_path / label
        root.mkdir()
        bomb = {"calls": 0}
        if opts["use_bomb_factory"]:
            state = _new_producer_state()
            factory = _make_test_factory(n, h, w, c, state, bomb=bomb)
        else:
            factory = None
        provider = _make_provider(n, h, w, c)
        rt = {}
        result = zext.run_cell_prepare_once_external(
            provider, request,
            spool_root=root,
            column_batch=4,
            reduction_block=(2, 3),
            preparation_resources=resources,
            producers=2,
            producer_factory=factory,
            live_ram_probe=opts["live_ram_probe"],
            cpu_count_probe=opts["cpu_count_probe"],
            ram_budget_bytes=int(opts["ram_budget_bytes"]),
            free_disk_bytes=int(huge),
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id=label,
            prepare_once_out=rt,
        )
        _assert_full_parity(oracle, result)
        adm = rt["producer_admission"]
        assert adm["requested_producers"] == 2
        assert adm["effective_producers"] == 1
        assert adm["fallback"] is True
        assert adm["fallback_stage"] == "start"
        assert adm["reason"] == expected_reason
        assert adm["sticky_fallback_reason"] == expected_reason
        assert adm["two_producer_ram"]["peak_bytes"] == two_peak
        assert rt["preparation_mode"] == "serial"
        assert rt["producers_effective"] == 1
        assert rt["plan"]["mode"] == plan["mode"]
        assert rt["plan"]["extent_count"] == plan["extent_count"]
        assert [e["extended_hw"] for e in rt["plan"]["extents"]] == [
            e["extended_hw"] for e in plan["extents"]
        ]
        assert rt["preparations"] == n * rt["extent_count"]
        pr = rt["producer_runtime"]
        assert pr["two_producer_extents"] == 0
        assert pr["serial_extents"] == rt["extent_count"]
        assert pr["extent_modes"] == ["serial"] * rt["extent_count"]
        assert pr["provider_opens"] == 0
        assert pr["prepared"] == n * rt["extent_count"]
        assert provider.prepared_count == n * rt["extent_count"]
        assert bomb["calls"] == 0
        assert not (root / "cell" / label).exists()


def test_midrun_live_revalidation_falls_back_serial_between_extents(tmp_path):
    n, h, w, c = 12, 10, 6, 3
    fixed = _varying_fixed(n, c, seed=43)
    request = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(h, w)
    huge = 2 * 1024 * 1024 * 1024
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(3, 2), column_batch=4,
        max_extent_rows=4,
        ram_budget_bytes=int(huge), free_disk_bytes=int(huge),
        preparation_resources=resources,
    )
    assert plan["extent_count"] == 3
    old_root = tmp_path / "old"
    old_root.mkdir()
    oracle = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request,
        tile_size=None, column_batch=4, spool_root=old_root,
        fixed=fixed, rejection_sink=None, cell_id="cell", attempt_id="old",
    )
    calls = {"n": 0}
    values = [huge, huge, 0]

    def _live():
        idx = calls["n"]
        calls["n"] += 1
        return values[idx] if idx < len(values) else 0

    state = _new_producer_state()
    factory = _make_test_factory(n, h, w, c, state)
    root = tmp_path / "revalidate"
    root.mkdir()
    rt = {}
    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root,
        column_batch=4,
        reduction_block=(3, 2),
        max_extent_rows=4,
        preparation_resources=resources,
        producers=2,
        producer_factory=factory,
        live_ram_probe=_live,
        cpu_count_probe=lambda: 4,
        ram_budget_bytes=int(huge),
        free_disk_bytes=int(huge),
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="revalidate",
        prepare_once_out=rt,
    )
    _assert_full_parity(oracle, result)
    assert calls["n"] == 3
    adm = rt["producer_admission"]
    assert adm["initial_effective_producers"] == 2
    assert adm["effective_producers"] == 1
    assert adm["fallback"] is True
    assert adm["fallback_stage"] == "extent_2"
    assert adm["fallback_at_extent"] == 2
    assert adm["sticky_fallback_reason"] == "live_ram_below_two_producer_bound"
    assert rt["preparation_mode"] == "two_producer_then_serial"
    assert rt["preparations"] == n * 3
    pr = rt["producer_runtime"]
    assert pr["two_producer_extents"] == 1
    assert pr["serial_extents"] == 2
    assert pr["extent_modes"] == ["two_producer", "serial", "serial"]
    assert pr["provider_opens"] == 2
    assert pr["provider_closes"] == 2
    assert state["opens"] == 2 and state["closes"] == 2
    assert all(p.closed for p in state["providers"])
    assert not (root / "cell" / "revalidate").exists()


def test_parallel_late_failure_drain_cleanup_and_quarantine_preserves(tmp_path):
    from zemosaic.core.zegrid import prepare_pipeline as zpp

    n, h, w, c = 8, 6, 5, 3
    fixed = _varying_fixed(n, c, seed=47)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(h, w)
    huge = 2 * 1024 * 1024 * 1024
    old_root = tmp_path / "old"
    old_root.mkdir()
    oracle = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request,
        tile_size=None, column_batch=4, spool_root=old_root,
        fixed=fixed, rejection_sink=None, cell_id="cell", attempt_id="old",
    )
    fail_root = tmp_path / "late-fail"
    fail_root.mkdir()
    state = _new_producer_state()
    factory = _make_test_factory(
        n, h, w, c, state,
        behaviors=[{"fail_index": 3}, {"fail_index": 3}],
    )
    fail_rt = {}
    with pytest.raises(RuntimeError, match="injected producer frame failure"):
        zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c), request,
            spool_root=fail_root,
            column_batch=4,
            reduction_block=(2, 2),
            preparation_resources=resources,
            producers=2,
            producer_factory=factory,
            live_ram_probe=lambda: huge,
            cpu_count_probe=lambda: 4,
            producer_drain_timeout_s=1.0,
            ram_budget_bytes=int(huge),
            free_disk_bytes=int(huge),
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="late-fail",
            prepare_once_out=fail_rt,
        )
    assert fail_rt["failed"] is True
    assert fail_rt["quarantined"] is False
    assert not (fail_root / "cell" / "late-fail").exists()
    assert state["opens"] == 2 and state["closes"] == 2
    assert all(p.closed for p in state["providers"])
    retry_state = _new_producer_state()
    retry_rt = {}
    retried = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=fail_root,
        column_batch=4,
        reduction_block=(2, 2),
        preparation_resources=resources,
        producers=2,
        producer_factory=_make_test_factory(n, h, w, c, retry_state),
        live_ram_probe=lambda: huge,
        cpu_count_probe=lambda: 4,
        ram_budget_bytes=int(huge),
        free_disk_bytes=int(huge),
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="retry",
        prepare_once_out=retry_rt,
    )
    _assert_full_parity(oracle, retried)
    assert "failed" not in retry_rt
    assert retry_rt["preparations"] == n
    assert not (fail_root / "cell" / "retry").exists()
    assert not (fail_root / "cell" / "late-fail").exists()
    assert all(p.closed for p in retry_state["providers"])
    q_root = tmp_path / "quarantine"
    q_root.mkdir()
    q_state = _new_producer_state()
    q_factory = _make_test_factory(
        n, h, w, c, q_state,
        behaviors=[
            {"hang_first": 0.5},
            {"fail_first_after": 0.15},
        ],
    )
    q_rt = {}
    with pytest.raises(zpp.PreparationQuarantineError):
        zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c), request,
            spool_root=q_root,
            column_batch=4,
            reduction_block=(2, 2),
            preparation_resources=resources,
            producers=2,
            producer_factory=q_factory,
            live_ram_probe=lambda: huge,
            cpu_count_probe=lambda: 4,
            producer_drain_timeout_s=0.05,
            ram_budget_bytes=int(huge),
            free_disk_bytes=int(huge),
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="quarantine",
            prepare_once_out=q_rt,
        )
    assert q_rt.get("failed") is True
    assert q_rt.get("quarantined") is True
    retained = q_rt.get("retained_tile_dir")
    assert retained is not None and Path(retained).exists()
    attempt = q_root / "cell" / "quarantine"
    assert attempt.exists()
    assert Path(retained).exists()
    time.sleep(0.7)
    assert all(p.closed for p in q_state["providers"])
    assert attempt.exists() and Path(retained).exists()


def test_parallel_gpu_host_binding_uses_two_producer_peak(tmp_path, monkeypatch):
    from dataclasses import replace
    n, h, w, c = 8, 4, 5, 3
    fixed = _varying_fixed(n, c, seed=53)
    request_cpu = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    request_gpu = replace(request_cpu, backend="gpu")
    resources = _resources(h, w)
    huge = 8 * 1024 * 1024 * 1024
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 3), column_batch=6,
        ram_budget_bytes=huge, free_disk_bytes=huge,
        rejection_sink=False,
        preparation_resources=resources,
    )
    serial_peak = int(plan["ram"]["peak_bytes"])
    two_peak = int(plan["two_producer_ram"]["peak_bytes"])
    assert two_peak > serial_peak
    max_bh, max_bw = plan["ram"]["block_hw"]
    positions = int(
        zext.resolve_column_batch(
            6, interior_hw=(max_bh, max_bw), channels=c
        )["batch_positions"]
    )
    probe_small = {
        "available": True, "device": "fake0", "cupy_version": "fake",
        "vram_total_bytes": 1024 * 1024 * 1024,
        "vram_free_bytes": 512 * 1024 * 1024,
    }
    admission = zgx.plan_external_gpu(
        requested=True, probe=probe_small,
        host_phase_budget_bytes=serial_peak,
        host_batch=positions, n_frames=n,
        interior_hw=(max_bh, max_bw), channels=c, tile_size=1,
        cells_in_flight=1, active_scheduler=True,
    )
    assert admission["admitted"] is True
    assert int(admission["host"]["phase_budget_bytes"]) == serial_peak
    old_root = tmp_path / "old"
    old_root.mkdir()
    oracle = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request_cpu,
        tile_size=None, column_batch=6, spool_root=old_root,
        fixed=fixed, rejection_sink=None, cell_id="cell", attempt_id="old",
    )
    orig_resolve = zext._resolve_backend
    monkeypatch.setattr(
        zext, "_resolve_backend",
        lambda backend: (
            "gpu" if str(backend).strip().lower() == "gpu"
            else orig_resolve(backend)
        ),
    )
    state = _new_producer_state()
    rt, fb = {}, {}
    (tmp_path / "parallel-gpu").mkdir()
    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request_gpu,
        spool_root=tmp_path / "parallel-gpu",
        column_batch=6,
        reduction_block=(2, 3),
        preparation_resources=resources,
        producers=2,
        producer_factory=_make_test_factory(n, h, w, c, state),
        live_ram_probe=lambda: huge,
        cpu_count_probe=lambda: 4,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="gpu-parallel",
        gpu_admission=admission,
        gpu_probe=probe_small,
        gpu_fallback_out=fb,
        prepare_once_out=rt,
    )
    _assert_full_parity(oracle, result)
    assert rt["producer_admission"]["effective_producers"] == 2
    assert rt["gpu_admission_binding"]["ok"] is False
    assert rt["gpu_admission_binding"]["reason"] == (
        "gpu_admission_host_budget_insufficient"
    )
    assert rt["gpu_admission_binding"]["a1_host_peak_bytes"] == two_peak
    assert rt["requested_backend"] == "gpu"
    assert rt["effective_backend"] == "cpu"
    assert rt["gpu_blocks"] == 0 and rt["cpu_blocks"] > 0
    assert fb["effective_backend"] == "cpu"
    assert fb["sticky_cpu"] is True
    assert fb["device_fallback_reason"] == "gpu_admission_host_budget_insufficient"


def test_product_seam_producers_two_guarded_options(tmp_path, monkeypatch):
    import zemosaic.zemosaic_zegrid_mode as zz

    n, h, w, c = 8, 5, 6, 1
    fixed = _varying_fixed(n, c, seed=59)
    config = types.SimpleNamespace(
        normalization="none", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, taper="footprint", taper_px=1.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2, max_iters=1,
    )
    patch = types.SimpleNamespace(
        patch=types.SimpleNamespace(height=h, width=w), halo_px=2
    )
    old_make = zz._make_cell_provider
    old_extract = zz.za.extract_minitile
    old_resolve_m33 = zz._resolve_m33_preparation_pipeline
    monkeypatch.setattr(
        zz, "_make_cell_provider",
        lambda *args, **kwargs: _make_provider(n, h, w, c),
    )
    monkeypatch.setattr(zz.za, "extract_minitile", lambda patch_, sres: sres)
    try:
        old_spool = tmp_path / "old-spool"
        old_spool.mkdir()
        info_old = {}
        _, sres_old = zz._run_cell_external(
            tmp_path / "cache-old", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(old_spool),
            fixed=fixed, storage_info=info_old,
            cell_id="cell", attempt_id="old",
            required_free_bytes=0,
        )
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline",
            lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("M33 pipeline must be skipped in prepare-once")
            ),
        )
        state = _new_producer_state()
        new_spool = tmp_path / "new-spool"
        new_spool.mkdir()
        info_new = {}
        _, sres_new = zz._run_cell_external(
            tmp_path / "cache-new", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(new_spool),
            fixed=fixed, storage_info=info_new,
            cell_id="cell", attempt_id="prod2",
            required_free_bytes=0,
            prepare_once_options={
                "ram_budget_bytes": 512 * 1024 * 1024,
                "free_disk_bytes": 256 * 1024 * 1024,
                "reduction_block": (2, 3),
                "max_extent_rows": 2,
                "preparation_resources": _resources(h, w),
                "producers": 2,
                "producer_factory": _make_test_factory(
                    n, h, w, c, state
                ),
                "live_ram_probe": lambda: 8 * 1024 * 1024 * 1024,
                "cpu_count_probe": lambda: 4,
            },
        )
        _assert_full_parity(sres_old.result, sres_new.result)
        po = info_new["prepare_once"]
        assert po["producer_admission"]["effective_producers"] == 2
        assert po["producer_admission"]["fallback"] is False
        assert po["preparation_mode"] == "two_producer"
        assert po["producer_runtime"]["two_producer_extents"] == po["extent_count"]
        assert state["opens"] == 2 * po["extent_count"]
        assert all(p.closed for p in state["providers"])
        assert not (new_spool / "cell" / "prod2").exists()
        assert "preparation_pipeline" not in info_new["external_spool"]
    finally:
        monkeypatch.setattr(zz, "_make_cell_provider", old_make)
        monkeypatch.setattr(zz.za, "extract_minitile", old_extract)
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline", old_resolve_m33
        )


# ---------------------------------------------------------------------------
# ZM-M45 A1-WIRING — product policy, real bundle handoff and legacy fallbacks
# ---------------------------------------------------------------------------

def _m45_wire_selection(
    tmp_path, *, n=8, h=6, w=6, c=3, halo=2, tile=2,
    budget=512 * 1024 * 1024, source_hw=None,
):
    import zemosaic.zemosaic_zegrid_mode as zz

    root = tmp_path / "cache"
    root.mkdir(parents=True, exist_ok=True)
    selection = zz._select_external_fallback(
        permitted_tiles=[int(tile)],
        worst_patch_hw=(int(h), int(w)),
        max_n_frames=int(n),
        channels=int(c),
        budget_bytes=int(budget),
        halo_px=int(halo),
        cache_root=root,
        storage_profile="bounded",
        observation_domain=rcontract.OBSERVATION_DOMAIN_NET_AVAILABLE,
        equalize_rgb=False,
        rejection="winsorized_sigma_clip",
        combine="median",
    )
    assert selection.get("refused") is False, selection
    return selection


def _m45_wire(selection, *, tmp_path=None, source_hw=(12, 10),
              output_dir=None, gauge_mode="global", **overrides):
    import zemosaic.zemosaic_zegrid_mode as zz

    kwargs = dict(
        descs=[types.SimpleNamespace(shape_hw=tuple(source_hw))],
        worst_patch_hw=(6, 6),
        max_n_frames=8,
        channels=3,
        halo_px=2,
        frozen_admission=None,
        restored_geometry=None,
        checkpoint_run_id=None,
        output_dir=output_dir,
        cell_gauge_mode=gauge_mode,
        equalize_rgb=False,
        rejection="winsorized_sigma_clip",
        combine="median",
        cpu_count=4,
    )
    kwargs.update(overrides)
    return zz._wire_prepare_once_external_selection(selection, **kwargs)


def test_wiring_policy_fresh_global_imported_gauge_and_frozen_fallbacks(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: True)
    out = tmp_path / "new-output"
    sel = _m45_wire_selection(tmp_path, budget=512 * 1024 * 1024)
    phase_before = int(sel["phase_budget_bytes"])
    batch_before = int(sel["column_batch"])
    sel = _m45_wire(
        sel, tmp_path=tmp_path, output_dir=out, gauge_mode="global",
        max_n_frames=8, channels=3, halo_px=2,
    )
    info = sel["prepare_once"]
    assert info["schema"] == "zemosaic-prepare-once-external-policy-v1"
    assert info["enabled"] is True, info
    assert info["reason"] == "fresh_external_a1_admitted"
    opts = info["options"]
    assert opts["policy"] == "fresh_external_a1_v1"
    assert opts["planned_mode"] == "whole_cell"
    assert opts["planned_extent_count"] == 1
    assert opts["reduction_block"] == int(sel["tile"])
    assert opts["checkpoint_tile_size"] == int(sel["tile"])
    assert opts["max_extent_rows"] is None
    assert opts["ram_budget_bytes"] == int(sel["host_peak_bytes"])
    assert opts["planned_host_peak_bytes"] == int(sel["host_peak_bytes"])
    assert sel["phase_budget_bytes"] == phase_before
    assert int(sel["column_batch"]) == batch_before
    assert opts["preparation_resources"]["schema"] == (
        zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA
    )
    assert "preparation_resources" in opts
    assert int(sel["host_components"]["peak_bytes"]) == int(
        sel["host_peak_bytes"]
    )
    assert int(sel["pricing"]["ram"]["host_peak_bytes"]) == int(
        sel["host_peak_bytes"]
    )
    assert int(sel["pricing"]["disk"]["total_peak_bytes"]) == int(
        sel["disk_envelope_bytes"]
    )

    # A verified imported global gauge with a NEW output folder is a fresh
    # run: it does not set frozen admission/restored geometry/run-id and must
    # stay eligible for the conservative A1 branch.
    sel_import = _m45_wire_selection(
        tmp_path / "imported", budget=512 * 1024 * 1024
    )
    sel_import = _m45_wire(
        sel_import, tmp_path=tmp_path / "imported",
        output_dir=tmp_path / "new-output-imported", gauge_mode="global",
    )
    assert sel_import["prepare_once"]["enabled"] is True

    # Frozen/durable resumes, restored geometry and explicit per-cell gauge
    # stay on the old external route with explicit reasons.
    cases = [
        (
            {"frozen_admission": {"backend": "cpu"}},
            "frozen_resume_stays_legacy_external",
        ),
        (
            {"restored_geometry": (object(), {}, {})},
            "restored_geometry_stays_legacy_external",
        ),
        (
            {"checkpoint_run_id": "frozen-run-id"},
            "durable_resume_run_stays_legacy_external",
        ),
        (
            {"cell_gauge_mode": "per_cell"},
            "per_cell_gauge_conservative_legacy_fallback",
        ),
        (
            {"cell_gauge_mode": "bogus"},
            "unsupported_cell_gauge_mode:bogus",
        ),
    ]
    for idx, (case, expected) in enumerate(cases):
        base = _m45_wire_selection(
            tmp_path / f"blocked-{idx}", budget=512 * 1024 * 1024
        )
        out_case = _m45_wire(
            base, tmp_path=tmp_path / f"blocked-{idx}",
            output_dir=tmp_path / f"blocked-out-{idx}", **case,
        )
        po = out_case["prepare_once"]
        assert po["enabled"] is False, (case, po)
        assert po["reason"] == expected, (case, po)
        assert po["options"] is None

    # An honest A1 plan refusal keeps the legacy selection untouched and
    # publishes why (no silent A1 activation).
    base = _m45_wire_selection(
        tmp_path / "refused", budget=512 * 1024 * 1024
    )
    before_peak = int(base["host_peak_bytes"])
    old_plan = zz.zext.plan_prepare_once_extents
    monkeypatch.setattr(
        zz.zext, "plan_prepare_once_extents",
        lambda **kw: {
            "refused": True,
            "reason": "ram_and_disk_insufficient",
            "smallest_unit": {
                "ram": {"peak_bytes": 1},
                "disk": {"disk_envelope_bytes": 2},
            },
        },
    )
    out_refused = _m45_wire(
        base, tmp_path=tmp_path / "refused",
        output_dir=tmp_path / "refused-out",
    )
    po_ref = out_refused["prepare_once"]
    assert po_ref["enabled"] is False
    assert po_ref["reason"] == (
        "a1_plan_refused:ram_and_disk_insufficient"
    )
    assert int(out_refused["host_peak_bytes"]) == before_peak
    assert old_plan is not None


def test_wiring_real_bundle_handoff_and_per_cell_stays_legacy(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    REAL_FLOORS = zal.ScientificFloors
    monkeypatch.setattr(
        zal, "ScientificFloors",
        lambda **_kw: REAL_FLOORS(
            min_patch_area_px=1, min_contributors=1,
            max_halo_overhead=1e9,
        ),
    )

    class _HugeInmem:
        def predict_bound_bytes(self, n, area):
            return 1 << 40

        def predict_peak_bytes(self, n, area):
            return 1 << 40

    monkeypatch.setattr(zal, "FITTED_MEMORY_MODEL", _HugeInmem())
    monkeypatch.setattr(
        zz, "_estimate_streaming_bytes",
        lambda n, hw, tile=zz.STREAM_TILE_SIZE, channels=3, **_kw: 1 << 40,
    )
    monkeypatch.setattr(zpar, "_PER_WORKER_BASELINE_BYTES", 0)
    monkeypatch.setattr(rcontract, "PROCESS_BASELINE_BYTES", 0)
    monkeypatch.setattr(zpar, "_CACHE_PER_WORKER_FOOTPRINT_BYTES", 0)
    monkeypatch.setattr(zpar, "cache_footprint_bytes", lambda px: 0)
    monkeypatch.setattr(zpar, "gauge_footprint_bytes", lambda px: 0)
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 512 * 1024 * 1024)
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")

    def _make_tan(i, h, w, scale, ra_step, source_path):
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * ra_step, 30.0]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
        wcs.array_shape = (h, w)
        return zg.FrameDescriptor(
            frame_id=zg.FrameId(f"d{i}.fits"),
            source_path=str(source_path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        )

    descs = []
    for index in range(3):
        path = tmp_path / f"d{index}.fits"
        path.write_bytes((f"frame-{index}-" * 64).encode("utf-8"))
        descs.append(_make_tan(index, 40, 40, 0.001, 0.004, path))
    canvas = zg.build_canvas(descs)
    raw = 375_000_000

    def _bundle(gauge_mode, state=None):
        return zz._build_execution_bundle(
            canvas, descs, None,
            raw_available_bytes=int(raw),
            budget_bytes=rcontract.plan_budget_bytes(raw),
            pinned_layout=(2, 2),
            halo_px=4,
            cpu_count=4,
            cache_root=tmp_path / f"cache-{gauge_mode}",
            output_dir=tmp_path / f"out-{gauge_mode}",
            gpu_used=False,
            vram_budget_bytes=None,
            cell_gauge_mode=gauge_mode,
            attempt_state=state,
        )

    _bundle_state = {}
    bundle = _bundle("global", state=_bundle_state)
    assert bundle.chosen_mode == "external"
    assert bundle.stack_working_set == zz.WORKING_SET_EXTERNAL
    assert _bundle_state["initial_layout"]["layout"] == [2, 2]
    assert _bundle_state["last_layout"]["layout"] == [2, 2]
    assert _bundle_state["footprints"] is bundle.footprints
    assert isinstance(_bundle_state["gauge_memory_model"], dict)
    contract = bundle.external_contract
    po = contract["prepare_once"]
    assert po["enabled"] is True, po
    assert po["reason"] == "fresh_external_a1_admitted"
    assert contract["prepare_once_options"] == po["options"]
    assert contract["prepare_once_options"]["reduction_block"] == int(
        contract["tile_size"]
    )
    assert contract["prepare_once_options"]["checkpoint_tile_size"] == int(
        contract["tile_size"]
    )
    assert contract["prepare_once_options"]["preparation_resources"]
    task = bundle.cell_tasks[0]
    assert len(task) == 9 and task[8] == zz._CELL_INPUT_WINDOWED
    ext_info = task[7]
    assert ext_info["prepare_once"]["enabled"] is True
    assert ext_info["prepare_once_options"] == po["options"]
    assert bundle.envelope is not None
    # F1: the A1 repricing must reach plan, envelope, external contract and
    # task bound on the CPU external path, without expanding the PLAN budget.
    _host_peak = int(contract["host_peak_bytes"])
    assert int(bundle.plan["stack_total_bytes"]) == _host_peak
    assert int(bundle.plan["aggregate_bytes"]) == _host_peak
    assert int(bundle.plan["cache_total_bytes"]) == 0
    assert int(bundle.envelope.stack_total_bytes) == _host_peak
    assert int(bundle.envelope.aggregate_bytes) == _host_peak
    assert int(bundle.per_cell_footprint) == _host_peak
    assert int(task[5]) == _host_peak
    assert int(bundle.envelope.aggregate_bytes) <= int(
        bundle.envelope.budget_bytes
    )
    assert contract["checkpoint_root"] is not None
    assert contract["checkpoint_disabled_reason"] is None
    assert contract["prepare_once_options"]["checkpoint_tile_size"] == int(
        contract["tile_size"]
    )

    # Explicit per-cell gauge stays legacy through the same real handoff.
    bundle_pc = _bundle("per_cell")
    po_pc = bundle_pc.external_contract["prepare_once"]
    assert bundle_pc.chosen_mode == "external"
    assert po_pc["enabled"] is False
    assert po_pc["reason"] == "per_cell_gauge_conservative_legacy_fallback"
    assert bundle_pc.external_contract["prepare_once_options"] is None
    assert bundle_pc.cell_tasks[0][7]["prepare_once_options"] is None


def test_wiring_selection_to_execution_a1_vs_legacy_exact_parity(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    n, h, w, c = 8, 6, 6, 3
    source_hw = (12, 10)
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: True)
    selection = _m45_wire_selection(
        tmp_path, n=n, h=h, w=w, c=c, halo=2, tile=2,
        budget=512 * 1024 * 1024, source_hw=source_hw,
    )
    selection = _m45_wire(
        selection, tmp_path=tmp_path,
        output_dir=tmp_path / "new-output", gauge_mode="global",
        max_n_frames=n, channels=c, halo_px=2,
        worst_patch_hw=(h, w),
        descs=[types.SimpleNamespace(shape_hw=source_hw)],
    )
    po = selection["prepare_once"]
    assert po["enabled"] is True, po
    options = dict(po["options"])
    assert options["producers"] in (1, 2)

    fixed = _varying_fixed(n, c, seed=71)
    config = types.SimpleNamespace(
        normalization="none", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, taper="footprint", taper_px=1.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2, max_iters=1,
    )
    patch = types.SimpleNamespace(
        patch=types.SimpleNamespace(height=h, width=w), halo_px=2,
    )
    old_make = zz._make_cell_provider
    old_extract = zz.za.extract_minitile
    old_resolve = zz._resolve_m33_preparation_pipeline
    old_probe = zz.zrec.default_capacity_probe
    monkeypatch.setattr(
        zz, "_make_cell_provider",
        lambda *args, **kwargs: _make_provider(n, h, w, c),
    )
    monkeypatch.setattr(
        zz.za, "extract_minitile", lambda patch_, sres: sres
    )
    monkeypatch.setattr(
        zz.zrec, "default_capacity_probe",
        lambda: {"raw_available_bytes": 8 * 1024 ** 3},
    )
    state = _new_producer_state()
    monkeypatch.setattr(
        zz._CellSourceContext, "pipeline_provider_factory",
        lambda self, **kwargs: _make_test_factory(n, h, w, c, state),
    )
    source_context = zz._CellSourceContext(
        planned=(
            (
                types.SimpleNamespace(shape_hw=source_hw),
                types.SimpleNamespace(y0=0, y1=h, x0=0, x1=w),
            ),
        ),
        patch_wcs_header="synthetic-header",
        patch_hw=(h, w),
    )
    try:
        legacy_spool = tmp_path / "legacy-spool"
        legacy_spool.mkdir()
        info_legacy = {}
        _, legacy_res = zz._run_cell_external(
            tmp_path / "cache-legacy", patch, config, None,
            tile_size=int(selection["tile"]),
            column_batch=int(selection["column_batch"]),
            spool_root=str(legacy_spool),
            fixed=fixed, storage_info=info_legacy,
            storage_profile="bounded",
            cell_id="cell", attempt_id="legacy",
            required_free_bytes=0,
        )
        assert "prepare_once" not in info_legacy
        assert "prepare_once" not in info_legacy["external"]
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline",
            lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("A1 must not enter M33 preparation pipeline")
            ),
        )

        a1_spool = tmp_path / "a1-spool"
        a1_spool.mkdir()
        info_a1 = {}
        cache_budget = max(
            0, int(selection["reduction_budget_bytes"])
            - int(selection["host_peak_bytes"])
        )
        _, a1_res = zz._run_cell_external(
            tmp_path / "cache-a1", patch, config, None,
            tile_size=int(selection["tile"]),
            column_batch=int(selection["column_batch"]),
            spool_root=str(a1_spool),
            fixed=fixed, storage_info=info_a1,
            storage_profile="bounded",
            cell_id="cell", attempt_id="a1",
            required_free_bytes=0,
            cache_budget_bytes=cache_budget,
            source_context=source_context,
            prepare_once_options=options,
            gauge_mode="global",
        )
        _assert_full_parity(legacy_res.result, a1_res.result)
        runtime = info_a1["prepare_once"]
        assert runtime["schema"] == zext.PREPARE_ONCE_RUNTIME_SCHEMA
        assert runtime["mode"] == "whole_cell"
        assert runtime["preparations_match"] is True
        assert runtime["preparations"] == n * int(runtime["extent_count"])
        assert runtime["reduction_blocks"] == runtime[
            "reduction_blocks_expected"
        ]
        assert runtime["requested_backend"] == "cpu"
        assert runtime["effective_backend"] == "cpu"
        assert info_a1["external"]["tile_size"] == int(selection["tile"])
        assert info_a1["external"]["executed_batch_positions"] == runtime[
            "executed_batch"
        ]["max_block_positions"]
        adm = runtime["producer_admission"]
        assert adm["requested_producers"] == int(options["producers"])
        assert runtime["producer_runtime"]["requested_producers"] == int(
            options["producers"]
        )
        assert adm["effective_producers"] in (1, 2)
        if int(options["producers"]) == 2:
            assert adm["effective_producers"] == 2
            assert adm["fallback"] is False
            assert state["opens"] == 2 * int(runtime["extent_count"])
            assert all(p.closed for p in state["providers"])
        assert info_a1["external"]["prepare_once"]["preparations"] == (
            runtime["preparations"]
        )
        # Explicit per_cell gauge takes the explicit legacy fallback and its
        # published batch/geometry telemetry is the LEGACY executed one, never
        # the raw requested option or empty A1 fields.
        percell_spool = tmp_path / "percell-spool"
        percell_spool.mkdir()
        info_percell = {}
        _, percell_res = zz._run_cell_external(
            tmp_path / "cache-percell", patch, config, None,
            tile_size=int(selection["tile"]),
            column_batch=int(selection["column_batch"]),
            spool_root=str(percell_spool),
            fixed=fixed, storage_info=info_percell,
            storage_profile="bounded",
            cell_id="cell", attempt_id="percell",
            required_free_bytes=0,
            cache_budget_bytes=cache_budget,
            source_context=source_context,
            prepare_once_options=options,
            gauge_mode="per_cell",
        )
        _assert_full_parity(legacy_res.result, percell_res.result)
        percell_fallback = info_percell["external"]["prepare_once"]
        assert percell_fallback["fallback"] is True
        assert percell_fallback["reason"] == (
            "per_cell_gauge_legacy_fallback"
        )
        for _key in (
            "tile_size", "column_batch", "requested_column_batch",
            "effective_column_batch", "column_batch_clamped",
            "executed_column_batch", "executed_rows_per_batch",
            "executed_cols_per_batch", "executed_batch_positions",
            "executed_column_batch_clamped_by_tile",
        ):
            assert info_percell["external"][_key] == (
                info_legacy["external"][_key]
            ), _key
        assert (
            info_percell["external"]["executed_rows_per_batch"] is not None
        )
        assert (
            info_percell["external"]["executed_cols_per_batch"] is not None
        )
        assert info_percell["external"]["executed_batch_positions"] > 0

        # Live capacity guard: the SAME wired two-producer request falls back
        # to ONE producer when live available RAM is below its bound.
        if int(options["producers"]) == 2:
            low_spool = tmp_path / "a1-low-spool"
            low_spool.mkdir()
            info_low = {}
            monkeypatch.setattr(
                zz.zrec, "default_capacity_probe",
                lambda: {"raw_available_bytes": 1},
            )
            _, low_res = zz._run_cell_external(
                tmp_path / "cache-a1-low", patch, config, None,
                tile_size=int(selection["tile"]),
                column_batch=int(selection["column_batch"]),
                spool_root=str(low_spool),
                fixed=fixed, storage_info=info_low,
                storage_profile="bounded",
                cell_id="cell", attempt_id="a1-low",
                required_free_bytes=0,
                cache_budget_bytes=cache_budget,
                source_context=source_context,
                prepare_once_options=options,
                gauge_mode="global",
            )
            _assert_full_parity(legacy_res.result, low_res.result)
            low_po = info_low["prepare_once"]
            low_adm = low_po["producer_admission"]
            assert low_adm["requested_producers"] == 2
            assert low_adm["effective_producers"] == 1
            assert low_adm["fallback"] is True
            assert low_adm["reason"] == "live_ram_below_two_producer_bound"
            assert low_po["preparation_mode"] == "serial"
            assert low_po["producer_runtime"]["serial_extents"] == int(
                low_po["extent_count"]
            )
    finally:
        monkeypatch.setattr(zz, "_make_cell_provider", old_make)
        monkeypatch.setattr(zz.za, "extract_minitile", old_extract)
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline", old_resolve
        )
        monkeypatch.setattr(
            zz.zrec, "default_capacity_probe", old_probe
        )


def test_wiring_durable_checkpoint_whole_cell_reuse_and_banded_fallback(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    n, h, w, c = 8, 5, 6, 1
    fixed = _varying_fixed(n, c, seed=73)
    config = types.SimpleNamespace(
        normalization="none", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, taper="footprint", taper_px=1.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2, max_iters=1,
    )
    patch = types.SimpleNamespace(
        patch=types.SimpleNamespace(height=h, width=w), halo_px=2,
    )
    old_make = zz._make_cell_provider
    old_extract = zz.za.extract_minitile
    old_resolve = zz._resolve_m33_preparation_pipeline
    monkeypatch.setattr(
        zz, "_make_cell_provider",
        lambda *args, **kwargs: _make_provider(n, h, w, c),
    )
    monkeypatch.setattr(
        zz.za, "extract_minitile", lambda patch_, sres: sres
    )
    try:
        cp_root = tmp_path / "checkpoints"
        legacy_spool = tmp_path / "legacy-cp-spool"
        legacy_spool.mkdir()
        info_legacy = {}
        _, legacy_res = zz._run_cell_external(
            tmp_path / "cache-legacy-cp", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(legacy_spool),
            fixed=fixed, storage_info=info_legacy,
            storage_profile="bounded",
            cell_id="cell", attempt_id="legacy-cp",
            required_free_bytes=0,
            checkpoint_root=str(cp_root),
            checkpoint_source_digest="d" * 64,
        )
        cp_legacy = info_legacy["tile_checkpoints"]
        assert cp_legacy["tile_total"] == 9
        assert cp_legacy["saved_tiles"] == 9
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline",
            lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("A1 must not enter M33 preparation pipeline")
            ),
        )

        a1_spool = tmp_path / "a1-cp-spool"
        a1_spool.mkdir()
        info_a1 = {}
        _, a1_res = zz._run_cell_external(
            tmp_path / "cache-a1-cp", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(a1_spool),
            fixed=fixed, storage_info=info_a1,
            storage_profile="bounded",
            cell_id="cell", attempt_id="a1-cp",
            required_free_bytes=0,
            checkpoint_root=str(cp_root),
            checkpoint_source_digest="d" * 64,
            prepare_once_options={
                "ram_budget_bytes": 512 * 1024 * 1024,
                "free_disk_bytes": 64 * 1024 * 1024,
                "reduction_block": 2,
                "max_extent_rows": None,
                "producers": 1,
                "checkpoint_tile_size": 2,
                "preparation_resources": _resources(h, w),
            },
            gauge_mode="global",
        )
        _assert_full_parity(legacy_res.result, a1_res.result)
        cp_a1 = info_a1["tile_checkpoints"]
        assert cp_a1["tile_total"] == 9
        assert cp_a1["reused_tiles"] == 9, cp_a1
        assert cp_a1["recomputed_tiles"] == 0
        assert info_a1["prepare_once"]["mode"] == "whole_cell"
        assert info_a1["prepare_once"]["reduction_blocks"] == 9

        # A banded A1 plan cannot preserve the legacy tile grid identity:
        # checkpointing stays ON via an explicit legacy fallback, never
        # silently disabled, and the science is identical.
        cp_band = tmp_path / "checkpoints-band"
        band_spool = tmp_path / "band-spool"
        band_spool.mkdir()
        info_band = {}
        _, band_res = zz._run_cell_external(
            tmp_path / "cache-band", patch, config, None,
            tile_size=2, column_batch=3,
            spool_root=str(band_spool),
            fixed=fixed, storage_info=info_band,
            storage_profile="bounded",
            cell_id="cell", attempt_id="band-cp",
            required_free_bytes=0,
            checkpoint_root=str(cp_band),
            checkpoint_source_digest="e" * 64,
            prepare_once_options={
                "ram_budget_bytes": 512 * 1024 * 1024,
                "free_disk_bytes": 64 * 1024 * 1024,
                "reduction_block": 2,
                "max_extent_rows": 2,
                "producers": 1,
                "checkpoint_tile_size": 2,
                "preparation_resources": _resources(h, w),
            },
            gauge_mode="global",
        )
        _assert_full_parity(legacy_res.result, band_res.result)
        po_band = info_band["external"]["prepare_once"]
        assert po_band["fallback"] is True
        assert po_band["reason"] == "prepare_once_checkpoint_unsupported"
        assert info_band["tile_checkpoints"]["saved_tiles"] == 9
        for _key in (
            "tile_size", "column_batch", "requested_column_batch",
            "effective_column_batch", "column_batch_clamped",
            "executed_column_batch", "executed_rows_per_batch",
            "executed_cols_per_batch", "executed_batch_positions",
            "executed_column_batch_clamped_by_tile",
        ):
            assert info_band["external"][_key] == (
                info_legacy["external"][_key]
            ), _key
        assert info_band["external"]["executed_rows_per_batch"] is not None
        assert info_band["external"]["executed_cols_per_batch"] is not None
        assert info_band["external"]["executed_batch_positions"] > 0
        cell_dir = band_spool / "cell"
        assert not cell_dir.exists() or list(cell_dir.iterdir()) == []
    finally:
        monkeypatch.setattr(zz, "_make_cell_provider", old_make)
        monkeypatch.setattr(zz.za, "extract_minitile", old_extract)
        monkeypatch.setattr(
            zz, "_resolve_m33_preparation_pipeline", old_resolve
        )


def test_wiring_external_gpu_block_survives_global_max_n_prefilter(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    n, h, w, c = 20000, 4, 4, 3
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: False)
    selection = _m45_wire_selection(
        tmp_path, n=n, h=h, w=w, c=c, halo=2, tile=2,
        budget=1024 * 1024 * 1024, source_hw=(h, w),
    )
    vram = 2 * 1024 ** 3
    probe = {
        "available": True,
        "device": "synthetic-gpu",
        "cupy_version": "synthetic",
        "vram_total_bytes": vram,
        "vram_free_bytes": vram,
        "reason": None,
    }
    rec = zz._external_gpu_admission(
        selection,
        requested=True,
        probe=probe,
        n_frames=n,
        patch_hw=(h, w),
        channels=c,
        halo=2,
        cells_in_flight=1,
        active_scheduler=True,
        frozen_backend=None,
    )
    assert rec["admitted"] is True, rec
    assert rec["selected_backend"] == "gpu"
    assert rec["effective_backend"] == "gpu"
    assert rec["batch"]["positions"] == rec["batch"]["selected"]
    dense_tile = zgpu.choose_gpu_tile_size(
        n, 3, (h, w), vram
    )
    assert dense_tile is not None
    assert int(dense_tile) < int(zz.GPU_STREAMING_TILE_MINIMUM)

    selection = _m45_wire(
        selection, tmp_path=tmp_path, source_hw=(h, w),
        output_dir=None, gauge_mode="global",
        max_n_frames=n, channels=c, halo_px=2,
        worst_patch_hw=(h, w),
        descs=[types.SimpleNamespace(shape_hw=(h, w))],
    )
    po = selection["prepare_once"]
    assert po["enabled"] is True, po
    opts = po["options"]
    plan = po["plan"]
    max_bh = max(
        int(e["reduction_block_hw"][0]) for e in plan["extents"]
    )
    max_bw = max(
        int(e["reduction_block_hw"][1]) for e in plan["extents"]
    )
    positions = int(
        zext.resolve_column_batch(
            int(selection["column_batch"]),
            interior_hw=(max_bh, max_bw),
            channels=c,
        )["batch_positions"]
    )
    binding = zext.validate_prepare_once_gpu_admission(
        rec,
        n_frames=n,
        channels=c,
        actual_positions=positions,
        actual_interior_hw=(max_bh, max_bw),
        a1_host_peak_bytes=int(opts["ram_budget_bytes"]),
        a1_ram_budget_bytes=int(selection["phase_budget_bytes"]),
    )
    assert binding["ok"] is True, binding
    assert binding["cap_not_enlarged"] is True
    assert binding["original_device_budget_bytes"] == int(
        rec["device"]["budget_bytes"]
    )
    # The binding never enlarges the originally admitted device cap.
    tight = dict(rec)
    tight["device"] = dict(rec["device"])
    tight["device"]["budget_bytes"] = 1
    tight["device"]["block_budget_bytes"] = 1
    declined = zext.validate_prepare_once_gpu_admission(
        tight,
        n_frames=n,
        channels=c,
        actual_positions=positions,
        actual_interior_hw=(max_bh, max_bw),
        a1_host_peak_bytes=int(opts["ram_budget_bytes"]),
        a1_ram_budget_bytes=int(selection["phase_budget_bytes"]),
    )
    assert declined["ok"] is False
    assert declined["reason"] == "gpu_admission_exceeds_device_cap"


def test_wiring_quarantine_preserved_blocks_cleanup_and_redispatch(tmp_path):
    root = tmp_path / "spool"
    root.mkdir()
    spool = zext.ExternalSpool(
        zext.ExternalSpoolSpec(
            root=str(root), n_frames=4, height=2, width=2, channels=1,
            halo_px=0, tile_size=None, cell_id="cell",
            attempt_id="quarantined", owner_token="tok",
        )
    )
    marker_path = spool.attempt_dir / zext.QUARANTINE_MARKER_NAME
    marker_path.write_text(
        '{"schema":"zemosaic-a1-quarantine-v1",'
        '"reason":"preparation_drain_incomplete"}',
        encoding="utf-8",
    )
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert spool.attempt_dir.is_dir()
    report = zext.discard_stale_for_cell(
        root, "cell", owner_token="tok"
    )
    assert report["attempts_seen"] == 1
    assert report["quarantine_preserved"] == 1
    assert report["discarded_stale"] == 0
    assert report["discarded_same_owner"] == 0
    assert spool.attempt_dir.is_dir()
    cleanup = zext.cleanup_after_commit(root, "cell", owner_token="tok")
    assert cleanup["quarantine_preserved"] == 1
    assert cleanup["cleaned_committed"] == 0
    assert spool.attempt_dir.is_dir()
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        zext.ExternalSpool(
            zext.ExternalSpoolSpec(
                root=str(root), n_frames=4, height=2, width=2, channels=1,
                halo_px=0, tile_size=None, cell_id="cell",
                attempt_id="retry", owner_token="tok",
            )
        )
    assert not (root / "cell" / "retry").exists()


def test_wiring_default_checkpoints_banded_plan_falls_back_legacy(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.delenv(zz._TILE_CHECKPOINT_ENV, raising=False)
    assert zz._tile_checkpoints_requested() is True
    kw = dict(
        n=20, h=512, w=512, c=3, halo=4, tile=128,
        budget=300 * 1024 * 1024, source_hw=(512, 512),
    )
    first = _m45_wire_selection(tmp_path / "banded-on", **kw)
    phase_before = int(first["phase_budget_bytes"])
    host_before = int(first["host_peak_bytes"])
    first = _m45_wire(
        first, tmp_path=tmp_path / "banded-on",
        output_dir=tmp_path / "out-banded-on", gauge_mode="global",
        max_n_frames=20, channels=3, halo_px=4,
        worst_patch_hw=(512, 512),
        descs=[types.SimpleNamespace(shape_hw=(512, 512))],
    )
    po = first["prepare_once"]
    assert po["enabled"] is False, po
    assert po["reason"] == (
        "durable_tile_checkpoints_require_whole_cell_prepare_once"
    )
    assert po["options"] is None
    assert int(first["phase_budget_bytes"]) == phase_before
    assert int(first["host_peak_bytes"]) == host_before

    # Same real planner without the checkpoint requirement proves the plan is
    # genuinely banded (so the default-checkpoint fallback is the only reason
    # A1 is not selected here).
    second = _m45_wire_selection(tmp_path / "banded-off", **kw)
    second = _m45_wire(
        second, tmp_path=tmp_path / "banded-off",
        output_dir=None, gauge_mode="global",
        max_n_frames=20, channels=3, halo_px=4,
        worst_patch_hw=(512, 512),
        descs=[types.SimpleNamespace(shape_hw=(512, 512))],
    )
    po2 = second["prepare_once"]
    assert po2["enabled"] is True, po2
    assert po2["options"]["planned_mode"] == "banded"
    assert po2["options"]["planned_extent_count"] > 1
    assert po2["options"]["max_extent_rows"] == int(
        po2["plan"]["band_rows"]
    )
    assert po2["options"]["checkpoint_tile_size"] is None
    assert int(second["host_peak_bytes"]) <= int(
        second["phase_budget_bytes"]
    )


def test_wiring_real_bundle_gpu_admitted_and_declined_bounds(
    tmp_path, monkeypatch
):
    import zemosaic.zemosaic_zegrid_mode as zz

    REAL_FLOORS = zal.ScientificFloors
    monkeypatch.setattr(
        zal, "ScientificFloors",
        lambda **_kw: REAL_FLOORS(
            min_patch_area_px=1, min_contributors=1,
            max_halo_overhead=1e9,
        ),
    )

    class _HugeInmem:
        def predict_bound_bytes(self, n, area):
            return 1 << 40

        def predict_peak_bytes(self, n, area):
            return 1 << 40

    monkeypatch.setattr(zal, "FITTED_MEMORY_MODEL", _HugeInmem())
    monkeypatch.setattr(
        zz, "_estimate_streaming_bytes",
        lambda n, hw, tile=zz.STREAM_TILE_SIZE, channels=3, **_kw: 1 << 40,
    )
    monkeypatch.setattr(zpar, "_PER_WORKER_BASELINE_BYTES", 0)
    monkeypatch.setattr(rcontract, "PROCESS_BASELINE_BYTES", 0)
    monkeypatch.setattr(zpar, "_CACHE_PER_WORKER_FOOTPRINT_BYTES", 0)
    monkeypatch.setattr(zpar, "cache_footprint_bytes", lambda px: 0)
    monkeypatch.setattr(zpar, "gauge_footprint_bytes", lambda px: 0)
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 512 * 1024 * 1024)
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.delenv(zz._TILE_CHECKPOINT_ENV, raising=False)

    def _make_tan(i, h, w, scale, ra_step, source_path):
        from astropy.wcs import WCS

        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * ra_step, 30.0]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
        wcs.array_shape = (h, w)
        return zg.FrameDescriptor(
            frame_id=zg.FrameId(f"d{i}.fits"),
            source_path=str(source_path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        )

    descs = []
    for index in range(3):
        path = tmp_path / f"g{index}.fits"
        path.write_bytes((f"gpu-frame-{index}-" * 64).encode("utf-8"))
        descs.append(_make_tan(index, 40, 40, 0.001, 0.004, path))
    canvas = zg.build_canvas(descs)
    raw = 375_000_000
    vram = 2 * 1024 ** 3
    probe = {
        "available": True,
        "device": "synthetic-gpu",
        "cupy_version": "synthetic",
        "vram_total_bytes": vram,
        "vram_free_bytes": vram,
        "reason": None,
    }

    def _bundle(tag):
        return zz._build_execution_bundle(
            canvas, descs, None,
            raw_available_bytes=int(raw),
            budget_bytes=rcontract.plan_budget_bytes(raw),
            pinned_layout=(2, 2),
            halo_px=4,
            cpu_count=4,
            cache_root=tmp_path / f"cache-{tag}",
            output_dir=tmp_path / f"out-{tag}",
            gpu_used=True,
            gpu_requested=True,
            gpu_probe=dict(probe),
            vram_budget_bytes=vram,
            active_scheduler=True,
            cell_gauge_mode="global",
        )

    def _assert_consistent(bundle, host_peak):
        contract = bundle.external_contract
        assert int(contract["host_peak_bytes"]) == int(host_peak)
        assert int(bundle.plan["stack_total_bytes"]) == int(host_peak)
        assert int(bundle.plan["aggregate_bytes"]) == int(host_peak)
        assert int(bundle.plan["cache_total_bytes"]) == 0
        assert int(bundle.envelope.stack_total_bytes) == int(host_peak)
        assert int(bundle.envelope.aggregate_bytes) == int(host_peak)
        assert int(bundle.per_cell_footprint) == int(host_peak)
        assert int(bundle.cell_tasks[0][5]) == int(host_peak)
        assert int(bundle.envelope.aggregate_bytes) <= int(
            bundle.envelope.budget_bytes
        )

    bundle_gpu = _bundle("gpu")
    assert bundle_gpu.chosen_mode == "external"
    assert bundle_gpu.gpu_used is True
    assert bundle_gpu.gpu_pre_execution_fallback["reason"] == (
        "gpu_stream_host_ram_infeasible"
    )
    contract_gpu = bundle_gpu.external_contract
    assert contract_gpu["backend"] == "gpu"
    assert bundle_gpu.external_gpu["admitted"] is True
    assert contract_gpu["checkpoint_root"] is not None
    assert contract_gpu["prepare_once"]["enabled"] is True
    assert contract_gpu["prepare_once"][
        "gpu_admission_binding"
    ]["ok"] is True
    _assert_consistent(
        bundle_gpu, int(contract_gpu["host_peak_bytes"])
    )

    # GPU-declined branch: the real A1 binding is stubbed to decline; the
    # bundle must truthfully record effective CPU, keep A1 enabled on CPU and
    # still carry the SAME A1 host peak through plan/envelope/contract/task.
    monkeypatch.setattr(
        zz.zext, "validate_prepare_once_gpu_admission",
        lambda *args, **kwargs: {
            "schema": "zemosaic-prepare-once-gpu-admission-binding-v1",
            "ok": False,
            "reason": "gpu_admission_exceeds_device_cap",
            "detail": "synthetic cap decline",
            "cap_not_enlarged": True,
        },
    )
    bundle_declined = _bundle("gpu-declined")
    assert bundle_declined.chosen_mode == "external"
    assert bundle_declined.gpu_used is False
    contract_declined = bundle_declined.external_contract
    assert contract_declined["backend"] == "cpu"
    assert bundle_declined.external_gpu["admitted"] is False
    assert bundle_declined.external_gpu["selected_backend"] == "cpu"
    assert bundle_declined.external_gpu["effective_backend"] == "cpu"
    assert bundle_declined.external_gpu["reason"] == (
        "gpu_admission_exceeds_device_cap"
    )
    assert bundle_declined.gpu_pre_execution_fallback["reason"] == (
        "gpu_admission_exceeds_device_cap"
    )
    assert contract_declined["checkpoint_root"] is not None
    assert contract_declined["prepare_once"]["enabled"] is True
    assert contract_declined["prepare_once"][
        "gpu_admission_binding"
    ]["ok"] is False
    _assert_consistent(
        bundle_declined, int(contract_declined["host_peak_bytes"])
    )


# ---------------------------------------------------------------------------
# ZM-M45 A1-WIRING rework-2 — real ACTIVE ingress / GUI backend control
# ---------------------------------------------------------------------------

class _IngressCaptureStop(Exception):
    """Test-only sentinel raised after capturing the real admitted seam."""


def _active_ingress_fixture(
    tmp_path, monkeypatch, *, n=150, h=24, w=24, c=3, halo=8,
    vram_free=80 * 1024 ** 2, storage_effective="dense",
    fallback_count=0, pinned_layout=(1, 1),
    available_memory_bytes=4 * 1024 ** 3,
    durable_store_dir=None, durable_store_budget_bytes=64 * 1024 ** 2,
    write_frames=False, frame_crval_offsets=None,
    science_backend="gpu", gpu_enabled=True,
):
    import zemosaic.zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import gpu_readiness as zgr
    from zemosaic.core.zegrid import run_resume as zres
    from zemosaic.core.zegrid import scheduler as zsched
    from zemosaic.core.zegrid import storage_profile as zsp

    REAL_FLOORS = zal.ScientificFloors
    monkeypatch.setattr(
        zal, "ScientificFloors",
        lambda **_kw: REAL_FLOORS(
            min_patch_area_px=1, min_contributors=1,
            max_halo_overhead=1e9,
        ),
    )

    class _HugeInmem:
        def predict_bound_bytes(self, n_, area):
            return 1 << 40

        def predict_peak_bytes(self, n_, area):
            return 1 << 40

    monkeypatch.setattr(zal, "FITTED_MEMORY_MODEL", _HugeInmem())
    monkeypatch.setattr(
        zz, "_estimate_streaming_bytes",
        lambda n_, hw, tile=zz.STREAM_TILE_SIZE, channels=3, **_kw: max(
            1, int(tile)
        ) * 1_000_000,
    )
    monkeypatch.setattr(zpar, "_PER_WORKER_BASELINE_BYTES", 0)
    monkeypatch.setattr(rcontract, "PROCESS_BASELINE_BYTES", 0)
    monkeypatch.setattr(zpar, "_CACHE_PER_WORKER_FOOTPRINT_BYTES", 0)
    monkeypatch.setattr(zpar, "cache_footprint_bytes", lambda px: 0)
    monkeypatch.setattr(zpar, "gauge_footprint_bytes", lambda px: 0)
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(
        zz, "available_memory_bytes",
        lambda: int(available_memory_bytes),
    )
    _eff_profile = (
        zsp.STORAGE_PROFILE_BOUNDED
        if str(storage_effective) == "bounded"
        else zsp.STORAGE_PROFILE_DENSE
    )
    monkeypatch.setattr(zz, "_STORAGE_REQUESTED", zsp.STORAGE_PROFILE_AUTO)
    monkeypatch.setattr(zz, "_STORAGE_EFFECTIVE", _eff_profile)
    monkeypatch.setattr(zz, "_STORAGE_FALLBACK_COUNT", int(fallback_count))
    monkeypatch.setattr(zz, "_STORAGE_TRANSITIONS", [])
    monkeypatch.setattr(zz, "_STORAGE_DENSE_REFUSAL", None)
    monkeypatch.setattr(
        zz, "_STACK_STORAGE_PROFILE", _eff_profile
    )
    monkeypatch.delenv(zz._TILE_CHECKPOINT_ENV, raising=False)
    monkeypatch.setattr(
        zz.zgr, "probe_gpu_readiness_safe",
        lambda *a, **k: types.SimpleNamespace(),
    )
    monkeypatch.setattr(
        zz, "_restored_gauge_resident_bytes", lambda gauge: 1024
    )
    monkeypatch.setattr(
        zz.zart, "precheck_gauge_import", lambda *a, **k: None
    )

    offsets = (
        [(0.0, 0.0)] * int(n)
        if frame_crval_offsets is None
        else [tuple(float(v) for v in pair) for pair in frame_crval_offsets]
    )
    if len(offsets) != int(n):
        raise ValueError("frame_crval_offsets must match n")

    def _make_tan_header(i=0):
        from astropy.wcs import WCS

        dx, dy = offsets[int(i)]
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + dx, 30.0 + dy]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        wcs.array_shape = (h, w)
        return wcs.to_header(relax=True).tostring()

    descs = [
        zg.FrameDescriptor(
            frame_id=zg.FrameId(f"f{i:05d}.fits"),
            source_path=str(tmp_path / "in" / f"f{i:05d}.fits"),
            shape_hw=(h, w),
            wcs_header=_make_tan_header(i),
            header_sha256="",
            instrument="",
        )
        for i in range(int(n))
    ]
    rows = [
        {
            "frame_id": f"f{i:05d}.fits",
            "content_sha256": f"{i + 1:064x}",
            "nbytes": 16,
            "order": int(i),
            "role": "light",
        }
        for i in range(int(n))
    ]
    if write_frames:
        import hashlib
        from astropy.io import fits
        from astropy.wcs import WCS

        in_dir = tmp_path / "in"
        in_dir.mkdir(parents=True, exist_ok=True)
        for i, desc in enumerate(descs):
            rng = np.random.default_rng(1000 + i)
            hdr = WCS(desc.wcs_header).to_header(relax=True)
            data = (
                1000.0 + 10.0 * rng.standard_normal((int(h), int(w)))
            ).astype(np.float32)
            fits.PrimaryHDU(data=data, header=hdr).writeto(
                desc.source_path, overwrite=True
            )
            raw = Path(desc.source_path).read_bytes()
            rows[i]["content_sha256"] = hashlib.sha256(raw).hexdigest()
            rows[i]["nbytes"] = int(len(raw))

    from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig

    _gauge_obj = _varying_fixed(int(n), int(c), seed=13)
    _gauge_obj.coefficients[0, :, 0] = 1.0
    _gauge_obj.coefficients[0, :, 1] = 0.0

    def _import_gauge(*args, **kwargs):
        return (
            _gauge_obj,
            [str(d.frame_id.logical_path) for d in descs],
            str(descs[0].frame_id.logical_path),
            {
                "gauge_path": "synthetic-gauge.json",
                "origin_run_id": "synthetic-origin",
                "gauge_sha256": "a" * 64,
                "artifact_sha256": "b" * 64,
            },
        )

    monkeypatch.setattr(zz.zart, "import_gauge_artifact", _import_gauge)
    monkeypatch.setattr(
        zz, "_build_frame_descriptors",
        lambda frames_info, input_folder, progress_callback, *, sip_mode="keep": (
            list(descs), []
        ),
    )
    monkeypatch.setattr(
        zz, "_r55_frame_input_rows", lambda ds: [dict(row) for row in rows]
    )

    science_config = MiniTileScienceConfig(
        normalization="none", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        backend=str(science_backend), taper="footprint", taper_px=1.0,
        taper_floor=0.0, reference_index=0, equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2,
        cell_gauge_mode="global",
    )
    zconfig = types.SimpleNamespace(
        temporary_work_dir="",
        zegrid_gauge_counts_decoupling=False,
    )
    if durable_store_dir is not None:
        zconfig.zegrid_durable_store_dir = str(durable_store_dir)
        zconfig.zegrid_durable_store_budget_bytes = int(
            durable_store_budget_bytes
        )
        zconfig.zegrid_resource_recovery_enabled = False
        zconfig.zegrid_resume_mode = "never"
    if gpu_enabled:
        free = int(vram_free)
        total = max(int(free), 128 * 1024 ** 2)
        policy = zgr.VramPolicy()
        budget = int(
            policy.candidate(free, policy.initial_percent).budget_bytes
        )
        gpu_context = {
            "requested": True,
            "available": True,
            "effective": True,
            "device": "synthetic-gpu",
            "cupy_version": "synthetic",
            "vram_total_bytes": int(total),
            "vram_free_bytes": int(free),
            "vram_budget_bytes": int(budget),
            "fallback_reason": None,
        }
    else:
        gpu_context = {
            "requested": False,
            "available": False,
            "effective": False,
            "device": None,
            "cupy_version": None,
            "vram_total_bytes": 0,
            "vram_free_bytes": 0,
            "vram_budget_bytes": 0,
            "fallback_reason": "disabled_for_cpu_reference",
        }
    gauge_import = {
        "gauge_path": "synthetic-gauge.json",
        "origin_run_json": {"schema": "synthetic-origin"},
        "origin_run_json_path": "synthetic-run.json",
    }
    logs: list = []

    def _callback(*args, **kwargs):
        if args:
            logs.append(str(args[0]))

    def _run(out_dir=None, *, resume_mode="never", with_gauge_import=True):
        del logs[:]
        out = tmp_path / "out" if out_dir is None else Path(out_dir)
        return zz._run_single(
            [None] * int(n),
            str(tmp_path / "in"),
            str(out),
            progress_callback=_callback,
            science_config=science_config,
            zconfig=zconfig,
            pinned_layout=pinned_layout,
            gpu_context=dict(gpu_context),
            halo_px=int(halo),
            scheduler_mode=zsched.MODE_ACTIVE,
            resume_mode=resume_mode,
            gauge_import=(
                dict(gauge_import) if bool(with_gauge_import) else None
            ),
        )

    return types.SimpleNamespace(
        zz=zz, zsp=zsp, descs=descs, rows=rows,
        science_config=science_config, zconfig=zconfig,
        gpu_context=gpu_context, gauge_import=gauge_import,
        logs=logs, run=_run, n=int(n), h=int(h), w=int(w), c=int(c),
    )


def test_active_ingress_resident_vram_refusal_promotes_real_external_a1_gpu(
    tmp_path, monkeypatch
):
    fx = _active_ingress_fixture(tmp_path, monkeypatch)
    zz = fx.zz
    assert zz._tile_checkpoints_requested() is True
    captured = {}
    original_admit_ext = zz._r55_active_admit_external

    def _captured_admit_ext(*, initial_bundle, decision):
        captured["initial_bundle"] = initial_bundle
        captured["decision"] = decision
        captured["admitted"] = original_admit_ext(
            initial_bundle=initial_bundle, decision=decision
        )
        raise _IngressCaptureStop()

    monkeypatch.setattr(
        zz, "_r55_active_admit_external", _captured_admit_ext
    )
    with pytest.raises(_IngressCaptureStop):
        fx.run()

    assert any(
        "resident GPU VRAM refusal" in line
        and "external A1 GPU ADMITTED" in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert any(
        "IMPORTED from a verified artifact" in line for line in fx.logs
    )
    assert any("R55_REFUSE_VRAM" in line for line in fx.logs)

    promoted = captured["initial_bundle"]
    assert promoted.chosen_mode == "external"
    assert promoted.stack_working_set == zz.WORKING_SET_EXTERNAL
    assert tuple(int(v) for v in promoted.envelope.layout) == (1, 1)
    assert promoted.gpu_used is True
    contract = promoted.external_contract
    assert contract["class"] == zz.WORKING_SET_EXTERNAL
    assert contract["backend"] == "gpu"
    assert contract["prepare_once"]["enabled"] is True
    assert contract["prepare_once"]["reason"] == "fresh_external_a1_admitted"
    assert contract["prepare_once"]["gpu_admission_binding"]["ok"] is True
    assert contract["checkpoint_root"] is not None
    assert contract["prepare_once_options"] is not None
    assert contract["prepare_once_options"]["checkpoint_tile_size"] == int(
        contract["tile_size"]
    )
    assert promoted.external_gpu["admitted"] is True
    assert promoted.external_gpu["selected_backend"] == "gpu"
    assert promoted.external_gpu["effective_backend"] == "gpu"
    assert promoted.envelope.aggregate_bytes <= promoted.envelope.budget_bytes
    _host_peak = int(contract["host_peak_bytes"])
    assert int(promoted.envelope.stack_total_bytes) == _host_peak
    assert int(promoted.envelope.aggregate_bytes) == _host_peak
    assert int(promoted.plan["stack_total_bytes"]) == _host_peak
    assert int(promoted.plan["aggregate_bytes"]) == _host_peak
    assert int(promoted.per_cell_footprint) == _host_peak

    decision = captured["decision"]
    assert decision.working_set_class == zz.WORKING_SET_EXTERNAL
    admitted_bundle, _cand, mapping, _adm, _trail = captured["admitted"]
    assert admitted_bundle.chosen_mode == "external"
    assert admitted_bundle.gpu_used is True
    assert int(mapping["units_in_flight"]) == 1
    assert admitted_bundle.plan["gpu_serialized"] is True
    assert int(admitted_bundle.envelope.stack_total_bytes) == _host_peak
    assert int(admitted_bundle.envelope.aggregate_bytes) == _host_peak
    assert int(admitted_bundle.envelope.aggregate_bytes) <= int(
        admitted_bundle.envelope.budget_bytes
    )
    task = admitted_bundle.cell_tasks[0]
    assert len(task) == 9 and task[8] == zz._CELL_INPUT_WINDOWED
    assert task[4] == "external"
    assert int(task[5]) == _host_peak
    ext_info = task[7]
    assert ext_info["backend"] == "gpu"
    assert ext_info["class"] == zz.WORKING_SET_EXTERNAL
    assert ext_info["prepare_once"]["enabled"] is True
    assert ext_info["prepare_once_options"]["checkpoint_tile_size"] == int(
        ext_info["tile_size"]
    )
    assert ext_info["host_peak_bytes"] == _host_peak
    assert ext_info["gpu"]["admitted"] is True
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_BOUNDED
    assert zz._STORAGE_FALLBACK_COUNT == 1
    assert any(
        t.get("phase") == "resident_gpu_vram_external_a1"
        for t in zz._STORAGE_TRANSITIONS
    )


def test_active_ingress_bounded_profile_resident_vram_refusal_promotes_external_a1_gpu(
    tmp_path, monkeypatch
):
    fx = _active_ingress_fixture(
        tmp_path, monkeypatch, storage_effective="bounded", fallback_count=1
    )
    zz = fx.zz
    captured = {}
    original_admit_ext = zz._r55_active_admit_external

    def _captured_admit_ext(*, initial_bundle, decision):
        captured["initial_bundle"] = initial_bundle
        captured["decision"] = decision
        captured["admitted"] = original_admit_ext(
            initial_bundle=initial_bundle, decision=decision
        )
        raise _IngressCaptureStop()

    monkeypatch.setattr(
        zz, "_r55_active_admit_external", _captured_admit_ext
    )
    with pytest.raises(_IngressCaptureStop):
        fx.run()
    assert any(
        "resident GPU VRAM refusal" in line
        and "external A1 GPU ADMITTED" in line
        for line in fx.logs
    ), fx.logs[-30:]
    promoted = captured["initial_bundle"]
    assert promoted.chosen_mode == "external"
    assert promoted.stack_working_set == zz.WORKING_SET_EXTERNAL
    assert promoted.gpu_used is True
    contract = promoted.external_contract
    assert contract["backend"] == "gpu"
    assert contract["prepare_once"]["enabled"] is True
    assert contract["prepare_once"]["gpu_admission_binding"]["ok"] is True
    assert contract["checkpoint_root"] is not None
    assert contract["prepare_once_options"]["checkpoint_tile_size"] == int(
        contract["tile_size"]
    )
    admitted_bundle, _cand, mapping, _adm, _trail = captured["admitted"]
    assert admitted_bundle.gpu_used is True
    assert int(mapping["units_in_flight"]) == 1
    task = admitted_bundle.cell_tasks[0]
    assert task[4] == "external"
    assert task[7]["backend"] == "gpu"
    assert task[7]["prepare_once"]["enabled"] is True
    assert task[7]["prepare_once_options"]["checkpoint_tile_size"] == int(
        task[7]["tile_size"]
    )
    # No new profile transition: the already-bounded run keeps its exact
    # policy provenance and fallback count.
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_BOUNDED
    assert zz._STORAGE_FALLBACK_COUNT == 1
    assert list(zz._STORAGE_TRANSITIONS) == []


def _capture_cpu_decision_after_fallback(zz, captured):
    original = zz._r55_active_decide

    def _wrapped(*args, **kwargs):
        captured["bundle"] = kwargs.get("bundle")
        captured["decision"] = original(*args, **kwargs)
        raise _IngressCaptureStop()

    return _wrapped


def test_active_ingress_resident_vram_refusal_keeps_fallback_when_external_refuses(
    tmp_path, monkeypatch
):
    fx = _active_ingress_fixture(tmp_path, monkeypatch)
    zz = fx.zz
    monkeypatch.setattr(
        zz, "_select_external_fallback",
        lambda **kwargs: {
            "refused": True,
            "reason": "disk_envelope_unavailable",
            "detail": "synthetic external refusal",
            "trials": [],
            "free_bytes": 0,
        },
    )
    captured = {}
    monkeypatch.setattr(
        zz, "_r55_active_decide",
        _capture_cpu_decision_after_fallback(zz, captured),
    )
    with pytest.raises(_IngressCaptureStop):
        fx.run()
    assert any(
        "external A1 GPU admission attempt unavailable" in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert any("R55_REFUSE_VRAM" in line for line in fx.logs)
    assert not any(
        "external A1 GPU ADMITTED" in line for line in fx.logs
    )
    assert captured["bundle"].chosen_mode != "external"
    assert captured["bundle"].stack_working_set != zz.WORKING_SET_EXTERNAL
    assert (
        getattr(captured["decision"], "working_set_class", "")
        != zz.WORKING_SET_EXTERNAL
    )
    # The speculative profile switch was not committed: old path/profile
    # and fallback/refusal semantics are unchanged.
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_DENSE
    assert zz._STORAGE_FALLBACK_COUNT == 0
    assert list(zz._STORAGE_TRANSITIONS) == []
    assert zz._STORAGE_DENSE_REFUSAL is None


def test_active_ingress_resident_vram_refusal_keeps_fallback_when_external_gpu_not_genuine(
    tmp_path, monkeypatch
):
    fx = _active_ingress_fixture(tmp_path, monkeypatch)
    zz = fx.zz

    def _external_gpu_refused(*args, **kwargs):
        return {
            "schema": zz.zgex.GPU_EXTERNAL_SCHEMA,
            "admitted": False,
            "selected_backend": "cpu",
            "effective_backend": "cpu",
            "reason": "vram_and_host_refused",
            "detail": "synthetic external GPU admission refusal",
            "batch": {"selected": 0, "positions": 0},
            "device": {"budget_bytes": 0, "block_budget_bytes": 0},
            "host": {"phase_budget_bytes": 0},
            "policy": {},
        }

    monkeypatch.setattr(zz, "_external_gpu_admission", _external_gpu_refused)
    captured = {}
    monkeypatch.setattr(
        zz, "_r55_active_decide",
        _capture_cpu_decision_after_fallback(zz, captured),
    )
    with pytest.raises(_IngressCaptureStop):
        fx.run()
    assert any(
        "external A1 GPU was not genuinely admitted" in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert any("R55_REFUSE_VRAM" in line for line in fx.logs)
    assert not any(
        "external A1 GPU ADMITTED" in line for line in fx.logs
    )
    assert captured["bundle"].chosen_mode != "external"
    assert captured["bundle"].stack_working_set != zz.WORKING_SET_EXTERNAL
    assert (
        getattr(captured["decision"], "working_set_class", "")
        != zz.WORKING_SET_EXTERNAL
    )
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_DENSE
    assert zz._STORAGE_FALLBACK_COUNT == 0
    assert list(zz._STORAGE_TRANSITIONS) == []


def test_active_ingress_promotion_guard_keeps_old_resume_and_non_vram_constraints():
    import zemosaic.zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import gpu_readiness as zgr

    reason = zgr.REASON_REFUSE_VRAM
    assert zz._r55_external_a1_gpu_promotion_allowed(
        reason_code=reason,
        frozen_admission=None,
        resume_boot=None,
        resume_geometry=None,
    ) is True
    assert zz._r55_external_a1_gpu_promotion_allowed(
        reason_code="R55_REFUSE_HOST_RAM",
        frozen_admission=None,
        resume_boot=None,
        resume_geometry=None,
    ) is False
    for kwargs in (
        {"frozen_admission": {"backend": "gpu", "tile_px": 64}},
        {"resume_boot": object()},
        {"resume_geometry": (object(), {}, {})},
    ):
        args = {
            "reason_code": reason,
            "frozen_admission": None,
            "resume_boot": None,
            "resume_geometry": None,
        }
        args.update(kwargs)
        assert zz._r55_external_a1_gpu_promotion_allowed(**args) is False


def test_external_grid_candidates_order_bounds_and_no_hardcoded_grid(
    monkeypatch,
):
    import zemosaic.zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import auto_layout as zal_local

    REAL_FLOORS = zal_local.ScientificFloors
    monkeypatch.setattr(
        zal_local, "ScientificFloors",
        lambda **_kw: REAL_FLOORS(
            min_patch_area_px=1, min_contributors=1,
            max_halo_overhead=1e9,
        ),
    )
    canvas = types.SimpleNamespace(width=1200, height=1600)
    footprints = types.SimpleNamespace(median_w=100.0, median_h=100.0)
    cands = zz._r55_external_grid_candidates(
        canvas=canvas,
        footprints=footprints,
        initial_layout=(12, 16),
        current_layout=(4, 5),
        auto_layout_allowed=True,
        halo_px=8,
        halo_policy=None,
        max_candidates=3,
    )
    assert [c["layout"] for c in cands[:2]] == [(12, 16), (4, 5)]
    assert [c["source"] for c in cands[:2]] == [
        "initial_auto", "current_bundle",
    ]
    assert len(cands) == 5
    finer = cands[2:]
    assert all(c["source"] == "finer_auto" for c in finer)
    assert all(int(c["refinement_rank"]) > 192 for c in finer)
    assert [int(c["refinement_rank"]) for c in finer] == sorted(
        int(c["refinement_rank"]) for c in finer
    )
    assert len({c["layout"] for c in cands}) == len(cands)

    # No hardcoded 12x16: another initial/current pair gives its own order and
    # a different finer family from the same geometry arithmetic.
    other = zz._r55_external_grid_candidates(
        canvas=types.SimpleNamespace(width=360, height=560),
        footprints=types.SimpleNamespace(median_w=100.0, median_h=80.0),
        initial_layout=(3, 7),
        current_layout=(2, 4),
        auto_layout_allowed=True,
        halo_px=8,
        halo_policy=None,
        max_candidates=2,
    )
    assert [c["layout"] for c in other[:2]] == [(3, 7), (2, 4)]
    assert all(c["source"] == "finer_auto" for c in other[2:])
    assert len(other) <= 4

    # Explicit/pinned layout: only the CURRENT grid; never an initial substitute
    # nor any finer Auto candidate.
    explicit = zz._r55_external_grid_candidates(
        canvas=canvas,
        footprints=footprints,
        initial_layout=(12, 16),
        current_layout=(4, 5),
        auto_layout_allowed=False,
        halo_px=8,
        halo_policy=None,
        max_candidates=8,
    )
    assert explicit == [{
        "layout": (4, 5),
        "refinement_rank": 20,
        "source": "current_bundle",
        "factor": None,
    }]


def test_plan_bundle_auto_shared_state_preserves_first_auto_grid_and_index(
    monkeypatch,
):
    import zemosaic.zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import storage_profile as zsp

    monkeypatch.setattr(zz, "_STORAGE_REQUESTED", zsp.STORAGE_PROFILE_AUTO)
    monkeypatch.setattr(zz, "_STORAGE_EFFECTIVE", zsp.STORAGE_PROFILE_DENSE)
    monkeypatch.setattr(zz, "_STORAGE_FALLBACK_COUNT", 0)
    monkeypatch.setattr(zz, "_STORAGE_TRANSITIONS", [])
    monkeypatch.setattr(zz, "_STORAGE_DENSE_REFUSAL", None)
    monkeypatch.setattr(
        zz, "_STACK_STORAGE_PROFILE", zsp.STORAGE_PROFILE_DENSE
    )
    calls = []
    state = {}

    def _fake_build(canvas, descs, footprints, **kwargs):
        attempt_state = kwargs.get("attempt_state")
        calls.append({
            "footprints": footprints,
            "attempt_state": attempt_state,
            "gauge_memory_model": kwargs.get("gauge_memory_model"),
        })
        if attempt_state is not None:
            attempt_state.setdefault(
                "initial_layout",
                {"layout": [12, 16], "refinement_rank": 192},
            )
            attempt_state["footprints"] = {"synthetic": "footprints"}
            attempt_state["gauge_memory_model"] = {"synthetic": "gauge"}
        if len(calls) == 1:
            raise zz.zpar.ModeInfeasible("dense memory miss")
        assert footprints == {"synthetic": "footprints"}
        assert kwargs.get("gauge_memory_model") == {"synthetic": "gauge"}
        attempt_state["last_layout"] = {
            "layout": [4, 5], "refinement_rank": 20,
        }
        return types.SimpleNamespace(
            footprints={"synthetic": "footprints"},
            gauge_memory_model={"synthetic": "gauge"},
        )

    monkeypatch.setattr(zz, "_build_execution_bundle", _fake_build)
    logs = []
    result = zz._plan_bundle_auto(
        canvas=types.SimpleNamespace(),
        descs=[],
        footprints=None,
        raw=1000,
        budget=900,
        active=True,
        emit=lambda msg, lvl="INFO": logs.append((msg, lvl)),
        attempt_state=state,
    )
    assert result.footprints == {"synthetic": "footprints"}
    assert len(calls) == 2
    assert calls[0]["attempt_state"] is state
    assert calls[1]["attempt_state"] is state
    assert calls[1]["footprints"] == {"synthetic": "footprints"}
    assert calls[1]["gauge_memory_model"] == {"synthetic": "gauge"}
    assert state["initial_layout"]["layout"] == [12, 16]
    assert state["last_layout"]["layout"] == [4, 5]
    assert state["footprints"] == {"synthetic": "footprints"}
    assert zz._STORAGE_EFFECTIVE == zsp.STORAGE_PROFILE_BOUNDED
    assert zz._STORAGE_FALLBACK_COUNT == 1


def test_external_a1_gpu_candidate_status_budgets_binding_and_checkpoints():
    import zemosaic.zemosaic_zegrid_mode as zz
    import copy

    def _stub():
        contract = {
            "class": zz.WORKING_SET_EXTERNAL,
            "backend": "gpu",
            "prepare_once": {
                "enabled": True,
                "reason": "fresh_external_a1_admitted",
                "detail": "ok",
                "gpu_admission_binding": {
                    "ok": True,
                    "reason": "gpu_admission_bound",
                },
            },
            "prepare_once_options": {
                "checkpoint_tile_size": 128,
            },
            "tile_size": 128,
            "checkpoint_root": "/synthetic/checkpoints",
        }
        return types.SimpleNamespace(
            chosen_mode="external",
            gpu_used=True,
            external_contract=contract,
            external_gpu={
                "admitted": True,
                "selected_backend": "gpu",
                "effective_backend": "gpu",
            },
            envelope=types.SimpleNamespace(
                layout=(2, 2),
                aggregate_bytes=100,
                budget_bytes=200,
            ),
            cell_tasks=[
                (None, None, None, None, "external", 100),
                (None, None, None, None, "external", 150),
            ],
        )

    status = zz._r55_external_a1_gpu_candidate_status(
        _stub(), checkpoints_required=True, expected_layout=(2, 2)
    )
    assert status["ok"] is True
    assert status["reason"] == "external_a1_gpu_genuine"

    cases = [
        (
            lambda c: c.external_contract.update({"backend": "cpu"}),
            "backend_not_gpu",
        ),
        (
            lambda c: c.external_contract["prepare_once"].update(
                {"enabled": False, "reason": "durable_tile_checkpoints_..."}
            ),
            "prepare_once_disabled",
        ),
        (
            lambda c: c.external_contract["prepare_once"][
                "gpu_admission_binding"
            ].update({"ok": False, "reason": "cap"}),
            "gpu_admission_binding_failed",
        ),
        (
            lambda c: c.external_contract.update({"checkpoint_root": None}),
            "checkpoint_root_missing",
        ),
        (
            lambda c: c.external_contract["prepare_once_options"].update(
                {"checkpoint_tile_size": 64}
            ),
            "checkpoint_tile_mismatch",
        ),
        (
            lambda c: c.envelope.__setattr__("aggregate_bytes", 201),
            "envelope_budget_exceeded",
        ),
        (
            lambda c: c.cell_tasks.__setitem__(
                1, (None, None, None, None, "external", 201)
            ),
            "cell_task_budget_exceeded",
        ),
        (
            lambda c: setattr(c, "gpu_used", False),
            "gpu_used_false",
        ),
    ]
    for mutate, expected in cases:
        candidate = _stub()
        mutate(candidate)
        status = zz._r55_external_a1_gpu_candidate_status(
            candidate, checkpoints_required=True, expected_layout=(2, 2)
        )
        assert status["ok"] is False, expected
        assert status["reason"] == expected

    mismatch = _stub()
    status = zz._r55_external_a1_gpu_candidate_status(
        mismatch, checkpoints_required=True, expected_layout=(4, 5)
    )
    assert status["ok"] is False
    assert status["reason"] == "layout_mismatch"

    # checkpoints not required: no checkpoint root/tile demand.
    no_cp = _stub()
    no_cp.external_contract["checkpoint_root"] = None
    no_cp.external_contract["prepare_once_options"]["checkpoint_tile_size"] = None
    status = zz._r55_external_a1_gpu_candidate_status(
        no_cp, checkpoints_required=False, expected_layout=(2, 2)
    )
    assert status["ok"] is True
    assert copy.deepcopy(_stub().external_contract)[
        "prepare_once"
    ]["enabled"] is True


def test_active_ingress_auto_grid_search_banded_checkpoints_to_finer_whole_cell(
    tmp_path, monkeypatch
):
    # M45-like metadata fixture: Auto layout starts at a grid whose cell needs
    # bands (checkpoint-required -> A1 external refused); the bounded finer
    # grid is whole-cell A1 GPU admitted with valid binding/checkpoints.
    fx = _active_ingress_fixture(
        tmp_path, monkeypatch, n=150, h=512, w=512, c=3, halo=8,
        vram_free=80 * 1024 ** 2, pinned_layout=None,
        available_memory_bytes=282 * 1024 ** 2,
    )
    zz = fx.zz
    assert zz._tile_checkpoints_requested() is True
    captured = {}
    original_admit_ext = zz._r55_active_admit_external

    def _captured_admit_ext(*, initial_bundle, decision):
        captured["initial_bundle"] = initial_bundle
        captured["decision"] = decision
        captured["admitted"] = original_admit_ext(
            initial_bundle=initial_bundle, decision=decision
        )
        raise _IngressCaptureStop()

    monkeypatch.setattr(
        zz, "_r55_active_admit_external", _captured_admit_ext
    )
    with pytest.raises(_IngressCaptureStop):
        fx.run()
    assert any(
        "external A1 GPU was not genuinely admitted" in line
        and "a1_reason='durable_tile_checkpoints_require_whole_cell_prepare_once'"
        in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert any(
        "resident GPU VRAM refusal" in line
        and "external A1 GPU ADMITTED" in line
        and "grid 3x3" in line
        and "source=finer_auto" in line
        for line in fx.logs
    ), fx.logs[-30:]

    promoted = captured["initial_bundle"]
    assert promoted.chosen_mode == "external"
    assert promoted.stack_working_set == zz.WORKING_SET_EXTERNAL
    assert promoted.gpu_used is True
    assert tuple(promoted.envelope.layout) == (3, 3)
    contract = promoted.external_contract
    assert contract["backend"] == "gpu"
    assert contract["prepare_once"]["enabled"] is True
    assert contract["prepare_once"]["gpu_admission_binding"]["ok"] is True
    assert contract["checkpoint_root"] is not None
    assert contract["prepare_once_options"]["checkpoint_tile_size"] == int(
        contract["tile_size"]
    )
    _host_peak = int(contract["host_peak_bytes"])
    assert int(promoted.envelope.stack_total_bytes) == _host_peak
    assert int(promoted.envelope.aggregate_bytes) == _host_peak
    assert int(promoted.envelope.aggregate_bytes) <= int(
        promoted.envelope.budget_bytes
    )
    admitted_bundle, _cand, mapping, _adm, _trail = captured["admitted"]
    assert admitted_bundle.gpu_used is True
    assert int(mapping["units_in_flight"]) == 1
    assert tuple(admitted_bundle.envelope.layout) == (3, 3)
    task = admitted_bundle.cell_tasks[0]
    assert task[4] == "external"
    assert task[7]["backend"] == "gpu"
    assert task[7]["prepare_once"]["enabled"] is True
    assert task[7]["prepare_once_options"]["checkpoint_tile_size"] == int(
        task[7]["tile_size"]
    )
    assert int(task[5]) == _host_peak
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_BOUNDED
    assert any(
        t.get("phase") == "resident_gpu_vram_external_a1"
        for t in zz._STORAGE_TRANSITIONS
    )


def test_active_ingress_auto_grid_all_candidates_refused_no_mutation_no_gauge_stack(
    tmp_path, monkeypatch
):
    fx = _active_ingress_fixture(
        tmp_path, monkeypatch, n=150, h=256, w=256, c=3, halo=8,
        vram_free=80 * 1024 ** 2, pinned_layout=None,
        available_memory_bytes=232 * 1024 ** 2,
    )
    zz = fx.zz
    build_calls = []
    original_build = zz._build_execution_bundle

    def _refuse_external(**kwargs):
        build_calls.append(kwargs.get("pinned_layout"))
        raise zz.zal.LayoutInfeasible(
            "synthetic external selector refusal",
            refusal={"kind": "disk", "source": "synthetic"},
        )

    # Only external forced candidate builds (grid probes) are refused; the
    # initial dense Auto bundle still builds normally.
    def _build_wrapper(*args, **kwargs):
        if bool(kwargs.get("force_external")):
            return _refuse_external(**kwargs)
        return original_build(*args, **kwargs)

    monkeypatch.setattr(zz, "_build_execution_bundle", _build_wrapper)
    captured = {}
    monkeypatch.setattr(
        zz, "_r55_active_decide",
        _capture_cpu_decision_after_fallback(zz, captured),
    )
    with pytest.raises(_IngressCaptureStop):
        fx.run()
    assert len(build_calls) > 1, build_calls
    assert all(
        "no external A1 GPU grid candidate was genuinely admitted" in line
        or "external A1 GPU admission attempt unavailable" in line
        for line in fx.logs
        if "resident GPU VRAM refusal" in line
    )
    assert any(
        "no external A1 GPU grid candidate was genuinely admitted" in line
        and f"among {len(build_calls)} candidate(s)" in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert not any(
        "external A1 GPU ADMITTED" in line for line in fx.logs
    )
    assert not any(
        "computing global photometric gauge" in line for line in fx.logs
    )
    assert captured["bundle"].chosen_mode != "external"
    assert captured["bundle"].stack_working_set != zz.WORKING_SET_EXTERNAL
    assert (
        getattr(captured["decision"], "working_set_class", "")
        != zz.WORKING_SET_EXTERNAL
    )
    # No probe mutated the profile/bundle/identity; old fallback survived.
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_DENSE
    assert zz._STORAGE_FALLBACK_COUNT == 0
    assert list(zz._STORAGE_TRANSITIONS) == []
    assert list((tmp_path / "out").glob("**/*stack*")) == []


def test_active_ingress_imported_gauge_incompatible_refused_before_grid_search(
    tmp_path, monkeypatch
):
    fx = _active_ingress_fixture(
        tmp_path, monkeypatch, n=150, h=256, w=256, c=3, halo=8,
        vram_free=80 * 1024 ** 2, pinned_layout=None,
        available_memory_bytes=232 * 1024 ** 2,
    )
    zz = fx.zz
    build_calls = []
    original_build = zz._build_execution_bundle

    def _count_build(*args, **kwargs):
        build_calls.append(kwargs.get("pinned_layout"))
        return original_build(*args, **kwargs)

    monkeypatch.setattr(zz, "_build_execution_bundle", _count_build)
    monkeypatch.setattr(
        zz.zart, "precheck_gauge_import",
        lambda *a, **k: (_ for _ in ()).throw(
            ValueError("synthetic incompatible imported gauge")
        ),
    )
    with pytest.raises(ValueError, match="synthetic incompatible"):
        fx.run()
    assert any(
        "gauge import REFUSED" in line
        and "synthetic incompatible" in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert build_calls == []
    assert not any(
        "grid candidate" in line or "external A1 GPU" in line
        for line in fx.logs
    )
    assert zz._STORAGE_EFFECTIVE == fx.zsp.STORAGE_PROFILE_DENSE
    assert zz._STORAGE_FALLBACK_COUNT == 0


# ---------------------------------------------------------------------------
# ZM-M45-A1 rework-wiring-4 — REAL _run_single end-to-end tests (no
# _IngressCaptureStop): multi-cell external A1 GPU, durable store/checkpoints,
# bit-exact CPU parity, partial/complete resume and column_batch continuity.
# ---------------------------------------------------------------------------

_E2E_MULTI_CELL_OFFSETS = [
    (-0.014, -0.014)
] * 7 + [(0.014, 0.014)]


def _e2e_multi_cell_fixture(
    tmp_path, monkeypatch, *, durable_store_dir=None,
    science_backend="gpu", gpu_enabled=True,
):
    return _active_ingress_fixture(
        tmp_path,
        monkeypatch,
        n=8,
        h=4,
        w=4,
        c=3,
        halo=8,
        vram_free=80 * 1024 ** 2,
        pinned_layout=(3, 3),
        available_memory_bytes=512 * 1024 ** 2,
        durable_store_dir=durable_store_dir,
        write_frames=True,
        frame_crval_offsets=_E2E_MULTI_CELL_OFFSETS,
        science_backend=science_backend,
        gpu_enabled=gpu_enabled,
    )


def test_terminal_cpu_wave_releases_writer_even_with_retained_tracebacks(
    tmp_path, monkeypatch
):
    """The caller may retain errors from both the fresh and resumed waves."""
    from zemosaic.core.zegrid import run_resume as zres

    store = tmp_path / "store"
    # Use the standard synthetic host, not the 512 MiB pressure fixture:
    # the frozen admission must remain feasible on the second pass.
    fx = _active_ingress_fixture(
        tmp_path, monkeypatch, n=8, h=4, w=4, pinned_layout=(3, 3),
        durable_store_dir=store, write_frames=True,
        frame_crval_offsets=_E2E_MULTI_CELL_OFFSETS,
        science_backend="cpu", gpu_enabled=False,
    )
    original = fx.zz._cpu_durable_commit
    retained = []
    committed = []

    class CommitInterrupted(RuntimeError):
        pass

    def interrupt(state, registry, cell_id, receipt, **kwargs):
        assert cell_id not in committed
        if len(committed) > len(retained):
            # The store must still exclude a concurrent writer during work.
            with pytest.raises(zres.ResumeLocked):
                zres.ResumeBootstrap.open(store)
            raise CommitInterrupted("before next commit")
        result = original(state, registry, cell_id, receipt, **kwargs)
        committed.append(cell_id)
        return result

    monkeypatch.setattr(fx.zz, "_cpu_durable_commit", interrupt)
    for mode in ("never", "auto"):
        with pytest.raises(CommitInterrupted, match="before next commit") as error:
            fx.run(resume_mode=mode, with_gauge_import=(mode == "never"))
        retained.append(error.value)
        assert len(committed) == len(retained)
        boot = zres.ResumeBootstrap.open(store)
        try:
            assert not boot.finalized
            plan = boot.plan(boot.expected_cell_ids)
            assert sorted(plan["completed_cell_ids"]) == sorted(committed)
        finally:
            boot.close()
    assert all(exc.__traceback__ is not None for exc in retained)


def _mock_numpy_gpu_backend(monkeypatch, fx):
    zz = fx.zz
    monkeypatch.setattr(
        zz.zext, "_resolve_backend", lambda backend: str(backend)
    )
    monkeypatch.setattr(zz.zext, "_get_xp", lambda backend: np)
    monkeypatch.setattr(
        zz.zgpu, "probe_gpu_backend", lambda *a, **k: dict(fx.gpu_context)
    )


def _assert_mosaic_fits_bit_equal(gpu_fits_path, cpu_fits_path):
    from astropy.io import fits

    _gpu = Path(gpu_fits_path)
    _cpu = Path(cpu_fits_path)
    sci_g = fits.getdata(str(_gpu))
    sci_c = fits.getdata(str(_cpu))
    assert sci_g.shape == sci_c.shape
    assert sci_g.dtype == sci_c.dtype
    assert np.array_equal(sci_g, sci_c, equal_nan=True)
    cov_g = fits.getdata(str(_gpu.with_name("mosaic_grid_coverage.fits")))
    cov_c = fits.getdata(str(_cpu.with_name("mosaic_grid_coverage.fits")))
    assert cov_g.shape == cov_c.shape
    assert np.array_equal(cov_g, cov_c, equal_nan=True)


def _run_cpu_reference(tmp_path, monkeypatch, *, subdir="cpu_ref"):
    import json

    _ref_dir = tmp_path / subdir
    _fx_cpu = _e2e_multi_cell_fixture(
        _ref_dir,
        monkeypatch,
        durable_store_dir=None,
        science_backend="cpu",
        gpu_enabled=False,
    )
    _fits_cpu = _fx_cpu.run()
    _man_cpu = json.loads(
        (_ref_dir / "out" / "zegrid_manifest.json").read_text()
    )
    assert _man_cpu["gpu"]["actually_used"] is False
    assert _man_cpu["gpu"]["final_backend"] == "cpu"
    return _fits_cpu


def _assert_a1_gpu_cell_storage(cell_record, *, checkpoints=True):
    storage = cell_record.get("storage") or {}
    po = storage.get("prepare_once") or {}
    assert po.get("mode") == "whole_cell", po
    assert po.get("refused") is False, po
    assert po.get("effective_backend") == "gpu", po
    assert int(po.get("cpu_blocks") or 0) == 0, po
    assert int(po.get("gpu_blocks") or 0) >= 1, po
    binding = po.get("gpu_admission_binding") or {}
    assert binding.get("ok") is True, binding
    assert binding.get("cap_not_enlarged") is True, binding
    assert (cell_record.get("external") or {}).get("backend", {}).get(
        "effective"
    ) == "gpu"
    if checkpoints:
        tcp = storage.get("tile_checkpoints") or {}
        assert tcp.get("schema") == (
            "zemosaic-zegrid-tile-checkpoint-runtime-v1"
        )
        assert tcp.get("requested_backend") == "gpu"
        assert tcp.get("effective_backend") == "gpu"
        assert int(tcp.get("tile_total") or 0) >= 1
        assert int(tcp.get("recomputed_tiles") or 0) >= 1


def test_e2e_external_a1_gpu_full_run_with_empty_cells_durable_store_cpu_parity(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "gpu_run"
    store_dir = root / "store"
    fx = _e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    _mock_numpy_gpu_backend(monkeypatch, fx)
    res_gpu = fx.run()
    assert Path(res_gpu).is_file()
    assert Path(res_gpu).name == "mosaic_grid.fits"

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    assert tuple(int(v) for v in (
        man["layout"]["nx"], man["layout"]["ny"]
    )) == (3, 3)
    cells = [c for c in man["cells"]]
    assert len(cells) == 9
    complete = [c for c in cells if c["status"] == "complete"]
    empty = [c for c in cells if c["status"] == "empty"]
    assert len(complete) == 6
    assert len(empty) == 3
    assert sorted(man["complete_cells"]) == sorted(
        c["cell_id"] for c in complete
    )
    assert sorted(man["incomplete_cells"]) == sorted(
        c["cell_id"] for c in empty
    )
    assert int(man["hole_pixels"]) > 0
    for cell in cells:
        assert cell["backend_used"] == "gpu"
    for cell in complete:
        assert cell["working_set"] == "external_spool"
        _assert_a1_gpu_cell_storage(cell)
        assert int(cell["external"]["tile_size"]) == 128

    assert man["gpu"]["used"] is True
    assert man["gpu"]["actually_used"] is True
    assert man["gpu"]["final_backend"] == "gpu"
    assert int(man["gpu"]["gpu_executed_cells"]) == 6
    assert int(man["gpu"]["executed_this_attempt"]) == 9
    assert man["gpu"]["durable_historical_execution"] is None
    assert man["working_set"]["class"] == "external_spool"
    assert man["working_set"]["backend"] == "gpu"
    assert man["working_set"]["gpu"]["admitted"] is True
    assert int(man["working_set"]["host_peak_bytes"]) == int(
        man["working_set"]["phase_budgets"]["host_peak_bytes"]
    )
    assert int(man["working_set"]["host_peak_bytes"]) == int(
        man["working_set"]["host_components"]["peak_bytes"]
    )
    assert any(
        "external A1 GPU ADMITTED" in line
        and "grid 3x3" in line
        for line in fx.logs
    ), fx.logs[-30:]
    assert any("gpu_serialized=True" in line for line in fx.logs)
    assert any(
        "pmap: serial (workers=1" in line for line in fx.logs
    )

    store = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        records = list(store.iter_commit_records())
        assert len(records) == 9
        by_status = {}
        for rec in records:
            assert rec.backend == "gpu"
            by_status.setdefault(rec.status, []).append(rec.cell_id)
        assert len(by_status.get("COMPLETE", [])) == 6
        assert len(by_status.get("EMPTY_VALIDATED", [])) == 3
    finally:
        store.close()

    _fits_cpu = _run_cpu_reference(tmp_path, monkeypatch)
    _assert_mosaic_fits_bit_equal(res_gpu, _fits_cpu)


def test_e2e_partial_resume_auto_restores_artifacts_keeps_a1_gpu_no_recompute(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "gpu_resume"
    store_dir = root / "store"
    fx = _e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    original_ext = zz._run_cell_external
    interrupted_calls = []

    def _interrupt_third(*args, **kwargs):
        interrupted_calls.append(kwargs.get("cell_id"))
        if len(interrupted_calls) == 3:
            raise RuntimeError("synthetic interruption after two commits")
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _interrupt_third)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        fx.run()
    assert len(interrupted_calls) == 3

    state_path = store_dir / "state.json"
    state_before = json.loads(state_path.read_text())
    assert state_before["finalized"] is False
    ws_before = state_before["admission"]["working_set"]
    assert ws_before["class"] == "external_spool"
    assert ws_before["prepare_once_enabled"] is True
    assert int(ws_before["checkpoint_tile_size"]) == 128
    assert (store_dir / "gauge.json").is_file()
    assert (store_dir / "geometry.json").is_file()
    store0 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        committed_before = list(store0.iter_commit_records())
        assert len(committed_before) == 2
        assert all(rec.status == "COMPLETE" for rec in committed_before)
        assert all(rec.backend == "gpu" for rec in committed_before)
        committed_ids = {rec.cell_id for rec in committed_before}
    finally:
        store0.close()
    assert committed_ids == {"r0000c0000", "r0000c0001"}

    resumed_calls = []

    def _count_resumed(*args, **kwargs):
        resumed_calls.append(kwargs.get("cell_id"))
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _count_resumed)
    res_resume = fx.run(resume_mode="auto", with_gauge_import=False)
    assert Path(res_resume).is_file()
    assert set(resumed_calls) == {
        "r0000c0002", "r0002c0000", "r0002c0001", "r0002c0002"
    }
    assert committed_ids.isdisjoint(resumed_calls)
    assert not any(cid.startswith("r0001") for cid in resumed_calls)

    assert any(
        "resume artifacts RESTORED" in line
        and "3x3" in line
        and "gauge" in line
        for line in fx.logs
    ), fx.logs[-40:]
    assert any(
        "global photometric gauge RESTORED from the durable artifact" in line
        for line in fx.logs
    )
    assert not any(
        "IMPORTED from a verified artifact" in line for line in fx.logs
    )
    assert any(
        "resume plan — expected=9 complete=2 empty_validated=0 pending=7"
        in line for line in fx.logs
    ), fx.logs[-40:]

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    resumed_pending = {"r0000c0002", "r0002c0000", "r0002c0001", "r0002c0002"}
    for cell in man["cells"]:
        assert cell["backend_used"] == "gpu"
        if cell["cell_id"] in resumed_pending:
            _assert_a1_gpu_cell_storage(cell)
    assert set(man["complete_cells"]) == {
        "r0000c0000", "r0000c0001", "r0000c0002",
        "r0002c0000", "r0002c0001", "r0002c0002",
    }
    assert set(man["incomplete_cells"]) == {
        "r0001c0000", "r0001c0001", "r0001c0002",
    }
    assert man["gpu"]["actually_used"] is True
    assert man["gpu"]["final_backend"] == "gpu"
    assert int(man["gpu"]["gpu_executed_cells"]) == 4
    assert int(man["gpu"]["executed_this_attempt"]) == 7
    hist = man["gpu"]["durable_historical_execution"]
    assert isinstance(hist, dict)
    assert hist["backend"] == "gpu"
    assert int(hist["cells"]) == 2
    assert hist["backend_counts"]["gpu"] == 2
    assert int(hist["executed_this_attempt"]) == 0
    assert man["working_set"]["class"] == "external_spool"
    assert man["working_set"]["backend"] == "gpu"

    state_after = json.loads(state_path.read_text())
    assert state_after["finalized"] is True
    ws_after = state_after["admission"]["working_set"]
    assert ws_after["prepare_once_enabled"] is True
    assert int(ws_after["checkpoint_tile_size"]) == 128
    store1 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        records = list(store1.iter_commit_records())
        assert len(records) == 9
        assert all(rec.backend == "gpu" for rec in records)
    finally:
        store1.close()

    fits_cpu = _run_cpu_reference(tmp_path, monkeypatch)
    _assert_mosaic_fits_bit_equal(res_resume, fits_cpu)


def test_e2e_complete_resume_nonfinalized_replays_assembly_zero_restack_preserves_a1(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "gpu_complete"
    store_dir = root / "store"
    fx = _e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    original_assemble = zz.zmosaic.assemble_canvas

    def _interrupt_before_assembly(*args, **kwargs):
        raise RuntimeError("synthetic interruption before assembly")

    monkeypatch.setattr(
        zz.zmosaic, "assemble_canvas", _interrupt_before_assembly
    )
    with pytest.raises(RuntimeError, match="before assembly"):
        fx.run()
    state_before = json.loads((store_dir / "state.json").read_text())
    assert state_before["finalized"] is False
    store0 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        committed = list(store0.iter_commit_records())
        assert len(committed) == 9
        assert all(rec.backend == "gpu" for rec in committed)
    finally:
        store0.close()
    assert not (root / "out" / "zegrid_manifest.json").exists()

    monkeypatch.setattr(zz.zmosaic, "assemble_canvas", original_assemble)
    original_ext = zz._run_cell_external
    replay_calls = []

    def _count_replay(*args, **kwargs):
        replay_calls.append(kwargs.get("cell_id"))
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _count_replay)
    res_complete = fx.run(resume_mode="auto", with_gauge_import=False)
    assert Path(res_complete).is_file()
    assert replay_calls == []
    assert any(
        "COMPLETE resume replay — executed_this_attempt=0" in line
        for line in fx.logs
    ), fx.logs[-40:]
    assert any(
        "durable replay assembly — this attempt executed 0 cell stacks"
        in line for line in fx.logs
    ), fx.logs[-40:]
    assert any(
        "Replaying assembly/finishing" in line
        or "replaying assembly/finishing" in line
        for line in fx.logs
    ), fx.logs[-40:]

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    assert len(man["cells"]) == 9
    assert len(man["complete_cells"]) == 6
    assert len(man["incomplete_cells"]) == 3
    for cell in man["cells"]:
        assert cell["backend_used"] == "gpu"
        if cell["status"] == "complete":
            _assert_a1_gpu_cell_storage(cell)
    assert man["gpu"]["actually_used"] is False
    assert man["gpu"]["final_backend"] == "cpu"
    assert int(man["gpu"]["gpu_executed_cells"]) == 0
    assert int(man["gpu"]["executed_this_attempt"]) == 0
    hist = man["gpu"]["durable_historical_execution"]
    assert isinstance(hist, dict)
    assert hist["backend"] == "gpu"
    assert int(hist["cells"]) == 9
    assert hist["backend_counts"]["gpu"] == 9
    assert int(hist["executed_this_attempt"]) == 0
    assert man["working_set"]["class"] == "external_spool"
    assert man["working_set"]["backend"] == "gpu"
    state_after = json.loads((store_dir / "state.json").read_text())
    assert state_after["finalized"] is True
    assert (
        state_after["admission"]["working_set"]["prepare_once_enabled"]
        is True
    )
    assert int(
        state_after["admission"]["working_set"]["checkpoint_tile_size"]
    ) == 128
    store1 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        assert len(list(store1.iter_commit_records())) == 9
    finally:
        store1.close()

    fits_cpu = _run_cpu_reference(tmp_path, monkeypatch)
    _assert_mosaic_fits_bit_equal(res_complete, fits_cpu)


def test_e2e_wave_column_batch_shrink_preserves_a1_whole_cell_gpu_across_waves(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "gpu_shrink"
    store_dir = root / "store"
    fx = _e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    original_ext = zz._run_cell_external
    calls = []

    def _lower_ram_after_first(*args, **kwargs):
        result = original_ext(*args, **kwargs)
        calls.append(kwargs.get("cell_id"))
        if len(calls) == 1:
            monkeypatch.setattr(
                zz, "available_memory_bytes", lambda: 320 * 1024 ** 2
            )
        return result

    monkeypatch.setattr(
        zz, "_run_cell_external", _lower_ram_after_first
    )
    res_shrink = fx.run()
    assert Path(res_shrink).is_file()
    assert len(calls) == 6
    shrink_lines = [
        line for line in fx.logs
        if "frozen external column_batch SHRUNK" in line
    ]
    assert shrink_lines, fx.logs[-40:]
    assert "414 -> " in shrink_lines[0]

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    bt = man["working_set"]["batch_transition"]
    assert int(bt["from_batch"]) == 414
    assert int(bt["to_batch"]) < 414
    assert bt["identity_unchanged"] is True
    assert int(bt["plan_generation"]) == 0
    assert "whole-cell" in bt["reason"]
    to_batch = int(bt["to_batch"])

    state = json.loads((store_dir / "state.json").read_text())
    transitions = state["column_batch_transitions"]
    assert len(transitions) == 1
    assert int(transitions[0]["from_batch"]) == 414
    assert int(transitions[0]["to_batch"]) == to_batch
    assert transitions[0]["identity_unchanged"] is True
    ws_state = state["admission"]["working_set"]
    assert ws_state["class"] == "external_spool"
    assert int(ws_state["column_batch"]) == to_batch
    assert ws_state["prepare_once_enabled"] is True
    assert int(ws_state["checkpoint_tile_size"]) == 128
    assert state["finalized"] is True

    complete = [c for c in man["cells"] if c["status"] == "complete"]
    empty = [c for c in man["cells"] if c["status"] == "empty"]
    assert len(complete) == 6
    assert len(empty) == 3
    first_exec = None
    for cell in sorted(complete, key=lambda c: c["cell_id"]):
        assert cell["backend_used"] == "gpu"
        _assert_a1_gpu_cell_storage(cell)
        assert int(cell["external"]["tile_size"]) == 128
        executed_cb = int(cell["external"]["executed_column_batch"])
        if cell["cell_id"] == "r0000c0000":
            first_exec = executed_cb
        else:
            assert executed_cb < first_exec, (
                cell["cell_id"], executed_cb, first_exec
            )
    assert first_exec == 396
    for cell in empty:
        assert cell["backend_used"] == "gpu"
    assert man["gpu"]["actually_used"] is True
    assert man["gpu"]["final_backend"] == "gpu"
    assert int(man["gpu"]["gpu_executed_cells"]) == 6
    assert man["working_set"]["backend"] == "gpu"

    store = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        records = list(store.iter_commit_records())
        assert len(records) == 9
        assert all(rec.backend == "gpu" for rec in records)
    finally:
        store.close()

    fits_cpu = _run_cpu_reference(tmp_path, monkeypatch)
    _assert_mosaic_fits_bit_equal(res_shrink, fits_cpu)


def test_cell_external_task_info_projects_contributor_count_without_enlarging_caps():
    import zemosaic.zemosaic_zegrid_mode as zz

    gpu_record = {
        "schema": zz.zgex.GPU_EXTERNAL_SCHEMA,
        "admitted": True,
        "selected_backend": "gpu",
        "effective_backend": "gpu",
        "n_frames": 7,
        "channels": 3,
        "batch": {"selected": 414, "positions": 414},
        "device": {
            "budget_bytes": 75497472,
            "block_budget_bytes": 58720256,
            "block_positions": 414,
        },
        "host": {"phase_budget_bytes": 420159843, "batch": 414},
        "policy": {"fixed_residual_bytes": 16777216},
    }
    info = {
        "class": zz.WORKING_SET_EXTERNAL,
        "backend": "gpu",
        "tile_size": 128,
        "gpu": gpu_record,
    }
    mem_one = types.SimpleNamespace(patch_ids=("f00000.fits",))
    projected = zz._cell_external_task_info(info, mem_one)
    assert projected is not info
    assert projected["gpu"] is not gpu_record
    assert int(projected["gpu"]["n_frames"]) == 1
    assert int(projected["gpu"]["admitted_n_frames"]) == 7
    assert (
        projected["gpu"]["cell_projection"]
        == "actual_n_frames_le_admitted"
    )
    for key in (
        "schema", "admitted", "selected_backend", "effective_backend",
        "n_frames", "channels", "batch", "device", "host", "policy",
    ):
        if key in ("n_frames", "admitted_n_frames", "cell_projection"):
            continue
        assert projected["gpu"][key] == gpu_record[key]
    assert projected["gpu"]["batch"] is gpu_record["batch"]
    assert projected["gpu"]["device"] is gpu_record["device"]
    assert int(info["gpu"]["n_frames"]) == 7
    assert "admitted_n_frames" not in info["gpu"]

    mem_equal = types.SimpleNamespace(
        patch_ids=tuple(f"f{i:05d}.fits" for i in range(7))
    )
    unchanged = zz._cell_external_task_info(info, mem_equal)
    assert unchanged["gpu"] == gpu_record
    assert "admitted_n_frames" not in unchanged["gpu"]

    mem_more = types.SimpleNamespace(
        patch_ids=tuple(f"f{i:05d}.fits" for i in range(8))
    )
    unprojected = zz._cell_external_task_info(info, mem_more)
    assert unprojected["gpu"] == gpu_record
    assert int(unprojected["gpu"]["n_frames"]) == 7


# ---------------------------------------------------------------------------
# ZM-M45-A1 rework-wiring-5 — F1/F2/O1/O3 regressions.
# ---------------------------------------------------------------------------

def _controlled_resume_gpu_batch_plan(zz, *, target_positions=200):
    """Wrap the real plan_external_gpu to simulate a lower-VRAM resume.

    The product VRAM floor (64 MiB) makes the tiny 3x3 fixture unable to
    naturally reach a device-block shrink below residual. This controlled
    wrapper preserves every real admission field but lowers the device block
    cap and selected batch, as a smaller VRAM observation would.
    """
    real_plan = zz.zgex.plan_external_gpu
    state = {}

    def _wrapped(**kwargs):
        rec = real_plan(**kwargs)
        if not rec.get("admitted"):
            return rec
        n = int(rec["n_frames"])
        frozen_b0 = int(rec["batch"]["requested"])
        rows, cols, selected = zz.zgex.block_geometry_for_positions(
            int(target_positions),
            interior_hw=tuple(kwargs["interior_hw"]),
            channels=int(kwargs["channels"]),
        )
        if int(selected) >= frozen_b0:
            return rec
        block_budget = int(zz.zgex.external_gpu_block_bytes(
            n_frames=n, positions=int(selected)
        ))
        device_budget = int(
            block_budget + int(zz.zgex.GPU_EXTERNAL_FIXED_RESIDUAL_BYTES)
        )
        rec["device"]["budget_bytes"] = int(device_budget)
        rec["device"]["block_budget_bytes"] = int(block_budget)
        rec["device"]["block_bytes"] = int(block_budget)
        rec["device"]["block_positions"] = int(selected)
        rec["batch"].update({
            "requested": int(frozen_b0),
            "selected": int(selected),
            "rows": int(rows),
            "cols": int(cols),
            "positions": int(selected),
            "clamped": True,
        })
        rec["host"]["batch"] = int(selected)
        rec["detail"] = (
            "controlled lower-VRAM resume: device block shrunk to "
            f"{int(selected)} positions ({int(block_budget)} B); "
            "real caps/geometry fields preserved"
        )
        state["selected"] = int(selected)
        state["block_budget"] = int(block_budget)
        return rec

    return _wrapped, real_plan, state


def test_e2e_resume_boundary_gpu_column_batch_shrink_preserves_a1_and_durable_state(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "gpu_resume_shrink"
    store_dir = root / "store"
    fx = _e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    original_ext = zz._run_cell_external
    calls = []

    def _interrupt_third(*args, **kwargs):
        calls.append(kwargs.get("cell_id"))
        if len(calls) == 3:
            raise RuntimeError("synthetic interruption before third cell")
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _interrupt_third)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        fx.run()
    assert len(calls) == 3

    state_before = json.loads((store_dir / "state.json").read_text())
    ws_before = state_before["admission"]["working_set"]
    assert ws_before["class"] == "external_spool"
    assert ws_before["prepare_once_enabled"] is True
    assert int(ws_before["checkpoint_tile_size"]) == 128
    frozen_b0 = int(ws_before["column_batch"])
    assert frozen_b0 > 200
    store0 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        committed_before = list(store0.iter_commit_records())
        assert len(committed_before) == 2
        committed_ids = {rec.cell_id for rec in committed_before}
        assert all(rec.backend == "gpu" for rec in committed_before)
    finally:
        store0.close()

    controlled_plan, real_plan, plan_state = _controlled_resume_gpu_batch_plan(
        zz, target_positions=200
    )
    monkeypatch.setattr(zz.zgex, "plan_external_gpu", controlled_plan)
    resumed_calls = []

    def _count_resumed(*args, **kwargs):
        resumed_calls.append(kwargs.get("cell_id"))
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _count_resumed)
    res_resume = fx.run(resume_mode="auto", with_gauge_import=False)
    assert Path(res_resume).is_file()
    selected = int(plan_state["selected"])
    assert 0 < selected < frozen_b0
    assert set(resumed_calls).isdisjoint(committed_ids)
    assert len(resumed_calls) >= 1

    state_after = json.loads((store_dir / "state.json").read_text())
    transitions = state_after["column_batch_transitions"]
    assert len(transitions) == 1
    tr = transitions[0]
    assert int(tr["from_batch"]) == frozen_b0
    assert int(tr["to_batch"]) == selected
    assert int(tr["frozen_batch"]) == frozen_b0
    assert tr["budget_domain"] == "gpu_device_block"
    assert int(tr["required_peak_bytes"]) > int(tr["phase_budget_bytes"])
    assert int(tr["admitted_peak_bytes"]) <= int(tr["phase_budget_bytes"])
    assert int(tr["required_peak_bytes"]) == int(
        zz.zgex.external_gpu_block_bytes(
            n_frames=7, positions=frozen_b0
        )
    )
    assert "GPU device block" in tr["reason"]
    assert "A1 prepare_once whole-cell contract preserved" in tr["reason"]
    ws_after = state_after["admission"]["working_set"]
    assert int(ws_after["column_batch"]) == selected
    assert ws_after["prepare_once_enabled"] is True
    assert int(ws_after["checkpoint_tile_size"]) == 128
    assert state_after["finalized"] is True

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    bt = man["working_set"]["batch_transition"]
    assert int(bt["from_batch"]) == frozen_b0
    assert int(bt["to_batch"]) == selected
    assert bt["budget_domain"] == "gpu_device_block"
    assert bt["identity_unchanged"] is True
    assert any(
        "frozen column_batch SHRUNK on resume — "
        f"{frozen_b0} -> {selected}" in line
        for line in fx.logs
    ), fx.logs[-40:]
    assert any(
        "resume batch verified — durable state "
        f"column_batch={selected} equals executed contract "
        f"column_batch={selected}" in line
        for line in fx.logs
    ), fx.logs[-40:]

    cells_by_id = {c["cell_id"]: c for c in man["cells"]}
    for cid in resumed_calls:
        cell = cells_by_id[cid]
        assert cell["status"] == "complete"
        assert cell["backend_used"] == "gpu"
        _assert_a1_gpu_cell_storage(cell)
        assert int(cell["external"]["tile_size"]) == 128
        assert int(cell["external"]["executed_column_batch"]) <= selected
    for cid in committed_ids:
        assert cells_by_id[cid]["status"] == "complete"
        assert cells_by_id[cid]["backend_used"] == "gpu"
        _assert_a1_gpu_cell_storage(cells_by_id[cid])
    assert man["gpu"]["actually_used"] is True
    assert man["gpu"]["final_backend"] == "gpu"
    assert int(man["gpu"]["gpu_executed_cells"]) == 4
    assert man["working_set"]["class"] == "external_spool"
    assert man["working_set"]["backend"] == "gpu"

    store1 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        records = list(store1.iter_commit_records())
        assert len(records) == 9
        assert all(rec.backend == "gpu" for rec in records)
    finally:
        store1.close()

    monkeypatch.setattr(zz.zgex, "plan_external_gpu", real_plan)
    fits_cpu = _run_cpu_reference(tmp_path, monkeypatch)
    _assert_mosaic_fits_bit_equal(res_resume, fits_cpu)


def test_reconcile_frozen_external_batch_transition_combined_host_and_gpu_shrink():
    import zemosaic.zemosaic_zegrid_mode as zz

    frozen_b0 = 414
    host_b1 = 300
    selected_s = 198
    gpu_record = {
        "schema": zz.zgex.GPU_EXTERNAL_SCHEMA,
        "admitted": True,
        "n_frames": 7,
        "device": {
            "block_budget_bytes": int(
                zz.zgex.external_gpu_block_bytes(
                    n_frames=7, positions=selected_s
                )
            ),
        },
    }
    host_transition = {
        "schema": "zemosaic-zegrid-frozen-batch-shrink-v1",
        "from_batch": frozen_b0,
        "to_batch": host_b1,
        "frozen_batch": frozen_b0,
        "required_peak_bytes": 500_000,
        "admitted_peak_bytes": 400_000,
        "phase_budget_bytes": 450_000,
        "reason": "frozen host batch shrink",
    }
    selection = {
        "column_batch": selected_s,
        "batch_transition": dict(host_transition),
        "gpu_batch_transition": {
            "from_batch": host_b1,
            "to_batch": selected_s,
            "reason": "controlled GPU shrink",
            "host_peak_bytes": 400_000,
        },
    }
    rec = zz._reconcile_frozen_external_batch_transition(
        selection,
        frozen_batch=frozen_b0,
        gpu_record=gpu_record,
        prepare_once_enabled=True,
    )
    assert selection["column_batch"] == selected_s
    assert selection["batch_transition"] == rec
    assert "gpu_batch_transition" not in selection
    assert rec["from_batch"] == frozen_b0
    assert rec["frozen_batch"] == frozen_b0
    assert rec["to_batch"] == selected_s
    assert rec["budget_domain"] == "gpu_device_block"
    assert rec["required_peak_bytes"] == int(
        zz.zgex.external_gpu_block_bytes(
            n_frames=7, positions=frozen_b0
        )
    )
    assert rec["admitted_peak_bytes"] == int(
        zz.zgex.external_gpu_block_bytes(
            n_frames=7, positions=selected_s
        )
    )
    assert (
        rec["required_peak_bytes"]
        > rec["phase_budget_bytes"]
        >= rec["admitted_peak_bytes"]
    )
    assert "external host peak and GPU device block" in rec["reason"]
    assert "A1 prepare_once whole-cell contract preserved" in rec["reason"]

    # Host-only shrink keeps the truthful host domain and mentions A1.
    host_only = {
        "column_batch": host_b1,
        "batch_transition": dict(host_transition),
    }
    rec_host = zz._reconcile_frozen_external_batch_transition(
        host_only,
        frozen_batch=frozen_b0,
        gpu_record=None,
        prepare_once_enabled=True,
    )
    assert rec_host["budget_domain"] == "host_peak"
    assert rec_host["to_batch"] == host_b1
    assert "A1 prepare_once whole-cell contract preserved" in rec_host[
        "reason"
    ]

    # Equal batch: no transition, stale candidate keys are cleared.
    same = {
        "column_batch": frozen_b0,
        "batch_transition": dict(host_transition),
        "gpu_batch_transition": {"from_batch": 300, "to_batch": 198},
    }
    assert zz._reconcile_frozen_external_batch_transition(
        same,
        frozen_batch=frozen_b0,
        gpu_record=gpu_record,
        prepare_once_enabled=True,
    ) is None
    assert "batch_transition" not in same
    assert "gpu_batch_transition" not in same

    # Growth and unprovable shrink fail closed.
    with pytest.raises(RuntimeError, match="growth refused"):
        zz._reconcile_frozen_external_batch_transition(
            {"column_batch": frozen_b0 + 1},
            frozen_batch=frozen_b0,
            gpu_record=None,
            prepare_once_enabled=True,
        )
    with pytest.raises(RuntimeError, match="cannot be proven"):
        zz._reconcile_frozen_external_batch_transition(
            {
                "column_batch": selected_s,
                "gpu_batch_transition": {
                    "from_batch": host_b1,
                    "to_batch": selected_s,
                },
            },
            frozen_batch=frozen_b0,
            gpu_record={
                "admitted": True,
                "n_frames": 7,
                "device": {"block_budget_bytes": 10_000_000},
            },
            prepare_once_enabled=True,
        )


def test_e2e_cpu_a1_external_durable_resume_abundant_ram_stays_external(
    tmp_path, monkeypatch
):
    import json

    root = tmp_path / "cpu_a1_resume"
    store_dir = root / "store"
    _stream_big = lambda *_a, **_k: 300 * 1024 ** 2
    _stream_normal = lambda *_a, _tile=128, **_k: max(1, int(_tile)) * 1_000_000
    fx = _active_ingress_fixture(
        root,
        monkeypatch,
        n=8,
        h=4,
        w=4,
        c=3,
        halo=8,
        vram_free=80 * 1024 ** 2,
        pinned_layout=(3, 3),
        available_memory_bytes=300 * 1024 ** 2,
        durable_store_dir=store_dir,
        write_frames=True,
        frame_crval_offsets=_E2E_MULTI_CELL_OFFSETS,
        science_backend="cpu",
        gpu_enabled=False,
    )
    zz = fx.zz
    monkeypatch.setattr(zz.zpar, "external_dispatch_reservation", lambda **kw: None)
    monkeypatch.setattr(zz, "_estimate_streaming_bytes", _stream_big)
    original_ext = zz._run_cell_external
    calls = []

    def _interrupt_third(*args, **kwargs):
        calls.append(kwargs.get("cell_id"))
        if len(calls) == 3:
            raise RuntimeError("interruption before third CPU cell")
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _interrupt_third)
    with pytest.raises(RuntimeError, match="interruption before third"):
        fx.run()
    assert len(calls) == 3

    state_before = json.loads((store_dir / "state.json").read_text())
    ws_before = state_before["admission"]["working_set"]
    assert ws_before["class"] == "external_spool"
    assert ws_before["prepare_once_enabled"] is True
    assert int(ws_before["checkpoint_tile_size"]) == 128
    assert state_before["finalized"] is False
    frozen_batch = int(ws_before["column_batch"])

    # Resume with abundant RAM and the normal streaming bound: without F2 the
    # frozen external CPU A1 store would take the ram_tile upgrade and fail.
    monkeypatch.setattr(zz, "_run_cell_external", original_ext)
    monkeypatch.setattr(zz, "_estimate_streaming_bytes", _stream_normal)
    monkeypatch.setattr(
        zz, "available_memory_bytes", lambda: 512 * 1024 ** 2
    )
    res_resume = fx.run(resume_mode="auto", with_gauge_import=False)
    assert Path(res_resume).is_file()
    assert any(
        "resume batch verified" in line for line in fx.logs
    ), fx.logs[-40:]
    assert not any(
        "working-set class UPGRADED" in line
        or "working-set class DOWNGRADED" in line
        for line in fx.logs
    ), fx.logs[-40:]

    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    assert man["working_set"]["class"] == "external_spool"
    assert man["working_set"]["backend"] == "cpu"
    assert len(man["complete_cells"]) == 6
    assert len(man["incomplete_cells"]) == 3
    for cell in man["cells"]:
        assert cell["backend_used"] == "cpu"
        if cell["status"] == "complete":
            storage = cell.get("storage") or {}
            po = storage.get("prepare_once") or {}
            assert cell.get("working_set") == "external_spool"
            assert po.get("mode") == "whole_cell"
            assert po.get("effective_backend") == "cpu"
            assert po.get("refused") is False
            tcp = storage.get("tile_checkpoints") or {}
            assert tcp.get("schema") == (
                "zemosaic-zegrid-tile-checkpoint-runtime-v1"
            )
            assert tcp.get("requested_backend") == "cpu"

    state_after = json.loads((store_dir / "state.json").read_text())
    ws_after = state_after["admission"]["working_set"]
    assert state_after["finalized"] is True
    assert ws_after["class"] == "external_spool"
    assert ws_after["prepare_once_enabled"] is True
    assert int(ws_after["checkpoint_tile_size"]) == 128
    assert int(ws_after["column_batch"]) == frozen_batch
    assert not state_after.get("working_set_transitions")

    # Bit-exact vs an uninterrupted fresh CPU external A1 run.
    full_root = tmp_path / "cpu_a1_full"
    fx_full = _active_ingress_fixture(
        full_root,
        monkeypatch,
        n=8,
        h=4,
        w=4,
        c=3,
        halo=8,
        vram_free=80 * 1024 ** 2,
        pinned_layout=(3, 3),
        available_memory_bytes=300 * 1024 ** 2,
        durable_store_dir=None,
        write_frames=True,
        frame_crval_offsets=_E2E_MULTI_CELL_OFFSETS,
        science_backend="cpu",
        gpu_enabled=False,
    )
    monkeypatch.setattr(zz.zpar, "external_dispatch_reservation", lambda **kw: None)
    monkeypatch.setattr(zz, "_estimate_streaming_bytes", _stream_big)
    res_full = fx_full.run()
    _assert_mosaic_fits_bit_equal(res_resume, res_full)


def test_e2e_auto_grid_promotion_durable_commit_assembly_fits_smoke(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "auto_run"
    store_dir = root / "store"
    fx = _active_ingress_fixture(
        root,
        monkeypatch,
        n=8,
        h=4,
        w=4,
        c=3,
        halo=8,
        vram_free=80 * 1024 ** 2,
        pinned_layout=None,
        available_memory_bytes=512 * 1024 ** 2,
        durable_store_dir=store_dir,
        write_frames=True,
        frame_crval_offsets=_E2E_MULTI_CELL_OFFSETS,
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    res = fx.run()
    assert Path(res).is_file()
    assert Path(res).name == "mosaic_grid.fits"
    assert any(
        "layout scan: CHOSEN" in line
        and "source=auto" in line
        and "origin=auto_refinement" in line
        for line in fx.logs
    ), fx.logs[-60:]
    man = json.loads(
        (root / "out" / "zegrid_manifest.json").read_text()
    )
    nx, ny = int(man["layout"]["nx"]), int(man["layout"]["ny"])
    assert (nx, ny) != (3, 3)
    layout = [nx, ny]
    assert list(man["working_set"]["layout"]) == layout
    ident = man["r55_scheduler"]["identity"]
    assert list(ident["layout"]) == layout
    assert len(man["cells"]) == nx * ny
    assert any(
        "external A1 GPU ADMITTED before gauge/stack at grid "
        f"{nx}x{ny}" in line
        for line in fx.logs
    ), fx.logs[-40:]
    complete = [c for c in man["cells"] if c["status"] == "complete"]
    empty = [c for c in man["cells"] if c["status"] == "empty"]
    assert len(complete) == 12
    assert len(empty) == 4
    assert len(ident["cell_ids"]) == len(complete)
    for cell in man["cells"]:
        assert cell["backend_used"] == "gpu"
    for cell in complete:
        _assert_a1_gpu_cell_storage(cell)
    assert man["gpu"]["actually_used"] is True
    assert man["gpu"]["final_backend"] == "gpu"
    assert int(man["gpu"]["gpu_executed_cells"]) == 12
    assert man["working_set"]["class"] == "external_spool"
    assert man["working_set"]["backend"] == "gpu"
    store = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        records = list(store.iter_commit_records())
        assert len(records) == nx * ny
        assert all(rec.backend == "gpu" for rec in records)
    finally:
        store.close()
    state = json.loads((store_dir / "state.json").read_text())
    assert state["finalized"] is True
    assert state["admission"]["working_set"]["prepare_once_enabled"] is True
    assert int(state["admission"]["working_set"]["checkpoint_tile_size"]) == 128


def test_e2e_frozen_external_gpu_resume_early_refusal_before_gauge(
    tmp_path, monkeypatch
):
    import json
    from zemosaic.core.zegrid import run_store as zrs

    root = tmp_path / "gpu_early_refusal"
    store_dir = root / "store"
    fx = _e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    original_ext = zz._run_cell_external
    calls = []

    def _interrupt_second(*args, **kwargs):
        calls.append(kwargs.get("cell_id"))
        if len(calls) == 2:
            raise RuntimeError("synthetic interruption before second cell")
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _interrupt_second)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        fx.run()
    assert len(calls) == 2
    store0 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        commits_before = len(list(store0.iter_commit_records()))
        assert commits_before == 1
    finally:
        store0.close()

    # Make the GPU unavailable at resume while the process still selects GPU
    # (so the frozen backend check passes and the external admission declines).
    fx.gpu_context.update({
        "requested": True,
        "available": False,
        "effective": True,
        "vram_free_bytes": 0,
        "vram_budget_bytes": 0,
        "fallback_reason": "unavailable_at_resume",
    })
    monkeypatch.setattr(zz, "_run_cell_external", original_ext)
    with pytest.raises(Exception) as _early_exc:
        fx.run(resume_mode="auto", with_gauge_import=False)
    _early_text = str(_early_exc.value)
    assert "BEFORE gauge/setup" in _early_text, _early_text
    assert "did NOT genuinely admit" in _early_text, _early_text
    assert not any(
        "phase START: gauge" in line for line in fx.logs
    ), fx.logs[-40:]
    store1 = zrs.RunCellStore.open(
        store_dir, read_only=True, create=False
    )
    try:
        commits_after = len(list(store1.iter_commit_records()))
        assert commits_after == commits_before
    finally:
        store1.close()
    state = json.loads((store_dir / "state.json").read_text())
    assert state["finalized"] is False


@pytest.mark.parametrize("legacy_empty", [False, True])
def test_e2e_a1_gpu_resume_after_wave_shrink_keeps_unaligned_cap(
    tmp_path, monkeypatch, legacy_empty
):
    """A live wave can persist a ceiling which isn't a whole tile row."""
    import json
    from zemosaic.core.zegrid import run_store as zrs

    store_dir = tmp_path / "wave" / "store"
    fx = _e2e_multi_cell_fixture(
        tmp_path / "wave", monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    run_cell = zz._run_cell_external
    started = []

    # Interrupt AFTER opening the third checkpoint, not before task entry.
    # Reproduce the old missing binding only in the temporary legacy case.
    tcp = zext.ztcp.TileCheckpointStore
    original_open = tcp.open
    opened = []

    def stop_on_open(self, **kwargs):
        if len(started) == 3 and legacy_empty:
            self.run_id = None
        original_open(self, **kwargs)
        opened.append((self.root, self.run_id))
        if len(started) == 3:
            self.close()
            raise RuntimeError("stop after wave shrink")
        return self

    monkeypatch.setattr(tcp, "open", stop_on_open)

    def interrupt(*args, **kwargs):
        started.append(kwargs["cell_id"])
        result = run_cell(*args, **kwargs)
        if len(started) == 1:
            monkeypatch.setattr(zz, "available_memory_bytes", lambda: 320 * 1024**2)
        return result

    monkeypatch.setattr(zz, "_run_cell_external", interrupt)
    with pytest.raises(RuntimeError, match="stop after wave shrink"):
        fx.run()
    before = json.loads((store_dir / "state.json").read_text())
    transitions = before["column_batch_transitions"]
    assert len(transitions) == 1
    cap = before["admission"]["working_set"]["column_batch"]
    assert cap == transitions[0]["to_batch"] < transitions[0]["from_batch"]
    store = zrs.RunCellStore.open(store_dir, read_only=True, create=False)
    try:
        saved = {rec.cell_id for rec in store.iter_commit_records()}
    finally:
        store.close()
    assert saved == set(started[:2])

    monkeypatch.setattr(tcp, "open", original_open)
    root, binding = opened[-1]
    marker = json.loads((root / "checkpoint.json").read_text())
    assert marker["cell_id"] == started[2]
    assert not list((root / "tiles").iterdir())
    assert marker["run_id"] == binding == (None if legacy_empty else before["run_id"])
    resumed = []

    def track(*args, **kwargs):
        resumed.append(kwargs["cell_id"])
        return run_cell(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", track)
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 512 * 1024**2)
    result = fx.run(resume_mode="auto", with_gauge_import=False)
    after = json.loads((store_dir / "state.json").read_text())
    assert after["finalized"] is True
    assert after["column_batch_transitions"] == transitions
    assert after["admission"]["working_set"] == before["admission"]["working_set"]
    assert len(resumed) == len(set(resumed)) == 4
    assert saved.isdisjoint(resumed)
    manifest = json.loads((tmp_path / "wave/out/zegrid_manifest.json").read_text())
    assert manifest["gpu"]["final_backend"] == "gpu"
    partial = next(c for c in manifest["cells"] if c["cell_id"] == started[2])
    cp = partial["storage"]["tile_checkpoints"]
    assert cp["run_id"] == before["run_id"] and cp["reused_tiles"] == 0
    assert bool(cp.get("restarted_empty_unbound")) == legacy_empty
    _assert_mosaic_fits_bit_equal(result, _run_cpu_reference(tmp_path, monkeypatch))


@pytest.mark.parametrize("constrained", [False, True])
def test_a1_resume_m45_position_ceiling_vs_real_device_shrink(constrained):
    """M45 staging geometry, synthetic VRAM. No allocation of the real stack."""
    import zemosaic.zemosaic_zegrid_mode as zz

    n, cap, tile = 9450, 3420, 128
    aligned = zext.resolve_column_batch(
        cap, interior_hw=(tile, tile), channels=3
    )["batch_positions"]
    assert aligned == 3072
    selection = {
        "tile": tile, "column_batch": cap, "executed_column_batch": aligned,
        "phase_budget_bytes": 8 * 1024**3, "equalize_rgb": False,
        "rejection": "winsorized_sigma_clip", "combine": "mean",
        "pricing": {"geometry": {
            "n_frames": n, "height": 589, "width": 571,
            "channels": 3, "halo_px": 64,
        }},
    }
    probe = {
        "available": True, "vram_total_bytes": 8 * 1024**3,
        "vram_free_bytes": (3200 if constrained else 7500) * 1024**2,
    }
    kwargs = dict(
        requested=True, probe=probe, n_frames=n, patch_hw=(589, 571),
        channels=3, halo=64, cells_in_flight=1, active_scheduler=True,
        frozen_backend="gpu",
    )
    legacy = dict(selection)
    old = zz._external_gpu_admission(legacy, **kwargs)
    assert old["admitted"] and old["batch"]["selected"] == aligned
    assert old["batch"]["rows"] == 8 and old["batch"]["cols"] == 128
    record = zz._external_gpu_admission(selection, frozen_a1=True, **kwargs)
    assert record["admitted"]
    transition = zz._reconcile_frozen_external_batch_transition(
        selection, frozen_batch=cap, gpu_record=record, prepare_once_enabled=True
    )
    reserved = aligned if constrained else cap
    assert record["batch"]["selected"] == selection["column_batch"] == reserved
    device = record["device"]
    assert device["block_positions"] == reserved
    assert device["block_bytes"] == zgx.external_gpu_block_bytes(
        n_frames=n, positions=reserved
    )
    assert device["block_bytes"] <= device["block_budget_bytes"]
    if constrained:
        assert transition["budget_domain"] == "gpu_device_block"
        assert transition["required_peak_bytes"] > device["block_budget_bytes"]
        assert transition["admitted_peak_bytes"] == device["block_bytes"]
    else:
        assert transition is None and "batch_transition" not in selection
        assert record["batch"]["geometry"] == "a1_position_ceiling"
        assert record["batch"]["rows"] is record["batch"]["cols"] is None
    # A narrower block can use all 3420 positions (10 x 114 x RGB).
    binding = zext.validate_prepare_once_gpu_admission(
        record, n_frames=n, channels=3, actual_positions=cap,
        actual_interior_hw=(128, 114), a1_host_peak_bytes=3 * 1024**3,
        a1_ram_budget_bytes=selection["phase_budget_bytes"],
    )
    assert binding["ok"] is (not constrained)


@pytest.mark.parametrize("case", [
    "disabled", "different_run", "different_source", "cpu", "tile", "tmp",
    "corrupt", "missing_id", "strict_policy", "write_failure", "linked_tiles",
])
def test_a1_empty_checkpoint_restart_refuses_unsafe_state(tmp_path, monkeypatch, case):
    tcp = zext.ztcp
    root = tmp_path / "r0001c0002"

    def identity(source):
        sections = {
            "cell": {"cell_id": root.name},
            "backend": {"requested": "cpu" if case == "cpu" else "gpu"},
            "source_binding": {"digest": source},
        }
        digests = {
            k: tcp._sha256_bytes(tcp._canonical_json(v)) for k, v in sections.items()
        }
        return dict(
            cell_id=root.name, sections=sections, section_digests=digests,
            identity_digest=tcp._sha256_bytes(tcp._canonical_json(digests)),
        )

    old_id = "other" if case == "different_run" else None
    policy = "refuse_corrupt" if case == "strict_policy" else "recompute_corrupt"
    with tcp.TileCheckpointStore(
        root, identity=identity("original"), run_id=old_id, policy=policy
    ) as original:
        marker = dict(original._manifest)
    path = root / "checkpoint.json"
    payload = None
    expected = tcp.TileCheckpointIncompatible
    if case in ("tile", "tmp"):
        folder = root / ("tiles" if case == "tile" else "tmp")
        if case == "tile":
            folder = folder / "t000001"
            folder.mkdir()
        payload = folder / "payload.bin"
        payload.write_bytes(b"never adopt or erase")
    elif case == "linked_tiles":
        (root / "tiles").rmdir()
        target = tmp_path / "foreign"
        target.mkdir()
        try:
            (root / "tiles").symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks unavailable")
    elif case == "corrupt":
        path.write_bytes(b"{}")
        expected = tcp.TileCheckpointCorrupt
    elif case == "missing_id":
        del marker["run_id"], marker["marker_sha256"]
        marker["marker_sha256"] = tcp._sha256_bytes(tcp._canonical_json(marker))
        path.write_bytes(tcp._canonical_json(marker))
    elif case == "write_failure":
        real_write = tcp.zrs.atomic_write_bytes

        def fail_marker(destination, *args, **kwargs):
            if destination == path:
                raise OSError("simulated failure before replacement")
            return real_write(destination, *args, **kwargs)

        monkeypatch.setattr(tcp.zrs, "atomic_write_bytes", fail_marker)
        expected = OSError
    before = path.read_bytes()
    attempt = tcp.TileCheckpointStore(
        root, run_id="current", policy=policy,
        identity=identity("changed" if case == "different_source" else "original"),
    )
    with pytest.raises(expected):
        attempt.open(restart_empty_unbound=case != "disabled")
    assert attempt._lock is None and not attempt.restarted_empty_unbound
    assert path.read_bytes() == before
    if payload is not None:
        assert payload.read_bytes() == b"never adopt or erase"


@pytest.mark.parametrize("second", [
    "stable", "relapse", "invalid", "disk", "shrink", "first_lower", "fresh_low",
])
def test_a1_pressure_recheck_after_wave(tmp_path, monkeypatch, second):
    """A previous in-wave low is not proof that the next wave still lacks RAM."""
    import json

    root = tmp_path / "pressure"
    fx = _e2e_multi_cell_fixture(root, monkeypatch, durable_store_dir=root / "store")
    zz = fx.zz
    _mock_numpy_gpu_backend(monkeypatch, fx)
    low = 64 * 1024 ** 2
    probes, cells, boundaries = [], [], []
    consume = zz.zrt.PressureLatch.consume_validated
    sample = zz._r55_run_checkpoint_sample
    execute = zz._run_cell_external

    def run_cell(*args, **kwargs):
        cells.append(kwargs["cell_id"])
        return execute(*args, **kwargs)

    def with_low(self):
        fact = consume(self)
        boundaries.append(len(cells))
        if len(boundaries) == 2:
            return {"raw_available_bytes": low, "budget_bytes": zz.zrt.run_budget_bytes(low)}
        return fact

    def probe(path):
        facts = sample(path)
        if len(boundaries) == 1 and len(cells) == 1 and second in ("first_lower", "fresh_low"):
            raw = low if second == "fresh_low" else 320 * 1024 ** 2
            facts["host"].update(raw_available_bytes=raw,
                                 budget_bytes=zz.zrt.run_budget_bytes(raw))
        if len(boundaries) == 2 and len(cells) == boundaries[1]:
            probes.append(len(cells))
            if second == "invalid":
                facts["host"]["budget_bytes"] += 1
            elif second == "disk":
                facts["disk"]["free_bytes"] = 0
            elif second in ("relapse", "shrink"):
                raw = low if second == "relapse" else 320 * 1024 ** 2
                facts["host"].update(raw_available_bytes=raw,
                                     budget_bytes=zz.zrt.run_budget_bytes(raw))
        return facts

    with monkeypatch.context() as m:
        m.setattr(zz.zrt.PressureLatch, "consume_validated", with_low)
        m.setattr(zz, "_r55_run_checkpoint_sample", probe)
        m.setattr(zz, "_run_cell_external", run_cell)
        if second in ("stable", "shrink", "first_lower"):
            result = fx.run()
            assert len(cells) == len(set(cells)) == 6
            state = json.loads((root / "store" / "state.json").read_text())
            assert len(state.get("column_batch_transitions", [])) == int(second != "stable")
            assert any("A1 RAM recheck" in line for line in fx.logs)
        else:
            with pytest.raises(zz._R55RunRefused) as err:
                fx.run()
            assert len(cells) == 1
            assert err.value.reason_code == {
                "fresh_low": zz.renv.REASON_REFUSE_HOST_RAM,
                "relapse": zz.renv.REASON_REFUSE_HOST_RAM,
                "disk": zz.renv.REASON_REFUSE_DISK,
                "invalid": zz.renv.REASON_INTERNAL_ERROR,
            }[second]
            assert not json.loads((root / "store" / "state.json").read_text())["finalized"]
        assert probes == ([] if second == "fresh_low" else [1])
    if second in ("stable", "shrink", "first_lower"):
        _assert_mosaic_fits_bit_equal(result, _run_cpu_reference(tmp_path, monkeypatch))


def test_a1_recheck_gate_only_after_a1_host_exhaustion():
    import zemosaic.zemosaic_zegrid_mode as zz

    bundle = types.SimpleNamespace(
        stack_working_set=zz.WORKING_SET_EXTERNAL,
        external_contract={"prepare_once": {"enabled": True}},
    )
    record = dict(wave_index=15, remaining_units=163, host_source="fresh+latched",
                  a1_host_ladder_exhausted=True)

    def eligible(**changes):
        refusal = zz._R55RunRefused(
            zz.renv.REASON_REFUSE_HOST_RAM, "test", record={**record, **changes},
            storage_fallback_eligible=True,
        )
        return zz._r55_a1_recheck_allowed(refusal, bundle)

    assert eligible()
    assert not eligible(wave_index=0)
    assert not eligible(remaining_units=0)
    assert not eligible(host_source="fresh")
    assert not eligible(a1_host_ladder_exhausted=False)
    bundle.external_contract["prepare_once"]["enabled"] = False
    assert not eligible()


# ---------------------------------------------------------------------------
# ZM-A1-MEMMAP-PRESSURE: bounded extent-memmap close/reopen under pressure
# ---------------------------------------------------------------------------

_MEM_RECYCLE_KEYS = {
    "schema", "enabled", "policy", "min_group_blocks", "min_mapping_bytes",
    "trigger_bytes", "extents", "max_mapping_bytes", "probe_reads",
    "probe_unavailable", "probe_errors", "probe_invalid",
    "pressure_triggers", "recycle_events", "close_failures",
    "reopen_failures", "identity_checks", "skip_identity", "skip_group",
    "skip_remaining", "skip_small_mapping", "skip_no_pressure",
    "last_available_bytes", "max_blocks_since_reopen",
    "recycle_seconds_total",
}


def _recycle_params():
    # 8 * 128 * 128 * (4 + 4) = 1 MiB payload, 4 reduction blocks of 64x64.
    return 8, 128, 128, 1


def _run_mem_recycle_once(
    root, n, h, w, c, request, fixed, *, pressure_probe,
    memmap_recycle_out=None, rejection_sink=None, attempt_id="mem",
    providers=1, **extra,
):
    root.mkdir()
    kwargs = dict(
        spool_root=root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=_resources(h, w),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        fixed=fixed,
        rejection_sink=rejection_sink,
        cell_id="cell",
        attempt_id=attempt_id,
        memmap_pressure_probe=pressure_probe,
        memmap_recycle_out=memmap_recycle_out,
    )
    kwargs.update(extra)
    if providers == 1:
        provider = _make_provider(n, h, w, c)
    else:
        state = _new_producer_state()
        factory = _make_test_factory(n, h, w, c, state)
        provider = _make_provider(n, h, w, c)
        kwargs.update(
            producers=2,
            producer_factory=factory,
            live_ram_probe=lambda: 8 * 1024 ** 3,
            cpu_count_probe=lambda: 4,
        )
    return zext.run_cell_prepare_once_external(provider, request, **kwargs)


def test_memmap_recycle_pressure_vs_no_pressure_parity_debug_off(
    tmp_path, caplog
):
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=41)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.5, taper_floor=0.05, max_iters=2,
    )
    old_root = tmp_path / "old"
    old_root.mkdir()
    reference = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request,
        tile_size=64, column_batch=64, spool_root=old_root,
        fixed=fixed, rejection_sink=None,
        cell_id="cell", attempt_id="old",
    )
    small_available = 512 * 1024
    huge = 8 * 1024 ** 3
    caplog.set_level(
        logging.INFO, logger="zemosaic.core.zegrid.external_stream"
    )

    no_diag = {}
    no_pressure = _run_mem_recycle_once(
        tmp_path / "no-pressure", n, h, w, c, request, fixed,
        pressure_probe=lambda: {"raw_available_bytes": huge},
        memmap_recycle_out=no_diag,
    )
    _assert_seven_planes_equal(reference, no_pressure)
    assert np.array_equal(reference.rejection_mask, no_pressure.rejection_mask)
    assert no_diag["recycle_events"] == 0
    assert no_diag["pressure_triggers"] == 0
    assert no_diag["probe_reads"] == 1
    assert no_diag["skip_no_pressure"] == 1
    assert no_diag["last_available_bytes"] == huge
    assert no_diag["max_mapping_bytes"] == 1 << 20

    pressure_diag = {}
    pressure = _run_mem_recycle_once(
        tmp_path / "pressure", n, h, w, c, request, fixed,
        pressure_probe=lambda: small_available,
        memmap_recycle_out=pressure_diag,
    )
    _assert_seven_planes_equal(reference, pressure)
    assert np.array_equal(reference.rejection_mask, pressure.rejection_mask)
    assert pressure.initial_sample_count == reference.initial_sample_count
    assert pressure.rejected_sample_count == reference.rejected_sample_count
    assert pressure.iterations_used == reference.iterations_used
    assert pressure_diag["recycle_events"] == 1
    assert pressure_diag["pressure_triggers"] == 1
    assert pressure_diag["probe_reads"] == 1
    assert pressure_diag["probe_unavailable"] == 0
    assert pressure_diag["probe_errors"] == 0
    assert pressure_diag["probe_invalid"] == 0
    assert pressure_diag["close_failures"] == 0
    assert pressure_diag["reopen_failures"] == 0
    assert pressure_diag["extents"] == 1
    assert pressure_diag["last_available_bytes"] == small_available
    assert pressure_diag["max_blocks_since_reopen"] == 2
    assert set(pressure_diag) == _MEM_RECYCLE_KEYS
    # DEBUG OFF: the mechanism still ran, and no INFO+ recycle log appeared.
    assert "A1 memmap recycle" not in caplog.text


def test_memmap_recycle_probe_errors_invalid_absent_and_small_caps(
    tmp_path, monkeypatch
):
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=43)
    request = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    huge = 8 * 1024 ** 3
    baseline = _run_mem_recycle_once(
        tmp_path / "base", n, h, w, c, request, fixed,
        pressure_probe=lambda: huge,
    )

    def _raise_probe():
        raise RuntimeError("injected probe failure")

    error_diag = {}
    error_result = _run_mem_recycle_once(
        tmp_path / "probe-error", n, h, w, c, request, fixed,
        pressure_probe=_raise_probe,
        memmap_recycle_out=error_diag,
    )
    _assert_seven_planes_equal(baseline, error_result)
    assert error_diag["probe_errors"] == 1
    assert error_diag["probe_reads"] == 1
    assert error_diag["recycle_events"] == 0

    invalid_diag = {}
    invalid_result = _run_mem_recycle_once(
        tmp_path / "probe-invalid", n, h, w, c, request, fixed,
        pressure_probe=lambda: {"raw_available_bytes": True},
        memmap_recycle_out=invalid_diag,
    )
    _assert_seven_planes_equal(baseline, invalid_result)
    assert invalid_diag["probe_invalid"] == 1
    assert invalid_diag["probe_reads"] == 1
    assert invalid_diag["recycle_events"] == 0
    assert zext._observe_memmap_capacity(lambda: -1) == (
        None, "probe_invalid"
    )

    absent_diag = {}
    with monkeypatch.context() as m:
        def _no_probe():
            raise zext.zrec.ObservationError("no probe on host")

        m.setattr(zext.zrec, "default_capacity_probe", _no_probe)
        absent_result = _run_mem_recycle_once(
            tmp_path / "probe-absent", n, h, w, c, request, fixed,
            pressure_probe=None,
            memmap_recycle_out=absent_diag,
        )
    _assert_seven_planes_equal(baseline, absent_result)
    assert absent_diag["probe_unavailable"] == 1
    assert absent_diag["probe_reads"] == 1
    assert absent_diag["recycle_events"] == 0
    assert zext._observe_memmap_capacity(_raise_probe) == (
        None, "probe_error:RuntimeError"
    )

    # Small mapping is never recycled, even under injected zero pressure.
    sn, sh, sw, sc = 2, 8, 8, 1
    sfixed = _varying_fixed(sn, sc, seed=47)
    srequest = _request(
        sn, rejection="none", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=1,
    )
    small_root = tmp_path / "small"
    small_root.mkdir()
    small_diag = {}
    zext.run_cell_prepare_once_external(
        _make_provider(sn, sh, sw, sc), srequest,
        spool_root=small_root,
        column_batch=8,
        reduction_block=(4, 4),
        preparation_resources=_resources(sh, sw),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        fixed=sfixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="small",
        memmap_pressure_probe=lambda: 0,
        memmap_recycle_out=small_diag,
    )
    assert small_diag["max_mapping_bytes"] < zext.MEMMAP_RECYCLE_MIN_MAPPING_BYTES
    assert small_diag["skip_small_mapping"] >= 1
    assert small_diag["probe_reads"] == 0
    assert small_diag["recycle_events"] == 0


def test_memmap_recycle_reopen_failure_releases_resources(tmp_path, monkeypatch):
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=53)
    request = _request(
        n, rejection="none", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=1,
    )
    root = tmp_path / "reopen-fail"
    root.mkdir()
    orig_load = np.load
    loads = {"images": 0, "weights": 0, "retained": []}

    def _load(path, *args, **kwargs):
        text = str(path)
        if text.endswith("images.npy"):
            loads["images"] += 1
            arr = orig_load(path, *args, **kwargs)
            # 1 = validate_tile, 2 = initial open, 3 = recycle reopen
            if loads["images"] >= 2:
                loads["retained"].append(arr)
            return arr
        if text.endswith("weights.npy"):
            loads["weights"] += 1
            if loads["weights"] >= 3:
                raise OSError("injected weights reopen failure")
            arr = orig_load(path, *args, **kwargs)
            if loads["weights"] == 2:
                loads["retained"].append(arr)
            return arr
        return orig_load(path, *args, **kwargs)

    diag = {}
    with monkeypatch.context() as m:
        m.setattr(zext.np, "load", _load)
        with pytest.raises(
            zext.ExternalSpoolCorruptError,
            match="injected weights reopen failure",
        ):
            zext.run_cell_prepare_once_external(
                _make_provider(n, h, w, c), request,
                spool_root=root,
                column_batch=64,
                reduction_block=(64, 64),
                preparation_resources=_resources(h, w),
                ram_budget_bytes=2 * 1024 ** 3,
                free_disk_bytes=2 * 1024 ** 3,
                fixed=fixed,
                rejection_sink=None,
                cell_id="cell",
                attempt_id="reopen-fail",
                memmap_pressure_probe=lambda: 512 * 1024,
                memmap_recycle_out=diag,
            )
    assert diag["reopen_failures"] == 1
    assert diag["recycle_events"] == 0
    assert diag["pressure_triggers"] == 1
    # Initial pair and the newly reopened images map were all unmapped.
    assert len(loads["retained"]) == 3
    assert all(arr._mmap.closed for arr in loads["retained"])


def test_memmap_recycle_two_producers_keeps_admission_probe_sequence(tmp_path):
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=59)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    serial_diag = {}
    serial = _run_mem_recycle_once(
        tmp_path / "serial-press", n, h, w, c, request, fixed,
        pressure_probe=lambda: 512 * 1024,
        memmap_recycle_out=serial_diag,
        providers=1,
    )
    assert serial_diag["recycle_events"] == 1

    live_calls = []

    def _live_probe():
        live_calls.append(1)
        return 8 * 1024 ** 3

    state = _new_producer_state()
    factory = _make_test_factory(n, h, w, c, state)
    root = tmp_path / "parallel-press"
    root.mkdir()
    par_diag, par_rt = {}, {}
    parallel = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=_resources(h, w),
        producers=2,
        producer_factory=factory,
        live_ram_probe=_live_probe,
        cpu_count_probe=lambda: 4,
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="parallel-press",
        prepare_once_out=par_rt,
        memmap_pressure_probe=lambda: 512 * 1024,
        memmap_recycle_out=par_diag,
    )
    _assert_seven_planes_equal(serial, parallel)
    assert par_rt["producer_admission"]["effective_producers"] == 2
    assert state["opens"] == 2
    assert par_diag["recycle_events"] == 1
    # start admission + extent-boundary revalidation: recycling did not
    # consume or insert any call into the injected admission probe sequence.
    assert len(live_calls) == 2


def test_memmap_recycle_simulated_gpu_and_fallback(tmp_path, monkeypatch):
    from dataclasses import replace
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=61)
    request_cpu = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    request_gpu = replace(request_cpu, backend="gpu")
    resources = _resources(h, w)
    huge = 8 * 1024 ** 3
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(64, 64), column_batch=64,
        ram_budget_bytes=huge, free_disk_bytes=huge,
        preparation_resources=resources,
    )
    max_bh, max_bw = plan["ram"]["block_hw"]
    resolved = zext.resolve_column_batch(
        64, interior_hw=(max_bh, max_bw), channels=c
    )
    positions = int(resolved["batch_positions"])
    probe_big = {
        "available": True, "device": "fake0", "cupy_version": "fake",
        "vram_total_bytes": 8 * 1024 ** 3,
        "vram_free_bytes": 6 * 1024 ** 3,
    }
    admitted = zgx.plan_external_gpu(
        requested=True,
        probe=probe_big,
        host_phase_budget_bytes=huge,
        host_batch=positions,
        n_frames=n,
        interior_hw=(max_bh, max_bw),
        channels=c,
        tile_size=1,
        cells_in_flight=1,
        active_scheduler=True,
    )
    assert admitted["admitted"] is True

    cpu_root = tmp_path / "cpu"
    cpu_root.mkdir()
    cpu_ref = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request_cpu,
        spool_root=cpu_root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="cpu",
        memmap_pressure_probe=lambda: 512 * 1024,
    )

    orig_resolve = zext._resolve_backend
    monkeypatch.setattr(
        zext, "_resolve_backend",
        lambda backend: (
            "gpu" if str(backend).strip().lower() == "gpu"
            else orig_resolve(backend)
        ),
    )
    monkeypatch.setattr(zext, "_get_xp", lambda backend: np)

    gpu_root = tmp_path / "gpu-ok"
    gpu_root.mkdir()
    gpu_diag, gpu_rt, gpu_fb = {}, {}, {}
    gpu_res = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request_gpu,
        spool_root=gpu_root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="gpu-ok",
        gpu_probe=probe_big,
        gpu_admission=admitted,
        gpu_fallback_out=gpu_fb,
        prepare_once_out=gpu_rt,
        memmap_pressure_probe=lambda: 512 * 1024,
        memmap_recycle_out=gpu_diag,
    )
    _assert_seven_planes_equal(cpu_ref, gpu_res)
    assert gpu_rt["effective_backend"] == "gpu"
    assert gpu_rt["gpu_blocks"] == 4
    assert gpu_diag["recycle_events"] == 1
    assert gpu_fb["device_fallback"] is False

    class _FakeGpuError(RuntimeError):
        pass

    calls = []
    orig_reduce = zext.reduce_spooled_extent_block

    def _fake_reduce(*args, **kwargs):
        if kwargs.get("backend") == "gpu":
            calls.append("gpu")
            raise _FakeGpuError("simulated GPU runtime failure")
        calls.append("cpu")
        return orig_reduce(*args, **kwargs)

    monkeypatch.setattr(zext, "reduce_spooled_extent_block", _fake_reduce)
    monkeypatch.setattr(
        zext, "is_gpu_runtime_error",
        lambda exc: isinstance(exc, _FakeGpuError),
    )
    fb_root = tmp_path / "gpu-fb"
    fb_root.mkdir()
    fb_diag, fb_rt, fb_out = {}, {}, {}
    fb_res = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request_gpu,
        spool_root=fb_root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="gpu-fb",
        gpu_probe=probe_big,
        gpu_admission=admitted,
        gpu_fallback_out=fb_out,
        prepare_once_out=fb_rt,
        memmap_pressure_probe=lambda: 512 * 1024,
        memmap_recycle_out=fb_diag,
    )
    _assert_seven_planes_equal(cpu_ref, fb_res)
    assert calls.count("gpu") == 1
    assert calls.count("cpu") == 4
    assert fb_rt["effective_backend"] == "cpu"
    assert fb_out["fallback_count"] == 1
    assert fb_out["sticky_cpu"] is True
    assert fb_diag["recycle_events"] == 1


def test_memmap_recycle_partial_checkpoints_restore_then_recycle(
    tmp_path, monkeypatch
):
    n, h, w, c = 8, 128, 192, 1
    fixed = _varying_fixed(n, c, seed=67)
    request = _request(
        n, rejection="kappa_sigma", combine="mean",
        taper="footprint", taper_px=1.0, max_iters=2,
    )
    resources = _resources(h, w)
    huge = 2 * 1024 ** 3
    cp_root = tmp_path / "checkpoints"
    common = dict(
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        checkpoint_root=str(cp_root),
        checkpoint_run_id="run-1",
        checkpoint_source_digest="c" * 64,
        checkpoint_tile_size=64,
        checkpoint_column_batch=64,
        checkpoint_policy="recompute_corrupt",
    )
    # First attempt: save blocks 1-2, then fail before block 3.
    root1 = tmp_path / "spool1"
    root1.mkdir()
    sink1 = BoundedCountingRejectionSink((n, h, w, c))
    orig_reduce = zext.reduce_spooled_extent_block
    calls = {"n": 0}

    def _fail_third(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("injected checkpoint interruption")
        return orig_reduce(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(zext, "reduce_spooled_extent_block", _fail_third)
        with pytest.raises(RuntimeError, match="injected checkpoint interruption"):
            zext.run_cell_prepare_once_external(
                _make_provider(n, h, w, c), request,
                spool_root=root1,
                rejection_sink=sink1,
                cell_id="cell",
                attempt_id="cp-partial",
                **common,
            )

    # Second attempt: blocks 1-2 restored (no trigger/count); blocks 3-6
    # reduce and recycle under pressure before block 5.
    root2 = tmp_path / "spool2"
    root2.mkdir()
    sink2 = BoundedCountingRejectionSink((n, h, w, c))
    cp_diag, cp_out = {}, {}
    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root2,
        rejection_sink=sink2,
        cell_id="cell",
        attempt_id="cp-resume",
        checkpoint_out=cp_out,
        memmap_pressure_probe=lambda: 512 * 1024,
        memmap_recycle_out=cp_diag,
        **common,
    )
    assert cp_out["reused_tiles"] == 2
    assert cp_out["recomputed_tiles"] == 4
    assert cp_diag["recycle_events"] == 1
    assert cp_diag["probe_reads"] == 1

    # Full reference run over the same canonical input.
    ref_root = tmp_path / "ref"
    ref_root.mkdir()
    ref_sink = BoundedCountingRejectionSink((n, h, w, c))
    ref = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=ref_root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=resources,
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=ref_sink,
        cell_id="cell",
        attempt_id="ref",
    )
    _assert_seven_planes_equal(ref, result)
    assert sink2.true_count == ref_sink.true_count

    # Fully restored run: no reduction and therefore zero recycle probe reads.
    root3 = tmp_path / "spool3"
    root3.mkdir()
    sink3 = BoundedCountingRejectionSink((n, h, w, c))
    all_cp_diag, all_cp_out = {}, {}
    all_result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root3,
        rejection_sink=sink3,
        cell_id="cell",
        attempt_id="cp-all",
        checkpoint_out=all_cp_out,
        memmap_pressure_probe=lambda: 0,
        memmap_recycle_out=all_cp_diag,
        **common,
    )
    assert all_cp_out["reused_tiles"] == 6
    assert all_cp_out["recomputed_tiles"] == 0
    assert all_cp_diag["probe_reads"] == 0
    assert all_cp_diag["recycle_events"] == 0
    _assert_seven_planes_equal(ref, all_result)
    assert sink3.true_count == ref_sink.true_count


@pytest.mark.parametrize("target", ["images", "weights"])
@pytest.mark.parametrize(
    "replacement",
    ["float32_same", "int32_same", "bad_header", "truncated"],
)
def test_memmap_recycle_rejects_replaced_extent_file(
    tmp_path, monkeypatch, target, replacement
):
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=41)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.5, taper_floor=0.05, max_iters=2,
    )
    root = tmp_path / "replace"
    root.mkdir()
    cp_root = tmp_path / "cp"
    sink = BoundedCountingRejectionSink((n, h, w, c))
    diag = {}

    orig_load = zext.np.load
    loads = {"images": 0, "weights": 0}
    remembered = {"images": None, "weights": None}

    def _replacement_array(shape):
        if replacement == "float32_same":
            return np.full(shape, 42.0, dtype=np.float32)
        if replacement == "int32_same":
            return np.full(shape, 42, dtype=np.int32)
        return None

    def _load(path, *args, **kwargs):
        text = str(path)
        name = None
        if text.endswith("images.npy"):
            name = "images"
        elif text.endswith("weights.npy"):
            name = "weights"
        if name is None:
            return orig_load(path, *args, **kwargs)
        loads[name] += 1
        if loads[name] == 3 and name == target:
            tmp = Path(str(path) + ".replacement.npy")
            shape = tuple(remembered[name])
            if replacement in ("float32_same", "int32_same"):
                np.save(tmp, _replacement_array(shape))
            elif replacement == "bad_header":
                tmp.write_bytes(b"not-a-valid-npy-header-\x00" * 8)
            elif replacement == "truncated":
                raw = Path(path).read_bytes()
                tmp.write_bytes(raw[: max(1, len(raw) // 2)])
            os.replace(tmp, path)
        arr = orig_load(path, *args, **kwargs)
        if remembered[name] is None:
            remembered[name] = tuple(arr.shape)
        return arr

    reduce_calls = []
    orig_reduce = zext.reduce_spooled_extent_block

    def _counting_reduce(*args, **kwargs):
        reduce_calls.append(1)
        return orig_reduce(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(zext.np, "load", _load)
        m.setattr(zext, "reduce_spooled_extent_block", _counting_reduce)
        with pytest.raises(zext.ExternalSpoolCorruptError):
            zext.run_cell_prepare_once_external(
                _make_provider(n, h, w, c), request,
                spool_root=root,
                column_batch=64,
                reduction_block=(64, 64),
                preparation_resources=_resources(h, w),
                ram_budget_bytes=2 * 1024 ** 3,
                free_disk_bytes=2 * 1024 ** 3,
                fixed=fixed,
                rejection_sink=sink,
                cell_id="cell",
                attempt_id="replace",
                checkpoint_root=str(cp_root),
                checkpoint_run_id="run-1",
                checkpoint_source_digest="d" * 64,
                checkpoint_tile_size=64,
                checkpoint_column_batch=64,
                checkpoint_policy="recompute_corrupt",
                memmap_pressure_probe=lambda: 0,
                memmap_recycle_out=diag,
            )
    # Reopen failed before block 3: contact with the replaced mapping never
    # reduced a block and no checkpoint for it was committed.
    assert len(reduce_calls) == 2
    commits = sorted(Path(cp_root).rglob("commit.json"))
    assert len(commits) == 2
    assert all(
        ("t000001" in str(path) or "t000002" in str(path))
        for path in commits
    )
    assert diag["reopen_failures"] == 1
    assert diag["recycle_events"] == 0
    assert diag["pressure_triggers"] == 1


def test_memmap_recycle_skips_when_identity_unverifiable(tmp_path, monkeypatch):
    n, h, w, c = _recycle_params()
    fixed = _varying_fixed(n, c, seed=41)
    request = _request(
        n, rejection="winsorized_sigma_clip", combine="median",
        taper="footprint", taper_px=1.5, taper_floor=0.05, max_iters=2,
    )
    baseline = _run_mem_recycle_once(
        tmp_path / "base", n, h, w, c, request, fixed,
        pressure_probe=lambda: 8 * 1024 ** 3,
    )
    diag = {}
    with monkeypatch.context() as m:
        m.setattr(
            zext, "_memmap_file_identity",
            lambda path: None,
        )
        pressure = _run_mem_recycle_once(
            tmp_path / "unverifiable", n, h, w, c, request, fixed,
            pressure_probe=lambda: 0,
            memmap_recycle_out=diag,
        )
    _assert_seven_planes_equal(baseline, pressure)
    assert np.array_equal(baseline.rejection_mask, pressure.rejection_mask)
    assert diag["identity_checks"] >= 1
    assert diag["skip_identity"] >= 1
    assert diag["pressure_triggers"] == 1
    assert diag["recycle_events"] == 0
