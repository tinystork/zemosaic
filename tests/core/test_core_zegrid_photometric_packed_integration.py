"""Integration tests for resident packed native photometric masks.

The solvers must keep ``phot_valid`` as ``PackedPhotometricMask`` instances
for every pose, including zero-support frames, and must reproduce the exact
dense NumPy intersection masks for both the serial and injected-pool Step-C
paths.  These tests use small synthetic frames only (no high-RAM workload).
"""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest

from zemosaic.core.zegrid import photometric_graph_solver as graph_mod
from zemosaic.core.zegrid import photometric_hybrid_solver as hybrid_mod
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    solve_hybrid_two_pass_photometric_plan,
)
from zemosaic.core.zegrid.photometric_packed_mask import PackedPhotometricMask
from zemosaic.core.zegrid.photometric_pair_kernel import measure_pair_observation
from zemosaic.core.zegrid.photometric_pair_worker import PairResult
from zemosaic.core.zegrid.photometric_plan import plan_sha256
from zemosaic.core.zegrid.photometric_provider import SyntheticFrameProvider
from zemosaic.core.zegrid.photometric_synthetic_bench import AlignedFrameCrop


SATURATION_ADU = 1000.0


def _build_frames():
    """Four overlapping frames with odd x alignments, saturation, NaN and a
    fifth zero-support frame.  All global bboxes have odd x0."""
    specs = [
        ("a", (0, 44, 3, 43)),
        ("b", (0, 44, 25, 65)),
        ("c", (4, 44, 47, 87)),
        ("d", (0, 44, 1, 41)),
        ("zero", (0, 24, 9, 29)),
    ]
    rng = np.random.default_rng(20261230)
    frames = []
    for idx, (frame_id, bbox) in enumerate(specs):
        y0, y1, x0, x1 = bbox
        h, w = y1 - y0, x1 - x0
        data = rng.normal(100.0 + idx, 3.0, (h, w, 3)).astype(np.float32)
        valid = rng.random((h, w)) > 0.12
        # Saturated but geometrically valid pixels.
        data[5:9, 7:11, :] = 1500.0
        valid[5:9, 7:11] = True
        # True valid pixels made non-finite (NaN) -> excluded from support.
        data[12:15, 4:7, :] = np.nan
        valid[12:15, 4:7] = True
        if frame_id == "zero":
            valid[:] = False
        frames.append(
            AlignedFrameCrop(frame_id, bbox, data, valid.astype(np.bool_))
        )
    return frames


def _dense_phot_valid(frame, saturation_adu=SATURATION_ADU):
    data = np.asarray(frame.data)
    valid = np.asarray(frame.valid, dtype=bool)
    out = valid & np.all(np.isfinite(data), axis=-1)
    if saturation_adu is not None:
        out = out & np.all(data < saturation_adu, axis=-1)
    return out


def _dense_masks(frames, saturation_adu=SATURATION_ADU):
    return [_dense_phot_valid(f, saturation_adu) for f in frames]


def _dense_intersection(frames, dense_masks, u, v, box):
    y0, y1, x0, x1 = box
    uy0, _uy1, ux0, _ux1 = frames[u].bbox
    vy0, _vy1, vx0, _vx1 = frames[v].bbox
    mu = dense_masks[u][
        y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0
    ]
    mv = dense_masks[v][
        y0 - vy0:y1 - vy0, x0 - vx0:x1 - vx0
    ]
    return mu & mv


def _expected_packed_nbytes(bbox):
    y0, y1, x0, x1 = bbox
    height = y1 - y0
    width = x1 - x0
    prefix = x0 % 8
    row_bytes = (prefix + width + 7) // 8
    return height * row_bytes


class _Stream:
    def __init__(self, frames):
        self._provider = SyntheticFrameProvider(frames)
        self.read_frame_calls = []
        self.read_crop_calls = []

    def read_frame(self, index, bbox):
        self.read_frame_calls.append((int(index), tuple(bbox)))
        return self._provider.read_crop(index, bbox)

    def read_crop(self, index, bbox):
        self.read_crop_calls.append((int(index), tuple(bbox)))
        return self._provider.read_crop(index, bbox)


class _PoolContext:
    def __init__(self, pool):
        self._pool = pool

    def __enter__(self):
        return self._pool

    def __exit__(self, exc_type, exc, tb):
        return False


class _StreamWithPool(_Stream):
    def __init__(self, frames, pool):
        super().__init__(frames)
        self._pool = pool
        self.factory_calls = []

    def pair_pool_context(self, n_edges):
        self.factory_calls.append(int(n_edges))
        return _PoolContext(self._pool)


class _RecordingPool:
    def __init__(self, frames, dense_masks):
        self._provider = SyntheticFrameProvider(frames)
        self._frames = frames
        self._dense = dense_masks
        self.records = []

    def run_ordered(self, jobs, consume, *, tick=None):
        consumed = 0
        for job in jobs:
            n_common, u, v, iy0, iy1, ix0, ix1 = job.candidate
            box = (iy0, iy1, ix0, ix1)
            h, w = iy1 - iy0, ix1 - ix0
            bits = np.frombuffer(job.common_bits, dtype=np.uint8)
            common = np.unpackbits(
                bits, count=h * w, bitorder="little"
            ).reshape(h, w).astype(np.bool_)
            expected = _dense_intersection(
                self._frames, self._dense, u, v, box,
            )
            assert common.flags.c_contiguous
            assert np.array_equal(common, expected)
            assert int(np.count_nonzero(common)) == n_common
            self.records.append(
                {"u": u, "v": v, "box": box, "common": common.copy()}
            )
            u_data, _uv = self._provider.read_crop(u, box)
            v_data, _vv = self._provider.read_crop(v, box)
            obs = measure_pair_observation(
                u_data, v_data, common, n_common,
            )
            if obs is None:
                observation = None
            else:
                delta, weights, edge_var = obs
                observation = (
                    np.asarray(delta, dtype=np.float64).copy(),
                    np.asarray(weights, dtype=np.float64).copy(),
                    float(edge_var),
                )
            consume(PairResult(
                ordinal=job.ordinal,
                u=u,
                v=v,
                pid=4242,
                observation=observation,
                reads=2,
                decoded=2,
                reprojected=2,
                read_s=0.0,
                decode_s=0.0,
                reproject_s=0.0,
                stats_s=0.0,
            ))
            consumed += 1
        return consumed


class _PackedSpy:
    def __init__(self, real_cls):
        self.real_cls = real_cls
        self.records = []

    def __call__(self, mask, bbox):
        mask_ref = weakref.ref(mask)
        packed = self.real_cls(mask, bbox)
        self.records.append({
            "bbox": tuple(bbox),
            "packed": packed,
            "mask_ref": mask_ref,
            "shape": tuple(mask.shape),
        })
        return packed


def _solver_and_module(strategy):
    if strategy == "global_graph":
        return solve_global_graph_photometric_plan, graph_mod
    return solve_hybrid_two_pass_photometric_plan, hybrid_mod


def _assert_packed_spy(frames, spy):
    assert len(spy.records) == len(frames)
    dense_masks = _dense_masks(frames)
    for frame, dense_mask, record in zip(frames, dense_masks, spy.records):
        packed = record["packed"]
        assert isinstance(packed, PackedPhotometricMask)
        assert not isinstance(packed, np.ndarray)
        assert record["bbox"] == tuple(frame.bbox)
        assert record["shape"] == dense_mask.shape
        expected_nbytes = _expected_packed_nbytes(frame.bbox)
        assert packed.nbytes == expected_nbytes
        assert packed.nbytes < dense_mask.nbytes
        assert packed._rows.dtype == np.uint8
        assert packed.count() == int(np.count_nonzero(dense_mask))
    # Zero-support frame is still represented by a packed mask.
    zero_idx = next(
        i for i, f in enumerate(frames) if f.frame_id == "zero"
    )
    assert spy.records[zero_idx]["packed"].count() == 0
    # Input dense planes were not retained by any packed mask.
    gc.collect()
    assert all(rec["mask_ref"]() is None for rec in spy.records)


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_packed_phot_valid_serial_masks_exact_vs_dense(strategy, monkeypatch):
    solver, module = _solver_and_module(strategy)
    frames = _build_frames()
    dense_masks = _dense_masks(frames)
    spy = _PackedSpy(PackedPhotometricMask)
    monkeypatch.setattr(module, "PackedPhotometricMask", spy)

    intersection_count_calls = []
    intersection_mask_calls = []
    real_count = PackedPhotometricMask.intersection_count
    real_mask = PackedPhotometricMask.intersection_mask

    def counted_count(self, other, box):
        intersection_count_calls.append((self.bbox, other.bbox, tuple(box)))
        return real_count(self, other, box)

    def counted_mask(self, other, box):
        intersection_mask_calls.append((self.bbox, other.bbox, tuple(box)))
        return real_mask(self, other, box)

    monkeypatch.setattr(
        PackedPhotometricMask, "intersection_count", counted_count,
    )
    monkeypatch.setattr(
        PackedPhotometricMask, "intersection_mask", counted_mask,
    )

    observed = []
    real_kernel = module.measure_pair_observation

    def recording_kernel(u_data, v_data, common, n_common):
        assert isinstance(common, np.ndarray)
        assert common.dtype == np.bool_
        assert common.flags.c_contiguous
        observed.append((common.copy(), int(n_common)))
        return real_kernel(u_data, v_data, common, n_common)

    monkeypatch.setattr(module, "measure_pair_observation", recording_kernel)

    stream = _Stream(frames)
    plan = solver(
        frames,
        _stream=stream,
        saturation_adu=SATURATION_ADU,
    )
    assert plan.provenance["solver_diagnostics"]["n_used_edges"] == len(observed)
    assert len(observed) >= 2
    assert len(stream.read_crop_calls) == 2 * len(observed)

    for k, (common, n_common) in enumerate(observed):
        u, box = stream.read_crop_calls[2 * k]
        v, box_v = stream.read_crop_calls[2 * k + 1]
        assert box == box_v
        expected = _dense_intersection(frames, dense_masks, u, v, box)
        assert np.array_equal(common, expected)
        assert n_common == int(np.count_nonzero(expected))

    _assert_packed_spy(frames, spy)
    assert intersection_count_calls
    assert intersection_mask_calls


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_packed_phot_valid_injected_pool_masks_exact_vs_dense(
    strategy, monkeypatch,
):
    solver, module = _solver_and_module(strategy)
    frames = _build_frames()
    dense_masks = _dense_masks(frames)
    spy = _PackedSpy(PackedPhotometricMask)
    monkeypatch.setattr(module, "PackedPhotometricMask", spy)

    pool = _RecordingPool(frames, dense_masks)
    stream = _StreamWithPool(frames, pool)

    captured_phot_valid = {}
    real_run = module.run_ordered_edges

    def capturing_run(**kwargs):
        captured_phot_valid["phot_valid"] = kwargs["phot_valid"]
        return real_run(**kwargs)

    monkeypatch.setattr(module, "run_ordered_edges", capturing_run)

    plan = solver(
        frames,
        _stream=stream,
        saturation_adu=SATURATION_ADU,
    )
    assert plan.provenance["solver_diagnostics"]["n_used_edges"] == len(
        pool.records
    )
    assert len(pool.records) >= 2
    assert stream.read_crop_calls == []
    assert stream.factory_calls == [len(pool.records)]
    assert len(captured_phot_valid["phot_valid"]) == len(frames)
    assert all(
        isinstance(mask, PackedPhotometricMask)
        and not isinstance(mask, np.ndarray)
        for mask in captured_phot_valid["phot_valid"]
    )
    for record in pool.records:
        expected = _dense_intersection(
            frames, dense_masks, record["u"], record["v"], record["box"],
        )
        assert np.array_equal(record["common"], expected)
    _assert_packed_spy(frames, spy)


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_serial_and_injected_pool_paths_match_plan_sha(strategy):
    solver, _module = _solver_and_module(strategy)
    frames = _build_frames()
    dense_masks = _dense_masks(frames)
    serial_plan = solver(frames, saturation_adu=SATURATION_ADU)
    pool = _RecordingPool(frames, dense_masks)
    pool_plan = solver(
        frames,
        saturation_adu=SATURATION_ADU,
        _stream=_StreamWithPool(frames, pool),
    )
    assert plan_sha256(serial_plan) == plan_sha256(pool_plan)
