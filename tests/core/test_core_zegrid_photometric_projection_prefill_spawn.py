"""ZM-550-M3d7j6 — real integration proof for explicit J5 prefill + J4 + J2 spawn.

This module drives the real, unmodified stack end to end on tiny temporary
synthetic RGB TAN FITS frames:

* real :class:`FitsWcsPhotometricProvider` over four distinct 32x36 frames,
  using the production ``zemosaic_zegrid_mode._gauge_decode``;
* real :class:`ProjectionReuseProvider` and its explicit J5 ``try_prefill``;
* real J4 dispatch with its two live ``psutil.virtual_memory().available``
  probes and a RAM budget capped at ``min(real available, 2 GiB)``;
* real J2 spawn ``ProcessPoolExecutor`` with at most two workers, real shared
  slots and real parent-side :class:`ProjectionStore` staging.

OFF/ON relative-photometry modes are parametrized. Before entering the reuse
context, direct reads through a fresh production provider produce the
bitwise reference planes (full frames and offset internal crops). After a
successful admitted pool run, only the temporary FITS files are removed; all
full and offset cache reads must still be uint32-bitwise identical for RGB
and exact for masks, proving cache reads without decoding. Parent factor state,
provider identity and parent worker globals must be unchanged.

No production code, existing test, configuration, real corpus or Windows path
is touched, and no commit/push is performed. When the host cannot admit two
projection workers within the capped budget, the test skips with the explicit
resource reason instead of retrying or faking admission.
"""

from __future__ import annotations

import copy
import math
import os
import pathlib
import shutil

import numpy as np
import psutil
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_projection_pool as ppp
from zemosaic.core.zegrid import photometric_projection_worker as ppw
from zemosaic.core.zegrid.photometric_projection_provider import (
    ProjectionReuseProvider,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
)
from zemosaic.core.zegrid.photometric_projection_worker import (
    init_projection_worker,
)
from zemosaic.core.zegrid.photometric_provider import (
    FitsWcsPhotometricProvider,
)

# J3 treats serial_peak_bytes as the parent's already-required serial peak.
# The tiny witnesses total 106_067 bytes of projected planes; 64 MiB is a
# deliberately prudent parent allowance for decode/reproject temporaries and
# the direct baseline witnesses without inflating the budget.
SERIAL_PEAK_BYTES = 64 * 2 ** 20
BUDGET_CAP_BYTES = 2 * 2 ** 30
STORE_RESERVE_BYTES = 8 * 2 ** 20

# Four individually distinct, nontrivial per-frame RGB factors (all positive
# finite and different from one in every channel).
ON_FACTORS = (
    (1.17, 0.93, 1.21),
    (0.88, 1.09, 0.96),
    (1.33, 0.77, 1.12),
    (0.91, 1.24, 0.83),
)

ZERO_BREAKDOWN = {
    "decoded": 0,
    "decode_s": 0.0,
    "reprojected": 0,
    "reproject_s": 0.0,
}


@pytest.fixture(autouse=True)
def _restore_parent_factors():
    """Save and exactly restore the parent armed-factor state."""
    saved = zz._RELATIVE_PHOTOMETRY_FACTORS
    zz._arm_relative_photometry_factors(None)
    try:
        yield
    finally:
        zz._RELATIVE_PHOTOMETRY_FACTORS = saved


def _make_tan_rgb_frames(folder: pathlib.Path, *, n=4, h=32, w=36):
    """Create n distinct synthetic RGB TAN FITS files in a temp folder."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0011, 0.0], [0.0, 0.0011]])
        wcs.array_shape = (h, w)
        header = wcs.to_header(relax=True)
        rng = np.random.default_rng(20261231 + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(
            ((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))
        ):
            chw[c] = (
                base
                + 12.0 * (i + 1)
                + 0.05 * xx
                + 0.03 * yy
                + 5.0 * np.sin(xx / 11.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"prefill_spawn_w{i}.fits"
        fits.PrimaryHDU(data=chw, header=header).writeto(
            path, overwrite=True
        )
        descs.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(path.name),
                source_path=str(path),
                shape_hw=(h, w),
                wcs_header=header.tostring(),
                header_sha256="",
                instrument="",
            )
        )
    return descs


def _offset_crop(bbox, index):
    """Contained internal crop with per-frame offset, never the full bbox."""
    y0, y1, x0, x1 = (int(v) for v in bbox)
    dy0 = 2 + (index % 2)
    dx0 = 3 + (index % 3)
    crop = (y0 + dy0, y1 - 3, x0 + dx0, x1 - 2)
    assert crop != (y0, y1, x0, x1)
    assert y0 <= crop[0] < crop[1] <= y1
    assert x0 <= crop[2] < crop[3] <= x1
    return crop


def _direct_plane(desc, canvas, bbox):
    """One direct production-provider read, copied out of provider buffers."""
    provider = FitsWcsPhotometricProvider([desc], canvas, zz._gauge_decode)
    rgb, mask = provider.read_crop(0, bbox)
    return (
        np.array(rgb, dtype=np.float32, copy=True),
        np.array(mask, dtype=np.bool_, copy=True),
    )


def _rgb_uint32_bytes(arr):
    assert isinstance(arr, np.ndarray) and arr.dtype == np.float32
    return np.ascontiguousarray(arr).view(np.uint32).tobytes()


def _assert_same_plane(got_rgb, got_mask, exp_rgb, exp_mask):
    assert isinstance(got_rgb, np.ndarray) and got_rgb.dtype == np.float32
    assert isinstance(got_mask, np.ndarray) and got_mask.dtype == np.bool_
    assert got_rgb.shape == exp_rgb.shape
    assert got_mask.shape == exp_mask.shape
    got_bits = np.ascontiguousarray(got_rgb).view(np.uint32)
    exp_bits = np.ascontiguousarray(exp_rgb).view(np.uint32)
    assert np.array_equal(got_bits, exp_bits)
    assert _rgb_uint32_bytes(got_rgb) == _rgb_uint32_bytes(exp_rgb)
    assert (
        np.ascontiguousarray(got_mask).tobytes()
        == np.ascontiguousarray(exp_mask).tobytes()
    )


class _RecordingExecutor:
    """Pass-through proxy around the real ProcessPoolExecutor.

    It neither simulates nor replaces submissions/results: every call is
    forwarded to the real executor and the real future is returned unchanged.
    """

    def __init__(self, real, submitted):
        self._real = real
        self._submitted = submitted

    def submit(self, fn, job):
        future = self._real.submit(fn, job)
        self._submitted.append((job, future))
        return future

    def shutdown(self, *args, **kwargs):
        return self._real.shutdown(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _live_available_probe(probes):
    def probe():
        value = int(psutil.virtual_memory().available)
        probes.append(value)
        return value

    return probe


def _child_alive(pid):
    try:
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("mode", ["OFF", "ON"])
def test_prefill_real_j4_double_live_probe_spawn_two_workers_and_cache(
    mode, tmp_path, monkeypatch
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=4, h=32, w=36)
    assert len(descs) == 4
    fids = tuple(desc.frame_id.logical_path for desc in descs)
    assert len(set(fids)) == 4
    paths = [pathlib.Path(desc.source_path) for desc in descs]
    assert all(path.is_file() for path in paths)

    canvas = zg.build_canvas(descs)
    provider = FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    fids = tuple(provider.frame_ids)
    bboxes = tuple(tuple(int(v) for v in bbox) for bbox in provider.bboxes)
    crop_bboxes = tuple(_offset_crop(bboxes[i], i) for i in range(4))
    required = sum(projection_nbytes(bbox) for bbox in bboxes)

    # Resource prechecks: skip explicitly when the host cannot admit 2
    # workers under min(live available, 2 GiB) with a prudent serial peak.
    live_now = int(psutil.virtual_memory().available)
    ram_budget = min(live_now, BUDGET_CAP_BYTES)
    if ram_budget <= SERIAL_PEAK_BYTES:
        pytest.skip(
            "resource: live available bytes %d capped to ram_budget %d <= "
            "serial_peak_bytes %d; cannot admit 2 projection workers"
            % (live_now, ram_budget, SERIAL_PEAK_BYTES)
        )
    free_disk = shutil.disk_usage(tmp_path).free
    if free_disk < required + STORE_RESERVE_BYTES:
        pytest.skip(
            "resource: free disk %d < required_bytes %d + reserve_bytes %d"
            % (free_disk, required, STORE_RESERVE_BYTES)
        )

    # --- Direct baseline before any pool/context -------------------------
    if mode == "ON":
        zz._arm_relative_photometry_factors(None)
        unarmed_full = [
            _direct_plane(descs[i], canvas, bboxes[i]) for i in range(4)
        ]
        assert all(
            all(c > 0.0 and math.isfinite(c) for c in triplet)
            and all(c != 1.0 for c in triplet)
            for triplet in ON_FACTORS
        )
        assert len(set(ON_FACTORS)) == 4
        factor_map = {fids[i]: ON_FACTORS[i] for i in range(4)}
        zz._arm_relative_photometry_factors(factor_map)
        expected_job_factors = tuple(
            tuple(float(c) for c in triplet) for triplet in ON_FACTORS
        )
    else:
        zz._arm_relative_photometry_factors(None)
        unarmed_full = None
        expected_job_factors = (None, None, None, None)

    baseline_full = []
    baseline_crop = []
    for i, desc in enumerate(descs):
        probe_provider = FitsWcsPhotometricProvider(
            [desc], canvas, zz._gauge_decode
        )
        assert tuple(int(v) for v in probe_provider.bboxes[0]) == bboxes[i]
        rgb_full, mask_full = probe_provider.read_crop(0, bboxes[i])
        baseline_full.append(
            (
                np.array(rgb_full, dtype=np.float32, copy=True),
                np.array(mask_full, dtype=np.bool_, copy=True),
            )
        )
        rgb_crop, mask_crop = probe_provider.read_crop(0, crop_bboxes[i])
        baseline_crop.append(
            (
                np.array(rgb_crop, dtype=np.float32, copy=True),
                np.array(mask_crop, dtype=np.bool_, copy=True),
            )
        )

    if mode == "ON":
        for i in range(4):
            # Individual factor really changes the projected RGB bits.
            assert not np.array_equal(
                baseline_full[i][0].view(np.uint32),
                unarmed_full[i][0].view(np.uint32),
            )
            assert np.array_equal(baseline_full[i][1], unarmed_full[i][1])

    parent_obj = zz._RELATIVE_PHOTOMETRY_FACTORS
    parent_before = copy.deepcopy(parent_obj)
    parent_children_before = {
        proc.pid for proc in psutil.Process().children(recursive=True)
    }
    worker_state_before = (
        ppw._WORKER_SLOTS,
        ppw._WORKER_CANVAS,
        ppw._WORKER_CAPACITY,
    )

    # --- Real executor observation (pass-through only) -------------------
    created = []
    submitted = []
    real_executor = ppp.ProcessPoolExecutor

    def recording_executor(**kwargs):
        created.append(kwargs)
        return _RecordingExecutor(real_executor(**kwargs), submitted)

    monkeypatch.setattr(ppp, "ProcessPoolExecutor", recording_executor)

    probes = []
    probe_fn = _live_available_probe(probes)
    cpu_slots = int(psutil.cpu_count(logical=True) or os.cpu_count() or 0)
    root = tmp_path / "projection_store"
    root.mkdir()
    store_dir = None
    skip_reason = None

    with ProjectionReuseProvider(
        provider,
        root=root,
        max_bytes=required,
        reserve_bytes=STORE_RESERVE_BYTES,
    ) as reuse:
        if reuse.fallback_reason is not None:
            skip_reason = (
                "resource: initial disk admission refused: %s"
                % reuse.fallback_reason
            )
        else:
            assert reuse.is_admitted is True
            assert reuse._store is not None
            store = reuse._store
            store_dir = store._dir

            decision = reuse.try_prefill(
                serial_peak_bytes=SERIAL_PEAK_BYTES,
                ram_budget_bytes=ram_budget,
                live_available_bytes_fn=probe_fn,
                cpu_slots=cpu_slots,
                requested_workers=2,
                legacy_worker_limit=2,
            )

            if decision is None:
                skip_reason = (
                    "resource: initial admission refused before J4: %s"
                    % reuse.fallback_reason
                )
            elif decision.pool_workers != 2:
                assert decision.pool_workers == 0, (
                    "J3 must never return an intermediate worker count: %r"
                    % (decision,)
                )
                if decision.reason in (
                    "plan_budget",
                    "live_budget",
                    "cpu_limit",
                ):
                    skip_reason = (
                        "resource: J4/J3 refused pool admission "
                        "(reason=%s, live_probes=%r, ram_budget_bytes=%d, "
                        "serial_peak_bytes=%d, step_bytes=%d, "
                        "reserve_bytes=%d, cpu_slots=%d, required_bytes=%d)"
                        % (
                            decision.reason,
                            probes,
                            ram_budget,
                            SERIAL_PEAK_BYTES,
                            decision.step_bytes,
                            decision.reserve_bytes,
                            cpu_slots,
                            required,
                        )
                    )
                else:
                    raise AssertionError(
                        "J4/J3 returned a non-resource serial decision: %r "
                        "(probes=%r, cpu_slots=%d)"
                        % (decision, probes, cpu_slots)
                    )
            else:
                # --- Real admission, spawn, child work and parent state ---
                assert decision.reason == "admitted"
                assert decision.serial_peak_bytes == SERIAL_PEAK_BYTES
                assert decision.ram_budget_bytes == ram_budget
                assert decision.frame_count == 4
                assert decision.max_source_px == 32 * 36
                assert decision.max_bbox_px == max(
                    (b[1] - b[0]) * (b[3] - b[2]) for b in bboxes
                )
                assert decision.parallel_peak_bytes <= ram_budget
                assert len(probes) == 2
                assert all(
                    isinstance(value, int) and value > 0 for value in probes
                ), probes

                assert zz._RELATIVE_PHOTOMETRY_FACTORS is parent_obj
                assert zz._RELATIVE_PHOTOMETRY_FACTORS == parent_before
                assert ppw._WORKER_SLOTS is worker_state_before[0]
                assert ppw._WORKER_CANVAS is worker_state_before[1]
                assert ppw._WORKER_CAPACITY == worker_state_before[2]
                assert tuple(provider.frame_ids) == fids
                assert tuple(
                    tuple(int(v) for v in bbox) for bbox in provider.bboxes
                ) == bboxes
                assert tuple(
                    (int(h), int(w)) for h, w in provider.source_shapes_hw
                ) == tuple(desc.shape_hw for desc in descs)

                assert len(created) == 1, created
                executor_kwargs = created[0]
                assert executor_kwargs["max_workers"] == 2
                assert (
                    executor_kwargs["mp_context"].get_start_method()
                    == "spawn"
                )
                assert (
                    executor_kwargs["initializer"] is init_projection_worker
                )
                initargs = executor_kwargs["initargs"]
                assert isinstance(initargs, tuple) and len(initargs) == 2
                slots_arg, canvas_arg = initargs
                assert canvas_arg is canvas
                assert isinstance(slots_arg, tuple) and len(slots_arg) == 2
                assert all(
                    len(slot) == decision.slot_bytes for slot in slots_arg
                )

                assert len(submitted) == 4
                assert sorted(job.index for job, _fut in submitted) == [
                    0,
                    1,
                    2,
                    3,
                ]
                child_pids = set()
                for job, future in submitted:
                    assert future.done()
                    assert job.slot in (0, 1)
                    assert job.frame == descs[job.index]
                    assert job.frame.frame_id.logical_path == fids[job.index]
                    assert tuple(int(v) for v in job.bbox) == bboxes[
                        job.index
                    ]
                    assert (
                        job.relative_factor
                        == expected_job_factors[job.index]
                    )
                    result = future.result()
                    assert result.index == job.index
                    assert result.slot == job.slot
                    assert result.bbox == job.bbox
                    assert result.frame_id == fids[job.index]
                    assert result.nbytes == projection_nbytes(
                        bboxes[job.index]
                    )
                    assert isinstance(result.pid, int)
                    assert result.pid != os.getpid()
                    assert result.decode_s >= 0.0
                    assert result.reproject_s >= 0.0
                    child_pids.add(result.pid)
                assert 1 <= len(child_pids) <= 2

                # Executor shutdown joined every worker child: none residual.
                # The only new parent child allowed is Python's normal
                # long-lived multiprocessing resource_tracker helper started
                # on the first spawn (never a worker).
                assert all(not _child_alive(pid) for pid in child_pids)
                parent_children_after = {
                    proc.pid: proc
                    for proc in psutil.Process().children(recursive=True)
                }
                new_children = set(parent_children_after) - parent_children_before
                for pid in new_children:
                    cmdline = " ".join(parent_children_after[pid].cmdline())
                    assert "multiprocessing.resource_tracker" in cmdline, (
                        pid,
                        cmdline,
                    )
                assert not (new_children & child_pids)

                # Refs in exact order 0..3 and exact total volume.
                refs = reuse.refs
                assert isinstance(refs, tuple) and len(refs) == 4
                assert [ref.index for ref in refs] == [0, 1, 2, 3]
                for index, ref in enumerate(refs):
                    assert isinstance(ref, ProjectionRef)
                    assert ref.index == index
                    assert ref.bbox == bboxes[index]
                    assert ref.nbytes == projection_nbytes(bboxes[index])
                    assert os.path.isfile(ref.path)
                assert len({ref.path for ref in refs}) == 4
                assert sum(ref.nbytes for ref in refs) == required
                assert reuse.required_bytes == required
                assert reuse.staged_bytes == store.staged_bytes == required
                assert reuse.is_active is True
                assert reuse.fallback_reason is None
                assert reuse.direct_reads == 0
                assert reuse.cache_hits == 0

                # Make ONLY the temporary FITS sources unavailable. Any
                # decode attempt from here on would fail; cache reads must
                # not decode.
                for path in paths:
                    path.unlink()
                assert all(not path.exists() for path in paths)
                assert all(os.path.isfile(ref.path) for ref in refs)

                expected_hits = 0
                for i in range(4):
                    rgb, mask = reuse.read_crop(i, bboxes[i])
                    _assert_same_plane(
                        rgb, mask, *baseline_full[i]
                    )
                    assert reuse.last_read_breakdown == ZERO_BREAKDOWN
                    expected_hits += 1
                    rgb_crop, mask_crop = reuse.read_crop(
                        i, crop_bboxes[i]
                    )
                    _assert_same_plane(
                        rgb_crop, mask_crop, *baseline_crop[i]
                    )
                    assert reuse.last_read_breakdown == ZERO_BREAKDOWN
                    expected_hits += 1
                assert expected_hits == 8
                assert reuse.cache_hits == expected_hits
                assert reuse.direct_reads == 0
                assert reuse.staged_bytes == required

    # Context exit cleaned the owned store directory and left the root empty.
    assert reuse.is_active is False
    assert reuse.is_closed is True
    if store_dir is not None:
        assert not os.path.exists(store_dir)
    assert list(root.iterdir()) == []

    if skip_reason is not None:
        assert created == []
        assert all(ref is None for ref in reuse.refs)
        assert reuse.direct_reads == 0
        assert reuse.cache_hits == 0
        assert reuse.staged_bytes == 0
        pytest.skip(skip_reason)

