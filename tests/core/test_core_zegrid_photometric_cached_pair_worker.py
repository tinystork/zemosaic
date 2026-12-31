"""ZM-550-M3d7c — cached pair worker over already-staged projection planes.

Covers the frozen M3d7c contract:

* ``init_projection_pair_worker`` metadata validation: nonempty distinct
  string frame ids, consistent ids/bboxes/refs lengths, valid positive
  integral canvas dimensions, integral nonempty canvas-contained bboxes,
  every ref a :class:`ProjectionRef` with index equal to its position, exact
  bbox, ``projection_nbytes(bbox)`` and distinct valid path strings; all
  validated before publishing globals; failure leaves the worker
  uninitialized and a failed re-init clears previously published state.
* ``_ProjectionPairReader.read_crop``: index validation, delegation to
  ``read_projection_crop`` (no direct FITS fallback, no decoding, no
  relative factor application, no retained arrays), zero breakdown on
  success, error propagation.
* Real spawn: :class:`~concurrent.futures.ProcessPoolExecutor` with
  ``init_projection_pair_worker`` as initializer; the parent stages
  already-projected planes through an admitted
  :class:`ProjectionReuseProvider` full read per frame (OFF and non-unity
  ON factors, same factors as the direct reference) and sends only
  refs/IDs/bboxes/canvas to the child; the store stays alive until pool
  shutdown; cached results are bit-identical to the FITS direct worker with
  zero decodes/reprojects and two logical reads; no FITS dependency after
  staging (private temp inputs renamed before the child run); a truncated
  cached entry fails closed; store cleanup verified after pool exit.

Only the DEV seed 20261229 is used. No production runtime is activated.
"""

from __future__ import annotations

import contextlib
import dataclasses
import multiprocessing as mp
import os
import shutil
import struct
import tempfile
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
    _ProjectionPairReader,
    init_pair_worker,
    init_projection_pair_worker,
    measure_pair_job,
    pack_pair_job,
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

WORLD_SEED = 20261229


# ---------------------------------------------------------------------------
# Fixtures / helpers (self-contained, real TAN RGB FITS; mirrors the pair
# worker test patterns)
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
        rng = np.random.default_rng(WORLD_SEED + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"cpw{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"cpw{i}.fits"),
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

    Guards parent-side unit tests so the parent runtime is never left
    mutated by worker initializations.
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
    assert (h * w) % 8 != 0
    assert np.any(base & ~common)
    assert np.count_nonzero(common[:, 1:] != common[:, :-1]) > 0
    n_common = int(np.count_nonzero(common))
    candidate = (n_common, u, v, bbox[0], bbox[1], bbox[2], bbox[3])
    job = pack_pair_job(7, candidate, common)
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


def _pack_edge(value) -> bytes:
    return struct.pack("<d", float(value))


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
    assert _pack_edge(got_edge) == _pack_edge(exp_edge)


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


def _store_root() -> Path:
    """Dedicated existing temp root per store so stores never collide."""
    return Path(tempfile.mkdtemp(prefix="cached-pair-worker-"))


def _remove_tree(root: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)


def _valid_metadata(tmp_path):
    """Stage real planes; the store stays alive until the caller closes it.

    Returns (descs, canvas, ids, bboxes, refs, nbytes, store, root).
    """
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=3)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    ids = [f.frame_id.logical_path for f in descs]
    bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    nbytes = [projection_nbytes(b) for b in bboxes]
    root = _store_root()
    store = ProjectionStore(root, max_bytes=10**12)
    refs = []
    for i, full in enumerate(bboxes):
        data, valid = provider.read_crop(i, full)
        refs.append(store.stage(i, full, data, valid))
    return descs, canvas, ids, bboxes, refs, nbytes, store, root


def _close_store(store, root) -> None:
    store.close()
    _remove_tree(root)


def _assert_worker_uninitialized(job):
    assert pw._WORKER_PROVIDER is None
    assert pw._WORKER_CANVAS is None
    assert pw._WORKER_FRAME_IDS is None
    assert pw._WORKER_BBOXES is None
    with pytest.raises(RuntimeError, match="not initialized"):
        measure_pair_job(job)


def _attempt_init(job, ids, bboxes, canvas, refs, **overrides):
    kw = dict(frame_ids=ids, bboxes=bboxes, canvas=canvas, refs=refs)
    kw.update(overrides)
    with _isolated_worker_state():
        with pytest.raises((ValueError, TypeError)):
            init_projection_pair_worker(**kw)
        _assert_worker_uninitialized(job)


# ---------------------------------------------------------------------------
# 1. Reader: index validation, zero breakdown, error propagation, no retained arrays
# ---------------------------------------------------------------------------

def test_reader_read_crop_zero_breakdown_and_owned_copies(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    root = _store_root()
    try:
        with ProjectionStore(root, max_bytes=10**12) as store:
            full = provider.bboxes[0]
            data, valid = provider.read_crop(0, full)
            ref = store.stage(0, full, data, valid)

            reader = _ProjectionPairReader((ref,))
            assert reader.last_read_breakdown is None

            out_rgb, out_valid = reader.read_crop(0, full)
            assert reader.last_read_breakdown == {
                "decoded": 0,
                "decode_s": 0.0,
                "reprojected": 0,
                "reproject_s": 0.0,
            }
            h, w = full[1] - full[0], full[3] - full[2]
            assert out_rgb.dtype == np.float32 and out_rgb.shape == (h, w, 3)
            assert out_valid.dtype == np.bool_ and out_valid.shape == (h, w)
            assert np.array_equal(out_rgb, data, equal_nan=True)
            assert np.array_equal(out_valid, valid)
            # Fresh owned copies: mutating one read cannot affect the next.
            out_rgb[:] = -np.inf
            out_valid[:] = False
            again_rgb, again_valid = reader.read_crop(0, full)
            assert np.array_equal(again_rgb, data, equal_nan=True)
            assert np.array_equal(again_valid, valid)

            # Index validation: rejected before any store call.
            for bad_index in (1, -1, True, 0.5, "0"):
                with pytest.raises(ValueError, match="index"):
                    reader.read_crop(bad_index, full)

            # Store errors propagate: no direct FITS fallback, no decoding,
            # no factors, no retained arrays.
            with pytest.raises(ProjectionStoreError, match="not contained"):
                reader.read_crop(0, (0, 1, 0, 10**6))
            assert reader.last_read_breakdown is None

            missing = ProjectionRef(
                path="/nonexistent/entry.proj", index=0, bbox=full,
                nbytes=projection_nbytes(full),
            )
            blind = _ProjectionPairReader((missing,))
            with pytest.raises(ProjectionStoreError, match="missing"):
                blind.read_crop(0, full)
            assert blind.last_read_breakdown is None
    finally:
        _remove_tree(root)


# ---------------------------------------------------------------------------
# 2. init_projection_pair_worker: invalid metadata rejected before any read
# ---------------------------------------------------------------------------

@_isolated_worker_state()
def test_init_projection_pair_worker_rejects_invalid_metadata(tmp_path):
    descs, canvas, ids, bboxes, refs, nbytes, store, root = _valid_metadata(
        tmp_path
    )
    try:
        job, *_ = _build_job(descs, canvas)
        h, w = canvas.height, canvas.width

        # ids
        _attempt_init(job, [], bboxes, canvas, refs)
        _attempt_init(job, [ids[0], 123], bboxes, canvas, refs)
        _attempt_init(job, ["", ids[1]], bboxes, canvas, refs)
        _attempt_init(job, [ids[0], ids[0]], bboxes, canvas, refs)
        # consistent lengths
        _attempt_init(job, ids, bboxes[:-1], canvas, refs)
        _attempt_init(job, ids, bboxes, canvas, refs[:-1])
        # canvas: positive integral dimensions
        _attempt_init(
            job, ids, bboxes, dataclasses.replace(canvas, height=0), refs
        )
        _attempt_init(
            job, ids, bboxes, dataclasses.replace(canvas, width=-3), refs
        )
        _attempt_init(
            job, ids, bboxes, dataclasses.replace(canvas, height=np.float64(10.0)),
            refs,
        )
        # object without height/width
        _attempt_init(job, ids, bboxes, SimpleNamespace(width=10), refs)
        # bboxes: integral, nonempty, canvas-contained
        bad = list(bboxes); bad[0] = (bboxes[0][0], bboxes[0][0], 0, 5)
        _attempt_init(job, ids, bad, canvas, refs)  # empty height
        bad = list(bboxes); bad[0] = (0, 5, 0, 0)
        _attempt_init(job, ids, bad, canvas, refs)  # empty width
        bad = list(bboxes); bad[0] = (0.5, 3, 0, 2)
        _attempt_init(job, ids, bad, canvas, refs)  # float coord
        bad = list(bboxes); bad[0] = (True, 3, 0, 2)
        _attempt_init(job, ids, bad, canvas, refs)  # bool coord
        bad = list(bboxes); bad[0] = (h, h + 1, 0, 5)
        _attempt_init(job, ids, bad, canvas, refs)  # beyond canvas height
        bad = list(bboxes); bad[0] = (-1, 3, 0, 2)
        _attempt_init(job, ids, bad, canvas, refs)  # negative origin
        # refs
        _attempt_init(
            job, ids, bboxes, canvas, ["not-a-ref"] + list(refs[1:])
        )
        swapped = list(refs); swapped[0], swapped[1] = refs[1], refs[0]
        _attempt_init(job, ids, bboxes, canvas, tuple(swapped))  # index != position
        bad = list(refs); bad[0] = dataclasses.replace(
            refs[0],
            bbox=(bboxes[0][0], bboxes[0][1], bboxes[0][2], bboxes[0][3] + 1),
        )
        _attempt_init(job, ids, bboxes, canvas, tuple(bad))  # exact bbox
        bad = list(refs); bad[0] = dataclasses.replace(refs[0], nbytes=nbytes[0] + 1)
        _attempt_init(job, ids, bboxes, canvas, tuple(bad))  # nbytes
        bad = list(refs); bad[0] = dataclasses.replace(refs[0], path=123)
        _attempt_init(job, ids, bboxes, canvas, tuple(bad))  # path not str
        bad = list(refs); bad[0] = dataclasses.replace(refs[0], path="")
        _attempt_init(job, ids, bboxes, canvas, tuple(bad))  # empty path
        bad = list(refs); bad[1] = dataclasses.replace(refs[1], path=refs[0].path)
        _attempt_init(job, ids, bboxes, canvas, tuple(bad))  # distinct paths

        # metadata only: a ref with a missing path is accepted at init (no
        # reads, no existence check during initialization).
        missing = dataclasses.replace(refs[0], path="/nonexistent/entry.proj")
        init_projection_pair_worker(
            ids, bboxes, canvas, tuple([missing] + list(refs[1:]))
        )
        assert isinstance(pw._WORKER_PROVIDER, _ProjectionPairReader)
        assert pw._WORKER_FRAME_IDS == tuple(ids)
        assert pw._WORKER_BBOXES == tuple(bboxes)
        assert pw._WORKER_CANVAS is canvas
    finally:
        _close_store(store, root)


def test_init_projection_pair_worker_valid_publishes_snapshot_tuples(tmp_path):
    descs, canvas, ids, bboxes, refs, _nbytes, store, root = _valid_metadata(
        tmp_path
    )
    try:
        with _isolated_worker_state():
            init_projection_pair_worker(ids, bboxes, canvas, refs)
            assert isinstance(pw._WORKER_PROVIDER, _ProjectionPairReader)
            assert pw._WORKER_CANVAS is canvas
            assert pw._WORKER_FRAME_IDS == tuple(ids)
            assert isinstance(pw._WORKER_FRAME_IDS, tuple)
            assert pw._WORKER_BBOXES == tuple(bboxes)
            assert isinstance(pw._WORKER_BBOXES, tuple)
            assert pw._WORKER_PROVIDER._refs == tuple(refs)
            assert isinstance(pw._WORKER_PROVIDER._refs, tuple)
    finally:
        _close_store(store, root)


# ---------------------------------------------------------------------------
# 3. Failed re-init clears previously published state
# ---------------------------------------------------------------------------

@_isolated_worker_state()
def test_failed_reinit_clears_cached_state(tmp_path):
    descs, canvas, ids, bboxes, refs, nbytes, store, root = _valid_metadata(
        tmp_path
    )
    try:
        job, *_ = _build_job(descs, canvas)

        # Successful init publishes state.
        init_projection_pair_worker(ids, bboxes, canvas, refs)
        assert pw._WORKER_PROVIDER is not None
        assert pw._WORKER_FRAME_IDS == tuple(ids)

        # Failed re-init clears everything and leaves the worker uninitialized.
        bad = list(refs); bad[0] = dataclasses.replace(
            refs[0], nbytes=nbytes[0] + 1
        )
        with pytest.raises(ValueError):
            init_projection_pair_worker(ids, bboxes, canvas, tuple(bad))
        _assert_worker_uninitialized(job)

        # A subsequent valid re-init works again.
        init_projection_pair_worker(ids, bboxes, canvas, refs)
        assert pw._WORKER_PROVIDER is not None
        result = measure_pair_job(job)
        assert result.reads == 2
    finally:
        _close_store(store, root)


# ---------------------------------------------------------------------------
# 4. Cached worker in-process parity (reader path, zero decodes/reprojects)
# ---------------------------------------------------------------------------

def test_cached_worker_in_process_parity_zero_decodes(tmp_path):
    descs, canvas, ids, bboxes, refs, _nbytes, store, root = _valid_metadata(
        tmp_path
    )
    try:
        job, u, v, bbox, common, n_common = _build_job(descs, canvas)
        expected = _serial_reference(
            descs, canvas, u, v, bbox, common, n_common, None,
        )

        with _isolated_worker_state():
            init_projection_pair_worker(ids, bboxes, canvas, refs)
            assert pw._WORKER_PROVIDER is not None
            result = measure_pair_job(job)

            assert result.ordinal == job.ordinal
            assert result.u == u and result.v == v
            assert result.reads == 2
            assert result.decoded == 0 and result.reprojected == 0
            assert result.decode_s == 0.0 and result.reproject_s == 0.0
            assert isinstance(result.read_s, float) and np.isfinite(
                result.read_s
            ) and result.read_s >= 0.0
            _assert_obs_exact(result.observation, expected)
    finally:
        _close_store(store, root)


# ---------------------------------------------------------------------------
# 5. Real spawn: cached vs FITS direct worker, OFF and ON, no FITS dependency
# ---------------------------------------------------------------------------

def test_spawn_cached_worker_off_on_parity_and_no_fits_dependency(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, u, v, bbox, common, n_common = _build_job(descs, canvas)
    factors = _factors_for(descs)
    fits_paths = [str(f.source_path) for f in descs]

    # Direct serial references (parent, OFF then ON with non-unity RGB factors).
    serial_off = _serial_reference(
        descs, canvas, u, v, bbox, common, n_common, None,
    )
    serial_on = _serial_reference(
        descs, canvas, u, v, bbox, common, n_common, factors,
    )
    assert serial_off is not None and serial_on is not None
    assert serial_off[0].tobytes() != serial_on[0].tobytes()

    # FITS direct workers (spawn), sanity: the direct worker matches the serial
    # reference bit for bit.
    direct_off = _run_direct_worker(descs, canvas, job, None)
    direct_on = _run_direct_worker(descs, canvas, job, factors)
    _assert_obs_exact(direct_off.observation, serial_off)
    _assert_obs_exact(direct_on.observation, serial_on)
    assert direct_off.reads == 2 and direct_off.decoded == 2 \
        and direct_off.reprojected == 2
    assert direct_on.reads == 2 and direct_on.decoded == 2 \
        and direct_on.reprojected == 2

    root_off = _store_root()
    root_on = _store_root()
    try:
        # Cached workers: OFF and ON, same factors as the direct references.
        cached_off, refs_off, root_off = _run_cached_worker(
            descs, canvas, job, None, fits_paths, root_off
        )
        cached_on, refs_on, root_on = _run_cached_worker(
            descs, canvas, job, factors, fits_paths, root_on
        )

        # Exact scientific float bits vs the direct worker.
        _assert_obs_exact(cached_off.observation, direct_off.observation)
        _assert_obs_exact(cached_on.observation, direct_on.observation)
        assert cached_off.observation[0].tobytes() == \
            direct_off.observation[0].tobytes()
        assert cached_off.observation[1].tobytes() == \
            direct_off.observation[1].tobytes()
        assert cached_on.observation[0].tobytes() == \
            direct_on.observation[0].tobytes()
        assert cached_on.observation[1].tobytes() == \
            direct_on.observation[1].tobytes()

        # Ordinal, same mask (same job), two logical reads in both.
        assert cached_off.ordinal == job.ordinal == direct_off.ordinal
        assert cached_on.ordinal == job.ordinal == direct_on.ordinal
        assert cached_off.u == u and cached_off.v == v
        assert cached_on.u == u and cached_on.v == v
        assert cached_off.reads == 2 and cached_on.reads == 2

        # Zero decodes/reprojects on the cached path; two on the direct path.
        assert cached_off.decoded == 0 and cached_off.reprojected == 0
        assert cached_off.decode_s == 0.0 and cached_off.reproject_s == 0.0
        assert cached_on.decoded == 0 and cached_on.reprojected == 0
        assert cached_on.decode_s == 0.0 and cached_on.reproject_s == 0.0
        assert direct_off.decoded == 2 and direct_off.reprojected == 2
        assert direct_on.decoded == 2 and direct_on.reprojected == 2
        assert isinstance(cached_off.read_s, float) and cached_off.read_s >= 0.0
        assert isinstance(cached_on.read_s, float) and cached_on.read_s >= 0.0

        # Cleanup after pool exit: store torn down, ref paths gone.
        assert all(not os.path.exists(r.path) for r in refs_off)
        assert all(not os.path.exists(r.path) for r in refs_on)
    finally:
        _remove_tree(root_off)
        _remove_tree(root_on)


# ---------------------------------------------------------------------------
# 6. Truncated cached entry fails closed
# ---------------------------------------------------------------------------

def test_truncated_cached_entry_fails_closed(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    job, u, v, bbox, common, n_common = _build_job(descs, canvas)
    fits_paths = [str(f.source_path) for f in descs]

    root = _store_root()
    try:
        provider = wrapped = refs = None
        with _isolated_worker_state():
            zz._arm_relative_photometry_factors(None)
            try:
                provider, wrapped, refs = _stage_planes(
                    descs, canvas, None, root
                )
            finally:
                zz._arm_relative_photometry_factors(None)
        try:
            # No FITS fallback is possible: drop the private temp inputs.
            for path in fits_paths:
                os.rename(path, path + ".nomfits")
            try:
                # Truncate one staged entry (targets frame u, read first).
                target = refs[u].path
                size = os.path.getsize(target)
                assert size > 2
                os.truncate(target, size - 1)
                ids = [f.frame_id.logical_path for f in descs]
                bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
                ctx = mp.get_context("spawn")
                with ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    initializer=init_projection_pair_worker,
                    initargs=(ids, bboxes, canvas, refs),
                ) as ex:
                    with pytest.raises(ValueError, match="size changed"):
                        ex.submit(measure_pair_job, job).result(timeout=180)
            finally:
                for path in fits_paths:
                    os.rename(path + ".nomfits", path)
        finally:
            wrapped.close()
    finally:
        _remove_tree(root)


# ---------------------------------------------------------------------------
# Helpers used by the spawn tests (defined after the tests that use them)
# ---------------------------------------------------------------------------

def _stage_planes(descs, canvas, factors, root: Path):
    """Stage every frame's full plane via an admitted ProjectionReuseProvider.

    The parent arms the same factors as the direct reference so staged
    planes already carry the relative-photometry normalization; the child
    never receives or applies factors. Returns (provider, wrapped, refs);
    the caller keeps the store alive until the pool shuts down and closes it.
    """
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    wrapped = ProjectionReuseProvider(
        provider, root=root, max_bytes=required, reserve_bytes=0
    )
    wrapped.__enter__()
    try:
        assert wrapped.is_admitted
        assert wrapped.fallback_reason is None
        for i, full in enumerate(provider.bboxes):
            data, valid = wrapped.read_crop(i, full)
            assert data.shape == (full[1] - full[0], full[3] - full[2], 3)
            assert valid.shape == (full[1] - full[0], full[3] - full[2])
        assert wrapped.direct_reads == len(provider.bboxes)
        assert wrapped.cache_hits == 0
        refs = wrapped.refs
        assert all(r is not None for r in refs)
        assert all(isinstance(r, ProjectionRef) for r in refs)
        return provider, wrapped, refs
    except BaseException:
        wrapped.close()
        raise


def _run_direct_worker(descs, canvas, job, factors):
    """FITS direct worker: real spawn pool with init_pair_worker."""
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=ctx,
        initializer=init_pair_worker,
        initargs=(descs, canvas, factors),
    ) as ex:
        return ex.submit(measure_pair_job, job).result(timeout=180)


def _run_cached_worker(descs, canvas, job, factors, fits_paths, root: Path):
    """Cached worker: parent stages, then a spawned child reads only staged planes.

    The private temp FITS inputs are renamed away while the child runs to
    prove the child has no FITS dependency.
    """
    with _isolated_worker_state():
        zz._arm_relative_photometry_factors(factors)
        try:
            provider, wrapped, refs = _stage_planes(descs, canvas, factors, root)
        finally:
            zz._arm_relative_photometry_factors(None)
    try:
        # Drop the private temp inputs: the child must not need them.
        for path in fits_paths:
            os.rename(path, path + ".nomfits")
        try:
            ids = [f.frame_id.logical_path for f in descs]
            bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=1,
                mp_context=ctx,
                initializer=init_projection_pair_worker,
                initargs=(ids, bboxes, canvas, refs),
            ) as ex:
                result = ex.submit(measure_pair_job, job).result(timeout=180)
        finally:
            for path in fits_paths:
                os.rename(path + ".nomfits", path)
    finally:
        wrapped.close()
    assert wrapped.is_closed
    assert all(not os.path.exists(r.path) for r in refs)
    return result, refs, root


# ---------------------------------------------------------------------------
# REWORK-1: reader breakdown reset before index checks; strict ref metadata validation
# ---------------------------------------------------------------------------

def _assert_all_worker_globals_none() -> None:
    assert pw._WORKER_PROVIDER is None
    assert pw._WORKER_CANVAS is None
    assert pw._WORKER_FRAME_IDS is None
    assert pw._WORKER_BBOXES is None


def test_reader_read_crop_breakdown_reset_before_each_bad_index(tmp_path):
    """Regression: a successful read precedes each bad index; every bad index
    raises and leaves last_read_breakdown None (reset happens first)."""
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=1)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    root = _store_root()
    try:
        with ProjectionStore(root, max_bytes=10**12) as store:
            full = provider.bboxes[0]
            data, valid = provider.read_crop(0, full)
            ref = store.stage(0, full, data, valid)

            reader = _ProjectionPairReader((ref,))
            # Successful read sets the zero breakdown.
            out_rgb, out_valid = reader.read_crop(0, full)
            assert reader.last_read_breakdown == {
                "decoded": 0,
                "decode_s": 0.0,
                "reprojected": 0,
                "reproject_s": 0.0,
            }
            assert np.array_equal(out_rgb, data, equal_nan=True)
            assert np.array_equal(out_valid, valid)

            # Each bad index raises and leaves the breakdown None.
            for bad_index in (1, -1, True, 0.5, "0"):
                # Successful read before every bad index.
                reader.read_crop(0, full)
                assert reader.last_read_breakdown is not None
                with pytest.raises(ValueError, match="index"):
                    reader.read_crop(bad_index, full)
                assert reader.last_read_breakdown is None
    finally:
        _remove_tree(root)


@_isolated_worker_state()
def test_init_projection_pair_worker_rejects_bad_ref_metadata_after_valid_init(tmp_path):
    """Invalid reinit after valid data: relative path, bool/float index,
    float nbytes; all four worker globals None after each error."""
    descs, canvas, ids, bboxes, refs, nbytes, store, root = _valid_metadata(
        tmp_path
    )
    try:
        job, *_ = _build_job(descs, canvas)

        # Valid init publishes state.
        init_projection_pair_worker(ids, bboxes, canvas, refs)
        assert pw._WORKER_PROVIDER is not None

        # Relative (non-absolute) path rejected, worker cleared.
        bad = list(refs)
        bad[0] = dataclasses.replace(refs[0], path="relative/path.proj")
        with pytest.raises(ValueError, match="absolute"):
            init_projection_pair_worker(ids, bboxes, canvas, tuple(bad))
        _assert_all_worker_globals_none()

        # index=False rejected.
        bad = list(refs)
        bad[0] = dataclasses.replace(refs[0], index=False)
        with pytest.raises(ValueError, match="index"):
            init_projection_pair_worker(ids, bboxes, canvas, tuple(bad))
        _assert_all_worker_globals_none()

        # index=0.0 rejected.
        bad = list(refs)
        bad[0] = dataclasses.replace(refs[0], index=0.0)
        with pytest.raises(ValueError, match="index"):
            init_projection_pair_worker(ids, bboxes, canvas, tuple(bad))
        _assert_all_worker_globals_none()

        # nbytes=float(expected) rejected.
        bad = list(refs)
        bad[0] = dataclasses.replace(refs[0], nbytes=float(nbytes[0]))
        with pytest.raises(ValueError, match="nbytes"):
            init_projection_pair_worker(ids, bboxes, canvas, tuple(bad))
        _assert_all_worker_globals_none()

        # A subsequent valid re-init works again.
        init_projection_pair_worker(ids, bboxes, canvas, refs)
        assert pw._WORKER_PROVIDER is not None
        result = measure_pair_job(job)
        assert result.reads == 2
    finally:
        _close_store(store, root)
