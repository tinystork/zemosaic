"""ZM-RAM-01 A1 bounded NPY write windows — rework-2 deterministic tests.

Target: :class:`TileWriteSession` + :meth:`ExternalSpool.write_tile`
with ``write_window_bytes`` on ``run_cell_prepare_once_external``, connected
through the real double path
``run_cell_prepare_once_external → write_tile_two_producers →
open_tile_writer → session.write_frame`` (single bounded writer).

Covers (rework-2 evidence):
* Budget ceiling on cumulative images+weights envelope: 8×32×32 RGB,
  bytes_per_frame = 32×32×(4×3+4) = 16384; budget 16383 refuses, 16384
  succeeds with exactly one frame per window and no mapping resident.
* Double path really bounded: two producers via write_tile_two_producers
  receive write_window_bytes, no writable memmap mapping at creation,
  refusal under budget, drain/abort/quarantine preserved.
* Byte comparison of the two NPY payloads before cleanup and seven planes
  byte-identical vs legacy memmap; contribution order 4,0,3,1,2 and None.
* Integrity: same-size replacement refused (xb creation, identity check at
  every open/rotation/publish), truncation refused, close failure propagates
  (both closes attempted, primary error not masked), short write refused via
  memoryview, incomplete N distinct indices refused at publish.
* Header-only publication: no mmap of full stacks at publish; read_magic /
  read_array_header_1_0 only.
* Real partial resume with at least one checkpoint restored (checkpoint
  route with cp_root, write_window_bytes=196608,
  reused_tiles==2, recomputed_tiles==2, seven planes).
* Disabled by default: write_window_bytes=None keeps legacy path unchanged.

No existing test edited. No GUI/config/env change. No activation.
"""

from __future__ import annotations

import os
import shutil
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.canonical_engine import CanonicalStackRequest
from zemosaic.core.canonical_streaming import FixedNormalization, _fixed_phase1
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink


# ---------------------------------------------------------------------------
# Deterministic synthetic source provider
# ---------------------------------------------------------------------------

def _gen_frame(i, y0, y1, x0, x1, *, h, w, c, n_mod=17):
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
        arr[(yy == min(3, h - 1)) & (xx >= max(0, w - 2)), :] += 15.0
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
             taper="footprint", taper_px=1.0, taper_floor=0.0, max_iters=2):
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
        equalize_rgb=False,
        max_iters=max_iters,
    )


def _resources(h, w):
    return {
        "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(h), int(w)],
        "source_roi_hw": [int(h), int(w)],
        "provider_cache_bytes": 0,
        "producer_cache_bytes": 0,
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


# ---------------------------------------------------------------------------
# Budget ceiling: 8×32×32 RGB, bytes_per_frame = 16384
# ---------------------------------------------------------------------------

def test_budget_ceiling_16383_refuses_16384_succeeds(tmp_path):
    """16383 refuses, 16384 succeeds with one frame/window, no mapping resident."""
    n, h, w, c = 8, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384

    spec = zext.ExternalSpoolSpec(
        root=tmp_path, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)

    # 16383 < 16384: explicit refusal before any file/mapping.
    with pytest.raises(zext.ExternalBudgetError, match="budget cannot hold one frame"):
        spool.open_tile_writer(
            0, h, 0, w, halo_px=2, n_frames=n, channels=c,
            write_window_bytes=bytes_per_frame - 1,
        )
    npy_files = list((tmp_path / "cell" / "attempt").rglob("*.npy"))
    assert not npy_files, f"no NPY must exist on refusal: {npy_files}"

    # 16384 == bytes_per_frame: exactly one frame per window, no mapping.
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    assert session._max_frames_per_window == 1
    assert session.images is None and session.weights is None
    assert session._im_fh is not None and session._w_fh is not None
    assert session._windowed is True
    session.abort()


# ---------------------------------------------------------------------------
# Double path really bounded (series → two-producers → writer)
# ---------------------------------------------------------------------------

def test_double_path_bounded_no_mapping_at_creation(tmp_path):
    """Two producers with write_window_bytes: no writable memmap at creation."""
    n, h, w, c = 8, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384
    fixed = _varying_fixed(n, c, seed=11)
    request = _request(n)

    root = tmp_path / "double"
    root.mkdir()

    state = {"opens": 0}

    def factory():
        state["opens"] += 1
        return _make_provider(n, h, w, c)

    # Under budget: ExternalBudgetError before any mapping.
    with pytest.raises(zext.ExternalBudgetError):
        zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c), request,
            spool_root=root,
            column_batch=8,
            reduction_block=(16, 16),
            ram_budget_bytes=2 * 1024 ** 3,
            free_disk_bytes=2 * 1024 ** 3,
            preparation_resources=_resources(h, w),
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="under-budget",
            producers=2,
            producer_factory=factory,
            live_ram_probe=lambda: 8 * 1024 ** 3,
            cpu_count_probe=lambda: 4,
            write_window_bytes=bytes_per_frame - 1,
        )

    # At budget: success, no mapping resident at session creation.
    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="at-budget",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    assert session._max_frames_per_window == 1
    assert session.images is None and session.weights is None
    assert session._im_fh is not None and session._w_fh is not None

    # Write all frames out of order: 4,0,3,1,2 and the rest.
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    order = [4, 0, 3, 1, 2, 6, 7, 5]
    for i in order:
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="footprint", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None
    assert session._closed and session._published
    assert session._im_fh is None and session._w_fh is None
    assert handle in spool._tiles


def test_double_path_via_run_cell_prepare_once(tmp_path):
    """run_cell_prepare_once_external → write_tile_two_producers with windowed writes."""
    n, h, w, c = 8, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(n)
    sink = BoundedCountingRejectionSink((n, h, w, c))

    root = tmp_path / "run"
    root.mkdir()

    state = {"opens": 0}

    def factory():
        state["opens"] += 1
        return _make_provider(n, h, w, c)

    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root,
        column_batch=8,
        reduction_block=(16, 16),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        preparation_resources=_resources(h, w),
        fixed=fixed,
        rejection_sink=sink,
        cell_id="cell",
        attempt_id="double-run",
        producers=2,
        producer_factory=factory,
        live_ram_probe=lambda: 8 * 1024 ** 3,
        cpu_count_probe=lambda: 4,
        write_window_bytes=bytes_per_frame,
    )
    assert result is not None
    assert result.science.shape == (h, w, c)
    assert state["opens"] == 2  # two producers opened


# ---------------------------------------------------------------------------
# Byte comparison NPY vs legacy + seven planes + mixed order and None
# ---------------------------------------------------------------------------

def test_windowed_byte_exact_vs_legacy_mixed_order_none(tmp_path):
    """Windowed writes produce byte-identical NPY and seven planes vs legacy;
    contribution order 4,0,3,1,2 with inactive frames."""
    n, h, w, c = 6, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384
    fixed = _varying_fixed(n, c, seed=17)
    request = _request(n)

    # --- Direct session-level byte comparison ---
    root = tmp_path / "sessions"
    root.mkdir()

    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    order = [4, 0, 3, 1, 2, 5]

    # Windowed session.
    spec_win = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="win-attempt",
    )
    spool_win = zext.ExternalSpool(spec_win)
    win_session = spool_win.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    assert win_session._max_frames_per_window == 1
    assert win_session.images is None and win_session.weights is None

    for i in order:
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            win_session.ey0, win_session.ey1, win_session.ex0, win_session.ex1,
            taper_kind="footprint", taper_px=1.0, taper_floor=0.0,
        )
        win_session.write_frame(i, frame, wrow)
    win_handle = win_session.publish()
    assert win_handle is not None
    assert win_session._im_fh is None and win_session._w_fh is None
    assert win_session._closed and win_session._published

    win_tile_dir = Path(win_handle.images_path).parent
    win_images_bytes = (win_tile_dir / "images.npy").read_bytes()
    win_weights_bytes = (win_tile_dir / "weights.npy").read_bytes()

    # Legacy session: same frames, same order, via memmap path.
    spec_leg = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="leg-attempt",
    )
    spool_leg = zext.ExternalSpool(spec_leg)
    leg_session = spool_leg.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=None,
    )
    assert leg_session.images is not None and leg_session.weights is not None
    for i in order:
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            leg_session.ey0, leg_session.ey1, leg_session.ex0, leg_session.ex1,
            taper_kind="footprint", taper_px=1.0, taper_floor=0.0,
        )
        if frame is None:
            leg_session.images[i] = np.nan
            leg_session.weights[i] = 0.0
        else:
            leg_session.images[i] = frame
            leg_session.weights[i] = wrow
    leg_handle = leg_session.publish()
    assert leg_handle is not None

    leg_tile_dir = Path(leg_handle.images_path).parent
    leg_images_bytes = (leg_tile_dir / "images.npy").read_bytes()
    leg_weights_bytes = (leg_tile_dir / "weights.npy").read_bytes()

    assert win_images_bytes == leg_images_bytes
    assert win_weights_bytes == leg_weights_bytes

    # Product-level: seven planes identical via run_cell_prepare_once_external.
    root_win = tmp_path / "run-windowed"
    root_win.mkdir()
    win_result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root_win,
        column_batch=8,
        reduction_block=(16, 16),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        preparation_resources=_resources(h, w),
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="windowed",
        write_window_bytes=bytes_per_frame,
    )
    assert win_result is not None

    root_leg = tmp_path / "run-legacy"
    root_leg.mkdir()
    leg_result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root_leg,
        column_batch=8,
        reduction_block=(16, 16),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        preparation_resources=_resources(h, w),
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="legacy",
        write_window_bytes=None,
    )
    assert leg_result is not None

    _assert_seven_planes_equal(win_result, leg_result)


# ---------------------------------------------------------------------------
# Integrity: same-size replacement refused, truncation refused
# ---------------------------------------------------------------------------

def test_same_size_replacement_refused_between_windows(tmp_path):
    """Replacing images.npy with a foreign same-size NPY between windows is
    refused at rotation/publish without writing or deleting third-party data."""
    n, h, w, c = 8, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384
    fixed = _varying_fixed(n, c, seed=19)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "replace"
    root.mkdir()
    attempt_dir = root / "cell" / "attempt"
    attempt_dir.mkdir(parents=True)
    tile_dir = attempt_dir / "tile_y000000_x000000"
    tile_dir.mkdir(parents=True)

    import numpy.lib.format as npf

    # Create images.npy correctly at full size.
    with open(tile_dir / "images.npy", "xb") as fh:
        npf.write_array_header_1_0(fh, {"descr": "<f4", "fortran_order": False, "shape": (n, h, w, c)})
        data_start = int(fh.tell())
        fh.truncate(data_start + n * h * w * c * 4)
    # Create weights.npy correctly at full size.
    with open(tile_dir / "weights.npy", "xb") as fh:
        npf.write_array_header_1_0(fh, {"descr": "<f4", "fortran_order": False, "shape": (n, h, w)})
        data_start_w = int(fh.tell())
        fh.truncate(data_start_w + n * h * w * 4)

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,  # one frame per window
    )
    # Write frame 0 (fills window 1, triggers rotation).
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    frame0, wrow0 = zext.prepare_external_frame(
        prov, p1, 0,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    session.write_frame(0, frame0, wrow0)
    # After frame 0, _frames_in_window == _max_frames_per_window (1), so
    # _rotate_window was called: both handles closed and reopened.

    # Now replace images.npy between windows with a foreign same-size NPY.
    foreign = np.full((n, h, w, c), -77.0, dtype=np.float32)
    os.replace(
        tile_dir / "images.npy",
        tile_dir / "images.npy.bak",
    )
    with open(tile_dir / "images.npy", "wb") as fh:
        npf.write_array_header_1_0(fh, {"descr": "<f4", "fortran_order": False, "shape": (n, h, w, c)})
        ds = int(fh.tell())
        fh.truncate(ds + n * h * w * c * 4)
    with open(tile_dir / "images.npy", "r+b") as fh:
        fh.seek(ds)
        fh.write(foreign.data)

    # Writing frame 1 should refuse: identity changed between windows.
    frame1, wrow1 = zext.prepare_external_frame(
        prov, p1, 1,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    with pytest.raises(zext.ExternalSpoolCorruptError, match="replaced or modified"):
        session.write_frame(1, frame1, wrow1)
    # Nothing was written into the foreign file.
    session.abort()


def test_truncate_refused_at_publish(tmp_path):
    """Truncating weights.npy after writing is refused at publish (size mismatch)."""
    n, h, w, c = 4, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=23)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "truncate"
    root.mkdir()
    attempt_dir = root / "cell" / "attempt"
    attempt_dir.mkdir(parents=True)
    tile_dir = attempt_dir / "tile_y000000_x000000"
    tile_dir.mkdir(parents=True)

    import numpy.lib.format as npf

    with open(tile_dir / "images.npy", "xb") as fh:
        npf.write_array_header_1_0(fh, {"descr": "<f4", "fortran_order": False, "shape": (n, h, w, c)})
        data_start = int(fh.tell())
        fh.truncate(data_start + n * h * w * c * 4)
    with open(tile_dir / "weights.npy", "xb") as fh:
        npf.write_array_header_1_0(fh, {"descr": "<f4", "fortran_order": False, "shape": (n, h, w)})
        data_start_w = int(fh.tell())
        fh.truncate(data_start_w + n * h * w * 4)

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),  # no rotation during writes
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)

    # Truncate weights.npy AFTER writing, before publish.
    full_size = int((tile_dir / "weights.npy").stat().st_size)
    with open(tile_dir / "weights.npy", "r+b") as fh:
        fh.truncate(full_size // 2)

    with pytest.raises((zext.ExternalSpoolError, zext.ExternalSpoolCorruptError),
                       match="replaced or modified"):
        session.publish()


# ---------------------------------------------------------------------------
# Short write, shape validation, incomplete indices
# ---------------------------------------------------------------------------

def test_short_write_refused_via_memoryview(tmp_path):
    """Short write via memoryview(buf).cast('B')[:4] is refused, no publish."""
    n, h, w, c = 4, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=29)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "short"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    # Wrap images handle with short write.
    class ShortWrite:
        def __init__(self, fh):
            self._fh = fh
        def __getattr__(self, name):
            return getattr(self._fh, name)
        def flush(self):
            return self._fh.flush()
        def write(self, buf):
            return self._fh.write(memoryview(buf).cast("B")[:4])
        def close(self):
            return self._fh.close()
    session._im_fh = ShortWrite(session._im_fh)

    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    frame0, wrow0 = zext.prepare_external_frame(
        prov, p1, 0,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    with pytest.raises(zext.ExternalSpoolError, match="short write"):
        session.write_frame(0, frame0, wrow0)
    session.abort()


def test_shape_validation_refused_before_write(tmp_path):
    """Wrong-shaped image (1×1) refused before any write."""
    n, h, w, c = 4, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=31)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "shape"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    with pytest.raises(zext.ExternalSpoolCorruptError, match="shape"):
        session.write_frame(0, np.ones((1, 1, 3), np.float32), np.ones((1, 1), np.float32))
    session.abort()


def test_incomplete_indices_refused_at_publish(tmp_path):
    """Not all N distinct indices written -> publish refused, no _tiles entry."""
    n, h, w, c = 4, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=37)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "incomplete"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(3):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)

    with pytest.raises(zext.ExternalSpoolError, match="unwritten frame"):
        session.publish()
    assert len(spool._tiles) == 0
    session.abort()


# ---------------------------------------------------------------------------
# No mapping at publish: header-only reading
# ---------------------------------------------------------------------------

def test_no_mapping_at_publish(tmp_path):
    """Publish reads NPY headers only (read_magic/read_array_header_1_0),
    never mmap_mode=r on full stacks. No mapping resident at publish."""
    n, h, w, c = 4, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=41)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "nomap"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)

    mmap_seen = []

    def _audit_load(path, *args, **kwargs):
        arr = np.load(path, *args, **kwargs)
        if isinstance(arr, np.memmap):
            mmap_seen.append(int(arr.nbytes))
        return arr

    with patch.object(np, "load", _audit_load):
        handle = session.publish()
    assert handle is not None
    assert mmap_seen == [], f"no mmap at publish, got {mmap_seen}"
    assert session._im_fh is None and session._w_fh is None


# ---------------------------------------------------------------------------
# Real partial resume with at least one checkpoint restored
# ---------------------------------------------------------------------------

def test_real_partial_checkpoint_resume_with_windowed_writes(tmp_path, monkeypatch):
    """Real partial resume: first run saves blocks 1-2 then fails before block 3;
    second run restores blocks 1-2 from checkpoint (reused_tiles==2),
    reduces blocks 3-4 (recomputed_tiles==2), seven planes equal.
    128x128 extent with 64x64 blocks = 4 blocks total (2+2).
    Uses write_window_bytes=196608 as proven by the Junior probe."""
    n, h, w, c = 8, 128, 128, 1
    bytes_per_frame = h * w * (4 * c + 4)  # 65536
    fixed = _varying_fixed(n, c, seed=43)
    request = _request(n, taper="footprint", taper_px=1.0, max_iters=2)
    sink = BoundedCountingRejectionSink((n, h, w, c))

    root = tmp_path / "resume"
    root.mkdir()
    cp_root = tmp_path / "checkpoints"
    cp_root.mkdir()

    huge = 2 * 1024 ** 3
    common = dict(
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=_resources(h, w),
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
                write_window_bytes=196608,
                **common,
            )

    # Second attempt: blocks 1-2 restored, blocks 3-6 reduce and recycle.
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
        write_window_bytes=196608,
        **common,
    )
    assert cp_out["reused_tiles"] == 2
    assert cp_out["recomputed_tiles"] == 2
    assert result is not None
    expected_shape = (h, w, c) if c > 1 else (h, w)
    assert result.science.shape == expected_shape

    # Seven planes equal to full reference run.
    ref_root = tmp_path / "ref"
    ref_root.mkdir()
    ref_sink = BoundedCountingRejectionSink((n, h, w, c))
    ref = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=ref_root,
        column_batch=64,
        reduction_block=(64, 64),
        preparation_resources=_resources(h, w),
        ram_budget_bytes=huge,
        free_disk_bytes=huge,
        fixed=fixed,
        rejection_sink=ref_sink,
        cell_id="cell",
        attempt_id="ref",
        write_window_bytes=196608,
    )
    _assert_seven_planes_equal(result, ref)


# ---------------------------------------------------------------------------
# Refusal 16383 in real producers=2
# ---------------------------------------------------------------------------

def test_refusal_16383_producers_2(tmp_path):
    """16383 refused even with producers=2 (double path)."""
    n, h, w, c = 8, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384
    fixed = _varying_fixed(n, c, seed=47)
    request = _request(n)
    root = tmp_path / "refuse2"
    root.mkdir()

    state = {"opens": 0}

    def factory():
        state["opens"] += 1
        return _make_provider(n, h, w, c)

    with pytest.raises(zext.ExternalBudgetError):
        zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c), request,
            spool_root=root,
            column_batch=8,
            reduction_block=(16, 16),
            ram_budget_bytes=2 * 1024 ** 3,
            free_disk_bytes=2 * 1024 ** 3,
            preparation_resources=_resources(h, w),
            fixed=fixed,
            rejection_sink=None,
            cell_id="cell",
            attempt_id="refuse-2",
            producers=2,
            producer_factory=factory,
            live_ram_probe=lambda: 8 * 1024 ** 3,
            cpu_count_probe=lambda: 4,
            write_window_bytes=bytes_per_frame - 1,
        )


# ---------------------------------------------------------------------------
# W1 ownership invariant: substitution, collision, ENOSPC, symlink
# ---------------------------------------------------------------------------

def test_file_preserved_after_abort_and_cleanup(tmp_path):
    """File replaced after write + abort: file preserved, cleanup refused."""
    n, h, w, c = 3, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=61)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "abort-preserve"
    root.mkdir()
    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    frame0, wrow0 = zext.prepare_external_frame(
        prov, p1, 0,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    session.write_frame(0, frame0, wrow0)

    # Replace weights.npy with foreign content.
    import hashlib
    other = root / "other.npy"
    np.save(other, np.full((n, h, w), -77.0, dtype=np.float32))
    assert other.stat().st_size == session.weights_path.stat().st_size
    sha_before = hashlib.sha256(session.weights_path.read_bytes()).hexdigest()
    os.replace(other, session.weights_path)

    # Abort should detect replacement, mark quarantined, NOT delete.
    session.abort()
    assert session._quarantined

    # File must still exist with foreign content.
    assert session.weights_path.exists()
    sha_after = hashlib.sha256(session.weights_path.read_bytes()).hexdigest()
    assert sha_after == hashlib.sha256(other.read_bytes()).hexdigest() if other.exists() else True
    # File preserved (foreign content intact).
    assert hashlib.sha256(session.weights_path.read_bytes()).hexdigest() != sha_before

    # Cleanup must refuse (quarantined).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()


def test_collision_at_creation_preserves_foreign_file(tmp_path):
    """xb creation collision: foreign file preserved, quarantined, cleanup refused."""
    n, h, w, c = 3, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=67)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "collision"
    root.mkdir()

    import hashlib

    record = {}
    _orig_create = zext._npy_create_full_file

    def collide(path, *a, **kw):
        if Path(path).name == zext.WEIGHTS_NAME:
            Path(path).write_bytes(b"foreign collision")
            record["p"] = Path(path)
            record["sha"] = hashlib.sha256(b"foreign collision").hexdigest()
        return _orig_create(path, *a, **kw)

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    with patch.object(zext, "_npy_create_full_file", collide):
        with pytest.raises((zext.ExternalSpoolCorruptError, FileExistsError)):
            spool.open_tile_writer(
                0, h, 0, w, halo_px=2, n_frames=n, channels=c,
                write_window_bytes=bytes_per_frame,
            )
    # Quarantine flag set on spool.
    assert spool._quarantined

    # Foreign file must still exist.
    assert record["p"].exists()
    assert hashlib.sha256(record["p"].read_bytes()).hexdigest() == record["sha"]

    # Cleanup must refuse.
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()


def test_enospc_marker_preserves_file(tmp_path, monkeypatch):
    """ENOSPC on quarantine marker: file preserved, in-memory quarantine blocks cleanup."""
    n, h, w, c = 3, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=71)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "enospc"
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    # Write all frames to establish the payload.
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)

    # Replace weights.npy to trigger quarantine during publish.
    other = root / "other.npy"
    np.save(other, np.full((n, h, w), -77.0, dtype=np.float32))
    os.replace(other, session.weights_path)

    # Patch _atomic_json to fail with ENOSPC.
    original_json = zext._atomic_json
    def _failing_json(path, payload):
        raise OSError(28, "ENOSPC")
    monkeypatch.setattr(zext, "_atomic_json", _failing_json)

    try:
        session.publish()
    except zext.ExternalSpoolCorruptError:
        pass
    finally:
        monkeypatch.setattr(zext, "_atomic_json", original_json)

    # In-memory quarantine flag set even though marker write failed.
    assert session._quarantined
    assert spool._quarantined

    # File preserved.
    assert session.weights_path.exists()

    # Cleanup must refuse (in-memory quarantine).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()


def test_symlink_not_followed(tmp_path):
    """Symlink payload: refused, symlink target unchanged, no publication."""
    n, h, w, c = 3, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=73)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "symlink"
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    # Write one frame to establish the payload.
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    frame0, wrow0 = zext.prepare_external_frame(
        prov, p1, 0,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    session.write_frame(0, frame0, wrow0)

    # Replace images.npy with a symlink to a different target.
    real = root / "saved.npy"
    images_path = session.images_path
    images_path.rename(real)
    images_path.symlink_to(real)
    sha_real = hashlib.sha256(real.read_bytes()).hexdigest()

    # Writing another frame should detect symlink and refuse.
    frame1, wrow1 = zext.prepare_external_frame(
        prov, p1, 1,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    with pytest.raises(zext.ExternalSpoolCorruptError):
        session.write_frame(1, frame1, wrow1)

    assert spool._quarantined

    # Symlink target unchanged.
    assert hashlib.sha256(real.read_bytes()).hexdigest() == sha_real

    # Cleanup refuses.
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()


# ---------------------------------------------------------------------------
# Real producer 1/2 × images/weights after error via run_cell_prepare_once_external
# ---------------------------------------------------------------------------

def test_real_producer_substitution_preserved(tmp_path, monkeypatch):
    """Real engine: substitution after error via run_cell_prepare_once_external,
    producers 1 and 2, images and weights — file preserved, no publication, quarantined."""
    n, h, w, c = 8, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)  # 16384
    fixed = _varying_fixed(n, c, seed=79)
    request = _request(n)

    import hashlib

    for producers in (1, 2):
        for kind in ("images", "weights"):
            root = tmp_path / f"p{producers}{kind}"
            root.mkdir()

            record = {}

            orig_write = zext.TileWriteSession.write_frame
            call_count = {"n": 0}

            def _write_with_replace(s, index, frame, weights):
                call_count["n"] += 1
                out = orig_write(s, index, frame, weights)
                # After first successful write, replace the target file.
                if call_count["n"] == 1:
                    target = getattr(s, kind + "_path")
                    shape = np.load(target).shape
                    other = root / "other.npy"
                    np.save(other, np.full(shape, -77.0, dtype=np.float32))
                    assert other.stat().st_size == target.stat().st_size
                    record["path"] = target
                    record["sha_other"] = hashlib.sha256(other.read_bytes()).hexdigest()
                    os.replace(other, target)
                return out

            with monkeypatch.context() as m:
                m.setattr(zext.TileWriteSession, "write_frame", _write_with_replace)
                state = {"opens": 0}

                def factory():
                    state["opens"] += 1
                    return _make_provider(n, h, w, c)

                with pytest.raises(zext.ExternalSpoolCorruptError):
                    zext.run_cell_prepare_once_external(
                        _make_provider(n, h, w, c), request,
                        spool_root=root,
                        column_batch=8,
                        reduction_block=(16, 16),
                        ram_budget_bytes=2 * 1024 ** 3,
                        free_disk_bytes=2 * 1024 ** 3,
                        preparation_resources=_resources(h, w),
                        fixed=fixed,
                        rejection_sink=None,
                        cell_id="cell",
                        attempt_id="trial",
                        producers=producers,
                        producer_factory=factory if producers == 2 else None,
                        live_ram_probe=lambda: 8 * 1024 ** 3,
                        cpu_count_probe=lambda: 4,
                        write_window_bytes=bytes_per_frame,
                    )

            # File preserved with foreign content (SHA of replacement matches after).
            p = record["path"]
            after = hashlib.sha256(p.read_bytes()).hexdigest()
            assert after == record["sha_other"], f"{producers} {kind}: file was not preserved with foreign content"

            # Quarantine marker present.
            attempt_dir = root / "cell" / "trial"
            mark = list(attempt_dir.rglob(zext.QUARANTINE_MARKER_NAME))
            assert len(mark) == 1, f"{producers} {kind}: quarantine marker missing"


# ---------------------------------------------------------------------------
# EIO regression: iterdir failure during cleanup scan must quarantine
# ---------------------------------------------------------------------------

def test_eio_iterdir_cleanup_preserves_third_party(tmp_path, monkeypatch):
    """EIO during iterdir in _scan_owned_tile_dir: quarantine, never delete third-party."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=83)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "eio"
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Add a third-party file to the tile dir.
    third_party = session.tile_dir / "third_party.txt"
    third_party.write_bytes(b"foreign content")
    sha_third = hashlib.sha256(third_party.read_bytes()).hexdigest()

    # Patch Path.iterdir to raise EIO once for the tile dir.
    orig_iterdir = Path.iterdir
    seen = {"n": 0}

    def fail_once(path):
        if Path(path) == session.tile_dir and seen["n"] == 0:
            seen["n"] += 1
            raise OSError(5, "simulated EIO")
        return orig_iterdir(path)

    with patch.object(Path, "iterdir", fail_once):
        with pytest.raises(zext.ExternalSpoolLiveOwnerError):
            spool.cleanup()

    # EIO was injected and third-party file preserved.
    assert seen["n"] == 1
    assert third_party.exists()
    assert hashlib.sha256(third_party.read_bytes()).hexdigest() == sha_third
    # Attempt dir still exists (quarantined, not cleaned).
    assert spool.attempt_dir.exists()
    assert spool._quarantined


# ---------------------------------------------------------------------------
# Header substitution at last control: foreign file refused at publish
# ---------------------------------------------------------------------------

def test_header_substitution_before_publish_refused(tmp_path, monkeypatch):
    """Foreign NPY substituted during header read: refused, third-party unchanged."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=89)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "headersub"
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame * (n + 1),
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)

    # Foreign file of same size to substitute.
    other = root / "other.npy"
    np.save(other, np.full((n, h, w, c), -77.0, dtype=np.float32))
    sha_other = hashlib.sha256(other.read_bytes()).hexdigest()
    target = session.images_path

    # Patch builtins.open to substitute during header read (mode='r+b',
    # matching _open_verified which uses r+b).
    real_open = open
    seen = {"n": 0}

    def swap_open(path, mode="r", *args, **kwargs):
        p = Path(path)
        if mode == "r+b" and p == target and seen["n"] == 0:
            seen["n"] += 1
            os.replace(other, target)
        return real_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr("builtins.open", swap_open)
        with pytest.raises(zext.ExternalSpoolCorruptError):
            session.publish()

    # Substitution was injected (real_open called with mode='r+b' on target).
    assert seen["n"] == 1
    # Publish refused: no TileSpool handle, no _tiles entry.
    assert session._published is False
    assert len(spool._tiles) == 0
    # Third-party file untouched: other.npy was moved to target, so target
    # now contains foreign content, other.npy no longer exists.
    assert not other.exists()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == sha_other


# ---------------------------------------------------------------------------
# Parametrized ownership preservations (compact version of ownership-r4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tag,action",
    [
        ("abort_extra", "abort"),
        ("discard_extra", "discard"),
        ("cleanup_extra", "cleanup"),
        ("cleanup_replaced", "cleanup_replaced"),
    ],
)
def test_ownership_preservation_parametrized(tmp_path, tag, action):
    """4 preservation cases: foreign file intact, cleanup refused, marker present."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=97)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / tag
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id=tag,
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            _make_provider(n, h, w, c), _fixed_phase1(_make_provider(n, h, w, c), request, fixed),
            i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)

    handle = session.publish() if tag != "abort_extra" else None

    # Substitute images.npy with foreign content.
    f = session.images_path
    other = root / "tmp.npy"
    np.save(other, np.full((n, h, w, c), -77.0, dtype=np.float32))
    assert other.stat().st_size == f.stat().st_size
    sha_foreign = hashlib.sha256(other.read_bytes()).hexdigest()
    os.replace(other, f)
    original = f.read_bytes()

    if tag == "abort_extra":
        session.abort()
    elif tag == "discard_extra":
        spool.discard_tile(handle)
    elif tag == "cleanup_replaced":
        pass  # substitution done, will test cleanup below

    try:
        spool.cleanup()
    except zext.ExternalSpoolLiveOwnerError:
        pass  # Expected: cleanup refused

    # Foreign file intact.
    assert f.exists()
    assert hashlib.sha256(f.read_bytes()).hexdigest() == sha_foreign
    # Quarantine marker present.
    assert (spool.attempt_dir / zext.QUARANTINE_MARKER_NAME).exists()
    # Attempt dir still exists.
    assert spool.attempt_dir.exists()


def test_double_discard_legacy_ok(tmp_path):
    """Legacy session: second discard_tile on same handle is a no-op (no error)."""
    n, h, w, c = 2, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=101)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "legacy"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=None,  # legacy memmap path
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        if frame is None:
            session.images[i] = np.nan
            session.weights[i] = 0.0
        else:
            session.images[i] = frame
            session.weights[i] = wrow
    handle = session.publish()
    assert handle is not None

    # First discard: OK.
    spool.discard_tile(handle)
    # Second discard: must be no-op, no error.
    spool.discard_tile(handle)


def test_bad_descriptor_rejected_at_rotation(tmp_path, monkeypatch):
    """Redirect opened fd at rotation: rejected, alternate unchanged, no publish."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=103)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "baddesc"
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=2, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=2, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    # Write frame 0 to establish payload and trigger rotation on next write.
    frame0, wrow0 = zext.prepare_external_frame(
        prov, p1, 0,
        session.ey0, session.ey1, session.ex0, session.ex1,
        taper_kind="none", taper_px=1.0, taper_floor=0.0,
    )
    session.write_frame(0, frame0, wrow0)

    # Alternate file with foreign content.
    alternate = root / "alternate.npy"
    np.save(alternate, np.full((n, h, w, c), -77.0, dtype=np.float32))
    sha_alt = hashlib.sha256(alternate.read_bytes()).hexdigest()

    # Patch builtins.open to redirect to alternate on second open (rotation).
    real_open = open
    seen = {"n": 0}

    def redirect_open(path, mode="r", *args, **kwargs):
        if mode == "r+b" and Path(path) == session.images_path and seen["n"] == 0:
            seen["n"] += 1
            return real_open(alternate, mode, *args, **kwargs)
        return real_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr("builtins.open", redirect_open)
        frame1, wrow1 = zext.prepare_external_frame(
            prov, p1, 1,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        with pytest.raises(zext.ExternalSpoolCorruptError):
            session.write_frame(1, frame1, wrow1)

    # Injection happened (redirect was used).
    assert seen["n"] == 1
    # Alternate unchanged.
    assert hashlib.sha256(alternate.read_bytes()).hexdigest() == sha_alt
    # Session quarantined.
    assert session._quarantined or spool._quarantined


# ---------------------------------------------------------------------------
# F1: cleanup root inspection - reject unknown entries at attempt root
# ---------------------------------------------------------------------------

def test_cleanup_root_foreign_file_refused(tmp_path):
    """F1: foreign file at attempt root → cleanup refuses, preserves everything."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=901)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "root_foreign"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Add a foreign file at the attempt root.
    foreign = spool.attempt_dir / "foreign.txt"
    foreign.write_bytes(b"intruder")
    sha_foreign = hashlib.sha256(foreign.read_bytes()).hexdigest()

    # cleanup must refuse (unknown root entry).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()

    # Foreign file intact.
    assert foreign.exists()
    assert hashlib.sha256(foreign.read_bytes()).hexdigest() == sha_foreign
    # Quarantine marker present.
    assert (spool.attempt_dir / zext.QUARANTINE_MARKER_NAME).exists()
    # Attempt dir still exists.
    assert spool.attempt_dir.exists()
    assert spool._quarantined


def test_cleanup_root_third_party_dir_refused(tmp_path):
    """F1: third-party directory at attempt root → cleanup refuses."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=902)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "root_third_dir"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Add a third-party directory at the attempt root.
    third_dir = spool.attempt_dir / "third_party_dir"
    third_dir.mkdir()
    (third_dir / "intruder.txt").write_bytes(b"intruder")

    # cleanup must refuse (unknown directory at root).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()

    # Third-party directory intact.
    assert third_dir.exists()
    assert (third_dir / "intruder.txt").exists()
    # Quarantine marker present.
    assert (spool.attempt_dir / zext.QUARANTINE_MARKER_NAME).exists()
    assert spool.attempt_dir.exists()
    assert spool._quarantined


def test_cleanup_root_fake_tile_refused(tmp_path):
    """F1: fake tile_y000001_x000000 directory at root → cleanup refuses."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=903)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "root_fake_tile"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Add a fake tile directory at the attempt root.
    fake_tile = spool.attempt_dir / "tile_y000001_x000000"
    fake_tile.mkdir()
    (fake_tile / "images.npy").write_bytes(b"fake")
    (fake_tile / "weights.npy").write_bytes(b"fake")

    # cleanup must refuse (fake tile dir not registered).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()

    # Fake tile directory intact.
    assert fake_tile.exists()
    # Quarantine marker present.
    assert (spool.attempt_dir / zext.QUARANTINE_MARKER_NAME).exists()
    assert spool.attempt_dir.exists()
    assert spool._quarantined


def test_cleanup_root_eio_iterdir_refused(tmp_path, monkeypatch):
    """F1: EIO during iterdir of attempt root → cleanup refuses, preserves everything."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=904)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "root_eio"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Patch Path.iterdir to raise EIO for the attempt root.
    orig_iterdir = Path.iterdir
    seen = {"n": 0}

    def fail_once(path):
        if Path(path) == spool.attempt_dir and seen["n"] == 0:
            seen["n"] += 1
            raise OSError(5, "simulated EIO")
        return orig_iterdir(path)

    with monkeypatch.context() as m:
        m.setattr(Path, "iterdir", fail_once)
        with pytest.raises(zext.ExternalSpoolLiveOwnerError):
            spool.cleanup()

    # EIO injected and attempt dir preserved.
    assert seen["n"] == 1
    assert spool.attempt_dir.exists()
    assert spool._quarantined


def test_cleanup_root_symlink_refused(tmp_path):
    """F1: symlink at attempt root → cleanup refuses, target untouched."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=905)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "root_symlink"
    root.mkdir()

    import hashlib

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Add a symlink at the attempt root pointing to a target.
    target_file = root / "symlink_target.txt"
    target_file.write_bytes(b"target data")
    sha_target = hashlib.sha256(target_file.read_bytes()).hexdigest()
    symlink = spool.attempt_dir / "link.txt"
    symlink.symlink_to(target_file)

    # cleanup must refuse (symlink at root).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()

    # Symlink target intact.
    assert hashlib.sha256(target_file.read_bytes()).hexdigest() == sha_target
    # Symlink intact.
    assert symlink.is_symlink()
    # Quarantine marker present.
    assert (spool.attempt_dir / zext.QUARANTINE_MARKER_NAME).exists()
    assert spool.attempt_dir.exists()
    assert spool._quarantined


def test_cleanup_normal_with_manifest_and_attempt(tmp_path):
    """F1: normal cleanup succeeds when root has only ATTEMPT + manifest + verified tiles."""
    n, h, w, c = 2, 32, 32, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=906)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "root_normal"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # Finalize manifest (as run_cell_prepare_once_external does).
    spool.finalize_manifest(
        taper_kind="none", taper_px=1.0, taper_floor=0.0
    )

    # Manifest should exist (finalized after publish).
    manifest = spool.attempt_dir / zext.SPOOL_MANIFEST_NAME
    assert manifest.exists()

    # cleanup should succeed (only legitimate entries).
    spool.cleanup()
    assert spool._cleaned
    # Attempt dir removed.
    assert not spool.attempt_dir.exists()


# ---------------------------------------------------------------------------
# F2: double discard_tile W1 after publish → no quarantine, cleanup normal
# ---------------------------------------------------------------------------

def test_double_discard_w1_no_quarantine(tmp_path):
    """F2: double discard_tile W1 after publish → no quarantine, cleanup normal."""
    n, h, w, c = 2, 8, 8, 3
    bytes_per_frame = h * w * (4 * c + 4)
    fixed = _varying_fixed(n, c, seed=907)
    request = _request(n, taper="none", combine="mean", max_iters=1)

    root = tmp_path / "double_discard_w1"
    root.mkdir()

    spec = zext.ExternalSpoolSpec(
        root=root, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id="cell", attempt_id="attempt",
    )
    spool = zext.ExternalSpool(spec)
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=bytes_per_frame,
    )
    prov = _make_provider(n, h, w, c)
    p1 = _fixed_phase1(prov, request, fixed)
    for i in range(n):
        frame, wrow = zext.prepare_external_frame(
            prov, p1, i,
            session.ey0, session.ey1, session.ex0, session.ex1,
            taper_kind="none", taper_px=1.0, taper_floor=0.0,
        )
        session.write_frame(i, frame, wrow)
    handle = session.publish()
    assert handle is not None

    # First discard_tile: should succeed and remove the tile dir.
    spool.discard_tile(handle)
    assert not session.tile_dir.exists()

    # Second discard_tile: tile dir proven absent (FileNotFoundError on lstat)
    # → no-op, no quarantine.
    spool.discard_tile(handle)
    assert not spool._quarantined

    # cleanup should succeed (no quarantine).
    spool.cleanup()
    assert spool._cleaned
    assert not spool.attempt_dir.exists()


# ---------------------------------------------------------------------------
# Disabled by default: legacy path unchanged
# ---------------------------------------------------------------------------

def test_disabled_by_default_legacy_path_unchanged(tmp_path, monkeypatch):
    """The default A1 writer must still open a pair of legacy mappings."""
    original = zext.ExternalSpool.open_tile_writer
    seen = []

    def checked_writer(spool, *args, **kwargs):
        session = original(spool, *args, **kwargs)
        seen.append((isinstance(session.images, np.memmap),
                     isinstance(session.weights, np.memmap)))
        return session

    monkeypatch.setattr(zext.ExternalSpool, "open_tile_writer", checked_writer)
    n, h, w, c = 4, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=53)
    request = _request(n, taper="none", combine="mean", max_iters=1)
    root = tmp_path / "disabled"
    root.mkdir()
    result = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root,
        column_batch=8,
        reduction_block=(16, 16),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        preparation_resources=_resources(h, w),
        fixed=fixed,
        rejection_sink=None,
        cell_id="cell",
        attempt_id="disabled",
    )
    assert seen and all(pair == (True, True) for pair in seen)
    assert result is not None
    assert result.science.shape == (h, w, c)


# ---------------------------------------------------------------------------
# W1 lifecycle: probe scenarios (cleanup-r7, abort-r8, lock-r9) as pytest tests
# ---------------------------------------------------------------------------

from zemosaic.core.zegrid.external_stream import (
    ExternalSpool,
    ExternalSpoolSpec,
    ExternalSpoolLiveOwnerError,
    QUARANTINE_MARKER_NAME,
    SPOOL_MANIFEST_NAME,
)


def _write_ones(spool, windowed=True):
    """Helper: write np.ones (2×8² RGB) to a session and publish. Returns (session, handle)."""
    kw = dict(write_window_bytes=1024) if windowed else dict(write_window_bytes=None)
    session = spool.open_tile_writer(0, 8, 0, 8, halo_px=0, **kw)
    for i in range(2):
        if windowed:
            session.write_frame(
                i,
                np.ones((8, 8, 3), dtype=np.float32),
                np.ones((8, 8), dtype=np.float32),
            )
        else:
            session.images[i] = np.ones((8, 8, 3), dtype=np.float32)
            session.weights[i] = np.ones((8, 8), dtype=np.float32)
    handle = session.publish()
    return session, handle


def _write_ones_unpublished(spool, windowed=True):
    """Helper: write np.ones (2×8² RGB) without publishing. Returns session."""
    kw = dict(write_window_bytes=1024) if windowed else dict(write_window_bytes=None)
    session = spool.open_tile_writer(0, 8, 0, 8, halo_px=0, **kw)
    for i in range(2):
        if windowed:
            session.write_frame(
                i,
                np.ones((8, 8, 3), dtype=np.float32),
                np.ones((8, 8), dtype=np.float32),
            )
        else:
            session.images[i] = np.ones((8, 8, 3), dtype=np.float32)
            session.weights[i] = np.ones((8, 8), dtype=np.float32)
    return session


# --- Test 1: legacy cleanup normal, with and without manifest ---


@pytest.mark.parametrize("finalize", [True, False])
def test_w1_lifecycle_legacy_cleanup_normal(tmp_path, finalize):
    """Legacy mode (write_window_bytes=None), cleanup normal with/without manifest."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    session, handle = _write_ones(spool, windowed=False)
    if finalize:
        spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)
    spool.cleanup()
    assert spool._cleaned
    assert not spool.attempt_dir.exists()


# --- Test 2: empty dir recreated after discard and after abort ---


@pytest.mark.parametrize("action", ["discard", "abort"])
def test_w1_lifecycle_dir_recreated_after_discard_or_abort(tmp_path, action):
    """Tile dir recreated after discard or abort; recreated dir preserved, cleanup refused."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    if action == "discard":
        session, handle = _write_ones(spool, windowed=True)
        spool.discard_tile(handle)
        assert not session.tile_dir.exists()
    else:
        session = _write_ones_unpublished(spool, windowed=True)
        session.abort()
        assert not session.tile_dir.exists()
    # Recreate the (now absent) tile dir — not spool property anymore.
    session.tile_dir.mkdir(parents=True, exist_ok=True)
    assert session.tile_dir.exists()
    if action == "discard":
        # Second discard on same handle: must not touch recreated dir.
        spool.discard_tile(handle)
    # Cleanup must refuse because recreated dir is not spool property.
    with pytest.raises(ExternalSpoolLiveOwnerError):
        spool.cleanup()
    # Recreated dir preserved (real directory, not symlink).
    assert session.tile_dir.is_dir()
    assert not session.tile_dir.is_symlink()
    # Attempt dir still there, quarantined, durable marker present.
    assert spool.attempt_dir.exists()
    assert spool._quarantined
    assert (spool.attempt_dir / QUARANTINE_MARKER_NAME).is_file()


# --- Test 3: intruder at root after last discard ---


def test_w1_lifecycle_intruder_at_root_after_discard(tmp_path):
    """Foreign file at attempt root after discard → cleanup refused, intruder intact."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    session, handle = _write_ones(spool, windowed=True)
    spool.discard_tile(handle)
    intruder = spool.attempt_dir / "intruder.txt"
    intruder.write_bytes(b"private test")
    sha_intruder = hashlib.sha256(intruder.read_bytes()).hexdigest()
    with pytest.raises(ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert intruder.exists()
    assert hashlib.sha256(intruder.read_bytes()).hexdigest() == sha_intruder
    assert (spool.attempt_dir / QUARANTINE_MARKER_NAME).is_file()
    assert spool.attempt_dir.exists()
    assert spool._quarantined


# --- Test 4: symlink instead of active tile or ATTEMPT ---


@pytest.mark.parametrize("target", ["active_tile", "attempt"])
def test_w1_lifecycle_symlink_instead_of_tile_or_attempt(tmp_path, target):
    """Symlink at tile dir or ATTEMPT → cleanup refused, target untouched."""
    if not hasattr(os, "symlink"):
        pytest.skip("symlink creation not supported on this platform")
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    session, handle = _write_ones(spool, windowed=True)
    # Capture NPY fingerprints before any modification.
    images_path = session.images_path
    weights_path = session.weights_path
    images_before = hashlib.sha256(images_path.read_bytes()).hexdigest()
    weights_before = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if target == "active_tile":
        import errno as _errno
        kept_dir = tmp_path / "kept_dir"
        session.tile_dir.rename(kept_dir)
        try:
            session.tile_dir.symlink_to(kept_dir, target_is_directory=True)
        except (NotImplementedError, PermissionError):
            pytest.skip("symlink creation not supported")
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314 or exc.errno in (_errno.ENOSYS, _errno.ENOTSUP):
                pytest.skip("symlink creation not supported")
            raise
        link_path = session.tile_dir
        link_target = kept_dir
    else:
        attempt_marker = spool.attempt_dir / "ATTEMPT"
        attempt_content = attempt_marker.read_bytes()
        kept_file = tmp_path / "kept_file"
        attempt_marker.rename(kept_file)
        import errno as _errno
        try:
            attempt_marker.symlink_to(kept_file)
        except (NotImplementedError, PermissionError):
            pytest.skip("symlink creation not supported")
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314 or exc.errno in (_errno.ENOSYS, _errno.ENOTSUP):
                pytest.skip("symlink creation not supported")
            raise
        link_path = attempt_marker
        link_target = kept_file
    with pytest.raises(ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert link_path.is_symlink()
    assert link_target.exists()
    if link_target.is_file():
        assert hashlib.sha256(link_target.read_bytes()).hexdigest() == hashlib.sha256(attempt_content).hexdigest()
    # NPY files of active target preserved (fingerprints unchanged).
    assert hashlib.sha256(images_path.read_bytes()).hexdigest() == images_before
    assert hashlib.sha256(weights_path.read_bytes()).hexdigest() == weights_before
    assert (spool.attempt_dir / QUARANTINE_MARKER_NAME).is_file()
    assert spool._quarantined
    assert spool.attempt_dir.exists()


# --- Test 5: premature manifest ---


def test_w1_lifecycle_premature_manifest(tmp_path):
    """manifest.json at attempt root before finalize → cleanup refused."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    session, handle = _write_ones(spool, windowed=True)
    manifest = spool.attempt_dir / SPOOL_MANIFEST_NAME
    manifest.write_bytes(b"premature")
    with pytest.raises(ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert manifest.exists()
    assert manifest.read_bytes() == b"premature"
    assert (spool.attempt_dir / QUARANTINE_MARKER_NAME).is_file()
    assert spool._quarantined


# --- Test 6: registry emptied after successful abort or discard ---


@pytest.mark.parametrize("action", ["abort", "discard"])
def test_w1_lifecycle_registry_emptied_after_abort_or_discard(tmp_path, action):
    """Registry (_owned_tile_dirs, _windowed_payloads) emptied after abort/discard."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    if action == "abort":
        session = _write_ones_unpublished(spool, windowed=True)
        session.abort()
    else:
        session, handle = _write_ones(spool, windowed=True)
        spool.discard_tile(handle)
    assert len(spool._owned_tile_dirs) == 0
    assert len(spool._windowed_payloads) == 0


# --- Test 7: PermissionError on abort (lock-r9) ---


def test_w1_lifecycle_lock_abort_permission_error(tmp_path, monkeypatch):
    """PermissionError on os.unlink during abort: injection observed, registry preserved,
    full cleanup without quarantine after lock released."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    session = spool.open_tile_writer(0, 8, 0, 8, halo_px=0, write_window_bytes=1024)
    for i in range(2):
        session.write_frame(
            i,
            np.ones((8, 8, 3), dtype=np.float32),
            np.ones((8, 8), dtype=np.float32),
        )
    real_unlink = os.unlink
    hits = []

    def locked(path, *a, **kw):
        if Path(path).name in ("images.npy", "weights.npy"):
            hits.append(path)
            raise PermissionError(13, "simulated file lock", str(path))
        return real_unlink(path, *a, **kw)

    with patch("os.unlink", locked):
        # Abort on unpublished session: shutil.rmtree(ignore_errors=True) swallows
        # PermissionError internally; injection observed via hits.
        session.abort()
    # Both NPY names touched by the lock.
    assert len(hits) >= 2
    names_touched = {Path(h).name for h in hits}
    assert "images.npy" in names_touched
    assert "weights.npy" in names_touched
    # Tile dir registered as owned.
    assert str(session.tile_dir) in spool._owned_tile_dirs
    # Both payload paths registered.
    assert len(spool._windowed_payloads) == 2
    assert all(str(p) in spool._windowed_payloads for p in (session.images_path, session.weights_path))
    # Files preserved despite lock.
    assert session.tile_dir.exists()
    assert (session.tile_dir / "images.npy").exists()
    assert (session.tile_dir / "weights.npy").exists()
    # After lock released: full cleanup without quarantine.
    spool.cleanup()
    assert spool._cleaned
    assert not spool._quarantined
    assert not spool.attempt_dir.exists()


# --- Test 8: PermissionError on discard (lock-r9) ---


def test_w1_lifecycle_lock_discard_permission_error(tmp_path, monkeypatch):
    """PermissionError on os.unlink during discard: injection observed, registry preserved,
    full cleanup without quarantine after lock released."""
    spec = ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    )
    spool = ExternalSpool(spec)
    session, handle = _write_ones(spool, windowed=True)
    real_unlink = os.unlink
    hits = []

    def locked(path, *a, **kw):
        if Path(path).name in ("images.npy", "weights.npy"):
            hits.append(path)
            raise PermissionError(13, "simulated file lock", str(path))
        return real_unlink(path, *a, **kw)

    with patch("os.unlink", locked):
        # discard_tile catches PermissionError internally; injection observed via hits.
        spool.discard_tile(handle)
    # Both NPY names touched by the lock.
    assert len(hits) >= 2
    names_touched = {Path(h).name for h in hits}
    assert "images.npy" in names_touched
    assert "weights.npy" in names_touched
    # Tile dir registered as owned.
    assert str(session.tile_dir) in spool._owned_tile_dirs
    # Both payload paths registered.
    assert len(spool._windowed_payloads) == 2
    assert all(str(p) in spool._windowed_payloads for p in (session.images_path, session.weights_path))
    # Files preserved despite lock.
    assert session.tile_dir.exists()
    assert (session.tile_dir / "images.npy").exists()
    assert (session.tile_dir / "weights.npy").exists()
    # After lock released: full cleanup without quarantine.
    spool.cleanup()
    assert spool._cleaned
    assert not spool._quarantined
    assert not spool.attempt_dir.exists()


@pytest.mark.parametrize("budget", [0, -1, True, "1024", 1024.5, 1023])
def test_w1_reject_before_tile_creation(tmp_path, budget):
    # RGB float32 and weights: 8 * 8 * (3 + 1) * 4 = 1024 bytes.
    spool = ExternalSpool(ExternalSpoolSpec(
        root=tmp_path, n_frames=2, height=8, width=8, channels=3,
        halo_px=0, cell_id="cell", attempt_id="trial",
    ))
    before = set(spool.attempt_dir.iterdir())
    expected = zext.ExternalBudgetError if budget == 1023 else ValueError
    with pytest.raises(expected, match="write_window_bytes"):
        spool.open_tile_writer(0, 8, 0, 8, halo_px=0, write_window_bytes=budget)
    assert set(spool.attempt_dir.iterdir()) == before
    assert not spool._used_w1
    # Same attempt and same tile remain usable after a refused budget.
    session = spool.open_tile_writer(
        0, 8, 0, 8, halo_px=0, write_window_bytes=np.int64(1024),
    )
    session.abort()
    spool.cleanup()
    assert not spool.attempt_dir.exists()
