"""PERF-F1 (ZM-PERF-F1-WCS-20261220): private source WCS reuse per window.

Covers :func:`_window_source_bounds` and :func:`_prepare_cell_source_window`
in ``src/zemosaic/zemosaic_zegrid_mode.py``:

* one private source WCS constructed per call (from ``frame_desc.wcs()``),
  reused for both the sample projection and ``slice_wcs`` -- no second WCS
  construction on the successful section path;
* bit parity (RGB + mask) vs the fresh-WCS whole-cell reference for plain TAN
  and nonzero-SIP WCS, with a nonzero crop origin;
* repeated windows are independent, byte-identical, and share no WCS object;
* whole-cell (~531x534) window parity;
* degraded full-decode fallback counters and behaviour: forced section-decode
  failure, unprojectable window bounds, source-WCS construction failure retry.

Only the windowed source path is exercised; patch WCS, cached path,
decoding/reprojection, providers, RAM policy and data are untouched.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
from astropy.io import fits
from astropy.wcs import Sip
from astropy.wcs import WCS

from zemosaic.core.zegrid.geometry import FrameDescriptor, FrameId, SourceBounds
from zemosaic.zemosaic_zegrid_mode import (
    _decode_frame_section_hwc,
    _new_source_window_stats,
    _prepare_cell_source_frame,
    _prepare_cell_source_window,
    _window_source_bounds,
)

PATCH_HW = (80, 100)  # (height, width) of the patch / target output grid


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_patch_header() -> str:
    patch_wcs = WCS(naxis=2)
    patch_wcs.wcs.crpix = [40.5, 30.5]
    patch_wcs.wcs.cdelt = [-0.0005, 0.0005]
    patch_wcs.wcs.crval = [10.0, 20.0]
    patch_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    patch_wcs.pixel_shape = PATCH_HW
    return patch_wcs.to_header(relax=True).tostring()


def _make_source_wcs(cx, cy, ra0, dec0, cd=-0.001, sip=False):
    wc = WCS(naxis=2)
    wc.wcs.crpix = [cx, cy]
    wc.wcs.cdelt = [cd, -cd]
    wc.wcs.crval = [ra0, dec0]
    wc.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    if sip:
        a = np.zeros((3, 3)); b = np.zeros((3, 3))
        a[2, 0] = 1e-5; b[0, 2] = -1e-5
        ap = np.zeros((3, 3)); bp = np.zeros((3, 3))
        wc.sip = Sip(a, b, ap, bp, np.array([cx, cy]))
    return wc


def _write_fits(path, shape_hw):
    h, wdt = shape_hw
    data = ((np.arange(h * wdt, dtype=np.float64).reshape(h, wdt) * 37 + 11)
            % 200).astype(np.float32)
    fits.PrimaryHDU(data).writeto(path, overwrite=True)


class _CountingFrame:
    """Duck-typed frame stand-in mirroring the fields
    ``_prepare_cell_source_window`` touches (``source_path``, ``shape_hw``,
    ``wcs()``).

    Every ``wcs()`` call returns a fresh private WCS and is counted, so tests
    assert the one-WCS-per-call contract without mocking a frozen dataclass.
    """

    def __init__(self, source_path, shape_hw, wcs_header):
        self.source_path = source_path
        self.shape_hw = tuple(shape_hw)
        self.wcs_header = wcs_header
        self.wcs_calls = 0
        self.wcs_objects = []

    def wcs(self) -> WCS:
        self.wcs_calls += 1
        wcs_obj = WCS(self.wcs_header)
        self.wcs_objects.append(wcs_obj)
        return wcs_obj


def _make_frame(tmp_path, shape_hw, wcs, tag="f"):
    path = tmp_path / f"{tag}.fits"
    _write_fits(path, shape_hw)
    return _CountingFrame(str(path), shape_hw,
                          wcs.to_header(relax=True).tostring())


def _expected_reference(frame, cell, patch_header):
    """Fresh-WCS whole-cell reference: the historical cache math, no window."""
    return _prepare_cell_source_frame(frame, cell, patch_header, PATCH_HW)


def _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window):
    """Windowed output vs the whole-cell reference sliced in patch coords."""
    y0, y1, x0, x1 = (int(v) for v in window)
    exp_rgb = ref_rgb[y0:y1, x0:x1]
    exp_geom = ref_geom[y0:y1, x0:x1]
    assert rgb.shape == exp_rgb.shape
    assert geom.shape == exp_geom.shape
    # Strict bit parity: NaN vs NaN compares equal under array_equal.
    assert np.array_equal(rgb, exp_rgb)
    assert np.array_equal(geom, exp_geom)


# ---------------------------------------------------------------------------
# Success path: one private WCS per call, exact counters, bit parity
# ---------------------------------------------------------------------------

def test_perf_f1_wcs_built_once_per_successful_window(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = _make_frame(tmp_path, (120, 160), source_wcs)
    cell = SourceBounds(17, 13, 110, 90)  # nonzero crop origin
    window = (20, 50, 25, 65)  # y0, y1, x0, x1 inside the cell

    stats = _new_source_window_stats()
    rgb, geom = _prepare_cell_source_window(
        frame, cell, patch_header, PATCH_HW, window, stats=stats)

    # One private source WCS per call: projection + slice_wcs reuse it.
    assert frame.wcs_calls == 1
    assert isinstance(frame.wcs_objects[-1], WCS)
    assert stats["window_prepares"] == 1
    assert stats["full_decode_fallbacks"] == 0
    assert stats["bounds_expand_fallbacks"] == 0
    assert stats["decodes"] == 0
    assert stats["reprojected_pixels"] == (50 - 20) * (65 - 25)
    assert stats["source_pixels_decoded"] > 0
    assert stats["source_bytes_decoded"] > 0

    ref_rgb, ref_geom = _expected_reference(frame, cell, patch_header)
    _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window)


def test_perf_f1_tan_parity_vs_fresh_wcs_reference(tmp_path):
    """Real FrameDescriptor + real FITS: plain TAN, bit parity end to end."""
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = FrameDescriptor(
        frame_id=FrameId("f-tan"), source_path=str(tmp_path / "tan.fits"),
        shape_hw=(120, 160),
        wcs_header=source_wcs.to_header(relax=True).tostring(),
    )
    _write_fits(frame.source_path, (120, 160))
    cell = SourceBounds(17, 13, 110, 90)
    window = (20, 50, 25, 65)

    stats = _new_source_window_stats()
    rgb, geom = _prepare_cell_source_window(
        frame, cell, patch_header, PATCH_HW, window, stats=stats)

    ref_rgb, ref_geom = _prepare_cell_source_frame(
        frame, cell, patch_header, PATCH_HW)
    _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window)
    assert stats["full_decode_fallbacks"] == 0
    assert stats["window_prepares"] == 1


def test_perf_f1_sip_nonzero_origin_parity(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0, sip=True)
    frame = _make_frame(tmp_path, (120, 160), source_wcs, tag="sip")
    cell = SourceBounds(17, 13, 110, 90)  # nonzero crop origin
    window = (22, 48, 30, 70)

    stats = _new_source_window_stats()
    rgb, geom = _prepare_cell_source_window(
        frame, cell, patch_header, PATCH_HW, window, stats=stats)

    assert frame.wcs_calls == 1
    assert stats["full_decode_fallbacks"] == 0
    assert stats["window_prepares"] == 1

    ref_rgb, ref_geom = _expected_reference(frame, cell, patch_header)
    _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window)


# ---------------------------------------------------------------------------
# Repeated windows: independence, identical output, no WCS sharing
# ---------------------------------------------------------------------------

def test_perf_f1_repeated_windows_independent_no_sharing(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = _make_frame(tmp_path, (120, 160), source_wcs, tag="rep")
    cell = SourceBounds(17, 13, 110, 90)
    window_a = (20, 50, 25, 65)
    window_b = (30, 55, 35, 75)

    outs = {}
    for tag, window in (("a", window_a), ("b", window_b), ("a2", window_a)):
        stats = _new_source_window_stats()
        rgb, geom = _prepare_cell_source_window(
            frame, cell, patch_header, PATCH_HW, window, stats=stats)
        # One private WCS per call, never shared across calls/threads.
        assert frame.wcs_calls == len(outs) + 1
        assert stats["window_prepares"] == 1
        assert stats["full_decode_fallbacks"] == 0
        outs[tag] = (np.ascontiguousarray(rgb), np.ascontiguousarray(geom))

    # Repeating a window is byte-identical; different windows are independent.
    assert np.array_equal(outs["a"][0], outs["a2"][0])
    assert np.array_equal(outs["a"][1], outs["a2"][1])
    assert not np.array_equal(outs["a"][0], outs["b"][0])

    # Each call built a fresh WCS object: nothing is shared or cached.
    assert len(frame.wcs_objects) == frame.wcs_calls == 3
    assert frame.wcs_objects[0] is not frame.wcs_objects[1]
    assert frame.wcs_objects[1] is not frame.wcs_objects[2]


# ---------------------------------------------------------------------------
# Whole cell (~531x534) window parity
# ---------------------------------------------------------------------------

def test_perf_f1_whole_cell_531x534_parity(tmp_path):
    patch_hw = (531, 534)
    source_wcs = _make_source_wcs(267.5, 266.0, 10.0, 20.0)
    patch_header = _make_source_wcs(
        267.5, 266.0, 10.0, 20.0, cd=-0.00095
    ).to_header(relax=True).tostring()
    frame = _make_frame(tmp_path, (531, 534), source_wcs, tag="big")
    cell = SourceBounds(0, 0, 534, 531)  # whole cell
    window = (0, patch_hw[0], 0, patch_hw[1])  # whole patch from the whole cell

    stats = _new_source_window_stats()
    rgb, geom = _prepare_cell_source_window(
        frame, cell, patch_header, patch_hw, window, stats=stats)

    assert frame.wcs_calls == 1
    assert stats["window_prepares"] == 1
    assert stats["full_decode_fallbacks"] == 0
    assert stats["reprojected_pixels"] == patch_hw[0] * patch_hw[1]

    ref_rgb, ref_geom = _prepare_cell_source_frame(
        frame, cell, patch_header, patch_hw)
    assert rgb.shape == ref_rgb.shape == (patch_hw[0], patch_hw[1], 3)
    assert geom.shape == ref_geom.shape == patch_hw
    assert geom.all()
    assert np.array_equal(rgb, ref_rgb)
    assert np.array_equal(geom, ref_geom)


# ---------------------------------------------------------------------------
# Degraded full-decode fallback: counters and behaviour
# ---------------------------------------------------------------------------

def test_perf_f1_forced_decode_fallback_counts_and_parity(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = _make_frame(tmp_path, (120, 160), source_wcs, tag="fb")
    cell = SourceBounds(17, 13, 110, 90)
    window = (20, 50, 25, 65)

    with mock.patch(
        "zemosaic.zemosaic_zegrid_mode._decode_frame_section_hwc",
        return_value=None,
    ):
        stats = _new_source_window_stats()
        rgb, geom = _prepare_cell_source_window(
            frame, cell, patch_header, PATCH_HW, window, stats=stats)

    # Section decode forced to fail: degrades to the historical whole-frame
    # decode, counted once, with the fresh WCS of the degraded path.
    assert frame.wcs_calls == 2
    assert stats["window_prepares"] == 1
    assert stats["full_decode_fallbacks"] == 1
    assert stats["bounds_expand_fallbacks"] == 0
    assert stats["decodes"] == 1
    assert stats["source_pixels_decoded"] == (
        (cell.x1 - cell.x0) * (cell.y1 - cell.y0))
    assert stats["source_bytes_decoded"] == 120 * 160 * 3 * 4

    ref_rgb, ref_geom = _prepare_cell_source_frame(
        frame, cell, patch_header, PATCH_HW)
    _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window)


def test_perf_f1_unprojectable_bounds_degrade_counts(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = _make_frame(tmp_path, (120, 160), source_wcs, tag="un")
    cell = SourceBounds(17, 13, 110, 90)
    window = (20, 50, 25, 65)

    def boom(*args, **kwargs):
        raise RuntimeError("source WCS has no valid projection")

    with mock.patch(
        "zemosaic.zemosaic_zegrid_mode.pixel_to_pixel", side_effect=boom,
    ):
        stats = _new_source_window_stats()
        rgb, geom = _prepare_cell_source_window(
            frame, cell, patch_header, PATCH_HW, window, stats=stats)

    # Unprojectable window: the bounds construction fails inside the try, the
    # caller degrades and retries with its own fresh WCS.
    assert frame.wcs_calls == 2
    assert stats["window_prepares"] == 1
    assert stats["full_decode_fallbacks"] == 1
    assert stats["bounds_expand_fallbacks"] == 0
    assert stats["decodes"] == 1

    ref_rgb, ref_geom = _prepare_cell_source_frame(
        frame, cell, patch_header, PATCH_HW)
    _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window)


def test_perf_f1_wcs_construction_failure_retry(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = _make_frame(tmp_path, (120, 160), source_wcs, tag="cf")
    cell = SourceBounds(17, 13, 110, 90)
    window = (20, 50, 25, 65)

    call_state = {"n": 0}
    real_wcs = frame.wcs

    def flaky(_self=None):
        # Assigned as a plain instance attribute: no descriptor binding.
        call_state["n"] += 1
        if call_state["n"] == 1:
            raise RuntimeError("source WCS construction failed")
        return real_wcs()

    frame.wcs = flaky  # instance override on the duck-typed stand-in
    try:
        stats = _new_source_window_stats()
        rgb, geom = _prepare_cell_source_window(
            frame, cell, patch_header, PATCH_HW, window, stats=stats)
    finally:
        frame.wcs = real_wcs

    # Construction failure retried in the degraded path with a fresh WCS.
    assert call_state["n"] == 2
    assert stats["window_prepares"] == 1
    assert stats["full_decode_fallbacks"] == 1
    assert stats["bounds_expand_fallbacks"] == 0

    ref_rgb, ref_geom = _prepare_cell_source_frame(
        frame, cell, patch_header, PATCH_HW)
    _assert_window_parity(rgb, geom, ref_rgb, ref_geom, window)


# ---------------------------------------------------------------------------
# _window_source_bounds return contract
# ---------------------------------------------------------------------------

def test_perf_f1_window_source_bounds_return_contract(tmp_path):
    patch_header = _make_patch_header()
    source_wcs = _make_source_wcs(80.5, 60.5, 10.0, 20.0)
    frame = _make_frame(tmp_path, (120, 160), source_wcs, tag="cn")
    cell = SourceBounds(17, 13, 110, 90)
    window = (20, 50, 25, 65)
    patch_wcs = WCS(patch_header)

    bounds, uncovered, source = _window_source_bounds(
        frame, cell, patch_wcs, window)

    assert frame.wcs_calls == 1
    assert source is frame.wcs_objects[-1]
    assert isinstance(bounds, SourceBounds)
    assert uncovered is False
    assert isinstance(source, WCS)
    # Bounds are clipped to the cell's planned read rect.
    assert bounds.x0 >= cell.x0 and bounds.x1 <= cell.x1
    assert bounds.y0 >= cell.y0 and bounds.y1 <= cell.y1

    # Empty / unavailable window -> (None, False, None): nothing shared.
    assert _window_source_bounds(frame, cell, patch_wcs, (0, 0, 0, 0)) == (
        None, False, None)
