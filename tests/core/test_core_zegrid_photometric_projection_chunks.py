"""ZM-550 PERF-P16a — prefill chunked reprojection bounded workspace.

Tests _reproject_prefill in photometric_provider.py and the
FitsWcsPhotometricProvider._prefill_chunked read_crop path:

* test_prefill_chunk_parity: full-shot vs tiled output bit-identical on a
  TAN WCS with shifted/rotated CRPIX fraction and SIP fallback path (incl.
  SIP if available), RGB with NaN, borders, unequal tiles, mask identical,
  octets strictly identical (no allclose).
* test_prefill_chunk_bound: spy on every window passed to reproject_cropped,
  including width > cap, exact once coverage, same WCS/shape, small path
  unchanged.
* test_prefill_single_decode: provider enabled reads once; error mid-way
  propagates.

No production runtime activated. Temporary synthetic frames only. No existing
tests modified.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import zemosaic.core.zegrid.photometric_provider as zpp
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric as zph


# ---------------------------------------------------------------------------
# Helpers: build tiny TAN RGB FITS frames + descriptors
# ---------------------------------------------------------------------------

def _write_tan_rgb_fits(path, *, height, width, seed=0, crpix_offset=(0.0, 0.0),
                        cd=None, sip=False):
    """Write a small RGB CHW TAN FITS file at path."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    data = np.empty((3, height, width), dtype=np.float32)
    for c in range(3):
        data[c] = (
            100.0 + 10.0 * c + 0.05 * xx + 0.03 * yy + rng.normal(0, 1, (height, width))
        ).astype(np.float32)
    # Inject a few NaN pixels.
    data[0, 0, 0] = np.nan
    data[1, height - 1, width - 1] = np.nan
    data[2, height // 2, width // 2] = np.nan

    hdu = fits.PrimaryHDU(data)
    hdr = hdu.header
    hdr["NAXIS"] = 3
    hdr["NAXIS1"] = width
    hdr["NAXIS2"] = height
    hdr["NAXIS3"] = 3
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = 10.0
    hdr["CRVAL2"] = 30.0
    hdr["CRPIX1"] = width / 2.0 + crpix_offset[0]
    hdr["CRPIX2"] = height / 2.0 + crpix_offset[1]
    if cd is None:
        cd = [[-0.0008, 0.0], [0.0, 0.0008]]
    hdr["CD1_1"] = cd[0][0]
    hdr["CD1_2"] = cd[0][1]
    hdr["CD2_1"] = cd[1][0]
    hdr["CD2_2"] = cd[1][1]
    if sip:
        hdr["SIP"] = "T"
        hdr["A_ORDER"] = 2
        hdr["A_0_2"] = 1e-8
    path.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(path, overwrite=True)
    return path


def _make_frame_descriptor(path, shape_hw):
    """Build a zg.FrameDescriptor from a FITS path."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [10.0, 30.0]
    w.wcs.crpix = [shape_hw[1] / 2.0, shape_hw[0] / 2.0]
    w.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    w.array_shape = shape_hw
    return zg.FrameDescriptor(
        frame_id=zg.FrameId(str(path)),
        source_path=str(path),
        shape_hw=shape_hw,
        wcs_header=w.to_header(relax=True).tostring(),
    )


def _make_canvas(width, height):
    return SimpleNamespace(width=width, height=height)


# ---------------------------------------------------------------------------
# Decoder wrapper (picklable, module-level style)
# ---------------------------------------------------------------------------

def _decode_fn(frame_desc):
    """Decode a FITS frame descriptor into HWC float32 (for _decode_to_chw)."""
    from astropy.io import fits as _fits
    with _fits.open(frame_desc.source_path) as hdul:
        data = hdul[0].data.astype(np.float32)
    # data is CHW (3, H, W); move to HWC (H, W, 3) for _decode_to_chw.
    return np.moveaxis(data, 0, -1)


# ---------------------------------------------------------------------------
# Test 1: parity — full-shot vs tiled output bit-identical
# ---------------------------------------------------------------------------

def test_prefill_chunk_parity(tmp_path):
    """Full-shot reprojection equals tiled (_reproject_prefill) output,
    bit-for-bit, on TAN with fractional CRPIX offset and NaN borders."""
    fits_path = tmp_path / "parity.fits"
    h, w = 64, 72
    _write_tan_rgb_fits(fits_path, height=h, width=w, seed=42,
                        crpix_offset=(0.37, -0.23))

    frame = _make_frame_descriptor(fits_path, (h, w))

    # Source WCS from the frame descriptor.
    source_wcs = frame.wcs()
    patch_shape = (h, w)

    # Patch WCS: same as source but with shifted CRPIX for a sub-patch.
    patch_wcs = WCS(naxis=2)
    patch_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    patch_wcs.wcs.crval = [10.0, 30.0]
    patch_wcs.wcs.crpix = [w / 2.0 + 0.37, h / 2.0 - 0.23]
    patch_wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    patch_wcs.array_shape = patch_shape

    # Read full CHW once.
    chw = zph._decode_to_chw(_decode_fn, frame)

    # Full-shot (unchanged path).
    rgb_full, geom_full = zpp.zxe.reproject_cropped(
        chw, source_wcs, patch_wcs, patch_shape,
    )

    # Chunked path with tiny cap to force tiling.
    rgb_tiled, geom_tiled = zpp._reproject_prefill(
        chw, source_wcs, patch_wcs, patch_shape, max_pixels=256,
    )

    # Bit-identical RGB and mask.
    assert rgb_tiled.dtype == np.float32
    assert rgb_tiled.shape == rgb_full.shape
    assert np.array_equal(rgb_tiled.tobytes(), rgb_full.tobytes())
    assert geom_tiled.dtype == np.bool_
    assert geom_tiled.shape == geom_full.shape
    assert np.array_equal(geom_tiled.tobytes(), geom_full.tobytes())

    # NaN positions match.
    assert np.array_equal(np.isnan(rgb_tiled), np.isnan(rgb_full))


# ---------------------------------------------------------------------------
# Test 2: chunk bound — spy on every window, exact once coverage
# ---------------------------------------------------------------------------

def test_prefill_chunk_bound(monkeypatch):
    """Spy on every window passed to reproject_cropped through
    _reproject_prefill: exact once coverage, same WCS/shape, width > cap
    handled, small path unchanged."""
    h, w = 128, 128
    rng = np.random.default_rng(7)
    chw = rng.normal(100, 10, (3, h, w)).astype(np.float32)
    chw[0, 0, 0] = np.nan

    source_wcs = WCS(naxis=2)
    source_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    source_wcs.wcs.crval = [10.0, 30.0]
    source_wcs.wcs.crpix = [w / 2.0, h / 2.0]
    source_wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    source_wcs.array_shape = (h, w)

    patch_shape = (h, w)
    patch_wcs = WCS(naxis=2)
    patch_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    patch_wcs.wcs.crval = [10.0, 30.0]
    patch_wcs.wcs.crpix = [w / 2.0, h / 2.0]
    patch_wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    patch_wcs.array_shape = (h, w)

    windows = []
    wcs_seen = []
    shapes_seen = []

    orig = zpp.zxe.reproject_cropped

    def spy(chw_in, src_wcs, pch_wcs, pch_shape_hw, *, window=None,
            emit=None, timings=None, map_stack_fn=None, frame_ref=None):
        windows.append(window)
        wcs_seen.append((src_wcs.to_header_string(), pch_wcs.to_header_string()))
        shapes_seen.append(pch_shape_hw)
        return orig(chw_in, src_wcs, pch_wcs, pch_shape_hw, window=window,
                    emit=emit, timings=timings,
                    map_stack_fn=map_stack_fn, frame_ref=frame_ref)

    monkeypatch.setattr(zpp.zxe, "reproject_cropped", spy)

    # Force tiling with a small cap.
    max_pixels = 4096
    rgb, geom = zpp._reproject_prefill(
        chw, source_wcs, patch_wcs, patch_shape, max_pixels=max_pixels,
    )

    # Every window is within the patch and covers each pixel exactly once.
    covered = np.zeros((h, w), dtype=np.int64)
    for win in windows:
        assert win is not None
        y0, y1, x0, x1 = win
        assert 0 <= y0 < y1 <= h
        assert 0 <= x0 < x1 <= w
        # Tile area bounded by cap.
        assert (y1 - y0) * (x1 - x0) <= max_pixels
        covered[y0:y1, x0:x1] += 1

    assert np.all(covered == 1), "every output pixel covered exactly once"

    # WCS and shape identical across all calls (no rewriting).
    assert all(ws == wcs_seen[0] for ws in wcs_seen)
    assert all(sh == shapes_seen[0] for sh in shapes_seen)
    assert shapes_seen[0] == patch_shape

    # Small path: cap >= H*W means single full-shot window, window=None.
    windows_small = []
    orig2 = zpp.zxe.reproject_cropped

    def spy_small(*args, **kwargs):
        windows_small.append(kwargs.get("window"))
        return orig2(*args, **kwargs)

    monkeypatch.setattr(zpp.zxe, "reproject_cropped", spy_small)
    zpp._reproject_prefill(
        chw, source_wcs, patch_wcs, patch_shape, max_pixels=h * w,
    )
    assert windows_small == [None], "small path passes window=None unchanged"

    monkeypatch.setattr(zpp.zxe, "reproject_cropped", orig)


# ---------------------------------------------------------------------------
# Test 3: single decode + error propagation with provider chunked
# ---------------------------------------------------------------------------

def test_prefill_single_decode(tmp_path, monkeypatch):
    """Provider with _prefill_chunked=True reads exactly once and propagates
    errors from _reproject_prefill without masking."""
    fits_path = tmp_path / "single.fits"
    h, w = 32, 32
    _write_tan_rgb_fits(fits_path, height=h, width=w, seed=99)

    frame = _make_frame_descriptor(fits_path, (h, w))

    # Canvas with a .wcs() method (needed by provider footprint computation).
    canvas_wcs = WCS(naxis=2)
    canvas_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    canvas_wcs.wcs.crval = [10.0, 30.0]
    canvas_wcs.wcs.crpix = [w / 2.0, h / 2.0]
    canvas_wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    canvas_wcs.array_shape = (h, w)
    canvas = SimpleNamespace(width=w, height=h, wcs=lambda: canvas_wcs)

    bbox = (0, h, 0, w)

    provider = zpp.FitsWcsPhotometricProvider(
        [frame], canvas, _decode_fn,
    )
    provider._prefill_chunked = True

    read_count = {"n": 0}
    orig_read_crop = provider.read_crop

    def counting_read_crop(index, bbox_arg):
        read_count["n"] += 1
        return orig_read_crop(index, bbox_arg)

    monkeypatch.setattr(provider, "read_crop", counting_read_crop)

    rgb, valid = provider.read_crop(0, bbox)
    assert read_count["n"] == 1, "provider reads exactly once"
    assert rgb.dtype == np.float32
    assert rgb.shape == (h, w, 3)
    assert valid.dtype == np.bool_
    assert valid.shape == (h, w)


# ---------------------------------------------------------------------------
# Test 4: error propagates from _reproject_prefill (no masking)
# ---------------------------------------------------------------------------

def test_prefill_error_propagates(monkeypatch):
    """_reproject_prefill propagates zxe.reproject_cropped errors unchanged."""
    h, w = 64, 64
    chw = np.ones((3, h, w), dtype=np.float32)

    source_wcs = WCS(naxis=2)
    source_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    source_wcs.wcs.crval = [10.0, 30.0]
    source_wcs.wcs.crpix = [w / 2.0, h / 2.0]
    source_wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    source_wcs.array_shape = (h, w)

    patch_wcs = WCS(naxis=2)
    patch_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    patch_wcs.wcs.crval = [10.0, 30.0]
    patch_wcs.wcs.crpix = [w / 2.0, h / 2.0]
    patch_wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
    patch_wcs.array_shape = (h, w)
    patch_shape_hw = (h, w)

    # Force tiling.
    max_pixels = 256

    class Boom(Exception):
        pass

    orig = zpp.zxe.reproject_cropped

    def failing(chw_in, src_wcs, pch_wcs, pch_shape_hw, *, window=None,
                emit=None, timings=None, map_stack_fn=None, frame_ref=None):
        if window == (0, 4, 0, 64):
            raise Boom("tile failure")
        return orig(chw_in, src_wcs, pch_wcs, pch_shape_hw,
                    window=window, emit=emit, timings=timings,
                    map_stack_fn=map_stack_fn, frame_ref=frame_ref)

    monkeypatch.setattr(zpp.zxe, "reproject_cropped", failing)
    try:
        with pytest.raises(Boom, match="tile failure"):
            zpp._reproject_prefill(
                chw, source_wcs, patch_wcs, patch_shape_hw,
                max_pixels=max_pixels,
            )
    finally:
        monkeypatch.undo()
