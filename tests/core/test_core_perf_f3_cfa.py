"""PERF-F3 (ZM-PERF-F3-BETA-20261220): bounded exact raw-int16 min/max fast path.

Covers :func:`_frame_global_minmax` in ``src/zemosaic/zemosaic_zegrid_mode.py``:

* fast branch reached for qualified inputs only -- 2-D positive GRBG, explicit
  BITPIX=16 / BSCALE=1 / BZERO=32768, no BLANK, raw signed int16 verified on
  the image and every section, either endian;
* strict real-numeric card allowlist: bool/complex/str/array/nonfinite cards
  are rejected and delegate to the unchanged legacy path from the start;
* no float array conversion in the fast path (a section proxy counts float
  casts; bounded chunk reads still happen; np.asarray spy confirms no float
  dtype on sliced pixels, with a non-vacuous legacy positive control);
* full int16 range, both endians, constant frames, single pixel, extremes
  spread across chunks with a tiny chunk policy;
* unqualified inputs (missing/malformed cards, fractional scale near 1,
  floats/non-finite, unsigned, wrong shape) delegate to the unchanged legacy
  path from the start, byte-identical to a fresh reimplementation of it, fast
  helper never entered;
* failed late section returns ``None`` with no partial extrema;
* real mismatch on a later section (dtype and shape) restarts from the first
  chunk via the legacy path, read order/count preserved, no partial extrema;
* real FITS uint16 GRBG through ``provider.get_tile`` on the production path:
  windowed pixels, mask and stats identical to a forced-legacy run, with
  extrema outside the window so global statistics are exercised.
"""

from __future__ import annotations

import contextlib
from unittest import mock

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic.core.zegrid.geometry import FrameDescriptor, FrameId, SourceBounds, _serialize_wcs
import zemosaic.zemosaic_zegrid_mode as zm
from zemosaic.zemosaic_zegrid_mode import (
    _CellSourceContext,
    _frame_global_minmax,
    _new_source_window_stats,
    _raw_int16_section_extrema,
    _section_image_hdu,
)

QUALIFIED = dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")


@contextlib.contextmanager
def _spied_fast():
    """Count entries into the fast-path helper without recursion through the patch."""
    real = zm._raw_int16_section_extrema
    calls = []
    with mock.patch.object(
        zm, "_raw_int16_section_extrema",
        lambda *a, **k: (calls.append(1) or real(*a, **k)),
    ):
        yield calls


@contextlib.contextmanager
def _spied_asarray_float():
    """Spy on ``np.asarray`` calls requesting a float dtype.

    Yields a list of ``(arg, dtype)`` pairs for every ``np.asarray`` call made
    with an explicit floating-point dtype during the context. Used to prove the
    fast path performs no per-pixel float conversion while the legacy path does.
    """
    real = np.asarray
    calls = []

    def spy(a, dtype=None, **kwargs):
        if dtype is not None and np.dtype(dtype).kind == "f":
            calls.append((a, dtype))
        return real(a, dtype=dtype, **kwargs)

    with mock.patch("numpy.asarray", spy):
        yield calls


# ---------------------------------------------------------------------------
# Duck-typed FITS handles
# ---------------------------------------------------------------------------

class _Int16Section:
    """Section handle over a raw int16 array (either endian).

    Slicing returns another handle; ``np.asarray(handle)`` materializes the
    int16 array with no float cast. Float-dtype casts are counted so tests can
    prove the fast path converts no pixel array to float.
    """

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)
        self.float_cast_calls = 0
        self.reads = 0
        self.starts = []

    def __getitem__(self, index):
        self.reads += 1
        return _Int16Section(self._arr[index])

    def __array__(self, dtype=None):
        if dtype is not None and np.dtype(dtype).kind == "f":
            self.float_cast_calls += 1
        return np.asarray(self._arr, dtype=dtype)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype


class _WideSection(_Int16Section):
    """Section that materializes int32: dtype mismatch vs the image."""

    def __getitem__(self, index):
        self.starts.append(index[0].start)
        return _WideSection(self._arr[index])

    def __array__(self, dtype=None):
        return np.asarray(self._arr.astype("i4"), dtype=dtype)


class _MismatchLaterSection(_Int16Section):
    """Section that is int16 for the first chunks, then mismatched dtype/shape.

    Used to prove that a later-section mismatch restarts from the first chunk
    through the legacy path (no partial extrema, correct legacy result).
    """

    def __init__(self, arr: np.ndarray, fail_after_chunks: int = 1):
        super().__init__(arr)
        self.fail_after_chunks = fail_after_chunks
        self.chunk_count = 0

    def __getitem__(self, index):
        self.starts.append(index[0].start)
        self.chunk_count += 1
        if self.chunk_count > self.fail_after_chunks:
            # Later chunk: materialize int32 data (dtype mismatch vs image).
            return _Int16Section(self._arr[index].astype("i4"))
        return super().__getitem__(index)


class _MismatchShapeSection(_Int16Section):
    """Section that is correct shape for the first chunks, wrong shape later."""

    def __init__(self, arr: np.ndarray, fail_after_chunks: int = 1):
        super().__init__(arr)
        self.fail_after_chunks = fail_after_chunks
        self.chunk_count = 0

    def __getitem__(self, index):
        self.starts.append(index[0].start)
        self.chunk_count += 1
        if self.chunk_count > self.fail_after_chunks:
            # Later chunk: return a handle whose materialized shape differs.
            return _WrongShapeSection(self._arr[index])
        return super().__getitem__(index)


class _WrongShapeSection(_Int16Section):
    """Section handle whose materialized array has a different leading dim."""

    def __array__(self, dtype=None):
        # Slice a sub-array with fewer rows than requested -> shape mismatch.
        return np.asarray(self._arr[:1, :], dtype=dtype)


class _FailingSection(_Int16Section):
    """Section that fails on the second chunk read (simulates unreadable section)."""

    def __getitem__(self, index):
        self.reads += 1
        if self.reads > 1:
            raise OSError("synthetic late section read failure")
        return _FailingSection(self._arr[index])


class _RawHdu:
    """Duck-typed image HDU: .data, .shape, .header, .section[y:end, :]."""

    def __init__(self, arr: np.ndarray, header):
        self.data = arr
        self.shape = tuple(arr.shape)
        self.header = dict(header)
        self.section = _Int16Section(arr)


class _BadDataHdu:
    """HDU whose ``.data`` property raises OSError (unreadable image data)."""

    def __init__(self, arr: np.ndarray, header):
        self._arr = arr
        self.shape = tuple(arr.shape)
        self.header = dict(header)
        self.section = _Int16Section(arr)

    @property
    def data(self):
        raise OSError("synthetic image data read failure")


class _BadShapeHdu:
    """HDU whose ``.shape`` property raises OSError (unreadable geometry)."""

    def __init__(self, header):
        self.header = dict(header)
        self.data = np.zeros((10, 10), dtype=">i2")
        self.section = _Int16Section(self.data)

    @property
    def shape(self):
        raise OSError("synthetic shape read failure")


# ---------------------------------------------------------------------------
# Fresh reimplementation of the historical per-pixel float path (the legacy).
# ---------------------------------------------------------------------------

def _legacy_minmax_reference(hdu, header):
    """Independent copy of the legacy algorithm: float64 per pixel, BZERO /
    BSCALE for integer dtypes, non-finite cleanup, float32, nanmin/nanmax per
    bounded chunk. Used as the oracle for guard-delegation and parity tests."""
    try:
        shape = tuple(int(v) for v in hdu.shape)
        if len(shape) != 2:
            return None
        rows, cols = shape
    except Exception:  # noqa: BLE001
        return None
    bscale, bzero, apply_scale = zm._fits_int_scaling(header)
    kind = (
        str(getattr(hdu, "data", None).dtype.kind) if hdu.data is not None else ""
    )
    step = max(1, int(zm._CFA_PRESCAN_CHUNK_ELEMS) // max(1, cols))
    lo = np.inf
    hi = -np.inf
    any_finite = False
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        raw = np.asarray(hdu.section[r0:r1, :])
        data = np.asarray(raw, dtype=np.float64)
        if kind == "i" and apply_scale:
            data = data * bscale + bzero
        if not np.all(np.isfinite(data)):
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        data32 = data.astype(np.float32)
        finite = np.isfinite(data32)
        if not bool(finite.any()):
            continue
        any_finite = True
        lo = min(lo, float(data32[finite].min()))
        hi = max(hi, float(data32[finite].max()))
    if not any_finite:
        return (0.0, 0.0)
    return (float(lo), float(hi))


def _legacy_adapter(frame_desc, hdu, header):
    """Same signature as _frame_global_minmax; legacy computation only."""
    return _legacy_minmax_reference(hdu, header)


# ---------------------------------------------------------------------------
# Qualified inputs: fast branch reached, exact, endian-agnostic
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("endian", [">i2", "<i2"])
def test_f3_fast_path_full_int16_range_both_endians(endian):
    arr = np.arange(-32768, 32768, dtype=">i4").astype(endian).reshape(256, 256)
    hdu = _RawHdu(arr, QUALIFIED)
    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768), _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, QUALIFIED)
    # Real fast branch reached, chunked (86 section reads), no float cast.
    assert calls == [1]
    assert hdu.section.reads > 1
    assert hdu.section.float_cast_calls == 0
    assert result == (0.0, 65535.0)
    assert all(isinstance(v, float) for v in result)


def test_f3_fast_path_constant_single_pixel_extremes_across_chunks():
    cases = [
        (np.full((3, 7), -32768, dtype=">i2"), (0.0, 0.0)),
        (np.full((3, 7), 32767, dtype="<i2"), (65535.0, 65535.0)),
        (np.full((1, 1), 0, dtype=">i2"), (32768.0, 32768.0)),
        (np.full((1, 1), -32768, dtype="<i2"), (0.0, 0.0)),
    ]
    for arr, expected in cases:
        hdu = _RawHdu(arr, QUALIFIED)
        assert _frame_global_minmax(None, hdu, QUALIFIED) == expected
        assert hdu.section.float_cast_calls == 0

    # Min and max sit in different chunks of a tiny chunk policy.
    arr = np.zeros((50, 40), dtype=">i2")
    arr[0, 0] = -32768
    arr[-1, -1] = 32767
    hdu = _RawHdu(arr, QUALIFIED)
    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 300):  # step = 7 rows
        assert _frame_global_minmax(None, hdu, QUALIFIED) == (0.0, 65535.0)
        assert hdu.section.reads > 1


# ---------------------------------------------------------------------------
# Strict card allowlist: bool/complex/str/array/nonfinite rejected -> legacy
# ---------------------------------------------------------------------------

_CARD_DEFECT_CASES = [
    ("BSCALE_bool_true", dict(BITPIX=16, BSCALE=True, BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_bool_false", dict(BITPIX=16, BSCALE=False, BZERO=32768, BAYERPAT="GRBG")),
    ("BZERO_bool_true", dict(BITPIX=16, BSCALE=1, BZERO=True, BAYERPAT="GRBG")),
    ("BITPIX_bool_true", dict(BITPIX=True, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_complex", dict(BITPIX=16, BSCALE=complex(1, 0), BZERO=32768, BAYERPAT="GRBG")),
    ("BZERO_complex", dict(BITPIX=16, BSCALE=1, BZERO=complex(32768, 0), BAYERPAT="GRBG")),
    ("BITPIX_str", dict(BITPIX="16", BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_str", dict(BITPIX=16, BSCALE="1", BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_array", dict(BITPIX=16, BSCALE=np.array([1.0]), BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_nan", dict(BITPIX=16, BSCALE=np.nan, BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_inf", dict(BITPIX=16, BSCALE=np.inf, BZERO=32768, BAYERPAT="GRBG")),
    ("BZERO_nan", dict(BITPIX=16, BSCALE=1, BZERO=np.nan, BAYERPAT="GRBG")),
]


@pytest.mark.parametrize("name,header", _CARD_DEFECT_CASES)
def test_f3_card_defects_delegate_to_legacy_from_start(name, header):
    """Bool/complex/str/array/nonfinite cards must NOT enter the fast path.

    The fast helper is never entered; the result is byte-identical to the fresh
    legacy reimplementation. This guards against Python's ``True == 1`` and
    ``complex(1,0) == 1`` loopholes and against nonfinite card values.
    """
    arr = np.arange(-32768, 32768, dtype=">i4").astype(">i2").reshape(256, 256)
    hdu = _RawHdu(arr, header)
    with _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, header)
    assert calls == [], f"{name}: fast helper entered ({calls})"
    assert result == _legacy_minmax_reference(hdu, header), f"{name}: {result} != legacy"


# ---------------------------------------------------------------------------
# Unqualified inputs: legacy path from the start, fast helper never entered
# ---------------------------------------------------------------------------

_GUARD_CASES = [
    ("BITPIX32", dict(BITPIX=32, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_fractional_near_one", dict(BITPIX=16, BSCALE=1.000001, BZERO=32768, BAYERPAT="GRBG")),
    ("BSCALE_missing", dict(BITPIX=16, BZERO=32768, BAYERPAT="GRBG")),
    ("BZERO_zero", dict(BITPIX=16, BSCALE=1, BZERO=0, BAYERPAT="GRBG")),
    ("BZERO_missing", dict(BITPIX=16, BSCALE=1, BAYERPAT="GRBG")),
    ("BLANK_present", dict(BITPIX=16, BSCALE=1, BZERO=32768, BLANK=-2, BAYERPAT="GRBG")),
    ("BAYERPAT_RGGB", dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="RGGB")),
    ("BAYERPAT_missing", dict(BITPIX=16, BSCALE=1, BZERO=32768)),
    ("uint16_dtype", dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("float32_nonfinite", dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("one_dimensional", dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("three_dimensional", dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
    ("zero_rows", dict(BITPIX=16, BSCALE=1, BZERO=32768, BAYERPAT="GRBG")),
]


@pytest.mark.parametrize("name,header", _GUARD_CASES)
def test_f3_unqualified_inputs_delegate_to_legacy_from_start(name, header):
    arr = np.arange(-32768, 32768, dtype=">i4").astype(">i2").reshape(256, 256)
    if name == "uint16_dtype":
        arr = arr.astype("uint16")
    if name == "float32_nonfinite":
        arr = np.array([[np.nan, np.inf], [-np.inf, 0.0]], dtype="f4")
    if name == "one_dimensional":
        arr = np.zeros(5, dtype=">i2")
    if name == "three_dimensional":
        arr = np.zeros((2, 3, 4), dtype=">i2")
    if name == "zero_rows":
        arr = np.zeros((0, 5), dtype=">i2")

    hdu = _RawHdu(arr, header)
    with _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, header)
    # Fast helper never entered: legacy path from the start.
    assert calls == [], name
    # Byte-identical to the fresh legacy reimplementation.
    assert result == _legacy_minmax_reference(hdu, header), name


# ---------------------------------------------------------------------------
# Unreadable geometry/data: None, never propagate exceptions
# ---------------------------------------------------------------------------

def test_f3_unreadable_shape_returns_none():
    hdu = _BadShapeHdu(QUALIFIED)
    assert _frame_global_minmax(None, hdu, QUALIFIED) is None


def test_f3_unreadable_data_returns_none():
    arr = np.zeros((10, 10), dtype=">i2")
    hdu = _BadDataHdu(arr, QUALIFIED)
    assert _frame_global_minmax(None, hdu, QUALIFIED) is None


# ---------------------------------------------------------------------------
# No float array conversion in the fast path (np.asarray spy)
# ---------------------------------------------------------------------------

def test_f3_fast_path_no_float_conversion_of_pixels():
    """Spy np.asarray: fast path must request no float dtype on pixel slices.

    A non-vacuous positive control via the legacy path (BSCALE off-by-one so
    the guard fails) must show at least one float-dtype np.asarray call.
    """
    arr = np.arange(-32768, 32768, dtype=">i4").astype(">i2").reshape(256, 256)

    # Fast path: qualified input -> no float-dtype np.asarray on pixel slices.
    hdu_fast = _RawHdu(arr, QUALIFIED)
    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768), \
         _spied_asarray_float() as fast_calls:
        result = _frame_global_minmax(None, hdu_fast, QUALIFIED)
    assert result == (0.0, 65535.0)
    assert fast_calls == [], f"fast path requested float conversion: {fast_calls}"

    # Legacy positive control: force legacy path -> float64 conversion occurs.
    hdu_legacy = _RawHdu(arr, dict(QUALIFIED, BSCALE=1.000001))
    with _spied_asarray_float() as legacy_calls:
        result_legacy = _frame_global_minmax(None, hdu_legacy, dict(QUALIFIED, BSCALE=1.000001))
    assert result_legacy == _legacy_minmax_reference(hdu_legacy, dict(QUALIFIED, BSCALE=1.000001))
    assert len(legacy_calls) > 0, "legacy path must request float conversion (positive control empty)"


# ---------------------------------------------------------------------------
# Failed late section: None, no partial extrema
# ---------------------------------------------------------------------------

def test_f3_failed_late_section_returns_none_no_partials():
    arr = np.zeros((50, 40), dtype=">i2")
    hdu = _RawHdu(arr, QUALIFIED)
    hdu.section = _FailingSection(arr)
    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 300):  # forces >= 2 chunks
        assert _frame_global_minmax(None, hdu, QUALIFIED) is None
    # First chunk was read, the second failed: no partial extrema leak out.
    assert hdu.section.reads >= 2


# ---------------------------------------------------------------------------
# Later-section mismatch (dtype AND shape): legacy from start, no partials
# ---------------------------------------------------------------------------

def test_f3_later_section_dtype_mismatch_legacy_from_start():
    """A later-section dtype mismatch restarts via legacy from the first chunk.

    The fast path reads chunks in order; when a later chunk has the wrong dtype
    (int32 instead of int16), _SectionReadMismatch triggers legacy from the
    start. No partial extrema leak out; the result equals the fresh legacy
    implementation (int32 values are numerically identical to int16 values).
    """
    arr = np.arange(-32768, 32768, dtype=">i4").astype(">i2").reshape(256, 256)
    hdu = _RawHdu(arr, QUALIFIED)
    hdu.section = _MismatchLaterSection(arr, fail_after_chunks=2)

    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768), _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, QUALIFIED)

    # Fast helper was entered (qualification passed) but a later section
    # mismatched, so we fell back to legacy from the start.
    assert calls == [1], f"fast helper should be entered once, got {calls}"
    assert hdu.section.starts == [0, 3, 6] + list(range(0, 256, 3))
    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768):
        assert result == _legacy_minmax_reference(hdu, QUALIFIED)
    assert result == (0.0, 65535.0)

    # Read order/count: chunks were read in order from the first chunk, and at
    # least the failing later chunk (chunk 3) was attempted before falling back.
    assert hdu.section.chunk_count >= 3


def test_f3_later_section_shape_mismatch_legacy_from_start():
    """A later-section shape mismatch restarts via legacy from the first chunk.

    When a later chunk materializes fewer rows than requested, _SectionReadMismatch
    triggers legacy from the start. The legacy path reads every chunk (no shape
    check), sees the first row of each mismatched chunk, and still recovers the
    full int16 range because the last chunk's first row is the final data row.
    No partial extrema leak out.
    """
    arr = np.arange(-32768, 32768, dtype=">i4").astype(">i2").reshape(256, 256)
    hdu = _RawHdu(arr, QUALIFIED)
    hdu.section = _MismatchShapeSection(arr, fail_after_chunks=2)

    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768), _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, QUALIFIED)

    # Fast helper was entered but a later section mismatched shape, so we fell
    # back to legacy from the start. Legacy reads every chunk and recovers the
    # full range (last chunk's first row = last data row).
    assert calls == [1], f"fast helper should be entered once, got {calls}"
    assert hdu.section.starts == [0, 3, 6] + list(range(0, 256, 3))
    assert result == (0.0, 65535.0)
    assert result is not None  # no partial extrema: full range recovered

    # Chunks were read in order from the first chunk; the mismatch chunk was reached.
    assert hdu.section.chunk_count >= 3


def test_f3_later_section_mismatch_wide_section_used():
    """_WideSection (int32 materialization) triggers legacy from the start."""
    arr = np.arange(-32768, 32768, dtype=">i4").astype(">i2").reshape(256, 256)
    hdu = _RawHdu(arr, QUALIFIED)
    hdu.section = _WideSection(arr)

    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768), _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, QUALIFIED)

    assert calls == [1]
    assert hdu.section.starts == [0] + list(range(0, 256, 3))
    with mock.patch.object(zm, "_CFA_PRESCAN_CHUNK_ELEMS", 768):
        assert result == _legacy_minmax_reference(hdu, QUALIFIED)
    assert result == (0.0, 65535.0)


# ---------------------------------------------------------------------------
# Parity vs the fresh legacy algorithm over randomized int16 frames
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed,shape", [(1, (33, 41)), (2, (200, 17)), (3, (65, 65))])
def test_f3_parity_vs_fresh_legacy_algorithm(seed, shape):
    rng = np.random.default_rng(seed)
    arr = rng.integers(-32768, 32768, size=shape).astype(">i2")
    arr.flat[0] = -32768
    arr.flat[-1] = 32767
    hdu = _RawHdu(arr, QUALIFIED)
    with _spied_fast() as calls:
        result = _frame_global_minmax(None, hdu, QUALIFIED)
    assert calls == [1]  # fast branch reached
    assert result == _legacy_minmax_reference(hdu, QUALIFIED)
    assert result == (0.0, 65535.0)  # exact full-range extrema survive chunking


# ---------------------------------------------------------------------------
# Real FITS uint16 GRBG through provider.get_tile: parity vs forced legacy
# ---------------------------------------------------------------------------

def test_f3_real_fits_provider_get_tile_parity_vs_forced_legacy(tmp_path):
    # Logical uint16 values 0..65535 are stored raw as signed int16 with
    # BZERO=32768 (FITS unsigned convention); do_not_scale_image_data keeps
    # the raw int16 pixels the fast path verifies.
    rng = np.random.default_rng(11)
    logical = rng.integers(0, 65536, size=(96, 96), dtype=np.uint16)
    logical[0, 0] = 0          # global min, outside the window
    logical[-1, -1] = 65535    # global max, outside the window
    path = tmp_path / "frame.fits"
    fits_header = fits.Header()
    fits_header["BAYERPAT"] = "GRBG"
    fits.PrimaryHDU(logical, fits_header).writeto(path, overwrite=True)

    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        hdu = _section_image_hdu(hdul)
        assert hdu is not None
        assert hdu.data.dtype.kind == "i" and hdu.data.dtype.itemsize == 2
        raw_header = hdu.header
        assert raw_header.get("BITPIX") == 16
        assert raw_header.get("BSCALE") == 1 and raw_header.get("BZERO") == 32768
        assert "BLANK" not in raw_header
        assert raw_header.get("BAYERPAT") == "GRBG"

    source_wcs = WCS(naxis=2)
    source_wcs.wcs.crpix = [48.5, 48.5]
    source_wcs.wcs.cdelt = [-0.001, 0.001]
    source_wcs.wcs.crval = [315.0, 68.0]
    source_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    patch_header = _serialize_wcs(source_wcs)
    frame = FrameDescriptor(
        frame_id=FrameId("frame.fits"),
        source_path=str(path),
        shape_hw=(96, 96),
        wcs_header=patch_header,
    )
    window = (10, 38, 10, 38)  # nontrivial; both global extrema lie outside it
    patch_hw = (48, 48)  # patch grid must contain the window

    def run_provider(force_legacy):
        ctx = _CellSourceContext(
            ((frame, SourceBounds(0, 0, 96, 96)),), patch_header, patch_hw
        )
        if force_legacy:
            with mock.patch(
                "zemosaic.zemosaic_zegrid_mode._frame_global_minmax", _legacy_adapter
            ):
                provider = ctx.open_provider(budget_bytes=0)
                with provider:
                    rgb, mask = provider.get_tile(
                        0, window[0], window[1], window[2], window[3]
                    )
                    counters = provider.window_telemetry()
            return rgb, mask, counters, []
        with _spied_fast() as calls:
            provider = ctx.open_provider(budget_bytes=0)
            with provider:
                rgb, mask = provider.get_tile(
                    0, window[0], window[1], window[2], window[3]
                )
                counters = provider.window_telemetry()
        return rgb, mask, counters, calls

    rgb, mask, stats, calls = run_provider(force_legacy=False)
    # Fast branch reached through the production path; no fallback counters.
    assert calls == [1]
    win_h, win_w = window[1] - window[0], window[3] - window[2]
    assert rgb.shape == (win_h, win_w, 3) and mask.shape == (win_h, win_w)
    assert np.isfinite(rgb).all() and bool(mask.all())
    assert stats["window_prepares"] == 1
    assert stats["prescans"] == 1
    assert stats["prescan_pixels"] == 96 * 96  # honest full-frame pre-scan I/O
    assert stats["prescan_bytes"] == 96 * 96 * 2
    assert stats["full_decode_fallbacks"] == 0
    assert stats["bounds_expand_fallbacks"] == 0
    assert stats["decodes"] == 0

    rgb_legacy, mask_legacy, stats_legacy, _ = run_provider(force_legacy=True)
    # Forced legacy: bit-identical pixels, mask, and counters.
    assert np.array_equal(rgb, rgb_legacy)
    assert np.array_equal(mask, mask_legacy)
    assert stats_legacy == stats
