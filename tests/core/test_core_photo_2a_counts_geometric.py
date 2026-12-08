"""ZM-PHOTO-2A — counts geometric-support branch (H1b) regression tests.

Focused, asserted, fail-closed. Covers the production `_counts_worker` branch:
finite C1/C3/mono, PC+CDELT / rotated+flipped / border bands / reset / zero
overlap, non-finite and cast-overflow fallback, forced flag (fresh import env),
SIP/non-TAN, mask-helper exception, structural C2/C4 exception parity, empty
source / invalid output shape, external decode-once instrumentation, positive
map-call elision (1 vs 3, prepare 0), same-process stats sequencing, counts ->
reference -> min_common equality, and the frozen counts-memory model constants.

No product file is written by this test; it only exercises the pinned source.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from astropy.wcs import WCS, Sip

from zemosaic.core.canonical_stacking import (
    CanonicalStackValidationError,
    _compute_min_common,
    select_canonical_reference,
)
from zemosaic.core.zegrid import execution as zxe
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric as zph

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))


# ---------------------------------------------------------------------------
# helpers (small, deterministic; no handwritten count math)
# ---------------------------------------------------------------------------
def _wcs(shape, crpix=(16.5, 16.5), *, rot=0.0, flip=False, mode="cd",
         ctype=("RA---TAN", "DEC--TAN"), sip=False):
    th = np.deg2rad(rot)
    s = 0.001 * (-1.0 if flip else 1.0)
    rotm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cd = rotm @ np.array([[-s, 0.0], [0.0, s]])
    w = WCS(naxis=2)
    w.wcs.ctype = list(ctype)
    w.wcs.crpix = [float(crpix[0]), float(crpix[1])]
    w.wcs.crval = [210.0, 54.0]
    if mode == "pc":
        w.wcs.pc = cd / s
        w.wcs.cdelt = [s, s]
    else:
        w.wcs.cd = cd
    if sip:
        w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        z = np.zeros((4, 4))
        w.sip = Sip(z, z, z, z, [float(crpix[0]), float(crpix[1])])
    w.array_shape = (int(shape[0]), int(shape[1]))
    return w


def _frame(arr_hwc, w):
    return zg.FrameDescriptor(
        frame_id=zg.FrameId("t"),
        source_path="t",
        shape_hw=(int(arr_hwc.shape[0]), int(arr_hwc.shape[1])),
        wcs_header=w.to_header(relax=True).tostring(),
    )


def _run(arr_hwc, src_wcs, patch_wcs, patch_shape, enabled, decode_fn=None):
    f = _frame(arr_hwc, src_wcs)
    dec = decode_fn if decode_fn is not None else (lambda _f: arr_hwc)
    hdr = patch_wcs.to_header(relax=True).tostring()
    old = zph._COUNTS_GEOMETRIC
    zph._COUNTS_GEOMETRIC = "1" if enabled else "0"
    try:
        return zph._counts_worker((dec, f, hdr, tuple(patch_shape)))
    finally:
        zph._COUNTS_GEOMETRIC = old


def _grid(h=32, w=32):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy, xx


def _finite_rgb(h=32, w=32):
    yy, xx = _grid(h, w)
    return np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=-1).astype(np.float32)


class DecodeCounter:
    """EXTERNAL decode wrapper: counts calls and can fail a second call."""

    def __init__(self, arr, fail_second=False):
        self.arr = arr
        self.calls = 0
        self.fail_second = fail_second

    def __call__(self, _f):
        self.calls += 1
        if self.fail_second and self.calls > 1:
            raise AssertionError("decode called more than once")
        return self.arr


WCS_CASES = [
    ("plain_cd", dict(), (32, 32), (32.87, 32.21)),
    ("pc_cdelt", dict(mode="pc"), (32, 32), (32.33, 32.81)),
    ("rot_flip", dict(rot=33.0, flip=True), (32, 32), (32.71, 32.13)),
    ("border_p04", dict(), (33, 33), (33.4, 33.4)),
    ("border_p05", dict(), (33, 33), (33.5, 33.5)),
    ("zero_overlap", dict(), (32, 32), (132.5, 132.5)),
]


# ---------------------------------------------------------------------------
# 1. shared mask helper == fast-path geom (byte/array identity)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,kw,patch_shape,patch_crpix", WCS_CASES)
def test_geometric_support_mask_matches_fast_geom(name, kw, patch_shape, patch_crpix):
    src = _wcs((32, 32), **kw)
    pat = _wcs(patch_shape, patch_crpix)
    chw = np.ascontiguousarray(np.moveaxis(_finite_rgb(), -1, 0))
    _rgb, geom = zxe.reproject_cropped_fast(chw, src, pat, patch_shape)
    mask = zxe.geometric_support_mask(src, pat, patch_shape, chw.shape[1:])
    assert np.array_equal(mask, geom), name


def test_geometric_support_mask_window_and_mono():
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.6, 32.4))
    chw1 = np.ascontiguousarray(np.moveaxis(_finite_rgb(), -1, 0)[:1])
    _rgb, geom = zxe.reproject_cropped_fast(chw1, src, pat, (32, 32), window=(8, 24, 5, 21))
    mask = zxe.geometric_support_mask(src, pat, (32, 32), chw1.shape[1:], window=(8, 24, 5, 21))
    assert np.array_equal(mask, geom)
    assert mask.shape == (16, 16)


# ---------------------------------------------------------------------------
# 2. counts parity on the same bytes/WCS/masks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,kw,patch_shape,patch_crpix", WCS_CASES)
def test_counts_parity_and_geometric_activation(name, kw, patch_shape, patch_crpix):
    src = _wcs((32, 32), **kw)
    pat = _wcs(patch_shape, patch_crpix)
    arr = _finite_rgb()
    dec = DecodeCounter(arr)
    off = _run(arr, src, pat, patch_shape, False, dec)
    on = _run(arr, src, pat, patch_shape, True, dec)
    assert off["count"] == on["count"], name
    assert off["count_route"] == "legacy"
    assert on["count_route"] == "geometric"
    assert on["count_fallback_reason"] is None
    assert dec.calls == 2  # exactly one real decode per worker run


@pytest.mark.parametrize("arr", [
    np.zeros((32, 32), dtype=np.float32),                      # mono 2-D -> stack
    _finite_rgb()[..., :1],                                    # HWC1
])
def test_mono_counts_parity(arr):
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    off = _run(arr, src, pat, (32, 32), False)
    on = _run(arr, src, pat, (32, 32), True)
    assert off["count"] == on["count"]
    assert on["count_route"] == "geometric"


# ---------------------------------------------------------------------------
# 3. positive path really takes ONES + elides prepare; 1 vs 3 map calls
# ---------------------------------------------------------------------------
def test_positive_interp_1_vs_3_and_prepare_elided(monkeypatch):
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    arr = _finite_rgb()
    calls = {"map": 0, "prep": 0}

    orig_map = zxe._scipy_map_coordinates
    orig_prep = zph.prepare_canonical_inputs

    def map_spy(a, c, **kw):
        calls["map"] += 1
        return orig_map(a, c, **kw)

    def prep_spy(images, support):
        calls["prep"] += 1
        return orig_prep(images, support)

    monkeypatch.setattr(zxe, "_scipy_map_coordinates", map_spy)
    monkeypatch.setattr(zph, "prepare_canonical_inputs", prep_spy)

    _run(arr, src, pat, (32, 32), False)
    assert calls == {"map": 3, "prep": 1}
    calls.update(map=0, prep=0)
    on = _run(arr, src, pat, (32, 32), True)
    assert on["count_route"] == "geometric"
    assert calls == {"map": 1, "prep": 0}


# ---------------------------------------------------------------------------
# 4. non-finite / cast-overflow / non-TAN / forced / helper error fallbacks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mutate", [
    lambda a: a.__setitem__((slice(3, 6), slice(3, 6), 1), np.nan),  # one channel
    lambda a: a.__setitem__((slice(3, 6), slice(3, 6), slice(None)), np.nan),
    lambda a: a.__setitem__((slice(3, 6), slice(3, 6), 2), np.inf),
])
def test_nonfinite_fallback_parity(mutate):
    arr = _finite_rgb()
    mutate(arr)
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    dec_off = DecodeCounter(arr, fail_second=True)
    dec_on = DecodeCounter(arr, fail_second=True)
    off = _run(arr, src, pat, (32, 32), False, dec_off)
    on = _run(arr, src, pat, (32, 32), True, dec_on)
    assert off["count"] == on["count"]
    assert on["count_route"] == "legacy"
    assert on["count_fallback_reason"] == "nonfinite_source"
    assert dec_off.calls == 1 and dec_on.calls == 1  # no second decode inside a run


@pytest.mark.filterwarnings("ignore:overflow encountered in cast")
def test_cast_overflow_fallback():
    arr = _finite_rgb().astype(np.float64)
    arr[0, 0, 0] = 1e39  # f32 cast -> +Inf in the witness
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    off = _run(arr, src, pat, (32, 32), False)
    on = _run(arr, src, pat, (32, 32), True)
    assert off["count"] == on["count"]
    assert on["count_route"] == "legacy"
    assert on["count_fallback_reason"] == "nonfinite_source"


def test_sip_fallback_parity():
    src = _wcs((32, 32), sip=True)
    pat = _wcs((32, 32), (32.87, 32.21))
    arr = _finite_rgb()
    dec_off = DecodeCounter(arr, fail_second=True)
    dec_on = DecodeCounter(arr, fail_second=True)
    off = _run(arr, src, pat, (32, 32), False, dec_off)
    on = _run(arr, src, pat, (32, 32), True, dec_on)
    assert off["count"] == on["count"]
    assert on["count_route"] == "legacy"
    assert on["count_fallback_reason"] == "non_plain_tan"
    assert dec_off.calls == 1 and dec_on.calls == 1


def test_helper_error_falls_back_same_bytes(monkeypatch):
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    arr = _finite_rgb()
    dec_off = DecodeCounter(arr, fail_second=True)
    dec_on = DecodeCounter(arr, fail_second=True)
    off = _run(arr, src, pat, (32, 32), False, dec_off)

    def boom(*a, **k):
        raise RuntimeError("injected mask-helper failure")

    monkeypatch.setattr(zxe, "geometric_support_mask", boom)
    on = _run(arr, src, pat, (32, 32), True, dec_on)
    assert off["count"] == on["count"]
    assert on["count_route"] == "fallback_after_mask_error"
    assert "injected mask-helper failure" in on["count_fallback_reason"]
    assert dec_off.calls == 1 and dec_on.calls == 1  # legacy reused the SAME CHW


def test_forced_flag_fresh_import_env():
    code = r"""
import json, sys
sys.path.insert(0, SRC)
import numpy as np
from astropy.wcs import WCS
from zemosaic.core.zegrid import execution as zxe, photometric as zph, geometry as zg
assert zxe._REPROJECT_FORCE_FALLBACK is True
h = w = 32
src = WCS(naxis=2); src.wcs.ctype=['RA---TAN','DEC--TAN']; src.wcs.crpix=[16.5,16.5]
src.wcs.crval=[210.,54.]; src.wcs.cd=np.array([[-0.001,0],[0,0.001]]); src.array_shape=(h,w)
pat = WCS(src.to_header(relax=True)); pat.wcs.crpix=[16.87,16.21]; pat.array_shape=(h,w)
yy, xx = np.mgrid[0:h,0:w].astype(np.float32)
arr = np.stack([xx/w, yy/h, (xx+yy)/(h+w)], axis=-1).astype(np.float32)
f = zg.FrameDescriptor(frame_id=zg.FrameId('x'), source_path='x', shape_hw=(h,w),
                       wcs_header=src.to_header(relax=True).tostring())
res = zph._counts_worker((lambda _f: arr, f, pat.to_header(relax=True).tostring(), (h,w)))
print(json.dumps({'route': res['count_route'], 'reason': res['count_fallback_reason'],
                  'count': res['count'], 'path': res['reproject']['path'],
                  'fast_calls': res['reproject']['fast_calls']}))
assert res['count_route'] == 'legacy'
assert res['count_fallback_reason'] == 'forced_fallback'
assert res['count'] == 1024
assert res['reproject']['path'] == 'fallback' and res['reproject']['fast_calls'] == 0
""".replace("SRC", repr(SRC))
    env = dict(os.environ)
    env["ZEGRID_REPROJECT_FORCE_FALLBACK"] = "1"
    env["ZEGRID_COUNTS_GEOMETRIC"] = "1"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=env, timeout=120)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["route"] == "legacy"
    assert payload["reason"] == "forced_fallback"


# ---------------------------------------------------------------------------
# 5. structural C2/C4 exception parity (exact type + message)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("channels", [2, 4])
def test_structural_exception_parity(channels):
    arr = np.random.default_rng(7).normal(size=(32, 32, channels)).astype(np.float32)
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    with pytest.raises(CanonicalStackValidationError) as off_exc:
        _run(arr, src, pat, (32, 32), False)
    with pytest.raises(CanonicalStackValidationError) as on_exc:
        _run(arr, src, pat, (32, 32), True)
    assert str(on_exc.value) == str(off_exc.value)
    assert "not in {1, 3}" in str(on_exc.value)


# ---------------------------------------------------------------------------
# 6. empty source / invalid output shape
# ---------------------------------------------------------------------------
def test_empty_source_counts_parity():
    arr = np.zeros((0, 32, 3), dtype=np.float32)
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    off = _run(arr, src, pat, (32, 32), False)
    on = _run(arr, src, pat, (32, 32), True)
    assert off["count"] == on["count"] == 0


@pytest.mark.parametrize("out_shape", [(0, 32), (32, -1)])
def test_invalid_output_shape_exception_parity(out_shape):
    arr = _finite_rgb()
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    with pytest.raises(ValueError) as off_exc:
        _run(arr, src, pat, out_shape, False)
    with pytest.raises(ValueError) as on_exc:
        _run(arr, src, pat, out_shape, True)
    assert str(on_exc.value) == str(off_exc.value)


# ---------------------------------------------------------------------------
# 7. same-process stats sequencing (geom -> legacy -> geom) + all keys
# ---------------------------------------------------------------------------
def test_stats_not_contaminated_between_routes():
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    finite = _finite_rgb()
    nan = _finite_rgb()
    nan[2:5, 2:5, 1] = np.nan
    legacy_keys = {
        "count", "decode_s", "reproject_s", "prepare_s", "bbox_area",
        "bytes_reprojected", "rss_kib", "reproject",
    }
    r1 = _run(finite, src, pat, (32, 32), True)
    r2 = _run(nan, src, pat, (32, 32), True)
    r3 = _run(finite, src, pat, (32, 32), True)
    assert r1["count_route"] == "geometric"
    assert r2["count_route"] == "legacy" and r2["count_fallback_reason"] == "nonfinite_source"
    assert r3["count_route"] == "geometric"
    # geometric: native RGB accumulator is reset and stays empty (never forged)
    assert r1["reproject"]["path"] == "unused"
    assert r1["reproject"]["fast_calls"] == 0 and r1["reproject"]["fallback_calls"] == 0
    # legacy task records its OWN fast run, not the previous geometric task
    assert r2["reproject"]["path"] == "fast"
    assert r2["reproject"]["fast_calls"] == 1
    # third task is clean again (no contamination from the legacy task)
    assert r3["reproject"]["path"] == "unused" and r3["reproject"]["fast_calls"] == 0
    for res in (r1, r2, r3):
        assert legacy_keys <= set(res)
        assert "count_route" in res and "count_fallback_reason" in res


# ---------------------------------------------------------------------------
# 8. counts -> argmax reference -> min_common equality
# ---------------------------------------------------------------------------
def test_counts_reference_and_min_common_parity():
    src = _wcs((32, 32))
    canvas_wcs = _wcs((32, 32))
    canvas = zg.GlobalCanvas(
        canvas_id="t", wcs_header=canvas_wcs.to_header(relax=True).tostring(),
        width=32, height=32, resolution_deg=0.001,
    )
    specs = [
        ("a", _finite_rgb(), dict()),
        ("b", _finite_rgb(), dict(rot=40.0)),
        ("c", _finite_rgb(), dict()),
    ]
    off_counts, on_counts, frames = [], [], []
    for i, (name, arr, kw) in enumerate(specs):
        w = _wcs((32, 32), **kw)
        if name == "c":
            w = _wcs((32, 32), crpix=(16.5 + 7.0, 16.5 + 5.0))
        f = _frame(arr, w)
        frames.append(f)
        bbox = zph._footprint_bbox(f, canvas)
        hdr = zph._bbox_wcs_header(canvas, bbox)
        shape = (bbox[1] - bbox[0], bbox[3] - bbox[2])
        dec = DecodeCounter(arr)
        off = _run(arr, w, WCS(hdr), shape, False, dec)
        on = _run(arr, w, WCS(hdr), shape, True, dec)
        assert off["count"] == on["count"], name
        off_counts.append(off["count"])
        on_counts.append(on["count"])

    off_arr = np.asarray(off_counts, dtype=np.int64)
    on_arr = np.asarray(on_counts, dtype=np.int64)
    assert np.array_equal(off_arr, on_arr)

    def probe(counts):
        from zemosaic.core.canonical_stacking import CanonicalInputBatch
        return CanonicalInputBatch(
            images=np.empty((0,), dtype=np.float32),
            valid_mask=np.empty((0,), dtype=bool), original_mono=False,
            frame_valid_counts=counts, n_frames=len(counts),
            height=32, width=32, channels=3, original_ndim=3,
            original_shape=(32, 32, 3),
        )

    assert select_canonical_reference(probe(off_arr)) == select_canonical_reference(probe(on_arr))
    for i in range(len(off_arr)):
        for j in range(len(off_arr)):
            assert _compute_min_common(int(off_arr[i]), int(off_arr[j])) == _compute_min_common(
                int(on_arr[i]), int(on_arr[j])
            )


# ---------------------------------------------------------------------------
# 10. gauge instrumentation persists the per-frame fallback-reason histogram
# ---------------------------------------------------------------------------
def test_gauge_instrumentation_fallback_reason_histogram(monkeypatch):
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.87, 32.21))
    finite = _finite_rgb()
    nan = _finite_rgb()
    nan[2:5, 2:5, 1] = np.nan

    geometric = _run(finite, src, pat, (32, 32), True)
    gate_legacy = _run(nan, src, pat, (32, 32), True)

    def boom(*a, **k):
        raise RuntimeError("injected mask-helper failure")

    monkeypatch.setattr(zxe, "geometric_support_mask", boom)
    mask_error = _run(finite, src, pat, (32, 32), True)

    assert geometric["count_route"] == "geometric"
    assert gate_legacy["count_route"] == "legacy"
    assert mask_error["count_route"] == "fallback_after_mask_error"

    instr = zph._gauge_instrumentation(
        n=3, ref_idx=0,
        ref_timing={"reproject_s": 0.0, "normalize_s": 0.0, "weight_s": 0.0,
                    "total_s": 0.0, "area_px": 0, "bytes_reprojected": 0},
        count_results=[geometric, gate_legacy, mask_error],
        pair_results=[], prefiltered_pairs=[], counts_meta={}, pairs_meta={},
        rss_start_kib=0, rss_end_kib=0, wall_s=0.0,
        prefilter=False, dedup_reference=False, bounded=False, chunk_px=1024,
    )
    counts = instr["counts"]
    assert counts["routes"] == {
        "fallback_after_mask_error": 1, "geometric": 1, "legacy": 1,
    }
    assert counts["fallback_reasons"] == {
        "RuntimeError: injected mask-helper failure": 1,
        "nonfinite_source": 1,
    }
    # the successful geometric route has reason None -> NOT in the histogram
    assert None not in counts["fallback_reasons"]

    # historical counters keep their exact meaning
    area = 32 * 32
    assert counts["bytes_reprojected"] == 3 * area * 3 * 4  # logical 3ch RGB
    assert counts["bytes_reprojected_actual"] == area * 8 + area * 12 + area * 12
    assert counts["logical_RGB_bytes"] == 3 * area * 3 * 4
    assert counts["bytes_rgb_avoided"] == area * 3 * 4

    # no array payload / traceback is retained in the instrumentation
    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(k)
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        else:
            assert not isinstance(obj, np.ndarray)

    walk(instr)
    json.dumps(instr)  # JSON-serialisable scalars only


def test_gauge_instrumentation_absent_reason_is_tolerated():
    # Historical/legacy result dicts (no "count_fallback_reason") must not crash
    # the aggregate or invent a reason entry.
    legacy = {
        "count": 4, "decode_s": 0.0, "reproject_s": 0.0, "prepare_s": 0.0,
        "bbox_area": 4, "bytes_reprojected": 48, "rss_kib": 1,
        "reproject": {"path": "fast", "fast_calls": 1, "fallback_calls": 0,
                        "fast_seconds": 0.0, "fallback_seconds": 0.0,
                        "fallback_reason": None},
    }
    instr = zph._gauge_instrumentation(
        n=1, ref_idx=0,
        ref_timing={"reproject_s": 0.0, "normalize_s": 0.0, "weight_s": 0.0,
                    "total_s": 0.0, "area_px": 0, "bytes_reprojected": 0},
        count_results=[legacy], pair_results=[], prefiltered_pairs=[],
        counts_meta={}, pairs_meta={}, rss_start_kib=0, rss_end_kib=0,
        wall_s=0.0, prefilter=False, dedup_reference=False, bounded=False,
        chunk_px=1024,
    )
    counts = instr["counts"]
    assert counts["routes"] == {"unknown": 1}
    assert counts["fallback_reasons"] == {}


# ---------------------------------------------------------------------------
# 11. fresh-process ZEGRID_COUNTS_GEOMETRIC=0 opt-out (rollback path)
# ---------------------------------------------------------------------------
def test_counts_geometric_optout_fresh_process():
    code = r"""
import json, sys
sys.path.insert(0, SRC)
import numpy as np
from astropy.wcs import WCS
from zemosaic.core.zegrid import execution as zxe, photometric as zph, geometry as zg
assert zph._COUNTS_GEOMETRIC == '0'
assert zph._counts_geometric_enabled() is False
h = w = 32
src = WCS(naxis=2); src.wcs.ctype=['RA---TAN','DEC--TAN']; src.wcs.crpix=[16.5,16.5]
src.wcs.crval=[210.,54.]; src.wcs.cd=np.array([[-0.001,0],[0,0.001]]); src.array_shape=(h,w)
pat = WCS(src.to_header(relax=True)); pat.wcs.crpix=[16.87,16.21]; pat.array_shape=(h,w)
yy, xx = np.mgrid[0:h,0:w].astype(np.float32)
arr = np.stack([xx/w, yy/h, (xx+yy)/(h+w)], axis=-1).astype(np.float32)
calls = {'n': 0}
def decode(_f):
    calls['n'] += 1
    if calls['n'] > 1:
        raise AssertionError('decode called more than once')
    return arr
f = zg.FrameDescriptor(frame_id=zg.FrameId('x'), source_path='x', shape_hw=(h,w),
                       wcs_header=src.to_header(relax=True).tostring())
res = zph._counts_worker((decode, f, pat.to_header(relax=True).tostring(), (h,w)))
print(json.dumps({'route': res['count_route'], 'reason': res['count_fallback_reason'],
                  'count': res['count'], 'path': res['reproject']['path'],
                  'fast_calls': res['reproject']['fast_calls'],
                  'decode_calls': calls['n']}))
assert res['count_route'] == 'legacy'
assert res['count_fallback_reason'] == 'switch_off'
assert res['count'] == 1024
assert res['reproject']['path'] == 'fast' and res['reproject']['fast_calls'] == 1
assert calls['n'] == 1
""".replace("SRC", repr(SRC))
    env = dict(os.environ)
    env["ZEGRID_COUNTS_GEOMETRIC"] = "0"
    env.pop("ZEGRID_REPROJECT_FORCE_FALLBACK", None)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env=env, timeout=120)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload == {"route": "legacy", "reason": "switch_off", "count": 1024,
                       "path": "fast", "fast_calls": 1, "decode_calls": 1}


# ---------------------------------------------------------------------------
# 9. frozen counts memory model constants are untouched (B4)
# ---------------------------------------------------------------------------
def test_counts_memory_model_constants_unchanged():
    peaks = zph._gauge_phase_peaks(
        source_px=1000, bbox_px=500, tile_px=100,
        normalization="linear_fit", weighting="noise_variance", strict=False,
    )
    assert peaks["decode"] == 24 * 1000
    assert peaks["counts_reproject"] == 12 * 1000 + 24 * 1000 + 96 * 500
    assert peaks["counts_prepare"] == 12 * 1000 + 40 * 500
    assert zph._GAUGE_REPROJECT_WORK_BYTES_PER_PX == 96
    assert zph._GAUGE_COUNTS_PREPARE_BYTES_PER_PX == 40
    model = {
        "components": {"process_baseline_bytes": 123456},
        "phase_peaks": {
            "decode": {"added_bytes": peaks["decode"]},
            "counts_reproject": {"added_bytes": peaks["counts_reproject"]},
            "counts_prepare": {"added_bytes": peaks["counts_prepare"]},
        },
    }
    assert zph.gauge_counts_footprint_bytes(model) == 123456 + peaks["counts_reproject"]
