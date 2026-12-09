"""ZM-PHOTO-GPU-COORDS-ONCE-P5 — one coords H2D per photometry pair (LEASE).

Bounded, fail-closed tests for the pair lease:

* the ``map_stack_fn`` seam is BIT-EXACT to the per-channel ``map_fn`` path on
  five geometries plus the RECORDED real M106 canvas header;
* the owner retains coords PER LEASED SLOT only: two pairs => two coords uploads
  and six requests, and every P3 request/sample count keeps its meaning;
* a stale/malformed lease or a shape that does not match the retained coords is
  REFUSED (never served), the slot is quarantined, the circuit opens and the
  pair falls back to the CPU on the same decoded CHW;
* a successful lease returns its slot (no capacity leak);
* the VRAM refund lowers ``K`` deterministically and ``K=1`` retains nothing,
  with ``device_bound_bytes`` kept honest;
* ``channels != 3`` is refused as ``unsupported_channels``.

No M106 run, no Windows, no benchmark. The only CUDA path exercised is a STUB
``cupy`` module (deterministic clock) plus an optional real-device smoke that
skips on a CPU-only host.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import weakref

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from astropy.wcs import WCS  # noqa: E402
from multiprocessing import shared_memory as shm  # noqa: E402
from scipy.ndimage import map_coordinates as scipy_map  # noqa: E402

from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
M106_GEOMETRY = os.path.join(REPO, "docs", "refactor", "zegrid_r0", "M106_geometry.json")


@pytest.fixture(autouse=True)
def _detach_client():
    yield
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# helpers (deterministic, no handwritten science)
# ---------------------------------------------------------------------------
def _wcs(shape, crpix=(16.5, 16.5), *, rot=0.0, flip=False, mode="cd"):
    th = np.deg2rad(rot)
    s = 0.001 * (-1.0 if flip else 1.0)
    rotm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cd = rotm @ np.array([[-s, 0.0], [0.0, s]])
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [float(crpix[0]), float(crpix[1])]
    w.wcs.crval = [210.0, 54.0]
    if mode == "pc":
        w.wcs.pc = cd / s
        w.wcs.cdelt = [s, s]
    else:
        w.wcs.cd = cd
    w.array_shape = (int(shape[0]), int(shape[1]))
    return w


def _chw(h=32, w=32, seed=11):
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.normal(1.0, 0.2, size=(3, h, w)).astype(np.float32))


GEOMETRIES = [
    ("plain_cd", dict(), (32, 32), (32.87, 32.21)),
    ("pc_cdelt", dict(mode="pc"), (32, 32), (32.33, 32.81)),
    ("rot_flip", dict(rot=33.0, flip=True), (32, 32), (32.71, 32.13)),
    ("border", dict(), (33, 33), (33.5, 33.5)),
    ("zero_overlap", dict(), (32, 32), (132.5, 132.5)),
]


def _planes_of(src, coords, order=1, mode="constant", cval=np.nan):
    """Reference adapter: ONE fresh plane per channel, exactly what ``map_fn``
    would return for that channel (streamed, never a (C, n_out) stack)."""
    for ch in range(src.shape[0]):
        yield scipy_map(src[ch], coords, order=order, mode=mode, cval=cval)


# ---------------------------------------------------------------------------
# 1. the map_stack_fn seam is bit-exact and additive
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name,kw,patch_shape,patch_crpix", GEOMETRIES)
def test_stack_seam_is_bitwise_identical_to_the_channel_seam(
        name, kw, patch_shape, patch_crpix):
    src = _wcs((32, 32), **kw)
    pat = _wcs(patch_shape, patch_crpix)
    chw = _chw()
    ref_out, ref_geom = zxe.reproject_cropped_fast(
        chw, src, pat, patch_shape, map_fn=scipy_map
    )
    stk_out, stk_geom = zxe.reproject_cropped_fast(
        chw, src, pat, patch_shape, map_stack_fn=_planes_of
    )
    assert np.array_equal(stk_out, ref_out, equal_nan=True), name
    assert np.array_equal(stk_geom, ref_geom), name
    # and the product path end-to-end agrees too (same science entry point)
    prod_out, prod_geom = zxe.reproject_cropped(chw, src, pat, patch_shape)
    assert np.array_equal(stk_out, prod_out, equal_nan=True), name
    assert np.array_equal(stk_geom, prod_geom), name


def test_stack_seam_is_bitwise_identical_on_the_recorded_m106_header():
    """REAL recorded M106 canvas WCS as the PATCH side (header-only fixture).

    The source WCS is a synthetic TAN frame at the recorded pixel scale
    (0.0006588 deg/px): this exercises a real declination/rotation/scale pair of
    the actual run, not a toy square. No FITS pixel data is read (none recorded).
    """
    with open(M106_GEOMETRY, encoding="utf-8") as fh:
        geo = json.load(fh)
    pat = WCS(geo["canvas"]["wcs_header"])
    pat.array_shape = (int(geo["canvas"]["height"]), int(geo["canvas"]["width"]))
    h, w = int(geo["median_source_height"]), int(geo["median_source_width"])
    src = WCS(naxis=2)
    src.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src.wcs.crpix = [w / 2.0, h / 2.0]
    src.wcs.crval = [float(pat.wcs.crval[0]), float(pat.wcs.crval[1])]
    src.wcs.cd = np.array([[-0.00065879319508451, 0.0],
                           [0.0, 0.00065879319508451]])
    src.array_shape = (h, w)
    patch_shape = (int(geo["canvas"]["height"]), int(geo["canvas"]["width"]))
    # a REAL canvas window around the recorded reference point: the patch grid
    # is the real 2403x3278 canvas, the output is a 96x128 sub-window.
    cy, cx = int(round(pat.wcs.crpix[1])), int(round(pat.wcs.crpix[0]))
    window = (cy - 48, cy + 48, cx - 64, cx + 64)
    chw = _chw(h, w, seed=3)
    ref_out, ref_geom = zxe.reproject_cropped_fast(
        chw, src, pat, patch_shape, window=window)
    stk_out, stk_geom = zxe.reproject_cropped_fast(
        chw, src, pat, patch_shape, window=window, map_stack_fn=_planes_of
    )
    assert np.array_equal(stk_out, ref_out, equal_nan=True)
    assert np.array_equal(stk_geom, ref_geom)
    assert np.isfinite(stk_out).any(), "the fixture must actually overlap"


def test_planes_are_fresh_caller_mutable_and_closed():
    """The seam hands the product its OWN plane per channel (no shared buffer)."""
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.4, 32.6))
    chw = _chw(seed=5)
    runs = []
    closed = []

    def _recording_planes(src_arr, coords, order=1, mode="constant", cval=np.nan):
        handed = []
        runs.append(handed)

        class _Track:
            def __init__(self):
                self._gen = _planes_of(src_arr, coords, order=order, mode=mode,
                                       cval=cval)

            def __iter__(self):
                return self

            def __next__(self):
                plane = next(self._gen)
                handed.append(plane)
                return plane

            def close(self):
                closed.append(True)
                self._gen.close()

        return _Track()

    out1, _ = zxe.reproject_cropped_fast(chw, src, pat, (32, 32),
                                         map_stack_fn=_recording_planes)
    out2, _ = zxe.reproject_cropped_fast(chw, src, pat, (32, 32),
                                         map_stack_fn=_recording_planes)
    assert len(runs) == 2 and all(len(r) == 3 for r in runs)
    assert closed == [True, True], "the adapter iterator is always closed"
    for handed in runs:
        assert len({id(p) for p in handed}) == 3, "one fresh plane per channel"
        assert all(p.flags.writeable and p.ndim == 1 for p in handed)
        assert not np.shares_memory(handed[0], out1)
    assert out1 is not out2


def test_stack_seam_fails_closed_on_a_wrong_contract():
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.4, 32.6))
    chw = _chw(seed=6)

    def _not_an_iterator(src_arr, coords, **k):
        return np.zeros((3, coords.shape[1]), dtype=np.float64)

    def _wrong_dtype(src_arr, coords, **k):
        for _ in range(3):
            yield np.zeros(coords.shape[1], dtype=np.float32)

    def _wrong_shape(src_arr, coords, **k):
        for _ in range(3):
            yield np.zeros(8, dtype=np.float64)

    def _too_few(src_arr, coords, **k):
        yield np.zeros(coords.shape[1], dtype=np.float64)

    for adapter in (_not_an_iterator, _wrong_dtype, _wrong_shape, _too_few):
        with pytest.raises(ValueError):
            zxe.reproject_cropped_fast(chw, src, pat, (32, 32),
                                       map_stack_fn=adapter)


# ---------------------------------------------------------------------------
# 2. owner-side lease policy (pure, no CuPy)
# ---------------------------------------------------------------------------
def test_lease_uploads_once_per_pair_and_reuses_twice():
    lease = zgph._OwnerCoordsLease(slots=2, max_area_px=64, max_src_px=64)
    uploads = []

    def _upload():
        uploads.append(1)
        return object()

    # 2 pairs on 2 slots = 6 requests, 2 uploads TOTAL
    for slot in (0, 1):
        d0, up0 = lease.resolve(slot=slot, lease_word=-7, a=16, sh=8, sw=8,
                                upload=_upload)
        assert up0 is True
        for _ in range(2):
            d, up = lease.resolve(slot=slot, lease_word=7, a=16, sh=8, sw=8,
                                  upload=_upload)
            assert up is False and d is d0
    assert len(uploads) == 2
    assert lease.uploads == 2 and lease.reused == 4
    assert lease.retained_slots() == 2
    # EXACT live bytes: 16*a per entry (a=16 here, not A_max=64)
    assert lease.retained_bytes() == 2 * 16 * 16


def test_lease_upload_peak_is_one_array_above_the_retained_set():
    """M1 repro: a replacement allocates while the pool may still hold the old
    block, so the DEVICE peak is one array above the retained entries."""
    lease = zgph._OwnerCoordsLease(slots=2, max_area_px=64, max_src_px=64)
    lease.resolve(slot=0, lease_word=-1, a=16, sh=8, sw=8, upload=lambda: "A0")
    seen = []

    def _upload():
        # observed DURING the second slot's upload: slot 0 is still retained
        seen.append((lease.retained_slots(), lease.retained_bytes()))
        return "B0"

    lease.resolve(slot=1, lease_word=-2, a=16, sh=8, sw=8, upload=_upload)
    assert seen == [(1, 16 * 16)], "one retained entry + this new array in flight"
    assert lease.retained_slots() == 2
    # and a REPLACEMENT of slot 0 drops its old entry before uploading: during
    # that upload the cache holds only slot 1 (the new array is the extra one)
    seen2 = []
    lease.resolve(slot=0, lease_word=-3, a=16, sh=8, sw=8,
                  upload=lambda: seen2.append(lease.retained_slots()) or "A1")
    assert seen2 == [1]


def test_lease_fails_closed_on_stale_or_malformed_requests():
    lease = zgph._OwnerCoordsLease(slots=1, max_area_px=64, max_src_px=64)
    lease.resolve(slot=0, lease_word=-3, a=16, sh=8, sw=8, upload=lambda: "A")
    # 1) reuse of a DIFFERENT lease id on the same slot
    with pytest.raises(zgph._CoordsLeaseError) as exc:
        lease.resolve(slot=0, lease_word=4, a=16, sh=8, sw=8, upload=lambda: "B")
    assert exc.value.code == zgph._ERR_COORDS
    # the stale entry was DROPPED: the next reuse of lease 3 cannot be served
    with pytest.raises(zgph._CoordsLeaseError):
        lease.resolve(slot=0, lease_word=3, a=16, sh=8, sw=8, upload=lambda: "C")
    # 2) a changed shape inside the same lease
    lease.resolve(slot=0, lease_word=-3, a=16, sh=8, sw=8, upload=lambda: "A")
    with pytest.raises(zgph._CoordsLeaseError):
        lease.resolve(slot=0, lease_word=3, a=8, sh=8, sw=8, upload=lambda: "D")
    # 3) malformed words / shape / slot never become "reuse"
    for kwargs in (
        dict(slot=0, lease_word=0, a=16, sh=8, sw=8),
        dict(slot=0, lease_word=3, a=-1, sh=8, sw=8),
        dict(slot=0, lease_word=3, a=65, sh=8, sw=8),
        dict(slot=0, lease_word=3, a=16, sh=0, sw=8),
        dict(slot=0, lease_word=3, a=16, sh=9, sw=9),
        dict(slot=1, lease_word=3, a=16, sh=8, sw=8),
    ):
        with pytest.raises(zgph._CoordsLeaseError):
            lease.resolve(upload=lambda: "X", **kwargs)


# ---------------------------------------------------------------------------
# 3. client lease: one coords write per pair, slot returned on success
# ---------------------------------------------------------------------------
def _client_payload(slots=2, max_src=64, max_area=64):
    ctx = mp.get_context("spawn")
    token = f"lease_{os.getpid()}_{id(object())}"
    segs = []
    for suffix, size in (
        ("meta", slots * zgph._META_LEN * 4),
        ("src", slots * max_src * 8),
        ("coords", slots * 2 * max_area * 8),
        ("out", slots * max_area * 8),
        ("ctl", zgph._CTL_LEN * 4),
    ):
        segs.append(shm.SharedMemory(name=f"{token}_{suffix}", create=True,
                                     size=size))
    free_q = ctx.Queue()
    for i in range(slots):
        free_q.put(i)
    payload = {
        "slots": slots,
        "max_src_px": max_src,
        "max_area_px": max_area,
        "meta_name": segs[0].name,
        "src_name": segs[1].name,
        "coords_name": segs[2].name,
        "out_name": segs[3].name,
        "ctl_name": segs[4].name,
        "ev_req": [ctx.Event() for _ in range(slots)],
        "ev_done": [ctx.Event() for _ in range(slots)],
        "free_q": free_q,
        "req_q": ctx.Queue(),
        "stop": ctx.Event(),
    }
    return payload, segs


def _close_segs(segs):
    for seg in segs:
        try:
            seg.close()
            seg.unlink()
        except Exception:  # noqa: BLE001
            pass


def _fake_owner_thread(payload, meta_view, out_view, serve=3, value=2.5):
    """Serve the first ``serve`` requests, then go silent (timeout shape)."""
    stop = threading.Event()

    def _run():
        served = 0
        while not stop.is_set():
            try:
                slot = payload["req_q"].get(timeout=0.2)
            except Exception:  # noqa: BLE001
                continue
            if served >= serve:
                continue  # silent: the client must time out and quarantine
            out_view[slot, :] = value + served
            gen = meta_view[slot, zgph._M_GEN]
            state = served
            meta_view[slot, zgph._M_STATE] = zgph._ST_DONE
            assert gen >= 1 and state >= 0
            payload["ev_done"][slot].set()
            served += 1

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    return th, stop


def test_client_lease_writes_coords_once_and_returns_the_slot():
    payload, segs = _client_payload(slots=1)
    meta = np.ndarray((1, zgph._META_LEN), dtype=np.int32, buffer=segs[0].buf)
    out = np.ndarray((1, 64), dtype=np.float64, buffer=segs[3].buf)
    _th, stop = _fake_owner_thread(payload, meta, out, serve=6)
    try:
        client = zgph._Client(payload)
        chw = _chw(8, 8)
        coords = np.zeros((2, 16), dtype=np.float64)
        for _pair in range(2):
            planes = list(client.map_channels(chw, coords))
            assert len(planes) == 3
            for plane in planes:
                assert plane.shape == (16,) and plane.dtype == np.float64
                assert np.all(np.isfinite(plane))
            assert client.free_q.qsize() == 1, "the slot must come back"
            assert int(meta[0, zgph._M_STATE]) == zgph._ST_EMPTY
        stats = client.pop_call_stats()
        assert len(stats) == 6, "3 samples per pair (P3 semantics)"
        assert [s["coords_upload"] for s in stats] == [
            True, False, False, True, False, False
        ]
        assert [s["out_px"] for s in stats] == [16] * 6
        leases = [s["lease"] for s in stats]
        assert leases[0] < 0 and leases[1] == -leases[0] and leases[2] == leases[1]
        assert leases[3] < 0 and abs(leases[3]) != abs(leases[0])
        client.close()
    finally:
        stop.set()
        _close_segs(segs)


def test_client_lease_mid_pair_timeout_quarantines_and_opens_the_circuit(
        monkeypatch):
    monkeypatch.setattr(zgph, "DONE_TIMEOUT_S", 0.05)
    payload, segs = _client_payload(slots=1)
    meta = np.ndarray((1, zgph._META_LEN), dtype=np.int32, buffer=segs[0].buf)
    out = np.ndarray((1, 64), dtype=np.float64, buffer=segs[3].buf)
    # channel 1 is served, then the owner goes silent: the pair fails mid-lease
    _th, stop = _fake_owner_thread(payload, meta, out, serve=1)
    try:
        client = zgph._Client(payload)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            list(client.map_channels(_chw(8, 8), np.zeros((2, 16))))
        assert exc.value.reason == "owner_timeout"
        assert client.circuit_open() is True
        assert client.free_q.empty(), "a quarantined slot is never returned"
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc2:
            list(client.map_channels(_chw(8, 8), np.zeros((2, 16))))
        assert exc2.value.reason == "circuit_open"
        client.close()
    finally:
        stop.set()
        _close_segs(segs)


def test_client_lease_refuses_unsupported_channels_before_touching_a_slot():
    payload, segs = _client_payload(slots=1)
    try:
        client = zgph._Client(payload)
        chw4 = np.zeros((4, 8, 8), dtype=np.float64)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            list(client.map_channels(chw4, np.zeros((2, 16))))
        assert exc.value.reason == "unsupported_channels"
        assert client.free_q.qsize() == 1  # no lease was taken
        assert zgph.bounded_reason(exc.value) == "unsupported_channels"
        client.close()
    finally:
        _close_segs(segs)


def test_client_lease_reports_an_owner_coords_refusal_as_coords_missing(
        monkeypatch):
    """A stale lease is a REFUSAL: _ST_ERR + _ERR_COORDS, never served values."""
    monkeypatch.setattr(zgph, "DONE_TIMEOUT_S", 0.5)
    payload, segs = _client_payload(slots=1)
    meta = np.ndarray((1, zgph._META_LEN), dtype=np.int32, buffer=segs[0].buf)

    stop = threading.Event()

    def _refusing_owner():
        while not stop.is_set():
            try:
                slot = payload["req_q"].get(timeout=0.2)
            except Exception:  # noqa: BLE001
                continue
            meta[slot, zgph._M_ERR] = zgph._ERR_COORDS
            meta[slot, zgph._M_STATE] = zgph._ST_ERR
            payload["ev_done"][slot].set()

    th = threading.Thread(target=_refusing_owner, daemon=True)
    th.start()
    try:
        client = zgph._Client(payload)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            list(client.map_channels(_chw(8, 8), np.zeros((2, 16))))
        assert exc.value.reason == "coords_missing"
        assert zgph.bounded_reason(exc.value) == "coords_missing"
        assert client.circuit_open() is True
        assert client.free_q.empty()
        client.close()
    finally:
        stop.set()
        _close_segs(segs)


# ---------------------------------------------------------------------------
# 3b. M2: no slot is ever lost silently (allocation + post-submit failures)
# ---------------------------------------------------------------------------
def test_map_channels_prologue_memoryerror_keeps_the_slot(monkeypatch):
    """A failure BEFORE the acquire must not cost capacity."""
    payload, segs = _client_payload(slots=1)
    real_contig = np.ascontiguousarray

    def _boom(*a, **k):
        raise MemoryError("injected")

    chw = _chw(8, 8)
    coords = np.zeros((2, 16))
    try:
        client = zgph._Client(payload)
        monkeypatch.setattr(zgph.np, "ascontiguousarray", _boom)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            list(client.map_channels(chw, coords))
        assert exc.value.reason == "out_of_memory"
        assert zgph.bounded_reason(exc.value) == "out_of_memory"
        # nothing was taken: the slot is still free and the circuit is CLOSED
        assert client.free_q.qsize() == 1
        assert client.circuit_open() is False
        monkeypatch.setattr(zgph.np, "ascontiguousarray", real_contig)
        assert client.free_q.qsize() == 1
        client.close()
    finally:
        _close_segs(segs)


def test_map_channels_plane_allocation_failure_quarantines_the_lease(
        monkeypatch):
    """A plane allocation fails AFTER the acquire: quarantine, never lost."""
    payload, segs = _client_payload(slots=1)
    real_empty = np.empty

    def _boom(*a, **k):
        raise MemoryError("injected")

    chw = _chw(8, 8)
    coords = np.zeros((2, 16))
    try:
        client = zgph._Client(payload)
        monkeypatch.setattr(zgph.np, "empty", _boom)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            list(client.map_channels(chw, coords))
        assert exc.value.reason == "out_of_memory"
        assert client.free_q.empty(), "a half-leased slot is never returned"
        assert client.circuit_open() is True
        monkeypatch.setattr(zgph.np, "empty", real_empty)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc2:
            list(client.map_channels(chw, coords))
        assert exc2.value.reason == "circuit_open"
        client.close()
    finally:
        _close_segs(segs)


def test_map_channels_post_submit_failure_quarantines_and_opens_the_circuit(
        monkeypatch):
    """A failure while copying a served plane out must not lose the slot."""
    payload, segs = _client_payload(slots=1)
    meta = np.ndarray((1, zgph._META_LEN), dtype=np.int32, buffer=segs[0].buf)
    out = np.ndarray((1, 64), dtype=np.float64, buffer=segs[3].buf)
    _th, stop = _fake_owner_thread(payload, meta, out, serve=6)
    real_copyto = np.copyto
    calls = {"n": 0}

    def _flaky_copyto(dst, src, *a, **k):
        calls["n"] += 1
        if calls["n"] == 2:  # second channel: after its request was served
            raise RuntimeError("copy failed")
        return real_copyto(dst, src, *a, **k)

    try:
        client = zgph._Client(payload)
        monkeypatch.setattr(zgph.np, "copyto", _flaky_copyto)
        with pytest.raises(RuntimeError):
            list(client.map_channels(_chw(8, 8), np.zeros((2, 16))))
        # the slot is NOT returned and the circuit is open: a later pair goes to
        # the CPU with a bounded reason instead of waiting for a lost slot
        assert client.free_q.empty()
        assert client.circuit_open() is True
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            list(client.map_channels(_chw(8, 8), np.zeros((2, 16))))
        assert exc.value.reason == "circuit_open"
        client.close()
    finally:
        stop.set()
        _close_segs(segs)


def test_early_close_after_one_plane_quarantines_instead_of_losing_the_slot():
    """`GeneratorExit` mid-lease (product post-process error) is fail-closed."""
    payload, segs = _client_payload(slots=1)
    meta = np.ndarray((1, zgph._META_LEN), dtype=np.int32, buffer=segs[0].buf)
    out = np.ndarray((1, 64), dtype=np.float64, buffer=segs[3].buf)
    _th, stop = _fake_owner_thread(payload, meta, out, serve=6)
    try:
        client = zgph._Client(payload)
        lease = client.map_channels(_chw(8, 8), np.zeros((2, 16)))
        first = next(lease)
        assert first.shape == (16,)
        lease.close()
        assert client.free_q.empty(), "an incomplete lease never returns its slot"
        assert client.circuit_open() is True
        client.close()
    finally:
        stop.set()
        _close_segs(segs)


# ---------------------------------------------------------------------------
# 4. real owner loop with a STUB cupy: 2 pairs, 2 coords uploads, 6 requests
# ---------------------------------------------------------------------------
_OWNER_STUB_LEASE = r'''
import json, os, sys, threading, types
import numpy as np
sys.path.insert(0, {src!r})
from multiprocessing import shared_memory as shm
import multiprocessing as mp
from scipy.ndimage import map_coordinates as scipy_map
from zemosaic.core.zegrid import gpu_photometry as zgph

H2D_SRC_S = 0.010
H2D_COORDS_S = 0.020
KERNEL_S = 0.500
COPY_S = 0.030


class Clock:
    t = 0.0


def perf_counter():
    return Clock.t


zgph.time = types.SimpleNamespace(perf_counter=perf_counter)


class Ev:
    def __init__(self):
        self.stamp = None

    def record(self):
        self.stamp = Clock.t

    def elapsed_time(self, other):
        if self.stamp is None or other.stamp is None:
            raise RuntimeError("event not recorded")
        return float(other.stamp - self.stamp) * 1000.0


class Runtime:
    def getDeviceProperties(self, i):
        return {{"name": "STUB GPU", "pciBusID": "0000:01:00.0"}}

    def getDevice(self):
        return 0

    def getDeviceCount(self):
        return 1

    def memGetInfo(self):
        return (2 ** 31, 2 ** 31)

    def deviceGetPCIBusId(self, i):
        return "0000:01:00.0"


COUNTS = {{"src": 0, "coords": 0}}


def asarray(a):
    arr = np.asarray(a)
    if arr.ndim == 2 and arr.shape[0] == 2:
        COUNTS["coords"] += 1
        Clock.t += H2D_COORDS_S
    else:
        COUNTS["src"] += 1
        Clock.t += H2D_SRC_S
    return np.array(arr, copy=True)


def asnumpy(a):
    Clock.t += COPY_S
    return np.array(a, copy=True)


def gmap(a, c, order=1, mode="constant", cval=np.nan):
    Clock.t += KERNEL_S
    return scipy_map(np.asarray(a), np.asarray(c), order=order, mode=mode, cval=cval)


cupy = types.ModuleType("cupy")
cupy.__version__ = "stub"
cupy.cuda = types.SimpleNamespace(runtime=Runtime(), Event=Ev)
cupy.asarray = asarray
cupy.asnumpy = asnumpy
cupyx = types.ModuleType("cupyx")
cupyx_scipy = types.ModuleType("cupyx.scipy")
cupyx_ndimage = types.ModuleType("cupyx.scipy.ndimage")
cupyx_ndimage.map_coordinates = gmap
sys.modules["cupy"] = cupy
sys.modules["cupyx"] = cupyx
sys.modules["cupyx.scipy"] = cupyx_scipy
sys.modules["cupyx.scipy.ndimage"] = cupyx_ndimage

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, 64, 64
token = "leasestub_%d" % os.getpid()
segs = []
for name, size in (
    ("meta", slots * zgph._META_LEN * 4),
    ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8),
    ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4),
    ("stats", zgph.OWNER_STATS_BYTES),
):
    segs.append(shm.SharedMemory(name="%s_%s" % (token, name), create=True,
                                 size=size))
free_q = ctx.Queue()
free_q.put(0)
payload = {{
    "slots": slots,
    "max_src_px": max_src,
    "max_area_px": max_area,
    "meta_name": segs[0].name,
    "src_name": segs[1].name,
    "coords_name": segs[2].name,
    "out_name": segs[3].name,
    "ctl_name": segs[4].name,
    "stats_name": segs[5].name,
    "ev_req": [ctx.Event()],
    "ev_done": [ctx.Event()],
    "free_q": free_q,
    "req_q": ctx.Queue(),
    "stop": ctx.Event(),
}}
ready = ctx.Queue()
owner = threading.Thread(target=zgph._owner_main,
                         args=(payload, {{"uuid": None, "pci_bus_id": None}}, ready),
                         daemon=True)
owner.start()
ready.get(timeout=30)
client = zgph._Client(payload)

rng = np.random.default_rng(42)
planes = []
coords = np.stack([np.linspace(0.0, 7.0, 16), np.linspace(0.0, 7.0, 16)]).astype(np.float64)
results = []
for pair in range(2):
    chw = rng.normal(1.0, 0.1, size=(3, 8, 8))
    values = np.stack(list(client.map_channels(chw, coords)))
    results.append(values.tolist())
    planes.append(chw.tolist())

payload["stop"].set()
payload["req_q"].put(-1)
owner.join(30)
stats_view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64, buffer=segs[5].buf)
out = {{
    "owner_alive": owner.is_alive(),
    "counts": COUNTS,
    "results": results,
    "planes": planes,
    "stats": zgph.read_owner_stats(stats_view),
}}
client.close()
for s in segs:
    try:
        s.close()
        s.unlink()
    except Exception:
        pass
print(json.dumps(out))
'''


def test_owner_lease_two_pairs_two_coords_uploads_six_requests(tmp_path):
    """End-to-end owner loop (stub CUDA): 2 pairs => 2 uploads, 6 requests.

    Asserts the values are bit-identical to a plain scipy interpolation of the
    same planes/coords, so "coords sent once" never costs a number.
    """
    path = tmp_path / "owner_lease_stub.py"
    path.write_text(_OWNER_STUB_LEASE.format(src=SRC), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["owner_alive"] is False
    # the ONLY coords transfer claim: two pairs, two `cp.asarray(coords)`
    assert payload["counts"]["coords"] == 2
    assert payload["counts"]["src"] == 6
    stats = payload["stats"]
    assert stats["available"] is True and stats["owner_attached"] is True
    assert stats["requests_done"] == 6
    assert stats["requests_failed"] == 0
    assert stats["timed_requests"] == 6
    assert stats["coords_uploads"] == 2
    assert stats["coords_reused"] == 4
    # LIVE retention gauge: one slot entry of 16*a (a=16) is what the owner holds
    assert stats["coords_cache_slots"] == 1
    assert stats["coords_cache_bytes"] == 16 * 16
    assert stats["h2d_coords_s"]["sum"] == pytest.approx(2 * 0.020, abs=1e-9)
    assert stats["h2d_src_s"]["sum"] == pytest.approx(6 * 0.010, abs=1e-9)
    assert stats["kernel_ms"]["sum"] == pytest.approx(6 * 500.0, abs=1e-9)

    coords = np.stack([np.linspace(0.0, 7.0, 16), np.linspace(0.0, 7.0, 16)])
    for plane, got in zip(payload["planes"], payload["results"]):
        plane = np.asarray(plane, dtype=np.float64)
        expect = np.stack([scipy_map(plane[ch], coords, order=1,
                                     mode="constant", cval=np.nan)
                           for ch in range(3)])
        np.testing.assert_array_equal(np.asarray(got), expect)


# ---------------------------------------------------------------------------
# 4b. host-memory lifetime: ONE float64 plane alive, never a 3-plane stack
# ---------------------------------------------------------------------------
class _AllocSpy:
    """`np.empty` spy: tracks 1-D float64 allocations (the pair planes).

    Records, for every candidate plane allocation, how many planes were STILL
    ALIVE just before it, and the largest allocation of ANY kind. That is the
    actual lifetime/peak shape, not just the output shape.
    """

    def __init__(self):
        self.real = np.empty
        self.planes = []
        self.events = []
        self.max_any_nbytes = 0

    def _live(self):
        self.planes = [r for r in self.planes if r() is not None]
        return len(self.planes)

    def __call__(self, shape, *a, **k):
        dtype = k.get("dtype", a[0] if a else float)
        one_d = isinstance(shape, int) or (isinstance(shape, tuple) and len(shape) == 1)
        is_plane = bool(one_d and np.dtype(dtype) == np.dtype(np.float64))
        live_before = self._live()
        if is_plane:
            self.events.append(live_before)
        arr = self.real(shape, *a, **k)
        self.max_any_nbytes = max(self.max_any_nbytes, int(arr.nbytes))
        if is_plane:
            self.planes.append(weakref.ref(arr))
        return arr


def test_product_gpu_path_holds_one_plane_never_a_three_plane_stack(monkeypatch):
    """REWORK-2: 24*A bytes must never be allocated on the GPU pair path.

    The client is a REAL `_Client` served by the in-process fake owner, driven
    through the REAL `reproject_cropped_fast`. The spy proves (a) exactly three
    fresh 1-D float64 planes of `8*A` are allocated, (b) the next one is
    allocated only after the previous is dead (live == 0 every time), and (c) no
    allocation of `3*8*A` exists anywhere in the call.
    """
    payload, segs = _client_payload(slots=1, max_src=1024, max_area=4096)
    meta = np.ndarray((1, zgph._META_LEN), dtype=np.int32, buffer=segs[0].buf)
    out = np.ndarray((1, 4096), dtype=np.float64, buffer=segs[3].buf)
    _th, stop = _fake_owner_thread(payload, meta, out, serve=3)
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.4, 32.6))
    chw = _chw(seed=13)
    try:
        client = zgph._Client(payload)
        spy = _AllocSpy()
        real_contig = np.ascontiguousarray
        contig_calls = []

        def _spy_contig(a, dtype=None, **k):
            out = real_contig(a, dtype=dtype, **k)
            if a.dtype == np.float64 and a.flags.c_contiguous:
                contig_calls.append(np.shares_memory(a, out))
            return out

        monkeypatch.setattr(zgph.np, "empty", spy)
        monkeypatch.setattr(zgph.np, "ascontiguousarray", _spy_contig)
        rgb, geom = zxe.reproject_cropped_fast(
            chw, src, pat, (32, 32), map_stack_fn=client.map_channels)
        monkeypatch.setattr(zgph.np, "empty", spy.real)
        monkeypatch.setattr(zgph.np, "ascontiguousarray", real_contig)
    finally:
        stop.set()
        _close_segs(segs)
    assert rgb.shape == (32, 32, 3) and geom.shape == (32, 32)
    assert len(spy.events) == 3, "one fresh plane per channel"
    assert spy.events == [0, 0, 0], (
        "the next plane must be allocated only after the previous is dead"
    )
    # the LARGEST allocation of the whole call is the product's own HWC float32
    # output (12*A bytes, pre-existing and charged by the pair reservations);
    # nothing on this path allocates a 3*A float64 result (24*A bytes)
    assert spy.max_any_nbytes == 3 * 1024 * 4, (
        f"unexpected large allocation: {spy.max_any_nbytes}"
    )
    assert spy.max_any_nbytes < 3 * 1024 * 8, "no 3*A float64 result"
    # the client's chw/coords views are ALREADY float64 C-contiguous on the
    # product path, so `ascontiguousarray` must not copy them (no hidden 24*A)
    assert contig_calls and all(contig_calls), contig_calls
    assert client.free_q.qsize() == 1, "the lease released its slot"
    client.close()


def test_product_closes_the_adapter_on_a_mid_lease_error():
    """An adapter error on plane 2 must still close it (slot release/quarantine)."""
    src = _wcs((32, 32))
    pat = _wcs((32, 32), (32.4, 32.6))
    chw = _chw(seed=17)
    state = {"closed": False}

    def _adapter(src_arr, coords, order=1, mode="constant", cval=np.nan):
        try:
            yield scipy_map(src_arr[0], coords, order=order, mode=mode, cval=cval)
            raise RuntimeError("adapter failed mid-lease")
        finally:
            state["closed"] = True

    with pytest.raises(RuntimeError):
        zxe.reproject_cropped_fast(chw, src, pat, (32, 32),
                                   map_stack_fn=_adapter)
    assert state["closed"] is True


# ---------------------------------------------------------------------------
# 5. product path: the pair seam is wired and P3 counters keep their meaning
# ---------------------------------------------------------------------------
def _tiny_pair_setup():
    h = w = 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=-1).astype(np.float32)
    src = _wcs((h, w))
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [32.87, 32.21]
    pat.array_shape = (h, w)
    from zemosaic.core.zegrid import geometry as zg

    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("t"), source_path="t", shape_hw=(h, w),
        wcs_header=src.to_header(relax=True).tostring())
    header = pat.to_header(relax=True).tostring()
    zph._GAUGE_R_FULL = np.ascontiguousarray(rgb)
    zph._GAUGE_R_SUP = np.ones((h, w), dtype=bool)
    task = (1, lambda _f: rgb, frame, (0, h, 0, w), header, (h, w),
            "sky_mean", "noise_variance", False, None)
    return rgb, task


class _StackStubClient:
    """Client exposing ONLY the P5 pair seam + the P3 sample drain."""

    def __init__(self, fail_at=None, reason="owner_timeout"):
        self.calls = []
        self.fail_at = fail_at
        self.reason = reason

    def map_channel(self, *_a, **_k):  # pragma: no cover - must not be used
        raise AssertionError("the pair seam must win over the channel seam")

    def map_channels(self, chw, coords, order=1, mode="constant", cval=np.nan):
        stack = np.ascontiguousarray(chw, dtype=np.float64)
        for ch in range(stack.shape[0]):
            if self.fail_at is not None and ch == self.fail_at:
                # a mid-lease failure AFTER the previous channels were served
                raise zgph.GpuPhotometryUnavailable(self.reason)
            plane = scipy_map(stack[ch], coords, order=order, mode=mode,
                              cval=cval)
            self.calls.append({"wait_s": 0.25, "coords_upload": ch == 0,
                               "out_px": int(coords.shape[1])})
            yield plane

    def pop_call_stats(self):
        out, self.calls = self.calls, []
        return out


def test_product_pair_route_uses_the_stack_seam_and_keeps_counters(monkeypatch):
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    _rgb, task = _tiny_pair_setup()
    receipt_cpu = zph._pair_worker(task)

    stub = _StackStubClient()
    monkeypatch.setattr(zgph, "_CLIENT", stub)
    receipt_gpu = zph._pair_worker(task)

    assert receipt_gpu["gpu_route"] == "gpu"
    detail = receipt_gpu["reproject_detail"]["gpu_attempt"]
    assert detail["map_impl"] == "gpu_client"
    assert len(detail["client_channels"]) == 3, "3 samples per pair (P3)"
    assert sum(1 for c in detail["client_channels"] if c["coords_upload"]) == 1
    assert detail["channels"] == 3
    # science is bit-identical and the CPU route is absent on a served pair
    np.testing.assert_array_equal(receipt_gpu["coeff"], receipt_cpu["coeff"])
    assert receipt_cpu["norm_active"] == receipt_gpu["norm_active"]
    assert receipt_gpu["reproject_detail"]["cpu_route"] is None


def test_product_pair_mid_lease_failure_falls_back_on_the_same_chw(monkeypatch):
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    _rgb, task = _tiny_pair_setup()
    receipt_cpu = zph._pair_worker(task)

    stub = _StackStubClient(fail_at=2)
    monkeypatch.setattr(zgph, "_CLIENT", stub)
    receipt = zph._pair_worker(task)

    assert receipt["gpu_route"] == "cpu_fallback:owner_timeout"
    assert receipt["gpu_reason"] == "owner_timeout"
    np.testing.assert_array_equal(receipt["coeff"], receipt_cpu["coeff"])
    assert receipt_cpu["norm_active"] == receipt["norm_active"]
    detail = receipt["reproject_detail"]
    assert detail["cpu_route"]["map_impl"] == "scipy"
    # the two served channels left samples in the client, but NO timing block
    # was published for the aborted pair (nothing is aggregated on a fallback)
    assert len(stub.calls) == 2
    assert "gpu_attempt" not in detail or not detail["gpu_attempt"]


def test_product_pair_falls_back_when_channels_are_unsupported(monkeypatch):
    _rgb, task = _tiny_pair_setup()
    receipt_cpu = zph._pair_worker(task)

    class _FourChannelClient(_StackStubClient):
        def map_channels(self, chw, coords, **kw):
            raise zgph.GpuPhotometryUnavailable("unsupported_channels")

    monkeypatch.setattr(zgph, "_CLIENT", _FourChannelClient())
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"] == "cpu_fallback:unsupported_channels"
    np.testing.assert_array_equal(receipt["coeff"], receipt_cpu["coeff"])


# ---------------------------------------------------------------------------
# 6. VRAM refund: deterministic K lowering, K=1 retains nothing
# ---------------------------------------------------------------------------
def _req32():
    return zgph.plan_requirements([(32, 32, 32, 32, 3)])


def test_plan_vram_refund_lowers_k_and_prices_the_retention():
    """M1: the additive term is K arrays at EVERY K (K=1 included)."""
    req = _req32()
    per_slot = req["coords_retained_per_slot_bytes"]
    assert per_slot == 16 * req["max_area_px"]
    base = 1000
    headroom = zgph.VRAM_HEADROOM_BYTES
    # K=3 fits: retained = 3 arrays (one per admitted slot)
    k, retained, bound = zgph.plan_vram_refund(
        chosen=3, vram_free=base + 3 * per_slot + headroom,
        device_bound_base=base, per_slot_coords_bytes=per_slot,
        headroom_bytes=headroom,
    )
    assert (k, retained, bound) == (3, 3 * per_slot, base + 3 * per_slot)
    # one slot less of VRAM => deterministic K=2
    k, retained, bound = zgph.plan_vram_refund(
        chosen=3, vram_free=base + 2 * per_slot + headroom,
        device_bound_base=base, per_slot_coords_bytes=per_slot,
        headroom_bytes=headroom,
    )
    assert (k, retained, bound) == (2, 2 * per_slot, base + 2 * per_slot)
    # K=1 STILL retains one array for the whole run (the old K-1 term was wrong)
    k, retained, bound = zgph.plan_vram_refund(
        chosen=3, vram_free=base + per_slot + headroom,
        device_bound_base=base, per_slot_coords_bytes=per_slot,
        headroom_bytes=headroom,
    )
    assert (k, retained, bound) == (1, per_slot, base + per_slot)
    # base + one array does not fit => K=0 (caller refuses vram_insufficient)
    k, retained, bound = zgph.plan_vram_refund(
        chosen=3, vram_free=base + per_slot + headroom - 1,
        device_bound_base=base, per_slot_coords_bytes=per_slot,
        headroom_bytes=headroom,
    )
    assert (k, retained) == (0, 0)


def _fake_ctx():
    import queue as _queue

    class _Proc:
        def __init__(self, *a, **k):
            self.daemon = False
            self.pid = None

        def start(self):
            return None

        def join(self, timeout=None):
            return None

        def is_alive(self):
            return False

        def terminate(self):
            return None

    class _Ctx:
        def Process(self, *a, **k):
            return _Proc()

        def Queue(self):
            return _queue.Queue()

        def Event(self):
            return threading.Event()

    return _Ctx()


def _preflight_for(task_req, *, vram_free):
    return {
        "ok": True,
        "reason": None,
        "baseline_peak_bytes": 400 * 1024 ** 2,
        "baseline_counter": "linux_vmhwm",
        "device": {
            "available": True,
            "device": "STUB GPU",
            "uuid": "GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e",
            "pci_bus_id": "0000:01:00.0",
            "current_device_after": 0,
            "vram_free_bytes": int(vram_free),
        },
    }


def test_activate_refuses_when_only_the_base_bound_fits(monkeypatch):
    """M1: at K=1 the pool still retains ONE array, so base alone is refused.

    This is the honest bounded failure: `vram_insufficient` => the pairs run on
    the historical CPU path, never an over-commit.
    """
    req = _req32()
    base = req["device_live_bytes"] * zgph.DEVICE_LIVE_FACTOR + \
        zgph.DEVICE_FIXED_OVERHEAD_BYTES
    monkeypatch.setattr(zgph, "_get_context", lambda: _fake_ctx())
    monkeypatch.setattr(
        zgph, "preflight_owner",
        lambda ctx, timeout_s=0: _preflight_for(req, vram_free=base +
                                                zgph.VRAM_HEADROOM_BYTES),
    )
    h = zgph.activate(
        requested=True, eligible_device=True, expected_uuid="GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e",
        expected_pci="0000:01:00.0", task_shapes=[(32, 32, 32, 32, 3)],
        workers=2, budget_bytes=2 * 1024 ** 3, reservations=[1024 ** 2],
    )
    assert h.enabled is False and h.reason == "vram_insufficient"
    assert h.slots_before_vram_refund == 2
    assert h.admitted_slots == 0
    assert h.coords_retained_bytes == 0
    assert h.device_bound_base_bytes == base
    assert h.device_bound_bytes == base
    d = h.diagnostics()
    assert d["device_bound_bytes"] == d["device_bound_base_bytes"]
    assert d["admitted_slots"] == 0
    h.close()


def test_activate_admits_k1_with_its_one_retained_array(monkeypatch):
    """M1: base + exactly one coords array admits K=1 and prices that array."""
    req = _req32()
    base = req["device_live_bytes"] * zgph.DEVICE_LIVE_FACTOR + \
        zgph.DEVICE_FIXED_OVERHEAD_BYTES
    per_slot = req["coords_retained_per_slot_bytes"]
    monkeypatch.setattr(zgph, "_get_context", lambda: _fake_ctx())
    monkeypatch.setattr(
        zgph, "preflight_owner",
        lambda ctx, timeout_s=0: _preflight_for(
            req, vram_free=base + per_slot + zgph.VRAM_HEADROOM_BYTES),
    )
    monkeypatch.setattr(zgph, "READY_TIMEOUT_S", 0.05)
    h = zgph.activate(
        requested=True, eligible_device=True, expected_uuid="GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e",
        expected_pci="0000:01:00.0", task_shapes=[(32, 32, 32, 32, 3)],
        workers=2, budget_bytes=2 * 1024 ** 3, reservations=[1024 ** 2],
    )
    # the stub owner never answers: the REFUSAL still publishes the admitted K
    assert h.enabled is False and h.reason.startswith("owner_ready_timeout")
    assert h.slots_before_vram_refund == 2
    assert h.admitted_slots == 1
    assert h.coords_retained_bytes == per_slot
    assert h.device_bound_base_bytes == base
    assert h.device_bound_bytes == base + per_slot
    d = h.diagnostics()
    assert d["coords_retained_bytes"] == per_slot
    assert d["device_bound_bytes"] == d["device_bound_base_bytes"] + per_slot
    h.close()


def test_activate_keeps_k_when_the_retention_fits(monkeypatch):
    req = _req32()
    base = req["device_live_bytes"] * zgph.DEVICE_LIVE_FACTOR + \
        zgph.DEVICE_FIXED_OVERHEAD_BYTES
    per_slot = req["coords_retained_per_slot_bytes"]
    monkeypatch.setattr(zgph, "_get_context", lambda: _fake_ctx())
    monkeypatch.setattr(
        zgph, "preflight_owner",
        lambda ctx, timeout_s=0: _preflight_for(
            req, vram_free=base + 2 * per_slot + zgph.VRAM_HEADROOM_BYTES),
    )
    monkeypatch.setattr(zgph, "READY_TIMEOUT_S", 0.05)
    h = zgph.activate(
        requested=True, eligible_device=True, expected_uuid="GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e",
        expected_pci="0000:01:00.0", task_shapes=[(32, 32, 32, 32, 3)],
        workers=2, budget_bytes=2 * 1024 ** 3, reservations=[1024 ** 2],
    )
    assert h.enabled is False and h.reason.startswith("owner_ready_timeout")
    assert h.slots_before_vram_refund == 2
    assert h.admitted_slots == 2
    assert h.coords_retained_bytes == 2 * per_slot
    assert h.device_bound_bytes == base + 2 * per_slot
    h.close()


# ---------------------------------------------------------------------------
# 7. host accounting is untouched by the lease
# ---------------------------------------------------------------------------
def test_lease_adds_no_host_admission_term():
    req = zgph.plan_requirements([(32, 32, 32, 32, 3), (64, 48, 64, 48, 3)])
    assert req["slot_bytes"] == 8 * 64 * 48 + 16 * 64 * 48 + 8 * 64 * 48
    assert req["staging_bytes"] == 8 * 64 * 48 + 64 * 1024
    assert req["owner_temp_bytes"] == 8 * 64 * 48
    baseline, reservations = 1024, [10, 0]
    k, shared = zgph.plan_slots(
        baseline_bytes=baseline, slot_bytes=req["slot_bytes"],
        staging_bytes=req["staging_bytes"],
        owner_temp_bytes=req["owner_temp_bytes"], workers=2,
        budget_bytes=baseline + 2 * (req["slot_bytes"] + req["staging_bytes"])
        + req["owner_temp_bytes"] + 10, reservations=reservations,
    )
    assert k == 2
    # reservations gate admission but are NOT part of ``shared_bytes``
    assert shared == (baseline + 2 * (req["slot_bytes"] + req["staging_bytes"])
                      + req["owner_temp_bytes"])


# ---------------------------------------------------------------------------
# 8. real CUDA smoke (skipped unless this host has a working CuPy device)
# ---------------------------------------------------------------------------
def _cuda_device_count() -> int:
    code = (
        "import cupy\nprint(int(cupy.cuda.runtime.getDeviceCount()))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-B", "-c", code],
                              capture_output=True, text=True, timeout=120)
    except Exception:  # noqa: BLE001
        return 0
    if proc.returncode != 0:
        return 0
    try:
        return int((proc.stdout or "0").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return 0


@pytest.mark.skipif(_cuda_device_count() <= 0, reason="no CUDA device on this host")
def test_real_owner_lease_smoke(tmp_path):  # pragma: no cover - device only
    import multiprocessing as _mp

    code = r'''
import json, os, sys, time
import numpy as np
sys.path.insert(0, {src!r})
from multiprocessing import shared_memory as shm
import multiprocessing as mp
from scipy.ndimage import map_coordinates as scipy_map
from zemosaic.core.zegrid import gpu_photometry as zgph

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, 1024, 1024
token = "realleased_%d" % os.getpid()
segs = []
for name, size in (
    ("meta", slots * zgph._META_LEN * 4), ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8), ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4), ("stats", zgph.OWNER_STATS_BYTES)):
    segs.append(shm.SharedMemory(name="%s_%s" % (token, name), create=True, size=size))
free_q = ctx.Queue(); free_q.put(0)
payload = {{
    "slots": slots, "max_src_px": max_src, "max_area_px": max_area,
    "meta_name": segs[0].name, "src_name": segs[1].name,
    "coords_name": segs[2].name, "out_name": segs[3].name,
    "ctl_name": segs[4].name, "stats_name": segs[5].name,
    "ev_req": [ctx.Event()], "ev_done": [ctx.Event()], "free_q": free_q,
    "req_q": ctx.Queue(), "stop": ctx.Event(),
}}
ready = ctx.Queue()
owner = threading.Thread(target=zgph._owner_main,
    args=(payload, {{"uuid": None, "pci_bus_id": None}}, ready), daemon=True)
owner.start()
assert ready.get(timeout=120).get("ok") is True
client = zgph._Client(payload)
rng = np.random.default_rng(1)
chw = rng.normal(1.0, 0.1, size=(3, 32, 32))
coords = np.stack([np.linspace(0.0, 31.0, 100), np.linspace(0.0, 31.0, 100)])
t0 = time.perf_counter()
vals = np.stack(list(client.map_channels(chw, coords)))
wall = time.perf_counter() - t0
payload["stop"].set(); payload["req_q"].put(-1); owner.join(30)
stats = zgph.read_owner_stats(
    np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64, buffer=segs[5].buf))
client.close()
for s in segs:
    try: s.close(); s.unlink()
    except Exception: pass
exp = np.stack([scipy_map(chw[c], coords, order=1, mode="constant", cval=np.nan)
                for c in range(3)])
same_nan = bool(np.array_equal(np.isnan(vals), np.isnan(exp)))
same32 = bool(np.array_equal(vals.astype(np.float32), exp.astype(np.float32),
                             equal_nan=True))
maxdiff = float(np.nanmax(np.abs(vals - exp)))
print(json.dumps({{"same_nan": same_nan, "same32": same32,
                 "maxdiff": maxdiff,
                 "requests": stats["requests_done"],
                 "uploads": stats["coords_uploads"],
                 "reused": stats["coords_reused"],
                 "cache_slots": stats["coords_cache_slots"],
                 "cache_bytes": stats["coords_cache_bytes"],
                 "wall_s": wall}}))
'''.replace("import json, os, sys, time", "import json, os, sys, time, threading")
    path = tmp_path / "real_lease.py"
    path.write_text(code.format(src=SRC), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    # The lease must not change ONE number relative to the historical
    # single-channel device path: the NaN/geom mask is identical and the
    # product-visible float32 output is bitwise identical. The raw float64
    # interpolation may differ from the CPU by ~1 ULP — a PRE-EXISTING property
    # of the device bilinear kernel (measured on the single-channel path too),
    # not something P5 introduces; it is bounded here rather than hidden.
    assert payload["same_nan"] is True
    assert payload["same32"] is True
    assert payload["maxdiff"] <= 1e-15
    assert payload["requests"] == 3
    assert payload["uploads"] == 1 and payload["reused"] == 2
    # M1 live check on the device: exactly ONE retained coords array of 2*100
    # float64 = 1600 B, while the admission charged K*16*A_max for the pool.
    assert payload["cache_slots"] == 1
    assert payload["cache_bytes"] == 16 * 100
