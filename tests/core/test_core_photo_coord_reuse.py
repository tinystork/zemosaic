"""ZM-WCS-REUSE-R2 — run-scoped, PLAN-bounded Counts→Pairs coordinate reuse.

Focused tests of the PROTOTYPE (default OFF). They assert the properties the
prototype must hold, not a speed claim:

* exact identity: a 1-ULP ``CRVAL`` difference and CD vs PC+CDELT are DIFFERENT
  keys; shapes / window / path / frame are key material; the identity is the
  single P0 raw-representation digest and it NEVER mutates the live WCS;
* a hit returns the byte-identical ``(coords, reset)`` the product would have
  computed (including NaN and the border clip), and a miss recomputes;
* fail-closed declines: SIP, forced fallback, window mismatch, GPU request,
  non-bounded pairs, exhausted budget and unreadable scratch never reuse;
* the disk budget is AGGREGATE across processes (``flock`` ledger), never
  per-PID, and a refusal is transparent (the caller keeps the computed value);
* a truncated / bit-flipped / stale entry is rejected and recomputed, never
  partially used;
* the run scratch is removed at the end and NOTHING outside the owned scratch
  is ever deleted;
* end-to-end on a tiny real gauge: the gauge is bitwise identical with and
  without the prototype, the bounded diagnostic appears ONLY when requested,
  and a pooled (separate counts/pairs processes) run still hits.
"""

from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import struct
import sys

import numpy as np
import pytest
from astropy.wcs import Sip, WCS

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import coord_reuse as zcr  # noqa: E402
from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import geometry as zg  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402
from zemosaic.core.zegrid.executor import ExecutorConfig  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _disarm():
    """No store leaks between tests, and the forced-fallback flag is restored."""
    forced = zxe._REPROJECT_FORCE_FALLBACK
    zcr.shutdown(None)
    yield
    zcr.shutdown(None)
    zxe._REPROJECT_FORCE_FALLBACK = forced


def _wcs(h=32, w=32, crval=210.0, mode="cd", sip=False, crpix=(16.5, 16.5)):
    x = WCS(naxis=2)
    x.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    x.wcs.crpix = [float(crpix[0]), float(crpix[1])]
    x.wcs.crval = [float(crval), 54.0]
    if mode == "pc":
        x.wcs.pc = np.array([[1.0, 0.0], [0.0, 1.0]])
        x.wcs.cdelt = np.array([-0.001, 0.001])
    else:
        x.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    if sip:
        x.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        z = np.zeros((2, 2))
        x.sip = Sip(z, z, None, None, np.array([float(crpix[0]), float(crpix[1])]))
    x.array_shape = (h, w)
    return x


def _pair(mode="cd", sip=False):
    src = _wcs(mode=mode, sip=sip)
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [32.87, 32.21]
    pat.array_shape = (64, 64)
    return src, pat


def _key(src, pat, *, frame="f1.fits", src_shape=(32, 32), out_shape=(64, 64),
         window=None):
    return zcr.frame_entry_key(
        frame_id=frame, src_wcs=src, patch_wcs=pat, src_shape=src_shape,
        out_shape=out_shape, window=window,
    )


def _request(root, **kw):
    kw.setdefault("max_scratch_bytes", 8 << 20)
    kw.setdefault("free_space_margin_bytes", 16 << 20)
    return zcr.CoordReuseRequest(enabled=True, scratch_root=str(root), **kw)


def _start(tmp_path, out_shape=(64, 64), **kw):
    req = _request(tmp_path, **kw)
    plan = zcr.plan_coord_reuse(
        req, entry_bytes=[zcr.entry_bytes_for(out_shape)]
    )
    assert plan.enabled, plan.reason
    payload, why = zcr.begin(plan)
    assert payload is not None, why
    return plan, payload


def _entries(payload):
    return sorted(glob.glob(os.path.join(payload["scratch"], "e", "*", "*.zwr")))


# ---------------------------------------------------------------------------
# 1. exact identity
# ---------------------------------------------------------------------------
def test_identity_is_exact_and_representation_sensitive():
    src, pat = _pair()
    base, ok, _ = _key(src, pat)
    assert ok and base

    # deterministic
    assert _key(src, pat)[0] == base

    # 1 ULP of CRVAL is a DIFFERENT WCS representation
    ulp = _wcs(crval=np.nextafter(210.0, 1e9))
    assert _key(ulp, pat)[0] != base

    # CD and PC+CDELT are tagged distinctly (P0 semantics)
    assert _key(_wcs(mode="pc"), pat)[0] != base

    # shapes, window, path and frame are key material
    assert _key(src, pat, src_shape=(33, 32))[0] != base
    assert _key(src, pat, out_shape=(64, 65))[0] != base
    assert _key(src, pat, window=(0, 32, 0, 32))[0] != base
    assert _key(src, pat, frame="f2.fits")[0] != base
    assert _key(src, pat, out_shape=(64, 64))[2] is None

    # the raw path never reaches the persisted identity (only its hash)
    assert "f1.fits" not in base


def test_identity_is_the_one_p0_implementation():
    for kw in ({}, {"mode": "pc"}, {"sip": True}):
        # separate objects: astropy prepares WCS state lazily, so two calls on
        # the SAME unprepared object may legitimately differ (see
        # ``test_key_is_invariant_to_prior_wcs_use``).
        assert zph._wcs_repr_digest(_wcs(**kw)) == zcr.wcs_repr_digest(_wcs(**kw))
    # an incomplete identity is never comparable
    class _Broken:
        pixel_n_dim = 2
        wcs = None
        sip = None
        has_distortion = False
    digest, complete, reason = zcr.wcs_repr_digest(_Broken())
    assert complete is False and reason == "wcs" and digest


def test_key_never_mutates_the_live_wcs():
    src, pat = _pair(mode="pc")
    before_src = src.to_header(relax=True).tostring()
    before_pat = pat.to_header(relax=True).tostring()
    cd_before = np.array(pat.wcs.get_pc(), dtype=np.float64).copy()
    d1, _, _ = zcr.wcs_repr_digest(src)
    k1, _, _ = _key(src, pat)
    d2, _, _ = zcr.wcs_repr_digest(src)
    k2, _, _ = _key(src, pat)
    assert d1 == d2 and k1 == k2
    assert src.to_header(relax=True).tostring() == before_src
    assert pat.to_header(relax=True).tostring() == before_pat
    assert np.array_equal(cd_before, np.array(pat.wcs.get_pc(), dtype=np.float64))


def test_key_is_invariant_to_prior_wcs_use():
    """The key must not depend on astropy's lazy ``set()`` having run."""
    src, pat = _pair(mode="pc")
    fresh = _key(_wcs(mode="pc"), WCS(_pair(mode="pc")[1].to_header(relax=True)))
    used_src, used_pat = _pair(mode="pc")
    used_pat.wcs.crpix = [32.87, 32.21]  # same values as the helper builds
    zxe.pixel_to_pixel(used_pat, used_src, np.array([0.0]), np.array([0.0]))
    k_before = _key(src, pat)[0]
    k_after = _key(used_src, used_pat)[0]
    assert k_before == k_after
    assert fresh[0] == k_before


# ---------------------------------------------------------------------------
# 2. round-trip is bitwise, a miss recomputes
# ---------------------------------------------------------------------------
def test_store_roundtrip_is_bitwise(tmp_path):
    src, pat = _pair()
    baseline, base_reset = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    plan, payload = _start(tmp_path)

    zcr.set_role(zcr.ROLE_COUNTS)
    got, got_reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, baseline, equal_nan=True)
    assert np.array_equal(got_reset, base_reset)
    assert len(_entries(payload)) == 1

    zcr.set_role(zcr.ROLE_PAIRS)
    hit, hit_reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(hit, baseline, equal_nan=True)
    assert np.array_equal(hit_reset, base_reset)
    snap = zcr.snapshot()
    assert snap["writes"] == 1 and snap["hits"] == 1

    # a DIFFERENT frame is a miss and is recomputed -- never stored by pairs
    miss, miss_reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f2.fits"
    )
    assert np.array_equal(miss, baseline, equal_nan=True)
    assert np.array_equal(miss_reset, base_reset)
    assert zcr.snapshot()["misses"] == 1
    assert len(_entries(payload)) == 1


def test_reproject_rgb_and_support_are_bitwise_on_a_hit(tmp_path):
    """The SCIENCE-level check: a reused coord pair yields the same RGB bytes."""
    src, pat = _pair()
    chw = np.random.default_rng(3).normal(
        100.0, 5.0, (3, 32, 32)
    ).astype(np.float32)
    base_rgb, base_geom = zxe.reproject_cropped(chw, src, pat, (64, 64))
    plan, payload = _start(tmp_path)

    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.reproject_cropped(chw, src, pat, (64, 64), frame_ref="f1.fits")
    zcr.set_role(zcr.ROLE_PAIRS)
    hit_rgb, hit_geom = zxe.reproject_cropped(
        chw, src, pat, (64, 64), frame_ref="f1.fits"
    )
    assert zcr.snapshot()["hits"] == 1
    assert np.array_equal(base_rgb, hit_rgb, equal_nan=True)
    assert base_rgb.tobytes() == hit_rgb.tobytes()
    assert np.array_equal(base_geom, hit_geom)


def test_disabled_by_default_changes_nothing():
    assert zcr.active() is None
    src, pat = _pair()
    got, reset = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    assert zcr.active() is None
    assert got.dtype == np.float64 and got.shape == (2, 64 * 64)
    assert reset.dtype == np.bool_


# ---------------------------------------------------------------------------
# 3. plan refusals (fail-closed)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"request_enabled": False}, "disabled"),
        ({"gpu_requested": True}, "gpu_requested_not_qualified"),
        ({"bounded_pairs": False}, "bounded_pairs_required"),
        ({"max_scratch_bytes": 1}, "budget_below_worst_case"),
        ({"platform_ok": False}, "platform_not_qualified"),
    ],
)
def test_plan_refuses_before_any_scratch(tmp_path, kwargs, expected):
    nbytes = [zcr.entry_bytes_for((64, 64))]
    enabled = kwargs.pop("request_enabled", True)
    req = zcr.CoordReuseRequest(
        enabled=enabled,
        max_scratch_bytes=kwargs.pop("max_scratch_bytes", 8 << 20),
        free_space_margin_bytes=16 << 20,
        scratch_root=str(tmp_path),
    )
    plan = zcr.plan_coord_reuse(req, entry_bytes=nbytes, **kwargs)
    assert plan.enabled is False
    assert plan.reason == expected
    assert not any(tmp_path.iterdir())


def test_plan_refuses_without_free_space_margin(tmp_path):
    nbytes = [zcr.entry_bytes_for((64, 64))]
    req = zcr.CoordReuseRequest(
        enabled=True, max_scratch_bytes=8 << 20,
        free_space_margin_bytes=16 << 20, scratch_root=str(tmp_path),
    )
    plan = zcr.plan_coord_reuse(req, entry_bytes=nbytes, free_bytes=1)
    assert plan.enabled is False and plan.reason == "insufficient_free_space"


def test_plan_accounts_the_reference_worst_case(tmp_path):
    """Every frame is planned, including the one that becomes the reference."""
    entries = [zcr.entry_bytes_for((64, 64))] * 5
    req = zcr.CoordReuseRequest(
        enabled=True, max_scratch_bytes=8 << 20,
        free_space_margin_bytes=16 << 20, scratch_root=str(tmp_path),
    )
    plan = zcr.plan_coord_reuse(req, entry_bytes=entries)
    assert plan.enabled and plan.planned_entries == 5
    assert plan.required_bytes >= sum(entries)


# ---------------------------------------------------------------------------
# 4. malformed / truncated / stale entries
# ---------------------------------------------------------------------------
def _write_one(tmp_path):
    src, pat = _pair()
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    path = _entries(payload)[0]
    return src, pat, payload, path


def test_truncated_entry_is_rejected_and_recomputed(tmp_path):
    src, pat, payload, path = _write_one(tmp_path)
    baseline, base_reset = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    with open(path, "r+b") as fh:
        fh.truncate(os.path.getsize(path) - 16)
    zcr.set_role(zcr.ROLE_PAIRS)
    got, reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, baseline, equal_nan=True)
    assert np.array_equal(reset, base_reset)
    assert zcr.snapshot()["reject.wrong_size"] == 1
    assert zcr.snapshot()["hits"] == 0


def test_bit_flip_is_rejected_by_the_payload_checksum(tmp_path):
    src, pat, payload, path = _write_one(tmp_path)
    baseline, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    with open(path, "r+b") as fh:
        fh.seek(4096 + 8 * 17)
        cur = fh.read(1)
        fh.seek(4096 + 8 * 17)
        fh.write(bytes([cur[0] ^ 0xFF]))
    zcr.set_role(zcr.ROLE_PAIRS)
    got, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert np.array_equal(got, baseline, equal_nan=True)
    assert zcr.snapshot()["reject.bad_checksum"] == 1
    assert zcr.snapshot()["hits"] == 0


def test_bad_magic_is_rejected(tmp_path):
    src, pat, payload, path = _write_one(tmp_path)
    with open(path, "r+b") as fh:
        fh.seek(0)
        fh.write(b"NOTMAGIC")
    zcr.set_role(zcr.ROLE_PAIRS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert zcr.snapshot()["reject.bad_magic"] == 1


def test_stale_run_token_is_rejected(tmp_path):
    src, pat, payload, path = _write_one(tmp_path)
    with open(path, "rb") as fh:
        block = fh.read(4096)
    hlen, flags = struct.unpack("<II", block[8:16])
    header = json.loads(block[16:16 + hlen].decode("utf-8"))
    header["run_token"] = "deadbeefdeadbeef"
    raw = json.dumps(header, sort_keys=True).encode("utf-8")
    new_block = block[:8] + struct.pack("<II", len(raw), flags) + raw
    new_block += b"\x00" * (4096 - len(new_block))
    with open(path, "r+b") as fh:
        fh.write(new_block)
    zcr.set_role(zcr.ROLE_PAIRS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert zcr.snapshot()["reject.stale"] == 1
    assert zcr.snapshot()["hits"] == 0


def test_window_mismatch_never_hits(tmp_path):
    src, pat = _pair()
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    zcr.set_role(zcr.ROLE_PAIRS)
    part, part_reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), window=(0, 32, 0, 32), frame_ref="f1.fits"
    )
    full, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    assert zcr.snapshot()["hits"] == 0
    # the sub-window is exactly the corresponding slice of the full grid
    assert np.array_equal(
        part.reshape(2, 32, 32),
        full.reshape(2, 64, 64)[:, 0:32, 0:32],
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# 5. eligibility declines (SIP / forced fallback) -- and no write at all
# ---------------------------------------------------------------------------
def test_sip_never_stores(tmp_path):
    src, pat = _pair(sip=True)
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert _entries(payload) == []
    assert zcr.snapshot()["writes"] == 0


def test_forced_fallback_never_stores(tmp_path, monkeypatch):
    src, pat = _pair()
    monkeypatch.setattr(zxe, "_REPROJECT_FORCE_FALLBACK", True)
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert _entries(payload) == []
    assert zcr.snapshot()["writes"] == 0


# ---------------------------------------------------------------------------
# 6. aggregate cross-process budget
# ---------------------------------------------------------------------------
def _reserve_worker(args):
    ledger_path, budget, token, chunk, n = args
    led = zcr._Ledger(ledger_path, budget, token)
    ok = 0
    for _ in range(n):
        if led.reserve(chunk) == "ok":
            led.commit(chunk)
            ok += 1
    return ok


def _new_ledger(path, budget, token="tok"):
    return zcr._Ledger.create(str(path), budget, token)


def _proc_context():
    """Cross-PROCESS context on both transports.

    ``fork`` is POSIX-only; on Windows the ledger is exercised across SPAWNED
    processes (the same scenario ZeMosaic uses under spawn). A Windows run is
    still only a runtime qualification if executed on real NTFS.
    """
    return mp.get_context("spawn" if os.name == "nt" else "fork")


def test_budget_is_aggregate_across_processes(tmp_path):
    if not zcr.platform_supported():
        pytest.skip("no cross-process ledger transport on this platform")
    root = tmp_path / "agg"
    root.mkdir()
    ledger = root / "ledger"
    budget = 10 * 1000
    chunk = 1000
    _new_ledger(ledger, budget)
    ctx = _proc_context()
    with ctx.Pool(4) as pool:
        # 4 processes x 5 attempts x 1000 B against a 10 000 B budget
        results = pool.map(
            _reserve_worker,
            [(str(ledger), budget, "tok", chunk, 5)] * 4,
        )
    assert sum(results) == 10, results
    snap = zcr._Ledger(str(ledger), budget, "tok").snapshot()
    assert snap["committed"] == budget
    assert snap["committed"] <= budget
    assert snap["peak_committed"] <= budget
    assert snap["damaged"] is False


def test_budget_exhaustion_is_transparent(tmp_path):
    """Only one entry fits: the other frames simply recompute."""
    src, pat = _pair()
    baseline, base_reset = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    one = zcr.entry_bytes_for((64, 64)) + 4096
    plan, payload = _start(tmp_path, max_scratch_bytes=one)
    assert plan.enabled
    zcr.set_role(zcr.ROLE_COUNTS)
    for frame in ("f1.fits", "f2.fits"):
        got, reset = zxe.geometric_coords(
            src, pat, (64, 64), (32, 32), frame_ref=frame
        )
        assert np.array_equal(got, baseline, equal_nan=True)
        assert np.array_equal(reset, base_reset)
    snap = zcr.snapshot()
    assert snap["writes"] == 1
    assert snap["skip.budget"] == 1
    assert snap["peak_committed"] <= plan.budget_bytes


# ---------------------------------------------------------------------------
# 7. cleanup / ownership
# ---------------------------------------------------------------------------
def test_shutdown_removes_only_the_owned_scratch(tmp_path):
    plan, payload = _start(tmp_path, out_shape=(32, 32))
    scratch = payload["scratch"]
    assert os.path.isdir(scratch)
    assert zcr.shutdown(payload) is True
    assert not os.path.exists(scratch)
    # a directory that is not ours is NEVER removed
    other = tmp_path / "keepme"
    other.mkdir()
    (other / "x").write_text("x", encoding="utf-8")
    assert zcr._remove_scratch(str(other), "abc") is False
    assert (other / "x").exists()
    # an owned-name directory with a WRONG token is not removed either
    fake = tmp_path / "zm-wcs-reuse-fake"
    fake.mkdir()
    (fake / ".owner").write_text(f"{zcr.PROTOCOL}\nrealtoken\n1\n", encoding="utf-8")
    assert zcr._remove_scratch(str(fake), "wrongtoken") is False
    assert fake.exists()


def test_atexit_cleanup_path_is_registered(tmp_path):
    plan, payload = _start(tmp_path, out_shape=(32, 32))
    assert os.path.isdir(payload["scratch"])
    # the atexit hook uses the same guarded remover
    assert zcr._remove_scratch(payload["scratch"], payload["token"]) is True
    assert not os.path.exists(payload["scratch"])


# ---------------------------------------------------------------------------
# 8. end-to-end gauge parity (default OFF vs prototype ON)
# ---------------------------------------------------------------------------
_TINY_ARRAYS: dict = {}


def _tiny_decode(frame):
    """Module-level (picklable-by-reference) decoder for a REAL process pool."""
    return _TINY_ARRAYS[frame.frame_id.logical_path]


def _tiny_gauge_setup(size=32):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    base = 1.0 + 0.5 * np.exp(-((xx - 16.0) ** 2 + (yy - 18.0) ** 2) / (2 * 9.0 ** 2))
    frames = []
    arrays = {}
    for i, (shift, gain) in enumerate([(0.0, 1.0), (1.0, 1.05), (1.5, 0.97)]):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crpix = [16.5 + shift, 16.5]
        w.wcs.crval = [210.0, 54.0]
        w.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        w.array_shape = (size, size)
        fid = f"f{i}"
        frames.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(fid),
                source_path=fid,
                shape_hw=(size, size),
                wcs_header=w.to_header(relax=True).tostring(),
            )
        )
        img = gain * base + rng.normal(0.0, 0.001, size=(size, size))
        arrays[fid] = np.stack([img, 0.9 * img, 1.1 * img], axis=-1).astype(
            np.float32
        )
    canvas = zg.build_canvas(frames)
    config = ExecutorConfig().science_config()
    _TINY_ARRAYS.clear()
    _TINY_ARRAYS.update(arrays)
    return frames, canvas, config, _tiny_decode


def _assert_gauge_identical(a, b):
    assert a.reference_index == b.reference_index
    assert np.array_equal(a.norm_active, b.norm_active)
    assert np.array_equal(a.weight_active, b.weight_active)
    assert np.array_equal(a.coefficients, b.coefficients, equal_nan=True)
    assert np.array_equal(a.weights, b.weights, equal_nan=True)
    assert tuple(a.exclusions) == tuple(b.exclusions)


def test_gauge_default_off_publishes_no_coord_reuse_key(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    diag: dict = {}
    baseline, ids_a = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "a"), workers=1,
        diagnostics=diag,
    )
    assert "coord_reuse" not in diag
    diag2: dict = {}
    again, ids_b = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "b"), workers=1,
        diagnostics=diag2,
    )
    assert ids_a == ids_b
    _assert_gauge_identical(baseline, again)


def test_gauge_reuse_is_bitwise_and_bounded_serial(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    base_diag: dict = {}
    baseline, ids_a = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "base"), workers=1,
        diagnostics=base_diag,
    )
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    req = _request(scratch_root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)
    diag: dict = {}
    got, ids_b = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "on"), workers=1,
        diagnostics=diag, coord_reuse=req,
    )
    assert ids_a == ids_b
    _assert_gauge_identical(baseline, got)
    block = diag["coord_reuse"]
    assert block["enabled"] is True
    assert block["prototype"] is True
    assert block["gpu"] == "not_qualified_prototype"
    assert block["hits"] >= 2  # N-1 pair targets
    assert block["entries_written"] == 3
    assert block["entries_pruned"] >= 1  # the reference entry
    assert block["committed_peak_bytes"] <= block["budget_bytes"]
    assert block["scratch_removed"] is True
    assert not any(scratch_root.iterdir())


def test_gauge_reuse_across_separate_pools(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    base_diag: dict = {}
    baseline, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "base"), workers=2,
        counts_workers=1, diagnostics=base_diag,
    )
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    req = _request(scratch_root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)
    diag: dict = {}
    got, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "on"), workers=2,
        counts_workers=1, diagnostics=diag, coord_reuse=req,
    )
    _assert_gauge_identical(baseline, got)
    block = diag["coord_reuse"]
    assert block["enabled"] is True
    # the counts pool wrote and the SEPARATE pairs pool read the same scratch
    assert block["entries_written"] >= 2
    assert block["hits"] >= 2
    assert block["scratch_removed"] is True


def test_gauge_refuses_reuse_when_gpu_is_requested(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    req = _request(scratch_root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)
    diag: dict = {}
    zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "on"), workers=1,
        diagnostics=diag, coord_reuse=req,
        gpu_photometry={"requested": True},
    )
    block = diag["coord_reuse"]
    assert block["enabled"] is False
    assert block["reason"] == "gpu_requested_not_qualified"


# ---------------------------------------------------------------------------
# 9. RE-1 F1 — the aggregate ledger is FAIL-CLOSED (never reset on damage)
# ---------------------------------------------------------------------------
def test_corrupt_ledger_refuses_and_is_never_reset(tmp_path):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    assert zcr._Ledger(str(path), 1000, "tok").reserve(100) == "ok"
    path.write_bytes(b"{broken")
    led = zcr._Ledger(str(path), 1000, "tok")
    assert led.reserve(60) == "ledger"          # NOT "ok" after a reset to zero
    assert led.damaged is True
    assert led.damage_reason == "unparsable"
    assert led.reserve(1) == "ledger"           # sticky
    assert led.commit(60) is False
    assert led.in_flight() is None
    assert led.snapshot()["damaged"] is True
    assert path.read_bytes() == b"{broken"      # never "repaired" in place


@pytest.mark.parametrize(
    "payload,reason",
    [
        (b"", "empty"),
        (b'{"committed": 5, "reser', "unparsable"),
        (b"[1,2,3]", "not_an_object"),
        (b'{"schema": "other"}', "schema"),
    ],
)
def test_truncated_or_foreign_ledger_fails_closed(tmp_path, payload, reason):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    path.write_bytes(payload)
    led = zcr._Ledger(str(path), 1000, "tok")
    assert led.reserve(1) == "ledger"
    assert led.damage_reason == reason


def test_missing_ledger_fails_closed_and_is_not_recreated(tmp_path):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    path.unlink()
    led = zcr._Ledger(str(path), 1000, "tok")
    assert led.reserve(1) == "ledger"
    assert led.damage_reason == "missing"
    assert not path.exists()                    # must NOT be silently recreated


def test_parsable_but_tampered_ledger_fails_closed(tmp_path):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    # ONE writer instance owns its reservation (per-writer buckets): reserve and
    # commit must come from the same instance.
    writer = zcr._Ledger(str(path), 1000, "tok")
    assert writer.reserve(800) == "ok"
    assert writer.commit(800) is True
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["committed"] == 800
    doc["committed"] = 0                        # "forget" the charge, keep schema
    path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    led = zcr._Ledger(str(path), 1000, "tok")
    assert led.reserve(900) == "ledger"         # MAC mismatch, not admitted
    assert led.damage_reason == "mac"


def test_initial_creation_is_exclusive(tmp_path):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        zcr._Ledger.create(str(path), 1000, "tok")
    assert path.read_bytes() == before


def test_store_publishes_nothing_when_the_ledger_is_damaged(tmp_path):
    src, pat = _pair()
    baseline, base_reset = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    plan, payload = _start(tmp_path)
    with open(payload["ledger"], "wb") as fh:
        fh.write(b"{broken")
    zcr.set_role(zcr.ROLE_COUNTS)
    got, reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, baseline, equal_nan=True)
    assert np.array_equal(reset, base_reset)
    assert _entries(payload) == []              # NO unaccounted entry published
    snap = zcr.snapshot()
    assert snap["skip.ledger"] == 1
    assert snap["damaged"] is True
    assert snap["committed"] == 0 and snap["reserved"] == 0


def test_damage_only_stops_writes_not_validated_reads(tmp_path):
    src, pat = _pair()
    baseline, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert len(_entries(payload)) == 1
    with open(payload["ledger"], "wb") as fh:
        fh.write(b"{broken")
    zcr.set_role(zcr.ROLE_PAIRS)
    hit, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(hit, baseline, equal_nan=True)   # still exact
    assert zcr.snapshot()["damaged"] is True


def test_commit_failure_cannot_publish_an_unaccounted_entry(tmp_path, monkeypatch):
    src, pat = _pair()
    baseline, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    plan, payload = _start(tmp_path)
    store = zcr.active()
    monkeypatch.setattr(store._ledger, "commit", lambda nbytes: False)
    zcr.set_role(zcr.ROLE_COUNTS)
    got, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, baseline, equal_nan=True)
    assert _entries(payload) == []              # accounting failed -> no file
    snap = zcr.snapshot()
    assert snap["skip.ledger"] == 1
    assert snap["reserved"] == 0                # the reservation was refunded
    assert snap["committed"] == 0


def test_publish_failure_after_commit_is_refunded(tmp_path, monkeypatch):
    src, pat = _pair()
    baseline, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    plan, payload = _start(tmp_path)

    def _boom(src_path, dst_path):
        raise OSError("no space left on device")

    monkeypatch.setattr(zcr.os, "replace", _boom)
    zcr.set_role(zcr.ROLE_COUNTS)
    got, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, baseline, equal_nan=True)
    assert _entries(payload) == []
    snap = zcr.snapshot()
    assert snap["committed"] == 0               # refunded, not left charged
    assert snap["reserved"] == 0
    assert snap["degraded"] >= 1


def test_prior_commitments_bound_new_writes_after_damage(tmp_path):
    """Entries already charged stay charged (and readable); new writes stop."""
    src, pat = _pair()
    baseline, _ = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    one = zcr.entry_bytes_for((64, 64))
    plan, payload = _start(tmp_path, max_scratch_bytes=one * 2 + 8192)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert len(_entries(payload)) == 1
    committed_before = zcr.snapshot()["committed"]
    assert committed_before > 0
    with open(payload["ledger"], "wb") as fh:
        fh.write(b"{broken")
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f2.fits")
    snap = zcr.snapshot()
    assert snap["damaged"] is True
    assert snap["committed"] == committed_before   # NOT reset to zero
    assert len(_entries(payload)) == 1             # nothing new published
    zcr.set_role(zcr.ROLE_PAIRS)
    hit, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(hit, baseline, equal_nan=True)


# ---------------------------------------------------------------------------
# 10. RE-1 F2 — ONE outer lifecycle cleanup on every exit path
# ---------------------------------------------------------------------------
def test_counts_failure_removes_scratch_before_the_exception(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    req = _request(scratch_root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)

    def _boom(*args, **kwargs):
        raise RuntimeError("counts pool blew up")

    monkeypatch.setattr(zph.zpar, "pmap", _boom)
    with pytest.raises(RuntimeError, match="counts pool blew up"):
        zph.compute_global_gauge(
            frames, canvas, decode, config, str(tmp_path / "on"), workers=1,
            counts_workers=1, coord_reuse=req,
        )
    assert list(scratch_root.iterdir()) == []


def test_pre_pairs_failure_removes_scratch_before_the_exception(
    tmp_path, monkeypatch
):
    """Reference selection fails AFTER the counts pool already wrote entries."""
    frames, canvas, config, decode = _tiny_gauge_setup()
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    req = _request(scratch_root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)
    wrote = {}

    real_select = zph.select_canonical_reference

    def _boom(probe, reference):
        wrote["entries"] = sorted(
            glob.glob(os.path.join(str(scratch_root), "*", "e", "*", "*.zwr"))
        )
        raise RuntimeError("reference selection blew up")

    monkeypatch.setattr(zph, "select_canonical_reference", _boom)
    try:
        with pytest.raises(RuntimeError, match="reference selection blew up"):
            zph.compute_global_gauge(
                frames, canvas, decode, config, str(tmp_path / "on"),
                workers=1, counts_workers=1, coord_reuse=req,
            )
    finally:
        monkeypatch.setattr(zph, "select_canonical_reference", real_select)
    assert wrote.get("entries"), "the counts phase must have written before failing"
    assert list(scratch_root.iterdir()) == []


def test_cleanup_after_failure_does_not_affect_the_next_run(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    req = _request(scratch_root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)

    def _boom(*args, **kwargs):
        raise RuntimeError("counts pool blew up")

    with monkeypatch.context() as m:
        m.setattr(zph.zpar, "pmap", _boom)
        with pytest.raises(RuntimeError):
            zph.compute_global_gauge(
                frames, canvas, decode, config, str(tmp_path / "bad"),
                workers=1, counts_workers=1, coord_reuse=req,
            )
    assert list(scratch_root.iterdir()) == []
    # a following normal run is unaffected and reuses normally
    base_diag: dict = {}
    baseline, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "base"), workers=1,
        diagnostics=base_diag,
    )
    diag: dict = {}
    got, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "good"), workers=1,
        diagnostics=diag, coord_reuse=req,
    )
    _assert_gauge_identical(baseline, got)
    assert diag["coord_reuse"]["hits"] >= 2
    assert diag["coord_reuse"]["ledger_damaged"] is False
    assert list(scratch_root.iterdir()) == []


def test_close_session_never_removes_another_process_scratch(tmp_path):
    plan, payload = _start(tmp_path, out_shape=(32, 32))
    scratch = payload["scratch"]
    payload["owner_pid"] = os.getpid() + 12345   # pretend we are a forked child
    zcr._SESSION = dict(payload)
    assert zcr.close_session() is None
    assert os.path.isdir(scratch)                # untouched
    zcr._SESSION = None
    os.environ.pop("_", None)
    # the owner can still clean it up
    assert zcr._remove_scratch(scratch, payload["token"]) is True
    assert not os.path.exists(scratch)


def _reserve_after_corruption(args):
    ledger_path, budget, token, chunk = args
    led = zcr._Ledger(ledger_path, budget, token)
    return 1 if led.reserve(chunk) == "ok" else 0


def test_corruption_stops_the_whole_pool_after_prior_commitments(tmp_path):
    """Prior committed bytes + corruption: NO process may admit anything."""
    if not zcr.platform_supported():
        pytest.skip("no cross-process ledger transport on this platform")
    root = tmp_path / "cp"
    root.mkdir()
    ledger = root / "ledger"
    budget = 10_000
    _new_ledger(ledger, budget)
    writer = zcr._Ledger(str(ledger), budget, "tok")
    for _ in range(4):                 # 4 000 B already committed ("prior files")
        assert writer.reserve(1000) == "ok"
        assert writer.commit(1000) is True
    assert writer.snapshot()["committed"] == 4000
    ledger.write_bytes(b'{"committed": 4000, "res')   # truncated mid-write
    ctx = _proc_context()
    with ctx.Pool(4) as pool:
        results = pool.map(
            _reserve_after_corruption,
            [(str(ledger), budget, "tok", 1000)] * 4,
        )
    assert sum(results) == 0, results


# ---------------------------------------------------------------------------
# 11. RE-2 F1 — EXACTLY ONE refund; a failed publish must never consume
#     another writer's in-flight reservation
# ---------------------------------------------------------------------------
def _entry_fixture(tmp_path, *, out_shape=(32, 16), budget=None):
    """A real run scratch + the (key, coords, reset) of one entry."""
    src, pat = _pair()
    coords, reset = zxe.geometric_coords(src, pat, out_shape, (32, 32))
    nbytes = zcr.entry_bytes_for(out_shape)
    plan, payload = _start(
        tmp_path, out_shape=out_shape,
        max_scratch_bytes=int(budget if budget is not None else nbytes * 4),
    )
    key, ok, _why = zcr.frame_entry_key(
        frame_id="b.fits", src_wcs=src, patch_wcs=pat, src_shape=(32, 32),
        out_shape=out_shape,
    )
    assert ok and key
    return payload, key, coords, reset, nbytes


def test_failed_publish_does_not_consume_another_writer_reservation(
    tmp_path, monkeypatch
):
    """Junior's repro: A reserves, B charges then fails to publish.

    With a double refund B took A's in-flight bytes back, so a third writer
    could over-admit the aggregate budget. After the fix A's reservation is
    intact, B's charge is refunded, no entry exists, and a third reservation
    still obeys the cap.
    """
    nbytes = zcr.entry_bytes_for((32, 16))
    budget = 2 * nbytes                      # exactly two in-flight entries
    payload, key, coords, reset, nbytes = _entry_fixture(
        tmp_path, budget=budget
    )
    writer_a = zcr._Store(payload, zcr.ROLE_COUNTS)   # writer A (own view)
    writer_b = zcr._Store(payload, zcr.ROLE_COUNTS)   # writer B (own view)

    assert writer_a._ledger.reserve(nbytes) == "ok"   # A: in flight
    assert writer_a._ledger.snapshot()["reserved"] == nbytes

    def _boom(src_path, dst_path):
        raise OSError("rename failed")

    monkeypatch.setattr(zcr.os, "replace", _boom)
    writer_b.store(key, coords, reset)                # B: reserve, charge, fail

    snap = writer_a._ledger.snapshot()
    assert snap["damaged"] is False
    assert snap["reserved"] == nbytes, "A's in-flight reservation was consumed"
    assert snap["committed"] == 0, "B's charge was not refunded"
    assert not os.path.exists(writer_b._entry_path(key)), "B published anyway"
    assert _entries(payload) == []
    assert snap["skip.io_error"] == 1

    # a THIRD writer respects the aggregate cap (A still holds its bytes)
    writer_c = zcr._Store(payload, zcr.ROLE_COUNTS)
    assert writer_c._ledger.reserve(nbytes) == "ok"
    assert writer_c._ledger.reserve(1) == "budget"


def test_commit_failure_refunds_only_the_reservation(tmp_path, monkeypatch):
    nbytes = zcr.entry_bytes_for((32, 16))
    payload, key, coords, reset, nbytes = _entry_fixture(
        tmp_path, budget=2 * nbytes
    )
    writer_a = zcr._Store(payload, zcr.ROLE_COUNTS)
    writer_b = zcr._Store(payload, zcr.ROLE_COUNTS)
    assert writer_a._ledger.reserve(nbytes) == "ok"
    monkeypatch.setattr(writer_b._ledger, "commit", lambda n: False)
    writer_b.store(key, coords, reset)
    snap = writer_a._ledger.snapshot()
    assert snap["reserved"] == nbytes       # A untouched
    assert snap["committed"] == 0           # B never charged
    assert _entries(payload) == []
    assert snap["skip.ledger"] == 1


def test_successful_publish_refunds_nothing(tmp_path):
    nbytes = zcr.entry_bytes_for((32, 16))
    payload, key, coords, reset, nbytes = _entry_fixture(
        tmp_path, budget=2 * nbytes
    )
    writer = zcr._Store(payload, zcr.ROLE_COUNTS)
    writer.store(key, coords, reset)
    snap = writer._ledger.snapshot()
    assert snap["reserved"] == 0
    assert snap["committed"] == nbytes
    assert snap["writes"] == 1
    assert len(_entries(payload)) == 1


def test_release_underflow_fails_closed_and_never_clamps(tmp_path):
    """A refund larger than the shared ``reserved`` must not eat other bytes."""
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    holder = zcr._Ledger(str(path), 1000, "tok")
    assert holder.reserve(100) == "ok"
    before = path.read_bytes()

    other = zcr._Ledger(str(path), 1000, "tok")
    assert other.release(200) is False
    assert other.damage_reason == "release_underflow"
    assert path.read_bytes() == before          # nothing clamped, nothing written
    # the 100 B reservation is still there for a healthy reader
    assert zcr._Ledger(str(path), 1000, "tok").snapshot()["reserved"] == 100
    # and the damaged view refuses everything from now on
    assert other.reserve(1) == "ledger"


def test_commit_underflow_fails_closed(tmp_path):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    holder = zcr._Ledger(str(path), 1000, "tok")
    assert holder.reserve(100) == "ok"
    before = path.read_bytes()
    other = zcr._Ledger(str(path), 1000, "tok")
    assert other.commit(200) is False
    assert other.damage_reason == "commit_underflow"
    assert path.read_bytes() == before
    snap = zcr._Ledger(str(path), 1000, "tok").snapshot()
    assert snap["reserved"] == 100 and snap["committed"] == 0


def test_uncommit_underflow_fails_closed(tmp_path):
    path = tmp_path / "ledger"
    _new_ledger(path, 1000)
    holder = zcr._Ledger(str(path), 1000, "tok")
    assert holder.reserve(100) == "ok"
    assert holder.commit(100) is True
    before = path.read_bytes()
    other = zcr._Ledger(str(path), 1000, "tok")
    assert other.uncommit(200) is False
    assert other.damage_reason == "committed_underflow"
    assert path.read_bytes() == before
    snap = zcr._Ledger(str(path), 1000, "tok").snapshot()
    assert snap["committed"] == 100


def test_prune_still_credits_the_ledger(tmp_path):
    src, pat = _pair()
    key, ok, _ = zcr.frame_entry_key(
        frame_id="p.fits", src_wcs=src, patch_wcs=pat, src_shape=(32, 32),
        out_shape=(32, 16),
    )
    assert ok
    nbytes = zcr.entry_bytes_for((32, 16))
    payload, _key, coords, reset, nbytes = _entry_fixture(
        tmp_path, budget=2 * nbytes
    )
    writer = zcr._Store(payload, zcr.ROLE_COUNTS)
    writer.store(key, coords, reset)
    assert writer._ledger.snapshot()["committed"] == nbytes
    writer.prune([key])
    snap = writer._ledger.snapshot()
    assert snap["committed"] == 0
    assert snap["pruned"] == 1
    assert _entries(payload) == []


# ---------------------------------------------------------------------------
# 12. RE-2 — the same properties across REAL processes (different pid buckets)
# ---------------------------------------------------------------------------
def _raise_rename(src_path, dst_path):
    raise OSError("rename failed")


def _child_store_with_failing_publish(args):
    """Child process: a real store() whose os.replace fails after the charge."""
    payload, key, src_hdr, pat_hdr, out_shape = args
    from astropy.wcs import WCS

    from zemosaic.core.zegrid import coord_reuse as _zcr
    from zemosaic.core.zegrid import execution as _zxe

    _zcr.os.replace = _raise_rename
    src, pat = WCS(src_hdr), WCS(pat_hdr)
    coords, reset = _zxe.geometric_coords(src, pat, out_shape, (32, 32))
    store = _zcr._Store(payload, _zcr.ROLE_COUNTS)
    store.store(key, coords, reset)
    return True


def _child_double_refund(args):
    """Child process: the OLD bug shape (commit then uncommit then release)."""
    ledger_path, budget, token, nbytes = args
    from zemosaic.core.zegrid import coord_reuse as _zcr

    led = _zcr._Ledger(ledger_path, budget, token)
    reserved = led.reserve(nbytes) == "ok"
    committed = led.commit(nbytes)
    uncommitted = led.uncommit(nbytes)
    released = led.release(nbytes)          # must NOT touch another pid's bytes
    return (reserved, committed, uncommitted, released, led.damage_reason)


def test_cross_process_failed_publish_keeps_the_other_writer_reservation(
    tmp_path,
):
    if not zcr.platform_supported():
        pytest.skip("no cross-process ledger transport on this platform")
    nbytes = zcr.entry_bytes_for((32, 16))
    budget = 2 * nbytes
    payload, key, coords, reset, nbytes = _entry_fixture(tmp_path, budget=budget)
    src, pat = _pair()
    # the PARENT (writer A) holds an in-flight reservation in its own bucket
    holder = zcr._Ledger(payload["ledger"], budget, payload["token"])
    assert holder.reserve(nbytes) == "ok"

    ctx = _proc_context()
    with ctx.Pool(1) as pool:
        pool.apply(
            _child_store_with_failing_publish,
            ((
                payload, key,
                src.to_header(relax=True).tostring(),
                pat.to_header(relax=True).tostring(),
                (32, 16),
            ),),
        )
    snap = holder.snapshot()
    assert snap["damaged"] is False
    assert snap["reserved"] == nbytes, "the child consumed the parent's bytes"
    assert snap["committed"] == 0, "the child's charge was not refunded"
    assert snap["peak_committed"] == nbytes  # charged before visibility
    assert _entries(payload) == []
    # a third writer still obeys the cap
    third = zcr._Ledger(payload["ledger"], budget, payload["token"])
    assert third.reserve(nbytes) == "ok"
    assert third.reserve(1) == "budget"


def test_cross_process_double_refund_is_refused_not_stolen(tmp_path):
    if not zcr.platform_supported():
        pytest.skip("no cross-process ledger transport on this platform")
    ledger_path = str(tmp_path / "ledger")
    budget = 10_368
    nbytes = 5_184
    _new_ledger(ledger_path, budget)
    holder = zcr._Ledger(ledger_path, budget, "tok")
    assert holder.reserve(nbytes) == "ok"      # writer A (this process)

    ctx = _proc_context()
    with ctx.Pool(1) as pool:
        result = pool.apply(
            _child_double_refund, ((ledger_path, budget, "tok", nbytes),)
        )
    reserved, committed, uncommitted, released, reason = result
    assert reserved is True and committed is True and uncommitted is True
    assert released is False, "the child released bytes it no longer held"
    assert reason == "release_underflow"
    snap = holder.snapshot()
    assert snap["damaged"] is False
    assert snap["reserved"] == nbytes, "writer A's reservation was consumed"
    assert snap["committed"] == 0


def _child_release_with_inherited_ledger(args):
    """Fork child: reuse the INHERITED _Ledger object to refund A's bytes."""
    ledger, nbytes = args
    return ledger.release(nbytes), ledger.damage_reason


def test_forked_child_cannot_refund_the_parent_reservation(tmp_path):
    """A forked child inherits the object but is a DIFFERENT writer."""
    if zcr.platform_backend() != zcr._BACKEND_POSIX:
        pytest.skip("fork() semantics only exist on POSIX")
    path = tmp_path / "ledger"
    budget = 10_368
    nbytes = 5_184
    _new_ledger(path, budget)
    parent = zcr._Ledger(str(path), budget, "tok")
    assert parent.reserve(nbytes) == "ok"
    assert parent.snapshot()["reserved"] == nbytes

    ctx = _proc_context()
    with ctx.Pool(1) as pool:
        result = pool.apply(
            _child_release_with_inherited_ledger, ((parent, nbytes),)
        )
    released, reason = result
    assert released is False, "the forked child refunded the parent's bytes"
    assert reason == "release_underflow"
    snap = parent.snapshot()
    assert snap["reserved"] == nbytes
    assert snap["damaged"] is False
