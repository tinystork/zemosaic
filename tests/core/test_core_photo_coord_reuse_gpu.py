"""ZM-WCS-REUSE-R4 — experimental GPU Pairs route over the Counts coord scratch.

Focused, bounded evidence for ONE step: the EXISTING GPU pairs route
(``photometric._pair_worker`` -> ``gpu_photometry.reproject_via_client`` ->
``execution.reproject_cropped_fast`` -> ``geometric_coords``) can consume the
EXACT validated Counts coordinate entry through the SAME seam the CPU route
already uses, but ONLY behind an EXTRA explicit internal experiment opt-in that
defaults to False.

What these tests assert (and what they do NOT claim):

* without the extra opt-in a GPU-requested run is still visibly REFUSED, and
  the opt-in cannot bypass any normal PLAN disk/budget gate;
* at the REAL ``reproject_via_client`` / ``_pair_worker`` seam a fake GPU client
  (scipy-backed ``map_channels``, the P5 pair shape) is served a stored entry:
  RGB and ``geom`` are byte-identical to the fresh computation, the science
  receipts are identical, exactly ONE ``map_channels`` call happens and the
  adapter reports exactly ONE coords upload for the three channels;
* an injected owner failure mid-lease falls back to the historical CPU path on
  the same decoded CHW with identical science, writes nothing from the pairs
  role and removes the run scratch through the real lifecycle wrapper;
* a changed identity cannot hit: the stored entry is rejected and the value
  used is the freshly computed one.

There is NO real CUDA execution here (no cupy, no owner process); a fake client
is not a GPU qualification. Native Windows/NTFS and a real-device run remain
separate gates.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates as scipy_map

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import coord_reuse as zcr  # noqa: E402
from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import geometry as zg  # noqa: E402
from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402
from zemosaic.core.zegrid.executor import ExecutorConfig  # noqa: E402

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@pytest.fixture(autouse=True)
def _isolate():
    """No store/client leaks; restore the module globals these tests touch."""
    forced = zxe._REPROJECT_FORCE_FALLBACK
    r_full, r_sup = zph._GAUGE_R_FULL, zph._GAUGE_R_SUP
    pair_profile, wcs_profile = zph._GAUGE_PAIR_PROFILE, zph._GAUGE_WCS_PROFILE
    zcr.shutdown(None)
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass
    yield
    zcr.shutdown(None)
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass
    zph._GAUGE_R_FULL, zph._GAUGE_R_SUP = r_full, r_sup
    zph._GAUGE_PAIR_PROFILE = pair_profile
    zph._GAUGE_WCS_PROFILE = wcs_profile
    zxe._REPROJECT_FORCE_FALLBACK = forced


# ---------------------------------------------------------------------------
# helpers (deterministic, no handwritten science)
# ---------------------------------------------------------------------------
def _wcs(shape, crpix=(16.5, 16.5), *, crval=210.0, rot=0.0, flip=False):
    th = np.deg2rad(rot)
    s = 0.001 * (-1.0 if flip else 1.0)
    rotm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    cd = rotm @ np.array([[-s, 0.0], [0.0, s]])
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [float(crpix[0]), float(crpix[1])]
    w.wcs.crval = [float(crval), 54.0]
    w.wcs.cd = cd
    w.array_shape = (int(shape[0]), int(shape[1]))
    return w


def _request(root, **kw):
    kw.setdefault("max_scratch_bytes", 8 << 20)
    kw.setdefault("free_space_margin_bytes", 16 << 20)
    return zcr.CoordReuseRequest(enabled=True, scratch_root=str(root), **kw)


def _begin(tmp_path, out_shape=(32, 32), **kw):
    root = tmp_path / "scratch"
    root.mkdir()
    req = _request(root, **kw)
    plan = zcr.plan_coord_reuse(
        req, entry_bytes=[zcr.entry_bytes_for(out_shape)]
    )
    assert plan.enabled, plan.reason
    payload, why = zcr.begin(plan)
    assert payload is not None, why
    return plan, payload


class _StackStubClient:
    """Fake GPU client exposing ONLY the P5 pair seam (no CUDA anywhere)."""

    def __init__(self, fail_at=None, reason="owner_timeout"):
        self.calls = []
        self.map_channels_calls = 0
        self.fail_at = fail_at
        self.reason = reason

    def map_channel(self, *_a, **_k):  # pragma: no cover - seam must win
        raise AssertionError("the pair seam must win over the channel seam")

    def map_channels(self, chw, coords, order=1, mode="constant", cval=np.nan):
        self.map_channels_calls += 1
        stack = np.ascontiguousarray(chw, dtype=np.float64)
        for ch in range(stack.shape[0]):
            if self.fail_at is not None and ch == self.fail_at:
                raise zgph.GpuPhotometryUnavailable(self.reason)
            plane = scipy_map(stack[ch], coords, order=order, mode=mode,
                              cval=cval)
            self.calls.append({"coords_upload": ch == 0,
                               "out_px": int(coords.shape[1])})
            yield plane

    def pop_call_stats(self):
        out, self.calls = self.calls, []
        return out


def _tiny_pair_setup():
    h = w = 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=-1).astype(
        np.float32
    )
    src = _wcs((h, w))
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [32.87, 32.21]
    pat.array_shape = (h, w)
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("t"), source_path="t", shape_hw=(h, w),
        wcs_header=src.to_header(relax=True).tostring(),
    )
    header = pat.to_header(relax=True).tostring()
    zph._GAUGE_R_FULL = np.ascontiguousarray(rgb)
    zph._GAUGE_R_SUP = np.ones((h, w), dtype=bool)
    task = (1, lambda _f: rgb, frame, (0, h, 0, w), header, (h, w),
            "sky_mean", "noise_variance", False, None)
    return rgb, task


def _seed_pair_entry(payload, task):
    """Write the EXACT counts entry for the pair's own (src, patch) identity."""
    frame = task[2]
    src = frame.wcs()
    pat = WCS(task[4])
    h, w = task[5]
    zcr.arm(payload, zcr.ROLE_COUNTS)
    mask = zxe.geometric_support_mask(
        src, pat, (h, w), (h, w), frame_ref=frame.frame_id.logical_path
    )
    assert int(mask.sum()) > 0
    return src, pat


# ---------------------------------------------------------------------------
# 1. PLAN: the extra opt-in is required and cannot bypass a normal refusal
# ---------------------------------------------------------------------------
def test_gpu_plan_is_refused_without_the_extra_opt_in(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    req = _request(root)
    plan = zcr.plan_coord_reuse(
        req, entry_bytes=[zcr.entry_bytes_for((32, 32))], gpu_requested=True
    )
    assert plan.enabled is False
    assert plan.reason == "gpu_requested_not_qualified"
    assert plan.gpu_experimental is False

    diag = zcr.diagnostic(plan, {}, scratch_removed=None)
    assert diag["gpu"] == "not_qualified_prototype"
    assert diag["enabled"] is False


def test_gpu_plan_needs_both_the_opt_in_and_the_normal_disk_gates(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    req = _request(root, experimental_gpu_reuse=True)
    plan = zcr.plan_coord_reuse(
        req, entry_bytes=[zcr.entry_bytes_for((32, 32))], gpu_requested=True
    )
    assert plan.enabled is True
    assert plan.gpu_experimental is True
    assert zcr.diagnostic(plan, {}, scratch_removed=None)["gpu"] == (
        "experimental_opt_in_unqualified"
    )

    # A non-GPU plan still reports the historical value.
    cpu_plan = zcr.plan_coord_reuse(
        _request(root), entry_bytes=[zcr.entry_bytes_for((32, 32))]
    )
    assert zcr.diagnostic(cpu_plan, {}, scratch_removed=None)["gpu"] == (
        "not_qualified_prototype"
    )

    # The opt-in NEVER widens a disk/budget refusal.
    too_small = zcr.CoordReuseRequest(
        enabled=True, max_scratch_bytes=1024,
        free_space_margin_bytes=1 << 20, scratch_root=str(root),
        experimental_gpu_reuse=True,
    )
    refused = zcr.plan_coord_reuse(
        too_small, entry_bytes=[zcr.entry_bytes_for((64, 64))],
        gpu_requested=True,
    )
    assert refused.enabled is False
    assert refused.reason == "budget_below_worst_case"
    assert refused.gpu_experimental is False


# ---------------------------------------------------------------------------
# 2. REAL seam: reproject_via_client -> reproject_cropped_fast -> store hit
# ---------------------------------------------------------------------------
def test_gpu_client_seam_consumes_the_stored_coords_byte_identically(tmp_path):
    _rgb, task = _tiny_pair_setup()
    frame = task[2]
    src, pat = frame.wcs(), WCS(task[4])
    h, w = task[5]
    chw = np.ascontiguousarray(
        np.random.default_rng(3).normal(1.0, 0.2, size=(3, h, w))
        .astype(np.float32)
    )

    # Reference: the exact historical GPU-seam computation with NO store.
    zgph._CLIENT = _StackStubClient()
    fresh_out, fresh_geom = zgph.reproject_via_client(chw, src, pat, (h, w))

    plan, payload = _begin(tmp_path, out_shape=(h, w))
    _seed_pair_entry(payload, task)
    assert zcr.snapshot()["writes"] == 1
    zcr.arm(payload, zcr.ROLE_PAIRS)

    stub = _StackStubClient()
    zgph.init_client(None)
    zgph._CLIENT = stub  # the real seam reads this module global
    hit_out, hit_geom = zgph.reproject_via_client(
        chw, src, pat, (h, w), frame_ref=frame.frame_id.logical_path
    )

    assert stub.map_channels_calls == 1
    assert sum(1 for c in stub.calls if c["coords_upload"]) == 1
    assert len(stub.calls) == 3
    # byte-identical RGB (incl. NaN) and geometric support
    assert np.array_equal(hit_out, fresh_out, equal_nan=True)
    assert np.array_equal(hit_geom, fresh_geom)
    snap = zcr.snapshot()
    assert snap["hits"] == 1
    assert snap["misses"] == 0
    assert plan.enabled is True


# ---------------------------------------------------------------------------
# 3. product pair worker: same receipt with and without a stored hit
# ---------------------------------------------------------------------------
def test_pair_worker_gpu_route_is_identical_with_a_stored_hit(tmp_path, monkeypatch):
    # WCS-P0 is required: this test is about the P0 identity, not just P3.
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    _rgb, task = _tiny_pair_setup()

    base_stub = _StackStubClient()
    monkeypatch.setattr(zgph, "_CLIENT", base_stub)
    receipt_base = zph._pair_worker(task)
    assert receipt_base["gpu_route"] == "gpu"
    assert base_stub.map_channels_calls == 1
    base_block = receipt_base["reproject_detail"]["gpu_attempt"]
    assert base_block["coord_path"] == "pixel_to_pixel"
    assert base_block["stages_available"] is True

    _plan, payload = _begin(tmp_path, out_shape=(32, 32))
    _seed_pair_entry(payload, task)
    zcr.arm(payload, zcr.ROLE_PAIRS)

    reuse_stub = _StackStubClient()
    monkeypatch.setattr(zgph, "_CLIENT", reuse_stub)
    receipt_reuse = zph._pair_worker(task)
    assert receipt_reuse["gpu_route"] == "gpu"
    assert reuse_stub.map_channels_calls == 1
    # P3 drains the adapter samples into the receipt: still exactly ONE coords
    # upload for the three channels.
    detail = receipt_reuse["reproject_detail"]["gpu_attempt"]
    assert len(detail["client_channels"]) == 3
    assert sum(1 for c in detail["client_channels"] if c["coords_upload"]) == 1

    assert zcr.snapshot()["hits"] == 1
    assert receipt_reuse["gpu_reason"] is None
    assert receipt_reuse["gpu_route"] == receipt_base["gpu_route"]
    hit_block = receipt_reuse["reproject_detail"]["gpu_attempt"]
    # Rework-1 F1: a validated stored pair is pixel_to_pixel, NOT a
    # reproject_interp fallback; the child marks are absent (never forged 0)
    # and the transform identity is stable across hit and miss.
    assert hit_block["coord_path"] == "pixel_to_pixel"
    assert hit_block["stages_available"] is False
    assert hit_block["stages_unavailable_reason"] == "coord_reuse_hit"
    assert hit_block["coord_source"] == "stored"
    assert hit_block["coord_reuse_hit"] is True
    assert "grid_build_s" not in hit_block
    assert "wcs_coords_s" not in hit_block
    assert (
        hit_block["identity"]["transform_key"]
        == base_block["identity"]["transform_key"]
    )
    assert np.array_equal(
        receipt_reuse["coeff"], receipt_base["coeff"], equal_nan=True
    )
    assert receipt_reuse["raw_weight"] == receipt_base["raw_weight"]
    assert np.array_equal(receipt_reuse["norm_active"], receipt_base["norm_active"])
    assert np.array_equal(
        receipt_reuse["weight_active"], receipt_base["weight_active"]
    )


# ---------------------------------------------------------------------------
# 3b. CPU hit-vs-miss: the P0 identity must not split one transform
# ---------------------------------------------------------------------------
def test_cpu_pair_hit_and_miss_share_the_same_p0_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    monkeypatch.setattr(zgph, "_CLIENT", None)
    _rgb, task = _tiny_pair_setup()

    miss = zph._pair_worker(task)
    assert miss["gpu_route"] == "cpu"
    miss_block = miss["reproject_detail"]["cpu_route"]
    assert miss_block["coord_path"] == "pixel_to_pixel"
    assert miss_block["stages_available"] is True
    assert miss_block["identity"]["coord_path"] == "pixel_to_pixel"

    _plan, payload = _begin(tmp_path, out_shape=(32, 32))
    _seed_pair_entry(payload, task)
    zcr.arm(payload, zcr.ROLE_PAIRS)

    hit = zph._pair_worker(task)
    assert hit["gpu_route"] == "cpu"
    hit_block = hit["reproject_detail"]["cpu_route"]
    assert hit_block["coord_path"] == "pixel_to_pixel"
    assert hit_block["identity"]["coord_path"] == "pixel_to_pixel"
    assert hit_block["stages_available"] is False
    assert hit_block["stages_unavailable_reason"] == "coord_reuse_hit"
    assert hit_block["coord_source"] == "stored"
    assert hit_block["coord_reuse_hit"] is True
    # absent child timers stay ABSENT (never a fabricated 0)
    for key in ("grid_build_s", "pixel_transform_s", "wcs_coords_s",
                "residual_s"):
        assert key not in hit_block
    assert (
        hit_block["identity"]["transform_key"]
        == miss_block["identity"]["transform_key"]
    )
    assert (
        hit_block["identity"]["destination_grid_key"]
        == miss_block["identity"]["destination_grid_key"]
    )


def test_p0_aggregator_buckets_a_hit_honestly(tmp_path, monkeypatch):
    """Hit + recompute: the two ratios use their OWN, matching denominators."""
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    _rgb, task = _tiny_pair_setup()
    zgph._CLIENT = _StackStubClient()

    # 1) a real RECOMPUTE (no store armed anywhere)
    miss = zph._pair_worker(task)
    miss_block = miss["reproject_detail"]["gpu_attempt"]
    assert miss_block["stages_available"] is True
    assert miss_block["coord_path"] == "pixel_to_pixel"

    # 2) the SAME pair served from a validated stored entry
    _plan, payload = _begin(tmp_path, out_shape=(32, 32))
    _seed_pair_entry(payload, task)
    zcr.arm(payload, zcr.ROLE_PAIRS)
    hit = zph._pair_worker(task)
    hit_block = hit["reproject_detail"]["gpu_attempt"]
    assert hit_block["coord_reuse_hit"] is True
    assert "wcs_coords_s" not in hit_block

    diag = zph._aggregate_wcs_diagnostic(
        [], [miss, hit], counts_meta={}, pairs_meta={}, n=3, wall_s=1.0,
        phase_cpu={}, gpu_requested=True, wcs_profile=True,
    )
    bucket = diag["routes"]["stages_availability"]["pairs:gpu"]
    assert bucket["available"] == 1
    assert bucket["unavailable"] == 1
    assert bucket["reasons"] == {"coord_reuse_hit": 1}

    # WCS statistics only from the recompute; the hit contributes no sample
    assert diag["stages"]["pairs:gpu"]["wcs_coords_s"]["n"] == 1
    assert diag["stages"]["pairs:gpu"]["grid_build_s"]["n"] == 1

    pm = diag["per_million_px"]
    assert pm["coord_grid_points"] == 32 * 32          # recompute only
    assert pm["route_attempt_grid_points"] == 2 * 32 * 32  # both attempts
    assert pm["wcs_coords_s_per_mpx"] == pytest.approx(
        miss_block["wcs_coords_s"] * 1e6 / (32 * 32)
    )
    total_route = (
        float(miss_block["route_total_s"]) + float(hit_block["route_total_s"])
    )
    assert pm["route_total_s_per_mpx"] == pytest.approx(
        total_route * 1e6 / (2 * 32 * 32)
    )
    # The OLD bug used coord_grid_points here, which inflated the ratio.
    assert pm["route_total_s_per_mpx"] < total_route * 1e6 / (32 * 32)

    # the transform identity is still recorded once per attempt, same key
    top = diag["identity"]["transform"]["top_keys"]
    assert len(top) == 1
    assert top[0]["count"] == 2
    assert top[0]["coord_paths"] == ["pixel_to_pixel"]
    assert top[0]["phases"] == ["pairs"]


# ---------------------------------------------------------------------------
# 4. injected owner failure: CPU fallback, parity, cleanup, no extra writes
# ---------------------------------------------------------------------------
def test_owner_failure_mid_lease_falls_back_and_cleans_the_scratch(
        tmp_path, monkeypatch):
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    _rgb, task = _tiny_pair_setup()

    monkeypatch.setattr(zgph, "_CLIENT", _StackStubClient())
    receipt_base = zph._pair_worker(task)
    assert receipt_base["gpu_route"] == "gpu"
    base_key = (
        receipt_base["reproject_detail"]["gpu_attempt"]["identity"]
        ["transform_key"]
    )

    _plan, payload = _begin(tmp_path, out_shape=(32, 32))
    _seed_pair_entry(payload, task)
    zcr.arm(payload, zcr.ROLE_PAIRS)
    writes_before = zcr.snapshot()["writes"]

    failing = _StackStubClient(fail_at=2)
    monkeypatch.setattr(zgph, "_CLIENT", failing)

    state: dict = {}

    def _run(t):
        out = zph._pair_worker(t)
        state["snap"] = zcr.snapshot()
        state["entries"] = len(
            [p for p in os.listdir(payload["entries_dir"])]
        )
        return out

    wrapped = zph._coord_reuse_lifecycle(_run)
    receipt = wrapped(task)

    assert receipt["gpu_route"] == "cpu_fallback:owner_timeout"
    assert receipt["gpu_reason"] == "owner_timeout"
    # parity with the served GPU route and with a plain CPU run
    assert np.array_equal(
        receipt["coeff"], receipt_base["coeff"], equal_nan=True
    )
    assert receipt["raw_weight"] == receipt_base["raw_weight"]
    assert np.array_equal(receipt["norm_active"], receipt_base["norm_active"])
    # the pairs role is read-only: the fallback added NO stored entry
    assert state["snap"]["writes"] == writes_before
    assert state["entries"] == 1
    # two channels were served before the injected failure
    assert len(failing.calls) == 2
    # Rework-1 F1: failure classification is preserved even though the failed
    # GPU attempt had consumed a stored coordinate pair, and the separate CPU
    # retry is labelled honestly rather than folded into a "successful" GPU.
    detail = receipt["reproject_detail"]
    gpu_block = detail["gpu_attempt"]
    cpu_block = detail["cpu_route"]
    assert gpu_block["route"] == "gpu_attempt_failed"
    assert gpu_block["attempt"] == "failed"
    assert gpu_block["coord_path"] == "pixel_to_pixel"
    assert gpu_block["coord_source"] == "stored"
    assert gpu_block["coord_reuse_hit"] is True
    assert gpu_block["stages_available"] is False
    assert gpu_block["stages_unavailable_reason"].startswith(
        "gpu_attempt_failed:"
    )
    assert "grid_build_s" not in gpu_block
    assert cpu_block["route"] == "cpu_fallback"
    assert cpu_block["attempt"] == "retry"
    assert cpu_block["coord_path"] == "pixel_to_pixel"
    assert cpu_block["coord_source"] == "stored"
    assert cpu_block["stages_unavailable_reason"] == "coord_reuse_hit"
    assert (
        gpu_block["identity"]["transform_key"]
        == cpu_block["identity"]["transform_key"]
        == base_key
    )

    # Rework-2: the route denominator counts BOTH attempts (failed GPU + CPU
    # retry), each on its own 32x32 output grid, while the WCS denominator
    # stays empty because neither block reports measured coordinate stages.
    diag = zph._aggregate_wcs_diagnostic(
        [], [receipt], counts_meta={}, pairs_meta={}, n=3, wall_s=1.0,
        phase_cpu={}, gpu_requested=True, wcs_profile=True,
    )
    pm = diag["per_million_px"]
    assert pm["coord_grid_points"] == 0
    assert pm["wcs_coords_s_per_mpx"] is None       # no false zero
    assert pm["route_attempt_grid_points"] == 2 * 32 * 32
    total_route = float(gpu_block["route_total_s"]) + float(
        cpu_block["route_total_s"]
    )
    assert pm["route_total_s_per_mpx"] == pytest.approx(
        total_route * 1e6 / (2 * 32 * 32)
    )
    assert pm["route_total_s_per_mpx"] > 0.0

    # the lifecycle wrapper removed the run scratch (no leftover entry files)
    assert not os.path.exists(payload["scratch"])


# ---------------------------------------------------------------------------
# 5. changed identity can never hit
# ---------------------------------------------------------------------------
def test_changed_identity_cannot_hit_and_recomputes(tmp_path):
    _rgb, task = _tiny_pair_setup()
    frame = task[2]
    src, pat = frame.wcs(), WCS(task[4])
    h, w = task[5]
    chw = np.ascontiguousarray(
        np.random.default_rng(5).normal(1.0, 0.2, size=(3, h, w))
        .astype(np.float32)
    )

    _plan, payload = _begin(tmp_path, out_shape=(h, w))
    _seed_pair_entry(payload, task)
    zcr.arm(payload, zcr.ROLE_PAIRS)
    hits_before = zcr.snapshot()["hits"]

    # 1-ULP CRVAL change: the P0 raw-representation digest must differ.
    moved = frame.wcs()
    moved.wcs.crval = [np.nextafter(moved.wcs.crval[0], 1e9), moved.wcs.crval[1]]
    with pytest.raises(zgph.GpuPhotometryUnavailable):
        # no client attached -> the seam refuses before any GPU work
        zgph.reproject_via_client(chw, moved, pat, (h, w), frame_ref="t")
    assert zcr.snapshot()["hits"] == hits_before

    stub = _StackStubClient()
    zgph._CLIENT = stub
    changed_out, changed_geom = zgph.reproject_via_client(
        chw, moved, pat, (h, w), frame_ref="t"
    )
    fresh_out, fresh_geom = zxe.reproject_cropped_fast(
        chw, moved, pat, (h, w)
    )
    assert np.array_equal(changed_out, fresh_out, equal_nan=True)
    assert np.array_equal(changed_geom, fresh_geom)
    assert zcr.snapshot()["hits"] == hits_before


# ---------------------------------------------------------------------------
# 6. gauge wiring: GPU requested + extra opt-in admits the CPU pairs reuse
# ---------------------------------------------------------------------------
_TINY_ARRAYS: dict = {}


def _tiny_decode(frame):
    return _TINY_ARRAYS[frame.frame_id.logical_path]


def _tiny_gauge_setup(size=32):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    base = 1.0 + 0.5 * np.exp(
        -((xx - 16.0) ** 2 + (yy - 18.0) ** 2) / (2 * 9.0 ** 2)
    )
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
                frame_id=zg.FrameId(fid), source_path=fid,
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


def test_gauge_gpu_requested_still_refuses_without_the_opt_in(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    root = tmp_path / "scratch"
    root.mkdir()
    req = _request(root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20)
    diag: dict = {}
    baseline, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "base"), workers=1,
    )
    got, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "on"), workers=1,
        diagnostics=diag, coord_reuse=req,
        gpu_photometry={"requested": True},
    )
    _assert_gauge_identical(baseline, got)
    block = diag["coord_reuse"]
    assert block["enabled"] is False
    assert block["reason"] == "gpu_requested_not_qualified"
    assert block["gpu"] == "not_qualified_prototype"


def test_gauge_gpu_requested_with_opt_in_is_bitwise_and_bounded(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    baseline, ids_a = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "base"), workers=1,
    )
    root = tmp_path / "scratch"
    root.mkdir()
    req = _request(root, max_scratch_bytes=4 << 20,
                   free_space_margin_bytes=8 << 20,
                   experimental_gpu_reuse=True)
    diag: dict = {}
    got, ids_b = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "on"), workers=1,
        diagnostics=diag, coord_reuse=req,
        gpu_photometry={"requested": True},
    )
    assert ids_a == ids_b
    _assert_gauge_identical(baseline, got)
    block = diag["coord_reuse"]
    assert block["enabled"] is True
    assert block["gpu"] == "experimental_opt_in_unqualified"
    assert block["hits"] >= 2
    assert block["entries_written"] == 3
    assert block["scratch_removed"] is True
    assert not any(root.iterdir())

# ---------------------------------------------------------------------------
# 7. OPTIONAL real-device smoke (no install, skipped on a CPU-only host)
# ---------------------------------------------------------------------------
def _cuda_device_count() -> int:
    import subprocess

    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c",
             "import cupy\nprint(int(cupy.cuda.runtime.getDeviceCount()))\n"],
            capture_output=True, text=True, timeout=120,
        )
    except Exception:  # noqa: BLE001
        return 0
    if proc.returncode != 0:
        return 0
    try:
        return int((proc.stdout or "0").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return 0


@pytest.mark.skipif(_cuda_device_count() <= 0, reason="no CUDA device on this host")
def test_real_device_owner_consumes_stored_coords_smoke(tmp_path):
    """Tiny bounded REAL owner check: stored coords -> one upload -> same output.

    This is NOT a qualification: one small array on one local device. It proves
    that the opt-in seam delivers a validated stored coords entry to the real
    owner/lease and that the product-visible result is unchanged.
    """
    import subprocess

    code = r'''
import json, os, sys, tempfile, shutil, threading
import numpy as np
sys.path.insert(0, __SRC__)
from multiprocessing import shared_memory as shm
import multiprocessing as mp
from astropy.wcs import WCS
from zemosaic.core.zegrid import execution as zxe
from zemosaic.core.zegrid import gpu_photometry as zgph
from zemosaic.core.zegrid import coord_reuse as zcr

h = w = 32
src = WCS(naxis=2)
src.wcs.ctype = ["RA---TAN", "DEC--TAN"]
src.wcs.crpix = [16.5, 16.5]
src.wcs.crval = [210.0, 54.0]
src.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
src.array_shape = (h, w)
pat = WCS(src.to_header(relax=True))
pat.wcs.crpix = [32.87, 32.21]
pat.array_shape = (h, w)
chw = np.ascontiguousarray(
    np.random.default_rng(1).normal(1.0, 0.1, size=(3, h, w)).astype(np.float32)
)
expected_rgb, expected_geom = zxe.reproject_cropped_fast(chw, src, pat, (h, w))

root = tempfile.mkdtemp(prefix="zmr4-")
req = zcr.CoordReuseRequest(
    enabled=True, max_scratch_bytes=8 << 20,
    free_space_margin_bytes=16 << 20, scratch_root=root,
    experimental_gpu_reuse=True,
)
plan = zcr.plan_coord_reuse(
    req, entry_bytes=[zcr.entry_bytes_for((h, w))], gpu_requested=True
)
assert plan.enabled, plan.reason
payload, why = zcr.begin(plan)
assert payload is not None, why
zcr.arm(payload, zcr.ROLE_COUNTS)
zxe.geometric_support_mask(src, pat, (h, w), (h, w), frame_ref="real")
zcr.arm(payload, zcr.ROLE_PAIRS)

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, h * w, h * w
token = "r4smoke_%d" % os.getpid()
segs = []
for name, size in (
    ("meta", slots * zgph._META_LEN * 4), ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8), ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4), ("stats", zgph.OWNER_STATS_BYTES)):
    segs.append(shm.SharedMemory(name="%s_%s" % (token, name), create=True, size=size))
free_q = ctx.Queue(); free_q.put(0)
opayload = {
    "slots": slots, "max_src_px": max_src, "max_area_px": max_area,
    "meta_name": segs[0].name, "src_name": segs[1].name,
    "coords_name": segs[2].name, "out_name": segs[3].name,
    "ctl_name": segs[4].name, "stats_name": segs[5].name,
    "ev_req": [ctx.Event()], "ev_done": [ctx.Event()], "free_q": free_q,
    "req_q": ctx.Queue(), "stop": ctx.Event(),
}
ready = ctx.Queue()
owner = threading.Thread(target=zgph._owner_main,
    args=(opayload, {"uuid": None, "pci_bus_id": None}, ready), daemon=True)
owner.start()
assert ready.get(timeout=120).get("ok") is True
try:
    zgph._CLIENT = zgph._Client(opayload)
    timings = {}
    rgb, geom = zgph.reproject_via_client(
        chw, src, pat, (h, w), timings=timings, frame_ref="real"
    )
    result = {
        "same32": bool(np.array_equal(rgb, expected_rgb, equal_nan=True)),
        "same_nan": bool(np.array_equal(np.isnan(rgb), np.isnan(expected_rgb))),
        "same_geom": bool(np.array_equal(geom, expected_geom)),
        "coord_reuse_hit": bool(timings.get("coord_reuse_hit")),
    }
finally:
    try:
        if zgph._CLIENT is not None:
            zgph._CLIENT.close()
    except Exception:
        pass
    zgph._CLIENT = None
    opayload["stop"].set(); opayload["req_q"].put(-1); owner.join(30)
    # The owner publishes its stats segment at loop exit, so read AFTER join.
    stats = zgph.read_owner_stats(
        np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                   buffer=segs[5].buf)
    )
    result["requests"] = int(stats["requests_done"])
    result["uploads"] = int(stats["coords_uploads"])
    result["reused"] = int(stats["coords_reused"])
    result["cache_bytes"] = int(stats["coords_cache_bytes"])
    for seg in segs:
        try:
            seg.close(); seg.unlink()
        except Exception:
            pass
    zcr.close_session()
    result["scratch_removed"] = not os.path.exists(payload["scratch"])
    shutil.rmtree(root, ignore_errors=True)
print(json.dumps(result))
'''.replace("__SRC__", repr(SRC))
    path = tmp_path / "r4_real_smoke.py"
    path.write_text(code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-B", str(path)], capture_output=True, text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["coord_reuse_hit"] is True
    assert payload["same32"] is True
    assert payload["same_nan"] is True
    assert payload["same_geom"] is True
    assert payload["requests"] == 3
    assert payload["uploads"] == 1 and payload["reused"] == 2
    assert payload["cache_bytes"] == 16 * 32 * 32
    assert payload["scratch_removed"] is True
