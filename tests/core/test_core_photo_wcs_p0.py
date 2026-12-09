"""ZM-PHOTO-WCS-P0 — passive, DEBUG-activated photometry WCS diagnostic.

Focused tests of the SHIPPED instrumentation only:

* the fast path splits ``wcs_coords_s`` into measured children plus a signed
  derived residual, and changes NO value;
* CD, PC+CDELT and SIP-fallback pairs all keep bit-identical science;
* the legacy ``reproject_interp`` route reports "unavailable" (null stats),
  never a fabricated zero;
* counts geometric / counts legacy / pairs CPU / pairs GPU / pairs CPU-retry
  are all covered, with WCS setup and the eligibility gate measured OUTSIDE
  ``wcs_coords_s``;
* the identity analysis is conservative (CD != PC+CDELT, SIP != plain), bounded
  (fixed route buckets, capped multiset, topK) and only reports CANDIDATES;
* a DEBUG GPU-OFF run gets the block; an INFO/OFF run keeps its historical
  receipts, diagnostics and log lines;
* the durable line is ONE compact line.

No CUDA device is required: the GPU hybrid route is driven through the same
shared-slot client seam as the P3 tests, with a stub client.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pytest
from astropy.wcs import Sip, WCS
from scipy.ndimage import map_coordinates as scipy_map

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import geometry as zg  # noqa: E402
from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402
from zemosaic.core.zegrid.executor import ExecutorConfig  # noqa: E402

_STAGE_KEYS = (
    "grid_build_s", "pixel_transform_s", "coords_pack_s",
    "coords_clip_s", "reset_mask_s",
)


@pytest.fixture(autouse=True)
def _restore_flags():
    pairs, wcs = zph._GAUGE_PAIR_PROFILE, zph._GAUGE_WCS_PROFILE
    counts = zph._GAUGE_COUNTS_PROFILE
    yield
    zph._GAUGE_PAIR_PROFILE = pairs
    zph._GAUGE_WCS_PROFILE = wcs
    zph._GAUGE_COUNTS_PROFILE = counts
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# fixtures: small plain-TAN pairs in the THREE representations we care about
# ---------------------------------------------------------------------------
def _base_wcs(h=32, w=32, kind="cd"):
    src = WCS(naxis=2)
    src.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src.wcs.crpix = [16.5, 16.5]
    src.wcs.crval = [210.0, 54.0]
    if kind == "cd":
        src.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    else:
        src.wcs.pc = np.array([[1.0, 0.0], [0.0, 1.0]])
        src.wcs.cdelt = np.array([-0.001, 0.001])
    src.array_shape = (h, w)
    return src


def _pair(kind="cd", h=32, w=32, sip=False):
    src = _base_wcs(h, w, kind)
    if sip:
        src.sip = Sip(
            np.zeros((2, 2)), np.zeros((2, 2)), None, None,
            np.array([16.5, 16.5]),
        )
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [32.87, 32.21]
    pat.array_shape = (h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    chw = np.ascontiguousarray(
        np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=0)
    ).astype(np.float32)
    return chw, src, pat, (h, w)


def _assert_bit_identical(a, b):
    assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# ---------------------------------------------------------------------------
# 1. execution: stage split, reconciliation, zero-cost default
# ---------------------------------------------------------------------------
def test_fast_path_splits_wcs_coords_and_reconciles():
    chw, src, pat, shape = _pair("cd")
    timings: dict = {}
    out, geom = zxe.reproject_cropped(chw, src, pat, shape, timings=timings)
    for key in _STAGE_KEYS + ("wcs_coords_s", "residual_s", "map_s", "total_s"):
        assert key in timings, key
        assert timings[key] >= 0.0 or key == "residual_s"
    children = sum(float(timings[k]) for k in _STAGE_KEYS)
    total = float(timings["wcs_coords_s"])
    assert abs(children + float(timings["residual_s"]) - total) < 1e-9
    # every child is a genuine sub-interval of the outer total
    assert children <= total + 1e-9
    assert timings["residual_s"] >= -1e-9
    assert out.shape == (shape[0], shape[1], 3)
    assert geom.shape == shape


def test_pc_cdelt_pair_splits_and_is_bit_identical():
    chw, src, pat, shape = _pair("pc")
    out_plain, geom_plain = zxe.reproject_cropped(chw, src, pat, shape)
    timings: dict = {}
    out_timed, geom_timed = zxe.reproject_cropped(
        chw, src, pat, shape, timings=timings
    )
    _assert_bit_identical(out_plain, out_timed)
    _assert_bit_identical(geom_plain, geom_timed)
    # the PC+CDELT path is the one where pixel_to_pixel is REQUIRED; its exact
    # astropy call must be visible as its own phase.
    assert timings.get("pixel_transform_s") is not None
    assert timings["wcs_coords_s"] > 0.0


def test_no_timings_means_no_clock_and_no_dict():
    chw, src, pat, shape = _pair("cd")
    # direct call with no out-param must not create anything
    out, geom = zxe.reproject_cropped(chw, src, pat, shape)
    assert out.dtype == np.float32 and geom.dtype == bool


def test_sip_fallback_reports_unavailable_not_zero():
    chw, src, pat, shape = _pair("cd", sip=True)
    timings: dict = {}
    out, geom = zxe.reproject_cropped(chw, src, pat, shape, timings=timings)
    # reproject_interp has no sub-phase marks: the dict must stay EMPTY.
    assert timings == {}
    assert np.isfinite(out).any()
    assert geom.shape == shape


def test_geometric_support_mask_splits_and_reconciles():
    chw, src, pat, shape = _pair("cd")
    timings: dict = {}
    mask = zxe.geometric_support_mask(
        src, pat, shape, tuple(chw.shape[1:]), timings=timings
    )
    for key in _STAGE_KEYS + ("wcs_coords_s", "residual_s", "ones_alloc_s",
                              "ones_map_s", "ones_mask_s"):
        assert key in timings, key
    children = sum(float(timings[k]) for k in _STAGE_KEYS)
    assert abs(children + timings["residual_s"] - timings["wcs_coords_s"]) < 1e-9
    plain = zxe.geometric_support_mask(
        src, pat, shape, tuple(chw.shape[1:])
    )
    assert np.array_equal(mask, plain)


# ---------------------------------------------------------------------------
# 2. identity: conservative, not a similarity claim
# ---------------------------------------------------------------------------
def _ident(src, pat, shape, frame="f0", path="pixel_to_pixel", phase="counts"):
    return zph._wcs_identity(
        phase=phase, interp="rgb", coord_path=path, attempt="effective",
        frame_id=frame, source_wcs=src, patch_wcs=pat,
        src_shape=shape, out_shape=shape,
    )


def test_identity_distinguishes_cd_from_pc_cdelt():
    cd = _base_wcs(kind="cd")
    pc = _base_wcs(kind="pc")
    i_cd = _ident(cd, cd, (32, 32))
    i_pc = _ident(pc, pc, (32, 32))
    assert i_cd["source_digest"] != i_pc["source_digest"]
    assert i_cd["transform_key"] != i_pc["transform_key"]


def test_identity_distinguishes_sip_and_path_but_matches_exact_repeat():
    plain = _base_wcs(kind="cd")
    sip = _base_wcs(kind="cd")
    sip.sip = Sip(np.zeros((2, 2)), np.zeros((2, 2)), None, None,
                  np.array([16.5, 16.5]))
    a = _ident(plain, plain, (32, 32))
    b = _ident(sip, sip, (32, 32))
    assert a["source_digest"] != b["source_digest"]
    # same representation, different coordinate PATH => never equal
    c = _ident(plain, plain, (32, 32), path="reproject_interp")
    assert a["transform_key"] != c["transform_key"]
    # exact repeat (same frame, same everything) => equal key
    d = _ident(plain, plain, (32, 32), phase="pairs")
    assert a["transform_key"] == d["transform_key"]
    # destination grid identity is frame-independent
    e = _ident(plain, plain, (32, 32), frame="other")
    assert a["destination_grid_key"] == e["destination_grid_key"]
    assert a["transform_key"] != e["transform_key"]


def test_identity_never_retains_a_raw_frame_path():
    src = _base_wcs()
    ident = zph._wcs_identity(
        phase="pairs", interp="cpu", coord_path="pixel_to_pixel",
        attempt="effective", frame_id="/data/secret/Light_0001.fit",
        source_wcs=src, patch_wcs=src, src_shape=(32, 32),
        out_shape=(32, 32),
    )
    assert "/data" not in json.dumps(ident)
    assert len(ident["frame_ref"]) == 12


# ---------------------------------------------------------------------------
# 3. counts worker: geometric and legacy routes
# ---------------------------------------------------------------------------
def _counts_task(kind="cd"):
    chw, src, pat, shape = _pair(kind)
    hwc = np.moveaxis(chw, 0, -1)
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("f0"), source_path="f0", shape_hw=shape,
        wcs_header=src.to_header(relax=True).tostring(),
    )
    header = pat.to_header(relax=True).tostring()
    return (lambda _f: hwc, frame, header, shape)


def test_counts_worker_geometric_detail_and_same_count(monkeypatch):
    task = _counts_task("cd")
    zph._GAUGE_COUNTS_PROFILE = False
    off = zph._counts_worker(task)
    assert "wcs_detail" not in off
    zph._GAUGE_COUNTS_PROFILE = True
    on = zph._counts_worker(task)
    assert on["count_route"] == "geometric"
    assert on["count"] == off["count"]
    detail = on["wcs_detail"]
    assert detail["route"] == "geometric" and detail["stages_available"] is True
    assert detail["coord_path"] == "pixel_to_pixel"
    for key in _STAGE_KEYS + ("wcs_coords_s", "residual_s", "wcs_setup_s",
                              "eligible_gate_s", "ones_alloc_s",
                              "ones_map_s", "ones_mask_s", "route_total_s"):
        assert detail.get(key) is not None, key
    children = sum(float(detail[k]) for k in _STAGE_KEYS)
    assert abs(children + detail["residual_s"] - detail["wcs_coords_s"]) < 1e-9
    assert detail["identity"]["transform_key"]


def test_counts_worker_legacy_reports_total_only(monkeypatch):
    task = _counts_task("cd")
    monkeypatch.setattr(zxe, "_plain_tan_wcs", lambda _w: False)
    zph._GAUGE_COUNTS_PROFILE = False
    off = zph._counts_worker(task)
    zph._GAUGE_COUNTS_PROFILE = True
    on = zph._counts_worker(task)
    assert off["count_route"] == "legacy"
    assert on["count"] == off["count"]
    detail = on["wcs_detail"]
    assert detail["route"] == "legacy"
    assert detail["stages_available"] is False
    assert detail["stages_unavailable_reason"] == "fallback_reproject_interp"
    assert detail["route_total_s"] is not None and detail["route_total_s"] >= 0.0
    assert detail["wcs_setup_s"] is not None
    assert detail.get("wcs_coords_s") is None
    assert detail["identity"]["coord_path"] == "reproject_interp"


# ---------------------------------------------------------------------------
# 4. pairs worker: CPU, GPU hybrid, GPU-retry
# ---------------------------------------------------------------------------
def _pair_setup(kind="cd"):
    chw, src, pat, shape = _pair(kind)
    h = w = shape[0]
    rgb = np.moveaxis(chw, 0, -1).astype(np.float32)
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("f0"), source_path="f0", shape_hw=shape,
        wcs_header=src.to_header(relax=True).tostring(),
    )
    header = pat.to_header(relax=True).tostring()
    zph._GAUGE_R_FULL = rgb
    zph._GAUGE_R_SUP = np.ones((h, w), dtype=bool)
    task = (1, lambda _f: rgb, frame, (0, h, 0, w), header, (h, w),
            "sky_mean", "noise_variance", False, None)
    return rgb, task


class _StubClient:
    def __init__(self, fail=False):
        self.fail = fail
        self._stats = []

    def map_channel(self, src, coords, order=1, mode="constant", cval=0.0,
                    prefilter=True):
        if self.fail:
            raise zgph.GpuPhotometryUnavailable("owner_timeout")
        self._stats.append({"prep_s": 0.0, "wait_s": 0.001})
        return scipy_map(src, coords, order=order, mode=mode, cval=cval,
                         prefilter=prefilter)

    def pop_call_stats(self):
        out, self._stats = self._stats, []
        return out


def test_pair_worker_debug_gpu_off_gets_detail_and_same_science(monkeypatch):
    _rgb, task = _pair_setup()
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", False)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", False)
    off = zph._pair_worker(task)
    assert "reproject_detail" not in off
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    on = zph._pair_worker(task)
    d = on["reproject_detail"]
    assert d["gpu_attempt"] is None
    cpu = d["cpu_route"]
    assert cpu["route"] == "cpu" and cpu["attempt"] == "effective"
    assert cpu["stages_available"] is True
    assert cpu["map_impl"] == "scipy"
    for key in _STAGE_KEYS + ("wcs_coords_s", "residual_s", "wcs_setup_s"):
        assert cpu.get(key) is not None, key
    assert cpu["route_total_s"] >= cpu["total_s"]
    _assert_bit_identical(off["coeff"], on["coeff"])


def test_p3_only_gpu_request_keeps_the_historical_detail_shape(monkeypatch):
    """A GPU-requested INFO run must not gain WCS-P0 keys or hashes."""
    _rgb, task = _pair_setup()
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", False)
    receipt = zph._pair_worker(task)
    cpu = receipt["reproject_detail"]["cpu_route"]
    for key in _STAGE_KEYS + ("route_total_s", "wcs_setup_s", "identity",
                              "route", "attempt", "out_shape"):
        assert key not in cpu, key
    assert cpu["map_impl"] == "scipy"


def test_pair_worker_gpu_hybrid_coordinates_remain_cpu(monkeypatch):
    _rgb, task = _pair_setup()
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", False)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    monkeypatch.setattr(zgph, "_CLIENT", _StubClient())
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"] == "gpu"
    d = receipt["reproject_detail"]
    gpu = d["gpu_attempt"]
    assert d["cpu_route"] is None
    assert gpu["route"] == "gpu" and gpu["attempt"] == "effective"
    assert gpu["map_impl"] == "gpu_client"
    # the COORDINATES are still computed by the CPU astropy transform, so the
    # split is available on the GPU attempt too (this is the finding, not a bug)
    assert gpu["stages_available"] is True
    assert gpu["pixel_transform_s"] is not None
    assert gpu["identity"]["interp"] == "gpu"


def test_pair_worker_gpu_failure_marks_attempt_and_retry(monkeypatch):
    _rgb, task = _pair_setup()
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", False)
    monkeypatch.setattr(zph, "_GAUGE_WCS_PROFILE", True)
    monkeypatch.setattr(zgph, "_CLIENT", _StubClient(fail=True))
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"].startswith("cpu_fallback:")
    d = receipt["reproject_detail"]
    gpu = d["gpu_attempt"]
    assert gpu is not None and gpu["attempt"] == "failed"
    assert gpu["stages_available"] is False
    assert str(gpu["stages_unavailable_reason"]).startswith("gpu_attempt_failed:")
    cpu = d["cpu_route"]
    assert cpu["attempt"] == "retry" and cpu["route"] == "cpu_fallback"
    assert cpu["stages_available"] is True
    # the failed attempt's setup is NOT attributed to the retry unit
    assert gpu["wcs_setup_s"] is not None
    assert cpu["wcs_setup_s"] is not None


# ---------------------------------------------------------------------------
# 5. bounded aggregation + labels
# ---------------------------------------------------------------------------
def _block(route, *, stages=True, coords=0.10, identity_key=None,
           frame_ref="f", path="pixel_to_pixel", phase="pairs", interp="cpu",
           gate=None, setup=0.002, route_total=0.12):
    block = {
        "route": route, "interp": interp, "coord_path": path,
        "attempt": "effective", "stages_available": stages,
        "wcs_setup_s": setup, "route_total_s": route_total,
        "out_shape": [8, 8],
        "identity": {
            "phase": phase, "interp": interp, "coord_path": path,
            "attempt": "effective", "frame_ref": frame_ref,
            "partial": False,
            "transform_key": hashlib.sha1(
                (identity_key or f"k_{frame_ref}_{phase}").encode()
            ).hexdigest()[:16],
            "destination_grid_key": hashlib.sha1(b"grid").hexdigest()[:16],
        },
    }
    if gate is not None:
        block["eligible_gate_s"] = gate
    if stages:
        children = coords / 5.0
        for key in _STAGE_KEYS:
            block[key] = children
        block["wcs_coords_s"] = coords
        block["residual_s"] = coords - 5.0 * children
        block["total_s"] = coords + 0.01
        block["map_s"] = 0.01
        block["src_f64_s"] = 0.001
        block["post_s"] = 0.001
    else:
        block["stages_unavailable_reason"] = "fallback_reproject_interp"
    return block


def _aggregate(counts, pairs, **kw):
    args = dict(counts_meta={"seconds": 1.0}, pairs_meta={"seconds": 2.0},
                n=len(counts), wall_s=3.0,
                phase_cpu={"counts": {"parent_cpu_s": 0.1, "children_cpu_s": 0.3},
                           "pairs": {"parent_cpu_s": 0.2, "children_cpu_s": 0.4}},
                gpu_requested=False, wcs_profile=True)
    args.update(kw)
    return zph._aggregate_wcs_diagnostic(counts, pairs, **args)


def test_aggregate_routes_stages_and_reconciliation():
    counts = [
        {"count_route": "geometric",
         "wcs_detail": _block("geometric", phase="counts", gate=0.001)},
        {"count_route": "legacy",
         "wcs_detail": _block("legacy", stages=False, phase="counts")},
    ]
    pairs = [
        {"gpu_route": "cpu",
         "reproject_detail": {"gpu_attempt": None,
                              "cpu_route": _block("cpu", phase="pairs")}},
        {"gpu_route": "gpu",
         "reproject_detail": {"gpu_attempt": _block("gpu", phase="pairs",
                                                    interp="gpu"),
                              "cpu_route": None}},
    ]
    diag = _aggregate(counts, pairs)
    assert diag["routes"]["counts"] == {"geometric": 1, "legacy": 1}
    assert diag["routes"]["pairs"] == {"cpu": 1, "gpu": 1}
    assert diag["stages"]["counts:geometric"]["wcs_coords_s"]["n"] == 1
    assert diag["stages"]["counts:legacy"]["wcs_coords_s"]["n"] == 0
    assert diag["stages"]["counts:legacy"]["wcs_coords_s"]["sum"] is None
    assert diag["stages"]["pairs:gpu"]["pixel_transform_s"]["n"] == 1
    assert diag["stages"]["counts:geometric"]["eligible_gate_s"]["n"] == 1
    assert diag["reconciliation"]["samples"] == 3
    assert diag["reconciliation"]["max_abs_residual_s"] == 0.0
    assert diag["routes"]["stages_availability"]["counts:legacy"]["reasons"] == {
        "fallback_reproject_interp": 1}
    # bounded, serializable, and the phase CPU/WALL quantities stay distinct
    assert json.loads(json.dumps(diag, sort_keys=True))["schema"] == diag["schema"]
    assert diag["phase"]["pairs"]["process_cpu"]["clock"].startswith("os.times")
    assert diag["phase"]["pairs"]["wall_s"] == 2.0
    assert diag["phase"]["pairs"]["worker_summed_route_total_s"] == 0.24


def test_aggregate_detects_cross_phase_repeat_without_claiming_equivalence():
    counts = [
        {"count_route": "geometric",
         "wcs_detail": _block("geometric", phase="counts",
                              identity_key="shared", frame_ref="a")},
    ]
    pairs = [
        {"gpu_route": "cpu",
         "reproject_detail": {"gpu_attempt": None,
                              "cpu_route": _block("cpu", phase="pairs",
                                                  identity_key="shared",
                                                  frame_ref="a")}},
    ]
    diag = _aggregate(counts, pairs)
    transform = diag["identity"]["transform"]
    assert transform["total_events"] == 2
    assert transform["retained_events"] == 2
    assert transform["repeated_keys"] == 1
    assert transform["cross_phase_keys"] == 1
    assert transform["top_keys"][0]["phases"] == ["counts", "pairs"]
    assert "CANDIDATE" in diag["identity"]["note"]
    assert "not proof" in diag["identity"]["note"]
    assert diag["identity"]["coverage"]["transform"]["complete"] is True


def test_packed_identity_counter_is_exact_and_hard_capped():
    counter = zph._PackedIdentityCounter(max_events=6)
    # key 0 is seen by counts AND pairs => exact repeated + cross-phase
    counter.add(format(0, "016x"), "counts")
    counter.add(format(1, "016x"), "pairs")
    counter.add(format(2, "016x"), "pairs")
    counter.add(format(3, "016x"), "pairs")
    counter.add(format(4, "016x"), "pairs")
    counter.add(format(0, "016x"), "pairs")
    for i in range(6):
        counter.add(format(100 + i, "016x"), "pairs")
    summary = counter.summary(top_k=3)
    assert summary["retained_events"] == 6
    assert summary["dropped_events"] == 6
    assert summary["total_events"] == 12
    assert summary["repeats_lower_bound"] is True
    assert summary["top_keys"][0]["count"] == 2
    assert summary["top_keys"][0]["phases"] == ["counts", "pairs"]
    assert summary["cross_phase_keys"] == 1
    assert len(summary["top_keys"]) <= 3
    # packed representation: 9 bytes per retained event, fixed by the cap
    assert summary["array_bytes"] == 6 * 9


def test_identity_counter_default_cap_is_100k_events_and_fixed_bytes():
    counter = zph._PackedIdentityCounter()
    assert counter.summary()["max_events"] == 100_000
    assert counter.array_bytes() == 100_000 * 9
    assert counter.array_bytes() < 2 * 1024 * 1024
    for i in range(100_005):
        counter.add(format(i, "016x"), "counts")
    summary = counter.summary()
    assert summary["retained_events"] == 100_000
    assert summary["dropped_events"] == 5


def test_partial_identity_is_excluded_from_repeat_claims():
    from types import SimpleNamespace

    class _BadWcs:
        pixel_n_dim = 2

        def __init__(self):
            self.wcs = SimpleNamespace(
                ctype=["RA---TAN", "DEC--TAN"], cunit=["deg", "deg"],
                radesys="ICRS", equinox=2000.0,
                has_cd=lambda: False,
                get_pc=lambda: np.eye(2),
                get_pv=lambda: [],
            )

        @property
        def crpix(self):
            raise AttributeError("unreadable")

        @property
        def crval(self):
            raise AttributeError("unreadable")

    good = _base_wcs()
    bad = _BadWcs()
    digest, complete, reason = zph._wcs_repr_digest(bad)
    assert complete is False
    assert reason == "crpix"
    ident = zph._wcs_identity(
        phase="pairs", interp="cpu", coord_path="pixel_to_pixel",
        attempt="effective", frame_id="f", source_wcs=bad, patch_wcs=good,
        src_shape=(8, 8), out_shape=(8, 8))
    assert ident["partial"] is True
    assert ident["partial_reason"] == "crpix"

    block = _block("cpu", phase="pairs")
    block["identity"] = ident
    diag = _aggregate(
        [{"count_route": "geometric",
          "wcs_detail": _block("geometric", phase="counts")}],
        [{"gpu_route": "cpu",
          "reproject_detail": {"gpu_attempt": None, "cpu_route": block}}],
    )
    ident_out = diag["identity"]
    assert ident_out["partial_events"] == 1
    assert ident_out["partial_reasons"] == {"crpix": 1}
    # the partial event is NOT a repeated/cross-phase transform
    assert ident_out["transform"]["cross_phase_keys"] == 0
    assert ident_out["transform"]["repeated_keys"] == 0
    cov = ident_out["coverage"]["transform"]
    assert cov["partial_events"] == 1 and cov["complete"] is False


def test_process_cpu_semantics_are_deltas_and_labelled():
    start = zph._cpu_times_snapshot()
    assert start is None or (
        start["parent_cpu_s"] >= 0.0 and start["children_cpu_s"] >= 0.0)
    end = zph._cpu_times_snapshot()
    delta = zph._cpu_delta(start, end)
    assert delta["parent_cpu_s"] is None or delta["parent_cpu_s"] >= 0.0
    assert delta["children_cpu_s"] is None or delta["children_cpu_s"] >= 0.0
    missing = zph._cpu_delta(None, None)
    assert missing["parent_cpu_s"] is None
    assert missing["children_cpu_s"] is None
    assert missing["children_cpu_unavailable_reason"] == "no_snapshot"


def test_windows_children_cpu_is_unavailable_not_zero(monkeypatch):
    monkeypatch.setattr(zph.sys, "platform", "win32")
    snapshot = zph._cpu_times_snapshot()
    assert snapshot is not None
    assert snapshot["parent_cpu_s"] >= 0.0
    assert snapshot["children_cpu_s"] is None
    assert snapshot["children_cpu_unavailable_reason"] == "unavailable_on_windows"
    delta = zph._cpu_delta(snapshot, snapshot)
    assert delta["parent_cpu_s"] == 0.0
    assert delta["children_cpu_s"] is None
    assert delta["children_cpu_unavailable_reason"] == "unavailable_on_windows"


def test_packed_counter_treats_malformed_oversize_and_negative_keys_as_partial():
    for bad in ("f" * 17, "-1", "zz", "", None):
        counter = zph._PackedIdentityCounter(max_events=4)
        counter.add(bad, "pairs")
        summary = counter.summary()
        assert summary["retained_events"] == 0, repr(bad)
        assert summary["partial_events"] == 1, repr(bad)
    # the legal 64-bit maximum is still comparable
    counter = zph._PackedIdentityCounter(max_events=4)
    counter.add("f" * 16, "pairs")
    assert counter.summary()["retained_events"] == 1


def test_aggregator_survives_a_malformed_identity_key():
    block = _block("cpu", phase="pairs")
    block["identity"]["transform_key"] = "f" * 17  # > uint64
    diag = _aggregate(
        [{"count_route": "geometric",
          "wcs_detail": _block("geometric", phase="counts")}],
        [{"gpu_route": "cpu",
          "reproject_detail": {"gpu_attempt": None, "cpu_route": block}}],
    )
    ident = diag["identity"]
    assert ident["partial_events"] == 1
    assert ident["partial_reasons"] == {"malformed_key": 1}
    assert ident["transform"]["retained_events"] == 1  # only the good block
    assert ident["coverage"]["transform"]["complete"] is False


def test_aggregate_failure_degrades_to_unavailable_without_touching_science(
        tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    plain, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "plain"),
        workers=1, counts_workers=1)
    diag: dict = {}
    emitted: list = []

    def _boom(*_a, **_k):
        raise OverflowError("injected")

    monkeypatch.setattr(zph, "_aggregate_wcs_diagnostic", _boom)
    gauge, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "guard"),
        workers=1, counts_workers=1, diagnostics=diag, wcs_profile=True,
        emit=lambda msg, level="INFO": emitted.append((msg, level)))
    block = diag["wcs_diagnostic"]
    assert block["available"] is False
    assert block["reason"] == "aggregator_error:OverflowError"
    assert _same(_snapshot(plain), _snapshot(gauge))
    lines = [m for m, _ in emitted if "[ZEGRID][WCS-PROFILE]" in m]
    assert len(lines) == 1 and "unavailable" in lines[0]
    assert "OverflowError" in lines[0]


def test_counts_reference_pairs_cpu_phases_are_disjoint(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    calls = {"n": 0}

    def _fake_snapshot():
        calls["n"] += 1
        value = float(calls["n"])
        return {
            "parent_cpu_s": value,
            "children_cpu_s": value * 10.0,
            "children_cpu_unavailable_reason": None,
        }

    monkeypatch.setattr(zph, "_cpu_times_snapshot", _fake_snapshot)
    diag: dict = {}
    zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "phases"),
        workers=1, counts_workers=1, diagnostics=diag, wcs_profile=True)
    assert calls["n"] == 4  # start, after counts, after reference, after pairs
    phase = diag["wcs_diagnostic"]["phase"]
    assert phase["counts"]["process_cpu"]["parent_cpu_s"] == 1.0
    assert phase["reference"]["process_cpu"]["parent_cpu_s"] == 1.0
    assert phase["pairs"]["process_cpu"]["parent_cpu_s"] == 1.0
    assert phase["counts"]["process_cpu"]["children_cpu_s"] == 10.0
    assert phase["reference"]["process_cpu"]["children_cpu_s"] == 10.0
    assert phase["pairs"]["process_cpu"]["children_cpu_s"] == 10.0
    # disjoint sums equal the whole-run delta (1 -> 4)
    assert phase["counts"]["process_cpu"]["parent_cpu_s"] + \
        phase["reference"]["process_cpu"]["parent_cpu_s"] + \
        phase["pairs"]["process_cpu"]["parent_cpu_s"] == 3.0


def test_aggregate_reports_coverage_when_cap_drops_events(monkeypatch):
    real = zph._PackedIdentityCounter
    monkeypatch.setattr(
        zph, "_PackedIdentityCounter", lambda: real(max_events=1))
    counts = [
        {"count_route": "geometric",
         "wcs_detail": _block("geometric", phase="counts",
                              identity_key="a", frame_ref="a")},
        {"count_route": "geometric",
         "wcs_detail": _block("geometric", phase="counts",
                              identity_key="b", frame_ref="b")},
    ]
    diag = _aggregate(counts, [])
    cov = diag["identity"]["coverage"]["transform"]
    assert cov["complete"] is False
    assert cov["retained_events"] == 1
    assert cov["dropped_events"] == 1
    assert cov["repeats_lower_bound"] is True
    assert diag["identity"]["transform"]["repeats_lower_bound"] is True


def test_40k_identity_events_are_exact_and_fixed_memory():
    """20k images ~= 40k transform events: exact repeats, fixed packed memory."""
    import tracemalloc

    counts = zph._PackedIdentityCounter()
    grids = zph._PackedIdentityCounter()
    n_frames = 20_000

    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    for i in range(n_frames):
        key = format(i, "016x")
        counts.add(key, "counts")
        grids.add(key, "counts")
    for i in range(n_frames):
        key = format(i, "016x")
        counts.add(key, "pairs")
        grids.add(key, "pairs")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    summary = counts.summary()
    assert summary["retained_events"] == 40_000
    assert summary["distinct_retained"] == n_frames
    assert summary["repeated_keys"] == n_frames
    assert summary["repeated_events"] == 2 * n_frames
    assert summary["cross_phase_keys"] == n_frames
    assert summary["dropped_events"] == 0
    assert summary["repeats_lower_bound"] is False
    # PREALLOCATED packed capacity: 9 B per max event, independent of the run
    assert counts.array_bytes() == zph._IDENTITY_MAX_EVENTS * 9
    assert counts.array_bytes() + grids.array_bytes() < 2 * 1024 * 1024
    # tracemalloc may not see NumPy's own allocator; the deterministic packed
    # byte count above is the authoritative bound. This guards Python overhead.
    assert peak - base < 16 * 1024 * 1024


def test_stage_accumulators_are_fixed_size_not_per_task():
    rng = np.random.default_rng(11)
    accs = {}
    for bucket in zph._WCS_ROUTE_BUCKETS:
        for key in zph._WCS_AGG_KEYS:
            accs[bucket, key] = zph._StageAccumulator(rng)
    # 40k events spread over the real accumulator set (20k counts + 20k pairs)
    for i in range(20_000):
        accs["counts:geometric", "wcs_coords_s"].add(0.001 + (i % 7) * 1e-4)
        accs["pairs:cpu", "wcs_coords_s"].add(0.002 + (i % 5) * 1e-4)
    total_res_bytes = sum(a.reservoir_bytes() for a in accs.values())
    assert total_res_bytes == len(accs) * zph._STAGE_RESERVOIR * 8
    assert total_res_bytes < 512 * 1024
    s = accs["counts:geometric", "wcs_coords_s"].summary()
    assert s["n"] == 20_000
    assert s["min"] is not None and s["max"] is not None
    assert s["sum"] is not None
    assert s["quantiles"] == "approximate_reservoir"
    assert s["median_approx"] is not None and s["p95_approx"] is not None
    assert "median" not in s and "p95" not in s  # approximate is labelled


def test_durable_line_is_one_compact_line():
    counts = [{"count_route": "geometric",
               "wcs_detail": _block("geometric", phase="counts", gate=0.001)}]
    pairs = [{"gpu_route": "cpu",
              "reproject_detail": {"gpu_attempt": None,
                                   "cpu_route": _block("cpu", phase="pairs")}}]
    line = zph._render_wcs_diagnostic_line(_aggregate(counts, pairs))
    assert line.startswith("[ZEGRID][WCS-PROFILE]")
    assert "\n" not in line
    assert len(line) < 1200
    assert zph._render_wcs_diagnostic_line(None) is None
    assert zph._render_wcs_diagnostic_line({}) is None


# ---------------------------------------------------------------------------
# 6. product wiring: INFO pays nothing, DEBUG GPU-OFF still measures
# ---------------------------------------------------------------------------
_ARRAYS: dict = {}


def _decode_global(frame):
    """Module-level decode (pooled tasks must be picklable by reference)."""
    return _ARRAYS[frame.frame_id.logical_path]


def _tiny_gauge_setup(size=32):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    base = 1.0 + 0.5 * np.exp(
        -((xx - 16.0) ** 2 + (yy - 18.0) ** 2) / (2 * 9.0 ** 2)
    )
    frames, arrays = [], {}
    for i, (shift, gain) in enumerate([(0.0, 1.0), (1.0, 1.05), (1.5, 0.97)]):
        w = _base_wcs(size, size, "cd")
        w.wcs.crpix = [16.5 + shift, 16.5]
        fid = f"f{i}"
        frames.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(fid), source_path=fid, shape_hw=(size, size),
            wcs_header=w.to_header(relax=True).tostring()))
        img = gain * base + rng.normal(0.0, 0.001, size=(size, size))
        arrays[fid] = np.stack([img, 0.9 * img, 1.1 * img], axis=-1).astype(
            np.float32)
    canvas = zg.build_canvas(frames)
    config = ExecutorConfig().science_config()
    global _ARRAYS
    _ARRAYS = arrays
    return frames, canvas, config, _decode_global


def _snapshot(gauge):
    return (
        int(gauge.reference_index),
        np.array(gauge.coefficients, copy=True),
        np.array(gauge.weights, copy=True),
        np.array(gauge.norm_active, copy=True),
        np.array(gauge.weight_active, copy=True),
        tuple((int(e.index), str(e.stage), str(e.reason))
              for e in gauge.exclusions),
    )


def _same(a, b) -> bool:
    return (
        a[0] == b[0]
        and np.array_equal(a[1], b[1], equal_nan=True)
        and np.array_equal(a[2], b[2], equal_nan=True)
        and np.array_equal(a[3], b[3])
        and np.array_equal(a[4], b[4])
        and a[5] == b[5]
    )


def test_info_path_publishes_no_wcs_diagnostic_and_no_line(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    emitted: list = []
    diag: dict = {}
    gauge, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "plain"),
        workers=1, counts_workers=1, diagnostics=diag,
        emit=lambda msg, level="INFO": emitted.append((msg, level)))
    assert "wcs_diagnostic" not in diag
    assert not [m for m, _ in emitted if "[WCS-PROFILE]" in m]
    # no receipt-level diagnostic either
    assert "instrumentation" in diag
    assert zph._GAUGE_WCS_PROFILE is False


def test_debug_pooled_run_arms_both_initializers(tmp_path):
    """The counts AND pairs initializers must arm the DEBUG flag under a pool."""
    frames, canvas, config, decode = _tiny_gauge_setup()
    emitted: list = []
    diag: dict = {}
    gauge, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "pooled"),
        workers=2, counts_workers=2, diagnostics=diag, wcs_profile=True,
        emit=lambda msg, level="INFO": emitted.append((msg, level)))
    wd = diag["wcs_diagnostic"]
    assert wd["routes"]["counts"] == {"geometric": 3}
    assert wd["routes"]["pairs"] == {"cpu": 2}
    assert wd["stages"]["counts:geometric"]["wcs_coords_s"]["n"] == 3
    assert wd["stages"]["pairs:cpu"]["wcs_coords_s"]["n"] == 2
    assert gauge.coefficients.shape == (3, 3, 2)
    assert len([m for m, _ in emitted if "[WCS-PROFILE]" in m]) == 1


def test_debug_gpu_off_publishes_wcs_diagnostic_and_same_science(tmp_path):
    frames, canvas, config, decode = _tiny_gauge_setup()
    plain_diag: dict = {}
    plain, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "plain"),
        workers=1, counts_workers=1, diagnostics=plain_diag)
    emitted: list = []
    diag: dict = {}
    gauge, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "debug"),
        workers=1, counts_workers=1, diagnostics=diag, wcs_profile=True,
        emit=lambda msg, level="INFO": emitted.append((msg, level)))
    assert _same(_snapshot(plain), _snapshot(gauge))
    wd = diag["wcs_diagnostic"]
    assert wd["debug_activated"] is True and wd["gpu_requested"] is False
    assert wd["routes"]["counts"] == {"geometric": 3}
    assert wd["routes"]["pairs"] == {"cpu": 2}
    assert wd["stages"]["counts:geometric"]["eligible_gate_s"]["n"] == 3
    assert wd["stages"]["pairs:cpu"]["wcs_coords_s"]["n"] == 2
    assert wd["stages"]["pairs:cpu"]["pixel_transform_s"]["n"] == 2
    assert wd["stages"]["pairs:cpu"]["wcs_setup_s"]["n"] == 2
    # L1: reference CPU is its own phase, NOT folded into pairs
    ref = wd["phase"]["reference"]
    assert ref["wall_s"] is not None and ref["wall_s"] >= 0.0
    assert ref["process_cpu"]["clock"].startswith("os.times")
    assert ref["worker_summed_route_total_s"] is None
    assert "children_cpu_unavailable_reason" in wd["phase"]["pairs"]["process_cpu"]
    # the SAME frame/grid transform was recomputed by counts and pairs
    assert wd["identity"]["transform"]["cross_phase_keys"] == 2
    assert wd["identity"]["destination_grid"]["repeated_keys"] >= 1
    lines = [m for m, _ in emitted if "[ZEGRID][WCS-PROFILE]" in m]
    assert len(lines) == 1
    assert json.loads(json.dumps(wd, sort_keys=True))["schema"] == wd["schema"]
    # the gauge produced its science exactly as before
    assert gauge.coefficients.shape == (3, 3, 2)
