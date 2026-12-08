"""ZM-PHOTO-GPU-PROFILING-P3 — narrow profiling diagnostics for the GPU path.

Focused, fail-closed tests of the instrumentation ONLY:

* the product fast path reports honest per-phase host durations and reports
  NOTHING (and reads no clock) when no out-parameter is passed;
* the values are bit-identical with and without the timers;
* the shared-slot client records its per-channel stages and records NOTHING on a
  failed request (no fabricated sample);
* the owner counter segment round-trips, is charged in admission, and degrades
  to ``available=False`` when it cannot be read;
* the aggregate is bounded, labelled (host wall vs cuda_event) and distinguishes
  worker-summed durations from the phase wall;
* the durable line is ONE concise line, and an OFF run keeps its diagnostics.

No CUDA device is required: the owner-side accounting is exercised through its
pure helpers and the segment, not through a real kernel.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
import time
from multiprocessing import shared_memory as shm

import numpy as np
import pytest

import sys

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402


@pytest.fixture(autouse=True)
def _detach_client():
    yield
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# 1. product fast path: sub-phase accounting, zero-cost default, bit-exactness
# ---------------------------------------------------------------------------
def _tan_pair(h=32, w=32):
    from astropy.wcs import WCS

    src = WCS(naxis=2)
    src.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src.wcs.crpix = [16.5, 16.5]
    src.wcs.crval = [210.0, 54.0]
    src.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    src.array_shape = (h, w)
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [32.87, 32.21]
    pat.array_shape = (h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    chw = np.ascontiguousarray(
        np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=0)
    ).astype(np.float32)
    return chw, src, pat, (h, w)


def test_fast_path_timings_are_self_consistent(monkeypatch):
    chw, src, pat, shape = _tan_pair()
    clock = {"t": 0.0}

    def fake_perf_counter():
        clock["t"] += 0.125
        return clock["t"]

    monkeypatch.setattr(zxe.time, "perf_counter", fake_perf_counter)
    timings: dict = {}
    zxe.reproject_cropped_fast(chw, src, pat, shape, timings=timings)

    assert timings["channels"] == 3
    assert timings["map_impl"] == "scipy"
    assert timings["clock"] == "host_perf_counter"
    parts = (timings["src_f64_s"] + timings["wcs_coords_s"] + timings["map_s"]
             + timings["post_s"])
    # With a strictly increasing clock the phases must exactly tile the total:
    # every mark is either a phase boundary or a per-channel boundary.
    assert parts == pytest.approx(timings["total_s"], abs=1e-9)
    for key in ("src_f64_s", "wcs_coords_s", "map_s", "post_s"):
        assert timings[key] >= 0.0


def test_fast_path_reads_no_clock_without_out_param(monkeypatch):
    chw, src, pat, shape = _tan_pair()

    def boom():
        raise AssertionError("perf_counter must not be read without timings=")

    monkeypatch.setattr(zxe.time, "perf_counter", boom)
    out, geom = zxe.reproject_cropped_fast(chw, src, pat, shape)
    assert out.shape == (shape[0], shape[1], 3) and geom.shape == shape


def test_fast_path_timings_do_not_change_any_value():
    chw, src, pat, shape = _tan_pair()
    plain_out, plain_geom = zxe.reproject_cropped_fast(chw, src, pat, shape)
    timed: dict = {}
    timed_out, timed_geom = zxe.reproject_cropped_fast(
        chw, src, pat, shape, timings=timed
    )
    assert np.array_equal(plain_out, timed_out, equal_nan=True)
    assert np.array_equal(plain_geom, timed_geom)
    # and the counts-only helper (same coord stage) is unaffected
    support = zxe.geometric_support_mask(src, pat, shape, tuple(chw.shape[1:]))
    assert support.dtype == bool


def test_fast_path_timings_available_on_the_legacy_fallback(monkeypatch):
    """A non-TAN pair takes reproject_interp; only the call total is claimed."""
    chw, src, pat, shape = _tan_pair()
    pat.wcs.ctype = ["RA---TAN", "DEC--TAN"]  # keep TAN
    monkeypatch.setattr(zxe, "_plain_tan_wcs", lambda w: False)
    timings: dict = {}
    out, geom = zxe.reproject_cropped(chw, src, pat, shape, timings=timings)
    assert out.shape == (shape[0], shape[1], 3)
    assert geom.shape == shape
    # the fallback branch has no sub-phase marks: NOTHING may be fabricated
    # (no phase key, no total_s, no map_impl). This assertion is falsifiable.
    assert timings == {}


# ---------------------------------------------------------------------------
# 2. shared-slot client: per-channel stages, no sample on failure
# ---------------------------------------------------------------------------
def _client_payload(slots=1, max_src=64, max_area=64):
    ctx = mp.get_context("spawn")
    token = f"prof_{os.getpid()}_{id(object())}"
    names = [
        (f"{token}_meta", slots * zgph._META_LEN * 4),
        (f"{token}_src", slots * max_src * 8),
        (f"{token}_coords", slots * 2 * max_area * 8),
        (f"{token}_out", slots * max_area * 8),
        (f"{token}_ctl", zgph._CTL_LEN * 4),
    ]
    segs = [shm.SharedMemory(name=n, create=True, size=s) for n, s in names]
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


def test_client_records_per_channel_stages():
    payload, segs = _client_payload()
    meta = np.ndarray((zgph._META_LEN,), dtype=np.int32, buffer=segs[0].buf)
    out = np.ndarray((64,), dtype=np.float64, buffer=segs[3].buf)
    stop = threading.Event()

    def _fake_owner():
        while not stop.is_set():
            try:
                slot = payload["req_q"].get(timeout=0.2)
            except Exception:  # noqa: BLE001
                continue
            out[:] = 2.5
            meta[slot * zgph._META_LEN + zgph._M_STATE] = zgph._ST_DONE
            payload["ev_done"][slot].set()

    th = threading.Thread(target=_fake_owner, daemon=True)
    th.start()
    try:
        client = zgph._Client(payload)
        values = client.map_channel(np.ones((8, 8)), np.zeros((2, 16)))
        assert values.shape == (16,) and np.all(values == 2.5)
        stats = client.pop_call_stats()
        assert len(stats) == 1
        call = stats[0]
        for key in ("prep_s", "slot_wait_s", "stage_s", "wait_s", "validate_s",
                    "copy_s", "total_s"):
            assert call[key] >= 0.0, key
        assert call["clock"] == "host_perf_counter"
        assert call["src_px"] == 64 and call["out_px"] == 16
        assert call["slot"] == 0
        # the stages are sequential marks: they must tile the call total
        assert (call["prep_s"] + call["slot_wait_s"] + call["stage_s"]
                + call["wait_s"] + call["validate_s"] + call["copy_s"]
                ) == pytest.approx(call["total_s"], abs=1e-6)
        # a second pop has nothing left (no unbounded growth)
        assert client.pop_call_stats() == []
        client.close()
    finally:
        stop.set()
        _close_segs(segs)


def test_client_records_no_sample_on_failed_request(monkeypatch):
    monkeypatch.setattr(zgph, "DONE_TIMEOUT_S", 0.05)
    payload, segs = _client_payload()
    try:
        client = zgph._Client(payload)
        with pytest.raises(zgph.GpuPhotometryUnavailable):
            client.map_channel(np.zeros((8, 8)), np.zeros((2, 8)))
        assert client.pop_call_stats() == []
        client.close()
    finally:
        _close_segs(segs)


# ---------------------------------------------------------------------------
# 3. owner counter segment: layout, round-trip, honest unavailability, pricing
# ---------------------------------------------------------------------------
def test_owner_stats_segment_roundtrip_and_unavailable():
    assert zgph.OWNER_STATS_BYTES == 8 * zgph.OWNER_STATS_WORDS
    assert zgph.OWNER_STATS_BYTES <= 512, "the counter block must stay small"

    missing = zgph.read_owner_stats(None)
    assert missing["available"] is False
    assert missing["reason"] == "owner_stats_unavailable"
    assert "kernel_ms" not in missing

    seg = shm.SharedMemory(name=f"prof_stats_{os.getpid()}", create=True,
                           size=zgph.OWNER_STATS_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        # F4: a readable but ZEROED segment must read as "owner never attached",
        # never as "attached and served nothing".
        zero = zgph.read_owner_stats(view)
        assert zero["available"] is True
        assert zero["owner_attached"] is False
        assert zero["state"] == "not_attached"
        assert zero["timed_requests"] == 0
        assert zero["device_time_available"] is False

        stats = zgph._owner_stats_words()
        stats.update({
            "attached": 1.0,
            "requests_done": 3.0,
            "timed_requests": 3.0,
            "h2d_src_sum_s": 0.03,
            "h2d_src_max_s": 0.02,
            "h2d_coords_sum_s": 0.06,
            "h2d_coords_max_s": 0.03,
            "kernel_ms_sum": 12.0,
            "kernel_ms_max": 5.0,
            "d2h_sync_sum_s": 0.09,
            "d2h_sync_max_s": 0.04,
            "d2h_dev_ms_sum": 6.0,
            "d2h_dev_ms_max": 2.5,
            "req_host_sum_s": 0.3,
            "req_host_max_s": 0.12,
            "attach_s": 0.004,
        })
        zgph._write_owner_stats(view, stats)
        read = zgph.read_owner_stats(view)
        assert read["available"] is True
        assert read["owner_attached"] is True
        assert read["state"] == "served"
        assert read["requests_done"] == 3
        assert read["timed_requests"] == 3
        assert read["device_time_available"] is True
        assert read["kernel_ms"] == {"sum": 12.0, "max": 5.0}
        assert read["h2d_src_s"] == {"sum": pytest.approx(0.03),
                                     "max": pytest.approx(0.02)}
        assert read["attach_s"] == pytest.approx(0.004)
        # F4: attached but ZERO served is its own state, not "not attached"
        idle = zgph._owner_stats_words()
        idle["attached"] = 1.0
        zgph._write_owner_stats(view, idle)
        read_idle = zgph.read_owner_stats(view)
        assert read_idle["available"] is True
        assert read_idle["owner_attached"] is True
        assert read_idle["state"] == "attached_no_requests"
        assert read_idle["requests_done"] == 0
        assert read_idle["device_time_available"] is False
        assert read_idle["device_time_errors"] == 0
        zgph._write_owner_stats(view, stats)  # restore for the checks below
        # the reported units are explicit, never implied
        assert read["units"]["kernel_ms"] == "ms"
        assert read["units"]["others"] == "s"
        assert read["clock_device"] == "cuda_event"
    finally:
        seg.close()
        seg.unlink()


def test_event_delta_ms_is_version_stable_and_never_raises():
    """CuPy 14 dropped ``Event.elapsed_time``; the runtime handle path must win."""
    import types

    class _Ev:
        def __init__(self, ptr):
            self.ptr = ptr

    class _Cp:
        def __init__(self, runtime):
            self.cuda = types.SimpleNamespace(runtime=runtime)

    segments = []
    # 1. primary: the documented cudaEventElapsedTime on the event handles
    cp = _Cp(types.SimpleNamespace(eventElapsedTime=lambda a, b: 12.5))
    assert zgph._event_delta_ms(cp, _Ev(1), _Ev(2)) == 12.5
    # 2. runtime without it -> object API fallback (older CuPy)
    class _EvM:
        def __init__(self, ptr):
            self.ptr = ptr

        def elapsed_time(self, other):
            return 3.5

    assert zgph._event_delta_ms(_Cp(types.SimpleNamespace()), _EvM(1), _EvM(2)) == 3.5
    # 3. both raise (cudaErrorNotReady) -> None, never an exception
    def _boom(a, b):
        raise RuntimeError("cudaErrorNotReady")

    class _EvR(_EvM):
        def elapsed_time(self, other):
            raise RuntimeError("cudaErrorNotReady")

    assert zgph._event_delta_ms(
        _Cp(types.SimpleNamespace(eventElapsedTime=_boom)), _EvR(1), _EvR(2)
    ) is None
    # 4. nothing available at all -> None (unavailable, not zero)
    assert zgph._event_delta_ms(_Cp(types.SimpleNamespace()), object(), object()) is None
    assert segments == []


def test_profile_segment_changes_no_admission_term():
    """The 128 B counter block is a protocol object inside the owner margin.

    It is a REAL allocation (not free), but it adds no admission term: K,
    shared_bytes and the reservation arithmetic must be identical to the
    pre-instrumentation model.
    """
    kwargs = dict(baseline_bytes=1024, slot_bytes=100, staging_bytes=10,
                  owner_temp_bytes=5, workers=2, reservations=[0, 0])
    budget = 1024 + 2 * (100 + 10) + 5
    k, shared = zgph.plan_slots(**kwargs, budget_bytes=budget)
    assert (k, shared) == (2, budget)
    # the counter block is explicitly covered by the measured protocol margin
    assert zgph.OWNER_STATS_BYTES < zgph.OWNER_BASELINE_MARGIN_BYTES // 1000


def test_activate_refusal_still_publishes_phase_timings(monkeypatch):
    pre = {
        "ok": True, "reason": None,
        "baseline_peak_bytes": 400 * 1024 ** 2,
        "baseline_counter": "linux_vmhwm",
        "device": {"available": True, "uuid": "GPU-x", "pci_bus_id": "0000:01:00.0",
                   "current_device_after": 0, "vram_free_bytes": 2 * 1024 ** 3},
        "phases": {"import_s": 1.0, "warmup_map_s": 2.0, "probe_s": 0.5,
                   "total_s": 3.5, "clock": "host_perf_counter"},
    }
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(
        requested=True, eligible_device=True, expected_uuid="GPU-x",
        expected_pci="0000:01:00.0", task_shapes=[(32, 32, 32, 32, 3)],
        workers=1, budget_bytes=64 * 1024 ** 2, reservations=[1024 ** 2],
    )
    assert h.enabled is False and h.reason == "pairs_budget_insufficient"
    t = h.timings
    assert t["clock"] == "host_perf_counter"
    for key in ("decide_s", "plan_s", "preflight_s", "admission_s"):
        assert isinstance(t[key], float) and t[key] >= 0.0, key
    assert "spawn_s" not in t and "ready_s" not in t
    assert t["startup_s"] is None
    d = h.diagnostics()
    # the preflight child's own startup split is published, not swallowed
    assert d["preflight"]["phases"]["warmup_map_s"] == 2.0
    assert d["owner_startup"] == {}
    # the profiling counters are priced into the honest K=1 candidate
    assert d["candidate_shared_bytes"] >= zgph.OWNER_STATS_BYTES


# ---------------------------------------------------------------------------
# 4. aggregation: bounded, labelled, availability-aware
# ---------------------------------------------------------------------------
def _receipt(route, detail, index=0):
    return {
        "index": index,
        "gpu_route": route,
        "gpu_reason": None if route == "gpu" else "no_client",
        "reproject_detail": detail,
    }


def _product_detail(total, impl="scipy", client=None):
    block = {
        "src_f64_s": total * 0.1,
        "wcs_coords_s": total * 0.2,
        "map_s": total * 0.6,
        "post_s": total * 0.1,
        "total_s": total,
        "channels": 3,
        "map_impl": impl,
        "clock": "host_perf_counter",
    }
    if client is not None:
        block["client_channels"] = client
        block["client_source"] = "worker_shared_slots"
    return block


def _channel(wait=0.5, stage=0.01):
    return {
        "prep_s": 0.001, "slot_wait_s": 0.002, "stage_s": stage,
        "wait_s": wait, "validate_s": 0.0005, "copy_s": 0.003,
        "total_s": 0.001 + 0.002 + stage + wait + 0.0005 + 0.003,
        "src_px": 100, "out_px": 50, "slot": 0,
        "clock": "host_perf_counter",
    }


def test_aggregate_counts_summaries_and_owner_merge():
    results = [
        _receipt("gpu", {"gpu_attempt": _product_detail(
            1.0, "gpu_client", [_channel(0.5), _channel(0.7), _channel(0.9)]),
            "cpu_route": None}),
        _receipt("gpu", {"gpu_attempt": _product_detail(
            2.0, "gpu_client", [_channel(1.0), _channel(1.0), _channel(1.0)]),
            "cpu_route": None}),
        _receipt("cpu_fallback:owner_timeout",
                 {"gpu_attempt": None,
                  "cpu_route": _product_detail(4.0)}),
        _receipt("cpu", {"gpu_attempt": None, "cpu_route": _product_detail(6.0)}),
    ]
    owner = {
        "available": True, "timed_requests": 6,
        "kernel_ms": {"sum": 500.0, "max": 90.0},
        "h2d_src_s": {"sum": 0.02, "max": 0.01},
        "h2d_coords_s": {"sum": 0.04, "max": 0.02},
        "d2h_sync_s": {"sum": 0.3, "max": 0.1},
        "d2h_dev_ms": {"sum": 60.0, "max": 20.0},
        "attach_s": 0.01,
    }
    prof = zph._aggregate_gpu_profiling(results, owner, 10.0, 3)

    assert prof["schema"] == "zegrid-gauge-gpu-photometry-profiling-p3"
    assert prof["available"] is True
    assert prof["units"]["owner_kernel"] == "milliseconds"
    assert prof["clocks"]["device"] == "cuda_event"
    pairs = prof["pairs"]
    assert pairs["total"] == 4
    assert pairs["gpu"] == 2 and pairs["cpu"] == 2
    assert pairs["cpu_fallback"] == 1
    assert pairs["map_impl"] == {"gpu_client": 2, "scipy": 2}
    # worker-summed durations vs the phase wall (concurrency, not per-core cost)
    assert prof["phase"]["worker_summed_reproject_s"] == pytest.approx(13.0)
    assert prof["phase"]["over_wall_ratio"] == pytest.approx(1.3)
    assert prof["gpu_product"]["total_s"]["n"] == 2
    assert prof["gpu_product"]["total_s"]["median"] == pytest.approx(1.5)
    assert prof["cpu_product"]["total_s"]["n"] == 2
    assert prof["gpu_client"]["wait_s"]["n"] == 6
    assert prof["gpu_client"]["wait_s"]["sum"] == pytest.approx(5.1)
    assert prof["gpu_client_channels"] == 6
    # device attribution: kernel from CUDA events only, residual labelled
    assert prof["attribution"]["owner_kernel_device_sum_s"] == pytest.approx(0.5)
    assert prof["attribution"]["client_wait_minus_kernel_s"] == pytest.approx(4.6)
    assert prof["owner"]["timed_requests"] == 6
    assert any("cuda_event" in n for n in prof["notes"])


def test_aggregate_is_unavailable_without_any_timer():
    prof = zph._aggregate_gpu_profiling([], None, None, 0)
    assert prof["available"] is False
    assert prof["owner"]["available"] is False
    assert prof["phase"]["pairs_wall_s"] is None
    assert prof["phase"]["over_wall_ratio"] is None
    assert prof["gpu_product"]["total_s"] == {
        "n": 0, "sum": None, "min": None, "median": None, "p95": None, "max": None}
    assert any("unavailable" in n for n in prof["notes"])


def test_durable_line_is_single_and_compact():
    results = [_receipt("gpu", {"gpu_attempt": _product_detail(
        1.0, "gpu_client", [_channel()]), "cpu_route": None})]
    owner = {"available": True, "timed_requests": 3,
             "kernel_ms": {"sum": 100.0}, "h2d_src_s": {"sum": 0.01},
             "h2d_coords_s": {"sum": 0.02}, "d2h_sync_s": {"sum": 0.1},
             "d2h_dev_ms": {"sum": 30.0}, "attach_s": 0.005}
    prof = zph._aggregate_gpu_profiling(results, owner, 2.0, 1)
    line = zph._render_gpu_profile_line(prof)
    assert line is not None
    assert "\n" not in line
    assert line.startswith("[ZEGRID][PROFILE]")
    assert len(line) <= 900, "one line, not a dump"
    for needle in ("total=1", "gpu=1", "wall_s=2.000", "over_wall=0.500",
                   "kernel_dev_ms=100.000", "residual_s=", "cuda_event"):
        assert needle in line, needle
    # missing timers never render as a fake number
    assert zph._render_gpu_profile_line(
        zph._aggregate_gpu_profiling([], None, None, 0)) is None
    assert zph._render_gpu_profile_line(None) is None


def test_run_log_renderer_uses_the_same_line():
    import zemosaic.zemosaic_zegrid_mode as zm

    assert zm._render_gpu_profiling_line(None) is None
    assert zm._render_gpu_profiling_line({}) is None
    assert zm._render_gpu_profiling_line({"profiling": None}) is None
    prof = zph._aggregate_gpu_profiling(
        [_receipt("cpu", {"gpu_attempt": None,
                          "cpu_route": _product_detail(1.0)})],
        None, 4.0, 1)
    line = zm._render_gpu_profiling_line({"profiling": prof})
    assert line == zph._render_gpu_profile_line(prof)


# ---------------------------------------------------------------------------
# 5. pair worker: route receipts unchanged, detail added
# ---------------------------------------------------------------------------
def _tiny_pair_setup():
    from astropy.wcs import WCS

    from zemosaic.core.zegrid import geometry as zg

    h = w = 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=-1).astype(np.float32)
    src = WCS(naxis=2)
    src.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src.wcs.crpix = [16.5, 16.5]
    src.wcs.crval = [210.0, 54.0]
    src.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    src.array_shape = (h, w)
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [32.87, 32.21]
    pat.array_shape = (h, w)

    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("t"), source_path="t", shape_hw=(h, w),
        wcs_header=src.to_header(relax=True).tostring())
    header = pat.to_header(relax=True).tostring()

    zph._GAUGE_R_FULL = np.ascontiguousarray(rgb)
    zph._GAUGE_R_SUP = np.ones((h, w), dtype=bool)
    task = (1, lambda _f: rgb, frame, (0, h, 0, w), header, (h, w),
            "sky_mean", "noise_variance", False, None)
    return rgb, task


def test_pair_worker_off_publishes_no_detail_and_reads_no_clock(monkeypatch):
    """GPU-OFF: the receipt keeps its pre-P3 shape and pays no per-channel marks."""
    _rgb, task = _tiny_pair_setup()
    real = zxe.time.perf_counter

    def _run(flag):
        monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", flag)
        calls = {"n": 0}

        def counting():
            calls["n"] += 1
            return real()

        monkeypatch.setattr(zxe.time, "perf_counter", counting)
        receipt = zph._pair_worker(task)
        monkeypatch.setattr(zxe.time, "perf_counter", real)
        return receipt, calls["n"]

    off_receipt, off_calls = _run(False)
    on_receipt, on_calls = _run(True)
    assert "reproject_detail" not in off_receipt
    assert "reproject_detail" in on_receipt
    # the detail adds at least one mark pair per channel (3 channels)
    assert on_calls >= off_calls + 6
    np.testing.assert_allclose(off_receipt["coeff"][:, 0], 1.0, rtol=1e-9)
    assert np.array_equal(off_receipt["coeff"], on_receipt["coeff"], equal_nan=True)


def test_pair_worker_cpu_route_reports_detail_and_keeps_science(monkeypatch):
    _rgb, task = _tiny_pair_setup()
    # the product enables the detail ONLY when the GPU owner was requested; the
    # initializer is what sets this flag in the pool.
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"] == "cpu"
    detail = receipt["reproject_detail"]
    assert detail["gpu_attempt"] is None
    cpu = detail["cpu_route"]
    assert cpu["map_impl"] == "scipy" and cpu["channels"] == 3
    assert set(("src_f64_s", "wcs_coords_s", "map_s", "post_s",
                "total_s")).issubset(cpu)
    # the science receipt is unchanged by the added diagnostics
    assert receipt["coeff"].shape == (3, 2)
    np.testing.assert_allclose(receipt["coeff"][:, 0], 1.0, rtol=1e-9)


def test_pair_worker_gpu_route_reports_client_stages(monkeypatch):
    from scipy.ndimage import map_coordinates as scipy_map

    _rgb, task = _tiny_pair_setup()
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)
    receipt_cpu = zph._pair_worker(task)

    class _StubClient:
        def __init__(self):
            self._stats = []

        def map_channel(self, src, coords, order=3, mode="constant", cval=0.0,
                        prefilter=True):
            self._stats.append(_channel(wait=0.25))
            return scipy_map(src, coords, order=order, mode=mode, cval=cval,
                             prefilter=prefilter)

        def pop_call_stats(self):
            out, self._stats = self._stats, []
            return out

    monkeypatch.setattr(zgph, "_CLIENT", _StubClient())
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"] == "gpu"
    gpu = receipt["reproject_detail"]["gpu_attempt"]
    assert gpu["map_impl"] == "gpu_client"
    assert len(gpu["client_channels"]) == 3
    assert receipt["reproject_detail"]["cpu_route"] is None
    assert np.array_equal(receipt_cpu["coeff"], receipt["coeff"], equal_nan=True)


def test_pair_worker_fallback_keeps_both_details(monkeypatch):
    _rgb, task = _tiny_pair_setup()
    monkeypatch.setattr(zph, "_GAUGE_PAIR_PROFILE", True)

    class _FailingClient:
        def __init__(self):
            self._stats = [_channel()]

        def map_channel(self, *_a, **_k):
            raise zgph.GpuPhotometryUnavailable("owner_timeout")

        def pop_call_stats(self):
            out, self._stats = self._stats, []
            return out

    monkeypatch.setattr(zgph, "_CLIENT", _FailingClient())
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"] == "cpu_fallback:owner_timeout"
    detail = receipt["reproject_detail"]
    assert detail["cpu_route"]["map_impl"] == "scipy"
    np.testing.assert_allclose(receipt["coeff"][:, 0], 1.0, rtol=1e-9)


# ---------------------------------------------------------------------------
# 6. gauge wiring: the profiling block reaches diagnostics and the emit sink
# ---------------------------------------------------------------------------
def _tiny_gauge_setup():
    from astropy.wcs import WCS

    from zemosaic.core.zegrid import geometry as zg
    from zemosaic.core.zegrid.executor import ExecutorConfig

    size = 32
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
        frames.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(fid), source_path=fid, shape_hw=(size, size),
            wcs_header=w.to_header(relax=True).tostring()))
        img = gain * base + rng.normal(0.0, 0.001, size=(size, size))
        arrays[fid] = np.stack([img, 0.9 * img, 1.1 * img], axis=-1).astype(np.float32)
    canvas = zg.build_canvas(frames)
    config = ExecutorConfig().science_config()

    def decode(frame):
        return arrays[frame.frame_id.logical_path]

    return frames, canvas, config, decode


def _snapshot(gauge):
    return {
        "reference_index": int(gauge.reference_index),
        "coefficients": np.array(gauge.coefficients, copy=True),
        "weights": np.array(gauge.weights, copy=True),
        "norm_active": np.array(gauge.norm_active, copy=True),
        "weight_active": np.array(gauge.weight_active, copy=True),
        "exclusions": tuple(
            (int(e.index), str(e.stage), str(e.reason)) for e in gauge.exclusions
        ),
    }


def test_gauge_refused_gpu_publishes_cpu_profiling_without_changing_science(tmp_path):
    """A requested-but-refused GPU run keeps its science AND its CPU timings."""
    frames, canvas, config, decode = _tiny_gauge_setup()
    diag_plain: dict = {}
    g_plain, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "plain"),
        workers=1, counts_workers=1, diagnostics=diag_plain)
    # OFF run: no gpu block, no profiling block (byte-identical diagnostics)
    assert "gpu_photometry" not in diag_plain
    assert "profiling" not in diag_plain

    emitted: list = []
    diag_gpu: dict = {}
    g_gpu, _ = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "gpu"),
        workers=1, counts_workers=1, diagnostics=diag_gpu,
        gpu_photometry={"requested": True, "eligible_device": False,
                        "expected_uuid": None, "expected_pci": None},
        emit=lambda msg, level="INFO": emitted.append((msg, level)))

    a, b = _snapshot(g_plain), _snapshot(g_gpu)
    assert a["reference_index"] == b["reference_index"]
    assert np.array_equal(a["coefficients"], b["coefficients"], equal_nan=True)
    assert np.array_equal(a["weights"], b["weights"], equal_nan=True)
    assert np.array_equal(a["norm_active"], b["norm_active"])
    assert a["exclusions"] == b["exclusions"]

    gp = diag_gpu["gpu_photometry"]
    assert gp["enabled"] is False
    prof = gp["profiling"]
    assert prof["available"] is True
    assert prof["pairs"]["gpu"] == 0
    assert prof["pairs"]["cpu"] == prof["pairs"]["total"]
    assert prof["cpu_product"]["total_s"]["n"] == prof["pairs"]["cpu"]
    assert prof["owner"]["available"] is False
    # the block must survive manifest serialization unchanged
    import json as _json
    round_trip = _json.loads(_json.dumps(prof, sort_keys=True))
    assert round_trip["pairs"] == prof["pairs"]
    assert round_trip["cpu_product"]["total_s"]["n"] == prof["cpu_product"]["total_s"]["n"]
    # a GPU-REQUESTED run (admitted or refused) does arm the detail flag
    assert zph._GAUGE_PAIR_PROFILE is True
    # the durable line is emitted once, at INFO (no GPU pair was served)
    prof_lines = [(m, lv) for m, lv in emitted if "[ZEGRID][PROFILE]" in m]
    assert len(prof_lines) == 1
    assert prof_lines[0][1] == "INFO"
    assert "gpu=0" in prof_lines[0][0]


# ---------------------------------------------------------------------------
# 7. real owner loop with a STUBBED cupy (no CUDA device on this host)
# ---------------------------------------------------------------------------
_OWNER_STUB = r'''
import json, os, sys, threading, types
sys.path.insert(0, {src!r})
import multiprocessing as mp
from multiprocessing import shared_memory as shm

import numpy as np
from scipy.ndimage import map_coordinates as scipy_map

from zemosaic.core.zegrid import gpu_photometry as zgph


class _Event:
    _clock = [0.0]
    def __init__(self):
        self.stamp = None
    def record(self):
        _Event._clock[0] += 1.0
        self.stamp = _Event._clock[0]
    def elapsed_time(self, other):
        if self.stamp is None or other.stamp is None:
            raise RuntimeError("event not recorded")
        return float(other.stamp - self.stamp)


class _Runtime:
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


cupy = types.ModuleType("cupy")
cupy.__version__ = "stub"
cupy.cuda = types.SimpleNamespace(runtime=_Runtime(), Event=_Event)
cupy.asarray = lambda a: np.array(a, copy=True)
cupy.asnumpy = lambda a: np.array(a, copy=True)
cupyx = types.ModuleType("cupyx")
cupyx_scipy = types.ModuleType("cupyx.scipy")
cupyx_ndimage = types.ModuleType("cupyx.scipy.ndimage")
cupyx_ndimage.map_coordinates = (
    lambda a, c, order=1, mode="constant", cval=np.nan:
    scipy_map(np.asarray(a), np.asarray(c), order=order, mode=mode, cval=cval)
)
sys.modules["cupy"] = cupy
sys.modules["cupyx"] = cupyx
sys.modules["cupyx.scipy"] = cupyx_scipy
sys.modules["cupyx.scipy.ndimage"] = cupyx_ndimage

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, 64, 64
token = "ownerstub_%d" % os.getpid()
names = [
    ("meta", slots * zgph._META_LEN * 4),
    ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8),
    ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4),
    ("stats", zgph.OWNER_STATS_BYTES),
]
segs = [shm.SharedMemory(name="%s_%s" % (token, n), create=True, size=s)
        for n, s in names]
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
owner = threading.Thread(
    target=zgph._owner_main,
    args=(payload, {{"uuid": None, "pci_bus_id": None}}, ready),
    daemon=True,
)
owner.start()
startup_msg = ready.get(timeout=30)
client = zgph._Client(payload)
src = np.arange(64, dtype=np.float64).reshape(8, 8)
coords = np.array([[0.0, 1.5, 3.2], [0.0, 2.5, 4.7]], dtype=np.float64)
values = client.map_channel(src, coords)
expected = scipy_map(src, coords, order=1, mode="constant", cval=np.nan)
call_stats = client.pop_call_stats()
payload["stop"].set()
payload["req_q"].put(-1)
owner.join(30)
stats_view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64, buffer=segs[5].buf)
owner_stats = zgph.read_owner_stats(stats_view)
out = {{
    "owner_alive": owner.is_alive(),
    "ready_ok": bool(startup_msg.get("ok")),
    "startup_keys": sorted((startup_msg.get("startup") or {{}}).keys()),
    "values_equal": bool(np.allclose(values, expected, equal_nan=True)),
    "client_stats": call_stats,
    "owner_stats": owner_stats,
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


def test_owner_loop_serves_and_publishes_counters_with_stub_cuda(tmp_path):
    import json
    import subprocess

    script = _OWNER_STUB.format(src=SRC)
    path = tmp_path / "owner_stub.py"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["owner_alive"] is False
    assert payload["ready_ok"] is True
    assert "import_s" in payload["startup_keys"]
    assert "props_s" in payload["startup_keys"]
    # science: the served values are the exact scipy result of the same call
    assert payload["values_equal"] is True
    # client-side per-channel stages were recorded
    assert len(payload["client_stats"]) == 1
    assert payload["client_stats"][0]["wait_s"] >= 0.0
    # owner counters: a served request, device attribution from the event pair
    stats = payload["owner_stats"]
    assert stats["available"] is True
    assert stats["requests_done"] == 1
    assert stats["timed_requests"] == 1
    assert stats["device_time_available"] is True
    assert stats["kernel_ms"]["sum"] > 0.0
    assert stats["d2h_sync_s"]["sum"] >= 0.0
    assert stats["h2d_src_s"]["sum"] >= 0.0
    assert stats["attach_s"] is not None and stats["attach_s"] >= 0.0
    assert stats["requests_failed"] == 0


# ---------------------------------------------------------------------------
# 7b. REAL CUDA device: the counters are truthful on real events
# ---------------------------------------------------------------------------
def _cuda_capability() -> tuple[bool, str]:
    """Independent probe (skip on a CPU-only host, never skip on a code failure)."""
    import subprocess

    code = (
        "import importlib.util, sys\n"
        "if importlib.util.find_spec('cupy') is None:\n"
        "    print('no_cupy'); raise SystemExit(3)\n"
        "import cupy\n"
        "print(int(cupy.cuda.runtime.getDeviceCount()))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-B", "-c", code],
                              capture_output=True, text=True, timeout=180)
    except Exception as exc:  # noqa: BLE001
        return False, f"probe_failed:{type(exc).__name__}"
    if proc.returncode != 0:
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        return False, f"no_cuda: {tail[-1] if tail else proc.returncode}"
    try:
        return int((proc.stdout or "").strip().splitlines()[-1]) > 0, "ok"
    except Exception:  # noqa: BLE001
        return False, "unparseable"


_CUDA_CAPABLE, _CUDA_REASON = _cuda_capability()

_REAL_DEVICE_PROBE = r'''
import json, sys
sys.path.insert(0, {src!r})
import numpy as np
from astropy.wcs import WCS
from zemosaic.core.zegrid import execution as zxe
from zemosaic.core.zegrid import gpu as zgpu
from zemosaic.core.zegrid import gpu_photometry as zgph

probe = zgpu.probe_gpu_backend(0)
handle = zgph.activate(requested=True, eligible_device=True,
    expected_uuid=probe.get("uuid"), expected_pci=probe.get("pci_bus_id"),
    task_shapes=[(32, 32, 32, 32, 3)], workers=1,
    budget_bytes=2 * 1024 ** 3, reservations=[1024 ** 2])
out = {{"enabled": bool(handle.enabled), "reason": handle.reason}}
if not handle.enabled:
    print(json.dumps(out)); raise SystemExit(0)
zgph.init_client(handle.client_payload())
h = w = 32
yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
rgb = np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=-1).astype(np.float32)
chw = np.ascontiguousarray(np.moveaxis(rgb, -1, 0))
s = WCS(naxis=2); s.wcs.ctype = ["RA---TAN", "DEC--TAN"]
s.wcs.crpix = [16.5, 16.5]; s.wcs.crval = [210.0, 54.0]
s.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]]); s.array_shape = (h, w)
p = WCS(s.to_header(relax=True)); p.wcs.crpix = [16.87, 32.21]; p.array_shape = (h, w)
cpu = zxe.reproject_cropped_fast(chw, s, p, (h, w))
detail = {{}}
gpu = zgph.reproject_via_client(chw, s, p, (h, w), timings=detail)
out.update({{
    "rgb_equal": bool(np.array_equal(cpu[0], gpu[0], equal_nan=True)),
    "geom_equal": bool(np.array_equal(cpu[1], gpu[1])),
    "channels_reported": len(detail.get("client_channels") or []),
    "timings": dict(handle.diagnostics().get("timings") or {{}}),
    "startup": dict(handle.owner_startup or {{}}),
    "preflight_phases": dict(
        (handle.diagnostics().get("preflight") or {{}}).get("phases") or {{}}
    ),
    "owner_pid": handle.owner_pid,
}})
zgph.init_client(None)
handle.close()
out["profile"] = handle.owner_profile()
out["owner_gone"] = not __import__("psutil").pid_exists(handle.owner_pid)
print(json.dumps(out))
'''


@pytest.mark.skipif(not _CUDA_CAPABLE, reason=f"no usable CUDA device ({_CUDA_REASON})")
def test_real_cuda_owner_publishes_truthful_counters(tmp_path):
    """On a REAL device: attach sentinel, timings, and no science drift.

    Exercises the production primitives end to end (preflight -> activate ->
    client -> owner -> counters -> close), so the published numbers are checked
    against real CUDA events rather than a stub.
    """
    import json
    import subprocess

    # NB: run with ``-c`` (no ``__main__`` file). The owner/preflight contexts are
    # "spawn", and a spawn child re-imports a main MODULE; a script file without an
    # ``if __name__ == "__main__"`` guard would re-execute the whole probe in every
    # child. ``-c`` has no module to re-import, exactly like the existing smoke.
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _REAL_DEVICE_PROBE.format(src=SRC)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["enabled"] is True, payload.get("reason")

    # science unchanged through the instrumented path
    assert payload["rgb_equal"] is True
    assert payload["geom_equal"] is True
    assert payload["channels_reported"] == 3

    # decide-phase split is complete on the real admission path
    timings = payload["timings"]
    for key in ("decide_s", "plan_s", "preflight_s", "admission_s", "alloc_s",
                "spawn_s", "ready_s"):
        assert isinstance(timings.get(key), float), (key, timings)
    assert timings["startup_s"] is not None
    assert timings["clock"] == "host_perf_counter"
    assert "import_s" in payload["startup"]

    prof = payload["profile"]
    assert prof["available"] is True
    assert prof["owner_attached"] is True
    assert prof["state"] == "served"
    assert prof["requests_done"] == 3, "one request per interpolated channel"
    assert prof["requests_failed"] == 0
    assert prof["timed_requests"] == 3
    assert prof["device_time_available"] is True
    assert prof["device_time_errors"] == 0
    # a REAL attach measured a positive duration (and the sentinel is independent)
    assert prof["attach_s"] > 0.0
    # every stage of a real request is present and positive
    assert prof["h2d_src_s"]["sum"] > 0.0
    assert prof["h2d_coords_s"]["sum"] > 0.0
    assert prof["d2h_sync_s"]["sum"] > 0.0
    assert prof["kernel_ms"]["sum"] > 0.0
    assert prof["req_host_s"]["sum"] > 0.0
    # the whole request contains the kernel and the copy (ms -> s)
    kernel_s = prof["kernel_ms"]["sum"] / 1000.0
    assert prof["req_host_s"]["sum"] >= kernel_s + prof["d2h_sync_s"]["sum"] - 1e-6
    # the copy wall and the copy event delta must agree within a loose factor
    # (both measure the same copy; the event delta carries host lag)
    copy_host = prof["d2h_sync_s"]["sum"]
    copy_dev = prof["d2h_dev_ms"]["sum"] / 1000.0
    assert 0.1 <= copy_dev / copy_host <= 10.0, (copy_host, copy_dev)
    assert payload["owner_gone"] is True


# ---------------------------------------------------------------------------
# 8. GPU OFF: the instrumentation imports nothing GPU-related
# ---------------------------------------------------------------------------
def test_product_shaped_gpu_off_publishes_no_profiling_and_no_line(tmp_path):
    """F1: the product passes ``requested: False`` on EVERY CPU run.

    That shape must gain NO profiling block, NO [ZEGRID][PROFILE] line and NO new
    diagnostics keys — otherwise every ordinary user gets new log noise and a
    manifest block for a feature they did not enable. A GPU-REQUESTED refusal
    stays profiled (the neighbouring test).
    """
    frames, canvas, config, decode = _tiny_gauge_setup()
    emitted: list = []
    diag: dict = {}
    g, _ids = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "off"),
        workers=1, counts_workers=1, diagnostics=diag,
        gpu_photometry={"requested": False, "eligible_device": False,
                        "expected_uuid": None, "expected_pci": None},
        emit=lambda msg, level="INFO": emitted.append((msg, level)))

    gp = diag["gpu_photometry"]
    assert gp["requested"] is False
    assert gp["reason"] == "gpu_not_requested"
    # the historical OFF block, with NO additive profiling key
    assert "profiling" not in gp
    # exactly the HISTORICAL (pre-P3) M2 key set: routes/effective/max_in_flight
    # predate this mission; the only key P3 could add is ``profiling``.
    assert set(gp) == {
        "requested", "attempted", "admitted", "used", "enabled", "reason",
        "experimental", "parity", "scope", "routes", "fallback",
        "max_in_flight", "effective",
    }
    assert not [m for m, _lv in emitted if "[ZEGRID][PROFILE]" in m]
    # the sticky per-run detail flag is re-armed OFF (a pooled worker keeps it)
    assert zph._GAUGE_PAIR_PROFILE is False
    import zemosaic.zemosaic_zegrid_mode as zm
    assert zm._render_gpu_profiling_line(gp) is None
    # science unaffected by the OFF switch (same shape as the plain CPU gauge)
    assert g.coefficients.shape == (len(frames), 3, 2)
    assert g.reference_index >= 0


def test_off_path_imports_no_zemosaic_gpu_module():
    """GPU OFF must not load OUR GPU modules (F2: cupy alone is not the invariant).

    A third-party dependency (``dask.array.chunk_types``, pulled in by
    ``reproject``) optimistically does ``import cupy`` when CuPy happens to be
    installed, so asserting ``"cupy" not in sys.modules`` measures the
    environment, not the product. The product invariant is that importing
    ``execution``/``photometric`` loads none of ZeMosaic's GPU modules; the
    second subprocess additionally proves the product does not NEED CuPy at all
    by making any ``import cupy`` fail.
    """
    import subprocess

    product_modules = (
        "'zemosaic.core.zegrid.gpu_photometry',"
        "'zemosaic.core.zegrid.gpu',"
        "'zemosaic.core.zegrid.gpu_device_selection'"
    )
    plain = (
        "import sys\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "from zemosaic.core.zegrid import execution, photometric\n"
        f"loaded = [m for m in ({product_modules},) if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "print('clean')\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", plain],
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "clean"

    # hard proof that the CPU path needs no CuPy, independent of the host's
    # dask/cupy combination: any ``import cupy`` raises.
    blocked = (
        "import sys\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "class _Block:\n"
        "    def find_module(self, name, path=None):\n"
        "        return None\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'cupy' or name.startswith('cupy.'):\n"
        "            raise ImportError('cupy blocked for the OFF-path test')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from zemosaic.core.zegrid import execution, photometric\n"
        "assert 'cupy' not in sys.modules\n"
        f"loaded = [m for m in ({product_modules},) if m in sys.modules]\n"
        "assert not loaded, loaded\n"
        "print('clean')\n"
    )
    proc2 = subprocess.run([sys.executable, "-B", "-c", blocked],
                           capture_output=True, text=True, timeout=180)
    assert proc2.returncode == 0, proc2.stderr
    assert proc2.stdout.strip().splitlines()[-1] == "clean"


# ---------------------------------------------------------------------------
# 9. d2h_sync_s boundary: the copy wall must EXCLUDE the kernel interval
# ---------------------------------------------------------------------------
_OWNER_STUB_CLOCK = r'''
import json, os, sys, threading, types
sys.path.insert(0, {src!r})
import multiprocessing as mp
from multiprocessing import shared_memory as shm

import numpy as np
from scipy.ndimage import map_coordinates as scipy_map

from zemosaic.core.zegrid import gpu_photometry as zgph

# F3: when True, every CUDA event read raises (cudaErrorNotReady shape).
EVENT_RAISES = {event_raises}

# Deterministic fake clock: every stub operation ADVANCES it by an exact amount,
# so each published duration has one expected value and a wrong boundary is not
# a matter of jitter.
H2D_SRC_S = 0.010
H2D_COORDS_S = 0.020
KERNEL_S = 0.500
COPY_S = 0.030


class _Clock:
    def __init__(self):
        self.t = 0.0


CLOCK = _Clock()


def _perf_counter():
    return CLOCK.t


# Only the OWNER's time usage is replaced; the client keeps the real clock.
zgph.time = types.SimpleNamespace(perf_counter=_perf_counter)


class _Event:
    def __init__(self):
        self.stamp = None

    def record(self):
        self.stamp = CLOCK.t

    def elapsed_time(self, other):
        if EVENT_RAISES:
            raise RuntimeError("cudaErrorNotReady")
        if self.stamp is None or other.stamp is None:
            raise RuntimeError("event not recorded")
        return float(other.stamp - self.stamp) * 1000.0  # ms


class _Runtime:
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


_stage = {{"asarray": 0}}


def _asarray(a):
    # first call = source, second = coords (the owner's exact order)
    _stage["asarray"] += 1
    CLOCK.t += H2D_SRC_S if _stage["asarray"] == 1 else H2D_COORDS_S
    return np.array(a, copy=True)


def _asnumpy(a):
    CLOCK.t += COPY_S
    return np.array(a, copy=True)


def _gmap(a, c, order=1, mode="constant", cval=np.nan):
    CLOCK.t += KERNEL_S
    return scipy_map(np.asarray(a), np.asarray(c), order=order, mode=mode, cval=cval)


cupy = types.ModuleType("cupy")
cupy.__version__ = "stub"
cupy.cuda = types.SimpleNamespace(runtime=_Runtime(), Event=_Event)
cupy.asarray = _asarray
cupy.asnumpy = _asnumpy
cupyx = types.ModuleType("cupyx")
cupyx_scipy = types.ModuleType("cupyx.scipy")
cupyx_ndimage = types.ModuleType("cupyx.scipy.ndimage")
cupyx_ndimage.map_coordinates = _gmap
sys.modules["cupy"] = cupy
sys.modules["cupyx"] = cupyx
sys.modules["cupyx.scipy"] = cupyx_scipy
sys.modules["cupyx.scipy.ndimage"] = cupyx_ndimage

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, 64, 64
token = "clockstub_%d" % os.getpid()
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
owner = threading.Thread(
    target=zgph._owner_main,
    args=(payload, {{"uuid": None, "pci_bus_id": None}}, ready),
    daemon=True,
)
owner.start()
ready.get(timeout=30)
client = zgph._Client(payload)
values = client.map_channel(np.arange(64, dtype=np.float64).reshape(8, 8),
                            np.array([[0.0, 1.5], [0.0, 2.5]]))
payload["stop"].set()
payload["req_q"].put(-1)
owner.join(30)
stats_view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64, buffer=segs[5].buf)
stats = zgph.read_owner_stats(stats_view)
out = {{
    "owner_alive": owner.is_alive(),
    "n_values": int(values.size),
    "expected": {{
        "h2d_src_s": H2D_SRC_S,
        "h2d_coords_s": H2D_COORDS_S,
        "d2h_sync_s": COPY_S,
        "kernel_ms": KERNEL_S * 1000.0,
        "d2h_dev_ms": COPY_S * 1000.0,
        "req_host_s": H2D_SRC_S + H2D_COORDS_S + KERNEL_S + COPY_S,
    }},
    "stats": stats,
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


def test_d2h_sync_excludes_the_kernel_interval(tmp_path):
    """`d2h_sync_s` is the copy wall only: the OLD boundary reported 0.53 s here.

    With a deterministic fake clock the expected values are exact: src H2D
    0.010 s, coords H2D 0.020 s, kernel 0.500 s (500 ms by event), copy 0.030 s,
    whole request 0.560 s. A boundary taken before ``gmap`` would make
    ``d2h_sync_s == 0.530`` — the assertion below fails in that case.
    """
    import json
    import subprocess

    path = tmp_path / "owner_clock_stub.py"
    path.write_text(_OWNER_STUB_CLOCK.format(src=SRC, event_raises=False),
                    encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    stats = payload["stats"]
    exp = payload["expected"]

    assert payload["owner_alive"] is False
    assert stats["available"] is True
    # F4: this fake clock makes attach instantaneous (attach_s == 0.0) yet the
    # explicit sentinel still proves the owner attached.
    assert stats["attach_s"] == pytest.approx(0.0, abs=0.0)
    assert stats["owner_attached"] is True
    assert stats["state"] == "served"
    assert stats["requests_done"] == 1
    assert stats["timed_requests"] == 1
    assert stats["device_time_errors"] == 0

    # the fixed boundary: the copy interval, NOT copy+kernel
    assert stats["d2h_sync_s"]["sum"] == pytest.approx(exp["d2h_sync_s"], abs=1e-9)
    assert stats["d2h_sync_s"]["max"] == pytest.approx(exp["d2h_sync_s"], abs=1e-9)
    # ... and the old (defective) boundary is explicitly excluded
    assert stats["d2h_sync_s"]["sum"] != pytest.approx(
        exp["d2h_sync_s"] + exp["kernel_ms"] / 1000.0, abs=1e-9
    ), "d2h_sync_s must not include the kernel launch/compute interval"

    assert stats["h2d_src_s"]["sum"] == pytest.approx(exp["h2d_src_s"], abs=1e-9)
    assert stats["h2d_coords_s"]["sum"] == pytest.approx(exp["h2d_coords_s"], abs=1e-9)
    # device attribution is unchanged and still comes from the event pair
    assert stats["kernel_ms"]["sum"] == pytest.approx(exp["kernel_ms"], abs=1e-9)
    assert stats["d2h_dev_ms"]["sum"] == pytest.approx(exp["d2h_dev_ms"], abs=1e-9)
    # req_host_s keeps its documented meaning (whole owner-side handling) and now
    # TILES exactly as h2d_src + h2d_coords + kernel + d2h
    assert stats["req_host_s"]["sum"] == pytest.approx(exp["req_host_s"], abs=1e-9)
    tiled = (
        stats["h2d_src_s"]["sum"]
        + stats["h2d_coords_s"]["sum"]
        + stats["kernel_ms"]["sum"] / 1000.0
        + stats["d2h_sync_s"]["sum"]
    )
    assert tiled == pytest.approx(stats["req_host_s"]["sum"], abs=1e-9)


def test_event_read_failure_keeps_host_counters_and_marks_device_unavailable(
    tmp_path,
):
    """F3: a failed CUDA event read must not erase a served request.

    The stub raises on EVERY ``elapsed_time`` (cudaErrorNotReady shape). The
    request is still served, ``requests_done``/host sums are intact, and the
    device time is reported as unavailable rather than as zero-duration work.
    """
    import json
    import subprocess

    path = tmp_path / "owner_event_fail.py"
    path.write_text(_OWNER_STUB_CLOCK.format(src=SRC, event_raises=True),
                    encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    stats = payload["stats"]
    exp = payload["expected"]

    assert payload["owner_alive"] is False
    assert payload["n_values"] == 2, "the request was still served"
    assert stats["available"] is True
    assert stats["owner_attached"] is True
    assert stats["state"] == "served"
    # served request counted, host durations present
    assert stats["requests_done"] == 1
    assert stats["h2d_src_s"]["sum"] == pytest.approx(exp["h2d_src_s"], abs=1e-9)
    assert stats["h2d_coords_s"]["sum"] == pytest.approx(exp["h2d_coords_s"], abs=1e-9)
    assert stats["d2h_sync_s"]["sum"] == pytest.approx(exp["d2h_sync_s"], abs=1e-9)
    assert stats["req_host_s"]["sum"] == pytest.approx(exp["req_host_s"], abs=1e-9)
    # device time honestly unavailable, and the failures are counted
    assert stats["timed_requests"] == 0
    assert stats["device_time_errors"] == 1
    assert stats["device_time_available"] is False
    assert stats["device_time_error"] == "event_read_failed"
    assert stats["kernel_ms"]["sum"] == 0.0
    assert stats["d2h_dev_ms"]["sum"] == 0.0
    # never a false zero for a served request
    assert stats["requests_failed"] == 0


def test_owner_profile_is_durable_after_close_and_unavailable_when_absent():
    """Counters survive ``close()`` (snapshot before unlink) and never fabricate."""
    seg = shm.SharedMemory(name=f"prof_stats_close_{os.getpid()}", create=True,
                           size=zgph.OWNER_STATS_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        stats = zgph._owner_stats_words()
        stats.update({"requests_done": 2.0, "timed_requests": 2.0,
                      "kernel_ms_sum": 4.0, "kernel_ms_max": 2.0})
        zgph._write_owner_stats(view, stats)

        handle = zgph.GpuOwnerHandle(enabled=True, reason=None, _stats_view=view)
        assert handle.owner_profile()["requests_done"] == 2
        handle.close()
        after = handle.owner_profile()
        assert after["available"] is True
        assert after["requests_done"] == 2
        assert after["kernel_ms"] == {"sum": 4.0, "max": 2.0}
        # idempotent and stable: no second read of a possibly unmapped buffer
        assert handle.owner_profile() == after
    finally:
        seg.close()
        seg.unlink()

    absent = zgph.GpuOwnerHandle(enabled=True, reason=None)
    profile = absent.owner_profile()
    assert profile["available"] is False
    assert profile["reason"] == "owner_stats_unavailable"
    assert "kernel_ms" not in profile
