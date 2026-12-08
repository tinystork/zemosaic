"""ZM-PHOTO-2B-2 (M2) — experimental GPU pairs-interpolation owner.

Focused, fail-closed tests:

* admission/preflight refusals (never a hidden GPU path, never an unproven budget);
* the lease/circuit behaviour when the owner does not answer;
* the pair-worker route: CPU unchanged without a client, GPU route through the
  product fast path when a client is present, exact CPU fallback on any
  GPU-side refusal (same CHW, decode once);
* the gauge wiring: a refused activation is recorded and the CPU science is
  unchanged; a stub client (scipy) proves the plumbing does not alter the pair
  receipt;
* one real spawn smoke on an independent CUDA capability check (skipped on a
  CPU-only host, never skipped because the code under test failed).

No Windows, no FITS decode, no benchmark, no CUDA teardown tricks.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402


@pytest.fixture(autouse=True)
def _detach_client():
    yield
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass


def _cuda_capability() -> tuple[bool, str]:
    code = (
        "import importlib.util, sys\n"
        "if importlib.util.find_spec('cupy') is None:\n"
        "    print('no_cupy'); raise SystemExit(3)\n"
        "import cupy\n"
        "print(int(cupy.cuda.runtime.getDeviceCount()))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-B", "-c", code],
                              capture_output=True, text=True, timeout=120)
    except Exception as exc:  # noqa: BLE001
        return False, f"capability_probe_failed: {type(exc).__name__}"
    if proc.returncode != 0:
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        return False, f"no_cuda: {tail[-1] if tail else proc.returncode}"
    try:
        count = int((proc.stdout or "").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return False, "capability_probe_unparseable"
    return count > 0, f"cuda_device_count={count}"


_CAPABLE, _CAPABILITY_REASON = _cuda_capability()


# ---------------------------------------------------------------------------
# 1. sizing / admission (pure)
# ---------------------------------------------------------------------------
def test_plan_requirements_sizes_worst_case():
    req = zgph.plan_requirements([(32, 32, 32, 32, 3), (64, 48, 64, 48, 3)])
    assert req["tasks"] == 2
    assert req["max_src_px"] == 64 * 48
    assert req["max_area_px"] == 64 * 48
    assert req["slot_bytes"] == 8 * 64 * 48 + 16 * 64 * 48 + 8 * 64 * 48
    assert req["device_live_bytes"] == req["slot_bytes"]
    assert req["staging_bytes"] >= 8 * 64 * 48


def test_plan_requirements_empty():
    req = zgph.plan_requirements([])
    assert req["tasks"] == 0 and req["slot_bytes"] == 0


def _activate_kwargs(**over):
    base = dict(
        requested=True,
        eligible_device=True,
        expected_uuid="GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e",
        expected_pci="0000:01:00.0",
        task_shapes=[(32, 32, 32, 32, 3)],
        workers=1,
        budget_bytes=2 * 1024 ** 3,
        reservations=[1024 ** 2],
    )
    base.update(over)
    return base


def test_activate_refuses_without_request_or_verified_device():
    h = zgph.activate(**_activate_kwargs(requested=False))
    assert h.enabled is False and h.reason == "gpu_not_requested"
    h = zgph.activate(**_activate_kwargs(eligible_device=False))
    assert h.enabled is False and h.reason == "device_not_verified"


def test_activate_refuses_unpriced_budget_or_reservations():
    h = zgph.activate(**_activate_kwargs(budget_bytes=None))
    assert h.reason == "pairs_budget_unknown"
    h = zgph.activate(**_activate_kwargs(reservations=None))
    assert h.reason == "pairs_reservations_unknown"


def test_activate_refuses_daemonic_parent(monkeypatch):
    from zemosaic.core.zegrid import parallel as zpar

    monkeypatch.setattr(zpar, "_parent_is_daemonic", lambda: True)
    h = zgph.activate(**_activate_kwargs())
    assert h.enabled is False and h.reason == "daemonic_parent"


def test_activate_refuses_when_spawn_unavailable(monkeypatch):
    import multiprocessing as mp

    def boom(_method):
        raise RuntimeError("no spawn here")

    monkeypatch.setattr(mp, "get_context", boom)
    h = zgph.activate(**_activate_kwargs())
    assert h.enabled is False and h.reason.startswith("spawn_unavailable")


def _preflight_ok(**over):
    base = {
        "ok": True,
        "reason": None,
        "baseline_peak_bytes": 400 * 1024 ** 2,
        "baseline_counter": "linux_vmhwm",
        "device": {
            "available": True,
            "device": "NVIDIA GeForce MX150",
            "uuid": "GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e",
            "pci_bus_id": "0000:01:00.0",
            "current_device_after": 0,
            "vram_free_bytes": 2 * 1024 ** 3,
        },
    }
    base.update(over)
    return base


def test_activate_refuses_identity_mismatch(monkeypatch):
    pre = _preflight_ok()
    pre["device"] = dict(pre["device"], uuid="GPU-11111111-2222-3333-4444-555555555555")
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(**_activate_kwargs())
    assert h.enabled is False and h.reason == "device_identity_mismatch"


def test_activate_refuses_when_current_device_is_not_zero(monkeypatch):
    pre = _preflight_ok()
    pre["device"] = dict(pre["device"], current_device_after=1)
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(**_activate_kwargs())
    assert h.reason == "selected_device_not_executable"


def test_activate_refuses_insufficient_vram(monkeypatch):
    pre = _preflight_ok()
    pre["device"] = dict(pre["device"], vram_free_bytes=64 * 1024 ** 2)
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(**_activate_kwargs())
    assert h.reason == "vram_insufficient"
    assert h.device_bound_bytes > 0


def test_activate_refuses_when_no_true_peak_counter(monkeypatch):
    pre = _preflight_ok(baseline_peak_bytes=None, baseline_counter="unavailable")
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(**_activate_kwargs())
    assert h.reason == "baseline_counter_unavailable"


def test_plan_slots_charges_the_owner_d2h_temporary_at_the_boundary():
    """A budget that admits the OLD cost must refuse once 8*Amax is charged."""
    req = zgph.plan_requirements([(32, 32, 32, 32, 3)])
    baseline = 400 * 1024 ** 2 + zgph.OWNER_BASELINE_MARGIN_BYTES
    budget = baseline + req["slot_bytes"] + req["staging_bytes"]  # old cost
    k_old, _ = zgph.plan_slots(
        baseline_bytes=baseline, slot_bytes=req["slot_bytes"],
        staging_bytes=req["staging_bytes"], owner_temp_bytes=0,
        workers=1, budget_bytes=budget, reservations=[0])
    assert k_old == 1, "the pre-correction model would have admitted this"
    k_new, _ = zgph.plan_slots(
        baseline_bytes=baseline, slot_bytes=req["slot_bytes"],
        staging_bytes=req["staging_bytes"],
        owner_temp_bytes=req["owner_temp_bytes"],
        workers=1, budget_bytes=budget, reservations=[0])
    assert k_new == 0, "the owner D2H temporary must not be free"


def test_activate_refuses_when_budget_cannot_hold_owner(monkeypatch):
    pre = _preflight_ok()
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(**_activate_kwargs(budget_bytes=64 * 1024 ** 2))
    assert h.reason == "pairs_budget_insufficient"
    assert h.owner_baseline_bytes > 400 * 1024 ** 2


# ---------------------------------------------------------------------------
# 2. lease / circuit (no owner running)
# ---------------------------------------------------------------------------
def _fake_payload(slots=1, max_src=64, max_area=64):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    from multiprocessing import shared_memory as shm

    token = f"test_{os.getpid()}_{id(object())}"
    segs = []
    for name, size in (
        (f"{token}_meta", slots * zgph._META_LEN * 4),
        (f"{token}_src", slots * max_src * 8),
        (f"{token}_coords", slots * 2 * max_area * 8),
        (f"{token}_out", slots * max_area * 8),
        (f"{token}_ctl", zgph._CTL_LEN * 4),
    ):
        segs.append(shm.SharedMemory(name=name, create=True, size=size))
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


def test_client_timeout_opens_circuit_and_quarantines_slot(monkeypatch):
    monkeypatch.setattr(zgph, "DONE_TIMEOUT_S", 0.05)
    payload, segs = _fake_payload(slots=1)
    try:
        client = zgph._Client(payload)
        src = np.zeros((8, 8), dtype=np.float64)
        coords = np.zeros((2, 8), dtype=np.float64)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            client.map_channel(src, coords, order=1, mode="constant", cval=np.nan)
        assert exc.value.reason == "owner_timeout"
        assert client.circuit_open() is True
        # the slot is NOT returned to the free pool (quarantined)
        assert client.free_q.empty()
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc2:
            client.map_channel(src, coords, order=1, mode="constant", cval=np.nan)
        assert exc2.value.reason == "circuit_open"
        client.close()
    finally:
        for seg in segs:
            try:
                seg.close()
                seg.unlink()
            except Exception:  # noqa: BLE001
                pass


def test_client_rejects_oversized_request():
    payload, segs = _fake_payload(slots=1, max_src=16, max_area=16)
    try:
        client = zgph._Client(payload)
        with pytest.raises(zgph.GpuPhotometryUnavailable) as exc:
            client.map_channel(np.zeros((8, 8)), np.zeros((2, 64)))
        assert exc.value.reason == "request_too_large"
        client.close()
    finally:
        for seg in segs:
            try:
                seg.close()
                seg.unlink()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# 3. pair-worker route (CPU unchanged / GPU plumbing / exact fallback)
# ---------------------------------------------------------------------------
def _tiny_pair_setup():
    from astropy.wcs import WCS

    from zemosaic.core.zegrid import geometry as zg
    from zemosaic.core.zegrid import photometric as zph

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

    # the gauge reference plane is HWC and must carry real structure (a flat
    # plane has no noise -> the frozen reference quality gate would fail).
    zph._GAUGE_R_FULL = np.ascontiguousarray(rgb)
    zph._GAUGE_R_SUP = np.ones((h, w), dtype=bool)
    task = (1, lambda _f: rgb, frame, (0, h, 0, w), header, (h, w),
            "sky_mean", "noise_variance", False, None)
    return rgb, task, zph


def test_pair_worker_cpu_route_without_client():
    _rgb, task, zph = _tiny_pair_setup()
    receipt = zph._pair_worker(task)
    assert receipt["gpu_route"] == "cpu"
    assert receipt["gpu_reason"] is None
    assert receipt["coeff"].shape == (3, 2)
    np.testing.assert_allclose(receipt["coeff"][:, 0], 1.0, rtol=1e-9)


def test_pair_worker_gpu_route_with_scipy_stub_client(monkeypatch):
    """The GPU plumbing must not change the pair receipt (stub = scipy)."""
    from scipy.ndimage import map_coordinates as scipy_map

    rgb, task, zph = _tiny_pair_setup()
    receipt_cpu = zph._pair_worker(task)

    class _StubClient:
        def map_channel(self, src, coords, order=3, mode="constant", cval=0.0,
                        prefilter=True):
            return scipy_map(src, coords, order=order, mode=mode, cval=cval,
                             prefilter=prefilter)

    monkeypatch.setattr(zgph, "_CLIENT", _StubClient())
    receipt_gpu = zph._pair_worker(task)
    assert receipt_gpu["gpu_route"] == "gpu"
    assert np.array_equal(receipt_cpu["coeff"], receipt_gpu["coeff"],
                          equal_nan=True)
    assert receipt_cpu["norm_active"] == receipt_gpu["norm_active"]
    assert receipt_cpu["raw_weight"] == receipt_gpu["raw_weight"]


def test_pair_worker_falls_back_on_gpu_refusal(monkeypatch):
    rgb, task, zph = _tiny_pair_setup()
    receipt_cpu = zph._pair_worker(task)
    calls = {"n": 0}

    class _BrokenClient:
        def map_channel(self, *a, **k):
            calls["n"] += 1
            raise zgph.GpuPhotometryUnavailable("owner_timeout")

    monkeypatch.setattr(zgph, "_CLIENT", _BrokenClient())
    receipt = zph._pair_worker(task)
    assert calls["n"] >= 1
    assert receipt["gpu_route"] == "cpu_fallback:owner_timeout"
    assert receipt["gpu_reason"] == "owner_timeout"
    # the CPU fallback is the SAME science, from the same decode
    assert np.array_equal(receipt_cpu["coeff"], receipt["coeff"], equal_nan=True)
    assert receipt_cpu["norm_active"] == receipt["norm_active"]


# ---------------------------------------------------------------------------
# 4. gauge wiring: refused activation is recorded, CPU science unchanged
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


def _gauge_snapshot(gauge):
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


def test_gauge_records_refused_gpu_and_keeps_cpu_science(tmp_path, monkeypatch):
    from zemosaic.core.zegrid import photometric as zph

    frames, canvas, config, decode = _tiny_gauge_setup()
    diag_plain: dict = {}
    g_plain, ids_plain = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "c1"),
        workers=1, counts_workers=1, diagnostics=diag_plain)
    assert "gpu_photometry" not in diag_plain

    diag_gpu: dict = {}
    g_gpu, ids_gpu = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "c2"),
        workers=1, counts_workers=1, diagnostics=diag_gpu,
        gpu_photometry={"requested": True, "eligible_device": False,
                        "expected_uuid": None, "expected_pci": None})
    a, b = _gauge_snapshot(g_plain), _gauge_snapshot(g_gpu)
    assert a["reference_index"] == b["reference_index"]
    assert np.array_equal(a["coefficients"], b["coefficients"], equal_nan=True)
    assert np.array_equal(a["weights"], b["weights"], equal_nan=True)
    assert np.array_equal(a["norm_active"], b["norm_active"])
    assert a["exclusions"] == b["exclusions"]
    assert diag_gpu["gpu_photometry"]["enabled"] is False
    # no adaptive plan in this synthetic call -> the refusal is recorded, not hidden
    assert diag_gpu["gpu_photometry"]["reason"] == "pairs_plan_unavailable"


def test_gauge_without_gpu_argument_is_byte_identical(tmp_path):
    from zemosaic.core.zegrid import photometric as zph

    frames, canvas, config, decode = _tiny_gauge_setup()
    g1, ids1 = zph.compute_global_gauge(frames, canvas, decode, config,
                                        str(tmp_path / "a"), workers=1, counts_workers=1)
    g2, ids2 = zph.compute_global_gauge(frames, canvas, decode, config,
                                        str(tmp_path / "b"), workers=1, counts_workers=1)
    assert ids1 == ids2
    assert np.array_equal(g1.coefficients, g2.coefficients, equal_nan=True)
    assert np.array_equal(g1.weights, g2.weights, equal_nan=True)


# ---------------------------------------------------------------------------
# 4b. F1 true-peak counter, F2 cleanup funnel, F4 OFF, F5 routes, authority
# ---------------------------------------------------------------------------
def test_process_peak_prefers_platform_peak_not_current_rss(monkeypatch):
    import builtins

    real_open = builtins.open

    def no_proc(path, *a, **k):
        if str(path).startswith("/proc/"):
            raise FileNotFoundError(path)
        return real_open(path, *a, **k)

    class _Info:
        rss = 111 * 1024 ** 2
        peak_wset = 222 * 1024 ** 2

    class _Proc:
        def memory_info(self):
            return _Info()

    fake_psutil = types.SimpleNamespace(Process=lambda: _Proc())
    monkeypatch.setattr(builtins, "open", no_proc)
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    value, counter = zgph._process_peak_bytes()
    assert value == 222 * 1024 ** 2, "current RSS must never be used as a peak"
    assert counter == "psutil_peak_wset"


def test_process_peak_refuses_when_no_counter_exists(monkeypatch):
    import builtins

    real_open = builtins.open

    def no_proc(path, *a, **k):
        if str(path).startswith("/proc/"):
            raise FileNotFoundError(path)
        return real_open(path, *a, **k)

    class _Info:
        rss = 111 * 1024 ** 2

    class _Proc:
        def memory_info(self):
            return _Info()

    monkeypatch.setattr(builtins, "open", no_proc)
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=lambda: _Proc()))
    value, counter = zgph._process_peak_bytes()
    assert value is None
    assert counter == "unavailable"


class _FailingCtx:
    """Delegating spawn context that fails at one creation stage."""

    def __init__(self, real, stage):
        self.real = real
        self.stage = stage
        self.queues = 0

    def Event(self):
        if self.stage == "event":
            raise OSError("injected event failure")
        return self.real.Event()

    def Queue(self):
        self.queues += 1
        if self.stage == "queue" or (self.stage == "put" and self.queues == 1):
            if self.stage == "queue":
                raise OSError("injected queue failure")
            import queue as _q

            class _BadQueue:
                def __init__(self, inner):
                    self._inner = inner

                def put(self, *a, **k):
                    raise OSError("injected put failure")

                def __getattr__(self, name):
                    return getattr(self._inner, name)

            return _BadQueue(self.real.Queue())
        return self.real.Queue()

    def Process(self, *a, **k):
        if self.stage == "process":
            raise OSError("injected process failure")
        return self.real.Process(*a, **k)


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="no /dev/shm on this host")
@pytest.mark.parametrize("stage", ["event", "queue", "put", "process"])
def test_primitive_creation_failure_leaks_nothing(monkeypatch, stage):
    import multiprocessing as mp

    pre = _preflight_ok()
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    real_ctx = mp.get_context("spawn")
    monkeypatch.setattr(zgph, "_get_context", lambda: _FailingCtx(real_ctx, stage))

    before = {n for n in os.listdir("/dev/shm") if n.startswith(zgph._SHM_PREFIX)}
    h = zgph.activate(**_activate_kwargs())
    after = {n for n in os.listdir("/dev/shm") if n.startswith(zgph._SHM_PREFIX)}
    assert h.enabled is False
    assert h.reason.startswith("shm_primitives_unavailable") or \
        h.reason.startswith("owner_spawn_failed"), h.reason
    assert after == before, f"orphaned shared memory: {after - before}"


def test_off_path_is_quiet_and_truthful(tmp_path):
    from zemosaic.core.zegrid import photometric as zph

    frames, canvas, config, decode = _tiny_gauge_setup()
    diag: dict = {}
    emitted = []
    zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "off"),
        workers=1, counts_workers=1, diagnostics=diag,
        emit=lambda msg, lvl="INFO": emitted.append((lvl, msg)),
        gpu_photometry={"requested": False, "eligible_device": False,
                        "expected_uuid": None, "expected_pci": None})
    block = diag["gpu_photometry"]
    assert block["requested"] is False
    assert block["attempted"] is False
    assert block["used"] == 0
    assert block["enabled"] is False
    assert block["reason"] == "gpu_not_requested"
    assert not [m for lvl, m in emitted if lvl == "WARN"], emitted


def test_gpu_route_aggregation_keeps_bounded_reasons():
    from zemosaic.core.zegrid import photometric as zph

    routes = zph._aggregate_gpu_routes([
        {"gpu_route": "gpu"},
        {"gpu_route": "cpu_fallback:owner_timeout"},
        {"gpu_route": "cpu_fallback:owner_timeout"},
        {"gpu_route": "cpu_fallback:circuit_open"},
        {"gpu_route": "cpu_fallback:unexpected:ValueError"},
        {"gpu_route": "something_unbounded: C:/secret/path"},
    ])
    assert routes == {
        "gpu": 1,
        "cpu_fallback:owner_timeout": 2,
        "cpu_fallback:circuit_open": 1,
        "cpu_fallback:unexpected:ValueError": 1,
        "other": 1,
    }


def test_bounded_reason_maps_exceptions_to_closed_set():
    assert zgph.bounded_reason(
        zgph.GpuPhotometryUnavailable("owner_timeout")) == "owner_timeout"
    assert zgph.bounded_reason(
        zgph.GpuPhotometryUnavailable("submit_failed:OSError")) == "submit_failed"
    assert zgph.bounded_reason(
        zgph.GpuPhotometryUnavailable("weird:/home/user/secret")) == "other"
    assert zgph.bounded_reason(ValueError("boom")) == "unexpected:ValueError"


def test_gpu_photometry_authority_gate():
    import zemosaic.zemosaic_zegrid_mode as zm

    assert zm._gpu_photometry_authority(None) is None
    base = {"requested": True, "available": True, "attempted": True,
            "device_identity_verified": True, "device_uuid": "GPU-x",
            "device_pci_bus_id": "0000:01:00.0", "device": "d"}
    auth = zm._gpu_photometry_authority(base)
    assert auth["eligible_device"] is True
    assert auth["expected_uuid"] == "GPU-x"
    # identity verification without any identity is NOT eligible
    no_id = dict(base, device_uuid=None, device_pci_bus_id=None)
    assert zm._gpu_photometry_authority(no_id)["eligible_device"] is False
    # not attempted / not available also refuse
    assert zm._gpu_photometry_authority(dict(base, attempted=False))["eligible_device"] is False
    assert zm._gpu_photometry_authority(dict(base, available=False))["eligible_device"] is False


def test_diagnostics_publish_true_peak_and_counter(monkeypatch):
    # refused: no true peak counter -> the reason and the counter are published
    pre = _preflight_ok(baseline_peak_bytes=None, baseline_counter="unavailable")
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    h = zgph.activate(**_activate_kwargs())
    assert h.reason == "baseline_counter_unavailable"
    diag = h.diagnostics()
    assert diag["preflight"]["baseline_counter"] == "unavailable"
    assert "baseline_rss_bytes" not in diag["preflight"]
    assert diag["preflight"]["baseline_peak_bytes"] is None

    # enabled: the exact measured values are published
    h2 = zgph.GpuOwnerHandle(
        enabled=True, reason=None,
        preflight={"ok": True, "reason": None,
                   "baseline_peak_bytes": 489_684_992,
                   "baseline_counter": "linux_vmhwm"})
    d2 = h2.diagnostics()
    assert d2["preflight"]["baseline_peak_bytes"] == 489_684_992
    assert d2["preflight"]["baseline_counter"] == "linux_vmhwm"


def test_run_log_gpu_line_carries_cap_and_route_fields():
    import zemosaic.zemosaic_zegrid_mode as zm

    line = zm._render_gpu_photometry_line({
        "requested": True, "attempted": True, "enabled": True,
        "effective": False, "effective_reason": "all_pairs_cpu",
        "used": 0, "fallback": 3, "reason": None,
        "planned_cap": 6, "admitted_workers": 1, "max_in_flight": 1,
        "concurrency_reduced": True, "slots": 1,
        "owner_identity": {"device": "MX150", "pci_bus_id": "0000:01:00.0"},
        "preflight": {"baseline_peak_bytes": 489684992,
                      "baseline_counter": "linux_vmhwm"},
    })
    for needle in ("planned_cap=6", "admitted_workers=1", "max_in_flight=1",
                   "effective=False", "effective_reason=all_pairs_cpu",
                   "concurrency_reduced=True", "preflight_counter=linux_vmhwm"):
        assert needle in line, needle
    # absent keys must never crash the durable log
    sparse = zm._render_gpu_photometry_line({"requested": True})
    assert "gpu_photometry(M2 experimental)" in sparse
    assert zm._render_gpu_photometry_line(None) is None
    assert zm._render_gpu_photometry_line({}) is None


# ---------------------------------------------------------------------------
# 5. real owner spawn smoke (independent capability gate)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not _CAPABLE, reason=f"no usable CUDA device ({_CAPABILITY_REASON})")
def test_real_owner_spawn_roundtrip(tmp_path):
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "import numpy as np\n"
        "from astropy.wcs import WCS\n"
        "from zemosaic.core.zegrid import execution as zxe\n"
        "from zemosaic.core.zegrid import gpu as zgpu\n"
        "from zemosaic.core.zegrid import gpu_photometry as zgph\n"
        "probe = zgpu.probe_gpu_backend(0)\n"
        "handle = zgph.activate(requested=True, eligible_device=True,\n"
        "    expected_uuid=probe.get('uuid'), expected_pci=probe.get('pci_bus_id'),\n"
        "    task_shapes=[(32,32,32,32,3)], workers=1,\n"
        "    budget_bytes=2*1024**3, reservations=[1024**2])\n"
        "assert handle.enabled, handle.reason\n"
        "zgph.init_client(handle.client_payload())\n"
        "h=w=32\n"
        "yy,xx=np.mgrid[0:h,0:w].astype(np.float32)\n"
        "rgb=np.stack([xx/w,yy/h,(xx+yy)/(h+w)],axis=-1).astype(np.float32)\n"
        "chw=np.ascontiguousarray(np.moveaxis(rgb,-1,0))\n"
        "s=WCS(naxis=2); s.wcs.ctype=['RA---TAN','DEC--TAN']; s.wcs.crpix=[16.5,16.5]\n"
        "s.wcs.crval=[210.,54.]; s.wcs.cd=np.array([[-0.001,0.],[0.,0.001]]); s.array_shape=(h,w)\n"
        "p=WCS(s.to_header(relax=True)); p.wcs.crpix=[16.87,16.21]; p.array_shape=(h,w)\n"
        "cpu=zxe.reproject_cropped_fast(chw,s,p,(h,w))\n"
        "gpu=zgph.reproject_via_client(chw,s,p,(h,w))\n"
        "def _stats(a):\n"
        "    a=np.ascontiguousarray(a)\n"
        "    fin=np.isfinite(a)\n"
        "    return {'sha_finite': __import__('hashlib').sha256(a[fin].tobytes()).hexdigest(),\n"
        "            'sha_nan_mask': __import__('hashlib').sha256(np.isnan(a).tobytes()).hexdigest(),\n"
        "            'n_nan': int(np.count_nonzero(np.isnan(a))),\n"
        "            'n_posinf': int(np.count_nonzero(np.isposinf(a))),\n"
        "            'n_neginf': int(np.count_nonzero(np.isneginf(a))),\n"
        "            'n_poszero': int(np.count_nonzero((a==0)&np.signbit(a)==False)),\n"
        "            'n_negzero': int(np.count_nonzero((a==0)&np.signbit(a)))}\n"
        "cs=_stats(cpu[0]); gs=_stats(gpu[0])\n"
        "out={'rgb_equal': bool(np.array_equal(cpu[0],gpu[0],equal_nan=True)),\n"
        "     'geom_equal': bool(np.array_equal(cpu[1],gpu[1])),\n"
        "     'dtype': str(gpu[0].dtype), 'cpu_stats': cs, 'gpu_stats': gs,\n"
        "     'owner_pid': handle.owner_pid, 'slots': handle.slots}\n"
        "zgph.init_client(None)\n"
        "handle.close()\n"
        "out['owner_gone'] = not __import__('psutil').pid_exists(handle.owner_pid)\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["rgb_equal"] is True
    assert payload["geom_equal"] is True
    assert payload["dtype"] == "float32"
    # reported (and equal here) but still EMPIRICAL: finite-value byte hash,
    # NaN-mask hash and the zero/inf classes are tracked separately so any drift
    # is visible even when `equal_nan=True` would hide a signed-zero change.
    cpu_s, gpu_s = payload["cpu_stats"], payload["gpu_stats"]
    assert cpu_s["sha_finite"] == gpu_s["sha_finite"]
    assert cpu_s["sha_nan_mask"] == gpu_s["sha_nan_mask"]
    for key in ("n_nan", "n_posinf", "n_neginf", "n_poszero", "n_negzero"):
        assert cpu_s[key] == gpu_s[key], key
    assert payload["owner_pid"] > 0
    assert payload["slots"] >= 1
    assert payload["owner_gone"] is True, "the owner must not outlive the handle"
