"""ZM-PHOTO-GPU-CONSERVATIVE-ADMISSION (P2) — focused, fail-closed controls.

The adaptive pairs plan and the GPU owner admission answer DIFFERENT questions.
A plan disabled ONLY by ``no_gain_vs_conservative`` refuses a WIDER CPU pool; it
does not prove the GPU owner cannot run. These tests pin the decoupling:

* a disabled ``no_gain`` plan with a verified device, matching identity, trusted
  budget and a FRESH per-pair reservation model admits the owner and dispatches
  the pairs through ``pmap_reserved`` (bounded, with shared bytes and the
  co-resident reference footprint), never through the unbounded historical
  ``pmap``;
* an unsupported model, a mismatched identity, a stale plan budget, an unknown
  frame geometry, a singleton cap, or an owner refusal (insufficient budget)
  stays fail-closed: no owner, historical conservative CPU dispatch;
* GPU OFF has no owner/probe side effect and no bounded dispatch;
* the admitted CPU/GPU pair path keeps the SAME science as the plain CPU run.

A fake owner handle is used everywhere: nothing here needs a CUDA device, and no
Windows/VRAM/performance claim is made.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zphot  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures / helpers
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

    def decode(frame):
        return arrays[frame.frame_id.logical_path]

    return frames, canvas, config, decode


def _plan_inputs(frames, canvas, config, *, conservative, requested, budget):
    ordered = sorted(frames, key=lambda f: f.frame_id)
    model = zphot.gauge_memory_model(
        canvas,
        ordered,
        normalization=getattr(config, "normalization", None),
        weighting=getattr(config, "weighting", None),
    )
    bbox_map = {
        str(f.frame_id.logical_path): int(
            zphot._bbox_area(zphot._footprint_bbox(f, canvas))
        )
        for f in ordered
    }
    identity = zphot._gauge_plan_identity(model, ordered, canvas, bbox_map)
    plan = zphot.gauge_pairs_adaptive_plan(
        model,
        ordered,
        canvas,
        requested_workers=int(requested),
        decision_budget_bytes=int(budget),
        conservative_workers=int(conservative),
        bbox_by_frame=bbox_map,
    )
    return ordered, model, bbox_map, identity, plan


def _no_gain_plan(frames, canvas, config, *, workers=2, budget=10**12):
    ordered, model, bbox_map, identity, plan = _plan_inputs(
        frames,
        canvas,
        config,
        conservative=int(workers),
        requested=int(workers),
        budget=int(budget),
    )
    assert plan["enabled"] is False
    assert plan["fallback_reason"] == "no_gain_vs_conservative", plan
    ref_key = str(ordered[0].frame_id.logical_path)
    pair_ids = [
        str(f.frame_id.logical_path)
        for f in ordered
        if str(f.frame_id.logical_path) != ref_key
    ]
    return ordered, model, bbox_map, identity, plan, pair_ids


class _FakeHandle:
    """A usable/refused owner handle without any device or spawn."""

    def __init__(
        self, *, enabled=True, workers=2, shared_bytes=123456, reason=None
    ):
        self.enabled = bool(enabled)
        self.workers = int(workers)
        self.shared_bytes = int(shared_bytes if enabled else 0)
        self.reason = reason
        self._ctx = None
        self.closed = False

    def client_payload(self):
        return None if not self.enabled else {"fake": True}

    def diagnostics(self):
        return {
            "enabled": bool(self.enabled),
            "reason": self.reason,
            "experimental": True,
            "parity": "unqualified_empirical_f32",
            "scope": "pairs_interpolation_only",
            "owner_pid": 4242 if self.enabled else None,
            "owner_identity": {
                "device": "fake-device",
                "uuid": "GPU-FAKE",
                "pci_bus_id": "0000:01:00.0",
            },
            "slots": int(self.workers) if self.enabled else 0,
            "slot_bytes": 1,
            "staging_bytes": 1,
            "owner_temp_bytes": 1,
            "shared_bytes": int(self.shared_bytes),
            "owner_baseline_bytes": 1,
            "coexisting_bytes": 0,
            "device_bound_bytes": 1,
            "vram_free_bytes": 1,
            "workers": int(self.workers),
            "preflight": {},
            "timings": {},
        }

    def close(self):
        self.closed = True


def _install_dispatch_spies(monkeypatch):
    """Record bounded vs historical dispatch; run tasks serially in-process."""
    calls = {"reserved": [], "pmap": []}
    real_pmap = zphot.zpar.pmap

    def fake_reserved(worker, tasks, reservations, **kwargs):
        calls["reserved"].append(
            {
                "worker": worker,
                "tasks": list(tasks),
                "reservations": list(reservations),
                "kwargs": dict(kwargs),
            }
        )
        init = kwargs.get("initializer")
        args = tuple(kwargs.get("initargs") or ())
        if init is not None:
            init(*args)
        return [worker(task) for task in tasks]

    def spy_pmap(worker, tasks, *args, **kwargs):
        calls["pmap"].append(
            {"worker": worker, "tasks": list(tasks), "args": args}
        )
        if worker is zphot._pair_worker:
            # serial in-process: the historical CPU pair path under test, with
            # no process-pool pickling of the synthetic decode closure.
            init = kwargs.get("initializer")
            initargs = tuple(kwargs.get("initargs") or ())
            if init is not None:
                init(*initargs)
            return [worker(task) for task in tasks]
        return real_pmap(worker, tasks, *args, **kwargs)

    monkeypatch.setattr(zphot.zpar, "pmap_reserved", fake_reserved)
    monkeypatch.setattr(zphot.zpar, "pmap", spy_pmap)
    return calls


def _pair_calls(calls, kind):
    return [c for c in calls[kind] if c["worker"] is zphot._pair_worker]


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


def _assert_same_science(a, b):
    assert a["reference_index"] == b["reference_index"]
    assert np.array_equal(a["coefficients"], b["coefficients"], equal_nan=True)
    assert np.array_equal(a["weights"], b["weights"], equal_nan=True)
    assert np.array_equal(a["norm_active"], b["norm_active"])
    assert np.array_equal(a["weight_active"], b["weight_active"])
    assert a["exclusions"] == b["exclusions"]


# ---------------------------------------------------------------------------
# 1. pure admission proof
# ---------------------------------------------------------------------------
def test_no_gain_plan_proves_a_fresh_conservative_owner_envelope():
    frames, canvas, config, _decode = _tiny_gauge_setup()
    ordered, model, bbox_map, identity, plan, pair_ids = _no_gain_plan(
        frames, canvas, config
    )
    budget = 10**12
    envelope = zphot._resolve_gpu_conservative_admission(
        plan,
        runtime_identity=identity,
        identity_match=True,
        trusted_budget_bytes=budget,
        model=model,
        ordered=ordered,
        canvas=canvas,
        workers=2,
        pair_ids=pair_ids,
        bbox_by_frame=bbox_map,
    )
    assert envelope["admitted"] is True, envelope
    assert envelope["reason"] is None
    assert envelope["workers"] == 2
    assert len(envelope["reservations"]) == len(pair_ids)
    assert all(int(v) > 0 for v in envelope["reservations"])
    # truthful costs: re-derived from the CURRENT model/bboxes, not the disabled
    # plan's empty/default reservation block
    assert plan["reservations"] == {}
    assert plan["reference_peak_bytes"] == 0
    assert envelope["reference_peak_bytes"] == int(
        zphot.gauge_reference_peak_bytes(model, canvas.width * canvas.height)
    )
    assert envelope["reference_resident_bytes"] == int(
        canvas.width * canvas.height
    ) * zphot._GAUGE_REFERENCE_RESIDENT_BYTES_PER_PX
    assert envelope["reservation_max_bytes"] == int(
        max(envelope["reservations"])
    )


def test_unsupported_model_is_refused():
    frames, canvas, config, _decode = _tiny_gauge_setup()
    ordered, model, bbox_map, identity, plan, pair_ids = _no_gain_plan(
        frames, canvas, config
    )
    zero = dict(model, zero_accounting=True)
    env = zphot._resolve_gpu_conservative_admission(
        plan,
        runtime_identity=identity,
        identity_match=True,
        trusted_budget_bytes=10**12,
        model=zero,
        ordered=ordered,
        canvas=canvas,
        workers=2,
        pair_ids=pair_ids,
        bbox_by_frame=bbox_map,
    )
    assert env["admitted"] is False
    assert env["reason"] == "model_unsupported"


def test_identity_mismatch_and_missing_geometry_are_refused():
    frames, canvas, config, _decode = _tiny_gauge_setup()
    ordered, model, bbox_map, identity, plan, pair_ids = _no_gain_plan(
        frames, canvas, config
    )
    env = zphot._resolve_gpu_conservative_admission(
        plan,
        runtime_identity=identity,
        identity_match=False,
        trusted_budget_bytes=10**12,
        model=model,
        ordered=ordered,
        canvas=canvas,
        workers=2,
        pair_ids=pair_ids,
        bbox_by_frame=bbox_map,
    )
    assert env["admitted"] is False
    assert env["reason"] == "plan_identity_mismatch"

    incomplete = dict(bbox_map)
    incomplete.pop(next(iter(incomplete)))
    env = zphot._resolve_gpu_conservative_admission(
        plan,
        runtime_identity=identity,
        identity_match=True,
        trusted_budget_bytes=10**12,
        model=model,
        ordered=ordered,
        canvas=canvas,
        workers=2,
        pair_ids=pair_ids,
        bbox_by_frame=incomplete,
    )
    assert env["admitted"] is False
    assert env["reason"] == "frame_geometry_incomplete"


def test_stale_budget_and_singleton_cap_are_refused():
    frames, canvas, config, _decode = _tiny_gauge_setup()
    ordered, model, bbox_map, identity, plan, pair_ids = _no_gain_plan(
        frames, canvas, config
    )
    env = zphot._resolve_gpu_conservative_admission(
        plan,
        runtime_identity=identity,
        identity_match=True,
        trusted_budget_bytes=10**12 + 1,
        model=model,
        ordered=ordered,
        canvas=canvas,
        workers=2,
        pair_ids=pair_ids,
        bbox_by_frame=bbox_map,
    )
    assert env["admitted"] is False
    assert env["reason"] == "plan_budget_mismatch"

    # a run whose own cap is BELOW the plan's conservative count is stale too
    env = zphot._resolve_gpu_conservative_admission(
        plan,
        runtime_identity=identity,
        identity_match=True,
        trusted_budget_bytes=10**12,
        model=model,
        ordered=ordered,
        canvas=canvas,
        workers=1,
        pair_ids=pair_ids,
        bbox_by_frame=bbox_map,
    )
    assert env["admitted"] is False
    assert env["reason"] == "conservative_cap_stale"

    # a plan that never admitted more than ONE pair cannot prove a pool
    ordered1, model1, bbox1, identity1, plan1 = _plan_inputs(
        frames, canvas, config, conservative=1, requested=1, budget=10**12
    )
    assert plan1["fallback_reason"] == "no_gain_vs_conservative"
    ref_key1 = str(ordered1[0].frame_id.logical_path)
    pair_ids1 = [
        str(f.frame_id.logical_path)
        for f in ordered1
        if str(f.frame_id.logical_path) != ref_key1
    ]
    env = zphot._resolve_gpu_conservative_admission(
        plan1,
        runtime_identity=identity1,
        identity_match=True,
        trusted_budget_bytes=10**12,
        model=model1,
        ordered=ordered1,
        canvas=canvas,
        workers=1,
        pair_ids=pair_ids1,
        bbox_by_frame=bbox1,
    )
    assert env["admitted"] is False
    assert env["reason"] == "conservative_cap_one"




# ---------------------------------------------------------------------------
# 3. F1/F3/F4 — plan_slots arithmetic, real activate wiring, reduced K
# ---------------------------------------------------------------------------
class _FakeQueue:
    def __init__(self, payload=None):
        self._payload = payload
        self.items = []

    def put(self, item):
        self.items.append(item)

    def get(self, timeout=None):
        if self._payload is not None:
            payload, self._payload = self._payload, None
            return payload
        raise RuntimeError("fake queue empty")

    def close(self):
        pass

    def join_thread(self):
        pass


class _FakeEvent:
    def set(self):
        pass

    def wait(self, timeout=None):
        return True


class _FakeProc:
    pid = 4242

    def __init__(self, *args, **kwargs):
        self.started = False

    def start(self):
        self.started = True

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False

    def terminate(self):
        pass


class _FakeSpawnCtx:
    """Minimal spawn-context double: the 3rd Queue is the ready payload."""

    def __init__(self, ready_payload):
        self._ready_payload = ready_payload
        self._queues = 0

    def Queue(self, *args, **kwargs):
        self._queues += 1
        return _FakeQueue(
            self._ready_payload if self._queues == 3 else None
        )

    def Event(self):
        return _FakeEvent()

    def Process(self, *args, **kwargs):
        return _FakeProc()


def _stub_owner_environment(monkeypatch, *, baseline_peak, uuid="GPU-FAKE"):
    payload = {
        "ok": True,
        "identity": {
            "device": "fake-device",
            "uuid": uuid,
            "pci_bus_id": "0000:01:00.0",
            "pid": 4242,
        },
    }
    ctx = _FakeSpawnCtx(payload)

    def fake_preflight(_ctx, timeout_s=0):
        return {
            "ok": True,
            "reason": None,
            "device": {
                "available": True,
                "uuid": uuid,
                "pci_bus_id": "0000:01:00.0",
                "current_device_after": 0,
                "vram_free_bytes": 8 * 1024**3,
            },
            "baseline_peak_bytes": int(baseline_peak),
            "baseline_counter": "fake",
        }

    monkeypatch.setattr(zgph, "_get_context", lambda: ctx)
    monkeypatch.setattr(zgph, "preflight_owner", fake_preflight)
    return ctx


def test_plan_slots_charges_coexisting_once_and_lowers_k():
    reservation = 1000
    reservations = [reservation, reservation, reservation]
    baseline, slot, staging, temp = 1000, 100, 50, 10
    coexisting = 100
    budget = 4500
    k_plain, shared_plain = zgph.plan_slots(
        baseline_bytes=baseline,
        slot_bytes=slot,
        staging_bytes=staging,
        owner_temp_bytes=temp,
        workers=3,
        budget_bytes=budget,
        reservations=reservations,
    )
    k_charge, shared_charge = zgph.plan_slots(
        baseline_bytes=baseline,
        slot_bytes=slot,
        staging_bytes=staging,
        owner_temp_bytes=temp,
        workers=3,
        budget_bytes=budget,
        reservations=reservations,
        coexisting_bytes=coexisting,
    )
    # without the resident charge K=3 (1460 + 3000 = 4460 <= 4500)
    assert (k_plain, shared_plain) == (3, 1460)
    # with it the SAME budget only admits K=2, and the charge appears ONCE
    assert (k_charge, shared_charge) == (2, 1410)
    assert shared_charge == baseline + 2 * (slot + staging) + temp + coexisting


def test_activate_wires_coexisting_into_shared_bytes_and_diagnostics(
    monkeypatch,
):
    shape = (32, 32, 32, 32, 3)
    req = zgph.plan_requirements([shape])
    baseline_peak = 1024 * 1024
    baseline = baseline_peak + zgph.OWNER_BASELINE_MARGIN_BYTES
    coexisting = 100_000
    reservations = [10_000, 10_000]
    plain_k, plain_shared = zgph.plan_slots(
        baseline_bytes=baseline,
        slot_bytes=req["slot_bytes"],
        staging_bytes=req["staging_bytes"],
        owner_temp_bytes=req["owner_temp_bytes"],
        workers=2,
        budget_bytes=10**9,
        reservations=reservations,
    )
    # choose a budget that fits K=2 WITHOUT the charge, and only K=1 WITH it
    budget = (
        plain_shared + sum(sorted(reservations, reverse=True)[:2])
    )
    charged_k, charged_shared = zgph.plan_slots(
        baseline_bytes=baseline,
        slot_bytes=req["slot_bytes"],
        staging_bytes=req["staging_bytes"],
        owner_temp_bytes=req["owner_temp_bytes"],
        workers=2,
        budget_bytes=budget,
        reservations=reservations,
        coexisting_bytes=coexisting,
    )
    assert plain_k == 2
    assert charged_k == 1
    _stub_owner_environment(monkeypatch, baseline_peak=baseline_peak)
    handle = zgph.activate(
        requested=True,
        eligible_device=True,
        expected_uuid="GPU-FAKE",
        expected_pci=None,
        task_shapes=[shape],
        workers=2,
        budget_bytes=budget,
        reservations=reservations,
        coexisting_bytes=coexisting,
    )
    try:
        assert handle.enabled is True, handle.reason
        assert handle.slots == charged_k == 1
        assert handle.workers == 1
        assert handle.shared_bytes == charged_shared
        diag = handle.diagnostics()
        assert diag["coexisting_bytes"] == coexisting
        assert diag["candidate_shared_bytes"] == 0
        assert diag["shared_bytes"] == charged_shared
    finally:
        handle.close()


def test_budget_refusal_publishes_the_honest_k1_candidate(monkeypatch):
    shape = (32, 32, 32, 32, 3)
    req = zgph.plan_requirements([shape])
    baseline_peak = 1024 * 1024
    baseline = baseline_peak + zgph.OWNER_BASELINE_MARGIN_BYTES
    coexisting = 100_000
    _stub_owner_environment(monkeypatch, baseline_peak=baseline_peak)
    handle = zgph.activate(
        requested=True,
        eligible_device=True,
        expected_uuid="GPU-FAKE",
        expected_pci=None,
        task_shapes=[shape],
        workers=2,
        budget_bytes=1,  # nothing fits
        reservations=[10_000],
        coexisting_bytes=coexisting,
    )
    try:
        assert handle.enabled is False
        assert handle.reason == "pairs_budget_insufficient"
        expected_k1 = (
            baseline
            + req["slot_bytes"]
            + req["staging_bytes"]
            + req["owner_temp_bytes"]
            + coexisting
        )
        assert handle.candidate_shared_bytes == expected_k1
        diag = handle.diagnostics()
        assert diag["candidate_shared_bytes"] == expected_k1
        # candidate is a SEPARATE field: the refused handle's shared_bytes stays 0
        assert diag["shared_bytes"] == 0
    finally:
        handle.close()


def test_reduced_k_admission_dispatches_with_one_slot(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    _ordered, _model, _bbox, _identity, plan, pair_ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    calls = _install_dispatch_spies(monkeypatch)
    activated = {}

    def reduced_activate(**kwargs):
        activated.update(kwargs)
        # the real plan_slots would return K=1 here; emulate its admission
        return _FakeHandle(enabled=True, workers=1, shared_bytes=777_777)

    monkeypatch.setattr(zgph, "activate", reduced_activate)
    diag: dict = {}
    gauge, _ids = zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "k1"),
        workers=2, counts_workers=1, diagnostics=diag,
        pairs_plan=plan,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )
    block = diag["gpu_photometry"]
    assert block["admitted"] is True
    assert block["planned_cap"] == 2
    assert block["admitted_workers"] == 1
    assert block["concurrency_reduced"] is True
    reserved = _pair_calls(calls, "reserved")
    assert len(reserved) == 1
    assert reserved[0]["kwargs"]["workers"] == 1
    assert reserved[0]["kwargs"]["shared_bytes"] == 777_777
    # the full truthful reservation set is still passed (dispatch, not science,
    # was reduced)
    assert len(reserved[0]["reservations"]) == len(activated["reservations"])
    assert _pair_calls(calls, "pmap") == []
    # a reduced-K admission must not be re-labelled as a wider CPU pool
    assert "_pairs_effective_workers" not in diag
    assert gauge is not None


def test_owner_refusal_restores_the_original_conservative_count(
    tmp_path, monkeypatch
):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    # conservative=3 but only TWO pair tasks exist: the historical CPU count is
    # 3 (min(workers=3, conservative=3)); the GPU cap is bounded by tasks (2).
    _ordered, _model, _bbox, _identity, plan, _ids = _no_gain_plan(
        frames, canvas, config, workers=3, budget=budget
    )
    calls = _install_dispatch_spies(monkeypatch)

    def refusing_activate(**_kwargs):
        return _FakeHandle(
            enabled=False, workers=2, reason="pairs_budget_insufficient"
        )

    monkeypatch.setattr(zgph, "activate", refusing_activate)
    diag: dict = {}
    zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "restore"),
        workers=3, counts_workers=1, diagnostics=diag,
        pairs_plan=plan,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )
    assert diag["gpu_photometry"]["attempted"] is True
    assert diag["gpu_photometry"]["admitted"] is False
    assert _pair_calls(calls, "reserved") == []
    pair_pmap = _pair_calls(calls, "pmap")
    assert len(pair_pmap) == 1
    assert pair_pmap[0]["args"][0] == 3  # original conservative count, not K


# ---------------------------------------------------------------------------
# 4. adaptive_gain stays byte-identical (F2 known debt is documented, not fixed)
# ---------------------------------------------------------------------------
def test_adaptive_gain_envelope_keeps_coexisting_zero():
    """The shipped adaptive path must not silently start charging 13 B/px."""
    import inspect

    src = inspect.getsource(zphot.compute_global_gauge)
    assert '"admission": "adaptive_gain"' in src
    # the adaptive envelope literal still carries coexisting_bytes = 0
    start = src.index('"admission": "adaptive_gain"')
    block = src[start:start + 900]
    assert '"coexisting_bytes": 0' in block


# ---------------------------------------------------------------------------
# 2. integration: admission + bounded dispatch (fake owner)
# ---------------------------------------------------------------------------
def test_disabled_no_gain_plan_admits_owner_and_bounded_dispatch(
    tmp_path, monkeypatch
):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    ordered, model, bbox_map, identity, plan, pair_ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    calls = _install_dispatch_spies(monkeypatch)
    activated = {}

    def fake_activate(**kwargs):
        activated.update(kwargs)
        return _FakeHandle(enabled=True, workers=2, shared_bytes=654321)

    monkeypatch.setattr(zgph, "activate", fake_activate)

    diag_plain: dict = {}
    plain, ids_plain = zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "plain"),
        workers=1, counts_workers=1, diagnostics=diag_plain,
    )
    # only the GPU run's dispatch is under assertion
    calls["reserved"].clear()
    calls["pmap"].clear()

    diag: dict = {}
    emitted = []
    gauge, ids = zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "gpu"),
        workers=2, counts_workers=1, diagnostics=diag,
        emit=lambda msg, lvl="INFO": emitted.append((str(msg), str(lvl))),
        pairs_plan=plan,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )

    # owner admission actually ran, with the FRESH truthful envelope
    assert activated["workers"] == 2
    assert activated["budget_bytes"] == budget
    assert len(activated["reservations"]) == len(pair_ids)
    assert activated["coexisting_bytes"] == int(
        canvas.width * canvas.height
    ) * zphot._GAUGE_REFERENCE_RESIDENT_BYTES_PER_PX

    block = diag["gpu_photometry"]
    assert block["requested"] is True
    assert block["attempted"] is True
    assert block["admitted"] is True
    assert block["enabled"] is True
    assert block["admission"] == "gpu_conservative_owner"
    assert block["planned_cap"] == 2
    assert block["admitted_workers"] == 2
    assert block["budget_bytes"] == budget

    # bounded dispatch, never the unbounded historical pair pmap
    reserved = _pair_calls(calls, "reserved")
    assert len(reserved) == 1, calls
    assert reserved[0]["reservations"] == list(activated["reservations"])
    assert reserved[0]["kwargs"]["shared_bytes"] == 654321
    assert reserved[0]["kwargs"]["decision_budget_bytes"] == budget
    assert reserved[0]["kwargs"]["workers"] == 2
    assert _pair_calls(calls, "pmap") == []
    assert not [m for m, lvl in emitted if lvl == "WARN"], emitted

    # the bounded dispatch keeps the exact same science
    assert ids == ids_plain
    _assert_same_science(_snapshot(plain), _snapshot(gauge))


def test_owner_refusal_after_admission_keeps_the_historical_cpu_path(
    tmp_path, monkeypatch
):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    _ordered, _model, _bbox, _identity, plan, _ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    calls = _install_dispatch_spies(monkeypatch)

    def refusing_activate(**_kwargs):
        return _FakeHandle(
            enabled=False, workers=2, reason="pairs_budget_insufficient"
        )

    monkeypatch.setattr(zgph, "activate", refusing_activate)
    diag: dict = {}
    zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "refused"),
        workers=2, counts_workers=1, diagnostics=diag,
        pairs_plan=plan,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )
    block = diag["gpu_photometry"]
    assert block["attempted"] is True
    assert block["admitted"] is False
    assert block["enabled"] is False
    assert block["reason"] == "pairs_budget_insufficient"
    assert _pair_calls(calls, "reserved") == []
    pair_pmap = _pair_calls(calls, "pmap")
    assert len(pair_pmap) == 1
    assert pair_pmap[0]["args"][0] == 2  # historical conservative count


def test_stale_plan_budget_never_attempts_the_owner(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    _ordered, _model, _bbox, _identity, plan, _ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    calls = _install_dispatch_spies(monkeypatch)

    def must_not_activate(**_kwargs):  # pragma: no cover - must never run
        raise AssertionError("owner admission must stay fail-closed")

    monkeypatch.setattr(zgph, "activate", must_not_activate)
    diag: dict = {}
    zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "stale"),
        workers=2, counts_workers=1, diagnostics=diag,
        pairs_plan=plan,
        pairs_budget_bytes=budget + 4096,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )
    block = diag["gpu_photometry"]
    assert block["attempted"] is False
    assert block["admitted"] is False
    assert block["reason"] == "gpu_conservative_refused:plan_budget_mismatch"
    assert _pair_calls(calls, "reserved") == []
    assert len(_pair_calls(calls, "pmap")) == 1


def test_mismatched_identity_never_attempts_the_owner(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    _ordered, _model, _bbox, _identity, plan, _ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    tampered = dict(plan)
    tampered["identity"] = dict(plan["identity"])
    tampered["identity"]["frame_count"] = int(
        tampered["identity"]["frame_count"]
    ) + 1
    calls = _install_dispatch_spies(monkeypatch)

    def must_not_activate(**_kwargs):  # pragma: no cover - must never run
        raise AssertionError("owner admission must stay fail-closed")

    monkeypatch.setattr(zgph, "activate", must_not_activate)
    diag: dict = {}
    zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "ident"),
        workers=2, counts_workers=1, diagnostics=diag,
        pairs_plan=tampered,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )
    block = diag["gpu_photometry"]
    assert block["attempted"] is False
    assert block["reason"] == "gpu_conservative_refused:plan_identity_mismatch"
    assert _pair_calls(calls, "reserved") == []
    assert len(_pair_calls(calls, "pmap")) == 1


def test_other_disabled_plan_reasons_stay_fail_closed(tmp_path, monkeypatch):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    _ordered, _model, _bbox, _identity, plan, _ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    other = dict(plan, fallback_reason="plan_disabled_by_policy")
    calls = _install_dispatch_spies(monkeypatch)
    diag: dict = {}
    zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "other"),
        workers=2, counts_workers=1, diagnostics=diag,
        pairs_plan=other,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": True,
            "eligible_device": True,
            "expected_uuid": "GPU-FAKE",
            "expected_pci": None,
        },
    )
    block = diag["gpu_photometry"]
    assert block["attempted"] is False
    assert block["reason"] == "pairs_plan_disabled"
    assert _pair_calls(calls, "reserved") == []
    assert len(_pair_calls(calls, "pmap")) == 1


def test_gpu_off_has_no_owner_side_effect_and_no_bounded_dispatch(
    tmp_path, monkeypatch
):
    frames, canvas, config, decode = _tiny_gauge_setup()
    budget = 10**12
    _ordered, _model, _bbox, _identity, plan, _ids = _no_gain_plan(
        frames, canvas, config, workers=2, budget=budget
    )
    calls = _install_dispatch_spies(monkeypatch)

    def must_not_activate(**_kwargs):  # pragma: no cover - must never run
        raise AssertionError("GPU OFF must not inspect or spawn the owner")

    monkeypatch.setattr(zgph, "activate", must_not_activate)
    diag: dict = {}
    zphot.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "off"),
        workers=2, counts_workers=1, diagnostics=diag,
        pairs_plan=plan,
        pairs_budget_bytes=budget,
        gpu_photometry={
            "requested": False,
            "eligible_device": False,
            "expected_uuid": None,
            "expected_pci": None,
        },
    )
    block = diag["gpu_photometry"]
    assert block["requested"] is False
    assert block["attempted"] is False
    assert block["admitted"] is False
    assert block["reason"] == "gpu_not_requested"
    assert _pair_calls(calls, "reserved") == []
    assert len(_pair_calls(calls, "pmap")) == 1
