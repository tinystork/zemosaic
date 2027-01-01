"""ZM-550 PERF-ADAPTIVE-P9b — guarded private driver handoff P9a -> P8.

Exercises the real driver call boundary (_pass1_adaptive_pairs_kwargs +
_pass1_adaptive_pair_request), the real P9a binding helper, the real P8
_AdaptivePairRequest and the real P4 selector on synthetic fixtures. No
release gate activation, no native Windows, no real spawn/child processes, no
FITS/GPU work: probes are narrow monkeypatches around the private probe
functions. The qualification gate literal is only patched inside tests.
"""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import pytest

from zemosaic import zemosaic_zegrid_mode as zm
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric as zphot
from zemosaic.core.zegrid import parallel as zpar
from zemosaic.core.zegrid import resource_envelope as renv
from zemosaic.core.zegrid.photometric_pair_limits import (
    resolve_pair_ramp_limits,
)
from zemosaic.core.zegrid.photometric_provider import (
    _AdaptivePairRequest,
    _CanvasSnapshot,
)


def _model():
    model = dict(
        mode=zphot._GAUGE_MEMORY_MODE_R32C,
        bounded_pairs=True,
        tiled_reference=True,
        normalization="sky_mean",
        weighting="none",
        max_frame_px=4194304,
        components=dict(process_baseline_bytes=340 * 2 ** 20),
    )
    model["footprint_bytes"] = zphot.gauge_pair_reservation_bytes(
        model, source_px=4194304, bbox_px=4194304,
    )
    return model


def _envelope_for_raw(raw):
    den = renv.DEFAULT_MARGIN_DEN
    num = renv.DEFAULT_MARGIN_NUM
    budget = (raw * (den + num) + den - 1) // den
    while zm._r55_margin_raw_ceiling(budget) < raw:
        budget += 1
    while budget > 0 and zm._r55_margin_raw_ceiling(budget - 1) >= raw:
        budget -= 1
    assert zm._r55_margin_raw_ceiling(budget) == raw
    return budget


def _bbox_for_area(area):
    if area == 4194304:
        return (0, 2048, 0, 2048)
    if area == 1048576:
        return (0, 1024, 0, 1024)
    side = int(area ** 0.5)
    return (0, side, 0, side)


def _fixture(*, n_frames=11, requested=None, active=True, budget_q=4):
    model = _model()
    footprint = model["footprint_bytes"]
    worker_budget = budget_q * footprint
    envelope_budget = _envelope_for_raw(worker_budget)
    ids = [str(i) for i in range(n_frames)]
    areas = {
        fid: (4194304 if index == 0 else 1048576)
        for index, fid in enumerate(ids)
    }
    descs = [
        SimpleNamespace(
            frame_id=zg.FrameId(fid),
            shape_hw=(2048, 2048),
            wcs_header=f"WCS::{fid}",
        )
        for fid in ids
    ]
    canvas = SimpleNamespace(
        canvas_id="canvas-p9b", wcs_header="CANVAS::WCS",
        width=4096, height=4096, resolution_deg=1.0,
    )
    coherent = int(
        zm._r55_coherent_worker_count(requested, worker_budget, footprint)
    )
    cpu_cap = int(zpar.choose_workers(requested, None, None))
    plan = None
    if active:
        plan = zphot.gauge_pairs_adaptive_plan(
            model, descs, canvas,
            requested_workers=cpu_cap,
            decision_budget_bytes=worker_budget,
            conservative_workers=coherent,
            bbox_by_frame=areas,
        )
    bundle_workers = coherent
    if active and isinstance(plan, dict) and plan.get("enabled") is True:
        bundle_workers = max(bundle_workers, int(plan["workers"]))
    bundle = SimpleNamespace(
        gauge_memory_model=copy.deepcopy(model),
        gauge_workers=bundle_workers,
        gauge_pairs_plan=copy.deepcopy(plan) if active else None,
        worker_budget_bytes=int(worker_budget),
        envelope=SimpleNamespace(budget_bytes=envelope_budget),
    )
    plan_request = {
        "gauge_workers": requested,
        "budget": envelope_budget,
        "active": (active is True),
    }
    bboxes = tuple(_bbox_for_area(areas[fid]) for fid in ids)
    return SimpleNamespace(
        bundle=bundle,
        plan_request=plan_request,
        descs=descs,
        canvas=canvas,
        active_scheduler=active,
        effective_workers=bundle_workers,
        cpu_slots=16,
        ids=tuple(ids),
        bboxes=bboxes,
        areas=areas,
        plan=plan,
        coherent=coherent,
        cpu_cap=cpu_cap,
        worker_budget=worker_budget,
        envelope_budget=envelope_budget,
    )


@pytest.fixture
def adaptive_env(monkeypatch):
    monkeypatch.setattr(zm, "_PASS1_ADAPTIVE_PAIRS_QUALIFIED", True)
    monkeypatch.setattr(zm, "_pass1_adaptive_pairs_platform_ok", lambda: True)
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_daemon_parent", lambda: False,
    )
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_no_child_pools", lambda: True,
    )
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())
    yield
    assert zm._PASS1_ADAPTIVE_PAIRS_QUALIFIED is True


def _pair_request(workers, slots):
    return SimpleNamespace(requested_workers=workers, cpu_slots=slots)


def _args(fx, *, requested_workers=None, cpu_slots=None, emit=None,
          projection_reuse=object(), strategy="global_graph",
          cache_bytes=0, scheduler_mode="active", credit_applied=False,
          credit_open_event=None, plan_request=None, gauge_bundle=None,
          descs=None, canvas=None, pair_request=None):
    workers = (
        fx.effective_workers if requested_workers is None
        else requested_workers
    )
    slots = fx.cpu_slots if cpu_slots is None else cpu_slots
    return dict(
        strategy=strategy,
        cache_bytes=cache_bytes,
        projection_reuse=projection_reuse,
        pair_request=(
            _pair_request(workers, slots)
            if pair_request is None else pair_request
        ),
        gauge_bundle=fx.bundle if gauge_bundle is None else gauge_bundle,
        plan_request=(
            fx.plan_request if plan_request is None else plan_request
        ),
        descs=fx.descs if descs is None else descs,
        canvas=fx.canvas if canvas is None else canvas,
        scheduler_mode=scheduler_mode,
        credit_applied=credit_applied,
        credit_open_event=credit_open_event,
        requested_workers=workers,
        cpu_slots=slots,
        emit_summary=(emit if emit is not None else (lambda line: None)),
    )


def _drive(fx, **overrides):
    kwargs = _args(fx, **overrides)
    return zm._pass1_adaptive_pair_request(**kwargs)


def _drive_kwargs(fx, **overrides):
    kwargs = _args(fx, **overrides)
    return zm._pass1_adaptive_pairs_kwargs(**kwargs)


def _verify(fx, req, *, frame_ids=None, bboxes=None, canvas=None,
            limit_inputs=None):
    li = req.limit_inputs if limit_inputs is None else limit_inputs
    return req.verify_binding(
        frame_ids=fx.ids if frame_ids is None else frame_ids,
        bboxes=fx.bboxes if bboxes is None else bboxes,
        canvas=(
            _CanvasSnapshot(fx.canvas.width, fx.canvas.height)
            if canvas is None else canvas
        ),
        limit_inputs=li,
    )


def test_default_gate_off_no_probes_no_kwarg(monkeypatch):
    assert zm._PASS1_ADAPTIVE_PAIRS_QUALIFIED is False

    def _forbidden(*args, **kwargs):
        raise AssertionError("FORBIDDEN_PROBE_UNDER_DEFAULT_GATE")

    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_platform_ok", _forbidden,
    )
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_daemon_parent", _forbidden,
    )
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_no_child_pools", _forbidden,
    )
    monkeypatch.setattr(zm, "_pass1_accessible_cpu_slots", _forbidden)
    monkeypatch.setattr(zm, "_pass1_pair_plan_binding", _forbidden)
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())
    fx = _fixture(n_frames=3, requested=None, active=True)

    assert _drive(fx) is None
    assert _drive_kwargs(fx) == {}
    assert "_adaptive_pairs" not in _drive_kwargs(fx)
    # A truthy non-literal-True value is refused as well.
    monkeypatch.setattr(zm, "_PASS1_ADAPTIVE_PAIRS_QUALIFIED", 1)
    assert _drive_kwargs(fx) == {}


def test_driver_handoff_both_strategies_real_binding_and_p8(adaptive_env):
    for strategy in ("global_graph", "hybrid_two_pass"):
        fx = _fixture(n_frames=11, requested=None, active=True)
        assert fx.plan["enabled"] is True
        kwargs = _drive_kwargs(fx, strategy=strategy)
        assert list(kwargs) == ["_adaptive_pairs"]
        req = kwargs["_adaptive_pairs"]
        assert type(req) is _AdaptivePairRequest
        li = req.limit_inputs
        # Original Auto request (None), actual effective selector workers (7),
        # real accessible CPU slots (16): no synthetic elevation.
        assert li["requested_workers"] is None
        assert li["effective_workers"] == 7
        assert li["bundle_workers"] == 7
        assert li["accessible_cpu_slots"] == 16
        assert li["active_scheduler"] is True
        assert li["credit_applied"] is False
        assert li["credit_open"] is False
        limits = resolve_pair_ramp_limits(**li)
        assert limits.eligible is True
        assert limits.reason == "enabled_plan_cap"
        assert limits.policy_limit == 7
        assert limits.legacy_workers == 7
        assert _verify(fx, req) is True
        # limit_inputs property returns detached copies; mutations do not
        # affect the authoritative snapshot.
        li["effective_workers"] = 99
        assert req.limit_inputs["effective_workers"] == 7


def test_driver_handoff_reduced_workers_original_vs_effective(adaptive_env):
    fx = _fixture(n_frames=3, requested=8, active=True, budget_q=4)
    assert fx.coherent == 4
    assert fx.bundle.gauge_workers == 4
    assert fx.plan["enabled"] is False
    req = _drive(fx, requested_workers=3)
    assert type(req) is _AdaptivePairRequest
    li = req.limit_inputs
    # ORIGINAL request kept (8); actual reduced workers (3); real slots (16).
    assert li["requested_workers"] == 8
    assert li["effective_workers"] == 3
    assert li["bundle_workers"] == 4
    assert li["accessible_cpu_slots"] == 16
    limits = resolve_pair_ramp_limits(**li)
    assert limits.eligible is True
    assert limits.reason == "manual_pin"
    assert limits.user_limit == 8
    assert limits.legacy_workers == 3
    assert _verify(fx, req) is True

    # No synthetic elevation above the selected bundle workers.
    fx_over = _fixture(n_frames=3, requested=8, active=True, budget_q=4)
    assert _drive(fx_over, requested_workers=5) is None
    assert _drive_kwargs(fx_over, requested_workers=5) == {}


def test_driver_handoff_manual_limits(adaptive_env):
    fx = _fixture(n_frames=3, requested=4, active=True)
    req = _drive(fx, requested_workers=2)
    assert type(req) is _AdaptivePairRequest
    li = req.limit_inputs
    assert li["requested_workers"] == 4
    assert li["effective_workers"] == 2
    assert li["accessible_cpu_slots"] == 16
    limits = resolve_pair_ramp_limits(**li)
    assert limits.eligible is True
    assert limits.reason == "manual_pin"
    assert limits.user_limit == 4
    assert limits.legacy_workers == 2
    assert _verify(fx, req) is True


def test_fail_closed_platform_daemon_reuse_credit_and_provenance(
    adaptive_env, monkeypatch,
):
    fx = _fixture(n_frames=3, requested=4, active=True)
    assert _drive(fx, requested_workers=2) is not None

    # Platform / daemon / residual child pools.
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_platform_ok", lambda: False,
    )
    assert _drive(fx, requested_workers=2) is None
    monkeypatch.setattr(zm, "_pass1_adaptive_pairs_platform_ok", lambda: True)
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_daemon_parent", lambda: True,
    )
    assert _drive(fx, requested_workers=2) is None
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_daemon_parent", lambda: False,
    )
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_no_child_pools", lambda: False,
    )
    assert _drive(fx, requested_workers=2) is None
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_no_child_pools", lambda: True,
    )

    # Disabled/absent projection reuse, legacy strategy, nonzero cache.
    assert _drive(fx, requested_workers=2, projection_reuse=None) is None
    assert _drive(fx, requested_workers=2, strategy="legacy") is None
    assert _drive(fx, requested_workers=2, cache_bytes=1) is None
    assert _drive(fx, requested_workers=2, scheduler_mode="observe") is None

    # Credit applied or opened: refused (no credit in this lot).
    assert _drive(fx, requested_workers=2, credit_applied=True) is None
    assert _drive(
        fx, requested_workers=2, credit_open_event={"credit_bytes": 1},
    ) is None

    # Wrong/invalid affinity: snapshot slots do not match live probe.
    assert _drive(fx, requested_workers=2, cpu_slots=15) is None
    # Pair request must agree with the driver-provided worker/slots.
    assert _drive(
        fx, requested_workers=2,
        pair_request=_pair_request(3, 16),
    ) is None
    assert _drive(
        fx, requested_workers=2,
        pair_request=_pair_request(2, 15),
    ) is None
    assert _drive(fx, requested_workers=1) is None

    # Wrong provenance: mode contradiction / mutated plan request / bundle.
    bad_req = _fixture(n_frames=3, requested=4, active=True)
    bad_req.plan_request["active"] = False
    assert _drive(bad_req, requested_workers=2) is None
    bad_req = _fixture(n_frames=3, requested=4, active=True)
    bad_req.plan_request["gauge_workers"] = 3
    assert _drive(bad_req, requested_workers=2) is None
    bad_bundle = _fixture(n_frames=3, requested=4, active=True)
    bad_bundle.bundle.gauge_workers = 9
    assert _drive(bad_bundle, requested_workers=2) is None


def test_after_prefill_child_pools_and_reduced_affinity_refused(
    adaptive_env, monkeypatch,
):
    fx = _fixture(n_frames=3, requested=4, active=True)
    req = _drive(fx, requested_workers=2)
    assert _verify(fx, req) is True

    # Residual child pool present at P8 verification (after prefill): refuse.
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_no_child_pools", lambda: False,
    )
    assert _verify(fx, req) is False
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_no_child_pools", lambda: True,
    )
    assert _verify(fx, req) is True

    # CPU affinity reduced/stale before adaptive entry: refuse both ways.
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 8)
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)
    assert _verify(fx, req) is True
    monkeypatch.setattr(
        zm.psutil, "Process",
        lambda: SimpleNamespace(cpu_affinity=lambda: [0, 1, 2, 3]),
    )
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())
    assert _verify(fx, req) is True

    # Platform / daemon flips after construction.
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_platform_ok", lambda: False,
    )
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm, "_pass1_adaptive_pairs_platform_ok", lambda: True)
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_daemon_parent", lambda: True,
    )
    assert _verify(fx, req) is False
    monkeypatch.setattr(
        zm, "_pass1_adaptive_pairs_daemon_parent", lambda: False,
    )
    assert _verify(fx, req) is True

    # Wrong provenance supplied by P8 cache callbacks.
    assert _verify(fx, req, frame_ids=fx.ids[:-1]) is False
    assert _verify(fx, req, bboxes=fx.bboxes[:-1]) is False
    assert _verify(fx, req, canvas=_CanvasSnapshot(4000, 4096)) is False
    bad_limits = dict(req.limit_inputs)
    bad_limits["effective_workers"] = 4
    assert _verify(fx, req, limit_inputs=bad_limits) is False
    bad_ids = list(fx.ids)
    bad_ids[0] = bad_ids[1]
    assert _verify(fx, req, frame_ids=tuple(bad_ids)) is False

    # Mutating the original plan request after construction.
    fx.plan_request["gauge_workers"] = 5
    assert _verify(fx, req) is False


def test_epoch_telemetry_bounded_and_callback_contracts(adaptive_env):
    fx = _fixture(n_frames=3, requested=4, active=True)
    lines = []
    req = _drive(fx, requested_workers=2, emit=lines.append)
    assert type(req) is _AdaptivePairRequest

    decision = SimpleNamespace(
        state=SimpleNamespace(workers=6),
        reason="trial_grow",
        ceiling=14,
        plan_slots=8,
        live_slots=10,
        commit_slots=6,
        extra_attribute=object(),
    )
    result = req.on_epoch(start_ordinal=3, count=40, decision=decision)
    assert result is None
    assert len(lines) == 1
    line = lines[0]
    assert len(line) <= 320
    assert "ordinal=3" in line
    assert "count=40" in line
    assert "workers=6" in line
    assert "reason=trial_grow" in line
    assert "ceiling=14" in line
    assert "plan_slots=8" in line
    assert "live_slots=10" in line
    assert "commit_slots=6" in line
    assert "/" not in line and "\\" not in line
    assert "extra_attribute" not in line

    # Missing caps simply omitted; invalid decision emits nothing.
    decision2 = SimpleNamespace(
        state=SimpleNamespace(workers=2), reason="trial_stop",
    )
    req.on_epoch(start_ordinal=0, count=16, decision=decision2)
    assert len(lines) == 2
    assert "ceiling=" not in lines[1]
    assert "reason=trial_stop" in lines[1]
    req.on_epoch(start_ordinal=0, count=16, decision=SimpleNamespace())
    req.on_epoch(
        start_ordinal=True, count=16,
        decision=SimpleNamespace(state=SimpleNamespace(workers=2),
                                 reason="ok"),
    )
    assert len(lines) == 2

    # MemoryError propagates; other callback errors are not authority.
    class _OomDecision:
        @property
        def state(self):
            raise MemoryError("epoch telemetry OOM")

    with pytest.raises(MemoryError, match="epoch telemetry OOM"):
        req.on_epoch(start_ordinal=0, count=16, decision=_OomDecision())

    class _ControlDecision:
        @property
        def state(self):
            raise KeyboardInterrupt("control flow")

    with pytest.raises(KeyboardInterrupt):
        req.on_epoch(start_ordinal=0, count=16, decision=_ControlDecision())

    def _emit_boom(line):
        raise RuntimeError("diagnostic sink failed")

    req_boom = _drive(fx, requested_workers=2, emit=_emit_boom)
    assert req_boom.on_epoch(
        start_ordinal=0, count=16, decision=decision2,
    ) is None


def test_memoryerror_propagates_from_binding_and_verify(adaptive_env):
    fx = _fixture(n_frames=3, requested=4, active=True)
    req = _drive(fx, requested_workers=2)
    assert _verify(fx, req) is True

    class _Oom:
        frame_id = fx.descs[0].frame_id

        @property
        def shape_hw(self):
            raise MemoryError("driver metadata OOM")

    broken = _fixture(n_frames=3, requested=4, active=True)
    broken.descs[0] = _Oom()
    with pytest.raises(MemoryError, match="driver metadata OOM"):
        _drive(broken, requested_workers=2)
    with pytest.raises(MemoryError, match="driver metadata OOM"):
        _drive_kwargs(broken, requested_workers=2)

    verify_fx = _fixture(n_frames=3, requested=4, active=True)
    verify_req = _drive(verify_fx, requested_workers=2)
    verify_fx.descs[0] = _Oom()
    with pytest.raises(MemoryError, match="driver metadata OOM"):
        _verify(verify_fx, verify_req)


def test_no_retry_and_control_flow_propagates(adaptive_env, monkeypatch):
    fx = _fixture(n_frames=3, requested=4, active=True)
    calls = {"n": 0}
    original = zm._pass1_pair_plan_binding

    def _flaky(**kwargs):
        calls["n"] += 1
        raise RuntimeError("binding exploded")

    monkeypatch.setattr(zm, "_pass1_pair_plan_binding", _flaky)
    assert _drive_kwargs(fx, requested_workers=2) == {}
    assert calls["n"] == 1  # one attempt, no retry

    def _control(**kwargs):
        calls["n"] += 1
        raise KeyboardInterrupt("driver control flow")

    monkeypatch.setattr(zm, "_pass1_pair_plan_binding", _control)
    with pytest.raises(KeyboardInterrupt):
        _drive_kwargs(fx, requested_workers=2)
    assert calls["n"] == 2

    monkeypatch.setattr(zm, "_pass1_pair_plan_binding", original)
    assert _drive_kwargs(fx, requested_workers=2) != {}


# ---------------------------------------------------------------------------
# r24 regressions: strict mp guard replies and opt-in OOM propagation
# ---------------------------------------------------------------------------

@pytest.fixture
def adaptive_env_real_guards(monkeypatch):
    """Gate/platform/CPU patched; the REAL mp guards are exercised."""
    monkeypatch.setattr(zm, "_PASS1_ADAPTIVE_PAIRS_QUALIFIED", True)
    monkeypatch.setattr(zm, "_pass1_adaptive_pairs_platform_ok", lambda: True)
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())
    monkeypatch.setattr(
        zm.mp, "current_process", lambda: SimpleNamespace(daemon=False),
    )
    monkeypatch.setattr(zm.mp, "active_children", lambda: [])
    yield


def test_mp_guard_replies_must_be_literal_false_and_empty_list(
    adaptive_env_real_guards, monkeypatch,
):
    fx = _fixture(n_frames=3, requested=4, active=True)
    req = _drive(fx, requested_workers=2)
    assert req is not None
    assert _verify(fx, req) is True

    # Healthy replies: literal False daemon and genuine empty list.
    assert zm._pass1_adaptive_pairs_daemon_parent() is False
    assert zm._pass1_adaptive_pairs_no_child_pools() is True
    assert _drive(fx, requested_workers=2) is not None
    assert _verify(fx, req) is True

    # Invalid daemon replies (None/0/other falsy/non-bool) are refused at
    # creation AND at post-prefill re-verification.
    for bad_daemon in (None, 0, "", "False", [], {}, 1, object()):
        monkeypatch.setattr(
            zm.mp, "current_process",
            lambda value=bad_daemon: SimpleNamespace(daemon=value),
        )
        assert zm._pass1_adaptive_pairs_daemon_parent() is True
        assert _drive(fx, requested_workers=2) is None
        assert _drive_kwargs(fx, requested_workers=2) == {}
        assert _verify(fx, req) is False

    monkeypatch.setattr(
        zm.mp, "current_process", lambda: SimpleNamespace(daemon=False),
    )
    assert _verify(fx, req) is True

    # Invalid active_children replies are refused at creation and verify.
    class _LenZero:
        def __len__(self):
            return 0

    for bad_children in ({}, "", (), set(), None, 0, _LenZero()):
        monkeypatch.setattr(
            zm.mp, "active_children", lambda value=bad_children: value,
        )
        assert zm._pass1_adaptive_pairs_no_child_pools() is False
        assert _drive(fx, requested_workers=2) is None
        assert _drive_kwargs(fx, requested_workers=2) == {}
        assert _verify(fx, req) is False

    # A live child list is still refused both ways; healthy list accepted.
    monkeypatch.setattr(zm.mp, "active_children", lambda: [object()])
    assert zm._pass1_adaptive_pairs_no_child_pools() is False
    assert _drive(fx, requested_workers=2) is None
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.mp, "active_children", lambda: [])
    assert _verify(fx, req) is True

    # MemoryError and control flow from the actual mp calls propagate.
    def _oom_process():
        raise MemoryError("current_process OOM")

    monkeypatch.setattr(zm.mp, "current_process", _oom_process)
    with pytest.raises(MemoryError, match="current_process OOM"):
        _drive(fx, requested_workers=2)
    with pytest.raises(MemoryError, match="current_process OOM"):
        _verify(fx, req)
    monkeypatch.setattr(
        zm.mp, "current_process", lambda: SimpleNamespace(daemon=False),
    )

    def _oom_children():
        raise MemoryError("active_children OOM")

    monkeypatch.setattr(zm.mp, "active_children", _oom_children)
    with pytest.raises(MemoryError, match="active_children OOM"):
        _drive(fx, requested_workers=2)
    with pytest.raises(MemoryError, match="active_children OOM"):
        _verify(fx, req)

    def _interrupt_children():
        raise KeyboardInterrupt("children control flow")

    monkeypatch.setattr(zm.mp, "active_children", _interrupt_children)
    with pytest.raises(KeyboardInterrupt):
        _drive(fx, requested_workers=2)
    with pytest.raises(KeyboardInterrupt):
        _verify(fx, req)
    monkeypatch.setattr(zm.mp, "active_children", lambda: [])
    assert _verify(fx, req) is True


def test_affinity_probe_oom_opt_in_propagation_and_legacy_default(
    adaptive_env_real_guards, monkeypatch,
):
    fx = _fixture(n_frames=3, requested=4, active=True)

    # Legacy/default zero-argument callers: ordinary result unchanged (16).
    assert zm._pass1_accessible_cpu_slots() == 16

    # Legacy/default keeps swallowing OOM to the safe single slot.
    def _cpu_oom():
        raise MemoryError("cpu_count OOM")

    def _process_oom():
        raise MemoryError("psutil Process OOM")

    class _AffinityOom:
        def cpu_affinity(self):
            raise MemoryError("cpu_affinity OOM")

    monkeypatch.setattr(zm.os, "cpu_count", _cpu_oom)
    assert zm._pass1_accessible_cpu_slots() == 1
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)

    monkeypatch.setattr(zm.psutil, "Process", _process_oom)
    assert zm._pass1_accessible_cpu_slots() == 1
    monkeypatch.setattr(zm.psutil, "Process", lambda: _AffinityOom())
    assert zm._pass1_accessible_cpu_slots() == 1
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())
    assert zm._pass1_accessible_cpu_slots() == 16

    # P9b creation propagates MemoryError from each actual probe.
    monkeypatch.setattr(zm.os, "cpu_count", _cpu_oom)
    with pytest.raises(MemoryError, match="cpu_count OOM"):
        _drive(fx, requested_workers=2)
    with pytest.raises(MemoryError, match="cpu_count OOM"):
        _drive_kwargs(fx, requested_workers=2)
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)

    monkeypatch.setattr(zm.psutil, "Process", _process_oom)
    with pytest.raises(MemoryError, match="psutil Process OOM"):
        _drive(fx, requested_workers=2)
    with pytest.raises(MemoryError, match="psutil Process OOM"):
        _drive_kwargs(fx, requested_workers=2)
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())

    req = _drive(fx, requested_workers=2)
    assert req is not None
    assert _verify(fx, req) is True

    # P9b post-prefill verification propagates MemoryError from each probe.
    monkeypatch.setattr(zm.os, "cpu_count", _cpu_oom)
    with pytest.raises(MemoryError, match="cpu_count OOM"):
        _verify(fx, req)
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)

    monkeypatch.setattr(zm.psutil, "Process", _process_oom)
    with pytest.raises(MemoryError, match="psutil Process OOM"):
        _verify(fx, req)
    monkeypatch.setattr(zm.psutil, "Process", lambda: _AffinityOom())
    with pytest.raises(MemoryError, match="cpu_affinity OOM"):
        _verify(fx, req)
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())

    monkeypatch.setattr(zm.psutil, "Process", lambda: _AffinityOom())
    with pytest.raises(MemoryError, match="cpu_affinity OOM"):
        _drive(fx, requested_workers=2)
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())
    assert _verify(fx, req) is True

    # Ordinary probe errors stay fail-closed (no MemoryError propagation).
    def _cpu_error():
        raise OSError("cpu_count failure")

    def _process_error():
        raise OSError("psutil Process failure")

    class _AffinityError:
        def cpu_affinity(self):
            raise OSError("cpu_affinity failure")

    monkeypatch.setattr(zm.os, "cpu_count", _cpu_error)
    assert zm._pass1_accessible_cpu_slots() == 1
    assert _drive(fx, requested_workers=2) is None
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)
    assert _verify(fx, req) is True

    monkeypatch.setattr(zm.psutil, "Process", _process_error)
    assert zm._pass1_accessible_cpu_slots() == 1
    assert _drive(fx, requested_workers=2) is None
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())

    monkeypatch.setattr(zm.psutil, "Process", lambda: _AffinityError())
    assert zm._pass1_accessible_cpu_slots() == 1
    assert _drive(fx, requested_workers=2) is None
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.psutil, "Process", lambda: SimpleNamespace())

    monkeypatch.setattr(zm.os, "cpu_count", lambda: None)
    assert zm._pass1_accessible_cpu_slots() == 1
    assert _drive(fx, requested_workers=2) is None
    assert _verify(fx, req) is False
    monkeypatch.setattr(zm.os, "cpu_count", lambda: 16)
    assert _verify(fx, req) is True

    # The opt-in is keyword-only (legacy positional callers unaffected).
    with pytest.raises(TypeError):
        zm._pass1_accessible_cpu_slots(True)
