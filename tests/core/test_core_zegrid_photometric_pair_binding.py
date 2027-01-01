"""ZM-550 PERF-ADAPTIVE-P9a — selected-plan/workload provenance binding.

Uses the REAL gauge_pairs_adaptive_plan (never canned plan dicts) and the
real selection arithmetic (_r55_coherent_worker_count, choose_workers,
_r55_margin_raw_ceiling, resolve_pair_ramp_limits). No environment mutation,
no activation.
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
from zemosaic.core.zegrid.photometric_provider import _CanvasSnapshot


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
    footprint = zphot.gauge_pair_reservation_bytes(
        model, source_px=4194304, bbox_px=4194304,
    )
    model["footprint_bytes"] = footprint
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
        canvas_id="canvas-p9a", wcs_header="CANVAS::WCS",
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
    plan_request = {"gauge_workers": requested, "budget": envelope_budget}
    bboxes = tuple(_bbox_for_area(areas[fid]) for fid in ids)
    return SimpleNamespace(
        bundle=bundle,
        plan_request=plan_request,
        descs=descs,
        canvas=canvas,
        active_scheduler=active,
        credit_applied=False,
        credit_open=False,
        effective_workers=bundle_workers,
        cpu_slots=os.cpu_count() or 1,
        ids=tuple(ids),
        bboxes=bboxes,
        areas=areas,
        plan=plan,
        coherent=coherent,
        cpu_cap=cpu_cap,
        worker_budget=worker_budget,
    )


def _large_machine(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)


def _call_helper(fx):
    return zm._pass1_pair_plan_binding(
        bundle=fx.bundle,
        plan_request=fx.plan_request,
        descs=fx.descs,
        canvas=fx.canvas,
        active_scheduler=fx.active_scheduler,
        credit_applied=fx.credit_applied,
        credit_open=fx.credit_open,
        effective_workers=fx.effective_workers,
        cpu_slots=fx.cpu_slots,
    )


def _verify(fx, result, *, frame_ids=None, bboxes=None, canvas=None,
            limit_inputs=None):
    limits, verify = result
    return verify(
        frame_ids=fx.ids if frame_ids is None else frame_ids,
        bboxes=fx.bboxes if bboxes is None else bboxes,
        canvas=(
            _CanvasSnapshot(fx.canvas.width, fx.canvas.height)
            if canvas is None else canvas
        ),
        limit_inputs=limits if limit_inputs is None else limit_inputs,
    )


def test_valid_auto_no_gain_ram_only_and_inactive(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=3, requested=None, active=True)
    assert fx.plan["enabled"] is False
    assert fx.plan["fallback_reason"] == "no_gain_vs_conservative"
    result = _call_helper(fx)
    assert result is not None
    limits_dict, verify = result
    limits = resolve_pair_ramp_limits(**limits_dict)
    assert limits.eligible is True
    assert limits.legacy_ram_only is True
    assert limits.legacy_workers == 4
    assert _verify(fx, result) is True

    fx_inactive = _fixture(n_frames=3, requested=None, active=False)
    result = _call_helper(fx_inactive)
    assert result is not None
    limits_dict, _ = result
    limits = resolve_pair_ramp_limits(**limits_dict)
    assert limits.eligible is True
    assert limits.legacy_ram_only is True
    assert limits.legacy_workers == 4
    assert _verify(fx_inactive, result) is True


def test_valid_enabled_plan_above_quotient(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    assert fx.plan["enabled"] is True
    assert fx.plan["workers"] == 7
    assert fx.plan["conservative_workers"] == 4
    result = _call_helper(fx)
    assert result is not None
    limits_dict, _ = result
    limits = resolve_pair_ramp_limits(**limits_dict)
    assert limits.eligible is True
    assert limits.reason == "enabled_plan_cap"
    assert limits.policy_limit == 7
    assert limits.legacy_workers == 7
    assert limits.legacy_ram_only is False
    assert _verify(fx, result) is True


def test_manual_pin_and_reduction(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=3, requested=4, active=True)
    assert fx.plan["enabled"] is False
    result = _call_helper(fx)
    assert result is not None
    limits = resolve_pair_ramp_limits(**result[0])
    assert limits.eligible is True
    assert limits.reason == "manual_pin"
    assert limits.user_limit == 4
    assert limits.legacy_ram_only is False
    assert limits.legacy_workers == 4
    assert _verify(fx, result) is True

    # Manual cap 4 cannot be bypassed by claiming effective 5.
    fx_bypass = _fixture(n_frames=3, requested=4, active=True)
    fx_bypass.effective_workers = 5
    assert _call_helper(fx_bypass) is None

    # Auto reduction of effective workers below the bundle count: eligible
    # but legacy_ram_only False (hard-bound historical count).
    fx_red = _fixture(n_frames=3, requested=None, active=True)
    fx_red.effective_workers = 3
    result = _call_helper(fx_red)
    assert result is not None
    limits = resolve_pair_ramp_limits(**result[0])
    assert limits.eligible is True
    assert limits.legacy_ram_only is False
    assert limits.reason == "mismatched_counts"
    assert limits.legacy_workers == 3
    assert _verify(fx_red, result) is True


def test_original_descriptor_order_vs_planner_sorted_order(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    result = _call_helper(fx)
    assert _verify(fx, result) is True
    # Provider order must match the trusted original descriptor order, not
    # the planner's internal sorted order.
    sorted_ids = tuple(sorted(fx.ids))
    assert sorted_ids != fx.ids
    sorted_bboxes = tuple(
        _bbox_for_area(fx.areas[fid]) for fid in sorted_ids
    )
    assert _verify(
        fx, result, frame_ids=sorted_ids, bboxes=sorted_bboxes,
    ) is False
    # Duplicate/missing ids are refused.
    dup = fx.ids[:-1] + (fx.ids[0],)
    assert _verify(fx, result, frame_ids=dup,
                   bboxes=fx.bboxes[:len(dup)]) is False


def test_consistent_forged_reservation_swap_rejected(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    assert fx.plan["enabled"] is True
    reservations = fx.plan["reservations"]
    values = list(reservations.values())
    max_key = max(reservations, key=reservations.get)
    min_key = min(reservations, key=reservations.get)
    assert reservations[max_key] != reservations[min_key]
    forged = copy.deepcopy(fx.plan)
    forged["reservations"][max_key] = reservations[min_key]
    forged["reservations"][min_key] = reservations[max_key]
    # Consistent summary/aggregate/peak (multiset unchanged) and identity.
    assert forged["reservation_min_bytes"] == fx.plan["reservation_min_bytes"]
    assert forged["reservation_max_bytes"] == fx.plan["reservation_max_bytes"]
    assert forged["all_reservations_aggregate_bytes"] == (
        fx.plan["all_reservations_aggregate_bytes"]
    )
    fx_forged = _fixture(n_frames=11, requested=None, active=True)
    fx_forged.bundle.gauge_pairs_plan = forged
    result = _call_helper(fx_forged)
    # P4 evidence alone accepts the internally consistent forged plan; the
    # binding recomputation must reject it.
    if result is not None:
        assert _verify(fx_forged, result) is False


def test_provided_bboxes_drive_recomputation_and_area_only_limit(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    result = _call_helper(fx)
    assert _verify(fx, result) is True
    # Different areas than the selected plan -> recomputation differs.
    changed_boxes = list(fx.bboxes)
    changed_boxes[1] = (0, 512, 0, 1024)  # area halved
    assert _verify(fx, result, bboxes=tuple(changed_boxes)) is False
    # Same areas at another in-canvas position: v1 identity binds areas only
    # (documented limitation), so this is still accepted by the helper.
    shifted_boxes = list(fx.bboxes)
    shifted_boxes[1] = (1024, 2048, 1024, 2048)  # same 1024x1024 area
    assert _verify(fx, result, bboxes=tuple(shifted_boxes)) is True
    # Invalid bboxes are refused.
    for bad in (
        [(0, 1024, 0, 1024)] * 10,
        [(0, 1024, 0, 1024)] * 12,
        [(0, 0, 0, 1024)] + list(fx.bboxes[1:]),
        [(0, 1024, 0, 1024 + 5000)] + list(fx.bboxes[1:]),
        [(False, 1024, 0, 1024)] + list(fx.bboxes[1:]),
    ):
        assert _verify(fx, result, bboxes=tuple(bad)) is False


def test_after_creation_mutations_detected(monkeypatch):
    _large_machine(monkeypatch)
    cases = []

    def add(name, mutate):
        cases.append((name, mutate))

    def mutate_model(fx):
        fx.bundle.gauge_memory_model["components"]["process_baseline_bytes"] += 1

    def mutate_plan(fx):
        key = next(iter(fx.bundle.gauge_pairs_plan["reservations"]))
        fx.bundle.gauge_pairs_plan["reservations"][key] += 1

    def mutate_request(fx):
        fx.plan_request["gauge_workers"] = 8

    def mutate_request_budget(fx):
        fx.plan_request["budget"] += 1

    def mutate_bundle_count(fx):
        fx.bundle.gauge_workers += 1

    def mutate_bundle_budget(fx):
        fx.bundle.worker_budget_bytes += 1

    def mutate_envelope(fx):
        fx.bundle.envelope.budget_bytes += 1

    def mutate_canvas_width(fx):
        fx.canvas.width = 4097

    def mutate_canvas_wcs(fx):
        fx.canvas.wcs_header = "CANVAS::FORGED"

    def mutate_frame_shape(fx):
        fx.descs[1].shape_hw = (2048, 1025)

    def mutate_frame_wcs(fx):
        fx.descs[1].wcs_header = "WCS::FORGED"

    def mutate_frame_id(fx):
        fx.descs[1].frame_id = zg.FrameId("forged")

    add("model", mutate_model)
    add("plan", mutate_plan)
    add("request", mutate_request)
    add("request_budget", mutate_request_budget)
    add("bundle_count", mutate_bundle_count)
    add("bundle_budget", mutate_bundle_budget)
    add("envelope", mutate_envelope)
    add("canvas_width", mutate_canvas_width)
    add("canvas_wcs", mutate_canvas_wcs)
    add("frame_shape", mutate_frame_shape)
    add("frame_wcs", mutate_frame_wcs)
    add("frame_id", mutate_frame_id)

    for name, mutate in cases:
        fx = _fixture(n_frames=11, requested=None, active=True)
        result = _call_helper(fx)
        assert result is not None, name
        assert _verify(fx, result) is True, name
        mutate(fx)
        assert _verify(fx, result) is False, name

    # Passed limit_inputs and passed canvas snapshot mutations.
    fx = _fixture(n_frames=11, requested=None, active=True)
    result = _call_helper(fx)
    mutated_limits = copy.deepcopy(result[0])
    mutated_limits["requested_workers"] = 95
    assert _verify(fx, result, limit_inputs=mutated_limits) is False
    mutated_limits2 = copy.deepcopy(result[0])
    mutated_limits2["gauge_pairs_plan"]["reservations"]["0"] += 1
    assert _verify(fx, result, limit_inputs=mutated_limits2) is False
    assert _verify(
        fx, result, canvas=_CanvasSnapshot(4096, 4095),
    ) is False


def test_expected_invalid_provenance_returns_none(monkeypatch):
    _large_machine(monkeypatch)
    base = _fixture(n_frames=3, requested=None, active=True)

    def check(modifier):
        fx = _fixture(n_frames=3, requested=None, active=True)
        modifier(fx)
        return _call_helper(fx) is None

    # Active/inactive plan contradictions.
    def active_plan_none(fx):
        fx.bundle.gauge_pairs_plan = None
        fx.plan_request["gauge_workers"] = None
        fx.active_scheduler = True

    check(lambda fx: setattr(fx, "active_scheduler", 1))
    check(lambda fx: setattr(fx, "credit_applied", True))
    check(lambda fx: setattr(fx, "credit_open", True))
    check(lambda fx: setattr(fx, "credit_applied", 1))
    check(active_plan_none)

    fx_inactive = _fixture(n_frames=3, requested=None, active=False)
    fx_inactive.bundle.gauge_pairs_plan = copy.deepcopy(base.plan)
    assert _call_helper(fx_inactive) is None

    fx_fallback = _fixture(n_frames=3, requested=None, active=True)
    fx_fallback.bundle.gauge_pairs_plan["fallback_reason"] = "invalid_budget"
    assert _call_helper(fx_fallback) is None

    # Plan request missing gauge_workers / invalid values.
    fx_missing = _fixture(n_frames=3, requested=None, active=True)
    del fx_missing.plan_request["gauge_workers"]
    assert _call_helper(fx_missing) is None
    for bad_requested in (0, -1, True, 1.5, "4"):
        fx = _fixture(n_frames=3, requested=4, active=True)
        fx.plan_request["gauge_workers"] = bad_requested
        assert _call_helper(fx) is None, bad_requested

    # Effective / CPU / count / budget / model / floor invalid.
    for bad_eff in (0, 1, True, -1, 99):
        fx = _fixture(n_frames=3, requested=None, active=True)
        fx.effective_workers = bad_eff
        assert _call_helper(fx) is None, bad_eff
    for bad_cpu in (0, True, "8", -1):
        fx = _fixture(n_frames=3, requested=None, active=True)
        fx.cpu_slots = bad_cpu
        assert _call_helper(fx) is None, bad_cpu

    fx_model = _fixture(n_frames=3, requested=None, active=True)
    fx_model.bundle.gauge_memory_model = None
    assert _call_helper(fx_model) is None
    fx_fp = _fixture(n_frames=3, requested=None, active=True)
    fx_fp.bundle.gauge_memory_model["footprint_bytes"] = 0
    assert _call_helper(fx_fp) is None
    fx_env = _fixture(n_frames=3, requested=None, active=True)
    fx_env.bundle.envelope.budget_bytes = 0
    assert _call_helper(fx_env) is None
    fx_wb = _fixture(n_frames=3, requested=None, active=True)
    fx_wb.bundle.worker_budget_bytes += 1
    assert _call_helper(fx_wb) is None
    fx_bw = _fixture(n_frames=3, requested=None, active=True)
    fx_bw.bundle.gauge_workers += 1
    assert _call_helper(fx_bw) is None
    fx_inact_count = _fixture(n_frames=3, requested=None, active=False)
    fx_inact_count.bundle.gauge_workers += 1
    assert _call_helper(fx_inact_count) is None

    fx_bad_descs = _fixture(n_frames=3, requested=None, active=True)
    fx_bad_descs.descs[1].shape_hw = (0, 10)
    assert _call_helper(fx_bad_descs) is None
    fx_dup = _fixture(n_frames=3, requested=None, active=True)
    fx_dup.descs[1].frame_id = zg.FrameId(fx_dup.descs[0].frame_id.logical_path)
    assert _call_helper(fx_dup) is None


def test_memoryerror_propagates(monkeypatch):
    _large_machine(monkeypatch)
    fx = _fixture(n_frames=3, requested=None, active=True)
    original = zm._r55_margin_raw_ceiling

    def boom(_budget):
        raise MemoryError("budget OOM")

    zm._r55_margin_raw_ceiling = boom
    try:
        with pytest.raises(MemoryError):
            _call_helper(fx)
    finally:
        zm._r55_margin_raw_ceiling = original

    # MemoryError raised by the recomputation propagates from verify_binding.
    fx2 = _fixture(n_frames=11, requested=None, active=True)
    result = _call_helper(fx2)
    assert result is not None
    original_plan = zphot.gauge_pairs_adaptive_plan

    def plan_oom(*_a, **_k):
        raise MemoryError("plan OOM")

    zphot.gauge_pairs_adaptive_plan = plan_oom
    try:
        with pytest.raises(MemoryError):
            _verify(fx2, result)
    finally:
        zphot.gauge_pairs_adaptive_plan = original_plan


def test_memoryerror_from_descriptor_metadata_propagates_both_paths(monkeypatch):
    _large_machine(monkeypatch)

    fx = _fixture(n_frames=3, requested=None, active=True)
    result = _call_helper(fx)
    assert result is not None
    assert _verify(fx, result) is True

    class _Oom:
        frame_id = fx.descs[0].frame_id

        @property
        def shape_hw(self):
            raise MemoryError("metadata OOM")

    broken = _fixture(n_frames=3, requested=None, active=True)
    broken.descs[0] = _Oom()
    with pytest.raises(MemoryError, match="metadata OOM"):
        _call_helper(broken)

    verify_fx = _fixture(n_frames=3, requested=None, active=True)
    verify_res = _call_helper(verify_fx)
    assert verify_res is not None
    verify_fx.descs[0] = _Oom()
    with pytest.raises(MemoryError, match="metadata OOM"):
        _verify(verify_fx, verify_res)

    # Normal missing metadata fields still fail closed (None/False), never raise.
    class _Missing:
        frame_id = fx.descs[0].frame_id

    missing = _fixture(n_frames=3, requested=None, active=True)
    missing.descs[0] = _Missing()
    assert _call_helper(missing) is None

    verify_missing = _fixture(n_frames=3, requested=None, active=True)
    res_missing = _call_helper(verify_missing)
    assert res_missing is not None
    verify_missing.descs[0] = _Missing()
    assert _verify(verify_missing, res_missing) is False


def test_active_mode_consistency_and_mutations(monkeypatch):
    _large_machine(monkeypatch)

    # Production-style request carrying 'active' matching active_scheduler.
    for active in (False, True):
        fx = _fixture(n_frames=3, requested=None, active=active)
        fx.plan_request["active"] = active
        result = _call_helper(fx)
        assert result is not None, active
        assert _verify(fx, result) is True

    # Contradictory mode at preparation, both directions and wrong types.
    for active in (False, True):
        fx = _fixture(n_frames=3, requested=None, active=active)
        fx.plan_request["active"] = not active
        assert _call_helper(fx) is None
    for bad in (1, 0, "true", None):
        fx = _fixture(n_frames=3, requested=None, active=True)
        fx.plan_request["active"] = bad
        assert _call_helper(fx) is None

    # After preparation: mode deletion, mutation, insertion and wrong type.
    for active in (False, True):
        fx = _fixture(n_frames=3, requested=None, active=active)
        fx.plan_request["active"] = active
        result = _call_helper(fx)
        assert _verify(fx, result) is True
        fx_mut = _fixture(n_frames=3, requested=None, active=active)
        fx_mut.plan_request["active"] = active
        res_mut = _call_helper(fx_mut)
        fx_mut.plan_request["active"] = not active
        assert _verify(fx_mut, res_mut) is False
        fx_del = _fixture(n_frames=3, requested=None, active=active)
        fx_del.plan_request["active"] = active
        res_del = _call_helper(fx_del)
        del fx_del.plan_request["active"]
        assert _verify(fx_del, res_del) is False
        fx_type = _fixture(n_frames=3, requested=None, active=active)
        fx_type.plan_request["active"] = active
        res_type = _call_helper(fx_type)
        fx_type.plan_request["active"] = 1
        assert _verify(fx_type, res_type) is False

    # Initially absent: insertion later is refused; absence throughout works.
    fx = _fixture(n_frames=3, requested=None, active=True)
    assert "active" not in fx.plan_request
    result = _call_helper(fx)
    assert result is not None
    assert _verify(fx, result) is True
    fx.plan_request["active"] = True
    assert _verify(fx, result) is False


def test_four_cpu_simulation_caps_workers_at_two(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    fx = _fixture(n_frames=3, requested=None, active=True, budget_q=4)
    assert zpar.choose_workers(None, None, None) == 2
    assert fx.cpu_cap == 2
    assert fx.coherent == 2
    assert fx.plan["enabled"] is False
    assert fx.plan["requested_workers"] == 2
    assert fx.bundle.gauge_workers == 2
    assert fx.effective_workers == 2
    result = _call_helper(fx)
    assert result is not None
    limits = resolve_pair_ramp_limits(**result[0])
    assert limits.eligible is True
    assert limits.cpu_limit == 2
    assert limits.legacy_workers == 2
    assert limits.policy_limit == 14
    assert _verify(fx, result) is True
    # No growth beyond the actual four-CPU selector limit of 2.
    fx_over = _fixture(n_frames=3, requested=None, active=True, budget_q=4)
    fx_over.effective_workers = 3
    assert _call_helper(fx_over) is None
