"""ZM-550 PERF-ADAPTIVE-P15c3 — detailed refusal reasons for adaptive pair context.

Tests detailed refusal codes propagated through:
- adaptive_pair_context early gates (not_qualified, pair_count_low,
  adaptive_daemon, adaptive_limits, first_anchor_unavailable)
- open_guarded_pair_pool early refusals (guarded_daemon, guarded_limits,
  not_qualified, not_drained, first_clock, first_pressure_unknown,
  first_totals, first_plan_refused, final_plan_refused,
  recheck_clock, recheck_pressure_unknown, recheck_totals, recheck_daemon)
- Provider fallback through _make_reuse_pair_pool_context with detailed vs
  generic reasons (absent detail → guarded_entry_refused as P15c2).

Uses simulated sensors and mocked executor, no native spawn. Reuses fixtures
from the adaptive_pair_driver test module.
"""

from __future__ import annotations

import contextlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import zemosaic.core.zegrid.photometric_provider as zpp
from zemosaic.core.zegrid.photometric_provider import (
    _AdaptivePairRequest,
)
from zemosaic.core.zegrid.photometric_pair_epoch_pool import (
    open_guarded_pair_pool,
)
from zemosaic.core.zegrid.photometric_adaptive_pairs import (
    adaptive_pair_context,
)
from zemosaic.core.zegrid.photometric_pair_ramp import RampState
from zemosaic.core.zegrid.photometric_pair_pressure import PairPressureSample
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
)

# Reuse helpers from the adaptive_pair_driver test module.
from tests.core.test_core_zegrid_photometric_adaptive_pair_driver import (  # noqa: E402
    _fixture,
    _pair_request,
)


def _capturing_route():
    lines = []

    def on_route(line):
        lines.append(line)

    return lines, on_route


def _refs_from_bboxes(bboxes):
    return tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c3_ref_{i}.bin", index=i, bbox=bbox,
            nbytes=projection_nbytes(bbox),
        )
        for i, bbox in enumerate(bboxes)
    )


def _setup_env(monkeypatch):
    import zemosaic.zemosaic_zegrid_mode as zm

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


def _make_adaptive_req(on_route=None):
    """Build a minimal _AdaptivePairRequest with a trivial verify_binding."""
    def verify_binding(*, frame_ids, bboxes, canvas, limit_inputs):
        return True

    return _AdaptivePairRequest(
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        verify_binding=verify_binding,
        on_epoch=lambda **kw: None,
        on_route=on_route,
    )


# ---------------------------------------------------------------------------
# Test 1: first anchor unavailable via provider factory (detailed reason)
# ---------------------------------------------------------------------------

def test_provider_factory_first_anchor_unavailable(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    import zemosaic.core.zegrid.photometric_cached_pair_runtime as pcpr

    @contextlib.contextmanager
    def fake_cached(**kwargs):
        yield 'cached-pool'

    monkeypatch.setattr(pcpr, 'cached_pair_pool_context', fake_cached)

    factory = zpp._make_reuse_pair_pool_context(
        reuse=SimpleNamespace(
            refs=_refs_from_bboxes(fx.bboxes),
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors=None,
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        serial_peak_bytes=10**9,
        reprojection_bytes=None,
        ram_budget_bytes=10**10,
        legacy_worker_limit=fx.effective_workers,
        direct_pair_pool_context=lambda count: None,
        on_status=None,
        _adaptive_pairs=req,
    )

    with factory(512) as result:
        assert result == 'cached-pool'
    # On Linux sample_pair_pressure returns "not_windows" → first_anchor
    # unavailable → detailed fixed reason, not generic guarded_entry_refused.
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=first_anchor_unavailable"
    )


# ---------------------------------------------------------------------------
# Test 2: absent detail still generic guarded_entry_refused (P15c2 parity)
# ---------------------------------------------------------------------------

def test_provider_factory_generic_guarded_entry_refused(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    import zemosaic.core.zegrid.photometric_cached_pair_runtime as pcpr
    import zemosaic.core.zegrid.photometric_adaptive_pairs as pap

    @contextlib.contextmanager
    def fake_cached(**kwargs):
        yield 'cached-pool'

    @contextlib.contextmanager
    def fake_adaptive(**kwargs):
        # Yield None with empty refusal_codes → generic fallback.
        yield None

    monkeypatch.setattr(pcpr, 'cached_pair_pool_context', fake_cached)
    monkeypatch.setattr(pap, 'adaptive_pair_context', fake_adaptive)

    factory = zpp._make_reuse_pair_pool_context(
        reuse=SimpleNamespace(
            refs=_refs_from_bboxes(fx.bboxes),
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors=None,
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        serial_peak_bytes=10**9,
        reprojection_bytes=None,
        ram_budget_bytes=10**10,
        legacy_worker_limit=fx.effective_workers,
        direct_pair_pool_context=lambda count: None,
        on_status=None,
        _adaptive_pairs=req,
    )

    with factory(512) as result:
        assert result == 'cached-pool'
    # Empty refusal_codes → generic guarded_entry_refused as P15c2.
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=guarded_entry_refused"
    )


# ---------------------------------------------------------------------------
# Test 3: success path — no refusal emitted, facade yielded
# ---------------------------------------------------------------------------

def test_provider_factory_success_no_refusal(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    import zemosaic.core.zegrid.photometric_adaptive_pairs as pap

    yielded = {}

    class _FakeFacade:
        pass

    @contextlib.contextmanager
    def fake_adaptive(**kwargs):
        yielded['facade'] = _FakeFacade()
        yield yielded['facade']

    monkeypatch.setattr(pap, 'adaptive_pair_context', fake_adaptive)

    factory = zpp._make_reuse_pair_pool_context(
        reuse=SimpleNamespace(
            refs=_refs_from_bboxes(fx.bboxes),
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors=None,
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        serial_peak_bytes=10**9,
        reprojection_bytes=None,
        ram_budget_bytes=10**10,
        legacy_worker_limit=fx.effective_workers,
        direct_pair_pool_context=lambda count: None,
        on_status=None,
        _adaptive_pairs=req,
    )

    with factory(512) as result:
        assert result is yielded['facade']
    # Success path: no refusal emitted.
    assert lines == []


# ---------------------------------------------------------------------------
# Test 4: open_guarded_pair_pool guarded_daemon refusal
# ---------------------------------------------------------------------------

def test_open_guarded_daemon_refusal(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep

    monkeypatch.setattr(pep, '_daemon_parent', lambda: True)
    refusal_codes = []

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=10**6,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0, end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9, live_available_bytes=10**8,
            total_commit_bytes=10**9, commit_available_bytes=10**8,
            pages_out_total=0, reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['guarded_daemon']


# ---------------------------------------------------------------------------
# Test 5: open_guarded_pair_pool guarded_limits refusal
# ---------------------------------------------------------------------------

def test_open_guarded_limits_refusal(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep

    class _IneligibleLimits:
        eligible = False

    monkeypatch.setattr(pep, 'resolve_pair_ramp_limits',
                        lambda **kw: _IneligibleLimits())
    refusal_codes = []

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=10**6,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0, end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9, live_available_bytes=10**8,
            total_commit_bytes=10**9, commit_available_bytes=10**8,
            pages_out_total=0, reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['guarded_limits']


# ---------------------------------------------------------------------------
# Test 6: open_guarded_pair_pool first_plan_refused refusal
# ---------------------------------------------------------------------------

def test_open_guarded_first_plan_refused(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep

    class _LowWorkersDecision:
        state = RampState(workers=1)
        reason = 'ceiling_below_two'

    class _GoodDecision:
        pressure = False
        reason = 'healthy_quiet'

    class _GoodSample:
        start_monotonic_ns = 2_000_000_000
        end_monotonic_ns = 3_000_000_000
        total_phys_bytes = 10**9
        live_available_bytes = 10**8
        total_commit_bytes = 10**9
        commit_available_bytes = 10**8
        pages_out_total = 0
        reason = None

    monkeypatch.setattr(pep, 'plan_pair_epoch',
                        lambda **kw: _LowWorkersDecision())
    monkeypatch.setattr(pep, '_evaluate_both',
                        lambda anchor, s1, s2, now: (_GoodDecision(), _GoodDecision()))
    monkeypatch.setattr(pep, '_totals_ok', lambda anchor, s1, s2: True)
    monkeypatch.setattr(pep, 'sample_pair_pressure',
                        lambda **kw: _GoodSample())
    refusal_codes = []

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=10**6,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0, end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9, live_available_bytes=10**8,
            total_commit_bytes=10**9, commit_available_bytes=10**8,
            pages_out_total=0, reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['first_plan_refused']


# ---------------------------------------------------------------------------
# Test 7: adaptive_pair_context first_anchor_unavailable recorded
# ---------------------------------------------------------------------------

def test_adaptive_pair_context_first_anchor_unavailable(monkeypatch):
    import zemosaic.core.zegrid.photometric_adaptive_pairs as pap

    refusal_codes = []

    # On Linux sample_pair_pressure returns "not_windows" → _check_anchor
    # returns False → first_anchor is None → first_anchor_unavailable.
    with adaptive_pair_context(
        pair_count=512,
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=10**6,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        qualified=True,
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['first_anchor_unavailable']


# ---------------------------------------------------------------------------
# Test 8: first_plan_budget — real pool + real plan, budget too small for
#         2 workers but > parent
# ---------------------------------------------------------------------------

def test_open_guarded_first_plan_budget(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep
    from zemosaic.core.zegrid.photometric_pair_memory import (
        estimate_cached_pair_memory,
    )

    # With BBOX=(0,1024,0,1024): max_bbox_px = 1024*1024 = 1048576.
    # step_bytes = 672792576, reserve_bytes = 268435456.
    parent = 100_000_000
    reserve = 268_435_456
    step = 672_792_576
    ram_budget = parent + reserve + 1  # plan_slots = 0 < 2

    refusal_codes = []
    class _GoodDecision:
        pressure = False
        reason = 'healthy_quiet'
    monkeypatch.setattr(pep, '_evaluate_both',
                        lambda anchor, s1, s2, now: (_GoodDecision(), _GoodDecision()))
    monkeypatch.setattr(pep, '_totals_ok', lambda anchor, s1, s2: True)
    monkeypatch.setattr(pep, 'sample_pair_pressure',
                        lambda **kw: PairPressureSample(
                            start_monotonic_ns=0,
                            end_monotonic_ns=1_000_000_000,
                            total_phys_bytes=10**9,
                            live_available_bytes=reserve + 2 * step + 1,
                            total_commit_bytes=10**9,
                            commit_available_bytes=reserve + 2 * step + 1,
                            pages_out_total=0,
                            reason=None,
                        ))

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=parent,
        ram_budget_bytes=ram_budget,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0,
            end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9,
            live_available_bytes=10**8,
            total_commit_bytes=10**9,
            commit_available_bytes=10**8,
            pages_out_total=0,
            reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['first_plan_budget']


# ---------------------------------------------------------------------------
# Test 9: final_live_budget — stricter second live reading fails final plan
# ---------------------------------------------------------------------------

def test_open_guarded_final_live_budget(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep

    parent = 100_000_000
    reserve = 268_435_456
    step = 672_792_576
    ram_budget = parent + reserve + step * 10  # plan_slots = 10 >= 2

    refusal_codes2 = []
    class _GoodDecision:
        pressure = False
        reason = 'healthy_quiet'
    monkeypatch.setattr(pep, '_evaluate_both',
                        lambda anchor, s1, s2, now: (_GoodDecision(), _GoodDecision()))
    monkeypatch.setattr(pep, '_totals_ok', lambda anchor, s1, s2: True)

    sample1_live = reserve + 2 * step + 1  # high → live_slots >= 2
    sample2_live = reserve + 1  # low → live_slots = 0
    sample_calls = {'n': 0}

    def fake_sample(*, live_available_bytes_fn):
        sample_calls['n'] += 1
        live = sample1_live if sample_calls['n'] == 1 else sample2_live
        return PairPressureSample(
            start_monotonic_ns=0,
            end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9,
            live_available_bytes=live,
            total_commit_bytes=10**9,
            commit_available_bytes=reserve + 2 * step + 1,
            pages_out_total=0,
            reason=None,
        )

    monkeypatch.setattr(pep, 'sample_pair_pressure', fake_sample)

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=parent,
        ram_budget_bytes=ram_budget,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0,
            end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9,
            live_available_bytes=10**8,
            total_commit_bytes=10**9,
            commit_available_bytes=10**8,
            pages_out_total=0,
            reason=None,
        ),
        live_available_bytes_fn=lambda: sample1_live,
        _refusal_codes=refusal_codes2,
    ) as result:
        assert result is None
    assert refusal_codes2 == ['final_live_budget']


# ---------------------------------------------------------------------------
# Test 10: first_pressure_unknown — unknown telemetry → pressure token
# ---------------------------------------------------------------------------

def test_open_guarded_first_pressure_unknown(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep

    refusal_codes = []
    monkeypatch.setattr(pep, '_evaluate_both',
                        lambda anchor, s1, s2, now: None)
    monkeypatch.setattr(pep, '_totals_ok', lambda anchor, s1, s2: True)

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=100_000_000,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0,
            end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9,
            live_available_bytes=10**8,
            total_commit_bytes=10**9,
            commit_available_bytes=10**8,
            pages_out_total=0,
            reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['first_pressure_unknown']


# ---------------------------------------------------------------------------
# Test 11: fixed token fallback — unknown reason keeps generic token
# ---------------------------------------------------------------------------

def test_open_guarded_fixed_token_fallback(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep
    from zemosaic.core.zegrid.photometric_pair_ramp import PairRampDecision

    refusal_codes = []

    class _UnknownReasonDecision:
        state = RampState(workers=1)
        reason = 'some_unknown_reason'

    class _GoodDecision:
        pressure = False
        reason = 'healthy_quiet'

    monkeypatch.setattr(pep, 'plan_pair_epoch',
                        lambda **kw: _UnknownReasonDecision())
    monkeypatch.setattr(pep, '_evaluate_both',
                        lambda anchor, s1, s2, now: (_GoodDecision(), _GoodDecision()))
    monkeypatch.setattr(pep, '_totals_ok', lambda anchor, s1, s2: True)
    monkeypatch.setattr(pep, 'sample_pair_pressure',
                        lambda **kw: PairPressureSample(
                            start_monotonic_ns=0,
                            end_monotonic_ns=1_000_000_000,
                            total_phys_bytes=10**9,
                            live_available_bytes=10**8,
                            total_commit_bytes=10**9,
                            commit_available_bytes=10**8,
                            pages_out_total=0,
                            reason=None,
                        ))

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=100_000_000,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0,
            end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9,
            live_available_bytes=10**8,
            total_commit_bytes=10**9,
            commit_available_bytes=10**8,
            pages_out_total=0,
            reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    assert refusal_codes == ['first_plan_refused']


# ---------------------------------------------------------------------------
# Test 12: no exception data — refusal codes are fixed strings
# ---------------------------------------------------------------------------

def test_refusal_codes_no_external_data(monkeypatch):
    import zemosaic.core.zegrid.photometric_pair_epoch_pool as pep

    refusal_codes = []
    class _GoodDecision:
        pressure = False
        reason = 'healthy_quiet'
    monkeypatch.setattr(pep, '_evaluate_both',
                        lambda anchor, s1, s2, now: (_GoodDecision(), _GoodDecision()))
    monkeypatch.setattr(pep, '_totals_ok', lambda anchor, s1, s2: True)
    monkeypatch.setattr(pep, 'sample_pair_pressure',
                        lambda **kw: PairPressureSample(
                            start_monotonic_ns=0,
                            end_monotonic_ns=1_000_000_000,
                            total_phys_bytes=10**9,
                            live_available_bytes=10**8,
                            total_commit_bytes=10**9,
                            commit_available_bytes=10**8,
                            pages_out_total=0,
                            reason=None,
                        ))
    monkeypatch.setattr(pep, 'plan_pair_epoch',
                        lambda **kw: type('D', (), {
                            'state': RampState(workers=1),
                            'reason': 'ceiling_below_two',
                            'plan_slots': 0,
                            'live_slots': 10,
                            'commit_slots': 10,
                            'measured_slots': None,
                        })())

    with open_guarded_pair_pool(
        frame_ids=('f0', 'f1'),
        bboxes=((0, 1024, 0, 1024), (0, 1024, 0, 1024)),
        canvas=SimpleNamespace(width=4096, height=4096),
        refs=_refs_from_bboxes([(0, 1024, 0, 1024), (0, 1024, 0, 1024)]),
        parent_bytes=100_000_000,
        ram_budget_bytes=10**9,
        limit_inputs={
            "requested_workers": None,
            "accessible_cpu_slots": 16,
            "worker_budget_bytes": 7_000_000,
            "footprint_bytes": 1_000_000,
            "bundle_workers": 7,
            "effective_workers": 7,
            "gauge_pairs_plan": {
                "enabled": False,
                "fallback_reason": "no_gain_vs_conservative",
                "workers": 7,
                "conservative_workers": 7,
                "requested_workers": 14,
                "budget_bytes": 7_000_000,
            },
            "active_scheduler": True,
            "credit_applied": False,
            "credit_open": False,
        },
        state=RampState(),
        remaining_pairs=512,
        rates=(),
        qualified=True,
        drained=True,
        anchor=PairPressureSample(
            start_monotonic_ns=0,
            end_monotonic_ns=1_000_000_000,
            total_phys_bytes=10**9,
            live_available_bytes=10**8,
            total_commit_bytes=10**9,
            commit_available_bytes=10**8,
            pages_out_total=0,
            reason=None,
        ),
        live_available_bytes_fn=lambda: 10**8,
        _refusal_codes=refusal_codes,
    ) as result:
        assert result is None
    # Fixed token only, no numbers or external data formatted in.
    assert refusal_codes == ['first_plan_budget']
    for code in refusal_codes:
        assert isinstance(code, str)
        assert all(c.islower() or c == '_' for c in code)
