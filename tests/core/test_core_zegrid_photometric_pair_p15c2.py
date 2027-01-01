"""ZM-550 PERF-ADAPTIVE-P15c2 — provider diagnostics integration.

Tests provider-side adaptive route diagnostics (_adaptive_refusal) wired
through _AdaptivePairRequest.on_route, consumed by
_photometric_provider._prepare_adaptive_pair_context and
_make_reuse_pair_pool_context.

Verifies:
- Candidate driver→provider callback propagation
- Low pair count refusal
- Binding failed refusal
- Guarded entry refused (adapted_facade is None)
- No duplicate refusals
- Inactive (_adaptive_pairs is None) no-op
- Logger failure harmless, MemoryError propagated
- No secret/text in route lines

Uses fake pools, no native spawn. Reuses adaptive_pair_driver helpers via import.
"""

from __future__ import annotations

import contextlib
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import zemosaic.core.zegrid.photometric_provider as zpp
from zemosaic import zemosaic_zegrid_mode as zm
from zemosaic.core.zegrid.photometric_provider import (
    _AdaptivePairRequest,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
)

# Reuse helpers from the adaptive_pair_driver test module.
from tests.core.test_core_zegrid_photometric_adaptive_pair_driver import (  # noqa: E402
    _fixture,
    _pair_request,
    _args,
    _verify,
)


def _capturing_route():
    lines = []

    def on_route(line):
        lines.append(line)

    return lines, on_route


def _setup_env(monkeypatch):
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
# Test 1: candidate driver→provider callback propagation
# ---------------------------------------------------------------------------

def test_provider_receives_candidate_driver_ready(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)

    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    result = zm._pass1_adaptive_pair_request(
        strategy="global_graph",
        cache_bytes=0,
        projection_reuse=object(),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        gauge_bundle=fx.bundle,
        plan_request=fx.plan_request,
        descs=fx.descs,
        canvas=fx.canvas,
        scheduler_mode="active",
        credit_applied=False,
        credit_open_event=None,
        requested_workers=fx.effective_workers,
        cpu_slots=fx.cpu_slots,
        emit_summary=lambda line: None,
        on_route=on_route,
    )
    assert result is not None
    assert type(result) is _AdaptivePairRequest
    assert result.on_route is on_route
    # The driver already emitted candidate driver_ready; provider should not
    # emit another candidate for the same request (no duplicate on success).
    assert any("status=candidate reason=driver_ready" in l for l in lines)


# ---------------------------------------------------------------------------
# Test 2: low pair count refusal
# ---------------------------------------------------------------------------

def test_low_pair_count_refusal(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=4, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(4)
    )

    result = zpp._prepare_adaptive_pair_context(
        req=req,
        reuse=SimpleNamespace(
            refs=refs,
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids[:4]),
            bboxes=tuple(fx.bboxes[:4]),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(4)),
        pair_factors={},
        frame_ids=tuple(fx.ids[:4]),
        bboxes=tuple(fx.bboxes[:4]),
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=100,  # < 512
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    assert result is None
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=pair_count_low"
    )


# ---------------------------------------------------------------------------
# Test 3: binding failed refusal
# ---------------------------------------------------------------------------

def test_binding_failed_refusal(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()

    def failing_binding(*, frame_ids, bboxes, canvas, limit_inputs):
        return False

    req = _AdaptivePairRequest(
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
        verify_binding=failing_binding,
        on_epoch=lambda **kw: None,
        on_route=on_route,
    )

    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(11)
    )

    result = zpp._prepare_adaptive_pair_context(
        req=req,
        reuse=SimpleNamespace(
            refs=refs,
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors={},
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=512,
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    assert result is None
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=binding_failed"
    )


# ---------------------------------------------------------------------------
# Test 4: guarded entry refused (adapted_facade is None)
# ---------------------------------------------------------------------------

def test_guarded_entry_refused(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    # _prepare_adaptive_pair_context returns a valid adaptation (meaning
    # guarded entry would be attempted).
    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(11)
    )

    adapted = zpp._prepare_adaptive_pair_context(
        req=req,
        reuse=SimpleNamespace(
            refs=refs,
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors={},
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=512,
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    assert adapted is not None

    # Verify that _adaptive_refusal emits guarded_entry_refused correctly:
    lines2, on_route2 = _capturing_route()
    req2 = _make_adaptive_req(on_route=on_route2)
    zpp._adaptive_refusal(req2, 'guarded_entry_refused')
    assert len(lines2) == 1
    assert lines2[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=guarded_entry_refused"
    )


# ---------------------------------------------------------------------------
# Test 5: no duplicates on success path
# ---------------------------------------------------------------------------

def test_no_duplicate_refusal_on_success(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    # Successful binding returns the adaptation tuple, no refusal emitted.
    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(11)
    )

    adapted = zpp._prepare_adaptive_pair_context(
        req=req,
        reuse=SimpleNamespace(
            refs=refs,
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors={},
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=512,
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    assert adapted is not None
    assert len(lines) == 0  # no refusal on success path


# ---------------------------------------------------------------------------
# Test 6: inactive no-op (_adaptive_pairs is None)
# ---------------------------------------------------------------------------

def test_inactive_no_op(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()

    # With _adaptive_pairs=None, no refusals should be emitted.
    # pair_count < 512 triggers _adaptive_refusal(None, ...) which safely
    # returns None because req.on_route is None.
    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(11)
    )

    adapted = zpp._prepare_adaptive_pair_context(
        req=None,
        reuse=SimpleNamespace(
            refs=refs,
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids),
            bboxes=tuple(fx.bboxes),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(11)),
        pair_factors={},
        frame_ids=fx.ids,
        bboxes=fx.bboxes,
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=100,  # < 512 triggers _adaptive_refusal(None, ...)
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    assert adapted is None
    assert len(lines) == 0  # no refusals when _adaptive_pairs is None


# ---------------------------------------------------------------------------
# Test 7: logger failure harmless + MemoryError propagated
# ---------------------------------------------------------------------------

def test_logger_failure_harmless(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)

    def _boom(line):
        raise ValueError("logger failure")

    req = _make_adaptive_req(on_route=_boom)
    result = zpp._prepare_adaptive_pair_context(
        req=req,
        reuse=SimpleNamespace(
            refs=tuple(range(4)),
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids[:4]),
            bboxes=tuple(fx.bboxes[:4]),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(4)),
        pair_factors={},
        frame_ids=tuple(fx.ids[:4]),
        bboxes=tuple(fx.bboxes[:4]),
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=100,
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    assert result is None  # refusal returned, logger failure swallowed


def test_memoryerror_propagated(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)

    def _oom(line):
        raise MemoryError("route OOM")

    req = _make_adaptive_req(on_route=_oom)
    try:
        zpp._prepare_adaptive_pair_context(
            req=req,
            reuse=SimpleNamespace(
                refs=tuple(range(4)),
                _prefill_in_progress=False,
                is_admitted=True,
                fallback_reason=None,
                frame_ids=tuple(fx.ids[:4]),
                bboxes=tuple(fx.bboxes[:4]),
            ),
            pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
            pair_frames=tuple(range(4)),
            pair_factors={},
            frame_ids=tuple(fx.ids[:4]),
            bboxes=tuple(fx.bboxes[:4]),
            pair_canvas=fx.canvas,
            legacy_worker_limit=fx.effective_workers,
            pair_count=100,
            ppr=SimpleNamespace(
                _verify_parent_factors=lambda *a, **k: None,
                _read_live_available_bytes=lambda r: 10**9,
            ),
        )
        assert False, "MemoryError should propagate"
    except MemoryError:
        pass


# ---------------------------------------------------------------------------
# Test 8: no secret/text in route lines
# ---------------------------------------------------------------------------

def test_route_line_fixed_tokens_only(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()
    req = _make_adaptive_req(on_route=on_route)

    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(4)
    )

    zpp._prepare_adaptive_pair_context(
        req=req,
        reuse=SimpleNamespace(
            refs=refs,
            _prefill_in_progress=False,
            is_admitted=True,
            fallback_reason=None,
            frame_ids=tuple(fx.ids[:4]),
            bboxes=tuple(fx.bboxes[:4]),
        ),
        pair_request=_pair_request(fx.effective_workers, fx.cpu_slots),
        pair_frames=tuple(range(4)),
        pair_factors={},
        frame_ids=tuple(fx.ids[:4]),
        bboxes=tuple(fx.bboxes[:4]),
        pair_canvas=fx.canvas,
        legacy_worker_limit=fx.effective_workers,
        pair_count=100,
        ppr=SimpleNamespace(
            _verify_parent_factors=lambda *a, **k: None,
            _read_live_available_bytes=lambda r: 10**9,
        ),
    )
    line = lines[0]
    assert line.startswith("ZeGrid: Pass-1 adaptive pair route stage=provider ")
    assert "status=refused" in line and "reason=pair_count_low" in line
    assert "/" not in line
    assert "\\" not in line
    assert "Traceback" not in line
    assert "MemoryError" not in line
    assert len(line) <= 320


# ---------------------------------------------------------------------------
# Test 9: factory regression — invalid pair_count + cache_fallback emits
#         ONLY cache_fallback, not invalid_pair_count
# ---------------------------------------------------------------------------

def test_factory_invalid_pair_count_only_cache_fallback(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()

    factory = zpp._make_reuse_pair_pool_context(
        reuse=SimpleNamespace(
            refs=(),
            is_admitted=False,
            fallback_reason='disk',
        ),
        pair_request=None,
        pair_frames=(),
        pair_factors=None,
        frame_ids=(),
        bboxes=(),
        pair_canvas=None,
        serial_peak_bytes=1,
        ram_budget_bytes=10,
        legacy_worker_limit=6,
        direct_pair_pool_context=lambda count: nullcontext('direct'),
        on_status=None,
        _adaptive_pairs=SimpleNamespace(on_route=lines.append),
    )

    with factory(False) as result:
        assert result == 'direct'
    # pair_count=False is invalid, but we take the fallback path (disk),
    # so only cache_fallback is emitted — never invalid_pair_count.
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=cache_fallback"
    )


# ---------------------------------------------------------------------------
# Test 10: inactive _adaptive_pairs=None emits zero route messages
# ---------------------------------------------------------------------------

def test_factory_inactive_no_messages(monkeypatch):
    _setup_env(monkeypatch)
    lines, on_route = _capturing_route()

    factory = zpp._make_reuse_pair_pool_context(
        reuse=SimpleNamespace(
            refs=(),
            is_admitted=False,
            fallback_reason='disk',
        ),
        pair_request=None,
        pair_frames=(),
        pair_factors=None,
        frame_ids=(),
        bboxes=(),
        pair_canvas=None,
        serial_peak_bytes=1,
        ram_budget_bytes=10,
        legacy_worker_limit=6,
        direct_pair_pool_context=lambda count: nullcontext('direct'),
        on_status=None,
        _adaptive_pairs=None,
    )

    with factory(5215) as result:
        assert result == 'direct'
    # _adaptive_pairs is None → never emit, even with invalid pair_count.
    assert lines == []


# ---------------------------------------------------------------------------
# Test 11: factory guarded_entry_refused emitted exactly once
# ---------------------------------------------------------------------------

def test_factory_guarded_entry_refused_once(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()

    import zemosaic.core.zegrid.photometric_adaptive_pairs as pap
    import zemosaic.core.zegrid.photometric_cached_pair_runtime as pcpr

    @contextlib.contextmanager
    def fake_adaptive_pair_context(**kwargs):
        yield None

    @contextlib.contextmanager
    def fake_cached_pair_pool_context(**kwargs):
        yield 'cached-pool'

    monkeypatch.setattr(pap, 'adaptive_pair_context', fake_adaptive_pair_context)
    monkeypatch.setattr(
        pcpr, 'cached_pair_pool_context', fake_cached_pair_pool_context,
    )

    req = _make_adaptive_req(on_route=on_route)

    refs = tuple(
        ProjectionRef(
            path=f"/tmp/zemosaic_p15c2_proj_{i}.bin", index=i,
            bbox=fx.bboxes[i], nbytes=projection_nbytes(fx.bboxes[i]),
        )
        for i in range(11)
    )

    factory = zpp._make_reuse_pair_pool_context(
        reuse=SimpleNamespace(
            refs=refs,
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
    # _prepare_adaptive_pair_context succeeded (adapted is not None) but
    # adaptive_pair_context yielded None → exactly one guarded_entry_refused.
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=provider "
        "status=refused reason=guarded_entry_refused"
    )
