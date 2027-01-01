"""ZM-550 PERF-ADAPTIVE-P15c1 — driver-only route diagnostics.

Tests the guarded Pass-1 adaptive pair route emitter (on_route) at the fresh
D2/D2bis call site (~30259 in zemosaic_zegrid_mode.py). Verifies:
- gate OFF returns {} with status=disabled reason=opt_in_off (when on_route given)
- representative gate refusals each emit status=refused with a distinct reason
- candidate not false claim: status=candidate reason=driver_ready emitted once
- callback failure: ordinary exceptions harmless, MemoryError propagated
- no secret/path in logs — line is fixed tokens only
- epoch line includes measured_slots alongside plan_slots
No defaults, science, thresholds or admission changes. Reuses adaptive_pair_driver
fixtures via import.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from zemosaic import zemosaic_zegrid_mode as zm
from zemosaic.core.zegrid.photometric_provider import (
    _AdaptivePairRequest,
    _CanvasSnapshot,
)

# Reuse fixtures from the adaptive_pair_driver test module.
from tests.core.test_core_zegrid_photometric_adaptive_pair_driver import (  # noqa: E402
    _fixture,
    _drive,
    _drive_kwargs,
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
    """Patch the qualification gate and platform checks to ON."""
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


def _drive_kwargs_with_route(fx, on_route, **overrides):
    """Call _pass1_adaptive_pairs_kwargs with on_route, reusing _args."""
    kwargs = _args(fx, **overrides)
    return zm._pass1_adaptive_pairs_kwargs(**kwargs, on_route=on_route)


# ---------------------------------------------------------------------------
# Test 1: gate OFF returns {} and emits disabled/opt_in_off
# ---------------------------------------------------------------------------

def test_gate_off_returns_empty_emits_disabled():
    assert zm._PASS1_ADAPTIVE_PAIRS_QUALIFIED is False
    lines, on_route = _capturing_route()

    fx = _fixture(n_frames=3, requested=None, active=True)

    result = _drive_kwargs_with_route(fx, on_route=on_route)
    assert result == {}
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=driver "
        "status=disabled reason=opt_in_off"
    )

    # Without on_route, no emission, still {}.
    result2 = _drive_kwargs(fx)
    assert result2 == {}
    assert len(lines) == 1  # no new line


# ---------------------------------------------------------------------------
# Test 2: representative gate refusals each emit status=refused
# ---------------------------------------------------------------------------

def test_refusal_strategy_invalid(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, strategy="not_a_strategy",
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=strategy")


def test_refusal_cache_bytes_nonzero(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, cache_bytes=1024,
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=cache_bytes")


def test_refusal_projection_reuse_none(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, projection_reuse=None,
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=projection_reuse")


def test_refusal_scheduler_not_active(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, scheduler_mode="not_active",
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=scheduler_mode")


def test_refusal_credit_applied_true(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, credit_applied=True,
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=credit_applied")


def test_refusal_credit_open_not_none(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, credit_open_event=object(),
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=credit_open")


def test_refusal_workers_mismatch(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    # pair_request workers (8) != requested_workers (3)
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, requested_workers=3,
        pair_request=_pair_request(8, 16),
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=workers_mismatch")


def test_refusal_slots_mismatch(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    # pair_request slots (8) != cpu_slots (16), workers match
    result = _drive_kwargs_with_route(
        fx, on_route=on_route, requested_workers=8, cpu_slots=16,
        pair_request=_pair_request(8, 8),
    )
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=slots_mismatch")


def test_refusal_summary_missing(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()
    kwargs = _args(fx, requested_workers=8, cpu_slots=16,
                   pair_request=_pair_request(8, 16))
    kwargs['emit_summary'] = None
    result = zm._pass1_adaptive_pairs_kwargs(**kwargs, on_route=on_route)
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=summary_missing")


def test_refusal_plan_binding_none(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()

    # Make _pass1_pair_plan_binding return None by breaking the bundle.
    def _broken_binding(*a, **k):
        return None

    monkeypatch.setattr(zm, "_pass1_pair_plan_binding", _broken_binding)
    result = _drive_kwargs_with_route(fx, on_route=on_route)
    assert result == {}
    assert len(lines) == 1
    assert lines[0].endswith("reason=plan_binding")


# ---------------------------------------------------------------------------
# Test 3: candidate not false claim — status=candidate reason=driver_ready
# ---------------------------------------------------------------------------

def test_candidate_driver_ready_emitted_once(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)
    lines, on_route = _capturing_route()

    result = _drive_kwargs_with_route(fx, on_route=on_route)
    assert list(result) == ["_adaptive_pairs"]
    assert type(result["_adaptive_pairs"]) is _AdaptivePairRequest
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=driver "
        "status=candidate reason=driver_ready"
    )

    # Not a success claim: the request is a candidate, not an execution
    # authorisation.
    assert "_adaptive_pairs" in result


# ---------------------------------------------------------------------------
# Test 4: callback failure — ordinary harmless, MemoryError propagated
# ---------------------------------------------------------------------------

def test_callback_ordinary_failure_harmless(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)

    def _boom(line):
        raise ValueError("ordinary diagnostic failure")

    # Ordinary exceptions from on_route are suppressed; result still correct.
    result = _drive_kwargs_with_route(fx, on_route=_boom)
    assert list(result) == ["_adaptive_pairs"]
    assert type(result["_adaptive_pairs"]) is _AdaptivePairRequest


def test_callback_memoryerror_propagated(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)

    def _oom(line):
        raise MemoryError("route OOM")

    try:
        _drive_kwargs_with_route(fx, on_route=_oom)
        assert False, "MemoryError should propagate"
    except MemoryError:
        pass


# ---------------------------------------------------------------------------
# Test 5: no secret/path in logs — line is fixed tokens only
# ---------------------------------------------------------------------------

def test_route_line_fixed_tokens_only(monkeypatch):
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=3, requested=8, active=True)
    lines, on_route = _capturing_route()

    result = _drive_kwargs_with_route(fx, on_route=on_route)
    line = lines[0]
    # Fixed tokens only: no paths, env values, exception text.
    assert line.startswith("ZeGrid: Pass-1 adaptive pair route stage=driver ")
    assert "status=" in line and "reason=" in line
    assert "/" not in line
    assert "\\" not in line
    assert "Traceback" not in line
    assert "MemoryError" not in line
    assert len(line) <= 320


# ---------------------------------------------------------------------------
# Test 6: epoch measured_slots=10 plan_slots=9
# ---------------------------------------------------------------------------

def test_epoch_line_includes_measured_slots():
    # Build a decision-like object with plan_slots=9 and measured_slots=10.
    decision = SimpleNamespace(
        state=SimpleNamespace(workers=8),
        reason="trial_grow",
        ceiling=10,
        plan_slots=9,
        live_slots=11,
        commit_slots=32,
        measured_slots=10,
    )

    line = zm._pass1_adaptive_epoch_line(
        start_ordinal=0, count=256, decision=decision,
    )
    assert line is not None
    assert "measured_slots=10" in line
    assert "plan_slots=9" in line
    assert "ceiling=10" in line
    assert len(line) <= 320


def test_epoch_line_without_measured_slots():
    decision = SimpleNamespace(
        state=SimpleNamespace(workers=8),
        reason="trial_grow",
        ceiling=10,
        plan_slots=9,
        live_slots=11,
        commit_slots=32,
    )
    line = zm._pass1_adaptive_epoch_line(
        start_ordinal=0, count=256, decision=decision,
    )
    assert line is not None
    assert "plan_slots=9" in line
    assert "measured_slots" not in line
    assert len(line) <= 320


# ---------------------------------------------------------------------------
# Test 7: driver exception before binding -> {} and driver_exception line
# ---------------------------------------------------------------------------

def test_driver_exception_refused_no_candidate(monkeypatch):
    """Provider constructor raises ValueError -> {} and exactly one
    refused driver_exception line, no sentinel/candidate."""
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)

    import zemosaic.core.zegrid.photometric_provider as zp

    real_init = zp._AdaptivePairRequest.__init__
    sentinel = "__P15C1_SENTINEL__"

    def _raising_init(self, *a, **k):
        raise ValueError(sentinel)

    monkeypatch.setattr(zp._AdaptivePairRequest, "__init__", _raising_init)

    lines, on_route = _capturing_route()
    result = _drive_kwargs_with_route(fx, on_route=on_route)
    assert result == {}
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=driver "
        "status=refused reason=driver_exception"
    )
    assert sentinel not in lines[0]
    assert "candidate" not in lines[0]
    assert "driver_ready" not in lines[0]


def test_driver_early_probe_refused_driver_exception(monkeypatch):
    """Early probe RuntimeError -> {} and exactly one refused
    driver_exception line, no candidate."""
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)

    lines, on_route = _capturing_route()

    def _boom(*a, **k):
        raise RuntimeError("early probe failure")

    monkeypatch.setattr(zm, "_pass1_pair_plan_binding", _boom)
    result = _drive_kwargs_with_route(fx, on_route=on_route)
    assert result == {}
    assert len(lines) == 1
    assert lines[0] == (
        "ZeGrid: Pass-1 adaptive pair route stage=driver "
        "status=refused reason=driver_exception"
    )


def test_driver_constructor_memoryerror_propagated(monkeypatch):
    """Constructor MemoryError propagates, no candidate line."""
    _setup_env(monkeypatch)
    fx = _fixture(n_frames=11, requested=None, active=True)

    import zemosaic.core.zegrid.photometric_provider as zp

    real_init = zp._AdaptivePairRequest.__init__

    def _oom_init(self, *a, **k):
        raise MemoryError("constructor OOM")

    monkeypatch.setattr(zp._AdaptivePairRequest, "__init__", _oom_init)

    lines, on_route = _capturing_route()
    try:
        _drive_kwargs_with_route(fx, on_route=on_route)
        assert False, "MemoryError should propagate"
    except MemoryError:
        pass
    assert len(lines) == 0
