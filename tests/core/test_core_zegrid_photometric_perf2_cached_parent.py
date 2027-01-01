"""ZM-550-PERF-2 — cached parent serial peak for complete cached pairs.

Deterministic arithmetic only: no images, no FITS, no system RAM, no pool
spawning. Mirrors the D2/D2bis admission tuples from the PERF-0 evidence
(NGC7023 / M16).

Covers:
* :func:`zemosaic.core.zegrid.photometric_provider._cached_pair_parent_bytes`
  exact formula and the unknown/inconsistent-term passthrough guards.
* :func:`plan_cached_pair_admission` before/after on the two evidence tuples,
  including live pressure still binding.
* Integration: :func:`_make_reuse_pair_pool_context` passes the reduced
  serial peak only to the cached context for a complete cache, and the direct
  fallback is invoked exclusively on refusal.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from zemosaic.core.zegrid import photometric_cached_pair_runtime as cpruntime
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid.photometric_cached_pair_admission import (
    CachedPairAdmission,
    plan_cached_pair_admission,
)
from zemosaic.core.zegrid.photometric_pair_runtime import PairPoolRequest
import zemosaic.core.zegrid.photometric_provider as zpp

MiB = 2 ** 20

# PERF-0 evidence tuples: (serial, A, n, budget, live, requested, pairs,
#                          expected_before, expected_after)
CASES = [
    (5_758_527_480, 8_914_455, 527, 21_050_361_446, 22_463_410_176,
     14, 5_215, 11, 14),
    (1_560_091_531, 2_279_632, 632, 19_289_040_076, 22_493_474_816,
     14, 2_518, 14, 14),
]
CASE_IDS = ["NGC7023", "M16"]

CPU_SLOTS = 16
PARENT_DAEMON = False


def _reproj_bytes(A: int) -> int:
    return 512 * A


def _admission_kwargs(serial, A, n, budget, live, requested, pairs):
    return dict(
        serial_peak_bytes=serial,
        max_bbox_px=A,
        frame_count=n,
        ram_budget_bytes=budget,
        live_available_bytes=live,
        cpu_slots=CPU_SLOTS,
        requested_workers=requested,
        legacy_worker_limit=requested,
        pair_count=pairs,
        parent_daemon=PARENT_DAEMON,
    )


# ---------------------------------------------------------------------------
# 1. Deterministic arithmetic of the new helper
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "serial,A,n,budget,live,requested,pairs,before,after", CASES,
    ids=CASE_IDS,
)
def test_cached_pair_parent_bytes_formula_exact(
    serial, A, n, budget, live, requested, pairs, before, after,
):
    reproj = _reproj_bytes(A)
    expected = min(serial, serial - reproj + 512 * MiB + 13 * A)
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=reproj,
        max_bbox_px=A,
    ) == expected
    # The evidence tuples carry the exact 512 * A reprojection term.
    assert reproj == 512 * A


@pytest.mark.parametrize(
    "serial,A,n,budget,live,requested,pairs,before,after", CASES,
    ids=CASE_IDS,
)
def test_cached_pair_parent_bytes_inconsistent_terms_keep_serial(
    serial, A, n, budget, live, requested, pairs, before, after,
):
    reproj = _reproj_bytes(A)
    # Nonpositive A: unknown term, serial unchanged.
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=reproj, max_bbox_px=0,
    ) == serial
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=reproj, max_bbox_px=-3,
    ) == serial
    # Inconsistent reprojection term (not 512 * A).
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=reproj + 1,
        max_bbox_px=A,
    ) == serial
    # Term larger than the serial peak.
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=serial + 1,
        max_bbox_px=A,
    ) == serial


def test_cached_pair_parent_bytes_never_grows_on_small_frames():
    serial = 1_000_000
    A = 10
    result = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=512 * A,
        max_bbox_px=A,
    )
    assert result == serial  # no growth vs old on small frames
    assert type(result) is int


# ---------------------------------------------------------------------------
# 2. Actual admission before/after on the evidence tuples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "serial,A,n,budget,live,requested,pairs,before,after", CASES,
    ids=CASE_IDS,
)
def test_admission_evidence_tuples_before_and_after(
    serial, A, n, budget, live, requested, pairs, before, after,
):
    base = _admission_kwargs(serial, A, n, budget, live, requested, pairs)
    previous = plan_cached_pair_admission(**base)
    assert previous.pool_workers == before
    assert previous.reason == "admitted"

    reduced = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=_reproj_bytes(A),
        max_bbox_px=A,
    )
    assert reduced < serial
    now_kwargs = dict(base)
    now_kwargs["serial_peak_bytes"] = reduced
    now = plan_cached_pair_admission(**now_kwargs)
    assert now.pool_workers == after
    assert now.reason == "admitted"
    assert isinstance(now, CachedPairAdmission)
    # Only the serial peak changed; every other term is identical.
    assert now.serial_peak_bytes == reduced
    assert now.worker_peak_bytes == previous.worker_peak_bytes
    assert now.ipc_per_slot_bytes == previous.ipc_per_slot_bytes
    assert now.ram_budget_bytes == previous.ram_budget_bytes
    assert now.live_available_bytes == previous.live_available_bytes


# ---------------------------------------------------------------------------
# 3. Live pressure still binds after the reduction
# ---------------------------------------------------------------------------


def test_live_pressure_still_binds_after_reduction():
    serial, A, n, budget, live, requested, pairs, _before, after = CASES[0]
    reduced = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=_reproj_bytes(A),
        max_bbox_px=A,
    )
    base = _admission_kwargs(reduced, A, n, budget, live, requested, pairs)
    result = plan_cached_pair_admission(**base)
    assert result.pool_workers == after
    assert result.reason == "admitted"

    step = result.worker_peak_bytes + result.ipc_per_slot_bytes
    # Fewer live bytes: live slots bind below the plan slots.
    kwargs5 = dict(base)
    kwargs5["live_available_bytes"] = 256 * MiB + 5 * step
    result5 = plan_cached_pair_admission(**kwargs5)
    assert result5.reason == "admitted"
    assert result5.pool_workers == 5
    assert result5.live_slots == 5
    # Not enough live RAM for even two workers: refused, peak unchanged.
    kwargs0 = dict(base)
    kwargs0["live_available_bytes"] = 256 * MiB + 1
    result0 = plan_cached_pair_admission(**kwargs0)
    assert result0.reason == "live_budget"
    assert result0.pool_workers == 0
    assert result0.parallel_peak_bytes == reduced


# ---------------------------------------------------------------------------
# 4. Integration: _make_reuse_pair_pool_context wiring
# ---------------------------------------------------------------------------


def _stub_reuse(*, admitted, fallback_reason, refs):
    return SimpleNamespace(
        is_admitted=admitted,
        fallback_reason=fallback_reason,
        refs=refs,
        direct_reads=0,
        cache_hits=0,
        staged_bytes=0,
        required_bytes=0,
    )


def _stub_pair_request():
    return PairPoolRequest(8, 16, lambda: 2 ** 40)


def _build_ctx(*, reuse, serial_peak_bytes, reprojection_bytes, bboxes,
               direct_ctx):
    return zpp._make_reuse_pair_pool_context(
        reuse=reuse,
        pair_request=_stub_pair_request(),
        pair_frames=(),
        pair_factors=None,
        frame_ids=("f0", "f1"),
        bboxes=bboxes,
        pair_canvas=None,
        serial_peak_bytes=serial_peak_bytes,
        reprojection_bytes=reprojection_bytes,
        ram_budget_bytes=2 ** 40,
        legacy_worker_limit=8,
        direct_pair_pool_context=direct_ctx,
        on_status=None,
    )


def test_complete_cached_cache_receives_reduced_serial_peak(monkeypatch):
    monkeypatch.setattr(ppruntime, "_verify_parent_factors",
                        lambda frames, expected: None)
    serial = 10_000_000_000
    A = 12_000_000
    expected = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=512 * A,
        max_bbox_px=A,
    )
    assert expected == 4_548_870_912
    captured = []

    @contextmanager
    def fake_cached(*, request, frame_ids, bboxes, canvas, refs,
                    serial_peak_bytes, ram_budget_bytes, legacy_worker_limit,
                    pair_count):
        captured.append(serial_peak_bytes)
        yield None

    monkeypatch.setattr(cpruntime, "cached_pair_pool_context", fake_cached)

    direct_calls = []

    @contextmanager
    def fake_direct(pair_count):
        direct_calls.append(pair_count)
        yield None

    reuse = _stub_reuse(admitted=True, fallback_reason=None,
                        refs=(object(), object()))
    ctx = _build_ctx(
        reuse=reuse, serial_peak_bytes=serial,
        reprojection_bytes=512 * A,
        bboxes=[(0, 3000, 0, 4000), (0, 1000, 0, 1000)],
        direct_ctx=fake_direct,
    )
    with ctx(2):
        pass
    assert captured == [expected]
    assert direct_calls == []  # direct fallback not used on admission


def test_direct_fallback_invoked_exclusively_on_refusal(monkeypatch):
    monkeypatch.setattr(ppruntime, "_verify_parent_factors",
                        lambda frames, expected: None)
    cached_calls = []

    @contextmanager
    def fake_cached(*, request, frame_ids, bboxes, canvas, refs,
                    serial_peak_bytes, ram_budget_bytes, legacy_worker_limit,
                    pair_count):
        cached_calls.append(serial_peak_bytes)
        yield None

    monkeypatch.setattr(cpruntime, "cached_pair_pool_context", fake_cached)

    direct_calls = []

    @contextmanager
    def fake_direct(pair_count):
        direct_calls.append(pair_count)
        yield None

    # Refused admission: direct fallback only, cached context never entered.
    reuse = _stub_reuse(admitted=False, fallback_reason="admission_refused",
                        refs=(object(), object()))
    ctx = _build_ctx(
        reuse=reuse, serial_peak_bytes=10_000_000_000,
        reprojection_bytes=512 * 100,
        bboxes=[(0, 100, 0, 100)], direct_ctx=fake_direct,
    )
    with ctx(2):
        pass
    assert cached_calls == []
    assert direct_calls == [2]

    # Stage failure: same direct-only behavior.
    reuse = _stub_reuse(admitted=True, fallback_reason="stage_failed",
                        refs=(object(), object()))
    ctx = _build_ctx(
        reuse=reuse, serial_peak_bytes=10_000_000_000,
        reprojection_bytes=512 * 100,
        bboxes=[(0, 100, 0, 100)], direct_ctx=fake_direct,
    )
    with ctx(2):
        pass
    assert cached_calls == []
    assert direct_calls == [2, 2]

    # Incomplete cache without explicit fallback: fail closed, no context.
    reuse = _stub_reuse(admitted=True, fallback_reason=None,
                        refs=(object(), None))
    ctx = _build_ctx(
        reuse=reuse, serial_peak_bytes=10_000_000_000,
        reprojection_bytes=512 * 100,
        bboxes=[(0, 100, 0, 100), (0, 100, 0, 100)], direct_ctx=fake_direct,
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        with ctx(2):
            pass
    assert cached_calls == []
    assert direct_calls == [2, 2]
