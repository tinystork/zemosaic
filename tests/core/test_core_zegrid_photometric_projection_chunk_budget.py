"""ZM-550 PERF-P16b — prefill chunked budget re-pricing.

Tests that plan_projection_admission re-prices worker_bytes only when the
prefill is really chunked (prefill_chunked=True AND max_bbox_px >
_PREFILL_CHUNK_PX), keeping the exact historical formula otherwise, and that
both probes in photometric_projection_dispatch pass prefill_chunked=True.

No stage/commit/push/Windows/instrumentation. No existing tests modified.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_projection_admission import (
    _PREFILL_CHUNK_PX,
    plan_projection_admission,
)

import zemosaic.core.zegrid.photometric_projection_dispatch as dispatch_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _plan(*, prefill_chunked=False, **overrides):
    base = dict(
        serial_peak_bytes=1_000_000,
        max_source_px=1_000_000,
        max_bbox_px=100_000,
        frame_count=10,
        ram_budget_bytes=10**11,
        live_available_bytes=10**11,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
        parent_daemon=False,
        prefill_chunked=prefill_chunked,
    )
    base.update(overrides)
    return plan_projection_admission(**base)


# ---------------------------------------------------------------------------
# Test 1: NGC7023 chunked re-pricing
# ---------------------------------------------------------------------------

def test_chunk_budget_ngc7023():
    """NGC7023 parameters: chunked prefill grows plan_slots 3 -> 12."""
    S = 8294400
    A = 8914455
    n = 527
    serial = 1_847_085_347
    budget = 21_050_361_446

    # Old (historical) formula for reference.
    old_worker = 512 * 2**20 + 64 * S + 512 * A
    old_step = old_worker + 13 * A + 16 * 2**20
    old_plan_slots = max(0, (budget - serial - (256 * 2**20 + 65536 * n)) // old_step)
    assert old_plan_slots == 3, f"old plan_slots={old_plan_slots}"

    # New chunked formula (A > _PREFILL_CHUNK_PX) with Auto ceiling 14.
    decision = _plan(
        prefill_chunked=True,
        serial_peak_bytes=serial,
        max_source_px=S,
        max_bbox_px=A,
        frame_count=n,
        ram_budget_bytes=budget,
        live_available_bytes=budget,
        cpu_slots=16,
        requested_workers=14,
        legacy_worker_limit=14,
    )

    # Verify the chunked worker_bytes formula.
    expected_worker = (
        512 * 2**20 + 48 * S + 256 * _PREFILL_CHUNK_PX + 16 * A
    )
    assert decision.worker_bytes == expected_worker, (
        f"worker_bytes={decision.worker_bytes} != {expected_worker}"
    )

    # New plan_slots must be 12 on 21.05 GB budget.
    assert decision.plan_slots == 12, f"plan_slots={decision.plan_slots}"
    assert decision.pool_workers == 12
    assert decision.reason == "admitted"

    # Parent slot = 13*A exactly.
    assert decision.slot_bytes == 13 * A

    # Peak <= budget.
    assert decision.parallel_peak_bytes <= budget

    # prefill_chunked recorded on the admission record.
    assert decision.prefill_chunked is True


# ---------------------------------------------------------------------------
# Test 2: edge cases
# ---------------------------------------------------------------------------

def test_chunk_budget_edges():
    """cap and cap+1, non-bool rejection, live/plan exactly 2 then -1 byte."""
    cap = _PREFILL_CHUNK_PX

    # A == cap: prefill_chunked=True but A <= cap -> historical formula.
    decision_cap = _plan(
        prefill_chunked=True,
        max_bbox_px=cap,
        ram_budget_bytes=10**12,
        live_available_bytes=10**12,
    )
    expected_worker_cap = 512 * 2**20 + 64 * 1_000_000 + 512 * cap
    assert decision_cap.worker_bytes == expected_worker_cap, (
        f"at cap: {decision_cap.worker_bytes} != {expected_worker_cap}"
    )

    # A == cap + 1: prefill_chunked=True and A > cap -> chunked formula.
    decision_cap1 = _plan(
        prefill_chunked=True,
        max_bbox_px=cap + 1,
        ram_budget_bytes=10**12,
        live_available_bytes=10**12,
    )
    expected_worker_cap1 = (
        512 * 2**20 + 48 * 1_000_000 + 256 * _PREFILL_CHUNK_PX + 16 * (cap + 1)
    )
    assert decision_cap1.worker_bytes == expected_worker_cap1, (
        f"at cap+1: {decision_cap1.worker_bytes} != {expected_worker_cap1}"
    )

    # prefill_chunked=False with A > cap -> historical formula (no re-pricing).
    decision_no_chunk = _plan(
        prefill_chunked=False,
        max_bbox_px=cap + 1,
        ram_budget_bytes=10**12,
        live_available_bytes=10**12,
    )
    expected_worker_no_chunk = (
        512 * 2**20 + 64 * 1_000_000 + 512 * (cap + 1)
    )
    assert decision_no_chunk.worker_bytes == expected_worker_no_chunk, (
        f"no chunk: {decision_no_chunk.worker_bytes} != {expected_worker_no_chunk}"
    )

    # Non-bool prefill_chunked raises ValueError.
    with pytest.raises(ValueError, match="prefill_chunked must be a strict bool"):
        _plan(prefill_chunked=1)
    with pytest.raises(ValueError, match="prefill_chunked must be a strict bool"):
        _plan(prefill_chunked="yes")
    with pytest.raises(ValueError, match="prefill_chunked must be a strict bool"):
        _plan(prefill_chunked=None)

    # plan_slots exactly 2 -> admitted.
    # Compute step_bytes with small inputs, then set budget = serial + reserve + 2*step.
    probe = plan_projection_admission(
        serial_peak_bytes=100_000,
        max_source_px=100,
        max_bbox_px=100,
        frame_count=2,
        ram_budget_bytes=10**12,
        live_available_bytes=10**12,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
        parent_daemon=False,
        prefill_chunked=False,
    )
    step = probe.step_bytes
    reserve = probe.reserve_bytes
    serial = 100_000
    budget_for_two = serial + reserve + 2 * step
    decision_two = _plan(
        serial_peak_bytes=serial,
        ram_budget_bytes=budget_for_two,
        live_available_bytes=budget_for_two,
        max_source_px=100,
        max_bbox_px=100,
        frame_count=2,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
    )
    assert decision_two.plan_slots == 2
    assert decision_two.pool_workers == 2
    assert decision_two.reason == "admitted"

    # plan_slots = 1 (one byte less) -> serial with plan_budget.
    budget_for_one = serial + reserve + 1 * step
    decision_one = _plan(
        serial_peak_bytes=serial,
        ram_budget_bytes=budget_for_one,
        live_available_bytes=budget_for_one,
        max_source_px=100,
        max_bbox_px=100,
        frame_count=2,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
    )
    assert decision_one.plan_slots == 1
    assert decision_one.pool_workers == 0
    assert decision_one.reason == "plan_budget"

    # live_slots exactly 2 -> admitted; one byte less -> live_budget serial.
    decision_two_live = _plan(
        serial_peak_bytes=serial,
        ram_budget_bytes=10**12,
        live_available_bytes=serial + reserve + 2 * step,
        max_source_px=100,
        max_bbox_px=100,
        frame_count=2,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
    )
    assert decision_two_live.live_slots == 2
    assert decision_two_live.pool_workers == 2

    decision_one_live = _plan(
        serial_peak_bytes=serial,
        ram_budget_bytes=10**12,
        live_available_bytes=reserve + step,
        max_source_px=100,
        max_bbox_px=100,
        frame_count=2,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
    )
    assert decision_one_live.live_slots == 1
    assert decision_one_live.pool_workers == 0
    assert decision_one_live.reason == "live_budget"


# ---------------------------------------------------------------------------
# Test 3: dispatch passes prefill_chunked=True in both probes
# ---------------------------------------------------------------------------

def test_dispatch_prefill_chunked_true(monkeypatch):
    """Spy on plan_projection_admission calls from dispatch: both probes
    must pass prefill_chunked=True."""
    calls = []

    orig_plan = dispatch_mod.plan_projection_admission

    def spy(**kwargs):
        calls.append(kwargs.get("prefill_chunked"))
        return orig_plan(**kwargs)

    monkeypatch.setattr(dispatch_mod, "plan_projection_admission", spy)
    monkeypatch.setattr(
        dispatch_mod,
        "build_projection_batch",
        lambda **kw: [(0, 0, 0, 0)],
    )

    from zemosaic.core.zegrid.geometry import FrameId, FrameDescriptor, GlobalCanvas
    from astropy.wcs import WCS

    def _make_wcs_header():
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [10.0, 30.0]
        w.wcs.crpix = [256.0, 256.0]
        w.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        w.array_shape = (512, 512)
        return w.to_header(relax=True).tostring()

    canvas_wcs_header = _make_wcs_header()
    canvas = GlobalCanvas(
        canvas_id="test",
        wcs_header=canvas_wcs_header,
        width=512,
        height=512,
        resolution_deg=1.0,
    )

    class _Store:
        def stage(self, index, bbox, rgb, valid):
            pass

    frames = []
    for i in range(2):
        frames.append(FrameDescriptor(
            frame_id=FrameId(f"f{i}"),
            source_path=f"/tmp/f{i}.fits",
            shape_hw=(512, 512),
            wcs_header=_make_wcs_header(),
        ))

    bboxes = [(0, 512, 0, 512), (0, 512, 0, 512)]
    factors = [None, None]

    def live_probe():
        return 10**11

    dispatch_mod.try_build_projection_batch(
        frames=frames,
        bboxes=bboxes,
        relative_factors=factors,
        canvas=canvas,
        store=_Store(),
        serial_peak_bytes=100_000,
        ram_budget_bytes=10**11,
        live_available_bytes_fn=live_probe,
        cpu_slots=16,
        requested_workers=8,
        legacy_worker_limit=8,
    )

    # Both probes passed prefill_chunked=True.
    assert len(calls) == 2, f"expected 2 probe calls, got {len(calls)}"
    assert all(c is True for c in calls), f"calls={calls}"
