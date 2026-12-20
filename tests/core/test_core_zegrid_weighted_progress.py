"""P3 — representative weighted progress, honest units and fallback.

Deterministic pure-model tests plus real Qt producer -> queue -> listener ->
signal -> widget tests. All timing/values are synthetic or explicitly
illustrative; no M45/Windows/RTX measurement is claimed. Display/observability
only: P1 counter, P2 activity, ETA, science and legacy paths stay intact.
"""
from __future__ import annotations

import json
import queue
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic import eta_service as zeta  # noqa: E402
from zemosaic import progress_contract as zprogress  # noqa: E402
from zemosaic import zegrid_weighted_progress as zpw  # noqa: E402
from zemosaic.core.zegrid import cell_status as zcs  # noqa: E402


class _Clock:
    def __init__(self, value=0.0):
        self.value = float(value)

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)
        return self.value


# ---------------------------------------------------------------------------
# Pure helpers / model test utilities
# ---------------------------------------------------------------------------

def _plan(rows):
    return zpw.build_stack_workload_from_rows(rows)


def _model_with_plan(plan, *, gauge_mode="computed", verification=None):
    m = zpw.WeightedProgressModel()
    m.apply_fact({"kind": "run_start"})
    m.apply_fact({
        "kind": "gauge",
        "mode": gauge_mode,
        "verification_seconds": verification,
    })
    m.apply_fact({"kind": "workload", **plan})
    return m


def _complete(
    plan, *, gauge_mode="computed", verification=None, selection_ready=True
):
    m = _model_with_plan(
        plan, gauge_mode=gauge_mode, verification=verification
    )
    # Simulate an initial cost-selection attempt on a complete context: empty
    # priors explicitly mean "no compatible history" -> relative fallback.
    m.set_priors({}, 0, selection_ready=selection_ready)
    m.observe_stage("zegrid:setup", 1.0, 0)
    m.observe_stage("zegrid:layout", 1.0, 1)
    m.observe_stage("zegrid:gauge", 1.0, 2)
    m.observe_stage("zegrid:per_cell_stack", 0.0, 3)
    return m


def _priors_all(
    setup=10.0, layout=10.0, gauge=10.0, stack=100.0, assembly=20.0,
    finalize=20.0,
):
    return {
        "zegrid:setup": float(setup),
        "zegrid:layout": float(layout),
        "zegrid:gauge": float(gauge),
        "zegrid:per_cell_stack": float(stack),
        "zegrid:assembly": float(assembly),
        "zegrid:finalize": float(finalize),
    }


def _compat_record(
    *,
    backend="cpu",
    n_frames=100,
    cell_count=2,
    input_pixels_total=10000,
    stack_work_px=1000,
    canvas_px=5000,
    stage_seconds=None,
):
    seconds = {
        "setup": 1.0,
        "layout": 2.0,
        "gauge": 5.0,
        "per_cell_stack": 50.0,
        "assembly": 3.0,
        "finalize": 1.0,
    }
    if stage_seconds:
        seconds.update(stage_seconds)
    return zeta.build_zegrid_history_record(
        total_duration_s=float(sum(seconds.values())),
        n_frames=int(n_frames),
        cell_count=int(cell_count),
        stage_seconds=seconds,
        backend=backend,
        workload=zeta.build_workload_signature(
            n_frames=int(n_frames),
            cell_count=int(cell_count),
            input_pixels_total=int(input_pixels_total),
            stack_work_px=int(stack_work_px),
            canvas_px=int(canvas_px),
        ),
    )


# ---------------------------------------------------------------------------
# 1. Homogeneous / heterogeneous weighting and N vs N x A
# ---------------------------------------------------------------------------

def test_homogeneous_heterogeneous_weighting_and_n_vs_area():
    # Homogeneous 4-cell grid: every cell weighs the same.
    homogeneous = _plan([
        {"cell_id": f"c{i}", "n": 100, "area": 50} for i in range(4)
    ])
    assert homogeneous["unit"] == zpw.STACK_UNIT_PX
    assert homogeneous["reliable"] is True
    assert homogeneous["total"] == 4 * 100 * 50
    assert set(homogeneous["cells"].values()) == {5000}

    m = _complete(homogeneous)
    m.apply_fact({"kind": "commit", "cell_id": "c0"})
    assert m.evaluate()["stack_percent"] == pytest.approx(25.0)
    m.update_activity_rows([{
        "cell_id": "c1", "state": "RUNNING", "phase": "write",
        "frame_current": 50, "frame_total": 100,
    }])
    # Two-pass proxy: half of the write pass = 0.5 * 0.5 = 0.25 of the cell.
    assert m.evaluate()["stack_percent"] == pytest.approx(31.25)
    m.apply_fact({"kind": "commit", "cell_id": "c1"})
    assert m.evaluate()["stack_percent"] == pytest.approx(50.0)
    # Duplicate commit never cumulates.
    m.apply_fact({"kind": "commit", "cell_id": "c1"})
    assert m.evaluate()["stack_percent"] == pytest.approx(50.0)

    # Heterogeneous grid, equal area: 2679 vs 9450 contributions.
    # These numbers are ILLUSTRATIVE, not measured M45 weights/timings.
    hetero = _plan([
        {"cell_id": "a", "n": 2679, "area": 100},
        {"cell_id": "b", "n": 9450, "area": 100},
    ])
    ha = _complete(hetero)
    ha.apply_fact({"kind": "commit", "cell_id": "a"})
    assert ha.evaluate()["stack_percent"] == pytest.approx(22.0875, abs=0.01)
    assert ha.evaluate()["stack_percent"] != pytest.approx(50.0)

    # N-only fallback (areas unknown) gives the same split at equal area...
    n_only = _plan([
        {"cell_id": "a", "n": 2679, "area": None},
        {"cell_id": "b", "n": 9450, "area": None},
    ])
    assert n_only["unit"] == zpw.STACK_UNIT_CONTRIB
    a_n = _complete(n_only)
    a_n.apply_fact({"kind": "commit", "cell_id": "a"})
    assert a_n.evaluate()["stack_percent"] == pytest.approx(22.0875, abs=0.01)

    # ...but when the first area is halved, N alone is still 22.09 % while
    # N x A becomes 12.41 % (hypothetical area, explicitly synthetic).
    halved = _plan([
        {"cell_id": "a", "n": 2679, "area": 50},
        {"cell_id": "b", "n": 9450, "area": 100},
    ])
    a_ha = _complete(halved)
    a_ha.apply_fact({"kind": "commit", "cell_id": "a"})
    assert a_ha.evaluate()["stack_percent"] == pytest.approx(12.41, abs=0.01)


# ---------------------------------------------------------------------------
# 2. Imported vs calculated gauge (zero computation vs accounted cost)
# ---------------------------------------------------------------------------

def test_gauge_imported_vs_calculated_and_measured_verification_once():
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},
        {"cell_id": "b", "n": 10, "area": 10},
    ])
    priors = _priors_all(gauge=1000.0)

    computed = _complete(plan, gauge_mode="computed")
    computed.set_priors(priors, comparable=1)
    res_computed = computed.evaluate()
    assert res_computed["dimension"] == "seconds"
    # Computed gauge contributes its huge prior share (not a fixed 25 points).
    expected_computed = 100.0 * (10 + 10 + 1000) / (10 + 10 + 1000 + 100 + 20 + 20)

    imported = _complete(plan, gauge_mode="imported", verification=2.0)
    imported.set_priors(priors, comparable=1)
    res_imported = imported.evaluate()
    assert res_imported["dimension"] == "seconds"
    # Imported gauge has ZERO computation cost: the historical 1000 s gauge
    # prior is ignored, only the measured 2 s verification is in the budget.
    expected_imported = 100.0 * (10 + 10 + 2) / (10 + 10 + 2 + 100 + 20 + 20)
    assert res_imported["global_percent"] == pytest.approx(expected_imported, abs=0.05)
    assert res_computed["global_percent"] == pytest.approx(expected_computed, abs=0.05)
    assert res_imported["global_percent"] < res_computed["global_percent"] - 20.0

    # Verification measured once is really part of the seconds denominator.
    imported0 = _complete(plan, gauge_mode="imported", verification=0.0)
    imported0.set_priors(priors, comparable=1)
    assert imported0.evaluate()["global_percent"] != pytest.approx(
        res_imported["global_percent"]
    )
    imported0_expected = 100.0 * (10 + 10 + 0) / (10 + 10 + 0 + 100 + 20 + 20)
    assert imported0.evaluate()["global_percent"] == pytest.approx(
        imported0_expected, abs=0.05
    )

    # Restored behaves like imported; missing verification stays pending.
    restored = _complete(plan, gauge_mode="restored", verification=3.0)
    restored.set_priors(priors, comparable=1)
    assert restored.evaluate()["dimension"] == "seconds"
    assert restored.evaluate()["gauge_mode"] == "restored"

    pending = _complete(plan, gauge_mode="imported", verification=None)
    pending.set_priors(priors, comparable=1)
    res_pending = pending.evaluate()
    assert res_pending["mode"] == "stack_only"
    assert res_pending["global_percent"] is None
    assert res_pending["fallback"] == "gauge_verification_pending"


# ---------------------------------------------------------------------------
# 3. History absent / compatible, no dimension mixing, monotonic rescale
# ---------------------------------------------------------------------------

def test_history_absent_compatible_rescale_monotonic_and_eta_selection():
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},
        {"cell_id": "b", "n": 10, "area": 10},
    ])
    m = _complete(plan)
    # No comparable history: explicit relative work-unit fallback, not seconds.
    no_hist = m.evaluate()
    assert no_hist["dimension"] == "relative"
    assert no_hist["fallback"] == "relative_no_history"
    assert no_hist["global_percent"] is not None
    floor_before = no_hist["global_percent"]

    # Partial priors (finalize missing) must NOT mix seconds and relative.
    partial = _priors_all()
    partial.pop("zegrid:finalize")
    m.set_priors(partial, comparable=1)
    assert m.evaluate()["dimension"] == "relative"

    # Complete compatible priors switch to the seconds dimension.
    m.set_priors(_priors_all(gauge=1000.0), comparable=1)
    with_hist = m.evaluate()
    assert with_hist["dimension"] == "seconds"
    # Relative -> seconds recalibration is explicitly allowed; no relative
    # floor may freeze the seconds result.
    assert with_hist["global_percent"] != pytest.approx(floor_before)

    # Rescaling to much larger future phase costs cannot regress the display:
    # monotonic floor holds even when the raw recalibrated share drops.
    before = with_hist["global_percent"]
    m.set_priors(_priors_all(gauge=10.0, stack=100000.0), comparable=1)
    after = m.evaluate()["global_percent"]
    assert after >= before - 1e-9
    assert after <= zpw.TERMINAL_CAP_PCT

    # eta_service priors fail closed: compatible v3 record accepted; backend
    # mismatch / legacy v1 / incomplete v2 rejected.
    ctx = {
        "backend": "cpu",
        "n_frames": 100,
        "cell_count": 2,
        "input_pixels_total": 10000,
        "stack_work_px": 1000,
        "canvas_px": 5000,
    }
    compatible = _compat_record(
        backend="cpu", n_frames=100, cell_count=2,
        input_pixels_total=10000, stack_work_px=1000, canvas_px=5000,
    )
    priors, comparable = zeta.select_zegrid_priors(
        [compatible],
        backend=ctx["backend"],
        workload=zeta.build_workload_signature(
            n_frames=ctx["n_frames"], cell_count=ctx["cell_count"],
            input_pixels_total=ctx["input_pixels_total"],
            stack_work_px=ctx["stack_work_px"], canvas_px=ctx["canvas_px"],
        ),
    )
    assert comparable == 1
    assert set(priors) == set(zpw.ZEGRID_STAGE_ORDER)
    bad_backend = _compat_record(
        backend="gpu", n_frames=100, cell_count=2,
        input_pixels_total=10000, stack_work_px=1000, canvas_px=5000,
    )
    priors_bad, comp_bad = zeta.select_zegrid_priors(
        [bad_backend], backend="cpu",
        workload=zeta.build_workload_signature(
            n_frames=100, cell_count=2, input_pixels_total=10000,
            stack_work_px=1000, canvas_px=5000,
        ),
    )
    assert (priors_bad, comp_bad) == ({}, 0)
    v1 = {
        "mode": "zegrid", "duration_s": 50.0, "n_frames": 100,
        "cell_count": 2, "stage_seconds": {"setup": 1.0},
    }
    assert zeta.select_zegrid_priors(
        [v1], backend="cpu",
        workload=zeta.build_workload_signature(
            n_frames=100, cell_count=2, input_pixels_total=10000,
            stack_work_px=1000, canvas_px=5000,
        ),
    ) == ({}, 0)


# ---------------------------------------------------------------------------
# 4. Partial / sparse resume with true IDs and no pseudo-stack commit
# ---------------------------------------------------------------------------

def test_partial_resume_sparse_true_ids_no_offset_and_unknown_attribution():
    # Sparse non-prefix base: cells a and c validated out of a,b,c,d order.
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},   # 100
        {"cell_id": "b", "n": 20, "area": 10},   # 200
        {"cell_id": "c", "n": 30, "area": 10},   # 300
        {"cell_id": "d", "n": 40, "area": 10},   # 400
    ])
    m = _complete(plan)
    m.apply_fact({"kind": "validated_base", "cell_ids": ["c", "a"]})
    assert m.validated_ids == frozenset({"a", "c"})
    res = m.evaluate()
    assert res["stack_fraction"] == pytest.approx(400.0 / 1000.0)
    assert res["stack_percent"] == pytest.approx(40.0)

    # The resume's _stack_report(0, pending[0]) stage event is NOT a commit:
    # observing the per-cell stack phase must not change the weighted fraction.
    m.observe_stage("zegrid:per_cell_stack", 0.0, 3, now=4.0)
    assert m.validated_ids == frozenset({"a", "c"})
    assert m.evaluate()["stack_fraction"] == pytest.approx(0.4)

    m.apply_fact({"kind": "commit", "cell_id": "d"})
    assert m.evaluate()["stack_fraction"] == pytest.approx(0.8)
    # Duplicate / repeated commit of b after retry stays unique.
    m.apply_fact({"kind": "commit", "cell_id": "b"})
    m.apply_fact({"kind": "commit", "cell_id": "b"})
    assert m.validated_ids == frozenset({"a", "b", "c", "d"})
    assert m.evaluate()["stack_fraction"] == pytest.approx(1.0)
    # Pre-terminal display cap prevents a rounded 100 % before success.
    assert m.evaluate()["stack_percent"] == pytest.approx(zpw.TERMINAL_CAP_PCT)

    # Unknown attributed ID is explicit fallback, never credited/invented.
    m2 = _complete(plan)
    m2.apply_fact({"kind": "validated_base", "cell_ids": ["a", "ghost"]})
    assert m2.validated_ids == frozenset({"a"})
    res2 = m2.evaluate()
    assert res2["fallback"] == "attribution_unreliable"
    assert res2["mode"] == "stack_only"
    assert res2["stack_percent"] == pytest.approx(10.0)

    # Facts arriving before the workload plan are pending, not invented; once
    # the reliable plan arrives they apply by true ID exactly once.
    m3 = zpw.WeightedProgressModel()
    m3.apply_fact({"kind": "run_start"})
    m3.apply_fact({"kind": "validated_base", "cell_ids": ["a", "c"]})
    m3.apply_fact({"kind": "commit", "cell_id": "d"})
    assert m3.evaluate()["stack_percent"] is None
    m3.apply_fact({"kind": "gauge", "mode": "computed"})
    m3.apply_fact({"kind": "workload", **plan})
    assert m3.validated_ids == frozenset({"a", "c", "d"})
    assert m3.evaluate()["stack_fraction"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# 5. Very long cell: measured activity partial, capped before validation
# ---------------------------------------------------------------------------

def test_very_long_cell_activity_proxy_partial_cap_and_commit_replacement():
    plan = _plan([
        {"cell_id": "long", "n": 9000, "area": 100},   # 900000
        {"cell_id": "short", "n": 100, "area": 100},   # 10000
    ])
    m = _complete(plan)
    m.observe_stage("zegrid:per_cell_stack", 0.0, 3, now=3.0)
    total_weight = 910000.0
    long_weight_fraction = 900000.0 / total_weight

    def _row(**fields):
        row = {
            "cell_id": "long", "state": "RUNNING",
            "attempt": 1, "sample_seq": fields.pop("sample_seq"),
            "extent_current": 1, "extent_total": 1,
        }
        row.update(fields)
        return row

    # A1 extent STARTED before any contribution: 0 credit, never 99 %.
    m.update_activity_rows([_row(
        phase="write", sample_seq=1,
    )])
    assert m.stack_fraction() == pytest.approx(0.0)
    assert m.evaluate()["stack_percent"] == pytest.approx(0.0)
    # Partial write 4000/9000: only the preparation/write pass moves,
    # contributing 0.5 * (4000/9000) of that cell.
    m.update_activity_rows([_row(
        phase="write", sample_seq=2,
        frame=[4000, 9000],
    )])
    expected_partial = (
        long_weight_fraction * 0.5 * (4000.0 / 9000.0)
    )
    assert m.stack_fraction() == pytest.approx(expected_partial, rel=1e-4)
    # End of writing is NOT the whole cell: write pass = 1.0, combined = 0.5.
    m.update_activity_rows([_row(
        phase="write", sample_seq=3,
        frame=[9000, 9000],
    )])
    write_done = long_weight_fraction * 0.5
    assert m.stack_fraction() == pytest.approx(write_done)
    assert m.evaluate()["stack_percent"] < 99.0
    # Reduction block 1/20 STARTED (no micro metric): still 0.5 of the cell.
    m.update_activity_rows([_row(
        phase="reduce", sample_seq=4,
        block=[1, 20],
    )])
    assert m.stack_fraction() == pytest.approx(write_done)
    # Micro blocks completed within block 1 (3/5): ((0)+0.6)/20 reduction pass.
    m.update_activity_rows([_row(
        phase="reduce", sample_seq=5,
        block=[1, 20],
        micro_block_current=3, micro_block_total=5,
    )])
    reduce_frac = (0.0 + 3.0 / 5.0) / 20.0
    expected_b1 = long_weight_fraction * (
        zpw.WRITE_PASS_SHARE * 1.0
        + zpw.REDUCE_PASS_SHARE * reduce_frac
    )
    assert m.stack_fraction() == pytest.approx(expected_b1)
    # Block 2 STARTED proves block 1 completed: (1+0)/20 > previous.
    m.update_activity_rows([_row(
        phase="reduce", sample_seq=6,
        block=[2, 20],
    )])
    reduce_frac_b2 = 1.0 / 20.0
    expected_b2 = long_weight_fraction * (
        zpw.WRITE_PASS_SHARE * 1.0
        + zpw.REDUCE_PASS_SHARE * reduce_frac_b2
    )
    assert m.stack_fraction() == pytest.approx(expected_b2)
    assert expected_b2 > expected_b1
    # Final reduction block with micro complete: reduction pass reaches 1.0,
    # combined caps strictly below 1 until the validated commit.
    m.update_activity_rows([_row(
        phase="reduce", sample_seq=7,
        block=[20, 20],
        micro_block_current=5, micro_block_total=5,
    )])
    assert m.stack_fraction() == pytest.approx(long_weight_fraction * 0.99)
    assert m.evaluate()["stack_percent"] < 99.0
    # Finalize keeps the proven fraction (no invented metric).
    proven = m.stack_fraction()
    m.update_activity_rows([_row(
        phase="finalize", sample_seq=8,
    )])
    assert m.stack_fraction() == pytest.approx(proven)
    # Commit replaces activity (no double count).
    m.apply_fact({"kind": "commit", "cell_id": "long"})
    assert m.stack_fraction() == pytest.approx(900000.0 / 910000.0)
    assert m.evaluate()["stack_percent"] < 99.0


# ---------------------------------------------------------------------------
# 6. Retry / duplicate / replacement / terminal immutability
# ---------------------------------------------------------------------------

def test_retry_no_cumulation_and_terminal_success_fail_cancel_immutability():
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},
        {"cell_id": "b", "n": 10, "area": 10},
    ])
    m = _complete(plan)
    m.apply_fact({"kind": "commit", "cell_id": "a"})
    m.update_activity_rows([{
        "cell_id": "b", "state": "RUNNING", "phase": "write",
        "frame_current": 50, "frame_total": 100,
        "attempt": 1, "sample_seq": 5,
    }])
    # Two-pass proxy: write half credits 0.5 * 0.5 = 0.25 of cell b.
    assert m.stack_fraction() == pytest.approx(0.625)
    # Retry (new attempt) starts from the new measured fraction; old attempt
    # credit is NOT cumulated.
    m.update_activity_rows([{
        "cell_id": "b", "state": "RUNNING", "phase": "write",
        "frame_current": 10, "frame_total": 100,
        "attempt": 2, "sample_seq": 1,
    }])
    assert m.stack_fraction() == pytest.approx(0.525)
    # Stale older attempt cannot resurrect the lost credit.
    m.update_activity_rows([{
        "cell_id": "b", "state": "RUNNING", "phase": "write",
        "frame_current": 50, "frame_total": 100,
        "attempt": 1, "sample_seq": 6,
    }])
    assert m.stack_fraction() == pytest.approx(0.525)
    # Commit of the retried cell credits it exactly once.
    m.apply_fact({"kind": "commit", "cell_id": "b"})
    assert m.stack_fraction() == pytest.approx(1.0)
    m.apply_fact({"kind": "commit", "cell_id": "b"})
    assert m.stack_fraction() == pytest.approx(1.0)

    # Pre-terminal cap on global progress even when all stage fractions = 1.
    m.observe_stage("zegrid:assembly", 1.0, 4, now=5.0)
    m.observe_stage("zegrid:finalize", 1.0, 5, now=6.0)
    m.set_priors(_priors_all(), comparable=1)
    pre = m.evaluate()
    assert pre["global_percent"] <= zpw.TERMINAL_CAP_PCT
    assert pre["global_percent"] == pytest.approx(zpw.TERMINAL_CAP_PCT)
    # Explicit success is the ONLY path to 100.
    m.mark_terminal("success")
    done = m.evaluate()
    assert done["global_percent"] == 100.0
    assert done["terminal"] == "success"
    # Late events cannot change success.
    m.apply_fact({"kind": "commit", "cell_id": "a"})
    m.observe_stage("zegrid:per_cell_stack", 0.0, 3, now=7.0)
    assert m.evaluate()["global_percent"] == 100.0

    # Failure freezes the displayed value and ignores later events/success.
    mf = _complete(plan)
    mf.apply_fact({"kind": "commit", "cell_id": "a"})
    mf.evaluate()
    mf.mark_terminal("fail")
    frozen = mf.evaluate()
    assert frozen["terminal"] == "fail"
    assert frozen["global_percent"] < 100.0
    mf.apply_fact({"kind": "commit", "cell_id": "b"})
    mf.observe_stage("zegrid:assembly", 1.0, 4, now=9.0)
    mf.update_activity_rows([{
        "cell_id": "b", "state": "RUNNING", "phase": "write",
        "frame_current": 100, "frame_total": 100,
    }])
    mf.mark_terminal("success")
    after = mf.evaluate()
    assert after["terminal"] == "fail"
    assert after["global_percent"] == pytest.approx(frozen["global_percent"])
    assert after["global_percent"] < 100.0

    # Cancellation is likewise immutable and never reaches 100.
    mc = _complete(plan)
    mc.evaluate()
    mc.mark_terminal("cancel")
    cancel_snap = mc.evaluate()
    mc.apply_fact({"kind": "commit", "cell_id": "a"})
    mc.mark_terminal("success")
    assert mc.evaluate()["terminal"] == "cancel"
    assert mc.evaluate()["global_percent"] == pytest.approx(
        cancel_snap["global_percent"]
    )
    assert mc.evaluate()["global_percent"] < 100.0


# ---------------------------------------------------------------------------
# 7. Workload limits / explicit fallbacks (areas, unknown, zero, malformed)
# ---------------------------------------------------------------------------

def test_workload_fallbacks_incomplete_areas_unknown_zero_and_malformed():
    # Incomplete areas with all N/IDs known -> explicit N for the WHOLE stack.
    partial_areas = _plan([
        {"cell_id": "a", "n": 10, "area": 100},
        {"cell_id": "b", "n": 20, "area": None},
    ])
    assert partial_areas["unit"] == zpw.STACK_UNIT_CONTRIB
    assert partial_areas["fallback"] == "areas_incomplete"
    assert partial_areas["reliable"] is True
    assert partial_areas["cells"] == {"a": 10, "b": 20}
    m = _complete(partial_areas)
    m.apply_fact({"kind": "commit", "cell_id": "a"})
    res = m.evaluate()
    assert res["stack_percent"] == pytest.approx(100.0 * 10 / 30)
    assert res["fallback"] == "areas_incomplete"

    # Unknown N / missing identity / duplicate ID -> no division, waiting.
    unknown = _plan([
        {"cell_id": "a", "n": None, "area": 100},
        {"cell_id": "b", "n": 20, "area": 100},
    ])
    assert unknown["reliable"] is False
    assert unknown["reason"] == "identity_or_contributions_unknown"
    assert unknown["cells"] == {}
    mu = _complete(unknown)
    res_u = mu.evaluate()
    assert res_u["mode"] == "pending"
    assert res_u["stack_percent"] is None
    assert res_u["global_percent"] is None
    assert res_u["fallback"] == "identity_or_contributions_unknown"
    dup = _plan([
        {"cell_id": "a", "n": 10, "area": 100},
        {"cell_id": "a", "n": 20, "area": 100},
    ])
    assert dup["reliable"] is False

    # N=0 known: zero pixel work for that cell, total still positive for other;
    # P1 can count the validated zero-work cell separately without division.
    zero_one = _plan([
        {"cell_id": "z", "n": 0, "area": 100},
        {"cell_id": "w", "n": 10, "area": 100},
    ])
    assert zero_one["reliable"] is True
    assert zero_one["counts"]["zero_work"] == 1
    assert zero_one["cells"]["z"] == 0
    mz = _complete(zero_one)
    mz.apply_fact({"kind": "commit", "cell_id": "z"})
    assert mz.evaluate()["validated_count"] == 1
    assert mz.evaluate()["stack_percent"] == pytest.approx(0.0)
    mz.apply_fact({"kind": "commit", "cell_id": "w"})
    assert mz.evaluate()["stack_percent"] == pytest.approx(zpw.TERMINAL_CAP_PCT)
    zero_all = _plan([
        {"cell_id": "z1", "n": 0, "area": 100},
        {"cell_id": "z2", "n": 0, "area": 100},
    ])
    assert zero_all["reliable"] is False
    assert zero_all["reason"] == "zero_total"
    mza = _complete(zero_all)
    assert mza.evaluate()["mode"] == "pending"
    assert mza.evaluate()["fallback"] == "zero_total"

    # Malformed / conflicting workload payloads stay visible; no mixed units.
    mm = zpw.WeightedProgressModel()
    mm.apply_fact({"kind": "run_start"})
    mm.apply_fact({"kind": "workload", "unit": "canvas_px", "reliable": True,
                   "cells": {"a": 1}, "total": 1})
    assert mm.evaluate()["mode"] == "pending"
    assert mm.evaluate()["fallback"] == "invalid_workload"
    good = _plan([{"cell_id": "a", "n": 1, "area": 100},
                  {"cell_id": "b", "n": 1, "area": 100}])
    mc = _complete(good)
    mc.apply_fact({"kind": "workload", "unit": good["unit"],
                   "reliable": True, "cells": {"a": 1}, "total": 1})
    assert mc.evaluate()["fallback"] == "plan_conflict"
    # A unit mismatch (N values pretending to be px) is rejected outright.
    mb = _complete(good)
    mb.apply_fact({"kind": "workload", "unit": zpw.STACK_UNIT_PX,
                   "reliable": True, "total": 999999,
                   "cells": {"a": 1, "b": 1}})
    assert mb.evaluate()["fallback"] == "invalid_workload"
    assert mb.workload["unit"] == good["unit"]


# ---------------------------------------------------------------------------
# 8. Before/after trace on reduced, illustrative M45-like data
# ---------------------------------------------------------------------------

def test_reduced_m45_illustrative_trace_before_after_with_hypotheses():
    """ILLUSTRATIVE trace only — NOT an M45 measurement or timing.

    Hypotheses: two cells of equal real patch area; contributor counts 2679 and
    9450 (illustrative reduced data); computed gauge with comparable history;
    synthetic phase costs; intra-cell activity uses the explicit two-pass
    contribution-pixel proxy (write = 50 %, reduction = 50 %). The trace
    demonstrates before/after behaviour, not qualified performance.
    """
    plan = _plan([
        {"cell_id": "r0000c0000", "n": 2679, "area": 100},
        {"cell_id": "r0000c0001", "n": 9450, "area": 100},
    ])
    m = _complete(plan)
    priors = _priors_all(gauge=20.0, stack=200.0)
    m.set_priors(priors, comparable=1)
    before = m.evaluate()
    assert before["dimension"] == "seconds"
    # Before any validated cell: only completed phases credited, stack 0.
    assert before["stack_percent"] == pytest.approx(0.0)
    assert before["global_percent"] < 45.0

    # After the first (smaller) cell validated: weighted 22.09 % of stack.
    m.apply_fact({"kind": "commit", "cell_id": "r0000c0000"})
    after_one = m.evaluate()
    assert after_one["stack_percent"] == pytest.approx(22.09, abs=0.01)
    # While the large cell writes half its 9450 contributions, observed work
    # contributes only through the two-pass proxy (0.5 of the write pass, not a
    # cell count and not the whole cell).
    m.update_activity_rows([{
        "cell_id": "r0000c0001", "state": "RUNNING", "phase": "write",
        "frame_current": 4725, "frame_total": 9450,
        "attempt": 1, "sample_seq": 1,
    }])
    mid = m.evaluate()
    expected_mid = after_one["stack_percent"] + (77.91 * 0.25)
    assert mid["stack_percent"] == pytest.approx(expected_mid, abs=0.05)
    assert mid["stack_percent"] > after_one["stack_percent"]
    # After the large cell validates, stack reaches the pre-terminal cap only;
    # assembly/finalize remain budgeted in the global percent.
    m.apply_fact({"kind": "commit", "cell_id": "r0000c0001"})
    after_both = m.evaluate()
    assert after_both["stack_percent"] == pytest.approx(zpw.TERMINAL_CAP_PCT)
    assert after_both["global_percent"] < zpw.TERMINAL_CAP_PCT
    assert after_both["global_percent"] >= mid["global_percent"]


# ---------------------------------------------------------------------------
# 8b. Streaming tiles, cache isolation, two-pass interleaved bands
# ---------------------------------------------------------------------------

def test_streaming_tile_two_pass_interleaved_and_cache_not_whole_work():
    plan = _plan([{"cell_id": "a", "n": 100, "area": 100}])
    m = _complete(plan)
    # Cache alone (even tile 1/1) never credits stack work.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "cache",
        "tile": [0, 1], "attempt": 1, "sample_seq": 1,
    }])
    assert m.stack_fraction() == pytest.approx(0.0)
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "cache",
        "tile": [1, 1], "attempt": 1, "sample_seq": 2,
    }])
    assert m.stack_fraction() == pytest.approx(0.0)
    # Streaming tile 1/2 STARTED (no frames): 0 credit for current tile.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "write",
        "tile": [1, 2], "attempt": 1, "sample_seq": 3,
    }])
    assert m.stack_fraction() == pytest.approx(0.0)
    # Write half of tile 1: write pass = 0.5/2 = 0.25, combined 0.125.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "write",
        "tile": [1, 2], "frame": [50, 100],
        "attempt": 1, "sample_seq": 4,
    }])
    assert m.stack_fraction() == pytest.approx(0.125)
    # Write tile 1 complete: write pass 0.5, combined 0.25.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "write",
        "tile": [1, 2], "frame": [100, 100],
        "attempt": 1, "sample_seq": 5,
    }])
    assert m.stack_fraction() == pytest.approx(0.25)
    # Reduce tile 1 started without block counters: write proof 0.5, r=0.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "reduce",
        "tile": [1, 2], "attempt": 1, "sample_seq": 6,
    }])
    assert m.stack_fraction() == pytest.approx(0.25)
    # Streaming block counters count COMPLETED blocks within the tile.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "reduce",
        "tile": [1, 2], "block": [1, 4],
        "attempt": 1, "sample_seq": 7,
    }])
    assert m.stack_fraction() == pytest.approx(0.3125)
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "reduce",
        "tile": [1, 2], "block": [4, 4],
        "attempt": 1, "sample_seq": 8,
    }])
    assert m.stack_fraction() == pytest.approx(0.5)
    # Tile 2 write started: completed tile 1 is proven 0.5/0.5; tile 2
    # started with no frames adds nothing.
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "write",
        "tile": [2, 2], "attempt": 1, "sample_seq": 9,
    }])
    assert m.stack_fraction() == pytest.approx(0.5)
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "write",
        "tile": [2, 2], "frame": [100, 100],
        "attempt": 1, "sample_seq": 10,
    }])
    assert m.stack_fraction() == pytest.approx(0.75)
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "reduce",
        "tile": [2, 2], "block": [1, 4],
        "attempt": 1, "sample_seq": 11,
    }])
    assert m.stack_fraction() == pytest.approx(0.8125)
    m.update_activity_rows([{
        "cell_id": "a", "state": "RUNNING", "phase": "reduce",
        "tile": [2, 2], "block": [4, 4],
        "attempt": 1, "sample_seq": 12,
    }])
    assert m.stack_fraction() == pytest.approx(zpw.ACTIVE_FRACTION_CAP)


def test_a1_multi_extent_interleaved_bands_keep_passes_separate():
    plan = _plan([{"cell_id": "a", "n": 10, "area": 10}])
    m = _complete(plan)
    rows = []

    def push(**fields):
        rows.append({
            "cell_id": "a", "state": "RUNNING",
            "attempt": 1, "sample_seq": int(fields.pop("sample_seq")),
        })
        rows[-1].update(fields)
        m.update_activity_rows([rows[-1]])

    # Two extents, ten global reduction blocks (A1 numbering).
    push(phase="write", extent_current=1, extent_total=2, sample_seq=1)
    assert m.stack_fraction() == pytest.approx(0.0)
    push(phase="write", extent_current=1, extent_total=2,
         frame=[10, 10], sample_seq=2)
    expected_w1 = 0.5 * ((0 + 1.0) / 2.0)
    assert m.stack_fraction() == pytest.approx(expected_w1)
    # Reduce extent 1: proves write extent 1 done; global block 1 started.
    push(phase="reduce", extent_current=1, extent_total=2,
         block=[1, 10], sample_seq=3)
    assert m.stack_fraction() == pytest.approx(0.5 * (1.0 / 2.0))
    # Block 1 micro complete => (0+1)/10 reduction pass; write stays 1/2.
    push(phase="reduce", extent_current=1, extent_total=2,
         block=[1, 10], micro_block_current=2, micro_block_total=2,
         sample_seq=4)
    expected_mid = 0.5 * (1.0 / 2.0) + 0.5 * (1.0 / 10.0)
    assert m.stack_fraction() == pytest.approx(expected_mid)
    # Extent 2 write band: previous reduction credit is preserved separately
    # while write pass moves to extent 2.
    push(phase="write", extent_current=2, extent_total=2, sample_seq=5)
    expected_band = 0.5 * (1.0 / 2.0) + 0.5 * (1.0 / 10.0)
    assert m.stack_fraction() == pytest.approx(expected_band)
    push(phase="write", extent_current=2, extent_total=2,
         frame=[5, 10], sample_seq=6)
    w2 = (1.0 + 0.5) / 2.0
    expected_w2 = 0.5 * w2 + 0.5 * (1.0 / 10.0)
    assert m.stack_fraction() == pytest.approx(expected_w2)
    # Extent 2 reduction continues global blocks (block 5 started).
    push(phase="reduce", extent_current=2, extent_total=2,
         block=[5, 10], sample_seq=7)
    expected_r5 = 0.5 * 1.0 + 0.5 * (4.0 / 10.0)
    assert m.stack_fraction() == pytest.approx(expected_r5)
    assert expected_r5 >= expected_w2


# ---------------------------------------------------------------------------
# 8c. Attempt/generation reset (exact attempt4 seq90 -> attempt5 seq1..3)
# ---------------------------------------------------------------------------

def test_attempt5_sequence_reset_after_attempt4_seq90_and_generation_shrink():
    plan = _plan([{"cell_id": "a", "n": 9450, "area": 100}])
    m = _complete(plan)

    def row(**fields):
        out = {
            "cell_id": "a", "state": "RUNNING", "phase": "write",
            "frame_total": 100, "generation": 0,
        }
        out.update(fields)
        return out

    def raw_pct():
        return float(m.evaluate()["stack_percent"])

    m.update_activity_rows([row(
        attempt=4, sample_seq=90, frame_current=50,
    )])
    # Plain write half: 0.5 * 0.5 = 0.25 of the single cell.
    assert m.stack_fraction() == pytest.approx(0.25)
    raw_attempt4 = raw_pct()
    floor4 = float(m.evaluate()["global_percent"])
    assert floor4 > 0.0

    # attempt5 sequence restarts at 1: seq 1,2,3 are all accepted.
    for seq, cur in ((1, 1), (2, 30), (3, 60)):
        m.update_activity_rows([row(
            attempt=5, sample_seq=seq, frame_current=cur,
        )])
        expected = 0.5 * (cur / 100.0)
        assert m.stack_fraction() == pytest.approx(expected)
        assert raw_pct() == pytest.approx(expected * 100.0)
        # Distinguish raw stack fraction from the monotonic UI global floor.
        assert m.evaluate()["global_percent"] >= floor4 - 1e-9
    assert raw_pct() == pytest.approx(30.0)
    # Stale attempt4 (even with high sequence) is rejected.
    m.update_activity_rows([row(
        attempt=4, sample_seq=91, frame_current=90,
    )])
    assert m.stack_fraction() == pytest.approx(0.30)

    # Generation shrink (new generation): reset active credit and sequence.
    m.update_activity_rows([row(
        attempt=5, sample_seq=1, frame_current=10, generation=1,
    )])
    assert m.stack_fraction() == pytest.approx(0.05)
    # Late old generation and late old attempt are both ignored.
    m.update_activity_rows([row(
        attempt=5, sample_seq=2, frame_current=60, generation=0,
    )])
    assert m.stack_fraction() == pytest.approx(0.05)
    m.update_activity_rows([row(
        attempt=4, sample_seq=99, frame_current=80, generation=1,
    )])
    assert m.stack_fraction() == pytest.approx(0.05)
    # New generation legitimate seq2 progresses normally.
    m.update_activity_rows([row(
        attempt=5, sample_seq=2, frame_current=20, generation=1,
    )])
    assert m.stack_fraction() == pytest.approx(0.10)


def test_generation_priority_reset_with_lower_attempt_and_stale_generation():
    """R2: freshness order generation > attempt > sequence.

    Injected contract case (not an M45 claim): a higher generation starts its
    OWN attempt/sequence/pass bounds even when its attempt number is lower.
    """
    plan = _plan([{"cell_id": "a", "n": 10, "area": 10}])
    m = _complete(plan)

    def row(gen, attempt, seq, cur):
        return {
            "cell_id": "a", "state": "RUNNING", "phase": "write",
            "extent_current": 1, "extent_total": 1,
            "frame_current": cur, "frame_total": 100,
            "generation": gen, "attempt": attempt, "sample_seq": seq,
        }

    # gen0 / attempt5 / seq90 frame10 => write half 0.05.
    m.update_activity_rows([row(0, 5, 90, 10)])
    assert m.stack_fraction() == pytest.approx(0.05)
    # gen1 / attempt1 seq1 (LOWER attempt) resets bounds/credit: frame20.
    m.update_activity_rows([row(1, 1, 1, 20)])
    assert m.stack_fraction() == pytest.approx(0.10)
    # Same new generation/attempt seq2 progresses: frame80.
    m.update_activity_rows([row(1, 1, 2, 80)])
    assert m.stack_fraction() == pytest.approx(0.40)
    # Old generation rejected even with much higher attempt/sequence.
    m.update_activity_rows([row(0, 99, 99, 90)])
    assert m.stack_fraction() == pytest.approx(0.40)
    # Stale lower sequence in the new generation is rejected.
    m.update_activity_rows([row(1, 1, 1, 1)])
    assert m.stack_fraction() == pytest.approx(0.40)


# ---------------------------------------------------------------------------
# 8d. Initial cost-selection gate (C) and per-dimension monotonic floors
# ---------------------------------------------------------------------------

def test_initial_cost_selection_gate_prevents_relative_floor_blocking_seconds():
    plan = _plan([{"cell_id": "a", "n": 9450, "area": 100}])
    m = _model_with_plan(
        plan, gauge_mode="imported", verification=1.0
    )
    m.observe_stage("zegrid:setup", 1.0, 0)
    m.observe_stage("zegrid:layout", 1.0, 1)
    m.observe_stage("zegrid:gauge", 1.0, 2)
    m.observe_stage("zegrid:per_cell_stack", 0.0, 3)
    # Before the initial selection on a complete context: NO global published.
    pending = m.evaluate()
    assert pending["mode"] == "stack_only"
    assert pending["fallback"] == "cost_selection_pending"
    assert pending["global_percent"] is None
    # Selection arrives in seconds: exact result, never the 14.0625 relative
    # value (costs: setup10 layout10 gauge verif1 stack100000 assembly20 fin20,
    # fractions setup/layout/gauge=1, raw = 21 / 100061 * 100).
    m.set_priors(
        _priors_all(stack=100000.0), 1, selection_ready=True
    )
    res = m.evaluate()
    assert res["dimension"] == "seconds"
    expected_seconds = 100.0 * (10.0 + 10.0 + 1.0) / (
        10.0 + 10.0 + 1.0 + 100000.0 + 20.0 + 20.0
    )
    assert expected_seconds == pytest.approx(0.020987, abs=1e-6)
    assert res["global_percent"] == pytest.approx(expected_seconds, abs=1e-6)

    # Once a global percent IS published, the single global floor applies
    # across ALL dimensions: relative -> seconds must never regress.
    m2 = _model_with_plan(
        plan, gauge_mode="imported", verification=1.0
    )
    m2.set_priors({}, 0, selection_ready=True)
    m2.observe_stage("zegrid:setup", 1.0, 0)
    m2.observe_stage("zegrid:layout", 1.0, 1)
    m2.observe_stage("zegrid:gauge", 1.0, 2)
    m2.observe_stage("zegrid:per_cell_stack", 0.0, 3)
    rel = m2.evaluate()
    assert rel["dimension"] == "relative"
    assert rel["global_percent"] == pytest.approx(14.0625, abs=1e-4)
    m2.set_priors(
        _priors_all(stack=100000.0), 1, selection_ready=True
    )
    sec = m2.evaluate()
    assert sec["dimension"] == "seconds"
    assert sec["global_percent"] >= rel["global_percent"] - 1e-9
    assert sec["global_percent"] == pytest.approx(
        rel["global_percent"], abs=1e-6
    )
    # Inside the seconds dimension, a further recalibration stays monotonic
    # (and a later higher raw value may raise the floor).
    m2.set_priors(
        _priors_all(stack=100000.0, gauge=100.0), 1, selection_ready=True
    )
    assert m2.evaluate()["global_percent"] >= sec["global_percent"]
    # Reset (new run) clears the cross-dimension floor.
    m2.reset()
    m2.apply_fact({"kind": "run_start"})
    m2.apply_fact({"kind": "gauge", "mode": "imported",
                   "verification_seconds": 1.0})
    m2.apply_fact({"kind": "workload", **plan})
    m2.observe_stage("zegrid:setup", 1.0, 0)
    m2.observe_stage("zegrid:layout", 1.0, 1)
    m2.observe_stage("zegrid:gauge", 1.0, 2)
    m2.observe_stage("zegrid:per_cell_stack", 0.0, 3)
    m2.set_priors(
        _priors_all(stack=100000.0), 1, selection_ready=True
    )
    assert m2.evaluate()["global_percent"] == pytest.approx(
        expected_seconds, abs=1e-6
    )


def test_contract_disabled_returns_legacy_and_ignores_p3_facts():
    plan = _plan([{"cell_id": "a", "n": 10, "area": 10}])
    m = _complete(plan)
    assert m.active is True
    assert m.apply_fact({"kind": "contract", "available": False}) is True
    assert m.active is False
    assert m.contract_disabled is True
    # Future P3 facts/commits cannot re-activate or credit in this run.
    assert m.apply_fact({"kind": "commit", "cell_id": "a"}) is False
    assert m.apply_fact({"kind": "run_start"}) is False
    assert m.active is False
    assert m.validated_ids == frozenset()
    assert m.evaluate()["active"] is False
    # A fresh run resets the gate.
    m.reset()
    m.apply_fact({"kind": "run_start"})
    assert m.active is True
    assert m.contract_disabled is False


# ---------------------------------------------------------------------------
# Qt chain helpers
# ---------------------------------------------------------------------------

def _new_window(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import zemosaic.zemosaic_config as zconfig_mod
    import zemosaic.zemosaic_gui_qt as gui
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zconfig_mod, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    return gui.ZeMosaicQtMainWindow(), gui


class _QtChain:
    def __init__(self, window, gui):
        self.window = window
        self.gui = gui
        cycle = window.worker_controller.begin_listener_cycle()
        window._active_run_is_zegrid = True
        window._set_processing_state(True)
        window._bind_progress_cycle(cycle)
        self.queue: "queue.Queue" = queue.Queue()
        self.listener = gui._WorkerQueueListener(
            self.queue, lambda: False, cycle_id=cycle
        )
        self.listener.payload_received.connect(
            window.worker_controller._handle_payload
        )

    def flush(self):
        self.listener._drain_remaining()

    def feed(self, payload):
        self.queue.put(payload)
        self.flush()

    def fact(self, payload):
        self.feed(("ZEGRID_PROGRESS_FACT", None, "INFO", dict(payload)))

    def stage(self, stage_id, current, total):
        self.feed(("STAGE_PROGRESS", stage_id, int(current), {"total": int(total)}))

    def activity(self, payload):
        self.feed(("ZEGRID_LIVE_ACTIVITY", None, "INFO", dict(payload)))

    def log_eta_context(self, ctx):
        self.feed(("ZeGrid: ETA context", None, "INFO",
                   {"zegrid_eta_context": dict(ctx)}))

    def p3_label(self):
        return self.window.zegrid_p3_label.text()

    def tr_format(self, key, fallback, **kwargs):
        template = self.window._tr(key, fallback)
        return template.format(**kwargs)


def _activity_payload(cells, *, snapshot=False, kind="activity", generation=0):
    return {
        "schema": "zemosaic-zegrid-live-activity-v1",
        "kind": kind,
        "snapshot": bool(snapshot),
        "generation": int(generation),
        "active_count": len(cells),
        "cells": cells,
    }


def _eta_ctx(plan=None, *, backend="cpu", n_frames=100, cell_count=2,
             input_pixels_total=10000, canvas_px=5000):
    stack_work_px = 1000
    if isinstance(plan, dict):
        try:
            stack_work_px = max(1, int(plan.get("total") or 1))
        except Exception:
            stack_work_px = 1000
    return {
        "backend": backend,
        "n_frames": int(n_frames),
        "cell_count": int(cell_count),
        "input_pixels_total": int(input_pixels_total),
        "stack_work_px": int(stack_work_px),
        "canvas_px": int(canvas_px),
    }


# ---------------------------------------------------------------------------
# 9. Qt real chain: weighted percentages, P1 separation, visible fallbacks
# ---------------------------------------------------------------------------

def test_qt_p3_weighted_progress_true_ids_gauge_fallback_and_p1_separation(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    clock = _Clock(100.0)
    window._p3_clock = clock
    chain = _QtChain(window, gui)

    plan = _plan([
        {"cell_id": "a", "n": 2679, "area": 100},
        {"cell_id": "b", "n": 9450, "area": 100},
    ])
    # run_start activates P3 in pending mode: no fixed-plan 45 % accumulation.
    chain.fact({"kind": "run_start"})
    assert chain.p3_label() == chain.tr_format(
        "zegrid_p3_pending",
        "Global progress pending — phase and units shown above",
    )
    chain.stage("zegrid:layout", 0, 2)
    chain.stage("zegrid:layout", 2, 2)
    # Even after local legacy stages, P3 pending owns the bar (still 0).
    assert window.progress_bar.value() == 0
    assert window._last_global_progress == 0.0

    chain.fact({"kind": "gauge", "mode": "imported",
                "verification_seconds": 0.25})
    # Real engine order: ETA context (complete) before the workload fact.
    window._zegrid_eta_records = []
    chain.log_eta_context(_eta_ctx(plan))
    chain.fact({"kind": "workload", **plan})
    chain.stage("zegrid:gauge", 1, 1)
    chain.stage("zegrid:per_cell_stack", 0, 2)
    # Global is available only after the reliable plan; it is a small weighted
    # phase share, never the legacy fixed 45 % floor.
    assert 0 < window.progress_bar.value() < 45
    assert window._p3_progress.evaluate()["stack_percent"] == pytest.approx(0.0)
    assert "gauge imported" in chain.p3_label()
    assert "verification measured once" in chain.p3_label()

    # True-ID commit fact credits the weighted stack fraction (22.09 %) while
    # the P1 validated counter still waits for its canonical stage event.
    chain.fact({"kind": "commit", "cell_id": "a"})
    res = window._p3_progress.evaluate()
    assert res["stack_percent"] == pytest.approx(22.09, abs=0.01)
    assert window.tiles_value_label.text() == "0 / 2"
    assert window.progress_bar.value() > 0
    assert window._last_global_progress > 0.0

    # P2 activity on the large cell adds only measured fraction credit; P1
    # counter remains untouched.
    chain.activity(_activity_payload([{
        "cell_id": "b", "state": "RUNNING", "phase": "write",
        "frame_current": 4725, "frame_total": 9450,
        "attempt": 1, "sample_seq": 1,
    }], snapshot=True))
    mid = window._p3_progress.evaluate()
    assert mid["stack_percent"] == pytest.approx(22.09 + 19.4775, abs=0.05)
    assert window.tiles_value_label.text() == "0 / 2"
    # Duplicate commit fact never double credits.
    chain.fact({"kind": "commit", "cell_id": "a"})
    assert window._p3_progress.evaluate()["stack_percent"] == pytest.approx(
        mid["stack_percent"]
    )

    # Canonical stage event advances ONLY the P1 counter.
    chain.stage("zegrid:per_cell_stack", 1, 2)
    assert window.tiles_value_label.text() == "1 / 2"

    # Unknown attribution -> explicit fallback, stack-only, no invented credit.
    chain.fact({"kind": "commit", "cell_id": "ghost"})
    res_bad = window._p3_progress.evaluate()
    assert res_bad["mode"] == "stack_only"
    assert res_bad["fallback"] == "attribution_unreliable"
    assert "cell attribution unreliable" in chain.p3_label()
    assert "ghost" not in window._p3_progress.validated_ids

    # Incomplete areas fallback visible in a fresh chain.
    w2, gui2 = _new_window(tmp_path / "w2", monkeypatch)
    c2 = _QtChain(w2, gui2)
    partial = _plan([
        {"cell_id": "a", "n": 10, "area": None},
        {"cell_id": "b", "n": 20, "area": None},
    ])
    c2.fact({"kind": "run_start"})
    c2.fact({"kind": "gauge", "mode": "computed"})
    w2._zegrid_eta_records = []
    c2.log_eta_context(_eta_ctx(partial))
    c2.fact({"kind": "workload", **partial})
    assert "areas incomplete" in c2.p3_label()
    assert "contributions fallback for the whole stack" in c2.p3_label()
    assert "relative work units" in c2.p3_label()
    # Unknown N -> pending waiting text; no percent/division.
    unknown = _plan([
        {"cell_id": "a", "n": None, "area": 100},
    ])
    w3, _gui3 = _new_window(tmp_path / "w3", monkeypatch)
    c3 = _QtChain(w3, _gui3)
    c3.fact({"kind": "run_start"})
    c3.fact({"kind": "gauge", "mode": "computed"})
    w3._zegrid_eta_records = []
    c3.log_eta_context(_eta_ctx(unknown))
    c3.fact({"kind": "workload", **unknown})
    assert "Global progress pending" in c3.p3_label()
    assert "identities or contributions unknown" in c3.p3_label()
    assert w3.progress_bar.value() == 0


def test_qt_p3_history_absent_vs_compatible_seconds_and_monotonic_ui(
    tmp_path, monkeypatch
):
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},
        {"cell_id": "b", "n": 10, "area": 10},
    ])
    ctx = _eta_ctx(plan, n_frames=1)
    compat = _compat_record(
        backend="cpu", n_frames=1, stack_work_px=ctx["stack_work_px"]
    )

    # 1) Real order: compatible history selected from the complete ETA context
    # BEFORE the workload fact. The very first global is seconds, never a
    # premature relative fallback/floor.
    w1, gui1 = _new_window(tmp_path / "compat_order", monkeypatch)
    w1._p3_clock = _Clock(50.0)
    c1 = _QtChain(w1, gui1)
    w1._zegrid_eta_records = [compat]
    c1.fact({"kind": "run_start"})
    c1.fact({"kind": "gauge", "mode": "computed"})
    c1.stage("zegrid:setup", 1, 1)
    c1.stage("zegrid:layout", 1, 1)
    c1.stage("zegrid:gauge", 1, 1)
    c1.log_eta_context(ctx)
    assert w1._p3_progress.priors_dimension == "seconds"
    c1.fact({"kind": "workload", **plan})
    c1.stage("zegrid:per_cell_stack", 0, 2)
    assert "comparable phase costs (seconds)" in c1.p3_label()
    assert "relative work units" not in c1.p3_label()
    bar_seconds = w1.progress_bar.value()
    assert bar_seconds > 0

    # 2) Real order with NO history: selection completes on the complete
    # context and the explicit relative fallback is then allowed.
    w2, gui2 = _new_window(tmp_path / "absent_order", monkeypatch)
    w2._p3_clock = _Clock(50.0)
    c2 = _QtChain(w2, gui2)
    w2._zegrid_eta_records = []
    c2.fact({"kind": "run_start"})
    c2.fact({"kind": "gauge", "mode": "computed"})
    c2.stage("zegrid:setup", 1, 1)
    c2.stage("zegrid:layout", 1, 1)
    c2.stage("zegrid:gauge", 1, 1)
    c2.log_eta_context(ctx)
    c2.fact({"kind": "workload", **plan})
    c2.stage("zegrid:per_cell_stack", 0, 2)
    assert "relative work units" in c2.p3_label()
    assert w2.progress_bar.value() > 0

    # 3) Workload fact arriving BEFORE the ETA context must not publish any
    # global (no premature relative floor); once the seconds context arrives
    # the seconds result is displayed.
    w3, gui3 = _new_window(tmp_path / "late_context", monkeypatch)
    w3._p3_clock = _Clock(50.0)
    c3 = _QtChain(w3, gui3)
    w3._zegrid_eta_records = [compat]
    c3.fact({"kind": "run_start"})
    c3.fact({"kind": "gauge", "mode": "computed"})
    c3.stage("zegrid:setup", 1, 1)
    c3.stage("zegrid:layout", 1, 1)
    c3.stage("zegrid:gauge", 1, 1)
    c3.fact({"kind": "workload", **plan})
    c3.stage("zegrid:per_cell_stack", 0, 2)
    assert "Stack only" in c3.p3_label()
    assert "waiting for initial phase-cost selection" in c3.p3_label()
    assert w3.progress_bar.value() == 0
    c3.log_eta_context(ctx)
    assert "comparable phase costs (seconds)" in c3.p3_label()
    assert "relative work units" not in c3.p3_label()
    assert w3.progress_bar.value() > 0
    # Incompatible backend history then fails closed back to relative, never
    # above the pre-terminal cap; monotonic floor remains per dimension.
    w3._zegrid_eta_records = [
        _compat_record(
            backend="gpu", n_frames=1,
            stack_work_px=ctx["stack_work_px"],
        )
    ]
    w3._reselect_zegrid_priors()
    assert "relative work units" in c3.p3_label()
    assert w3.progress_bar.value() <= int(zpw.TERMINAL_CAP_PCT)


def test_qt_p3_a1_real_payload_chronology_two_pass_and_p1_separate(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    window._p3_clock = _Clock(200.0)
    chain = _QtChain(window, gui)
    window._zegrid_eta_records = []
    cell_id = "r0000c0000"
    plan = _plan([{"cell_id": cell_id, "n": 9000, "area": 100}])
    chain.fact({"kind": "run_start"})
    chain.fact({"kind": "gauge", "mode": "computed"})
    chain.log_eta_context(_eta_ctx(plan, cell_count=1))
    chain.fact({"kind": "workload", **plan})
    chain.stage("zegrid:layout", 0, 1)
    chain.stage("zegrid:gauge", 1, 1)
    chain.stage("zegrid:per_cell_stack", 0, 1)
    assert window.tiles_value_label.text() == "0 / 1"

    def feed_real(fields, seq):
        row = zcs.activity_row_from_progress(
            {"cell_id": cell_id, **fields},
            generation=0, attempt=1, sample_seq=seq,
        )
        row["generation"] = 0
        chain.activity(_activity_payload([row], snapshot=True))
        return window._p3_progress.evaluate()

    # 1. Real A1 producer: write extent STARTED, no frame yet.
    r0 = feed_real({
        "phase": "write", "extent_current": 1, "extent_total": 1,
    }, 1)
    assert r0["stack_percent"] == pytest.approx(0.0)
    assert window.tiles_value_label.text() == "0 / 1"
    # 2. Partial write: 4000 / 9000 written contributions in extent 1/1.
    r1 = feed_real({
        "phase": "write", "extent_current": 1, "extent_total": 1,
        "frame_current": 4000, "frame_total": 9000,
        "frame_prepared": 4100,
    }, 2)
    assert r1["stack_percent"] == pytest.approx(
        100.0 * 0.5 * (4000.0 / 9000.0), abs=0.01
    )
    assert window.tiles_value_label.text() == "0 / 1"
    # 3. Write complete: exactly half of the cell work, NOT 99 %.
    r2 = feed_real({
        "phase": "write", "extent_current": 1, "extent_total": 1,
        "frame_current": 9000, "frame_total": 9000,
        "frame_prepared": 9000,
    }, 3)
    assert r2["stack_percent"] == pytest.approx(50.0)
    assert r2["stack_percent"] < 99.0
    # 4. Reduction block 1/20 started + 3/5 micro blocks completed.
    r3 = feed_real({
        "phase": "reduce", "extent_current": 1, "extent_total": 1,
        "block_current": 1, "block_total": 20,
        "micro_block_current": 3, "micro_block_total": 5,
    }, 4)
    expected_r3 = 100.0 * (
        0.5 * 1.0 + 0.5 * ((0.0 + 3.0 / 5.0) / 20.0)
    )
    assert r3["stack_percent"] == pytest.approx(expected_r3)
    assert r3["stack_percent"] > r2["stack_percent"]
    # 5. Final reduction block with micro complete: pre-validation cap.
    r4 = feed_real({
        "phase": "reduce", "extent_current": 1, "extent_total": 1,
        "block_current": 20, "block_total": 20,
        "micro_block_current": 5, "micro_block_total": 5,
    }, 5)
    assert r4["stack_percent"] == pytest.approx(zpw.TERMINAL_CAP_PCT)
    assert r4["stack_percent"] < 100.0
    assert window._p3_progress.validated_ids == frozenset()
    assert window.tiles_value_label.text() == "0 / 1"
    # Activity never moved P1; the true-ID commit + canonical stage do.
    chain.fact({"kind": "commit", "cell_id": cell_id})
    assert window._p3_progress.validated_ids == frozenset({cell_id})
    assert window.tiles_value_label.text() == "0 / 1"
    chain.stage("zegrid:per_cell_stack", 1, 1)
    assert window.tiles_value_label.text() == "1 / 1"


def test_qt_p3_contract_disabled_restores_legacy_and_ignores_commit_facts(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    chain = _QtChain(window, gui)
    plan = _plan([{"cell_id": "a", "n": 10, "area": 100}])
    chain.fact({"kind": "run_start"})
    chain.stage("zegrid:layout", 1, 1)
    # Explicit non-contractual path gate before the stack.
    chain.fact({"kind": "contract", "available": False})
    assert window._p3_progress.active is False
    assert window._p3_progress.contract_disabled is True
    assert chain.p3_label() == window._tr("qt_progress_placeholder", "—")
    agg = window._progress_agg
    assert agg is not None
    assert window.progress_bar.value() == int(agg.global_percent)
    # Later P3 facts are ignored; no ID is invented from rank.
    before = window.progress_bar.value()
    chain.fact({"kind": "workload", **plan})
    chain.fact({"kind": "commit", "cell_id": "a"})
    assert window._p3_progress.validated_ids == frozenset()
    assert chain.p3_label() == window._tr("qt_progress_placeholder", "—")
    # Legacy aggregator still drives the bar on canonical stage events.
    chain.stage("zegrid:per_cell_stack", 1, 1)
    assert window.progress_bar.value() == int(agg.global_percent)
    assert window.progress_bar.value() >= before


def test_qt_p3_p3_exception_does_not_short_circuit_eta_set_priors(
    tmp_path, monkeypatch
):
    window, _gui = _new_window(tmp_path, monkeypatch)
    calls = []

    class _FakeEta:
        def set_priors(self, priors, **kwargs):
            calls.append((dict(priors), dict(kwargs)))

    window._zegrid_eta = _FakeEta()
    plan = _plan([{"cell_id": "a", "n": 10, "area": 10}])
    ctx = _eta_ctx(plan)
    window._zegrid_eta_records = [
        _compat_record(backend="cpu", stack_work_px=ctx["stack_work_px"])
    ]

    def _raise_p3(*_args, **_kwargs):
        raise RuntimeError("p3 failure")

    monkeypatch.setattr(window._p3_progress, "set_priors", _raise_p3)
    window._note_zegrid_eta_context(ctx)
    assert calls
    final_priors, final_kwargs = calls[-1]
    assert set(final_priors) == set(zpw.ZEGRID_STAGE_ORDER)
    assert final_kwargs.get("comparable_histories") == 1


def _label_percent(text):
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*%", str(text or ""))
    if not match:
        return None
    return float(match.group(1).replace(",", "."))


def test_qt_p3_global_monotonic_across_gpu_cpu_gpu_and_reverse_dimensions(
    tmp_path, monkeypatch
):
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},
        {"cell_id": "b", "n": 10, "area": 10},
    ])
    ctx_cpu = _eta_ctx(plan, n_frames=1, backend="cpu")
    ctx_gpu = _eta_ctx(plan, n_frames=1, backend="gpu")
    records_cpu = [_compat_record(
        backend="cpu", n_frames=1, stack_work_px=ctx_cpu["stack_work_px"]
    )]
    records_gpu = [_compat_record(
        backend="gpu", n_frames=1, stack_work_px=ctx_gpu["stack_work_px"]
    )]

    def _run_order(tag, records, first_ctx, contexts, later_progress):
        window, gui = _new_window(tmp_path / tag, monkeypatch)
        window._p3_clock = _Clock(50.0)
        chain = _QtChain(window, gui)
        window._zegrid_eta_records = list(records)
        chain.fact({"kind": "run_start"})
        chain.fact({"kind": "gauge", "mode": "computed"})
        chain.stage("zegrid:setup", 1, 1)
        chain.stage("zegrid:layout", 1, 1)
        chain.stage("zegrid:gauge", 1, 1)
        chain.log_eta_context(first_ctx)
        chain.fact({"kind": "workload", **plan})
        chain.stage("zegrid:per_cell_stack", 0, 2)

        state = {
            "global": float(window._p3_progress.evaluate()["global_percent"]),
            "bar": int(window.progress_bar.value()),
            "last": float(window._last_global_progress),
            "label": _label_percent(chain.p3_label()),
        }
        assert state["global"] > 0.0
        assert state["label"] is not None

        def _check(step_expected_dimension=None):
            res = window._p3_progress.evaluate()
            assert res["mode"] == "global"
            if step_expected_dimension is not None:
                assert res["dimension"] == step_expected_dimension
            g = float(res["global_percent"])
            assert g >= state["global"] - 1e-9
            assert window.progress_bar.value() >= state["bar"]
            assert window._last_global_progress >= state["last"] - 1e-9
            lp = _label_percent(chain.p3_label())
            assert lp is not None and lp >= state["label"] - 0.051
            state["global"] = g
            state["bar"] = int(window.progress_bar.value())
            state["last"] = float(window._last_global_progress)
            state["label"] = lp
            return g

        for expected_dim, ctx in contexts:
            chain.log_eta_context(ctx)
            _check(expected_dim)
        if later_progress:
            # Later real progress may raise the raw seconds result above the
            # published floor; it must increase, never decrease.
            before_prog = float(state["global"])
            chain.fact({"kind": "commit", "cell_id": "a"})
            after_prog = _check(None)
            assert after_prog > before_prog
        return window, chain, state

    # GPU -> CPU -> GPU with only CPU-compatible history:
    # gpu(relative) -> cpu(seconds) -> gpu(relative), single floor holds.
    w1, c1, s1 = _run_order(
        "gpu_cpu_gpu", records_cpu, ctx_gpu,
        [
            ("seconds", ctx_cpu),
            ("relative", ctx_gpu),
        ],
        later_progress=False,
    )
    # Later progress in seconds after switching back to CPU: raw rises > floor.
    c1.log_eta_context(ctx_cpu)
    assert w1._p3_progress.evaluate()["dimension"] == "seconds"
    floor_before_progress = float(
        w1._p3_progress.evaluate()["global_percent"]
    )
    label_before_progress = _label_percent(c1.p3_label())
    c1.fact({"kind": "commit", "cell_id": "a"})
    res_progress = w1._p3_progress.evaluate()
    assert res_progress["global_percent"] > floor_before_progress
    assert w1._last_global_progress > floor_before_progress - 1e-9
    label_after_progress = _label_percent(c1.p3_label())
    assert label_after_progress is not None
    assert label_after_progress >= label_before_progress - 0.051
    # New run resets the cross-dimension floor: fresh seconds global below the
    # old published floor is legitimate after reset.
    chain_new = _QtChain(w1, c1.gui)
    w1._zegrid_eta_records = list(records_cpu)
    chain_new.fact({"kind": "run_start"})
    chain_new.fact({"kind": "gauge", "mode": "computed"})
    chain_new.stage("zegrid:setup", 1, 1)
    chain_new.stage("zegrid:layout", 1, 1)
    chain_new.stage("zegrid:gauge", 1, 1)
    chain_new.log_eta_context(ctx_cpu)
    chain_new.fact({"kind": "workload", **plan})
    chain_new.stage("zegrid:per_cell_stack", 0, 2)
    fresh = w1._p3_progress.evaluate()
    assert fresh["dimension"] == "seconds"
    assert fresh["global_percent"] < floor_before_progress
    assert w1._last_global_progress == pytest.approx(
        fresh["global_percent"]
    )

    # Reverse order CPU -> GPU -> CPU with only GPU-compatible history:
    # cpu(relative) -> gpu(seconds) -> cpu(relative), floor never drops.
    w2, c2, s2 = _run_order(
        "cpu_gpu_cpu", records_gpu, ctx_cpu,
        [
            ("seconds", ctx_gpu),
            ("relative", ctx_cpu),
        ],
        later_progress=True,
    )
    res2 = w2._p3_progress.evaluate()
    assert res2["dimension"] == "relative"
    assert res2["global_percent"] >= s2["global"] - 1e-9


def test_qt_p3_generation_priority_two_equal_cells_p2_p3_p1_separate(
    tmp_path, monkeypatch
):
    window, gui = _new_window(tmp_path, monkeypatch)
    window._p3_clock = _Clock(300.0)
    chain = _QtChain(window, gui)
    window._zegrid_eta_records = []
    plan = _plan([
        {"cell_id": "a", "n": 10, "area": 10},
        {"cell_id": "b", "n": 10, "area": 10},
    ])
    chain.fact({"kind": "run_start"})
    chain.fact({"kind": "gauge", "mode": "computed"})
    chain.log_eta_context(_eta_ctx(plan, n_frames=1))
    chain.fact({"kind": "workload", **plan})
    chain.stage("zegrid:layout", 0, 2)
    chain.stage("zegrid:gauge", 1, 1)
    chain.stage("zegrid:per_cell_stack", 0, 2)
    assert window.tiles_value_label.text() == "0 / 2"
    prev_global = float(window._p3_progress.evaluate()["global_percent"])

    def feed_gen(gen, attempt, seq, cur):
        row = zcs.activity_row_from_progress(
            {
                "cell_id": "a",
                "phase": "write",
                "extent_current": 1,
                "extent_total": 1,
                "frame_current": int(cur),
                "frame_total": 100,
            },
            generation=int(gen), attempt=int(attempt),
            sample_seq=int(seq),
        )
        row["generation"] = int(gen)
        chain.activity(_activity_payload(
            [row], snapshot=True, generation=int(gen)
        ))
        return window._p3_progress.evaluate()

    # gen0 attempt5 seq90 frame10/100 => active .05, two equal cells .025.
    r0 = feed_gen(0, 5, 90, 10)
    assert r0["stack_fraction"] == pytest.approx(0.025)
    assert r0["stack_percent"] == pytest.approx(2.5)
    assert r0["global_percent"] >= prev_global - 1e-9
    prev_global = float(r0["global_percent"])
    assert window.tiles_value_label.text() == "0 / 2"

    # gen1 attempt1 seq1 frame20/100 (lower attempt, higher generation):
    # resets generation bounds => active .10, two equal cells .05.
    r1 = feed_gen(1, 1, 1, 20)
    assert r1["stack_fraction"] == pytest.approx(0.05)
    assert r1["stack_percent"] == pytest.approx(5.0)
    assert r1["global_percent"] >= prev_global - 1e-9
    prev_global = float(r1["global_percent"])
    assert window.tiles_value_label.text() == "0 / 2"

    # Same new generation/attempt seq2 frame80/100 => active .40, cells .20.
    r2 = feed_gen(1, 1, 2, 80)
    assert r2["stack_fraction"] == pytest.approx(0.20)
    assert r2["stack_percent"] == pytest.approx(20.0)
    assert r2["global_percent"] >= prev_global - 1e-9
    assert window.tiles_value_label.text() == "0 / 2"
    # P2 activity label follows the same new generation frames (coherence).
    activity_text = window.zegrid_activity_label.text()
    assert "a" in activity_text or "r000" in activity_text
    assert "80" in activity_text and "100" in activity_text
    # Late old generation row is ignored by P3/P2 freshness logic.
    late = feed_gen(0, 99, 99, 90)
    assert late["stack_fraction"] == pytest.approx(0.20)
    assert late["global_percent"] >= prev_global - 1e-9
    assert window.tiles_value_label.text() == "0 / 2"


def test_qt_p3_terminal_success_failure_cancel_and_late_events(
    tmp_path, monkeypatch
):
    def _mid_run(tag):
        window, gui = _new_window(tmp_path / tag, monkeypatch)
        clock = _Clock(10.0)
        window._p3_clock = clock
        chain = _QtChain(window, gui)
        plan = _plan([
            {"cell_id": "a", "n": 10, "area": 10},
            {"cell_id": "b", "n": 10, "area": 10},
        ])
        chain.fact({"kind": "run_start"})
        chain.fact({"kind": "gauge", "mode": "computed"})
        window._zegrid_eta_records = []
        chain.log_eta_context(_eta_ctx(plan))
        chain.fact({"kind": "workload", **plan})
        chain.stage("zegrid:per_cell_stack", 0, 2)
        chain.fact({"kind": "commit", "cell_id": "a"})
        return window, chain

    # Success -> exactly 100 and sticky against late facts.
    w, c = _mid_run("success")
    w._on_worker_finished(True, "done")
    assert w.progress_bar.value() == 100
    assert "100" in c.p3_label()
    c.fact({"kind": "commit", "cell_id": "b"})
    c.stage("zegrid:per_cell_stack", 0, 2)
    assert w.progress_bar.value() == 100
    assert w._p3_progress.evaluate()["terminal"] == "success"

    # Failure -> frozen value, never 100, immutable to late facts/activity.
    wf, cf = _mid_run("fail")
    wf._on_worker_finished(False, "worker_error")
    frozen_pct = wf._last_global_progress
    frozen_label = cf.p3_label()
    assert wf.progress_bar.value() < 100
    assert wf._p3_progress.evaluate()["terminal"] == "fail"
    cf.fact({"kind": "commit", "cell_id": "b"})
    cf.stage("zegrid:per_cell_stack", 2, 2)
    cf.activity(_activity_payload([{
        "cell_id": "b", "state": "RUNNING", "phase": "write",
        "frame_current": 100, "frame_total": 100,
    }], snapshot=True))
    assert wf._last_global_progress == pytest.approx(frozen_pct)
    assert wf.progress_bar.value() < 100
    assert cf.p3_label().startswith(frozen_label.split(" · frozen")[0])

    # Cancel -> frozen value, never 100, immutable.
    wc, cc = _mid_run("cancel")
    wc._on_worker_finished(False, "qt_log_processing_cancelled")
    cancel_pct = wc._last_global_progress
    assert wc.progress_bar.value() < 100
    assert wc._p3_progress.evaluate()["terminal"] == "cancel"
    cc.fact({"kind": "commit", "cell_id": "b"})
    cc.stage("zegrid:per_cell_stack", 2, 2)
    assert wc._last_global_progress == pytest.approx(cancel_pct)
    assert wc.progress_bar.value() < 100


# ---------------------------------------------------------------------------
# 10. Real A1 producer -> facts -> Qt chain (outside Debug)
# ---------------------------------------------------------------------------

def _existing_e2e_fixture():
    import importlib.util

    path = REPO_ROOT / "tests" / "core" / "test_core_zegrid_prepare_once.py"
    spec = importlib.util.spec_from_file_location(
        "_zm_p3_fixture_module", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _capture_p3(monkeypatch, fx, captured, *, progress_cb=None):
    def callback(*args, **kwargs):
        if args and str(args[0]) == "ZEGRID_PROGRESS_FACT":
            captured.append(("fact", dict(kwargs)))
        elif args and str(args[0]) == "ZEGRID_LIVE_ACTIVITY":
            captured.append(("activity", dict(kwargs)))
        elif isinstance(kwargs.get("zegrid_eta_context"), dict):
            captured.append((
                "eta_context", dict(kwargs["zegrid_eta_context"])
            ))
        elif (
            len(args) == 4 and isinstance(args[1], str)
            and isinstance(args[2], int) and isinstance(args[3], int)
        ):
            captured.append(("stage", args[1], args[2], args[3]))
        elif (
            len(args) == 3 and isinstance(args[0], str)
            and isinstance(args[1], int) and isinstance(args[2], int)
        ):
            captured.append(("stage", args[0], args[1], args[2]))
        if progress_cb is not None:
            progress_cb(*args, **kwargs)

    original = fx.zz._run_single

    def wrapped(*args, **kwargs):
        kwargs["progress_callback"] = callback
        return original(*args, **kwargs)

    monkeypatch.setattr(fx.zz, "_run_single", wrapped)


def test_real_a1_producer_p3_facts_to_qt_chain_and_p1_counter(tmp_path, monkeypatch):
    fixture_mod = _existing_e2e_fixture()
    fx = fixture_mod._e2e_multi_cell_fixture(
        tmp_path / "engine", monkeypatch, durable_store_dir=tmp_path / "store"
    )
    fixture_mod._mock_numpy_gpu_backend(monkeypatch, fx)
    captured = []
    _capture_p3(monkeypatch, fx, captured)
    result = fx.run()
    assert Path(result).is_file()

    facts = [item[1] for item in captured if item[0] == "fact"]
    kinds = [str(f.get("kind")) for f in facts]
    assert kinds and kinds[0] == "run_start"
    contract_fact = next(
        f for f in facts if f.get("kind") == "contract"
    )
    assert contract_fact.get("available") is True
    assert "gauge" in kinds and "workload" in kinds
    workload = next(f for f in facts if f.get("kind") == "workload")
    gauge = next(f for f in facts if f.get("kind") == "gauge")
    assert workload.get("unit") in (
        zpw.STACK_UNIT_PX, zpw.STACK_UNIT_CONTRIB
    )
    assert workload.get("reliable") is True
    assert len(workload.get("cells") or {}) == 9
    assert gauge.get("mode") in ("imported", "restored", "computed")
    if gauge.get("mode") in ("imported", "restored"):
        assert isinstance(gauge.get("verification_seconds"), (int, float))
        assert gauge.get("verification_seconds") >= 0.0
    commits = [
        str(f.get("cell_id")) for f in facts if f.get("kind") == "commit"
    ]
    assert len(commits) == 9
    assert len(set(commits)) == 9
    assert set(commits) == set(workload["cells"])
    assert "validated_base" not in kinds  # fresh run, not a resume

    # ETA context (with stack_work_px) is transported BEFORE the P3 workload
    # fact: coherent order, so the first global can be selected in seconds
    # when history is compatible (or explicitly relative if absent).
    workload_index = next(
        i for i, item in enumerate(captured)
        if item[0] == "fact" and item[1].get("kind") == "workload"
    )
    context_indices = [
        i for i, item in enumerate(captured)
        if item[0] == "eta_context"
        and int(item[1].get("stack_work_px") or 0) > 0
    ]
    assert context_indices and min(context_indices) < workload_index

    # Feed the real captured producer sequence through a real Qt listener ->
    # controller signal -> widget chain (outside Debug).
    window, gui = _new_window(tmp_path / "qt", monkeypatch)
    clock = _Clock(1000.0)
    window._p3_clock = clock
    chain = _QtChain(window, gui)
    window._zegrid_eta_records = []
    seen_pcts = []
    last_tiles = ""
    for item in captured:
        if item[0] == "fact":
            chain.fact(item[1])
            if window._p3_progress.active:
                res = window._p3_progress.evaluate()
                if res.get("global_percent") is not None:
                    seen_pcts.append(float(res["global_percent"]))
        elif item[0] == "stage":
            chain.stage(item[1], item[2], item[3])
            last_tiles = window.tiles_value_label.text()
        elif item[0] == "activity":
            chain.activity(item[1])
        elif item[0] == "eta_context":
            chain.log_eta_context(item[1])
    assert last_tiles  # P1 counter saw canonical stage events
    assert "9 / 9" in last_tiles or window._p3_progress.validated_ids
    assert window._p3_progress.validated_ids == frozenset(commits)
    res = window._p3_progress.evaluate()
    assert res["mode"] == "global"
    assert res["stack_percent"] == pytest.approx(zpw.TERMINAL_CAP_PCT)
    assert res["global_percent"] <= zpw.TERMINAL_CAP_PCT
    assert seen_pcts and all(
        b >= a - 1e-6 for a, b in zip(seen_pcts, seen_pcts[1:])
    )
    assert window.progress_bar.value() <= 99
    assert "relative work units" in chain.p3_label() or (
        "comparable phase costs" in chain.p3_label()
    )
    if gauge.get("mode") == "imported":
        assert "gauge imported" in chain.p3_label()
        assert "verification measured once" in chain.p3_label()


def test_real_a1_partial_resume_emits_sparse_base_true_ids_no_pseudo_commit(
    tmp_path, monkeypatch
):
    root = tmp_path / "gpu_resume"
    store_dir = root / "store"
    fixture_mod = _existing_e2e_fixture()
    fx = fixture_mod._e2e_multi_cell_fixture(
        root, monkeypatch, durable_store_dir=store_dir
    )
    zz = fx.zz
    fixture_mod._mock_numpy_gpu_backend(monkeypatch, fx)
    original_ext = zz._run_cell_external
    interrupted_calls = []

    def _interrupt_third(*args, **kwargs):
        interrupted_calls.append(kwargs.get("cell_id"))
        if len(interrupted_calls) == 3:
            raise RuntimeError("synthetic interruption after two commits")
        return original_ext(*args, **kwargs)

    first_captured = []
    orig_run_single = zz._run_single
    _capture_p3(monkeypatch, fx, first_captured)
    monkeypatch.setattr(zz, "_run_cell_external", _interrupt_third)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        fx.run()
    first_commits = [
        item[1]["cell_id"] for item in first_captured
        if item[0] == "fact" and item[1].get("kind") == "commit"
    ]
    assert len(first_commits) == 2
    committed_ids = set(first_commits)

    resumed_calls = []
    reporters = []
    samples = []

    class _ObservedReporter(zz.zcs.LiveReporter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            reporters.append(self)

    monkeypatch.setattr(zz.zcs, "LiveReporter", _ObservedReporter)

    def _count_resumed(*args, **kwargs):
        resumed_calls.append(kwargs.get("cell_id"))
        # Deterministic heartbeat inside the actual worker. Do not inject a
        # state: only the real worker's telemetry may promote it to RUNNING.
        reporter = reporters[-1]
        reporter.sample()
        samples.append(reporter.states.snapshot())
        return original_ext(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_cell_external", _count_resumed)
    second_captured = []

    def callback(*args, **kwargs):
        if args and str(args[0]) == "ZEGRID_PROGRESS_FACT":
            second_captured.append(("fact", dict(kwargs)))
        elif args and str(args[0]) == "ZEGRID_LIVE_ACTIVITY":
            second_captured.append(("activity", dict(kwargs)))
        elif isinstance(kwargs.get("zegrid_eta_context"), dict):
            second_captured.append((
                "eta_context", dict(kwargs["zegrid_eta_context"])
            ))
        elif (
            len(args) == 3 and isinstance(args[0], str)
            and isinstance(args[1], int) and isinstance(args[2], int)
        ):
            second_captured.append(("stage", args[0], args[1], args[2]))

    def wrapped_resume(*args, **kwargs):
        kwargs["progress_callback"] = callback
        return orig_run_single(*args, **kwargs)

    monkeypatch.setattr(zz, "_run_single", wrapped_resume)
    res_resume = fx.run(resume_mode="auto", with_gauge_import=False)
    assert Path(res_resume).is_file()
    assert set(resumed_calls) == {
        "r0000c0002", "r0002c0000", "r0002c0001", "r0002c0002"
    }
    assert len(samples) == len(resumed_calls) == 4
    for cid, snapshot in zip(resumed_calls, samples):
        assert snapshot["running"] == 1, zz.zcs.live_status_line(snapshot)
        assert snapshot["submitted"] == 0
        assert snapshot["resumed_committed"] == len(committed_ids)
        assert [row["cell_id"] for row in snapshot["rows"]
                if row["state"] == zz.zcs.RUNNING] == [cid]
        assert snapshot["committed"] + snapshot["queued"] + 1 == 9
    facts2 = [item[1] for item in second_captured if item[0] == "fact"]
    contract2 = next(f for f in facts2 if f.get("kind") == "contract")
    assert contract2.get("available") is True
    workload = next(f for f in facts2 if f.get("kind") == "workload")
    assert len(workload["cells"]) == 9
    bases = [f for f in facts2 if f.get("kind") == "validated_base"]
    assert len(bases) == 1
    assert set(bases[0]["cell_ids"]) == committed_ids
    commits2 = [
        f["cell_id"] for f in facts2 if f.get("kind") == "commit"
    ]
    assert committed_ids.isdisjoint(commits2)
    assert len(commits2) == 7 and len(set(commits2)) == 7
    gauge2 = next(f for f in facts2 if f.get("kind") == "gauge")
    assert gauge2.get("mode") in ("restored", "computed")
    if gauge2.get("mode") == "restored":
        assert gauge2.get("verification_seconds") is not None
        assert gauge2.get("verification_seconds") >= 0.0

    # Feed the resumed producer facts into a fresh Qt chain: the weighted base
    # is present BEFORE any new commit and no pseudo commit is inferred from
    # the initial _stack_report(0, pending[0]) stage event.
    window, gui = _new_window(tmp_path / "qt_resume", monkeypatch)
    chain = _QtChain(window, gui)
    window._zegrid_eta_records = []
    for item in second_captured:
        if item[0] == "fact":
            chain.fact(item[1])
        elif item[0] == "stage":
            chain.stage(item[1], item[2], item[3])
        elif item[0] == "activity":
            chain.activity(item[1])
        elif item[0] == "eta_context":
            chain.log_eta_context(item[1])
    assert window._p3_progress.validated_ids == frozenset(committed_ids) | set(commits2)
    assert window._p3_progress.evaluate()["stack_percent"] == pytest.approx(
        zpw.TERMINAL_CAP_PCT
    )


def test_real_a1_p3_helper_exception_does_not_short_circuit_eta_tracker(
    tmp_path, monkeypatch
):
    fixture_mod = _existing_e2e_fixture()
    fx = fixture_mod._e2e_multi_cell_fixture(
        tmp_path / "engine_helper_exc", monkeypatch,
        durable_store_dir=tmp_path / "store_helper_exc",
    )
    fixture_mod._mock_numpy_gpu_backend(monkeypatch, fx)
    contexts = []

    def callback(*args, **kwargs):
        ctx = kwargs.get("zegrid_eta_context")
        if isinstance(ctx, dict):
            contexts.append(dict(ctx))

    original = fx.zz._run_single

    def wrapped(*args, **kwargs):
        kwargs["progress_callback"] = callback
        return original(*args, **kwargs)

    monkeypatch.setattr(fx.zz, "_run_single", wrapped)

    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic P3 workload helper failure")

    monkeypatch.setattr(fx.zz.zpw, "build_stack_workload_from_ctxs", boom)
    result = fx.run()
    assert Path(result).is_file()
    # ETA tracker note_workload still published the complete workload context
    # even though the P3 helper raised.
    assert any(
        int(ctx.get("stack_work_px") or 0) > 0 for ctx in contexts
    )


def test_real_a1_non_contract_path_emits_explicit_gate_before_stack(
    tmp_path, monkeypatch
):
    fixture_mod = _existing_e2e_fixture()
    fx = fixture_mod._e2e_multi_cell_fixture(
        tmp_path / "engine_legacy", monkeypatch,
        durable_store_dir=tmp_path / "store_legacy",
    )
    fixture_mod._mock_numpy_gpu_backend(monkeypatch, fx)
    captured = []

    def callback(*args, **kwargs):
        if args and str(args[0]) == "ZEGRID_PROGRESS_FACT":
            captured.append(("fact", dict(kwargs)))
        elif (
            len(args) == 3 and isinstance(args[0], str)
            and isinstance(args[1], int) and isinstance(args[2], int)
        ):
            captured.append(("stage", args[0], args[1], args[2]))

    original = fx.zz._run_single
    zsched = fx.zz.zsched

    def wrapped(*args, **kwargs):
        kwargs["scheduler_mode"] = zsched.MODE_LEGACY
        kwargs["progress_callback"] = callback
        return original(*args, **kwargs)

    monkeypatch.setattr(fx.zz, "_run_single", wrapped)
    result = fx.run()
    assert Path(result).is_file()
    facts = [item[1] for item in captured if item[0] == "fact"]
    gate = next(f for f in facts if f.get("kind") == "contract")
    assert gate.get("available") is False
    assert not [
        f for f in facts if f.get("kind") in ("workload", "commit", "validated_base")
    ]
    gate_index = next(
        i for i, item in enumerate(captured)
        if item[0] == "fact" and item[1].get("kind") == "contract"
    )
    stack_indices = [
        i for i, item in enumerate(captured)
        if item[0] == "stage"
        and str(item[1]).startswith("zegrid:per_cell_stack")
    ]
    if stack_indices:
        assert gate_index < min(stack_indices)
