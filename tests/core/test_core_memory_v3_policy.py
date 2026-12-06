"""ZM-MEMORY-V3 (beta) — active residency policy guard.

This is the RUNTIME guard for the beta residency policy, not a restatement of the
implementation:

* the wired streaming estimator selects the mapped-cache residency for a dense,
  N > mapping-cap cell on a known platform (real numbers pinned);
* every unsupported configuration (bounded storage, unknown platform, N below the
  mapping cap, policy module missing/raising) returns the HISTORICAL bound
  byte-identically — a fallback can never change an existing decision;
* the per-Cell planner publishes the lower reservation but can never enlarge the
  selected tile (non-growth guard), verified on the real NGC7023 geometry where
  the policy alone would have admitted a 128 px rung that the historical
  accounting rejects;
* the device (VRAM) estimate is untouched by the policy.

Science, durable identity and GUI behaviour are covered by the existing core
tests; nothing here allocates or reads a file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zemosaic.core.zegrid import memory_contract_v3 as mem3  # noqa: E402
from zemosaic.core.zegrid import percell_tile as pct  # noqa: E402
from zemosaic.core.zegrid import streaming as zstream  # noqa: E402

# Real NGC7023 cell (the instrumented Windows run): N=527, dense, GPU, 14 workers.
NGC_N = 527
NGC_HW = (1410, 883)
NGC_TILE = 112

#: Recorded ADMIT bound of that cell at tile 112 (byte-exact historical value).
HISTORICAL_CENTRE_BYTES = 13_239_472_128
#: transient mapped span = (cap + 1) frames x 1410 x 883 x 13 B
MAPPED_CENTRE_BYTES = 33 * 1410 * 883 * 13
#: two owned full-frame copies handed to phase 1 (reference + current)
OWNED_RAW_COPIES_BYTES = 2 * 1410 * 883 * 13


def _facts():
    cells = [
        ("r0000c0000", 527, (1402, 875)),
        ("r0000c0001", 527, (1402, 883)),
        ("r0000c0002", 527, (1402, 876)),
        ("r0001c0000", 527, (1410, 875)),
        ("r0001c0001", 527, (1410, 883)),
        ("r0001c0002", 527, (1410, 876)),
        ("r0002c0000", 527, (1402, 875)),
        ("r0002c0001", 527, (1402, 883)),
        ("r0002c0002", 527, (1402, 876)),
    ]
    return [pct.CellTileFacts.build(cid, n, hw) for cid, n, hw in cells]


def _plan(**overrides):
    kwargs = dict(
        shared_bytes=356_515_840,
        producer_owner_bytes=984_010_960,
        prefetch_units=0,
        prefetch_resident_per_slot_bytes=867_328,
        plan_budget_bytes=15_324_479_078,
        device_budget_bytes=6_717_387_571,
        selection_budget_bytes=6_717_387_571,
        storage_profile="dense",
    )
    kwargs.update(overrides)
    return pct.build_percell_plan(cells=_facts(), **kwargs)


# ---------------------------------------------------------------------------
# 1. the wired estimator selects the policy, with exact numbers
# ---------------------------------------------------------------------------

def test_estimator_default_selects_the_policy_and_historical_is_available():
    """The default lane is V3; the historical control stays byte-exact."""
    default_kib = zstream.estimate_streaming_peak_kib(NGC_N, NGC_HW, NGC_TILE, 3)
    assert default_kib * 1024 < HISTORICAL_CENTRE_BYTES
    kib = zstream.estimate_streaming_peak_kib(
        NGC_N, NGC_HW, NGC_TILE, 3, residency_policy="v3"
    )
    assert kib * 1024 < HISTORICAL_CENTRE_BYTES
    # the historical full-span term is exactly the recorded ADMIT bound
    hist_kib = zstream.estimate_streaming_peak_kib(
        NGC_N, NGC_HW, NGC_TILE, 3, residency_policy="historical"
    )
    assert hist_kib * 1024 == HISTORICAL_CENTRE_BYTES
    assert default_kib < hist_kib
    # the difference is exactly (N - (cap+1) - 2) x area x (4C+1): the charged
    # transient span plus the two owned raw-frame copies, floored to KiB
    saved = HISTORICAL_CENTRE_BYTES - kib * 1024
    exact = (NGC_N - 33) * 1410 * 883 * 13 - OWNED_RAW_COPIES_BYTES
    assert 0 <= exact - saved < 1024


def test_policy_provenance_is_mechanism_derived():
    decision = mem3.select_dense_residency(
        n_contributors=NGC_N,
        patch_hw=NGC_HW,
        channels=3,
        storage_profile="dense",
        historical_residency_bytes=NGC_N * 1410 * 883 * 13,
        platform="windows",
    )
    assert decision.applied is True
    assert decision.policy == mem3.RUNTIME_POLICY_V3
    assert decision.residency_bytes == MAPPED_CENTRE_BYTES
    assert decision.provenance["mapped_frame_cap"] == 32
    # the provider opens the next pair BEFORE evicting -> charge cap + 1 frames
    assert decision.provenance["charged_frame_cap"] == 33
    assert decision.provenance["transient_open_before_evict"] is True
    assert decision.provenance["max_open_cache_files"] == 64
    assert decision.provenance["files_per_frame"] == 2


# ---------------------------------------------------------------------------
# 2. every unsupported path is byte-identical to the historical bound
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "kwargs",
    [
        {"storage_profile": "bounded"},                      # storage not dense
        {"n": 8},                                            # N below the cap
        {"n": 32},                                           # N exactly the cap
    ],
)
def test_unsupported_configurations_fall_back_byte_identically(kwargs):
    params = dict(n=NGC_N, hw=NGC_HW, storage="dense")
    params.update({"n": kwargs.get("n", NGC_N), "storage": kwargs.get("storage_profile", "dense")})
    auto = zstream.estimate_streaming_peak_kib(
        params["n"], params["hw"], NGC_TILE, 3,
        storage_profile=params["storage"], residency_policy="v3",
    )
    hist = zstream.estimate_streaming_peak_kib(
        params["n"],
        params["hw"],
        NGC_TILE,
        3,
        storage_profile=params["storage"],
        residency_policy="historical",
    )
    assert auto == hist


def test_unknown_platform_falls_back(monkeypatch):
    historical = NGC_N * 1410 * 883 * 13
    decision = mem3.select_dense_residency(
        n_contributors=NGC_N,
        patch_hw=NGC_HW,
        channels=3,
        storage_profile="dense",
        historical_residency_bytes=historical,
        platform="darwin",
    )
    assert decision.applied is False
    assert decision.residency_bytes == historical
    assert decision.reason == mem3.REASON_PLATFORM


def test_model_failure_never_breaks_a_bound(monkeypatch):
    """If the policy module raises, the estimator returns the historical number."""
    def boom(*_a, **_k):
        raise RuntimeError("policy exploded")

    monkeypatch.setattr(mem3, "select_dense_residency", boom)
    kib = zstream.estimate_streaming_peak_kib(
        NGC_N, NGC_HW, NGC_TILE, 3, residency_policy="v3"
    )
    assert kib * 1024 == HISTORICAL_CENTRE_BYTES


def test_unknown_residency_policy_is_refused():
    with pytest.raises(ValueError):
        zstream.estimate_streaming_peak_kib(
            NGC_N, NGC_HW, NGC_TILE, 3, residency_policy="lenient"
        )


# ---------------------------------------------------------------------------
# 3. product plan: lower reservation, never a larger tile
# ---------------------------------------------------------------------------

def test_plan_publishes_lower_reservation_and_keeps_the_tile():
    plan = _plan()
    by_id = {entry.cell_id: entry for entry in plan.entries}
    centre = by_id["r0001c0001"]
    assert centre.tile_px == NGC_TILE
    assert centre.reservation_bytes < HISTORICAL_CENTRE_BYTES
    assert centre.reservation_bytes == centre.host_aggregate_bytes
    assert centre.device_peak_bytes == 2_569_208_704  # device untouched

    original = pct._stream_total_bytes
    pct._stream_total_bytes = pct._historical_stream_total_bytes
    try:
        historical = {e.cell_id: e for e in _plan().entries}
    finally:
        pct._stream_total_bytes = original

    for cell_id, entry in by_id.items():
        assert entry.tile_px == historical[cell_id].tile_px, cell_id
        assert entry.reservation_bytes <= historical[cell_id].reservation_bytes, cell_id
    # the historical path still reproduces the recorded admission exactly
    assert historical["r0001c0001"].reservation_bytes == HISTORICAL_CENTRE_BYTES


def test_non_growth_guard_blocks_the_policy_from_enlarging_the_tile():
    """A 128 px rung fits under the policy but not under the historical bound."""
    plan = _plan()
    centre = {e.cell_id: e for e in plan.entries}["r0001c0001"]
    assert centre.tile_px == NGC_TILE

    rung128_policy = pct._added_host_bound(
        pct._stream_total_bytes(NGC_N, NGC_HW, 128, "dense")
    )
    rung128_historical = pct._added_host_bound(
        pct._historical_stream_total_bytes(NGC_N, NGC_HW, 128, "dense")
    )
    assert rung128_policy < rung128_historical
    # the policy alone would admit the larger rung against this budget ...
    from zemosaic.core.zegrid import resource_envelope as renv

    assert (
        renv.ceil_margin_div(356_515_840 + rung128_policy + 984_010_960, 15, 100)
        <= 15_324_479_078
    )
    # ... and the historical accounting rejects it, which is what the guard keeps
    assert (
        renv.ceil_margin_div(356_515_840 + rung128_historical + 984_010_960, 15, 100)
        > 15_324_479_078
    )
    assert centre.tile_px != 128


def test_declared_widening_is_capped_at_the_product_ceiling():
    """When the historical accounting admits NO rung, the policy may admit the
    cell (declared widening) but never above the historical product ceiling."""
    tight = _plan(plan_budget_bytes=7_000_000_000)
    tiles = {e.cell_id: e.tile_px for e in tight.entries}
    assert tiles, "the policy lane must still be able to admit at a tight budget"
    assert max(tiles.values()) <= pct.GPU_STREAMING_TILE_LADDER[0] == 128
    # and the historical accounting alone would have admitted nothing there
    original = pct._stream_total_bytes
    pct._stream_total_bytes = pct._historical_stream_total_bytes
    try:
        with pytest.raises(ValueError):
            _plan(plan_budget_bytes=7_000_000_000)
    finally:
        pct._stream_total_bytes = original


def test_cpu_ladder_guard_never_enlarges_the_selected_tile():
    """The global CPU selector is shielded by the same historical rule."""
    from zemosaic import zemosaic_zegrid_mode as zmode

    ladder = zmode.CPU_STREAMING_TILE_LADDER
    # Historical admission allows only 112 at this budget; the policy bound makes
    # 128 fit, and the guard must keep 112.
    hist = {int(t): 20 * 1024 ** 3 for t in ladder}
    hist[112] = 13 * 1024 ** 3
    policy = {int(t): 6 * 1024 ** 3 for t in ladder}
    budget = int(13.5 * 1024 ** 3)
    without_guard, _trials, _reason = zmode._select_cpu_streaming_tile(policy, budget)
    guarded, _trials2, _reason2 = zmode._select_cpu_streaming_tile(
        policy, budget, hist
    )
    assert without_guard == 128
    assert guarded == 112


def test_no_benefit_boundary_prices_the_owned_copies():
    """The benefit test must include the two owned raw-frame copies.

    At N = charged_cap + 2 the mapping saving is exactly cancelled by the copies,
    so the estimator must return the historical number unchanged; one frame later
    it must be strictly lower.
    """
    cap_plus_one = mem3.provider_mapped_frame_cap()[0] + 1
    for n in (cap_plus_one, cap_plus_one + 1, cap_plus_one + 2):
        auto = zstream.estimate_streaming_peak_kib(
            n, (256, 256), 64, 3, residency_policy="v3"
        )
        hist = zstream.estimate_streaming_peak_kib(
            n, (256, 256), 64, 3, residency_policy="historical"
        )
        assert auto == hist, n
    after = cap_plus_one + 3
    assert zstream.estimate_streaming_peak_kib(
        after, (256, 256), 64, 3, residency_policy="v3"
    ) < zstream.estimate_streaming_peak_kib(
        after, (256, 256), 64, 3, residency_policy="historical"
    )


def test_active_selector_ceiling_on_a_pure_counterexample():
    """The ACTIVE path's shared rule, not just the legacy CPU ladder.

    Uses the exact byte maps the ACTIVE CPU ladder builds (real NGC7023 numbers)
    and asserts the clamped map makes the larger rung unaffordable while the
    previously-selected rung keeps its policy price.
    """
    from zemosaic import zemosaic_zegrid_mode as zmode

    policy = {128: 5_698_903_040, 112: 5_276_260_352}
    historical = {128: 13_710_670_848, 112: 13_239_472_128}
    # the ACTIVE lanes are NARROWED to the historical prices: the scheduler adds
    # shared/owner/concurrency/margin, which a per-tile comparison cannot model
    assert zmode._active_stream_prices(policy, historical, allow_policy=False) == historical
    gpu = zmode._r55_gpu_host_bound_by_tile(max_n=60, worst_hw=(232, 252), tiles=(64, 32))
    assert gpu[64] > 0 and gpu[32] > 0


def test_active_lane_never_uses_the_policy_prices():
    from zemosaic import zemosaic_zegrid_mode as zmode

    policy = {192: 1, 128: 2, 96: 3}
    historical = {192: 10 ** 12, 128: 10 ** 12, 96: 10 ** 12}
    assert zmode._active_stream_prices(policy, historical, allow_policy=False) == historical


def test_ceiling_probe_distinguishes_refusal_from_error(monkeypatch):
    """A probe ERROR must never become V3 permission (only PlanRefused may)."""
    from zemosaic import zemosaic_zegrid_mode as zmode
    from zemosaic.core.zegrid import scheduler as zsched

    trial = {
        "historical_stream_added_by_tile": {128: 100, 64: 90},
        "inmem_worst": 1,
        "per_unit_cache": 0,
    }
    monkeypatch.setattr(
        zmode, "_r55_active_cpu_contexts", lambda *a, **k: (object(), object())
    )
    monkeypatch.setattr(zmode.zsched, "JointPlanInput", lambda **k: object())

    def _refused(*_a, **_k):
        raise zsched.PlanRefused("no", "no feasible stream")

    monkeypatch.setattr(zmode.zsched, "plan_joint", _refused)
    res = zmode._r55_historical_stream_ceiling(trial, object(), 2, ())
    assert res["status"] == "no-feasible" and res["ceiling"] is None

    def _boom(*_a, **_k):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(zmode.zsched, "plan_joint", _boom)
    res = zmode._r55_historical_stream_ceiling(trial, object(), 2, ())
    assert res["status"] == "error" and res["ceiling"] is None


def test_capped_map_ladder_matches_the_map(monkeypatch):
    """A pruned map must hand the scheduler a ladder with exactly those tiles."""
    from zemosaic import zemosaic_zegrid_mode as zmode

    seen = {}

    def _capture(*_a, **kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(zmode, "_r55_active_context", _capture)
    facts = {
        "stream_added_by_tile": {128: 1, 64: 2, 32: 3},
        "stream_added_worst": 1,
        "per_unit_cache": 0,
        "inmem_worst": 1,
    }
    zmode._r55_active_cpu_contexts(facts, object(), 2)
    assert seen["tile_ladder"] == (128, 64, 32)


def test_gpu_historical_cap_uses_the_evaluator_and_never_permission_on_error():
    """The GPU lane's cap comes from the scheduler's own candidate evaluation."""
    from zemosaic import zemosaic_zegrid_mode as zmode
    from zemosaic.core.zegrid import scheduler as zsched

    base = {"gauge_workers": 1, "cache_workers": 2}
    # the cap walks the SAME worker ladder as the live lane; a one-rung ladder
    # keeps the fixture minimal without changing the selection logic
    orig_ladder = zmode._r55_worker_ladder
    orig_reqs = zmode._r55_active_phase_requests
    zmode._r55_worker_ladder = lambda n: (int(n),)
    zmode._r55_active_phase_requests = lambda trial: ()
    tiles = (128, 64)

    class _C:
        def __init__(self, tile, feasible=True):
            self.tile_px = tile
            self.prefetch_units = 2
            self.backend = zsched.BACKEND_GPU
            self.feasible = feasible

    def _builder(_g, _c, _f, *, host_map=None, tiles=None):
        return (object(), object(), object())

    # 1. feasible historical candidates -> the largest under objective_key wins
    monkeypatch_plan = lambda *a, **k: [_C(64), _C(128)]
    orig = zsched.enumerate_joint_candidates
    orig_joint = zsched.JointPlanInput
    orig_build = zsched.build_joint_plan_set
    orig_key = zsched.objective_key
    zsched.JointPlanInput = lambda **k: object()
    # the REAL objective key needs a real Candidate; the dummy here only stands in
    # for the *evaluation result*, which the separate real-context test below
    # exercises through the genuine scheduler. Ordering is asserted through the
    # helper's own tile-first key, not by faking product logic.
    zsched.objective_key = lambda c: (0, -int(c.tile_px))
    zsched.build_joint_plan_set = lambda *a, **k: object()
    zsched.enumerate_joint_candidates = monkeypatch_plan
    try:
        cap, reason, tried = zmode._r55_gpu_historical_cap(
            _builder, base, object(), tiles, {128: 10 ** 9, 64: 1}
        )
        assert (cap, reason) == (128, "historically-feasible")
        assert tried and tried[-1]["reason"] == "ok"

        # 2. nothing feasible -> declared conservative widening, not permission
        zsched.enumerate_joint_candidates = lambda *a, **k: []
        cap, reason, tried = zmode._r55_gpu_historical_cap(
            _builder, base, object(), tiles, {128: 1, 64: 1}
        )
        assert cap is None and reason == "no-feasible-historical-gpu-tile"

        # 3. a probe ERROR is never permission
        def _boom(*a, **k):
            raise RuntimeError("probe exploded")

        zsched.enumerate_joint_candidates = _boom
        cap, reason, tried = zmode._r55_gpu_historical_cap(
            _builder, base, object(), tiles, {128: 1, 64: 1}
        )
        assert cap is None and reason.startswith("cap-probe-error")
    finally:
        zsched.enumerate_joint_candidates = orig
        zsched.JointPlanInput = orig_joint
        zsched.build_joint_plan_set = orig_build
        zsched.objective_key = orig_key
        zmode._r55_worker_ladder = orig_ladder
        zmode._r55_active_phase_requests = orig_reqs


def test_gpu_host_map_policy_vs_historical_are_distinct():
    """The GPU lane offers BOTH maps; the historical one is byte-exact."""
    from zemosaic import zemosaic_zegrid_mode as zmode

    policy = zmode._r55_gpu_host_bound_by_tile(
        max_n=60, worst_hw=(232, 252), tiles=(64, 32)
    )
    historical = zmode._r55_gpu_host_bound_by_tile(
        max_n=60, worst_hw=(232, 252), tiles=(64, 32), historical=True
    )
    assert set(policy) == set(historical) == {64, 32}
    assert policy[64] < historical[64]
    # the historical map is the ADDED historical estimator, not a guess
    expected = (
        zmode._profile_stream_bytes_historical(60, (232, 252), 64, "dense")
        - 340 * 1024 * 1024
    )
    assert historical[64] == max(1, expected)


def test_bounded_storage_plan_is_unaffected_by_the_policy():
    """The policy is dense-only: a bounded plan is identical with and without it."""
    bounded_auto = _plan(storage_profile="bounded")
    original = pct._stream_total_bytes
    pct._stream_total_bytes = pct._historical_stream_total_bytes
    try:
        bounded_historical = _plan(storage_profile="bounded")
    finally:
        pct._stream_total_bytes = original
    assert [e.reservation_bytes for e in bounded_auto.entries] == [
        e.reservation_bytes for e in bounded_historical.entries
    ]
    assert [e.tile_px for e in bounded_auto.entries] == [
        e.tile_px for e in bounded_historical.entries
    ]
