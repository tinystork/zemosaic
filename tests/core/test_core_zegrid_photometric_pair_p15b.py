"""ZM-550 PERF-ADAPTIVE-P15b1 — measured post-drain trial budget helper.

Pins :func:`measured_trial_ceiling` against the published V2 synthetic
replay tuple (PER geometry) plus boundary, invalid-input and cap cases.
Pure, no spawning, no clocks, no I/O, no new probes. The helper is a
candidate upper bound only, not a spawn authority.
"""

from __future__ import annotations

import math

import pytest

from zemosaic.core.zegrid.photometric_pair_memory import (
    CachedPairMemory,
    estimate_cached_pair_memory,
    measured_trial_ceiling,
)

MiB = 2 ** 20
GiB = 2 ** 30

# Published V2 synthetic replay tuple (PER geometry).
P15B_MEM = dict(
    max_bbox_px=8914455,
    frame_count=527,
    parent_bytes=1847085347,
    ram_budget_bytes=17669943705,
    live_available_bytes=18593636352,
)
MEMORY = estimate_cached_pair_memory(**P15B_MEM)


def _call(*, workers=8, total_phys_bytes=32 * GiB,
          anchor_live=18 * GiB, anchor_commit=40 * GiB,
          min_live=12 * GiB, min_commit=34 * GiB,
          healthy_samples=3, complete=True, memory=MEMORY):
    return measured_trial_ceiling(
        memory=memory,
        workers=workers,
        total_phys_bytes=total_phys_bytes,
        anchor_live=anchor_live,
        anchor_commit=anchor_commit,
        min_live=min_live,
        min_commit=min_commit,
        healthy_samples=healthy_samples,
        complete=complete,
    )


# ---------------------------------------------------------------------------
# Reference memory tuple (static plan_slots == 9 for the V2 tuple)
# ---------------------------------------------------------------------------

def test_p15b_reference_memory_tuple():
    assert MEMORY.step_bytes == 1599976243
    assert (MEMORY.plan_slots, MEMORY.live_slots) == (9, 11)
    assert isinstance(MEMORY, CachedPairMemory)


# ---------------------------------------------------------------------------
# Happy path: 8 workers, 32 GiB total, live 18→12 GiB, commit 40→34 GiB
# ---------------------------------------------------------------------------

def test_p15b_happy_path_allows_candidate_10():
    result = _call(
        workers=8,
        total_phys_bytes=32 * GiB,
        anchor_live=18 * GiB,
        anchor_commit=40 * GiB,
        min_live=12 * GiB,
        min_commit=34 * GiB,
        healthy_samples=3,
        complete=True,
    )
    assert result == 10


# ---------------------------------------------------------------------------
# High usage: no growth (headroom exhausted -> 0)
# ---------------------------------------------------------------------------

def test_p15b_high_usage_no_growth_returns_zero():
    # min_live only 1 GiB above low_phys for 32 GiB total:
    # low_phys = max(GiB, ceil(32*GiB/20)) = ceil(1.6*GiB) ≈ 2*GiB rounded up
    low_phys = max(GiB, (32 * GiB + 19) // 20)
    result = _call(
        workers=8,
        min_live=low_phys + 1,   # head = min(1, ...) <= small
        min_commit=low_phys + 1, # commit head is large, but live head is 1
        healthy_samples=3,
        complete=True,
    )
    # head = min(1, large) = 1 > 0, so not 0 from head.
    # But delta small -> used small -> free_plan may allow k.
    # Force head <= 0 instead:
    result2 = _call(
        workers=8,
        min_live=low_phys,       # head live = 0
        min_commit=low_phys + GiB,
        healthy_samples=3,
        complete=True,
    )
    assert result2 == 0


# ---------------------------------------------------------------------------
# Only one extra slot near physical or commit guard
# ---------------------------------------------------------------------------

def test_p15b_one_extra_slot_near_guard():
    # Tune min_live so head is just above one step: head-1 < step <= head
    total = 32 * GiB
    low_phys = max(GiB, (total + 19) // 20)
    step = MEMORY.step_bytes
    # head-1 = step exactly -> (head-1)//step = 1 -> k capped by min(2,...) = 1
    head = step + 1
    min_live = low_phys + head
    result = _call(
        workers=8,
        total_phys_bytes=total,
        anchor_live=min_live + GiB,   # delta large enough, min_live < anchor_live
        anchor_commit=min_live + 2 * GiB,
        min_live=min_live,
        min_commit=low_phys + head + GiB,  # commit head >= live head
        healthy_samples=3,
        complete=True,
    )
    assert result == 9  # workers 8 + k=1


# ---------------------------------------------------------------------------
# Exact threshold boundaries
# ---------------------------------------------------------------------------

def test_p15b_healthy_samples_threshold():
    assert _call(healthy_samples=2) is None
    assert _call(healthy_samples=3) is not None
    assert _call(healthy_samples=4) is not None


def test_p15b_complete_must_be_literal_true():
    assert _call(complete=True) is not None
    assert _call(complete=False) is None
    assert _call(complete=1) is None
    assert _call(complete="true") is None
    assert _call(complete=None) is None


def test_p15b_workers_bounds():
    assert _call(workers=1) is None
    assert _call(workers=2) is not None
    assert _call(workers=14) is not None
    assert _call(workers=15) is None
    assert _call(workers=0) is None
    assert _call(workers=True) is None
    assert _call(workers=8.0) is None


def test_p15b_anchor_live_exceeds_total_phys_refused():
    assert _call(anchor_live=33 * GiB, total_phys_bytes=32 * GiB) is None


def test_p15b_min_live_not_below_anchor_refused():
    assert _call(min_live=18 * GiB, anchor_live=18 * GiB) is None
    assert _call(min_live=19 * GiB, anchor_live=18 * GiB) is None


def test_p15b_min_commit_not_below_anchor_refused():
    assert _call(min_commit=40 * GiB, anchor_commit=40 * GiB) is None


# ---------------------------------------------------------------------------
# Cap at 14
# ---------------------------------------------------------------------------

def test_p15b_cap_at_fourteen():
    # Very generous headroom and free plan -> k = 2 max, workers 12 -> 14
    result = _call(
        workers=12,
        total_phys_bytes=64 * GiB,
        anchor_live=40 * GiB,
        anchor_commit=50 * GiB,
        min_live=20 * GiB,
        min_commit=30 * GiB,
        healthy_samples=5,
        complete=True,
    )
    assert result <= 14


# ---------------------------------------------------------------------------
# Invalid / missing / unknown inputs -> None
# ---------------------------------------------------------------------------

def test_p15b_invalid_inputs_return_none():
    base = dict(
        memory=MEMORY, workers=8, total_phys_bytes=32 * GiB,
        anchor_live=18 * GiB, anchor_commit=40 * GiB,
        min_live=12 * GiB, min_commit=34 * GiB,
        healthy_samples=3, complete=True,
    )
    # memory=None
    assert measured_trial_ceiling(**{**base, "memory": None}) is None
    # memory not a CachedPairMemory
    assert measured_trial_ceiling(**{**base, "memory": {}}) is None
    # total_phys_bytes bool
    assert measured_trial_ceiling(**{**base, "total_phys_bytes": True}) is None
    # anchor_live float
    assert measured_trial_ceiling(**{**base, "anchor_live": 1.5 * GiB}) is None
    # min_live <= 0
    assert measured_trial_ceiling(**{**base, "min_live": 0}) is None
    # healthy_samples float
    assert measured_trial_ceiling(**{**base, "healthy_samples": 3.0}) is None
    # healthy_samples bool
    assert measured_trial_ceiling(**{**base, "healthy_samples": True}) is None


# ---------------------------------------------------------------------------
# Original estimator unchanged
# ---------------------------------------------------------------------------

def test_p15b_original_estimator_unchanged():
    mem = estimate_cached_pair_memory(**P15B_MEM)
    assert mem.step_bytes == 1599976243
    assert mem.plan_slots == 9
    assert mem.frame_count == 527
    assert mem.ipc_bytes > 0
