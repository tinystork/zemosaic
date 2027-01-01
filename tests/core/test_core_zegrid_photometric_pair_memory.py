"""ZM-550 PERF-MEMORY-P1 — cold cached-pair memory estimator.

Pins the pure estimator against hand-computed reference arithmetic on the
published M16 / NGC 7023 / PER tuples, byte boundaries, partial geometry,
the empirical floor, invalid inputs and monotonicity. Also re-asserts the
existing published cached-pair admission (PER, 5 workers) to make the
distinction between that admission and these memory ceilings explicit.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_cached_pair_admission import (
    plan_cached_pair_admission,
)
from zemosaic.core.zegrid.photometric_pair_memory import (
    CachedPairMemory,
    estimate_cached_pair_memory,
)

MiB = 2 ** 20

# Published tuples (serial=A/C/N defaults, frame_count, parent, budget, live).
M16 = dict(
    max_bbox_px=2279632, frame_count=632, parent_bytes=959426075,
    ram_budget_bytes=19289040076, live_available_bytes=22493474816,
)
NGC = dict(
    max_bbox_px=8914455, frame_count=527, parent_bytes=1847085347,
    ram_budget_bytes=21050361446, live_available_bytes=22463410176,
)
PER_BUDGET = dict(
    max_bbox_px=8914455, frame_count=527, parent_bytes=1847085347,
    ram_budget_bytes=20050277990, live_available_bytes=17508143104,
)


def _ref(A, f, parent, budget, live, C=None, N=None):
    """Independent reference arithmetic for one estimate."""
    C = A if C is None else C
    N = C if N is None else N
    fixed = 512 * MiB + 65536 * f
    geometry = 13 * A + 35 * C + 64 * N
    floor = (5 * (300 * MiB + 96 * A) + 3) // 4
    worker = max(fixed + geometry, floor)
    ipc = 16 * MiB + A + 4 * math.ceil(A / 8)
    reserve = 256 * MiB
    step = worker + ipc
    plan = max(0, (budget - parent - reserve) // step)
    live_slots = max(0, (live - reserve) // step)
    return dict(
        fixed_bytes=fixed, geometry_bytes=geometry, empirical_floor_bytes=floor,
        worker_bytes=worker, ipc_bytes=ipc, reserve_bytes=reserve,
        step_bytes=step, plan_slots=plan, live_slots=live_slots,
    )


def _assert_matches(out, ref):
    for name, value in ref.items():
        assert getattr(out, name) == value, name


# ---------------------------------------------------------------------------
# Reference tuples (also pins the exact advertised numbers)
# ---------------------------------------------------------------------------

def test_m16_reference_tuple():
    out = estimate_cached_pair_memory(**M16)
    ref = _ref(2279632, 632, 959426075, 19289040076, 22493474816)
    _assert_matches(out, ref)
    assert out.worker_bytes == 833608448
    assert out.ipc_bytes == 20196664
    assert out.step_bytes == 853805112
    assert out.plan_slots == 21
    assert out.live_slots == 26


def test_ngc_reference_tuple():
    out = estimate_cached_pair_memory(**NGC)
    ref = _ref(8914455, 527, 1847085347, 21050361446, 22463410176)
    _assert_matches(out, ref)
    assert out.worker_bytes == 1569827344
    assert out.ipc_bytes == 30148899
    assert out.step_bytes == 1599976243
    assert out.plan_slots == 11
    assert out.live_slots == 13


def test_per_reference_tuple_and_published_admission_distinction():
    out = estimate_cached_pair_memory(**PER_BUDGET)
    ref = _ref(8914455, 527, 1847085347, 20050277990, 17508143104)
    _assert_matches(out, ref)
    assert out.step_bytes == 1599976243
    assert out.plan_slots == 11
    assert out.live_slots == 10

    # The existing published admission on the same PER geometry/limits
    # still admits 5 workers; that is a worker-count decision, not these
    # memory ceilings.
    admission = plan_cached_pair_admission(
        serial_peak_bytes=1847085347,
        max_bbox_px=8914455,
        frame_count=527,
        ram_budget_bytes=20050277990,
        live_available_bytes=17508143104,
        cpu_slots=16,
        requested_workers=7,
        legacy_worker_limit=7,
        pair_count=5215,
        parent_daemon=False,
    )
    assert admission.pool_workers == 5
    assert admission.reason == "admitted"


# ---------------------------------------------------------------------------
# Defaults, partial geometry, floor, boundaries
# ---------------------------------------------------------------------------

def test_defaults_and_partial_geometry():
    A, f, parent, budget, live = 1_000_000, 2, 500_000_000, 4_000_000_000, 3_000_000_000
    default = estimate_cached_pair_memory(
        max_bbox_px=A, frame_count=f, parent_bytes=parent,
        ram_budget_bytes=budget, live_available_bytes=live,
    )
    assert (default.max_crop_px, default.max_common_px) == (A, A)
    _assert_matches(default, _ref(A, f, parent, budget, live))

    # Partial geometry: crop and common maxima strictly smaller.
    partial = estimate_cached_pair_memory(
        max_bbox_px=A, frame_count=f, parent_bytes=parent,
        ram_budget_bytes=budget, live_available_bytes=live,
        max_crop_px=400_000, max_common_px=0,
    )
    assert partial.geometry_bytes == 13 * A + 35 * 400_000 + 64 * 0
    _assert_matches(partial, _ref(A, f, parent, budget, live, 400_000, 0))
    # ipc depends only on A.
    assert partial.ipc_bytes == default.ipc_bytes
    # Geometry is monotone in lower crop only through its own terms.
    assert partial.geometry_bytes < default.geometry_bytes
    assert partial.worker_bytes <= default.worker_bytes

    # N defaults to C when omitted.
    common_default = estimate_cached_pair_memory(
        max_bbox_px=A, frame_count=f, parent_bytes=parent,
        ram_budget_bytes=budget, live_available_bytes=live,
        max_crop_px=400_000,
    )
    assert common_default.max_common_px == 400_000
    _assert_matches(
        common_default, _ref(A, f, parent, budget, live, 400_000, 400_000),
    )


def test_empirical_floor_binds_for_large_planes():
    A, f, parent = 20_000_000, 2, 1_000_000
    big_budget = 100_000_000_000
    out = estimate_cached_pair_memory(
        max_bbox_px=A, frame_count=f, parent_bytes=parent,
        ram_budget_bytes=big_budget, live_available_bytes=big_budget,
    )
    ref = _ref(A, f, parent, big_budget, big_budget)
    assert out.empirical_floor_bytes == 2_793_216_000
    assert out.fixed_bytes + out.geometry_bytes < out.empirical_floor_bytes
    assert out.worker_bytes == out.empirical_floor_bytes
    _assert_matches(out, ref)

    # Small planes: fixed+geometry wins over the floor.
    small = estimate_cached_pair_memory(
        max_bbox_px=1000, frame_count=2, parent_bytes=parent,
        ram_budget_bytes=big_budget, live_available_bytes=big_budget,
    )
    assert small.worker_bytes == small.fixed_bytes + small.geometry_bytes
    assert small.worker_bytes > small.empirical_floor_bytes


def test_byte_boundaries():
    A, f = 2000, 3
    parent = 600_000_000
    probe = estimate_cached_pair_memory(
        max_bbox_px=A, frame_count=f, parent_bytes=parent,
        ram_budget_bytes=10 ** 15, live_available_bytes=10 ** 15,
    )
    step, reserve = probe.step_bytes, probe.reserve_bytes

    def slots(budget, live):
        out = estimate_cached_pair_memory(
            max_bbox_px=A, frame_count=f, parent_bytes=parent,
            ram_budget_bytes=budget, live_available_bytes=live,
        )
        return out.plan_slots, out.live_slots

    # Exactly parent+reserve -> 0 slots; one step more -> 1; one byte short -> 0.
    base = parent + reserve
    assert slots(base, reserve) == (0, 0)
    assert slots(base + step - 1, reserve + step - 1) == (0, 0)
    assert slots(base + step, reserve + step) == (1, 1)
    assert slots(base + 2 * step - 1, reserve + 2 * step - 1) == (1, 1)
    assert slots(base + 2 * step, reserve + 2 * step) == (2, 2)
    # Live budget has no parent term (parent already counted on plan side).
    assert slots(10 ** 15, reserve + step)[1] == 1


# ---------------------------------------------------------------------------
# Monotonicity and invalid inputs
# ---------------------------------------------------------------------------

def test_monotonicity():
    common = dict(
        frame_count=4, parent_bytes=700_000_000,
        ram_budget_bytes=8_000_000_000, live_available_bytes=6_000_000_000,
    )
    prev_worker = prev_step = -1
    prev_plan = prev_live = 10 ** 30
    for A in (1000, 50_000, 500_000, 5_000_000):
        out = estimate_cached_pair_memory(max_bbox_px=A, **common)
        assert out.worker_bytes >= prev_worker
        assert out.step_bytes >= prev_step
        prev_worker, prev_step = out.worker_bytes, out.step_bytes
    # Larger budgets never reduce slots, larger live never reduces live_slots.
    base = estimate_cached_pair_memory(max_bbox_px=100_000, **common)
    more = estimate_cached_pair_memory(
        max_bbox_px=100_000, frame_count=4, parent_bytes=700_000_000,
        ram_budget_bytes=16_000_000_000, live_available_bytes=12_000_000_000,
    )
    assert more.plan_slots >= base.plan_slots
    assert more.live_slots >= base.live_slots


def test_integer_scalars_accepted_and_converted():
    out = estimate_cached_pair_memory(
        max_bbox_px=np.int64(2279632),
        frame_count=np.int32(632),
        parent_bytes=np.uint64(959426075),
        ram_budget_bytes=np.int64(19289040076),
        live_available_bytes=np.int64(22493474816),
        max_crop_px=np.int64(2279632),
        max_common_px=np.int64(2279632),
    )
    assert isinstance(out.max_bbox_px, int)
    assert isinstance(out.step_bytes, int)
    _assert_matches(out, _ref(2279632, 632, 959426075, 19289040076, 22493474816))


@pytest.mark.parametrize("bad", [
    True, False, np.bool_(True), 1.0, np.float32(1.0), "1", None, -1, 0,
])
def test_invalid_geometry_inputs_rejected(bad):
    kwargs = dict(
        max_bbox_px=10000, frame_count=2, parent_bytes=1000,
        ram_budget_bytes=10 ** 9, live_available_bytes=10 ** 9,
    )
    for name in ("max_bbox_px", "frame_count", "parent_bytes"):
        with pytest.raises(ValueError):
            estimate_cached_pair_memory(**{**kwargs, name: bad})
    # None is the documented default for the two maxima; 0 is legal for common.
    if bad is not None:
        with pytest.raises(ValueError):
            estimate_cached_pair_memory(**{**kwargs, "max_crop_px": bad})
    if bad is not None and bad != 0:
        with pytest.raises(ValueError):
            estimate_cached_pair_memory(**{**kwargs, "max_common_px": bad})


def test_geometry_relations_and_bounds():
    base = dict(
        frame_count=2, parent_bytes=1000,
        ram_budget_bytes=10 ** 9, live_available_bytes=10 ** 9,
    )
    with pytest.raises(ValueError):
        estimate_cached_pair_memory(max_bbox_px=1000, **base, max_crop_px=1001)
    with pytest.raises(ValueError):
        estimate_cached_pair_memory(max_bbox_px=1000, **base, max_crop_px=500, max_common_px=501)
    with pytest.raises(ValueError):
        estimate_cached_pair_memory(max_bbox_px=1000, frame_count=1, **{
            k: v for k, v in base.items() if k != "frame_count"
        })
    # N=0 is legal.
    out = estimate_cached_pair_memory(
        max_bbox_px=1000, **base, max_common_px=0,
    )
    assert out.max_common_px == 0
    assert out.geometry_bytes == 13 * 1000 + 35 * 1000


@pytest.mark.parametrize("budget_name", ["ram_budget_bytes", "live_available_bytes"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, True, False, np.bool_(True), "x", None])
def test_invalid_budgets_fail_closed_with_memory_error(budget_name, bad):
    kwargs = dict(
        max_bbox_px=10000, frame_count=2, parent_bytes=1000,
        ram_budget_bytes=10 ** 9, live_available_bytes=10 ** 9,
    )
    kwargs[budget_name] = bad
    with pytest.raises(MemoryError):
        estimate_cached_pair_memory(**kwargs)


def test_parent_above_budget_fails_closed():
    with pytest.raises(MemoryError):
        estimate_cached_pair_memory(
            max_bbox_px=1000, frame_count=2, parent_bytes=2_000_000_000,
            ram_budget_bytes=1_999_999_999, live_available_bytes=10 ** 9,
        )
    # Equality is allowed and yields zero slots.
    out = estimate_cached_pair_memory(
        max_bbox_px=1000, frame_count=2, parent_bytes=1_999_999_999,
        ram_budget_bytes=1_999_999_999, live_available_bytes=10 ** 9,
    )
    assert out.plan_slots == 0


def test_large_python_ints_do_not_overflow():
    A = 2 ** 62
    out = estimate_cached_pair_memory(
        max_bbox_px=A, frame_count=2, parent_bytes=10 ** 18,
        ram_budget_bytes=10 ** 24, live_available_bytes=10 ** 24,
    )
    assert out.geometry_bytes == 13 * A + 35 * A + 64 * A
    assert out.ipc_bytes == 16 * MiB + A + 4 * ((A + 7) // 8)
    assert out.plan_slots > 0


def test_result_is_frozen_dataclass():
    out = estimate_cached_pair_memory(**M16)
    assert isinstance(out, CachedPairMemory)
    with pytest.raises(Exception):
        out.worker_bytes = 0


# ---------------------------------------------------------------------------
# NumPy time scalars (regression: np.timedelta64 subclasses np.integer)
# ---------------------------------------------------------------------------

_GEOMETRY_INPUTS = (
    "max_bbox_px", "frame_count", "parent_bytes",
    "max_crop_px", "max_common_px",
)
_BUDGET_INPUTS = ("ram_budget_bytes", "live_available_bytes")


@pytest.mark.parametrize("unit", ["ns", "s"])
@pytest.mark.parametrize("name", _GEOMETRY_INPUTS)
def test_numpy_timedelta_rejected_for_geometry_inputs(name, unit):
    valid = {
        "max_bbox_px": 2279632,
        "frame_count": 632,
        "parent_bytes": 959426075,
        "max_crop_px": 2279632,
        "max_common_px": 2279632,
        "ram_budget_bytes": 19289040076,
        "live_available_bytes": 22493474816,
    }
    kwargs = dict(
        max_bbox_px=valid["max_bbox_px"],
        frame_count=valid["frame_count"],
        parent_bytes=valid["parent_bytes"],
        ram_budget_bytes=valid["ram_budget_bytes"],
        live_available_bytes=valid["live_available_bytes"],
    )
    kwargs[name] = np.timedelta64(valid[name], unit)
    with pytest.raises(ValueError):
        estimate_cached_pair_memory(**kwargs)


@pytest.mark.parametrize("unit", ["ns", "s"])
@pytest.mark.parametrize("name", _BUDGET_INPUTS)
def test_numpy_timedelta_rejected_for_budget_inputs(name, unit):
    valid = {
        "ram_budget_bytes": 19289040076,
        "live_available_bytes": 22493474816,
    }
    kwargs = dict(
        max_bbox_px=2279632,
        frame_count=632,
        parent_bytes=959426075,
        ram_budget_bytes=19289040076,
        live_available_bytes=22493474816,
    )
    kwargs[name] = np.timedelta64(valid[name], unit)
    with pytest.raises(MemoryError):
        estimate_cached_pair_memory(**kwargs)


def test_valid_signed_and_unsigned_numpy_ints_still_work():
    A = 2279632 // 1024
    out = estimate_cached_pair_memory(
        max_bbox_px=np.int16(A),
        frame_count=np.uint8(2),
        parent_bytes=np.int64(959426075),
        ram_budget_bytes=np.uint64(19289040076),
        live_available_bytes=np.uint32(4294000000),
        max_crop_px=np.int32(2000),
        max_common_px=np.uint16(1500),
    )
    assert out.max_bbox_px == A
    assert out.frame_count == 2
    _assert_matches(
        out, _ref(A, 2, 959426075, 19289040076, 4294000000, 2000, 1500),
    )


def test_published_tuples_unchanged_by_predicate_fix():
    out = estimate_cached_pair_memory(**NGC)
    _assert_matches(out, _ref(8914455, 527, 1847085347, 21050361446, 22463410176))
    assert out.step_bytes == 1599976243
    assert (out.plan_slots, out.live_slots) == (11, 13)

