"""ZM-550-M3d7j3 — pure projection-cache admission sizing tests (synthetic).

All expectations use independent literal arithmetic. No real corpus, no image
allocation, no system RAM reading (the admission function does not read the
system), and no runtime/pool wiring. numpy scalars are exercised only through
the shared validation helpers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_projection_admission import (
    ProjectionAdmission,
    plan_projection_admission,
)

MiB = 2 ** 20

# Synthetic model constants (see module docstring): S, A, n.
S = 4_000_000
A = 2_000_000
N = 20
SERIAL = 10_000_000

# Literal oracle terms (independent arithmetic).
WORKER = 512 * MiB + 64 * S + 512 * A  # 1_816_870_912
SLOT = 13 * A  # 26_000_000
IPC = 16 * MiB  # 16_777_216
STEP = WORKER + SLOT + IPC  # 1_859_648_128
RESERVE = 256 * MiB + 65536 * N  # 269_746_176

RAM_2 = SERIAL + RESERVE + 2 * STEP  # 3_999_042_432
LIVE_2 = RESERVE + 2 * STEP  # 3_989_042_432
RAM_12 = SERIAL + RESERVE + 12 * STEP  # 22_595_523_712
LIVE_12 = RESERVE + 12 * STEP  # 22_585_523_712

HUGE = 10 ** 15


def _kwargs(**overrides):
    base = dict(
        serial_peak_bytes=SERIAL,
        max_source_px=S,
        max_bbox_px=A,
        frame_count=N,
        ram_budget_bytes=HUGE,
        live_available_bytes=HUGE,
        cpu_slots=16,
        requested_workers=12,
        legacy_worker_limit=12,
        parent_daemon=False,
    )
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Literal oracle / field exposure
# ---------------------------------------------------------------------------


def test_exposes_all_terms_and_limits():
    result = plan_projection_admission(**_kwargs())
    assert isinstance(result, ProjectionAdmission)
    assert result.worker_bytes == WORKER
    assert result.slot_bytes == SLOT
    assert result.ipc_per_slot_bytes == IPC
    assert result.step_bytes == STEP
    assert result.reserve_bytes == RESERVE
    assert result.ram_budget_bytes == HUGE
    assert result.live_available_bytes == HUGE
    assert result.requested_workers == 12
    assert result.legacy_worker_limit == 12
    assert result.cpu_slots == 16
    assert result.max_source_px == S
    assert result.max_bbox_px == A
    assert result.frame_count == N
    assert result.pool_workers == 12
    assert result.reason == "admitted"
    assert result.parallel_extra_bytes == RESERVE + 12 * STEP
    assert result.parallel_peak_bytes == SERIAL + RESERVE + 12 * STEP


def test_frozen_dataclass():
    result = plan_projection_admission(**_kwargs())
    assert dataclasses.is_dataclass(result)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.pool_workers = 3  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Exact byte thresholds: ram (plan) budget, other budget large
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "workers, threshold",
    [(2, RAM_2), (12, RAM_12)],
)
def test_ram_budget_exact_thresholds(workers, threshold):
    below = plan_projection_admission(
        **_kwargs(ram_budget_bytes=threshold - 1)
    )
    exact = plan_projection_admission(
        **_kwargs(ram_budget_bytes=threshold)
    )
    above = plan_projection_admission(
        **_kwargs(ram_budget_bytes=threshold + 1)
    )
    expected_below = workers - 1 if workers > 2 else 0
    assert below.pool_workers == expected_below
    assert below.plan_slots == workers - 1
    assert exact.pool_workers == workers
    assert exact.plan_slots == workers
    assert above.pool_workers == workers
    assert above.plan_slots == workers
    # No admission beyond the budget, ever (including serial_peak offset).
    assert exact.parallel_peak_bytes == threshold
    assert below.parallel_peak_bytes <= threshold - 1
    assert above.parallel_peak_bytes <= threshold + 1


def test_ram_budget_one_byte_below_two_forces_serial_and_does_not_exceed_budget():
    result = plan_projection_admission(**_kwargs(ram_budget_bytes=RAM_2 - 1))
    assert result.pool_workers == 0
    assert result.reason == "plan_budget"
    assert result.parallel_extra_bytes == 0
    assert result.parallel_peak_bytes == SERIAL


# ---------------------------------------------------------------------------
# Exact byte thresholds: live budget, ram budget large
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "workers, threshold",
    [(2, LIVE_2), (12, LIVE_12)],
)
def test_live_budget_exact_thresholds(workers, threshold):
    below = plan_projection_admission(
        **_kwargs(live_available_bytes=threshold - 1)
    )
    exact = plan_projection_admission(
        **_kwargs(live_available_bytes=threshold)
    )
    above = plan_projection_admission(
        **_kwargs(live_available_bytes=threshold + 1)
    )
    expected_below = workers - 1 if workers > 2 else 0
    assert below.pool_workers == expected_below
    assert below.live_slots == workers - 1
    assert exact.pool_workers == workers
    assert exact.live_slots == workers
    assert above.pool_workers == workers
    assert above.live_slots == workers
    # Live budget must cover reserve plus all admitted workers.
    assert exact.parallel_extra_bytes == threshold
    assert below.parallel_extra_bytes <= threshold - 1
    assert above.parallel_extra_bytes <= threshold + 1


def test_live_budget_one_byte_below_two_forces_serial():
    result = plan_projection_admission(**_kwargs(live_available_bytes=LIVE_2 - 1))
    assert result.pool_workers == 0
    assert result.reason == "live_budget"
    assert result.parallel_peak_bytes == SERIAL


# ---------------------------------------------------------------------------
# serial_peak vs ram budget
# ---------------------------------------------------------------------------


def test_serial_peak_equal_to_ram_budget_is_allowed_but_serial():
    result = plan_projection_admission(
        **_kwargs(serial_peak_bytes=50_000_000, ram_budget_bytes=50_000_000)
    )
    assert result.pool_workers == 0
    assert result.reason == "plan_budget"
    assert result.plan_slots == 0


def test_serial_peak_above_ram_budget_raises_memory_error():
    with pytest.raises(MemoryError):
        plan_projection_admission(
            **_kwargs(serial_peak_bytes=50_000_001, ram_budget_bytes=50_000_000)
        )


def test_serial_peak_above_ram_budget_raises_even_for_daemon():
    with pytest.raises(MemoryError):
        plan_projection_admission(
            **_kwargs(
                serial_peak_bytes=50_000_001,
                ram_budget_bytes=50_000_000,
                parent_daemon=True,
            )
        )


# ---------------------------------------------------------------------------
# Caps: daemon, cpu, legacy, requested, frame_count, portable ceiling
# ---------------------------------------------------------------------------


def test_daemon_forces_serial_with_zero_extra():
    result = plan_projection_admission(**_kwargs(parent_daemon=True))
    assert result.pool_workers == 0
    assert result.reason == "daemon"
    assert result.parallel_extra_bytes == 0
    assert result.parallel_peak_bytes == SERIAL


def test_cpu_cap_limits_workers():
    assert plan_projection_admission(**_kwargs(cpu_slots=3)).pool_workers == 3
    result = plan_projection_admission(**_kwargs(cpu_slots=1))
    assert result.pool_workers == 0
    assert result.reason == "cpu_limit"


def test_legacy_cap_limits_workers():
    assert plan_projection_admission(
        **_kwargs(legacy_worker_limit=5)
    ).pool_workers == 5
    result = plan_projection_admission(**_kwargs(legacy_worker_limit=0))
    assert result.pool_workers == 0
    assert result.reason == "legacy_limit"


def test_requested_cap_and_low_requested_forces_serial():
    assert plan_projection_admission(
        **_kwargs(requested_workers=4)
    ).pool_workers == 4
    result = plan_projection_admission(**_kwargs(requested_workers=1))
    assert result.pool_workers == 0
    assert result.reason == "worker_limit"


def test_single_frame_forces_serial():
    result = plan_projection_admission(**_kwargs(frame_count=1))
    assert result.pool_workers == 0
    assert result.reason == "insufficient_work"
    assert result.reserve_bytes == 256 * MiB + 65536
    assert result.parallel_peak_bytes == SERIAL


def test_frame_count_caps_parallel_workers():
    result = plan_projection_admission(**_kwargs(frame_count=7))
    assert result.pool_workers == 7
    assert result.reason == "admitted"


def test_no_arbitrary_cap_of_two_allows_twelve_workers():
    result = plan_projection_admission(
        **_kwargs(
            ram_budget_bytes=RAM_12,
            live_available_bytes=LIVE_12,
            requested_workers=12,
            legacy_worker_limit=12,
            cpu_slots=12,
        )
    )
    assert result.pool_workers == 12
    assert result.parallel_peak_bytes == RAM_12
    assert result.parallel_extra_bytes == LIVE_12


def test_portable_ceiling_caps_workers_at_61():
    result = plan_projection_admission(
        **_kwargs(
            frame_count=100,
            requested_workers=100,
            legacy_worker_limit=100,
            cpu_slots=100,
        )
    )
    assert result.pool_workers == 61
    reserve_100 = 256 * MiB + 65536 * 100
    assert result.parallel_extra_bytes == reserve_100 + 61 * STEP


def test_reduced_live_bytes_only_reduce_workers():
    full = plan_projection_admission(
        **_kwargs(ram_budget_bytes=RAM_12, live_available_bytes=LIVE_12)
    )
    reduced = plan_projection_admission(
        **_kwargs(ram_budget_bytes=RAM_12, live_available_bytes=LIVE_2)
    )
    assert full.pool_workers == 12
    assert reduced.pool_workers == 2


# ---------------------------------------------------------------------------
# Malformed entries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("max_source_px", 0),
        ("max_source_px", -1),
        ("max_bbox_px", 0),
        ("max_bbox_px", -5),
        ("frame_count", 0),
        ("frame_count", -2),
        ("serial_peak_bytes", 0),
        ("serial_peak_bytes", -1),
        ("cpu_slots", -1),
        ("requested_workers", -1),
        ("legacy_worker_limit", -1),
        ("max_source_px", True),
        ("max_bbox_px", False),
        ("frame_count", True),
        ("cpu_slots", True),
        ("requested_workers", True),
        ("legacy_worker_limit", True),
        ("max_source_px", 10.0),
        ("max_bbox_px", "100"),
        ("frame_count", None),
        ("cpu_slots", 2.5),
        ("requested_workers", [2]),
        ("legacy_worker_limit", (2,)),
    ],
)
def test_malformed_plain_int_inputs_raise_value_error(field, bad_value):
    with pytest.raises(ValueError):
        plan_projection_admission(**_kwargs(**{field: bad_value}))


@pytest.mark.parametrize("bad_value", [1, 0, "true", None, 1.0])
def test_parent_daemon_must_be_strict_bool(bad_value):
    with pytest.raises(ValueError):
        plan_projection_admission(**_kwargs(parent_daemon=bad_value))


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("ram_budget_bytes", 0),
        ("ram_budget_bytes", -1),
        ("ram_budget_bytes", True),
        ("ram_budget_bytes", 1.0),
        ("ram_budget_bytes", "1024"),
        ("ram_budget_bytes", None),
        ("live_available_bytes", 0),
        ("live_available_bytes", -10),
        ("live_available_bytes", False),
        ("live_available_bytes", 2.0),
        ("live_available_bytes", "big"),
    ],
)
def test_invalid_budgets_fail_closed_with_memory_error(field, bad_value):
    with pytest.raises(MemoryError):
        plan_projection_admission(**_kwargs(**{field: bad_value}))


def test_numpy_bool_parent_daemon_is_rejected():
    # np.bool_ is not a strict Python bool.
    with pytest.raises(ValueError):
        plan_projection_admission(**_kwargs(parent_daemon=np.bool_(True)))


# ---------------------------------------------------------------------------
# NumPy integer scalars (large, beyond int32) convert to Python int
# ---------------------------------------------------------------------------


def test_numpy_large_integer_scalars_equal_python_ints():
    expected = plan_projection_admission(
        **_kwargs(
            ram_budget_bytes=RAM_12,
            live_available_bytes=LIVE_12,
            frame_count=N,
        )
    )
    result = plan_projection_admission(
        serial_peak_bytes=np.int64(SERIAL),
        max_source_px=np.int64(S),
        max_bbox_px=np.int32(A),
        frame_count=np.int64(N),
        ram_budget_bytes=np.int64(RAM_12),
        live_available_bytes=np.int64(LIVE_12),
        cpu_slots=np.int64(16),
        requested_workers=np.int32(12),
        legacy_worker_limit=np.int64(12),
        parent_daemon=False,
    )
    assert result == expected
    assert type(result.worker_bytes) is int
    assert type(result.parallel_peak_bytes) is int


def test_numpy_uint_and_large_int_no_overflow():
    big_serial = 2 ** 40
    result = plan_projection_admission(
        **_kwargs(
            serial_peak_bytes=np.int64(big_serial),
            ram_budget_bytes=np.uint64(big_serial + RESERVE + 2 * STEP),
            live_available_bytes=np.uint64(RESERVE + 2 * STEP),
        )
    )
    assert result.serial_peak_bytes == big_serial
    assert result.pool_workers == 2
    assert result.parallel_peak_bytes == big_serial + RESERVE + 2 * STEP


def test_numpy_malformed_values_rejected():
    with pytest.raises(ValueError):
        plan_projection_admission(**_kwargs(max_source_px=np.int64(0)))
    with pytest.raises(ValueError):
        plan_projection_admission(**_kwargs(requested_workers=np.int64(-1)))
    with pytest.raises(MemoryError):
        plan_projection_admission(**_kwargs(ram_budget_bytes=np.int64(0)))


# ---------------------------------------------------------------------------
# Large historical frame counts: explicit independent amounts, no images
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "frames, reserve",
    [
        (632, 309_854_208),
        (6833, 716_242_944),
        (20000, 1_579_155_456),
    ],
)
def test_large_frame_counts_explicit_amounts_without_images(frames, reserve):
    # reserve = 256 MiB + 65536 * frames; step untouched by history.
    ram = 10 ** 15
    live = 10 ** 15
    result = plan_projection_admission(
        **_kwargs(
            frame_count=frames,
            ram_budget_bytes=ram,
            live_available_bytes=live,
        )
    )
    assert result.reserve_bytes == reserve
    assert result.step_bytes == STEP
    assert result.pool_workers == 12
    assert result.parallel_extra_bytes == reserve + 12 * STEP
    assert result.parallel_peak_bytes == SERIAL + reserve + 12 * STEP
    # No allocation beyond budget could be authorized.
    assert result.parallel_peak_bytes <= ram


@pytest.mark.parametrize(
    "frames, ram, live, expected",
    [
        # 632 frames, budget for exactly 3 workers on both budgets.
        (
            632,
            SERIAL + 309_854_208 + 3 * STEP,
            309_854_208 + 3 * STEP,
            3,
        ),
        # 6833 frames, budget one byte short of 2 workers live.
        (
            6833,
            SERIAL + 716_242_944 + 2 * STEP,
            716_242_944 + 2 * STEP - 1,
            0,
        ),
    ],
)
def test_large_frame_count_explicit_budget_thresholds(
    frames, ram, live, expected
):
    result = plan_projection_admission(
        **_kwargs(frame_count=frames, ram_budget_bytes=ram, live_available_bytes=live)
    )
    assert result.pool_workers == expected
    if expected == 0:
        assert result.reason == "live_budget"
        assert result.parallel_peak_bytes == SERIAL
    else:
        assert result.parallel_peak_bytes <= ram
        assert result.parallel_extra_bytes <= live
