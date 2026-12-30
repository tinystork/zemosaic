"""ZM-550-M3d7e — pure cached-pair admission sizing tests (synthetic, no images).

All expectations use independent literal arithmetic. No real corpus, no image
allocation, no system RAM reading (the admission function does not read the
system), and no runtime/pool wiring. The module has no third-party dependency;
numpy scalars are exercised only through the shared validation helpers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_cached_pair_admission import (
    CachedPairAdmission,
    plan_cached_pair_admission,
)

MiB = 2 ** 20

# Synthetic model constants (see module docstring): A = max_bbox_px.
BASELINE_A = 1_000
BASELINE_FRAMES = 10
BASELINE_SERIAL = 2_000_000

BASELINE_WORKER = 512 * MiB + 65536 * BASELINE_FRAMES + 256 * BASELINE_A
# 512 MiB + 65536*10 + 256*1000
BASELINE_IPC = BASELINE_A + 4 * ((BASELINE_A + 7) // 8) + 16 * MiB
# 1000 + 4*125 + 16 MiB
BASELINE_STEP = BASELINE_WORKER + BASELINE_IPC
RESERVE = 256 * MiB

BASELINE_EXTRA_2 = RESERVE + 2 * BASELINE_STEP
BASELINE_PEAK_2 = BASELINE_SERIAL + BASELINE_EXTRA_2

BASELINE_EXTRA_12 = RESERVE + 12 * BASELINE_STEP
BASELINE_PEAK_12 = BASELINE_SERIAL + BASELINE_EXTRA_12


def _baseline_kwargs():
    """Admits exactly k=2 at both budget thresholds (literal oracle)."""
    return dict(
        serial_peak_bytes=BASELINE_SERIAL,
        max_bbox_px=BASELINE_A,
        frame_count=BASELINE_FRAMES,
        ram_budget_bytes=BASELINE_PEAK_2,
        live_available_bytes=BASELINE_EXTRA_2,
        cpu_slots=16,
        requested_workers=12,
        legacy_worker_limit=12,
        pair_count=632 * 631 // 2,
        parent_daemon=False,
    )


# ---------------------------------------------------------------------------
# Literal oracle
# ---------------------------------------------------------------------------


def test_oracle_literals_and_frozen_result():
    assert BASELINE_WORKER == 537_782_272
    assert BASELINE_IPC == 16_778_716
    assert BASELINE_STEP == 554_560_988
    assert BASELINE_EXTRA_2 == 1_377_557_432
    assert BASELINE_PEAK_2 == 1_379_557_432
    assert BASELINE_EXTRA_12 == 6_923_167_312
    assert BASELINE_PEAK_12 == 6_925_167_312

    result = plan_cached_pair_admission(**_baseline_kwargs())
    assert isinstance(result, CachedPairAdmission)
    assert result == CachedPairAdmission(
        pool_workers=2,
        reason="admitted",
        serial_peak_bytes=BASELINE_SERIAL,
        worker_peak_bytes=BASELINE_WORKER,
        ipc_per_slot_bytes=BASELINE_IPC,
        parallel_extra_bytes=BASELINE_EXTRA_2,
        parallel_peak_bytes=BASELINE_PEAK_2,
        ram_budget_bytes=BASELINE_PEAK_2,
        live_available_bytes=BASELINE_EXTRA_2,
        plan_slots=2,
        live_slots=2,
        requested_workers=12,
        legacy_worker_limit=12,
        cpu_slots=16,
        pair_count=632 * 631 // 2,
    )
    numeric = (
        result.pool_workers,
        result.serial_peak_bytes,
        result.worker_peak_bytes,
        result.ipc_per_slot_bytes,
        result.parallel_extra_bytes,
        result.parallel_peak_bytes,
        result.ram_budget_bytes,
        result.live_available_bytes,
        result.plan_slots,
        result.live_slots,
        result.requested_workers,
        result.legacy_worker_limit,
        result.cpu_slots,
        result.pair_count,
    )
    assert all(type(value) is int for value in numeric)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.pool_workers = 0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Exact thresholds and one byte less, k=2 and k=12, both budgets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("k", "ram_offset", "live_offset", "reason", "workers"),
    [
        # k=2: plan budget threshold and one byte less/more.
        (2, -1, 0, "plan_budget", 0),
        (2, 0, 0, "admitted", 2),
        (2, 1, 0, "admitted", 2),
        # k=2: live budget threshold and one byte less/more.
        (2, 0, -1, "live_budget", 0),
        (2, 0, 1, "admitted", 2),
        # k=12: plan budget threshold and one byte less/more. One byte less
        # reduces the largest admissible k (2 -> 11 workers), it does not flip
        # to serial unless plan_slots drops below 2.
        (12, -1, 0, "admitted", 11),
        (12, 0, 0, "admitted", 12),
        (12, 1, 0, "admitted", 12),
        # k=12: live budget threshold and one byte less/more.
        (12, 0, -1, "admitted", 11),
        (12, 0, 1, "admitted", 12),
    ],
)
def test_budget_thresholds_byte_exact(k, ram_offset, live_offset, reason, workers):
    kwargs = _baseline_kwargs()
    if k == 12:
        kwargs["ram_budget_bytes"] = BASELINE_PEAK_12 + ram_offset
        kwargs["live_available_bytes"] = BASELINE_EXTRA_12 + live_offset
    else:
        kwargs["ram_budget_bytes"] = BASELINE_PEAK_2 + ram_offset
        kwargs["live_available_bytes"] = BASELINE_EXTRA_2 + live_offset
    result = plan_cached_pair_admission(**kwargs)
    assert result.reason == reason
    assert result.pool_workers == workers
    if reason == "admitted":
        expected_extra = RESERVE + workers * BASELINE_STEP
        assert result.parallel_extra_bytes == expected_extra
        assert result.parallel_peak_bytes == BASELINE_SERIAL + expected_extra
        assert result.plan_slots >= workers
        assert result.live_slots >= workers
    else:
        assert result.parallel_extra_bytes == 0
        assert result.parallel_peak_bytes == BASELINE_SERIAL


def test_k12_permitted_for_legacy_12_and_cpu_16():
    kwargs = _baseline_kwargs()
    kwargs["ram_budget_bytes"] = BASELINE_PEAK_12
    kwargs["live_available_bytes"] = BASELINE_EXTRA_12
    kwargs["cpu_slots"] = 16
    kwargs["legacy_worker_limit"] = 12
    kwargs["requested_workers"] = 12
    result = plan_cached_pair_admission(**kwargs)
    assert result.reason == "admitted"
    assert result.pool_workers == 12
    assert result.legacy_worker_limit == 12
    assert result.cpu_slots == 16


# ---------------------------------------------------------------------------
# Monotonic pressure: reduced live bytes can only reduce worker count
# ---------------------------------------------------------------------------


def test_monotonic_live_pressure_never_increases_workers():
    base = _baseline_kwargs()
    base["ram_budget_bytes"] = BASELINE_PEAK_12
    base["cpu_slots"] = 16
    base["requested_workers"] = 12
    base["legacy_worker_limit"] = 12
    base["pair_count"] = 1000
    # live = H + s*step gives live_slots == s exactly (for s >= 0).
    expected = []
    for s in (12, 11, 7, 3, 2, 1):
        kwargs = dict(base)
        kwargs["live_available_bytes"] = RESERVE + s * BASELINE_STEP
        result = plan_cached_pair_admission(**kwargs)
        expected.append(result.pool_workers)
        if s >= 2:
            assert result.reason == "admitted"
            assert result.pool_workers == min(12, s)
            assert result.live_slots == s
        else:
            assert result.reason == "live_budget"
            assert result.pool_workers == 0
    assert expected == sorted(expected, reverse=True)


# ---------------------------------------------------------------------------
# Each input cap binds, including the 61 portable spawn ceiling
# ---------------------------------------------------------------------------


def test_each_input_cap_binds():
    roomy_ram = BASELINE_SERIAL + RESERVE + 61 * BASELINE_STEP
    roomy_live = RESERVE + 61 * BASELINE_STEP
    common = dict(
        serial_peak_bytes=BASELINE_SERIAL,
        max_bbox_px=BASELINE_A,
        frame_count=BASELINE_FRAMES,
        cpu_slots=16,
        pair_count=1000,
        parent_daemon=False,
    )

    def admit(**overrides):
        kwargs = dict(common)
        kwargs["ram_budget_bytes"] = roomy_ram
        kwargs["live_available_bytes"] = roomy_live
        kwargs.update(overrides)
        return plan_cached_pair_admission(**kwargs)

    # requested_workers cap.
    result = admit(requested_workers=3, legacy_worker_limit=12)
    assert result.reason == "admitted"
    assert result.pool_workers == 3
    assert result.requested_workers == 3
    # legacy_worker_limit cap (0 means unavailable).
    result = admit(requested_workers=12, legacy_worker_limit=3)
    assert result.reason == "admitted"
    assert result.pool_workers == 3
    result = admit(requested_workers=12, legacy_worker_limit=0)
    assert result.reason == "legacy_limit"
    assert result.pool_workers == 0
    # cpu_slots cap.
    result = admit(requested_workers=12, legacy_worker_limit=12, cpu_slots=3)
    assert result.reason == "admitted"
    assert result.pool_workers == 3
    # pair_count cap.
    result = admit(requested_workers=12, legacy_worker_limit=12, cpu_slots=16,
                   pair_count=3)
    assert result.reason == "admitted"
    assert result.pool_workers == 3
    # 61 portable spawn ceiling wins over larger uncapped demand.
    result = admit(requested_workers=200, legacy_worker_limit=200, cpu_slots=200,
                   pair_count=200)
    assert result.reason == "admitted"
    assert result.pool_workers == 61
    expected_extra = RESERVE + 61 * BASELINE_STEP
    assert result.parallel_extra_bytes == expected_extra
    assert result.parallel_peak_bytes == BASELINE_SERIAL + expected_extra

    # plan_slots as a diagnostic cap: exactly 3 fits, admitted with k=3.
    kwargs = dict(common)
    kwargs["ram_budget_bytes"] = BASELINE_SERIAL + RESERVE + 3 * BASELINE_STEP
    kwargs["live_available_bytes"] = roomy_live
    kwargs["requested_workers"] = 12
    kwargs["legacy_worker_limit"] = 12
    kwargs["cpu_slots"] = 16
    kwargs["pair_count"] = 1000
    result = plan_cached_pair_admission(**kwargs)
    assert result.reason == "admitted"
    assert result.pool_workers == 3
    assert result.plan_slots == 3
    # live_slots as a diagnostic cap: exactly 3 fits.
    kwargs = dict(common)
    kwargs["ram_budget_bytes"] = roomy_ram
    kwargs["live_available_bytes"] = RESERVE + 3 * BASELINE_STEP
    kwargs["requested_workers"] = 12
    kwargs["legacy_worker_limit"] = 12
    kwargs["cpu_slots"] = 16
    kwargs["pair_count"] = 1000
    result = plan_cached_pair_admission(**kwargs)
    assert result.reason == "admitted"
    assert result.pool_workers == 3
    assert result.live_slots == 3


# ---------------------------------------------------------------------------
# Serial-path reason priority
# ---------------------------------------------------------------------------


def test_priority_order_and_serial_paths():
    base = _baseline_kwargs()

    # daemon wins over every later reason; serial output terms are identity.
    kwargs = dict(base, parent_daemon=True)
    result = plan_cached_pair_admission(**kwargs)
    assert result.reason == "daemon"
    assert result.pool_workers == 0
    assert result.parallel_extra_bytes == 0
    assert result.parallel_peak_bytes == BASELINE_SERIAL

    # insufficient_work (frame_count < 2).
    kwargs = dict(base, frame_count=1, ram_budget_bytes=BASELINE_PEAK_12,
                  live_available_bytes=BASELINE_EXTRA_12)
    assert plan_cached_pair_admission(**kwargs).reason == "insufficient_work"

    # insufficient_work (pair_count < 2).
    kwargs = dict(base, pair_count=1, ram_budget_bytes=BASELINE_PEAK_12,
                  live_available_bytes=BASELINE_EXTRA_12)
    assert plan_cached_pair_admission(**kwargs).reason == "insufficient_work"

    # worker_limit beats legacy/cpu/budgets.
    kwargs = dict(base, requested_workers=1, ram_budget_bytes=BASELINE_PEAK_12,
                  live_available_bytes=BASELINE_EXTRA_12)
    assert plan_cached_pair_admission(**kwargs).reason == "worker_limit"
    kwargs = dict(base, requested_workers=0)
    assert plan_cached_pair_admission(**kwargs).reason == "worker_limit"

    # legacy_limit beats cpu/budgets (legacy unavailable).
    kwargs = dict(base, legacy_worker_limit=1, ram_budget_bytes=BASELINE_PEAK_12,
                  live_available_bytes=BASELINE_EXTRA_12)
    assert plan_cached_pair_admission(**kwargs).reason == "legacy_limit"

    # cpu_limit beats budgets.
    kwargs = dict(base, cpu_slots=1, ram_budget_bytes=BASELINE_PEAK_12,
                  live_available_bytes=BASELINE_EXTRA_12)
    assert plan_cached_pair_admission(**kwargs).reason == "cpu_limit"

    # plan_budget: plan_slots == 1 is refused.
    kwargs = dict(base)
    kwargs["ram_budget_bytes"] = BASELINE_SERIAL + RESERVE + BASELINE_STEP
    kwargs["live_available_bytes"] = BASELINE_EXTRA_12
    assert plan_cached_pair_admission(**kwargs).reason == "plan_budget"

    # live_budget: live_slots == 1 is refused when the plan fits.
    kwargs = dict(base)
    kwargs["ram_budget_bytes"] = BASELINE_PEAK_12
    kwargs["live_available_bytes"] = RESERVE + BASELINE_STEP
    assert plan_cached_pair_admission(**kwargs).reason == "live_budget"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_budget", [None, True, False, "1000", 1.5, 0, -1,
                                        np.bool_(False)])
@pytest.mark.parametrize("name", ["ram_budget_bytes", "live_available_bytes"])
def test_positive_budgets_required_with_memory_error(name, bad_budget):
    kwargs = _baseline_kwargs()
    kwargs[name] = bad_budget
    with pytest.raises(MemoryError):
        plan_cached_pair_admission(**kwargs)
    # Fail closed even when the daemon flag would select serial.
    kwargs["parent_daemon"] = True
    with pytest.raises(MemoryError):
        plan_cached_pair_admission(**kwargs)


def test_serial_peak_above_ram_budget_is_memory_error_even_for_daemon():
    kwargs = _baseline_kwargs()
    kwargs["ram_budget_bytes"] = BASELINE_SERIAL - 1
    kwargs["parent_daemon"] = True
    with pytest.raises(MemoryError):
        plan_cached_pair_admission(**kwargs)


@pytest.mark.parametrize(
    "field",
    ["serial_peak_bytes", "max_bbox_px", "frame_count", "cpu_slots",
     "requested_workers", "legacy_worker_limit", "pair_count"],
)
@pytest.mark.parametrize("bad_value", [True, False, "1", 1.0, None])
def test_invalid_numeric_inputs_refused(field, bad_value):
    kwargs = _baseline_kwargs()
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        plan_cached_pair_admission(**kwargs)


@pytest.mark.parametrize(
    "field",
    ["serial_peak_bytes", "max_bbox_px", "frame_count", "cpu_slots",
     "requested_workers", "legacy_worker_limit", "pair_count"],
)
def test_negative_numeric_inputs_refused(field):
    kwargs = _baseline_kwargs()
    kwargs[field] = -1
    with pytest.raises(ValueError):
        plan_cached_pair_admission(**kwargs)


@pytest.mark.parametrize("field",
                         ["serial_peak_bytes", "max_bbox_px", "frame_count"])
def test_strictly_positive_sizes_reject_zero(field):
    kwargs = _baseline_kwargs()
    kwargs[field] = 0
    with pytest.raises(ValueError):
        plan_cached_pair_admission(**kwargs)


@pytest.mark.parametrize("bad_daemon", [0, 1, None, "false", np.bool_(True)])
def test_parent_daemon_strict_bool(bad_daemon):
    kwargs = _baseline_kwargs()
    kwargs["parent_daemon"] = bad_daemon
    with pytest.raises(ValueError):
        plan_cached_pair_admission(**kwargs)


def test_missing_keyword_is_refused_by_signature():
    kwargs = _baseline_kwargs()
    del kwargs["ram_budget_bytes"]
    with pytest.raises(TypeError):
        plan_cached_pair_admission(**kwargs)
    kwargs = _baseline_kwargs()
    del kwargs["legacy_worker_limit"]
    with pytest.raises(TypeError):
        plan_cached_pair_admission(**kwargs)


# ---------------------------------------------------------------------------
# Numpy integer admission: no overflow, exact Python int results
# ---------------------------------------------------------------------------


def test_numpy_integer_admission_no_overflow():
    result = plan_cached_pair_admission(
        serial_peak_bytes=np.int64(3 * 10**18),
        max_bbox_px=np.int64(10**16),
        frame_count=np.int64(3),
        ram_budget_bytes=np.int64(9 * 10**18),
        live_available_bytes=np.int64(9 * 10**18),
        cpu_slots=np.int64(2),
        requested_workers=np.int64(2),
        legacy_worker_limit=np.int64(2),
        pair_count=np.int64(2),
        parent_daemon=False,
    )
    expected_worker = 512 * MiB + 65536 * 3 + 256 * 10**16
    expected_ipc = 10**16 + 4 * ((10**16 + 7) // 8) + 16 * MiB
    expected_step = expected_worker + expected_ipc
    expected_extra = RESERVE + 2 * expected_step
    assert result.worker_peak_bytes == expected_worker
    assert result.ipc_per_slot_bytes == expected_ipc
    assert result.parallel_extra_bytes == expected_extra
    assert result.parallel_peak_bytes == 3 * 10**18 + expected_extra
    assert result.reason == "admitted"
    assert result.pool_workers == 2
    for value in dataclasses.astuple(result):
        if isinstance(value, int) and not isinstance(value, bool):
            assert type(value) is int

    # Ordinary numpy scalars give the exact same decision as Python ints.
    np_kwargs = {
        key: np.int64(value) if isinstance(value, int) and not isinstance(value, bool)
        else value
        for key, value in _baseline_kwargs().items()
    }
    assert plan_cached_pair_admission(**np_kwargs) == plan_cached_pair_admission(
        **_baseline_kwargs()
    )
