"""ZM-550-M3d3d — pure pair-admission policy tests (synthetic, no images).

All expectations use independent literal arithmetic. No real corpus, no image
allocation, no system RAM reading (the admission function does not read the
system), and no runtime/pool wiring. The realistic M16 632 case is a synthetic
simulation against the *true* ``photometric_provider._estimate_peak_bytes`` so
that the serial peak handoff (including hybrid sky zones and cache) and the
source-vs-bbox distinction are exercised; it does not measure Windows.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys

import numpy as np
import pytest

from zemosaic.core.zegrid.photometric_pair_admission import (
    PairAdmission,
    plan_pair_admission,
)
from zemosaic.core.zegrid import photometric_provider as pp

MiB = 2 ** 20


def _baseline_kwargs():
    """Small synthetic case with independent literal expectations."""
    return dict(
        serial_peak_bytes=2_000_000,
        max_source_px=1000,
        max_bbox_px=2000,
        frame_count=10,
        ram_budget_bytes=1_381_224_432,
        live_available_bytes=1_379_224_432,
        cpu_slots=2,
        requested_workers=2,
        pair_count=5,
        parent_daemon=False,
    )


# Literal oracle for the baseline case:
# worker = 64*1000 + 512*2000 + 512*2**20 + 65536*10
BASELINE_WORKER = 64 * 1000 + 512 * 2000 + 512 * MiB + 65536 * 10
# ipc = 2*2000 + 8*((2000+7)//8) + 32*2**20
BASELINE_IPC = 2 * 2000 + 8 * 250 + 32 * MiB
# extra = 2*worker + ipc + 256*2**20
BASELINE_EXTRA = 2 * BASELINE_WORKER + BASELINE_IPC + 256 * MiB
BASELINE_PARALLEL_PEAK = 2_000_000 + BASELINE_EXTRA


def test_oracle_literals_and_frozen_result():
    assert (BASELINE_WORKER, BASELINE_IPC, BASELINE_EXTRA) == (
        538_614_272,
        33_560_432,
        1_379_224_432,
    )
    assert BASELINE_PARALLEL_PEAK == 1_381_224_432

    result = plan_pair_admission(**_baseline_kwargs())
    assert isinstance(result, PairAdmission)
    assert result == PairAdmission(
        pool_workers=2,
        reason="admitted",
        serial_peak_bytes=2_000_000,
        worker_peak_bytes=538_614_272,
        ipc_bytes=33_560_432,
        parallel_extra_bytes=1_379_224_432,
        parallel_peak_bytes=1_381_224_432,
        ram_budget_bytes=1_381_224_432,
        live_available_bytes=1_379_224_432,
    )
    assert all(
        type(value) is int
        for value in (
            result.serial_peak_bytes,
            result.worker_peak_bytes,
            result.ipc_bytes,
            result.parallel_extra_bytes,
            result.parallel_peak_bytes,
            result.ram_budget_bytes,
            result.live_available_bytes,
        )
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.pool_workers = 0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("ram_offset", "live_offset", "reason", "workers"),
    [
        # Plan budget: one byte below the parallel peak is refused, equality
        # and one byte above are admitted.
        (-1, 0, "plan_budget", 0),
        (0, 0, "admitted", 2),
        (1, 0, "admitted", 2),
        # Live budget: same byte-exact rule for the extra parallel cost.
        (0, -1, "live_budget", 0),
        (0, 0, "admitted", 2),
        (0, 1, "admitted", 2),
        # Both over: the plan budget reason wins.
        (-1, -1, "plan_budget", 0),
    ],
)
def test_budget_thresholds_byte_exact(ram_offset, live_offset, reason, workers):
    kwargs = _baseline_kwargs()
    kwargs["ram_budget_bytes"] = BASELINE_PARALLEL_PEAK + ram_offset
    kwargs["live_available_bytes"] = BASELINE_EXTRA + live_offset
    result = plan_pair_admission(**kwargs)
    assert result.reason == reason
    assert result.pool_workers == workers


def test_serial_budget_equality_admitted_but_above_is_memory_error():
    # serial_peak_bytes == ram_budget_bytes is accepted by the memory guard
    # (the parallel decision then falls back on its own plan budget).
    kwargs = _baseline_kwargs()
    kwargs["ram_budget_bytes"] = 2_000_000
    kwargs["live_available_bytes"] = 10 ** 15
    result = plan_pair_admission(**kwargs)
    assert result.reason == "plan_budget"
    assert result.pool_workers == 0

    # One byte below the serial peak fails closed before any selection.
    kwargs["ram_budget_bytes"] = 2_000_000 - 1
    with pytest.raises(MemoryError):
        plan_pair_admission(**kwargs)


def test_priority_order_and_daemon():
    base = _baseline_kwargs()

    # daemon wins over every later reason but never over MemoryError.
    kwargs = dict(base, parent_daemon=True, frame_count=1, pair_count=0,
                  requested_workers=0, cpu_slots=0,
                  ram_budget_bytes=2_000_000,
                  live_available_bytes=2_000_000)
    assert plan_pair_admission(**kwargs).reason == "daemon"
    assert plan_pair_admission(**kwargs).pool_workers == 0

    # insufficient_work (frame_count < 2) wins over worker/cpu/budget.
    kwargs = dict(base, frame_count=1, requested_workers=0, cpu_slots=0,
                  ram_budget_bytes=2_000_000,
                  live_available_bytes=2_000_000)
    assert plan_pair_admission(**kwargs).reason == "insufficient_work"

    # insufficient_work (pair_count < 2) beats worker_limit.
    kwargs = dict(base, pair_count=1, requested_workers=0, cpu_slots=0,
                  ram_budget_bytes=2_000_000,
                  live_available_bytes=2_000_000)
    assert plan_pair_admission(**kwargs).reason == "insufficient_work"

    # worker_limit beats cpu_limit.
    kwargs = dict(base, requested_workers=1, cpu_slots=0,
                  ram_budget_bytes=2_000_000,
                  live_available_bytes=2_000_000)
    assert plan_pair_admission(**kwargs).reason == "worker_limit"
    kwargs = dict(base, requested_workers=0)
    assert plan_pair_admission(**kwargs).reason == "worker_limit"

    # cpu_limit beats both budgets.
    kwargs = dict(base, cpu_slots=1, ram_budget_bytes=2_000_000,
                  live_available_bytes=2_000_000)
    assert plan_pair_admission(**kwargs).reason == "cpu_limit"

    # plan_budget beats live_budget (already covered above) and live_budget is
    # used only when the plan fits.
    kwargs = dict(base, ram_budget_bytes=BASELINE_PARALLEL_PEAK,
                  live_available_bytes=BASELINE_EXTRA - 1)
    assert plan_pair_admission(**kwargs).reason == "live_budget"


@pytest.mark.parametrize(
    "bad_budget",
    [None, True, False, "1000", 1.5, 0, -1, np.bool_(False)],
)
@pytest.mark.parametrize("name", ["ram_budget_bytes", "live_available_bytes"])
def test_positive_budgets_required_with_memory_error(name, bad_budget):
    kwargs = _baseline_kwargs()
    kwargs[name] = bad_budget
    with pytest.raises(MemoryError):
        plan_pair_admission(**kwargs)

    # Same fail-closed behaviour even when the daemon flag would select serial.
    kwargs["parent_daemon"] = True
    with pytest.raises(MemoryError):
        plan_pair_admission(**kwargs)


def test_zero_live_ram_is_never_ignored():
    kwargs = _baseline_kwargs()
    kwargs["live_available_bytes"] = 0
    with pytest.raises(MemoryError):
        plan_pair_admission(**kwargs)


def test_missing_budget_keyword_is_refused_by_signature():
    kwargs = _baseline_kwargs()
    del kwargs["ram_budget_bytes"]
    with pytest.raises(TypeError):
        plan_pair_admission(**kwargs)
    kwargs = _baseline_kwargs()
    del kwargs["live_available_bytes"]
    with pytest.raises(TypeError):
        plan_pair_admission(**kwargs)


def test_numpy_integer_admission_no_overflow():
    # Every numeric input is a numpy scalar; huge values would overflow int64
    # in the intermediate sum if arithmetic were kept in numpy.
    result = plan_pair_admission(
        serial_peak_bytes=30 * 10 ** 18,
        max_source_px=np.int64(10 ** 17),
        max_bbox_px=np.int64(10 ** 16),
        frame_count=np.int64(3),
        ram_budget_bytes=10 ** 20,
        live_available_bytes=10 ** 20,
        cpu_slots=np.int64(2),
        requested_workers=np.int64(2),
        pair_count=np.int64(2),
        parent_daemon=False,
    )
    expected_worker = 64 * 10 ** 17 + 512 * 10 ** 16 + 512 * MiB + 65536 * 3
    expected_packed = (10 ** 16 + 7) // 8
    expected_ipc = 2 * 10 ** 16 + 8 * expected_packed + 32 * MiB
    expected_extra = 2 * expected_worker + expected_ipc + 256 * MiB
    assert result.worker_peak_bytes == expected_worker
    assert result.ipc_bytes == expected_ipc
    assert result.parallel_extra_bytes == expected_extra
    assert result.parallel_peak_bytes == 30 * 10 ** 18 + expected_extra
    assert result.reason == "admitted"
    assert result.pool_workers == 2
    assert type(result.worker_peak_bytes) is int
    assert type(result.parallel_peak_bytes) is int

    # Ordinary numpy scalars give the exact same decision as Python ints.
    np_kwargs = {
        key: np.int64(value) if isinstance(value, int) and not isinstance(value, bool)
        else value
        for key, value in _baseline_kwargs().items()
    }
    assert plan_pair_admission(**np_kwargs) == plan_pair_admission(**_baseline_kwargs())


@pytest.mark.parametrize(
    "field",
    [
        "serial_peak_bytes",
        "max_source_px",
        "max_bbox_px",
        "frame_count",
        "cpu_slots",
        "requested_workers",
        "pair_count",
    ],
)
@pytest.mark.parametrize("bad_value", [True, False, "1", 1.0, None, -1])
def test_invalid_numeric_inputs_refused(field, bad_value):
    kwargs = _baseline_kwargs()
    kwargs[field] = bad_value
    with pytest.raises(ValueError):
        plan_pair_admission(**kwargs)


@pytest.mark.parametrize(
    "field",
    [
        "serial_peak_bytes",
        "max_source_px",
        "max_bbox_px",
        "frame_count",
    ],
)
def test_strictly_positive_sizes_reject_zero(field):
    kwargs = _baseline_kwargs()
    kwargs[field] = 0
    with pytest.raises(ValueError):
        plan_pair_admission(**kwargs)


@pytest.mark.parametrize("bad_daemon", [0, 1, None, "false", np.bool_(True)])
def test_parent_daemon_strict_bool(bad_daemon):
    kwargs = _baseline_kwargs()
    kwargs["parent_daemon"] = bad_daemon
    with pytest.raises(ValueError):
        plan_pair_admission(**kwargs)


def test_incoherent_serial_peak_is_value_error():
    # Minimum coherent peak is 64*1000 + 512*2000 = 1_088_000.
    kwargs = _baseline_kwargs()
    kwargs["serial_peak_bytes"] = 1_087_999
    kwargs["ram_budget_bytes"] = 10 ** 12
    with pytest.raises(ValueError):
        plan_pair_admission(**kwargs)

    kwargs["serial_peak_bytes"] = 1_088_000
    result = plan_pair_admission(**kwargs)
    assert result.serial_peak_bytes == 1_088_000


def test_import_is_side_effect_free_and_provider_not_eagerly_loaded():
    code = (
        "import sys\n"
        "import zemosaic.core.zegrid.photometric_pair_admission\n"
        "assert 'zemosaic.core.zegrid.photometric_provider' not in sys.modules\n"
        "assert 'zemosaic.core.zegrid.photometric_pair_worker' not in sys.modules\n"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def test_deterministic_single_decision():
    first = plan_pair_admission(**_baseline_kwargs())
    second = plan_pair_admission(**_baseline_kwargs())
    assert first == second
    # No retry/adjustment: each call is a pure function of its arguments.
    kwargs = _baseline_kwargs()
    kwargs["ram_budget_bytes"] = BASELINE_PARALLEL_PEAK - 1
    assert plan_pair_admission(**kwargs).reason == "plan_budget"
    assert plan_pair_admission(**_baseline_kwargs()).reason == "admitted"


# ---------------------------------------------------------------------------
# Realistic (synthetic) M16 632 case against the real provider estimator.
# ---------------------------------------------------------------------------

def _m16_args(serial_peak_bytes):
    return dict(
        serial_peak_bytes=serial_peak_bytes,
        max_source_px=1080 * 1920,
        max_bbox_px=1100 * 1950,
        frame_count=632,
        ram_budget_bytes=serial_peak_bytes,
        live_available_bytes=10 ** 15,
        cpu_slots=8,
        requested_workers=2,
        pair_count=632 * 631 // 2,
        parent_daemon=False,
    )


def test_m16_632_realistic_with_true_provider_peak_estimate():
    n = 632
    source_shape = (1080, 1920)
    bbox = (0, 1100, 0, 1950)
    bboxes = [bbox] * n
    source_shapes = [source_shape] * n
    cache_bytes = 1_000_000

    serial_global = pp._estimate_peak_bytes(
        n, bboxes, source_shapes, cache_bytes,
        strategy="global_graph", solver_kwargs={},
    )
    serial_hybrid_sky = pp._estimate_peak_bytes(
        n, bboxes, source_shapes, cache_bytes,
        strategy="hybrid_two_pass",
        solver_kwargs={"sky_shape_hw": (1100, 1950), "zone_step_px": 48},
    )
    serial_hybrid_mesh = pp._estimate_peak_bytes(
        n, bboxes, source_shapes, cache_bytes,
        strategy="hybrid_two_pass",
        solver_kwargs={"sky_origin_yx": (0, 0), "zone_step_px": 48},
    )

    # Sky zones remain counted in the hybrid peaks; the mesh variant agrees.
    assert serial_hybrid_sky == serial_hybrid_mesh
    expected_zones = (
        ((1100 + 48 - 1) // 48) * ((1950 + 48 - 1) // 48)
        * (256 + 128 * n)
    )
    assert expected_zones == 943 * 81_152 == 76_526_336
    assert serial_hybrid_sky - serial_global == expected_zones

    # Source and bbox sizes are genuinely distinct; the source decode term is
    # counted in full even though workers read crops.
    source_px = 1080 * 1920
    bbox_px = 1100 * 1950
    assert source_px != bbox_px
    min_coherent = 64 * source_px + 512 * bbox_px
    assert min_coherent == 1_230_950_400
    assert serial_global > min_coherent
    assert serial_global - min_coherent == (
        n * bbox_px  # per-frame phot_valid masks
        + n * n * 4096 + n * 8192  # candidates/edges
        + min(n - 1, 512) ** 2 * 24  # dense matrices
        + cache_bytes
    )

    # Exact admission terms for this simulated shape (literal arithmetic).
    expected_worker = (
        64 * source_px + 512 * bbox_px + 512 * MiB + 65536 * n
    )
    assert expected_worker == 1_809_240_064
    expected_packed = (bbox_px + 7) // 8
    assert expected_packed == 268_125
    expected_ipc = 2 * bbox_px + 8 * expected_packed + 32 * MiB
    assert expected_ipc == 39_989_432
    expected_extra = 2 * expected_worker + expected_ipc + 256 * MiB
    assert expected_extra == 3_926_905_016

    # Tight plan budget: serial path (reason plan_budget), never exceeding ram.
    for serial in (serial_global, serial_hybrid_sky, serial_hybrid_mesh):
        tight = plan_pair_admission(**_m16_args(serial))
        assert tight.serial_peak_bytes == serial
        assert tight.worker_peak_bytes == expected_worker
        assert tight.ipc_bytes == expected_ipc
        assert tight.parallel_extra_bytes == expected_extra
        assert tight.parallel_peak_bytes == serial + expected_extra
        assert tight.pool_workers == 0
        assert tight.reason == "plan_budget"

    # Wide plan/live budgets: two workers admitted (both strategies).
    for serial in (serial_global, serial_hybrid_sky, serial_hybrid_mesh):
        wide_kwargs = _m16_args(serial)
        wide_kwargs["ram_budget_bytes"] = serial + expected_extra
        wide_kwargs["live_available_bytes"] = expected_extra
        wide = plan_pair_admission(**wide_kwargs)
        assert wide.pool_workers == 2
        assert wide.reason == "admitted"

    # Because the hybrid zones are part of the serial peak, a budget that just
    # admits global_graph rejects the hybrid plan.
    ram_between = serial_global + expected_extra
    global_kwargs = _m16_args(serial_global)
    global_kwargs["ram_budget_bytes"] = ram_between
    global_kwargs["live_available_bytes"] = expected_extra
    assert plan_pair_admission(**global_kwargs).reason == "admitted"
    hybrid_kwargs = _m16_args(serial_hybrid_sky)
    hybrid_kwargs["ram_budget_bytes"] = ram_between
    hybrid_kwargs["live_available_bytes"] = expected_extra
    assert plan_pair_admission(**hybrid_kwargs).reason == "plan_budget"
