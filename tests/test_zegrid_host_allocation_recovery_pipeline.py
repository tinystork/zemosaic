"""Bounded host-allocation recovery through the REAL BoundedPipeline.

The failure injected here is the REAL NumPy ``_ArrayMemoryError`` type (the
same class the IC63 incident raised at ``np.nanstd``), with the producer one
unit ahead. No large allocation is performed: the exception is constructed with
its shape/dtype only, never by exhausting RAM.
"""

from __future__ import annotations

import numpy as np
import pytest

from zemosaic.core.zegrid import host_allocation_recovery as har
from zemosaic.core.zegrid import parallel as zpar

ArrayMemoryError = __import__(
    "numpy._core._exceptions", fromlist=["_ArrayMemoryError"]
)._ArrayMemoryError

MIB = 2 ** 20


def _np_failure(tile: int) -> BaseException:
    # The exact type/geometry shape of the incident, scaled to a test tile.
    return ArrayMemoryError((tile, 121203), np.dtype(np.float64))


def _run_attempt(
    *,
    tile_px: int,
    fail_until_tile: int | None,
    consumer_steps: list,
    raise_always: bool = False,
    host_tolerance_bytes: int = 0,
    budget: int = 1200,
):
    """One real pipeline attempt; returns (results, telemetry)."""
    seen = []

    def consume(payload):
        value = int(payload["value"])
        seen.append(value)
        if raise_always or (fail_until_tile is not None and value == 1 and tile_px > fail_until_tile):
            raise _np_failure(tile_px)
        return value

    pipe = zpar.BoundedPipeline(
        tasks=[0, 1, 2, 3],
        produce=lambda t: {"value": t},
        consume=consume,
        release=lambda p: None,
        prefetch_units=1,
        host_budget_bytes=int(budget),
        device_budget_bytes=64,
        host_tolerance_bytes=int(host_tolerance_bytes),
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: int(tile_px) * 4,
    )
    consumer_steps.append({"tile": int(tile_px), "seen": list(seen)})
    try:
        return pipe.run(), pipe.telemetry()
    except BaseException:
        # Telemetry is preserved as evidence of the release/join.
        consumer_steps[-1]["telemetry"] = pipe.telemetry()
        raise


def test_real_numpy_host_failure_releases_producer_ahead_and_retries_smaller():
    steps: list = []
    ladder = (256, 128, 64, 32)
    retries: list = []

    def run_once(tile, attempt):
        return _run_attempt(
            tile_px=int(tile),
            fail_until_tile=64,
            consumer_steps=steps,
            raise_always=False,
        )

    results, telemetry = har.run_with_host_allocation_retry(
        initial_tile_px=256,
        ladder=ladder,
        run_once=run_once,
        on_retry=lambda failure, step, attempts: retries.append(
            (failure.to_dict(), step.to_dict())
        ),
    )
    assert results == [0, 1, 2, 3]
    assert [step["to_tile_px"] for _f, step in retries] == [128, 64]
    assert all(
        step["from_tile_px"] > step["to_tile_px"] for _f, step in retries
    )
    # Attempt 1 failed after the producer had already staged/consumed ahead.
    first_telemetry = steps[0]["telemetry"]
    assert first_telemetry["ledger"]["balanced"] is True
    assert first_telemetry["threads_joined"] is True
    assert int(first_telemetry["units_produced"]) >= 2
    assert int(first_telemetry["units_released"]) == int(
        first_telemetry["units_produced"]
    )
    assert first_telemetry["consumer_error"].startswith("MemoryError")
    # Every attempt released exactly once and the final attempt succeeded.
    for step in steps:
        telemetry = step.get("telemetry")
        if telemetry is not None:
            assert telemetry["ledger"]["balanced"] is True
            assert telemetry["threads_joined"] is True
    assert steps[-1]["tile"] == 64


def test_retry_exhaustion_is_bounded_and_preserves_the_original_failure():
    steps: list = []
    failures: list = []

    def run_once(tile, attempt):
        return _run_attempt(
            tile_px=int(tile),
            fail_until_tile=None,
            consumer_steps=steps,
            raise_always=True,
        )

    with pytest.raises(har.RetryExhaustedError) as excinfo:
        har.run_with_host_allocation_retry(
            initial_tile_px=256,
            ladder=(256, 128, 64, 32),
            run_once=run_once,
            on_failure=lambda exc, failure, attempt, tile: failures.append(
                failure.to_dict() if failure else None
            ),
        )
    assert "2" in str(excinfo.value)
    assert len(steps) == 3  # initial + exactly two retries
    assert all(step["telemetry"]["ledger"]["balanced"] for step in steps)
    assert all(step["telemetry"]["threads_joined"] for step in steps)
    assert failures and failures[0]["kind"] == har.KIND_NUMPY_ARRAY


def test_retry_floor_is_terminal_and_never_invents_a_rung():
    steps: list = []

    def run_once(tile, attempt):
        return _run_attempt(
            tile_px=int(tile),
            fail_until_tile=None,
            consumer_steps=steps,
            raise_always=True,
        )

    with pytest.raises(har.RetryFloorError):
        har.run_with_host_allocation_retry(
            initial_tile_px=64,
            ladder=(64, 32),
            run_once=run_once,
        )
    assert len(steps) == 2  # 64 then 32; no third, no invented rung
    assert all(step["telemetry"]["ledger"]["balanced"] for step in steps)


def test_non_host_errors_are_never_retried():
    calls = {"n": 0}

    def run_once(tile, attempt):
        calls["n"] += 1
        raise RuntimeError("science or commit error")

    with pytest.raises(RuntimeError, match="science or commit error"):
        har.run_with_host_allocation_retry(
            initial_tile_px=256, ladder=(256, 128, 64), run_once=run_once
        )
    assert calls["n"] == 1


def test_cuda_oom_is_not_mistaken_for_a_host_allocation_failure():
    class OutOfMemoryError(RuntimeError):
        pass

    OutOfMemoryError.__module__ = "cupy.cuda.memory"
    calls = {"n": 0}

    def run_once(tile, attempt):
        calls["n"] += 1
        raise OutOfMemoryError("CUDA out of memory")

    with pytest.raises(OutOfMemoryError):
        har.run_with_host_allocation_retry(
            initial_tile_px=256, ladder=(256, 128, 64), run_once=run_once
        )
    assert calls["n"] == 1


def test_pipeline_tolerance_is_explicit_and_included_in_the_peak():
    steps: list = []
    results, telemetry = _run_attempt(
        tile_px=35,  # consume reserve 140
        fail_until_tile=None,
        consumer_steps=steps,
        host_tolerance_bytes=80,
        budget=100,
    )
    assert results == [0, 1, 2, 3]
    assert telemetry["ledger"]["balanced"] is True
    tolerance = telemetry["host_tolerance"]
    assert tolerance["granted_bytes"] == 80
    assert tolerance["base_budget_bytes"] == 100
    assert tolerance["effective_capacity_bytes"] == 180
    assert int(telemetry["ledger"]["host_peak_bytes"]) <= 180
    assert tolerance["paging_observed_bytes"] is None


def test_pipeline_without_tolerance_still_refuses_the_same_peak():
    steps: list = []
    with pytest.raises(zpar.PipelineCreditRefused):
        _run_attempt(
            tile_px=35,
            fail_until_tile=None,
            consumer_steps=steps,
            host_tolerance_bytes=0,
            budget=100,
        )
    assert steps[0]["telemetry"]["ledger"]["balanced"] is True
