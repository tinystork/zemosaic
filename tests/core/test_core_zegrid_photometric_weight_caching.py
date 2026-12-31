"""ZM-550-M3d7k5 — cached historical weight pass wired into both photometric solvers.

Exercises the private opt-in wiring: solve_provider_photometric_plan /
build_fits_photometric_plan with _pair_request + _projection_reuse attaches
cached_weight_hook to the stream and the two solvers forward it as
_try_cached to measure_historical_weight_pass.

Two paths, both compared against the direct (no-hook) plan with strict
plan_sha256 parity:

(a) serial fallback: probe too low -> cached admission serial
    (pool_workers == 0) -> hook refuses -> unchanged series path,
    bit-identical plan.
(b) real spawn: probe high -> cached admission spawns (pool_workers > 0)
    -> bit-identical plan, with consume actually invoked (not a silent
    fallback).

The relative-photometry global is always restored (autouse fixture, mirroring
tests/core/test_core_zegrid_photometric_fits_reuse.py).
"""

from __future__ import annotations

import copy
import contextlib

import numpy as np
import pytest
import psutil

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_plan import (
    plan_sha256,
    validate_photometric_plan,
)

from tests.core.test_core_zegrid_photometric_fits_reuse import (  # noqa: E402
    LiveProbe,
    _make_tan_rgb_frames,
    _require_spawn_resources,
    _reuse_request,
)

# ---------------------------------------------------------------------------
# Global-state hygiene: always restore the relative-photometry factors.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _relative_photometry_restored():
    yield
    assert zz._RELATIVE_PHOTOMETRY_FACTORS is None, (
        "relative photometry globals were not restored")


@contextlib.contextmanager
def _armed(factors):
    saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    zz._arm_relative_photometry_factors(factors)
    try:
        yield
    finally:
        zz._arm_relative_photometry_factors(saved)


def _budget():
    return min(2 * 1024 ** 3, int(psutil.virtual_memory().available))


def _build_plan(descs, canvas, strategy, budget, *, pair_request=None,
                projection_reuse=None):
    return zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=budget,
        cache_bytes=0,
        _pair_request=pair_request,
        _projection_reuse=projection_reuse,
    )


# ---------------------------------------------------------------------------
# (a) Serial fallback: low probe -> pool_workers == 0 -> unchanged series path.
# ---------------------------------------------------------------------------


def test_cached_weight_serial_fallback_matches_direct(tmp_path):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = _budget()

    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)

    decisions = []
    probe = LiveProbe([1])  # far below any staged-plane footprint
    request = ppruntime.PairPoolRequest(
        2, 2, probe, on_decision=decisions.append,
    )
    with _armed(None):
        plan = _build_plan(
            descs, canvas, "global_graph", budget, pair_request=request,
            projection_reuse=_reuse_request(tmp_path),
        )
    validate_photometric_plan(plan)

    # Bit-identical to the direct plan: the hook refused and the series path
    # ran exactly as before.
    assert plan_sha256(plan) == direct_sha

    # Cached weight admission took the serial decision (no spawn).
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason in ("live_budget", "plan_budget")


# ---------------------------------------------------------------------------
# (b) Real spawn: high probe -> pool_workers > 0 -> consume actually invoked.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_cached_weight_real_spawn_matches_direct(tmp_path, monkeypatch,
                                                 strategy):
    _require_spawn_resources()
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    budget = _budget()

    direct = _build_plan(descs, canvas, strategy, budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)

    # Spy on the pool runner to attest that consume was actually invoked.
    import zemosaic.core.zegrid.photometric_weight_pool as weight_pool_mod

    consume_calls = []
    run_decisions = []

    orig_run = weight_pool_mod._try_run_cached_weight_jobs

    def _wrapped_run(*, request, frame_ids, bboxes, canvas, refs, eligible,
                     offsets_rgb, serial_peak_bytes, ram_budget_bytes,
                     legacy_worker_limit, consume, tick=None):
        def _wrapped_consume(i, result):
            consume_calls.append((int(i), result))
            return consume(i, result)

        decision = orig_run(
            request=request,
            frame_ids=frame_ids,
            bboxes=bboxes,
            canvas=canvas,
            refs=refs,
            eligible=eligible,
            offsets_rgb=offsets_rgb,
            serial_peak_bytes=serial_peak_bytes,
            ram_budget_bytes=ram_budget_bytes,
            legacy_worker_limit=legacy_worker_limit,
            consume=_wrapped_consume,
        )
        run_decisions.append(decision)
        return decision

    monkeypatch.setattr(
        weight_pool_mod, "_try_run_cached_weight_jobs", _wrapped_run,
    )

    decisions = []
    request = ppruntime.PairPoolRequest(
        2, 2,
        lambda: int(psutil.virtual_memory().available),
        on_decision=decisions.append,
    )
    with _armed(None):
        plan = _build_plan(
            descs, canvas, strategy, budget, pair_request=request,
            projection_reuse=_reuse_request(tmp_path),
        )
    validate_photometric_plan(plan)

    # Bit-identical to the direct (series) plan: cached path matches series.
    assert plan_sha256(plan) == direct_sha

    # The hook ran once and really spawned workers: not a silent fallback.
    assert len(run_decisions) == 1
    assert run_decisions[0].pool_workers > 0
    # consume was delivered once per eligible frame, in ascending order.
    assert len(consume_calls) == n
    assert [idx for idx, _ in consume_calls] == list(range(n))
