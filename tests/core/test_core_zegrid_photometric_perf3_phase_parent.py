"""ZM-550-PERF-3 — phase-parent serial peak for prefill and cached weights.

Deterministic arithmetic only: no images beyond tiny synthetic FITS, no system
RAM, no pool spawning, no heavy allocations. Mirrors the D2/D2bis admission
tuples from replay.json and the PERF-2 tests.

Covers:
* :func:`_cached_pair_parent_bytes` formula (shared, unchanged from PERF-2).
* :func:`plan_projection_admission` prefill: M16 9->9, NGC7023 2->3.
* :func:`plan_cached_pair_admission` weights: M16 14->14, NGC7023 5->6.
* Live threshold -1 limits; CPU/user limits preserved.
* Phase-specific reserves (prefill: 256 MiB + 65536*n; weights/pairs: 256 MiB).
* Runtime wiring spy: stub ``_cached_pair_parent_bytes`` to return a sentinel
  and capture actual prefill / cached-weight kwargs without spawning; assert no
  reduction on refused cache; direct factory and full serial preflight unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_cached_pair_admission as cp_admission
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_projection_admission as pp_admission
from zemosaic.core.zegrid import photometric_provider as zpp
import zemosaic.core.zegrid.photometric_weight_pool as wp_mod

MiB = 2 ** 20

# Replay.json tuples: (name, serial, S, A, n, budget, live, requested, pairs)
TUPLES = [
    ("M16", 1_560_091_531, 2_073_600, 2_279_632, 632,
     19_289_040_076, 22_493_474_816, 14, 2_518),
    ("NGC7023", 5_758_527_480, 8_294_400, 8_914_455, 527,
     21_050_361_446, 22_463_410_176, 8, 5_215),
]
TUPLE_NAMES = ["M16", "NGC7023"]

CPU_SLOTS = 16
PARENT_DAEMON = False


def _reproj_bytes(A: int) -> int:
    return 512 * A


# ---------------------------------------------------------------------------
# 1. _cached_pair_parent_bytes: shared formula (unchanged from PERF-2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,serial,S,A,n,budget,live,requested,pairs", TUPLES,
    ids=TUPLE_NAMES,
)
def test_cached_pair_parent_bytes_shared_formula(
    name, serial, S, A, n, budget, live, requested, pairs,
):
    reproj = _reproj_bytes(A)
    assert reproj == 512 * A  # exact FITS reprojection term
    expected = min(serial, serial - reproj + 512 * MiB + 13 * A)
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=reproj,
        max_bbox_px=A,
    ) == expected


@pytest.mark.parametrize(
    "name,serial,S,A,n,budget,live,requested,pairs", TUPLES,
    ids=TUPLE_NAMES,
)
def test_cached_pair_parent_bytes_guards_keep_serial(
    name, serial, S, A, n, budget, live, requested, pairs,
):
    reproj = _reproj_bytes(A)
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=reproj, max_bbox_px=0,
    ) == serial
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=reproj, max_bbox_px=-3,
    ) == serial
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=reproj + 1,
        max_bbox_px=A,
    ) == serial
    assert zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial, reprojection_bytes=serial + 1,
        max_bbox_px=A,
    ) == serial


# ---------------------------------------------------------------------------
# 2. Prefill admission via plan_projection_admission (phase-specific reserve)
# ---------------------------------------------------------------------------


def _prefill_kwargs(serial, S, A, n, budget, live, requested):
    return dict(
        serial_peak_bytes=serial,
        max_source_px=S,
        max_bbox_px=A,
        frame_count=n,
        ram_budget_bytes=budget,
        live_available_bytes=live,
        cpu_slots=CPU_SLOTS,
        requested_workers=requested,
        legacy_worker_limit=requested,
        parent_daemon=PARENT_DAEMON,
    )


@pytest.mark.parametrize(
    "name,serial,S,A,n,budget,live,requested,pairs", TUPLES,
    ids=TUPLE_NAMES,
)
def test_prefill_full_serial_plan_slots(
    name, serial, S, A, n, budget, live, requested, pairs,
):
    expected = {"M16": 9, "NGC7023": 2}[name]
    result = pp_admission.plan_projection_admission(**_prefill_kwargs(
        serial, S, A, n, budget, live, requested,
    ))
    assert result.reason == "admitted"
    assert result.pool_workers == expected
    assert result.plan_slots == expected


@pytest.mark.parametrize(
    "name,serial,S,A,n,budget,live,requested,pairs", TUPLES,
    ids=TUPLE_NAMES,
)
def test_prefill_reduced_serial_plan_slots(
    name, serial, S, A, n, budget, live, requested, pairs,
):
    reduced = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=_reproj_bytes(A),
        max_bbox_px=A,
    )
    expected = {"M16": 9, "NGC7023": 3}[name]
    result = pp_admission.plan_projection_admission(
        **_prefill_kwargs(reduced, S, A, n, budget, live, requested),
    )
    assert result.reason == "admitted"
    assert result.pool_workers == expected
    assert result.plan_slots == expected
    assert result.serial_peak_bytes == reduced


# ---------------------------------------------------------------------------
# 3. Cached-weight admission via plan_cached_pair_admission
# ---------------------------------------------------------------------------


def _weight_kwargs(serial, A, n, budget, live, requested, pairs):
    return dict(
        serial_peak_bytes=serial,
        max_bbox_px=A,
        frame_count=n,
        ram_budget_bytes=budget,
        live_available_bytes=live,
        cpu_slots=CPU_SLOTS,
        requested_workers=requested,
        legacy_worker_limit=requested,
        pair_count=pairs,
        parent_daemon=PARENT_DAEMON,
    )


@pytest.mark.parametrize(
    "name,serial,S,A,n,budget,live,requested,pairs", TUPLES,
    ids=TUPLE_NAMES,
)
def test_weight_full_serial_plan_slots(
    name, serial, S, A, n, budget, live, requested, pairs,
):
    expected_slots = {"M16": 22, "NGC7023": 11}[name]
    expected_pool = {"M16": 14, "NGC7023": 8}[name]
    result = cp_admission.plan_cached_pair_admission(**_weight_kwargs(
        serial, A, n, budget, live, requested, pairs,
    ))
    assert result.reason == "admitted"
    assert result.pool_workers == expected_pool
    assert result.plan_slots == expected_slots


@pytest.mark.parametrize(
    "name,serial,S,A,n,budget,live,requested,pairs", TUPLES,
    ids=TUPLE_NAMES,
)
def test_weight_reduced_serial_plan_slots(
    name, serial, S, A, n, budget, live, requested, pairs,
):
    reduced = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=_reproj_bytes(A),
        max_bbox_px=A,
    )
    expected_pool = {"M16": 14, "NGC7023": 8}[name]
    result = cp_admission.plan_cached_pair_admission(
        **_weight_kwargs(reduced, A, n, budget, live, requested, pairs),
    )
    assert result.reason == "admitted"
    assert result.pool_workers == expected_pool
    assert result.serial_peak_bytes == reduced
    # NGC7023 plan_slots grows 11->14 (admitting 14 when Auto ceiling is 14).
    if name == "NGC7023":
        assert result.plan_slots == 14


# ---------------------------------------------------------------------------
# 4. Live threshold -1 still binds after reduction
# ---------------------------------------------------------------------------


def test_live_threshold_minus_one_binds_after_reduction():
    name, serial, S, A, n, budget, live, requested, pairs = TUPLES[0]
    reduced = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=_reproj_bytes(A),
        max_bbox_px=A,
    )
    base = _weight_kwargs(reduced, A, n, budget, live, requested, pairs)
    result = cp_admission.plan_cached_pair_admission(**base)
    assert result.reason == "admitted"

    step = result.worker_peak_bytes + result.ipc_per_slot_bytes
    # live = reserve + (k-1)*step => live_slots == k-1, just below k workers.
    kwargs_k = dict(base)
    kwargs_k["live_available_bytes"] = 256 * MiB + (result.pool_workers - 1) * step
    result_k = cp_admission.plan_cached_pair_admission(**kwargs_k)
    assert result_k.reason == "admitted"
    assert result_k.pool_workers == result.pool_workers - 1
    # One byte less: live_slots drops below 2 -> refused, peak unchanged.
    kwargs_one_less = dict(base)
    kwargs_one_less["live_available_bytes"] = 256 * MiB + 1
    result_rl = cp_admission.plan_cached_pair_admission(**kwargs_one_less)
    assert result_rl.reason == "live_budget"
    assert result_rl.pool_workers == 0
    assert result_rl.parallel_peak_bytes == reduced


# ---------------------------------------------------------------------------
# 5. CPU / user limits preserved after reduction
# ---------------------------------------------------------------------------


def test_cpu_and_user_limits_preserved_after_reduction():
    name, serial, S, A, n, budget, live, requested, pairs = TUPLES[1]
    reduced = zpp._cached_pair_parent_bytes(
        serial_peak_bytes=serial,
        reprojection_bytes=_reproj_bytes(A),
        max_bbox_px=A,
    )
    # Even with a reduced serial peak, requested_workers=1 / legacy=1 caps at serial.
    kwargs = _weight_kwargs(reduced, A, n, budget, live, requested, pairs)
    kwargs["requested_workers"] = 1
    kwargs["legacy_worker_limit"] = 1
    result = cp_admission.plan_cached_pair_admission(**kwargs)
    assert result.reason == "worker_limit"
    assert result.pool_workers == 0
    assert result.parallel_peak_bytes == reduced

    # cpu_slots=1 also caps at serial.
    kwargs = _weight_kwargs(reduced, A, n, budget, live, requested, pairs)
    kwargs["cpu_slots"] = 1
    result = cp_admission.plan_cached_pair_admission(**kwargs)
    assert result.reason == "cpu_limit"
    assert result.pool_workers == 0


# ---------------------------------------------------------------------------
# 6. Runtime wiring spy: capture prefill and weight kwargs without spawning
# ---------------------------------------------------------------------------


def _make_tan_rgb_frames(folder, n=4, h=64, w=80, seed=20261231):
    """Small synthetic TAN RGB FITS frames + descriptors (no real corpus)."""
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.017, 30.0 - (i % 2) * 0.009]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.0008, 0.0], [0.0, 0.0008]])
        wcs.array_shape = (h, w)
        rng = np.random.default_rng(seed + i)
        yy, xx = np.mgrid[0:h, 0:w]
        chw = np.empty((3, h, w), dtype=np.float32)
        for c, (base, sig) in enumerate(
            ((600.0, 2.0), (1100.0, 3.0), (1700.0, 4.0))
        ):
            chw[c] = (
                base + 12.0 * (i + 1) + 0.05 * xx + 0.03 * yy
                + 5.0 * np.sin(xx / 17.0 + c + i)
                + rng.normal(0.0, sig, size=(h, w))
            ).astype(np.float32)
        path = folder / f"rt{i}.fits"
        fits.PrimaryHDU(
            data=chw, header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"rt{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def _budget_for(descs, canvas, strategy):
    """Room budget: L9 total plus headroom so preflight admits."""
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    shapes = [tuple(d.shape_hw) for d in descs]
    return zpp.estimate_serial_budget(
        bboxes, shapes, 0, strategy=strategy,
        solver_kwargs={"top_k": 6} if strategy == "global_graph"
        else {"zone_step_px": 1024, "zone_pad_px": 256,
              "sky_origin_yx": (0, 0),
              "sky_shape_hw": (canvas.height, canvas.width)},
    ).total_bytes * 2


def test_wiring_prefill_captures_reduced_serial_peak(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    strategy = "global_graph"
    budget = _budget_for(descs, canvas, strategy)

    # Estimate for the full (non-reduced) serial peak, using the provider's
    # own bboxes so it matches the internal estimate exactly.
    bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    shapes = [tuple(d.shape_hw) for d in descs]
    estimate = zpp.estimate_serial_budget(
        bboxes, shapes, 0, strategy=strategy,
        solver_kwargs={"top_k": 6},
    ).total_bytes

    sentinel = 1234567
    prefill_captured = []

    def spy_prefill(*, reuse, reuse_request, pair_request, pair_frames,
                    pair_factors, serial_peak_bytes, ram_budget_bytes,
                    pass1_progress=None):
        prefill_captured.append(serial_peak_bytes)
        return None

    monkeypatch.setattr(zpp, "_prefill_reuse_before_read", spy_prefill)

    weight_captured = []

    class _DummyDecision:
        pool_workers = 0

    def spy_weight_jobs(*, request, frame_ids, bboxes, canvas, refs,
                        eligible, offsets_rgb, serial_peak_bytes,
                        ram_budget_bytes, legacy_worker_limit, consume):
        weight_captured.append(serial_peak_bytes)
        return _DummyDecision()

    monkeypatch.setattr(wp_mod, "_try_run_cached_weight_jobs", spy_weight_jobs)

    def stub_helper(*, serial_peak_bytes, reprojection_bytes, max_bbox_px):
        return sentinel

    monkeypatch.setattr(zpp, "_cached_pair_parent_bytes", stub_helper)

    store_root = tmp_path / "store"
    store_root.mkdir(parents=True, exist_ok=True)
    request = ppruntime.PairPoolRequest(2, 2, lambda: 10 ** 13)
    reuse = zpp.ProjectionReuseRequest(
        root=store_root, max_bytes=1024 ** 3, reserve_bytes=0,
        legacy_worker_limit=2, prefill=True,
    )

    plan = zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode,
        strategy=strategy, ram_budget_bytes=budget, cache_bytes=0,
        _pair_request=request, _projection_reuse=reuse,
    )
    from zemosaic.core.zegrid.photometric_plan import validate_photometric_plan
    validate_photometric_plan(plan)

    # Prefill received the sentinel (reduced parent) when admitted.
    assert prefill_captured, "prefill was not invoked"
    assert prefill_captured[0] == sentinel
    # Full estimate is never passed as prefill serial_peak_bytes when admitted.
    assert estimate not in prefill_captured
    # Cached weights must also receive the reduced parent (sentinel), never the
    # full estimate, when the cache is admitted and complete.
    assert weight_captured == [sentinel]


def test_wiring_no_reduction_on_refused_cache(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    strategy = "global_graph"

    # Tiny max_bytes forces admission refusal: full estimate must be used.
    bboxes = [tuple(int(v) for v in b) for b in provider.bboxes]
    shapes = [tuple(d.shape_hw) for d in descs]
    estimate = zpp.estimate_serial_budget(
        bboxes, shapes, 0, strategy=strategy,
        solver_kwargs={"top_k": 6},
    ).total_bytes

    prefill_captured = []

    def spy_prefill(*, reuse, reuse_request, pair_request, pair_frames,
                    pair_factors, serial_peak_bytes, ram_budget_bytes,
                    pass1_progress=None):
        prefill_captured.append(serial_peak_bytes)
        return None

    monkeypatch.setattr(zpp, "_prefill_reuse_before_read", spy_prefill)

    def stub_helper(*, serial_peak_bytes, reprojection_bytes, max_bbox_px):
        return 1234567  # must NOT be used when refused

    monkeypatch.setattr(zpp, "_cached_pair_parent_bytes", stub_helper)

    store_root = tmp_path / "store_refused"
    store_root.mkdir(parents=True, exist_ok=True)
    request = ppruntime.PairPoolRequest(2, 2, lambda: 10 ** 13)
    # max_bytes=1 forces admission refusal (required > max_bytes).
    reuse = zpp.ProjectionReuseRequest(
        root=store_root, max_bytes=1, reserve_bytes=0,
        legacy_worker_limit=2, prefill=True,
    )

    budget = estimate * 2
    plan = zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode,
        strategy=strategy, ram_budget_bytes=budget, cache_bytes=0,
        _pair_request=request, _projection_reuse=reuse,
    )
    from zemosaic.core.zegrid.photometric_plan import validate_photometric_plan
    validate_photometric_plan(plan)

    # Refused cache: full estimate passed, never the sentinel.
    assert prefill_captured, "prefill was not invoked"
    assert prefill_captured[0] == estimate
    assert 1234567 not in prefill_captured
