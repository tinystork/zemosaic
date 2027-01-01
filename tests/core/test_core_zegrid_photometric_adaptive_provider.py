"""ZM-550 PERF-ADAPTIVE-P8 — private provider wiring of P7 adaptive pairs.

Covers the private _AdaptivePairRequest, the Step-C eligibility/binding
checks, fallback to the original cached context only on ineligible/initial
None, factor guards, real P7 plumbing at the factory with r18-style fakes,
and build_fits_photometric_plan threading for both strategies.
"""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np
import pytest
from astropy.wcs import WCS
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))
import test_core_zegrid_photometric_adaptive_pairs as p7t  # noqa: E402

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_adaptive_pairs as adaptive_mod
from zemosaic.core.zegrid import photometric_cached_pair_runtime as cpruntime
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_pair_epoch_pool import PairPressureBlocked
from zemosaic.core.zegrid.photometric_pair_runtime import PairPoolRequest
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef, projection_nbytes,
)

CANVAS = SimpleNamespace(width=1000, height=1000)
BBOX = (0, 1000, 0, 1000)
FRAME_IDS = ("f0", "f1")
BBOXES = (BBOX, BBOX)
REFS = tuple(
    ProjectionRef(
        path=f"/tmp/zemosaic_p8_proj_{i}.bin", index=i, bbox=BBOX,
        nbytes=projection_nbytes(BBOX),
    )
    for i in range(2)
)
FRAMES = tuple(
    SimpleNamespace(frame_id=SimpleNamespace(logical_path=fid))
    for fid in FRAME_IDS
)


@pytest.fixture(autouse=True)
def _factors_none(monkeypatch):
    monkeypatch.setattr(zz, "_RELATIVE_PHOTOMETRY_FACTORS", None)


def _limit_inputs(**overrides):
    plan = dict(p7t.BASE_PLAN)
    data = {
        "requested_workers": None,
        "accessible_cpu_slots": 16,
        "worker_budget_bytes": 7_000_000,
        "footprint_bytes": 1_000_000,
        "bundle_workers": 7,
        "effective_workers": 7,
        "gauge_pairs_plan": plan,
        "active_scheduler": True,
        "credit_applied": False,
        "credit_open": False,
    }
    data.update(overrides)
    return data


def _reuse(*, admitted=True, fallback_reason=None, refs=REFS,
           prefill_in_progress=False):
    return SimpleNamespace(
        is_admitted=admitted,
        fallback_reason=fallback_reason,
        refs=refs,
        frame_ids=FRAME_IDS,
        bboxes=BBOXES,
        _prefill_in_progress=prefill_in_progress,
        direct_reads=0,
        cache_hits=0,
        staged_bytes=0,
        required_bytes=0,
    )


def _pair_request(workers=7, cpu=16, live=None):
    return PairPoolRequest(
        workers, cpu, lambda: (p7t.BASE_LIVE if live is None else live),
    )


def _build_ctx(
    *, adaptive, reuse=None, pair_request=None, pair_frames=FRAMES,
    pair_factors=None, frame_ids=FRAME_IDS, bboxes=BBOXES,
    pair_canvas=CANVAS, serial_peak_bytes=p7t.PARENT_BYTES,
    reprojection_bytes=None, ram_budget_bytes=p7t.RAM_BUDGET,
    legacy_worker_limit=7, direct_ctx=None,
):
    if reuse is None:
        reuse = _reuse()
    if pair_request is None:
        pair_request = _pair_request()

    def _direct(count):
        if direct_ctx is None:
            @contextlib.contextmanager
            def _d():
                yield "direct"
            return _d()
        return direct_ctx(count)

    return zpp._make_reuse_pair_pool_context(
        reuse=reuse,
        pair_request=pair_request,
        pair_frames=pair_frames,
        pair_factors=pair_factors,
        frame_ids=frame_ids,
        bboxes=bboxes,
        pair_canvas=pair_canvas,
        serial_peak_bytes=serial_peak_bytes,
        reprojection_bytes=reprojection_bytes,
        ram_budget_bytes=ram_budget_bytes,
        legacy_worker_limit=legacy_worker_limit,
        direct_pair_pool_context=_direct,
        on_status=None,
        _adaptive_pairs=adaptive,
    )


def _request(verify_binding=None, on_epoch=None, checkpoint=None,
             limit_inputs=None):
    if verify_binding is None:
        verify_binding = lambda **k: True
    if on_epoch is None:
        on_epoch = lambda **k: None
    return zpp._AdaptivePairRequest(
        limit_inputs=limit_inputs or _limit_inputs(),
        verify_binding=verify_binding,
        on_epoch=on_epoch,
        checkpoint=checkpoint,
    )


# ---------------------------------------------------------------------------
# _AdaptivePairRequest
# ---------------------------------------------------------------------------

def test_adapt_request_validation_freeze_and_snapshots():
    with pytest.raises(TypeError):
        zpp._AdaptivePairRequest(
            limit_inputs=_limit_inputs(), verify_binding=None,
            on_epoch=lambda **k: None,
        )
    with pytest.raises(TypeError):
        zpp._AdaptivePairRequest(
            limit_inputs=_limit_inputs(), verify_binding=lambda **k: True,
            on_epoch=None,
        )
    with pytest.raises(TypeError):
        zpp._AdaptivePairRequest(
            limit_inputs=_limit_inputs(), verify_binding=lambda **k: True,
            on_epoch=lambda **k: None, checkpoint=1,
        )
    with pytest.raises(ValueError):
        zpp._AdaptivePairRequest(
            limit_inputs=[("x", 1)], verify_binding=lambda **k: True,
            on_epoch=lambda **k: None,
        )

    inputs = _limit_inputs()
    original_plan = inputs["gauge_pairs_plan"]
    seen = {}

    def verify_binding(**kwargs):
        seen.update(kwargs)
        return True

    request = _request(verify_binding=verify_binding, limit_inputs=inputs)
    with pytest.raises(Exception):
        request.limit_inputs = {}
    # Mutating the caller's original facts cannot affect the frozen request.
    original_plan["workers"] = 999
    inputs["accessible_cpu_slots"] = 1
    assert request.limit_inputs["gauge_pairs_plan"]["workers"] == 7
    assert request.limit_inputs["accessible_cpu_slots"] == 16

    @contextlib.contextmanager
    def fake_adaptive(**kwargs):
        yield None

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(adaptive_mod, "adaptive_pair_context", fake_adaptive)
        ctx = _build_ctx(adaptive=request)
        with ctx(600):
            pass
    finally:
        monkeypatch.undo()
    assert seen["frame_ids"] == FRAME_IDS
    assert seen["bboxes"] == BBOXES
    assert seen["canvas"].width == 1000
    assert seen["limit_inputs"]["gauge_pairs_plan"]["workers"] == 7
    # Independent copy: mutating the callback snapshot did not touch request.
    seen["limit_inputs"]["gauge_pairs_plan"]["workers"] = 555
    assert request.limit_inputs["gauge_pairs_plan"]["workers"] == 7


# ---------------------------------------------------------------------------
# Eligibility / binding / fallback with a fake P7 context
# ---------------------------------------------------------------------------

def _patch_adaptive(monkeypatch, factory, events=None):
    if events is None:
        events = []

    @contextlib.contextmanager
    def fake_adaptive(**kwargs):
        events.append(("adaptive_enter", kwargs))
        try:
            yield factory(kwargs)
        finally:
            events.append(("adaptive_exit", kwargs))

    monkeypatch.setattr(adaptive_mod, "adaptive_pair_context", fake_adaptive)
    return events


def _patch_cached(monkeypatch, value="cached", events=None):
    calls = []

    @contextlib.contextmanager
    def fake_cached(**kwargs):
        calls.append(kwargs)
        if events is not None:
            events.append(("cached_enter", kwargs))
        try:
            yield value
        finally:
            if events is not None:
                events.append(("cached_exit", kwargs))

    monkeypatch.setattr(cpruntime, "cached_pair_pool_context", fake_cached)
    return calls


def _patch_direct(monkeypatch):
    calls = []

    @contextlib.contextmanager
    def fake_direct(pair_count):
        calls.append(pair_count)
        yield "direct"

    monkeypatch.setattr(ppruntime, "_make_pair_pool_context",
                        lambda **k: fake_direct)
    return calls


def test_ineligible_bindings_use_original_cached_context(monkeypatch):
    events = []
    cached = _patch_cached(monkeypatch, value="cached", events=events)
    adaptive_seen = []
    monkeypatch.setattr(
        adaptive_mod, "adaptive_pair_context",
        lambda **k: adaptive_seen.append(k),
    )
    verified = []
    request = _request(verify_binding=lambda **k: verified.append(k) or True)

    cases = [
        # effective_workers != pair_request.requested_workers
        dict(adaptive=request, pair_request=_pair_request(workers=8)),
        # accessible_cpu_slots != pair_request.cpu_slots
        dict(adaptive=request, pair_request=_pair_request(cpu=8)),
        # legacy_worker_limit mismatch
        dict(adaptive=request, legacy_worker_limit=2),
        # P4 ineligible (credit)
        dict(adaptive=_request(limit_inputs=_limit_inputs(credit_applied=True))),
        # pair_count < 512
        dict(adaptive=request, count=511),
        # prefill still active
        dict(adaptive=request, reuse=_reuse(prefill_in_progress=True)),
        # binding returns truthy non-True
        dict(adaptive=_request(verify_binding=lambda **k: 1)),
    ]
    monkeypatch.setattr(ppruntime, "_verify_parent_factors",
                        lambda frames, expected: None)
    for case in cases:
        case = dict(case)
        count = case.pop("count", 600)
        ctx = _build_ctx(**case)
        with ctx(count) as value:
            assert value == "cached"
    assert len(cached) == len(cases)
    assert adaptive_seen == []
    assert verified == []


def test_initial_none_exits_adaptive_then_cached_once(monkeypatch):
    events = []
    cached = _patch_cached(monkeypatch, value="cached", events=events)
    _patch_adaptive(monkeypatch, lambda kwargs: None, events=events)
    ctx = _build_ctx(adaptive=_request())
    with ctx(600) as value:
        assert value == "cached"
    assert len(cached) == 1
    kinds = [e[0] for e in events]
    assert kinds == ["adaptive_enter", "adaptive_exit", "cached_enter",
                     "cached_exit"]


def test_adaptive_facade_used_once_and_errors_no_replay(monkeypatch):
    events = []
    cached = _patch_cached(monkeypatch, value="cached", events=events)
    facade = object()
    adapt_enters = []
    _patch_adaptive(
        monkeypatch,
        lambda kwargs: adapt_enters.append(kwargs) or facade,
    )
    on_epoch_calls = []

    def on_epoch(**kwargs):
        on_epoch_calls.append(kwargs)

    request = _request(on_epoch=on_epoch)
    ctx = _build_ctx(adaptive=request)
    with ctx(600) as value:
        assert value is facade
    assert len(adapt_enters) == 1
    assert cached == []
    assert adapt_enters[0]["qualified"] is True
    assert adapt_enters[0]["pair_count"] == 600
    assert adapt_enters[0]["parent_bytes"] == p7t.PARENT_BYTES
    assert adapt_enters[0]["ram_budget_bytes"] == p7t.RAM_BUDGET
    assert adapt_enters[0]["limit_inputs"]["effective_workers"] == 7
    # live callback uses the pair request probe.
    probe = adapt_enters[0]["live_available_bytes_fn"]
    assert probe() == p7t.BASE_LIVE

    # Error inside adaptive entry propagates; cached path never entered.
    events.clear()

    @contextlib.contextmanager
    def raising(**kwargs):
        raise PairPressureBlocked("pressure")
        yield

    monkeypatch.setattr(adaptive_mod, "adaptive_pair_context", raising)
    ctx = _build_ctx(adaptive=request)
    with pytest.raises(PairPressureBlocked):
        with ctx(600):
            pass
    assert cached == []
    assert events == []


def test_incomplete_and_direct_paths_untouched(monkeypatch):
    adaptive_seen = []
    monkeypatch.setattr(
        adaptive_mod, "adaptive_pair_context",
        lambda **k: adaptive_seen.append(k),
    )
    # Incomplete admitted cache without fallback: fail closed.
    ctx = _build_ctx(adaptive=_request(),
                     reuse=_reuse(refs=(REFS[0], None)))
    with pytest.raises(RuntimeError, match="incomplete"):
        with ctx(600):
            pass
    assert adaptive_seen == []

    # Refused admission: original direct fallback unchanged.
    direct_calls = []
    calls = []

    @contextlib.contextmanager
    def fake_cached(**kwargs):
        calls.append(kwargs)
        yield "cached"

    monkeypatch.setattr(cpruntime, "cached_pair_pool_context", fake_cached)
    monkeypatch.setattr(ppruntime, "_verify_parent_factors",
                        lambda frames, expected: None)

    @contextlib.contextmanager
    def fake_direct(pair_count):
        direct_calls.append(pair_count)
        yield "direct"

    ctx = zpp._make_reuse_pair_pool_context(
        reuse=_reuse(admitted=False, fallback_reason="admission_refused"),
        pair_request=_pair_request(),
        pair_frames=FRAMES,
        pair_factors=None,
        frame_ids=FRAME_IDS,
        bboxes=BBOXES,
        pair_canvas=CANVAS,
        serial_peak_bytes=p7t.PARENT_BYTES,
        reprojection_bytes=None,
        ram_budget_bytes=p7t.RAM_BUDGET,
        legacy_worker_limit=7,
        direct_pair_pool_context=fake_direct,
        on_status=None,
        _adaptive_pairs=_request(),
    )
    with ctx(600) as value:
        assert value == "direct"
    assert direct_calls == [600]
    assert calls == []
    assert adaptive_seen == []


def test_factor_mutation_after_on_epoch_refused(monkeypatch):
    factors = {"f0": (1.0, 1.0, 1.0), "f1": (1.0, 1.0, 1.0)}
    monkeypatch.setattr(zz, "_RELATIVE_PHOTOMETRY_FACTORS", factors)
    pair_factors = ppruntime._snapshot_parent_factors(FRAMES)
    assert pair_factors is not None
    cached_calls = _patch_cached(monkeypatch, value="cached")

    mutated = {"done": False}

    def on_epoch(**kwargs):
        if not mutated["done"]:
            mutated["done"] = True
            zz._RELATIVE_PHOTOMETRY_FACTORS = {
                "f0": (2.0, 1.0, 1.0), "f1": (1.0, 1.0, 1.0),
            }

    @contextlib.contextmanager
    def fake_adaptive(**kwargs):
        kwargs["on_epoch"](start_ordinal=0, count=600, decision=object())
        yield object()

    monkeypatch.setattr(adaptive_mod, "adaptive_pair_context", fake_adaptive)
    ctx = _build_ctx(
        adaptive=_request(on_epoch=on_epoch),
        pair_frames=FRAMES, pair_factors=pair_factors,
    )
    with pytest.raises(RuntimeError, match="photometry factors|factors"):
        with ctx(600):
            pass
    assert cached_calls == []


def test_verify_binding_mutation_cannot_elevate(monkeypatch):
    monkeypatch.setattr(ppruntime, "_verify_parent_factors",
                        lambda frames, expected: None)
    _patch_cached(monkeypatch, value="cached")
    captured = {}

    @contextlib.contextmanager
    def fake_adaptive(**kwargs):
        captured.update(kwargs)
        yield "facade"

    monkeypatch.setattr(adaptive_mod, "adaptive_pair_context", fake_adaptive)

    def verify_binding(*, frame_ids, bboxes, canvas, limit_inputs):
        # Tamper with the callback snapshot only.
        limit_inputs["effective_workers"] = 99
        limit_inputs["accessible_cpu_slots"] = 99
        limit_inputs["gauge_pairs_plan"]["workers"] = 99
        return True

    ctx = _build_ctx(adaptive=_request(verify_binding=verify_binding))
    with ctx(600) as value:
        assert value == "facade"
    passed = captured["limit_inputs"]
    assert passed["effective_workers"] == 7
    assert passed["accessible_cpu_slots"] == 16
    assert passed["gauge_pairs_plan"]["workers"] == 7


# ---------------------------------------------------------------------------
# Real P7 plumbing through the factory (>=512 synthetic pairs)
# ---------------------------------------------------------------------------

def test_factory_real_p7_ordered_once_600_pairs(monkeypatch):
    env = p7t.env.__wrapped__(monkeypatch)
    pair_request = PairPoolRequest(7, 16, lambda: p7t.BASE_LIVE)
    bound = []
    epochs = []

    def verify_binding(*, frame_ids, bboxes, canvas, limit_inputs):
        bound.append((frame_ids, bboxes, canvas.width, canvas.height,
                      dict(limit_inputs)))
        return True

    request = _request(
        verify_binding=verify_binding,
        on_epoch=lambda **kw: epochs.append(dict(kw)),
    )
    ctx = zpp._make_reuse_pair_pool_context(
        reuse=_reuse(),
        pair_request=pair_request,
        pair_frames=FRAMES,
        pair_factors=None,
        frame_ids=FRAME_IDS,
        bboxes=BBOXES,
        pair_canvas=CANVAS,
        serial_peak_bytes=p7t.PARENT_BYTES,
        reprojection_bytes=None,
        ram_budget_bytes=p7t.RAM_BUDGET,
        legacy_worker_limit=7,
        direct_pair_pool_context=lambda n: (_ for _ in ()).throw(
            AssertionError("direct must not be used")
        ),
        on_status=None,
        _adaptive_pairs=request,
    )
    results = []
    with ctx(600) as facade:
        assert facade is not None
        assert facade.run_ordered(
            p7t._jobs(600), p7t._consume_results(results),
        ) == 600
    assert len(results) == 600
    assert [r[0] for r in results] == list(range(600))
    assert len(bound) == 1
    assert bound[0][0] == FRAME_IDS
    assert bound[0][1] == BBOXES
    assert (bound[0][2], bound[0][3]) == (1000, 1000)
    assert bound[0][4]["effective_workers"] == 7
    assert [e["decision"].state.workers for e in epochs] == [8, 10]
    assert [e["count"] for e in epochs] == [256, 344]
    assert all(e["decision"].ceiling == 14 for e in epochs)
    assert [e.max_workers for e in env.executor.instances] == [8, 10]
    assert env.executor.active == 0


# ---------------------------------------------------------------------------
# build_fits_photometric_plan threading for both strategies
# ---------------------------------------------------------------------------

def _tiny_descriptors(n=3, h=16, w=16):
    out = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.01, 30.0]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        wcs.array_shape = (h, w)
        out.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"af{i}.fits"),
            source_path=f"/tmp/zemosaic_p8_af{i}.fits",
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
        ))
    return out


@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_build_fits_threads_adaptive_request_both_strategies(
    tmp_path, monkeypatch, strategy,
):
    descs = _tiny_descriptors()
    canvas = zg.build_canvas(descs)

    def fake_decode(desc):
        h, w = desc.shape_hw
        plane = np.empty((h, w, 3), dtype=np.float32)
        for c in range(3):
            plane[..., c] = 600.0 + 10.0 * c
        return plane

    monkeypatch.setattr(zz, "_gauge_decode", fake_decode)
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    reuse_request = zpp.ProjectionReuseRequest(
        root=store, max_bytes=1024 ** 3, reserve_bytes=0,
        legacy_worker_limit=7, on_status=None,
    )
    pair_request = PairPoolRequest(7, 16, lambda: p7t.BASE_LIVE)
    request = _request()
    captured = {}

    real_factory = zpp._make_reuse_pair_pool_context

    def spy_factory(**kwargs):
        captured.update(kwargs)
        real = real_factory(**kwargs)

        @contextlib.contextmanager
        def wrapper(pair_count):
            with real(pair_count) as pool:
                yield None  # serial path for the tiny plan
        return wrapper

    monkeypatch.setattr(zpp, "_make_reuse_pair_pool_context", spy_factory)
    plan = zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=10 ** 10,
        cache_bytes=0,
        _pair_request=pair_request,
        _projection_reuse=reuse_request,
        _adaptive_pairs=request,
    )
    from zemosaic.core.zegrid.photometric_plan import (
        validate_photometric_plan,
    )
    validate_photometric_plan(plan)
    assert captured["_adaptive_pairs"] is request
    assert captured["pair_request"] is pair_request
    assert captured["reuse"] is not None
    assert captured["direct_pair_pool_context"] is not None
    # Adaptive not used for this short plan (pair_count < 512) and binding
    # is not called.
    assert type(captured["_adaptive_pairs"]) is zpp._AdaptivePairRequest


def test_build_fits_rejects_adaptive_without_both_requests(tmp_path):
    descs = _tiny_descriptors(2)
    canvas = zg.build_canvas(descs)
    request = _request()
    with pytest.raises(ValueError):
        zpp.build_fits_photometric_plan(
            descs, canvas, zz._gauge_decode,
            strategy="global_graph", ram_budget_bytes=10 ** 10,
            _pair_request=PairPoolRequest(7, 16, lambda: p7t.BASE_LIVE),
            _adaptive_pairs=request,
        )
    with pytest.raises(ValueError):
        zpp.build_fits_photometric_plan(
            descs, canvas, zz._gauge_decode,
            strategy="global_graph", ram_budget_bytes=10 ** 10,
            _adaptive_pairs=request,
        )
    with pytest.raises(TypeError):
        zpp.solve_provider_photometric_plan(
            object(), strategy="global_graph", ram_budget_bytes=10 ** 10,
            _pair_request=PairPoolRequest(7, 16, lambda: 1),
            _projection_reuse=object(),
            _adaptive_pairs=object(),
        )


# ---------------------------------------------------------------------------
# Rework-1 (r20): authoritative snapshot, single-entry, conditional forwarding
# ---------------------------------------------------------------------------

def test_original_request_property_mutation_cannot_elevate_manual_pin(monkeypatch):
    from zemosaic.core.zegrid.photometric_pair_limits import (
        resolve_pair_ramp_limits,
    )
    env = p7t.env.__wrapped__(monkeypatch)
    _factors_none.__wrapped__(monkeypatch)
    events = []
    cached = _patch_cached(monkeypatch, events=events)
    verified = []
    inputs = _limit_inputs(
        active_scheduler=False, gauge_pairs_plan=None, requested_workers=7,
    )
    req = _request(limit_inputs=inputs, verify_binding=None)
    # Before entry: mutate through the public property (detached copy).
    req.limit_inputs["requested_workers"] = None
    req.limit_inputs["effective_workers"] = 9
    assert req.limit_inputs["requested_workers"] == 7
    assert req.limit_inputs["effective_workers"] == 7

    def verify_binding(**kwargs):
        verified.append(resolve_pair_ramp_limits(**kwargs["limit_inputs"]))
        # Mutation inside the callback must also have no effect.
        kwargs["limit_inputs"]["requested_workers"] = None
        req.limit_inputs["requested_workers"] = None
        return True

    req = zpp._AdaptivePairRequest(
        limit_inputs=inputs,
        verify_binding=verify_binding,
        on_epoch=lambda **k: None,
    )
    ctx = _build_ctx(adaptive=req)
    results = []
    with ctx(600) as facade:
        assert facade is not None
        assert facade.run_ordered(
            p7t._jobs(600), p7t._consume_results(results),
        ) == 600
    assert len(results) == 600
    assert len(verified) == 1
    assert verified[0].eligible is True
    assert verified[0].reason == "manual_pin"
    assert verified[0].user_limit == 7
    assert verified[0].legacy_workers == 7
    assert [e.max_workers for e in env.executor.instances] == [7, 7]
    assert env.executor.active == 0
    assert cached == []


def test_factor_guard_rechecked_even_when_binding_false(monkeypatch):
    factors = {"f0": (1.0, 1.0, 1.0), "f1": (1.0, 1.0, 1.0)}
    monkeypatch.setattr(zz, "_RELATIVE_PHOTOMETRY_FACTORS", factors)
    pair_factors = ppruntime._snapshot_parent_factors(FRAMES)
    cached = _patch_cached(monkeypatch, value="cached")

    def verify_binding(**kwargs):
        zz._RELATIVE_PHOTOMETRY_FACTORS = {
            "f0": (3.0, 1.0, 1.0), "f1": (1.0, 1.0, 1.0),
        }
        return False

    adaptive_seen = []
    monkeypatch.setattr(
        adaptive_mod, "adaptive_pair_context",
        lambda **k: adaptive_seen.append(k),
    )
    ctx = _build_ctx(
        adaptive=_request(verify_binding=verify_binding),
        pair_frames=FRAMES, pair_factors=pair_factors,
    )
    with pytest.raises(RuntimeError, match="factors"):
        with ctx(600):
            pass
    assert cached == []
    assert adaptive_seen == []


def test_nested_and_repeated_admission_refused_single_use(monkeypatch):
    env = p7t.env.__wrapped__(monkeypatch)
    _factors_none.__wrapped__(monkeypatch)
    events = []
    cached = _patch_cached(monkeypatch, events=events)
    req = _request()
    ctx = _build_ctx(adaptive=req)
    results = []
    with ctx(600) as facade:
        assert facade is not None
        with pytest.raises(RuntimeError, match="single-use"):
            with ctx(600):
                pass
        assert facade.run_ordered(
            p7t._jobs(600), p7t._consume_results(results),
        ) == 600
    assert len(results) == 600
    assert cached == []
    assert env.executor.active == 0
    # Repeat after a completed use is also refused.
    with pytest.raises(RuntimeError, match="single-use"):
        with ctx(600):
            pass
    assert cached == []

    # Repeat after an entry failure keeps the lock held and never falls back.
    events2 = []
    cached2 = _patch_cached(monkeypatch, events=events2)
    adaptive_calls = []

    @contextlib.contextmanager
    def raising_adaptive(**kwargs):
        adaptive_calls.append(kwargs)
        raise PairPressureBlocked("pressure")

    monkeypatch.setattr(adaptive_mod, "adaptive_pair_context", raising_adaptive)
    ctx2 = _build_ctx(adaptive=_request())
    with pytest.raises(PairPressureBlocked):
        with ctx2(600):
            pass
    with pytest.raises(RuntimeError, match="single-use"):
        with ctx2(600):
            pass
    assert len(adaptive_calls) == 1
    assert cached2 == []


def test_absent_adaptive_kwargs_not_forwarded(tmp_path, monkeypatch):
    descs = _tiny_descriptors()
    canvas = zg.build_canvas(descs)

    def fake_decode(desc):
        h, w = desc.shape_hw
        return np.ones((h, w, 3), dtype=np.float32)

    monkeypatch.setattr(zz, "_gauge_decode", fake_decode)

    # build_fits -> solve: no _adaptive_pairs key when absent.
    solve_calls = []

    def spy_solve(provider, **kwargs):
        solve_calls.append(kwargs)
        return "plan-sentinel"

    monkeypatch.setattr(zpp, "solve_provider_photometric_plan", spy_solve)
    out = zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode, strategy="global_graph",
        ram_budget_bytes=10 ** 10,
    )
    assert out == "plan-sentinel"
    assert "_adaptive_pairs" not in solve_calls[0]

    # solve -> factory: no _adaptive_pairs key when absent.
    monkeypatch.undo()
    monkeypatch.setattr(zz, "_gauge_decode", fake_decode)
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    reuse_request = zpp.ProjectionReuseRequest(
        root=store, max_bytes=1024 ** 3, reserve_bytes=0,
        legacy_worker_limit=2, on_status=None,
    )
    pair_request = PairPoolRequest(2, 16, lambda: p7t.BASE_LIVE)
    factory_calls = []

    @contextlib.contextmanager
    def dummy_factory(pair_count):
        yield None

    def spy_factory(**kwargs):
        factory_calls.append(kwargs)
        return dummy_factory

    monkeypatch.setattr(zpp, "_make_reuse_pair_pool_context", spy_factory)
    zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode, strategy="global_graph",
        ram_budget_bytes=10 ** 10, cache_bytes=0,
        _pair_request=pair_request,
        _projection_reuse=reuse_request,
    )
    assert factory_calls
    assert all("_adaptive_pairs" not in kwargs for kwargs in factory_calls)
