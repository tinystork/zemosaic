"""ZM-550-M3d7k — private opt-in prefill wiring for the FITS plan builder.

Only the private ``ProjectionReuseRequest.prefill`` flag and the
``solve_provider_photometric_plan`` prefill seam are exercised. The flag is
inactive by default; when enabled it runs exactly one explicit J5
``try_prefill`` (J3 admission + J4 dispatch + J2 projection batch) inside the
reuse context, before the stream exists, before any read and before any pair
pool.

Deterministic tests substitute ONLY the J2 batch computation by a real serial
in-parent projection (same frames, bboxes, canvas, relative factors and real
production decoder/provider + real store staging): J5/J4/J3 (live probes,
disk admission and reserve, decision) are never bypassed. One witness drives
the full real stack with two spawned workers and a live psutil RAM budget
capped at 2 GiB. No production driver, solver, legacy, budget or config change.
"""

from __future__ import annotations

import contextlib
import copy
import multiprocessing as mp
import os
import time

import numpy as np
import psutil
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid import photometric_projection_provider as prov_mod
from zemosaic.core.zegrid import photometric_projection_store as store_mod
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_plan import (
    load_photometric_plan,
    plan_scientific_dict,
    plan_sha256,
    save_photometric_plan,
    validate_photometric_plan,
)

_SEED = 20261231
_SPAWN_MIN_AVAILABLE = int(1.25 * 1024 ** 3)
_BUDGET_CAP = 2 * 1024 ** 3
_ON_FACTORS_TEMPLATE = (
    (1.11, 0.87, 1.23),
    (0.93, 1.17, 0.81),
    (1.29, 0.91, 1.07),
    (0.84, 1.09, 1.31),
)

# Original unbound read_crop, captured before any test-level spy patches the
# class. The serial J2 substitute projects through it directly so the spy sees
# only reads issued by the plan builder itself.
_ORIG_READ_CROP = zpp.FitsWcsPhotometricProvider.read_crop


# ---------------------------------------------------------------------------
# Global-state hygiene and small helpers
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
        zz._RELATIVE_PHOTOMETRY_FACTORS = saved


class LiveProbe:
    """Deterministic zero-arg probe returning a scripted sequence of values."""

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        index = min(self.calls, len(self.values) - 1)
        self.calls += 1
        value = self.values[index]
        if isinstance(value, BaseException):
            raise value
        return value


class LiveCappedProbe:
    """Real live RAM probe: re-read psutil at EVERY call, capped at 2 GiB.

    No scripted or fictitious value is used for a real launch: each call
    returns ``min(psutil.virtual_memory().available, _BUDGET_CAP)`` and the
    observed values are recorded.
    """

    def __init__(self):
        self.values = []

    def __call__(self):
        value = min(int(psutil.virtual_memory().available), _BUDGET_CAP)
        self.values.append(value)
        return value


def _require_spawn_resources():
    available = int(psutil.virtual_memory().available)
    if available < _SPAWN_MIN_AVAILABLE:
        pytest.skip(
            f"RAM: MemAvailable {available} bytes < {_SPAWN_MIN_AVAILABLE} "
            "bytes; refusing real 2-worker prefill spawn witness "
            "(insufficient live RAM, not retried)"
        )
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = os.cpu_count() or 1
    if affinity < 2:
        pytest.skip(
            f"CPU affinity {affinity} < 2; refusing real 2-worker prefill "
            "spawn witness (insufficient CPU slots, not a RAM skip)"
        )


def _child_pids():
    return {int(child.pid) for child in mp.active_children()}


def _wait_children_gone(child_pids, preexisting, timeout=15.0):
    deadline = time.monotonic() + timeout
    while any(psutil.pid_exists(int(pid)) for pid in child_pids):
        if time.monotonic() > deadline:
            raise AssertionError(
                f"child worker pid(s) still alive: {sorted(child_pids)}"
            )
        time.sleep(0.05)
    while True:
        new_children = _child_pids() - preexisting
        if not new_children:
            break
        if time.monotonic() > deadline:
            raise AssertionError(
                f"new child process(es) survived: {sorted(new_children)}"
            )
        time.sleep(0.05)


def _make_tan_rgb_frames(folder, n=4, h=64, w=80, seed=_SEED):
    """Write real temporary TAN RGB FITS files + descriptors."""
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
        path = folder / f"pf{i}.fits"
        fits.PrimaryHDU(
            data=chw,
            header=wcs.to_header(relax=True),
        ).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"pf{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=wcs.to_header(relax=True).tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def _reuse_request(tmp_path, max_bytes=1024 ** 3, reserve_bytes=0,
                   legacy_worker_limit=2, on_status=None, prefill=None):
    """ProjectionReuseRequest over an existing scratch store root."""
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        root=store, max_bytes=max_bytes, reserve_bytes=reserve_bytes,
        legacy_worker_limit=legacy_worker_limit, on_status=on_status,
    )
    if prefill is not None:
        kwargs["prefill"] = prefill
    else:
        kwargs["prefill"] = False
    return zpp.ProjectionReuseRequest(**kwargs)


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


def _spy_parent_reads(monkeypatch):
    """Record every read_crop issued through the production provider class."""
    calls = []

    def spy(self, index, bbox):
        calls.append((int(index), tuple(int(v) for v in bbox)))
        return _ORIG_READ_CROP(self, index, bbox)

    monkeypatch.setattr(
        zpp.FitsWcsPhotometricProvider, "read_crop", spy,
    )
    return calls


def _install_serial_j2(monkeypatch, calls, *, error_at=None, error=None,
                       drift_factors=None):
    """Substitute ONLY the J2 batch computation by a real serial projection.

    The J4 dispatch calls ``ppd.build_projection_batch``. Here every frame is
    projected serially in-parent through the real production provider/decoder
    (same frozen frames, bboxes, canvas, per-frame relative factor armed one
    frame at a time, exactly like the real worker job) and staged into the
    real parent store handed over by J4 (which keeps enforcing the disk
    reserve). J5/J4/J3 are untouched: probes, admission, slots and decisions
    all still run through the production code.
    """
    def serial_build(*, frames, bboxes, relative_factors, canvas, store, slots):
        calls.append(len(frames))
        saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
        refs = [None] * len(frames)
        try:
            for index in range(len(frames)):
                if error_at is not None and index == error_at:
                    raise error
                frame = frames[index]
                bbox = tuple(int(v) for v in bboxes[index])
                factor = relative_factors[index]
                frame_id = str(frame.frame_id.logical_path)
                zz._arm_relative_photometry_factors(
                    None if factor is None else {frame_id: factor}
                )
                provider = zpp.FitsWcsPhotometricProvider(
                    [frame], canvas, zz._gauge_decode,
                )
                rgb, valid = _ORIG_READ_CROP(provider, 0, bbox)
                refs[index] = store.stage(index, bbox, rgb, valid)
            if drift_factors is not None:
                zz._arm_relative_photometry_factors(drift_factors)
                saved = drift_factors
        finally:
            zz._RELATIVE_PHOTOMETRY_FACTORS = saved
        return tuple(refs)

    monkeypatch.setattr(ppd, "build_projection_batch", serial_build)
    return serial_build


def _capture_reuse(monkeypatch):
    """Collect every ProjectionReuseProvider instance on context exit."""
    instances = []
    orig_exit = prov_mod.ProjectionReuseProvider.__exit__

    def recording_exit(self, exc_type, exc, tb):
        result = orig_exit(self, exc_type, exc, tb)
        instances.append(self)
        return result

    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "__exit__", recording_exit,
    )
    return instances


def _capture_store_dirs(monkeypatch):
    """Collect the temp directory of every ProjectionStore created."""
    store_dirs = []
    orig_init = store_mod.ProjectionStore.__init__

    def recording_init(self, root, *, max_bytes):
        orig_init(self, root, max_bytes=max_bytes)
        store_dirs.append(self._temp.name)

    monkeypatch.setattr(
        store_mod.ProjectionStore, "__init__", recording_init,
    )
    return store_dirs


# ---------------------------------------------------------------------------
# 1. ProjectionReuseRequest: strict bool prefill, last field, False default
# ---------------------------------------------------------------------------

def test_projection_reuse_request_prefill_strict_bool_and_default(tmp_path):
    kwargs = dict(root=tmp_path, max_bytes=1024, reserve_bytes=0,
                  legacy_worker_limit=2)
    default = zpp.ProjectionReuseRequest(**kwargs)
    assert default.prefill is False
    assert default.on_status is None

    # Last field, positional compatibility preserved.
    positional = zpp.ProjectionReuseRequest(
        tmp_path, 1024, 0, 2, None, True,
    )
    assert positional.prefill is True
    assert positional.on_status is None
    assert zpp.ProjectionReuseRequest(
        tmp_path, 1024, 0, 2, None, False,
    ).prefill is False

    # Strict bool: any other value (including ints, np.bool_ and None) refused.
    for bad in (1, 0, "true", "", None, np.bool_(True), np.bool_(False),
                1.0, [True]):
        bad_kwargs = dict(kwargs, prefill=bad)
        with pytest.raises(ValueError, match="prefill"):
            zpp.ProjectionReuseRequest(**bad_kwargs)

    # Frozen like the other fields.
    with pytest.raises(Exception):
        default.prefill = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. Prefill disabled (default): no probe, no event, unchanged path
# ---------------------------------------------------------------------------

def test_prefill_disabled_no_probe_no_event_parity(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))

    # Baseline: reuse without any prefill flag.
    base_events = []
    base_plan = _build_plan(
        descs, canvas, "global_graph", budget,
        pair_request=ppruntime.PairPoolRequest(2, 2, LiveProbe([1])),
        projection_reuse=_reuse_request(
            tmp_path, on_status=base_events.append,
        ),
    )
    validate_photometric_plan(base_plan)
    base_sha = plan_sha256(base_plan)
    assert [e["phase"] for e in base_events] == [
        "pair_selection", "after_solve"]

    calls = []
    _install_serial_j2(monkeypatch, calls)
    probe = LiveProbe([1])
    events = []
    decisions = []
    plan = _build_plan(
        descs, canvas, "global_graph", budget,
        pair_request=ppruntime.PairPoolRequest(
            2, 2, probe, on_decision=decisions.append,
        ),
        projection_reuse=_reuse_request(
            tmp_path, on_status=events.append, prefill=False,
        ),
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == base_sha
    # No prefill: J2 batch never called up-front, single pair-pool probe,
    # no prefill status event, unchanged event set.
    assert calls == []
    assert probe.calls == 1
    assert len(decisions) == 1
    assert [e["phase"] for e in events] == ["pair_selection", "after_solve"]
    for event in events:
        assert "prefill_workers" not in event
        assert "prefill_reason" not in event


# ---------------------------------------------------------------------------
# 3. Prefill enabled: exact plan parity, complete refs, zero parent reads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
@pytest.mark.parametrize("state", ["off", "on"])
def test_prefill_enabled_parity_zero_parent_reads(
    tmp_path, monkeypatch, strategy, state,
):
    _require_spawn_resources()
    descs = _make_tan_rgb_frames(tmp_path / f"fits-{strategy}-{state}")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = dict(zip(frame_ids, _ON_FACTORS_TEMPLATE))
    factors = None if state == "off" else on_factors
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))

    calls = []
    _install_serial_j2(monkeypatch, calls)
    read_calls = _spy_parent_reads(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)
    instances = _capture_reuse(monkeypatch)

    events = []
    decisions = []
    order = []

    def on_status(status):
        events.append(status)
        order.append(("status", status["phase"]))

    def on_decision(decision):
        decisions.append(decision)
        order.append(("decision", decision.reason))

    probe = LiveCappedProbe()
    request = ppruntime.PairPoolRequest(
        2, 2, probe, on_decision=on_decision,
    )
    with _armed(factors):
        direct = _build_plan(descs, canvas, strategy, budget)
        validate_photometric_plan(direct)
        direct_sha = plan_sha256(direct)
        direct_dict = plan_scientific_dict(direct)
        n_edges = int(direct.provenance["solver_diagnostics"]["n_used_edges"])
        assert n_edges >= 2
        read_calls.clear()

        plan = _build_plan(
            descs, canvas, strategy, budget, pair_request=request,
            projection_reuse=_reuse_request(
                tmp_path, on_status=on_status, prefill=True,
            ),
        )
    validate_photometric_plan(plan)

    # Four real live probes only: two from the J4 prefill admission and two
    # from the real pair pool admission (single pool, no cohabitation).
    assert len(probe.values) == 4
    assert all(
        isinstance(value, int) and 0 < value <= _BUDGET_CAP
        for value in probe.values
    )

    # Exact scientific parity (plan SHA and full references).
    assert plan_sha256(plan) == direct_sha
    assert plan_scientific_dict(plan) == direct_dict

    # No parent read after prefill: every plane served from the prefetched
    # staged projections (including Step A and all pairs).
    assert read_calls == []
    assert len(calls) == 1  # exactly one J2 prefill batch, no retry

    # Prefill ran once, before the pair pool decision and before any read.
    assert order == [
        ("status", "prefill"),
        ("status", "pair_selection"),
        ("decision", "admitted"),
        ("status", "after_solve"),
    ]
    assert [e["phase"] for e in events] == [
        "prefill", "pair_selection", "after_solve"]
    prefill_event = events[0]
    assert prefill_event["prefill_workers"] == 2
    assert prefill_event["prefill_reason"] == "admitted"
    assert prefill_event["cache_ready"] is True
    assert prefill_event["fallback_reason"] is None
    assert prefill_event["direct_reads"] == 0
    assert prefill_event["cache_hits"] == 0
    assert prefill_event["staged_bytes"] == prefill_event["required_bytes"] > 0
    for event in events:
        assert not any("path" in key for key in event)

    after = events[-1]
    assert after["direct_reads"] == 0
    assert after["cache_hits"] >= n
    assert after["staged_bytes"] == after["required_bytes"] > 0

    # Complete refs published without re-application, pool closed, store gone.
    reuse = instances[-1]
    assert all(ref is not None for ref in reuse.refs)
    assert reuse.is_closed is True
    assert store_dirs and not os.path.exists(store_dirs[-1])

    # Serialization round trip: saved plan digests match.
    p_direct = tmp_path / f"plan-{strategy}-{state}-direct.json"
    p_prefill = tmp_path / f"plan-{strategy}-{state}-prefill.json"
    save_photometric_plan(p_direct, direct)
    save_photometric_plan(p_prefill, plan)
    assert plan_sha256(load_photometric_plan(p_direct)) == direct_sha
    assert plan_sha256(load_photometric_plan(p_prefill)) == direct_sha


# ---------------------------------------------------------------------------
# 4. Initial disk admission refused: direct fallback, no J2, no prefill probe
# ---------------------------------------------------------------------------

def test_prefill_initial_disk_refusal_no_j2_no_probe(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))
    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)
    n = len(descs)
    n_edges = int(direct.provenance["solver_diagnostics"]["n_used_edges"])

    calls = []
    _install_serial_j2(monkeypatch, calls)
    probe = LiveProbe([1])
    events = []
    decisions = []
    plan = _build_plan(
        descs, canvas, "global_graph", budget,
        pair_request=ppruntime.PairPoolRequest(
            2, 2, probe, on_decision=decisions.append,
        ),
        projection_reuse=_reuse_request(
            tmp_path, max_bytes=1, on_status=events.append, prefill=True,
        ),
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    # Disk refused: J2 never launched, no prefill probe (the single probe is
    # the pair-pool decision probe at Step C).
    assert calls == []
    assert probe.calls == 1
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"

    assert [e["phase"] for e in events] == [
        "prefill", "pair_selection", "after_solve"]
    prefill_event = events[0]
    assert prefill_event["prefill_workers"] == 0
    assert prefill_event["prefill_reason"] == "disk_refused"
    assert prefill_event["cache_ready"] is False
    assert prefill_event["fallback_reason"] == "admission_refused"
    assert prefill_event["direct_reads"] == 0
    assert prefill_event["staged_bytes"] == 0
    assert "path" not in prefill_event

    after = events[-1]
    assert after["direct_reads"] == 2 * n + 2 * n_edges
    assert after["cache_hits"] == 0


# ---------------------------------------------------------------------------
# 5. Serial J3 decision: lazy read path unchanged, nothing staged up-front
# ---------------------------------------------------------------------------

def test_prefill_serial_decision_stays_lazy(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))
    direct = _build_plan(descs, canvas, "global_graph", budget)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)
    n_edges = int(direct.provenance["solver_diagnostics"]["n_used_edges"])

    calls = []
    _install_serial_j2(monkeypatch, calls)
    probe = LiveProbe([1])  # J3 refuses admission: serial (live_budget)
    events = []
    decisions = []
    plan = _build_plan(
        descs, canvas, "global_graph", budget,
        pair_request=ppruntime.PairPoolRequest(
            2, 2, probe, on_decision=decisions.append,
        ),
        projection_reuse=_reuse_request(
            tmp_path, on_status=events.append, prefill=True,
        ),
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    # Serial prefill decision: no J2 call, no staged ref, lazy path intact.
    assert calls == []
    assert len(decisions) == 1
    assert decisions[0].pool_workers == 0
    assert decisions[0].reason == "live_budget"

    assert [e["phase"] for e in events] == [
        "prefill", "pair_selection", "after_solve"]
    prefill_event = events[0]
    assert prefill_event["prefill_workers"] == 0
    assert prefill_event["prefill_reason"] == "live_budget"
    assert prefill_event["cache_ready"] is True
    assert prefill_event["fallback_reason"] is None
    assert prefill_event["direct_reads"] == 0
    assert prefill_event["staged_bytes"] == 0
    assert "path" not in prefill_event

    # Lazy staging occurred during the solve: one direct read per frame, then
    # all cached reads including pairs.
    assert events[1]["phase"] == "pair_selection"
    assert events[1]["direct_reads"] == n
    after = events[2]
    assert after["direct_reads"] == n
    assert after["cache_hits"] == 2 * n_edges + n
    assert after["staged_bytes"] == after["required_bytes"] > 0


# ---------------------------------------------------------------------------
# 6. J5 error: propagated unchanged, no retry, cache abandoned and cleaned
# ---------------------------------------------------------------------------

def test_prefill_j2_error_propagates_no_retry_cleanup(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))
    n = len(descs)

    calls = []
    _install_serial_j2(
        monkeypatch, calls, error_at=1, error=OSError("J2_BOOM"),
    )
    read_calls = _spy_parent_reads(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)
    instances = _capture_reuse(monkeypatch)

    probe = LiveProbe([10 ** 13])
    events = []
    request = ppruntime.PairPoolRequest(2, 2, probe)
    with _armed(None):
        with pytest.raises(OSError, match="J2_BOOM"):
            _build_plan(
                descs, canvas, "global_graph", budget,
                pair_request=request,
                projection_reuse=_reuse_request(
                    tmp_path, on_status=events.append, prefill=True,
                ),
            )

    # Exactly one J2 attempt: no retry on error, error not swallowed.
    assert calls == [n]
    # J3 probed twice (admitted path) before J2; nothing else afterwards.
    assert probe.calls == 2
    # No plan read happened, no prefill status event (the attempt failed).
    assert read_calls == []
    assert events == []

    # Cache abandoned with an explicit reason and torn down (store temp gone).
    reuse = instances[-1]
    assert reuse.is_closed is True
    assert reuse.fallback_reason is not None
    assert reuse.fallback_reason.startswith("prefill failed")
    assert "J2_BOOM" in reuse.fallback_reason
    assert all(ref is None for ref in reuse.refs)
    assert reuse.staged_bytes == 0
    assert store_dirs and not os.path.exists(store_dirs[-1])


# ---------------------------------------------------------------------------
# 7. Factor drift from the prefill callback: refused before any read
# ---------------------------------------------------------------------------

def test_prefill_callback_factor_drift_before_any_read(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = dict(zip(frame_ids, _ON_FACTORS_TEMPLATE))

    calls = []
    _install_serial_j2(monkeypatch, calls)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)

    statuses = []
    probe = LiveProbe([10 ** 13])

    def on_status(status):
        statuses.append(status["phase"])
        if status["phase"] == "prefill":
            # Drift: arm ON factors from inside the prefill callback.
            zz._arm_relative_photometry_factors(on_factors)

    request = ppruntime.PairPoolRequest(2, 2, probe)
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            _build_plan(
                descs, canvas, "global_graph", budget,
                pair_request=request,
                projection_reuse=_reuse_request(
                    tmp_path, on_status=on_status, prefill=True,
                ),
            )

    # The prefill event was emitted once, then the drift was caught before
    # any read and before the pair pool; no J5 retry.
    assert statuses == ["prefill"]
    assert calls and len(calls) == 1
    assert probe.calls == 2  # only the two J3 prefill probes
    assert read_calls == []
    reuse = instances[-1]
    assert reuse.is_closed is True
    assert reuse.fallback_reason is None  # J5 itself succeeded


# ---------------------------------------------------------------------------
# 8. Factor drift after the prefill step without any callback is still caught
# ---------------------------------------------------------------------------

def test_prefill_factor_drift_without_callback_guard(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    budget = min(_BUDGET_CAP, int(psutil.virtual_memory().available))
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = dict(zip(frame_ids, _ON_FACTORS_TEMPLATE))

    calls = []
    _install_serial_j2(monkeypatch, calls)
    read_calls = _spy_parent_reads(monkeypatch)

    orig_prefill = prov_mod.ProjectionReuseProvider.try_prefill

    def prefill_then_drift(self, **kwargs):
        decision = orig_prefill(self, **kwargs)  # real J5/J4/J3/J2
        # Drift happening after J5's own post-J4 factor guard returned.
        zz._arm_relative_photometry_factors(on_factors)
        return decision

    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "try_prefill",
        prefill_then_drift,
    )

    request = ppruntime.PairPoolRequest(2, 2, LiveProbe([10 ** 13]))
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            _build_plan(
                descs, canvas, "global_graph", budget,
                pair_request=request,
                projection_reuse=_reuse_request(
                    tmp_path, on_status=None, prefill=True,
                ),
            )

    assert len(calls) == 1
    assert read_calls == []


# ---------------------------------------------------------------------------
# 9. Real J5 + J4 + J2 spawn witness: two workers, live RAM capped at 2 GiB
# ---------------------------------------------------------------------------

def test_prefill_real_spawn_two_workers_witness(tmp_path, monkeypatch):
    _require_spawn_resources()
    descs = _make_tan_rgb_frames(tmp_path / "fits", h=32, w=36)
    canvas = zg.build_canvas(descs)
    n = len(descs)
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = dict(zip(frame_ids, _ON_FACTORS_TEMPLATE))

    def live_capped():
        return min(int(psutil.virtual_memory().available), _BUDGET_CAP)

    from zemosaic.core.zegrid import photometric_projection_pool as j2_pool

    real_executor = j2_pool.ProcessPoolExecutor
    executor_kwargs_seen = []

    def recording_executor(*args, **kwargs):
        executor_kwargs_seen.append(dict(kwargs))
        return real_executor(*args, **kwargs)

    monkeypatch.setattr(j2_pool, "ProcessPoolExecutor", recording_executor)

    budget = min(int(psutil.virtual_memory().available), _BUDGET_CAP)
    store_dirs = _capture_store_dirs(monkeypatch)
    instances = _capture_reuse(monkeypatch)

    preexisting = _child_pids()
    events = []
    decisions = []
    request = ppruntime.PairPoolRequest(
        2, 2, live_capped, on_decision=decisions.append,
    )
    with _armed(on_factors):
        direct = _build_plan(descs, canvas, "global_graph", budget)
        validate_photometric_plan(direct)
        direct_sha = plan_sha256(direct)
        n_edges = int(direct.provenance["solver_diagnostics"]["n_used_edges"])
        assert n_edges >= 2

        plan = _build_plan(
            descs, canvas, "global_graph", budget, pair_request=request,
            projection_reuse=_reuse_request(
                tmp_path, on_status=events.append, prefill=True,
            ),
        )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    # Prefill admitted with the real two-worker J2 spawn.
    assert [e["phase"] for e in events] == [
        "prefill", "pair_selection", "after_solve"]
    prefill_event = events[0]
    if prefill_event["prefill_workers"] != 2:
        reason = prefill_event["prefill_reason"]
        if reason in ("plan_budget", "live_budget"):
            pytest.skip(
                "RAM: J3 refused the 2-worker prefill admission "
                f"(reason={reason}); no retry and no fake admission"
            )
        if reason == "disk_refused":
            pytest.skip(
                "disk: initial projection admission refused (no RAM cause); "
                "no retry"
            )
        pytest.fail(
            "unexpected non-resource prefill decision: "
            f"reason={reason!r} workers={prefill_event['prefill_workers']!r}"
        )
    assert prefill_event["prefill_reason"] == "admitted"
    assert prefill_event["prefill_workers"] == 2
    # The J2 prefill batch really spawned a 2-worker spawn executor.
    assert executor_kwargs_seen, "no ProcessPoolExecutor was created"
    assert executor_kwargs_seen[0]["max_workers"] == 2
    assert (
        executor_kwargs_seen[0]["mp_context"].get_start_method() == "spawn"
    )
    assert prefill_event["direct_reads"] == 0
    assert prefill_event["cache_ready"] is True
    assert prefill_event["staged_bytes"] == prefill_event["required_bytes"] > 0
    assert "path" not in prefill_event

    # All reads served from the prefetched planes: zero parent reads.
    after = events[-1]
    assert after["direct_reads"] == 0
    assert after["cache_hits"] >= n

    reuse = instances[-1]
    assert all(ref is not None for ref in reuse.refs)
    assert reuse.is_closed is True
    assert store_dirs and not os.path.exists(store_dirs[-1])

    # At most two live children, all reaped, none surviving.
    assert len(decisions) == 1
    assert decisions[0].reason == "admitted"
    assert 1 <= decisions[0].pool_workers <= 2
    assert _child_pids() == preexisting
