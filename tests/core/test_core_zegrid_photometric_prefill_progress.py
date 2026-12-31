"""ZM-550-M3d7j8 — Pass-1 progress observation of the opt-in prefill phase.

Covers the parent-side ``on_staged`` hook and the ``gauge:pass1:prefill``
stage without activating any runtime path:

* parent-only notifications strictly after validation and real store insertion
  (monotone written count, variable completion index order);
* simulated clock at the Pass1Progress level, standard cadence (no force), no
  N/N progress before lot validation, single final ``end``;
* exact D2 / D2 bis plan SHA parity with and without the observer;
* disk refusal and lazy serial decisions reporting ``end(done=0,total=N)``
  with precise codes, never a false success;
* error after a partial stage emits no successful end, preserves the original
  error and cleans up;
* factor drift from the ``end`` callback is caught before any read;
* no new events or J5 keyword without activation/observer.

Small synthetic temporary FITS fixtures; J2 is substituted by an in-parent
serial projection (no new process); the RAM probe forces the pair pool serial
with one byte. No real worker launch, benchmark or retry.
"""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid import photometric_projection_provider as prov_mod
from zemosaic.core.zegrid import photometric_projection_store as store_mod
from zemosaic.core.zegrid import photometric_progress as prog_mod
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_plan import (
    plan_scientific_dict,
    plan_sha256,
    validate_photometric_plan,
)

_BUDGET = 2 * 1024 ** 3
_BIG = 10 ** 13
_PREFILL_STAGE = "gauge:pass1:prefill"

_ORIG_READ_CROP = zpp.FitsWcsPhotometricProvider.read_crop


@pytest.fixture(autouse=True)
def _relative_photometry_restored():
    yield
    assert zz._RELATIVE_PHOTOMETRY_FACTORS is None, (
        "relative photometry globals were not restored")


class _FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class _SequenceProbe:
    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        index = min(self.calls, len(self.values) - 1)
        self.calls += 1
        return self.values[index]


def _make_tan_rgb_frames(folder, n=4, h=24, w=28, seed=20261231):
    folder.mkdir(parents=True, exist_ok=True)
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.004, 30.0 - (i % 2) * 0.002]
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
            data=chw, header=wcs.to_header(relax=True),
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


def _reuse_request(tmp_path, *, on_status=None, prefill=False, max_bytes=1024 ** 3):
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    return zpp.ProjectionReuseRequest(
        root=store,
        max_bytes=max_bytes,
        reserve_bytes=0,
        legacy_worker_limit=2,
        on_status=on_status,
        prefill=prefill,
    )


def _build_plan(descs, canvas, strategy, *, pair_request=None,
                projection_reuse=None, pass1_progress=None):
    return zpp.build_fits_photometric_plan(
        descs, canvas, zz._gauge_decode,
        strategy=strategy,
        ram_budget_bytes=_BUDGET,
        cache_bytes=0,
        pass1_progress=pass1_progress,
        _pair_request=pair_request,
        _projection_reuse=projection_reuse,
    )


def _install_fake_clock(monkeypatch):
    """Inject a simulated clock into the module under test's Pass1Progress.

    Solver modules keep their own imported Pass1Progress class, so only the
    prefill observer uses the simulated clock.
    """
    clock = _FakeClock()
    real = prog_mod.Pass1Progress

    def factory(observer=None, **kwargs):
        kwargs.setdefault("clock", clock)
        kwargs.setdefault("interval_s", 5.0)
        return real(observer, **kwargs)

    monkeypatch.setattr(zpp, "Pass1Progress", factory)
    return clock


def _install_serial_j2(monkeypatch, *, order=None, error_at=None, error=None,
                       on_stage=None):
    """Substitute ONLY the J2 batch computation by an in-parent serial build.

    Uses the real production provider/decoder and real parent store proxy so
    J5/J4/J3 admission, staging and refs verification stay real. No process is
    spawned. ``on_stage(step, index)`` lets a test drive a simulated clock.
    """
    calls = []

    def serial_build(*, frames, bboxes, relative_factors, canvas, store, slots):
        calls.append(len(frames))
        saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
        n = len(frames)
        seq = list(range(n)) if order is None else list(order)
        refs = [None] * n
        try:
            for step, index in enumerate(seq):
                if error_at is not None and step == error_at:
                    raise error
                if on_stage is not None:
                    on_stage(step, index)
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
        finally:
            zz._RELATIVE_PHOTOMETRY_FACTORS = saved
        return tuple(refs)

    monkeypatch.setattr(ppd, "build_projection_batch", serial_build)
    return calls


def _spy_parent_reads(monkeypatch):
    calls = []

    def spy(self, index, bbox):
        calls.append((int(index), tuple(int(v) for v in bbox)))
        return _ORIG_READ_CROP(self, index, bbox)

    monkeypatch.setattr(
        zpp.FitsWcsPhotometricProvider, "read_crop", spy,
    )
    return calls


def _capture_reuse(monkeypatch):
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
    store_dirs = []
    orig_init = store_mod.ProjectionStore.__init__

    def recording_init(self, root, *, max_bytes):
        orig_init(self, root, max_bytes=max_bytes)
        store_dirs.append(self._temp.name)

    monkeypatch.setattr(
        store_mod.ProjectionStore, "__init__", recording_init,
    )
    return store_dirs


def _prefill_events(events):
    return [ev for ev in events if ev[1] == _PREFILL_STAGE]


def _observer_collector(events, order_log=None):
    def observer(*args):
        events.append(args)
        if order_log is not None:
            order_log.append(
                ("progress", args[0], args[1], args[2])
            )

    return observer


# ---------------------------------------------------------------------------
# 1. Parent-only on_staged after real insertion (try_prefill unit level)
# ---------------------------------------------------------------------------

def _fake_j4_stage(monkeypatch, *, stage_order=None, error_after=None):
    """Minimal simulated J4 staging through the real store proxy (parent)."""
    from types import SimpleNamespace

    error_after_error = RuntimeError("fake j4 boom")

    def fake(**kwargs):
        store = kwargs["store"]
        n = len(kwargs["frames"])
        order = list(range(n)) if stage_order is None else list(stage_order)
        refs = [None] * n
        for step, index in enumerate(order):
            if error_after is not None and step == error_after:
                raise error_after_error
            bbox = tuple(int(v) for v in kwargs["bboxes"][index])
            y0, y1, x0, x1 = bbox
            h, w = y1 - y0, x1 - x0
            rgb = np.full((h, w, 3), float(index + 1), dtype=np.float32)
            valid = np.ones((h, w), dtype=bool)
            refs[index] = store.stage(index, bbox, rgb, valid)
        return SimpleNamespace(pool_workers=2, reason="admitted"), tuple(refs)

    # Patch the local import target used inside try_prefill.
    monkeypatch.setattr(ppd, "try_build_projection_batch", fake)
    return fake


def _try_prefill_kwargs():
    return dict(
        serial_peak_bytes=1_000_000,
        ram_budget_bytes=_BIG,
        live_available_bytes_fn=lambda: _BIG,
        cpu_slots=4,
        requested_workers=2,
        legacy_worker_limit=4,
    )


def test_try_prefill_on_staged_after_real_insertion_and_order(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=16, w=16)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    from zemosaic.core.zegrid.photometric_projection_store import (
        projection_nbytes,
    )

    required = sum(projection_nbytes(b) for b in provider.bboxes)
    _fake_j4_stage(monkeypatch, stage_order=[1, 0])
    seen = []
    with prov_mod.ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as reuse:
        expected_bytes = sum(
            projection_nbytes(provider.bboxes[i]) for i in (1,)
        )

        def on_staged(written, index):
            # Notification fires only after the ref is really in the store
            # and in the proxy's staged map.
            seen.append((written, index, reuse._store.staged_bytes))
            assert written == len(seen)

        decision = reuse.try_prefill(
            **_try_prefill_kwargs(), on_staged=on_staged,
        )
        assert decision.pool_workers == 2
        assert [s[:2] for s in seen] == [(1, 1), (2, 0)]
        assert seen[0][2] == expected_bytes
        assert seen[1][2] == required
        assert all(ref is not None for ref in reuse.refs)


def test_try_prefill_on_staged_not_called_for_failed_stage_and_error_unchanged(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=16, w=16)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    from zemosaic.core.zegrid.photometric_projection_store import (
        projection_nbytes,
    )

    required = sum(projection_nbytes(b) for b in provider.bboxes)
    _fake_j4_stage(monkeypatch, stage_order=[0, 1], error_after=1)
    seen = []
    with prov_mod.ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="fake j4 boom") as excinfo:
            reuse.try_prefill(
                **_try_prefill_kwargs(),
                on_staged=lambda written, index: seen.append((written, index)),
            )
        assert str(excinfo.value) == "fake j4 boom"
        # Only the really staged first ref was notified; never the failed one.
        assert seen == [(1, 0)]
        assert all(ref is None for ref in reuse.refs)
        assert reuse.fallback_reason.startswith("prefill failed")
        assert reuse.is_closed is True
        assert not os.path.isdir(store._dir)


def test_try_prefill_rejects_non_callable_on_staged_without_consuming(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2, h=16, w=16)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    from zemosaic.core.zegrid.photometric_projection_store import (
        projection_nbytes,
    )

    required = sum(projection_nbytes(b) for b in provider.bboxes)
    _fake_j4_stage(monkeypatch, stage_order=[1, 0])
    with prov_mod.ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as reuse:
        with pytest.raises(TypeError, match="on_staged"):
            reuse.try_prefill(**_try_prefill_kwargs(), on_staged=123)
        # Refused before the single attempt was consumed; valid call still runs.
        decision = reuse.try_prefill(**_try_prefill_kwargs())
        assert decision.pool_workers == 2
        assert all(ref is not None for ref in reuse.refs)


# ---------------------------------------------------------------------------
# 2. Success: simulated clock cadence, reverse order, no N/N progress, SHA
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
def test_prefill_progress_success_order_cadence_and_sha_parity(
    tmp_path, monkeypatch, strategy,
):
    descs = _make_tan_rgb_frames(tmp_path / f"fits-{strategy}")
    canvas = zg.build_canvas(descs)
    n = len(descs)

    direct = _build_plan(descs, canvas, strategy)
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)
    direct_dict = plan_scientific_dict(direct)

    clock = _install_fake_clock(monkeypatch)
    order = list(reversed(range(n)))
    step_times = {0: 1.0, 1: 2.0, 2: 10.0, 3: 11.0}

    def on_stage(step, index):
        clock.t = step_times[step]

    calls = _install_serial_j2(monkeypatch, order=order, on_stage=on_stage)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)

    events = []
    order_log = []
    observer = _observer_collector(events, order_log)

    statuses = []

    def on_status(status):
        statuses.append(status["phase"])
        order_log.append(("status", status["phase"]))

    probe = _SequenceProbe([_BIG, _BIG, 1])
    plan = _build_plan(
        descs, canvas, strategy,
        pair_request=ppruntime.PairPoolRequest(2, 2, probe),
        projection_reuse=_reuse_request(
            tmp_path, on_status=on_status, prefill=True,
        ),
        pass1_progress=observer,
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha
    assert plan_scientific_dict(plan) == direct_dict

    # Zero parent reads: everything served from the validated prefilled cache.
    assert read_calls == []
    assert calls == [n]
    assert statuses == ["prefill", "pair_selection", "after_solve"]

    prefill = _prefill_events(events)
    assert prefill[0][0] == "start"
    assert prefill[0][2] == 0 and prefill[0][3] == n
    progress = [ev for ev in prefill if ev[0] == "progress"]
    ends = [ev for ev in prefill if ev[0] == "end"]

    # Standard cadence at simulated clock: first emitted, next suppressed
    # inside the 5 s window, third emitted after the window; last retained.
    assert [ev[2] for ev in progress] == [1, 3]
    assert all(ev[2] < n for ev in progress)  # no N/N before validation
    # Monotone written count despite reversed index completion order.
    assert [ev[2] for ev in progress] == sorted(ev[2] for ev in progress)
    assert "item=3" in progress[0][4] and "item=1" in progress[1][4]
    for ev in progress:
        assert str(tmp_path) not in ev[4]

    # Exactly one final end, only after the lot was verified, with workers.
    assert len(ends) == 1
    end = ends[0]
    assert end[2] == n and end[3] == n
    assert "workers=2" in end[4]
    assert str(tmp_path) not in end[4]

    # Order: start before on_status prefill, on_status before end, and the
    # whole prefill stage before the frames stage.
    start_pos = order_log.index(("progress", "start", _PREFILL_STAGE, 0))
    end_pos = [
        i for i, item in enumerate(order_log)
        if item[:3] == ("progress", "end", _PREFILL_STAGE)
    ]
    assert len(end_pos) == 1
    end_pos = end_pos[0]
    status_pos = order_log.index(("status", "prefill"))
    assert start_pos < status_pos < end_pos
    event_stages = [ev[1] for ev in events]
    first_frames = event_stages.index("gauge:pass1:frames")
    last_prefill = max(i for i, ev in enumerate(events) if ev[1] == _PREFILL_STAGE)
    assert last_prefill < first_frames

    reuse = instances[-1]
    assert all(ref is not None for ref in reuse.refs)
    assert reuse.is_closed is True
    assert store_dirs and not os.path.exists(store_dirs[-1])


# ---------------------------------------------------------------------------
# 3. Disk refusal and lazy serial decisions: end(done=0,total=N), no success
# ---------------------------------------------------------------------------

def test_prefill_progress_disk_refused_direct_no_false_success(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    direct = _build_plan(descs, canvas, "global_graph")
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)

    _install_serial_j2(monkeypatch)
    events = []
    observer = _observer_collector(events)
    statuses = []
    probe = _SequenceProbe([1])
    plan = _build_plan(
        descs, canvas, "global_graph",
        pair_request=ppruntime.PairPoolRequest(2, 2, probe),
        projection_reuse=_reuse_request(
            tmp_path, on_status=statuses.append, prefill=True,
            max_bytes=1,
        ),
        pass1_progress=observer,
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    prefill = _prefill_events(events)
    assert prefill[0][0] == "start" and prefill[0][3] == n
    assert not [ev for ev in prefill if ev[0] == "progress"]
    ends = [ev for ev in prefill if ev[0] == "end"]
    assert len(ends) == 1
    assert ends[0][2] == 0 and ends[0][3] == n
    assert "disk_refused direct" in ends[0][4]
    assert "reason=disk_refused" in ends[0][4]
    assert prefill[-1][0] == "end"
    assert str(tmp_path) not in ends[0][4]

    phases = [ev["phase"] for ev in statuses]
    assert phases == ["prefill", "pair_selection", "after_solve"]
    assert statuses[0]["prefill_reason"] == "disk_refused"
    assert statuses[0]["prefill_workers"] == 0


def test_prefill_progress_lazy_serial_reason_no_false_success(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    direct = _build_plan(descs, canvas, "global_graph")
    validate_photometric_plan(direct)
    direct_sha = plan_sha256(direct)

    _install_serial_j2(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    events = []
    observer = _observer_collector(events)
    statuses = []
    probe = _SequenceProbe([1])  # J3 refuses: serial (live_budget)
    plan = _build_plan(
        descs, canvas, "global_graph",
        pair_request=ppruntime.PairPoolRequest(2, 2, probe),
        projection_reuse=_reuse_request(
            tmp_path, on_status=statuses.append, prefill=True,
        ),
        pass1_progress=observer,
    )
    validate_photometric_plan(plan)
    assert plan_sha256(plan) == direct_sha

    prefill = _prefill_events(events)
    assert prefill[0][0] == "start" and prefill[0][3] == n
    assert not [ev for ev in prefill if ev[0] == "progress"]
    ends = [ev for ev in prefill if ev[0] == "end"]
    assert len(ends) == 1
    assert ends[0][2] == 0 and ends[0][3] == n
    assert "lazy" in ends[0][4]
    assert "reason=live_budget" in ends[0][4]
    assert prefill[-1][0] == "end"
    assert str(tmp_path) not in ends[0][4]

    phases = [ev["phase"] for ev in statuses]
    assert phases == ["prefill", "pair_selection", "after_solve"]
    assert statuses[0]["prefill_reason"] == "live_budget"
    assert statuses[0]["prefill_workers"] == 0

    reuse = instances[-1]
    assert reuse.direct_reads == n
    assert reuse.cache_hits > 0
    assert reuse.fallback_reason is None


# ---------------------------------------------------------------------------
# 4. Error after partial stage: no successful end, original error, cleanup
# ---------------------------------------------------------------------------

def test_prefill_progress_partial_stage_error_no_success_end_and_cleanup(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    error = RuntimeError("J2_PROGRESS_BOOM")

    calls = _install_serial_j2(
        monkeypatch, order=[2, 0, 1, 3], error_at=2, error=error,
    )
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)

    events = []
    observer = _observer_collector(events)
    statuses = []
    probe = _SequenceProbe([_BIG, _BIG, _BIG])
    with pytest.raises(RuntimeError, match="J2_PROGRESS_BOOM") as excinfo:
        _build_plan(
            descs, canvas, "global_graph",
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=statuses.append, prefill=True,
            ),
            pass1_progress=observer,
        )

    # Original error preserved; single J2 attempt, no retry, no read.
    assert excinfo.value is error
    assert calls == [n]
    assert read_calls == []
    assert statuses == []

    prefill = _prefill_events(events)
    assert prefill[0][0] == "start"
    # No successful end and no N/N progress before the lot was verified.
    assert not [ev for ev in prefill if ev[0] == "end"]
    assert not [
        ev for ev in prefill if ev[0] == "progress" and ev[2] >= n
    ]

    reuse = instances[-1]
    assert all(ref is None for ref in reuse.refs)
    assert reuse.staged_bytes == 0
    assert reuse.fallback_reason is not None
    assert reuse.fallback_reason.startswith("prefill failed")
    assert "J2_PROGRESS_BOOM" in reuse.fallback_reason
    assert reuse.is_closed is True
    assert store_dirs and not os.path.exists(store_dirs[-1])


# ---------------------------------------------------------------------------
# 5. Factor drift from the end callback is caught after end before any read
# ---------------------------------------------------------------------------

def test_prefill_progress_factor_drift_in_end_callback_caught(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = {
        fid: (1.11, 0.87, 1.23) for fid in frame_ids
    }

    _install_serial_j2(monkeypatch)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)

    events = []

    def observer(*args):
        events.append(args)
        if args[0] == "end" and args[1] == _PREFILL_STAGE:
            # Drift armed from inside the end callback itself.
            zz._arm_relative_photometry_factors(on_factors)

    saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    zz._arm_relative_photometry_factors(None)
    try:
        probe = _SequenceProbe([_BIG, _BIG, 1])
        with pytest.raises(RuntimeError, match="factors changed"):
            _build_plan(
                descs, canvas, "global_graph",
                pair_request=ppruntime.PairPoolRequest(2, 2, probe),
                projection_reuse=_reuse_request(
                    tmp_path, on_status=None, prefill=True,
                ),
                pass1_progress=observer,
            )
    finally:
        zz._RELATIVE_PHOTOMETRY_FACTORS = saved

    # The end event itself was emitted (lot verified), then the final guard
    # caught the drift before any read and before any solver stage.
    ends = [ev for ev in events if ev[0] == "end" and ev[1] == _PREFILL_STAGE]
    assert len(ends) == 1 and ends[0][2] == n and ends[0][3] == n
    assert read_calls == []
    assert not [
        ev for ev in events if ev[1] == "gauge:pass1:frames"
    ]
    reuse = instances[-1]
    assert reuse.is_closed is True
    assert reuse.fallback_reason is None
    assert store_dirs and not os.path.exists(store_dirs[-1])


# ---------------------------------------------------------------------------
# 6. Absence without activation / without observer, no extra J5 keyword
# ---------------------------------------------------------------------------

def test_prefill_progress_absent_when_prefill_disabled(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)

    events = []
    observer = _observer_collector(events)
    statuses = []
    _install_serial_j2(monkeypatch)
    probe = _SequenceProbe([1])
    plan = _build_plan(
        descs, canvas, "global_graph",
        pair_request=ppruntime.PairPoolRequest(2, 2, probe),
        projection_reuse=_reuse_request(
            tmp_path, on_status=statuses.append, prefill=False,
        ),
        pass1_progress=observer,
    )
    validate_photometric_plan(plan)
    assert _prefill_events(events) == []
    stages = {ev[1] for ev in events}
    assert _PREFILL_STAGE not in stages
    assert [s["phase"] for s in statuses] == ["pair_selection", "after_solve"]
    for status in statuses:
        assert "prefill_workers" not in status
        assert "prefill_reason" not in status


def test_prefill_progress_observer_absent_passes_no_on_staged_kw(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)

    recorded_kwargs = []
    orig_try = prov_mod.ProjectionReuseProvider.try_prefill

    def spy_try(self, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        return orig_try(self, **kwargs)

    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "try_prefill", spy_try,
    )
    _install_serial_j2(monkeypatch)
    probe = _SequenceProbe([_BIG, _BIG, 1])
    plan = _build_plan(
        descs, canvas, "global_graph",
        pair_request=ppruntime.PairPoolRequest(2, 2, probe),
        projection_reuse=_reuse_request(
            tmp_path, on_status=None, prefill=True,
        ),
        pass1_progress=None,
    )
    validate_photometric_plan(plan)
    assert len(recorded_kwargs) == 1
    assert "on_staged" not in recorded_kwargs[0]


def test_prefill_progress_observer_callable_passes_on_staged_kw(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)

    recorded_kwargs = []
    orig_try = prov_mod.ProjectionReuseProvider.try_prefill

    def spy_try(self, **kwargs):
        recorded_kwargs.append(dict(kwargs))
        return orig_try(self, **kwargs)

    monkeypatch.setattr(
        prov_mod.ProjectionReuseProvider, "try_prefill", spy_try,
    )
    _install_serial_j2(monkeypatch)
    probe = _SequenceProbe([_BIG, _BIG, 1])
    events = []
    plan = _build_plan(
        descs, canvas, "global_graph",
        pair_request=ppruntime.PairPoolRequest(2, 2, probe),
        projection_reuse=_reuse_request(
            tmp_path, on_status=None, prefill=True,
        ),
        pass1_progress=_observer_collector(events),
    )
    validate_photometric_plan(plan)
    assert len(recorded_kwargs) == 1
    assert callable(recorded_kwargs[0]["on_staged"])
    assert _prefill_events(events)
