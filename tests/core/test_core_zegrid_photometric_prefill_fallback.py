"""ZM-550-M3d7j9 — historical disk fallback for the lazy cache on prefill.

Small synthetic temporary FITS fixtures; J2 is substituted by an in-parent
serial projection (no new process), the pair-pool RAM probe is forced to one
byte (serial). Never a fictitious RAM value for a real launch.

Covers the attested disk-only fallback: second-write OSError and insufficient
disk reserve after one stage preserve direct D2 / D2 bis parity, counters,
order, progress ``end(done=0,total=N)`` with ``code=stage_failed direct`` and
cleanup. Negative cases prove no fallback for a J2/decoder/callback OSError
with the same text, factor drift, cleanup failure, shutdown failure, initial
exception identity and zero read/retry.
"""

from __future__ import annotations

import copy
import os
import types
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_runtime as ppruntime
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid import photometric_projection_pool as pool_mod
from zemosaic.core.zegrid import photometric_projection_provider as prov_mod
from zemosaic.core.zegrid import photometric_projection_store as store_mod
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid.photometric_plan import (
    plan_scientific_dict,
    plan_sha256,
    validate_photometric_plan,
)
from zemosaic.core.zegrid.photometric_projection_store import projection_nbytes

_BUDGET = 2 * 1024 ** 3
_BIG = 10 ** 13
_PREFILL_STAGE = "gauge:pass1:prefill"
_DISK_TEXT = "insufficient free disk 0 bytes at /nonexistent for prefill"
_ON_FACTORS_TEMPLATE = (
    (1.11, 0.87, 1.23),
    (0.93, 1.17, 0.81),
    (1.29, 0.91, 1.07),
    (0.84, 1.09, 1.31),
)

_ORIG_READ_CROP = zpp.FitsWcsPhotometricProvider.read_crop


@pytest.fixture(autouse=True)
def _relative_photometry_restored():
    saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    zz._arm_relative_photometry_factors(None)
    try:
        yield
    finally:
        zz._RELATIVE_PHOTOMETRY_FACTORS = saved


class _armed:
    def __init__(self, factors):
        self.factors = factors
        self.saved = None

    def __enter__(self):
        self.saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
        zz._arm_relative_photometry_factors(self.factors)
        return self

    def __exit__(self, exc_type, exc, tb):
        zz._RELATIVE_PHOTOMETRY_FACTORS = self.saved
        return False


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


def _reuse_request(tmp_path, *, on_status=None, prefill=True,
                   max_bytes=1024 ** 3, reserve_bytes=0):
    store = tmp_path / "store"
    store.mkdir(parents=True, exist_ok=True)
    return zpp.ProjectionReuseRequest(
        root=store,
        max_bytes=max_bytes,
        reserve_bytes=reserve_bytes,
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


def _install_serial_j2(monkeypatch, *, order=None, error_at=None, error=None,
                       on_stage=None, pool_stop_failed=False):
    """Substitute ONLY J2 by a real in-parent serial projection."""
    calls = []

    def serial_build(*, frames, bboxes, relative_factors, canvas, store,
                     slots):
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
                try:
                    refs[index] = store.stage(index, bbox, rgb, valid)
                except BaseException as exc:
                    if pool_stop_failed:
                        pool_mod._record_pool_stop_state(exc, store, False)
                    raise
        finally:
            zz._RELATIVE_PHOTOMETRY_FACTORS = saved
        return tuple(refs)

    monkeypatch.setattr(ppd, "build_projection_batch", serial_build)
    return calls


def _install_second_write_failure(monkeypatch):
    original_stage = store_mod.ProjectionStore.stage
    write_count = {"n": 0}
    raised = []

    def failing_stage(self, index, bbox, rgb, valid):
        write_count["n"] += 1
        if write_count["n"] == 2:
            exc = OSError(_DISK_TEXT)
            raised.append(exc)
            raise exc
        return original_stage(self, index, bbox, rgb, valid)

    monkeypatch.setattr(store_mod.ProjectionStore, "stage", failing_stage)
    return write_count, raised


def _install_reserve_failure(monkeypatch, *, descs, canvas, reserve=1234):
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    nbytes = [projection_nbytes(b) for b in provider.bboxes]
    required = sum(nbytes)
    values = [required + reserve, nbytes[0] + reserve, nbytes[1] + reserve - 1]
    used = []

    def disk_usage(path):
        value = values[len(used)]
        used.append(value)
        return SimpleNamespace(free=value)

    monkeypatch.setattr(
        prov_mod, "shutil", SimpleNamespace(disk_usage=disk_usage)
    )
    return used


def _observer_collector(events):
    def observer(*args):
        events.append(args)

    return observer


def _prefill_events(events):
    return [ev for ev in events if ev[1] == _PREFILL_STAGE]


def _prefill_kwargs():
    return dict(
        serial_peak_bytes=1_000_000,
        ram_budget_bytes=_BIG,
        live_available_bytes_fn=lambda: _BIG,
        cpu_slots=4,
        requested_workers=2,
        legacy_worker_limit=4,
    )


# ---------------------------------------------------------------------------
# 1. Positive fallback parity: second write and reserve after one stage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", ["global_graph", "hybrid_two_pass"])
@pytest.mark.parametrize("failure", ["second_write", "reserve"])
def test_prefill_disk_fallback_parity_reporting_and_cleanup(
    tmp_path, monkeypatch, strategy, failure,
):
    descs = _make_tan_rgb_frames(tmp_path / f"fits-{strategy}-{failure}")
    canvas = zg.build_canvas(descs)
    n = len(descs)
    frame_ids = [d.frame_id.logical_path for d in descs]
    factors = dict(zip(frame_ids, _ON_FACTORS_TEMPLATE))

    with _armed(factors):
        direct = _build_plan(descs, canvas, strategy)
        validate_photometric_plan(direct)
        direct_sha = plan_sha256(direct)
        direct_dict = plan_scientific_dict(direct)
        n_edges = int(
            direct.provenance["solver_diagnostics"]["n_used_edges"]
        )
        assert n_edges >= 2

        calls = _install_serial_j2(monkeypatch)
        reuse_kwargs = {}
        if failure == "second_write":
            write_count, raised = _install_second_write_failure(monkeypatch)
            assert raised == []
        else:
            used = _install_reserve_failure(
                monkeypatch, descs=descs, canvas=canvas,
            )
            reuse_kwargs = {"reserve_bytes": 1234}
        read_calls = _spy_parent_reads(monkeypatch)
        instances = _capture_reuse(monkeypatch)
        store_dirs = _capture_store_dirs(monkeypatch)

        progress_events = []
        progress = _observer_collector(progress_events)
        statuses = []
        probe = _SequenceProbe([_BIG, _BIG, 1])
        plan = _build_plan(
            descs, canvas, strategy,
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=statuses.append, prefill=True,
                **reuse_kwargs,
            ),
            pass1_progress=progress,
        )

    validate_photometric_plan(plan)
    # Exact direct parity, no double normalization despite ON factors.
    assert plan_sha256(plan) == direct_sha
    assert plan_scientific_dict(plan) == direct_dict

    if failure == "second_write":
        assert write_count["n"] == 2
        assert len(raised) == 1
    else:
        assert len(used) == 3  # enter, stage 0 ok, stage 1 refused

    # One J2 attempt, no retry; pair pool probe serial (one byte).
    assert calls == [n]
    assert probe.calls == 3

    # Statuses: safe unique stage_failed code everywhere, no false success.
    assert [s["phase"] for s in statuses] == [
        "prefill", "pair_selection", "after_solve"]
    prefill_status, pair_status, after_status = statuses
    assert prefill_status == {
        "phase": "prefill",
        "cache_ready": False,
        "fallback_reason": "stage_failed",
        "prefill_workers": 0,
        "prefill_reason": "stage_failed",
        "direct_reads": 0,
        "cache_hits": 0,
        "staged_bytes": 0,
        "required_bytes": prefill_status["required_bytes"],
    }
    assert prefill_status["required_bytes"] > 0
    assert pair_status["fallback_reason"] == "stage_failed"
    assert pair_status["cache_ready"] is False
    assert pair_status["direct_reads"] == n
    assert pair_status["cache_hits"] == 0
    assert pair_status["staged_bytes"] == 0
    assert after_status["fallback_reason"] == "stage_failed"
    assert after_status["cache_ready"] is False
    assert after_status["direct_reads"] == 2 * n + 2 * n_edges
    assert after_status["cache_hits"] == 0
    assert after_status["staged_bytes"] == 0
    for status in statuses:
        assert not any("path" in key for key in status)

    # Progress: start, partial progress only, single truthful end 0/N.
    prefill = _prefill_events(progress_events)
    assert prefill[0][0] == "start"
    assert prefill[0][2] == 0 and prefill[0][3] == n
    assert not [
        ev for ev in prefill if ev[0] == "progress" and ev[2] >= n
    ]
    ends = [ev for ev in prefill if ev[0] == "end"]
    assert len(ends) == 1
    assert ends[0][2] == 0 and ends[0][3] == n
    assert "code=stage_failed direct" in ends[0][4]
    assert "reason=stage_failed" in ends[0][4]
    assert "workers=" not in ends[0][4]
    assert str(tmp_path) not in ends[0][4]
    assert prefill[-1][0] == "end"

    # Same closed/invalidated reuse: direct reads only, no cache hit, cleanup.
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is True
    assert reuse.is_closed is True
    assert reuse.is_active is False
    assert all(ref is None for ref in reuse.refs)
    assert reuse.staged_bytes == 0
    assert reuse.fallback_reason.startswith("prefill failed")
    assert reuse.fallback_reason != _DISK_TEXT
    assert store_dirs and not os.path.exists(store_dirs[-1])


# ---------------------------------------------------------------------------
# 2. J5 isolated call keeps exact exception identity and retains no exception
# ---------------------------------------------------------------------------

def test_try_prefill_disk_error_identity_no_exception_retained(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    _install_serial_j2(monkeypatch)
    write_count, raised = _install_second_write_failure(monkeypatch)
    with prov_mod.ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as reuse:
        with pytest.raises(OSError) as excinfo:
            reuse.try_prefill(**_prefill_kwargs())
        assert excinfo.value is raised[0]
        assert write_count["n"] == 2
        assert reuse.prefill_disk_failed is True
        assert reuse.is_closed is True
        assert all(ref is None for ref in reuse.refs)
        for value in vars(reuse).values():
            assert not isinstance(value, BaseException)
            assert not isinstance(value, types.TracebackType)


# ---------------------------------------------------------------------------
# 3. Negative: OSError from J2 / decoder / callbacks with the same text
# ---------------------------------------------------------------------------

def test_fallback_absent_for_j2_oserror_same_text(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    error = OSError(_DISK_TEXT)
    calls = _install_serial_j2(
        monkeypatch, error_at=0, error=error,
    )
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)
    statuses = []
    probe = _SequenceProbe([_BIG, _BIG, 1])
    with pytest.raises(OSError) as excinfo:
        _build_plan(
            descs, canvas, "global_graph",
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=statuses.append, prefill=True,
            ),
        )
    assert excinfo.value is error
    assert calls == [len(descs)]
    assert read_calls == []
    assert statuses == []
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is False
    assert reuse.is_closed is True
    assert all(ref is None for ref in reuse.refs)
    assert reuse.fallback_reason.startswith("prefill failed")
    assert store_dirs and not os.path.exists(store_dirs[-1])


def test_fallback_absent_for_decoder_oserror_same_text(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    error = OSError(_DISK_TEXT)

    def boom_decode(decode_fn, frame):
        raise error

    calls = _install_serial_j2(monkeypatch)
    monkeypatch.setattr(zpp.zph, "_decode_to_chw", boom_decode)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    statuses = []
    probe = _SequenceProbe([_BIG, _BIG, 1])
    with pytest.raises(OSError) as excinfo:
        _build_plan(
            descs, canvas, "global_graph",
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=statuses.append, prefill=True,
            ),
        )
    assert excinfo.value is error
    assert calls == [len(descs)]
    assert read_calls == []
    assert statuses == []
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is False
    assert reuse.is_closed is True
    assert all(ref is None for ref in reuse.refs)


def test_fallback_absent_for_on_staged_callback_oserror_same_text(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits", n=2)
    canvas = zg.build_canvas(descs)
    provider = zpp.FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    error = OSError(_DISK_TEXT)

    def fake_try_build(**kwargs):
        store = kwargs["store"]
        bbox = tuple(int(v) for v in kwargs["bboxes"][0])
        h, w = bbox[1] - bbox[0], bbox[3] - bbox[2]
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        valid = np.ones((h, w), dtype=bool)
        store.stage(0, bbox, rgb, valid)
        return SimpleNamespace(pool_workers=2, reason="admitted"), (None, None)

    monkeypatch.setattr(ppd, "try_build_projection_batch", fake_try_build)

    def bad_on_staged(written, index):
        raise error

    with prov_mod.ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0,
    ) as reuse:
        with pytest.raises(OSError) as excinfo:
            reuse.try_prefill(
                **_prefill_kwargs(), on_staged=bad_on_staged,
            )
        assert reuse.prefill_disk_failed is False
        assert reuse.is_closed is True
        assert all(ref is None for ref in reuse.refs)
        assert reuse.staged_bytes == 0
    assert excinfo.value is error


def test_fallback_absent_for_on_status_callback_oserror_same_text(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    error = OSError(_DISK_TEXT)
    calls = _install_serial_j2(monkeypatch)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    statuses = []

    def on_status(status):
        statuses.append(status["phase"])
        if status["phase"] == "prefill":
            raise error

    probe = _SequenceProbe([_BIG, _BIG, 1])
    with pytest.raises(OSError) as excinfo:
        _build_plan(
            descs, canvas, "global_graph",
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=on_status, prefill=True,
            ),
        )
    assert excinfo.value is error
    assert calls == [len(descs)]
    assert read_calls == []
    assert statuses == ["prefill"]
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is False
    assert reuse.is_closed is True
    assert reuse.fallback_reason is None


# ---------------------------------------------------------------------------
# 4. Negative: factor drift from the fallback status / end callback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drift_at", ["status", "progress_end"])
def test_disk_fallback_factor_drift_caught_before_any_read(
    tmp_path, monkeypatch, drift_at,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    frame_ids = [d.frame_id.logical_path for d in descs]
    on_factors = dict(zip(frame_ids, _ON_FACTORS_TEMPLATE))
    calls = _install_serial_j2(monkeypatch)
    _install_second_write_failure(monkeypatch)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    statuses = []
    progress_events = []

    def on_status(status):
        statuses.append(status["phase"])
        if drift_at == "status" and status["phase"] == "prefill":
            zz._arm_relative_photometry_factors(on_factors)

    def observer(*args):
        progress_events.append(args)
        if (drift_at == "progress_end" and args[0] == "end"
                and args[1] == _PREFILL_STAGE):
            zz._arm_relative_photometry_factors(on_factors)

    probe = _SequenceProbe([_BIG, _BIG, 1])
    with _armed(None):
        with pytest.raises(RuntimeError, match="factors changed"):
            _build_plan(
                descs, canvas, "global_graph",
                pair_request=ppruntime.PairPoolRequest(2, 2, probe),
                projection_reuse=_reuse_request(
                    tmp_path, on_status=on_status, prefill=True,
                ),
                pass1_progress=observer,
            )
    assert calls == [len(descs)]
    assert read_calls == []
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is True
    assert reuse.is_closed is True
    assert statuses == ["prefill"]
    if drift_at == "progress_end":
        ends = [
            ev for ev in progress_events
            if ev[0] == "end" and ev[1] == _PREFILL_STAGE
        ]
        assert len(ends) == 1
        assert ends[0][2] == 0 and ends[0][3] == len(descs)


# ---------------------------------------------------------------------------
# 5. Negative: cleanup failure prevents prefill_disk_failed and fallback
# ---------------------------------------------------------------------------

def test_disk_fallback_absent_when_cleanup_fails(tmp_path, monkeypatch):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    calls = _install_serial_j2(monkeypatch)
    write_count, raised = _install_second_write_failure(monkeypatch)

    def failing_close(self):
        raise PermissionError("cleanup boom")

    monkeypatch.setattr(store_mod.ProjectionStore, "close", failing_close)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    statuses = []
    probe = _SequenceProbe([_BIG, _BIG, 1])
    with pytest.raises(OSError) as excinfo:
        _build_plan(
            descs, canvas, "global_graph",
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=statuses.append, prefill=True,
            ),
        )
    assert excinfo.value is raised[0]
    assert write_count["n"] == 2
    assert calls == [len(descs)]
    assert read_calls == []
    assert statuses == []
    notes = getattr(excinfo.value, "__notes__", [])
    assert any("secondary error" in note for note in notes)
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is False
    assert reuse.is_closed is False
    assert all(ref is None for ref in reuse.refs)


# ---------------------------------------------------------------------------
# 6. Negative: shutdown failure simulated at J2 level forbids fallback
# ---------------------------------------------------------------------------

def test_disk_fallback_absent_when_j2_pool_stop_unconfirmed(
    tmp_path, monkeypatch,
):
    descs = _make_tan_rgb_frames(tmp_path / "fits")
    canvas = zg.build_canvas(descs)
    calls = _install_serial_j2(monkeypatch, pool_stop_failed=True)
    write_count, raised = _install_second_write_failure(monkeypatch)
    read_calls = _spy_parent_reads(monkeypatch)
    instances = _capture_reuse(monkeypatch)
    store_dirs = _capture_store_dirs(monkeypatch)
    statuses = []
    probe = _SequenceProbe([_BIG, _BIG, 1])
    with pytest.raises(OSError) as excinfo:
        _build_plan(
            descs, canvas, "global_graph",
            pair_request=ppruntime.PairPoolRequest(2, 2, probe),
            projection_reuse=_reuse_request(
                tmp_path, on_status=statuses.append, prefill=True,
            ),
        )
    assert excinfo.value is raised[0]
    assert write_count["n"] == 2
    assert calls == [len(descs)]
    assert read_calls == []
    assert statuses == []
    reuse = instances[-1]
    assert reuse.prefill_disk_failed is False
    assert reuse.is_closed is True
    assert all(ref is None for ref in reuse.refs)
    assert store_dirs and not os.path.exists(store_dirs[-1])


def test_j2_build_projection_batch_marks_shutdown_failure_primary(monkeypatch):
    canvas = zg.GlobalCanvas(
        canvas_id="j9-pool-test",
        wcs_header="",
        width=16,
        height=16,
        resolution_deg=0.001,
    )
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("j9.fits"),
        source_path="/tmp/j9.fits",
        shape_hw=(8, 8),
        wcs_header="",
        header_sha256="",
        instrument="",
    )
    # Real RawArray slot required by prepare_projection_initargs.
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    slots = (ctx.RawArray("B", 4096),)

    class _Store:
        def stage(self, index, bbox, rgb, valid):  # pragma: no cover
            raise AssertionError("stage must not be reached")

    primary = OSError(_DISK_TEXT)
    shutdown_calls = []

    class _FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, job):
            fut = Future()
            fut.set_exception(primary)
            return fut

        def shutdown(self, wait=False, cancel_futures=False):
            shutdown_calls.append((wait, cancel_futures))
            raise RuntimeError("shutdown boom")

    monkeypatch.setattr(pool_mod, "ProcessPoolExecutor", _FakeExecutor)
    store = _Store()
    with pytest.raises(OSError) as excinfo:
        pool_mod.build_projection_batch(
            frames=(frame,),
            bboxes=((0, 8, 0, 8),),
            relative_factors=(None,),
            canvas=canvas,
            store=store,
            slots=slots,
        )
    assert excinfo.value is primary
    assert shutdown_calls == [(True, True)]
    assert getattr(primary, "_zemosaic_projection_pool_stopped") is False


def test_j2_pool_stop_marking_impossible_uses_store_witness(monkeypatch):
    canvas = zg.GlobalCanvas(
        canvas_id="j9-pool-test2",
        wcs_header="",
        width=16,
        height=16,
        resolution_deg=0.001,
    )
    frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("j9.fits"),
        source_path="/tmp/j9.fits",
        shape_hw=(8, 8),
        wcs_header="",
        header_sha256="",
        instrument="",
    )
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    slots = (ctx.RawArray("B", 4096),)

    class _NoMarkError(OSError):
        def __setattr__(self, name, value):
            raise AttributeError("marking impossible")

    primary = _NoMarkError("primaire")

    class _Store:
        def stage(self, index, bbox, rgb, valid):  # pragma: no cover
            raise AssertionError("stage must not be reached")

    class _FakeExecutor:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, job):
            fut = Future()
            fut.set_exception(primary)
            return fut

        def shutdown(self, wait=False, cancel_futures=False):
            raise RuntimeError("shutdown boom")

    monkeypatch.setattr(pool_mod, "ProcessPoolExecutor", _FakeExecutor)
    store = _Store()
    with pytest.raises(OSError) as excinfo:
        pool_mod.build_projection_batch(
            frames=(frame,),
            bboxes=((0, 8, 0, 8),),
            relative_factors=(None,),
            canvas=canvas,
            store=store,
            slots=slots,
        )
    assert excinfo.value is primary
    assert getattr(store, "_zemosaic_projection_pool_stopped") is False
