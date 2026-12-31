"""ZM-550-M3d7j5 — explicit, inactive J5 prefill tests for ProjectionReuseProvider.

Uses synthetic temporary FITS descriptors, a real ProjectionStore and a
simulated J4 dispatch (no real worker processes). Covers: explicit prefill
through the synchronous store proxy, reverse-order staging, bitwise full and
offset reads, OFF/ON factors and factor drift, custom provider/decoder refusal,
initial disk refusal without J4, serial J4 staying lazy, one-byte-near disk
reserve on the second stage and second-write failure, mismatched refs, partial
store never published, cleanup/retry-close, single-use and no-read-before rules.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import os
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid import photometric_projection_provider as ppp
from zemosaic.core.zegrid.photometric_provider import FitsWcsPhotometricProvider
from zemosaic.core.zegrid.photometric_projection_provider import (
    ProjectionReuseProvider,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    ProjectionStore,
    projection_nbytes,
)

HUGE = 10 ** 15


@pytest.fixture(autouse=True)
def _isolate_factors():
    saved = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    zz._arm_relative_photometry_factors(None)
    try:
        yield
    finally:
        zz._RELATIVE_PHOTOMETRY_FACTORS = saved


def _make_fits_frames(tmp_path, n=2, h=12, w=12):
    """Small deterministic TAN FITS fixtures (shifted RA, constant CD)."""
    descs = []
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [10.0 + i * 0.02, 30.0]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        wcs.array_shape = (h, w)
        hdr = wcs.to_header(relax=True)
        rng = np.random.default_rng(7000 + i)
        data = (1000.0 + 10.0 * rng.standard_normal((h, w))).astype(np.float32)
        path = tmp_path / f"prefill_fits_{i}.fits"
        fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
        descs.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(f"prefill_fits_{i}.fits"),
            source_path=str(path),
            shape_hw=(h, w),
            wcs_header=hdr.tostring(),
            header_sha256="",
            instrument="",
        ))
    return descs


def _setup(tmp_path, n=2):
    descs = _make_fits_frames(tmp_path, n=n)
    canvas = zg.build_canvas(descs)
    provider = FitsWcsPhotometricProvider(descs, canvas, zz._gauge_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    return descs, canvas, provider, required


def _synthetic_data(index, bbox):
    """Deterministic plane with special bit patterns (NaN payload, -0.0)."""
    y0, y1, x0, x1 = (int(v) for v in bbox)
    h, w = y1 - y0, x1 - x0
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    base = np.float32(10.0 * (index + 1) + 0.25)
    rgb = np.empty((h, w, 3), dtype=np.float32)
    rgb[..., 0] = base + y * np.float32(0.5) + x * np.float32(0.125)
    rgb[..., 1] = -base + y * np.float32(0.0625) - x * np.float32(0.25)
    rgb[..., 2] = base * np.float32(2.0) + (y + x) * np.float32(0.03125)
    payload = np.array([0x7FC0BEEF], dtype=np.uint32).view(np.float32)[0]
    rgb[0, 0, 0] = payload
    rgb[0, 0, 1] = np.float32(-0.0)
    valid = ((np.indices((h, w)).sum(axis=0) + index) % 3) != 0
    return rgb, valid.astype(bool)


def _prefill_kwargs():
    live = lambda: HUGE  # noqa: E731
    return {
        "serial_peak_bytes": 1_000_000,
        "ram_budget_bytes": HUGE,
        "live_available_bytes_fn": live,
        "cpu_slots": 4,
        "requested_workers": 2,
        "legacy_worker_limit": 4,
    }


def _install_fake_j4(
    monkeypatch,
    *,
    workers=2,
    stage_order=None,
    stage_limit=None,
    error=None,
    mutate_after=None,
    refs_fn=None,
    on_call=None,
    data_fn=_synthetic_data,
):
    """Install a simulated J4 dispatch staging through the real store proxy."""
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        if on_call is not None:
            on_call(kwargs)
        store = kwargs["store"]
        n = len(kwargs["frames"])
        order = list(range(n)) if stage_order is None else list(stage_order)
        if stage_limit is not None:
            order = order[:stage_limit]
        refs = [None] * n
        for index in order:
            bbox = tuple(int(v) for v in kwargs["bboxes"][index])
            rgb, valid = data_fn(index, bbox)
            refs[index] = store.stage(index, bbox, rgb, valid)
        if mutate_after is not None:
            mutate_after(kwargs)
        if error is not None:
            raise error
        if workers == 0:
            return SimpleNamespace(pool_workers=0, reason="worker_limit"), None
        if refs_fn is not None:
            refs = refs_fn(refs, kwargs)
        return SimpleNamespace(pool_workers=workers, reason="admitted"), (
            None if refs is None else tuple(refs)
        )

    monkeypatch.setattr(ppd, "try_build_projection_batch", fake)
    return calls


def _assert_invalidated(reuse, store, required, expected_exc=None):
    assert all(ref is None for ref in reuse.refs)
    assert reuse.staged_bytes == 0
    assert reuse.fallback_reason is not None
    assert reuse.fallback_reason.startswith("prefill failed")
    assert reuse.is_closed is True
    assert not os.path.isdir(store._dir)
    if expected_exc is not None:
        assert str(expected_exc) in reuse.fallback_reason


# ---------------------------------------------------------------------------
# Success, reverse-order staging, bitwise reads, no retained arrays
# ---------------------------------------------------------------------------


def test_prefill_success_reverse_order_bitwise_reads_and_no_arrays(
    tmp_path, monkeypatch
):
    descs, canvas, provider, required = _setup(tmp_path, n=2)
    holders = []

    def data_fn(index, bbox):
        rgb, valid = _synthetic_data(index, bbox)
        holders.append((weakref.ref(rgb), weakref.ref(valid)))
        return rgb, valid

    calls = _install_fake_j4(
        monkeypatch, workers=2, stage_order=[1, 0], data_fn=data_fn
    )
    kwargs = _prefill_kwargs()
    store_capture = {}
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store_capture["store"] = reuse._store
        decision = reuse.try_prefill(**kwargs)
        assert decision.pool_workers == 2
        assert len(calls) == 1
        call = calls[0]
        assert call["frames"] == tuple(provider._frames)
        assert call["bboxes"] == tuple(provider.bboxes)
        assert call["canvas"] is canvas
        assert call["relative_factors"] == (None, None)
        assert call["live_available_bytes_fn"] is kwargs["live_available_bytes_fn"]
        assert call["serial_peak_bytes"] == kwargs["serial_peak_bytes"]
        assert call["ram_budget_bytes"] == kwargs["ram_budget_bytes"]
        assert call["cpu_slots"] == kwargs["cpu_slots"]
        assert call["requested_workers"] == kwargs["requested_workers"]
        assert call["legacy_worker_limit"] == kwargs["legacy_worker_limit"]

        assert len(reuse.refs) == 2
        for index, ref in enumerate(reuse.refs):
            assert isinstance(ref, ProjectionRef)
            assert ref.index == index
            assert ref.bbox == tuple(int(v) for v in provider.bboxes[index])
            assert ref.nbytes == projection_nbytes(provider.bboxes[index])
        assert reuse.staged_bytes == required
        assert reuse._store.staged_bytes == required
        assert reuse.direct_reads == 0
        assert reuse.cache_hits == 0
        assert reuse.is_active is True
        assert reuse.fallback_reason is None

        # Full and offset crops are served from the staged planes, bit-identical.
        for index, full in enumerate(provider.bboxes):
            expected_rgb, expected_valid = _synthetic_data(index, full)
            data, valid = reuse.read_crop(index, full)
            assert np.array_equal(data.view(np.uint32), expected_rgb.view(np.uint32))
            assert np.array_equal(valid, expected_valid)
            y0, y1, x0, x1 = (int(v) for v in full)
            if y1 - y0 > 2 and x1 - x0 > 2:
                offset = (y0 + 1, y1 - 1, x0 + 1, x1 - 1)
                data2, valid2 = reuse.read_crop(index, offset)
                assert np.array_equal(
                    data2.view(np.uint32),
                    expected_rgb[1:-1, 1:-1].view(np.uint32),
                )
                assert np.array_equal(valid2, expected_valid[1:-1, 1:-1])
        assert reuse.direct_reads == 0
        assert reuse.cache_hits >= 2

    # No image array retained anywhere after prefill: submitted arrays are gone.
    gc.collect()
    assert holders
    for rgb_ref, valid_ref in holders:
        assert rgb_ref() is None
        assert valid_ref() is None
    assert store_capture["store"]._closed is True


# ---------------------------------------------------------------------------
# Factors OFF / ON and mutation
# ---------------------------------------------------------------------------


def test_prefill_factors_off_passes_none_and_leaves_global_off(
    tmp_path, monkeypatch
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    calls = _install_fake_j4(monkeypatch, workers=2)
    assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        reuse.try_prefill(**_prefill_kwargs())
        assert calls[0]["relative_factors"] == (None, None)
        assert zz._RELATIVE_PHOTOMETRY_FACTORS is None
        assert all(isinstance(ref, ProjectionRef) for ref in reuse.refs)


def test_prefill_factors_on_converted_per_frame_id_without_rearm(
    tmp_path, monkeypatch
):
    descs, _canvas, provider, required = _setup(tmp_path, n=2)
    armed = {
        desc.frame_id.logical_path: [1.25 + i, 2.5 + i, 3.75 + i]
        for i, desc in enumerate(descs)
    }
    zz._arm_relative_photometry_factors(armed)
    before = copy.deepcopy(zz._RELATIVE_PHOTOMETRY_FACTORS)
    calls = _install_fake_j4(monkeypatch, workers=2)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        reuse.try_prefill(**_prefill_kwargs())
        expected = tuple(
            (1.25 + i, 2.5 + i, 3.75 + i) for i in range(len(descs))
        )
        assert calls[0]["relative_factors"] == expected
        assert zz._RELATIVE_PHOTOMETRY_FACTORS == before
        assert all(isinstance(ref, ProjectionRef) for ref in reuse.refs)


def test_prefill_factor_mutation_after_j4_invalidates(tmp_path, monkeypatch):
    descs, _canvas, provider, required = _setup(tmp_path, n=2)
    zz._arm_relative_photometry_factors({
        desc.frame_id.logical_path: [1.0, 1.0, 1.0] for desc in descs
    })

    def mutate(_kwargs):
        zz._arm_relative_photometry_factors({
            desc.frame_id.logical_path: [2.0, 2.0, 2.0] for desc in descs
        })

    calls = _install_fake_j4(monkeypatch, workers=2, mutate_after=mutate)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="changed"):
            reuse.try_prefill(**_prefill_kwargs())
        assert len(calls) == 1
        _assert_invalidated(reuse, store, required)


def test_prefill_factor_mutation_after_serial_j4_invalidates(
    tmp_path, monkeypatch
):
    descs, _canvas, provider, required = _setup(tmp_path, n=2)
    zz._arm_relative_photometry_factors({
        desc.frame_id.logical_path: [1.0, 1.0, 1.0] for desc in descs
    })

    def mutate(_kwargs):
        zz._arm_relative_photometry_factors(None)

    _install_fake_j4(
        monkeypatch, workers=0, stage_order=[], mutate_after=mutate
    )
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="changed"):
            reuse.try_prefill(**_prefill_kwargs())
        _assert_invalidated(reuse, store, required)


# ---------------------------------------------------------------------------
# Custom provider / decoder refusal
# ---------------------------------------------------------------------------


def test_prefill_refuses_custom_provider_subclass(tmp_path, monkeypatch):
    descs = _make_fits_frames(tmp_path, n=2)
    canvas = zg.build_canvas(descs)

    class _Subclass(FitsWcsPhotometricProvider):
        pass

    provider = _Subclass(descs, canvas, zz._gauge_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    calls = _install_fake_j4(monkeypatch, workers=2)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(ValueError, match="exact FitsWcsPhotometricProvider"):
            reuse.try_prefill(**_prefill_kwargs())
        assert calls == []
        _assert_invalidated(reuse, store, required)


def test_prefill_refuses_custom_decoder(tmp_path, monkeypatch):
    descs, canvas, _provider, _required = _setup(tmp_path, n=2)

    def custom_decode(frame):  # pragma: no cover - never invoked
        raise AssertionError("custom decoder must not be called")

    provider = FitsWcsPhotometricProvider(descs, canvas, custom_decode)
    required = sum(projection_nbytes(b) for b in provider.bboxes)
    calls = _install_fake_j4(monkeypatch, workers=2)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(ValueError, match="decode_fn"):
            reuse.try_prefill(**_prefill_kwargs())
        assert calls == []
        _assert_invalidated(reuse, store, required)


# ---------------------------------------------------------------------------
# Initial disk refusal and serial J4 staying lazy
# ---------------------------------------------------------------------------


def test_prefill_initial_disk_refusal_returns_none_without_j4(
    tmp_path, monkeypatch
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    provider.read_crop = lambda index, bbox: _synthetic_data(
        int(index), tuple(int(v) for v in bbox)
    )
    calls = _install_fake_j4(monkeypatch, workers=2)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required - 1, reserve_bytes=0
    ) as reuse:
        assert reuse.is_admitted is False
        assert reuse.try_prefill(**_prefill_kwargs()) is None
        assert calls == []
        assert "admission refused" in reuse.fallback_reason
        data, valid = reuse.read_crop(0, provider.bboxes[0])
        assert reuse.direct_reads == 1
        assert reuse.staged_bytes == 0
        assert np.array_equal(
            data.view(np.uint32),
            _synthetic_data(0, provider.bboxes[0])[0].view(np.uint32),
        )
        with pytest.raises(RuntimeError, match="single-use"):
            reuse.try_prefill(**_prefill_kwargs())


def test_prefill_serial_decision_stays_lazy_unchanged(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    provider.read_crop = lambda index, bbox: _synthetic_data(
        int(index), tuple(int(v) for v in bbox)
    )
    calls = _install_fake_j4(monkeypatch, workers=0, stage_order=[])
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        decision = reuse.try_prefill(**_prefill_kwargs())
        assert decision.pool_workers == 0
        assert len(calls) == 1
        assert all(ref is None for ref in reuse.refs)
        assert reuse.staged_bytes == 0
        assert reuse._store.staged_bytes == 0
        assert reuse.is_active is True
        assert reuse.is_closed is False
        assert reuse.fallback_reason is None

        # Lazy path unchanged: first full read stages on demand.
        full = provider.bboxes[0]
        data, valid = reuse.read_crop(0, full)
        expected_rgb, expected_valid = _synthetic_data(0, full)
        assert np.array_equal(data.view(np.uint32), expected_rgb.view(np.uint32))
        assert np.array_equal(valid, expected_valid)
        assert reuse.direct_reads == 1
        assert reuse.refs[0] is not None
        assert reuse.refs[1] is None
        assert reuse.staged_bytes == projection_nbytes(full)
        data2, _ = reuse.read_crop(0, full)
        assert reuse.cache_hits == 1
        assert np.array_equal(data2.view(np.uint32), expected_rgb.view(np.uint32))


# ---------------------------------------------------------------------------
# Disk reserve boundary and write failure
# ---------------------------------------------------------------------------


def test_prefill_second_stage_one_byte_near_reserve_fails(
    tmp_path, monkeypatch
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    reserve = 1234
    calls = _install_fake_j4(monkeypatch, workers=2, stage_order=[0, 1])
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=reserve
    ) as reuse:
        store = reuse._store
        nbytes = [projection_nbytes(b) for b in provider.bboxes]
        frees = iter([nbytes[0] + reserve, nbytes[1] + reserve - 1])
        used = []

        def disk_usage(path):
            value = next(frees)
            used.append(value)
            return SimpleNamespace(free=value)

        monkeypatch.setattr(ppp, "shutil", SimpleNamespace(disk_usage=disk_usage))
        with pytest.raises(OSError, match="insufficient free disk"):
            reuse.try_prefill(**_prefill_kwargs())
        assert len(calls) == 1
        assert used == [nbytes[0] + reserve, nbytes[1] + reserve - 1]
        assert store.staged_bytes == nbytes[0]
        _assert_invalidated(reuse, store, required)


def test_prefill_reserve_exact_boundary_allows_stages(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    reserve = 1234
    _install_fake_j4(monkeypatch, workers=2, stage_order=[0, 1])
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=reserve
    ) as reuse:
        nbytes = [projection_nbytes(b) for b in provider.bboxes]
        frees = iter([nbytes[0] + reserve, nbytes[1] + reserve])
        monkeypatch.setattr(
            ppp,
            "shutil",
            SimpleNamespace(
                disk_usage=lambda path: SimpleNamespace(free=next(frees))
            ),
        )
        reuse.try_prefill(**_prefill_kwargs())
        assert all(isinstance(ref, ProjectionRef) for ref in reuse.refs)
        assert reuse.staged_bytes == required


def test_prefill_second_write_failure_invalidates_and_cleans(
    tmp_path, monkeypatch
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    _install_fake_j4(monkeypatch, workers=2, stage_order=[0, 1])
    original_stage = ProjectionStore.stage
    write_count = {"n": 0}

    def failing_stage(self, index, bbox, rgb, valid):
        write_count["n"] += 1
        if write_count["n"] == 2:
            raise OSError("simulated second write failure")
        return original_stage(self, index, bbox, rgb, valid)

    monkeypatch.setattr(ProjectionStore, "stage", failing_stage)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        nbytes0 = projection_nbytes(provider.bboxes[0])
        with pytest.raises(OSError, match="simulated second write failure"):
            reuse.try_prefill(**_prefill_kwargs())
        assert write_count["n"] == 2
        assert store.staged_bytes == nbytes0
        _assert_invalidated(reuse, store, required)


# ---------------------------------------------------------------------------
# Mismatched refs, partial store never published
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "refs_fn, match",
    [
        (lambda refs, _kw: (refs[1], refs[0]), "does not match"),
        (
            lambda refs, _kw: (
                dataclasses.replace(refs[0], nbytes=refs[0].nbytes + 1),
                refs[1],
            ),
            "does not match",
        ),
    ],
    ids=["swapped_order", "tampered_nbytes"],
)
def test_prefill_mismatched_refs_never_exposed(
    tmp_path, monkeypatch, refs_fn, match
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    _install_fake_j4(
        monkeypatch, workers=2, stage_order=[0, 1], refs_fn=refs_fn
    )
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match=match):
            reuse.try_prefill(**_prefill_kwargs())
        assert store.staged_bytes == required
        _assert_invalidated(reuse, store, required)


def test_prefill_j4_error_after_partial_stage_never_publishes(
    tmp_path, monkeypatch
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    error = RuntimeError("j4 boom")
    _install_fake_j4(
        monkeypatch, workers=2, stage_order=[0, 1], stage_limit=1, error=error
    )
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="j4 boom") as excinfo:
            reuse.try_prefill(**_prefill_kwargs())
        assert excinfo.value is error
        assert store.staged_bytes == projection_nbytes(provider.bboxes[0])
        _assert_invalidated(reuse, store, required, expected_exc=error)


def test_prefill_incomplete_staged_entries_never_publish(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    _install_fake_j4(
        monkeypatch, workers=2, stage_order=[0, 1], stage_limit=1
    )
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="incomplete"):
            reuse.try_prefill(**_prefill_kwargs())
        assert store.staged_bytes == projection_nbytes(provider.bboxes[0])
        _assert_invalidated(reuse, store, required)


def test_prefill_serial_with_staged_entries_rejected(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    _install_fake_j4(
        monkeypatch, workers=0, stage_order=[0, 1], stage_limit=1
    )
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="serial J4 decision"):
            reuse.try_prefill(**_prefill_kwargs())
        _assert_invalidated(reuse, store, required)


# ---------------------------------------------------------------------------
# Cleanup failure preservation and retry close
# ---------------------------------------------------------------------------


def test_prefill_cleanup_failure_preserves_original_and_retry_close(
    tmp_path, monkeypatch
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    error = RuntimeError("j4 boom")
    _install_fake_j4(monkeypatch, workers=2, stage_order=[0, 1], error=error)
    original_close = ProjectionStore.close
    state = {"failed": False}

    def flaky_close(self):
        if not state["failed"]:
            state["failed"] = True
            raise PermissionError("cleanup boom")
        return original_close(self)

    monkeypatch.setattr(ProjectionStore, "close", flaky_close)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        with pytest.raises(RuntimeError, match="j4 boom") as excinfo:
            reuse.try_prefill(**_prefill_kwargs())
        assert excinfo.value is error
        notes = getattr(excinfo.value, "__notes__", [])
        assert any("secondary error" in note for note in notes)
        assert all(ref is None for ref in reuse.refs)
        assert reuse.fallback_reason.startswith("prefill failed")
        assert reuse.is_closed is False
        assert reuse._store is store
        assert os.path.isdir(store._dir)

        # Explicit close retry succeeds after the transient cleanup failure.
        reuse.close()
        assert reuse.is_closed is True
        assert reuse._store is None
        assert not os.path.isdir(store._dir)


# ---------------------------------------------------------------------------
# Single-use, active/fresh preconditions and reentrancy
# ---------------------------------------------------------------------------


def test_prefill_single_use_and_requires_active_context(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    _install_fake_j4(monkeypatch, workers=2)
    # Not entered: inactive context is refused before any attempt.
    reuse = ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    )
    with pytest.raises(RuntimeError, match="active context"):
        reuse.try_prefill(**_prefill_kwargs())

    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        reuse.try_prefill(**_prefill_kwargs())
        with pytest.raises(RuntimeError, match="single-use"):
            reuse.try_prefill(**_prefill_kwargs())


def test_prefill_refused_after_any_read(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    provider.read_crop = lambda index, bbox: _synthetic_data(
        int(index), tuple(int(v) for v in bbox)
    )
    calls = _install_fake_j4(monkeypatch, workers=2)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        reuse.read_crop(0, provider.bboxes[0])
        assert reuse.direct_reads == 1
        with pytest.raises(RuntimeError, match="fresh context"):
            reuse.try_prefill(**_prefill_kwargs())
        assert calls == []
        assert reuse.fallback_reason is None
        assert reuse.is_active is True


def test_prefill_blocks_read_crop_reentrancy(tmp_path, monkeypatch):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    reuse_holder = {}

    def on_call(_kwargs):
        reuse_holder["reuse"].read_crop(0, provider.bboxes[0])

    _install_fake_j4(monkeypatch, workers=2, on_call=on_call)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        reuse_holder["reuse"] = reuse
        store = reuse._store
        with pytest.raises(RuntimeError, match="not reentrant"):
            reuse.try_prefill(**_prefill_kwargs())
        _assert_invalidated(reuse, store, required)


# ---------------------------------------------------------------------------
# Provider identity/order/bbox/shape validation
# ---------------------------------------------------------------------------


def _mutate_bbox(provider):
    y0, y1, x0, x1 = provider._bboxes[0]
    provider._bboxes[0] = (y0, y1 + 1, x0, x1)


def _mutate_frame_order(provider):
    provider._frames.reverse()


def _mutate_source_shapes(provider):
    h, w = provider._source_shapes_hw[0]
    provider._source_shapes_hw[0] = (h + 1, w)


@pytest.mark.parametrize(
    "mutator",
    [_mutate_bbox, _mutate_frame_order, _mutate_source_shapes],
    ids=["bbox", "frame_order", "source_shape"],
)
def test_prefill_rejects_provider_identity_or_shape_change(
    tmp_path, monkeypatch, mutator
):
    _descs, _canvas, provider, required = _setup(tmp_path, n=2)
    calls = _install_fake_j4(monkeypatch, workers=2)
    with ProjectionReuseProvider(
        provider, root=tmp_path, max_bytes=required, reserve_bytes=0
    ) as reuse:
        store = reuse._store
        mutator(provider)
        with pytest.raises(RuntimeError, match="projection prefill"):
            reuse.try_prefill(**_prefill_kwargs())
        assert calls == []
        _assert_invalidated(reuse, store, required)
