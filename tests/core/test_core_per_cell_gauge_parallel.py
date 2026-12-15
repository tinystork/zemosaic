"""ZM-PER-CELL-GAUGE-PARALLEL: exact parity, determinism, provider safety,
boundedness and planner forwarding for the bounded per-cell gauge workers.
"""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from zemosaic.core.canonical_engine import CanonicalStackRequest
from zemosaic.core.canonical_streaming import (
    FixedNormalization,
    InMemoryCanonicalProvider,
    compute_fixed_normalization,
    compute_provider_valid_counts,
)
from zemosaic.core.canonical_stacking import (
    CanonicalStackFailure,
    CanonicalStackValidationError,
)
from zemosaic.core.zegrid import photometric as zphot


def _request(
    *, normalization="linear_fit", weighting="noise_variance",
    reference_index=None, n_frames=7,
):
    return CanonicalStackRequest(
        images=[None] * n_frames,
        geometric_support=[None] * n_frames,
        normalization=normalization,
        weighting=weighting,
        rejection="none",
        combine="mean",
        reference_index=reference_index,
        taper="none",
        taper_px=0.0,
        taper_floor=0.0,
        backend="cpu",
        equalize_rgb=False,
        sigma_low=3.0,
        sigma_high=3.0,
        winsor_limit_low=0.05,
        winsor_limit_high=0.05,
    )


def _fixture(seed=20261215):
    """Deterministic small corpus exercising every gauge branch."""
    h = w = 32
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.empty((h, w, 3), dtype=np.float64)
    for ch in range(3):
        base[..., ch] = 1000.0 + 3.0 * ch + 40.0 * (xx / w) + 20.0 * (yy / h)
    base = (base + rng.normal(0.0, 2.0, (h, w, 1))).astype(np.float32)

    full = np.ones((h, w), dtype=bool)
    frames = []
    supports = []
    frame_ids = []

    # 0: full support (ties with 2 for greatest count -> tie break to index 0)
    frames.append(base.copy())
    supports.append(full.copy())
    frame_ids.append("f0")

    # 1: affine, smaller support
    s1 = np.ones((h, w), dtype=bool)
    s1[28:, :] = False
    frames.append((1.1 * base.astype(np.float64) + 20.0).astype(np.float32))
    supports.append(s1)
    frame_ids.append("f1")

    # 2: full support affine
    frames.append((0.9 * base.astype(np.float64) + 50.0).astype(np.float32))
    supports.append(full.copy())
    frame_ids.append("f2")

    # 3: constant frame -> degenerate linear fit (normalization exclusion)
    frames.append(np.full((h, w, 3), 500.0, dtype=np.float32))
    supports.append(full.copy())
    frame_ids.append("f3")

    # 4: tiny support (144 valid px < min_common 256) -> insufficient_common
    # (and under normalization="none" it is a weighting-level exclusion)
    s4 = np.zeros((h, w), dtype=bool)
    s4[:12, :12] = True
    frames.append((1.02 * base.astype(np.float64) + 7.0).astype(np.float32))
    supports.append(s4)
    frame_ids.append("f4")

    # 5: zero support -> normalization zero_valid_support
    frames.append((1.05 * base.astype(np.float64) + 3.0).astype(np.float32))
    supports.append(np.zeros((h, w), dtype=bool))
    frame_ids.append("f5")

    # 6: affine with mask holes and NaNs outside the geometric support
    s6 = np.ones((h, w), dtype=bool)
    s6[:2, :4] = False
    f6 = (0.97 * base.astype(np.float64) + 12.0).astype(np.float32)
    f6[~s6] = np.nan
    frames.append(f6)
    supports.append(s6)
    frame_ids.append("f6")

    return frames, supports, frame_ids


class _Provider:
    def __init__(self, frames, supports, frame_ids, *, delay=0.0):
        self._inner = InMemoryCanonicalProvider(frames, supports)
        self.frame_ids = tuple(frame_ids)
        self.n_frames = self._inner.n_frames
        self.height = self._inner.height
        self.width = self._inner.width
        self.channels = self._inner.channels
        self.original_mono = self._inner.original_mono
        self.original_ndim = self._inner.original_ndim
        self.original_shape = self._inner.original_shape
        self.bytes_read = 0
        self._delay = float(delay)
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self.reads = []
        self.read_threads = []
        self.live_frames_at_read = []

    def get_raw_frame(self, i):
        with self._lock:
            self._active += 1
            if self._active > self.max_active:
                self.max_active = self._active
            self.reads.append(int(i))
            self.read_threads.append(threading.get_ident())
        try:
            if self._delay > 0.0:
                time.sleep(self._delay)
            raw, sup = self._inner.get_raw_frame(i)
            self.bytes_read += int(raw.nbytes) + int(sup.nbytes)
            return raw, sup
        finally:
            with self._lock:
                self._active -= 1

    def get_tile(self, i, y0, y1, x0, x1):
        return self._inner.get_tile(i, y0, y1, x0, x1)

    def close(self):
        return None


def _make_provider(seed=20261215, *, delay=0.0):
    frames, supports, frame_ids = _fixture(seed)
    return (
        _Provider(frames, supports, frame_ids, delay=delay),
        _request(n_frames=len(frames)),
        frame_ids,
    )


def _assert_gauge_equal(a: FixedNormalization, b: FixedNormalization):
    assert a.reference_index == b.reference_index
    assert np.array_equal(a.coefficients, b.coefficients, equal_nan=True)
    assert np.array_equal(a.norm_active, b.norm_active)
    assert np.array_equal(a.weights, b.weights, equal_nan=True)
    assert np.array_equal(a.weight_active, b.weight_active)
    assert a.exclusions == b.exclusions
    assert a.frame_ids == b.frame_ids


@pytest.mark.parametrize(
    "normalization,weighting",
    [
        ("linear_fit", "noise_variance"),
        ("sky_mean", "noise_variance"),
        ("linear_fit", "none"),
        ("none", "none"),
        ("none", "noise_variance"),
    ],
)
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_cell_gauge_exact_parity_serial_vs_workers(normalization, weighting, workers):
    provider, base_req, _ = _make_provider()
    req = _request(normalization=normalization, weighting=weighting)

    serial = zphot.compute_cell_gauge(provider, req, workers=1)
    parallel = zphot.compute_cell_gauge(provider, req, workers=workers)

    assert serial.status == parallel.status
    assert serial.mode == parallel.mode
    assert serial.frame_ids == parallel.frame_ids
    assert serial.reference_index == parallel.reference_index
    assert serial.total_valid_support == parallel.total_valid_support
    assert serial.active_frames == parallel.active_frames
    assert serial.detail == parallel.detail
    assert serial.reference_frame_id == parallel.reference_frame_id
    assert serial.reference_support == parallel.reference_support
    assert (serial.gauge is None) == (parallel.gauge is None)
    if serial.gauge is not None:
        _assert_gauge_equal(serial.gauge, parallel.gauge)

    # Reference selection itself: greatest count, lowest index on tie.
    counts = compute_provider_valid_counts(provider, workers=workers)
    assert serial.reference_index == int(np.argmax(counts))
    assert serial.reference_support == int(counts[serial.reference_index])


@pytest.mark.parametrize("workers", [1, 4])
def test_explicit_reference_and_nan_placement_parity(workers):
    provider, _, _ = _make_provider()
    req = _request(normalization="linear_fit", weighting="noise_variance", reference_index=2)
    serial = zphot.compute_cell_gauge(provider, req, workers=1)
    parallel = zphot.compute_cell_gauge(provider, req, workers=workers)
    assert serial.status == parallel.status == zphot.CELL_GAUGE_STATUS_OK
    assert serial.reference_index == parallel.reference_index == 2
    _assert_gauge_equal(serial.gauge, parallel.gauge)
    # Excluded frames carry NaN coefficients; active frames do not (per channel).
    for idx in (3, 4, 5):
        assert not serial.gauge.norm_active[idx]
        assert np.isnan(serial.gauge.coefficients[idx]).all()
        assert np.array_equal(
            np.isnan(serial.gauge.coefficients[idx]),
            np.isnan(parallel.gauge.coefficients[idx]),
        )
    assert np.isfinite(parallel.gauge.coefficients[2]).all()
    assert parallel.gauge.reference_index == 2
    assert np.array_equal(parallel.gauge.coefficients[2], np.array([[1.0, 0.0]] * 3))


@pytest.mark.parametrize("weights", ["noise_variance", "none"])
def test_repeated_parallel_runs_are_byte_deterministic(weights):
    provider, _, _ = _make_provider()
    req = _request(normalization="sky_mean", weighting=weights)
    a = zphot.compute_cell_gauge(provider, req, workers=4)
    b = zphot.compute_cell_gauge(provider, req, workers=4)
    _assert_gauge_equal(a.gauge, b.gauge)
    assert a.gauge.coefficients.tobytes() == b.gauge.coefficients.tobytes()
    assert a.gauge.weights.tobytes() == b.gauge.weights.tobytes()
    assert a.gauge.norm_active.tobytes() == b.gauge.norm_active.tobytes()
    assert a.gauge.weight_active.tobytes() == b.gauge.weight_active.tobytes()
    assert a.gauge.exclusions == b.gauge.exclusions
    assert a.status == b.status
    assert a.mode == b.mode
    assert a.frame_ids == b.frame_ids
    assert a.reference_index == b.reference_index
    assert a.total_valid_support == b.total_valid_support
    assert a.active_frames == b.active_frames
    assert a.detail == b.detail
    assert a.reference_frame_id == b.reference_frame_id
    assert a.reference_support == b.reference_support


def test_empty_support_is_explicit_and_identical_for_serial_and_parallel():
    h = w = 16
    frames = [np.ones((h, w, 3), dtype=np.float32) for _ in range(3)]
    supports = [np.zeros((h, w), dtype=bool) for _ in range(3)]
    provider = _Provider(frames, supports, ["a", "b", "c"])
    req = _request()
    serial = zphot.compute_cell_gauge(provider, req, workers=1)
    parallel = zphot.compute_cell_gauge(provider, req, workers=4)
    assert serial == parallel
    assert serial.status == zphot.CELL_GAUGE_STATUS_EMPTY
    assert serial.gauge is None
    assert serial.reference_index is None
    assert serial.total_valid_support == 0
    assert serial.active_frames == 0
    assert serial.detail == "zero_valid_support"
    assert serial.reference_frame_id is None and serial.reference_support is None


def test_failure_types_are_preserved():
    frames, supports, frame_ids = _fixture()

    # Explicit reference with zero support -> CanonicalStackValidationError.
    provider = _Provider(frames, supports, frame_ids)
    req = _request(reference_index=5)
    with pytest.raises(CanonicalStackValidationError) as e1:
        compute_fixed_normalization(provider, req, workers=1)
    with pytest.raises(CanonicalStackValidationError) as e4:
        compute_fixed_normalization(provider, req, workers=4)
    assert str(e1.value) == str(e4.value)

    # Reference quality failure -> CanonicalStackFailure (same frame/message).
    h = w = 32
    rng = np.random.default_rng(4)
    good = (1000.0 + rng.normal(0, 3, (h, w, 3))).astype(np.float32)
    const = np.full((h, w, 3), 500.0, dtype=np.float32)
    fprov = _Provider([const, good], [np.ones((h, w), bool)] * 2, ["c", "g"])
    # Both full support -> reference tie selects index 0 (the constant frame).
    for workers in (1, 4):
        with pytest.raises(CanonicalStackFailure) as exc:
            compute_fixed_normalization(
                fprov, _request(normalization="none", weighting="noise_variance"),
                workers=workers,
            )
        assert "reference frame 0 quality metric failed" in str(exc.value)
        assert "noise_sigma_failed" in str(exc.value)


def test_provider_is_single_reader_and_read_order_is_deterministic():
    provider, _, _ = _make_provider(delay=0.002)
    req = _request()
    main_thread = threading.get_ident()
    compute_fixed_normalization(provider, req, workers=4)
    n = provider.n_frames
    ref = 0
    # counts pass 0..N-1, then reference frame, then ascending non-reference order
    expected = list(range(n)) + [ref] + [i for i in range(n) if i != ref]
    assert provider.reads == expected
    assert provider.max_active == 1
    assert set(provider.read_threads) == {main_thread}
    assert len(provider.read_threads) == len(expected)


def test_duplicate_valid_count_pass_is_eliminated():
    provider, req, _ = _make_provider()
    n = provider.n_frames
    res = zphot.compute_cell_gauge(provider, req, workers=4)
    assert res.status == zphot.CELL_GAUGE_STATUS_OK
    # counts pass (N) + reference read (1) + N-1 normalization reads = 2N
    assert len(provider.reads) == 2 * n
    assert provider.max_active == 1
    assert set(provider.read_threads) == {threading.get_ident()}
    # Each frame is read at most twice (counts + normalization), never 3x.
    for i in range(n):
        assert provider.reads.count(i) == 2


def test_bounded_in_flight_tasks_and_no_all_n_materialization(monkeypatch):
    import zemosaic.core.canonical_streaming as cs

    workers = 3
    max_outstanding = {"value": 0}
    outstanding = {"value": 0}
    lock = threading.Lock()

    original_executor = cs.ThreadPoolExecutor

    class _TrackingExecutor(original_executor):
        def __init__(self, *args, **kwargs):
            kwargs["max_workers"] = workers
            super().__init__(*args, **kwargs)

        def submit(self, fn, *args, **kwargs):
            with lock:
                outstanding["value"] += 1
                max_outstanding["value"] = max(
                    max_outstanding["value"], outstanding["value"]
                )
            future = super().submit(fn, *args, **kwargs)

            def _done(_fut):
                with lock:
                    outstanding["value"] -= 1

            future.add_done_callback(_done)
            return future

    monkeypatch.setattr(cs, "ThreadPoolExecutor", _TrackingExecutor)

    provider, req, _ = _make_provider()
    n = provider.n_frames
    assert n > workers
    res = zphot.compute_cell_gauge(provider, req, workers=workers)
    assert res.status == zphot.CELL_GAUGE_STATUS_OK
    assert max_outstanding["value"] <= workers
    assert max_outstanding["value"] >= 2  # genuinely concurrent
    assert len(provider.reads) == 2 * n
    assert provider.max_active == 1


def test_resolve_cell_normalization_forwards_workers_and_preserves_global(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    provider, _, frame_ids = _make_provider()
    seen = []

    original = zphot.compute_cell_gauge

    def _spy(prov, request, *, workers=1):
        seen.append(int(workers))
        return original(prov, request, workers=workers)

    monkeypatch.setattr(zphot, "compute_cell_gauge", _spy)
    config = _request()
    fixed, status, detail = zz._resolve_cell_normalization(
        "per_cell", None, None, provider, config, gauge_workers=3
    )
    assert seen == [3]
    assert status == zphot.CELL_GAUGE_STATUS_OK and detail is None
    assert fixed is not None

    # Global mode must never invoke the per-cell gauge and stays unchanged.
    monkeypatch.setattr(
        zphot, "compute_cell_gauge",
        lambda *a, **k: pytest.fail("per-cell gauge called in global mode"),
    )
    global_gauge = FixedNormalization(
        reference_index=0,
        coefficients=np.stack(
            [np.ones((provider.n_frames, 3), dtype=np.float64),
             np.zeros((provider.n_frames, 3), dtype=np.float64)],
            axis=-1,
        ),
        norm_active=np.ones(provider.n_frames, dtype=bool),
        weights=np.ones(provider.n_frames, dtype=np.float64),
        weight_active=np.ones(provider.n_frames, dtype=bool),
        exclusions=(),
        frame_ids=frame_ids,
    )
    gfixed, gstatus, gdetail = zz._resolve_cell_normalization(
        "global", global_gauge, list(frame_ids), provider, config, gauge_workers=3
    )
    assert gstatus == zphot.CELL_GAUGE_STATUS_OK and gdetail is None
    assert gfixed.frame_ids == tuple(frame_ids)
    assert np.array_equal(gfixed.coefficients, global_gauge.coefficients)


def _prepare_fixture(
    monkeypatch, *, cell_gauge_mode, cache_workers, global_gauge=None
):
    from zemosaic import zemosaic_zegrid_mode as zz

    frames, supports, frame_ids = _fixture()
    mem_provider = _Provider(frames, supports, frame_ids)
    req = _request()
    config = SimpleNamespace(**{**req.__dict__, "cell_gauge_mode": cell_gauge_mode})
    monkeypatch.setattr(zz, "_STACK_CONFIG", config)
    monkeypatch.setattr(zz, "_STACK_GAUGE", global_gauge)
    monkeypatch.setattr(zz, "_STACK_GLOBAL_FRAME_IDS", list(frame_ids))
    monkeypatch.setattr(zz, "_STACK_DESCS", None)
    monkeypatch.setattr(zz, "_STACK_CANVAS", None)
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "dense")
    monkeypatch.setattr(zz, "_STACK_LIVE_TELEMETRY", None)
    monkeypatch.setattr(zz, "_build_one_cell_cache", lambda *a, **k: {
        "n_frames": mem_provider.n_frames, "total_bytes": 0,
    })
    monkeypatch.setattr(zz, "_make_cell_provider", lambda *a, **k: mem_provider)
    monkeypatch.setattr(zz.zxe, "reset_reproject_path_stats", lambda: None)
    monkeypatch.setattr(
        zz.zxe, "get_reproject_path_stats",
        lambda: SimpleNamespace(to_dict=lambda: {}),
    )

    cell = SimpleNamespace(cell_id="r0c0", row=0, col=0,
                           core=SimpleNamespace(x0=0, y0=0, x1=mem_provider.width, y1=mem_provider.height))
    patch = SimpleNamespace(
        patch=SimpleNamespace(x0=0, y0=0, x1=mem_provider.width, y1=mem_provider.height,
                              width=mem_provider.width, height=mem_provider.height),
        patch_shape_hw=(mem_provider.height, mem_provider.width),
    )
    mem = SimpleNamespace(patch_ids=tuple(frame_ids), core_ids=tuple(frame_ids), cell_id="r0c0")
    task = (cell, patch, mem, "/tmp/zm-gauge-test-cache", "inmem", 1024)

    seen = []
    original = zphot.compute_cell_gauge

    def _spy(prov, request, *, workers=1):
        seen.append(int(workers))
        return original(prov, request, workers=workers)

    monkeypatch.setattr(zphot, "compute_cell_gauge", _spy)
    prepared = zz._prepare_stack_cell(task, cache_workers=cache_workers)
    return prepared, seen, mem_provider, frame_ids


def test_prepare_stack_cell_forwards_effective_worker_cap(monkeypatch):
    prepared, seen, _, _ = _prepare_fixture(
        monkeypatch, cell_gauge_mode="per_cell", cache_workers=3
    )
    expected = max(1, min(3, int(os.cpu_count() or 1)))
    assert prepared["gauge_workers"] == expected
    assert seen == [expected]
    assert prepared["gauge_storage"]["gauge_workers"] == expected
    assert prepared["gauge_storage"]["gauge_compute_s"] >= 0.0
    assert prepared["gauge_status"] == zphot.CELL_GAUGE_STATUS_OK
    assert prepared["cell_fixed"] is not None


def test_prepare_stack_cell_global_mode_does_not_use_per_cell_gauge(monkeypatch):
    from zemosaic import zemosaic_zegrid_mode as zz

    frames, supports, frame_ids = _fixture()
    global_gauge = FixedNormalization(
        reference_index=0,
        coefficients=np.stack(
            [np.ones((len(frames), 3), dtype=np.float64),
             np.zeros((len(frames), 3), dtype=np.float64)],
            axis=-1,
        ),
        norm_active=np.ones(len(frames), dtype=bool),
        weights=np.ones(len(frames), dtype=np.float64),
        weight_active=np.ones(len(frames), dtype=bool),
        exclusions=(),
        frame_ids=frame_ids,
    )
    monkeypatch.setattr(
        zphot, "compute_cell_gauge",
        lambda *a, **k: pytest.fail("per-cell gauge called in global mode"),
    )
    prepared, _, _, _ = _prepare_fixture(
        monkeypatch, cell_gauge_mode="global", cache_workers=3,
        global_gauge=global_gauge,
    )
    assert prepared["cell_gauge_mode"] == "global"
    assert prepared["gauge_workers"] == 0
    assert prepared["gauge_storage"]["gauge_workers"] == 0
    assert prepared["gauge_storage"]["gauge_compute_s"] >= 0.0
    assert prepared["cell_fixed"].frame_ids == tuple(frame_ids)
    assert np.array_equal(prepared["cell_fixed"].coefficients, global_gauge.coefficients)


def test_prepare_stack_cell_prices_cpu_clamped_gauge_workers(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    prepared, seen, _, _ = _prepare_fixture(
        monkeypatch, cell_gauge_mode="per_cell", cache_workers=14
    )
    assert prepared["gauge_workers"] == 2
    assert seen == [2]
    assert prepared["gauge_storage"]["gauge_workers"] == 2


def test_raising_worker_task_lifecycle_earliest_index_and_bounded(monkeypatch):
    import zemosaic.core.canonical_streaming as cs

    h = w = 32
    rng = np.random.default_rng(77)
    frames = []
    for k in range(6):
        frames.append(
            (1000.0 + 100.0 * k + rng.normal(0, 2, (h, w, 3))).astype(np.float32)
        )
    supports = [np.ones((h, w), dtype=bool) for _ in range(6)]
    provider = _Provider(frames, supports, [f"f{k}" for k in range(6)], delay=0.001)
    req = _request(normalization="sky_mean", weighting="noise_variance")

    original_normalize = cs.normalize_canonical_images

    def _raising_normalize(batch, method, reference_index=None):
        if batch.n_frames == 2:
            mean = float(np.nanmean(batch.images[1]))
            if abs(mean - 1300.0) < 20.0:  # frame index 3 (earlier failure)
                time.sleep(0.05)
                raise RuntimeError("synthetic worker failure index 3")
            if abs(mean - 1400.0) < 20.0:  # frame index 4 (fails fast)
                raise RuntimeError("synthetic worker failure index 4")
        return original_normalize(batch, method, reference_index=reference_index)

    monkeypatch.setattr(cs, "normalize_canonical_images", _raising_normalize)
    with pytest.raises(RuntimeError, match="synthetic worker failure index 3"):
        zphot.compute_cell_gauge(provider, req, workers=2)
    assert provider.max_active == 1
    assert set(provider.read_threads) == {threading.get_ident()}
    # The executor lifecycle is clean: no lingering gauge worker threads.
    lingering = [t for t in threading.enumerate() if t.name.startswith("zm-gauge")]
    assert lingering == []


def test_mono_c1_parallel_parity():
    h = w = 32
    rng = np.random.default_rng(99)
    yy, xx = np.mgrid[0:h, 0:w]
    base = (1000.0 + 30.0 * xx / w + 20.0 * yy / h + rng.normal(0, 2, (h, w))).astype(np.float32)
    frames = []
    supports = []
    for k in range(5):
        frames.append((1.0 + 0.05 * k) * base + 7.0 * k)
        s = np.ones((h, w), dtype=bool)
        if k == 1:
            s[:, :4] = False
        if k == 3:
            s[:3, :] = False
        supports.append(s)
    provider = _Provider(frames, supports, [f"m{k}" for k in range(5)])
    assert provider.original_mono is True
    assert provider.channels == 1
    req = _request(normalization="sky_mean", weighting="noise_variance",
                   n_frames=5)
    serial = zphot.compute_cell_gauge(provider, req, workers=1)
    parallel = zphot.compute_cell_gauge(provider, req, workers=4)
    assert serial.status == parallel.status == zphot.CELL_GAUGE_STATUS_OK
    _assert_gauge_equal(serial.gauge, parallel.gauge)
    assert serial.gauge.coefficients.shape == (5, 1, 2)
    assert serial.reference_index == parallel.reference_index
    assert serial.total_valid_support == parallel.total_valid_support
    assert serial.active_frames == parallel.active_frames


def test_bounded_memmap_provider_parallel_parity(tmp_path):
    from zemosaic.core.zegrid import file_provider as zfp

    frames, supports, frame_ids = _fixture()
    cache_dir = tmp_path / "cell-cache"
    zfp.write_aligned_cache_from_arrays(
        cache_dir,
        list(frame_ids),
        [np.asarray(f, dtype=np.float32) for f in frames],
        [np.asarray(s, dtype=bool) for s in supports],
    )
    req = _request(n_frames=len(frame_ids))

    p1 = zfp.BoundedMemmapCanonicalProvider(cache_dir)
    try:
        serial = zphot.compute_cell_gauge(p1, req, workers=1)
        bytes_serial = int(p1.bytes_read)
    finally:
        p1.close()
    p4 = zfp.BoundedMemmapCanonicalProvider(cache_dir)
    try:
        parallel = zphot.compute_cell_gauge(p4, req, workers=4)
        bytes_parallel = int(p4.bytes_read)
    finally:
        p4.close()
    assert serial.status == parallel.status == zphot.CELL_GAUGE_STATUS_OK
    _assert_gauge_equal(serial.gauge, parallel.gauge)
    assert serial.reference_index == parallel.reference_index
    assert bytes_serial == bytes_parallel
    # 2N full-frame reads: counts pass N + normalization pass N.
    expected_bytes = 0
    for f, s in zip(frames, supports):
        expected_bytes += int(np.asarray(f, dtype=np.float32).nbytes) + int(
            np.asarray(s, dtype=bool).nbytes
        )
    assert bytes_serial == 2 * expected_bytes
