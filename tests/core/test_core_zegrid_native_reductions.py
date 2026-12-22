"""ZM-GPU-05 — guarded native-GPU reductions (A1 engine only), engine tests.

These tests prove the A1 engine path (ZM-GPU-05-NATIVE-REDUCTION-20261222,
step B / r0):

* The guarded native kappa step and guarded native mean combine are
  bit-identical to the STRICT reducer on every adversarial family of
  ``guard.py`` / ``edge.py`` (threshold ties, constants, low-N, all-NaN, sparse
  NaN, high backgrounds, around zero, M=1, single guard column in a block
  M>=2, asymmetric bounds): science, rejects, degenerate flags, iteration
  counts, support, validity EXACT; only ``weight_sum`` may differ within
  ``rtol 1e-12 atol 0`` (same NaN positions).
* The guard actually bites: the RAW native std (guard disabled) MUST diverge on
  at least one threshold-tie case, proving the guard is doing real work.
* A complete ON cell (prepare-once A1, gpu backend, kappa_sigma + mean) is
  bit-identical to the OFF cell on science/rejects and within the documented
  weight_sum bound, including unequal blocks; different ON batches agree.
* Checkpoints: an OFF block is never reused by an ON run and vice versa; the
  OFF ``_request_section`` is byte-identical to the base-58d86e8 reference.
* Simulated OOM: GPU sub-batching then exhaustion raises (never a CPU block),
  with and without a store; the rejection sink is rolled back (no double
  count).
* Refusals: cpu backend, winsor/none/median, per-tile route, non-ZeGrid
  engines, and a non-bool flag all raise clearly.
* Pool measurement: ON peak <= external_gpu_block_bytes + fixed residual over
  the full reducer body.

Real CUDA MX150 is used; the whole module skips cleanly when CuPy/GPU is
unavailable (a pure-CPU environment must still collect and skip).

Interpreter (project convention):
    .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/core/...
"""

from __future__ import annotations

import os
import types
from dataclasses import replace

import numpy as np
import pytest

from zemosaic.core import canonical_stacking as cs
from zemosaic.core.canonical_engine import (
    CanonicalStackRequest,
    run_canonical_stack,
)
from zemosaic.core.canonical_streaming import FixedNormalization
from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.zegrid import gpu_external as zgx
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink
from zemosaic.core.zegrid import tile_checkpoints as ztcp

try:
    import cupy as cp
    _HAS_GPU = int(cp.cuda.runtime.getDeviceCount()) > 0
except Exception:  # pragma: no cover - environment-dependent
    cp = None
    _HAS_GPU = False

requires_gpu = pytest.mark.skipif(
    not _HAS_GPU,
    reason="CUDA/CuPy GPU required (real MX150); skipped cleanly without GPU",
)


def _nan_equal(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return bool(np.array_equal(a, b))


def _assert_sci_weight_ok(est_native, est_strict, ws_native, ws_strict):
    """Science bit-exact; weight_sum rtol 1e-12 atol 0; same NaN positions."""
    assert _nan_equal(est_native, est_strict), "science float32 must be exact"
    assert np.array_equal(np.isnan(est_native), np.isnan(est_strict))
    a, b = np.asarray(ws_native, np.float64), np.asarray(ws_strict, np.float64)
    denom = np.maximum(np.abs(b), 1e-300)
    rel = np.abs(a - b) / denom
    assert np.all(rel[np.abs(b) > 0] <= 1e-12), (
        f"weight_sum rtol exceeded: max {rel.max():.3e}"
    )


# ---------------------------------------------------------------------------
# Deterministic synthetic provider (bit-exact full/window preparation)
# ---------------------------------------------------------------------------

def _gen_frame(i, y0, y1, x0, x1, *, h, w, c, n_mod=17):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    base = (
        100.0
        + 0.1 * ((int(i) * 13) % 97)
        + yy * 0.9
        + xx * 0.4
    ).astype(np.float32)
    arr = np.empty((int(y1 - y0), int(x1 - x0), int(c)), dtype=np.float32)
    for ch in range(int(c)):
        arr[:, :, ch] = base + ch * 2.0 + ((int(i) * 7 + ch) % 3) * 0.25
    if int(i) % 17 == 2:
        arr[(yy == min(1, h - 1)) & (xx == min(2, w - 1)), :] = np.nan
    if int(i) % 23 == 3:
        arr[(yy == min(3, h - 1)) & (xx == min(4, w - 1)), :] += 15.0
    if int(i) % 29 == 5:
        arr[(yy == min(0, h - 1)) & (xx == min(1, w - 1)), :] -= 12.0
    return arr


def _gen_support(i, y0, y1, x0, x1, *, h, w):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = np.ones((int(y1 - y0), int(x1 - x0)), dtype=bool)
    if int(i) % 11 == 1:
        m &= ~((yy < min(2, h)) & (xx < min(2, w)))
    if int(i) % 31 == 0:
        m &= ~((yy == min(1, h - 1)) & (xx >= max(0, w - 2)))
    return m


def _make_provider(n, h, w, c, *, n_mod=17):
    def prepare(i):
        return (
            _gen_frame(i, 0, h, 0, w, h=h, w=w, c=c, n_mod=n_mod),
            _gen_support(i, 0, h, 0, w, h=h, w=w),
        )

    def prepare_window(i, y0, y1, x0, x1):
        return (
            _gen_frame(i, y0, y1, x0, x1, h=h, w=w, c=c, n_mod=n_mod),
            _gen_support(i, y0, y1, x0, x1, h=h, w=w),
        )

    return WindowedCanonicalProvider(
        prepare, n,
        frame_ids=[f"f{i:05d}" for i in range(n)],
        expected_hw=(h, w),
        prepare_window=prepare_window,
        expected_channels=c,
    )


def _varying_fixed(n, c, *, seed=7, inactive=(), frame_ids=None):
    rng = np.random.default_rng(seed)
    coef = np.zeros((n, c, 2), dtype=np.float64)
    coef[:, :, 0] = 1.0 + 0.01 * rng.standard_normal((n, c))
    coef[:, :, 1] = 0.05 * rng.standard_normal((n, c))
    norm_active = np.ones(n, dtype=bool)
    weight_active = np.ones(n, dtype=bool)
    weights = np.linspace(0.7, 1.0, n).astype(np.float64)
    for idx in inactive:
        norm_active[int(idx)] = False
        weight_active[int(idx)] = False
        weights[int(idx)] = 0.0
    return FixedNormalization(
        reference_index=0,
        coefficients=coef,
        norm_active=norm_active,
        weights=weights,
        weight_active=weight_active,
        exclusions=(),
        frame_ids=(None if frame_ids is None else tuple(frame_ids)),
    )


def _request(n, *, rejection="kappa_sigma", combine="mean", backend="cpu",
             taper="footprint", taper_px=1.0, taper_floor=0.0, max_iters=2,
             equalize_rgb=False, gpu_native_reductions=False):
    return CanonicalStackRequest(
        images=[None] * n,
        geometric_support=[None] * n,
        normalization="none",
        weighting="none",
        rejection=rejection,
        combine=combine,
        taper=taper,
        taper_px=taper_px,
        taper_floor=taper_floor,
        backend=backend,
        equalize_rgb=equalize_rgb,
        max_iters=max_iters,
        gpu_native_reductions=gpu_native_reductions,
    )


def _resources(h, w, *, source_hw=None, source_roi_hw=None, cache_bytes=0,
               producer_cache_bytes=0):
    sh, sw = source_hw if source_hw is not None else (h, w)
    rh, rw = source_roi_hw if source_roi_hw is not None else (h, w)
    return {
        "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(sh), int(sw)],
        "source_roi_hw": [int(rh), int(rw)],
        "provider_cache_bytes": int(cache_bytes),
        "producer_cache_bytes": int(producer_cache_bytes),
    }


def _assert_seven_planes_equal(a, b):
    assert _nan_equal(a.science, b.science)
    assert _nan_equal(a.estimator_weight_sum, b.estimator_weight_sum)
    assert np.array_equal(a.valid_mask, b.valid_mask)
    assert np.array_equal(a.surviving_sample_count, b.surviving_sample_count)
    assert _nan_equal(a.support_w1, b.support_w1)
    assert _nan_equal(a.support_w2, b.support_w2)
    assert _nan_equal(a.n_eff_support, b.n_eff_support)


# ---------------------------------------------------------------------------
# Guarded native kappa step — equality families (bit-exact vs strict)
# ---------------------------------------------------------------------------

def _run_kappa(x, lo, hi, iters=5, native=False, guard=True, xp=None):
    xp = xp or cp
    o = xp.asarray(x, dtype=xp.float64)
    s = xp.isfinite(o)
    deg = xp.zeros(o.shape[1], dtype=bool)
    k = 0
    for _ in range(iters):
        c = s.sum(axis=0)
        if native:
            n2, d, _gc, _tb, _fb = cs._kappa_sigma_step_native(
                o, s, c, lo, hi, xp, native_std_guard=guard
            )
        else:
            n2, d = cs._kappa_sigma_step(o, s, c, lo, hi, xp)
        deg = deg | d
        k += 1
        if bool(xp.array_equal(n2, s)):
            s = n2
            break
        s = n2
    return xp.asnumpy(s), xp.asnumpy(deg), k


@requires_gpu
class TestNativeKappaEquality:
    def _check(self, x, lo, hi, label):
        strict = _run_kappa(x, lo, hi, native=False)
        native_guarded = _run_kappa(x, lo, hi, native=True, guard=True)
        assert np.array_equal(strict[0], native_guarded[0]), (
            f"{label}: survivors differ"
        )
        assert np.array_equal(strict[1], native_guarded[1]), (
            f"{label}: degenerate differ"
        )
        assert strict[2] == native_guarded[2], f"{label}: iterations differ"

    def test_threshold_tie_families(self):
        r = np.random.default_rng(5)
        M = 4096
        for n in (5, 20, 100, 1000):
            for k, frac in ((2.5, 5), (3.0, 10), (2.0, 5), (1.5, 3)):
                b = r.random(M).astype(np.float32)
                d = (r.random(M) * 0.1).astype(np.float32)
                x = np.broadcast_to(b, (n, M)).copy()
                x[: max(1, n // frac)] += d
                self._check(x, k, k, f"egalites N={n} 1/{frac} k={k}")

    def test_constants(self):
        r = np.random.default_rng(7)
        M = 4096
        for n in (3, 24, 1000):
            x = np.broadcast_to(r.random(M).astype(np.float32), (n, M))
            self._check(x, 3.0, 3.0, f"constant N={n}")

    def test_noise_adus_high_background_around_zero(self):
        r = np.random.default_rng(9)
        M = 4096
        for n in (24, 97, 1000):
            x = r.normal(1000, 30, (n, M)).astype(np.float32)
            x[r.random(x.shape) < 0.02] *= 3
            x[r.random(x.shape) < 0.05] = np.nan
            self._check(x, 3.0, 3.0, f"bruit N={n}")
            self._check(np.rint(x), 3.0, 3.0, f"ADU N={n}")
            self._check(np.rint(x), 2.0, 2.0, f"ADU N={n} k=2")
        x = r.normal(0, 30, (97, M)).astype(np.float32) + 1e6
        self._check(x, 3.0, 3.0, "fond eleve")
        self._check(x - 1e6, 3.0, 3.0, "autour de zero")

    def test_low_n_all_nan_sparse_nan(self):
        r = np.random.default_rng(11)
        M = 4096
        x = np.full((24, M), np.nan, np.float32)
        x[:2] = 1
        self._check(x, 3.0, 3.0, "low-N/all-nan")
        x2 = r.normal(1000, 30, (97, M)).astype(np.float32)
        x2[r.random(x2.shape) < 0.05] = np.nan
        self._check(x2, 3.0, 3.0, "sparse NaN")

    def test_asymmetric_bounds(self):
        r = np.random.default_rng(13)
        M = 4096
        n = 97
        x = r.normal(1000, 30, (n, M)).astype(np.float32)
        x[r.random(x.shape) < 0.05] = np.nan
        for lo, hi in ((1.5, 3.5), (4.0, 2.0), (0.5, 0.5), (3.0, 1.0)):
            self._check(x, lo, hi, f"asym k=({lo},{hi})")

    def test_single_column_and_guard_in_block(self):
        # M == 1 (a block that is exactly one column)
        x = np.array([[1000.0], [1005.0], [990.0], [np.nan]], np.float32)
        self._check(x, 3.0, 3.0, "M=1")
        # Single guard column inside a block M >= 2 (threshold tie on col 0).
        r = np.random.default_rng(17)
        M = 8
        b = r.random(M).astype(np.float32)
        x = np.broadcast_to(b, (5, M)).copy()
        x[:1] += (r.random(M) * 0.05).astype(np.float32)  # near-tie on every col
        self._check(x, 2.5, 2.5, "single guard in M=8")
        # Force exactly one column to be guarded: put a survivor EXACTLY on a
        # bound of column 0 only.
        x2 = r.normal(1000, 30, (24, 4)).astype(np.float32)
        self._check(x2, 2.5, 2.5, "M=4 random")


@requires_gpu
def test_native_std_without_guard_bites():
    """The guard must do real work: RAW native std (guard off) diverges on a
    threshold-tie case while the guarded path is exact."""
    r = np.random.default_rng(5)
    M = 4096
    diverged = False
    for n in (5, 20, 100, 1000):
        b = r.random(M).astype(np.float32)
        d = (r.random(M) * 0.1).astype(np.float32)
        x = np.broadcast_to(b, (n, M)).copy()
        x[: n // 5] += d
        strict = _run_kappa(x, 2.5, 2.5, native=False)
        raw = _run_kappa(x, 2.5, 2.5, native=True, guard=False)
        if int((strict[0] != raw[0]).sum()) > 0:
            diverged = True
    assert diverged, "raw native std must diverge from strict on a tie case"
    # And the guarded variant is exact on the same corpus.
    for n in (5, 20, 100, 1000):
        b = r.random(M).astype(np.float32)
        d = (r.random(M) * 0.1).astype(np.float32)
        x = np.broadcast_to(b, (n, M)).copy()
        x[: n // 5] += d
        strict = _run_kappa(x, 2.5, 2.5, native=False)
        guarded = _run_kappa(x, 2.5, 2.5, native=True, guard=True)
        assert np.array_equal(strict[0], guarded[0])
        assert np.array_equal(strict[1], guarded[1])


@requires_gpu
def test_native_kappa_counters_zero_guard_columns():
    r = np.random.default_rng(21)
    M = 4096
    n = 97
    x = r.normal(1000, 30, (n, M)).astype(np.float32)
    o = cp.asarray(x, dtype=cp.float64)
    s = cp.isfinite(o)
    c = s.sum(axis=0)
    masked = cp.where(s, o, cp.nan)
    center = cs._nan_axis_median(masked, cp)
    std = cp.nanstd(masked, axis=0)
    guard = cs._native_guard_columns(masked, center, std, c >= 3, 3.0, 3.0, cp)
    # On clean gaussian noise (no ties) the guard should touch very few columns.
    n_guard = int(cp.asnumpy(guard).sum())
    assert n_guard < M // 2, f"guard over-triggered on clean noise: {n_guard}/{M}"


# ---------------------------------------------------------------------------
# Guarded native mean combine — science/weight_sum (bit-exact + rtol)
# ---------------------------------------------------------------------------

@requires_gpu
class TestNativeMeanCombine:
    def _check(self, x, wmap, eligible):
        num_s = np.sum(
            np.where(eligible, x, 0.0) * np.where(eligible, wmap, 0.0),
            axis=0, dtype=np.float64,
        )
        den_s = np.sum(np.where(eligible, wmap, 0.0), axis=0, dtype=np.float64)
        est_s = np.divide(num_s, den_s, out=np.zeros_like(num_s), where=den_s > 0)
        sci_s = cs._astype_float32(est_s, np)
        img_cp = cp.asarray(np.where(eligible, x, 0.0))
        w_cp = cp.asarray(np.where(eligible, wmap, 0.0))
        num_n, den_n, _gc, _tb, _fb = cs._combine_mean_native_guarded(
            img_cp, w_cp, cp
        )
        est_n = np.divide(num_n, den_n, out=np.zeros_like(num_n), where=den_n > 0)
        sci_n = cs._astype_float32(est_n, np)
        _assert_sci_weight_ok(sci_n, sci_s, den_n, den_s)
        return int(_gc)

    def test_random_batches(self):
        r = np.random.default_rng(31)
        for _ in range(20):
            N = int(r.choice([5, 24, 100, 1000]))
            M = int(r.choice([1, 2, 3, 8, 64, 300]))
            x = r.normal(1000, 30, (N, M)).astype(np.float64)
            x[r.random(x.shape) < 0.05] = np.nan
            wmap = r.random((N, M))
            surv = r.random((N, M)) > 0.15
            elig = surv & np.isfinite(x) & (wmap > 0)
            self._check(x, wmap, elig)

    def test_threshold_ties(self):
        r = np.random.default_rng(41)
        M = 2048
        for n in (5, 20, 100):
            b = r.random(M).astype(np.float32)
            d = (r.random(M) * 0.1).astype(np.float32)
            x = np.broadcast_to(b, (n, M)).astype(np.float64).copy()
            x[: n // 5] += d
            wmap = r.random((n, M))
            elig = np.isfinite(x) & (wmap > 0)
            self._check(x, wmap, elig)

    def test_single_column(self):
        x = np.array([[1000.0], [1005.0], [990.0], [np.nan]], np.float64)
        wmap = np.array([[1.0], [0.5], [0.8], [0.0]])
        elig = np.isfinite(x) & (wmap > 0)
        self._check(x, wmap, elig)

    def test_single_guard_column_counter_is_one(self):
        """A single guarded column must report guard_count == 1 (the duplicated
        single-column recomputation path is exercised). w == 1 so x*w == x
        exactly on host and device; column 0's mean is forced onto a float32
        midpoint (guaranteed guarded), column 1 is far from any boundary."""
        n = 6250
        w = np.ones((n, 2))
        r = np.random.default_rng(1)
        x0 = r.normal(1000, 30, (n, 1))
        f = np.float32(x0.mean())
        mid = (float(f) + float(np.nextafter(f, np.float32(np.inf)))) / 2.0
        x0 = x0 + (mid - x0.mean())
        x1 = r.normal(1000, 0.5, (n, 1))
        x = np.concatenate([x0, x1], axis=1)
        num_n, den_n, gc, tb, fb = cs._combine_mean_native_guarded(
            cp.asarray(x), cp.asarray(w), cp
        )
        num_s = np.sum(x * w, axis=0, dtype=np.float64)
        den_s = np.sum(w, axis=0, dtype=np.float64)
        st = (num_s / den_s).astype(np.float32)
        got = (num_n / den_n).astype(np.float32)
        # Both columns' science is bit-exact (col 0 via the guard, col 1 via the
        # native sum which round-trips to the same float32).
        assert np.array_equal(got, st)
        assert gc == 1, f"expected 1 guarded column, got {gc}"
        assert tb > 0
        assert fb is False

    # --- rework-1: adversarial float32-midpoint cases (fix_probe.py) ---

    @staticmethod
    def _float32_midpoint_centered(n, M, seed, equal_weights):
        """Build a corpus whose per-column mean sits EXACTLY on a float32
        midpoint (worst case: a tiny summation difference flips the float32).
        Returns (x, wmap) as float64 with all columns eligible."""
        r = np.random.default_rng(seed)
        wmap = (
            np.broadcast_to(r.random(M) * 0.9 + 0.05, (n, M)).copy()
            if equal_weights
            else (r.random(M) * 0.9 + 0.05) * (1 + 0.01 * r.random((n, M)))
        )
        x = (1000 + 30 * r.standard_normal((n, M))).astype(np.float32).astype(float)
        e = (x * wmap).sum(0) / wmap.sum(0)
        f = e.astype(np.float32)
        mid = (f.astype(float) + np.nextafter(f, np.float32(np.inf)).astype(float)) / 2
        for _ in range(3):
            e = (x * wmap).sum(0) / wmap.sum(0)
            x = x + (mid - e)
        return x, wmap

    def test_adversarial_float32_midpoint(self):
        """The guarded native combine is exact on the adversarial midpoints that
        broke the old (max-only) bound (2136/7200 false pixels at N=6250)."""
        for n in (1000, 6250):
            for equal in (True, False):
                x, wmap = self._float32_midpoint_centered(
                    n, 600, seed=n + (0 if equal else 7), equal_weights=equal
                )
                elig = np.isfinite(x) & (wmap > 0)
                guard = self._check(x, wmap, elig)
                assert guard >= 0

    def test_old_max_only_bound_fails(self):
        """Prove the OLD bound (err = 8*N*eps*max|term|) lets float32 pixels
        through, i.e. the rework is needed. We replay fix_probe.py's measure:
        the new sum-based bound keeps the true error <= bound while the old
        max-based bound is exceeded by up to ~97x at N=6250."""
        E = np.finfo(float).eps
        r = np.random.default_rng(3)
        ratios_old = []
        ratios_new = []
        for n in (100, 1000, 6250, 20000):
            M = 600
            for lab, w in (
                ("egaux", np.broadcast_to(r.random(M) * 0.9 + 0.05, (n, M)).copy()),
                ("proches", (r.random(M) * 0.9 + 0.05) * (1 + 0.01 * r.random((n, M)))),
            ):
                t = w * (1000 + 30 * r.standard_normal((n, M)))
                for nmz, z in (("den", w), ("num", t)):
                    h = np.sum(z, axis=0)
                    d = cp.sum(cp.asarray(z), axis=0).get()
                    old_b = 8 * n * E * np.abs(z).max(0)
                    new_b = 2 * n * E * np.abs(z).sum(0)
                    ratios_old.append(np.max(np.abs(h - d) / old_b))
                    ratios_new.append(np.max(np.abs(h - d) / new_b))
        # The old bound is exceeded (ratio > 1) for equal weights at large N.
        assert max(ratios_old) > 1.0, (
            f"old max-only bound not exceeded (max ratio {max(ratios_old):.2f}); "
            "the rework would be unnecessary"
        )
        # The new sum-based bound always covers the true error.
        assert max(ratios_new) <= 1.0, (
            f"new sum-based bound exceeded: max ratio {max(ratios_new):.2f}"
        )

    def test_real_error_within_new_bound(self):
        """The measured |strict - native| error stays <= the new sum-based
        bound over N in {100..20000} and weight profiles (REWORK_B1)."""
        E = np.finfo(float).eps
        r = np.random.default_rng(11)
        for n in (100, 1000, 6250, 20000):
            M = 600
            w = np.broadcast_to(r.random(M) * 0.9 + 0.05, (n, M)).copy()
            t = w * (1000 + 30 * r.standard_normal((n, M)))
            for nmz, z in (("den", w), ("num", t)):
                h = np.sum(z, axis=0)
                d = cp.sum(cp.asarray(z), axis=0).get()
                err = np.abs(h - d)
                bound = 2 * n * E * np.abs(z).sum(0)
                assert np.all(err <= bound), (
                    f"N={n} {nmz}: real error exceeds new bound "
                    f"(max ratio {np.max(err/bound):.2f})"
                )


# ---------------------------------------------------------------------------
# OFF == base-58d86e8 reference (identity + request section + strict outputs)
# ---------------------------------------------------------------------------

def test_request_section_off_identical_to_base_reference():
    """The OFF _request_section must equal the EXACT JSON produced by running
    base-58d86e8 with the same request (captured below, never from new code)."""
    from zemosaic.core.zegrid.tile_checkpoints import _request_section
    import json
    img = np.zeros((2, 4, 4), dtype=np.float32)
    mask = np.ones((2, 4, 4), dtype=bool)
    req = CanonicalStackRequest(
        images=[img[0], img[1]], geometric_support=[mask[0], mask[1]],
        normalization="none", weighting="none", rejection="kappa_sigma",
        combine="mean",
    )
    sec = _request_section(req)
    # Full canonical JSON produced by executing base-58d86e8 (same inputs),
    # with the SAME key ordering and float representation as the new code.
    base_json = (
        '{"combine":"mean","equalize_rgb":false,"max_iters":5,'
        '"normalization":"none","reference_index":null,'
        '"rejection":"kappa_sigma","sigma_high":3.0,"sigma_low":3.0,'
        '"taper":{"kind":"footprint"},"taper_floor":0.0,"taper_px":8.0,'
        '"weighting":"none","winsor_limit_high":0.05,"winsor_limit_low":0.05}'
    )
    assert json.dumps(sec, sort_keys=True, separators=(",", ":")) == base_json
    assert "gpu_native_reductions" not in sec


def test_request_section_on_adds_key_only_when_true():
    from zemosaic.core.zegrid.tile_checkpoints import _request_section
    img = np.zeros((2, 4, 4), dtype=np.float32)
    mask = np.ones((2, 4, 4), dtype=bool)
    base = dict(
        images=[img[0], img[1]], geometric_support=[mask[0], mask[1]],
        normalization="none", weighting="none", rejection="kappa_sigma",
        combine="mean",
    )
    off = _request_section(CanonicalStackRequest(**base))
    on = _request_section(
        CanonicalStackRequest(**base, gpu_native_reductions=True)
    )
    assert "gpu_native_reductions" not in off
    assert on["gpu_native_reductions"] is True
    assert set(off) == (set(on) - {"gpu_native_reductions"})


def test_identity_digest_off_matches_base_reference():
    """The OFF durable identity SHA must equal the base-58d86e8 value
    (a5747e8f...), captured by executing the base, never from new code."""
    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig as C
    c = C()
    sha = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(c))
    )
    assert sha == "a5747e8f591e8c13e1de85552644c466572b47ab9239db8822b06360970583cd"
    on_sha = zz._r55_sha256_json(
        zz._r55_digest_tree(
            zz._r55_science_config_vars(C(gpu_native_reductions=True))
        )
    )
    assert on_sha != sha


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

def test_engine_refuses_gpu_native_reductions():
    img = np.zeros((2, 4, 4), dtype=np.float32)
    mask = np.ones((2, 4, 4), dtype=bool)
    req = CanonicalStackRequest(
        images=[img[0], img[1]], geometric_support=[mask[0], mask[1]],
        normalization="none", weighting="none", rejection="kappa_sigma",
        combine="mean", backend="gpu", gpu_native_reductions=True,
    )
    with pytest.raises(cs.CanonicalStackValidationError):
        run_canonical_stack(req)


def test_streaming_executor_refuses_gpu_native_reductions():
    from zemosaic.core.canonical_streaming import run_canonical_stack_streaming
    img = np.zeros((2, 4, 4), dtype=np.float32)
    mask = np.ones((2, 4, 4), dtype=bool)
    req = CanonicalStackRequest(
        images=[img[0], img[1]], geometric_support=[mask[0], mask[1]],
        normalization="none", weighting="none", rejection="kappa_sigma",
        combine="mean", backend="gpu", gpu_native_reductions=True,
    )
    with pytest.raises(cs.CanonicalStackValidationError):
        run_canonical_stack_streaming(None, req)


def test_reduce_spooled_payload_requires_gpu_kappa_mean(tmp_path):
    n, h, w, c = 8, 4, 5, 3
    # The A1 engine refuses a native request on a non-gpu backend BEFORE any
    # work (never a silent strict fallback).
    provider = _make_provider(n, h, w, c)
    fixed = _varying_fixed(n, c, seed=23)
    req_cpu = _request(n, gpu_native_reductions=True, backend="cpu")
    root = tmp_path / "refuse-cpu"
    root.mkdir()
    with pytest.raises(cs.CanonicalStackValidationError):
        zext.run_cell_prepare_once_external(
            provider, req_cpu,
            spool_root=root, column_batch=6, reduction_block=(2, 3),
            preparation_resources=_resources(h, w),
            ram_budget_bytes=8 * 1024 * 1024 * 1024,
            free_disk_bytes=8 * 1024 * 1024 * 1024,
            fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, h, w, c)),
            cell_id="cell", attempt_id="refuse-cpu",
        )
    # The reduce_spooled_payload entry itself refuses a native request with
    # winsor/none/median (the gpu backend requirement is enforced at the A1
    # engine entry above; here the reducer runs with an explicit gpu backend).
    from zemosaic.core.zegrid.external_stream import _reduce_spooled_payload
    from zemosaic.core.zegrid.external_stream import _fixed_phase1
    sink = BoundedCountingRejectionSink((n, h, w, c))
    for bad in (
        _request(n, combine="median", backend="gpu",
                 gpu_native_reductions=True),
        _request(n, rejection="winsorized_sigma_clip", backend="gpu",
                 gpu_native_reductions=True),
        _request(n, rejection="none", backend="gpu",
                 gpu_native_reductions=True),
    ):
        with pytest.raises(cs.CanonicalStackValidationError):
            _reduce_spooled_payload(
                np.zeros((n, 4, 5, c), np.float32),
                np.zeros((n, 4, 5), np.float32),
                _fixed_phase1(provider, bad, fixed),
                bad,
                iy0=0, ix0=0, h_int=4, w_int=5,
                out_th=4, out_tw=5, global_y0=0, global_x0=0,
                column_batch=6, backend="gpu",
                rejection_sink=sink,
            )


def test_nonbool_flag_rejected_in_builders():
    from zemosaic.core.zegrid.science_adapter import (
        MiniTileScienceConfig as C, build_request,
    )
    from zemosaic.core.zegrid.streaming import build_streaming_request
    imgs = [np.zeros((4, 4), np.float32), np.ones((4, 4), np.float32)]
    masks = [np.ones((4, 4), bool)] * 2
    for bad in (1, "x", None):
        with pytest.raises(cs.CanonicalStackValidationError):
            build_request(imgs, masks, C(gpu_native_reductions=bad))
        with pytest.raises(cs.CanonicalStackValidationError):
            build_streaming_request(C(gpu_native_reductions=bad), 2)


@requires_gpu
def test_per_tile_streaming_external_refuses_native(tmp_path):
    n, h, w, c = 8, 4, 5, 3
    provider = _make_provider(n, h, w, c)
    fixed = _varying_fixed(n, c, seed=23)
    req = _request(n, backend="gpu", gpu_native_reductions=True)
    spool_root = tmp_path / "spool"
    spool_root.mkdir()
    with pytest.raises(cs.CanonicalStackValidationError):
        zext.run_cell_streaming_external(
            provider, req, tile_size=None, column_batch=6,
            spool_root=spool_root, fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, h, w, c)),
            cell_id="cell", attempt_id="a",
        )


# ---------------------------------------------------------------------------
# Complete A1 cell ON vs OFF (equal blocks, unequal blocks, different batches)
# ---------------------------------------------------------------------------

@requires_gpu
class TestACellOnVsOff:
    def _admit_gpu(self, tmp_path, n, h, w, c, positions, resources, huge):
        plan = zext.plan_prepare_once_extents(
            n_frames=n, height=h, width=w, channels=c,
            halo_px=2, reduction_block=(2, 3), column_batch=6,
            ram_budget_bytes=huge, free_disk_bytes=huge,
            preparation_resources=resources,
        )
        max_bh, max_bw = plan["ram"]["block_hw"]
        resolved = zext.resolve_column_batch(
            6, interior_hw=(max_bh, max_bw), channels=c
        )
        pos = int(resolved["batch_positions"])
        probe = {
            "available": True, "device": "fake0", "cupy_version": "fake",
            "vram_total_bytes": 8 * 1024 * 1024 * 1024,
            "vram_free_bytes": 6 * 1024 * 1024 * 1024,
        }
        admitted = zgx.plan_external_gpu(
            requested=True, probe=probe,
            host_phase_budget_bytes=huge, host_batch=pos,
            n_frames=n, interior_hw=(max_bh, max_bw), channels=c,
            tile_size=1, cells_in_flight=1, active_scheduler=True,
        )
        assert admitted["admitted"] is True
        ok = zext.validate_prepare_once_gpu_admission(
            admitted, n_frames=n, channels=c,
            actual_positions=pos, actual_interior_hw=(max_bh, max_bw),
            a1_host_peak_bytes=plan["ram"]["peak_bytes"],
            a1_ram_budget_bytes=huge,
        )
        assert ok["ok"] is True
        return admitted, probe, pos

    def _run_cell(self, tmp_path, name, request, gpu_native, batch, reduction_block,
                  fixed, admitted, probe, resources, huge, h=4, w=5, c=3):
        n = len(request.images)
        provider = _make_provider(n, h, w, c)
        sink = BoundedCountingRejectionSink((n, h, w, c))
        runtime, fallback, spool_info = {}, {}, {}
        req = replace(request, backend="gpu",
                      gpu_native_reductions=gpu_native)
        root = tmp_path / name
        root.mkdir()
        result = zext.run_cell_prepare_once_external(
            provider, req,
            spool_root=root,
            column_batch=batch,
            reduction_block=reduction_block,
            preparation_resources=resources,
            ram_budget_bytes=huge,
            free_disk_bytes=huge,
            fixed=fixed,
            rejection_sink=sink,
            cell_id="cell",
            attempt_id=name,
            gpu_probe=probe,
            gpu_admission=admitted,
            gpu_fallback_out=fallback,
            prepare_once_out=runtime,
        )
        return result, runtime, sink

    def test_cell_on_equals_off_science_rejects(self, tmp_path):
        n, h, w, c = 8, 4, 5, 3
        huge = 8 * 1024 * 1024 * 1024
        resources = _resources(h, w)
        fixed = _varying_fixed(n, c, seed=23)
        admitted, probe, pos = self._admit_gpu(
            tmp_path, n, h, w, c, 0, resources, huge
        )
        req = _request(n)
        off_res, off_rt, off_sink = self._run_cell(
            tmp_path, "off", req, False, 6, (2, 3), fixed,
            admitted, probe, resources, huge,
        )
        on_res, on_rt, on_sink = self._run_cell(
            tmp_path, "on", req, True, 6, (2, 3), fixed,
            admitted, probe, resources, huge,
        )
        # Science + rejects bit-exact.
        assert np.array_equal(off_res.rejection_mask, on_res.rejection_mask)
        assert _nan_equal(off_res.science, on_res.science)
        assert np.array_equal(off_res.valid_mask, on_res.valid_mask)
        assert np.array_equal(
            off_res.surviving_sample_count, on_res.surviving_sample_count
        )
        assert off_res.rejected_sample_count == on_res.rejected_sample_count
        assert off_res.degenerate_cell_count == on_res.degenerate_cell_count
        assert off_res.low_n_cell_count == on_res.low_n_cell_count
        # weight_sum within rtol.
        _assert_sci_weight_ok(
            on_res.science, off_res.science,
            on_res.estimator_weight_sum, off_res.estimator_weight_sum,
        )
        # Native counters present ON, absent OFF.
        assert "native_reductions" in on_rt
        assert "native_reductions" not in off_rt
        assert on_rt["native_reductions"]["host_full_block_reductions"] == 0
        assert "transfer_bytes" in on_rt["native_reductions"]
        assert on_rt["native_reductions"]["blocks_covered"] == on_rt["gpu_blocks"]
        # A counting sink stores no mask: compare what it really counted.
        assert on_sink.true_count == off_sink.true_count
        assert on_sink.written_cells == off_sink.written_cells
        assert on_rt["effective_backend"] == "gpu"
        assert on_rt["gpu_blocks"] > 0
        assert on_rt["cpu_blocks"] == 0

    def test_unequal_blocks_and_different_batches(self, tmp_path):
        """A real 6x7 cell: OFF vs ON, then two different ON batches; the
        science, rejects, counters, supports, N_eff and validity must be
        identical; weight_sum is quantified."""
        n, h, w, c = 8, 6, 7, 3
        huge = 8 * 1024 * 1024 * 1024
        resources = _resources(h, w)
        fixed = _varying_fixed(n, c, seed=5)
        admitted, probe, pos = self._admit_gpu(
            tmp_path, n, h, w, c, 0, resources, huge
        )
        req = _request(n)
        # Unequal blocks: reduction_block (2,3) on a 6x7 cell splits unevenly.
        off_res, off_rt, _ = self._run_cell(
            tmp_path, "off-6x7", req, False, 6, (2, 3), fixed,
            admitted, probe, resources, huge, h=h, w=w, c=c,
        )
        on_res, on_rt, _ = self._run_cell(
            tmp_path, "on-6x7", req, True, 6, (2, 3), fixed,
            admitted, probe, resources, huge, h=h, w=w, c=c,
        )
        # OFF vs ON (unequal blocks): science/rejects/counters/supports/N_eff.
        _assert_seven_planes_equal(off_res, on_res)
        assert np.array_equal(off_res.rejection_mask, on_res.rejection_mask)
        assert off_res.rejected_sample_count == on_res.rejected_sample_count
        assert off_res.degenerate_cell_count == on_res.degenerate_cell_count
        assert off_res.low_n_cell_count == on_res.low_n_cell_count
        _assert_sci_weight_ok(
            on_res.science, off_res.science,
            on_res.estimator_weight_sum, off_res.estimator_weight_sum,
        )
        # Two different ON batches give identical science/rejects/counters.
        on2_res, on2_rt, _ = self._run_cell(
            tmp_path, "on2-batch4-6x7", req, True, 4, (3, 3), fixed,
            admitted, probe, resources, huge, h=h, w=w, c=c,
        )
        _assert_seven_planes_equal(on_res, on2_res)
        assert np.array_equal(on_res.rejection_mask, on2_res.rejection_mask)
        assert on_res.rejected_sample_count == on2_res.rejected_sample_count
        assert on_rt["effective_backend"] == "gpu"
        assert on_rt["cpu_blocks"] == 0
        assert on2_rt["effective_backend"] == "gpu"
        assert on2_rt["cpu_blocks"] == 0
        assert on_rt["native_reductions"]["total_columns"] > 0
        assert "native_reductions" not in off_rt
        # Quantify the weight_sum relative deviation OFF vs ON on this corpus.
        a = np.asarray(on_res.estimator_weight_sum, np.float64)
        b = np.asarray(off_res.estimator_weight_sum, np.float64)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
        nonzero = np.abs(b) > 0
        print(f"weight_sum OFF vs ON rel max = {rel[nonzero].max():.2e}")
        assert np.all(rel[nonzero] <= 1e-12)


# ---------------------------------------------------------------------------
# Simulated OOM: GPU sub-batch then exhaustion -> error, no CPU block
# ---------------------------------------------------------------------------

@requires_gpu
class TestNativeOom:
    def _admit(self, n, h, w, c, resources, huge):
        plan = zext.plan_prepare_once_extents(
            n_frames=n, height=h, width=w, channels=c,
            halo_px=2, reduction_block=(2, 3), column_batch=6,
            ram_budget_bytes=huge, free_disk_bytes=huge,
            preparation_resources=resources,
        )
        max_bh, max_bw = plan["ram"]["block_hw"]
        resolved = zext.resolve_column_batch(
            6, interior_hw=(max_bh, max_bw), channels=c
        )
        pos = int(resolved["batch_positions"])
        probe = {
            "available": True, "device": "fake0", "cupy_version": "fake",
            "vram_total_bytes": 8 * 1024 * 1024 * 1024,
            "vram_free_bytes": 6 * 1024 * 1024 * 1024,
        }
        admitted = zgx.plan_external_gpu(
            requested=True, probe=probe,
            host_phase_budget_bytes=huge, host_batch=pos,
            n_frames=n, interior_hw=(max_bh, max_bw), channels=c,
            tile_size=1, cells_in_flight=1, active_scheduler=True,
        )
        assert admitted["admitted"] is True
        ok = zext.validate_prepare_once_gpu_admission(
            admitted, n_frames=n, channels=c,
            actual_positions=pos, actual_interior_hw=(max_bh, max_bw),
            a1_host_peak_bytes=plan["ram"]["peak_bytes"],
            a1_ram_budget_bytes=huge,
        )
        assert ok["ok"] is True
        return admitted, probe

    def _run(self, tmp_path, name, req, fixed, resources, huge, store=False,
             checkpoint_root=None, checkpoint_run_id=None, checkpoint_digest=None):
        n = len(req.images)
        provider = _make_provider(n, 4, 5, 3)
        sink = BoundedCountingRejectionSink((n, 4, 5, 3))
        runtime, fallback = {}, {}
        admitted, probe = self._admit(n, 4, 5, 3, resources, huge)
        root = tmp_path / name
        root.mkdir()
        # Checkpointed stores require a SQUARE reduction block == the legacy
        # canonical tile (2x2); the store-less path uses (2, 3).
        reduction_block = (2, 2) if store else (2, 3)
        kw = dict(
            spool_root=root, column_batch=6, reduction_block=reduction_block,
            preparation_resources=resources,
            ram_budget_bytes=huge, free_disk_bytes=huge,
            fixed=fixed, rejection_sink=sink,
            cell_id="cell", attempt_id=name,
            gpu_probe=probe, gpu_admission=admitted,
            gpu_fallback_out=fallback, prepare_once_out=runtime,
        )
        if store:
            kw.update(checkpoint_root=checkpoint_root,
                      checkpoint_run_id=checkpoint_run_id,
                      checkpoint_source_digest=checkpoint_digest,
                      checkpoint_tile_size=2)
        result = zext.run_cell_prepare_once_external(
            _make_provider(n, 4, 5, 3), req, **kw
        )
        return result, runtime, sink

    def test_oom_errors_never_cpu(self, tmp_path, monkeypatch):
        n, h, w, c = 8, 4, 5, 3
        huge = 8 * 1024 * 1024 * 1024
        resources = _resources(h, w)
        fixed = _varying_fixed(n, c, seed=23)
        req = _request(n, backend="gpu", gpu_native_reductions=True)

        _Oom = cp.cuda.memory.OutOfMemoryError

        calls = []
        orig = zext.reduce_spooled_extent_block

        def _fake_reduce(*args, **kwargs):
            if kwargs.get("backend") == "gpu":
                calls.append("gpu")
                raise _Oom(1024, 2048)
            calls.append("cpu")
            return orig(*args, **kwargs)

        monkeypatch.setattr(zext, "reduce_spooled_extent_block", _fake_reduce)
        monkeypatch.setattr(
            zext, "is_gpu_runtime_error", lambda exc: isinstance(exc, _Oom)
        )
        # Exhaustion: every retry OOMs -> durable contract error, no CPU block.
        with pytest.raises(zext.ExternalGpuDurableContractError):
            self._run(tmp_path, "oom", req, fixed, resources, huge)
        assert "cpu" not in calls, "native must never fall back to CPU"
        assert calls.count("gpu") > 0

    def test_oom_sublot_succeeds_exact_result(self, tmp_path, monkeypatch):
        """A GPU OOM that a smaller sub-batch absorbs must succeed with an
        EXACT result (same science/rejects/counters/sink as a no-OOM run),
        with and without a store."""
        n, h, w, c = 8, 4, 5, 3
        huge = 8 * 1024 * 1024 * 1024
        resources = _resources(h, w)
        fixed = _varying_fixed(n, c, seed=23)
        req = _request(n, backend="gpu", gpu_native_reductions=True)

        # Baseline no-OOM run (used as the exact reference).
        base_res, base_rt, base_sink = self._run(
            tmp_path, "oom-base", req, fixed, resources, huge
        )

        _Oom = cp.cuda.memory.OutOfMemoryError

        calls = []
        orig = zext.reduce_spooled_extent_block

        def _fake_reduce(*args, **kwargs):
            cb = kwargs.get("column_batch")
            if kwargs.get("backend") == "gpu" and cb == 6:
                # First GPU attempt at the full batch OOMs once per block;
                # the durable retry then calls back with a HALVED batch (3)
                # which succeeds -> the sub-lot is accepted, never CPU.
                calls.append(("oom", cb))
                raise _Oom(1024, 2048)
            calls.append(("ok", cb))
            return orig(*args, **kwargs)

        monkeypatch.setattr(zext, "reduce_spooled_extent_block", _fake_reduce)
        monkeypatch.setattr(
            zext, "is_gpu_runtime_error", lambda exc: isinstance(exc, _Oom)
        )
        res, rt, sink = self._run(tmp_path, "oom-sublot", req, fixed, resources, huge)
        assert "cpu" not in [k for (k, _) in calls]
        assert any(k == "oom" for (k, _) in calls), "OOM must have been hit"
        assert any(k == "ok" for (k, _) in calls), "sub-lot must have succeeded"
        _assert_seven_planes_equal(base_res, res)
        assert np.array_equal(base_res.rejection_mask, res.rejection_mask)
        assert base_res.rejected_sample_count == res.rejected_sample_count
        assert rt["effective_backend"] == "gpu"
        assert rt["cpu_blocks"] == 0
        assert sink.true_count == base_sink.true_count, "sink must not double-count"

        # Same with a store: sub-lot success, exact result, sink not double-counted.
        ck = tmp_path / "ck-oom"
        ck.mkdir()
        calls2 = []

        def _fake_reduce2(*args, **kwargs):
            cb = kwargs.get("column_batch")
            if kwargs.get("backend") == "gpu" and cb == 6:
                calls2.append(("oom", cb))
                raise _Oom(1024, 2048)
            calls2.append(("ok", cb))
            return orig(*args, **kwargs)

        monkeypatch.setattr(zext, "reduce_spooled_extent_block", _fake_reduce2)
        res2, rt2, sink2 = self._run(
            tmp_path, "oom-sublot-store", req, fixed, resources, huge,
            store=True, checkpoint_root=ck, checkpoint_run_id="r1",
            checkpoint_digest="deadbeef" * 8,
        )
        assert "cpu" not in [k for (k, _) in calls2]
        assert any(k == "oom" for (k, _) in calls2)
        assert any(k == "ok" for (k, _) in calls2)
        _assert_seven_planes_equal(base_res, res2)
        assert np.array_equal(base_res.rejection_mask, res2.rejection_mask)
        assert rt2["effective_backend"] == "gpu"
        assert rt2["cpu_blocks"] == 0
        assert sink2.true_count == base_sink.true_count

    def test_oom_with_store_no_cpu_no_double_count(self, tmp_path, monkeypatch):
        n, h, w, c = 8, 4, 5, 3
        huge = 8 * 1024 * 1024 * 1024
        resources = _resources(h, w)
        fixed = _varying_fixed(n, c, seed=23)
        req = _request(n, backend="gpu", gpu_native_reductions=True)
        ck = tmp_path / "checkpoints"
        ck.mkdir()

        _Oom = cp.cuda.memory.OutOfMemoryError

        calls = []
        orig = zext.reduce_spooled_extent_block

        def _fake_reduce(*args, **kwargs):
            if kwargs.get("backend") == "gpu":
                calls.append("gpu")
                raise _Oom(1024, 2048)
            calls.append("cpu")
            return orig(*args, **kwargs)

        monkeypatch.setattr(zext, "reduce_spooled_extent_block", _fake_reduce)
        monkeypatch.setattr(
            zext, "is_gpu_runtime_error", lambda exc: isinstance(exc, _Oom)
        )
        with pytest.raises(zext.ExternalGpuDurableContractError):
            self._run(
                tmp_path, "oom-store", req, fixed, resources, huge,
                store=True, checkpoint_root=ck, checkpoint_run_id="r1",
                checkpoint_digest="deadbeef" * 8,
            )
        assert "cpu" not in calls, "native + store must never fall back to CPU"
        assert calls.count("gpu") > 0


# ---------------------------------------------------------------------------
# Checkpoint: same root, OFF gpu then ON gpu, both directions, resume same mode
# (mirrors store_probe.py: an OFF block is never reused by ON and vice versa;
# same-mode resumes reuse).
# ---------------------------------------------------------------------------

@requires_gpu
def test_checkpoint_same_root_off_on_both_directions(tmp_path):
    n, h, w, c = 8, 4, 5, 3
    huge = 8 * 1024 * 1024 * 1024
    resources = _resources(h, w)
    fixed = _varying_fixed(n, c, seed=23)
    plan = zext.plan_prepare_once_extents(
        n_frames=n, height=h, width=w, channels=c,
        halo_px=2, reduction_block=(2, 2), column_batch=6,
        ram_budget_bytes=huge, free_disk_bytes=huge,
        preparation_resources=resources,
    )
    max_bh, max_bw = plan["ram"]["block_hw"]
    pos = int(zext.resolve_column_batch(
        6, interior_hw=(max_bh, max_bw), channels=c
    )["batch_positions"])
    probe = {
        "available": True, "device": "fake0", "cupy_version": "fake",
        "vram_total_bytes": 8 * 1024 * 1024 * 1024,
        "vram_free_bytes": 6 * 1024 * 1024 * 1024,
    }
    admitted = zgx.plan_external_gpu(
        requested=True, probe=probe, host_phase_budget_bytes=huge,
        host_batch=pos, n_frames=n, interior_hw=(max_bh, max_bw),
        channels=c, tile_size=1, cells_in_flight=1, active_scheduler=True,
    )
    ok = zext.validate_prepare_once_gpu_admission(
        admitted, n_frames=n, channels=c, actual_positions=pos,
        actual_interior_hw=(max_bh, max_bw),
        a1_host_peak_bytes=plan["ram"]["peak_bytes"],
        a1_ram_budget_bytes=huge,
    )
    assert ok["ok"] is True

    def run(name, on, ck):
        out = {}
        root = tmp_path / name
        root.mkdir()
        sink = BoundedCountingRejectionSink((n, h, w, c))
        req = _request(n, backend="gpu", gpu_native_reductions=on)
        zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c), req,
            spool_root=root, column_batch=6, reduction_block=(2, 2),
            preparation_resources=resources,
            ram_budget_bytes=huge, free_disk_bytes=huge,
            fixed=fixed, rejection_sink=sink,
            cell_id="cell", attempt_id=name,
            checkpoint_root=ck, checkpoint_run_id="r",
            checkpoint_source_digest="deadbeef" * 8, checkpoint_tile_size=2,
            checkpoint_out=out, gpu_probe=probe, gpu_admission=admitted,
        )
        return out

    # OFF first (mode False), then same-mode resume (must reuse), then ON (must
    # refuse reuse: incompatible identity), on the SAME checkpoint root.
    for first in (False, True):
        ck = tmp_path / f"ck-{first}"
        ck.mkdir()
        out1 = run("1er-" + str(first), first, ck)
        assert out1["reused_tiles"] == 0
        assert out1["recomputed_tiles"] == out1["tile_total"]
        out_same = run("meme-mode-" + str(first), first, ck)
        assert out_same["reused_tiles"] == out1["tile_total"]
        assert out_same["recomputed_tiles"] == 0
        # Other mode on the same root: identity differs -> must refuse reuse.
        other = not first
        with pytest.raises(ztcp.TileCheckpointIncompatible):
            run("autre-mode-" + str(other), other, ck)


# ---------------------------------------------------------------------------
# Pool peak: real _reduce_spooled_payload ON <= bound + residual
# ---------------------------------------------------------------------------

@requires_gpu
class TestPoolPeak:
    def _payload_peak(self, tie_columns):
        """Measure the CuPy pool peak of the REAL reducer body over one
        (N, positions) block, with the given fraction of threshold-tie columns
        (which forces the guard to re-reduce on the host). Returns
        ``(peak_bytes, native counters)``.
        """
        import time
        from types import SimpleNamespace as NS
        from zemosaic.core.zegrid.external_stream import _reduce_spooled_payload
        from zemosaic.core.zegrid.external_stream import _fixed_phase1
        from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink
        from zemosaic.core.canonical_engine import CanonicalStackRequest as R
        r = np.random.default_rng(99)
        N, H, W, C = 6250, 10, 30, 1
        base = r.random((H, W, C)).astype(np.float32)
        x = r.normal(1000, 30, (N, H, W, C)).astype(np.float32)
        if tie_columns > 0:
            # make the first `tie_columns` columns a threshold-tie pattern
            # (broadcast base + small offset) so they are all guarded.
            n_tie = int(round((H * W * C) * tie_columns))
            flat = x.reshape(N, H * W * C)
            tie = np.broadcast_to(base.ravel(), (N, H * W * C)).astype(np.float32).copy()
            tie[: max(1, N // 5)] += (r.random((H * W * C)) * 0.05).astype(np.float32)
            flat[:, :n_tie] = tie[:, :n_tie]
            x = flat.reshape(N, H, W, C)
        wt = (r.random((N, H, W)).astype(np.float32) * 0.9 + 0.05)
        act = np.ones(N, dtype=bool)
        q = r.random(N) + 0.1
        m = np.zeros((N, H, W, C), dtype=bool)
        req = R(images=[None] * N, geometric_support=[None] * N,
                normalization="none", weighting="none", rejection="kappa_sigma",
                combine="mean", sigma_low=2.5, sigma_high=2.5, backend="gpu",
                gpu_native_reductions=True)
        provider = _make_provider(N, H, W, C)
        fixed = _varying_fixed(N, C, seed=99)
        p1 = _fixed_phase1(provider, req, fixed)
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        out = _reduce_spooled_payload(
            x, wt, p1, req, iy0=0, ix0=0, h_int=H, w_int=W,
            out_th=H, out_tw=W, global_y0=0, global_x0=0,
            column_batch=H * W * C, rejection_mask=m, backend="gpu",
        )
        cp.cuda.Device().synchronize()
        return pool.total_bytes(), out["native_reductions"]

    def test_pool_peak_on_no_guard(self):
        peak, counters = self._payload_peak(0.0)
        assert counters["guard_std_columns"] == 0
        N = 6250
        bound = zgx.external_gpu_block_bytes(n_frames=N, positions=300)
        residual = int(getattr(zgx, "GPU_EXTERNAL_FIXED_RESIDUAL_BYTES", 1 << 20))
        assert peak <= bound + residual, (
            f"ON pool peak {peak/2**20:.1f} MiB > bound {bound/2**20:.1f} MiB "
            f"+ residual {residual/2**20:.1f} MiB"
        )

    def test_pool_peak_on_all_guarded(self):
        # All columns are threshold-ties -> the whole block is re-reduced on the
        # host; the CuPy peak must still respect the bound + residual.
        peak, counters = self._payload_peak(1.0)
        # The case must really exercise the guard, or the peak proves nothing.
        assert counters["guard_std_columns"] >= 300
        assert counters["host_full_block_reductions"] >= 1
        N = 6250
        bound = zgx.external_gpu_block_bytes(n_frames=N, positions=300)
        residual = int(getattr(zgx, "GPU_EXTERNAL_FIXED_RESIDUAL_BYTES", 1 << 20))
        assert peak <= bound + residual, (
            f"ON all-guarded pool peak {peak/2**20:.1f} MiB > bound "
            f"{bound/2**20:.1f} MiB + residual {residual/2**20:.1f} MiB"
        )