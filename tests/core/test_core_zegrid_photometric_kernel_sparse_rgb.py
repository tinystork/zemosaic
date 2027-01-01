"""KERNEL — sparse-RGB fast path of measure_pair_observation.

Pins bit-exact parity of the cache-shaped fast path (plain native float32
HxWx3 stacks with a matching plain 2D boolean mask) against the frozen
original float64-promoting arithmetic, plus the generic fallback, input
immutability and exception-path cleanup.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from astropy.stats import sigma_clipped_stats

import zemosaic.core.zegrid.photometric_pair_kernel as kernel
from zemosaic.core.zegrid.photometric_pair_kernel import (
    measure_pair_observation,
)


def _frozen_observation(u_data, v_data, common, n_common):
    """Frozen copy of the original float64-promoting kernel math."""
    u_crop = np.asarray(u_data, dtype=np.float64)
    v_crop = np.asarray(v_data, dtype=np.float64)
    delta = np.empty(3, dtype=np.float64)
    w = np.empty(3, dtype=np.float64)
    stds = np.empty(3, dtype=np.float64)
    ok = True
    for c in range(3):
        diff = (u_crop[common, c] - v_crop[common, c]).astype(np.float64)
        mean, _med, std = sigma_clipped_stats(
            diff, sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
        )
        if not (np.isfinite(mean) and np.isfinite(std)):
            ok = False
            break
        delta[c] = float(mean)
        stds[c] = float(std)
        w[c] = float(n_common) / max(float(std) ** 2, 1.0e-6)
    if not ok:
        return None
    return delta, w, float(np.mean(stds * stds))


def _signature(out):
    if out is None:
        return None
    delta, w, edge_var = out
    return (delta.tobytes(), w.tobytes(), np.float64(edge_var).tobytes())


def _assert_parity(u_data, v_data, common, n_common=None):
    if n_common is None:
        n_common = int(np.count_nonzero(common))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _frozen_observation(u_data, v_data, common, n_common)
        got = measure_pair_observation(u_data, v_data, common, n_common)
    assert _signature(got) == _signature(expected)
    return got


# ---------------------------------------------------------------------------
# Fast-path eligibility
# ---------------------------------------------------------------------------

def test_fast_path_eligible_for_exact_cache_shapes ():
    u = np.zeros((4, 5, 3), dtype=np.float32)
    v = np.zeros((4, 5, 3), dtype=np.float32)
    m = np.zeros((4, 5), dtype=bool)
    assert kernel._sparse_rgb_mask_eligible(u, v, m)
    # Non-contiguous views are still plain float32 stacks.
    assert kernel._sparse_rgb_mask_eligible(u[::-1, ::2], v[::-1, ::2], m[::-1, ::2])


def test_fast_path_rejects_nonqualifying_inputs():
    u32 = np.zeros((4, 5, 3), dtype=np.float32)
    v32 = np.zeros((4, 5, 3), dtype=np.float32)
    u64 = np.zeros((4, 5, 3), dtype=np.float64)
    m = np.zeros((4, 5), dtype=bool)
    assert not kernel._sparse_rgb_mask_eligible(u64, u64, m)
    assert not kernel._sparse_rgb_mask_eligible(u32, v32, m.astype(np.uint8))
    assert not kernel._sparse_rgb_mask_eligible(u32, v32, m[:, ::2])
    assert not kernel._sparse_rgb_mask_eligible(u32[..., :2], v32[..., :2], m)
    assert not kernel._sparse_rgb_mask_eligible(u32, u32.T, m)

    class _Sub(np.ndarray):
        pass

    sub = u32.view(_Sub)
    assert not kernel._sparse_rgb_mask_eligible(sub, v32, m)
    assert not kernel._sparse_rgb_mask_eligible(u32.tolist(), v32.tolist(), m.tolist())


# ---------------------------------------------------------------------------
# Bit-exact parity (fast path and generic fallback)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("density", [0.0, 0.03, 0.50, 0.96, 1.0])
def test_bitwise_parity_fast_path_dense_and_sparse(density):
    rng = np.random.default_rng(20270101)
    u = rng.normal(118, 5, (73, 91, 3)).astype(np.float32)
    v = rng.normal(115, 6, u.shape).astype(np.float32)
    m = rng.random(u.shape[:2]) < density
    got = _assert_parity(u, v, m)
    if density == 0.0:
        assert got is None  # empty diff -> non-finite stats, same as original
    else:
        assert got is not None


def test_bitwise_parity_sensitive_values():
    rng = np.random.default_rng(20270102)
    u = rng.normal(118, 5, (37, 53, 3)).astype(np.float32)
    v = rng.normal(115, 6, u.shape).astype(np.float32)
    # Touching representable edges: NaN/inf, tiny subnormals, large ADU.
    u[::5] = np.nan
    v[1::9] = np.inf
    u[3::7, 2::5, :] = np.float32(1e-40)
    v[::11, ::3, :] = 65535.0
    u[::13] = -0.0
    m = rng.random(u.shape[:2]) < 0.7
    for case_m in (m, np.ones_like(m), np.zeros_like(m)):
        _assert_parity(u, v, case_m)


def test_bitwise_parity_noncontiguous_views():
    rng = np.random.default_rng(20270103)
    u = rng.normal(1100, 12, (41, 59, 3)).astype(np.float32)
    v = rng.normal(1091, 16, u.shape).astype(np.float32)
    m = rng.random(u.shape[:2]) < 0.8
    u[::17, ::5, :] = 60000.0
    v[~m] = np.nan

    uv = u[::-1, ::2]
    vv = v[::-1, ::2]
    mv = m[::-1, ::2]
    assert not uv.flags.c_contiguous
    assert kernel._sparse_rgb_mask_eligible(uv, vv, mv)
    _assert_parity(uv, vv, mv)


def test_generic_fallback_uses_original_math():
    rng = np.random.default_rng(20270104)
    u = rng.normal(118, 5, (23, 31, 3)).astype(np.float64)
    v = rng.normal(115, 6, u.shape).astype(np.float64)
    m = rng.random(u.shape[:2]) < 0.6
    assert not kernel._sparse_rgb_mask_eligible(u, v, m)
    _assert_parity(u, v, m)

    # Integer stack also falls back and still matches the frozen math.
    ui = rng.integers(0, 5000, (23, 31, 3))
    vi = rng.integers(0, 5000, (23, 31, 3))
    assert not kernel._sparse_rgb_mask_eligible(ui, vi, m)
    _assert_parity(ui, vi, m)


def test_inputs_are_not_mutated():
    rng = np.random.default_rng(20270105)
    u = rng.normal(118, 5, (33, 47, 3)).astype(np.float32)
    v = rng.normal(115, 6, u.shape).astype(np.float32)
    m = rng.random(u.shape[:2]) < 0.75
    u[::5] = np.nan
    v[0, 0, 1] = np.inf
    u_before = u.tobytes()
    v_before = v.tobytes()
    m_before = m.tobytes()
    measure_pair_observation(u, v, m, int(m.sum()))
    assert u.tobytes() == u_before
    assert v.tobytes() == v_before
    assert m.tobytes() == m_before


def test_n_common_is_used_verbatim():
    rng = np.random.default_rng(20270106)
    u = rng.normal(118, 5, (19, 29, 3)).astype(np.float32)
    v = rng.normal(115, 6, u.shape).astype(np.float32)
    m = rng.random(u.shape[:2]) < 0.5
    # Deliberately pass a different n_common: weights must follow it, not count.
    got = _assert_parity(u, v, m, n_common=12345)
    assert got is not None
    assert got[1].tolist() == _frozen_observation(
        u, v, m, 12345,
    )[1].tolist()


def test_fast_path_peak_traced_memory_below_frozen():
    import tracemalloc

    rng = np.random.default_rng(20270108)
    u = rng.normal(1100, 12, (256, 256, 3)).astype(np.float32)
    v = rng.normal(1091, 16, u.shape).astype(np.float32)
    m = rng.random(u.shape[:2]) < 0.5
    n = int(m.sum())

    def _peak(fn):
        tracemalloc.start()
        try:
            fn(u, v, m, n)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peak_ref = _peak(_frozen_observation)
        peak_fast = _peak(measure_pair_observation)
    # The frozen path materialises two whole RGB float64 copies; the fast
    # path must not.
    assert peak_fast < peak_ref


# ---------------------------------------------------------------------------
# Exception hygiene
# ---------------------------------------------------------------------------

def _kernel_frame_locals(tb):
    frame = None
    while tb is not None:
        if tb.tb_frame.f_code is kernel.measure_pair_observation.__code__:
            frame = tb.tb_frame
        tb = tb.tb_next
    assert frame is not None, "kernel frame disappeared from traceback"
    return frame.f_locals


def test_exception_path_releases_large_locals(monkeypatch):
    rng = np.random.default_rng(20270107)
    u = rng.normal(118, 5, (33, 47, 3)).astype(np.float32)
    v = rng.normal(115, 6, u.shape).astype(np.float32)
    m = rng.random(u.shape[:2]) < 0.75

    class _Boom(RuntimeError):
        pass

    def _explode(*_args, **_kwargs):
        raise _Boom("injected")

    monkeypatch.setattr(kernel, "sigma_clipped_stats", _explode)
    try:
        measure_pair_observation(u, v, m, int(m.sum()))
    except _Boom as exc:
        locals_ = _kernel_frame_locals(exc.__traceback__)
    else:
        pytest.fail("injected exception did not propagate")
    for name in ("u_data", "v_data", "common", "u_crop", "v_crop", "diff"):
        assert locals_.get(name) is None
