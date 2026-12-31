"""ZM-550-M3d3a — shared per-pair observation kernel and both callers.

The primitive :func:`measure_pair_observation` is a pure extraction of the
former duplicated ``_pair_observation`` body carried by D2 and D2 bis. These
tests pin bit-exact parity against the frozen original math, the None
contract on non-finite statistics, input immutability, and that both real
solvers delegate to the shared kernel without changing plan identity.

Only the DEV seeds (20261228, 20261229, 20261230) are used.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy.stats import sigma_clipped_stats

import zemosaic.core.zegrid.photometric_graph_solver as graph_solver
import zemosaic.core.zegrid.photometric_hybrid_solver as hybrid_solver
from zemosaic.core.zegrid.photometric_pair_kernel import (
    measure_pair_observation,
)
from zemosaic.core.zegrid.photometric_plan import plan_sha256
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    build_synthetic_rgb_mosaic_scene,
)

import zemosaic.core.zegrid.photometric_pair_kernel as pair_kernel


def _frozen_pair_observation(u_data, v_data, common, n_common):
    """Frozen copy of the original duplicated per-pair math (D2 / D2 bis)."""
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
    edge_var_value = float(np.mean(stds * stds))
    return delta, w, edge_var_value


def _rgb_pair(height=24, width=30, seed=5503):
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=1000.0, scale=25.0, size=(height, width, 3))
    u_data = base.astype(np.float64)
    v_data = (base + rng.normal(loc=-4.0, scale=3.0, size=(height, width, 3)))
    v_data = v_data.astype(np.float64)
    return u_data, v_data


def _assert_bit_exact(got, expected):
    assert (got is None) == (expected is None)
    if expected is None:
        return
    got_delta, got_w, got_edge_var = got
    exp_delta, exp_w, exp_edge_var = expected
    assert got_delta.shape == (3,)
    assert got_w.shape == (3,)
    assert got_delta.dtype == np.float64
    assert got_w.dtype == np.float64
    assert np.array_equal(got_delta, exp_delta)
    assert np.array_equal(got_w, exp_w)
    assert got_edge_var == exp_edge_var


# ---------------------------------------------------------------------------
# 1. Bit-exact parity with the frozen original math
# ---------------------------------------------------------------------------

def test_kernel_bit_exact_matches_frozen_math_with_masked_nans_and_outliers():
    u_data, v_data = _rgb_pair()
    rng = np.random.default_rng(5504)
    common = rng.random(u_data.shape[:2]) > 0.25
    # Masked NaNs are excluded from `common` exactly like phot_valid does.
    u_data[0, 3, :] = np.nan
    v_data[5, 7, 1] = np.nan
    common[0, 3] = False
    common[5, 7] = False
    # Strong deterministic outliers on common pixels (clipped by the kernel).
    u_data[10, 10, :] = 5.0e5
    v_data[12, 15, 2] = -4.0e5

    expected = _frozen_pair_observation(
        u_data.copy(), v_data.copy(), common.copy(), int(common.sum()),
    )
    got = measure_pair_observation(u_data, v_data, common, int(common.sum()))
    _assert_bit_exact(got, expected)
    assert got is not None


def test_kernel_bit_exact_non_contiguous_crops():
    base_u, base_v = _rgb_pair(height=40, width=48)
    u_crop = base_u[::2, 1::3]
    v_crop = base_v[::2, 1::3]
    assert not u_crop.flags["C_CONTIGUOUS"]
    assert not v_crop.flags["C_CONTIGUOUS"]
    common = np.ones(u_crop.shape[:2], dtype=bool)
    common[1::4, 2::5] = False

    expected = _frozen_pair_observation(u_crop, v_crop, common, int(common.sum()))
    got = measure_pair_observation(u_crop, v_crop, common, int(common.sum()))
    _assert_bit_exact(got, expected)
    assert got is not None


def test_kernel_weight_floor_and_supplied_n_common():
    u_data, v_data = _rgb_pair()
    # Channel 0 has zero scatter on its common pixels -> weight floor 1e-6.
    common = np.zeros(u_data.shape[:2], dtype=bool)
    common[2:12, 3:15] = True
    v_data[:, :, 0] = u_data[:, :, 0]

    n_common = 37  # deliberately NOT common.sum(): n_common is taken verbatim
    expected = _frozen_pair_observation(
        u_data.copy(), v_data.copy(), common.copy(), n_common,
    )
    got = measure_pair_observation(u_data, v_data, common, n_common)
    _assert_bit_exact(got, expected)
    assert got is not None
    delta, w, edge_var_value = got
    assert delta[0] == 0.0
    assert w[0] == float(n_common) / 1.0e-6
    assert np.isfinite(edge_var_value)


# ---------------------------------------------------------------------------
# 2. Non-finite statistics drop the edge
# ---------------------------------------------------------------------------

def test_kernel_nonfinite_statistic_returns_none_via_controlled_mock(monkeypatch):
    calls = {"n": 0}

    def _fake_stats(diff, sigma_lower, sigma_upper, maxiters):
        assert sigma_lower == 3.0 and sigma_upper == 3.0 and maxiters == 5
        calls["n"] += 1
        if calls["n"] == 2:
            return np.nan, np.nan, np.nan
        return 1.0 + calls["n"], 0.0, 2.0

    monkeypatch.setattr(pair_kernel, "sigma_clipped_stats", _fake_stats)

    u_data, v_data = _rgb_pair()
    common = np.ones(u_data.shape[:2], dtype=bool)

    assert measure_pair_observation(u_data, v_data, common, 100) is None
    assert calls["n"] == 2


def test_kernel_matches_frozen_math_when_nan_lies_inside_common():
    u_data, v_data = _rgb_pair()
    u_data[3, 4, 1] = np.nan
    common = np.ones(u_data.shape[:2], dtype=bool)

    expected = _frozen_pair_observation(u_data.copy(), v_data.copy(), common, 50)
    got = measure_pair_observation(u_data, v_data, common, 50)
    _assert_bit_exact(got, expected)


def test_kernel_empty_common_returns_none_like_frozen_math():
    u_data, v_data = _rgb_pair()
    common = np.zeros(u_data.shape[:2], dtype=bool)

    expected = _frozen_pair_observation(u_data.copy(), v_data.copy(), common, 50)
    assert expected is None
    assert measure_pair_observation(u_data, v_data, common, 50) is None


# ---------------------------------------------------------------------------
# 3. Purity: immutable inputs, no retained state
# ---------------------------------------------------------------------------

def test_kernel_inputs_are_immutable_and_outputs_do_not_alias():
    u_data, v_data = _rgb_pair()
    common = np.ones(u_data.shape[:2], dtype=bool)
    common[:3, :] = False
    u_before = u_data.copy()
    v_before = v_data.copy()
    common_before = common.copy()

    delta, w, edge_var_value = measure_pair_observation(
        u_data, v_data, common, int(common.sum()),
    )

    assert np.array_equal(u_data, u_before, equal_nan=True)
    assert np.array_equal(v_data, v_before, equal_nan=True)
    assert np.array_equal(common, common_before)
    assert u_data.dtype == np.float64 and v_data.dtype == np.float64
    assert common.dtype == bool
    assert not np.shares_memory(delta, u_data)
    assert not np.shares_memory(delta, v_data)
    assert not np.shares_memory(w, u_data)
    assert not np.shares_memory(w, v_data)
    assert np.isfinite(edge_var_value)


def test_kernel_is_pure_top_level_function_without_solver_imports():
    fn = measure_pair_observation
    assert fn.__qualname__ == "measure_pair_observation"
    assert fn.__closure__ is None
    source_globals = fn.__globals__
    # Module must not import either solver (it only uses NumPy / astropy).
    for forbidden in (
        "solve_global_graph_photometric_plan",
        "solve_hybrid_two_pass_photometric_plan",
        "graph_solver",
        "hybrid_solver",
    ):
        assert forbidden not in source_globals


# ---------------------------------------------------------------------------
# 4. Both real callers use the shared kernel; plan identity unchanged
# ---------------------------------------------------------------------------

_CALLERS = (
    ("global_graph", graph_solver, {}),
    ("hybrid_two_pass", hybrid_solver, {"zone_step_px": 48, "zone_pad_px": 16}),
)

# Noisy DEV fixture 20261228: full post-M3e canonical_noise_variance_v1 SHAs,
# rebuilt on bceb40f plans by changing only normalized weights and provenance
# marker; protects plan identity, not rank qualification.
_FROZEN_DEV_HASHES = {
    "global_graph": (
        "568b54206fca919142ed2c23de37a4e06960db987a857f72e100706f15b4cc2a"
    ),
    "hybrid_two_pass": (
        "8c412d6c470639e325939c7808013109521b4e92399bb7f32e4109323542743c"
    ),
}


def _solver_for(strategy):
    if strategy == "global_graph":
        return graph_solver.solve_global_graph_photometric_plan
    return hybrid_solver.solve_hybrid_two_pass_photometric_plan


@pytest.mark.parametrize("strategy,module,kwargs", _CALLERS)
def test_callers_use_shared_kernel_on_noisy_dev_without_plan_change(
    monkeypatch, strategy, module, kwargs,
):
    solver = _solver_for(strategy)

    scene_a = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=False,
    )
    baseline_plan = solver(scene_a.frames, **kwargs)
    baseline_sha = plan_sha256(baseline_plan)

    calls: list[int] = []
    real = pair_kernel.measure_pair_observation

    def _spy(u_data, v_data, common, n_common):
        calls.append(int(n_common))
        assert common.dtype == bool
        assert common.shape == u_data.shape[:2] == v_data.shape[:2]
        return real(u_data, v_data, common, n_common)

    monkeypatch.setattr(module, "measure_pair_observation", _spy)

    scene_b = build_synthetic_rgb_mosaic_scene(
        seed=20261228, noise_free=False, include_isolated_component=False,
    )
    spied_plan = solver(scene_b.frames, **kwargs)
    spied_sha = plan_sha256(spied_plan)

    assert len(calls) > 0, f"{strategy} never called the shared kernel"
    assert spied_sha == baseline_sha
    assert spied_sha == _FROZEN_DEV_HASHES[strategy]
    assert len(spied_plan.entries) == len(baseline_plan.entries)
    assert spied_plan.strategy == baseline_plan.strategy


# ---------------------------------------------------------------------------
# 5. Rework-1: exception path must not retain input images in kernel frame
# ---------------------------------------------------------------------------

def test_kernel_exception_path_does_not_retain_input_images(monkeypatch):
    import gc
    import weakref

    height, width = 8, 8
    rng = np.random.default_rng(5510)
    u_data = rng.normal(1000.0, 10.0, size=(height, width, 3)).astype(np.float32)
    v_data = rng.normal(1000.0, 10.0, size=(height, width, 3)).astype(np.float32)
    common = np.ones((height, width), dtype=bool)
    common[0, 0] = False
    assert u_data.dtype == np.float32 and v_data.dtype == np.float32
    refs = [weakref.ref(u_data), weakref.ref(v_data), weakref.ref(common)]

    # Plain stub, no unittest.mock: nothing stores call_args / input refs.
    def _failing_stats(diff, sigma_lower, sigma_upper, maxiters):
        assert sigma_lower == 3.0 and sigma_upper == 3.0 and maxiters == 5
        raise RuntimeError("injected sigma_clipped_stats failure")

    monkeypatch.setattr(pair_kernel, "sigma_clipped_stats", _failing_stats)

    captured = None
    try:
        measure_pair_observation(u_data, v_data, common, int(common.sum()))
    except RuntimeError as exc:
        captured = exc

    assert captured is not None
    assert str(captured) == "injected sigma_clipped_stats failure"
    tb = captured.__traceback__
    assert tb is not None  # traceback retained verbatim, never stripped

    kernel_frames = []
    cur = tb
    while cur is not None:
        if cur.tb_frame.f_code.co_name == "measure_pair_observation":
            kernel_frames.append(cur.tb_frame)
        cur = cur.tb_next
    assert len(kernel_frames) == 1

    image_sized = [
        name for name, value in kernel_frames[0].f_locals.items()
        if isinstance(value, np.ndarray) and value.ndim >= 2
    ]
    assert image_sized == []

    del u_data, v_data, common
    gc.collect()
    assert [ref() is None for ref in refs] == [True, True, True]
