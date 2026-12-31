"""ZM-550-M3D7L8 — per-channel LU factor lifetime tests.

These tests install a weakref-able wrapper around the real
``scipy.sparse.linalg.splu`` imported by each solver module.  At entry to
every new factorization no previous SuperLU wrapper nor any 2D covariance
solve result may still be alive, and nothing may be retained after return.
"""

from __future__ import annotations

import weakref

import numpy as np

from zemosaic.core.zegrid import photometric_graph_solver as pgs
from zemosaic.core.zegrid import photometric_hybrid_solver as phs
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    DEV_SEEDS,
    AlignedFrameCrop,
    build_synthetic_rgb_mosaic_scene,
)


class _LUWrapper:
    """Weakref-able wrapper around the real SuperLU factor."""

    def __init__(self, inner, probe):
        self._inner = inner
        self._probe = probe

    def solve(self, rhs):
        out = self._inner.solve(rhs)
        if getattr(out, "ndim", 0) == 2:
            self._probe.result_refs.append(weakref.ref(out))
        return out


class _SpluProbe:
    """Drop-in replacement for a module-level ``splu`` callable."""

    def __init__(self, real_splu):
        self.real_splu = real_splu
        self.calls = 0
        self.factor_refs: list[weakref.ref] = []
        self.result_refs: list[weakref.ref] = []
        self.live_before_call: list[tuple[int, int]] = []

    def __call__(self, matrix):
        self.live_before_call.append(self.live_now())
        self.calls += 1
        wrapper = _LUWrapper(self.real_splu(matrix), self)
        self.factor_refs.append(weakref.ref(wrapper))
        return wrapper

    def live_now(self) -> tuple[int, int]:
        return (
            sum(1 for ref in self.factor_refs if ref() is not None),
            sum(1 for ref in self.result_refs if ref() is not None),
        )


def _install(monkeypatch, module) -> _SpluProbe:
    probe = _SpluProbe(module.splu)
    monkeypatch.setattr(module, "splu", probe)
    return probe


def _assert_no_overlap(probe, *, expected_calls, expected_2d_results):
    assert probe.calls == expected_calls
    assert probe.live_before_call == [(0, 0)] * expected_calls
    assert len(probe.result_refs) == expected_2d_results
    assert probe.live_now() == (0, 0)


def _solo_frame():
    rng = np.random.default_rng(5509)
    return AlignedFrameCrop(
        "solo",
        (0, 32, 0, 32),
        rng.normal(100.0, 2.0, size=(32, 32, 3)).astype("f4"),
        np.ones((32, 32), dtype=bool),
    )


def _chain_frames(n):
    """Tiny 24x24 frames in a single-overlap chain (nf = n - 1)."""
    rng = np.random.default_rng(5508)
    frames = []
    for i in range(n):
        data = rng.normal(100.0 + 0.1 * i, 2.0, size=(24, 24, 3)).astype("f4")
        valid = np.ones((24, 24), dtype=bool)
        x0 = 12 * i
        frames.append(
            AlignedFrameCrop(f"chain{i:04d}", (0, 24, x0, x0 + 24), data, valid)
        )
    return frames


# ---------------------------------------------------------------------------
# Real splu weakref probe: small DEV scenes
# ---------------------------------------------------------------------------

def test_graph_solver_small_dev_scene_no_overlap(monkeypatch):
    frames = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEEDS[0], noise_free=False, include_isolated_component=False,
    ).frames
    probe = _install(monkeypatch, pgs)
    pgs.solve_global_graph_photometric_plan(frames, top_k=1)
    _assert_no_overlap(probe, expected_calls=3, expected_2d_results=3)


def test_hybrid_solver_small_dev_scene_no_overlap(monkeypatch):
    frames = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEEDS[0], noise_free=False, include_isolated_component=False,
    ).frames
    probe = _install(monkeypatch, phs)
    phs.solve_hybrid_two_pass_photometric_plan(frames)
    _assert_no_overlap(probe, expected_calls=3, expected_2d_results=3)


def test_graph_solver_multi_component_no_overlap(monkeypatch):
    frames = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEEDS[0], noise_free=False, include_isolated_component=True,
    ).frames
    probe = _install(monkeypatch, pgs)
    pgs.solve_global_graph_photometric_plan(frames, top_k=1)
    _assert_no_overlap(probe, expected_calls=6, expected_2d_results=6)


def test_hybrid_solver_multi_component_no_overlap(monkeypatch):
    frames = build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEEDS[0], noise_free=False, include_isolated_component=True,
    ).frames
    probe = _install(monkeypatch, phs)
    phs.solve_hybrid_two_pass_photometric_plan(frames)
    _assert_no_overlap(probe, expected_calls=6, expected_2d_results=6)


# ---------------------------------------------------------------------------
# Real splu weakref probe: nf == 0 (lone frame) guards absent branches
# ---------------------------------------------------------------------------

def test_graph_solver_single_frame_nf_zero_no_overlap(monkeypatch):
    probe = _install(monkeypatch, pgs)
    pgs.solve_global_graph_photometric_plan([_solo_frame()], top_k=1)
    _assert_no_overlap(probe, expected_calls=3, expected_2d_results=0)


def test_hybrid_solver_single_frame_nf_zero_no_overlap(monkeypatch):
    probe = _install(monkeypatch, phs)
    phs.solve_hybrid_two_pass_photometric_plan([_solo_frame()])
    _assert_no_overlap(probe, expected_calls=3, expected_2d_results=0)


# ---------------------------------------------------------------------------
# Real splu weakref probe: nf > 512 (Rademacher branch false negatives guard)
# ---------------------------------------------------------------------------

def test_graph_solver_chain_nf_above_512_no_overlap(monkeypatch):
    frames = _chain_frames(514)
    probe = _install(monkeypatch, pgs)
    pgs.solve_global_graph_photometric_plan(frames, top_k=1)
    # 513 free nodes per channel -> Rademacher branch, still one 2D solve.
    _assert_no_overlap(probe, expected_calls=3, expected_2d_results=3)


def test_hybrid_solver_chain_nf_above_512_no_overlap(monkeypatch):
    frames = _chain_frames(514)
    probe = _install(monkeypatch, phs)
    phs.solve_hybrid_two_pass_photometric_plan(frames)
    _assert_no_overlap(probe, expected_calls=3, expected_2d_results=3)
