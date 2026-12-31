"""ZM-550-M3D7L10 — per-channel solver temporaries cleanup tests.

Both the D2 (graph) and hybrid solvers must release every per-channel
temporary object — the SuperLU factor, the matrix argument given to
``splu``, each right-hand-side and each solve output — before the next
channel starts, including when an exception is raised on the second
channel and the exact exception object is retained.

The shared ``p_free`` input is component-level, not channel-owned; it is
intentionally excluded from the "must be gone" checks.
"""

from __future__ import annotations

import weakref

import pytest

from zemosaic.core.zegrid import photometric_graph_solver as pgs
from zemosaic.core.zegrid import photometric_hybrid_solver as phs
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    DEV_SEEDS,
    build_synthetic_rgb_mosaic_scene,
)


class _ChannelSentinel(Exception):
    """Exact sentinel raised by the test LU wrapper."""


class _ChannelLUWrapper:
    """Weakref-able wrapper around the real SuperLU factor."""

    def __init__(self, inner, probe):
        self._inner = inner
        self._probe = probe

    def solve(self, rhs):
        out = self._inner.solve(rhs)
        probe = self._probe
        probe._record_solve(rhs, out)
        if (
            probe._fail_on_second_channel
            and probe._channel == 1
            and getattr(rhs, "ndim", 0) == 2
        ):
            sentinel = probe.sentinel
            # Drop every test-owned reference before raising so the
            # traceback does not pin the factor, matrix, rhs or output.
            del self, rhs, out, probe
            raise sentinel
        return out


class _ChannelProbe:
    """Drop-in ``splu`` replacement tracking per-channel lifetimes."""

    def __init__(self, real_splu, *, fail_on_second_channel=False):
        self.real_splu = real_splu
        self._fail_on_second_channel = fail_on_second_channel
        self.sentinel = _ChannelSentinel("channel cleanup sentinel")
        self.calls = 0
        self.checks = 0
        self._channel = -1
        self._solve_pos = 0
        self.factor_refs: list[weakref.ref] = []
        self.matrix_refs: list[weakref.ref] = []
        self.channel_rhs_refs: list[weakref.ref] = []
        self.shared_rhs_refs: list[weakref.ref] = []
        self.rhs_2d_refs: list[weakref.ref] = []
        self.vector_out_refs: list[weakref.ref] = []
        self.cov_out_refs: list[weakref.ref] = []

    def __call__(self, matrix):
        if self._channel >= 0:
            self._assert_channel_released()
        self.calls += 1
        self._channel += 1
        self._solve_pos = 0
        self.matrix_refs.append(weakref.ref(matrix))
        wrapper = _ChannelLUWrapper(self.real_splu(matrix), self)
        self.factor_refs.append(weakref.ref(wrapper))
        return wrapper

    def _record_solve(self, rhs, out):
        pos = self._solve_pos
        self._solve_pos += 1
        if getattr(rhs, "ndim", 0) == 2:
            self.rhs_2d_refs.append(weakref.ref(rhs))
        elif pos == 1:
            # Second 1-D solve of a channel is the shared p_free input.
            self.shared_rhs_refs.append(weakref.ref(rhs))
        else:
            self.channel_rhs_refs.append(weakref.ref(rhs))
        if getattr(out, "ndim", 0) == 1:
            self.vector_out_refs.append(weakref.ref(out))
        else:
            self.cov_out_refs.append(weakref.ref(out))

    @staticmethod
    def _live_count(refs):
        return sum(1 for ref in refs if ref() is not None)

    def _assert_channel_released(self):
        self.checks += 1
        assert self._live_count(self.factor_refs) == 0
        assert self._live_count(self.matrix_refs) == 0
        assert self._live_count(self.channel_rhs_refs) == 0
        assert self._live_count(self.rhs_2d_refs) == 0
        assert self._live_count(self.vector_out_refs) == 0
        assert self._live_count(self.cov_out_refs) == 0
        # The shared component-level p_free input stays alive (excluded).
        assert self._live_count(self.shared_rhs_refs) >= 1

    def assert_all_channel_owned_released(self):
        assert self._live_count(self.factor_refs) == 0
        assert self._live_count(self.matrix_refs) == 0
        assert self._live_count(self.channel_rhs_refs) == 0
        assert self._live_count(self.rhs_2d_refs) == 0
        assert self._live_count(self.vector_out_refs) == 0
        assert self._live_count(self.cov_out_refs) == 0


def _dev_frames():
    return build_synthetic_rgb_mosaic_scene(
        seed=DEV_SEEDS[0], noise_free=False, include_isolated_component=False,
    ).frames


def _normal_run(monkeypatch, module, solve):
    probe = _ChannelProbe(module.splu)
    monkeypatch.setattr(module, "splu", probe)
    solve(_dev_frames())
    assert probe.calls == 3
    assert probe.checks == 2
    # Non-vacuous: factor, matrix, both rhs kinds and both output kinds
    # were actually observed across the three channels.
    assert len(probe.factor_refs) == 3
    assert len(probe.matrix_refs) == 3
    assert len(probe.channel_rhs_refs) == 3
    assert len(probe.shared_rhs_refs) == 3
    assert len(probe.rhs_2d_refs) == 3
    assert len(probe.vector_out_refs) == 6
    assert len(probe.cov_out_refs) == 3
    probe.assert_all_channel_owned_released()


def _retained_sentinel_run(monkeypatch, module, solve):
    probe = _ChannelProbe(module.splu, fail_on_second_channel=True)
    monkeypatch.setattr(module, "splu", probe)
    with pytest.raises(_ChannelSentinel) as exc_info:
        solve(_dev_frames())
    assert exc_info.value is probe.sentinel
    assert probe.calls == 2
    assert probe.checks == 1
    # Non-vacuous: channel 1 completed and channel 2 created its
    # first vector and 2D solves before the sentinel was raised.
    assert len(probe.factor_refs) == 2
    assert len(probe.matrix_refs) == 2
    assert len(probe.channel_rhs_refs) == 2
    assert len(probe.shared_rhs_refs) == 2
    assert len(probe.rhs_2d_refs) == 2
    assert len(probe.vector_out_refs) == 4
    assert len(probe.cov_out_refs) == 2
    # The retained exception object (and its traceback) must not pin any
    # solver-owned channel temporary.
    probe.assert_all_channel_owned_released()
    # p_free is shared/component-level and intentionally still alive.
    assert probe._live_count(probe.shared_rhs_refs) == 2


def test_graph_solver_channel_cleanup_next_channel(monkeypatch):
    _normal_run(
        monkeypatch, pgs,
        lambda frames: pgs.solve_global_graph_photometric_plan(frames, top_k=1),
    )


def test_hybrid_solver_channel_cleanup_next_channel(monkeypatch):
    _normal_run(
        monkeypatch, phs,
        lambda frames: phs.solve_hybrid_two_pass_photometric_plan(frames),
    )


def test_graph_solver_channel_cleanup_retained_sentinel(monkeypatch):
    _retained_sentinel_run(
        monkeypatch, pgs,
        lambda frames: pgs.solve_global_graph_photometric_plan(frames, top_k=1),
    )


def test_hybrid_solver_channel_cleanup_retained_sentinel(monkeypatch):
    _retained_sentinel_run(
        monkeypatch, phs,
        lambda frames: phs.solve_hybrid_two_pass_photometric_plan(frames),
    )
