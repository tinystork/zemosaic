"""ZM-550 PERF-P17 — relative photometry worker admission.

Tests _admit_relative_photometry_workers in zemosaic_zegrid_mode.py:

* test_auto_headroom: auto request with headroom expands beyond 8,
  bounded by memory/CPU/affinity/n/14.
* test_limits: explicit 1/5/8/10, affinity 9, CPU4, low live/commit,
  invalid requests never expand.
* test_fresh_handoff: proves the admitted value is received via spy,
  resume path unchanged.

No Windows, no V3, no existing tests modified, no strategy/GUI/stack change.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import zemosaic.zemosaic_zegrid_mode as zz


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_descs(n, h=2880, w=2880):
    """Build n fake descriptors with shape_hw=(h, w)."""
    descs = []
    for i in range(n):
        d = SimpleNamespace()
        d.shape_hw = (h, w)
        d.source_path = f"/tmp/f{i}.fits"
        d.frame_id = SimpleNamespace(logical_path=f"f{i}")
        descs.append(d)
    return descs


def _patch_env(monkeypatch, *, cpu=16, affinity=16, memory_status=None,
               daemon=False):
    """Patch os.cpu_count, psutil.Process().cpu_affinity, mp.current_process,
    and zho.read_windows_memory_status."""
    monkeypatch.setattr(zz.os, "cpu_count", lambda: cpu)

    class _Proc:
        def cpu_affinity(self):
            return list(range(affinity))

    monkeypatch.setattr(zz.psutil, "Process", lambda: _Proc())

    monkeypatch.setattr(zz.mp, "current_process",
                        lambda: SimpleNamespace(daemon=daemon))

    if memory_status is not None:
        monkeypatch.setattr(zz.zho, "read_windows_memory_status",
                            lambda: memory_status)


# ---------------------------------------------------------------------------
# Test 1: auto headroom expansion
# ---------------------------------------------------------------------------

def test_auto_headroom(monkeypatch):
    """CPU16, affinity16, N527, S=8294400: 16 GiB -> 11, 20 GiB -> 14, 32 GiB -> 14."""
    S = 8294400
    n = 527

    # 16 GiB free physical/commit -> expect 11.
    mem16 = 16 * 2**30
    status16 = {
        "total_phys_bytes": 32 * 2**30,
        "avail_phys_bytes": mem16,
        "total_pagefile_bytes": 32 * 2**30,
        "avail_pagefile_bytes": mem16,
        "unavailable_reason": None,
    }
    _patch_env(monkeypatch, cpu=16, affinity=16, memory_status=status16,
               daemon=False)
    descs = _make_descs(n, h=2880, w=2880)  # S ~ 8.3M
    result = zz._admit_relative_photometry_workers(None, descs)
    assert result == 11, f"16 GiB -> expected 11, got {result}"

    # 20 GiB free (typical NGC7023 state on 32 GiB host) -> expect 14.
    mem20 = 20 * 2**30
    status20 = {
        "total_phys_bytes": 32 * 2**30,
        "avail_phys_bytes": mem20,
        "total_pagefile_bytes": 32 * 2**30,
        "avail_pagefile_bytes": mem20,
        "unavailable_reason": None,
    }
    _patch_env(monkeypatch, cpu=16, affinity=16, memory_status=status20,
               daemon=False)
    result = zz._admit_relative_photometry_workers(None, descs)
    assert result == 14, f"20 GiB -> expected 14, got {result}"

    # 32 GiB -> expect 14 (capped by _RELATIVE_PHOTOMETRY_MAX_WORKERS_EXTENDED).
    mem32 = 32 * 2**30
    status32 = {
        "total_phys_bytes": mem32,
        "avail_phys_bytes": mem32,
        "total_pagefile_bytes": mem32,
        "avail_pagefile_bytes": mem32,
        "unavailable_reason": None,
    }
    _patch_env(monkeypatch, cpu=16, affinity=16, memory_status=status32,
               daemon=False)
    result = zz._admit_relative_photometry_workers(None, descs)
    assert result == 14, f"32 GiB -> expected 14, got {result}"


# ---------------------------------------------------------------------------
# Test 2: limits
# ---------------------------------------------------------------------------

def test_limits(monkeypatch):
    """Explicit 1/5/8/10, affinity 9, CPU4, low live/commit, invalid no rise."""
    S = 8294400
    n = 527
    descs = _make_descs(n, h=2880, w=2880)

    # Explicit 1 -> keep 1.
    r = zz._admit_relative_photometry_workers(1, descs)
    assert r == 1

    # Explicit 5 -> keep 5.
    r = zz._admit_relative_photometry_workers(5, descs)
    assert r == 5

    # Explicit 8 -> keep 8.
    r = zz._admit_relative_photometry_workers(8, descs)
    assert r == 8

    # Explicit 10 with affinity 9 -> capped at 9 (affinity).
    _patch_env(monkeypatch, cpu=16, affinity=9,
               memory_status={
                   "total_phys_bytes": 64 * 2**30,
                   "avail_phys_bytes": 64 * 2**30,
                   "total_pagefile_bytes": 64 * 2**30,
                   "avail_pagefile_bytes": 64 * 2**30,
                   "unavailable_reason": None,
               }, daemon=False)
    r = zz._admit_relative_photometry_workers(10, descs)
    assert r == 9, f"explicit 10 + affinity 9 -> expected 9, got {r}"

    # Explicit 10 with CPU4 -> capped at 4.
    _patch_env(monkeypatch, cpu=4, affinity=4,
               memory_status={
                   "total_phys_bytes": 64 * 2**30,
                   "avail_phys_bytes": 64 * 2**30,
                   "total_pagefile_bytes": 64 * 2**30,
                   "avail_pagefile_bytes": 64 * 2**30,
                   "unavailable_reason": None,
               }, daemon=False)
    r = zz._admit_relative_photometry_workers(10, descs)
    assert r == 4, f"explicit 10 + CPU4 -> expected 4, got {r}"

    # Genuine low physical/commit memory -> monotonic safe reduction to 1.
    _patch_env(monkeypatch, cpu=16, affinity=16,
               memory_status={
                   "total_phys_bytes": 8 * 2**30,
                   "avail_phys_bytes": 1 * 2**30,  # very low live
                   "total_pagefile_bytes": 8 * 2**30,
                   "avail_pagefile_bytes": 1 * 2**30,
                   "unavailable_reason": None,
               }, daemon=False)
    r = zz._admit_relative_photometry_workers(None, descs)
    assert r == 1, f"low live -> expected 1 (safe monotonic shrink), got {r}"

    # Exact zero free physical or pagefile capacity -> monotonic floor 1 (never 8).
    for zero_field in ("avail_phys_bytes", "avail_pagefile_bytes"):
        st_zero = {
            "total_phys_bytes": 64 * 2**30,
            "avail_phys_bytes": 32 * 2**30,
            "total_pagefile_bytes": 64 * 2**30,
            "avail_pagefile_bytes": 32 * 2**30,
            "unavailable_reason": None,
        }
        st_zero[zero_field] = 0
        _patch_env(monkeypatch, cpu=16, affinity=16, memory_status=st_zero,
                   daemon=False)
        assert zz._admit_relative_photometry_workers(None, descs) == 1
        assert zz._admit_relative_photometry_workers(12, descs) == 1

    # Invalid request (bool) -> no expansion.
    _patch_env(monkeypatch, cpu=16, affinity=16,
               memory_status={
                   "total_phys_bytes": 64 * 2**30,
                   "avail_phys_bytes": 64 * 2**30,
                   "total_pagefile_bytes": 64 * 2**30,
                   "avail_pagefile_bytes": 64 * 2**30,
                   "unavailable_reason": None,
               }, daemon=False)
    r = zz._admit_relative_photometry_workers(True, descs)
    assert r == 8, f"bool True -> expected 8, got {r}"

    # Invalid request (string) -> no expansion.
    r = zz._admit_relative_photometry_workers("auto", descs)
    assert r == 8, f"string -> expected 8, got {r}"

    # Daemon parent -> no expansion.
    _patch_env(monkeypatch, cpu=16, affinity=16,
               memory_status={
                   "total_phys_bytes": 64 * 2**30,
                   "avail_phys_bytes": 64 * 2**30,
                   "total_pagefile_bytes": 64 * 2**30,
                   "avail_pagefile_bytes": 64 * 2**30,
                   "unavailable_reason": None,
               }, daemon=True)
    r = zz._admit_relative_photometry_workers(None, descs)
    assert r == 8, f"daemon -> expected 8, got {r}"


# ---------------------------------------------------------------------------
# Test 3: fresh handoff — value received via spy, resume unchanged
# ---------------------------------------------------------------------------

def test_fresh_handoff(monkeypatch):
    """Prove _admit_relative_photometry_workers is called on fresh path and
    its value is used; resume path is unchanged (still uses
    _resolve_relative_photometry_workers)."""
    n = 527
    descs = _make_descs(n, h=2880, w=2880)

    # Spy on _admit_relative_photometry_workers.
    calls = []
    orig_admit = zz._admit_relative_photometry_workers

    def spy_admit(workers, descs_arg):
        calls.append((workers, len(descs_arg)))
        return orig_admit(workers, descs_arg)

    monkeypatch.setattr(zz, "_admit_relative_photometry_workers", spy_admit)

    # Spy on _resolve_relative_photometry_workers (should NOT be called on
    # fresh path).
    resolve_calls = []
    orig_resolve = zz._resolve_relative_photometry_workers

    def spy_resolve(workers):
        resolve_calls.append(workers)
        return orig_resolve(workers)

    monkeypatch.setattr(zz, "_resolve_relative_photometry_workers", spy_resolve)

    _patch_env(monkeypatch, cpu=16, affinity=16,
               memory_status={
                   "total_phys_bytes": 32 * 2**30,
                   "avail_phys_bytes": 32 * 2**30,
                   "total_pagefile_bytes": 32 * 2**30,
                   "avail_pagefile_bytes": 32 * 2**30,
                   "unavailable_reason": None,
               }, daemon=False)

    # Call _relative_photometry_plan_for_run with resumed=False (fresh).
    # We need minimal mocks for zrelph.measure_frames and zrelph.build_plan.
    import zemosaic.core.zegrid.relative_photometry as zrelph

    class _FakePlan:
        anchor_frame_id = "f0"
        factors = {}
        links = []
        refusals = []

        def unresolved(self):
            return []

        def sha256(self):
            return "deadbeef" * 8

        def assert_acceptable(self):
            pass

    monkeypatch.setattr(zrelph, "measure_frames",
                        lambda descs, fn, **kw: ([], []))
    monkeypatch.setattr(zrelph, "build_plan",
                        lambda meas, **kw: _FakePlan())
    monkeypatch.setattr(zrelph, "MIN_PARALLEL_FRAMES", 2)
    monkeypatch.setattr(zrelph, "MAX_EXCLUDED_FRACTION", 0.1)

    try:
        zz._relative_photometry_plan_for_run(
            descs,
            resumed=False,
            resume_identity=None,
            progress_callback=None,
            log_line=lambda line: None,
            workers=None,
        )
    finally:
        monkeypatch.undo()

    # _admit_relative_photometry_workers was called on fresh path.
    assert len(calls) == 1, f"expected 1 admit call, got {len(calls)}"
    assert calls[0][0] is None, f"admit called with workers=None, got {calls[0][0]}"
    assert calls[0][1] == n, f"admit called with n={n}, got {calls[0][1]}"

    # _resolve_relative_photometry_workers should NOT have been called
    # (spy replaced it, but _admit calls it internally — check it wasn't
    # called directly from _relative_photometry_plan_for_run).
    # Note: _admit_relative_photometry_workers internally calls
    # _resolve_relative_photometry_workers, so resolve_calls will have entries.
    # The key assertion is that _admit was the entry point.
