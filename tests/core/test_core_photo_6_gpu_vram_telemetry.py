"""ZM-PHOTO-GPU-VRAM-TELEMETRY-P6 — sparse owner VRAM gauges (+ review-0 rework).

Focused, fail-open tests of the TELEMETRY only (no science, no routing, no
admission, no VRAM policy):

* the probe reads the driver (``memGetInfo``) and the default CuPy pool
  (``used_bytes``/``total_bytes``) SEPARATELY, and an unavailable number is
  ``None`` with a bounded reason — never a fabricated 0;
* the merge keeps first/last/min/max sampled gauges, the POST-STARTUP baseline
  pair and the pool reservation matched with the free-min instant;
* the cadence is sparse (first served request, then every N) and a failing probe
  cannot turn into a per-request loop;
* a zeroed/never-written counter segment cannot be read as "0 bytes used", and
  ``_write_owner_stats`` cannot turn a ``None`` gauge into a fake 0 (L2);
* a live read that spans two owner flushes is flagged instead of silently mixed
  (L3);
* the interpretation helper subtracts the owner's OWN STARTUP context before
  calling anything "non-pool growth" (review-0 F1): a healthy run with a 300 MiB
  context and 80 MiB of pool cache must NOT raise the growth hint, while a real
  512 MiB post-startup non-pool drop must;
* the durable ``[ZEGRID][VRAM]`` line is ONE compact line and the parent-side
  sparse progress wrapper emits a CONSTANT number of them;
* the gauge profile/manifest serializes the block unchanged;
* a real owner loop with a stubbed cupy+pool publishes the gauges end to end.

No CUDA device is required.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from multiprocessing import shared_memory as shm

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402

_MIB = 1024 * 1024
_GIB = 1024 * _MIB


# ---------------------------------------------------------------------------
# 1. the probe: two views, read separately, never a fabricated zero
# ---------------------------------------------------------------------------
class _Pool:
    def __init__(self, used, total, *, used_raises=False, total_raises=False):
        self._used = used
        self._total = total
        self._used_raises = used_raises
        self._total_raises = total_raises

    def used_bytes(self):
        if self._used_raises:
            raise RuntimeError("used counter unavailable")
        return self._used

    def total_bytes(self):
        if self._total_raises:
            raise RuntimeError("total counter unavailable")
        return self._total


def _fake_cp(*, free=6 * _GIB, total=8 * _GIB, pool=None, pool_missing=False,
             mem_raises=False):
    ns = types.SimpleNamespace()
    runtime = types.SimpleNamespace()

    def _mem_get_info():
        if mem_raises:
            raise RuntimeError("memGetInfo failed")
        return (free, total)

    runtime.memGetInfo = _mem_get_info
    ns.cuda = types.SimpleNamespace(runtime=runtime)
    if pool_missing:
        # no ``get_default_memory_pool`` at all (a backend without a pool)
        pass
    else:
        pool_obj = pool if pool is not None else _Pool(2 * _MIB, 4 * _MIB)
        ns.get_default_memory_pool = lambda: pool_obj
    return ns


def test_probe_reads_driver_and_pool_separately():
    sample = zgph.probe_device_vram(
        _fake_cp(free=6 * _GIB, total=8 * _GIB, pool=_Pool(3 * _MIB, 9 * _MIB)))
    assert sample["ok"] is True
    assert sample["free_bytes"] == 6 * _GIB
    assert sample["total_bytes"] == 8 * _GIB
    assert sample["pool_used_bytes"] == 3 * _MIB
    assert sample["pool_total_bytes"] == 9 * _MIB
    assert sample["errors"] == []


def test_probe_keeps_the_counter_that_still_works():
    """A failing pool counter must not discard the driver numbers (and vice versa)."""
    sample = zgph.probe_device_vram(
        _fake_cp(pool=_Pool(3 * _MIB, 9 * _MIB, total_raises=True)))
    assert sample["ok"] is True
    assert sample["free_bytes"] == 6 * _GIB
    assert sample["pool_used_bytes"] == 3 * _MIB
    assert sample["pool_total_bytes"] is None
    assert sample["errors"] == ["pool_total"]

    only_pool = zgph.probe_device_vram(
        _fake_cp(pool=_Pool(1 * _MIB, 2 * _MIB), mem_raises=True))
    assert only_pool["ok"] is True
    assert only_pool["free_bytes"] is None
    assert only_pool["total_bytes"] is None
    assert only_pool["pool_used_bytes"] == 1 * _MIB
    assert only_pool["errors"] == ["memgetinfo"]


def test_probe_never_raises_and_never_fabricates_a_zero():
    sample = zgph.probe_device_vram(_fake_cp(mem_raises=True, pool_missing=True))
    assert sample["ok"] is False
    assert sample["free_bytes"] is None
    assert sample["total_bytes"] is None
    assert sample["pool_used_bytes"] is None
    assert sample["pool_total_bytes"] is None
    assert sample["errors"] == ["memgetinfo", "pool_unavailable"]


# ---------------------------------------------------------------------------
# 2. the merge: sampled gauges, post-startup baseline, matched pair, failures
# ---------------------------------------------------------------------------
def _sample(free, used, reserved, *, total=8 * _GIB, errors=()):
    return {"free_bytes": free, "total_bytes": total,
            "pool_used_bytes": used, "pool_total_bytes": reserved,
            "errors": list(errors)}


def test_merge_keeps_first_last_and_sampled_extremes():
    stats = zgph._owner_stats_words()
    # request 0 == the STARTUP sample (post-context, post-pool, no request yet)
    zgph._merge_vram_sample(stats, _sample(1000, 100, 200), 0)
    zgph._merge_vram_sample(stats, _sample(900, 400, 900), 64)
    # a LATER sample with a higher free must not raise the low-water mark
    zgph._merge_vram_sample(stats, _sample(1600, 150, 900), 128)

    assert stats["vram_samples"] == 3.0
    assert stats["vram_sample_errors"] == 0.0
    assert stats["vram_free_first_bytes"] == 1000.0
    assert stats["vram_free_last_bytes"] == 1600.0
    assert stats["vram_free_min_bytes"] == 900.0
    assert stats["vram_pool_used_first_bytes"] == 100.0
    assert stats["vram_pool_used_last_bytes"] == 150.0
    assert stats["vram_pool_used_max_bytes"] == 400.0
    assert stats["vram_pool_total_first_bytes"] == 200.0
    assert stats["vram_pool_total_last_bytes"] == 900.0
    assert stats["vram_pool_total_max_bytes"] == 900.0
    # POST-STARTUP baseline pair (only the request-0 sample writes it)
    assert stats["vram_free_startup_bytes"] == 1000.0
    assert stats["vram_pool_total_startup_bytes"] == 200.0
    # the pool reservation MATCHED with the free-min instant
    assert stats["vram_pool_total_at_free_min_bytes"] == 900.0
    assert stats["vram_last_sample_request"] == 128.0

    block = zgph._vram_block(stats)
    assert block["available"] is True
    assert block["sampling"] == "sparse_gauge_sampled_not_peak"
    assert block["baseline_source"] == "owner_startup"
    # a plain dict carries no read flag: unknown, never "torn"
    assert block["read_consistency"] is None
    # the LAST sample answered both pool counters, so the cache is matched
    assert block["last_pool_pair"] == "same_sample"
    # cache = reserved - used, at the LAST sample
    assert block["pool_cached_last_bytes"] == 900 - 150
    assert block["free_min_sampled_bytes"] == 900
    assert block["free_startup_bytes"] == 1000
    assert block["pool_total_at_free_min_bytes"] == 900
    assert "not a global peak" in block["labels"]["pool_used_max_sampled_bytes"]
    assert "global minimum" in block["labels"]["free_min_sampled_bytes"]
    assert "OWN STARTUP" in block["labels"]["free_startup_bytes"]
    assert "matched pair" in block["labels"]["pool_total_at_free_min_bytes"]


def test_free_min_without_a_pool_number_clears_the_matched_pair():
    """A new low water with no pool reading must NOT pair a stale reservation."""
    stats = zgph._owner_stats_words()
    zgph._merge_vram_sample(stats, _sample(1000, 10, 200), 0)
    zgph._merge_vram_sample(stats, _sample(900, 10, 800), 64)
    assert stats["vram_pool_total_at_free_min_bytes"] == 800.0
    # pool probe fails exactly at the new low water
    zgph._merge_vram_sample(
        stats,
        {"free_bytes": 800, "total_bytes": 8 * _GIB, "pool_used_bytes": 10,
         "pool_total_bytes": None, "errors": ["pool_total"]},
        128,
    )
    assert stats["vram_free_min_bytes"] == 800.0
    assert stats["vram_pool_total_at_free_min_bytes"] == -1.0
    block = zgph._vram_block(stats)
    assert block["pool_total_at_free_min_bytes"] is None     # never a stale 800
    # rework-2: the last pool words are now from different samples => no cache
    assert block["last_pool_pair"] == "mixed_or_incomplete"
    assert block["pool_cached_last_bytes"] is None
    # ...but the raw independent gauges are still published
    assert block["pool_used_last_bytes"] == 10
    assert block["pool_total_last_bytes"] == 800
    assert block["sample_errors"] == 1
    assert block["error_reasons"] == ["pool_total"]


def test_failed_probe_is_counted_with_its_bounded_reason():
    stats = zgph._owner_stats_words()
    zgph._merge_vram_sample(
        stats,
        {"free_bytes": None, "total_bytes": None, "pool_used_bytes": None,
         "pool_total_bytes": None,
         "errors": ["memgetinfo", "pool_unavailable"]},
        7,
    )
    assert stats["vram_samples"] == 0.0
    assert stats["vram_sample_errors"] == 1.0
    block = zgph._vram_block(stats)
    assert block["available"] is False
    assert block["reason"] == "vram_no_usable_sample"
    assert block["samples"] == 0
    assert block["sample_errors"] == 1
    assert block["error_reasons"] == ["memgetinfo", "pool_unavailable"]
    # an unavailable byte count is None everywhere, never 0
    for key in ("free_first_bytes", "free_last_bytes", "free_min_sampled_bytes",
                "total_bytes", "pool_used_first_bytes", "pool_used_last_bytes",
                "pool_used_max_sampled_bytes", "pool_total_first_bytes",
                "pool_total_last_bytes", "pool_total_max_sampled_bytes",
                "pool_total_startup_bytes", "pool_total_at_free_min_bytes",
                "free_startup_bytes", "pool_cached_last_bytes"):
        assert block[key] is None, key


def test_partial_sample_is_available_and_still_reports_its_failure():
    stats = zgph._owner_stats_words()
    sample = zgph.probe_device_vram(_fake_cp(pool_missing=True))
    zgph._merge_vram_sample(stats, sample, 1)
    block = zgph._vram_block(stats)
    assert block["available"] is True
    assert block["samples"] == 1
    assert block["sample_errors"] == 1          # the pool probe failed
    assert block["error_reasons"] == ["pool_unavailable"]
    assert block["free_first_bytes"] == 6 * _GIB
    assert block["pool_used_first_bytes"] is None   # NOT 0
    assert block["pool_cached_last_bytes"] is None
    assert block["last_pool_pair"] == "mixed_or_incomplete"
    # no startup sample == no post-startup baseline, said honestly
    assert block["baseline_source"] == "startup_incomplete"


def test_partial_last_sample_cannot_fabricate_a_last_pair():
    """REGRESSION (rework-2): free/pool ``*_last`` from different samples.

    Junior's repro: startup 1000/100, request 1 800/200, request 2 free 700 with
    the pool probe unavailable. ``free_min`` moves to 700 at a sample with NO
    pool number (so the free-min pair is cleared) while ``pool_total_last`` stays
    at the older 200. r1 would have reported ``non_pool_growth_last = 200`` from
    that stale pair and could have raised the growth hint.
    """
    stats = zgph._owner_stats_words()
    zgph._merge_vram_sample(stats, _sample(1000, 10, 100), 0)
    zgph._merge_vram_sample(stats, _sample(800, 20, 200), 1)
    zgph._merge_vram_sample(
        stats,
        {"free_bytes": 700, "total_bytes": 8 * _GIB, "pool_used_bytes": None,
         "pool_total_bytes": None, "errors": ["pool_unavailable"]},
        2,
    )
    block = zgph._vram_block(stats)
    assert block["free_min_sampled_bytes"] == 700
    assert block["pool_total_at_free_min_bytes"] is None
    assert block["last_pool_pair"] == "mixed_or_incomplete"
    assert block["pool_cached_last_bytes"] is None
    assert block["pool_used_last_bytes"] == 20      # raw gauge, still honest
    assert block["pool_total_last_bytes"] == 200    # raw gauge, still honest

    obs = zgph.summarize_vram_pressure(
        block, vram_free_at_admission=1000, device_bound_bytes=100)
    assert obs["non_pool_device_growth_sampled_bytes"] is None
    assert "non_pool_device_growth_sampled" not in obs["signals"]
    assert "non_pool_device_growth_last_sampled_bytes" not in obs
    assert obs["post_startup_free_drop_sampled_bytes"] == 300
    assert obs["post_startup_pool_growth_sampled_bytes"] is None
    assert any("no last-sample fallback" in n for n in obs["notes"])


def test_zeroed_segment_cannot_fake_an_empty_pool():
    seg = shm.SharedMemory(name=f"p6_vram_zero_{os.getpid()}", create=True,
                           size=zgph.OWNER_STATS_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        stats = zgph.read_owner_stats(view)
        vram = stats["vram"]
        assert vram["available"] is False
        assert vram["reason"] == "vram_not_sampled"
        assert vram["free_first_bytes"] is None
        assert vram["pool_used_first_bytes"] is None
        assert vram["pool_total_last_bytes"] is None
        assert vram["free_startup_bytes"] is None
        assert vram["baseline_source"] is None
    finally:
        seg.close()
        seg.unlink()


def test_write_preserves_the_sentinel_for_none_gauges():
    """L2: a ``None`` gauge must be written as -1.0, never as a fake 0."""
    seg = shm.SharedMemory(name=f"p6_vram_none_{os.getpid()}", create=True,
                           size=zgph.OWNER_STATS_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        view[:] = 0.0
        stats = zgph._owner_stats_words()
        stats["attached"] = 1.0
        stats["vram_samples"] = 1.0
        stats["vram_free_last_bytes"] = 5 * _GIB
        # an explicit None on a VRAM gauge AND on a legacy gauge
        stats["vram_pool_used_last_bytes"] = None
        stats["attach_s"] = None
        zgph._write_owner_stats(view, stats)
        block = zgph.read_owner_stats(view)["vram"]
        assert block["pool_used_last_bytes"] is None       # sentinel, not 0
        assert block["free_last_bytes"] == 5 * _GIB
        # legacy words keep their historical 0.0 fallback
        assert zgph.read_owner_stats(view)["attach_s"] == 0.0
    finally:
        seg.close()
        seg.unlink()


# ---------------------------------------------------------------------------
# 2b. L3: a live read spanning two flushes is FLAGGED, not silently mixed
# ---------------------------------------------------------------------------
class _ScriptedView:
    """A fake segment whose full pass N returns the N-th value set."""

    def __init__(self, passes):
        self._passes = passes
        self._i = 0

    def __getitem__(self, idx):
        current = self._passes[min(self._i, len(self._passes) - 1)]
        if idx == len(zgph._OWNER_STATS_LAYOUT) - 1:
            self._i += 1
        return float(current.get(idx, 0.0))


def _index_of(name):
    for i, (n, _k) in enumerate(zgph._OWNER_STATS_LAYOUT):
        if n == name:
            return i
    raise KeyError(name)


def test_live_read_flags_two_disagreeing_passes():
    idx_done = _index_of("requests_done")
    idx_samples = _index_of("vram_samples")
    view = _ScriptedView([
        {idx_done: 8.0, idx_samples: 1.0},
        {idx_done: 16.0, idx_samples: 2.0},
        {idx_done: 16.0, idx_samples: 2.0},
    ])
    block = zgph._vram_block(zgph._stats_values(view))
    assert block["read_consistency"] == "possibly_torn"
    values = zgph._stats_values(_ScriptedView([
        {idx_done: 8.0, idx_samples: 1.0},
    ]))
    assert values["_read_consistent"] is True


# ---------------------------------------------------------------------------
# 3. cadence: sparse by construction, bounded under failure
# ---------------------------------------------------------------------------
def test_cadence_is_first_then_every_n():
    assert zgph.OWNER_VRAM_SAMPLE_EVERY >= 64
    assert zgph.vram_sample_due(0, 0) is False
    assert zgph.vram_sample_due(1, 0) is True          # first served request
    assert zgph.vram_sample_due(2, 1) is False
    assert zgph.vram_sample_due(63, 1) is False
    assert zgph.vram_sample_due(64, 1) is True
    assert zgph.vram_sample_due(127, 2) is False
    assert zgph.vram_sample_due(128, 2) is True


def test_cadence_bounds_the_attempts_even_when_every_probe_fails():
    """A dead probe is retried at the cadence, NOT on every request."""
    attempts = 0
    for done in range(1, 1579):                       # 526 pairs x 3 channels
        if zgph.vram_sample_due(done, attempts):
            attempts += 1
    assert attempts == 1 + 1578 // zgph.OWNER_VRAM_SAMPLE_EVERY
    assert attempts <= 1 + 1578 // 64


def test_owner_stats_block_stays_small():
    assert zgph.OWNER_STATS_BYTES == 8 * zgph.OWNER_STATS_WORDS
    assert zgph.OWNER_STATS_BYTES <= 512
    assert len(zgph._OWNER_STATS_LAYOUT) == zgph.OWNER_STATS_WORDS


# ---------------------------------------------------------------------------
# 4. interpretation: post-OWNER-STARTUP arithmetic (review-0 F1)
# ---------------------------------------------------------------------------
def _vram_block_from(*samples):
    stats = zgph._owner_stats_words()
    for done, sample in samples:
        zgph._merge_vram_sample(stats, sample, done)
    return zgph._vram_block(stats)


def test_benchmark_benign_owner_startup_context_does_not_signal():
    """REGRESSION (review-0 F1): a healthy run with its own 300 MiB context.

    admission_free 7000, owner-startup free 6700 (the context), sampled min 6600,
    pool reserved 0 -> 80 MiB. The old arithmetic reported ``non_pool = 320 MiB``
    and raised an "external pressure" signal. The honest figures are: the free
    drop since ADMISSION is 400 MiB (context included), the drop since STARTUP is
    100 MiB and 80 MiB of it is the owner's own pool => 20 MiB of unexplained
    growth, which is below the bounded hint floor.
    """
    vram = _vram_block_from(
        (0, _sample(6700 * _MIB, 4 * _MIB, 0)),
        (64, _sample(6600 * _MIB, 8 * _MIB, 80 * _MIB)),
    )
    obs = zgph.summarize_vram_pressure(
        vram, vram_free_at_admission=7000 * _MIB,
        device_bound_bytes=300 * _MIB)
    assert obs["baseline_source"] == "owner_startup"
    # kept, and honestly labelled as including the owner's own context
    assert obs["free_drop_since_admission_sampled_bytes"] == 400 * _MIB
    assert obs["free_startup_sampled_bytes"] == 6700 * _MIB
    assert obs["pool_total_startup_sampled_bytes"] == 0
    assert obs["post_startup_free_drop_sampled_bytes"] == 100 * _MIB
    assert obs["post_startup_pool_growth_sampled_bytes"] == 80 * _MIB
    assert obs["non_pool_device_growth_sampled_bytes"] == 20 * _MIB
    assert "non_pool_device_growth_sampled" not in obs["signals"]
    # the pool cache hint is NEUTRAL and says so
    assert "pool_cache_dominant_sampled" in obs["signals"]
    assert "NEUTRAL" in obs["signal_labels"]["pool_cache_dominant_sampled"]
    assert "not a proven external cause" in (
        obs["signal_labels"]["non_pool_device_growth_sampled"])


def test_true_post_startup_non_pool_drop_512_mib_does_signal():
    """A real 512 MiB that appeared after startup OUTSIDE the pool must be seen."""
    vram = _vram_block_from(
        (0, _sample(6700 * _MIB, 4 * _MIB, 0)),
        (64, _sample(6108 * _MIB, 4 * _MIB, 80 * _MIB)),
    )
    obs = zgph.summarize_vram_pressure(
        vram, vram_free_at_admission=7000 * _MIB,
        device_bound_bytes=300 * _MIB)
    assert obs["post_startup_free_drop_sampled_bytes"] == 592 * _MIB
    assert obs["post_startup_pool_growth_sampled_bytes"] == 80 * _MIB
    assert obs["non_pool_device_growth_sampled_bytes"] == 512 * _MIB
    assert "non_pool_device_growth_sampled" in obs["signals"]
    # live growth is flat here: only the non-pool hint must fire
    assert "owner_live_bytes_increasing" not in obs["signals"]


def test_summarize_compares_bound_and_headroom():
    vram = _vram_block_from(
        (0, _sample(7 * _GIB, 50 * _MIB, 100 * _MIB)),
        (1, _sample(6 * _GIB, 60 * _MIB, 300 * _MIB)),
        (64, _sample(4 * _GIB, 450 * _MIB, 900 * _MIB)),
    )
    obs = zgph.summarize_vram_pressure(
        vram, vram_free_at_admission=7 * _GIB,
        device_bound_bytes=300 * _MIB, headroom_bytes=256 * _MIB)
    assert obs["available"] is True
    assert obs["basis"] == "sparse_samples_not_global_peaks"
    assert obs["admitted_bound_bytes"] == 300 * _MIB
    assert obs["free_min_sampled_bytes"] == 4 * _GIB
    assert obs["free_above_headroom_sampled_bytes"] == 4 * _GIB - 256 * _MIB
    assert obs["pool_reserved_vs_bound_ratio_sampled"] == pytest.approx(3.0)
    # startup 7 GiB / pool 100 MiB -> min 4 GiB / pool 900 MiB at that instant
    assert obs["post_startup_free_drop_sampled_bytes"] == 3 * _GIB
    assert obs["post_startup_pool_growth_sampled_bytes"] == 800 * _MIB
    assert obs["non_pool_device_growth_sampled_bytes"] == 3 * _GIB - 800 * _MIB
    assert "pool_reserved_above_admitted_bound" in obs["signals"]
    assert "owner_live_bytes_increasing" in obs["signals"]
    assert "non_pool_device_growth_sampled" in obs["signals"]
    assert any("never an admission input" in n for n in obs["notes"])
    assert any("OWN startup" in n for n in obs["notes"])


def test_summarize_is_none_without_samples():
    obs = zgph.summarize_vram_pressure(zgph.read_owner_stats(None).get("vram"))
    assert obs["available"] is False
    assert obs["signals"] == []
    assert obs["baseline_source"] is None
    assert "non_pool_device_growth_last_sampled_bytes" not in obs
    for key in ("admitted_bound_bytes", "free_min_sampled_bytes",
                "pool_used_max_sampled_bytes",
                "non_pool_device_growth_sampled_bytes",
                "post_startup_free_drop_sampled_bytes",
                "free_drop_since_admission_sampled_bytes",
                "free_above_headroom_sampled_bytes",
                "pool_reserved_vs_bound_ratio_sampled"):
        assert obs[key] is None, key


# ---------------------------------------------------------------------------
# 5. durable line + bounded parent sightings
# ---------------------------------------------------------------------------
def _owner_profile_stub():
    vram = _vram_block_from(
        (0, _sample(7 * _GIB, 50 * _MIB, 100 * _MIB)),
        (1, _sample(6 * _GIB, 60 * _MIB, 300 * _MIB)),
        (64, _sample(4 * _GIB, 450 * _MIB, 900 * _MIB)),
    )
    return {
        "available": True,
        "requests_done": 1578,
        "coords_cache_slots": 1,
        "coords_cache_bytes": 4 * _MIB,
        "vram": vram,
    }


def _stub_observed(owner):
    return zgph.summarize_vram_pressure(
        owner["vram"], vram_free_at_admission=7 * _GIB,
        device_bound_bytes=300 * _MIB)


def test_durable_vram_line_is_one_compact_line():
    owner = _owner_profile_stub()
    line = zph._render_gpu_vram_line(owner, _stub_observed(owner))
    assert line is not None
    assert "\n" not in line
    assert line.startswith("[ZEGRID][VRAM]")
    assert len(line) <= 900, "one line, not a dump"
    for needle in ("samples=3", "every=64req", "free_MiB(first=7168.0",
                   "used_last=450.0", "reserved_first=100.0",
                   "reserved_last=900.0", "cached_last=450.0",
                   "requests=1578", "since_startup(base=owner_startup",
                   "free_drop_MiB=", "pool_growth_MiB=", "non_pool_growth_MiB=",
                   "since_admission_free_drop_MiB=3072.0",
                   "includes owner context",
                   "signals=", "SAMPLED", "NOT global peaks",
                   "not a proven "):
        assert needle in line, needle
    # nothing measured -> no invented line
    assert zph._render_gpu_vram_line({"vram": {"available": False}}) is None
    assert zph._render_gpu_vram_line(None) is None
    assert zph._render_gpu_vram_line({}) is None


class _Handle:
    def __init__(self, owner):
        self._owner = owner
        self.device_bound_bytes = 300 * _MIB
        self.vram_free_bytes = 7 * _GIB

    def owner_profile(self):
        return dict(self._owner)


def test_sparse_progress_emits_a_bounded_number_of_lines():
    emitted: list = []
    seen: list = []

    def progress(done, total):
        seen.append((done, total))

    wrapped = zph._wrap_sparse_vram_progress(
        progress, _Handle(_owner_profile_stub()),
        lambda msg, level="INFO": emitted.append((msg, level)))
    for done in range(1, 201):
        wrapped(done, 200)
    # the original callback is untouched (same calls, same order)
    assert seen == [(d, 200) for d in range(1, 201)]
    # a CONSTANT amount of extra logging, whatever the pair count
    assert len(emitted) == zph._GPU_VRAM_LOG_LINES
    assert all(lv == "WARN" for _m, lv in emitted)
    assert all(m.startswith("[ZEGRID][VRAM]") and "\n" not in m
               for m, _lv in emitted)
    # the sparse lines carry the same post-startup figures as the final line
    assert all("since_startup(base=owner_startup" in m for m, _lv in emitted)


def test_sparse_progress_is_silent_without_an_owner_sample():
    emitted: list = []
    wrapped = zph._wrap_sparse_vram_progress(
        lambda done, total: None,
        _Handle({"available": False, "vram": {"available": False}}),
        lambda msg, level="INFO": emitted.append((msg, level)))
    for done in range(1, 51):
        wrapped(done, 50)
    assert emitted == []


# ---------------------------------------------------------------------------
# 6. manifest/profile serialization
# ---------------------------------------------------------------------------
def test_profile_serialization_carries_the_vram_block():
    owner = _owner_profile_stub()
    prof = zph._aggregate_gpu_profiling([], owner, None, 0)
    assert prof["owner"]["vram"]["available"] is True
    assert prof["owner"]["vram"]["pool_used_max_sampled_bytes"] == 450 * _MIB
    assert prof["owner"]["vram"]["free_startup_bytes"] == 7 * _GIB
    round_trip = json.loads(json.dumps(prof, sort_keys=True))
    assert round_trip["owner"]["vram"] == prof["owner"]["vram"]
    # a run with no owner keeps the honest unavailable block
    none_prof = zph._aggregate_gpu_profiling([], None, None, 0)
    assert none_prof["owner"]["available"] is False


# ---------------------------------------------------------------------------
# 7. end to end: a REAL owner loop with a stubbed cupy + pool
# ---------------------------------------------------------------------------
_OWNER_VRAM_STUB = r'''
import json, os, sys, threading, types
sys.path.insert(0, {src!r})
import multiprocessing as mp
from multiprocessing import shared_memory as shm

import numpy as np
from scipy.ndimage import map_coordinates as scipy_map

from zemosaic.core.zegrid import gpu_photometry as zgph

MIB = 1024 * 1024
GIB = 1024 * MIB

# driver free follows the call sequence: identity probe, startup sample,
# first-request sample, terminal sample.
FREE = [7 * GIB, 6 * GIB, 5 * GIB, 4 * GIB]
USED = [1 * MIB, 3 * MIB, 5 * MIB]
RESERVED = [2 * MIB, 6 * MIB, 8 * MIB]


class _Pool:
    _i = [0]
    def used_bytes(self):
        return USED[min(_Pool._i[0], len(USED) - 1)]
    def total_bytes(self):
        i = min(_Pool._i[0], len(RESERVED) - 1)
        _Pool._i[0] += 1
        return RESERVED[i]


class _Event:
    _clock = [0.0]
    def __init__(self):
        self.stamp = None
    def record(self):
        _Event._clock[0] += 1.0
        self.stamp = _Event._clock[0]
    def elapsed_time(self, other):
        return float(other.stamp - self.stamp)


class _Runtime:
    _i = [0]
    def getDeviceProperties(self, i):
        return {{"name": "STUB GPU", "pciBusID": "0000:01:00.0"}}
    def getDevice(self):
        return 0
    def getDeviceCount(self):
        return 1
    def memGetInfo(self):
        i = min(_Runtime._i[0], len(FREE) - 1)
        _Runtime._i[0] += 1
        return (FREE[i], 8 * GIB)
    def deviceGetPCIBusId(self, i):
        return "0000:01:00.0"


cupy = types.ModuleType("cupy")
cupy.__version__ = "stub"
cupy.cuda = types.SimpleNamespace(runtime=_Runtime(), Event=_Event)
cupy.asarray = lambda a: np.array(a, copy=True)
cupy.asnumpy = lambda a: np.array(a, copy=True)
cupy.get_default_memory_pool = lambda: _Pool()
cupyx = types.ModuleType("cupyx")
cupyx_scipy = types.ModuleType("cupyx.scipy")
cupyx_ndimage = types.ModuleType("cupyx.scipy.ndimage")
cupyx_ndimage.map_coordinates = (
    lambda a, c, order=1, mode="constant", cval=np.nan:
    scipy_map(np.asarray(a), np.asarray(c), order=order, mode=mode, cval=cval)
)
sys.modules["cupy"] = cupy
sys.modules["cupyx"] = cupyx
sys.modules["cupyx.scipy"] = cupyx_scipy
sys.modules["cupyx.scipy.ndimage"] = cupyx_ndimage

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, 64, 64
token = "p6vram_%d" % os.getpid()
names = [
    ("meta", slots * zgph._META_LEN * 4),
    ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8),
    ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4),
    ("stats", zgph.OWNER_STATS_BYTES),
]
segs = [shm.SharedMemory(name="%s_%s" % (token, n), create=True, size=s)
        for n, s in names]
free_q = ctx.Queue()
free_q.put(0)
payload = {{
    "slots": slots,
    "max_src_px": max_src,
    "max_area_px": max_area,
    "meta_name": segs[0].name,
    "src_name": segs[1].name,
    "coords_name": segs[2].name,
    "out_name": segs[3].name,
    "ctl_name": segs[4].name,
    "stats_name": segs[5].name,
    "ev_req": [ctx.Event()],
    "ev_done": [ctx.Event()],
    "free_q": free_q,
    "req_q": ctx.Queue(),
    "stop": ctx.Event(),
}}
ready = ctx.Queue()
owner = threading.Thread(
    target=zgph._owner_main,
    args=(payload, {{"uuid": None, "pci_bus_id": None}}, ready),
    daemon=True,
)
owner.start()
startup_msg = ready.get(timeout=30)
client = zgph._Client(payload)
src = np.arange(64, dtype=np.float64).reshape(8, 8)
coords = np.array([[0.0, 1.5, 3.2], [0.0, 2.5, 4.7]], dtype=np.float64)
values = client.map_channel(src, coords)
expected = scipy_map(src, coords, order=1, mode="constant", cval=np.nan)
payload["stop"].set()
payload["req_q"].put(-1)
owner.join(30)
stats_view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                        buffer=segs[5].buf)
stats = zgph.read_owner_stats(stats_view)
live = stats["vram"]
derived = zgph.summarize_vram_pressure(
    live, vram_free_at_admission=7 * GIB, device_bound_bytes=300 * MIB)
out = {{
    "owner_alive": owner.is_alive(),
    "ready_ok": bool(startup_msg.get("ok")),
    "values_equal": bool(np.allclose(values, expected, equal_nan=True)),
    "stats": stats,
    "live": live,
    "derived": derived,
}}
client.close()
for s in segs:
    try:
        s.close()
        s.unlink()
    except Exception:
        pass
print(json.dumps(out))
'''


def test_owner_loop_publishes_sparse_vram_gauges(tmp_path):
    script = _OWNER_VRAM_STUB.format(src=SRC)
    path = tmp_path / "owner_vram_stub.py"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["owner_alive"] is False
    assert payload["ready_ok"] is True
    # science untouched: the served plane is the exact scipy result
    assert payload["values_equal"] is True

    stats = payload["stats"]
    vram = stats["vram"]
    assert stats["requests_done"] == 1
    # startup + first served request + terminal == 3 samples, no failure
    assert vram["samples"] == 3
    assert vram["sample_errors"] == 0
    assert vram["error_reasons"] == []
    assert vram["cadence_requests"] == zgph.OWNER_VRAM_SAMPLE_EVERY
    # driver view from the sample sequence (identity probe consumed FREE[0])
    assert vram["free_first_bytes"] == 6 * _GIB
    assert vram["free_min_sampled_bytes"] == 4 * _GIB
    assert vram["free_last_bytes"] == 4 * _GIB
    assert vram["total_bytes"] == 8 * _GIB
    # this owner's pool: used grows 1 -> 3 -> 5 MiB, reserved 2 -> 6 -> 8 MiB
    assert vram["pool_used_first_bytes"] == 1 * _MIB
    assert vram["pool_used_last_bytes"] == 5 * _MIB
    assert vram["pool_used_max_sampled_bytes"] == 5 * _MIB
    assert vram["pool_total_first_bytes"] == 2 * _MIB
    assert vram["pool_total_last_bytes"] == 8 * _MIB
    assert vram["pool_total_max_sampled_bytes"] == 8 * _MIB
    assert vram["pool_cached_last_bytes"] == 3 * _MIB
    assert vram["last_pool_pair"] == "same_sample"
    assert vram["last_sample_request"] is not None
    # the POST-STARTUP baseline is the request-0 sample, not the first request
    assert vram["baseline_source"] == "owner_startup"
    assert vram["free_startup_bytes"] == 6 * _GIB
    assert vram["pool_total_startup_bytes"] == 2 * _MIB
    # matched pair at the free-min instant (free 4 GiB happened at the terminal
    # sample, where the pool held 8 MiB)
    assert vram["pool_total_at_free_min_bytes"] == 8 * _MIB
    # the LIVE reader (parent view of the same segment) agrees
    assert payload["live"]["samples"] == vram["samples"]
    assert payload["live"]["pool_used_max_sampled_bytes"] == 5 * _MIB
    derived = payload["derived"]
    assert derived["baseline_source"] == "owner_startup"
    assert derived["post_startup_free_drop_sampled_bytes"] == 2 * _GIB
    assert derived["post_startup_pool_growth_sampled_bytes"] == 6 * _MIB
    assert derived["non_pool_device_growth_sampled_bytes"] == 2 * _GIB - 6 * _MIB
    assert derived["free_drop_since_admission_sampled_bytes"] == 3 * _GIB
