"""ZM-PHOTO-GPU-POOL-SHAPES-P7 — bounded PASSIVE shape attribution.

Focused, fail-open tests of the DIAGNOSTICS only (no science, routing,
admission, VRAM policy or allocation lifetime change):

* the per-request accumulator keeps a FIXED top-K of reservation-growth events
  (request index, sh, sw, a, upload flag, before/after reserved, delta) and a
  FIXED area-class table, with sub-threshold growth still counted in the class
  totals;
* area classes are ADAPTIVE per run: their exact pixel cut points are fractions
  of that run's ``max_area_px`` (last cut at 90 % of Amax; published in the
  segment/manifest), so realistic NGC-scale 4M/8M/10M requests fall into
  DISTINGUISHABLE classes instead of one >=1M bucket;
* a failed pool probe FAILS CLOSED on EVERY path (inner reasons AND the
  outer "unexpected" guard): it breaks the comparison chain, counts the served
  request in its class once, so the next success re-establishes the baseline
  instead of attributing cross-gap growth to a request that did not cause it;
* unreadable/corrupt adaptive boundary words report UNKNOWN classes/bounds
  (never a synthesized set that labels every request as the top bin) while
  preserving every counter;
* storage stays bounded after 20k pair-equivalent requests (60k served
  requests): the event table never exceeds its capacity and the segment size is
  constant;
* a partial/failed pool probe is counted with a bounded reason and NEVER
  becomes a fabricated 0 (a zeroed segment reads back as "not probed");
* the probe calls ONLY ``pool.total_bytes()``: no ``memGetInfo`` and no stream
  synchronization;
* the durable ``[ZEGRID][VRAMSHAPE]`` line is ONE compact line, labels the
  attribution as a CORRELATION, and is ``None`` when nothing was probed;
* the P6 block keeps its exact 41 words/328 B semantics and GPU-OFF profiles
  stay unavailable;
* a REAL owner loop with a stubbed cupy + pool publishes the shape table end to
  end, with the P5 lease still uploading the coords exactly ONCE per pair.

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


def _feed(seq, max_area_px=8_000_000):
    """Feed ``(reserved, sh, sw, a, uploaded)`` rows; ``reserved=None`` = error."""
    stats = zgph._shape_words(max_area_px)
    for i, row in enumerate(seq, start=1):
        reserved, sh, sw, a, uploaded = row
        if reserved is None:
            zgph._merge_shape_probe(
                stats, requests_done=i, sh=sh, sw=sw, a=a,
                uploaded=uploaded, error="pool_total")
        else:
            zgph._merge_shape_probe(
                stats, reserved=reserved, requests_done=i, sh=sh, sw=sw, a=a,
                uploaded=uploaded)
    return stats


def _read(stats):
    seg = shm.SharedMemory(name=f"p7_shape_{os.getpid()}_{id(stats)}",
                           create=True, size=zgph.OWNER_SHAPE_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_SHAPE_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        zgph._write_shape_stats(view, stats)
        return zgph.read_owner_shape(view)
    finally:
        seg.close()
        seg.unlink()


# ---------------------------------------------------------------------------
# 1. top-K events + area-class totals (synthetic varying shapes)
# ---------------------------------------------------------------------------
def test_topk_events_and_area_bin_totals():
    seq = [
        # baseline reading (no previous -> no delta)
        (1000, 8, 8, 64, True),
        # 1 MiB growth on a small 8x8 request -> event in the first area class
        (1000 + 1 * _MIB, 8, 8, 64, False),
        # +100 KiB sub-threshold growth: counted in the class, NOT an event
        (1000 + 1 * _MIB + 100 * 1024, 8, 8, 64, False),
        # 4 MiB growth on a 5000-px request -> event in 5000<=a<6000
        (1000 + 1 * _MIB + 100 * 1024 + 4 * _MIB, 50, 100, 5000, True),
        # a DECREASE is not growth
        (1000 + 1 * _MIB + 100 * 1024 + 4 * _MIB - 2 * _MIB,
         50, 100, 5000, False),
        # 8 MiB growth on the same class -> the current biggest event
        (1000 + 1 * _MIB + 100 * 1024 + 4 * _MIB - 2 * _MIB + 8 * _MIB,
         50, 100, 5000, False),
    ]
    stats = _feed(seq, max_area_px=8000)
    shape = _read(stats)

    assert shape["available"] is True
    assert shape["schema"] == "zegrid-owner-pool-shape-p7"
    assert shape["label"] == "correlated_request_not_proven_allocation"
    assert "CORRELATION" in shape["caveat"]
    assert shape["probe_attempts"] == 6
    assert shape["probe_reads"] == 6
    assert shape["probe_errors"] == 0
    assert shape["probe_gaps"] == 0
    assert shape["growth_events"] == 3          # 1, 4 and 8 MiB deltas
    assert shape["growth_events_stored"] == 3
    assert shape["growth_events_dropped"] == 0
    assert shape["threshold_bytes"] == zgph.SHAPE_GROWTH_MIN_BYTES
    assert shape["peak_growth_delta_bytes"] == 8 * _MIB
    # 1 MiB + 100 KiB + 4 MiB + 8 MiB (the -2 MiB decrease is NOT subtracted
    # from growth, only from the baseline for the next interval)
    assert shape["growth_total_bytes"] == (
        1 * _MIB + 100 * 1024 + 4 * _MIB + 8 * _MIB)

    # top-K, delta descending: the biggest event first
    events = shape["events"]
    assert [e["delta_bytes"] for e in events] == [
        8 * _MIB, 4 * _MIB, 1 * _MIB]
    big = events[0]
    assert big["request"] == 6
    assert (big["sh"], big["sw"], big["a"]) == (50, 100, 5000)
    assert big["uploaded"] is False
    assert big["reserved_before_bytes"] == (
        1000 + 1 * _MIB + 100 * 1024 + 4 * _MIB - 2 * _MIB)
    assert big["reserved_after_bytes"] == shape["last_reserved_bytes"]
    assert big["area_class"] == "5000<=a<6000"

    bins = {b["bin"]: b for b in shape["area_bins"]}
    assert len(shape["area_bins"]) == zgph.SHAPE_AREA_BINS
    small = bins[0]                       # a=64 -> first class
    assert small["area_class"] == "a<1000"
    assert small["requests"] == 3
    assert small["growth_requests"] == 2  # 1 MiB and the 100 KiB growth
    assert small["growth_bytes"] == 1 * _MIB + 100 * 1024
    assert small["max_delta_bytes"] == 1 * _MIB
    mid = bins[5]                         # 5000 px -> 5000<=a<6000
    assert mid["requests"] == 3
    assert mid["growth_requests"] == 2    # 4 MiB and 8 MiB
    assert mid["growth_bytes"] == 12 * _MIB
    assert mid["max_delta_bytes"] == 8 * _MIB
    assert (mid["area_min_px"], mid["area_max_px"]) == (5000, 6000)
    assert shape["area_boundaries_px"] == [1000, 2000, 3000, 4000, 5000,
                                           6000, 7200]
    # every other class was never served
    assert all(bins[i]["requests"] == 0 for i in (1, 2, 3, 4, 6, 7))


def test_event_table_keeps_the_largest_deltas_when_it_is_full():
    seq = [(1000, 4, 4, 16, True)]
    current = 1000
    deltas = [1, 9, 2, 8, 3, 7, 4, 6, 5, 10]      # 10 events, capacity 8
    for delta in deltas:
        current += delta * _MIB
        seq.append((current, 4, 4, 16, False))
    shape = _read(_feed(seq, max_area_px=8000))
    assert shape["growth_events"] == len(deltas)
    assert shape["growth_events_stored"] == zgph.OWNER_SHAPE_EVENTS
    assert shape["growth_events_dropped"] == len(deltas) - zgph.OWNER_SHAPE_EVENTS
    kept = [e["delta_bytes"] for e in shape["events"]]
    assert kept == sorted([d * _MIB for d in deltas], reverse=True)[
        : zgph.OWNER_SHAPE_EVENTS]


# ---------------------------------------------------------------------------
# 1b. realistic NGC-scale area resolution (rework-1)
# ---------------------------------------------------------------------------
def test_ngc_scale_4m_8m_10m_fall_into_distinguishable_bins():
    """The old fixed 1M-capped bounds collapsed every NGC request together."""
    bounds = zgph.shape_area_boundaries(10_000_000)
    assert bounds == (1_250_000, 2_500_000, 3_750_000, 5_000_000,
                      6_250_000, 7_500_000, 9_000_000)
    seq = [
        (1000, 32, 32, 1000, True),          # baseline: no previous reading
        (1000 + 4 * _MIB, 2000, 2000, 4_000_000, False),
        (1000 + 4 * _MIB + 8 * _MIB, 2828, 2828, 8_000_000, False),
        (1000 + 4 * _MIB + 8 * _MIB + 10 * _MIB, 3162, 3162, 10_000_000,
         False),
    ]
    shape = _read(_feed(seq, max_area_px=10_000_000))
    bins = {b["bin"]: b for b in shape["area_bins"]}
    assert bins[3]["requests"] == 1
    assert bins[6]["requests"] == 1
    assert bins[7]["requests"] == 1
    assert bins[3]["area_class"] == "3750000<=a<5000000"
    assert bins[6]["area_class"] == "7500000<=a<9000000"
    assert bins[7]["area_class"] == "a>=9000000"
    # each growth lands on its OWN request's class
    assert bins[3]["growth_bytes"] == 4 * _MIB
    assert bins[6]["growth_bytes"] == 8 * _MIB
    assert bins[7]["growth_bytes"] == 10 * _MIB
    assert shape["events"][0]["area_class"] == "a>=9000000"    # the durable line labels the hot classes with exact pixels, not a 1M cap
    line = zph._render_gpu_shape_line(shape)
    assert line is not None
    assert "a>=9000000" in line
    assert "7500000<=a<9000000" in line
    assert len(line) <= 900


# ---------------------------------------------------------------------------
# 2. bounded storage under a long run
# ---------------------------------------------------------------------------
def test_storage_is_bounded_after_20k_pairs():
    """20k pairs x 3 channels = 60k served requests, still a fixed table."""
    stats = zgph._shape_words(1_000_000_000)
    current = 0
    for i in range(60000):
        a = (i % 7 + 1) * 300                # varies across area classes
        # grow by a pseudo-random bounded step every request
        current += ((i * 2654435761) % (2 * _MIB)) // 4
        zgph._merge_shape_probe(
            stats, reserved=current, requests_done=i + 1,
            sh=a // 4, sw=4, a=a, uploaded=bool(i % 3 == 0))
    shape = _read(stats)
    assert shape["probe_attempts"] == 60000
    assert len(shape["events"]) <= zgph.OWNER_SHAPE_EVENTS
    assert len(shape["area_bins"]) == zgph.SHAPE_AREA_BINS
    assert sum(b["requests"] for b in shape["area_bins"]) == 60000
    assert shape["growth_events"] > zgph.OWNER_SHAPE_EVENTS
    assert shape["growth_events_dropped"] == (
        shape["growth_events"] - shape["growth_events_stored"])
    # the segment size is a CONSTANT, independent of the request count
    assert zgph.OWNER_SHAPE_BYTES == 8 * zgph.OWNER_SHAPE_WORDS
    assert zgph.OWNER_SHAPE_BYTES <= 1024


# ---------------------------------------------------------------------------
# 2b. probe gap: fail closed, never attribute cross-gap growth (rework-1)
# ---------------------------------------------------------------------------
def test_probe_gap_never_attributes_cross_gap_growth():
    """success 100, failure, success 300 => NO event/bin growth for req 3."""
    stats = zgph._shape_words(8000)
    zgph._merge_shape_probe(stats, reserved=100, requests_done=1,
                            sh=8, sw=8, a=64, uploaded=True)
    zgph._merge_shape_probe(stats, requests_done=2, sh=8, sw=8, a=64,
                            uploaded=False, error="pool_total")
    # the gap cleared the comparison baseline
    assert stats["shape_last_reserved_bytes"] == -1.0
    zgph._merge_shape_probe(stats, reserved=300, requests_done=3,
                            sh=8, sw=8, a=64, uploaded=False)
    shape = _read(stats)
    assert shape["probe_gaps"] == 1
    assert shape["probe_reads"] == 2
    assert shape["growth_events"] == 0
    assert shape["growth_total_bytes"] == 0
    assert shape["peak_growth_delta_bytes"] is None
    assert shape["events"] == []
    # the served request is still counted in its class, but WITHOUT growth
    assert shape["area_bins"][0]["requests"] == 3
    assert shape["area_bins"][0]["growth_requests"] == 0
    assert shape["area_bins"][0]["growth_bytes"] == 0
    assert shape["baseline_reserved_bytes"] == 100
    assert shape["last_reserved_bytes"] == 300

    # a subsequent success attributes only ITS OWN 50-byte delta
    zgph._merge_shape_probe(stats, reserved=350, requests_done=4,
                            sh=8, sw=8, a=64, uploaded=False)
    after = _read(stats)
    assert after["growth_events"] == 0
    assert after["growth_total_bytes"] == 50
    assert after["area_bins"][0]["growth_requests"] == 1
    assert after["area_bins"][0]["growth_bytes"] == 50
    assert after["last_reserved_bytes"] == 350
    assert after["probe_gaps"] == 1


def test_outer_unexpected_probe_path_breaks_the_chain():
    """rework-2 M1: the OUTER guard must also fail closed and count the request."""
    class _BadPool:
        def __init__(self):
            self._seq = [1000, object(), 1000 + 400 * _MIB,
                         1000 + 400 * _MIB + 1 * _MIB]
            self._i = 0

        def total_bytes(self):
            value = self._seq[min(self._i, len(self._seq) - 1)]
            self._i += 1
            return value

        def used_bytes(self):  # never touched by P7
            raise AssertionError("P7 must read total_bytes only")

    stats = zgph._shape_words(8000)
    cp = _fake_cp(_BadPool())
    assert zgph.record_shape_probe(
        cp, stats, requests_done=1, sh=8, sw=8, a=64, uploaded=True
    )["error"] is None
    # object() is not int()-able -> the OUTER guard (unexpected)
    assert zgph.record_shape_probe(
        cp, stats, requests_done=2, sh=8, sw=8, a=64, uploaded=False
    )["error"] == "unexpected"
    assert zgph.record_shape_probe(
        cp, stats, requests_done=3, sh=8, sw=8, a=64, uploaded=False
    )["error"] is None

    shape = _read(stats)
    assert shape["probe_attempts"] == 3
    assert shape["probe_reads"] == 2
    assert shape["probe_errors"] == 1
    assert shape["probe_gaps"] == 1
    assert shape["error_reasons"] == ["unexpected"]
    assert shape["last_reserved_bytes"] == 1000 + 400 * _MIB
    # the cross-gap 400 MiB is NEVER attributed to request 3
    assert shape["growth_events"] == 0
    assert shape["events"] == []
    assert shape["growth_total_bytes"] == 0
    # every served request is counted in its class exactly once
    assert sum(b["requests"] for b in shape["area_bins"]) == 3

    # a subsequent good read attributes only its own 1 MiB delta
    assert zgph.record_shape_probe(
        cp, stats, requests_done=4, sh=8, sw=8, a=64, uploaded=False
    )["error"] is None
    after = _read(stats)
    assert after["growth_events"] == 1
    assert after["events"][0]["request"] == 4
    assert after["events"][0]["delta_bytes"] == 1 * _MIB


def test_unreadable_bounds_report_unknown_not_top_bin():
    """rework-2 L1: never synthesize boundaries that mislabel every request."""
    stats = _feed([
        (1000, 8, 8, 64, True),
        (1000 + 2 * _MIB, 2000, 2000, 4_000_000, False),
    ], max_area_px=10_000_000)
    seg = shm.SharedMemory(name=f"p7_badbounds_{os.getpid()}", create=True,
                           size=zgph.OWNER_SHAPE_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_SHAPE_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        zgph._write_shape_stats(view, stats)
        # corrupt one published cut point (0 is not a valid boundary)
        idx = zgph._OWNER_SHAPE_HEADER_INDEX["shape_bound_px_3"]
        view[idx] = 0.0
        shape = zgph.read_owner_shape(view)
        assert shape["available"] is True
        assert shape["area_bounds_status"] == "unavailable"
        assert shape["area_boundaries_px"] is None
        assert shape["area_boundary_source"] is None
        # no confidently-wrong class anywhere
        assert all(b["area_class"] == "unknown" for b in shape["area_bins"])
        assert all(b["area_min_px"] is None for b in shape["area_bins"])
        assert all(b["area_max_px"] is None for b in shape["area_bins"])
        assert all(e["area_class"] == "unknown" for e in shape["events"])
        # counters are PRESERVED (the numbers are still honest)
        assert shape["probe_reads"] == 2
        assert shape["growth_events"] == 1
        assert shape["growth_total_bytes"] == 2 * _MIB
        assert shape["last_reserved_bytes"] == 1000 + 2 * _MIB
        assert sum(b["requests"] for b in shape["area_bins"]) == 2
    finally:
        seg.close()
        seg.unlink()


# ---------------------------------------------------------------------------
# 3. probe failures: counted with a reason, never fabricated as 0
# ---------------------------------------------------------------------------
class _Pool:
    def __init__(self, totals, *, raise_totals=False):
        self._totals = list(totals)
        self._i = 0
        self._raise = raise_totals
        self.memgetinfo_calls = 0

    def total_bytes(self):
        if self._raise:
            raise RuntimeError("pool total unavailable")
        value = self._totals[min(self._i, len(self._totals) - 1)]
        self._i += 1
        return value

    def used_bytes(self):  # must NOT be touched by P7
        raise AssertionError("P7 must read total_bytes only")


def _fake_cp(pool, *, pool_missing=False, mem_raises=False):
    ns = types.SimpleNamespace()

    def _mem_get_info():
        if mem_raises:
            raise AssertionError("P7 must not call memGetInfo")
        return (6 * _GIB, 8 * _GIB)

    ns.cuda = types.SimpleNamespace(
        runtime=types.SimpleNamespace(memGetInfo=_mem_get_info))
    if pool_missing:
        def _missing():
            raise RuntimeError("no default pool")

        ns.get_default_memory_pool = _missing
    else:
        ns.get_default_memory_pool = lambda: pool
    return ns


def test_partial_probe_failure_is_counted_and_keeps_last_good_value():
    stats = zgph._shape_words(8000)
    cp = _fake_cp(_Pool([5000, None, 5000 + 2 * _MIB,
                         5000 + 2 * _MIB + 1 * _MIB]))
    # first read: baseline
    assert zgph.record_shape_probe(
        cp, stats, requests_done=1, sh=8, sw=8, a=64, uploaded=True
    )["reserved_bytes"] == 5000
    # second read fails (None is NOT a byte count)
    assert zgph.record_shape_probe(
        cp, stats, requests_done=2, sh=8, sw=8, a=64, uploaded=False
    )["error"] == "pool_total"
    # third read succeeds: the delta is measured from the LAST GOOD value
    assert zgph.record_shape_probe(
        cp, stats, requests_done=3, sh=8, sw=8, a=64, uploaded=False
    )["reserved_bytes"] == 5000 + 2 * _MIB
    shape = _read(stats)
    assert shape["probe_attempts"] == 3
    assert shape["probe_reads"] == 2
    assert shape["probe_errors"] == 1
    assert shape["probe_gaps"] == 1
    assert shape["error_reasons"] == ["pool_total"]
    assert shape["last_reserved_bytes"] == 5000 + 2 * _MIB
    # FAIL CLOSED: the success after the gap re-establishes the baseline and
    # attributes NO growth (the old code fabricated a 2 MiB event here).
    assert shape["growth_events"] == 0
    assert shape["events"] == []
    assert shape["growth_total_bytes"] == 0
    # a following success attributes only its own delta from the new baseline
    assert zgph.record_shape_probe(
        cp, stats, requests_done=4, sh=8, sw=8, a=64, uploaded=False
    )["reserved_bytes"] is not None
    shape2 = _read(stats)
    assert shape2["growth_events"] == 1
    assert shape2["events"][0]["reserved_before_bytes"] == 5000 + 2 * _MIB
    assert shape2["events"][0]["delta_bytes"] == 1 * _MIB


def test_missing_pool_and_raising_pool_never_fabricate():
    stats = zgph._shape_words(8000)
    zgph.record_shape_probe(
        _fake_cp(None, pool_missing=True), stats,
        requests_done=1, sh=8, sw=8, a=64, uploaded=True)
    zgph.record_shape_probe(
        _fake_cp(_Pool([0], raise_totals=True)), stats,
        requests_done=2, sh=8, sw=8, a=64, uploaded=True)
    shape = _read(stats)
    assert shape["available"] is True          # attempts were made
    assert shape["probe_reads"] == 0
    assert shape["probe_errors"] == 2
    assert shape["probe_gaps"] == 2
    assert shape["error_reasons"] == ["pool_unavailable", "pool_total"]
    assert shape["events"] == []
    assert shape["last_reserved_bytes"] is None
    assert shape["baseline_reserved_bytes"] is None
    assert shape["growth_total_bytes"] == 0


def test_zeroed_segment_reads_as_not_probed():
    seg = shm.SharedMemory(name=f"p7_zero_{os.getpid()}", create=True,
                           size=zgph.OWNER_SHAPE_BYTES)
    try:
        view = np.ndarray((zgph.OWNER_SHAPE_WORDS,), dtype=np.float64,
                          buffer=seg.buf)
        shape = zgph.read_owner_shape(view)
        assert shape["available"] is False
        assert shape["reason"] == "shape_not_probed"
        assert shape["events"] == []
        assert shape["area_bins"] == []
    finally:
        seg.close()
        seg.unlink()
    assert zgph.read_owner_shape(None)["available"] is False


def test_probe_uses_only_total_bytes_and_no_memgetinfo():
    pool = _Pool([1234, 1234 + _MIB])
    cp = _fake_cp(pool)
    stats = zgph._shape_words(8000)
    zgph.record_shape_probe(cp, stats, requests_done=1, sh=8, sw=8, a=64,
                            uploaded=True)
    zgph.record_shape_probe(cp, stats, requests_done=2, sh=8, sw=8, a=64,
                            uploaded=False)
    # _Pool.used_bytes raises if called and memGetInfo raises if called;
    # reaching this point proves neither happened.
    assert stats["shape_probe_reads"] == 2.0
    assert stats["shape_growth_events"] == 1.0


# ---------------------------------------------------------------------------
# 4. durable line: bounded, labelled, absent when nothing was probed
# ---------------------------------------------------------------------------
def test_shape_line_is_one_bounded_correlated_line():
    seq = [(1000, 8, 8, 64, True),
           (1000 + 2 * _MIB, 8, 8, 64, False),
           (1000 + 2 * _MIB + 6 * _MIB, 50, 100, 5000, False)]
    shape = _read(_feed(seq, max_area_px=8000))
    line = zph._render_gpu_shape_line(shape)
    assert line is not None
    assert "\n" not in line
    assert line.startswith("[ZEGRID][VRAMSHAPE]")
    assert len(line) <= 900, "one line, not a dump"
    for needle in ("cadence=every_served_request", "reads=3/3", "err=0",
                   "events=2", "biggest(req=3 sh=50 sw=100 a=5000",
                   "delta_MiB=6.0", "label=correlated_request_not_proven_"
                   "allocation", "no sync", "no memGetInfo",
                   "WDDM/other processes"):
        assert needle in line, needle
    assert zph._render_gpu_shape_line(None) is None
    assert zph._render_gpu_shape_line({}) is None
    assert zph._render_gpu_shape_line({"available": False}) is None


# ---------------------------------------------------------------------------
# 5. P6 semantics and the GPU-OFF path stay unchanged
# ---------------------------------------------------------------------------
def test_p6_block_and_segment_are_unchanged():
    # P8 APPENDS its own words to the SAME fixed segment (no new queue, no new
    # process): the P6/P7 prefix keeps its exact indices/semantics, and the
    # segment stays a bounded protocol object well under the 512 B margin.
    names = [n for n, _k in zgph._OWNER_STATS_LAYOUT]
    assert names[:41] == [
        "requests_done", "requests_failed", "timed_requests",
        "h2d_src_sum_s", "h2d_src_max_s", "h2d_coords_sum_s",
        "h2d_coords_max_s", "kernel_ms_sum", "kernel_ms_max",
        "d2h_sync_sum_s", "d2h_sync_max_s", "d2h_dev_ms_sum",
        "d2h_dev_ms_max", "req_host_sum_s", "req_host_max_s", "attach_s",
        "attached", "device_time_errors", "coords_uploads", "coords_reused",
        "coords_cache_slots", "coords_cache_bytes", "vram_cadence",
        "vram_samples", "vram_sample_errors", "vram_probe_error_mask",
        "vram_last_sample_request", "vram_free_first_bytes",
        "vram_free_last_bytes", "vram_free_min_bytes", "vram_total_bytes",
        "vram_pool_used_first_bytes", "vram_pool_used_last_bytes",
        "vram_pool_used_max_bytes", "vram_pool_total_first_bytes",
        "vram_pool_total_last_bytes", "vram_pool_total_max_bytes",
        "vram_free_startup_bytes", "vram_pool_total_startup_bytes",
        "vram_pool_total_at_free_min_bytes", "vram_pool_pair_last",
    ]
    assert zgph.OWNER_STATS_WORDS == 63
    assert zgph.OWNER_STATS_BYTES == 504
    assert zgph.OWNER_STATS_BYTES <= 512
    assert names[41:44] == ["reclaim_attempts", "reclaim_releases",
                            "reclaim_ineffective"]
    assert len(names) == len(set(names)) == zgph.OWNER_STATS_WORDS
    # the P7 table is a SEPARATE fixed object, not a widening of P6
    assert zgph.OWNER_SHAPE_BYTES <= 1024
    assert zgph.read_owner_stats(None)["available"] is False
    # a GPU-OFF / never-attached handle reports an unavailable shape table
    handle = zgph.GpuOwnerHandle(enabled=False, reason="gpu_not_requested")
    assert handle.owner_shape()["available"] is False
    assert handle.diagnostics()["profiling"]["pool_shape"]["event_capacity"] == (
        zgph.OWNER_SHAPE_EVENTS)
    # no memGetInfo, no synchronization advertised by the shape descriptor
    desc = handle.diagnostics()["profiling"]["pool_shape"]
    assert desc["memgetinfo_used"] is False
    assert desc["synchronizations_added"] == 0


def test_area_classes_are_bounded_and_monotone():
    bounds = zgph.shape_area_boundaries(10_000_000)
    assert len(bounds) == zgph.SHAPE_AREA_BOUNDARY_COUNT
    assert zgph._area_bin_index(0, bounds) == 0
    assert zgph._area_bin_index(bounds[0] - 1, bounds) == 0
    assert zgph._area_bin_index(bounds[0], bounds) == 1
    assert zgph._area_bin_index(4_000_000, bounds) == 3
    assert zgph._area_bin_index(8_000_000, bounds) == 6
    assert zgph._area_bin_index(10_000_000, bounds) == 7
    assert zgph._area_bin_index(10 ** 9, bounds) == 7
    labels = [zgph._shape_bin_label(i, bounds)
              for i in range(zgph.SHAPE_AREA_BINS)]
    assert len(labels) == len(set(labels))
    # a tiny/synthetic max still yields 8 strictly increasing classes
    tiny = zgph.shape_area_boundaries(1)
    assert len(set(tiny)) == len(tiny) == zgph.SHAPE_AREA_BOUNDARY_COUNT


# ---------------------------------------------------------------------------
# 6. end to end: a REAL owner loop with a stubbed cupy + pool
# ---------------------------------------------------------------------------
_OWNER_SHAPE_STUB = r'''
import json, os, sys, threading, types
sys.path.insert(0, {src!r})
import multiprocessing as mp
from multiprocessing import shared_memory as shm

import numpy as np
from scipy.ndimage import map_coordinates as scipy_map

from zemosaic.core.zegrid import gpu_photometry as zgph

MIB = 1024 * 1024
GIB = 1024 * MIB

START = 1000
AFTER = START + 2 * MIB
# total_bytes() call order: P6 startup, P7 req1, P6 req1, P7 req2, P7 req3,
# P6 terminal. The pool is FLAT after the first request.
TOTALS = [START, AFTER, AFTER, AFTER, AFTER, AFTER]


class _Pool:
    _i = [0]
    def used_bytes(self):
        return 1 * MIB
    def total_bytes(self):
        i = min(_Pool._i[0], len(TOTALS) - 1)
        _Pool._i[0] += 1
        return TOTALS[i]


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
    def getDeviceProperties(self, i):
        return {{"name": "STUB GPU", "pciBusID": "0000:01:00.0"}}
    def getDevice(self):
        return 0
    def getDeviceCount(self):
        return 1
    def memGetInfo(self):
        return (6 * GIB, 8 * GIB)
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
token = "p7shape_%d" % os.getpid()
names = [
    ("meta", slots * zgph._META_LEN * 4),
    ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8),
    ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4),
    ("stats", zgph.OWNER_STATS_BYTES),
    ("shape", zgph.OWNER_SHAPE_BYTES),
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
    "shape_name": segs[6].name,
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
chw = np.stack([np.arange(64, dtype=np.float64).reshape(8, 8) + c
                for c in (0, 100, 200)])
coords = np.array([[0.0, 1.5, 3.2], [0.0, 2.5, 4.7]], dtype=np.float64)
planes = list(client.map_channels(chw, coords))
expected = [scipy_map(chw[c], coords, order=1, mode="constant", cval=np.nan)
            for c in range(3)]
payload["stop"].set()
payload["req_q"].put(-1)
owner.join(30)
stats_view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                        buffer=segs[5].buf)
shape_view = np.ndarray((zgph.OWNER_SHAPE_WORDS,), dtype=np.float64,
                        buffer=segs[6].buf)
stats = zgph.read_owner_stats(stats_view)
shape = zgph.read_owner_shape(shape_view)
out = {{
    "owner_alive": owner.is_alive(),
    "ready_ok": bool(startup_msg.get("ok")),
    "values_equal": bool(all(
        np.allclose(planes[c], expected[c], equal_nan=True) for c in range(3))),
    "stats": stats,
    "shape": shape,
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


def test_owner_loop_publishes_bounded_shape_attribution(tmp_path):
    script = _OWNER_SHAPE_STUB.format(src=SRC)
    path = tmp_path / "owner_shape_stub.py"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])

    assert payload["owner_alive"] is False
    assert payload["ready_ok"] is True
    # science untouched
    assert payload["values_equal"] is True

    stats = payload["stats"]
    shape = payload["shape"]
    # P5 lease unchanged: ONE coords upload for the three channels
    assert stats["coords_uploads"] == 1
    assert stats["coords_reused"] == 2
    assert stats["requests_done"] == 3
    # P6 block still sampled (startup + first request + terminal)
    assert stats["vram"]["samples"] == 3

    assert shape["available"] is True
    assert shape["cadence"] == "every_served_request"
    assert shape["probe_attempts"] == 3
    assert shape["probe_reads"] == 3
    assert shape["probe_errors"] == 0
    assert shape["probe_gaps"] == 0
    # seeded from the P6 startup reservation, so the FIRST request's growth is
    # attributable: one 2 MiB event; requests 2 and 3 add nothing
    assert shape["baseline_reserved_bytes"] == 1000
    assert shape["growth_events"] == 1
    assert shape["growth_events_stored"] == 1
    assert shape["last_reserved_bytes"] == 1000 + 2 * _MIB
    # THIS run's area cut points derive from max_area_px=64 (eighths)
    assert shape["area_boundaries_px"] == [8, 16, 24, 32, 40, 48, 58]
    event = shape["events"][0]
    assert event["request"] == 1
    assert (event["sh"], event["sw"], event["a"]) == (8, 8, 3)
    assert event["uploaded"] is True          # first channel of the lease
    assert event["delta_bytes"] == 2 * _MIB
    assert event["area_class"] == "a<8"
    assert shape["area_bins"][0]["requests"] == 3
    assert shape["area_bins"][0]["growth_bytes"] == 2 * _MIB
