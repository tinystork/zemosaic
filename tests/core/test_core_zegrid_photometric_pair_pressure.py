"""ZM-550 PERF-ADAPTIVE-P3 — pressure sensor and deterministic decision.

Covers the read-only Windows pressure sample (via bounded fakes, no real
Windows, no spawning), the PDH adapter seam (success/failure/close), the
two-sample pressure decision and its feed into the P2 ramp planner.
"""

from __future__ import annotations

import pytest

import zemosaic.core.zegrid.photometric_pair_pressure as pressure
from zemosaic.core.zegrid.photometric_pair_memory import (
    estimate_cached_pair_memory,
)
from zemosaic.core.zegrid.photometric_pair_pressure import (
    PairPressureDecision,
    PairPressureSample,
    evaluate_pair_pressure,
    sample_pair_pressure,
)
from zemosaic.core.zegrid.photometric_pair_ramp import (
    RampState,
    plan_pair_epoch,
)

GiB = 1024 ** 3
MiB = 2 ** 20
SEC = 1_000_000_000


def _valid_status(**overrides):
    status = dict(
        total_phys_bytes=32 * GiB,
        avail_phys_bytes=10 * GiB,
        total_pagefile_bytes=48 * GiB,
        avail_pagefile_bytes=30 * GiB,
        unavailable_reason=None,
    )
    status.update(overrides)
    return status


class _FakeClock:
    def __init__(self):
        self.values = [100, 200]
        self.i = 0

    def __call__(self):
        value = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return value


def _patch_sample(monkeypatch, *, status=None, pages=12345, callback=None,
                  platform="win32"):
    clock = _FakeClock()
    monkeypatch.setattr(pressure.sys, "platform", platform)
    monkeypatch.setattr(pressure, "_monotonic_ns", clock)
    if status is not None:
        if isinstance(status, Exception):
            def _raise(*_a, **_k):
                raise status
            monkeypatch.setattr(pressure, "_read_status", _raise)
        else:
            monkeypatch.setattr(pressure, "_read_status", lambda: status)
    if isinstance(pages, Exception):
        def _pages_raise():
            raise pages
        monkeypatch.setattr(pressure, "_read_pages_out_total", _pages_raise)
    else:
        monkeypatch.setattr(
            pressure, "_read_pages_out_total", lambda: pages,
        )
    if callback is None:
        def callback():
            return 6 * GiB
    return callback


# ---------------------------------------------------------------------------
# Sample acquisition
# ---------------------------------------------------------------------------

def test_sample_valid_uses_lower_of_status_and_callback(monkeypatch):
    cb = _patch_sample(monkeypatch, status=_valid_status())
    sample = sample_pair_pressure(live_available_bytes_fn=cb)
    assert sample.reason is None
    assert sample.start_monotonic_ns == 100
    assert sample.end_monotonic_ns == 200
    assert sample.total_phys_bytes == 32 * GiB
    assert sample.live_available_bytes == 6 * GiB  # callback lower
    assert sample.total_commit_bytes == 48 * GiB
    assert sample.commit_available_bytes == 30 * GiB
    assert sample.pages_out_total == 12345


def test_sample_status_avail_wins_when_lower(monkeypatch):
    def cb():
        return 20 * GiB
    _patch_sample(monkeypatch, status=_valid_status(), callback=cb)
    sample = sample_pair_pressure(live_available_bytes_fn=cb)
    assert sample.live_available_bytes == 10 * GiB  # status avail lower


def test_sample_unsupported_platform_probes_nothing(monkeypatch):
    def _boom():
        raise AssertionError("must not probe on non-Windows")

    monkeypatch.setattr(pressure.sys, "platform", "linux")
    monkeypatch.setattr(pressure, "_monotonic_ns", _FakeClock())
    monkeypatch.setattr(pressure, "_read_status", _boom)
    monkeypatch.setattr(pressure, "_read_pages_out_total", _boom)
    sample = sample_pair_pressure(live_available_bytes_fn=_boom)
    assert sample.reason == "not_windows"
    assert sample.total_phys_bytes is None
    assert sample.live_available_bytes is None
    assert sample.total_commit_bytes is None
    assert sample.commit_available_bytes is None
    assert sample.pages_out_total is None
    assert sample.start_monotonic_ns == 100
    assert sample.end_monotonic_ns == 200


def test_sample_status_unavailable_reason(monkeypatch):
    _patch_sample(
        monkeypatch,
        status=_valid_status(unavailable_reason="not_windows"),
    )
    sample = sample_pair_pressure(live_available_bytes_fn=lambda: 5 * GiB)
    assert sample.reason == "memory_status_unavailable:not_windows"
    assert sample.live_available_bytes is None


@pytest.mark.parametrize("bad_status", [
    _valid_status(total_phys_bytes=True),
    _valid_status(total_phys_bytes=0),
    _valid_status(avail_phys_bytes=-1),
    _valid_status(avail_phys_bytes=33 * GiB),
    _valid_status(total_pagefile_bytes=0),
    _valid_status(avail_pagefile_bytes=49 * GiB),
    _valid_status(avail_phys_bytes=1.5),
    {"total_phys_bytes": 1},
    ["not", "a", "mapping"],
])
def test_sample_invalid_status_is_unknown(monkeypatch, bad_status):
    _patch_sample(monkeypatch, status=bad_status)
    sample = sample_pair_pressure(live_available_bytes_fn=lambda: 5 * GiB)
    assert sample.reason is not None
    assert sample.reason.startswith("memory_status_invalid")
    assert sample.live_available_bytes is None
    assert sample.pages_out_total is None


def test_sample_status_failure_is_unknown(monkeypatch):
    _patch_sample(monkeypatch, status=OSError("boom"))
    sample = sample_pair_pressure(live_available_bytes_fn=lambda: 5 * GiB)
    assert sample.reason.startswith("memory_status_failed")
    assert sample.live_available_bytes is None


def test_sample_status_memoryerror_propagates(monkeypatch):
    _patch_sample(monkeypatch, status=MemoryError("no probe"))
    with pytest.raises(MemoryError):
        sample_pair_pressure(live_available_bytes_fn=lambda: 5 * GiB)


def test_sample_missing_or_bad_callback_is_unknown(monkeypatch):
    _patch_sample(monkeypatch, status=_valid_status())
    sample = sample_pair_pressure(live_available_bytes_fn=None)
    assert sample.reason == "live_callback_missing"
    assert sample.live_available_bytes is None

    def _boom():
        raise ValueError("callback failed")
    sample = sample_pair_pressure(live_available_bytes_fn=_boom)
    assert sample.reason.startswith("live_callback_failed")
    assert sample.live_available_bytes is None

    for bad in (True, 0, -5, 1.5, "10"):
        sample = sample_pair_pressure(live_available_bytes_fn=lambda b=bad: b)
        assert sample.reason == "live_callback_invalid", bad
        assert sample.live_available_bytes is None


def test_sample_callback_memoryerror_propagates(monkeypatch):
    _patch_sample(monkeypatch, status=_valid_status())

    def _oom():
        raise MemoryError("mandatory live probe failed")

    with pytest.raises(MemoryError, match="mandatory live probe failed"):
        sample_pair_pressure(live_available_bytes_fn=_oom)


def test_sample_pages_unavailable_keeps_memory_readings(monkeypatch):
    _patch_sample(monkeypatch, status=_valid_status(), pages=None)
    sample = sample_pair_pressure(live_available_bytes_fn=lambda: 6 * GiB)
    assert sample.reason == "pages_out_unavailable"
    assert sample.pages_out_total is None
    assert sample.live_available_bytes == 6 * GiB
    assert sample.commit_available_bytes == 30 * GiB

    _patch_sample(monkeypatch, status=_valid_status(), pages=OSError("pdh"))
    sample = sample_pair_pressure(live_available_bytes_fn=lambda: 6 * GiB)
    assert sample.reason.startswith("pages_out_failed")
    assert sample.pages_out_total is None

    for bad in (True, -5, 1.5, "x"):
        _patch_sample(monkeypatch, status=_valid_status(), pages=bad)
        sample = sample_pair_pressure(live_available_bytes_fn=lambda: 6 * GiB)
        assert sample.reason == "pages_out_invalid", bad
        assert sample.pages_out_total is None


# ---------------------------------------------------------------------------
# PDH adapter seam (fakes on Linux)
# ---------------------------------------------------------------------------

class _FakePdh:
    def __init__(self, *, open_result=(0, 111), add_result=(0, 222),
                 collect_rc=0, raw_result=(0, 0, 12345), close_raises=False,
                 open_raises=False):
        self.calls = []
        self.open_result = open_result
        self.add_result = add_result
        self.collect_rc = collect_rc
        self.raw_result = raw_result
        self.close_raises = close_raises
        self.open_raises = open_raises

    def open_query(self):
        self.calls.append("open")
        if self.open_raises:
            raise RuntimeError("open failed")
        return self.open_result

    def add_counter(self, query, path):
        self.calls.append(("add", query, path))
        return self.add_result

    def collect(self, query):
        self.calls.append(("collect", query))
        return self.collect_rc

    def get_raw(self, counter):
        self.calls.append(("get_raw", counter))
        return self.raw_result

    def close(self, query):
        self.calls.append(("close", query))
        if self.close_raises:
            raise OSError("close failed")
        return 0


def _patch_pdh(monkeypatch, adapter):
    monkeypatch.setattr(pressure.sys, "platform", "win32")
    monkeypatch.setattr(pressure, "_load_pdh_adapter", lambda: adapter)


def test_pdh_success_closes_query(monkeypatch):
    adapter = _FakePdh()
    _patch_pdh(monkeypatch, adapter)
    assert pressure._read_pages_out_total() == 12345
    assert adapter.calls == [
        "open",
        ("add", 111, r"\Memory\Pages Output/sec"),
        ("collect", 111),
        ("get_raw", 222),
        ("close", 111),
    ]


@pytest.mark.parametrize("kwargs", [
    dict(open_result=(5, None)),
    dict(open_result=(0, None)),
    dict(add_result=(5, 222)),
    dict(add_result=(0, None)),
    dict(collect_rc=5),
    dict(raw_result=(5, 0, 12345)),
    dict(raw_result=(0, 2, 12345)),
    dict(raw_result=(0, 0, -1)),
    dict(raw_result=(0, 0, True)),
])
def test_pdh_failures_are_unknown_and_close_when_opened(monkeypatch, kwargs):
    adapter = _FakePdh(**kwargs)
    _patch_pdh(monkeypatch, adapter)
    assert pressure._read_pages_out_total() is None
    opened = kwargs.get("open_result", (0, 111))[1]
    if opened:
        assert adapter.calls[-1] == ("close", opened)
    else:
        assert all(c != "close" for c in adapter.calls if isinstance(c, str))


def test_pdh_open_exception_is_unknown(monkeypatch):
    adapter = _FakePdh(open_raises=True)
    _patch_pdh(monkeypatch, adapter)
    assert pressure._read_pages_out_total() is None
    assert adapter.calls == ["open"]


def test_pdh_close_failure_still_returns_value(monkeypatch):
    adapter = _FakePdh(close_raises=True)
    _patch_pdh(monkeypatch, adapter)
    assert pressure._read_pages_out_total() == 12345
    assert adapter.calls[-1] == ("close", 111)


def test_pdh_not_probed_off_windows(monkeypatch):
    monkeypatch.setattr(pressure.sys, "platform", "linux")

    def _boom():
        raise AssertionError("adapter must not load off Windows")

    monkeypatch.setattr(pressure, "_load_pdh_adapter", _boom)
    assert pressure._read_pages_out_total() is None


# ---------------------------------------------------------------------------
# Two-sample decision
# ---------------------------------------------------------------------------

def _mk(total_phys=32 * GiB, live=20 * GiB, total_commit=48 * GiB,
        commit=30 * GiB, pages=1000, start=500_000_000, end=SEC,
        reason=None):
    return PairPressureSample(
        start_monotonic_ns=start,
        end_monotonic_ns=end,
        total_phys_bytes=total_phys,
        live_available_bytes=live,
        total_commit_bytes=total_commit,
        commit_available_bytes=commit,
        pages_out_total=pages,
        reason=reason,
    )


def _pair(pages_prev=1000, pages_cur=1000, **cur_overrides):
    prev = _mk(start=500_000_000, end=SEC, pages=pages_prev)
    cur = dict(start=SEC, end=2 * SEC, pages=pages_cur)
    cur.update(cur_overrides)
    return prev, _mk(**cur)


def _eval(prev, cur, now=2 * SEC + 100_000_000):
    return evaluate_pair_pressure(prev, cur, now_ns=now)


def test_healthy_quiet_returns_false_with_separate_headroom():
    prev, cur = _pair()
    dec = _eval(prev, cur)
    assert dec.pressure is False
    assert dec.reason == "healthy_quiet"
    assert dec.live_available_bytes == 20 * GiB
    assert dec.commit_available_bytes == 30 * GiB
    assert dec.pages_out_delta == 0
    assert dec.interval_ns == SEC
    assert dec.live_available_bytes + dec.commit_available_bytes != 20 * GiB


def test_rising_pages_out_is_non_blocking_diagnostic_with_safe_headroom():
    prev, cur = _pair(pages_prev=1000, pages_cur=1001)
    dec = _eval(prev, cur)
    assert dec.pressure is False
    assert dec.reason == "healthy_quiet"
    assert dec.live_available_bytes == 20 * GiB
    assert dec.commit_available_bytes == 30 * GiB
    assert dec.pages_out_delta == 1
    assert dec.interval_ns == SEC


def test_rising_pages_out_with_safe_headroom_reports_delta_without_pressure():
    prev, cur = _pair(pages_prev=100, pages_cur=200)
    dec = _eval(prev, cur)
    assert dec.pressure is False
    assert dec.reason == "healthy_quiet"
    assert dec.pages_out_delta == 100
    assert dec.live_available_bytes == 20 * GiB
    assert dec.commit_available_bytes == 30 * GiB


def test_low_physical_headroom_true_without_prior_or_pages():
    cur = _mk(live=512 * MiB, pages=None, reason="pages_out_unavailable")
    dec = evaluate_pair_pressure(None, cur, now_ns=SEC + 1)
    assert dec.pressure is True
    assert dec.reason == "low_physical_headroom"
    assert dec.live_available_bytes is None
    assert dec.commit_available_bytes is None


def test_low_physical_threshold_boundaries():
    total = 32 * GiB
    threshold = max(GiB, (total + 19) // 20)
    prev, cur = _pair(live=threshold)
    dec = _eval(prev, cur)
    assert dec.pressure is True
    assert dec.reason == "low_physical_headroom"

    prev, cur = _pair(live=threshold + 1)
    dec = _eval(prev, cur)
    assert dec.pressure is False
    assert dec.reason == "healthy_quiet"


def test_low_physical_five_percent_with_large_machine():
    total = 64 * GiB
    threshold = (total + 19) // 20  # 3.2 GiB > 1 GiB floor
    assert threshold > GiB
    cur = _mk(total_phys=total, live=threshold)
    dec = evaluate_pair_pressure(None, cur, now_ns=2 * SEC)
    assert dec.pressure is True
    cur = _mk(total_phys=total, live=threshold + 1)
    dec = evaluate_pair_pressure(None, cur, now_ns=2 * SEC)
    assert dec.pressure is None
    assert dec.reason == "missing_previous"


def test_low_commit_available_true_even_without_prior():
    cur = _mk(commit=GiB, pages=None, reason="pages_out_unavailable")
    dec = evaluate_pair_pressure(None, cur, now_ns=2 * SEC)
    assert dec.pressure is True
    assert dec.reason == "low_commit_headroom"

    cur = _mk(commit=GiB + 1, start=SEC, end=2 * SEC)
    prev, _ = _pair()
    dec = _eval(prev, cur)
    assert dec.pressure is False


def test_zero_delta_requires_prior_healthy():
    prev, cur = _pair(pages_prev=1000, pages_cur=1000)
    prev = _mk(live=GiB, start=500_000_000, end=SEC, pages=1000)
    dec = _eval(prev, cur)
    assert dec.pressure is None
    assert dec.reason == "previous_headroom_low"
    assert dec.live_available_bytes is None
    assert dec.pages_out_delta == 0

    prev = _mk(commit=GiB, start=500_000_000, end=SEC, pages=1000)
    dec = _eval(prev, cur)
    assert dec.pressure is None
    assert dec.reason == "previous_headroom_low"


def test_unknown_current_or_previous_is_none():
    prev, cur = _pair()
    cur_unknown = _mk(
        total_phys=None, live=None, total_commit=None, commit=None,
        pages=None, start=SEC, end=2 * SEC,
        reason="memory_status_unavailable:boom",
    )
    dec = _eval(prev, cur_unknown)
    assert dec.pressure is None
    assert dec.reason == "memory_status_unavailable:boom"
    assert dec.live_available_bytes is None

    prev_unknown = _mk(pages=None, reason="pages_out_unavailable")
    dec = _eval(prev_unknown, cur)
    assert dec.pressure is None
    assert dec.reason == "pages_out_unavailable"
    assert dec.live_available_bytes is None

    cur_pages_missing = _mk(pages=None, reason="pages_out_unavailable",
                            start=SEC, end=2 * SEC)
    dec = _eval(prev, cur_pages_missing)
    assert dec.pressure is None
    assert dec.reason == "pages_out_unavailable"


def test_missing_previous_or_unknown_low():
    cur = _mk(start=SEC, end=2 * SEC)
    dec = evaluate_pair_pressure(None, cur, now_ns=2 * SEC)
    assert dec.pressure is None
    assert dec.reason == "missing_previous"


def test_stale_and_future_timestamps():
    prev, cur = _pair()
    assert _eval(prev, cur, now=2 * SEC + SEC).pressure is False
    dec = _eval(prev, cur, now=2 * SEC + SEC + 1)
    assert dec.pressure is None
    assert dec.reason == "sample_stale"

    dec = _eval(prev, cur, now=2 * SEC - 1)
    assert dec.pressure is None
    assert dec.reason == "sample_in_future"


def test_interval_and_overlap_boundaries():
    # 1s - 1ns between ends is too short.
    prev = _mk(start=500_000_000, end=SEC, pages=1000)
    cur = _mk(start=SEC, end=2 * SEC - 1, pages=1000)
    dec = evaluate_pair_pressure(prev, cur, now_ns=2 * SEC)
    assert dec.pressure is None
    assert dec.reason == "interval_out_of_range"

    # Exactly 30s between ends is allowed.
    cur = _mk(start=30 * SEC, end=31 * SEC, pages=1000)
    dec = evaluate_pair_pressure(prev, cur, now_ns=31 * SEC + 1000)
    assert dec.pressure is False
    assert dec.interval_ns == 30 * SEC

    # 30s + 1ns is too long.
    cur = _mk(start=30 * SEC + 1, end=31 * SEC + 1, pages=1000)
    dec = evaluate_pair_pressure(prev, cur, now_ns=31 * SEC + 2000)
    assert dec.pressure is None
    assert dec.reason == "interval_out_of_range"

    # Overlapping samples are rejected.
    prev = _mk(start=1_500_000_000, end=2 * SEC, pages=1000)
    cur = _mk(start=SEC, end=2 * SEC, pages=1000)
    dec = evaluate_pair_pressure(prev, cur, now_ns=2 * SEC + 1000)
    assert dec.pressure is None
    assert dec.reason == "overlapping_samples"


def test_physical_total_change_and_backwards_counter():
    prev, cur = _pair()
    cur = _mk(total_phys=33 * GiB, live=21 * GiB, start=SEC, end=2 * SEC)
    dec = _eval(prev, cur)
    assert dec.pressure is None
    assert dec.reason == "physical_total_changed"

    prev, cur = _pair(pages_prev=1000, pages_cur=999)
    dec = _eval(prev, cur)
    assert dec.pressure is None
    assert dec.reason == "pages_out_backwards"


def test_acquisition_duration_and_malformed_samples():
    prev, cur = _pair()
    long_cur = _mk(start=SEC, end=2 * SEC + 1)
    dec = _eval(prev, long_cur, now=2 * SEC + SEC)
    assert dec.pressure is None
    assert dec.reason == "invalid_sample"

    no_start = PairPressureSample(
        None, 2 * SEC, 32 * GiB, 20 * GiB, 48 * GiB, 30 * GiB, 1000, None,
    )
    for bad in (
        dict(sample=dict(start_monotonic_ns=SEC, end_monotonic_ns=2 * SEC)),
        dict(sample=no_start),
        dict(sample=_mk(live=True)),
        dict(sample=_mk(live=33 * GiB)),
        dict(sample=_mk(commit=49 * GiB)),
        dict(sample=_mk(pages=-1)),
        dict(sample=_mk(pages=True)),
        dict(sample=_mk(start=3 * SEC, end=2 * SEC)),
        dict(sample=_mk(pages=None)),
        dict(sample=_mk(reason=5)),
    ):
        sample = bad["sample"]
        dec = _eval(prev, sample)
        assert dec.pressure is None, bad
        assert dec.reason == "invalid_sample", bad
        assert dec.live_available_bytes is None
        assert dec.commit_available_bytes is None

    dec = _eval(prev, cur, now=True)
    assert dec.reason == "invalid_now"
    dec = _eval(prev, cur, now=-1)
    assert dec.reason == "invalid_now"
    dec = _eval(prev, cur, now=2.5 * SEC)
    assert dec.reason == "invalid_now"

    dec = _eval(dict(previous=True), cur)
    assert dec.pressure is None
    assert dec.reason == "invalid_sample"


# ---------------------------------------------------------------------------
# Feed into the P2 ramp planner
# ---------------------------------------------------------------------------

PER_MEM = dict(
    max_bbox_px=8914455, frame_count=527, parent_bytes=1847085347,
    ram_budget_bytes=20050277990, live_available_bytes=17508143104,
)
PER_EST = estimate_cached_pair_memory(**PER_MEM)
PER_STEP = PER_EST.step_bytes


def _p2_ctx(pressure_value, commit_bytes):
    return dict(
        memory_inputs=dict(PER_MEM),
        cpu_limit=16, user_limit=16, policy_limit=16,
        remaining_pairs=100_000, legacy_workers=7,
        legacy_ram_only=True, parent_daemon=False,
        qualified=True, drained=True,
        commit_available_bytes=commit_bytes,
        pressure=pressure_value,
        rates=(),
    )


def test_healthy_quiet_feeds_p2_cold_start_8_ceiling_10():
    prev, cur = _pair()
    dec = _eval(prev, cur)
    assert dec.pressure is False

    ample_commit = PER_EST.reserve_bytes + 15 * PER_STEP
    ramp = plan_pair_epoch(
        state=RampState(), **_p2_ctx(dec.pressure, ample_commit),
    )
    assert ramp.reason == "cold_start"
    assert ramp.ceiling == 10
    assert ramp.state.workers == 8


def test_commit_cap_independently_lowers_p2_ceiling():
    prev, cur = _pair()
    dec = _eval(prev, cur)
    limited_commit = PER_EST.reserve_bytes + 5 * PER_STEP + 5
    ramp = plan_pair_epoch(
        state=RampState(), **_p2_ctx(dec.pressure, limited_commit),
    )
    assert ramp.commit_slots == 5
    assert ramp.ceiling == 5
    assert ramp.state.workers == 5


def test_rising_pages_does_not_block_but_low_headroom_or_unknown_does():
    prev, cur = _pair(pages_prev=1000, pages_cur=1001)
    dec = _eval(prev, cur)
    assert dec.pressure is False
    assert dec.reason == "healthy_quiet"
    assert dec.pages_out_delta == 1
    ample_commit = PER_EST.reserve_bytes + 15 * PER_STEP
    ramp = plan_pair_epoch(
        state=RampState(), **_p2_ctx(dec.pressure, ample_commit),
    )
    assert ramp.state.workers == 8
    assert ramp.reason == "cold_start"

    cur_low = _mk(start=SEC, end=2 * SEC, live=512 * MiB)
    dec_low = _eval(_mk(start=500_000_000, end=SEC, pages=1000), cur_low)
    assert dec_low.pressure is True
    ramp = plan_pair_epoch(
        state=RampState(), **_p2_ctx(dec_low.pressure, ample_commit),
    )
    assert ramp.state.workers == 0
    assert ramp.reason == "pressure"

    # Unknown pressure also never starts an adaptive pool.
    cur_unknown = _mk(pages=None, reason="pages_out_unavailable",
                      start=SEC, end=2 * SEC)
    dec_unknown = _eval(prev, cur_unknown)
    assert dec_unknown.pressure is None
    ramp = plan_pair_epoch(
        state=RampState(), **_p2_ctx(dec_unknown.pressure, ample_commit),
    )
    assert ramp.state.workers == 0
    assert ramp.reason == "pressure_unknown"


# ---------------------------------------------------------------------------
# Rework-1 (r10): strict close handling, MemoryError propagation, secure load
# ---------------------------------------------------------------------------

class _ClosePdh:
    """Fake adapter scriptable for close failures / MemoryError tests."""

    def __init__(self, *, close_rc=0, close_exc=None, collect_exc=None,
                 open_exc=None, value=500):
        self.close_rc = close_rc
        self.close_exc = close_exc
        self.collect_exc = collect_exc
        self.open_exc = open_exc
        self.value = value
        self.calls = []

    def open_query(self):
        self.calls.append("open")
        if self.open_exc is not None:
            raise self.open_exc
        return 0, 111

    def add_counter(self, query, path):
        self.calls.append(("add", query, path))
        return 0, 222

    def collect(self, query):
        self.calls.append(("collect", query))
        if self.collect_exc is not None:
            raise self.collect_exc
        return 0

    def get_raw(self, counter):
        self.calls.append(("get_raw", counter))
        return 0, 0, self.value

    def close(self, query):
        self.calls.append(("close", query))
        if self.close_exc is not None:
            raise self.close_exc
        return self.close_rc

    def close_count(self):
        return sum(1 for c in self.calls if isinstance(c, tuple) and c[0] == "close")


def test_raw_close_failure_is_diagnostic_marker_with_single_close(monkeypatch):
    adapter = _ClosePdh(close_rc=33, value=500)
    _patch_pdh(monkeypatch, adapter)
    raw = pressure._read_pages_out_total()
    assert isinstance(raw, pressure._RawCountCleanupFailed)
    assert int(raw) == 500  # diagnostic count still inspectable
    assert adapter.close_count() == 1

    adapter = _ClosePdh(close_exc=OSError("close boom"), value=500)
    _patch_pdh(monkeypatch, adapter)
    raw = pressure._read_pages_out_total()
    assert isinstance(raw, pressure._RawCountCleanupFailed)
    assert int(raw) == 500
    assert adapter.close_count() == 1


def _patch_fake_win_sample(monkeypatch, adapter, *, status=None):
    clock = _FakeClock()
    monkeypatch.setattr(pressure.sys, "platform", "win32")
    monkeypatch.setattr(pressure, "_monotonic_ns", clock)
    monkeypatch.setattr(
        pressure, "_read_status", lambda: status or _valid_status(),
    )
    monkeypatch.setattr(pressure, "_load_pdh_adapter", lambda: adapter)
    return lambda: 6 * GiB


def test_public_sample_marks_close_failure_no_spendable(monkeypatch):
    for adapter in (
        _ClosePdh(close_rc=33, value=500),
        _ClosePdh(close_exc=OSError("close boom"), value=500),
    ):
        cb = _patch_fake_win_sample(monkeypatch, adapter)
        sample = sample_pair_pressure(live_available_bytes_fn=cb)
        assert sample.reason == "pages_out_close_failed"
        assert sample.pages_out_total is None
        assert sample.live_available_bytes == 6 * GiB
        assert sample.commit_available_bytes == 30 * GiB
        assert adapter.close_count() == 1

        # Healthy memory but close-failed pages: no healthy/spendable decision.
        prev = _mk(start=0, end=50, pages=500)
        dec = evaluate_pair_pressure(prev, sample, now_ns=200)
        assert dec.pressure is None
        assert dec.reason == "pages_out_close_failed"
        assert dec.live_available_bytes is None
        assert dec.commit_available_bytes is None
        assert dec.pages_out_delta is None


def test_public_sample_close_failure_keeps_low_headroom_priority(monkeypatch):
    for adapter in (
        _ClosePdh(close_rc=33, value=500),
        _ClosePdh(close_exc=OSError("close boom"), value=500),
    ):
        cb = _patch_fake_win_sample(
            monkeypatch, adapter,
            status=_valid_status(avail_phys_bytes=512 * MiB),
        )
        sample = sample_pair_pressure(live_available_bytes_fn=cb)
        assert sample.reason == "pages_out_close_failed"
        assert sample.live_available_bytes == 512 * MiB
        assert sample.pages_out_total is None
        assert adapter.close_count() == 1

        dec = evaluate_pair_pressure(None, sample, now_ns=200)
        assert dec.pressure is True
        assert dec.reason == "low_physical_headroom"
        assert dec.live_available_bytes is None


def test_memoryerror_from_collect_propagates_and_closes(monkeypatch):
    adapter = _ClosePdh(collect_exc=MemoryError("collect boom"))
    _patch_pdh(monkeypatch, adapter)
    with pytest.raises(MemoryError, match="collect boom"):
        pressure._read_pages_out_total()
    assert adapter.close_count() == 1


def test_memoryerror_from_close_propagates(monkeypatch):
    adapter = _ClosePdh(close_exc=MemoryError("close boom"))
    _patch_pdh(monkeypatch, adapter)
    with pytest.raises(MemoryError, match="close boom"):
        pressure._read_pages_out_total()
    assert adapter.close_count() == 1


def test_memoryerror_from_open_propagates_without_close(monkeypatch):
    adapter = _ClosePdh(open_exc=MemoryError("open boom"))
    _patch_pdh(monkeypatch, adapter)
    with pytest.raises(MemoryError, match="open boom"):
        pressure._read_pages_out_total()
    assert adapter.close_count() == 0


def test_memoryerror_from_adapter_loader_propagates(monkeypatch):
    monkeypatch.setattr(pressure.sys, "platform", "win32")

    def _load_oom():
        raise MemoryError("loader boom")

    monkeypatch.setattr(pressure, "_load_pdh_adapter", _load_oom)
    with pytest.raises(MemoryError, match="loader boom"):
        pressure._read_pages_out_total()


def test_loader_uses_secure_system32_search_flags(monkeypatch):
    import types

    recorded = {}

    def fake_win_dll(name, **kwargs):
        recorded["name"] = name
        recorded["kwargs"] = kwargs
        ns = types.SimpleNamespace()
        for fn_name in (
            "PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData",
            "PdhGetRawCounterValue", "PdhCloseQuery",
        ):
            setattr(ns, fn_name, types.SimpleNamespace())
        return ns

    monkeypatch.setattr(pressure.sys, "platform", "win32")
    monkeypatch.setattr(
        pressure.ctypes, "WinDLL", fake_win_dll, raising=False,
    )
    adapter = pressure._load_pdh_adapter()
    assert adapter is not None
    assert recorded["name"] == "pdh.dll"
    assert recorded["kwargs"] == {
        "use_last_error": True, "winmode": 0x00000800,
    }


def test_loader_returns_none_off_windows(monkeypatch):
    monkeypatch.setattr(pressure.sys, "platform", "linux")
    assert pressure._load_pdh_adapter() is None
