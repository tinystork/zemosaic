"""ZM-550 PERF-ADAPTIVE-P3 — Windows pressure sensor for cached-pair epochs.

Read-only pressure observation feeding future PERF-ADAPTIVE-P2 epochs. This
module performs no production activation, no background work, no sleep or
polling loop, no logging side effects and runs no external command.

Scope and guarantees
--------------------
* Physical and commit capacity come from the existing
  :func:`zemosaic.core.zegrid.host_overhead.read_windows_memory_status`
  (``GlobalMemoryStatusEx``) unchanged.
* ``live_available_bytes`` is the smaller of the status free physical RAM and
  the caller's mandatory live callback (for example
  ``photometric_pair_runtime._read_live_available_bytes``). A ``MemoryError``
  raised by that callback is never masked; it propagates.
* ``commit_available_bytes`` is the process-visible committable capacity
  (``ullAvailPageFile``); it is never swap credit and never a system commit
  usage measure.
* ``pages_out_total`` is the raw cumulative ``FirstValue`` of the English
  counter ``\\Memory\\Pages Output/sec`` (not a formatted rate). Pages
  Output/sec is a NON-BLOCKING diagnostic only: writes to mapped projection
  cache files also increment it, so a positive delta is never treated as a
  pressure signal. ``pressure=True`` comes only from low physical or low
  commit headroom; ``pressure=False`` (healthy_quiet) requires healthy
  current AND previous headroom without requiring a zero delta. Page reads
  and mapped-file faults are never used as swap.
* On any unsupported platform, missing/bad status, failed callback or
  unavailable counter the sample carries an explicit unknown reason and
  ``None`` numeric fields where they are unknown. Failures are never imputed
  as ample resources or zero.
* The decision is a conservative policy, not a proven bound. Only
  ``pressure == False`` provides fresh live/commit headroom, kept separate
  (never summed, never reduced by the P1 reserve twice). Resident pool RAM
  is never treated as an additive credit; the caller must still check full
  drain before any admission.

Native Windows validation of the real PDH probe was not run in this repo.
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from typing import Mapping, Optional

from .host_overhead import read_windows_memory_status

__all__ = [
    "PairPressureSample",
    "PairPressureDecision",
    "sample_pair_pressure",
    "evaluate_pair_pressure",
]

_GiB = 1024 ** 3
_LOW_COMMIT_BYTES = _GiB
_LOW_PHYS_FLOOR_BYTES = _GiB
_MAX_ACQUISITION_NS = 1_000_000_000
_MAX_SAMPLE_AGE_NS = 1_000_000_000
_MIN_INTERVAL_NS = 1_000_000_000
_MAX_INTERVAL_NS = 30_000_000_000


@dataclass(frozen=True)
class PairPressureSample:
    """One read-only acquisition (start/end monotonic ns plus readings).

    ``reason`` is ``None`` for a fully coherent sample and an explicit
    unknown reason otherwise. ``live_available_bytes`` is already the
    minimum of status free physical RAM and the caller's live callback.
    """

    start_monotonic_ns: Optional[int]
    end_monotonic_ns: Optional[int]
    total_phys_bytes: Optional[int]
    live_available_bytes: Optional[int]
    total_commit_bytes: Optional[int]
    commit_available_bytes: Optional[int]
    pages_out_total: Optional[int]
    reason: Optional[str]


@dataclass(frozen=True)
class PairPressureDecision:
    """Immutable pressure decision for one epoch planning step.

    ``pressure`` is True (constrained), False (healthy and quiet) or None
    (unknown). ``live_available_bytes`` and ``commit_available_bytes`` are
    provided only for ``pressure is False`` and stay separate; any other
    decision offers no spendable headroom. ``pages_out_delta`` and
    ``interval_ns`` are diagnostics when computable.
    """

    pressure: Optional[bool]
    reason: str
    live_available_bytes: Optional[int]
    commit_available_bytes: Optional[int]
    pages_out_delta: Optional[int]
    interval_ns: Optional[int]


def _monotonic_ns() -> int:
    return time.monotonic_ns()


def _is_plain_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _strict_int(value, minimum: int) -> Optional[int]:
    if not _is_plain_int(value):
        return None
    result = int(value)
    if result < minimum:
        return None
    return result


def _read_status():
    """Call the status probe through a patchable seam."""
    return read_windows_memory_status()


class _RawCountCleanupFailed(int):
    """Raw counter diagnostic whose query cleanup (PdhCloseQuery) failed.

    Returned only by the private ``_read_pages_out_total`` helper so the raw
    cumulative value can still be inspected. ``sample_pair_pressure`` checks
    this marker before integer normalisation and records
    ``pages_out_close_failed`` with ``pages_out_total=None``; public samples
    and decisions must never treat it as a valid measurement.
    """

    __slots__ = ()


def _load_pdh_adapter():
    """Return a private PDH adapter on Windows, else None (patchable seam)."""
    if sys.platform != "win32":
        return None
    try:
        # Secure OS lookup ONLY: LOAD_LIBRARY_SEARCH_SYSTEM32 (0x800), no
        # environment path handling and no fallback search.
        dll = ctypes.WinDLL("pdh.dll", use_last_error=True, winmode=0x00000800)

        class _FILETIME(ctypes.Structure):
            _fields_ = [
                ("dwLowDateTime", ctypes.c_uint32),
                ("dwHighDateTime", ctypes.c_uint32),
            ]

        class _PDH_RAW_COUNTER(ctypes.Structure):
            _fields_ = [
                ("CStatus", ctypes.c_uint32),
                ("TimeStamp", _FILETIME),
                ("FirstValue", ctypes.c_int64),
                ("SecondValue", ctypes.c_int64),
                ("MultiCount", ctypes.c_uint32),
            ]

        dll.PdhOpenQueryW.argtypes = [
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        dll.PdhOpenQueryW.restype = ctypes.c_int32
        dll.PdhAddEnglishCounterW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        dll.PdhAddEnglishCounterW.restype = ctypes.c_int32
        dll.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
        dll.PdhCollectQueryData.restype = ctypes.c_int32
        dll.PdhGetRawCounterValue.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_PDH_RAW_COUNTER),
        ]
        dll.PdhGetRawCounterValue.restype = ctypes.c_int32
        dll.PdhCloseQuery.argtypes = [ctypes.c_void_p]
        dll.PdhCloseQuery.restype = ctypes.c_int32

        class _Adapter:
            def open_query(self):
                query = ctypes.c_void_p()
                rc = dll.PdhOpenQueryW(
                    None, None, ctypes.byref(query),
                )
                return int(rc), query.value

            def add_counter(self, query, path):
                counter = ctypes.c_void_p()
                rc = dll.PdhAddEnglishCounterW(
                    ctypes.c_void_p(query), path, None, ctypes.byref(counter),
                )
                return int(rc), counter.value

            def collect(self, query):
                return int(dll.PdhCollectQueryData(ctypes.c_void_p(query)))

            def get_raw(self, counter):
                raw = _PDH_RAW_COUNTER()
                counter_type = ctypes.c_uint32(0)
                rc = dll.PdhGetRawCounterValue(
                    ctypes.c_void_p(counter),
                    ctypes.byref(counter_type),
                    ctypes.byref(raw),
                )
                return int(rc), int(raw.CStatus), int(raw.FirstValue)

            def close(self, query):
                return int(dll.PdhCloseQuery(ctypes.c_void_p(query)))

        return _Adapter()
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - probe failure is explicit unknown
        return None


def _read_pages_out_total():
    """Read cumulative raw Pages Output counter; None on any uncertainty.

    Clean success returns a plain int. If the raw value was read but query
    cleanup failed (nonzero PdhCloseQuery or ordinary exception), a
    ``_RawCountCleanupFailed`` int subclass preserves the raw diagnostic
    while signalling the failed cleanup. Any read failure (open, add,
    collect, raw read, bad status/type) returns None; never zero. A
    ``MemoryError`` from any adapter call including close propagates. Only
    ``sys.platform == "win32"`` probes. The query handle is opened once and
    closed once in ``finally`` on every successfully opened query.
    """
    if sys.platform != "win32":
        return None
    adapter = _load_pdh_adapter()
    if adapter is None:
        return None
    query = None
    opened = False
    value = None
    cleanup_failed = False
    try:
        rc, query = adapter.open_query()
        if rc != 0 or not query:
            return None
        opened = True
        rc, counter = adapter.add_counter(query, r"\Memory\Pages Output/sec")
        if rc != 0 or not counter:
            return None
        if adapter.collect(query) != 0:
            return None
        rc, cstatus, first = adapter.get_raw(counter)
        if rc != 0:
            return None
        if cstatus not in (0, 1):
            return None
        if not _is_plain_int(first) or first < 0:
            return None
        value = int(first)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - failure is unknown, never zero
        return None
    finally:
        if opened and query:
            try:
                close_rc = adapter.close(query)
            except MemoryError:
                raise
            except Exception:  # noqa: BLE001 - cleanup failure is explicit
                cleanup_failed = True
            else:
                if close_rc != 0:
                    cleanup_failed = True
    if cleanup_failed:
        return _RawCountCleanupFailed(value)
    return value


def _unknown_sample(start, end, reason):
    return PairPressureSample(
        start_monotonic_ns=start,
        end_monotonic_ns=end,
        total_phys_bytes=None,
        live_available_bytes=None,
        total_commit_bytes=None,
        commit_available_bytes=None,
        pages_out_total=None,
        reason=reason,
    )


def sample_pair_pressure(*, live_available_bytes_fn) -> PairPressureSample:
    """Acquire one read-only pressure sample.

    Records the monotonic start/end of the acquisition. On unsupported
    platforms returns an explicit unknown sample without probing. The live
    callback is mandatory (never fabricated); a ``MemoryError`` from it
    propagates unchanged.
    """
    start = _monotonic_ns()
    if sys.platform != "win32":
        return _unknown_sample(start, _monotonic_ns(), "not_windows")

    try:
        status = _read_status()
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        return _unknown_sample(
            start, _monotonic_ns(),
            f"memory_status_failed:{type(exc).__name__}: {exc}",
        )
    if not isinstance(status, Mapping):
        return _unknown_sample(
            start, _monotonic_ns(), "memory_status_invalid:not_mapping"
        )
    reason = status.get("unavailable_reason")
    if reason is not None:
        return _unknown_sample(
            start, _monotonic_ns(), f"memory_status_unavailable:{reason}"
        )
    total_phys = _strict_int(status.get("total_phys_bytes"), 1)
    avail_phys = _strict_int(status.get("avail_phys_bytes"), 0)
    total_commit = _strict_int(status.get("total_pagefile_bytes"), 1)
    avail_commit = _strict_int(status.get("avail_pagefile_bytes"), 0)
    if (
        total_phys is None
        or avail_phys is None
        or total_commit is None
        or avail_commit is None
        or avail_phys > total_phys
        or avail_commit > total_commit
    ):
        return _unknown_sample(
            start, _monotonic_ns(), "memory_status_invalid"
        )

    if not callable(live_available_bytes_fn):
        return _unknown_sample(
            start, _monotonic_ns(), "live_callback_missing"
        )
    try:
        callback_bytes = live_available_bytes_fn()
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        return _unknown_sample(
            start, _monotonic_ns(),
            f"live_callback_failed:{type(exc).__name__}: {exc}",
        )
    callback_bytes = _strict_int(callback_bytes, 1)
    if callback_bytes is None:
        return _unknown_sample(
            start, _monotonic_ns(), "live_callback_invalid"
        )

    live = min(avail_phys, callback_bytes)

    try:
        pages = _read_pages_out_total()
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        return PairPressureSample(
            start_monotonic_ns=start,
            end_monotonic_ns=_monotonic_ns(),
            total_phys_bytes=total_phys,
            live_available_bytes=live,
            total_commit_bytes=total_commit,
            commit_available_bytes=avail_commit,
            pages_out_total=None,
            reason=f"pages_out_failed:{type(exc).__name__}: {exc}",
        )
    pages_reason = None
    if isinstance(pages, _RawCountCleanupFailed):
        # Check the cleanup marker BEFORE integer normalisation: the raw
        # value is diagnostic only and never spendable.
        pages = None
        pages_reason = "pages_out_close_failed"
    elif pages is None:
        pages_reason = "pages_out_unavailable"
    else:
        pages_int = _strict_int(pages, 0)
        if pages_int is None:
            pages = None
            pages_reason = "pages_out_invalid"
        else:
            pages = pages_int

    end = _monotonic_ns()
    return PairPressureSample(
        start_monotonic_ns=start,
        end_monotonic_ns=end,
        total_phys_bytes=total_phys,
        live_available_bytes=live,
        total_commit_bytes=total_commit,
        commit_available_bytes=avail_commit,
        pages_out_total=pages,
        reason=pages_reason,
    )


# ---------------------------------------------------------------------------
# Deterministic decision from two samples
# ---------------------------------------------------------------------------

def _memory_fields_valid(sample) -> bool:
    total_phys = _strict_int(sample.total_phys_bytes, 1)
    live = _strict_int(sample.live_available_bytes, 0)
    total_commit = _strict_int(sample.total_commit_bytes, 1)
    commit_avail = _strict_int(sample.commit_available_bytes, 0)
    if None in (total_phys, live, total_commit, commit_avail):
        return False
    return live <= total_phys and commit_avail <= total_commit


def _sample_structure_ok(sample) -> bool:
    """Structural validation independent of availability reason."""
    if not isinstance(sample, PairPressureSample):
        return False
    start = _strict_int(sample.start_monotonic_ns, 0)
    end = _strict_int(sample.end_monotonic_ns, 0)
    if start is None or end is None:
        return False
    if end < start or end - start > _MAX_ACQUISITION_NS:
        return False
    if sample.reason is not None and not isinstance(sample.reason, str):
        return False
    memory_values = (
        sample.total_phys_bytes,
        sample.live_available_bytes,
        sample.total_commit_bytes,
        sample.commit_available_bytes,
    )
    if any(v is not None for v in memory_values):
        if not _memory_fields_valid(sample):
            return False
    pages = sample.pages_out_total
    if pages is not None:
        if _strict_int(pages, 0) is None:
            return False
    if sample.reason is None:
        if not _memory_fields_valid(sample):
            return False
        if pages is None:
            return False
    return True


def _healthy_above_low(sample) -> bool:
    """True when both physical live and commit available are above thresholds."""
    if not _memory_fields_valid(sample):
        return False
    total_phys = int(sample.total_phys_bytes)
    live = int(sample.live_available_bytes)
    commit = int(sample.commit_available_bytes)
    phys_low_threshold = max(_LOW_PHYS_FLOOR_BYTES, (total_phys + 19) // 20)
    return live > phys_low_threshold and commit > _LOW_COMMIT_BYTES


def _low_reason(sample) -> Optional[str]:
    """Return the low-headroom reason if current memory readings are low."""
    if not _memory_fields_valid(sample):
        return None
    total_phys = int(sample.total_phys_bytes)
    live = int(sample.live_available_bytes)
    commit = int(sample.commit_available_bytes)
    phys_low_threshold = max(_LOW_PHYS_FLOOR_BYTES, (total_phys + 19) // 20)
    if live <= phys_low_threshold:
        return "low_physical_headroom"
    if commit <= _LOW_COMMIT_BYTES:
        return "low_commit_headroom"
    return None


def _comparable_delta(previous, current):
    """Return (delta, interval) if previous/current can be compared safely.

    Returns (None, None) when samples are not valid, overlapping, too far
    apart, from different physical totals, or the counter went backwards.
    """
    if previous is None:
        return None, None
    if not _sample_structure_ok(previous):
        return None, None
    if previous.reason is not None:
        return None, None
    if not _sample_structure_ok(current):
        return None, None
    if current.reason is not None:
        return None, None
    if previous.end_monotonic_ns > current.start_monotonic_ns:
        return None, None
    interval = current.end_monotonic_ns - previous.end_monotonic_ns
    if interval < _MIN_INTERVAL_NS or interval > _MAX_INTERVAL_NS:
        return None, interval if interval >= 0 else None
    if previous.total_phys_bytes != current.total_phys_bytes:
        return None, interval
    delta = int(current.pages_out_total) - int(previous.pages_out_total)
    if delta < 0:
        return None, interval
    return delta, interval


def evaluate_pair_pressure(previous, current, *, now_ns) -> PairPressureDecision:
    """Return the pressure decision from two ordered nonoverlapping samples.

    ``pressure`` is True only for explicit low physical/commit headroom
    (``low_physical_headroom`` / ``low_commit_headroom``), False
    (``healthy_quiet``) when current AND prior headroom are healthy without
    requiring a zero page-output delta, and None for unknown/stale/malformed/
    unsupported telemetry or a backwards page-output counter. A rising
    page-output delta is preserved as a non-blocking diagnostic. Only
    ``pressure is False`` exposes separate live/commit headroom fields.
    """
    def _none(reason, *, delta=None, interval=None):
        return PairPressureDecision(
            pressure=None,
            reason=reason,
            live_available_bytes=None,
            commit_available_bytes=None,
            pages_out_delta=delta,
            interval_ns=interval,
        )

    now = _strict_int(now_ns, 0)
    if now is None:
        return _none("invalid_now")
    if not isinstance(current, PairPressureSample):
        return _none("invalid_sample")
    if not _sample_structure_ok(current):
        return _none("invalid_sample")

    # Freshness of the latest sample.
    if current.end_monotonic_ns > now:
        return _none("sample_in_future")
    if now - current.end_monotonic_ns > _MAX_SAMPLE_AGE_NS:
        return _none("sample_stale")

    # Low current headroom wins whenever current memory telemetry is fresh,
    # even without page delta or prior sample.
    low = _low_reason(current)
    if low is not None:
        delta, interval = _comparable_delta(previous, current)
        return PairPressureDecision(
            pressure=True,
            reason=low,
            live_available_bytes=None,
            commit_available_bytes=None,
            pages_out_delta=delta,
            interval_ns=interval,
        )

    # Any remaining unknown on current (status/pages/callback) yields None.
    if current.reason is not None:
        return _none(current.reason)
    if previous is None:
        return _none("missing_previous")
    if not isinstance(previous, PairPressureSample):
        return _none("invalid_sample")
    if not _sample_structure_ok(previous):
        return _none("invalid_sample")
    if previous.reason is not None:
        return _none(previous.reason)

    # Ordered, nonoverlapping, same physical total, sane interval.
    if previous.end_monotonic_ns > current.start_monotonic_ns:
        return _none("overlapping_samples")
    interval = current.end_monotonic_ns - previous.end_monotonic_ns
    if interval < _MIN_INTERVAL_NS or interval > _MAX_INTERVAL_NS:
        return _none("interval_out_of_range")
    if previous.total_phys_bytes != current.total_phys_bytes:
        return _none("physical_total_changed")

    delta = int(current.pages_out_total) - int(previous.pages_out_total)
    if delta < 0:
        return _none("pages_out_backwards")

    # Rising Pages Output/sec is diagnostic only (mmap cache writes can
    # increment it); pressure=False requires healthy current AND prior
    # headroom, not a zero page-output delta.
    if not _healthy_above_low(previous):
        return _none(
            "previous_headroom_low", delta=delta, interval=interval,
        )
    return PairPressureDecision(
        pressure=False,
        reason="healthy_quiet",
        live_available_bytes=int(current.live_available_bytes),
        commit_available_bytes=int(current.commit_available_bytes),
        pages_out_delta=delta,
        interval_ns=interval,
    )
