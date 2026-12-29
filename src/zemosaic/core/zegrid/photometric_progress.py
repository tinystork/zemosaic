"""ZM-550-M3d1 — Pass-1 photometric instrumentation (pure observer, non-fatal).

Observation only: nothing here participates in any photometric calculation,
ordering, weight, cache, memory or plan identity. The observer callback API is::

    observer(event, stage, done, total, detail)

with ``event`` in ``{"start", "progress", "end"}``, ``total`` ``None`` when the
real total is unknown, and ``detail`` a bounded plain-text string that never
contains filesystem paths. Every callback failure is swallowed so observation
can never change or abort science; calculation exceptions are never caught.

Progress is throttled on a monotonic clock (first + final + roughly every
``interval_s`` seconds of activity) so per-unit formatting cost is avoided and
long serial loops (frames, zones, certification, rescue, pairs) still emit a
fresh line at the next completed unit. There is no thread and no fabricated
heartbeat, and no fake total (e.g. ``2N-1``) is ever reported.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

STAGE_PREFIX = "gauge:pass1:"
DEFAULT_PROGRESS_INTERVAL_S = 5.0
DETAIL_MAX_CHARS = 320
ETA_MIN_PROGRESS_SAMPLES = 2  # timed progress samples after the start sample
ETA_WINDOW_SAMPLES = 6


def _bound_detail(text) -> str:
    if text is None:
        return ""
    s = str(text).replace("\n", " ").replace("\r", " ").strip()
    if len(s) > DETAIL_MAX_CHARS:
        s = s[: DETAIL_MAX_CHARS - 3] + "..."
    return s


def _format_item(value) -> str:
    if isinstance(value, (tuple, list)):
        return ",".join(str(v) for v in value)
    return str(value)


def _format_extra(extra, labels) -> str:
    if extra is None:
        return ""
    if labels is not None and isinstance(extra, (tuple, list)):
        parts = [
            f"{labels[i]}={extra[i]}"
            for i in range(min(len(labels), len(extra)))
        ]
        return " ".join(parts)
    if isinstance(extra, (tuple, list)):
        return " ".join(str(v) for v in extra)
    return str(extra)


class Pass1IoMetrics:
    """Cumulative real FITS read/decode/reproject counters for phases A and C.

    Attached to the bounded provider stream; ``_ValidatingStream`` records one
    entry per real provider read (cache hits are not provider reads). Costs are
    cumulative monotonic seconds, kept distinct from the per-pair measurement
    cost accumulated by the solvers.
    """

    def __init__(self) -> None:
        self.by_phase = {
            "A": {
                "reads": 0,
                "read_s": 0.0,
                "decodes": 0,
                "decode_s": 0.0,
                "reprojections": 0,
                "reproject_s": 0.0,
            },
            "C": {
                "reads": 0,
                "read_s": 0.0,
                "decodes": 0,
                "decode_s": 0.0,
                "reprojections": 0,
                "reproject_s": 0.0,
            },
        }

    def record_read(self, phase: str, elapsed_s: float, breakdown=None) -> None:
        try:
            slot = self.by_phase.get(phase)
            if slot is None:
                return
            slot["reads"] += 1
            slot["read_s"] += max(0.0, float(elapsed_s))
            if isinstance(breakdown, dict):
                slot["decodes"] += int(breakdown.get("decoded", 0) or 0)
                slot["decode_s"] += max(0.0, float(breakdown.get("decode_s", 0.0)))
                slot["reprojections"] += int(breakdown.get("reprojected", 0) or 0)
                slot["reproject_s"] += max(
                    0.0, float(breakdown.get("reproject_s", 0.0))
                )
        except Exception:
            pass

    def phase(self, phase: str) -> dict:
        try:
            return dict(self.by_phase.get(phase, {}))
        except Exception:
            return {}

    def summary_text(self) -> str:
        try:
            a = self.by_phase["A"]
            c = self.by_phase["C"]
            return (
                "fits_io "
                f"A[reads={a['reads']} read_s={a['read_s']:.3f} "
                f"dec={a['decodes']} dec_s={a['decode_s']:.3f} "
                f"reproj={a['reprojections']} reproj_s={a['reproject_s']:.3f}] "
                f"C[reads={c['reads']} read_s={c['read_s']:.3f} "
                f"dec={c['decodes']} dec_s={c['decode_s']:.3f} "
                f"reproj={c['reprojections']} reproj_s={c['reproject_s']:.3f}]"
            )
        except Exception:
            return ""


class Pass1Progress:
    """Throttled, non-fatal Pass-1 stage observer with monotonic timing.

    When ``observer`` is ``None`` (or not callable) every method is a cheap
    no-op: no clock read, no allocation, no formatting, no callbacks.
    """

    def __init__(
        self,
        observer: Optional[Callable] = None,
        *,
        clock: Optional[Callable[[], float]] = None,
        interval_s: float = DEFAULT_PROGRESS_INTERVAL_S,
    ) -> None:
        self._observer = observer if callable(observer) else None
        self._clock = clock if clock is not None else time.monotonic
        self._interval_s = max(0.0, float(interval_s))
        self._stage: Optional[str] = None
        self._t0: Optional[float] = None
        self._last_emit_t: Optional[float] = None
        self._last_emitted_done: Optional[int] = None
        self._progress_emitted = False
        self._final_emitted = False
        self._samples: list[tuple[float, int]] = []
        self._stage_total: Optional[int] = None

    @property
    def enabled(self) -> bool:
        return self._observer is not None

    @staticmethod
    def _full_stage(stage: str) -> str:
        s = str(stage)
        if s.startswith(STAGE_PREFIX):
            return s
        return f"{STAGE_PREFIX}{s}"

    # -- lifecycle ----------------------------------------------------------

    def start(self, stage: str, total: Optional[int] = None, detail: str = "") -> None:
        if self._observer is None:
            return
        try:
            full = self._full_stage(stage)
            t0 = self._clock()
            self._stage = full
            self._stage_total = None if total is None else int(total)
            self._t0 = t0
            self._last_emit_t = t0
            self._last_emitted_done = 0
            self._progress_emitted = False
            self._final_emitted = False
            self._samples = [(0.0, 0)]
            self._call(
                "start", full, 0, self._stage_total,
                _bound_detail(detail),
            )
        except Exception:
            pass

    def progress(
        self,
        stage: str,
        done: int,
        total: Optional[int] = None,
        *,
        item=None,
        detail: str = "",
        extra=None,
        extra_labels=None,
        force: bool = False,
    ) -> None:
        if self._observer is None:
            return
        try:
            full = self._full_stage(stage)
            if self._stage != full or self._t0 is None:
                return
            done_i = int(done)
            total_v = self._stage_total if total is None else int(total)
            now = self._clock()
            elapsed = max(0.0, now - self._t0)
            is_final = (
                total_v is not None and total_v > 0 and done_i >= total_v
            )
            if not force:
                if not self._progress_emitted:
                    pass
                elif is_final:
                    if self._final_emitted and self._last_emitted_done == done_i:
                        return
                elif (self._last_emit_t is not None
                      and (now - self._last_emit_t) < self._interval_s):
                    return
            self._last_emit_t = now
            self._last_emitted_done = done_i
            self._progress_emitted = True
            if is_final:
                self._final_emitted = True
            self._samples.append((elapsed, done_i))
            if len(self._samples) > ETA_WINDOW_SAMPLES:
                self._samples = self._samples[-ETA_WINDOW_SAMPLES:]
            rate = None
            eta = None
            if total_v is not None and total_v > 0:
                if len(self._samples) >= 1 + ETA_MIN_PROGRESS_SAMPLES:
                    t_first, d_first = self._samples[0]
                    t_last, d_last = self._samples[-1]
                    dt = t_last - t_first
                    dd = d_last - d_first
                    if dt > 0.0 and dd > 0:
                        rate = dd / dt
                        remaining = max(0.0, float(total_v - done_i))
                        eta = remaining / rate if rate > 0.0 else None
            parts = []
            if detail:
                parts.append(str(detail))
            if item is not None:
                parts.append(f"item={_format_item(item)}")
            extra_s = _format_extra(extra, extra_labels)
            if extra_s:
                parts.append(extra_s)
            parts.append(f"elapsed={elapsed:.2f}s")
            if rate is not None:
                parts.append(f"rate={rate:.3f}/s")
            if eta is not None:
                parts.append(f"eta={eta:.1f}s")
            self._call(
                "progress", full, done_i, total_v,
                _bound_detail(" ".join(parts)),
            )
        except Exception:
            pass

    def end(
        self,
        stage: str,
        done: Optional[int] = None,
        total: Optional[int] = None,
        detail: str = "",
        extra=None,
        extra_labels=None,
    ) -> None:
        if self._observer is None:
            return
        try:
            full = self._full_stage(stage)
            if self._stage != full or self._t0 is None:
                return
            now = self._clock()
            elapsed = max(0.0, now - self._t0)
            done_i = int(self._last_emitted_done or 0) if done is None else int(done)
            total_v = self._stage_total if total is None else int(total)
            parts = []
            if detail:
                parts.append(str(detail))
            extra_s = _format_extra(extra, extra_labels)
            if extra_s:
                parts.append(extra_s)
            parts.append(f"elapsed={elapsed:.2f}s")
            self._call(
                "end", full, done_i, total_v,
                _bound_detail(" ".join(parts)),
            )
            self._stage = None
            self._t0 = None
            self._samples = []
        except Exception:
            pass

    # -- internals ----------------------------------------------------------

    def _call(
        self,
        event: str,
        stage: str,
        done: int,
        total: Optional[int],
        detail: str,
    ) -> None:
        observer = self._observer
        if observer is None:
            return
        try:
            observer(event, stage, int(done), total, detail)
        except Exception:
            pass
