"""ZM-550-M3d7j4 — J3 -> J2 projection dispatch tests (synthetic, deterministic).

The dispatch is exercised with a fake ``multiprocessing`` shim (simulated
``RawArray`` and ``current_process``), a simulated J2 ``build_projection_batch``
and tiny in-memory descriptors. No process is spawned and no large allocation
happens. One small seam test uses a real 52-byte ``RawArray`` and the real J1
``prepare_projection_initargs`` provenance check without forcing worker
processes. All expectations use independent literal arithmetic.
"""

from __future__ import annotations

import gc
from types import SimpleNamespace

import pytest

from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_projection_dispatch as ppd
from zemosaic.core.zegrid.photometric_projection_worker import (
    prepare_projection_initargs,
)

MiB = 2 ** 20

# Synthetic tiny geometry: S = A = 16, n = 20.
S = 16
A = 16
N = 20
WORKER = 512 * MiB + 64 * S + 512 * A
SLOT = 13 * A
IPC = 16 * MiB
STEP = WORKER + SLOT + IPC
RESERVE = 256 * MiB + 65536 * N
SERIAL = 1_000_000


def _ram_for(k: int) -> int:
    return SERIAL + RESERVE + k * STEP


def _live_for(k: int) -> int:
    return RESERVE + k * STEP


HUGE = 10 ** 15


# ---------------------------------------------------------------------------
# Synthetic descriptors, fake RawArray/multiprocessing and fake J2
# ---------------------------------------------------------------------------


def _canvas(width: int = 16, height: int = 16):
    return zg.GlobalCanvas(
        canvas_id="dispatch-test",
        wcs_header="",
        width=width,
        height=height,
        resolution_deg=0.001,
    )


def _frame(name: str, h: int = 4, w: int = 4):
    return zg.FrameDescriptor(
        frame_id=zg.FrameId(name),
        source_path=f"/tmp/{name}",
        shape_hw=(h, w),
        wcs_header="",
        header_sha256="",
        instrument="",
    )


def _dataset(n: int = N, shape=(4, 4), bbox=(0, 4, 0, 4)):
    frames = [_frame(f"f{i:03d}", *shape) for i in range(n)]
    bboxes = [bbox for _ in range(n)]
    factors = [None for _ in range(n)]
    return frames, bboxes, factors


class _FakeSlot:
    def __init__(self, tracker, size):
        self.size = size
        self._tracker = tracker

    def __del__(self):
        self._tracker.released += 1


class _Tracker:
    def __init__(self):
        self.created = []
        self.released = 0


class _FakeContext:
    def __init__(self, tracker, *, fail_at=None, boom=None):
        self.tracker = tracker
        self.fail_at = fail_at
        self.boom = boom if boom is not None else RuntimeError("allocation boom")
        self.calls = []

    def RawArray(self, typecode, size):
        self.calls.append((typecode, size))
        if self.fail_at is not None and len(self.calls) == self.fail_at:
            raise self.boom
        slot = _FakeSlot(self.tracker, size)
        self.tracker.created.append(size)
        return slot


class _FakeMP:
    def __init__(self, ctx, *, daemon=False):
        self.ctx = ctx
        self.daemon = daemon
        self.context_calls = []

    def current_process(self):
        return SimpleNamespace(daemon=self.daemon)

    def get_context(self, method):
        self.context_calls.append(method)
        return self.ctx


class _RecordingStore:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.cleared = False

    def stage(self, index, bbox, rgb, valid):
        self.calls.append(index)
        raise AssertionError("dispatch must never stage directly")

    def close(self):
        self.closed = True

    def clear(self):
        self.cleared = True


class _NoStageStore:
    stage = None


def _install_mp(monkeypatch, *, daemon=False, fail_at=None, boom=None):
    tracker = _Tracker()
    ctx = _FakeContext(tracker, fail_at=fail_at, boom=boom)
    fake_mp = _FakeMP(ctx, daemon=daemon)
    monkeypatch.setattr(ppd, "multiprocessing", fake_mp)
    return fake_mp, ctx, tracker


def _install_j2(monkeypatch, *, sentinel=("ref",), error=None):
    calls = []

    def build(**kwargs):
        slots = kwargs["slots"]
        calls.append({
            "key": sorted(kwargs),
            "count": len(slots),
            "sizes": [slot.size for slot in slots],
            "ids": [id(slot) for slot in slots],
            "slots_are_tuple": isinstance(slots, tuple),
            "frames_len": len(kwargs["frames"]),
            "bboxes_len": len(kwargs["bboxes"]),
            "factors_len": len(kwargs["relative_factors"]),
            "canvas": kwargs["canvas"],
            "store": kwargs["store"],
        })
        if error is not None:
            kwargs = None
            slots = None
            raise error
        kwargs = None
        slots = None
        return sentinel

    monkeypatch.setattr(ppd, "build_projection_batch", build)
    return calls


def _invoke(
    *,
    frames,
    bboxes,
    factors,
    canvas,
    store,
    live_fn,
    serial_peak_bytes=SERIAL,
    ram_budget_bytes=HUGE,
    cpu_slots=16,
    requested_workers=12,
    legacy_worker_limit=12,
):
    return ppd.try_build_projection_batch(
        frames=frames,
        bboxes=bboxes,
        relative_factors=factors,
        canvas=canvas,
        store=store,
        serial_peak_bytes=serial_peak_bytes,
        ram_budget_bytes=ram_budget_bytes,
        live_available_bytes_fn=live_fn,
        cpu_slots=cpu_slots,
        requested_workers=requested_workers,
        legacy_worker_limit=legacy_worker_limit,
    )


def _scripted_live(values):
    calls = []

    def live():
        value = values[len(calls)]
        calls.append(value)
        if isinstance(value, BaseException):
            raise value
        return value

    return live, calls


# ---------------------------------------------------------------------------
# Core sizing / slot retention flow
# ---------------------------------------------------------------------------


def test_12_to_7_retains_only_seven_slots_and_calls_j2_once(monkeypatch):
    fake_mp, ctx, tracker = _install_mp(monkeypatch)
    sentinel = tuple(f"ref-{i}" for i in range(N))
    j2_calls = _install_j2(monkeypatch, sentinel=sentinel)
    frames, bboxes, factors = _dataset()
    store = _RecordingStore()
    live_fn, live_calls = _scripted_live([_live_for(12), _live_for(7)])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=store,
        live_fn=live_fn,
        ram_budget_bytes=_ram_for(12),
    )

    assert live_calls == [_live_for(12), _live_for(7)]
    assert fake_mp.context_calls == ["spawn"]
    assert ctx.calls == [("B", SLOT)] * 12
    assert decision.pool_workers == 7
    assert decision.reason == "admitted"
    assert decision.slot_bytes == SLOT
    assert decision.live_available_bytes == _live_for(7)
    assert len(j2_calls) == 1
    call = j2_calls[0]
    assert call["count"] == 7
    assert call["sizes"] == [SLOT] * 7
    assert call["slots_are_tuple"] is True
    assert call["frames_len"] == N
    assert call["bboxes_len"] == N
    assert call["factors_len"] == N
    assert call["canvas"] is not None
    assert call["store"] is store
    assert refs == sentinel
    assert store.closed is False
    assert store.cleared is False
    gc.collect()
    assert tracker.released == 12


def test_second_probe_serial_releases_all_slots_without_staging(monkeypatch):
    fake_mp, ctx, tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    store = _RecordingStore()
    live_fn, live_calls = _scripted_live([_live_for(12), _live_for(1)])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=store,
        live_fn=live_fn,
        ram_budget_bytes=_ram_for(12),
    )

    assert live_calls == [_live_for(12), _live_for(1)]
    assert len(ctx.calls) == 12
    assert decision.pool_workers == 0
    assert decision.reason == "live_budget"
    assert decision.live_available_bytes == _live_for(1)
    assert refs is None
    assert j2_calls == []
    assert store.closed is False
    gc.collect()
    assert tracker.released == 12


def test_higher_second_probe_never_increases_workers(monkeypatch):
    _fake_mp, ctx, tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch, sentinel=("ref",))
    frames, bboxes, factors = _dataset()
    store = _RecordingStore()
    live_fn, live_calls = _scripted_live([_live_for(6), HUGE])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=store,
        live_fn=live_fn,
        ram_budget_bytes=_ram_for(12),
    )

    assert live_calls == [_live_for(6), HUGE]
    assert len(ctx.calls) == 6
    assert decision.pool_workers == 6
    assert decision.live_available_bytes == _live_for(6)
    assert j2_calls[0]["count"] == 6
    assert refs == ("ref",)
    gc.collect()
    assert tracker.released == 6


# ---------------------------------------------------------------------------
# Caps: CPU, daemon, legacy; configs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides, expected_workers, expected_reason",
    [
        ({"cpu_slots": 3}, 3, "admitted"),
        ({"legacy_worker_limit": 2}, 2, "admitted"),
        ({"requested_workers": 5}, 5, "admitted"),
        ({"cpu_slots": 0}, 0, "cpu_limit"),
        ({"legacy_worker_limit": 0}, 0, "legacy_limit"),
        ({"requested_workers": 1}, 0, "worker_limit"),
    ],
)
def test_caps_control_decision(
    monkeypatch, overrides, expected_workers, expected_reason
):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    live_fn, live_calls = _scripted_live([HUGE, HUGE])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_fn,
        **overrides,
    )

    assert decision.pool_workers == expected_workers
    assert decision.reason == expected_reason
    if expected_workers == 0:
        assert live_calls == [HUGE]  # serial: no second probe
        assert ctx.calls == []
        assert j2_calls == []
        assert refs is None
    else:
        assert live_calls == [HUGE, HUGE]
        assert len(ctx.calls) == expected_workers
        assert j2_calls[0]["count"] == expected_workers


def test_daemon_parent_forces_serial_without_allocation(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch, daemon=True)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    live_fn, live_calls = _scripted_live([HUGE, HUGE])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_fn,
    )

    assert decision.pool_workers == 0
    assert decision.reason == "daemon"
    assert live_calls == [HUGE]
    assert ctx.calls == []
    assert j2_calls == []
    assert refs is None


def test_insufficient_work_single_frame_serial(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset(n=1)
    live_fn, live_calls = _scripted_live([HUGE, HUGE])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_fn,
    )

    assert decision.pool_workers == 0
    assert decision.reason == "insufficient_work"
    assert live_calls == [HUGE]
    assert ctx.calls == []
    assert j2_calls == []
    assert refs is None


# ---------------------------------------------------------------------------
# Exact thresholds and invalid probes at both probes
# ---------------------------------------------------------------------------


def test_first_probe_exact_threshold_and_one_below(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()

    live_exact, _ = _scripted_live([_live_for(2), _live_for(2)])
    decision_exact, _ = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_exact,
        ram_budget_bytes=_ram_for(12),
    )
    assert decision_exact.pool_workers == 2
    assert len(ctx.calls) == 2

    ctx.calls.clear()
    j2_calls.clear()
    live_below, live_calls = _scripted_live([_live_for(2) - 1, HUGE])
    decision_below, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_below,
        ram_budget_bytes=_ram_for(12),
    )
    assert live_calls == [_live_for(2) - 1]  # serial: second probe skipped
    assert decision_below.pool_workers == 0
    assert decision_below.reason == "live_budget"
    assert ctx.calls == []
    assert j2_calls == []
    assert refs is None


def test_second_probe_exact_threshold_and_one_below(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()

    live_exact, _ = _scripted_live([_live_for(12), _live_for(7)])
    decision_exact, _ = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_exact,
        ram_budget_bytes=_ram_for(12),
    )
    assert decision_exact.pool_workers == 7
    assert j2_calls[0]["count"] == 7

    ctx.calls.clear()
    j2_calls.clear()
    live_below, _ = _scripted_live([_live_for(12), _live_for(7) - 1])
    decision_below, _ = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_below,
        ram_budget_bytes=_ram_for(12),
    )
    assert decision_below.pool_workers == 6
    assert j2_calls[0]["count"] == 6
    assert len(ctx.calls) == 12


@pytest.mark.parametrize(
    "bad_value, expected_error",
    [
        (0, MemoryError),
        (-1, MemoryError),
        (True, MemoryError),
        (False, MemoryError),
        (1.5, MemoryError),
        ("100", MemoryError),
        (None, MemoryError),
    ],
)
def test_invalid_first_probe_rejected_before_allocation(
    monkeypatch, bad_value, expected_error
):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    live_fn, _live_calls = _scripted_live([bad_value, HUGE])

    with pytest.raises(expected_error):
        _invoke(
            frames=frames,
            bboxes=bboxes,
            factors=factors,
            canvas=_canvas(),
            store=_RecordingStore(),
            live_fn=live_fn,
        )
    assert ctx.calls == []
    assert j2_calls == []


@pytest.mark.parametrize(
    "bad_value, expected_error",
    [
        (0, MemoryError),
        (-5, MemoryError),
        (True, MemoryError),
        (False, MemoryError),
        (2.25, MemoryError),
        ("huge", MemoryError),
        (None, MemoryError),
    ],
)
def test_invalid_second_probe_rejected_and_slots_released(
    monkeypatch, bad_value, expected_error
):
    _fake_mp, ctx, tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    live_fn, live_calls = _scripted_live([_live_for(12), bad_value])

    with pytest.raises(expected_error):
        _invoke(
            frames=frames,
            bboxes=bboxes,
            factors=factors,
            canvas=_canvas(),
            store=_RecordingStore(),
            live_fn=live_fn,
        )
    assert len(live_calls) == 2
    assert len(ctx.calls) == 12
    assert j2_calls == []
    gc.collect()
    assert tracker.released == 12


@pytest.mark.parametrize("probe_index", [0, 1])
def test_probe_exception_propagates_unchanged(monkeypatch, probe_index):
    _fake_mp, ctx, tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    boom = RuntimeError("live probe failed")
    values = [HUGE, boom] if probe_index == 1 else [boom, HUGE]
    live_fn, _live_calls = _scripted_live(values)

    with pytest.raises(RuntimeError) as excinfo:
        _invoke(
            frames=frames,
            bboxes=bboxes,
            factors=factors,
            canvas=_canvas(),
            store=_RecordingStore(),
            live_fn=live_fn,
        )
    assert excinfo.value is boom
    assert j2_calls == []
    if probe_index == 1:
        assert len(ctx.calls) == 12
        gc.collect()
        assert tracker.released == 12
    else:
        assert ctx.calls == []


# ---------------------------------------------------------------------------
# S and A derived from distinct poses; validation before any read/allocation
# ---------------------------------------------------------------------------


def test_S_and_A_come_from_distinct_poses(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames = [_frame("pose-a", 10, 2), _frame("pose-b", 3, 3)]
    bboxes = [(0, 2, 0, 2), (0, 6, 0, 5)]  # areas 4 and 30
    factors = [None, (1.0, 2.0, 0.5)]
    canvas = _canvas(20, 20)
    live_fn, _live_calls = _scripted_live([HUGE, HUGE])

    decision, _refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=canvas,
        store=_RecordingStore(),
        live_fn=live_fn,
        requested_workers=2,
        cpu_slots=2,
        legacy_worker_limit=2,
    )

    assert decision.max_source_px == 20  # pose-a
    assert decision.max_bbox_px == 30  # pose-b
    assert decision.pool_workers == 2
    assert decision.slot_bytes == 13 * 30
    assert ctx.calls == [("B", 13 * 30)] * 2
    assert j2_calls[0]["count"] == 2


def test_invalid_inputs_do_not_probe_live_allocate_or_call_j2(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    base_frames, base_bboxes, base_factors = _dataset(n=4)
    canvas = _canvas()

    cases = [
        # lengths
        dict(frames=[], bboxes=[], factors=[]),
        dict(frames=base_frames, bboxes=base_bboxes[:3], factors=base_factors),
        dict(frames=base_frames, bboxes=base_bboxes, factors=base_factors[:3]),
        # frame type / shape
        dict(frames=["nope"] + base_frames[1:], bboxes=base_bboxes, factors=base_factors),
        dict(frames=[_frame("zero", 0, 4)] + base_frames[1:], bboxes=base_bboxes, factors=base_factors),
        dict(frames=[_frame("bool", True, 4)] + base_frames[1:], bboxes=base_bboxes, factors=base_factors),
        # bboxes
        dict(frames=base_frames, bboxes=[(-1, 2, 0, 2)] + base_bboxes[1:], factors=base_factors),
        dict(frames=base_frames, bboxes=[(0, 2, -1, 2)] + base_bboxes[1:], factors=base_factors),
        dict(frames=base_frames, bboxes=[(2, 2, 0, 2)] + base_bboxes[1:], factors=base_factors),
        dict(frames=base_frames, bboxes=[(0, 17, 0, 2)] + base_bboxes[1:], factors=base_factors),
        dict(frames=base_frames, bboxes=[(0, 2, 0, 17)] + base_bboxes[1:], factors=base_factors),
        dict(frames=base_frames, bboxes=[(0, True, 0, 2)] + base_bboxes[1:], factors=base_factors),
        dict(frames=base_frames, bboxes=[(0, 2, 0)] + base_bboxes[1:], factors=base_factors),
        # relative factors
        dict(frames=base_frames, bboxes=base_bboxes, factors=[(0.0, 1.0, 1.0)] + base_factors[1:]),
        dict(frames=base_frames, bboxes=base_bboxes, factors=[(1.0, -1.0, 1.0)] + base_factors[1:]),
        dict(frames=base_frames, bboxes=base_bboxes, factors=[(1.0, True, 1.0)] + base_factors[1:]),
        dict(frames=base_frames, bboxes=base_bboxes, factors=[(1.0, 2.0)] + base_factors[1:]),
        dict(frames=base_frames, bboxes=base_bboxes, factors=["bad"] + base_factors[1:]),
    ]
    for case in cases:
        live_fn, live_calls = _scripted_live([HUGE, HUGE])
        with pytest.raises((TypeError, ValueError)):
            _invoke(
                frames=case["frames"],
                bboxes=case["bboxes"],
                factors=case["factors"],
                canvas=canvas,
                store=_RecordingStore(),
                live_fn=live_fn,
            )
        assert live_calls == []
    assert ctx.calls == []
    assert j2_calls == []


def test_invalid_canvas_and_store_refused_before_probe(monkeypatch):
    _fake_mp, ctx, _tracker = _install_mp(monkeypatch)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset(n=2)

    for canvas in ("not-a-canvas", _canvas(0, 16), _canvas(16, 0)):
        live_fn, live_calls = _scripted_live([HUGE])
        with pytest.raises((TypeError, ValueError)):
            _invoke(
                frames=frames,
                bboxes=bboxes,
                factors=factors,
                canvas=canvas,
                store=_RecordingStore(),
                live_fn=live_fn,
            )
        assert live_calls == []

    live_fn, live_calls = _scripted_live([HUGE])
    with pytest.raises(TypeError):
        _invoke(
            frames=frames,
            bboxes=bboxes,
            factors=factors,
            canvas=_canvas(),
            store=_NoStageStore(),
            live_fn=live_fn,
        )
    assert live_calls == []
    assert ctx.calls == []
    assert j2_calls == []


# ---------------------------------------------------------------------------
# Partial allocation and J2 error: no retry, original error, release refs
# ---------------------------------------------------------------------------


def test_partial_allocation_releases_prior_refs_and_propagates(monkeypatch):
    boom = RuntimeError("third allocation failed")
    _fake_mp, ctx, tracker = _install_mp(monkeypatch, fail_at=3, boom=boom)
    j2_calls = _install_j2(monkeypatch)
    frames, bboxes, factors = _dataset()
    live_fn, live_calls = _scripted_live([HUGE, HUGE])

    with pytest.raises(RuntimeError) as excinfo:
        _invoke(
            frames=frames,
            bboxes=bboxes,
            factors=factors,
            canvas=_canvas(),
            store=_RecordingStore(),
            live_fn=live_fn,
            requested_workers=3,
            cpu_slots=3,
            legacy_worker_limit=3,
        )
    assert excinfo.value is boom
    assert len(ctx.calls) == 3
    assert live_calls == [HUGE]  # second probe never reached
    assert j2_calls == []
    gc.collect()
    assert tracker.released == 2


def test_j2_error_propagates_once_without_retry_and_releases_slots(monkeypatch):
    _fake_mp, ctx, tracker = _install_mp(monkeypatch)
    boom = RuntimeError("j2 failed")
    j2_calls = _install_j2(monkeypatch, error=boom)
    frames, bboxes, factors = _dataset()
    store = _RecordingStore()
    live_fn, live_calls = _scripted_live([HUGE, HUGE])

    with pytest.raises(RuntimeError) as excinfo:
        _invoke(
            frames=frames,
            bboxes=bboxes,
            factors=factors,
            canvas=_canvas(),
            store=store,
            live_fn=live_fn,
        )
    assert excinfo.value is boom
    assert len(j2_calls) == 1
    assert len(live_calls) == 2
    assert len(ctx.calls) == 12
    assert store.closed is False
    assert store.cleared is False
    gc.collect()
    assert tracker.released == 12


# ---------------------------------------------------------------------------
# Small seam test: real tiny RawArray + real J1 provenance validation
# ---------------------------------------------------------------------------


def test_small_seam_real_rawarray_provenance(monkeypatch):
    # Patch only current_process so the real spawn RawArray path is used with a
    # tiny 52-byte allocation; no worker process is started.
    monkeypatch.setattr(
        ppd.multiprocessing,
        "current_process",
        lambda: SimpleNamespace(daemon=False),
    )
    frames = [_frame("seam-a", 2, 2), _frame("seam-b", 2, 2)]
    bboxes = [(0, 2, 0, 2), (0, 2, 0, 2)]
    factors = [None, (1.0, 1.0, 1.0)]
    canvas = _canvas(4, 4)

    calls = []

    def build(**kwargs):
        slots = kwargs["slots"]
        returned = prepare_projection_initargs(slots, kwargs["canvas"])
        calls.append((len(slots), [len(slot) for slot in slots], returned[0] is slots))
        return ("seam-ref-0", "seam-ref-1")

    monkeypatch.setattr(ppd, "build_projection_batch", build)
    live_fn, _live_calls = _scripted_live([HUGE, HUGE])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=canvas,
        store=_RecordingStore(),
        live_fn=live_fn,
        ram_budget_bytes=HUGE,
        requested_workers=2,
        cpu_slots=2,
        legacy_worker_limit=2,
    )

    assert decision.pool_workers == 2
    assert decision.slot_bytes == 13 * 4
    assert calls == [(2, [52, 52], True)]
    assert refs == ("seam-ref-0", "seam-ref-1")


# ---------------------------------------------------------------------------
# Rework-1 regressions: surplus slot lifetime and frozen validated inputs
# ---------------------------------------------------------------------------


def test_surplus_slots_released_before_j2_entry_with_real_rawarrays(monkeypatch):
    import multiprocessing as mp
    import weakref

    monkeypatch.setattr(
        ppd.multiprocessing,
        "current_process",
        lambda: SimpleNamespace(daemon=False),
    )
    real_get_context = ppd.multiprocessing.get_context
    created = []

    class _TrackingContext:
        def __init__(self, real_context):
            self._real_context = real_context

        def RawArray(self, typecode, size):
            obj = self._real_context.RawArray(typecode, size)
            created.append(weakref.ref(obj))
            return obj

    def tracking_get_context(method):
        return _TrackingContext(real_get_context(method))

    monkeypatch.setattr(
        ppd.multiprocessing, "get_context", tracking_get_context
    )

    alive_at_entry = []
    lengths_at_entry = []
    capacities_at_entry = []

    def build(**kwargs):
        slots = kwargs["slots"]
        alive_at_entry.append(
            sum(1 for ref in created if ref() is not None)
        )
        lengths_at_entry.append(len(slots))
        capacities_at_entry.append(tuple(len(slot) for slot in slots))
        return ("real-ref",)

    monkeypatch.setattr(ppd, "build_projection_batch", build)
    frames, bboxes, factors = _dataset()
    live_fn, _live_calls = _scripted_live([_live_for(12), _live_for(7)])

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live_fn,
        ram_budget_bytes=_ram_for(12),
    )

    assert decision.pool_workers == 7
    assert len(created) == 12
    assert lengths_at_entry == [7]
    assert alive_at_entry == [7]
    assert capacities_at_entry == [(SLOT,) * 7]
    assert refs == ("real-ref",)
    # All own references released after return, without forcing gc.
    assert all(ref() is None for ref in created)


@pytest.mark.parametrize("mutation_probe", [1, 2])
def test_probe_mutations_do_not_change_frozen_validated_inputs(
    monkeypatch, mutation_probe
):
    _fake_mp, _ctx, _tracker = _install_mp(monkeypatch)
    frames, bboxes, factors = _dataset()

    # Mutable external list elements and sublists supplied by the caller.
    frames = list(frames)
    mutable_frame = zg.FrameDescriptor(
        frame_id=zg.FrameId("f000"),
        source_path="/tmp/f000",
        shape_hw=[4, 4],
        wcs_header="",
        header_sha256="",
        instrument="",
    )
    frames[0] = mutable_frame
    shape_list = mutable_frame.shape_hw

    bboxes = [list(bbox) for bbox in bboxes]
    factors = list(factors)
    factor_list = [1.0, 2.0, 3.0]
    factors[1] = factor_list

    def mutate_externals():
        frames[0] = _frame("replaced", 4000, 4000)
        shape_list[0] = 4000
        bboxes[0][:] = [0, 16, 0, 16]
        factors[0] = (2, 3, 4)
        factor_list[0] = 9.0

    live_calls = []

    def live():
        call_index = len(live_calls)
        live_calls.append(call_index)
        if mutation_probe == 1 and call_index == 0:
            mutate_externals()
        elif mutation_probe == 2 and call_index == 1:
            mutate_externals()
        return _live_for(12) if call_index == 0 else _live_for(7)

    seen = []

    def build(**kwargs):
        frames_arg = kwargs["frames"]
        bboxes_arg = kwargs["bboxes"]
        factors_arg = kwargs["relative_factors"]
        slots_arg = kwargs["slots"]
        seen.append({
            "frames_type": type(frames_arg),
            "bboxes_type": type(bboxes_arg),
            "factors_type": type(factors_arg),
            "frames_len": len(frames_arg),
            "logical_paths": tuple(
                frame.frame_id.logical_path for frame in frames_arg
            ),
            "shapes": tuple(tuple(frame.shape_hw) for frame in frames_arg),
            "shape_types": tuple(type(frame.shape_hw) for frame in frames_arg),
            "bboxes": tuple(tuple(bbox) for bbox in bboxes_arg),
            "bbox_types": tuple(type(bbox) for bbox in bboxes_arg),
            "factors": tuple(
                None if factor is None else tuple(factor)
                for factor in factors_arg
            ),
            "factor_types": tuple(type(factor) for factor in factors_arg),
            "slot_count": len(slots_arg),
            "slot_sizes": tuple(slot.size for slot in slots_arg),
        })
        return ("frozen-ref",)

    monkeypatch.setattr(ppd, "build_projection_batch", build)

    decision, refs = _invoke(
        frames=frames,
        bboxes=bboxes,
        factors=factors,
        canvas=_canvas(),
        store=_RecordingStore(),
        live_fn=live,
        ram_budget_bytes=_ram_for(12),
    )

    # The mutation really happened by the end of the probes.
    assert frames[0].frame_id.logical_path == "replaced"
    assert shape_list[0] == 4000
    assert bboxes[0] == [0, 16, 0, 16]
    assert factors[0] == (2, 3, 4)
    assert factor_list[0] == 9.0

    assert decision.pool_workers == 7
    assert decision.max_source_px == 16
    assert decision.max_bbox_px == 16
    assert decision.slot_bytes == SLOT
    assert decision.live_available_bytes == _live_for(7)
    assert refs == ("frozen-ref",)
    assert len(seen) == 1
    record = seen[0]
    assert record["frames_type"] is tuple
    assert record["bboxes_type"] is tuple
    assert record["factors_type"] is tuple
    assert record["frames_len"] == N
    assert record["logical_paths"][0] == "f000"
    assert all(path.startswith("f") and path != "replaced"
               for path in record["logical_paths"])
    assert record["shapes"] == ((4, 4),) * N
    assert record["shape_types"] == (tuple,) * N
    assert record["bboxes"] == ((0, 4, 0, 4),) * N
    assert record["bbox_types"] == (tuple,) * N
    assert record["factors"][0] is None
    assert record["factors"][1] == (1.0, 2.0, 3.0)
    assert all(factor is None for factor in record["factors"][2:])
    assert record["factor_types"][0] is type(None)
    assert record["factor_types"][1] is tuple
    assert all(
        factor_type is type(None)
        for factor_type in record["factor_types"][2:]
    )
    assert record["slot_count"] == 7
    assert record["slot_sizes"] == (SLOT,) * 7
