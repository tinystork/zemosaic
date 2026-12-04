"""ZM-FRESH-DENSE-OVERLAP-20261204 — dense staged CPU/GPU overlap on FRESH runs.

Two independent proofs, both WITHOUT a restored/imported gauge:

1. A 527-frame Windows-shaped ARITHMETIC witness (NGC7023 shape, no FITS
   allocation): the historical whole-cache credit excludes ONE-cell-ahead
   overlap. The corrected path admits it at the larger resumed-run budget,
   while honestly retaining p=0 at the tighter fresh-run budget. The fresh
   gauge keeps its COMPUTE phase and additionally charges its persistent
   result via a derived nominal payload estimate (never a faked restoration).

2. A REAL tiny fresh PRODUCT run through the actual orchestration path (no
   gauge restore/import), using a qualified fake-GPU seam (CPU math labelled
   ``gpu``). It proves observed producer-next/consumer-current overlap and
   byte-identical science vs a forced serial (prefetch 0) control.

No native CUDA is claimed anywhere; the fake-GPU boundary is explicit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL = REPO_ROOT / "tools" / "zegrid_routine" / "make_routine_corpus.py"

from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import gpu_readiness as zgr  # noqa: E402
from zemosaic.core.zegrid import ram_contract as rcontract  # noqa: E402
from zemosaic.core.zegrid import parallel as zpar  # noqa: E402

MIB = 2 ** 20
GIB = 2 ** 30
FITS_NAMES = ("mosaic_grid.fits", "mosaic_grid_coverage.fits")

# ---------------------------------------------------------------------------
# Windows NGC7023 shape (read-only arithmetic facts from the live run)
# ---------------------------------------------------------------------------

WIN_N_FRAMES = 527
WIN_LAYOUT = (4, 5)          # rows, cols -> 20 cells (5 cols x 4 rows)
WIN_CANVAS_HW = (2602, 4182) # height, width (actual observed canvas)
WIN_HALO = 128
WIN_TILE = 128
WIN_CACHE_WORKERS = 14
WIN_GAUGE_WORKERS = 14
WIN_RAW_AVAILABLE = 15105490944      # fresh adjudication raw
WIN_BUDGET = int((9 * WIN_RAW_AVAILABLE) // 10)
WIN_RESUME_RAW_AVAILABLE = 20050722816  # resumed adjudication raw
WIN_RESUME_BUDGET = int((9 * WIN_RESUME_RAW_AVAILABLE) // 10)

# ACTUAL heterogeneous per-row patch heights / per-col patch widths
# (read-only Windows geometry: 1173x648, 1173x776, 1173x777, 1302x648,
# 1302x776, 1302x777, edge 1174). WORST patch = 1302 x 777 = 1 011 654 px.
WIN_ROW_PATCH_H = (1173, 1302, 1302, 1174)
WIN_COL_PATCH_W = (648, 776, 777, 776, 648)
WIN_WORST_PATCH_HW = (1302, 777)


class _WinBundle:
    pass


def _win_bundle(raw_available=None):
    canvas_px = int(WIN_CANVAS_HW[0]) * int(WIN_CANVAS_HW[1])
    raw = int(WIN_RAW_AVAILABLE if raw_available is None else raw_available)
    budget = int((9 * raw) // 10)
    worst_px = int(WIN_WORST_PATCH_HW[0]) * int(WIN_WORST_PATCH_HW[1])
    bundle = _WinBundle()
    bundle.envelope = SimpleNamespace(
        raw_available_bytes=int(raw),
        factor_num=9,
        factor_den=10,
        budget_bytes=int(budget),
        layout=tuple(int(v) for v in WIN_LAYOUT),
        refinement_rank=1,
        pinned=False,
    )
    bundle.shared_bytes = int(rcontract.PROCESS_BASELINE_BYTES)
    bundle.cache_worker_footprint_bytes = int(
        zz.zpar.cache_footprint_bytes(worst_px)
    )
    bundle.gauge_worker_footprint_bytes = int(
        zz.zpar.gauge_footprint_bytes(canvas_px)
    )
    bundle.gauge_workers = int(WIN_GAUGE_WORKERS)
    bundle.cache_build_workers = int(WIN_CACHE_WORKERS)
    bundle.layout = {"nx": int(WIN_LAYOUT[1]), "ny": int(WIN_LAYOUT[0])}
    bundle.storage_profile = "dense"
    bundle.cell_specs = []
    bundle.cell_tasks = []
    bundle.cell_ctxs = []
    bundle.attempts = []
    bundle.cpu_fallback_info = {}
    return bundle


def _win_cell_ctxs():
    rows, cols = (int(v) for v in WIN_LAYOUT)
    core_h = int(WIN_CANVAS_HW[0]) // rows
    core_w = int(WIN_CANVAS_HW[1]) // cols
    out = []
    for row in range(rows):
        ph = int(WIN_ROW_PATCH_H[row])
        for col in range(cols):
            pw = int(WIN_COL_PATCH_W[col])
            cell = SimpleNamespace(
                cell_id=f"r{row:04d}c{col:04d}",
                core=SimpleNamespace(
                    x0=col * core_w,
                    y0=row * core_h,
                    x1=(col + 1) * core_w,
                    y1=(row + 1) * core_h,
                ),
            )
            patch = SimpleNamespace(
                patch=SimpleNamespace(width=pw, height=ph),
                patch_shape_hw=(ph, pw),
            )
            mem = SimpleNamespace(
                patch_ids=tuple(f"win_{i}" for i in range(int(WIN_N_FRAMES)))
            )
            out.append((row, col, cell, patch, mem))
    return tuple(out)


def _win_readiness():
    return zgr.GpuReadiness(
        status=zgr.STATUS_USABLE,
        reason_code=zgr.REASON_GPU_OK,
        available=True,
        dependency_declared=True,
        dependency_importable=True,
        cupy_version="model-only",
        device_count=1,
        device_index=0,
        device_name="Windows-shaped model device",
        vram_total_bytes=8589410304,
        vram_free_bytes=6717387571,
    )


def _win_decide(monkeypatch, *, staged, storage_profile="dense",
                raw_available=None):
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", str(storage_profile))
    if staged is not None:
        monkeypatch.setattr(
            zz, "_r55_staged_consumer_credit_applies", lambda **kw: staged
        )
    monkeypatch.setattr(zz.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(
        zz.shutil,
        "disk_usage",
        lambda _p: SimpleNamespace(total=400 * GIB, used=0, free=200 * GIB),
    )
    canvas = SimpleNamespace(
        width=int(WIN_CANVAS_HW[1]),
        height=int(WIN_CANVAS_HW[0]),
        canvas_id="win-model",
    )
    return zz._r55_active_gpu_decide(
        bundle=_win_bundle(raw_available=raw_available),
        cell_ctxs=_win_cell_ctxs(),
        canvas=canvas,
        halo_px=int(WIN_HALO),
        cache_root="/tmp",
        output_dir="/tmp",
        frame_ids=tuple(f"win_{i}" for i in range(int(WIN_N_FRAMES))),
        gpu_probe={
            "available": True,
            "device": "Windows-shaped model device",
            "vram_total_bytes": 8589410304,
            "vram_free_bytes": 6717387571,
        },
        readiness=_win_readiness(),
        max_gpu_tile=int(WIN_TILE),
        gauge_restored=False,
        restored_gauge_resident_bytes=None,
        percell_enabled=False,
    )


def test_windows_witness_whole_cache_credit_excludes_overlap(monkeypatch):
    """CONTROL: the historical whole-cache credit excludes ONE-cell-ahead."""
    control = _win_decide(monkeypatch, staged=False)
    facts = control.facts
    assert facts["prefetch_staging_class"] == "dense_resident_cache"
    assert int(facts["per_unit_prefetch_host"]) == int(facts["per_unit_cache"])
    assert int(control.mapping["prefetch_units"]) == 0

    # The historical one-slot price is the WHOLE cache; the projection can
    # never fit the observed budget with the frozen 15 % margin.
    added = int(zz._r55_gpu_added_host_bound(control, int(WIN_TILE)))
    historical = int(
        rcontract.projected_host_peak_bytes(
            int(rcontract.PROCESS_BASELINE_BYTES),
            added,
            int(facts["concurrent_producer_bytes"]),
            1,
            int(facts["per_unit_cache"]),
        )
    )
    assert int(
        zz.renv.ceil_margin_div(
            historical,
            int(zz.renv.DEFAULT_MARGIN_NUM),
            int(zz.renv.DEFAULT_MARGIN_DEN),
        )
    ) > int(WIN_BUDGET)


def test_windows_witness_resume_budget_admits_one_cell_ahead(monkeypatch):
    """The corrected dense path admits ONE cell ahead under the RESUMED budget.

    The fresh gauge stays a COMPUTE phase (never a faked restoration) and its
    persistent result residency is a DERIVED CONCURRENT stack owner (added to
    the post-gauge stack peak, never folded into the gauge phase via max).
    """
    fresh = _win_decide(
        monkeypatch, staged=True, raw_available=WIN_RESUME_RAW_AVAILABLE
    )
    facts = fresh.facts
    mapping = fresh.mapping
    assert facts["prefetch_staging_class"] == zz._R55_STAGED_CLASS
    assert int(mapping["prefetch_units"]) == 1
    assert int(mapping["gpu_streaming_tile"]) == int(WIN_TILE)
    assert int(facts["per_unit_cache"]) == 6930976466  # the REAL cache

    # The fresh gauge is priced honestly: the gauge phase is the COMPUTE
    # footprint; the persistent result residency is a DERIVED CONCURRENT stack
    # owner sized by the GLOBAL frame count + actual frame-id lengths.
    assert facts["gauge_restored"] is False
    assert facts["gauge_phase_basis"] == "compute"
    assert facts["gauge_compute_priced"] is True
    assert facts["gauge_restored_resident_bytes"] is None
    assert int(facts["gauge_resident_bytes"]) == int(
        zz._r55_fresh_gauge_resident_bytes(frame_ids=facts["frame_ids"])
    )
    assert int(facts["gauge_resident_bytes"]) > 0
    assert len(facts["frame_ids"]) == int(WIN_N_FRAMES) == 527

    # Every owner term, explicitly (no whole-cache resident credit, no double
    # count): queued slot metadata + producer transient + consumer workspace
    # + the concurrent gauge residency.
    staged = int(facts["per_unit_prefetch_host"])
    assert int(staged) == int(
        zz._r55_dense_staged_resident_bytes(max_n_frames=int(WIN_N_FRAMES))
    )
    assert int(staged) < 2 * MIB
    owner = int(facts["concurrent_producer_bytes"])
    assert int(owner) > 0
    added = int(zz._r55_gpu_added_host_bound(fresh, int(WIN_TILE)))
    gauge_resident = int(facts["gauge_resident_bytes"])
    projected = int(
        rcontract.projected_host_peak_bytes(
            int(rcontract.PROCESS_BASELINE_BYTES), added, owner, 1, staged,
            gauge_resident_bytes=gauge_resident,
        )
    )
    assert int(fresh.plan_set.chosen.host_peak_bytes) == projected
    assert int(
        zz.renv.ceil_margin_div(
            projected,
            int(zz.renv.DEFAULT_MARGIN_NUM),
            int(zz.renv.DEFAULT_MARGIN_DEN),
        )
    ) <= int(WIN_RESUME_BUDGET)
    assert int(fresh.plan_set.aggregate_host_peak_bytes) <= int(
        WIN_RESUME_BUDGET
    )


def test_windows_witness_fresh_tight_budget_honestly_refuses(monkeypatch):
    """The FRESH budget is a genuine blocker: p=0 is honestly reported.

    The staged metadata credit alone is not enough under the FRESH observed
    budget: the producer transient + consumer workspace + concurrent gauge
    residency + frozen 15 % margin exceed it, so the corrected path honestly
    reports p=0 (never forces a result).
    """
    tight = _win_decide(monkeypatch, staged=True)
    facts = tight.facts
    assert facts["prefetch_staging_class"] == zz._R55_STAGED_CLASS
    assert int(tight.mapping["prefetch_units"]) == 0
    # The honest blocker: even the metadata-only staged slot + producer +
    # consumer + gauge residency cannot fit the FRESH budget with margin.
    added = int(zz._r55_gpu_added_host_bound(tight, int(WIN_TILE)))
    staged = int(facts["per_unit_prefetch_host"])
    owner = int(facts["concurrent_producer_bytes"])
    gauge_resident = int(facts["gauge_resident_bytes"])
    projected = int(
        rcontract.projected_host_peak_bytes(
            int(rcontract.PROCESS_BASELINE_BYTES), added, owner, 1, staged,
            gauge_resident_bytes=gauge_resident,
        )
    )
    assert int(
        zz.renv.ceil_margin_div(
            projected,
            int(zz.renv.DEFAULT_MARGIN_NUM),
            int(zz.renv.DEFAULT_MARGIN_DEN),
        )
    ) > int(WIN_BUDGET)


def test_windows_witness_bounded_fresh_keeps_historical_credit(monkeypatch):
    """A FRESH bounded run never uses the staged dense credit (non-regression)."""
    fresh = _win_decide(monkeypatch, staged=None, storage_profile="bounded")
    assert fresh.facts["prefetch_staging_class"] != zz._R55_STAGED_CLASS
    assert fresh.facts["prefetch_staged_slot_cap"] is None


def test_fresh_gauge_residency_raises_postgauge_stack_peak(monkeypatch):
    """F1 sensitivity: a larger retained gauge must raise the post-gauge peak.

    The gauge result residency is a CONCURRENT stack owner (never folded into
    the sequential gauge compute phase via ``max``), so increasing it moves the
    chosen stack host peak byte-for-byte while the gauge COMPUTE phase stays
    fixed.
    """
    small = _win_decide(monkeypatch, staged=True)
    small_host = int(small.plan_set.chosen.host_peak_bytes)
    small_phase = int(small.facts["gauge_phase_bytes"])
    small_resident = int(small.facts["gauge_resident_bytes"])
    assert small_resident > 0

    real = zz._r55_fresh_gauge_resident_bytes
    monkeypatch.setattr(
        zz, "_r55_fresh_gauge_resident_bytes",
        lambda **kw: small_resident + 1000000,
    )
    try:
        big = _win_decide(monkeypatch, staged=True)
    finally:
        monkeypatch.setattr(zz, "_r55_fresh_gauge_resident_bytes", real)

    # +1 MiB of retained gauge moves the stack peak by exactly +1 MiB, and the
    # gauge COMPUTE phase is unchanged (the residency is not a gauge-phase term).
    assert int(big.plan_set.chosen.host_peak_bytes) == small_host + 1000000
    assert int(big.facts["gauge_phase_bytes"]) == small_phase
    assert int(big.facts["gauge_resident_bytes"]) == small_resident + 1000000


# ---------------------------------------------------------------------------
# REAL tiny fresh PRODUCT run (no gauge restore/import) — fake-GPU seam
# ---------------------------------------------------------------------------


def _fake_gpu_available(monkeypatch, *, free_vram=2 * GIB, total_vram=4 * GIB):
    probe = {
        "available": True,
        "device": "Fake fresh-overlap GPU",
        "cupy_version": "14.1.1",
        "vram_total_bytes": int(total_vram),
        "vram_free_bytes": int(free_vram),
        "reason": None,
    }
    monkeypatch.setattr(zz.zgpu, "probe_gpu_backend", lambda: dict(probe))
    monkeypatch.setattr(
        zz.zgr,
        "probe_gpu_readiness_safe",
        lambda **kw: _readiness(),
    )
    monkeypatch.setattr(
        zz.zgr, "read_vram_free_bytes", lambda device_index=0: int(free_vram)
    )
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: 12 * GIB)
    return probe


def _readiness():
    return zgr.GpuReadiness(
        status=zgr.STATUS_USABLE,
        reason_code=zgr.REASON_GPU_OK,
        available=True,
        dependency_declared=True,
        dependency_importable=True,
        cupy_version="14.1.1",
        device_count=1,
        device_index=0,
        device_name="Fake fresh-overlap GPU",
        vram_total_bytes=4 * GIB,
        vram_free_bytes=2 * GIB,
    )


def _install_fake_gpu_consume(monkeypatch):
    real_consume = zz._consume_stack_cell

    def fake_gpu_consume(prepared):
        if isinstance(prepared, dict) and "empty_result" in prepared:
            return real_consume(prepared)
        cfg = zz._STACK_CONFIG
        zz._STACK_CONFIG = dataclasses.replace(cfg, backend="cpu")
        try:
            result = real_consume(prepared)
        finally:
            zz._STACK_CONFIG = cfg
        result["backend_used"] = "gpu"
        result["record"]["backend_used"] = "gpu"
        return result

    monkeypatch.setattr(zz, "_consume_stack_cell", fake_gpu_consume)


def _run(inp, out):
    zz.run_zegrid_mode(
        str(inp), str(out), zegrid_halo_px=32,
        zegrid_scheduler_mode="active", use_gpu=True,
    )


def _manifest(out: Path) -> dict:
    return json.loads((out / "zegrid_manifest.json").read_text())


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def fresh_input(tmp_path_factory):
    root = tmp_path_factory.mktemp("fresh_dense_routine")
    corpus = root / "corpus"
    proc = subprocess.run(
        [sys.executable, str(TOOL), str(corpus)],
        capture_output=True, text=True, timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    inp = root / "input"
    inp.mkdir()
    for path in sorted(corpus.glob("*.fits")):
        (inp / path.name).write_bytes(path.read_bytes())
    return inp


def test_fresh_product_run_overlaps_and_matches_serial_control(
    fresh_input, tmp_path, monkeypatch
):
    """Acceptance #4: real fresh orchestration, observed overlap, science parity.

    The same fresh product is run twice: once with the admitted staged depth
    (>= 1) and once with a FORCED serial depth (prefetch 0). The science FITS
    are byte-identical; the overlap witness proves producer-next overlaps
    consumer-current ONLY on the staged run. No gauge restore/import is used.
    """
    _fake_gpu_available(monkeypatch)
    _install_fake_gpu_consume(monkeypatch)

    out_overlap = tmp_path / "overlap"
    _run(fresh_input, out_overlap)
    manifest = _manifest(out_overlap)
    block = manifest["r55_scheduler"]
    run_block = block["run"]
    credit = run_block["policy"]["credit_model"]

    # Fresh dense now opts into the staged credit (no restored/imported gauge).
    assert credit["schema"] == zz._R55_DENSE_STAGED_CREDIT_SCHEMA
    assert credit["staging_class"] == zz._R55_STAGED_CLASS
    assert int(block["mapping"]["prefetch_units"]) >= 1
    gauge_phase = (block.get("worker_adaptation") or {}).get("gauge_phase") or {}
    assert gauge_phase.get("restored") is False
    assert gauge_phase.get("basis") == "compute"

    # Observed producer-next/consumer-current overlap is PROVED.
    overlap = run_block["overlap"]
    assert overlap["clock"] == "time.monotonic"
    assert overlap["overlap_proved"] is True
    assert float(overlap["intersection_s"]) > 0.0
    assert int(overlap["overlap_units"]) >= 1
    assert float(overlap["producer_work_s"]) > 0.0
    assert float(overlap["consumer_work_s"]) > 0.0

    # FORCED serial control: the REAL admission is forced down to p=0.
    real_admit = zz._r55_active_gpu_admit

    def forced_serial(*, initial_bundle, decision, **kwargs):
        mapping0 = dict(decision.mapping)
        mapping0["prefetch_units"] = 0
        mapping0["queue_max"] = 1
        bundle0 = zz._r55_active_gpu_apply(
            initial_bundle, mapping=mapping0, decision=decision,
            stage="preflight",
        )
        raw = (int(bundle0.envelope.aggregate_bytes) * 100 + 78) // 79
        return real_admit(
            initial_bundle=initial_bundle, decision=decision,
            available_fn=lambda: raw, **kwargs,
        )

    monkeypatch.setattr(zz, "_r55_active_gpu_admit", forced_serial)
    out_serial = tmp_path / "serial"
    _run(fresh_input, out_serial)
    serial_manifest = _manifest(out_serial)
    serial_block = serial_manifest["r55_scheduler"]
    assert int(serial_block["mapping"]["prefetch_units"]) == 0
    # The serial control is ACTUALLY serial (Option A cap 1): ZERO observed
    # producer/consumer intersection, not merely a p=0 mapping.
    serial_overlap = serial_block["run"]["overlap"]
    assert serial_overlap["overlap_proved"] is False
    assert float(serial_overlap["intersection_s"]) == 0.0

    # Byte-identical science/coverage outputs under the two schedules.
    for name in FITS_NAMES:
        assert _digest(out_overlap / name) == _digest(out_serial / name), name


# ---------------------------------------------------------------------------
# ZM-FRESH-DENSE-OVERLAP (Option A count guard): the historical BoundedPipeline
# (``inflight_guard=None``) prepares queue_max + 1 ahead because ``produce``
# runs BEFORE ``_put`` blocks; the staged dense caller now enables an in-flight
# guard (cap = prefetch + 1) so p=0 is truly serial and p=1 is truly
# one-cell-ahead. The legacy off behaviour is witnessed separately.
# ---------------------------------------------------------------------------


def test_legacy_unguarded_p1_prepares_three_cells_ahead():
    """LEGACY witness (guard OFF): p=1 prepares THREE cells ahead."""
    prepared: list[str] = []
    consumed: list[str] = []
    released: list[str] = []
    hold_consumer = threading.Event()
    c3_prepared = threading.Event()

    def produce(task):
        prepared.append(task)
        if task == "c3":
            c3_prepared.set()
        return task

    def consume(payload):
        consumed.append(payload)
        if payload == "c0":
            assert hold_consumer.wait(timeout=10.0), "test harness deadlock"
        return payload

    def release(payload):
        released.append(payload)

    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1", "c2", "c3", "c4", "c5"],
        produce=produce,
        consume=consume,
        release=release,
        prefetch_units=1,
        host_budget_bytes=100000,
        device_budget_bytes=100000,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    result: list = []
    runner = threading.Thread(target=lambda: result.append(pipe.run()))
    runner.start()
    try:
        # The producer has prepared c3 while the consumer is STILL blocked on
        # c0: c1/c2 are queued (queue_max == 2) and c3 is held by the producer
        # outside the queue. That is THREE cells fully prepared ahead.
        assert c3_prepared.wait(timeout=10.0), "producer never reached c3"
        assert prepared[:4] == ["c0", "c1", "c2", "c3"]
        assert consumed == ["c0"]
        # Deterministic count: 1 consuming + 2 queued + 1 producer-held = 3 ahead.
        assert len(prepared) - len(consumed) == 3
    finally:
        hold_consumer.set()
        runner.join(timeout=10.0)
    assert not runner.is_alive()
    assert result == [["c0", "c1", "c2", "c3", "c4", "c5"]]
    assert released == ["c0", "c1", "c2", "c3", "c4", "c5"]
    assert pipe.telemetry()["ledger"]["balanced"] is True


def test_staged_p1_inflight_guard_allows_one_cell_ahead():
    """Option A: p=1 with ``inflight_guard=2`` prepares exactly ONE ahead."""
    prepared: list[str] = []
    consumed: list[str] = []
    hold = threading.Event()
    consumer_started = threading.Event()
    c1_done = threading.Event()

    def produce(task):
        # Slow produce so the c1 producer interval genuinely overlaps the
        # consumer's c0 interval (a real overlap witness, not a zero-length
        # microsecond window).
        time.sleep(0.1)
        prepared.append(task)
        if task == "c1":
            c1_done.set()
        return task

    def consume(payload):
        consumed.append(payload)
        if payload == "c0":
            consumer_started.set()
            assert hold.wait(timeout=10.0), "test harness deadlock"
        return payload

    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1", "c2", "c3"],
        produce=produce,
        consume=consume,
        release=lambda p: None,
        prefetch_units=1,
        inflight_guard=2,
        host_budget_bytes=100000,
        device_budget_bytes=100000,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    runner = threading.Thread(target=pipe.run)
    runner.start()
    try:
        # c1 prepared and the consumer is ON c0; the producer is then blocked
        # acquiring the 3rd slot, so c2 is never prepared.
        assert c1_done.wait(timeout=10.0), "producer never reached c1"
        assert consumer_started.wait(timeout=10.0), "consumer never started"
        assert prepared == ["c0", "c1"]
        assert consumed == ["c0"]
        assert len(prepared) - len(consumed) == 1  # exactly ONE cell ahead
    finally:
        hold.set()
        runner.join(timeout=10.0)
    assert not runner.is_alive()
    assert prepared == ["c0", "c1", "c2", "c3"]
    assert pipe.telemetry()["ledger"]["balanced"] is True
    # p=1 still permits REAL producer/consumer overlap (one ahead).
    overlap = pipe.telemetry().get("observed_overlap") or {}
    assert overlap.get("overlap_proved") is True
    assert float(overlap.get("intersection_s", 0.0)) > 0.0


def test_staged_p0_inflight_guard_is_truly_serial():
    """Option A: p=0 with ``inflight_guard=1`` never prepares the next cell."""
    prepared: list[str] = []
    consumed: list[str] = []
    hold = threading.Event()
    consumer_started = threading.Event()

    def produce(task):
        prepared.append(task)
        return task

    def consume(payload):
        consumed.append(payload)
        if payload == "c0":
            consumer_started.set()
            assert hold.wait(timeout=10.0), "test harness deadlock"
        return payload

    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1", "c2", "c3"],
        produce=produce,
        consume=consume,
        release=lambda p: None,
        prefetch_units=0,
        inflight_guard=1,
        host_budget_bytes=100000,
        device_budget_bytes=100000,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    runner = threading.Thread(target=pipe.run)
    runner.start()
    try:
        assert consumer_started.wait(timeout=10.0), "consumer never started"
        # The producer must NOT have prepared c1 while c0 is held (truly
        # serial); a short window proves the block is BEFORE produce.
        time.sleep(0.3)
        assert prepared == ["c0"]
        assert consumed == ["c0"]
    finally:
        hold.set()
        runner.join(timeout=10.0)
    assert not runner.is_alive()
    assert prepared == ["c0", "c1", "c2", "c3"]
    overlap = pipe.telemetry().get("observed_overlap") or {}
    assert overlap.get("overlap_proved") is False
    assert overlap.get("intersection_s", 0.0) == 0.0


def test_staged_inflight_guard_slots_balanced_after_run():
    """Option A: every acquired in-flight slot is released exactly once."""
    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1", "c2", "c3"],
        produce=lambda t: t,
        consume=lambda p: p,
        release=lambda p: None,
        prefetch_units=1,
        inflight_guard=2,
        host_budget_bytes=100000,
        device_budget_bytes=100000,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    assert pipe.run() == ["c0", "c1", "c2", "c3"]
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["units_produced"] == tel["units_released"] == 4
    # The in-flight semaphore is back to its full count (no leak).
    assert pipe._slots is not None
    assert pipe._slots._value == 2  # noqa: SLF001 - deterministic balance proof


def test_staged_inflight_guard_cancel_while_waiting():
    """Option A: a producer BLOCKED on the count slot is released by cancel."""
    prepared: list[str] = []
    hold = threading.Event()
    consumer_started = threading.Event()

    def produce(task):
        prepared.append(task)
        return task

    def consume(payload):
        if payload == "c0":
            consumer_started.set()
            assert hold.wait(timeout=10.0), "test harness deadlock"
        return payload

    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1", "c2"],
        produce=produce,
        consume=consume,
        release=lambda p: None,
        prefetch_units=0,
        inflight_guard=1,
        host_budget_bytes=100000,
        device_budget_bytes=100000,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    outcome: list = []

    def _run_pipe():
        try:
            outcome.append(pipe.run())
        except zpar.PipelineCancelled:
            outcome.append("cancelled")

    runner = threading.Thread(target=_run_pipe)
    runner.start()
    try:
        assert consumer_started.wait(timeout=10.0), "consumer never started"
        time.sleep(0.2)  # producer is now blocked acquiring the c1 slot
        pipe.cancel("test_cancel")
    finally:
        hold.set()
        runner.join(timeout=10.0)
    assert not runner.is_alive()
    assert outcome == ["cancelled"]
    # The producer never prepared c1: it was blocked before produce and the
    # cancellation woke the wait (no orphaned prepare).
    assert prepared == ["c0"]
    assert pipe.telemetry()["ledger"]["balanced"] is True


def test_staged_inflight_guard_stop_admission_while_waiting():
    """Option A: stop_admission() keeps a producer from over-running the cap."""
    prepared: list[str] = []
    hold = threading.Event()
    consumer_started = threading.Event()

    def produce(task):
        prepared.append(task)
        return task

    def consume(payload):
        if payload == "c0":
            consumer_started.set()
            assert hold.wait(timeout=10.0), "test harness deadlock"
        return payload

    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1", "c2"],
        produce=produce,
        consume=consume,
        release=lambda p: None,
        prefetch_units=0,
        inflight_guard=1,
        host_budget_bytes=100000,
        device_budget_bytes=100000,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 8,
        host_reserve_bytes=lambda t: 100,
        consume_reserve_bytes=lambda p: 1000,
    )
    outcome: list = []

    def _run_pipe():
        try:
            outcome.append(pipe.run())
        except BaseException as exc:  # stop_admission ends the producer early
            outcome.append(type(exc).__name__)

    runner = threading.Thread(target=_run_pipe)
    runner.start()
    try:
        assert consumer_started.wait(timeout=10.0), "consumer never started"
        time.sleep(0.2)  # producer is blocked acquiring the c1 slot
        pipe.stop_admission("resource_pressure")
        hold.set()
        runner.join(timeout=10.0)
    finally:
        hold.set()
        runner.join(timeout=10.0)
    assert not runner.is_alive()
    # c1 was never admitted (blocked on the slot, then admission closed).
    assert prepared == ["c0"]
    assert pipe.telemetry()["ledger"]["balanced"] is True


def test_staged_inflight_guard_consumer_refusal_releases_slot():
    """Option A: a consumer-credit refusal releases the slot exactly once."""
    pipe = zpar.BoundedPipeline(
        tasks=[0],
        produce=lambda t: {"v": t},
        consume=lambda p: p["v"],
        release=lambda p: None,
        prefetch_units=0,
        inflight_guard=1,
        host_budget_bytes=100,
        device_budget_bytes=100,
        host_bytes=lambda p: 10,
        device_bytes=lambda p: 0,
        host_reserve_bytes=lambda t: 10,
        consume_reserve_bytes=lambda p: 95,
    )
    with pytest.raises(zpar.PipelineCreditRefused):
        pipe.run()
    tel = pipe.telemetry()
    assert tel["ledger"]["balanced"] is True
    assert tel["units_released"] == tel["units_produced"] == 1
    assert pipe._slots is not None and pipe._slots._value == 1  # noqa: SLF001


def test_staged_p1_queue_max_is_two_not_one():
    """The ladder caps the mapping at p=1, but ``queue_max`` is p+1 == 2."""
    pipe = zpar.BoundedPipeline(
        tasks=["c0", "c1"],
        produce=lambda t: t,
        consume=lambda p: p,
        release=lambda p: None,
        prefetch_units=1,
        host_budget_bytes=100,
        device_budget_bytes=100,
    )
    assert pipe.queue_max == 2
    assert int(pipe.telemetry()["queue_max"]) == 2
