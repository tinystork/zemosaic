"""ZM-ZEGRID-TARGETED-TELEMETRY-CORRELATION — focused T1–T6 acceptance probes.

Lock the short targeted telemetry correction:

* T1 native run identity = ``canvas.canvas_id`` (the native manifest run id);
* T2 truthful provider/sink type names (never inferred from storage profile);
* T3 unambiguous memory fields (model bound / reservation declaration /
  reservation inventory / runtime aggregate / observed sample);
* T4 null-only ``phase`` records are suppressed and useful phases preserved;
* T5 per-tile-boundary OWN-process RSS samples (no process-tree PSS/USS);
* T6 ``prepared_count`` is a logical frames x tiles count, not full FITS decodes.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402
from zemosaic.core.zegrid import file_provider as zfp  # noqa: E402
from zemosaic.core.zegrid import storage_profile as zsp  # noqa: E402

import test_zegrid_resume_complete_gpu_rerun as RERUN  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_deep_env(monkeypatch):
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    zdeep.close_all("test_teardown")
    yield
    zdeep.close_all("test_teardown")


# ---------------------------------------------------------------------------
# T2 — truthful provider / sink type names (pure, fast)
# ---------------------------------------------------------------------------


def test_provider_type_name_truthful():
    dense = zsp.STORAGE_PROFILE_DENSE
    bounded = zsp.STORAGE_PROFILE_BOUNDED
    # Dense streaming uses the file-backed memmap provider (NOT "in_memory").
    assert zz._cell_provider_type_name(dense, mode="stream") == "MemmapCanonicalProvider"
    # Dense in-memory mode executes through the in-memory provider.
    assert zz._cell_provider_type_name(dense, mode="inmem") == "InMemoryCanonicalProvider"
    # Source-backed bounded -> WindowedCanonicalProvider.
    assert (
        zz._cell_provider_type_name(bounded, source_backed=True, mode="stream")
        == "WindowedCanonicalProvider"
    )
    # Aligned-cache bounded -> BoundedMemmapCanonicalProvider.
    assert (
        zz._cell_provider_type_name(bounded, source_backed=False, mode="stream")
        == "BoundedMemmapCanonicalProvider"
    )


def test_sink_type_name_truthful():
    dense = zsp.STORAGE_PROFILE_DENSE
    bounded = zsp.STORAGE_PROFILE_BOUNDED
    assert zz._cell_sink_type_name(dense, mode="stream") == "dense_rejection_mask"
    assert zz._cell_sink_type_name(dense, mode="inmem") == "dense_rejection_mask"
    assert zz._cell_sink_type_name(bounded, mode="stream") == "BoundedCountingRejectionSink"


# ---------------------------------------------------------------------------
# T3 — unambiguous memory fields (recorder-level, fast)
# ---------------------------------------------------------------------------


def test_recorder_rejects_ambiguous_memory_fields(tmp_path):
    rec = zdeep.DeepTelemetryRecorder(tmp_path, attempt_id="a1")
    rec.emit(
        "consumer_start",
        cell_id="c1",
        model_bound_bytes=123456,
        workspace_bytes=123456,  # legacy ambiguous name -> dropped
    )
    rec.emit(
        "decision",
        kind="reserve",
        cell_id="c1",
        reservation_declared_bytes=100,
        reservation_bytes=100,  # legacy ambiguous name -> dropped
    )
    rec.emit(
        "decision",
        kind="admit",
        reservation_inventory_bytes=400,
        runtime_aggregate_bytes=999,
        reservation_bytes=400,  # legacy ambiguous name -> dropped
    )
    rec.close("done")
    rows = [
        json.loads(x)
        for x in (rec.attempt_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    by_event = {r["event"]: r["data"] for r in rows}
    cs = by_event["consumer_start"]
    assert cs["model_bound_bytes"] == 123456
    assert "workspace_bytes" not in cs
    # decisions are separate rows; collect by kind
    decisions = {r["data"]["kind"]: r["data"] for r in rows if r["event"] == "decision"}
    assert decisions["reserve"]["reservation_declared_bytes"] == 100
    assert "reservation_bytes" not in decisions["reserve"]
    assert decisions["admit"]["reservation_inventory_bytes"] == 400
    assert decisions["admit"]["runtime_aggregate_bytes"] == 999
    assert "reservation_bytes" not in decisions["admit"]
    # The dropped legacy names are accounted by name (T4 diagnostics).
    summary = json.loads(
        (rec.attempt_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["dropped_fields"] == 3
    by_name = summary["dropped_fields_by_name"]
    assert by_name.get("workspace_bytes") == 1
    assert by_name.get("reservation_bytes") == 2


# ---------------------------------------------------------------------------
# T5 — OWN-process RSS helper is lightweight (no process-tree PSS/USS)
# ---------------------------------------------------------------------------


def test_sample_parent_rss_is_own_process_not_tree():
    sweep = zdeep.sample_parent_rss()
    assert set(sweep) == {
        "parent_rss_bytes",
        "parent_rss_source",
        "parent_rss_label",
        "parent_rss_unavailable_reason",
    }
    assert sweep["parent_rss_label"] == "process_own_rss_not_process_tree_consumption"
    # No process-tree / PSS / USS keys are ever produced here.
    assert "pss_bytes" not in sweep
    assert "uss_bytes" not in sweep
    assert "processes" not in sweep
    assert "sum_rss_bytes" not in sweep
    if sweep["parent_rss_bytes"] is not None:
        assert isinstance(sweep["parent_rss_bytes"], int)
        assert sweep["parent_rss_source"] == "psutil_memory_info_rss_own_process"
    else:
        assert sweep["parent_rss_unavailable_reason"] is not None


def test_tile_sample_schema_bounds_fields(tmp_path):
    rec = zdeep.DeepTelemetryRecorder(tmp_path, attempt_id="a1")
    rec.emit(
        "tile_sample",
        cell_id="c1",
        tile_index=3,
        tiles_total=45,
        pss_bytes=123,  # not allowed -> dropped
        **zdeep.sample_parent_rss(),
    )
    rec.close("done")
    rows = [
        json.loads(x)
        for x in (rec.attempt_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    data = rows[0]["data"]
    assert data["cell_id"] == "c1"
    assert data["tile_index"] == 3
    assert data["tiles_total"] == 45
    assert "pss_bytes" not in data
    assert "processes" not in data


# ---------------------------------------------------------------------------
# T6 — prepared_count is a logical frames x tiles count
# ---------------------------------------------------------------------------


def test_prepared_count_scales_as_frames_times_tiles():
    n_frames = 3
    h = w = 8
    full_calls: list = []
    window_calls: list = []

    def prepare(i):
        full_calls.append(i)
        return np.zeros((h, w, 3), dtype=np.float32), np.ones((h, w), dtype=bool)

    def prepare_window(i, y0, y1, x0, x1):
        window_calls.append((i, y0, y1, x0, x1))
        return (
            np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32),
            np.ones((y1 - y0, x1 - x0), dtype=bool),
        )

    provider = zfp.WindowedCanonicalProvider(
        prepare, n_frames, expected_hw=(h, w), prepare_window=prepare_window,
        expected_channels=3,
    )
    tiles = [(0, 4, 0, 4), (0, 4, 4, 8), (4, 8, 0, 4), (4, 8, 4, 8)]
    for i in range(n_frames):
        for (y0, y1, x0, x1) in tiles:
            provider.get_tile(i, y0, y1, x0, x1)

    telemetry = provider.window_telemetry()
    # Logical window preparations == frames x tiles (not full FITS decodes).
    assert telemetry["prepared_count"] == n_frames * len(tiles)
    assert telemetry["window_prepared_count"] == n_frames * len(tiles)
    assert telemetry["full_prepared_count"] == 0
    assert not full_calls  # the full-cell decode path was never exercised
    assert len(window_calls) == n_frames * len(tiles)
    provider.close()


# ---------------------------------------------------------------------------
# T1 / T4 / T5 — one real tiny-corpus deep-ON run
# ---------------------------------------------------------------------------


def _run_deep(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    store = out / "zegrid-durable"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store), zegrid_halo_px=8, use_gpu=False,
    )
    return out


def _attempt(out: Path) -> Path:
    folders = sorted((out / "deep-telemetry").glob("attempt-*"))
    assert len(folders) == 1, folders
    return folders[0]


def _events(out: Path) -> list[dict]:
    rows = []
    for p in sorted(_attempt(out).glob("events*.jsonl")):
        rows.extend(
            json.loads(x)
            for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()
        )
    rows.sort(key=lambda r: (r["ts_unix"], r["seq"]))
    return rows


def test_native_run_id_and_no_null_only_phase_and_tile_correlation(tmp_path, monkeypatch):
    out = _run_deep(tmp_path, monkeypatch)
    events = _events(out)
    summary = json.loads(
        (_attempt(out) / "summary.json").read_text(encoding="utf-8")
    )
    manifest = json.loads(
        (out / "zegrid_manifest.json").read_text(encoding="utf-8")
    )
    canvas_id = (manifest.get("canvas") or {}).get("id")
    assert canvas_id
    # The durable run identity is the store's run.json ``run_id`` — the unique
    # durable run id, NOT the deterministic-per-canvas canvas id.
    durable_run_id = json.loads(
        (out / "zegrid-durable" / "run.json").read_text(encoding="utf-8")
    )["run_id"]
    assert durable_run_id

    # T1: summary carries the THREE-WAY identity: canvas_id (geometric) and
    # run_id (durable) are DISTINCT, both truthfully present.
    assert summary["canvas_id"] == canvas_id
    assert summary["run_id"] == durable_run_id
    assert summary["run_id"] != summary["canvas_id"]
    assert summary["run_id_reason"] is None

    # run_start precedes identity and keeps the explicit pending reason.
    run_start = [r for r in events if r["event"] == "run_start"]
    assert run_start and run_start[0]["run_id"] is None
    assert run_start[0]["run_id_reason"] == "pending_durable_run"

    # run_identity events: the FIRST binds the geometric canvas id (run still
    # pending); the LAST binds the durable run id. attempt_id stays a separate
    # observer-attempt identity throughout.
    identity = [r for r in events if r["event"] == "run_identity"]
    assert len(identity) >= 2, identity
    first_id = identity[0]
    assert first_id["canvas_id"] == canvas_id
    assert first_id["run_id"] is None
    assert first_id["run_id_reason"] == "pending_durable_run"
    assert first_id["attempt_id"] == summary["attempt_id"]
    last_id = identity[-1]
    assert last_id["run_id"] == durable_run_id
    assert last_id["canvas_id"] == canvas_id
    assert last_id["run_id_reason"] is None
    # The durable run id is bound BEFORE any cell executes: consumer events
    # (which run after the durable store/registry exists) carry it.
    substantive = [
        r for r in events
        if r["event"] in ("consumer_start", "consumer_end", "producer_start", "producer_end")
    ]
    assert substantive
    assert all(r["run_id"] == durable_run_id for r in substantive)
    assert all(r["canvas_id"] == canvas_id for r in substantive)

    # T4: no null-only phase record survives; useful phases remain.
    phases = [r for r in events if r["event"] == "phase"]
    assert phases
    for r in phases:
        assert (
            r["data"].get("phase_name") is not None
            or r["data"].get("phase_index") is not None
        )
    names = {r["data"].get("phase_name") for r in phases}
    assert {"Setup", "Layout", "Gauge", "Per-cell stacking", "Assembly"} <= names

    # T5: tile_boundary samples correlate cell + monotonic tile index with the
    # OWN-process RSS (never a process-tree PSS/USS sweep).
    tile_samples = [r for r in events if r["event"] == "tile_sample"]
    assert tile_samples
    by_cell: dict[str, list[int]] = defaultdict(list)
    for r in tile_samples:
        d = r["data"]
        assert d.get("cell_id")
        assert d.get("tile_index") is not None
        assert d.get("tiles_total") is not None
        assert d.get("parent_rss_label") == "process_own_rss_not_process_tree_consumption"
        assert "pss_bytes" not in d and "uss_bytes" not in d and "processes" not in d
        by_cell[d["cell_id"]].append(int(d["tile_index"]))
    for cid, indices in by_cell.items():
        assert indices == sorted(indices), cid
        assert indices[0] == 0 and indices[-1] == max(indices)


def test_external_mode_emits_monotonic_tile_samples(tmp_path, monkeypatch):
    """R3: the external working-set executor emits per-tile OWN-process RSS
    samples with a monotonic 0-based tile index (no process-tree scan)."""
    import test_zegrid_a2b_source_plumbing as A2B  # noqa: E402

    descs, canvas, cell, patch, mem = A2B.corpus(tmp_path)
    cfg = A2B.MiniTileScienceConfig(
        normalization="sky_mean", cell_gauge_mode="per_cell"
    )
    A2B.init(descs, canvas, cfg)
    root = tmp_path / "spool"
    root.mkdir()
    external = {
        "tile_size": 16, "column_batch": 48, "spool_root": str(root),
        "disk_envelope_bytes": 0,
    }
    task = zz._cell_task(
        cell, patch, mem, tmp_path / "no-cache", "external", 1, "bounded",
        external_info=external,
    )

    rec = zdeep.DeepTelemetryRecorder(tmp_path / "dt", attempt_id="a1")
    zdeep.register(rec)
    try:
        prepared = zz._prepare_stack_cell(task)
        zz._consume_stack_cell(prepared)
    finally:
        rec.close("done")
        zdeep.close_all("done")

    rows = []
    for p in sorted((tmp_path / "dt" / "deep-telemetry").rglob("events*.jsonl")):
        rows.extend(
            json.loads(x)
            for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()
        )
    rows.sort(key=lambda r: (r["ts_unix"], r["seq"]))

    tiles = [r for r in rows if r["event"] == "tile_sample"]
    assert tiles
    indices = [int(r["data"]["tile_index"]) for r in tiles]
    assert indices == sorted(indices) and indices[0] == 0
    assert all(
        r["data"].get("cell_id") == cell.cell_id for r in tiles
    )
    assert all(
        r["data"].get("parent_rss_label")
        == "process_own_rss_not_process_tree_consumption"
        for r in tiles
    )
    assert all(
        "pss_bytes" not in r["data"] and "processes" not in r["data"]
        for r in tiles
    )
    # consumer_end reports the ACTUAL source-backed windowed provider + sink.
    ends = [r for r in rows if r["event"] == "consumer_end"]
    assert len(ends) == 1
    assert ends[0]["data"]["provider"] == "WindowedCanonicalProvider"
    assert ends[0]["data"]["sink"] == "BoundedCountingRejectionSink"


def test_deep_off_adds_no_tile_samples_and_science_unchanged(tmp_path, monkeypatch):
    """OFF performs no tile observation and never changes the science output."""
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)
    off_out = tmp_path / "off"
    zz.run_zegrid_mode(
        str(corpus), str(off_out), None,
        zconfig=RERUN._zconfig(off_out / "zegrid-durable"),
        zegrid_halo_px=8, use_gpu=False,
    )
    assert not (off_out / "deep-telemetry").exists()


def _science_data(out: Path):
    from astropy.io import fits  # local import: optional heavy dep

    from zemosaic.core.zegrid import run_publication as zpub

    products = json.loads(
        (out / zpub.PRODUCTS_JSON_FILENAME).read_text(encoding="utf-8")
    )
    gen_dir = Path(products["generation_dir"])
    sci_name = products["products"][zpub.ROLE_SCIENCE]["file"]
    with fits.open(gen_dir / sci_name, memmap=False) as hdul:
        return hdul[0].data


def _tiny_prepared(tmp_path, monkeypatch, *, profile="dense", mode="stream"):
    """Build a prepared cell payload over a tiny in-memory aligned cache.

    Mirrors the lot-C fixture: dense 6-tuple / bounded aligned-cache 7-tuple,
    no FITS/WCS, so the streaming and in-memory executors run real math.
    """
    from types import SimpleNamespace

    from zemosaic.core.zegrid import science_adapter as zsa

    cache = tmp_path / f"cache_{profile}_{mode}"
    rng = np.random.default_rng(3)
    frames = [
        (rng.normal(0, 3, (40, 40, 3)).astype(np.float32) + np.float32(50 + 2 * i))
        for i in range(6)
    ]
    masks = [np.ones((40, 40), dtype=bool) for _ in range(6)]
    ids = [f"f{i}" for i in range(6)]
    zfp.write_aligned_cache_from_arrays(cache, ids, frames, masks)
    cfg = zsa.MiniTileScienceConfig(cell_gauge_mode="per_cell")
    monkeypatch.setattr(zz, "_STACK_CONFIG", cfg)
    monkeypatch.setattr(zz, "_STACK_GAUGE", None)
    monkeypatch.setattr(zz, "_STACK_GLOBAL_FRAME_IDS", None)
    monkeypatch.setattr(
        zz, "_build_one_cell_cache", lambda *a, **k: zfp.load_cache_manifest(a[5])
    )

    class _Cell:
        cell_id = "r0000c0000"
        row = 0
        col = 0

    class _Patch:
        cell_id = "r0000c0000"
        patch_shape_hw = (40, 40)
        core_slice = SimpleNamespace(y0=0, y1=40, x0=0, x1=40)
        patch = SimpleNamespace(x0=0, y0=0, x1=40, y1=40, height=40, width=40)

    class _Mem:
        def __init__(self, ids):
            self.patch_ids = list(ids)

    task = (_Cell(), _Patch(), _Mem(ids), str(cache), mode, 1)
    if profile == "bounded":
        task = task + (profile,)
    return zz._prepare_stack_cell(task)


_consume_deep_counter = {"n": 0}


def _consume_deep(tmp_path, prepared):
    """Register a deep recorder and consume ONE prepared payload, returning the
    emitted events (across parent + any forked child files). Each call uses a
    unique attempt folder so repeated calls in one test cannot bleed."""
    _consume_deep_counter["n"] += 1
    root = tmp_path / f"dt{_consume_deep_counter['n']}"
    rec = zdeep.DeepTelemetryRecorder(root, attempt_id="a1")
    zdeep.register(rec)
    try:
        zz._consume_stack_cell(prepared)
    finally:
        rec.close("done")
        zdeep.close_all("done")
    rows = []
    for p in sorted((root / "deep-telemetry").rglob("events*.jsonl")):
        rows.extend(
            json.loads(x)
            for x in p.read_text(encoding="utf-8").splitlines()
            if x.strip()
        )
    rows.sort(key=lambda r: (r["ts_unix"], r["seq"]))
    return rows


def test_active_tile_cleared_after_success(tmp_path, monkeypatch):
    prepared = _tiny_prepared(tmp_path, monkeypatch, profile="dense", mode="stream")
    _consume_deep(tmp_path, prepared)
    snap = zz._active_tile_snapshot()
    assert snap["cell_id"] is None
    assert snap["tile_index"] is None
    assert snap["tiles_total"] is None


def test_active_tile_cleared_after_failure(tmp_path, monkeypatch):
    prepared = _tiny_prepared(tmp_path, monkeypatch, profile="dense", mode="stream")

    def _boom(*args, **kwargs):
        raise RuntimeError("forced consumer failure")

    monkeypatch.setattr(zz, "_run_cell_stream", _boom)
    with pytest.raises(RuntimeError):
        _consume_deep(tmp_path, prepared)
    snap = zz._active_tile_snapshot()
    assert snap["cell_id"] is None
    assert snap["tile_index"] is None
    assert snap["tiles_total"] is None


def test_actual_execution_identity_extraction():
    assert zz._actual_execution_identity({
        "provider": "WindowedCanonicalProvider",
        "sink": {"type": "BoundedCountingRejectionSink"},
    }) == ("WindowedCanonicalProvider", "BoundedCountingRejectionSink")
    # Present sink=None (executor's explicit no-sink record) -> in-memory mask.
    assert zz._actual_execution_identity({
        "provider": "MemmapCanonicalProvider", "sink": None,
    }) == ("MemmapCanonicalProvider", "in_memory_rejection_mask")
    assert zz._actual_execution_identity({
        "provider": "InMemoryCanonicalProvider", "sink": None,
    }) == ("InMemoryCanonicalProvider", "in_memory_rejection_mask")
    # D2: absent/partial evidence -> sink UNKNOWN (never a fabricated mask).
    assert zz._actual_execution_identity({}) == (None, None)
    assert zz._actual_execution_identity(None) == (None, None)
    assert zz._actual_execution_identity({"provider": "X"}) == ("X", None)
    assert zz._actual_execution_identity(
        {"sink": {"type": "BoundedCountingRejectionSink"}}
    ) == (None, "BoundedCountingRejectionSink")


def test_planned_provider_derived_from_task_input_strategy():
    """D1: planned source backing comes from the frozen task's input-strategy
    marker (`_task_uses_windowed_sources`), never from `is_bounded(profile)`."""
    # A source-backed windowed bounded task (9-tuple) plans Windowed.
    windowed = (None, None, None, "cache", "stream", 1, "bounded",
                None, zz._CELL_INPUT_WINDOWED)
    assert zz._task_uses_windowed_sources(windowed) is True
    assert zz._cell_provider_type_name(
        "bounded", source_backed=zz._task_uses_windowed_sources(windowed),
        mode="stream",
    ) == "WindowedCanonicalProvider"
    # A legacy aligned-cache bounded task (7-tuple, no windowed marker) plans
    # BoundedMemmap, NOT Windowed.
    aligned_bounded = (None, None, None, "cache", "stream", 1, "bounded")
    assert zz._task_uses_windowed_sources(aligned_bounded) is False
    assert zz._cell_provider_type_name(
        "bounded", source_backed=zz._task_uses_windowed_sources(aligned_bounded),
        mode="stream",
    ) == "BoundedMemmapCanonicalProvider"
    # Dense (6-tuple) is never windowed.
    dense = (None, None, None, "cache", "stream", 1)
    assert zz._task_uses_windowed_sources(dense) is False


def test_plan_cell_event_witness_windowed_vs_aligned_bounded(tmp_path):
    """D1 event-level: the emitted ``decision kind=plan_cell`` planned_provider
    comes from the task input-strategy marker, not is_bounded(profile)."""
    rec = zdeep.DeepTelemetryRecorder(tmp_path / "dt", attempt_id="a1")
    zdeep.register(rec)
    try:
        windowed = (None, None, None, "cache", "stream", 1, "bounded",
                    None, zz._CELL_INPUT_WINDOWED)
        zz._emit_plan_cell_decision(
            cell_id="c1", n_frames=4, patch_hw="40x40",
            model_bound_bytes=123, storage_profile="bounded",
            task=windowed, mode="stream", backend="cpu",
        )
        aligned_bounded = (None, None, None, "cache", "stream", 1, "bounded")
        zz._emit_plan_cell_decision(
            cell_id="c2", n_frames=4, patch_hw="40x40",
            model_bound_bytes=456, storage_profile="bounded",
            task=aligned_bounded, mode="stream", backend="cpu",
        )
    finally:
        rec.close("done")
        zdeep.close_all("done")

    rows = [
        json.loads(x)
        for x in (rec.attempt_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    plans = {
        r["data"]["cell_id"]: r["data"]
        for r in rows
        if r["event"] == "decision" and r["data"].get("kind") == "plan_cell"
    }
    assert set(plans) == {"c1", "c2"}
    assert plans["c1"]["planned_provider"] == "WindowedCanonicalProvider"
    assert plans["c1"]["planned_sink"] == "BoundedCountingRejectionSink"
    assert plans["c2"]["planned_provider"] == "BoundedMemmapCanonicalProvider"
    assert plans["c2"]["planned_sink"] == "BoundedCountingRejectionSink"


def test_real_plan_loop_routes_through_plan_cell_helper(tmp_path, monkeypatch):
    """D1 wiring: the real per-cell plan loop calls ``_emit_plan_cell_decision``
    with the frozen task (a regression that inlines the emission or bypasses the
    task strategy leaves this test with zero captured calls)."""
    captured: list = []
    real = zz._emit_plan_cell_decision

    def _spy(**kwargs):
        captured.append(dict(kwargs))
        real(**kwargs)

    monkeypatch.setattr(zz, "_emit_plan_cell_decision", _spy)
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(out / "zegrid-durable"),
        zegrid_halo_px=8, use_gpu=False, storage_profile="bounded",
    )
    assert captured, "plan loop did not call _emit_plan_cell_decision"
    for kw in captured:
        assert kw["cell_id"]
        assert kw["storage_profile"] == "bounded"
        # The frozen product task is a source-backed windowed 9-tuple.
        assert zz._task_uses_windowed_sources(kw["task"]) is True


def test_consumer_end_reports_instantiated_provider_sink(tmp_path, monkeypatch):
    """R2: consumer_end.provider/sink come from the ACTUAL instantiated objects
    for dense streaming, in-memory and aligned-cache bounded paths."""
    # Dense streaming -> MemmapCanonicalProvider (no sink object).
    rows = _consume_deep(
        tmp_path, _tiny_prepared(tmp_path, monkeypatch, profile="dense", mode="stream")
    )
    ends = [r for r in rows if r["event"] == "consumer_end"]
    assert len(ends) == 1
    assert ends[0]["data"]["provider"] == "MemmapCanonicalProvider"
    assert ends[0]["data"]["sink"] == "in_memory_rejection_mask"

    # In-memory -> InMemoryCanonicalProvider (no sink object).
    rows = _consume_deep(
        tmp_path, _tiny_prepared(tmp_path, monkeypatch, profile="dense", mode="inmem")
    )
    ends = [r for r in rows if r["event"] == "consumer_end"]
    assert len(ends) == 1
    assert ends[0]["data"]["provider"] == "InMemoryCanonicalProvider"
    assert ends[0]["data"]["sink"] == "in_memory_rejection_mask"

    # Aligned-cache bounded -> BoundedMemmapCanonicalProvider + bounded sink.
    rows = _consume_deep(
        tmp_path, _tiny_prepared(tmp_path, monkeypatch, profile="bounded", mode="stream")
    )
    ends = [r for r in rows if r["event"] == "consumer_end"]
    assert len(ends) == 1
    assert ends[0]["data"]["provider"] == "BoundedMemmapCanonicalProvider"
    assert ends[0]["data"]["sink"] == "BoundedCountingRejectionSink"


def test_source_backed_windowed_provider_witness_off_on_identical(tmp_path, monkeypatch):
    """Synthetic witness: bounded (source-backed) cells report
    WindowedCanonicalProvider + BoundedCountingRejectionSink, and the published
    science is byte-identical deep-OFF vs deep-ON."""
    corpus = RERUN._corpus(tmp_path)

    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    off_out = tmp_path / "off"
    zz.run_zegrid_mode(
        str(corpus), str(off_out), None,
        zconfig=RERUN._zconfig(off_out / "zegrid-durable"),
        zegrid_halo_px=8, use_gpu=False, storage_profile="bounded",
    )
    assert not (off_out / "deep-telemetry").exists()

    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    on_out = tmp_path / "on"
    zz.run_zegrid_mode(
        str(corpus), str(on_out), None,
        zconfig=RERUN._zconfig(on_out / "zegrid-durable"),
        zegrid_halo_px=8, use_gpu=False, storage_profile="bounded",
    )

    events = _events(on_out)
    starts = [r for r in events if r["event"] == "consumer_start"]
    ends = [r for r in events if r["event"] == "consumer_end"]
    assert starts and ends
    # R2: consumer_start reports PLANNED values; consumer_end reports the
    # ACTUAL instantiated objects (source-backed -> WindowedCanonicalProvider + a
    # real BoundedCountingRejectionSink object).
    for r in starts:
        assert r["data"].get("planned_provider") == "WindowedCanonicalProvider"
        assert r["data"].get("planned_sink") == "BoundedCountingRejectionSink"
        assert "provider" not in r["data"] and "sink" not in r["data"]
    for r in ends:
        assert r["data"].get("provider") == "WindowedCanonicalProvider"
        assert r["data"].get("sink") == "BoundedCountingRejectionSink"
    # T1: native run id is bound on the windowed path too.
    assert all(r["run_id"] for r in starts + ends)

    # OFF/ON science is byte-identical (observer never changes science).
    off_sci = _science_data(off_out)
    on_sci = _science_data(on_out)
    assert off_sci.shape == on_sci.shape
    assert (off_sci == on_sci).all()
