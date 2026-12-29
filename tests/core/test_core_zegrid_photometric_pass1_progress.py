"""ZM-550-M3d1 — Pass-1 D2 / D2 bis substep observability tests.

Deterministic, read-only observation contract:

* fake-clock throttling (first + final + ~interval, no flood);
* real A/B/C/D events and exact totals for both strategies;
* plan_sha256 identical with / without observer;
* a failing observer never changes the plan and never masks a computation error;
* small temporary FITS runtime writes gauge:pass1:* substeps to
  ``zegrid_run.log`` + the progress callback (and nothing on legacy/restoration).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid.photometric_graph_solver import (
    solve_global_graph_photometric_plan,
)
from zemosaic.core.zegrid.photometric_hybrid_solver import (
    solve_hybrid_two_pass_photometric_plan,
)
from zemosaic.core.zegrid.photometric_plan import plan_sha256
from zemosaic.core.zegrid.photometric_progress import Pass1Progress
from zemosaic.core.zegrid.photometric_provider import (
    SyntheticFrameProvider,
    solve_provider_photometric_plan,
)
from zemosaic.core.zegrid.photometric_synthetic_bench import (
    build_synthetic_rgb_mosaic_scene,
)


MIB = 2 ** 20
_AVAILABLE_BYTES = 4 * 2 ** 30
_STRATEGIES = ("global_graph", "hybrid_two_pass")


class _FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _solver(strategy):
    if strategy == "global_graph":
        return solve_global_graph_photometric_plan
    return solve_hybrid_two_pass_photometric_plan


def _by_stage(events):
    out: dict[str, list[tuple]] = {}
    for ev in events:
        out.setdefault(ev[1], []).append(ev)
    return out


# ---------------------------------------------------------------------------
# 1. Fake-clock throttling (first + final + ~interval, no flood, ETA warm-up)
# ---------------------------------------------------------------------------

def test_pass1_progress_fake_clock_throttling_and_eta_warmup():
    clock = _FakeClock()
    events: list[tuple] = []
    progress = Pass1Progress(
        lambda *args: events.append(args),
        clock=clock,
        interval_s=5.0,
    )
    progress.start("frames", total=10, detail="A frames")
    assert events[-1][0] == "start"
    assert events[-1][2] == 0 and events[-1][3] == 10

    # done=1 at t=1: first progress sample (no rate/ETA yet, warm-up).
    clock.t = 1.0
    progress.progress("frames", 1, total=10)
    assert events[-1][0] == "progress"
    assert "rate=" not in events[-1][4] and "eta=" not in events[-1][4]
    assert "elapsed=1.00s" in events[-1][4]

    # Suppressed inside the 5 s window.
    for done, t in ((2, 2.0), (3, 4.0)):
        clock.t = t
        progress.progress("frames", done, total=10)
    assert len([e for e in events if e[0] == "progress"]) == 1

    # t=6 (5 s after first) emits with rate/ETA after warm-up.
    clock.t = 6.0
    progress.progress("frames", 4, total=10)
    assert len([e for e in events if e[0] == "progress"]) == 2
    assert "rate=" in events[-1][4] and "eta=" in events[-1][4]

    # Final sample always emitted even inside the window.
    clock.t = 7.0
    progress.progress("frames", 10, total=10)
    progress.end("frames", done=10, total=10, detail="done")
    progress_events = [e for e in events if e[0] == "progress"]
    assert [e[2] for e in progress_events] == [1, 4, 10]
    assert events[-1][0] == "end" and events[-1][2] == 10
    assert "elapsed=" in events[-1][4]
    # No flood: 1 start + 3 progress + 1 end for 10 units.
    assert len(events) == 5


def test_pass1_progress_unknown_total_never_fabricates_total():
    clock = _FakeClock()
    events: list[tuple] = []
    progress = Pass1Progress(
        lambda *args: events.append(args), clock=clock, interval_s=5.0,
    )
    progress.start("rescue_scan", total=None, detail="B rescue")
    assert events[-1][3] is None
    clock.t = 1.0
    progress.progress("rescue_scan", 3, total=None)
    progress.progress("rescue_scan", 50, total=None, force=True)
    progress.end("rescue_scan", done=50, total=None, detail="done")
    assert all(e[3] is None for e in events)
    assert "rate=" not in events[-1][4]


def test_pass1_progress_zero_epoch_throttle_boundary_keeps_all_emitted():
    """Regression: t0=0.0 must not drop the 5s/300s intermediate samples."""
    clock = _FakeClock()  # t == 0.0 at start (falsy epoch boundary)
    events: list[tuple] = []
    progress = Pass1Progress(
        lambda *args: events.append(args),
        clock=clock,
        interval_s=5.0,
    )
    progress.start("frames", total=100, detail="A frames")

    # First sample at t=0 (emitted, warm-up: no rate/ETA yet).
    clock.t = 0.0
    progress.progress("frames", 1, total=100)
    assert "rate=" not in events[-1][4] and "eta=" not in events[-1][4]

    # Inside the 5 s interval: suppressed.
    clock.t = 4.0
    progress.progress("frames", 10, total=100)

    # t=5,300,600: all emitted, then the final sample.
    for t, done in ((5.0, 2), (300.0, 50), (600.0, 100)):
        clock.t = t
        progress.progress("frames", done, total=100)

    progress_events = [e for e in events if e[0] == "progress"]
    assert [e[2] for e in progress_events] == [1, 2, 50, 100]
    # Warm-up finished at the second emitted sample: real rate + local ETA.
    second = progress_events[1][4]
    assert "rate=" in second and "eta=" in second
    assert "rate=0.400/s" in second and "eta=245.0s" in second


# ---------------------------------------------------------------------------
# 2. Real A/B/C/D events, exact totals, SHA invariance, no flood (both)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_pass1_progress_events_totals_and_sha_invariance(strategy):
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    n_frames = len(scene.frames)
    solver = _solver(strategy)

    events: list[tuple] = []
    plan = solver(scene.frames, pass1_progress=lambda *a: events.append(a))
    plan_plain = solver(scene.frames)

    assert plan_sha256(plan) == plan_sha256(plan_plain)

    stages = _by_stage(events)
    assert "gauge:pass1:frames" in stages
    assert "gauge:pass1:pairs" in stages
    assert "gauge:pass1:components" in stages
    assert "gauge:pass1:weights" in stages
    assert "gauge:pass1:finalize" in stages

    # No invented 2N-1 total anywhere.
    assert all(e[3] != 2 * n_frames - 1 for e in events)

    # A: exact N frames processed (exclusions included).
    frames_events = stages["gauge:pass1:frames"]
    assert frames_events[0][0] == "start"
    assert frames_events[0][3] == n_frames
    assert frames_events[-1][0] == "end"
    assert frames_events[-1][2] == n_frames
    assert frames_events[-1][3] == n_frames

    # B: strategy-specific graph construction stages.
    if strategy == "global_graph":
        b_stages = (
            "gauge:pass1:graph_candidates",
            "gauge:pass1:graph_select",
            "gauge:pass1:graph_rescue",
        )
    else:
        b_stages = (
            "gauge:pass1:zones",
            "gauge:pass1:certify",
            "gauge:pass1:rescue_scan",
            "gauge:pass1:rescue_select",
        )
    for stage_id in b_stages:
        assert stage_id in stages, stage_id
        ev = stages[stage_id]
        assert ev[0][0] == "start" and ev[-1][0] == "end"
        if ev[0][3] is not None:
            assert ev[-1][2] == ev[0][3]

    # C: real pair count, rejected/kept, indices, rate/ETA after warm-up.
    pairs_events = stages["gauge:pass1:pairs"]
    assert pairs_events[0][0] == "start"
    pair_total = pairs_events[0][3]
    assert pair_total is not None and pair_total > 0
    assert "serial" in pairs_events[0][4]
    assert pairs_events[-1][0] == "end"
    assert pairs_events[-1][2] == pair_total
    pair_progress = [e for e in pairs_events if e[0] == "progress"]
    assert pair_progress
    assert "item=" in pair_progress[-1][4]
    assert "rejected=" in pair_progress[-1][4]
    assert "kept=" in pair_progress[-1][4]
    assert "elapsed=" in pair_progress[-1][4]
    # Single-throttled bursts only (no per-pair flood).
    if pair_total > 5:
        assert len(pair_progress) <= 3

    # D: component/weight/finalize exact counts + bounded summary.
    comp_events = stages["gauge:pass1:components"]
    n_components = len(plan.provenance["solver_diagnostics"]["components"])
    assert comp_events[0][3] == n_components
    assert comp_events[-1][2] == n_components
    weights_events = stages["gauge:pass1:weights"]
    assert weights_events[-1][2] == weights_events[0][3]
    finalize_events = stages["gauge:pass1:finalize"]
    assert finalize_events[0][3] == n_frames
    assert finalize_events[-1][2] == n_frames
    summary = finalize_events[0][4]
    assert "summary=" in summary
    assert "A[rd=" in summary and "C[rd=" in summary
    assert "pair_loop_s=" in summary and "pair_stats_s=" in summary
    assert len(summary) <= 320

    # No flood overall (each stage has start/end + a couple of samples).
    assert len(events) < 60


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_failing_observer_never_affects_plan_or_masks_errors(strategy):
    scene = build_synthetic_rgb_mosaic_scene(seed=20261228)
    solver = _solver(strategy)
    reference = plan_sha256(solver(scene.frames))

    def boom(*_args):
        raise RuntimeError("observer failure")

    with_boom = solver(scene.frames, pass1_progress=boom)
    assert plan_sha256(with_boom) == reference

    # A calculation error still propagates (observer never swallows it).
    class _BoomProvider:
        def __init__(self, provider):
            self._p = provider

        @property
        def frame_ids(self):
            return self._p.frame_ids

        @property
        def bboxes(self):
            return self._p.bboxes

        def read_crop(self, index, bbox):
            raise RuntimeError("provider read failure")

    provider = _BoomProvider(SyntheticFrameProvider(scene.frames))
    with pytest.raises(RuntimeError, match="provider read failure"):
        solve_provider_photometric_plan(
            provider,
            strategy=strategy,
            ram_budget_bytes=1_000_000_000,
            cache_bytes=0,
            pass1_progress=lambda *a: None,
        )


# ---------------------------------------------------------------------------
# 3. Small temporary FITS runtime: log + callback, legacy and restoration
# ---------------------------------------------------------------------------

def _make_tan_rgb_corpus(folder: Path, *, n: int = 2, h: int = 256,
                         w: int = 256, seed: int = 20261229) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale = 0.001
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [
            12.0 + (i % 2) * 0.4 * w * scale,
            34.0 - (i // 2) * 0.4 * h * scale,
        ]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.cd = np.array([[-1.0, 0.0], [0.0, 1.0]]) * scale
        wcs.array_shape = (h, w)
        base = np.empty((3, h, w), dtype=np.float32)
        for c, (basev, nx, ny, sig) in enumerate(
            ((1000.0, 0.05, 0.02, 5.0),
             (1500.0, 0.03, 0.04, 7.0),
             (2000.0, -0.02, 0.05, 9.0))
        ):
            spatial = 8.0 * np.sin(xx / 23.0 + i) + 6.0 * np.cos(yy / 31.0 - c)
            base[c] = (
                basev + 15.0 * (i + 1) + nx * xx + ny * yy + spatial
                + rng.normal(0.0, sig, size=(h, w))
            )
        hdu = fits.PrimaryHDU(base)
        hdu.header.update(wcs.to_header(relax=True))
        hdu.header["EXPTIME"] = 10.0
        hdu.writeto(folder / f"frame_{i:04d}.fits", overwrite=True)
    return folder


def _zconfig(layout: str, strategy: str, **extra) -> SimpleNamespace:
    values = dict(
        zegrid_layout=layout,
        zegrid_cell_gauge_mode="global",
        zegrid_photometric_strategy=strategy,
        zegrid_sip_mode="keep",
        temporary_work_dir="",
        zegrid_scheduler_mode="legacy",
    )
    values.update(extra)
    return SimpleNamespace(**values)


def _run(inp: Path, out: Path, zconfig, *, logs=None, workers: int = 1):
    callback = None
    if logs is not None:
        def callback(*args, **kwargs):  # noqa: ANN001
            logs.append(str(args[0]) if args else "")
    zz.run_zegrid_mode(
        str(inp),
        str(out),
        progress_callback=callback,
        zconfig=zconfig,
        use_gpu=False,
        workers=workers,
        zegrid_halo_px=16,
        zegrid_halo_px_user_selected=True,
        stack_norm_method="sky_mean",
    )


def _manifest(out: Path) -> dict:
    return json.loads((out / "zegrid_manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("strategy", _STRATEGIES)
def test_pass1_progress_fits_runtime_log_and_callback(tmp_path, monkeypatch,
                                                      strategy):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.delenv("ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY", raising=False)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=2, h=256, w=256)
    out = tmp_path / f"out-{strategy}"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", strategy), logs=logs)

    man = _manifest(out)
    assert man["photometric_plan"]["strategy"] == strategy
    assert man["photometric_plan"]["origin"] == "computed"

    log_text = (out / "zegrid_run.log").read_text(encoding="utf-8")
    for stage in (
        "gauge:pass1:frames",
        "gauge:pass1:pairs",
        "gauge:pass1:components",
        "gauge:pass1:weights",
        "gauge:pass1:finalize",
    ):
        assert stage in log_text, stage
    # Serial pairs loop is visibly noted; START/END elapsed and summary present.
    assert "independent of global workers" in log_text
    assert "substep START: gauge:pass1:pairs" in log_text
    assert "substep END: gauge:pass1:pairs" in log_text
    assert "summary=" in log_text and "A[rd=" in log_text
    assert "C[rd=" in log_text and "pair_stats_s=" in log_text
    # FITS read/decode/reproject counters are real for A and C.
    assert "dc=2" in log_text and "rp=2" in log_text

    joined = "\n".join(logs)
    assert "gauge:pass1:frames" in joined
    assert "gauge:pass1:pairs" in joined
    assert "gauge:pass1:finalize" in joined
    assert "substep" in joined

    log_lines = log_text.splitlines()
    callback_lines = [line for line in logs if line]
    for lines in (log_lines, callback_lines):
        # Exactly ONE final PROGRESS per nonempty known-total stage.
        known_stages: dict[str, int] = {}
        for line in lines:
            m = re.search(
                r"substep START: (gauge:pass1:\S+) .*\(total=(\d+)\)", line,
            )
            if m:
                known_stages[m.group(1)] = int(m.group(2))
        for stage, total in known_stages.items():
            if total <= 0:
                continue
            final_lines = [
                line for line in lines
                if re.search(
                    rf"substep PROGRESS: {re.escape(stage)} "
                    rf"{total}/{total} \(100\.0%\)",
                    line,
                )
            ]
            assert len(final_lines) == 1, (strategy, stage, final_lines)
        # End details are preserved once in a distinct SUMMARY line.
        pair_summaries = [
            line for line in lines
            if "substep SUMMARY: gauge:pass1:pairs done=" in line
        ]
        assert len(pair_summaries) == 1
        assert "kept=" in pair_summaries[0]
        assert "stats_s=" in pair_summaries[0]
        assert "substep SUMMARY: gauge:pass1:frames done=" in "\n".join(lines)
        if strategy == "hybrid_two_pass":
            # Unknown-total stages show the real final done, no percent/total.
            for stage, expected_done in (
                ("certify", 1), ("rescue_scan", 0),
            ):
                unknown_lines = [
                    line for line in lines
                    if f"substep SUMMARY: gauge:pass1:{stage} " in line
                ]
                assert len(unknown_lines) == 1
                assert f"done={expected_done} " in unknown_lines[0]
                assert "%" not in unknown_lines[0]
                assert "total=" not in unknown_lines[0]


def test_pass1_progress_absent_on_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.delenv("ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY", raising=False)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=2, h=256, w=256)
    out = tmp_path / "out-legacy"
    logs: list[str] = []
    _run(inp, out, _zconfig("1x1", "legacy"), logs=logs)

    man = _manifest(out)
    assert "photometric_plan" not in man
    log_text = (out / "zegrid_run.log").read_text(encoding="utf-8")
    assert "gauge:pass1:" not in log_text
    assert "gauge:pass1:" not in "\n".join(logs)


def test_pass1_progress_absent_on_restoration(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    monkeypatch.delenv("ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY", raising=False)
    inp = _make_tan_rgb_corpus(tmp_path / "in", n=4, h=384, w=384)
    out = tmp_path / "out"
    store = tmp_path / "store"

    def active_cfg(mode: str):
        return _zconfig(
            "2x2",
            "global_graph",
            zegrid_scheduler_mode="active",
            zegrid_durable_store_dir=str(store),
            zegrid_resume_mode=mode,
            zegrid_resume_run_id=None,
            zegrid_durable_store_budget_bytes=64 * MIB,
            zegrid_resource_recovery_enabled=False,
            zegrid_resource_recovery_deadline_s=None,
        )

    real_commit = zz._cpu_durable_commit
    commits: list[str] = []

    def interrupt_after_first(store_state, registry, cell_id, receipt, **kw):
        result = real_commit(store_state, registry, cell_id, receipt, **kw)
        commits.append(str(cell_id))
        if len(commits) == 1:
            raise RuntimeError("PROBE_INTERRUPT")
        return result

    monkeypatch.setattr(zz, "_cpu_durable_commit", interrupt_after_first)
    with pytest.raises(RuntimeError, match="PROBE_INTERRUPT"):
        _run(inp, out, active_cfg("never"))
    monkeypatch.setattr(zz, "_cpu_durable_commit", real_commit)
    assert len(commits) == 1

    # Resume restores the plan; Pass-1 is never rebuilt/observed.
    from zemosaic.core.zegrid import photometric_provider as zpp

    build_calls: list[int] = []
    real_build = zpp.build_fits_photometric_plan

    def forbid_build(*args, **kwargs):
        build_calls.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", forbid_build)
    logs: list[str] = []
    _run(inp, out, active_cfg("auto"), logs=logs)
    assert build_calls == []
    assert "gauge:pass1:" not in "\n".join(logs)
    man = _manifest(out)
    assert man["gauge_diagnostics"]["photometric_plan"]["origin"] == "restored"
