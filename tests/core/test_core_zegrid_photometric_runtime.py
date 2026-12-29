"""ZM-550-M3a lot 2 — opt-in photometric plan runtime/ZeGrid integration tests.

Real end-to-end runs on temporary FITS TAN RGB corpora (no mocked engine,
persistence or solver):

* ``test_optin_tan_layout_parity`` — 1x1 vs 2x2 layout parity for both
  strategies, strict plan SHA invariance, science/coverage pixel parity and a
  single global owner assembly (no legacy gauge, no feather/double count).
* ``test_optin_durable_interrupt_resume`` — real active run interrupted after
  the first durable cell commit, auto resume without recomputing the plan or
  the validated cell, science parity with a fresh run.
* ``test_optin_resume_refuses_contamination`` — different strategy, altered
  plan at equal strategy, missing plan and discordant gauge all refuse with
  zero cell reuse.
* ``test_legacy_unchanged`` — default legacy run publishes no plan artifact and
  keeps the legacy science identity.
* ``test_plan_empty_cell`` — a plan sub-cell with no weight-active contributor
  resolves explicitly to ``empty`` (no invented science).
"""

from __future__ import annotations

import dataclasses
import json
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_plan as zpplan
from zemosaic.core.zegrid import photometric_provider as zpp
from zemosaic.core.zegrid import photometric_runtime as zpr
from zemosaic.core.zegrid import run_artifacts as zart
from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig


MIB = 2 ** 20
_AVAILABLE_BYTES = 4 * 2 ** 30


def _make_tan_rgb_corpus(folder: Path, *, n: int = 4, h: int = 384,
                         w: int = 384, seed: int = 20261228) -> Path:
    """Write real CHW RGB FITS TAN frames with spatial RGB noise/gradients."""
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


def _store_commit_files(store: Path):
    commits = store / "commits"
    if not commits.exists():
        return []
    return sorted(str(p.relative_to(store)) for p in commits.rglob("*") if p.is_file())


# ---------------------------------------------------------------------------
# 1. Layout parity (1x1 vs 2x2), strict plan SHA, single global owner
# ---------------------------------------------------------------------------

def test_optin_tan_layout_parity(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    inp = _make_tan_rgb_corpus(tmp_path / "in")

    plan_shas = {}
    for strategy in ("global_graph", "hybrid_two_pass"):
        out_data = {}
        for layout in ("1x1", "2x2"):
            out = tmp_path / f"out-{strategy}-{layout}"
            logs: list[str] = []
            _run(
                inp,
                out,
                _zconfig(layout, strategy),
                logs=logs,
            )
            man = _manifest(out)
            plan_block = man.get("photometric_plan")
            assert plan_block is not None, "opt-in manifest must expose the plan"
            assert plan_block["strategy"] == strategy
            assert plan_block["origin"] == "computed"
            assert plan_block["pass1_duration_s"] is not None
            assert plan_block["component_policy"] == "refuse"
            assert plan_block["plan_sha256"]
            assert plan_block["excluded_entries"] == 0
            assert man["photometric_gauge"]["mode"] == "global"
            assert man["cell_feather"].get("enabled") is False, (
                "single-owner assembly only (no inter-cell feather/"
                "double counting)"
            )
            gd = man["gauge_diagnostics"]
            assert gd["source"] == "photometric_plan_computed"
            assert gd["compute_global_gauge_executed"] is False
            assert gd["photometric_plan"]["plan_sha256"] == plan_block["plan_sha256"]
            assert (out / "photometric_plan.json").is_file(), (
                "non-durable opt-in run must make the plan accessible in results"
            )
            # No legacy global gauge compute in the opt-in path.
            joined = "\n".join(logs)
            assert "computing global photometric gauge" not in joined
            assert "compute_global_gauge" not in joined
            out_data[layout] = (
                fits.getdata(out / "mosaic_grid.fits"),
                fits.getdata(out / "mosaic_grid_coverage.fits"),
                plan_block["plan_sha256"],
            )
        sha_1, sha_2 = out_data["1x1"][2], out_data["2x2"][2]
        assert sha_1 == sha_2, "plan SHA must be layout-independent"
        plan_shas[strategy] = sha_1
        sci_1, cov_1, _ = out_data["1x1"]
        sci_2, cov_2, _ = out_data["2x2"]
        assert np.array_equal(sci_1, sci_2), "science FITS must be pixel-identical"
        assert np.array_equal(cov_1, cov_2), "coverage must be pixel-identical"
    # The two strategies remain distinct validated plans.
    assert plan_shas["global_graph"] != plan_shas["hybrid_two_pass"]


# ---------------------------------------------------------------------------
# 2. Durable interrupt / auto resume (no plan or valid-cell recompute)
# ---------------------------------------------------------------------------

def test_optin_durable_interrupt_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    inp = _make_tan_rgb_corpus(tmp_path / "in")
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
    first_commits: list[str] = []

    def interrupt_after_first(store_state, registry, cell_id, receipt, **kw):
        result = real_commit(store_state, registry, cell_id, receipt, **kw)
        first_commits.append(str(cell_id))
        if len(first_commits) == 1:
            raise RuntimeError("PROBE_INTERRUPT")
        return result

    monkeypatch.setattr(zz, "_cpu_durable_commit", interrupt_after_first)
    with pytest.raises(RuntimeError, match="PROBE_INTERRUPT"):
        _run(inp, out, active_cfg("never"))
    assert len(first_commits) == 1
    first_cell = first_commits[0]

    plan_path = store / zpr.PHOTOMETRIC_PLAN_FILENAME
    gauge_path = store / zart.GAUGE_FILENAME
    assert plan_path.is_file() and gauge_path.is_file()
    plan_bytes_before = plan_path.read_bytes()
    gauge_bytes_before = gauge_path.read_bytes()
    commits_before = _store_commit_files(store)
    assert len(commits_before) >= 1

    # Resume: no plan rebuild, only pending cells committed.
    plan_calls: list[int] = []
    real_plan_build = zpp.build_fits_photometric_plan

    def plan_spy(*args, **kwargs):
        plan_calls.append(1)
        return real_plan_build(*args, **kwargs)

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", plan_spy)
    resume_commits: list[str] = []

    def count_commit(store_state, registry, cell_id, receipt, **kw):
        result = real_commit(store_state, registry, cell_id, receipt, **kw)
        resume_commits.append(str(cell_id))
        return result

    monkeypatch.setattr(zz, "_cpu_durable_commit", count_commit)
    _run(inp, out, active_cfg("auto"))

    assert plan_calls == [], "resume must restore the plan without recomputing it"
    assert first_cell not in resume_commits, "a validated cell must never rerun"
    assert len(resume_commits) == 3
    assert plan_path.read_bytes() == plan_bytes_before
    assert gauge_path.read_bytes() == gauge_bytes_before

    # Fresh reference run in a separate output/store: bit-identical science.
    fresh_out = tmp_path / "fresh-out"
    fresh_store = tmp_path / "fresh-store"
    fresh_cfg = active_cfg("never")
    fresh_cfg.zegrid_durable_store_dir = str(fresh_store)
    _run(inp, fresh_out, fresh_cfg)
    assert np.array_equal(
        fits.getdata(out / "mosaic_grid.fits"),
        fits.getdata(fresh_out / "mosaic_grid.fits"),
    )
    assert np.array_equal(
        fits.getdata(out / "mosaic_grid_coverage.fits"),
        fits.getdata(fresh_out / "mosaic_grid_coverage.fits"),
    )
    resume_man = _manifest(out)
    fresh_man = _manifest(fresh_out)
    assert (
        resume_man["photometric_plan"]["plan_sha256"]
        == fresh_man["photometric_plan"]["plan_sha256"]
    )
    assert resume_man["gauge_diagnostics"]["photometric_plan"]["origin"] == "restored"


# ---------------------------------------------------------------------------
# 3. Resume contamination refusals (zero reuse)
# ---------------------------------------------------------------------------

def test_optin_resume_refuses_contamination(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    inp = _make_tan_rgb_corpus(tmp_path / "in")
    out = tmp_path / "out"
    store = tmp_path / "store"

    def active_cfg(strategy: str = "global_graph"):
        return _zconfig(
            "2x2",
            strategy,
            zegrid_scheduler_mode="active",
            zegrid_durable_store_dir=str(store),
            zegrid_resume_mode="auto",
            zegrid_resume_run_id=None,
            zegrid_durable_store_budget_bytes=64 * MIB,
            zegrid_resource_recovery_enabled=False,
            zegrid_resource_recovery_deadline_s=None,
        )

    # Base interrupted durable run (one committed cell, no publication).
    real_commit = zz._cpu_durable_commit
    seen: list[str] = []

    def stop_after_first(store_state, registry, cell_id, receipt, **kw):
        result = real_commit(store_state, registry, cell_id, receipt, **kw)
        seen.append(str(cell_id))
        if len(seen) == 1:
            raise RuntimeError("BASE_INTERRUPT")
        return result

    monkeypatch.setattr(zz, "_cpu_durable_commit", stop_after_first)
    base_cfg = active_cfg()
    base_cfg.zegrid_resume_mode = "never"
    with pytest.raises(RuntimeError, match="BASE_INTERRUPT"):
        _run(inp, out, base_cfg)
    monkeypatch.setattr(zz, "_cpu_durable_commit", real_commit)

    plan_path = store / zpr.PHOTOMETRIC_PLAN_FILENAME
    gauge_path = store / zart.GAUGE_FILENAME
    plan_original = plan_path.read_bytes()
    gauge_original = gauge_path.read_bytes()
    commits_before = _store_commit_files(store)

    refused_calls: list[tuple] = []

    def forbid_commit(store_state, registry, cell_id, receipt, **kw):
        refused_calls.append(("commit", str(cell_id)))
        return real_commit(store_state, registry, cell_id, receipt, **kw)

    real_plan_build = zpp.build_fits_photometric_plan

    def forbid_plan(*args, **kwargs):
        refused_calls.append(("plan", None))
        return real_plan_build(*args, **kwargs)

    monkeypatch.setattr(zz, "_cpu_durable_commit", forbid_commit)
    monkeypatch.setattr(zpp, "build_fits_photometric_plan", forbid_plan)

    def assert_refused(cfg, pattern: str):
        refused_calls.clear()
        with pytest.raises(Exception) as excinfo:
            _run(inp, out, cfg)
        assert pattern in str(excinfo.value)
        assert refused_calls == [], "refused resume must not compute/reuse any cell"
        assert _store_commit_files(store) == commits_before
        assert not (out / "mosaic_grid.fits").exists()

    # (a) different strategy (both a non-legacy and the legacy direction).
    assert_refused(active_cfg("hybrid_two_pass"), "photometric strategy")
    assert_refused(active_cfg("legacy"), "photometric strategy")

    # (b) missing plan.
    plan_path.unlink()
    try:
        assert_refused(active_cfg(), "missing")
    finally:
        plan_path.write_bytes(plan_original)

    # (c) altered plan at the SAME strategy (valid plan file, new digest).
    plan = zpplan.load_photometric_plan(plan_path)
    entries = list(plan.entries)
    for idx, entry in enumerate(entries):
        if entry.admission_status == zpplan.ADMISSION_ADMITTED:
            offsets = list(entry.offset_rgb)
            offsets[0] += 1.0e-5
            entries[idx] = dataclasses.replace(
                entry, offset_rgb=tuple(offsets)
            )
            break
    altered = zpplan.validate_photometric_plan(
        zpplan.PhotometricPlan(
            strategy=plan.strategy,
            entries=tuple(entries),
            provenance=dict(plan.provenance),
        )
    )
    zpplan.save_photometric_plan(plan_path, altered)
    try:
        assert_refused(active_cfg(), "identity section")
    finally:
        plan_path.write_bytes(plan_original)

    # (d) discordant gauge artifact (valid self-digest, wrong identity hash).
    identity = json.loads((store / "run.json").read_text(encoding="utf-8"))
    fixed, frame_ids = zpplan.plan_to_fixed_normalization(plan)
    tampered_gauge = dataclasses.replace(
        fixed, weights=np.asarray(fixed.weights, dtype=np.float64) * 1.01
    )
    zart.write_gauge_artifact(
        store,
        run_id=str(identity["run_id"]),
        identity=identity,
        gauge=tampered_gauge,
        mode="global",
        frame_ids=list(frame_ids),
        reference_frame_id=str(frame_ids[int(fixed.reference_index)]),
    )
    try:
        assert_refused(active_cfg(), "gauge")
    finally:
        gauge_path.write_bytes(gauge_original)


# ---------------------------------------------------------------------------
# 4. Legacy unchanged
# ---------------------------------------------------------------------------

def test_legacy_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: _AVAILABLE_BYTES)
    inp = _make_tan_rgb_corpus(tmp_path / "in")
    out = tmp_path / "out-legacy"
    cfg = _zconfig("2x2", "legacy")
    _run(inp, out, cfg)
    man = _manifest(out)
    assert "photometric_plan" not in man
    assert "photometric_plan" not in man.get("gauge_diagnostics", {})
    assert not (out / "photometric_plan.json").exists()
    assert man["photometric_gauge"]["mode"] == "global"
    # Default legacy science identity SHA is byte-identical.
    cfg_science = MiniTileScienceConfig()
    sha = zz._r55_sha256_json(
        zz._r55_digest_tree(zz._r55_science_config_vars(cfg_science))
    )
    assert sha == "a5747e8f591e8c13e1de85552644c466572b47ab9239db8822b06360970583cd"


# ---------------------------------------------------------------------------
# 5. Plan empty cell (no admitted contributor -> explicit empty, no invention)
# ---------------------------------------------------------------------------

def test_plan_empty_cell(tmp_path):
    inp = _make_tan_rgb_corpus(tmp_path / "in")
    from zemosaic import input_inventory as zinv

    frames_info, _ = zinv.build_zegrid_frames(
        str(inp), str(tmp_path / "scan")
    )
    descs, _rejected = zz._build_frame_descriptors(
        frames_info, str(inp), None, sip_mode="keep"
    )
    canvas = zg.build_canvas(descs)
    plan = zpp.build_fits_photometric_plan(
        descs,
        canvas,
        zz._gauge_decode,
        strategy="global_graph",
        ram_budget_bytes=_AVAILABLE_BYTES,
    )
    # Real validated plan; mark ONE entry as excluded_weighting (norm-calibrated
    # but weight-inactive: a sub-cell covered only by it must be empty).
    target = next(
        e for e in plan.entries
        if e.admission_status == zpplan.ADMISSION_ADMITTED
    )
    entries = tuple(
        dataclasses.replace(
            e,
            admission_status=zpplan.ADMISSION_EXCLUDED_WEIGHTING,
            weight=0.0,
        )
        if e.frame_id == target.frame_id else e
        for e in plan.entries
    )
    plan2 = zpplan.validate_photometric_plan(
        zpplan.PhotometricPlan(
            strategy=plan.strategy,
            entries=entries,
            provenance=dict(plan.provenance),
        )
    )
    fixed, frame_ids = zpplan.plan_to_fixed_normalization(plan2)

    cell_fixed, status, detail = zpplan.resolve_plan_cell_normalization(
        fixed, list(frame_ids), [target.frame_id]
    )
    assert cell_fixed is None
    assert status == "empty"
    assert detail

    # The production cell resolver consumes the plan the same way (no local
    # gauge re-estimation and no invented b=0 science).
    science_config = MiniTileScienceConfig(
        normalization="sky_mean",
        photometric_strategy="global_graph",
    )
    provider = SimpleNamespace(frame_ids=[target.frame_id], n_frames=1)
    resolved_fixed, resolved_status, resolved_detail = (
        zz._resolve_cell_normalization(
            "global", fixed, list(frame_ids), provider, science_config
        )
    )
    assert resolved_fixed is None
    assert resolved_status == "empty"
    assert resolved_detail


# ---------------------------------------------------------------------------
# 6. Pass-1 RAM budget preflight (fail-closed, no silent zero cap dropping)
# ---------------------------------------------------------------------------

def _budget_bundle(budget_bytes):
    return SimpleNamespace(
        envelope=SimpleNamespace(budget_bytes=budget_bytes)
    )


@pytest.mark.parametrize(
    "probe_value,probe_raises,plan_budget,bundle",
    [
        pytest.param(0, False, 1000, _budget_bundle(1000), id="available_zero"),
        pytest.param(-7, False, 1000, _budget_bundle(1000), id="available_negative"),
        pytest.param(True, False, 1000, _budget_bundle(1000), id="available_bool"),
        pytest.param(1000.5, False, 1000, _budget_bundle(1000), id="available_non_int"),
        pytest.param(None, False, 1000, _budget_bundle(1000), id="available_missing"),
        pytest.param(None, True, 1000, _budget_bundle(1000), id="probe_error"),
        pytest.param(1000, False, 0, _budget_bundle(1000), id="plan_budget_zero"),
        pytest.param(1000, False, -1, _budget_bundle(1000), id="plan_budget_negative"),
        pytest.param(1000, False, True, _budget_bundle(1000), id="plan_budget_bool"),
        pytest.param(1000, False, 1000, _budget_bundle(0), id="envelope_zero"),
        pytest.param(1000, False, 1000, _budget_bundle(True), id="envelope_bool"),
        pytest.param(1000, False, 1000, None, id="bundle_missing"),
        pytest.param(
            1000, False, 1000, SimpleNamespace(envelope=None),
            id="envelope_missing",
        ),
        pytest.param(
            1000, False, 1000, SimpleNamespace(envelope=SimpleNamespace()),
            id="envelope_budget_missing",
        ),
    ],
)
def test_plan_budget_fails_closed(
    monkeypatch, probe_value, probe_raises, plan_budget, bundle
):
    def _probe():
        if probe_raises:
            raise RuntimeError("synthetic probe failure")
        return probe_value

    monkeypatch.setattr(zz, "available_memory_bytes", _probe)
    with pytest.raises(MemoryError, match="photometric Pass-1 budget refused"):
        zz._photometric_pass1_budget_bytes(
            plan_budget_bytes=plan_budget,
            gauge_bundle=bundle,
        )


@pytest.mark.parametrize("avail,bplan,env", list(permutations((100, 200, 300))))
def test_plan_budget_minimum(monkeypatch, avail, bplan, env):
    monkeypatch.setattr(zz, "available_memory_bytes", lambda: avail)
    budget = zz._photometric_pass1_budget_bytes(
        plan_budget_bytes=bplan,
        gauge_bundle=_budget_bundle(env),
    )
    assert budget == 100


def test_plan_budget_blocks_provider_at_production_call_site(
    tmp_path, monkeypatch
):
    """A zero probe at the Pass-1 helper blocks the provider in production."""
    inp = _make_tan_rgb_corpus(tmp_path / "in")
    provider_calls: list[int] = []
    real_build = zpp.build_fits_photometric_plan

    def forbid_provider(*args, **kwargs):
        provider_calls.append(1)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(zpp, "build_fits_photometric_plan", forbid_provider)

    real_helper = zz._photometric_pass1_budget_bytes
    state = {"inside_helper": False}

    def marked_helper(*args, **kwargs):
        state["inside_helper"] = True
        try:
            return real_helper(*args, **kwargs)
        finally:
            state["inside_helper"] = False

    def _probe():
        # Nominal available memory for planning/admission; zero ONLY when the
        # Pass-1 budget helper performs its last-moment probe.
        return 0 if state["inside_helper"] else _AVAILABLE_BYTES

    monkeypatch.setattr(zz, "_photometric_pass1_budget_bytes", marked_helper)
    monkeypatch.setattr(zz, "available_memory_bytes", _probe)

    with pytest.raises(MemoryError, match="photometric Pass-1 budget refused"):
        _run(
            inp,
            tmp_path / "out-blocked",
            _zconfig("1x1", "hybrid_two_pass"),
        )
    assert provider_calls == [], (
        "a refused Pass-1 RAM budget must prevent any provider invocation"
    )
