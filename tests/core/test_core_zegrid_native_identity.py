"""ZM-GPU-05 steps C/D — identity, resume, fallback, provenance, GUI option.

These tests prove the step-C/D facts through the REAL product path
(``_run_single`` with a real CuPy ACTIVE run, starting from junior.r2's
``e2e_probe.py`` / junior.r3's gaps.py), plus the pure decisions that are
inherently function-level:

* OFF emits NO new WARN/log line and produces a manifest WITHOUT the native key;
* a real ACTIVE run ON vs OFF: identical FITS, manifest counters == sum of the
  recalculated cells (restored cells are NOT covered, they are reported as
  ``cells_restored_not_covered``);
* resume refusals (strict+ON-kappa refused early, native+OFF, native+ON-not-
  effective), each with a FREE store lock and an unchanged store (only
  OWNER.json, the lock metadata, may differ);
* resume strict Winsor+ON (permitted strict, native forced OFF to the end);
* resume ON after 2 cells: counters limited to the 4 recalculated (exact
  ``cells_covered == 4``, ``cells_restored_not_covered == 2``);
* OOM without store (clear error, no CPU commit) and with store (resume ON
  covers exactly the 5 recalculated cells);
* gauge import through the REAL ``precheck_gauge_import`` /
  ``import_gauge_artifact`` (captured at module import, before the fixtures),
  in BOTH origin directions, and sigma_low refused by BOTH functions;
* identity OFF == base-58d86e8: the FULL science contract (params + sha256,
  via ``_r55_build_run_store_identity`` with fixed frame ids, no tmp path) is
  a FIXED reference (sha a5747e8f...);
* D4: the real Qt window (offscreen, config isolated to tmp_path) saves/
  reloads the native checkbox through the product path and the real
  run_hierarchical_mosaic_process reads the intent at run_zegrid_mode (cases
  True/False/absent/invalid + activation); generic: every declared policy key
  exists in config, worker and GUI; both native keys exist in all 7 languages.

Real CuPy MX150 is required for the ACTIVE-run tests; they skip cleanly without
a GPU. Anything replaced by a mock is reported in the test docstring.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig as C

try:
    import cupy as cp
    _HAS_GPU = int(cp.cuda.runtime.getDeviceCount()) > 0
except Exception:  # pragma: no cover - environment-dependent
    cp = None
    _HAS_GPU = False

requires_gpu = pytest.mark.skipif(
    not _HAS_GPU,
    reason="CUDA/CuPy GPU required (real MX150); skipped cleanly without GPU",
)


# ---------------------------------------------------------------------------
# D4 — GUI -> worker -> engine propagation (offscreen Qt, no GPU needed)
# ---------------------------------------------------------------------------

def _qt_config_window(tmp_path, monkeypatch):
    """Open the REAL ZeMosaicQtMainWindow with the persistent config ISOLATED
    to tmp_path (never the user's real ~/.config/ZeMosaic file). Neutralises
    the analysis-backend detection so no GPU/probe is touched. Mirrors
    test_core_gui_debug._new_window."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import zemosaic.zemosaic_config as zc
    import zemosaic.zemosaic_gui_qt as zg
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zc, "get_config_path", lambda: str(cfg_path))
    monkeypatch.setattr(zg, "_detect_analysis_backend", lambda: ("none", None, None))
    return zg.ZeMosaicQtMainWindow(), cfg_path


def _select_zegrid(w):
    w._mode_checkboxes["zegrid"].setChecked(True)
    return w._selected_processing_mode()


def test_d4_gui_worker_propagation(tmp_path, monkeypatch):
    """D4 (from junior.r4 propagation.py, config ISOLATED to tmp_path): from the
    REAL Qt window (offscreen), save/reload the native checkbox through the
    product path, build the REAL worker invocation, run the REAL
    run_hierarchical_mosaic_process, and prove the engine reads the intent by
    intercepting run_zegrid_mode ONLY. Cases True/False/absent/invalid, plus
    checkbox activation (ACTIVE+GPU). Generic: every declared policy key must
    exist in config, worker and GUI; both native keys must exist and be valid
    JSON in all 7 language files. The config used is verified under tmp_path."""
    import json as _json
    import inspect
    import queue
    import subprocess
    import sys
    import test_core_gui_debug as T
    import zemosaic.zemosaic_config as zc
    import zemosaic.zemosaic_worker as zw
    import zemosaic.zemosaic_gui_qt as zg
    import zemosaic.zemosaic_zegrid_mode as zz
    from zemosaic.zemosaic_worker import run_hierarchical_mosaic

    KEY = "zegrid_gpu_native_reductions"

    # Generic: every declared policy key exists in config, worker and GUI; the
    # worker transport keys == the declared policy keys (no forgotten key).
    declared = set(zc.ZEGRID_RUN_POLICY_KEYS)
    assert KEY in declared
    worker_keys = set(zw._ZEGRID_POLICY_TRANSPORT_KEYS)
    assert KEY in worker_keys
    assert KEY in zg._ZEGRID_POLICY_VALID_DEFAULTS
    assert worker_keys == declared, f"worker/declared keys differ: {worker_keys ^ declared}"

    # Both native keys present + valid JSON in all 7 languages.
    from zemosaic import zemosaic_config as _zc
    locales = Path(_zc.__file__).resolve().parent / "locales"
    for lang in ("en", "fr", "de", "es", "is", "nl", "pl"):
        data = _json.loads((locales / f"{lang}.json").read_text(encoding="utf-8"))
        assert "qt_field_zegrid_gpu_native_label" in data, lang
        assert "qt_field_zegrid_gpu_native_tip" in data, lang

    # run_hierarchical_mosaic accepts the native key in its signature.
    sig = inspect.signature(run_hierarchical_mosaic)
    assert KEY in sig.parameters
    assert "zegrid_gpu_percell_tiles" in sig.parameters

    # ---- cases True / False / absent / invalid, via the REAL product path ----
    for val in (True, False, "absente", "invalide"):
        cfg = tmp_path / f"c_{val}" / "zemosaic_config.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        w, _ = _qt_config_window(cfg.parent, monkeypatch)
        w._zegrid_gpu_native_checkbox.setChecked(val is True)
        w._collect_config_from_widgets()
        w._save_config()
        w.close()
        saved = _json.loads(cfg.read_text())
        assert str(cfg).startswith(str(tmp_path)), f"config escaped tmp_path: {cfg}"
        # The isolated path, not the real ~/.config one, was used.
        assert cfg.exists(), f"config not written under tmp_path for {val}"
        if val == "absente":
            saved.pop(KEY, None)
            cfg.write_text(_json.dumps(saved))
        if val == "invalide":
            saved[KEY] = 1
            cfg.write_text(_json.dumps(saved))
        # Reload in a NEW window.
        w, _ = _qt_config_window(cfg.parent, monkeypatch)
        assert w._zegrid_gpu_native_checkbox.isChecked() == (val is True)
        if val == "invalide":
            lab = w._zegrid_policy_error_label
            assert not lab.isHidden(), "invalid value must show the policy error"
            assert KEY in lab.text(), "error must name the native key"
            w.close()
            continue
        assert _select_zegrid(w) == "zegrid"
        w.config["zegrid_scheduler_mode"] = "active"
        _, worker_kwargs = w._build_worker_invocation(skip_filter_ui=True)
        expected = val is True
        assert worker_kwargs.get(KEY) is expected, f"{val}: launch arg {worker_kwargs.get(KEY)}"
        # The worker also reloads the persisted config. Make that file say the
        # OPPOSITE, so only the explicit GUI -> worker transport can be right.
        cfg.write_text(_json.dumps({**_json.loads(cfg.read_text()), KEY: not expected}))
        assert KEY in inspect.signature(run_hierarchical_mosaic).parameters
        # Real corpus + real run through run_hierarchical_mosaic_process.
        inp, out = cfg.parent / "in", cfg.parent / "out"
        out.mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(T.TINY_CORPUS_TOOL), str(inp)],
                       check=True, capture_output=True, timeout=180)
        worker_kwargs.update(input_dir=str(inp), output_dir=str(out),
                             input_folder=str(inp), output_folder=str(out),
                             filter_overrides={"processing_mode": "zegrid"})
        seen = []

        def _stop(*a, **kw):
            z = kw.get("zconfig")
            if z is None:
                z = next((x for x in a if hasattr(x, "zegrid_scheduler_mode")), None)
            seen.append(zz._resolve_gpu_native_reductions(z))
            raise _Stop()

        class _Stop(BaseException):
            pass

        # Intercept run_zegrid_mode ONLY (the engine entry called by the worker).
        monkeypatch.setattr(zz, "run_zegrid_mode", _stop)
        q = queue.Queue()
        try:
            zw.run_hierarchical_mosaic_process(
                q, worker_kwargs.pop("solver_settings_dict", None), **worker_kwargs)
        except _Stop:
            pass
        assert seen, f"{val}: engine run_zegrid_mode not reached"
        assert seen == [expected], f"{val}: engine read {seen}, expected {[expected]}"
        w.close()

    # ---- activation: enabled only for ZeGrid ACTIVE + GPU; choice preserved --
    w, _ = _qt_config_window(tmp_path / "act", monkeypatch)
    b = w._zegrid_gpu_native_checkbox
    b.setChecked(True)
    _select_zegrid(w)
    for gpu, sched in ((True, "active"), (False, "active"), (True, "legacy")):
        w.config["use_gpu_phase5"] = gpu
        w.config["zegrid_scheduler_mode"] = sched
        w._apply_zegrid_policy_control_state(False)
        assert b.isEnabled() == (gpu and sched == "active"), (gpu, sched)
        assert b.isChecked(), "unchecking/disable must never erase the saved choice"
    w.close()
    app = __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication.instance()
    if app:
        app.processEvents()


def _hash_tree(p, exclude=()):
    import hashlib
    exclude = {str(e) for e in exclude}
    return hashlib.sha256(b"".join(
        str(f.relative_to(p)).encode() + f.read_bytes()
        for f in sorted(Path(p).rglob("*")) if f.is_file()
        and str(f.relative_to(p)) not in exclude
    )).hexdigest()


def _manifest(out):
    return json.loads((Path(out) / "zegrid_manifest.json").read_text())


def _native_logs(f):
    return [l for l in f.logs if "native" in l.lower()]


# ---------------------------------------------------------------------------
# Real ACTIVE run ON vs OFF (parting from junior.r2 e2e_probe.py)
# ---------------------------------------------------------------------------

@requires_gpu
def test_real_run_on_equals_off_fits_and_manifest_counters(tmp_path, monkeypatch):
    """A real ACTIVE run: ON and OFF give the same FITS; the ON manifest
    counters equal the sum of the cells actually recalculated (restored cells
    are NOT covered)."""
    from astropy.io import fits
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean"}))
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)

    # OFF run: must produce NO native log line and no native manifest key.
    f.zconfig.zegrid_gpu_native_reductions = False
    off = tmp_path / "off"
    r0 = f.run(off)
    assert _native_logs(f) == [], f"OFF emitted native logs: {_native_logs(f)}"
    m_off = _manifest(off)
    assert "zegrid_gpu_native_reductions" not in m_off

    # ON run: identical FITS + manifest counters == per-cell sum.
    f.zconfig.zegrid_gpu_native_reductions = True
    on = tmp_path / "on"
    r1 = f.run(on)
    assert np.array_equal(fits.getdata(r0), fits.getdata(r1), equal_nan=True)
    m_on = _manifest(on)
    blk = m_on["zegrid_gpu_native_reductions"]
    assert blk["requested"] is True and blk["effective"] is True
    assert blk["cells_covered"] == 6
    assert blk["blocks_covered"] == 6
    assert blk["cells_restored_not_covered"] == 0
    # counters equal the sum of per-cell storage.prepare_once.native_reductions
    expected = {k: 0 for k in blk["counters"]}
    expected_blocks = 0
    n_cells = 0
    for cell in m_on["cells"]:
        if cell.get("status") != "complete":
            continue
        po = (cell.get("storage") or {}).get("prepare_once") or {}
        nat = po.get("native_reductions")
        if not isinstance(nat, dict):
            continue
        n_cells += 1
        for k in expected:
            expected[k] += int(nat.get(k, 0) or 0)
        expected_blocks += int(nat.get("blocks_covered", 0) or 0)
    assert n_cells == 6
    assert blk["counters"] == expected
    assert blk["blocks_covered"] == expected_blocks
    # science counters must be > 0 (the native path really ran).
    assert blk["counters"]["native_std_columns"] > 0


@requires_gpu
def test_resume_refusals_free_lock_and_unchanged_store(tmp_path, monkeypatch):
    """strict+ON (refuse), native+OFF (refuse), same-mode resume OK. Each
    refusal leaves the store lock free and the store unchanged (only OWNER.json,
    the lock metadata, may differ)."""
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa
    from zemosaic.core.zegrid import run_resume as zres

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean"}))
    st = tmp_path / "store"
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch, durable_store_dir=st)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    zz = f.zz
    orig = zz._run_cell_external
    calls = []

    def _stop(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("arret test")
        return orig(*a, **k)

    monkeypatch.setattr(zz, "_run_cell_external", _stop)
    # First pass native (freezes a native store); it stops after 3 cells.
    f.zconfig.zegrid_gpu_native_reductions = True
    with pytest.raises(RuntimeError, match="arret test"):
        f.run(tmp_path / "out")
    monkeypatch.setattr(zz, "_run_cell_external", orig)
    frozen_native = json.loads(next(st.rglob("run.json")).read_text())[
        "science_contract"]["science"]["params"].get("gpu_native_reductions")
    assert frozen_native is True

    # Cross-mode resume: native store + intent OFF -> refuse, lock free.
    # The store must be unchanged EXCEPT OWNER.json (the lock metadata, written
    # at open).
    h = _hash_tree(st, exclude=("OWNER.json",))
    f.zconfig.zegrid_gpu_native_reductions = False
    with pytest.raises(RuntimeError) as ei:
        f.run(tmp_path / "out", resume_mode="auto", with_gauge_import=False)
    assert "native-GPU" in str(ei.value)
    assert _hash_tree(st, exclude=("OWNER.json",)) == h
    boot = zres.ResumeBootstrap.open(st)
    boot.close()
    # Same-mode resume (native) succeeds.
    f.zconfig.zegrid_gpu_native_reductions = True
    r2 = f.run(tmp_path / "out", resume_mode="auto", with_gauge_import=False)
    assert r2 is not None
    m = _manifest(tmp_path / "out")
    blk = m["zegrid_gpu_native_reductions"]
    assert blk["cells_covered"] == 4
    assert blk["cells_restored_not_covered"] == 2


@requires_gpu
def test_native_then_not_effective(tmp_path, monkeypatch):
    """A store frozen NATIVE, resumed ON with a Winsor science config (so the
    native path is no longer effective) is REFUSED (a native store never
    resumes as strict); the manifest of a strict-resume case must carry
    requested=true / effective=false / reason. First pass runs ON (the real
    case)."""
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa
    from zemosaic.core.zegrid import run_resume as zres

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean"}))
    st = tmp_path / "store"
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch, durable_store_dir=st)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    zz = f.zz
    orig = zz._run_cell_external
    calls = []

    def _stop(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("arret test")
        return orig(*a, **k)

    monkeypatch.setattr(zz, "_run_cell_external", _stop)
    # First pass ON -> a NATIVE store, stopped after 3 cells.
    f.zconfig.zegrid_gpu_native_reductions = True
    with pytest.raises(RuntimeError, match="arret test"):
        f.run(tmp_path / "out")
    monkeypatch.setattr(zz, "_run_cell_external", orig)

    # Resume ON with Winsor (native NOT effective) -> the native store refuses
    # to resume as strict (case D). Lock must be free, store unchanged.
    object.__setattr__(f.science_config, "rejection", "winsorized_sigma_clip")
    f.zconfig.zegrid_gpu_native_reductions = True
    h = _hash_tree(st, exclude=("OWNER.json",))
    with pytest.raises(RuntimeError) as ei:
        f.run(tmp_path / "out", resume_mode="auto", with_gauge_import=False)
    assert "native" in str(ei.value).lower()
    assert _hash_tree(st, exclude=("OWNER.json",)) == h
    boot = zres.ResumeBootstrap.open(st)
    boot.close()

    # Restore kappa -> correct native resume succeeds; the manifest must carry
    # requested=true / effective=true (a real native resume).
    object.__setattr__(f.science_config, "rejection", "kappa_sigma")
    r = f.run(tmp_path / "out", resume_mode="auto", with_gauge_import=False)
    assert r is not None
    m = _manifest(tmp_path / "out")
    blk = m["zegrid_gpu_native_reductions"]
    assert blk["requested"] is True
    assert blk["effective"] is True
    assert blk["reason"] == "effective"
    assert blk["cells_covered"] == 4
    assert blk["cells_restored_not_covered"] == 2


@requires_gpu
def test_strict_store_on_forced_off(tmp_path, monkeypatch):
    """The REAL case: the user ticks ON but the frozen Winsor facts make the
    native path NOT effective, so the store is STRICT (gpu_native_reductions is
    not written to the identity). Resuming with intent ON stays STRICT to the
    end: the manifest carries requested=true / effective=false / a
    non-effective reason (no "if blk is not None" — the block must exist
    because the option was requested). First pass runs ON (the real case)."""
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "winsorized_sigma_clip",
                                            "combine": "mean"}))
    st = tmp_path / "store"
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch, durable_store_dir=st)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    zz = f.zz
    orig = zz._run_cell_external
    calls = []

    def _stop(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("arret test")
        return orig(*a, **k)

    monkeypatch.setattr(zz, "_run_cell_external", _stop)
    # First pass ON (the real case: the user ticked ON, but Winsor makes the
    # native path not effective) -> a STRICT store, stopped after 3 cells.
    f.zconfig.zegrid_gpu_native_reductions = True
    with pytest.raises(RuntimeError, match="arret test"):
        f.run(tmp_path / "out")
    monkeypatch.setattr(zz, "_run_cell_external", orig)

    # Resume with intent ON; the frozen Winsor facts make native NOT effective
    # -> strict resume permitted, native forced OFF to the end.
    f.zconfig.zegrid_gpu_native_reductions = True
    r = f.run(tmp_path / "out2", resume_mode="auto", with_gauge_import=False)
    assert r is not None
    m = _manifest(tmp_path / "out2")
    blk = m["zegrid_gpu_native_reductions"]
    assert blk["requested"] is True
    assert blk["effective"] is False
    assert blk["reason"] == "rejection_not_kappa_sigma"


@requires_gpu
def test_strict_store_kappa_on_refused_early(tmp_path, monkeypatch):
    """A STRICT store (Kappa/mean, native NOT frozen because the first pass ran
    OFF) resumed with intent ON is REFUSED EARLY (case B: the frozen facts would
    make native effective, but a strict store is never resumed as native). The
    refusal leaves the store unchanged (only OWNER.json differs), the lock
    free, and the output log untouched; a later OFF resume succeeds. This is
    the case the resume-refusals docstring announces but was missing."""
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa
    from zemosaic.core.zegrid import run_resume as zres

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean"}))
    st = tmp_path / "store"
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch, durable_store_dir=st)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    zz = f.zz
    orig = zz._run_cell_external
    calls = []

    def _stop(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("arret test")
        return orig(*a, **k)

    monkeypatch.setattr(zz, "_run_cell_external", _stop)
    # First pass OFF -> a STRICT (Kappa/mean) store, stopped after 3 cells.
    f.zconfig.zegrid_gpu_native_reductions = False
    with pytest.raises(RuntimeError, match="arret test"):
        f.run(tmp_path / "out")
    monkeypatch.setattr(zz, "_run_cell_external", orig)
    frozen = json.loads(next(st.rglob("run.json")).read_text())[
        "science_contract"]["science"]["params"]
    assert "gpu_native_reductions" not in frozen, "strict store must not be native"

    # Resume with intent ON: frozen Kappa/mean + GPU would make native
    # effective -> REFUSED EARLY (case B).
    h = _hash_tree(st, exclude=("OWNER.json",))
    out = tmp_path / "out"
    out_before = _hash_tree(out)
    f.zconfig.zegrid_gpu_native_reductions = True
    with pytest.raises(RuntimeError) as ei:
        f.run(out, resume_mode="auto", with_gauge_import=False)
    assert "external_gpu=" in str(ei.value), "refusal must show external_gpu="
    assert _hash_tree(st, exclude=("OWNER.json",)) == h
    assert _hash_tree(out) == out_before, "a refused resume must not write any output"
    boot = zres.ResumeBootstrap.open(st)
    boot.close()
    # Later OFF resume succeeds (the store is still valid strict).
    f.zconfig.zegrid_gpu_native_reductions = False
    r = f.run(out, resume_mode="auto", with_gauge_import=False)
    assert r is not None
    m = _manifest(out)
    assert "zegrid_gpu_native_reductions" not in m


@requires_gpu
def test_oom_no_store_clear_error_no_cpu(tmp_path, monkeypatch):
    """ON without store: persistent GPU OOM -> clear native-mode error, no CPU
    commit (no FITS/science published)."""
    import cupy as _cp
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean"}))
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    z = f.zz.zext
    orig = z.reduce_spooled_extent_block
    seen = []

    def _oom(*a, **k):
        seen.append(k.get("backend"))
        if k.get("backend") == "gpu" and len(seen) > 1:
            raise _cp.cuda.memory.OutOfMemoryError(1, 2)
        return orig(*a, **k)

    monkeypatch.setattr(z, "reduce_spooled_extent_block", _oom)
    f.zconfig.zegrid_gpu_native_reductions = True
    with pytest.raises(f.zz.zext.ExternalGpuDurableContractError) as ei:
        f.run(tmp_path / "out")
    assert "native" in str(ei.value).lower() or "gpu_native" in str(ei.value)
    assert "cpu" not in seen


@requires_gpu
def test_guard_and_rejects_block_exact(tmp_path, monkeypatch):
    """Real ACTIVE run with outliers: ON vs OFF give identical FITS, coverage,
    reject/degenerate/low_n counters and, block by block, the reducer outputs
    (science/valid/surviving/support/masks) — while the native guards actually
    fired (guard_std_columns > 0). From gaps.py/gaps2.py."""
    from astropy.io import fits
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa

    real = sa.MiniTileScienceConfig
    vf = P._varying_fixed

    def _ident(*a, **k):
        g = vf(*a, **k)
        g.coefficients[:, :, 0] = 1.0
        g.coefficients[:, :, 1] = 0.0
        return g

    monkeypatch.setattr(P, "_varying_fixed", _ident)
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean",
                                            "sigma_low": 1.5, "sigma_high": 1.5}))
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    # Outliers: a small high-offset patch on frame 1 + per-frame noise.
    for i, d in enumerate(f.descs):
        with fits.open(d.source_path, mode="update") as h:
            a = np.full(h[0].data.shape, 1000.0, np.float32)
            a[:2] += np.random.default_rng(i).normal(0, 10, a[:2].shape)
            a += 500 * (i == 1)
            h[0].data = a.astype(np.float32)

    z = f.zz.zext
    orig = z._reduce_spooled_payload
    captured = []

    def _spy(*a, **k):
        r = orig(*a, **k)
        captured.append({
            x: (r[x].tobytes() if hasattr(r[x], "tobytes") else r[x])
            for x in ("science", "valid_mask", "surviving", "support_w1",
                      "support_w2", "initial_count", "rejected_count",
                      "low_n_count", "degenerate_count", "tile_iters")
        })
        return r

    monkeypatch.setattr(z, "_reduce_spooled_payload", _spy)
    f.zconfig.zegrid_gpu_native_reductions = False
    r0 = f.run(tmp_path / "off")
    A = list(captured)
    captured.clear()
    f.zconfig.zegrid_gpu_native_reductions = True
    r1 = f.run(tmp_path / "on")
    B = list(captured)
    monkeypatch.setattr(z, "_reduce_spooled_payload", orig)

    assert np.array_equal(fits.getdata(r0), fits.getdata(r1), equal_nan=True)
    cov0 = fits.getdata(Path(r0).with_name("mosaic_grid_coverage.fits"))
    cov1 = fits.getdata(Path(r1).with_name("mosaic_grid_coverage.fits"))
    assert np.array_equal(cov0, cov1, equal_nan=True)
    # Block by block the reducer outputs are identical (native guard is exact).
    assert len(A) == len(B) and A == B
    assert any(x["rejected_count"] > 0 for x in A), "no rejects produced"
    m = _manifest(tmp_path / "on")
    blk = m["zegrid_gpu_native_reductions"]
    assert blk["effective"] is True
    # The native path really ran and the guard actually fired.
    assert blk["counters"]["native_std_columns"] > 0
    assert blk["counters"]["guard_std_columns"] > 0


@requires_gpu
def test_oom_with_store_then_resume_on(tmp_path, monkeypatch):
    """ON with a durable store: a persistent GPU OOM raises (no CPU commit),
    the lock is free, and a later ON resume succeeds with native counters
    limited to the recalculated cells. From gaps.py test_oom_store."""
    import cupy as _cp
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa
    from zemosaic.core.zegrid import run_resume as zres

    real = sa.MiniTileScienceConfig
    monkeypatch.setattr(sa, "MiniTileScienceConfig",
                        lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                            "combine": "mean"}))
    st = tmp_path / "store"
    f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch, durable_store_dir=st)
    monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
    z = f.zz.zext
    orig = z.reduce_spooled_extent_block
    seen = []

    def _oom(*a, **k):
        seen.append(k.get("backend"))
        if len(seen) > 1:
            raise _cp.cuda.memory.OutOfMemoryError(1, 2)
        return orig(*a, **k)

    monkeypatch.setattr(z, "reduce_spooled_extent_block", _oom)
    f.zconfig.zegrid_gpu_native_reductions = True
    with pytest.raises(f.zz.zext.ExternalGpuDurableContractError):
        f.run(tmp_path / "out")
    monkeypatch.setattr(z, "reduce_spooled_extent_block", orig)
    assert seen and set(seen) == {"gpu"}
    boot = zres.ResumeBootstrap.open(st)
    boot.close()
    # ON resume succeeds; counters limited to the recalculated cells.
    # 1 cell was committed before the OOM -> 5 recalculated, 1 restored.
    r = f.run(tmp_path / "out", resume_mode="auto", with_gauge_import=False)
    assert r is not None
    m = _manifest(tmp_path / "out")
    blk = m["zegrid_gpu_native_reductions"]
    assert blk["effective"] is True
    assert blk["cells_covered"] == 5
    assert blk["cells_restored_not_covered"] == 1


# ---------------------------------------------------------------------------
# Pure decisions (function-level, no GPU)
# ---------------------------------------------------------------------------

def test_intent_resolver_off_by_default_and_nonbool():
    assert zz._resolve_gpu_native_reductions(None) is False
    assert zz._resolve_gpu_native_reductions({}) is False
    assert zz._resolve_gpu_native_reductions(
        {"zegrid_gpu_native_reductions": True}) is True
    assert zz._resolve_gpu_native_reductions(
        {"zegrid_gpu_native_reductions": 1}) is False
    from types import SimpleNamespace
    assert zz._resolve_gpu_native_reductions(
        SimpleNamespace(zegrid_gpu_native_reductions=True)) is True


def test_effective_resolution_full_table():
    base = dict(requested=True, scheduler_active=True, effective_backend="gpu",
                external_gpu_admitted=True, prepare_once_enabled=True,
                gauge_effective_global=True, rejection="kappa_sigma",
                combine="mean")
    ok = zz._resolve_gpu_native_reductions_effective(**base)
    assert ok == {"requested": True, "effective": True, "reason": "effective"}
    cases = [
        ("scheduler_not_active", {"scheduler_active": False}, "scheduler_not_active"),
        ("backend_not_gpu", {"effective_backend": "cpu"}, "backend_not_gpu"),
        ("external_gpu_not_admitted", {"external_gpu_admitted": False},
         "external_gpu_not_admitted"),
        ("prepare_once_not_enabled", {"prepare_once_enabled": False},
         "prepare_once_not_enabled"),
        ("gauge_not_global", {"gauge_effective_global": False}, "gauge_not_global"),
        ("rejection_not_kappa_sigma", {"rejection": "winsorized_sigma_clip"},
         "rejection_not_kappa_sigma"),
        ("combine_not_mean", {"combine": "median"}, "combine_not_mean"),
    ]
    for label, overrides, reason in cases:
        res = zz._resolve_gpu_native_reductions_effective(**{**base, **overrides})
        assert res["effective"] is False, label
        assert res["reason"] == reason, label
        assert res["requested"] is True, label
    off = zz._resolve_gpu_native_reductions_effective(
        **{**base, "requested": False})
    assert off == {"requested": False, "effective": False, "reason": "option_off"}


def test_frozen_mode_reader():
    assert zz._resume_native_frozen_mode(None) is None
    assert zz._resume_native_frozen_mode({}) is False
    ident = {"science_contract": {"science": {"params": {
        "gpu_native_reductions": True}}}}
    assert zz._resume_native_frozen_mode(ident) is True
    assert zz._resume_native_frozen_mode(
        {"science_contract": {"science": {"params": {}}}}) is False


def _canvas():
    return __import__("types").SimpleNamespace(
        height=64, width=80, wcs_header="WCSLIB: synthetic", canvas_id="c",
        resolution_deg=0.5)


def _gauge():
    return __import__("types").SimpleNamespace(
        reference_index=0, exclusions=[], coefficients=np.linspace(0.5, 1.5, 4),
        weights=np.ones(4))


def _desc(path):
    return __import__("types").SimpleNamespace(
        frame_id=__import__("types").SimpleNamespace(logical_path=path),
        source_path=str(path))


def _identity(tmp_path, science_config):
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(2):
        p = tmp_path / f"f{i}.fits"
        p.write_bytes((f"frame-{i}-" * 32).encode())
        frames.append(_desc(str(p)))
    bundle = __import__("types").SimpleNamespace(
        layout={"nx": 2, "ny": 1}, cpu_streaming_tile=96, gpu_streaming_tile=None,
        gpu_used=False, gpu_parity_qualified=False, cell_tasks=[], cell_ctxs=[],
        chosen_mode="stream",
        working_set_block={"class": zz.WORKING_SET_RAM_TILE, "tile_size": 96,
                           "column_batch": None},
        tile_px=96, gpu_tile_size=None, per_cell_footprint=0, cpu_fallback_info={},
        cpu_fallback_plan=None, cpu_fallback_tasks=(), cell_reservations={},
        gpu_device_workspace_bytes=None, gpu_tile_trials=[],
        external_gpu=None, external_contract=None, stack_working_set="inmem")
    return zz._r55_build_run_store_identity(
        run_id="run-frozen", descs=frames, canvas=_canvas(), bundle=bundle,
        halo_px=4, halo_provenance={"effective_px": 4, "source": "run_parameter"},
        global_gauge=_gauge(),
        global_frame_ids=[d.frame_id.logical_path for d in frames],
        gauge_mode="per_cell", science_config=science_config,
        workers=2, prefetch_units=None)


def test_run_identity_on_adds_native_key_only(tmp_path):
    """ON identity differs from OFF ONLY by the science key/SHA; the admission
    and backend blocks are unchanged."""
    from types import SimpleNamespace
    sci_off = SimpleNamespace(cell_gauge_mode="per_cell",
                              contract_version="zegrid-science-v1",
                              rejection="sigma", sigma=3.0)
    sci_on = SimpleNamespace(cell_gauge_mode="per_cell",
                             contract_version="zegrid-science-v1",
                             rejection="sigma", sigma=3.0,
                             gpu_native_reductions=True)
    id_off = _identity(tmp_path, sci_off)
    id_on = _identity(tmp_path, sci_on)
    poff = id_off["science_contract"]["science"]["params"]
    pon = id_on["science_contract"]["science"]["params"]
    assert "gpu_native_reductions" not in poff
    assert pon.get("gpu_native_reductions") is True
    assert zz._r55_sha256_json(poff) != zz._r55_sha256_json(pon)
    assert id_off["science_contract"]["backend"] == id_on["science_contract"]["backend"]
    assert id_off["science_contract"]["inputs"] == id_on["science_contract"]["inputs"]


def test_off_identity_sha_matches_base_reference():
    c = C()
    sha = zz._r55_sha256_json(zz._r55_digest_tree(zz._r55_science_config_vars(c)))
    assert sha == "a5747e8f591e8c13e1de85552644c466572b47ab9239db8822b06360970583cd"
    on = zz._r55_sha256_json(zz._r55_digest_tree(
        zz._r55_science_config_vars(C(gpu_native_reductions=True))))
    assert on != sha


def test_manifest_native_block_aggregates_counters_and_restored():
    res = {"requested": True, "effective": True, "reason": "effective"}
    records = [
        {"cell_id": "c1", "storage": {"prepare_once": {"native_reductions": {
            "blocks_covered": 3, "guard_std_columns": 5, "transfer_bytes": 100,
            "native_std_columns": 9, "steps": 4}}}},
        {"cell_id": "c2", "storage": {"prepare_once": {"native_reductions": {
            "blocks_covered": 2, "guard_std_columns": 7, "transfer_bytes": 50}}}},
        # restored cell (not in rebuilt set): historical counters, NOT covered.
        {"cell_id": "c3", "storage": {"prepare_once": {"native_reductions": {
            "blocks_covered": 99, "guard_std_columns": 999}}}},
        {"cell_id": "c4", "storage": {"prepare_once": {}}},
    ]
    block = zz._native_manifest_block(res, records, rebuilt_cell_ids=["c1", "c2"])
    assert block["cells_covered"] == 2
    assert block["blocks_covered"] == 5
    assert block["counters"]["guard_std_columns"] == 12
    assert block["counters"]["transfer_bytes"] == 150
    assert block["cells_restored_not_covered"] == 1
    # Without rebuilt list, every record with counters is counted (fresh run).
    block_all = zz._native_manifest_block(res, records, rebuilt_cell_ids=None)
    assert block_all["cells_covered"] == 3
    assert block_all["blocks_covered"] == 104


@requires_gpu
def test_gauge_import_real_excludes_native(tmp_path, monkeypatch):
    """The REAL precheck_gauge_import / import_gauge_artifact (captured at
    module import, BEFORE the fixture replaces them) accept a native/strict
    cross in BOTH directions (native origin, strict origin) and REFUSE a
    genuine photometric difference (sigma_low) through BOTH functions — like
    gaps.py test_gauge_import. Uses a real store with its gauge.json; no
    manual pop()."""
    import json as _json
    import test_core_zegrid_prepare_once as P
    import zemosaic.core.zegrid.science_adapter as sa
    from zemosaic.core.zegrid import run_resume as zres

    # PRE/IMP are the ORIGINAL functions, captured at module import (the
    # _e2e_multi_cell_fixture monkeypatches zart.precheck_gauge_import and
    # zart.import_gauge_artifact; we must test the REAL ones, like gaps.py).
    from zemosaic.core.zegrid import run_artifacts as zart
    PRE, IMP = zart.precheck_gauge_import, zart.import_gauge_artifact
    assert PRE is not None and IMP is not None

    real = sa.MiniTileScienceConfig

    for origin_native in (True, False):
        st = tmp_path / f"store_{origin_native}"
        monkeypatch.setattr(sa, "MiniTileScienceConfig",
                            lambda **k: real(**{**k, "rejection": "kappa_sigma",
                                                "combine": "mean"}))
        f = P._e2e_multi_cell_fixture(tmp_path, monkeypatch, durable_store_dir=st)
        monkeypatch.setattr(sa, "MiniTileScienceConfig", real)
        zz = f.zz
        orig = zz._run_cell_external
        calls = []

        def _stop(*a, **k):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError("arret test")
            return orig(*a, **k)

        monkeypatch.setattr(zz, "_run_cell_external", _stop)
        # First pass: NATIVE or STRICT origin store with a gauge.json artifact.
        f.zconfig.zegrid_gpu_native_reductions = origin_native
        with pytest.raises(RuntimeError, match="arret test"):
            f.run(tmp_path / f"out_{origin_native}")
        monkeypatch.setattr(zz, "_run_cell_external", orig)

        rj = next(st.rglob("run.json"))
        ident = _json.loads(rj.read_text())
        gauges = [p for p in st.rglob("*") if p.is_file() and "gauge" in p.name.lower()]
        assert gauges, "no gauge artifact produced"
        c = ident["science_contract"]
        assert c["science"]["params"]["rejection"] == "kappa_sigma"
        assert bool(c["science"]["params"].get("gpu_native_reductions")) is origin_native
        # The OTHER side (cross intent): drop the native key if the origin is
        # native, ADD it if the origin is strict.
        cur = dict(c["science"]["params"])
        cur.pop("gpu_native_reductions", None)
        if not origin_native:
            cur["gpu_native_reductions"] = True
        kw = dict(
            origin_identity=ident,
            origin_run_json_path=str(rj),
            expected_frame_ids=[r["frame_id"] for r in c["inputs"]["frames"]],
            expected_canvas=c["canvas"],
            expected_mode="global",
        )
        for lab, params in (("cross", cur), ("sigma_diff", {**cur, "sigma_low": 9.0})):
            for name, fn, extra in (
                ("precheck", PRE, {}),
                ("import", IMP, {"expected_frame_rows": c["inputs"]["frames"]}),
            ):
                if lab == "cross":
                    # Native/execution-flag difference only -> ACCEPTED (like
                    # backend), in both origin directions.
                    fn(str(gauges[0]), expected_science_params=params, **kw, **extra)
                else:
                    # Genuine photometric difference -> refused by the REAL
                    # function (both precheck and import).
                    with pytest.raises(Exception) as ei:
                        fn(str(gauges[0]), expected_science_params=params, **kw, **extra)
                    assert "sigma_low" in str(ei.value) or "differ" in str(ei.value).lower()


def test_off_identity_matches_base_reference():
    """The FULL OFF science contract (via _r55_build_run_store_identity, with
    FIXED frame ids and no tmp path) equals a FIXED reference captured by
    running base-58d86e8 with the same inputs. No dependency on any path
    outside the repo; the reference (params + sha256) is embedded. This
    replaces the base-identity-subprocess test and complements
    test_off_identity_sha_matches_base_reference (which only checks the SHA of
    vars(C())).

    The SHA of the COMPLETE science_contract (inputs, canvas, grid, halo,
    memberships, gauge, science, dtypes, backend) is pinned too. To regenerate
    it, run the body of this test up to ``ident`` against a checkout of
    58d86e8 and print ``zz._r55_sha256_json(ident["science_contract"])``.
    """
    import types as _types
    import numpy as _np

    canvas = _types.SimpleNamespace(height=64, width=80,
                                    wcs_header="WCSLIB: synthetic",
                                    canvas_id="c", resolution_deg=0.5)
    gauge = _types.SimpleNamespace(reference_index=0, exclusions=[],
                                   coefficients=_np.linspace(0.5, 1.5, 4),
                                   weights=_np.ones(4))

    frames = []
    for i in range(2):
        pid = f"frame-{i}"
        frames.append(_types.SimpleNamespace(
            frame_id=_types.SimpleNamespace(logical_path=pid),
            source_path=f"/tmp/{pid}.fits"))
    # Precomputed content rows with FIXED frame ids (no path enters them). The
    # science contract depends only on the content digests/order/role, which are
    # fixed below; source_path is never read because frame_rows is supplied.
    rows = [
        {"frame_id": f"frame-{i}",
         "content_sha256": "ab" * 32,
         "nbytes": 16,
         "order": i,
         "role": "light"}
        for i in range(2)
    ]
    bundle = _types.SimpleNamespace(
        layout={"nx": 2, "ny": 1}, cpu_streaming_tile=96, gpu_streaming_tile=None,
        gpu_used=False, gpu_parity_qualified=False, cell_tasks=[], cell_ctxs=[],
        chosen_mode="stream",
        working_set_block={"class": zz.WORKING_SET_RAM_TILE, "tile_size": 96,
                           "column_batch": None},
        tile_px=96, gpu_tile_size=None, per_cell_footprint=0, cpu_fallback_info={},
        cpu_fallback_plan=None, cpu_fallback_tasks=(), cell_reservations={},
        gpu_device_workspace_bytes=None, gpu_tile_trials=[],
        external_gpu=None, external_contract=None, stack_working_set="inmem")
    ident = zz._r55_build_run_store_identity(
        run_id="run-frozen", descs=frames, canvas=canvas, bundle=bundle,
        halo_px=4, halo_provenance={"effective_px": 4, "source": "run_parameter"},
        global_gauge=gauge, global_frame_ids=["frame-0", "frame-1"],
        gauge_mode="per_cell", science_config=C(), workers=2,
        prefetch_units=None, frame_rows=rows)
    sci = zz._r55_digest_tree(ident["science_contract"]["science"])
    # FIXED reference captured by running base-58d86e8 (OFF) with the same
    # inputs: the params are fully determined by MiniTileScienceConfig() and
    # the sha256 is the base-58d86e8 OFF identity (a5747e8f...).
    assert sci["params"] == {
        "backend": "cpu", "cell_gauge_mode": "auto", "combine": "mean",
        "equalize_rgb": False, "normalization": "linear_fit",
        "reference_index": None, "rejection": "kappa_sigma",
        "sigma_high": 3.0, "sigma_low": 3.0, "taper": "footprint",
        "taper_floor": 0.0, "taper_px": 8.0, "weighting": "noise_variance",
        "winsor_limit_high": 0.05, "winsor_limit_low": 0.05,
    }
    assert sci["contract_version"] == "zegrid-science-v1"
    assert sci["sha256"] == "a5747e8f591e8c13e1de85552644c466572b47ab9239db8822b06360970583cd"
    # COMPLETE contract, captured by executing 58d86e8 with these exact inputs.
    assert zz._r55_sha256_json(ident["science_contract"]) == (
        "d230644edef92373bd48ca3aee3bbda23b6e5b672584bed4fb9fed482d825a08"
    )
