"""ZM-550-PS-FLAG — temporary PowerShell-session env activation of the
ZeGrid photometric strategy.

Three real checks (no mocked engine, no ZeAlfie install dependency, no Windows
dependency, no personal files):

* ``test_env_precedence_and_no_leak`` — the env helper is read on EVERY call
  (absent / empty / whitespace keep the config value; non-blank values are
  normalised through the shared run-policy validator, env beats config, and
  deleting the variable in the same process returns to the config value).
* ``test_invalid_strategy_env_refused`` — an invalid env value is an explicit
  ``ValueError`` naming the variable and the accepted values (no fallback); the
  refusal happens before any work in ``run_zegrid_mode`` and an invalid zconfig
  strategy is still refused first (never masked by the env var).
* ``test_env_subprocess_matches_config`` — real Python children launched like a
  ZeAlfie instance (inherited env) reproduce, for both plan strategies, the
  exact same plan SHA-256 and science/coverage pixels as the same run driven by
  the config key alone; the source is logged; env=legacy is honoured and leaves
  no persistent effect.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from zemosaic import zemosaic_zegrid_mode as zz

ENV_VAR = zz._PHOTOMETRIC_STRATEGY_ENV
REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(autouse=True)
def _isolate_photometric_env(monkeypatch):
    """Protect every test from a session-inherited override flag."""
    monkeypatch.delenv(ENV_VAR, raising=False)


def _load_runtime_fixture_module():
    """Load the sibling runtime test module read-only for its TAN corpus."""
    path = Path(__file__).with_name("test_core_zegrid_photometric_runtime.py")
    spec = importlib.util.spec_from_file_location(
        "_zm550_photometric_runtime_fixtures", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _child_zconfig(*, strategy=None, layout="1x1", gauge="global"):
    values = dict(
        zegrid_layout=layout,
        zegrid_cell_gauge_mode=gauge,
        zegrid_sip_mode="keep",
        temporary_work_dir="",
        zegrid_scheduler_mode="legacy",
    )
    if strategy is not None:
        values["zegrid_photometric_strategy"] = strategy
    return SimpleNamespace(**values)


# ---------------------------------------------------------------------------
# 1. Precedence, normalisation and no leak across invocations
# ---------------------------------------------------------------------------

def test_env_precedence_and_no_leak(monkeypatch):
    # Absent variable keeps the config value, source flag False.
    assert zz._resolve_photometric_strategy_env("legacy") == ("legacy", False)
    assert zz._resolve_photometric_strategy_env("global_graph") == (
        "global_graph",
        False,
    )

    # Empty and whitespace-only are treated as absent.
    for blank in ("", "   ", "\t\n "):
        monkeypatch.setenv(ENV_VAR, blank)
        assert zz._resolve_photometric_strategy_env("hybrid_two_pass") == (
            "hybrid_two_pass",
            False,
        )
        assert zz._resolve_photometric_strategy_env("legacy") == ("legacy", False)

    # Non-blank values are normalised exactly like the config key.
    for raw, token in (
        ("Hybrid_Two_Pass", "hybrid_two_pass"),
        ("  global_graph  ", "global_graph"),
        ("LEGACY", "legacy"),
        (" hybrid_TWO_pass ", "hybrid_two_pass"),
    ):
        monkeypatch.setenv(ENV_VAR, raw)
        assert zz._resolve_photometric_strategy_env("legacy") == (token, True)
        # The helper never rewrites the environment.
        assert os.environ[ENV_VAR] == raw

    # Env beats config in both semantic directions.
    monkeypatch.setenv(ENV_VAR, "hybrid_two_pass")
    assert zz._resolve_photometric_strategy_env("global_graph") == (
        "hybrid_two_pass",
        True,
    )
    monkeypatch.setenv(ENV_VAR, "legacy")
    assert zz._resolve_photometric_strategy_env("global_graph") == ("legacy", True)

    # Removal in the SAME process immediately restores the config value: the
    # variable is read on every invocation (no import-time caching).
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert zz._resolve_photometric_strategy_env("global_graph") == (
        "global_graph",
        False,
    )
    monkeypatch.setenv(ENV_VAR, "global_graph")
    assert zz._resolve_photometric_strategy_env("legacy") == (
        "global_graph",
        True,
    )
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert zz._resolve_photometric_strategy_env("hybrid_two_pass") == (
        "hybrid_two_pass",
        False,
    )


# ---------------------------------------------------------------------------
# 2. Invalid env refused loudly; config errors never masked
# ---------------------------------------------------------------------------

def test_invalid_strategy_env_refused(tmp_path, monkeypatch):
    # Helper: explicit ValueError naming variable + accepted values, no fallback.
    for bad in ("not_a_strategy", "global", "hybrid", "global_graph_v2"):
        monkeypatch.setenv(ENV_VAR, bad)
        with pytest.raises(ValueError) as excinfo:
            zz._resolve_photometric_strategy_env("legacy")
        message = str(excinfo.value)
        assert ENV_VAR in message
        for accepted in ("legacy", "global_graph", "hybrid_two_pass"):
            assert accepted in message
        assert bad in message

    # run_zegrid_mode: refused BEFORE any work (no input scan, no output dir).
    monkeypatch.setenv(ENV_VAR, "not_a_strategy")
    inp = tmp_path / "does-not-exist"
    out = tmp_path / "out-refused"
    logs: list[str] = []
    with pytest.raises(ValueError) as excinfo:
        zz.run_zegrid_mode(
            str(inp),
            str(out),
            progress_callback=lambda *a, **k: logs.append(str(a[0]) if a else ""),
            zconfig=_child_zconfig(strategy="legacy"),
            use_gpu=False,
            workers=1,
            zegrid_halo_px=16,
            zegrid_halo_px_user_selected=True,
            stack_norm_method="sky_mean",
        )
    assert ENV_VAR in str(excinfo.value)
    assert not out.exists(), "refusal must happen before any output is created"
    assert not any("ZeGrid engine activated" in line for line in logs)

    # Invalid zconfig is refused FIRST, never masked by a valid env override.
    monkeypatch.setenv(ENV_VAR, "global_graph")
    out_bad_config = tmp_path / "out-bad-config"
    with pytest.raises(ValueError) as excinfo:
        zz.run_zegrid_mode(
            str(inp),
            str(out_bad_config),
            zconfig=_child_zconfig(strategy="bad_config_strategy"),
            use_gpu=False,
            workers=1,
            zegrid_halo_px=16,
            zegrid_halo_px_user_selected=True,
            stack_norm_method="sky_mean",
        )
    message = str(excinfo.value)
    assert "zegrid_photometric_strategy" in message
    assert ENV_VAR not in message
    assert not out_bad_config.exists()


# ---------------------------------------------------------------------------
# 3. Real child processes: env override == config key, legacy leaves no trace
# ---------------------------------------------------------------------------

_CHILD_SCRIPT = r'''
import json
import sys
from pathlib import Path
from types import SimpleNamespace

repo = Path(sys.argv[1])
inp, out, layout, strategy = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
sys.path.insert(0, str(repo / "src"))

from zemosaic import zemosaic_zegrid_mode as zz

zz.available_memory_bytes = lambda: 4 * 2 ** 30

logs = []


def _callback(*args, **kwargs):
    logs.append(str(args[0]) if args else "")


values = dict(
    zegrid_layout=layout,
    zegrid_cell_gauge_mode="global",
    zegrid_sip_mode="keep",
    temporary_work_dir="",
    zegrid_scheduler_mode="legacy",
)
if strategy != "__absent__":
    values["zegrid_photometric_strategy"] = strategy

zz.run_zegrid_mode(
    inp,
    out,
    progress_callback=_callback,
    zconfig=SimpleNamespace(**values),
    use_gpu=False,
    workers=1,
    zegrid_halo_px=16,
    zegrid_halo_px_user_selected=True,
    stack_norm_method="sky_mean",
)
print("ZM550_CHILD:" + json.dumps({"logs": logs}))
'''


def _run_child(tmp_path, script, inp, out, *, strategy, env_strategy=None):
    env = os.environ.copy()
    env.pop(ENV_VAR, None)
    if env_strategy is not None:
        env[ENV_VAR] = env_strategy
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            str(REPO_ROOT),
            str(inp),
            str(out),
            "1x1",
            strategy if strategy is not None else "__absent__",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, (
        f"child failed (rc={completed.returncode})\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    payload = next(
        line.split("ZM550_CHILD:", 1)[1]
        for line in completed.stdout.splitlines()
        if line.startswith("ZM550_CHILD:")
    )
    return json.loads(payload)["logs"]


def _manifest(out: Path) -> dict:
    return json.loads((out / "zegrid_manifest.json").read_text(encoding="utf-8"))


def test_env_subprocess_matches_config(tmp_path):
    fixture_module = _load_runtime_fixture_module()
    inp = fixture_module._make_tan_rgb_corpus(tmp_path / "in")
    script = tmp_path / "child_run.py"
    script.write_text(_CHILD_SCRIPT, encoding="utf-8")

    for token in ("global_graph", "hybrid_two_pass"):
        out_env = tmp_path / f"out-env-{token}"
        logs_env = _run_child(
            tmp_path, script, inp, out_env, strategy=None, env_strategy=token
        )
        out_key = tmp_path / f"out-key-{token}"
        logs_key = _run_child(tmp_path, script, inp, out_key, strategy=token)

        # Source line only on the env-driven run, naming variable + token.
        env_lines = [l for l in logs_env if ENV_VAR in l]
        assert any(token in l and "OVERRIDE" in l for l in env_lines), env_lines
        assert not any(ENV_VAR in l for l in logs_key)

        man_env = _manifest(out_env)
        man_key = _manifest(out_key)
        plan_env = man_env["photometric_plan"]
        plan_key = man_key["photometric_plan"]
        assert plan_env["strategy"] == token
        assert plan_key["strategy"] == token
        assert plan_env["origin"] == plan_key["origin"] == "computed"
        assert plan_env["plan_sha256"] == plan_key["plan_sha256"]
        assert man_env["photometric_gauge"]["mode"] == "global"

        assert np.array_equal(
            fits.getdata(out_env / "mosaic_grid.fits"),
            fits.getdata(out_key / "mosaic_grid.fits"),
        ), "science must be pixel-identical between env and config key"
        assert np.array_equal(
            fits.getdata(out_env / "mosaic_grid_coverage.fits"),
            fits.getdata(out_key / "mosaic_grid_coverage.fits"),
        ), "coverage must be pixel-identical between env and config key"

    # env=legacy is honoured and leaves NO persistent effect: after the child
    # exits, a fresh child without any env var or strategy key returns to the
    # exact default legacy run (same science, no plan artifact).
    out_env_legacy = tmp_path / "out-env-legacy"
    logs_legacy = _run_child(
        tmp_path, script, inp, out_env_legacy, strategy=None, env_strategy="legacy"
    )
    assert any(
        ENV_VAR in l and "legacy" in l and "OVERRIDE" in l for l in logs_legacy
    ), logs_legacy
    man_legacy = _manifest(out_env_legacy)
    assert "photometric_plan" not in man_legacy
    assert not (out_env_legacy / "photometric_plan.json").exists()

    out_clean = tmp_path / "out-clean-legacy"
    logs_clean = _run_child(tmp_path, script, inp, out_clean, strategy=None)
    assert not any(ENV_VAR in l for l in logs_clean)
    man_clean = _manifest(out_clean)
    assert "photometric_plan" not in man_clean
    assert np.array_equal(
        fits.getdata(out_env_legacy / "mosaic_grid.fits"),
        fits.getdata(out_clean / "mosaic_grid.fits"),
    )
    assert np.array_equal(
        fits.getdata(out_env_legacy / "mosaic_grid_coverage.fits"),
        fits.getdata(out_clean / "mosaic_grid_coverage.fits"),
    )
    # Parent environment was never mutated by the children.
    assert ENV_VAR not in os.environ
