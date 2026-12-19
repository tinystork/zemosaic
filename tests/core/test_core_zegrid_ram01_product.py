"""RAM-01 beta: no opt-in injection in the product-path test."""
import json
from pathlib import Path

import pytest

from test_core_zegrid_prepare_once import (
    _e2e_multi_cell_fixture, _m45_wire, _m45_wire_selection,
    _mock_numpy_gpu_backend, _run_cpu_reference, _assert_mosaic_fits_bit_equal,
)
from zemosaic import zemosaic_zegrid_mode as zz


@pytest.mark.parametrize("h,w", [(531, 533), (1302, 777)])
def test_window_covers_worst_contribution_without_scaling_with_n(h, w):
    frame = h * w * (3 + 1) * 4
    assert zz._a1_write_window_bytes((h, w), 3) == max(8 * 1024**2, frame)


def test_auto_scope_preserves_legacy_and_no_checkpoint_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: True)
    base = _m45_wire_selection(tmp_path)

    def select(**kw):
        return _m45_wire(dict(base), auto_verify_durable=True, **kw)["prepare_once"]

    for args in ({"gauge_mode": "per_cell"}, {"frozen_admission": {"backend": "gpu"}},
                 {"checkpoint_run_id": "legacy"}):
        assert select(output_dir=tmp_path, **args)["options"] is None
    assert "verify_spool_payload" not in select()["options"]
    assert "verify_spool_payload" not in select(output_dir=tmp_path, gauge_mode="auto")["options"]
    assert select(output_dir=tmp_path)["options"]["verify_spool_payload"] is True
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: False)
    assert "verify_spool_payload" not in select(output_dir=tmp_path)["options"]


def test_product_auto_verified_durable_gpu_and_phase_metrics(tmp_path, monkeypatch):
    root = tmp_path / "run"
    fx = _e2e_multi_cell_fixture(root, monkeypatch, durable_store_dir=root / "store")
    _mock_numpy_gpu_backend(monkeypatch, fx)
    result = fx.run()
    out = Path(result).parent
    manifest = json.loads((out / "zegrid_manifest.json").read_text(encoding="utf8"))
    cells = [c for c in manifest["cells"] if c["status"] == "complete"]
    assert len(cells) == 6
    for cell in cells:
        assert cell["backend_used"] == "gpu"
        storage = cell["storage"]
        po = storage["prepare_once"]
        proof = po["payload_proofs"]
        assert proof["window_bytes"] == 8 * 1024**2
        assert proof["recorded_frames"] == po["preparations"] > 0
        assert proof["verified_blocks"] == po["reduction_blocks"] > 0
        assert proof["record_s"] > 0 and proof["verify_s"] > 0
        assert {"write", "reduce"} <= cell["memory_peak"]["phases"].keys()
    lines = (out / "zegrid_run.log").read_text(encoding="utf8").splitlines()
    assert any("RAM-01 PLAN" in line for line in lines)
    summaries = [line for line in lines if "RAM-01 CELL" in line]
    for cell in cells:
        window = cell["storage"]["prepare_once"]["read_window"]
        assert window["target_bytes"] == 4 * 1024**3
        assert window["max_band_group_bytes"] > 0
        assert window["recycle_events"] == window["pressure_triggers"] + window["row_triggers"]
        assert window["close_failures"] == window["reopen_failures"] == 0
        marker = f"RAM-02 CELL {cell['cell_id']} "
        expected = (
            f"target_bytes={window['target_bytes']} "
            f"max_band_group_bytes={window['max_band_group_bytes']} "
            f"row_triggers={window['row_triggers']} "
            f"pressure_triggers={window['pressure_triggers']} "
            f"reopens={window['recycle_events']} "
            f"close_failures=0 reopen_failures=0 "
            f"recycle_s={window['recycle_seconds_total']:.6f}"
        )
        assert any(marker + expected in line for line in lines)
        assert any(cell["cell_id"] in line and "write_rss_mib=" in line
                   and "reduce_rss_mib=" in line and "verify_s=" in line
                   and "reused=" in line for line in summaries)
    _assert_mosaic_fits_bit_equal(result, _run_cpu_reference(tmp_path, monkeypatch))


def test_ram01_gpu_a1_frozen_admission_auto_verify_durable(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: True)
    base = _m45_wire_selection(tmp_path)

    sel = _m45_wire(
        dict(base),
        auto_verify_durable=True,
        output_dir=tmp_path,
        cpu_count=1,
        frozen_admission={
            "backend": "gpu",
            "working_set": {
                "prepare_once_enabled": True,
                "checkpoint_tile_size": 2,
            },
        },
        restored_geometry=(object(), {}, {}),
        checkpoint_run_id="existing",
    )
    sel_no_durable = _m45_wire(
        dict(base),
        auto_verify_durable=False,
        output_dir=tmp_path,
        cpu_count=1,
        frozen_admission={
            "backend": "gpu",
            "working_set": {
                "prepare_once_enabled": True,
                "checkpoint_tile_size": 2,
            },
        },
        restored_geometry=(object(), {}, {}),
        checkpoint_run_id="existing",
    )

    opts = sel["prepare_once"]["options"]
    assert opts["verify_spool_payload"] is True
    assert opts["planned_proof_bytes"] == 67848
    assert opts["checkpoint_tile_size"] == 2
    assert (
        opts["planned_host_peak_bytes"]
        == opts["ram_budget_bytes"]
        == sel["host_peak_bytes"]
        <= sel["phase_budget_bytes"]
    )
    assert sel["host_peak_bytes"] - sel_no_durable["host_peak_bytes"] == 67848
    assert sel["tile"] == base["tile"]
    assert sel["column_batch"] == base["column_batch"]
