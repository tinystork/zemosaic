"""RAM-01c: the optional W2 proof table is part of A1's HOST grant."""
import pytest

from test_core_zegrid_prepare_once import (
    _m45_wire, _m45_wire_selection, _e2e_multi_cell_fixture,
    _mock_numpy_gpu_backend, _run_cpu_reference, _assert_mosaic_fits_bit_equal,
)
from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import external_stream as zext

WINDOW = 8 * 1024**2


@pytest.mark.parametrize("cpus", [1, 4])
def test_charge_exactly_once_and_preserve_default(tmp_path, monkeypatch, cpus):
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: True)
    def select(**kw):
        return _m45_wire(_m45_wire_selection(tmp_path), output_dir=tmp_path,
                         cpu_count=cpus, **kw)

    base = select()
    assert base == select(verified_write_window_bytes=None)
    assert "verify_spool_payload" not in base["prepare_once"]["options"]
    got = select(verified_write_window_bytes=WINDOW)
    opts = got["prepare_once"]["options"]
    assert opts["verify_spool_payload"] is True
    assert opts["write_window_bytes"] == WINDOW
    # 8 contributions, 9 blocks (6x6 at tile 2), one validity byte/frame.
    charge = 32 * 8 * 9 + 8 + 65536
    assert opts["planned_proof_bytes"] == charge
    assert got["phase_budget_bytes"] == base["phase_budget_bytes"]
    assert got["column_batch"] == base["column_batch"]
    assert got["disk_envelope_bytes"] == base["disk_envelope_bytes"]
    assert opts["producers"] == (1 if cpus == 1 else 2)
    for key in ("planned_serial_ram_bytes", "planned_two_producer_ram_bytes",
                "planned_host_peak_bytes", "ram_budget_bytes"):
        assert opts[key] == base["prepare_once"]["options"][key] + charge
    assert got["host_components"]["peak_bytes"] == opts["ram_budget_bytes"]
    assert got["host_peak_bytes"] == opts["ram_budget_bytes"] <= got["phase_budget_bytes"]


def test_r55_reprices_before_dispatch_under_pressure(tmp_path, monkeypatch):
    root = tmp_path / "run"
    fx = _e2e_multi_cell_fixture(root, monkeypatch, durable_store_dir=root / "store")
    _mock_numpy_gpu_backend(monkeypatch, fx)
    select = zz._wire_prepare_once_external_selection
    run = zext.run_cell_prepare_once_external
    observed = []

    def opt_in(*a, **kw):
        # Enable only at planner entry. No budget override or runtime injection.
        return select(*a, verified_write_window_bytes=WINDOW, **kw)

    def capture(*a, **kw):
        assert kw["verify_spool_payload"] is True
        result = run(*a, **kw)
        info = kw["prepare_once_out"]
        assert info["payload_proofs"]["verified_blocks"] == info["reduction_blocks"] > 0
        assert info["effective_host_peak_bytes"] <= kw["ram_budget_bytes"]
        observed.append((kw["column_batch"], kw["ram_budget_bytes"]))
        if len(observed) == 1:
            monkeypatch.setattr(zz, "available_memory_bytes", lambda: 320 * 1024**2)
        return result

    with monkeypatch.context() as m:
        m.setattr(zz, "_wire_prepare_once_external_selection", opt_in)
        m.setattr(zext, "run_cell_prepare_once_external", capture)
        result = fx.run()
    assert len(observed) == 6
    assert observed[0][0] == 414
    assert all(0 < batch <= 362 for batch, _ in observed[1:])
    assert observed[2][0] < 362 or observed[2][1] >= 151662552
    _assert_mosaic_fits_bit_equal(result, _run_cpu_reference(tmp_path, monkeypatch))


def test_verified_a1_phase_budget_exact_and_one_byte_short(tmp_path, monkeypatch):
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    monkeypatch.setattr(zz, "_tile_checkpoints_requested", lambda: True)
    sel = _m45_wire_selection(tmp_path)

    def run(budget):
        return _m45_wire(dict(sel, phase_budget_bytes=budget), cpu_count=1,
                         output_dir=tmp_path, verified_write_window_bytes=WINDOW)

    # Derive the uncached serial peak without mocking the admission decision.
    cached = run(sel["phase_budget_bytes"])
    assert cached["prepare_once"]["options"]["planned_cache_active"] is True
    nocache = run(cached["host_peak_bytes"])
    assert nocache["prepare_once"]["options"]["planned_cache_active"] is False
    ceiling = nocache["host_peak_bytes"]
    exact = run(ceiling)
    assert exact["prepare_once"]["enabled"] is True
    opts = exact["prepare_once"]["options"]
    assert opts["planned_cache_active"] is False
    assert opts["verify_spool_payload"] is True
    assert opts["write_window_bytes"] == WINDOW
    plan = exact["prepare_once"]["plan"]
    proof = zext.prepare_once_proof_bytes(plan["extents"], 8, 3, WINDOW)
    assert opts["planned_proof_bytes"] == proof > 0
    assert ceiling == plan["ram"]["peak_bytes"] + proof
    assert exact["host_peak_bytes"] == opts["ram_budget_bytes"] == ceiling
    assert exact["phase_budget_bytes"] == ceiling

    ref = dict(sel, phase_budget_bytes=ceiling - 1)
    with pytest.raises(RuntimeError, match="verified A1.*a1_host_peak_exceeds_external_phase_budget"):
        _m45_wire(ref, cpu_count=1, output_dir=tmp_path,
                  verified_write_window_bytes=WINDOW)
    assert ref["phase_budget_bytes"] == ceiling - 1
    assert ref["prepare_once"]["enabled"] is False
    assert ref["prepare_once"]["reason"] == "a1_host_peak_exceeds_external_phase_budget"
    assert ref["prepare_once"]["options"] is None
    assert ref["host_peak_bytes"] == sel["host_peak_bytes"]
