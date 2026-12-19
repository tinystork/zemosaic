"""Explicit integrity requests must never run the unverified legacy path."""
from types import SimpleNamespace

import pytest

from test_core_zegrid_prepare_once import (
    _m45_wire, _m45_wire_selection, _make_provider, _resources, _varying_fixed,
)
from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import external_stream as zext

WINDOW = 8 * 1024**2


@pytest.mark.parametrize("kwargs,reason", [
    ({"frozen_admission": {"backend": "cpu"}}, "frozen_resume_stays_legacy_external"),
    ({"restored_geometry": (object(), {}, {})}, "restored_geometry_stays_legacy_external"),
    ({"checkpoint_run_id": "existing"}, "durable_resume_run_stays_legacy_external"),
    ({"gauge_mode": "per_cell"}, "per_cell_gauge_conservative_legacy_fallback"),
])
def test_verified_selection_refuses_legacy(tmp_path, monkeypatch, kwargs, reason):
    monkeypatch.setattr(zz, "_STACK_STORAGE_PROFILE", "bounded")
    sel = _m45_wire_selection(tmp_path)
    legacy = _m45_wire(dict(sel), output_dir=tmp_path, **kwargs)
    assert legacy["prepare_once"]["reason"] == reason
    with pytest.raises(RuntimeError, match="verified A1.*" + reason):
        _m45_wire(sel, output_dir=tmp_path, verified_write_window_bytes=WINDOW,
                  **kwargs)
    assert sel["prepare_once"]["options"] is None
    assert sel["prepare_once"]["enabled"] is False


@pytest.mark.parametrize("gauge,rows,reason", [
    ("per_cell", None, "per_cell_gauge_legacy_fallback"),
    ("global", 2, "prepare_once_checkpoint_unsupported"),
])
def test_verified_execution_never_streams(tmp_path, monkeypatch, gauge, rows, reason):
    n, h, w, c = 8, 5, 6, 1
    fixed = _varying_fixed(n, c, seed=73)
    config = SimpleNamespace(
        normalization="none", weighting="none",
        rejection="winsorized_sigma_clip", combine="median",
        reference_index=0, taper="footprint", taper_px=1.0,
        taper_floor=0.0, backend="cpu", equalize_rgb=False,
        sigma_low=3.0, sigma_high=3.0,
        winsor_limit_low=0.2, winsor_limit_high=0.2, max_iters=1,
    )
    patch = SimpleNamespace(patch=SimpleNamespace(height=h, width=w), halo_px=2)
    monkeypatch.setattr(zz, "_make_cell_provider",
                        lambda *a, **kw: _make_provider(n, h, w, c))
    monkeypatch.setattr(zext, "run_cell_streaming_external",
                        lambda *a, **kw: pytest.fail("unverified streaming reached"))
    cp = tmp_path / "checkpoints"
    spool = tmp_path / "spool"
    spool.mkdir()
    with pytest.raises(RuntimeError, match="verified A1.*" + reason) as error:
        zz._run_cell_external(
            tmp_path / "cache", patch, config, None,
            tile_size=2, column_batch=3, spool_root=str(spool),
            fixed=fixed, storage_info={}, storage_profile="bounded",
            cell_id="cell", attempt_id="verified", required_free_bytes=0,
            checkpoint_root=str(cp), checkpoint_source_digest="e" * 64,
            prepare_once_options={
                "ram_budget_bytes": 512 * 1024**2, "free_disk_bytes": 64 * 1024**2,
                "reduction_block": 2, "max_extent_rows": rows, "producers": 1,
                "checkpoint_tile_size": 2, "preparation_resources": _resources(h, w),
                "verify_spool_payload": True, "write_window_bytes": WINDOW,
                "planned_proof_bytes": 65536 + n + 32 * n * 9,
            }, gauge_mode=gauge,
        )
    if rows:
        assert isinstance(error.value.__cause__, zext.PrepareOnceCheckpointUnsupported)
    assert not any(p.is_file() for p in cp.rglob("*"))
    assert not any(p.is_file() for p in spool.rglob("*"))


def test_verified_selection_requires_bounded_storage(tmp_path, monkeypatch):
    sel = _m45_wire_selection(tmp_path)
    monkeypatch.setattr(zz.zsp, "is_bounded", lambda profile: False)

    # The default policy may still select the historical streaming route.
    res = _m45_wire(dict(sel), output_dir=tmp_path)
    po = res["prepare_once"]
    assert po["enabled"] is False
    assert po["options"] is None
    assert po["reason"] == "bounded_storage_required_for_a1"

    # An explicit integrity request must refuse that same route.
    refused = dict(sel)
    with pytest.raises(
        RuntimeError, match="verified A1.*bounded_storage_required_for_a1"
    ):
        _m45_wire(refused, output_dir=tmp_path, verified_write_window_bytes=WINDOW)
    assert refused["prepare_once"]["options"] is None
    assert refused["prepare_once"]["enabled"] is False
    assert refused["prepare_once"]["reason"] == "bounded_storage_required_for_a1"
