"""A1 read-window rotation: only between real work, never split the stack."""
import pytest

from test_core_zegrid_a1_r2_integration import _flip, _run
from zemosaic.core.zegrid import external_stream as ext


SHAPE = (8, 71, 130, 3)
BYTES = 8 * 71 * 130 * 16
ARGS = dict(shape=SHAPE, reduction_block=(64, 64), column_batch=64)
FIELDS = ("science", "estimator_weight_sum", "valid_mask", "surviving_sample_count",
          "support_w1", "support_w2", "n_eff_support")


def _cp(root):
    root.mkdir()
    return dict(**ARGS, checkpoint_root=str(root), checkpoint_run_id="ram02",
                checkpoint_source_digest="d" * 64, checkpoint_tile_size=64,
                checkpoint_column_batch=64, checkpoint_policy="recompute_corrupt")


@pytest.mark.parametrize("producers", [1, 2])
def test_rotate_between_rows_exact_limit_and_seven_planes(tmp_path, monkeypatch, producers):
    monkeypatch.setattr(ext, "READ_WINDOW_TARGET_BYTES", BYTES)
    info, base = _run(tmp_path/"base", producers=producers, **ARGS)
    assert info["read_window"]["row_triggers"] == 0
    assert info["read_window"]["max_band_group_bytes"] == BYTES
    monkeypatch.setattr(ext, "READ_WINDOW_TARGET_BYTES", BYTES - 1)
    info, result = _run(tmp_path/"tight", producers=producers, **ARGS)
    stats = info["read_window"]
    assert stats["row_triggers"] == stats["recycle_events"] == 1
    assert stats["pressure_triggers"] == stats["reopen_failures"] == 0
    assert stats["max_band_group_bytes"] == 8 * 64 * 130 * 16
    assert info["payload_proofs"]["verified_blocks"] == 6
    for f in FIELDS:
        assert getattr(base, f).tobytes() == getattr(result, f).tobytes()
    legacy, _ = _run(tmp_path/"legacy", verify=None, write_window_bytes=None, **ARGS)
    assert "read_window" not in legacy


def test_reused_tiles_do_not_charge_the_read_window(tmp_path, monkeypatch):
    args = _cp(tmp_path/"cp")
    monkeypatch.setattr(ext, "READ_WINDOW_TARGET_BYTES", 1)
    reduce = ext.reduce_spooled_extent_block
    calls = []
    def stop(*a, **kw):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("interrupted")
        return reduce(*a, **kw)
    with monkeypatch.context() as m:
        m.setattr(ext, "reduce_spooled_extent_block", stop)
        with pytest.raises(RuntimeError, match="interrupted"):
            _run(tmp_path/"before", **args)
    cp = {}
    info, got = _run(tmp_path/"after", checkpoint_out=cp, **args)
    assert cp["reused_tiles"] == cp["recomputed_tiles"] == 3
    assert info["read_window"]["recycle_events"] == 0
    assert info["read_window"]["max_band_group_bytes"] == 8 * 7 * 130 * 16
    _, base = _run(tmp_path/"base", **ARGS)
    for f in FIELDS:
        assert getattr(base, f).tobytes() == getattr(got, f).tobytes()


def test_corruption_on_row_rotation_keeps_prior_commits(tmp_path, monkeypatch):
    args = _cp(tmp_path/"cp")
    monkeypatch.setattr(ext, "READ_WINDOW_TARGET_BYTES", 1)
    real = ext._open_extent_memmap_pair
    def corrupt(handle, expected=None):
        pair = real(handle, expected)
        if expected is not None:
            _flip(handle.images_path, (-8 * 71 + 64) * 130 * 3 * 4)
        return pair
    monkeypatch.setattr(ext, "_open_extent_memmap_pair", corrupt)
    cp, info = {}, {}
    with pytest.raises(ext.ExternalPayloadIntegrityError, match="divergence"):
        _run(tmp_path/"spool", checkpoint_out=cp, prepare_once_out=info, **args)
    assert cp["saved_tiles"] == 3 and info["quarantined"]
    assert info["read_window"]["row_triggers"] == 1


def test_proactive_close_failure_stops_before_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr(ext, "READ_WINDOW_TARGET_BYTES", 1)
    close = ext._close_readonly_memmaps
    def fail(*arrays):
        close(*arrays)
        return 1
    monkeypatch.setattr(ext, "_close_readonly_memmaps", fail)
    info = {}
    with pytest.raises(ext.ExternalSpoolError, match="close"):
        _run(tmp_path, prepare_once_out=info, **ARGS)
    assert info["read_window"]["close_failures"] == 1
    assert info["read_window"]["recycle_events"] == 0


def test_pressure_then_band_rotation(tmp_path, monkeypatch):
    _, base = _run(tmp_path/"base", memmap_pressure_probe=lambda: 2**40, **ARGS)
    monkeypatch.setattr(ext, "READ_WINDOW_TARGET_BYTES", 1)
    info, got = _run(tmp_path/"both", memmap_pressure_probe=lambda: 1, **ARGS)
    rw = info["read_window"]
    assert rw["pressure_triggers"] == 1
    assert rw["row_triggers"] == 1
    assert rw["recycle_events"] == 2
    assert rw["close_failures"] == 0
    assert rw["reopen_failures"] == 0
    assert info["payload_proofs"]["verified_blocks"] == 6
    for field in FIELDS:
        assert getattr(base, field).tobytes() == getattr(got, field).tobytes()
