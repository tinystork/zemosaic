"""Opt-in A1 payload proofs: exercise production entrypoints on synthetic data."""
import gc
import os
import weakref
from dataclasses import replace
from pathlib import Path

import pytest

from test_core_zegrid_a1_write_windows import (
    _make_provider, _request, _resources, _varying_fixed,
)
from zemosaic.core.zegrid import _spool_integrity as proofs
from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink


_MISSING = object()


@pytest.mark.parametrize("window", [_MISSING, None, True, 0, "4096"])
def test_verify_requires_valid_window_before_spooling(tmp_path, window):
    kwargs = {} if window is _MISSING else {"write_window_bytes": window}
    with pytest.raises(ValueError, match="write_window_bytes"):
        zext.run_cell_prepare_once_external(
            _make_provider(2, 8, 8, 3), _request(2),
            spool_root=tmp_path, column_batch=8, reduction_block=(8, 8),
            ram_budget_bytes=2**31, free_disk_bytes=2**31,
            preparation_resources=_resources(8, 8), cell_id="cell",
            attempt_id="attempt", verify_spool_payload=True, **kwargs,
        )
    assert not list(tmp_path.iterdir())


def _run(root, *, producers=1, verify=True, shape=(6, 17, 19, 3), **overrides):
    n, h, w, c = shape
    root.mkdir(exist_ok=True)
    info = {}
    kw = dict(
        spool_root=root, column_batch=8, reduction_block=(8, 8),
        ram_budget_bytes=2**31, free_disk_bytes=2**31,
        preparation_resources=_resources(h, w), cell_id="cell", attempt_id="attempt",
        fixed=_varying_fixed(n, c, seed=13, inactive=(1,)),
        rejection_sink=BoundedCountingRejectionSink(shape), prepare_once_out=info,
        producers=producers, write_window_bytes=2**20,
    )
    if producers == 2:
        kw.update(producer_factory=lambda: _make_provider(*shape),
                  live_ram_probe=lambda: 2**32, cpu_count_probe=lambda: 4)
    if verify is not None:
        kw["verify_spool_payload"] = verify
    kw.update(overrides)
    request = replace(_request(n), backend=kw.pop("backend", "cpu"))
    result = zext.run_cell_prepare_once_external(_make_provider(*shape), request, **kw)
    return info, result


@pytest.mark.parametrize("producers", [1, 2])
@pytest.mark.parametrize("rows", [None, 7])
def test_exact_and_one_live_table(tmp_path, monkeypatch, producers, rows):
    tables = []
    init = proofs.ReceiptTable.__init__

    def capture(self, **kwargs):
        assert all(t.closed for t in tables)
        init(self, **kwargs)
        tables.append(self)

    monkeypatch.setattr(proofs.ReceiptTable, "__init__", capture)
    off, base = _run(tmp_path/"off", verify=None, max_extent_rows=rows)
    assert not tables and "payload_proofs" not in off
    info, result = _run(tmp_path/"on", producers=producers, max_extent_rows=rows)
    assert len(tables) == info["extent_count"] and all(t.closed for t in tables)
    assert bool(len(tables) > 1) == bool(rows)
    assert info["payload_proofs"]["verified_blocks"] == info["reduction_blocks"] > 1
    assert info["payload_proofs"]["peak_bytes"] == max(t._required_bytes for t in tables)
    assert info["producer_admission"]["effective_producers"] == producers
    for field in ("science", "estimator_weight_sum", "valid_mask", "surviving_sample_count", "support_w1", "support_w2", "n_eff_support"):
        assert getattr(result, field).tobytes() == getattr(base, field).tobytes()


def test_budget(tmp_path, monkeypatch):
    info, _ = _run(tmp_path/"base")
    peak = info["effective_host_peak_bytes"]
    assert peak == info["plan"]["ram"]["peak_bytes"] + 65536 + 6 + 32*6*9
    _run(tmp_path/"exact", ram_budget_bytes=peak)
    monkeypatch.setattr(proofs.ReceiptTable, "__init__", lambda *a, **k: pytest.fail("early table"))
    monkeypatch.setattr(zext, "prepare_external_frame", lambda *a, **k: pytest.fail("early frame"))
    for kw in ({"ram_budget_bytes": peak-1}, {"live_ram_probe": lambda: peak-1}):
        with pytest.raises(zext.ExternalBudgetError):
            _run(tmp_path/"refuse", **kw)


def _flip(path, offset=-1):
    path = Path(path)
    st = path.stat()
    with path.open("r+b") as stream:
        stream.seek(offset, 2)
        byte = stream.read(1)[0]
        stream.seek(offset, 2)
        stream.write(bytes([byte ^ 1]))
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


@pytest.mark.parametrize("payload", ["images_path", "weights_path"])
@pytest.mark.parametrize("producers", [1, 2])
def test_last_bit_before_support(tmp_path, monkeypatch, payload, producers):
    original = zext.reduce_spooled_extent_block
    raw = zext._reduce_spooled_payload
    calls = []
    def count(*a, **k):
        calls.append(1)
        return raw(*a, **k)
    def inject(tile, *a, **k):
        if len(calls) == 8:
            _flip(getattr(tile, payload))
        return original(tile, *a, **k)
    monkeypatch.setattr(zext, "_reduce_spooled_payload", count)
    monkeypatch.setattr(zext, "reduce_spooled_extent_block", inject)
    with pytest.raises(zext.ExternalPayloadIntegrityError, match="divergence"):
        _run(tmp_path, producers=producers)
    assert len(calls) == 8
    assert len(list(tmp_path.rglob("*.npy"))) == 2
    assert len(list(tmp_path.rglob(zext.QUARANTINE_MARKER_NAME))) == 1


@pytest.mark.parametrize("producers", [1, 2])
def test_record_failure_preserves_before_abort(tmp_path, monkeypatch, producers):
    seen, buffers = [], []
    def fail(self, index, image, weights):
        seen.append(self)
        buffers.extend((weakref.ref(image), weakref.ref(weights)))
        raise proofs.ReceiptError("record rejected")
    monkeypatch.setattr(proofs.ReceiptTable, "record", fail)
    with pytest.raises(zext.ExternalPayloadIntegrityError, match="record rejected") as held:
        _run(tmp_path, producers=producers)
    assert seen and all(table.closed for table in seen)
    gc.collect()
    assert held.value and all(ref() is None for ref in buffers)
    assert len(list(tmp_path.rglob("*.npy"))) == 2
    assert len(list(tmp_path.rglob(zext.QUARANTINE_MARKER_NAME))) == 1


def test_same_bytes_replacement_before_first_open(tmp_path, monkeypatch):
    publish = zext.TileWriteSession.publish
    def replace(self):
        handle = publish(self)
        path = Path(handle.images_path)
        clone = path.with_suffix(".clone")
        clone.write_bytes(path.read_bytes())
        clone.replace(path)
        return handle
    monkeypatch.setattr(zext.TileWriteSession, "publish", replace)
    with pytest.raises(zext.ExternalPayloadIntegrityError, match="identity"):
        _run(tmp_path)
    assert len(list(tmp_path.rglob("*.npy"))) == 2


def test_checkpoint_reuse_without_receipts_for_restored_blocks(tmp_path, monkeypatch):
    cp = tmp_path/"checkpoints"
    cp.mkdir()
    kw = dict(shape=(8, 71, 130, 3), reduction_block=(64, 64), column_batch=64,
              checkpoint_root=str(cp), checkpoint_run_id="run-1",
              checkpoint_source_digest="c"*64, checkpoint_tile_size=64,
              checkpoint_column_batch=64, checkpoint_policy="recompute_corrupt")
    reduce = zext.reduce_spooled_extent_block
    calls = []
    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("ordinary interruption")
        return reduce(*args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(zext, "reduce_spooled_extent_block", interrupt)
        with pytest.raises(RuntimeError, match="ordinary interruption"):
            _run(tmp_path/"before", verify=None, write_window_bytes=None, **kw)
    cp_out, recycle = {}, {}
    info, got = _run(tmp_path/"after", checkpoint_out=cp_out,
                     memmap_pressure_probe=lambda: 1, memmap_recycle_out=recycle, **kw)
    assert cp_out["reused_tiles"] == 2 and cp_out["recomputed_tiles"] == 4
    assert recycle["recycle_events"] == 1
    assert info["payload_proofs"]["verified_blocks"] == 4
    _, base = _run(tmp_path/"base", verify=None, shape=kw["shape"],
                   reduction_block=(64,64), column_batch=64)
    assert got.science.tobytes() == base.science.tobytes()


def test_gpu_error_reauthenticates_before_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(zext, "_resolve_backend", lambda token: token)
    monkeypatch.setattr(zext, "validate_prepare_once_gpu_admission", lambda admission, **k: {
        "ok": True, "original_device_budget_bytes": 2**30,
        "required_block_with_residual_bytes": 1})
    monkeypatch.setattr(zext, "_purge_external_gpu_pool", lambda *a: None)
    monkeypatch.setattr(zext, "is_gpu_runtime_error", lambda e: str(e) == "fake OOM")
    monkeypatch.setattr(zext.zgx, "validate_external_gpu_point_of_use",
                        lambda **k: {"ok": True, "budget_bytes": 2**30})
    calls = []
    def oom(images, weights, *a, **k):
        calls.append(k["backend"])
        assert calls == ["gpu"]
        _flip(weights.filename, -weights.dtype.itemsize * 6 * 17 * 19)
        raise RuntimeError("fake OOM")
    monkeypatch.setattr(zext, "_reduce_spooled_payload", oom)
    with pytest.raises(zext.ExternalPayloadIntegrityError, match="divergence"):
        _run(tmp_path, backend="gpu", gpu_probe=lambda: {})
    assert calls == ["gpu"]


def test_too_small_before_files(tmp_path):
    with pytest.raises(zext.ExternalBudgetError, match="write_window_bytes"):
        _run(tmp_path, write_window_bytes=17*19*16-1)
    assert not list(tmp_path.iterdir())


def test_live_two_producer_recheck_includes_proofs(tmp_path):
    info, _ = _run(tmp_path/"base", producers=2)
    peak = info["effective_host_peak_bytes"]
    assert peak > info["producer_admission"]["serial_host_peak_bytes"]
    observed = iter([peak, peak-1])
    info, _ = _run(tmp_path/"drop", producers=2, live_ram_probe=lambda: next(observed))
    assert info["producer_admission"]["initial_effective_producers"] == 2
    assert info["producer_admission"]["effective_producers"] == 1


def test_mismatch_after_reopen_preserves_checkpoints(tmp_path, monkeypatch):
    cp = tmp_path/"cp"
    cp.mkdir()
    info = {}
    open_pair = zext._open_extent_memmap_pair
    reopens = []
    def inject(tile, expected=None):
        result = open_pair(tile, expected)
        if expected is not None:
            reopens.append(True)
            # Mutate frame 0, first channel at (0,128): block 3/6.
            _flip(tile.images_path, -8*71*130*3*4 + 128*3*4)
        return result
    monkeypatch.setattr(zext, "_open_extent_memmap_pair", inject)
    with pytest.raises(zext.ExternalPayloadIntegrityError, match="divergence"):
        _run(tmp_path/"spool", shape=(8,71,130,3), column_batch=64,
             reduction_block=(64,64), checkpoint_root=str(cp),
             checkpoint_source_digest="e"*64, checkpoint_run_id="run",
             checkpoint_tile_size=64, checkpoint_column_batch=64,
             memmap_pressure_probe=lambda: 1, checkpoint_out=info)
    assert reopens == [True] and info["saved_tiles"] == 2
    assert len(list((tmp_path/"spool").rglob("*.npy"))) == 2
