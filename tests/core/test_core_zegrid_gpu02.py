"""GPU-02: reprice temporary VRAM sub-batches, never the durable identity."""
import numpy as np
import pytest

from test_core_zegrid_m45_vram_checkpoints import (
    MIB, _make_provider, _realistic_a1_gpu_plan_and_admission, _request,
    _varying_fixed, cp, zext, zgx,
)
from test_core_zegrid_ram02 import FIELDS
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink

N, H, W, C, TILE = 48, 129, 65, 3, 64
FULL = TILE * TILE * C
ROW = TILE * C
TIGHT = 54 * ROW


def probe(positions):
    budget = (zgx.external_gpu_block_bytes(n_frames=N, positions=positions)
              + zgx.GPU_EXTERNAL_FIXED_RESIDUAL_BYTES)
    return dict(available=True, device="sim0", device_index=0, pci_bus_id="0000:01:00.0",
                current_device_query_ok=True, current_device_before=0,
                current_device_after=0, cupy_version="14.1.1",
                vram_total_bytes=2048 * MIB, vram_free_bytes=(budget * 100 + 89) // 90)


def run_case(root, readings, *, mocked=True, oom=False, cp_out=None,
             cleanup_ok=True, rejection="kappa_sigma"):
    root.mkdir(exist_ok=True)
    _, admission, ram, disk, resources = _realistic_a1_gpu_plan_and_admission(
        n=N, h=H, w=W, c=C, halo_px=1, tile_size=TILE, column_batch=FULL,
        probe=probe(FULL), rejection=rejection)
    info, fb, calls, attempts = {}, {}, [], []
    sink = BoundedCountingRejectionSink((N, H, W, C))
    reduce = zext.reduce_spooled_extent_block

    def reduction(*args, **kw):
        assert kw["backend"] == "gpu"
        attempts.append(kw["column_batch"])
        if oom and len(attempts) == 1:
            raise cp.cuda.memory.OutOfMemoryError(128 * MIB, 256 * MIB)
        return reduce(*args, **kw)

    def live():
        calls.append(len(attempts))
        return readings[len(calls) - 1]

    with pytest.MonkeyPatch.context() as m:
        if mocked:
            m.setattr(zext, "_resolve_backend", lambda b: "gpu")
            m.setattr(zext, "_get_xp", lambda b: np)
            m.setattr(zext, "_purge_external_gpu_pool",
                      lambda reason: dict(sync_ok=True, purge_ok=cleanup_ok))
        m.setattr(zext, "reduce_spooled_extent_block", reduction)
        result = zext.run_cell_prepare_once_external(
            _make_provider(N, H, W, C), _request(N, backend="gpu", rejection=rejection),
            spool_root=root, column_batch=FULL, reduction_block=TILE,
            preparation_resources=resources, ram_budget_bytes=ram, free_disk_bytes=disk,
            fixed=_varying_fixed(N, C), cell_id="gpu02", attempt_id="case",
            rejection_sink=sink,
            checkpoint_root=str(root / "store"), checkpoint_run_id="gpu02",
            checkpoint_source_digest="42" * 32, checkpoint_tile_size=TILE,
            checkpoint_column_batch=FULL, checkpoint_out=cp_out,
            gpu_probe=live if isinstance(readings, list) else readings,
            gpu_admission=admission, gpu_fallback_out=fb, prepare_once_out=info,
            verify_spool_payload=True, write_window_bytes=8 * MIB)
    assert info["effective_backend"] == "gpu" and not fb["sticky_cpu"]
    assert info["column_batch"] == FULL
    info["test_rejections"] = int(sink.true_count)
    return result, info, calls, attempts


def test_verified_live_vram_recovery_and_repeat_pressure(tmp_path):
    ref, baseline, _, _ = run_case(tmp_path/"ref", probe(FULL))
    result, info, calls, attempts = run_case(
        tmp_path/"actual", [probe(TIGHT), probe(2 * FULL), probe(TIGHT - ROW)])
    assert info["test_rejections"] == baseline["test_rejections"]
    assert calls == [0, 2, 4]
    assert attempts == [TIGHT] * 2 + [FULL] * 2 + [TIGHT - ROW] * 2
    assert info["payload_proofs"]["verified_blocks"] == 6
    assert info["executed_batch"]["gpu02"]["rechecks"] == 2
    assert info["executed_batch"]["gpu02"]["increases"] == 1
    for name in FIELDS:
        assert getattr(result, name).tobytes() == getattr(ref, name).tobytes()
    cp_out = {}
    reused, _, calls, attempts = run_case(tmp_path/"actual", [], cp_out=cp_out)
    assert not calls and not attempts and cp_out["reused_tiles"] == 6
    for name in FIELDS:
        assert getattr(reused, name).tobytes() == getattr(ref, name).tobytes()


def test_no_recheck_on_full_batch_or_after_injected_oom_retry(tmp_path):
    _, _, calls, attempts = run_case(tmp_path/"full", [probe(FULL)])
    assert calls == [0] and attempts == [FULL] * 6
    _, _, calls, attempts = run_case(tmp_path/"oom", [probe(TIGHT)], oom=True)
    assert calls == [0] and attempts == [TIGHT] + [TIGHT // 2] * 6


def test_invalid_refresh_stops_before_next_band_and_keeps_checkpoints(tmp_path):
    cp_out = {}
    with pytest.raises(zext.ExternalGpuDurableContractError):
        run_case(tmp_path, [probe(TIGHT), {}], cp_out=cp_out)
    assert cp_out["saved_tiles"] == 2
    restored = {}
    _, info, calls, attempts = run_case(tmp_path, [probe(FULL)], cp_out=restored)
    assert calls == [0] and attempts == [FULL] * 4
    assert restored["reused_tiles"] == 2 and info["payload_proofs"]["verified_blocks"] == 4


def test_unsuccessful_purge_prevents_increase_but_still_shrinks(tmp_path):
    _, info, calls, attempts = run_case(
        tmp_path, [probe(TIGHT), probe(FULL), probe(TIGHT - ROW)], cleanup_ok=False)
    assert calls == [0, 2, 4]
    assert attempts == [TIGHT] * 4 + [TIGHT - ROW] * 2
    report = info["executed_batch"]["gpu02"]
    assert report["cleanup_misses"] == 2 and report["increases"] == 0


def test_different_device_cannot_authorize_a_larger_batch(tmp_path):
    cp_out = {}
    with pytest.raises(zext.ExternalGpuDurableContractError, match="device"):
        run_case(tmp_path, [probe(TIGHT), dict(probe(FULL), pci_bus_id="0000:02:00.0")],
                 cp_out=cp_out)
    assert cp_out["saved_tiles"] == 2


def test_missing_identity_cannot_authorize_increase(tmp_path):
    _, _, _, attempts = run_case(
        tmp_path, [probe(TIGHT), dict(probe(FULL), pci_bus_id=None), probe(FULL)])
    assert attempts == [TIGHT] * 4 + [FULL] * 2
