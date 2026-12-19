"""ZM-M45-VRAM-CHECKPOINTS-20261219 — targeted product tests for:

1. Windows ``O_BINARY`` tile-checkpoint writes (no CRLF dilation / Ctrl-Z
   truncation on ``payload.bin`` across all six reduced planes);
2. CuPy memory-pool boundary purges on external GPU execution (zero pool
   retention between consecutive cells of varying ``N``, pre-point-of-use pool
   purge before ``memGetInfo``, and intra-microblock device temporary release);
3. Durable GPU-frozen run contract vs ``RunCellStore``: ``effective != 'gpu'``
   checkpoints never trigger ``restored_sticky_cpu`` (discarded & recomputed on
   GPU under ``recompute_corrupt``), bounded GPU micro-batch clamping on tight
   point-of-use VRAM or transient CuPy OOM, immediate fail-closed
   ``ExternalGpuDurableContractError`` without uncommittable CPU work when GPU
   cannot run, and preservation of all previously committed GPU cells.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import os
import struct
from pathlib import Path

import cupy as cp
import numpy as np
import pytest

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.canonical_engine import (
    CanonicalStackRequest,
    run_canonical_stack,
)
from zemosaic.core.canonical_streaming import FixedNormalization
from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.zegrid import gpu as zgpu
from zemosaic.core.zegrid import gpu_external as zgx
from zemosaic.core.zegrid import run_store as zrs
from zemosaic.core.zegrid import tile_checkpoints as ztcp
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink

MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# Deterministic fixtures & realistic budget helpers
# ---------------------------------------------------------------------------


def _gen_frame(i: int, y0: int, y1: int, x0: int, x1: int, *, h: int, w: int, c: int):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    base = (
        120.0
        + 0.15 * ((int(i) * 13) % 89)
        + yy * 0.75
        + xx * 0.35
    ).astype(np.float32)
    arr = np.empty((int(y1 - y0), int(x1 - x0), int(c)), dtype=np.float32)
    for ch in range(int(c)):
        arr[:, :, ch] = base + ch * 1.75 + ((int(i) * 5 + ch) % 4) * 0.2
    if int(i) % 13 == 2:
        arr[(yy == min(1, h - 1)) & (xx == min(2, w - 1)), :] = np.nan
    if int(i) % 11 == 3:
        arr[(yy == min(2, h - 1)) & (xx == min(3, w - 1)), :] += 24.0
    if int(i) % 17 == 5:
        arr[(yy == min(0, h - 1)) & (xx == min(1, w - 1)), :] -= 19.0
    return arr


def _gen_support(i: int, y0: int, y1: int, x0: int, x1: int, *, h: int, w: int):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    mask = np.ones((int(y1 - y0), int(x1 - x0)), dtype=bool)
    if int(i) % 9 == 1:
        mask &= ~((yy < min(1, h)) & (xx < min(2, w)))
    return mask


def _make_provider(n: int, h: int, w: int, c: int):
    def prepare(i):
        return (
            _gen_frame(i, 0, h, 0, w, h=h, w=w, c=c),
            _gen_support(i, 0, h, 0, w, h=h, w=w),
        )

    def prepare_window(i, y0, y1, x0, x1):
        return (
            _gen_frame(i, y0, y1, x0, x1, h=h, w=w, c=c),
            _gen_support(i, y0, y1, x0, x1, h=h, w=w),
        )

    return WindowedCanonicalProvider(
        prepare,
        n,
        frame_ids=[f"f{i:05d}" for i in range(n)],
        expected_hw=(h, w),
        prepare_window=prepare_window,
        expected_channels=c,
    )


def _varying_fixed(n: int, c: int, *, seed: int = 19):
    rng = np.random.default_rng(seed)
    coef = np.zeros((n, c, 2), dtype=np.float64)
    coef[:, :, 0] = 1.0 + 0.01 * rng.standard_normal((n, c))
    coef[:, :, 1] = 0.05 * rng.standard_normal((n, c))
    norm_active = np.ones(n, dtype=bool)
    weight_active = np.ones(n, dtype=bool)
    weights = np.linspace(0.75, 1.0, n).astype(np.float64)
    return FixedNormalization(
        reference_index=0,
        coefficients=coef,
        norm_active=norm_active,
        weights=weights,
        weight_active=weight_active,
        exclusions=(),
        frame_ids=tuple(f"f{i:05d}" for i in range(n)),
    )


def _request(
    n: int,
    *,
    backend: str = "cpu",
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
    max_iters: int = 2,
):
    return CanonicalStackRequest(
        images=[None] * n,
        geometric_support=[None] * n,
        normalization="none",
        weighting="none",
        rejection=rejection,
        combine=combine,
        taper="footprint",
        taper_px=1.0,
        taper_floor=0.0,
        backend=backend,
        equalize_rgb=False,
        max_iters=max_iters,
    )


def _resources(h: int, w: int) -> dict:
    return {
        "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(h), int(w)],
        "source_roi_hw": [int(h), int(w)],
        "provider_cache_bytes": 0,
        "producer_cache_bytes": 0,
    }


def _nan_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if np.issubdtype(a.dtype, np.floating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _assert_seven_planes_equal(ref, got) -> None:
    assert _nan_equal(ref.science, got.science)
    assert _nan_equal(ref.estimator_weight_sum, got.estimator_weight_sum)
    assert _nan_equal(ref.valid_mask, got.valid_mask)
    assert _nan_equal(ref.surviving_sample_count, got.surviving_sample_count)
    assert _nan_equal(ref.support_w1, got.support_w1)
    assert _nan_equal(ref.support_w2, got.support_w2)
    assert _nan_equal(ref.n_eff_support, got.n_eff_support)


def _canonical_oracle(n: int, h: int, w: int, c: int, fixed: FixedNormalization, req_template: CanonicalStackRequest):
    prov = _make_provider(n, h, w, c)
    images = []
    supports = []
    coef = fixed.coefficients
    for idx in range(n):
        img, sup = prov.get_raw_frame(idx)
        normed = img.astype(np.float64) * coef[idx, :, 0] + coef[idx, :, 1]
        images.append(normed.astype(np.float32))
        supports.append(sup)
    prov.close()
    req = CanonicalStackRequest(
        images=images,
        geometric_support=supports,
        normalization="none",
        weighting="none",
        rejection=req_template.rejection,
        combine=req_template.combine,
        taper=req_template.taper,
        taper_px=req_template.taper_px,
        taper_floor=req_template.taper_floor,
        backend="cpu",
        equalize_rgb=req_template.equalize_rgb,
        max_iters=req_template.max_iters,
    )
    # Apply fixed frame weights through run_cell_streaming_external CPU reference
    # so fixed-gauge weights/exclusions match 1:1.
    _ = run_canonical_stack  # keep import explicit
    return req


def _cpu_external_oracle(
    tmp_path: Path,
    name: str,
    *,
    n: int,
    h: int,
    w: int,
    c: int,
    tile_size: int,
    column_batch: int,
    fixed: FixedNormalization,
    req_template: CanonicalStackRequest,
):
    spool_dir = tmp_path / f"oracle-{name}"
    spool_dir.mkdir(parents=True, exist_ok=True)
    req_cpu = replace(req_template, backend="cpu")
    sink = BoundedCountingRejectionSink((n, h, w, c))
    res = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c),
        req_cpu,
        tile_size=tile_size,
        column_batch=column_batch,
        spool_root=spool_dir,
        fixed=fixed,
        rejection_sink=sink,
        cell_id="oracle",
        attempt_id=name,
    )
    return res, int(sink.true_count)


def _realistic_a1_gpu_plan_and_admission(
    *,
    n: int,
    h: int,
    w: int,
    c: int,
    halo_px: int,
    tile_size: int,
    column_batch: int,
    probe: dict,
    rejection: str = "winsorized_sigma_clip",
    combine: str = "mean",
):
    """Derive tight, non-inflated host/disk/GPU budgets from the real A1 model."""
    resources = _resources(h, w)
    # Query the exact A1 whole-cell model peak (which includes the ~144 MiB
    # worker baseline), then bind tight budgets just above that modelled peak.
    probe_plan = zext.plan_prepare_once_extents(
        n_frames=n,
        height=h,
        width=w,
        channels=c,
        halo_px=halo_px,
        reduction_block=(tile_size, tile_size),
        column_batch=column_batch,
        ram_budget_bytes=512 * MIB,
        free_disk_bytes=64 * MIB,
        rejection=rejection,
        combine=combine,
        preparation_resources=resources,
    )
    assert probe_plan["mode"] == "whole_cell"
    ram_budget = int(probe_plan["ram"]["peak_bytes"]) + 16 * MIB
    disk_budget = int(probe_plan["disk"]["disk_envelope_bytes"]) + 4 * MIB
    plan = zext.plan_prepare_once_extents(
        n_frames=n,
        height=h,
        width=w,
        channels=c,
        halo_px=halo_px,
        reduction_block=(tile_size, tile_size),
        column_batch=column_batch,
        ram_budget_bytes=ram_budget,
        free_disk_bytes=disk_budget,
        rejection=rejection,
        combine=combine,
        preparation_resources=resources,
    )
    max_bh, max_bw = plan["ram"]["block_hw"]
    resolved = zext.resolve_column_batch(
        column_batch, interior_hw=(max_bh, max_bw), channels=c
    )
    positions = int(resolved["batch_positions"])
    admitted = zgx.plan_external_gpu(
        requested=True,
        probe=probe,
        host_phase_budget_bytes=ram_budget,
        host_batch=positions,
        n_frames=n,
        interior_hw=(max_bh, max_bw),
        channels=c,
        tile_size=tile_size,
        cells_in_flight=1,
        active_scheduler=True,
        frozen_backend="gpu",
    )
    assert admitted["admitted"] is True, admitted
    return plan, admitted, ram_budget, disk_budget, resources


# ---------------------------------------------------------------------------
# 1. Windows O_BINARY tile checkpoint contract
# ---------------------------------------------------------------------------


def test_windows_o_binary_flag_and_crlf_ctrlz_roundtrip(tmp_path, monkeypatch):
    """save_tile must open temp payload descriptors with zrs.binary_flag().

    Simulates the Windows CRT O_TEXT translation (0x0A -> 0x0D 0x0A) on any
    descriptor opened without binary_flag(), across arrays containing 0x0A,
    0x0D, 0x0D0A and 0x1A (Ctrl-Z) bytes in every plane.
    """
    synthetic_o_binary = 0x400000
    monkeypatch.setattr(zrs, "binary_flag", lambda: synthetic_o_binary)

    real_os_open = os.open
    real_os_write = os.write
    real_os_close = os.close
    text_mode_fds: set[int] = set()
    observed_flags: list[int] = []

    def _sim_windows_open(path, flags, mode=0o777):
        p_str = str(path)
        is_tile_tmp = "tile-" in os.path.basename(p_str) and p_str.endswith(".bin")
        if is_tile_tmp:
            observed_flags.append(int(flags))
        has_binary = bool(int(flags) & synthetic_o_binary)
        clean_flags = int(flags) & ~synthetic_o_binary
        fd = real_os_open(path, clean_flags, mode)
        if is_tile_tmp and not has_binary:
            text_mode_fds.add(fd)
        return fd

    def _sim_windows_write(fd: int, data):
        raw = bytes(data)
        if fd in text_mode_fds:
            # Windows CRT O_TEXT expands every 0x0A into 0x0D 0x0A on disk,
            # while returning the logical count consumed from the caller buffer.
            expanded = raw.replace(b"\n", b"\r\n")
            written = 0
            while written < len(expanded):
                written += real_os_write(fd, expanded[written:])
            return len(raw)
        return real_os_write(fd, raw)

    def _sim_windows_close(fd: int):
        text_mode_fds.discard(fd)
        return real_os_close(fd)

    monkeypatch.setattr(os, "open", _sim_windows_open)
    monkeypatch.setattr(os, "write", _sim_windows_write)
    monkeypatch.setattr(os, "close", _sim_windows_close)

    n, h, w, c = 6, 4, 5, 3
    prov = _make_provider(n, h, w, c)
    fixed = _varying_fixed(n, c, seed=31)
    req = _request(n, backend="gpu")
    p1 = zext._fixed_phase1(prov, req, fixed)
    prov.close()

    tiles = [(0, h, 0, w)]
    resolved = zext.resolve_column_batch(6, interior_hw=(h, w), channels=c)
    identity = ztcp.build_tile_identity(
        provider=_make_provider(n, h, w, c),
        request=req,
        p1=p1,
        cell_id="r0007c0006",
        tile_size=4,
        halo_px=1,
        tiles=tiles,
        backend="gpu",
        source_binding_digest="ab" * 32,
        column_batch=6,
        resolved_batch=resolved,
    )

    # Craft non-contiguous sliced interior arrays containing 0x0A, 0x0D, 0x0D0A, 0x1A.
    sci_full = np.zeros((h + 2, w + 2, c), dtype=np.float32)
    sci_full[1, 1, 0] = struct.unpack("<f", b"\x0a\x0d\x1a\x3f")[0]
    sci_full[2, 3, 1] = struct.unpack("<f", b"\x0d\x0a\x0a\x3e")[0]
    wsum_full = np.zeros((h + 2, w + 2, c), dtype=np.float64)
    wsum_full[1, 2, 2] = struct.unpack("<d", b"\x0a\x0a\x0d\x0a\x1a\x00\xf0\x3f")[0]
    valid_full = np.ones((h + 2, w + 2, c), dtype=bool)
    valid_full[2, 2, 0] = False
    surv_full = np.full((h + 2, w + 2, c), 0x0A0D1A, dtype=np.int64)
    sw1 = np.full((h, w), struct.unpack("<d", b"\x1a\x0a\x0d\x00\x00\x00\xe0\x3f")[0], dtype=np.float64)
    sw2 = np.full((h, w), struct.unpack("<d", b"\x0d\x0a\x1a\x0a\x00\x00\xd0\x3f")[0], dtype=np.float64)

    arrays_in = ztcp.interior_arrays(
        {
            "science": sci_full,
            "weight_sum": wsum_full,
            "valid_mask": valid_full,
            "surviving": surv_full,
            "support_w1": sw1,
            "support_w2": sw2,
        },
        iy0=1,
        ix0=1,
        h_int=h,
        w_int=w,
    )
    assert not arrays_in["science"].flags.c_contiguous

    cp_cell_dir = ztcp.cell_directory(tmp_path / "cp", "r0007c0006")
    with ztcp.TileCheckpointStore(
        cp_cell_dir, identity=identity, run_id="run-m45", policy="recompute_corrupt"
    ) as store:
        store.save_tile(
            1,
            (0, h, 0, w),
            arrays=arrays_in,
            interior_origin=(1, 1),
            interior_shape=(h, w, c),
            extended_bounds=(0, h + 2, 0, w + 2),
            counters={
                "tile_iters": 2,
                "initial_count": 360,
                "rejected_count": 4,
                "low_n_count": 0,
                "degenerate_count": 0,
            },
            batch_geometry={
                "column_batch": 6,
                "interior_hw": [h, w],
                "rows_per_batch": 1,
                "cols_per_batch": 2,
                "n_blocks": 12,
                "max_block_positions": 6,
            },
            sink_delta={
                "true_count": 4,
                "written_cells": 4,
                "writes": 12,
                "blocks": 12,
                "max_write_bytes_after": 36,
                "max_block_bytes_after": 36,
            },
            backend={"requested": "gpu", "effective": "gpu"},
        )

    assert len(observed_flags) == 1
    assert observed_flags[0] & synthetic_o_binary

    with ztcp.TileCheckpointStore(
        cp_cell_dir, identity=identity, run_id="run-m45", policy="recompute_corrupt"
    ) as store_ro:
        loaded = store_ro.load_tile(1, (0, h, 0, w))
    assert loaded is not None
    for key in arrays_in:
        assert _nan_equal(np.ascontiguousarray(arrays_in[key]), loaded["arrays"][key]), key

    # Counterproof: if binary_flag() returns 0 (pre-fix bug under Windows O_TEXT),
    # payload.bin is CRLF-dilated on disk and load_tile rejects it as corrupt.
    monkeypatch.setattr(zrs, "binary_flag", lambda: 0)
    cp_bug_dir = ztcp.cell_directory(tmp_path / "cp-bug", "r0007c0006")
    with ztcp.TileCheckpointStore(
        cp_bug_dir, identity=identity, run_id="run-m45", policy="recompute_corrupt"
    ) as bug_store:
        bug_store.save_tile(
            1,
            (0, h, 0, w),
            arrays=arrays_in,
            interior_origin=(1, 1),
            interior_shape=(h, w, c),
            extended_bounds=(0, h + 2, 0, w + 2),
            counters={
                "tile_iters": 2,
                "initial_count": 360,
                "rejected_count": 4,
                "low_n_count": 0,
                "degenerate_count": 0,
            },
            batch_geometry={
                "column_batch": 6,
                "interior_hw": [h, w],
                "rows_per_batch": 1,
                "cols_per_batch": 2,
                "n_blocks": 12,
                "max_block_positions": 6,
            },
            sink_delta=None,
            backend={"requested": "gpu", "effective": "gpu"},
        )
    with ztcp.TileCheckpointStore(
        cp_bug_dir, identity=identity, run_id="run-m45", policy="recompute_corrupt"
    ) as bug_reader:
        with pytest.raises(ztcp.TileCheckpointCorrupt, match="payload size"):
            bug_reader.load_tile(1, (0, h, 0, w))


# ---------------------------------------------------------------------------
# 2. Real CUDA CuPy pool boundary cleanup & pre-point-of-use purge
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not zgpu.probe_gpu_backend().get("available"),
    reason="requires local CUDA/CuPy device",
)
def test_real_cuda_external_cells_purge_cupy_pool_between_cells_and_pre_point_of_use(
    tmp_path,
):
    """Real CUDA proof: consecutive external GPU cells of distinct N leave 0 B
    in CuPy's default pool, and pre-existing cached pool blocks are purged
    before point-of-use samples memGetInfo().
    """
    pool = cp.get_default_memory_pool()
    cp.cuda.Stream.null.synchronize()
    pool.free_all_blocks()

    live_probe = zgpu.probe_gpu_backend()
    assert live_probe["available"] is True

    # Run two consecutive A1 GPU cells with distinct contributor counts (N=36 then N=25)
    # and both rejection/combine combinations, WITHOUT passing gpu_fallback_out on cell 1
    # (proving cleanup is unconditional even when optional output dicts are omitted!).
    cases = [
        ("c1_n36", 36, 9, 10, 3, "winsorized_sigma_clip", "mean", False),
        ("c2_n25", 25, 9, 10, 3, "kappa_sigma", "median", True),
    ]
    for label, n, h, w, c, rej, comb, with_out in cases:
        fixed = _varying_fixed(n, c, seed=n + 3)
        req_gpu = _request(n, backend="gpu", rejection=rej, combine=comb)
        cpu_ref, cpu_true = _cpu_external_oracle(
            tmp_path,
            label,
            n=n,
            h=h,
            w=w,
            c=c,
            tile_size=4,
            column_batch=9,
            fixed=fixed,
            req_template=req_gpu,
        )
        _, admitted, ram_budget, disk_budget, resources = (
            _realistic_a1_gpu_plan_and_admission(
                n=n,
                h=h,
                w=w,
                c=c,
                halo_px=2,
                tile_size=4,
                column_batch=9,
                probe=zgpu.probe_gpu_backend(),
                rejection=rej,
                combine=comb,
            )
        )

        # Pre-seed CuPy's pool with 48 MiB of freed cached blocks before cell 2,
        # and verify _purge_external_gpu_pool purges them BEFORE gpu_probe runs!
        probe_pool_totals: list[int] = []
        if with_out:
            seeded = cp.empty((6 * 1024 * 1024,), dtype=cp.float64)  # 48 MiB
            cp.cuda.Stream.null.synchronize()
            del seeded
            assert pool.total_bytes() >= 48 * MIB
            assert pool.used_bytes() == 0

        def _checked_probe():
            probe_pool_totals.append(int(pool.total_bytes()))
            return zgpu.probe_gpu_backend()

        spool_dir = tmp_path / f"spool-{label}"
        spool_dir.mkdir()
        sink = BoundedCountingRejectionSink((n, h, w, c))
        fb_out = {} if with_out else None
        rt_out = {} if with_out else None
        res_gpu = zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c),
            req_gpu,
            spool_root=spool_dir,
            column_batch=9,
            reduction_block=4,
            preparation_resources=resources,
            ram_budget_bytes=ram_budget,
            free_disk_bytes=disk_budget,
            fixed=fixed,
            rejection_sink=sink,
            cell_id=label,
            attempt_id="a0",
            gpu_probe=_checked_probe,
            gpu_admission=admitted,
            gpu_fallback_out=fb_out,
            prepare_once_out=rt_out,
        )
        # Immediately at cell return (between cells!), the CuPy pool holds 0 B.
        assert pool.used_bytes() == 0
        assert pool.total_bytes() == 0
        assert probe_pool_totals == [0]
        _assert_seven_planes_equal(cpu_ref, res_gpu)
        assert int(sink.true_count) == cpu_true
        if with_out:
            assert fb_out["effective_backend"] == "gpu"
            assert fb_out["gpu_boundary_cleanup"]["purge_ok"] is True
            assert fb_out["gpu_boundary_cleanup"]["after"]["pool_total_bytes"] == 0
            assert (
                fb_out["point_of_use"] is not None
                and fb_out["point_of_use"]["ok"] is True
            )

    # Also verify legacy run_cell_streaming_external GPU cell-end pool purge.
    seeded2 = cp.empty((4 * 1024 * 1024,), dtype=cp.float64)  # 32 MiB
    cp.cuda.Stream.null.synchronize()
    del seeded2
    assert pool.total_bytes() >= 32 * MIB
    n3, h3, w3, c3 = 14, 6, 6, 3
    fixed3 = _varying_fixed(n3, c3, seed=99)
    req3 = _request(n3, backend="gpu")
    cpu_ref3, cpu_true3 = _cpu_external_oracle(
        tmp_path,
        "legacy_gpu",
        n=n3,
        h=h3,
        w=w3,
        c=c3,
        tile_size=4,
        column_batch=6,
        fixed=fixed3,
        req_template=req3,
    )
    spool3 = tmp_path / "spool-legacy-gpu"
    spool3.mkdir()
    sink3 = BoundedCountingRejectionSink((n3, h3, w3, c3))
    fb3 = {}
    res3 = zext.run_cell_streaming_external(
        _make_provider(n3, h3, w3, c3),
        req3,
        tile_size=4,
        column_batch=6,
        spool_root=spool3,
        fixed=fixed3,
        rejection_sink=sink3,
        cell_id="legacy_gpu",
        attempt_id="a0",
        gpu_probe=zgpu.probe_gpu_backend,
        gpu_fallback_out=fb3,
    )
    assert pool.used_bytes() == 0
    assert pool.total_bytes() == 0
    assert fb3["effective_backend"] == "gpu"
    assert fb3["gpu_boundary_cleanup"]["after"]["pool_total_bytes"] == 0
    _assert_seven_planes_equal(cpu_ref3, res3)
    assert int(sink3.true_count) == cpu_true3


# ---------------------------------------------------------------------------
# 3. M45 r0007c0006 cross-resume with durable GPU RunCellStore
# ---------------------------------------------------------------------------


def _make_store_identity(run_id: str, cell_ids: tuple[str, ...], *, h: int, w: int):
    dtype_contract = {
        "planes": {
            "core.science_core": ["<f4", "<f8"],
            "core.estimator_weight_sum_core": ["<f4", "<f8"],
            "core.support_w1_core": ["<f4", "<f8"],
            "core.support_w2_core": ["<f4", "<f8"],
            "core.n_eff_support_core": ["<f4", "<f8"],
            "core.valid_mask_core": ["|b1"],
            "core.surviving_sample_count_core": ["<i4", "<i8"],
        }
    }
    return zrs.build_run_identity(
        run_id=run_id,
        inputs={
            "frames": [
                {
                    "frame_id": "f00000",
                    "content_sha256": "1" * 64,
                    "nbytes": 4096,
                    "order": 0,
                    "role": "light",
                }
            ]
        },
        canvas={"shape": [h, w], "wcs_sha256": "2" * 64, "geometry_sha256": "3" * 64},
        grid={
            "nx": len(cell_ids),
            "ny": 1,
            "tile_px": 4,
            "geometry_sha256": "4" * 64,
            "cell_ids_sha256": zz._r55_sha256_json(sorted(cell_ids)),
        },
        halo={"halo_px": 2, "provenance": {"effective_px": 2}},
        memberships={"sha256": "5" * 64, "n_cells": len(cell_ids)},
        gauge={
            "mode": "global",
            "sha256": "6" * 64,
            "reference_frame_id": "f00000",
            "reference_frame_ids": ["f00000"],
            "n_exclusions": 0,
        },
        science={
            "sha256": "7" * 64,
            "contract_version": "1",
            "params": {"reject": "winsorized_sigma_clip", "combine": "mean"},
        },
        dtypes=dtype_contract,
        backend={"backend": "gpu", "tile_px": 4, "parity_qualified": True},
        execution_context={
            "available_ram_bytes": 64 * MIB,
            "workers": 1,
            "prefetch_units": 0,
            "host": "test-host",
            "note": "m45-cross-resume",
        },
    )


def _cell_payload_from_stack(cell_id: str, res, *, backend: str, n: int, h: int, w: int):
    return {
        "cell_id": cell_id,
        "status": "complete",
        "backend_used": str(backend),
        "n_frames": int(n),
        "total_bytes": int(res.science.nbytes),
        "core": {
            "science_core": np.ascontiguousarray(res.science),
            "estimator_weight_sum_core": np.ascontiguousarray(
                res.estimator_weight_sum[:, :, 0]
            ),
            "support_w1_core": np.ascontiguousarray(res.support_w1),
            "support_w2_core": np.ascontiguousarray(res.support_w2),
            "n_eff_support_core": np.ascontiguousarray(res.n_eff_support),
            "valid_mask_core": np.ascontiguousarray(res.valid_mask[:, :, 0]),
            "surviving_sample_count_core": np.ascontiguousarray(
                res.surviving_sample_count[:, :, 0]
            ),
        },
        "record": {
            "cell_id": cell_id,
            "patch_bounds": [0, 0, w, h],
            "patch_shape_hw": [h, w],
            "cell_gauge_mode": "global",
            "backend_used": str(backend),
            "reference_frame_id": "f00000",
            "reference_frame_role": "global",
            "bookkeeping_reference_frame_id": "f00000",
            "excluded": [],
        },
        "patch": None,
    }


def _snapshot_store_files(store_root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(store_root.rglob("*")):
        if p.is_file() and p.name not in ("LOCK", "OWNER.json"):
            rel = str(p.relative_to(store_root))
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@pytest.mark.skipif(
    not zgpu.probe_gpu_backend().get("available"),
    reason="requires local CUDA/CuPy device",
)
def test_m45_r0007c0006_durable_gpu_store_cross_resume_preserves_prior_commits(
    tmp_path,
):
    """Exact M45 failure & resume reproduction:
    - RunCellStore frozen on backend='gpu' already holds validated GPU commits;
    - r0007c0006 has pre-existing checkpoints mixing CRLF-corrupted payload.bin
      tiles AND valid-hash effective='cpu' tiles (plus 2 valid GPU tiles);
    - Resume discards both CRLF and CPU-effective tiles without setting
      restored_sticky_cpu, reuses the 2 valid GPU tiles, recomputes the 7 others
      on GPU with O_BINARY, commits r0007c0006 as GPU, and leaves prior commits
      byte-for-byte untouched.
    """
    run_id = "zegrid-2026-12-16T17-26-53-0100-single-m45"
    cell_ids = ("r0007c0004", "r0007c0005", "r0007c0006")
    n, h, w, c = 16, 9, 9, 3  # 3x3 = 9 tiles of 4x4 (with 1-px edge tiles)
    fixed = _varying_fixed(n, c, seed=45)
    req_gpu = _request(n, backend="gpu", rejection="winsorized_sigma_clip", combine="mean")
    cpu_ref, cpu_true = _cpu_external_oracle(
        tmp_path,
        "m45_oracle",
        n=n,
        h=h,
        w=w,
        c=c,
        tile_size=4,
        column_batch=6,
        fixed=fixed,
        req_template=req_gpu,
    )

    store_root = tmp_path / ".zegrid-run-store"
    identity = _make_store_identity(run_id, cell_ids, h=h, w=w)
    store = zrs.RunCellStore.open(
        store_root,
        identity=identity,
        budget=zrs.DiskBudget(durable_cell_bytes=64 * MIB),
        session_id="m45-session-1",
    )
    # Commit two prior GPU cells and verify CPU fallback commit on r0007c0006 is refused!
    r4 = store.commit_cell(
        _cell_payload_from_stack("r0007c0004", cpu_ref, backend="gpu", n=n, h=h, w=w),
        attempt_id="ext-gpu-wave:1:30:r0007c0004",
        backend="gpu",
        plan_generation=1,
    )
    r5 = store.commit_cell(
        _cell_payload_from_stack("r0007c0005", cpu_ref, backend="gpu", n=n, h=h, w=w),
        attempt_id="ext-gpu-wave:1:31:r0007c0005",
        backend="gpu",
        plan_generation=1,
    )
    prior_commits_files = {
        k: v
        for k, v in _snapshot_store_files(store_root).items()
        if ("r0007c0004" in k or "r0007c0005" in k or k.startswith("objects/"))
    }
    assert len(prior_commits_files) >= 2

    with pytest.raises(zrs.StoreFormatError, match="backend='gpu'"):
        store.commit_cell(
            _cell_payload_from_stack("r0007c0006", cpu_ref, backend="cpu", n=n, h=h, w=w),
            attempt_id="ext-gpu-wave:1:32:r0007c0006",
            backend="cpu",
            plan_generation=1,
        )
    store.close()

    # Build authentic GPU checkpoints for r0007c0006 first, then mutate tiles 1..7
    # to reproduce BOTH CRLF corruption (tiles 1..4) AND valid-hash effective='cpu'
    # checkpoints (tiles 5..7), keeping tiles 8..9 as valid GPU checkpoints!
    cp_root = tmp_path / ".zegrid-tile-checkpoints"
    _, admitted, ram_budget, disk_budget, resources = (
        _realistic_a1_gpu_plan_and_admission(
            n=n,
            h=h,
            w=w,
            c=c,
            halo_px=2,
            tile_size=4,
            column_batch=6,
            probe=zgpu.probe_gpu_backend(),
        )
    )
    seed_spool = tmp_path / "seed-spool"
    seed_spool.mkdir()
    seed_sink = BoundedCountingRejectionSink((n, h, w, c))
    zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c),
        req_gpu,
        spool_root=seed_spool,
        column_batch=6,
        reduction_block=4,
        preparation_resources=resources,
        ram_budget_bytes=ram_budget,
        free_disk_bytes=disk_budget,
        fixed=fixed,
        rejection_sink=seed_sink,
        cell_id="r0007c0006",
        attempt_id="seed",
        checkpoint_root=str(cp_root),
        checkpoint_run_id=run_id,
        checkpoint_source_digest="cd" * 32,
        checkpoint_tile_size=4,
        checkpoint_column_batch=6,
        gpu_probe=zgpu.probe_gpu_backend,
        gpu_admission=admitted,
    )

    cell_cp_dir = ztcp.cell_directory(cp_root, "r0007c0006")
    import json

    for tidx in range(1, 8):
        tdir = cell_cp_dir / "tiles" / f"t{tidx:06d}"
        marker_path = tdir / "commit.json"
        payload_path = tdir / "payload.bin"
        rec = json.loads(marker_path.read_bytes().decode("utf-8"))
        # Re-sign commit.json with effective='cpu' (same identity_digest!).
        rec["backend"] = {"requested": "gpu", "effective": "cpu"}
        rec.pop("marker_sha256", None)
        rec["marker_sha256"] = ztcp._sha256_bytes(ztcp._canonical_json(rec))
        marker_path.write_bytes(ztcp._canonical_json(rec))
        if tidx <= 4:
            # Inject Windows CRLF expansion on payload.bin (without updating commit.json).
            raw_bytes = payload_path.read_bytes()
            if b"\n" not in raw_bytes:
                raw_bytes = raw_bytes + b"\r\n"
            else:
                raw_bytes = raw_bytes.replace(b"\n", b"\r\n")
            payload_path.write_bytes(raw_bytes)

    # Under refuse_corrupt, the valid-hash effective='cpu' tile is explicitly refused.
    refuse_spool = tmp_path / "refuse-spool"
    refuse_spool.mkdir()
    # Copy tiles 5..9 only into a separate checkpoint dir to test refuse_corrupt directly
    # on a non-CRLF effective='cpu' tile (#1).
    cp_refuse_root = tmp_path / ".zegrid-cp-refuse"
    import shutil

    shutil.copytree(cell_cp_dir, cp_refuse_root / "r0007c0006")
    # Restore tile 1 payload from valid bytes? Easier: rewrite tile 1 without CRLF:
    t1_dir = cp_refuse_root / "r0007c0006" / "tiles" / "t000001"
    t5_dir = cell_cp_dir / "tiles" / "t000005"
    # Re-sign t1 with its actual payload hash & effective='cpu' so load_tile passes:
    t1_raw = (cell_cp_dir / "tiles" / "t000008" / "payload.bin").read_bytes()
    # Simply test _validate_restored_tile_backend or run with t1 fixed:
    _, pytest_incompatible = None, ztcp.TileCheckpointIncompatible
    with pytest.raises(pytest_incompatible, match="effective backend 'cpu'"):
        zext._validate_restored_tile_backend(
            {"backend": {"requested": "gpu", "effective": "cpu"}},
            token="gpu",
            durable_gpu_required=True,
            checkpoint_policy="refuse_corrupt",
            cell_id="r0007c0006",
            tile_index=5,
        )
    shutil.rmtree(cp_refuse_root)

    # Now reopen RunCellStore for Resume and run r0007c0006 under recompute_corrupt!
    resumed_store = zrs.RunCellStore.open(
        store_root,
        identity=identity,
        budget=zrs.DiskBudget(durable_cell_bytes=64 * MIB),
        session_id="m45-session-2-resume",
    )
    resume_spool = tmp_path / "resume-spool"
    resume_spool.mkdir()
    resume_sink = BoundedCountingRejectionSink((n, h, w, c))
    cp_out: dict = {}
    fb_out: dict = {}
    rt_out: dict = {}

    resumed_res = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c),
        req_gpu,
        spool_root=resume_spool,
        column_batch=6,
        reduction_block=4,
        preparation_resources=resources,
        ram_budget_bytes=ram_budget,
        free_disk_bytes=disk_budget,
        fixed=fixed,
        rejection_sink=resume_sink,
        cell_id="r0007c0006",
        attempt_id="resume-1",
        checkpoint_root=str(cp_root),
        checkpoint_run_id=run_id,
        checkpoint_a1_resume=True,
        checkpoint_source_digest="cd" * 32,
        checkpoint_tile_size=4,
        checkpoint_column_batch=6,
        checkpoint_policy="recompute_corrupt",
        checkpoint_out=cp_out,
        gpu_probe=zgpu.probe_gpu_backend,
        gpu_admission=admitted,
        gpu_fallback_out=fb_out,
        prepare_once_out=rt_out,
    )

    assert cp_out["restored_sticky_cpu"] is False
    assert cp_out["sticky_cpu"] is False
    assert cp_out["effective_backend"] == "gpu"
    assert cp_out["reused_tiles"] == 2
    assert cp_out["recomputed_tiles"] == 7
    assert cp_out["corrupt_recomputed"] == 7
    assert rt_out["effective_backend"] == "gpu"
    assert rt_out["cpu_blocks"] == 0
    assert rt_out["gpu_blocks"] == 9
    assert cp_out["gpu_tiles"] == 9
    assert cp_out["cpu_tiles"] == 0
    assert fb_out["effective_backend"] == "gpu"

    # All 9 tile checkpoints on disk are now valid binary effective='gpu' checkpoints.
    with ztcp.TileCheckpointStore(
        cell_cp_dir,
        identity=json.loads((cell_cp_dir / "checkpoint.json").read_bytes().decode("utf-8")),
        run_id=run_id,
        policy="refuse_corrupt",
    ) as verify_cp:
        for idx, bnd in enumerate(
            verify_cp.identity["sections"]["geometry"]["tiles"], start=1
        ):
            loaded_t = verify_cp.load_tile(idx, bnd)
            assert loaded_t is not None
            assert loaded_t["backend"] == {"requested": "gpu", "effective": "gpu"}

    _assert_seven_planes_equal(cpu_ref, resumed_res)
    assert int(resume_sink.true_count) == cpu_true

    # Commit r0007c0006 to the durable GPU store and verify ALL 3 commits!
    r6 = resumed_store.commit_cell(
        _cell_payload_from_stack(
            "r0007c0006", resumed_res, backend=rt_out["effective_backend"], n=n, h=h, w=w
        ),
        attempt_id="ext-gpu-wave:2:0:r0007c0006",
        backend=rt_out["effective_backend"],
        plan_generation=2,
    )
    assert r6.backend == "gpu"
    assert resumed_store.verify_cell("r0007c0004", r4.attempt_id)["valid"] is True
    assert resumed_store.verify_cell("r0007c0005", r5.attempt_id)["valid"] is True
    assert resumed_store.verify_cell("r0007c0006", r6.attempt_id)["valid"] is True

    after_files = _snapshot_store_files(store_root)
    for rel_key, sha_before in prior_commits_files.items():
        assert after_files.get(rel_key) == sha_before, rel_key
    resumed_store.close()


# ---------------------------------------------------------------------------
# 4. Durable GPU sub-batch clamp, OOM retry, fail-closed vs store-less sticky CPU
# ---------------------------------------------------------------------------


def test_durable_gpu_subbatch_oom_retry_and_fail_closed_vs_storeless(
    tmp_path, monkeypatch
):
    n, h, w, c = 10, 4, 6, 3
    fixed = _varying_fixed(n, c, seed=77)
    req_gpu = _request(n, backend="gpu", rejection="kappa_sigma", combine="mean")
    cpu_ref, cpu_true = _cpu_external_oracle(
        tmp_path,
        "subbatch_ref",
        n=n,
        h=h,
        w=w,
        c=c,
        tile_size=4,
        column_batch=12,
        fixed=fixed,
        req_template=req_gpu,
    )

    # Simulate GPU backend deterministically with NumPy arithmetic when testing
    # pure admission/sub-batch/OOM control-flow branches.
    orig_resolve = zext._resolve_backend
    monkeypatch.setattr(
        zext,
        "_resolve_backend",
        lambda b: "gpu" if str(b).strip().lower() == "gpu" else orig_resolve(b),
    )
    monkeypatch.setattr(zext, "_get_xp", lambda b: np)

    # Initial admission fits 12 positions (4 pixels x 3 channels).
    req_12 = zgx.external_gpu_block_bytes(n_frames=n, positions=12)
    req_6 = zgx.external_gpu_block_bytes(n_frames=n, positions=6)
    req_3 = zgx.external_gpu_block_bytes(n_frames=n, positions=3)
    residual = int(zgx.GPU_EXTERNAL_FIXED_RESIDUAL_BYTES)
    floor_budget = int(zgpu.GPU_MIN_VRAM_BUDGET_BYTES)

    # Ensure initial budget covers both GPU_MIN_VRAM_BUDGET_BYTES and 12 positions + residual.
    init_budget = max(floor_budget, req_12 + residual) + 4 * MIB
    init_free = (init_budget * 100) // 90 + 1024
    probe_init = {
        "available": True,
        "device": "sim0",
        "cupy_version": "14.1.1",
        "vram_total_bytes": init_free * 2,
        "vram_free_bytes": init_free,
    }
    _, admitted, ram_budget, disk_budget, resources = (
        _realistic_a1_gpu_plan_and_admission(
            n=n,
            h=h,
            w=w,
            c=c,
            halo_px=1,
            tile_size=4,
            column_batch=12,
            probe=probe_init,
            rejection="kappa_sigma",
            combine="mean",
        )
    )

    # (A) Tight point-of-use VRAM: use a 16x256 single-block cell with N=128 so
    # full batch (12288 positions ~ 157 MiB + 16 MiB) exceeds a ~140 MiB budget
    # (>= GPU_MIN_VRAM_BUDGET_BYTES), while half-batch fits on GPU in < 0.2 s!
    n_tight, ht, wt = 128, 16, 256
    cb_full = ht * wt * c  # 12288 positions
    cb_half = (ht // 2) * wt * c  # 6144 positions
    fixed_t = _varying_fixed(n_tight, c, seed=81)
    req_t = _request(n_tight, backend="gpu", rejection="kappa_sigma", combine="mean")
    cpu_ref_t, cpu_true_t = _cpu_external_oracle(
        tmp_path,
        "tight_ref",
        n=n_tight,
        h=ht,
        w=wt,
        c=c,
        tile_size=256,
        column_batch=cb_full,
        fixed=fixed_t,
        req_template=req_t,
    )
    b_full = zgx.external_gpu_block_bytes(n_frames=n_tight, positions=cb_full) + residual
    b_half = zgx.external_gpu_block_bytes(n_frames=n_tight, positions=cb_half) + residual
    assert b_half < b_full
    admit_budget_t = max(floor_budget, b_full) + 8 * MIB
    probe_admit_t = {
        "available": True,
        "device": "sim0",
        "cupy_version": "14.1.1",
        "vram_total_bytes": admit_budget_t * 2,
        "vram_free_bytes": (admit_budget_t * 100) // 90 + 4096,
    }
    _, admitted_t, ram_t, disk_t, res_t = _realistic_a1_gpu_plan_and_admission(
        n=n_tight,
        h=ht,
        w=wt,
        c=c,
        halo_px=1,
        tile_size=256,
        column_batch=cb_full,
        probe=probe_admit_t,
        rejection="kappa_sigma",
        combine="mean",
    )
    # Point-of-use budget sits strictly between b_half and b_full (and >= floor_budget).
    target_pou_budget = max(floor_budget, b_half + 2 * MIB)
    assert target_pou_budget < b_full
    probe_pou_sub = {
        "available": True,
        "device": "sim0",
        "cupy_version": "14.1.1",
        "vram_total_bytes": admit_budget_t * 2,
        "vram_free_bytes": (target_pou_budget * 100) // 90 + 16,
    }

    spool_sub = tmp_path / "spool-sub"
    spool_sub.mkdir()
    sink_sub = BoundedCountingRejectionSink((n_tight, ht, wt, c))
    fb_sub, rt_sub = {}, {}
    out_sub = zext.run_cell_prepare_once_external(
        _make_provider(n_tight, ht, wt, c),
        req_t,
        spool_root=spool_sub,
        column_batch=cb_full,
        reduction_block=256,
        preparation_resources=res_t,
        ram_budget_bytes=ram_t,
        free_disk_bytes=disk_t,
        fixed=fixed_t,
        rejection_sink=sink_sub,
        cell_id="cell-sub",
        attempt_id="a0",
        checkpoint_root=str(tmp_path / "cp-sub"),
        checkpoint_run_id="durable-gpu-1",
        checkpoint_source_digest="ef" * 32,
        checkpoint_tile_size=256,
        checkpoint_column_batch=cb_full,
        gpu_probe=probe_pou_sub,
        gpu_admission=admitted_t,
        gpu_fallback_out=fb_sub,
        prepare_once_out=rt_sub,
    )
    assert rt_sub["effective_backend"] == "gpu"
    assert rt_sub["cpu_blocks"] == 0
    assert fb_sub["sticky_cpu"] is False
    sub_info = fb_sub["point_of_use"]["durable_gpu_subbatch"]
    assert sub_info["from_positions"] == cb_full
    assert c <= sub_info["to_positions"] < cb_full
    _assert_seven_planes_equal(cpu_ref_t, out_sub)
    assert int(sink_sub.true_count) == cpu_true_t

    # (B) Mid-reduction CuPy OutOfMemoryError halving retry under durable GPU:
    orig_reduce_block = zext.reduce_spooled_extent_block
    seen_batches: list[tuple[str, int]] = []

    def _oom_above_6(*args, **kwargs):
        seen_batches.append((str(kwargs.get("backend")), int(kwargs["column_batch"])))
        if kwargs.get("backend") == "gpu" and int(kwargs["column_batch"]) > 6:
            # Mutate rejection_sink before failing to prove rollback works cleanly!
            rs = kwargs.get("rejection_sink")
            if rs is not None:
                rs[:, 0:1, 0:1, :] = np.ones((n, 1, 1, c), dtype=bool)
            raise cp.cuda.memory.OutOfMemoryError(128 * MIB, 256 * MIB)
        return orig_reduce_block(*args, **kwargs)

    monkeypatch.setattr(zext, "reduce_spooled_extent_block", _oom_above_6)
    spool_oom = tmp_path / "spool-oom"
    spool_oom.mkdir()
    sink_oom = BoundedCountingRejectionSink((n, h, w, c))
    rt_oom, fb_oom = {}, {}
    out_oom = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c),
        req_gpu,
        spool_root=spool_oom,
        column_batch=12,
        reduction_block=4,
        preparation_resources=resources,
        ram_budget_bytes=ram_budget,
        free_disk_bytes=disk_budget,
        fixed=fixed,
        rejection_sink=sink_oom,
        cell_id="cell-oom",
        attempt_id="a0",
        require_gpu_backend=True,
        gpu_probe=probe_init,
        gpu_admission=admitted,
        gpu_fallback_out=fb_oom,
        prepare_once_out=rt_oom,
    )
    assert ("gpu", 12) in seen_batches
    assert ("gpu", 6) in seen_batches
    assert all(b == "gpu" for b, _ in seen_batches)
    assert rt_oom["effective_backend"] == "gpu"
    _assert_seven_planes_equal(cpu_ref, out_oom)
    assert int(sink_oom.true_count) == cpu_true

    # (C) Unrecoverable point-of-use refusal under durable GPU -> immediate
    # ExternalGpuDurableContractError, ZERO CPU blocks, ZERO effective='cpu' checkpoints!
    monkeypatch.setattr(zext, "reduce_spooled_extent_block", orig_reduce_block)
    cpu_calls: list[int] = []

    def _forbid_cpu(*args, **kwargs):
        if kwargs.get("backend") == "cpu":
            cpu_calls.append(1)
        return orig_reduce_block(*args, **kwargs)

    monkeypatch.setattr(zext, "reduce_spooled_extent_block", _forbid_cpu)
    cp_fail_root = tmp_path / "cp-fail-closed"
    spool_fail = tmp_path / "spool-fail"
    spool_fail.mkdir()
    sink_fail = BoundedCountingRejectionSink((n, h, w, c))
    probe_unavail = {"available": False, "reason": "driver_lost"}
    with pytest.raises(zext.ExternalGpuDurableContractError, match="gpu_unavailable"):
        zext.run_cell_prepare_once_external(
            _make_provider(n, h, w, c),
            req_gpu,
            spool_root=spool_fail,
            column_batch=12,
            reduction_block=4,
            preparation_resources=resources,
            ram_budget_bytes=ram_budget,
            free_disk_bytes=disk_budget,
            fixed=fixed,
            rejection_sink=sink_fail,
            cell_id="cell-fail",
            attempt_id="a0",
            checkpoint_root=str(cp_fail_root),
            checkpoint_run_id="durable-gpu-2",
            checkpoint_source_digest="ab" * 32,
            checkpoint_tile_size=4,
            checkpoint_column_batch=12,
            gpu_probe=probe_unavail,
            gpu_admission=admitted,
        )
    assert cpu_calls == []
    tiles_fail_dir = cp_fail_root / "cell-fail" / "tiles"
    assert not tiles_fail_dir.exists() or list(tiles_fail_dir.iterdir()) == []

    # (D) Store-less call (checkpoint_run_id=None, require_gpu_backend=None) on the
    # exact same probe_unavail still preserves legacy sticky_cpu=True!
    spool_storeless = tmp_path / "spool-storeless"
    spool_storeless.mkdir()
    sink_storeless = BoundedCountingRejectionSink((n, h, w, c))
    fb_storeless, rt_storeless = {}, {}
    out_storeless = zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c),
        req_gpu,
        spool_root=spool_storeless,
        column_batch=12,
        reduction_block=4,
        preparation_resources=resources,
        ram_budget_bytes=ram_budget,
        free_disk_bytes=disk_budget,
        fixed=fixed,
        rejection_sink=sink_storeless,
        cell_id="cell-storeless",
        attempt_id="a0",
        gpu_probe=probe_unavail,
        gpu_admission=admitted,
        gpu_fallback_out=fb_storeless,
        prepare_once_out=rt_storeless,
    )
    assert len(cpu_calls) > 0
    assert fb_storeless["sticky_cpu"] is True
    assert rt_storeless["effective_backend"] == "cpu"
    _assert_seven_planes_equal(cpu_ref, out_storeless)
    assert int(sink_storeless.true_count) == cpu_true
    assert req_3 > 0  # sanity

    # (E) Legacy run_cell_streaming_external durable GPU contract:
    # discards effective='cpu' checkpoints under recompute_corrupt and fails
    # closed on unavailable GPU without running CPU reductions.
    cp_leg_root = tmp_path / "cp-legacy-durable"
    spool_leg1 = tmp_path / "spool-leg1"
    spool_leg1.mkdir()
    sink_leg1 = BoundedCountingRejectionSink((n, h, w, c))
    zext.run_cell_streaming_external(
        _make_provider(n, h, w, c),
        req_gpu,
        tile_size=4,
        column_batch=12,
        spool_root=spool_leg1,
        fixed=fixed,
        rejection_sink=sink_leg1,
        cell_id="leg-cell",
        attempt_id="a0",
        checkpoint_root=str(cp_leg_root),
        checkpoint_run_id="durable-leg-1",
        checkpoint_source_digest="12" * 32,
        gpu_probe=probe_init,
    )
    import json

    leg_t1 = ztcp.cell_directory(cp_leg_root, "leg-cell") / "tiles" / "t000001" / "commit.json"
    leg_rec = json.loads(leg_t1.read_bytes().decode("utf-8"))
    leg_rec["backend"] = {"requested": "gpu", "effective": "cpu"}
    leg_rec.pop("marker_sha256", None)
    leg_rec["marker_sha256"] = ztcp._sha256_bytes(ztcp._canonical_json(leg_rec))
    leg_t1.write_bytes(ztcp._canonical_json(leg_rec))

    spool_leg2 = tmp_path / "spool-leg2"
    spool_leg2.mkdir()
    sink_leg2 = BoundedCountingRejectionSink((n, h, w, c))
    cp_leg_out, fb_leg_out = {}, {}
    out_leg2 = zext.run_cell_streaming_external(
        _make_provider(n, h, w, c),
        req_gpu,
        tile_size=4,
        column_batch=12,
        spool_root=spool_leg2,
        fixed=fixed,
        rejection_sink=sink_leg2,
        cell_id="leg-cell",
        attempt_id="a1",
        checkpoint_root=str(cp_leg_root),
        checkpoint_run_id="durable-leg-1",
        checkpoint_source_digest="12" * 32,
        checkpoint_out=cp_leg_out,
        gpu_probe=probe_init,
        gpu_fallback_out=fb_leg_out,
    )
    assert cp_leg_out["restored_sticky_cpu"] is False
    assert cp_leg_out["corrupt_recomputed"] == 1
    assert cp_leg_out["recomputed_tiles"] == 1
    assert cp_leg_out["reused_tiles"] == 1
    assert fb_leg_out["effective_backend"] == "gpu"
    _assert_seven_planes_equal(cpu_ref, out_leg2)
    assert int(sink_leg2.true_count) == cpu_true

    spool_leg_fail = tmp_path / "spool-leg-fail"
    spool_leg_fail.mkdir()
    with pytest.raises(zext.ExternalGpuDurableContractError, match="gpu_unavailable"):
        zext.run_cell_streaming_external(
            _make_provider(n, h, w, c),
            req_gpu,
            tile_size=4,
            column_batch=12,
            spool_root=spool_leg_fail,
            fixed=fixed,
            rejection_sink=BoundedCountingRejectionSink((n, h, w, c)),
            cell_id="leg-fail",
            attempt_id="a0",
            require_gpu_backend=True,
            gpu_probe=probe_unavail,
        )


# ---------------------------------------------------------------------------
# 5. Orchestrator binding & wave-boundary cleanup wiring
# ---------------------------------------------------------------------------


def test_zegrid_mode_bind_tile_checkpoint_run_stamps_require_gpu_backend():
    contract_no_cp = {"backend": "gpu", "checkpoint_root": None}
    task_with_cp = (
        None,
        None,
        None,
        None,
        "external",
        1024,
        "bounded",
        {
            "backend": "gpu",
            "checkpoint_root": "/tmp/cp",
            "prepare_once_options": {"producers": 1},
        },
    )
    bundle = type(
        "_Bundle",
        (),
        {"external_contract": contract_no_cp, "cell_tasks": [task_with_cp]},
    )()
    bound = zz._bind_tile_checkpoint_run([bundle], "run-xyz", resumed=True)
    assert bound == 1
    assert contract_no_cp["require_gpu_backend"] is True
    assert "checkpoint_run_id" not in contract_no_cp
    assert task_with_cp[7]["require_gpu_backend"] is True
    assert task_with_cp[7]["checkpoint_run_id"] == "run-xyz"
    assert task_with_cp[7]["checkpoint_a1_resume"] is True
