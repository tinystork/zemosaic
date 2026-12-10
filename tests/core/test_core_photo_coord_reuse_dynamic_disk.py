"""ZM-WCS-DYNAMIC-DISK-R8 — dynamic, per-run fail-closed disk admission.

The R7 prototype had an arbitrary FIXED 8 GiB aggregate cap, so an M45-scale
run (~1822 frames at 1920x1080) could never be admitted even on a 1 TB disk.
R8 replaces it with an EXACT worst-case budget derived from the planned frame
entries, admitted against the measured free space of the QUALIFIED scratch
volume, with the existing 16 GiB residual margin.

What this module proves (and what it does not):

* PLAN computes the exact worst case (every planned entry, including the frame
  that later becomes the reference) and admits near the boundary
  (``need == free``) while refusing one byte short;
* the ledger budget IS that declared need -- never a fixed number, never the
  volume's free space -- so writes are bounded by the declaration;
* unknown free space, unqualified/network/removable volumes and an unmeasurable
  volume refuse with a bounded ``reason`` whose ``refusal_domain`` is ``disk``,
  visibly distinct from the experimental GPU-route refusal;
* the free-space probe measures the QUALIFIED volume (mountpoint / resolved
  Win32 volume), with source-level Windows coverage on any host;
* a runtime ENOSPC / short write / failed rename degrades safely: the partial
  temp is removed, the ledger is refunded, nothing partial is ever readable,
  the caller keeps its freshly computed value, and the writer stops instead of
  hammering a full disk;
* cancellation / a gauge failure removes the run scratch, and a disk refusal
  does NOT change the independent GPU pairs admission or the science.

There is no real Windows/NTFS or CUDA device here: the Windows volume/free
paths are exercised at source level with injected probes, and the GPU route is
a fake owner handle. Neither is a qualification claim.
"""

from __future__ import annotations

import errno
import json
import os
import sys

import numpy as np
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from astropy.wcs import WCS  # noqa: E402

from zemosaic.core.zegrid import coord_reuse as zcr  # noqa: E402
from zemosaic.core.zegrid import execution as zxe  # noqa: E402
from zemosaic.core.zegrid import geometry as zg  # noqa: E402
from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402
from zemosaic.core.zegrid.executor import ExecutorConfig  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
FREE_PLENTY = 1 << 50


@pytest.fixture(autouse=True)
def _isolate():
    zcr.shutdown(None)
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass
    yield
    zcr.shutdown(None)
    try:
        zgph.init_client(None)
    except Exception:  # noqa: BLE001
        pass


def _request(root, **kw):
    """A request with the product's 16 GiB residual margin and no fixed cap."""
    kw.setdefault("free_space_margin_bytes", 16 * GIB)
    return zcr.CoordReuseRequest(enabled=True, scratch_root=str(root), **kw)


def _start(tmp_path, out_shape=(64, 64), **kw):
    req = _request(tmp_path, **kw)
    plan = zcr.plan_coord_reuse(
        req, entry_bytes=[zcr.entry_bytes_for(out_shape)],
        free_bytes=kw.pop("free_bytes", FREE_PLENTY),
    )
    assert plan.enabled, plan.reason
    payload, why = zcr.begin(plan)
    assert payload is not None, why
    return plan, payload


def _entries(payload):
    out = []
    for root, _dirs, files in os.walk(payload["entries_dir"]):
        for name in files:
            if name.endswith(".zwr"):
                out.append(os.path.join(root, name))
    return sorted(out)


def _temps(payload):
    out = []
    for root, _dirs, files in os.walk(payload["entries_dir"]):
        for name in files:
            if name.endswith(".tmp"):
                out.append(os.path.join(root, name))
    return sorted(out)


def _pair(size=32):
    src = WCS(naxis=2)
    src.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src.wcs.crpix = [size / 2 + 0.5, size / 2 + 0.5]
    src.wcs.crval = [210.0, 54.0]
    src.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
    src.array_shape = (size, size)
    pat = WCS(src.to_header(relax=True))
    pat.wcs.crpix = [size + 0.87, size + 0.21]
    pat.array_shape = (size, size)
    return src, pat


# ---------------------------------------------------------------------------
# 1. PLAN: exact worst case, M45 scale, near-boundary admission
# ---------------------------------------------------------------------------

M45_FRAMES = 1822
M45_SHAPE = (1080, 1920)


def test_m45_scale_worst_case_is_exact_and_admitted_at_the_boundary():
    one = zcr.entry_bytes_for(M45_SHAPE)
    entries = [one] * M45_FRAMES
    request = _request(None)
    margin = request.free_space_margin_bytes

    admitted = zcr.plan_coord_reuse(
        request, entry_bytes=entries,
        free_bytes=sum(entries) + margin,
    )
    assert admitted.enabled is True, admitted.reason
    assert admitted.planned_entries == M45_FRAMES
    # EXACT: one header+coords+mask per planned frame, nothing double counted.
    assert admitted.required_bytes == one * M45_FRAMES
    # The ledger budget is the declared need, not the free space and not 8 GiB.
    assert admitted.budget_bytes == admitted.required_bytes
    assert admitted.budget_bytes != admitted.free_bytes_at_plan
    assert admitted.budget_mode == "dynamic"
    assert admitted.required_bytes + margin == admitted.free_bytes_at_plan
    # This is exactly the run the fixed 8 GiB cap could never admit.
    assert admitted.required_bytes > 8 * GIB

    refused = zcr.plan_coord_reuse(
        request, entry_bytes=entries,
        free_bytes=sum(entries) + margin - 1,
    )
    assert refused.enabled is False
    assert refused.reason == "insufficient_free_space"
    assert refused.free_bytes_at_plan == sum(entries) + margin - 1
    assert refused.budget_bytes == refused.required_bytes
    block = zcr.diagnostic(refused, {}, scratch_removed=False, request=request)
    assert block["refusal_domain"] == "disk"
    assert block["admission_need_bytes"] == sum(entries) + margin


def test_reference_frame_is_planned_like_every_other_frame():
    one = zcr.entry_bytes_for((64, 64))
    for n in (1, 5, 17):
        plan = zcr.plan_coord_reuse(
            _request(None), entry_bytes=[one] * n, free_bytes=FREE_PLENTY,
        )
        assert plan.enabled and plan.planned_entries == n
        # The reference is one of these n entries; no entry is dropped.
        assert plan.required_bytes == one * n
        assert plan.entry_max_bytes == one


def test_budget_is_not_the_available_space():
    one = zcr.entry_bytes_for((64, 64))
    plan = zcr.plan_coord_reuse(
        _request(None), entry_bytes=[one] * 4,
        free_bytes=FREE_PLENTY,  # absurdly large volume
    )
    assert plan.enabled
    assert plan.budget_bytes == one * 4
    assert plan.budget_bytes < plan.free_bytes_at_plan


def test_unknown_free_space_is_a_refusal_never_an_assumption(monkeypatch):
    monkeypatch.setattr(zcr, "scratch_free_bytes", lambda *a, **k: None)
    plan = zcr.plan_coord_reuse(
        _request(None), entry_bytes=[zcr.entry_bytes_for((32, 32))],
    )
    assert plan.enabled is False
    assert plan.reason == "free_space_unknown"
    block = zcr.diagnostic(plan, {}, scratch_removed=None, request=_request(None))
    assert block["refusal_domain"] == "disk"
    assert block["free_bytes_at_plan"] is None


def test_network_and_removable_volumes_refuse_with_disk_domain(tmp_path, monkeypatch):
    """The volume gate is unchanged; R8 only labels the refusal domain."""
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(
        zcr, "_posix_mounts",
        lambda: [(str(tmp_path), "nfs4"), ("/", "ext4")],
    )
    plan = zcr.plan_coord_reuse(
        _request(run), entry_bytes=[zcr.entry_bytes_for((32, 32))],
        free_bytes=FREE_PLENTY,
    )
    assert plan.enabled is False
    assert plan.reason == "network_filesystem"
    assert zcr.diagnostic(
        plan, {}, scratch_removed=None, request=_request(run)
    )["refusal_domain"] == "disk"

    # Source-level Win32 drive types: removable / network / CD-ROM / ramdisk.
    for drive_type, expected in (
        (2, "removable_volume"),
        (4, "network_volume"),
        (5, "cdrom_volume"),
        (6, "ramdisk_volume"),
    ):
        ok, reason, _fs = zcr._qualify_windows_volume(
            "D:\\", drive_type, "NTFS", True
        )
        assert ok is False and reason == expected
        assert reason in zcr._DISK_REFUSAL_REASONS
    ok, reason, _fs = zcr._qualify_windows_volume(
        "\\\\server\\share", 3, "NTFS", True
    )
    assert ok is False and reason == "network_path"
    assert zcr._refusal_domain(reason) == "disk"


def test_gpu_route_refusal_is_labelled_gpu_not_disk():
    plan = zcr.plan_coord_reuse(
        zcr.CoordReuseRequest(enabled=True, scratch_root=None),
        entry_bytes=[zcr.entry_bytes_for((32, 32))],
        gpu_requested=True,
        free_bytes=FREE_PLENTY,
    )
    assert plan.enabled is False
    assert plan.reason == "gpu_requested_not_qualified"
    assert zcr.diagnostic(plan, {}, scratch_removed=None)["refusal_domain"] == "gpu"


# ---------------------------------------------------------------------------
# 2. Free-space measurement is on the QUALIFIED volume
# ---------------------------------------------------------------------------

def test_posix_free_space_uses_the_qualified_mountpoint(tmp_path, monkeypatch):
    mount = tmp_path / "mnt"
    mount.mkdir()
    scratch = mount / "run"
    scratch.mkdir()
    mounts = [(str(mount), "ext4"), ("/", "ext4")]

    class _Stat:
        f_bavail = 1234
        f_frsize = 4096
        f_bsize = 4096

    seen = []
    monkeypatch.setattr(zcr.os, "statvfs", lambda p: seen.append(p) or _Stat())
    free = zcr.scratch_free_bytes(str(scratch), mounts=mounts, platform_name="posix")
    assert free == 1234 * 4096
    # Measured at the mountpoint of THAT volume, not a parent or the path itself.
    assert os.path.realpath(seen[0]) == os.path.realpath(str(mount))


def test_windows_free_space_uses_the_resolved_volume(tmp_path, monkeypatch):
    """Source-level Windows path: GetDiskFreeSpaceExW on the real volume."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    asked = []
    monkeypatch.setattr(zcr, "_windows_free_bytes",
                        lambda vol: asked.append(vol) or 987_654_321)
    free = zcr.scratch_free_bytes(
        str(scratch), platform_name="nt", volume_root=lambda _p: "C:\\",
    )
    assert free == 987_654_321
    assert asked == ["C:\\"]


def test_windows_unknown_volume_falls_back_then_refuses(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(zcr, "_windows_free_bytes", lambda vol: None)
    monkeypatch.setattr(zcr.shutil, "disk_usage",
                        lambda _p: (_ for _ in ()).throw(OSError("gone")))
    assert zcr.scratch_free_bytes(
        str(scratch), platform_name="nt", volume_root=lambda _p: None,
    ) is None


# ---------------------------------------------------------------------------
# 3. Runtime disk failures degrade safely (no residue, no partial science)
# ---------------------------------------------------------------------------

def _baseline():
    src, pat = _pair()
    base, base_reset = zxe.geometric_coords(src, pat, (64, 64), (32, 32))
    return src, pat, base, base_reset


def test_enospc_degrades_stops_writing_and_leaves_no_residue(
    tmp_path, monkeypatch
):
    src, pat, base, base_reset = _baseline()
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)

    calls = []

    def _enospc(path, header, coords, reset):
        calls.append(path)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(zcr, "_write_entry", _enospc)
    got, reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    # Science value is the freshly computed one, never a partial cache entry.
    assert np.array_equal(got, base, equal_nan=True)
    assert np.array_equal(reset, base_reset)

    snap = zcr.snapshot()
    assert snap["writes"] == 0
    assert snap["committed"] == 0 and snap["reserved"] == 0
    assert snap["degraded"] >= 1
    assert snap["skip.free_space"] == 1
    assert snap["damaged"] is False          # an advisory disk failure is not
    assert _entries(payload) == []           # ... a corrupt ledger
    assert _temps(payload) == []

    # A second frame does NOT retry the full disk: the writer degraded for the
    # rest of the run instead of hammering it.
    got2, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f2.fits"
    )
    assert np.array_equal(got2, base, equal_nan=True)
    assert len(calls) == 1
    assert zcr.snapshot()["skip.free_space"] == 2
    assert _entries(payload) == []

    zcr.set_role(zcr.ROLE_PAIRS)
    miss, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(miss, base, equal_nan=True)
    assert zcr.snapshot()["hits"] == 0


def test_short_write_never_publishes_a_partial_entry(tmp_path, monkeypatch):
    src, pat, base, _reset = _baseline()
    _plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)

    real = zcr._write_entry

    def _torn(path, header, coords, reset):
        # A torn payload: bytes hit the disk, then the write fails.
        with open(path, "wb") as fh:
            fh.write(b"ZMWCSR01" + b"\x00" * 32)
        raise OSError(errno.EIO, "short write")

    monkeypatch.setattr(zcr, "_write_entry", _torn)
    got, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, base, equal_nan=True)
    assert _entries(payload) == [] and _temps(payload) == []
    snap = zcr.snapshot()
    assert snap["writes"] == 0 and snap["committed"] == 0
    assert snap["degraded"] >= 1

    # Restoring the real writer works: the scratch was NOT poisoned.
    monkeypatch.setattr(zcr, "_write_entry", real)
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert len(_entries(payload)) == 1
    zcr.set_role(zcr.ROLE_PAIRS)
    hit, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(hit, base, equal_nan=True)


def test_failed_rename_leaves_no_entry_and_no_temp(tmp_path, monkeypatch):
    src, pat, base, _reset = _baseline()
    plan, payload = _start(tmp_path)
    zcr.set_role(zcr.ROLE_COUNTS)

    def _boom(_src, _dst):
        raise OSError(errno.EACCES, "rename refused")

    monkeypatch.setattr(zcr.os, "replace", _boom)
    got, _ = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, base, equal_nan=True)
    assert _entries(payload) == [] and _temps(payload) == []
    snap = zcr.snapshot()
    assert snap["committed"] == 0 and snap["reserved"] == 0
    assert snap["peak_committed"] <= plan.budget_bytes
    assert snap["degraded"] >= 1


def test_cancellation_removes_the_scratch_and_recomputes(tmp_path):
    src, pat, base, base_reset = _baseline()
    plan, payload = _start(tmp_path)
    scratch = payload["scratch"]
    zcr.set_role(zcr.ROLE_COUNTS)
    zxe.geometric_coords(src, pat, (64, 64), (32, 32), frame_ref="f1.fits")
    assert len(_entries(payload)) == 1

    # The gauge lifecycle ``finally`` (cancellation / exception) closes it.
    assert zcr.close_session() is True
    assert zcr.active() is None
    assert not os.path.exists(scratch)
    assert sorted(
        p for p in os.listdir(str(tmp_path)) if p.startswith("zm-wcs-reuse-")
    ) == []

    got, reset = zxe.geometric_coords(
        src, pat, (64, 64), (32, 32), frame_ref="f1.fits"
    )
    assert np.array_equal(got, base, equal_nan=True)
    assert np.array_equal(reset, base_reset)
    assert zcr.snapshot() == {}


# ---------------------------------------------------------------------------
# 4. Gauge: a disk refusal does not change GPU admission or the science
# ---------------------------------------------------------------------------

_TINY_ARRAYS: dict = {}


def _tiny_decode(frame):
    return _TINY_ARRAYS[frame.frame_id.logical_path]


def _tiny_gauge_setup(size=32):
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    base = 1.0 + 0.5 * np.exp(
        -((xx - 16.0) ** 2 + (yy - 18.0) ** 2) / (2 * 9.0 ** 2)
    )
    frames = []
    arrays = {}
    for i, (shift, gain) in enumerate([(0.0, 1.0), (1.0, 1.05), (1.5, 0.97)]):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crpix = [16.5 + shift, 16.5]
        w.wcs.crval = [210.0, 54.0]
        w.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        w.array_shape = (size, size)
        fid = f"f{i}"
        frames.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(fid), source_path=fid,
                shape_hw=(size, size),
                wcs_header=w.to_header(relax=True).tostring(),
            )
        )
        img = gain * base + rng.normal(0.0, 0.001, size=(size, size))
        arrays[fid] = np.stack([img, 0.9 * img, 1.1 * img], axis=-1).astype(
            np.float32
        )
    canvas = zg.build_canvas(frames)
    config = ExecutorConfig().science_config()
    _TINY_ARRAYS.clear()
    _TINY_ARRAYS.update(arrays)
    return frames, canvas, config, _tiny_decode


class _FakeGpuHandle:
    """A usable owner handle without a device, a spawn or any CUDA call."""

    def __init__(self) -> None:
        self.enabled = True
        self.workers = 2
        self.shared_bytes = 123456
        self.reason = None
        self._ctx = None

    def client_payload(self):
        return {"fake": True}

    def diagnostics(self):
        return {
            "enabled": True,
            "reason": None,
            "experimental": True,
            "parity": "unqualified_empirical_f32",
            "scope": "pairs_interpolation_only",
            "owner_pid": 4242,
            "owner_identity": {
                "device": "fake-device", "uuid": "GPU-FAKE", "pci_bus_id": None,
            },
            "slots": 2,
            "slot_bytes": 1,
            "staging_bytes": 1,
            "owner_temp_bytes": 1,
            "shared_bytes": 123456,
            "owner_baseline_bytes": 1,
            "coexisting_bytes": 0,
            "device_bound_bytes": 1,
            "vram_free_bytes": 1,
            "workers": 2,
            "preflight": {},
            "timings": {},
        }

    def close(self):
        pass


def _pairs_plan(frames, canvas, config, workers=2):
    ordered = sorted(frames, key=lambda f: f.frame_id)
    model = zph.gauge_memory_model(
        canvas, ordered,
        normalization=getattr(config, "normalization", None),
        weighting=getattr(config, "weighting", None),
    )
    bbox = {
        str(f.frame_id.logical_path): int(
            zph._bbox_area(zph._footprint_bbox(f, canvas))
        )
        for f in ordered
    }
    return zph.gauge_pairs_adaptive_plan(
        model, ordered, canvas,
        requested_workers=workers,
        decision_budget_bytes=10 ** 12,
        conservative_workers=workers,
        bbox_by_frame=bbox,
    )


def test_disk_refusal_keeps_gpu_admission_and_science_identical(
    tmp_path, monkeypatch
):
    frames, canvas, config, decode = _tiny_gauge_setup()
    plan = _pairs_plan(frames, canvas, config)
    budget = 10 ** 12
    activations = []

    def _activate(**kwargs):
        activations.append(kwargs)
        return _FakeGpuHandle()

    monkeypatch.setattr(zgph, "activate", _activate)
    gpu = {
        "requested": True,
        "eligible_device": True,
        "expected_uuid": "GPU-FAKE",
        "expected_pci": None,
    }

    # Reference: no coordinate scratch at all.
    diag_ref: dict = {}
    ref, ids_ref = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "ref"), workers=2,
        diagnostics=diag_ref, pairs_plan=plan, pairs_budget_bytes=budget,
        gpu_photometry=gpu,
    )

    # Same run, default-on request but the qualified volume has no room.
    monkeypatch.setattr(zcr, "scratch_free_bytes", lambda *a, **k: 0)
    diag_disk: dict = {}
    got, ids_got = zph.compute_global_gauge(
        frames, canvas, decode, config, str(tmp_path / "disk"), workers=2,
        diagnostics=diag_disk, pairs_plan=plan, pairs_budget_bytes=budget,
        gpu_photometry=gpu, coord_reuse=zcr.default_request(),
    )

    assert ids_ref == ids_got
    assert ref.reference_index == got.reference_index
    assert np.array_equal(ref.weights, got.weights, equal_nan=True)
    assert np.array_equal(ref.coefficients, got.coefficients, equal_nan=True)
    assert np.array_equal(ref.norm_active, got.norm_active)
    assert np.array_equal(ref.weight_active, got.weight_active)

    block = diag_disk["coord_reuse"]
    assert block["enabled"] is False
    assert block["reason"] == "insufficient_free_space"
    assert block["refusal_domain"] == "disk"
    assert block["budget_mode"] == "dynamic"
    assert block["planned_worst_case_bytes"] > 0
    assert block["free_bytes_at_plan"] == 0
    assert block["budget_bytes"] == block["planned_worst_case_bytes"]
    assert "coord_reuse" not in diag_ref

    # The GPU pairs admission still ran, with the SAME request as without the
    # cache: a disk refusal never forces a GPU->CPU fallback by itself.
    assert len(activations) == 2
    keys = ("requested", "eligible_device", "expected_uuid", "expected_pci",
            "task_shapes", "workers", "budget_bytes", "reservations",
            "coexisting_bytes")
    assert {k: activations[0][k] for k in keys} == {
        k: activations[1][k] for k in keys
    }
    routes_ref = diag_ref["gpu_photometry"]
    routes_disk = diag_disk["gpu_photometry"]
    for key in ("enabled", "reason", "routes", "fallback", "max_in_flight"):
        assert routes_ref[key] == routes_disk[key], key


def test_gauge_cancellation_leaves_no_scratch(tmp_path, monkeypatch):
    """A decode failure aborts the gauge, but the run scratch is still removed."""
    frames, canvas, config, _decode = _tiny_gauge_setup()
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setattr(zcr.tempfile, "gettempdir", lambda: str(root))

    def _explode(_frame):
        raise RuntimeError("cancelled by owner")

    with pytest.raises(RuntimeError, match="cancelled by owner"):
        zph.compute_global_gauge(
            frames, canvas, _explode, config, str(tmp_path / "out"), workers=1,
            coord_reuse=zcr.default_request(),
        )
    assert [
        p for p in os.listdir(str(root)) if p.startswith("zm-wcs-reuse-")
    ] == []


# ---------------------------------------------------------------------------
# 5. No fixed cap survives anywhere in the product surface
# ---------------------------------------------------------------------------

def test_no_fixed_scratch_cap_and_no_budget_env_knob():
    assert not hasattr(zcr, "DEFAULT_MAX_SCRATCH_BYTES")
    request = zcr.default_request()
    assert request.max_scratch_bytes is None
    assert request.free_space_margin_bytes == 16 * GIB
    # The only environment knob is the on/off opt-out.
    assert zcr.WCS_REUSE_ENV == "ZEMOSAIC_ZEGRID_WCS_REUSE"
    assert sorted(
        name for name in dir(zcr) if "BUDGET" in name.upper()
    ) == []
