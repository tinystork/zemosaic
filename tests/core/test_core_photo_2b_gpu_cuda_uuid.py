"""ZM-PHOTO-GPU-ADMISSION-P1 — CUDA property UUID ABI + refusal diagnostics.

The Windows refusal was ``probe_identity_mismatch``: CuPy 14.1.1 returned the
``cudaDeviceProp.uuid`` ``char[16]`` field as **19 bytes**; the value's first 16
bytes normalise exactly to the ``nvidia-smi`` UUID, the full 19 bytes to
``None``. These tests pin the bounded correction:

* ONE helper (``cuda_prop_uuid``) owns the CUDA-ABI rule and is used by BOTH the
  M1 probe and the photometry owner;
* existing textual representations (including 16/32/36/40-byte ASCII ``bytes``)
  keep their current meaning — no global first-16 truncation;
* short / unsupported / ambiguous values stay fail-closed;
* the identity gate is NOT bypassed (a different 16-byte prefix still refuses);
* GPU OFF still probes nothing and invents no metadata;
* the run-start and gauge-pairs refusal WARNs carry bounded, actionable state.

No CUDA hardware, no CuPy, no Windows run: the runtime is a faithful fake.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import types

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import gpu as zgpu  # noqa: E402
from zemosaic.core.zegrid import gpu_device_selection as gds  # noqa: E402

UUID_WIN = "GPU-bf9434ff-e8e5-3f04-10d7-9a6bd41a5a6e"
# exact bytes captured from CuPy 14.1.1 props['uuid'] on Windows
WIN19 = bytes.fromhex("bf9434ffe8e53f0410d79a6bd41a5a6e633f01")
UUID_OTHER = "GPU-11111111-2222-3333-4444-555555555555"
OTHER16 = bytes.fromhex("11111111222233334444555555555555")

SMI_ONE = {
    "available": True,
    "error": None,
    "devices": [{
        "index": 0,
        "uuid": UUID_WIN,
        "pci_bus_id": "0000:01:00.0",
        "name": "NVIDIA GeForce RTX 3070 Laptop GPU",
    }],
}


@pytest.fixture()
def clean_cuda_env():
    keys = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")
    saved = {k: (k in os.environ, os.environ.get(k)) for k in keys}
    for k in keys:
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, (present, value) in saved.items():
            if present:
                os.environ[k] = value  # type: ignore[assignment]
            else:
                os.environ.pop(k, None)


def _install_fake_cupy(monkeypatch, raw_uuid):
    """Minimal CuPy runtime shaped like the Windows capture (one device)."""

    state = {"current": 0}

    class _Runtime:
        def getDeviceCount(self):
            return 1

        def getDevice(self):
            return state["current"]

        def getDeviceProperties(self, idx):
            return {
                "name": "NVIDIA GeForce RTX 3070 Laptop GPU",
                "uuid": raw_uuid,
                "major": 8,
                "minor": 6,
                "pciBusID": 1,  # int fallback defect stays latent, not exercised
            }

        def memGetInfo(self):
            return (4 * 1024 ** 3, 8 * 1024 ** 3)

        def deviceGetPCIBusId(self, idx):
            return b"0000:01:00.0"

    class _Device:
        def __init__(self, idx):
            self.idx = int(idx)

        def __enter__(self):
            self.prev = state["current"]
            state["current"] = self.idx
            return self

        def __exit__(self, *exc):
            state["current"] = self.prev
            return False

    fake = types.ModuleType("cupy")
    fake.__version__ = "14.1.1"
    fake.cuda = types.SimpleNamespace(runtime=_Runtime(), Device=_Device)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(zgpu, "canonical_gpu_available", lambda: True)


# ---------------------------------------------------------------------------
# 1. the shared helper: ABI bounds, not a global relaxation
# ---------------------------------------------------------------------------
def test_cuda_prop_uuid_16_bytes_unchanged():
    uuid, meta = gds.cuda_prop_uuid({"uuid": WIN19[:16]})
    assert uuid == UUID_WIN
    assert meta == {"uuid_raw_type": "bytes", "uuid_raw_len": 16}


def test_cuda_prop_uuid_captured_19_bytes_uses_first_16():
    uuid, meta = gds.cuda_prop_uuid({"uuid": WIN19})
    assert uuid == UUID_WIN
    assert meta == {"uuid_raw_type": "bytes", "uuid_raw_len": 19}
    # the generic normaliser keeps its contract: full 19 bytes -> None
    assert gds.normalize_uuid(WIN19) is None


def test_cuda_prop_uuid_15_bytes_fail_closed():
    uuid, meta = gds.cuda_prop_uuid({"uuid": WIN19[:15]})
    assert uuid is None
    assert meta == {"uuid_raw_type": "bytes", "uuid_raw_len": 15}


def test_cuda_prop_uuid_ascii_32_byte_uuid_bytes_preserved():
    raw = UUID_WIN.replace("GPU-", "").replace("-", "").encode("ascii")
    assert len(raw) == 32
    uuid, meta = gds.cuda_prop_uuid({"uuid": raw})
    assert uuid == UUID_WIN
    assert meta == {"uuid_raw_type": "bytes", "uuid_raw_len": 32}
    # a dashed ASCII form (40 bytes) is also textual, never truncated
    dashed = UUID_WIN.encode("ascii")
    assert gds.cuda_prop_uuid({"uuid": dashed})[0] == UUID_WIN


def test_cuda_prop_uuid_ambiguous_printable_ascii_refused():
    raw = b"GPU-this-is-not-a-uuid-yet"
    assert len(raw) > 16 and raw.isascii() and raw.decode().isprintable()
    assert gds.cuda_prop_uuid({"uuid": raw})[0] is None


def test_cuda_prop_uuid_unsupported_and_absent_refused():
    assert gds.cuda_prop_uuid({"uuid": 1}) == (
        None, {"uuid_raw_type": "int", "uuid_raw_len": None})
    assert gds.cuda_prop_uuid({"uuid": None}) == (
        None, {"uuid_raw_type": None, "uuid_raw_len": None})
    assert gds.cuda_prop_uuid({}) == (
        None, {"uuid_raw_type": None, "uuid_raw_len": None})
    assert gds.cuda_prop_uuid({"uuid": UUID_WIN})[0] == UUID_WIN  # str unchanged


# ---------------------------------------------------------------------------
# 2. both product extraction sites go through the SAME helper
# ---------------------------------------------------------------------------
def test_probe_and_owner_extract_the_same_identity(monkeypatch):
    _install_fake_cupy(monkeypatch, WIN19)

    probe = zgpu.probe_gpu_backend(0)
    assert probe["available"] is True
    assert probe["uuid"] == UUID_WIN
    assert probe["uuid_raw_type"] == "bytes"
    assert probe["uuid_raw_len"] == 19

    from zemosaic.core.zegrid import gpu_photometry as zgph

    owner_uuid, owner_meta = zgph._uuid_from_props(
        {"uuid": WIN19, "pciBusID": 1})
    assert owner_uuid == probe["uuid"]
    assert owner_meta == {
        "uuid_raw_type": probe["uuid_raw_type"],
        "uuid_raw_len": probe["uuid_raw_len"],
    }


def test_probe_still_returns_none_for_15_bytes(monkeypatch):
    _install_fake_cupy(monkeypatch, WIN19[:15])
    probe = zgpu.probe_gpu_backend(0)
    assert probe["available"] is True
    assert probe["uuid"] is None
    assert probe["uuid_raw_len"] == 15


# ---------------------------------------------------------------------------
# 3. the identity gate is preserved, not bypassed
# ---------------------------------------------------------------------------
def _plan(uuid=UUID_WIN):
    return gds.plan_device_selection(
        requested=True, source="use_gpu_phase5", selector="",
        device_id=None, smi={"available": True, "devices": [{
            "index": 0, "uuid": uuid,
            "pci_bus_id": "0000:01:00.0",
            "name": "NVIDIA GeForce RTX 3070 Laptop GPU",
        }]},
        env={}, cuda_initialized=False,
    )


def test_mismatching_first_16_bytes_still_refuses(monkeypatch):
    # 19-byte Windows-shaped blob whose first 16 bytes are a DIFFERENT device.
    _install_fake_cupy(monkeypatch, OTHER16 + b"\x63\x3f\x01")
    probe = zgpu.probe_gpu_backend(0)
    assert probe["uuid"] == UUID_OTHER
    assert gds.verify_probe_identity(_plan(UUID_WIN), probe) == (
        "probe_identity_mismatch")


def test_resolve_gpu_probe_accepts_captured_windows_representation(
        monkeypatch, clean_cuda_env):
    """End-to-end mode hand-off: real probe + real gate + fake CuPy only."""
    import zemosaic.zemosaic_zegrid_mode as zm

    _install_fake_cupy(monkeypatch, WIN19)
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_ONE)

    req, _src, probe, budget = zm._r55_resolve_gpu_probe(True, None)
    assert req is True
    assert probe["available"] is True, probe.get("reason")
    assert probe["uuid"] == UUID_WIN
    assert probe["identity_verified"] is True
    assert budget is not None


# ---------------------------------------------------------------------------
# 4. GPU OFF: no probe, no invented identity metadata
# ---------------------------------------------------------------------------
def test_gpu_off_probes_nothing_and_reports_no_identity(monkeypatch):
    import zemosaic.zemosaic_zegrid_mode as zm

    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("GPU OFF must not probe"))
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi",
                        lambda *a, **k: pytest.fail("GPU OFF must not query SMI"))
    req, _src, probe, budget = zm._r55_resolve_gpu_probe(False, None)
    assert req is False
    assert probe["reason"] == "gpu_not_requested"
    assert probe["available"] is False
    assert probe["uuid"] is None
    assert budget is None


# ---------------------------------------------------------------------------
# 5. refusal WARN content (the executed diagnostics, not a mirror)
# ---------------------------------------------------------------------------
def test_run_start_refusal_diag_survives_malformed_nesting():
    import zemosaic.zemosaic_zegrid_mode as zm

    # F3: a malformed nested diagnostic must degrade, never raise at run start.
    text = zm._gpu_refusal_identity_diag({
        "device_selection": "not-a-dict",
        "uuid_raw_type": {"nested": 1},
        "device_count": ["weird"],
    })
    assert "selected_uuid=na" in text
    assert "selected_pci=na" in text
    assert "mask=none:na" in text
    assert zm._gpu_refusal_identity_diag(None).startswith("selected_uuid=na")


def test_run_start_refusal_diag_reports_both_sides():
    import zemosaic.zemosaic_zegrid_mode as zm

    probe = {
        "uuid": None, "uuid_raw_type": "bytes", "uuid_raw_len": 19,
        "pci_bus_id": "0000:01:00.0", "device_count": 1,
        "device_selection": {
            "target": {"uuid": UUID_WIN, "pci_bus_id": "0000:01:00.0"},
            "mask": {"applied": False, "action": "set"},
        },
    }
    text = zm._gpu_refusal_identity_diag(probe)
    assert f"selected_uuid={UUID_WIN}" in text
    assert "probed_uuid=na" in text
    assert "uuid_raw=bytes/19" in text
    assert "device_count=1" in text
    assert "mask=none:set" in text
    assert WIN19.hex() not in text, "raw value must never be logged"


def _tiny_gauge_setup():
    from astropy.wcs import WCS

    from zemosaic.core.zegrid import geometry as zg
    from zemosaic.core.zegrid.executor import ExecutorConfig

    size = 32
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    base = 1.0 + 0.5 * np.exp(-((xx - 16.0) ** 2 + (yy - 18.0) ** 2) / (2 * 9.0 ** 2))
    frames, arrays = [], {}
    for i, (shift, gain) in enumerate([(0.0, 1.0), (1.0, 1.05), (1.5, 0.97)]):
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crpix = [16.5 + shift, 16.5]
        w.wcs.crval = [210.0, 54.0]
        w.wcs.cd = np.array([[-0.001, 0.0], [0.0, 0.001]])
        w.array_shape = (size, size)
        fid = f"f{i}"
        frames.append(zg.FrameDescriptor(
            frame_id=zg.FrameId(fid), source_path=fid, shape_hw=(size, size),
            wcs_header=w.to_header(relax=True).tostring()))
        img = gain * base + rng.normal(0.0, 0.001, size=(size, size))
        arrays[fid] = np.stack([img, 0.9 * img, 1.1 * img], axis=-1).astype(np.float32)
    canvas = zg.build_canvas(frames)
    return frames, canvas, ExecutorConfig().science_config(), arrays


def test_gauge_pairs_refusal_warn_carries_both_reasons(tmp_path):
    from zemosaic.core.zegrid import photometric as zph

    frames, canvas, config, arrays = _tiny_gauge_setup()
    emitted: list[tuple[str, str]] = []
    zph.compute_global_gauge(
        frames, canvas, lambda f: arrays[f.frame_id.logical_path], config,
        str(tmp_path / "g"), workers=1, counts_workers=1,
        pairs_plan={"enabled": False,
                    "fallback_reason": "synthetic_plan_disabled",
                    "conservative_workers": 1},
        gpu_photometry={"requested": True, "eligible_device": False,
                        "expected_uuid": UUID_WIN, "expected_pci": None},
        emit=lambda msg, lvl="INFO": emitted.append((str(msg), str(lvl))),
    )
    lines = [(m, l) for m, l in emitted if "gauge pairs GPU photometry" in m]
    assert lines, emitted
    msg, lvl = lines[0]
    assert lvl == "WARN"
    assert "reason=pairs_plan_disabled" in msg
    assert "plan_fallback=synthetic_plan_disabled" in msg
    assert "runtime_fallback=synthetic_plan_disabled_serial_safe" in msg
    assert "budget=na" in msg


def test_gauge_pairs_warn_survives_malformed_budget(tmp_path):
    """F4: a malformed numeric field degrades one field, not the whole WARN."""
    from zemosaic.core.zegrid import photometric as zph

    frames, canvas, config, arrays = _tiny_gauge_setup()
    emitted: list[tuple[str, str]] = []
    zph.compute_global_gauge(
        frames, canvas, lambda f: arrays[f.frame_id.logical_path], config,
        str(tmp_path / "g2"), workers=1, counts_workers=1,
        pairs_plan={"enabled": False,
                    "fallback_reason": "synthetic_plan_disabled",
                    "conservative_workers": 1},
        pairs_budget_bytes="not-a-number",
        gpu_photometry={"requested": True, "eligible_device": False,
                        "expected_uuid": UUID_WIN, "expected_pci": None},
        emit=lambda msg, lvl="INFO": emitted.append((str(msg), str(lvl))),
    )
    lines = [(m, l) for m, l in emitted if "gauge pairs GPU photometry" in m]
    assert lines, emitted
    msg, lvl = lines[0]
    assert lvl == "WARN"
    assert "plan_fallback=synthetic_plan_disabled" in msg
    assert "budget=not-a-number" in msg


def test_pairs_refusal_diag_survives_malformed_fields():
    from zemosaic.core.zegrid import photometric as zph

    text = zph._pairs_gpu_refusal_diag(
        {"effective_cap": {"nested": 1}, "fallback_reason": object()},
        {"fallback_reason": ["weird"]},
        "oops",
    )
    assert "runtime_fallback=" in text
    assert "plan_fallback=['weird']" in text
    assert "budget=oops" in text


# ---------------------------------------------------------------------------
# 6. F1: the owner's identity survives its own refusal
# ---------------------------------------------------------------------------
class _InlineProcess:
    """Run the target in-process so no child is spawned by the refusal test."""

    def __init__(self, target=None, args=(), kwargs=None, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        self._target(*self._args, **self._kwargs)

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return False

    def terminate(self):
        return None


class _InlineCtx:
    def Queue(self, *a, **k):
        return queue.Queue()

    def Event(self):
        return threading.Event()

    def Process(self, target=None, args=(), kwargs=None, daemon=None):
        return _InlineProcess(target, args, kwargs, daemon)


def _failed_owner(payload, expected, conn):
    conn.put({
        "ok": False,
        "reason": "owner_identity_mismatch",
        "identity": {
            "pid": 4242,
            "uuid": UUID_WIN,
            "uuid_raw_type": "bytes",
            "uuid_raw_len": 19,
            "device": "NVIDIA GeForce RTX 3070 Laptop GPU",
            "pci_bus_id": "0000:01:00.0",
        },
    })


def test_activate_preserves_owner_identity_on_refusal(monkeypatch):
    from zemosaic.core.zegrid import gpu_photometry as zgph

    pre = {
        "ok": True,
        "reason": None,
        "baseline_peak_bytes": 400 * 1024 ** 2,
        "baseline_counter": "linux_vmhwm",
        "device": {
            "available": True,
            "device": "NVIDIA GeForce RTX 3070 Laptop GPU",
            "uuid": UUID_WIN,
            "pci_bus_id": "0000:01:00.0",
            "current_device_after": 0,
            "vram_free_bytes": 2 * 1024 ** 3,
        },
    }
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    monkeypatch.setattr(zgph, "_get_context", lambda: _InlineCtx())
    monkeypatch.setattr(zgph, "_owner_main", _failed_owner)

    h = zgph.activate(
        requested=True, eligible_device=True,
        expected_uuid=UUID_WIN, expected_pci="0000:01:00.0",
        task_shapes=[(32, 32, 32, 32, 3)], workers=1,
        budget_bytes=2 * 1024 ** 3, reservations=[1024 ** 2],
    )
    assert h.enabled is False
    assert h.reason == "owner_identity_mismatch"
    assert h.owner_pid == 4242
    diag = h.diagnostics()["owner_identity"]
    assert diag["uuid"] == UUID_WIN
    assert diag["uuid_raw_len"] == 19
    assert diag["device"] == "NVIDIA GeForce RTX 3070 Laptop GPU"


def test_activate_refusal_without_identity_keeps_empty_default(monkeypatch):
    """No identity on the payload -> the historical empty default, unchanged."""
    from zemosaic.core.zegrid import gpu_photometry as zgph

    pre = {
        "ok": True, "reason": None,
        "baseline_peak_bytes": 400 * 1024 ** 2,
        "baseline_counter": "linux_vmhwm",
        "device": {"available": True, "uuid": UUID_WIN,
                   "pci_bus_id": "0000:01:00.0",
                   "current_device_after": 0,
                   "vram_free_bytes": 2 * 1024 ** 3},
    }
    monkeypatch.setattr(zgph, "preflight_owner", lambda ctx, timeout_s=0: pre)
    monkeypatch.setattr(zgph, "_get_context", lambda: _InlineCtx())
    monkeypatch.setattr(
        zgph, "_owner_main",
        lambda payload, expected, conn: conn.put({
            "ok": False, "reason": "owner_ready_timeout"}),
    )

    h = zgph.activate(
        requested=True, eligible_device=True,
        expected_uuid=UUID_WIN, expected_pci="0000:01:00.0",
        task_shapes=[(32, 32, 32, 32, 3)], workers=1,
        budget_bytes=2 * 1024 ** 3, reservations=[1024 ** 2],
    )
    assert h.reason == "owner_ready_timeout"
    assert h.owner_identity == {}
    assert h.owner_pid is None
