"""ZM-PHOTO-2B-INT-DEVICE-1 — canonical GUI selector -> actual GPU device.

Focused, fail-closed tests for the device-selection prerequisite (rework r3):
the pure policy, the mode-level hand-off, the operator-mask rules (presence over
value, ordinal-0-only execution), probe identity verification, environment
rollback on a CPU outcome, and one TINY real probe gated on an **independent**
CUDA capability check in a child process (never on `nvidia-smi` alone, never on
the probe under test).

No product science, no GUI widget, no config key is exercised here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types

import pytest
from shutil import which as shutil_which

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import gpu_device_selection as gds  # noqa: E402

UUID_A = "GPU-5d6a96f6-4372-a175-edb2-97b6c9e7e36e"
UUID_B = "GPU-11111111-2222-3333-4444-555555555555"

SMI_TWO = {
    "available": True,
    "error": None,
    "devices": [
        {"index": 0, "uuid": UUID_A, "pci_bus_id": "0000:01:00.0",
         "name": "NVIDIA GeForce MX150"},
        {"index": 1, "uuid": UUID_B, "pci_bus_id": "0000:02:00.0",
         "name": "NVIDIA GeForce RTX 3070 Laptop GPU"},
    ],
}

SMI_TWO_IDENTICAL = {
    "available": True,
    "error": None,
    "devices": [
        {"index": 0, "uuid": UUID_A, "pci_bus_id": "0000:01:00.0",
         "name": "NVIDIA GeForce RTX 3070"},
        {"index": 1, "uuid": UUID_B, "pci_bus_id": "0000:02:00.0",
         "name": "NVIDIA GeForce RTX 3070"},
    ],
}

SMI_ONE = {"available": True, "error": None, "devices": [SMI_TWO["devices"][0]]}

SMI_NONE = {"available": False, "devices": [], "error": "nvidia-smi_not_found"}


def _plan(**kwargs):
    base = dict(requested=True, source="use_gpu_phase5", selector="",
                device_id=0, smi=SMI_ONE, env={}, cuda_initialized=False)
    base.update(kwargs)
    return gds.plan_device_selection(**base)


def _probe(**kwargs):
    base = {"available": True, "device": "NVIDIA GeForce MX150",
            "device_index": 0, "device_count": 1,
            "pci_bus_id": "0000:01:00.0", "uuid": UUID_A,
            "current_device_before": 0, "current_device_after": 0,
            "current_device_query_ok": True}
    base.update(kwargs)
    return base


@pytest.fixture()
def clean_cuda_env():
    """Save/restore the CUDA env keys mutated by apply/rollback."""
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


# ---------------------------------------------------------------------------
# 1. normalization and parsing
# ---------------------------------------------------------------------------
def test_normalize_pci_bus_id_forms():
    assert gds.normalize_pci_bus_id("00000000:01:00.0") == "0000:01:00.0"
    assert gds.normalize_pci_bus_id("0000:01:00.0") == "0000:01:00.0"
    assert gds.normalize_pci_bus_id("0:1:0.0") == "0000:01:00.0"
    assert gds.normalize_pci_bus_id("0000:0A:1F.3") == "0000:0a:1f.3"
    assert gds.normalize_pci_bus_id("nonsense") is None
    assert gds.normalize_pci_bus_id(None) is None


def test_normalize_uuid_forms():
    raw = bytes.fromhex("5d6a96f64372a175edb297b6c9e7e36e")
    assert gds.normalize_uuid(raw) == UUID_A
    assert gds.normalize_uuid(UUID_A.upper()) == UUID_A
    assert gds.normalize_uuid("5d6a96f64372a175edb297b6c9e7e36e") == UUID_A
    assert gds.normalize_uuid("GPU-5D6A96F6-4372-A175-EDB2-97B6C9E7E36E") == UUID_A
    assert gds.normalize_uuid("0") is None
    assert gds.normalize_uuid("") is None


def test_parse_visible_devices_presence_semantics():
    # None == the caller says the key was ABSENT
    assert gds.parse_visible_devices(None) is None
    # a present but empty/whitespace mask means "no devices" (CUDA semantics)
    assert gds.parse_visible_devices("") == []
    assert gds.parse_visible_devices("   ") == []
    assert gds.parse_visible_devices("0,,1") == []
    assert gds.parse_visible_devices("0") == ["0"]
    assert gds.parse_visible_devices("1, 0") == ["1", "0"]
    assert gds.parse_visible_devices(UUID_A) == [UUID_A]


def test_names_agree_uses_gui_simplification():
    assert gds.names_agree("NVIDIA GeForce RTX 3070 Laptop GPU",
                           "NVIDIA GeForce RTX 3070")
    assert gds.names_agree("NVIDIA GeForce MX150", "NVIDIA GeForce MX150")
    assert not gds.names_agree("NVIDIA GeForce MX150", "NVIDIA GeForce RTX 3070")
    assert gds.names_agree("", "NVIDIA GeForce MX150")


# ---------------------------------------------------------------------------
# 2. policy — preference / selector payload
# ---------------------------------------------------------------------------
def test_off_plan_is_cpu_without_touching_anything():
    plan = _plan(requested=False, env={"CUDA_VISIBLE_DEVICES": "3"})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "gpu_not_requested"
    assert plan["mask"]["action"] == "none"
    assert plan["relative_ordinal"] is None


def test_cpu_selector_beats_stale_id():
    plan = _plan(selector=gds.CPU_SELECTOR_LABEL, device_id=0, smi=SMI_TWO)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cpu_selected"


def test_bool_id_is_rejected_not_coerced_to_zero():
    assert _plan(selector="NVIDIA GeForce MX150", device_id=True,
                 smi=SMI_TWO)["reason"] == "invalid_device_id"
    assert _plan(selector="NVIDIA GeForce MX150", device_id=False,
                 smi=SMI_TWO)["reason"] == "invalid_device_id"


def test_negative_and_non_int_ids_rejected():
    assert _plan(selector="x", device_id=-1)["reason"] == "invalid_device_id"
    assert _plan(selector="x", device_id="1")["reason"] == "invalid_device_id"
    assert _plan(selector="x", device_id=1.0)["reason"] == "invalid_device_id"


def test_explicit_second_device_masks_its_uuid_not_index():
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO)
    assert plan["mode"] == "apply_mask"
    assert plan["target"]["uuid"] == UUID_B
    assert plan["mask"]["value"] == UUID_B          # UUID, never the bare ordinal
    assert plan["relative_ordinal"] == 0            # relative position after mask
    assert plan["mask"]["device_order"] == "PCI_BUS_ID"
    assert "ordinal_equivalence_assumed" in plan["assumptions"]


def test_identical_names_multi_gpu_is_ambiguous():
    plan = _plan(selector="NVIDIA GeForce RTX 3070", device_id=1,
                 smi=SMI_TWO_IDENTICAL)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "ambiguous_device"


def test_selector_name_mismatch_fails_closed():
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=0,
                 smi=SMI_TWO)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "selector_name_mismatch"


def test_explicit_wrong_name_on_sole_device_is_cpu():
    plan = _plan(selector="NVIDIA GeForce RTX 3070", device_id=0, smi=SMI_ONE)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "selector_name_mismatch"


def test_device_index_not_found():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=5, smi=SMI_TWO)
    assert plan["reason"] == "device_index_not_found"


def test_missing_selector_single_device_is_sole_device():
    plan = _plan(selector="", device_id=0, smi=SMI_ONE)
    assert plan["mode"] == "apply_mask"
    assert plan["target"]["uuid"] == UUID_A
    assert "sole_device_from_nvidia_smi" in plan["notes"]


def test_missing_selector_multiple_devices_is_ambiguous():
    plan = _plan(selector="", device_id=0, smi=SMI_TWO)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "ambiguous_device"


def test_missing_selector_no_identity_needs_sole_probe():
    plan = _plan(selector="", device_id=None, smi=SMI_NONE)
    assert plan["mode"] == "probe_sole"
    assert plan["relative_ordinal"] is None
    assert plan["expected_probe_name"] is None


def test_explicit_id_without_smi_and_nonzero_is_unverifiable():
    plan = _plan(selector="NVIDIA GeForce RTX 3070", device_id=2, smi=SMI_NONE)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "identity_unverifiable"


def test_explicit_id_zero_without_smi_probes_sole_with_expected_name():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_NONE)
    assert plan["mode"] == "probe_sole"
    assert plan["expected_probe_name"] == "NVIDIA GeForce MX150"


# ---------------------------------------------------------------------------
# 3. policy — operator CUDA_VISIBLE_DEVICES (presence over value)
# ---------------------------------------------------------------------------
def test_operator_present_empty_mask_disables_gpus_and_is_not_rewritten():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 env={"CUDA_VISIBLE_DEVICES": ""})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cvd_excludes_selected_device"
    assert plan["mask"]["cvd_present"] is True
    assert plan["mask"]["action"] == "none"
    assert plan["mask"]["applied"] is False


def test_operator_whitespace_mask_disables_gpus():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 env={"CUDA_VISIBLE_DEVICES": "   "})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cvd_excludes_selected_device"


def test_operator_mask_with_empty_entry_disables_gpus():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 env={"CUDA_VISIBLE_DEVICES": "0,,1"})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cvd_excludes_selected_device"


def test_operator_single_ordinal_mask_kept():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_TWO,
                 env={"CUDA_VISIBLE_DEVICES": "1"})
    assert plan["mode"] == "use_existing_mask"
    assert plan["relative_ordinal"] == 0
    assert plan["mask"]["action"] == "none"


def test_operator_single_uuid_mask_matching():
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO, env={"CUDA_VISIBLE_DEVICES": UUID_B})
    assert plan["mode"] == "use_existing_mask"
    assert plan["relative_ordinal"] == 0


def test_operator_single_uuid_mask_excluding_selection():
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO, env={"CUDA_VISIBLE_DEVICES": UUID_A})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cvd_excludes_selected_device"


def test_operator_multi_numeric_mask_refused_honestly():
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO, env={"CUDA_VISIBLE_DEVICES": "0,1"})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cvd_multi_unverified"


def test_operator_multi_uuid_mask_first_entry_is_allowed():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_TWO,
                 env={"CUDA_VISIBLE_DEVICES": f"{UUID_A},{UUID_B}"})
    assert plan["mode"] == "use_existing_mask"
    assert plan["relative_ordinal"] == 0


def test_operator_multi_uuid_mask_nonzero_ordinal_is_unsupported():
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO, env={"CUDA_VISIBLE_DEVICES": f"{UUID_A},{UUID_B}"})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "operator_mask_ordinal_unsupported"


def test_operator_mask_without_identity_is_unverified():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_NONE,
                 env={"CUDA_VISIBLE_DEVICES": "0"})
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "operator_mask_unverified"


def test_operator_hide_all_devices():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 env={"CUDA_VISIBLE_DEVICES": "-1"})
    assert plan["reason"] == "cvd_excludes_selected_device"


# ---------------------------------------------------------------------------
# 4. policy — already-initialized CUDA can only be verified, never re-pinned
# ---------------------------------------------------------------------------
def test_initialized_cuda_verifies_instead_of_masking():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 cuda_initialized=True)
    assert plan["mode"] == "verify_current"
    assert plan["mask"]["action"] == "none"
    assert plan["relative_ordinal"] is None


def test_initialized_cuda_without_target_is_refused():
    plan = _plan(selector="", device_id=0, smi=SMI_NONE, cuda_initialized=True)
    assert plan["mode"] == "cpu"
    assert plan["reason"] == "cuda_already_initialized_unverified"


def test_unknown_runtime_state_masks_then_verifies():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 cuda_initialized=None)
    assert plan["mode"] == "apply_mask"
    assert "runtime_state_unknown_verify_after_mask" in plan["notes"]


# ---------------------------------------------------------------------------
# 5. environment application and rollback (D1 / D4)
# ---------------------------------------------------------------------------
def test_apply_environment_sets_cvd_and_order(clean_cuda_env):
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO)
    gds.apply_environment(plan, os.environ)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID_B
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert plan["mask"]["applied"] is True


def test_apply_environment_refuses_when_key_exists_even_empty(clean_cuda_env):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    gds.apply_environment(plan, os.environ)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""      # untouched
    assert plan["mask"]["action"] == "unchanged_refused"
    assert plan["mask"]["applied"] is False
    assert "CUDA_DEVICE_ORDER" not in os.environ


def test_apply_environment_never_overwrites_operator_mask(clean_cuda_env):
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    plan = _plan(selector="NVIDIA GeForce RTX 3070 Laptop GPU", device_id=1,
                 smi=SMI_TWO, env={"CUDA_VISIBLE_DEVICES": "1"})
    gds.apply_environment(plan, os.environ)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert plan["mask"]["action"] == "none"


def test_apply_environment_noop_for_cpu_plan(clean_cuda_env):
    gds.apply_environment(_plan(requested=False), os.environ)
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_rollback_removes_only_self_applied_keys(clean_cuda_env):
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    gds.apply_environment(plan, os.environ)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == UUID_A
    action = gds.rollback_environment(plan, os.environ)
    assert action["action"] == "restored"
    assert action["cvd"] == "restored_absent"
    assert action["device_order"] == "restored_absent"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "CUDA_DEVICE_ORDER" not in os.environ
    assert plan["mask"]["rollback"]["action"] == "restored"


def test_rollback_preserves_concurrent_mutation(clean_cuda_env):
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    gds.apply_environment(plan, os.environ)
    os.environ["CUDA_VISIBLE_DEVICES"] = "5"          # someone else wrote
    action = gds.rollback_environment(plan, os.environ)
    assert action["action"] == "concurrent_mutation_preserved"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5"


def test_rollback_noop_when_nothing_applied(clean_cuda_env):
    action = gds.rollback_environment(_plan(requested=False), os.environ)
    assert action["action"] == "not_applied"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_rollback_restores_original_device_order(clean_cuda_env):
    os.environ["CUDA_DEVICE_ORDER"] = "FASTEST_FIRST"
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    gds.apply_environment(plan, os.environ)
    assert os.environ["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"  # never overwritten
    gds.rollback_environment(plan, os.environ)
    assert os.environ["CUDA_DEVICE_ORDER"] == "FASTEST_FIRST"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") is None


# ---------------------------------------------------------------------------
# 6. identity verification of the probe (R2 / R4)
# ---------------------------------------------------------------------------
def test_verify_probe_identity_match_and_mismatch():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    assert gds.verify_probe_identity(plan, _probe()) is None
    assert gds.verify_probe_identity(plan, _probe(uuid=UUID_B)) == "probe_identity_mismatch"


def test_verify_probe_identity_pci_only():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    plan["target"] = dict(plan["target"])
    plan["target"]["uuid"] = None
    assert gds.verify_probe_identity(plan, _probe(uuid=None)) is None
    assert gds.verify_probe_identity(
        plan, _probe(uuid=None, pci_bus_id="0000:02:00.0")) == "probe_identity_mismatch"


def test_verify_probe_identity_requires_uuid_when_expected():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    assert gds.verify_probe_identity(plan, _probe(uuid=None)) == "probe_identity_mismatch"


def test_verify_probe_sole_requires_explicit_single_device():
    plan = _plan(selector="", device_id=None, smi=SMI_NONE)
    assert gds.verify_probe_identity(plan, _probe(device_count=1)) is None
    assert gds.verify_probe_identity(
        plan, _probe(device_count=2)) == "ambiguous_device_after_probe"
    assert gds.verify_probe_identity(
        plan, _probe(device_count=None)) == "probe_device_count_unverified"


def test_verify_probe_sole_checks_requested_name():
    plan = _plan(selector="NVIDIA GeForce RTX 3070", device_id=0, smi=SMI_NONE)
    assert plan["expected_probe_name"] == "NVIDIA GeForce RTX 3070"
    # the actual sole device is an MX150 -> wrong device cannot be "verified"
    assert gds.verify_probe_identity(
        plan, _probe(device="NVIDIA GeForce MX150")) == "probe_device_name_mismatch"
    assert gds.verify_probe_identity(
        plan, _probe(device=None)) == "probe_device_name_missing"
    assert gds.verify_probe_identity(
        plan, _probe(device="NVIDIA GeForce RTX 3070")) is None


def test_verify_probe_sole_without_name_is_scope_limited_accept():
    plan = _plan(selector="", device_id=None, smi=SMI_NONE)
    assert plan["expected_probe_name"] is None
    assert gds.verify_probe_identity(plan, _probe(device="NVIDIA GeForce MX150")) is None


def test_verify_current_rejects_nonzero_probe_device():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE,
                 cuda_initialized=True)
    assert plan["mode"] == "verify_current"
    assert gds.verify_probe_identity(
        plan, _probe(device_index=1)) == "selected_device_not_executable"


def test_verify_refuses_when_actual_current_device_is_not_zero():
    """A probe that describes device 0 while the process stays on device 1 is
    NOT a qualification: execution would use device 1."""
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    probe = _probe(device_count=2, current_device_before=1, current_device_after=1)
    assert gds.verify_probe_identity(plan, probe) == "selected_device_not_executable"


def test_verify_execution_unverified_when_current_unknown_and_multi():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    probe = _probe(device_count=2, current_device_before=None,
                   current_device_after=None, current_device_query_ok=False)
    assert gds.verify_probe_identity(plan, probe) == "execution_device_unverified"


def test_verify_accepts_sole_device_when_current_unmeasurable():
    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    probe = _probe(device_count=1, current_device_before=None,
                   current_device_after=None, current_device_query_ok=False)
    assert gds.verify_probe_identity(plan, probe) is None


def test_real_probe_measures_current_device_and_refuses(monkeypatch):
    """Drive the REAL probe against a fake CuPy whose current device is 1.

    The probe describes device 0 (target GPU0 identity matches) and restores the
    previous current device, so the verifier must refuse: execution would stay on
    device 1. No hardware, no real CuPy.
    """
    import zemosaic.core.zegrid.gpu as zgpu

    state = {"current": 1}
    names = {0: "NVIDIA GeForce MX150", 1: "NVIDIA GeForce RTX 3070"}
    uuids = {0: UUID_A, 1: UUID_B}
    pcis = {0: "0000:01:00.0", 1: "0000:02:00.0"}

    class _Runtime:
        def getDeviceCount(self):
            return 2

        def getDevice(self):
            return state["current"]

        def getDeviceProperties(self, idx):
            return {"name": names[idx], "uuid": bytes.fromhex(
                uuids[idx].replace("GPU-", "").replace("-", "")),
                "major": 6, "minor": 1, "pciBusID": 1}

        def memGetInfo(self):
            return (1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024)

        def deviceGetPCIBusId(self, idx):
            return pcis[idx].encode()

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

    probe = zgpu.probe_gpu_backend(0)
    assert probe["available"] is True
    assert probe["device_index"] == 0
    assert probe["uuid"] == UUID_A
    assert probe["current_device_before"] == 1
    assert probe["current_device_after"] == 1, "the current device is restored"
    assert probe["current_device_query_ok"] is True

    plan = _plan(selector="NVIDIA GeForce MX150", device_id=0, smi=SMI_ONE)
    assert plan["target"]["uuid"] == UUID_A
    assert gds.verify_probe_identity(plan, probe) == "selected_device_not_executable"


# ---------------------------------------------------------------------------
# 7. mode-level hand-off: mask BEFORE probe, identity, rollback, races
# ---------------------------------------------------------------------------
@pytest.fixture()
def zm(monkeypatch, clean_cuda_env):
    import zemosaic.zemosaic_zegrid_mode as mod
    return mod


def _cfg(**kwargs):
    base = dict(use_gpu_phase5=True, use_gpu_grid=True, stack_use_gpu=True,
                use_gpu_stack=True, gpu_selector="NVIDIA GeForce RTX 3070 Laptop GPU",
                gpu_id_phase5=1)
    base.update(kwargs)
    return types.SimpleNamespace(**base)


def _fake_probe(uuid=UUID_B, name="NVIDIA GeForce RTX 3070", pci="0000:02:00.0",
                vram_total=8 * 2 ** 30, vram_free=6 * 2 ** 30,
                current_device=0, query_ok=True, device_count=1):
    def _probe_fn(device_index=None):
        return {"available": True, "device": name, "cupy_version": "14.1.1",
                "vram_total_bytes": vram_total, "vram_free_bytes": vram_free,
                "reason": None, "device_index": device_index,
                "device_count": device_count,
                "pci_bus_id": pci, "uuid": uuid, "compute_capability": "8.6",
                "current_device_before": current_device,
                "current_device_after": current_device if query_ok else None,
                "current_device_query_ok": query_ok}
    return _probe_fn


def test_mode_applies_mask_before_probe_and_verifies(zm, monkeypatch):
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_TWO)
    seen = {}

    def fake_probe(device_index=None):
        seen["cvd"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen["order"] = os.environ.get("CUDA_DEVICE_ORDER")
        seen["device_index"] = device_index
        return _fake_probe()(device_index)

    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend", fake_probe)
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, _cfg())

    assert req is True
    assert seen["cvd"] == UUID_B, "CVD must already be set when the probe runs"
    assert seen["order"] == "PCI_BUS_ID"
    assert seen["device_index"] == 0
    assert probe["available"] is True
    assert probe["identity_verified"] is True
    assert probe["device_selection"]["mode"] == "apply_mask"
    assert budget is not None


def test_mode_mismatch_degrades_to_cpu_and_rolls_back(zm, monkeypatch):
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_TWO)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend", _fake_probe(
        uuid=UUID_A, name="NVIDIA GeForce MX150", pci="0000:01:00.0"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, _cfg())
    assert req is True
    assert probe["available"] is False
    assert probe["reason"] == "probe_identity_mismatch"
    assert probe["identity_verified"] is False
    assert budget is None
    sel = probe["device_selection"]
    assert sel["mode"] == "cpu"
    assert sel["mode_before_cpu"] == "apply_mask"
    assert sel["env_rollback"]["action"] == "restored"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ, "a CPU outcome must not keep a mask"
    assert "cuda_context_residual" in sel


def test_mode_budget_refusal_rolls_back(zm, monkeypatch):
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_TWO)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        _fake_probe(vram_total=2 * 1024 ** 2, vram_free=1024 ** 2))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, _cfg())
    assert budget is None
    assert probe["available"] is False
    assert probe["reason"] == "vram_budget_insufficient"
    assert probe["device_selection"]["mode"] == "cpu"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_mode_apply_refused_on_race_is_cpu_without_claiming_mask(zm, monkeypatch):
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_ONE)
    real_apply = zm.zgds.apply_environment

    def racing_apply(plan, env):
        env["CUDA_VISIBLE_DEVICES"] = "9"        # a concurrent writer wins
        return real_apply(plan, env)

    monkeypatch.setattr(zm.zgds, "apply_environment", racing_apply)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("must not probe"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(
        None, _cfg(gpu_selector="NVIDIA GeForce MX150", gpu_id_phase5=0))
    assert req is True
    assert probe["available"] is False
    assert probe["reason"] == "cvd_appeared_before_apply"
    assert budget is None
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "9"   # untouched


def test_mode_cpu_selector_returns_cpu_reason_without_probe(zm, monkeypatch):
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("must not probe"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(
        None, _cfg(gpu_selector=gds.CPU_SELECTOR_LABEL, gpu_id_phase5=None))
    assert req is True
    assert probe["available"] is False
    assert probe["reason"] == "cpu_selected"
    assert budget is None


def test_mode_gpu_off_makes_no_hardware_call_and_no_env_change(zm, monkeypatch):
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("GPU OFF must not probe"))
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi",
                        lambda *a, **k: pytest.fail("GPU OFF must not query SMI"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(
        None, _cfg(use_gpu_phase5=False, use_gpu_grid=False,
                   stack_use_gpu=False, use_gpu_stack=False))
    assert req is False
    assert probe["reason"] == "gpu_not_requested"
    assert budget is None
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    assert "CUDA_DEVICE_ORDER" not in os.environ


def test_mode_explicit_argument_off_beats_config_on(zm, monkeypatch):
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("must not probe"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(False, _cfg())
    assert req is False
    assert src == "argument"


def test_mode_already_initialized_verifies_and_refuses_wrong_device(zm, monkeypatch):
    monkeypatch.setattr(zm, "_cuda_runtime_initialized", lambda: True)
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_TWO)
    seen = {}

    def fake_probe(device_index=None):
        seen["cvd"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen["index"] = device_index
        # the runtime is pinned on device 0 (MX150) while the GUI asked for id 1
        return {"available": True, "device": "NVIDIA GeForce MX150",
                "cupy_version": "14.1.1", "vram_total_bytes": 2 * 2 ** 30,
                "vram_free_bytes": 2 ** 30, "reason": None, "device_index": 0,
                "device_count": 2, "pci_bus_id": "0000:01:00.0", "uuid": UUID_A,
                "compute_capability": "6.1", "current_device_before": 0,
                "current_device_after": 0, "current_device_query_ok": True}

    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend", fake_probe)
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, _cfg())
    assert req is True
    assert seen["cvd"] is None, "an initialized runtime must not be re-pinned"
    assert seen["index"] is None, "verify the CURRENT device, never ordinal 0 by fiat"
    assert probe["device_selection"]["mode_before_cpu"] == "verify_current"
    assert probe["available"] is False
    assert probe["reason"] == "probe_identity_mismatch"
    assert budget is None


def test_mode_unknown_prestate_current1_rolls_back(zm, monkeypatch):
    """Unknown init state: the mask may be inert. If the process actually stays on
    device 1, activation is refused and the owned mask is rolled back."""
    monkeypatch.setattr(zm, "_cuda_runtime_initialized", lambda: None)
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_ONE)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        _fake_probe(uuid=UUID_A, name="NVIDIA GeForce MX150",
                                    pci="0000:01:00.0", current_device=1,
                                    device_count=2))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(
        None, _cfg(gpu_selector="NVIDIA GeForce MX150", gpu_id_phase5=0))
    assert req is True
    assert probe["available"] is False
    assert probe["reason"] == "selected_device_not_executable"
    assert budget is None
    sel = probe["device_selection"]
    assert sel["mode_before_cpu"] == "apply_mask"
    assert sel["env_rollback"]["action"] == "restored"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_mode_sole_device_with_unknown_current_still_activates(zm, monkeypatch):
    """One visible device is physically safe even without an init-state query."""
    monkeypatch.setattr(zm, "_cuda_runtime_initialized", lambda: None)
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_ONE)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        _fake_probe(uuid=UUID_A, name="NVIDIA GeForce MX150",
                                    pci="0000:01:00.0", current_device=0,
                                    device_count=1))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(
        None, _cfg(gpu_selector="NVIDIA GeForce MX150", gpu_id_phase5=0))
    assert probe["available"] is True
    assert probe["identity_verified"] is True
    assert budget is not None


def test_mode_identical_names_multi_gpu_is_cpu(zm, monkeypatch):
    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_TWO_IDENTICAL)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("ambiguous selection must not probe"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(
        None, _cfg(gpu_selector="NVIDIA GeForce RTX 3070", gpu_id_phase5=1))
    assert probe["available"] is False
    assert probe["reason"] == "ambiguous_device"
    assert budget is None


# ---------------------------------------------------------------------------
# 8. GUI config dict -> normalization -> resolver -> probe (not settings-only)
# ---------------------------------------------------------------------------
def test_gui_config_dict_reaches_resolver_end_to_end(zm, monkeypatch):
    from zemosaic import zemosaic_config as zcfg

    config = dict(zcfg.DEFAULT_CONFIG)
    config.update({
        "use_gpu_phase5": True,
        "gpu_selector": "NVIDIA GeForce RTX 3070 Laptop GPU",
        "gpu_id_phase5": 1,
    })
    zcfg._normalize_gpu_flags(
        config, explicit_keys={"use_gpu_phase5", "gpu_selector", "gpu_id_phase5"}
    )
    ns = types.SimpleNamespace(**config)

    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_TWO)
    seen = {}

    def fake_probe(device_index=None):
        seen["cvd"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        seen["index"] = device_index
        return _fake_probe()(device_index)

    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend", fake_probe)
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, ns)

    assert req is True and src == "use_gpu_phase5"
    assert seen["cvd"] == UUID_B          # second device selected by UUID
    assert seen["index"] == 0             # relative ordinal after the mask
    assert probe["available"] is True
    assert probe["device_selection"]["requested_device_id"] == 1
    assert probe["identity_verified"] is True


def test_legacy_alias_off_keeps_cpu_when_canonical_absent(zm, monkeypatch):
    from zemosaic import zemosaic_config as zcfg

    config = dict(zcfg.DEFAULT_CONFIG)
    config.pop("use_gpu_phase5", None)
    config.update({"use_gpu_grid": False, "gpu_selector": "", "gpu_id_phase5": 0})
    zcfg._normalize_gpu_flags(config, explicit_keys={"use_gpu_grid"})
    ns = types.SimpleNamespace(**config)

    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend",
                        lambda *a, **k: pytest.fail("must not probe"))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, ns)
    assert req is False
    assert src == "use_gpu_phase5"       # aliases are rewritten to the canonical key
    assert probe["reason"] == "gpu_not_requested"


def test_contradictory_legacy_alias_cannot_override_canonical(zm, monkeypatch):
    from zemosaic import zemosaic_config as zcfg

    config = dict(zcfg.DEFAULT_CONFIG)
    config.update({"use_gpu_phase5": True, "use_gpu_grid": False,
                   "stack_use_gpu": False, "gpu_selector": "", "gpu_id_phase5": 0})
    zcfg._normalize_gpu_flags(
        config, explicit_keys={"use_gpu_phase5", "use_gpu_grid", "stack_use_gpu"}
    )
    ns = types.SimpleNamespace(**config)

    monkeypatch.setattr(zm.zgds, "query_nvidia_smi", lambda *a, **k: SMI_ONE)
    monkeypatch.setattr(zm.zgpu, "probe_gpu_backend", _fake_probe(
        uuid=UUID_A, name="NVIDIA GeForce MX150", pci="0000:01:00.0",
        vram_total=2 * 2 ** 30, vram_free=2 ** 30))
    req, src, probe, budget = zm._r55_resolve_gpu_probe(None, ns)
    assert req is True, "the canonical checkbox outranks legacy aliases"
    assert probe["available"] is True


# ---------------------------------------------------------------------------
# 9. fresh-process guarantees and the capability-gated real probe (R5)
# ---------------------------------------------------------------------------
def _cuda_capability() -> tuple[bool, str]:
    """INDEPENDENT capability check, run in a CHILD process.

    Deliberately does not touch ``probe_gpu_backend`` (the code under test): a
    regression there must FAIL the real test, not silently skip it. A child
    process is used so this test process never initializes CUDA before the mask
    tests.
    """
    code = (
        "import importlib.util, sys\n"
        "if importlib.util.find_spec('cupy') is None:\n"
        "    print('no_cupy'); raise SystemExit(3)\n"
        "import cupy\n"
        "print(int(cupy.cuda.runtime.getDeviceCount()))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-B", "-c", code],
                              capture_output=True, text=True, timeout=120)
    except Exception as exc:  # noqa: BLE001
        return False, f"capability_probe_failed: {type(exc).__name__}"
    if proc.returncode != 0:
        tail = (proc.stdout or proc.stderr or "").strip().splitlines()
        return False, f"no_cuda: {tail[-1] if tail else proc.returncode}"
    try:
        count = int((proc.stdout or "").strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return False, "capability_probe_unparseable"
    return count > 0, f"cuda_device_count={count}"


_CAPABLE, _CAPABILITY_REASON = _cuda_capability()
_HAS_SMI = shutil_which("nvidia-smi") is not None
_SMOKE_READY = bool(_CAPABLE and _HAS_SMI)
_SMOKE_REASON = (
    f"needs an independent CUDA device AND nvidia-smi for the identity cross-check "
    f"(cuda: {_CAPABILITY_REASON}; nvidia-smi: {'present' if _HAS_SMI else 'absent'})"
)


def test_gpu_device_selection_module_is_cupy_free():
    code = (
        "import sys\n"
        "class Blocker:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'cupy' or name.startswith('cupy.'):\n"
        "            raise AssertionError('policy module imported cupy')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "from zemosaic.core.zegrid import gpu_device_selection as g\n"
        "print(g.normalize_pci_bus_id('00000000:01:00.0'))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "0000:01:00.0"


@pytest.mark.skipif(not _SMOKE_READY, reason=_SMOKE_REASON)
def test_real_gpu_selection_matches_nvidia_smi():
    """One TINY real probe: selector identity == nvidia-smi identity, VRAM>0."""
    code = (
        "import json, os, sys\n"
        f"sys.path.insert(0, {SRC!r})\n"
        "from zemosaic.core.zegrid import gpu_device_selection as g\n"
        "from zemosaic.core.zegrid import gpu as zgpu\n"
        "smi = g.query_nvidia_smi()\n"
        "assert smi['available'], smi\n"
        "d = smi['devices'][0]\n"
        "plan = g.plan_device_selection(requested=True, source='test',\n"
        "    selector=d['name'], device_id=d['index'], smi=smi, env=os.environ,\n"
        "    cuda_initialized=False)\n"
        "if plan['mode'] == 'apply_mask':\n"
        "    g.apply_environment(plan, os.environ)\n"
        "probe = zgpu.probe_gpu_backend(plan.get('relative_ordinal'))\n"
        "probe['device_selection'] = plan\n"
        "verdict = g.verify_probe_identity(plan, probe)\n"
        "print(json.dumps({'plan_mode': plan['mode'], 'verdict': verdict,\n"
        "   'smi': d, 'probe': {k: probe.get(k) for k in\n"
        "   ('device','device_index','device_count','pci_bus_id','uuid',\n"
        "    'vram_total_bytes','vram_free_bytes','compute_capability','available')}}))\n"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["verdict"] is None, payload
    assert payload["probe"]["available"] is True
    assert payload["probe"]["pci_bus_id"] == payload["smi"]["pci_bus_id"]
    assert payload["probe"]["uuid"] == payload["smi"]["uuid"]
    assert payload["probe"]["vram_total_bytes"] > 0
    assert 0 < payload["probe"]["vram_free_bytes"] <= payload["probe"]["vram_total_bytes"]
