"""ZM-PHOTO-2B-INT-DEVICE-1 — canonical GPU device selection (pure policy).

The ZeGrid engine historically probed "device 0 of this process" and never applied
the GUI's GPU selector. This module is the missing link between the persisted
selector payload (``gpu_selector`` display string + ``gpu_id_phase5`` integer,
written by ``zemosaic_gui_qt._register_gpu_selector``) and the *actual* device the
process will use.

Design constraints (mission PHOTO2B-INT-DEVICE-1, rework r3):

* **No CUDA here.** Import-safe: stdlib only. Nothing touches CuPy, no environment
  is mutated at import time. :func:`apply_environment` /
  :func:`rollback_environment` mutate ONLY the two CUDA visibility keys, only when
  the plan allows it, and only for keys that were **absent**.
* **OFF is free.** ``plan_device_selection(requested=False, ...)`` returns a CPU
  plan and never probes, never reads the environment beyond what the caller
  passed, and never writes it.
* **Presence, not value.** ``CUDA_VISIBLE_DEVICES`` *present but empty* (or
  whitespace, or containing an empty entry) is CUDA's explicit "no device"
  mask — it is treated as such and **never** rewritten. Only a genuinely absent
  key may be set by this module; a key that appears between planning and applying
  is a race that fails closed.
* **No ordinal guessing.** A GUI ordinal is a CUDA ordinal from *another*
  process; an operator mask position and an ``nvidia-smi`` index are yet other
  orders. Selection is by **GPU UUID** (order-free). When an explicit selector and
  an ``nvidia-smi`` index+name agree, the plan records the assumption
  ``ordinal_equivalence_assumed`` — it is an assumption, not a proof. Devices with
  identical simplified names are ambiguous and refused.
* **Only device 0 is executable today.** The engine's GPU operations run on device
  0 of the process. A plan that would need a non-zero relative ordinal is refused
  (``operator_mask_ordinal_unsupported``) rather than "verified" and then executed
  on device 0.
* **Additive.** ``zemosaic_zegrid_mode._r55_resolve_gpu_probe`` keeps its return
  shape; the probe dict only gains fields.

Stable CPU reasons (never renumbered silently)::

    gpu_not_requested, cpu_selected, invalid_device_id, device_id_missing,
    device_index_not_found, selector_name_mismatch, ambiguous_device,
    ambiguous_device_after_probe, identity_unverifiable,
    identity_uuid_unavailable, cvd_excludes_selected_device, cvd_multi_unverified,
    operator_mask_unverified, operator_mask_ordinal_unsupported,
    cuda_already_initialized_unverified, probe_identity_mismatch,
    probe_device_count_unverified, probe_device_name_missing,
    probe_device_name_mismatch, selected_device_not_executable,
    execution_device_unverified
"""

from __future__ import annotations

import re
import shutil
import subprocess

__all__ = [
    "CPU_SELECTOR_LABEL",
    "normalize_pci_bus_id",
    "normalize_uuid",
    "cuda_prop_uuid",
    "simplify_device_name",
    "names_agree",
    "is_cpu_selector",
    "query_nvidia_smi",
    "parse_visible_devices",
    "plan_device_selection",
    "apply_environment",
    "rollback_environment",
    "verify_probe_identity",
]

CPU_SELECTOR_LABEL = "CPU (no GPU)"

_PCI_RE = re.compile(
    r"^\s*(?:0x)?([0-9a-fA-F]{1,8}):([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\.([0-7])\s*$"
)
_UUID_HEX_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_UUID_FMT_RE = re.compile(
    r"^(?:GPU-)?([0-9a-fA-F]{8})-([0-9a-fA-F]{4})-([0-9a-fA-F]{4})-"
    r"([0-9a-fA-F]{4})-([0-9a-fA-F]{12})$"
)

#: Reasons that mean "the device selection itself is not usable" (CPU path).
DEVICE_CPU_REASONS = frozenset({
    "gpu_not_requested",
    "cpu_selected",
    "invalid_device_id",
    "device_id_missing",
    "device_index_not_found",
    "selector_name_mismatch",
    "ambiguous_device",
    "ambiguous_device_after_probe",
    "identity_unverifiable",
    "identity_uuid_unavailable",
    "cvd_excludes_selected_device",
    "cvd_multi_unverified",
    "operator_mask_unverified",
    "operator_mask_ordinal_unsupported",
    "cuda_already_initialized_unverified",
    "probe_identity_mismatch",
    "probe_device_count_unverified",
    "probe_device_name_missing",
    "probe_device_name_mismatch",
    "selected_device_not_executable",
    "execution_device_unverified",
})

CUDA_VISIBLE_KEY = "CUDA_VISIBLE_DEVICES"
CUDA_ORDER_KEY = "CUDA_DEVICE_ORDER"


# ---------------------------------------------------------------------------
# normalization helpers (pure)
# ---------------------------------------------------------------------------
def normalize_pci_bus_id(value) -> str | None:
    """Canonical lowercase ``domain:bus:device.function`` (domain 4 hex digits).

    Accepts the 8-hex-domain form used by ``nvidia-smi`` (``00000000:01:00.0``),
    the 4-hex form used by CUDA (``0000:01:00.0``) and unpadded variants. Returns
    ``None`` for anything else (never guesses).
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except Exception:  # noqa: BLE001
            return None
    if not isinstance(value, str):
        return None
    m = _PCI_RE.match(value)
    if not m:
        return None
    domain, bus, dev, func = m.groups()
    try:
        return f"{int(domain, 16):04x}:{int(bus, 16):02x}:{int(dev, 16):02x}.{int(func, 16):x}"
    except ValueError:  # pragma: no cover - regex already constrains
        return None


def normalize_uuid(value) -> str | None:
    """Canonical ``GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`` (lowercase).

    Accepts the 16 raw bytes returned by ``cudaDeviceProp.uuid`` (CuPy), the
    dashed ``GPU-`` form printed by ``nvidia-smi``, and undashed 32-hex strings.
    """
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if len(raw) == 16:
            value = "GPU-" + raw.hex()
        else:
            try:
                value = raw.decode("ascii")
            except Exception:  # noqa: BLE001
                return None
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    body = text[4:] if text.lower().startswith("gpu-") else text
    compact = body.replace("-", "")
    if len(compact) == 32 and _UUID_HEX_RE.match(compact):
        h = compact.lower()
        return f"GPU-{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
    if _UUID_HEX_RE.match(body):
        h = body.lower()
        return f"GPU-{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"
    m = _UUID_FMT_RE.match(text)
    if not m:
        return None
    return "GPU-" + "-".join(part.lower() for part in m.groups())


def _is_printable_ascii_bytes(raw: bytes) -> bool:
    """True when ``raw`` is a textual (printable-ASCII) representation.

    Used ONLY by :func:`cuda_prop_uuid` to stop the fixed-16-byte CUDA ABI rule
    from truncating a *textual* UUID representation that ``normalize_uuid``
    could not accept: such a value is AMBIGUOUS (textual vs packed binary) and
    must be refused rather than guessed.
    """
    try:
        text = raw.decode("ascii")
    except (UnicodeDecodeError, ValueError):
        return False
    return all(32 <= ord(ch) < 127 or ch in "\t\r\n" for ch in text)


def cuda_prop_uuid(props) -> tuple[str | None, dict]:
    """Normalized ``GPU-`` UUID from ``cudaDeviceProp.uuid`` + bounded metadata.

    STRICTLY for the value returned by
    ``cupy.cuda.runtime.getDeviceProperties(idx)['uuid']`` (equivalently
    ``cudaDeviceProp.uuid``), which the CUDA ABI defines as a fixed 16-byte
    ``char[16]`` field. This is NOT a general :func:`normalize_uuid`
    replacement and must not be used for arbitrary UUID sources.

    Resolution order (fail-closed):

    1. the existing :func:`normalize_uuid` contract FIRST, so every textual form
       already supported (``str``, dashed/undashed, and the 16/32/36-byte ASCII
       ``bytes`` encodings) keeps its current meaning — a 32-byte ASCII UUID is
       never reinterpreted as raw bytes;
    2. only for a NON-textual ``bytes``/``bytearray`` LONGER than 16 bytes
       (observed: CuPy 14.1.1 on Windows returns 19 bytes), treat the value as
       the fixed 16-byte ABI field and normalize exactly ``raw[:16]``;
    3. everything else (``None``, unsupported types, values shorter than 16
       bytes, and printable-ASCII byte strings that did not normalize) returns
       ``None`` — never a partial or guessed identity.

    Returns ``(uuid_or_None, meta)``. ``meta`` carries ONLY the raw value's type
    name and length for diagnostics; the raw value is never logged here.
    """
    raw = props.get("uuid") if isinstance(props, dict) else None
    meta = {
        "uuid_raw_type": type(raw).__name__ if raw is not None else None,
        "uuid_raw_len": len(raw) if hasattr(raw, "__len__") else None,
    }
    if raw is None:
        return None, meta
    normalized = normalize_uuid(raw)
    if normalized is not None:
        return normalized, meta
    if isinstance(raw, (bytes, bytearray)):
        blob = bytes(raw)
        if len(blob) > 16 and not _is_printable_ascii_bytes(blob):
            return normalize_uuid(blob[:16]), meta
    return None, meta


def simplify_device_name(name) -> str:
    """Mirror the GUI's own simplification (``zemosaic_gui_qt._detect_gpus``).

    Lowercase + drop the ``laptop gpu`` suffix + collapse whitespace. This is the
    comparison the GUI itself used to derive ``gpu_id_phase5`` from a controller
    name, so it is the fair test here too.
    """
    if name is None:
        return ""
    try:
        text = str(name)
    except Exception:  # noqa: BLE001
        return ""
    text = text.lower().replace("laptop gpu", "")
    return " ".join(text.split())


def names_agree(expected, observed) -> bool:
    """True when two device display names plausibly denote the same device."""
    a = simplify_device_name(expected)
    b = simplify_device_name(observed)
    if not a or not b:
        return True  # unknown name is not evidence of a mismatch
    if a == b:
        return True
    return a in b or b in a


def is_cpu_selector(selector) -> bool:
    """True for the GUI's explicit CPU entry (``"CPU (no GPU)"``)."""
    text = simplify_device_name(selector)
    if not text:
        return False
    return text == simplify_device_name(CPU_SELECTOR_LABEL) or text == "cpu"


def parse_visible_devices(value) -> list[str] | None:
    """Parse a ``CUDA_VISIBLE_DEVICES`` value.

    Returns ``None`` only when ``value`` is ``None`` (the caller decides whether
    the key was present at all). A **present but empty/whitespace** value, or one
    containing an empty entry, returns ``[]``: CUDA reads that as "no device
    visible", and so does this module.
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    text = str(value)
    if not text.strip():
        return []
    parts = [part.strip() for part in text.split(",")]
    if any(part == "" for part in parts):
        return []
    return parts


def _entry_is_uuid(entry: str) -> bool:
    return normalize_uuid(entry) is not None and not entry.strip().lstrip("-").isdigit()


# ---------------------------------------------------------------------------
# nvidia-smi (stdlib only, best effort, never fatal)
# ---------------------------------------------------------------------------
_SMI_QUERY = "index,uuid,pci.bus_id,name"


def query_nvidia_smi(timeout_s: float = 2.0, *, runner=None) -> dict:
    """Best-effort ``nvidia-smi`` identity query. Never raises, never fatal.

    Returns ``{"available": bool, "devices": [ {index, uuid, pci_bus_id, name} ],
    "error": str|None}``. A missing binary yields ``available=False`` with
    ``error="nvidia-smi_not_found"`` — the caller decides whether a sole,
    verified-by-CUDA device is still acceptable.
    """
    result: dict = {"available": False, "devices": [], "error": None}
    exe = None
    try:
        exe = shutil.which("nvidia-smi")
    except Exception:  # noqa: BLE001
        exe = None
    if not exe:
        result["error"] = "nvidia-smi_not_found"
        return result
    run = runner or subprocess.run
    try:
        proc = run(
            [exe, f"--query-gpu={_SMI_QUERY}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired:
        result["error"] = "nvidia-smi_timeout"
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"nvidia-smi_failed: {type(exc).__name__}"
        return result
    if getattr(proc, "returncode", 1) != 0:
        result["error"] = f"nvidia-smi_exit_{getattr(proc, 'returncode', 'unknown')}"
        return result
    devices = []
    for raw_line in str(getattr(proc, "stdout", "") or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) < 4:
            continue
        idx_text, uuid_text, pci_text, name_text = parts
        try:
            index = int(idx_text)
        except ValueError:
            continue
        devices.append({
            "index": index,
            "uuid": normalize_uuid(uuid_text),
            "pci_bus_id": normalize_pci_bus_id(pci_text),
            "name": name_text,
        })
    if not devices:
        result["error"] = "nvidia-smi_no_devices"
        return result
    result["available"] = True
    result["devices"] = devices
    result["devices"].sort(key=lambda d: d["index"])
    return result


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------
def _mask_record(*, cvd_present: bool, cvd_raw, order_present: bool,
                 order_raw) -> dict:
    return {
        "action": "none",
        "value": None,
        "device_order": None,
        "cvd_present": bool(cvd_present),
        "original_cvd": cvd_raw,
        "device_order_present": bool(order_present),
        "original_device_order": order_raw,
        "applied": False,
        "applied_cvd": None,
        "applied_device_order": None,
        "rollback": None,
    }


def _cpu(reason: str, *, requested: bool, source: str, selector, device_id,
         notes=None, mask=None, assumptions=None) -> dict:
    return {
        "requested": bool(requested),
        "source": str(source),
        "selector": selector,
        "requested_device_id": device_id,
        "mode": "cpu",
        "reason": reason,
        "target": None,
        "expected_probe_name": None,
        "mask": mask or _mask_record(cvd_present=False, cvd_raw=None,
                                     order_present=False, order_raw=None),
        "relative_ordinal": None,
        "notes": list(notes or []),
        "assumptions": list(assumptions or []),
    }


def plan_device_selection(*, requested, source, selector, device_id, smi, env,
                          cuda_initialized) -> dict:
    """Decide how this process may reach the device the GUI selected.

    Pure: reads ``smi``/``env``/``cuda_initialized`` supplied by the caller and
    returns a plan. Never imports CuPy, never mutates ``env`` (see
    :func:`apply_environment`).

    ``mode`` is one of:
      * ``cpu``                 — stay on CPU, ``reason`` says why;
      * ``apply_mask``          — write ``CUDA_VISIBLE_DEVICES`` (UUID) now;
      * ``use_existing_mask``   — operator mask kept, device at ``relative_ordinal``;
      * ``verify_current``      — CUDA already initialized; verify, never re-pin;
      * ``probe_sole``          — no identity available; accept only a sole device.
    """
    requested = bool(requested)
    selector_text = "" if selector is None else str(selector).strip()
    notes: list[str] = []
    assumptions: list[str] = []

    cvd_present = bool(env is not None and CUDA_VISIBLE_KEY in env)
    cvd_raw = env.get(CUDA_VISIBLE_KEY) if cvd_present else None
    order_present = bool(env is not None and CUDA_ORDER_KEY in env)
    order_raw = env.get(CUDA_ORDER_KEY) if order_present else None
    mask = _mask_record(cvd_present=cvd_present, cvd_raw=cvd_raw,
                        order_present=order_present, order_raw=order_raw)

    if not requested:
        return _cpu("gpu_not_requested", requested=requested, source=source,
                    selector=selector, device_id=device_id, notes=notes,
                    mask=mask)

    # ---- id validation (a bool is NOT a valid id: bool is an int subclass) ----
    id_provided = device_id is not None
    if id_provided:
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            return _cpu("invalid_device_id", requested=requested, source=source,
                        selector=selector, device_id=device_id, notes=notes,
                        mask=mask)

    if is_cpu_selector(selector_text):
        notes.append("gui_selector_is_cpu_entry")
        return _cpu("cpu_selected", requested=requested, source=source,
                    selector=selector, device_id=device_id, notes=notes,
                    mask=mask)

    explicit = bool(selector_text)

    devices = list((smi or {}).get("devices") or [])
    smi_ok = bool((smi or {}).get("available")) and bool(devices)
    by_index = {int(d["index"]): d for d in devices if d.get("index") is not None}

    # ---- resolve the target identity (never from a bare ordinal alone) ----
    target: dict | None = None
    if explicit:
        if not id_provided:
            return _cpu("device_id_missing", requested=requested, source=source,
                        selector=selector, device_id=device_id, notes=notes,
                        mask=mask)
        if smi_ok:
            # R4/D6: identical simplified names cannot identify a device from a
            # name+ordinal GUI payload. Refuse instead of picking an index.
            wanted = simplify_device_name(selector_text)
            same_name = [d for d in devices
                         if simplify_device_name(d.get("name")) == wanted]
            if len(same_name) > 1:
                notes.append(f"identical_device_names={len(same_name)}")
                return _cpu("ambiguous_device", requested=requested, source=source,
                            selector=selector, device_id=device_id, notes=notes,
                            mask=mask)
            entry = by_index.get(int(device_id))
            if entry is None:
                return _cpu("device_index_not_found", requested=requested,
                            source=source, selector=selector, device_id=device_id,
                            notes=notes, mask=mask)
            if not names_agree(selector_text, entry.get("name")):
                notes.append(f"gui_name={selector_text!r} smi_name={entry.get('name')!r}")
                return _cpu("selector_name_mismatch", requested=requested,
                            source=source, selector=selector, device_id=device_id,
                            notes=notes, mask=mask)
            target = dict(entry)
            notes.append("target_from_nvidia_smi")
            assumptions.append("ordinal_equivalence_assumed")
        else:
            if device_id == 0:
                notes.append("explicit_id0_without_smi_requires_sole_device")
                target = {"index": 0, "uuid": None, "pci_bus_id": None,
                          "name": selector_text}
            else:
                return _cpu("identity_unverifiable", requested=requested,
                            source=source, selector=selector, device_id=device_id,
                            notes=notes, mask=mask)
    else:
        if smi_ok and len(devices) == 1:
            target = dict(devices[0])
            notes.append("sole_device_from_nvidia_smi")
        elif smi_ok and len(devices) > 1:
            return _cpu("ambiguous_device", requested=requested, source=source,
                        selector=selector, device_id=device_id, notes=notes,
                        mask=mask)
        else:
            notes.append("no_identity_available")

    identity_known = bool(
        target and (target.get("uuid") or target.get("pci_bus_id"))
    )
    expected_probe_name = selector_text if (explicit and not identity_known) else None

    def _plan(mode: str, ordinal: int | None, reason: str | None = None) -> dict:
        return {
            "requested": True,
            "source": str(source),
            "selector": selector,
            "requested_device_id": device_id,
            "mode": mode,
            "reason": reason,
            "target": target,
            "expected_probe_name": expected_probe_name,
            "mask": mask,
            "relative_ordinal": ordinal,
            "notes": notes,
            "assumptions": assumptions,
        }

    # ---- an operator mask already exists: map, never rewrite ----
    entries = parse_visible_devices(cvd_raw) if cvd_present else None
    if entries is not None:
        if not entries or entries == ["-1"]:
            notes.append("operator_mask_disables_all_devices" if not entries
                         else "operator_mask_hides_all_devices")
            return _cpu("cvd_excludes_selected_device", requested=True, source=source,
                        selector=selector, device_id=device_id, notes=notes,
                        mask=mask)
        if len(entries) == 1:
            entry = entries[0]
            if _entry_is_uuid(entry):
                entry_uuid = normalize_uuid(entry)
                if target is None or not target.get("uuid"):
                    return _cpu("operator_mask_unverified", requested=True,
                                source=source, selector=selector,
                                device_id=device_id, notes=notes, mask=mask)
                if entry_uuid != target.get("uuid"):
                    notes.append(f"cvd_uuid={entry_uuid} target_uuid={target.get('uuid')}")
                    return _cpu("cvd_excludes_selected_device", requested=True,
                                source=source, selector=selector,
                                device_id=device_id, notes=notes, mask=mask)
                notes.append("operator_mask_single_uuid_matches")
                return _plan("use_existing_mask", 0)
            # numeric single entry: the mask fully determines the device; the
            # identity is verified after the probe. An EXPLICIT selection needs a
            # real identity to be comparable — a fabricated index alone is not
            # evidence that the visible device is the selected one.
            if explicit and not identity_known:
                return _cpu("operator_mask_unverified", requested=True,
                            source=source, selector=selector,
                            device_id=device_id, notes=notes, mask=mask)
            notes.append("operator_mask_single_ordinal")
            return _plan("use_existing_mask", 0)
        # multi-entry operator mask
        if all(_entry_is_uuid(e) for e in entries):
            if target is None or not target.get("uuid"):
                return _cpu("operator_mask_unverified", requested=True,
                            source=source, selector=selector,
                            device_id=device_id, notes=notes, mask=mask)
            norm_entries = [normalize_uuid(e) for e in entries]
            if target["uuid"] not in norm_entries:
                return _cpu("cvd_excludes_selected_device", requested=True,
                            source=source, selector=selector,
                            device_id=device_id, notes=notes, mask=mask)
            pos = norm_entries.index(target["uuid"])
            if pos != 0:
                # R3: only device 0 of the process is executable by the existing
                # route; a non-zero relative ordinal would be probed but executed
                # on device 0. Refuse instead of reporting a device we do not use.
                notes.append(f"relative_ordinal={pos}_not_executable")
                return _cpu("operator_mask_ordinal_unsupported", requested=True,
                            source=source, selector=selector,
                            device_id=device_id, notes=notes, mask=mask)
            notes.append("operator_mask_uuid_ordinal_mapped")
            return _plan("use_existing_mask", 0)
        notes.append("operator_mask_numeric_multiorder_ambiguous")
        return _cpu("cvd_multi_unverified", requested=True, source=source,
                    selector=selector, device_id=device_id, notes=notes, mask=mask)

    # ---- no operator mask (key absent) ----
    if cuda_initialized:
        if target is None or not (target.get("uuid") or target.get("pci_bus_id")):
            notes.append("cuda_already_initialized_without_verifiable_target")
            return _cpu("cuda_already_initialized_unverified", requested=True,
                        source=source, selector=selector, device_id=device_id,
                        notes=notes, mask=mask)
        notes.append("cuda_already_initialized_verify_only")
        return _plan("verify_current", None)

    if cuda_initialized is None:
        # Unknown init state: applying the mask may be inert. The probe identity
        # verification below is what makes the outcome truthful either way.
        notes.append("runtime_state_unknown_verify_after_mask")

    if target is not None and target.get("uuid"):
        mask["action"] = "set"
        mask["value"] = target["uuid"]
        mask["device_order"] = "PCI_BUS_ID"
        notes.append("mask_by_uuid")
        return _plan("apply_mask", 0)

    if target is not None and smi_ok and len(devices) > 1:
        return _cpu("identity_uuid_unavailable", requested=True, source=source,
                    selector=selector, device_id=device_id, notes=notes, mask=mask)

    notes.append("probe_sole_device_required")
    return _plan("probe_sole", None)


def apply_environment(plan: dict, env) -> dict:
    """Apply an ``apply_mask`` plan to ``env`` and record exactly what changed.

    Refuses (and records ``unchanged_refused``, ``applied=False``) when:

    * the plan is not ``apply_mask``, or
    * ``CUDA_VISIBLE_DEVICES`` is present at all — including an empty/whitespace
      value, which CUDA reads as "no device"; overriding it would un-hide GPUs
      the operator disabled, or race with a concurrent writer.

    ``CUDA_DEVICE_ORDER`` is only set when it is genuinely absent.
    """
    if not isinstance(plan, dict) or plan.get("mode") != "apply_mask":
        return plan or {}
    mask = plan.setdefault("mask", {})
    if mask.get("action") != "set" or not mask.get("value"):
        return plan
    if env is None:
        mask["action"] = "unchanged_refused"
        mask["applied"] = False
        return plan
    if CUDA_VISIBLE_KEY in env:
        mask["action"] = "unchanged_refused"
        mask["applied"] = False
        return plan
    env[CUDA_VISIBLE_KEY] = str(mask["value"])
    mask["applied_cvd"] = str(mask["value"])
    # Record the order key ONLY if this call actually wrote it; a pre-existing
    # value is somebody else's and must never be "rolled back".
    mask["applied_device_order"] = None
    if CUDA_ORDER_KEY not in env and mask.get("device_order"):
        env[CUDA_ORDER_KEY] = str(mask["device_order"])
        mask["applied_device_order"] = env.get(CUDA_ORDER_KEY)
    mask["applied"] = True
    return plan


def rollback_environment(plan: dict, env) -> dict:
    """Undo a mask this module applied, after the run decided to stay on CPU.

    Only touches what :func:`apply_environment` recorded as applied, and only if
    the current value is still exactly the applied one (a concurrent/operator
    mutation is preserved, never overwritten). Returns an action record::

        {"action": "not_applied"|"restored_absent"|"restored_original"|
                   "concurrent_mutation_preserved", "cvd": ..., "device_order": ...}

    NOTE: restoring the environment cannot undo a CUDA context that was already
    initialized on the selected device. The caller records that residual caveat.
    """
    action = {"action": "not_applied", "cvd": None, "device_order": None}
    if not isinstance(plan, dict):
        return action
    mask = plan.get("mask") or {}
    if not mask.get("applied"):
        return action
    env = env if env is not None else {}
    applied_cvd = mask.get("applied_cvd")
    applied_order = mask.get("applied_device_order")

    if applied_cvd is not None:
        if env.get(CUDA_VISIBLE_KEY) != applied_cvd:
            action["action"] = "concurrent_mutation_preserved"
            return action
        if mask.get("cvd_present"):
            env[CUDA_VISIBLE_KEY] = mask.get("original_cvd")
            action["cvd"] = "restored_original"
        else:
            env.pop(CUDA_VISIBLE_KEY, None)
            action["cvd"] = "restored_absent"

    if applied_order is not None:
        if env.get(CUDA_ORDER_KEY) == applied_order:
            if mask.get("device_order_present"):
                env[CUDA_ORDER_KEY] = mask.get("original_device_order")
                action["device_order"] = "restored_original"
            else:
                env.pop(CUDA_ORDER_KEY, None)
                action["device_order"] = "restored_absent"

    action["action"] = "restored"
    mask["rollback"] = dict(action)
    mask["applied"] = False
    return action


def verify_probe_identity(plan: dict, probe: dict) -> str | None:
    """Return a stable CPU reason when the probe contradicts the plan, else None.

    * ``probe_sole`` requires an **explicit** ``device_count == 1``; an unknown
      count is not verified. When the plan carries an expected device name (no
      identity was available before the probe), the probed name must be present
      and must agree (``names_agree``) — a sole *different* GPU is refused.
    * other modes compare GPU UUID first, then normalized PCI BDF. A missing
      UUID/BDF on the probe when one was expected is a mismatch, never a pass.
    * ``verify_current`` additionally requires the probe to describe ordinal 0,
      the only device the existing execution route uses.
    * **every** non-CPU mode must prove that the device the process will actually
      execute on is the verified one: ``current_device_after`` (measured with
      ``runtime.getDevice()``) must be 0. ``probe_gpu_backend`` restores the
      previous current device when it probes under ``Device(idx)``, so a probe
      that describes device 0 while the runtime is current on device 1 is NOT a
      qualification — ``selected_device_not_executable``. When the current device
      cannot be measured, only a physically safe sole-device view
      (``device_count == 1``) is accepted; otherwise
      ``execution_device_unverified``.
    """
    if not isinstance(plan, dict) or plan.get("mode") == "cpu":
        return None
    if not isinstance(probe, dict) or not probe.get("available"):
        return None

    mode = plan.get("mode")
    target = plan.get("target") or {}

    identity_reason: str | None = None

    if mode == "probe_sole":
        count = probe.get("device_count")
        if count is None:
            return "probe_device_count_unverified"
        if int(count) != 1:
            return "ambiguous_device_after_probe"
        expected_name = plan.get("expected_probe_name")
        if expected_name:
            actual_name = probe.get("device")
            if not actual_name:
                return "probe_device_name_missing"
            if not names_agree(expected_name, actual_name):
                return "probe_device_name_mismatch"
    else:
        if mode == "verify_current":
            idx = probe.get("device_index")
            # Only device 0 of this process is executed by the existing route.
            if idx is not None and int(idx) != 0:
                return "selected_device_not_executable"

        want_uuid = normalize_uuid(target.get("uuid"))
        want_pci = normalize_pci_bus_id(target.get("pci_bus_id"))
        got_uuid = normalize_uuid(probe.get("uuid"))
        got_pci = normalize_pci_bus_id(probe.get("pci_bus_id"))

        if want_uuid:
            if not (got_uuid and got_uuid == want_uuid):
                identity_reason = "probe_identity_mismatch"
        elif want_pci:
            if not (got_pci and got_pci == want_pci):
                identity_reason = "probe_identity_mismatch"
        if identity_reason:
            return identity_reason

    return _verify_execution_device(probe)


def _verify_execution_device(probe: dict) -> str | None:
    """Prove the process will execute on the device that was just verified.

    ``current_device_after`` is the runtime's OWN answer (``getDevice()``) after
    the probe restored its previous context. Execution uses device 0 of the
    process view, so anything else — or an unmeasurable current device with more
    than one visible device — is refused.
    """
    query_ok = probe.get("current_device_query_ok")
    current = probe.get("current_device_after")
    if query_ok is True and current is not None:
        return None if int(current) == 0 else "selected_device_not_executable"
    # Current device unmeasurable: only a sole visible device is physically safe
    # (there is no other device it could be).
    count = probe.get("device_count")
    if count is not None and int(count) == 1:
        return None
    return "execution_device_unverified"
