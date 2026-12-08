# PHOTO-2B — GPU device selection prerequisite (integration-device-1, rework r3)

* mission `ZM-PHOTO-2B-20261208`, task `PHOTO2B-INT-DEVICE-1`, beta `fa8da46` +
  this change
* status: **EXPERIMENTAL prerequisite, reworked after review**; the photometry GPU
  owner is NOT part of this change and no performance/parity claim is made.

## 1. Problem

The Qt GUI persists `use_gpu_phase5` (checkbox), `gpu_selector` (display name) and
`gpu_id_phase5` (CUDA ordinal, `None` for the `CPU (no GPU)` entry). The ZeGrid run
path (`zemosaic_worker` → `run_zegrid_mode`) resolved only the boolean and then
called `core.zegrid.gpu.probe_gpu_backend()`, which probes **device 0 of the
process, whatever the operator's visibility says**. A user with more than one GPU
could select GPU #1 and the engine would use GPU #0, reporting the wrong device.

## 2. What this change does

1. `core/zegrid/gpu_device_selection.py` (new, pure policy, stdlib only): parses the
   GUI payload, maps it to a device identity, decides whether the process can reach
   it, applies/rolls back a mask, and verifies the probed device afterwards.
2. `core/zegrid/gpu.py`: `probe_gpu_backend(device_index=None)` describes **and**
   memory-queries the same device (`with cupy.cuda.Device(idx)`) and adds
   `device_index`, `device_count`, `pci_bus_id`, `uuid`, `compute_capability`.
   `None` means **device 0 of this process** (historical caller behaviour), not
   "whichever device is current".
3. `zemosaic_zegrid_mode._r55_resolve_gpu_probe`: resolves the selector **before**
   the first CUDA touch, applies a safe mask, probes, verifies identity, and rolls
   the mask back on a CPU outcome. `gpu_context` / manifest `gpu` block gain the
   same additive identity fields.

Not changed: GUI widgets, config keys, worker classic routes,
`photometric`/`execution`/`canonical`/`parallel`/models, dependencies.

## 3. Selection semantics

| situation | outcome |
|---|---|
| GPU OFF (or explicit `use_gpu=False`) | CPU `gpu_not_requested`; **no probe / no SMI query / no env write** |
| `gpu_selector` = `CPU (no GPU)` | CPU `cpu_selected` (a stale id is not trusted) |
| id `bool` / negative / non-int | CPU `invalid_device_id` (a `bool` is never coerced to 0) |
| selector + id, `nvidia-smi` name agreement | `apply_mask` by **GPU UUID**, ordinal 0 |
| several devices share the selector's simplified name | CPU `ambiguous_device` (a name+ordinal payload cannot identify one) |
| selector name ≠ that id's device | CPU `selector_name_mismatch` |
| id absent from the host | CPU `device_index_not_found` |
| no selector, exactly one device | sole device (`sole_device_from_nvidia_smi`) |
| no selector, several devices | CPU `ambiguous_device` |
| explicit id, no identity available (id > 0) | CPU `identity_unverifiable` |
| CUDA already initialized | `verify_current` only; never re-pinned; probed device must be ordinal 0 |
| unknown init state | mask applied, then identity verified (a wrong device is caught) |
| identity mismatch after probe | CPU `probe_identity_mismatch` + mask rolled back |

### Presence, not value (operator visibility)

`CUDA_VISIBLE_DEVICES` is never rewritten when the key **exists** — including an
empty string, whitespace, or an entry containing an empty field. CUDA reads those
as "no device visible"; the planner returns CPU `cvd_excludes_selected_device`
and the environment stays byte-identical. Only a genuinely **absent** key may be
set. If the key appears between planning and applying, the apply is refused
(`unchanged_refused`), the run fails closed with `cvd_appeared_before_apply`, and
nothing is claimed as applied.

| operator mask | behaviour |
|---|---|
| absent | mask by GPU UUID allowed |
| `""` / `"   "` / `"0,,1"` | CPU `cvd_excludes_selected_device`, env untouched |
| `-1` | CPU `cvd_excludes_selected_device` |
| one UUID entry | used as-is, verified by UUID after the probe |
| one numeric entry | used as-is; when an explicit selection exists it needs a real identity (`operator_mask_unverified` otherwise) |
| multi UUID, selected device first | allowed, ordinal 0 |
| multi UUID, selected device not first | CPU `operator_mask_ordinal_unsupported` |
| multi numeric | CPU `cvd_multi_unverified` |

### Only device 0 is executable today

The engine's GPU work runs on device 0 of the process. A plan needing a non-zero
relative ordinal is refused (`operator_mask_ordinal_unsupported`) rather than
"verified" and then executed on device 0. Multi-device execution pinning is future
work, not silently assumed here.

### Identity, and what "verified" means

Selection is by **GPU UUID** (order-free); `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set
only when it was unset and a UUID mask is applied. The probe must report the same
UUID (or normalized PCI BDF) as the selected device; a missing UUID/BDF when one
was expected is a mismatch, never a pass.

On a multi-GPU host with distinct names, the GUI ordinal is treated as the
`nvidia-smi` index — that is an **assumption**, recorded as
`ordinal_equivalence_assumed` in the plan, not a proof. Identical simplified names
are refused as ambiguous. The only hardware this was executed on is a single-GPU
host, so multi-GPU behaviour is policy + tests, not a qualified result.

## 4. Probe-sole verification

When no identity data is available (`nvidia-smi` absent, explicit id `0`), the
plan is `probe_sole` and the probe must prove:

* `device_count` is **explicitly 1** (an unknown count → `probe_device_count_unverified`);
* if the GUI named a device, the probed name exists and agrees
  (`probe_device_name_missing` / `probe_device_name_mismatch`).

Without a GUI name, a sole device is accepted with the limited identity scope
"one device, name unverified" — never as proof that a named device was selected.

## 5. Rollback on a CPU outcome (D4)

When a mask was applied and the run then stays on CPU (identity mismatch, budget
refusal, probe unavailable), only the values this code applied are restored —
and only if the current value is still exactly the applied one. A concurrent or
operator mutation is preserved (`concurrent_mutation_preserved`). The action is
recorded in `device_selection.env_rollback`; the residual caveat is recorded too:
restoring the environment cannot undo a CUDA context already initialized on the
selected device.

## 5b. Execution identity — the probe must describe the device we will run on

`probe_gpu_backend` probes under `with cupy.cuda.Device(idx)`, which **restores**
the previous current device on exit. So a probe can describe device 0 (matching
the selected UUID) while the runtime stays current on device 1 — and the engine
executes on the *current* device. Every non-CPU selection mode therefore requires
the measured execution device to be the verified one:

* the probe records `current_device_before` / `current_device_after` (each an
  actual `runtime.getDevice()` call — never assumed) and
  `current_device_query_ok`;
* `current_device_after != 0` → CPU `selected_device_not_executable` (the probe's
  identity is truthful, the execution device is not the selected one);
* the current-device query unavailable and more than one visible device → CPU
  `execution_device_unverified`; with exactly **one** visible device the view is
  physically safe (there is no other device it could be) and is accepted;
* the manifest carries the measured values as `device_current_before` /
  `device_current_after`.

This applies to `apply_mask` (including the unknown-init-state case where the mask
may be inert), `use_existing_mask`, `verify_current` and `probe_sole`. Device
activation is refused *before* any GPU work; the owned mask is rolled back.

## 6. Stable CPU reasons

`gpu_not_requested`, `cpu_selected`, `invalid_device_id`, `device_id_missing`,
`device_index_not_found`, `selector_name_mismatch`, `ambiguous_device`,
`ambiguous_device_after_probe`, `identity_unverifiable`,
`identity_uuid_unavailable`, `cvd_excludes_selected_device`,
`cvd_multi_unverified`, `operator_mask_unverified`,
`operator_mask_ordinal_unsupported`, `cuda_already_initialized_unverified`,
`probe_identity_mismatch`, `probe_device_count_unverified`,
`probe_device_name_missing`, `probe_device_name_mismatch`,
`selected_device_not_executable`, `execution_device_unverified`, plus the
mode-level `cvd_appeared_before_apply` and budget refusal
`vram_budget_insufficient`.

They surface through the existing `gpu_fallback_reason` /
`manifest.gpu.fallback_reason` fields.

## 7. Verification performed (local)

* `tests/core/test_core_photo_2b_gpu_device.py` — 67 tests on the project venv
  (one real MX150 probe) and 66 + 1 skipped on `/usr/bin/python3` (no CuPy, driver
  CLI present). The skip needs BOTH an independent child-process CUDA capability
  check (CuPy importable + `getDeviceCount() > 0`) AND `nvidia-smi` for the
  identity cross-check — never `nvidia-smi` alone, never the probe under test.
  A fake-CuPy regression drives the REAL probe with current device 1 and a
  matching GPU-0 identity: it is refused `selected_device_not_executable`.
* Focused regressions with the 2A counts and durable-identity suites: 119 passed.
* Tiny real probe: `apply_mask` by UUID, probe `NVIDIA GeForce MX150`,
  `pci=0000:01:00.0`, `uuid=GPU-5d6a…e36e`, VRAM 2 091 253 760 / free
  2 050 621 440, `current_device=0/0`, identity verified; `MemAvailable`
  2.33 → 2.05 GiB, **swap unchanged**, peak RSS 434 MiB.

## 8. Limits

* Single-GPU hardware only; multi-GPU paths are policy+tests and fail closed.
* A non-CuPy CUDA client that initializes the runtime before this code cannot be
  detected; its effect is caught as an identity mismatch.
* `gpu_readiness` / `gpu_external` keep their own probing (device 0); they were not
  rewired in this bounded task.
* No photometry owner, no admission/IPC, no GUI wiring, no performance or parity
  claim, no mosaic run in this task.
