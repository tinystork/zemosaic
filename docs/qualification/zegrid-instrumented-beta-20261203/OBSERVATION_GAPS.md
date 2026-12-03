# Observation gap map — minimum product instrumentation (phase consolidation-rework-1)

Mission `ZM-ZEGRID-INSTRUMENTED-BETA-20261203`, phase consolidation-rework-1. Coco.

Corrected per Junior's six factual groups. Every "have" row cites a REAL source
callable and states whether the value is persisted to an actual PRODUCT
artifact/field (the run manifest via `run_publication`), emitted to log/progress,
or only internal. The diagnostic driver's `preflight.json` /
`execution-receipt.json` are DIAGNOSTIC artifacts, NOT the installed product's
export, and are never cited as product export here.

Key facts that reshape the map:
* The counting sink and the in-run memory/VRAM samplers ALREADY EXIST in the
  product (see §A/B). Missing pieces are export correlation + bounded lifetime,
  not new samplers.
* `ResourceTelemetryController` CSV writes a FIXED `_DEFAULT_FIELDS` column set
  plus whatever payload keys appear in the FIRST emitted sample; later-only keys
  are dropped by `extrasaction="ignore"`. Dict-field existence is NOT proof of
  CSV export.

---

## A. Producer — FITS decode / aligned-cache build

| Owner observation | existing product callable / field (persisted?) | gap |
|---|---|---|
| planned worker count | `parallel.choose_workers` / `adaptive_worker_count` / `plan_cell_concurrency` → `cache_workers_per_cell`; `_build_one_cell_cache(workers=…)` (internal; not exported as one field) | publish the resolved count into the cell telemetry dict; `_pmap_meta.workers` is a REQUESTED CAP, not proof of actually-spawned distinct workers |
| effective worker identity | `_pmap_meta` `executor`/`pool_shutdown`/`workers`/`tasks` (internal) | `workers` is a cap, not spawned-count proof; no per-pid identity exported |
| individual worker memory | none — `sample_memory_components()` samples **SELF only, no pid arg** | reading workers after `pmap` join cannot see dead processes; need a live bounded observation DURING the real pool window (worker-local tiny sample before exit), NOT post-join |
| simultaneous producer aggregate | `zmem.PeakMemorySampler` (exists; `_run_cell_external` ~4648 uses it for the CONSUMER, not cache build) | no producer-side phase-bucketed sampler attached to `cache_build`; a SUM of child RSS double-counts shared pages — label any sum, never interchange PSS/USS/private |
| shared buffers / mapped cache residency | `file_provider.MemmapCanonicalProvider`; `smaps` per-mapping Rss/Pss | Linux `RssFile` (per-process) is NOT exact per-cache residency; per-mapping `smaps` is the honest source |
| FDs | `fd_limits.assert_cell_fd_budget`, `DEFAULT_MAX_OPEN_MAPPINGS` (admission budget) | FD-count observation is INDEPENDENT of the admission budget; no runtime FD count sampled |
| preparation timings | `instrumentation.Timings` phase profiling | per-worker split absent; `sum(child timings) == wall` is NOT an invariant (overlap/dynamic fallback) |

## B. Consumer — stack / provider / backend / tile

| Owner observation | existing product callable / field (persisted?) | gap |
|---|---|---|
| N, patch/core geometry | `patch_shape_hw`, `patch_geometry_identity`; manifest `canvas`/`n_frames`/`frame_ids` (persisted) | CORE plane shapes/dtypes are in receipts, not all in the manifest; publish typed plane shapes if required |
| actual provider / sink / backend | `_make_cell_provider`; `_run_cell_stream` ~4146 + `_run_cell_external` ~4523 wire `BoundedCountingRejectionSink`; `storage_info.sink` metrics (persisted in manifest `storage`/per-cell); `backend_reported` | sink metrics persisted; the `rejection_sink.py` "not wired" docstring is stale — correct docs, no code gap |
| planned/effective tile | admission `requested_tile_px`/`historical_tile_px`/`admitted_tile_px`/`tile_changed`/`tile_source` | computed internally; NOT all persisted to a single product manifest field — gap = export the resolved tile decision |
| analytical workspace | `model_peak_bytes`, `reservation_bytes`, `FITTED_MEMORY_MODEL` | internal; the product manifest persists `aggregate_peak_rss_kib` / `ram_contract`, not the full analytical workspace decomposition — gap = export |
| process memory (consumer) | `zmem.PeakMemorySampler` in `_run_cell_external` ~4648 (`memory_probe=mark`, stop in `finally`) | exists; bounded-output/lifetime: sampler keeps an UNBOUNDED list historically — do not expand to full-run tree sampling without a bounded-output design |
| active/reserved GPU pools | `vram_high_water.VramHighWaterSampler` started in `run_zegrid_mode` ~23306 when telemetry+GPU active, recorded ~31072 → `per_cell_diagnostics.vram_high_water` (persisted in manifest) | exists (MAX-of-gpu_used_mb); gap = correlation with tile/reservation and bounded export, not a new sampler |
| compute durations | `instrumentation.Timings`, `stack_phase_profile`; manifest `timings` (persisted) | present |

## C. Concurrency / system

| Owner observation | existing product callable / field | gap |
|---|---|---|
| producer-consumer overlap | `parallel.BoundedPipeline` backpressure/overlap/ledger | real simultaneous RAM of producer+consumer unmeasured (U1/U6); one observation window with timestamps + known identity/coverage, not a non-simultaneous max |
| in-flight / prefetch | admission `prefetch_units`/`queue_max`/`units_in_flight`; `cells_in_flight` | present analytically; export, not new logic |
| simultaneous sampled peaks | `memory_peak.PeakMemorySampler`, `sample_memory_components` | self-only sampler; aggregate must be labelled (RSS sum double-counts shared pages) |
| available RAM / pressure / swap | `psutil.virtual_memory().available`; `sample_memory_components` `VmSwap` (Linux only) | present |
| device VRAM during compute | `VramHighWaterSampler` (~23306) | present (MAX gpu_used_mb); correlate with reservation |
| resources reserved/released | `resource_recovery`, `host_allocation_recovery`; GPU pool release (`canonical_streaming`) | present |

## D. Memory contract — scheduler decisions

| Owner observation | existing product callable / field (persisted?) | gap |
|---|---|---|
| analytical/historical/margins/budgets/reservations | `ram_contract`, `resource_envelope`, `reservation_bytes`, `memory_observations_from_commit_records` | internal; manifest persists `ram_contract` + `aggregate_peak_rss_kib`; full per-cell reservation decomposition not exported as one block — gap = export |
| PLAN/ADMIT/RUN decisions | `ram_contract.AdmissionController`, R55 host/device admission | computed; NOT a unified persisted ledger in the product manifest — the diagnostic `preflight.json` is a SEPARATE diagnostic-driver artifact, not product export |
| refusal causes | `LayoutInfeasible`, `AdmissionExhausted`, R55 `reason_code` | surfaced in log/progress and some in per-cell diagnostics; gap = persist structured refusal reasons in product manifest |
| recovery attempts | `host_allocation_recovery`, `resource_recovery`, `recovery_attempt` | present in code; export coverage partial |
| actual tile/strategy changes | `tile_changed`, `tile_source` | internal; gap = export resolved decision |

## E. Telemetry contract cross-cuts

| Owner requirement | existing | gap |
|---|---|---|
| portable counters | `memory_peak.platform_capability` (Linux full; Windows private-commit upper bound; macOS USS) | Windows commit/pagefile/working-set unqualified (U4) — needs a real Windows/MSI capture, not a Linux substitution |
| default-OFF switch | `ResourceTelemetryController(enabled)`, `VramHighWaterSampler` (started only when telemetry consumer exists + GPU), telemetry `None` default | already default OFF; keep |
| bounded diagnostic export | `run_publication`/`run_artifacts`; `crash_breadcrumbs` JSONL; CSV fixed fields | verify no science arrays / personal paths / secrets; CSV `_DEFAULT_FIELDS` + `extrasaction=ignore` means export is bounded but also DROPS later-only keys — document, don't assume |
| failure isolation | every collector guarded (exceptions swallowed, reasons not zeros) | for EXISTING collectors this holds; for NEW unwritten hooks this is a qualification-to-do, not a claim |
| measured overhead | `ResourceTelemetryController` disk-walk rate limit (`disk_min_interval_sec`) | per-category ON/OFF overhead not yet quantified |

---

## Preexisting baseline failures (narrow, source-inspected — CONFIRMED by Junior)

`tests/test_zegrid_resume_telemetry_truth.py` (complete_gpu, complete_cpu,
fresh_run) fail because `_TelemetryRecorder` implements only `maybe_emit_stats`
(line 59), while `run_zegrid_mode` publishes via the full controller API
`telemetry.emit_stats(ctx, force=_is_boundary)` (`zemosaic_zegrid_mode.py:20808`).
The swallowed `AttributeError` leaves `recorder.calls == []`:
* complete_gpu → `assert samples3, recorder.calls` fails (line 212);
* complete_cpu / fresh_run → `_phase3(recorder)[-1]` `IndexError`.
`test_partial_resume_splits_pending_and_restored` is unaffected (no recorder).
This is a test-seam mismatch (classic `maybe_emit_stats` worker seam vs the
ZM-ZEGRID-DISK-TELEMETRY controller seam), NOT a science/admission defect.
Remediation (implementation lot): mirror the controller surface on the recorder
(`emit_stats(self, ctx, force=False)` appending `dict(ctx)`) — a harness
correction, not a weakened assertion.

## Proposed ONE future native implementation lot (based on corrected hooks)

1. Export the ALREADY-SAMPLED values: persist the resolved tile/admission
   decision, per-cell reservation decomposition, and structured refusal reasons
   into the product manifest (correlate existing `ram_contract` / `vram_high_water`
   / `storage` fields); no new sampler for consumer/VRAM.
2. Add ONE producer-side live observation: a bounded, self-only component sample
   (or worker-local tiny sample before exit) DURING the real cache-build pool
   window, explicitly labelled (RSS sum double-counts shared pages; short-lived
   missed worker = explicit incomplete), with a bounded-output/lifetime design
   (do not unbounded-list the existing sampler).
3. Fix the resume-telemetry test recorder seam (`emit_stats`) and re-run the
   focused suite; assertions verify accurate fields/reasons/identities/temporal
   aggregation and UNCHANGED decisions/science under identical resource inputs —
   NOT `measured VRAM ≤ reservation`, NOT `sum(child timings) == wall`, NOT
   `planned workers == effective workers`.
4. Verify the export folder is bounded and sanitized (no science arrays /
   personal paths / secrets) and that the CSV field set is documented.

No new framework, no new parallel admission/worker system, no new dependency, no
science/policy change.
