# TASK2 code correction 2 — F1 residual observation wiring only (F2/F3/F4 CLOSED)
mission=ZM-ZEGRID-INSTRUMENTED-BETA-20261203
phase=native-instrumentation-rework-2
Repository=/home/tristan/.openclaw/workspace/worktrees/zemosaic-instrumented-beta-20261203
Branch=feat/zegrid-instrumented-beta-20261203
HEAD/base=bb9a76495daab6468c6bd210ec947a7beedf8ba4
Durable report=/home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.instrumentation.r3.md

SAME mission, SAME Coco session, NO RESET. This is corrective iteration 2 (max 3). NOT old harness.
Read Nono closure review .nono.instrumentation.r1.md and Junior r1/r2 verifications first.

## Verdict to act on
Nono review1 (closure) = FINDINGS, but ONLY F1 partial. F2 (cadence/cap/null/reasons), F3 (attempt/pid/allowlist/error tokens), F4 (qualification) are CLOSED — do NOT rework them. The 28 CORE OFF/ON parity and default-OFF invariants are preserved. Junior independently confirmed Nono's F1 residual against source:
- only 10 emit points exist: run_start, run_identity, phase, plan_admission, producer_start/end, consumer_start/end, and ONE cache-preparation `decision` failure (mode.py:7122/7168/7369/7512/20375/20871/23143/24197/25695).
- `plan_admission` emits `backend_requested`+`backend_executed` but NOT `backend_selected` (the allowlist has the field; it is never emitted).
- `consumer_sample`, `consumer_failure`, successful PLAN/ADMIT/RUN, reserve/release, refusal/recovery/retry/tile-change, and cleanup events are DEFINED in schemas but NEVER emitted.

This is a real observation-coverage defect, not a calibration unknown. Fix it in ONE bounded batch.

## F1 wiring to add (passive, guarded, already-computed scalars, NO new scheduler/planner/worker-manager/IPC/framework/dependency)
Use EXISTING native objects/hooks as fact sources — copy scalars at boundaries, never reconstruct authority:
- admission rule `_admit_load_candidate` (mode.py ~2619), `AdmissionExhausted` (~5769), `plan_budget_bytes`/`admit_budget_bytes`, `cell_reservations` dict (~8798), `reservation_source`/`reservation_cell_id`, `_release_unit_cache` (~7302), `_final.cell_specs`/`_final.gpu_used`, `_run_cell_stream`/`_run_cell_external` (already wire the actual sink/provider), `_prepare_cell_source_*` and `_cell_cache_frame_worker` (already carry cell/patch/N).

Required NEW emits (all `_deep_emit`/`_deep.emit`, never fatal, never a decision input):
1. `plan_admission` must ALSO emit `backend_selected` (the actual selected backend, distinct from requested and executed), plus per-cell N/patch_hw/core/provider/sink/workspace facts you can copy from `_final.cell_specs`/cell_ctxs (already computed at the per-cell bounds loop ~23170); do NOT invent active/reserved device pool numbers that aren't computed.
2. Successful PLAN / ADMIT / RUN decision events: emit `decision` (kind=`plan_admit`/`admit`/`run`, status=`accepted`) at the real admission outcome boundaries, copying `plan_budget_bytes`, `admit_budget_bytes`, `reservation_source`, backend, cells_total from the native `_admit_load_candidate` result / `_final` / `AdmissionController` observations you already have. No second planner run.
3. Refusal / recovery / retry / tile-change / replan events: emit `decision` (status=`refused`/`retry`/`tile_change`, `reason_code` = STABLE token e.g. `AdmissionExhausted`/`replan`/`fallback`, `retry_count`, `tile_px`, `backend`, `reservation_bytes`) at `AdmissionExhausted` and the bounded-replan/fallback/tile-change boundaries. Reason codes stable tokens, never exception text.
4. Reserve / release: emit `decision` (kind=`reserve`/`release`, status, `reservation_bytes`, `cell_id`, `reservation_source`) at reservation creation (`cell_reservations`/`reservation_bytes`) and at `_release_unit_cache` / cleanup. Release must fire even when no science manifest is written.
5. `consumer_start`/`consumer_end` must carry ACTUAL N/patch_hw/core/provider/sink/workspace/backend facts (from the prepared cell + actual sink/provider already wired by `_run_cell_stream`/`_run_cell_external`), not only cell/backend/mode/tile. Keep arrays/frame-paths out.
6. `consumer_sample`: add a bounded consumer-side sweep using the EXISTING `zdeep.sample_process_tree` (with cell_id) during consumer compute so the producer+consumer OVERLAP and in-flight/prefetch window is observable. Reuse current CUDA-free-VRAM sampler for device-during-compute facts (no second GPU collector, no CuPy from observer thread, no context/sync/allocator action to measure). If a platform metric is unavailable, honest null+reason.
7. `consumer_failure`: emit at the consumer failure path with `cell_id`, `stage`, stable `error_token` (no exception text). Broad exceptions must not mask primary error or change the scientific payload.
8. Cleanup/close: emit a structured `decision` (kind=`cleanup`, status=`closed`, `cell_id`, `run_id`, reservation-release facts) at the actual close/cleanup boundary before `zdeep.close_all` (do not touch close_all itself).

## Boundaries / preserve (non-negotiable)
- Passive observer only; every emit guarded `try/except` and never consulted for decisions; OFF path byte-for-byte unchanged (no folder/thread/periodic work when deep OFF).
- No new framework/worker-manager/admission authority/IPC/dependency/CUDA context/sync/allocator action. No science/admission/selection/constant/margin/floor/prefetch/concurrency/retry decision changes. No commit/push/version bump. No full suite, no NGC/real corpus.
- Do NOT rework F2/F3/F4 or the already-accepted r1 F1 correlation (run_id/cell_id/attempt_id, producer/consumer start/end identity, plan-after-adoption). Only ADD the missing wiring above.
- If a specific fact is genuinely not computed natively, do NOT invent it: emit the event with the fields you DO have and a stable `reason_code`/`unavailable_reason` for the absent field. Never fake a measurement.

## Bounded tests (targeted only)
Add focused regression asserts for the NEW wiring:
- real tiny product run (admitted): events include plan_admission with `backend_selected`, `decision` plan/admit/run accepted, reserve/release, consumer_sample, cleanup.
- a known refusal/recovery fixture (already in product tests) asserts `decision` status=refused/retry with stable reason_code, no exception text.
- consumer_failure path emits error_token (no exception text).
- 28 CORE OFF/ON parity + decision-equivalence + default-OFF invariants still hold (reuse existing asserts; do not weaken).
Run ONLY changed tests + critical neighbors once; save exact logs to .a2a-reports. No full 46/278 suite.

## Deliverable / acceptance
F1 residual closed: every Owner-required decision/overlap/device/cleanup/consumer fact now observable from already-computed native scalars; coverage table updated (what is wired vs what is unavailable-with-reason vs fundamentally-not-computed); no invented measurements. Update STATE.md (F2/F3/F4 closed; F1 wiring rework2 done). Do NOT say beta qualified/published.

## Callback contract (mandatory)
Incoming [Inter-session message] provenance has EXACT Junior sourceSession=<session-key>. Write FULL durable report FIRST at /home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.instrumentation.r3.md, then sessions_send(sessionKey=<EXACT sourceSession>, timeoutSeconds=0, sessionKey only, no label):
COCO_REPORT_READY
mission=ZM-ZEGRID-INSTRUMENTED-BETA-20261203
phase=native-instrumentation-rework-2
report=/home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.instrumentation.r3.md
status=<DONE|BLOCKED|FAILED>
After callback accepted, final response EXACTLY REPLY_SKIP (also on A2A reply steps). Callback failure: record, at most one same-key transient retry, else CALLBACK_FAILED. No spawn/reset/poll/alternate transport.
