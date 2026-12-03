# ZM-ZEGRID-P3-A3 — Recovery, consolidation and instrumented beta

Mission: ZM-ZEGRID-INSTRUMENTED-BETA-20261203
Owner: Tristan Nauleau. Architect: Junior. Implementer: Coco. Independent consolidated review: Nono.

## Authoritative Owner decision (2026-12-03)
This mission supersedes prior consolidation/instrumented-beta instructions.
P2, P3-A1, P3-A2 CLOSED ACCEPT. P3-A3 Recovery ACCEPT. Calibration PARTIAL, to be completed with native observations. Instrumented Beta GO. P3-B/new-memory-contract activation HOLD.
Complex diagnostic harness development CLOSED permanently at r20; NO r21 or return to its corrections. Preserve historical evidence read-only. Do not copy the P3-A3 framework into product.

## Goal and invariants
Observe NORMAL REAL ZeMosaic pipeline under EXISTING safeguards, across workloads/platforms. Observer observes, NEVER decides. No modification of scientific algorithms, gauge, halo, contributor populations, selected provider/sink policy, safety margins, historical floors, coefficients, admission policies or scheduler decisions. No new scheduler/worker manager/admission system. No new dependency without justified Owner authorization. Collector failures must not alter scientific/admission behavior; incomplete observations labelled and excluded from calibrations they cannot support.

## Sequential lots
1. Consolidation: reuse accepted P2/A1/A2/A3 and recovery observations, no repeated NGC7023 experiments. Quantified PARTIAL analytical model distinguishing demonstrated components, measured quantities, assumptions, unknown empirical parameters and conservative fallbacks. Include seven-plane parity, tile-size influence, bounded-provider/counting-sink savings, GPU consumer reproducibility, deterministic allocation models and reservation/history-floor behavior. NO invented coefficients. Model completeness is NOT a beta publication gate.
2. Product instrumentation: audit current beta vs bb9a76495daab6468c6bd210ec947a7beedf8ba4, preferentially extend existing telemetry/breadcrumbs, only missing observation seams.
3. Proportionate qualification, independent Nono consolidated review, identifiable installable beta publication and native test instructions. STOP at published beta plus instructions. Coefficients finalized later from native data, no P3-B activation.

## Observation coverage required
Producer: FITS decoding/preparation and aligned cache build, planned/effective worker counts, individual worker memory, simultaneous aggregate, observable shared buffers/resources, FDs, preparation timings.
Consumer: N, patch/core geometry, actual provider/sink/backend, planned/effective tile, analytical workspace, process memory, active/reserved GPU pools where measurable, compute durations.
Concurrency/system: producer-consumer overlap, in-flight/prefetch units, simultaneous sampled peaks, available RAM, pressure/swap, device VRAM during compute, resources reserved/released.
Memory contract: analytical contribution, historical contribution, margins, available budgets, effective reservations, PLAN/ADMIT/RUN decisions, refusal causes, recovery attempts, actual tile/strategy changes. Explain each significant scheduler decision after the fact without changing it.

## Telemetry contract
Correlate time/phase/run/cell identities. Distinguish physical samples, sampled peaks, kernel high-water marks, analytical estimates, logical reservations. Never add non-simultaneous maxima; never conflate RSS/PSS/USS/private committed/file-backed residency. Adapt counters to Linux/Windows/macOS; unavailable => explicit reason, never silent estimated substitute. Deep telemetry explicitly enabled, default OFF; bounded output and measured overhead. Transferable diagnostic folder excludes scientific arrays, unnecessary personal paths/secrets. Preserve stop/resume lifecycles. No CUDA context creation in background sampling threads, no instrumentation-only device synchronization unless explicitly labelled and justified; prefer native CUDA-free probes already present.

## Qualification and publication
Proportionate product regression tests, seven-plane scientific parity on bounded synthetic/native product fixtures, scheduler-decision equivalence at identical resource inputs (not noisy different live resources), ON/OFF and failed collector, measured overhead, stop/resume, portable counter checks and independent review. Missing empirical coefficients do NOT veto safe documented instrumentation.
Owner explicitly authorizes PUSH beta after qualification + favorable review. Local mission commits allowed to produce reviewable/publishable changes. NO main promotion, stable release, tag or dependency change authorized. Do not modify ZeAlfie by default. Existing ZeSoftware distribution/interop mechanisms only. Document published SHA/version, ZeAlfie-compatible install procedure, enable switch, diagnostic location, rollback.

## Native campaign preparation, not automatic MSI execution
Short representative MSI witness: several real cache preparations, individual workers, actual producer-consumer overlap, simultaneous RAM peaks, VRAM during computation, scheduler reservations, high-N cells. Also TINYDEBIAN and voluntary tester collection instructions. No days-long rerun when short witness suffices. No automatic desktop/service stops, MSI access or real NGC repeats.

## Known baseline and isolation
Fresh git fetch confirms origin/beta == bb9a76495daab6468c6bd210ec947a7beedf8ba4, distance 0/0. Version 5.1.6. Isolated branch feat/zegrid-instrumented-beta-20261203 in this worktree. Original projects/zemosaic has unrelated todo.md + untracked docs: do not touch. Existing P2/A3 diagnostic worktree immutable.
Junior pre-change targeted four-file run found failures in three test_zegrid_resume_telemetry_truth cases (complete_gpu, complete_cpu, fresh_run). Output too verbose for retained tool transcript: do not invent pass count. One targeted reproduction retained at .a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.baseline-resume.log: 1 failed, 38 warnings, 7.91s, assertion samples3 with recorder.calls=[] at line212. Pytest imports isolated src via conftest.py. Baseline remains tracked-clean. Diagnose narrowly during instrumentation, do NOT weaken tests or fix scientific/admission policy.

## Evidence sources (read-only)
/home/tristan/.openclaw/workspace/worktrees/zemosaic-p2-1b-cache-bridge/docs/qualification/zegrid-p2-3-performance-confirmation-20261201/{JUNIOR_ACCEPTANCE.md,REFERENCE_EVIDENCE.json,STATE.md}
Same qualification parent: zegrid-p2-1b-cache-bridge-20261201; zegrid-p2-2a-first-real-cell-replay-20261201; zegrid-p3-a1-effective-memory-contract-20261201; zegrid-p3-a2-protocol-instrumentation-20261202. Start accepted summaries, inspect only referenced evidence needed.
/home/tristan/zegrid-experiments/p3-a3-native-once-20261203-RESULTATS.md and .verification.json
/home/tristan/zegrid-experiments/p3-a3-native-once-20261203-LjMyxy/{preflight.json,execution-receipt.json}: real N527 GPU A48 COMPLETE, 7/7 byte-identical; profiled stack304.524s, process VmHWM1426866176B, PSS only before/after, no VRAM peak. Floor/reserve5292236802B, raw minimum5880263114B, no reserve reduction authorized. Existing cache consumer only, NOT producer/multiworker calibration.
Old owner-review bundle conclusions can explain unknowns but are not an implementation blueprint.

## Exit deliverables
Consolidation + quantified partial model + remaining calibration parameters; product observation diff; actual tests/overhead/portability/stop-resume results; independent review; identifiable published beta; MSI/TINYDEBIAN/tester collection and rollback instructions. STOP after publication/instructions, calibration and P3-B remain separate.
