# Coco task 1 — consolidate accepted evidence and minimum product gap map
Mission ZM-ZEGRID-INSTRUMENTED-BETA-20261203; phase consolidation-1.
Read docs/qualification/zegrid-instrumented-beta-20261203/MISSION.md first.
Repository /home/tristan/.openclaw/workspace/worktrees/zemosaic-instrumented-beta-20261203
Branch feat/zegrid-instrumented-beta-20261203; HEAD bb9a76495daab6468c6bd210ec947a7beedf8ba4.

This is ONE bounded DOCUMENTATION task, not the whole implementation. Allowed outputs: CONSOLIDATION.md and OBSERVATION_GAPS.md under this mission doc directory, plus update STATE.md, and durable report. Do not create a framework, collector, new helper package or source/test change yet. No commits in this first task. Read existing source and accepted evidence as needed. Do not bulk-copy past reports or create new snapshot/manifest machinery. No experiment or pytest replay needed for documentation.

CONSOLIDATION.md: compact sourced numerical table covering all Owner lot-A topics. Each numerical claim has actual artifact path/field, domain/units and scope (measurement vs estimate vs reservation). Extract accepted P2 comparisons for tile influence and bounded/counting contributions, keeping confounders/backend/profiled labels. Compute deterministic array/mask terms from shape/dtype and explain which terms are model estimates, not physical RSS. Recovery measured VmHWM not sum PSS maxima, no measured VRAM peak. List still unknown empirical parameters without guessed coefficients. Partial model may use symbolic unknowns/explicit conservative fallback; model not beta publication gate. No new fit or NGC run.

OBSERVATION_GAPS.md: short table Owner observation -> actual existing function/artifact/field -> gap -> smallest native hook extension -> focused verification. Inspect real ResourceTelemetryController, crash_breadcrumbs, run_zegrid_mode/_build_one_cell_cache, existing live telemetry/provider/VRAM mechanisms, scheduler event/reservation points. Cover producer, consumer, overlap/resources, memory decisions, portable counters, default-OFF switch, bounded diagnostic export, failure isolation and overhead. Distinguish platform implementations verified by tests/source from actual tested OS hardware. Explain narrow preexisting baseline three failures if code inspection suffices; no speculative blanket diagnosis. Propose ONE bounded implementation lot, reusing current collectors, no parallel admission/worker system.

Acceptance: all six consolidation themes sourced and quantitative where evidence exists, unknowns honest, no reruns/invented coefficients; all Owner observation categories mapped to actual current code with minimal remaining hooks; no product modifications; branch/status/outputs known. Junior verifies before next lot. Nono review will be consolidated at product qualification, not a separate documentary certification loop.

Mandatory callback: incoming [Inter-session message] provenance contains exact Junior source session as sourceSession=<session-key>. This EXACT key is callback target; NEVER substitute agent:main:main unless literally supplied. Finish task/validation, write complete durable report FIRST to /home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.consolidation.r0.md. Include mission/phase/status/summary/files/commit if any/tests exact or NOT RUN/branch HEAD status/artifacts/blockers/recommended next single step. Then sessions_send(sessionKey=<exact sourceSession>,timeoutSeconds=0,message=...) using sessionKey ONLY, no label/guessed key.
Callback:
COCO_REPORT_READY
mission=ZM-ZEGRID-INSTRUMENTED-BETA-20261203
phase=consolidation-1
report=/home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.consolidation.r0.md
status=<DONE|BLOCKED|FAILED>
After callback accepted final assistant response EXACTLY REPLY_SKIP; also REPLY_SKIP on A2A reply steps. Callback failure => record failure, at most one same-key retry if transient, otherwise CALLBACK_FAILED. No native spawn/alternate transport/reset. Preserve this session across milestone lots and corrections.
