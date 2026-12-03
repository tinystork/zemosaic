# F4 — short qualification bounded lot (no code-correction scope unless a qualification probe proves a defect)
mission=ZM-ZEGRID-INSTRUMENTED-BETA-20261203
phase=native-instrumentation-qualification-f4
Repository=/home/tristan/.openclaw/workspace/worktrees/zemosaic-instrumented-beta-20261203
Branch=feat/zegrid-instrumented-beta-20261203
HEAD/base=bb9a76495daab6468c6bd210ec947a7beedf8ba4
Durable report=/home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.instrumentation.r2.qualification.md

SAME mission, SAME Coco session, NO RESET. This is the SEPARATE bounded F4 qualification lot that r1 correctly deferred. Do NOT re-run the full 46/278 suite automatically; do NOT touch the already-accepted F1/F2/F3 code paths unless a probe proves a defect.

F1/F2/F3 were independently ACCEPTED by Junior (see .junior.instrumentation.r1.verification.json). This lot is evidence-gathering, not feature work.

## Scope (four bounded probes, all passive-observer)
1. Frozen-resource scheduler decision equivalence: run a small product run TWICE with deep OFF vs ON under identical pinned/frozen resource conditions and assert the admitted plan/backend/cell set/commit identity are IDENTICAL (observer never changes admission/selection/decisions). Reuse existing fixtures; no new parallel mock engine.
2. Observer error/stop/resume parity: with deep ON, (a) a forced recorder open/write/close failure still publishes the science manifest/commits unchanged and no primary error; (b) stop/reason run_exit/run_end close idempotently (second close no-op); (c) resume into a NEW attempt folder leaves prior attempt intact and does not seq-reset/overwrite (verify two distinct attempt-<id> folders with independent seq=1).
3. Portable counter API coverage: assert sample_process_tree/system sweep on Linux returns labeled fields with units/source/availability/reason and that unavailable metrics are null+reason (not 0); add a small pure-function stub/simulation for Windows private-commit vs working-set and macOS unsupported-metrics that exercises the SAME labeling contract without real hardware (no MSI/corpus needed).
4. OFF/ON overhead: one small measured comparison (wall time + output bytes + extra files) of an otherwise-identical tiny product run deep OFF vs ON. Report the absolute/relative overhead number honestly; it must be SMALL and bounded (observer is passive/default OFF), but record the real number, not an aspirational one.

## Preserve / boundaries
Default OFF (OFF run allocates NO deep-telemetry folder/thread). No new framework/worker-manager/IPC/dependency/CUDA context/sync/allocator. No science/admission/selection/constant/margin/floor changes. No commit/push/version bump. No full suite. No re-verification of already-accepted F1/F2/F3 unless a probe proves a regression.

## Deliverable
Report with: each probe's exact command + result + artifact path; the overhead number; any defect found (if a probe proves a real defect, BLOCK that specific item with concrete cause and propose a minimal bounded fix for the next lot — do NOT silently fix wide scope here). Update STATE.md: F1/F2/F3 ACCEPTED (Junior r1 verification), F4 qualification evidence + result. Do NOT say beta qualified/published.

## Callback contract (mandatory)
Incoming [Inter-session message] provenance has EXACT Junior sourceSession=<session-key>. Write FULL durable report FIRST at /home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.instrumentation.r2.qualification.md, then sessions_send(sessionKey=<EXACT sourceSession>, timeoutSeconds=0, sessionKey only, no label):
COCO_REPORT_READY
mission=ZM-ZEGRID-INSTRUMENTED-BETA-20261203
phase=native-instrumentation-qualification-f4
report=/home/tristan/.openclaw/workspace/.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.coco.instrumentation.r2.qualification.md
status=<DONE|BLOCKED|FAILED>
After callback accepted, final response EXACTLY REPLY_SKIP (also on A2A reply steps). Callback failure: record, at most one same-key transient retry, else CALLBACK_FAILED. No spawn/reset/poll/alternate transport.
