## Beta publication authorized — 2026-11-29

Tristan explicitly requested publication after final acceptance. Exact eight-file lot, independent Junior53PASS383.20s and Nono r2ACCEPT; source hashes unchanged since validation. Earlier NOT PUBLISHED references below are historical; publication commit and remote verification are recorded separately. No Windows runtime/store/OS changes.

## Current status — Junior FINAL ACCEPT LOCAL, 2026-11-29

Nono r2 ACCEPT and independent Junior53PASS383.20s; finalsource hashes and exact8paths verified. All material findings closed after2Coco corrections. NOT COMMITTED / NOT PUBLISHED. No Windows/runtime/store/OS change. Limits: simulatedhost observations/fakeGPU/realCPUscience, no native pressure qualification. Durable acceptance: /home/tristan/.openclaw/workspace/.a2a-reports/ZM-HOST-OVERHEAD-TOLERANCE-RECOVERY-20261129.junior.acceptance.md. No active worker. Next: publication only on explicit user request. Earlier sections below are historical.

# Host overhead tolerance / recovery — mission state

Mission: ZM-HOST-OVERHEAD-TOLERANCE-RECOVERY-20261129
Status: REWORK-2 IMPLEMENTED — awaiting Junior independent acceptance and Nono readonly review
Repository: /home/tristan/.openclaw/workspace/worktrees/zemosaic-host-overhead-recovery
Branch: fix/host-overhead-tolerance-recovery
Base/final HEAD: a0e84298023fd92b1368bdbea91735bb679a0cf5 (no commit created)

Rework-2 is the second corrective iteration. It implements the five bounded
corrections in Nono r1 and does not redesign the verified D/E/F mechanisms.

## Rework-2 corrections

- **R1 — fresh credit at consumption.** At the first consume of the retried
  Cell, the wrapper re-collects a fresh host observation, recomputes the hard
  capacity/reserves for the full projected peak, and re-evaluates the EXISTING
  approved loan against `fresh_budget + loan`. This applies even when the loan
  delta is zero, and enforces the observation freshness/commit/cgroup rules at
  execution time. The cached rebuild hard value no longer governs a delayed
  consume. The fresh result is published as `host_revalidation`.
- **R2 — cleanup before the governing observation.** The failure handler
  extracts the lightweight failure/unit facts, then detaches the failed
  exception chain's traceback/cause/context references and collects BEFORE the
  retry plan and `_rebuild_for_retry` observation. The product weakref proof is
  checked at the FIRST fresh retry observation
  (`released_at_first_fresh_observation=true`).
- **R3 — one hard model for RAM-only.** `hard_capacity_for_demand` is shared by
  the policy, rebuild and fresh-consume checks: a demand that fits physical
  room needs no page credit, so unknown swap is irrelevant and a physical-only
  hard bound (min with a known commit capacity) is returned. A paging demand
  with unknown swap still fails closed; Windows/Linux strict known-commit gates
  are unchanged. The policy decision and helper now agree for RAM-only.
- **R5 — store ambiguity is terminal.** The provenance guard catches ONLY
  `StoreNotFoundError` as “not committed”. `StoreFormatError`, IO or index
  errors terminate with `store_state_ambiguous` (`retry_eligible=false`,
  `exhausted=true`, no CPU fallback, no new commit) and retain prior store
  bytes. A registry snapshot failure is likewise terminal
  (`registry_state_ambiguous`) instead of weakening the uncommitted proof.
- **R7 — deterministic product tests.** The test driver injects documented
  Linux and Windows SIMULATED `collect_host_observation` values (including a
  no-swap and a no-pagefile variant) while the pipeline, ledger, store and CPU
  science remain real and the GPU probe is clearly fake. The A test no longer
  depends on the host's physical swap; `paging_permitted=true` comes from the
  simulated Linux 8 GiB swap observation. A no-page-capacity refusal case and
  an R1 preparation/commit-change fixture were added.

## Files

- `src/zemosaic/core/zegrid/host_overhead.py` — shared
  `hard_capacity_for_demand`, demand-aware helper, RAM-only physical bound.
- `src/zemosaic/core/zegrid/host_allocation_recovery.py` — unchanged from
  rework-1 (narrow direct classification, per-Cell decreasing retry,
  exception-reference release).
- `src/zemosaic/core/zegrid/parallel.py` — unchanged from rework-1 (explicit
  tolerance permit, conditional ledger keys).
- `src/zemosaic/zemosaic_zegrid_mode.py` — R1 fresh-consume revalidation,
  R2 cleanup ordering, R5 store/registry guards, revalidation telemetry.
- `tests/test_zegrid_host_overhead_tolerance.py` (35)
- `tests/test_zegrid_host_allocation_recovery_pipeline.py` (7)
- `tests/test_zegrid_host_allocation_recovery_product.py` (9 subprocess)
- This state document.

## Evidence (rework-2)

- New tests: **51 passed in 339.45 s** (35 pure + 7 pipeline + 9 product).
- `tests/test_zegrid_ic63_resume_overlap.py` + `tests/test_zegrid_gpu_percell_tiles.py`
  → **60 passed in 130.13 s** (rework-1 run; re-run after rework-2 below).
- `tests/test_zegrid_gauge_swap_capacity.py` + `tests/test_zegrid_resume_m3_recovery.py`
  → **86 passed in 3.53 s** (rework-1 run).
- Product R1 fixture: the loan is granted on the rebuild observation, then the
  preparation/commit capacity changes while physical RAM is unchanged; the
  fresh consume gate refuses before allocation, the retry does not execute, and
  the prior commit remains durable.
- Product no-page cases: Linux no-swap and Windows no-pagefile observations
  refuse the loan before execution with `NO_PAGE_CAPACITY`; prior commits are
  retained and there is no CPU fallback.
- Product R5: an injected `StoreFormatError` after the consumer failure is
  terminal (`store_state_ambiguous`), leaves prior store bytes intact, creates
  no new commit and does not retry.
- A product test with need > 0 now uses a fully simulated Linux observation and
  still grants/executes with `paging_permitted=true`.

## Rework-1 evidence provenance correction (R7)

The rework-1 A test mocked only `zz.available_memory_bytes`; its tolerance
decision used the LIVE host collector and `paging_permitted=true` depended on
the host's physical swap. That label was inaccurate. Rework-2 corrects it: all
product tolerance/no-page fixtures now inject documented simulated
`collect_host_observation` values inside the test driver only. The rework-1
result remains valid as an executed observation, but it is NOT a fully simulated
provenance and must not be cited as such.

## Pre-existing failures at base a0e8429 (not caused here)

- `test_zegrid_r55e7_active_gpu_per_tile_host_bound.py::test_product_decision_is_largest_feasible_dynamic_tile`
  (`gpu_tile_max 578` vs pinned `507`).
- `test_zegrid_gauge_swap_wiring.py` two envelope-budget cases.
- `test_zegrid_r55d2_cpu_active.py` four cases.
These reproduce on the clean base and were not modified or weakened.

## Documented limitations (non-blocking)

- m1: a commit `MemoryError` is still labelled `host_allocation_failure` in the
  generic origin, though `retry_eligible=false`, cause preserved and terminal.
  A dedicated `R55_DURABLE_COMMIT_FAILURE` label would be cosmetic.
- m2: `base_bytes=budget` intentionally charges the whole admitted budget as
  simultaneous demand, including already-resident baseline/shared bytes. This is
  conservative (may refuse a legitimate loan on a tight commit) and is not a
  new accounting rewrite.
- m3: the injected temporary is 16 MiB; it proves the traceback/release
  mechanism, not the physical 400 MiB incident magnitude.
- Windows/Linux paging remains simulated; no native pressure, no real OOM/swap
  exhaustion, no CUDA claim. `paging_observed_bytes` is always null.
- The bounded retry requires the frozen per-Cell plan + live durable store
  (IC63 class); other classes keep historical handling.

## Report

`/home/tristan/.openclaw/workspace/.a2a-reports/ZM-HOST-OVERHEAD-TOLERANCE-RECOVERY-20261129.coco.r2.md`
Next: exact-source callback, Junior verification, Nono readonly review.

## Host-overhead REWORK2 independently verified -> Nono review2 active
MatchingCoco.r2 DONEreport/provenanceverified. Branchfix/host-overhead-tolerance-recovery HEADa0e8429 unchanged,8expectedpaths,diffcheckPASS. SourceR1freshcollectorandfullhard/loanrevalidationatconsume,R2cleanupBEFOREgoverningsample,R3sharedphysical-onlyhardforRAMonlyunknownswap,R5StoreNotFoundONLYallowsretry/registryambiguityterminal,R7testobservationsSIMULATEDWindows+Linux/previousr1provenancecorrected. Parallel+allocationhelperSHAunchangedr1;4sourcescheckedagainstfinalreceipt.
Junior independent53PASS383.20s(51new+2olddeadlocks),no broadenedbaselinesweep. PureR3repro unknownswapRAMonlynow12GiBhardpolicy/helperagree; knowninsufficientcommitWindows/Linuxstillrefuse. Artifact .a2a-reports/ZM-HOST-OVERHEAD-TOLERANCE-RECOVERY-20261129.junior.r2.json:9cellref/recoverypayload+allplanesarrayhashdtype shapeidentical,61uniqueobjectsSHAeachside positive11517467Bloanreleased/outstanding0; combinedresumerecovery55objectsSHAeachside,old3commitbytesassertedtest. WeakrefdeadatFIRSTfreshobs BOTHcases. NegativeR1capacitychangefreshgate, Linuxno-page,Windowsnopagefile,StoreFormatambiguity alltargetattempt1/no targetcommit/noCPUfallback/priorstorecountsretained. NoCUDA/nativeWindows/physicalpressureclaim;16MiBinjectedtempnot400MiBcapacityproof.
Nono finalclosure review2asyncaccepted run3fb92785-e5bc-4df4-a6c2-54a597f07a00 expected .nono.r2.md. No polling/reset; awaitcallback thenJunioradjudication. NoWindows/run/store/config/install/commit/push/publicationchanges. Thirditerationallowanceunused;twoCococorrectionssofar. Conservativefullbasebudgetaccountingandcommitlabelminorlimitationsdocumentednotnewrewrite.
