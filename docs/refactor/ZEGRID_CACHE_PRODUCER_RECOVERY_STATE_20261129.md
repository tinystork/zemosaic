# Cache producer host allocation recovery

Mission ZM-CACHE-PRODUCER-HOST-RECOVERY-20261129. Status ACCEPT (Junior acceptance after independent verification and Nono review-2).
Branch fix/cache-producer-host-recovery, base4b771637ed9a155dbfaa5624ea274bfaa4e19b8e. Source clean before this state doc. Tristan explicitly authorized local commit and beta publication after final acceptance (2026-11-29).

Root cause verified: updated Windows runtime matches published source SHA; actual allocation failed in CPU process preparing image cache, at Bayer normalization,7.91MiB float32(1920,1080). ParallelTaskError wraps known host allocation; consumer-only recovery does not handle it. Failure cellr0004c0018, outerproducerunit2/innerframeindex3. CPUcacheworkers14/GPUowner1/prefetch0. OScommit cause unknown; not VRAM or proof of overlap failure. Store93=85complete+8empty,116pending, untouched.

Junior baseline44PASS4.23s:35hostpolicy+7recoverypipeline+2existingproducer/consumererror cases. Full mandate /home/tristan/.openclaw/workspace/.a2a-reports/ZM-CACHE-PRODUCER-HOST-RECOVERY-20261129.mission.md.

Target: narrow producer-host-allocation provenance, pool cleanup/drain before fresh observation, fewer cacheworkers retry only failed pending cell, sameGPU/science, shared bounded quota, durable/array byte parity. No change to normalization/debayer/reprojection formulas, generic pmap fallback, OS swap or user runtime. Exact-source async callback then Junior verification/Nono review.

## Implementation as built (r0)

Narrow, typed producer provenance:

* `host_allocation_recovery.py`: `CachePreparationAllocationError` (pickle-safe
  typed wrapper, small facts only), `CachePreparationFailure` record,
  `classify_cache_preparation_failure()` (structural: exact wrapper or the ONE
  known `parallel.ParallelTaskError` transport; optional exact worker identity;
  no message parsing, no arbitrary `__cause__` walk), `plan_worker_reduction()`
  (strict halving to a 1-worker floor, shared `MAX_RETRIES`).
* `parallel.py`: `ParallelTaskError.worker` + `.transported` (the executor kind
  is captured in a NON-shadowed name; the collection `(kind, exc)` tuple used to
  shadow it) and `meta["pool_shutdown"]` proof that the failing pool was
  cancelled + joined before the error escaped. Generic pmap contract unchanged.
* `mode.py`: `_cell_cache_frame_worker` certifies the host failure at its OWN
  known call site; `_build_one_cell_cache` attaches the Cell identity, real
  worker count and real pool-shutdown proof; `_prepare_stack_cell` accepts an
  explicit per-attempt cache worker count; `_run_r55_active_gpu_units` classifies
  producer-origin cache failures with the outer unit index, inner frame index
  and stage kept as DISTINCT fields; the bounded wrapper retries the SAME pending
  Cell at its own tile with a STRICTLY smaller cache-worker mapping (really
  re-admitted: envelope/owner credit repriced), under the shared per-Cell quota
  of 2 across producer+consumer origins, with the base mapping restored for the
  remaining Cells.

Observed on this Linux host (real product path, fake GPU probe, SIMULATED host
observation, tiny real FITS corpus): 6 -> 3 workers (one failure), 6 -> 3 -> 1
(two failures), initial+2 retries then a typed terminal refusal (three
failures), commit payload hashes identical to an unpressured reference, prior
durable commits byte-identical on resume, a valid late consumer commit retained
without re-consumption, and a non-allocation cache failure never retried.

No Windows/node access, no installation, no publication, no commit.

## Steering follow-up (same r0, no reset)

CPU cache workers are RUNTIME knobs, never a frozen identity:

* a producer retry lowers the EFFECTIVE count for the failing Cell only (a
  `cache_worker_override` clamped to the admitted count; the admitted mapping,
  envelope, final plan hash and resume identity are NOT rewritten);
* after that Cell succeeds, one Cell boundary re-evaluates the SAME fresh host
  model (fresh checkpoint sample + `effective_hard_capacity_bytes` + the exact
  producer footprint) and may recover exactly ONE existing worker-ladder rung,
  never above the admitted ceiling and never inside the failed Cell;
* with ongoing pressure the boundary holds and the run continues at the lower
  count; every decision (from/to, reason, fresh facts, ceiling) is published;
* no worker cap document is persisted, so a resume starts from the frozen
  admission instead of freezing a transient reduction.

Honest diagnosis wording: the real 7.91 MiB allocation reached the OS and was
refused there. The existing 2 GiB tolerance is NOT a buffer/allocator
reservation, and the consumer-only explicit loan path never entered on a
producer failure. The underlying OS commit cause remains UNKNOWN; this work does
not claim that our budget refused it. The failure record keeps the requested
bytes/shape/dtype and a read-only observation slot with explicit unavailable
states.

## Windows commit-limit evidence (user-supplied, same r0)

Volsnap event 6 at 2026-11-29T13:42:46.5766867Z (VolumeShadowCopy4, C:,
NTSTATUS c000012d STATUS_COMMITMENT_LIMIT) ~42 s before the NumPy cache-worker
refusal. Strongly supports a COMMIT-capacity class of refusal, NOT physical RAM
exhaustion; it is not per-request metering proof. No pagefile size/leak/overlap
claim, no OS/filesystem action. The Ntfs event 55 ($I30 snapshot context) is out
of scope.

Product consequences implemented: the producer retry is held to observed commit
headroom whenever the platform exposes a commit gate (even with zero tolerance),
the failure record captures commit limit/committed/headroom read-only on Windows
(with explicit unavailable states) plus a `commit_limit_rationale` block (14-ish
children can carry private commit beyond RSS; fewer prepared frames; no
unconditional loan; no guaranteed success). Worker reduction stays non-permanent
with the bounded one-rung boundary recovery.

## REWORK-1 (same mission, first corrective iteration)

F1 (pricing): the retry whose checkpoint sample has no geometry used to price
the producer at 1 px. It now prices with the RETRIED Cell's own plan patch area
and the admitted channel contract (`_producer_pricing_facts`), i.e. the same
expression as the RUN `_producer_host_reserve`; a missing geometry is an
explicit refusal, never a 1-pixel fallback. The refusal/attempt records publish
`producer_owner_bytes`, `producer_patch_area_px` and `producer_channels`, and the
commit gate therefore refuses when the REAL price exceeds the observed headroom.

F2 (adaptivity): the boundary is evaluated ONCE PER CELL, before that Cell's
reserve/build starts (memoized per Cell), gated by "at least one newly committed
Cell since the last decision". The effective count is therefore bumped one
existing ladder rung at successive successful Cell boundaries up to the admitted
ceiling, held when the fresh model refuses, and re-evaluated by the next Cell (so
a later pressure release recovers again). The count is resolved before the build
starts, so it never mutates underneath an already-started producer, never grows
inside the failed Cell, and never above the ceiling. The same memoized value is
used by the ledger reserve and the real pool; the run block publishes
`cache_workers_effective_by_cell` when it differs from the admitted count.

F3 (fail-closed veto): `_build_one_cell_cache` refuses BEFORE any reuse, wipe or
rebuild of a directory whose earlier worker pool was not positively joined
(`CacheDirJoinUnverifiedError`), and the veto is permanent for the process (a
later pool succeeding does not prove the old child stopped writing). The run
treats it as a typed TERMINAL refusal (`cache_dir_join_unverified`), never a
retry and never a CPU fallback.

F4 (accepted): when the NEXT Cell's geometry is unknown the boundary prices the
admitted WORST patch (conservative: over-prices, never under-prices). Documented,
no code change.

## REWORK-2 (same mission, second corrective iteration)

R2: the STATIC ledger ceiling (`host_capacity`, staged/resume class) now prices
the producer term at the ADMITTED worker ceiling with each Cell's frozen patch
geometry (`_producer_host_reserve(None, px)` -> `workers`), instead of the
current/reduced effective count. Runtime per-Cell credits still price the
EFFECTIVE pool count. The ceiling is not raised above the admitted budget and no
tolerance/commit margin is changed. The run block publishes
`cache_worker_capacity` (override/admitted workers, host budget, producer price
at the ceiling) only while an override is active.

R1: `_cache_workers_for_cell(None/"")` no longer consults the boundary hook nor
memoizes an empty key, so static sizing cannot take an early conservative rung
or emit a phantom decision.

R4: the F1 test now anchors the retry geometry to the DURABLE COMMIT's
`patch_shape_hw` (independent artifact) and verifies the producer price from that
geometry; the staged resume witness adds the ledger-ceiling regression with a
discriminating check that the ceiling price differs from the reduced-count price.

R3/R5 remain accepted notes (graceful callback fallback; textual path key).

## Final acceptance — Junior, 2026-11-29

Mission ACCEPT after two corrective iterations. Nono review-2 ACCEPT closes
F1/F2/F3 and R1/R2/R4. R3/R5 and duplicated static telemetry pricing are accepted
nonblocking limitations. Earlier sections describe implementation history; this
section is the current acceptance state.

Independent Junior gates: r1 23 passed in 412.62 s (21 producer + 2 pipeline);
final r2 targeted 7 passed in 246.97 s. The earlier combined r0 gate was
interrupted at the 600 s transport ceiling: 67 successful outcomes then the
remaining 5 passed separately; it is not claimed as a clean combined run.
Coco's existing 51-test gate log was inspected (51 passed in 412.76 s).

Final artifact checks: all object SHA256 and retained payload/plane hash, dtype
and shape parity match the unpressured reference. Three adaptive cases each
cover 16 cells / 101 objects per side; three other success cases cover 9 cells /
55 objects per side; the intermediate-commit-headroom refusal preserves the two
prior cells / 7 objects. Retry geometry is independently anchored in commit
patch dimensions. Runtime workers recover 3 -> 4 -> 5 -> 6 when fresh capacity
permits, hold under sustained pressure and recover after later pressure release.

The static ledger producer ceiling is priced for admitted workers, without
raising the admitted budget; actual runtime credits match effective workers.
Known commit limits remain hard gates. No unconditional 2 GiB loan or allocation
success guarantee is made. Same-cell science, identity, store reuse and shared
per-cell retry quota remain unchanged.

Publication to beta is explicitly authorized. No Windows installation, run
restart, pagefile/configuration change, native CUDA qualification or physical
memory-pressure validation is included. Performance improvement is not claimed
from simulated-host/fake-GPU witnesses.
