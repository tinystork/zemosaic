# Consolidation — accepted P2/A3 evidence, quantified (phase consolidation-rework-1)

Mission `ZM-ZEGRID-INSTRUMENTED-BETA-20261203`, phase consolidation-rework-1. Coco.

This revision corrects six material factual groups identified by Junior's
independent read of the code and receipts (`.a2a-reports/ZM-ZEGRID-INSTRUMENTED-BETA-20261203.junior.consolidation.r0.verification.json`).
No new experiment, no new fit, no product change, no invented coefficients.

Scope labels:
* **measurement** — value read from a real sample (RSS HWM / elapsed / SHA).
* **estimate** — analytical/model term (fitted OLS coefficient, pricing formula).
* **reservation** — a gate compared against available RAM/VRAM; NOT a measured
  need and NOT a claim about physical residency.

Model completeness is NOT a beta-publication gate.

---

## 1. Seven-plane parity (measured)

Seven typed CORE planes are byte-identical across the FULL 12-trial P2 matrix and
across the independent native replay.

| artifact / field | value | domain | scope |
|---|---|---|---|
| `review-ngc7023-P2-3-20261201/MESURES_12_ESSAIS.csv` → `sha256_7_plans` | `8238a428…57b4` identical for all 12 trials | 7 typed CORE planes (science_core, valid_mask_core, support_w1_core, support_w2_core, estimator_weight_sum_core, surviving_sample_count_core, n_eff_support_core) | measurement |
| `RAPPORT_REVIEW.md` §3 | **84/84 comparisons MATCH, `byte_identical=true`**, zero differing elements | 12 receipts × 7 typed planes | measurement (Junior re-validated receipts, did NOT re-array from raws) |
| `p3-a3-native-once-20261203-RESULTATS.verification.json` → `seven_typed_comparisons_consistent` | `true` | native replay vs durable store | measurement |
| `p3-a3-native-once-20261203-RESULTATS.md` | "sept plans CORE byte-identiques … zéro élément différent" | r0006c0003 / N527 / GPU / arm A / tile 48 | measurement |

The OLD three receipts (`zegrid-p2-3.../REFERENCE_EVIDENCE.json` A/B/C, elapsed
308.763 / 304.662 / 216.114 s) are separately valid, but **all three were
PROFILED** (`receipt.profiler.snapshot.enabled == true`, verified by Junior:
`original_ABC_verified.*.profiled == true`). They are profiled exploratory
evidence, NOT unlabelled benchmark evidence, and their timings are not comparable
to the unprofiled 12-trial matrix. Do not claim real-corpus CPU/GPU equivalence
from the all-GPU ABC runs; the genuine tiny CPU/stored/GPU fixture has its own
separate scope (P2-3 harness qualification, `junior.fixture-r1.json`).

---

## 2. Tile-size influence and bounded memory (measured — 12-trial matrix)

UNPROFILED real campaign, cell `r0006c0003` (N=527, CORE 523×326 RGB, patch+halo
587×390, GPU MX150 2 GiB), n=3 per arm, fresh process per trial, fixed order
A C D B / D B A C / B A C D. Sources:
`review-ngc7023-P2-3-20261201/{RAPPORT_REVIEW.md,MESURES_12_ESSAIS.csv,preuves/junior.real-results.json}`.
All 12 receipts COMPLETE, 7/7 parity each.

| arm | path | tile | median calc s | min–max calc s | median RSS HWM B |
|---|---|---|---|---|---|
| A | dense + dense rejection | 48 | 316.338 | 314.630–319.826 | 1,431,068,672 |
| B | bounded + counting sink | 48 | 313.362 | 313.125–315.368 | 1,069,613,056 |
| C | bounded + counting sink | 88 | 224.993 | 221.278–227.712 | 1,738,805,248 |
| D | dense + dense rejection | 88 | 225.813 | 225.579–228.588 | 2,099,695,616 |

(`executor_s` = unprofiled compute call; `launcher_s` = whole child incl. start +
verify + finalize; RSS HWM = process high-water incl. baseline + conditioning,
NOT a phase peak.)

Observed effects (measured, no significance test):
* Tile size, clear in both paths: dense A48→D88 **−28.62 %**, bounded B48→C88
  **−28.20 %** of median calc; 48/88 ranges do not overlap in this series.
* Bounded memory, at equal tile: A48→B48 RSS **−361.46 MB (−25.26 %)**, D88→C88
  **−360.89 MB (−17.19 %)**.
* Bounded speed is **indeterminate**: A48→B48 −0.94 %, D88→C88 −0.36 %, ranges
  overlap.
* Trade-off: C88 uses MORE RSS than B48 (+62.56 %) and A48 (+21.50 %).

Labels/limits that must travel with these numbers (RAPPORT_REVIEW §4):
* one cell, one GPU, n=3 — no claim for other depths/GPUs/Windows/full mosaic.
* experimental 90 % VRAM policy vs historical 70 % — not attributable to the
  production scheduler, no automatic policy change.
* cache residency uncontrolled: first A read ~1.473 GB from storage during
  execution, others ~1.2–1.4 MB; the series is not fully warm, but the two later
  A trials (314.63 / 316.34 s) still sit well above the 88 px trials.
* composite intervention: provider AND counting sink change together; the data
  do not isolate provider alone.
* swap: process VmSwap sampled = 0 in all 12; one C has 35 system swap-out pages
  (~143 KB, global counter); ~516 MB system swap pre-existing.

---

## 3. Bounded-provider / counting-sink (wired in product; savings measured + pricing)

**Wiring (corrected):** the counting sink IS wired in the current product:
* `zemosaic_zegrid_mode.py` `_run_cell_stream` (~4146): bounded profile builds a
  FRESH `zrej.BoundedCountingRejectionSink((n_frames, H, W, C))` per cell and
  passes `rejection_sink=sink`; sink metrics (`true_count`, `written_cells`,
  `writes`, `flush_count`, `max_write_bytes`, `max_block_bytes`) are stored in
  `storage_info`.
* `_run_cell_external` (~4523): always builds the sink for the external streaming
  path.
* The `rejection_sink.py` module docstring "not wired into any product dispatch
  path" is **STALE** and must not be read as fact.

**Measured savings (RSS, §2):** bounded path saves ~361 MB at equal tile
(A→B −25.26 %, D→C −17.19 %); no distinct speed gain demonstrated.

**Pricing formulas (estimates, NOT observed RSS):**
* dense aligned-input charge `N·H·W·(4C+1)` = 527·587·390·13 = **1,568,399,430 B**
  (50.1 % of the dense bound 3,129,990,144 B); bounded removes the N-dependence
  (`2·H·W·13`) — F6 (`05_FINDINGS_AND_UNKNOWNS.md`).
* dense rejection bool plane `(N,H,W,C)` = 527·587·390·3 = **361,938,330 elements**
  ≈345.2 MiB if materialised; the counting sink bounds each `np.count_nonzero`
  view to `SINK_BLOCK_BYTES = 2 MiB`. Observed rejection 4,458,981 / 361,938,330
  = **1.232 %** (RESULTATS.md). Note: the sink does NOT materialise the dense
  mask; do NOT claim parity of an absent mask.
* These formulas are **pricing terms**, distinguished from the observed RSS
  deltas above; numeric closeness of formulas to measurements is not causal proof.

---

## 4. GPU consumer reproducibility (measured + reservation)

Native replay `p3-a3-native-once-20261203-LjMyxy/execution-receipt.json` exit 0,
COMPLETE: rejection+combine GPU, normalization/weighting/support CPU; device
admission `device_peak_bytes` 665,330,560 B is a **workspace reservation projection**, NOT a measured VRAM peak. The separate device budget is
1,849,923,993 B (90 % of 2,055,471,104 B free VRAM); process VmHWM
1,426,866,176 B; RSS before/after 533,622,784 / 1,054,351,360 B; PSS before/after
522,320,896 / 1,043,000,320 B (samples, not peaks); profiled stack 304.524 s
(includes observer overhead).

**Important (corrected):** this native replay was driven by the DIAGNOSTIC
driver and **bypassed the product's own in-run sampling hooks** — the absence of
a measured VRAM peak in that receipt is NOT evidence the product lacks one. The
product already starts these:
* `_run_cell_external` (~4648) starts `zmem.PeakMemorySampler()`, passes
  `memory_probe=_mem_tracker.mark`, and stops it in a `finally`, recording the
  owned/file-backed component peaks.
* `run_zegrid_mode` (~23306) starts `zvh.start_vram_high_water_sampler(...)` when
  a telemetry consumer exists AND the effective backend is GPU, and records it
  (~31072) into `per_cell_diagnostics["vram_high_water"]` / the manifest.

So the product hooks exist; the remaining gap is product-correlated EXPORT of
these in-run observations, not a missing sampler (see OBSERVATION_GAPS).

---

## 5. Allocation model — empirical OLS fit (estimate), NOT deterministic

Rename: the frozen `FITTED_MEMORY_MODEL` (`auto_layout.py`) is an **empirical
legacy OLS fit**, not a deterministic allocation model.

| constant | value | scope |
|---|---|---|
| `FITTED_BASELINE_KIB` | 355,080.24 KiB (≈346.8 MiB) | estimate (intercept) |
| `FITTED_AREA_COEFF_KIB_PER_PX` | 1.03977 KiB/px | estimate |
| `FITTED_FRAME_COEFF_KIB_PER_N_PX` | 0.13679 KiB/(N·px) | estimate |
| `FITTED_R2` | 0.979945 | estimate |
| `FITTED_RESIDUAL_STD_KIB` | 107,001.56 KiB | estimate |
| `FITTED_MAX_ABS_RESID_FRAC` | 0.246071 | estimate |
| `DEFAULT_SAFETY_MARGIN_FRAC` | 0.15 | estimate |

Fit form: `peak_rss_kib ≈ baseline + area_coeff·patch_area + frame_coeff·N·patch_area`
(OLS on 186 cells: R3 M106 + R4 tight). These coefficients are peak-RSS MODEL
terms, not physical array sizes.

### Actual partial model (concise)

**Known shape/dtype terms (deterministic array footprints).** CORE is RGB
`(523,326,3)`; patch (with halo) is `(587,390)`. Per Junior's verified receipts
(`core_actual_arrays`):

| plane | shape | dtype | footprint |
|---|---|---|---|
| science_core | (523,326,3) | float32 | 2,045,976 B |
| valid_mask_core | (523,326,3) | bool | 511,494 B |
| estimator_weight_sum_core | (523,326,3) | float64 | 4,091,952 B |
| surviving_sample_count_core | (523,326,3) | int64 | 4,091,952 B |
| n_eff_support_core / support_w1_core / support_w2_core | (523,326) scalar 2D | float64 (rechecked by Junior from replay typed fields) | 1,363,984 B each |
| patch RGB (dense materialisation) | (587,390,3) | float32 | 2,747,160 B |
| dense rejection mask | (527,587,390,3) | bool | 361,938,330 B |

(Generic scalar-plane examples must be labelled scalar, not science/mask.)

**Source-traceable existing workspace estimates (pricing, not RSS):**
streaming input `N·H·W·(4C+1)`; tile workspace `O(N·tile_area)` float64; per-tile
allowance 2,560 KiB (streaming.py:268); GPU device constants 96 B/(px·ch·frame)
and 4 MiB/tile (gpu.py:78-87); process baseline `PROCESS_BASELINE_BYTES`/`340 MiB`
(ram_contract.py:116, streaming.py:149). GPU pool release per tile/cell is
verified (canonical_streaming.py:139,1676-1683,1727-1730).

**Explicit unknown terms (no guessed coefficient, no double count):**
process/import baseline retention (the 340 MiB is a rounded import baseline);
necessary file-backed residency fraction of the dense cache (U2); per-worker-child
private commit / IPC (U3); producer↔consumer simultaneous overlap (U1/U6/U7);
true device kernel peak vs the 96 B/(px·ch·frame) reservation (U5). The
file-backed input term and the rejection-mask term are separate; file-backed
pages may be evictable (not anonymous), and overlap terms are never added as
simultaneous maxima.

Conservative fallbacks remain unchanged: `OBSERVED_ENVELOPE_MARGIN=0.15`,
`OBSERVED_N_EXTRAPOLATION_FACTOR=1.5`, `OBSERVED_ENVELOPE_MAX_FACTOR=3.0`,
`DEFAULT_SAFETY_MARGIN_FRAC=0.15`.

---

## 6. Reservation / history-floor behavior (reservation)

Accepted NGC7023 r0006c0003 per-cell-ON reservation (A1 acceptance + diagnostic
preflight `preflight.json`), bytes:

| term | value |
|---|---|
| `model_peak_bytes` | 3,129,990,144 |
| `baseline_bytes` | 356,515,840 |
| `added_floor_bytes` | 4,245,429,205 (history floor dominates) |
| `reservation_bytes` (aggregate) | 4,601,945,045 |
| `margined_requirement_bytes` (×1.15) | 5,292,236,802 |
| `minimum_available_bytes` (raw gate) | 5,880,263,114 |

Behavior (P3-A1 `05_FINDINGS_AND_UNKNOWNS.md`):
* History raises, never lowers (F11): fresh arm-A 3,599,488,666 → 5,292,236,802
  with the 64-commit store = **+47 %**; arm-D 4,290,452,532 → +23 %.
* Floor dominates the model (F5): every arm model (1.21–3.73 GB) < 4.60 GB floor,
  so all four arms reserve exactly 4,601,945,045 B (12/12 receipts). Lower
  measured RSS does NOT license a lower reservation.
* 64-commit store has no decomposed `memory_peak` (F3): floor = `peak_rss_kib`
  VmHWM of r0000c0000 (2,250,752 KiB) extrapolated with area, N and a 15 % historical-envelope factor. Baseline is subtracted only to form `added_floor = reservation - baseline`, then added back once in the aggregate; a separate 15 % aggregate margin follows (A1 `04_NGC7023_REPRODUCTION.md` §§3–4). Receipt summary
  label `commit_manifest_owned_peak_kib` is a label over-claim (A-1).
* Reference row = max peak not max N (F4): ref N=448 < target N=527 → ×1.5 step
  fires; `target/cap = n_factor/max_envelope_factor` (1.5 < 3.0) so cap never binds.
* Default GPU plan does NOT use this floor (F2): default GPU envelope
  3,129,990,144 B; `reservation_bytes` applies only to per-cell-ON (opt-in) and
  CPU `cell_reservations`. 5.292 GB attributable to per-cell ON only.
* Diagnostic driver policy is STRICTER than the product (F16): "fixed candidate;
  REFUSED on any plan/admit/launch miss" vs product's 2 replans + bounded growth.

---

## 7. Still-unknown empirical parameters (NO guessed coefficients)

From P3-A1 Part D, with U8 corrected:

* U1 simultaneous host peak by phase (real producer+consumer overlap) — unmeasured.
* U2 necessary residency of the dense file-backed cache (per-mapping `smaps` Rss/Pss or `mincore`; process `RssFile` alone does not identify a cache).
* U3 per-child cache-worker private commit/RSS (2 vs 6 workers).
* U4 **Windows** private commit / commit limit / working set / pagefile — **cannot
  be resolved on TINYDEBIAN**; Linux numbers cannot authorise a Windows coefficient.
* U5 true device (VRAM) peak per tile (NVML 0.1 s + CuPy pool stats).
* U6 assembly vs last-stack overlap timeline.
* U7 intra-cell prefetch slot residency.
* U8 scientific N-scaling of model and floor is **UNMEASURED** — the previous
  "no qualified filtered read-only provider" wording is obsolete: the G0 gate
  (tiny CPU/GPU dense/bounded) was already scoped-ACCEPT (`G0_JUNIOR_ACCEPTANCE.json`),
  but a real N-spread subset oracle/coverage is still not calibrated. The new
  native campaign deliberately does NOT revive the diagnostic provider gate.
* U9 history-floor generalisation (held-out runs/corpora).

---

## Sources (read-only)

* `/home/tristan/zegrid-experiments/review-ngc7023-P2-3-20261201/{RAPPORT_REVIEW.md,MESURES_12_ESSAIS.csv,preuves/junior.real-results.json,resultats_bruts/AGGREGATE.json,resultats_bruts/trials/*/receipt.json}`
* `/home/tristan/.openclaw/workspace/worktrees/zemosaic-p2-1b-cache-bridge/docs/qualification/zegrid-p2-3-performance-confirmation-20261201/{JUNIOR_ACCEPTANCE.md,REFERENCE_EVIDENCE.json}`
* same tree `.../zegrid-p3-a1-effective-memory-contract-20261201/{JUNIOR_ACCEPTANCE.md,05_FINDINGS_AND_UNKNOWNS.md}`
* `/home/tristan/zegrid-experiments/p3-a3-native-once-20261203-RESULTATS.md` + `.verification.json` + `p3-a3-native-once-20261203-LjMyxy/{preflight.json,execution-receipt.json}`
* product source @ HEAD bb9a764: `src/zemosaic/zemosaic_zegrid_mode.py` (`_run_cell_stream` ~4146, `_run_cell_external` ~4523/~4648, `run_zegrid_mode` ~23306/~31072), `src/zemosaic/core/zegrid/{auto_layout.py,file_provider.py,rejection_sink.py,parallel.py,ram_contract.py,resource_envelope.py,memory_peak.py,vram_high_water.py,streaming.py,gpu.py}`
