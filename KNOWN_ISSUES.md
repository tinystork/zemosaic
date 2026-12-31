# Known issues and qualification notes

This is a short, durable transparency record. Archiving the historical test
suite does **not** fix the product issues below. None of these may be relabelled
resolved, expected failure, or PASS without new evidence.

## Historical audit baseline

Exact old audit at commit `a32df80`:

- 5953 passed, 98 skipped, 144 failed, 20 setup errors.
- Triage: 103 UPDATE, 37 KEEP, 24 UNCERTAIN, 0 proven DELETE.

Those results describe the historical suite, not the compact current-product
core. The archive preserves the exact tests and expected values needed to
reproduce them manually.

## Priority product alerts

1. **Stop/SIGTERM and GUI acknowledgement after the first durable commit.**
   The GUI stop contract and worker acknowledgement remain a priority diagnostic.
   Archived references: `tests/test_zegrid_m6_qt_stop_resume.py`,
   `tests/test_zegrid_m6_stop.py`,
   `tests/test_zegrid_m6_unified_stop_capability.py`.
2. **Scientific `per_cell` raw SHA mismatch versus accepted R53A.**
   **SCI-08 (2026-12-20): explained, not a strict parity PASS.** On the
   archived two-frame TAN fixture (2×2, H=8), R53A `a8fe8df` and beta
   `e09c731` have identical input pixels, WCS, pre-feather patches, masks,
   coverage and global-mode output. M1 (`bde712a`) deliberately removes the
   arbitrary anchor level. In the connected component it subtracts the
   support-weighted mean of the solved offsets **per channel before blending**.
   Here the mean was −0.0003586751110148881 in each channel; the correction
   is positive. Reassembling the same patches with and without just this shift
   reproduced both FITS pixel hashes exactly (`38ca15ee…` vs `7c2626e5…`).
   The historical strict raw check still fails. Do not replace the oracle.
   For a recurrence check `cell_feather.zeropoint`, pairwise offset differences
   and the original pre-blend patches first. Do not fit an arbitrary constant
   to final images. This equal-support fixture does not qualify unequal support
   or disconnected graphs. See the [diagnostic record](docs/qualification/ZM-RELIABILITY-20261220.md).
   Archived reference: `tests/test_zegrid_r53b_halo_provenance.py`
   (`_R53A_PARITY` carries the exact expected raw/coverage SHA-256 values), with
   `tests/test_zegrid_r53_halo_engine.py` and `tests/test_zegrid_r53c_gui_halo.py`.
3. **CPU/GPU resume identity and 4-host overhead recovery remain uncertain.**
   The active core pins the frozen-identity and sparse-resume contracts, but the
   full cross-backend and multi-host recovery story is still unproven.
   Archived references: `tests/test_zegrid_active_resume_parity.py`,
   `tests/test_zegrid_host_overhead_tolerance.py`,
   `tests/test_zegrid_host_allocation_recovery_product.py` (the compact core
   retains `tests/core/test_core_durable_identity.py`).

These may be run as **manual diagnostics** rather than unreliable default release
gates, but their status stays transparent and unresolved.

## Photometric suite — pre-existing failures on beta (3f6cea2)

Recorded 2026-12-31 against `tests/core/test_core_zegrid_photometric_*.py`
(47 files). These failures are **pre-existing on beta** (present at `3f6cea2`
with and without the uncommitted M3d7 work) and are NOT introduced by J10
(the projection prefill activation). Do not relabel them resolved without new
evidence.

### Science — solver weight ranking on noisy dev seeds (9 + 2 adjacent)

After the historical weighting restoration (M3e, `e4d4596`), the D2/D2bis
solvers no longer satisfy the pre-registered dev-seed protocol gates on noisy
development seeds. Representative failure: `weight_rank_spearman = 0.336`
where the gate requires `>= 0.75` (seed 20261228). The frozen reserved seeds
(20270101..20270103) still pass. Affected:

- `test_d2_global_graph_noisy_dev_seeds_meet_preregistered_protocol_gates`
- `test_d2bis_hybrid_noisy_dev_seeds_meet_all_preregistered_protocol_gates`
- `test_d2bis_recentered_uncertainty_analytical_equal_unequal_reversal_and_lone_frame`
- `test_head_to_head_comparison_d2_global_graph_vs_d2bis_hybrid_two_pass_on_dev_seeds`
- `test_d2_lone_frame_and_strict_top_k_validation` (`CanonicalStackFailure: no frame remains`)
- `test_solvers_pool_path_matches_serial_plan_and_observations` (both strategies;
  `read_frame_calls 8 != 4`)
- `test_callers_use_shared_kernel_on_noisy_dev_without_plan_change` (both strategies)
- `test_real_spawn_both_strategies_off_on_parity` (`parent_reads` mismatch)
- `test_frames_and_factors_copied_before_spawn_and_parent_untouched`
  (`_WORKER_PROVIDER` left as `_ProjectionPairReader`; test-isolation leak)

### Environmental — `cpu_slots` reported as 8 on this host

Tests that assume 1–2 accessible CPU slots fail because this machine reports
`cpu_slots=8`. Not a product defect:

- `test_driver_workers_one_reports_serial_without_pool`
- `test_driver_second_probe_ram_refusal_no_spawn_no_submit`
- `test_driver_daemon_or_cpu_limit_refuses_without_pool` (daemon and cpu_limit)
- `test_driver_pair_pool_real_witness`

### Known counting failure (historical, documented)

- `test_provider_step_c_reads_are_exact_intersections` (both strategies; reads
  147/153 including the weighting pass).

An independent audit mission for the solver weight-ranking failures is tracked
separately.

## Rules

- Do not rebaseline golden hashes or scientific reference values to make a test
  green.
- Do not convert a known-bad test tolerance or skip into an expected failure or
  PASS.
- The compact-core acceptance is **scoped** to the behaviours listed in
  `TESTING.md`; it is not a global product no-regression claim.
- Exact historical test names and reference values are preserved in
  `archives/tests/zeMosaic-tests-556eccc-20261206.zip`; use
  `archives/tests/RESTORE.md` to retrieve them into a separate matching-baseline
  checkout.
