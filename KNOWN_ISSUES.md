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
   Some per-cell raw planes have not been shown to match the accepted R53A
   reference values. Archived reference: `tests/test_zegrid_r53b_halo_provenance.py`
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
