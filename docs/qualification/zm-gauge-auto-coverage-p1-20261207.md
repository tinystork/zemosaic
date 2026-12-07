# ZM-GAUGE-AUTO-COVERAGE-P1 — implementation state (rework-2, 2026-12-07)

Status: **implemented, uncommitted, qualification HOLD**. Scope is the
`cell_gauge_mode=auto` scientific decision only. No M45 run, no V3 contract,
pricing, reservation, scheduler, worker-count, dependency or GPU change.

Branch: `fix/gauge-auto-coverage-p1-20261207`
Baseline HEAD: `e0a927eae5049a777abfc07ab7756afe16328a78`

## What changed

`photometric.select_auto_gauge_mode` is a RUN-LEVEL scientific decision over the
GLOBAL gauge's exclusion metadata. It does not read cells, patch membership,
halo, workers or RAM. The old third argument is retained for signature
compatibility and is explicitly ignored.

`zemosaic_zegrid_mode` resolves and freezes this verdict ONCE after the global
gauge and BEFORE execution admission, then replaces `science_config` so every
worker/assembly/manifest sees the same resolved token. Forced `global` /
`per_cell` still bypass the selector; their exclusion risk is reported without
changing the chosen mode.

## Canonical exclusion policy (`run_level_exclusion_policy_v1`)

| Category | Canonical stage/reason | Verdict |
|---|---|---|
| potentially usable | normalization `insufficient_common`; every reference-dependent normalizer failure: `degenerate_ols`, `nonfinite_fit`, `slope_out_of_range`, `sky_mean_failed`, `nonfinite_normalized_output` | `per_cell` (no innocuity certificate in P1) |
| known invalid data | normalization `zero_valid_support` only (clear canonical empty) | `global` (not resurrected) |
| quality failure | weighting only: `insufficient_quality_samples`, `noise_sigma_failed`, `fwhm_insufficient_sources`, `fwhm_measurement_failed`, `raw_weight_failed` | `global` (stage-specific quality rejection) |
| unknown | unrecognised/empty reason or stage | `per_cell` (explicit conservative; never silent global) |
| inconsistent | canonical token at the WRONG stage, out-of-range/duplicate exclusion, active/exclusion contradiction, missing exclusion for an inactive frame | `per_cell` (explicit conservative) |

No exclusions -> `global`. A mix containing any potentially-usable or unknown
metadata -> `per_cell`, with every category/stage/reason count kept. A
reference-dependent normalizer failure NEVER grants `global` without a
certificate. `per_cell` is a conservative mitigation, not a coverage guarantee.

**Decision-basis labelling:** `decision_basis` is
`insufficient_common_coverage_not_certified` only when every potentially-usable
exclusion is actually `insufficient_common`. A pure reference-dependent
normalizer failure (e.g. `degenerate_ols`) uses
`reference_dependent_normalization_not_certified`; a mixed set uses that generic
token as primary and keeps `insufficient_common_coverage_not_certified` in
`reasons`. Verdict, counts and unknown/inconsistent conservatism are unchanged.

Structural violations are counted once: `structural_violation_count` covers
invalid/duplicate records and active-flag/reference contradictions; it is added
to the record-level `inconsistent_metadata` count without double counting.

## Audit trail

- AUTO: manifest `photometric_gauge.auto_selection` carries `requested`,
  `resolved`, `policy`, `decision_basis`, `reasons`, `exclusion_count`,
  `classification`, `stage_counts`, `reason_counts`, `frames_evaluated`,
  `innocuity_certificate="not_available_p1"`, `cell_membership_used=false`.
- Forced modes: `auto_selection={"enabled": false}` (never fake auto
  provenance) and `photometric_gauge.exclusion_policy` carries the same facts
  plus `policy_verdict` and `execution_mode`. A forced global with
  potentially-usable/unknown exclusions logs an explicit conditional-coverage
  warning and claims no certificate.
- Per-cell worker records carry the frozen `cell_gauge_mode`.

## Evidence (bounded)

- M45 projection replay: old selector `11x9 -> per_cell (18 triggers)` /
  `5x4 -> global (0)`; new selector `per_cell` for BOTH with basis
  `insufficient_common_coverage_not_certified` and 565 exclusions.
  The original/reversed/shuffled/repacked/empty membership variants are only
  consistency observations, NOT additional scientific proof. The substantive
  independence evidence is structural: `cell_membership` is `del`-ed/unread and
  a raising-iterator control still returns the same verdict.
- P0 counterexamples: new verdict is partition-independent; partial-core case
  becomes `per_cell`; zero-support-empty-bbox case stays `global`.
- Confirmed 32x64 RGB canonical regression: real `linear_fit` with A as global
  reference excludes B as `degenerate_ols`; B has 2048 valid pixels / 1024
  unique and is valid as a local reference. The classifier now yields
  `potentially_usable -> per_cell`, not `quality_failure -> global`.
- All known reason/stage pairs are table-tested; every wrong-stage canonical
  token is `inconsistent -> per_cell`.
- Reproducible product witness `.a2a-reports/.../product_witness.py`: 6 TAN FITS,
  ordinary `run_zegrid_mode`, 2 real worker cells, both `per_cell`, real log +
  manifest agree.
- Forced `global` risk diagnostic + manifest fields verified without changing
  the chosen mode; forced `per_cell` keeps normal mode with no coverage claim.
- A 12-frame routine run under fresh low RAM froze `per_cell` and refused
  through the existing `R55_REFUSE_HOST_RAM` path; no fallback to `global`, no
  price/worker/scheduler relaxation.

## Resume/import after the policy change

AUTO identity includes the resolved `mode`. A pre-P1 auto run that resolved
`global` can now resolve `per_cell`; resuming it or importing its old gauge is
therefore refused with an intentional gauge-identity / `expected_mode` mismatch.
This is fail-closed and correct. Start a fresh output for the new policy; do not
bypass or edit the identity to force reuse. No resume/import behavior was
changed in this rework.

## Follow-up, explicitly OUT OF P1 SCOPE

Pre-existing (not introduced by P1): a cell whose frames all carry well-formed
quality exclusions (e.g. weighting `noise_sigma_failed`) can still raise the
existing `cell gauge has no active frame` in `global` mode; `per_cell` similarly
raises for that cell. The AUTO decision does not create the condition, but
product-level `status="empty"`-or-explicit-refusal admission for a cell with no
admissible frame is still missing. Recorded for the follow-up mission; do not fix
it inside P1.

## Limits

No coverage restoration is claimed. `per_cell` can change the local reference
and still exclude disjoint frames. `U_admissible ⊆ U_global` remains
uncertified. Actual M45 coverage must be verified later under separate
authorization. Scientific global V3 qualification remains **HOLD**.
