# Native deep observation — operator enable/collect (instrumented beta)

Mission `ZM-ZEGRID-INSTRUMENTED-BETA-20261203`, phase native-instrumentation-rework-1.

Deep native observation is a **passive, default-OFF** diagnostic channel on the
installed product entry (`run_zegrid_mode`). The observer never decides: it only
copies already-computed scalar facts and bounded process-tree samples into a
sanitized, transferable folder. It does not change science, admission,
provider/sink selection, coefficients, margins, floors, or scheduler decisions.

## Enable

```
ZEMOSAIC_DEEP_TELEMETRY=1
```

Truthy values: `1`, `true`, `yes`, `on` (case-insensitive). Any other value /
unset = OFF.

* **OFF (default):** allocates no folder, no thread, no periodic work; the
  existing resource-telemetry CSV and legacy callbacks are untouched.
* **ON:** one bounded folder per run pass, under the pass output directory.

## Location and contents

```
<output_dir>/deep-telemetry/
  attempt-<attempt_id>/events.jsonl      # parent-process events (append-only, bounded)
  attempt-<attempt_id>/summary.json      # parent counters + truncation reason
  attempt-<attempt_id>/events-<pid>.jsonl # one file per forked worker process
```

* Every event carries `seq` (monotonic within its own file), `ts_unix` (wall),
  `ts_mono` (monotonic), `event`, `attempt_id`, `run_id` (+ `run_id_reason`
  until the native run id is bound), and a sanitized `data` object.
* Forked worker processes (cache/stack pool) write to their own `events-<pid>.jsonl`
  so they never append to or corrupt the parent's file; the parent `summary.json`
  enumerates `child_event_files`.

Emitted event families (explicit allowlist; unknown fields dropped + counted):

* `run_start` / `run_identity` — attempt id, pass label, scheduler mode, halo,
  native run id (bound once known).
* `phase` — phase name/index, tiles done/total.
* `plan_admission` — FINAL admitted plan AFTER effective backend adoption:
  requested vs executed backend, observed available RAM, per-cell budget, cell
  count, reservation total, mode / in-flight / cache-workers, GPU tile / VRAM
  budget when known.
* `producer_start` / `producer_end` / `producer_sample` — real cache-build window
  per cell (cell_id, N, patch hw, worker cap, recovery attempt, storage profile,
  cache-build seconds; live process-tree sweep during the pool window).
* `consumer_start` / `consumer_end` — real stack window per cell (cell_id, backend,
  mode, tile, storage profile, stack seconds).
* `decision` — significant refusal/failure facts (kind, status, cell_id, tile,
  retry attempt) copied from already-computed structured objects.

## Limits (bounded, independent of run length)

* max 5000 events and 4 MiB of JSONL per attempt folder; on overflow the recorder
  marks `summary.truncated=true` with `max_events` / `max_bytes` and stops
  appending (never a science failure).
* process-tree sweeps are capped at 128 rows with `processes_capped=true` +
  `processes_cap_reason` (never a silent truncation); a summed RSS is labelled
  `sum_of_process_rss_double_counts_shared_pages`; unreadable counters are
  `null` + reason (never a synthetic 0); partial sums are marked `rss_partial`.
* explicit per-event-family allowlist; strings ≤ 256 chars (path-like values
  redacted to `<path-redacted>`); non-finite floats dropped; no science arrays,
  no FITS/header dumps, no commandlines/env, no usernames/home paths/credentials.

## Coverage / limitations (honest)

| Observation | Covered | Limitation |
|---|---|---|
| run/attempt/cell correlation | yes | `run_id` is bound once the native run exists (pid-fallback is honest); refusal before native-run creation has `run_id_reason` |
| producer/consumer windows | yes (start/end/sample per cell) | producer/consumer events from forked workers land in pid-suffixed files; collected per attempt folder |
| FINAL plan/admission facts | yes | per-attempt refusal/recovery/tile-transition events are copied at the existing failure-capture boundary, not an exhaustive decision ledger |
| live in-flight sampling cadence | yes | bounded wait-time cadence during the pool window; short-lived workers may be missed (explicit partial) |
| Windows private-commit / commit-limit / working-set | not covered | requires a real Windows/MSI capture (U4); Linux `RssFile` is process mapped-residency, not per-cache |

Missing empirical coefficients and Windows/MSI hardware data do NOT block a safe
instrumented beta; they are recorded as explicit remaining metrics, never
disguised as calibration unknowns.
