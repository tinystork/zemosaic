# Fresh dense GPU overlap — 2026-12-04

## Runtime behavior

- Dense GPU runs may use the staged metadata credit on a fresh computed gauge,
  as well as a verified restored/imported gauge. Restoration is never fabricated.
- The optional in-flight count guard is enabled only for this staged dense path.
  It covers producing, queued and consuming cells before any allocation or pool
  work: prefetch 0 is serial; prefetch 1 permits at most one cell ahead.
- Host and disk admission, cancellation, ownership cleanup and safety margins
  remain enforced. The mechanism does not force overlap when a budget refuses it.
- Fresh GPU plans, both dense and bounded, include the persistent global-gauge
  payload estimate in their stack reservation. The bound uses global frame count
  and known frame IDs. It is an RGB nominal payload estimate, not a strict upper
  bound on CPython object headers, Unicode storage or process RSS. A tight fresh
  bounded GPU admission can therefore become slightly more conservative; its
  storage/provider and queue behavior do not change. CPU contexts and the
  existing restored-gauge convention are unchanged.
- The frozen shadow V1 model and fingerprint are unchanged. Observer comparisons
  need not equal a revised production reservation; they are not admission proof.

## Diagnostics and resume

The GUI recognizes its own `deep-telemetry` directory during output preflight,
including interrupted attempts without summaries. Existing measurements stay in
place; a new attempt gets its own directory. Unrelated foreign siblings and
publication/run-identity mismatches still refuse resume.

Deep telemetry remains enabled by GUI DEBUG **or** the explicit
`ZEMOSAIC_DEEP_TELEMETRY=1` override. Limits alone never enable recording.
Defaults are 256 MiB and 250,000 events per recorder. Expert overrides:

```text
ZEMOSAIC_DEEP_TELEMETRY_MAX_BYTES
ZEMOSAIC_DEEP_TELEMETRY_MAX_EVENTS
```

Positive integers are used verbatim; empty, malformed, zero or negative values
fall back to defaults. Explicit constructor limits take precedence. Summaries
report effective limits and truncation. These are not whole-run/tree limits:
distinct emitting processes and attempts can create additional files. Diagnostic
writes can consume the scratch volume if shared with output; no measured Windows
disk-pressure claim is made. The observed 15.1 GB figure was available host RAM,
not free disk space. Raising limits cannot recover previously omitted events.

## Validation boundaries

The tiny real orchestration witness uses a qualified fake GPU seam (CPU math),
proves positive producer/consumer interval intersection at prefetch 1, zero
intersection at prefetch 0, and byte-identical science/coverage FITS. Count,
cancellation, stop-admission, consumer-refusal and release balance are covered.
This is not native CUDA or Windows-scale throughput qualification, and no
performance gain is promised.

The arithmetic Windows witness uses 527 frames, canvas 2602 x 4182, 20 cells and
the actual heterogeneous patch shapes. It admits one-ahead at the larger observed
resumed-run budget; at the tighter fresh-run budget it honestly retains prefetch
0 with the modeled worker costs and unchanged margins. Its disk-free input and
short frame IDs are synthetic; it is not a replay of native Windows execution.

Nineteen existing failures were independently reproduced at the published base:
13 legacy RAM-factor expectations, two R56 fixture/tile expectations, and four
resume/shrink cases. The latter have distinct causes: GPU/CPU durable identity,
`int(None)`, an unreached worker observer, and an unpicklable local observer.
They are not attributed collectively to backend identity and are not fixed here.

## Review disposition

Independent review found no blocking mechanism defect. The nominal-payload and
bounded-GPU scope descriptions are explicit, and the disk-peak assertion is
restored to the exact admitted requirement. The optional semaphore's existing
idempotent ownership paths and balance tests prevent duplicate releases; changing
its primitive for hypothetical future misuse is deferred. The gauge field on
`PlanContext` is live: the active GPU context is built by replacing that same
dataclass and both GPU enumeration and its stack envelope consume the field.

Publication does not update an already-running process or the Windows install.
