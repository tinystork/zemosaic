# Testing

The default test gate is the **compact current-product core** in `tests/core/`.
It is roughly 100 checks and runs in minutes, not hours:

```bash
python -m pytest -q          # uses pyproject testpaths = ["tests/core"]
```

`pytest` does **not** collect the historical suite. It lives in a verified
archive under `archives/tests/` and is never extracted, read, imported, or
collected by pytest, CI, startup, or packaging.

## What the core covers

- Real CPU product end-to-end: manifest -> canvas -> layout -> cache -> streaming
  stack -> assembly -> valid FITS science/coverage + manifest.
- Science reference/invariance: analytic weighted-mean reference, constant-field
  invariance, and bit-exact streaming-vs-engine reducer parity.
- Durable store identity/integrity/reuse and sparse partial resume.
- Per-cell memory reservation and the 90 % planning/admission policy, including
  fail-closed/refusal behaviour over budget.
- Normal Qt GUI -> worker launch, GUI `Debug` activating passive V1/V2 shadow
  observations, and a following `INFO` run in the same process staying inert.
- Frozen V1/V2 model identity and passivity (V2 never manufactures ACCEPT and
  never changes V0's recorded decision).

## CI

`.github/workflows/test-tiers.yml` runs the compact core explicitly
(`python -m pytest tests/core -q`) on pull requests to `beta` and nightly, with
`QT_QPA_PLATFORM=offscreen` and the existing headless Qt system libraries. It
does not use `continue-on-error` or suppress failures. The lightweight
`no-tk-on-official-path.yml` import guard is preserved.

## Historical suite archive (manual only)

- Tests archive: `archives/tests/zeMosaic-tests-556eccc-20261206.zip`
- Manifest: `archives/tests/zeMosaic-tests-556eccc-20261206.manifest.json`
- Checksums: `archives/tests/zeMosaic-tests-556eccc-20261206.sha256`
- Restoration instructions: `archives/tests/RESTORE.md`

The tests archive is a byte-for-byte snapshot of all 298 tracked test files at
baseline `556eccc0033b0e03f238072f178dce311a72fccc`, including fixtures,
helpers, conftest and scientific expected values. The original
`TESTING.md`/`pyproject.toml`/workflow references are preserved separately in
`reference-snapshots-556eccc-20261206.zip`. Neither archive is part of the
default test path.

To retrieve a specific historical diagnostic, follow `RESTORE.md`: verify the
ZIP checksum, then extract into a separate matching-baseline checkout. Never
extract over a working tree that contains the compact core.

## Future changes

Add a targeted test for the specific behaviour a future bug touches. Do not
resurrect the archived legacy suite or replay it as a routine gate. See
`KNOWN_ISSUES.md` for the known alerts that remain transparent and are not
fixed by archiving.
