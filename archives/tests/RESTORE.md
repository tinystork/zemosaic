# Restoring the archived historical test suite (manual only)

The historical suite is archived, not active. Nothing in pytest, CI, startup, or
packaging reads or extracts these files. Restore them only into a **separate
matching-baseline checkout**, and only when a specific historical diagnostic is
needed.

## Archive identity

- Baseline commit: `556eccc0033b0e03f238072f178dce311a72fccc`
- Tests archive: `zeMosaic-tests-556eccc-20261206.zip`
  - SHA-256: `6654a2e315e76b17a393e56f3253cdc36039cb7e321505ec8c37fb8ca1cde660`
  - 298 tracked test files, byte-for-byte from `git show HEAD:path`
- Reference archive: `reference-snapshots-556eccc-20261206.zip`
  - SHA-256: `f93317cb3530f4fda96342b76a7555972ef05ae40579b766fc0bb70658c869cb`
  - Original `TESTING.md`, `pyproject.toml`, and two workflows
- Manifest: `zeMosaic-tests-556eccc-20261206.manifest.json`
- Checksum file: `zeMosaic-tests-556eccc-20261206.sha256`

## Verify before extracting

From the repository root:

```bash
cd archives/tests
sha256sum -c zeMosaic-tests-556eccc-20261206.sha256
python -m zipfile -l zeMosaic-tests-556eccc-20261206.zip | head
python - <<'PY'
import json, zipfile
from pathlib import Path
manifest = json.loads(Path("zeMosaic-tests-556eccc-20261206.manifest.json").read_text())
with zipfile.ZipFile("zeMosaic-tests-556eccc-20261206.zip") as zf:
    assert zf.testzip() is None
    assert zf.namelist() == sorted(m["path"] for m in manifest["tests_archive"]["members"])
print("archive verified:", manifest["tests_archive"]["member_count"], "files")
PY
```

## Extract into a separate matching-baseline checkout

```bash
git worktree add /tmp/zemosaic-tests-556eccc 556eccc0033b0e03f238072f178dce311a72fccc
cd /tmp/zemosaic-tests-556eccc
python - <<'PY'
import zipfile
zipfile.ZipFile("/path/to/repo/archives/tests/zeMosaic-tests-556eccc-20261206.zip").extractall(".")
PY
```

Then run only the specific historical file(s) you need, with an explicit path.
Do not add the extracted tree to the default `testpaths`, and do not extract over
a working tree that contains the compact core.

## Known diagnostics to retrieve

- Stop/SIGTERM and GUI acknowledgement:
  `tests/test_zegrid_m6_qt_stop_resume.py`,
  `tests/test_zegrid_m6_stop.py`,
  `tests/test_zegrid_m6_unified_stop_capability.py`.
- Scientific `per_cell` raw SHA versus accepted R53A:
  `tests/test_zegrid_r53b_halo_provenance.py` (`_R53A_PARITY` exact values).
- CPU/GPU resume identity and multi-host overhead recovery:
  `tests/test_zegrid_active_resume_parity.py`,
  `tests/test_zegrid_host_overhead_tolerance.py`,
  `tests/test_zegrid_host_allocation_recovery_product.py`.

See `KNOWN_ISSUES.md` for status. Archiving is not a fix.
