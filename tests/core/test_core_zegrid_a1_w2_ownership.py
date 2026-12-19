"""ZM-RAM-01 W2 (R3/R4) adversarial ownership tests for the A1 windowed spool.

Target: W1 cleanup/ownership guards on ``ExternalSpool`` + ``TileWriteSession``
in the ``write_window_bytes`` path (:mod:`zemosaic.core.zegrid.external_stream`).

Adversarial contract (implementation-independent; exercises real methods only):
* R3: cleanup() must PRESERVE and REFUSE replaced/unowned/altered metadata
  ATTEMPT, phases.log and finalized manifest.json — even same-size edits or
  byte-identical replacements, which only file identity (dev/ino/size) plus
  content sha256 proof detects. Links and inspection errors are refused.
* R3: legitimate spool-owned writes/updates (mark_state, finalize_manifest,
  phases.log appends) are respected; an absent phases.log is fine; a clean
  root (ATTEMPT [+ manifest if finalized] [+ verified owned tiles]) cleans
  normally.
* R3: no file clobber on quarantine — after a refusal every file is still
  present byte-for-byte, and the original refusal error is raised.
* R4: when creating the second NPY fails and the first file is proven owned
  and unchanged while the second is absent, only that proven owned unchanged
  partial tile is cleaned, the registry is left stale-free, the original
  exception is retained (identity: the injected OSError object is re-raised)
  and a subsequent spool cleanup is permitted.
* R4: ambiguous ownership, replacement, unexpected entry or IO failure at
  that point => preserve/quarantine, never blindly delete; the original
  injected OSError still surfaces.

Run once (tiny tmp fixtures only, low RAM):
    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -m pytest -q \
        -p no:cacheprovider tests/core/test_core_zegrid_a1_w2_ownership.py

No engine edit, no existing-file edit, no GUI, no activation, no heavy run.
"""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from zemosaic.core.zegrid import external_stream as zext

IMAGES_NAME = zext.IMAGES_NAME
WEIGHTS_NAME = zext.WEIGHTS_NAME
ATTEMPT_NAME = zext.SPOOL_OWNER_NAME
MANIFEST_NAME = zext.SPOOL_MANIFEST_NAME
PHASE_LOG_NAME = zext.PHASE_LOG_NAME
QUARANTINE_NAME = zext.QUARANTINE_MARKER_NAME

# 8x8x3 RGB: bytes_per_frame = 8 * 8 * (4*3 + 4) == 1024 -> one frame/window.
_N, _H, _W, _C = 2, 8, 8, 3
_WINDOW_BYTES = 1024


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _make_spool(tmp_path, cell_id="cell", attempt_id="attempt"):
    spec = zext.ExternalSpoolSpec(
        root=tmp_path, n_frames=_N, height=_H, width=_W, channels=_C,
        halo_px=0, cell_id=cell_id, attempt_id=attempt_id,
    )
    return zext.ExternalSpool(spec)


def _write_and_publish_ones(spool):
    """Write two frames of ones through a windowed session and publish it."""
    session = spool.open_tile_writer(
        0, _H, 0, _W, halo_px=0, n_frames=_N, channels=_C,
        write_window_bytes=_WINDOW_BYTES,
    )
    for i in range(_N):
        session.write_frame(
            i,
            np.ones((_H, _W, _C), dtype=np.float32),
            np.ones((_H, _W), dtype=np.float32),
        )
    handle = session.publish()
    assert handle is not None
    assert session._published and session._closed
    return session, handle


def _replace_byte_identical(path) -> str:
    """Replace ``path`` by a byte-identical copy on a NEW inode.

    Content and size are unchanged; only file identity (inode) changes. Only an
    identity+sha proof guard detects this; a content-hash-only check cannot.
    Returns the SHA-256 of the (unchanged) content.
    """
    path = Path(path)
    data = path.read_bytes()
    tmp = path.parent / (path.name + ".tmp-identical")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _replace_with_symlink(path, target):
    """Move ``path`` to ``target`` and put a symlink at ``path``.

    Symlink creation is skipped narrowly (permission/platform refusal only,
    incl. Windows error 1314). Returns (target, original_bytes).
    """
    path = Path(path)
    target = Path(target)
    data = path.read_bytes()
    path.rename(target)
    _try_symlink(path, target)
    return target, data


def _try_symlink(link_path, target, target_is_directory=False):
    """Attempt symlink creation; skip narrowly on permission/platform refusal.

    Only creation-time refusals (errno constants / Windows 1314) skip.
    """
    if not hasattr(os, "symlink"):
        pytest.skip("symlink creation not supported on this platform")
    try:
        os.symlink(target, link_path, target_is_directory=target_is_directory)
    except NotImplementedError:
        pytest.skip("symlink creation not supported on this platform")
    except OSError as exc:
        winerror = getattr(exc, "winerror", None)
        if (
            winerror == 1314
            or exc.errno in (errno.EPERM, errno.EACCES, errno.ENOSYS, errno.ENOTSUP)
        ):
            pytest.skip(f"symlink creation refused at creation: {exc}")
        raise


# ---------------------------------------------------------------------------
# R3 — cleanup must preserve and refuse tampered metadata
# ---------------------------------------------------------------------------

def test_r3_cleanup_normal_w1_attempt_manifest_tile(tmp_path):
    """Positive R3: W1 spool with ATTEMPT + finalized manifest + verified tile
    cleans normally; everything is legitimate so nothing is preserved."""
    spool = _make_spool(tmp_path)
    _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)
    assert (spool.attempt_dir / MANIFEST_NAME).exists()

    spool.cleanup()
    assert spool._cleaned
    assert not spool._quarantined
    assert not spool.attempt_dir.exists()


def test_r3_cleanup_ok_without_manifest_without_phases_log(tmp_path):
    """Positive R3: absent manifest and absent phases.log are legitimate;
    W1 cleanup of a published tile succeeds."""
    spool = _make_spool(tmp_path, attempt_id="attempt-minimal")
    _write_and_publish_ones(spool)
    assert not (spool.attempt_dir / MANIFEST_NAME).exists()
    assert not (spool.attempt_dir / PHASE_LOG_NAME).exists()

    spool.cleanup()
    assert spool._cleaned
    assert not spool.attempt_dir.exists()


def test_r3_legitimate_attempt_update_then_cleanup_ok(tmp_path):
    """Positive R3: legitimate spool-owned rewrite of ATTEMPT (mark_state) must
    be respected, not mistaken for a replacement; cleanup succeeds."""
    spool = _make_spool(tmp_path, attempt_id="attempt-update")
    spool.mark_ready()
    session, handle = _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)

    spool.cleanup()
    assert spool._cleaned
    assert not spool._quarantined
    assert not spool.attempt_dir.exists()


def test_r3_refuses_replaced_attempt_byte_identical(tmp_path):
    """Negative R3: ATTEMPT replaced with a byte-identical copy on a new inode
    (identity changed, content unchanged) must be refused at cleanup."""
    spool = _make_spool(tmp_path, attempt_id="attempt-replaced-attempt")
    _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)

    attempt = spool.attempt_dir / ATTEMPT_NAME
    sha_before = _sha(attempt)
    _replace_byte_identical(attempt)
    assert _sha(attempt) == sha_before  # content truly unchanged

    with pytest.raises(zext.ExternalSpoolLiveOwnerError) as exc_info:
        spool.cleanup()
    assert type(exc_info.value) is zext.ExternalSpoolLiveOwnerError
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert attempt.exists()
    assert _sha(attempt) == sha_before  # preserved byte-for-byte
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


def test_r3_refuses_replaced_phases_log(tmp_path):
    """Negative R3: phases.log replaced byte-identically must be refused.

    Honest note: the phases.log fixture here is created directly in the attempt
    dir (unowned from the start — no trusted producer proof was ever recorded
    for it). This describes preservation behaviour for an unowned log; it is
    NOT presented as proof of replacing a producer-trusted log. Junior covers
    real producer logs.
    """
    spool = _make_spool(tmp_path, attempt_id="attempt-replaced-log")
    _write_and_publish_ones(spool)
    phases = spool.attempt_dir / PHASE_LOG_NAME
    phases.write_text("ZeGrid: cell cell phase=write START\n")
    sha_log = _sha(phases)
    _replace_byte_identical(phases)
    assert _sha(phases) == sha_log

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert phases.exists()
    assert _sha(phases) == sha_log  # preserved byte-for-byte
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


def test_r3_refuses_replaced_manifest_finalized(tmp_path):
    """Negative R3: a finalized manifest.json replaced byte-identically must be
    refused; the replacement bytes are preserved."""
    spool = _make_spool(tmp_path, attempt_id="attempt-replaced-manifest")
    _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)
    manifest = spool.attempt_dir / MANIFEST_NAME
    sha_manifest = _sha(manifest)
    _replace_byte_identical(manifest)
    assert _sha(manifest) == sha_manifest

    with pytest.raises(zext.ExternalSpoolLiveOwnerError) as exc_info:
        spool.cleanup()
    assert type(exc_info.value) is zext.ExternalSpoolLiveOwnerError
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert manifest.exists()
    assert _sha(manifest) == sha_manifest  # preserved byte-for-byte
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


def test_r3_refuses_in_place_attempt_edit_same_inode_same_length(tmp_path):
    """Negative R3: same-inode same-length in-place edit of ATTEMPT (content
    altered, identity unchanged) must be refused via content-sha proof.

    The attempt marker is written compact (no spaces): ``"state":"writing"``.
    """
    spool = _make_spool(tmp_path, attempt_id="attempt-inplace-attempt")
    _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)

    attempt = spool.attempt_dir / ATTEMPT_NAME
    data_before = attempt.read_bytes()
    sha_before = hashlib.sha256(data_before).hexdigest()
    ino_before = attempt.stat().st_ino
    size_before = attempt.stat().st_size

    # Same inode, same length, different content (compact JSON, no spaces).
    marker = b'"state":"writing"'
    replacement = b'"state":"altered"'
    assert marker in data_before
    assert len(marker) == len(replacement)
    attempt.write_bytes(data_before.replace(marker, replacement, 1))
    assert attempt.stat().st_ino == ino_before  # same inode
    assert attempt.stat().st_size == size_before  # same length
    assert _sha(attempt) != sha_before  # content altered

    with pytest.raises(zext.ExternalSpoolLiveOwnerError) as exc_info:
        spool.cleanup()
    assert type(exc_info.value) is zext.ExternalSpoolLiveOwnerError
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert attempt.exists()
    assert _sha(attempt) != sha_before  # preserved with altered content
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


def test_r3_refuses_in_place_manifest_edit_same_inode_same_length(tmp_path):
    """Negative R3: same-inode same-length in-place edit of finalized
    manifest.json must be refused via content-sha proof.

    The manifest is written compact (no spaces): ``"px":1.0``.
    """
    spool = _make_spool(tmp_path, attempt_id="attempt-inplace-manifest")
    _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)

    manifest = spool.attempt_dir / MANIFEST_NAME
    data_before = manifest.read_bytes()
    sha_before = hashlib.sha256(data_before).hexdigest()
    ino_before = manifest.stat().st_ino
    size_before = manifest.stat().st_size

    # Same inode, same length, different content (compact JSON, no spaces).
    marker = b'"px":1.0'
    replacement = b'"px":9.9'
    assert marker in data_before
    assert len(marker) == len(replacement)
    manifest.write_bytes(data_before.replace(marker, replacement, 1))
    assert manifest.stat().st_ino == ino_before  # same inode
    assert manifest.stat().st_size == size_before  # same length
    assert _sha(manifest) != sha_before  # content altered

    with pytest.raises(zext.ExternalSpoolLiveOwnerError) as exc_info:
        spool.cleanup()
    assert type(exc_info.value) is zext.ExternalSpoolLiveOwnerError
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert manifest.exists()
    assert _sha(manifest) != sha_before  # preserved with altered content
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


def test_r3_refuses_symlink_attempt_target_untouched(tmp_path):
    """Negative R3: ATTEMPT replaced by a symlink must be refused; the symlink
    target is never followed and stays untouched."""
    spool = _make_spool(tmp_path, attempt_id="attempt-link")
    session, handle = _write_and_publish_ones(spool)
    attempt = spool.attempt_dir / ATTEMPT_NAME
    kept = tmp_path / "kept-attempt"
    target, data = _replace_with_symlink(attempt, kept)

    images_path = session.images_path
    weights_path = session.weights_path
    sha_images = _sha(images_path)
    sha_weights = _sha(weights_path)

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert attempt.is_symlink()
    assert target.exists()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == hashlib.sha256(data).hexdigest()
    # NPY payloads of the active attempt preserved untouched.
    assert _sha(images_path) == sha_images
    assert _sha(weights_path) == sha_weights
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


def test_r3_refuses_lstat_inspection_error_on_attempt(tmp_path, monkeypatch):
    """Negative R3: an inspection error stating ATTEMPT must be refused,
    never treated as clean."""
    spool = _make_spool(tmp_path, attempt_id="attempt-lstat")
    _write_and_publish_ones(spool)
    attempt = spool.attempt_dir / ATTEMPT_NAME

    real_lstat = os.lstat

    def _fail_attempt(path):
        if Path(path).name == ATTEMPT_NAME:
            raise OSError(5, "simulated inspection error")
        return real_lstat(path)

    monkeypatch.setattr(os, "lstat", _fail_attempt)
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert spool._quarantined
    assert spool.attempt_dir.exists()
    assert attempt.exists()


def test_r3_no_clobber_on_quarantine_preserves_everything(tmp_path):
    """Negative R3: after a refused cleanup nothing is clobbered — attempt dir,
    metadata, tiles and the quarantine marker all survive byte-for-byte, and
    refusal is stable on a second call."""
    spool = _make_spool(tmp_path, attempt_id="attempt-noclobber")
    session, handle = _write_and_publish_ones(spool)
    spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)
    attempt = spool.attempt_dir / ATTEMPT_NAME
    manifest = spool.attempt_dir / MANIFEST_NAME
    sha_attempt = _sha(attempt)
    sha_manifest = _sha(manifest)
    tile_dir = spool._tile_dir(0, 0)
    sha_images = _sha(tile_dir / IMAGES_NAME)
    sha_weights = _sha(tile_dir / WEIGHTS_NAME)

    _replace_byte_identical(attempt)

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert spool.attempt_dir.is_dir()
    assert attempt.exists() and _sha(attempt) == sha_attempt
    assert manifest.exists() and _sha(manifest) == sha_manifest
    assert tile_dir.is_dir()
    assert _sha(tile_dir / IMAGES_NAME) == sha_images
    assert _sha(tile_dir / WEIGHTS_NAME) == sha_weights
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()  # stable refusal, still nothing clobbered


def test_r3_refuses_foreign_file_at_attempt_root(tmp_path):
    """Negative R3 (F1 restated): an unexpected file at the attempt root is
    refused; the intruder is preserved."""
    spool = _make_spool(tmp_path, attempt_id="attempt-foreign")
    _write_and_publish_ones(spool)
    foreign = spool.attempt_dir / "foreign.txt"
    foreign.write_bytes(b"intruder payload")
    sha_foreign = _sha(foreign)

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert foreign.exists() and _sha(foreign) == sha_foreign
    assert spool._quarantined
    assert spool.attempt_dir.exists()


# ---------------------------------------------------------------------------
# R4 — failure creating the second NPY
# ---------------------------------------------------------------------------

def _make_creator_that_fails_on(error, before_failure=None, fail_on=WEIGHTS_NAME):
    """Patch target for ``zext._npy_create_full_file``.

    ``error`` is the pre-created unique OSError object to raise for the
    ``fail_on`` payload (identity-asserted by callers); ``before_failure`` is
    an optional callable run immediately before the raise (e.g. arming a guard
    injection or planting a foreign file). Real creation for the other payload.
    """
    real = zext._npy_create_full_file
    calls = {"names": []}

    def fake(path, shape, dtype):
        name = Path(path).name
        calls["names"].append(name)
        if name == fail_on:
            if before_failure is not None:
                before_failure()
            raise error
        return real(path, shape, dtype)

    return fake, calls


def _open_windowed(spool):
    return spool.open_tile_writer(
        0, _H, 0, _W, halo_px=0, n_frames=_N, channels=_C,
        write_window_bytes=_WINDOW_BYTES,
    )


def test_r4_second_npy_failure_cleans_proven_owned_partial_retains_exception_permits_cleanup(
    tmp_path,
):
    """Positive R4: images.npy created and registered (owned, unchanged),
    weights.npy creation fails -> only the proven owned unchanged partial tile
    is cleaned, no stale registry, no quarantine, the original injected
    OSError is retained (identity assertion), and a subsequent spool cleanup
    is permitted."""
    spool = _make_spool(tmp_path, attempt_id="attempt-r4-clean")
    injected = OSError(errno.ENOSPC, "r4 clean case: no space left on device")
    fake, calls = _make_creator_that_fails_on(error=injected)
    images_path = spool._tile_dir(0, 0) / IMAGES_NAME

    with patch.object(zext, "_npy_create_full_file", fake):
        with pytest.raises(OSError) as exc_info:
            _open_windowed(spool)
    # Exception identity: the exact injected OSError is retained, not masked.
    assert exc_info.value is injected
    assert calls["names"] == [IMAGES_NAME, WEIGHTS_NAME]

    # Only the proven owned unchanged partial tile was cleaned.
    assert not images_path.exists()
    assert not spool._tile_dir(0, 0).exists()
    # The attempt itself survives (ATTEMPT marker remains).
    assert spool.attempt_dir.exists()
    assert (spool.attempt_dir / ATTEMPT_NAME).exists()

    # No stale registry.
    assert len(spool._windowed_payloads) == 0
    assert len(spool._owned_tile_dirs) == 0
    assert not spool._quarantined
    assert not (spool.attempt_dir / QUARANTINE_NAME).exists()

    # Subsequent spool cleanup is permitted and removes the attempt.
    spool.cleanup()
    assert spool._cleaned
    assert not spool._quarantined
    assert not spool.attempt_dir.exists()


def test_r4_second_npy_failure_guard_io_failure_preserves_and_quarantines(
    tmp_path, monkeypatch,
):
    """Negative R4: the lstat guard fault is armed ONLY at weights creation
    (before_failure), targets the images payload lstat explicitly, is asserted
    triggered, and is restored before preservation checks."""
    spool = _make_spool(tmp_path, attempt_id="attempt-r4-guard")
    injected = OSError(errno.ENOSPC, "r4 guard case: no space left on device")
    images_path = spool._tile_dir(0, 0) / IMAGES_NAME

    real_lstat = os.lstat
    state = {"armed": False, "triggered": False}

    def _guarded_lstat(path):
        if state["armed"] and Path(path) == images_path:
            state["triggered"] = True
            raise OSError(5, "simulated guard IO failure")
        return real_lstat(path)

    def _arm_at_weights_creation():
        state["armed"] = True

    fake, calls = _make_creator_that_fails_on(
        error=injected, before_failure=_arm_at_weights_creation
    )
    monkeypatch.setattr(os, "lstat", _guarded_lstat)
    try:
        with patch.object(zext, "_npy_create_full_file", fake):
            with pytest.raises((OSError, zext.ExternalSpoolError)) as exc_info:
                _open_windowed(spool)
    finally:
        monkeypatch.setattr(os, "lstat", real_lstat)

    # Both creation calls reached (images then weights); guard fault triggered.
    assert calls["names"] == [IMAGES_NAME, WEIGHTS_NAME]
    assert state["armed"] is True
    assert state["triggered"] is True
    # Original injected error surfaced by identity.
    assert exc_info.value is injected

    # Guard fault -> ambiguous ownership/IO: preserve+quarantine, never delete.
    assert spool._quarantined
    assert images_path.exists()
    assert spool._tile_dir(0, 0).exists()
    assert spool.attempt_dir.exists()
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()
    # Cleanup refused: nothing clobbered (after restore).
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert images_path.exists()
    assert spool.attempt_dir.exists()


def test_r4_second_npy_failure_unexpected_entry_preserved(tmp_path):
    """Negative R4: an unexpected entry in the partial tile dir while the
    second NPY creation fails -> preserve+quarantine, never blindly delete the
    foreign file. Injected OSError retained by identity."""
    spool = _make_spool(tmp_path, attempt_id="attempt-r4-entry")
    tile_dir = spool._tile_dir(0, 0)
    images_path = tile_dir / IMAGES_NAME
    foreign = tile_dir / "unexpected-foreign.bin"
    foreign_bytes = b"intruder payload"

    injected = OSError(errno.ENOSPC, "r4 entry case: no space left on device")

    def _plant_foreign_file():
        foreign.write_bytes(foreign_bytes)

    fake, calls = _make_creator_that_fails_on(
        error=injected, before_failure=_plant_foreign_file
    )
    sha_foreign = hashlib.sha256(foreign_bytes).hexdigest()

    with patch.object(zext, "_npy_create_full_file", fake):
        # An error must surface (creation failure or guard refusal); the
        # ambiguous case never swallows into a silent delete.
        with pytest.raises((OSError, zext.ExternalSpoolError)) as exc_info:
            _open_windowed(spool)
    assert exc_info.value is injected
    assert calls["names"] == [IMAGES_NAME, WEIGHTS_NAME]

    # The partial tile is preserved INCLUDING the unexpected entry.
    assert images_path.exists()
    assert foreign.exists()
    assert _sha(foreign) == sha_foreign
    assert tile_dir.exists()
    assert spool._quarantined
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert images_path.exists()
    assert foreign.exists()
    assert tile_dir.exists()


def test_r4_second_npy_failure_first_file_replaced_preserved(tmp_path):
    """Negative R4: the first (owned) payload is replaced with foreign content
    while the second NPY creation fails -> ambiguous ownership: preserve the
    suspect file with foreign content, quarantine, never delete. Injected
    OSError retained by identity."""
    spool = _make_spool(tmp_path, attempt_id="attempt-r4-replace")
    tile_dir = spool._tile_dir(0, 0)
    images_path = tile_dir / IMAGES_NAME
    foreign = tmp_path / "foreign.npy"
    np.save(foreign, np.full((_N, _H, _W, _C), -77.0, dtype=np.float32))
    sha_foreign = _sha(foreign)

    injected = OSError(errno.ENOSPC, "r4 replace case: no space left on device")

    def _replace_images_with_foreign():
        os.replace(foreign, images_path)

    fake, calls = _make_creator_that_fails_on(
        error=injected, before_failure=_replace_images_with_foreign
    )
    with patch.object(zext, "_npy_create_full_file", fake):
        with pytest.raises(OSError) as exc_info:
            _open_windowed(spool)
    assert exc_info.value is injected
    assert calls["names"] == [IMAGES_NAME, WEIGHTS_NAME]

    # Suspect payload preserved with foreign content; nothing deleted.
    assert images_path.exists()
    assert _sha(images_path) == sha_foreign
    assert not foreign.exists()  # moved onto images_path
    assert tile_dir.exists()
    assert spool._quarantined
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert images_path.exists()
    assert _sha(images_path) == sha_foreign