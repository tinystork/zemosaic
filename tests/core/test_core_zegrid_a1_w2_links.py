"""ZM-RAM-01 W2 (rework-2/3) dangling-link / inspection / empty-dir regressions.

Target: the W1 metadata guards on :mod:`zemosaic.core.zegrid.external_stream`
must never follow symlinks (not even dangling ones) and must only ever remove
state they provably own. ``Path.exists()`` follows links and reports a dangling
link as absent (so a later ``open(..., "a")`` / ``os.replace`` would
create/overwrite its target); the guards use ``_path_presence`` (``os.lstat``,
no symlink following) instead.

Contract exercised here:
* manifest.json: a symlink (even dangling) present before finalize_manifest is
  refused + quarantined, never overwritten; its target (if any) is untouched
  and an absent target is never created.
* phases.log: both real phase producers (tiny A1 runs through
  ``run_cell_prepare_once_external`` and ``run_cell_streaming_external``) skip
  an unsafe (symlinked, replaced, unowned or uninspectable) log nonfatally —
  never following the link and never creating its absent target — while a
  normal log is still written, and a genuinely producer-owned log that is
  later replaced is preserved + quarantined at cleanup.
* first-NPY creation failure: when neither payload exists, only the proven
  owned, empty tile directory this constructor created is removed; foreign
  entries, a renamed-aside + recreated empty directory, or inspection/removal
  uncertainty are preserved + quarantined, and the exact original exception is
  re-raised so a subsequent spool cleanup stays permitted for the clean case.

Symlink-dependent tests skip narrowly at creation time (Windows 1314,
EPERM/EACCES/ENOSYS/ENOTSUP) — no broad ``hasattr`` skip. No engine file,
existing test, or Nemo test is edited.
"""

from __future__ import annotations

import errno as _errno
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.canonical_engine import CanonicalStackRequest
from zemosaic.core.canonical_streaming import FixedNormalization, _fixed_phase1
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink

SPOOL_OWNER_NAME = zext.SPOOL_OWNER_NAME
SPOOL_MANIFEST_NAME = zext.SPOOL_MANIFEST_NAME
PHASE_LOG_NAME = zext.PHASE_LOG_NAME
QUARANTINE_NAME = zext.QUARANTINE_MARKER_NAME

_N, _H, _W, _C = 2, 8, 8, 3
_WINDOW_BYTES = 1024  # 8 * 8 * (4*3 + 4) == 1024 -> one frame/window


def _make_symlink(link: Path, target):
    """Create a symlink ``link`` -> ``target``, skipping narrowly only when the
    platform refuses symlink creation (no ``os.symlink``, ``NotImplementedError``,
    ``PermissionError``/``EACCES``/``EPERM``, Windows ``winerror == 1314``,
    ``ENOSYS``/``ENOTSUP``). Any other error is re-raised."""
    if not hasattr(os, "symlink"):
        pytest.skip("symlink creation not supported on this platform")
    try:
        os.symlink(target, link)
    except (NotImplementedError, PermissionError):
        pytest.skip("symlink creation not supported on this platform")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or exc.errno in (
            _errno.EPERM, _errno.EACCES, _errno.ENOSYS, _errno.ENOTSUP,
        ):
            pytest.skip("symlink creation not supported on this platform")
        raise


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _make_spool(tmp_path, attempt="attempt", cell="cell", n=_N, h=_H, w=_W, c=_C):
    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = zext.ExternalSpoolSpec(
        root=tmp_path, n_frames=n, height=h, width=w, channels=c,
        halo_px=0, cell_id=cell, attempt_id=attempt,
    )
    return zext.ExternalSpool(spec)


def _publish_ones(spool, n=_N, h=_H, w=_W, c=_C):
    session = spool.open_tile_writer(
        0, h, 0, w, halo_px=0, n_frames=n, channels=c,
        write_window_bytes=_WINDOW_BYTES,
    )
    for i in range(n):
        session.write_frame(
            i, np.ones((h, w, c), dtype=np.float32),
            np.ones((h, w), dtype=np.float32),
        )
    handle = session.publish()
    assert handle is not None
    return session, handle


# ---------------------------------------------------------------------------
# Synthetic provider + fixed normalization (mirrors the W1 test file)
# ---------------------------------------------------------------------------

def _gen_frame(i, y0, y1, x0, x1, *, h, w, c, n_mod=17):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    base = (
        100.0
        + 0.1 * ((int(i) * 13) % 97)
        + yy * 0.9
        + xx * 0.4
    ).astype(np.float32)
    arr = np.empty((int(y1 - y0), int(x1 - x0), int(c)), dtype=np.float32)
    for ch in range(int(c)):
        arr[:, :, ch] = base + ch * 2.0 + ((int(i) * 7 + ch) % 3) * 0.25
    if int(i) % 17 == 2:
        arr[(yy == min(1, h - 1)) & (xx == min(2, w - 1)), :] = np.nan
    if int(i) % 23 == 3:
        arr[(yy == min(3, h - 1)) & (xx >= max(0, w - 2)), :] += 15.0
    return arr


def _gen_support(i, y0, y1, x0, x1, *, h, w):
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = np.ones((int(y1 - y0), int(x1 - x0)), dtype=bool)
    if int(i) % 11 == 1:
        m &= ~((yy < min(2, h)) & (xx < min(2, w)))
    if int(i) % 31 == 0:
        m &= ~((yy == min(1, h - 1)) & (xx >= max(0, w - 2)))
    return m


def _make_provider(n, h, w, c, *, n_mod=17):
    def prepare(i):
        return (
            _gen_frame(i, 0, h, 0, w, h=h, w=w, c=c, n_mod=n_mod),
            _gen_support(i, 0, h, 0, w, h=h, w=w),
        )

    def prepare_window(i, y0, y1, x0, x1):
        return (
            _gen_frame(i, y0, y1, x0, x1, h=h, w=w, c=c, n_mod=n_mod),
            _gen_support(i, y0, y1, x0, x1, h=h, w=w),
        )

    return WindowedCanonicalProvider(
        prepare, n,
        frame_ids=[f"f{i:05d}" for i in range(n)],
        expected_hw=(h, w),
        prepare_window=prepare_window,
        expected_channels=c,
    )


def _varying_fixed(n, c, *, seed=7, inactive=()):
    rng = np.random.default_rng(seed)
    coef = np.zeros((n, c, 2), dtype=np.float64)
    coef[:, :, 0] = 1.0 + 0.01 * rng.standard_normal((n, c))
    coef[:, :, 1] = 0.05 * rng.standard_normal((n, c))
    norm_active = np.ones(n, dtype=bool)
    weight_active = np.ones(n, dtype=bool)
    weights = np.linspace(0.7, 1.0, n).astype(np.float64)
    for idx in inactive:
        norm_active[int(idx)] = False
        weight_active[int(idx)] = False
        weights[int(idx)] = 0.0
    return FixedNormalization(
        reference_index=0,
        coefficients=coef,
        norm_active=norm_active,
        weight_active=weight_active,
        weights=weights,
        exclusions=(),
        frame_ids=tuple(f"f{i:05d}" for i in range(n)),
    )


def _request(n, *, rejection="winsorized_sigma_clip", combine="median",
             taper="footprint", taper_px=1.0, taper_floor=0.0, max_iters=2):
    return CanonicalStackRequest(
        images=[None] * n,
        geometric_support=[None] * n,
        normalization="none",
        weighting="none",
        rejection=rejection,
        combine=combine,
        taper=taper,
        taper_px=taper_px,
        taper_floor=taper_floor,
        backend="cpu",
        equalize_rgb=False,
        max_iters=max_iters,
    )


def _resources(h, w):
    return {
        "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(h), int(w)],
        "source_roi_hw": [int(h), int(w)],
        "provider_cache_bytes": 0,
        "producer_cache_bytes": 0,
    }


# ---------------------------------------------------------------------------
# manifest.json: dangling / foreign symlink before finalize
# ---------------------------------------------------------------------------

def test_manifest_dangling_symlink_refused_no_target_created(tmp_path):
    """A dangling symlink at manifest.json before finalize_manifest is refused
    + quarantined; its absent target is never created and the link is not
    overwritten."""
    spool = _make_spool(tmp_path, attempt="link-man-dangling")
    _publish_ones(spool)  # W1 publish first, as the failing scenario does
    manifest = spool.manifest_path
    target = tmp_path / "absent-manifest-target.json"
    _make_symlink(manifest, target)  # dangling

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)
    # Not overwritten, still a symlink, absent target never created.
    assert manifest.is_symlink()
    assert not target.exists()
    assert spool._quarantined
    assert not spool._finalized
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()
    # Cleanup is refused (quarantined); nothing clobbered.
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert spool.attempt_dir.exists()


def test_manifest_symlink_to_foreign_file_refused(tmp_path):
    """manifest.json symlinked to an existing foreign file is refused; the
    foreign target is untouched (never overwritten) and the link survives."""
    spool = _make_spool(tmp_path, attempt="link-man-foreign")
    _publish_ones(spool)
    manifest = spool.manifest_path
    foreign = tmp_path / "foreign-manifest.json"
    foreign.write_bytes(b"foreign manifest payload")
    sha_foreign = _sha(foreign)
    _make_symlink(manifest, foreign)

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.finalize_manifest(taper_kind="none", taper_px=1.0, taper_floor=0.0)
    assert manifest.is_symlink()
    assert _sha(foreign) == sha_foreign  # target untouched
    assert spool._quarantined
    assert not spool._finalized


# ---------------------------------------------------------------------------
# phases.log: real phase producer must not follow/create a link
# ---------------------------------------------------------------------------

def _run_tiny_a1(root, attempt_id, n, h, w, c, fixed, request, sink):
    return zext.run_cell_prepare_once_external(
        _make_provider(n, h, w, c), request,
        spool_root=root,
        column_batch=8,
        reduction_block=(16, 16),
        ram_budget_bytes=2 * 1024 ** 3,
        free_disk_bytes=2 * 1024 ** 3,
        preparation_resources=_resources(h, w),
        fixed=fixed,
        rejection_sink=sink,
        cell_id="cell",
        attempt_id=attempt_id,
        write_window_bytes=h * w * (4 * c + 4),
        cleanup_on_success=False,
    )


def _plant_phase_symlink_after_init(attempt_id, target_kind, monkeypatch, tmp_path):
    """Patch ExternalSpool.__init__: after the real constructor, plant a
    phases.log symlink (dangling or to an existing foreign file) for the run
    whose attempt_id matches."""
    orig_init = zext.ExternalSpool.__init__

    def patched(self, spec, *a, **kw):
        orig_init(self, spec, *a, **kw)
        if getattr(spec, "attempt_id", None) == attempt_id:
            plog = Path(self.attempt_dir) / PHASE_LOG_NAME
            if target_kind == "dangling":
                target = Path(self.attempt_dir) / "absent-phase-target.log"
                _make_symlink(plog, target)
            else:  # foreign existing target (created by the caller)
                target = tmp_path / "foreign-phase-target.log"
                _make_symlink(plog, target)
        return None

    monkeypatch.setattr(zext.ExternalSpool, "__init__", patched)


def test_phase_writer_dangling_symlink_never_creates_target(tmp_path, monkeypatch):
    """Tiny A1 run with a dangling phases.log symlink: the real phase producer
    skips it (no link following), the absent target is never created, and the
    run still completes."""
    n, h, w, c = 8, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(n)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    root = tmp_path / "run"
    root.mkdir()
    attempt_id = "link-phase-dangling"

    _plant_phase_symlink_after_init(attempt_id, "dangling", monkeypatch, tmp_path)
    result = _run_tiny_a1(root, attempt_id, n, h, w, c, fixed, request, sink)
    assert result is not None
    assert result.science.shape == (h, w, c)

    plog = root / "cell" / attempt_id / PHASE_LOG_NAME
    target = root / "cell" / attempt_id / "absent-phase-target.log"
    assert plog.is_symlink()          # not replaced, not followed
    assert not target.exists()        # absent target never created


def test_phase_writer_symlink_to_foreign_not_followed(tmp_path, monkeypatch):
    """Tiny A1 run with phases.log symlinked to an existing foreign file: the
    foreign target is NOT appended to and the link is not blessed."""
    n, h, w, c = 8, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(n)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    root = tmp_path / "run2"
    root.mkdir()
    attempt_id = "link-phase-foreign"

    foreign = tmp_path / "foreign-phase-target.log"
    foreign.write_text("PRECIOUS FOREIGN LOG\n")
    sha_before = _sha(foreign)
    _plant_phase_symlink_after_init(attempt_id, "foreign", monkeypatch, tmp_path)

    result = _run_tiny_a1(root, attempt_id, n, h, w, c, fixed, request, sink)
    assert result is not None
    assert result.science.shape == (h, w, c)

    plog = root / "cell" / attempt_id / PHASE_LOG_NAME
    assert plog.is_symlink()
    assert _sha(foreign) == sha_before  # foreign target untouched


def test_phase_log_normal_written_by_run(tmp_path):
    """A normal tiny A1 run still creates phases.log as a regular file with the
    expected ZeGrid breadcrumb (legit producer path intact)."""
    n, h, w, c = 8, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(n)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    root = tmp_path / "run3"
    root.mkdir()
    attempt_id = "link-phase-normal"

    result = _run_tiny_a1(root, attempt_id, n, h, w, c, fixed, request, sink)
    assert result is not None
    plog = root / "cell" / attempt_id / PHASE_LOG_NAME
    assert plog.is_file() and not plog.is_symlink()
    content = plog.read_text(encoding="utf-8")
    assert "ZeGrid:" in content and "phase=" in content


# ---------------------------------------------------------------------------
# phases.log: the STREAMING producer (run_cell_streaming_external) must also
# skip an unsafe log; and a genuinely producer-owned log, once replaced, is
# preserved + quarantined at cleanup.
# ---------------------------------------------------------------------------

def _run_tiny_streaming(root, attempt_id, n, h, w, c, fixed, request, sink):
    return zext.run_cell_streaming_external(
        _make_provider(n, h, w, c), request,
        tile_size=4, column_batch=5, spool_root=root,
        fixed=fixed, rejection_sink=sink,
        cell_id="cell", attempt_id=attempt_id,
        cleanup_on_success=False,
    )


def test_phase_writer_streaming_dangling_symlink_never_creates_target(
    tmp_path, monkeypatch,
):
    """The real STREAMING phase producer must also skip a dangling phases.log
    symlink: the absent target is never created and the run completes."""
    n, h, w, c = 8, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(n)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    root = tmp_path / "srun"
    root.mkdir()
    attempt_id = "link-phase-stream"

    _plant_phase_symlink_after_init(attempt_id, "dangling", monkeypatch, tmp_path)
    result = _run_tiny_streaming(root, attempt_id, n, h, w, c, fixed, request, sink)
    assert result is not None

    plog = root / "cell" / attempt_id / PHASE_LOG_NAME
    target = root / "cell" / attempt_id / "absent-phase-target.log"
    assert plog.is_symlink()          # not followed, not replaced
    assert not target.exists()        # absent target never created


def test_replaced_producer_owned_phases_log_preserved_quarantined(
    tmp_path, monkeypatch,
):
    """A phases.log genuinely produced (owned/proven) by a real A1 run, then
    replaced before W1 cleanup, is preserved + quarantined at cleanup."""
    n, h, w, c = 8, 32, 32, 3
    fixed = _varying_fixed(n, c, seed=13)
    request = _request(n)
    sink = BoundedCountingRejectionSink((n, h, w, c))
    root = tmp_path / "owned"
    root.mkdir()
    attempt_id = "owned-log"

    captured = []
    orig_init = zext.ExternalSpool.__init__

    def patched(self, spec, *a, **kw):
        orig_init(self, spec, *a, **kw)
        if getattr(spec, "attempt_id", None) == attempt_id:
            captured.append(self)

    monkeypatch.setattr(zext.ExternalSpool, "__init__", patched)
    result = _run_tiny_a1(root, attempt_id, n, h, w, c, fixed, request, sink)
    assert result is not None
    assert captured, "the run must construct the spool"

    spool = captured[0]
    plog = spool.attempt_dir / PHASE_LOG_NAME
    assert plog.is_file()
    assert spool._verify_metadata_proof(plog)  # genuinely owned/proven
    sha_orig = _sha(plog)

    # Replace the genuinely produced, owned log (new inode, different bytes).
    tmp = spool.attempt_dir / "newphase.log"
    tmp.write_bytes(b"tampered phases log content\n")
    os.replace(tmp, plog)
    sha_new = _sha(plog)
    assert sha_new != sha_orig

    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert spool._quarantined
    assert plog.exists() and _sha(plog) == sha_new  # replacement preserved
    assert spool.attempt_dir.exists()
    assert (spool.attempt_dir / QUARANTINE_NAME).is_file()


# ---------------------------------------------------------------------------
# F3: first-NPY creation failure leaves an empty tile dir -> only the proven
# owned, empty dir is removed; any foreign/renamed/inspection state is
# preserved + quarantined.
# ---------------------------------------------------------------------------

def _open_windowed_fail_first(root, attempt, mutate=None):
    """Open a windowed tile whose FIRST NPY (images) creation fails, leaving
    both payloads absent. ``mutate(tile_dir)`` runs right before the failure to
    inject foreign/renamed state. Returns (spool, tile_dir, images_path, exc)."""
    root.mkdir(parents=True, exist_ok=True)
    spool = zext.ExternalSpool(zext.ExternalSpoolSpec(
        root=root, n_frames=_N, height=_H, width=_W, channels=_C, halo_px=0,
        cell_id="cell", attempt_id=attempt,
    ))
    tile_dir = spool._tile_dir(0, 0)
    images_path = tile_dir / zext.IMAGES_NAME
    orig = zext._npy_create_full_file

    def fail_first(path, shape, dtype):
        if Path(path).name == zext.IMAGES_NAME:
            if mutate is not None:
                mutate(tile_dir)
            raise OSError(28, "No space left on device")
        return orig(path, shape, dtype)

    exc = None
    with patch.object(zext, "_npy_create_full_file", fail_first):
        try:
            spool.open_tile_writer(
                0, _H, 0, _W, halo_px=0, n_frames=_N, channels=_C,
                write_window_bytes=_WINDOW_BYTES,
            )
        except BaseException as e:
            exc = e
    return spool, tile_dir, images_path, exc


def test_first_npy_failure_clean_removes_empty_owned_dir(tmp_path):
    """First NPY creation fails, both payloads absent: the proven owned empty
    tile dir is removed, no quarantine, no stale registry, the original OSError
    is retained and a subsequent spool cleanup is permitted."""
    spool, tile_dir, images_path, exc = _open_windowed_fail_first(
        tmp_path, "f3-clean")
    assert isinstance(exc, OSError) and exc.errno == 28
    assert not tile_dir.exists()      # empty owned dir removed
    assert not spool._quarantined
    assert len(spool._windowed_payloads) == 0
    assert len(spool._owned_tile_dirs) == 0
    spool.cleanup()
    assert spool._cleaned
    assert not spool.attempt_dir.exists()


def test_first_npy_failure_foreign_entry_preserved_quarantined(tmp_path):
    """A foreign entry in the tile dir while the first NPY creation fails is
    preserved + quarantined, never blindly deleted."""
    def mutate(tile_dir):
        (tile_dir / "foreign.bin").write_bytes(b"intruder")
    spool, tile_dir, images_path, exc = _open_windowed_fail_first(
        tmp_path, "f3-foreign", mutate=mutate)
    assert isinstance(exc, OSError) and exc.errno == 28
    assert spool._quarantined
    assert tile_dir.exists() and (tile_dir / "foreign.bin").exists()
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert tile_dir.exists() and (tile_dir / "foreign.bin").exists()


def test_first_npy_failure_renamed_aside_recreated_empty_quarantined(tmp_path):
    """If the tile dir is renamed aside and a NEW empty directory is created at
    the same path during the first-NPY failure, the foreign recreated directory
    is preserved + quarantined (never rmdir'd)."""
    moved = tmp_path / "moved-tile"

    def mutate(tile_dir):
        tile_dir.rename(moved)
        tile_dir.mkdir()  # recreated empty dir at the same path

    spool, tile_dir, images_path, exc = _open_windowed_fail_first(
        tmp_path, "f3-renamed", mutate=mutate)
    assert isinstance(exc, OSError) and exc.errno == 28
    assert spool._quarantined
    assert tile_dir.exists()   # the foreign recreated empty dir preserved
    assert moved.is_dir()      # the original (renamed-aside) dir preserved
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert tile_dir.exists() and moved.is_dir()


def test_first_npy_failure_inspection_error_quarantined(tmp_path, monkeypatch):
    """An inspection error on the tile dir during the first-NPY failure is
    uncertainty -> preserve + quarantine, never blindly rmdir."""
    spool = zext.ExternalSpool(zext.ExternalSpoolSpec(
        root=tmp_path, n_frames=_N, height=_H, width=_W, channels=_C, halo_px=0,
        cell_id="cell", attempt_id="f3-inspect",
    ))
    tile_dir = spool._tile_dir(0, 0)
    orig = zext._npy_create_full_file

    def fail_first(path, shape, dtype):
        if Path(path).name == zext.IMAGES_NAME:
            raise OSError(28, "No space left on device")
        return orig(path, shape, dtype)

    real_lstat = os.lstat

    def fail_lstat(path):
        if Path(path) == tile_dir:
            raise OSError(5, "simulated inspection error")
        return real_lstat(path)

    exc = None
    with patch.object(zext, "_npy_create_full_file", fail_first), \
         patch("os.lstat", fail_lstat):
        try:
            spool.open_tile_writer(
                0, _H, 0, _W, halo_px=0, n_frames=_N, channels=_C,
                write_window_bytes=_WINDOW_BYTES,
            )
        except BaseException as e:
            exc = e
    assert isinstance(exc, OSError) and exc.errno == 28
    assert spool._quarantined
    assert tile_dir.exists()
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert tile_dir.exists()