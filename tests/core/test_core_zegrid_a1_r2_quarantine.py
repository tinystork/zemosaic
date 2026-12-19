"""ZM-RAM-01 W2 R2a — payload-integrity quarantine (isolated failure contract).

Target: :mod:`zemosaic.core.zegrid.external_stream`
``run_cell_prepare_once_external`` must route an
``ExternalPayloadIntegrityError(ExternalSpoolCorruptError)`` (raised during the
reduction of a spooled extent, e.g. a payload-integrity divergence in verified
mode) into a distinct quarantine:

* immediately mark the spool quarantined and the local runtime state
  (diagnostics failed / quarantined / failure_type, retained attempt or tile);
* PRESERVE the whole attempt and its files — never call cleanup, and a direct
  ``spool.cleanup()`` must refuse; no tile of the touched block is committed;
* write an EXCLUSIVE ``QUARANTINED.json`` marker (schema
  ``zemosaic-a1-quarantine-v1``, reason ``payload_integrity_mismatch``) that
  never follows or replaces an existing entry (even a broken symlink) and never
  clobbers a third-party file; on marker failure (e.g. ENOSPC) the in-process
  quarantine still holds, a non-persistence diagnostic is recorded, and the
  primary exception is never masked;
* the ORIGINAL exception is re-raised unchanged (``is``); prior durable
  checkpoints and the rejection sink are untouched; the error is NOT GPU
  retryable (no GPU fallback classification) and no false ``drain_incomplete``
  is set; ordinary (non-payload-integrity) errors are NOT reclassified.

No hash code, no new option/activation, no science/format/Resume/preparation
change. The red gate is a real injection (route2.py block-3 style), not a
missing-import failure: ``cls`` resolves to ``ExternalPayloadIntegrityError``
once present, else a local ``ExternalSpoolCorruptError`` subclass.
"""

from __future__ import annotations

import errno as _errno
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from zemosaic.core.zegrid import external_stream as zext
from zemosaic.core.canonical_engine import CanonicalStackRequest
from zemosaic.core.canonical_streaming import FixedNormalization
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.rejection_sink import BoundedCountingRejectionSink

QUARANTINE_NAME = zext.QUARANTINE_MARKER_NAME


class _Injected(zext.ExternalSpoolCorruptError):
    """Fallback used only before ExternalPayloadIntegrityError exists."""


def _integrity_cls():
    return getattr(zext, "ExternalPayloadIntegrityError", _Injected)


def _make_symlink(link: Path, target):
    """Create a symlink ``link`` -> ``target``, skipping narrowly ONLY on a
    recognised inability to CREATE the link (no ``os.symlink``,
    ``NotImplementedError``, ``PermissionError``/``EACCES``/``EPERM``, Windows
    ``winerror == 1314``, ``ENOSYS``/``ENOTSUP``). Re-raises any other error so
    a real product defect is never masked."""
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


# ---------------------------------------------------------------------------
# Deterministic synthetic provider (mirrors W1 helpers; route2 geometry)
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


def _request(n, *, rejection="kappa_sigma", combine="mean"):
    return CanonicalStackRequest(
        images=[None] * n,
        geometric_support=[None] * n,
        normalization="none",
        weighting="none",
        rejection=rejection,
        combine=combine,
        taper="none",
        taper_px=1.0,
        taper_floor=0.0,
        backend="cpu",
        equalize_rgb=False,
        max_iters=2,
    )


def _resources(h, w):
    return {
        "schema": zext.PREPARE_ONCE_RESOURCE_CONTRACT_SCHEMA,
        "source_hw": [int(h), int(w)],
        "source_roi_hw": [int(h), int(w)],
        "provider_cache_bytes": 0,
        "producer_cache_bytes": 0,
    }


def _cp_hashes(cp: Path) -> dict:
    return {
        str(f): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in Path(cp).rglob("*")
        if f.is_file()
    }


def _run_with_integrity_injection(
    tmp_path,
    attempt_id,
    *,
    inject_count=3,
    marker_factory=None,
    capture_spool=False,
):
    """Replicate route2.py: inject an ExternalPayloadIntegrityError on the
    ``inject_count``-th reduce_spooled_extent_block call.

    ``marker_factory(attempt_dir)`` (optional) pre-places something at
    QUARANTINED.json before the run (to test existing / broken-symlink cases).
    Returns a dict of observations.
    """
    n, h, w, c = 8, 128, 192, 1
    root = Path(tmp_path)
    spool_root = root / "attempts"
    spool_root.mkdir(parents=True, exist_ok=True)
    cp = root / "cp"
    sink = BoundedCountingRejectionSink((n, h, w, c))
    old = zext.reduce_spooled_extent_block
    count = []
    obs = {"sink_cp": None, "cp_before": None, "err": None}
    captured = []

    cls = _integrity_cls()
    err = cls("third block payload mismatch")

    orig_init = zext.ExternalSpool.__init__

    def patched_init(self, spec, *a, **kw):
        orig_init(self, spec, *a, **kw)
        if getattr(spec, "attempt_id", None) == attempt_id:
            if marker_factory is not None:
                marker_factory(Path(self.attempt_dir))
            if capture_spool:
                captured.append(self)

    def reduce(*a, **kw):
        count.append(1)
        if len(count) == inject_count:
            obs["sink_cp"] = sink.checkpoint()
            obs["cp_before"] = _cp_hashes(cp)
            raise err
        return old(*a, **kw)

    info = {}
    stats = {}
    with patch.object(zext, "reduce_spooled_extent_block", reduce), \
         patch.object(zext.ExternalSpool, "__init__", patched_init):
        try:
            zext.run_cell_prepare_once_external(
                _make_provider(n, h, w, c),
                _request(n, rejection="kappa_sigma", combine="mean"),
                spool_root=spool_root,
                column_batch=64,
                reduction_block=(64, 64),
                preparation_resources=_resources(h, w),
                fixed=_varying_fixed(n, c, seed=67),
                ram_budget_bytes=2 ** 31,
                free_disk_bytes=2 ** 31,
                cell_id="cell",
                attempt_id=attempt_id,
                checkpoint_root=str(cp),
                checkpoint_run_id="run-1",
                checkpoint_source_digest="c" * 64,
                checkpoint_tile_size=64,
                checkpoint_column_batch=64,
                checkpoint_policy="recompute_corrupt",
                write_window_bytes=2 ** 20,
                prepare_once_out=info,
                checkpoint_out=stats,
                rejection_sink=sink,
            )
        except cls as e:
            obs["err"] = e
        else:
            raise AssertionError("ExternalPayloadIntegrityError not raised")

    npys = list(spool_root.rglob("*.npy"))
    markers = list(spool_root.rglob(QUARANTINE_NAME))
    attempt_dir = spool_root / "cell" / attempt_id
    obs.update({
        "info": info,
        "stats": stats,
        "sink": sink,
        "count": count,
        "npys": npys,
        "markers": markers,
        "attempt_dir": attempt_dir,
        "spool_root": spool_root,
        "cp": cp,
        "captured": captured,
        "err_orig": err,
    })
    return obs


# ---------------------------------------------------------------------------
# R2a — main quarantine contract (red gate: real injection)
# ---------------------------------------------------------------------------

def test_payload_integrity_quarantines_and_preserves(tmp_path):
    """Injecting ExternalPayloadIntegrityError at the 3rd reduce block must
    quarantine the spool, preserve both NPY files, write exactly one
    payload_integrity_mismatch marker, keep prior checkpoints and the sink
    intact, and re-raise the exact original exception."""
    obs = _run_with_integrity_injection(tmp_path, "injected")
    cls = _integrity_cls()

    # The propagated exception is the identical object that was raised.
    assert obs["err"] is obs["err_orig"]

    # Quarantined diagnostic set.
    assert obs["info"].get("quarantined") is True
    assert obs["info"].get("failed") is True
    assert obs["info"].get("failure_type") == cls.__name__

    # Both NPY files of the touched tile preserved.
    assert len(obs["npys"]) == 2

    # Exactly one exclusive marker with the payload_integrity_mismatch reason.
    assert len(obs["markers"]) == 1
    marker = json.loads(obs["markers"][0].read_text(encoding="utf-8"))
    assert marker["reason"] == "payload_integrity_mismatch"
    assert marker["schema"] == "zemosaic-a1-quarantine-v1"
    assert marker["cell_id"] == "cell"
    assert marker["attempt_id"] == "injected"
    assert isinstance(marker.get("created_unix_ns"), int)

    # Prior durable checkpoints (2 saved) and the sink are untouched.
    assert obs["stats"].get("saved_tiles") == 2
    assert obs["sink"].checkpoint() == obs["sink_cp"]
    end = _cp_hashes(obs["cp"])
    diff = [
        Path(k).relative_to(obs["cp"]).as_posix()
        for k in (set(obs["cp_before"]) | set(end))
        if obs["cp_before"].get(k) != end.get(k)
    ]
    assert not any("tiles/" in f or f.endswith("checkpoint.json") for f in diff)

    # No false drain_incomplete.
    assert not obs["info"]["producer_runtime"].get("drain_incomplete")


def test_payload_integrity_cleanup_refused_and_scan_keeps(tmp_path):
    """After the payload-integrity quarantine: direct spool.cleanup() refuses;
    the root scanner keeps the marked attempt; a sister attempt of the same
    cell under this root is refused."""
    obs = _run_with_integrity_injection(tmp_path, "cleanup", capture_spool=True)
    assert obs["captured"], "run must construct the spool"
    spool = obs["captured"][0]
    assert spool._quarantined

    # Direct cleanup is refused.
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        spool.cleanup()
    assert obs["attempt_dir"].exists()

    # The scanner preserves a quarantined attempt.
    rep = zext.discard_stale_for_cell(obs["spool_root"], "cell")
    assert rep.get("quarantine_preserved", 0) >= 1
    assert obs["attempt_dir"].exists()

    # A sister attempt of the same cell under this root is refused.
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        zext.ExternalSpool(zext.ExternalSpoolSpec(
            root=obs["spool_root"], n_frames=8, height=128, width=192,
            channels=1, halo_px=0, cell_id="cell", attempt_id="sister",
        ))


def test_payload_integrity_not_gpu_retryable_and_exact_count(tmp_path):
    """The payload-integrity error is NOT classified as a GPU runtime error
    (no GPU fallback retry) and the reduction is interrupted at the injected
    call."""
    obs = _run_with_integrity_injection(tmp_path, "nogpu")
    assert len(obs["count"]) == 3  # interrupted at the injected block
    assert obs["info"].get("failure_type") == _integrity_cls().__name__
    # No GPU fallback entry was produced by this error.
    assert obs["info"].get("producer_runtime", {}).get("drain_incomplete") is not True
    # Directly on the REAL class: it must never be classified GPU-retryable.
    err = _integrity_cls()("direct gpu classification probe")
    assert not zext.is_gpu_runtime_error(err)


def test_payload_integrity_marker_existing_not_overwritten(tmp_path):
    """If a QUARANTINED.json already exists, the payload-integrity marker is
    NOT overwritten; the existing content is preserved and the in-process
    quarantine still holds."""
    pre = b'{"schema":"third-party","note":"keep me"}'

    def marker_factory(attempt_dir):
        (attempt_dir / QUARANTINE_NAME).write_bytes(pre)

    obs = _run_with_integrity_injection(
        tmp_path, "existing", marker_factory=marker_factory)
    assert len(obs["markers"]) == 1
    assert (obs["attempt_dir"] / QUARANTINE_NAME).read_bytes() == pre
    assert obs["info"].get("quarantined") is True
    # We could not write OUR marker (the path was occupied); the existing
    # third-party marker is preserved and reported as NOT persisted.
    assert obs["info"].get("quarantine_marker_persisted") is False
    assert len(obs["npys"]) == 2


def test_payload_integrity_marker_dangling_symlink_not_followed(tmp_path):
    """A dangling symlink at QUARANTINED.json is not followed and not
    overwritten; its absent target is never created, and the in-process
    quarantine still holds."""
    def marker_factory(attempt_dir):
        target = attempt_dir / "broken-target.json"
        _make_symlink(attempt_dir / QUARANTINE_NAME, target)  # dangling

    obs = _run_with_integrity_injection(
        tmp_path, "brokenlink", marker_factory=marker_factory)
    marker_path = obs["attempt_dir"] / QUARANTINE_NAME
    assert marker_path.is_symlink()
    assert not (obs["attempt_dir"] / "broken-target.json").exists()
    assert obs["info"].get("quarantined") is True
    # The broken-symlink marker was NOT overwritten (we could not write OUR
    # marker), yet the in-process quarantine and the file protection hold.
    assert obs["info"].get("quarantine_marker_persisted") is False
    assert len(obs["npys"]) == 2


def test_payload_integrity_marker_enospc_non_persist_diagnostic(tmp_path):
    """When the marker cannot be persisted (ENOSPC), the in-process quarantine
    still holds, a non-persistence diagnostic is recorded, the primary
    exception is not masked, and the attempt/files are still preserved."""
    real_open = open
    seen = {"n": 0}

    def failing_open(path, mode="r", *a, **kw):
        p = Path(path)
        if mode == "xb" and p.name == QUARANTINE_NAME and seen["n"] == 0:
            seen["n"] += 1
            raise OSError(28, "No space left on device")
        return real_open(path, mode, *a, **kw)

    cls = _integrity_cls()
    n, h, w, c = 8, 128, 192, 1
    root = Path(tmp_path)
    spool_root = root / "attempts"
    spool_root.mkdir(parents=True, exist_ok=True)
    cp = root / "cp"
    sink = BoundedCountingRejectionSink((n, h, w, c))
    old = zext.reduce_spooled_extent_block
    count = []
    err = cls("block payload mismatch enospc")
    info = {}
    stats = {}

    def reduce(*a, **k):
        count.append(1)
        if len(count) == 3:
            raise err
        return old(*a, **k)

    with patch.object(zext, "reduce_spooled_extent_block", reduce), \
         patch("builtins.open", failing_open):
        try:
            zext.run_cell_prepare_once_external(
                _make_provider(n, h, w, c),
                _request(n, rejection="kappa_sigma", combine="mean"),
                spool_root=spool_root, column_batch=64,
                reduction_block=(64, 64),
                preparation_resources=_resources(h, w),
                fixed=_varying_fixed(n, c, seed=67),
                ram_budget_bytes=2 ** 31, free_disk_bytes=2 ** 31,
                cell_id="cell", attempt_id="enospc",
                checkpoint_root=str(cp), checkpoint_run_id="run-1",
                checkpoint_source_digest="c" * 64, checkpoint_tile_size=64,
                checkpoint_column_batch=64, checkpoint_policy="recompute_corrupt",
                write_window_bytes=2 ** 20, prepare_once_out=info,
                checkpoint_out=stats, rejection_sink=sink,
            )
        except cls as e:
            assert e is err
        else:
            raise AssertionError("ExternalPayloadIntegrityError not raised")

    # Marker write was attempted and failed (ENOSPC injected).
    assert seen["n"] == 1
    # In-process quarantine holds; no durable marker written.
    assert info.get("quarantined") is True
    assert not (spool_root / "cell" / "enospc" / QUARANTINE_NAME).exists()
    assert info["producer_runtime"].get("quarantine_marker_persisted") is False
    # Files preserved.
    assert len(list(spool_root.rglob("*.npy"))) == 2


def test_payload_integrity_ordinary_error_not_misclassified(tmp_path):
    """An ordinary ExternalSpoolCorruptError is NOT reclassified as a
    payload-integrity quarantine (no payload_integrity_mismatch marker, no
    payload quarantine diagnostic)."""
    n, h, w, c = 8, 128, 192, 1
    root = Path(tmp_path)
    spool_root = root / "attempts"
    spool_root.mkdir(parents=True, exist_ok=True)
    cp = root / "cp"
    sink = BoundedCountingRejectionSink((n, h, w, c))
    old = zext.reduce_spooled_extent_block
    count = []
    err = zext.ExternalSpoolCorruptError("ordinary corruption")
    info = {}
    stats = {}

    def reduce(*a, **k):
        count.append(1)
        if len(count) == 3:
            raise err
        return old(*a, **k)

    with patch.object(zext, "reduce_spooled_extent_block", reduce):
        try:
            zext.run_cell_prepare_once_external(
                _make_provider(n, h, w, c),
                _request(n, rejection="kappa_sigma", combine="mean"),
                spool_root=spool_root, column_batch=64,
                reduction_block=(64, 64),
                preparation_resources=_resources(h, w),
                fixed=_varying_fixed(n, c, seed=67),
                ram_budget_bytes=2 ** 31, free_disk_bytes=2 ** 31,
                cell_id="cell", attempt_id="ordinary",
                checkpoint_root=str(cp), checkpoint_run_id="run-1",
                checkpoint_source_digest="c" * 64, checkpoint_tile_size=64,
                checkpoint_column_batch=64, checkpoint_policy="recompute_corrupt",
                write_window_bytes=2 ** 20, prepare_once_out=info,
                checkpoint_out=stats, rejection_sink=sink,
            )
        except zext.ExternalSpoolCorruptError as e:
            assert e is err
        else:
            raise AssertionError("ExternalSpoolCorruptError not raised")

    # No payload-integrity marker was written.
    markers = list(spool_root.rglob(QUARANTINE_NAME))
    reasons = []
    for m in markers:
        try:
            reasons.append(json.loads(m.read_text(encoding="utf-8")).get("reason"))
        except Exception:  # noqa: BLE001
            reasons.append(None)
    assert "payload_integrity_mismatch" not in reasons
    # Not flagged as payload-integrity quarantine.
    assert info.get("quarantined") is not True or info.get("failure_type") != "ExternalPayloadIntegrityError"


# ---------------------------------------------------------------------------
# Blocker-1 regressions: marker-presence must protect even a broken symlink /
# third-party marker / inspection uncertainty across scan, sister attempt and
# direct cleanup.
# ---------------------------------------------------------------------------

def test_payload_integrity_scan_keeps_broken_link_attempt(tmp_path):
    """A broken-symlink QUARANTINED.json must still protect the attempt: the
    scanner keeps it (quarantine_preserved, never discarded), the NPY files
    and the link survive, the absent target is never created, and a sister
    attempt of the same cell is refused."""
    def marker_factory(attempt_dir):
        target = attempt_dir / "broken-target.json"
        _make_symlink(attempt_dir / QUARANTINE_NAME, target)  # dangling

    obs = _run_with_integrity_injection(
        tmp_path, "scan-link", marker_factory=marker_factory)
    marker_path = obs["attempt_dir"] / QUARANTINE_NAME
    target = obs["attempt_dir"] / "broken-target.json"

    rep = zext.discard_stale_for_cell(obs["spool_root"], "cell")
    assert rep.get("discarded_stale", 0) == 0
    assert rep.get("quarantine_preserved", 0) >= 1
    assert obs["attempt_dir"].exists()
    assert len(obs["npys"]) == 2
    assert marker_path.is_symlink()
    assert not target.exists()  # absent target never created

    # Sister attempt of the same cell under this root is refused.
    with pytest.raises(zext.ExternalSpoolLiveOwnerError):
        zext.ExternalSpool(zext.ExternalSpoolSpec(
            root=obs["spool_root"], n_frames=8, height=128, width=192,
            channels=1, halo_px=0, cell_id="cell", attempt_id="sister",
        ))


def test_payload_integrity_scan_keeps_third_party_marker_attempt(tmp_path):
    """A third-party QUARANTINED.json file also protects the attempt at scan
    (never discarded); the foreign marker is preserved byte-for-byte."""
    pre = b"not a quarantine marker"

    def marker_factory(attempt_dir):
        (attempt_dir / QUARANTINE_NAME).write_bytes(pre)

    obs = _run_with_integrity_injection(
        tmp_path, "scan-third", marker_factory=marker_factory)
    marker_path = obs["attempt_dir"] / QUARANTINE_NAME

    rep = zext.discard_stale_for_cell(obs["spool_root"], "cell")
    assert rep.get("discarded_stale", 0) == 0
    assert rep.get("quarantine_preserved", 0) >= 1
    assert obs["attempt_dir"].exists()
    assert marker_path.read_bytes() == pre  # foreign marker untouched
    assert len(obs["npys"]) == 2


def test_payload_integrity_marker_inspection_error_protects(tmp_path):
    """An inspection error on the QUARANTINED.json path is uncertainty: the
    marker is treated as present (protect), so the scanner keeps the attempt
    instead of discarding it."""
    obs = _run_with_integrity_injection(tmp_path, "scan-inspect")
    marker_path = obs["attempt_dir"] / QUARANTINE_NAME
    # Our normal run wrote a real marker; simulate an inspection error on it.
    real_lstat = os.lstat

    def fail_lstat(path):
        if Path(path) == marker_path:
            raise OSError(5, "simulated marker inspection error")
        return real_lstat(path)

    with patch("os.lstat", fail_lstat):
        rep = zext.discard_stale_for_cell(obs["spool_root"], "cell")
        assert rep.get("discarded_stale", 0) == 0
        assert rep.get("quarantine_preserved", 0) >= 1
    assert obs["attempt_dir"].exists()
    assert len(obs["npys"]) == 2


def test_payload_integrity_marker_persisted_diagnostic_matrix(tmp_path):
    """quarantine_marker_persisted is a truthful write-success diagnostic:
    True when our marker is written (normal), False when the path is occupied
    (third-party/broken link) or the write fails (ENOSPC)."""
    # Normal: our marker written -> persisted True.
    obs = _run_with_integrity_injection(tmp_path / "diag1", "diag-normal")
    assert obs["info"].get("quarantine_marker_persisted") is True
    assert (obs["attempt_dir"] / QUARANTINE_NAME).exists()

    # Third-party occupied path -> persisted False (not our write).
    def marker_factory(attempt_dir):
        (attempt_dir / QUARANTINE_NAME).write_bytes(b"third party")
    obs2 = _run_with_integrity_injection(
        tmp_path / "diag2", "diag-third", marker_factory=marker_factory)
    assert obs2["info"].get("quarantine_marker_persisted") is False


# ---------------------------------------------------------------------------
# F1 (nono r4): a clock / serialization / logging failure inside the marker
# helper must NEVER mask the primary ExternalPayloadIntegrityError.
# ---------------------------------------------------------------------------

def test_payload_integrity_marker_clock_failure_preserves_primary(tmp_path):
    """If time.time_ns() (used to build the marker) fails, the marker is
    reported non-persisted, the in-process quarantine holds, the original
    exception is re-raised unchanged (is), and the attempt/NPY/CPs are
    preserved."""
    real_write = zext._try_write_payload_quarantine_marker

    def patched_write(spool, retained_tile_dir=None):
        with patch.object(
            zext.time, "time_ns",
            side_effect=RuntimeError("injected clock failure"),
        ):
            return real_write(spool, retained_tile_dir)

    with patch.object(
        zext, "_try_write_payload_quarantine_marker", patched_write
    ):
        obs = _run_with_integrity_injection(tmp_path / "clock", "probe-clock")

    # Primary exception identity preserved; diagnostic truthful.
    assert obs["err"] is obs["err_orig"]
    assert obs["info"].get("quarantined") is True
    assert obs["info"].get("quarantine_marker_persisted") is False
    assert obs["info"].get("retained_attempt_dir") == str(obs["attempt_dir"])
    # No marker was (successfully) written by us.
    assert not (obs["attempt_dir"] / QUARANTINE_NAME).exists()
    # Files and prior CPs preserved.
    assert len(obs["npys"]) == 2
    assert obs["stats"].get("saved_tiles") == 2


def test_payload_integrity_marker_logger_warning_failure_preserves_primary(tmp_path):
    """If the diagnostic logging warning itself raises while the marker path
    is occupied (FileExistsError), the marker is reported non-persisted, the
    original exception is re-raised unchanged (is), and the attempt/NPY/CPs are
    preserved."""
    real_write = zext._try_write_payload_quarantine_marker

    def occupy(attempt_dir):
        (attempt_dir / QUARANTINE_NAME).write_bytes(b"keep")

    def patched_write(spool, retained_tile_dir=None):
        logger = zext.logging.getLogger(zext.__name__)
        with patch.object(
            logger, "warning",
            side_effect=RuntimeError("injected logger failure"),
        ):
            return real_write(spool, retained_tile_dir)

    with patch.object(
        zext, "_try_write_payload_quarantine_marker", patched_write
    ):
        obs = _run_with_integrity_injection(
            tmp_path / "warn", "probe-warn", marker_factory=occupy)

    # Primary exception identity preserved; diagnostic truthful.
    assert obs["err"] is obs["err_orig"]
    assert obs["info"].get("quarantined") is True
    assert obs["info"].get("quarantine_marker_persisted") is False
    # The occupying marker file is preserved byte-for-byte (never overwritten).
    assert (obs["attempt_dir"] / QUARANTINE_NAME).read_bytes() == b"keep"
    assert len(obs["npys"]) == 2
    assert obs["stats"].get("saved_tiles") == 2