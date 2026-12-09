"""ZM-WCS-REUSE-R3 — local-Windows/NTFS transport port of the coord ledger.

These tests run on LINUX and exercise the ABSTRACTED logic only: the trusted
local-volume gate, the Windows lock transport's behaviour, portable offset I/O
(``os.pread``/``os.pwrite`` do not exist on Windows), transient atomic-rename
retry, and bounded cleanup retry. They are **not** a Windows qualification.
Only the ready-to-run artifact executed on a real local NTFS volume with
Windows CPython can qualify the Windows transport; until then the Windows
runtime gate stays BLOCKED and the prototype stays default OFF.

What is deliberately NOT re-tested here (unchanged R2 semantics, still covered
by ``test_core_photo_coord_reuse.py``): exact WCS identity, bitwise gauge
parity on the CPU route, GPU refusal, aggregate budget across real processes,
MAC/schema/held accounting, single-refund state machine.
"""

from __future__ import annotations

import errno
import hashlib
import os
import sys
import threading
import time

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import coord_reuse as zcr  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _disarm():
    zcr.shutdown(None)
    yield
    zcr.shutdown(None)


def _request(root, **kw):
    kw.setdefault("max_scratch_bytes", 4 << 20)
    kw.setdefault("free_space_margin_bytes", 16 << 20)
    return zcr.CoordReuseRequest(enabled=True, scratch_root=str(root), **kw)


def _start(tmp_path, out_shape=(16, 32), **kw):
    req = _request(tmp_path, **kw)
    plan = zcr.plan_coord_reuse(req, entry_bytes=[zcr.entry_bytes_for(out_shape)])
    assert plan.enabled, plan.reason
    payload, why = zcr.begin(plan)
    assert payload is not None, why
    return plan, payload


def _key(tag="k1"):
    return hashlib.sha256(tag.encode()).hexdigest()


def _arrays(n=512, seed=3):
    rng = np.random.default_rng(seed)
    coords = rng.normal(0.0, 100.0, size=(2, n)).astype(np.float64)
    coords[0, 0] = np.nan
    coords[1, 1] = np.inf
    reset = rng.random(n) < 0.1
    return coords, reset


# ---------------------------------------------------------------------------
# fakes for the Windows lock transport (pure logic, no Win32 API)
# ---------------------------------------------------------------------------
class _FakeMsvcrt:
    LK_NBLCK = 1
    LK_UNLCK = 2

    def __init__(self, busy_times=0, error=None):
        self.busy_times = int(busy_times)
        self.error = error
        self.calls = []

    def locking(self, fd, mode, nbytes):
        self.calls.append((int(fd), int(mode), int(nbytes)))
        if mode == self.LK_UNLCK:
            return None
        if self.busy_times > 0:
            self.busy_times -= 1
            raise OSError(errno.EACCES, "locked")
        if self.error is not None:
            raise self.error
        return None


class _RecordingLock:
    name = "recording"

    def __init__(self, state="ok"):
        self.state = state
        self.acquires = []
        self.releases = []

    def acquire(self, fd):
        self.acquires.append(int(fd))
        return self.state

    def release(self, fd):
        self.releases.append(int(fd))


class _SharedThreadLock:
    """One shared exclusive lock, as two OS writers would share one file."""

    name = "shared-thread"

    def __init__(self):
        self._mu = threading.Lock()
        self._owned = set()

    def acquire(self, fd):
        if self._mu.acquire(blocking=False):
            self._owned.add(int(fd))
            return "ok"
        return "busy"

    def release(self, fd):
        fd = int(fd)
        if fd in self._owned:
            self._owned.discard(fd)
            self._mu.release()


# ---------------------------------------------------------------------------
# 1. trusted local-volume gate
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "volume,drive_type,filesystem,info_ok,ok,reason",
    [
        (r"C:\\", 3, "NTFS", True, True, "ntfs"),
        (r"C:\\", 3, "ntfs", True, True, "ntfs"),
        (r"C:\\", 4, "NTFS", True, False, "network_volume"),
        (r"C:\\", 2, "FAT32", True, False, "removable_volume"),
        (r"C:\\", 5, "CDFS", True, False, "cdrom_volume"),
        (r"C:\\", 3, "exFAT", True, False, "filesystem_not_qualified"),
        (r"C:\\", 3, "ReFS", True, False, "filesystem_not_qualified"),
        (r"C:\\", 3, None, False, False, "volume_info_unavailable"),
        ("\\\\srv\\share", 4, "NTFS", True, False, "network_path"),
        (r"C:\\", 99, "NTFS", True, False, "unknown_drive_type"),
    ],
)
def test_windows_volume_accepts_only_local_ntfs(
    volume, drive_type, filesystem, info_ok, ok, reason
):
    got_ok, got_reason, got_fs = zcr._qualify_windows_volume(
        volume, drive_type, filesystem, info_ok
    )
    assert got_ok is ok
    assert got_reason == reason
    if ok:
        assert got_fs == "NTFS"


@pytest.mark.parametrize(
    "fstype,ok,reason",
    [
        ("ext4", True, "ext4"),
        ("xfs", True, "xfs"),
        ("tmpfs", True, "tmpfs"),
        ("overlay", True, "overlay"),
        ("apfs", True, "apfs"),
        ("nfs4", False, "network_filesystem"),
        ("cifs", False, "network_filesystem"),
        ("sshfs", False, "network_filesystem"),
        ("fuse.sshfs", False, "network_filesystem"),
        ("fuseblk", False, "filesystem_not_qualified"),
        ("9p", False, "network_filesystem"),
        ("weirdfs", False, "filesystem_not_qualified"),
        (None, False, "filesystem_unknown"),
    ],
)
def test_posix_fstype_gate_refuses_remote_and_unknown(fstype, ok, reason):
    assert zcr._qualify_posix_fstype(fstype) == (ok, reason)


def test_posix_mount_lookup_uses_the_longest_prefix():
    mounts = [
        ("/", "ext4"),
        ("/mnt/nas", "nfs4"),
        ("/mnt/nas/local", "xfs"),
    ]
    assert zcr._posix_fstype_for("/mnt/nas/run", mounts) == ("nfs4", "/mnt/nas")
    assert zcr._posix_fstype_for("/mnt/nas/local/x", mounts) == (
        "xfs", "/mnt/nas/local"
    )
    assert zcr._posix_fstype_for("/mnt/nasx", mounts) == ("ext4", "")
    assert zcr._posix_fstype_for("/", mounts) == ("ext4", "")


def test_scratch_location_refuses_a_network_mount(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    mounts = [(str(tmp_path), "nfs4"), ("/", "ext4")]
    ok, reason, fs = zcr.scratch_location_qualified(
        str(run / "scratch"), mounts=mounts
    )
    assert (ok, reason, fs) == (False, "network_filesystem", "nfs4")
    ok, reason, fs = zcr.scratch_location_qualified("/tmp", mounts=mounts)
    assert ok is True and fs == "ext4"


def test_scratch_location_with_an_empty_mount_table_refuses():
    ok, reason, fs = zcr.scratch_location_qualified("/tmp/x", mounts=[])
    assert (ok, reason, fs) == (False, "filesystem_unknown", None)


def test_plan_refuses_an_unqualified_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        zcr, "scratch_location_qualified",
        lambda *a, **k: (False, "network_path", None),
    )
    req = _request(tmp_path)
    plan = zcr.plan_coord_reuse(req, entry_bytes=[zcr.entry_bytes_for((16, 32))])
    assert plan.enabled is False
    assert plan.reason == "network_path"
    assert list(tmp_path.iterdir()) == []


def test_begin_rechecks_the_volume_gate(tmp_path, monkeypatch):
    req = _request(tmp_path)
    plan = zcr.plan_coord_reuse(req, entry_bytes=[zcr.entry_bytes_for((16, 32))])
    assert plan.enabled
    monkeypatch.setattr(
        zcr, "scratch_location_qualified",
        lambda *a, **k: (False, "filesystem_not_qualified", None),
    )
    payload, why = zcr.begin(plan)
    assert payload is None
    assert why == "filesystem_not_qualified"
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# 2. lock transports
# ---------------------------------------------------------------------------
def test_windows_lock_seeks_to_zero_retries_busy_and_unlocks(tmp_path):
    fake = _FakeMsvcrt(busy_times=2)
    lock = zcr._WindowsFileLock(module=fake)
    fd = os.open(str(tmp_path / "lock"), os.O_RDWR | os.O_CREAT)
    try:
        # ``acquire`` is ONE attempt; the bounded retry loop lives in
        # ``_Ledger._locked`` (exercised below).
        assert lock.acquire(fd) == "busy"
        assert lock.acquire(fd) == "busy"
        assert lock.acquire(fd) == "ok"
        # two busy attempts then success, always one byte from offset 0
        assert [c[1] for c in fake.calls] == [fake.LK_NBLCK] * 3
        assert all(c[2] == 1 for c in fake.calls)
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0
        lock.release(fd)
        assert fake.calls[-1][1] == fake.LK_UNLCK
    finally:
        os.close(fd)


def test_windows_lock_maps_contention_and_hard_errors(tmp_path):
    fd = os.open(str(tmp_path / "lock"), os.O_RDWR | os.O_CREAT)
    try:
        busy = zcr._WindowsFileLock(module=_FakeMsvcrt(
            busy_times=1, error=OSError(errno.EDEADLK, "deadlock")
        ))
        # LK_NBLCK success path is not reached: busy first, then EDEADLK
        assert busy.acquire(fd) == "busy"
        assert busy.acquire(fd) == "busy"
        hard = zcr._WindowsFileLock(module=_FakeMsvcrt(
            error=OSError(errno.EIO, "device error")
        ))
        assert hard.acquire(fd) == "error"
        assert zcr._WindowsFileLock(module=False).acquire(fd) == "error"
    finally:
        os.close(fd)


def test_posix_lock_uses_non_blocking_flock_and_unlocks():
    class _FakeFcntl:
        LOCK_EX = 2
        LOCK_NB = 4
        LOCK_UN = 8

        def __init__(self):
            self.calls = []

        def flock(self, fd, op):
            self.calls.append(op)
            if self.calls == [self.LOCK_EX | self.LOCK_NB]:
                raise BlockingIOError(errno.EAGAIN, "busy")

    fake = _FakeFcntl()
    lock = zcr._PosixFileLock(module=fake)
    assert lock.acquire(0) == "busy"
    assert lock.acquire(0) == "ok"          # second call succeeds
    assert fake.calls[0] == fake.LOCK_EX | fake.LOCK_NB
    lock.release(0)
    assert fake.calls[-1] == fake.LOCK_UN


def test_ledger_lock_timeout_fails_closed(tmp_path):
    path = tmp_path / "ledger"
    zcr._Ledger.create(str(path), 1000, "tok")
    before = path.read_bytes()
    led = zcr._Ledger(
        str(path), 1000, "tok",
        lock_backend=_RecordingLock(state="busy"), lock_timeout_s=0.02,
    )
    assert led.reserve(10) == "ledger"
    assert led.damaged is True
    assert led.damage_reason == "lock_timeout"
    assert path.read_bytes() == before


def test_ledger_lock_error_fails_closed(tmp_path):
    path = tmp_path / "ledger"
    zcr._Ledger.create(str(path), 1000, "tok")
    led = zcr._Ledger(
        str(path), 1000, "tok", lock_backend=_RecordingLock(state="error")
    )
    assert led.reserve(10) == "ledger"
    assert led.damage_reason == "lock_error"


def test_ledger_without_a_transport_fails_closed(tmp_path, monkeypatch):
    path = tmp_path / "ledger"
    zcr._Ledger.create(str(path), 1000, "tok")
    monkeypatch.setattr(zcr, "_lock_backend", lambda: None)
    led = zcr._Ledger(str(path), 1000, "tok")
    assert led.reserve(10) == "ledger"
    assert led.damage_reason == "no_lock_backend"


def test_each_operation_opens_and_closes_its_own_descriptor(tmp_path):
    path = tmp_path / "ledger"
    zcr._Ledger.create(str(path), 1000, "tok")
    rec = _RecordingLock()
    led = zcr._Ledger(str(path), 1000, "tok", lock_backend=rec)
    assert led.reserve(10) == "ok"
    first = rec.acquires[-1]
    with pytest.raises(OSError):
        os.fstat(first)          # closed before the next operation begins
    assert led.reserve(10) == "ok"
    second = rec.acquires[-1]
    with pytest.raises(OSError):
        os.fstat(second)
    assert len(rec.acquires) == len(rec.releases) == 2


def test_lock_is_released_when_the_critical_section_raises(tmp_path):
    path = tmp_path / "ledger"
    zcr._Ledger.create(str(path), 1000, "tok")
    rec = _RecordingLock()
    led = zcr._Ledger(str(path), 1000, "tok", lock_backend=rec)

    def _boom(doc):
        raise RuntimeError("critical section failed")

    with pytest.raises(RuntimeError, match="critical section failed"):
        led._locked(_boom)
    assert rec.releases == rec.acquires
    assert led.reserve(10) == "ok"          # the transport is still usable
    assert led.damaged is False


def test_two_writers_are_serialised_by_the_shared_transport(tmp_path):
    """Threads stand in for processes here (abstracted contention logic)."""
    path = tmp_path / "ledger"
    budget = 60_000
    zcr._Ledger.create(str(path), budget, "tok")
    shared = _SharedThreadLock()
    ledgers = [
        zcr._Ledger(str(path), budget, "tok", lock_backend=shared)
        for _ in range(4)
    ]

    def _work(led):
        for _ in range(25):
            assert led.reserve(100) == "ok"
            assert led.commit(100) is True

    threads = [threading.Thread(target=_work, args=(led,)) for led in ledgers]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    snap = ledgers[0].snapshot()
    assert snap["damaged"] is False
    assert snap["committed"] == 4 * 25 * 100
    assert snap["reserved"] == 0


# ---------------------------------------------------------------------------
# 3. portable positional I/O (no os.pread / os.pwrite on Windows)
# ---------------------------------------------------------------------------
def test_portable_pread_pwrite_roundtrip_without_os_pread(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    path = str(tmp_path / "io.bin")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | zcr._O_BINARY)
    try:
        assert zcr._pwrite(fd, b"0123456789", 4) == 10
        assert zcr._pread(fd, 10, 4) == b"0123456789"
        assert zcr._pread(fd, 100, 0) == b"\x00\x00\x00\x00" + b"0123456789"
        assert zcr._pread(fd, 10, 1000) == b""
    finally:
        os.close(fd)


def test_portable_io_loops_over_short_reads_and_writes(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    real_read, real_write = os.read, os.write

    monkeypatch.setattr(os, "read", lambda fd, n: real_read(fd, min(n, 3)))
    monkeypatch.setattr(os, "write", lambda fd, b: real_write(fd, bytes(b)[:2]))

    path = str(tmp_path / "io.bin")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | zcr._O_BINARY)
    try:
        payload = bytes(range(64))
        assert zcr._pwrite(fd, payload, 7) == len(payload)
        assert zcr._pread(fd, len(payload), 7) == payload
    finally:
        os.close(fd)


def test_entry_store_and_load_are_bitwise_on_the_portable_path(
    tmp_path, monkeypatch
):
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    plan, payload = _start(tmp_path)
    coords, reset = _arrays()
    key = _key()
    writer = zcr._Store(payload, zcr.ROLE_COUNTS)
    writer.store(key, coords, reset)
    nbytes = zcr.entry_bytes_for((16, 32))
    snap = writer.snapshot()
    assert snap["writes"] == 1
    assert snap["committed"] == nbytes        # exact, bitwise gauge of the charge
    assert snap["reserved"] == 0
    assert snap["damaged"] is False

    reader = zcr._Store(payload, zcr.ROLE_PAIRS)
    got_coords, got_reset = reader.load(key)
    assert got_coords.tobytes() == coords.tobytes()
    assert got_reset.tobytes() == reset.tobytes()
    assert np.array_equal(got_coords, coords, equal_nan=True)
    assert reader.snapshot()["hits"] == 1


def test_corrupt_ledger_fails_closed_on_the_portable_path(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "pwrite", raising=False)
    path = tmp_path / "ledger"
    zcr._Ledger.create(str(path), 1000, "tok")
    assert zcr._Ledger(str(path), 1000, "tok").reserve(10) == "ok"
    path.write_bytes(b'{"reserved": 10, "committed": 0')
    led = zcr._Ledger(str(path), 1000, "tok")
    assert led.reserve(10) == "ledger"
    assert led.damage_reason == "unparsable"
    assert path.read_bytes() == b'{"reserved": 10, "committed": 0'


# ---------------------------------------------------------------------------
# 4. atomic publication and bounded cleanup
# ---------------------------------------------------------------------------
def test_transient_publish_failure_is_retried(tmp_path, monkeypatch):
    src = tmp_path / "tmp.entry"
    dst = tmp_path / "entry.zwr"
    src.write_bytes(b"complete")
    real = os.replace
    calls = {"n": 0}

    def _flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("scanner holds the destination")
        return real(a, b)

    monkeypatch.setattr(zcr.os, "replace", _flaky)
    zcr._publish(str(src), str(dst), attempts=3)
    assert calls["n"] == 3
    assert dst.read_bytes() == b"complete"
    assert not src.exists()


def test_permanent_publish_failure_leaves_no_entry_and_refunds(
    tmp_path, monkeypatch
):
    _, payload = _start(tmp_path)
    coords, reset = _arrays()
    key = _key("boom")
    store = zcr._Store(payload, zcr.ROLE_COUNTS)

    def _boom(a, b):
        raise OSError("rename failed")

    monkeypatch.setattr(zcr.os, "replace", _boom)
    store.store(key, coords, reset)
    snap = store.snapshot()
    assert snap["committed"] == 0
    assert snap["reserved"] == 0
    assert snap["skip.io_error"] == 1
    assert not os.path.exists(store._entry_path(key))


def test_bounded_rmtree_retries_then_succeeds(tmp_path, monkeypatch):
    target = tmp_path / "scratch"
    target.mkdir()
    (target / "f").write_text("x", encoding="utf-8")
    real = zcr.shutil.rmtree
    calls = {"n": 0}

    def _flaky(path, *a, **kw):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("mapped by a reader")
        return real(path, *a, **kw)

    monkeypatch.setattr(zcr.shutil, "rmtree", _flaky)
    assert zcr._rmtree_bounded(str(target)) is True
    assert calls["n"] == 3
    assert not target.exists()


def test_bounded_rmtree_gives_up_bounded_on_persistent_failure(
    tmp_path, monkeypatch
):
    target = tmp_path / "scratch"
    target.mkdir()
    calls = {"n": 0}

    def _always(path, *a, **kw):
        calls["n"] += 1
        if kw.get("ignore_errors"):
            return None       # emulate shutil's suppressed form
        raise PermissionError("still mapped")

    monkeypatch.setattr(zcr.shutil, "rmtree", _always)
    assert zcr._rmtree_bounded(str(target)) is False
    assert calls["n"] <= zcr._RMTREE_ATTEMPTS + 1
    assert target.exists()


def test_remove_scratch_uses_the_bounded_remover(tmp_path, monkeypatch):
    plan, payload = _start(tmp_path)
    scratch = payload["scratch"]
    real = zcr.shutil.rmtree
    calls = {"n": 0}

    def _once(path, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("transient")
        return real(path, *a, **kw)

    monkeypatch.setattr(zcr.shutil, "rmtree", _once)
    assert zcr._remove_scratch(scratch, payload["token"]) is True
    assert not os.path.exists(scratch)


# ---------------------------------------------------------------------------
# 6. SPAWN writers (the Windows process model) against one ledger
# ---------------------------------------------------------------------------
def _spawn_writer(args):
    """Module-level worker: N reserve+commit attempts against a shared ledger.

    Only paths/primitives cross the process boundary (spawn-safe on Windows).
    """
    ledger_path, budget, token, chunk, attempts = args
    from zemosaic.core.zegrid import coord_reuse as _zcr

    led = _zcr._Ledger(ledger_path, budget, token)
    done = 0
    for _ in range(int(attempts)):
        if led.reserve(int(chunk)) == "ok":
            if led.commit(int(chunk)):
                done += 1
            else:
                led.release(int(chunk))
    return done, led.damage_reason


def test_spawned_writers_share_one_aggregate_ledger(tmp_path):
    """3 spawned processes x 10 x 1000 B against a 20 000 B cap == exactly 20."""
    import multiprocessing as mp

    path = str(tmp_path / "ledger")
    budget = 20_000
    chunk = 1000
    zcr._Ledger.create(path, budget, "tok")
    ctx = mp.get_context("spawn")
    with ctx.Pool(3) as pool:
        results = pool.map(_spawn_writer, [(path, budget, "tok", chunk, 10)] * 3)
    assert sum(done for done, _ in results) == 20, results
    assert all(reason is None for _, reason in results), results
    snap = zcr._Ledger(path, budget, "tok").snapshot()
    assert snap["damaged"] is False
    assert snap["committed"] == budget
    assert snap["peak_committed"] <= budget
    assert snap["reserved"] == 0


# ---------------------------------------------------------------------------
# 7. provenance in the bounded diagnostic
# ---------------------------------------------------------------------------
def test_diagnostic_reports_platform_lock_and_volume_provenance(tmp_path):
    plan, payload = _start(tmp_path)
    snap = zcr.snapshot()
    block = zcr.diagnostic(plan, snap, scratch_removed=True)
    assert block["platform"] == zcr.platform_backend()
    if block["platform"] == zcr._BACKEND_POSIX:
        assert block["lock_backend"] == zcr._PosixFileLock.name
    elif block["platform"] == zcr._BACKEND_NT:
        assert block["lock_backend"] == zcr._WindowsFileLock.name
    assert block["scratch_fs"] == plan.scratch_fs
    assert block["enabled"] is True
    assert block["gpu"] == "not_qualified_prototype"
