"""ZM-WCS-REUSE-R2…R7 — run-scoped, PLAN-bounded Counts→Pairs coordinate reuse.

PROTOTYPE. DEFAULT ON (R7) for every normal ZeGrid gauge compute, with a
precise technical opt-out through ``ZEMOSAIC_ZEGRID_WCS_REUSE=0``.

Bounded objective
-----------------
For a plain, undistorted TAN pair (``bounded_pairs=True``) the geometric
support count and the RGB reprojection of the SAME frame onto the SAME grid run
the EXACT same coordinate transform (``execution.geometric_coords``): astropy
``pixel_to_pixel`` + the border clip + the reset mask. The coords are a pure
function of ``(source WCS representation, destination WCS representation,
source shape, output shape, output window)`` — they never depend on pixel
values. This module lets the counts phase hand that exact array to the pairs
phase, per run, through a bounded on-disk scratch.

What it is NOT
--------------
* No cross-run cache: the scratch is created per run and removed at the end.
* No generic cache: one identity, one array pair, one consumer.
* No science change: a hit returns the BYTE-IDENTICAL ``(coords, reset)`` the
  product would have computed; a miss/reject computes exactly as before and
  the value used is the freshly computed one. The store is ALWAYS advisory.
* No gauge admission change: nothing here relaxes a gauge, RAM or VRAM
  admission decision. The scratch has its OWN fail-closed disk admission
  (R8), and a refusal there never forces a GPU->CPU fallback: the gauge keeps
  its independent GPU/RAM admission and simply recomputes the coordinates.

Default policy (R7)
-------------------
The engine entry (:func:`zemosaic.zemosaic_zegrid_mode.run_zegrid_mode`)
resolves :func:`resolve_reuse_policy` ONCE per run and passes the resulting
fixed :class:`CoordReuseRequest` down to the gauge. There is no GUI control,
no hidden activation and no persisted preference:

* environment variable ABSENT -> reuse is ON (``source="default"``);
* recognised true token (``1/true/yes/on/y/t``) -> ON (``source="env"``);
* recognised false token (``0/false/no/off/n/f``) -> OFF, and the gauge takes
  the historical no-request/no-scratch/no-diagnostic path byte for byte;
* ANY other value (including an empty string) -> OFF, and the engine reports
  the fail-closed decision visibly. A malformed value can never ENABLE reuse.

Fail-closed invariants
----------------------
1. Identity is the P0 raw-representation digest (:func:`wcs_repr_digest`:
   ``tobytes()`` of crpix/crval/matrix/PV/SIP/distortion, CD tagged distinctly
   from PC+CDELT). A 1-ULP ``CRVAL`` difference changes the digest. The live
   product WCS is NEVER mutated to derive a key.
2. Only ``coord_path="pixel_to_pixel"`` on a plain-TAN pair is eligible; SIP,
   forced fallback and a different window can never hit (the caller gates on
   ``execution.fast_path_eligible`` and the window is key material).
3. Disk is accounted AGGREGATELY across all writing processes through one
   exclusively locked ledger file (reserved + committed + in-flight temp),
   never per-PID. The ledger budget IS the admitted worst case of THIS run
   (R8) -- never a fixed number and never "all available space". A reservation
   that does not fit is refused, and the caller then simply keeps the value it
   already computed.
4. Publication is atomic (write temp in the same directory → ``os.replace``).
   A reader validates magic, protocol, identity, run token, exact file length
   and the payload SHA-256; ANY failure is a counted rejection and the caller
   recomputes. A truncated/corrupt/stale entry is never partially used.
5. A fixed number of skip/reject reason buckets — no per-entry events, no
   per-frame dict, no O(N) pixel-sized RAM. The reader hashes with a fixed
   1 MiB buffer and hands the payload to the product as a read-only memmap, so
   the coords pages are faulted inside the pairs work that consumes them.

Platform (ZM-WCS-REUSE-R3)
--------------------------
The ledger's guarantees are transport-free: ONE exclusive lock, a read-modify-
write of a small JSON document, and a same-directory atomic rename. The same
state machine therefore runs on

* POSIX (``fcntl.flock`` on a fresh descriptor per operation; R2 baseline), and
* a **local NTFS** volume on Windows (``msvcrt.locking`` byte-range lock on a
  fresh descriptor per operation, ``os.replace`` == ``MoveFileEx`` atomic
  same-volume rename, bounded ``rmtree`` retries because Windows refuses to
  delete files still mapped/open).

The platform is necessary but not sufficient: the scratch must live on a
**trusted local volume**. :func:`scratch_location_qualified` accepts NTFS on a
fixed local drive (Windows) or a whitelisted local POSIX filesystem, and
REFUSES UNC/SMB/network mounts, removable media and unknown filesystems
(``network_path``, ``removable_volume``, ``filesystem_not_qualified``...). A
volume whose lock/rename semantics cannot be proven is never used, and the
caller keeps the historical path. This module never emulates a POSIX lock on
Windows.

GPU pairs route (ZM-WCS-REUSE-R4/R7, EXPERIMENTAL PARITY)
--------------------------------------------------------
The GPU pairs route enters the SAME ``execution.geometric_coords`` seam as the
CPU route, so it can consume the identical validated ``(coords, reset)`` pair.
It is admitted ONLY when the request carries the EXTRA explicit internal
``CoordReuseRequest.experimental_gpu_reuse = True`` AND the normal PLAN
platform/volume/budget/free-space gates pass AND the runtime
identity/plain-TAN/window checks pass. The R7 default request carries that
extra opt-in, exactly as the accepted R6 beta witness did; a request built
without it keeps the R2/R3 ``gpu_requested_not_qualified`` refusal. This is
still a source-level experiment labelled ``experimental_parity_unqualified``:
it is NOT a GPU qualification, and a fake/CPU client is not a substitute for a
real-device run.

Dynamic disk admission (ZM-WCS-DYNAMIC-DISK-R8)
-----------------------------------------------
The arbitrary 8 GiB aggregate cap of R7 is GONE. PLAN now

1. computes the EXACT worst-case payload for every planned frame entry -- one
   per frame, including the frame that later becomes the reference, with its
   page-sized header (``entry_bytes_for``). Nothing is double-counted and no
   arbitrary slack is added: the ledger document (<=64 KiB), the owner marker
   and the directory entries live inside the residual free-space margin;
2. qualifies the scratch LOCATION (local fixed NTFS on Windows, whitelisted
   local POSIX filesystem) exactly as before;
3. measures the free bytes of THAT volume (``scratch_free_bytes``: Win32
   ``GetDiskFreeSpaceExW`` on the resolved volume, ``statvfs`` of the resolved
   mountpoint on POSIX), refusing ``free_space_unknown`` when it cannot be
   measured; and
4. admits only when ``worst_case + residual margin <= observed free``, and then
   sets the ledger budget to the EXACT admitted worst case -- so an admitted
   run can write what it declared and nothing more.

Any refusal (unknown free space, insufficient free space, unqualified volume,
unmeasurable volume) leaves the historical coordinate recomputation in place
and is reported with a bounded ``reason`` whose ``refusal_domain`` says
``disk`` -- visibly distinct from the experimental GPU-route refusal
(``refusal_domain == "gpu"``) and from the independent GPU/RAM admission of the
gauge, which is never forced to CPU by a cache refusal.
"""

from __future__ import annotations

import atexit
import copy
import errno
import hashlib
import json
import re
import os
import shutil
import struct
import tempfile
import time

import numpy as np

try:  # POSIX backend; absent on Windows (which uses ``msvcrt`` instead).
    import fcntl as _fcntl
except Exception:  # noqa: BLE001 - fail closed, never emulate
    _fcntl = None

try:  # Windows backend; absent on POSIX.
    import msvcrt as _msvcrt
except Exception:  # noqa: BLE001 - fail closed, never emulate
    _msvcrt = None

#: On Windows the CRT defaults ``_open`` to TEXT mode (CRLF translation and a
#: Ctrl-Z EOF), which would corrupt a binary entry. ``O_BINARY`` is absent on
#: POSIX, where the flag is simply not needed.
_O_BINARY = getattr(os, "O_BINARY", 0)

# ---------------------------------------------------------------------------
# Versions / fixed tokens
# ---------------------------------------------------------------------------

#: Scratch protocol version. Bump = every existing entry is stale.
PROTOCOL = "zm-wcs-reuse-proto-1"

#: R7 technical opt-out. Unset -> default ON; a recognised false token -> the
#: historical path; anything else -> fail closed to OFF.
WCS_REUSE_ENV = "ZEMOSAIC_ZEGRID_WCS_REUSE"
DEFAULT_ENABLED = True
_TRUE_TOKENS = frozenset({"1", "true", "yes", "on", "y", "t"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off", "n", "f"})


#: Identity semantics version (the P0 raw-representation digest).
IDENTITY_VERSION = "p0-raw-1"

_MAGIC = b"ZMWCSR01"
_HEADER_BLOCK = 4096          # page-sized header reservation -> aligned payload
_HEADER_MAX = _HEADER_BLOCK - 16
_READ_CHUNK = 1 << 20         # fixed 1 MiB hashing buffer (bounded RAM)

ROLE_NONE = "none"
ROLE_COUNTS = "counts"        # the only writing role
ROLE_PAIRS = "pairs"          # the only reading role

#: Fixed skip buckets (write side). The dict never grows with the run.
SKIP_REASONS = (
    "role", "not_plain_tan", "no_frame_ref", "identity_incomplete",
    "bad_array", "entry_too_large", "duplicate", "budget", "free_space",
    "ledger", "io_error",
)

#: Fixed reject buckets (read side).
REJECT_REASONS = (
    "truncated", "bad_magic", "bad_header", "wrong_key", "stale",
    "wrong_size", "bad_checksum", "io_error", "not_plain_tan",
    "no_frame_ref", "identity_incomplete",
)

_OWNER_MARKER = ".owner"
_LEDGER_NAME = "ledger"
_ENTRIES_DIR = "e"


# ---------------------------------------------------------------------------
# Platform / trusted-local-volume gate
# ---------------------------------------------------------------------------
_BACKEND_POSIX = "posix"
_BACKEND_NT = "nt"
_BACKEND_NONE = "none"

#: POSIX filesystems whose LOCAL lock/rename semantics this prototype relies on.
#: Deliberately a whitelist: an unknown or FUSE mount is not assumed local.
_POSIX_LOCAL_FS = frozenset({
    "ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "jfs",
    "reiserfs", "nilfs2", "bcachefs", "tmpfs", "ramfs", "overlay",
    "aufs", "apfs", "hfs", "hfsplus", "ufs", "msdos", "vfat",
})
#: Filesystems that are never local enough for cross-process accounting (a
#: network lock cannot be made fail-closed across a partition).
_REMOTE_FS = frozenset({
    "nfs", "nfs4", "cifs", "smb3", "smbfs", "sshfs", "fuse.sshfs",
    "9p", "afs", "ceph", "glusterfs", "lustre", "davfs", "davfs2",
    "gcsfuse", "rclone", "fuse.rclone", "virtiofs",
})

_DRIVE_TYPE_REASONS = {
    0: "unknown_drive_type",
    1: "no_root_directory",
    2: "removable_volume",
    4: "network_volume",
    5: "cdrom_volume",
    6: "ramdisk_volume",
}

#: R8: every bounded reason that means "the optional scratch was refused for a
#: DISK reason". Reported as ``refusal_domain="disk"`` so a manifest never
#: confuses a disk refusal with the independent GPU route/admission.
_DISK_REFUSAL_REASONS = frozenset({
    # free space / volume measurement
    "insufficient_free_space", "free_space_unknown", "scratch_unavailable",
    # local-volume qualification
    "filesystem_unknown", "filesystem_not_qualified", "network_filesystem",
    "network_path", "network_volume", "removable_volume", "cdrom_volume",
    "ramdisk_volume", "unknown_drive_type", "no_root_directory",
    "volume_info_unavailable", "volume_path_unavailable", "volume_probe_error",
    "ctypes_unavailable", "device_path", "path_unresolvable",
})


def platform_backend() -> str:
    """The lock transport available here: ``"posix"``, ``"nt"`` or ``"none"``."""
    if os.name == "posix" and _fcntl is not None:
        return _BACKEND_POSIX
    if os.name == "nt" and _msvcrt is not None:
        return _BACKEND_NT
    return _BACKEND_NONE


def platform_supported() -> bool:
    """True only where a fail-closed cross-process ledger can be implemented."""
    return platform_backend() != _BACKEND_NONE


def _posix_mounts():
    """``[(mountpoint, fstype), ...]`` from procfs, or ``None`` if unreadable."""
    for path in ("/proc/self/mounts", "/proc/mounts"):
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                out = []
                for line in fh:
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    mp = (
                        parts[1]
                        .replace("\\040", " ")
                        .replace("\\011", "\t")
                        .replace("\\134", "\\")
                    )
                    out.append((os.path.normpath(mp), parts[2]))
                if out:
                    return out
        except Exception:  # noqa: BLE001 - try the next source
            continue
    return None


def _posix_fstype_for(path: str, mounts=None):
    """Longest-prefix mount lookup. Returns ``(fstype, mountpoint)``."""
    base = os.path.normpath(os.path.abspath(path))
    if mounts is None:
        mounts = _posix_mounts()
    if not mounts:
        return None, None
    best = None
    for mp, fs in mounts:
        mp = os.path.normpath(str(mp))
        prefix = mp.rstrip("/")
        if prefix and (base == prefix or base.startswith(prefix + "/")):
            if best is None or len(prefix) > len(best[0]):
                best = (prefix, str(fs))
        elif not prefix and base.startswith("/"):
            if best is None or len(prefix) > len(best[0]):
                best = (prefix, str(fs))
    if best is None:
        return None, None
    return best[1], best[0]


def _qualify_posix_fstype(fstype):
    """Pure decision: is this POSIX filesystem local enough? (ok, reason)."""
    if not fstype:
        return False, "filesystem_unknown"
    fs = str(fstype).strip().lower()
    if fs in _REMOTE_FS:
        return False, "network_filesystem"
    if fs in _POSIX_LOCAL_FS:
        return True, fs
    # Unknown, FUSE, or unlisted network filesystem: refuse, never assume.
    return False, "filesystem_not_qualified"


def _qualify_windows_volume(volume, drive_type, filesystem, info_ok):
    """Pure decision for one Windows volume (unit-testable on any OS).

    ``drive_type`` is a Win32 ``GetDriveType`` value (3 == DRIVE_FIXED) and
    ``filesystem`` the ``GetVolumeInformation`` filesystem name. Order matters:
    a remote SMB share reports NTFS, so the DRIVE TYPE is checked first.
    """
    v = str(volume or "")
    if v.startswith("\\\\") or v.startswith("//"):
        return False, "network_path", None
    if not info_ok or not filesystem:
        return False, "volume_info_unavailable", None
    fs = str(filesystem).strip().upper() or None
    try:
        dtype = int(drive_type)
    except Exception:  # noqa: BLE001 - unparsable drive type is not trusted
        return False, "unknown_drive_type", fs
    if dtype != 3:  # DRIVE_FIXED only: no removable/network/CD/ramdisk
        return False, _DRIVE_TYPE_REASONS.get(dtype, "unknown_drive_type"), fs
    if fs != "NTFS":
        # exFAT/FAT32/ReFS are local but not proven for this lock/rename use.
        return False, "filesystem_not_qualified", fs
    return True, "ntfs", "NTFS"


def _windows_volume_probe(path: str):
    """Win32 probe of the volume that really contains ``path``.

    ``GetVolumePathNameW`` resolves a path inside a mounted folder to its
    actual volume, so a directory mount cannot hide a network volume behind a
    local drive letter.
    """
    try:
        import ctypes
    except Exception:  # noqa: BLE001 - cannot prove -> refuse
        return False, "ctypes_unavailable", None
    p = os.path.abspath(path)
    if p.startswith("\\\\") or p.startswith("//"):
        return False, "network_path", None
    if p.startswith("\\\\?\\") or p.startswith("\\\\.\\"):
        return False, "device_path", None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        buf = ctypes.create_unicode_buffer(32768)
        if not k32.GetVolumePathNameW(p, buf, len(buf)):
            return False, "volume_path_unavailable", None
        volume = buf.value or ""
        if not volume:
            return False, "volume_path_unavailable", None
        if volume.startswith("\\\\"):
            return False, "network_path", None
        drive_type = int(k32.GetDriveTypeW(volume))
        fs_buf = ctypes.create_unicode_buffer(64)
        info_ok = bool(
            k32.GetVolumeInformationW(
                volume, None, 0, None, None, None, fs_buf, len(fs_buf)
            )
        )
        filesystem = fs_buf.value or None
        return _qualify_windows_volume(volume, drive_type, filesystem, info_ok)
    except Exception:  # noqa: BLE001 - probe failure is a refusal
        return False, "volume_probe_error", None


def scratch_location_qualified(path, *, mounts=None, windows_probe=None):
    """Is ``path`` on a trusted LOCAL volume? -> ``(ok, reason, filesystem)``.

    Conservative by construction: the scratch is refused when the platform
    cannot prove a local fixed NTFS volume (Windows) or a whitelisted local
    POSIX filesystem. On POSIX with unreadable procfs the R2 baseline is kept
    (``posix_unverified``) rather than inventing a refusal the accepted R2
    prototype never had; the Windows gate is always fully enforced.
    """
    try:
        base = os.path.realpath(_existing_ancestor(path))
    except Exception:  # noqa: BLE001 - unresolvable location is not trusted
        return False, "path_unresolvable", None
    if os.name == "nt":
        probe = _windows_volume_probe if windows_probe is None else windows_probe
        try:
            return probe(base)
        except Exception:  # noqa: BLE001
            return False, "volume_probe_error", None
    fstype, _mountpoint = _posix_fstype_for(base, mounts)
    if fstype is None:
        if mounts is not None:
            return False, "filesystem_unknown", None
        return True, "posix_unverified", None
    ok, reason = _qualify_posix_fstype(fstype)
    return ok, reason, fstype


# ---------------------------------------------------------------------------
# Free space on the QUALIFIED volume (R8)
# ---------------------------------------------------------------------------

def _windows_volume_root(path: str):
    """The volume that really contains ``path`` (Win32), or ``None``.

    ``GetVolumePathNameW`` resolves a path inside a mounted folder to its
    actual volume, so a directory mount cannot hide a different disk behind a
    local drive letter. Source-level tests inject the probe; a failure returns
    ``None`` (unknown -> fail closed upstream).
    """
    try:
        import ctypes
    except Exception:  # noqa: BLE001
        return None
    try:
        p = os.path.abspath(path)
        if p.startswith("\\\\") or p.startswith("//"):
            return None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        buf = ctypes.create_unicode_buffer(32768)
        if not kernel32.GetVolumePathNameW(p, buf, len(buf)):
            return None
        return buf.value or None
    except Exception:  # noqa: BLE001 - unmeasurable -> unknown
        return None


def _windows_free_bytes(volume: str):
    """Bytes available to the CALLER on ``volume`` (NTFS quotas respected)."""
    try:
        import ctypes
    except Exception:  # noqa: BLE001
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        avail = ctypes.c_ulonglong(0)
        total = ctypes.c_ulonglong(0)
        free = ctypes.c_ulonglong(0)
        ok = kernel32.GetDiskFreeSpaceExW(
            ctypes.c_wchar_p(str(volume)),
            ctypes.byref(avail),
            ctypes.byref(total),
            ctypes.byref(free),
        )
        if not ok:
            return None
        return int(avail.value)
    except Exception:  # noqa: BLE001
        return None


def scratch_free_bytes(path, *, mounts=None, volume_root=None,
                       platform_name=None):
    """Free bytes on the volume that really holds ``path`` -- or ``None``.

    Order of evidence, all on the SAME volume the scratch lives on:

    * Windows: ``GetDiskFreeSpaceExW`` of the resolved volume root (injectable
      ``volume_root`` probe, and ``platform_name="nt"`` for source-level
      tests on another OS), then ``shutil.disk_usage`` of the existing ancestor
      as a fallback;
    * POSIX: ``statvfs`` of the qualified MOUNTPOINT (``f_bavail`` available to
      an unprivileged writer, not ``f_bfree``), then ``shutil.disk_usage``.

    ``None`` is a real answer: an unmeasurable volume is refused by PLAN, never
    assumed large. Measuring the mountpoint (not a parent directory) keeps a
    bind-mounted or nested-volume scratch honest.
    """
    name = os.name if platform_name is None else str(platform_name)
    try:
        base = os.path.realpath(_existing_ancestor(path))
    except Exception:  # noqa: BLE001
        return None
    if name == "nt":
        probe = _windows_volume_root if volume_root is None else volume_root
        try:
            volume = probe(base)
        except Exception:  # noqa: BLE001
            volume = None
        if volume:
            free = _windows_free_bytes(volume)
            if free is not None:
                return max(0, int(free))
    else:
        try:
            _fstype, mountpoint = _posix_fstype_for(base, mounts)
        except Exception:  # noqa: BLE001
            mountpoint = None
        target = mountpoint or base
        try:
            st = os.statvfs(target)
            unit = int(getattr(st, "f_frsize", 0) or 0) or int(st.f_bsize)
            return max(0, int(st.f_bavail) * int(unit))
        except Exception:  # noqa: BLE001 - fall through to disk_usage
            pass
    try:
        return max(0, int(shutil.disk_usage(base).free))
    except Exception:  # noqa: BLE001 - unknown free space is a refusal
        return None


# ---------------------------------------------------------------------------
# PLAN
# ---------------------------------------------------------------------------

class CoordReuseRequest:
    """Caller-supplied prototype request (PLAN input). DEFAULT: disabled.

    R8 (dynamic disk admission): there is NO fixed aggregate cap. The plan
    computes the exact worst case of THIS run (every frame entry, including the
    future reference), measures the free space of the qualified scratch volume
    and sets the ledger budget to the exact admitted worst case.

    ``max_scratch_bytes`` is an OPTIONAL caller-declared hard ceiling (``None``
    means "no extra ceiling": the measured free space and the residual margin
    are the only bound). It can only REFUSE -- it never raises the budget above
    the exact worst case. It exists for legacy/explicit callers and tests, not
    as a product knob: the GUI has no control and no environment variable
    carries a budget.
    """

    __slots__ = (
        "enabled", "max_scratch_bytes", "free_space_margin_bytes",
        "scratch_root", "entry_overhead_bytes",
        # ZM-WCS-REUSE-R4: EXTRA explicit INTERNAL experiment opt-in. The GPU
        # pairs route enters the same coordinate seam, so it is admitted ONLY
        # when the caller sets this to True in addition to the normal PLAN
        # disk/identity/fast-path gates. Defaults False: every existing caller
        # (and an accidental one) keeps the R2/R3 refusal. R7 keeps this extra
        # opt-in inside the now-default request; it is never a GPU
        # qualification claim.
        "experimental_gpu_reuse",
        # R7 policy provenance (diagnostics only, never admission input).
        "policy_source", "policy_reason", "policy_env_var",
    )

    def __init__(
        self,
        *,
        enabled: bool = False,
        max_scratch_bytes: int | None = None,
        free_space_margin_bytes: int = 1 << 30,
        scratch_root: str | None = None,
        entry_overhead_bytes: int = 4096,
        experimental_gpu_reuse: bool = False,
        policy_source: str = "explicit",
        policy_reason: str | None = None,
        policy_env_var: str | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.max_scratch_bytes = (
            None if max_scratch_bytes is None else int(max_scratch_bytes)
        )
        self.free_space_margin_bytes = int(free_space_margin_bytes)
        self.scratch_root = None if scratch_root is None else str(scratch_root)
        self.entry_overhead_bytes = int(entry_overhead_bytes)
        self.experimental_gpu_reuse = bool(experimental_gpu_reuse)
        self.policy_source = str(policy_source)
        self.policy_reason = None if policy_reason is None else str(policy_reason)
        self.policy_env_var = (
            WCS_REUSE_ENV if policy_env_var is None else str(policy_env_var)
        )

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            "CoordReuseRequest("
            f"enabled={self.enabled}, "
            f"max_scratch_bytes={self.max_scratch_bytes}, "
            f"free_space_margin_bytes={self.free_space_margin_bytes}, "
            f"scratch_root={self.scratch_root!r}, "
            f"experimental_gpu_reuse={self.experimental_gpu_reuse}, "
            f"policy_source={self.policy_source!r})"
        )


class CoordReusePlan:
    """Frozen PLAN decision. Picklable (primitives only) -> pool initializers."""

    __slots__ = (
        "enabled", "reason", "protocol", "budget_bytes", "required_bytes",
        "entry_max_bytes", "free_space_margin_bytes", "scratch_root",
        "planned_entries", "free_bytes_at_plan", "platform", "scratch_fs",
        # R8: "dynamic" (budget == exact worst case, the product policy) or
        # "capped" (an explicit legacy ceiling also applied). Diagnostics only.
        "budget_mode",
        # True ONLY when the caller explicitly opted the GPU route in AND the
        # plan admitted. Diagnostics use it to distinguish "refused prototype"
        # from "experimental GPU route admitted (still unqualified)".
        "gpu_experimental",
    )

    def __init__(self, **kw) -> None:
        for name in self.__slots__:
            setattr(self, name, kw[name])

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__slots__}


def plan_coord_reuse(
    request: CoordReuseRequest | None,
    *,
    entry_bytes,
    platform_ok: bool | None = None,
    gpu_requested: bool = False,
    bounded_pairs: bool = True,
    free_bytes: int | None = None,
) -> CoordReusePlan:
    """Fail-closed, DYNAMIC PLAN for the prototype (R8).

    ``entry_bytes`` is the EXACT per-entry payload size the caller expects
    (``16*n + n + overhead`` for ``n = out_h*out_w``), one value per frame that
    would be written. The worst case deliberately includes the frame that will
    later be selected as the reference, because the reference is unknown before
    the counts phase.

    The ledger budget is the EXACT admitted worst case (``required_bytes``),
    never a fixed cap and never the volume's free space. Admission requires
    ``required_bytes + free_space_margin_bytes <= free`` on the QUALIFIED
    volume; ``free_bytes`` is an explicit test/caller seam, otherwise the
    volume is measured (``scratch_free_bytes``).

    Returns a plan with ``enabled=False`` and a bounded ``reason`` on ANY
    doubt; the caller then runs the historical path with no scratch at all.
    """
    entries = [int(v) for v in entry_bytes]
    # EXACT worst case: one header block + coords + mask per planned entry
    # (``entry_bytes_for``) -- nothing double-counted, nothing invented. The
    # ledger document (<=64 KiB), the owner marker and the directory entries are
    # absorbed by the residual free-space margin below, and the store re-checks
    # that margin before every write.
    required = int(sum(entries))
    max_entry = int(max(entries)) if entries else 0
    platform = platform_backend()
    cap = None if request is None else request.max_scratch_bytes

    def _refuse(reason: str, budget: int = 0, scratch_fs=None,
                measured_free=None) -> CoordReusePlan:
        return CoordReusePlan(
            enabled=False,
            reason=reason,
            protocol=PROTOCOL,
            budget_bytes=int(budget),
            required_bytes=int(required),
            entry_max_bytes=int(max_entry),
            free_space_margin_bytes=int(
                request.free_space_margin_bytes if request is not None else 0
            ),
            scratch_root=None if request is None else request.scratch_root,
            planned_entries=len(entries),
            free_bytes_at_plan=None if measured_free is None else int(measured_free),
            platform=platform,
            scratch_fs=scratch_fs,
            budget_mode="dynamic" if cap is None else "capped",
            gpu_experimental=False,
        )

    if request is None or not request.enabled:
        return _refuse("disabled")
    if platform_ok is None:
        platform_ok = platform_supported()
    if not platform_ok:
        return _refuse("platform_not_qualified")
    # A qualified platform is not a qualified VOLUME: a local lock/rename is
    # assumed only on a proven local filesystem (see the gate above).
    fs_ok, fs_reason, scratch_fs = scratch_location_qualified(
        request.scratch_root
    )
    if not fs_ok:
        return _refuse(fs_reason, scratch_fs=scratch_fs)
    if gpu_requested and not bool(
        getattr(request, "experimental_gpu_reuse", False)
    ):
        # The GPU owner enters the SAME coordinate seam. R2/R3 did not qualify
        # that path, so it declines reuse instead of silently claiming GPU
        # equivalence. R4 keeps that refusal for every caller that does not
        # pass the EXTRA explicit internal experiment opt-in.
        return _refuse("gpu_requested_not_qualified")
    if not bounded_pairs:
        return _refuse("bounded_pairs_required")
    if not entries:
        return _refuse("no_entries")
    margin = int(request.free_space_margin_bytes)
    if margin < 0:
        return _refuse("invalid_margin")
    if cap is not None and int(cap) < required:
        # Optional legacy ceiling: it can only refuse, never inflate the budget.
        return _refuse("budget_below_worst_case", int(cap), scratch_fs)
    if free_bytes is None:
        free_bytes = scratch_free_bytes(request.scratch_root)
        if free_bytes is None:
            # Unknown free space is a refusal (fail closed), never an assumption.
            return _refuse("free_space_unknown", required, scratch_fs)
    free_bytes = int(free_bytes)
    need = required + margin
    if free_bytes < need:
        return _refuse(
            "insufficient_free_space", required, scratch_fs,
            measured_free=free_bytes,
        )
    return CoordReusePlan(
        enabled=True,
        reason=None,
        protocol=PROTOCOL,
        # The ledger budget IS the declared need: an admitted run can write its
        # worst case and nothing more, whatever the volume has spare. An
        # explicit legacy ceiling (capped mode, never the product policy) keeps
        # its historical meaning: the caller declared that bound itself.
        budget_bytes=int(required) if cap is None else int(cap),
        required_bytes=int(required),
        entry_max_bytes=int(max_entry),
        free_space_margin_bytes=margin,
        scratch_root=request.scratch_root,
        planned_entries=len(entries),
        free_bytes_at_plan=int(free_bytes),
        platform=platform,
        scratch_fs=scratch_fs,
        budget_mode="dynamic" if cap is None else "capped",
        gpu_experimental=bool(gpu_requested),
    )


def _existing_ancestor(path: str | None) -> str:
    """Nearest existing directory for a free-space probe (bounded walk)."""
    base = os.path.abspath(path or tempfile.gettempdir())
    for _ in range(64):
        if os.path.isdir(base):
            return base
        parent = os.path.dirname(base)
        if parent == base:
            break
        base = parent
    return tempfile.gettempdir()


# ---------------------------------------------------------------------------
# EXACT identity (single implementation; P0 delegates here)
# ---------------------------------------------------------------------------

def wcs_repr_digest(w) -> tuple[str, bool, str | None]:
    """Conservative digest of the EXACT Astropy WCS representation.

    Moved verbatim from ``photometric._wcs_repr_digest`` (ZM-PHOTO-WCS-P0) so
    there is ONE identity implementation in the tree; P0 now delegates.

    Returns ``(digest, complete, reason)``. ``complete`` is **False** whenever
    a representation component could not be read. The digest is still built
    (with a stable ``?`` marker) but an INCOMPLETE digest MUST NOT be compared
    with another one: two different transforms that both failed the same
    attribute would otherwise collide.

    Mathematically similar WCS entered through DIFFERENT inputs get DIFFERENT
    digests ON PURPOSE (CD tagged distinctly from PC+CDELT; SIP/PV/distortion
    tables included verbatim). This is an identity, never a similarity metric.
    """
    parts: list[bytes] = []
    complete = True
    reason: str | None = None

    def _fail(token: str) -> None:
        nonlocal complete, reason
        complete = False
        if reason is None:
            reason = token

    try:
        parts.append(b"ndim=%d" % int(w.pixel_n_dim))
    except Exception:  # noqa: BLE001
        _fail("pixel_n_dim")
        parts.append(b"ndim=?")
    wcs = getattr(w, "wcs", None)
    if wcs is None:
        _fail("wcs")
    else:
        for name in ("ctype", "cunit", "radesys", "equinox"):
            try:
                val = getattr(wcs, name, None)
                if isinstance(val, (list, tuple)):
                    parts.append(
                        name.encode() + b"=" +
                        b",".join(str(v).encode() for v in val)
                    )
                elif val is not None:
                    parts.append(name.encode() + b"=" + str(val).encode())
            except Exception:  # noqa: BLE001
                _fail(name)
                parts.append(name.encode() + b"=?")
        for name in ("crpix", "crval"):
            try:
                arr = np.asarray(getattr(wcs, name), dtype=np.float64)
                parts.append(name.encode() + arr.tobytes())
            except Exception:  # noqa: BLE001
                _fail(name)
                parts.append(name.encode() + b"=?")
        try:
            if bool(wcs.has_cd()):
                parts.append(
                    b"matrix=cd" +
                    np.asarray(wcs.cd, dtype=np.float64).tobytes()
                )
            else:
                parts.append(
                    b"matrix=pc" +
                    np.asarray(wcs.get_pc(), dtype=np.float64).tobytes()
                )
                parts.append(
                    b"cdelt" +
                    np.asarray(wcs.cdelt, dtype=np.float64).tobytes()
                )
        except Exception:  # noqa: BLE001
            _fail("matrix")
            parts.append(b"matrix=?")
        try:
            for pv in wcs.get_pv() or ():
                parts.append(b"pv=" + repr(tuple(pv)).encode())
        except Exception:  # noqa: BLE001
            _fail("pv")
            parts.append(b"pv=?")
    try:
        sip = getattr(w, "sip", None)
        if sip is not None:
            parts.append(b"sip=1")
            for att in ("a", "b", "ap", "bp", "crpix"):
                try:
                    arr = np.asarray(getattr(sip, att), dtype=np.float64)
                    parts.append(att.encode() + arr.tobytes())
                except Exception:  # noqa: BLE001
                    _fail("sip:" + att)
                    parts.append(att.encode() + b"=?")
    except Exception:  # noqa: BLE001
        _fail("sip")
        parts.append(b"sip=?")
    try:
        parts.append(
            b"distortion=%d" % int(bool(getattr(w, "has_distortion", False)))
        )
        for att in ("cpdis1", "cpdis2", "det2im1", "det2im2"):
            d = getattr(w, att, None)
            if d is not None:
                try:
                    arr = np.asarray(getattr(d, "data"), dtype=np.float64)
                    parts.append(att.encode() + arr.tobytes())
                except Exception:  # noqa: BLE001
                    _fail("distortion:" + att)
                    parts.append(att.encode() + b"=?")
    except Exception:  # noqa: BLE001
        _fail("distortion")
        parts.append(b"distortion=?")
    digest = hashlib.sha1(b"\x1f".join(parts)).hexdigest()[:16]
    return digest, complete, reason


def _digest_normalised(w) -> tuple[str, bool, str | None]:
    """P0 digest of a NORMALISED **COPY** of ``w`` (never of the live object).

    Astropy materialises WCS state lazily: reading ``cunit`` before ``set()``
    returns ``''`` where the normalised value is ``'deg'``. A digest taken from
    an unprepared object is therefore STATE-DEPENDENT (the same transform can
    key differently depending on whether the product already used the object),
    which is exactly the class of defect R1 found in the witness key.

    The fix here is emphatic and side-effect free: deep-copy the WCS, call
    ``set()`` on the COPY, and digest that. The live product object is never
    touched (no ``set()``, no header round-trip), and the key is invariant to
    prior use. CD and PC+CDELT stay DISTINCT (``set()`` does not convert one
    into the other). If the copy/set fails we fall back to the raw digest,
    which can only cost a hit -- never correctness.
    """
    try:
        clone = copy.deepcopy(w)
        clone.wcs.set()
        return wcs_repr_digest(clone)
    except Exception:  # noqa: BLE001 - a clone failure must not enable a hit
        return wcs_repr_digest(w)


def frame_entry_key(
    *,
    frame_id,
    src_wcs,
    patch_wcs,
    src_shape,
    out_shape,
    window=None,
    coord_path: str = "pixel_to_pixel",
) -> tuple[str | None, bool, str | None]:
    """EXACT run-scoped entry key for one coordinate transform.

    Key material (all of it required):
      * the P0 raw-representation digest of the SOURCE and the DESTINATION WCS
        (CD and PC+CDELT are distinct; SIP/PV/distortion included);
      * the source and destination shapes, in pixels;
      * the output window (``None`` == the full destination grid);
      * the coordinate path token (only ``pixel_to_pixel`` reaches here);
      * a HASHED frame reference (the raw logical path is never persisted).

    Returns ``(key_hex, complete, reason)``. ``complete`` is False when either
    WCS representation could not be read; such an identity is never compared
    (the caller then computes and does not store).

    The key is computed from *attribute bytes* only: the live product WCS
    objects are never mutated (no ``wcs.set()``, no header round-trip), which is
    the R1 defect this replaces.
    """
    src_digest, src_ok, src_reason = _digest_normalised(src_wcs)
    dst_digest, dst_ok, dst_reason = _digest_normalised(patch_wcs)
    if not (src_ok and dst_ok):
        return None, False, (src_reason if not src_ok else dst_reason)
    try:
        frame_ref = hashlib.sha1(str(frame_id).encode()).hexdigest()[:12]
        src_hw = (int(src_shape[0]), int(src_shape[1]))
        out_hw = (int(out_shape[0]), int(out_shape[1]))
        win = None if window is None else tuple(int(v) for v in window)
    except Exception:  # noqa: BLE001 - malformed shape/window: refuse to key
        return None, False, "shape_or_window"
    payload = b"\x1f".join([
        b"v=" + IDENTITY_VERSION.encode(),
        b"frame=" + frame_ref.encode(),
        b"src=" + src_digest.encode() + b":" + repr(src_hw).encode(),
        b"dst=" + dst_digest.encode() + b":" + repr(out_hw).encode(),
        b"win=" + repr(win).encode(),
        b"path=" + str(coord_path).encode(),
    ])
    return hashlib.sha256(payload).hexdigest(), True, None


def entry_bytes_for(out_shape, *, overhead_bytes: int = _HEADER_BLOCK) -> int:
    """Exact on-disk bytes for one entry of ``out_shape`` (coords + mask)."""
    n = int(out_shape[0]) * int(out_shape[1])
    return int(overhead_bytes) + 16 * n + n


# ---------------------------------------------------------------------------
# Portable positional I/O (``os.pread``/``os.pwrite`` are POSIX-only)
# ---------------------------------------------------------------------------
#
# Windows has no ``os.pread``/``os.pwrite`` and the CRT ``_open`` default is
# TEXT mode, so every descriptor here is opened with ``O_BINARY`` and all
# offset I/O goes through these helpers. Each call owns its descriptor (the
# fresh-per-operation rule below), so the fallback's ``lseek`` cannot race a
# concurrent caller. Short reads/writes are looped, never assumed away.

def _pread(fd: int, nbytes: int, offset: int) -> bytes:
    """Read up to ``nbytes`` at ``offset``, looping over short reads."""
    chunk_fn = getattr(os, "pread", None)
    parts: list[bytes] = []
    remaining = int(nbytes)
    pos = int(offset)
    while remaining > 0:
        if chunk_fn is not None:
            chunk = chunk_fn(fd, remaining, pos)
        else:
            os.lseek(fd, pos, os.SEEK_SET)
            chunk = os.read(fd, remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
        pos += len(chunk)
    return b"".join(parts)


def _pwrite(fd: int, data, offset: int) -> int:
    """Write ALL of ``data`` at ``offset``, looping over short writes."""
    view = memoryview(data).cast("B")
    total = len(view)
    done = 0
    while done < total:
        if hasattr(os, "pwrite"):
            n = os.pwrite(fd, view[done:], int(offset) + done)
        else:
            os.lseek(fd, int(offset) + done, os.SEEK_SET)
            n = os.write(fd, view[done:])
        if n is None or n <= 0:  # pragma: no cover - defensive
            raise OSError("short write")
        done += int(n)
    return done


# ---------------------------------------------------------------------------
# Cross-process ledger (one flock-ed file per run)
# ---------------------------------------------------------------------------
#
# FAIL-CLOSED ACCOUNTING. The ledger is the aggregate admission for the whole
# run, so it must never be "repaired" by starting again from zero: a damaged,
# truncated, unparsable, unreadable or missing ledger makes every reserve/
# commit/prune/read REFUSE. A writer that meets a damaged ledger computes (and
# publishes nothing) and reports a bounded ``ledger`` skip reason.
#
# The document carries a MAC over its own content, keyed by the per-run token,
# so a corruption that still parses as JSON is detected too. The MAC is not a
# security boundary (the token is in the run scratch); it is a corruption
# detector, which is exactly the failure mode a shared accounting file has.

_LEDGER_SCHEMA = "zm-wcs-reuse-ledger-2"
_LEDGER_FIELDS = (
    "reserved", "committed", "peak_reserved", "peak_committed",
    "writes", "pruned", "hits", "misses", "degraded",
)
#: In-flight bytes are tracked PER WRITER INSTANCE (``{"<pid>:<uuid>": bytes}``),
#: never as one anonymous counter. A refund can then only ever touch the
#: caller's OWN reservation: consuming another writer's in-flight bytes is not
#: expressible, and a duplicate/oversized refund is a detectable underflow
#: instead of a silent over-admission. The key carries the pid so a forked
#: child that inherits a ``_Ledger`` object is a DIFFERENT writer (its key is
#: regenerated on first use), and the uuid so two views inside one process are
#: different writers too. ``reserved`` is a MIRROR of ``sum(held)`` and a
#: mismatch is damage (fail closed).
_LEDGER_SKIP_PREFIX = "skip."
_LEDGER_REJECT_PREFIX = "reject."
_LEDGER_MAX_BYTES = 65536
_WRITER_KEY_RE = re.compile(r"^[0-9]{1,10}:[0-9a-f]{8}$")


def _zero_doc() -> dict:
    doc = {name: 0 for name in _LEDGER_FIELDS}
    doc["held"] = {}
    return doc


def _held_total(held) -> int:
    return int(sum(int(v) for v in held.values()))


def _ledger_mac(token: str, doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "mac"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(token.encode("utf-8") + b"|" + raw).hexdigest()


# ---------------------------------------------------------------------------
# Cross-process lock transports (one FRESH descriptor per operation)
# ---------------------------------------------------------------------------
#
# The ledger is one file shared by every writer process. Both transports lock
# ONE byte at offset 0 of a descriptor opened exclusively for the operation:
#
# * POSIX ``flock(LOCK_EX)`` -- locks belong to the open file description, so a
#   fresh descriptor per operation is what makes a forked child a DIFFERENT
#   lock holder. ``LOCK_NB`` + bounded retry keeps a stuck peer from hanging
#   the run: a timeout is a fail-closed refusal, never a silent bypass.
# * Windows ``msvcrt.locking(LK_NBLCK)`` -- byte-range locks are owned by the
#   file handle/process and are released by the OS on process death. Same
#   bounded retry. ``LK_LOCK``'s own retry is NOT used because its 10x1s
#   budget is both too long and opaque; the loop here is explicit.
#
# The caller closes the descriptor in a ``finally``; a failed unlock is
# harmless because closing the handle releases the lock too.

_LOCK_TIMEOUT_S = 20.0
_LOCK_POLL_MIN_S = 0.002
_LOCK_POLL_MAX_S = 0.050

#: Errnos that mean "another holder has it" (not a broken transport).
#: ``EDEADLK``/``EWOULDBLOCK`` are not defined on every platform.
_BUSY_ERRNOS = frozenset(
    v for v in (
        getattr(errno, "EACCES", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
        getattr(errno, "EDEADLK", None),
    ) if v is not None
)


class _PosixFileLock:
    """``fcntl.flock`` transport (R2 baseline, now with a bounded acquire)."""

    name = "fcntl.flock"

    def __init__(self, module=None) -> None:
        self._mod = _fcntl if module is None else module

    def __reduce__(self):
        # Default ledgers are sent to worker processes (fork pools pickle their
        # arguments). Only an injected TEST transport is process-local.
        if self._mod is None or self._mod is _fcntl:
            return (_PosixFileLock, ())
        raise TypeError("injected lock transport is not picklable")

    def acquire(self, fd: int) -> str:
        """``"ok"`` / ``"busy"`` / ``"error"``."""
        mod = self._mod
        if mod is None:
            return "error"
        try:
            mod.flock(fd, mod.LOCK_EX | mod.LOCK_NB)
            return "ok"
        except OSError as exc:
            if exc.errno in _BUSY_ERRNOS:
                return "busy"
            return "error"
        except Exception:  # noqa: BLE001
            return "error"

    def release(self, fd: int) -> None:
        try:
            self._mod.flock(fd, self._mod.LOCK_UN)
        except Exception:  # noqa: BLE001 - closing the fd releases it anyway
            pass


class _WindowsFileLock:
    """``msvcrt.locking`` transport: one byte at offset 0, bounded retry."""

    name = "msvcrt.locking"

    def __init__(self, module=None) -> None:
        self._mod = _msvcrt if module is None else module

    def __reduce__(self):
        if self._mod is None or self._mod is _msvcrt:
            return (_WindowsFileLock, ())
        raise TypeError("injected lock transport is not picklable")

    def acquire(self, fd: int) -> str:
        """``"ok"`` / ``"busy"`` / ``"error"``."""
        mod = self._mod
        if mod is None:
            return "error"
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            mod.locking(fd, mod.LK_NBLCK, 1)
            return "ok"
        except OSError as exc:
            if getattr(exc, "errno", None) in _BUSY_ERRNOS:
                return "busy"
            return "error"
        except Exception:  # noqa: BLE001
            return "error"

    def release(self, fd: int) -> None:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            self._mod.locking(fd, self._mod.LK_UNLCK, 1)
        except Exception:  # noqa: BLE001 - closing the fd releases it anyway
            pass


def _lock_backend():
    """The transport for THIS platform, or ``None`` (fail closed)."""
    backend = platform_backend()
    if backend == _BACKEND_POSIX:
        return _PosixFileLock()
    if backend == _BACKEND_NT:
        return _WindowsFileLock()
    return None


class _Ledger:
    """Aggregate, cross-process, O(1)-memory disk accounting.

    Every operation takes an exclusive lock on ONE byte of ONE file, using a
    FRESH descriptor, and rewrites a small JSON document. A second descriptor
    (another process, or another thread in this process) cannot take the same
    byte range while the first operation holds it, so the read-modify-write is
    serialized by the transport itself on both POSIX (``flock``) and Windows
    (``msvcrt.locking``).

    ANY doubt about the stored state is terminal for this process: the ledger
    becomes ``damaged`` (sticky), every operation refuses, and the caller keeps
    the value it already computed. Accounting is never silently reset.
    """

    def __init__(self, path: str, budget_bytes: int, token: str, *,
                 lock_backend=None, lock_timeout_s: float | None = None) -> None:
        self.path = str(path)
        self.budget_bytes = int(budget_bytes)
        self.token = str(token)
        self.damaged = False
        self.damage_reason: str | None = None
        self._last = _zero_doc()
        #: The cross-process transport. ``None`` == no honest lock exists here
        #: (every operation then refuses). Injectable for unit tests.
        self._lock = _lock_backend() if lock_backend is None else lock_backend
        self._lock_timeout_s = float(
            _LOCK_TIMEOUT_S if lock_timeout_s is None else lock_timeout_s
        )
        #: Identity of THIS writer for the ``held`` buckets. Regenerated when the
        #: process changes (a forked child must not refund the parent's bytes).
        self._pid = os.getpid()
        self._uuid = os.urandom(4).hex()
        #: Counters this process could NOT persist (damaged/write-failed
        #: ledger). Merged on top of the persisted doc by ``snapshot`` so a
        #: damaged run still reports what it saw locally; never used for
        #: admission, and never double-counted (a counter is only recorded here
        #: when the ledger write did not happen).
        self._overflow: dict[str, int] = {}

    # -- construction ------------------------------------------------------
    @classmethod
    def create(cls, path: str, budget_bytes: int, token: str) -> "_Ledger":
        """EXPLICIT initial creation. The only place a ledger comes into being.

        ``O_CREAT|O_EXCL``: an existing file is never overwritten (that would
        erase another writer's accounting). Raises ``FileExistsError``.
        """
        led = cls(path, budget_bytes, token)
        doc = _zero_doc()
        doc["schema"] = _LEDGER_SCHEMA
        doc["mac"] = _ledger_mac(led.token, doc)
        raw = json.dumps(doc, sort_keys=True).encode("utf-8")
        fd = os.open(
            led.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600
        )
        try:
            _pwrite(fd, raw, 0)
            os.fsync(fd)
        finally:
            os.close(fd)
        return led

    # -- damage ------------------------------------------------------------
    def _damage(self, reason: str) -> None:
        if not self.damaged:
            self.damaged = True
            self.damage_reason = str(reason)

    def _poison(self, fd: int | None) -> None:
        """Best-effort invalidation so NO process can read a stale state."""
        if fd is not None:
            try:
                _pwrite(fd, b"!damaged", 0)
                os.ftruncate(fd, 8)
            except Exception:  # noqa: BLE001
                pass
        try:
            os.unlink(self.path)
        except Exception:  # noqa: BLE001
            pass

    # -- low level ---------------------------------------------------------
    def _open(self) -> int | None:
        """A FRESH descriptor per operation; NEVER creates the file.

        A cached fd would be inherited by a forked child and, because ``flock``
        locks belong to the open file description, parent and child would then
        share one lock. ``O_CREAT`` is deliberately absent: a ledger that
        disappears after ``create`` is damage, not a fresh start.
        """
        try:
            return os.open(self.path, os.O_RDWR | _O_BINARY)
        except FileNotFoundError:
            self._damage("missing")
        except Exception:  # noqa: BLE001
            self._damage("open_error")
        return None

    def _read(self, fd: int) -> dict | None:
        try:
            raw = _pread(fd, _LEDGER_MAX_BYTES, 0)
        except Exception:  # noqa: BLE001
            self._damage("read_error")
            return None
        if not raw:
            self._damage("empty")
            return None
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            self._damage("unparsable")
            return None
        if not isinstance(doc, dict):
            self._damage("not_an_object")
            return None
        if doc.get("schema") != _LEDGER_SCHEMA:
            self._damage("schema")
            return None
        stored_mac = doc.get("mac")
        if not isinstance(stored_mac, str) or stored_mac != _ledger_mac(
            self.token, doc
        ):
            self._damage("mac")
            return None
        out = _zero_doc()
        for name in _LEDGER_FIELDS:
            if name not in doc:
                self._damage("missing:" + name)
                return None
        for name, value in doc.items():
            if name in ("schema", "mac"):
                continue
            if name == "held":
                if not isinstance(value, dict):
                    self._damage("held")
                    return None
                for key, amount in value.items():
                    if (
                        not isinstance(key, str)
                        or not _WRITER_KEY_RE.match(key)
                        or isinstance(amount, bool)
                        or not isinstance(amount, int)
                        or amount <= 0
                    ):
                        self._damage("held_entry")
                        return None
                out["held"] = {str(k): int(v) for k, v in value.items()}
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                self._damage("field:" + str(name))
                return None
            out[name] = value
        if _held_total(out["held"]) != out["reserved"]:
            # A doctored/partial document that still parses: never trust it.
            self._damage("held_mismatch")
            return None
        self._last = dict(out)
        self._last["held"] = dict(out["held"])
        return out

    def _write(self, fd: int, doc: dict) -> bool:
        doc = dict(doc)
        doc["schema"] = _LEDGER_SCHEMA
        doc["mac"] = _ledger_mac(self.token, doc)
        raw = json.dumps(doc, sort_keys=True).encode("utf-8")
        try:
            _pwrite(fd, raw, 0)
            os.ftruncate(fd, len(raw))
            return True
        except Exception:  # noqa: BLE001
            self._damage("write_error")
            self._poison(fd)
            return False

    def _locked(self, fn, *, write: bool = True):
        """Run ``fn(doc)`` under the cross-process lock.

        ``None`` == damaged/refused (fail closed). The lock is acquired on a
        FRESH descriptor for THIS operation and released in a ``finally``; a
        failed/absent transport is a refusal, never an unlocked read-modify-
        write. A contended lock is retried only up to a bounded timeout.
        """
        if self.damaged:
            return None
        backend = self._lock
        if backend is None:
            self._damage("no_lock_backend")
            return None
        fd = self._open()
        if fd is None:
            return None
        try:
            deadline = time.monotonic() + self._lock_timeout_s
            delay = _LOCK_POLL_MIN_S
            while True:
                state = backend.acquire(fd)
                if state == "ok":
                    break
                if state == "error":
                    self._damage("lock_error")
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    self._damage("lock_timeout")
                    return None
                time.sleep(min(delay, remaining))
                delay = min(delay * 2.0, _LOCK_POLL_MAX_S)
            try:
                doc = self._read(fd)
                if doc is None:
                    return None
                out = fn(doc)
                if self.damaged:
                    # ``fn`` detected an inconsistency (e.g. a refund that would
                    # have to consume another writer's bytes): never persist the
                    # half-applied document, leave the file as it was.
                    return None
                if write and not self._write(fd, doc):
                    return None
                return out
            finally:
                backend.release(fd)
        finally:
            os.close(fd)

    # -- operations --------------------------------------------------------
    def _writer_key(self) -> str:
        pid = os.getpid()
        if pid != self._pid:
            # Forked child: it is a DIFFERENT writer with its own reservation.
            self._pid = pid
            self._uuid = os.urandom(4).hex()
        return f"{pid}:{self._uuid}"

    def _bump_local(self, key: str) -> None:
        self._overflow[str(key)] = int(self._overflow.get(str(key), 0)) + 1

    def reserve(self, nbytes: int) -> str:
        """Reserve ``nbytes`` against the AGGREGATE budget.

        Returns ``"ok"``, ``"budget"`` (honest refusal: the cap is reached) or
        ``"ledger"`` (state cannot be trusted -> fail closed).
        """
        nbytes = int(nbytes)
        pid = self._writer_key()

        def _fn(doc):
            if doc["committed"] + doc["reserved"] + nbytes > self.budget_bytes:
                return "budget"
            doc["held"][pid] = int(doc["held"].get(pid, 0)) + nbytes
            doc["reserved"] = _held_total(doc["held"])
            if doc["reserved"] > doc["peak_reserved"]:
                doc["peak_reserved"] = doc["reserved"]
            return "ok"

        out = self._locked(_fn)
        return "ledger" if out is None else str(out)

    def commit(self, nbytes: int) -> bool:
        """Charge THIS writer's ``reserved`` -> ``committed``.

        The in-flight bytes live in a PER-WRITER bucket (``held[pid]``), so a
        commitment can only spend what THIS process reserved: consuming another
        writer's in-flight bytes is not expressible. A commitment that finds its
        own bucket short is an accounting inconsistency -- refuse, fail this
        process closed, and leave the shared state untouched. Returns ``False``
        when nothing was charged.
        """
        nbytes = int(nbytes)
        pid = self._writer_key()

        def _fn(doc):
            if int(doc["held"].get(pid, 0)) < nbytes:
                # THIS writer does not hold these bytes: charging them would
                # spend another writer's reservation. Fail closed.
                self._damage("commit_underflow")
                return False
            doc["held"][pid] = int(doc["held"][pid]) - nbytes
            if doc["held"][pid] == 0:
                doc["held"].pop(pid, None)
            doc["reserved"] = _held_total(doc["held"])
            doc["committed"] += nbytes
            if doc["committed"] > doc["peak_committed"]:
                doc["peak_committed"] = doc["committed"]
            doc["writes"] += 1
            return True

        return self._locked(_fn) is True

    def release(self, nbytes: int) -> bool:
        """Drop THIS writer's in-flight reservation. Never clamps.

        Clamping (``max(0, reserved - n)``) is precisely how a failed publish
        used to steal another writer's reservation and over-admit the budget.
        If the reservation is not there, the accounting is inconsistent: fail
        closed and leave the shared state untouched.
        """
        nbytes = int(nbytes)
        pid = self._writer_key()

        def _fn(doc):
            if int(doc["held"].get(pid, 0)) < nbytes:
                # Would have to take bytes this writer never reserved -- i.e.
                # another writer's in-flight reservation. Refuse and fail closed.
                self._damage("release_underflow")
                return False
            doc["held"][pid] = int(doc["held"][pid]) - nbytes
            if doc["held"][pid] == 0:
                doc["held"].pop(pid, None)
            doc["reserved"] = _held_total(doc["held"])
            return True

        return self._locked(_fn) is True

    def uncommit(self, nbytes: int, *, pruned: bool = False) -> bool:
        """Undo THIS writer's charge (publish failed, or a pruned entry).

        Same underflow rule: never take bytes another writer charged.
        """
        nbytes = int(nbytes)

        def _fn(doc):
            if doc["committed"] < nbytes:
                self._damage("committed_underflow")
                return False
            doc["committed"] -= nbytes
            if pruned:
                doc["pruned"] += 1
            return True

        return self._locked(_fn) is True

    def in_flight(self) -> int | None:
        out = self._locked(lambda doc: doc["reserved"], write=False)
        return None if out is None else int(out)

    def snapshot(self) -> dict:
        out = self._locked(lambda doc: dict(doc), write=False)
        doc = dict(self._last if out is None else out)
        for key, value in self._overflow.items():
            doc[key] = int(doc.get(key, 0)) + int(value)
        doc["damaged"] = bool(self.damaged)
        doc["damage_reason"] = self.damage_reason
        return doc

    def _count(self, key: str) -> None:
        """Increment one counter; falls back to a LOCAL counter if unwritable."""
        def _fn(doc):
            doc[key] = int(doc.get(key, 0)) + 1
            return True

        if self._locked(_fn) is not True:
            self._bump_local(key)

    def hit(self) -> None:
        self._count("hits")

    def miss(self) -> None:
        self._count("misses")

    def degrade(self) -> None:
        self._count("degraded")

    def bump(self, prefix: str, reason: str) -> None:
        self._count(prefix + str(reason))

    def close(self) -> None:
        """No persistent handle is held; present for a symmetric lifecycle."""


# ---------------------------------------------------------------------------
# Atomic publication
# ---------------------------------------------------------------------------

_PUBLISH_ATTEMPTS = 3
_PUBLISH_RETRY_SLEEP_S = 0.02


def _publish(tmp: str, path: str, *, attempts: int | None = None) -> None:
    """Atomically move a fully written temp entry into place.

    ``tmp`` and ``path`` are in the SAME directory, hence the same volume, so
    ``os.replace`` is an atomic rename on POSIX and on NTFS
    (``MoveFileExW(MOVEFILE_REPLACE_EXISTING)``): a reader either sees the
    complete, checksummed entry or no entry at all. On Windows a scanner or
    indexer can transiently hold the destination; a couple of bounded retries
    absorb that. If the rename still fails the caller refunds the charge and
    the temp file is removed -- nothing partial is ever visible.
    """
    if attempts is None:
        attempts = _PUBLISH_ATTEMPTS if os.name == "nt" else 1
    attempts = max(1, int(attempts))
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(_PUBLISH_RETRY_SLEEP_S * (attempt + 1))


# ---------------------------------------------------------------------------
# Run-scoped store
# ---------------------------------------------------------------------------

class _Store:
    """One process's view of the run scratch (same files, per-process object)."""

    def __init__(self, payload: dict, role: str = ROLE_NONE) -> None:
        self.scratch = str(payload["scratch"])
        self.entries = str(payload["entries_dir"])
        self.token = str(payload["token"])
        self.budget = int(payload["budget"])
        self.margin = int(payload["margin"])
        self.entry_max = int(payload["entry_max"])
        self.role = str(role)
        self._ledger = _Ledger(str(payload["ledger"]), self.budget, self.token)
        #: R8: a hard disk failure (ENOSPC, or a volume we can no longer
        #: measure) stops ALL further writes of this run. The scratch is
        #: advisory: stopping early keeps the already-published, fully
        #: validated entries usable and never hammers a full/failing disk.
        self._write_failed = False

    # -- role --------------------------------------------------------------
    def set_role(self, role: str) -> None:
        self.role = str(role)

    @property
    def writes(self) -> bool:
        """True only in the counts role (the only writer)."""
        return self.role == ROLE_COUNTS

    @property
    def reads(self) -> bool:
        """True only in the pairs role (the only reader)."""
        return self.role == ROLE_PAIRS

    # -- paths -------------------------------------------------------------
    def _entry_path(self, key: str) -> str:
        return os.path.join(self.entries, key[:2], key + ".zwr")

    def _tmp_path(self, key: str) -> str:
        return os.path.join(
            self.entries, key[:2],
            f".{key}.{os.getpid()}.{os.urandom(4).hex()}.tmp",
        )

    # -- write -------------------------------------------------------------
    def store(self, key: str | None, coords: np.ndarray, reset: np.ndarray) -> None:
        """Publish one entry. NEVER raises; never affects the caller's value."""
        if not self.writes:
            return
        if self._write_failed:
            # A previous write proved the volume is full/unusable: degrade for
            # the REST of the run without touching the disk again.
            self._skip("free_space")
            return
        if key is None:
            self._skip("identity_incomplete")
            return
        try:
            coords = np.ascontiguousarray(coords)
            reset = np.ascontiguousarray(reset)
            n = int(coords.shape[1])
            if n <= 0:
                self._skip("bad_array")
                return
            nbytes = _HEADER_BLOCK + 16 * n + n
            if (
                coords.shape != (2, n)
                or coords.dtype != np.float64
                or reset.shape != (n,)
                or reset.dtype != np.bool_
            ):
                self._skip("bad_array")
                return
            if nbytes > self.entry_max:
                self._skip("entry_too_large")
                return
            path = self._entry_path(key)
            if os.path.exists(path):
                self._skip("duplicate")
                return
            # Aggregate admission. ``"ledger"`` means the accounting state
            # cannot be trusted: fail closed and publish nothing.
            reserved = self._ledger.reserve(nbytes)
            if reserved != "ok":
                self._skip("ledger" if reserved == "ledger" else "budget")
                return
            #: ``"reserved"`` (nothing charged yet) or ``"charged"`` (the
            #: aggregate ledger holds these bytes). Exactly ONE refund is chosen
            #: from this state in the ``finally`` below: ``release`` before a
            #: charge, ``uncommit`` after one. Refunding both -- or clamping a
            #: shared counter -- would consume another writer's reservation.
            charge = "reserved"
            published = False
            tmp = None
            try:
                # R8: measure the QUALIFIED scratch volume, not an arbitrary
                # parent. Unknown free space is a refusal to write, never an
                # assumption.
                free = scratch_free_bytes(self.scratch)
                inflight = self._ledger.in_flight()
                if inflight is None:
                    self._skip("ledger")
                    return
                if free is None or free - inflight < self.margin:
                    self._skip("free_space")
                    return
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = self._tmp_path(key)
                header = {
                    "protocol": PROTOCOL,
                    "identity_version": IDENTITY_VERSION,
                    "key": key,
                    "run_token": self.token,
                    "n": n,
                    "coords_bytes": 16 * n,
                    "mask_bytes": n,
                }
                _write_entry(tmp, header, coords, reset)
                # ACCOUNTING BEFORE VISIBILITY: the entry is published only
                # after the aggregate ledger has CHARGED these bytes. A
                # commit/ledger failure therefore cannot leave a readable,
                # unaccounted entry on disk.
                if not self._ledger.commit(nbytes):
                    self._skip("ledger")
                    return          # still "reserved" -> released once below
                charge = "charged"
                _publish(tmp, path)
                tmp = None
                published = True
            except OSError as exc:
                # ENOSPC (or a volume that vanished) stops the writer for the
                # remainder of the run; the temp file is removed below, so no
                # partial entry is ever visible or reusable.
                self._ledger.degrade()
                if getattr(exc, "errno", None) == errno.ENOSPC:
                    self._write_failed = True
                    self._skip("free_space")
                else:
                    self._skip("io_error")
            except Exception:  # noqa: BLE001 - advisory store, never fatal
                self._ledger.degrade()
                self._skip("io_error")
            finally:
                if tmp is not None:
                    _quiet_unlink(tmp)
                if not published:
                    # EXACTLY ONE refund, chosen by the state actually reached.
                    # A failed publish after a successful charge refunds the
                    # CHARGE only; it must never also drop the (already zero)
                    # reservation, which belongs to nobody by then.
                    if charge == "charged":
                        self._ledger.uncommit(nbytes)
                    else:
                        self._ledger.release(nbytes)
        except Exception:  # noqa: BLE001 - a store bug must never break a run
            self._skip("io_error")

    def prune(self, keys) -> None:
        """Remove entries the pairs phase provably will not read.

        Only entries inside THIS run's owned scratch are ever unlinked, and the
        ledger is credited so the aggregate bound stays honest.
        """
        if not keys or not _owned(self.scratch):
            return
        for key in keys:
            if not key:
                continue
            try:
                path = self._entry_path(key)
                if not os.path.isfile(path):
                    continue
                nbytes = int(os.path.getsize(path))
                os.unlink(path)
                self._ledger.uncommit(nbytes, pruned=True)
            except Exception:  # noqa: BLE001 - pruning is best-effort
                continue

    # -- read --------------------------------------------------------------
    def load(self, key: str | None):
        """Return ``(coords, reset)`` for an EXACT, validated entry or None."""
        if not self.reads:
            return None
        if key is None:
            self._reject("identity_incomplete")
            return None
        try:
            path = self._entry_path(key)
            if not os.path.isfile(path):
                self._ledger.miss()
                return None
            loaded = _read_entry(path, key, self.token, self._reject)
            if loaded is None:
                return None  # already counted by _read_entry
            coords, reset = loaded
            self._ledger.hit()
            return coords, reset
        except Exception:  # noqa: BLE001 - any doubt -> recompute
            self._ledger.degrade()
            self._reject("io_error")
            return None

    # -- counters ----------------------------------------------------------
    def _skip(self, reason: str) -> None:
        self._ledger.bump(_LEDGER_SKIP_PREFIX, reason)

    def _reject(self, reason: str) -> None:
        self._ledger.bump(_LEDGER_REJECT_PREFIX, reason)

    def snapshot(self) -> dict:
        return self._ledger.snapshot()

    def close(self) -> None:
        self._ledger.close()


def _write_entry(path: str, header: dict, coords: np.ndarray,
                 reset: np.ndarray) -> None:
    """Write one entry: payload first, then the page-aligned header block."""
    n = int(coords.shape[1])
    expected = _HEADER_BLOCK + 16 * n + n
    fd = os.open(
        path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, 0o600
    )
    try:
        # Payload first, at its final absolute offsets (short writes are
        # looped inside ``_pwrite``; the header block is written last).
        off = _HEADER_BLOCK
        digest = hashlib.sha256()
        for arr in (coords, reset):
            mv = memoryview(np.ascontiguousarray(arr)).cast("B")
            for start in range(0, mv.nbytes, _READ_CHUNK):
                chunk = mv[start:start + _READ_CHUNK]
                _pwrite(fd, chunk, off)
                digest.update(chunk)
                off += len(chunk)
        if off != expected:
            raise ValueError("entry size mismatch")
        header["payload_sha256"] = digest.hexdigest()
        raw = json.dumps(header, sort_keys=True).encode("utf-8")
        if len(raw) > _HEADER_MAX:
            raise ValueError("header too large")
        block = _MAGIC + struct.pack("<II", len(raw), 0) + raw
        block += b"\x00" * (_HEADER_BLOCK - len(block))
        _pwrite(fd, block, 0)
    finally:
        os.close(fd)


def _reject_static(reason: str, sink) -> None:
    if sink is not None:
        try:
            sink(reason)
        except Exception:  # noqa: BLE001
            pass


def _read_entry(path: str, key: str, token: str, reject):
    """Validate and map one entry. Any defect -> counted reject + ``None``."""
    n = None
    try:
        fd = os.open(path, os.O_RDONLY | _O_BINARY)
    except Exception:  # noqa: BLE001
        return None
    try:
        st = os.fstat(fd)
        if st.st_size < _HEADER_BLOCK:
            _reject_static("truncated", reject)
            return None
        block = _pread(fd, _HEADER_BLOCK, 0)
        if len(block) < 16 or block[:8] != _MAGIC:
            _reject_static("bad_magic", reject)
            return None
        hlen, _flags = struct.unpack("<II", block[8:16])
        if hlen <= 0 or 16 + hlen > _HEADER_BLOCK:
            _reject_static("bad_header", reject)
            return None
        try:
            header = json.loads(block[16:16 + hlen].decode("utf-8"))
        except Exception:  # noqa: BLE001
            _reject_static("bad_header", reject)
            return None
        if (
            not isinstance(header, dict)
            or header.get("protocol") != PROTOCOL
            or header.get("identity_version") != IDENTITY_VERSION
        ):
            _reject_static("bad_header", reject)
            return None
        if header.get("key") != key:
            _reject_static("wrong_key", reject)
            return None
        if header.get("run_token") != token:
            _reject_static("stale", reject)
            return None
        try:
            n = int(header["n"])
            expected = _HEADER_BLOCK + 16 * n + n
            want = str(header["payload_sha256"])
        except Exception:  # noqa: BLE001
            _reject_static("bad_header", reject)
            return None
        if n <= 0 or st.st_size != expected:
            _reject_static("wrong_size", reject)
            return None
        digest = hashlib.sha256()
        off = _HEADER_BLOCK
        while off < expected:
            chunk = _pread(fd, min(_READ_CHUNK, expected - off), off)
            if not chunk:
                _reject_static("truncated", reject)
                return None
            digest.update(chunk)
            off += len(chunk)
        if digest.hexdigest() != want:
            _reject_static("bad_checksum", reject)
            return None
    finally:
        os.close(fd)
    # Read-only memmaps: the coords pages are faulted by the consumer, inside
    # the pairs work, and the OS may evict them afterwards.
    coords = np.memmap(
        path, dtype="<f8", mode="r", offset=_HEADER_BLOCK, shape=(2, n)
    )
    mask = np.memmap(
        path, dtype="u1", mode="r", offset=_HEADER_BLOCK + 16 * n, shape=(n,)
    )
    return coords, mask.view(np.bool_)


# ---------------------------------------------------------------------------
# Process-level arming (installed by the gauge pool initializers)
# ---------------------------------------------------------------------------

_ACTIVE: _Store | None = None
#: The scratch created by ``begin`` in THIS process (outer-lifecycle handle).
_SESSION: dict | None = None
_ATEXIT_REGISTERED: set[str] = set()


def _payload_for(plan: CoordReusePlan, scratch: str, token: str) -> dict:
    return {
        "scratch": scratch,
        "entries_dir": os.path.join(scratch, _ENTRIES_DIR),
        "ledger": os.path.join(scratch, _LEDGER_NAME),
        "token": token,
        "budget": int(plan.budget_bytes),
        "margin": int(plan.free_space_margin_bytes),
        "entry_max": int(plan.entry_max_bytes),
        "owner_pid": int(os.getpid()),
    }


def begin(plan: CoordReusePlan):
    """Create the run scratch in the PARENT and return a picklable payload.

    Returns ``(payload, None)`` on success or ``(None, reason)`` when the
    scratch cannot be created/owned — the caller then runs without reuse.
    """
    global _SESSION
    if plan is None or not plan.enabled:
        return None, "disabled"
    if not platform_supported():
        return None, "platform_not_qualified"
    # Defence in depth: the PLAN already refused an unqualified volume, but the
    # plan object is picklable/caller-constructible, so re-gate the location
    # before creating anything on it.
    fs_ok, fs_reason, _fs = scratch_location_qualified(plan.scratch_root)
    if not fs_ok:
        return None, fs_reason
    # A gauge call is synchronous: a session still registered here belongs to a
    # PREVIOUS call that never reached its cleanup. Drop it first rather than
    # leaking a second scratch (the outer lifecycle should already have done it).
    if _SESSION is not None:
        close_session()
    try:
        root = plan.scratch_root
        if root:
            os.makedirs(root, exist_ok=True)
        scratch = tempfile.mkdtemp(prefix="zm-wcs-reuse-", dir=root)
    except Exception:  # noqa: BLE001 - no scratch == no reuse
        return None, "scratch_unavailable"
    # Gate the CREATED directory too (a symlink/junction made between the two
    # calls must not smuggle in a network volume). Removal is local-only.
    made_ok, made_reason, _fs = scratch_location_qualified(scratch)
    if not made_ok:
        _rmtree_bounded(scratch)
        return None, made_reason
    token = os.urandom(8).hex()
    try:
        with open(os.path.join(scratch, _OWNER_MARKER), "w", encoding="utf-8") as fh:
            fh.write(f"{PROTOCOL}\n{token}\n{os.getpid()}\n")
        os.makedirs(os.path.join(scratch, _ENTRIES_DIR), exist_ok=True)
        # EXPLICIT initial creation (O_CREAT|O_EXCL) so no writer can ever
        # mistake a missing/damaged ledger for a fresh one.
        _Ledger.create(
            os.path.join(scratch, _LEDGER_NAME), plan.budget_bytes, token
        )
    except Exception:  # noqa: BLE001
        _rmtree_bounded(scratch)
        return None, "scratch_unavailable"
    payload = _payload_for(plan, scratch, token)
    _register_atexit(scratch, token)
    _SESSION = payload
    # Arm THIS process with no role: the parent may prune and snapshot the
    # ledger, but it never writes or reads a coordinate entry itself.
    arm(payload, ROLE_NONE)
    return payload, None


def arm(payload, role: str) -> None:
    """Arm this process (pool initializer AND worker entry point are safe)."""
    global _ACTIVE
    if not payload:
        _ACTIVE = None
        return
    try:
        store = _Store(payload, role)
    except Exception:  # noqa: BLE001 - a malformed payload disables reuse
        _ACTIVE = None
        return
    _ACTIVE = store


def set_role(role: str) -> None:
    store = _ACTIVE
    if store is not None:
        store.set_role(role)


def active():
    """The store armed in THIS process, or ``None`` (default everywhere)."""
    return _ACTIVE


def snapshot() -> dict:
    store = _ACTIVE
    if store is None:
        return {}
    try:
        return store.snapshot()
    except Exception:  # noqa: BLE001
        return {}


def shutdown(payload=None) -> bool:
    """Disarm this process and remove ITS run scratch (idempotent, guarded)."""
    global _ACTIVE, _SESSION
    store, _ACTIVE = _ACTIVE, None
    if store is not None:
        store.close()
    if payload is None:
        payload = _SESSION
    if _SESSION is not None and _SESSION is payload:
        _SESSION = None
    if not payload:
        return True
    scratch = str(payload.get("scratch") or "")
    token = str(payload.get("token") or "")
    return _remove_scratch(scratch, token)


def close_session():
    """OUTER lifecycle cleanup: remove the scratch THIS process created.

    Called from one ``finally`` around the whole gauge call, so a failure in the
    counts pool, in reference construction/selection, anywhere before the pairs
    dispatch, or in the pairs phase itself all clean up before the exception
    reaches the caller. Idempotent; never raises; refuses to act in a forked
    child (the owner pid is checked) and refuses any directory that is not a
    marked, token-matching ``zm-wcs-reuse-*`` scratch.
    """
    global _SESSION
    payload, _SESSION = _SESSION, None
    if not payload:
        return None
    try:
        if int(payload.get("owner_pid", -1)) != os.getpid():
            # A forked child inherited the payload; it must never delete the
            # parent's scratch.
            return None
    except Exception:  # noqa: BLE001
        return None
    try:
        return shutdown(payload)
    except Exception:  # noqa: BLE001 - cleanup is never fatal
        return None


def _owned(scratch: str) -> bool:
    """True only when ``scratch`` carries OUR owner marker (no stray deletes)."""
    try:
        with open(os.path.join(scratch, _OWNER_MARKER), encoding="utf-8") as fh:
            head = fh.readline().strip()
        return head == PROTOCOL
    except Exception:  # noqa: BLE001
        return False


def _remove_scratch(scratch: str, token: str) -> bool:
    if not scratch or not token:
        return False
    try:
        real = os.path.realpath(scratch)
        if os.path.basename(real).find("zm-wcs-reuse-") != 0:
            return False
        marker = os.path.join(real, _OWNER_MARKER)
        with open(marker, encoding="utf-8") as fh:
            lines = [
                fh.readline().strip(),
                fh.readline().strip(),
                fh.readline().strip(),
            ]
        if lines[0] != PROTOCOL or lines[1] != token:
            return False
        try:
            if int(lines[2]) != os.getpid():
                # Only the creating process owns the deletion. A forked child
                # that inherits the marker must not remove its parent's work.
                return False
        except Exception:  # noqa: BLE001 - unreadable pid is not ownership
            return False
        # Bounded retries: on Windows a mapped/AV-open file can refuse deletion
        # briefly. A leftover scratch is safe and honestly reported.
        return _rmtree_bounded(real)
    except Exception:  # noqa: BLE001 - never delete on doubt
        return False


# ---------------------------------------------------------------------------
# Bounded scratch removal (Windows refuses to delete open/mapped files)
# ---------------------------------------------------------------------------

_RMTREE_ATTEMPTS = 6
_RMTREE_BASE_SLEEP_S = 0.05


def _rmtree_bounded(path: str) -> bool:
    """Remove ``path`` with a SMALL bounded retry loop; never unbounded.

    A reader's read-only ``np.memmap`` keeps an open handle until the array is
    collected, and AV/indexers can transiently open files, so on Windows a
    single ``rmtree`` can fail with a sharing violation that clears moments
    later. Retries are bounded (~1.5 s total) and the final answer is honest:
    leaving a stale scratch behind is SAFE (no cross-run reuse exists) and is
    reported as ``scratch_removed=False``, never retried forever.
    """
    for attempt in range(_RMTREE_ATTEMPTS):
        try:
            shutil.rmtree(path)
            return True
        except FileNotFoundError:
            return True
        except Exception:  # noqa: BLE001 - retry, then report honestly
            if attempt + 1 >= _RMTREE_ATTEMPTS:
                break
            time.sleep(_RMTREE_BASE_SLEEP_S * (2 ** attempt))
    shutil.rmtree(path, ignore_errors=True)
    return not os.path.exists(path)


def _register_atexit(scratch: str, token: str) -> None:
    key = f"{scratch}|{token}"
    if key in _ATEXIT_REGISTERED:
        return
    _ATEXIT_REGISTERED.add(key)
    atexit.register(_remove_scratch, scratch, token)


def _quiet_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except Exception:  # noqa: BLE001
        pass


def _refusal_domain(reason) -> str | None:
    """Classify a bounded refusal reason for users/diagnostics.

    ``disk`` covers the scratch-volume admission (unknown/unmeasurable/
    insufficient free space, unqualified volume); ``gpu`` the experimental GPU
    route; ``request`` a malformed/undersized caller request; ``platform`` a
    missing lock transport; ``policy`` a run-scope policy refusal. This is how
    a manifest distinguishes "the disk refused the optional cache" from "the
    GPU route was not admitted" -- the gauge's own GPU/RAM admission is never
    affected by either.
    """
    if not reason:
        return None
    name = str(reason)
    if name in _DISK_REFUSAL_REASONS:
        return "disk"
    if name == "gpu_requested_not_qualified":
        return "gpu"
    if name == "platform_not_qualified":
        return "platform"
    if name == "mount_segregated_two_passes":
        return "policy"
    return "request"


def diagnostic(plan: CoordReusePlan | None, snap: dict, *, scratch_removed,
               request=None) -> dict:
    """Bounded, fixed-shape diagnostic block (safe to publish in a manifest).

    ``request`` (optional) carries the R7 policy provenance decided at the
    engine entry, so the manifest can distinguish the DEFAULT policy from an
    ENV opt-out/invalid decision without re-reading the environment in another
    process.
    """
    backend = platform_backend()
    lock_name = (
        _PosixFileLock.name if backend == _BACKEND_POSIX
        else _WindowsFileLock.name if backend == _BACKEND_NT
        else None
    )
    reason = None if plan is None else plan.reason
    out = {
        "prototype": True,
        "protocol": PROTOCOL,
        "identity_version": IDENTITY_VERSION,
        "platform": backend,
        "lock_backend": lock_name,
        "scratch_fs": None if plan is None else plan.scratch_fs,
        "enabled": bool(plan is not None and plan.enabled),
        "reason": reason,
        # R8: "disk" vs "gpu" vs "request"/"platform"/"policy" (None when
        # admitted) -- a disk refusal must never look like a GPU fallback.
        "refusal_domain": _refusal_domain(reason),
        "budget_mode": "dynamic" if plan is None else plan.budget_mode,
        "planned_entries": 0 if plan is None else int(plan.planned_entries),
        "planned_worst_case_bytes": 0 if plan is None else int(plan.required_bytes),
        "budget_bytes": 0 if plan is None else int(plan.budget_bytes),
        "entry_max_bytes": 0 if plan is None else int(plan.entry_max_bytes),
        "free_space_margin_bytes": 0 if plan is None else int(plan.free_space_margin_bytes),
        "free_bytes_at_plan": (
            None if plan is None or plan.free_bytes_at_plan is None
            else int(plan.free_bytes_at_plan)
        ),
        "admission_need_bytes": (
            0 if plan is None
            else int(plan.required_bytes) + int(plan.free_space_margin_bytes)
        ),
        "committed_peak_bytes": int(snap.get("peak_committed", 0)),
        "reserved_peak_bytes": int(snap.get("peak_reserved", 0)),
        "entries_written": int(snap.get("writes", 0)),
        "entries_pruned": int(snap.get("pruned", 0)),
        "hits": int(snap.get("hits", 0)),
        "misses": int(snap.get("misses", 0)),
        "degraded": int(snap.get("degraded", 0)),
        "ledger_damaged": bool(snap.get("damaged", False)),
        "ledger_reason": snap.get("damage_reason"),
        "skips": {r: int(snap.get(_LEDGER_SKIP_PREFIX + r, 0))
                  for r in SKIP_REASONS},
        "rejects": {r: int(snap.get(_LEDGER_REJECT_PREFIX + r, 0))
                    for r in REJECT_REASONS},
        "scratch_removed": bool(scratch_removed),
        # R7: the default policy is ON; this records WHERE the decision came
        # from. A malformed env value is reported as a fail-closed OFF, never
        # as an activation.
        "policy_source": str(getattr(request, "policy_source", "explicit")),
        "policy_env_var": str(getattr(request, "policy_env_var", WCS_REUSE_ENV)),
        "policy_default_enabled": bool(DEFAULT_ENABLED),
        "policy_reason": getattr(request, "policy_reason", None),
        # ZM-WCS-REUSE-R4/R7: the GPU route remains EXPERIMENTAL PARITY, never
        # a qualification claim. It is admitted only inside the extra internal
        # opt-in carried by the default request.
        "gpu": (
            "experimental_parity_unqualified"
            if (plan is not None and getattr(plan, "gpu_experimental", False))
            else (
                "requested_not_admitted"
                if (plan is not None and plan.reason == "gpu_requested_not_qualified")
                else "not_applicable"
            )
        ),
    }
    return out


# ---------------------------------------------------------------------------
# R7/R8 DEFAULT POLICY — env opt-out only, DYNAMIC disk budget
# ---------------------------------------------------------------------------
#: Free space that must remain on the scratch volume AFTER the exact worst case
#: is applied. NOT a user setting: the GUI has no control and the environment
#: has no budget knob. A volume that cannot prove it has this residual free is
#: refused and the historical path runs. (R8 removed the old fixed 8 GiB
#: aggregate cap: the budget is now the exact worst case of the run.)
DEFAULT_FREE_SPACE_MARGIN_BYTES = 16 * (1 << 30)


class ReusePolicy:
    """Frozen R7 opt-out decision (diagnostics + request construction only)."""

    __slots__ = ("enabled", "source", "raw", "reason", "env_var")

    def __init__(self, enabled, source, raw=None, reason=None,
                 env_var=WCS_REUSE_ENV) -> None:
        self.enabled = bool(enabled)
        self.source = str(source)
        self.raw = None if raw is None else str(raw)
        self.reason = None if reason is None else str(reason)
        self.env_var = str(env_var)

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "source": self.source,
            "reason": self.reason,
            "env_var": self.env_var,
        }

    def __repr__(self) -> str:  # pragma: no cover - diagnostics only
        return (
            f"ReusePolicy(enabled={self.enabled}, source={self.source!r}, "
            f"reason={self.reason!r})"
        )


def resolve_reuse_policy(environ=None) -> ReusePolicy:
    """Resolve the R7 default policy from the environment (fail closed).

    CONTRACT (documented in docs/releases/5.3.1-beta.md):

    * unset -> ``enabled=True``, ``source="default"``;
    * ``1/true/yes/on/y/t`` (case-insensitive, surrounding blanks ignored)
      -> ``enabled=True``, ``source="env"``;
    * ``0/false/no/off/n/f`` -> ``enabled=False``, ``source="env"``;
    * anything else, INCLUDING an empty string -> ``enabled=False``,
      ``source="env_invalid"``, ``reason="invalid_value"``. A typo can never
      enable the scratch; the engine reports the fallback visibly.

    Evaluated in the WORKER/ENGINE process (``run_zegrid_mode``), not in the
    GUI, so Windows ``spawn`` child processes see the same inherited
    environment as the process that computes the gauge.
    """
    env = os.environ if environ is None else environ
    raw = env.get(WCS_REUSE_ENV)
    if raw is None:
        return ReusePolicy(DEFAULT_ENABLED, "default")
    token = str(raw).strip().lower()
    if token in _TRUE_TOKENS:
        return ReusePolicy(True, "env", raw)
    if token in _FALSE_TOKENS:
        return ReusePolicy(False, "env", raw)
    return ReusePolicy(False, "env_invalid", raw, "invalid_value")


def default_request(policy: ReusePolicy | None = None):
    """The :class:`CoordReuseRequest` implied by ``policy`` (or ``None``).

    Returns ``None`` when the policy is OFF, so the caller passes no request to
    the gauge and the historical no-scratch path runs byte for byte. The scratch
    root stays ``None``: the R3 PLAN resolves it to the platform temporary root
    and re-qualifies the volume (local fixed NTFS on Windows). A user path is
    never invented here.

    R8: the request carries NO fixed budget (``max_scratch_bytes=None``). The
    PLAN derives the exact worst case of this run from the planned frame
    entries and measures the qualified volume, so an M45-scale run is admitted
    when the disk really has room and a small run never reserves 8 GiB. The
    extra GPU opt-in remains part of the request, but the diagnostics label it
    experimental parity, never a qualification.
    """
    if policy is None:
        policy = resolve_reuse_policy()
    if not policy.enabled:
        return None
    return CoordReuseRequest(
        enabled=True,
        max_scratch_bytes=None,  # R8: dynamic, exact worst case, no fixed cap
        free_space_margin_bytes=int(DEFAULT_FREE_SPACE_MARGIN_BYTES),
        scratch_root=None,
        experimental_gpu_reuse=True,
        policy_source=policy.source,
        policy_reason=policy.reason,
        policy_env_var=policy.env_var,
    )
