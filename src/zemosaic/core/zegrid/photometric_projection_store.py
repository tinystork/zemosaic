"""Isolated ephemeral run-local disk store for decoded, projected RGB planes.

One entry holds one canvas plane that is *already* decoded and projected:
RGB HWC float32 plus a boolean mask, addressed in canvas half-open bbox
coords ``(y0, y1, x0, x1)`` at 13 bytes per pixel (12 bytes of RGB + 1 byte
of mask). No decoder, no factors, no admission policy, no wiring.

Design
------
* :class:`ProjectionStore(root, *, max_bytes)` owns exactly one new private
  ``tempfile.TemporaryDirectory`` beneath an explicit caller root. It deletes
  nothing outside that folder and keeps no global state.
* Entries are staged once per nonnegative integer index by the parent
  process only: raw C-order RGB rows followed by the bool mask rows, written
  with bounded row writes (strided sources accepted), published atomically
  through an exclusive temporary file plus :func:`os.replace`.
* A frozen, picklable :class:`ProjectionRef` (absolute path, index, bbox,
  nbytes -- no array data) is handed out; spawned children receive only the
  ref.
* :func:`read_projection_crop` validates a contained, nonempty integral crop,
  rejects the entry if its exact file size changed (truncation or extra
  bytes), reads through read-only mmap mappings that are closed explicitly
  before returning (including on error), and returns owned writable
  C-contiguous copies -- never shared views, never full-frame allocations for
  sub-crops. Every float32 bit pattern (NaN payloads, signed zeros,
  nonfinites) survives bitwise.
"""

from __future__ import annotations

import mmap
import operator
import os
import tempfile
from dataclasses import dataclass

import numpy as np

__all__ = [
    "ProjectionRef",
    "ProjectionStore",
    "ProjectionStoreError",
    "projection_nbytes",
    "read_projection_crop",
]

BYTES_PER_PIXEL = 13  # float32 R, G, B (12 bytes) + boolean mask (1 byte)


class ProjectionStoreError(ValueError):
    """Invalid input or broken contract for the projection store."""


@dataclass(frozen=True)
class ProjectionRef:
    """Frozen picklable handle to one published entry.

    Holds the absolute entry path, numeric index, canvas bbox and byte count
    only -- no array data. Safe to pickle and hand to a spawned child.
    """

    path: str
    index: int
    bbox: tuple[int, int, int, int]
    nbytes: int


def _integral(value, what: str) -> int:
    """Return ``value`` as a plain Python int; bools and non-integrals rejected."""
    if isinstance(value, bool):
        raise ProjectionStoreError(f"{what} must be an integer, got bool")
    try:
        return operator.index(value)
    except TypeError:
        raise ProjectionStoreError(
            f"{what} must be an integer, got {type(value).__name__}"
        ) from None


def _check_bbox(bbox, what: str) -> tuple[int, int, int, int]:
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise ProjectionStoreError(f"{what} must be a sequence of 4 coordinates")
    return tuple(_integral(v, f"{what}[{i}]") for i, v in enumerate(bbox))


def projection_nbytes(bbox) -> int:
    """Byte count for one projected plane: ``height * width * 13`` (Python int).

    ``bbox`` is a canvas half-open ``(y0, y1, x0, x1)``. Negative origins are
    allowed, but the plane must be nonempty (``y1 > y0`` and ``x1 > x0``).
    """
    y0, y1, x0, x1 = _check_bbox(bbox, "bbox")
    height = y1 - y0
    width = x1 - x0
    if height <= 0 or width <= 0:
        raise ProjectionStoreError(
            f"bbox must be nonempty (y1 > y0 and x1 > x0), got {bbox!r}"
        )
    return height * width * BYTES_PER_PIXEL


class ProjectionStore:
    """Ephemeral run-local disk store for already decoded, projected planes.

    Context manager owning a single ``tempfile.TemporaryDirectory(dir=root)``
    beneath the caller's existing explicit root. ``root`` is required (no
    default). Nothing outside the owned folder is ever removed.
    """

    def __init__(self, root, *, max_bytes: int) -> None:
        if isinstance(max_bytes, bool):
            raise ProjectionStoreError("max_bytes must be a positive integer")
        try:
            max_bytes = operator.index(max_bytes)
        except TypeError:
            raise ProjectionStoreError(
                f"max_bytes must be an integer, got {type(max_bytes).__name__}"
            ) from None
        if max_bytes <= 0:
            raise ProjectionStoreError("max_bytes must be positive")

        root = os.path.abspath(root)
        if not os.path.isdir(root):
            raise ProjectionStoreError(
                f"root must be an existing directory: {root!r}"
            )

        self._max_bytes = max_bytes
        self._staged_bytes = 0
        self._staged_indices: set[int] = set()
        self._parent_pid = os.getpid()
        self._closed = False
        self._cleanup_started = False
        # One new private temp dir beneath the caller root; cleanup removes
        # only this folder, nothing outside it.
        self._temp = tempfile.TemporaryDirectory(dir=root)
        self._dir = self._temp.name

    @property
    def staged_bytes(self) -> int:
        """Bytes committed to published entries so far."""
        return self._staged_bytes

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # Preserve the context-body exception if cleanup fails too: attach the
        # cleanup error as a secondary and never suppress the body error. With
        # no body error, the cleanup failure propagates.
        body_exc = exc
        cleanup_exc = None
        try:
            self.close()
        except BaseException as exc:
            cleanup_exc = exc
        if body_exc is not None:
            if cleanup_exc is not None:
                _attach_secondary(body_exc, cleanup_exc)
            return False
        if cleanup_exc is not None:
            raise cleanup_exc

    def close(self) -> None:
        """Remove the owned temp directory; refs become unusable afterwards.

        Staging is rejected once teardown starts. Cleanup is retried on a
        subsequent close() after a failed cleanup: the closed flag is set only
        after a successful cleanup. Idempotent after success.
        """
        if self._closed:
            return
        # Teardown has started: reject new staging even if cleanup fails.
        self._cleanup_started = True
        try:
            self._temp.cleanup()
        except BaseException:
            # Cleanup failed: allow a subsequent close() to retry. Do not mark
            # the store as fully closed yet.
            raise
        self._closed = True

    # -- staging ----------------------------------------------------------

    def stage(self, index, bbox, rgb, valid) -> ProjectionRef:
        """Stage one plane once per index and publish it atomically.

        Returns a frozen :class:`ProjectionRef`. Checks index, shape, dtype
        and capacity before any IO; on failure cleans its own partial temp
        file, propagates the original exception and changes no counter.
        """
        if isinstance(index, bool):
            raise ProjectionStoreError("index must be a nonnegative integer")
        try:
            index = operator.index(index)
        except TypeError:
            raise ProjectionStoreError(
                f"index must be an integer, got {type(index).__name__}"
            ) from None
        if index < 0:
            raise ProjectionStoreError("index must be nonnegative")
        if self._closed or self._cleanup_started:
            raise ProjectionStoreError("store is closed")
        if os.getpid() != self._parent_pid:
            raise ProjectionStoreError("only the parent process may stage entries")
        if index in self._staged_indices:
            raise ProjectionStoreError(f"index {index} already staged")

        y0, y1, x0, x1 = _check_bbox(bbox, "stage bbox")
        nbytes = projection_nbytes((y0, y1, x0, x1))

        rgb = np.asarray(rgb)
        valid = np.asarray(valid)
        height, width = y1 - y0, x1 - x0
        if rgb.dtype != np.float32 or rgb.shape != (height, width, 3):
            raise ProjectionStoreError(
                f"rgb must be float32 with shape ({height}, {width}, 3), "
                f"got dtype={rgb.dtype!r} shape={tuple(rgb.shape)}"
            )
        if valid.dtype != np.bool_ or valid.shape != (height, width):
            raise ProjectionStoreError(
                f"valid must be bool with shape ({height}, {width}), "
                f"got dtype={valid.dtype!r} shape={tuple(valid.shape)}"
            )
        if self._staged_bytes + nbytes > self._max_bytes:
            raise ProjectionStoreError(
                f"capacity budget exceeded: "
                f"{self._staged_bytes} + {nbytes} > {self._max_bytes}"
            )

        final_name = f"{index:020d}.proj"
        final_path = os.path.join(self._dir, final_name)
        tmp_path = os.path.join(self._dir, f".{index:020d}.stage.tmp")

        # Exclusively acquire the temp fd before any cleanup try. If the entry
        # already exists (FileExistsError) we never touch the pre-existing file.
        fd = os.open(
            tmp_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            0o600,
        )
        try:
            try:
                self._write_payload(fd, height, width, rgb, valid)
            except BaseException as primary:
                # Payload/write failed: close the fd exactly once, attach any
                # close error as a secondary note without masking the primary,
                # then re-raise the original exception (bare raise = identity).
                close_exc = None
                try:
                    os.close(fd)
                except OSError as exc:
                    close_exc = exc
                if close_exc is not None:
                    _attach_secondary(primary, close_exc)
                raise
            # Payload written: close the fd exactly once before publishing.
            try:
                os.close(fd)
            except OSError:
                # Close-only failure: fail the stage; outer handler cleans tmp.
                raise
            # Publish only complete entries: atomic rename on the same dir.
            os.replace(tmp_path, final_path)
        except BaseException:
            # Any failure after acquiring the fd: clean our own partial temp
            # file best effort; never mask the primary; never touch the final
            # path; never double-close the fd.
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        self._staged_indices.add(index)
        self._staged_bytes += nbytes
        return ProjectionRef(
            path=os.path.abspath(final_path),
            index=index,
            bbox=(y0, y1, x0, x1),
            nbytes=nbytes,
        )

    def _write_payload(self, fd, height, width, rgb, valid) -> None:
        """Write raw C-order RGB rows then bool mask rows to an open fd.

        The stage caller owns the fd lifecycle (open before this call, close
        after); this method only writes bounded rows to the given descriptor.
        """
        written = 0
        for r in range(height):
            chunk = rgb[r].tobytes()
            _write_all(fd, chunk)
            written += len(chunk)
        for r in range(height):
            chunk = valid[r].tobytes()
            _write_all(fd, chunk)
            written += len(chunk)
        if written != height * width * BYTES_PER_PIXEL:
            raise ProjectionStoreError("short write staging projection entry")


def _write_all(fd, data: bytes) -> None:
    """Write all of ``data`` to ``fd``; never spin on a zero/invalid count.

    A zero or invalid (negative) return from ``os.write`` raises OSError
    immediately: a legitimate short write (positive count) is retried until
    complete, but a zero return must never loop forever.
    """
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("os.write returned zero or invalid byte count")
        view = view[written:]


def _attach_secondary(exc, secondary_exc) -> None:
    """Best-effort attach of a secondary error to ``exc``; never raises.

    Python >= 3.11 exposes ``BaseException.add_note``; on 3.10 only the
    ``__notes__`` list is available. Note creation never masks the primary
    exception and never prevents cleanup.
    """
    if exc is None:
        return
    try:
        adder = getattr(exc, "add_note", None)
        if callable(adder):
            adder(f"secondary error: {secondary_exc!r}")
            return
        notes = getattr(exc, "__notes__", None)
        if notes is None:
            notes = []
            try:
                exc.__notes__ = notes
            except (AttributeError, TypeError):
                return
        notes.append(f"secondary error: {secondary_exc!r}")
    except BaseException:
        pass


# -- reading --------------------------------------------------------------


def read_projection_crop(ref, bbox) -> tuple[np.ndarray, np.ndarray]:
    """Read a contained, nonempty integral crop from a published entry.

    Returns ``(rgb, valid)`` as owned, writable, C-contiguous copies of the
    requested crop only: RGB ``(ch, cw, 3)`` float32 and mask ``(ch, cw)``
    bool. Read-only mmap mappings are closed explicitly before returning,
    including on error. All float32 bit patterns are preserved bitwise.
    """
    if not isinstance(ref, ProjectionRef):
        raise ProjectionStoreError("ref must be a ProjectionRef")
    y0, y1, x0, x1 = _check_bbox(bbox, "read bbox")
    ry0, ry1, rx0, rx1 = (int(v) for v in ref.bbox)
    if y0 < ry0 or y1 > ry1 or x0 < rx0 or x1 > rx1:
        raise ProjectionStoreError(
            f"crop {bbox!r} is not contained in ref bbox {ref.bbox!r}"
        )
    if y1 <= y0 or x1 <= x0:
        raise ProjectionStoreError(f"crop must be nonempty, got {bbox!r}")
    if ref.nbytes != projection_nbytes(ref.bbox):
        raise ProjectionStoreError("ref nbytes does not match ref bbox")
    if not os.path.isfile(ref.path):
        raise ProjectionStoreError(f"projection entry missing: {ref.path!r}")
    size = os.path.getsize(ref.path)
    if size != ref.nbytes:
        raise ProjectionStoreError(
            f"projection entry size changed ({size} != {ref.nbytes}); "
            "truncated or padded file rejected"
        )

    crop_h, crop_w = y1 - y0, x1 - x0
    plane_h = ry1 - ry0
    plane_w = rx1 - rx0
    # Crop origin expressed inside the stored plane (file starts at ref origin).
    plane_y0 = y0 - ry0
    x_off = x0 - rx0
    rgb = None
    valid = None
    mask_off = plane_h * plane_w * 12

    fd = os.open(ref.path, os.O_RDONLY)
    mm = None
    mv = None
    plane_rgb = None
    plane_valid = None
    primary = None
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        if type(mm) is mmap.mmap:
            mv = memoryview(mm)
            plane_rgb = np.ndarray(
                (plane_h, plane_w, 3), dtype=np.float32, buffer=mv, offset=0,
            )
            plane_valid = np.ndarray(
                (plane_h, plane_w), dtype=bool, buffer=mv, offset=mask_off,
            )
            rgb = np.array(
                plane_rgb[plane_y0:plane_y0 + crop_h, x_off:x_off + crop_w, :],
                dtype=np.float32,
                copy=True,
                order="C",
            )
            valid = np.array(
                plane_valid[plane_y0:plane_y0 + crop_h, x_off:x_off + crop_w],
                dtype=bool,
                copy=True,
                order="C",
            )
        else:
            rgb = np.empty((crop_h, crop_w, 3), dtype=np.float32)
            valid = np.empty((crop_h, crop_w), dtype=bool)
            for r in range(crop_h):
                off = ((plane_y0 + r) * plane_w + x_off) * 12
                row = np.frombuffer(
                    mm[off:off + crop_w * 12], dtype=np.float32,
                )
                rgb[r] = row.reshape(crop_w, 3)
            for r in range(crop_h):
                off = mask_off + (plane_y0 + r) * plane_w + x_off
                valid[r] = np.frombuffer(
                    mm[off:off + crop_w], dtype=bool,
                ).reshape(crop_w)
    except BaseException as exc:
        primary = exc
    finally:
        plane_rgb = None
        plane_valid = None
        if mv is not None:
            mv.release()
            mv = None
    # Cleanup: close the mmap then the fd, each exactly once, even if the
    # other close fails. Never let a cleanup error mask the primary read
    # error; attach secondary close errors in order instead.
    mm_close_exc = None
    if mm is not None:
        try:
            mm.close()
        except BaseException as exc:
            mm_close_exc = exc
    fd_close_exc = None
    try:
        os.close(fd)
    except BaseException as exc:
        fd_close_exc = exc
    if primary is not None:
        if mm_close_exc is not None:
            _attach_secondary(primary, mm_close_exc)
        if fd_close_exc is not None:
            _attach_secondary(primary, fd_close_exc)
        raise primary
    # No read error: surface the first cleanup failure after both closes tried.
    if mm_close_exc is not None:
        raise mm_close_exc
    if fd_close_exc is not None:
        raise fd_close_exc
    return rgb, valid
