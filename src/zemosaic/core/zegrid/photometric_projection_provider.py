"""ZM-550-M3d7b — bounded projection reuse provider with direct fallback.

Wraps a photometric provider (``frame_ids`` / ``bboxes`` /
``source_shapes_hw`` / ``read_crop(index, bbox)``) and stages each frame's
already-projected plane exactly once into an ephemeral :class:`ProjectionStore`
beneath a caller-supplied root, under a hard disk budget with protected spare
bytes.

Context lifecycle (single-use)
------------------------------
* ``__enter__`` admits once, before any read: ``required_bytes =
  sum(projection_nbytes(b) for b in provider.bboxes)`` in Python ints
  (projected planes, no pixel allocation), then ``shutil.disk_usage(root).free
  >= required_bytes + reserve_bytes``, then creates a
  :class:`ProjectionStore` with ``max_bytes == required_bytes`` — exactly the
  needed bytes, never more. Any failure (budget, disk probe, free space,
  store-creation OSError) sets an explicit ``fallback_reason``, creates no
  store, and every read operates direct against the wrapped provider.
* The context is **single-use**: a nested or subsequent ``__enter__`` raises
  ``RuntimeError`` before any resource allocation or state change, including
  direct-fallback contexts.
* After ``__exit__`` (or an explicit :meth:`close`), the cache is deactivated:
  reads operate direct, but ``refs`` / ``direct_reads`` / ``cache_hits`` /
  ``staged_bytes`` / ``fallback_reason`` / ``is_admitted`` remain readable for
  diagnostics only. No cache use outside an active context.
* :meth:`close` is public and idempotent: repeated calls are harmless. It
  deactivates the cache immediately, then tears down the owned store. On a
  cleanup failure (e.g. ``tempfile.TemporaryDirectory.cleanup`` raising
  ``PermissionError``) the store is *retained* so the caller can retry
  :meth:`close`; the store reference is cleared only on a successful cleanup.
  ``__exit__`` uses :meth:`close`, preserves body-exception priority
  (Python 3.10 compatible), and performs no automatic retry.

Read path
---------
* The first full-bbox read of a frame calls the wrapped provider exactly once,
  stages the projected RGB+mask plane, retains only the
  :class:`ProjectionRef` and returns the original pixels. Partial reads before
  the first full read go direct and never stage or mark full. Once staged,
  contained crops and full re-reads are served from the staged plane via
  :func:`read_projection_crop` (cache hits), bitwise identical to the
  originals. No decoder, no factor re-application, no image arrays retained.
* On stage OSError only: sticky ``fallback_reason``, every future cache read
  bypassed, exposed refs invalidated, store cleaned at exit, and the already
  computed pixels returned without a second decode. Decoder/provider errors
  (including OSError) always propagate.
* Remaining free space is rechecked before each stage against the next entry
  plus the reserve; shortage triggers the same explicit direct fallback.
* Fail closed on corrupt/truncated cache reads: :func:`read_projection_crop`
  errors propagate, never silently fall back.
* ``last_read_breakdown`` is reset each call, passed through on direct reads,
  zeros on hits.
"""

from __future__ import annotations

import operator
import os
import shutil

import numpy as np

from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    ProjectionStore,
    _attach_secondary,
    projection_nbytes,
    read_projection_crop,
)

__all__ = ["ProjectionReuseProvider"]

_ZERO_BREAKDOWN = {
    "decoded": 0,
    "decode_s": 0.0,
    "reprojected": 0,
    "reproject_s": 0.0,
}


def _validate_budget(value, name: str) -> int:
    """Strict nonnegative plain int (bool rejected), mirroring M3a budget validation."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a plain int, got {value!r}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _check_index(index, n: int) -> int:
    if isinstance(index, (bool, np.bool_)):
        raise ValueError(f"index must be an integer, got bool")
    try:
        index = operator.index(index)
    except TypeError:
        raise ValueError(
            f"index must be an integer, got {type(index).__name__}"
        ) from None
    if index < 0 or index >= n:
        raise ValueError(f"index {index} out of range (0 <= index < {n})")
    return index


def _check_bbox(bbox, footprint) -> tuple[int, int, int, int]:
    """Validate an integral, nonempty, footprint-contained canvas bbox."""
    if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
        raise ValueError(f"bbox must be a 4-tuple of plain ints, got {bbox!r}")
    if any(isinstance(v, bool) for v in bbox) or any(
        not isinstance(v, (int, np.integer)) for v in bbox
    ):
        raise ValueError(f"bbox must be a 4-tuple of plain ints, got {bbox!r}")
    y0, y1, x0, x1 = (int(v) for v in bbox)
    if not (y1 > y0 and x1 > x0):
        raise ValueError(f"bbox {bbox!r} must satisfy y1 > y0 and x1 > x0")
    fy0, fy1, fx0, fx1 = (int(v) for v in footprint)
    if not (fy0 <= y0 and y1 <= fy1 and fx0 <= x0 and x1 <= fx1):
        raise ValueError(
            f"bbox {bbox!r} is not contained in frame footprint "
            f"({fy0}, {fy1}, {fx0}, {fx1})"
        )
    return (y0, y1, x0, x1)


class ProjectionReuseProvider:
    """Projection reuse cache over a photometric provider with direct fallback.

    Single-use context manager: admission (budget + disk probe + store
    creation) runs on entry, before any read; the store is torn down on exit
    or via the public idempotent :meth:`close`.
    """

    def __init__(self, provider, *, root, max_bytes, reserve_bytes) -> None:
        self._max_bytes = _validate_budget(max_bytes, "max_bytes")
        self._reserve_bytes = _validate_budget(reserve_bytes, "reserve_bytes")

        root = os.path.abspath(root)
        if not os.path.isdir(root):
            raise ValueError(f"root must be an existing directory: {root!r}")
        self._root = root

        self._provider = provider
        frame_ids = list(provider.frame_ids)
        bboxes = list(provider.bboxes)
        if len(frame_ids) != len(bboxes):
            raise ValueError(
                "provider.frame_ids and provider.bboxes must have the same "
                f"length, got {len(frame_ids)} and {len(bboxes)}"
            )
        if any(not isinstance(fid, str) or not fid for fid in frame_ids):
            raise ValueError("provider.frame_ids must be non-empty strings")
        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError("provider.frame_ids contains duplicate values")

        checked_bboxes = []
        for bbox in bboxes:
            # projection_nbytes validates integral, nonempty bboxes and returns
            # the exact plane byte count (Python ints, no allocation).
            projection_nbytes(bbox)
            checked_bboxes.append(tuple(int(v) for v in bbox))
        self._bboxes = checked_bboxes
        self._frame_ids = list(frame_ids)
        self._n = len(self._frame_ids)

        source_shapes = getattr(provider, "source_shapes_hw", None)
        if source_shapes is None:
            self._source_shapes_hw = [
                (y1 - y0, x1 - x0) for (y0, y1, x0, x1) in self._bboxes
            ]
        else:
            self._source_shapes_hw = [
                (int(h), int(w)) for (h, w) in source_shapes
            ]

        # Derived before any read, in Python ints (projected, not source). No
        # pixel plane is allocated here.
        self._required_bytes = sum(
            projection_nbytes(b) for b in self._bboxes
        )

        # Lifecycle state.
        self._entered = False   # __enter__ has been invoked at least once
        self._active = False    # context currently open (enter..exit/close)
        self._closed = False    # store cleanup succeeded
        self._store = None
        self._admitted = False
        self._bypass = False
        self._fallback_reason = None

        # Read-only observable state (preserved after exit for diagnostics).
        self._refs: list = [None] * self._n
        self._direct_reads = 0
        self._cache_hits = 0
        self._staged_bytes = 0
        self.last_read_breakdown = None

    # -- context management ---------------------------------------------------

    def __enter__(self):
        """Admit once (single-use). Reject nested/subsequent entry with
        RuntimeError before any allocation or state change."""
        if self._entered or self._closed:
            raise RuntimeError(
                "ProjectionReuseProvider is single-use: __enter__ may only be "
                "called once (nested or re-entry after exit/close is not allowed)"
            )
        self._entered = True
        self._active = True

        required = self._required_bytes
        reason = None
        store = None
        if required > self._max_bytes:
            reason = (
                f"admission refused: required_bytes {required} > "
                f"max_bytes {self._max_bytes} at {self._root!r}"
            )
        else:
            try:
                free = shutil.disk_usage(self._root).free
            except OSError as exc:
                reason = (
                    f"admission refused: disk probe failed for {self._root!r}: {exc}"
                )
            else:
                if free < required + self._reserve_bytes:
                    reason = (
                        f"admission refused: free disk {free} < required_bytes "
                        f"{required} + reserve_bytes {self._reserve_bytes} = "
                        f"{required + self._reserve_bytes} at {self._root!r}"
                    )
        if reason is None:
            if required == 0:
                # Nothing to stage: no store to create.
                store = None
            else:
                try:
                    store = ProjectionStore(self._root, max_bytes=required)
                except OSError as exc:
                    reason = (
                        f"admission refused: store creation failed for "
                        f"{self._root!r}: {exc}"
                    )
                    store = None
        self._store = store
        self._admitted = reason is None
        self._fallback_reason = reason
        return self

    def close(self) -> None:
        """Tear down the owned store; idempotent and safe to call explicitly.

        Deactivates the cache immediately, then attempts store cleanup. On a
        cleanup failure the store is retained so the caller can retry
        :meth:`close`; the store reference is cleared only on success. No
        automatic retry is performed.
        """
        if self._closed:
            return
        # Deactivate the cache immediately: no cache use while teardown is
        # pending or complete.
        self._active = False
        store = self._store
        if store is None:
            self._closed = True
            return
        try:
            store.close()
        except BaseException:
            # Retain the store for an explicit close retry; do not clear
            # _store and do not mark closed.
            raise
        self._store = None
        self._closed = True

    def __exit__(self, exc_type, exc, tb):
        body_exc = exc
        cleanup_exc = None
        try:
            self.close()
        except BaseException as exc:
            cleanup_exc = exc
        # Ensure the cache is deactivated even if close() did not complete.
        self._active = False
        if body_exc is not None:
            if cleanup_exc is not None:
                _attach_secondary(body_exc, cleanup_exc)
            return False
        if cleanup_exc is not None:
            raise cleanup_exc

    # -- cache availability ---------------------------------------------------

    def _cache_available(self) -> bool:
        """Cache reads only while the context is active and not bypassed."""
        return (
            self._active
            and not self._bypass
            and self._store is not None
        )

    # -- read path ------------------------------------------------------------

    def read_crop(self, index: int, bbox: tuple[int, int, int, int]):
        """Read a crop, staging each full frame plane at most once."""
        self.last_read_breakdown = None
        index = _check_index(index, self._n)
        bbox = _check_bbox(bbox, self._bboxes[index])

        provider = self._provider
        full = self._bboxes[index]
        is_full = bbox == full

        def direct_read():
            data, valid = provider.read_crop(index, bbox)
            self._direct_reads += 1
            self.last_read_breakdown = getattr(
                provider, "last_read_breakdown", None
            )
            return data, valid

        if not self._cache_available():
            return direct_read()

        ref = self._refs[index]
        if ref is not None:
            # Cache hit: full re-read or contained crop of the staged plane.
            # Fail closed: a corrupt/truncated entry propagates; it never
            # silently falls back to a direct read.
            data, valid = read_projection_crop(ref, bbox)
            self._cache_hits += 1
            self.last_read_breakdown = dict(_ZERO_BREAKDOWN)
            return data, valid

        if not is_full:
            # First partial read before the full read: direct, never staged,
            # never marked full.
            return direct_read()

        # First full read of this frame: call the original exactly once, stage
        # the already-projected plane, return the original pixels.
        data, valid = provider.read_crop(index, bbox)  # decoder errors propagate
        self._direct_reads += 1
        self.last_read_breakdown = getattr(
            provider, "last_read_breakdown", None
        )
        nbytes = projection_nbytes(full)
        try:
            free = shutil.disk_usage(self._root).free
            if free < nbytes + self._reserve_bytes:
                raise OSError(
                    f"insufficient free disk {free} bytes at {self._root!r} "
                    f"for next entry {nbytes} bytes + reserve "
                    f"{self._reserve_bytes} bytes"
                )
            ref = self._store.stage(index, full, data, valid)
        except OSError as exc:
            # Stage failure only: sticky fallback, bypass all future cache
            # reads, invalidate exposed refs, return already computed pixels
            # without a second decode.
            self._bypass = True
            self._fallback_reason = (
                f"stage failed for frame {self._frame_ids[index]!r} "
                f"(index {index}, bbox {full!r}): {exc}"
            )
            self._refs = [None] * self._n
            return data, valid
        self._refs[index] = ref
        self._staged_bytes = self._store.staged_bytes
        return data, valid

    # -- read-only delegates --------------------------------------------------

    @property
    def frame_ids(self):
        return self._frame_ids

    @property
    def bboxes(self):
        return self._bboxes

    @property
    def source_shapes_hw(self):
        return self._source_shapes_hw

    @property
    def required_bytes(self) -> int:
        return self._required_bytes

    @property
    def refs(self):
        """Read-only snapshot aligned with frames; None where not staged."""
        return tuple(self._refs)

    @property
    def fallback_reason(self):
        """Explicit admission/stage failure reason, None when admitted."""
        return self._fallback_reason

    @property
    def is_admitted(self) -> bool:
        return self._admitted

    @property
    def is_active(self) -> bool:
        """True while the context is open; cache reads require this."""
        return self._active

    @property
    def is_closed(self) -> bool:
        """True once store cleanup has succeeded."""
        return self._closed

    @property
    def direct_reads(self) -> int:
        return self._direct_reads

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @property
    def staged_bytes(self) -> int:
        return self._staged_bytes
