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
    ProjectionStoreError,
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


class _PrefillStoreProxy:
    """Synchronous store proxy for one explicit prefill attempt.

    Enforces, before every stage, that free space at the context root is at
    least ``nbytes + reserve_bytes``, checks index/bbox/no-duplicate, stages
    only into the real parent store and keeps the produced refs by index until
    the caller verifies the complete tuple.
    """

    __slots__ = (
        "_store",
        "_bboxes",
        "_root",
        "_reserve_bytes",
        "_on_staged",
        "_n",
        "_disk_error",
        "_zemosaic_projection_pool_stopped",
        "staged",
    )

    def __init__(
        self, store, *, bboxes, root, reserve_bytes, on_staged=None
    ) -> None:
        if on_staged is not None and not callable(on_staged):
            raise TypeError(
                f"on_staged must be callable or None, got {on_staged!r}"
            )
        self._store = store
        self._bboxes = bboxes
        self._root = root
        self._reserve_bytes = reserve_bytes
        self._on_staged = on_staged
        self._n = len(bboxes)
        # Exact exception object raised by this proxy for a disk probe,
        # reserve or real store.stage OSError only. Cleared by the caller.
        self._disk_error = None
        # Positive stop witness: no pool error path ran yet.
        self._zemosaic_projection_pool_stopped = True
        self.staged: dict[int, ProjectionRef] = {}

    def stage(self, index, bbox, rgb, valid):
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ProjectionStoreError(
                f"prefill stage index must be an integer, got {index!r}"
            )
        index = int(index)
        if index < 0 or index >= self._n:
            raise ProjectionStoreError(
                f"prefill stage index {index} out of range (0 <= index < {self._n})"
            )
        if (
            not isinstance(bbox, (tuple, list))
            or len(bbox) != 4
            or any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer))
                for v in bbox
            )
        ):
            raise ProjectionStoreError(
                f"prefill stage bbox must be a 4-tuple of plain ints, got {bbox!r}"
            )
        bbox = tuple(int(v) for v in bbox)
        expected = self._bboxes[index]
        if bbox != expected:
            raise ProjectionStoreError(
                f"prefill stage bbox {bbox!r} does not match expected "
                f"{expected!r} for index {index}"
            )
        if index in self.staged:
            raise ProjectionStoreError(
                f"prefill stage index {index} already staged"
            )
        nbytes = projection_nbytes(expected)
        try:
            free = shutil.disk_usage(self._root).free
        except OSError as exc:
            self._disk_error = exc
            raise
        if free < nbytes + self._reserve_bytes:
            exc = OSError(
                f"insufficient free disk {free} bytes at {self._root!r} for "
                f"prefill stage {index} ({nbytes} bytes + reserve "
                f"{self._reserve_bytes} bytes)"
            )
            self._disk_error = exc
            raise exc
        try:
            ref = self._store.stage(index, expected, rgb, valid)
        except OSError as exc:
            self._disk_error = exc
            raise
        if (
            not isinstance(ref, ProjectionRef)
            or ref.index != index
            or tuple(int(v) for v in ref.bbox) != expected
            or ref.nbytes != nbytes
        ):
            raise ProjectionStoreError(
                f"prefill store returned an inconsistent ProjectionRef for "
                f"index {index}: {ref!r}"
            )
        self.staged[index] = ref
        # Parent-only notification strictly AFTER validation and real insertion
        # into self.staged: (monotone written count, frame index).
        if self._on_staged is not None:
            self._on_staged(len(self.staged), index)
        return ref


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
        self._prefill_attempted = False
        self._prefill_in_progress = False
        self._prefill_disk_failed = False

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
        if self._prefill_in_progress:
            raise RuntimeError(
                "read_crop is not reentrant while try_prefill is running"
            )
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

    # -- explicit prefill (J5, inactive unless called) ------------------------

    def try_prefill(
        self,
        *,
        serial_peak_bytes,
        ram_budget_bytes,
        live_available_bytes_fn,
        cpu_slots,
        requested_workers,
        legacy_worker_limit,
        on_staged=None,
    ):
        """One explicit, opt-in prefill attempt through J4, before any read.

        Only valid once in an active, fresh (no read yet) context. Returns the
        J3 decision when J4 ran, or ``None`` when the initial disk admission
        had already been refused (no J4 call, context stays direct). A serial
        J4 decision leaves the lazy read path unchanged (no refs published).
        On any error, stage failure, inconsistency or factor drift no ref is
        exposed, the cache is bypassed with an explicit reason, the store is
        abandoned via close (retryable) and the original exception propagates.
        """
        if self._prefill_in_progress:
            raise RuntimeError("ProjectionReuseProvider.try_prefill is not reentrant")
        if self._prefill_attempted:
            raise RuntimeError(
                "ProjectionReuseProvider.try_prefill is single-use per context"
            )
        if not self._active or self._closed:
            raise RuntimeError(
                "ProjectionReuseProvider.try_prefill requires an active context"
            )
        if (
            self._direct_reads
            or self._cache_hits
            or self._staged_bytes
            or any(ref is not None for ref in self._refs)
        ):
            raise RuntimeError(
                "ProjectionReuseProvider.try_prefill requires a fresh context "
                "before any read"
            )
        if on_staged is not None and not callable(on_staged):
            raise TypeError(
                f"on_staged must be callable or None, got {on_staged!r}"
            )

        # Single attempt, even when admission was already refused.
        self._prefill_attempted = True
        if not self._admitted or self._store is None:
            # Initial disk admission refused: keep direct, never call J4.
            return None

        self._prefill_in_progress = True
        proxy = None
        try:
            # Local imports: opt-in only, no import cycle.
            from zemosaic import zemosaic_zegrid_mode as zz
            from zemosaic.core.zegrid import geometry as zg
            from zemosaic.core.zegrid import photometric_pair_runtime as ppr
            from zemosaic.core.zegrid.photometric_provider import (
                FitsWcsPhotometricProvider,
            )
            from zemosaic.core.zegrid.photometric_projection_dispatch import (
                try_build_projection_batch,
            )

            provider = self._provider
            if type(provider) is not FitsWcsPhotometricProvider:
                raise ValueError(
                    "projection prefill requires an exact "
                    "FitsWcsPhotometricProvider (no custom provider)"
                )
            if getattr(provider, "_decode_fn", None) is not zz._gauge_decode:
                raise ValueError(
                    "projection prefill requires decode_fn is "
                    "zemosaic_zegrid_mode._gauge_decode (no custom decoder)"
                )

            frames = tuple(provider._frames)
            canvas = provider._canvas
            self._verify_fits_identity(frames, canvas, zg)

            snapshot = ppr._snapshot_parent_factors(frames)
            if snapshot is None:
                relative_factors = tuple(None for _ in range(self._n))
            else:
                converted = []
                for fid in self._frame_ids:
                    if fid not in snapshot:
                        raise RuntimeError(
                            "projection prefill: factor snapshot is missing "
                            f"frame {fid!r}"
                        )
                    converted.append(snapshot[fid])
                relative_factors = tuple(converted)

            proxy = _PrefillStoreProxy(
                self._store,
                bboxes=tuple(self._bboxes),
                root=self._root,
                reserve_bytes=self._reserve_bytes,
                on_staged=on_staged,
            )
            decision, refs = try_build_projection_batch(
                frames=frames,
                bboxes=tuple(self._bboxes),
                relative_factors=relative_factors,
                canvas=canvas,
                store=proxy,
                serial_peak_bytes=serial_peak_bytes,
                ram_budget_bytes=ram_budget_bytes,
                live_available_bytes_fn=live_available_bytes_fn,
                cpu_slots=cpu_slots,
                requested_workers=requested_workers,
                legacy_worker_limit=legacy_worker_limit,
            )

            pool_workers = getattr(decision, "pool_workers", None)
            if isinstance(pool_workers, bool) or not isinstance(
                pool_workers, (int, np.integer)
            ):
                raise RuntimeError(
                    "projection prefill: J4 returned a decision without a "
                    f"valid pool_workers: {pool_workers!r}"
                )
            pool_workers = int(pool_workers)
            if pool_workers == 0:
                if refs is not None or proxy.staged or self._store.staged_bytes != 0:
                    raise RuntimeError(
                        "projection prefill: serial J4 decision with staged "
                        "entries or refs"
                    )
                verified_refs = None
            else:
                verified_refs = self._verify_prefilled_refs(refs, proxy)

            # Revalidate factors after J4 even when the decision is serial and
            # before any ref is exposed.
            ppr._verify_parent_factors(frames, snapshot)

            if pool_workers != 0:
                self._refs = list(verified_refs)
                self._staged_bytes = self._store.staged_bytes
            return decision
        except BaseException as exc:
            disk_attested = False
            if proxy is not None:
                disk_attested = (
                    exc is proxy._disk_error
                    and getattr(
                        proxy, "_zemosaic_projection_pool_stopped", True
                    ) is True
                    and getattr(
                        exc, "_zemosaic_projection_pool_stopped", True
                    ) is True
                )
                proxy._disk_error = None
            self._invalidate_prefill(exc)
            if disk_attested and self._closed:
                self._prefill_disk_failed = True
            raise
        finally:
            self._prefill_in_progress = False

    def _verify_fits_identity(self, frames, canvas, zg) -> None:
        """Check provider frames/canvas/bboxes/shapes against the context."""
        if len(frames) != self._n:
            raise RuntimeError(
                f"projection prefill: provider frames count {len(frames)} != "
                f"{self._n}"
            )
        provider = self._provider
        if tuple(provider.frame_ids) != tuple(self._frame_ids):
            raise RuntimeError(
                "projection prefill: provider frame_ids/order changed since "
                "context entry"
            )
        provider_bboxes = tuple(
            tuple(int(v) for v in bbox) for bbox in provider.bboxes
        )
        if provider_bboxes != tuple(self._bboxes):
            raise RuntimeError(
                "projection prefill: provider bboxes/order changed since "
                "context entry"
            )
        provider_shapes = tuple(
            (int(h), int(w)) for h, w in provider.source_shapes_hw
        )
        if provider_shapes != tuple(self._source_shapes_hw):
            raise RuntimeError(
                "projection prefill: provider source_shapes_hw changed since "
                "context entry"
            )
        if not isinstance(canvas, zg.GlobalCanvas):
            raise RuntimeError(
                "projection prefill: provider canvas is not a "
                "geometry.GlobalCanvas"
            )
        height, width = int(canvas.height), int(canvas.width)
        if height <= 0 or width <= 0:
            raise RuntimeError(
                "projection prefill: provider canvas dimensions must be positive"
            )
        for position, frame in enumerate(frames):
            logical_path = getattr(
                getattr(frame, "frame_id", None), "logical_path", None
            )
            if logical_path != self._frame_ids[position]:
                raise RuntimeError(
                    "projection prefill: provider frame identity/order changed "
                    f"at position {position}"
                )
            shape_hw = getattr(frame, "shape_hw", None)
            if not isinstance(shape_hw, (tuple, list)) or len(shape_hw) != 2:
                raise RuntimeError(
                    "projection prefill: frame shape_hw is invalid at position "
                    f"{position}"
                )
            frame_shape = (int(shape_hw[0]), int(shape_hw[1]))
            if frame_shape != self._source_shapes_hw[position]:
                raise RuntimeError(
                    "projection prefill: frame shape_hw does not match the "
                    f"context at position {position}"
                )
            y0, y1, x0, x1 = self._bboxes[position]
            if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
                raise RuntimeError(
                    f"projection prefill: bbox {self._bboxes[position]!r} is "
                    "not contained in canvas"
                )

    def _verify_prefilled_refs(self, refs, proxy):
        """Verify the complete J4 ref tuple against the actually staged refs."""
        if not isinstance(refs, tuple):
            raise RuntimeError("projection prefill: J4 refs must be a tuple")
        if len(refs) != self._n:
            raise RuntimeError(
                f"projection prefill: refs length {len(refs)} != {self._n}"
            )
        if len(proxy.staged) != self._n or set(proxy.staged) != set(range(self._n)):
            raise RuntimeError(
                "projection prefill: staged entries are incomplete or contain "
                "duplicates"
            )
        total = 0
        verified = []
        for index, ref in enumerate(refs):
            staged = proxy.staged.get(index)
            if not isinstance(ref, ProjectionRef) or staged is None or ref != staged:
                raise RuntimeError(
                    "projection prefill: returned ref does not match the ref "
                    f"actually staged for index {index}"
                )
            if ref.index != index:
                raise RuntimeError(
                    "projection prefill: ref index mismatch at index "
                    f"{index}: {ref.index}"
                )
            if tuple(int(v) for v in ref.bbox) != self._bboxes[index]:
                raise RuntimeError(
                    "projection prefill: ref bbox mismatch at index "
                    f"{index}: {ref.bbox!r}"
                )
            nbytes = projection_nbytes(self._bboxes[index])
            if ref.nbytes != nbytes:
                raise RuntimeError(
                    "projection prefill: ref nbytes mismatch at index "
                    f"{index}: {ref.nbytes} != {nbytes}"
                )
            total += ref.nbytes
            verified.append(ref)
        if total != self._required_bytes:
            raise RuntimeError(
                f"projection prefill: total refs bytes {total} != "
                f"required_bytes {self._required_bytes}"
            )
        if self._store.staged_bytes != self._required_bytes:
            raise RuntimeError(
                f"projection prefill: store staged_bytes "
                f"{self._store.staged_bytes} != required_bytes "
                f"{self._required_bytes}"
            )
        return tuple(verified)

    def _invalidate_prefill(self, exc) -> None:
        """Bypass the cache, abandon the store and keep ``exc`` primary."""
        self._bypass = True
        self._fallback_reason = f"prefill failed: {exc}"
        self._refs = [None] * self._n
        self._staged_bytes = 0
        if self._closed:
            return
        try:
            self.close()
        except BaseException as cleanup_exc:
            _attach_secondary(exc, cleanup_exc)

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
    def prefill_disk_failed(self) -> bool:
        """Read-only: True only after an attested disk-stage OSError, with
        successful cleanup and a confirmed pool stop."""
        return self._prefill_disk_failed

    @property
    def direct_reads(self) -> int:
        return self._direct_reads

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @property
    def staged_bytes(self) -> int:
        return self._staged_bytes
