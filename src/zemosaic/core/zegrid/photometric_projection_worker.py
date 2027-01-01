"""ZM-550-M3d7j1 — isolated child primitive for projected photometric planes.

This module is the bounded, spawn-safe execution unit that projects one
photometric frame at a time into a caller-owned shared byte slot. It is the
projection-cache building block for a future parallel cache build (D2 / D2
bis); it is deliberately *not* a scheduler, budget manager or activation path
and performs no store writes in a child.

Design rules (frozen for this lot):

* **Fixed-size caller-owned shared slots.** The parent creates equal-capacity
  ``multiprocessing.get_context("spawn").RawArray("B", capacity)`` shared byte
  arrays and passes the tuple once to :func:`init_projection_worker` via the
  child initializer. Only real multiprocessing ``RawArray('B', ...)``
  instances are accepted: ordinary byte buffers would be copied by spawn
  pickling and silently break shared-memory writes. The parent MUST call
  :func:`prepare_projection_initargs` before spawning and pass its return as
  ``initargs``. Child-side validation alone cannot detect a spawn-side
  ordinary-buffer copy; raw unprepared initargs are outside the supported
  contract. Provenance is checked against each slot's effective address and
  length and its ``_wrapper.create_memoryview()`` origin. No named shared
  memory is used. The child reads the input FITS through the production
  decoder and never writes a projection cache, store or other disk artifact;
  slot writes stay in the caller-owned shared memory.
* **One plane per job.** :class:`ProjectionJob` carries one
  :class:`~zemosaic.core.zegrid.geometry.FrameDescriptor`, the frame's full
  projected canvas bbox and either ``None`` (relative photometry OFF) or one
  finite positive RGB factor triplet for that frame only.
* **Production decode path only.** The child reconstructs a private
  :class:`~zemosaic.core.zegrid.photometric_provider.FitsWcsPhotometricProvider`
  over the single frame with
  ``zemosaic.zemosaic_zegrid_mode._gauge_decode`` as decoder, verifies that the
  provider's sole full bbox equals the submitted bbox, arms the single-frame
  factor through the same path as the pair worker, reads the crop exactly once
  through ``read_crop(0, bbox)`` and copies the raw RGB then bool mask bytes
  into the slot (13 bytes per pixel, no padding, tail untouched). No
  reprojection or normalization math is reimplemented here.
* **Exact byte copy.** The slot prefix is filled as raw C-order RGB bytes
  followed by raw C-order mask bytes. Float32 NaN payloads are copied bitwise.
  A returned :class:`ProjectionResult` contains only compact metadata; no
  arrays, masks or provider state are retained.
* **Exclusive loan and failure protocol.** A slot is lent exclusively to one
  job until that job's matching successful :class:`ProjectionResult`. The
  parent must use only the matching ``future.result()`` and should read views
  through :func:`projection_result_slot_views`; it must never read or stage
  the slot after an exception. Data in a slot is undefined from an error
  until a complete rewrite. The two writes are not an atomic publish and no
  second full-plane copy is made.
* **Fail closed.** Structural validation (worker initialized, job type,
  index/slot/bbox/capacity/factor and the provider's full bbox) completes
  before any decode/read. Errors clear local large references in ``finally``
  blocks of this module's own frames, without manipulating tracebacks.
  Called provider/stream frames and retained external tracebacks may still
  hold arrays. Factors are disarmed on worker init and on every job path.

Child lifecycle
---------------
1. Parent first calls ``prepare_projection_initargs(slots, canvas)`` and uses
   the returned tuple as the spawn initializer args. Process start:
   ``init_projection_worker(slots, canvas)`` once. It clears any previous
   worker state and disarms relative-photometry factors before validation,
   including on failure.
2. Each job: ``project_frame_job(job) -> ProjectionResult``.
3. Process exit: the private provider state dies with the process.

Parent helper
-------------
``projection_slot_views(slot, bbox)`` returns two read-only numpy views over
the slot's valid prefix (RGB then bool mask), not copies. They are valid only
until the slot is reused or mutated; a future parent will feed them to
``ProjectionStore.stage``. ``projection_result_slot_views(job, result, slot)``
requires a matching successful :class:`ProjectionResult` before returning
those views. ``prepare_projection_initargs(slots, canvas)`` performs the
mandatory parent-side provenance validation before spawn.

Public API
----------
``ProjectionJob``, ``ProjectionResult``, ``init_projection_worker``,
``project_frame_job``, ``projection_slot_views``,
``projection_result_slot_views``, ``prepare_projection_initargs``.
"""

from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_worker as _pair_worker
from zemosaic.core.zegrid.photometric_projection_store import projection_nbytes
from zemosaic.core.zegrid.photometric_provider import (
    FitsWcsPhotometricProvider,
    _ValidatingStream,
)

__all__ = [
    "ProjectionJob",
    "ProjectionResult",
    "init_projection_worker",
    "project_frame_job",
    "projection_slot_views",
    "projection_result_slot_views",
    "prepare_projection_initargs",
]


@dataclass(frozen=True)
class ProjectionJob:
    """Pickleable description of one isolated frame-projection job.

    Field semantics:

    * ``index`` — non-negative plain int job ordinal assigned by the future
      parent-side scheduler.
    * ``slot`` — non-negative plain int index into the caller-owned slot tuple.
    * ``frame`` — one :class:`geometry.FrameDescriptor` (no pixels).
    * ``bbox`` — the frame's full projected canvas bbox ``(y0, y1, x0, x1)``.
    * ``relative_factor`` — ``None`` (OFF) or one finite positive RGB triplet
      applied only to this frame by the real decoder.
    """

    index: int
    slot: int
    frame: zg.FrameDescriptor
    bbox: tuple[int, int, int, int]
    relative_factor: tuple[float, float, float] | None


@dataclass(frozen=True)
class ProjectionResult:
    """Frozen compact child result for one :class:`ProjectionJob`.

    Contains only metadata and timings. No image, mask or provider references
    are retained.
    """

    index: int
    slot: int
    frame_id: str
    bbox: tuple[int, int, int, int]
    nbytes: int
    pid: int
    decode_s: float
    reproject_s: float


# ---------------------------------------------------------------------------
# Process-private worker state (populated ONLY by init_projection_worker;
# cleared before each initialization, including failed re-initialization).
# ---------------------------------------------------------------------------

_WORKER_SLOTS = None
_WORKER_CANVAS = None
_WORKER_CAPACITY = None


def _is_plain_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_nonneg_int(value, what: str) -> int:
    if not _is_plain_int(value):
        raise ValueError(f"{what} must be an integer (not bool), got {value!r}")
    value = int(value)
    if value < 0:
        raise ValueError(f"{what} must be >= 0, got {value!r}")
    return value


def _validate_bbox(bbox, what: str, canvas=None) -> tuple[int, int, int, int]:
    if (not isinstance(bbox, (tuple, list)) or len(bbox) != 4
            or any(not _is_plain_int(v) for v in bbox)):
        raise ValueError(
            f"{what} must be a 4-tuple of integers (y0, y1, x0, x1), "
            f"got {bbox!r}"
        )
    y0, y1, x0, x1 = (int(v) for v in bbox)
    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"{what} must be nonempty (y1 > y0 and x1 > x0), got {bbox!r}"
        )
    if canvas is not None:
        height = int(canvas.height)
        width = int(canvas.width)
        if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
            raise ValueError(
                f"{what} {bbox!r} is not contained in canvas "
                f"({height}, {width})"
            )
    return (y0, y1, x0, x1)


def _is_unsigned_byte_format(fmt: str) -> bool:
    # ctypes RawArray exposes memoryview format '<B' on little-endian hosts;
    # numpy uint8/bytearray expose 'B'. Both are one unsigned byte per item.
    return fmt in ("B", "<B", ">B", "=B", "!B")


def _slot_memoryview(obj):
    """Return a validated writable 1-D contiguous unsigned-byte memoryview."""
    try:
        mv = memoryview(obj)
    except TypeError as exc:
        raise TypeError(
            f"slot must expose a writable contiguous unsigned byte buffer, "
            f"got {type(obj).__name__}"
        ) from exc
    try:
        if mv.ndim != 1 or not _is_unsigned_byte_format(mv.format) \
                or mv.itemsize != 1:
            raise ValueError(
                "slot must be a 1-D unsigned byte buffer "
                f"(ndim={mv.ndim}, format={mv.format!r}, "
                f"itemsize={mv.itemsize})"
            )
        if mv.readonly:
            raise ValueError("slot buffer must be writable")
        if not mv.c_contiguous:
            raise ValueError("slot buffer must be C-contiguous")
        if len(mv) <= 0:
            raise ValueError("slot capacity must be positive")
    except BaseException:
        mv.release()
        raise
    return mv


def _slot_address(mv) -> int:
    try:
        return int(ctypes.addressof(ctypes.c_ubyte.from_buffer(mv)))
    except (TypeError, BufferError) as exc:
        raise ValueError("slot must expose a writable buffer") from exc


def _clear_worker_state() -> None:
    global _WORKER_SLOTS, _WORKER_CANVAS, _WORKER_CAPACITY
    slots = _WORKER_SLOTS
    _WORKER_SLOTS = None
    _WORKER_CANVAS = None
    _WORKER_CAPACITY = None
    if slots is not None:
        for mv in slots:
            try:
                mv.release()
            except Exception:
                pass


def _validate_projection_slots(slots, canvas):
    """Validate slots/canvas without mutating worker/parent state.

    Returns ``(tuple_of_memoryviews, capacity)``. The caller owns the
    returned views and must release them. Every slot's effective address and
    length must exactly match its own ``_wrapper.create_memoryview()`` shared
    allocation; a shallow copy or a foreign wrapper is refused.
    """
    if not isinstance(slots, tuple):
        raise TypeError(
            "slots must be a tuple of writable byte buffers, got "
            f"{type(slots).__name__}"
        )
    if not slots:
        raise ValueError("slots must be a non-empty tuple")
    if not isinstance(canvas, zg.GlobalCanvas):
        raise TypeError(
            "canvas must be a geometry.GlobalCanvas, got "
            f"{type(canvas).__name__}"
        )
    canvas_height = canvas.height
    canvas_width = canvas.width
    if not _is_plain_int(canvas_height) or not _is_plain_int(canvas_width):
        raise ValueError("canvas dimensions must be integers")
    if int(canvas_height) <= 0 or int(canvas_width) <= 0:
        raise ValueError("canvas dimensions must be positive")

    from multiprocessing.heap import BufferWrapper  # noqa: PLC0415

    mvs = []
    try:
        capacity = None
        seen_objects = set()
        ranges = []

        for position, obj in enumerate(slots):
            if not (
                isinstance(obj, ctypes.Array)
                and getattr(obj, "_type_", None) is ctypes.c_ubyte
                and isinstance(getattr(obj, "_wrapper", None), BufferWrapper)
            ):
                raise ValueError(
                    f"slots[{position}] must be a multiprocessing "
                    "RawArray('B', capacity) instance; ordinary byte buffers "
                    "are not shared across spawn and are refused"
                )
            mv = _slot_memoryview(obj)
            mvs.append(mv)

            wrapper = getattr(obj, "_wrapper", None)
            wrapper_mv = None
            try:
                try:
                    wrapper_mv = wrapper.create_memoryview()
                except Exception as exc:
                    raise ValueError(
                        f"slots[{position}] shared provenance is unavailable"
                    ) from exc
                if not isinstance(wrapper_mv, memoryview):
                    raise ValueError(
                        f"slots[{position}] shared provenance is not a "
                        "memoryview"
                    )
                if (
                    wrapper_mv.ndim != 1
                    or not _is_unsigned_byte_format(wrapper_mv.format)
                    or wrapper_mv.itemsize != 1
                    or wrapper_mv.readonly
                    or not wrapper_mv.c_contiguous
                ):
                    raise ValueError(
                        f"slots[{position}] shared provenance is invalid"
                    )
                if len(wrapper_mv) != len(mv):
                    raise ValueError(
                        f"slots[{position}] shared provenance length does "
                        "not match its effective slot buffer"
                    )
                if _slot_address(wrapper_mv) != _slot_address(mv):
                    raise ValueError(
                        f"slots[{position}] shared provenance address does "
                        "not match its effective slot buffer"
                    )
            finally:
                if wrapper_mv is not None:
                    try:
                        wrapper_mv.release()
                    except Exception:
                        pass

            obj_id = id(mv.obj)
            if obj_id in seen_objects:
                raise ValueError(
                    f"slots must be distinct and non-aliased; slot {position} "
                    "shares its backing buffer with an earlier slot"
                )
            seen_objects.add(obj_id)
            length = len(mv)
            if capacity is None:
                capacity = length
            elif length != capacity:
                raise ValueError(
                    "slots must have equal capacity: "
                    f"slot {position} has {length}, expected {capacity}"
                )
            start = _slot_address(mv)
            end = start + length
            for other_position, (other_start, other_end) in enumerate(ranges):
                if start < other_end and other_start < end:
                    raise ValueError(
                        "slots must be distinct and non-aliased; slots "
                        f"{other_position} and {position} overlap"
                    )
            ranges.append((start, end))

        return tuple(mvs), int(capacity)
    except BaseException:
        for mv in mvs:
            try:
                mv.release()
            except Exception:
                pass
        raise


def prepare_projection_initargs(slots, canvas):
    """Validate parent-side shared slots and return initializer initargs.

    Parent-only helper to call BEFORE spawning a worker. It validates the
    same tuple/canvas/provenance/capacity/non-alias contract as
    :func:`init_projection_worker` but never mutates worker globals or
    relative-photometry factors. The returned ``(slots, canvas)`` tuple is
    intended for::

        args = prepare_projection_initargs(slots, canvas)
        ProcessPoolExecutor(..., initializer=init_projection_worker,
                            initargs=args)

    Passing raw unprepared ``initargs`` to the initializer is unsupported:
    child-side validation alone cannot detect a spawn-side ordinary-buffer
    copy.
    """
    mvs, _capacity = _validate_projection_slots(slots, canvas)
    try:
        return slots, canvas
    finally:
        for mv in mvs:
            try:
                mv.release()
            except Exception:
                pass


def init_projection_worker(slots, canvas) -> None:
    """Initialize the process-private projection worker (child-only).

    ``slots`` must be a non-empty tuple of distinct, non-overlapping,
    equal-capacity ``multiprocessing`` ``RawArray('B', capacity)`` instances
    whose effective address and length match their own
    ``_wrapper.create_memoryview()`` origin. Other byte buffers -- including
    ``bytearray``, numpy ``uint8`` arrays, plain (non-shared) ``ctypes``
    arrays, ``bytes``, shallow copies, foreign wrappers and mixed tuples --
    are refused with ``ValueError`` before any job can run. ``canvas`` must
    be a :class:`geometry.GlobalCanvas`. Any previous state (including
    memoryviews) is cleared FIRST, and relative-photometry factors are
    disarmed on entry and failure, so a failed re-initialization leaves the
    worker uninitialized with no stale factors. On failure no slot remains
    published and the original exception propagates.
    """
    global _WORKER_SLOTS, _WORKER_CANVAS, _WORKER_CAPACITY

    # Clear stale state first (also leaves a clean slate on failed re-init).
    _clear_worker_state()

    zz = None
    mvs = None
    try:
        from zemosaic import zemosaic_zegrid_mode as zz  # noqa: PLC0415

        zz._arm_relative_photometry_factors(None)
        mvs, capacity = _validate_projection_slots(slots, canvas)
        _WORKER_SLOTS = mvs
        _WORKER_CANVAS = canvas
        _WORKER_CAPACITY = int(capacity)
    except BaseException:
        if mvs is not None:
            for mv in mvs:
                try:
                    mv.release()
                except Exception:
                    pass
        _WORKER_SLOTS = None
        _WORKER_CANVAS = None
        _WORKER_CAPACITY = None
        raise
    finally:
        if zz is not None:
            try:
                zz._arm_relative_photometry_factors(None)
            except Exception:
                pass


def _validate_job(job):
    """Validate a job against the private worker state without any read."""
    if _WORKER_SLOTS is None or _WORKER_CANVAS is None:
        raise RuntimeError("projection worker is not initialized")
    if not isinstance(job, ProjectionJob):
        raise TypeError(f"job must be a ProjectionJob, got {type(job).__name__}")

    index = _validate_nonneg_int(job.index, "job index")
    slot = _validate_nonneg_int(job.slot, "job slot")
    if slot >= len(_WORKER_SLOTS):
        raise ValueError(
            f"job slot {slot} out of range (0 <= slot < {len(_WORKER_SLOTS)})"
        )

    frame = job.frame
    if not isinstance(frame, zg.FrameDescriptor):
        raise TypeError(
            f"job frame must be a FrameDescriptor, got {type(frame).__name__}"
        )
    frame_id = getattr(getattr(frame, "frame_id", None), "logical_path", None)
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError(
            f"job frame carries an invalid logical path: {frame!r}"
        )

    bbox = _validate_bbox(job.bbox, "job bbox", canvas=_WORKER_CANVAS)
    nbytes = projection_nbytes(bbox)
    if nbytes > _WORKER_CAPACITY:
        raise ValueError(
            f"slot capacity {_WORKER_CAPACITY} is smaller than projected "
            f"bbox byte count {nbytes}"
        )

    factor = job.relative_factor
    if factor is None:
        factors = None
    else:
        factors = _pair_worker._validate_relative_factors(
            {frame_id: factor}, [frame_id]
        )
    return index, slot, frame, frame_id, bbox, nbytes, factors


def _parse_read_times(breakdown) -> tuple[float, float]:
    if breakdown is None or not isinstance(breakdown, Mapping):
        raise ValueError(
            "provider last_read_breakdown must be a mapping after read_crop"
        )
    times = []
    for key in ("decode_s", "reproject_s"):
        if key not in breakdown:
            raise ValueError(f"provider last_read_breakdown is missing {key!r}")
        value = breakdown[key]
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"breakdown {key} must be numeric, got {value!r}")
        fval = float(value)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"breakdown {key} invalid: {value!r}")
        times.append(fval)
    return times[0], times[1]


def project_frame_job(job) -> ProjectionResult:
    """Project one validated frame job into its caller-owned slot.

    Fails closed when the worker is uninitialized. Validation (including
    index/slot/bbox/capacity/factor) and the provider's sole full bbox check
    complete before any decode or read. Relative-photometry factors are
    disarmed on entry and in ``finally`` on every path. The crop is read once
    through the production provider; raw RGB then mask bytes are copied into
    the slot's valid prefix and the tail is left untouched. No large local
    array is retained by the compact result; this module clears its own
    large locals in ``finally``, within the traceback limits below.

    Slot protocol: the caller lends one slot exclusively for this job until
    the matching successful :class:`ProjectionResult`. If this function
    raises, no result is published and the parent must never read or stage
    that slot; its bytes are undefined until a complete rewrite. The two
    writes are intentionally not an atomic publish and no second full-plane
    copy is made. ``finally`` clears this module's own large local
    references; called provider/stream frames and external retained
    tracebacks may still hold arrays, and tracebacks are not manipulated.
    """
    zz = None
    rgb = valid = None
    rgb_c = mask_c = None
    slot_mv = None
    slot_array = None
    rgb_view = mask_view = None
    stream = None
    provider = None
    try:
        # Disarm any stale factors on entry, before validation or provider use.
        from zemosaic import zemosaic_zegrid_mode as zz  # noqa: PLC0415

        zz._arm_relative_photometry_factors(None)

        index, slot, frame, frame_id, bbox, nbytes, factors = _validate_job(job)

        provider = FitsWcsPhotometricProvider(
            [frame], _WORKER_CANVAS, zz._gauge_decode
        )
        provider_bboxes = list(provider.bboxes)
        if len(provider_bboxes) != 1:
            raise ValueError(
                "single-frame provider must expose exactly one bbox, got "
                f"{len(provider_bboxes)}"
            )
        provider_bbox = tuple(int(v) for v in provider_bboxes[0])
        if provider_bbox != bbox:
            raise ValueError(
                "job bbox must be the full projected provider bbox "
                f"{provider_bbox!r}, got {bbox!r}"
            )

        # Chunked prefill reprojection on this worker instance only; keeps
        # the projected-workspace bounded for large frames without loosening
        # admission. Disabled by default elsewhere.
        provider._prefill_chunked = True

        # Arm for this single frame only (or keep OFF); the real decoder
        # applies the factor exactly once.
        zz._arm_relative_photometry_factors(factors)

        stream = _ValidatingStream(provider)
        rgb, valid = stream.read_crop(0, bbox)

        height = bbox[1] - bbox[0]
        width = bbox[3] - bbox[2]
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.float32
                or rgb.shape != (height, width, 3)):
            raise ValueError(
                "read_crop must return HWC float32 RGB, got "
                f"dtype={getattr(rgb, 'dtype', None)!r} "
                f"shape={getattr(rgb, 'shape', None)!r}"
            )
        if (not isinstance(valid, np.ndarray) or valid.dtype != np.bool_
                or valid.shape != (height, width)):
            raise ValueError(
                "read_crop must return a 2-D bool mask, got "
                f"dtype={getattr(valid, 'dtype', None)!r} "
                f"shape={getattr(valid, 'shape', None)!r}"
            )

        decode_s, reproject_s = _parse_read_times(
            getattr(provider, "last_read_breakdown", None)
        )

        rgb_c = np.ascontiguousarray(rgb, dtype=np.float32)
        mask_c = np.ascontiguousarray(valid, dtype=np.bool_)
        rgb_nbytes = int(rgb_c.size) * 4
        mask_nbytes = int(mask_c.size)
        if rgb_nbytes + mask_nbytes != nbytes:
            raise ValueError(
                f"projected byte count mismatch: {rgb_nbytes + mask_nbytes} "
                f"!= {nbytes}"
            )

        slot_mv = _WORKER_SLOTS[slot]
        slot_array = np.frombuffer(slot_mv, dtype=np.uint8)
        rgb_view = rgb_c.reshape(-1).view(np.uint8)
        mask_view = mask_c.reshape(-1).view(np.uint8)
        slot_array[:rgb_nbytes] = rgb_view
        slot_array[rgb_nbytes:rgb_nbytes + mask_nbytes] = mask_view

        return ProjectionResult(
            index=index,
            slot=slot,
            frame_id=frame_id,
            bbox=bbox,
            nbytes=int(nbytes),
            pid=os.getpid(),
            decode_s=float(decode_s),
            reproject_s=float(reproject_s),
        )
    finally:
        # Disarm on every exit path, including validation/provider/read failure.
        if zz is not None:
            try:
                zz._arm_relative_photometry_factors(None)
            except Exception:
                pass
        # Drop every large local reference if the exception is retained.
        rgb = valid = None
        rgb_c = mask_c = None
        slot_mv = None
        slot_array = None
        rgb_view = mask_view = None
        stream = None
        provider = None


def projection_slot_views(slot, bbox):
    """Return read-only RGB and mask views over a slot's valid prefix.

    Parent-only helper: validates that ``slot`` is a writable, contiguous,
    unsigned byte buffer large enough for ``bbox`` and returns
    ``(rgb_view, mask_view)`` as read-only numpy views -- not copies.

    ``rgb_view`` has shape ``(height, width, 3)`` and dtype ``float32`` at
    offset 0; ``mask_view`` has shape ``(height, width)`` and dtype ``bool``
    at offset ``height * width * 12``. Both views alias the caller-owned slot:
    they are valid only until that slot is reused or mutated.

    Call this only for a successful matching job result (prefer
    :func:`projection_result_slot_views`), never after a job error. On error
    this frame releases ``mv`` and clears its own ``slot``/``mv``/``rgb``/
    ``mask`` locals; external frames or retained tracebacks are not
    manipulated.
    """
    mv = rgb = mask = None
    try:
        mv = _slot_memoryview(slot)
        checked_bbox = _validate_bbox(bbox, "bbox")
        y0, y1, x0, x1 = checked_bbox
        height = y1 - y0
        width = x1 - x0
        nbytes = projection_nbytes(checked_bbox)
        if len(mv) < nbytes:
            raise ValueError(
                f"slot capacity {len(mv)} is smaller than projected bbox "
                f"byte count {nbytes}"
            )
        rgb_nbytes = height * width * 12
        rgb = np.frombuffer(
            mv, dtype=np.float32, count=height * width * 3, offset=0
        ).reshape(height, width, 3)
        rgb.setflags(write=False)
        mask = np.frombuffer(
            mv, dtype=np.uint8, count=height * width, offset=rgb_nbytes
        ).view(np.bool_).reshape(height, width)
        mask.setflags(write=False)
        return rgb, mask
    except BaseException:
        if mv is not None:
            try:
                mv.release()
            except Exception:
                pass
        rgb = mask = mv = slot = None
        raise


def projection_result_slot_views(job, result, slot):
    """Return parent views only for a successful matching job result.

    ``result`` is mandatory and must be the successful ``ProjectionResult``
    from the matching job's ``future.result()``. The fields ``index``,
    ``slot``, ``frame_id``, ``bbox`` and ``nbytes`` are checked against
    ``job`` before any slot view is created. A slot is loaned exclusively
    until that result; callers must not call this after an error and must
    treat slot bytes as undefined until a complete rewrite.
    """
    if not isinstance(job, ProjectionJob):
        raise TypeError(f"job must be a ProjectionJob, got {type(job).__name__}")
    if not isinstance(result, ProjectionResult):
        raise TypeError(
            "result is required and must be a ProjectionResult, got "
            f"{type(result).__name__}"
        )

    index = _validate_nonneg_int(job.index, "job index")
    job_slot = _validate_nonneg_int(job.slot, "job slot")
    frame = job.frame
    if not isinstance(frame, zg.FrameDescriptor):
        raise TypeError(
            f"job frame must be a FrameDescriptor, got {type(frame).__name__}"
        )
    frame_id = getattr(getattr(frame, "frame_id", None), "logical_path", None)
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError(
            f"job frame carries an invalid logical path: {frame!r}"
        )
    bbox = _validate_bbox(job.bbox, "job bbox")
    nbytes = projection_nbytes(bbox)

    result_index = _validate_nonneg_int(result.index, "result index")
    result_slot = _validate_nonneg_int(result.slot, "result slot")
    result_bbox = _validate_bbox(result.bbox, "result bbox")
    if isinstance(result.nbytes, bool) or not _is_plain_int(result.nbytes):
        raise ValueError(
            f"result nbytes must be an integer, got {result.nbytes!r}"
        )
    if result_index != index:
        raise ValueError(
            f"result index {result_index} does not match job index {index}"
        )
    if result_slot != job_slot:
        raise ValueError(
            f"result slot {result_slot} does not match job slot {job_slot}"
        )
    if result.frame_id != frame_id:
        raise ValueError(
            f"result frame_id {result.frame_id!r} does not match job "
            f"frame_id {frame_id!r}"
        )
    if result_bbox != bbox:
        raise ValueError(
            f"result bbox {result_bbox!r} does not match job bbox {bbox!r}"
        )
    if int(result.nbytes) != nbytes:
        raise ValueError(
            f"result nbytes {result.nbytes!r} does not match job nbytes "
            f"{nbytes}"
        )
    return projection_slot_views(slot, bbox)
