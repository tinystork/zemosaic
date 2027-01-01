"""ZM-550-M3d7j4 — isolated dispatch linking J3 admission to J2 projection pool.

This module is the thin, still-inactive seam between the pure J3 admission
sizing (:mod:`photometric_projection_admission`) and the J2 parent-side
projection pool (:mod:`photometric_projection_pool`). It performs no runtime
wiring, no activation, no scheduler or driver change, no disk admission and no
image decode of its own.

Contract
--------
``try_build_projection_batch`` is called only by a parent that:

* owns a *fresh* :class:`ProjectionStore` whose disk admission was already
  decided elsewhere (this module never stages, closes or clears it), and
* has no live pair pool (projection and pair pools are never simultaneous).

The call validates every structural input **before** any allocation or live
reading:

* aligned non-empty ``frames`` / ``bboxes`` / ``relative_factors`` sequences;
* each frame is a :class:`geometry.FrameDescriptor` with a valid logical path
  and positive integral ``shape_hw`` dimensions;
* each bbox is a 4-tuple of plain integers with nonnegative origins, nonempty
  extent and containment in ``canvas``;
* each per-pose relative factor is ``None`` or an RGB triplet validated by the
  existing pair-worker validation helper;
* ``store`` exposes a callable ``stage``.

Before the first probe it freezes the validated input into immutable,
caller-independent tuples: canonical frozen ``FrameDescriptor`` objects (with
any mutable ``shape_hw`` normalized to an int tuple via
``dataclasses.replace``), normalized bbox tuples and canonical RGB factor
tuples (or ``None``) validated by the existing helper. Later caller mutations
of external lists or sublists cannot change what J3 sizes or what J2 receives.
It derives ``S = max(h * w)`` over those frozen source shapes and ``A =
max(bbox area)`` from those frozen bboxes with Python integer arithmetic (no
images, no decoding), reads ``multiprocessing.current_process().daemon`` and
calls
:func:`plan_projection_admission` with the first live probe and the real
caller caps. A serial decision returns ``(decision, None)`` without allocating.

Otherwise it allocates exactly ``decision.pool_workers`` slots of
``decision.slot_bytes`` bytes with
``multiprocessing.get_context("spawn").RawArray("B", ...)``, takes a second
live probe immediately before the pool, validates that probe strictly through
J3 (a ``0``, a ``bool`` or an exception is never masked) and uses the minimum
of the two valid live values with the same caps. No RAM credit is granted for
the already-allocated slots (conservative) and the worker count can never
increase. If the second decision goes serial, all slot references are released
and ``(decision, None)`` is returned without staging. A reduced worker count
drops every surplus slot reference *before* invoking J2 and passes only the
retained slots to a single J2 :func:`build_projection_batch` call, whose final
decision and refs are returned.

Failure protocol
----------------
There is no retry and no fallback to serial on any exception: the original
exception propagates. This module releases its own references to any slots it
allocated in a ``finally`` block (including a partial allocation). This is
not atomic and makes no RSS promise. Because the store is parent-owned and may
contain partial staged entries after a J2 failure, **the caller must discard
the store after any error**; this module never closes or clears it.
"""

from __future__ import annotations

import dataclasses
import multiprocessing

import numpy as np

from zemosaic.core.zegrid import geometry as zg
from zemosaic.core.zegrid import photometric_pair_worker as _pair_worker
from zemosaic.core.zegrid.photometric_projection_admission import (
    plan_projection_admission,
)
from zemosaic.core.zegrid.photometric_projection_pool import build_projection_batch

__all__ = ["try_build_projection_batch"]


def _is_plain_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_sequence_lengths(frames, bboxes, relative_factors) -> int:
    try:
        n = len(frames)
    except TypeError as exc:
        raise TypeError("frames must be a sized sequence") from exc
    if n == 0:
        raise ValueError("frames must be a non-empty sequence")
    try:
        n_bboxes = len(bboxes)
    except TypeError as exc:
        raise TypeError("bboxes must be a sized sequence") from exc
    if n_bboxes != n:
        raise ValueError(f"bboxes length {n_bboxes} != frames length {n}")
    try:
        n_factors = len(relative_factors)
    except TypeError as exc:
        raise TypeError("relative_factors must be a sized sequence") from exc
    if n_factors != n:
        raise ValueError(
            f"relative_factors length {n_factors} != frames length {n}"
        )
    return n


def _validate_canvas(canvas) -> tuple[int, int]:
    if not isinstance(canvas, zg.GlobalCanvas):
        raise TypeError(
            f"canvas must be a geometry.GlobalCanvas, got "
            f"{type(canvas).__name__}"
        )
    height = canvas.height
    width = canvas.width
    if not _is_plain_int(height) or not _is_plain_int(width):
        raise ValueError("canvas dimensions must be integers")
    height = int(height)
    width = int(width)
    if height <= 0 or width <= 0:
        raise ValueError("canvas dimensions must be positive")
    return height, width


def _validate_frame(frame, position: int):
    if not isinstance(frame, zg.FrameDescriptor):
        raise TypeError(
            f"frames[{position}] must be a FrameDescriptor, got "
            f"{type(frame).__name__}"
        )
    logical_path = getattr(getattr(frame, "frame_id", None), "logical_path", None)
    if not isinstance(logical_path, str) or not logical_path:
        raise ValueError(
            f"frames[{position}] carries an invalid logical path: {frame!r}"
        )
    shape_hw = getattr(frame, "shape_hw", None)
    if (
        not isinstance(shape_hw, (tuple, list))
        or len(shape_hw) != 2
        or any(not _is_plain_int(v) for v in shape_hw)
    ):
        raise ValueError(
            f"frames[{position}].shape_hw must be a (H, W) pair of integers, "
            f"got {shape_hw!r}"
        )
    height, width = int(shape_hw[0]), int(shape_hw[1])
    if height <= 0 or width <= 0:
        raise ValueError(
            f"frames[{position}].shape_hw dimensions must be positive, "
            f"got {shape_hw!r}"
        )
    canonical_shape = (height, width)
    if (
        not isinstance(shape_hw, tuple)
        or shape_hw != canonical_shape
        or any(type(v) is not int for v in shape_hw)
    ):
        frame = dataclasses.replace(frame, shape_hw=canonical_shape)
    return frame, logical_path, height * width


def _validate_bbox(bbox, position: int, canvas_height: int, canvas_width: int):
    if (
        not isinstance(bbox, (tuple, list))
        or len(bbox) != 4
        or any(not _is_plain_int(v) for v in bbox)
    ):
        raise ValueError(
            f"bboxes[{position}] must be a 4-tuple of integers "
            f"(y0, y1, x0, x1), got {bbox!r}"
        )
    y0, y1, x0, x1 = (int(v) for v in bbox)
    if y0 < 0 or x0 < 0:
        raise ValueError(
            f"bboxes[{position}] origins must be >= 0, got {bbox!r}"
        )
    if y1 <= y0 or x1 <= x0:
        raise ValueError(
            f"bboxes[{position}] must be nonempty (y1 > y0 and x1 > x0), "
            f"got {bbox!r}"
        )
    if not (0 <= y0 < y1 <= canvas_height and 0 <= x0 < x1 <= canvas_width):
        raise ValueError(
            f"bboxes[{position}] {bbox!r} is not contained in canvas "
            f"({canvas_height}, {canvas_width})"
        )
    return (y0, y1, x0, x1), (y1 - y0) * (x1 - x0)


def _validate_relative_factor(factor, frame_id: str):
    if factor is None:
        return None
    validated = _pair_worker._validate_relative_factors(
        {frame_id: factor}, [frame_id]
    )
    return validated[frame_id]


def _validate_inputs(
    *,
    frames,
    bboxes,
    relative_factors,
    canvas,
    store,
):
    """Validate all structural input and freeze it before any probe.

    Returns ``(n, S, A, frozen_frames, frozen_bboxes, frozen_factors)`` where
    the frozen sequences are immutable tuples independent of caller lists and
    sublists. J3 sizing and the J2 call both derive strictly from these.
    """
    n = _validate_sequence_lengths(frames, bboxes, relative_factors)
    canvas_height, canvas_width = _validate_canvas(canvas)
    if not callable(getattr(store, "stage", None)):
        raise TypeError(
            "store must expose a callable stage(index, bbox, rgb, valid)"
        )

    max_source_px = 0
    max_bbox_px = 0
    frozen_frames = []
    frozen_bboxes = []
    frozen_factors = []
    for position in range(n):
        frame, frame_id, source_px = _validate_frame(
            frames[position], position
        )
        bbox, bbox_px = _validate_bbox(
            bboxes[position], position, canvas_height, canvas_width
        )
        factor = _validate_relative_factor(
            relative_factors[position], frame_id
        )
        if source_px > max_source_px:
            max_source_px = source_px
        if bbox_px > max_bbox_px:
            max_bbox_px = bbox_px
        frozen_frames.append(frame)
        frozen_bboxes.append(bbox)
        frozen_factors.append(factor)
    return (
        n,
        max_source_px,
        max_bbox_px,
        tuple(frozen_frames),
        tuple(frozen_bboxes),
        tuple(frozen_factors),
    )


def try_build_projection_batch(
    *,
    frames,
    bboxes,
    relative_factors,
    canvas,
    store,
    serial_peak_bytes,
    ram_budget_bytes,
    live_available_bytes_fn,
    cpu_slots,
    requested_workers,
    legacy_worker_limit,
):
    """Admit, allocate and run one projection batch through J3 then J2.

    See the module docstring for the full contract. Returns
    ``(final_decision, refs)`` where ``final_decision`` is the J3
    :class:`ProjectionAdmission` from the second probe (or the first when the
    first is serial) and ``refs`` is either the tuple returned by one J2 call
    or ``None`` when the final decision is serial. Any exception propagates
    without retry; the caller must discard the store after an error.
    """
    (
        n,
        max_source_px,
        max_bbox_px,
        frozen_frames,
        frozen_bboxes,
        frozen_factors,
    ) = _validate_inputs(
        frames=frames,
        bboxes=bboxes,
        relative_factors=relative_factors,
        canvas=canvas,
        store=store,
    )

    parent_daemon = multiprocessing.current_process().daemon

    def _plan(live_available_bytes):
        return plan_projection_admission(
            serial_peak_bytes=serial_peak_bytes,
            max_source_px=max_source_px,
            max_bbox_px=max_bbox_px,
            frame_count=n,
            ram_budget_bytes=ram_budget_bytes,
            live_available_bytes=live_available_bytes,
            cpu_slots=cpu_slots,
            requested_workers=requested_workers,
            legacy_worker_limit=legacy_worker_limit,
            parent_daemon=parent_daemon,
            prefill_chunked=True,
        )

    probe1 = live_available_bytes_fn()
    decision1 = _plan(probe1)
    if decision1.pool_workers == 0:
        return decision1, None

    slots = []
    selected = None
    try:
        spawn_context = multiprocessing.get_context("spawn")
        slot_bytes = int(decision1.slot_bytes)
        for _ in range(decision1.pool_workers):
            slots.append(spawn_context.RawArray("B", slot_bytes))

        # Second live probe immediately before the pool. The raw probe is
        # validated strictly by J3 itself: 0, bool or a raising probe are never
        # masked here. No RAM credit is given for the already-allocated slots.
        probe2 = live_available_bytes_fn()
        decision2 = _plan(probe2)
        if decision2.live_available_bytes <= decision1.live_available_bytes:
            final_decision = decision2
        else:
            # The second probe is higher: the minimum is the first probe, whose
            # decision was already computed with the same caps. Never increase.
            final_decision = decision1

        if final_decision.pool_workers == 0:
            return final_decision, None

        selected = tuple(slots[: final_decision.pool_workers])
        # Drop every surplus slot reference before J2 runs; only the retained
        # k slots stay alive for the duration of the batch.
        slots.clear()
        refs = build_projection_batch(
            frames=frozen_frames,
            bboxes=frozen_bboxes,
            relative_factors=frozen_factors,
            canvas=canvas,
            store=store,
            slots=selected,
        )
        return final_decision, refs
    finally:
        # Release this module's own references to the slots (including a
        # partial allocation) without masking the original exception.
        selected = None
        slots.clear()
