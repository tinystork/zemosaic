"""ZM-550-M3 — common post-offset photometric weight pass.

This module makes the historical per-frame weight pass (M3e1,
:mod:`zemosaic.core.zegrid.photometric_historical_weights`) directly
callable by the two photometric solvers through the same Step-A read
contract: ``read_frame(i, bboxes[i])`` on each frame's full canvas bbox.

It performs no science of its own and keeps no state:

* one read per eligible frame, in ascending physical index order, on the
  full bbox extent (never an intersection),
* exactly one :func:`measure_frame_noise_weight` call per read,
* a single global :func:`normalize_active_weights` over the collected raw
  weights,
* no cache, no input mutation, no intersection criterion, no threshold and
  no per-component renormalization.

Two orders are deliberately distinct:

* the *physical read order* is the ascending frame index order used by the
  historical series path (one ``read_frame`` call per eligible pose);
* the *consumption order* is the order in which measured results are
  delivered to ``on_measured``/``consume``. It matches the physical read
  order for the series path and is parent-determined for the cached hook
  path (future K3 adapter). The pass records results by index in delivery
  order and never reorders reads to match consumption.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zemosaic.core.canonical_stacking import (
    CanonicalStackFailure,
    CanonicalStackValidationError,
)
from zemosaic.core.zegrid.photometric_historical_weights import (
    FrameNoiseWeight,
    measure_frame_noise_weight,
    normalize_active_weights,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    read_projection_crop,
)

__all__ = [
    "HistoricalWeightPass",
    "measure_historical_weight_pass",
]

_BBOX_DIMS = 4
_RGB_CHANNELS = 3


def _measure_cached_frame_weight(
    ref: ProjectionRef, offset_rgb: tuple[float, float, float]
) -> tuple[int, FrameNoiseWeight]:
    """Measure one eligible pose from a published read-only reference.

    ``ref`` is validated by the parent before this call; this function
    measures a single pose without normalization and never mutates the
    store. Raises :class:`CanonicalStackValidationError` if ``ref`` is not
    a :class:`ProjectionRef`, before any read.
    """
    if not isinstance(ref, ProjectionRef):
        raise CanonicalStackValidationError(
            f"ref must be a ProjectionRef, got {type(ref).__name__}"
        )
    data = valid = None
    try:
        data, valid = read_projection_crop(ref, ref.bbox)
        return ref.index, measure_frame_noise_weight(data, valid, offset_rgb)
    finally:
        data = valid = None


@dataclass(frozen=True)
class HistoricalWeightPass:
    """Result of the common post-offset weight pass.

    Every array has length ``n = len(bboxes)``. ``noise_sigma`` and
    ``raw_weights`` hold the exact M3e1 per-frame measurements on active
    frames and ``NaN`` elsewhere; ``weights`` is the global
    ``normalize_active_weights(raw_weights, active)`` result (maximum
    ``1.0`` over active frames, exactly ``0.0`` elsewhere); ``active``
    selects the frames that passed the local quality check; ``reasons[i]``
    is ``None`` on success or the local quality failure reason otherwise
    (``None`` for non-eligible frames).
    """

    noise_sigma: np.ndarray
    raw_weights: np.ndarray
    weights: np.ndarray
    active: np.ndarray
    reasons: tuple[str | None, ...]


def _validate_bboxes(bboxes, n):
    if not isinstance(bboxes, (list, tuple)):
        raise CanonicalStackValidationError(
            f"bboxes must be a list of {n} (y0, y1, x0, x1) bboxes, "
            f"got {type(bboxes).__name__}"
        )
    if len(bboxes) != n:
        raise CanonicalStackValidationError(
            f"bboxes must have length {n}, got {len(bboxes)}"
        )
    normalized = []
    for i, bbox in enumerate(bboxes):
        if not isinstance(bbox, (list, tuple)) or len(bbox) != _BBOX_DIMS:
            raise CanonicalStackValidationError(
                f"bboxes[{i}] must be a (y0, y1, x0, x1) tuple, got {bbox!r}"
            )
        y0, y1, x0, x1 = bbox
        if (
            isinstance(y0, (bool, np.bool_))
            or isinstance(y1, (bool, np.bool_))
            or isinstance(x0, (bool, np.bool_))
            or isinstance(x1, (bool, np.bool_))
            or not isinstance(y0, (int, np.integer))
            or not isinstance(y1, (int, np.integer))
            or not isinstance(x0, (int, np.integer))
            or not isinstance(x1, (int, np.integer))
        ):
            raise CanonicalStackValidationError(
                f"bboxes[{i}] must contain integers, got {bbox!r}"
            )
        if not (y1 > y0 and x1 > x0):
            raise CanonicalStackValidationError(
                f"bboxes[{i}] must satisfy y1 > y0 and x1 > x0, got {bbox!r}"
            )
        normalized.append((int(y0), int(y1), int(x0), int(x1)))
    return normalized


def _validate_offsets(offsets_rgb, n, eligible):
    if not isinstance(offsets_rgb, np.ndarray):
        raise CanonicalStackValidationError(
            f"offsets_rgb must be a numpy array, got {type(offsets_rgb).__name__}"
        )
    if offsets_rgb.dtype != np.dtype(np.float64):
        raise CanonicalStackValidationError(
            f"offsets_rgb must have dtype float64, got {offsets_rgb.dtype}"
        )
    if offsets_rgb.ndim != 2 or offsets_rgb.shape != (n, _RGB_CHANNELS):
        raise CanonicalStackValidationError(
            f"offsets_rgb must have shape ({n}, {_RGB_CHANNELS}), "
            f"got {offsets_rgb.shape}"
        )
    if not np.all(np.isfinite(offsets_rgb[eligible])):
        raise CanonicalStackValidationError(
            "offsets_rgb must be finite for every eligible frame"
        )


def _validate_eligible(eligible, n):
    if not isinstance(eligible, np.ndarray):
        raise CanonicalStackValidationError(
            f"eligible must be a numpy array, got {type(eligible).__name__}"
        )
    if eligible.dtype != np.bool_:
        raise CanonicalStackValidationError(
            f"eligible must have bool dtype, got {eligible.dtype}"
        )
    if eligible.ndim != 1 or eligible.shape != (n,):
        raise CanonicalStackValidationError(
            f"eligible must have shape ({n},), got {eligible.shape}"
        )


def measure_historical_weight_pass(
    read_frame,
    bboxes,
    offsets_rgb,
    eligible,
    *,
    on_measured=None,
    _try_cached=None,
) -> HistoricalWeightPass:
    """Measure the common post-offset historical weight pass for one stack.

    Parameters
    ----------
    read_frame:
        Callable ``read_frame(i, bbox) -> (data, valid)`` reading frame ``i``
        on the full canvas bbox ``(y0, y1, x0, x1)`` (Step-A contract).
    bboxes:
        List of ``n`` bboxes, one per frame; ``n = len(bboxes)``.
    offsets_rgb:
        ``np.ndarray`` float64 shape ``(n, 3)`` of historical per-channel
        offsets. Only eligible rows must be finite; non-eligible rows may be
        ``NaN`` and are never read.
    eligible:
        ``np.ndarray`` bool shape ``(n,)``. Non-eligible frames are skipped:
        no read, ``NaN`` sigma/raw weight, final weight ``0``, inactive,
        ``reason None``.
    on_measured:
        Optional callback called once with ``i`` per completed measurement
        (quality failures included), never for non-eligible frames.
    _try_cached:
        Optional parent-supplied hook for the cached path (future K3
        adapter, not the executor here). When provided, it is called
        exactly once with ``bboxes=tuple(bboxes)``, ``offsets_rgb`` and
        ``eligible`` as independent copies, and ``consume``, a synchronous
        callback ``consume(i, result)`` delivering measured results.
        ``consume`` validates each delivery *before* recording:
        ``type(i) is int``, the next position in the expected
        eligible-index order without overshoot, and
        ``isinstance(result, FrameNoiseWeight)``; anything else raises
        :class:`RuntimeError`. The hook must return a strict bool:
        ``True`` only when every expected index was received, ``False``
        only when none was received (series fallback); any other result
        raises :class:`RuntimeError` before any fallback or normalization.
        Exceptions raised by the hook or by ``on_measured`` propagate
        without retry. When ``None`` (default), the historical series
        behavior is unchanged.

    Returns
    -------
    HistoricalWeightPass
        Frozen result with arrays of length ``n``.
    """
    if not callable(read_frame):
        raise CanonicalStackValidationError(
            f"read_frame must be callable, got {type(read_frame).__name__}"
        )
    if on_measured is not None and not callable(on_measured):
        raise CanonicalStackValidationError(
            f"on_measured must be None or callable, got {type(on_measured).__name__}"
        )
    if _try_cached is not None and not callable(_try_cached):
        raise CanonicalStackValidationError(
            f"_try_cached must be None or callable, got {type(_try_cached).__name__}"
        )

    if not isinstance(bboxes, (list, tuple)):
        raise CanonicalStackValidationError(
            f"bboxes must be a list of (y0, y1, x0, x1) bboxes, "
            f"got {type(bboxes).__name__}"
        )
    n = len(bboxes)
    bboxes = _validate_bboxes(bboxes, n)

    if not isinstance(offsets_rgb, np.ndarray):
        raise CanonicalStackValidationError(
            f"offsets_rgb must be a numpy array, got {type(offsets_rgb).__name__}"
        )
    _validate_eligible(eligible, n)
    _validate_offsets(offsets_rgb, n, eligible)

    noise_sigma = np.full(n, np.nan, dtype=np.float64)
    raw_weights = np.full(n, np.nan, dtype=np.float64)
    active = np.zeros(n, dtype=bool)
    reasons: list = [None] * n

    def record(i, result):
        """Record one measured result by index for either path.

        Writes the same arrays as the historical series path: raw
        measurements on success, the quality failure reason otherwise, and
        notifies ``on_measured``. Called once per delivered result, in
        consumption order for the hook path and in physical read order for
        the series path.
        """
        if result.reason is None:
            noise_sigma[i] = float(result.noise_sigma)
            raw_weights[i] = float(result.raw_weight)
            active[i] = True
        else:
            # Local quality failure: keep the reason, inactive, zero weight.
            reasons[i] = result.reason
        if on_measured is not None:
            on_measured(i)

    handled = False

    if _try_cached is not None:
        # Freeze the validated inputs behind independent copies: a parent
        # probe mutating the original arrays must not disturb the series
        # fallback.
        eligible = eligible.copy()
        offsets_rgb = offsets_rgb.copy()

        # Eligible indices in ascending physical index order.
        expected = tuple(i for i in range(n) if eligible[i])

        if expected:
            received = 0

            def consume(i, result):
                nonlocal received
                if type(i) is not int:
                    raise RuntimeError(
                        f"consume index must be int, got {type(i).__name__}"
                    )
                if received >= len(expected):
                    raise RuntimeError(
                        f"unexpected extra result for index {i!r}"
                    )
                if i != expected[received]:
                    raise RuntimeError(
                        f"consume index {i!r} out of order: expected "
                        f"{expected[received]!r}"
                    )
                if not isinstance(result, FrameNoiseWeight):
                    raise RuntimeError(
                        f"consume result must be FrameNoiseWeight, "
                        f"got {type(result).__name__}"
                    )
                # Commit the delivery before recording.
                received += 1
                record(i, result)

            ok = _try_cached(
                bboxes=tuple(bboxes),
                offsets_rgb=offsets_rgb.copy(),
                eligible=eligible.copy(),
                consume=consume,
            )
            if ok is True:
                if received != len(expected):
                    raise RuntimeError(
                        "_try_cached returned True without delivering "
                        f"every expected index ({received}/{len(expected)})"
                    )
                handled = True
            elif ok is False:
                if received != 0:
                    raise RuntimeError(
                        f"_try_cached returned False after delivering "
                        f"{received} result(s)"
                    )
                handled = False
            else:
                raise RuntimeError(
                    f"_try_cached must return a strict bool, "
                    f"got {type(ok).__name__}"
                )
        # No eligible frame: no hook call, no read; the historical "no
        # active frame" error is preserved at normalization.

    if not handled:
        # Historical series path: one read and one measure per eligible
        # pose, in ascending physical index order. Frame planes are
        # released in the ``finally`` block before any notification and
        # before the next read; the pass retains nothing.
        for i in range(n):
            if not eligible[i]:
                continue
            data = valid = None
            try:
                data, valid = read_frame(i, bboxes[i])
                result = measure_frame_noise_weight(data, valid, offsets_rgb[i])
            finally:
                # Release the frame planes before any notification or the
                # next read; the pass never retains frame data.
                data = valid = None
            record(i, result)

    # Single global normalization over active frames only; propagates
    # CanonicalStackFailure ("no active frame") unchanged.
    weights = normalize_active_weights(raw_weights, active)

    return HistoricalWeightPass(
        noise_sigma=noise_sigma,
        raw_weights=raw_weights,
        weights=weights,
        active=active,
        reasons=tuple(reasons),
    )


def _plan_cached_weight_workers(
    *,
    request,
    frame_ids,
    bboxes,
    canvas,
    refs,
    eligible,
    serial_peak_bytes,
    ram_budget_bytes,
    legacy_worker_limit,
):
    """Plan the cached weight-worker admission for eligible poses.

    Reuses the existing cached-pair admission envelope
    (:func:`plan_cached_pair_admission`) over the full-bbox cached planes as
    a conservative estimate of the memory footprint, not a measured RSS
    guarantee. ``pair_count`` handed to the planner is the number of
    eligible weight jobs (poses), not the number of pairs. No calculation
    is reimplemented here.

    Returns the admission decision together with the frozen tuple of
    eligible references (original indices preserved, no reindexing), even
    when the plan is serial. ``request.on_decision`` is never invoked: it
    belongs to the pair pool.
    """
    # Local imports: keep this module's import surface unchanged and avoid
    # any import cycle with the provider / solver stack.
    import multiprocessing

    from zemosaic.core.zegrid.photometric_cached_pair_admission import (  # noqa: PLC0415
        plan_cached_pair_admission,
    )
    from zemosaic.core.zegrid.photometric_pair_pool import (  # noqa: PLC0415
        _validate_projection_metadata,
    )
    from zemosaic.core.zegrid.photometric_pair_runtime import (  # noqa: PLC0415
        PairPoolRequest,
        _read_live_available_bytes,
    )
    from zemosaic.core.zegrid.photometric_projection_store import (  # noqa: PLC0415
        ProjectionRef,
    )

    if not isinstance(request, PairPoolRequest):
        raise TypeError(
            f"request must be a PairPoolRequest, got {type(request).__name__}"
        )

    ids, boxes, checked_refs = _validate_projection_metadata(
        frame_ids, bboxes, canvas, refs
    )

    n = len(ids)
    _validate_eligible(eligible, n)

    # Frozen eligible index set: original positions, no reindexing.
    indices = tuple(i for i in range(n) if eligible[i])

    # Frozen eligible references in index order; the bbox stays immutable
    # inside the ref. Nothing is mutated.
    eligible_refs = tuple(
        ProjectionRef(
            checked_refs[i].path,
            i,
            boxes[i],
            int(checked_refs[i].nbytes),
        )
        for i in indices
    )

    # Largest full-bbox plane area over ALL poses (validated Python ints).
    A = max((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in boxes)

    # Budgets are passed through unchanged: no coercion here.
    kwargs = {
        "serial_peak_bytes": serial_peak_bytes,
        "ram_budget_bytes": ram_budget_bytes,
        "legacy_worker_limit": legacy_worker_limit,
        "max_bbox_px": A,
        "frame_count": n,
        "cpu_slots": request.cpu_slots,
        "requested_workers": request.requested_workers,
        "pair_count": len(indices),
        "parent_daemon": multiprocessing.current_process().daemon,
    }

    live1 = _read_live_available_bytes(request)
    decision = plan_cached_pair_admission(**kwargs, live_available_bytes=live1)
    if decision.pool_workers > 0:
        # Second live read only when the first plan spawns workers.
        live2 = _read_live_available_bytes(request)
        decision = plan_cached_pair_admission(
            **kwargs, live_available_bytes=min(live1, live2)
        )
    return decision, eligible_refs
