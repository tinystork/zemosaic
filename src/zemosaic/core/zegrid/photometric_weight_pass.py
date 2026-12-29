"""ZM-550-M3 — common post-offset photometric weight pass.

This module makes the historical per-frame weight pass (M3e1,
:mod:`zemosaic.core.zegrid.photometric_historical_weights`) directly
callable by the two photometric solvers through the same Step-A read
contract: ``read_frame(i, bboxes[i])`` on each frame's full canvas bbox.

It performs no science of its own and keeps no state:

* one read per eligible frame, in ascending index order, on the full bbox
  extent (never an intersection),
* exactly one :func:`measure_frame_noise_weight` call per read,
* a single global :func:`normalize_active_weights` over the collected raw
  weights,
* no cache, no input mutation, no intersection criterion, no threshold and
  no per-component renormalization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zemosaic.core.canonical_stacking import (
    CanonicalStackFailure,
    CanonicalStackValidationError,
)
from zemosaic.core.zegrid.photometric_historical_weights import (
    measure_frame_noise_weight,
    normalize_active_weights,
)

__all__ = [
    "HistoricalWeightPass",
    "measure_historical_weight_pass",
]

_BBOX_DIMS = 4
_RGB_CHANNELS = 3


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
    read_frame, bboxes, offsets_rgb, eligible, *, on_measured=None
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

    for i in range(n):
        if not eligible[i]:
            continue
        data = valid = None
        try:
            data, valid = read_frame(i, bboxes[i])
            result = measure_frame_noise_weight(data, valid, offsets_rgb[i])
        finally:
            # Release the frame planes before any notification or the next
            # read; the pass never retains frame data.
            data = valid = None
        if result.reason is None:
            noise_sigma[i] = float(result.noise_sigma)
            raw_weights[i] = float(result.raw_weight)
            active[i] = True
        else:
            # Local quality failure: keep the reason, inactive, zero weight.
            reasons[i] = result.reason
        if on_measured is not None:
            on_measured(i)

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
