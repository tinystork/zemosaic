"""ZM-550-M3e1 — historical per-frame quality weight, isolated helper.

This module is a pure, self-contained computation helper. It performs no
system read, no file access, no solver wiring and no stack: one frame is
measured at a time. It does not mutate or retain its inputs.

Contract
--------
The historical (ZeGrid 5.4.0) weight of one acquisition is measured on its
already relative-photometry-corrected luminance:

1. The source RGB HWC frame is copied to a private ``float32`` buffer.
2. Each channel is corrected on the float64 conversion of that float32 source
   as ``plane64 = 1.0 * source + b`` then rounded to ``float32``, exactly the
   ``canonical_stacking.py`` sequence (5.4.0, lines 846-880). No additional
   sky-mean or scale normalization is ever applied here; reprojection and the
   relative photometry offset are already in common units upstream.
3. Validity is the full geometric pose mask of this frame AND all channels
   finite before AND after the correction; invalid samples become ``NaN``.
   There is no intersection with another frame and no restriction to
   unsaturated stars.
4. The scalar ``noise_sigma`` and raw weight are produced by the canonical
   :func:`compute_canonical_quality_weights` estimator with method
   ``noise_variance`` on a valid singleton
   :class:`CanonicalNormalizationResult` (reference 0, image already
   normalized, identity method ``none``). A single-pose canonical failure is
   reported explicitly as ``reason`` with ``NaN`` sigma/raw weight; a weight
   of 1 is never invented.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from zemosaic.core.canonical_stacking import (
    CanonicalNormalizationResult,
    CanonicalStackFailure,
    CanonicalStackValidationError,
    compute_canonical_quality_weights,
)

__all__ = [
    "FrameNoiseWeight",
    "measure_frame_noise_weight",
    "normalize_active_weights",
]

_REQUIRED_CHANNELS = 3
_FAILED_REASON_FALLBACK = "quality_metric_failed"


@dataclass(frozen=True)
class FrameNoiseWeight:
    """Per-frame historical noise measurement.

    ``noise_sigma`` and ``raw_weight`` are the exact canonical float64 values
    (``1 / noise_sigma**2``) on success; both are ``NaN`` on failure and
    ``reason`` is then a non-empty canonical reason token. ``reason`` is
    ``None`` on success.
    """

    noise_sigma: float
    raw_weight: float
    reason: str | None


def _validate_measure_inputs(data, valid, offset_rgb):
    if not isinstance(data, np.ndarray):
        raise CanonicalStackValidationError(
            f"data must be a numpy array, got {type(data).__name__}"
        )
    if not np.issubdtype(data.dtype, np.floating):
        raise CanonicalStackValidationError(
            f"data must have a real floating dtype, got {data.dtype}"
        )
    if data.ndim != 3:
        raise CanonicalStackValidationError(
            f"data must be 3-D HWC RGB, got shape {data.shape}"
        )
    height, width, channels = data.shape
    if channels != _REQUIRED_CHANNELS:
        raise CanonicalStackValidationError(
            f"data must have {_REQUIRED_CHANNELS} RGB channels, got {channels}"
        )
    if height == 0 or width == 0:
        raise CanonicalStackValidationError(
            f"data must have non-empty spatial dimensions, got shape {data.shape}"
        )

    if not isinstance(valid, np.ndarray):
        raise CanonicalStackValidationError(
            f"valid must be a numpy array, got {type(valid).__name__}"
        )
    if valid.dtype != np.bool_:
        raise CanonicalStackValidationError(
            f"valid must have bool dtype, got {valid.dtype}"
        )
    if valid.ndim != 2:
        raise CanonicalStackValidationError(
            f"valid must be 2-D HW, got shape {valid.shape}"
        )
    if valid.shape != (height, width):
        raise CanonicalStackValidationError(
            f"valid shape {valid.shape} != data spatial shape {(height, width)}"
        )

    try:
        offsets = np.asarray(offset_rgb)
    except Exception as exc:  # pragma: no cover - defensive
        raise CanonicalStackValidationError(
            f"offset_rgb is not array-convertible: {exc}"
        )
    if offsets.shape != (_REQUIRED_CHANNELS,):
        raise CanonicalStackValidationError(
            f"offset_rgb must have shape ({_REQUIRED_CHANNELS},), got {offsets.shape}"
        )
    if offsets.dtype == np.bool_ or offsets.dtype.kind not in "iuf":
        raise CanonicalStackValidationError(
            f"offset_rgb must contain real numbers, got dtype {offsets.dtype}"
        )
    offsets_f64 = offsets.astype(np.float64, copy=True)
    if not np.all(np.isfinite(offsets_f64)):
        raise CanonicalStackValidationError("offset_rgb must be finite")
    return (float(offsets_f64[0]), float(offsets_f64[1]), float(offsets_f64[2]))


def _extract_failure_reason(exc: CanonicalStackFailure) -> str:
    message = str(exc).strip()
    marker = "reason="
    index = message.find(marker)
    if index != -1:
        tail = message[index + len(marker):]
        for separator in (")", ",", " ", "\t", "\n"):
            if separator in tail:
                tail = tail.split(separator, 1)[0]
        candidate = tail.strip()
        if candidate:
            return candidate
    if message:
        return message
    return _FAILED_REASON_FALLBACK


def measure_frame_noise_weight(data, valid, offset_rgb) -> FrameNoiseWeight:
    """Measure one frame's historical noise sigma and raw weight.

    Parameters
    ----------
    data:
        RGB HWC real floating numpy array (source frame, already in common
        reprojected units). Never mutated or retained.
    valid:
        HW boolean geometric pose mask. Combined with per-pixel finiteness.
    offset_rgb:
        Three finite real additive offsets (one per RGB channel) from the
        historical relative photometry. Applied as ``1.0 * x + b`` in float64
        on the float32 source, then rounded to float32. Never re-estimated.
    """
    offsets = _validate_measure_inputs(data, valid, offset_rgb)
    height, width, channels = data.shape

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        source = np.array(data, dtype=np.float32, copy=True)

    pre_valid = valid & np.all(np.isfinite(source), axis=-1)

    frame = np.empty_like(source)
    for channel in range(channels):
        work64 = source[:, :, channel].astype(np.float64)
        plane64 = 1.0 * work64 + offsets[channel]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            frame[:, :, channel] = plane64.astype(np.float32)

    post_valid = pre_valid & np.all(np.isfinite(frame), axis=-1)
    frame[~post_valid] = np.nan

    coefficients = np.zeros((1, channels, 2), dtype=np.float64)
    coefficients[:, :, 0] = 1.0
    normalization = CanonicalNormalizationResult(
        images=np.ascontiguousarray(frame[np.newaxis, :, :, :]),
        valid_mask=np.ascontiguousarray(post_valid[np.newaxis, :, :]),
        active_frames=np.array([True], dtype=bool),
        reference_index=0,
        requested_method="none",
        effective_method="none",
        coefficients=np.ascontiguousarray(coefficients),
        exclusions=(),
        original_mono=False,
        n_frames=1,
        height=height,
        width=width,
        channels=channels,
        original_ndim=3,
        original_shape=(height, width, channels),
    )

    try:
        weighting = compute_canonical_quality_weights(
            normalization, "noise_variance"
        )
    except CanonicalStackFailure as exc:
        return FrameNoiseWeight(
            noise_sigma=float("nan"),
            raw_weight=float("nan"),
            reason=_extract_failure_reason(exc),
        )

    sigma = float(weighting.noise_sigma[0])
    raw_weight = float(weighting.raw_weights[0])
    if not (np.isfinite(sigma) and sigma > 0.0):
        return FrameNoiseWeight(
            noise_sigma=float("nan"),
            raw_weight=float("nan"),
            reason=_FAILED_REASON_FALLBACK,
        )
    if not (np.isfinite(raw_weight) and raw_weight > 0.0):
        return FrameNoiseWeight(
            noise_sigma=float("nan"),
            raw_weight=float("nan"),
            reason=_FAILED_REASON_FALLBACK,
        )
    return FrameNoiseWeight(
        noise_sigma=sigma,
        raw_weight=raw_weight,
        reason=None,
    )


def normalize_active_weights(raw_weights, active) -> np.ndarray:
    """Normalize active raw weights by the maximum active raw weight.

    Contract mirrors ``zegrid/photometric.py``: an explicit 1-D boolean mask
    selects active frames; no active frame is a
    :class:`CanonicalStackFailure`; any non-finite or non-positive active raw
    weight is refused; the maximum is taken over active frames only; the
    division is float64; inactive weights are exactly ``0.0`` even when their
    raw value is ``NaN`` or huge. No per-cell renormalization and no arbitrary
    threshold are applied.
    """
    raw_array = np.asarray(raw_weights)
    if raw_array.ndim != 1:
        raise CanonicalStackValidationError(
            f"raw_weights must be 1-D, got shape {raw_array.shape}"
        )
    if raw_array.dtype == np.bool_ or raw_array.dtype.kind not in "iuf":
        raise CanonicalStackValidationError(
            f"raw_weights must contain real numbers, got dtype {raw_array.dtype}"
        )
    if not isinstance(active, np.ndarray):
        raise CanonicalStackValidationError(
            f"active must be a numpy array, got {type(active).__name__}"
        )
    if active.dtype != np.bool_:
        raise CanonicalStackValidationError(
            f"active must have bool dtype, got {active.dtype}"
        )
    if active.ndim != 1:
        raise CanonicalStackValidationError(
            f"active must be 1-D, got shape {active.shape}"
        )
    if active.shape != raw_array.shape:
        raise CanonicalStackValidationError(
            f"active shape {active.shape} != raw_weights shape {raw_array.shape}"
        )

    raw = raw_array.astype(np.float64, copy=False)
    if raw.size == 0 or not active.any():
        raise CanonicalStackFailure("no frame remains after quality weighting")

    active_raw = raw[active]
    if not np.all(np.isfinite(active_raw)):
        raise CanonicalStackFailure(
            "active quality weight is not finite after weighting"
        )
    if not np.all(active_raw > 0.0):
        raise CanonicalStackFailure(
            "active quality weight is not strictly positive after weighting"
        )
    max_raw = float(np.max(active_raw))
    if not (np.isfinite(max_raw) and max_raw > 0.0):
        raise CanonicalStackFailure(
            "no positive quality weight remains after weighting"
        )

    weights = np.zeros(raw.shape[0], dtype=np.float64)
    weights[active] = active_raw / max_raw
    return weights
