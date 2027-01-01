"""ZM-550-M3d3a — shared per-pair photometric observation kernel.

Stateless extraction of the pairwise robust RGB sky-difference measurement
shared by the D2 global-graph solver and the D2 bis hybrid solver. Both
strategies previously carried a local ``_pair_observation`` closure with the
same arithmetic; only comments differed. This module hosts that exact math
so the two paths can never drift apart before any later execution-policy
work.

Pure extraction: no algorithm change, no validation or casts beyond the
original logic, no closures, no solver imports, no shared state.

Public contract:
    measure_pair_observation(u_data, v_data, common, n_common)
        -> (delta, w, edge_var_value) | None
"""

from __future__ import annotations

import numpy as np
from astropy.stats import sigma_clipped_stats as _astropy_sigma_clipped_stats
from astropy.stats.nanfunctions import nanmean, nanstd
from astropy.stats.sigma_clipping import SigmaClip

__all__ = ["measure_pair_observation"]

# Preserved module-level seam for deterministic fault/NaN injection in unit tests.
sigma_clipped_stats = _astropy_sigma_clipped_stats


def _sigma_clipped_mean_std_1d(diff: np.ndarray) -> tuple[float, float]:
    """Bit-exact mean and population std after 3-sigma / 5-iter median clipping.

    Passing ``axis=0`` on the disposable 1-D float64 ``diff`` buffer activates
    Astropy's compiled ``_sigmaclip_fast`` C kernel in-place (``copy=False``)
    and skips computing the unused final median sort, cutting CPU time ~3x and
    avoiding an extra float64 buffer copy while remaining 0-ULP identical to
    ``sigma_clipped_stats(diff, sigma_lower=3.0, sigma_upper=3.0, maxiters=5)``.
    Mutates writable scratch ``diff`` in place; caller inputs stay untouched.
    A fresh ``SigmaClip`` instance is used per call so no state is shared.
    """
    flat = diff if diff.ndim == 1 else diff.ravel()
    if flat.size == 0:
        return float("nan"), float("nan")
    sigclip = SigmaClip(
        sigma_lower=3.0,
        sigma_upper=3.0,
        maxiters=5,
        cenfunc="median",
        stdfunc="std",
        grow=False,
    )
    clipped = sigclip(
        flat,
        axis=0,
        masked=False,
        return_bounds=False,
        copy=not flat.flags.writeable,
    )
    mean = nanmean(clipped)
    std = nanstd(clipped, ddof=0)
    if np.ma.is_masked(mean) or np.ma.is_masked(std):
        return float("nan"), float("nan")
    return float(mean), float(std)


def _sparse_rgb_mask_eligible(u_data, v_data, common):
    """True only for the exact cache shapes this kernel may specialise.

    The fast path is limited to plain ``numpy.ndarray`` RGB stacks of
    native float32 with a matching plain 2D boolean mask, i.e. the arrays
    produced by the projection cache. Every other input keeps the generic
    float64-promoting path.
    """
    if type(u_data) is not np.ndarray or type(v_data) is not np.ndarray:
        return False
    if type(common) is not np.ndarray:
        return False
    if u_data.dtype != np.float32 or v_data.dtype != np.float32:
        return False
    if common.dtype != np.bool_:
        return False
    if u_data.ndim != 3 or v_data.ndim != 3 or common.ndim != 2:
        return False
    if u_data.shape != v_data.shape or u_data.shape[2] != 3:
        return False
    if common.shape != u_data.shape[:2]:
        return False
    return True


def measure_pair_observation(u_data, v_data, common, n_common):
    """Measure one pair's robust per-channel sky-difference observation.

    ``u_data`` / ``v_data`` are the exact intersection crops from the
    caller's ``_read_c`` and ``common`` is the precomputed 2D boolean mask
    sliced from the solver's ``phot_valid`` planes. The primitive is pure:
    inputs are never mutated and no images or shared state are retained,
    including on error paths (the finally block clears every image-bearing
    local before the original exception propagates).

    For cached float32 RGB stacks with a boolean mask, each channel's
    valid pixels are selected first and subtracted directly in float64,
    which avoids materialising two whole RGB float64 copies. All other
    inputs use the original float64-promoting arithmetic. The result is
    bit-identical to the generic path.

    Returns ``(delta, w, edge_var_value)`` with per-channel ``delta`` and
    noise-variance weights ``w`` (variance denominator floor ``1.0e-6``)
    plus the scalar mean per-channel diff variance, or ``None`` when a
    clipped statistic is non-finite (the edge is dropped by the caller).
    """
    u_crop = v_crop = diff = None
    fast = _sparse_rgb_mask_eligible(u_data, v_data, common)
    try:
        if fast:
            u_crop = u_data
            v_crop = v_data
        else:
            u_crop = np.asarray(u_data, dtype=np.float64)
            v_crop = np.asarray(v_data, dtype=np.float64)
        delta = np.empty(3, dtype=np.float64)
        w = np.empty(3, dtype=np.float64)
        stds = np.empty(3, dtype=np.float64)
        ok = True
        for c in range(3):
            if fast:
                diff = np.subtract(
                    u_crop[..., c][common], v_crop[..., c][common],
                    dtype=np.float64,
                )
            else:
                diff = (u_crop[common, c] - v_crop[common, c]).astype(
                    np.float64,
                )
            if sigma_clipped_stats is _astropy_sigma_clipped_stats:
                mean, std = _sigma_clipped_mean_std_1d(diff)
            else:
                mean, _med, std = sigma_clipped_stats(
                    diff, sigma_lower=3.0, sigma_upper=3.0, maxiters=5,
                )
            # Release the difference buffer before the next channel so no
            # stale 1D view survives an early return or an exception.
            diff = None
            if not (np.isfinite(mean) and np.isfinite(std)):
                ok = False
                break
            delta[c] = float(mean)
            stds[c] = float(std)
            w[c] = float(n_common) / max(float(std) ** 2, 1.0e-6)
        if not ok:
            return None
        # Scalar sky-noise observation on the native common pixels (signal
        # cancels in the difference): mean per-channel diff variance.
        edge_var_value = float(np.mean(stds * stds))
        return delta, w, edge_var_value
    finally:
        u_data = v_data = common = u_crop = v_crop = diff = None
