"""Fail-fast input checks for ZeGrid (ZM-ZEGRID-INPUT-GUARDS).

Both checks are read-only and never drop a frame: they report facts, and the
caller decides to warn or to refuse the run.
"""

from __future__ import annotations

import os
from typing import Iterable, Sequence

import numpy as np

SCALE_COUNTS = "counts"
SCALE_UNIT = "unit"
SCALE_UNKNOWN = "unknown"

#: Upper bound of a 0-1 image. Interpolation may overshoot 1.0 slightly.
_UNIT_SCALE_MAX = 2.0
#: A low-valued image is only called 0-1 next to raw counts when its noise is
#: at least this many times smaller (weights are 1/sigma**2, so 1e6 here). A
#: true 0-1 copy of 16-bit data is near 65535; faint or sky-subtracted counts
#: stay far below and must never be refused.
_MIN_NOISE_RATIO = 1000.0
_MAX_COUNTS_PROBES = 64
_SAMPLE_BANDS = 3
_SAMPLE_ROWS = 32


def _primary_hdu(hdul):
    return hdul[0]


def _sample_bands(hdu) -> list[np.ndarray]:
    """Read three bands of rows (never the whole image), in physical values."""
    shape = tuple(int(v) for v in hdu.shape)
    if len(shape) not in (2, 3):
        return []
    channel_last = len(shape) == 3 and shape[-1] <= 4 < shape[0]
    rows = shape[0] if channel_last else shape[-2]
    bscale = float(hdu.header.get("BSCALE", 1.0))
    bzero = float(hdu.header.get("BZERO", 0.0))
    bands = []
    for k in range(_SAMPLE_BANDS):
        r0 = max(0, (rows * (k + 1)) // (_SAMPLE_BANDS + 1) - _SAMPLE_ROWS // 2)
        band = slice(r0, min(rows, r0 + _SAMPLE_ROWS))
        if channel_last:
            data = np.moveaxis(np.asarray(hdu.section[band, :, :]), -1, 0)
        elif len(shape) == 3:
            data = np.asarray(hdu.section[:, band, :])
        else:
            data = np.asarray(hdu.section[band, :])
        bands.append(data.astype(np.float64) * bscale + bzero)
    return bands


def _probe(path, image_hdu, *, force_sample=False) -> tuple[str, float]:
    """Return ``(scale, noise)``; noise is NaN when it was not measured.

    Plain integer data is ``counts`` from the header alone. The noise comes
    from differences two columns apart, so a Bayer mosaic compares one colour
    and the sky level or a smooth gradient does not matter.
    """
    from astropy.io import fits

    try:
        with fits.open(
            path, memmap=False, do_not_scale_image_data=True
        ) as hdul:
            hdu = image_hdu(hdul)
            integer = (
                int(hdu.header["BITPIX"]) > 0
                and float(hdu.header.get("BSCALE", 1.0)) == 1.0
            )
            if integer and not force_sample:
                return SCALE_COUNTS, float("nan")
            bands = _sample_bands(hdu)
    except (MemoryError, KeyboardInterrupt):
        raise
    except Exception:  # noqa: BLE001 - the decoder owns unreadable files
        return SCALE_UNKNOWN, float("nan")
    if not bands:
        return SCALE_UNKNOWN, float("nan")
    # Exact zeros are borders of already-registered images, not sky.
    bands = [np.where(np.isfinite(b) & (b != 0.0), b, np.nan) for b in bands]
    sample = np.concatenate([b.ravel() for b in bands])
    sample = np.abs(sample[np.isfinite(sample)])
    if sample.size == 0:
        return SCALE_UNKNOWN, float("nan")
    diff = np.concatenate([(b[..., 2:] - b[..., :-2]).ravel() for b in bands])
    diff = diff[np.isfinite(diff)]
    noise = (
        1.4826 * float(np.median(np.abs(diff))) / float(np.sqrt(2.0))
        if diff.size else float("nan")
    )
    low = float(np.percentile(sample, 99.9)) <= _UNIT_SCALE_MAX
    return (SCALE_UNIT if low and not integer else SCALE_COUNTS), noise


def value_scale(path: str | os.PathLike[str], image_hdu=_primary_hdu) -> str:
    """Classify one FITS image from its own values (see :func:`_probe`)."""
    return _probe(path, image_hdu)[0]


def group_by_value_scale(
    paths: Iterable[str], image_hdu=_primary_hdu
) -> dict[str, list[str]]:
    """Return ``{scale: [path, ...]}`` in input order.

    Low values alone do not prove a 0-1 image: faint or sky-subtracted counts
    look the same. When both classes are present, a low-valued image stays
    ``unit`` only if its noise is out of proportion with the raw counts, which
    is what makes it erase them. Otherwise it is grouped as ``counts``.
    """
    paths = [str(p) for p in paths]
    probes = [_probe(p, image_hdu) for p in paths]
    scales = [scale for scale, _noise in probes]
    if SCALE_UNIT in scales and SCALE_COUNTS in scales:
        counts = [i for i, s in enumerate(scales) if s == SCALE_COUNTS]
        step = max(1, -(-len(counts) // _MAX_COUNTS_PROBES))
        noises = [
            _probe(paths[i], image_hdu, force_sample=True)[1]
            for i in counts[::step]
        ]
        noises = [n for n in noises if np.isfinite(n) and n > 0.0]
        reference = float(np.median(noises)) if noises else float("nan")
        for i, (scale, noise) in enumerate(probes):
            if scale == SCALE_UNIT and not (
                noise > 0.0 and reference / noise >= _MIN_NOISE_RATIO
            ):
                scales[i] = SCALE_COUNTS
    groups: dict[str, list[str]] = {
        SCALE_COUNTS: [], SCALE_UNIT: [], SCALE_UNKNOWN: [],
    }
    for path, scale in zip(paths, scales):
        groups[scale].append(path)
    return groups


def global_gauge_cell_report(
    cells: Iterable[tuple[str, Sequence[str]]],
    weight_active: Sequence[bool],
    frame_ids: Sequence[str],
) -> dict:
    """Report what a GLOBAL gauge leaves usable in every covered Cell.

    ``cells`` yields ``(cell_id, contributor ids)``. A covered Cell with no
    active frame cannot be stacked under a global gauge: it is exactly the case
    ``subset_fixed_normalization`` refuses, found before any Cell is stacked.
    """
    active = {
        str(fid) for fid, ok in zip(frame_ids, weight_active) if bool(ok)
    }
    covered = 0
    affected = 0
    blocked: list[tuple[str, int]] = []
    for cell_id, members in cells:
        members = [str(m) for m in members]
        if not members:
            continue
        covered += 1
        usable = sum(m in active for m in members)
        affected += int(usable < len(members))
        if usable == 0:
            blocked.append((str(cell_id), len(members)))
    return {
        "covered_cells": covered,
        "affected_cells": affected,
        "blocked_cells": blocked,
        "excluded_frames": len(frame_ids) - len(active),
        "total_frames": len(frame_ids),
    }
