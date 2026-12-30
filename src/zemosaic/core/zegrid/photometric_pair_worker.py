"""ZM-550-M3d3b — isolated per-pair photometric measurement worker.

This module is the bounded, spawn-safe execution unit intended to be handed one
certified pair at a time to a dedicated child process by a future pool manager
(not wired into the runtime yet). It performs the exact same measurement as the
serial Step-C pair loop used by the D2 global-graph solver and the D2 bis hybrid
solver, through the shared kernel
:func:`zemosaic.core.zegrid.photometric_pair_kernel.measure_pair_observation`.

Design rules (frozen for this lot):

* **Process-private provider.** :func:`init_pair_worker` reconstructs a
  :class:`~zemosaic.core.zegrid.photometric_provider.FitsWcsPhotometricProvider`
  (with ``zemosaic.zemosaic_zegrid_mode._gauge_decode`` as decode function) and
  arms the opt-in relative-photometry factors inside the current process only.
  It must be called from a dedicated child (or an isolated test); nothing is
  initialized at import time.
* **No live WCS / images across the boundary.** A :class:`PairJob` carries only
  the dispatch ordinal, the plain 7-int candidate tuple
  ``(n_common, u, v, iy0, iy1, ix0, ix1)`` and the packed authoritative common
  mask bytes. The common mask is the parent's ``phot_valid[u] & phot_valid[v]``
  slice packed once per job; the child never recomputes it from reprojected
  pixels.
* **Child-side fail-closed validation.** :func:`measure_pair_job` revalidates the
  job independently (identity/order, exact provider intersection bbox and canvas
  bounds, exact packed byte length, zero padding bits, exact popcount) before
  any decode or read, and rejects malformed input without an unbounded unpack.
* **No retained state.** Large image crops, masks and intermediate references are
  cleared in ``finally`` blocks on every exit path. A returned :class:`PairResult`
  only contains timings/counters and the tiny float64 observation vectors
  (or ``None`` when the kernel stat rejects the pair).

Child-only lifecycle
--------------------
1. Process start (spawn/fork): ``init_pair_worker(frames, canvas,
   relative_factors)`` once. ``relative_factors`` is ``None`` (relative
   photometry OFF) or a complete ``{logical_path: (r, g, b)}`` plain dict with
   finite positive factors for every descriptor id.
2. For each dispatched job: ``measure_pair_job(job) -> PairResult``.
3. Process exit: the private provider and armed factors die with the process.
   Re-calling :func:`init_pair_worker` clears any previous provider and disarms
   the factors first, including when the re-initialization fails.

Public API
----------
``PairJob``, ``PairResult``, ``pack_pair_job``, ``init_pair_worker``,
``measure_pair_job``.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from zemosaic.core.zegrid.photometric_pair_kernel import (
    measure_pair_observation,
)
from zemosaic.core.zegrid.photometric_provider import (
    FitsWcsPhotometricProvider,
    _ValidatingStream,
)
from zemosaic.core.zegrid.photometric_projection_store import (
    ProjectionRef,
    projection_nbytes,
    read_projection_crop,
)

__all__ = [
    "PairJob",
    "PairResult",
    "pack_pair_job",
    "init_pair_worker",
    "init_projection_pair_worker",
    "measure_pair_job",
]


@dataclass(frozen=True)
class PairJob:
    """Pickleable, spawn-safe description of one certified pair job.

    Confirmed explicit fields:

    * ``ordinal`` — non-negative plain int dispatch ordinal assigned by the
      future parent-side scheduler.
    * ``candidate`` — plain tuple of seven Python ints
      ``(n_common, u, v, iy0, iy1, ix0, ix1)`` in the existing solver
      convention: ``0 <= u < v``, half-open canvas bbox, offsets preserved.
    * ``common_bits`` — packed authoritative common mask, produced by
      ``np.packbits(common, axis=None, bitorder="little").tobytes()`` in C
      order, with the shape implied by the bbox.

    No RGB pixels, WCS objects or live provider state travel in this object.
    """

    ordinal: int
    candidate: tuple[int, int, int, int, int, int, int]
    common_bits: bytes


@dataclass(frozen=True)
class PairResult:
    """Frozen child result for one :class:`PairJob`.

    Field semantics:

    * ``ordinal`` — echoed job ordinal.
    * ``u``, ``v`` — frame indices measured (``u`` read first, then ``v``).
    * ``pid`` — ``os.getpid()`` of the measuring child.
    * ``observation`` — ``None`` when the kernel rejected the pair (non-finite
      clipped statistics), otherwise ``(delta, w, edge_var)`` where ``delta``
      and ``w`` are tiny float64 RGB vectors (``(3,)``) and ``edge_var`` is the
      scalar float mean per-channel diff variance.
    * ``reads`` — completed ``read_crop`` calls (2 on a returned result).
    * ``decoded``, ``reprojected`` — summed provider breakdown counters for the
      two actual reads (2 decoded / 2 reprojected with the real provider).
    * ``read_s`` — summed wall time of the two validated ``read_crop`` calls.
    * ``decode_s``, ``reproject_s`` — summed provider breakdown times.
    * ``stats_s`` — wall time of the shared kernel call.

    No image arrays, masks, provider state, WCS or per-pixel metadata are
    retained in the result.
    """

    ordinal: int
    u: int
    v: int
    pid: int
    observation: tuple[np.ndarray, np.ndarray, float] | None
    reads: int
    decoded: int
    reprojected: int
    read_s: float
    decode_s: float
    reproject_s: float
    stats_s: float


# ---------------------------------------------------------------------------
# Process-private worker state (populated ONLY by init_pair_worker or
# init_projection_pair_worker; cleared first on (re)init).
# ---------------------------------------------------------------------------

_WORKER_PROVIDER = None
_WORKER_CANVAS = None
_WORKER_FRAME_IDS: tuple[str, ...] | None = None
_WORKER_BBOXES: tuple[tuple[int, int, int, int], ...] | None = None

# Zero breakdown published by the cached (projection-plane) read path: a
# staged plane is already decoded and projected, so a cached read performs
# no decode and no reprojection.
_ZERO_BREAKDOWN = {
    "decoded": 0,
    "decode_s": 0.0,
    "reprojected": 0,
    "reproject_s": 0.0,
}


def _is_plain_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_ordinal(ordinal) -> int:
    if not _is_plain_int(ordinal):
        raise ValueError(f"ordinal must be an integer (not bool), got {ordinal!r}")
    ordinal = int(ordinal)
    if ordinal < 0:
        raise ValueError(f"ordinal must be >= 0, got {ordinal!r}")
    return ordinal


def _validate_candidate(candidate) -> tuple[int, int, int, int, int, int, int]:
    if (not isinstance(candidate, (tuple, list)) or len(candidate) != 7
            or any(not _is_plain_int(v) for v in candidate)):
        raise ValueError(
            "candidate must be a 7-tuple of integers "
            "(n_common, u, v, iy0, iy1, ix0, ix1), "
            f"got {candidate!r}"
        )
    n_common, u, v, iy0, iy1, ix0, ix1 = (int(val) for val in candidate)
    if n_common <= 0:
        raise ValueError(f"candidate n_common must be > 0, got {n_common!r}")
    if not (0 <= u < v):
        raise ValueError(
            f"candidate requires 0 <= u < v, got u={u!r}, v={v!r}"
        )
    if iy1 <= iy0 or ix1 <= ix0:
        raise ValueError(
            "candidate bbox must have positive dimensions, "
            f"got {(iy0, iy1, ix0, ix1)!r}"
        )
    return (n_common, u, v, iy0, iy1, ix0, ix1)


def pack_pair_job(ordinal, candidate, common) -> PairJob:
    """Validate and pack one parent-side pair job (no RGB in IPC).

    ``common`` must be a numpy boolean ``(H, W)`` array matching the candidate
    bbox, with ``count_nonzero(common) == n_common > 0``. Integral fields are
    normalized to plain Python ints and offsets are preserved verbatim. The mask
    is encoded once as ``np.packbits(..., axis=None, bitorder="little")`` bytes
    in C order.
    """
    ordinal_val = _validate_ordinal(ordinal)
    cand = _validate_candidate(candidate)
    n_common, _u, _v, iy0, iy1, ix0, ix1 = cand
    if not isinstance(common, np.ndarray):
        raise TypeError(
            f"common must be a numpy boolean ndarray, got {type(common).__name__}"
        )
    if common.dtype != np.bool_:
        raise TypeError(f"common must have bool dtype, got {common.dtype}")
    h, w = iy1 - iy0, ix1 - ix0
    if common.shape != (h, w):
        raise ValueError(
            f"common shape {common.shape} does not match candidate bbox shape "
            f"{(h, w)}"
        )
    count = int(np.count_nonzero(common))
    if count != n_common:
        raise ValueError(
            f"common count {count} does not match candidate n_common {n_common}"
        )
    bits = np.packbits(
        np.ascontiguousarray(common, dtype=np.bool_),
        axis=None,
        bitorder="little",
    ).tobytes()
    return PairJob(ordinal=ordinal_val, candidate=cand, common_bits=bits)


def _validate_relative_factors(relative_factors, frame_ids) -> dict | None:
    """Validate the explicit factor map or return ``None`` when OFF."""
    if relative_factors is None:
        return None
    if not isinstance(relative_factors, dict):
        raise TypeError(
            "relative_factors must be a plain dict or None, got "
            f"{type(relative_factors).__name__}"
        )
    expected = set(frame_ids)
    validated: dict[str, tuple[float, float, float]] = {}
    for key, value in relative_factors.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"relative_factors keys must be non-empty strings, got {key!r}")
        if key not in expected:
            raise ValueError(
                f"relative_factors contains unknown frame id {key!r}"
            )
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError(
                f"relative_factors[{key!r}] must be an RGB triplet, got {value!r}"
            )
        triplet = []
        for component in value:
            if isinstance(component, bool) or not isinstance(
                component, (int, float, np.integer, np.floating)
            ):
                raise TypeError(
                    f"relative_factors[{key!r}] components must be numbers, "
                    f"got {component!r}"
                )
            fval = float(component)
            if not math.isfinite(fval) or fval <= 0.0:
                raise ValueError(
                    f"relative_factors[{key!r}] components must be finite "
                    f"positive floats, got {component!r}"
                )
            triplet.append(fval)
        validated[key] = (triplet[0], triplet[1], triplet[2])
    if len(validated) != len(expected):
        missing = sorted(expected - set(validated))
        raise ValueError(
            f"relative_factors must cover every descriptor id; missing {missing!r}"
        )
    return validated


def init_pair_worker(frames, canvas, relative_factors) -> None:
    """Initialize the process-private pair-worker provider (child-only).

    Reconstructs a :class:`FitsWcsPhotometricProvider` over ``frames`` /
    ``canvas`` with ``zemosaic.zemosaic_zegrid_mode._gauge_decode`` (imported
    lazily to avoid import cycles) and installs ``relative_factors`` through
    ``zz._arm_relative_photometry_factors`` inside this process only.

    Stale state (provider, descriptors, bboxes, armed factors) is cleared FIRST,
    including when this re-initialization later fails. Frame ids must be unique.
    ``relative_factors`` is ``None`` (OFF; factors disarmed) or a complete plain
    ``{logical_path: (r, g, b)}`` dict of finite positive floats for every
    descriptor id. Any failure leaves the worker uninitialized and factors
    disarmed, then re-raises.
    """
    global _WORKER_PROVIDER, _WORKER_CANVAS, _WORKER_FRAME_IDS, _WORKER_BBOXES

    # Clear stale state first (also leaves a clean slate on failed re-init).
    _WORKER_PROVIDER = None
    _WORKER_CANVAS = None
    _WORKER_FRAME_IDS = None
    _WORKER_BBOXES = None

    zz = None
    try:
        # Lazy import to avoid module import cycles.
        from zemosaic import zemosaic_zegrid_mode as zz  # noqa: PLC0415

        # Disarm any stale armed factors before validating/constructing.
        zz._arm_relative_photometry_factors(None)

        frames = list(frames)
        if not frames:
            raise ValueError("frames must be a non-empty sequence")
        frame_ids = []
        for frame in frames:
            frame_id = getattr(getattr(frame, "frame_id", None), "logical_path", None)
            if not isinstance(frame_id, str) or not frame_id:
                raise ValueError(
                    f"frame descriptor carries an invalid logical path: {frame!r}"
                )
            frame_ids.append(frame_id)
        if len(set(frame_ids)) != len(frame_ids):
            raise ValueError("frames must have unique logical frame ids")

        factors = _validate_relative_factors(relative_factors, frame_ids)

        provider = FitsWcsPhotometricProvider(frames, canvas, zz._gauge_decode)
        provider_ids = tuple(str(fid) for fid in provider.frame_ids)
        if len(set(provider_ids)) != len(provider_ids):
            raise ValueError("provider frame ids must be unique")
        if provider_ids != tuple(frame_ids):
            raise ValueError("provider frame id order does not match frames")

        if factors is None:
            zz._arm_relative_photometry_factors(None)
        else:
            zz._arm_relative_photometry_factors(factors)

        _WORKER_PROVIDER = provider
        _WORKER_CANVAS = canvas
        _WORKER_FRAME_IDS = provider_ids
        _WORKER_BBOXES = tuple(
            tuple(int(v) for v in bbox) for bbox in provider.bboxes
        )
    except BaseException:
        _WORKER_PROVIDER = None
        _WORKER_CANVAS = None
        _WORKER_FRAME_IDS = None
        _WORKER_BBOXES = None
        if zz is not None:
            try:
                zz._arm_relative_photometry_factors(None)
            except Exception:
                pass
        raise


class _ProjectionPairReader:
    """Process-private read source over already-staged projection planes.

    Metadata only: holds frozen :class:`ProjectionRef` handles (absolute
    path, index, canvas bbox, byte count) -- no pixels, no FITS frame
    objects, no relative-photometry factors. Serves contained crops through
    :func:`read_projection_crop` with no decoder, no factor re-application
    and no retained arrays; every read returns fresh owned copies.
    """

    __slots__ = ("_refs", "last_read_breakdown")

    def __init__(self, refs) -> None:
        self._refs = tuple(refs)
        self.last_read_breakdown = None

    def read_crop(self, index: int, bbox: tuple[int, int, int, int]):
        """Read one contained crop of the staged plane at ``index``.

        Validates ``index``, then delegates to :func:`read_projection_crop`;
        errors (missing or truncated entry, non-contained or empty crop)
        propagate -- no direct FITS fallback, no decoding, no relative factor
        application. On success ``last_read_breakdown`` is all zeros (no
        decode/reproject happened); on failure it stays ``None``.
        """
        self.last_read_breakdown = None
        if isinstance(index, bool) or not isinstance(
            index, (int, np.integer)
        ):
            raise ValueError(f"reader index must be an integer, got {index!r}")
        index = int(index)
        if not 0 <= index < len(self._refs):
            raise ValueError(
                f"reader index {index} out of range "
                f"(0 <= index < {len(self._refs)})"
            )
        ref = self._refs[index]
        data, valid = read_projection_crop(ref, bbox)
        self.last_read_breakdown = dict(_ZERO_BREAKDOWN)
        return data, valid


def init_projection_pair_worker(frame_ids, bboxes, canvas, refs) -> None:
    """Initialize a dedicated spawn child for cached projection-plane reads.

    Reconstructs the process-private read state for :func:`measure_pair_job`
    from metadata only: no pixels, no FITS frame objects, no relative
    photometry factors. Clears any stale worker state first, validates all
    metadata before publishing globals, and leaves the worker uninitialized
    on any failure. No read happens during initialization.

    Requires nonempty distinct string frame ids, consistent lengths for
    ids/bboxes/refs, valid positive integral canvas dimensions, integral
    nonempty canvas-contained bboxes, and every ref a :class:`ProjectionRef`
    whose index equals its position, whose bbox exactly matches the bbox at
    that position, whose nbytes equals ``projection_nbytes(bbox)`` and whose
    path strings are distinct and valid. On success publishes snapshot
    tuples; on failure all four worker globals stay ``None`` and the error
    re-raises.
    """
    global _WORKER_PROVIDER, _WORKER_CANVAS, _WORKER_FRAME_IDS, _WORKER_BBOXES

    # Clear stale state first (also leaves a clean slate on failed re-init).
    _WORKER_PROVIDER = None
    _WORKER_CANVAS = None
    _WORKER_FRAME_IDS = None
    _WORKER_BBOXES = None

    try:
        ids = list(frame_ids)
        if not ids:
            raise ValueError("frame_ids must be a non-empty sequence")
        for position, fid in enumerate(ids):
            if not isinstance(fid, str) or not fid:
                raise ValueError(
                    f"frame_ids[{position}] must be a non-empty string, "
                    f"got {fid!r}"
                )
        if len(set(ids)) != len(ids):
            raise ValueError("frame_ids must be distinct")

        n = len(ids)
        if len(bboxes) != n:
            raise ValueError(
                f"bboxes length {len(bboxes)} != frame_ids length {n}"
            )
        if len(refs) != n:
            raise ValueError(f"refs length {len(refs)} != frame_ids length {n}")

        try:
            canvas_h = canvas.height
            canvas_w = canvas.width
        except AttributeError as exc:
            raise ValueError(
                f"canvas must expose integral height and width, got {canvas!r}"
            ) from exc
        for name, value in (("canvas.height", canvas_h), ("canvas.width", canvas_w)):
            if isinstance(value, bool) or not isinstance(
                value, (int, np.integer)
            ):
                raise ValueError(
                    f"{name} must be an integer, got {value!r}"
                )
        canvas_h = int(canvas_h)
        canvas_w = int(canvas_w)
        if canvas_h <= 0 or canvas_w <= 0:
            raise ValueError(
                f"canvas dimensions must be positive, got "
                f"({canvas_h}, {canvas_w})"
            )

        checked_bboxes = []
        for position, bbox in enumerate(bboxes):
            if (not isinstance(bbox, (tuple, list)) or len(bbox) != 4
                    or any(isinstance(v, bool) for v in bbox)
                    or any(not isinstance(v, (int, np.integer)) for v in bbox)):
                raise ValueError(
                    f"bboxes[{position}] must be a 4-tuple of plain ints, "
                    f"got {bbox!r}"
                )
            y0, y1, x0, x1 = (int(v) for v in bbox)
            if not (y1 > y0 and x1 > x0):
                raise ValueError(
                    f"bboxes[{position}] {bbox!r} must be nonempty "
                    "(y1 > y0 and x1 > x0)"
                )
            if not (0 <= y0 < y1 <= canvas_h and 0 <= x0 < x1 <= canvas_w):
                raise ValueError(
                    f"bboxes[{position}] {bbox!r} is not contained in canvas "
                    f"({canvas_h}, {canvas_w})"
                )
            checked_bboxes.append((y0, y1, x0, x1))

        seen_paths = set()
        checked_refs = []
        for position, ref in enumerate(refs):
            if not isinstance(ref, ProjectionRef):
                raise TypeError(
                    f"refs[{position}] must be a ProjectionRef, got "
                    f"{type(ref).__name__}"
                )
            if not _is_plain_int(ref.index):
                raise ValueError(
                    f"refs[{position}].index must be an integer, "
                    f"got {ref.index!r}"
                )
            if ref.index != position:
                raise ValueError(
                    f"refs[{position}].index {ref.index!r} != position {position}"
                )
            if tuple(int(v) for v in ref.bbox) != checked_bboxes[position]:
                raise ValueError(
                    f"refs[{position}].bbox {ref.bbox!r} does not match "
                    f"bboxes[{position}] {checked_bboxes[position]!r}"
                )
            if not _is_plain_int(ref.nbytes):
                raise ValueError(
                    f"refs[{position}].nbytes must be an integer, "
                    f"got {ref.nbytes!r}"
                )
            if ref.nbytes != projection_nbytes(ref.bbox):
                raise ValueError(
                    f"refs[{position}].nbytes {ref.nbytes!r} != "
                    f"projection_nbytes(bbox) "
                    f"{projection_nbytes(ref.bbox)!r}"
                )
            path = ref.path
            if not isinstance(path, str) or not path:
                raise ValueError(
                    f"refs[{position}].path must be a non-empty string, "
                    f"got {path!r}"
                )
            if not os.path.isabs(path):
                raise ValueError(
                    f"refs[{position}].path must be absolute, "
                    f"got {path!r}"
                )
            if path in seen_paths:
                raise ValueError(
                    f"refs[{position}].path {path!r} is not distinct"
                )
            seen_paths.add(path)
            checked_refs.append(ref)

        # Publish only after every check passed: snapshot tuples.
        _WORKER_PROVIDER = _ProjectionPairReader(checked_refs)
        _WORKER_CANVAS = canvas
        _WORKER_FRAME_IDS = tuple(ids)
        _WORKER_BBOXES = tuple(checked_bboxes)
    except BaseException:
        _WORKER_PROVIDER = None
        _WORKER_CANVAS = None
        _WORKER_FRAME_IDS = None
        _WORKER_BBOXES = None
        raise


def _validate_job_for_worker(job):
    """Independently validate a :class:`PairJob` against the private provider.

    Returns ``(ordinal, u, v, n_common, bbox, common)`` with the unpacked exact
    boolean mask. All structural checks (identity/order, exact intersection
    bbox, canvas containment, packed length, padding bits) run BEFORE unpacking,
    and the popcount is verified before any decode/read.
    """
    if _WORKER_PROVIDER is None:
        raise RuntimeError("pair worker is not initialized")
    if not isinstance(job, PairJob):
        raise TypeError(f"job must be a PairJob, got {type(job).__name__}")
    ordinal = _validate_ordinal(job.ordinal)
    n_common, u, v, iy0, iy1, ix0, ix1 = _validate_candidate(job.candidate)

    bboxes = _WORKER_BBOXES
    frame_ids = _WORKER_FRAME_IDS
    canvas = _WORKER_CANVAS
    if bboxes is None or frame_ids is None or canvas is None:
        raise RuntimeError("pair worker state is inconsistent")

    n = len(bboxes)
    if len(frame_ids) != n:
        raise RuntimeError("pair worker frame/bbox tables are inconsistent")
    if not (0 <= u < v < n):
        raise ValueError(
            f"candidate indices out of range: u={u!r}, v={v!r}, n={n}"
        )

    uy0, uy1, ux0, ux1 = bboxes[u]
    vy0, vy1, vx0, vx1 = bboxes[v]
    iy0_i = max(uy0, vy0)
    iy1_i = min(uy1, vy1)
    ix0_i = max(ux0, vx0)
    ix1_i = min(ux1, vx1)
    if iy1_i <= iy0_i or ix1_i <= ix0_i:
        raise ValueError(
            f"frames {u} and {v} have no certified bbox intersection"
        )
    if (iy0, iy1, ix0, ix1) != (iy0_i, iy1_i, ix0_i, ix1_i):
        raise ValueError(
            "candidate bbox must be the exact provider intersection "
            f"{(iy0_i, iy1_i, ix0_i, ix1_i)!r}, got {(iy0, iy1, ix0, ix1)!r}"
        )
    canvas_h = int(canvas.height)
    canvas_w = int(canvas.width)
    if not (0 <= iy0 < iy1 <= canvas_h and 0 <= ix0 < ix1 <= canvas_w):
        raise ValueError(
            f"candidate bbox {(iy0, iy1, ix0, ix1)!r} is outside canvas "
            f"{(canvas_h, canvas_w)!r}"
        )

    bits = (iy1 - iy0) * (ix1 - ix0)
    expected_len = (bits + 7) // 8
    if not isinstance(job.common_bits, bytes):
        raise TypeError(
            f"common_bits must be bytes, got {type(job.common_bits).__name__}"
        )
    if len(job.common_bits) != expected_len:
        raise ValueError(
            f"common_bits length {len(job.common_bits)} != expected "
            f"{expected_len} for {bits} mask bits"
        )
    if bits % 8:
        pad_mask = (~((1 << (bits % 8)) - 1)) & 0xFF
        if job.common_bits[-1] & pad_mask:
            raise ValueError(
                "common_bits has non-zero unused padding bits in the last byte"
            )

    packed = unpacked = common = None
    try:
        packed = np.frombuffer(job.common_bits, dtype=np.uint8)
        unpacked = np.unpackbits(packed, count=bits, bitorder="little")
        common = unpacked.reshape(iy1 - iy0, ix1 - ix0).astype(np.bool_, copy=False)
        count = int(np.count_nonzero(common))
        if count != n_common:
            raise ValueError(
                f"common_bits popcount {count} does not match candidate n_common "
                f"{n_common}"
            )
        return ordinal, u, v, n_common, (iy0, iy1, ix0, ix1), common
    finally:
        # Clear every unpacked-mask alias on all exit paths, including errors
        # whose traceback (and thus this frame) outlives the call.
        packed = unpacked = common = None


def _snapshot_breakdown(provider) -> dict | None:
    """Copy the provider's most recent read breakdown (never alias state)."""
    breakdown = getattr(provider, "last_read_breakdown", None)
    if breakdown is None:
        return None
    if not isinstance(breakdown, Mapping):
        raise ValueError(
            "provider.last_read_breakdown must be a mapping or None, got "
            f"{type(breakdown).__name__}"
        )
    return {str(k): v for k, v in breakdown.items()}


def _parse_breakdown(breakdown) -> tuple[int, int, float, float]:
    """Validate one snapshotted read breakdown -> (decoded, reprojected, s, s)."""
    if breakdown is None:
        return 0, 0, 0.0, 0.0
    for key in ("decoded", "decode_s", "reprojected", "reproject_s"):
        if key not in breakdown:
            raise ValueError(
                f"provider last_read_breakdown is missing {key!r}"
            )
    decoded = breakdown["decoded"]
    reprojected = breakdown["reprojected"]
    if not _is_plain_int(decoded) or int(decoded) < 0:
        raise ValueError(f"breakdown decoded invalid: {decoded!r}")
    if not _is_plain_int(reprojected) or int(reprojected) < 0:
        raise ValueError(f"breakdown reprojected invalid: {reprojected!r}")
    times = []
    for key in ("decode_s", "reproject_s"):
        val = breakdown[key]
        if isinstance(val, bool) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"breakdown {key} must be numeric, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"breakdown {key} invalid: {val!r}")
        times.append(fval)
    return int(decoded), int(reprojected), times[0], times[1]


def measure_pair_job(job) -> PairResult:
    """Measure one validated pair job in the private child process.

    Fails closed with ``RuntimeError`` when the worker is uninitialized. The
    job is independently validated (see :func:`_validate_job_for_worker`) before
    any decode: no unpack happens before the packed byte length/padding checks
    and the popcount is verified before any read.

    Reads ``u`` then ``v`` through :class:`_ValidatingStream` (the same
    shape/dtype guard as the serial provider path), snapshots each actual
    ``last_read_breakdown`` before the next read, and passes the crops, the
    exact unpacked ``common`` mask and ``n_common`` verbatim to
    :func:`measure_pair_observation` — never recomputing the mask and never
    re-applying relative-photometry factors (they are applied once by the armed
    decode function during the read). ``None`` kernel rejections are preserved
    and provider/kernel errors propagate. Every large reference is cleared in
    ``finally`` on success and failure.
    """
    if _WORKER_PROVIDER is None:
        raise RuntimeError("pair worker is not initialized")

    u_data = v_data = None
    u_valid = v_valid = None
    common = None
    read_s = 0.0
    reads = 0
    breakdown_u = None
    breakdown_v = None
    try:
        ordinal, u, v, n_common, bbox, common = _validate_job_for_worker(job)
        provider = _WORKER_PROVIDER
        stream = _ValidatingStream(provider)

        t0 = time.monotonic()
        u_data, u_valid = stream.read_crop(u, bbox)
        read_s += time.monotonic() - t0
        reads += 1
        breakdown_u = _snapshot_breakdown(provider)

        t0 = time.monotonic()
        v_data, v_valid = stream.read_crop(v, bbox)
        read_s += time.monotonic() - t0
        reads += 1
        breakdown_v = _snapshot_breakdown(provider)

        dec_u, rep_u, dec_s_u, rep_s_u = _parse_breakdown(breakdown_u)
        dec_v, rep_v, dec_s_v, rep_s_v = _parse_breakdown(breakdown_v)

        t0 = time.monotonic()
        obs = measure_pair_observation(u_data, v_data, common, n_common)
        stats_s = time.monotonic() - t0

        if obs is None:
            observation = None
        else:
            delta, w, edge_var_value = obs
            observation = (
                np.ascontiguousarray(delta, dtype=np.float64).copy(),
                np.ascontiguousarray(w, dtype=np.float64).copy(),
                float(edge_var_value),
            )
        return PairResult(
            ordinal=ordinal,
            u=u,
            v=v,
            pid=os.getpid(),
            observation=observation,
            reads=int(reads),
            decoded=int(dec_u + dec_v),
            reprojected=int(rep_u + rep_v),
            read_s=float(max(0.0, read_s)),
            decode_s=float(max(0.0, dec_s_u + dec_s_v)),
            reproject_s=float(max(0.0, rep_s_u + rep_s_v)),
            stats_s=float(max(0.0, stats_s)),
        )
    finally:
        u_data = v_data = None
        u_valid = v_valid = None
        common = None
        breakdown_u = breakdown_v = None
