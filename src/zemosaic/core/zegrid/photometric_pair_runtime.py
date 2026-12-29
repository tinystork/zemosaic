"""ZM-550-M3d4b — internal runtime bridge for the opt-in Step-C pair pool.

This module is the ONLY place that reads the live available-RAM probe and turns
a parent-side photometric plan construction into an admitted
:class:`~zemosaic.core.zegrid.photometric_pair_pool.OrderedPairPool` context.
It is reachable only through the private keyword-only ``_pair_request`` of
:func:`zemosaic.core.zegrid.photometric_provider.build_fits_photometric_plan`
(and the explicit ``_pair_request`` parameter of
``solve_provider_photometric_plan``).  Without that explicit request nothing
here is imported and the serial production path is byte-identical (no runtime
import, no result/log change, no solver or driver wiring).

Frozen assumptions
------------------
* The two numeric request fields (``requested_workers`` and ``cpu_slots``) are
  already bounded by the future caller and are validated again by
  :func:`zemosaic.core.zegrid.photometric_pair_admission.plan_pair_admission`.
* ``available_bytes`` is a zero-argument callable returning live available RAM
  in bytes. A missing/broken/non-integer/non-positive reading is a
  ``MemoryError`` (never silently ignored, never treated as unlimited) and
  fails closed before any pool is created or any job is submitted.
* Parent data (descriptors, canvas, armed relative-photometry factors) is
  assumed stable for the duration of a plan solve. The provider snapshots the
  factors before Step A and this module re-checks their identity just before
  yielding an admitted pool (after any ``on_decision`` callback), so a factor
  change is refused instead of mixing Step-A serial pixels and Step-C child
  pixels from different factor states.
* Control decisions never touch the plan: no provenance, no serialization, no
  ``plan_sha256`` input is influenced by this module.

The admission policy itself stays purely deterministic (no system read) in the
separate module :mod:`photometric_pair_admission`; imports of the admission
policy and the pool are local so importing this module has no side effect and
there is no import cycle with ``photometric_provider``.
"""

from __future__ import annotations

import contextlib
import math
import multiprocessing
import numbers
import sys
from dataclasses import dataclass

__all__ = ["PairPoolRequest"]


@dataclass(frozen=True)
class PairPoolRequest:
    """Frozen explicit opt-in request for the Step-C pair pool.

    ``requested_workers`` and ``cpu_slots`` are plain integers already bounded
    by the future caller; ``available_bytes`` is a zero-argument callable
    reading live available RAM in bytes; ``on_decision`` is an optional
    parent-side callback receiving the single :class:`PairAdmission` decision.
    """

    requested_workers: int
    cpu_slots: int
    available_bytes: object
    on_decision: object = None


def _validate_factor(raw, frame_id: str) -> tuple[float, float, float]:
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ValueError(
            f"relative photometry factor for {frame_id!r} must be an RGB "
            f"triplet, got {raw!r}"
        )
    triplet = []
    for component in raw:
        if isinstance(component, bool) or not isinstance(
            component, (numbers.Real,)
        ):
            raise TypeError(
                f"relative photometry factor components for {frame_id!r} must "
                f"be numbers, got {component!r}"
            )
        value = float(component)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"relative photometry factor components for {frame_id!r} must "
                f"be finite positive numbers, got {component!r}"
            )
        triplet.append(value)
    return (triplet[0], triplet[1], triplet[2])


def _snapshot_parent_factors(frames) -> dict[str, tuple[float, float, float]] | None:
    """Snapshot the parent-armed factors for exactly the used descriptors.

    Returns ``None`` when relative photometry is OFF (no frame has a factor).
    Otherwise full coverage is mandatory: every used descriptor must carry a
    valid finite positive RGB triplet. Only the descriptor ids of the frames
    actually used are transferred, even if the parent map carries extra keys
    for excluded frames. Nothing is armed or mutated in the parent.
    """
    frames = tuple(frames)
    from zemosaic import zemosaic_zegrid_mode as zz  # local: avoid import cycle

    parent_factors = getattr(zz, "_RELATIVE_PHOTOMETRY_FACTORS", None)
    if not parent_factors:
        # Real OFF: no armed table, None, or empty map.
        return None

    snapshot: dict[str, tuple[float, float, float]] = {}
    missing: list[str] = []
    for frame in frames:
        frame_id = str(frame.frame_id.logical_path)
        raw = zz._relative_photometry_factors_for(frame)
        if raw is None:
            missing.append(frame_id)
            continue
        snapshot[frame_id] = _validate_factor(raw, frame_id)
    if missing:
        raise ValueError(
            "relative photometry is armed but is missing factors for used "
            f"descriptor id(s) {sorted(missing)!r}"
        )
    return snapshot


def _verify_parent_factors(frames, expected_factors) -> None:
    """Refuse any parent factor drift versus the pre-Step-A snapshot."""
    try:
        current = _snapshot_parent_factors(frames)
    except Exception as exc:  # invalid/partial current state is drift too
        raise RuntimeError(
            f"relative photometry factors changed and are invalid: {exc}"
        ) from exc
    if current is None and expected_factors is None:
        return
    if current is None or expected_factors is None or current != expected_factors:
        raise RuntimeError(
            "relative photometry factors changed between the pre-Step-A "
            "snapshot and the Step-C dispatch/entry; refusing to mix factor "
            "states"
        )


def _read_live_available_bytes(request: PairPoolRequest) -> int:
    """Read and validate live RAM; any invalid/missing probe is MemoryError."""
    probe = getattr(request, "available_bytes", None)
    if not callable(probe):
        raise MemoryError(
            "pair pool live RAM probe is missing or not callable: "
            f"{probe!r}"
        )
    try:
        value = probe()
    except Exception as exc:
        raise MemoryError(
            f"pair pool live RAM probe failed: {exc}"
        ) from exc
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise MemoryError(
            f"pair pool live RAM probe must return a plain integer, got {value!r}"
        )
    value = int(value)
    if value <= 0:
        raise MemoryError(
            f"pair pool live RAM probe must be > 0 bytes, got {value!r}"
        )
    return value


def _announce(request: PairPoolRequest, decision) -> None:
    callback = getattr(request, "on_decision", None)
    if callback is None:
        return
    if not callable(callback):
        raise TypeError(
            f"PairPoolRequest.on_decision must be callable or None, got "
            f"{callback!r}"
        )
    callback(decision)


def _make_pair_pool_context(
    *,
    request: PairPoolRequest,
    frames,
    canvas,
    frame_ids,
    relative_factors,
    serial_peak_bytes: int,
    ram_budget_bytes: int,
    max_source_px: int,
    max_bbox_px: int,
    frame_count: int,
):
    """Build the ``stream.pair_pool_context(pair_count)`` factory.

    All numeric terms are the exact validated integers computed by the
    provider: full ``_estimate_peak_bytes`` (zones included),
    ``ram_budget_bytes``, ``S = max source_h*source_w``,
    ``A = max bbox_area`` and the provider frame count ``n``.
    """
    if not isinstance(request, PairPoolRequest):
        raise TypeError(
            f"request must be a PairPoolRequest, got {type(request).__name__}"
        )
    frames = tuple(frames)
    frame_ids = tuple(frame_ids)
    actual_ids = tuple(str(f.frame_id.logical_path) for f in frames)
    if actual_ids != frame_ids:
        raise ValueError(
            "frame_ids do not match the frozen descriptor sequence: "
            f"expected {frame_ids!r}, got {actual_ids!r}"
        )
    if len(frames) != int(frame_count):
        raise ValueError(
            f"frame_count {frame_count!r} does not match frozen descriptors "
            f"({len(frames)})"
        )

    def factory(pair_count: int):
        return _pair_pool_context(
            request=request,
            frames=frames,
            canvas=canvas,
            relative_factors=relative_factors,
            serial_peak_bytes=serial_peak_bytes,
            ram_budget_bytes=ram_budget_bytes,
            max_source_px=max_source_px,
            max_bbox_px=max_bbox_px,
            frame_count=frame_count,
            pair_count=pair_count,
        )

    return factory


@contextlib.contextmanager
def _pair_pool_context(
    *,
    request,
    frames,
    canvas,
    relative_factors,
    serial_peak_bytes,
    ram_budget_bytes,
    max_source_px,
    max_bbox_px,
    frame_count,
    pair_count,
):
    # Local imports: keep this module side-effect free and avoid any cycle with
    # photometric_provider / the solvers.
    from zemosaic.core.zegrid.photometric_pair_admission import (  # noqa: PLC0415
        plan_pair_admission,
    )
    from zemosaic.core.zegrid.photometric_pair_pool import (  # noqa: PLC0415
        OrderedPairPool,
    )

    def _admission(live_available_bytes):
        return plan_pair_admission(
            serial_peak_bytes=serial_peak_bytes,
            max_source_px=max_source_px,
            max_bbox_px=max_bbox_px,
            frame_count=frame_count,
            ram_budget_bytes=ram_budget_bytes,
            live_available_bytes=live_available_bytes,
            cpu_slots=request.cpu_slots,
            requested_workers=request.requested_workers,
            pair_count=pair_count,
            parent_daemon=multiprocessing.current_process().daemon,
        )

    live1 = _read_live_available_bytes(request)
    decision = _admission(live1)
    if decision.pool_workers == 0:
        _announce(request, decision)
        _verify_parent_factors(frames, relative_factors)
        yield None
        return

    pool = OrderedPairPool(
        frames, canvas, relative_factors, workers=2,
    )
    pool.__enter__()
    try:
        live2 = _read_live_available_bytes(request)
        decision2 = _admission(live2)
    except BaseException:
        pool.__exit__(*sys.exc_info())
        raise
    if decision2.pool_workers == 0:
        # Close the pool context BEFORE handing the serial path back; nothing
        # was submitted (spawn is lazy and only starts on submit).
        pool.__exit__(None, None, None)
        _announce(request, decision2)
        _verify_parent_factors(frames, relative_factors)
        yield None
        return
    try:
        _announce(request, decision2)
        _verify_parent_factors(frames, relative_factors)
    except BaseException:
        pool.__exit__(*sys.exc_info())
        raise
    try:
        yield pool
    except BaseException as exc:
        pool.__exit__(type(exc), exc, exc.__traceback__)
        raise
    else:
        pool.__exit__(None, None, None)
