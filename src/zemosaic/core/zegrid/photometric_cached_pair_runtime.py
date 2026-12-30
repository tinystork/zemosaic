"""ZM-550-M3d7g — cached-pair pool runtime context for the zegrid Step-C path.

This module is an isolated, side-effect-free context manager. It admits a
ready complete projection cache through :func:`plan_cached_pair_admission`,
probes live RAM, rechecks live state before entry, and yields an admitted
:class:`~zemosaic.core.zegrid.photometric_pair_pool.OrderedProjectionPairPool`
or ``None`` for the serial path.

It owns nothing and sizes nothing:

* no FITS decode, no coefficients, no relative-photometry factors -- the
  caller holds the refs and handles the factor guard outside this module;
* no ProjectionStore lifecycle -- the caller owns the stage and the store;
  this module never closes, deletes or cleans the owner store;
* no sizing math of its own -- every number comes from the caller or the
  cached-pair planner;
* no spawn -- the pool executor is created only on pool entry.

Contract
--------
``cached_pair_pool_context`` freezes ``frame_ids``, ``bboxes`` (tuples of
tuples) and ``refs`` (tuples), refuses empty or unequal lengths and ``None``
refs, then probes live RAM exactly once for the first planner call.

* Serial first probe: announce the serial decision once and yield ``None``
  (one probe, no executor).
* Admitted first probe: recheck live immediately before constructing or
  entering the pool, replan with ``min(first, second)`` live bytes (no
  growth) and the same other inputs. Serial now: announce once, yield
  ``None`` with no executor. Otherwise construct the pool from
  ``admission_inputs`` matching the final decision, verify
  ``pool._admission == decision``, then ``with pool: _announce(request,
  decision); yield pool``.

Exactly one announcement is made per valid final decision. Errors --
invalid/raising probes, callback errors, body errors -- propagate with pool
shutdown when a pool was entered; they are never converted to a fallback,
never retried, and the owner store is never touched.
"""

from __future__ import annotations

import contextlib
import multiprocessing

__all__ = ["cached_pair_pool_context"]

_ADMISSION_KEYS = (
    "serial_peak_bytes",
    "ram_budget_bytes",
    "live_available_bytes",
    "cpu_slots",
    "requested_workers",
    "legacy_worker_limit",
    "pair_count",
    "parent_daemon",
)


@contextlib.contextmanager
def cached_pair_pool_context(
    *,
    request,
    frame_ids,
    bboxes,
    canvas,
    refs,
    serial_peak_bytes,
    ram_budget_bytes,
    legacy_worker_limit,
    pair_count,
):
    """Admit a ready complete cached-pair pool, or yield None for serial.

    ``request`` is a :class:`~zemosaic.core.zegrid.photometric_pair_runtime.
    PairPoolRequest` supplying ``cpu_slots``, ``requested_workers``, the live
    RAM probe and the optional ``on_decision`` callback. ``frame_ids``,
    ``bboxes`` and ``refs`` are frozen (tuples of tuples for bboxes, tuples
    for ids and refs); empty inputs, unequal lengths and ``None`` refs are
    refused before any live probe.

    Yields an admitted :class:`OrderedProjectionPairPool` or ``None`` for
    the serial path. Exactly one ``_announcement`` is made per valid final
    decision. The caller owns the ProjectionStore and the refs and handles
    unstaged cache / serial and the factor guard outside this module.
    """
    # Local imports: keep this module side-effect free and avoid any cycle
    # with photometric_provider / the solvers.
    from zemosaic.core.zegrid.photometric_cached_pair_admission import (  # noqa: PLC0415
        plan_cached_pair_admission,
    )
    from zemosaic.core.zegrid.photometric_pair_pool import (  # noqa: PLC0415
        OrderedProjectionPairPool,
        _validate_projection_metadata,
    )
    from zemosaic.core.zegrid.photometric_pair_runtime import (  # noqa: PLC0415
        PairPoolRequest,
        _announce,
        _read_live_available_bytes,
    )
    from zemosaic.core.zegrid.photometric_projection_store import (  # noqa: PLC0415
        projection_nbytes,
    )

    if not isinstance(request, PairPoolRequest):
        raise TypeError(
            "request must be a PairPoolRequest, "
            f"got {type(request).__name__}"
        )

    # Freeze the caller inputs before any live probe or planner call.
    ids = tuple(frame_ids)
    bboxes = tuple(tuple(bbox) for bbox in bboxes)
    refs = tuple(refs)
    if not ids:
        raise ValueError("frame_ids must be a non-empty sequence")
    count = len(ids)
    if len(bboxes) != count or len(refs) != count:
        raise ValueError(
            "frame_ids, bboxes and refs must have equal lengths: "
            f"{count}, {len(bboxes)}, {len(refs)}"
        )
    if any(ref is None for ref in refs):
        raise ValueError("refs must not contain None")

    # Deeper metadata validation via the pair pool validator. Returns frozen
    # snapshots used throughout: no disk I/O, no sizing, no pool, no planner.
    ids, bboxes, refs = _validate_projection_metadata(ids, bboxes, canvas, refs)

    max_bbox_px = max(projection_nbytes(bbox) // 13 for bbox in bboxes)
    frame_count = len(ids)
    parent_daemon = multiprocessing.current_process().daemon

    base_inputs = {
        "serial_peak_bytes": serial_peak_bytes,
        "ram_budget_bytes": ram_budget_bytes,
        "cpu_slots": request.cpu_slots,
        "requested_workers": request.requested_workers,
        "legacy_worker_limit": legacy_worker_limit,
        "pair_count": pair_count,
        "parent_daemon": parent_daemon,
    }

    # First validated live probe -> planner.
    live1 = _read_live_available_bytes(request)
    decision = plan_cached_pair_admission(
        **base_inputs,
        live_available_bytes=live1,
        frame_count=frame_count,
        max_bbox_px=max_bbox_px,
    )

    # Serial on the first probe: one announcement, one probe, no executor.
    if decision.pool_workers == 0:
        _announce(request, decision)
        yield None
        return

    # Admitted: recheck live immediately before constructing/entering the
    # pool. Replan with min(first, second) live bytes -- available RAM never
    # grows between probes -- and the same other inputs.
    live2 = _read_live_available_bytes(request)
    final_inputs = dict(base_inputs)
    final_inputs["live_available_bytes"] = min(live1, live2)
    decision2 = plan_cached_pair_admission(
        **final_inputs,
        frame_count=frame_count,
        max_bbox_px=max_bbox_px,
    )

    # Serial on the recheck: announce once, yield None with no executor.
    if decision2.pool_workers == 0:
        _announce(request, decision2)
        yield None
        return

    # Construct the pool from admission_inputs matching the final decision.
    pool = OrderedProjectionPairPool(
        frame_ids=ids,
        bboxes=bboxes,
        canvas=canvas,
        refs=refs,
        admission_inputs=final_inputs,
    )
    if pool._admission != decision2:
        raise RuntimeError(
            "cached pair pool admission does not match the final decision: "
            f"expected {decision2!r}, got {pool._admission!r}"
        )

    # Exactly one announcement per valid final decision. The callback and
    # the body run inside the pool context so any escape shuts the pool down
    # and propagates; there is no fallback, no retry and no store cleanup.
    with pool:
        _announce(request, decision2)
        yield pool
