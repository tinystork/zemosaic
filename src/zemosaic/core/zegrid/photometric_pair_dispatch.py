"""ZM-550-M3d4a — injectable ordered-edge pair dispatch helper (inactive).

Shared Step-C parallel path for the D2 global-graph solver and the D2 bis
hybrid solver. The serial path is unchanged and remains the production
behaviour: this module is only reached when the caller's private stream exposes
an explicit ``pair_pool_context`` factory returning an admitted pool.

Contract of :func:`run_ordered_edges`:

* The job generator is lazy and follows the exact ``enumerate(used_edges)``
  order. For each candidate the authoritative common mask is sliced from the
  solver's ``phot_valid`` planes exactly like the serial ``_pair_observation``
  path, packed once with :func:`pack_pair_job`, and released before the job is
  yielded (never all masks materialized at once).
* ``pool.run_ordered`` is invoked once with the lazy jobs, a parent-side
  ``consume`` callback and a ``tick`` callback. No Step-C read happens in the
  parent on this path.
* ``consume`` validates the result identity/order (plain ``PairResult``,
  contiguous ordinal, matching ``u``/``v``), forwards the observation (possibly
  ``None``) to the solver-owned ``accept`` callback, and accumulates the real
  read/decoding/reprojection counters exactly once from each ``PairResult``.
* Progress is emitted parent-only when ``progress.enabled`` with the existing
  ``pairs`` stage, real total, ``kept``/``rejected`` counters and a clear
  parallel label. The waiting ``tick`` reports the current (not advanced)
  counter. No duplicated terminal event is emitted.
* ``pair_loop_s`` is real parent wall time around ``pool.run_ordered``;
  ``pair_stats_s`` is the sum of child kernel times (``PairResult.stats_s``),
  kept distinct from the wall time. Errors propagate; there is never a silent
  serial fallback or a false success on a short/extra result count.
"""

from __future__ import annotations

import time
from numbers import Integral

from zemosaic.core.zegrid.photometric_packed_mask import PackedPhotometricMask

__all__ = ["run_ordered_edges"]


def _is_plain_int(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _iter_jobs(pack_pair_job, used_edges, bboxes, phot_valid):
    for ordinal, cand in enumerate(used_edges):
        n_common, u, v, iy0, iy1, ix0, ix1 = cand
        pu = phot_valid[u]
        pv = phot_valid[v]
        if isinstance(pu, PackedPhotometricMask) and isinstance(
            pv, PackedPhotometricMask
        ):
            common = pu.intersection_mask(pv, (iy0, iy1, ix0, ix1))
        else:
            uy0, _uy1, ux0, _ux1 = bboxes[u]
            vy0, _vy1, vx0, _vx1 = bboxes[v]
            common = (
                pu[iy0 - uy0:iy1 - uy0, ix0 - ux0:ix1 - ux0]
                & pv[iy0 - vy0:iy1 - vy0, ix0 - vx0:ix1 - vx0]
            )
        try:
            job = pack_pair_job(ordinal, cand, common)
        finally:
            common = None
        yield job


def run_ordered_edges(
    *,
    pool,
    used_edges,
    bboxes,
    phot_valid,
    progress,
    read_stats,
    io_metrics,
    accept,
):
    """Run every Step-C pair in exact order through one admitted pool.

    Returns ``(pair_done, pair_loop_s, pair_stats_s)``.
    """
    # Local imports keep the serial path free of worker/provider imports and
    # avoid the worker -> provider -> solver import cycle.
    from zemosaic.core.zegrid.photometric_pair_worker import (  # noqa: PLC0415
        PairResult,
        pack_pair_job,
    )

    total = len(used_edges)
    prog_enabled = bool(getattr(progress, "enabled", False))
    pair_done = 0
    kept_count = 0
    pair_stats_s = 0.0
    slot = None
    if io_metrics is not None:
        by_phase = getattr(io_metrics, "by_phase", None)
        if isinstance(by_phase, dict):
            slot = by_phase.get("C")

    def _tick():
        # Parent-only, reports the current counter without advancing it.
        if prog_enabled and pair_done < total:
            progress.progress(
                "pairs", pair_done, total=total,
                detail="C pairs parallel ordered pool waiting",
            )

    def consume(result):
        nonlocal pair_done, kept_count, pair_stats_s
        if not isinstance(result, PairResult):
            raise TypeError(
                "pool consumed a non-PairResult object: "
                f"{type(result).__name__}"
            )
        ordinal = result.ordinal
        if not _is_plain_int(ordinal):
            raise ValueError(f"PairResult ordinal must be an int, got {ordinal!r}")
        if int(ordinal) != pair_done:
            raise ValueError(
                "PairResult ordinals must be contiguous in parent order: "
                f"expected {pair_done}, got {ordinal!r}"
            )
        cand = used_edges[pair_done]
        u, v = cand[1], cand[2]
        if (not _is_plain_int(result.u) or int(result.u) != int(u)
                or not _is_plain_int(result.v) or int(result.v) != int(v)):
            raise ValueError(
                f"PairResult identity mismatch for ordinal {pair_done}: "
                f"expected ({u}, {v}), got ({result.u!r}, {result.v!r})"
            )
        obs = result.observation
        accept(cand, obs)
        if obs is not None:
            kept_count += 1
        pair_done += 1
        pair_stats_s += max(0.0, float(result.stats_s))
        if isinstance(read_stats, dict):
            read_stats["c_reads"] = int(read_stats.get("c_reads", 0)) + int(
                result.reads
            )
            read_stats["c_read_s"] = float(read_stats.get("c_read_s", 0.0)) + max(
                0.0, float(result.read_s)
            )
        if slot is not None:
            slot["reads"] = int(slot.get("reads", 0)) + int(result.reads)
            slot["read_s"] = float(slot.get("read_s", 0.0)) + max(
                0.0, float(result.read_s)
            )
            slot["decodes"] = int(slot.get("decodes", 0)) + int(result.decoded)
            slot["decode_s"] = float(slot.get("decode_s", 0.0)) + max(
                0.0, float(result.decode_s)
            )
            slot["reprojections"] = int(slot.get("reprojections", 0)) + int(
                result.reprojected
            )
            slot["reproject_s"] = float(slot.get("reproject_s", 0.0)) + max(
                0.0, float(result.reproject_s)
            )
        if prog_enabled:
            progress.progress(
                "pairs", pair_done, total=total, item=(int(u), int(v)),
                extra=(pair_done - kept_count, kept_count),
                extra_labels=("rejected", "kept"),
            )

    jobs = _iter_jobs(pack_pair_job, used_edges, bboxes, phot_valid)

    _loop_t0 = time.monotonic()
    if prog_enabled:
        progress.start(
            "pairs", total=total,
            detail="C pairs parallel ordered pool (independent of global workers)",
        )
    returned = pool.run_ordered(jobs, consume, tick=_tick)
    pair_loop_s = time.monotonic() - _loop_t0
    if returned != total:
        raise RuntimeError(
            f"ordered pair pool consumed {returned!r} results, expected {total}"
        )
    if pair_done != total:
        raise RuntimeError(
            f"ordered pair pool parent consumed {pair_done} results, "
            f"expected {total}"
        )
    if prog_enabled:
        progress.end(
            "pairs", done=pair_done, total=total,
            detail=f"kept={kept_count} rejected={pair_done - kept_count} "
                   f"loop_s={pair_loop_s:.3f} "
                   f"stats_s={pair_stats_s:.3f} (children_sum)",
        )
    return pair_done, pair_loop_s, pair_stats_s
