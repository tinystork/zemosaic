"""ZM-PHOTO-2B-2 (M2) — experimental GPU pairs-interpolation owner.

Scope (bounded, experimental):
    The ZeGrid **global gauge pairs** pass may send ONLY the per-channel bilinear
    interpolation to one GPU owner process. CPU keeps the exact WCS, coords, clip,
    reset, channel-0 geometric mask, float32 cast, counts, reference, normalizer
    and weighting. Nothing else moves.

Hard rules implemented here:
    * one owner **process** (spawn), parent-created primitives, workers never
      import CuPy and never create reply queues;
    * admission happens BEFORE any slot allocation, and it prices the MEASURED
      owner baseline (a preflight owner process on this host), the shared slots,
      the worker staging and the concurrent pair reservations inside the trusted
      pairs budget — no invented constant;
    * VRAM is bounded with f64 source + coords + f64 output + f32 output + pool/
      context and a fixed headroom; refusal is recorded, never hidden;
    * lease state machine: generation + status, timeout quarantine (a slot is
      never reused before the owner is gone), first timeout/error opens the
      circuit, bounded join/terminate, segments unlinked only after every user
      has exited;
    * any failure → the caller reprojects the SAME decoded CHW with the historical
      CPU path (decode once), with an honest reason.

The GPU device is the one verified by the M1 selection; the owner re-verifies its
own PCI/UUID and its current device before serving anything.

Parity of the interpolation is experimental/empirical; nothing here claims a
qualified GPU photometry or a speed-up.

Profiling (ZM-PHOTO-GPU-PROFILING-P3, always on, no flag to enable):
    the owner writes a FIXED 20-word float64 aggregate of its own per-request
    timings into a dedicated 160-byte shared segment (covered by the existing
    owner protocol-object margin: no admission term changes), and the client
    records host-side per-call stage durations. These are
    DIAGNOSTICS ONLY: no value, route, admission decision or fallback changes
    when they are missing. Mixed clocks are labelled explicitly —
    ``host_perf_counter`` for host wall, ``cuda_event`` for device time. Nothing
    here synchronizes a stream for measurement: the existing blocking D2H already
    orders the events used below.

Pairs lease (ZM-PHOTO-GPU-COORDS-ONCE-P5):
    a photometry pair is THREE channels of ONE coordinates array. The client now
    holds one slot for the whole pair (a LEASE) and submits the three channels as
    three separate requests; only the first request writes the coords region and
    only the owner's first request per lease uploads them to the device. The
    owner retains ``d_coords`` PER LEASED SLOT keyed by the lease id written in
    the shared meta by the client, so retention is bounded by ``slots`` (<= K)
    and priced as ``K*16*A_max`` in the VRAM bound: every admitted slot keeps one
    array (K at K=1 too) and a replacement momentarily holds one more, which is
    also why the bound does not assume freed pool blocks return to the driver.
    The client exposes the pair as a GENERATOR of one fresh float64 plane per
    channel, so the worker's live float64 plane count stays ONE (``8*A``, exactly
    the priced ``staging_bytes``) instead of a ``(3, n_out)`` stack (``24*A``). Requests per pair stay 3
    and every P3 counter keeps its meaning: only ``h2d_coords_s`` (and the new
    ``coords_uploads``/``coords_reused`` counts) moves. A stale/malformed lease
    or shape is REFUSED by the owner (state ERR + bounded reason) and the slot is
    quarantined, so the pair falls back to the CPU on the same decoded CHW.

VRAM telemetry (ZM-PHOTO-GPU-VRAM-TELEMETRY-P6, always on, diagnostics only):
    the owner takes a SPARSE sample of ``memGetInfo`` free/total and of the
    DEFAULT CuPy memory pool (``used_bytes``/``total_bytes``, so
    ``cache = total - used``) at startup, once after the first served request,
    then every ``OWNER_VRAM_SAMPLE_EVERY`` requests, plus one at shutdown. The
    sample is taken while the request's device arrays are still referenced, i.e.
    at the highest-live instant of that request, and it only READS allocator and
    driver counters: no stream synchronization is added, no device allocation,
    no per-request log line. Extremes are therefore SAMPLED low/high water
    marks, never global peaks, and they are labelled as such everywhere.

    The purpose is discrimination, not policy: pool ``used`` rising means the
    owner really holds more live device arrays, pool ``total`` rising with
    ``used`` flat means CuPy is retaining reservations (cache), and driver free
    falling with BOTH pool counters flat means the pressure appeared after the
    owner's startup outside its pool (its own workspace or another process).
    Nothing here changes a value, a route, an admission decision or the
    GPU/CPU fallback; a probe that fails is recorded as a bounded failure with
    its reason and can never be mistaken for a real zero.

    Two baselines are recorded on purpose (review-0 F1): ``*_startup_bytes`` is
    the owner's OWN startup sample (CUDA context and pool already created, no
    request served) and is the baseline of the non-pool arithmetic, so the
    owner's own context is never reported as "growth"; the admission-time free
    VRAM of the handle is kept as a SEPARATE, explicitly labelled quantity
    because it predates the owner and therefore includes that context.

Pool shape attribution (ZM-PHOTO-GPU-POOL-SHAPES-P7, always on, diagnostics
only):
    P6 samples the pool sparsely, so it can prove a climb but not say WHICH
    request shapes closed the intervals where the reservation grew. P7 adds a
    strictly PASSIVE per-request attribution without touching allocation
    lifetime, admission, the route or the fallback:

    * after every SERVED request the owner reads ``pool.total_bytes()`` — a
      plain allocator bookkeeping field, NOT ``memGetInfo``, with no stream
      synchronization, no allocation and no eviction — and compares it with the
      previous successful reading;
    * a positive delta feeds a FIXED top-K event table (request index, ``sh``,
      ``sw``, ``a``, upload flag, before/after reserved, delta) and FIXED
      area-class aggregates (one row per area bin), so storage cannot grow with
      the request count and no per-request array or data is kept. The 8 area
      classes are ADAPTIVE PER RUN: their exact pixel cut points are fractions
      of that run's ``max_area_px`` (last cut at 90 % of Amax; published in the
      segment and the manifest), so NGC-scale 4M/8M/10M requests stay
      distinguishable instead of collapsing into one >=1M bucket;
    * the reading is finished after the blocking D2H, so it describes the pool
      at the end of the request's interval; it says "the reservation grew in the
      interval closed by request i", a CORRELATION with that served request and
      NOT a proof that its own allocation caused the reservation (CuPy may
      split/merge blocks, and on WDDM the driver can move accounting between two
      reads);
    * a failed read is counted with a bounded reason and never becomes a
      fabricated 0; the table is published through its own FIXED shared segment
      and never changes a value, a route, an admission decision or the GPU/CPU
      fallback. GPU-OFF runs create no segment and keep their historical
      manifest/logs.

Pool retention guard (ZM-PHOTO-GPU-VRAM-RECLAIM-P8, always on, fail-closed
when it cannot prove safety):
    P6/P7 are passive, so nothing ever RETURNED the pool's free-block cache to
    the driver: on NGC7023 the owner served 1578 requests with 0 CPU fallbacks
    while its default CuPy pool grew to 8570 MiB reserved for 810 MiB live (the
    P5 lease is only 679 MiB of that). P8 adds the smallest owner-side guard that
    keeps the owner's OWN device reservation inside the admitted model WITHOUT
    touching the lease, the pair protocol, science, admission or the fallback:

    * the guard is on the TOTAL reservation, not the cache: at the SAFE
      inter-request boundary (request served, result signalled, ephemeral device
      references dropped) the owner reads its own default-pool
      ``used_bytes``/``total_bytes`` and requires

          total (= used + cached) + ONE upcoming request <= admitted bound

      where the bound is the EXACT ``device_bound_bytes`` the handle was
      admitted with (recomputed with the same formula only if a payload does not
      carry it, and then published as ``bound_source='recomputed'``). The pool
      may reuse cached blocks, but that is NEVER assumed: the formula reserves a
      full request even when shape-compatible blocks exist, and never enlarges
      the bound to fit the policy;
    * ROUTINE trims are amortised (threshold + hysteresis + exponential backoff,
      at most one ``free_all_blocks()`` per ``RECLAIM_MIN_REQUESTS_BETWEEN``
      served requests). An ENVELOPE violation is URGENT and bypasses the
      hysteresis; if the POST-trim reservation still violates it (total above the
      bound, or no capacity left for the next request) the guard FAILS CLOSED
      before the next device allocation. ``free_all_blocks()`` only returns blocks
      nothing references, so the LIVE leased coords arrays survive by
      construction and are re-read afterwards as a gauge;
    * a failed counter probe, a missing/raising ``free_all_blocks``, a pool that
      reports no LIVE bytes while the owner provably holds a lease (a custom
      allocator: the default pool is not the active one) and any init/boundary
      exception FAIL CLOSED with a bounded reason. A backend with no caching pool
      retains nothing and is reported as an EXPLICIT ``inert_no_caching_pool``
      state, never as "no requests / healthy";
    * overhead is bounded: two allocator-counter reads per served request (same
      class as P7's single read, sync-free, no ``memGetInfo``) plus at most one
      routine trim per hysteresis window, with every trim's wall cost published
      (``free_all_blocks`` is a cudaFree-class call and MAY synchronize; that is
      why it is amortised and measured);
    * this cannot eliminate a CUDA OOM: a burst can exceed the model INSIDE the
      just-completed request, and external device pressure is invisible to the
      owner's own counters. Those cases keep the existing per-pair CPU fallback.
    * on WDDM the driver's ``memGetInfo`` free figure is deliberately NOT a gate
      (P6 measured it collapsing to 0 MiB); the guard uses the allocator's own
      counters only.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as _queue
import time
from dataclasses import dataclass, field
from multiprocessing import shared_memory as _shm
from typing import Any

import numpy as np

from zemosaic.core.zegrid import execution as zxe

__all__ = [
    "GpuPhotometryUnavailable",
    "plan_requirements",
    "plan_slots",
    "preflight_owner",
    "activate",
    "init_client",
    "get_client",
    "reproject_via_client",
    "bounded_reason",
    "BOUNDED_REASONS",
    "CLIENT_PARCEL_PARITY",
    "CLIENT_PARCEL_SCOPE",
    "probe_device_vram",
    "record_vram_sample",
    "summarize_vram_pressure",
    "vram_sample_due",
    "OWNER_VRAM_SAMPLE_EVERY",
    "record_shape_probe",
    "read_owner_shape",
    "OWNER_SHAPE_EVENTS",
    "PoolReclaimPolicy",
    "pool_request_peak_bytes",
    "pool_reclaim_bound_bytes",
    "build_reclaim_policy",
    "sample_pool_counters",
    "reclaim_pool_blocks",
    "RECLAIM_MIN_REQUESTS_BETWEEN",
]

# ---------------------------------------------------------------- constants
SLOT_TIMEOUT_S = 2.0
DONE_TIMEOUT_S = 10.0
OWNER_JOIN_S = 5.0
PREFLIGHT_TIMEOUT_S = 60.0
READY_TIMEOUT_S = 60.0

#: Extra host bytes for the owner's protocol objects (queues/events/loop state)
#: on top of the MEASURED baseline of an equivalent preflight process.
#: The profiling/telemetry counter segment (``OWNER_STATS_BYTES``, a fixed
#: protocol object well under 512 B, not per slot) and the P5 lease meta column
#: (+4 B per slot in the separate meta segment, <= 56 B for the workers cap) are
#: COVERED by this margin: both are real allocations, but a few hundred bytes of
#: a 16 MiB protocol-object allowance, so they add no admission term and cannot
#: change K, ``shared_bytes`` or a reservation.
OWNER_BASELINE_MARGIN_BYTES = 16 * 1024 * 1024
#: Fixed device headroom for kernels/allocator/pool above the modelled live set.
DEVICE_FIXED_OVERHEAD_BYTES = 64 * 1024 * 1024
#: Free-VRAM margin that must remain untouched after the modelled bound.
VRAM_HEADROOM_BYTES = 256 * 1024 * 1024
#: Live-set multiplier for allocator retention / temporaries (f64 out + f32 out).
DEVICE_LIVE_FACTOR = 2

#: ZM-PHOTO-GPU-VRAM-RECLAIM-P8: POLICY numbers (choices, never measurements).
#: A release below this cached volume can never matter for a run whose per-request
#: transient is hundreds of MiB, so it is not worth a cudaFree round trip.
RECLAIM_CACHED_FLOOR_BYTES = 256 * 1024 * 1024
#: ... and the high-water mark also scales with ONE request's device transient.
RECLAIM_REQUEST_PEAK_FACTOR = 2
#: HARD lower bound on requests between two release attempts: the hysteresis
#: that makes the amortised cost a free_all_blocks call every N requests at most.
RECLAIM_MIN_REQUESTS_BETWEEN = 8
#: A release that returned less than this (or less than an eighth of what was
#: reserved, for a small pool) is INEFFECTIVE: it is counted, the threshold backs
#: off, and a persistent failure fails the policy closed.
RECLAIM_MIN_DROP_BYTES = 8 * 1024 * 1024
#: Consecutive ineffective ROUTINE releases before fail-closed. An ENVELOPE
#: violation does not wait: if the post-trim reservation cannot fit the next
#: request, the policy fails closed on that very attempt.
RECLAIM_MAX_INEFFECTIVE = 3
#: Exponential backoff cap on the cached high-water mark after an ineffective
#: attempt, so a pool that cannot release is never asked on every request.
RECLAIM_BACKOFF_MAX = 8

PARITY_LABEL = "unqualified_empirical_f32"
SCOPE_LABEL = "pairs_interpolation_only"
CLIENT_PARCEL_PARITY = PARITY_LABEL
CLIENT_PARCEL_SCOPE = SCOPE_LABEL

#: Owner profiling counters + VRAM gauges: one FIXED float64 array (41 P6/P7
#: words + 22 append-only P8 reclaim words = 63 words = 504 B), created once,
#: written by the owner, read by the parent (live and after the owner exits).
#: Deliberately a bare counter array (no pickles, no new queue, no feeder
#: thread) so it cannot grow with the number of requests.
OWNER_STATS_WORDS = 63
OWNER_STATS_BYTES = 8 * OWNER_STATS_WORDS
#: Fixed-size counter flush period (requests). Keeps the numbers usable when the
#: owner is terminated before its final write; one bounded store per period.
OWNER_STATS_FLUSH_EVERY = 8

#: ZM-PHOTO-GPU-VRAM-TELEMETRY-P6: SPARSE device/pool sampling cadence (requests).
#: One sample after the first served request, then every N requests, plus one at
#: startup and one at shutdown. At 64 the whole NGC7023 gauge (526 pairs = 1578
#: requests) yields ~27 samples: enough to see a trend, bounded enough that the
#: driver/allocator counter reads cannot matter for a phase that takes minutes,
#: and NOT a per-request observation.
OWNER_VRAM_SAMPLE_EVERY = 64

#: ZM-PHOTO-GPU-POOL-SHAPES-P7: bounded top-K event table + bounded area-class
#: aggregates. One cheap ``pool.total_bytes()`` counter read per SERVED request
#: (allocator bookkeeping only: no ``memGetInfo``, no stream sync, no
#: allocation), compared with the previous successful reading. Positive deltas
#: feed a FIXED table, so the storage is CONSTANT (never proportional to the
#: number of requests/pairs) and no per-request data is retained.
OWNER_SHAPE_EVENTS = 8
#: A positive reservation delta below this floor is folded into the area-class
#: totals but does NOT occupy a top-K event slot (allocator noise / bookkeeping).
SHAPE_GROWTH_MIN_BYTES = 256 * 1024
#: Area classes are ADAPTIVE PER RUN: their 7 cut points are fixed fractions of
#: the payload's own ``max_area_px``, with the last cut at 90 % of Amax so a
#: request just below Amax and one AT/near Amax stay distinguishable. This keeps
#: meaningful resolution at the run's real Amax instead of collapsing every
#: large NGC-scale request into a single >=1M bin. Exact pixel cut points are
#: published in the segment and in the manifest; memory stays fixed (7 words).
SHAPE_AREA_BIN_FRACTIONS = (
    (1, 8), (2, 8), (3, 8), (4, 8), (5, 8), (6, 8), (9, 10),
)
SHAPE_AREA_BOUNDARY_COUNT = len(SHAPE_AREA_BIN_FRACTIONS)
SHAPE_AREA_BINS = SHAPE_AREA_BOUNDARY_COUNT + 1


def shape_area_boundaries(max_area_px) -> tuple[int, ...]:
    """The 7 exact pixel cut points for THIS run (from ``max_area_px``).

    Pure and bounded: fractions of the admitted maximum output area, kept
    strictly increasing even for a tiny maximum (a synthetic test double), so
    ``_area_bin_index`` always has 8 well-defined classes.
    """
    try:
        amax = max(1, int(max_area_px))
    except (TypeError, ValueError):
        amax = 1
    bounds: list[int] = []
    for num, den in SHAPE_AREA_BIN_FRACTIONS:
        bound = int(round(amax * num / float(den)))
        if bound < 1:
            bound = 1
        if bounds and bound <= bounds[-1]:
            bound = bounds[-1] + 1
        bounds.append(bound)
    return tuple(bounds)


#: Fixed header words of the shape segment (all float64 like the P6 block).
_OWNER_SHAPE_HEADER = (
    "shape_probe_attempts",
    "shape_probe_reads",
    "shape_probe_errors",
    "shape_probe_error_mask",
    #: a failed read BREAKS the comparison chain (fail-closed): the next success
    #: re-establishes the baseline and is NOT attributed cross-gap growth.
    "shape_probe_gaps",
    "shape_last_request",
    "shape_last_reserved_bytes",
    "shape_baseline_reserved_bytes",
    "shape_growth_events",
    "shape_growth_dropped",
    "shape_growth_total_bytes",
    "shape_peak_growth_delta_bytes",
) + tuple(
    f"shape_bound_px_{i}" for i in range(SHAPE_AREA_BOUNDARY_COUNT)
)
#: One fixed event row. ``request`` is the empty-slot sentinel when < 0; every
#: other field is a byte/shape number (never an array, never a path).
_SHAPE_EVENT_FIELDS = (
    "request",
    "sh",
    "sw",
    "a",
    "uploaded",
    "reserved_before_bytes",
    "reserved_after_bytes",
    "delta_bytes",
    "area_bin",
)
#: One fixed area-class row: how many requests landed there, how many grew the
#: reservation, by how many bytes in total and the largest single delta.
_SHAPE_BIN_FIELDS = (
    "requests",
    "growth_requests",
    "growth_bytes",
    "max_delta_bytes",
)
_OWNER_SHAPE_EVENT_WORDS = OWNER_SHAPE_EVENTS * len(_SHAPE_EVENT_FIELDS)
_OWNER_SHAPE_BIN_WORDS = SHAPE_AREA_BINS * len(_SHAPE_BIN_FIELDS)
OWNER_SHAPE_WORDS = (
    len(_OWNER_SHAPE_HEADER)
    + _OWNER_SHAPE_EVENT_WORDS
    + _OWNER_SHAPE_BIN_WORDS
)
#: 123 words = 984 B: a fixed protocol object, far below the existing
#: ``OWNER_BASELINE_MARGIN_BYTES`` allowance, so it adds no admission term.
OWNER_SHAPE_BYTES = 8 * OWNER_SHAPE_WORDS

#: Gauge words whose "never measured" state needs the -1.0 sentinel.
_SHAPE_UNKNOWN_WORDS = frozenset({
    "shape_last_request",
    "shape_last_reserved_bytes",
    "shape_baseline_reserved_bytes",
    "shape_peak_growth_delta_bytes",
})

#: Bounded probe-failure reasons (bit per reason), mirroring P6's mask idea.
_SHAPE_ERROR_BITS = {
    "pool_unavailable": 1,
    "pool_total": 2,
    "unexpected": 4,
}
_SHAPE_ERROR_NAMES = (
    ("pool_unavailable", 1),
    ("pool_total", 2),
    ("unexpected", 4),
)

#: Review-0 F1: the non-pool figure is only SIGNALLED above this absolute floor
#: AND above ``VRAM_NON_POOL_SIGNAL_SHARE`` of the observed post-startup free drop
#: (scale-free, so a large pool cannot deaden the hint and a small drop cannot
#: trigger it). The number itself is always published; only the hint is gated.
VRAM_NON_POOL_SIGNAL_MIN_BYTES = 64 * 1024 * 1024
VRAM_NON_POOL_SIGNAL_SHARE = 0.25
#: Review-0 L1: a pool that reserves more than it hands out is NORMAL for this
#: workload (one transient coords array per lease), so the observation is a
#: neutral hint and is not reported at all below this floor.
VRAM_POOL_CACHE_HINT_MIN_BYTES = 64 * 1024 * 1024

#: word index -> (name, kind). ``sum``/``max`` pairs are accumulated per request;
#: ``attach_s`` is a single startup duration.
_OWNER_STATS_LAYOUT = (
    ("requests_done", "count"),
    ("requests_failed", "count"),
    ("timed_requests", "count"),
    ("h2d_src_sum_s", "sum"),
    ("h2d_src_max_s", "max"),
    ("h2d_coords_sum_s", "sum"),
    ("h2d_coords_max_s", "max"),
    ("kernel_ms_sum", "sum"),
    ("kernel_ms_max", "max"),
    ("d2h_sync_sum_s", "sum"),
    ("d2h_sync_max_s", "max"),
    ("d2h_dev_ms_sum", "sum"),
    ("d2h_dev_ms_max", "max"),
    ("req_host_sum_s", "sum"),
    ("req_host_max_s", "max"),
    ("attach_s", "single"),
    #: explicit ATTACH SENTINEL (1.0 once the owner mapped its segments and wrote
    #: this header): distinguishes "child died before attach" from "attached and
    #: served zero", and does not rely on attach_s being non-zero (a genuinely
    #: instantaneous attach can measure 0.0).
    ("attached", "flag"),
    #: CUDA-event reads that failed (e.g. cudaErrorNotReady). ``timed_requests``
    #: stays the count of SUCCESSFUL device reads, so a failed read can never
    #: look like a served-nothing request.
    ("device_time_errors", "count"),
    #: P5: coords H2D uploads actually performed by the owner, and requests that
    #: reused the coords retained for their lease. ``coords_uploads`` must equal
    #: the number of PAIRS served; ``h2d_coords_s`` keeps its "host wall around
    #: cp.asarray(coords)" meaning and is ~0 for every reuse request.
    ("coords_uploads", "count"),
    ("coords_reused", "count"),
    #: P5: the LIVE retention of the lease cache at the last served request
    #: (gauge words, not sums): how many slot entries and how many device bytes
    #: the owner actually holds. Lets a real run confirm the admission model
    #: instead of trusting it.
    ("coords_cache_slots", "gauge"),
    ("coords_cache_bytes", "gauge"),
    # ------------------------------------------------------------------ P6
    # VRAM telemetry. SPARSE gauges (see ``OWNER_VRAM_SAMPLE_EVERY``): the
    # cadence in requests, how many samples produced a usable number, how many
    # attempts hit at least one failed probe, the bounded probe-failure mask
    # (see ``_VRAM_ERROR_BITS``) and the request index of the last attempt.
    # A failing probe is COUNTED WITH ITS REASON and never turned into a zero:
    # an unknown byte count stays -1.0 in the segment (see
    # ``_VRAM_UNKNOWN_WORDS``) and reads back as ``None``.
    ("vram_cadence", "gauge"),
    ("vram_samples", "count"),
    ("vram_sample_errors", "count"),
    ("vram_probe_error_mask", "gauge"),
    ("vram_last_sample_request", "gauge"),
    # driver view (memGetInfo): first/last/min free, last total
    ("vram_free_first_bytes", "gauge"),
    ("vram_free_last_bytes", "gauge"),
    ("vram_free_min_bytes", "gauge"),
    ("vram_total_bytes", "gauge"),
    # THIS owner's default CuPy pool: live bytes (used) and blocks it RESERVED
    # from the driver (total); cache = total - used, derived on read.
    ("vram_pool_used_first_bytes", "gauge"),
    ("vram_pool_used_last_bytes", "gauge"),
    ("vram_pool_used_max_bytes", "gauge"),
    ("vram_pool_total_first_bytes", "gauge"),
    ("vram_pool_total_last_bytes", "gauge"),
    ("vram_pool_total_max_bytes", "gauge"),
    # POST-OWNER-STARTUP baseline pair: written ONLY by the startup sample, i.e.
    # after this owner's CUDA context and pool exist and before any request.
    # The non-pool arithmetic is computed from THIS pair, so the owner's own
    # context is never reported as "growth" (review-0 F1).
    ("vram_free_startup_bytes", "gauge"),
    ("vram_pool_total_startup_bytes", "gauge"),
    # The pool reservation measured AT THE INSTANT that produced ``free_min``,
    # so the free drop and the reservation growth are a MATCHED pair instead of
    # two extrema from different samples. -1.0 when that instant lacked a pool
    # number (never a stale value from another sample).
    ("vram_pool_total_at_free_min_bytes", "gauge"),
    # 1.0 when the MOST RECENT sample carried BOTH pool counters. The ``*_last``
    # pool words are independent gauges (each advances only when its probe
    # answers), so their difference is a MATCHED cache only while this is 1.0;
    # rework-2 requires that difference to be withheld otherwise.
    ("vram_pool_pair_last", "gauge"),
    # ------------------------------------------------------------------ P8
    # Pool-retention guard. ``attempts`` counts the ``free_all_blocks()`` calls
    # actually made (never the decisions to keep), ``releases`` how many returned
    # cached bytes, ``ineffective`` how many returned (next to) nothing,
    # ``probe_errors`` the failed allocator reads and ``refused_requests`` the
    # requests refused after failing closed. ``reserved_before/after`` are the
    # pool's TOTAL bytes (used + cached) around the last attempt, ``cached_*`` the
    # free-block part, ``used_after`` the LIVE bytes after the trim (it must still
    # contain the P5 lease: the "lease retained" witness), ``peak_request`` the
    # one-request transient the envelope reserves, ``bound`` the EXACT admitted
    # device bound and ``bound_source`` whether it came from the handle (1) or was
    # recomputed (2). ``state`` is 1 active / 2 inert (no caching pool) / 3 failed
    # closed; ``fail_code`` is the bounded reason (see ``_RECLAIM_FAIL_CODES``).
    ("reclaim_attempts", "count"),
    ("reclaim_releases", "count"),
    ("reclaim_ineffective", "count"),
    ("reclaim_probe_errors", "count"),
    ("reclaim_refused_requests", "count"),
    ("reclaim_reserved_before", "gauge"),
    ("reclaim_reserved_after", "gauge"),
    ("reclaim_bytes_before", "gauge"),
    ("reclaim_bytes_after", "gauge"),
    ("reclaim_used_after", "gauge"),
    ("reclaim_released_total_bytes", "count"),
    ("reclaim_peak_cached_bytes", "gauge"),
    ("reclaim_high_water_bytes", "gauge"),
    ("reclaim_bound_bytes", "gauge"),
    ("reclaim_bound_source", "gauge"),
    ("reclaim_peak_request_bytes", "gauge"),
    ("reclaim_last_request", "gauge"),
    ("reclaim_fail_code", "gauge"),
    ("reclaim_state", "gauge"),
    ("reclaim_sum_s", "sum"),
    ("reclaim_max_s", "max"),
    ("reclaim_fail_closed", "flag"),
)
assert len(_OWNER_STATS_LAYOUT) == OWNER_STATS_WORDS

#: Gauge words whose "not measured yet" state needs its own SENTINEL: ``0`` is a
#: legitimate value for every one of them (an empty pool, a genuine 0 free), so
#: the segment starts at -1.0 and :func:`read_owner_stats` maps -1.0 to ``None``.
#: A zeroed (never written) segment therefore cannot be read as "0 bytes used".
_VRAM_UNKNOWN_WORDS = frozenset({
    "vram_last_sample_request",
    "vram_free_first_bytes",
    "vram_free_last_bytes",
    "vram_free_min_bytes",
    "vram_total_bytes",
    "vram_pool_used_first_bytes",
    "vram_pool_used_last_bytes",
    "vram_pool_used_max_bytes",
    "vram_pool_total_first_bytes",
    "vram_pool_total_last_bytes",
    "vram_pool_total_max_bytes",
    "vram_free_startup_bytes",
    "vram_pool_total_startup_bytes",
    "vram_pool_total_at_free_min_bytes",
})

#: P8 gauges whose "not measured yet" state needs the same -1.0 sentinel: 0 is a
#: legitimate cached volume and 0 fail-code means "no failure", so an unwritten
#: word must never be read as one of those.
_RECLAIM_UNKNOWN_WORDS = frozenset({
    "reclaim_reserved_before",
    "reclaim_reserved_after",
    "reclaim_bytes_before",
    "reclaim_bytes_after",
    "reclaim_used_after",
    "reclaim_last_request",
    #: a high-water mark that was never observed must read as UNKNOWN, not as a
    #: measured "the cache never exceeded 0 bytes".
    "reclaim_peak_cached_bytes",
})

#: Bounded fail-closed reasons of the reclaim guard, published as ONE integer
#: word (never a raw exception string / path). ``0`` means "did not fail".
_RECLAIM_FAIL_CODES = {
    "pool_probe_failed": 1,
    "pool_reclaim_unavailable": 2,
    "pool_reclaim_error": 3,
    "pool_total_above_bound": 4,
    "pool_no_capacity_next_request": 5,
    "pool_reclaim_ineffective": 6,
    "pool_probe_failed_after_reclaim": 7,
    "reclaim_init_failed": 8,
    "reclaim_boundary_error": 9,
    "pool_not_active_suspected": 10,
}
_RECLAIM_FAIL_NAMES = {v: k for k, v in _RECLAIM_FAIL_CODES.items()}

#: Policy state published in ``reclaim_state``: an ABSENT policy must be visible,
#: never disguised as a healthy run that simply served no requests.
_RECLAIM_STATE_ACTIVE = 1
_RECLAIM_STATE_INERT_NO_POOL = 2
_RECLAIM_STATE_FAILED_CLOSED = 3
_RECLAIM_STATE_NAMES = {
    _RECLAIM_STATE_ACTIVE: "active",
    _RECLAIM_STATE_INERT_NO_POOL: "inert_no_caching_pool",
    _RECLAIM_STATE_FAILED_CLOSED: "failed_closed",
}
_RECLAIM_BOUND_SOURCE_CODES = {"admitted": 1, "recomputed": 2}
_RECLAIM_BOUND_SOURCE_NAMES = {
    v: k for k, v in _RECLAIM_BOUND_SOURCE_CODES.items()
}

#: Bounded probe-failure reasons (bit per reason) published as one mask word, so
#: "which probe failed" survives without an unbounded list of strings. Unknown
#: reasons collapse to ``unexpected``: a hostile/exception-typed message can
#: never explode the manifest cardinality.
_VRAM_ERROR_BITS = {
    "memgetinfo": 1,
    "pool_unavailable": 2,
    "pool_used": 4,
    "pool_total": 8,
    "unexpected": 16,
}
_VRAM_ERROR_NAMES = (
    ("memgetinfo", 1),
    ("pool_unavailable", 2),
    ("pool_used", 4),
    ("pool_total", 8),
    ("unexpected", 16),
)

# shared-meta columns (int32)
_M_STATE, _M_GEN, _M_SH, _M_SW, _M_A, _M_ERR = 0, 1, 2, 3, 4, 5
#: P5 pair-lease column (int32): ``-lease`` = "upload the coords for this lease",
#: ``+lease`` = "reuse the coords you retained for this lease". ``0`` is never a
#: valid lease word: the owner refuses it instead of guessing.
_M_LEASE = 6
_META_LEN = 7
_META_BYTES = 4

#: Owner -> client error codes written in ``_M_ERR`` when the request is refused
#: (the state is ``_ST_ERR`` in that case). ``0`` keeps its historical meaning
#: "no specific code / generic owner error".
_ERR_NONE, _ERR_COORDS, _ERR_RECLAIM = 0, 1, 2

_ST_EMPTY, _ST_REQ, _ST_DONE, _ST_ERR = 0, 1, 2, 3

#: The photometry pair the coords lease is defined for (one coords array, 3
#: channel planes). Any other channel count is refused, never reinterpreted.
_PAIR_CHANNELS = 3

# control words (int32)
_C_CIRCUIT, _C_OWNER_ERRORS = 0, 1
_CTL_LEN = 2

_SHM_PREFIX = "zemosaic_gpu_photo"


#: Closed set of per-pair fallback reasons published in the manifest. Anything
#: else collapses to ``unexpected:<ExceptionType>`` / ``other`` so a hostile or
#: path-bearing message can never explode the manifest cardinality.
BOUNDED_REASONS = frozenset({
    "no_client",
    "geometry_not_eligible",
    "circuit_open",
    "slot_acquire_timeout",
    "slot_invalid",
    "request_too_large",
    "bad_coords",
    "submit_failed",
    "owner_timeout",
    "generation_mismatch",
    "owner_error",
    #: P5: the pair is not the 3-channel shape this lease protocol describes.
    "unsupported_channels",
    #: P5: the owner refused a stale/malformed lease or a shape that does not
    #: match the coords it retained (fail-closed, never a served result).
    "coords_missing",
    #: P5: a client-side allocation (stack/coords/result) hit MemoryError before
    #: any slot was taken (or the lease was quarantined); the pair falls back to
    #: the CPU on the same decoded CHW.
    "out_of_memory",
    #: P8: the owner's pool-retention policy failed closed (it could not prove
    #: the allocator stays inside the admitted device model). The pair takes the
    #: proven CPU fallback; no NEW device allocation is attempted.
    "vram_reclaim_failed",
})


def bounded_reason(exc: BaseException) -> str:
    """Map a client exception to a bounded, manifest-safe route reason."""
    if type(exc).__name__ != "GpuPhotometryUnavailable":
        return f"unexpected:{type(exc).__name__}"
    reason = str(getattr(exc, "reason", "") or "")
    if reason in BOUNDED_REASONS:
        return reason
    if reason.startswith("submit_failed"):
        return "submit_failed"
    return "other"


def _owner_stats_words() -> dict:
    """A zeroed owner-stats dict in layout order.

    VRAM byte gauges start at the -1.0 "never measured" sentinel (never 0: see
    ``_VRAM_UNKNOWN_WORDS``) so an unwritten segment cannot fake an empty pool.
    """
    return {
        name: (-1.0 if (name in _VRAM_UNKNOWN_WORDS
                        or name in _RECLAIM_UNKNOWN_WORDS) else 0.0)
        for name, _kind in _OWNER_STATS_LAYOUT
    }


def _write_owner_stats(view, stats: dict) -> None:
    """Copy ``stats`` into the shared float64 view (best-effort, never raises).

    A ``None`` value must NOT become a fake zero: for the VRAM gauges it is
    written as the ``-1.0`` "never measured" sentinel, exactly what the reader
    maps back to ``None`` (review-0 L2). Non-VRAM words keep their historical
    ``0.0`` fallback so no existing counter changes meaning.
    """
    for idx, (name, _kind) in enumerate(_OWNER_STATS_LAYOUT):
        try:
            value = stats.get(name)
            if value is None:
                view[idx] = (
                    -1.0
                    if (name in _VRAM_UNKNOWN_WORDS
                        or name in _RECLAIM_UNKNOWN_WORDS)
                    else 0.0
                )
            else:
                view[idx] = float(value)
        except Exception:  # noqa: BLE001 - diagnostics never break the owner
            return


# ---------------------------------------------------------------- VRAM gauges
def _known_bytes(value) -> int | None:
    """Read a shared gauge: negative/absent means "never measured", not 0."""
    if value is None:
        return None
    try:
        as_float = float(value)
    except (TypeError, ValueError):
        return None
    if as_float < 0.0:
        return None
    return int(as_float)


def probe_device_vram(cp) -> dict:
    """ONE sparse sample of driver free/total + this owner's default CuPy pool.

    Read-only and allocation-free on the device: ``cudaMemGetInfo`` and the
    pool's accounting counters. Nothing here synchronizes a stream (no event, no
    ``synchronize``, no copy), so the caller may take it inline without ordering
    the request. Never raises: a probe that fails is reported as ``None`` plus a
    bounded reason token, because an unavailable byte count must never be
    presented as 0.

    Semantics (same as ``gpu_memory.device_memory_snapshot``, kept local so the
    owner performs no extra pinned-pool probe and imports no extra module):

    * ``free``/``total`` are the DRIVER's view for the current device;
    * ``pool_used`` is what THIS owner's default pool currently hands out;
    * ``pool_total`` is what that pool RESERVED from the driver, so
      ``cache = pool_total - pool_used`` is retention, already counted as used
      by ``memGetInfo`` (the two must never be added together).
    """
    out: dict = {
        "free_bytes": None,
        "total_bytes": None,
        "pool_used_bytes": None,
        "pool_total_bytes": None,
        "errors": [],
    }
    try:
        free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
        out["free_bytes"] = int(free_bytes)
        out["total_bytes"] = int(total_bytes)
    except Exception:  # noqa: BLE001 - telemetry never raises
        out["errors"].append("memgetinfo")
    pool = None
    try:
        pool = cp.get_default_memory_pool()
    except Exception:  # noqa: BLE001 - backend without a default pool
        out["errors"].append("pool_unavailable")
    if pool is not None:
        # Read the two counters INDEPENDENTLY: one failing must not discard the
        # other, and neither may be replaced by a fabricated 0.
        try:
            value = pool.used_bytes()
            if value is not None:
                out["pool_used_bytes"] = int(value)
        except Exception:  # noqa: BLE001
            out["errors"].append("pool_used")
        try:
            value = pool.total_bytes()
            if value is not None:
                out["pool_total_bytes"] = int(value)
        except Exception:  # noqa: BLE001
            out["errors"].append("pool_total")
    out["ok"] = any(
        out[k] is not None
        for k in ("free_bytes", "total_bytes", "pool_used_bytes",
                  "pool_total_bytes")
    )
    return out


def _merge_vram_sample(stats: dict, sample: dict, requests_done: int) -> None:
    """Fold ONE sample into the counter dict (bounded, fail-open).

    ``vram_samples`` counts attempts that produced at least one usable number and
    ``vram_sample_errors`` attempts that hit at least one failed probe; a PARTIAL
    sample is counted in both, which is the honest reading (something was
    measured, something was not). Extremes are SAMPLED low/high water marks.

    Two baselines are recorded deliberately (review-0 F1):

    * ``*_startup_bytes`` — written ONLY by the startup sample (``requests_done
      == 0``), i.e. with this owner's CUDA context and pool already created and
      no request served. This is the baseline the non-pool arithmetic uses, so
      the owner's own context cannot be mistaken for external growth;
    * ``*_first_bytes`` — the first SUCCESSFUL value, whenever it came.

    ``vram_pool_total_at_free_min_bytes`` is the pool reservation measured at the
    very sample that produced ``free_min``, so free drop and reservation growth
    stay a MATCHED pair. It is cleared to the sentinel if that sample had no pool
    number, so a stale value from another instant can never be paired.

    Never raises: a telemetry bug must not touch serving.
    """
    try:
        sample = sample if isinstance(sample, dict) else {}
        errors = [e for e in (sample.get("errors") or ())
                  if e in _VRAM_ERROR_BITS]
        usable = any(
            sample.get(k) is not None
            for k in ("free_bytes", "total_bytes", "pool_used_bytes",
                      "pool_total_bytes")
        )
        if usable:
            stats["vram_samples"] = float(stats.get("vram_samples", 0.0)) + 1.0
        if errors or not usable:
            stats["vram_sample_errors"] = (
                float(stats.get("vram_sample_errors", 0.0)) + 1.0
            )
            mask = int(float(stats.get("vram_probe_error_mask", 0.0) or 0.0))
            for reason in (errors or ["unexpected"]):
                mask |= _VRAM_ERROR_BITS.get(reason, _VRAM_ERROR_BITS["unexpected"])
            stats["vram_probe_error_mask"] = float(mask)
        done = int(requests_done)
        stats["vram_last_sample_request"] = float(done)

        def _opt(key):
            value = sample.get(key)
            return None if value is None else int(value)

        free = _opt("free_bytes")
        total = _opt("total_bytes")
        used = _opt("pool_used_bytes")
        reserved = _opt("pool_total_bytes")
        # rework-2: the ``*_last`` pool words are INDEPENDENT gauges, so a later
        # partial sample can leave them from two different instants. Remember
        # whether THIS sample answered both, and publish the cache only then.
        stats["vram_pool_pair_last"] = (
            1.0 if (used is not None and reserved is not None) else 0.0
        )

        if free is not None:
            if _known_bytes(stats.get("vram_free_first_bytes")) is None:
                stats["vram_free_first_bytes"] = float(free)
            stats["vram_free_last_bytes"] = float(free)
            low = _known_bytes(stats.get("vram_free_min_bytes"))
            if low is None or free < low:
                stats["vram_free_min_bytes"] = float(free)
                # MATCHED pair: the reservation at THIS instant, or the sentinel
                # (never a value borrowed from another sample).
                stats["vram_pool_total_at_free_min_bytes"] = (
                    float(reserved) if reserved is not None else -1.0
                )
        if total is not None:
            stats["vram_total_bytes"] = float(total)
        if used is not None:
            if _known_bytes(stats.get("vram_pool_used_first_bytes")) is None:
                stats["vram_pool_used_first_bytes"] = float(used)
            stats["vram_pool_used_last_bytes"] = float(used)
            high = _known_bytes(stats.get("vram_pool_used_max_bytes"))
            if high is None or used > high:
                stats["vram_pool_used_max_bytes"] = float(used)
        if reserved is not None:
            if _known_bytes(stats.get("vram_pool_total_first_bytes")) is None:
                stats["vram_pool_total_first_bytes"] = float(reserved)
            stats["vram_pool_total_last_bytes"] = float(reserved)
            high = _known_bytes(stats.get("vram_pool_total_max_bytes"))
            if high is None or reserved > high:
                stats["vram_pool_total_max_bytes"] = float(reserved)
        # POST-OWNER-STARTUP baseline: only the startup sample (no request yet).
        if done == 0:
            if free is not None:
                stats["vram_free_startup_bytes"] = float(free)
            if reserved is not None:
                stats["vram_pool_total_startup_bytes"] = float(reserved)
    except Exception:  # noqa: BLE001 - telemetry never breaks the owner
        return


def record_vram_sample(cp, stats: dict, requests_done: int) -> dict:
    """Probe + merge ONE sparse sample; returns the raw sample (never raises)."""
    try:
        sample = probe_device_vram(cp)
    except Exception:  # noqa: BLE001 - probe_device_vram already guards
        sample = {"free_bytes": None, "total_bytes": None,
                  "pool_used_bytes": None, "pool_total_bytes": None,
                  "errors": ["unexpected"], "ok": False}
    try:
        _merge_vram_sample(stats, sample, requests_done)
    except Exception:  # noqa: BLE001
        pass
    return sample


def vram_sample_due(requests_done: int, attempts: int,
                    every: int = OWNER_VRAM_SAMPLE_EVERY) -> bool:
    """Pure cadence rule: the FIRST served request, then every ``every``.

    ``attempts`` counts the previous REQUEST-TIME samples (the startup sample is
    not part of this cadence), so a persistently failing probe is retried at the
    same cadence instead of on every request: the number of attempts is bounded
    by ``requests_done / every + 1`` whatever the probe does.
    """
    done = int(requests_done)
    step = max(1, int(every))
    if done <= 0:
        return False
    if int(attempts) <= 0:
        return True
    return done % step == 0


def _event_delta_ms(cp, start, end) -> float | None:
    """Milliseconds between two RECORDED CUDA events; ``None`` if unreadable.

    Version-stable on purpose: CuPy 14's ``cupy.cuda.Event`` exposes only
    ``record``/``done``/``synchronize`` (no ``elapsed_time``), while older
    versions had ``elapsed_time``/``time_since``. The documented
    ``cudaEventElapsedTime`` (``runtime.eventElapsedTime`` on the events'
    handles) is therefore the primary path; the method forms are a fallback.

    Never raises: a device-time read must never affect serving. It also performs
    NO synchronization — the caller only reads these after the blocking D2H has
    already ordered the stream.
    """
    try:
        runtime = getattr(getattr(cp, "cuda", None), "runtime", None)
        fn = getattr(runtime, "eventElapsedTime", None)
        if callable(fn):
            return float(fn(start.ptr, end.ptr))
    except Exception:  # noqa: BLE001 - fall through to the object API
        pass
    for name in ("elapsed_time", "time_since"):
        fn = getattr(start, name, None)
        if callable(fn):
            try:
                return float(fn(end))
            except Exception:  # noqa: BLE001
                return None
    return None


def _stats_values(view, *, attempts: int = 2) -> dict | None:
    """Read every layout word into a dict; ``None`` when the segment is absent.

    The segment is written by the owner in one pass while the parent may read it
    live. A single read can therefore mix words from two flushes (review-0 L3).
    The read is repeated (``attempts`` times, 2 by default) and accepted only when
    two consecutive passes agree on ``requests_done`` AND ``vram_samples`` — a
    best-effort self-consistency check whose only consequence is cosmetic (a
    sighting line). The outcome is published as ``_read_consistent``; the extra
    cost is one vector read at the 2-3 sightings per run.
    """
    if view is None:
        return None
    last = None
    for _ in range(max(1, int(attempts))):
        values = {}
        try:
            for idx, (name, _kind) in enumerate(_OWNER_STATS_LAYOUT):
                values[name] = float(view[idx])
        except Exception:  # noqa: BLE001
            return None
        if last is not None and (
            values.get("requests_done") == last.get("requests_done")
            and values.get("vram_samples") == last.get("vram_samples")
        ):
            values["_read_consistent"] = True
            return values
        last = values
    last["_read_consistent"] = False
    return last


def _vram_error_reasons(mask: int) -> list[str]:
    """Decode the bounded probe-failure mask (unknown bits collapse to a token)."""
    bits = int(mask)
    reasons = [name for name, bit in _VRAM_ERROR_NAMES if bits & bit]
    if bits & ~0b11111:
        reasons.append("unexpected")
    return reasons


def _pool_last_pair_matched(values: dict, known: bool) -> bool:
    """True only when the LAST sample answered BOTH pool counters.

    The ``*_last`` pool words advance independently, so their difference is a
    matched cache only while the most recent sample carried both (rework-2).
    """
    if not known:
        return False
    try:
        return float(values.get("vram_pool_pair_last", 0.0) or 0.0) >= 0.5
    except (TypeError, ValueError):
        return False


def _vram_block(values: dict) -> dict:
    """The VRAM telemetry block, labelled as SAMPLED (never a global peak).

    ``available`` is False (and every byte count ``None``) when the owner never
    sampled, so an unwritten/zeroed segment can never be read as "0 bytes used".
    """
    samples = int(float(values.get("vram_samples", 0.0) or 0.0))
    errors = int(float(values.get("vram_sample_errors", 0.0) or 0.0))
    cadence = int(float(values.get("vram_cadence", 0.0) or 0.0))
    if cadence <= 0:
        cadence = int(OWNER_VRAM_SAMPLE_EVERY)
    known = samples > 0 or errors > 0
    #: A readable but NEVER WRITTEN segment is all zeros: without a single
    #: recorded attempt there is no measurement at all, so every byte count is
    #: ``None`` (a zeroed segment must not read as "0 bytes used").
    def _g(name):
        return _known_bytes(values.get(name)) if known else None

    free_first = _g("vram_free_first_bytes")
    free_last = _g("vram_free_last_bytes")
    free_min = _g("vram_free_min_bytes")
    free_startup = _g("vram_free_startup_bytes")
    total = _g("vram_total_bytes")
    used_first = _g("vram_pool_used_first_bytes")
    used_last = _g("vram_pool_used_last_bytes")
    used_max = _g("vram_pool_used_max_bytes")
    reserved_first = _g("vram_pool_total_first_bytes")
    reserved_last = _g("vram_pool_total_last_bytes")
    reserved_max = _g("vram_pool_total_max_bytes")
    reserved_startup = _g("vram_pool_total_startup_bytes")
    reserved_at_min = _g("vram_pool_total_at_free_min_bytes")
    cached_last = (
        int(reserved_last) - int(used_last)
        if (reserved_last is not None and used_last is not None
            and _pool_last_pair_matched(values, known)) else None
    )
    cached_last = max(0, cached_last) if cached_last is not None else None
    last_request = _g("vram_last_sample_request")
    _has_numbers = free_first is not None or used_first is not None
    return {
        "available": bool(known and _has_numbers),
        "reason": (
            None if (known and _has_numbers)
            else ("vram_no_usable_sample" if known else "vram_not_sampled")
        ),
        "source": "owner_shared_counters",
        "sampling": "sparse_gauge_sampled_not_peak",
        "cadence_requests": int(cadence),
        "samples": int(samples),
        "sample_errors": int(errors),
        "error_reasons": _vram_error_reasons(
            int(float(values.get("vram_probe_error_mask", 0.0) or 0.0))
        ),
        "last_sample_request": last_request,
        # driver view (memGetInfo) — other processes included, pool included
        "free_first_bytes": free_first,
        "free_last_bytes": free_last,
        "free_min_sampled_bytes": free_min,
        # POST-OWNER-STARTUP baseline (context + pool already created, no request)
        "free_startup_bytes": free_startup,
        "total_bytes": total,
        # THIS owner's default CuPy pool
        "pool_used_first_bytes": used_first,
        "pool_used_last_bytes": used_last,
        "pool_used_max_sampled_bytes": used_max,
        "pool_total_first_bytes": reserved_first,
        "pool_total_last_bytes": reserved_last,
        "pool_total_max_sampled_bytes": reserved_max,
        "pool_total_startup_bytes": reserved_startup,
        "pool_total_at_free_min_bytes": reserved_at_min,
        "pool_cached_last_bytes": cached_last,
        #: rework-2: are the ``*_last`` pool words from the SAME sample? The cache
        #: difference is published only when they are.
        "last_pool_pair": (
            ("same_sample" if _pool_last_pair_matched(values, known)
             else "mixed_or_incomplete") if known else None
        ),
        #: which baseline the non-pool arithmetic can use (never invented)
        "baseline_source": (
            "owner_startup"
            if (free_startup is not None and reserved_startup is not None)
            else ("startup_incomplete" if known else None)
        ),
        #: best-effort self-consistency of a LIVE read (cosmetic only):
        #: ``consistent`` / ``possibly_torn`` when the read went through
        #: :func:`_stats_values`, ``None`` for a plain dict (unknown, not claimed)
        "read_consistency": (
            "consistent" if values.get("_read_consistent") is True
            else ("possibly_torn" if values.get("_read_consistent") is False
                  else None)
        ),
        "labels": {
            "free_min_sampled_bytes": "LOWEST free seen at a SAMPLE: not a "
                                     "guaranteed global minimum",
            "pool_used_max_sampled_bytes": "HIGHEST default-pool used at a "
                                           "SAMPLE: not a global peak",
            "pool_total_max_sampled_bytes": "HIGHEST default-pool reserved at "
                                            "a SAMPLE: not a global peak",
            "free_startup_bytes": "free VRAM at the owner's OWN STARTUP "
                                  "sample: its CUDA context and pool already "
                                  "existed, no request served",
            "pool_total_startup_bytes": "default-pool reserved at that same "
                                        "startup sample (baseline of the "
                                        "non-pool arithmetic)",
            "pool_total_at_free_min_bytes": "pool reserved at the SAME sample "
                                            "that produced free_min: a "
                                            "matched pair, not two unmatched "
                                            "extrema",
            "free_last_bytes": "LAST free value read, from the last sample that "
                               "answered the driver probe (not necessarily "
                               "the same sample as the pool last values)",
            "pool_used_last_bytes": "LAST value read by THIS probe only: may "
                                    "come from a different sample than the "
                                    "other last gauges (see last_pool_pair)",
            "pool_total_last_bytes": "LAST value read by THIS probe only: may "
                                     "come from a different sample than the "
                                     "other last gauges (see last_pool_pair)",
            "pool_cached_last_bytes": "pool_total_last - pool_used_last, "
                                      "published ONLY when both were read in "
                                      "the SAME sample (else None); blocks "
                                      "CuPy holds and has NOT returned to the "
                                      "driver (already counted as used by "
                                      "memGetInfo: never add the two)",
            "sampling": "samples are taken at the highest-live instant of a "
                        "served request and only READ allocator/driver "
                        "counters: no stream synchronization was added",
        },
    }


# ---------------------------------------------------------------- pool shapes
def _shape_words(max_area_px=0) -> dict:
    """A fresh owner-local shape accumulator (fixed size, no request data).

    ``max_area_px`` fixes THIS run's exact area-class cut points; they are
    stored both in the accumulator (written to the segment) and as ``_bounds``
    for the merge path.
    """
    bounds = shape_area_boundaries(max_area_px)
    words = {
        name: (-1.0 if name in _SHAPE_UNKNOWN_WORDS else 0.0)
        for name in _OWNER_SHAPE_HEADER
    }
    for i, bound in enumerate(bounds):
        words[f"shape_bound_px_{i}"] = float(bound)
    words["_bounds"] = bounds
    words["_events"] = []
    words["_bins"] = [
        {"requests": 0, "growth_requests": 0, "growth_bytes": 0,
         "max_delta_bytes": 0}
        for _ in range(SHAPE_AREA_BINS)
    ]
    #: OWNER-LOCAL cache of the default CuPy pool object. It is deliberately
    #: NEVER serialized: both writers copy the fixed layout only, and the reader
    #: reads the shared segment. Do not add this dict to a pickle/json payload.
    words["_pool"] = None
    return words


def _area_bin_index(area, bounds) -> int:
    """Map a request area (pixels) to its bounded area-class index."""
    try:
        a = int(area)
    except (TypeError, ValueError):
        return SHAPE_AREA_BINS - 1
    for idx, bound in enumerate(bounds):
        if a < int(bound):
            return idx
    return SHAPE_AREA_BINS - 1


def _shape_bin_label(idx: int, bounds) -> str:
    """Human label for an area class, using THIS run's exact pixel bounds."""
    i = max(0, min(int(idx), SHAPE_AREA_BINS - 1))
    if i <= 0:
        return f"a<{int(bounds[0])}"
    if i >= len(bounds):
        return f"a>={int(bounds[-1])}"
    return f"{int(bounds[i - 1])}<=a<{int(bounds[i])}"


def _merge_shape_probe(stats: dict, *, reserved=None, requests_done=0, sh=0,
                       sw=0, a=0, uploaded=False, error=None) -> None:
    """Fold ONE per-request pool reading into the bounded accumulator.

    Pure: no device call, never raises. ``reserved`` is the default pool's
    ``total_bytes()`` at the END of the served request; ``error`` is a bounded
    probe reason. A positive delta against the PREVIOUS successful reading is
    attributed to this request's interval, and is a correlation, not proof of
    which allocation caused it (module docstring).

    Sub-threshold growth is still folded into its area class (so the class
    totals are honest); only growth at/above ``SHAPE_GROWTH_MIN_BYTES`` occupies
    a top-K event slot. Storage stays constant whatever the request count.
    """
    try:
        stats["shape_probe_attempts"] = (
            float(stats.get("shape_probe_attempts", 0.0)) + 1.0
        )
        # The served request itself is counted in its shape class whatever the
        # probe outcome, so the class table is a real request histogram even
        # across a probe gap.
        bounds = stats.get("_bounds")
        if not isinstance(bounds, tuple) or len(bounds) != SHAPE_AREA_BOUNDARY_COUNT:
            bounds = shape_area_boundaries(0)
            stats["_bounds"] = bounds
        bin_idx = _area_bin_index(a, bounds)
        bins = stats.get("_bins")
        if not isinstance(bins, list) or len(bins) != SHAPE_AREA_BINS:
            bins = _shape_words()["_bins"]
            stats["_bins"] = bins
        row = bins[bin_idx]
        row["requests"] = int(row.get("requests", 0)) + 1

        if error is not None:
            stats["shape_probe_errors"] = (
                float(stats.get("shape_probe_errors", 0.0)) + 1.0
            )
            mask = int(float(stats.get("shape_probe_error_mask", 0.0) or 0.0))
            mask |= _SHAPE_ERROR_BITS.get(
                error, _SHAPE_ERROR_BITS["unexpected"])
            stats["shape_probe_error_mask"] = float(mask)
            # FAIL CLOSED (rework-1): a failed read breaks the comparison chain.
            # Without this, the NEXT success would compute a delta spanning the
            # whole gap and attribute it to a request that did not cause it.
            stats["shape_last_reserved_bytes"] = -1.0
            stats["shape_probe_gaps"] = (
                float(stats.get("shape_probe_gaps", 0.0)) + 1.0
            )
            return
        stats["shape_probe_reads"] = (
            float(stats.get("shape_probe_reads", 0.0)) + 1.0
        )
        previous = _known_bytes(stats.get("shape_last_reserved_bytes"))
        now = int(reserved)
        stats["shape_last_reserved_bytes"] = float(now)
        stats["shape_last_request"] = float(int(requests_done))
        if _known_bytes(stats.get("shape_baseline_reserved_bytes")) is None:
            stats["shape_baseline_reserved_bytes"] = float(now)

        if previous is not None:
            delta = now - previous
            if delta > 0:
                stats["shape_growth_total_bytes"] = (
                    float(stats.get("shape_growth_total_bytes", 0.0)) + delta
                )
                peak = _known_bytes(stats.get("shape_peak_growth_delta_bytes"))
                if peak is None or delta > peak:
                    stats["shape_peak_growth_delta_bytes"] = float(delta)
                row["growth_requests"] = int(row.get("growth_requests", 0)) + 1
                row["growth_bytes"] = int(row.get("growth_bytes", 0)) + delta
                row["max_delta_bytes"] = max(
                    int(row.get("max_delta_bytes", 0)), delta)
                if delta >= SHAPE_GROWTH_MIN_BYTES:
                    stats["shape_growth_events"] = (
                        float(stats.get("shape_growth_events", 0.0)) + 1.0
                    )
                    _insert_shape_event(
                        stats,
                        {
                            "request": int(requests_done),
                            "sh": int(sh),
                            "sw": int(sw),
                            "a": int(a),
                            "uploaded": 1.0 if uploaded else 0.0,
                            "reserved_before_bytes": int(previous),
                            "reserved_after_bytes": int(now),
                            "delta_bytes": int(delta),
                            "area_bin": int(bin_idx),
                        },
                    )
    except Exception:  # noqa: BLE001 - diagnostics never break the owner
        return


def _insert_shape_event(stats: dict, event: dict) -> None:
    """Keep the top ``OWNER_SHAPE_EVENTS`` deltas; everything else is COUNTED."""
    events = stats.get("_events")
    if not isinstance(events, list):
        events = []
        stats["_events"] = events
    if len(events) < OWNER_SHAPE_EVENTS:
        events.append(event)
        events.sort(key=lambda e: e.get("delta_bytes", 0), reverse=True)
        return
    if int(event.get("delta_bytes", 0)) > int(
            events[-1].get("delta_bytes", 0)):
        events[-1] = event
        events.sort(key=lambda e: e.get("delta_bytes", 0), reverse=True)
    stats["shape_growth_dropped"] = (
        float(stats.get("shape_growth_dropped", 0.0)) + 1.0
    )


def record_shape_probe(cp, stats: dict, *, requests_done, sh, sw, a,
                       uploaded) -> dict:
    """ONE cheap ``pool.total_bytes()`` read, then fold it in (never raises).

    This is the ONLY extra per-request cost: a Python attribute read of the
    default pool's ``_total_bytes`` bookkeeping. It performs NO ``memGetInfo``
    (P6 keeps that cadence), NO allocation, NO eviction, NO stream
    synchronization and keeps NO reference to the request's arrays.
    """
    try:
        pool = stats.get("_pool")
        if pool is None:
            try:
                pool = cp.get_default_memory_pool()
            except Exception:  # noqa: BLE001 - backend without a default pool
                _merge_shape_probe(stats, requests_done=requests_done, sh=sh,
                                   sw=sw, a=a, uploaded=uploaded,
                                   error="pool_unavailable")
                return {"reserved_bytes": None, "error": "pool_unavailable"}
            if pool is None:
                _merge_shape_probe(stats, requests_done=requests_done, sh=sh,
                                   sw=sw, a=a, uploaded=uploaded,
                                   error="pool_unavailable")
                return {"reserved_bytes": None, "error": "pool_unavailable"}
            stats["_pool"] = pool
        try:
            reserved = pool.total_bytes()
        except Exception:  # noqa: BLE001
            _merge_shape_probe(stats, requests_done=requests_done, sh=sh,
                               sw=sw, a=a, uploaded=uploaded,
                               error="pool_total")
            return {"reserved_bytes": None, "error": "pool_total"}
        if reserved is None:
            _merge_shape_probe(stats, requests_done=requests_done, sh=sh,
                               sw=sw, a=a, uploaded=uploaded,
                               error="pool_total")
            return {"reserved_bytes": None, "error": "pool_total"}
        _merge_shape_probe(stats, reserved=int(reserved),
                           requests_done=requests_done, sh=sh, sw=sw, a=a,
                           uploaded=uploaded)
        return {"reserved_bytes": int(reserved), "error": None}
    except Exception:  # noqa: BLE001 - a telemetry bug must never serve
        # Route the FOURTH failure path through the SAME merge (rework-2 M1):
        # one call counts the attempt/error/mask, breaks the comparison chain
        # (``last_reserved = -1`` + ``probe_gaps``), and counts the served
        # request in its area class exactly once -- so the next success can
        # never attribute cross-gap growth to it. ``_merge_shape_probe`` never
        # raises, so this guard still cannot break the owner.
        _merge_shape_probe(stats, requests_done=requests_done, sh=sh, sw=sw,
                           a=a, uploaded=uploaded, error="unexpected")
        return {"reserved_bytes": None, "error": "unexpected"}


def _write_shape_stats(view, stats: dict) -> None:
    """Copy the fixed shape accumulator into the shared view (never raises).

    Empty event slots are written as ``request = -1`` (a clear sentinel), and
    unknown gauges as ``-1.0``; a zeroed segment therefore cannot be mistaken
    for a real measurement (see :func:`read_owner_shape`).
    """
    try:
        idx = 0
        for name in _OWNER_SHAPE_HEADER:
            value = stats.get(name)
            view[idx] = -1.0 if value is None else float(value)
            idx += 1
        events = stats.get("_events") or ()
        for rank in range(OWNER_SHAPE_EVENTS):
            event = events[rank] if rank < len(events) else None
            for field_name in _SHAPE_EVENT_FIELDS:
                if event is None:
                    view[idx] = -1.0 if field_name == "request" else 0.0
                else:
                    value = event.get(field_name)
                    view[idx] = -1.0 if value is None else float(value)
                idx += 1
        bins = stats.get("_bins") or ()
        for rank in range(SHAPE_AREA_BINS):
            row = bins[rank] if rank < len(bins) else None
            for field_name in _SHAPE_BIN_FIELDS:
                value = None if row is None else row.get(field_name)
                view[idx] = 0.0 if value is None else float(value)
                idx += 1
    except Exception:  # noqa: BLE001 - diagnostics never break the owner
        return


def _shape_error_reasons(mask: int) -> list[str]:
    """Decode the bounded shape probe-failure mask."""
    bits = int(mask)
    reasons = [name for name, bit in _SHAPE_ERROR_NAMES if bits & bit]
    if bits & ~0b111:
        reasons.append("unexpected")
    return reasons


_OWNER_SHAPE_HEADER_INDEX = {
    name: idx for idx, name in enumerate(_OWNER_SHAPE_HEADER)
}


def read_owner_shape(view) -> dict:
    """Read the fixed shape segment into a bounded, JSON-safe diagnostics dict.

    ``available`` is False when the segment is absent or no request was ever
    probed, and every number is ``None``/empty then (a zeroed segment must not
    read as "measured nothing"). The event list has at most
    ``OWNER_SHAPE_EVENTS`` rows and the area table exactly ``SHAPE_AREA_BINS``
    rows, whatever the run length.
    """
    schema = "zegrid-owner-pool-shape-p7"
    label = "correlated_request_not_proven_allocation"
    caveat = (
        "the pool reservation grew in the interval CLOSED by this served "
        "request; this is a CORRELATION with the request (sh, sw, a, upload), "
        "not proof that its own allocation caused the reservation. CuPy may "
        "split/merge blocks and on WDDM the driver can move accounting between "
        "two reads."
    )
    unavailable = {
        "available": False,
        "reason": "owner_shape_unavailable",
        "schema": schema,
        "label": label,
        "caveat": caveat,
        "source": "owner_shared_counters",
        "cadence": "every_served_request",
        "probes": ["default_pool_total_bytes"],
        "memgetinfo_used": False,
        "synchronizations_added": 0,
        "event_capacity": int(OWNER_SHAPE_EVENTS),
        "threshold_bytes": int(SHAPE_GROWTH_MIN_BYTES),
        "events": [],
        "area_bins": [],
        "area_boundaries_px": None,
        "area_boundary_source": None,
        "area_bounds_status": "unavailable",
    }
    if view is None:
        return unavailable
    try:
        values = [float(view[i]) for i in range(OWNER_SHAPE_WORDS)]
    except Exception:  # noqa: BLE001
        return unavailable
    try:
        attempts = int(values[0])
    except Exception:  # noqa: BLE001
        return unavailable
    if attempts <= 0:
        out = dict(unavailable)
        out["reason"] = "shape_not_probed"
        return out

    def _g(name):
        return _known_bytes(values[_OWNER_SHAPE_HEADER_INDEX[name]])

    #: THIS run's exact pixel cut points (written by the owner at startup).
    #: If any word is absent, non-positive or not strictly increasing, report
    #: UNKNOWN instead of synthesizing a degenerate bound set that would label
    #: every request as the top class (rework-2 L1). Every counter is preserved.
    bounds: list[int] | None = []
    for i in range(SHAPE_AREA_BOUNDARY_COUNT):
        value = _g(f"shape_bound_px_{i}")
        if value is None or int(value) <= 0:
            bounds = None
            break
        bounds.append(int(value))
    if bounds is not None:
        for j in range(1, len(bounds)):
            if bounds[j] <= bounds[j - 1]:
                bounds = None
                break

    def _class_of(bin_idx) -> str:
        return (_shape_bin_label(bin_idx, bounds)
                if bounds is not None else "unknown")

    events: list[dict] = []
    base = len(_OWNER_SHAPE_HEADER)
    for rank in range(OWNER_SHAPE_EVENTS):
        off = base + rank * len(_SHAPE_EVENT_FIELDS)
        if int(values[off]) < 0:
            continue
        bin_idx = int(values[off + _SHAPE_EVENT_FIELDS.index("area_bin")])
        events.append({
            "rank": rank,
            "request": int(values[off + 0]),
            "sh": int(values[off + 1]),
            "sw": int(values[off + 2]),
            "a": int(values[off + 3]),
            "uploaded": bool(int(values[off + 4]) >= 1),
            "reserved_before_bytes": int(
                values[off + 5]) if values[off + 5] >= 0 else None,
            "reserved_after_bytes": int(
                values[off + 6]) if values[off + 6] >= 0 else None,
            "delta_bytes": int(values[off + 7]) if values[off + 7] >= 0 else None,
            "area_bin": bin_idx,
            "area_class": _class_of(bin_idx),
        })
    bins: list[dict] = []
    bin_base = base + _OWNER_SHAPE_EVENT_WORDS
    for idx in range(SHAPE_AREA_BINS):
        off = bin_base + idx * len(_SHAPE_BIN_FIELDS)
        bins.append({
            "bin": idx,
            "area_class": _class_of(idx),
            "area_min_px": (
                None if bounds is None
                else (0 if idx == 0 else int(bounds[idx - 1]))),
            "area_max_px": (
                None if bounds is None
                else (None if idx >= len(bounds) else int(bounds[idx]))),
            "requests": int(values[off + 0]),
            "growth_requests": int(values[off + 1]),
            "growth_bytes": int(values[off + 2]),
            "max_delta_bytes": int(values[off + 3]),
        })
    return {
        "available": True,
        "reason": None,
        "schema": schema,
        "label": label,
        "caveat": caveat,
        "source": "owner_shared_counters",
        "cadence": "every_served_request",
        "probes": ["default_pool_total_bytes"],
        "memgetinfo_used": False,
        "synchronizations_added": 0,
        "event_capacity": int(OWNER_SHAPE_EVENTS),
        "threshold_bytes": int(SHAPE_GROWTH_MIN_BYTES),
        "segment_bytes": int(OWNER_SHAPE_BYTES),
        "probe_attempts": attempts,
        "probe_reads": int(values[1]),
        "probe_errors": int(values[2]),
        "probe_gaps": int(values[
            _OWNER_SHAPE_HEADER_INDEX["shape_probe_gaps"]]),
        "error_reasons": _shape_error_reasons(int(values[3])),
        "last_request": _g("shape_last_request"),
        "last_reserved_bytes": _g("shape_last_reserved_bytes"),
        "baseline_reserved_bytes": _g("shape_baseline_reserved_bytes"),
        "growth_events": int(values[
            _OWNER_SHAPE_HEADER_INDEX["shape_growth_events"]]),
        "growth_events_stored": len(events),
        "growth_events_dropped": int(values[
            _OWNER_SHAPE_HEADER_INDEX["shape_growth_dropped"]]),
        "growth_total_bytes": int(values[
            _OWNER_SHAPE_HEADER_INDEX["shape_growth_total_bytes"]]),
        "peak_growth_delta_bytes": _g("shape_peak_growth_delta_bytes"),
        #: top-K, delta-descending: the FIRST row is the current biggest event.
        "events": events,
        "area_bins": bins,
        #: THIS run's exact area-class cut points (fractions of max_area_px).
        "area_boundaries_px": (
            [int(b) for b in bounds] if bounds is not None else None),
        "area_boundary_source": (
            "fractions_of_payload_max_area_px"
            if bounds is not None else None),
        "area_bounds_status": "ok" if bounds is not None else "unavailable",
        "labels": {
            "events": "at most OWNER_SHAPE_EVENTS fixed rows, delta desc: "
                      "correlated requests, never proven causes",
            "area_bins": "fixed area-class totals of positive pool reservation "
                         "deltas; COUNTED, not a per-request history",
            "growth_events": "at/above the threshold; stored vs dropped is "
                             "explicit because the table is bounded",
            "cadence": "one cheap allocator counter read per served request; "
                       "non-pool memGetInfo keeps P6's sparse cadence",
        },
        "notes": [
            "PASSIVE: no allocation lifetime change, no gc/free_all_blocks, no "
            "eviction, no admission or route change",
            "no CUDA synchronization is added: the read is finished after the "
            "existing blocking D2H",
        ],
    }


def read_owner_stats(view) -> dict:
    """Read the shared counters into a labelled, JSON-safe diagnostics dict.

    ``available`` is False (with no counter keys at all) whenever the segment is
    absent or unreadable, so a missing timer can never be mistaken for a real
    zero; ``device_time_available`` separates "events unavailable" from "0 ms".
    """
    unavailable = {
        "available": False,
        "reason": "owner_stats_unavailable",
        "clock_host": "host_perf_counter",
        "clock_device": "cuda_event",
        "units": {"kernel_ms": "ms", "d2h_dev_ms": "ms", "others": "s"},
    }
    if view is None:
        return unavailable
    values = _stats_values(view)
    if values is None:
        return unavailable
    timed = int(values.get("timed_requests", 0.0))
    done = int(values.get("requests_done", 0.0))
    attached = bool(float(values.get("attached", 0.0)) >= 0.5)
    dev_errors = int(values.get("device_time_errors", 0.0))
    if not attached and done == 0:
        state = "not_attached"
    elif done == 0:
        state = "attached_no_requests"
    else:
        state = "served"
    out = {
        "available": True,
        "source": "owner_shared_counters",
        "clock_host": "host_perf_counter",
        "clock_device": "cuda_event",
        "units": {"kernel_ms": "ms", "d2h_dev_ms": "ms", "others": "s"},
        # semantics: what each number actually measures (see module docstring)
        "semantics": {
            "h2d_src_s": "host wall around cp.asarray(source); includes enqueue",
            "h2d_coords_s": "host wall around cp.asarray(coords); includes enqueue",
            "kernel_ms": "CUDA event delta (cudaEventElapsedTime) bracketing ONLY "
                         "the map_coordinates call",
            "d2h_sync_s": "host wall around cp.asnumpy(...) ONLY (the mark is taken "
                          "immediately before it); it blocks, so it may still include "
                          "any remaining kernel drain, which is why kernel_ms comes "
                          "from CUDA events and not from this duration",
            "d2h_dev_ms": "CUDA event delta from kernel end to after the copy returns "
                          "(approximate device time of the copy, includes host lag)",
            "req_host_s": "host wall for the whole owner-side request handling",
            "attach_s": "owner startup: shared-segment attach (may be a true 0.0)",
            "attached": "explicit sentinel: the owner mapped its segments",
            "device_time_errors": "event reads that raised; those requests keep "
                                  "their host timings but contribute no device time",
            "coords_uploads": "requests whose coords were uploaded to the device "
                              "(one per leased pair since P5)",
            "coords_reused": "requests that reused the coords retained for their "
                             "lease slot; their h2d_coords_s is ~0 by design",
            "coords_cache_slots": "LIVE lease-cache entries held by the owner at "
                                 "the last served request (gauge, not a sum)",
            "coords_cache_bytes": "LIVE device bytes held by the lease cache at "
                                 "the last served request (gauge, not a sum)",
        },
        "requests_done": done,
        "requests_failed": int(values.get("requests_failed", 0.0)),
        #: SUCCESSFUL device-event reads (never "served requests")
        "timed_requests": timed,
        #: explicit attach sentinel + a one-word state for a reader
        "owner_attached": attached,
        "state": state,
        #: failed event reads: device time unavailable for these, host sums KEPT
        "device_time_errors": dev_errors,
        "device_time_error": ("event_read_failed" if dev_errors > 0 else None),
        "h2d_src_s": {"sum": values.get("h2d_src_sum_s"),
                      "max": values.get("h2d_src_max_s")},
        "h2d_coords_s": {"sum": values.get("h2d_coords_sum_s"),
                         "max": values.get("h2d_coords_max_s")},
        "kernel_ms": {"sum": values.get("kernel_ms_sum"),
                      "max": values.get("kernel_ms_max")},
        "d2h_sync_s": {"sum": values.get("d2h_sync_sum_s"),
                       "max": values.get("d2h_sync_max_s")},
        "d2h_dev_ms": {"sum": values.get("d2h_dev_ms_sum"),
                       "max": values.get("d2h_dev_ms_max")},
        "req_host_s": {"sum": values.get("req_host_sum_s"),
                       "max": values.get("req_host_max_s")},
        "attach_s": values.get("attach_s"),
        "device_time_available": bool(timed > 0),
        "coords_uploads": int(values.get("coords_uploads", 0.0)),
        "coords_reused": int(values.get("coords_reused", 0.0)),
        "coords_cache_slots": int(values.get("coords_cache_slots", 0.0)),
        "coords_cache_bytes": int(values.get("coords_cache_bytes", 0.0)),
        #: P6: SPARSE VRAM gauges (sampled low/high water, never global peaks).
        #: ``available=False`` (and every byte count None) when never sampled.
        "vram": _vram_block(values),
        #: P8: owner-side pool-retention reclaim (bounded fail-closed policy).
        "pool_reclaim": _reclaim_block(values),
    }
    return out


def _reclaim_block(values: dict) -> dict:
    """P8 guard counters as a bounded, JSON-safe block (never fabricated).

    The guard's contract is the ENVELOPE: ``reserved (used + cached) + one
    request <= admitted bound``. The block therefore publishes the bound (with
    its source), the one-request transient, the reserved total before/after the
    last trim and the resulting ratios, so a manifest alone answers "was the
    owner ever over the model it was admitted with".

    A ZEROED segment (the owner never attached/wrote) publishes ``state=None``
    and ``reason='reclaim_not_observed'`` with every byte gauge ``None``: an
    unwritten 0 is never presented as a measurement, and an ABSENT guard is
    never disguised as a healthy run.
    """
    code = int(float(values.get("reclaim_fail_code", 0.0) or 0.0))
    state_code = int(float(values.get("reclaim_state", 0.0) or 0.0))
    closed = bool(float(values.get("reclaim_fail_closed", 0.0)) >= 0.5)
    attempts = int(values.get("reclaim_attempts", 0.0))
    bound = _known_bytes(values.get("reclaim_bound_bytes"))
    observed = bool(attempts > 0 or (bound or 0) > 0 or state_code > 0)
    bound_source = _RECLAIM_BOUND_SOURCE_NAMES.get(
        int(float(values.get("reclaim_bound_source", 0.0) or 0.0)))
    reserved_before = _known_bytes(values.get("reclaim_reserved_before"))
    reserved_after = _known_bytes(values.get("reclaim_reserved_after"))
    peak_request = _known_bytes(values.get("reclaim_peak_request_bytes"))

    def _ratio(value, extra=0):
        if value is None or not bound:
            return None
        return round((float(value) + float(extra)) / float(bound), 3)

    return {
        "available": True,
        "reason": None if observed else "reclaim_not_observed",
        "schema": "zegrid-owner-pool-reclaim-p8",
        "basis": "own_default_pool_counters_at_inter_request_boundary",
        "guard": "reserved_total_plus_one_request_vs_admitted_bound",
        "state": _RECLAIM_STATE_NAMES.get(state_code) if observed else None,
        "fail_closed": closed,
        "fail_reason": _RECLAIM_FAIL_NAMES.get(code),
        "bound_bytes": bound if observed else None,
        "bound_source": bound_source if observed else None,
        "one_request_bytes": (
            peak_request if observed else None),
        "attempts": attempts,
        "releases": int(values.get("reclaim_releases", 0.0)),
        "ineffective": int(values.get("reclaim_ineffective", 0.0)),
        "probe_errors": int(values.get("reclaim_probe_errors", 0.0)),
        "refused_requests": int(values.get("reclaim_refused_requests", 0.0)),
        "reserved_before_bytes": (
            reserved_before if observed else None),
        "reserved_after_bytes": (
            reserved_after if observed else None),
        "reserved_vs_bound_ratio": _ratio(reserved_after),
        "reserved_plus_next_vs_bound_ratio": _ratio(
            reserved_after, peak_request or 0),
        "cached_before_bytes": (
            _known_bytes(values.get("reclaim_bytes_before"))
            if observed else None),
        "cached_after_bytes": (
            _known_bytes(values.get("reclaim_bytes_after"))
            if observed else None),
        "pool_used_after_bytes": (
            _known_bytes(values.get("reclaim_used_after"))
            if observed else None),
        "released_total_bytes": int(
            values.get("reclaim_released_total_bytes", 0.0)),
        "peak_cached_bytes": (
            _known_bytes(values.get("reclaim_peak_cached_bytes"))
            if observed else None),
        "cached_high_water_bytes": (
            _known_bytes(values.get("reclaim_high_water_bytes"))
            if observed else None),
        "last_request": (
            _known_bytes(values.get("reclaim_last_request"))
            if observed else None),
        "seconds": {
            "sum": values.get("reclaim_sum_s"),
            "max": values.get("reclaim_max_s"),
        },
        "semantics": {
            "guard": "the pool's TOTAL reservation (used + cached, NOT the "
                     "cache alone) plus ONE upcoming request must fit the "
                     "admitted device bound before the next allocation",
            "bound_bytes": "the EXACT device_bound_bytes the handle was "
                           "admitted with",
            "bound_source": "admitted = taken from the handle payload; "
                            "recomputed = same formula rebuilt by the owner "
                            "because the payload carried no bound",
            "one_request_bytes": "slot_bytes: f64 source + coords + f64 output "
                                 "of one request",
            "reserved_vs_bound_ratio": "reserved_after / bound (shown even "
                                       "when over 1)",
            "attempts": "free_all_blocks() calls actually made",
            "releases": "attempts that returned cached bytes",
            "pool_used_after_bytes": "the pool's LIVE bytes after the trim: it "
                                    "must still contain the P5 lease "
                                    "(lease preserved)",
            "state": "active / inert_no_caching_pool / failed_closed; an "
                     "absent guard is never reported as healthy",
            "fail_closed": "the guard proved the envelope cannot be kept; "
                           "later requests are refused with a bounded code and "
                           "take the CPU fallback",
        },
        "notes": [
            "only UNUSED pool blocks are released: a live array (the leased "
            "coords) is never freed by free_all_blocks",
            "free_all_blocks is a cudaFree-class call and MAY synchronize; its "
            "measured wall cost is published in seconds",
            "the routine trim is amortised (>= RECLAIM_MIN_REQUESTS_BETWEEN "
            "served requests); the envelope check is urgent and bypasses it",
            "no memGetInfo is used: on WDDM the driver free figure is not a "
            "usable gate (P6 measured it collapsing to 0)",
            "the admitted bound is never enlarged by max(high_water, bound)",
            "a burst can still exceed the model INSIDE the just-completed "
            "request; CUDA OOM during an allocation or under external pressure "
            "is still possible and takes the existing CPU fallback",
        ],
    }


def summarize_vram_pressure(vram, *, vram_free_at_admission=None,
                            device_bound_bytes=None,
                            headroom_bytes=VRAM_HEADROOM_BYTES) -> dict:
    """Compare the ADMITTED bound + required headroom with SPARSE observations.

    Two quantities are deliberately kept SEPARATE (review-0 F1):

    * ``free_drop_since_admission_sampled_bytes`` starts BEFORE this owner
      existed (the M1 probe), so it INCLUDES the owner's own CUDA context —
      hundreds of MiB on Windows. It answers "how much free VRAM did the run
      consume in total", never "what did someone else take".
    * ``non_pool_device_growth_sampled_bytes`` is measured from the owner's OWN
      STARTUP sample (``free_startup``/``pool_total_startup``: context and pool
      already created, no request served), and pairs the free drop with the pool
      reservation growth observed AT THE SAME INSTANT as ``free_min``. The
      owner's startup context is therefore NOT counted as growth; what remains is
      device memory that appeared after startup and that its pool does not
      account for (owner workspace outside the pool, OR another process). It is
      approximate and can be slightly negative. There is NO last-sample
      fallback: the ``*_last`` words are independent gauges and may come from
      different samples, so a pair derived from them would be a fabrication
      (rework-2) — when the free-min instant has no pool number the figure is
      ``None``.

    Pure arithmetic on sampled gauges: every derived number is labelled sampled
    and may be ``None`` when an input is unavailable (never a fabricated 0). It
    adds NO policy, NO eviction and NO decision; the ``signals`` are bounded
    hints, each with a label in ``signal_labels``.
    """
    vram = vram if isinstance(vram, dict) else {}
    available = bool(vram.get("available"))
    free_startup = vram.get("free_startup_bytes")
    reserved_startup = vram.get("pool_total_startup_bytes")
    free_first = vram.get("free_first_bytes")
    free_min = vram.get("free_min_sampled_bytes")
    free_last = vram.get("free_last_bytes")
    used_first = vram.get("pool_used_first_bytes")
    used_last = vram.get("pool_used_last_bytes")
    used_max = vram.get("pool_used_max_sampled_bytes")
    reserved_first = vram.get("pool_total_first_bytes")
    reserved_last = vram.get("pool_total_last_bytes")
    reserved_max = vram.get("pool_total_max_sampled_bytes")
    reserved_at_min = vram.get("pool_total_at_free_min_bytes")
    cached_last = vram.get("pool_cached_last_bytes")
    headroom = int(headroom_bytes)
    bound = int(device_bound_bytes) if device_bound_bytes is not None else None
    admit_free = (
        int(vram_free_at_admission)
        if vram_free_at_admission is not None else None
    )

    # ---- baseline: the owner's OWN STARTUP sample (matched pair) ----
    baseline_ready = free_startup is not None and reserved_startup is not None
    post_startup_drop = (
        free_startup - free_min
        if (baseline_ready and free_min is not None) else None
    )
    pool_growth_at_min = (
        reserved_at_min - reserved_startup
        if (baseline_ready and reserved_at_min is not None) else None
    )
    non_pool_growth = (
        post_startup_drop - pool_growth_at_min
        if (post_startup_drop is not None and pool_growth_at_min is not None)
        else None
    )
    # rework-2: NO last-sample fallback. ``free_last`` and ``pool_total_last``
    # are independent gauges and may come from different samples, so a "last
    # pair" derived from them would be a fabrication. The only matched pair is
    # the free-min instant above (``pool_total_at_free_min_bytes``), which is
    # cleared to the sentinel whenever that sample lacked a pool number.
    # admission -> sampled low water: a DIFFERENT quantity (includes the owner's
    # own context, which did not exist when it was measured)
    free_drop_since_admission = (
        admit_free - free_min
        if (admit_free is not None and free_min is not None) else None
    )

    def _ratio(num, den):
        if num is None or not den:
            return None
        return round(float(num) / float(den), 3)

    signals: list[str] = []
    if available:
        if bound is not None and reserved_max is not None and reserved_max > bound:
            signals.append("pool_reserved_above_admitted_bound")
        if free_min is not None and free_min < headroom:
            signals.append("sampled_free_below_required_headroom")
        if (used_first is not None and used_last is not None
                and used_first > 0 and used_last > used_first * 1.2):
            signals.append("owner_live_bytes_increasing")
        # NEUTRAL observation, not a pathology: this workload keeps one large
        # transient coords array per lease, so reserved >> used is normal.
        if (reserved_max is not None and used_max is not None
                and reserved_max >= VRAM_POOL_CACHE_HINT_MIN_BYTES
                and reserved_max > 2 * max(0, used_max)):
            signals.append("pool_cache_dominant_sampled")
        # Observed post-startup growth OUTSIDE the pool (matched pair only).
        # Scale-free rule: above an absolute floor AND a share of the observed
        # post-startup drop, so a large pool cannot deaden it and a small drop
        # cannot trigger it. No number, no hint.
        if non_pool_growth is not None and (
            non_pool_growth > VRAM_NON_POOL_SIGNAL_MIN_BYTES
            and (
                post_startup_drop is None or post_startup_drop <= 0
                or non_pool_growth
                > VRAM_NON_POOL_SIGNAL_SHARE * post_startup_drop
            )
        ):
            signals.append("non_pool_device_growth_sampled")

    return {
        "available": available,
        "reason": vram.get("reason"),
        "basis": "sparse_samples_not_global_peaks",
        "cadence_requests": vram.get("cadence_requests"),
        "samples": vram.get("samples"),
        "sample_errors": vram.get("sample_errors"),
        "read_consistency": vram.get("read_consistency"),
        "baseline_source": (
            "owner_startup" if baseline_ready
            else ("startup_incomplete" if available else None)
        ),
        "admitted_bound_bytes": bound,
        "required_headroom_bytes": headroom,
        "admission_free_bytes": admit_free,
        # ---- admission-time baseline (INCLUDES the owner's own context) ----
        "free_drop_since_admission_sampled_bytes": free_drop_since_admission,
        # ---- owner-startup baseline (the honest non-pool arithmetic) ----
        "free_startup_sampled_bytes": free_startup,
        "pool_total_startup_sampled_bytes": reserved_startup,
        "free_first_sampled_bytes": free_first,
        "free_min_sampled_bytes": free_min,
        "free_last_sampled_bytes": free_last,
        "pool_used_first_sampled_bytes": used_first,
        "pool_used_last_sampled_bytes": used_last,
        "pool_used_max_sampled_bytes": used_max,
        "pool_total_first_sampled_bytes": reserved_first,
        "pool_total_last_sampled_bytes": reserved_last,
        "pool_total_max_sampled_bytes": reserved_max,
        "pool_total_at_free_min_sampled_bytes": reserved_at_min,
        "pool_cached_last_bytes": cached_last,
        "post_startup_free_drop_sampled_bytes": post_startup_drop,
        "post_startup_pool_growth_sampled_bytes": pool_growth_at_min,
        "non_pool_device_growth_sampled_bytes": non_pool_growth,
        "last_pool_pair": vram.get("last_pool_pair"),
        "free_above_headroom_sampled_bytes": (
            free_min - headroom if free_min is not None else None
        ),
        "pool_reserved_vs_bound_ratio_sampled": _ratio(reserved_max, bound),
        "pool_used_vs_bound_ratio_sampled": _ratio(used_max, bound),
        "signals": signals,
        "signal_labels": {
            "pool_reserved_above_admitted_bound":
                "the pool reserved more than the admitted device bound model",
            "sampled_free_below_required_headroom":
                "sampled driver free fell under the 256 MiB headroom the "
                "admission test requires",
            "owner_live_bytes_increasing":
                "FACTUAL: pool used grew more than 20% between the first and "
                "last sample (the amounts are published); not a verdict on "
                "its own — read it together with the reserved/cached figures",
            "pool_cache_dominant_sampled":
                "NEUTRAL: the pool reserves >2x what it hands out, which is "
                "expected for a transient per-lease coords array; not a leak "
                "by itself (only material together with live growth)",
            "non_pool_device_growth_sampled":
                "device memory appeared AFTER the owner's startup that its pool "
                "does not account for: possibly the owner's own workspace "
                "outside the pool, OR another process. Approximate matched "
                "sample; not a proven external cause",
        },
        "notes": [
            "signals are BOUNDED HINTS computed from sparse sampled gauges; they "
            "are diagnostics, never an admission input and never a policy",
            "non_pool_device_growth is measured from the owner's OWN startup "
            "sample with the pool reservation taken at the free-min instant, so "
            "the owner's CUDA context is NOT counted as growth",
            "no last-sample fallback is published: the last free / last pool "
            "words are independent gauges and their pairing is unknown",
            "free_drop_since_admission is a DIFFERENT quantity: it starts "
            "before the owner existed and therefore includes its context",
            "memGetInfo free already includes everything this owner reserves, so "
            "free and pool counters must be compared, never summed",
            "no gc/free_all_blocks/eviction was run to produce these numbers",
        ],
    }


class GpuPhotometryUnavailable(RuntimeError):
    """The GPU interpolation for THIS request is not usable (CPU fallback)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = str(reason)


# ------------------------------------------------------- pool reclaim policy
def pool_request_peak_bytes(*, max_src_px, max_area_px) -> int:
    """Device bytes ONE in-flight request can hold: f64 source + coords + out.

    Identical to ``plan_requirements()['device_live_bytes']`` and to the handle's
    ``slot_bytes``, recomputed from the owner's own payload so the guard prices
    exactly the request the admission priced.
    """
    return int(
        8 * int(max_src_px) + 16 * int(max_area_px) + 8 * int(max_area_px)
    )


def pool_reclaim_bound_bytes(*, slots, max_src_px, max_area_px) -> int:
    """FALLBACK recomputation of the admitted DEVICE bound (same formula).

    The owner normally receives the EXACT ``device_bound_bytes`` the handle was
    admitted with. This function is only the fallback for payloads that do not
    carry it (older payloads, test doubles) and reproduces
    ``DEVICE_LIVE_FACTOR * device_live + DEVICE_FIXED_OVERHEAD + K*16*A_max``,
    i.e. ``plan_vram_refund``'s ``device_bound_bytes`` for ``K = slots``.
    """
    live = pool_request_peak_bytes(max_src_px=max_src_px,
                                   max_area_px=max_area_px)
    retained = int(slots) * 16 * int(max_area_px)
    return int(DEVICE_LIVE_FACTOR * live + DEVICE_FIXED_OVERHEAD_BYTES
               + retained)


def build_reclaim_policy(payload) -> tuple[Any, str | None]:
    """Build the owner policy; an INIT failure is a FAIL-CLOSED state.

    Returns ``(policy, None)`` or ``(None, 'reclaim_init_failed')``. The caller
    MUST treat the second form as "refuse GPU requests", never as "policy off":
    silently disabling the only guard over the allocator is exactly the defect
    P8 exists to prevent.
    """
    payload = payload if isinstance(payload, dict) else {}
    try:
        peak = pool_request_peak_bytes(
            max_src_px=payload.get("max_src_px", 0),
            max_area_px=payload.get("max_area_px", 0),
        )
    except Exception:  # noqa: BLE001 - malformed payload == cannot guard
        return None, "reclaim_init_failed"
    source = "admitted"
    bound = 0
    try:
        raw = payload.get("device_bound_bytes")
        bound = int(raw) if raw is not None else 0
    except Exception:  # noqa: BLE001
        bound = 0
    if bound <= 0:
        source = "recomputed"
        try:
            bound = pool_reclaim_bound_bytes(
                slots=payload.get("slots", 0),
                max_src_px=payload.get("max_src_px", 0),
                max_area_px=payload.get("max_area_px", 0),
            )
        except Exception:  # noqa: BLE001
            return None, "reclaim_init_failed"
    try:
        return PoolReclaimPolicy(peak_bytes=peak, bound_bytes=bound,
                                 bound_source=source), None
    except Exception:  # noqa: BLE001 - cannot build the guard == cannot serve
        return None, "reclaim_init_failed"


def _default_pool(cp) -> tuple[Any, str | None]:
    """``(pool, reason)`` for this backend's caching allocator.

    ``(None, 'no_pool_accessor')`` / ``(None, 'no_default_pool')`` mean there is
    NO cache: CuPy hands each array back when the last reference dies, so
    nothing can be retained and the policy is INERT (an EXPLICIT state, see
    ``state``/``reason``; not a fabricated "healthy" run).
    ``(None, 'pool_unavailable')`` is a real backend fault (the accessor raised)
    and the policy fails closed.
    """
    getter = getattr(cp, "get_default_memory_pool", None)
    if not callable(getter):
        return None, "no_pool_accessor"
    try:
        pool = getter()
    except Exception:  # noqa: BLE001 - reported, never raised out of a probe
        return None, "pool_unavailable"
    if pool is None:
        return None, "no_default_pool"
    return pool, None


def sample_pool_counters(cp) -> dict:
    """ONE fresh SAME-OWNER allocator reading (no driver call, no sync).

    ``used_bytes`` is what the pool hands out right now (live arrays, INCLUDING
    the P5 lease), ``total_bytes`` what it reserved from the driver, so
    ``cached = total - used`` and ``total = used + cached`` are the two quantities
    the guard needs. Counter reads are plain allocator bookkeeping: this function
    never calls ``cudaMemGetInfo``, never synchronizes a stream and never
    allocates. A failing counter is a bounded token, never a fabricated 0.
    """
    out: dict = {"used_bytes": None, "total_bytes": None, "errors": [],
                 "no_pool": False, "reason": None, "ok": False}
    pool, why = _default_pool(cp)
    if pool is None:
        out["reason"] = why
        if why == "pool_unavailable":
            out["errors"].append("pool_unavailable")
        else:
            out["no_pool"] = True
        return out
    try:
        out["used_bytes"] = int(pool.used_bytes())
    except Exception:  # noqa: BLE001
        out["errors"].append("pool_used")
    try:
        out["total_bytes"] = int(pool.total_bytes())
    except Exception:  # noqa: BLE001
        out["errors"].append("pool_total")
    out["ok"] = (out["used_bytes"] is not None
                 and out["total_bytes"] is not None)
    return out


class PoolReclaimPolicy:
    """Pure owner-side guard over the TOTAL device reservation (P8).

    The bug this replaces: bounding only the CACHE is not a bound. A pool can
    hold ``used + cached = 2.0 GiB`` while its cache alone (1.2 GiB) sits below a
    raised threshold, and the next request is then admitted into a device that
    already holds more than the admitted model allows. The guard therefore
    compares, at every safe inter-request boundary:

        total_reserved (= pool used + cached) + one_request_peak  <=  bound

    where ``bound`` is the EXACT ``device_bound_bytes`` the handle was admitted
    with (payload, ``bound_source == 'admitted'``) or, only when absent, the same
    formula recomputed by the owner (``'recomputed'``). ``total`` already contains
    the live lease, and ``one_request_peak`` is one request's transient, so
    neither the lease nor the request is counted twice. The formula is
    DELIBERATELY CONSERVATIVE: the admitted bound already contains
    ``DEVICE_LIVE_FACTOR`` of slack, which is why the check still leaves that
    slack free rather than assuming the pool will reuse shape-compatible cached
    blocks (it may not).

    Decisions (all numbers are policy choices, published in the counters):

    * ENVELOPE (urgent, bypasses hysteresis): ``total > bound`` or
      ``total + peak > bound`` -> trim UNUSED blocks now; if the post-trim
      reading still violates the envelope, FAIL CLOSED before the next device
      allocation (``pool_total_above_bound`` / ``pool_no_capacity_next_request``);
    * ROUTINE: ``cached >= cached_high_water`` and
      ``requests_since >= min_requests`` -> trim, at most one trim per
      ``min_requests`` served requests (bounded churn);
    * an INEFFECTIVE routine trim backs the threshold off (x2, capped); after
      ``max_ineffective`` consecutive ones the policy fails closed;
    * a counter that cannot be read, a missing/raising ``free_all_blocks``, a
      pool whose ``used`` is 0 while the owner provably holds a lease (custom
      allocator: the default pool is not the active one) and an init/boundary
      exception all FAIL CLOSED with a bounded reason.

    A backend with no caching pool retains nothing, so the policy is INERT there
    - but that state is published explicitly (``state``/``reason``), never
    disguised as "no requests / healthy".
    """

    def __init__(self, *, peak_bytes, bound_bytes, bound_source="recomputed",
                 floor_bytes=None,
                 peak_factor=None,
                 min_requests=None,
                 min_drop_bytes=None,
                 max_ineffective=None,
                 backoff_max=None):
        # POLICY constants resolve from the module at CALL time, so the same
        # object the owner builds can be parametrised by a test double.
        if floor_bytes is None:
            floor_bytes = RECLAIM_CACHED_FLOOR_BYTES
        if peak_factor is None:
            peak_factor = RECLAIM_REQUEST_PEAK_FACTOR
        if min_requests is None:
            min_requests = RECLAIM_MIN_REQUESTS_BETWEEN
        if min_drop_bytes is None:
            min_drop_bytes = RECLAIM_MIN_DROP_BYTES
        if max_ineffective is None:
            max_ineffective = RECLAIM_MAX_INEFFECTIVE
        if backoff_max is None:
            backoff_max = RECLAIM_BACKOFF_MAX
        self.peak_bytes = max(0, int(peak_bytes))
        self.bound_bytes = max(0, int(bound_bytes))
        self.bound_source = str(bound_source or "recomputed")
        self.floor_bytes = max(0, int(floor_bytes))
        self.min_requests = max(1, int(min_requests))
        self.min_drop_bytes = max(1, int(min_drop_bytes))
        self.max_ineffective = max(1, int(max_ineffective))
        self.backoff_max = max(1, int(backoff_max))
        self.cached_high_water = max(
            self.floor_bytes, int(peak_factor) * self.peak_bytes
        )
        # NO max(high_water, bound) clamp: the bound is the admission model and
        # must never be silently enlarged. When the routine threshold sits above
        # the bound, the envelope rule governs (and may fail closed).
        # -- state -----------------------------------------------------
        self.requests_since = 0
        self.attempts = 0
        self.releases = 0
        self.ineffective = 0
        self.ineffective_total = 0
        self.probe_errors = 0
        self.released_total_bytes = 0
        self.backoff = 1
        self.last_cached_bytes = None
        self.last_total_bytes = None
        self.last_before_reserved_bytes = None
        self.last_after_reserved_bytes = None
        self.last_used_after_bytes = None
        self.peak_cached_bytes = 0
        self.peak_total_bytes = 0
        self.pool_available = True
        self.pool_reason = None
        self.pool_mismatch = False
        self.state = _RECLAIM_STATE_ACTIVE
        self.fail_closed = False
        self.fail_reason = None

    # -- state helpers ---------------------------------------------------
    @property
    def refused(self) -> bool:
        return bool(self.fail_closed)

    @property
    def inert(self) -> bool:
        return not bool(self.pool_available)

    @property
    def threshold_bytes(self) -> int:
        """Routine trim threshold; may exceed the bound (envelope governs then)."""
        return int(self.cached_high_water * int(self.backoff))

    def envelope_ok(self, total_bytes) -> bool:
        """``total + one upcoming request`` fits the admitted bound."""
        if total_bytes is None:
            return False
        try:
            return int(total_bytes) + int(self.peak_bytes) <= int(self.bound_bytes)
        except Exception:  # noqa: BLE001
            return False

    def mark_inert(self, reason=None) -> None:
        self.pool_available = False
        self.pool_reason = str(reason or "no_default_pool")
        self.state = _RECLAIM_STATE_INERT_NO_POOL

    def fail(self, reason: str) -> None:
        """Fail closed once, with the FIRST bounded reason (never overwritten)."""
        if self.fail_closed:
            return
        self.fail_closed = True
        self.fail_reason = str(reason)
        self.state = _RECLAIM_STATE_FAILED_CLOSED

    # -- decisions -------------------------------------------------------
    def observe(self, sample, *, known_live_bytes=0) -> str:
        """Fold ONE fresh counter sample; keep/reclaim/fail_closed/inert."""
        if self.fail_closed:
            return "fail_closed"
        if not self.pool_available:
            return "inert"
        self.requests_since += 1
        sample = sample if isinstance(sample, dict) else {}
        if sample.get("no_pool"):
            # Nothing can be retained without a caching pool: an EXPLICIT inert
            # state, not a refusal and not a silent "everything is fine".
            self.mark_inert(sample.get("reason"))
            return "inert"
        used = sample.get("used_bytes")
        total = sample.get("total_bytes")
        if used is None or total is None:
            self.probe_errors += 1
            self.fail("pool_probe_failed")
            return "fail_closed"
        used = int(used)
        total = int(total)
        if (used == 0 and total == 0
                and int(known_live_bytes or 0) > 0):
            # The owner provably holds a lease array but the default pool reports
            # NOTHING alive: a custom allocator is in use (or the pool is not the
            # one we think). The guard cannot measure its own device use, so it
            # cannot prove the envelope: fail closed, explicitly.
            self.pool_mismatch = True
            self.fail("pool_not_active_suspected")
            return "fail_closed"
        cached = total - used
        if cached < 0:
            cached = 0
        self.last_cached_bytes = int(cached)
        self.last_total_bytes = int(total)
        self.peak_cached_bytes = max(self.peak_cached_bytes, int(cached))
        self.peak_total_bytes = max(self.peak_total_bytes, int(total))
        # ENVELOPE first: the committed reservation plus ONE upcoming request
        # must fit the admitted bound. Urgent, hysteresis does not apply.
        if int(total) > int(self.bound_bytes):
            return "reclaim"
        if not self.envelope_ok(total):
            return "reclaim"
        if (cached >= self.threshold_bytes
                and self.requests_since >= self.min_requests):
            return "reclaim"
        return "keep"

    def record_reclaim(self, *, before_sample, after_sample) -> bool:
        """Evaluate ONE release attempt against the envelope, then the churn."""
        self.requests_since = 0
        before = before_sample if isinstance(before_sample, dict) else {}
        after = after_sample if isinstance(after_sample, dict) else {}
        b_used, b_total = before.get("used_bytes"), before.get("total_bytes")
        a_used, a_total = after.get("used_bytes"), after.get("total_bytes")
        if b_used is None or b_total is None:
            self.probe_errors += 1
            self.fail("pool_probe_failed")
            return False
        if a_used is None or a_total is None:
            self.probe_errors += 1
            self.fail("pool_probe_failed_after_reclaim")
            return False
        b_total = max(0, int(b_total))
        a_total = max(0, int(a_total))
        self.last_before_reserved_bytes = b_total
        self.last_after_reserved_bytes = a_total
        self.last_used_after_bytes = int(a_used)
        self.last_total_bytes = a_total
        self.last_cached_bytes = max(0, a_total - int(a_used))
        # ---- SAFETY FIRST: the envelope is the contract, not the churn ----
        if a_total > self.bound_bytes:
            self.fail("pool_total_above_bound")
            return False
        if not self.envelope_ok(a_total):
            self.fail("pool_no_capacity_next_request")
            return False
        freed = max(0, b_total - a_total)
        need = min(self.min_drop_bytes, max(1, b_total // 8))
        if freed >= need:
            self.ineffective = 0
            self.backoff = 1
            self.releases += 1
            self.released_total_bytes += int(freed)
            return True
        self.ineffective += 1
        self.ineffective_total += 1
        if self.ineffective >= self.max_ineffective:
            self.fail("pool_reclaim_ineffective")
            return False
        self.backoff = min(self.backoff * 2, self.backoff_max)
        return False


def reclaim_pool_blocks(cp, policy) -> dict:
    """Trim UNUSED default-pool blocks at a safe boundary, then re-check.

    ``free_all_blocks()`` is a ``cudaFree``-class call: it returns every block
    the pool holds but no array references and it MAY synchronize the device
    (the legacy cudaFree semantics), which is exactly why it is amortised by the
    hysteresis and measured. Live arrays (the P5 lease) are never affected.

    The fresh before/after readings make the outcome measurable: the guard then
    decides from the POST-trim reservation whether the next request may be
    admitted at all. Returns a bounded report (never raises); ``seconds`` is the
    wall cost of the whole attempt.
    """
    t0 = time.perf_counter()
    out: dict = {
        "attempted": False, "freed": False,
        "cached_before_bytes": None, "cached_after_bytes": None,
        "reserved_before_bytes": None, "reserved_after_bytes": None,
        "used_after_bytes": None, "released_bytes": 0,
        "seconds": 0.0, "reason": None,
    }

    def _done():
        out["seconds"] = time.perf_counter() - t0
        return out

    pool, why = _default_pool(cp)
    if pool is None:
        if why == "pool_unavailable":
            out["reason"] = "pool_unavailable"
            if policy is not None:
                policy.fail("pool_probe_failed")
        else:
            out["reason"] = str(why or "no_default_pool")
            if policy is not None:
                policy.mark_inert(out["reason"])
        return _done()
    free_all = getattr(pool, "free_all_blocks", None)
    if not callable(free_all):
        out["reason"] = "pool_reclaim_unavailable"
        if policy is not None:
            policy.fail("pool_reclaim_unavailable")
        return _done()
    before_sample = sample_pool_counters(cp)
    if (before_sample.get("used_bytes") is None
            or before_sample.get("total_bytes") is None):
        out["reason"] = "pool_probe_failed"
        if policy is not None:
            policy.probe_errors += 1
            policy.fail("pool_probe_failed")
        return _done()
    out["attempted"] = True
    out["reserved_before_bytes"] = int(before_sample["total_bytes"])
    out["cached_before_bytes"] = int(max(
        0, int(before_sample["total_bytes"]) - int(before_sample["used_bytes"])))
    if policy is not None:
        policy.attempts += 1
    try:
        free_all()
    except Exception:  # noqa: BLE001 - a failed release is a bounded state
        out["reason"] = "pool_reclaim_error"
        if policy is not None:
            policy.fail("pool_reclaim_error")
        return _done()
    after_sample = sample_pool_counters(cp)
    if (after_sample.get("used_bytes") is None
            or after_sample.get("total_bytes") is None):
        out["reason"] = "pool_probe_failed_after_reclaim"
        if policy is not None:
            policy.probe_errors += 1
            policy.fail("pool_probe_failed_after_reclaim")
        return _done()
    out["reserved_after_bytes"] = int(after_sample["total_bytes"])
    out["used_after_bytes"] = int(after_sample["used_bytes"])
    out["cached_after_bytes"] = int(max(
        0, int(after_sample["total_bytes"]) - int(after_sample["used_bytes"])))
    out["released_bytes"] = int(max(
        0, int(before_sample["total_bytes"]) - int(after_sample["total_bytes"])))
    if policy is not None:
        out["freed"] = bool(policy.record_reclaim(
            before_sample=before_sample, after_sample=after_sample))
    return _done()



# ---------------------------------------------------------------- helpers
def _process_peak_bytes() -> tuple[int | None, str]:
    """TRUE process peak (never current RSS), with the counter that produced it.

    Linux: ``/proc/self/status:VmHWM`` (kernel high-water mark).
    Windows (and any platform exposing it): ``psutil ... memory_info().peak_wset``
    (peak working set). A *current* RSS sample is deliberately NOT accepted as an
    admission baseline: the transient this must capture (imports + CUDA context +
    first map) may already have been freed by the time it is sampled.

    Returns ``(bytes|None, source)``; ``None`` means "no true peak counter", which
    the caller turns into a distinct ``baseline_counter_unavailable`` refusal.
    """
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024, "linux_vmhwm"
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil  # noqa: PLC0415 - base project dependency

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        if peak:
            return int(peak), "psutil_peak_wset"
    except Exception:  # noqa: BLE001
        pass
    return None, "unavailable"


def _uuid_from_props(props: dict) -> tuple[str | None, dict]:
    """Same CUDA-property UUID extraction the M1 probe uses (one helper).

    Returns ``(uuid, meta)``; ``meta`` is bounded (raw type/length only). See
    :func:`zemosaic.core.zegrid.gpu_device_selection.cuda_prop_uuid`.
    """
    from zemosaic.core.zegrid.gpu_device_selection import cuda_prop_uuid  # noqa: PLC0415

    return cuda_prop_uuid(props)


def _pci_from_runtime(runtime: Any, idx: int, props: dict) -> str | None:
    from zemosaic.core.zegrid.gpu_device_selection import normalize_pci_bus_id  # noqa: PLC0415

    try:
        raw = runtime.deviceGetPCIBusId(idx)
    except Exception:  # noqa: BLE001
        raw = props.get("pciBusID")
    return normalize_pci_bus_id(raw)


# ---------------------------------------------------------------- sizing
def plan_requirements(task_shapes) -> dict:
    """Static per-run sizes from the ACTUAL pair tasks.

    ``task_shapes`` yields ``(out_h, out_w, src_h, src_w, channels)``. Returns the
    worst-case slot geometry and the per-in-flight staging bytes.
    """
    max_src = 0
    max_area = 0
    max_c = 1
    n = 0
    for (h, w, sh, sw, c) in task_shapes:
        n += 1
        max_area = max(max_area, int(h) * int(w))
        max_src = max(max_src, int(sh) * int(sw))
        max_c = max(max_c, int(c))
    if n == 0:
        return {"tasks": 0, "slot_bytes": 0, "max_src_px": 0, "max_area_px": 0,
                "staging_bytes": 0, "owner_temp_bytes": 0,
                "device_live_bytes": 0, "channels": 0,
                "coords_retained_per_slot_bytes": 0}
    # one request = one channel (f64 source + f64 coords + f64 output)
    slot_bytes = 8 * max_src + 16 * max_area + 8 * max_area
    # the worker keeps its own copy of the returned plane
    staging_bytes = 8 * max_area + 64 * 1024
    device_live = 8 * max_src + 16 * max_area + 8 * max_area
    # The owner performs one D2H per request (`cp.asnumpy`): an owner-PRIVATE host
    # f64 temporary of 8*Amax that coexists with the owner baseline. One owner
    # serves one request at a time, so it is charged ONCE.
    owner_temp_bytes = 8 * max_area
    return {
        "tasks": n,
        "slot_bytes": int(slot_bytes),
        "max_src_px": int(max_src),
        "max_area_px": int(max_area),
        "staging_bytes": int(staging_bytes),
        "owner_temp_bytes": int(owner_temp_bytes),
        "device_live_bytes": int(device_live),
        "channels": int(max_c),
        # ZM-PHOTO-GPU-COORDS-ONCE-P5: the owner may retain ONE f64 coords array
        # (2 x A_max) per LEASED slot. That is DEVICE-only retention: it is NOT
        # part of ``slot_bytes`` (SHM), staging or any host term, and it is
        # priced against free VRAM once K is known.
        "coords_retained_per_slot_bytes": int(16 * max_area),
    }


# ---------------------------------------------------------------- preflight
def _preflight_main(q) -> None:  # pragma: no cover - runs in a child
    """Imports + CUDA context + device identity + measured baseline, then exits."""
    try:
        # Import EXACTLY what the owner imports and perform one tiny f64 map so
        # the measured peak already contains the cupyx module load, the allocator
        # pool and the first-call workspace (the residual margin is then small and
        # explicitly empirical, not a guess covering module load).
        # Host-only phase marks: they never change what is imported or run.
        _t0 = time.perf_counter()
        import cupy as cp  # noqa: PLC0415
        from cupyx.scipy.ndimage import map_coordinates as _gmap  # noqa: PLC0415

        _t_import = time.perf_counter()
        _a = np.arange(32 * 32, dtype=np.float64).reshape(32, 32)
        _c = np.array([[0.0, 1.5, 3.2], [0.0, 2.5, 4.7]], dtype=np.float64)
        _gmap(cp.asarray(_a), cp.asarray(_c), order=1, mode="constant",
              cval=np.nan)
        cp.cuda.get_current_stream().synchronize()

        from zemosaic.core.zegrid import gpu as zgpu  # noqa: PLC0415

        _t_warm = time.perf_counter()
        probe = zgpu.probe_gpu_backend(0)
        peak, counter = _process_peak_bytes()
        _t_probe = time.perf_counter()
        q.put({
            "ok": bool(probe.get("available")),
            "reason": probe.get("reason"),
            "baseline_peak_bytes": peak,
            "baseline_counter": counter,
            "device": probe,
            # STARTUP SPLIT (host wall, this short-lived child): cupy import vs
            # the first tiny f64 map (context + pool + workspace) vs the probe.
            "phases": {
                "import_s": _t_import - _t0,
                "warmup_map_s": _t_warm - _t_import,
                "probe_s": _t_probe - _t_warm,
                "total_s": _t_probe - _t0,
                "clock": "host_perf_counter",
            },
        })
    except Exception as exc:  # noqa: BLE001
        try:
            q.put({"ok": False,
                   "reason": f"preflight_failed:{type(exc).__name__}",
                   "baseline_peak_bytes": None,
                   "baseline_counter": "unavailable", "device": None})
        except Exception:  # noqa: BLE001
            pass


def _get_context():
    """Spawn context used for BOTH the preflight and the owner (tests patch this)."""
    import multiprocessing as _mp  # noqa: PLC0415

    return _mp.get_context("spawn")


def preflight_owner(ctx, *, timeout_s: float = PREFLIGHT_TIMEOUT_S) -> dict:
    """Measure the owner baseline + device on THIS host, then exit.

    A separate short-lived process so the measurement cannot disturb the run and
    the real owner is only spawned once admission has accepted its cost.
    """
    q = ctx.Queue()
    proc = ctx.Process(target=_preflight_main, args=(q,), daemon=False)
    try:
        proc.start()
    except Exception as exc:  # noqa: BLE001 - never leak the queue
        try:
            q.close()
            q.join_thread()
        except Exception:  # noqa: BLE001
            pass
        return {"ok": False,
                "reason": f"preflight_start_failed:{type(exc).__name__}",
                "baseline_peak_bytes": None,
                "baseline_counter": "unavailable", "device": None}
    payload = None
    try:
        payload = q.get(timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001
        payload = {"ok": False, "reason": f"preflight_no_answer:{type(exc).__name__}"}
    finally:
        try:
            q.close()
            q.join_thread()
        except Exception:  # noqa: BLE001
            pass
        proc.join(OWNER_JOIN_S)
        if proc.is_alive():
            proc.terminate()
            proc.join(1.0)
    if not payload:
        return {"ok": False, "reason": "preflight_no_answer",
                "baseline_peak_bytes": None, "baseline_counter": "unavailable",
                "device": None}
    return payload


# ---------------------------------------------------------------- coords lease
class _CoordsLeaseError(RuntimeError):
    """A refused coords lease (fail-closed: the request is never served)."""

    def __init__(self, code: int = 1):
        super().__init__("coords_lease")
        self.code = int(code)


class _ReclaimRefused(RuntimeError):
    """A refused request: the pool-reclaim policy failed closed (P8)."""


class _OwnerCoordsLease:
    """Owner-side coords retention, ONE device array per LEASED slot.

    Deliberately tiny and free of CuPy: the retention POLICY (which lease may
    reuse which buffer, and when a request must be refused) is pure Python and
    unit-testable, while ``resolve``'s ``upload`` callable is the only thing that
    touches the device. The cache is keyed by SLOT INDEX and validated by the
    lease id + the coords length, so:

    * retention is bounded by ``slots`` (<= K): at most one array per slot and no
      digest/content cache anywhere;
    * a ``+lease`` request is served ONLY when this slot already holds coords for
      exactly that lease id and that ``a``;
    * a ``-lease`` (first channel of a pair) always uploads, which is the only
      way an entry is created, so a new pair can never read another pair's data;
    * any mismatch drops the stale entry and raises: the caller answers
      ``_ST_ERR`` + ``coords_missing`` and the client quarantines the slot.
    """

    def __init__(self, *, slots: int, max_area_px: int, max_src_px: int):
        self.slots = int(slots)
        self.max_area = int(max_area_px)
        self.max_src = int(max_src_px)
        self._by_slot: dict[int, tuple[int, int, Any]] = {}
        self.uploads = 0
        self.reused = 0

    # -- diagnostics -----------------------------------------------------
    def retained_bytes(self) -> int:
        """Device bytes the cache actually holds now (``16*A`` per entry).

        EXACT for the retained arrays: each entry stores its own ``a``, which may
        be smaller than ``A_max`` for a short pair. The ADMISSION bound is
        deliberately priced at ``K * 16*A_max`` (worst case, one array per
        admitted slot) plus one in-flight array already in ``device_live_bytes``,
        so a live gauge below the admitted charge is expected and honest.
        """
        return int(sum(16 * int(entry[1]) for entry in self._by_slot.values()))

    def retained_slots(self) -> int:
        return int(len(self._by_slot))

    # -- the protocol ----------------------------------------------------
    def resolve(self, *, slot: int, lease_word: int, a: int, sh: int, sw: int,
                upload):
        """Return ``(d_coords, uploaded)`` or raise :class:`_CoordsLeaseError`.

        ``upload`` is called AT MOST ONCE and only for the first channel of a
        lease; a reuse never touches the coords region at all.
        """
        if not isinstance(slot, int) or slot < 0 or slot >= self.slots:
            raise _CoordsLeaseError(_ERR_COORDS)
        a = int(a)
        sh = int(sh)
        sw = int(sw)
        if a < 0 or a > self.max_area:
            raise _CoordsLeaseError(_ERR_COORDS)
        if sh <= 0 or sw <= 0 or sh * sw > self.max_src:
            raise _CoordsLeaseError(_ERR_COORDS)
        raw = int(lease_word)
        if raw == 0:
            # Malformed/absent lease: never infer "reuse" from a zero column.
            raise _CoordsLeaseError(_ERR_COORDS)
        lease, upload_required = abs(raw), raw < 0
        cached = self._by_slot.get(slot)
        if upload_required:
            if len(self._by_slot) >= self.slots and slot not in self._by_slot:
                # Cannot happen with slot-exclusive ownership; refuse rather
                # than grow the retention beyond the admitted bound.
                raise _CoordsLeaseError(_ERR_COORDS)
            # Drop THIS slot's previous entry BEFORE allocating the new one: the
            # stale array must not outlive a failed upload, and the slot's
            # retention is "one array" from this point on. The DEVICE peak is
            # still one array ABOVE the retained set while the new one is being
            # uploaded (and CuPy's pool keeps the freed block rather than
            # returning it to the driver), which is why the VRAM bound charges
            # ``K * 16*A_max`` on top of the in-flight array priced by
            # ``device_live_bytes`` -- never ``(K-1)``.
            self._by_slot.pop(slot, None)
            d_coords = upload()
            self._by_slot[slot] = (lease, a, d_coords)
            self.uploads += 1
            return d_coords, True
        if cached is None or cached[0] != lease or cached[1] != a:
            # Stale lease or changed shape: drop whatever this slot held (it
            # belongs to another pair) and refuse instead of serving it.
            self._by_slot.pop(slot, None)
            raise _CoordsLeaseError(_ERR_COORDS)
        self.reused += 1
        return cached[2], False


# ---------------------------------------------------------------- client
class _Client:
    """Worker/parent-side handle to the shared slots (never imports CuPy)."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.slots = int(payload["slots"])
        self.max_src = int(payload["max_src_px"])
        self.max_area = int(payload["max_area_px"])
        self._shm = []
        self.meta = self._attach_int(payload["meta_name"], _META_LEN * self.slots)
        self.ctl = self._attach_int(payload["ctl_name"], _CTL_LEN)
        src = self._attach(payload["src_name"], self.slots * self.max_src * 8)
        coords = self._attach(payload["coords_name"], self.slots * 2 * self.max_area * 8)
        out = self._attach(payload["out_name"], self.slots * self.max_area * 8)
        self.src = np.ndarray((self.slots, self.max_src), dtype=np.float64,
                              buffer=src.buf)
        self.coords = np.ndarray((self.slots, 2, self.max_area), dtype=np.float64,
                                 buffer=coords.buf)
        self.out = np.ndarray((self.slots, self.max_area), dtype=np.float64,
                              buffer=out.buf)
        self.meta = self.meta.reshape(self.slots, _META_LEN)
        self.ev_req = list(payload["ev_req"])
        self.ev_done = list(payload["ev_done"])
        self.free_q = payload["free_q"]
        self.req_q = payload["req_q"]
        self.stop = payload["stop"]
        # Bounded per-call profiling samples for the CURRENT reproject call.
        # ``map_channel`` appends, ``pop_call_stats`` drains; the cap makes an
        # un-drained caller impossible to grow without bound.
        self._call_stats: list = []
        self.calls_served = 0

    def _attach(self, name: str, size: int):
        seg = _shm.SharedMemory(name=name)
        self._shm.append(seg)
        return seg

    def _attach_int(self, name: str, count: int) -> np.ndarray:
        seg = self._attach(name, count * _META_BYTES)
        return np.ndarray((count,), dtype=np.int32, buffer=seg.buf)

    # -- state helpers ---------------------------------------------------
    def circuit_open(self) -> bool:
        return bool(int(self.ctl[_C_CIRCUIT]) != 0)

    def _open_circuit(self) -> None:
        try:
            self.ctl[_C_CIRCUIT] = 1
        except Exception:  # noqa: BLE001
            pass

    def _quarantine(self, slot: int, why: str) -> None:
        """Never reuse a slot the owner may still touch; open the circuit."""
        self._open_circuit()
        try:
            self.meta[slot, _M_STATE] = _ST_ERR
        except Exception:  # noqa: BLE001
            pass

    # -- profiling ------------------------------------------------------
    _MAX_CALL_STATS = 8

    def _record_call(self, stats: dict) -> None:
        """Keep the last few per-channel host durations (never raises)."""
        try:
            self.calls_served += 1
            self._call_stats.append(stats)
            if len(self._call_stats) > self._MAX_CALL_STATS:
                del self._call_stats[: len(self._call_stats) - self._MAX_CALL_STATS]
        except Exception:  # noqa: BLE001
            pass

    def pop_call_stats(self) -> list:
        """Return and clear the per-channel host durations of the last call."""
        stats = self._call_stats
        self._call_stats = []
        return stats

    def close(self) -> None:
        for seg in self._shm:
            try:
                seg.close()
            except Exception:  # noqa: BLE001
                pass
        self._shm = []

    # -- the interpolation ----------------------------------------------
    def _next_lease(self) -> int:
        """A fresh non-zero lease id (int32-safe: the sign carries the flag).

        The counter is PER CLIENT (per worker) and that is deliberate and safe:
        the first channel of every lease carries the NEGATIVE word, which forces
        an upload regardless of the id, and a slot is held exclusively for the
        whole lease, so a positive word can only match the entry the owning
        worker just created in that slot. Ids from two workers may collide; they
        can never cause a stale reuse. Do NOT "fix" this into a global counter.
        """
        self._lease_seq = (int(getattr(self, "_lease_seq", 0)) + 1) & 0x3FFFFFFF
        if self._lease_seq == 0:
            self._lease_seq = 1
        return int(self._lease_seq)

    def _acquire_slot(self) -> int:
        try:
            slot = self.free_q.get(timeout=SLOT_TIMEOUT_S)
        except _queue.Empty:
            self._open_circuit()
            raise GpuPhotometryUnavailable("slot_acquire_timeout") from None
        if not isinstance(slot, int) or slot < 0 or slot >= self.slots:
            self._open_circuit()
            raise GpuPhotometryUnavailable("slot_invalid")
        return int(slot)

    def _release_slot(self, slot: int) -> None:
        """Return a SERVED slot to the pool. Never called after a failure."""
        try:
            self.ev_done[slot].clear()
            self.meta[slot, _M_STATE] = _ST_EMPTY
        except Exception:  # noqa: BLE001 - a torn-down segment must not raise here
            # A slot whose lease state we could not re-initialise must NOT be
            # handed to another worker: treat it as lost and open the circuit.
            self._open_circuit()
            return
        try:
            self.free_q.put(slot)
        except Exception:  # noqa: BLE001 - losing a slot must not be silent
            self._open_circuit()

    def _run_request(self, *, slot: int, src_arr: np.ndarray, coords_arr,
                     n_out: int, lease_word: int, t_ref: float,
                     t_prep: float, t_stage0: float,
                     out_plane: np.ndarray | None = None) -> np.ndarray:
        """Stage ONE request on an ALREADY-LEASED slot; return the result plane.

        ``coords_arr is None`` asks the owner to REUSE the coords it retained for
        this lease: the coords region is then neither written nor uploaded. The
        slot is NOT returned to the pool here — the caller owns the lease and
        releases it only after the last channel was served.

        EVERY failure between submit and return (wait, validation, a
        ``MemoryError`` while copying the plane out, the stats record, any future
        step) goes through :meth:`_quarantine` before re-raising, so a slot is
        never silently lost: it is either returned by the caller after a served
        lease or quarantined with the circuit open.
        """
        try:
            return self._run_request_unguarded(
                slot=slot, src_arr=src_arr, coords_arr=coords_arr,
                n_out=n_out, lease_word=lease_word, t_ref=t_ref,
                t_prep=t_prep, t_stage0=t_stage0, out_plane=out_plane,
            )
        except BaseException:
            # Quarantine is idempotent; the failing step may already have done it.
            self._quarantine(slot, "request")
            raise

    def _run_request_unguarded(self, *, slot: int, src_arr: np.ndarray,
                               coords_arr, n_out: int, lease_word: int,
                               t_ref: float, t_prep: float, t_stage0: float,
                               out_plane: np.ndarray | None = None) -> np.ndarray:
        n_src = int(src_arr.size)
        gen = int(self.meta[slot, _M_GEN]) + 1
        try:
            self.meta[slot, _M_GEN] = gen
            self.meta[slot, _M_SH] = int(src_arr.shape[0])
            self.meta[slot, _M_SW] = int(src_arr.shape[1])
            self.meta[slot, _M_A] = int(n_out)
            self.meta[slot, _M_ERR] = _ERR_NONE
            self.meta[slot, _M_LEASE] = int(lease_word)
            self.src[slot, :n_src] = src_arr.reshape(-1)
            if coords_arr is not None:
                self.coords[slot, :, :n_out] = coords_arr
            self.meta[slot, _M_STATE] = _ST_REQ
            self.ev_done[slot].clear()
            self.ev_req[slot].set()
            self.req_q.put(slot)
        except Exception as exc:  # noqa: BLE001
            self._quarantine(slot, "submit")
            raise GpuPhotometryUnavailable(
                f"submit_failed:{type(exc).__name__}") from None
        _t_stage = time.perf_counter()

        if not self.ev_done[slot].wait(DONE_TIMEOUT_S):
            self._quarantine(slot, "timeout")
            raise GpuPhotometryUnavailable("owner_timeout")
        _t_wait = time.perf_counter()
        if int(self.meta[slot, _M_GEN]) != gen:
            self._quarantine(slot, "generation")
            raise GpuPhotometryUnavailable("generation_mismatch")
        if int(self.meta[slot, _M_STATE]) != _ST_DONE:
            # Bounded owner refusal: a stale/malformed lease, an over-committed
            # allocator state (P8) or a shape that does not match the retained
            # coords is reported with the reason the owner proved, never as a
            # served result.
            err = int(self.meta[slot, _M_ERR])
            self._quarantine(slot, "owner_error")
            if err == _ERR_COORDS:
                raise GpuPhotometryUnavailable("coords_missing")
            if err == _ERR_RECLAIM:
                # P8 fail-closed: the owner will not attempt another device
                # allocation, so this pair (and the following ones) take the
                # proven CPU fallback instead of risking a silent over-commit.
                raise GpuPhotometryUnavailable("vram_reclaim_failed")
            raise GpuPhotometryUnavailable("owner_error")
        # The generation/status validation above is its own (tiny) stage so
        # ``copy_s`` below means the result copy and nothing else.
        _t_validated = time.perf_counter()

        if out_plane is None:
            values = self.out[slot, :n_out].copy()
        else:
            # Copy straight into the caller's preallocated row: the lease then
            # needs ONE result allocation for the three channels (no np.stack
            # copy of the same bytes).
            np.copyto(out_plane, self.out[slot, :n_out])
            values = out_plane
        _t_end = time.perf_counter()
        self._record_call({
            # host wall, worker process; the WAIT overlaps ALL owner-side work
            # (H2D + kernel + D2H), so it is not kernel time.
            "prep_s": t_prep - t_ref,
            "slot_wait_s": t_stage0 - t_prep,
            "stage_s": _t_stage - t_stage0,
            "wait_s": _t_wait - _t_stage,
            "validate_s": _t_validated - _t_wait,
            "copy_s": _t_end - _t_validated,
            "total_s": _t_end - t_ref,
            "src_px": n_src,
            "out_px": int(n_out),
            "slot": int(slot),
            # P5 diagnostics (not aggregated): did this request write/upload the
            # coords, and under which lease?
            "coords_upload": bool(coords_arr is not None),
            "lease": int(lease_word),
            "clock": "host_perf_counter",
        })
        return values

    def map_channel(self, src, coords, order=3, mode="constant", cval=0.0,
                    prefilter=True):
        """LEGACY single-channel seam (one slot, one request, coords uploaded).

        Kept for callers/tests that interpolate one plane at a time; the pair
        product path uses :meth:`map_channels`. Each call announces a NEW lease
        with the "upload" sign, so the owner can never serve coords retained for
        a previous pair.
        """
        # Host-wall marks only. Every mark is a pure observation of the stage
        # that already exists; the interpolation path itself is unchanged.
        _t_call0 = time.perf_counter()
        if self.circuit_open():
            raise GpuPhotometryUnavailable("circuit_open")
        src_arr = np.ascontiguousarray(src, dtype=np.float64)
        coords_arr = np.ascontiguousarray(coords, dtype=np.float64)
        if coords_arr.ndim != 2 or coords_arr.shape[0] != 2:
            raise GpuPhotometryUnavailable("bad_coords")
        n_src = int(src_arr.size)
        n_out = int(coords_arr.shape[1])
        if n_src > self.max_src or n_out > self.max_area:
            raise GpuPhotometryUnavailable("request_too_large")
        _t_prep = time.perf_counter()
        slot = self._acquire_slot()
        _t_slot = time.perf_counter()
        values = self._run_request(
            slot=slot, src_arr=src_arr, coords_arr=coords_arr, n_out=n_out,
            lease_word=-self._next_lease(), t_ref=_t_call0,
            t_prep=_t_prep, t_stage0=_t_slot,
        )
        self._release_slot(slot)
        return values

    def map_channels(self, chw, coords, order=1, mode="constant",
                     cval=np.nan):
        """Serve the THREE channels of one photometry pair under ONE lease.

        ZM-PHOTO-GPU-COORDS-ONCE-P5: the pair is the natural unit of the coords
        array, so one slot is leased for all three requests and the coordinates
        are written/uploaded exactly once (first channel, negative lease word).
        Channels 2-3 reuse both the SHM coords region and the owner's device
        array.

        This is a GENERATOR, and that is the whole point of the shape: it YIELDS
        one FRESH ``(n_out,)`` float64 plane per channel, so the product applies
        its own reset/geom/float32 work and then advances while the worker holds
        at most ONE plane (``8*A``, the priced ``staging_bytes``). The earlier
        revision returned a ``(3, n_out)`` array, i.e. ``24*A`` bytes held across
        all three post-process passes and NOT charged by host admission.

        Lifecycle contract with :func:`zemosaic.core.zegrid.execution.
        reproject_cropped_fast`: the consumer must close this generator (the
        product does it in a ``finally``). Completion releases the slot; ANY
        other exit -- an adapter error, a ``MemoryError``, a per-channel product
        failure, a short consumption -- quarantine the slot and open the circuit,
        so a slot is never silently lost and a later pair takes the bounded CPU
        fallback.

        ``order``/``mode``/``cval`` are accepted for signature compatibility with
        the channel seam and are DOCUMENTED AS IGNORED: the owner hard-codes
        ``order=1, mode="constant", cval=NaN`` (the only interpolation the product
        ever asks for, exactly as ``map_channel`` already did before P5).
        """
        _t_call0 = time.perf_counter()
        if self.circuit_open():
            raise GpuPhotometryUnavailable("circuit_open")
        try:
            stack = np.ascontiguousarray(chw, dtype=np.float64)
            coords_arr = np.ascontiguousarray(coords, dtype=np.float64)
        except MemoryError:
            raise GpuPhotometryUnavailable("out_of_memory") from None
        if stack.ndim != 3:
            raise GpuPhotometryUnavailable("unsupported_channels")
        if int(stack.shape[0]) != _PAIR_CHANNELS:
            # Only the 3-channel photometry pair has ONE coords array; anything
            # else would change what the product's channel loop means.
            raise GpuPhotometryUnavailable("unsupported_channels")
        if coords_arr.ndim != 2 or coords_arr.shape[0] != 2:
            raise GpuPhotometryUnavailable("bad_coords")
        n_out = int(coords_arr.shape[1])
        n_src = int(stack.shape[1]) * int(stack.shape[2])
        if n_src > self.max_src or n_out > self.max_area:
            raise GpuPhotometryUnavailable("request_too_large")
        _t_prep = time.perf_counter()
        slot = self._acquire_slot()
        _t_slot = time.perf_counter()
        lease = self._next_lease()
        #: planes actually handed to the consumer. The consumer NEVER resumes us
        #: past the last yield (it closes us instead), so completion is "every
        #: channel was served", counted BEFORE the yield -- not "the for loop
        #: ended", which only happens if someone keeps pulling.
        served = 0
        try:
            for ch in range(_PAIR_CHANNELS):
                if ch == 0:
                    _t_ch = _t_call0
                    t_prep, t_stage0 = _t_prep, _t_slot
                else:
                    _t_ch = time.perf_counter()
                    t_prep = t_stage0 = _t_ch
                # ONE plane at a time: 8*A, never 3*8*A.
                try:
                    plane = np.empty(n_out, dtype=np.float64)
                except MemoryError:
                    raise GpuPhotometryUnavailable("out_of_memory") from None
                self._run_request(
                    slot=slot,
                    src_arr=stack[ch],
                    coords_arr=coords_arr if ch == 0 else None,
                    n_out=n_out,
                    lease_word=(-lease if ch == 0 else lease),
                    t_ref=_t_ch,
                    t_prep=t_prep,
                    t_stage0=t_stage0,
                    out_plane=plane,
                )
                served += 1
                yield plane
                # The consumer has copied/consumed it: drop OUR reference so the
                # next plane is allocated while this one is already dead.
                plane = None
        finally:
            if served == _PAIR_CHANNELS:
                self._release_slot(slot)
            else:
                # Adapter error, MemoryError, GeneratorExit (early close) or a
                # short consumption: the slot may hold a served request whose
                # lease never completed, so it is NOT reusable.
                self._quarantine(slot, "lease_incomplete")


_CLIENT: _Client | None = None


def init_client(payload: dict | None) -> None:
    """Attach (``payload``) or detach (``None``) the module-level client."""
    global _CLIENT
    if _CLIENT is not None:
        try:
            _CLIENT.close()
        except Exception:  # noqa: BLE001
            pass
        _CLIENT = None
    if payload is not None:
        _CLIENT = _Client(payload)


def get_client() -> _Client | None:
    return _CLIENT


def reproject_via_client(chw, cropped_wcs, patch_wcs, patch_shape_hw,
                         timings: dict | None = None, frame_ref=None):
    """Reproject with the product's own fast path, interpolation on the GPU.

    Raises :class:`GpuPhotometryUnavailable` for any GPU-side problem so the
    caller can run the historical CPU path on the SAME decoded array.

    ``timings`` (optional out-parameter) receives the product fast-path
    sub-phases PLUS ``client_channels``: the per-channel host durations of the
    shared-slot protocol (prep / slot wait / stage / wait / copy). Nothing about
    the request or its values changes when it is passed.

    ``frame_ref`` (ZM-WCS-REUSE-R4, default ``None``) is threaded UNCHANGED into
    :func:`execution.reproject_cropped_fast` -> ``geometric_coords``, i.e. the
    SAME seam the CPU route already uses. With ``None`` (the default) the GPU
    path is byte-for-byte the historical one; with a reference it can consume an
    armed, validated coordinate scratch entry. The store itself stays advisory
    and fails closed, so the GPU owner's coords lease and its one-upload-for-
    three-channels contract are untouched: the seam only supplies the coords
    array the client would otherwise have received from a recomputation.
    """
    client = _CLIENT
    if client is None:
        raise GpuPhotometryUnavailable("no_client")
    if not zxe.fast_path_eligible(cropped_wcs, patch_wcs):
        raise GpuPhotometryUnavailable("geometry_not_eligible")
    _drain = getattr(client, "pop_call_stats", None)
    if timings is not None and _drain is not None:
        try:
            _drain()  # drop stale samples from a previously aborted call
        except Exception:  # noqa: BLE001
            pass
    # P5: use the PAIR seam when the client offers it (one coords upload for the
    # three channels). A client that only implements the historical single-
    # channel ``map_channel`` keeps working unchanged (legacy per-channel seam).
    stack_fn = getattr(client, "map_channels", None)
    if callable(stack_fn):
        out = zxe.reproject_cropped_fast(
            chw, cropped_wcs, patch_wcs, patch_shape_hw,
            map_fn=client.map_channel, timings=timings,
            map_stack_fn=stack_fn, frame_ref=frame_ref,
        )
    else:
        out = zxe.reproject_cropped_fast(
            chw, cropped_wcs, patch_wcs, patch_shape_hw,
            map_fn=client.map_channel, timings=timings,
            frame_ref=frame_ref,
        )
    if timings is not None and _drain is not None:
        try:
            timings["client_channels"] = list(_drain())
        except Exception:  # noqa: BLE001 - a lost sample is never fatal
            timings["client_channels"] = []
        timings["client_source"] = "worker_shared_slots"
    return out


# ---------------------------------------------------------------- owner
def _owner_main(payload: dict, expected: dict, conn) -> None:  # pragma: no cover
    """Module-level, spawn-safe owner loop (one GPU, one process)."""
    # Profiling state is created BEFORE the try so the outer ``finally`` can
    # publish the aggregate even if the loop/import dies (a terminated run keeps
    # whatever the parent could read). Diagnostics only: never a control path.
    stats = _owner_stats_words()
    stats_view = None
    #: ZM-PHOTO-GPU-POOL-SHAPES-P7: fixed shape accumulator + its own segment.
    _shape_stats = _shape_words(payload.get("max_area_px"))
    _shape_view = None
    _segments_closed = False
    _cp = None
    #: request-time VRAM sampling state (owner-local, bounded): ``attempts`` only
    #: counts the cadence samples, never the startup/terminal ones, and
    #: ``terminal`` keeps the shutdown sample to exactly one.
    _vram_state = {"attempts": 0, "terminal": False}
    #: ZM-PHOTO-GPU-VRAM-RECLAIM-P8: the owner-side pool-retention guard (pure
    #: decision object, created below from THIS owner's own payload).
    _reclaim = None
    #: A policy that could not even be CONSTRUCTED is a fail-closed state, never
    #: a silently disabled guard.
    _reclaim_error = None
    try:
        _t_start = time.perf_counter()
        import cupy as cp  # noqa: PLC0415
        _cp = cp
        from cupyx.scipy.ndimage import map_coordinates as gmap  # noqa: PLC0415

        _t_import = time.perf_counter()
        runtime = cp.cuda.runtime
        # P8: the guard compares the pool's TOTAL reservation (used + cached)
        # plus ONE upcoming request against the EXACT admitted device bound.
        # ``device_bound_bytes`` comes from the handle payload; the owner never
        # trusts a client number and never invents a constant.
        _reclaim, _reclaim_error = build_reclaim_policy(payload)
        if _reclaim is not None:
            stats["reclaim_high_water_bytes"] = float(
                _reclaim.cached_high_water)
            stats["reclaim_bound_bytes"] = float(_reclaim.bound_bytes)
            stats["reclaim_bound_source"] = float(
                _RECLAIM_BOUND_SOURCE_CODES.get(_reclaim.bound_source, 0))
            stats["reclaim_peak_request_bytes"] = float(_reclaim.peak_bytes)
            stats["reclaim_state"] = float(_RECLAIM_STATE_ACTIVE)
        else:
            stats["reclaim_fail_closed"] = 1.0
            stats["reclaim_state"] = float(_RECLAIM_STATE_FAILED_CLOSED)
            stats["reclaim_fail_code"] = float(
                _RECLAIM_FAIL_CODES.get(_reclaim_error or "", 0))
        props = runtime.getDeviceProperties(0)
        name = props.get("name")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        _owner_uuid, _owner_uuid_meta = _uuid_from_props(props)
        identity = {
            "device": str(name) if name else None,
            "pci_bus_id": _pci_from_runtime(runtime, 0, props),
            "uuid": _owner_uuid,
            # bounded diagnostics only (type/length, never the raw value)
            **(_owner_uuid_meta or {}),
            "current_device": int(runtime.getDevice()),
            "device_count": int(runtime.getDeviceCount()),
            "vram_free_bytes": int(runtime.memGetInfo()[0]),
            "cupy_version": str(cp.__version__),
            "baseline_peak_bytes": _process_peak_bytes()[0],
            "pid": int(__import__("os").getpid()),
        }
        want_uuid = expected.get("uuid")
        want_pci = expected.get("pci_bus_id")
        ok = True
        reason = None
        if want_uuid and identity["uuid"] != want_uuid:
            ok, reason = False, "owner_identity_mismatch"
        elif not want_uuid and want_pci and identity["pci_bus_id"] != want_pci:
            ok, reason = False, "owner_identity_mismatch"
        elif identity["current_device"] != 0:
            ok, reason = False, "owner_current_device_not_zero"
        _t_props = time.perf_counter()
        # STARTUP SPLIT (host wall, owner child): cupy import vs device
        # properties/identity. Segment attach is timed below and published in
        # the counters (the ready message must keep its historical ordering).
        conn.put({"ok": ok, "reason": reason, "identity": identity,
                  "startup": {
                      "import_s": _t_import - _t_start,
                      "props_s": _t_props - _t_import,
                      "ready_s": _t_props - _t_start,
                      "clock": "host_perf_counter",
                  }})
        if not ok:
            conn.close()
            return

        # attach the parent-created slots
        segs = []
        def _attach(name, size):
            seg = _shm.SharedMemory(name=name)
            segs.append(seg)
            return seg

        _t_attach0 = time.perf_counter()
        meta_seg = _attach(payload["meta_name"], payload["slots"] * _META_LEN * _META_BYTES)
        src_seg = _attach(payload["src_name"], payload["slots"] * payload["max_src_px"] * 8)
        coords_seg = _attach(payload["coords_name"], payload["slots"] * 2 * payload["max_area_px"] * 8)
        out_seg = _attach(payload["out_name"], payload["slots"] * payload["max_area_px"] * 8)
        ctl_seg = _attach(payload["ctl_name"], _CTL_LEN * _META_BYTES)
        _stats_seg = None
        if payload.get("stats_name"):
            _stats_seg = _attach(payload["stats_name"], OWNER_STATS_BYTES)
        _shape_seg = None
        if payload.get("shape_name"):
            _shape_seg = _attach(payload["shape_name"], OWNER_SHAPE_BYTES)

        meta = np.ndarray((payload["slots"], _META_LEN), dtype=np.int32, buffer=meta_seg.buf)
        src_buf = np.ndarray((payload["slots"], payload["max_src_px"]), dtype=np.float64,
                             buffer=src_seg.buf)
        coords_buf = np.ndarray((payload["slots"], 2, payload["max_area_px"]),
                                dtype=np.float64, buffer=coords_seg.buf)
        out_buf = np.ndarray((payload["slots"], payload["max_area_px"]), dtype=np.float64,
                             buffer=out_seg.buf)
        ctl = np.ndarray((_CTL_LEN,), dtype=np.int32, buffer=ctl_seg.buf)
        if _stats_seg is not None:
            stats_view = np.ndarray((OWNER_STATS_WORDS,), dtype=np.float64,
                                    buffer=_stats_seg.buf)
            stats["attach_s"] = time.perf_counter() - _t_attach0
            # ATTACH SENTINEL: written with the header, so a parent that reads
            # zeros knows the child never got here (not "served nothing").
            stats["attached"] = 1.0
            stats["vram_cadence"] = float(OWNER_VRAM_SAMPLE_EVERY)
            # ZM-PHOTO-GPU-VRAM-TELEMETRY-P6: the STARTUP sample is the baseline
            # of the run (context + pool already created, no request served yet).
            # Diagnostics only: a failing probe is counted, never served.
            record_vram_sample(cp, stats, 0)
            _write_owner_stats(stats_view, stats)
            # P7: seed the shape baseline from the P6 STARTUP pool reservation
            # (same instant, no extra probe) so the FIRST request's growth is
            # attributable instead of being swallowed by the missing previous
            # reading. A failing/absent startup pool number leaves the sentinel.
            if _shape_seg is not None:
                _shape_view = np.ndarray((OWNER_SHAPE_WORDS,), dtype=np.float64,
                                         buffer=_shape_seg.buf)
                _startup_reserved = _known_bytes(
                    stats.get("vram_pool_total_startup_bytes"))
                if _startup_reserved is not None:
                    _shape_stats["shape_last_reserved_bytes"] = float(
                        _startup_reserved)
                    _shape_stats["shape_baseline_reserved_bytes"] = float(
                        _startup_reserved)
                _write_shape_stats(_shape_view, _shape_stats)

        # CUDA events for device-side attribution: created ONLY when counters are
        # actually being collected (nothing would read them otherwise). Recording
        # them per request adds NO synchronization because the existing blocking
        # ``cp.asnumpy`` already orders them.
        ev0 = ev1 = ev2 = None
        if stats_view is not None:
            try:
                ev0, ev1, ev2 = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
            except Exception:  # noqa: BLE001 - no events == device time unavailable
                ev0 = ev1 = ev2 = None

        # Flush cadence: a fixed-size write every OWNER_STATS_FLUSH_EVERY served
        # requests, so an owner that is terminated (never reaching its final
        # write) still leaves usable counters. Bounded work, no allocation.
        _pending_flush = 0

        ev_req = list(payload["ev_req"])
        ev_done = list(payload["ev_done"])
        req_q = payload["req_q"]
        stop = payload["stop"]
        # P5: coords retained PER LEASED SLOT (bounded by ``slots``; no digest or
        # content cache). Dropped wholesale when this loop exits.
        coords_lease = _OwnerCoordsLease(
            slots=int(payload["slots"]),
            max_area_px=int(payload["max_area_px"]),
            max_src_px=int(payload["max_src_px"]),
        )

        def _reclaim_boundary():
            """P8: ONE envelope decision (+ maybe ONE trim) between requests.

            Called ONLY at the safe inter-request boundary, after the request's
            ephemeral device references were dropped: the only live device
            arrays left are the lease entries, so ``free_all_blocks()`` can only
            return blocks nothing references. The decision is made from the
            pool's TOTAL reservation plus ONE upcoming request against the
            admitted bound, and the caller treats an exception here as
            FAIL-CLOSED (never as "carry on").
            """
            if _reclaim is None or _reclaim.refused or _reclaim.inert:
                # A failed init is handled by the request gate (refusal); an
                # already failed/inert policy has nothing to decide.
                return
            _sample = sample_pool_counters(_cp)
            _action = _reclaim.observe(
                _sample, known_live_bytes=coords_lease.retained_bytes())
            # Publish the policy state whatever the decision (bounded gauges).
            try:
                stats["reclaim_high_water_bytes"] = float(
                    _reclaim.cached_high_water)
                stats["reclaim_bound_bytes"] = float(_reclaim.bound_bytes)
                stats["reclaim_bound_source"] = float(
                    _RECLAIM_BOUND_SOURCE_CODES.get(
                        _reclaim.bound_source, 0))
                stats["reclaim_peak_request_bytes"] = float(
                    _reclaim.peak_bytes)
                stats["reclaim_peak_cached_bytes"] = float(
                    _reclaim.peak_cached_bytes)
                if _reclaim.last_total_bytes is not None:
                    stats["reclaim_reserved_after"] = float(
                        _reclaim.last_total_bytes)
                stats["reclaim_state"] = float(_reclaim.state)
                if _reclaim.fail_closed and not stats.get("reclaim_fail_closed"):
                    stats["reclaim_fail_code"] = float(
                        _RECLAIM_FAIL_CODES.get(_reclaim.fail_reason or "", 0))
                stats["reclaim_fail_closed"] = (
                    1.0 if _reclaim.fail_closed else 0.0)
            except Exception:  # noqa: BLE001 - telemetry never serves
                pass
            if _action != "reclaim":
                return
            _res = reclaim_pool_blocks(_cp, _reclaim)
            try:
                stats["reclaim_last_request"] = float(
                    stats.get("requests_done", 0.0) or 0.0)
                stats["reclaim_sum_s"] = (
                    float(stats.get("reclaim_sum_s", 0.0))
                    + float(_res.get("seconds") or 0.0))
                stats["reclaim_max_s"] = max(
                    float(stats.get("reclaim_max_s", 0.0)),
                    float(_res.get("seconds") or 0.0))
                for _key, _word in (
                    ("reserved_before_bytes", "reclaim_reserved_before"),
                    ("reserved_after_bytes", "reclaim_reserved_after"),
                    ("cached_before_bytes", "reclaim_bytes_before"),
                    ("cached_after_bytes", "reclaim_bytes_after"),
                    ("used_after_bytes", "reclaim_used_after"),
                ):
                    _value = _res.get(_key)
                    if _value is not None:
                        stats[_word] = float(_value)
                stats["reclaim_released_total_bytes"] = float(
                    stats.get("reclaim_released_total_bytes", 0.0)
                ) + float(_res.get("released_bytes") or 0)
                if _res.get("attempted"):
                    stats["reclaim_attempts"] = float(
                        stats.get("reclaim_attempts", 0.0)) + 1.0
                    if _res.get("freed"):
                        stats["reclaim_releases"] = float(
                            stats.get("reclaim_releases", 0.0)) + 1.0
                    else:
                        stats["reclaim_ineffective"] = float(
                            stats.get("reclaim_ineffective", 0.0)) + 1.0
                if _res.get("reason") in ("pool_probe_failed",
                                          "pool_probe_failed_after_reclaim",
                                          "pool_unavailable"):
                    stats["reclaim_probe_errors"] = float(
                        stats.get("reclaim_probe_errors", 0.0)) + 1.0
                stats["reclaim_state"] = float(_reclaim.state)
                stats["reclaim_fail_closed"] = (
                    1.0 if _reclaim.fail_closed else 0.0)
                if _reclaim.fail_reason:
                    stats["reclaim_fail_code"] = float(
                        _RECLAIM_FAIL_CODES.get(_reclaim.fail_reason, 0))
            except Exception:  # noqa: BLE001 - diagnostics never break serving
                pass

        while not stop.is_set():
            try:
                slot = req_q.get(timeout=0.2)
            except _queue.Empty:
                continue
            except Exception:  # noqa: BLE001 - queue closed during teardown
                break
            if stop.is_set():
                break
            if not isinstance(slot, int) or slot < 0 or slot >= payload["slots"]:
                continue
            if not ev_req[slot].is_set():
                continue
            try:
                ev_req[slot].clear()
                gen = int(meta[slot, _M_GEN])
                sh = int(meta[slot, _M_SH])
                sw = int(meta[slot, _M_SW])
                a = int(meta[slot, _M_A])
                lease_word = int(meta[slot, _M_LEASE])
                # P8 FAIL CLOSED, BEFORE any device allocation: once the guard
                # has proven it cannot keep the admitted envelope (or could not
                # even be built), no NEW GPU allocation is attempted. The bounded
                # code lets the client take the proven CPU fallback for this
                # pair instead of risking a silent over-commit.
                if _reclaim_error is not None or (
                        _reclaim is not None and _reclaim.refused):
                    meta[slot, _M_ERR] = _ERR_RECLAIM
                    try:
                        stats["reclaim_refused_requests"] += 1.0
                        stats["reclaim_state"] = float(
                            _RECLAIM_STATE_FAILED_CLOSED)
                        stats["reclaim_fail_closed"] = 1.0
                        if _reclaim_error is not None:
                            stats["reclaim_fail_code"] = float(
                                _RECLAIM_FAIL_CODES.get(_reclaim_error, 0))
                        elif _reclaim.fail_reason:
                            stats["reclaim_fail_code"] = float(
                                _RECLAIM_FAIL_CODES.get(
                                    _reclaim.fail_reason, 0))
                    except Exception:  # noqa: BLE001 - diagnostics never serve
                        pass
                    raise _ReclaimRefused()
                _t_req0 = time.perf_counter()
                d_src = cp.asarray(src_buf[slot, : sh * sw].reshape(sh, sw))
                _t_h2d_src = time.perf_counter()
                try:
                    d_coords, _coords_uploaded = coords_lease.resolve(
                        slot=slot,
                        lease_word=lease_word,
                        a=a,
                        sh=sh,
                        sw=sw,
                        upload=lambda: cp.asarray(coords_buf[slot, :, :a]),
                    )
                except _CoordsLeaseError as _lease_exc:
                    # FAIL CLOSED: publish the bounded reason for THIS slot and
                    # let the generic handler mark _ST_ERR; the client maps
                    # _ERR_COORDS to ``coords_missing`` and quarantines the slot.
                    meta[slot, _M_ERR] = int(_lease_exc.code)
                    raise
                _t_h2d_coords = time.perf_counter()
                if ev0 is not None:
                    ev0.record()
                values = gmap(d_src, d_coords, order=1, mode="constant", cval=np.nan)
                if ev1 is not None:
                    ev1.record()
                # Mark the D2H boundary IMMEDIATELY before the blocking copy:
                # ``d2h_sync_s`` must be the host wall around ``cp.asnumpy`` only.
                # Using a mark taken BEFORE gmap (as an earlier revision did)
                # would fold kernel launch/compute into a metric labelled D2H.
                _t_pre_d2h = time.perf_counter()
                out_buf[slot, :a] = cp.asnumpy(values)
                _t_d2h = time.perf_counter()
                if ev2 is not None:
                    ev2.record()
                if int(meta[slot, _M_GEN]) != gen:  # overwritten while working
                    ctl[_C_OWNER_ERRORS] += 1
                    continue
                meta[slot, _M_STATE] = _ST_DONE
                # ---- diagnostics accumulation (wrapped: can never serve) ----
                if stats_view is not None:
                    # HOST counters FIRST: a device-event problem below must never
                    # erase a request that was actually served.
                    try:
                        stats["requests_done"] += 1.0
                        # h2d: transfer marks; d2h: the copy mark only (never
                        # the gmap interval); req_host: the whole handling,
                        # which therefore TILES as h2d_src+h2d_coords+kernel+d2h.
                        _hs = _t_h2d_src - _t_req0
                        _hc = _t_h2d_coords - _t_h2d_src
                        _ds = _t_d2h - _t_pre_d2h
                        _rt = _t_d2h - _t_req0
                        stats["h2d_src_sum_s"] += _hs
                        stats["h2d_src_max_s"] = max(stats["h2d_src_max_s"], _hs)
                        stats["h2d_coords_sum_s"] += _hc
                        stats["h2d_coords_max_s"] = max(stats["h2d_coords_max_s"], _hc)
                        if _coords_uploaded:
                            stats["coords_uploads"] += 1.0
                        else:
                            stats["coords_reused"] += 1.0
                        # LIVE retention (gauge): the cache the owner really
                        # holds right now, so the admitted K*16*A model can be
                        # checked against reality instead of trusted.
                        stats["coords_cache_slots"] = float(
                            coords_lease.retained_slots())
                        stats["coords_cache_bytes"] = float(
                            coords_lease.retained_bytes())
                        stats["d2h_sync_sum_s"] += _ds
                        stats["d2h_sync_max_s"] = max(stats["d2h_sync_max_s"], _ds)
                        stats["req_host_sum_s"] += _rt
                        stats["req_host_max_s"] = max(stats["req_host_max_s"], _rt)
                        # P7: ONE cheap default-pool ``total_bytes()`` read per
                        # SERVED request, compared with the previous successful
                        # reading; positive deltas feed the FIXED top-K events /
                        # area-class totals. Strictly passive (no memGetInfo, no
                        # allocation, no eviction, no sync) and fail-open.
                        if _shape_view is not None:
                            record_shape_probe(
                                cp, _shape_stats,
                                requests_done=int(stats["requests_done"]),
                                sh=sh, sw=sw, a=a,
                                uploaded=bool(_coords_uploaded),
                            )
                        # P6: SPARSE VRAM sample, at the highest-live instant of
                        # THIS request (d_src/d_coords/values are still
                        # referenced here), then flushed with the block below.
                        # Cadence-bounded and wrapped: it can never serve.
                        if _stats_seg is not None and vram_sample_due(
                            int(stats["requests_done"]), _vram_state["attempts"]
                        ):
                            _vram_state["attempts"] += 1
                            record_vram_sample(
                                cp, stats, int(stats["requests_done"])
                            )
                        _pending_flush += 1
                        if _pending_flush >= OWNER_STATS_FLUSH_EVERY:
                            _pending_flush = 0
                            _write_owner_stats(stats_view, stats)
                            if _shape_view is not None:
                                _write_shape_stats(_shape_view, _shape_stats)
                    except Exception:  # noqa: BLE001 - timers never serve
                        pass
                    # DEVICE attribution, isolated per read: ``elapsed_time`` can
                    # raise (e.g. cudaErrorNotReady) and must only cost the device
                    # numbers of THIS request, never its host counters.
                    _kernel_ms = None
                    _d2h_dev_ms = None
                    if ev0 is not None and ev1 is not None:
                        _kernel_ms = _event_delta_ms(cp, ev0, ev1)
                        if _kernel_ms is not None and ev2 is not None:
                            _d2h_dev_ms = _event_delta_ms(cp, ev1, ev2)
                    try:
                        if _kernel_ms is not None:
                            stats["timed_requests"] += 1.0
                            stats["kernel_ms_sum"] += _kernel_ms
                            stats["kernel_ms_max"] = max(stats["kernel_ms_max"],
                                                         _kernel_ms)
                            if _d2h_dev_ms is not None:
                                stats["d2h_dev_ms_sum"] += _d2h_dev_ms
                                stats["d2h_dev_ms_max"] = max(
                                    stats["d2h_dev_ms_max"], _d2h_dev_ms
                                )
                        elif ev0 is not None and ev1 is not None:
                            # events existed but the read failed: record it
                            stats["device_time_errors"] += 1.0
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001 - a bad request must not kill the owner
                ctl[_C_OWNER_ERRORS] += 1
                meta[slot, _M_STATE] = _ST_ERR
                try:
                    stats["requests_failed"] += 1.0
                except Exception:  # noqa: BLE001
                    pass
            finally:
                try:
                    ev_done[slot].set()
                except Exception:  # noqa: BLE001
                    pass
                # ---- P8: SAFE INTER-REQUEST BOUNDARY ----
                # Drop THIS request's device references FIRST. ``d_coords`` may
                # be the LEASED array (still referenced by the lease) and
                # ``d_src``/``values`` are ephemeral; once these names are gone
                # the only live device arrays are the lease entries, so a pool
                # release here can never touch a leased array or an in-flight
                # request. Wrapped: policy/telemetry can never break serving.
                d_src = d_coords = values = None
                try:
                    _reclaim_boundary()
                except Exception:  # noqa: BLE001 - never fatal
                    # FAIL CLOSED: a guard that cannot RUN cannot prove the
                    # envelope, so the next request must not allocate. It is
                    # never silently disabled.
                    if _reclaim is not None:
                        _reclaim.fail("reclaim_boundary_error")
        # Publish BEFORE closing: a numpy view over a closed SharedMemory is a
        # use-after-free, so no counter write may ever follow close().
        if stats_view is not None:
            try:
                # P6: TERMINAL sample so a run that ends normally still records
                # the final pool state (the cadence may have stopped mid-period).
                if _cp is not None and not _vram_state["terminal"]:
                    _vram_state["terminal"] = True
                    record_vram_sample(
                        _cp, stats, int(stats.get("requests_done", 0.0) or 0.0)
                    )
                _write_owner_stats(stats_view, stats)
                if _shape_view is not None:
                    _write_shape_stats(_shape_view, _shape_stats)
            except Exception:  # noqa: BLE001
                pass
            stats_view = None
            _shape_view = None
        for seg in segs:
            try:
                seg.close()
            except Exception:  # noqa: BLE001
                pass
        _segments_closed = True
    except Exception as exc:  # noqa: BLE001
        try:
            conn.put({"ok": False,
                      "reason": f"owner_init_failed:{type(exc).__name__}"})
        except Exception:  # noqa: BLE001
            pass
    finally:
        # Publish the LAST aggregate (also on a crash/early return): the parent
        # reads this segment after joining, before unlinking it.
        try:
            if stats_view is not None and not _segments_closed:
                if _cp is not None and not _vram_state["terminal"]:
                    _vram_state["terminal"] = True
                    record_vram_sample(
                        _cp, stats, int(stats.get("requests_done", 0.0) or 0.0)
                    )
                _write_owner_stats(stats_view, stats)
                if _shape_view is not None and not _segments_closed:
                    _write_shape_stats(_shape_view, _shape_stats)
        except Exception:  # noqa: BLE001
            pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------- handle
def _cleanup_created(created: dict) -> None:
    """Close/unlink everything a failed activation created (no orphan, no child)."""
    proc = created.get("proc")
    if proc is not None:
        try:
            proc.join(0.5)
        except Exception:  # noqa: BLE001
            pass
        try:
            if proc.is_alive():
                proc.terminate()
                proc.join(1.0)
        except Exception:  # noqa: BLE001
            pass
    for q in created.get("queues") or []:
        try:
            q.close()
            q.join_thread()
        except Exception:  # noqa: BLE001
            pass
    for seg in created.get("segments") or []:
        try:
            seg.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            seg.unlink()
        except Exception:  # noqa: BLE001
            pass
    created["queues"] = []
    created["segments"] = []


@dataclass
class GpuOwnerHandle:
    enabled: bool
    reason: str | None
    slots: int = 0
    slot_bytes: int = 0
    shared_bytes: int = 0
    staging_bytes: int = 0
    owner_temp_bytes: int = 0
    workers: int = 1
    owner_baseline_bytes: int = 0
    coexisting_bytes: int = 0
    #: On a budget refusal: the honest K=1 candidate cost that did NOT fit
    #: (baseline + one slot/staging + D2H temp + coexisting). 0 when unknown.
    candidate_shared_bytes: int = 0
    device_bound_bytes: int = 0
    #: P5: the VRAM bound WITHOUT the coords lease retention (the historical
    #: term). ``device_bound_bytes == device_bound_base_bytes + coords_retained``.
    device_bound_base_bytes: int = 0
    #: P5: ``K*16*A_max`` ADDITIONAL device bytes charged for the lease
    #: retention (on top of the one in-flight coords array already priced by
    #: ``device_live_bytes``). Never zero for an admitted pool: K=1 keeps one
    #: array for the whole run and two momentarily during a replacement.
    coords_retained_bytes: int = 0
    #: P5: K BEFORE the VRAM refund (diagnostic: shows a deterministic refund).
    slots_before_vram_refund: int = 0
    #: P5: the K actually admitted after the refund. ``0`` on a refusal that
    #: happened before K was known (never a fabricated value).
    admitted_slots: int = 0
    vram_free_bytes: int | None = None
    owner_pid: int | None = None
    owner_identity: dict = field(default_factory=dict)
    preflight: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    #: Owner-child startup split reported in the ready message (host wall).
    owner_startup: dict = field(default_factory=dict)
    _ctx: Any = None
    _proc: Any = None
    _queues: list = field(default_factory=list)
    _segments: list = field(default_factory=list)
    _payload: dict | None = None
    _client: _Client | None = None
    _stats_view: Any = None
    _shape_view: Any = None
    _owner_profile: dict | None = None
    _owner_shape: dict | None = None
    closed: bool = False

    def client_payload(self) -> dict | None:
        return self._payload if self.enabled else None

    def owner_profile(self) -> dict:
        """Owner-side counter aggregate (available=False when unreadable).

        Read from the fixed shared counter segment; stable before and after
        :meth:`close` (the segment is snapshotted before it is unlinked).
        """
        if self._owner_profile is not None:
            return dict(self._owner_profile)
        return read_owner_stats(self._stats_view)

    def owner_shape(self) -> dict:
        """Bounded pool-shape attribution table (available=False if unread).

        Same durability rule as :meth:`owner_profile`: read from the fixed
        segment live, or from the snapshot taken before it was unlinked.
        """
        if self._owner_shape is not None:
            return dict(self._owner_shape)
        return read_owner_shape(self._shape_view)

    def diagnostics(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "reason": self.reason,
            "experimental": True,
            "parity": PARITY_LABEL,
            "scope": SCOPE_LABEL,
            "owner_pid": self.owner_pid,
            "owner_identity": dict(self.owner_identity),
            "slots": int(self.slots),
            "slot_bytes": int(self.slot_bytes),
            "staging_bytes": int(self.staging_bytes),
            "owner_temp_bytes": int(self.owner_temp_bytes),
            "shared_bytes": int(self.shared_bytes),
            "owner_baseline_bytes": int(self.owner_baseline_bytes),
            "coexisting_bytes": int(self.coexisting_bytes),
            "candidate_shared_bytes": int(self.candidate_shared_bytes),
            "device_bound_bytes": int(self.device_bound_bytes),
            "device_bound_base_bytes": int(self.device_bound_base_bytes),
            "coords_retained_bytes": int(self.coords_retained_bytes),
            "slots_before_vram_refund": int(self.slots_before_vram_refund),
            "admitted_slots": int(self.admitted_slots),
            "vram_free_bytes": self.vram_free_bytes,
            "workers": int(self.workers),
            "preflight": {
                k: v for k, v in (self.preflight or {}).items()
                if k in ("ok", "reason", "baseline_peak_bytes", "baseline_counter",
                         "phases")
            },
            "timings": dict(self.timings),
            "owner_startup": dict(self.owner_startup or {}),
            "profiling": {
                "available": bool(self._stats_view is not None),
                "source": "owner_shared_counters",
                "clock_host": "host_perf_counter",
                "clock_device": "cuda_event",
                "segment_bytes": int(OWNER_STATS_BYTES),
                "vram_sampling": {
                    "schema": "zegrid-owner-vram-telemetry-p6",
                    "cadence_requests": int(OWNER_VRAM_SAMPLE_EVERY),
                    "label": "sparse_gauge_sampled_not_peak",
                    "probes": ["memGetInfo_free_total",
                               "default_pool_used_total"],
                    "synchronizations_added": 0,
                },
                #: P7: bounded PASSIVE shape attribution of pool growth. It is
                #: a correlation with the served request, never a proven cause.
                "pool_shape": {
                    "schema": "zegrid-owner-pool-shape-p7",
                    "cadence": "every_served_request",
                    "probes": ["default_pool_total_bytes"],
                    "memgetinfo_used": False,
                    "synchronizations_added": 0,
                    "event_capacity": int(OWNER_SHAPE_EVENTS),
                    "area_bins": int(SHAPE_AREA_BINS),
                    "area_boundary_source": (
                        "fractions_of_payload_max_area_px"),
                    "threshold_bytes": int(SHAPE_GROWTH_MIN_BYTES),
                    "segment_bytes": int(OWNER_SHAPE_BYTES),
                    "label": "correlated_request_not_proven_allocation",
                },
                #: P8: owner-side pool-retention GUARD (the first active policy
                #: in this module). It compares the pool's TOTAL reservation plus
                #: one upcoming request against the EXACT admitted device bound
                #: and fails closed when it cannot prove that envelope.
                "pool_reclaim": {
                    "schema": "zegrid-owner-pool-reclaim-p8",
                    "policy": "trim_unused_pool_blocks_at_inter_request_"
                              "boundary",
                    "guard": "reserved_total(used+cached)+one_request<=bound",
                    "bound_source": "admitted_device_bound_bytes",
                    "probes": ["default_pool_used_bytes",
                               "default_pool_total_bytes"],
                    "memgetinfo_used": False,
                    "per_request_probes_synchronize": False,
                    "release_call": "free_all_blocks",
                    "release_may_synchronize": True,
                    "frees_live_arrays": False,
                    "cached_floor_bytes": int(RECLAIM_CACHED_FLOOR_BYTES),
                    "peak_factor": int(RECLAIM_REQUEST_PEAK_FACTOR),
                    "min_requests_between": int(RECLAIM_MIN_REQUESTS_BETWEEN),
                    "min_drop_bytes": int(RECLAIM_MIN_DROP_BYTES),
                    "max_ineffective": int(RECLAIM_MAX_INEFFECTIVE),
                    "backoff_max": int(RECLAIM_BACKOFF_MAX),
                    "fail_closed_reasons": sorted(_RECLAIM_FAIL_CODES),
                    "states": dict(_RECLAIM_STATE_NAMES),
                    "custom_allocator": (
                        "the guard can only measure the DEFAULT CuPy pool; a "
                        "custom allocator leaves it inert (explicit state) and "
                        "is detected/refused only when the pool reports no "
                        "LIVE bytes while a lease is provably held"),
                },
                "overhead": (
                    "one fixed bounded shared counter array for the whole run "
                    f"(OWNER_STATS_BYTES = {OWNER_STATS_BYTES} B) plus one fixed "
                    f"shape table (OWNER_SHAPE_BYTES = {OWNER_SHAPE_BYTES} B); 3 "
                    "CUDA event records + 2 elapsed_time per request; ONE "
                    "cheap default-pool ``total_bytes()`` counter read per "
                    "served request (allocator bookkeeping only, no memGetInfo, "
                    "no allocation, no synchronization); ONE sparse "
                    "allocator/driver counter read every "
                    "OWNER_VRAM_SAMPLE_EVERY requests (+2 around the run); the "
                    "P8 guard adds two allocator counter reads per served "
                    "request (sync-free) and at most one ``free_all_blocks()`` "
                    "per ``min_requests_between`` served requests (a "
                    "cudaFree-class call that MAY synchronize, measured in the "
                    "reclaim seconds); ZERO added synchronizations for the "
                    "counter reads and no per-request log line"
                ),
            },
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self._payload is not None and self._payload.get("stop") is not None:
                self._payload["stop"].set()
            if self._payload is not None and self._payload.get("req_q") is not None:
                try:
                    self._payload["req_q"].put(-1)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        proc = self._proc
        if proc is not None:
            try:
                proc.join(OWNER_JOIN_S)
            except Exception:  # noqa: BLE001
                pass
            if proc.is_alive():
                try:
                    proc.terminate()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    proc.join(1.0)
                except Exception:  # noqa: BLE001
                    pass
        # Snapshot the owner counters BEFORE the segment is closed/unlinked. A
        # missing region degrades to available=False, never to a fake zero.
        try:
            if self._stats_view is not None:
                self._owner_profile = read_owner_stats(self._stats_view)
                self._stats_view = None
        except Exception:  # noqa: BLE001
            self._owner_profile = None
        # P7: snapshot the fixed shape table for the same reason.
        try:
            if self._shape_view is not None:
                self._owner_shape = read_owner_shape(self._shape_view)
                self._shape_view = None
        except Exception:  # noqa: BLE001
            self._owner_shape = None
        try:
            init_client(None)
        except Exception:  # noqa: BLE001
            pass
        for q in self._queues:
            try:
                q.close()
                q.join_thread()
            except Exception:  # noqa: BLE001
                pass
        for seg in self._segments:
            try:
                seg.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                seg.unlink()
            except Exception:  # noqa: BLE001
                pass
        self._segments = []


# ---------------------------------------------------------------- activation
def plan_slots(*, baseline_bytes, slot_bytes, staging_bytes, owner_temp_bytes,
               workers, budget_bytes, reservations,
               coexisting_bytes=0) -> tuple[int, int]:
    """PURE admission: largest slot count ``K`` that fits the trusted budget.

    Cost = owner baseline (measured true peak + margin) + K·(slot + worker
    staging) + ONE owner-private D2H temporary, plus the top-K pair reservations.
    ``coexisting_bytes`` (default 0) is a caller-proven region that stays
    resident for the WHOLE pool (e.g. the mmapped reference planes): it is
    charged ONCE, and only when the caller can prove the coexistence, so the
    default keeps every existing caller byte-identical.

    Returns ``(K, shared_bytes)``; ``(0, 0)`` means "does not fit".
    """
    for k in range(int(workers), 0, -1):
        candidate = (
            int(baseline_bytes)
            + k * (int(slot_bytes) + int(staging_bytes))
            + int(owner_temp_bytes)
            + max(0, int(coexisting_bytes))
        )
        if candidate + _topk_sum(reservations, k) <= int(budget_bytes):
            return k, candidate
    return 0, 0


def plan_vram_refund(*, chosen, vram_free, device_bound_base,
                     per_slot_coords_bytes,
                     headroom_bytes=VRAM_HEADROOM_BYTES) -> tuple[int, int, int]:
    """Lower K until the LEASE retention fits the device; deterministic.

    Retention is ``K * 16*A_max``, NOT ``(K-1)``: every admitted slot keeps one
    coords array for as long as the pool lives (the entry survives between
    leases and is only replaced when that slot is leased again), and during a
    replacement the NEW array is allocated while the old block may still be held
    by CuPy's memory pool -- so the device peak is one array above the retained
    set. ``device_live_bytes`` already prices exactly ONE coords array (the
    in-flight ``d_coords``); the additive term is therefore the retained set of
    at most ``K`` arrays, which is ``K * 16*A_max`` at every K, including K=1.

    ``chosen`` comes from the host budget (:func:`plan_slots`); this ONLY refunds
    device over-commit, it never raises K and never lowers the headroom.

    Returns ``(K, retained_bytes, device_bound_bytes)``. ``K == 0`` means even one
    slot (base + one retained array) does not fit, which is the caller's
    ``vram_insufficient`` refusal (CPU fallback, never an over-commit).
    """
    k = int(chosen)
    base = int(device_bound_base)
    per_slot = max(0, int(per_slot_coords_bytes))
    if k <= 0:
        return 0, 0, base
    if vram_free is None:
        return 0, 0, base
    free = int(vram_free)
    while k > 0:
        retained = k * per_slot
        bound = base + retained
        if free >= bound + int(headroom_bytes):
            return k, retained, bound
        k -= 1
    return 0, 0, base


def _topk_sum(values, k: int) -> int:
    if not values:
        return 0
    ordered = sorted((int(v) for v in values), reverse=True)
    return int(sum(ordered[:max(1, int(k))]))


def activate(*, requested, eligible_device, expected_uuid, expected_pci,
             task_shapes, workers, budget_bytes, reservations, emit=None,
             coexisting_bytes=0) -> GpuOwnerHandle:
    """Decide, admit, spawn and hand back the owner handle (or a refusal).

    A refusal is a normal result (``enabled=False`` + ``reason``); the caller then
    runs the historical CPU pairs path unchanged.

    ``coexisting_bytes`` (default 0) is passed through to :func:`plan_slots`: a
    caller that can prove a region stays resident during the pool must charge it.
    """
    t_start = time.perf_counter()
    req = plan_requirements(task_shapes)
    _coexisting = max(0, int(coexisting_bytes or 0))
    # Phase marks (host wall). END timestamps of the sequential decide phases, so
    # a refusal at ANY point publishes the same shape of timing block.
    marks: dict[str, float] = {}
    _t_alloc = _t_spawn = _t_ready = None

    def _phase_timings() -> dict:
        """Decide-phase durations: plan / preflight / admission / alloc / spawn /
        ready. Only measured phases appear; ``decide_s`` is always the total."""
        out: dict[str, object] = {"decide_s": time.perf_counter() - t_start,
                                  "clock": "host_perf_counter"}
        prev = t_start
        for key in ("plan_s", "preflight_s", "admission_s", "alloc_s",
                    "spawn_s", "ready_s"):
            t = marks.get(key)
            if t is not None:
                out[key] = t - prev
                prev = t
        out["phases_measured"] = sorted(k for k in marks if k != "plan_s")
        # Startup as the caller experiences it: preflight child + alloc/spawn/
        # ready. None unless every piece was actually measured.
        if all(k in marks for k in ("plan_s", "preflight_s", "admission_s",
                                    "ready_s")):
            out["startup_s"] = (
                (marks["preflight_s"] - marks["plan_s"])
                + (marks["ready_s"] - marks["admission_s"])
            )
        else:
            out["startup_s"] = None
        return out

    def _refuse(reason: str, **extra) -> GpuOwnerHandle:
        # A refusal AFTER the preflight still ends the admission phase: close the
        # mark so the published split stays truthful (no invented duration).
        if "preflight_s" in marks and "admission_s" not in marks:
            marks["admission_s"] = time.perf_counter()
        handle = GpuOwnerHandle(enabled=False, reason=reason,
                                workers=int(workers or 1), slots=0,
                                slot_bytes=int(req["slot_bytes"]),
                                staging_bytes=int(req["staging_bytes"]),
                                coexisting_bytes=int(_coexisting),
                                timings=_phase_timings())
        for k, v in extra.items():
            setattr(handle, k, v)
        return handle

    if not requested:
        return _refuse("gpu_not_requested")
    if not eligible_device:
        return _refuse("device_not_verified")
    if int(workers or 0) < 1 or req["tasks"] == 0:
        return _refuse("no_pair_tasks")
    if budget_bytes is None:
        return _refuse("pairs_budget_unknown")
    if reservations is None:
        # Without the per-pair reservations the concurrent worker peak cannot be
        # priced: refuse rather than under-count the budget.
        return _refuse("pairs_reservations_unknown")
    marks["plan_s"] = time.perf_counter()

    try:
        ctx = _get_context()
    except Exception as exc:  # noqa: BLE001
        return _refuse(f"spawn_unavailable:{type(exc).__name__}")
    try:
        from zemosaic.core.zegrid import parallel as zpar  # noqa: PLC0415

        if zpar._parent_is_daemonic():
            return _refuse("daemonic_parent")
    except Exception:  # noqa: BLE001
        pass

    pre = preflight_owner(ctx)
    marks["preflight_s"] = time.perf_counter()
    if not pre.get("ok"):
        return _refuse(str(pre.get("reason") or "preflight_failed"), preflight=pre)
    device = pre.get("device") or {}
    if not device.get("available"):
        return _refuse(str(device.get("reason") or "device_unavailable"), preflight=pre)

    # ---- identity (the M1 selection must equal the preflight device) ----
    got_uuid = device.get("uuid")
    got_pci = device.get("pci_bus_id")
    if expected_uuid:
        if got_uuid != expected_uuid:
            return _refuse("device_identity_mismatch", preflight=pre)
    elif expected_pci and got_pci != expected_pci:
        return _refuse("device_identity_mismatch", preflight=pre)
    if device.get("current_device_after") not in (0, None):
        return _refuse("selected_device_not_executable", preflight=pre)

    # ---- VRAM bound (base: no lease retention yet, K is not known) ----
    vram_free = device.get("vram_free_bytes")
    device_bound_base = (
        int(req["device_live_bytes"]) * DEVICE_LIVE_FACTOR
        + DEVICE_FIXED_OVERHEAD_BYTES
    )
    if vram_free is None or int(vram_free) < device_bound_base + VRAM_HEADROOM_BYTES:
        return _refuse("vram_insufficient", preflight=pre,
                       device_bound_bytes=int(device_bound_base),
                       device_bound_base_bytes=int(device_bound_base),
                       vram_free_bytes=vram_free)

    # ---- host budget: TRUE measured peak + slots + staging + owner temp ----
    baseline_peak = pre.get("baseline_peak_bytes")
    if not baseline_peak:
        return _refuse("baseline_counter_unavailable", preflight=pre)
    baseline = int(baseline_peak) + OWNER_BASELINE_MARGIN_BYTES
    owner_temp = int(req["owner_temp_bytes"])
    workers = int(workers)
    chosen, shared = plan_slots(
        baseline_bytes=baseline,
        slot_bytes=int(req["slot_bytes"]),
        staging_bytes=int(req["staging_bytes"]),
        owner_temp_bytes=owner_temp,
        workers=workers,
        budget_bytes=int(budget_bytes),
        reservations=reservations,
        coexisting_bytes=int(_coexisting),
    )
    if chosen <= 0:
        # F4: publish the honest K=1 cost that did not fit so the WARN answers
        # "how far over budget were we" without changing shared_bytes
        # semantics (a refused handle still has shared_bytes = 0).
        candidate_k1 = (
            int(baseline)
            + (int(req["slot_bytes"]) + int(req["staging_bytes"]))
            + int(owner_temp)
            + int(_coexisting)
        )
        return _refuse("pairs_budget_insufficient", preflight=pre,
                       owner_baseline_bytes=baseline,
                       candidate_shared_bytes=int(candidate_k1),
                       device_bound_bytes=int(device_bound_base),
                       device_bound_base_bytes=int(device_bound_base),
                       vram_free_bytes=vram_free)

    # ---- P5: the coords lease retains K*16*A_max of DEVICE memory ----
    # Every admitted slot keeps one coords array (plus one more in flight during a
    # replacement), so the ADDITIVE term is K arrays, not K-1: at K=1 the pool
    # still holds one array. A base bound that does not also fit that one array
    # is refused (CPU fallback), never over-committed.
    per_slot_coords = int(req.get("coords_retained_per_slot_bytes") or 0)
    slots_before_refund = int(chosen)
    _lease_terms: dict = {
        "device_bound_base_bytes": int(device_bound_base),
        "slots_before_vram_refund": int(slots_before_refund),
        "admitted_slots": 0,
        "coords_retained_bytes": 0,
        "device_bound_bytes": int(device_bound_base),
    }
    refunded_k, coords_retained, device_bound = plan_vram_refund(
        chosen=int(chosen),
        vram_free=vram_free,
        device_bound_base=int(device_bound_base),
        per_slot_coords_bytes=per_slot_coords,
    )
    if refunded_k <= 0:
        return _refuse("vram_insufficient", preflight=pre,
                       owner_baseline_bytes=baseline,
                       device_bound_bytes=int(device_bound),
                       device_bound_base_bytes=int(device_bound_base),
                       coords_retained_bytes=0,
                       slots_before_vram_refund=int(chosen),
                       vram_free_bytes=vram_free)
    if refunded_k != int(chosen):
        # HOST reservation must describe the FINAL K, not the pre-refund one.
        # Monotone in K, so this recomputation returns exactly ``refunded_k``.
        recomputed_k, shared = plan_slots(
            baseline_bytes=baseline,
            slot_bytes=int(req["slot_bytes"]),
            staging_bytes=int(req["staging_bytes"]),
            owner_temp_bytes=owner_temp,
            workers=int(refunded_k),
            budget_bytes=int(budget_bytes),
            reservations=reservations,
            coexisting_bytes=int(_coexisting),
        )
        if recomputed_k != int(refunded_k):
            return _refuse("pairs_budget_insufficient", preflight=pre,
                           owner_baseline_bytes=baseline,
                           device_bound_bytes=int(device_bound),
                           device_bound_base_bytes=int(device_bound_base),
                           coords_retained_bytes=int(coords_retained),
                           vram_free_bytes=vram_free)
    chosen = int(refunded_k)
    _lease_terms.update({
        "admitted_slots": int(chosen),
        "coords_retained_bytes": int(coords_retained),
        "device_bound_bytes": int(device_bound),
    })

    marks["admission_s"] = time.perf_counter()
    # ---- allocate the parent-owned slots (single cleanup funnel) ----
    slots = int(chosen)
    token = f"{__import__('os').getpid()}_{int(time.time() * 1000) % 1000000}_{slots}"
    created: dict = {"segments": [], "queues": [], "proc": None}
    payload = None
    identity: dict = {}
    try:
        for suffix, size in (
            ("meta", slots * _META_LEN * _META_BYTES),
            ("src", slots * req["max_src_px"] * 8),
            ("coords", slots * 2 * req["max_area_px"] * 8),
            ("out", slots * req["max_area_px"] * 8),
            ("ctl", _CTL_LEN * _META_BYTES),
            ("stats", int(OWNER_STATS_BYTES)),
            # P7: FIXED pool-shape table (top-K events + area classes). A real
            # allocation but ~0.9 KiB, covered by OWNER_BASELINE_MARGIN_BYTES:
            # it adds no admission term and cannot change K/shared_bytes.
            ("shape", int(OWNER_SHAPE_BYTES)),
        ):
            seg = _shm.SharedMemory(name=f"{_SHM_PREFIX}_{suffix}_{token}",
                                    create=True, size=size)
            created["segments"].append(seg)
        (meta_seg, src_seg, coords_seg, out_seg, ctl_seg,
         stats_seg, shape_seg) = created["segments"]
        # live view of the (parent-side) profiling counters; the owner child maps
        # the same segment. Fixed size: it can never grow with the request count.
        _stats_view = np.ndarray((OWNER_STATS_WORDS,), dtype=np.float64,
                                 buffer=stats_seg.buf)
        #: P7: fixed shape table view (bounded events + area classes).
        _shape_view = np.ndarray((OWNER_SHAPE_WORDS,), dtype=np.float64,
                                 buffer=shape_seg.buf)

        ev_req = [ctx.Event() for _ in range(slots)]
        ev_done = [ctx.Event() for _ in range(slots)]
        free_q = ctx.Queue()
        created["queues"].append(free_q)
        req_q = ctx.Queue()
        created["queues"].append(req_q)
        stop = ctx.Event()
        ready = ctx.Queue()
        created["queues"].append(ready)
        for i in range(slots):
            free_q.put(i)

        payload = {
            "slots": slots,
            "max_src_px": int(req["max_src_px"]),
            "max_area_px": int(req["max_area_px"]),
            #: P8: the EXACT device bound this handle was admitted with, so the
            #: owner's guard cannot drift from the admission model. Absent in an
            #: older payload, in which case the owner recomputes the same formula
            #: and publishes ``bound_source='recomputed'``.
            "device_bound_bytes": int(device_bound),
            "meta_name": meta_seg.name,
            "src_name": src_seg.name,
            "coords_name": coords_seg.name,
            "out_name": out_seg.name,
            "ctl_name": ctl_seg.name,
            "stats_name": stats_seg.name,
            "shape_name": shape_seg.name,
            "ev_req": ev_req,
            "ev_done": ev_done,
            "free_q": free_q,
            "req_q": req_q,
            "stop": stop,
        }
        expected = {"uuid": expected_uuid, "pci_bus_id": expected_pci}
        proc = ctx.Process(target=_owner_main, args=(payload, expected, ready),
                           daemon=False)
        created["proc"] = proc
        marks["alloc_s"] = time.perf_counter()
        proc.start()
        marks["spawn_s"] = time.perf_counter()
    except Exception as exc:  # noqa: BLE001 - one funnel, no orphan
        reason = (
            f"owner_spawn_failed:{type(exc).__name__}"
            if created["segments"] and payload is not None
            else f"shm_primitives_unavailable:{type(exc).__name__}"
        )
        _cleanup_created(created)
        return _refuse(reason, preflight=pre, **_lease_terms)

    ready_payload = None
    try:
        ready_payload = ready.get(timeout=READY_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001
        ready_payload = {"ok": False,
                         "reason": f"owner_ready_timeout:{type(exc).__name__}"}
    marks["ready_s"] = time.perf_counter()
    if not ready_payload or not ready_payload.get("ok"):
        # F1: the owner ALWAYS reports its identity, including on a refusal.
        # Preserve the bounded identity/pid on the refused handle so the gauge
        # WARN can explain `owner_identity_mismatch` instead of printing
        # device=None. Nothing else about the refusal/cleanup changes; an
        # absent/non-dict identity yields the historical empty default.
        _failed_identity = None
        if isinstance(ready_payload, dict):
            _failed_identity = ready_payload.get("identity")
        failed_identity = (
            dict(_failed_identity) if isinstance(_failed_identity, dict) else {}
        )
        reason = (ready_payload or {}).get("reason") or "owner_ready_timeout"
        _failed_startup = None
        if isinstance(ready_payload, dict):
            _failed_startup = ready_payload.get("startup")
        handle = _refuse(
            str(reason), preflight=pre,
            owner_identity=failed_identity,
            owner_pid=failed_identity.get("pid"),
            owner_startup=(
                dict(_failed_startup) if isinstance(_failed_startup, dict) else {}
            ),
            **_lease_terms,
        )
        handle._proc = created["proc"]
        handle._queues = list(created["queues"])
        handle._segments = list(created["segments"])
        handle._stats_view = _stats_view
        handle.close()
        return handle
    identity = dict(ready_payload.get("identity") or {})
    try:
        ready.close()
    except Exception:  # noqa: BLE001
        pass
    created["queues"] = [free_q, req_q]

    handle = GpuOwnerHandle(
        enabled=True,
        reason=None,
        slots=slots,
        slot_bytes=int(req["slot_bytes"]),
        shared_bytes=int(shared),
        staging_bytes=int(req["staging_bytes"]),
        owner_temp_bytes=int(req["owner_temp_bytes"]),
        workers=int(slots),
        owner_baseline_bytes=int(baseline),
        coexisting_bytes=int(_coexisting),
        device_bound_bytes=int(device_bound),
        device_bound_base_bytes=int(device_bound_base),
        coords_retained_bytes=int(coords_retained),
        slots_before_vram_refund=int(slots_before_refund),
        admitted_slots=int(slots),
        vram_free_bytes=int(vram_free) if vram_free is not None else None,
        owner_pid=identity.get("pid"),
        owner_identity=identity,
        preflight=pre,
        timings=_phase_timings(),
        owner_startup=(
            dict(ready_payload.get("startup") or {})
            if isinstance(ready_payload.get("startup"), dict) else {}
        ),
        _ctx=ctx,
        _proc=proc,
        _queues=list(created["queues"]),
        _segments=list(created["segments"]),
        _payload=payload,
        _stats_view=_stats_view,
        _shape_view=_shape_view,
    )
    return handle
