"""ZM-MEMORY-CONTRACT-V3 — mechanism-based dense mapped-cache memory policy.

Status: **beta prototype / unqualified**. Two distinct roles, deliberately kept
apart:

1. **Offline evaluation** (``tools/memory_v3/replay_ngc7023.py``) — the NGC7023
   evidence, the 9-cell comparison, the population forecast and the
   tile/prefetch sensitivity. That is the *evidence*, not a decision.
2. **Runtime residency policy** (``RUNTIME_POLICY_V3``, activated on beta) — one
   narrow, guarded contribution used by the actual per-cell planner: the
   file-backed dense-cache residency charge is bounded by the number of frames
   the provider keeps **simultaneously mapped**, instead of by the total frame
   count. Everything else in the wired bound is left exactly as it was.

What the runtime policy does NOT do: it does not touch the worker reservation,
the consumer workspace, the rejection/output planes, the device (VRAM) estimate,
the tile-ladder ceiling or any threshold margin. It cannot enlarge a tile (see
the non-growth guard in ``percell_tile.build_percell_plan``), it never lowers a
worker or device protection, and it falls back to the historical full-span
charge for any unsupported configuration.

The mechanism, from the real provider code (``file_provider.py`` +
``fd_limits.py``):

* one aligned cache frame = 2 files (RGB float32 + support bool);
* a provider holds at most ``DEFAULT_MAX_OPEN_CACHE_FILES = 64`` files = 32
  frames mapped at once, evicting LRU and reopening on demand;
* unmapping a file drops its pages from the process working set, so the process
  **resident** file-backed bytes are bounded by the mapped span
  ``min(N, cap_frames) x H x W x (4C+1)`` — never by ``N x H x W x (4C+1)``;
* the mapping is read-only: untouched pages are neither resident nor committed,
  and touched pages are clean and reclaimable at any time (the OS file cache is
  system-wide and reclaimable, not process RSS).

Explicit non-claims
-------------------
* The policy is **provisional**: one host, one instrumented run (NGC7023,
  N=527, 14 workers, dense, GPU). No ACCEPT is produced here;
  :func:`host_decision` returns ``UNKNOWN`` unless the accounting is complete,
  and ``REFUSE`` when the conservative reference cannot fit.
* Windows ``Private Bytes`` is the **commit** domain: its own channel, never
  added to USS/RSS, never called physical RAM.
* No RSS/USS observation is converted into a coefficient, and a single
  population sample never discounts a per-worker or per-cell term.

Accounting domains (closed vocabulary)
--------------------------------------
``private_anonymous``      owned heap (baseline, workspace, rejection, outputs,
                           prepared prefetch slots)
``file_backed_virtual``    mapped-but-not-resident address span (read-only cache)
``file_backed_resident``   clean file-backed pages faulted by active tile reads
``private_commit``         OS commit charge (Windows Private Bytes); separate
``device_vram``            device memory; NOT modelled here (UNKNOWN)

See ``docs/qualification/memory-v3-offline-20261206/PROPOSAL.md`` for the
numerical evidence and the residual unknowns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass

from . import memory_contract_v1 as _v1
from . import memory_contract_v2 as _v2

__all__ = [
    "SCHEMA",
    "MODEL_VERSION",
    "PAGE_BYTES",
    "TILE_PREFETCH_OVERHEAD_BYTES",
    "DOMAIN_PRIVATE_ANON",
    "DOMAIN_FILE_BACKED_VIRTUAL",
    "DOMAIN_FILE_BACKED_RESIDENT",
    "DOMAIN_PRIVATE_COMMIT",
    "DOMAIN_DEVICE_VRAM",
    "DOMAINS",
    "MODE_REQUIRED_TOUCHED",
    "MODE_OBSERVED_RETENTION",
    "MODE_MAPPED_SPAN",
    "MODE_FULL_SPAN",
    "MODES",
    "QUAL_MECHANISM",
    "QUAL_OBSERVED",
    "QUAL_PROVISIONAL",
    "QUAL_REFERENCE",
    "QUAL_UNKNOWN",
    "DECISION_UNKNOWN",
    "DECISION_REFUSE",
    "DenseGeometry",
    "DomainTotals",
    "DenseSpans",
    "PhaseGraph",
    "CandidateForecast",
    "WindowsPopulationForecast",
    "dense_spans",
    "tile_window_ranges",
    "window_faulted_pages",
    "private_inventory",
    "phase_graph",
    "candidate_forecast",
    "conservative_reference",
    "host_decision",
    "device_decision",
    "windows_forecast",
    "quantile_nearest_rank",
    "conditional_worker_forecast",
    "tile_sensitivity",
    "fingerprint",
    # runtime residency policy (activated on beta)
    "RUNTIME_POLICY_SCHEMA",
    "RUNTIME_POLICY_V3",
    "RUNTIME_POLICY_HISTORICAL",
    "ResidencyPolicyDecision",
    "platform_token",
    "provider_mapped_frame_cap",
    "select_dense_residency",
    "owned_raw_frame_copies_bytes",
    "log_policy_decision",
    "reset_policy_log",
]

SCHEMA = "zemosaic-memory-contract-v3"
MODEL_VERSION = "v3"

#: OS page granularity used for the touched-footprint bound. Windows x86-64 and
#: Linux both use 4 KiB pages; a host with 16 KiB pages (Apple silicon, some
#: aarch64) would fault up to 4x more per strided row segment and MUST NOT use
#: this page constant silently (see ``page_bytes`` on the geometry).
PAGE_BYTES = 4096

#: Fixed per-slot overhead charged by the canonical streaming prefetch queue for
#: queue entry, ndarray headers and thread bookkeeping. Verified against the
#: recorded ``tile_prefetch.slot_bytes`` (116_830_476 B for 527x130x130x13).
TILE_PREFETCH_OVERHEAD_BYTES = 1024 * 1024

DOMAIN_PRIVATE_ANON = "private_anonymous"
DOMAIN_FILE_BACKED_VIRTUAL = "file_backed_virtual_span"
DOMAIN_FILE_BACKED_RESIDENT = "file_backed_resident_touched"
DOMAIN_PRIVATE_COMMIT = "private_commit_bytes"
DOMAIN_DEVICE_VRAM = "device_vram_bytes"

DOMAINS = (
    DOMAIN_PRIVATE_ANON,
    DOMAIN_FILE_BACKED_VIRTUAL,
    DOMAIN_FILE_BACKED_RESIDENT,
    DOMAIN_PRIVATE_COMMIT,
    DOMAIN_DEVICE_VRAM,
)

#: Minimum instantaneous requirement: clean file-backed pages are assumed
#: evictable at will (they are read-only and backed by the cache file), so only
#: the actively mapped frames' active-window pages are charged.
MODE_REQUIRED_TOUCHED = "required-touched"
#: What the process actually showed on this host/run: resident growth accumulates
#: because nothing pressured the OS into reclaiming. Observed, not a bound.
MODE_OBSERVED_RETENTION = "observed-retention"
#: No-reclaim reading: the whole aligned cache span is addressable at once. This
#: is an address-space statement, never a resident or commit requirement, and the
#: provider's mapping cap makes it unreachable as a working-set peak.
#: Resident pages of the frames the provider keeps mapped at once
#: ``min(N, mapped_frame_cap) x area x (4C+1)`` — the *bounded* mapping.
MODE_MAPPED_SPAN = "mapped-span"
#: The historical no-reclaim reading: the whole cache span is charged as if every
#: frame were resident at once. This is an address-space statement, and the
#: provider's mapping cap makes it unreachable as a working-set peak; it is kept
#: only to reconcile with the conservative V1/V2 reference.
MODE_FULL_SPAN = "full-span-no-reclaim"
MODES = (
    MODE_REQUIRED_TOUCHED,
    MODE_OBSERVED_RETENTION,
    MODE_MAPPED_SPAN,
    MODE_FULL_SPAN,
)

QUAL_MECHANISM = "mechanism-derived"
QUAL_OBSERVED = "observed-this-run"
QUAL_PROVISIONAL = "provisional-domain-limited"
QUAL_REFERENCE = "conservative-reference"
QUAL_UNKNOWN = "residual-unknown"

DECISION_UNKNOWN = "UNKNOWN"
DECISION_REFUSE = "REFUSE"

_MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DenseGeometry:
    """Exact per-cell descriptor plus the provider's mapping policy.

    ``halo_px`` is the FOOTPRINT-TAPER halo (9 px, wired constant), not the
    ZeGrid grid halo (8 px) which controls patch geometry/contributor
    membership. Mixing the two silently changes the tile workspace by ~61 MB for
    a 527-frame cell, so it is named explicitly here.
    """

    n_contributors: int
    patch_hw: tuple[int, int]
    tile_px: int = 112
    channels: int = 3
    halo_px: int = 9
    page_bytes: int = PAGE_BYTES
    #: Slots the consumer holds for the CURRENT cell (the canonical streaming
    #: queue is capacity-1, so one slot is live while another is prepared).
    intra_cell_slots: int = 1
    #: Producer owners that coexist with the consumer across cells. V2's
    #: ``prefetch_slots``. Inter-cell prefetch OFF == 0 (the evidenced run).
    inter_cell_slots: int = 0
    max_open_cache_files: int = 64
    files_per_frame: int = 2
    platform: str = _v2.PLATFORM_WINDOWS

    def __post_init__(self) -> None:
        for name in ("n_contributors", "tile_px", "channels", "halo_px",
                     "page_bytes", "intra_cell_slots", "inter_cell_slots",
                     "max_open_cache_files",
                     "files_per_frame"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be a plain int, got {value!r}")
            if value < (0 if name in ("halo_px", "inter_cell_slots") else 1):
                raise ValueError(f"{name} out of range: {value}")
        if not isinstance(self.patch_hw, (tuple, list)) or len(self.patch_hw) != 2:
            raise ValueError(f"patch_hw must be (h, w), got {self.patch_hw!r}")
        h, w = self.patch_hw
        for label, v in (("patch_hw[0]", h), ("patch_hw[1]", w)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{label} must be a positive int, got {v!r}")
        object.__setattr__(self, "patch_hw", (int(h), int(w)))
        if self.platform not in _v2.PLATFORMS:
            raise ValueError(f"unknown platform {self.platform!r}")
        if self.page_bytes & (self.page_bytes - 1):
            raise ValueError("page_bytes must be a power of two")
        if self.files_per_frame < 1:
            raise ValueError("files_per_frame must be >= 1")

    # -- derived ----------------------------------------------------------
    @property
    def patch_area(self) -> int:
        h, w = self.patch_hw
        return h * w

    @property
    def ext_tile_hw(self) -> tuple[int, int]:
        h, w = self.patch_hw
        side = self.tile_px + 2 * self.halo_px
        return (min(h, side), min(w, side))

    @property
    def num_tiles(self) -> int:
        h, w = self.patch_hw
        t = self.tile_px
        return ((h + t - 1) // t) * ((w + t - 1) // t)

    @property
    def aligned_row_bytes(self) -> int:
        """RGB row stride of one aligned cache frame (float32 x channels)."""
        return self.patch_hw[1] * self.channels * 4

    @property
    def aligned_bytes_per_frame(self) -> int:
        """One aligned frame: RGB float32 + support bool (the 4C+1 contract)."""
        return self.patch_area * (self.channels * 4 + 1)

    @property
    def mapped_frame_cap(self) -> int:
        """Steady-state frames the provider keeps mapped (LRU cap, >= 1 frame)."""
        return max(1, self.max_open_cache_files // self.files_per_frame)

    @property
    def charged_frame_cap(self) -> int:
        """Frames actually mapped at the transient peak.

        ``MemmapCanonicalProvider._maps`` opens the next frame pair BEFORE
        ``_evict_until_within_cap`` runs, so the process transiently holds
        ``mapped_frame_cap + 1`` frames. The residency charge uses this, never
        the steady-state cap.
        """
        return self.mapped_frame_cap + 1

    @property
    def platform_known(self) -> bool:
        return self.platform in (_v2.PLATFORM_LINUX, _v2.PLATFORM_WINDOWS)


def _clip(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def tile_window_ranges(geom: DenseGeometry):
    """Yield ``(tile_index, y0, y1, x0, x1)`` for the extended tile windows.

    Tiles are laid out on the patch grid with ``tile_px`` interior steps and the
    footprint-taper halo on all sides, clipped to the patch exactly like
    ``streaming._extended_tile`` / ``canonical_streaming`` do.
    """
    h, w = geom.patch_hw
    t = geom.tile_px
    halo = geom.halo_px
    index = 0
    for ty in range(0, h, t):
        for tx in range(0, w, t):
            y0 = max(0, ty - halo)
            y1 = min(h, ty + t + halo)
            x0 = max(0, tx - halo)
            x1 = min(w, tx + t + halo)
            yield (index, y0, y1, x0, x1)
            index += 1


def window_faulted_pages(
    geom: DenseGeometry,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> dict:
    """Pages of the cache files faulted by ONE tile window of ONE frame.

    The provider copies ``raw[y0:y1, x0:x1]`` out of a per-frame ``.npy``
    memmap, so the access is a *strided run per row*, not a contiguous block.
    Every page that contains at least one accessed byte is resident for the
    duration of the read, therefore the correct footprint is the page-rounded
    union of the per-row segments — not ``rows x row_len`` and not the whole
    frame.

    Returns a dict with per-file page counts and the page-rounded byte total.
    """
    page = geom.page_bytes
    row_stride_rgb = geom.aligned_row_bytes          # (W x C x 4) per row
    row_stride_sup = geom.patch_hw[1] * 1            # (W x 1) support row
    seg_rgb = (x1 - x0) * geom.channels * 4
    seg_sup = (x1 - x0) * 1

    rgb_pages = 0
    sup_pages = 0
    for row in range(y0, y1):
        off = row * row_stride_rgb + x0 * geom.channels * 4
        rgb_pages += (off + seg_rgb - 1) // page - off // page + 1
        off_s = row * row_stride_sup + x0
        sup_pages += (off_s + seg_sup - 1) // page - off_s // page + 1

    return {
        "rows": int(y1 - y0),
        "cols": int(x1 - x0),
        "rgb_pages": int(rgb_pages),
        "support_pages": int(sup_pages),
        "page_bytes": int(page),
        "faulted_bytes": int((rgb_pages + sup_pages) * page),
        "payload_bytes": int((y1 - y0) * ((x1 - x0) * (geom.channels * 4 + 1))),
    }


# ---------------------------------------------------------------------------
# dense span model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DenseSpans:
    """Mechanism-derived span/touched numbers for one cell (one frame set)."""

    geometry: DenseGeometry
    full_span_virtual_bytes: int
    mapped_span_virtual_bytes: int
    mapped_frame_cap: int
    charged_frame_cap: int
    prepared_slot_bytes: int
    max_tile_faulted_bytes: int
    mean_tile_faulted_bytes: int
    max_tile_payload_bytes: int
    cumulative_tile_faulted_bytes: int
    active_tiles: int

    def to_dict(self) -> dict:
        return {
            "n_contributors": self.geometry.n_contributors,
            "patch_hw": list(self.geometry.patch_hw),
            "tile_px": self.geometry.tile_px,
            "halo_px": self.geometry.halo_px,
            "num_tiles": self.geometry.num_tiles,
            "ext_tile_hw": list(self.geometry.ext_tile_hw),
            "page_bytes": self.geometry.page_bytes,
            "full_span_virtual_bytes": self.full_span_virtual_bytes,
            "mapped_span_virtual_bytes": self.mapped_span_virtual_bytes,
            "mapped_frame_cap": self.mapped_frame_cap,
            "charged_frame_cap": self.charged_frame_cap,
            "prepared_slot_bytes": self.prepared_slot_bytes,
            "active_tiles": self.active_tiles,
            "max_tile_faulted_bytes": self.max_tile_faulted_bytes,
            "mean_tile_faulted_bytes": self.mean_tile_faulted_bytes,
            "max_tile_payload_bytes": self.max_tile_payload_bytes,
            "cumulative_tile_faulted_bytes": self.cumulative_tile_faulted_bytes,
            "fault_inflation_ratio": round(
                self.max_tile_faulted_bytes / self.max_tile_payload_bytes, 6
            ) if self.max_tile_payload_bytes else None,
        }


def dense_spans(geom: DenseGeometry) -> DenseSpans:
    """Derive the dense provider's span/touched mechanism from code constants."""
    g = geom if isinstance(geom, DenseGeometry) else DenseGeometry(**geom)
    ext_h, ext_w = g.ext_tile_hw
    slot = g.n_contributors * ext_h * ext_w * (g.channels * 4 + 1)
    slot += TILE_PREFETCH_OVERHEAD_BYTES

    faulted = []
    payload = []
    for _idx, y0, y1, x0, x1 in tile_window_ranges(g):
        w = window_faulted_pages(g, y0, y1, x0, x1)
        faulted.append(w["faulted_bytes"])
        payload.append(w["payload_bytes"])

    mapped_frames = min(g.n_contributors, g.charged_frame_cap)
    return DenseSpans(
        geometry=g,
        full_span_virtual_bytes=g.n_contributors * g.aligned_bytes_per_frame,
        mapped_span_virtual_bytes=mapped_frames * g.aligned_bytes_per_frame,
        mapped_frame_cap=g.mapped_frame_cap,
        charged_frame_cap=mapped_frames,
        prepared_slot_bytes=int(slot),
        max_tile_faulted_bytes=int(max(faulted)),
        mean_tile_faulted_bytes=int(sum(faulted) // len(faulted)),
        max_tile_payload_bytes=int(max(payload)),
        cumulative_tile_faulted_bytes=int(sum(faulted)),
        active_tiles=1 + int(g.intra_cell_slots),
    )


# ---------------------------------------------------------------------------
# private inventory (V1 expressions kept verbatim, relabelled by domain)
# ---------------------------------------------------------------------------

def private_inventory(geom: DenseGeometry) -> dict:
    """Private-anonymous components, using the V1/V2 expressions verbatim.

    Each value is the SAME integer V1/V2 charge for that term (so the two models
    stay traceable and a reviewer can diff them term by term). The only V3
    change is that ``dense_cache_residency`` is moved OUT of the private/owned
    inventory and into the file-backed span model by :func:`dense_spans`.
    """
    g = geom if isinstance(geom, DenseGeometry) else DenseGeometry(**geom)
    n = g.n_contributors
    h, w = g.patch_hw
    c = g.channels
    th, tw = g.ext_tile_hw
    ntiles = g.num_tiles
    area = g.patch_area

    baseline = _v1.PROCESS_BASELINE_BYTES
    workspace = n * th * tw * c * _v1.TILE_WORKSPACE_BYTES_PER_PX_CH_FRAME
    tile_fixed = ntiles * _v1.TILE_FIXED_OVERHEAD_BYTES
    rejection = n * area * c                      # dense in-memory bool plane
    output = area * (c * (4 + 8 + 1 + 8) + 2 * 8 + 8)
    spans = dense_spans(g)
    slots = (1 + int(g.intra_cell_slots)) * spans.prepared_slot_bytes

    return {
        "permanent_base": int(baseline),
        "consumer_workspace": int(workspace),
        "per_tile_term": int(tile_fixed),
        "rejection_plane": int(rejection),
        "output_planes": int(output),
        "prepared_prefetch_slots": int(slots),
        "prepared_slot_bytes_each": int(spans.prepared_slot_bytes),
        "active_slots": int(1 + g.intra_cell_slots),
        "total_private_anon_bytes": int(
            baseline + workspace + tile_fixed + rejection + output + slots
        ),
    }


# ---------------------------------------------------------------------------
# domains + phase graph
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DomainTotals:
    """Bytes per accounting domain. Domains are NEVER summed across."""

    private_anonymous_bytes: int = 0
    file_backed_virtual_bytes: int = 0
    file_backed_resident_bytes: int = 0
    private_commit_bytes: int = 0
    device_vram_bytes: int = 0

    def __post_init__(self) -> None:
        for name in ("private_anonymous_bytes", "file_backed_virtual_bytes",
                     "file_backed_resident_bytes", "private_commit_bytes",
                     "device_vram_bytes"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} must be a non-negative int, got {v!r}")

    def to_dict(self) -> dict:
        return {
            "private_anonymous_bytes": self.private_anonymous_bytes,
            "file_backed_virtual_bytes": self.file_backed_virtual_bytes,
            "file_backed_resident_bytes": self.file_backed_resident_bytes,
            "private_commit_bytes": self.private_commit_bytes,
            "device_vram_bytes": self.device_vram_bytes,
        }

    def host_pressure_bytes(self) -> int:
        """Host RAM pressure = private anon + resident file-backed pages.

        Virtual span and commit are deliberately excluded: a read-only mapping
        is neither resident nor committed, and commit is not physical RAM.
        """
        return self.private_anonymous_bytes + self.file_backed_resident_bytes


@dataclass(frozen=True)
class PhaseGraph:
    """Producer-only / consumer-only / hypothetical coexistence, per domain."""

    producer: DomainTotals
    consumer: DomainTotals
    coexistence: DomainTotals | None
    sequential_peak: DomainTotals
    coexistence_peak: DomainTotals | None
    overlap_rule: str
    qualification: str

    def to_dict(self) -> dict:
        return {
            "producer": self.producer.to_dict(),
            "consumer": self.consumer.to_dict(),
            "coexistence": None if self.coexistence is None else self.coexistence.to_dict(),
            "sequential_peak": self.sequential_peak.to_dict(),
            "coexistence_peak": (
                None if self.coexistence_peak is None else self.coexistence_peak.to_dict()
            ),
            "overlap_rule": self.overlap_rule,
            "qualification": self.qualification,
        }


def _max_totals(a: DomainTotals, b: DomainTotals) -> DomainTotals:
    return DomainTotals(
        private_anonymous_bytes=max(a.private_anonymous_bytes, b.private_anonymous_bytes),
        file_backed_virtual_bytes=max(a.file_backed_virtual_bytes, b.file_backed_virtual_bytes),
        file_backed_resident_bytes=max(
            a.file_backed_resident_bytes, b.file_backed_resident_bytes
        ),
        private_commit_bytes=max(a.private_commit_bytes, b.private_commit_bytes),
        device_vram_bytes=max(a.device_vram_bytes, b.device_vram_bytes),
    )


def _sum_totals(a: DomainTotals, b: DomainTotals) -> DomainTotals:
    return DomainTotals(
        private_anonymous_bytes=a.private_anonymous_bytes + b.private_anonymous_bytes,
        file_backed_virtual_bytes=a.file_backed_virtual_bytes + b.file_backed_virtual_bytes,
        file_backed_resident_bytes=(
            a.file_backed_resident_bytes + b.file_backed_resident_bytes
        ),
        private_commit_bytes=a.private_commit_bytes + b.private_commit_bytes,
        device_vram_bytes=a.device_vram_bytes + b.device_vram_bytes,
    )


def phase_graph(
    geom: DenseGeometry,
    *,
    producer_private_bytes: int = 0,
    producer_resident_bytes: int = 0,
    prefetch_active: bool | None = None,
) -> PhaseGraph:
    """Build the producer/consumer/coexistence graph for one cell.

    ``producer_private_bytes``/``producer_resident_bytes`` are the caller's
    owned cost for the cache-build phase (from a qualified population forecast
    or a conservative reservation). ``None`` producer cost is NOT the same as
    zero and must not be silently substituted: pass the conservative number.

    Disjoint sequential stages aggregate by MAX. Real concurrent owners ADD
    their live shares once. Shared parent baseline is charged ONCE per phase, so
    the caller must not pass a producer figure that already includes the
    consumer baseline twice.
    """
    g = geom if isinstance(geom, DenseGeometry) else DenseGeometry(**geom)
    if producer_private_bytes < 0 or producer_resident_bytes < 0:
        raise ValueError("producer costs must be non-negative")
    spans = dense_spans(g)
    inv = private_inventory(g)

    resident_low = 1 * spans.max_tile_faulted_bytes
    resident_high = spans.active_tiles * spans.mapped_frame_cap * spans.max_tile_faulted_bytes

    consumer = DomainTotals(
        private_anonymous_bytes=inv["total_private_anon_bytes"],
        file_backed_virtual_bytes=spans.mapped_span_virtual_bytes,
        file_backed_resident_bytes=resident_high,
    )
    producer = DomainTotals(
        private_anonymous_bytes=int(producer_private_bytes),
        file_backed_virtual_bytes=spans.mapped_span_virtual_bytes,
        file_backed_resident_bytes=int(producer_resident_bytes),
    )
    sequential = _max_totals(producer, consumer)

    coexists = (
        bool(g.inter_cell_slots) if prefetch_active is None else bool(prefetch_active)
    )
    if coexists:
        # One producer owner is live while the consumer runs: its PRIVATE and
        # RESIDENT shares are added once on top of the consumer phase. The
        # read-only cache mapping is shared, so the virtual span is NOT added
        # twice (max of the two, which are the same span).
        coexistence = DomainTotals(
            private_anonymous_bytes=(
                consumer.private_anonymous_bytes + producer.private_anonymous_bytes
            ),
            file_backed_virtual_bytes=max(
                consumer.file_backed_virtual_bytes, producer.file_backed_virtual_bytes
            ),
            file_backed_resident_bytes=(
                consumer.file_backed_resident_bytes + producer.file_backed_resident_bytes
            ),
        )
        coexistence_peak = coexistence
    else:
        coexistence = None
        coexistence_peak = None

    rule = (
        "inter_cell_slots=0 -> producer and consumer are disjoint sequential "
        "stages, host peak = MAX(producer, consumer) per domain. "
        "inter_cell_slots>=1 -> one producer owner is live during consumption; "
        "its private and resident shares are added ONCE (coexistence = "
        "consumer + producer). Virtual span is never added across owners "
        "(the same read-only mapping is shared)."
    )
    note_qual = QUAL_MECHANISM if coexists is False else QUAL_PROVISIONAL
    return PhaseGraph(
        producer=producer,
        consumer=consumer,
        coexistence=coexistence,
        sequential_peak=sequential,
        coexistence_peak=coexistence_peak,
        overlap_rule=rule,
        qualification=note_qual,
    )


# ---------------------------------------------------------------------------
# candidate forecast vs conservative reference
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateForecast:
    """Provisional mechanism candidate with named modes and explicit unknowns."""

    geometry: DenseGeometry
    mode: str
    totals: DomainTotals
    components: dict
    qualification: str
    unknowns: tuple[str, ...]
    observed_reference_bytes: int | None = None
    observed_reference_note: str = ""

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "model_version": MODEL_VERSION,
            "mode": self.mode,
            "qualification": self.qualification,
            "geometry": {
                "n_contributors": self.geometry.n_contributors,
                "patch_hw": list(self.geometry.patch_hw),
                "tile_px": self.geometry.tile_px,
                "halo_px": self.geometry.halo_px,
                "intra_cell_slots": self.geometry.intra_cell_slots,
                "inter_cell_slots": self.geometry.inter_cell_slots,
                "platform": self.geometry.platform,
            },
            "totals": self.totals.to_dict(),
            "host_pressure_bytes": self.totals.host_pressure_bytes(),
            "components": dict(self.components),
            "observed_reference_bytes": self.observed_reference_bytes,
            "observed_reference_note": self.observed_reference_note,
            "unknowns": list(self.unknowns),
        }


_V3_UNKNOWNS = (
    "no RssFile/RssAnon split was ever sampled: the private-vs-file-backed "
    "decomposition of the observed RSS is UNVERIFIED on this host",
    "file-backed reclamation under real memory pressure was never exercised: "
    "the OS reclaimed opportunistically, not under demand",
    "one host / one N (527) / 14 workers / GPU backend / dense / inter-cell "
    "prefetch OFF: no scaling law is derived",
    "GPU/device memory is NOT modelled (sampled NVML high-water only)",
    "private-commit (Windows Private Bytes) was not sampled per phase",
)


def candidate_forecast(
    geom: DenseGeometry,
    *,
    mode: str = MODE_REQUIRED_TOUCHED,
    observed_reference_bytes: int | None = None,
    observed_reference_note: str = "",
) -> CandidateForecast:
    """Mechanism-based provisional candidate for ONE cell.

    ``mode`` selects the file-backed reading; the private inventory is identical
    in all modes. No ACCEPT semantics: the result carries
    ``qualification != conservative-reference`` and the explicit unknowns.
    """
    g = geom if isinstance(geom, DenseGeometry) else DenseGeometry(**geom)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    spans = dense_spans(g)
    inv = private_inventory(g)

    if mode == MODE_REQUIRED_TOUCHED:
        resident = spans.active_tiles * spans.max_tile_faulted_bytes
        virtual = spans.mapped_span_virtual_bytes
        qual = QUAL_MECHANISM
    elif mode == MODE_OBSERVED_RETENTION:
        resident = spans.active_tiles * spans.charged_frame_cap * spans.max_tile_faulted_bytes
        virtual = spans.mapped_span_virtual_bytes
        qual = QUAL_OBSERVED
    elif mode == MODE_MAPPED_SPAN:
        # every mapped frame resident, which is the ceiling the mapping cap allows
        resident = spans.mapped_span_virtual_bytes
        virtual = spans.mapped_span_virtual_bytes
        qual = QUAL_MECHANISM
    else:  # MODE_FULL_SPAN
        resident = spans.full_span_virtual_bytes
        virtual = spans.full_span_virtual_bytes
        qual = QUAL_PROVISIONAL

    totals = DomainTotals(
        private_anonymous_bytes=inv["total_private_anon_bytes"],
        file_backed_virtual_bytes=virtual,
        file_backed_resident_bytes=resident,
    )
    components = {
        "private": {k: inv[k] for k in (
            "permanent_base", "consumer_workspace", "per_tile_term",
            "rejection_plane", "output_planes", "prepared_prefetch_slots",
        )},
        "spans": spans.to_dict(),
    }
    return CandidateForecast(
        geometry=g,
        mode=mode,
        totals=totals,
        components=components,
        qualification=qual,
        unknowns=_V3_UNKNOWNS,
        observed_reference_bytes=observed_reference_bytes,
        observed_reference_note=observed_reference_note,
    )


def conservative_reference(geom: DenseGeometry) -> dict:
    """Frozen V1/V2 conservative reservation, byte-exact (no new arithmetic).

    Delegates to :func:`memory_contract_v2.predict_memory` so the reference can
    never drift from the frozen model. This is the number production protection
    keeps using until a qualified V3 replaces it.
    """
    g = geom if isinstance(geom, DenseGeometry) else DenseGeometry(**geom)
    descriptor = _v2.CellDescriptor(
        n_contributors=g.n_contributors,
        patch_hw=g.patch_hw,
        tile_px=g.tile_px,
        channels=g.channels,
        storage_profile=_v1.STORAGE_DENSE,
        backend=_v1.BACKEND_GPU if g.platform == _v2.PLATFORM_WINDOWS else _v1.BACKEND_CPU,
        cache_workers=14,
        cells_in_flight=1,
        prefetch_slots=int(g.inter_cell_slots),
        halo_px=g.halo_px,
        platform=g.platform,
    )
    pred = _v2.predict_memory(descriptor)
    return {
        "model_version": _v2.MODEL_VERSION,
        "coefficient_fingerprint": _v2.COEFFICIENT_FINGERPRINT,
        "consumer_bound_bytes": int(pred.consumer_bound_bytes),
        "required_host_reservation_bytes": int(pred.required_host_reservation_bytes),
        "conservative_owner_inventory_bytes": int(pred.conservative_owner_inventory_bytes),
        "worker_reservation_bytes": int(pred.worker_reservation_bytes),
        "producer_owner_bytes": int(pred.producer_owner_bytes),
        "overall_qualification": pred.overall_qualification,
        "descriptor": descriptor.to_v1_descriptor().__dict__ if hasattr(descriptor, "to_v1_descriptor") else {},
        "qualification": QUAL_REFERENCE,
    }


# ---------------------------------------------------------------------------
# decisions (never ACCEPT)
# ---------------------------------------------------------------------------

def host_decision(candidate: CandidateForecast, budget_bytes: int) -> str:
    """UNKNOWN or REFUSE only. There is no reachable ACCEPT in V3.

    REFUSE when even the *conservative reference* would not fit (safe refusal is
    always available). Otherwise UNKNOWN: a provisional mechanism candidate on
    one unpressured host cannot certify safety.
    """
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int):
        raise ValueError(f"budget_bytes must be int, got {budget_bytes!r}")
    if budget_bytes < 0:
        raise ValueError("budget_bytes must be >= 0")
    ref = conservative_reference(candidate.geometry)
    if ref["required_host_reservation_bytes"] > budget_bytes:
        return DECISION_REFUSE
    return DECISION_UNKNOWN


def device_decision(_candidate: CandidateForecast) -> str:
    """Device memory is not modelled: always UNKNOWN (as in V2)."""
    return DECISION_UNKNOWN


# ---------------------------------------------------------------------------
# Windows conditional empirical forecast
# ---------------------------------------------------------------------------

def quantile_nearest_rank(sorted_values, q: float):
    """Nearest-rank quantile on an ascending sequence (index ceil(q*n)-1).

    Documented explicitly because the population is temporally correlated: the
    quantiles describe THIS observed population, they are not independent
    samples and not an estimator of a population parameter.
    """
    if not 0.0 < q <= 1.0:
        raise ValueError("q must be in (0, 1]")
    values = sorted(sorted_values)
    n = len(values)
    if n == 0:
        return None
    rank = max(1, int(math.ceil(q * n)))
    return values[rank - 1]


@dataclass(frozen=True)
class WindowsPopulationForecast:
    """Conditional empirical forecast for one observed Windows population.

    Domain: ONE host, ONE instrumented run, 14 cache-worker descendants, N=527,
    dense storage, GPU backend, inter-cell prefetch OFF. Anything outside that
    domain is UNKNOWN, not extrapolated.
    """

    domain: dict
    n_complete_observations: int
    per_worker_uss_mib: dict
    aggregate_uss_mib: dict
    private_commit_mib: dict
    role_note: str
    qualification: str = QUAL_PROVISIONAL

    def to_dict(self) -> dict:
        return {
            "domain": dict(self.domain),
            "n_complete_observations": self.n_complete_observations,
            "per_worker_uss_mib": dict(self.per_worker_uss_mib),
            "aggregate_uss_mib": dict(self.aggregate_uss_mib),
            "private_commit_mib": dict(self.private_commit_mib),
            "role_note": self.role_note,
            "qualification": self.qualification,
        }


_WINDOWS_DOMAIN = {
    "host": "MSGE66 / NVIDIA GeForce RTX 3070 Laptop GPU / Windows",
    "run": "NGC7023 SHADOW_V1_V2 attempt a1796565707913744100_47088",
    "n_contributors": 527,
    "cache_workers": 14,
    "storage_profile": "dense",
    "backend": "gpu",
    "inter_cell_prefetch_slots": 0,
    "patch_hw": "1402x875 .. 1410x883",
    "role_evidence": "processes are DESCENDANTS of the cell owner (ppid=owner); "
                     "their role as cache-build workers is inferred from "
                     "phase/timing, not from a role field",
}


def windows_forecast(extract: dict, *, require_domain_match: bool = True) -> WindowsPopulationForecast:
    """Turn the compact raw extract into a domain-limited population forecast.

    Refuses (ValueError) if ``require_domain_match`` and the extract's declared
    domain differs from the observed NGC7023 domain: no silent transfer of a
    Windows coefficient to another N/host/worker count.
    """
    pop = extract.get("worker_population")
    if not isinstance(pop, dict):
        raise ValueError("extract.worker_population missing")
    domain = pop.get("domain") or extract.get("domain") or {}
    if require_domain_match:
        observed_n = (domain.get("n_contributors")
                      if isinstance(domain, dict) else None)
        if observed_n is not None and int(observed_n) != 527:
            raise ValueError(
                f"windows forecast domain mismatch: n_contributors={observed_n} "
                "!= 527 (observed calibration domain)"
            )

    def q(block: dict, key: str) -> float | None:
        value = (block or {}).get(key)
        return None if value is None else float(value)

    all_block = pop.get("all_cells", {}) or {}
    per_worker = {
        "p50": q(all_block.get("per_descendant_mean_uss_mib"), "p50"),
        "p99": q(all_block.get("per_descendant_mean_uss_mib"), "p99"),
        "max": q(all_block.get("per_descendant_mean_uss_mib"), "max"),
        "individual_max": q(all_block, "individual_descendant_uss_max_mib"),
        "n": (all_block.get("per_descendant_mean_uss_mib") or {}).get("n"),
    }
    aggregate = {
        "p50": q(all_block.get("sum_uss_mib"), "p50"),
        "p99": q(all_block.get("sum_uss_mib"), "p99"),
        "max": q(all_block.get("sum_uss_mib"), "max"),
        "n": (all_block.get("sum_uss_mib") or {}).get("n"),
    }
    commit = {
        "p50": q(all_block.get("sample_descendant_private_sum_mib"), "p50"),
        "p99": q(all_block.get("sample_descendant_private_sum_mib"), "p99"),
        "max": q(all_block.get("sample_descendant_private_sum_mib"), "max"),
        "n": (all_block.get("sample_descendant_private_sum_mib") or {}).get("n"),
    }
    return WindowsPopulationForecast(
        domain=dict(_WINDOWS_DOMAIN if not domain else {**_WINDOWS_DOMAIN, **domain}),
        n_complete_observations=int(pop.get("complete_samples", 0)),
        per_worker_uss_mib=per_worker,
        aggregate_uss_mib=aggregate,
        private_commit_mib=commit,
        role_note=_WINDOWS_DOMAIN["role_evidence"],
    )


def conditional_worker_forecast(
    pop: WindowsPopulationForecast,
    workers: int,
    *,
    quantile: str = "p50",
) -> dict:
    """Conditional per-population worker forecast — NEVER a universal cap.

    Returns the observed aggregate USS at ``quantile`` for the SAME worker count
    only. ``workers != 14`` (or any other domain change) is UNKNOWN: additive
    scaling beyond the observed population is unverified.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError("workers must be a non-negative int")
    if quantile not in ("p50", "p99", "max"):
        raise ValueError("quantile must be p50|p99|max")
    domain_workers = int(pop.domain.get("cache_workers", 0) or 0)
    if workers != domain_workers:
        return {
            "workers": workers,
            "forecast_mib": None,
            "qualification": QUAL_UNKNOWN,
            "reason": (
                f"observed population is {domain_workers} cache workers; "
                f"additive scaling to {workers} is unverified (coexistence, "
                "allocator retention and per-worker churn are not linear)"
            ),
        }
    return {
        "workers": workers,
        "forecast_mib": pop.aggregate_uss_mib.get(quantile),
        "per_worker_mib": pop.per_worker_uss_mib.get(quantile),
        "individual_worker_max_mib": pop.per_worker_uss_mib.get("individual_max"),
        "qualification": pop.qualification,
        "reason": "inside the observed domain (one host/run/N=527/dense/GPU)",
    }


# ---------------------------------------------------------------------------
# tile / prefetch sensitivity (nominal math only)
# ---------------------------------------------------------------------------

def tile_sensitivity(
    geom: DenseGeometry,
    *,
    tiles=(32, 48, 64, 80, 96, 112, 128, 192),
    intra_cell_slots=(1, 2),
) -> list:
    """Nominal candidate-vs-conservative table over tile / intra-cell slot choices.

    Transparent math, NOT an empirical safety claim: only tile 112 with one live
    intra-cell slot (two when the queue prepares the next tile) and inter-cell
    prefetch OFF was actually executed for these cells.
    """
    base = geom if isinstance(geom, DenseGeometry) else DenseGeometry(**geom)
    rows = []
    for tile in tiles:
        for slots in intra_cell_slots:
            g = DenseGeometry(
                n_contributors=base.n_contributors,
                patch_hw=base.patch_hw,
                tile_px=int(tile),
                channels=base.channels,
                halo_px=base.halo_px,
                page_bytes=base.page_bytes,
                intra_cell_slots=int(slots),
                inter_cell_slots=base.inter_cell_slots,
                max_open_cache_files=base.max_open_cache_files,
                files_per_frame=base.files_per_frame,
                platform=base.platform,
            )
            spans = dense_spans(g)
            inv = private_inventory(g)
            cand = candidate_forecast(g, mode=MODE_REQUIRED_TOUCHED)
            ref = conservative_reference(g)
            th, tw = g.ext_tile_hw
            rows.append({
                "tile_px": int(tile),
                "intra_cell_slots": int(slots),
                "num_tiles": g.num_tiles,
                "ext_tile_hw": [th, tw],
                "consumer_workspace_bytes": inv["consumer_workspace"],
                "prepared_slot_bytes": spans.prepared_slot_bytes,
                "rejection_plane_bytes": inv["rejection_plane"],
                "private_total_bytes": inv["total_private_anon_bytes"],
                "file_backed_resident_bytes": cand.totals.file_backed_resident_bytes,
                "file_backed_mapped_span_bytes": spans.mapped_span_virtual_bytes,
                "candidate_host_pressure_bytes": cand.totals.host_pressure_bytes(),
                "conservative_required_bytes": ref["required_host_reservation_bytes"],
                "delta_bytes": ref["required_host_reservation_bytes"]
                               - cand.totals.host_pressure_bytes(),
                "device_workspace_bytes": device_workspace_bytes(
                    g.n_contributors, th, tw, g.channels
                ),
            })
    return rows


def device_workspace_bytes(n_contributors: int, th: int, tw: int, channels: int) -> int:
    """Device (VRAM) workspace for one extended tile — single source of truth.

    Lazily imports the runtime GPU helper so V3 keeps zero import cost for the
    product; the product never imports V3.
    """
    from .gpu import gpu_tile_workspace_bytes

    return int(gpu_tile_workspace_bytes(n_contributors, th, tw, channels))


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------

def fingerprint(payload) -> str:
    """Stable SHA-256 of a JSON-able payload (sorted keys, compact separators)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Runtime residency policy (ACTIVATED on beta, provisional)
#
# ONE narrow contribution to the wired per-cell host estimate: the dense
# file-backed residency term is bounded by the provider's simultaneous mapping
# cap instead of the frame count. Every other term of the wired bound is left
# byte-identical, and any unsupported configuration returns the historical
# charge unchanged (never a lower number by accident).
# ---------------------------------------------------------------------------

RUNTIME_POLICY_SCHEMA = "zemosaic-memory-v3-runtime-policy-v1"

#: Applied when the configuration is supported: the file-backed residency term
#: is ``min(N, mapped_frame_cap) x area x (4C+1)``.
RUNTIME_POLICY_V3 = "v3-mapped-cache"
#: The unchanged historical charge ``N x area x (4C+1)`` (also the fallback).
RUNTIME_POLICY_HISTORICAL = "historical-full-span"

LOGGER = logging.getLogger(__name__)

#: One log line per (policy, reason): a 9-cell plan must not spam the log.
_LOGGED_REASONS: set = set()

# Fallback reason tokens (stable strings: tests and reports depend on them).
REASON_APPLIED = "mapped-cache-residency"
REASON_STORAGE = "storage-profile-not-dense"
REASON_PLATFORM = "platform-unsupported"
REASON_NO_CAP = "provider-mapping-cap-unavailable"
REASON_MISMATCH = "historical-residency-term-mismatch"
REASON_NO_BENEFIT = "mapping-cap-covers-all-frames"


@dataclass(frozen=True)
class ResidencyPolicyDecision:
    """Result of the residency-policy selection for ONE host estimate.

    ``residency_bytes`` is what the caller must charge for the dense file-backed
    term. When ``applied`` is False it is exactly ``historical_residency_bytes``,
    so a fallback can never change an existing decision.
    """

    policy: str
    applied: bool
    residency_bytes: int
    historical_residency_bytes: int
    reason: str
    provenance: dict

    def __post_init__(self) -> None:
        for name in ("residency_bytes", "historical_residency_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        if not self.applied and self.residency_bytes != self.historical_residency_bytes:
            raise ValueError(
                "a fallback decision must return the historical residency unchanged"
            )
        if self.applied and self.residency_bytes > self.historical_residency_bytes:
            raise ValueError("an applied policy must not increase the residency charge")

    @property
    def saved_bytes(self) -> int:
        return int(self.historical_residency_bytes) - int(self.residency_bytes)

    def to_dict(self) -> dict:
        return {
            "schema": RUNTIME_POLICY_SCHEMA,
            "policy": self.policy,
            "applied": bool(self.applied),
            "residency_bytes": int(self.residency_bytes),
            "historical_residency_bytes": int(self.historical_residency_bytes),
            "saved_bytes": self.saved_bytes,
            "reason": self.reason,
            "provenance": dict(self.provenance),
        }


def platform_token(platform: str | None = None) -> str:
    """Map the running platform to the closed V3 vocabulary.

    ``None`` means "ask the interpreter". stdout/stderr of the estimate never
    guesses: an unknown platform falls back to the historical charge.
    """
    if platform is not None:
        token = str(platform)
        return token if token in _v2.PLATFORMS else _v2.PLATFORM_UNKNOWN
    if sys.platform.startswith("linux"):
        return _v2.PLATFORM_LINUX
    if sys.platform == "win32":
        return _v2.PLATFORM_WINDOWS
    return _v2.PLATFORM_UNKNOWN


def provider_mapped_frame_cap(
    *,
    files_per_frame: int | None = None,
    max_open_cache_files: int | None = None,
) -> tuple[int, int, int]:
    """``(mapped_frame_cap, files_per_frame, max_open_files)`` from real code.

    The constants come from :mod:`fd_limits` (the module that bounds the
    provider's descriptors); they are never re-typed here, so the policy cannot
    silently drift from the provider. The provider clamps its own cap to at
    least one frame (``max(2 * FILES_PER_FRAME, cap)``), which is mirrored.
    """
    if files_per_frame is None or max_open_cache_files is None:
        from . import fd_limits as _fd

        if files_per_frame is None:
            files_per_frame = int(_fd.FILES_PER_FRAME)
        if max_open_cache_files is None:
            max_open_cache_files = int(_fd.DEFAULT_MAX_OPEN_CACHE_FILES)
    fpf = int(files_per_frame)
    cap_files = int(max_open_cache_files)
    if fpf < 1:
        raise ValueError(f"files_per_frame must be >= 1, got {fpf}")
    if cap_files < 1:
        raise ValueError(f"max_open_cache_files must be >= 1, got {cap_files}")
    # Mirrors ``MemmapCanonicalProvider.__init__``: max(2 * FILES_PER_FRAME, cap).
    effective_files = max(2 * fpf, cap_files)
    return (max(1, effective_files // fpf), fpf, effective_files)


def select_dense_residency(
    *,
    n_contributors: int,
    patch_hw: tuple[int, int],
    channels: int,
    storage_profile: str,
    historical_residency_bytes: int,
    platform: str | None = None,
    files_per_frame: int | None = None,
    max_open_cache_files: int | None = None,
) -> ResidencyPolicyDecision:
    """Choose the dense file-backed residency charge for ONE host estimate.

    Supported  : dense storage, known platform, historical term matches
                 ``N x area x (4C+1)`` → charge ``min(N, cap) x area x (4C+1)``.
    Fallback   : anything else → the historical term, unchanged, with a stable
                 reason token. A model failure is a fallback, never an error
                 propagated into admission.
    """
    n = int(n_contributors)
    c = int(channels)
    h, w = int(patch_hw[0]), int(patch_hw[1])
    if n < 1 or c < 1 or h < 1 or w < 1:
        raise ValueError("invalid geometry for the residency policy")
    historical = int(historical_residency_bytes)
    if historical < 0:
        raise ValueError("historical_residency_bytes must be >= 0")
    area = h * w
    per_frame = area * (c * 4 + 1)
    token = platform_token(platform)

    base_prov = {
        "n_contributors": n,
        "patch_hw": [h, w],
        "channels": c,
        "storage_profile": str(storage_profile),
        "platform": token,
        "bytes_per_frame": per_frame,
        "historical_residency_bytes": historical,
    }

    def fallback(reason: str, extra: dict | None = None) -> ResidencyPolicyDecision:
        prov = dict(base_prov)
        prov["fallback_reason"] = reason
        if extra:
            prov.update(extra)
        return ResidencyPolicyDecision(
            policy=RUNTIME_POLICY_HISTORICAL,
            applied=False,
            residency_bytes=historical,
            historical_residency_bytes=historical,
            reason=reason,
            provenance=prov,
        )

    try:
        profile = str(storage_profile)
        if profile != _v1.STORAGE_DENSE:
            return fallback(REASON_STORAGE, {"storage_profile": profile})
        if token not in (_v2.PLATFORM_LINUX, _v2.PLATFORM_WINDOWS):
            return fallback(REASON_PLATFORM)
        if historical != n * per_frame:
            # The caller's formula is not the one this policy was derived from:
            # do not mix two models, keep the caller's number.
            return fallback(REASON_MISMATCH, {"expected_historical": n * per_frame})
        try:
            cap_frames, fpf, cap_files = provider_mapped_frame_cap(
                files_per_frame=files_per_frame,
                max_open_cache_files=max_open_cache_files,
            )
        except Exception:  # noqa: BLE001 - never block admission on the policy
            return fallback(REASON_NO_CAP)
        # The provider opens the next frame pair BEFORE evicting (``_maps``:
        # ``_open_pair_maps`` then ``_evict_until_within_cap``), so the process
        # transiently holds ``cap_frames + 1`` frames mapped. Charge the
        # transient peak, never the steady-state cap.
        charged_frames = cap_frames + 1
        mapped = min(n, charged_frames) * per_frame
        # The COMPLETE candidate contribution is the mapped residency PLUS the
        # two owned raw-frame copies the dense provider hands to phase 1. The
        # benefit test must price both: at N = charged_cap + 2 the mapping saving
        # is exactly cancelled by the copies (auto would EXCEED the historical
        # bound), so the policy must fall back to the historical term.
        owned_copies = 2 * per_frame
        if mapped + owned_copies >= historical:
            return fallback(
                REASON_NO_BENEFIT,
                {"mapped_frame_cap": cap_frames, "charged_frame_cap": charged_frames,
                 "mapped_bytes": mapped, "owned_copies_bytes": owned_copies,
                 "net_saving_bytes": historical - mapped - owned_copies},
            )
    except Exception:  # noqa: BLE001 - a policy failure must never fail a plan
        return fallback(REASON_NO_CAP)

    prov = dict(base_prov)
    prov.update({
        "mapped_frame_cap": cap_frames,
        "charged_frame_cap": charged_frames,
        "transient_open_before_evict": True,
        "files_per_frame": fpf,
        "max_open_cache_files": cap_files,
        "mapped_bytes": mapped,
        "unmapped_bytes": historical - mapped,
        "source": "fd_limits.DEFAULT_MAX_OPEN_CACHE_FILES x file_provider mapping cap",
    })
    return ResidencyPolicyDecision(
        policy=RUNTIME_POLICY_V3,
        applied=True,
        residency_bytes=mapped,
        historical_residency_bytes=historical,
        reason=REASON_APPLIED,
        provenance=prov,
    )


def owned_raw_frame_copies_bytes(
    n_contributors: int, patch_hw: tuple[int, int], channels: int
) -> int:
    """Owned (private) full-frame copies the dense provider hands to phase 1.

    ``MemmapCanonicalProvider.get_raw_frame`` returns ``np.array(..., copy=True)``.
    The canonical streaming executor holds the reference frame plus the current
    frame (``canonical_streaming``: ``ref_raw`` kept across phase 1, ``raw`` per
    frame), so at most TWO full aligned frames are owned on top of the mappings.
    They are private anonymous memory and are charged as such.
    """
    h, w = int(patch_hw[0]), int(patch_hw[1])
    if int(n_contributors) < 1 or h < 1 or w < 1 or int(channels) < 1:
        raise ValueError("invalid geometry for owned raw-frame copies")
    return 2 * h * w * (int(channels) * 4 + 1)


def reset_policy_log() -> None:
    """Allow the effective policy to be logged again for the NEXT plan/run.

    The dedupe exists to keep one log line per (policy, reason) inside a single
    plan; a second GUI run in the same process must still show its effective
    policy, so the planner calls this when it starts.
    """
    _LOGGED_REASONS.clear()


def log_policy_decision(
    decision: ResidencyPolicyDecision,
    logger: logging.Logger | None = None,
) -> bool:
    """Log the effective policy ONCE per (policy, reason). Returns True if logged.

    Applied → INFO (the effective model), fallback → WARNING (a concrete reason).
    Never raises: logging must not be able to fail an admission.
    """
    try:
        key = (decision.policy, decision.reason)
        if key in _LOGGED_REASONS:
            return False
        _LOGGED_REASONS.add(key)
        log = logger or LOGGER
        if decision.applied:
            log.info(
                "memory policy %s applied (%s): file-backed residency %d -> %d bytes "
                "(mapped frame cap %s of N=%s); provisional, unqualified",
                decision.policy,
                decision.reason,
                decision.historical_residency_bytes,
                decision.residency_bytes,
                decision.provenance.get("mapped_frame_cap"),
                decision.provenance.get("n_contributors"),
            )
        else:
            level = (
                logging.DEBUG
                if decision.reason == REASON_NO_BENEFIT
                else logging.WARNING
            )
            log.log(
                level,
                "memory policy fallback to %s (%s): residency unchanged at %d bytes",
                decision.policy,
                decision.reason,
                decision.residency_bytes,
            )
        return True
    except Exception:  # noqa: BLE001
        return False
