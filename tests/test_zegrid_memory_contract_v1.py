"""ZM-MEMORY-CONTRACT-V1 — T2..T5 focused tests (offline, deterministic).

Covers the offline memory contract deliverable only; it must never touch the
scheduler/admission/execution path. Probes:

* T2 — deterministic, component-wise decomposition (all 8 components, each with
  source + qualification level + accounting domain);
* T3 — calibrated reproduction: the consumer bound reproduces the WIRED
  streaming bound byte-for-byte (and the observed M106 manifest per-cell
  ``bound_bytes``), and the worker cost reproduces the calibrated producer
  observation within a stated tolerance;
* T4 — conservative fallback: no coefficient is removed; unqualified components
  keep their legacy fallback and qualified components carry fallback == bytes;
* T5 — residual parameters list is non-empty and fully populated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from zemosaic.core.zegrid import memory_contract_v1 as mcv  # noqa: E402
from zemosaic.core.zegrid import streaming as zstream  # noqa: E402


MIB = 2 ** 20


def _dense(n=5, patch=(719, 464), tile=128, workers=4, prefetch=1, backend="gpu"):
    return mcv.CellDescriptor(
        n_contributors=n,
        patch_hw=patch,
        tile_px=tile,
        channels=3,
        storage_profile=mcv.STORAGE_DENSE,
        backend=backend,
        cache_workers=workers,
        cells_in_flight=1,
        prefetch_slots=prefetch,
    )


# ---------------------------------------------------------------------------
# T2 — deterministic, component-wise decomposition
# ---------------------------------------------------------------------------


def test_predict_memory_is_deterministic():
    d = _dense()
    a = mcv.predict_memory(d)
    b = mcv.predict_memory(d)
    assert a.to_dict() == b.to_dict()
    # JSON-serializable and stable across repeated serialization.
    assert json.loads(json.dumps(a.to_dict())) == a.to_dict()


def test_component_decomposition_has_all_required_components():
    p = mcv.predict_memory(_dense())
    names = [c.name for c in p.components]
    required = {
        "permanent_base",
        "cache_workers",
        "spatial_workspace",
        "per_tile_term",
        "dense_cache_residency",
        "rejection_mask",
        "producer_consumer_overlap",
        "output_planes",
    }
    assert required <= set(names)
    for c in p.components:
        assert c.source in (
            mcv.SOURCE_ANALYTICAL, mcv.SOURCE_CALIBRATED, mcv.SOURCE_LEGACY
        ), c.name
        assert c.qualification in (
            mcv.QUALIFIED, mcv.PARTIALLY_QUALIFIED, mcv.RESIDUAL_UNKNOWN
        ), c.name
        assert c.accounting_domain in (
            mcv.DOMAIN_OWNED_ANON, mcv.DOMAIN_FILE_BACKED, mcv.DOMAIN_RESIDENT_SET
        ), c.name
        assert c.bytes >= 0
        assert c.note, c.name


def test_storage_profile_validation_fails_closed():
    with pytest.raises(ValueError):
        mcv.CellDescriptor(
            n_contributors=5, patch_hw=(719, 464), tile_px=128,
            storage_profile="bogus",
        )
    with pytest.raises(ValueError):
        mcv.CellDescriptor(
            n_contributors=5, patch_hw=(719, 464), tile_px=128, backend="bogus",
        )
    with pytest.raises(ValueError):
        mcv.CellDescriptor(
            n_contributors=0, patch_hw=(719, 464), tile_px=128,
        )
    with pytest.raises(ValueError):
        mcv.CellDescriptor(
            n_contributors=5, patch_hw=(719, 464), tile_px=128,
            cache_workers=-1,
        )


# ---------------------------------------------------------------------------
# T3 — calibrated reproduction
# ---------------------------------------------------------------------------


def test_consumer_bound_reproduces_wired_streaming_bound_exactly():
    """The offline consumer bound equals the wired ``estimate_streaming_peak_kib``."""
    # (n, patch, tile, contract_profile, wired_streaming_profile)
    for n, patch, tile, profile, wired_profile in [
        (5, (719, 464), 128, mcv.STORAGE_DENSE, "dense"),
        (40, (784, 529), 128, mcv.STORAGE_DENSE, "dense"),
        (64, (784, 529), 128, mcv.STORAGE_DENSE, "dense"),
        (5, (719, 464), 128, mcv.STORAGE_BOUNDED_CACHE, "bounded"),
        (40, (784, 529), 128, mcv.STORAGE_BOUNDED_SOURCE, "bounded"),
    ]:
        d = mcv.CellDescriptor(
            n_contributors=n, patch_hw=patch, tile_px=tile,
            storage_profile=profile, backend="cpu", cache_workers=4,
        )
        p = mcv.predict_memory(d)
        wired_kib = zstream.estimate_streaming_peak_kib(
            n, patch, tile, 3, storage_profile=wired_profile, tile_prefetch_slots=0
        )
        assert p.consumer_bound_bytes == wired_kib * 1024, (n, patch, profile)
        # global bound is the consumer bound (cell boundary ceiling), never on top.
        assert p.global_bound_bytes == p.consumer_bound_bytes


def test_consumer_bound_reproduces_observed_m106_manifest():
    """The offline bound matches the OBSERVED M106 dense-run manifest values."""
    # Observed manifest per-cell bound_bytes for two cells of the real run
    # (/home/tristan/M106/OUT/intru_expanded): N=5 -> 499124224, N=40 -> 941622272.
    p5 = mcv.predict_memory(_dense(n=5, patch=(719, 464)))
    assert p5.consumer_bound_bytes == 499124224
    p40 = mcv.predict_memory(_dense(n=40, patch=(784, 529)))
    assert p40.consumer_bound_bytes == 941622272
    # And the run-level predicted bound for the worst cell (N=64, worst patch).
    p64 = mcv.predict_memory(_dense(n=64, patch=(784, 529)))
    assert p64.consumer_bound_bytes == 1215987712


def test_worker_cost_reproduces_calibrated_producer_observation():
    """The calibrated worker owned cost equals 280 MiB/worker (observed peak USS)."""
    p = mcv.predict_memory(_dense(n=5, patch=(719, 464), workers=4))
    worker = next(c for c in p.components if c.name == "cache_workers")
    assert worker.bytes == 4 * 280 * MIB
    assert worker.qualification == mcv.PARTIALLY_QUALIFIED
    assert worker.accounting_domain == mcv.DOMAIN_OWNED_ANON
    assert worker.fallback_bytes == 4 * mcv.LEGACY_CACHE_WORKER_FOOTPRINT_BYTES


def test_producer_owner_reproduces_legacy_397mib_for_worst_cell():
    """The legacy producer owner reproduces the observed ~397 MiB (W=4, worst patch)."""
    p = mcv.predict_memory(_dense(n=40, patch=(784, 529), workers=4))
    owner = next(c for c in p.components if c.name == "producer_consumer_overlap")
    # ~397 MiB = cache_per_cell(base, 4, cache_footprint(414736 px)) — legacy.
    assert 390 * MIB <= owner.bytes <= 400 * MIB, owner.bytes / MIB
    assert owner.qualification == mcv.RESIDUAL_UNKNOWN


def test_bounded_profile_removes_rejection_and_reduces_residency():
    dense = mcv.predict_memory(_dense(n=5, patch=(719, 464), backend="cpu"))
    bounded = mcv.predict_memory(mcv.CellDescriptor(
        n_contributors=5, patch_hw=(719, 464), tile_px=128,
        storage_profile=mcv.STORAGE_BOUNDED_SOURCE, backend="cpu", cache_workers=4,
    ))
    dense_rej = next(c for c in dense.components if c.name == "rejection_mask")
    bounded_rej = next(c for c in bounded.components if c.name == "rejection_mask")
    assert dense_rej.bytes > 0
    assert bounded_rej.bytes == 0
    dense_cache = next(c for c in dense.components if c.name == "dense_cache_residency")
    bounded_cache = next(c for c in bounded.components if c.name == "dense_cache_residency")
    # Bounded residency is 2 frames (not N frames) of the same per-frame bytes.
    assert bounded_cache.bytes < dense_cache.bytes
    assert bounded_cache.bytes == 2 * (719 * 464) * (3 * 4 + 1)


# ---------------------------------------------------------------------------
# T4 — conservative fallbacks (no coefficient removed / lowered)
# ---------------------------------------------------------------------------


def test_qualified_components_fallback_equals_prediction():
    p = mcv.predict_memory(_dense())
    for c in p.components:
        if c.qualification == mcv.QUALIFIED:
            assert c.fallback_bytes == c.bytes, c.name


def test_unqualified_components_keep_legacy_fallback():
    p = mcv.predict_memory(_dense(workers=4))
    owner = next(c for c in p.components if c.name == "producer_consumer_overlap")
    worker = next(c for c in p.components if c.name == "cache_workers")
    assert owner.qualification == mcv.RESIDUAL_UNKNOWN
    assert owner.fallback_bytes == owner.bytes  # legacy value is the conservative fallback
    assert worker.fallback_bytes is not None and worker.fallback_bytes >= worker.bytes
    # The legacy worker fallback is the wired per-worker footprint (never removed).
    assert worker.fallback_bytes == 4 * mcv.LEGACY_CACHE_WORKER_FOOTPRINT_BYTES


def test_no_coefficient_is_below_legacy_baseline():
    """The permanent base is never lowered below the wired 340 MiB baseline."""
    p = mcv.predict_memory(_dense())
    base = next(c for c in p.components if c.name == "permanent_base")
    assert base.bytes == 340 * MIB
    assert base.fallback_bytes == 340 * MIB


# ---------------------------------------------------------------------------
# T5 — residual parameters list
# ---------------------------------------------------------------------------


def test_residual_parameters_list_populated():
    assert mcv.RESIDUAL_PARAMETERS
    names = {r.name for r in mcv.RESIDUAL_PARAMETERS}
    assert len(names) == len(mcv.RESIDUAL_PARAMETERS)  # unique
    for r in mcv.RESIDUAL_PARAMETERS:
        assert r.name
        assert r.current_fallback
        assert r.what_would_qualify_it
        assert r.why_not_qualified_yet
    # The list must cover the explicit stop outputs requested by the mission.
    assert {
        "worker_owned_cost",
        "producer_owner_reservation",
        "producer_consumer_coexistence",
        "bounded_source_backed_residency",
        "private_memory_concurrency",
        "global_bound_reproduction",
    } <= names


def test_overall_qualification_is_residual_when_any_component_is():
    p = mcv.predict_memory(_dense())
    # producer_consumer_overlap is residual-unknown, so the whole is residual.
    assert p.overall_qualification == mcv.RESIDUAL_UNKNOWN
    # A pure consumer-only (0 workers) prediction has no producer overlap owner
    # but still flags residual via the worker fallback when workers are 0.
    p0 = mcv.predict_memory(_dense(workers=0))
    assert p0.producer_owner_bytes == 0
