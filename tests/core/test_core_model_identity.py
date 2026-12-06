"""Compact current-product core: frozen memory-model identity and passivity.

Pins the durable model contract without replaying the historical shadow suite:

* V2 has its own frozen model version + coefficient fingerprint, distinct from
  V1 and exact for this implementation;
* V2 never manufactures ACCEPT from residual/UNKNOWN evidence, and refuses to
  model device (VRAM) memory;
* the V1/V2 shadow comparison is passive: it returns V0's recorded decision and
  reservation verbatim and never mutates the immutable shared snapshot.
"""

from __future__ import annotations

import dataclasses

from zemosaic.core.zegrid import memory_contract_v1 as mcv1
from zemosaic.core.zegrid import memory_contract_v2 as mcv2
from zemosaic.core.zegrid import native_shadow as znsh

V2_FINGERPRINT = "b789e5d21dc01b7ba8faf8ff7a6fddafc443502c506577ccfcf2cd7fb7fd6d01"


def test_v2_identity_is_frozen_and_distinct_from_v1():
    assert mcv1.MODEL_VERSION != mcv2.MODEL_VERSION
    assert mcv2.MODEL_VERSION == "v2"
    assert mcv2.coefficient_fingerprint() == mcv2.COEFFICIENT_FINGERPRINT
    assert mcv2.COEFFICIENT_FINGERPRINT != mcv1.COEFFICIENT_FINGERPRINT
    assert mcv2.COEFFICIENT_FINGERPRINT == V2_FINGERPRINT


def test_v2_never_manufactures_accept_and_does_not_model_vram():
    descriptor = mcv2.CellDescriptor(
        n_contributors=5,
        patch_hw=(719, 464),
        tile_px=128,
        storage_profile=mcv1.STORAGE_DENSE,
        backend=mcv1.BACKEND_CPU,
        cache_workers=4,
        platform=mcv2.PLATFORM_LINUX,
    )
    prediction = mcv2.predict_memory(descriptor)
    # A residual/unqualified component can never become a full-host ACCEPT.
    assert prediction.overall_qualification != mcv2.QUALIFIED
    assert mcv2.full_host_decision(prediction, 10_000_000_000) == mcv2.DECISION_UNKNOWN
    # Device memory is explicitly outside the model, never guessed.
    assert mcv2.device_decision(prediction) == mcv2.DECISION_UNKNOWN


def _ctx(**overrides):
    base = dict(
        cell_id="r0000c0000",
        n_contributors=5,
        patch_hw=(719, 464),
        tile_px=128,
        tile_provenance=znsh.TILE_ADMITTED,
        storage_profile=mcv1.STORAGE_DENSE,
        backend=mcv1.BACKEND_CPU,
        cache_workers=None,
        worker_cap=4,
        cells_in_flight=1,
        prefetch_slots=0,
        halo_px=9,
        platform=mcv2.PLATFORM_LINUX,
        raw_available_bytes=1_928_196_096,
        budget_bytes=1_735_376_486,
        margin_num=9,
        margin_den=10,
        vram_budget_bytes=None,
        v0_decision="ACCEPT",
        v0_reservation_bytes=499_124_224,
        v0_reason="reserved (mode=stream)",
        v0_vram_reservation_bytes=None,
        v0_phase=znsh.PHASE_ADMIT,
        phase=znsh.PHASE_ADMIT,
        context_id="ctx",
        revision=0,
        v0_context_id="ctx",
        v0_revision=0,
    )
    base.update(overrides)
    return znsh.ShadowCellContext(**base)


def test_shadow_comparison_is_passive_over_v0_and_immutable():
    ctx = _ctx()
    before = dataclasses.asdict(ctx)

    comparison = znsh.build_shadow_comparison(ctx)
    assert comparison.context is ctx
    assert comparison.context.v0_decision == "ACCEPT"
    assert comparison.context.v0_reservation_bytes == 499_124_224
    assert dataclasses.asdict(ctx) == before
    assert comparison.comparability == znsh.COMPARABLE

    # Changing V0's decision changes only the recorded V0 facts; the frozen V1
    # counterfactual and V2 prediction are computed independently and unchanged.
    other = _ctx(v0_decision="REFUSE")
    other_comparison = znsh.build_shadow_comparison(other)
    assert other_comparison.v2 == comparison.v2
    assert other_comparison.v1.current.decision == "REFUSE"
    assert comparison.v1.current.decision == "ACCEPT"
    assert other.v0_decision == "REFUSE"
