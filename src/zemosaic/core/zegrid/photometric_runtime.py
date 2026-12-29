"""ZM-550-M3a lot 2 — ZeGrid opt-in photometric plan runtime.

Persists and restores the Pass-1 :class:`PhotometricPlan` alongside the frozen
``gauge.json`` artifact of a durable run, and validates every binding needed by
a resume:

* the plan ``strategy`` and ``plan_identity_section`` must be present in the
  frozen run identity science parameters (never inferred from a file path);
* the persisted ``photometric_plan.json`` must load strictly (content SHA-256
  verified by :func:`photometric_plan.load_photometric_plan`);
* the plan entries' frame ids and order must match the frozen gauge frame ids;
* the gauge derived from the plan (``plan_to_fixed_normalization`` with the
  frozen ``component_policy='refuse'``) must be strictly identical to the
  verified gauge restored from ``gauge.json`` (fields + ``gauge_fingerprint``).

A missing, corrupt or mismatching plan is an explicit refusal: nothing is
reconstructed and nothing is overwritten.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import run_artifacts as zart
from .photometric_plan import (
    PHOTOMETRIC_STRATEGY_LEGACY,
    PLAN_STRATEGIES,
    PhotometricPlan,
    PhotometricPlanValidationError,
    load_photometric_plan,
    plan_identity_section,
    plan_to_fixed_normalization,
    save_photometric_plan,
    validate_photometric_plan,
)
from .run_resume import ResumeIncompatible

__all__ = [
    "PHOTOMETRIC_PLAN_FILENAME",
    "frozen_photometric_strategy",
    "verify_resume_photometric_strategy",
    "write_run_photometric_plan",
    "restore_run_photometric_plan",
]

PHOTOMETRIC_PLAN_FILENAME = "photometric_plan.json"


def _science_params(identity: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the frozen ``science.params`` mapping or raise a clear refusal."""
    if not isinstance(identity, Mapping):
        raise ResumeIncompatible(
            "photometric plan identity is not a mapping; refusing to guess"
        )
    contract = identity.get("science_contract")
    science = contract.get("science") if isinstance(contract, Mapping) else None
    params = science.get("params") if isinstance(science, Mapping) else None
    if not isinstance(params, Mapping):
        raise ResumeIncompatible(
            "frozen run identity carries no science.params mapping; "
            "photometric strategy/plan cannot be verified"
        )
    return params


def frozen_photometric_strategy(identity: Mapping[str, Any]) -> str:
    """Strategy frozen in the identity (legacy when the default key was dropped)."""
    params = _science_params(identity)
    token = params.get("photometric_strategy", PHOTOMETRIC_STRATEGY_LEGACY)
    return str(token)


def verify_resume_photometric_strategy(
    identity: Mapping[str, Any], requested_strategy: str
) -> str:
    """Refuse any resume whose requested strategy differs from the frozen one.

    Checked in BOTH directions, including legacy: a legacy request can never
    resume a non-legacy run and a non-legacy request can never resume a legacy
    run. Runs before any replay (finalized no-op included).
    """
    requested = str(requested_strategy)
    frozen = frozen_photometric_strategy(identity)
    if requested not in (PHOTOMETRIC_STRATEGY_LEGACY,) + tuple(PLAN_STRATEGIES):
        raise ResumeIncompatible(
            f"resume refused: unknown requested photometric strategy "
            f"{requested!r}"
        )
    if requested != frozen:
        raise ResumeIncompatible(
            "resume refused: requested photometric strategy "
            f"{requested!r} does not match the frozen identity strategy "
            f"{frozen!r}; a run is never resumed across photometric strategies"
        )
    return requested


def _check_identity_plan_binding(
    plan: PhotometricPlan,
    identity: Mapping[str, Any],
) -> dict:
    """Validate that ``identity`` freezes exactly this validated plan."""
    params = _science_params(identity)
    frozen_strategy = str(
        params.get("photometric_strategy", PHOTOMETRIC_STRATEGY_LEGACY)
    )
    if frozen_strategy != plan.strategy:
        raise ResumeIncompatible(
            "photometric plan strategy mismatch: frozen identity strategy "
            f"{frozen_strategy!r} != plan strategy {plan.strategy!r}"
        )
    frozen_section = params.get("photometric_plan")
    if not isinstance(frozen_section, Mapping):
        raise ResumeIncompatible(
            "frozen run identity carries no photometric_plan identity section; "
            "refusing a non-legacy photometric plan without its frozen binding"
        )
    expected_section = plan_identity_section(plan)
    if dict(frozen_section) != expected_section:
        raise ResumeIncompatible(
            "photometric plan identity section mismatch: persisted plan does "
            "not match the plan frozen in the run identity (strategy/digest/"
            "provenance differ)"
        )
    return dict(expected_section)


def write_run_photometric_plan(
    run_root: str | Path,
    plan: PhotometricPlan,
    *,
    identity: Mapping[str, Any] | None,
) -> str:
    """Atomically persist ``plan`` to ``run_root/photometric_plan.json``.

    ``identity`` is the frozen run identity when available (durable store path);
    every strategy/plan-section binding is verified BEFORE the atomic write. For
    a non-durable run (no frozen store identity), the plan is still made
    accessible in the run results directory with ``identity=None``; no input
    directory is ever used for this write.
    """
    plan = validate_photometric_plan(plan)
    if plan.strategy not in PLAN_STRATEGIES:
        raise PhotometricPlanValidationError(
            f"persisted plan strategy must be one of {PLAN_STRATEGIES}, got "
            f"{plan.strategy!r}"
        )
    if identity is not None:
        _check_identity_plan_binding(plan, identity)
    root = Path(run_root)
    if not root.is_dir():
        raise ResumeIncompatible(
            f"photometric plan run root {str(root)!r} is not a directory; "
            "refusing to create or guess a location"
        )
    return save_photometric_plan(root / PHOTOMETRIC_PLAN_FILENAME, plan)


def _gauge_matches_plan(
    *,
    gauge,
    plan: PhotometricPlan,
    frame_ids: Sequence[str],
    identity: Mapping[str, Any],
) -> None:
    """Strictly compare the verified gauge to the gauge derived from the plan."""
    fixed, plan_frame_ids = plan_to_fixed_normalization(
        plan,
        component_policy="refuse",
    )
    expected_ids = tuple(str(v) for v in frame_ids)
    if tuple(str(v) for v in plan_frame_ids) != expected_ids:
        raise ResumeIncompatible(
            "photometric plan frame order does not match the frozen gauge "
            "frame ids; refusing resume"
        )
    if tuple(str(e.frame_id) for e in plan.entries) != expected_ids:
        raise ResumeIncompatible(
            "photometric plan entries do not match the frozen gauge frame ids; "
            "refusing resume"
        )
    # The durable gauge artifact stores frame_ids separately and rebuilds the
    # gauge object with frame_ids=None; compare on the same normalized object.
    fixed = dataclasses.replace(fixed, frame_ids=None)

    if int(gauge.reference_index) != int(fixed.reference_index):
        raise ResumeIncompatible(
            "photometric plan derived reference_index "
            f"{int(fixed.reference_index)} != restored gauge reference_index "
            f"{int(gauge.reference_index)}"
        )
    if not np.array_equal(
        np.asarray(gauge.norm_active, dtype=bool),
        np.asarray(fixed.norm_active, dtype=bool),
    ):
        raise ResumeIncompatible(
            "photometric plan derived norm_active differs from the restored gauge"
        )
    if not np.array_equal(
        np.asarray(gauge.weight_active, dtype=bool),
        np.asarray(fixed.weight_active, dtype=bool),
    ):
        raise ResumeIncompatible(
            "photometric plan derived weight_active differs from the restored gauge"
        )
    if not np.array_equal(
        np.asarray(gauge.weights, dtype=np.float64),
        np.asarray(fixed.weights, dtype=np.float64),
        equal_nan=True,
    ):
        raise ResumeIncompatible(
            "photometric plan derived weights differ from the restored gauge"
        )
    if not np.array_equal(
        np.asarray(gauge.coefficients, dtype=np.float64),
        np.asarray(fixed.coefficients, dtype=np.float64),
        equal_nan=True,
    ):
        raise ResumeIncompatible(
            "photometric plan derived coefficients differ from the restored gauge"
        )
    if tuple(gauge.exclusions) != tuple(fixed.exclusions):
        raise ResumeIncompatible(
            "photometric plan derived exclusions differ from the restored gauge"
        )

    # Extra explicit fingerprint check using the frozen gauge mode.
    mode = str(
        ((identity.get("science_contract") or {}).get("gauge") or {}).get(
            "mode", "global"
        )
    )
    ref_id = expected_ids[int(gauge.reference_index)]
    restored_fp = zart.gauge_fingerprint(
        gauge=gauge,
        mode=mode,
        frame_ids=list(expected_ids),
        reference_frame_id=ref_id,
    )
    plan_fp = zart.gauge_fingerprint(
        gauge=fixed,
        mode=mode,
        frame_ids=list(expected_ids),
        reference_frame_id=ref_id,
    )
    if restored_fp != plan_fp:
        raise ResumeIncompatible(
            "photometric plan derived gauge fingerprint "
            f"{plan_fp} != restored gauge fingerprint {restored_fp}"
        )


def restore_run_photometric_plan(
    run_root: str | Path,
    *,
    identity: Mapping[str, Any],
    strategy: str,
    gauge,
    frame_ids: Sequence[str],
) -> PhotometricPlan:
    """Load, validate and cross-check the durable plan for one resume.

    Raises :class:`ResumeIncompatible` on a missing, corrupt, wrong-strategy or
    mismatching plan/gauge/identity (never reconstructs, never overwrites).
    """
    if str(strategy) not in PLAN_STRATEGIES:
        raise ResumeIncompatible(
            "restore_run_photometric_plan requires a non-legacy plan strategy, "
            f"got {strategy!r}"
        )
    verify_resume_photometric_strategy(identity, str(strategy))
    params = _science_params(identity)
    expected_strategy = str(strategy)
    frozen_section = params.get("photometric_plan")
    if not isinstance(frozen_section, Mapping):
        raise ResumeIncompatible(
            "frozen run identity carries no photometric_plan identity section; "
            "refusing restore"
        )

    path = Path(run_root) / PHOTOMETRIC_PLAN_FILENAME
    if not path.is_file():
        raise ResumeIncompatible(
            "photometric plan artifact is missing at "
            f"{path}; refusing resume (no reconstruction)"
        )
    try:
        plan = load_photometric_plan(path)
        validate_photometric_plan(plan)
    except Exception as exc:  # noqa: BLE001 - explicit refusal, never repair
        raise ResumeIncompatible(
            f"photometric plan artifact at {path} is corrupt/unreadable: "
            f"{type(exc).__name__}: {exc}; refusing resume"
        ) from exc
    if str(plan.strategy) != expected_strategy:
        raise ResumeIncompatible(
            f"photometric plan artifact strategy {plan.strategy!r} != requested "
            f"strategy {expected_strategy!r}; refusing resume"
        )
    # The persisted plan must have been produced by the canonical post-offset
    # historical weight pass. A plan without the marker (or with an erroneous
    # one) is refused outright: nothing is repaired or rewritten.
    if str(plan.strategy) in PLAN_STRATEGIES:
        estimator = plan.provenance.get("frame_weight_estimator")
        if estimator != "canonical_noise_variance_v1":
            raise ResumeIncompatible(
                f"incompatible frame_weight_estimator {estimator!r}: start a new run"
            )
    section = plan_identity_section(plan)
    if dict(frozen_section) != section:
        raise ResumeIncompatible(
            "photometric plan identity section (strategy/digest/provenance) "
            "does not match the frozen run identity; refusing resume"
        )
    _gauge_matches_plan(
        gauge=gauge,
        plan=plan,
        frame_ids=frame_ids,
        identity=identity,
    )
    return plan
