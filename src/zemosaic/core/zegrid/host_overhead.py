"""ZM-HOST-OVERHEAD-TOLERANCE — bounded transient host-overhead credit.

This module is the PURE policy seam for ONE already-active cell. It decides
whether a bounded amount of *extra* transient host RAM may be admitted above
the normal admission budget, using a fresh host observation only:

* the normal plan/admit budget is untouched (``B_ram = 9/10 * A``);
* the extra overhead is a SEPARATE, EXPLICIT, CUMULATIVE credit for the single
  active cell, capped at ``2 GiB`` by default and adapted down on small
  machines;
* the credit is a PERMIT, never a reservation and never a promise that an
  allocation succeeds. The OS may keep pages resident, evict other pages or
  refuse the allocation;
* paging credit is only offered when the observed commit capacity (Windows
  commit limit / committed bytes, Linux overcommit policy + ``CommitLimit`` /
  ``Committed_AS`` or a disk-backed ``SwapFree``) is known and fresh. A missing
  or stale observation yields **no** speculative swap credit;
* no pagefile/swap size, sysctl, cgroup or system setting is ever changed.

The module is deliberately dependency-free (stdlib only) and does not import
product code, so the policy is unit-testable on both platforms without a real
pressure experiment. Production collectors read Linux ``/proc``/``/sys`` text
and the Windows ``GlobalMemoryStatusEx`` API; both are read-only.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

MIB = 1024 * 1024
GIB = 1024 ** 3

SCHEMA = "zegrid-host-overhead-tolerance-v1"

#: Maximum CUMULATIVE transient overhead allowed for one active cell. This is
#: a policy ceiling, never a target and never a permanent reservation.
DEFAULT_MAX_OVERHEAD_BYTES = 2 * GIB
#: Small-machine adaptation: the cap can shrink, never grow past the default.
MIN_OVERHEAD_CAP_BYTES = 256 * MIB
CAP_DIVISOR = 8

#: Explicit system reserves that must remain after the credit is spent.
PHYSICAL_RESERVE_MIN_BYTES = 1 * GIB
PHYSICAL_RESERVE_MAX_BYTES = 2 * GIB
PHYSICAL_RESERVE_DIVISOR = 16
COMMIT_RESERVE_BYTES = 1 * GIB

#: A host observation older than this is not a valid governing fact.
DEFAULT_MAX_OBSERVATION_AGE_S = 10.0

PLATFORM_LINUX = "linux"
PLATFORM_WINDOWS = "windows"
PLATFORMS = (PLATFORM_LINUX, PLATFORM_WINDOWS)

# Linux ``gauge_swap_capacity`` trinary statuses, re-used verbatim.
STATUS_NA = "not_applicable"
STATUS_UNLIMITED = "unlimited"
STATUS_LIMITED = "limited"
STATUS_UNKNOWN = "unknown"

# Closed decision status table.
OK_RAM_ONLY = "HOST_OVERHEAD_OK_RAM_ONLY"
OK_PAGING = "HOST_OVERHEAD_OK_PAGING_PERMITTED"
REFUSE_INVALID = "HOST_OVERHEAD_INVALID_REQUEST"
REFUSE_CAP = "HOST_OVERHEAD_CUMULATIVE_CAP_EXCEEDED"
REFUSE_OBSERVATION = "HOST_OVERHEAD_OBSERVATION_UNKNOWN"
REFUSE_STALE = "HOST_OVERHEAD_OBSERVATION_STALE"
REFUSE_PHYSICAL = "HOST_OVERHEAD_PHYSICAL_RESERVE"
REFUSE_CGROUP = "HOST_OVERHEAD_CGROUP_LIMIT"
REFUSE_COMMIT_UNKNOWN = "HOST_OVERHEAD_COMMIT_CAPACITY_UNKNOWN"
REFUSE_COMMIT = "HOST_OVERHEAD_COMMIT_INSUFFICIENT"
REFUSE_NO_PAGE_CAPACITY = "HOST_OVERHEAD_NO_PAGE_CAPACITY"

STATUSES = frozenset(
    {
        OK_RAM_ONLY,
        OK_PAGING,
        REFUSE_INVALID,
        REFUSE_CAP,
        REFUSE_OBSERVATION,
        REFUSE_STALE,
        REFUSE_PHYSICAL,
        REFUSE_CGROUP,
        REFUSE_COMMIT_UNKNOWN,
        REFUSE_COMMIT,
        REFUSE_NO_PAGE_CAPACITY,
    }
)

__all__ = [
    "SCHEMA",
    "MIB",
    "GIB",
    "DEFAULT_MAX_OVERHEAD_BYTES",
    "MIN_OVERHEAD_CAP_BYTES",
    "CAP_DIVISOR",
    "PHYSICAL_RESERVE_MIN_BYTES",
    "PHYSICAL_RESERVE_MAX_BYTES",
    "PHYSICAL_RESERVE_DIVISOR",
    "COMMIT_RESERVE_BYTES",
    "DEFAULT_MAX_OBSERVATION_AGE_S",
    "PLATFORM_LINUX",
    "PLATFORM_WINDOWS",
    "STATUS_NA",
    "STATUS_UNLIMITED",
    "STATUS_LIMITED",
    "STATUS_UNKNOWN",
    "OK_RAM_ONLY",
    "OK_PAGING",
    "REFUSE_INVALID",
    "REFUSE_CAP",
    "REFUSE_OBSERVATION",
    "REFUSE_STALE",
    "REFUSE_PHYSICAL",
    "REFUSE_CGROUP",
    "REFUSE_COMMIT_UNKNOWN",
    "REFUSE_COMMIT",
    "REFUSE_NO_PAGE_CAPACITY",
    "STATUSES",
    "HostObservation",
    "HostObservationError",
    "OverheadDecision",
    "HostOverheadPolicy",
    "HostOverheadLoanBook",
    "overhead_cap_bytes",
    "physical_reserve_bytes",
    "current_platform",
    "linux_observation",
    "windows_observation",
    "collect_host_observation",
    "read_windows_memory_status",
    "effective_hard_capacity_bytes",
    "hard_capacity_for_demand",
]


class HostObservationError(ValueError):
    """A host observation is structurally invalid (fail closed)."""


def _strict_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HostObservationError(
            f"{name} must be a strict int, got {type(value).__name__}={value!r}"
        )
    if int(value) < int(minimum):
        raise HostObservationError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _optional_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _strict_int(value, name, minimum=0)


def _strict_status(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise HostObservationError(f"{name} must be a string, got {value!r}")
    normalized = value.strip().lower()
    if normalized not in (STATUS_NA, STATUS_UNLIMITED, STATUS_LIMITED, STATUS_UNKNOWN):
        raise HostObservationError(f"{name} has unknown status {value!r}")
    return normalized


def current_platform() -> str:
    return PLATFORM_LINUX if sys.platform.startswith("linux") else PLATFORM_WINDOWS


def overhead_cap_bytes(total_ram_bytes: int) -> int:
    """Cumulative overhead cap for a machine of ``total_ram_bytes``.

    ``min(2 GiB, max(256 MiB, total / 8))``: 32 GiB yields the full 2 GiB
    (``32/8 = 4 GiB`` capped to 2 GiB), an 8 GiB machine yields 1 GiB and a
    2 GiB machine yields 256 MiB. The historical ``min(2 GiB, 5 % RAM)`` rule
    is deliberately NOT used: it would cap a 32 GiB machine at 1.6 GiB.
    """
    total = _strict_int(total_ram_bytes, "total_ram_bytes", minimum=1)
    return int(
        min(
            DEFAULT_MAX_OVERHEAD_BYTES,
            max(MIN_OVERHEAD_CAP_BYTES, total // CAP_DIVISOR),
        )
    )


def physical_reserve_bytes(total_ram_bytes: int) -> int:
    """Explicit physical reserve kept for the OS after the credit is spent.

    ``min(2 GiB, max(1 GiB, total / 16))``. It is a FLOOR, never reduced to
    make a request pass.
    """
    total = _strict_int(total_ram_bytes, "total_ram_bytes", minimum=1)
    return int(
        min(
            PHYSICAL_RESERVE_MAX_BYTES,
            max(PHYSICAL_RESERVE_MIN_BYTES, total // PHYSICAL_RESERVE_DIVISOR),
        )
    )


@dataclass(frozen=True)
class HostObservation:
    """One validated host observation, with explicit trinary statuses.

    ``None`` always means UNKNOWN, never unlimited. ``available_bytes`` is a
    NET available figure (``MemAvailable`` / Windows ``ullAvailPhys``).
    """

    platform: str
    total_ram_bytes: int
    available_bytes: int
    observed_monotonic: float
    source: str = "unspecified"
    commit_limit_bytes: int | None = None
    committed_bytes: int | None = None
    swap_total_bytes: int | None = None
    swap_free_bytes: int | None = None
    overcommit_mode: int | None = None
    cgroup_ram_status: str = STATUS_UNKNOWN
    cgroup_ram_headroom_bytes: int | None = None
    cgroup_swap_status: str = STATUS_UNKNOWN
    cgroup_swap_headroom_bytes: int | None = None
    pagefile_present: bool | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        platform = str(self.platform or "").strip().lower()
        if platform not in PLATFORMS:
            raise HostObservationError(f"unknown platform {self.platform!r}")
        object.__setattr__(self, "platform", platform)
        total = _strict_int(self.total_ram_bytes, "total_ram_bytes", minimum=1)
        available = _strict_int(
            self.available_bytes, "available_bytes", minimum=0
        )
        if available > total:
            raise HostObservationError(
                f"available_bytes {available} > total_ram_bytes {total}"
            )
        object.__setattr__(self, "total_ram_bytes", total)
        object.__setattr__(self, "available_bytes", available)
        stamp = self.observed_monotonic
        if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
            raise HostObservationError(
                f"observed_monotonic must be a number, got {stamp!r}"
            )
        object.__setattr__(self, "observed_monotonic", float(stamp))
        object.__setattr__(self, "source", str(self.source or "unspecified"))
        for name in (
            "commit_limit_bytes",
            "committed_bytes",
            "swap_total_bytes",
            "swap_free_bytes",
            "cgroup_ram_headroom_bytes",
            "cgroup_swap_headroom_bytes",
        ):
            object.__setattr__(
                self, name, _optional_int(getattr(self, name), name)
            )
        if (
            self.commit_limit_bytes is not None
            and self.committed_bytes is not None
            and self.committed_bytes > self.commit_limit_bytes
        ):
            raise HostObservationError(
                "committed_bytes > commit_limit_bytes (incoherent commit facts)"
            )
        if (
            self.swap_total_bytes is not None
            and self.swap_free_bytes is not None
            and self.swap_free_bytes > self.swap_total_bytes
        ):
            raise HostObservationError(
                "swap_free_bytes > swap_total_bytes (incoherent swap facts)"
            )
        object.__setattr__(
            self, "overcommit_mode", _optional_int(self.overcommit_mode, "overcommit_mode")
        )
        object.__setattr__(
            self, "cgroup_ram_status", _strict_status(self.cgroup_ram_status, "cgroup_ram_status")
        )
        object.__setattr__(
            self,
            "cgroup_swap_status",
            _strict_status(self.cgroup_swap_status, "cgroup_swap_status"),
        )
        if self.cgroup_ram_status == STATUS_LIMITED and self.cgroup_ram_headroom_bytes is None:
            raise HostObservationError(
                "cgroup_ram_status=limited requires a headroom"
            )
        if self.cgroup_swap_status == STATUS_LIMITED and self.cgroup_swap_headroom_bytes is None:
            raise HostObservationError(
                "cgroup_swap_status=limited requires a headroom"
            )
        if self.pagefile_present is not None and not isinstance(
            self.pagefile_present, bool
        ):
            raise HostObservationError("pagefile_present must be a bool or None")
        object.__setattr__(self, "facts", dict(self.facts or {}))

    @property
    def commit_headroom_bytes(self) -> int | None:
        if self.commit_limit_bytes is None or self.committed_bytes is None:
            return None
        return int(self.commit_limit_bytes) - int(self.committed_bytes)

    def age_s(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else float(now)
        return current - float(self.observed_monotonic)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "platform": self.platform,
            "total_ram_bytes": int(self.total_ram_bytes),
            "available_bytes": int(self.available_bytes),
            "observed_monotonic": float(self.observed_monotonic),
            "source": str(self.source),
            "commit_limit_bytes": self.commit_limit_bytes,
            "committed_bytes": self.committed_bytes,
            "commit_headroom_bytes": self.commit_headroom_bytes,
            "swap_total_bytes": self.swap_total_bytes,
            "swap_free_bytes": self.swap_free_bytes,
            "overcommit_mode": self.overcommit_mode,
            "cgroup_ram": {
                "status": self.cgroup_ram_status,
                "headroom_bytes": self.cgroup_ram_headroom_bytes,
            },
            "cgroup_swap": {
                "status": self.cgroup_swap_status,
                "headroom_bytes": self.cgroup_swap_headroom_bytes,
            },
            "pagefile_present": self.pagefile_present,
            "facts": dict(self.facts),
        }


@dataclass(frozen=True)
class OverheadDecision:
    """Immutable, JSON-safe outcome of one bounded overhead request."""

    status: str
    granted: bool
    requested_bytes: int
    granted_bytes: int
    cumulative_before_bytes: int
    cumulative_after_bytes: int
    cap_bytes: int
    effective_available_bytes: int | None
    physical_reserve_bytes: int | None
    pageable_required_bytes: int
    paging_permitted: bool
    commit_headroom_bytes: int | None
    projected_bytes: int = 0
    commit_capacity_bytes: int | None = None
    hard_capacity_bytes: int | None = None
    reasons: tuple[str, ...] = ()
    observation: HostObservation | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "status": self.status,
            "granted": bool(self.granted),
            "requested_bytes": int(self.requested_bytes),
            "granted_bytes": int(self.granted_bytes),
            "cumulative_before_bytes": int(self.cumulative_before_bytes),
            "cumulative_after_bytes": int(self.cumulative_after_bytes),
            "cap_bytes": int(self.cap_bytes),
            "effective_available_bytes": self.effective_available_bytes,
            "physical_reserve_bytes": self.physical_reserve_bytes,
            "pageable_required_bytes": int(self.pageable_required_bytes),
            "paging_permitted": bool(self.paging_permitted),
            "paging_observed_bytes": None,
            "projected_bytes": int(self.projected_bytes),
            "commit_capacity_bytes": self.commit_capacity_bytes,
            "hard_capacity_bytes": self.hard_capacity_bytes,
            "commit_headroom_bytes": self.commit_headroom_bytes,
            "reasons": list(self.reasons),
            "observation": None if self.observation is None else self.observation.to_dict(),
            "limits": [
                "a permit is not a reservation and not an allocation guarantee",
                "paging is permitted, never claimed as observed",
                "swap/pagefile size is never added to available RAM",
                "no pagefile/swap/sysctl/cgroup configuration is changed",
            ],
        }


def _cgroup_effective_available(
    obs: HostObservation,
) -> tuple[int | None, str | None]:
    """Apply the caller's effective cgroup RAM ceiling.

    An UNKNOWN cgroup status is REFUSED for the exceptional credit: treating it
    as host-wide RAM would grant a loan a container cap can later deny with an
    OOM kill (not a Python exception). ``not_applicable``/``unlimited`` use the
    host observation; ``limited`` uses the minimum headroom.
    """
    if obs.cgroup_ram_status == STATUS_UNKNOWN:
        return None, "cgroup_ram_unknown"
    if obs.cgroup_ram_status == STATUS_LIMITED:
        return (
            min(int(obs.available_bytes), int(obs.cgroup_ram_headroom_bytes or 0)),
            None,
        )
    return int(obs.available_bytes), None


def _swap_page_capacity(obs: HostObservation, *, reserve: int) -> tuple[int | None, str | None]:
    """Disk-backed page capacity available to the exceptional credit.

    ``SwapFree`` is a capacity hint, never a residence guarantee. zram is
    already excluded by the reused provider. A limited cgroup swap cap is
    applied as a MINIMUM. Unknown facts are not converted to unlimited.
    """
    if obs.platform == PLATFORM_WINDOWS:
        if obs.commit_limit_bytes is None:
            return None, "windows_commit_limit_unknown"
        if obs.pagefile_present is False:
            return 0, None
        pagefile = max(
            0, int(obs.commit_limit_bytes) - int(obs.total_ram_bytes)
        )
        return pagefile, None
    if obs.swap_free_bytes is None:
        return None, "linux_swap_free_unknown"
    if obs.cgroup_swap_status == STATUS_UNKNOWN:
        return None, "linux_cgroup_swap_unknown"
    if obs.cgroup_swap_status == STATUS_LIMITED:
        swap_free = min(
            int(obs.swap_free_bytes),
            int(obs.cgroup_swap_headroom_bytes or 0),
        )
    else:
        swap_free = int(obs.swap_free_bytes)
    return max(0, int(swap_free) - int(reserve)), None


def _commit_capacity(obs: HostObservation, *, reserve: int) -> tuple[int | None, str | None]:
    """Additional bytes the OS can still COMMIT (virtual capacity).

    Windows and Linux overcommit mode 2 expose a hard commit gate; it applies
    to EVERY grant, even one that fits physical RAM. Linux modes 0/1 have no
    hard gate: their commit capacity is the physical+page capacity, which is
    handled by the caller. Unknown facts never become unlimited.
    """
    if obs.platform == PLATFORM_WINDOWS:
        if obs.commit_limit_bytes is None or obs.committed_bytes is None:
            return None, "windows_commit_facts_unknown"
        return max(
            0,
            int(obs.commit_limit_bytes)
            - int(obs.committed_bytes)
            - int(reserve),
        ), None
    mode = obs.overcommit_mode
    if mode is None:
        return None, "linux_overcommit_mode_unknown"
    if mode == 2:
        if obs.commit_limit_bytes is None or obs.committed_bytes is None:
            return None, "linux_commit_fields_unknown"
        return max(
            0,
            int(obs.commit_limit_bytes)
            - int(obs.committed_bytes)
            - int(reserve),
        ), None
    if mode in (0, 1):
        return None, "linux_overcommit_mode_no_hard_gate"
    return None, f"linux_overcommit_mode_{mode}_unknown"


def hard_capacity_for_demand(
    *,
    physical_room_bytes: int,
    demand_bytes: int,
    commit_capacity_bytes: int | None,
    page_capacity_bytes: int | None,
) -> tuple[int | None, str | None]:
    """The ONE hard-bound model shared by policy, rebuild and fresh consume.

    * a demand that fits physical room needs NO page credit; unknown swap is
      therefore irrelevant and the physical-only bound is returned (min with a
      known commit capacity);
    * a paging demand requires a known page capacity; unknown facts fail closed;
    * a known commit capacity always caps the result.
    """
    physical_room = int(physical_room_bytes)
    demand = int(demand_bytes)
    if physical_room < 0:
        return None, "physical_room_negative"
    if demand <= physical_room:
        hard = physical_room
        if commit_capacity_bytes is not None:
            hard = min(hard, int(commit_capacity_bytes))
        return max(0, int(hard)), None
    if page_capacity_bytes is None:
        return None, "page_capacity_unknown_for_paging_demand"
    hard = physical_room + int(page_capacity_bytes)
    if commit_capacity_bytes is not None:
        hard = min(hard, int(commit_capacity_bytes))
    return max(0, int(hard)), None


def effective_hard_capacity_bytes(
    obs: HostObservation | None,
    *,
    demand_bytes: int = 0,
) -> tuple[int | None, dict[str, Any]]:
    """The absolute allocation capacity implied by ONE observation.

    ``demand_bytes`` is the FULL projected simultaneous demand (already-admitted
    base + cumulative loan). A RAM-only demand ignores unknown swap facts; a
    paging demand requires them. A known hard commit gate (Windows / Linux mode
    2) is mandatory for every demand.
    """
    facts: dict[str, Any] = {
        "physical_room_bytes": None,
        "page_capacity_bytes": None,
        "commit_capacity_bytes": None,
        "paging_required": None,
        "reason": None,
    }
    if obs is None:
        facts["reason"] = "host_observation_missing"
        return None, facts
    available, cgroup_reason = _cgroup_effective_available(obs)
    if available is None:
        facts["reason"] = cgroup_reason
        return None, facts
    reserve = physical_reserve_bytes(obs.total_ram_bytes)
    physical_room = int(available) - int(reserve)
    facts["physical_room_bytes"] = int(physical_room)
    demand = max(0, int(demand_bytes))
    facts["paging_required"] = bool(demand > physical_room)
    commit, commit_reason = _commit_capacity(obs, reserve=COMMIT_RESERVE_BYTES)
    if commit is None and (
        obs.platform == PLATFORM_WINDOWS
        or obs.overcommit_mode not in (0, 1)
    ):
        facts["reason"] = commit_reason
        return None, facts
    facts["commit_capacity_bytes"] = None if commit is None else int(commit)
    page = None
    page_reason = None
    if demand > physical_room:
        page, page_reason = _swap_page_capacity(
            obs, reserve=COMMIT_RESERVE_BYTES
        )
        if page is None:
            facts["reason"] = page_reason
            return None, facts
        facts["page_capacity_bytes"] = int(page)
    hard, hard_reason = hard_capacity_for_demand(
        physical_room_bytes=physical_room,
        demand_bytes=demand,
        commit_capacity_bytes=commit,
        page_capacity_bytes=page,
    )
    if hard is None:
        facts["reason"] = hard_reason
        return None, facts
    return int(hard), facts


class HostOverheadPolicy:
    """Pure policy for the cumulative transient-overhead credit.

    ``cap_bytes=None`` uses the machine-adapted cap. A caller may pass a
    STRICTER cap for tests or policy, but never a larger one than the adapted
    cap (the effective cap is the minimum of both).
    """

    def __init__(
        self,
        *,
        cap_bytes: int | None = None,
        max_observation_age_s: float = DEFAULT_MAX_OBSERVATION_AGE_S,
        commit_reserve_bytes: int = COMMIT_RESERVE_BYTES,
    ) -> None:
        if cap_bytes is not None:
            cap_bytes = _strict_int(cap_bytes, "cap_bytes", minimum=1)
        if (
            isinstance(max_observation_age_s, bool)
            or not isinstance(max_observation_age_s, (int, float))
            or float(max_observation_age_s) <= 0.0
        ):
            raise HostObservationError("max_observation_age_s must be > 0")
        self.cap_bytes = cap_bytes
        self.max_observation_age_s = float(max_observation_age_s)
        self.commit_reserve_bytes = _strict_int(
            commit_reserve_bytes, "commit_reserve_bytes", minimum=0
        )

    def effective_cap(self, obs: HostObservation) -> int:
        adapted = overhead_cap_bytes(obs.total_ram_bytes)
        return adapted if self.cap_bytes is None else min(self.cap_bytes, adapted)

    def evaluate(
        self,
        obs: HostObservation | None,
        requested_bytes: int,
        *,
        borrowed_bytes: int = 0,
        base_bytes: int = 0,
        now: float | None = None,
    ) -> OverheadDecision:
        if obs is None:
            return self._refuse(
                REFUSE_OBSERVATION,
                requested_bytes,
                borrowed_bytes,
                cap=self.cap_bytes or DEFAULT_MAX_OVERHEAD_BYTES,
                reasons=("host_observation_missing",),
            )
        if isinstance(requested_bytes, bool) or not isinstance(requested_bytes, int):
            return self._refuse(
                REFUSE_INVALID, 0, borrowed_bytes,
                cap=self.effective_cap(obs), obs=obs,
                reasons=("requested_bytes_not_int",),
            )
        requested = int(requested_bytes)
        if requested <= 0:
            return self._refuse(
                REFUSE_INVALID, requested, borrowed_bytes,
                cap=self.effective_cap(obs), obs=obs,
                reasons=("requested_bytes_not_positive",),
            )
        borrowed = _strict_int(borrowed_bytes, "borrowed_bytes", minimum=0)
        base = _strict_int(base_bytes, "base_bytes", minimum=0)
        projected = int(borrowed) + int(requested)
        # Full simultaneous demand: the already-admitted base peak plus the
        # cumulative loan. Capacity checks use the FULL demand, never only the
        # new delta, so a later allocation cannot reuse observed headroom.
        demand = int(base) + int(projected)
        cap = self.effective_cap(obs)
        if projected > cap:
            return self._refuse(
                REFUSE_CAP,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                projected=projected,
                demand=demand,
                reasons=(
                    f"cumulative_request_{projected}_exceeds_cap_{cap}",
                ),
            )
        age = obs.age_s(now)
        if age < 0.0:
            return self._refuse(
                REFUSE_STALE, requested, borrowed, cap=cap, obs=obs,
                projected=projected,
                demand=demand,
                reasons=("observation_from_the_future",),
            )
        if age > self.max_observation_age_s:
            return self._refuse(
                REFUSE_STALE, requested, borrowed, cap=cap, obs=obs,
                projected=projected,
                demand=demand,
                reasons=(f"observation_age_{age:.3f}s_exceeds_limit",),
            )
        effective_available, cgroup_reason = _cgroup_effective_available(obs)
        if effective_available is None:
            return self._refuse(
                REFUSE_CGROUP, requested, borrowed, cap=cap, obs=obs,
                projected=projected,
                demand=demand,
                reasons=(cgroup_reason or "cgroup_headroom_unknown",),
            )
        reserve = physical_reserve_bytes(obs.total_ram_bytes)
        if int(effective_available) < int(reserve):
            return self._refuse(
                REFUSE_PHYSICAL,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                effective_available=int(effective_available),
                reserve=reserve,
                projected=projected,
                demand=demand,
                reasons=(
                    f"effective_available_{effective_available}_below_reserve_{reserve}",
                ),
            )
        physical_room = int(effective_available) - int(reserve)
        # A hard commit gate applies to EVERY grant (Windows and Linux mode 2),
        # even one that would fit physical RAM. Unknown facts never become
        # unlimited, and a well-known insufficient headroom is refused before
        # execution.
        commit, commit_reason = _commit_capacity(
            obs, reserve=self.commit_reserve_bytes
        )
        if commit is None and (
            obs.platform == PLATFORM_WINDOWS
            or obs.overcommit_mode not in (0, 1)
        ):
            return self._refuse(
                REFUSE_COMMIT_UNKNOWN,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                effective_available=int(effective_available),
                reserve=reserve,
                projected=projected,
                demand=demand,
                reasons=(commit_reason or "commit_capacity_unknown",),
            )
        if commit is not None and demand > int(commit):
            return self._refuse(
                REFUSE_COMMIT,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                effective_available=int(effective_available),
                reserve=reserve,
                projected=projected,
                demand=demand,
                commit_headroom=obs.commit_headroom_bytes,
                reasons=(
                    f"projected_{demand}_exceeds_commit_capacity_{commit}",
                ),
            )
        page, page_reason = _swap_page_capacity(
            obs, reserve=self.commit_reserve_bytes
        )
        if demand <= physical_room:
            # RAM-only: no paging credit is needed. A hard commit gate was
            # still checked above. Linux mode 0/1 needs a known overcommit
            # mode; that was checked by _commit_capacity (None = no hard gate).
            # Unknown swap is irrelevant when NO paging is required, so the
            # physical-only hard bound is valid and consistent with the shared
            # helper used by rebuild/fresh consume.
            ram_hard, _ram_hard_reason = hard_capacity_for_demand(
                physical_room_bytes=int(physical_room),
                demand_bytes=int(demand),
                commit_capacity_bytes=commit,
                page_capacity_bytes=page,
            )
            return OverheadDecision(
                status=OK_RAM_ONLY,
                granted=True,
                requested_bytes=requested,
                granted_bytes=requested,
                cumulative_before_bytes=borrowed,
                cumulative_after_bytes=projected,
                cap_bytes=int(cap),
                effective_available_bytes=int(effective_available),
                physical_reserve_bytes=int(reserve),
                pageable_required_bytes=0,
                paging_permitted=False,
                commit_headroom_bytes=obs.commit_headroom_bytes,
                projected_bytes=int(demand),
                commit_capacity_bytes=None if commit is None else int(commit),
                hard_capacity_bytes=ram_hard,
                reasons=("fits_available_above_physical_reserve",),
                observation=obs,
            )
        # Paging is required for the PROJECTED demand, not merely for the new
        # delta: the full simultaneous owner set must fit the observed caps.
        if page is None:
            return self._refuse(
                REFUSE_COMMIT_UNKNOWN,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                effective_available=int(effective_available),
                reserve=reserve,
                projected=projected,
                pageable=int(demand) - int(physical_room),
                demand=demand,
                commit_headroom=obs.commit_headroom_bytes,
                reasons=(page_reason or "page_capacity_unknown",),
            )
        pageable_need = int(demand) - int(physical_room)
        hard, _hard_reason = hard_capacity_for_demand(
            physical_room_bytes=int(physical_room),
            demand_bytes=int(demand),
            commit_capacity_bytes=commit,
            page_capacity_bytes=page,
        )
        if hard is None:
            return self._refuse(
                REFUSE_NO_PAGE_CAPACITY,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                effective_available=int(effective_available),
                reserve=reserve,
                projected=projected,
                demand=demand,
                pageable=pageable_need,
                commit_headroom=obs.commit_headroom_bytes,
                reasons=(_hard_reason or "hard_capacity_unknown",),
            )
        if pageable_need > int(page) or demand > hard:
            status = (
                REFUSE_COMMIT
                if commit is not None and demand > int(commit)
                else REFUSE_NO_PAGE_CAPACITY
            )
            return self._refuse(
                status,
                requested,
                borrowed,
                cap=cap,
                obs=obs,
                effective_available=int(effective_available),
                reserve=reserve,
                projected=projected,
                demand=demand,
                pageable=pageable_need,
                commit_headroom=obs.commit_headroom_bytes,
                reasons=(
                    f"pageable_need_{pageable_need}_page_capacity_{page}",
                ),
            )
        return OverheadDecision(
            status=OK_PAGING,
            granted=True,
            requested_bytes=requested,
            granted_bytes=requested,
            cumulative_before_bytes=borrowed,
            cumulative_after_bytes=projected,
            cap_bytes=int(cap),
            effective_available_bytes=int(effective_available),
            physical_reserve_bytes=int(reserve),
            pageable_required_bytes=int(pageable_need),
            paging_permitted=True,
            commit_headroom_bytes=obs.commit_headroom_bytes,
            projected_bytes=int(demand),
            commit_capacity_bytes=None if commit is None else int(commit),
            hard_capacity_bytes=int(hard),
            reasons=("paging_permitted_within_observed_caps",),
            observation=obs,
        )

    @staticmethod
    def _refuse(
        status: str,
        requested: int,
        borrowed: int,
        *,
        cap: int,
        reasons: tuple[str, ...],
        obs: HostObservation | None = None,
        effective_available: int | None = None,
        reserve: int | None = None,
        pageable: int = 0,
        commit_headroom: int | None = None,
        projected: int = 0,
        demand: int = 0,
    ) -> OverheadDecision:
        if status not in STATUSES:  # pragma: no cover - internal guard
            raise HostObservationError(f"unknown overhead status {status!r}")
        return OverheadDecision(
            status=status,
            granted=False,
            requested_bytes=int(requested),
            granted_bytes=0,
            cumulative_before_bytes=int(borrowed),
            cumulative_after_bytes=int(borrowed),
            cap_bytes=int(cap),
            effective_available_bytes=effective_available,
            physical_reserve_bytes=reserve,
            pageable_required_bytes=int(pageable),
            paging_permitted=False,
            commit_headroom_bytes=commit_headroom,
            projected_bytes=int(demand or projected),
            commit_capacity_bytes=None,
            hard_capacity_bytes=None,
            reasons=tuple(str(r) for r in reasons),
            observation=obs,
        )


class HostOverheadLoanBook:
    """Cumulative loan book for ONE active cell (thread-safe, exact release).

    The book is the only place that mutates the cumulative amount. A request is
    evaluated with the CURRENT borrowed total, so a second request can never
    re-use the same cap ("double loan"), and a release must match an acquired
    amount exactly (underflow fails closed).
    """

    def __init__(
        self,
        *,
        policy: HostOverheadPolicy | None = None,
        cell_id: str | None = None,
    ) -> None:
        self.policy = policy or HostOverheadPolicy()
        self.cell_id = None if cell_id is None else str(cell_id)
        self._lock = threading.Lock()
        self._borrowed = 0
        self._peak = 0
        self._released = 0
        self._journal: list[dict[str, Any]] = []

    @property
    def borrowed_bytes(self) -> int:
        with self._lock:
            return int(self._borrowed)

    def request(
        self,
        obs: HostObservation | None,
        requested_bytes: int,
        *,
        base_bytes: int = 0,
        now: float | None = None,
        reason: str = "active_cell_overhead",
    ) -> OverheadDecision:
        with self._lock:
            decision = self.policy.evaluate(
                obs,
                requested_bytes,
                borrowed_bytes=int(self._borrowed),
                base_bytes=int(base_bytes),
                now=now,
            )
            self._journal.append(
                {
                    "event": "request",
                    "cell_id": self.cell_id,
                    "reason": str(reason),
                    "status": decision.status,
                    "granted": bool(decision.granted),
                    "requested_bytes": int(decision.requested_bytes),
                    "granted_bytes": int(decision.granted_bytes),
                    "cumulative_bytes": int(decision.cumulative_after_bytes),
                    "cap_bytes": int(decision.cap_bytes),
                }
            )
            if decision.granted:
                self._borrowed = int(decision.cumulative_after_bytes)
                self._peak = max(self._peak, int(self._borrowed))
            return decision

    def acquire(self, decision: OverheadDecision, *, reason: str = "acquire") -> int:
        """Explicitly commit a previously granted decision (idempotent guard)."""
        if not decision.granted or decision.granted_bytes <= 0:
            raise HostObservationError("cannot acquire a refused overhead decision")
        with self._lock:
            if decision.cumulative_after_bytes != int(self._borrowed) + int(
                decision.granted_bytes
            ):
                raise HostObservationError(
                    "overhead decision is stale: cumulative_after does not "
                    "follow the current borrowed total"
                )
            self._borrowed = int(decision.cumulative_after_bytes)
            self._peak = max(self._peak, int(self._borrowed))
            self._journal.append(
                {
                    "event": str(reason),
                    "cell_id": self.cell_id,
                    "granted_bytes": int(decision.granted_bytes),
                    "cumulative_bytes": int(self._borrowed),
                }
            )
            return int(self._borrowed)

    def release(self, amount: int, *, reason: str = "release") -> int:
        value = _strict_int(amount, "amount", minimum=0)
        with self._lock:
            if value > int(self._borrowed):
                raise HostObservationError(
                    f"overhead release {value} exceeds borrowed {self._borrowed}"
                )
            self._borrowed -= value
            self._released += value
            self._journal.append(
                {
                    "event": str(reason),
                    "cell_id": self.cell_id,
                    "released_bytes": int(value),
                    "cumulative_bytes": int(self._borrowed),
                }
            )
            return int(self._borrowed)

    def release_all(self, *, reason: str = "release_all") -> int:
        with self._lock:
            value = int(self._borrowed)
            self._borrowed = 0
            self._released += value
            self._journal.append(
                {
                    "event": str(reason),
                    "cell_id": self.cell_id,
                    "released_bytes": int(value),
                    "cumulative_bytes": 0,
                }
            )
            return value

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": SCHEMA,
                "cell_id": self.cell_id,
                "borrowed_bytes": int(self._borrowed),
                "peak_borrowed_bytes": int(self._peak),
                "released_bytes": int(self._released),
                "paging_observed_bytes": None,
                "journal": [dict(item) for item in self._journal],
            }


# ---------------------------------------------------------------------------
# Production collectors (read-only)
# ---------------------------------------------------------------------------

def linux_observation(
    *,
    total_ram_bytes: int,
    available_bytes: int,
    commit_limit_bytes: int | None,
    committed_bytes: int | None,
    swap_total_bytes: int | None,
    swap_free_bytes: int | None,
    overcommit_mode: int | None,
    cgroup_ram_status: str = STATUS_UNKNOWN,
    cgroup_ram_headroom_bytes: int | None = None,
    cgroup_swap_status: str = STATUS_UNKNOWN,
    cgroup_swap_headroom_bytes: int | None = None,
    now: float | None = None,
    source: str = "linux:caller",
    facts: Mapping[str, Any] | None = None,
) -> HostObservation:
    """Build a Windows/Linux-simulatable Linux observation (tests included)."""
    return HostObservation(
        platform=PLATFORM_LINUX,
        total_ram_bytes=int(total_ram_bytes),
        available_bytes=int(available_bytes),
        observed_monotonic=time.monotonic() if now is None else float(now),
        source=source,
        commit_limit_bytes=commit_limit_bytes,
        committed_bytes=committed_bytes,
        swap_total_bytes=swap_total_bytes,
        swap_free_bytes=swap_free_bytes,
        overcommit_mode=overcommit_mode,
        cgroup_ram_status=cgroup_ram_status,
        cgroup_ram_headroom_bytes=cgroup_ram_headroom_bytes,
        cgroup_swap_status=cgroup_swap_status,
        cgroup_swap_headroom_bytes=cgroup_swap_headroom_bytes,
        facts=dict(facts or {}),
    )


def windows_observation(
    *,
    total_ram_bytes: int,
    available_bytes: int,
    commit_limit_bytes: int | None,
    committed_bytes: int | None,
    pagefile_present: bool | None,
    swap_total_bytes: int | None = None,
    swap_free_bytes: int | None = None,
    now: float | None = None,
    source: str = "windows:caller",
    facts: Mapping[str, Any] | None = None,
) -> HostObservation:
    """Build a Windows observation from the documented API values."""
    return HostObservation(
        platform=PLATFORM_WINDOWS,
        total_ram_bytes=int(total_ram_bytes),
        available_bytes=int(available_bytes),
        observed_monotonic=time.monotonic() if now is None else float(now),
        source=source,
        commit_limit_bytes=commit_limit_bytes,
        committed_bytes=committed_bytes,
        swap_total_bytes=swap_total_bytes,
        swap_free_bytes=swap_free_bytes,
        pagefile_present=pagefile_present,
        cgroup_ram_status=STATUS_NA,
        cgroup_swap_status=STATUS_NA,
        facts=dict(facts or {}),
    )


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def read_windows_memory_status() -> dict[str, int | None]:
    """Read ``GlobalMemoryStatusEx`` (physical + commit/pagefile capacity).

    This is the documented Windows committing-capacity observation. It never
    changes a pagefile setting. On a non-Windows platform the call fails closed
    with explicit ``None`` values and a reason.
    """
    if not sys.platform.startswith("win"):
        return {
            "total_phys_bytes": None,
            "avail_phys_bytes": None,
            "total_pagefile_bytes": None,
            "avail_pagefile_bytes": None,
            "unavailable_reason": "not_windows",
        }
    try:
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status)
        ):
            raise OSError("GlobalMemoryStatusEx returned FALSE")
        return {
            "total_phys_bytes": int(status.ullTotalPhys),
            "avail_phys_bytes": int(status.ullAvailPhys),
            "total_pagefile_bytes": int(status.ullTotalPageFile),
            "avail_pagefile_bytes": int(status.ullAvailPageFile),
            "unavailable_reason": None,
        }
    except Exception as exc:  # noqa: BLE001 - observation failure is explicit
        return {
            "total_phys_bytes": None,
            "avail_phys_bytes": None,
            "total_pagefile_bytes": None,
            "avail_pagefile_bytes": None,
            "unavailable_reason": f"{type(exc).__name__}: {exc}",
        }


def _collect_windows() -> HostObservation | None:
    raw = read_windows_memory_status()
    if raw["total_phys_bytes"] is None or raw["avail_phys_bytes"] is None:
        return None
    total_page = raw["total_pagefile_bytes"]
    avail_page = raw["avail_pagefile_bytes"]
    commit_limit = None if total_page is None else int(total_page)
    committed = (
        None
        if total_page is None or avail_page is None
        else max(0, int(total_page) - int(avail_page))
    )
    pagefile_present = (
        None
        if total_page is None
        else bool(int(total_page) > int(raw["total_phys_bytes"]))
    )
    return windows_observation(
        total_ram_bytes=int(raw["total_phys_bytes"]),
        available_bytes=int(raw["avail_phys_bytes"]),
        commit_limit_bytes=commit_limit,
        committed_bytes=committed,
        pagefile_present=pagefile_present,
        source="windows:GlobalMemoryStatusEx",
        facts={"raw": dict(raw)},
    )


def _collect_linux() -> HostObservation | None:
    from . import gauge_credit as gcredit
    from . import gauge_swap_capacity as cap

    meminfo_path = "/proc/meminfo"
    try:
        text = Path(meminfo_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    values = cap.read_meminfo_text(text)
    total = values.get("MemTotal")
    available = values.get("MemAvailable")
    if total is None or available is None or int(total) <= 0:
        return None
    live = gcredit.collect_live_capacity()
    devices = live.devices
    swap_total = None
    swap_free = None
    if devices is not None:
        swap_total = int(sum(int(d.size_bytes) for d in devices))
        swap_free = int(sum(int(d.free_bytes) for d in devices))
    overcommit = live.overcommit
    levels = live.cgroup_levels
    ram_status = STATUS_UNKNOWN
    ram_headroom = None
    swap_status = STATUS_UNKNOWN
    swap_headroom = None
    if levels is not None:
        ram_status, ram_headroom, _ = cap.combine_cgroup(levels, "ram")
        swap_status, swap_headroom, _ = cap.combine_cgroup(levels, "swap")
    return linux_observation(
        total_ram_bytes=int(total),
        available_bytes=int(available),
        commit_limit_bytes=(
            None if overcommit is None else overcommit.commit_limit_bytes
        ),
        committed_bytes=(
            None if overcommit is None else overcommit.committed_as_bytes
        ),
        swap_total_bytes=swap_total,
        swap_free_bytes=swap_free,
        overcommit_mode=None if overcommit is None else overcommit.mode,
        cgroup_ram_status=ram_status,
        cgroup_ram_headroom_bytes=ram_headroom,
        cgroup_swap_status=swap_status,
        cgroup_swap_headroom_bytes=swap_headroom,
        source="linux:/proc+sys",
        facts={
            "meminfo_available": True,
            "swaps_available": devices is not None,
            "cgroup_levels_available": levels is not None,
            "overcommit_available": overcommit is not None,
        },
    )


def collect_host_observation(*, platform: str | None = None) -> HostObservation | None:
    """Collect ONE fresh read-only host observation, or ``None`` when unknown."""
    requested = current_platform() if platform is None else str(platform).lower()
    if requested == PLATFORM_WINDOWS:
        if sys.platform.startswith("win"):
            return _collect_windows()
        # Explicit simulation target on a Linux test host: no Windows facts.
        return None
    return _collect_linux()
