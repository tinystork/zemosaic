"""ZM-HOST-OVERHEAD-TOLERANCE-RECOVERY-20261129 — pure policy and recovery.

Every observation here is SIMULATED. No test allocates 2 GiB, exhausts swap,
touches a pagefile/sysctl/cgroup or runs the product. Windows and Linux are
both exercised through the same pure policy, so portability is proven by
simulation only (never claimed as a native physical qualification).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from zemosaic.core.zegrid import host_overhead as ho
from zemosaic.core.zegrid import host_allocation_recovery as har

MIB = 2 ** 20
GIB = 2 ** 30

T0 = 1_000.0


def _age(seconds: float = 0.0) -> float:
    return T0 - float(seconds)


def _linux(
    *,
    total=32 * GIB,
    available=4 * GIB,
    commit_limit=None,
    committed=None,
    swap_total=None,
    swap_free=None,
    overcommit_mode=1,
    ram_status=ho.STATUS_UNLIMITED,
    ram_head=None,
    swap_status=ho.STATUS_UNLIMITED,
    swap_head=None,
    age=0.0,
):
    if commit_limit is None and overcommit_mode == 2:
        commit_limit = 16 * GIB
        committed = 2 * GIB
    return ho.linux_observation(
        total_ram_bytes=total,
        available_bytes=available,
        commit_limit_bytes=commit_limit,
        committed_bytes=committed,
        swap_total_bytes=swap_total,
        swap_free_bytes=swap_free,
        overcommit_mode=overcommit_mode,
        cgroup_ram_status=ram_status,
        cgroup_ram_headroom_bytes=ram_head,
        cgroup_swap_status=swap_status,
        cgroup_swap_headroom_bytes=swap_head,
        now=_age(age),
        source="test:simulated-linux",
    )


def _windows(
    *,
    total=32 * GIB,
    available=4 * GIB,
    commit_limit=40 * GIB,
    committed=8 * GIB,
    pagefile=True,
    age=0.0,
):
    return ho.windows_observation(
        total_ram_bytes=total,
        available_bytes=available,
        commit_limit_bytes=commit_limit,
        committed_bytes=committed,
        pagefile_present=pagefile,
        now=_age(age),
        source="test:simulated-windows",
    )


def _policy(**kw):
    return ho.HostOverheadPolicy(**kw)


# ---------------------------------------------------------------------------
# 1) machine adaptation and absolute cap
# ---------------------------------------------------------------------------


def test_cap_is_2gib_on_32gib_and_adapts_down_on_small_machines():
    assert ho.overhead_cap_bytes(32 * GIB) == 2 * GIB
    assert ho.overhead_cap_bytes(64 * GIB) == 2 * GIB
    assert ho.overhead_cap_bytes(8 * GIB) == 1 * GIB
    assert ho.overhead_cap_bytes(4 * GIB) == 512 * MIB
    assert ho.overhead_cap_bytes(2 * GIB) == 256 * MIB
    assert ho.physical_reserve_bytes(32 * GIB) == 2 * GIB
    assert ho.physical_reserve_bytes(8 * GIB) == 1 * GIB


def test_32gib_windows_two_gib_is_possible_with_observed_commit_capacity():
    obs = _windows(total=32 * GIB, available=3 * GIB, commit_limit=40 * GIB, committed=8 * GIB)
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is True
    assert decision.status == ho.OK_PAGING
    assert decision.granted_bytes == 2 * GIB
    assert decision.cap_bytes == 2 * GIB
    assert decision.paging_permitted is True
    assert decision.pageable_required_bytes > 0
    # paging is permitted, never claimed as observed
    assert decision.to_dict()["paging_observed_bytes"] is None


def test_2gib_request_is_refused_on_an_8gib_machine_by_the_adapted_cap():
    obs = _windows(total=8 * GIB, available=3 * GIB)
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_CAP
    assert decision.cap_bytes == 1 * GIB


@pytest.mark.parametrize("requested", [400 * MIB, 1 * GIB, 2 * GIB])
def test_requests_400mib_1gib_2gib_are_granted_only_within_cap_and_capacity(requested):
    obs = _windows(total=32 * GIB, available=6 * GIB)
    decision = _policy().evaluate(obs, requested, now=T0)
    assert decision.granted is True
    assert decision.granted_bytes == requested
    assert decision.cumulative_after_bytes == requested


def test_request_above_2gib_is_absolutely_refused():
    obs = _windows(total=64 * GIB, available=16 * GIB)
    decision = _policy().evaluate(obs, 2 * GIB + 1, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_CAP


# ---------------------------------------------------------------------------
# 2) cumulative loan (not per allocation / not per retry)
# ---------------------------------------------------------------------------


def test_cumulative_loans_cannot_exceed_2gib_and_release_is_exact():
    book = ho.HostOverheadLoanBook(cell_id="cell-A")
    first = book.request(_windows(), 1500 * MIB, now=T0)
    assert first.granted and book.borrowed_bytes == 1500 * MIB
    second = book.request(_windows(), 1024 * MIB, now=T0)
    assert second.granted is False
    assert second.status == ho.REFUSE_CAP
    assert book.borrowed_bytes == 1500 * MIB  # no double loan
    book.release(500 * MIB)
    third = book.request(_windows(), 512 * MIB, now=T0)
    assert third.granted is True
    assert book.borrowed_bytes == 1512 * MIB
    with pytest.raises(ho.HostObservationError):
        book.release(10 * GIB)  # underflow fails closed
    assert book.release_all() == 1512 * MIB
    snapshot = book.snapshot()
    assert snapshot["borrowed_bytes"] == 0
    assert snapshot["peak_borrowed_bytes"] == 1512 * MIB
    assert snapshot["paging_observed_bytes"] is None


def test_stale_decision_cannot_be_acquired_after_the_book_moved():
    book = ho.HostOverheadLoanBook()
    decision = book.request(_windows(), 400 * MIB, now=T0)
    book.request(_windows(), 400 * MIB, now=T0)
    with pytest.raises(ho.HostObservationError):
        book.acquire(decision)


# ---------------------------------------------------------------------------
# 3) Windows paging / commit failures / missing metrics
# ---------------------------------------------------------------------------


def test_windows_missing_commit_metrics_refuse_any_exceptional_grant():
    obs = _windows(total=32 * GIB, available=8 * GIB, commit_limit=None, committed=None)
    # Even a request that fits physical RAM is refused: a Windows allocation
    # must be commitable, and an unverified commit capacity is not unlimited.
    ram_only = _policy().evaluate(obs, 400 * MIB, now=T0)
    assert ram_only.granted is False
    assert ram_only.status == ho.REFUSE_COMMIT_UNKNOWN
    paging = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert paging.granted is False
    assert paging.status == ho.REFUSE_COMMIT_UNKNOWN


def test_windows_insufficient_commit_despite_free_ram_is_refused():
    obs = _windows(
        total=32 * GIB,
        available=3 * GIB,
        commit_limit=10 * GIB,
        committed=9 * GIB,
    )
    decision = _policy().evaluate(obs, 1500 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT


def test_windows_no_pagefile_has_no_page_capacity():
    obs = _windows(
        total=32 * GIB,
        available=3 * GIB,
        commit_limit=32 * GIB,
        committed=2 * GIB,
        pagefile=False,
    )
    decision = _policy().evaluate(obs, 1500 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_NO_PAGE_CAPACITY


def test_windows_physical_reserve_is_never_breached():
    obs = _windows(total=32 * GIB, available=1 * GIB)
    decision = _policy().evaluate(obs, 512 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_PHYSICAL


# ---------------------------------------------------------------------------
# 4) Linux: overcommit, swap, cgroup, unknown mode
# ---------------------------------------------------------------------------


def test_linux_strict_overcommit_commit_headroom_is_used():
    obs = _linux(
        total=32 * GIB,
        available=3 * GIB,
        overcommit_mode=2,
        commit_limit=16 * GIB,
        committed=2 * GIB,
        swap_total=8 * GIB,
        swap_free=6 * GIB,
    )
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is True
    assert decision.status == ho.OK_PAGING
    assert "paging_permitted" in decision.reasons[0]


def test_linux_strict_overcommit_insufficient_commit_headroom_is_refused():
    obs = _linux(
        total=32 * GIB,
        available=3 * GIB,
        overcommit_mode=2,
        commit_limit=4 * GIB,
        committed=3 * GIB,
        swap_total=8 * GIB,
        swap_free=6 * GIB,
    )
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT


def test_linux_heuristic_overcommit_uses_disk_swap_free_not_a_guess():
    obs = _linux(
        total=32 * GIB,
        available=3 * GIB,
        overcommit_mode=1,
        swap_total=8 * GIB,
        swap_free=6 * GIB,
    )
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is True
    assert decision.status == ho.OK_PAGING


def test_linux_swap_absent_or_exhausted_refuses_paging():
    absent = _linux(total=32 * GIB, available=3 * GIB, overcommit_mode=1, swap_free=0)
    decision = _policy().evaluate(absent, 2 * GIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_NO_PAGE_CAPACITY
    unknown = _linux(total=32 * GIB, available=3 * GIB, overcommit_mode=1, swap_free=None)
    decision2 = _policy().evaluate(unknown, 2 * GIB, now=T0)
    assert decision2.granted is False
    assert decision2.status == ho.REFUSE_COMMIT_UNKNOWN


def test_linux_unknown_overcommit_mode_gets_no_speculative_credit():
    obs = _linux(
        total=32 * GIB,
        available=3 * GIB,
        overcommit_mode=None,
        swap_free=8 * GIB,
    )
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT_UNKNOWN


def test_linux_effective_cgroup_limit_reduces_available():
    obs = _linux(
        total=32 * GIB,
        available=8 * GIB,
        overcommit_mode=1,
        swap_free=8 * GIB,
        ram_status=ho.STATUS_LIMITED,
        ram_head=2 * GIB,
    )
    # effective available 2 GiB, reserve 2 GiB -> no RAM room, paging needed
    decision = _policy().evaluate(obs, 400 * MIB, now=T0)
    assert decision.granted is True
    assert decision.status == ho.OK_PAGING
    assert decision.effective_available_bytes == 2 * GIB


def test_linux_unknown_cgroup_swap_blocks_paging_credit():
    obs = _linux(
        total=32 * GIB,
        available=3 * GIB,
        overcommit_mode=1,
        swap_free=8 * GIB,
        swap_status=ho.STATUS_UNKNOWN,
    )
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT_UNKNOWN


# ---------------------------------------------------------------------------
# 5) freshness and invalid input
# ---------------------------------------------------------------------------


def test_stale_observation_is_refused_even_when_numbers_look_fine():
    obs = _windows(age=ho.DEFAULT_MAX_OBSERVATION_AGE_S + 1.0)
    decision = _policy().evaluate(obs, 400 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_STALE


def test_missing_or_invalid_request_is_refused():
    assert _policy().evaluate(None, 400 * MIB, now=T0).status == ho.REFUSE_OBSERVATION
    obs = _windows()
    assert _policy().evaluate(obs, 0, now=T0).status == ho.REFUSE_INVALID
    assert _policy().evaluate(obs, -1, now=T0).status == ho.REFUSE_INVALID


def test_incoherent_observation_fails_closed_at_construction():
    with pytest.raises(ho.HostObservationError):
        ho.windows_observation(
            total_ram_bytes=8 * GIB,
            available_bytes=9 * GIB,
            commit_limit_bytes=None,
            committed_bytes=None,
            pagefile_present=True,
            now=T0,
        )
    with pytest.raises(ho.HostObservationError):
        ho.windows_observation(
            total_ram_bytes=8 * GIB,
            available_bytes=1 * GIB,
            commit_limit_bytes=2 * GIB,
            committed_bytes=3 * GIB,
            pagefile_present=True,
            now=T0,
        )


def test_known_low_commit_with_abundant_ram_is_refused_windows_and_linux_mode2():
    # Junior/Nono repro: 32 GiB total, 14 GiB available, 40 GiB commit limit,
    # 100 MiB commit remaining, request 400 MiB -> must NOT be RAM-only.
    win = _windows(
        total=32 * GIB,
        available=14 * GIB,
        commit_limit=40 * GIB,
        committed=40 * GIB - 100 * MIB,
    )
    win_decision = _policy().evaluate(win, 400 * MIB, now=T0)
    assert win_decision.granted is False
    assert win_decision.status == ho.REFUSE_COMMIT
    lin = _linux(
        total=32 * GIB,
        available=14 * GIB,
        overcommit_mode=2,
        commit_limit=40 * GIB,
        committed=40 * GIB - 100 * MIB,
        swap_total=8 * GIB,
        swap_free=8 * GIB,
    )
    lin_decision = _policy().evaluate(lin, 400 * MIB, now=T0)
    assert lin_decision.granted is False
    assert lin_decision.status == ho.REFUSE_COMMIT


def test_re_request_checks_projected_demand_not_only_the_delta():
    book = ho.HostOverheadLoanBook()
    obs = _windows(
        total=32 * GIB,
        available=14 * GIB,
        commit_limit=40 * GIB,
        committed=38 * GIB + 512 * MIB,
    )
    first = book.request(obs, 400 * MIB, now=T0)
    assert first.granted is True
    second = book.request(obs, 400 * MIB, now=T0)
    assert second.granted is False
    assert second.status == ho.REFUSE_COMMIT
    # The same observation's headroom is not reused for an uncharged future
    # allocation; the projected 800 MiB exceeds the 1 GiB - 1 GiB reserve gate.


def test_unknown_metrics_refuse_the_exceptional_credit_linux():
    obs = _linux(
        total=32 * GIB,
        available=14 * GIB,
        overcommit_mode=None,
        swap_free=8 * GIB,
    )
    decision = _policy().evaluate(obs, 400 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT_UNKNOWN


def test_strict_limited_cgroup_caps_ram_and_swap_for_the_credit():
    obs = _linux(
        total=32 * GIB,
        available=14 * GIB,
        overcommit_mode=2,
        commit_limit=40 * GIB,
        committed=10 * GIB,
        swap_total=8 * GIB,
        swap_free=8 * GIB,
        ram_status=ho.STATUS_LIMITED,
        ram_head=3 * GIB,
        swap_status=ho.STATUS_LIMITED,
        swap_head=2 * GIB,
    )
    decision = _policy().evaluate(obs, 1500 * MIB, now=T0)
    # effective RAM = min(14, 3) = 3 GiB, reserve 2 GiB -> 1 GiB physical room;
    # cgroup swap headroom 2 GiB - 1 GiB reserve = 1 GiB page capacity, so
    # 1.5 GiB needs 0.5 GiB of paging and fits.
    assert decision.granted is True
    assert decision.status == ho.OK_PAGING
    assert decision.effective_available_bytes == 3 * GIB


def test_strict_limited_cgroup_swap_below_need_is_refused():
    obs = _linux(
        total=32 * GIB,
        available=14 * GIB,
        overcommit_mode=2,
        commit_limit=40 * GIB,
        committed=10 * GIB,
        swap_total=8 * GIB,
        swap_free=8 * GIB,
        ram_status=ho.STATUS_LIMITED,
        ram_head=3 * GIB,
        swap_status=ho.STATUS_LIMITED,
        swap_head=1 * GIB,
    )
    decision = _policy().evaluate(obs, 1500 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status in (ho.REFUSE_NO_PAGE_CAPACITY, ho.REFUSE_COMMIT)


# ---------------------------------------------------------------------------
# 6) narrow host-allocation classification and decreasing retry
# ---------------------------------------------------------------------------

ArrayMemoryError = pytest.importorskip(
    "numpy._core._exceptions"
)._ArrayMemoryError


def test_real_numpy_array_memory_error_is_classified_narrowly():
    exc = ArrayMemoryError((433, 121203), np.dtype(np.float64))
    failure = har.classify_host_allocation_failure(exc)
    assert failure is not None
    assert failure.kind == har.KIND_NUMPY_ARRAY
    assert failure.shape == (433, 121203)
    assert failure.dtype == "float64"
    assert failure.requested_bytes == 433 * 121203 * 8


def test_cuda_oom_builtin_memory_error_and_other_errors_are_distinguished():
    class OutOfMemoryError(RuntimeError):
        pass
    OutOfMemoryError.__module__ = "cupy.cuda.memory"
    assert har.classify_host_allocation_failure(OutOfMemoryError("VRAM")) is None
    assert har.classify_host_allocation_failure(MemoryError("host")) is not None
    assert har.classify_host_allocation_failure(RuntimeError("science")) is None
    assert har.classify_host_allocation_failure(ValueError("disk")) is None


class _CreditRefused(RuntimeError):
    pass


def test_pre_existing_ladder_retry_is_strictly_decreasing_and_bounded():
    ladder = (256, 192, 128, 64, 32)
    step1 = har.plan_decreasing_retry(
        current_tile_px=256, executed_tile_px=None, ladder=ladder, attempts_used=0
    )
    assert (step1.attempt, step1.to_tile_px) == (1, 192)
    step2 = har.plan_decreasing_retry(
        current_tile_px=192, executed_tile_px=None, ladder=ladder, attempts_used=1
    )
    assert (step2.attempt, step2.to_tile_px) == (2, 128)
    with pytest.raises(har.RetryExhaustedError):
        har.plan_decreasing_retry(
            current_tile_px=128, executed_tile_px=None, ladder=ladder, attempts_used=2
        )
    with pytest.raises(har.RetryFloorError):
        har.plan_decreasing_retry(
            current_tile_px=32, executed_tile_px=None, ladder=ladder, attempts_used=0
        )


def test_retry_never_leaves_the_declared_ladder_or_grows():
    with pytest.raises(har.HostAllocationRecoveryError):
        har.validate_ladder((256, 256))
    with pytest.raises(har.RetryFloorError):
        har.plan_decreasing_retry(
            current_tile_px=64, executed_tile_px=64, ladder=(256, 128), attempts_used=0
        )


def test_ram_only_with_unknown_swap_has_a_physical_only_hard_bound():
    # Linux mode 0/1, known unlimited cgroup, but swap facts unavailable.
    obs = _linux(
        total=32 * GIB,
        available=14 * GIB,
        overcommit_mode=1,
        swap_free=None,
        ram_status=ho.STATUS_UNLIMITED,
    )
    decision = _policy().evaluate(obs, 400 * MIB, now=T0)
    assert decision.granted is True
    assert decision.status == ho.OK_RAM_ONLY
    assert decision.hard_capacity_bytes is not None
    hard, facts = ho.effective_hard_capacity_bytes(
        obs, demand_bytes=int(decision.projected_bytes)
    )
    assert hard == decision.hard_capacity_bytes
    assert facts["paging_required"] is False
    # No page credit was assumed for a RAM-only demand.
    assert facts["page_capacity_bytes"] is None


def test_paging_with_unknown_swap_still_fails_closed():
    obs = _linux(
        total=32 * GIB,
        available=3 * GIB,
        overcommit_mode=1,
        swap_free=None,
        ram_status=ho.STATUS_UNLIMITED,
    )
    decision = _policy().evaluate(obs, 2 * GIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT_UNKNOWN
    hard, facts = ho.effective_hard_capacity_bytes(
        obs, demand_bytes=3 * GIB + 2 * GIB
    )
    assert hard is None
    assert facts["paging_required"] is True


def test_known_insufficient_commit_with_free_ram_still_refused_ram_only():
    obs = _windows(
        total=32 * GIB,
        available=14 * GIB,
        commit_limit=40 * GIB,
        committed=40 * GIB - 100 * MIB,
    )
    decision = _policy().evaluate(obs, 400 * MIB, now=T0)
    assert decision.granted is False
    assert decision.status == ho.REFUSE_COMMIT
