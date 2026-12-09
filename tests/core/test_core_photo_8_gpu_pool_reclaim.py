"""ZM-PHOTO-GPU-VRAM-RECLAIM-P8 (rework-1) — TOTAL-reservation guard.

The measured problem (P6/P7, NGC7023): 1578 served requests, 0 CPU fallbacks,
pool reserved 8570 MiB for 810 MiB live and 679 MiB of P5 lease retention. The
retention was the allocator's FREE-BLOCK CACHE that nothing ever returned.

r0 defect this file now pins: bounding only the CACHE is not a bound. A pool can
hold ``used + cached`` far above the admitted model while its cache sits below a
"high-water" threshold, and the next request is then admitted into a device that
already holds more than admission allowed. The guard implemented here is:

    total_reserved (used + cached) + ONE upcoming request  <=  admitted bound

where the bound is the EXACT ``device_bound_bytes`` the handle was admitted with.

Covered here:

* routine trim (threshold/hysteresis) vs URGENT envelope trim (bypasses it);
* the r1 reproduction: high live + high cache, cache below the routine threshold,
  total+next above the bound -> the guard trims immediately (``requests_since``
  is irrelevant);
* irreleasable/split blocks: a post-trim envelope violation fails CLOSED before
  the next device allocation (``pool_total_above_bound`` /
  ``pool_no_capacity_next_request``);
* a tiny bound (< the 256 MiB routine floor) is NOT silently enlarged and fails
  closed when the next request cannot fit;
* probe errors, a missing/raising ``free_all_blocks``, a policy that cannot be
  built and a boundary exception all fail CLOSED (never "silently disabled");
* a backend without a caching pool is an EXPLICIT inert state; a custom
  allocator (pool reports 0 live while a lease is provably held) fails closed;
* the lease is never freed: used bytes survive the trim and are re-read;
* repeated large same-shape requests stay inside the envelope;
* a REAL owner loop serves correct values while trimming, keeps the pair lease
  and publishes its counters; a non-releasable pool routes the remaining pairs
  to the proven CPU fallback; a broken boundary is refused, not ignored;
* gauges: reserved before/after + reserved/bound ratios, explicit state, and an
  unwritten segment never reads as a measured zero.

No CUDA device is required except for ONE optional ~4 MiB native witness.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from multiprocessing import shared_memory as shm

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from zemosaic.core.zegrid import gpu_photometry as zgph  # noqa: E402
from zemosaic.core.zegrid import photometric as zph  # noqa: E402

_MIB = 1024 * 1024
_GIB = 1024 * _MIB


# ---------------------------------------------------------------------------
# helpers: fake pool/cupy facades (no device, no CuPy import)
# ---------------------------------------------------------------------------
class _FakePool:
    """A caching-allocator double: ``cached = total - used``."""

    def __init__(self, used=0, total=0, releasable=True, raises=False,
                 freer_missing=False):
        self._used = int(used)
        self._total = int(total)
        self.releasable = bool(releasable)
        self.raises = bool(raises)
        self.free_calls = 0
        if freer_missing:
            self.free_all_blocks = None  # type: ignore[assignment]

    def used_bytes(self):
        return int(self._used)

    def total_bytes(self):
        return int(self._total)

    def free_all_blocks(self):
        self.free_calls += 1
        if self.raises:
            raise RuntimeError("free_all_blocks failed")
        if self.releasable:
            self._total = self._used

    def grow(self, cached_bytes):
        self._total = int(self._used) + int(cached_bytes)


def _fake_cp(pool):
    ns = types.SimpleNamespace()
    if pool is not None:
        ns.get_default_memory_pool = lambda: pool
    return ns


def _sample(used, total):
    return {"used_bytes": int(used), "total_bytes": int(total),
            "errors": [], "no_pool": False, "ok": True}


def _policy(**kw):
    """peak 4 MiB, bound 64 MiB, routine floor 8 MiB, 4 requests of hysteresis."""
    base = dict(peak_bytes=4 * _MIB, bound_bytes=64 * _MIB,
                floor_bytes=8 * _MIB, min_requests=4,
                min_drop_bytes=1 * _MIB, max_ineffective=3, backoff_max=8)
    base.update(kw)
    return zgph.PoolReclaimPolicy(**base)


def _release(pool, policy):
    return zgph.reclaim_pool_blocks(_fake_cp(pool), policy)


def _prime(policy, used, total, expect="reclaim"):
    """Observe exactly enough requests to leave the hysteresis window."""
    action = "keep"
    for _ in range(policy.min_requests):
        action = policy.observe(_sample(used, total))
    assert action == expect, action
    return action


# ---------------------------------------------------------------------------
# 1. pure policy: envelope, thresholds, hysteresis
# ---------------------------------------------------------------------------
def test_policy_keeps_below_the_cached_floor():
    policy = _policy()
    for _ in range(20):
        assert policy.observe(_sample(1 * _MIB, 5 * _MIB)) == "keep"
    assert policy.attempts == 0
    assert policy.last_cached_bytes == 4 * _MIB
    assert policy.peak_cached_bytes == 4 * _MIB


def test_policy_routine_trim_only_after_the_hysteresis_window():
    policy = _policy()
    # total+peak = 42 <= 64: envelope fine; cache 40 >= floor 8 but the
    # hysteresis needs 4 observations.
    assert policy.observe(_sample(1 * _MIB, 41 * _MIB)) == "keep"
    assert policy.observe(_sample(1 * _MIB, 41 * _MIB)) == "keep"
    assert policy.observe(_sample(1 * _MIB, 41 * _MIB)) == "keep"
    assert policy.observe(_sample(1 * _MIB, 41 * _MIB)) == "reclaim"
    assert policy.attempts == 0


def test_envelope_violation_is_urgent_and_ignores_hysteresis():
    """The REPORTED r1 reproduction, verbatim: used 800 + cache 1220 = 2020."""
    # r0 looked at the CACHE (1220 MiB) against a routine threshold and at
    # requests_since (2 < 8) -> KEEP, although the TOTAL reservation was already
    # 2020 MiB (1.64x the 1230 MiB bound) and the next request needs 258 MiB.
    policy = zgph.PoolReclaimPolicy(
        peak_bytes=258 * _MIB, bound_bytes=1230 * _MIB,
        floor_bytes=256 * _MIB, min_requests=8,
    )
    assert policy.observe(_sample(800 * _MIB, 2020 * _MIB)) == "reclaim"
    assert policy.requests_since == 1, "urgent path must not wait for 8"
    # A trim that can release brings the envelope back: 800 + 258 <= 1230.
    pool = _FakePool(used=800 * _MIB, total=2020 * _MIB)
    res = _release(pool, policy)
    assert res["released_bytes"] == 1220 * _MIB
    assert res["reserved_after_bytes"] == 800 * _MIB
    assert pool.used_bytes() == 800 * _MIB, "live/lease bytes are preserved"
    assert policy.refused is False
    assert policy.envelope_ok(800 * _MIB) is True


def test_total_above_the_bound_is_urgent_even_with_no_cache():
    policy = _policy()
    # total 70 > bound 64 and cached 0: nothing can be trimmed, but the guard
    # must still try and then fail closed on the post-trim reading.
    assert policy.observe(_sample(70 * _MIB, 70 * _MIB)) == "reclaim"


def test_effective_routine_release_counts_bytes_and_resets_backoff():
    policy = _policy()
    _prime(policy, 1 * _MIB, 41 * _MIB)
    pool = _FakePool(used=1 * _MIB, total=41 * _MIB)
    freed = _release(pool, policy)
    assert freed["attempted"] is True
    assert freed["freed"] is True
    assert freed["cached_before_bytes"] == 40 * _MIB
    assert freed["cached_after_bytes"] == 0
    assert freed["reserved_before_bytes"] == 41 * _MIB
    assert freed["reserved_after_bytes"] == 1 * _MIB
    assert freed["released_bytes"] == 40 * _MIB
    assert freed["used_after_bytes"] == 1 * _MIB
    assert policy.attempts == 1
    assert policy.releases == 1
    assert policy.released_total_bytes == 40 * _MIB
    assert policy.requests_since == 0
    assert policy.backoff == 1
    assert policy.refused is False
    assert policy.state == zgph._RECLAIM_STATE_ACTIVE
    assert freed["seconds"] >= 0.0


# ---------------------------------------------------------------------------
# 2. fail-closed paths (bounded reasons, never a crash/hang)
# ---------------------------------------------------------------------------
def test_irreleasable_split_blocks_fail_closed_before_the_next_allocation():
    """A pool that keeps its blocks: post-trim reservation still > bound."""
    policy = _policy()
    pool = _FakePool(used=40 * _MIB, total=60 * _MIB, releasable=False)
    # total 60 + peak 4 = 64 <= 64 is the boundary; add one byte over.
    pool.grow(61 * _MIB - 40 * _MIB)
    assert policy.observe(_sample(40 * _MIB, 61 * _MIB)) == "reclaim"
    res = _release(pool, policy)
    assert res["freed"] is False
    assert res["released_bytes"] == 0
    assert res["reserved_after_bytes"] == 61 * _MIB
    assert policy.refused is True
    assert policy.fail_reason == "pool_no_capacity_next_request"
    assert policy.state == zgph._RECLAIM_STATE_FAILED_CLOSED
    assert pool.free_calls == 1
    # ... and a refused policy never samples or releases again
    assert policy.observe(_sample(1, 1)) == "fail_closed"
    assert pool.free_calls == 1


def test_post_trim_total_still_above_bound_fails_closed():
    policy = _policy()
    pool = _FakePool(used=1 * _MIB, total=200 * _MIB, releasable=False)
    assert policy.observe(_sample(1 * _MIB, 200 * _MIB)) == "reclaim"
    res = _release(pool, policy)
    assert res["freed"] is False
    assert policy.refused is True
    assert policy.fail_reason == "pool_total_above_bound"


def test_no_capacity_for_the_next_request_fails_closed():
    """Total is inside the bound but +one request is not: nothing to trim."""
    policy = _policy()
    pool = _FakePool(used=61 * _MIB, total=61 * _MIB)   # cache is ZERO
    assert policy.observe(_sample(61 * _MIB, 61 * _MIB)) == "reclaim"
    res = _release(pool, policy)
    assert res["freed"] is False
    assert policy.refused is True
    assert policy.fail_reason == "pool_no_capacity_next_request"
    assert pool.free_calls == 1


def test_ineffective_routine_release_backs_off_then_fails_closed():
    policy = _policy(max_ineffective=2)
    pool = _FakePool(used=1 * _MIB, total=45 * _MIB, releasable=False)
    _prime(policy, 1 * _MIB, 45 * _MIB)
    first = _release(pool, policy)
    assert first["freed"] is False
    assert policy.refused is False, "one ineffective attempt is not decisive"
    assert policy.backoff == 2, "the threshold must back off"
    assert policy.requests_since == 0
    _prime(policy, 1 * _MIB, 45 * _MIB)
    second = _release(pool, policy)
    assert second["freed"] is False
    assert policy.refused is True
    assert policy.fail_reason == "pool_reclaim_ineffective"
    assert pool.free_calls == 2


def test_tiny_bound_is_not_silently_enlarged_to_the_routine_floor():
    policy = zgph.PoolReclaimPolicy(peak_bytes=4 * _MIB, bound_bytes=10 * _MIB,
                                    floor_bytes=256 * _MIB, min_requests=1)
    # the routine threshold may sit above the bound, but the BOUND is untouched
    assert policy.bound_bytes == 10 * _MIB
    assert policy.cached_high_water == 256 * _MIB
    assert policy.observe(_sample(10 * _MIB, 10 * _MIB)) == "reclaim"
    pool = _FakePool(used=10 * _MIB, total=10 * _MIB)
    res = _release(pool, policy)
    assert res["freed"] is False
    assert policy.refused is True
    assert policy.fail_reason == "pool_no_capacity_next_request"
    assert policy.bound_bytes == 10 * _MIB


def test_probe_failure_fails_closed_with_bounded_reason():
    policy = _policy()

    class _Raising:
        def used_bytes(self):
            raise RuntimeError("counter unavailable")

        def total_bytes(self):
            return 1

        def free_all_blocks(self):
            raise AssertionError("must not be called without a reading")

    sample = zgph.sample_pool_counters(_fake_cp(_Raising()))
    assert sample["used_bytes"] is None
    assert sample["errors"] == ["pool_used"]
    assert policy.observe(sample) == "fail_closed"
    assert policy.fail_reason == "pool_probe_failed"
    assert policy.probe_errors == 1


def test_release_without_free_all_blocks_fails_closed():
    policy = _policy()
    pool = _FakePool(used=1 * _MIB, total=40 * _MIB, freer_missing=True)
    res = _release(pool, policy)
    assert res["attempted"] is False
    assert res["reason"] == "pool_reclaim_unavailable"
    assert policy.refused is True
    assert policy.fail_reason == "pool_reclaim_unavailable"


def test_release_that_raises_fails_closed():
    pool = _FakePool(used=1 * _MIB, total=40 * _MIB, raises=True)
    policy = _policy()
    res = _release(pool, policy)
    assert res["attempted"] is True
    assert res["reason"] == "pool_reclaim_error"
    assert policy.refused is True
    assert policy.fail_reason == "pool_reclaim_error"


def test_policy_that_cannot_be_built_fails_closed_not_off():
    bad = {"slots": 1, "max_src_px": "not-a-number", "max_area_px": 64}
    policy, reason = zgph.build_reclaim_policy(bad)
    assert policy is None
    assert reason == "reclaim_init_failed"
    # the bounded code exists in the published reason set
    assert reason in zgph._RECLAIM_FAIL_CODES


def test_boundary_error_state_is_published_and_refuses():
    policy = _policy()
    policy.fail("reclaim_boundary_error")
    assert policy.refused is True
    assert policy.state == zgph._RECLAIM_STATE_FAILED_CLOSED
    assert policy.observe(_sample(1, 1)) == "fail_closed"


def test_missing_pool_is_an_explicit_inert_state():
    policy = _policy()
    sample = zgph.sample_pool_counters(_fake_cp(None))
    assert sample["no_pool"] is True
    assert policy.observe(sample) == "inert"
    assert policy.refused is False
    assert policy.inert is True
    assert policy.state == zgph._RECLAIM_STATE_INERT_NO_POOL
    res = _release(None, policy)
    assert res["attempted"] is False
    assert res["reason"] == "no_pool_accessor"


def test_custom_allocator_is_detected_and_fails_closed():
    """The default pool reports NOTHING live although the owner holds a lease."""
    policy = _policy()
    assert policy.observe(_sample(0, 0), known_live_bytes=3 * _MIB) == (
        "fail_closed")
    assert policy.pool_mismatch is True
    assert policy.fail_reason == "pool_not_active_suspected"


# ---------------------------------------------------------------------------
# 3. the lease is never freed + repeated requests stay inside the envelope
# ---------------------------------------------------------------------------
def test_lease_retention_is_never_freed():
    lease_bytes = 136 * _MIB
    policy = _policy(bound_bytes=512 * _MIB, floor_bytes=8 * _MIB)
    pool = _FakePool(used=lease_bytes, total=lease_bytes + 40 * _MIB)
    _prime(policy, lease_bytes, lease_bytes + 40 * _MIB)
    res = _release(pool, policy)
    assert res["freed"] is True
    assert res["cached_before_bytes"] == 40 * _MIB
    assert res["cached_after_bytes"] == 0
    # the lease is STILL held: free_all_blocks never frees a referenced array
    assert res["used_after_bytes"] == lease_bytes
    assert pool.used_bytes() == lease_bytes
    assert policy.last_used_after_bytes == lease_bytes
    assert policy.released_total_bytes == 40 * _MIB


def test_repeated_large_same_shape_requests_stay_inside_the_envelope():
    """5000 requests, +8 MiB of retention each: reserved+next never runs away."""
    used = 270 * _MIB
    bound = 1024 * _MIB
    peak = 270 * _MIB
    policy = zgph.PoolReclaimPolicy(
        peak_bytes=peak, bound_bytes=bound, floor_bytes=64 * _MIB,
        min_requests=8,
    )
    pool = _FakePool(used=used, total=used)
    worst_total = 0
    worst_reserved_plus_next = 0
    attempts = 0
    for _ in range(5000):
        pool.grow(pool.total_bytes() - pool.used_bytes() + 8 * _MIB)
        action = policy.observe(_sample(pool.used_bytes(), pool.total_bytes()))
        worst_total = max(worst_total, pool.total_bytes())
        worst_reserved_plus_next = max(
            worst_reserved_plus_next, pool.total_bytes() + peak)
        if action == "reclaim":
            attempts += 1
            _release(pool, policy)
        assert not policy.refused
    # The guard fires as soon as reserved+next crosses the bound, so the
    # overshoot is bounded by ONE retention step (the allocation of the request
    # that just completed), never by the run length.
    assert worst_reserved_plus_next <= bound + 8 * _MIB
    assert worst_total <= bound
    assert 0 < attempts <= 5000
    assert policy.releases > 0


# ---------------------------------------------------------------------------
# 4. end to end: a REAL owner loop with a stubbed cupy + pool
# ---------------------------------------------------------------------------
_OWNER_RECLAIM_STUB = r'''
import json, os, sys, threading, types
sys.path.insert(0, {src!r})
import multiprocessing as mp
from multiprocessing import shared_memory as shm

import numpy as np
from scipy.ndimage import map_coordinates as scipy_map

from zemosaic.core.zegrid import gpu_photometry as zgph

MIB = 1024 * 1024
GIB = 1024 * MIB
GROWTH = 1 * MIB
BOUND = {bound}
RELEASABLE = {releasable!r}
BREAK_BOUNDARY = {break_boundary!r}

# Test-double ONLY: smaller policy numbers so 15 requests exercise several
# trims. The BOUND itself is passed exactly like a real handle would.
zgph.RECLAIM_CACHED_FLOOR_BYTES = 2 * MIB
zgph.RECLAIM_MIN_REQUESTS_BETWEEN = 2


class _Pool:
    def __init__(self):
        self.base = 1 * MIB
        self.lease = 0
        self.used = self.base
        self.cache = 1 * MIB
        self.total = self.used + self.cache
        self.free_calls = 0

    def used_bytes(self):
        return self.used

    def total_bytes(self):
        return self.total

    def free_all_blocks(self):
        self.free_calls += 1
        if RELEASABLE:
            self.cache = 0
            self.total = self.used


POOL = _Pool()


def _boom(cp=None):
    raise RuntimeError("allocator counter unavailable")


if BREAK_BOUNDARY:
    zgph.sample_pool_counters = _boom


class _Event:
    _clock = [0.0]
    def __init__(self):
        self.stamp = None
    def record(self):
        _Event._clock[0] += 1.0
        self.stamp = _Event._clock[0]
    def elapsed_time(self, other):
        return float(other.stamp - self.stamp)


class _Runtime:
    def getDeviceProperties(self, i):
        return {{"name": "STUB GPU", "pciBusID": "0000:01:00.0"}}
    def getDevice(self):
        return 0
    def getDeviceCount(self):
        return 1
    def memGetInfo(self):
        return (2 * GIB, 4 * GIB)
    def deviceGetPCIBusId(self, i):
        return "0000:01:00.0"


LEASE_BYTES = 2 * 64 * 8   # 16*A_max of the leased coords array


def _asarray(a):
    n = int(np.asarray(a).nbytes)
    POOL.used += n
    if n == LEASE_BYTES:
        POOL.lease += n          # the P5 lease is LIVE for the whole pair
    POOL.total = max(POOL.total, POOL.used + POOL.cache)
    return np.array(a, copy=True)


def _asnumpy(a):
    # The request's transient arrays die here; the allocator keeps their blocks
    # (that is exactly the retention P8 bounds). The lease stays LIVE.
    POOL.used = POOL.base + POOL.lease
    POOL.cache += GROWTH
    POOL.total = POOL.used + POOL.cache
    return np.array(a, copy=True)


cupy = types.ModuleType("cupy")
cupy.__version__ = "stub"
cupy.cuda = types.SimpleNamespace(runtime=_Runtime(), Event=_Event)
cupy.asarray = _asarray
cupy.asnumpy = _asnumpy
cupy.get_default_memory_pool = lambda: POOL
cupyx = types.ModuleType("cupyx")
cupyx_scipy = types.ModuleType("cupyx.scipy")
cupyx_ndimage = types.ModuleType("cupyx.scipy.ndimage")
cupyx_ndimage.map_coordinates = (
    lambda a, c, order=1, mode="constant", cval=np.nan:
    scipy_map(np.asarray(a), np.asarray(c), order=order, mode=mode, cval=cval)
)
sys.modules["cupy"] = cupy
sys.modules["cupyx"] = cupyx
sys.modules["cupyx.scipy"] = cupyx_scipy
sys.modules["cupyx.scipy.ndimage"] = cupyx_ndimage

ctx = mp.get_context("spawn")
slots, max_src, max_area = 1, 64, 64
token = "p8reclaim_%d" % os.getpid()
names = [
    ("meta", slots * zgph._META_LEN * 4),
    ("src", slots * max_src * 8),
    ("coords", slots * 2 * max_area * 8),
    ("out", slots * max_area * 8),
    ("ctl", zgph._CTL_LEN * 4),
    ("stats", zgph.OWNER_STATS_BYTES),
    ("shape", zgph.OWNER_SHAPE_BYTES),
]
segs = [shm.SharedMemory(name="%s_%s" % (token, n), create=True, size=s)
        for n, s in names]
free_q = ctx.Queue()
free_q.put(0)
payload = {{
    "slots": slots,
    "max_src_px": max_src,
    "max_area_px": max_area,
    "device_bound_bytes": BOUND,
    "meta_name": segs[0].name,
    "src_name": segs[1].name,
    "coords_name": segs[2].name,
    "out_name": segs[3].name,
    "ctl_name": segs[4].name,
    "stats_name": segs[5].name,
    "shape_name": segs[6].name,
    "ev_req": [ctx.Event()],
    "ev_done": [ctx.Event()],
    "free_q": free_q,
    "req_q": ctx.Queue(),
    "stop": ctx.Event(),
}}
ready = ctx.Queue()
owner = threading.Thread(
    target=zgph._owner_main,
    args=(payload, {{"uuid": None, "pci_bus_id": None}}, ready),
    daemon=True,
)
owner.start()
startup_msg = ready.get(timeout=30)
client = zgph._Client(payload)
chw = np.stack([np.arange(64, dtype=np.float64).reshape(8, 8) + c
                for c in (0, 100, 200)])
coords = np.array([[0.0, 1.5, 3.2], [0.0, 2.5, 4.7]], dtype=np.float64)
expected = [scipy_map(chw[c], coords, order=1, mode="constant", cval=np.nan)
            for c in range(3)]
pairs_ok = 0
routes = []
for _pair in range(5):
    try:
        planes = list(client.map_channels(chw, coords))
        ok = all(np.allclose(planes[c], expected[c], equal_nan=True)
                 for c in range(3))
        pairs_ok += int(ok)
        routes.append("gpu" if ok else "wrong_values")
    except Exception as exc:
        routes.append("cpu_fallback:" + str(getattr(exc, "reason", exc)))
payload["stop"].set()
payload["req_q"].put(-1)
owner.join(30)
stats_view = np.ndarray((zgph.OWNER_STATS_WORDS,), dtype=np.float64,
                        buffer=segs[5].buf)
shape_view = np.ndarray((zgph.OWNER_SHAPE_WORDS,), dtype=np.float64,
                        buffer=segs[6].buf)
stats = zgph.read_owner_stats(stats_view)
shape = zgph.read_owner_shape(shape_view)
out = {{
    "owner_alive": owner.is_alive(),
    "ready_ok": bool(startup_msg.get("ok")),
    "pairs_ok": pairs_ok,
    "routes": routes,
    "stats": stats,
    "shape": shape,
    "pool_total": POOL.total,
    "pool_used": POOL.used,
    "free_calls": POOL.free_calls,
}}
client.close()
for s in segs:
    try:
        s.close()
        s.unlink()
    except Exception:
        pass
print(json.dumps(out))
'''


def _run_stub(tmp_path, *, bound=64 * _MIB, releasable=True,
              break_boundary=False, timeout=300):
    script = _OWNER_RECLAIM_STUB.format(
        src=SRC, bound=int(bound), releasable=releasable,
        break_boundary=break_boundary)
    path = tmp_path / "owner_reclaim_stub.py"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                          text=True, timeout=timeout)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_owner_loop_trims_and_preserves_the_lease(tmp_path):
    payload = _run_stub(tmp_path, releasable=True)
    assert payload["owner_alive"] is False
    assert payload["ready_ok"] is True
    assert payload["pairs_ok"] == 5
    assert payload["routes"] == ["gpu"] * 5

    stats = payload["stats"]
    assert stats["requests_done"] == 15
    # P5 lease unchanged: ONE coords upload per pair, two reuses each
    assert stats["coords_uploads"] == 5
    assert stats["coords_reused"] == 10

    reclaim = stats["pool_reclaim"]
    assert reclaim["state"] == "active"
    assert reclaim["fail_closed"] is False
    assert reclaim["fail_reason"] is None
    assert reclaim["bound_bytes"] == 64 * _MIB
    assert reclaim["bound_source"] == "admitted"
    assert reclaim["one_request_bytes"] == zgph.pool_request_peak_bytes(
        max_src_px=64, max_area_px=64)
    assert reclaim["attempts"] >= 2
    assert reclaim["releases"] == reclaim["attempts"]
    assert reclaim["ineffective"] == 0
    assert reclaim["released_total_bytes"] > 0
    # the trim re-read the LIVE bytes: the lease was still held
    assert reclaim["pool_used_after_bytes"] is not None
    assert reclaim["pool_used_after_bytes"] >= 0
    assert reclaim["seconds"]["sum"] is not None
    assert reclaim["reserved_after_bytes"] is not None
    assert reclaim["reserved_plus_next_vs_bound_ratio"] <= 1.0
    # leak-free: the final reservation never ran away
    assert payload["pool_total"] + reclaim["one_request_bytes"] <= (
        reclaim["bound_bytes"])
    assert payload["free_calls"] == reclaim["attempts"]
    # P7 still works next to the active guard
    assert payload["shape"]["probe_reads"] == 15
    assert payload["shape"]["probe_errors"] == 0


def test_owner_loop_fails_closed_and_client_maps_bounded_reason(tmp_path):
    payload = _run_stub(tmp_path, bound=8 * _MIB, releasable=False)
    assert payload["owner_alive"] is False
    assert payload["ready_ok"] is True
    assert 1 <= payload["pairs_ok"] < 5, payload["routes"]
    assert any(r.startswith("cpu_fallback:") for r in payload["routes"]), (
        payload["routes"])
    assert any("vram_reclaim_failed" in r for r in payload["routes"]), (
        payload["routes"])

    reclaim = payload["stats"]["pool_reclaim"]
    assert reclaim["fail_closed"] is True
    assert reclaim["state"] == "failed_closed"
    assert reclaim["fail_reason"] in ("pool_total_above_bound",
                                      "pool_no_capacity_next_request")
    assert reclaim["refused_requests"] > 0
    assert reclaim["reserved_after_bytes"] is not None
    assert payload["stats"]["requests_done"] < 15
    assert payload["stats"]["requests_failed"] >= reclaim["refused_requests"]


def test_owner_loop_boundary_exception_fails_closed(tmp_path):
    """A guard that cannot RUN must refuse, never be silently disabled."""
    payload = _run_stub(tmp_path, releasable=True, break_boundary=True)
    assert payload["owner_alive"] is False
    assert payload["ready_ok"] is True
    # the first request is served, the boundary then fails closed: the rest of
    # the run takes the CPU fallback instead of running unguarded
    assert payload["pairs_ok"] < 5, payload["routes"]
    reclaim = payload["stats"]["pool_reclaim"]
    assert reclaim["fail_closed"] is True
    assert reclaim["state"] == "failed_closed"
    assert reclaim["fail_reason"] == "reclaim_boundary_error"
    assert reclaim["refused_requests"] > 0
    assert any("vram_reclaim_failed" in r for r in payload["routes"]), (
        payload["routes"])


# ---------------------------------------------------------------------------
# 5. durable line + diagnostics + honest gauges
# ---------------------------------------------------------------------------
def test_reclaim_line_is_one_bounded_line():
    line = zph._render_gpu_reclaim_line({
        "available": True, "state": "active", "attempts": 12, "releases": 11,
        "ineffective": 1, "probe_errors": 0, "refused_requests": 0,
        "fail_closed": False, "fail_reason": None,
        "bound_bytes": 1278 * _MIB, "bound_source": "admitted",
        "one_request_bytes": 258 * _MIB,
        "reserved_before_bytes": 1100 * _MIB,
        "reserved_after_bytes": 800 * _MIB,
        "reserved_vs_bound_ratio": 0.626,
        "reserved_plus_next_vs_bound_ratio": 0.828,
        "released_total_bytes": 7000 * _MIB,
        "cached_before_bytes": 300 * _MIB, "cached_after_bytes": 0,
        "pool_used_after_bytes": 680 * _MIB,
        "peak_cached_bytes": 320 * _MIB, "cached_high_water_bytes": 256 * _MIB,
        "seconds": {"sum": 0.02, "max": 0.004},
    })
    assert line is not None
    assert "\n" not in line
    assert line.startswith("[ZEGRID][VRAMRECLAIM]")
    assert len(line) <= 900, "one line, not a dump"
    for needle in ("state=active", "attempts=12", "releases=11",
                   "fail_closed=0", "reason=none", "bound_MiB=1278.0",
                   "(admitted)", "next_req_MiB=258.0",
                   "reserved_MiB=1100.0->800.0", "reserved_vs_bound=0.626",
                   "cudaFree-class", "no memGetInfo", "never freed"):
        assert needle in line, needle
    assert zph._render_gpu_reclaim_line(None) is None
    assert zph._render_gpu_reclaim_line({}) is None
    assert zph._render_gpu_reclaim_line({"available": False}) is None


def test_diagnostics_advertise_the_guard():
    handle = zgph.GpuOwnerHandle(enabled=False, reason="gpu_not_requested")
    desc = handle.diagnostics()["profiling"]["pool_reclaim"]
    assert desc["schema"] == "zegrid-owner-pool-reclaim-p8"
    assert desc["guard"] == "reserved_total(used+cached)+one_request<=bound"
    assert desc["frees_live_arrays"] is False
    assert desc["memgetinfo_used"] is False
    assert desc["per_request_probes_synchronize"] is False
    assert desc["release_may_synchronize"] is True
    assert set(desc["fail_closed_reasons"]) == set(zgph._RECLAIM_FAIL_CODES)
    assert "vram_reclaim_failed" in zgph.BOUNDED_REASONS


def test_reclaim_stats_start_as_unknown_not_zero():
    stats = zgph._owner_stats_words()
    assert stats["reclaim_reserved_before"] == -1.0
    assert stats["reclaim_bytes_before"] == -1.0
    assert stats["reclaim_last_request"] == -1.0
    assert stats["reclaim_attempts"] == 0.0
    block = zgph._reclaim_block(stats)
    # an unwritten/zeroed segment is NOT a measured zero and NOT a healthy run
    assert block["reason"] == "reclaim_not_observed"
    assert block["state"] is None
    assert block["cached_before_bytes"] is None
    assert block["reserved_before_bytes"] is None
    assert block["bound_bytes"] is None
    assert block["bound_source"] is None
    assert block["one_request_bytes"] is None
    assert block["reserved_vs_bound_ratio"] is None
    # ... while a real (attached) owner publishes the envelope it uses
    stats["reclaim_bound_bytes"] = 1278 * _MIB
    stats["reclaim_bound_source"] = 1.0
    stats["reclaim_peak_request_bytes"] = 258 * _MIB
    stats["reclaim_high_water_bytes"] = 256 * _MIB
    stats["reclaim_state"] = 1.0
    stats["reclaim_reserved_after"] = 1100 * _MIB
    live = zgph._reclaim_block(stats)
    assert live["reason"] is None
    assert live["state"] == "active"
    assert live["bound_bytes"] == 1278 * _MIB
    assert live["bound_source"] == "admitted"
    assert live["one_request_bytes"] == 258 * _MIB
    assert live["reserved_vs_bound_ratio"] == 0.861
    assert live["attempts"] == 0
    # an inert backend is EXPLICIT, never "healthy with no requests"
    stats["reclaim_state"] = float(zgph._RECLAIM_STATE_INERT_NO_POOL)
    inert = zgph._reclaim_block(stats)
    assert inert["state"] == "inert_no_caching_pool"


# ---------------------------------------------------------------------------
# 6. optional native witness (tiny; skipped without a usable device)
# ---------------------------------------------------------------------------
def _native_device():
    try:
        import cupy as cp  # noqa: PLC0415

        free, _total = cp.cuda.runtime.memGetInfo()
    except Exception:  # noqa: BLE001 - no device/CuPy: witness is optional
        return None, 0, None
    return cp, int(free), cp.get_default_memory_pool()


def test_native_gpu_trim_preserves_a_live_array():
    cp, free, pool = _native_device()
    if cp is None or pool is None or free < 512 * _MIB:
        pytest.skip("no usable CUDA device / CuPy for the tiny native witness")
    n = (4 * _MIB) // 8
    live = cp.arange(n, dtype=cp.float64)          # 4 MiB LIVE (a lease stand-in)
    try:
        tmp = cp.arange(n, dtype=cp.float64) + 1.0  # 4 MiB transient, then dropped
        del tmp
        policy = zgph.PoolReclaimPolicy(
            peak_bytes=4 * _MIB, bound_bytes=256 * _MIB,
            floor_bytes=1, min_requests=1, min_drop_bytes=1,
        )
        res = zgph.reclaim_pool_blocks(cp, policy)
        assert res["attempted"] is True, res
        # the LIVE array survived the trim and still holds its values
        assert float(cp.asnumpy(live[-1])) == float(n - 1)
        assert res["used_after_bytes"] is not None
        assert res["used_after_bytes"] >= live.nbytes
    finally:
        del live
        try:
            pool.free_all_blocks()
        except Exception:  # noqa: BLE001
            pass
