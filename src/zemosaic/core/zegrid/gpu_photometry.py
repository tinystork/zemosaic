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
]

# ---------------------------------------------------------------- constants
SLOT_TIMEOUT_S = 2.0
DONE_TIMEOUT_S = 10.0
OWNER_JOIN_S = 5.0
PREFLIGHT_TIMEOUT_S = 60.0
READY_TIMEOUT_S = 60.0

#: Extra host bytes for the owner's protocol objects (queues/events/loop state)
#: on top of the MEASURED baseline of an equivalent preflight process.
OWNER_BASELINE_MARGIN_BYTES = 16 * 1024 * 1024
#: Fixed device headroom for kernels/allocator/pool above the modelled live set.
DEVICE_FIXED_OVERHEAD_BYTES = 64 * 1024 * 1024
#: Free-VRAM margin that must remain untouched after the modelled bound.
VRAM_HEADROOM_BYTES = 256 * 1024 * 1024
#: Live-set multiplier for allocator retention / temporaries (f64 out + f32 out).
DEVICE_LIVE_FACTOR = 2

PARITY_LABEL = "unqualified_empirical_f32"
SCOPE_LABEL = "pairs_interpolation_only"
CLIENT_PARCEL_PARITY = PARITY_LABEL
CLIENT_PARCEL_SCOPE = SCOPE_LABEL

# shared-meta columns (int32)
_M_STATE, _M_GEN, _M_SH, _M_SW, _M_A, _M_ERR = 0, 1, 2, 3, 4, 5
_META_LEN = 6
_META_BYTES = 4

_ST_EMPTY, _ST_REQ, _ST_DONE, _ST_ERR = 0, 1, 2, 3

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


class GpuPhotometryUnavailable(RuntimeError):
    """The GPU interpolation for THIS request is not usable (CPU fallback)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = str(reason)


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
                "device_live_bytes": 0, "channels": 0}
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
    }


# ---------------------------------------------------------------- preflight
def _preflight_main(q) -> None:  # pragma: no cover - runs in a child
    """Imports + CUDA context + device identity + measured baseline, then exits."""
    try:
        # Import EXACTLY what the owner imports and perform one tiny f64 map so
        # the measured peak already contains the cupyx module load, the allocator
        # pool and the first-call workspace (the residual margin is then small and
        # explicitly empirical, not a guess covering module load).
        import cupy as cp  # noqa: PLC0415
        from cupyx.scipy.ndimage import map_coordinates as _gmap  # noqa: PLC0415

        _a = np.arange(32 * 32, dtype=np.float64).reshape(32, 32)
        _c = np.array([[0.0, 1.5, 3.2], [0.0, 2.5, 4.7]], dtype=np.float64)
        _gmap(cp.asarray(_a), cp.asarray(_c), order=1, mode="constant",
              cval=np.nan)
        cp.cuda.get_current_stream().synchronize()

        from zemosaic.core.zegrid import gpu as zgpu  # noqa: PLC0415

        probe = zgpu.probe_gpu_backend(0)
        peak, counter = _process_peak_bytes()
        q.put({
            "ok": bool(probe.get("available")),
            "reason": probe.get("reason"),
            "baseline_peak_bytes": peak,
            "baseline_counter": counter,
            "device": probe,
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

    def close(self) -> None:
        for seg in self._shm:
            try:
                seg.close()
            except Exception:  # noqa: BLE001
                pass
        self._shm = []

    # -- the interpolation ----------------------------------------------
    def map_channel(self, src, coords, order=3, mode="constant", cval=0.0,
                    prefilter=True):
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
        try:
            slot = self.free_q.get(timeout=SLOT_TIMEOUT_S)
        except _queue.Empty:
            self._open_circuit()
            raise GpuPhotometryUnavailable("slot_acquire_timeout") from None
        if not isinstance(slot, int) or slot < 0 or slot >= self.slots:
            self._open_circuit()
            raise GpuPhotometryUnavailable("slot_invalid")

        gen = int(self.meta[slot, _M_GEN]) + 1
        try:
            self.meta[slot, _M_GEN] = gen
            self.meta[slot, _M_SH] = int(src_arr.shape[0])
            self.meta[slot, _M_SW] = int(src_arr.shape[1])
            self.meta[slot, _M_A] = n_out
            self.meta[slot, _M_ERR] = 0
            self.src[slot, :n_src] = src_arr.reshape(-1)
            self.coords[slot, :, :n_out] = coords_arr
            self.meta[slot, _M_STATE] = _ST_REQ
            self.ev_done[slot].clear()
            self.ev_req[slot].set()
            self.req_q.put(slot)
        except Exception as exc:  # noqa: BLE001
            self._quarantine(slot, "submit")
            raise GpuPhotometryUnavailable(
                f"submit_failed:{type(exc).__name__}") from None

        if not self.ev_done[slot].wait(DONE_TIMEOUT_S):
            self._quarantine(slot, "timeout")
            raise GpuPhotometryUnavailable("owner_timeout")
        if int(self.meta[slot, _M_GEN]) != gen:
            self._quarantine(slot, "generation")
            raise GpuPhotometryUnavailable("generation_mismatch")
        if int(self.meta[slot, _M_STATE]) != _ST_DONE:
            self._quarantine(slot, "owner_error")
            raise GpuPhotometryUnavailable("owner_error")

        values = self.out[slot, :n_out].copy()
        self.ev_done[slot].clear()
        self.meta[slot, _M_STATE] = _ST_EMPTY
        try:
            self.free_q.put(slot)
        except Exception:  # noqa: BLE001 - losing a slot must not be silent
            self._open_circuit()
        return values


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


def reproject_via_client(chw, cropped_wcs, patch_wcs, patch_shape_hw):
    """Reproject with the product's own fast path, interpolation on the GPU.

    Raises :class:`GpuPhotometryUnavailable` for any GPU-side problem so the
    caller can run the historical CPU path on the SAME decoded array.
    """
    client = _CLIENT
    if client is None:
        raise GpuPhotometryUnavailable("no_client")
    if not zxe.fast_path_eligible(cropped_wcs, patch_wcs):
        raise GpuPhotometryUnavailable("geometry_not_eligible")
    return zxe.reproject_cropped_fast(
        chw, cropped_wcs, patch_wcs, patch_shape_hw, map_fn=client.map_channel
    )


# ---------------------------------------------------------------- owner
def _owner_main(payload: dict, expected: dict, conn) -> None:  # pragma: no cover
    """Module-level, spawn-safe owner loop (one GPU, one process)."""
    try:
        import cupy as cp  # noqa: PLC0415
        from cupyx.scipy.ndimage import map_coordinates as gmap  # noqa: PLC0415

        runtime = cp.cuda.runtime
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
        conn.put({"ok": ok, "reason": reason, "identity": identity})
        if not ok:
            conn.close()
            return

        # attach the parent-created slots
        segs = []
        def _attach(name, size):
            seg = _shm.SharedMemory(name=name)
            segs.append(seg)
            return seg

        meta_seg = _attach(payload["meta_name"], payload["slots"] * _META_LEN * _META_BYTES)
        src_seg = _attach(payload["src_name"], payload["slots"] * payload["max_src_px"] * 8)
        coords_seg = _attach(payload["coords_name"], payload["slots"] * 2 * payload["max_area_px"] * 8)
        out_seg = _attach(payload["out_name"], payload["slots"] * payload["max_area_px"] * 8)
        ctl_seg = _attach(payload["ctl_name"], _CTL_LEN * _META_BYTES)

        meta = np.ndarray((payload["slots"], _META_LEN), dtype=np.int32, buffer=meta_seg.buf)
        src_buf = np.ndarray((payload["slots"], payload["max_src_px"]), dtype=np.float64,
                             buffer=src_seg.buf)
        coords_buf = np.ndarray((payload["slots"], 2, payload["max_area_px"]),
                                dtype=np.float64, buffer=coords_seg.buf)
        out_buf = np.ndarray((payload["slots"], payload["max_area_px"]), dtype=np.float64,
                             buffer=out_seg.buf)
        ctl = np.ndarray((_CTL_LEN,), dtype=np.int32, buffer=ctl_seg.buf)

        ev_req = list(payload["ev_req"])
        ev_done = list(payload["ev_done"])
        req_q = payload["req_q"]
        stop = payload["stop"]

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
                d_src = cp.asarray(src_buf[slot, : sh * sw].reshape(sh, sw))
                d_coords = cp.asarray(coords_buf[slot, :, :a])
                values = gmap(d_src, d_coords, order=1, mode="constant", cval=np.nan)
                out_buf[slot, :a] = cp.asnumpy(values)
                if int(meta[slot, _M_GEN]) != gen:  # overwritten while working
                    ctl[_C_OWNER_ERRORS] += 1
                    continue
                meta[slot, _M_STATE] = _ST_DONE
            except Exception:  # noqa: BLE001 - a bad request must not kill the owner
                ctl[_C_OWNER_ERRORS] += 1
                meta[slot, _M_STATE] = _ST_ERR
            finally:
                try:
                    ev_done[slot].set()
                except Exception:  # noqa: BLE001
                    pass
        for seg in segs:
            try:
                seg.close()
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        try:
            conn.put({"ok": False,
                      "reason": f"owner_init_failed:{type(exc).__name__}"})
        except Exception:  # noqa: BLE001
            pass
    finally:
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
    vram_free_bytes: int | None = None
    owner_pid: int | None = None
    owner_identity: dict = field(default_factory=dict)
    preflight: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    _ctx: Any = None
    _proc: Any = None
    _queues: list = field(default_factory=list)
    _segments: list = field(default_factory=list)
    _payload: dict | None = None
    _client: _Client | None = None
    closed: bool = False

    def client_payload(self) -> dict | None:
        return self._payload if self.enabled else None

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
            "vram_free_bytes": self.vram_free_bytes,
            "workers": int(self.workers),
            "preflight": {
                k: v for k, v in (self.preflight or {}).items()
                if k in ("ok", "reason", "baseline_peak_bytes", "baseline_counter")
            },
            "timings": dict(self.timings),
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

    def _refuse(reason: str, **extra) -> GpuOwnerHandle:
        handle = GpuOwnerHandle(enabled=False, reason=reason,
                                workers=int(workers or 1), slots=0,
                                slot_bytes=int(req["slot_bytes"]),
                                staging_bytes=int(req["staging_bytes"]),
                                coexisting_bytes=int(_coexisting),
                                timings={"decide_s": time.perf_counter() - t_start})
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

    # ---- VRAM bound ----
    vram_free = device.get("vram_free_bytes")
    device_bound = int(req["device_live_bytes"]) * DEVICE_LIVE_FACTOR + DEVICE_FIXED_OVERHEAD_BYTES
    if vram_free is None or int(vram_free) < device_bound + VRAM_HEADROOM_BYTES:
        return _refuse("vram_insufficient", preflight=pre,
                       device_bound_bytes=int(device_bound), vram_free_bytes=vram_free)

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
                       device_bound_bytes=int(device_bound), vram_free_bytes=vram_free)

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
        ):
            seg = _shm.SharedMemory(name=f"{_SHM_PREFIX}_{suffix}_{token}",
                                    create=True, size=size)
            created["segments"].append(seg)
        meta_seg, src_seg, coords_seg, out_seg, ctl_seg = created["segments"]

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
            "meta_name": meta_seg.name,
            "src_name": src_seg.name,
            "coords_name": coords_seg.name,
            "out_name": out_seg.name,
            "ctl_name": ctl_seg.name,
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
        proc.start()
    except Exception as exc:  # noqa: BLE001 - one funnel, no orphan
        reason = (
            f"owner_spawn_failed:{type(exc).__name__}"
            if created["segments"] and payload is not None
            else f"shm_primitives_unavailable:{type(exc).__name__}"
        )
        _cleanup_created(created)
        return _refuse(reason, preflight=pre)

    ready_payload = None
    try:
        ready_payload = ready.get(timeout=READY_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001
        ready_payload = {"ok": False,
                         "reason": f"owner_ready_timeout:{type(exc).__name__}"}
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
        handle = _refuse(
            str(reason), preflight=pre,
            owner_identity=failed_identity,
            owner_pid=failed_identity.get("pid"),
        )
        handle._proc = created["proc"]
        handle._queues = list(created["queues"])
        handle._segments = list(created["segments"])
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
        vram_free_bytes=int(vram_free) if vram_free is not None else None,
        owner_pid=identity.get("pid"),
        owner_identity=identity,
        preflight=pre,
        timings={"decide_s": time.perf_counter() - t_start},
        _ctx=ctx,
        _proc=proc,
        _queues=list(created["queues"]),
        _segments=list(created["segments"]),
        _payload=payload,
    )
    return handle
