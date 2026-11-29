"""ZM-HOST-OVERHEAD-RECOVERY — narrow host-allocation failure classification.

Only a REAL host allocation failure of the running process is handled here:

* NumPy's ``_ArrayMemoryError`` (raised by ``np.array(copy=True)``,
  ``np.nanstd`` -> ``np.nanvar`` etc.);
* the exact builtin ``MemoryError`` (``type(exc) is MemoryError``).

Everything else is deliberately NOT retried by this module: CUDA OOM
(``cupy.cuda.memory.OutOfMemoryError``), a software credit refusal
(:class:`parallel.PipelineCreditRefused`), a disk/contract error, a science
error, a durable-commit failure or a cancellation. Those keep their primary
classification and must never be turned into a host-allocation retry.

The retry geometry is a pure, strictly-decreasing walk over the PRE-EXISTING
declared GPU ladder. It never invents a tile, never grows one and is bounded by
``MAX_RETRIES``. Persisting the cap before execution and the exactly-once
durable commit are the caller's mechanisms; this module only decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

MIB = 1024 * 1024
GIB = 1024 ** 3

SCHEMA = "zegrid-host-allocation-recovery-v1"

#: At most two retries after the initial attempt, with strict descent.
MAX_RETRIES = 2
#: The qualified GPU ladder floor; never retried below it.
RETRY_FLOOR_PX = 32

KIND_NUMPY_ARRAY = "numpy_array_memory_error"
KIND_BUILTIN = "builtin_memory_error"

#: The ONE consumer-side origin this module handled historically.
ORIGIN_CONSUMER_WORKSPACE = "consumer_workspace"
#: The bounded CPU cache-preparation origin (producer side of the pipeline).
ORIGIN_CACHE_PREPARATION = "cache_preparation"
#: The known CPU cache-preparation call sites. Provenance is STRUCTURAL: a
#: wrapper is trusted only when it names one of these fixed stages AND the
#: known worker callable. No message text is ever parsed.
CACHE_STAGE_SOURCE_FRAME_PREPARE = "cache_source_frame_prepare"
CACHE_STAGES = (CACHE_STAGE_SOURCE_FRAME_PREPARE,)
CACHE_WORKER_NAME = "zemosaic.zemosaic_zegrid_mode._cell_cache_frame_worker"

__all__ = [
    "SCHEMA",
    "MAX_RETRIES",
    "RETRY_FLOOR_PX",
    "KIND_NUMPY_ARRAY",
    "KIND_BUILTIN",
    "ORIGIN_CONSUMER_WORKSPACE",
    "ORIGIN_CACHE_PREPARATION",
    "CACHE_STAGE_SOURCE_FRAME_PREPARE",
    "CACHE_STAGES",
    "CACHE_WORKER_NAME",
    "HostAllocationFailure",
    "CachePreparationFailure",
    "CachePreparationAllocationError",
    "WorkerRetryStep",
    "HostAllocationRecoveryError",
    "RetryExhaustedError",
    "RetryFloorError",
    "RetryWorkerFloorError",
    "CacheDirJoinUnverifiedError",
    "classify_host_allocation_failure",
    "classify_cache_preparation_failure",
    "is_host_allocation_error",
    "release_exception_references",
    "is_cuda_oom",
    "next_lower_rung",
    "plan_decreasing_retry",
    "plan_worker_reduction",
    "run_with_host_allocation_retry",
    "validate_ladder",
]


class HostAllocationRecoveryError(RuntimeError):
    """Base class for bounded host-allocation recovery refusals."""


class RetryExhaustedError(HostAllocationRecoveryError):
    """The bounded retry allowance for this cell is spent."""


class RetryFloorError(HostAllocationRecoveryError):
    """No strictly smaller PRE-EXISTING rung remains: terminal, no retry."""


class RetryWorkerFloorError(HostAllocationRecoveryError):
    """The cache worker set is already at its floor: terminal, no retry."""


class CacheDirJoinUnverifiedError(RuntimeError):
    """A cache directory whose previous worker pool was NOT positively joined.

    Raised BEFORE any reuse, wipe or rebuild of that directory: a child that was
    never joined may still be writing into it. This is a typed, terminal refusal
    (never a host-allocation retry, never a generic CPU fallback trigger).
    """

    def __init__(
        self,
        message: str = "cache directory join is unverified",
        *,
        cache_dir=None,
    ) -> None:
        super().__init__(str(message))
        self.cache_dir = None if cache_dir is None else str(cache_dir)


@dataclass(frozen=True)
class HostAllocationFailure:
    """The narrow, observable facts of one host allocation failure."""

    kind: str
    error_type: str
    message: str
    requested_bytes: int | None = None
    shape: tuple[int, ...] | None = None
    dtype: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "kind": self.kind,
            "error_type": self.error_type,
            "message": self.message,
            "requested_bytes": self.requested_bytes,
            "shape": None if self.shape is None else list(self.shape),
            "dtype": self.dtype,
        }


def _type_name(exc: BaseException) -> str:
    cls = type(exc)
    module = getattr(cls, "__module__", "") or ""
    name = getattr(cls, "__qualname__", cls.__name__)
    return f"{module}.{name}" if module else name


def is_cuda_oom(exc: BaseException) -> bool:
    """True for a CUDA/device OOM (which is NOT a host allocation failure)."""
    name = type(exc).__name__
    module = (getattr(type(exc), "__module__", "") or "").lower()
    if name in ("OutOfMemoryError", "CUDAMemoryError", "CudaOutOfMemoryError"):
        if "cupy" in module or "torch" in module or "cuda" in module:
            return True
    # CuPy wraps the real error class in some environments.
    for chain in _exception_chain(exc):
        cname = type(chain).__name__
        cmodule = (getattr(type(chain), "__module__", "") or "").lower()
        if cname == "OutOfMemoryError" and (
            "cupy" in cmodule or "torch" in cmodule or "cuda" in cmodule
        ):
            return True
    return False


def _exception_chain(exc: BaseException) -> Iterable[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _numpy_allocation_details(exc: BaseException) -> dict[str, Any]:
    details: dict[str, Any] = {}
    size = getattr(exc, "allocation_size", None)
    if not isinstance(size, int) or isinstance(size, bool):
        # NumPy 2.x exposes ``_total_size`` instead of ``allocation_size``.
        size = getattr(exc, "_total_size", None)
    if isinstance(size, int) and not isinstance(size, bool) and size >= 0:
        details["requested_bytes"] = int(size)
    shape = getattr(exc, "shape", None)
    if shape is not None:
        try:
            details["shape"] = tuple(int(v) for v in shape)
        except (TypeError, ValueError):
            pass
    dtype = getattr(exc, "dtype", None)
    if dtype is not None:
        details["dtype"] = str(dtype)
    return details


def classify_host_allocation_failure(
    exc: BaseException | None,
    *,
    allow_chain: bool = True,
) -> HostAllocationFailure | None:
    """Return the narrow failure record, or ``None`` for every other error.

    Order matters: a CUDA OOM is refused first, then NumPy's
    ``_ArrayMemoryError``, then the exact builtin ``MemoryError``. A subclass of
    ``MemoryError`` that is not NumPy is not assumed to be a host allocation
    failure (it could be a library-specific wrapper) unless it is the exact
    builtin type.

    ``allow_chain=False`` classifies ONLY the top exception. Provenance code
    must use that mode: a science error that happens to wrap a ``MemoryError``
    in its cause is not a consumer allocation failure.
    """
    if exc is None or not isinstance(exc, BaseException):
        return None
    if is_cuda_oom(exc):
        return None
    nodes = [exc] if not allow_chain else list(_exception_chain(exc))
    if allow_chain:
        for chain in nodes:
            if is_cuda_oom(chain):
                return None
    for chain in nodes:
        cls = type(chain)
        module = (getattr(cls, "__module__", "") or "").lower()
        name = getattr(cls, "__qualname__", cls.__name__)
        if name == "_ArrayMemoryError" and module.startswith("numpy"):
            return HostAllocationFailure(
                kind=KIND_NUMPY_ARRAY,
                error_type=_type_name(chain),
                message=str(chain),
                **_numpy_allocation_details(chain),
            )
        if name == "MemoryError" and module in ("", "builtins") and cls is MemoryError:
            return HostAllocationFailure(
                kind=KIND_BUILTIN,
                error_type=_type_name(chain),
                message=str(chain),
            )
    return None


def is_host_allocation_error(exc: BaseException | None) -> bool:
    return classify_host_allocation_failure(exc) is not None


def release_exception_references(exc: BaseException | None) -> int:
    """Drop traceback/cause/context references from an exception chain.

    A traceback keeps the frames (and therefore their local arrays) alive. A
    bounded retry MUST release those references BEFORE the next attempt instead
    of treating ``gc.collect``/``empty_pool`` as proof. The lightweight
    :class:`HostAllocationFailure` record is extracted first by the caller.
    Returns the number of exception objects detached.
    """
    if not isinstance(exc, BaseException):
        return 0
    nodes = list(_exception_chain(exc))
    for node in nodes:
        try:
            node.__traceback__ = None
        except Exception:
            pass
        try:
            node.__cause__ = None
        except Exception:
            pass
        try:
            node.__context__ = None
        except Exception:
            pass
    return len(nodes)


# ---------------------------------------------------------------------------
# Producer-side (CPU cache preparation) provenance
# ---------------------------------------------------------------------------
#
# A cache-build worker runs in a CHILD process and decodes a FULL source frame
# before cropping/reprojecting it. Its host allocation failure is therefore a
# real producer-side event, not a consumer workspace failure and not proof of
# GPU/VRAM pressure. The child extracts the narrow facts itself and raises the
# typed wrapper below; the parent NEVER re-derives provenance from message text
# or from an arbitrary ``__cause__`` chain.


class CachePreparationAllocationError(RuntimeError):
    """Typed host allocation failure raised INSIDE a known cache worker.

    Only two call sites raise it (the cache frame worker and the cache builder
    that annotates the Cell identity). Every field is a small pickle-safe
    primitive/record: the failing arrays and the original traceback are NOT
    retained, so the wrapper survives process serialization and a bounded retry
    without keeping the failed attempt's buffers alive.

    All keyword arguments are optional so the class pickles through the default
    ``BaseException`` reduction (``type(message)`` + ``__dict__``) in BOTH
    directions, including ``multiprocessing`` spawn children.
    """

    def __init__(
        self,
        message: str = "cache preparation host allocation failed",
        *,
        failure=None,
        cell_id=None,
        frame_index=None,
        frame_id=None,
        stage=None,
        worker=None,
        transported: bool = False,
        cache_dir=None,
        cache_workers=None,
        pool_shutdown=None,
        attempt: int = 0,
    ) -> None:
        super().__init__(str(message))
        self.failure = None if failure is None else dict(failure)
        self.cell_id = None if cell_id is None else str(cell_id)
        self.frame_index = None if frame_index is None else int(frame_index)
        self.frame_id = None if frame_id is None else str(frame_id)
        self.stage = None if stage is None else str(stage)
        self.worker = None if worker is None else str(worker)
        self.transported = bool(transported)
        self.cache_dir = None if cache_dir is None else str(cache_dir)
        self.cache_workers = (
            None if cache_workers is None else int(cache_workers)
        )
        self.pool_shutdown = (
            None if pool_shutdown is None else dict(pool_shutdown)
        )
        self.attempt = int(attempt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": _type_name(self),
            "message": str(self),
            "failure": None if self.failure is None else dict(self.failure),
            "cell_id": self.cell_id,
            "inner_frame_index": self.frame_index,
            "inner_frame_id": self.frame_id,
            "stage": self.stage,
            "worker": self.worker,
            "transported": bool(self.transported),
            "cache_dir": self.cache_dir,
            "cache_workers": self.cache_workers,
            "pool_shutdown": (
                None if self.pool_shutdown is None else dict(self.pool_shutdown)
            ),
            "attempt": int(self.attempt),
        }


@dataclass(frozen=True)
class CachePreparationFailure:
    """The verified producer-side record used for retry eligibility."""

    failure: HostAllocationFailure
    cell_id: str | None
    frame_index: int | None
    frame_id: str | None
    stage: str
    worker: str | None
    cache_workers: int | None
    pool_shutdown: dict | None
    transported: bool
    attempt: int
    cache_dir: str | None = None

    @property
    def pool_join_verified(self) -> bool:
        """True ONLY with a positive join proof from the owning map.

        ``None``/missing/unknown is NOT proof. Cleanup of a partial cache and
        any retry MUST be gated on this: a child that was not joined may still
        be writing.
        """
        return bool(
            isinstance(self.pool_shutdown, dict)
            and self.pool_shutdown.get("completed") is True
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "origin": ORIGIN_CACHE_PREPARATION,
            "failure": self.failure.to_dict(),
            "cell_id": self.cell_id,
            "inner_frame_index": self.frame_index,
            "inner_frame_id": self.frame_id,
            "stage": self.stage,
            "worker": self.worker,
            "cache_workers": self.cache_workers,
            "pool_shutdown": (
                None if self.pool_shutdown is None else dict(self.pool_shutdown)
            ),
            "pool_join_verified": bool(self.pool_join_verified),
            "transported": bool(self.transported),
            "attempt": int(self.attempt),
            "cache_dir": self.cache_dir,
        }


def _host_failure_from_facts(raw: Any) -> HostAllocationFailure | None:
    """Rebuild the lightweight record from DECLARED facts only.

    The dict must be the exact shape :meth:`HostAllocationFailure.to_dict`
    produces for one of the two accepted kinds. Nothing else is inferred.
    """
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind")
    if kind not in (KIND_NUMPY_ARRAY, KIND_BUILTIN):
        return None
    error_type = raw.get("error_type")
    message = raw.get("message")
    if not isinstance(error_type, str) or not isinstance(message, str):
        return None
    requested = raw.get("requested_bytes")
    if requested is not None and (
        isinstance(requested, bool)
        or not isinstance(requested, int)
        or requested < 0
    ):
        return None
    shape_raw = raw.get("shape")
    shape = None
    if shape_raw is not None:
        if not isinstance(shape_raw, (list, tuple)) or not shape_raw:
            return None
        try:
            shape = tuple(int(v) for v in shape_raw)
        except (TypeError, ValueError):
            return None
    dtype = raw.get("dtype")
    if dtype is not None and not isinstance(dtype, str):
        return None
    return HostAllocationFailure(
        kind=str(kind),
        error_type=error_type,
        message=message,
        requested_bytes=requested,
        shape=shape,
        dtype=dtype,
    )


def _is_parallel_task_error(exc: BaseException) -> bool:
    """Exact identity of the known ``parallel.pmap`` transport wrapper."""
    try:
        from .parallel import ParallelTaskError
    except Exception:  # pragma: no cover - import-order defensive
        return False
    return isinstance(exc, ParallelTaskError)


def _unwrap_cache_wrapper(
    exc: BaseException,
) -> CachePreparationAllocationError | None:
    """Return the typed cache wrapper, unwrapping ONLY the known transport.

    A plain ``MemoryError`` cause, a ``PipelineError``, a pool death or any
    other wrapper is deliberately NOT searched: those are not producer cache
    allocation provenance.
    """
    if isinstance(exc, CachePreparationAllocationError):
        return exc
    if _is_parallel_task_error(exc):
        original = getattr(exc, "original", None)
        if isinstance(original, CachePreparationAllocationError):
            return original
    return None


def classify_cache_preparation_failure(
    exc: BaseException | None,
) -> CachePreparationFailure | None:
    """Narrow producer cache-preparation classification (never textual).

    Accepts the typed wrapper directly or wrapped by the ONE known
    :class:`parallel.ParallelTaskError` transport (direct call and serialized
    child error alike). A CUDA OOM, a missing/foreign stage, a wrong worker
    identity or malformed facts all return ``None`` so the caller keeps the
    primary failure and performs no retry.
    """
    if exc is None or not isinstance(exc, BaseException):
        return None
    if is_cuda_oom(exc):
        return None
    wrapper = _unwrap_cache_wrapper(exc)
    if wrapper is None:
        return None
    if is_cuda_oom(wrapper):
        return None
    if wrapper.stage not in CACHE_STAGES:
        return None
    if wrapper.worker is not None and wrapper.worker != CACHE_WORKER_NAME:
        return None
    host = _host_failure_from_facts(wrapper.failure)
    if host is None:
        return None
    return CachePreparationFailure(
        failure=host,
        cell_id=wrapper.cell_id,
        frame_index=wrapper.frame_index,
        frame_id=wrapper.frame_id,
        stage=str(wrapper.stage),
        worker=wrapper.worker,
        cache_workers=wrapper.cache_workers,
        pool_shutdown=(
            None if wrapper.pool_shutdown is None else dict(wrapper.pool_shutdown)
        ),
        transported=bool(wrapper.transported),
        attempt=int(wrapper.attempt),
        cache_dir=wrapper.cache_dir,
    )


@dataclass(frozen=True)
class WorkerRetryStep:
    """One strictly decreasing cache-worker step (the producer-side control)."""

    attempt: int
    from_workers: int
    to_workers: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": int(self.attempt),
            "from_cache_workers": int(self.from_workers),
            "to_cache_workers": int(self.to_workers),
        }


def plan_worker_reduction(
    *,
    current_workers: int,
    attempts_used: int,
    max_retries: int = MAX_RETRIES,
    floor_workers: int = 1,
) -> WorkerRetryStep:
    """Next STRICTLY smaller cache worker set, or a typed refusal.

    Worker reduction (not a GPU tile shrink) is the relevant control for a
    full-frame CPU decode, so the walk is a deterministic halving down to the
    single-worker floor. It never invents a larger set and never exceeds the
    shared per-Cell retry cap.
    """
    used = int(attempts_used)
    maximum = int(max_retries)
    if used < 0 or maximum < 0:
        raise HostAllocationRecoveryError("attempt counters must be >= 0")
    if used >= maximum:
        raise RetryExhaustedError(
            f"host allocation retry budget exhausted ({used}/{maximum})"
        )
    current = int(current_workers)
    floor = max(1, int(floor_workers))
    if current <= floor:
        raise RetryWorkerFloorError(
            f"cache worker set already at its floor ({current}); terminal "
            "host-allocation refusal"
        )
    target = max(floor, current // 2)
    if target >= current:
        raise RetryWorkerFloorError(
            f"no strictly smaller cache worker set below {current}; terminal"
        )
    return WorkerRetryStep(
        attempt=used + 1, from_workers=current, to_workers=int(target)
    )


def validate_ladder(ladder: Iterable[int]) -> tuple[int, ...]:
    """Validate a PRE-EXISTING strictly descending rung list."""
    raw = tuple(ladder)
    if not raw:
        raise HostAllocationRecoveryError("retry ladder is empty")
    if any(isinstance(t, bool) or not isinstance(t, int) for t in raw):
        raise HostAllocationRecoveryError("retry ladder must contain plain ints")
    rungs = tuple(int(t) for t in raw)
    if any(t <= 0 for t in rungs):
        raise HostAllocationRecoveryError("retry ladder rungs must be positive")
    if any(b >= a for a, b in zip(rungs, rungs[1:])):
        raise HostAllocationRecoveryError(
            f"retry ladder must be strictly descending, got {rungs}"
        )
    return rungs


def next_lower_rung(
    current_tile: int,
    ladder: Iterable[int],
    *,
    floor_px: int = RETRY_FLOOR_PX,
) -> int | None:
    """The next rung STRICTLY below ``current_tile`` at or above the floor."""
    current = int(current_tile)
    floor = int(floor_px)
    for rung in validate_ladder(ladder):
        if rung < current and rung >= floor:
            return int(rung)
    return None


@dataclass(frozen=True)
class RetryStep:
    attempt: int
    from_tile_px: int
    to_tile_px: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": int(self.attempt),
            "from_tile_px": int(self.from_tile_px),
            "to_tile_px": int(self.to_tile_px),
        }


def plan_decreasing_retry(
    *,
    current_tile_px: int,
    executed_tile_px: int | None,
    ladder: Iterable[int],
    attempts_used: int,
    max_retries: int = MAX_RETRIES,
    floor_px: int = RETRY_FLOOR_PX,
) -> RetryStep:
    """Return the next strictly smaller rung, or raise a typed refusal.

    ``executed_tile_px`` is the tile the FAILED attempt actually ran with (it
    may differ from the current planned tile after an earlier shrink). A retry
    can only move DOWN from it.
    """
    used = int(attempts_used)
    maximum = int(max_retries)
    if used < 0 or maximum < 0:
        raise HostAllocationRecoveryError("attempt counters must be >= 0")
    if used >= maximum:
        raise RetryExhaustedError(
            f"host allocation retry budget exhausted ({used}/{maximum})"
        )
    base = int(current_tile_px if executed_tile_px is None else executed_tile_px)
    lower = next_lower_rung(base, ladder, floor_px=int(floor_px))
    if lower is None:
        raise RetryFloorError(
            f"no strictly smaller pre-existing rung below tile {base} "
            f"(floor {int(floor_px)}); terminal host-allocation refusal"
        )
    return RetryStep(attempt=used + 1, from_tile_px=base, to_tile_px=int(lower))


def run_with_host_allocation_retry(
    *,
    initial_tile_px: int,
    ladder: Iterable[int],
    run_once: Any,
    on_failure: Any = None,
    on_retry: Any = None,
    max_retries: int = MAX_RETRIES,
    floor_px: int = RETRY_FLOOR_PX,
) -> Any:
    """Bounded, strictly decreasing host-allocation retry loop.

    ``run_once(tile_px, attempt)`` performs ONE attempt: a fresh pipeline, the
    same cell identity/backend and the supplied tile. On a NARROW host
    allocation failure only, the loop asks :func:`plan_decreasing_retry` for a
    smaller PRE-EXISTING rung, calls ``on_retry(failure, step, attempts)`` (the
    caller persists the cap and re-admits), then calls ``run_once`` again.
    Every other exception propagates unchanged. ``on_failure`` is called for
    every attempt failure, including non-host ones, for diagnostics only.

    The first attempt is counted as attempt 0; at most ``max_retries`` further
    attempts are made.
    """
    if not callable(run_once):
        raise HostAllocationRecoveryError("run_once must be callable")
    attempts = 0
    tile = int(initial_tile_px)
    while True:
        try:
            return run_once(tile, attempts)
        except BaseException as exc:
            failure = classify_host_allocation_failure(exc)
            if on_failure is not None:
                on_failure(exc, failure, attempts, tile)
            if failure is None:
                raise
            step = plan_decreasing_retry(
                current_tile_px=tile,
                executed_tile_px=None,
                ladder=ladder,
                attempts_used=attempts,
                max_retries=max_retries,
                floor_px=floor_px,
            )
            if on_retry is not None:
                on_retry(failure, step, attempts)
            attempts += 1
            tile = int(step.to_tile_px)
