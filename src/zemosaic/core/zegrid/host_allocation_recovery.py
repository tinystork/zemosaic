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

__all__ = [
    "SCHEMA",
    "MAX_RETRIES",
    "RETRY_FLOOR_PX",
    "KIND_NUMPY_ARRAY",
    "KIND_BUILTIN",
    "HostAllocationFailure",
    "HostAllocationRecoveryError",
    "RetryExhaustedError",
    "RetryFloorError",
    "classify_host_allocation_failure",
    "is_host_allocation_error",
    "release_exception_references",
    "is_cuda_oom",
    "next_lower_rung",
    "plan_decreasing_retry",
    "run_with_host_allocation_retry",
    "validate_ladder",
]


class HostAllocationRecoveryError(RuntimeError):
    """Base class for bounded host-allocation recovery refusals."""


class RetryExhaustedError(HostAllocationRecoveryError):
    """The bounded retry allowance for this cell is spent."""


class RetryFloorError(HostAllocationRecoveryError):
    """No strictly smaller PRE-EXISTING rung remains: terminal, no retry."""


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
