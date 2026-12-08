# PHOTO-2B M2 — experimental GPU pairs-interpolation owner (beta, unqualified)

* mission `ZM-PHOTO-2B-20261208`, task `PHOTO2B-INT-OWNER-1`
* status: **EXPERIMENTAL integration implemented and validated locally**; parity is
  empirical and unqualified, there is no performance claim, and the Windows
  RTX 3070 target is **not** verified here.

## 1. What moves to the GPU (and what does not)

Only the **per-channel bilinear interpolation of the global-gauge pairs pass** may
run on the GPU. Still CPU, unchanged: WCS (`pixel_to_pixel`), `coords`,
`_clip_coords`, `reset`, the channel-0 geometric mask, the float32 cast/invalid
masking, counts, reference selection/reprojection, `prepare_canonical_inputs`,
`normalize_canonical_images`, `compute_canonical_quality_weights`, rejection.

The adapter implements exactly the scipy call signature (`float64` in/out,
`order=1`, `mode="constant"`, `cval=NaN`) and is injected into the product's own
`execution.reproject_cropped_fast(..., map_fn=...)`.

## 2. How it is activated — the EXISTING toggle, no separate switch

There is **no dedicated "GPU photometry" checkbox or config key**. The path rides
the ordinary System toggle `use_gpu_phase5` + `gpu_selector` / `gpu_id_phase5`:

```
checkbox + selector -> resolve_gpu_preference -> M1 device verification
  -> gpu_context -> _gpu_photometry_authority() -> compute_global_gauge(
       gpu_photometry=...) -> gpu_photometry.activate() -> owner
```

So a user who ticks the ordinary GPU checkbox on an eligible machine gets an
**experimental, parity-unqualified** interpolation in the scientific gauge. It is
labelled as such in the run log (`experimental, parity unqualified`), in the
manifest (`gauge_diagnostics.gpu_photometry.parity = "unqualified_empirical_f32"`,
`scope = "pairs_interpolation_only"`), and here. Any failure falls back to the
historical CPU reprojection of the same decoded array. The Owner explicitly chose
this (no second opt-in).

## 3. Admission — measured peak, never current RSS

Before any slot is allocated:

1. a short-lived **preflight owner** process imports the product, `cupy` and
   `cupyx.scipy.ndimage`, runs **one tiny 32×32 f64 `map_coordinates`** (allocator
   pool + first-call workspace), creates the CUDA context, verifies device identity,
   and only then samples the **true process peak**:
   * Linux: `/proc/self/status:VmHWM`;
   * Windows/other: `psutil.Process().memory_info().peak_wset` (real peak working
     set; `psutil` is already a base project dependency);
   * **no true peak counter** → CPU with `baseline_counter_unavailable`. Current
     RSS is never used as an admission substitute.
2. VRAM bound = `2 × (8·Smax + 16·Amax + 8·Amax) + 64 MiB` plus a `256 MiB` free
   headroom. **This is inferential, not a proven cap** (see §7).
3. host bound = `true_peak + 16 MiB residual margin + K·(slot + staging) +
   8·Amax + top-K pair reservations` must fit `pairs_budget_bytes`:
   * `slot_bytes = 8·Smax + 16·Amax + 8·Amax` (one channel per request);
   * `staging = 8·Amax + 64 KiB` per in-flight worker;
   * `8·Amax` charged **once**: the owner's `cp.asnumpy` D2H produces a private
     host f64 temporary while the owner baseline is still live (one request at a
     time). Other owner-private temporaries are device-side and priced in §3.2;
   * `K` = largest slot count that fits; the result is passed as `shared_bytes`
     into `pmap_reserved` (inside the trusted envelope, not subtracted afterwards);
   * no `K` fits → `pairs_budget_insufficient` (no owner spawned).

The `16 MiB` is a **residual empirical margin** (it covers the owner's loop/protocol
objects on top of a preflight that already loaded the same modules and ran a real
map). It is not a proof of a universal bound; the measured numbers are what admit.

Local measurement (MX150): preflight peak **467 MiB**, owner peak **422 MiB**,
`slot_bytes` 32 768 B, `owner_temp` 8 192 B, `shared_bytes` ≈ 484 MB at `K=1`.

## 4. Process / protocol

* one owner process, `spawn`; the pairs pool uses the same context only when the
  GPU path is active (`pmap`/`pmap_reserved` gained `mp_context=None`);
* all primitives parent-created (`SharedMemory` ×5, Events, free/req Queues, stop,
  ready); workers receive them via the initializer, never create queues, never
  import CuPy; the parent also runs the initializer (serial/thread paths);
* creation is a **single cleanup funnel**: any failure creating a segment, an
  Event, a Queue, seeding the free list or constructing/starting the Process
  closes and unlinks everything created so far and returns a structured refusal
  (`shm_primitives_unavailable:<Type>` / `owner_spawn_failed:<Type>`);
* lease: generation + status; success clears and returns the slot; timeout /
  owner error / generation mismatch → **quarantine** (never reused) and the
  **circuit opens on the first failure**; a failed free-list return also opens it;
* `ctl[_C_OWNER_ERRORS]` and the per-slot status writes are plain read-modify-write
  on shared int32 — **informational only, not exact counters**;
* teardown: stop → join(5s) → terminate → close/unlink after the pool has exited;
* the pool is capped at the admitted slot count, so `slot_acquire_timeout` is
  normally unreachable; the cap is published (`planned_cap`, `admitted_workers`,
  `slots`, `concurrency_reduced`) — a `K=1` admission is explicit, never presented
  as unchanged parallelism.

## 5. Diagnostics

Manifest `gauge_diagnostics.gpu_photometry` + run log: `requested`, `attempted`,
`enabled`, `used`, `fallback`, `effective` (+ `effective_reason="all_pairs_cpu"`
when admitted but never used), `routes` keyed by **bounded** labels
(`gpu`, `cpu`, `cpu_fallback:<reason>` with a closed reason set plus
`unexpected:<ExceptionType>`, everything else `other`), `reason`, `experimental`,
`parity`, `scope`, `owner_pid`, owner identity, `slots`, `slot_bytes`,
`staging_bytes`, `owner_temp_bytes`, `shared_bytes`, `owner_baseline_bytes`,
`device_bound_bytes`, `vram_free_bytes`, `planned_cap`, `admitted_workers`,
`max_in_flight`.

Off-path (`requested=false`): block retained, `reason="gpu_not_requested"`, logged
at INFO (never WARN), no plan inspection.

## 6. Verification performed (local)

* `tests/core/test_core_photo_2b_gpu_owner.py` — **30 passed** on the project venv
  (real spawn round-trip executed) and **29 passed + 1 skipped** on
  `/usr/bin/python3` (no CuPy). Covers: every admission refusal, true-peak counter
  selection and its absence, primitive-failure cleanup (no orphan segment at any
  stage), lease timeout → circuit + quarantined slot, OFF quiet/truthful, bounded
  route aggregation, the D2H-temp boundary (`plan_slots`), authority gating, and
  the real owner round-trip.
* Focused set with the M1 device tests + 2A counts + durable identity:
  **155 passed**.
* Real owner (MX150): identity verified twice (preflight + owner-ready), float32
  bytes / geom mask / NaN mask / finite-value hash / zero-and-Inf classes identical
  to the CPU fast path; owner gone after `close()`.
* Pair-level A/B with the real owner through the actual `_pair_worker`:
  coefficients hash identical, weights / noise sigma / FWHM / actives / exclusions
  identical.

## 7. Limits (explicit)

1. **Windows RTX 3070 is not verified.** Local hardware is an MX150 (Pascal, 2 GiB);
   the Windows runtime is untested. The true-peak counter path is unit-tested with
   a mocked platform, not on Windows.
2. **Parity is empirical** (`unqualified_empirical_f32`): tiny witness showed
   float32-identical results with ≤2 ULP float64 differences; a float32
   rounding-boundary case is not excluded. No general scientific-parity claim.
3. **No performance claim.** Earlier tiny ABBA evidence showed no benefit at
   32/64 px; nothing predicts a whole-mosaic speed-up. `K` may be 1.
4. **VRAM bound is inferential**: the `×2` live-set factor and the `+64 MiB` fixed
   overhead are empirical (MX150/3070-class), not a proven cap. The owner's CUDA
   context is priced by proxy: `vram_free` is sampled by the preflight while its
   own context is live, and that process exits before the owner starts a
   comparable one. Activation is refused when free VRAM is below the bound +
   `256 MiB`, and any real CUDA error falls back to CPU for that request.
5. The **full gauge with the real owner** was not run end-to-end here (needs the
   trusted adaptive plan with ≥2 pairs plus the owner on a 2 GiB host). Science
   equivalence is shown at the pair level through the actual worker.
6. Multi-GPU unsupported; the owner always verifies device 0 of the process.
7. Owner crash mid-run → circuit + CPU for the rest of the pass (no respawn).

## 8. Rollback

`gpu_photometry=None` (the default) keeps the CPU pairs path byte-identical; the
ordinary OFF run imports no GPU module, probes nothing and writes no environment.
