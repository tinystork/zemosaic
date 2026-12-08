# PHOTO-2A — counts geometric-support branch (H1b) qualification

Mission `ZM-PHOTO-2A-20261208`, phases `rework-1` + `rework-2` (closure),
task `PHOTO-2A-COUNTS-BRANCH-1`.
Status: **implemented on `beta`, default ON after the gates below; not committed,
not pushed by the implementation worker.** Junior verification + Nono
implementation review happen before publication; the Owner's beta publication
authorization is not exercised here.

## 1. What changed

* `src/zemosaic/core/zegrid/execution.py`
  * new `geometric_coords(...)`: the EXACT coordinate → `_clip_coords` → `reset`
    stage, extracted verbatim from `reproject_cropped_fast` (same
    `_compute_pixel_in` arguments, same `warnings` suppression, same
    `<-0.5` / `> shape-0.5` reset rule).
  * new `geometric_support_mask(...)`: float64 ones plane through the shared
    coordinate stage + `map_coordinates(order=1, mode="constant", cval=NaN)` +
    `values[reset]=NaN` → `~isnan` mask. Not called by the RGB fast path.
  * `reproject_cropped_fast` now calls `geometric_coords(...)`; its arithmetic,
    float64 source, float32 output, channel-0-derived `geom` and 3 map calls are
    unchanged (byte/geom identity verified against the pinned baseline).
* `src/zemosaic/core/zegrid/photometric.py`
  * `_counts_worker` decodes ONCE, then (switch ON) applies the cheap gates and
    either returns `geom.sum()` or runs the existing
    `reproject_cropped` + `prepare_canonical_inputs` path on the SAME CHW.
  * `_gauge_instrumentation` adds honest counts-route receipts; existing keys
    and `bytes_reprojected`/`bytes_lifted` semantics are unchanged.
  * internal switch `ZEGRID_COUNTS_GEOMETRIC` (read at import; `0` = opt-out,
    `1` = enable; unset = default). Default is **ON** after qualification.
* `tests/core/test_core_photo_2a_counts_geometric.py` — 34 asserted, fail-closed
  tests (see §4).
* no other file changed. `gauge_memory_model`, `_gauge_phase_peaks`, all
  `_GAUGE_*` constants and `gauge_counts_footprint_bytes` are AST-identical to
  pinned HEAD (see `ast_invariance.json`).

## 2. Exactness domain (activation gates, in order)

`not ZEGRID_REPROJECT_FORCE_FALLBACK` → `_plain_tan_wcs` on BOTH source and
target → decoded 3-D CHW with `C ∈ {1,3}`, `H>0`, `W>0` → `np.isfinite(chw).all()`.

Any gate failure, non-finite source, unknown/structural input, or exception in
the mask stage → the **existing** `reproject_cropped` + `prepare_canonical_inputs`
path on the same decoded CHW. No second decode; decode-stage and prepare-stage
exceptions are not swallowed. Outside the domain the product behaves exactly as
before (including `C=2/C=4` raising the same
`CanonicalStackValidationError` type/message, and invalid output shapes raising
the same `ValueError`).

## 3. Diagnostics (additive; existing consumers unchanged)

`_counts_worker` returns all historical keys plus:
`count_route` (`geometric` | `legacy` | `fallback_after_mask_error`),
`count_fallback_reason`, `count_geometric_eligible`, `geometric_count_s`,
`logical_RGB_bytes`, `bytes_reprojected_actual`, `bytes_rgb_avoided`,
`actual_counts_bytes`.

* `bytes_reprojected` keeps its historical **logical** 3-channel RGB-domain
  meaning (`12·area`), so `bytes_lifted` and the GUI lines that print it keep
  their meaning. It is NOT evidence that a 3-channel RGB reprojection ran.
* On the geometric route the native reprojection accumulator is reset at task
  entry and correctly reports `path="unused", fast_calls=0` — no forged RGB
  fast-path stats. On the legacy route it reports the real fast/fallback call.
* `_gauge_instrumentation["counts"]` adds `routes`, `fallback_reasons`,
  `geometric_frames`, `geometric_count_s`, `bytes_reprojected_actual`,
  `logical_RGB_bytes`, `bytes_rgb_avoided`; `bytes_reprojected` is unchanged.
  `fallback_reasons` is an additive histogram of the per-frame non-None
  `count_fallback_reason` (`nonfinite_source`, `non_plain_tan`, `structural`,
  `forced_fallback`, `switch_off`, or the mask-error `"Type: message"` string),
  so a gate fallback is no longer collapsed invisibly into `legacy`. Only the
  existing short string is used as the histogram key: no traceback, exception
  object or array is retained, and no new logging framework/policy is added.
* Counter meaning on the two routes (do not read these as peak/IO budgets):
  `bytes_reprojected_actual` is the SELECTED PRIMARY OUTPUT of the route — one
  float64 ones interpolation plane (`8·a`) on the geometric route, the three
  float32 RGB planes (`12·a`) on the legacy route. `actual_counts_bytes` is a
  selected-array ledger only (`8·a` ones output + `8·s` ones source on the
  geometric route, `12·a` RGB output on legacy); it excludes coords/clip/reset/
  mask/scipy/astropy workspace and is not a peak, I/O or complete runtime
  memory figure. `actual_counts_bytes` is not aggregated by any consumer.
* `reproject_s` is route-dependent in the counts phase: for a legacy frame it is
  the RGB reprojection time; for a geometric frame it is the mask+count time
  (coords/clip/reset/ones interpolation/sum). The `counts.reproject_s`
  distribution therefore mixes the two routes; the geometric-only value is also
  available as `geometric_count_s`. Consumers only summarise the distribution.
* Counters are small scalars on the existing per-frame result dicts (no array
  IPC, no cache/file/pinned RAM).

## 4. Evidence (commands/logs under `.a2a-reports/photo-2a-20261208/production/`)

1. **Focused tests** `python -m pytest tests/core/test_core_photo_2a_counts_geometric.py -q`
   → **34 passed**, exit 0 (`logs_rework2_final.txt`; re-run in rework-2). Covers
   finite C1/C3/mono, PC+CDELT, rotated/flipped, border bands/reset, zero
   overlap, non-finite one channel/all channels, cast overflow, SIP, forced flag
   (fresh-import env child), mask-helper exception, C2/C4 exact exception parity,
   empty source, invalid output shapes, external decode-once wrapper (fail on
   second call), positive 1-vs-3 map calls + prepare elision, same-process stats
   sequencing, counts → argmax reference → `min_common`, frozen model constants,
   the mixed-route `routes`/`fallback_reasons` histogram (no array payload), and
   a fresh-process `ZEGRID_COUNTS_GEOMETRIC=0` opt-out (legacy/`switch_off`,
   decode-once, native fast reprojection).
2. **Legacy RGB fast-path array identity** vs pinned HEAD 929ad69
   (`baseline_snapshot.py` pre-patch, `verify_baseline.py` post-patch):
   `reproject_cropped` / `reproject_cropped_fast` `rgb` **and** `geom` byte-equal
   on plain CD, PC+CDELT, rotated+flipped, two border shifts, a `window` call and
   zero overlap; legacy counts equal the pre-patch snapshot.
   Provenance limitation (D6): the snapshot was taken before the patch and its
   mtime/diff position are consistent with that, but `baseline_meta.json` does
   NOT embed the source hashes of the code that produced it (the pre-patch
   worker did not record them), so the artefact is corroborating evidence rather
   than cryptographically self-proving provenance. The snapshot was not rebuilt
   or overwritten during rework-2.
3. **Full gauge A/B** (`gauge_ab.py`, fresh child per arm, 4-frame derived
   real-valued corpus): identical `reference_index`, coefficients SHA, norm/
   weight active flags, weights, exclusions and gauge SHA; routes `legacy:4`
   OFF vs `geometric:4` ON; `counts_workers = 1` in both arms.
   **Caveat (D1):** in that original `linear_fit` corpus only the reference frame
   stays active; three frames are excluded with `slope_out_of_range`, so the
   coefficients/weights comparison is reference-only. The SUBSTANTIVE all-active
   gauge evidence is Junior's independent run
   `production/junior-gauge-sky-mean.json` (`sky_mean`/`noise_variance`, same
   4-frame corpus): all FOUR frames norm- and weight-active, exclusions empty,
   seven science fields (frame_ids, reference_index, coefficients SHA, weights
   SHA, norm_active, weight_active, exclusions) exact between OFF and ON, routes
   `legacy:4` → `geometric:4` (`nonreference_active = 3`). That Junior driver was
   not retained, so it is cited as independent verification evidence and is not
   presented as a re-runnable mission artefact; no provenance is reconstructed
   retroactively.
4. **Actual product decode parity** (`real_fits_parity.py`): two real M106 FITS
   frames (1080×1920 uint16 Bayer GRBG, BZERO=32768, plain TAN, ~4.2 MB),
   decoded by `zemosaic_utils.load_image_with_optional_alpha` (the product
   decoder used by `_decode_frame_hwc`), counted on a declared 512×512 patch
   fully inside the frame → counts `262144 == 262144`, geometric route active,
   one decode per arm. This is a DERIVED TARGET-PATCH domain, not a 527-frame
   raw-corpus qualification.
5. **Counts-unit measurement** (`perf_abba.py`): production `_counts_worker`,
   switch OFF vs ON, same prepared-HWC callback/frame/WCS/dtype, 2 warmups +
   6 balanced ABBA rounds per arm, one process/worker, 256×256 derived
   real-valued source/patch. No new swap growth during the run (SwapFree
   21602.3 → 21604.5 MiB). Median 53.53 ms OFF vs 42.60 ms ON, ON faster 6/6
   pairs, `saving_fraction = 0.204`, decision `BENEFIT`.
   Limit: the callback is an in-RAM prepared HWC array, so this measures the
   counts unit **excluding** a real FITS decode; it is not a full-run or
   whole-photometry gain claim.
6. **AST invariance** (`ast_invariance.py`): changed top-level nodes are exactly
   `reproject_cropped_fast` (+ two new helpers) and `_counts_worker`,
   `_gauge_instrumentation` (+ four switch helpers/constants); frozen model and
   worker-policy nodes identical; exit 0.

## 5. Resource ledger (modelled arrays, relational only)

For finite source `s` px and target `a` px, the counts route live set is:
retained decoded CHW `4·C·s` (12s for RGB), finite witness bool `C·s` (3s RGB),
ones float64 `8s`, coords `2×8a`, clip copy `2×8a`, reset bool `a`, scipy
values float64 `8a`, geom bool `a`. The selected-array ledger is **below** the
existing `counts_reproject` reserve (`12s + 24s + 96a`), which is unchanged, so
admission/`counts_workers` cannot grow from a changed footprint. Astropy
`pixel_to_pixel`/SkyCoord temporaries and scipy internals are shared with the
legacy WCS path and are NOT modelled; this is not a complete upper bound. No
new cache/file/pinned memory is introduced; the mask-stage exception path keeps
only the message string, and if `int(geom.sum())` fails AFTER a successful mask
build the boolean support plane can stay bound until it is rebound by the
legacy call — a one-byte-per-target-pixel residual (`a` bytes, ~9 MB at the
largest accepted NGC bbox, below the phase reserve), not a leak and not a
reason to relax the admission bound. No behavioural expansion was made for it.

## 6. Switch, rollback, default

`ZEGRID_COUNTS_GEOMETRIC=0` disables the branch in a process (read at import,
inherited by workers); the legacy path is the unchanged product code. Rollback
is the switch or reverting the single branch. Default is ON because the
scientific/route/gauge/real-decode gates are green and the measured counts-unit
benefit is non-negligible; the branch never makes an eligible frame slower than
the legacy route in the measured sample.

## 7. Limits

* No Windows/GPU run here; the Owner's normal beta run is the eventual
  end-to-end human validation.
* No full mosaic/corpus benchmark; the 20.4 % figure is the counts unit on a
  256×256 derived probe without real decode.
* Universal exception parity for failures that only the skipped 3-channel
  output/prepare allocation could raise (e.g. `MemoryError`) is impossible for
  an elision and is NOT claimed; only the tested structural/coordinate/
  non-finite/forced/non-TAN classes are guaranteed.
* The real FITS parity is a declared 512×512 target patch on two small M106
  frames, not a full-frame or 527-frame raw-count qualification. The patch is
  fully inside both frames, so `geom` is all-True there (real-data border
  partial coverage is exercised by the synthetic matrix and the helper-vs-fast
  oracle, not by those two FITS frames).
* The all-active gauge evidence (`production/junior-gauge-sky-mean.json`) is an
  independent verification artefact whose driver was not retained; the baseline
  array snapshot does not embed its source pins (D6). Both are disclosed rather
  than reconstructed.
* The 20.4 % counts-unit figure is timing on a prepared in-RAM callback at 256²,
  not a real-FITS-IO, whole-counts-phase, full-gauge or mosaic speedup; no such
  number is claimed.
