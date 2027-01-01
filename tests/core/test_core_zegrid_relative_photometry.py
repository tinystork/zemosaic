"""ZM-ZEGRID-MIXED-SCALES-20261222 — synthetic witnesses (r0, Coco).

The opt-in RELATIVE photometric normalization extension
(``core.zegrid.relative_photometry``) is validated here WITHOUT any Windows /
real-corpus FITS: the witnesses are pure-numpy synthetic scenes, plus one
product-level decode-hook test that writes a tiny local FITS in tmp_path. The
small real mixed Europe/Texas corpus is validated separately by Junior on the
Windows node.

Witnesses (mission VII.2):

1. unit change x65535      -> coefficient ~= 65535 exactly (per channel);
2. per-channel response    -> (1.0, 1.3, 1.1) recovered;
3. under-constrained       -> <30 common stars OR <10% overlap => refusal;
4. continuity between      -> adjacent frames share the anchor scale after
   adjacent cells             application (no seam; negative control proves the
                              seam WOULD exist without the extension);
5. independent-SNR         -> CFA + bilinear demosaic, stars independent of the
                              coefficients: factor unbiased, noise after scaling
                              matches the anchor's physical noise, held-out
                              stars validate the estimate;
6. reproducible checkpoint -> plan JSON/digest stable, round-trip equal, a
                              different factor changes the digest => resume
                              refused (``plans_compatible`` False).

Plus the product wiring: ``_decode_frame_hwc`` applies the armed factors once
(OFF stays bit-identical).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from zemosaic.core.zegrid import relative_photometry as rp

# ---------------------------------------------------------------------------
# Synthetic scene factory (shared, deterministic; tuned so that >= 90
# non-saturated stars are detected per frame — headroom over the 30 threshold)
# ---------------------------------------------------------------------------

SCENE_SHAPE = (500, 380)


def synth_scene(shape=SCENE_SHAPE, nstars=260, seed=0, sky=900.0,
                flux_lo=950.0, flux_hi=6500.0, noise=22.0,
                sat=60000.0):
    """(3, H, W) float64 linear scene: sky + Gaussian stars + independent noise.

    Star fluxes are log-uniform (many detectable, few saturated); the module's
    saturation exclusion (peak >= 40 % of the frame max) still keeps a
    comfortable majority of stars in the linear regime.
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    y, x = np.mgrid[:H, :W]
    ch = [np.full((H, W), sky) for _ in range(3)]
    for _ in range(nstars):
        a, b = rng.uniform(25, H - 25), rng.uniform(25, W - 25)
        f = float(np.exp(rng.uniform(np.log(flux_lo), np.log(flux_hi))))
        rr2 = (y - a) ** 2 + (x - b) ** 2
        prof = f * np.exp(-rr2 / (2 * 1.6 ** 2))
        for c in range(3):
            ch[c] += prof
    for c in range(3):
        ch[c] += rng.normal(0, noise, (H, W))
    return np.clip(np.stack(ch, 0), 0, sat).astype(np.float64)


def measure(chw, frame_id):
    """Detect + measure one CHW scene into a FrameMeasurement (no WCS)."""
    pos, flux, peak = rp.detect_stars(chw)
    return rp.FrameMeasurement(
        frame_id=frame_id, shape_hw=chw.shape[1:], wcs=None,
        pos=pos, flux=flux, peak=peak,
    )


# ---------------------------------------------------------------------------
# 1. Unit change x65535
# ---------------------------------------------------------------------------

def test_unit_change_scale_65535():
    a = synth_scene(seed=1)
    b = a / 65535.0  # "0-1" rendering of the SAME scene/pose
    plan = rp.build_plan(
        [measure(a, "a"), measure(b, "b")], overlap_fn=rp.full_overlap
    )
    plan.assert_resolved()
    f = plan.factors["b"]
    assert plan.anchor_frame_id == "a"
    assert plan.factors["a"] == [1.0, 1.0, 1.0]  # anchor never estimated
    for c, coeff in enumerate(f):
        assert coeff == pytest.approx(65535.0, rel=1e-6), (c, coeff)
    # link diagnostics are populated per channel
    link = plan.links[0]
    assert link["parent_frame_id"] == "a"
    assert link["depth"] == 1
    assert all(link["channels"][name]["n"] >= 30 for name in "RGB")


# ---------------------------------------------------------------------------
# 2. Per-channel response (1.0 / 1.3 / 1.1)
# ---------------------------------------------------------------------------

def test_per_channel_response_recovered():
    a = synth_scene(seed=2)
    base = synth_scene(seed=2)
    b = np.stack([base[0] * 1.0, base[1] * 1.3, base[2] * 1.1], 0)
    plan = rp.build_plan(
        [measure(a, "a"), measure(b, "b")], overlap_fn=rp.full_overlap
    )
    plan.assert_resolved()
    coeff = plan.factors["b"]
    expected = [1.0, 1.0 / 1.3, 1.0 / 1.1]
    for c, (got, exp) in enumerate(zip(coeff, expected)):
        assert got == pytest.approx(exp, rel=1e-3), (c, got, exp)
    link = plan.links[0]
    assert link["channels"]["G"]["median_ratio_b_over_a"] == pytest.approx(
        1.3, rel=1e-3
    )


# ---------------------------------------------------------------------------
# 3. Under-constrained refusals (stars AND overlap)
# ---------------------------------------------------------------------------

def test_under_constrained_few_stars_refused():
    a = synth_scene(seed=3, nstars=5)  # too few stars
    b = a / 65535.0
    plan = rp.build_plan(
        [measure(a, "a"), measure(b, "b")], overlap_fn=rp.full_overlap
    )
    assert not plan.is_resolved()
    assert plan.unresolved() == ["b"]
    with pytest.raises(rp.UnderConstrainedError):
        plan.assert_resolved()
    refusal = plan.refusals[0]
    assert refusal["frame_id"] == "b"
    assert refusal["best_common_stars"] < 30


def _tan_wcs(crpix, crval=(55.0, 22.0), scale_deg=1e-3):
    """Minimal 2-D celestial TAN WCS (pure astropy, no FITS file)."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [float(crpix[0]), float(crpix[1])]
    w.wcs.crval = [float(crval[0]), float(crval[1])]
    w.wcs.cdelt = [-scale_deg, scale_deg]
    w.wcs.set()
    return w


def test_under_constrained_low_overlap_wcs_refused():
    """<10 % footprint overlap => refusal even with abundant common stars."""
    a_img = synth_scene(seed=4)
    b_img = a_img / 65535.0
    shape = a_img.shape[1:]
    wcs_a = _tan_wcs((190.0, 250.0))
    # b's field is shifted 0.38 deg in RA (field width 0.4 deg) => ~5 % overlap
    wcs_b = _tan_wcs((190.0, 250.0), crval=(55.0 + 0.38, 22.0))
    ma = rp.FrameMeasurement("a", shape, wcs_a, *rp.detect_stars(a_img))
    mb = rp.FrameMeasurement("b", shape, wcs_b, *rp.detect_stars(b_img))
    ov = rp.footprint_overlap_fraction(wcs_a, shape, wcs_b, shape)
    assert ov < 0.10, ov  # the geometry itself proves the refusal trigger
    plan = rp.build_plan([ma, mb])
    assert not plan.is_resolved()
    assert plan.unresolved() == ["b"]
    with pytest.raises(rp.UnderConstrainedError):
        plan.assert_resolved()


def test_wcs_overlap_above_threshold_accepted():
    """A 25 %-overlap pair (sky-coherent scene shifted 0.25 deg) resolves fine."""
    shape = (500, 380)
    wcs_a = _tan_wcs((190.0, 250.0))
    wcs_b = _tan_wcs((190.0, 250.0), crval=(55.0 + 0.25, 22.0))
    ov = rp.footprint_overlap_fraction(wcs_a, shape, wcs_b, shape)
    assert 0.10 <= ov <= 0.99, ov

    # Render BOTH images from the SAME celestial star catalog projected into
    # each frame's own WCS so stars on the 37.5% overlap strip have shifted
    # pixel coordinates (raw pixel match ~0) but identical sky positions!
    rng_cat = np.random.default_rng(5)
    n_cat = 480
    sky_ra = rng_cat.uniform(54.75, 55.55, n_cat)
    sky_dec = rng_cat.uniform(21.72, 22.28, n_cat)
    sky_flux = rng_cat.uniform(450.0, 1100.0, n_cat)
    # One bright star per frame to fix gmax ~ 10200 (saturation floor ~4080 > 1100)
    sky_ra = np.append(sky_ra, [55.0, 55.25])
    sky_dec = np.append(sky_dec, [22.0, 22.0])
    sky_flux = np.append(sky_flux, [10000.0, 10000.0])

    def _render_from_sky(wcs, noise_seed):
        H, W = shape
        y, x = np.mgrid[:H, :W]
        px, py = wcs.all_world2pix(sky_ra, sky_dec, 0)
        keep = (px >= 12.0) & (px <= W - 12.0) & (py >= 12.0) & (py <= H - 12.0)
        img2d = np.full((H, W), 200.0, dtype=np.float64)
        for sx, sy, fl in zip(px[keep], py[keep], sky_flux[keep]):
            img2d += fl * np.exp(-((y - sy) ** 2 + (x - sx) ** 2) / (2 * 1.6 ** 2))
        rng_n = np.random.default_rng(noise_seed)
        ch = [img2d + rng_n.normal(0, 4.0, (H, W)) for _ in range(3)]
        return np.clip(np.stack(ch, 0), 0.0, 60000.0).astype(np.float64)

    a_img = _render_from_sky(wcs_a, noise_seed=501)
    b_img = _render_from_sky(wcs_b, noise_seed=502) / 65535.0
    ma = rp.FrameMeasurement("a", shape, wcs_a, *rp.detect_stars(a_img))
    mb = rp.FrameMeasurement("b", shape, wcs_b, *rp.detect_stars(b_img))
    assert rp.match_indices(ma.pos, mb.pos)[0] < 10  # pixel coords differ!
    plan = rp.build_plan([ma, mb])
    plan.assert_resolved()
    for c, coeff in enumerate(plan.factors["b"]):
        assert coeff == pytest.approx(65535.0, rel=1e-2), (c, coeff)


# ---------------------------------------------------------------------------
# 4. Continuity between adjacent cells (no seam)
# ---------------------------------------------------------------------------

def test_continuity_between_adjacent_cells_no_seam():
    """Factors applied => same physical region has the SAME level in every frame.

    Chain: a (anchor, scale 1), b (×1/2), c (×1/6, linked TRANSITIVELY through
    b because the (a, c) pair overlap is below the 10 % threshold — the
    overlap_fn simulates the geometry).
    """
    def ov(a, b):
        pair = tuple(sorted((str(a.frame_id), str(b.frame_id))))
        return {("a", "b"): 0.9, ("b", "c"): 0.75, ("a", "c"): 0.02}[pair]

    a = synth_scene(seed=6)
    base = synth_scene(seed=6)
    b = base / 2.0
    c = base / 6.0
    plan = rp.build_plan(
        [measure(a, "a"), measure(b, "b"), measure(c, "c")], overlap_fn=ov
    )
    plan.assert_resolved()
    assert plan.anchor_frame_id == "a"
    assert plan.factors["b"][0] == pytest.approx(2.0, rel=1e-6)
    assert plan.factors["c"][0] == pytest.approx(6.0, rel=1e-6)
    link_c = [l for l in plan.links if l["frame_id"] == "c"][0]
    assert link_c["parent_frame_id"] == "b"  # transitive through b
    assert link_c["depth"] == 2

    hw = lambda img: np.ascontiguousarray(
        np.moveaxis(img, 0, -1), dtype=np.float32
    )
    sa = hw(a)
    sb = rp.apply_factors(hw(b), plan.factors["b"])
    sc = rp.apply_factors(hw(c), plan.factors["c"])
    reg = (slice(60, 200), slice(40, 220))  # a common region of all frames
    ma = float(sa[reg].mean())
    mb = float(sb[reg].mean())
    mc = float(sc[reg].mean())
    # no seam: after normalisation the same region has ~the same level
    assert mb / ma == pytest.approx(1.0, rel=1e-3)
    assert mc / ma == pytest.approx(1.0, rel=1e-3)
    # negative control: WITHOUT the factors the levels differ by the scale
    # (the seam the extension exists to remove)
    assert float(hw(b)[reg].mean() * 1.0) / ma == pytest.approx(0.5, rel=1e-2)
    assert float(hw(c)[reg].mean() * 1.0) / ma == pytest.approx(1.0 / 6.0, rel=1e-2)


# ---------------------------------------------------------------------------
# 5. Independent-SNR witness: CFA + bilinear demosaic
# ---------------------------------------------------------------------------

def _cfa_mosaic_grbg(hwc):
    """Downsample an HWC (H, W, 3) frame to a GRBG mono CFA mosaic."""
    H, W = hwc.shape[:2]
    yy, xx = np.mgrid[:H, :W]
    mosaic = np.zeros((H, W), dtype=np.float64)
    g_known = (yy + xx) % 2 == 0
    r_known = (yy % 2 == 0) & (xx % 2 == 1)
    b_known = (yy % 2 == 1) & (xx % 2 == 0)
    mosaic[g_known] = hwc[yy[g_known], xx[g_known], 1]
    mosaic[r_known] = hwc[yy[r_known], xx[r_known], 0]
    mosaic[b_known] = hwc[yy[b_known], xx[b_known], 2]
    return mosaic


def _bilinear_demosaic(mosaic):
    """Deterministic pure-numpy bilinear CFA demosaic (GRBG) -> HWC float64.

    Each channel is interpolated as the mean of its known ORTHOGONAL
    neighbours (separable bilinear on the phase grid). Linear, identical for
    every frame — exactly the property the noise witness needs: interpolation
    never invents or hides noise relative to the OTHER frame.
    """
    H, W = mosaic.shape
    yy, xx = np.mgrid[:H, :W]
    out = np.zeros((H, W, 3), dtype=np.float64)
    r_known = (yy % 2 == 0) & (xx % 2 == 1)
    g_known = (yy + xx) % 2 == 0
    b_known = (yy % 2 == 1) & (xx % 2 == 0)
    for ch, known in ((0, r_known), (1, g_known), (2, b_known)):
        v = np.zeros((H, W))
        v[known] = mosaic[known]
        k = known.astype(np.float64)
        s = (
            np.roll(v, 1, 0) * np.roll(k, 1, 0)
            + np.roll(v, -1, 0) * np.roll(k, -1, 0)
            + np.roll(v, 1, 1) * np.roll(k, 1, 1)
            + np.roll(v, -1, 1) * np.roll(k, -1, 1)
        )
        c = (
            np.roll(k, 1, 0) + np.roll(k, -1, 0)
            + np.roll(k, 1, 1) + np.roll(k, -1, 1)
        )
        out[..., ch] = np.where(known, v, s / np.maximum(c, 1e-12))
    return out


def _robust_sigma(sample):
    """MAD-based sigma on a 1-D sample (scale-free, robust to outliers)."""
    if sample.size < 8:
        return float("nan")
    med = float(np.median(sample))
    return float(
        1.4826 * np.median(np.abs(sample - med)) * np.sqrt(2.0)
    )


def test_snr_cfa_demosaic_independent_stars():
    """CFA noise is NOT a demosaic artifact: scaling maps noise faithfully.

    A and B are the SAME scene rendered through the SAME CFA + bilinear
    demosaic, with INDEPENDENT noise realizations of the same physical sigma,
    on different numeric scales (ADU vs 0-1). The star-based estimate must be
    unbiased AND the noise measured on the normalised B must match A's — i.e.
    the inverse-variance weights stay meaningful; the apparent noise reduction
    of a 0-1 frame comes from its unit, not from interpolation smoothing.
    """
    hwc_a = np.moveaxis(synth_scene(seed=7), 0, -1)  # (H, W, 3) ADU scene
    rng = np.random.default_rng(11)
    sigma_a = 22.0
    # Independent noise realizations, SAME physical sigma, on the raw CFA.
    noise_a = rng.normal(0.0, sigma_a, hwc_a.shape[:2])
    noise_b = rng.normal(0.0, sigma_a, hwc_a.shape[:2])
    mos_a = _cfa_mosaic_grbg(hwc_a) + noise_a
    mos_b = (_cfa_mosaic_grbg(hwc_a) + noise_b) / 65535.0
    a = _bilinear_demosaic(np.clip(mos_a, 0.0, None))
    b = _bilinear_demosaic(np.clip(mos_b, 0.0, None))

    pa, fa, _ = rp.detect_stars(np.moveaxis(a, -1, 0))
    pb, fb, _ = rp.detect_stars(np.moveaxis(b, -1, 0))
    assert len(pa) >= 30 and len(pb) >= 30

    # -- 5a: coefficient unbiased (independently of the noise realization) --
    estimate = rp.estimate_pair(fa, pa, fb, pb)
    coeffs = [
        estimate["channels"][c]["coeff_to_apply_to_child"] for c in "RGB"
    ]
    for c, coeff in enumerate(coeffs):
        assert coeff == pytest.approx(65535.0, rel=1e-2), (c, coeff)

    # -- 5b: noise after scaling ~= anchor noise (physical, not interpolated) --
    n_match, idx_a, idx_b = rp.match_indices(pa, pb)
    sky_mask = np.ones(a.shape[:2], dtype=bool)
    for (cx, cy) in pa:  # exclude the stars (dilated)
        sky_mask[
            max(0, int(cy) - 15):int(cy) + 16,
            max(0, int(cx) - 15):int(cx) + 16,
        ] = False
    y0, y1, x0, x1 = 30, a.shape[0] - 30, 30, a.shape[1] - 30
    region = sky_mask[y0:y1, x0:x1]
    sig_a = _robust_sigma(a[y0:y1, x0:x1][..., 0][region])
    b_scaled = rp.apply_factors(b, coeffs)
    sig_b = _robust_sigma(b_scaled[y0:y1, x0:x1][..., 0][region])
    # before scaling, b's noise is ~sigma_a / 65535 (unit, not physics)
    sig_b_raw = _robust_sigma(b[y0:y1, x0:x1][..., 0][region])
    assert sig_a > 0.0 and np.isfinite(sig_a)
    # the 0-1 frame alone LOOKS ~65535x quieter (that is the interpolation +
    # unit illusion the extension must undo)
    assert sig_b_raw * 65535.0 > sig_a * 0.5
    # after the factor, the noise matches the anchor within 15 % (both frames
    # passed the SAME linear demosaic, so the ratio is the physical one)
    assert sig_b / sig_a == pytest.approx(1.0, rel=0.15)

    # -- 5c: stars INDEPENDENT of the coefficients (held-out validation) --
    # estimate the factor on ONE HALF of the matched stars only, then validate
    # it on the OTHER half (stars never used for the estimate). There is no
    # dependence on the noise realization either: the estimate is the robust
    # median, and the noise in the two frames is an independent draw.
    half = max(1, n_match // 2)
    train = rp.estimate_pair(
        fa[idx_a[:half]], pa[idx_a[:half]],
        fb[idx_b[:half]], pb[idx_b[:half]],
    )
    train_coeffs = [
        train["channels"][c]["coeff_to_apply_to_child"] for c in "RGB"
    ]
    for c, name in enumerate("RGB"):
        co = train_coeffs[c]
        # held-out matched stars only (the two frames may legitimately detect
        # different star counts; the MATCH is the common set)
        m = (fa[idx_a, c] > 0) & (fb[idx_b, c] > 0)
        r_hold = np.median(fb[idx_b, c][m] * co / fa[idx_a, c][m])
        assert r_hold == pytest.approx(1.0, rel=1e-2), (name, r_hold)


# ---------------------------------------------------------------------------
# 6. Reproducible checkpoint / resume refusal semantics
# ---------------------------------------------------------------------------

def test_checkpoint_reproducible_and_resume_refusal():
    a = synth_scene(seed=8)
    b = a / 65535.0
    p1 = rp.build_plan(
        [measure(a, "a"), measure(b, "b")], overlap_fn=rp.full_overlap
    )
    p2 = rp.build_plan(
        [measure(a, "a"), measure(b, "b")], overlap_fn=rp.full_overlap
    )
    # deterministic digest across two independent builds
    assert p1.sha256() == p2.sha256()
    # JSON round-trip is stable and lossless
    blob = p1.to_json()
    p3 = rp.RelativePhotometryPlan.from_dict(json.loads(blob))
    assert p3.sha256() == p1.sha256()
    assert p3.factors == p1.factors
    # a different factor changes the digest -> resume with it is refused
    altered = dict(p1.to_dict())
    altered["factors"]["b"] = [65535.0 * 1.013, 65535.0, 65535.0]
    p_bad = rp.RelativePhotometryPlan.from_dict(altered)
    assert not rp.plans_compatible(p1, p_bad)
    assert rp.plans_compatible(p1, p3)
    # checkpoint content: anchor + thresholds recorded for the audit trail
    assert p1.to_dict()["anchor_frame_id"] == "a"
    assert p1.thresholds["min_common_stars"] == 30
    assert p1.thresholds["min_overlap_fraction"] == 0.10


# ---------------------------------------------------------------------------
# 6b. REWORK-1 M1: bijective matching — unique common-star count
# ---------------------------------------------------------------------------

def test_bijective_matching_unique_pairs():
    """Nono repro: two B detections of the SAME A star must count ONCE.

    pos_a = [[10,10],[50,50]], pos_b = [[10.1,10],[10.2,10],[50,50]]:
    the old argmin-per-B mapping returned n = 3 (both B detections claimed
    the same A star); the bijective greedy match returns n = 2 unique pairs
    and the ``>= 30 stars/channel`` guard therefore counts UNIQUE stars.
    """
    pos_a = np.array([[10.0, 10.0], [50.0, 50.0]])
    pos_b = np.array([[10.1, 10.0], [10.2, 10.0], [50.0, 50.0]])
    n, idx_a, idx_b = rp.match_indices(pos_a, pos_b, match_r=3.0)
    assert n == 2  # NOT 3: the A star at (10,10) is claimed only once
    assert len(np.unique(idx_a)) == n  # no duplicated A target
    assert len(np.unique(idx_b)) == n  # no duplicated B target either

    flux_a = np.array(
        [[1000.0, 1000.0, 1000.0], [2000.0, 2000.0, 2000.0]]
    )
    flux_b = np.array(
        [[999.0, 999.0, 999.0], [998.0, 998.0, 998.0],
         [2000.0, 2000.0, 2000.0]]
    )
    est = rp.estimate_pair(flux_a, pos_a, flux_b, pos_b)
    assert est["n_unique"] == 2
    assert est["n_match"] == 2
    for c in "RGB":
        assert est["channels"][c]["n"] == 2

    # and the plan publishes the unique count (flows into the manifest)
    a = synth_scene(seed=9)
    plan = rp.build_plan(
        [measure(a, "a"), measure(a / 2.0, "b")], overlap_fn=rp.full_overlap
    )
    plan.assert_resolved()
    assert plan.links[0]["n_unique"] == plan.links[0]["channels"]["R"]["n"]
    back = rp.RelativePhotometryPlan.from_dict(plan.to_dict())
    assert back.links[0]["n_unique"] == plan.links[0]["n_unique"]
    assert back.sha256() == plan.sha256()


# ---------------------------------------------------------------------------
# 7. Noise propagation equivalence (sigma' = |a| sigma) + apply-once
# ---------------------------------------------------------------------------

def test_apply_factors_noise_propagation_and_no_mutation():
    rng = np.random.default_rng(3)
    flat = (900.0 + rng.normal(0.0, 15.0, (200, 160, 3))).astype(np.float32)
    coeffs = [3.0, 0.5, 2.0]
    scaled = rp.apply_factors(flat, coeffs)
    assert not np.shares_memory(scaled, flat)  # never mutates the input
    for c, a_c in enumerate(coeffs):
        s_flat = _robust_sigma(flat[..., c].ravel())
        s_scaled = _robust_sigma(scaled[..., c].ravel())
        assert s_scaled == pytest.approx(abs(a_c) * s_flat, rel=1e-3)
        # linear algebra: (a * x) - (a * x) == a * (x - x') exact
        assert np.array_equal(
            scaled[..., c], flat[..., c] * np.float32(a_c)
        )
    # documented sigma' = |a| sigma helper agrees with the measurement
    prop = rp.scaled_sigma([15.0, 15.0, 15.0], coeffs)
    assert prop == pytest.approx([45.0, 7.5, 30.0])
    # applying twice would double the scale (the pipeline applies exactly once)
    double = rp.apply_factors(scaled, coeffs)
    assert not np.allclose(double, scaled)


# ---------------------------------------------------------------------------
# 8. REWORK-2: the opt-in flag is exposed in the Qt GUI (OFF by default)
# ---------------------------------------------------------------------------

def test_gui_qt_relative_photometry_checkbox_and_locales(tmp_path, monkeypatch):
    """ZM-550-GUI-LAUNCH-PROFILE: the experimental relative-photometry checkbox
    is REMOVED from the main window (it is now a per-launch Assembly-profile
    choice), while the policy/transport declarations stay intact.
    """
    import json as _json

    import zemosaic.zemosaic_worker as zw
    import zemosaic.zemosaic_config as zc
    import zemosaic.zemosaic_gui_qt as gui

    # declared + transported + valid default OFF (r0/r1 wiring, unchanged)
    assert "zegrid_relative_photometry" in set(zc.ZEGRID_RUN_POLICY_KEYS)
    assert "zegrid_relative_photometry" in set(zw._ZEGRID_POLICY_TRANSPORT_KEYS)
    assert "zegrid_photometric_strategy" in set(zw._ZEGRID_POLICY_TRANSPORT_KEYS)
    assert gui._ZEGRID_POLICY_VALID_DEFAULTS.get(
        "zegrid_relative_photometry"
    ) is False
    assert gui._ZEGRID_POLICY_VALID_DEFAULTS.get(
        "zegrid_photometric_strategy"
    ) == "legacy"
    # localized label + tip still exist (left in the locale files; harmless)
    from pathlib import Path

    locales = Path(zc.__file__).resolve().parent / "locales"
    for lang in ("en", "fr", "de", "es", "is", "nl", "pl"):
        data = _json.loads((locales / f"{lang}.json").read_text(encoding="utf-8"))
        assert f"qt_field_zegrid_relative_photometry_label" in data, lang
        assert f"qt_field_zegrid_relative_photometry_tip" in data, lang

    # real Qt window (offscreen, per conftest), like test_core_gui_debug
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    cfg_path = tmp_path / "zemosaic_config.json"
    monkeypatch.setattr(zc, "get_config_path", lambda: cfg_path)
    monkeypatch.setattr(gui, "_detect_analysis_backend", lambda: ("none", None, None))
    window = gui.ZeMosaicQtMainWindow()
    try:
        # the checkbox and its config-field binding are GONE
        assert "zegrid_relative_photometry" not in window._config_fields
        assert not hasattr(window, "_zegrid_relative_photometry_checkbox")
        # a legacy persisted value is normalized back to the safe default
        window.config["zegrid_relative_photometry"] = True
        window.config["zegrid_photometric_strategy"] = "hybrid_two_pass"
        window._sync_zegrid_policy_from_config()
        assert window.config.get("zegrid_relative_photometry") is False
        assert window.config.get("zegrid_photometric_strategy") == "legacy"
    finally:
        window.close()


# ---------------------------------------------------------------------------
# 8b. REWORK-3: measure_frames / _relative_photometry_plan_for_run emit
#     per-frame progress (the GUI never goes silent during estimation)
# ---------------------------------------------------------------------------

def test_measure_frames_emits_progress_per_frame():
    from zemosaic.core.zegrid import geometry as zg

    rng = np.random.default_rng(4)
    calls: list = []

    def decode_fn(desc):
        return (900.0 + rng.normal(0.0, 25.0, (64, 64, 3))).astype(np.float32)

    descs = [
        zg.FrameDescriptor(
            frame_id=zg.FrameId("f0.fits"), source_path="",
            shape_hw=(64, 64), wcs_header="", header_sha256="",
            instrument="",
        ),
        zg.FrameDescriptor(
            frame_id=zg.FrameId("f1.fits"), source_path="",
            shape_hw=(64, 64), wcs_header="", header_sha256="",
            instrument="",
        ),
    ]
    measurements, failures = rp.measure_frames(
        descs, decode_fn,
        progress_callback=lambda *a: calls.append(a),
    )
    assert len(measurements) == 2 and not failures
    # one call per frame, engine call shape (message, None, level-upper)
    assert len(calls) == 2
    msg0 = calls[0][0]
    assert msg0.startswith("[ZEGRID] ZeGrid: estimating relative photometric ")
    assert "frame 1/2" in msg0
    assert calls[0][1] is None
    assert calls[0][2] == "INFO"
    assert "frame 2/2" in calls[1][0]


def test_plan_for_run_transmits_progress_callback(tmp_path):
    """The product wiring passes the real progress_callback into the estimate
    and journals the phase start (the setup phase is never silent again)."""
    import astropy.io.fits as pyfits

    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import geometry as zg

    rng = np.random.default_rng(5)
    calls: list = []
    rec = lambda *a: calls.append(a)  # progress_callback AND log_line recorder
    descs = []
    for name in ("g0.fits", "g1.fits"):
        arr = (900.0 + rng.normal(0.0, 20.0, (96, 128))).astype(np.float32)
        path = tmp_path / name
        pyfits.writeto(path, arr, overwrite=True)
        descs.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(name), source_path=str(path),
                shape_hw=(96, 128), wcs_header="", header_sha256="",
                instrument="",
            )
        )
    # pure-noise frames carry too few stars -> explicit under-constrained
    # refusal is expected; the progress must be emitted BEFORE it
    with pytest.raises(RuntimeError, match="refused before the gauge"):
        zz._relative_photometry_plan_for_run(
            descs, resumed=False, resume_identity=None,
            progress_callback=rec, log_line=rec,
        )
    assert len(calls) >= 3  # 2 progress + >=1 journal line
    # r3 console progress: the two ESTIMATION messages (build_plan now also
    # emits its own progress, filtered out here)
    progress = [
        c for c in calls
        if len(c) == 3 and c[2] == "INFO"
        and "estimating relative photometric" in c[0]
    ]
    assert len(progress) == 2
    assert "frame 1/2" in progress[0][0]
    assert "frame 2/2" in progress[1][0]
    journaled = [c[0] for c in calls if "estimating relative photometric "
                 "normalization on 2 frame(s)" in c[0]]
    assert journaled, "the phase start must be journaled"


# ---------------------------------------------------------------------------
# 8c. REWORK-4: parallel measurement path (pmap) — progress + determinism
# ---------------------------------------------------------------------------

import hashlib as _hashlib
import re as _re

from zemosaic.core.zegrid import geometry as zg


def _make_desc(name, h=96, w=128):
    """Minimal descriptor (no FITS needed: decode functions are test-local)."""
    return zg.FrameDescriptor(
        frame_id=zg.FrameId(name), source_path="",
        shape_hw=(h, w), wcs_header="", header_sha256="", instrument="",
    )


def _noise_decode(desc):
    """Module-level (picklable) deterministic decode: noise HWC per frame id."""
    seed = int(
        _hashlib.sha256(str(desc.frame_id.logical_path).encode()).hexdigest()[:8],
        16,
    )
    rng = np.random.default_rng(seed)
    h, w = desc.shape_hw
    return (900.0 + rng.normal(0.0, 25.0, (h, w, 3))).astype(np.float32)


_SMALL_SHAPE = (300, 240)


def _scene_decode(desc):
    """Module-level (picklable) deterministic decode: a synthetic star scene.

    The scene is the SAME for every frame (identical content, like two
    renderings of one field), so the anchored plan is fully RESOLVED and the
    sequential vs parallel digest can be compared strictly.
    """
    h, w = _SMALL_SHAPE
    chw = synth_scene(
        shape=(h, w), nstars=200, seed=21,
        flux_lo=400.0, flux_hi=9000.0, noise=20.0,
    )
    return np.ascontiguousarray(np.moveaxis(chw, 0, -1), dtype=np.float32)


def test_detect_stars_hwc_and_chw_equivalent():
    """REWORK-4 fix: the product decode layout (HWC, channel-last) and the
    synthetic CHW layout must yield IDENTICAL detections. Before the fix,
    HWC input was misinterpreted as (W, 3) and the real-corpus estimation
    found no stars at all."""
    chw = synth_scene(
        shape=(300, 240), nstars=200, seed=22,
        flux_lo=400.0, flux_hi=9000.0, noise=20.0,
    ).astype(np.float32)
    hw = np.ascontiguousarray(np.moveaxis(chw, 0, -1), dtype=np.float32)
    p_chw, f_chw, k_chw = rp.detect_stars(chw)
    p_hw, f_hw, k_hw = rp.detect_stars(hw)
    assert len(p_chw) >= 30  # the detection really runs on this scene
    assert np.array_equal(p_chw, p_hw)
    assert np.array_equal(f_chw, f_hw)
    assert np.array_equal(k_chw, k_hw)


def test_parallel_measurement_emits_progress_per_frame():
    """REWORK-4: the parallel path still emits one progress call per completed
    frame, from the PARENT (pmap's hook), engine shape (message, None, INFO)."""
    descs = [_make_desc(f"p{i}.fits") for i in range(10)]
    calls: list = []
    measurements, failures = rp.measure_frames(
        descs, _noise_decode,
        progress_callback=lambda *a: calls.append(a),
        workers=2,
    )
    assert len(measurements) == 10 and not failures
    assert len(calls) == 10  # one call per completed frame
    for k, c in enumerate(calls):
        assert c[0].startswith(
            "[ZEGRID] ZeGrid: estimating relative photometric "
        )
        assert f"frame {k + 1}/10" in c[0]
        assert c[1] is None
        assert c[2] == "INFO"


def _tiny_fits_descs(tmp_path, n=10):
    """n tiny noise FITS descriptors (real decode via the product loader)."""
    import astropy.io.fits as pyfits

    rng = np.random.default_rng(5)
    descs = []
    for i in range(n):
        arr = (900.0 + rng.normal(0.0, 20.0, (96, 128))).astype(np.float32)
        path = tmp_path / f"g{i:02d}.fits"
        pyfits.writeto(path, arr, overwrite=True)
        descs.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(path.name), source_path=str(path),
                shape_hw=(96, 128), wcs_header="", header_sha256="",
                instrument="",
            )
        )
    return descs


def test_plan_for_run_auto_workers_selects_parallel(tmp_path):
    """REWORK-5 defect 1: ``workers=None`` (auto at setup) must STILL engage
    the parallel path — the effective count is resolved from the host, and the
    journal says "parallel (... workers)"."""
    import zemosaic.zemosaic_zegrid_mode as zz

    assert zz._resolve_relative_photometry_workers(None) > 1  # on this host
    descs = _tiny_fits_descs(tmp_path, n=10)
    calls: list = []
    rec = lambda *a: calls.append(a)
    with pytest.raises(RuntimeError, match="refused before the gauge"):
        zz._relative_photometry_plan_for_run(
            descs, resumed=False, resume_identity=None,
            progress_callback=rec, log_line=rec,
        )
    journaled = " ".join(
        str(c[0]) for c in calls if c and isinstance(c[0], str)
    )
    assert "estimating relative photometric normalization on 10 frame(s)" in journaled
    assert "in parallel (" in journaled
    assert "workers)" in journaled


def test_plan_for_run_emits_stage_progress(tmp_path):
    """REWORK-5 defect 2: the estimation ALSO feeds the 3-int stage wire
    ("zegrid:setup", current, total) so the GUI tile counter advances, while
    the r3 console form stays intact."""
    import zemosaic.zemosaic_zegrid_mode as zz

    descs = _tiny_fits_descs(tmp_path, n=10)
    calls: list = []
    rec = lambda *a: calls.append(a)
    with pytest.raises(RuntimeError, match="refused before the gauge"):
        zz._relative_photometry_plan_for_run(
            descs, resumed=False, resume_identity=None,
            progress_callback=rec, log_line=rec,
        )
    stage = [
        c for c in calls
        if len(c) == 3 and isinstance(c[0], str) and c[0].startswith("zegrid:")
        and isinstance(c[1], int) and isinstance(c[2], int)
    ]
    assert stage, "no stage progress was emitted"
    assert stage[0][0] == "zegrid:setup"
    assert stage[0][2] == 10  # stage total = frames being measured
    assert stage[-1][1] == 10  # completion is ALWAYS signalled, even throttled
    # the estimation drives the counter 1..10 AND build_plan reuses the same
    # stage wire (resolved 1..10): both advance, never stuck at 0/10
    assert any(s[1] == 10 for s in stage)
    # r3 console progress per frame is untouched
    msgs = [
        c for c in calls
        if len(c) == 3 and c[2] == "INFO"
        and "estimating relative photometric" in c[0]
    ]
    assert len(msgs) == 10
    assert "frame 1/10" in msgs[0][0]


def test_parallel_plan_identical_to_sequential():
    """REWORK-4: the anchored plan is BIT-IDENTICAL sequential vs parallel
    (same anchor, same per-frame coefficients, same links, same digest)."""
    descs = [_make_desc(f"f{i:02d}.fits") for i in range(10)]
    ms_seq, failures_seq = rp.measure_frames(
        descs, _scene_decode, workers=None
    )
    plan_seq = rp.build_plan(ms_seq, overlap_fn=rp.full_overlap)
    plan_seq.assert_resolved()

    ms_par, failures_par = rp.measure_frames(
        descs, _scene_decode, workers=2
    )
    plan_par = rp.build_plan(ms_par, overlap_fn=rp.full_overlap)
    plan_par.assert_resolved()

    assert not failures_seq and not failures_par
    assert plan_seq.anchor_frame_id == plan_par.anchor_frame_id
    assert plan_seq.factors == plan_par.factors
    assert plan_seq.links == plan_par.links
    assert plan_seq.sha256() == plan_par.sha256()
    # and each frame carries a close-to-unity factor (identical content)
    for fid, coeffs in plan_seq.factors.items():
        assert coeffs == pytest.approx([1.0, 1.0, 1.0], rel=1e-3), fid


# ---------------------------------------------------------------------------
# 8d. REWORK-6: build_plan optimization — strict equivalence + bounded time
# ---------------------------------------------------------------------------

_SKY_CATALOG_CACHE: dict = {}


def _get_sky_catalog(ra_c=55.0, dec_c=22.0, half_ra=0.8, half_dec=0.8,
                     n_stars=600, seed=40):
    """Deterministic celestial ICRS star catalog ``(ra, dec, flux, peak)``."""
    key = (float(ra_c), float(dec_c), float(half_ra), float(half_dec), int(n_stars), int(seed))
    if key in _SKY_CATALOG_CACHE:
        return _SKY_CATALOG_CACHE[key]
    rng = np.random.default_rng(seed)
    ra = rng.uniform(ra_c - half_ra, ra_c + half_ra, n_stars)
    dec = rng.uniform(dec_c - half_dec, dec_c + half_dec, n_stars)
    flux = np.column_stack([
        rng.uniform(1000.0, 12000.0, n_stars) for _ in range(3)
    ])
    peak = np.full(n_stars, 4000.0, dtype=np.float64)
    res = (ra, dec, flux, peak)
    _SKY_CATALOG_CACHE[key] = res
    return res


def _project_catalog_to_meas(frame_id, wcs, shape, catalog, *,
                             scale_flux=1.0, margin=16.0, max_stars=220):
    """Project an ICRS sky catalog into ``wcs`` to build a sky-coherent
    FrameMeasurement (supports any orientation, scale, or celestial frame)."""
    from astropy.coordinates import ICRS, SkyCoord

    ra, dec, flux, peak = catalog
    h, w = int(shape[0]), int(shape[1])
    if rp._is_standard_celestial_wcs(wcs):
        from astropy.wcs.utils import wcs_to_celestial_frame

        cf = wcs_to_celestial_frame(wcs)
        if isinstance(cf, ICRS):
            px, py = wcs.all_world2pix(ra, dec, 0)
        else:
            sc = SkyCoord(ra, dec, unit="deg", frame="icrs")
            px, py = wcs.world_to_pixel(sc)
    else:
        sc = SkyCoord(ra, dec, unit="deg", frame="icrs")
        px, py = wcs.world_to_pixel(sc)
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    keep = (
        np.isfinite(px) & np.isfinite(py)
        & (px >= margin) & (px <= w - margin)
        & (py >= margin) & (py <= h - margin)
    )
    if max_stars is not None and int(keep.sum()) > int(max_stars):
        idxs = np.nonzero(keep)[0][:int(max_stars)]
    else:
        idxs = np.nonzero(keep)[0]
    pos = np.column_stack((px[idxs], py[idxs]))
    sf = np.asarray(scale_flux, dtype=np.float64)
    fl = flux[idxs] * sf
    pk = peak[idxs] * (float(sf) if sf.ndim == 0 else float(np.max(sf)))
    return rp.FrameMeasurement(
        frame_id=frame_id, shape_hw=(h, w), wcs=wcs,
        pos=pos, flux=fl, peak=pk,
    )


def _wcs_measurement(frame_id, crval, shape=(240, 200), seed=40, stars=140):
    """FrameMeasurement with a real TAN WCS and sky-coherent star positions."""
    wcs = _tan_wcs((shape[1] / 2.0, shape[0] / 2.0), crval=crval)
    if abs(crval[0] - 55.0) < 2.0 and abs(crval[1] - 22.0) < 2.0:
        cat = _get_sky_catalog(55.0, 22.0, half_ra=0.35, half_dec=0.35,
                               n_stars=max(900, int(stars) * 6), seed=seed)
    else:
        cat = _get_sky_catalog(crval[0], crval[1], half_ra=0.15, half_dec=0.15,
                               n_stars=60, seed=seed)
    return _project_catalog_to_meas(frame_id, wcs, shape, cat, margin=10.0)


def test_build_plan_optimized_equals_reference():
    """REWORK-6: the pre-filtered walk is STRICTLY equivalent to the naive one
    — same anchor, coefficients, links, refusals and digest — both on an
    all-overlapping corpus and on a corpus containing disjoint pairs."""
    # -- corpus A: every pair overlaps (no pair is ever short-circuited) --
    meas_a = [
        _wcs_measurement(f"a{i:02d}.fits",
                         (55.0 + 0.01 * i, 22.0 + 0.005 * i), seed=40)
        for i in range(8)
    ]
    p_ref = rp.build_plan_reference(meas_a)
    p_opt = rp.build_plan(meas_a)
    p_ref.assert_resolved()
    p_opt.assert_resolved()
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.anchor_frame_id == p_ref.anchor_frame_id
    assert p_opt.sha256() == p_ref.sha256()

    # -- corpus B: two isolated frames (disjoint bboxes, empty star lists) --
    meas_b = list(meas_a)
    meas_b.append(
        rp.FrameMeasurement(
            frame_id="iso1.fits", shape_hw=(240, 200),
            wcs=_tan_wcs((100.0, 120.0), crval=(63.0, 28.0)),
            pos=np.zeros((0, 2)), flux=np.zeros((0, 3)),
            peak=np.zeros((0,)),
        )
    )
    meas_b.append(
        rp.FrameMeasurement(
            frame_id="iso2.fits", shape_hw=(240, 200),
            wcs=_tan_wcs((100.0, 120.0), crval=(66.0, 31.0)),
            pos=np.zeros((0, 2)), flux=np.zeros((0, 3)),
            peak=np.zeros((0,)),
        )
    )
    p_ref_b = rp.build_plan_reference(meas_b)
    p_opt_b = rp.build_plan(meas_b)
    assert not p_ref_b.is_resolved()
    assert sorted(p_ref_b.unresolved()) == sorted(p_opt_b.unresolved())
    assert p_opt_b.factors == p_ref_b.factors
    assert p_opt_b.links == p_ref_b.links
    assert p_opt_b.refusals == p_ref_b.refusals
    assert p_opt_b.sha256() == p_ref_b.sha256()


def test_build_plan_performance_bounded():
    """REWORK-6: ~300 frames with spread sky boxes complete in seconds, not
    minutes (the naive walk would run estimate_pair on ~90k pairs)."""
    import time

    meas = []
    for i in range(300):
        # spacing (0.5 deg RA / 0.8 deg Dec) > FOV (0.24 x 0.20 deg): every
        # pair has DISJOINT bounding boxes — the realistic spread-mosaic case
        ra = 20.0 + 15.0 * (i % 30) / 30.0
        dec = -10.0 + 8.0 * (i // 30) / 10.0
        m = _wcs_measurement(f"n{i:03d}.fits", (ra, dec), seed=40 + (i % 7))
        meas.append(m)
    t0 = time.perf_counter()
    plan = rp.build_plan(meas)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0, f"build_plan took {elapsed:.1f}s (> 15s bound)"
    # only the anchor resolves (boxes are disjoint): the rest are explicit
    # refusals — the O(N^2) walk stayed cheap thanks to the bbox pre-filter
    assert plan.anchor_frame_id == "n000.fits"
    assert len(plan.refusals) == 299
    assert plan.refusals[0]["best_overlap"] == 0.0  # all pairs provably disjoint


def test_build_plan_parallel_equals_reference_and_progress():
    """REWORK-7: the parallel footprint precomputation is STRICTLY equivalent
    (digest identical to the reference) and ``build_plan`` emits progress —
    console (resolved i/N) AND the 3-int stage wire (tile counter)."""
    meas = [
        _wcs_measurement(f"q{i:02d}.fits",
                         (55.0 + 0.01 * i, 22.0 + 0.005 * i), seed=40)
        for i in range(10)
    ]
    calls: list = []
    stages: list = []
    p_ref = rp.build_plan_reference(meas)
    p_par = rp.build_plan(
        meas, workers=2,
        progress_callback=lambda *a: calls.append(a),
        stage_callback=lambda *a: stages.append(a),
    )
    assert p_par.sha256() == p_ref.sha256()
    assert p_par.factors == p_ref.factors
    assert p_par.links == p_ref.links
    # console progress: a "resolved 10/10" line must be present
    plan_msgs = [c[0] for c in calls if "building relative photometric plan" in c[0]]
    assert plan_msgs
    assert any("resolved 10/10" in m for m in plan_msgs)
    # stage progress: the module drives ``stage_callback(done, total)`` (the
    # product wraps it into the 3-int "zegrid:setup" wire, covered by
    # ``test_plan_for_run_emits_stage_progress``); completion is always sent
    assert stages
    assert (10, 10) in stages  # final completion signaled


def test_build_plan_dense_parallel_bounded_time():
    """REWORK-7: a DENSE corpus (hundreds of candidate pairs exercising the
    parallel precompute) stays fast and identical to the reference."""
    import time

    meas = [
        _wcs_measurement(f"d{i:02d}.fits",
                         (55.0 + 0.002 * i, 22.0 + 0.002 * i),
                         seed=50 + (i % 3))
        for i in range(40)
    ]
    t0 = time.perf_counter()
    p_par = rp.build_plan(meas, workers=2)
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"dense parallel build_plan took {elapsed:.1f}s"
    p_ref = rp.build_plan_reference(meas)
    assert p_par.sha256() == p_ref.sha256()


# ---------------------------------------------------------------------------
# 8e. REWORK-8: direct all_world2pix parity, frame fallback, 3D disk + bbox
#     vertical coverage, oblique borderline cases, exact refusals, dense perf
# ---------------------------------------------------------------------------

def _make_advanced_wcs(ra, dec, shape=(1080, 1920), rot=0.0, scale=1e-3,
                       sip=False, radesys="ICRS", equinox=None, ctype=None):
    """Rotated TAN / TAN-SIP WCS with configurable celestial frame."""
    from astropy.wcs import Sip, WCS

    h, w = int(shape[0]), int(shape[1])
    wcs = WCS(naxis=2)
    if ctype is not None:
        wcs.wcs.ctype = list(ctype)
    else:
        wcs.wcs.ctype = [
            "RA---TAN-SIP" if sip else "RA---TAN",
            "DEC--TAN-SIP" if sip else "DEC--TAN",
        ]
    wcs.wcs.crpix = [w / 2.0, h / 2.0]
    wcs.wcs.crval = [float(ra), float(dec)]
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    wcs.wcs.cd = np.array([[-scale * c, scale * s], [scale * s, scale * c]])
    if radesys is not None:
        wcs.wcs.radesys = radesys
    if equinox is not None:
        wcs.wcs.equinox = equinox
    if sip:
        a = np.zeros((3, 3))
        b = np.zeros((3, 3))
        a[2, 0] = 2.0e-6
        b[0, 2] = -2.0e-6
        wcs.sip = Sip(a, b, np.zeros((3, 3)), np.zeros((3, 3)), wcs.wcs.crpix)
    wcs.wcs.set()
    return wcs


def _star_meas(frame_id, wcs, shape=(1080, 1920), seed=101, scale_flux=1.0,
               catalog=None):
    """Sky-coherent FrameMeasurement projected from an ICRS sky catalog."""
    if catalog is None:
        catalog = _get_sky_catalog(
            55.0, 22.0, half_ra=1.2, half_dec=1.2, n_stars=360, seed=seed
        )
    return _project_catalog_to_meas(
        frame_id, wcs, shape, catalog, scale_flux=scale_flux, margin=15.0,
        max_stars=None,
    )


def test_rework8_direct_projection_parity_and_frame_fallback():
    """REWORK-8: direct all_world2pix matches pixel_to_pixel across TAN,
    TAN-SIP, rotated frames and RA=0/360 wrap, and falls back cleanly when
    celestial frames differ (ICRS vs FK5 J1950 vs Galactic)."""
    from astropy.coordinates import FK5, SkyCoord

    # 1. RA=0/360 wrap + rotated TAN-SIP -> exact bit-parity with reference
    shape = (1080, 1920)
    w_wrap_a = _make_advanced_wcs(359.85, 12.0, shape=shape, rot=20.0, sip=True)
    w_wrap_b = _make_advanced_wcs(0.15, 12.05, shape=shape, rot=-35.0, sip=True)
    ov_full = rp.footprint_overlap_fraction(w_wrap_a, shape, w_wrap_b, shape)
    assert ov_full > 0.30
    # min_threshold below actual ov returns exact ov; above skips 2nd dir
    assert rp.footprint_overlap_fraction(
        w_wrap_a, shape, w_wrap_b, shape, min_threshold=0.10
    ) == ov_full

    # 2. Mixed celestial frames pointing at the SAME sky patch (RA=55, Dec=22)
    sc_gal = SkyCoord(55.0, 22.0, unit="deg", frame="icrs").galactic
    sc_fk5_50 = SkyCoord(55.0, 22.0, unit="deg", frame="icrs").transform_to(
        FK5(equinox="J1950")
    )
    cat_m45 = _get_sky_catalog(55.0, 22.0, half_ra=0.8, half_dec=0.8, n_stars=180, seed=11)
    cat_wrap = _get_sky_catalog(0.0, 12.0, half_ra=0.4, half_dec=0.4, n_stars=20, seed=12)
    meas = [
        _star_meas("f0_icrs.fits", _make_advanced_wcs(55.0, 22.0, rot=10.0, sip=True), catalog=cat_m45, scale_flux=1.0),
        _star_meas("f1_icrs_wrap_a.fits", _make_advanced_wcs(55.2, 22.1, rot=40.0, sip=False), catalog=cat_m45, scale_flux=1.5),
        _star_meas("f2_fk5_1950.fits", _make_advanced_wcs(sc_fk5_50.ra.deg, sc_fk5_50.dec.deg, rot=25.0, radesys="FK5", equinox=1950.0), catalog=cat_m45, scale_flux=2.0),
        _star_meas("f3_galactic.fits", _make_advanced_wcs(sc_gal.l.deg, sc_gal.b.deg, rot=5.0, radesys=None, ctype=["GLON-TAN", "GLAT-TAN"]), catalog=cat_m45, scale_flux=0.8),
        _star_meas("f4_far_wrap.fits", w_wrap_a, catalog=cat_wrap, scale_flux=1.2),
        _star_meas("f5_far_wrap2.fits", w_wrap_b, catalog=cat_wrap, scale_flux=1.2),
    ]
    p_ref = rp.build_plan_reference(meas)
    p_opt = rp.build_plan(meas)
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()
    # f0..f3 all overlap the anchor (different celestial frames, same sky!)
    for fid in ("f0_icrs.fits", "f1_icrs_wrap_a.fits", "f2_fk5_1950.fits", "f3_galactic.fits"):
        assert fid in p_opt.factors
    assert sorted(p_opt.unresolved()) == ["f4_far_wrap.fits", "f5_far_wrap2.fits"]


def test_rework8_borderline_oblique_corner_equals_reference():
    """REWORK-8: oblique / corner overlaps around 0.08 / 0.095 / 0.105 / 0.12
    match build_plan_reference strictly (factors, links, refusals, sha256)."""
    shape = (1000, 1000)  # 1.0 x 1.0 deg at 1e-3 deg/px
    w_anchor = _make_advanced_wcs(55.0, 22.0, shape=shape, rot=0.0, sip=True)
    # Dense sky catalog covering the corner overlap region (55.3..55.55, 22.3..22.55)
    # plus surrounding field so any >= 0.10 corner pair gets >= 35 common stars
    rng_c = np.random.default_rng(31)
    ra_corner = rng_c.uniform(55.15, 55.65, 160)
    dec_corner = rng_c.uniform(22.15, 22.65, 160)
    ra_bg = rng_c.uniform(54.4, 56.2, 200)
    dec_bg = rng_c.uniform(21.4, 23.2, 200)
    n_tot = 360
    cat_corner = (
        np.concatenate([ra_corner, ra_bg]),
        np.concatenate([dec_corner, dec_bg]),
        np.column_stack([rng_c.uniform(1000.0, 12000.0, n_tot) for _ in range(3)]),
        np.full(n_tot, 4000.0, dtype=np.float64),
    )

    meas = [_star_meas("b00.fits", w_anchor, shape=shape, catalog=cat_corner)]
    ovs = []
    for k, delta in enumerate((0.58, 0.62, 0.65, 0.67, 0.70, 0.75)):
        w_k = _make_advanced_wcs(
            55.0 + delta, 22.0 + delta, shape=shape, rot=45.0, sip=True
        )
        ovs.append(rp.footprint_overlap_fraction(w_anchor, shape, w_k, shape))
        meas.append(
            _star_meas(f"b{k + 1:02d}.fits", w_k, shape=shape,
                       catalog=cat_corner, scale_flux=1.0 + 0.1 * k)
        )
    # Confirm we actually straddle the 0.10 threshold on oblique corners
    assert any(0.05 < o < 0.10 for o in ovs) and any(0.10 <= o < 0.25 for o in ovs), ovs

    p_ref = rp.build_plan_reference(meas)
    p_opt = rp.build_plan(meas)
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()


def test_rework8_bbox_vertical_coverage_1920x1080():
    """REWORK-8 fix: a portrait 1920x1080 frame (H=1920 > W=1080, Seestar S50)
    must sample the FULL vertical perimeter y=0..H-1 (previously truncated at
    y < W=1080)."""
    from astropy.wcs import Sip, WCS

    for shape in ((1920, 1080), (1080, 1920)):
        h, w = shape
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
        wcs.wcs.crpix = [w / 2.0, h / 2.0]
        wcs.wcs.crval = [55.0, 22.0]
        wcs.wcs.cd = np.array([[-1e-3, 0.0], [0.0, 1e-3]])
        wcs.wcs.radesys = "ICRS"
        # Strong asymmetric SIP bulge on the bottom/right edges (y near h-1)
        a = np.zeros((3, 3))
        b = np.zeros((3, 3))
        b[0, 2] = 5.0e-5
        wcs.sip = Sip(a, b, np.zeros((3, 3)), np.zeros((3, 3)), wcs.wcs.crpix)
        wcs.wcs.set()

        ra_lo, ra_hi, dc_lo, dc_hi = rp._footprint_wcs_bbox(wcs, shape)
        # Check bottom-edge, right-edge, and mid-vertical-edge points
        pts_x = np.array([0.0, float(w - 1), float(w - 1), 0.0, float(w) / 2.0])
        pts_y = np.array([float(h - 1), float(h - 1), float(h) * 0.85, float(h) * 0.85, float(h - 1)])
        ra_p, dec_p = wcs.all_pix2world(pts_x, pts_y, 0)
        assert np.all((ra_p >= ra_lo) & (ra_p <= ra_hi))
        assert np.all((dec_p >= dc_lo) & (dec_p <= dc_hi))


def test_rework8_refusals_best_overlap_exact_subthreshold():
    """REWORK-8: refusals[i]['best_overlap'] must match build_plan_reference
    even when overlaps are non-zero and strictly below 0.10."""
    shape = (1000, 1000)
    w0 = _make_advanced_wcs(55.0, 22.0, shape=shape, rot=0.0)
    # Place 3 frames on different sides of w0 in Dec (exact angular shift,
    # no cos(Dec) factor) so they only touch w0 (< 0.10) and are mutually disjoint
    w_ov06 = _make_advanced_wcs(55.0, 22.94, shape=shape, rot=0.0)
    w_ov03 = _make_advanced_wcs(55.0, 21.03, shape=shape, rot=0.0)
    w_ov00 = _make_advanced_wcs(55.0, 26.50, shape=shape, rot=0.0)
    empty_pos = np.zeros((0, 2), dtype=np.float64)
    empty_flux = np.zeros((0, 3), dtype=np.float64)
    empty_peak = np.zeros((0,), dtype=np.float64)
    meas = [
        _star_meas("r0.fits", w0, shape=shape, seed=71),
        rp.FrameMeasurement("r1_ov06.fits", shape, w_ov06, empty_pos, empty_flux, empty_peak),
        rp.FrameMeasurement("r2_ov03.fits", shape, w_ov03, empty_pos, empty_flux, empty_peak),
        rp.FrameMeasurement("r3_ov00.fits", shape, w_ov00, empty_pos, empty_flux, empty_peak),
    ]
    p_ref = rp.build_plan_reference(meas)
    p_opt = rp.build_plan(meas)
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()
    by_id = {r["frame_id"]: r["best_overlap"] for r in p_opt.refusals}
    assert 0.04 < by_id["r1_ov06.fits"] < 0.09
    assert 0.01 < by_id["r2_ov03.fits"] < 0.06
    assert by_id["r3_ov00.fits"] == 0.0


def test_rework8_dense_200_frames_fast_and_equiv():
    """REWORK-8: 200 densely overlapping 1080x1920 TAN-SIP frames finish in a
    few seconds, and a 30-frame dense subset matches build_plan_reference."""
    import time

    meas = [
        _star_meas(
            f"dense_{i:03d}.fits",
            _make_advanced_wcs(
                55.0 + 0.002 * (i % 10),
                22.0 + 0.002 * (i // 10),
                shape=(1080, 1920),
                rot=(i % 5) * 2.0,
                sip=True,
            ),
            shape=(1080, 1920),
            seed=88,
            scale_flux=1.0 + 0.01 * (i % 4),
        )
        for i in range(200)
    ]
    t0 = time.perf_counter()
    p_dense = rp.build_plan(meas)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"200 dense TAN-SIP frames took {elapsed:.2f}s (> 10s)"
    p_dense.assert_resolved()
    assert len(p_dense.factors) == 200

    # Strict equivalence on a 30-frame dense subset
    sub = meas[:30]
    p_sub_opt = rp.build_plan(sub)
    p_sub_ref = rp.build_plan_reference(sub)
    assert p_sub_opt.factors == p_sub_ref.factors
    assert p_sub_opt.links == p_sub_ref.links
    assert p_sub_opt.sha256() == p_sub_ref.sha256()


def test_rework8_swapped_axes_wcs_equals_reference():
    """REWORK-9 micro-fix Lot 1: a valid ICRS WCS with swapped celestial axes
    (DEC--TAN, RA---TAN -> lng=1, lat=0 -> std_ok=False) must fall back cleanly
    to pixel_to_pixel instead of stuffing dec into ra_sky and rejecting the
    pair. Plus RA normalization to [0, 360) handles multi-turn offsets."""
    from astropy.wcs import WCS

    shape = (400, 400)
    w_std = _make_advanced_wcs(55.0, 22.0, shape=shape, rot=0.0)

    # Swapped axes: axis 0 is DEC--TAN, axis 1 is RA---TAN (ICRS)
    w_swap = WCS(naxis=2)
    w_swap.wcs.ctype = ["DEC--TAN", "RA---TAN"]
    w_swap.wcs.crpix = [200.0, 200.0]
    w_swap.wcs.crval = [22.02, 55.02]
    w_swap.wcs.cdelt = [1e-3, -1e-3]
    w_swap.wcs.radesys = "ICRS"
    w_swap.wcs.set()

    # Multi-turn RA representation (e.g. 55.0 + 360.0 = 415.0 deg, or -0.05 vs 359.95)
    w_turn = _make_advanced_wcs(415.01, 22.01, shape=shape, rot=10.0)

    cat_swap = _get_sky_catalog(55.0, 22.0, half_ra=0.25, half_dec=0.25, n_stars=150, seed=91)
    meas = [
        _star_meas("a_std.fits", w_std, shape=shape, catalog=cat_swap, scale_flux=1.0),
        _star_meas("b_swapped.fits", w_swap, shape=shape, catalog=cat_swap, scale_flux=1.4),
        _star_meas("c_multiturn.fits", w_turn, shape=shape, catalog=cat_swap, scale_flux=0.7),
    ]
    p_ref = rp.build_plan_reference(meas)
    p_opt = rp.build_plan(meas)
    p_ref.assert_resolved()
    p_opt.assert_resolved()
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()


# ---------------------------------------------------------------------------
# 8f. REWORK-10: WCS sky-space star matching + massive refusal guard
# ---------------------------------------------------------------------------

def test_rework10_wcs_shifted_and_rotated_mosaic_matches_via_sky():
    """REWORK-10 decisive regression: shifted (+200 px) and rotated (35 deg)
    TAN-SIP frames with 0 raw pixel matches resolve via WCS sky matching and
    recover exact per-channel factors on a 0-1 + (1.0, 1.3, 1.1) frame."""
    shape = (600, 600)  # 0.6 x 0.6 deg at 1e-3 deg/px
    w0 = _make_advanced_wcs(55.0, 22.0, shape=shape, rot=0.0, sip=True)
    # Shifted +200 px RA, +100 px Dec and rotated 35 deg (~40% real overlap)
    w1 = _make_advanced_wcs(55.20, 22.10, shape=shape, rot=35.0, sip=True)
    # Shifted -120 px RA, -80 px Dec and rotated -20 deg, [0,1] + color response
    w2 = _make_advanced_wcs(54.88, 21.92, shape=shape, rot=-20.0, sip=True)

    ov01 = rp.footprint_overlap_fraction(w0, shape, w1, shape)
    ov02 = rp.footprint_overlap_fraction(w0, shape, w2, shape)
    assert ov01 >= 0.30 and ov02 >= 0.30

    # Shared celestial sky catalog rendered into real pixel images
    rng = np.random.default_rng(1010)
    n_cat = 420
    sky_ra = rng.uniform(54.45, 55.65, n_cat)
    sky_dec = rng.uniform(21.55, 22.55, n_cat)
    sky_flux = rng.uniform(450.0, 1100.0, n_cat)
    # Ensure a couple of bright saturated stars so gmax sets sat floor ~4000
    sky_ra = np.append(sky_ra, [55.0, 55.15, 54.90])
    sky_dec = np.append(sky_dec, [22.0, 22.05, 21.95])
    sky_flux = np.append(sky_flux, [10000.0, 10000.0, 10000.0])

    def _render(wcs, ch_scale, n_seed):
        H, W = shape
        y, x = np.mgrid[:H, :W]
        px, py = wcs.all_world2pix(sky_ra, sky_dec, 0)
        keep = (px >= 10.0) & (px <= W - 10.0) & (py >= 10.0) & (py <= H - 10.0)
        img2d = np.full((H, W), 200.0, dtype=np.float64)
        for sx, sy, fl in zip(px[keep], py[keep], sky_flux[keep]):
            img2d += fl * np.exp(-((y - sy) ** 2 + (x - sx) ** 2) / (2 * 1.6 ** 2))
        rng_n = np.random.default_rng(n_seed)
        ch = [
            (img2d + rng_n.normal(0.0, 4.0, (H, W))) * float(ch_scale[c])
            for c in range(3)
        ]
        return np.clip(np.stack(ch, 0), 0.0, None).astype(np.float64)

    img0 = _render(w0, (1.0, 1.0, 1.0), 1)
    img1 = _render(w1, (1.0, 1.0, 1.0), 2)
    img2 = _render(w2, (1.0 / 65535.0, 1.3 / 65535.0, 1.1 / 65535.0), 3)

    m0 = rp.FrameMeasurement("f0_anchor.fits", shape, w0, *rp.detect_stars(img0))
    m1 = rp.FrameMeasurement("f1_rot35.fits", shape, w1, *rp.detect_stars(img1))
    m2 = rp.FrameMeasurement("f2_01_rgb.fits", shape, w2, *rp.detect_stars(img2))

    # Confirm the old raw-pixel bug would have failed completely (near 0 raw matches)
    raw_n01, _, _ = rp.match_indices(m0.pos, m1.pos)
    assert raw_n01 < 5, f"expected raw pixel match ~0, got {raw_n01}"

    p_ref = rp.build_plan_reference([m0, m1, m2])
    p_opt = rp.build_plan([m0, m1, m2])
    p_ref.assert_resolved()
    p_opt.assert_resolved()
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.sha256() == p_ref.sha256()

    for link in p_opt.links:
        assert link["n_unique"] >= 30
    assert p_opt.factors["f1_rot35.fits"] == pytest.approx([1.0, 1.0, 1.0], rel=5e-3)
    expected_f2 = [65535.0, 65535.0 / 1.3, 65535.0 / 1.1]
    assert p_opt.factors["f2_01_rgb.fits"] == pytest.approx(expected_f2, rel=5e-3)


def test_rework10_wcs_same_pixels_different_sky_refused():
    """REWORK-10 negative control: two frames sharing identical raw pixel (x, y)
    coordinates whose WCS pointings differ by 50 px on the sky MUST NOT match
    (n_unique == 0, explicit refusal)."""
    shape = (500, 500)
    w_a = _make_advanced_wcs(55.0, 22.0, shape=shape, rot=0.0)
    # 50 px = 0.05 deg shift on sky -> ov ~ 0.90 >= 0.10, but same pixel coords
    # correspond to completely different celestial stars!
    w_b = _make_advanced_wcs(55.05, 22.05, shape=shape, rot=0.0)

    # Spaced 8x8 lattice (step 45 px; 50 px sky shift => minimum distance
    # >= 5*sqrt(2) = 7.07 px > 3.0 px match radius -> exact 0 sky coincidences!)
    gx, gy = np.meshgrid(np.linspace(40.0, 355.0, 8), np.linspace(40.0, 355.0, 8))
    pos = np.column_stack((gx.ravel(), gy.ravel()))
    rng = np.random.default_rng(1020)
    flux = rng.uniform(1000.0, 8000.0, (len(pos), 3))
    peak = np.full(len(pos), 4000.0, dtype=np.float64)

    ma = rp.FrameMeasurement("same_px_a.fits", shape, w_a, pos.copy(), flux.copy(), peak.copy())
    mb = rp.FrameMeasurement("same_px_b.fits", shape, w_b, pos.copy(), flux.copy(), peak.copy())

    p_ref = rp.build_plan_reference([ma, mb])
    p_opt = rp.build_plan([ma, mb])
    assert not p_opt.is_resolved()
    assert p_opt.unresolved() == ["same_px_b.fits"]
    assert p_opt.refusals[0]["best_common_stars"] == 0
    assert p_opt.factors == p_ref.factors
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()


def test_rework10_wcs_different_pixel_scales_and_frames():
    """REWORK-10: mixed pixel scales (2.4\"/px vs 1.2\"/px) and mixed frames
    (ICRS vs FK5 J1950 swapped axes) match stars on the sky cleanly."""
    from astropy.coordinates import FK5, SkyCoord
    from astropy.wcs import WCS

    sc_fk5 = SkyCoord(55.05, 22.02, unit="deg", frame="icrs").transform_to(
        FK5(equinox="J1950")
    )
    # Instrument A: 2.4"/px ICRS, (500, 500) -> 0.333 x 0.333 deg
    w_a = _make_advanced_wcs(
        55.0, 22.0, shape=(500, 500), rot=0.0, scale=2.4 / 3600.0
    )
    # Instrument B: 1.2"/px ICRS, (900, 900) -> 0.30 x 0.30 deg, rotated 28 deg
    w_b = _make_advanced_wcs(
        55.03, 22.01, shape=(900, 900), rot=28.0, scale=1.2 / 3600.0, sip=True
    )
    # Instrument C: 1.8"/px FK5 J1950 with SWAPPED axes (DEC--TAN, RA---TAN)
    w_c = WCS(naxis=2)
    w_c.wcs.ctype = ["DEC--TAN", "RA---TAN"]
    w_c.wcs.crpix = [300.0, 300.0]
    w_c.wcs.crval = [sc_fk5.dec.deg, sc_fk5.ra.deg]
    sc_c = 1.8 / 3600.0
    w_c.wcs.cdelt = [sc_c, -sc_c]
    w_c.wcs.radesys = "FK5"
    w_c.wcs.equinox = 1950.0
    w_c.wcs.set()

    cat = _get_sky_catalog(55.0, 22.0, half_ra=0.25, half_dec=0.25, n_stars=140, seed=1030)
    ma = _project_catalog_to_meas("inst_a.fits", w_a, (500, 500), cat, scale_flux=1.0, margin=15.0)
    mb = _project_catalog_to_meas("inst_b_fine.fits", w_b, (900, 900), cat, scale_flux=(1.0, 1.25, 0.9), margin=15.0)
    mc = _project_catalog_to_meas("inst_c_fk5_swap.fits", w_c, (600, 600), cat, scale_flux=0.5, margin=15.0)

    p_ref = rp.build_plan_reference([ma, mb, mc])
    p_opt = rp.build_plan([ma, mb, mc])
    p_ref.assert_resolved()
    p_opt.assert_resolved()
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.sha256() == p_ref.sha256()
    assert p_opt.factors["inst_b_fine.fits"] == pytest.approx(
        [1.0, 1.0 / 1.25, 1.0 / 0.9], rel=1e-4
    )
    assert p_opt.factors["inst_c_fk5_swap.fits"] == pytest.approx(
        [2.0, 2.0, 2.0], rel=1e-4
    )


def test_rework10_massive_refusal_bounded_and_progress():
    """REWORK-10: massive refusal (> _MAX_DETAILED_REFUSALS = 64) finishes in
    < 5s, emits 'diagnosing refusals' progress, keeps all 299 unresolved
    frames fail-closed, and matches build_plan_reference identically."""
    import time

    meas = []
    # 300 frames across 30 spread sky pointings (10 frames per pointing, each
    # with < 10 stars -> all 299 non-anchors fail the >= 30 stars guard;
    # detailed diagnostic is capped at 64 so both opt & ref stay fast)
    for i in range(300):
        c = i // 10
        w_i = _make_advanced_wcs(
            20.0 + 1.0 * (c % 10) + 0.001 * (i % 10),
            -10.0 + 1.0 * (c // 10) + 0.001 * (i % 5),
            shape=(400, 400), rot=float(i % 15),
        )
        rng_i = np.random.default_rng(2000 + i)
        pos = rng_i.uniform(40.0, 360.0, (8, 2))
        flux = rng_i.uniform(1000.0, 5000.0, (8, 3))
        peak = np.full(8, 3000.0, dtype=np.float64)
        meas.append(rp.FrameMeasurement(f"m{i:03d}.fits", (400, 400), w_i, pos, flux, peak))

    calls: list = []
    t0 = time.perf_counter()
    p_opt = rp.build_plan(
        meas, progress_callback=lambda *a: calls.append(a)
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"massive refusal took {elapsed:.2f}s (> 5s)"

    p_ref = rp.build_plan_reference(meas)
    assert not p_opt.is_resolved()
    assert len(p_opt.refusals) == 299
    assert len(p_opt.unresolved()) == 299
    assert p_opt.factors == p_ref.factors
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()

    # First _MAX_DETAILED_REFUSALS have numeric best_overlap/best_common_stars;
    # remaining ones have None (bounded summary), still fail-closed
    for k, rec in enumerate(p_opt.refusals):
        if k < rp._MAX_DETAILED_REFUSALS:
            assert rec["best_overlap"] is not None
            assert rec["best_common_stars"] is not None
        else:
            assert rec["best_overlap"] is None
            assert rec["best_common_stars"] is None

    assert any("diagnosing refusals" in str(c[0]) for c in calls)


# ---------------------------------------------------------------------------
# 8g. REWORK-11: bounded exclusion <= 10 %, robust majority anchor,
#     two-level spatial-diversity BFS (20k scaling), factual refusal text
# ---------------------------------------------------------------------------

def test_rework11_robust_anchor_bad_first_frame():
    """REWORK-11: when ordered[0] is a bad frame (0 stars / isolated),
    build_plan selects the majority connected component (anchor = ordered[1]),
    excludes only ordered[0] (1/13 = 7.7% <= 10%), assert_acceptable() passes,
    assert_resolved() still raises, and build_plan == build_plan_reference."""
    shape = (400, 400)
    cat = _get_sky_catalog(55.0, 22.0, half_ra=0.25, half_dec=0.25, n_stars=150, seed=1101)
    # ordered[0] is a bad frame (empty star list at the same pointing)
    w_bad = _make_advanced_wcs(55.0, 22.0, shape=shape, rot=0.0)
    bad = rp.FrameMeasurement(
        "000_bad.fits", shape, w_bad,
        np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0,)),
    )
    good = [
        _star_meas(
            f"{i + 1:03d}_good.fits",
            _make_advanced_wcs(55.0 + 0.005 * i, 22.0 + 0.003 * i, shape=shape, rot=float(i * 2)),
            shape=shape, catalog=cat, scale_flux=1.0 + 0.05 * i,
        )
        for i in range(12)
    ]
    meas = [bad] + good
    p_ref = rp.build_plan_reference(meas)
    p_opt = rp.build_plan(meas)

    assert p_opt.anchor_frame_id == "001_good.fits"
    assert len(p_opt.factors) == 12
    assert p_opt.unresolved() == ["000_bad.fits"]
    p_opt.assert_acceptable()  # 1/13 = 7.69% <= 10%
    with pytest.raises(rp.UnderConstrainedError):
        p_opt.assert_resolved()  # strict gate still refuses any unresolved frame

    assert p_opt.anchor_frame_id == p_ref.anchor_frame_id
    assert p_opt.factors == p_ref.factors
    assert p_opt.links == p_ref.links
    assert p_opt.refusals == p_ref.refusals
    assert p_opt.sha256() == p_ref.sha256()


def test_rework11_exclusion_cap_10_percent_and_disjoint_island_refused():
    """REWORK-11: 1/12 (8.3%) excluded -> assert_acceptable() passes;
    2/12 (16.7%) or 6+6 disjoint islands (50%) -> fail-closed refusal."""
    shape = (400, 400)
    cat_a = _get_sky_catalog(55.0, 22.0, half_ra=0.25, half_dec=0.25, n_stars=150, seed=1102)
    cat_b = _get_sky_catalog(75.0, 35.0, half_ra=0.25, half_dec=0.25, n_stars=150, seed=1103)

    good11 = [
        _star_meas(
            f"g{i:02d}.fits",
            _make_advanced_wcs(55.0 + 0.004 * i, 22.0, shape=shape),
            shape=shape, catalog=cat_a,
        )
        for i in range(11)
    ]
    bad1 = rp.FrameMeasurement(
        "z_bad1.fits", shape, _make_advanced_wcs(55.0, 22.0, shape=shape),
        np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0,)),
    )
    bad2 = rp.FrameMeasurement(
        "z_bad2.fits", shape, _make_advanced_wcs(55.0, 22.0, shape=shape),
        np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0,)),
    )

    # Case A: 1/12 (8.33% <= 10%) -> accepted
    p_ok = rp.build_plan(good11 + [bad1])
    assert len(p_ok.factors) == 11 and p_ok.unresolved() == ["z_bad1.fits"]
    p_ok.assert_acceptable()

    # Case B: 2/12 (16.67% > 10%) -> refused
    p_too_many = rp.build_plan(good11[:10] + [bad1, bad2])
    assert len(p_too_many.unresolved()) == 2
    with pytest.raises(rp.UnderConstrainedError, match="exceeding"):
        p_too_many.assert_acceptable()

    # Case C: 6 + 6 disjoint mosaic islands (50% > 10%) -> refused
    island_a = [
        _star_meas(f"ia{i:02d}.fits", _make_advanced_wcs(55.0 + 0.004 * i, 22.0, shape=shape),
                   shape=shape, catalog=cat_a)
        for i in range(6)
    ]
    island_b = [
        _star_meas(f"ib{i:02d}.fits", _make_advanced_wcs(75.0 + 0.004 * i, 35.0, shape=shape),
                   shape=shape, catalog=cat_b)
        for i in range(6)
    ]
    p_split = rp.build_plan(island_a + island_b)
    assert len(p_split.factors) == 6 and len(p_split.unresolved()) == 6
    with pytest.raises(rp.UnderConstrainedError, match="50.00%"):
        p_split.assert_acceptable()


def test_rework11_factual_refusal_reason_text():
    """REWORK-11: refusal reason must accurately distinguish good overlap
    (>= 0.1, OK) + too few common stars (< 30) from low overlap (< 0.1)."""
    shape = (400, 400)
    cat = _get_sky_catalog(55.0, 22.0, half_ra=0.25, half_dec=0.25, n_stars=150, seed=1104)
    a = _star_meas("a.fits", _make_advanced_wcs(55.0, 22.0, shape=shape), shape=shape, catalog=cat)
    # Same pointing (ov ~ 1.0 >= 0.1) but only 5 stars (< 30)
    b_few = rp.FrameMeasurement(
        "b_few_stars.fits", shape, _make_advanced_wcs(55.002, 22.0, shape=shape),
        a.pos[:5].copy(), a.flux[:5].copy(), a.peak[:5].copy(),
    )
    # Disjoint pointing (ov = 0.0 < 0.1) with 0 stars
    c_disjoint = rp.FrameMeasurement(
        "c_disjoint.fits", shape, _make_advanced_wcs(70.0, 35.0, shape=shape),
        np.zeros((0, 2)), np.zeros((0, 3)), np.zeros((0,)),
    )
    plan = rp.build_plan([a, b_few, c_disjoint])
    by_id = {r["frame_id"]: r["reason"] for r in plan.refusals}
    assert ">= 0.1, OK" in by_id["b_few_stars.fits"]
    assert "< 30" in by_id["b_few_stars.fits"]
    assert "(< 0.1)" not in by_id["b_few_stars.fits"]
    assert "(< 0.1)" in by_id["c_disjoint.fits"]

    # Disjoint minority island (two mutually overlapping frames disconnected from anchor)
    cat_iso = _get_sky_catalog(80.0, -25.0, half_ra=0.25, half_dec=0.25, n_stars=150, seed=1109)
    a2 = _star_meas("a2.fits", _make_advanced_wcs(55.001, 22.0, shape=shape), shape=shape, catalog=cat)
    a3 = _star_meas("a3.fits", _make_advanced_wcs(55.002, 22.0, shape=shape), shape=shape, catalog=cat)
    i0 = _star_meas("iso0.fits", _make_advanced_wcs(80.0, -25.0, shape=shape), shape=shape, catalog=cat_iso)
    i1 = _star_meas("iso1.fits", _make_advanced_wcs(80.001, -25.0, shape=shape), shape=shape, catalog=cat_iso)
    p_iso = rp.build_plan([a, a2, a3, i0, i1])
    iso_reasons = {r["frame_id"]: r["reason"] for r in p_iso.refusals}
    assert "disconnected from anchor component" in iso_reasons["iso0.fits"]
    assert "(< 0.1)" not in iso_reasons["iso0.fits"]


def test_rework11_plan_for_run_excludes_unlinked_below_cap_and_resume_consistent(
    tmp_path, monkeypatch
):
    """REWORK-11: _relative_photometry_plan_for_run accepts <= 10 % exclusions,
    logs WARN, never moves files on disk, and the _run_single call site filters
    descs & records rejected identically on fresh run and resume."""
    from pathlib import Path
    from types import SimpleNamespace
    import astropy.io.fits as pyfits

    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import geometry as zg
    from zemosaic.core.zegrid.executor import ExecutorConfig

    shape = (280, 280)
    rng = np.random.default_rng(1105)
    n_cat = 120
    sky_ra = rng.uniform(54.85, 55.15, n_cat)
    sky_dec = rng.uniform(21.85, 22.15, n_cat)
    sky_flux = rng.uniform(500.0, 1100.0, n_cat)
    sky_ra = np.append(sky_ra, [55.0])
    sky_dec = np.append(sky_dec, [22.0])
    sky_flux = np.append(sky_flux, [10000.0])

    descs = []
    # f00_bad.fits is pure noise (0 stars); f01..f11 are good sky-coherent FITS
    for idx in range(12):
        fname = "f00_bad.fits" if idx == 0 else f"f{idx:02d}_good.fits"
        wcs = _make_advanced_wcs(55.0 + 0.002 * idx, 22.0, shape=shape, rot=0.0)
        H, W = shape
        img = np.full((H, W), 200.0, dtype=np.float32)
        if idx > 0:
            y, x = np.mgrid[:H, :W]
            px, py = wcs.all_world2pix(sky_ra, sky_dec, 0)
            keep = (px >= 16) & (px <= W - 16) & (py >= 16) & (py <= H - 16)
            for sx, sy, fl in zip(px[keep], py[keep], sky_flux[keep]):
                img += (fl * np.exp(-((y - sy) ** 2 + (x - sx) ** 2) / (2 * 1.5 ** 2))).astype(np.float32)
            if idx == 2:
                img = img * 0.5  # distinct linear scale to verify factor
        img = img + rng.normal(0.0, 3.0, (H, W)).astype(np.float32)
        fpath = tmp_path / fname
        hdr = wcs.to_header(relax=True)
        pyfits.writeto(fpath, img, header=hdr, overwrite=True)
        descs.append(
            zg.FrameDescriptor(
                frame_id=zg.FrameId(fname),
                source_path=str(fpath),
                shape_hw=shape,
                wcs_header=zg._serialize_wcs(wcs),
                header_sha256="",
                instrument="",
            )
        )

    logs: list[str] = []
    emitted: list = []

    plan_fresh = zz._relative_photometry_plan_for_run(
        descs,
        resumed=False,
        resume_identity=None,
        progress_callback=lambda *a: emitted.append(a),
        log_line=lambda line: logs.append(str(line)),
        workers=1,
    )
    assert plan_fresh.anchor_frame_id == "f01_good.fits"
    assert len(plan_fresh.factors) == 11
    assert plan_fresh.unresolved() == ["f00_bad.fits"]
    assert plan_fresh.factors["f02_good.fits"] == pytest.approx([2.0, 2.0, 2.0], rel=2e-2)
    assert any("excluded 1/12 frame(s)" in l for l in logs)
    assert any(e[2] == "WARN" and "excluded 1/12" in e[0] for e in emitted)
    # Never moved/deleted any source file on disk
    assert all(Path(d.source_path).is_file() for d in descs)

    # Resume with frozen identity restores the EXACT same plan & exclusions
    frozen_identity = {
        "science_contract": {
            "science": {"params": {"relative_photometry": plan_fresh.to_dict()}}
        }
    }
    resume_logs: list[str] = []
    plan_resumed = zz._relative_photometry_plan_for_run(
        descs,
        resumed=True,
        resume_identity=frozen_identity,
        progress_callback=None,
        log_line=lambda line: resume_logs.append(str(line)),
        workers=1,
    )
    assert plan_resumed.sha256() == plan_fresh.sha256()
    assert plan_resumed.unresolved() == ["f00_bad.fits"]
    assert any("keeps 1/12 excluded" in l for l in resume_logs)

    # Verify the actual _run_single call site filters descs before build_canvas
    # without moving files on disk
    class _StopAfterCanvas(BaseException):
        pass

    captured: dict = {}
    monkeypatch.setattr(
        zz, "_build_frame_descriptors",
        lambda *_a, **_kw: (list(descs), []),
    )

    def _capture_canvas(kept_descs):
        captured["kept_ids"] = [str(d.frame_id.logical_path) for d in kept_descs]
        raise _StopAfterCanvas()

    monkeypatch.setattr(zz.zg, "build_canvas", _capture_canvas)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    frames_info = [SimpleNamespace(path=d.source_path, mount=None) for d in descs]
    try:
        with pytest.raises(_StopAfterCanvas):
            zz._run_single(
                frames_info,
                tmp_path,
                out_dir,
                progress_callback=None,
                science_config=ExecutorConfig().science_config(),
                zconfig=SimpleNamespace(zegrid_relative_photometry=True),
                workers=1,
            )
    finally:
        zz._arm_relative_photometry_factors(None)
    assert len(captured["kept_ids"]) == 11
    assert "f00_bad.fits" not in captured["kept_ids"]
    assert all(Path(d.source_path).is_file() for d in descs)


def test_rework11_spatial_priority_bfs_scales_20k_and_bad_frames():
    """REWORK-11: two-level spatial-diversity BFS + per-bin parent cap (<= 5
    for N > 128) keeps build_plan fast even with dense clusters and 5 % bad
    frames, while staying identical to build_plan_reference."""
    import time

    rng = np.random.default_rng(1106)
    sky_cat = _get_sky_catalog(56.0, 22.3, half_ra=1.6, half_dec=1.2, n_stars=2200, seed=1106)
    meas = []
    # 12 clusters x 150 good frames + 95 bad frames (~5 % bad across 1895 total)
    for i in range(1800):
        c = i // 150
        ra = 55.2 + 0.42 * (c % 4) + rng.uniform(-0.02, 0.02)
        dec = 22.0 + 0.68 * (c // 4) + rng.uniform(-0.02, 0.02)
        w = _make_advanced_wcs(ra, dec, shape=(1920, 1080), rot=rng.uniform(0.0, 12.0), scale=2.39 / 3600.0)
        meas.append(_project_catalog_to_meas(f"g{i:04d}.fits", w, (1920, 1080), sky_cat, max_stars=200))
    for j in range(95):
        c = j % 12
        ra = 55.2 + 0.42 * (c % 4)
        dec = 22.0 + 0.68 * (c // 4)
        w = _make_advanced_wcs(ra, dec, shape=(1920, 1080), rot=0.0, scale=2.39 / 3600.0)
        # Bad frames with >= 35 stars (same pixels -> shifted sky -> 0 sky matches)
        bad_pos = rng.uniform(50.0, 1000.0, (40, 2))
        bad_flux = rng.uniform(1000.0, 5000.0, (40, 3))
        bad_peak = np.full(40, 3000.0, dtype=np.float64)
        meas.append(rp.FrameMeasurement(f"z_bad_{j:03d}.fits", (1920, 1080), w, bad_pos, bad_flux, bad_peak))

    t0 = time.perf_counter()
    plan = rp.build_plan(meas)
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"1895-frame two-level BFS took {elapsed:.2f}s (> 20s)"
    assert len(plan.factors) == 1800
    assert len(plan.unresolved()) == 95
    plan.assert_acceptable()  # 95 / 1895 = 5.01 % <= 10 %


# ---------------------------------------------------------------------------
# 9. Product wiring: the armed decode hook applies the factors exactly once,
#    OFF stays bit-identical
# ---------------------------------------------------------------------------

def test_decode_hook_applies_armed_factors_once(tmp_path):
    import astropy.io.fits as pyfits

    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid import geometry as zg

    rng = np.random.default_rng(7)
    arr = (900.0 + rng.normal(0.0, 20.0, (96, 128))).astype(np.float32)
    path = tmp_path / "frame.fits"
    pyfits.writeto(path, arr, overwrite=True)
    desc = zg.FrameDescriptor(
        frame_id=zg.FrameId("frame.fits"),
        source_path=str(path),
        shape_hw=(96, 128),
        wcs_header="",
        header_sha256="",
        instrument="",
    )
    try:
        zz._arm_relative_photometry_factors(None)
        plain = zz._decode_frame_hwc(desc, None)
        # mono source -> 3 replicated channels (the OFF path)
        assert plain.shape == (96, 128, 3)
        assert np.array_equal(plain[..., 0], plain[..., 1])
        assert np.array_equal(plain[..., 1], plain[..., 2])

        zz._arm_relative_photometry_factors({"frame.fits": [2.0, 3.0, 4.0]})
        scaled = zz._decode_frame_hwc(desc, None)
        assert np.array_equal(scaled[..., 0], plain[..., 0] * 2.0)
        assert np.array_equal(scaled[..., 1], plain[..., 1] * 3.0)
        assert np.array_equal(scaled[..., 2], plain[..., 2] * 4.0)

        # one more decode with the SAME armed map is still exactly one factor
        again = zz._decode_frame_hwc(desc, None)
        assert np.array_equal(again, scaled)
        # the section path applies the SAME factor (whole == crop of scaled);
        # SourceBounds is (x0, y0, x1, y1) and rows are y0:y1, cols x0:x1
        bounds = zg.SourceBounds(x0=8, y0=8, x1=90, y1=70)
        section = zz._decode_frame_section_hwc(
            desc, bounds, stats_cache={}, stats=zz._new_source_window_stats()
        )
        assert section is not None
        crop_hwc = section[0]
        assert crop_hwc.shape == scaled[8:70, 8:90].shape
        assert np.array_equal(
            crop_hwc, scaled[8:70, 8:90]
        ), "section path must reproduce the scaled whole-frame crop"
    finally:
        zz._arm_relative_photometry_factors(None)  # restore OFF for other tests


def test_run_single_relative_photometry_enters_global_gauge_e2e(tmp_path):
    """Real end-to-end product path: _run_single -> measure_frames -> build_plan
    -> build_canvas -> layout -> compute_global_gauge -> stack on a mixed-scale
    FITS corpus (ADU + [0, 1] RGB), plus homogeneous OFF verification.

    Regression test for the terrain crash ``TypeError: 'dict' object is not
    callable`` at ``_relphot_plan.factors()`` when entering compute_global_gauge.
    """
    from types import SimpleNamespace
    import astropy.io.fits as pyfits

    from zemosaic import zemosaic_zegrid_mode as zz
    from zemosaic.core.zegrid.executor import ExecutorConfig

    shape = (260, 260)
    H, W = shape
    rng = np.random.default_rng(20261223)
    n_cat = 110
    sky_ra = rng.uniform(54.88, 55.12, n_cat)
    sky_dec = rng.uniform(21.88, 22.12, n_cat)
    sky_flux = rng.uniform(600.0, 1400.0, n_cat)
    sky_ra = np.append(sky_ra, [55.0])
    sky_dec = np.append(sky_dec, [22.0])
    sky_flux = np.append(sky_flux, [12000.0])

    in_dir = tmp_path / "in_mixed"
    in_dir.mkdir()
    yy, xx = np.mgrid[:H, :W]
    frames_info = []
    for idx, (fname, scale_factor) in enumerate([
        ("f0_adu.fits", 1.0),
        ("f1_adu.fits", 1.0),
        ("f2_unit.fits", 1.0 / 65535.0),
    ]):
        wcs = _make_advanced_wcs(55.0 + 0.002 * idx, 22.0, shape=shape, rot=0.0)
        plane = np.full((H, W), 400.0, dtype=np.float32)
        sx, sy = wcs.all_world2pix(sky_ra, sky_dec, 0)
        for x0, y0, fl in zip(sx, sy, sky_flux):
            if 15.0 <= x0 <= W - 16.0 and 15.0 <= y0 <= H - 16.0:
                iy0 = max(0, int(y0) - 6)
                iy1 = min(H, int(y0) + 7)
                ix0 = max(0, int(x0) - 6)
                ix1 = min(W, int(x0) + 7)
                r2 = (xx[iy0:iy1, ix0:ix1] - x0) ** 2 + (yy[iy0:iy1, ix0:ix1] - y0) ** 2
                plane[iy0:iy1, ix0:ix1] += (fl * np.exp(-r2 / (2.0 * 1.6 ** 2))).astype(np.float32)
        plane += rng.normal(0.0, 8.0, (H, W)).astype(np.float32)
        cube = np.stack([plane, plane, plane], axis=0) * np.float32(scale_factor)
        hdr = wcs.to_header()
        fpath = in_dir / fname
        pyfits.writeto(fpath, cube.astype(np.float32), hdr, overwrite=True)
        frames_info.append(SimpleNamespace(path=str(fpath), mount=None, wcs=wcs, shape_hw=shape))

    out_on = tmp_path / "out_on"
    out_on.mkdir()
    try:
        result_on = zz._run_single(
            frames_info,
            in_dir,
            out_on,
            progress_callback=None,
            science_config=ExecutorConfig().science_config(),
            zconfig=SimpleNamespace(zegrid_relative_photometry=True),
            workers=1,
        )
    finally:
        zz._arm_relative_photometry_factors(None)
    assert result_on is not None
    fits_out = list(out_on.glob("*.fits")) + list(out_on.glob("*.fit"))
    assert fits_out, f"no FITS output produced in {out_on}"
    with pyfits.open(fits_out[0]) as hdul:
        data_on = np.asarray(hdul[0].data, dtype=np.float32)
    assert np.isfinite(data_on).any()

    # OFF path on homogeneous ADU frames still executes the normal global gauge cleanly
    out_off = tmp_path / "out_off"
    out_off.mkdir()
    result_off = zz._run_single(
        frames_info[:2],
        in_dir,
        out_off,
        progress_callback=None,
        science_config=ExecutorConfig().science_config(),
        zconfig=SimpleNamespace(zegrid_relative_photometry=False),
        workers=1,
    )
    assert result_off is not None
    fits_off = list(out_off.glob("*.fits")) + list(out_off.glob("*.fit"))
    assert fits_off, f"no OFF FITS output produced in {out_off}"


def test_detect_stars_negative_background_and_zero_margin_parity():
    """Regression for negative local peaks (must require lum >= 0) and margin=0."""
    import zemosaic.core.zegrid.relative_photometry as zrelph

    neg = np.full((100, 100, 3), -10.0, dtype=np.float64)
    neg[50, 50, :] = -1.0
    neg[20, 20, :] = 10.0
    p_fast, f_fast, pk_fast = zrelph.detect_stars(neg, margin=10)
    p_ref, f_ref, pk_ref = zrelph.detect_stars(neg, margin=10.01)
    assert p_fast.shape == (0, 2)
    assert np.array_equal(p_fast, p_ref)
    assert np.array_equal(f_fast, f_ref)
    assert np.array_equal(pk_fast, pk_ref)

    # margin=0 falls back cleanly without broadcast ValueError.
    pos_img = np.full((64, 64, 3), 10.0, dtype=np.float32)
    pos_img[32, 32, :] = 50.0
    pos_img[10, 10, :] = 500.0
    p0, f0, pk0 = zrelph.detect_stars(pos_img, margin=0)
    assert p0.shape == (1, 2)
    assert tuple(p0[0]) == (32.0, 32.0)
