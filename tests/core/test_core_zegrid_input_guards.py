"""ZM-ZEGRID-INPUT-GUARDS: refuse unusable inputs early, never drop signal.

The run-level tests execute the real ``run_zegrid_mode`` on tiny FITS files.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from zemosaic import zemosaic_zegrid_mode as zz
from zemosaic.core.zegrid import input_checks as zinchk
from zemosaic.core.zegrid import photometric as zphot
from zemosaic.core.zegrid import streaming as zstream
from zemosaic.core.zegrid.file_provider import WindowedCanonicalProvider
from zemosaic.core.zegrid.science_adapter import MiniTileScienceConfig

HW = 256
SCALE = 0.001


def _write(path, col, data, *, uint16=False):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [12.0 + col * 0.9 * HW * SCALE, 0.0]
    wcs.wcs.crpix = [HW / 2.0, HW / 2.0]
    wcs.wcs.cd = np.array([[-SCALE, 0.0], [0.0, SCALE]])
    hdu = fits.PrimaryHDU(data.astype(np.uint16 if uint16 else np.float32))
    hdu.header.update(wcs.to_header(relax=True))
    hdu.header["EXPTIME"] = 10.0
    hdu.writeto(path)


def _strip(folder, n=4, unit=()):
    """A chain of frames: only direct neighbours overlap (~10 %)."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(7)
    for i in range(n):
        data = 1000.0 + 5.0 * i + rng.normal(0.0, 10.0, (HW, HW))
        _write(folder / f"f{i}.fits", i, data / 65535.0 if i in unit else data)
    return folder


def _run(tmp_path, folder, mode, out="out", *, use_gpu=False, **config):
    logs = []
    zconfig = SimpleNamespace(
        zegrid_layout="4x1", zegrid_cell_gauge_mode=mode,
        zegrid_sip_mode="keep", temporary_work_dir="", **config,
    )
    zz.run_zegrid_mode(
        str(folder), str(tmp_path / out),
        progress_callback=lambda *a, **k: logs.append(str(a[0]) if a else ""),
        zconfig=zconfig, use_gpu=use_gpu, zegrid_halo_px=8,
        zegrid_halo_px_user_selected=True, stack_norm_method="sky_mean",
        stack_reject_algo="kappa_sigma",
    )
    return logs


# -- value scale ------------------------------------------------------------

def test_value_scale_reads_physical_scale(tmp_path):
    rng = np.random.default_rng(1)
    counts = 1000.0 + rng.normal(0, 10, (HW, HW))
    _write(tmp_path / "u16.fits", 0, counts, uint16=True)
    _write(tmp_path / "f_counts.fits", 0, counts)
    _write(tmp_path / "f_unit.fits", 0, counts / 65535.0)
    _write(tmp_path / "blank.fits", 0, np.full((HW, HW), np.nan))
    cube = np.stack([counts / 65535.0] * 3).astype(np.float32)
    fits.PrimaryHDU(cube).writeto(tmp_path / "rgb_unit.fits")
    # A few interpolation overshoots or hot values do not change the class.
    hot = counts / 65535.0
    hot[128, :3] = 50.0
    _write(tmp_path / "hot_unit.fits", 0, hot)
    expected = {
        "u16": "counts", "f_counts": "counts", "f_unit": "unit",
        "blank": "unknown", "rgb_unit": "unit", "hot_unit": "unit",
    }
    for name, scale in expected.items():
        assert zinchk.value_scale(tmp_path / f"{name}.fits") == scale, name
    assert zinchk.value_scale(tmp_path / "missing.fits") == "unknown"


def test_faint_counts_are_not_mistaken_for_unit_images(tmp_path):
    """Low values alone never refuse a run: the noise gap must be huge too."""
    rng = np.random.default_rng(2)
    strong = [tmp_path / f"s{i}.fits" for i in range(3)]
    for path in strong:
        _write(path, 0, 1000.0 + rng.normal(0, 10, (HW, HW)), uint16=True)
    faint = {
        "uniform": rng.uniform(0, 1.5, (HW, HW)),
        "sky_subtracted": rng.normal(0, 0.5, (HW, HW)),
        "rate": rng.normal(0.4, 0.1, (HW, HW)),
        "constant": np.full((HW, HW), 0.5),
    }
    for name, data in faint.items():
        path = tmp_path / f"{name}.fits"
        _write(path, 0, data)
        groups = zinchk.group_by_value_scale([*strong, path])
        assert groups["unit"] == [], name
        assert str(path) in groups["counts"], name
    unit = tmp_path / "unit.fits"
    _write(unit, 0, (1000.0 + rng.normal(0, 10, (HW, HW))) / 65535.0)
    mixed = [*strong, unit, tmp_path / "uniform.fits"]
    assert zinchk.group_by_value_scale(mixed)["unit"] == [str(unit)]


def test_value_scale_uses_the_decoder_image_extension(tmp_path):
    rng = np.random.default_rng(4)
    counts = 1000.0 + rng.normal(0, 10, (HW, HW))
    paths = []
    for name, data in (("counts", counts), ("unit", counts / 65535.0)):
        paths.append(tmp_path / f"{name}.fits")
        fits.HDUList([
            fits.PrimaryHDU(),
            fits.ImageHDU(data.astype(np.float32), name="SCI"),
        ]).writeto(paths[-1])
    groups = zinchk.group_by_value_scale(paths, zz._section_image_hdu)
    assert groups["counts"] == [str(paths[0])]
    assert groups["unit"] == [str(paths[1])]


def test_run_with_one_faint_counts_image_is_not_refused(tmp_path):
    folder = _strip(tmp_path / "in")
    faint = np.random.default_rng(5).uniform(0, 1.5, (HW, HW))
    (folder / "f3.fits").unlink()
    _write(folder / "f3.fits", 3, faint)
    _run(tmp_path, folder, "auto")
    manifest = json.loads((tmp_path / "out" / "zegrid_manifest.json").read_text())
    assert len(manifest["complete_cells"]) == 4


def test_mixed_scales_are_refused_before_the_gauge(tmp_path, monkeypatch):
    folder = _strip(tmp_path / "in", unit=(1, 3))
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    monkeypatch.setattr(
        zphot, "compute_global_gauge",
        lambda *a, **k: pytest.fail("the gauge must not start"),
    )
    with pytest.raises(RuntimeError, match="mixed value scales: 2 image"):
        _run(tmp_path, folder, "auto")
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    listing = (tmp_path / "out" / "zegrid_mixed_scales.txt").read_text("utf-8")
    assert sorted(
        line.split("\t")[0] for line in listing.splitlines()
    ) == ["counts", "counts", "unit", "unit"]


def test_mixed_scales_only_warn_on_resume(tmp_path):
    folder = _strip(tmp_path / "in", unit=(1,))
    descs = [SimpleNamespace(source_path=str(p)) for p in folder.iterdir()]
    lines = []
    zz._refuse_mixed_value_scales(
        descs, tmp_path, resumed=True, progress_callback=None,
        log_line=lines.append,
    )
    assert len(lines) == 1 and "Resuming the frozen run unchanged" in lines[0]
    assert not (tmp_path / "zegrid_mixed_scales.txt").exists()


# -- global gauge coverage --------------------------------------------------

def test_global_gauge_refuses_covered_cell_before_stacking(tmp_path, monkeypatch):
    folder = _strip(tmp_path / "in")
    monkeypatch.setattr(
        zz, "_prepare_stack_cell",
        lambda *a, **k: pytest.fail("no Cell may be stacked"),
    )
    with pytest.raises(RuntimeError) as err:
        _run(tmp_path, folder, "global")
    text = str(err.value)
    assert "refused before stacking" in text and "r0000c000" in text
    assert "not a GPU or memory problem" in text and "Auto" in text
    log = (tmp_path / "out" / "zegrid_run.log").read_text("utf-8")
    assert "the global gauge excludes 2 of 4 frame(s)" in log
    assert not list((tmp_path / "out").glob("mosaic_grid*.fits"))


def test_auto_stacks_every_covered_cell_of_the_same_input(tmp_path):
    folder = _strip(tmp_path / "in")
    _run(tmp_path, folder, "auto")
    out = tmp_path / "out"
    manifest = json.loads((out / "zegrid_manifest.json").read_text())
    assert len(manifest["complete_cells"]) == 4
    cov = fits.getdata(out / "mosaic_grid_coverage.fits")
    columns = (np.asarray(cov) > 0).any(axis=0)
    # The strip is covered end to end: no frame lost its own area.
    assert columns[8:-8].all()
    assert not (out / "zegrid_mixed_scales.txt").exists()


def test_cell_report_separates_empty_from_unusable_cells():
    report = zinchk.global_gauge_cell_report(
        [("empty", ()), ("ok", ("a", "b")), ("part", ("b", "c")), ("bad", ("c",))],
        [True, True, False], ["a", "b", "c"],
    )
    assert report == {
        "covered_cells": 3, "affected_cells": 2,
        "blocked_cells": [("bad", 1)],
        "excluded_frames": 1, "total_frames": 3,
    }


# -- thin edge Cells in per_cell mode ---------------------------------------

def _thin_provider(covered):
    size = 40
    rng = np.random.default_rng(3)
    frames, masks = [], []
    for count in covered:
        frames.append(rng.normal(1000, 10, (size, size, 3)).astype(np.float32))
        mask = np.zeros(size * size, bool)
        mask[:count] = True
        masks.append(mask.reshape(size, size))
    return WindowedCanonicalProvider(
        lambda i: (frames[i], masks[i]), len(covered),
        frame_ids=[f"f{i}" for i in range(len(covered))],
        expected_hw=(size, size), expected_channels=3,
    )


@pytest.mark.parametrize("covered", [(1,), (255,), (40, 200, 90)])
def test_thin_cell_keeps_its_best_frame(covered):
    config = MiniTileScienceConfig(
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean", cell_gauge_mode="per_cell",
    )
    request = zstream.build_streaming_request(config, len(covered))
    result = zphot.compute_cell_gauge(_thin_provider(covered), request)
    best = int(np.argmax(covered))
    assert result.status == zphot.CELL_GAUGE_STATUS_OK
    assert result.reference_index == best
    assert np.flatnonzero(result.gauge.weight_active).tolist() == [best]
    assert result.gauge.weights[best] == 1.0
    assert (result.gauge.coefficients[best] == (1.0, 0.0)).all()


@pytest.mark.parametrize("covered", [(1,), (255,), (40, 200, 90)])
def test_thin_cell_without_normalization_keeps_every_frame(covered):
    config = MiniTileScienceConfig(
        normalization="none", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean", cell_gauge_mode="per_cell",
    )
    request = zstream.build_streaming_request(config, len(covered))
    result = zphot.compute_cell_gauge(_thin_provider(covered), request)
    assert result.status == zphot.CELL_GAUGE_STATUS_OK
    assert result.active_frames == len(covered)
    assert np.asarray(result.gauge.weights).tolist() == [1.0] * len(covered)


def test_measurable_cell_keeps_noise_weighting():
    config = MiniTileScienceConfig(
        normalization="sky_mean", weighting="noise_variance",
        rejection="kappa_sigma", combine="mean", cell_gauge_mode="per_cell",
    )
    provider = _thin_provider((1600, 1200))
    request = zstream.build_streaming_request(config, 2)
    result = zphot.compute_cell_gauge(provider, request)
    direct = zphot.compute_fixed_normalization(provider, request)
    assert np.array_equal(result.gauge.weights, direct.weights)
    assert result.active_frames == 2 and len(set(result.gauge.weights)) == 2


# -- the terminal message names the real cause ------------------------------

def _has_gpu():
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


@pytest.mark.skipif(not _has_gpu(), reason="CUDA/CuPy GPU required")
def test_conserved_run_error_names_the_real_cause(tmp_path, monkeypatch):
    """A producer failure after one accepted Cell is not reported as a GPU fault."""
    folder = _strip(tmp_path / "in")
    real = zz._prepare_stack_cell
    seen = []

    def fail_second(task, *args, **kwargs):
        seen.append(task[0].cell_id)
        if len(seen) == 2:
            raise ValueError("synthetic producer cause")
        return real(task, *args, **kwargs)

    monkeypatch.setattr(zz, "_prepare_stack_cell", fail_second)
    with pytest.raises(zz._R55RunConservedResults) as err:
        _run(
            tmp_path, folder, "auto", use_gpu=True,
            zegrid_scheduler_mode="active",
            zegrid_durable_store_dir=str(tmp_path / "store"),
        )
    text = str(err.value)
    assert "synthetic producer cause" in text
    assert seen[1] in text
    assert "GPU refusal" not in text
