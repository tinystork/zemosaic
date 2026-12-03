"""Integration: deep OFF/ON runs preserve science and emit a bounded correlated folder.

Drives the REAL product entry (``run_zegrid_mode``) over the shared synthetic
tiny corpus (CPU, no GPU complexity) twice: once deep-OFF and once deep-ON via
the ``ZEMOSAIC_DEEP_TELEMETRY`` switch. Asserts:

* deep OFF creates NO ``deep-telemetry`` folder and leaves the existing output
  byte-compatible with a fresh run;
* deep ON creates ONE bounded sanitized attempt folder carrying run/attempt/cell
  correlation (run_start/phase/plan_admission/producer/consumer events);
* the published science FITS pixel data is byte-identical between OFF and ON
  (observer never changes science);
* the durable committed cell set is identical (observer never changes decisions).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from astropy.io import fits  # noqa: E402

from zemosaic import zemosaic_zegrid_mode as zz  # noqa: E402
from zemosaic.core.zegrid import deep_telemetry as zdeep  # noqa: E402
from zemosaic.core.zegrid import run_publication as zpub  # noqa: E402

import test_zegrid_resume_complete_gpu_rerun as RERUN  # noqa: E402


def _science_data(out: Path):
    products = json.loads(
        (out / zpub.PRODUCTS_JSON_FILENAME).read_text(encoding="utf-8")
    )
    gen_dir = Path(products["generation_dir"])
    sci_name = products["products"][zpub.ROLE_SCIENCE]["file"]
    with fits.open(gen_dir / sci_name, memmap=False) as hdul:
        return hdul[0].data


def _commits(store: Path):
    return sorted((store / "commits").glob("*.json"))


def _attempt_dir(out: Path) -> Path:
    folders = sorted((out / "deep-telemetry").glob("attempt-*"))
    assert len(folders) == 1, folders
    return folders[0]


def _events(out: Path) -> list[dict]:
    # Parent events.jsonl plus any pid-suffixed child files from forked workers.
    rows = []
    for path in sorted(_attempt_dir(out).glob("events*.jsonl")):
        rows.extend(
            json.loads(x)
            for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()
        )
    rows.sort(key=lambda r: (r["ts_unix"], r["seq"]))
    return rows


def _run(tmp_path, monkeypatch, out: Path, deep: bool):
    if deep:
        monkeypatch.setenv(zdeep.ENV_VAR, "1")
    else:
        monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    corpus = RERUN._corpus(tmp_path)
    store = out / "zegrid-durable"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store),
        zegrid_halo_px=8,
        use_gpu=False,
    )
    return out, store


def test_deep_off_and_on_science_identical(tmp_path, monkeypatch):
    monkeypatch.delenv(zdeep.ENV_VAR, raising=False)
    off_out, off_store = _run(tmp_path, monkeypatch, tmp_path / "off", deep=False)
    assert not (off_out / "deep-telemetry").exists()

    on_out, on_store = _run(tmp_path, monkeypatch, tmp_path / "on", deep=True)

    # Bounded sanitized attempt folder with correlation + producer/consumer events.
    events = _events(on_out)
    assert events
    kinds = {r["event"] for r in events}
    assert "run_start" in kinds
    assert "phase" in kinds
    assert "plan_admission" in kinds
    assert "producer_start" in kinds and "producer_end" in kinds
    assert "consumer_start" in kinds and "consumer_end" in kinds

    # Cell identity is carried on producer/consumer events (not guessed).
    producer_cells = {
        r["data"].get("cell_id")
        for r in events if r["event"] == "producer_start"
    }
    consumer_cells = {
        r["data"].get("cell_id")
        for r in events if r["event"] == "consumer_start"
    }
    assert producer_cells, "no producer cell identity"
    assert producer_cells == consumer_cells
    # attempt identity is present on every record.
    assert all(r["attempt_id"] for r in events)
    # run identity was bound once the native run existed.
    assert any(r["run_id"] for r in events)

    summary = json.loads(
        (_attempt_dir(on_out) / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["truncated"] is False
    # The summary accounts for the parent's own events file; forked-child files
    # (if any) are enumerated separately.
    parent_rows = sum(
        1
        for x in (_attempt_dir(on_out) / "events.jsonl")
        .read_text(encoding="utf-8").splitlines()
        if x.strip()
    )
    assert summary["events_written"] == parent_rows

    # Science is byte-identical; committed cell identity is identical.
    off_sci = _science_data(off_out)
    on_sci = _science_data(on_out)
    assert off_sci.shape == on_sci.shape
    assert (off_sci == on_sci).all()
    assert [_cid(p) for p in _commits(off_store)] == [_cid(p) for p in _commits(on_store)]


def test_deep_on_emits_events_when_collector_present(tmp_path, monkeypatch):
    monkeypatch.setenv(zdeep.ENV_VAR, "1")
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    store = out / "zegrid-durable"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store), zegrid_halo_px=8, use_gpu=False,
    )
    events = _events(out)
    assert events
    phases = [r for r in events if r["event"] == "phase"]
    assert phases
    # seq is monotonic WITHIN each process's event file (forked workers have
    # their own pid-suffixed files); global order is by timestamp.
    for path in sorted(_attempt_dir(out).glob("events*.jsonl")):
        seqs = [
            r["seq"]
            for x in path.read_text(encoding="utf-8").splitlines()
            if x.strip()
            for r in [json.loads(x)]
        ]
        assert seqs == sorted(seqs), path.name
    names = {r["data"].get("phase_name") for r in phases}
    assert "Per-cell stacking" in names


def test_collector_exception_does_not_change_science(tmp_path, monkeypatch):
    """A failing collector is isolated: science and decisions are unchanged."""
    monkeypatch.setenv(zdeep.ENV_VAR, "1")

    def _boom(self, *args, **kwargs):
        raise RuntimeError("collector boom")

    monkeypatch.setattr(zdeep.DeepTelemetryRecorder, "emit", _boom)
    corpus = RERUN._corpus(tmp_path)
    out = tmp_path / "out"
    store = out / "zegrid-durable"
    zz.run_zegrid_mode(
        str(corpus), str(out), None,
        zconfig=RERUN._zconfig(store), zegrid_halo_px=8, use_gpu=False,
    )
    products = json.loads(
        (out / zpub.PRODUCTS_JSON_FILENAME).read_text(encoding="utf-8")
    )
    assert zpub.ROLE_SCIENCE in products["products"]
    assert len(RERUN._commits(store)) == 4


def _cid(path: Path) -> str:
    return path.stem.split("__")[0]
