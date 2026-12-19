"""PERF-INTEGRITY: exact raw rows, no copies or retained mappings."""
import gc
import weakref

import numpy as np
import pytest

from zemosaic.core.zegrid import _spool_integrity as spool


@pytest.mark.parametrize("channels", [1, 3])
def test_readonly_maps_feed_plain_shared_rows_and_release_on_error(tmp_path, monkeypatch, channels):
    rect = (0, 3, 0, 3)
    table = spool.ReceiptTable(n_frames=2, channels=channels, interior=rect,
                               expanded=rect, block_hw=(3, 3), budget_bytes=70000)
    paths = [tmp_path / "i.npy", tmp_path / "w.npy"]
    for path, shape in zip(paths, [(2, 6, 5, channels), (2, 6, 5)]):
        a = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        a.view(np.uint32)[0, 0, 1] = 0x7FC00123
        np.save(path, a)
    images, weights = (np.load(p, mmap_mode="r") for p in paths)
    refs = [weakref.ref(images), weakref.ref(weights)]
    iv, wv = images[:, ::2, 1:4], weights[:, ::2, 1:4]
    for n in range(2):
        table.record(n, iv[n].copy(), wv[n].copy())
    table.seal()
    real = spool.hashlib.sha256
    seen = []

    class Spy:
        def __init__(self):
            self.hash = real()

        def update(self, buf):
            if isinstance(buf, memoryview):
                row = buf.obj
                source = images if row.ndim == 2 else weights
                seen.append((type(row), buf.readonly, np.shares_memory(row, source), buf.nbytes))
            self.hash.update(buf)

        def digest(self):
            return self.hash.digest()

    with monkeypatch.context() as m:
        m.setattr(spool.hashlib, "sha256", Spy)
        table.verify(rect, iv, wv)
    assert seen == ([(np.ndarray, True, True, 12 * channels)] * 3
                    + [(np.ndarray, True, True, 12)] * 3) * 2
    # Same bytes but rows reversed: holding the failure must not pin the maps.
    with pytest.raises(spool.ReceiptError, match="divergence") as held:
        table.verify(rect, iv, wv[:, ::-1])
    del images, weights, iv, wv
    gc.collect()
    assert held.value is not None and all(ref() is None for ref in refs)


def test_subclass_iterator_does_not_choose_which_rows_are_verified():
    class Custom(np.ndarray):
        def __iter__(self):
            raise AssertionError("must use indexed rows")

    rect = (0, 2, 0, 3)
    table = spool.ReceiptTable(n_frames=1, channels=1, interior=rect,
                               expanded=rect, block_hw=(2, 3), budget_bytes=70000)
    images = np.zeros((1, 2, 3, 1), np.float32).view(Custom)
    weights = np.ones((1, 2, 3), np.float32).view(Custom)
    table.record(0, images[0], weights[0])
    table.seal()
    table.verify(rect, images, weights)
    weights[0, -1, -1] = 0
    with pytest.raises(spool.ReceiptError, match="divergence"):
        table.verify(rect, images, weights)
