"""Stored end-turn columns must reconstruct in input order with no cross-row context."""
import numpy as np
import pytest

from scripts import vpto_perf_v3_columns as cols
from test_v3_accel import _ref_extend_v3
from tools.openhex.v3_accel import V3Context


def test_context_and_scatter(monkeypatch, tmp_path):
    rng = np.random.default_rng(12)
    x = rng.random((18, 1324)).astype(np.float16)[::2]
    variants = np.zeros((3, 19), dtype=np.uint8)
    variants[1, [2, 3, 7, 11, 14, 17, 18]] = [1, 2, 1, 2, 1, 1, 2]
    variants[2, 18] = 1
    ctx = variants[[2, 1, 0, 0, 1, 2, 0, 1, 1]]
    before = x.copy(), ctx.copy()
    expected = []
    for row, c in zip(x, ctx, strict=True):
        ref = V3Context(played=c[:12].reshape(4, 3).tolist(), phase='actions', rolled=True,
                        played_development=bool(c[17]), free_roads=int(c[18]),
                        offer=None, pending_vertex=None, bought=c[12:17].tolist())
        expected.append(_ref_extend_v3([row], ref)[0])
    sizes = []
    extend = cols.native.extend_v3

    def checked(rows, context, **kwargs):
        sizes.append(len(rows))
        assert kwargs['dtype'] == 'float64'
        return extend(rows, context, **kwargs)

    monkeypatch.setattr(cols.native, 'extend_v3', checked)
    actual = cols.extend_columns(x, ctx, chunk=2, build_dir=tmp_path)
    assert actual.dtype == np.float16 and actual.shape == (9, 1797)
    assert actual.tobytes() == np.asarray(expected, np.float16).tobytes()
    assert sorted(sizes) == [1, 2, 2, 2, 2]
    assert np.array_equal(before[0], x) and np.array_equal(before[1], ctx)


def test_schema():
    x = np.zeros((1, 1324), np.float16)
    ctx = np.zeros((1, 19), np.uint8)
    assert cols.extend_columns(x[:0], ctx[:0]).shape == (0, 1797)
    for a, b in [(x[:, :-1], ctx), (x.astype(float), ctx), (x, ctx[:0]), (x, ctx.astype(float))]:
        with pytest.raises(ValueError):
            cols.extend_columns(a, b)
    with pytest.raises(ValueError):
        cols.extend_columns(x, ctx, chunk=0)
    ctx[0, 17] = 2
    with pytest.raises(ValueError):
        cols.extend_columns(x, ctx)
