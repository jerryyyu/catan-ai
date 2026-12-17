from dataclasses import dataclass
import json

import pytest

np = pytest.importorskip('numpy')
from scripts import vpto_perf_search_read as reader  # noqa: E402


@dataclass(frozen=True)
class Context:
    root_own: tuple


def fixture():
    x = np.zeros((5, reader.native.V2_WIDTH), np.float16)
    x[:, 0] = np.arange(5)
    lines = [json.dumps(dict(game=g, decision=1, v3_context={'root_own': [g, 0, 0, 0, 0]}))
             for g in (7, 31)]
    lines.append(json.dumps(dict(game=7, decision=2)))
    return dict(x=x, game=np.array([31, 7, 7, 31, 7]), decision=np.ones(5, int), lines=lines)


def test_scatter_order_and_bound(monkeypatch):
    def fake(x, ctx, *, dtype, build_dir):
        assert dtype == 'float64' and len(x) <= 2
        result = np.zeros((len(x), reader.native.WIDTH), np.float64)
        result[:, 0] = x[:, 0]
        result[:, -1] = ctx.root_own[0]
        return result

    monkeypatch.setattr(reader.native, 'extend_v3', fake)
    a = fixture()
    got = reader.search_rows(a, context_type=Context, chunk=2)
    assert got.dtype == np.float16
    np.testing.assert_array_equal(got[:, 0], a['x'][:, 0])
    np.testing.assert_array_equal(got[:, -1], a['game'])


def test_refuse_bad_sidecar_and_shapes():
    a = fixture()
    for bad in (dict(lines=a['lines'] * 2), dict(lines=a['lines'][1:]),
                dict(decision=np.full(5, 2)), dict(game=np.ones(4, int)),
                dict(x=a['x'].astype(np.float32))):
        with pytest.raises(ValueError):
            reader.search_rows({**a, **bad}, context_type=Context)
    with pytest.raises(ValueError, match='positive'):
        reader.search_rows(a, context_type=Context, chunk=0)
