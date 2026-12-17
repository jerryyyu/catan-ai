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


def test_feature_batches_match_sorted_gather(monkeypatch):
    batches = []

    class Trunk:
        encoder = 'v3'
        d = 1

        def features(self, x):
            batches.append(len(x))
            return x[:, :1]

    def fake(x, ctx, **kwargs):
        assert len(x) <= 1024
        return np.broadcast_to(x[:, :1], (len(x), reader.native.WIDTH))

    monkeypatch.setattr(reader.native, 'extend_v3', fake)
    a = fixture()
    n = 8200
    a.update(x=np.broadcast_to(a['x'][1], (n, reader.native.V2_WIDTH)),
             game=np.full(n, 7), decision=np.ones(n, int))
    ix = np.r_[np.arange(n - 1, 2, -1), 99, 11]
    out = reader.search_features(a, ix, Trunk(), context_type=Context)
    assert batches == [8192, 5]
    assert out.dtype == np.float16 and out.shape == (n, 1)
    assert not out[:3].any() and (out[3:] == 1).all()
    for bad in ([-1], [n], [0.5], [[0]]):
        with pytest.raises(ValueError):
            reader.search_features(a, bad, Trunk(), context_type=Context)
    a['decision'][0] = 2  # A missing context must fail even on an unused row.
    with pytest.raises(ValueError, match='missing'):
        reader.search_features(a, ix, Trunk(), context_type=Context)


def test_reuse_expanded_inputs_preserves_context_and_signed_zero(monkeypatch):
    seen = []

    class Trunk:
        encoder = 'v3'
        d = 2

        def features(self, x):
            seen.append(x[:, [0, -1]].copy())
            return seen[-1]

    def expand(x, ctx, **kwargs):
        out = np.zeros((len(x), reader.native.WIDTH))
        out[:, 0] = x[:, 0]
        out[:, -1] = ctx.root_own[0]
        return out

    monkeypatch.setattr(reader.native, 'extend_v3', expand)
    a = fixture()
    a['x'].fill(0)
    a['x'][2, 0] = -0.
    args = a, [3, 2, 0, 1, 3], Trunk()
    baseline = reader.search_features(*args, context_type=Context)
    actual = reader.search_features(*args, context_type=Context, reuse_identical=True)
    assert actual.tobytes() == baseline.tobytes()
    assert seen[1].tobytes() == seen[0][:3].tobytes()
    assert np.signbit(actual[2, 0]) and not actual[4].any()
