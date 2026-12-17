import shutil

import pytest

np = pytest.importorskip('numpy')
from scripts import vpto_perf_prod_softmax as probe  # noqa: E402
from test_tiles_accel_v3 import _v3_net, t3  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which('cc'), reason='offline probe requires a C compiler')


@pytest.mark.parametrize('width', [8, 24])
def test_attention(width):
    scores = np.random.default_rng(24).normal(size=(17, 4, width, 24))
    scores[0] = -0.
    scores[1] *= 1000
    probe._softmax(scores, np.sqrt(32))
    assert np.allclose(scores.sum(-1), 1)


def test_layout():
    a = np.ones((2, 24))
    a.flags.writeable = False
    for bad in (a, a.astype('f'), a[:, :-1], a.copy()[:, ::-1], np.empty(49)[1:].reshape(2, 24).T):
        with pytest.raises(ValueError):
            probe._softmax(bad, np.sqrt(32), verify=False)


def test_logits(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, rows = _v3_net()
    net = t3.TilesValueNetV3.from_arrays(w, mean, sd)
    baseline = probe.normalized_value(net, verify=False)
    timed = probe.softmax_value(net, verify=False)
    checked = probe.softmax_value(net)
    for n in [1, 5, 9, 17, 24, 25]:
        x = np.resize(rows, (n, len(mean)))
        got = timed.logits(x)
        # Hold BLAS shapes fixed to isolate the softmax replacement.
        assert got.tobytes() == baseline.logits(x).tobytes()
        ref = net.logits(x)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        # Compact dense projections can round differently on other BLAS builds.
        if got.tobytes() == ref.tobytes():
            assert checked.logits(x).tobytes() == ref.tobytes()
        else:
            with pytest.raises(ArithmeticError, match='softmax logits'):
                checked.logits(x)
    assert '_numpy_forward_standardized' not in vars(net)


def test_checked_rejects_logit_drift(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, rows = _v3_net()
    net = t3.TilesValueNetV3.from_arrays(w, mean, sd)
    checked = probe.softmax_value(net)
    original = net._numpy_forward_standardized
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: original(x) + 1.)
    with pytest.raises(ArithmeticError, match='softmax logits'):
        checked.logits(rows[:1])
