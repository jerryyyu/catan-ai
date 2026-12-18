import shutil
import sys

import pytest

np = pytest.importorskip('numpy')
from scripts.vpto_perf_prod_combined import combined_value  # noqa: E402
from test_tiles_accel_v3 import _v3_net, t3  # noqa: E402


@pytest.fixture
def fixture(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    w, mean, sd, rows = _v3_net()
    return t3.TilesValueNetV3.from_arrays(w, mean, sd), rows


def test_wrong_shape_before_native_call(fixture):
    net, _ = fixture
    net.wt['encoder.layers.3.linear1.weight'] = np.zeros((128, 255))
    with pytest.raises(ValueError, match='weights'):
        combined_value(net)


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_exact_private_encoder(fixture, monkeypatch):
    net, rows = fixture
    checked, timed = combined_value(net), combined_value(net, verify=False)
    rows.flags.writeable = False
    for x in [rows[:1], rows[[0, 0]], rows[::-3], rows]:
        want = net.logits(x).tobytes()
        assert checked.logits(x).tobytes() == timed.logits(x).tobytes() == want
    assert '_numpy_forward_standardized' not in vars(net)
    with pytest.raises(ValueError, match='serving rows'):
        timed._numpy_forward_standardized(rows[:0])
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.zeros(len(x)))
    with pytest.raises(ArithmeticError, match='score bytes'):
        checked.logits(rows[:3])


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_selected_recipient_scores(fixture, monkeypatch):
    net, rows = fixture
    checked, timed = combined_value(net), combined_value(net, verify=False)
    rows.flags.writeable = False
    for x in (rows[:17], rows[::-2], rows[[3, 2, 3, 2]]):
        ref = net.logits(x)
        for ids in ([0], [0, len(x) - 1], [0, 1, 3], range(len(x))):
            for m in (checked, timed):
                got = m.selected_logits(x, ids)
                assert got.shape == (len(ids),) and got.tobytes() == ref[list(ids)].tobytes()
    assert 'selected_logits' not in vars(net)
    for ids in ([], [-1], [1], [0, 0], [0, 3, 2], [0, 64], [False], [0, 1.0]):
        with pytest.raises(ValueError, match='indices'):
            timed.selected_logits(rows, ids)
    monkeypatch.setattr(net, '_numpy_forward_standardized', lambda x: np.zeros(len(x)))
    with pytest.raises(ArithmeticError, match='score bytes'):
        checked.selected_logits(rows, [0, 3])


@pytest.mark.skipif(sys.platform != 'darwin' or not shutil.which('cc'), reason='Apple Accelerate required')
def test_combined_prebuild(fixture, tmp_path, monkeypatch):
    from scripts import vpto_perf_prod_combined as probe

    net, rows = fixture
    artifact = tmp_path / 'local.dylib'
    tag = probe.prebuild(artifact)
    second = tmp_path / 'rebuilt.dylib'
    assert probe.prebuild(second) == tag
    assert second.read_bytes() == artifact.read_bytes()
    with pytest.raises(FileExistsError):
        probe.prebuild(artifact)

    def unavailable(*args):
        pytest.fail('unexpected compiler or second norm library')

    monkeypatch.setattr(probe.norm, '_kernel', unavailable)
    probe._kernel.cache_clear()
    compiled = combined_value(net)
    monkeypatch.setattr(probe, '_compile', unavailable)
    pin = (artifact, tag)
    built = combined_value(net, prebuilt=pin)
    for name, module in [('_SOURCE', probe.norm), ('_CORE', probe)]:
        with monkeypatch.context() as patch:
            patch.setattr(module, name, getattr(module, name) + ' ')
            with pytest.raises(ValueError, match='unqualified'):
                combined_value(net, prebuilt=pin)
    artifact.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='unqualified'):
        combined_value(net, prebuilt=pin)
    artifact.unlink()
    with pytest.raises(FileNotFoundError):
        combined_value(net, prebuilt=pin)
    assert built.logits(rows[:1]).tobytes() == compiled.logits(rows[:1]).tobytes()
    assert built.selected_logits(rows, [0, 2]).tobytes() == net.logits(rows)[[0, 2]].tobytes()
