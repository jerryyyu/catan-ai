import pytest

np = pytest.importorskip('numpy')
from scripts import vpto_perf_gs_batch as probe  # noqa: E402


@pytest.mark.parametrize('mode', ['batch', 'pack', 'fuse', 'paired'])
def test_isolated_build(tmp_path, mode):
    original = probe.gs.CPP_SOURCE
    mod = probe.isolated_module(tmp_path, pack=mode == 'pack', fuse=mode == 'fuse', paired=mode == 'paired')
    digest = {'batch': probe.VARIANT, 'pack': probe.PACKED, 'fuse': probe.FUSED, 'paired': probe.PAIRED}[mode]
    assert probe.sha256(mod.CPP_SOURCE.read_bytes()).hexdigest() == digest
    assert mod.CPP_SOURCE.parent == tmp_path
    assert mod.AccelPolicy is not probe.gs.AccelPolicy
    assert probe.gs.CPP_SOURCE == original


def test_mask_and_recurrence():
    class Fake:
        def forward_batch(self, obs, hidden, mask):
            assert np.array_equal(obs, mask)
            return obs, hidden

    x = np.arange(5, dtype=np.float32)[:, None]
    h = np.zeros_like(x)
    rows = x, h, x.astype('uint8'), x.copy(), h.copy()
    probe.measure(Fake(), rows, 4)
    rows[-1][-1] = -0.0
    with pytest.raises(ValueError, match='hidden'):
        probe.measure(Fake(), rows, 4)
    with pytest.raises(ValueError, match='masked'):
        probe.measure(Fake(), (x, h, None, x, h), 4)
