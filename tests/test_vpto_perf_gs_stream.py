"""Offline two-table routing and byte parity."""
from hashlib import sha256
from types import SimpleNamespace

import pytest

np = pytest.importorskip('numpy')
from scripts import vpto_perf_gs_stream as stream  # noqa: E402


def test_routing_and_unequal_lengths():
    pytest.importorskip('greenlet')
    saved = []

    def play(seed, call):
        hidden = np.array([[seed]], dtype=np.float32)
        for _ in range(seed):
            logits, hidden = call(np.array([seed]), hidden, np.ones(1))
            assert logits[0] == seed and hidden.shape == (1, 1)
            logits[:] = -99
        return hidden.item()

    def forward(x, h, m):
        saved.append(x)
        return x, h + x

    for order in ((1, 3), (3, 1)):
        games, widths = stream.schedule(order, play, forward)
        assert games == {1: 2, 3: 12} and widths == {2: 1, 1: 2}
    assert all((x > 0).all() for x in saved)
    with pytest.raises(ValueError, match='unique'):
        stream.schedule((1, 1), play, forward)
    with pytest.raises(ValueError, match='shape'):
        stream.schedule((1, 3), play, lambda x, h, m: (x[:1], h))


@pytest.mark.parametrize('fault', ['swapped', 'hidden'])
def test_no_visible_action_change_still_refuses(monkeypatch, fault):
    pytest.importorskip('greenlet')
    seeds = (1, 2)
    expected = {}

    def play(seed, local):
        y, _ = local.policy.logits(np.array([seed]), np.zeros((1, 1)), np.ones(1))
        return y.argmax()

    def forward(x, h, m):
        if fault == 'swapped':
            x = x[::-1]
        else:
            h[0] = -0.0
        return x, h

    for seed in seeds:
        digest = sha256()
        for tensor in (np.array([seed]), np.zeros((1, 1)), np.ones(1), np.array([seed]), np.zeros((1, 1))):
            digest.update(tensor.tobytes())
        expected[seed] = digest.hexdigest()
    monkeypatch.setattr(stream, '_play', play)
    monkeypatch.setattr(stream, 'TENSORS', expected)
    rt = SimpleNamespace(identity={}, policy=SimpleNamespace(initial=None, logits=lambda x, h, m: (x, h)))
    alt = SimpleNamespace(build_receipt=dict(source_sha256='a', binary_sha256='b'), forward_batch=forward)
    assert stream.run(rt, None, seeds, audit=True)[0] == {1: 0, 2: 0}
    with pytest.raises(ValueError, match='tensor parity'):
        stream.run(rt, alt, seeds, audit=True)


def test_context_cleared_on_failure(monkeypatch):
    def fail(*args, **kwargs):
        assert stream.RUNTIME.get() == 'temporary'
        raise RuntimeError('game failed')

    monkeypatch.setattr(stream.arena, 'play_game', fail)
    with pytest.raises(RuntimeError, match='game failed'):
        stream._play(1, 'temporary')
    with pytest.raises(LookupError):
        stream.RUNTIME.get()
