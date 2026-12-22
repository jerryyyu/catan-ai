"""History networks (scripts/history_net.py): zero start, frozen served value, and the served kernel under a shift."""
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import history_net as hn  # noqa: E402
import history_rows as hr  # noqa: E402
import joint_pv as jp  # noqa: E402

SERVED = ROOT / 'checkpoints/value-c01vm'


def histories(n=6, turns=9, seed=0):
    """Summaries of ``n`` made-up histories, the shortest without a single turn."""
    rng = np.random.default_rng(seed)
    kept = [rng.integers(0, 6, (k % (turns + 1), hr.WIDTH)).astype(np.uint8) for k in range(turns, turns + n)]
    return torch.from_numpy(hr.summarize(*hr.pad(np, kept)))


def trained(net):
    """Give the silent output layers some weight, as training would."""
    torch.manual_seed(0)
    for layer in [m for m in net.modules() if isinstance(m, torch.nn.Linear) and not m.weight.any()]:
        torch.nn.init.normal_(layer.weight, std=.05)
    return net


def test_a_reader_starts_silent_and_only_shifts_players_and_the_global_token():
    history, net = histories(), hn.make_reader(torch).eval()
    assert not net(history).any()
    out = trained(net)(history)
    assert out.shape == (6, 24, 128) and not out[:, :19].any() and (out[:, 19:].abs().sum(-1) > 0)[history.any(2).any(1)].all()
    turned = trained(net)(history.roll(1, 1))   # a player's token reads that player's numbers
    assert torch.equal(turned[:, 20:23], out[:, 19:22])


@pytest.fixture
def value_net():
    if not Path(f'{SERVED}.npz').exists():
        pytest.skip('needs the local value export')
    return hn.make_value(torch, str(SERVED))


def test_only_the_encoder_trains_and_silence_is_the_served_value(value_net):
    served = jp.make_net(torch, str(SERVED)).eval()
    history = histories()
    x = torch.rand(6, jp.V3_WIDTH + jp.EXTRA)
    assert torch.equal(value_net.eval()(x, history), served.value(served.tokens(x)))
    before = {k: v.clone() for k, v in value_net.trunk.state_dict().items()}
    opt = torch.optim.AdamW(value_net.history.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        value_net.train()(x, history).pow(2).mean().backward()
        opt.step()
    assert all(torch.equal(before[k], v) for k, v in value_net.trunk.state_dict().items())
    assert not torch.equal(value_net.eval()(x, history), served.value(served.tokens(x)))


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_the_served_kernel_under_a_shift_equals_the_trained_net(value_net, dtype):
    from tiles_value_v3 import TilesValueNetV3
    trained(value_net.history)
    history = histories()
    served = TilesValueNetV3(str(SERVED), dtype=dtype)
    with np.load(f'{SERVED}.npz') as z:
        ends = z['parity_x'][np.abs(z['parity_x'] - z['mean'])[:, z['sd'] < 1e-3].max(1) < 1e-6][:6].astype(np.float32)
    with torch.inference_mode():
        x = torch.from_numpy(np.concatenate([ends, np.zeros((len(ends), jp.EXTRA), np.float32)], 1))
        value_net.eval()
        for i in range(6):   # one decision, several afterstates, one shift
            shift = value_net.history(history[i:i + 1])
            want = value_net(x, history[i:i + 1].expand(len(x), -1, -1)).numpy()
            assert np.allclose(hn.shift_served(served, shift[0].numpy()).logits(ends), want, atol=2e-5)
    assert np.allclose(served.logits(ends), TilesValueNetV3(str(SERVED), dtype=dtype).logits(ends), atol=0)


def test_policy_history_leaves_the_value_alone_and_reaches_the_moves(value_net):
    net = hn.make_policy(torch, str(SERVED)).eval()
    history = histories()
    x = torch.rand(6, jp.V3_WIDTH + jp.EXTRA)
    with torch.inference_mode():
        plain = net.base(x)
        assert all(torch.equal(a, b) for a, b in zip(net(x, history), plain))
        trained(net.history)
        logits, value = net(x, history)
    assert torch.equal(value, plain[1]) and not torch.equal(logits, plain[0])


def test_every_action_has_its_move_type():
    import history_test as ht
    names = [ht.MOVES[k][1] for k in ht.move_type(np, np.arange(jp.N_ACTIONS))]
    want = {'monopoly': 5, 'year of plenty': 15, 'bank trade': 20, 'discard': 5, 'trade reply': 2, 'offer': len(jp.OFFERS),
            'steal': 3, 'robber': 19, 'settlement': 54, 'city': 54, 'road': 72}
    assert all(names.count(k) == n for k, n in want.items()) and len(names) == sum(want.values()) + 5
    for action, name in (({'type': 'accept_trade'}, 'trade reply'), ({'type': 'reject_trade'}, 'trade reply'),
                         ({'type': 'move_robber', 'tile': 18}, 'robber'), ({'type': 'build_city', 'vertex': 0}, 'city'),
                         ({'type': 'play_development', 'card': 'knight'}, 'knight')):
        assert names[jp.action_index(action, 0)] == name
