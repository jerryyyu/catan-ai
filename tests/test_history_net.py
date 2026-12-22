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
    rng = np.random.default_rng(seed)
    kept = [rng.integers(0, 6, (k % (turns + 1), hr.WIDTH)).astype(np.uint8) for k in range(turns, turns + n)]
    return kept, tuple(map(torch.from_numpy, hr.pad(np, kept)))


def trained(net):
    """Give the silent output layers some weight, as training would."""
    torch.manual_seed(0)
    for layer in [m for m in net.modules() if isinstance(m, torch.nn.Linear) and not m.weight.any()]:
        torch.nn.init.normal_(layer.weight, std=.05)
    return net


def read(kind, batch):
    """A reader's input tensors for (rows, mask) tensors."""
    return tuple(v if torch.is_tensor(v) else torch.from_numpy(v) for v in hn.inputs(kind, tuple(
        t.numpy() for t in batch)))


@pytest.mark.parametrize('kind', hn.KINDS)
def test_a_reader_starts_silent_and_ignores_padding(kind):
    kept, (rows, mask) = histories()
    net = hn.make_reader(torch, kind).eval()
    assert not net(*read(kind, (rows, mask))).any()
    trained(net)
    out = net(*read(kind, (rows, mask)))
    assert out.shape == (6, 24, 128) and not out[:, :19].any() and out[:, 19:].abs().sum() > 0
    if kind == 'turns':
        assert not out[[len(k) == 0 for k in kept]].any()   # no history, no offset
    wide = torch.cat([torch.zeros(len(rows), 4, hr.WIDTH, dtype=torch.uint8), rows], 1)
    more = torch.cat([torch.zeros(len(rows), 4, dtype=torch.bool), mask], 1)
    assert torch.allclose(net(*read(kind, (wide, more))), out, atol=1e-5)
    for i, k in enumerate(kept):   # one decision alone, as a seat computes it
        if len(k):
            alone = (torch.from_numpy(k)[None], torch.ones(1, len(k), dtype=torch.bool))
            assert torch.allclose(net(*read(kind, alone))[0], out[i], atol=1e-5)


@pytest.mark.parametrize('kind', hn.KINDS)
def test_order_of_turns_matters(kind):
    _, (rows, mask) = histories(1, 9)
    net = trained(hn.make_reader(torch, kind)).eval()
    assert not torch.allclose(net(*read(kind, (rows, mask))), net(*read(kind, (rows.flip(1), mask))), atol=1e-4)


@pytest.fixture(params=hn.KINDS)
def value_net(request):
    if not Path(f'{SERVED}.npz').exists():
        pytest.skip('needs the local value export')
    net = hn.make_value(torch, str(SERVED), request.param)
    net.kind = request.param
    return net


def test_only_the_encoder_trains_and_silence_is_the_served_value(value_net):
    served = jp.make_net(torch, str(SERVED)).eval()
    history = read(value_net.kind, histories()[1])
    x = torch.rand(6, jp.V3_WIDTH + jp.EXTRA)
    assert torch.equal(value_net.eval()(x, *history), served.value(served.tokens(x)))
    before = {k: v.clone() for k, v in value_net.trunk.state_dict().items()}
    opt = torch.optim.AdamW(value_net.history.parameters(), lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        value_net.train()(x, *history).pow(2).mean().backward()
        opt.step()
    assert all(torch.equal(before[k], v) for k, v in value_net.trunk.state_dict().items())
    assert not torch.equal(value_net.eval()(x, *history), served.value(served.tokens(x)))


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_the_served_kernel_under_a_shift_equals_the_trained_net(value_net, dtype):
    from tiles_value_v3 import TilesValueNetV3
    trained(value_net.history)
    history = read(value_net.kind, histories()[1])
    served = TilesValueNetV3(str(SERVED), dtype=dtype)
    with np.load(f'{SERVED}.npz') as z:
        ends = z['parity_x'][np.abs(z['parity_x'] - z['mean'])[:, z['sd'] < 1e-3].max(1) < 1e-6][:6].astype(np.float32)
    with torch.inference_mode():
        x = torch.from_numpy(np.concatenate([ends, np.zeros((len(ends), jp.EXTRA), np.float32)], 1))
        value_net.eval()
        for i in range(6):   # one decision, several afterstates, one shift
            one = [t[i:i + 1] for t in history]
            shift = value_net.history(*one)
            want = value_net(x, *(t.expand(len(x), *t.shape[1:]) for t in one)).numpy()
            assert np.allclose(hn.shift_served(served, shift[0].numpy()).logits(ends), want, atol=2e-5)
    assert np.allclose(served.logits(ends), TilesValueNetV3(str(SERVED), dtype=dtype).logits(ends), atol=0)


def test_policy_history_leaves_the_value_alone_and_reaches_the_moves(value_net):
    net = hn.make_policy(torch, str(SERVED), value_net.kind).eval()
    history = read(value_net.kind, histories()[1])
    x = torch.rand(6, jp.V3_WIDTH + jp.EXTRA)
    with torch.inference_mode():
        plain = net.base(x)
        assert all(torch.equal(a, b) for a, b in zip(net(x, *history), plain))
        trained(net.history)
        logits, value = net(x, *history)
    assert torch.equal(value, plain[1]) and not torch.equal(logits, plain[0])
