from dataclasses import replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import topology  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_model import JointModel  # noqa: E402
from scripts.joint_search_twin import targets, losses  # noqa: E402
from scripts.joint_search_twin_heads import Twins, batch, update  # noqa: E402


def example():
    game = Game.new(list('abcd'), 172)
    view = replace(Observation.from_game(game, game.current), phase='actions')
    moves = [dict(type='end_turn'), dict(type='buy_development'),
             dict(type='offer_trade', give={'brick': 1}, receive={'ore': 1})]
    rows = [(i, joint_inputs(view, candidates=moves[:n]),
             targets(n, 0, [1, 0], [.1, .2], 1, temperature=.2)) for i, n in enumerate([2, 3])]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(172)
        return JointModel(topology(game.board), width=16).eval(), rows


def test_shared_forward_paired_loss_and_isolation():
    model, rows = example()
    calls = []
    h = model.policy.register_forward_hook(lambda *args: calls.append(1))
    data = batch(model, rows)
    h.remove()
    assert calls == [1] and not data.features.requires_grad
    twins = Twins(model)
    torch.testing.assert_close(twins(data), data.baseline.expand(2, -1, -1))
    expected = torch.stack([losses(data.baseline[i, :t.menu_size], t)
                            for i, (_, _, t) in enumerate(rows)]).mean(0)
    torch.testing.assert_close(twins.objective(data), expected)
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(twins.parameters(), lr=.1)
    loss, norms = update(twins, opt, data, clip=100.)
    assert torch.isfinite(loss).all() and (norms > 0).all()
    assert all(torch.equal(a, b) and b.grad is None for a, b in zip(before, model.parameters(), strict=True))
    scores = twins(data)
    assert torch.equal(scores[:, 1, 2], data.baseline[1, 2].expand(2))
    assert not torch.equal(scores[0], scores[1])
    nll, correct = twins.metrics(data)
    assert nll.shape == correct.shape == (3, 2)
    assert torch.isfinite(nll).all()


def test_training_never_accepts_proposals_or_padding_as_search_moves():
    model, rows = example()
    for i in range(2):
        _, x, target = rows[i]
        with pytest.raises(ValueError):
            batch(model, [(i, x, replace(target, support=(0, 2)))])


def test_soft_target_cannot_rescale_clipped_hard_update():
    model, rows = example()
    data = batch(model, rows)
    altered = data.labels.clone()
    altered[1, :, :2] = altered[1, :, :2].flip(-1)
    a, b = Twins(model), Twins(model)
    for twins, sample in ((a, data), (b, replace(data, labels=altered))):
        _, norms = update(twins, torch.optim.SGD(twins.parameters(), lr=.1), sample, clip=.01)
        assert norms[0] > .01
    assert torch.equal(a(data)[0], b(data)[0])
    assert not torch.equal(a(data)[1], b(data)[1])


def test_one_pass_fit_with_synthetic_sparse_blocks(monkeypatch):
    from scripts import joint_search_twin_fit as s
    model, rows = example()
    seen = []

    def synthetic(load, seed):
        seen.append(seed)
        return rows if seed in (0, 18432) else []

    monkeypatch.setattr(s, 'examples', synthetic)
    twins, report = s.fit(model, range(18432), range(18432, 20480), None)
    assert sorted(seen[:18432]) == list(range(18432))
    assert seen[18432:] == list(range(18432, 20480))
    assert report['steps'] == 1 and report['train_decisions'] == 2
    assert not report['dev']['advance'] and report['dev']['zero_games'] == 2047
    assert report['dev']['full']['means']['soft']['nll'] > report['dev']['support']['means']['soft']['nll']
    assert not twins.training
