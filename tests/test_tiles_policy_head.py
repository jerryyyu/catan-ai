"""Tiles plan-ranking head (experiments/tiles-policy-head.json): ranking loss, lambda = 0 value step, serving hook."""
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DECL = json.loads((ROOT / 'experiments' / 'tiles-policy-head.json').read_text())


# ------------------------------------------------------------------------------------------ declaration (no numpy)
def test_declaration_pins_lambda_bar_and_disjoint_dev():
    assert DECL['rank']['lambda'] == 1.0 and DECL['arms']['tph']['init_from'] == 'reference'
    assert DECL['bar']['search_agreement']['diff_lo_gt'] == 0.0
    assert DECL['bar']['value_retention']['tests'] == {'original': -0.005, 'onpolicy': -0.005, 't13': -0.005}
    bulk = json.loads((ROOT / 'experiments' / 's0-bulk.json').read_text())
    assert DECL['data']['s0_split'] == {k: bulk['split'][k] for k in ('train', 'dev')}
    assert bulk['afterstates'] is True
    (t0, tn), (d0, _dn) = DECL['data']['s0_split']['train'], DECL['data']['s0_split']['dev']
    assert t0 + tn <= d0  # rank validation games come from TRAIN, never DEV
    assert DECL['rank']['validation_games'] < tn


# ------------------------------------------------------------------------------------------ prior hook (no numpy)
class _Head:
    def scores(self, rows):
        return [r[0] for r in rows]


def test_head_prior_groups_plans_by_first_move(monkeypatch):
    import tiles_prior_seat as seat
    a, b, c = ({'type': 'build_road', 'edge': [i, i + 1]} for i in range(3))
    moves = [{'type': 'end_turn'}, a, b, c]
    scored = [([a], 0., None), ([a, b], 0., None), ([b], 0., None), ([], 0., None), ([c, a], math.inf, None)]
    spans = [([[1.0]], [1.0]), ([[2.0]], [1.0]), ([[0.5], [1.5]], [.25, .75]), ([[-1.0]], [1.0]), ([], [])]
    monkeypatch.setattr(seat, 'plan_rows', lambda view, s, sc: spans)
    out = seat.head_prior(_Head(), None, 0, scored, moves)
    la = math.log(math.exp(1.0) + math.exp(2.0))
    lb, le = .25 * .5 + .75 * 1.5, -1.0
    norm = math.log(math.exp(la) + math.exp(lb) + math.exp(le))
    assert out[1] == pytest.approx(la - norm) and out[2] == pytest.approx(lb - norm)
    assert out[0] == pytest.approx(le - norm)
    assert out[3] == pytest.approx(max(out[:3]))  # an immediate win's move carries no penalty
    assert sum(math.exp(v) for v in out[:3]) == pytest.approx(1.0)


def test_head_prior_fills_unplanned_moves_with_the_minimum(monkeypatch):
    import tiles_prior_seat as seat
    a = {'type': 'build_road', 'edge': [0, 1]}
    moves = [{'type': 'end_turn'}, a, {'type': 'build_road', 'edge': [1, 2]}]
    monkeypatch.setattr(seat, 'plan_rows', lambda view, s, sc: [([[0.0]], [1.0]), ([[3.0]], [1.0])])
    out = seat.head_prior(_Head(), None, 0, [([], 0., None), ([a], 0., None)], moves)
    assert out[2] == min(out[:2]) and len(out) == len(moves)


def test_unpinned_checkpoint_is_refused():
    import tiles_prior_seat as seat
    with pytest.raises(ValueError):
        seat.load_head('runs/tiles-policy-head-v1/tph.pt')


# ------------------------------------------------------------------------------------------ ranking loss (torch)
def test_menu_ce_on_a_toy_menu():
    torch = pytest.importorskip('torch')
    import train_tiles_policy as tp
    # decision 0: plans p0,p1 share move g0; p2 -> g1 (purchase plan, two weighted rows). decision 1: p3 -> g2, p4 -> g3
    scores = torch.tensor([1.0, 2.0, 0.0, 2.0, 0.5, -1.0], dtype=torch.float64)
    weight = torch.tensor([1, 1, .25, .75, 1, 1], dtype=torch.float64)
    row_plan = torch.tensor([0, 1, 2, 2, 3, 4])
    plan_group = torch.tensor([0, 0, 1, 2, 3])
    logits = tp.menu_logits(torch, scores, weight, row_plan, plan_group, 4)
    g0, g1 = math.log(math.e + math.e ** 2), .75 * 2.0
    assert logits.tolist() == pytest.approx([g0, g1, .5, -1.0])
    ce = tp.menu_ce(torch, logits, torch.tensor([0, 0, 1, 1]), torch.tensor([1, 2]), 2)
    want = ((math.log(math.exp(g0) + math.exp(g1)) - g1) + (math.log(math.exp(.5) + math.exp(-1.)) - .5)) / 2
    assert float(ce) == pytest.approx(want)
    s = scores.clone().requires_grad_()
    tp.menu_ce(torch, tp.menu_logits(torch, s, weight, row_plan, plan_group, 4), torch.tensor([0, 0, 1, 1]),
               torch.tensor([1, 2]), 2).backward()
    assert torch.isfinite(s.grad).all() and float(s.grad[2]) < 0 and float(s.grad[0]) > 0


def _rows(torch, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 1324, generator=g), (torch.rand(n, generator=g) > .5).float()


def test_lambda_zero_reproduces_the_t12s_value_step():
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab
    import train_tiles_policy as tp
    from train_value_v2 import make_optimizer
    common = {**DECL['common'], **DECL['arms']['tph']['common']}
    torch.manual_seed(5)
    joint = tp.make_policy_net(torch)
    plain = ab.make_net(torch, 'tiles', ab.layout())
    plain.load_state_dict(joint.value.state_dict())
    oj, sj = make_optimizer(torch, joint, common, 10)
    op, sp = make_optimizer(torch, plain, common, 10)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    rx, _ = _rows(torch, 12, seed=9)
    rank_inputs = lambda: (joint(rx)[1][:4], torch.tensor([0, 0, 1, 1]), torch.tensor([0, 2]), 2)  # noqa: E731
    for step in range(3):
        x, y = _rows(torch, seed=step)
        w = torch.ones(len(y))
        torch.manual_seed(100 + step)  # same dropout masks for both nets
        loss_j, rank_loss = tp.joint_loss(torch, joint.train(), x, y, w, 0.0, rank_inputs)
        torch.manual_seed(100 + step)
        loss_p = (bce(plain.train()(x), y, reduction='none') * w).sum() / w.sum()  # value_arms.train's step
        assert rank_loss is None and torch.equal(loss_j, loss_p)
        for opt, sched, loss in ((oj, sj, loss_j), (op, sp, loss_p)):
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    after = joint.value.state_dict()
    assert all(torch.equal(after[k], v) for k, v in plain.state_dict().items())


def test_positive_lambda_moves_the_trunk():
    torch = pytest.importorskip('torch')
    import train_tiles_policy as tp
    torch.manual_seed(5)
    net = tp.make_policy_net(torch).eval()
    x, y = _rows(torch, 16)
    rx, _ = _rows(torch, 6, seed=3)
    inputs = lambda: (net(rx)[1][:4], torch.tensor([0, 0, 1, 1]), torch.tensor([1, 3]), 2)  # noqa: E731
    loss, rank_loss = tp.joint_loss(torch, net, x, y, torch.ones(16), 1.0, inputs)
    loss.backward()
    assert rank_loss is not None and float(net.value.encoder.layers[0].linear1.weight.grad.abs().sum()) > 0
    assert float(net.rank[0].weight.grad.abs().sum()) > 0


# ------------------------------------------------------------------------------------------ S0 afterstates -> rank arrays
def _shard(tmp_path, decisions):
    """A synthetic S0 shard: (plans as (first_move, raw), chosen, n rows per plan) per decision."""
    np = pytest.importorskip('numpy')
    from scripts import s0_recorder as s0
    rows, items = [], []
    for i, (plans, chosen, spans) in enumerate(decisions):
        rows.append({'seed': 31210000, 'decision_index': i, 'kind': 'searched', 'chosen': chosen,
                     'first_moves': [m for m, _ in plans],
                     'plans': [{'first_move': m, 'raw': r, 'log_prior': -float(m)} for m, r in plans]})
        for p, k in enumerate(spans):
            items.extend((31210000, i, p, 1.0 / k, np.full(1324, i + p / 10)) for _ in range(k))
    d = tmp_path / 'train' / '000'
    d.mkdir(parents=True)
    (d / 'sidecar.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    meta = s0.write_afterstates(d / 'afterstates.npz', items)
    (d / 'manifest.json').write_text(json.dumps({'afterstates': meta}))
    return d


def test_load_rank_builds_first_move_groups(tmp_path):
    pytest.importorskip('numpy')
    import train_tiles_policy as tp
    d = _shard(tmp_path, [
        ([(0, -1.0), (2, -.5), (2, -.4), (1, -.9)], 2, [1, 1, 2, 1]),   # contested: groups 0, 2, 1
        ([(0, -1.0), (3, 'inf')], 1, [1, 0]),                           # immediate win chosen: dropped
        ([(1, -1.0), (2, -.2)], 0, [1, 3]),                              # contested, purchase plan with 3 rows
    ])
    rank = tp.load_rank([d])
    assert rank['game'].tolist() == [31210000, 31210000] and rank['decision_index'].tolist() == [0, 2]
    assert rank['group_move'].tolist() == [0, 2, 1, 1, 2]
    assert rank['target_group'].tolist() == [1, 3]
    assert rank['group_prior'].tolist() == [0., -2., -1., -1., -2.]
    assert rank['plan_group'].tolist() == [0, 1, 1, 2, 3, 4]
    assert len(rank['x']) == 5 + 4 and rank['weight'][-3:].tolist() == pytest.approx([1 / 3] * 3)
    rows, w, rp, pg, gd, tg, ng = tp.rank_batch(rank, [1])
    assert rows.tolist() == [5, 6, 7, 8] and rp.tolist() == [0, 1, 1, 1] and pg.tolist() == [0, 1]
    assert gd.tolist() == [0, 0] and tg.tolist() == [0] and ng == 2


# ------------------------------------------------------------------------------------------ Release 13 (exports needed)
def _release13():
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving as hs
    try:
        hs.resolve(hs.PRIMARY)
    except ValueError:
        pytest.skip('Release 13 exports not installed')
    return hs


def _actions_views(seed, limit):
    """(view, seat) at the first ``limit`` actions-phase decisions of a seeded Release 13 self-play game."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import s0_recorder as s0
    bots = s0.make_bots(seed, record=False)
    game = Game.new([f'{s0.POLICY}-{i}' for i in range(4)], seed)
    out = []
    while game.winner is None and len(out) < limit:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if view.phase == 'actions' and len(view.actions) > 1:
            out.append((view, seat))
        game.apply(seat, bots[seat].choose(view, seat))
    return out


class _ConstHead:
    def scores(self, rows):
        return [0.0] * len(rows)


def test_seat_with_the_158k_prior_picks_exactly_as_release13():
    hs = _release13()
    import tiles_prior_seat as seat
    for view, s in _actions_views(31200102, 25):
        served = hs.make_hybrid(hs.PRIMARY, random.Random(7))
        ours = seat.make_planner(None, random.Random(7))
        assert type(ours) is type(served) and ours._pick(view, s) == served._pick(view, s)


def test_head_hook_feeds_adjust_like_an_equal_prior():
    """A constant head = no penalty anywhere; equals ServingPlanner with a constant 158k prior (same menu)."""
    hs = _release13()
    import tiles_prior_seat as seat
    planner, model, _ = hs.resolve(hs.PRIMARY)

    class Flat(planner):
        def _prior_scores(self, context, moves):
            return [0.0] * len(moves)
    hooked = seat.planner_class(_ConstHead())
    for view, s in _actions_views(31200103, 25):
        a = hooked(random.Random(3), model, hs.PICKER.copy(), None)._pick(view, s)
        b = Flat(random.Random(3), model, hs.PICKER.copy(), None)._pick(view, s)
        assert a == b


def test_plan_rows_are_the_rows_t12s_scored():
    hs = _release13()
    import tiles_prior_seat as seat
    planner, model, _ = hs.resolve(hs.PRIMARY)
    bot = planner(random.Random(0), model, hs.PICKER.copy(), None)
    checked = 0
    for view, s in _actions_views(31200101, 15):
        scored = bot._score_sequences(view, s, bot._openhex_sequences(view, s))
        for (_seq, value, _), (rows, weights) in zip(scored, seat.plan_rows(view, s, scored), strict=True):
            if weights == [1.0]:
                assert bot._logits(rows)[0] == pytest.approx(value, abs=1e-9)
                checked += 1
    assert checked
