"""Option A: the frozen-trunk t15c head replaces u158 in both roles (experiments/t15c-frozen-head*.json).

* declarations: one pending arm on a shared control; non-inferiority gate, power matches the arena's check; seeds free;
* arena scope: --admit-only with the arm pending admits the control only; a run refuses;
* trainer: only the head trains; the trunk's value logits are bit-identical before and after;
* seat: the candidate never loads u158 (resolve, _model and JointModel forbidden), the beam and the prior both read the
  head, everything else is the control's base (local weights; a stand-in head)."""
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import frozen_head_seat as fhs  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import tiles_prior_seat as tps  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.arena import AdmissionRefused, check_power  # noqa: E402

DEV = ROOT / 'experiments' / 't15c-frozen-head-dev.json'
TRAIN = ROOT / 'experiments' / 't15c-frozen-head.json'
T15C = 'checkpoints/value-t15c'
FH, CTL = seat.FACTORY_BASES['make_r16_vp_to_fh_seat'], seat.FACTORY_BASES['make_r16_vp_to_seat']
FH_VP, CTL_VP = seat.FACTORY_BASES['make_r16_vplace_fh_seat'], seat.FACTORY_BASES['make_r16_vplace_seat']


def _cfg():
    return json.loads(DEV.read_text())


# ------------------------------------------------------------------------------------------- declarations
def test_screen_is_one_pending_head_arm_on_the_vp_to_control():
    cfg = _cfg()
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control'], gate['min_lcb'], gate['alternative']) == \
        ('F-crl', 'crl-arm', 'crl-ctl', -0.01, 0.0)
    m = {x['name']: x for x in cfg['matchups']}
    assert set(m) == {'crl-arm', 'crl-ctl'}
    assert m['crl-arm']['candidate'] == f'{cli.SWAP_MODULE}make_r16_vp_to_fh_seat:{T15C}'
    assert m['crl-ctl']['candidate'] == f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}'
    assert m['crl-arm']['opponents'] == m['crl-ctl']['opponents']
    ck = cfg['arms']['A']['checkpoint']
    assert ck == {'kind': 'head', 'path': fhs.HEAD, 'sha256': tps.PENDING} and tps.PINS[fhs.HEAD] == tps.PENDING
    assert cfg['seeds'] == [18700000, 5632] and cfg['tiles_qualification']['seed'] == 18700000 + 4 * 5632
    assert cfg['multiplicity'] == 1 and cfg['analysis']['alpha'] == .05
    assert seat.FH_BASES == {FH: CTL, FH_VP: CTL_VP}   # the declared fallback base is wired too


def test_declared_power_matches_the_arena_check():
    cfg = _cfg()
    rec = check_power(cfg)
    assert rec['joint'] == pytest.approx(cfg['power']['pass_probability_at_alternative'], abs=1e-4) and rec['joint'] >= .8
    smaller = dict(cfg, seeds=[cfg['seeds'][0], cfg['seeds'][1] - 128])
    with pytest.raises(AdmissionRefused, match='underpowered'):
        check_power(smaller)


def test_seed_block_is_free_in_this_tree():
    from scripts.check_seed_blocks import overlaps
    first, count = _cfg()['seeds']
    _, hits = overlaps(first, first + 4 * count + 7, tree=str(ROOT), own=('t15c-frozen-head-dev.json',))
    assert not hits


def test_training_declaration_is_the_445_recipe_on_a_frozen_trunk():
    cfg, ref = json.loads(TRAIN.read_text()), json.loads((ROOT / 'experiments/tiles-policy-head.json').read_text())
    arm = cfg['arms']['t15c_frozen']
    assert arm['trunk'] == 'frozen' and arm['init_from'] == 'reference_t15c'
    assert cfg['reference_t15c'] == ref['reference_t15c'] and cfg['common'] == ref['common']
    assert arm['common'] == ref['arms']['t15c']['common']   # lr 2e-4, 4 epochs
    assert cfg['data']['s0_split'] == ref['data']['s0_split'] and cfg['rank']['validation_games'] == 1024
    from scripts.train_tiles_policy import arm_reference
    assert arm_reference(cfg, 't15c_frozen') == ref['reference_t15c']


# ------------------------------------------------------------------------------------------- arena scope
def test_admit_only_scope_is_the_control_while_the_arm_is_pending():
    scoped, state = cli.arm_scope(_cfg(), allow_pending=True)
    assert state['pending'] == {'A': [fhs.HEAD]} and not state['live']
    assert [m['name'] for m in scoped['matchups']] == ['crl-ctl'] and scoped['gates'] == _cfg()['gates']
    assert cli._swap_seats(scoped) == [f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}']
    with pytest.raises(AdmissionRefused, match='pending'):
        cli.arm_scope(_cfg())


def test_pending_head_fails_closed_before_anything_loads(monkeypatch):
    monkeypatch.setattr(fhs, 'release14_without_u158', lambda rng: pytest.fail('built before the pin check'))
    with pytest.raises(ValueError, match='pending'):
        seat._base(FH, random.Random(0))


# ------------------------------------------------------------------------------------------- trainer
def test_frozen_trainer_moves_only_the_head_and_keeps_value_bit_identical():
    torch = pytest.importorskip('torch')
    np = pytest.importorskip('numpy')
    from scripts import train_tiles_policy as tp
    from train_value_v2 import make_optimizer
    torch.manual_seed(0)
    net = tp.make_policy_net(torch).eval()
    for p in net.value.parameters():
        p.requires_grad_(False)
    ref = {k: v.clone() for k, v in net.value.state_dict().items()}
    rows = np.random.default_rng(0).integers(0, 3, (12, tp.S0_WIDTH)).astype(np.float16)
    mean, sd = torch.zeros(tp.S0_WIDTH), torch.ones(tp.S0_WIDTH)
    before = tp.value_probe(torch, net.value, rows, mean, sd)
    feats = tp.trunk_features(torch, net, mean, sd, torch.device('cpu'))(rows)
    assert feats.shape == (12, net.rank[0].in_features) and feats.dtype == np.float32
    # three decisions of two groups (one plan of two rows each); the target is group 0
    rank = {'x': feats, 'weight': np.ones(12, np.float32), 'row_plan': np.repeat(np.arange(6), 2),
            'plan_group': np.arange(6), 'group_decision': np.repeat(np.arange(3), 2), 'target_group': np.array([0, 2, 4]),
            'row_start': np.array([0, 4, 8]), 'row_stop': np.array([4, 8, 12]), 'plan_start': np.array([0, 2, 4]),
            'plan_stop': np.array([2, 4, 6]), 'group_start': np.array([0, 2, 4]), 'group_stop': np.array([2, 4, 6])}
    head = net.rank.train()
    opt, _ = make_optimizer(torch, head, {'optimizer': 'adamw', 'learning_rate': 1e-2, 'weight_decay': .05}, 10)
    assert {id(p) for g in opt.param_groups for p in g['params']} == {id(p) for p in head.parameters()}
    start = {k: v.clone() for k, v in head.state_dict().items()}
    for _ in range(5):
        loss = tp.menu_ce(torch, *tp.frozen_forward(torch, head, rank, np.arange(3), torch.device('cpu')))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert any(not torch.equal(start[k], v) for k, v in head.state_dict().items())
    assert all(torch.equal(ref[k], v) for k, v in net.value.state_dict().items())
    assert torch.equal(before, tp.value_probe(torch, net.value, rows, mean, sd))
    assert tp.frozen_metrics(torch, head, rank, np.arange(3), torch.device('cpu'))['top1'] >= 0


def test_trunk_features_on_mps_with_the_trainer_call_convention():
    """train_frozen calls trunk_features(torch, net, mean.to(device), sd.to(device), device) with net on device."""
    torch = pytest.importorskip('torch')
    np = pytest.importorskip('numpy')
    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    from scripts import train_tiles_policy as tp
    torch.manual_seed(0)
    device = torch.device('mps')
    rows = np.random.default_rng(1).integers(0, 3, (5, tp.S0_WIDTH)).astype(np.float16)
    mean, sd = torch.rand(tp.S0_WIDTH), torch.rand(tp.S0_WIDTH) + .5
    cpu_net = tp.make_policy_net(torch).eval()
    want = tp.trunk_features(torch, cpu_net, mean, sd, torch.device('cpu'))(rows)
    net = tp.make_policy_net(torch)
    net.load_state_dict(cpu_net.state_dict())
    net = net.to(device).eval()
    got = tp.trunk_features(torch, net, mean.to(device), sd.to(device), device)(rows)   # exactly as train_frozen
    assert got.shape == (5, net.rank[0].in_features) and got.dtype == np.float32
    assert np.allclose(got, want, atol=1e-4, rtol=1e-4)   # same features as the CPU path (MPS float32 rounding only)


# ------------------------------------------------------------------------------------------- seat (local weights)
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


class _RowHead:
    """Stand-in for the trained head: a fixed deterministic function of the raw afterstate row."""
    sha256 = 'stand-in'

    def __init__(self):
        self.calls = 0

    def scores(self, rows):
        self.calls += 1
        return [float(sum(r[:40]) % 7) / 7 for r in rows]


def _forbid_u158(monkeypatch):
    from catan_ai import hybrid_serving as hs
    from scripts import joint_model

    def boom(*a, **k):
        raise AssertionError('u158 loaded')
    monkeypatch.setattr(hs, 'resolve', boom)
    monkeypatch.setattr(hs, '_model', boom)
    monkeypatch.setattr(hs, 'make_hybrid', boom)
    monkeypatch.setattr(joint_model.JointModel, '__init__', boom)


def test_candidate_never_loads_u158_and_reads_the_head_in_both_roles(monkeypatch):
    _local_weights()
    ctl = seat.make_planner(T15C, random.Random(7), 'float64', CTL)   # built before u158 is forbidden
    head = _RowHead()
    monkeypatch.setattr(tps, 'load_head', lambda path: head if path == fhs.HEAD else pytest.fail(path))
    _forbid_u158(monkeypatch)
    bot = seat.make_planner(T15C, random.Random(7), 'float64', FH)
    mro = [c.__name__ for c in type(bot).__mro__]
    assert type(bot).__mro__[1:3] == (fhs.HeadOnlyMixin, tps.TilesPriorMixin)
    assert mro[3:] == [c.__name__ for c in type(ctl).__mro__]
    assert bot.model is None and ctl.model is not None and bot.cfg == ctl.cfg and bot.tiles_head is head
    assert bot.net.meta['npz_sha256'] == ctl.net.meta['npz_sha256'] and bot.rng.getstate() == ctl.rng.getstate()
    ident = bot.admission_identity()
    assert ident['joint_policy'].startswith('none') and ident['tiles_prior_sha256'] == 'stand-in'
    with pytest.raises(fhs.JointModelForbidden):
        bot._beam_scores(None, [])
    depths, real = [], fhs.head_move_scores

    def spy(head_, view, s, world, path, moves):
        depths.append(len(path))
        return real(head_, view, s, world, path, moves)
    monkeypatch.setattr(fhs, 'head_move_scores', spy)
    prior_calls = []
    real_prior = tps.head_prior
    monkeypatch.setattr(tps, 'head_prior', lambda *a: prior_calls.append(1) or real_prior(*a))
    trace = seat.traces(T15C, 173, 1, 'float64', base=FH)   # a full native game, u158 forbidden throughout
    assert len(trace) == 1 and head.calls > 0
    assert depths and max(depths) >= 1 and prior_calls   # beam (root and deeper nodes) and nudge both read the head


def test_fallback_base_is_head_only_too(monkeypatch):
    _local_weights()
    monkeypatch.setattr(tps, 'load_head', lambda path: _RowHead())
    _forbid_u158(monkeypatch)
    bot = seat.make_planner(T15C, random.Random(3), 'float64', FH_VP)
    assert type(bot).__mro__[1] is fhs.HeadOnlyMixin and bot.model is None


def test_head_move_scores_rank_expandable_moves_and_floor_the_rest():
    _local_weights()
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    bot = seat.make_planner(T15C, random.Random(1), 'float64', seat.R14_BASE)
    game = Game.new([f'p{i}' for i in range(4)], 11)
    for _ in range(4000):   # advance to an actions-phase decision with a build and end_turn available
        s = game.current
        view = Observation.for_policy(game, s, bot)
        types = {a['type'] for a in view.actions}
        if view.phase == 'actions' and 'end_turn' in types and types & {'build_road', 'build_settlement', 'build_city'}:
            break
        game.apply(s, bot.choose(view, s))
    else:
        pytest.fail('no build decision')
    root = fhs.beam_root(bot, view)
    out = fhs.head_move_scores(_RowHead(), view, view.seat, root, [], list(view.actions))
    import math
    scored = [o for a, o in zip(view.actions, out) if a['type'] != 'end_turn']
    end = [o for a, o in zip(view.actions, out) if a['type'] == 'end_turn']
    assert len(out) == len(view.actions) and all(map(math.isfinite, out))
    assert max(scored) > end[0] and end[0] <= min(scored) - fhs.FLOOR + 1e-9
    probs = [math.exp(o) for a, o in zip(view.actions, out) if o > min(out)]
    assert sum(probs) == pytest.approx(1.0, abs=1e-6) or len(set(out)) == 1
