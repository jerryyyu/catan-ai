"""experiments/r16-models-dev.json: four model arms on top of Release 16 against one shared Release 16 control.

* the declaration: arms A-C are Release 16 (make_r15_ta_value_seat) with the value net swapped, arm D is Release 16 with
  the t15c plan-ranking head; one shared control; Bonferroni over the four arms; powered over the live gates;
* pending pins: t17, t17w and the head are refused by their seat modules and by the arena's ``arm_scope`` until bound;
  --admit-only scope admits arm A alone, a run refuses while any arm is pending, a dropped arm plays no game, and a
  live arm whose pin differs from its seat module's is refused;
* routing: every arm seat is qualified and attested through value_swap_seat (float32 qualification);
* the swapped net drives the trade answers as well as plan scoring (local weights);
* the head base is Release 16 with ``TilesPriorMixin`` in front and plays a full native game (local weights)."""
import copy
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import tiles_prior_seat as tps  # noqa: E402
from scripts import trade_answers_r15 as ta  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.arena import AdmissionRefused, check_power  # noqa: E402

CFG = ROOT / 'experiments' / 'r16-models-dev.json'
T15C, T16 = 'checkpoints/value-t15c', 'checkpoints/value-t16'
VALUE_BASE = seat.FACTORY_BASES['make_r15_ta_value_seat']
HEAD_BASE = seat.FACTORY_BASES['make_r16_head_seat']
HEAD = 'runs/tiles-policy-head-v1/t15c.pt'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
ARM_SEATS = {'A': f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T16}',
             'B': f'{cli.SWAP_MODULE}make_r15_ta_value_seat:checkpoints/value-t17',
             'C': f'{cli.SWAP_MODULE}make_r15_ta_value_seat:checkpoints/value-t17w',
             'D': f'{cli.SWAP_MODULE}make_r16_head_seat:{T15C}'}


def _cfg():
    return json.loads(CFG.read_text())


# ------------------------------------------------------------------------------------------- declaration
def test_declaration_is_four_arms_on_one_release16_control():
    cfg = _cfg()
    assert cfg['status'] == 'predeclared' and cfg['role'] == 'dev' and cfg['tiles_dtype'] == 'float32'
    m = {x['name']: x for x in cfg['matchups']}
    assert m['crl-ctl']['candidate'] == m['prod-ctl']['candidate'] == R16
    assert all(o == CRL for x in m.values() if x['name'].startswith('crl-') for o in x['opponents'])
    assert all(o == R16 for x in m.values() if x['name'].startswith('prod-') for o in x['opponents'])
    assert set(cfg['arms']) == set(ARM_SEATS) and len(m) == 2 + 2 * len(ARM_SEATS)
    gates = {g['field']: g for g in cfg['gates']}
    for name, arm in cfg['arms'].items():
        crl, prod = arm['matchups']
        assert m[crl]['candidate'] == m[prod]['candidate'] == ARM_SEATS[name]
        g = gates[arm['gate']]
        assert (g['candidate'], g['control'], g['min_point'], g['min_lcb']) == (crl, 'crl-ctl', 0.01, 0.0)
        assert {r['field']: r for r in cfg['reported']}[arm['reported']]['control'] == 'prod-ctl'
    assert cfg['multiplicity'] == 4 and cfg['analysis']['alpha'] == .05 / 4 and len(gates) == 4
    assert cfg['seeds'] == [17600000, 3136] and cfg['tiles_qualification']['seed'] == 17600000 + 4 * 3136


def test_declared_power_matches_the_arena_check():
    cfg = _cfg()
    rec = check_power(cfg)   # all four arms: the arena's joint product at the +2 pp alternative
    assert rec['joint'] == pytest.approx(cfg['power']['joint_pass_probability_at_alternative']['4_live_arms'], abs=1e-4)
    assert rec['joint'] >= .8
    scoped, _ = cli.arm_scope(cfg, allow_pending=True)
    assert check_power(scoped)['joint'] == pytest.approx(cfg['power']['per_arm']['pass_probability_at_+0.02'], abs=1e-4)


def test_seed_block_is_free_in_this_tree():
    from scripts.check_seed_blocks import overlaps
    first, count = _cfg()['seeds']
    _, hits = overlaps(first, first + 4 * count + 7, tree=str(ROOT), own=('r16-models-dev.json',))
    assert not hits


# ------------------------------------------------------------------------------------------- pending pins and arm scope
def test_pending_checkpoints_are_refused_by_their_seats():
    for stem in ('checkpoints/value-t17', 'checkpoints/value-t17w'):
        assert all(seat.pending(p) for p in seat.PINS[stem][1:])
        with pytest.raises(ValueError, match='pending'):
            seat.verify(stem)
    assert tps.PINS[HEAD] == tps.PENDING
    with pytest.raises(ValueError, match='pending'):
        tps.load_head(HEAD)
    with pytest.raises(ValueError, match='pending'):
        seat._base(HEAD_BASE, random.Random(0))   # the head base fails closed before Release 16 loads
    cfg = _cfg()
    assert cfg['artifacts']['value_t17']['npz_sha256'] == seat.PENDING
    assert cfg['arms']['D']['checkpoint']['sha256'] == tps.PENDING


def test_admit_scope_keeps_arm_a_and_lists_the_pending_arms():
    scoped, state = cli.arm_scope(_cfg(), allow_pending=True)
    assert state['live'] == ['A'] and sorted(state['pending']) == ['B', 'C', 'D'] and not state['dropped']
    assert [m['name'] for m in scoped['matchups']] == ['crl-ctl', 'crl-t16', 'prod-ctl', 'prod-t16']
    assert [g['field'] for g in scoped['gates']] == ['F-crl-t16'] and [r['field'] for r in scoped['reported']] == ['F-prod-t16']
    assert set(scoped['artifacts']) == {'value', 'r13', 'value_t16'}
    assert scoped['multiplicity'] == 4 and scoped['analysis']['alpha'] == .05 / 4   # correction stays over four
    assert cli._swap_seats(scoped) == sorted([R16, ARM_SEATS['A']])


def test_a_run_or_verdict_refuses_while_any_arm_is_pending():
    with pytest.raises(AdmissionRefused, match='pending'):
        cli.arm_scope(_cfg())


def test_dropped_arms_play_no_game():
    cfg = _cfg()
    for name in 'BCD':
        cfg['arms'][name]['dropped'] = f'offline gate FAIL (receipt of arm {name})'
    scoped, state = cli.arm_scope(cfg)
    assert state['live'] == ['A'] and sorted(state['dropped']) == ['B', 'C', 'D'] and not state['pending']
    assert {m['name'] for m in scoped['matchups']} == {'crl-ctl', 'crl-t16', 'prod-ctl', 'prod-t16'}
    cfg['arms']['A']['dropped'] = 'x'
    with pytest.raises(AdmissionRefused, match='no live arm'):
        cli.arm_scope(cfg)


def test_a_bound_arm_must_match_its_seat_pins_and_bytes(monkeypatch, tmp_path):
    cfg = copy.deepcopy(_cfg())
    cfg['artifacts']['value_t16']['npz_sha256'] = '0' * 64
    with pytest.raises(AdmissionRefused, match='value_swap_seat.PINS'):
        cli.arm_scope(cfg, allow_pending=True)
    cfg = _cfg()   # a head pin bound in the declaration but not in the seat module
    cfg['arms']['D']['checkpoint']['sha256'] = '1' * 64
    with pytest.raises(AdmissionRefused, match='tiles_prior_seat.PINS'):
        cli.arm_scope(cfg, allow_pending=True)
    monkeypatch.setitem(tps.PINS, HEAD, '1' * 64)   # bound in both, but the bytes on disk differ / are missing
    with pytest.raises(AdmissionRefused, match='missing or its sha256 differs'):
        cli.arm_scope(cfg, allow_pending=True)
    monkeypatch.setattr(cli, 'ROOT', tmp_path)
    (tmp_path / HEAD).parent.mkdir(parents=True)
    (tmp_path / HEAD).write_bytes(b'head')
    import hashlib
    digest = hashlib.sha256(b'head').hexdigest()
    monkeypatch.setitem(tps.PINS, HEAD, digest)
    cfg['arms']['D']['checkpoint']['sha256'] = digest
    _, state = cli.arm_scope(cfg, allow_pending=True)
    assert state['live'] == ['A', 'D']


def test_config_without_arms_is_unchanged():
    cfg = {'matchups': [], 'gates': []}
    assert cli.arm_scope(cfg) == (cfg, None)


# ------------------------------------------------------------------------------------------- routing (no weights)
def test_every_arm_seat_routes_through_float32_qualification(monkeypatch):
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    want = {'A': (T16, VALUE_BASE), 'B': ('checkpoints/value-t17', VALUE_BASE),
            'C': ('checkpoints/value-t17w', VALUE_BASE), 'D': (T15C, HEAD_BASE)}
    for name, spec in ARM_SEATS.items():
        assert cli._swap_seat(spec) == want[name]
        assert cli._traces(spec, 5, 1, 'float64') == ['t'] and got[-1] == want[name]
        cli._attested(spec)
        assert built[-1] == want[name]
    assert cli._swap_seats(_cfg()) == sorted({R16, *ARM_SEATS.values()})
    assert seat.HEAD_BASES == {HEAD_BASE: HEAD} and HEAD_BASE in seat.BASES


# ------------------------------------------------------------------------------------------- local weights
def _local_weights(*names):
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c', *names):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def _first_offer(seed=173):
    """(view, responder) at the first answerable offer of Release 15 native self-play on ``seed``."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [seat.make_planner(T15C, random.Random(seed * 17 + i + 1), 'float64', seat.R14_BASE) for i in range(4)]
    while game.winner is None and game.turn < 1000:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        if ta.answer_options(view):
            return view, s
        game.apply(s, bots[s].choose(view, s))
    pytest.fail('no answerable offer')


def test_trade_answers_use_the_swapped_net():
    """Arm A (and B, C by the same path): the trade mixin scores its accept/decline rows with the swapped net."""
    _local_weights('value-t16')
    bot = seat.make_planner(T16, random.Random(7), 'float64', VALUE_BASE)
    r16 = seat.make_planner(T15C, random.Random(7), 'float64', VALUE_BASE)
    assert type(bot).__mro__[1] is ta.TradeAnswerMixin and bot.TA == 'value'
    assert bot.net.meta['npz_sha256'] == seat.PINS[T16][1] and r16.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert bot.admission_identity()['value_arm'] == 't16'
    view, s = _first_offer()
    calls = []
    real = bot.net.logits
    bot.net.logits = lambda rows: calls.append(len(rows)) or real(rows)
    got = ta.value_answer(bot, view, s)
    assert calls == [4]   # the four accept/decline rows go through the swapped net (self.net)
    from catan_ai.encoding import encode_world
    world = bot._world(view)
    after = ta.accept_world(world, s, view.trade_offer)
    rows = [encode_world(world, s), encode_world(after, s)]
    p = [ta._sigmoid(float(x)) for x in real(rows)]
    assert got['ours'] == pytest.approx((p[0], p[1]), abs=1e-12)
    assert ta.value_answer(r16, view, s)['ours'] != got['ours']   # not t15c's values


class _ConstHead:
    sha256 = 'const'

    def __init__(self):
        self.calls = 0

    def scores(self, rows):
        self.calls += 1
        return [0.0] * len(rows)


def test_head_base_is_release16_with_the_prior_mixin_in_front(monkeypatch):
    _local_weights()
    head = _ConstHead()
    monkeypatch.setattr(tps, 'load_head', lambda path: head if path == HEAD else pytest.fail(path))
    r16 = seat.make_planner(T15C, random.Random(7), 'float64', VALUE_BASE)
    bot = seat.make_planner(T15C, random.Random(7), 'float64', HEAD_BASE)
    names = [c.__name__ for c in type(bot).__mro__]
    assert type(bot).__mro__[1] is tps.TilesPriorMixin and names[2:] == [c.__name__ for c in type(r16).__mro__]
    assert bot.tiles_head is head and bot.TA == 'value' and bot.cfg == r16.cfg and bot.model is r16.model
    assert bot.net.meta['npz_sha256'] == r16.net.meta['npz_sha256'] and bot.rng.getstate() == r16.rng.getstate()
    ident = bot.admission_identity()
    assert ident['tiles_prior_sha256'] == 'const' and ident['trade_answers'].startswith('value')
    trace = seat.traces(T15C, 173, 1, 'float64', base=HEAD_BASE)   # a full native game with the head as prior
    assert len(trace) == 1 and head.calls > 0
