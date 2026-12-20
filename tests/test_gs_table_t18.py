"""The GoodSettler-table screen of t18 (experiments/gs-table-t18.json).

* the declaration: arm A (R16-VP + TO with t18, gated), arm B (t17w, reported) and the control (t15c) are one seat
  factory, ``value_swap_seat.make_r16_vp_to_seat``, with three pinned stems, each against three GoodSettler seats;
  one gate (family of one), B and A - B reported; the fallback base under the #476 launch condition is declared;
* binding: t17w carries #467's pins, t18 its export pins; the committed metas name the pinned bytes;
* seeds are fresh in this tree and outside the avoided ranges; power matches the arena's check;
* routing: every arm seat is qualified and attested through value_swap_seat on the stacked base (float32);
* the swapped net drives the vplace rollouts, the trade offers and the trade answers, not only plan scoring, and the
  P1 setup net is unchanged (local weights)."""
import copy
import functools
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import check_seed_blocks  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402

CFG = ROOT / 'experiments' / 'gs-table-t18.json'
T15C, T17W, T18 = 'checkpoints/value-t15c', 'checkpoints/value-t17w', 'checkpoints/value-t18'
STACK = seat.FACTORY_BASES['make_r16_vp_to_seat']
GS = 'plugin:tools.openhex.goodsettler:make:uniform'
SEATS = {stem: f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{stem}' for stem in (T15C, T17W, T18)}


def _cfg():
    return json.loads(CFG.read_text())


# ------------------------------------------------------------------------------------------- declaration
def test_three_arms_of_one_stacked_seat_against_three_goodsettlers():
    cfg = _cfg()
    assert cfg['status'] == 'ready' and cfg['role'] == 'dev' and cfg['tiles_dtype'] == 'float32' and cfg['tiles_accel']
    m = {x['name']: (x['candidate'], x['opponents']) for x in cfg['matchups']}
    assert m == {'gs-t18': (SEATS[T18], [GS] * 3), 'gs-t17w': (SEATS[T17W], [GS] * 3),
                 'gs-ctl': (SEATS[T15C], [GS] * 3)}
    assert {k: v['seat'] for k, v in cfg['arm_seats'].items()} == {'A': SEATS[T18], 'B': SEATS[T17W],
                                                                  'control': SEATS[T15C]}
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-gs', 'gs-t18', 'gs-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['alternative'], gate['planning_sigma']) == (0.02, 0.25)
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('gs-t17w', 'gs-ctl'), ('gs-t18', 'gs-t17w')]
    assert cfg['multiplicity'] == 1 and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    assert cfg['launch_condition']['fallback_factory'] == 'make_r16_vplace_seat'
    assert cfg['launch_condition']['fallback_factory'] in seat.FACTORY_BASES
    assert 'gs-speed' in cfg['bridge']['choice'] and 'main' in cfg['bridge']['choice']


def test_arm_nets_are_bound_to_their_pins():
    cfg = _cfg()
    hexes = set('0123456789abcdef')
    by_stem = {a['stem']: a for a in cfg['artifacts'].values()}
    for stem, arm in ((T15C, 't15c'), (T17W, 't17w'), (T18, 't18')):
        art = by_stem[stem]
        pin = seat.PINS[stem]
        assert pin[0] == arm and pin[1:3] == (art['npz_sha256'], art['meta_sha256'])
        assert all(len(h) == 64 and set(h) <= hexes for h in pin[1:])
        meta = json.loads((ROOT / f'{stem}.meta.json').read_text())   # committed meta names the pinned bytes
        assert (meta['npz_sha256'], meta['pt_sha256'], meta['value_arm']) == (pin[1], pin[3], arm)
    assert seat.PINS[T18][3] == 'f6c1a07342fa196773154dba37a6d4c4fa7021684e5b7c9c14aef6ad102a0009'
    assert seat.PINS[T17W][3] == 'fe6641573efe46871bc3721e8af46b950f1832d4469c10eb0871d3fe2c738eb4'


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _cfg()
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18600000, 2048) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('gs-table-t18.json',))
    assert hits == []
    for a, b in ((17500000, 18409223), (18200000, 18299999), (18500000, 18599999), (9100000, 9199999)):
        assert hi < a or lo > b
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-gs']['point_threshold'] == cfg['power']['point_threshold_at_2048']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 900]))


def test_every_arm_routes_through_float32_qualification_on_the_stacked_base(monkeypatch):
    cfg = _cfg()
    assert cli._swap_seats(cfg) == sorted(SEATS.values()) and cli._ours_policies(cfg) == []
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    for stem, spec in SEATS.items():
        assert cli._swap_seat(spec) == (stem, STACK)
        cli._traces(spec, 5, 1, 'float64')
        cli._attested(spec)
        assert got[-1] == built[-1] == (stem, STACK)


# ------------------------------------------------------------------------------------------- GoodSettler admission
class _Worker:
    identity = {'source': '4242928e2deba104fbcba6a7f01c069d6bb9ec54', 'threads': 1, 'torch': '2.5.1',
                'numpy': '2.2.6', 'engine_sha256': 'e' * 64,
                'weights_sha256': '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'}


def test_goodsettler_opponents_are_admitted_by_their_pinned_worker(monkeypatch):
    """arena.admit sees the lineups without the GoodSettler opponents; the GoodSettler identity is sealed per spec."""
    from tools.openhex import goodsettler
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: _Worker())
    seen = []
    monkeypatch.setattr(cli, 'bind_tiles', lambda config: None)
    monkeypatch.setattr(cli, 'admit', lambda config: seen.append(config) or {'policies': {'x': {'artifact': 'value'}}})
    cfg = _cfg()
    record = cli.admit_with_tiles(cfg)
    assert record['policies'] == {'x': {'artifact': 'value'}, GS: {'goodsettler': _Worker.identity}}
    (rest,) = seen
    assert [(m['name'], m['candidate'], m['opponents']) for m in rest['matchups']] == \
        [(m['name'], m['candidate'], []) for m in cfg['matchups']]
    assert {k: v for k, v in rest.items() if k != 'matchups'} == {k: v for k, v in cfg.items() if k != 'matchups'}
    assert cli.admit_goodsettler({**cfg, 'role': 'smoke'}) == ({**cfg, 'role': 'smoke'}, {})


def test_goodsettler_admission_refuses_other_seats_and_failed_pins(monkeypatch):
    from tools.openhex import goodsettler
    from tools.openhex.arena import AdmissionRefused
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: _Worker())
    cfg = _cfg()
    other = json.loads(json.dumps(cfg).replace(GS, 'plugin:tools.openhex.goodsettler:make:online'))
    with pytest.raises(AdmissionRefused, match='only the validated GoodSettler seat'):
        cli.admit_goodsettler(other)
    swapped = dict(cfg, matchups=[dict(cfg['matchups'][0], candidate=GS, opponents=[SEATS[T18]] * 3)])
    with pytest.raises(AdmissionRefused, match='only as an opponent'):
        cli.admit_goodsettler(swapped)

    def refuse(pid):
        raise RuntimeError('unexpected GoodSettler source')
    monkeypatch.setattr(goodsettler, 'runtime', refuse)
    with pytest.raises(AdmissionRefused, match='unexpected GoodSettler source'):
        cli.admit_goodsettler(cfg)


def test_goodsettler_admission_requires_the_declared_torch(monkeypatch):
    from tools.openhex import goodsettler
    from tools.openhex.arena import AdmissionRefused
    cfg = _cfg()
    assert cfg['goodsettler_runtime']['torch'] == '2.5.1'
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: type('W', (), {'identity': dict(_Worker.identity,
                                                                                            torch='2.6.0')})())
    with pytest.raises(AdmissionRefused, match='torch 2.6.0 is not the declared 2.5.1'):
        cli.admit_goodsettler(cfg)
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: type('W', (), {'identity': dict(_Worker.identity,
                                                                                            engine_sha256=None)})())
    with pytest.raises(AdmissionRefused, match='lacks'):
        cli.admit_goodsettler(cfg)
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: _Worker())
    with pytest.raises(AdmissionRefused, match='goodsettler_runtime.torch'):
        cli.admit_goodsettler({k: v for k, v in cfg.items() if k != 'goodsettler_runtime'})


def _receipt(name, cfg=None, drift=None):
    """A DEV receipt of ``name`` (4 rotations x 2 seeds) whose GoodSettler seats report the sealed runtime;
    ``drift(row, position, runtime)`` edits one arm's rows."""
    from tools.openhex.arena import seat_assignment
    cfg = cfg or _cfg()
    m = next(x for x in cfg['matchups'] if x['name'] == name)
    specs = [m['candidate'], *m['opponents']]
    rows = []
    for seed in cfg['seeds'][0], cfg['seeds'][0] + 1:
        for r in range(4):
            seats = seat_assignment(specs, r)
            diag = {str(p): {'runtime': dict(_Worker.identity), 'poll_ms': [1.0], 'upstream_ms': [1.0]}
                    for p, spec in enumerate(seats) if spec == GS}
            row = {'seed': seed, 'rotation': r, 'seats': seats, 'plugin_diagnostics': diag,
                   # raw outcome fields, so the verdict CLI's totals cross-check (check_totals) reads real rows
                   'candidate_won': False, 'winner_position': None, 'truncated': False, 'crash': None, 'turns': 50,
                   'healthy': True, **{k: [0, 0, 0, 0] for k in ('rejected', 'bridge_errors', 'fallbacks', 'defaults')}}
            if drift is not None:
                for p, d in list(diag.items()):
                    drift(row, p, d['runtime'])
            rows.append(row)
    totals = {k: 0 for k in ('truncated', 'crashes', 'unhealthy', 'rejected_actions', 'bridge_errors', 'fallbacks',
                             'defaults')}
    return {'config': cfg, 'matchup': {'name': name, 'candidate': m['candidate'], 'opponents': m['opponents']},
            'admission': {'policies': {GS: {'goodsettler': dict(_Worker.identity)}}}, 'per_game': rows,
            'games': len(rows), 'candidate': {'wins': 0}, **totals}


def _engine(row, p, rt):
    rt['engine_sha256'] = 'f' * 64


def _torch(row, p, rt):
    rt['torch'] = '2.6.0'


def _missing(row, p, rt):
    if row['rotation'] == 2:
        del row['plugin_diagnostics'][p]


DRIFTS = {'engine_sha256': _engine, 'torch': _torch, 'no runtime identity': _missing}


@pytest.mark.parametrize('kind', DRIFTS)
def test_goodsettler_runtime_drift_is_refused_in_a_receipt(kind):
    from tools.openhex.arena import PairingRefused
    cli.check_goodsettler_rows(_receipt('gs-t18'))   # the sealed runtime at every position passes
    with pytest.raises(PairingRefused, match=kind):
        cli.check_goodsettler_rows(_receipt('gs-t18', drift=DRIFTS[kind]))
    unsealed = _receipt('gs-t18')
    unsealed['admission'] = {'policies': {}}
    with pytest.raises(PairingRefused, match='no sealed GoodSettler identity'):
        cli.check_goodsettler_rows(unsealed)
    reseated = _receipt('gs-t18')
    reseated['per_game'][1]['seats'] = reseated['per_game'][0]['seats']
    with pytest.raises(PairingRefused, match='seating differs'):
        cli.check_goodsettler_rows(reseated)


def _write_receipts(path, drift=None):
    path.mkdir(parents=True, exist_ok=True)
    for name in ('gs-t18', 'gs-ctl', 'gs-t17w'):
        (path / f'{name}.json').write_text(json.dumps(_receipt(name, drift=drift if name == 'gs-t18' else None)))


@pytest.mark.parametrize('kind', DRIFTS)
def test_verdict_pair_and_merge_refuse_a_drifted_goodsettler(kind, tmp_path, monkeypatch, capsys):
    """Codex HOLD on #479: one arm's GoodSettler runtime drifted; the (stubbed PASS) verdict, pairing and merge all
    refuse (rc 2) instead of evaluating it."""
    monkeypatch.setattr(cli, 'verdict', lambda config, receipts: {'verdict': 'PASS', 'n': len(receipts)})
    monkeypatch.setattr(cli, 'pair', lambda a, b: {'paired': True})
    monkeypatch.setattr(cli, 'merge', lambda rs: dict(rs[0], **{k: 0 for k in cli.SUMMARY_KEYS}))
    clean, bad = tmp_path / 'clean', tmp_path / 'bad'
    _write_receipts(clean)
    _write_receipts(bad, DRIFTS[kind])
    assert cli.main(['--verdict', str(CFG), str(clean)]) == 0
    capsys.readouterr()
    assert cli.main(['--verdict', str(CFG), str(bad)]) == 2
    assert 'GoodSettler' in capsys.readouterr().err
    assert cli.main(['--pair', str(clean / 'gs-t18.json'), str(clean / 'gs-ctl.json')]) == 0
    assert cli.main(['--pair', str(bad / 'gs-t18.json'), str(bad / 'gs-ctl.json')]) == 2
    assert cli.main(['--merge', str(tmp_path / 'merged'), str(bad)]) == 2
    assert not (tmp_path / 'merged').exists()


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c', 'value-t18'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def _bot(stem, i=0, s=173):
    return seat.make_planner(stem, random.Random(s * 17 + i + 1), 'float64', STACK)


@functools.lru_cache(maxsize=1)
def _states(s=173):
    """Native self-play of four t18 stacked planners: (game, seat) before each decision, to 140 actions-phase states."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], s)
    bots = [_bot(T18, i, s) for i in range(4)]
    states, actions = [], 0
    while game.winner is None and game.turn < 1000 and actions < 140:
        p = game.current
        states.append((copy.deepcopy(game), p))
        actions += game.phase == 'actions'
        game.apply(p, bots[p].choose(Observation.for_policy(game, p, bots[p]), p))
    return states


class _Counting:
    """The bot's own net with its logits calls counted."""

    def __init__(self, net):
        self.net, self.calls = net, 0

    def logits(self, rows):
        self.calls += 1
        return self.net.logits(rows)

    def __getattr__(self, name):
        return getattr(self.net, name)


def test_the_swapped_net_drives_placement_offers_and_answers():
    _local_weights()
    from catan_ai.observation import Observation
    from scripts import trade_answers_r15 as ta
    from scripts import value_heuristics_r16 as vh
    from scripts import value_placement as vp
    a, c = _bot(T18), _bot(T15C)
    assert a.net.meta['npz_sha256'] == seat.PINS[T18][1] and c.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert a.setup_net.meta['npz_sha256'] == c.setup_net.meta['npz_sha256']   # P1 placement net unchanged
    assert a.VALUE_ARM == 't18' and a.admission_identity()['value_arm'] == 't18'
    counting = a.net = _Counting(a.net)
    states = _states()

    def seen(fn, pick, limit):
        before, differs, n = counting.calls, False, 0
        for game, p in [x for x in states if pick(x[0], x[1], a)][:limit]:
            got = fn(a, Observation.for_policy(game, p, a), p)
            differs |= got != fn(c, Observation.for_policy(game, p, c), p)
            n += 1
        return n, counting.calls - before, differs

    # vplace: the end-of-setup rollout positions are scored by the swapped net
    n, calls, differs = seen(lambda b, v, p: vp.choose_setup(b, v, p)[1].get('scores'),
                             lambda g, p, b: g.phase in vp.SETUP, 4)
    assert n == 4 and calls > 0 and differs
    # TO: our offers are valued by the swapped net
    n, calls, _ = seen(vh.to_ranked, lambda g, p, b: g.phase == 'actions', 60)
    assert n >= 20 and calls > 0
    # TA: answers to an offer are valued by the swapped net (a #467 path, here on the stacked base)
    n, calls, _ = seen(ta.value_answer,
                       lambda g, p, b: ta.answer_options(Observation.for_policy(g, p, b)) is not None, 3)
    if n == 0:
        pytest.skip('no answerable offer in the first 140 actions-phase states')
    assert calls > 0
