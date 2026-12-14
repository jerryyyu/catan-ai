"""Release 15 candidate seat: the Release 14 seat (strict counted bridge + D1+D2) with the t15c value net (opt-in).

Equivalences (full arena games, every submitted action compared):
* the R15 seat with the served T12s bytes plays exactly as the Release 14 seat (``make_r14_seat``);
* the R15 seat with counting off plays exactly as ``ours:planner_hybrid_158k_d12`` with only ``self.net`` replaced by
  the pinned t15c export (the ``value_swap_seat`` construction, built by hand here);
* the seat counts strictly with 0 fallbacks, and the F-prod lineup (3 counted R14 seats) plays a healthy game.
Release 13 and Release 14 code paths are untouched (tests/test_r14_seat.py, tests/test_value_swap.py)."""
import functools
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex import decide_counted as dc  # noqa: E402
from tools.openhex.arena import AdmissionRefused  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

CONFIG = ROOT / 'experiments/r15-heldout.json'
T15C = 'checkpoints/value-t15c'
T12S = 'checkpoints/value_tiles_va_t12s'
R15 = f'{cli.SWAP_MODULE}make_r15_seat:{T15C}'
R15_T12S = f'{cli.SWAP_MODULE}make_r15_seat:{T12S}'
R14 = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
GAMES = [(172, 0), (306, 2)]
FIELD = ['native:random', 'native:random', 'native:random']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


def test_r15_seat_is_the_r14_policy_with_a_swapped_net():
    assert seat.FACTORY_BASES == {'make': seat.R13_BASE, 'make_r15_seat': seat.R14_BASE,
                                  'make_r15_fin_seat': seat.FIN_BASE}
    assert seat.R14_BASE == dc.R14_POLICY and seat.R13_BASE == 'planner_hybrid_158k'
    assert cli._swap_seat(R15) == (T15C, seat.R14_BASE)
    assert cli._swap_seat(f'{cli.SWAP_PREFIX}{T15C}') == (T15C, seat.R13_BASE)
    assert cli._swap_seat(R14) is None
    with pytest.raises(AdmissionRefused):
        cli._swap_seat(f'{cli.SWAP_MODULE}make_r16_seat:{T15C}')
    with pytest.raises(ValueError, match='unknown value-swap base'):
        seat._base('planner_hybrid_205', random.Random(0))
    with pytest.raises(ValueError, match='unpinned'):
        seat.make_r15_seat(client=None, color='red', seed=0, arg='checkpoints/u158')


def test_qualification_routes_the_r15_seat_to_its_base(monkeypatch):
    got = []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, s, g, d, base)) or ['t'])
    assert cli._traces(R15, 5, 1, 'float64') == ['t'] and got == [(T15C, 5, 1, 'float64', seat.R14_BASE)]
    built = []
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    cli._attested(R15)
    assert built == [(T15C, seat.R14_BASE)]
    config = {'matchups': [{'candidate': R15, 'opponents': [R14, CRL, 'ours:planner_hybrid_158k']}]}
    assert cli._swap_seats(config) == [R15]
    assert cli._ours_policies(config) == ['planner_hybrid_158k', 'planner_hybrid_158k_d12']


def _local_weights(*names):
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', *names):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def _play(monkeypatch, spec, field=FIELD, games=GAMES):
    """Every submitted (color, action) of the arena games in ``games`` with ``spec`` as candidate."""
    from tools.openhex import arena
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(s, rotation, [spec, *field], max_actions=1500)[0] for s, rotation in games]
    for row in rows:
        assert row['healthy'] and row['crash'] is None, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


def test_r15_planner_differs_from_r14_only_in_the_value_net():
    _local_weights('value-t15c')
    from catan_ai.bots import make_policy
    r14 = make_policy(dc.R14_POLICY, 7)
    r15 = seat.make_planner(T15C, random.Random(7), base=seat.R14_BASE)
    # devcard_planner.compose builds a fresh class per bot: same name, same MRO behind it
    assert type(r15).__name__ == type(r14).__name__ and type(r15).__mro__[1:] == type(r14).__mro__[1:]
    assert r15.cfg == r14.cfg and r15.cfg['max_penalty'] == .15
    assert r15.model is r14.model and r15.joint_sha256 == r14.joint_sha256 and r15.read_history is None
    assert r15.setup_net.meta['npz_sha256'] == r14.setup_net.meta['npz_sha256']
    assert r15.net.meta['npz_sha256'] == seat.PINS[T15C][1] != r14.net.meta['npz_sha256']
    assert r15.admission_identity()['value_arm'] == 't15c'


@needs_openhex
def test_r15_with_t12s_bytes_equals_the_r14_seat(monkeypatch):
    _local_weights()
    want, want_rows, _ = _play(monkeypatch, R14)
    got, got_rows, _ = _play(monkeypatch, R15_T12S)
    assert got_rows == want_rows
    assert got == want


@needs_openhex
def test_r15_counting_off_equals_d12_with_the_t15c_net(monkeypatch):
    _local_weights('value-t15c')
    from catan_ai.bots import DEVCARD
    from catan_ai.devcard_planner import make as make_devcard
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from tools.openhex import arena

    def by_hand(derived_seed):   # bots.make_policy(R14_POLICY) with only self.net replaced
        select_parameter_checkpoint()
        bot = make_devcard(DEVCARD[dc.R14_POLICY], random.Random(derived_seed))
        bot.net = seat.load_net(T15C)
        return bot
    with monkeypatch.context() as m:
        m.setattr(arena, '_diagnostic_factory', lambda policy: by_hand if policy == dc.R14_POLICY else None)
        want, want_rows, _ = _play(monkeypatch, f'ours:{dc.R14_POLICY}')
    monkeypatch.setattr(seat, 'make_r15_seat', functools.partial(seat.make_r15_seat, counting=False))
    got, got_rows, _ = _play(monkeypatch, R15)
    assert got_rows == want_rows
    assert got == want
    # and t15c really changes play against the Release 14 seat on the same games
    r14, _, _ = _play(monkeypatch, R14)
    assert r14 != got


@needs_openhex
def test_r15_seat_counts_strictly_and_plays_the_f_prod_lineup(monkeypatch):
    _local_weights('value-t15c')
    _, _, rows = _play(monkeypatch, R15)
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
    _play(monkeypatch, R15, field=[R14] * 3, games=GAMES[:1])   # F-prod: 3 counted R14 seats at one table


# ------------------------------------------------------------------------------------------------ config
def test_config_is_a_predeclared_r15_heldout():
    from catan_ai.power import family_pass_probability
    from tools.openhex.arena import parse_seat
    cfg = json.loads(CONFIG.read_text())
    assert cfg['status'] in ('predeclared', 'ready') and cfg['role'] == 'dev' and cfg['kind'] == 'openhex-arena'
    assert cfg['multiplicity'] == 1 and cfg['analysis'] == {'alpha': .05, 'variance_floor': .25}
    names = {x['name']: x for x in cfg['matchups']}
    for field, opp in (('crl', CRL), ('prod', R14)):
        arm, ctl = names[f'{field}-arm'], names[f'{field}-ctl']
        assert arm['opponents'] == ctl['opponents'] == [opp] * 3
        assert ctl['candidate'] == R14 and arm['candidate'] == R15
    assert (parse_seat(R15)['module'], parse_seat(R15)['factory']) == ('scripts.value_swap_seat', 'make_r15_seat')
    arts = {a['stem']: a for a in cfg['artifacts'].values()}
    assert seat.PINS[T15C][1:3] == (arts[T15C]['npz_sha256'], arts[T15C]['meta_sha256'])
    from catan_ai import hybrid_serving as hs
    assert hs.RELEASES[hs.PRIMARY][1:] == (arts['checkpoints/u158']['npz_sha256'],
                                           arts['checkpoints/u158']['meta_sha256'])
    assert cli._swap_seats(cfg) == [R15] and cli._ours_policies(cfg) == [dc.R14_POLICY]
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert gate['min_point'] == .015 and gate['min_lcb'] == 0 and gate['max_rejected'] == 0
    assert gate['max_p95_ms'] == 2000
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]
    rule = {'minimum_paired_win_lift': gate['min_point'], 'minimum_paired_lcb': gate['min_lcb']}
    prob, _, _ = family_pass_probability(gate['alternative'], gate['planning_sigma'], cfg['seeds'][1], rule,
                                         'paired_normal', 1, cfg['analysis']['variance_floor'], 1)
    assert prob >= cfg['power']['power'] and round(prob, 4) == cfg['power']['pass_probability_at_alternative']
    assert cfg['power']['alternative_effect'] == gate['alternative'] == .02 > gate['min_point']
    assert cfg['tiles_dtype'] == 'float32' and cfg['tiles_accel'] is True
    q, (lo, n) = cfg['tiles_qualification'], cfg['seeds']
    assert q['games'] >= 1 and not lo <= q['seed'] < lo + 4 * n


def test_config_seeds_are_fresh_in_this_tree():
    cfg = json.loads(CONFIG.read_text())
    lo, n = cfg['seeds']
    hi = max(lo + 4 * n - 1, cfg['tiles_qualification']['seed'] + cfg['tiles_qualification']['games'] - 1)
    out = subprocess.run([sys.executable, str(ROOT / 'scripts/check_seed_blocks.py'), str(lo), str(hi),
                          '--tree', str(ROOT), '--self', CONFIG.name], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
