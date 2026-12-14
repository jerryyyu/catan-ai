"""Prior-cap screen: opt-in seat (Release 14 with the prior cap raised from .15 to .30, optionally the policy-only
prior), its equivalence to Release 14 at cap .15, a pick-change fixture at cap .30 and the two predeclared configs.

The cap is ``cfg['max_penalty']`` of the picker dict the planner is constructed with (``joint_rank.adjust``); the seat
passes its own copy, so no pinned file changes (``hybrid_serving.PICKER`` and DEPENDENCIES are asserted unchanged)."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import prior_cap_seat as pc  # noqa: E402
from tools.openhex import decide_counted as dc  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

PO = 'checkpoints/prior-policy-only'
R14 = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
ARMS = {'prior-cap-158k-dev': 'checkpoints/u158', 'prior-cap-po-dev': PO}
GAMES = [(172, 0), (306, 2)]
FIELD = ['native:random', 'native:random', 'native:random']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


def test_cap_is_an_opt_in_copy_of_the_release_picker():
    from catan_ai import hybrid_serving as hs
    assert hs.PICKER == dict(width=4, depth=5, prior_weight=.05, max_penalty=.15)
    assert pc.CAP == .30 and pc.picker(.30) == {**hs.PICKER, 'max_penalty': .30} and hs.PICKER['max_penalty'] == .15
    assert pc.R13_STEM == f'checkpoints/{hs.RELEASES[hs.PRIMARY][0]}'
    assert 'scripts/prior_cap_seat.py' not in hs.DEPENDENCIES
    for name, digest in hs.DEPENDENCIES.items():   # no pinned file edited
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_pins_refuse_unpinned_and_changed_bytes(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='unpinned'):
        pc.verified_bytes('checkpoints/prior-d900')
    raw = b'not an npz'
    digest = hashlib.sha256(raw).hexdigest()
    meta = json.dumps({'npz_sha256': digest, 'width': 64}).encode()
    (tmp_path / 'checkpoints').mkdir()
    (tmp_path / 'checkpoints/p.npz').write_bytes(raw + b'!')
    (tmp_path / 'checkpoints/p.meta.json').write_bytes(meta)
    monkeypatch.setattr(pc, 'ROOT', tmp_path)
    monkeypatch.setattr(pc, 'PINS', {'checkpoints/p': (digest, hashlib.sha256(meta).hexdigest())})
    with pytest.raises(ValueError, match='mismatch'):
        pc.verified_bytes('checkpoints/p')


def test_policy_only_meta_is_the_prior_swap_pin():
    meta = (ROOT / f'{PO}.meta.json').read_bytes()
    assert hashlib.sha256(meta).hexdigest() == pc.PINS[PO][1] and json.loads(meta)['npz_sha256'] == pc.PINS[PO][0]


def _local_weights(*names):
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', *names):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_planners_differ_from_r14_only_in_cap_and_prior():
    _local_weights('prior-policy-only')
    from catan_ai.bots import make_policy
    r14 = make_policy(dc.R14_POLICY, 7)
    same = pc.make_planner('checkpoints/u158', random.Random(7), cap=.15)
    arm_a = pc.make_planner('checkpoints/u158', random.Random(7))
    arm_b = pc.make_planner(PO, random.Random(7))
    for bot in (same, arm_a, arm_b):   # devcard_planner.compose builds a fresh class per bot
        assert type(bot).__name__ == type(r14).__name__ and type(bot).__mro__[1:] == type(r14).__mro__[1:]
        assert bot.net.meta['npz_sha256'] == r14.net.meta['npz_sha256'] and bot.read_history is None
        assert bot.setup_net.meta['npz_sha256'] == r14.setup_net.meta['npz_sha256']
    assert same.cfg == r14.cfg and same.model is r14.model and same.joint_sha256 == r14.joint_sha256
    assert arm_a.cfg == {**r14.cfg, 'max_penalty': .30} and arm_a.model is r14.model
    assert arm_b.cfg == arm_a.cfg and arm_b.model is not r14.model and arm_b.joint_sha256 == pc.PINS[PO][0]


def _play(monkeypatch, spec, field=FIELD):
    from tools.openhex import arena
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(s, rotation, [spec, *field], max_actions=1500)[0] for s, rotation in GAMES]
    for row in rows:
        assert row['healthy'] and row['crash'] is None, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


@needs_openhex
def test_cap_015_with_158k_equals_the_r14_seat(monkeypatch):
    _local_weights()
    want, want_rows, _ = _play(monkeypatch, R14)
    monkeypatch.setattr(pc, 'CAP', .15)
    got, got_rows, rows = _play(monkeypatch, 'plugin:scripts.prior_cap_seat:make:checkpoints/u158')
    assert got_rows == want_rows
    assert got == want
    for row in rows:   # strict counting, as the Release 14 seat
        assert row['reply_fallbacks'][row['candidate_position']] == 0


@needs_openhex
def test_cap_030_seats_count_strictly_and_po_plays_differently(monkeypatch):
    _local_weights('prior-policy-only')
    r14, _, _ = _play(monkeypatch, R14)
    for stem in ARMS.values():
        got, _, rows = _play(monkeypatch, f'plugin:scripts.prior_cap_seat:make:{stem}')
        # the policy-only prior changes play here; cap .30 alone changes ~1% of plan picks (fixture below) and
        # may leave two short games identical
        assert got != r14 or stem != PO
        for row in rows:
            counted = row['diagnostics'][row['candidate_position']]
            assert counted and all('events' in d['card_counting'] for d in counted)
            assert row['reply_fallbacks'][row['candidate_position']] == 0


def test_cap_030_changes_plan_picks_on_a_fixture(monkeypatch):
    """Native fixture: Release 14 (cap .15) plays; at every prior-adjusted plan pick with 2+ candidates, re-pick the
    identical scored list under cap .30 (the base picker's first strict max). The change rate is > 0 and small."""
    _local_weights()
    from scripts import joint_rank as jr
    from catan_ai.engine import Game
    from catan_ai.observation import Observation

    def first_max(scored):
        best, pick = -float('inf'), None
        for seq, value, _ in scored:
            if value > best:
                best, pick = value, seq
        return pick
    seen = {'picks': 0, 'changed': 0}
    adjust = jr.adjust

    def probe(scored, moves, scores, cfg):
        out = adjust(scored, moves, scores, cfg)
        if len(scored) > 1:
            seen['picks'] += 1
            seen['changed'] += first_max(adjust(scored, moves, scores, {**cfg, 'max_penalty': .30})) != first_max(out)
        return out
    monkeypatch.setattr(jr, 'adjust', probe)
    game = Game.new(list('abcd'), 31)
    bots = [pc.make_planner('checkpoints/u158', random.Random(40 + i), cap=.15) for i in range(4)]
    for _ in range(600):
        if game.winner is not None:
            break
        actor = game.current
        game.apply(actor, bots[actor].choose(Observation.for_policy(game, actor, bots[actor]), actor))
    rate = seen['changed'] / seen['picks']
    print(f"cap .30 changes {seen['changed']}/{seen['picks']} plan picks ({rate:.1%})")
    assert seen['picks'] >= 30 and 0 < rate < .5


# ------------------------------------------------------------------------------------------------ qualification
def _config(name):
    return json.loads((ROOT / f'experiments/{name}.json').read_text())


def test_qualification_routes_the_prior_cap_seat(monkeypatch):
    from scripts import openhex_arena as cli
    from tools.openhex.arena import AdmissionRefused
    spec = f'{cli.PRIOR_CAP_PREFIX}{PO}'
    assert cli._prior_cap_seat(spec) == PO and cli._prior_cap_seat(R14) is None and cli._swap_seat(spec) is None
    with pytest.raises(AdmissionRefused, match='unknown prior-cap seat'):
        cli._prior_cap_seat(f'{cli.PRIOR_CAP_MODULE}make_r15_seat:{PO}')
    got, built = [], []
    monkeypatch.setattr(pc, 'traces', lambda stem, s, g, d: got.append((stem, s, g, d)) or ['t'])
    monkeypatch.setattr(pc, 'make_planner', lambda stem, rng, cap=None, dtype=None: built.append((stem, cap, dtype)))
    assert cli._traces(spec, 5, 1, 'float32') == ['t'] and got == [(PO, 5, 1, 'float32')]
    cli._attested(spec)
    assert built == [(PO, None, None)]   # cap .30 under the bound (attesting) dtype


@pytest.mark.parametrize('name', sorted(ARMS))
def test_both_declarations_qualify_the_candidate(name):
    from scripts import openhex_arena as cli
    cfg = _config(name)
    spec = f'{cli.PRIOR_CAP_PREFIX}{ARMS[name]}'
    assert cli._ours_policies(cfg) == [dc.R14_POLICY] and cli._plugin_seats(cfg) == [spec]


class _Net:
    dtype_name, _native_engine = 'float32', object()


class _Bot:
    net = setup_net = _Net()


@pytest.mark.parametrize('name', sorted(ARMS))
def test_a_candidate_only_float32_trace_diff_refuses_admission(name, monkeypatch):
    from catan_ai import arena_tiles as at
    from scripts import openhex_arena as cli
    from tools.openhex.arena import AdmissionRefused
    cfg, spec = _config(name), f'{cli.PRIOR_CAP_PREFIX}{ARMS[name]}'
    monkeypatch.setattr(cli, '_accel_binary', lambda: {'tiles_binary': 'x.so', 'tiles_binary_sha256': 'f' * 64})
    monkeypatch.setattr('catan_ai.bots.make_policy', lambda policy, seed: _Bot())
    monkeypatch.setattr(pc, 'make_planner', lambda stem, rng, cap=None, dtype=None: _Bot())
    q = cfg['tiles_qualification']

    def trace(diff):
        def run(policy, seed, games, dtype):
            return [f'{policy}-{s}-{dtype if diff and policy == spec and s == seed + 1 else ""}'
                    for s in range(seed, seed + games)]
        return run

    env = {'CATAN_TILES_ACCEL': '1'}
    record = cli.bind_tiles(cfg, environ=env, trace=trace(False))   # the matched control: identical traces admit
    assert set(record['qualification']) == {dc.R14_POLICY, spec}
    assert record['identities'] == {dc.R14_POLICY: at.ACCEL_IDENTITY, spec: at.ACCEL_IDENTITY}
    env = {'CATAN_TILES_ACCEL': '1'}
    with pytest.raises(AdmissionRefused, match=f'{spec}: float32 Accelerate traces differ .* \\[{q["seed"] + 1}\\]'):
        cli.bind_tiles(cfg, environ=env, trace=trace(True))
    assert at.ENV not in env


# ------------------------------------------------------------------------------------------------ configs
@pytest.mark.parametrize('name', sorted(ARMS))
def test_configs_are_predeclared_prior_cap_screens(name):
    from catan_ai import hybrid_serving as hs
    from catan_ai.power import family_pass_probability
    from tools.openhex.arena import parse_seat
    cfg = json.loads((ROOT / f'experiments/{name}.json').read_text())
    spec = f'plugin:scripts.prior_cap_seat:make:{ARMS[name]}'
    assert cfg['status'] in ('predeclared', 'ready') and cfg['role'] == 'dev' and cfg['kind'] == 'openhex-arena'
    assert cfg['multiplicity'] == 2 and cfg['analysis'] == {'alpha': .025, 'variance_floor': .25}
    assert sorted(cfg['family']['siblings']) == sorted(ARMS)
    names = {x['name']: x for x in cfg['matchups']}
    for field, opp in (('crl', CRL), ('prod', R14)):
        arm, ctl = names[f'{field}-arm'], names[f'{field}-ctl']
        assert arm['opponents'] == ctl['opponents'] == [opp] * 3
        assert ctl['candidate'] == R14 and arm['candidate'] == spec
    assert (parse_seat(spec)['module'], parse_seat(spec)['factory']) == ('scripts.prior_cap_seat', 'make')
    arts = {a['stem']: a for a in cfg['artifacts'].values()}
    assert (arts['checkpoints/u158']['npz_sha256'], arts['checkpoints/u158']['meta_sha256']) == hs.RELEASES[hs.PRIMARY][1:]
    if ARMS[name] == PO:
        assert (arts[PO]['npz_sha256'], arts[PO]['meta_sha256']) == pc.PINS[PO]
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert gate['min_point'] == .015 and gate['min_lcb'] == 0 and gate['max_rejected'] == 0 and gate['max_p95_ms'] == 2000
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]
    rule = {'minimum_paired_win_lift': gate['min_point'], 'minimum_paired_lcb': gate['min_lcb']}
    prob, _, _ = family_pass_probability(gate['alternative'], gate['planning_sigma'], cfg['seeds'][1], rule,
                                         'paired_normal', 1, .25, 2)
    assert prob >= cfg['power']['power'] and round(prob, 4) == cfg['power']['pass_probability_at_alternative']
    assert cfg['tiles_dtype'] == 'float32' and cfg['tiles_accel'] is True
    q, (lo, n) = cfg['tiles_qualification'], cfg['seeds']
    assert q['games'] >= 1 and not lo <= q['seed'] < lo + 4 * n
    lo_hi = max(lo + 4 * n - 1, q['seed'] + q['games'] - 1)
    out = subprocess.run([sys.executable, str(ROOT / 'scripts/check_seed_blocks.py'), str(lo), str(lo_hi),
                          '--tree', str(ROOT), '--self', f'{name}.json'], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_sibling_seed_blocks_are_disjoint():
    blocks = []
    for name in ARMS:
        cfg = json.loads((ROOT / f'experiments/{name}.json').read_text())
        lo, n = cfg['seeds']
        q = cfg['tiles_qualification']
        blocks.append((lo, max(lo + 4 * n, q['seed'] + q['games']) - 1))
    (a0, a1), (b0, b1) = sorted(blocks)
    assert a1 < b0


