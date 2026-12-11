"""OpenHex ladder-bot clones (tools/openhex/clone.py, scripts/openhex_clone_data.py): decision extraction on the
fixture replays, the legal set, the hidden-information boundary, the arena plugin and determinism.

Fixtures are the three replays of ``tests/fixtures/openhex/archive`` (no daddy-o 0.8/0.9 seat, so every seat's bot
is the extraction pool). Tests that fold or play skip without ``runs/external/openhex`` (scripts/openhex_build.py);
tests that featurize need NumPy and the local T9 weights (``checkpoints/value_tiles_va_t9.npz``, never committed).
"""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts', ROOT / 'src'):
    sys.path.insert(0, str(p))

from tools.openhex import clone  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

ARCHIVE = ROOT / 'tests' / 'fixtures' / 'openhex' / 'archive'
IDS = sorted(p.stem for p in (ARCHIVE / 'replays').glob('*.json'))
HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_T9 = Path(f'{clone.T9_STEM}.npz').exists()
needs_fold = pytest.mark.skipif(not HAVE_REFERENCE, reason='runs/external/openhex absent (scripts/openhex_build.py)')
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_T9), reason='needs numpy and checkpoints/value_tiles_va_t9.npz')
EXPECTED_UNMAPPED = {'counter_offer', 'withdraw_trade_answer', 'offer_outside_candidate_shapes',
                     'offer_repeated_this_turn', 'offer_over_per_turn_cap'}


def replay(gid):
    return json.loads((ARCHIVE / 'replays' / f'{gid}.json').read_text())


# ------------------------------------------------------------------------------------------------- pure helpers
def test_discard_sets_enumerate_every_multiset_once():
    from catan_ai.engine import Resource
    hand = {Resource.BRICK: 3, Resource.LUMBER: 0, Resource.WOOL: 2, Resource.GRAIN: 1, Resource.ORE: 4}
    sets = clone.discard_sets(hand, 4)
    keys = {json.dumps(sorted((r.value, k) for r, k in s.items())) for s in sets}
    assert len(keys) == len(sets)
    assert all(sum(s.values()) == 4 and all(k <= hand[r] for r, k in s.items()) for s in sets)
    brute = sum(1 for b in range(4) for w in range(3) for g in range(2) for o in range(5) if b + w + g + o == 4)
    assert len(sets) == brute


def test_offer_key_is_order_and_type_free():
    from catan_ai.engine import Resource
    a = clone.offer_key({Resource.ORE: 1, Resource.BRICK: 1}, {Resource.WOOL: 1})
    b = clone.offer_key({'brick': 1, 'ore': 1}, {'wool': 1})
    assert a == b


# ------------------------------------------------------------------------------------------------- extraction
def extract(gid, featurizer, hook=None, t9=False):
    import openhex_clone_data as ocd
    rep = replay(gid)
    pool = {p['name'] for p in rep['players']}
    ex = ocd.GameExtractor(rep, pool, 3, featurizer, t9)
    if hook is not None:
        real = featurizer.build

        def build(decision, obs, seat, **kw):
            cands = real(decision, obs, seat, **kw)
            hook(decision, obs, seat, kw, cands)
            return cands
        featurizer.build = build
    try:
        ocd.fold_steps(rep, ex.on_action)
    finally:
        featurizer.__dict__.pop('build', None)
    return rep, ex


@pytest.fixture(scope='module')
def featurizer():
    if not (HAVE_NUMPY and HAVE_T9):
        pytest.skip('needs numpy and the T9 weights')
    return clone.Featurizer()


@needs_fold
@needs_model
@pytest.mark.parametrize('gid', IDS)
def test_extraction_reproduces_the_logged_decisions(gid, featurizer):
    rep, ex = extract(gid, featurizer)
    assert set(ex.unmapped) <= EXPECTED_UNMAPPED, ex.unmapped
    ev = Counter(e['type'] for e in rep['events'])
    got = Counter(d['decision'] for d in ex.decisions)
    assert got['setup_settlement'] == ev['setupSettlementPlaced']
    assert got['setup_road'] == ev['setupRoadPlaced']
    assert got['steal'] == ev['resourceStolen'] + ev['nothingToSteal']
    assert got['robber'] == ev['robberMoved'] + sum(1 for e in rep['events'] if e['type'] == 'knightPlayed' and e.get('location'))
    assert got['discard'] == ev['resourcesDiscarded']
    assert got['free_roads'] == ev['freeRoadPlaced']
    counter = {e['tradeId'] for e in rep['events'] if e['type'] == 'tradeProposed' and e.get('counterTo')}
    taken = sum(1 for e in rep['events'] if e['type'] == 'tradeExecuted' and e['tradeId'] in counter)
    assert got['trade_response'] == ev['tradeAccepted'] + ev['tradeRejected'] + taken
    offers = sum(1 for e in rep['events'] if e['type'] == 'tradeProposed' and not e.get('counterTo'))
    assert ex.offers['seen'] == offers and ex.offers['covered'] + ex.unmapped.get('offer_outside_candidate_shapes', 0) \
        + ex.unmapped.get('offer_repeated_this_turn', 0) + ex.unmapped.get('offer_over_per_turn_cap', 0) == offers
    for d in ex.decisions:
        assert 0 <= d['chosen'] < len(d['cands'])
        assert all(len(c.f) == clone.FW for c in d['cands'])


@needs_fold
@needs_model
def test_the_chosen_action_is_in_the_openhex_allowed_set(featurizer):
    from tools.openhex.decide import normalized
    seen = []

    def hook(decision, obs, seat, kw, cands):
        allowed = [normalized(a) for a in obs.actions]
        for c in cands:
            if c.head in ('after', 'steal', 'response'):
                assert normalized(c.action) in allowed
        seen.append((decision, len(cands)))
    for gid in IDS:
        _, ex = extract(gid, featurizer, hook)
        for d in ex.decisions:
            c = d['cands'][d['chosen']]
            if c.head == 'offer':      # a proposal: the hand holds what it gives
                assert c.action['type'] == 'offer_trade'
            elif c.head == 'discard':
                assert sum(c.action['resources'].values()) > 0
    assert {d for d, _ in seen} >= {'setup_settlement', 'setup_road', 'roll', 'actions', 'robber', 'steal',
                                    'discard', 'trade_response', 'offer_settle', 'free_roads'}


@needs_fold
@needs_model
def test_features_never_see_hidden_cards(featurizer):
    """Scrambling every opponent's hand (sizes kept) in the unfiltered state leaves every candidate row equal."""
    import openhex_clone_data as ocd
    import openhex_replay_rows as ohr
    from openhex.json_codec import to_json
    from dataclasses import replace
    from tools.openhex.decide import openhex_allowed
    from tools.openhex.state import reconstruct
    rep = replay(IDS[1])
    board = ohr.static_board(rep)
    states = []
    ocd.fold_steps(rep, lambda s, a: states.append(to_json(s)) if a.type == 'endTurn' and len(states) < 40 else None)
    checked = 0
    for state in states[5::7]:
        me = state['currentPlayer']
        scrambled = copy.deepcopy(state)
        for p in scrambled['players']:
            if p['color'] != me and sum(p['hand'].values()) >= 2:
                total = sum(p['hand'].values())
                p['hand'] = {'ore': total} if p['hand'].get('ore', 0) != total else {'wood': total}
                p['devCards'] = {'monopoly': sum((p.get('devCards') or {}).values())}
        rows = []
        for s in (state, scrambled):
            game, obs, ctx = reconstruct(ohr.seat_view(s, me), me, board, decision='actions')
            obs = replace(obs, actions=openhex_allowed(obs, ctx, game))
            cands = featurizer.build('actions', obs, ctx['seat'], made=[], max_offers=3)
            rows.append([(c.action, c.head, None if c.x is None else list(c.x), c.f) for c in cands])
        assert rows[0] == rows[1]
        checked += 1
    assert checked >= 3


# ------------------------------------------------------------------------------------------------- plugin
@pytest.fixture(scope='module')
def checkpoint(tmp_path_factory):
    """A clone checkpoint with T9's net and hand-set heads (offers, confirms and accepts all exercised)."""
    if not (HAVE_NUMPY and HAVE_T9 and HAVE_REFERENCE):
        pytest.skip('needs numpy, the T9 weights and the reference engine')
    import numpy as np
    with np.load(f'{clone.T9_STEM}.npz') as z:
        tiles = {k: z[k] for k in z.files}
    heads = {h: np.zeros(clone.FW) for h in clone.HEADS}
    heads['offer'][19] = 4.0       # offer bias: propose up to the per-turn cap
    heads['settle'][1] = 1.0       # confirm when someone accepts
    heads['response'][0] = 1.0     # accept trades T9 rates as gains
    stem = tmp_path_factory.mktemp('clone') / 'clone'
    clone.write_checkpoint(stem, tiles, heads, {'clone': 'fixture', 'bots': [], 'max_offers_per_turn': 3,
                                                'temperature': 0})
    return stem


class RecordingClient:
    """A LocalClient wrapper that records which client methods the plugin uses."""

    def __init__(self, inner, calls):
        self.inner, self.calls = inner, calls

    def __getattr__(self, name):
        self.calls.add(name)
        return getattr(self.inner, name)


@needs_fold
@needs_model
def test_plugin_plays_a_full_arena_game_with_zero_rejections(checkpoint):
    from tools.openhex import arena
    spec = f'plugin:tools.openhex.clone:make:{checkpoint}'
    row, _ = arena.play_game(11, 1, [spec, 'native:random', 'native:random', 'native:random'], max_actions=5000)
    assert row['crash'] is None and not row['truncated']
    assert sum(row['rejected']) == 0 and sum(row['bridge_errors']) == 0 and row['audit_failures'] == 0
    assert row['healthy']


@needs_fold
@needs_model
def test_plugin_reads_only_its_client_and_offers_settle(checkpoint):
    from tools.openhex.client import LocalTable
    from tools.openhex.arena import NativeRandomBot
    table = LocalTable(5, max_actions=1500)
    calls = set()
    colors = table.colors
    seat = clone.make(client=RecordingClient(table.client(colors[0]), calls), color=colors[0], seed=3,
                      arg=str(checkpoint))
    table.seats[colors[0]] = seat
    for k, c in enumerate(colors[1:]):
        table.seats[c] = NativeRandomBot(table, c, 100 + k)
    table.play()
    assert calls <= {'get_state', 'get_board', 'submit_action', 'sleep', 'action_log'}
    assert seat.stats['rejected'] == 0 and seat.stats.get('errors', 0) == 0
    assert seat.stats['offers'] > 0
    assert seat.stats['offers_confirmed'] + seat.stats['offers_cancelled'] + seat.stats['offers_closed'] == seat.stats['offers']
    assert seat.stats['answers'] > 0


@needs_fold
@needs_model
def test_plugin_is_deterministic(checkpoint):
    from tools.openhex import arena
    spec = f'plugin:tools.openhex.clone:make:{checkpoint}'
    specs = [spec, spec, 'native:random', 'native:random']
    a, _ = arena.play_game(23, 2, specs, max_actions=600)
    b, _ = arena.play_game(23, 2, specs, max_actions=600)
    keys = ('winner_position', 'vp', 'turns', 'actions', 'rejected', 'truncated')
    assert {k: a[k] for k in keys} == {k: b[k] for k in keys}
    assert sum(a['rejected']) == 0


@needs_model
def test_checkpoint_refuses_tampering(checkpoint, tmp_path):
    import shutil
    stem = tmp_path / 'c'
    shutil.copy(f'{checkpoint}.npz', f'{stem}.npz')
    meta = json.loads(Path(f'{checkpoint}.meta.json').read_text())
    meta['npz_sha256'] = '0' * 64
    Path(f'{stem}.meta.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        clone.CloneModel(stem)


# ------------------------------------------------------------------------------------------------- trainer admission
def clone_fixture_cfg():
    """openhex-clone-v1 with its selection recomputed for the fixture archive and a fixture pool (daddy-o-lite sits
    in every fixture game; sha256 puts 4663555a74684eee in the test split at the declared threshold)."""
    import openhex_replay_rows as ohr
    cfg = json.loads((ROOT / 'experiments' / 'openhex-clone-v1.json').read_text())
    cfg.pop('receipt', None)
    sel = ohr.select(ARCHIVE, cfg)
    cfg['roots'][0].update(games=len(sel['ids']), game_ids_sha256=sel['game_ids_sha256'],
                           test_ids_sha256=sel['test_ids_sha256'])
    cfg['split'] = sel['split']
    cfg['clones'] = {'fixture': {'bots': ['daddy-o-lite'], 'max_offers_per_turn': 3}}
    return cfg


@pytest.fixture(scope='module')
def data_run(tmp_path_factory):
    if not (HAVE_NUMPY and HAVE_T9 and HAVE_REFERENCE):
        pytest.skip('needs numpy, the T9 weights and the reference engine')
    import openhex_clone_data as ocd
    cfg = clone_fixture_cfg()
    root = tmp_path_factory.mktemp('clone-data') / 'run'
    done = ocd.run(ARCHIVE, cfg, 'fixture', root, workers=1, log=lambda *_: None)
    assert done['games'] == 3 and len(done['test_indices']) == 1 and not done['skipped_games']
    return cfg, root


def tampered(data_run, tmp_path, edit):
    """A copy of the fixture run with ``edit(done, root)`` applied to its manifest/files."""
    import shutil
    cfg, root = data_run
    copy_root = tmp_path / 'run'
    shutil.copytree(root, copy_root)
    done = json.loads((copy_root / 'DONE.json').read_text())
    edit(done, copy_root)
    (copy_root / 'DONE.json').write_text(json.dumps(done))
    return cfg, copy_root


def admit(cfg, root):
    import openhex_clone_train as oct_
    return oct_.Data(root, cfg, 'fixture', ARCHIVE)


@needs_fold
@needs_model
def test_trainer_admits_the_untouched_run_with_the_pinned_split(data_run):
    import numpy as np
    import openhex_replay_rows as ohr
    cfg, root = data_run
    data = admit(cfg, root)
    done = json.loads((root / 'DONE.json').read_text())
    ids = {int(k): v for k, v in done['game_ids'].items()}
    assert data.test_games == {i for i, g in ids.items() if ohr.is_test(g, cfg['openhex']['test_first_byte_below'])}
    fit, val, test, _, _ = data.split()
    assert set(data.game[test].tolist()) == data.test_games
    assert not set(data.game[np.concatenate([fit, val])].tolist()) & data.test_games



@needs_fold
@needs_model
@pytest.mark.parametrize('name, edit', [
    ('test membership emptied', lambda d, r: d.update(test_indices=[])),
    ('test membership moved', lambda d, r: d.update(test_indices=[min(int(k) for k in d['game_files'])])),
    ('game id reassigned', lambda d, r: d['game_ids'].update({k: d['game_ids'][j] for k, j in
                                                              zip(sorted(d['game_ids']), sorted(d['game_ids'])[::-1])})),
    ('missing shard', lambda d, r: (d['game_files'].pop(sorted(d['game_files'])[0]),
                                    d.update(test_indices=[i for i in d['test_indices']
                                                           if str(i) in d['game_files']]))),
    ('missing shard file listed as skipped', lambda d, r: d['skipped_games'].update(
        {d['game_ids'][sorted(d['game_files'])[0]]: 'claimed'})),
    ('digest mismatch', lambda d, r: d.update(arrays_sha256='0' * 64)),
    ('array swapped with its manifest hash', lambda d, r: (
        __import__('shutil').copy(r / 'games' / f'{d["test_indices"][0]}.npz',
                                  r / 'games' / f'{sorted(int(k) for k in d["game_files"])[0]}.npz'),
        d['game_files'].update({str(sorted(int(k) for k in d['game_files'])[0]):
                                d['game_files'][str(d['test_indices'][0])]}))),
])
def test_trainer_refuses_a_tampered_run(data_run, tmp_path, name, edit):
    cfg, root = tampered(data_run, tmp_path, edit)
    with pytest.raises(ValueError):
        admit(cfg, root)
