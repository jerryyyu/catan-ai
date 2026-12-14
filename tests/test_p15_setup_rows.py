"""P15 setup rows rebuilt from direct_shards move records (scripts/setup_rows_from_records.py; experiments/p15.json)."""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from catan_ai.experiments import source_files  # noqa: E402
from catan_ai.parameter_planner import DEFAULT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import _worker_env  # noqa: E402
import direct_shards  # noqa: E402
import setup_rows_from_records as srr  # noqa: E402
import train_value_v2  # noqa: E402
import value_arms  # noqa: E402

POLICY = 'planner_offer_accept'


@pytest.fixture
def temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


class _InProcessPool:
    def __init__(self, n):
        self.n = n

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, jobs, chunksize=1):
        return [fn(j) for j in jobs]


@pytest.fixture
def in_process(monkeypatch):
    monkeypatch.setattr(_worker_env, 'Pool', _InProcessPool)


def _produce(tmp_path, cfg, name):
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(cfg))
    out = tmp_path / 'runs' / name
    out.parent.mkdir(exist_ok=True)
    direct_shards.main(['--config', str(path), '--output', str(out), '--workers', '1'])
    return out


def _forbid_choose(monkeypatch):
    from catan_ai import bots
    real = bots.make_policy

    def no_choose(name, rng=None):
        bot = real(name, rng)

        def refuse(*_):
            raise AssertionError('setup rebuild called the policy')
        bot.choose = refuse
        return bot
    monkeypatch.setattr(bots, 'make_policy', no_choose)


SOURCE = {'policy': POLICY, 'max_turns': 1000, 'point': 'end_turn', 'stride': 3, 'shard_games': 2,
          'split': {'train': [210, 4], 'test': [214, 2]}}


def _declaration(tmp_path, src, **over):
    cfg = {'name': 'setup-test', 'roots': [{'root': src.name, 'done_sha256': train_value_v2.file_sha256(src / 'DONE.json')}],
           'policy': POLICY, 'point': 'setup', 'stride': 1, 'max_turns': 1000, 'shard_games': 2,
           'split': SOURCE['split'], **over}
    path = tmp_path / 'setup-test.json'
    path.write_text(json.dumps(cfg))
    return path, cfg


def test_setup_rows_equal_the_producer_and_rebuild_bit_exactly(tmp_path, monkeypatch, temp_checkpoint, in_process):
    src = _produce(tmp_path, SOURCE, 'source')                       # end_turn root with move records
    ref = _produce(tmp_path, {**SOURCE, 'point': 'setup', 'stride': 1}, 'reference')  # same games, setup rows live
    path, cfg = _declaration(tmp_path, src)
    _forbid_choose(monkeypatch)
    out = tmp_path / 'runs' / 'setup-out'
    srr.main(['--config', str(path), '--runs', str(tmp_path / 'runs'), '--output', str(out), '--workers', '1'])
    for split in cfg['split']:
        got, want = train_value_v2.shards(out, split), train_value_v2.shards(ref, split)
        for key in ('x', 'y', 'game'):
            assert got[key].tobytes() == want[key].tobytes(), (split, key)
        assert len(got['y']) == 8 * cfg['split'][split][1]
    for record in direct_shards.read_action_records(src / 'train-0000.actions.jsonl.gz'):
        fast = srr.setup_rows(record, POLICY, 1000)
        slow = direct_shards.rebuild_rows(record, POLICY, 'setup', 1, 1000)
        assert [x.tobytes() for x in np.asarray(fast[0], np.float16)] == \
            [x.tobytes() for x in np.asarray(slow[0], np.float16)]
        assert fast[1:] == slow[1:]
    done = json.loads((out / 'DONE.json').read_text())
    assert done['source_done_sha256'] == cfg['roots'][0]['done_sha256']
    assert {k: done['config'][k] for k in train_value_v2.DATA_KEYS} == {k: cfg[k] for k in train_value_v2.DATA_KEYS}


def test_setup_rows_refuse_a_mismatched_source(tmp_path, temp_checkpoint, in_process):
    src = _produce(tmp_path, SOURCE, 'source')
    runs = str(tmp_path / 'runs')
    bad_seal, _ = _declaration(tmp_path, src)
    cfg = json.loads(bad_seal.read_text())
    cfg['roots'][0]['done_sha256'] = '0' * 64
    bad_seal.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='not the declared seal'):
        srr.main(['--config', str(bad_seal), '--runs', runs, '--output', str(tmp_path / 'o1')])
    bad_split, _ = _declaration(tmp_path, src, split={'train': [210, 6]})
    with pytest.raises(ValueError, match='differs from the source'):
        srr.main(['--config', str(bad_split), '--runs', runs, '--output', str(tmp_path / 'o2')])
    bad_policy, _ = _declaration(tmp_path, src, policy='planner_pv2')
    with pytest.raises(ValueError, match='policy/tiles_dtype'):
        srr.main(['--config', str(bad_policy), '--runs', runs, '--output', str(tmp_path / 'o3')])


def test_tampered_record_fails(tmp_path, temp_checkpoint, in_process):
    src = _produce(tmp_path, SOURCE, 'source')
    record = direct_shards.read_action_records(src / 'train-0000.actions.jsonl.gz')[0]
    short = {**record, 'actions': record['actions'][:-1]}
    with pytest.raises(ValueError, match='does not end where the game did'):
        srr.setup_rows(short, POLICY, 1000)
    with pytest.raises(ValueError, match='does not end where the game did'):
        srr.setup_rows({**record, 'winner': (record['winner'] + 1) % 4}, POLICY, 1000)


def _convert_after(tmp_path, edit):
    src = _produce(tmp_path, SOURCE, 'source')
    path, _ = _declaration(tmp_path, src)
    sidecar_path = src / 'train-0000.json'
    sidecar = json.loads(sidecar_path.read_text())
    edit(sidecar['outcomes'])
    sidecar_path.write_text(json.dumps(sidecar))  # the sealed DONE.json is left untouched
    out = tmp_path / 'runs' / 'setup-out'
    return out, ['--config', str(path), '--runs', str(tmp_path / 'runs'), '--output', str(out), '--workers', '1']


def test_missing_outcome_fails_closed(tmp_path, temp_checkpoint, in_process):
    out, argv = _convert_after(tmp_path, lambda outcomes: outcomes.pop('210'))
    with pytest.raises(ValueError, match='do not cover exactly the declared seeds'):
        srr.main(argv)
    assert not (out / 'DONE.json').exists()


def test_tampered_outcome_fails_the_sealed_sha(tmp_path, temp_checkpoint, in_process):
    def tamper(outcomes):
        outcomes['210']['turns'] += 1
    out, argv = _convert_after(tmp_path, tamper)
    with pytest.raises(ValueError, match='not the sealed shard_outcomes_sha256'):
        srr.main(argv)
    assert not (out / 'DONE.json').exists()


def test_p15_declaration_binds_its_roots():
    cfg = json.loads((ROOT / 'experiments' / 'p15.json').read_text())
    p1 = json.loads((ROOT / 'experiments' / 'placement-value.json').read_text())
    assert cfg['common'] == p1['common']
    assert cfg['selection'] == p1['selection']
    for name in p1['arms']['p1']['data']:
        assert cfg['roots'][name] == p1['roots'][name]
    for arm in cfg['arms']:
        common, spec = value_arms.arm_spec(cfg, arm)
        assert set(p1['arms']['p1']['data']) <= set(spec['data'])
        for name, w in p1['arms']['p1']['weight'].items():
            assert spec['weight'][name] == w
        assert all(spec['weight'][r] == 0.25 for r in spec['data'] if r.startswith('setup_'))
    for name in ('setup_t13', 'setup_t14a', 'setup_t14b'):
        decl = json.loads((ROOT / 'experiments' / cfg['roots'][name]['declaration']).read_text())
        source = json.loads((ROOT / 'experiments' / decl['source_declaration']).read_text())
        assert decl['split'] == source['split'] and decl['shard_games'] == source['shard_games']
        assert decl['max_turns'] == source['max_turns'] and decl['policy'] == srr.source_policy(source)
        assert decl.get('tiles_dtype') == source.get('tiles_dtype')
        assert (decl['point'], decl['stride']) == ('setup', 1)


# ---- catanrl setup rows (scripts/catanrl_value_rows.py point=setup; experiments/value-data-catanrl-setup.json) ----

def _cvr():
    sys.path.insert(0, str(ROOT))
    from scripts import catanrl_value_rows as cvr
    from tools.openhex.client import REFERENCE
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('requires pinned OpenHex')
    return cvr


def _catanrl_like(game_id, seed):
    replay = json.loads((ROOT / 'tests/fixtures/openhex/archive/replays' / f'{game_id}.json').read_text())
    replay['seed'] = seed
    for seat, player in enumerate(replay['players']):
        bot = f'greedy-seat-{seat}'
        if player['botId'] == replay['winnerBotId']:
            replay['winnerBotId'] = bot
        player['botId'] = bot
    return replay


@pytest.mark.parametrize('game_id', ['33530b7f8a7a4ab4', '4663555a74684eee'])
def test_catanrl_setup_rows_follow_the_snake_and_label_the_winner(game_id):
    cvr = _cvr()
    world_of, stub = cvr.policy_world('planner_pv2_tiles_p1et_t12dev_explore')
    replay = _catanrl_like(game_id, 5)
    placed = []

    def watch(table, _state, j):
        e = replay['events'][j]
        if e['type'] == 'setupSettlementPlaced':
            seat = table.seat(e['player'])
            placed.append((seat, len(table.game.players[seat].settlements),
                           table.vertex(e['vertex']) in table.game.players[seat].settlements))
    cvr.native_replay(replay, None, watch)
    rows, stats = cvr.game_rows(replay, 1, world_of, stub, 'setup')
    assert stats['setups'] == stats['rows'] == len(rows) == 8
    assert [seat for _, seat, *_ in rows] == [0, 1, 2, 3, 3, 2, 1, 0] == [s for s, _, _ in placed]
    assert [n for _, n, _ in placed] == [1, 1, 1, 1, 2, 2, 2, 2] and all(ok for *_, ok in placed)
    assert all(turn == 0 and x.shape == (1324,) and x.dtype == np.float16 for turn, _, _, x, _ in rows)
    assert all(y == int(bot == replay['winnerBotId']) for _, _, bot, _, y in rows)
    assert sum(y for *_, y in rows) == 2
    assert len({x.tobytes() for *_, x, _ in rows}) == 8


def test_catanrl_setup_point_guards():
    sys.path.insert(0, str(ROOT))
    from scripts import catanrl_value_rows as cvr
    with pytest.raises(ValueError, match='not a declared row point'):
        cvr.game_rows({'seed': 1, 'events': []}, 3, None, None, 'setup')
    cfg = cvr.load_config(ROOT / 'experiments/value-data-catanrl-setup.json')
    tiles = cvr.load_config(ROOT / 'experiments/value-data-catanrl-tiles.json')
    assert (cfg['point'], cfg['stride']) == ('setup', 1)
    assert {k: cfg[k] for k in ('roots', 'split', 'shard_games', 'max_turns', 'world_policy', 'producer')} == \
        {k: tiles[k] for k in ('roots', 'split', 'shard_games', 'max_turns', 'world_policy', 'producer')}
    assert cfg['status'] == 'ready'  # Jerry flipped it 2026-12-14


def test_catanrl_setup_shard_is_a_train_value_v2_root(tmp_path):
    cvr = _cvr()
    import hashlib
    from scripts.train_value_v2 import iter_shards
    items = []
    for k, game_id in enumerate(('33530b7f8a7a4ab4', '4663555a74684eee')):
        raw = json.dumps(_catanrl_like(game_id, 20 + k)).encode()
        items.append((500 + k, {'id': game_id, 'seed': 20 + k, 'sha256': hashlib.sha256(raw).hexdigest()}, raw))
    stem, digest, rows, _ = cvr.convert_shard(tmp_path, 'train', 0, (500, 501), items, 1,
                                              'planner_pv2_tiles_p1et_t12dev_explore', 'setup')
    (tmp_path / 'DONE.json').write_text(json.dumps({'config': {'split': {'train': [500, 2]}, 'shard_games': 2},
                                                    'shards': {stem: digest}}))
    arrays, = list(iter_shards(tmp_path, 'train', {}))
    assert len(arrays['y']) == rows == 16 and int(arrays['y'].sum()) == 4


def test_gate_verdict_keeps_p1_and_adds_p15_checks():
    import placement_value_gate as g
    p1 = json.loads((ROOT / 'experiments' / 'placement-value.json').read_text())['gate']
    p15 = json.loads((ROOT / 'experiments' / 'p15.json').read_text())['gate']
    good, bad = {'lcb': 0.001}, {'lcb': -0.006}
    checks, passed = g.verdict(p1, good, 0, {'original': good, 'onpolicy': good})
    assert set(checks) == {'placement', 'original_noninferior', 'onpolicy_noninferior'} and passed
    parts = {'original': good, 'onpolicy': good, 'setup_t14b': good}
    checks, passed = g.verdict(p15, good, 0, parts)
    assert checks['setup_t14b_gain'] and passed
    assert g.verdict(p15, good, 0, {**parts, 'setup_t14b': {'lcb': 0.0}})[1] is False  # gain must be > 0
    assert g.verdict(p15, good, 0, {**parts, 'onpolicy': bad})[1] is False
    assert g.verdict(p15, {'lcb': -0.01}, 0, parts)[1] is False
    assert g.verdict(p15, good, 3, parts)[1] is None  # truncated playouts: primary ineligible
    assert g.verdict(p15, good, 0, {'original': good, 'onpolicy': good})[1] is None
    assert g.verdict(p15, good, 0, parts, smoke=True)[1] is None


def test_placement_paired_difference():
    import placement_value_gate as g
    rows = [{'wins': w, 'playouts': 8, 'served': i == 0} for i, w in enumerate((2, 4, 1))]
    decisions = {(s, i): rows for s in range(10) for i in range(2)}
    better = {k: [0, 1, 0] for k in decisions}
    ref = {k: [1, 0, 0] for k in decisions}
    m = g.placement_paired(decisions, better, ref)
    assert m['new_minus_reference'] == pytest.approx(.25) and m['top1_agreement'] == 0 and m['games'] == 10
    assert g.placement_paired(decisions, ref, ref)['new_minus_reference'] == 0
