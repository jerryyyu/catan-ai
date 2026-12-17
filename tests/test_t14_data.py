"""T14 data (experiments/value-data-t14.json): explore-composed P1+E+T options, v2 move records, decision_rows."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
import _worker_env  # noqa: E402
import decision_rows as dr  # noqa: E402
import direct_shards  # noqa: E402
from catan_ai import value_arms_serving as vas  # noqa: E402
from test_t13_p1_data import (_InProcessPool, _assert_rebuilds, _forbid_choose, _produce,  # noqa: E402,F401
                              temp_checkpoint)

T14 = json.loads((ROOT / 'experiments' / 'value-data-t14.json').read_text())
SERVED_ET = 'planner_pv2_tiles_va_p1_oh_et_explore'
T12DEV = 'planner_pv2_tiles_p1et_t12dev_explore'
WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
PRE_T14_PRODUCER = '39550d9'  # scripts/direct_shards.py with the v1 (T13) move records (#112)
needs_served = pytest.mark.skipif(not WEIGHTS, reason='local weights absent')


def _python_engine():
    from catan_ai.engine import BACKEND
    return BACKEND == 'python'


def _served():
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')


def _ready(policy=SERVED_ET, **split):
    """A launchable temp copy of the T14 declaration (the real one stays predeclared with no selection)."""
    cfg = copy.deepcopy(T14)
    cfg.update(selected_policy=policy, status='ready', shard_games=2,
               split=split or {'train': [5100000, 2]})
    return cfg


def _eligible(decision):
    legal = decision.game.legal_actions(decision.seat)
    return (decision.game.phase == 'actions' and any(a['type'] == 'end_turn' for a in legal)
            and any(a['type'] in vas.ExploreEndTurnPlanner.BUILDS for a in legal))


def _trace(policy, seed, max_turns=1000):
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(list('abcd'), seed)
    bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    trace = []
    while game.winner is None and game.turn < max_turns:
        s = game.current
        a = bots[s].choose(Observation.for_policy(game, s, bots[s]), s)
        trace.append((s, json.dumps(a, sort_keys=True)))
        game.apply(s, a)
    return trace, game.winner, sum(getattr(b, 'explored', 0) for b in bots)


# ---- declaration ----------------------------------------------------------------------------------------------

def test_t14_declaration():
    t13 = json.loads((ROOT / 'experiments' / 'value-data-t13.json').read_text())
    assert T14['status'] == 'predeclared' and T14['selected_policy'] is None and 'policy' not in T14
    assert T14['policy_options'] == {'p1et_t12dev': T12DEV, 'served_p1et': SERVED_ET}
    assert set(T14['policy_options'].values()) == set(vas.EXPLORE_POLICIES)
    assert T14['seeds'] == [5100000, 500000]
    assert T14['split'] == {'train': [5100000, 475000], 'test': [5575000, 25000]}
    assert sum(n for _, n in T14['split'].values()) == T14['seeds'][1]
    for key in ('point', 'stride', 'shard_games', 'max_turns', 'decision_rate', 'candidates', 'playouts', 'schema',
                'value_points', 'workers'):
        assert T14[key] == t13[key], key
    assert T14['exploration']['rate'] == vas.EXPLORE_END_TURN_RATE == 0.05
    assert T14['action_record_schema'] == direct_shards.ACTION_RECORD_SCHEMA
    assert T14['seeds'][0] > 5000767  # clear of the T12 screen block 5000000-5000767
    from check_seed_blocks import overlaps
    first, count = T14['seeds']
    _, hits = overlaps(first, first + count - 1, tree=ROOT, own={'value-data-t14.json', 'value-data-t14a.json', 'value-data-t14b.json',
                                                                         'value-data-v3-t14a.json', 'value-data-v3-t14b.json'})  # T14 family + v3 re-encodes
    assert hits == []


def test_producer_refuses_a_null_selection_and_a_status_other_than_ready(tmp_path):
    path = tmp_path / 't14.json'
    path.write_text(json.dumps(T14))
    with pytest.raises(ValueError, match='selected_policy is null'):
        direct_shards.main(['--config', str(path), '--output', str(tmp_path / 'out'), '--workers', '1'])
    assert not (tmp_path / 'out').exists()
    for change, match in (({'status': 'predeclared'}, "not 'ready'"),
                          ({'selected_policy': 'planner_pv2_tiles_va_p1_explore'}, 'is not one of'),
                          ({'policy': 'planner_pv2_tiles_va_p1'}, 'differs from selected_policy')):
        with pytest.raises(ValueError, match=match):
            direct_shards.build_effective_config({**_ready(), **change})
    for policy in T14['policy_options'].values():
        assert direct_shards.build_effective_config(_ready(policy))['policy'] == policy
    assert direct_shards.build_effective_config(json.loads(
        (ROOT / 'experiments' / 'value-data-t13.json').read_text()))['policy'] == 'planner_pv2_tiles_va_p1_explore'


@pytest.mark.parametrize('name', ['CATAN_PARAMETER_MODEL', 'CATAN_MODEL_PATH', 'CATAN_TILES_ACCEL'])
def test_preflight_refuses_an_override(name):
    import t14_preflight
    with pytest.raises(SystemExit, match=f'refusing: {name}'):
        t14_preflight.check(_ready(), environ={name: '1'})


def test_preflight_refuses_null_selection_and_unready_status():
    import t14_preflight
    with pytest.raises(SystemExit, match='selected_policy is null'):
        t14_preflight.check(T14, environ={})
    with pytest.raises(SystemExit, match="not 'ready'"):
        t14_preflight.check({**_ready(), 'status': 'predeclared'}, environ={})


@needs_served
def test_preflight_asserts_the_bound_checkpoint(monkeypatch):
    _served()
    import hashlib
    import t14_preflight
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    out = t14_preflight.check(_ready(), environ={})
    assert out['policy'] == SERVED_ET
    assert out['checkpoint_sha256'] == out['bot_identity']['checkpoint_sha256'] == hashlib.sha256(
        (ROOT / 'checkpoints' / 'planner_parameter.json').read_bytes()).hexdigest()


def test_launcher_clears_overrides_checks_the_trace_and_the_t12_pin():
    import t14_preflight
    text = (ROOT / 'scripts' / 'launch_t14.sh').read_text()
    unset = text.index('unset CATAN_PARAMETER_MODEL CATAN_MODEL_PATH CATAN_TILES_ACCEL')
    assert unset < text.index('scripts/cython_run.py --')
    assert 'CONFIG=experiments/value-data-t14.json' in text and 'scripts/t14_preflight.py' in text
    assert '--expect-checkpoint-sha256 "$CKPT"' in text
    assert f'ROW9_TRACE={t14_preflight.ROW9_TRACE}' in text and t14_preflight.ROW9_TRACE.startswith('6eae37ea')
    assert 'trace_hash.py --policy planner_pv2_tiles_va_t9' in text and '--seed 2690000 --games 16' in text
    assert 'echo "$REV" > "$SNAP/COMMIT"' in text and text.count('guard\n') >= 2
    assert 'export CATAN_ARENA_SELECTED_ARM=$ARM' in text and 'the #120 arm pin' in text


# ---- exploration composition ----------------------------------------------------------------------------------

def test_t12dev_option_waits_for_its_base_policy():
    from catan_ai.bots import make_policy
    try:
        import catan_ai.openhex_p1et_t12  # noqa: F401  (#120)
    except ImportError:
        with pytest.raises(ValueError, match="unknown policy 'planner_pv2_tiles_p1et_t12dev'"):
            make_policy(T12DEV, 1)
    else:
        pytest.skip('#120 is merged: the T12 DEV option builds through its own admission')


def test_compose_refuses_a_non_value_arm_policy():
    from catan_ai.bots import make_policy
    with pytest.raises(TypeError, match='only onto a ValueArmPlanner'):
        vas.compose_explore(make_policy('tactical', 1))


@needs_served
def test_composed_explore_is_planner_p1_explore_action_for_action():
    """compose_explore on P1 is the existing ExploreP1Planner (T13's policy), so the composition is the same."""
    _served()
    from catan_ai.bots import make_policy
    composed = vas.compose_explore(make_policy('planner_pv2_tiles_va_p1', 7))
    assert type(composed).__mro__[1:3] == (vas.ExploreEndTurnPlanner, vas.PlacementValuePlanner)
    real_make = make_policy

    def make(name, seed):
        return vas.compose_explore(real_make('planner_pv2_tiles_va_p1', seed)) if name == 'composed' \
            else real_make(name, seed)
    import catan_ai.bots as bots
    original = bots.make_policy
    bots.make_policy = make
    try:
        composed_trace = _trace('composed', 5100003)
    finally:
        bots.make_policy = original
    p1_explore = _trace('planner_pv2_tiles_va_p1_explore', 5100003)
    assert p1_explore[2] > 0 and composed_trace == p1_explore


@needs_served
def test_served_et_explore_composes_p1et(monkeypatch):
    _served()
    from catan_ai.bots import make_policy
    from catan_ai.openhex_tuned import OpenHexTunedP1Planner
    bot = make_policy(SERVED_ET, 3)
    base = make_policy('planner_pv2_tiles_va_p1_oh_et', 3)
    mro = type(bot).__mro__
    assert mro[1] is vas.ExploreEndTurnPlanner  # openhex_tuned.make builds a fresh class per call
    assert (mro[2].__name__, mro[2].__bases__) == (type(base).__name__, type(base).__bases__)
    assert isinstance(bot, OpenHexTunedP1Planner) and (bot.E, bot.T, bot.A) == (True, True, False)
    assert bot.ARM == base.ARM and bot.explored == 0
    assert direct_shards._loaded_bot_identity(bot) == direct_shards._loaded_bot_identity(base)


@needs_served
def test_rate_zero_is_the_base_policy_action_for_action(monkeypatch):
    _served()
    base = _trace('planner_pv2_tiles_va_p1_oh_et', 5100001)
    monkeypatch.setattr(vas, 'EXPLORE_END_TURN_RATE', 0.0)
    off = _trace(SERVED_ET, 5100001)
    assert off[2] == 0 and off[:2] == base[:2]
    monkeypatch.undo()
    on = _trace(SERVED_ET, 5100001)  # this seed explores at the declared rate
    assert on[2] > 0 and on[0] != base[0]


@needs_served
def test_explore_flags_mark_exactly_the_exploring_actions(tmp_path, monkeypatch):
    _served()
    monkeypatch.setattr(_worker_env, 'Pool', _InProcessPool)  # the rate patch below must reach the games
    out = _produce(tmp_path, {**_ready(train=[5100000, 4]), 'shard_games': 4}, 'flags')
    records = direct_shards.read_action_records(out / 'train-0000.actions.jsonl.gz')
    flagged = 0
    for record in records:
        n = 0
        for d in dr.decision_rows(record):
            if d.explore:
                n += 1
                assert _eligible(d) and d.executed_action['type'] in ('end_turn', 'offer_trade', 'play_development')
        assert n == record['explored']
        flagged += n
    assert flagged > 0
    # at rate 1 every eligible decision explores, and only those are flagged
    monkeypatch.setattr(vas, 'EXPLORE_END_TURN_RATE', 1.0)
    one = _produce(tmp_path, {**_ready(train=[5100000, 1]), 'shard_games': 1, 'max_turns': 40}, 'rate1')
    record = direct_shards.read_action_records(one / 'train-0000.actions.jsonl.gz')[0]
    decisions = [(d.explore, _eligible(d)) for d in dr.decision_rows(record)]
    assert any(e for e, _ in decisions) and all(e == eligible for e, eligible in decisions)


# ---- v2 move records ------------------------------------------------------------------------------------------

@needs_served
def test_t14_record_rebuilds_every_row_bit_exactly_without_the_policy(tmp_path, monkeypatch):
    _served()
    cfg = _ready(train=[5100004, 2], test=[5575000, 1])
    out = _produce(tmp_path, cfg, 't14')
    done = json.loads((out / 'DONE.json').read_text())
    assert done['config']['policy'] == SERVED_ET and done['action_record']['schema'] == 'catan-action-record-v2'
    meta = {stem: json.loads((ROOT / 'checkpoints' / f'value_tiles_va_{stem}.meta.json').read_text())['npz_sha256']
            for stem in ('t9', 'p1')}
    for side in sorted(out.glob('*.actions.jsonl.gz')):
        for record in direct_shards.read_action_records(side):
            assert record['format'] == 'catan-action-record-v2' and record['policy'] == SERVED_ET
            assert record['bot_identity'] == done['bot_identity']
            assert record['bot_identity']['value_net_sha256'] == meta['t9']
            assert record['bot_identity']['setup_net_sha256'] == meta['p1']
            assert all(len(e) == 3 and e[2] in ({}, {'explore': True}) for e in record['actions'])
    a = _produce(tmp_path, cfg, 't14_again')
    for side in sorted(out.glob('*.actions.jsonl.gz')):
        assert side.read_bytes() == (a / side.name).read_bytes()  # byte-deterministic gzip
    assert _assert_rebuilds(out, direct_shards.build_effective_config(cfg), monkeypatch) == 3


def _pre_t14_producer(tmp_path):
    try:
        source = subprocess.run(['git', 'show', f'{PRE_T14_PRODUCER}:scripts/direct_shards.py'], cwd=ROOT,
                                capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip(f'git object {PRE_T14_PRODUCER} unavailable (shallow checkout)')
    import importlib.util
    path = tmp_path / 'direct_shards_v1.py'
    path.write_text(source)
    spec = importlib.util.spec_from_file_location('direct_shards_v1', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.ACTION_RECORD_SCHEMA == 'catan-action-record-v1'
    return module


@pytest.mark.usefixtures('temp_checkpoint')
def test_t13_format_records_still_read(tmp_path, monkeypatch):
    old = _pre_t14_producer(tmp_path)
    monkeypatch.setattr(_worker_env, 'Pool', _InProcessPool)
    cfg = {'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': 'end_turn', 'stride': 3,
           'shard_games': 2, 'split': {'train': [190, 2]}}
    out = _produce(tmp_path, cfg, 'v1', old)
    records = direct_shards.read_action_records(out / 'train-0000.actions.jsonl.gz')
    assert all('format' not in r and all(len(e) == 2 for e in r['actions']) for r in records)
    for record in records:
        decisions = list(dr.decision_rows(record))
        assert len(decisions) == len(record['actions']) and all(d.explore is None for d in decisions)
    monkeypatch.setattr(direct_shards, 'ACTION_RECORD_SCHEMA', old.ACTION_RECORD_SCHEMA)  # DONE.json says v1
    assert _assert_rebuilds(out, cfg, monkeypatch) == 2


def test_unknown_record_format_is_refused(tmp_path):
    import gzip
    path = tmp_path / 'x.actions.jsonl.gz'
    with gzip.open(path, 'wt') as stream:
        stream.write(json.dumps({'format': 'catan-action-record-v9', 'seed': 1, 'actions': []}) + '\n')
    with pytest.raises(ValueError, match='unknown record format'):
        direct_shards.read_action_records(path)


@needs_served
def test_t13_config_npz_outputs_are_unchanged(tmp_path, monkeypatch):
    _served()
    old = _pre_t14_producer(tmp_path)
    monkeypatch.setattr(_worker_env, 'Pool', _InProcessPool)
    t13 = json.loads((ROOT / 'experiments' / 'value-data-t13.json').read_text())
    cfg = {**t13, 'shard_games': 2, 'split': {'train': [4500000, 2], 'test': [4880000, 1]}}
    before, after = _produce(tmp_path, cfg, 'before', old), _produce(tmp_path, cfg, 'after')
    for stem in ('train-0000', 'test-0000'):
        with np.load(before / f'{stem}.npz') as a, np.load(after / f'{stem}.npz') as b:
            assert sorted(a.files) == sorted(b.files)
            for key in a.files:
                assert a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes(), f'{stem} {key}'
        old_side = json.loads((before / f'{stem}.json').read_text())
        new_side = json.loads((after / f'{stem}.json').read_text())
        changed = {'npz_sha256', 'actions_sha256', 'action_record_schema'}
        assert {k: v for k, v in old_side.items() if k not in changed} == \
            {k: v for k, v in new_side.items() if k not in changed}
        old_records = direct_shards.read_action_records(before / f'{stem}.actions.jsonl.gz')
        new_records = direct_shards.read_action_records(after / f'{stem}.actions.jsonl.gz')
        for o, n in zip(old_records, new_records, strict=True):
            assert [e[:2] for e in n['actions']] == o['actions']  # same moves, now with flags
    for key in ('config', 'config_sha256', 'bot_identity', 'shard_outcomes_sha256', 'truncated_games'):
        assert json.loads((before / 'DONE.json').read_text())[key] == json.loads((after / 'DONE.json').read_text())[key]


# ---- decision_rows --------------------------------------------------------------------------------------------

@needs_served
def test_decision_rows_on_two_real_games(tmp_path, monkeypatch):
    _served()
    out = _produce(tmp_path, _ready(train=[5100006, 2]), 'rows')
    records = direct_shards.read_action_records(out / 'train-0000.actions.jsonl.gz')
    _forbid_choose(monkeypatch)
    from catan_ai.observation import Observation
    for record in records:
        n = offers = 0
        for d in dr.decision_rows(record):
            assert d.executed_action == record['actions'][d.index][1]
            assert d.legal == d.game.legal_actions(d.seat)  # the engine's slate, never extended
            if d.executed_action['type'] != 'offer_trade':
                assert d.policy_target and dr._key(d.legal[d.chosen_index]) == dr._key(d.executed_action)
            else:
                assert d.chosen_index is None and not d.policy_target
                assert all(a['type'] != 'offer_trade' for a in d.legal)
                offers += 1
            assert d.explore == bool(record['actions'][d.index][2].get('explore'))
            assert d.winner == record['winner'] and d.seat == d.game.current
            view = d.observation()
            assert isinstance(view, Observation) and view.seat == d.seat
            assert [p.resources is not None for p in view.players] == [i == d.seat for i in range(4)]
            n += 1
        assert n == len(record['actions']) and record['winner'] is not None
    assert offers > 0


@needs_served
def test_offer_row_slate_is_the_acting_seats_observation(tmp_path):
    """Codex HOLD on #123 @24840aa: seed 5100006 decision 17 is an offer with one legal action in the acting seat's
    observation; the reader appended the offer (slate of 2, chosen index 1). The slate must be the observation's."""
    _served()
    out = _produce(tmp_path, _ready(train=[5100006, 1]), 'offer_row')
    record = direct_shards.read_action_records(out / 'train-0000.actions.jsonl.gz')[0]
    seen, d17 = 0, None
    for d in dr.decision_rows(record):  # the game is live: compare during iteration
        kind = record['actions'][d.index][1]['type']
        assert d.legal == d.observation().legal_actions(d.seat), (d.index, kind)
        if kind == 'offer_trade':
            assert d.chosen_index is None and d.executed_action == record['actions'][d.index][1]
            seen += 1
        if d.index == 17:
            d17 = (kind, list(d.legal), d.chosen_index)
    assert seen > 0
    assert d17[0] == 'offer_trade' and len(d17[1]) == 1 and d17[2] is None
    # the cited row, re-derived: rebuild state up to decision 17 and compare to a fresh observation
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(record['players'], record['seed'])
    for seat, action, _ in record['actions'][:17]:
        game.apply(seat, action)
    slate = Observation.for_policy(game, game.current, None).legal_actions(game.current)
    assert slate == d17[1]


def test_decision_observation_is_observation_for_policy(monkeypatch):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    calls = []
    real = Observation.for_policy.__func__

    def spy(cls, game, seat, policy):
        calls.append((game, seat, policy))
        return real(cls, game, seat, policy)
    monkeypatch.setattr(Observation, 'for_policy', classmethod(spy))
    game = Game.new(list('abcd'), 11)
    seat = game.current
    action = game.legal_actions(seat)[0]
    record = {'seed': 11, 'players': list('abcd'), 'winner': None, 'turns': 0,
              'actions': [[seat, json.loads(json.dumps(action)), {}]]}
    rows = dr.decision_rows(record)
    d = next(rows)
    view = d.observation()
    assert calls == [(d.game, seat, None)]
    assert view.players[seat].resources is not None
    assert all(p.resources is None for i, p in enumerate(view.players) if i != seat)
    with pytest.raises(StopIteration):
        next(rows)
