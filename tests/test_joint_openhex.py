from copy import deepcopy

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_openhex import continuation_games, menu  # noqa: E402
from tools.openhex.clone import offer_key  # noqa: E402


@pytest.fixture
def short_replay():
    from tools.openhex.arena import NativeRandomBot
    from tools.openhex.catanrl_selfplay import replay_from_table
    from tools.openhex.client import LocalTable, REFERENCE

    if not (REFERENCE / 'openhex/engine.py').is_file():
        pytest.skip('requires local OpenHex reference')
    table = LocalTable(172, config={'victory_points': 3})
    table._events = []
    table.seats = {c: NativeRandomBot(table, c, i, offer_rate=0) for i, c in enumerate(table.colors)}
    assert table.play()['winner']
    return replay_from_table(table, 172, 'fixture')


def test_public_menu_and_history_hide_private_cards():
    game = Game.new(list('abcd'), 91)
    game.phase = 'actions'
    game.players[0].resources[Resource.BRICK] = 1
    other = deepcopy(game)
    game.players[1].resources[Resource.ORE] = 2
    other.players[1].resources[Resource.WOOL] = 2
    views = [Observation.from_game(g, 0) for g in [game, other]]
    options = [menu('actions', view, max_offers=3) for view in views]
    assert options[0] == options[1]
    assert joint_inputs(views[0], candidates=options[0]) == joint_inputs(views[1], candidates=options[1])
    offer = dict(type='offer_trade', give={'brick': 1}, receive={'ore': 2})
    assert offer in options[0]
    key = offer_key(offer['give'], offer['receive'])
    assert offer not in menu('actions', views[0], max_offers=3, made=[key])
    assert menu('actions', views[0], max_offers=1, made=[key]) == list(views[0].actions)
    assert menu('offer_settle', views[0], acceptors=[3, 1]) == [
        dict(type='settle', partner=p) for p in (None, 1, 3)]


def test_hidden_swaps_preserve_every_emitted_input(short_replay, monkeypatch):
    from itertools import combinations, product
    from openhex import json_codec
    from scripts.joint_openhex import JointExtractor, openhex_rows

    baseline = openhex_rows(deepcopy(short_replay))
    original_view = JointExtractor.view
    serialize = json_codec.to_json

    def swapped_view(self, state, color):
        def swap_opponents(obj):
            raw = serialize(obj)
            if obj is state:
                # Exchange unlike cards without changing the bank or any hand size.
                hands = [p['hand'] for p in raw['players'] if p['color'] != color]
                for left, right in combinations(hands, 2):
                    for a, b in product(left, right):
                        if a != b and left[a] and right[b]:
                            left[a] -= 1
                            right[b] -= 1
                            left[b] = left.get(b, 0) + 1
                            right[a] = right.get(a, 0) + 1
                            return raw
            return raw

        with monkeypatch.context() as patch:
            patch.setattr(json_codec, 'to_json', swap_opponents)
            return original_view(self, state, color)

    monkeypatch.setattr(JointExtractor, 'view', swapped_view)
    altered = openhex_rows(short_replay)
    assert [x for x, _ in baseline] == [x for x, _ in altered]
    assert [y['belief'] for _, y in baseline] != [y['belief'] for _, y in altered]


def test_train_boundary_before_touching_replays(tmp_path, monkeypatch):
    import hashlib
    import json
    from scripts import joint_openhex

    with pytest.raises(ValueError, match='unknown continuation'):
        (tmp_path / 'ready.json').write_text('{}')
        next(continuation_games(tmp_path, 0))
    raw = json.dumps(dict(shard_games=2048, selection=dict(train_completed_games=380000))).encode()
    (tmp_path / 'ready.json').write_bytes(raw)
    monkeypatch.setattr(joint_openhex, 'CONTINUATION_SHA', hashlib.sha256(raw).hexdigest())
    for index in (-1, 185, 186):
        with pytest.raises(ValueError, match='held-out'):
            next(continuation_games(tmp_path, index))


def test_public_roll_token_matches_native():
    from scripts.joint_openhex import JointExtractor
    from catan_ai.unified_history import history_ids

    game = Game.new(list('abcd'), 172)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    seat = game.current
    game.apply(seat, dict(type='roll'))
    native = game.events[-1]['public']
    extractor = JointExtractor.__new__(JointExtractor)
    extractor.history = [dict(seat=seat, action=dict(type='roll'))]
    total = native['rolled']
    first = min(total-1, 6)
    extractor.complete_roll(dict(die1=first, die2=total-first))
    assert history_ids(extractor.history, seat) == history_ids([native], seat)


def test_extractor_separates_hidden_beliefs(monkeypatch):
    from scripts.joint_openhex import JointExtractor
    from tools.openhex.client import LocalTable
    from tools.openhex.state import reconstruct

    if not Path('runs/external/openhex').exists():
        pytest.skip('requires local OpenHex reference')
    table = LocalTable(172)
    from openhex import json_codec
    original = json_codec.to_json
    actor = table.colors[0]
    replay = dict(turnOrder=table.colors, board=original(table.board),
                  players=[dict(color=c, name=c) for c in table.colors])

    def example(card):
        def altered(state):
            raw = original(state)
            next(p for p in raw['players'] if p['color'] == table.colors[1])['hand'] = {card: 2}
            opposite = 'ore' if card == 'brick' else 'brick'
            next(p for p in raw['players'] if p['color'] == table.colors[2])['hand'] = {opposite: 2}
            raw['bank'][card] -= 2
            raw['bank'][opposite] -= 2
            return raw
        monkeypatch.setattr(json_codec, 'to_json', altered)
        extractor = JointExtractor(replay)
        view = extractor.view(table.state, actor)
        _, obs, _ = reconstruct(view, actor, extractor.board, decision='setup_settlement')
        extractor.pending = []
        extractor.build('setup_settlement', obs, 0)
        projected, candidates, _ = extractor.pending[0]
        return joint_inputs(projected, candidates=candidates), extractor.belief

    x, a = example('ore')
    y, b = example('brick')
    assert x == y and a[0] != b[0]
    assert sum(a[0]) == sum(b[0]) == 2


def test_typed_fold_matches_all_reference_rows(short_replay):
    from scripts.joint_openhex import openhex_rows

    expected = openhex_rows(deepcopy(short_replay))
    assert expected
    assert openhex_rows(short_replay, typed=True) == expected


def test_typed_fold_leaves_reference_unchanged():
    from scripts.joint_openhex import fold_steps, ohr, typed_fold
    from tools.openhex.fast_state_copy import fast_engine_type

    if not Path('runs/external/openhex').exists():
        pytest.skip('requires local OpenHex reference')
    original = ohr.reference().OpenHexEngine
    driver = typed_fold()
    assert driver.__globals__['ohr'].reference().OpenHexEngine is fast_engine_type()
    assert driver.__code__ is fold_steps.__code__
    assert original is not fast_engine_type()
    assert fold_steps.__globals__['ohr'].reference().OpenHexEngine is original


def test_milestone_train_boundary():
    from scripts.joint_openhex import milestone_interval

    manifest = dict(selection_kind='early-training-prefix',
                    split=dict(train=[0, 95000], test=[95000, 5000]),
                    shards=[dict(completed=n) for n in (94074, 2048, 2048)])
    assert milestone_interval(manifest, 1) == (94074, 926)
    for i in (-1, 2, 3):
        with pytest.raises(ValueError):
            milestone_interval(manifest, i)
    manifest['split']['train'][1] += 1
    with pytest.raises(ValueError):
        milestone_interval(manifest, 1)


def test_continuation_tail_counts_exports_before_filtering(tmp_path, monkeypatch):
    import gzip
    import json
    from scripts import joint_openhex as adapter, openhex_build, openhex_catanrl_corpus
    from scripts.artifact_guard import sha256

    cfg = dict(shard_games=4, seeds=[0, 12], selection=dict(train_completed_games=5),
               audit_games_per_shard=0, variant='test')
    path = tmp_path / 'ready.json'
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(adapter, 'CONTINUATION_SHA', sha256(path))
    monkeypatch.setattr(openhex_build, 'verify', lambda: 'build')
    monkeypatch.setattr(openhex_catanrl_corpus, 'check_game', lambda game, replay: None)
    for i in range(2):
        archive = tmp_path / f'shard-{i:05d}.jsonl.gz'
        games = []
        with gzip.open(archive, 'wt') as output:
            for seed in range(i * 4, i * 4 + 4):
                games.append(dict(seed=seed, healthy=True, truncated=seed == 2, crash=False,
                                  rejected=[0], winner_position=0, exported=seed != 2,
                                  native_fallbacks=int(seed in (0, 4))))
                if seed != 2:
                    output.write(json.dumps(dict(gameId=seed)) + '\n')
        receipt = dict(kind='openhex-catanrl-selfplay-shard-v1', shard=i, config=cfg,
                       config_sha256=sha256(path), engine_backend='cython', data_sha256=sha256(archive),
                       source=dict(head=adapter.CONTINUATION_HEAD, dirty=False), games=games,
                       openhex='build', comparator=dict(variant='test'), completed_games=3+i,
                       unhealthy_games=0, truncated_games=1-i)
        (tmp_path / f'shard-{i:05d}.receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='outside'):
        adapter.continuation_tail(tmp_path, 0)
    with pytest.raises(ValueError, match='held-out'):
        adapter.continuation_tail(tmp_path, 2)  # No third file needed.
    rows, expected, boundary = adapter.continuation_tail(tmp_path, 1)
    assert (boundary['start'], boundary['count']) == (3, 2)
    assert expected == [5] and list(rows) == [{'gameId': 5}]
    adapter.check_tail_seals(tmp_path, boundary)
    prior = tmp_path / 'shard-00000.receipt.json'
    changed = json.loads(prior.read_bytes())
    changed['comparator']['other'] = True
    prior.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='producer mismatch'):
        adapter.continuation_tail(tmp_path, 1)
    with pytest.raises(ValueError, match='seals changed'):
        adapter.check_tail_seals(tmp_path, boundary)
