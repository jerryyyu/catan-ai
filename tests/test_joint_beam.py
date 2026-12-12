from dataclasses import replace

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.tactical import public_projection  # noqa: E402
from scripts.joint_beam import JointPolicy  # noqa: E402


def position():
    game = Game.new(list('abcd'), 172)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase = 'actions'
    game.rolled = 6
    game.players[game.current].resources = {r: 4 for r in RESOURCES}
    return Observation.from_game(game, game.current)


class Stub:
    def eval(self):
        return self

    _world = staticmethod(public_projection)

    def _score_sequences(self, view, seat, leaves, base_world):
        self.leaves = leaves
        return [(path, len(path), None) for path in leaves]


def policy(order, width=1):
    stub = Stub()
    bot = JointPolicy(stub, width=width, scorer=stub)
    bot.rank = lambda obs, actions, offer=None: [
        -order.index(a['type']) if a['type'] in order else -99 for a in actions]
    return bot


def test_beam_scores_complete_turns_and_raw_policy_is_identical_at_width_one():
    obs = position()
    order = ['end_turn', 'build_city', 'build_road']
    assert policy(order).choose(obs, obs.seat)['type'] == 'end_turn'
    bot = policy(order, 3)
    action = bot.choose(obs, obs.seat)
    assert action in obs.actions and action['type'] == 'build_city'
    assert any(len(seq) > 1 for seq in bot.scorer.leaves)
    for seq in bot.scorer.leaves:
        game = public_projection(obs)
        game.deck = ["knight"]
        for move in seq:
            game.apply(obs.seat, move)
        assert game.winner == obs.seat or {'type': 'end_turn'} in game.legal_actions(obs.seat)


def test_policy_selects_robber_steal_and_trade_response():
    obs = position()
    bot = policy([], 3)
    bot.rank = lambda view, moves, offer=None: list(range(len(moves)))
    for phase, actions in [('robber', [dict(type='move_robber', tile=i) for i in (1, 2)]),
                           ('steal', [dict(type='steal', victim=i) for i in (1, 2)]),
                           ('trade_response', [dict(type='reject_trade'), dict(type='accept_trade')])]:
        assert bot.choose(replace(obs, phase=phase, actions=tuple(actions)), obs.seat) == actions[-1]
    assert bot.settle(obs, obs.seat, {}, [1, 2]) == 2


def test_proposals_never_assume_acceptance():
    obs = position()
    bot = policy(['offer_trade', 'end_turn'], 3)
    offers = [bot.choose(obs, obs.seat) for _ in range(3)]
    assert all(o['type'] == 'offer_trade' for o in offers)
    assert offers[0] != offers[1]
    assert not hasattr(bot.scorer, 'leaves')
    assert bot.choose(obs, obs.seat)['type'] in {a['type'] for a in obs.actions}


def test_real_policy_and_pinned_value():
    torch = pytest.importorskip('torch')
    from pathlib import Path
    from catan_ai.openhex_tuned import make
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout
    if not Path('checkpoints/value_tiles_va_t12s.npz').exists():
        pytest.skip('requires local release exports')
    torch.manual_seed(172)
    obs = position()
    scorer = make('', base='p1_t12s')
    bot = JointPolicy(JointModel(board_layout(), width=16), width=3, scorer=scorer)
    bot.turn, bot.made = obs.turn, ['x'] * 3
    assert bot.choose(obs, obs.seat) in obs.actions


def test_driver_uses_verified_checkpoint(tmp_path):
    torch = pytest.importorskip('torch')
    from hashlib import sha256
    from scripts.joint_beam import make
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout

    torch.manual_seed(172)
    model = JointModel(board_layout(), width=16)
    path = tmp_path / 'joint.pt'
    torch.save(dict(schema='joint-172-v1', width=16, state_dict=model.state_dict()), path)
    arg = f'1:{sha256(path.read_bytes()).hexdigest()}:{path}'
    driver = make(None, 'orange', 172, arg)
    assert isinstance(driver.bridge.policy_for(driver.game_id), JointPolicy)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        make(None, 'orange', 172, arg)


def test_openhex_driver_plays_setup_without_fallback():
    torch = pytest.importorskip('torch')
    from pathlib import Path
    from scripts.joint_beam import research_driver
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout
    from tools.openhex.client import LocalTable

    if not Path('runs/external/openhex').exists():
        pytest.skip('requires local OpenHex reference')
    torch.manual_seed(172)
    table = LocalTable(172)
    actor = table.colors[0]
    driver = research_driver(table.client(actor), actor, 172, JointModel(board_layout(), width=16), width=1)
    driver.step()
    assert table.actions == 1
    assert driver.bridge.reply_fallbacks == driver.stats['rejected'] == 0


def test_smoke_gate_checks_candidate_timings_and_complete_rotations():
    from scripts.joint_bridge_smoke import report

    cfg = dict(seeds=[172, 1], max_bridge_p95_ms=100)
    rows = [dict(seed=172, rotation=i, diagnostics=[[dict(ms=50)] for _ in range(4)],
                 healthy=True, truncated=False, defaults=[0]*4, fallbacks=[0]*4,
                 reply_fallbacks=[0]*4, candidate_won=i == 1) for i in range(4)]
    assert report(rows, cfg)['passed']
    with pytest.raises(ValueError):
        report(rows[:-1], cfg)
    rows[1]['diagnostics'][0][0]['ms'] = 200
    assert report(rows, cfg)['passed']
    rows[1]['diagnostics'][1][0]['ms'] = 200
    assert not report(rows, cfg)['passed']
    rows[1]['diagnostics'][1][0]['ms'] = 20
    rows[1]['reply_fallbacks'][1] = 1
    assert not report(rows, cfg)['passed']


def test_public_history_never_keeps_private_cards():
    from scripts.joint_events import PublicHistory
    from collections import deque
    from tools.openhex.state import Seats

    def stream(card):
        h = PublicHistory.__new__(PublicHistory)
        h.seats, h.events, h.cursor, h.dice = Seats(list('abcd')), deque(maxlen=48), -1, True
        events = [dict(type='devCardBought', player='a', card=card),
                  dict(type='resourcesDiscarded', player='b', resources={card: 2}),
                  dict(type='resourceStolen', player='a', target='b', resource=card),
                  dict(type='diceRolled', player='a', die1=2, die2=4)]
        result = h.update([dict(seq=i, event=e) for i, e in enumerate(events)])
        assert result[-1]['rolled'] == 6 and h.cursor == 3
        assert result[1]['action'] == {'type': 'discard'}
        with pytest.raises(ValueError, match='noncontiguous'):
            h.update([dict(seq=5, event=events[0])])
        return result
    assert stream('ore') == stream('brick')


def test_knight_projects_only_until_real_event_arrives():
    bot = JointPolicy(Stub(), read_history=lambda: (7, ()))
    obs = position()
    seen = []

    def rank(view, moves, standing=None):
        seen.append(view.events)
        return [0.] * len(moves)

    bot.rank = rank
    knight = dict(type='play_development', card='knight')
    bot.pick('roll', replace(obs, phase='roll', actions=(knight,)), obs.seat)
    robber = replace(obs, phase='robber', actions=(dict(type='move_robber', tile=1),))
    bot.pick('robber', robber, obs.seat)
    bot.pick('robber', robber, obs.seat)
    assert seen == [(), (dict(seat=obs.seat, action=knight),), ()]


def test_real_filtered_event_cursor():
    torch = pytest.importorskip('torch')
    if not Path('runs/external/openhex').exists():
        pytest.skip('requires local OpenHex reference')
    from tools.openhex.client import LocalTable
    from scripts.joint_events import reader
    from scripts.joint_beam import research_driver
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout

    torch.manual_seed(172)
    table = LocalTable(172)
    color = table.colors[0]
    client = table.client(color)
    read = reader(client, 'local', dice=True)
    assert read() == (-1, ())
    driver = research_driver(client, color, 172, JointModel(board_layout(), width=16),
                             width=1, history='corrected')
    driver.step()
    cursor, events = read()
    assert cursor == 0 and events[0]['action']['type'] == 'build_settlement'
    assert read() == (cursor, events)


def test_counter_history_matches_training_actor_and_ordinary_settlement(monkeypatch):
    from scripts import joint_events
    monkeypatch.setattr(joint_events, 'engine_board', lambda _: (None, None))
    h = joint_events.PublicHistory(list('abcd'), {})
    h.consume(dict(type='tradeProposed', player='c', tradeId=2, counterTo=0))
    assert not h.events
    h.consume(dict(type='tradeCancelled', player='a', tradeId=0, reason='currentPlayerMoved'))
    h.consume(dict(type='tradeExecuted', player='c', partner='a', tradeId=2))
    h.consume(dict(type='tradeProposed', player='d', tradeId=3, counterTo=1))
    h.consume(dict(type='tradeCancelled', player='d', tradeId=3, reason='cancelled'))
    h.consume(dict(type='tradeExecuted', player='a', partner='b', tradeId=4))
    assert list(h.events) == [dict(seat=0, action=dict(type='accept_trade')),
                              dict(seat=0, action=dict(type='settle', partner=1))]
    assert not h.counters and not h.accepted


@pytest.mark.parametrize('remaining', [False, True])
def test_cancel_depends_on_current_acceptors(monkeypatch, remaining):
    from scripts import joint_events
    monkeypatch.setattr(joint_events, 'engine_board', lambda _: (None, None))
    h = joint_events.PublicHistory(list('abcd'), {})
    for player in 'bcd':
        h.consume(dict(type='tradeAccepted', player=player, tradeId=2))
    h.consume(dict(type='tradeRejected', player='b', tradeId=2))
    h.consume(dict(type='tradeAnswerWithdrawn', player='c', tradeId=2))
    if not remaining:
        h.consume(dict(type='tradeAnswerWithdrawn', player='d', tradeId=2))
    h.consume(dict(type='tradeCancelled', player='a', tradeId=2, reason='cancelled'))
    assert (h.events[-1]['action']['type'] == 'settle') == remaining
    assert not h.accepted


def test_union_keeps_incumbent_order_and_projects_only_observable_history():
    pytest.importorskip('torch')
    from scripts.joint_union import union_paths
    obs = replace(position(), events=({'private_summary': True},))
    original = [[], [next(a for a in obs.actions if a['type'] == 'build_road')]]
    history = (dict(seat=0, action=dict(type='roll'), rolled=6),)
    seen = []

    def score(view, moves):
        seen.append(view.events)
        assert view.events[:1] == history
        assert all('private_summary' not in e for e in view.events)
        return [1 if a['type'] == 'build_city' else 0 for a in moves]

    plans = union_paths(obs, original, history, Stub(), score, 4, 4)
    assert plans[:2] == original and len(original) == 2
    assert any(len(events) > 1 for events in seen)
    assert any(len(plan) > 1 for plan in plans)
    assert all(plan[0] in obs.actions for plan in plans if plan)
    assert all(plan not in plans[:i] for i, plan in enumerate(plans))


def test_coverage_gain_alone_does_not_pass_picker_gate():
    pytest.importorskip('torch')
    from scripts.joint_union import summarize
    cfg = dict(seed=172, games=2, bootstrap=100, max_p95_ms=2000)
    miss = dict(before=False, after=True, base_hit=False, hit=False, changed=False, added=1, ms=15)
    loss = dict(miss, before=True, base_hit=True, changed=True)
    games = {1: [miss, loss], 2: [miss, loss]}
    result = summarize(games, cfg)
    assert result['coverage_gain_ci95'] == [.5, .5] and not result['passed']
