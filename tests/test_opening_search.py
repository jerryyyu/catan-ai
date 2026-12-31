"""planner_pv2_tiles_va_t9_os (src/catan_ai/opening_search.py; experiments/opening-search-oh.json)."""
import random
from pathlib import Path

import pytest

from catan_ai.bots import HeuristicBot
from catan_ai.engine import Game
from catan_ai.observation import Observation

ROOT = Path(__file__).resolve().parents[1]


def _weights():
    pytest.importorskip('numpy')
    for arm in ('t9', 'p1'):
        if not (ROOT / 'checkpoints' / f'value_tiles_va_{arm}.npz').exists():
            pytest.skip(f'{arm} weights absent (local artifacts)')


def _setup_views(seed):
    """Every setup_settlement observation of a game whose setup is played by the heuristic bot."""
    game = Game.new(list('abcd'), seed)
    bot = HeuristicBot(random.Random(seed))
    out = []
    while game.phase.startswith('setup'):
        seat = game.current
        if game.phase == 'setup_settlement':
            out.append((Observation.from_game(game, seat), game.clone(copy_events=True)))
        game.apply(seat, bot.choose(Observation.for_policy(game, seat, bot), seat))
    return out


def _small(bot, **kw):
    bot.candidates, bot.playouts, bot.horizon_rounds, bot.workers = 3, 2, 1, 1
    bot.pair_first, bot.pair_second = 2, 2
    for k, v in kw.items():
        setattr(bot, k, v)
    return bot


# ------------------------------------------------------------------ rollout own-seat placement is P1's


def test_economic_ranking_top_is_the_served_choice():
    _weights()
    from catan_ai.bots import make_policy
    bot = make_policy('planner_offer_accept', 1)
    t9 = make_policy('planner_pv2_tiles_va_t9', 1)
    for view, _ in _setup_views(18):
        assert bot.economic_ranking(view, view.seat)[0] == t9.choose(view, view.seat)


# ------------------------------------------------------------------ determinism
def test_scores_do_not_depend_on_worker_count():
    _weights()
    from catan_ai.bots import make_policy
    view, _ = _setup_views(23)[2]
    scores = []
    for workers in (1, 2):
        bot = _small(make_policy('planner_offer_accept', 1), workers=workers, candidates=2)
        scored, record = bot.placement_scores(view, view.seat)
        scores.append([(a, s) for a, s in scored])
    assert scores[0] == scores[1]


def test_non_setup_decisions_are_the_served_t9s():
    """Seat 0 = the search bot; a replay with T9 in seat 0 forced to the same setup settlements plays the
    identical game: the search leaves the served rng and offer state untouched."""
    _weights()
    from catan_ai.bots import make_policy

    def play(first):
        game = Game.new(list('abcd'), 24)
        bots = [make_policy('planner_pv2_tiles_va_t9', 24 * 17 + s + 1) for s in range(4)]
        if first is None:
            bots[0] = _small(make_policy('planner_offer_accept', 24 * 17 + 1))
        log, setups = [], list(first or [])
        while game.winner is None and game.turn < 60:
            s = game.current
            view = Observation.for_policy(game, s, bots[s])
            if s == 0 and game.phase == 'setup_settlement' and first is not None:
                action = setups.pop(0)
            else:
                action = bots[s].choose(view, s)
            log.append((s, action))
            game.apply(s, action)
        return log

    searched = play(None)
    chosen = [a for s, a in searched if s == 0 and a['type'] == 'build_settlement'][:2]
    assert play(chosen) == searched


# ------------------------------------------------------------------ declaration


def test_bridge_reply_carries_the_opening_record():
    """Codex HOLD @e651c6b: each setup decision's record (mode, ranking, fallback, seconds) reaches the receipt."""
    from tools.openhex.client import REFERENCE, LocalTable
    from tools.openhex.decide import Bridge
    if not REFERENCE.exists():
        pytest.skip('pinned OpenHex reference checkout absent')

    class Recording:
        diagnostics = {'setup': [], 'identity': {'ranking': 'p1'}}

        def choose(self, view, seat):
            action = view.actions[0]
            if view.phase == 'setup_settlement':
                self.diagnostics['setup'].append({'mode': 'single', 'ranking': 'p1', 'seconds': 0.1,
                                                  'chosen': action.get('vertex')})
            return action
    table = LocalTable(5)
    color = table.colors[0]
    bridge = Bridge(factory=lambda seed: Recording(), seed=1)
    reply = bridge.decide(table.view(color)['state'], color, table.static_board()['board'], game_id='g')
    assert reply['opening']['mode'] == 'single' and reply['opening']['identity'] == {'ranking': 'p1'}
