"""Public discards (the OpenHex rule) as a native rules flag: ``Game.public_discards``.

OpenHex (pinned 77febb9f) applies a seat's whole discard as one ``discardResources`` action and emits one
``resourcesDiscarded`` event listing the cards (``openhex/engine.py`` ``_exec_discard_resources``);
``services/hidden_info.filter_event_for_player`` strips only ``devCardBought.card`` and uninvolved seats'
``resourceStolen.resource``, so every seat and spectators see which cards were discarded. Native play keeps
the original rule (only the discarder sees its card) unless ``public_discards=True``.
"""
from copy import deepcopy
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys

import pytest

from catan_ai.card_planner import resource_estimates
from catan_ai.engine import Game, Resource, RESOURCES
from catan_ai.sim import play_game

pytestmark = pytest.mark.usefixtures('fitted')
ROOT = Path(__file__).resolve().parents[1]

# Two seeded games of a history-reading lineup, hashed over every viewer's public state (events included) and
# every action. The pin was computed at 0aa074f, before the policies were consolidated: flag-off games replay it.
LINEUP = ('planner_offer_accept', 'tactical', 'heuristic', 'planner_offer_accept')
PRE_FLAG_DIGEST = '1dcd3c141e3a646a43d1268690c408d54762fa3ece9b246d98c8c2e372030a2f'
DIGEST_CODE = '''
import hashlib, json
from catan_ai.engine import Game
from catan_ai.bots import make_policy
from catan_ai.observation import Observation


def lineup_digest(lineup, **flags):
    digest = hashlib.sha256()
    discards = 0
    for seed in (1400002, 1400005):
        game = Game.new(['a', 'b', 'c', 'd'], seed, **flags)
        bots = [make_policy(name, seed + i) for i, name in enumerate(lineup)]
        for step in range(10000):
            digest.update(json.dumps([game.public_state(i) for i in (0, 1, 2, 3, None)], sort_keys=True).encode())
            if game.winner is not None:
                break
            seat = game.current
            view = Observation.for_policy(game, seat, bots[seat])
            action = bots[seat].choose(view, seat)
            discards += action['type'] == 'discard'
            digest.update(json.dumps(action, sort_keys=True).encode())
            game.apply(seat, action)
    return digest.hexdigest(), discards
'''
namespace = {}
exec(DIGEST_CODE, namespace)
lineup_digest = namespace['lineup_digest']


def _random_game(seed, public_discards, steps=4000):
    """A seeded random game whose moves never read history, so flag-on and flag-off games are identical."""
    game = Game.new(['a', 'b', 'c', 'd'], seed, public_discards=public_discards)
    rng = random.Random(seed)
    for _ in range(steps):
        if game.winner is not None:
            break
        seat = game.current
        actions = [a for a in game.legal_actions(seat) if a['type'] != 'offer_trade']
        ends = [a for a in actions if a['type'] == 'end_turn']
        game.apply(seat, rng.choice(ends * 3 + actions))
    return game


def test_flag_defaults_off_and_survives_copies():
    assert Game.new(['a', 'b', 'c', 'd'], 1).public_discards is False
    game = Game.new(['a', 'b', 'c', 'd'], 1, public_discards=True)
    for copy in (game.clone(), game.clone(copy_rng=True, copy_events=True), deepcopy(game),
                 pickle.loads(pickle.dumps(game))):
        assert copy.public_discards is True


@pytest.mark.parametrize('seed', [11, 12, 13])
def test_observation_boundary_reveals_only_discards(seed):
    """Flag on vs off on the same game: every viewer's state is unchanged except that each discard event
    carries the discarded card for everyone. Opponent hands, other seats' steals and drawn cards stay hidden."""
    off, on = _random_game(seed, False), _random_game(seed, True)
    assert [e['public']['action'] for e in off.events] == [e['public']['action'] for e in on.events]
    revealed = 0
    for viewer in (0, 1, 2, 3, None):
        state_off, state_on = off.public_state(viewer), on.public_state(viewer)
        events_off, events_on = state_off.pop('events'), state_on.pop('events')
        assert state_on == state_off
        for p in state_on['players']:
            if p['seat'] != viewer:
                assert p['resources'] is None and p['development'] is None
        assert len(events_on) == len(events_off)
        for i, (a, b) in enumerate(zip(events_off, events_on)):
            if b['action']['type'] != 'discard':
                assert a == b
                if b['action']['type'] == 'steal' and viewer not in (b['seat'], b['action']['victim']):
                    assert 'resource_deltas' not in b
                if b['action']['type'] == 'buy_development' and viewer != b['seat']:
                    assert 'drawn_card' not in b
                continue
            assert b['action'] == {'type': 'discard'}
            # Exactly what the discarder alone saw with the flag off: one card off its own hand, nothing else.
            deltas = b['resource_deltas']
            assert deltas == off.events[i]['private'][b['seat']]['resource_deltas']
            assert all(not d for s, d in enumerate(deltas) if s != b['seat'])
            assert list(deltas[b['seat']].values()) == [-1]
            assert {k: v for k, v in b.items() if k != 'resource_deltas'} == \
                {k: v for k, v in a.items() if k != 'resource_deltas'}
            if viewer == b['seat']:
                assert a['resource_deltas'] == deltas
            else:
                assert 'resource_deltas' not in a
                revealed += 1
    assert revealed


def test_public_discard_deltas_match_the_hidden_card():
    game = _random_game(11, True)
    hidden = _random_game(11, False)
    for event, private in zip(game.events, hidden.events):
        if event['public']['action']['type'] == 'discard':
            assert event['private'] == {}
            assert event['public']['resource_deltas'] == private['private'][private['public']['seat']]['resource_deltas']


def test_tracker_folds_public_discards_exactly():
    """Constructed sequence: seat 1 gains a known hand, an unseen steal blurs it, then it discards.
    Public discards subtract the exact cards; hidden ones subtract proportionally."""
    def event(seat, kind, counts, deltas=None, **action):
        out = {'seat': seat, 'action': {'type': kind, **action}, 'counts': counts}
        if deltas is not None:
            out['resource_deltas'] = deltas
        return out

    base = [event(0, 'roll', [0, 8, 0, 0], [{}, {'lumber': 2, 'brick': 2, 'ore': 4}, {}, {}])]
    discards = [event(1, 'discard', [0, 7 - i, 0, 0], [{}, {'ore': -1}, {}, {}] if public else None)
                for public in (True, False) for i in range(4)]
    exact = resource_estimates(base + discards[:4])[1]
    assert exact == {Resource.LUMBER: 2.0, Resource.BRICK: 2.0, Resource.WOOL: 0.0, Resource.GRAIN: 0.0,
                     Resource.ORE: 0.0}
    blurred = resource_estimates(base + discards[4:])[1]
    assert blurred[Resource.ORE] > 1.0 and sum(blurred.values()) == pytest.approx(4.0)
    # A blurred hand (unseen steal of one card) still folds the public discard's exact card.
    steal = event(2, 'steal', [0, 7, 1, 0], victim=1)
    after = resource_estimates(base + [steal, event(1, 'discard', [0, 6, 1, 0], [{}, {'ore': -1}, {}, {}])])[1]
    before = resource_estimates(base + [steal])[1]
    assert after[Resource.ORE] == pytest.approx(before[Resource.ORE] - 1)
    assert after[Resource.LUMBER] == pytest.approx(before[Resource.LUMBER])


@pytest.mark.parametrize('seed', [11, 12])
def test_tracker_error_drops_with_public_discards(seed):
    """End to end through the engine (fixed seeds): summed over viewers, tracked opponent hands end no further
    from the truth with public discards (the hidden-discard fold spreads each discard over the whole hand)."""
    on, off = _random_game(seed, True), _random_game(seed, False)
    truth = [p.resources for p in on.players]

    def error(game):
        total = 0.0
        for viewer in range(4):
            estimates = resource_estimates(game.observed_events(viewer))
            total += sum(abs(estimates[s][r] - truth[s][r]) for s in range(4) if s != viewer for r in RESOURCES)
        return total
    assert error(on) <= error(off) + 1e-9


def test_flag_off_replays_pre_flag_games():
    """Old recorded games replay identically: default and explicit flag-off games hash to the pin taken on
    the source before the flag existed (the flag-on digest differs: test_public_discards_python_cython_parity)."""
    digest, discards = lineup_digest(LINEUP, public_discards=False)
    assert discards and digest == PRE_FLAG_DIGEST
    assert Game.new(['a', 'b', 'c', 'd'], 1).public_discards is False
    cheap = ['tactical', 'heuristic', 'random', 'heuristic']
    off, default = play_game(cheap, 1400002, public_discards=False), play_game(cheap, 1400002)
    assert (off.winner, off.turns, off.points) == (default.winner, default.turns, default.points)


def test_public_discards_python_cython_parity(engine_env):
    if not (ROOT / 'src/catan_ai/_native_manifest.json').exists():
        if os.environ.get('CATAN_ENGINE') == 'cython':
            pytest.fail('compiled test job requires native build')
        pytest.skip('optional native build absent')
    code = DIGEST_CODE + f'print(lineup_digest({LINEUP!r}, public_discards=True))\n'
    out = {}
    for backend in ('python', 'cython'):
        run = subprocess.run([sys.executable, '-c', code + 'from catan_ai.engine import BACKEND; print(BACKEND)'],
                             env=engine_env(backend), capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        out[backend], used = run.stdout.strip().splitlines()
        assert used == backend
    assert out['python'] == out['cython']
    digest, discards = eval(out['python'])
    assert discards and digest != PRE_FLAG_DIGEST
