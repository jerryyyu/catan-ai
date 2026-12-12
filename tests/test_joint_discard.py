from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_discard import Bridge, Probe, choice  # noqa: E402
from scripts.joint_openhex import menu  # noqa: E402


def test_bridge_assembles_one_ranked_bundle_and_hides_opponent_cards(monkeypatch):
    monkeypatch.setattr('scripts.joint_beam.model_scores',
                        lambda model, obs, moves, offer: list(range(len(moves))))
    seen = []
    for resource in RESOURCES[:2]:
        g = Game.new(list('abcd'), 172267)
        while g.phase.startswith('setup'):
            g.apply(g.current, g.legal_actions(g.current)[0])
        seat = g.current
        g.phase = 'discard'
        g.robber_actor = seat
        g.discard_remaining = {seat: 5}
        g.players[seat].resources = dict.fromkeys(RESOURCES, 2)
        g.players[(seat+1)%4].resources = {r: int(r == resource)*4 for r in RESOURCES}
        options = menu('discard', Observation.from_game(g, seat))
        bot = Probe(type('Stub', (), {'eval': lambda self: self})(), read_history=lambda: (0, ()))
        out = Bridge()._discard(g, bot, seat, dict(events=()))
        assert choice(dict(out, decision='discard'), options) == len(options)-1
        assert not bot.plan
        seen.append(bot.inputs)
    assert seen[0] == seen[1]


def test_fallback_invalidates_even_matching_discard():
    options = [dict(type='discard', resources={'ore': 4})]
    reply = dict(decision='discard', engine_action=options[0], action=dict(type='discardResources'))
    with pytest.raises(ValueError):
        choice(dict(reply, fallback='outside legal set'), options)
    with pytest.raises(ValueError):
        choice(reply, [])
