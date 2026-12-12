from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.tactical import public_projection  # noqa: E402
from scripts import joint_blend_plan as bp  # noqa: E402


def position():
    game = Game.new(list('abcd'), 172)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase = 'actions'
    game.rolled = 6
    game.players[game.current].resources = {r: 4 for r in RESOURCES}
    return Observation.from_game(game, game.current)


def test_visible_only_and_purchase():
    v = position()
    w = public_projection(v)
    other = (v.seat+1)%4
    w.players[other].resources = {r: 9 for r in RESOURCES}
    w.players[other].development = [('knight', -1)]*3
    w.players[v.seat].pay('development')
    path = [dict(type='buy_development')]
    events = (dict(seat=other, action=dict(type='play_development', card='knight')),)
    rows = list(bp.variants(v, w, path, events))
    assert len(rows) == 5 and sum(p for p, _ in rows) == pytest.approx(1)
    assert next(p for p, o in rows if o.players[v.seat].development == ('knight',)) == pytest.approx(13/24)
    for _, obs in rows:
        assert obs.players[other] == v.players[other]
        assert obs.events == (*events, dict(seat=v.seat, action=path[0]))
        assert obs.players[v.seat].development_count == 1
        assert obs.rolled == 6 and obs.setup_index == v.setup_index
    assert not w.players[v.seat].development
    with pytest.raises(ValueError):
        list(bp.variants(v, w, path*2, events))


def test_weighted_win_and_batch(monkeypatch):
    v = position()
    w = public_projection(v)
    w.players[v.seat].cities = {10, 11, 12}
    w.players[v.seat].development = [('victory_point', -1)]
    v = Observation.from_game(w, v.seat, include_events=False)
    assert w.players[v.seat].points == 9
    path = [dict(type='buy_development')]

    class Stub:
        def _score_sequences(self, *args, **kwargs):
            return [([], 0., w), (path, -.1, w)]

    calls = []

    def predict(model, weights, views):
        calls.append(len(views))
        return np.full(len(views), .2)

    monkeypatch.setattr(bp, 'corrected', predict)
    scorer = bp.Blend(Stub(), None, None, None)
    result = scorer._score_sequences(v, v.seat, [[], path], w)
    assert calls == [5]
    assert bp.probability(result[0][1]) == pytest.approx(.35)
    assert bp.probability(result[1][1]) == pytest.approx((bp.probability(-.1)+.2*20/24+4/24)/2)
    assert scorer.changed == 1


def test_bad_seal(tmp_path):
    path = tmp_path/'bad'
    path.write_bytes(b'bad')
    with pytest.raises(ValueError, match='artifact mismatch'):
        bp.policy(None, path, path)


def test_frozen_beam():
    import os
    from catan_ai.bots import make_policy
    from scripts.joint_routing import PRODUCTION
    if not os.getenv('BLEND_RECEIPT'):
        pytest.skip('requires frozen DEV receipt and local model exports')
    bot = bp.policy(make_policy(PRODUCTION, 172), os.environ['BLEND_RECEIPT'], os.environ['BLEND_CHECKPOINT'])
    v = position()
    s = bot.scorer
    seqs = [[]]+[[a] for a in v.actions if bp.predictable(a) or a['type']=='buy_development']
    out = s._score_sequences(v, v.seat, seqs, s._world(v))
    assert len(out) == len(seqs) > 2
    assert all(np.isfinite(z) for _, z, _ in out)
    _, base, _ = s.production._score_sequences(v, v.seat, [[]])[0]
    direct = bp.corrected(bot.model, s.weights, [v])[0]
    assert bp.probability(out[0][1]) == pytest.approx((bp.probability(base)+direct)/2, abs=1e-6)
    assert bot.pick('actions', v, v.seat, max_offers=0).action in v.actions
    assert s.decisions == 2
