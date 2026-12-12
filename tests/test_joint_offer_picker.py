from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_offer_picker import Bundle, JointModel, board_layout, rerank, summarize  # noqa: E402


def test_broadcast_ranking_retains_production_partners():
    game = Game.new(list('abcd'), 172)
    view = Observation.from_game(game, game.current)
    model = JointModel(board_layout(), width=16).eval()
    bundle = Bundle(16).eval()
    offers = [(1., dict(type='offer_trade', recipient=(view.seat+i+1) % 4, give={'brick': 1}, receive={r: 1}))
              for i, r in enumerate(('ore', 'wool'))]
    assert rerank(view, (), [], model, bundle) == []
    assert rerank(view, (), offers[:1], model, bundle) == offers[:1]
    ranked = rerank(view, (), offers, model, bundle)
    assert sorted(map(id, ranked)) == sorted(map(id, offers))
    changed = [(gain, dict(m, recipient=None)) for gain, m in offers]
    assert [m['receive'] for _, m in ranked] == [m['receive'] for _, m in rerank(view, (), changed, model, bundle)]


def test_empty_and_unreachable_offers_count_against_coverage():
    miss = dict(candidates=0, asks_multiple=True, covered=False, original=False, revised=False, ms=0.)
    hit = dict(miss, candidates=2, asks_multiple=False, covered=True, revised=True, ms=3.)
    games = {i: [miss, hit, dict(miss, candidates=1)] for i in range(10)}
    cfg = dict(seed=1, bootstrap=100, games=10, minimum_gain=.01, p95_ms=100)
    result = summarize(games, cfg)
    assert result['passed'] and result['coverage'] == result['revised'] == 1/3
    assert result['empty'] == 10 and result['multi'] == 20 and result['reranked'] == 10
    assert not summarize(games, dict(cfg, p95_ms=2))['passed']
