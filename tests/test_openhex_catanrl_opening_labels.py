import json
from pathlib import Path

import pytest

from scripts.openhex_catanrl_opening_labels import label, opening
from tools.openhex.client import REFERENCE

FIXTURE = Path(__file__).parent / 'fixtures/openhex/archive/replays/33530b7f8a7a4ab4.json'


@pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='pinned OpenHex is not installed')
def test_opening_labels_verify_masks_and_redact_private_state():
    replay = json.loads(FIXTURE.read_text())
    _, choices = opening(replay, verify_masks=True)
    assert len(choices) == 16
    assert [row['phase'] for row in choices] == ['setup_settlement', 'setup_road'] * 8
    assert [row['seat'] for row in choices] == [seat for seat in (0, 1, 2, 3, 3, 2, 1, 0) for _ in range(2)]
    assert (len(choices[0]['legal_actions']), len(choices[1]['legal_actions'])) == (54, 3)
    assert all(0 <= row['chosen'] < len(row['legal_actions']) for row in choices)
    # Second placements give opponents cards before the last seat decisions.
    saw_opponent_resources = False
    for row in choices:
        view = row['view']
        color = replay['turnOrder'][row['seat']]
        assert set(view['devCardDeck']) == {'remaining'}
        for player in view['players']:
            if player['color'] == color:
                continue
            saw_opponent_resources |= player['handSize'] > 0
            assert all(not player[key] for key in ('hand', 'devCards', 'devCardsBoughtThisTurn'))
            assert player['devCardCount'] == 0
    assert saw_opponent_resources


def test_opening_labels_skip_games_with_unknown_teacher_fallbacks():
    assert label(({'seed': 7}, b'invalid replay', 1), verify_masks=True) is None
