"""GoodSettler speed work must not change any action: pinned action-log hashes, exact view filter."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex.client import REFERENCE  # noqa: E402
from tools.openhex.goodsettler import HOME  # noqa: E402

GS = 'plugin:tools.openhex.goodsettler:make:uniform'

# SHA-256 of the full table log (every seat's submitted action, in order) of four GoodSettler seats at rotation 0,
# recorded by scripts/gs_speed.py on main cd22f99 before the speed changes (runs/gs-speed/baseline-x4.json, 50 seeds).
PINNED = {
    18290000: '62ff43903b3c7fb5c38627ec9294708d72b77d7b0bbfc911aad750d1631f513c',
    18290001: '8ecbebfe306847c5a002e98cd037c7d6d1ba5ab120bec3545ed43a413c950319',
    18290002: '17037e4f87a6f0ac9b655f9d53bfd1a0da459c0a9c2f80b6763e5325aa2c4971',
}


@pytest.mark.skipif(not REFERENCE.exists() or not (HOME / 'weights/model.safetensors').exists(),
                    reason='requires local GoodSettler weights and the reference engine')
@pytest.mark.parametrize('seed', sorted(PINNED))
def test_goodsettler_actions_match_pre_optimization_log(seed):
    from tools.openhex.arena import play_game
    logs = []
    row, _ = play_game(seed, 0, [GS] * 4, 5000, capture_replay=lambda table: logs.append(table.log))
    assert row['healthy'] and logs
    digest = hashlib.sha256(json.dumps(logs[0], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert digest == PINNED[seed]


@pytest.mark.skipif(not REFERENCE.exists(), reason='requires the reference engine')
def test_filtered_view_equals_pinned_filter_through_a_game():
    from tools.openhex.arena import NativeRandomBot
    from tools.openhex.client import LocalTable, _filter_pinned, filtered_view, hidden_info
    assert _filter_pinned()
    table = LocalTable(7, max_actions=400)
    for color in table.colors:
        table.seats[color] = NativeRandomBot(table, color, 7)
    checked = 0
    while table.state.winner is None and table.actions < 400:
        state_json = table._to_json(table.state)
        table._strip(state_json)
        before = json.dumps(state_json, sort_keys=True)
        for color in table.colors:
            assert filtered_view(state_json, color) == hidden_info().filter_state_for_player(state_json, color)
            expected = hidden_info().filter_state_for_player(state_json, color)
            table._rename(expected)
            assert table.view(color)['state'] == expected
        assert json.dumps(state_json, sort_keys=True) == before   # the cached projection is never mutated
        checked += 1
        n = table.actions
        for color in table.actors():
            table.seats[color].step()
        if table.actions == n:
            break
    assert checked > 50
