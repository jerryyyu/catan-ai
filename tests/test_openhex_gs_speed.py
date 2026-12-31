"""GoodSettler speed work must not change any action: pinned action-log hashes."""
import hashlib
import json

import pytest


from tools.openhex.client import REFERENCE
from tools.openhex.goodsettler import HOME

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


# Each case passed the intersection-only compare() of a5f6430; all must fail now.
