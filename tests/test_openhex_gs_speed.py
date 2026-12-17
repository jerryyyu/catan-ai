"""GoodSettler speed work must not change any action: pinned action-log hashes."""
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



def _sample(seeds=(1, 2, 3)):
    rows = [dict(seed=s, healthy=True, log_sha256=f'log{s}', gs_actions_sha256=f'gs{s}') for s in seeds]
    return dict(specs=[GS] * 4, per_game=rows)



def _unhealthy(sample):
    sample['per_game'][0]['healthy'] = False
    return sample


def _no_gs_hash(sample):
    sample['per_game'][1]['gs_actions_sha256'] = None
    return sample


def _no_log_hash(sample):
    sample['per_game'][1]['log_sha256'] = None
    return sample


def test_compare_passes_on_full_parity():
    from scripts.gs_speed import compare
    assert compare(_sample(), _sample())['pass']


# Each case passed the intersection-only compare() of a5f6430; all must fail now.
@pytest.mark.parametrize('a, b', [
    pytest.param(_sample(), _sample(seeds=(1,)), id='truncated-second-sample'),
    pytest.param(_sample(), _unhealthy(_sample()), id='unhealthy-row'),
    pytest.param(_sample(), _unhealthy(_sample(seeds=(1,))), id='lone-unhealthy-row'),
    pytest.param(_no_gs_hash(_sample()), _no_gs_hash(_sample()), id='missing-gs-hash'),
    pytest.param(_no_log_hash(_sample()), _no_log_hash(_sample(seeds=(1, 2, 3))), id='missing-log-hash'),
    pytest.param(_sample(), _sample(seeds=(1, 2, 4)), id='mismatched-seed-sets'),
    pytest.param(_sample(), _sample(seeds=(1, 2, 3, 3)), id='duplicate-seed'),
    pytest.param(_sample(), dict(_sample(), specs=['other'] + [GS] * 3), id='different-specs'),
])
def test_compare_refuses_partial_parity(a, b):
    from scripts.gs_speed import compare
    result = compare(a, b)
    assert not result['pass'] and result['problems']
