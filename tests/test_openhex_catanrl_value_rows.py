from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path

import pytest

from scripts._worker_env import single_thread_blas
from scripts.openhex_catanrl_value_rows import run_split
from tools.openhex.client import REFERENCE

FIXTURES = Path(__file__).parent / 'fixtures/openhex/archive/replays'


@pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='requires pinned OpenHex')
@pytest.mark.parametrize(('turns', 'fast_copy'), [(None, False), (2, True)])
def test_export_matches_previous_bytes_with_more_workers_than_shards(tmp_path, turns, fast_copy):
    batch = []
    for index, game_id in enumerate(('33530b7f8a7a4ab4', '4663555a74684eee')):
        replay = json.loads((FIXTURES / f'{game_id}.json').read_text())
        replay['seed'] = 134 + index
        for seat, player in enumerate(replay['players']):
            bot = f'greedy-seat-{seat}'
            if player['botId'] == replay['winnerBotId']:
                replay['winnerBotId'] = bot
            player['botId'] = bot
        raw = json.dumps(replay).encode()
        batch.append(({'id': game_id, 'index': index, 'split': 'train',
                       'sha256': sha256(raw).hexdigest()}, raw))

    previous = tmp_path / 'original'
    previous.mkdir()
    current = tmp_path / 'current'
    current.mkdir()
    with single_thread_blas(3), ProcessPoolExecutor(max_workers=3,
                                                    mp_context=multiprocessing.get_context('spawn')) as pool:
        shard_result = run_split(pool, iter(batch), previous, 'train', (0, len(batch)), 64, 1, turns, fast_copy)
        game_result = run_split(pool, iter(batch), current, 'train', (0, len(batch)), 64, 3, turns, fast_copy)

    assert game_result == shard_result
    stem, = game_result[0]
    for suffix in ('.npz', '.json'):
        assert (previous / (stem + suffix)).read_bytes() == (current / (stem + suffix)).read_bytes()
