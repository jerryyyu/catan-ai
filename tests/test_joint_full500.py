import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_full500 as screen
from tools.openhex.arena import check_power


def test_full_fields():
    seen = set()
    for name in ('production', 'greedy', 'direct'):
        cfg = json.loads(screen.checked(name).read_bytes())
        ref = 'production' if name == 'production' else 'greedy'
        old = json.loads(screen.reference.SPEC.with_name(f'joint-172-ultra327-{ref}.json').read_bytes())
        assert check_power(cfg)['joint'] >= .8
        for key in ('analysis', 'power', 'gates', 'reference_fit', 'multiplicity', 'qualification'):
            assert cfg.get(key) == old.get(key)
        assert cfg['matchups'][1] == old['matchups'][1]
        assert cfg['matchups'][0]['opponents'] == old['matchups'][0]['opponents']
        factory = 'direct' if name == 'direct' else 'driver'
        assert cfg['matchups'][0]['candidate'] == f'plugin:scripts.joint_full500:{factory}:runs/u500'
        start, count = cfg['seeds']
        assert cfg['smoke_seed'] == start + count
        block = set(range(start, start + count + 1))
        assert not seen & block
        seen.update(block)
