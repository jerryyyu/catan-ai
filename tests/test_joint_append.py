from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_append import eligible, producers, recipe  # noqa: E402


def test_cut_before_removing_fallback_and_never_backfill():
    def game(seed, **kwargs):
        return dict(dict(seed=seed, exported=True, healthy=True, truncated=False, crash=None,
                         winner_position=1, native_fallbacks=0, rejected=[0]*4), **kwargs)
    rows = [game(1, exported=False), game(2), game(3, native_fallbacks=1), game(4)]
    assert eligible(rows, 2) == [(2, 'greedy-seat-1')]
    with pytest.raises(ValueError):
        eligible(rows, 0)
    for bad in [game(2, rejected=[0, 1, 0, 0]), game(3, healthy=False), game(4, truncated=True)]:
        with pytest.raises(ValueError):
            eligible([bad], 1)


def test_excludes_unsealed_existing_and_held_out_shards(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    for lane, cache, names in [
        ('static-replay', 'future1/cache', ['greedy-184', 'greedy-185']),
        ('legacy', 'cache3', ['t10-0', 't10-949', 't10-950']),
        ('t14', 'cache1', ['t14-9', 't14-10']),
        ('cache-perf', 'scale1/cache', ['t13-75', 't13-76', 'greedy-120']),
    ]:
        for name in names:
            folder = tmp_path/f'catan-ai-joint-{lane}-172'/'runs'/cache/name
            folder.mkdir(parents=True)
            if name != 't14-9':
                (folder/'DONE.json').touch()
    observed = {path.parent.name for _, _, _, path, _ in producers(tmp_path, recipe('continue'))}
    assert observed == {'greedy-184', 't10-949', 't13-75'}
