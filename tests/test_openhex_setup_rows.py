"""OpenHex setup rows (scripts/openhex_setup_rows.py; experiments/openhex-setup-rows-v1.json): P1-encoded setup
afterstates with the right labels on the fixture replays, the shared game split with openhex-rows-v1, and the shards.

Everything that folds skips when ``runs/external/openhex`` is absent (``scripts/openhex_build.py``); the shard
tests also need NumPy.
"""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from scripts import openhex_replay_rows as ohr

ARCHIVE = ROOT / 'tests' / 'fixtures' / 'openhex' / 'archive'
IDS = sorted(p.stem for p in (ARCHIVE / 'replays').glob('*.json'))
DECL = json.loads((ROOT / 'experiments' / 'openhex-setup-rows-v1.json').read_text())


# ------------------------------------------------------------------------------------------------- declaration / split


def test_split_is_by_game_and_test_games_never_train():
    sel = ohr.select(ARCHIVE, DECL)
    assert set(sel['train']).isdisjoint(sel['test']) and sorted(sel['train'] + sel['test']) == sorted(IDS)
    thr = DECL['openhex']['test_first_byte_below']
    assert all(ohr.is_test(g, thr) for g in sel['test']) and not any(ohr.is_test(g, thr) for g in sel['train'])
    lo, n = sel['split']['train']
    assert sel['split']['test'][0] == lo + n         # test indices follow train indices: no index is in both blocks
