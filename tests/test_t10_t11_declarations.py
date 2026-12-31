"""The P1 screens and the T10/T11 data declarations agree with one another, and their seed blocks overlap no other."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_declarations_are_consistent():
    dev = json.loads((ROOT / 'experiments' / 'p1-dev.json').read_text())
    self_ = json.loads((ROOT / 'experiments' / 'p1-self-screen.json').read_text())
    assert self_['candidate'] == 'planner_pv2_tiles_va_p1' and self_['control'] == 'planner_pv2_tiles_va_t9'
    assert self_['panels'][0]['opponents'] == ['planner_pv2_tiles_va_t9'] * 3 and self_['panels'][0]['seed'] == 3400000
    js = {a: json.loads((ROOT / 'experiments' / f'jsettlers-p1-dev-{a}.json').read_text()) for a in ('t9', 'p1')}
    assert js['t9']['shards'] == js['p1']['shards'] == 4 and js['t9']['jsettlers']['seed'] == js['p1']['jsettlers']['seed'] == 20261121
    assert js['t9']['server']['port'] != js['p1']['server']['port']
    t10 = json.loads((ROOT / 'experiments' / 'value-data-t10.json').read_text())
    assert t10['policy'] == 'planner_pv2_tiles_va_t9_explore' and t10['seeds'] == [3500000, 100000]
    assert t10['split'] == {'train': [3500000, 95000], 'test': [3595000, 5000]}
    t11 = json.loads((ROOT / 'experiments' / 'value-data-t11.json').read_text())
    assert t11['policy'] == t10['policy'] and t11['seeds'] == [4000000, 400000]
    assert t11['split'] == {'train': [4000000, 380000], 'test': [4380000, 20000]}
    assert t11['seeds'][0] >= t10['seeds'][0] + t10['seeds'][1]  # disjoint from T10
    assert {k: t11[k] for k in ('max_turns', 'decision_rate', 'candidates', 'playouts', 'value_points', 'schema')} == \
        {k: t10[k] for k in ('max_turns', 'decision_rate', 'candidates', 'playouts', 'value_points', 'schema')}
    assert 'self_served' in dev['tables'] and 'jsettlers' in dev['tables']


# Evaluation blocks declared on open branches that are not on main yet (Codex HOLD @11c0780, #86): sealed
# unified-readout DEV screens (PR #84 width + T9 strength, PR #85 archive checkpoint). Recheck every branch with
# scripts/check_seed_blocks.py LO HI --self <config> before launching a new block.
RESERVED_OFF_MAIN = [(3640000, 3640127), (3641000, 3641399), (3642000, 3642047)]


@pytest.mark.parametrize('name', ['value-data-t10.json', 'value-data-t11.json'])
def test_data_blocks_overlap_no_declared_evaluation_block(name):
    from scripts.check_seed_blocks import overlaps
    first, count = json.loads((ROOT / 'experiments' / name).read_text())['seeds']
    last = first + count - 1
    # the encoder-v2 re-encode of the same games (value-v2-t1x.json) declares the same seeds by construction
    _, hits = overlaps(first, last, tree=ROOT, own={name, name.replace('value-data-', 'value-v2-')})
    assert hits == []
    assert not [r for r in RESERVED_OFF_MAIN if r[0] <= last and r[1] >= first]
