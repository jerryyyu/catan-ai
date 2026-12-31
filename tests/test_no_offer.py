"""Opt-in Release 13 variant without proactive player-trade offers (src/catan_ai/no_offer.py) and its predeclared
screen (experiments/no-offer-dev.json): registry, production unchanged, no offers over fixture games, responses
still produced, and the declaration.

Game tests need NumPy and the local P1 and t12s weights (``checkpoints/value_tiles_va_{p1,t12s}.npz``, never
committed); they compose the mixin onto the T12s planner with E and T on (Release 13's base without the hybrid
policy prior). The Release 13 tests also need torch and ``checkpoints/u158.npz``."""
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
DECL = ROOT / 'experiments' / 'no-offer-dev.json'
R13 = 'planner_hybrid_158k'
VARIANT = 'planner_hybrid_158k_no_offer'
GREEDY = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


# ------------------------------------------------------------------------------------------------ declaration
def test_declaration_fields_gate_and_power():
    from tools.openhex.arena import check_power
    cfg = json.loads(DECL.read_bytes())
    assert cfg['kind'] == 'openhex-arena' and cfg['role'] == 'dev' and cfg['status'] in ('predeclared', 'ready')
    seats = {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}
    assert seats == {'crl-arm': (f'ours:{VARIANT}', [GREEDY] * 3), 'crl-ctl': (f'ours:{R13}', [GREEDY] * 3),
                     'prod-arm': (f'ours:{VARIANT}', [f'ours:{R13}'] * 3), 'prod-ctl': (f'ours:{R13}', [f'ours:{R13}'] * 3)}
    assert cfg['multiplicity'] == 1 and cfg['analysis']['alpha'] == 0.05
    assert [(g['field'], g['candidate'], g['control']) for g in cfg['gates']] == [('F-crl', 'crl-arm', 'crl-ctl')]
    assert cfg['reported'] == [{'field': 'F-prod', 'candidate': 'prod-arm', 'control': 'prod-ctl'}]
    gate = cfg['gates'][0]
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.015, 0.0, 2000, 0)
    assert gate['alternative'] == cfg['power']['alternative_effect'] > gate['min_point']
    assert gate['planning_sigma'] == cfg['power']['planning_sigma']
    power = check_power(cfg)   # refuses an underpowered design
    assert power['joint'] >= cfg['power']['power'] >= 0.8
    assert power['joint'] == cfg['power']['joint_pass_probability_at_alternative']
    assert 'native' in cfg['transfer_check']
    assert (cfg['tiles_dtype'], cfg['tiles_accel']) == ('float32', True)   # #323 default for new runs
    assert cfg['tiles_qualification']['games'] >= 1
    for key in ('launch', 'admit_only'):
        assert 'CATAN_TILES_ACCEL=1' in cfg['admission'][key] and 'scripts/cython_run.py' in cfg['admission'][key]


def test_declaration_seed_block_is_free_in_this_tree():
    lo, n = json.loads(DECL.read_bytes())['seeds']
    run = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'check_seed_blocks.py'), str(lo), str(lo + n - 1),
                          '--tree', str(ROOT), '--self', DECL.name], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
