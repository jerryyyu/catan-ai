from pathlib import Path
import json
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_u158 as screen  # noqa: E402
from scripts.joint_beam import beam  # noqa: E402
from tools.openhex.arena import check_power  # noqa: E402


def test_no_value_rerank():
    moves = [{'type': 'build_road'}, {'type': 'end_turn'}]
    for i in range(2):
        scores = [-2., -2.]
        scores[i] = -0.1
        assert beam(SimpleNamespace(seat=1), moves, scores, None, None, 1, 1) == moves[i]


def test_disjoint_powered_and_same_model():
    used = set()
    for field in ('production', 'greedy'):
        cfg = json.loads(screen.spec(field).read_bytes())
        assert cfg['status'] == 'withdrawn'
        assert check_power(cfg)['joint'] >= .8
        start, count = cfg['seeds']
        block = set(range(start, start+count))
        assert cfg['smoke_seed'] not in block
        block.add(cfg['smoke_seed'])
        assert not used & block
        used |= block
        a, b = cfg['matchups']
        assert a['candidate'] == 'plugin:scripts.joint_u158:driver:runs/u158'
        assert a['opponents'] == b['opponents'] and len(a['opponents']) == 3
        assert b['candidate'] == 'ours:planner_pv2_tiles_va_p1_oh_et_t12s'
        assert cfg['fit']['checkpoint'] == '31d59bb7c04a734c3adc360bbac889015be13e029532965860a6c03d00c27d0d'
        assert cfg['artifacts'] == json.loads(screen.spec('production').read_bytes())['artifacts']


def test_greedy_recovery_is_not_clean(monkeypatch):
    monkeypatch.setattr(screen, 'healthy', lambda row: True)
    row = dict(rotation=1, winner_position=2, candidate_won=False,
               plugin_diagnostics={str(i): dict(errors=0, native_fallbacks=0, replay_mismatches=0)
                                   for i in (0, 2, 3)})
    screen.validate(row, 'greedy')
    row['plugin_diagnostics']['3']['native_fallbacks'] = 1
    with pytest.raises(ValueError, match='seat failure'):
        screen.validate(row, 'greedy')
