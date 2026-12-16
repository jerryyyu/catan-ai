"""scripts/bind_cython_checkpoint.py parity policies: the tiles-value reference runs on t15c, not T9."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import bind_cython_checkpoint as bind  # noqa: E402
import trace_parity  # noqa: E402

T15C = 'tiles_ref:checkpoints/value-t15c'


def _root(tmp_path, *names):
    (tmp_path / 'checkpoints').mkdir()
    for name in names:
        (tmp_path / 'checkpoints' / name).touch()
    return tmp_path


@pytest.mark.parametrize('present, expected', [
    (('value_tiles_v1.npz', 'value-t15c.npz'), ['planner_offer_accept', 'planner_pv2_tiles', T15C]),
    (('value_tiles_v1.npz', 'value-t15c.npz', 'value_tiles_va_t9.npz'),
     ['planner_offer_accept', 'planner_pv2_tiles', T15C]),
    (('value-t15c.npz',), ['planner_offer_accept', T15C]),
    (('value_tiles_v1.npz', 'value_tiles_va_t9.npz'),
     ['planner_offer_accept', 'planner_pv2_tiles', 'planner_pv2_tiles_va_t9']),
    (('value_tiles_v1.npz',), ['planner_offer_accept', 'planner_pv2_tiles']),
])
def test_parity_policies_need_no_t9(tmp_path, present, expected):
    assert bind.parity_policies(_root(tmp_path, *present)) == expected


def test_no_tiles_net_is_refused(tmp_path):
    with pytest.raises(SystemExit, match='no tiles value net'):
        bind.parity_policies(_root(tmp_path))


def test_engine_mismatch_fails_the_bind(tmp_path, monkeypatch):
    import catan_ai.engine
    import catan_ai.parameter_planner as pp
    expected = json.loads(pp.SERVED_CHECKPOINT.read_text())['compatibility']['trace_sha256']
    monkeypatch.setattr(catan_ai.engine, 'BACKEND', 'cython')
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', 'restored-after-test')   # main() sets it for the bind
    monkeypatch.setattr(pp, 'compatibility_digest', lambda plan: expected)
    monkeypatch.setattr(bind, 'parity_policies', lambda: ['planner_offer_accept', T15C])

    def traces(engine, policies, seeds, model=None):
        game = ['0123456789abcdef', 0, 80] if engine == 'python' else ['fedcba9876543210', 0, 80]
        return {p: {s: game for s in seeds} for p in policies}, {p: 1.0 for p in policies}

    monkeypatch.setattr(bind, 'traces', traces)
    out = tmp_path / 'bound.json'
    with pytest.raises(SystemExit, match='differ'):
        bind.main(['--out', str(out)])
    assert not out.exists() and not out.with_suffix('.receipt.json').exists()


def test_tiles_reference_is_the_value_arm_policy(monkeypatch):
    """With T9 as its net the reference policy plays ``planner_pv2_tiles_va_t9`` move for move."""
    stem = ROOT / 'checkpoints' / 'value_tiles_va_t9'
    if not Path(f'{stem}.npz').exists():
        pytest.skip('local T9 export absent')
    import scripts.value_swap_seat as swap
    from catan_ai.tiles_value import load_tiles_value_net
    monkeypatch.setattr(swap, 'load_net', lambda s: load_tiles_value_net(stem))
    seeds = [4100001, 4100002]
    served = trace_parity.main(['planner_pv2_tiles_va_t9'], seeds)['planner_pv2_tiles_va_t9']
    ref = trace_parity.main(['tiles_ref:t9'], seeds)['tiles_ref:t9']
    served.pop('seconds'), ref.pop('seconds')
    assert ref == served


def test_tiles_reference_checks_pins_before_loading():
    with pytest.raises(ValueError, match='unpinned'):
        trace_parity.build('tiles_ref:checkpoints/value_tiles_va_t9', 1)
