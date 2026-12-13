from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_dense_audit as a  # noqa: E402


def test_recovery_vs_improvement():
    delta = a.effects({'p': [.5, 100]}, {'p': [1.3, 100]}, {'p': [.6, 100]})['p']
    assert delta['training_gain'] > 0 > delta['net_gain']
    assert delta['counter_gain'] + delta['training_gain'] == pytest.approx(delta['net_gain'])
    with pytest.raises(ValueError):
        a.effects({'p': [.5, 99]}, {'p': [.6, 100]}, {'p': [.6, 100]})


def test_sources_and_weighting():
    roles = [('a-1', 11), ('b-12', 22)]
    games = {'11': [1, .4, 2, .1, 1], '22': [9, .9, 9, 1.8, 18]}
    before, after = {}, {}
    for name, row in [('a', games['11']), ('b', games['22']), ('all', np.sum(list(games.values()), 0))]:
        n, b, l, c, m = row
        before[name] = dict(end_brier=[b/n, n], end_nll=[l/n, n])
        after[name] = dict(end_brier=[c/n, n], end_nll=[m/n, n])
    data = dict(original=before, before=before, after=after)
    out = a.audit(roles, games, data)
    assert out['all']['metrics']['end_brier']['training_gain'] == pytest.approx(-.06)
    assert out['all']['metrics']['end_nll']['training_gain_ci95'] == pytest.approx([-1., 1.])
    assert out['a']['metrics']['end_brier']['training_gain_ci95'] == pytest.approx([.3, .3])
    with pytest.raises(ValueError, match='unmatched'):
        a.audit(roles*2, games, data)
    games['11'][2] = 3
    with pytest.raises(ValueError, match='inconsistent'):
        a.audit(roles, games, data)


def test_bad_game_and_digest(tmp_path):
    with pytest.raises(ValueError):
        a.paired([[0, 0, 0, 0, 0]])
    receipt = tmp_path/'DONE.json'
    receipt.write_text('{}')
    with pytest.raises(ValueError):
        a.pinned(receipt, '0'*64)
