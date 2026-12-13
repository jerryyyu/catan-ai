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


def test_stored_controls_join_by_seed_and_weight_by_turns():
    roles = [('t13-0', 1), ('t13-1', 2)]
    stored = {'1': [1, .25, 1, .2, .8], '2': [3, .75, 3, .6, 2.4]}
    games = {'2': [3, .9, 4, .3, 1.5], '1': [1, .3, 2, .1, .5]}
    data = dict(rows=4, games=2, brier=[.25, .2], nll=[1., .8])
    fit = dict(overall=data, dev=dict(t13=data))
    report = {k: dict(metrics=dict(end_brier=dict(original=.25), end_nll=dict(original=1.)))
              for k in ('all', 't13')}
    a.add_comparators(roles, games, report, stored, fit)
    for source in report.values():
        metrics = source['metrics']
        assert metrics['end_brier']['vs_original']['gain'] == pytest.approx(.15)
        assert metrics['end_brier']['vs_polish']['gain_ci95'] == pytest.approx([.1, .1])
        assert metrics['end_nll']['vs_polish']['gain'] == pytest.approx(.3)
        assert metrics['end_nll']['vs_original']['gain_ci95'] == pytest.approx([.5, .5])
    with pytest.raises(ValueError, match='unmatched polish'):
        a.add_comparators(roles, games, report, {'1': stored['1']}, fit)
    with pytest.raises(ValueError, match='unmatched handoffs'):
        a.add_comparators(roles, games, report, {'1': stored['2'], '2': stored['1']}, fit)
    report['all']['metrics']['end_brier']['original'] = .3
    with pytest.raises(ValueError, match='inconsistent stored'):
        a.add_comparators(roles, games, report, stored, fit)


def test_publish_once_with_audit_pin(tmp_path, monkeypatch):
    path = tmp_path/'audit.json'
    revision = dict(head='a'*40, dirty=False)
    monkeypatch.setattr(a.d, 'source_revision', lambda: revision)
    digest = a.write_report(path, {'test': 1}, revision)
    assert a.pinned(path, digest) == dict(test=1, audit_revision=revision)
    with pytest.raises(FileExistsError):
        a.write_report(path, {'test': 2}, revision)
    for change in (dict(dirty=True), dict(head='b'*40)):
        with pytest.raises(ValueError, match='audit source'):
            a.write_report(tmp_path/'other.json', {}, {**revision, **change})
