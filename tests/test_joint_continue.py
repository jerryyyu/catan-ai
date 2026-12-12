import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_continue import check_lineage, compare, panels  # noqa: E402


def test_public_revision_preserves_game_identity_and_roles(tmp_path):
    old = dict(inputs=['public-0'], dev_modulus=20, dev_residue=19,
               seal_sha256={'public-0': 'before'}, seed_sha256={'public-0': 'same'})
    cfg = dict(old, counter_revision='rev', inputs=['public-0', 'greedy-1'], seal_sha256={'public-0': 'after'})
    a, b = tmp_path/'a', tmp_path/'b'
    data = dict(outcomes=[dict(seed=19, winner=0, game_id='a')], excluded=[], input_sha256='raw',
                revision=dict(head='rev', dirty=False))
    for folder in (a, b):
        (folder/'public-0').mkdir(parents=True)
        (folder/'public-0/DONE.json').write_text(json.dumps(data))
    check_lineage(a, b, old, cfg)
    with pytest.raises(ValueError, match='split'):
        check_lineage(a, b, old, dict(cfg, dev_residue=18))
    data['outcomes'][0]['game_id'] = 'b'
    (b/'public-0/DONE.json').write_text(json.dumps(data))
    with pytest.raises(ValueError, match='game identity'):
        check_lineage(a, b, old, cfg)
    assert panels([('public-0', 19), ('greedy-1', 39)], old) == {
        'prior/public': [('public-0', 19)], 'added/greedy': [('greedy-1', 39)]}


def test_added_gain_requires_both_value_heads_and_prior_retention():
    cfg = dict(minimum_gain=.005, max_regression=.01, minimum_relative_nll_gain=.05)
    m = dict(n=100, uniform=2, masked=3, relative_gain=.5, nll=1., value_nll=1., placement_value_nll=1.)
    before = {'prior/greedy': m, 'added/greedy': m, 'added/t13': dict(m, n=300)}
    after = {**before, 'added/t13': dict(before['added/t13'], nll=.98)}
    result = compare(before, after, cfg)
    assert result['passed'] and result['added_gain'] == pytest.approx(.015)
    assert not compare(before, before, cfg)['passed']
    for key in ('value_nll', 'placement_value_nll'):
        assert not compare(before, {**after, 'added/greedy': dict(m, **{key: 1.03})}, cfg)['passed']
    assert not compare(before, {**after, 'prior/greedy': dict(m, nll=1.02)}, cfg)['passed']
    with pytest.raises(ValueError, match='unmatched'):
        compare(before, {**after, 'added/greedy': dict(m, masked=2)}, cfg)


def test_response_mass_aggregates_terms_and_skips_proposal_menus():
    from scripts.joint_continue import KINDS, ResponseAudit, torch
    audit = ResponseAudit()
    actions = torch.zeros(2, 4, 16, dtype=torch.long)
    actions[0, :, 1] = torch.tensor([KINDS.index(k) for k in
                                     ('reject_trade', 'accept_trade', 'offer_trade', 'offer_trade')])
    actions[1, :, 1] = KINDS.index('offer_trade')
    audit(actions, torch.ones(2, 4, dtype=torch.bool), torch.zeros(2, 4), torch.tensor([2, 0]))
    result = audit.report()
    assert result['counter'] == dict(n=1, actual=1, predicted=.5, brier=.25)
    assert result['accept'] == dict(n=1, actual=0, predicted=.25, brier=.0625)
