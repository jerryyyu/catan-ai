from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import RESOURCES  # noqa: E402
from scripts.joint_counter import responses, to_counter, CounterExtractor  # noqa: E402
from scripts.joint_public import convert, inventory, read  # noqa: E402


def test_private_hand_and_standing_offer_boundary():
    player = SimpleNamespace(resources={r: int(r.value == 'lumber') for r in RESOURCES})
    obs = SimpleNamespace(phase='trade_response', players=[None, player, None, None], seat=1,
                          trade_offer={'owner': 0}, actions=[dict(type='reject_trade')])
    offer = dict(tradeId=0, proposer='red', counterTo=None)
    view = dict(currentPlayer='red', trades=[offer])
    options = responses(obs, view, 'blue', offer)
    assert options[0] == obs.actions[0] and len(options) > 1
    assert all(a['recipient'] == 0 and a['give'] == {'lumber': 1} for a in options[1:])
    raw = to_counter(options[1], offer)
    assert raw['counterTo'] == 0 and raw['offering'] == {'wood': 1}
    view['trades'].append(dict(raw, proposer='blue'))
    assert responses(obs, view, 'blue', offer) == options[:1] + options[2:]
    with pytest.raises(ValueError):
        responses(obs, view, 'blue', dict(offer, counterTo=1))


def test_real_counter_coverage_and_history():
    root = Path('runs/oh1')
    if not (root/'meta/DONE.json').exists():
        pytest.skip('requires pinned local archive')
    entries, _, cfg = inventory(root/'meta')
    gid, digest = next(iter(entries.values()))
    replay = read(root/'public', gid, digest, cfg)
    old, skipped = convert(replay)
    new, excluded, counts = convert(replay, CounterExtractor)
    assert counts['checked'] >= counts['recovered'] > 0
    assert skipped['counter_offer'] == (counts['recovered'] + excluded['counter_outside_shapes']
                                        + excluded['counter_not_pending'])
    assert len(new) == len(old) + counts['recovered']
    from scripts.joint_inputs import KINDS
    import numpy as np
    def counter(x, y):
        return (y['policy'] >= 0 and x['actions'][y['policy']][1] == KINDS.index('offer_trade')
                and x['graph'][-1][14] == 1)
    retained = [(x, y) for x, y in new if not counter(x, y)]
    added = masked = rejects = 0
    for (a, ya), (b, yb) in zip(old, retained, strict=True):
        assert np.array_equal(a['graph'], b['graph'])
        assert np.array_equal(a['history'], b['history'])
        assert ya['value'] == yb['value']

        i, j = ya['policy'], yb['policy']
        assert np.array_equal(a['actions'], b['actions'][:len(a['actions'])])
        if i == j:
            continue
        assert a['graph'][-1][14] == 1
        if i == -100:
            assert len(a['actions']) == 1 and len(b['actions']) > 1 and j == 0
            assert b['actions'][j][1] == KINDS.index('reject_trade')
            added += 1
        else:
            assert i >= 0 and j == -100
            kind = KINDS[a['actions'][i][1]]
            assert kind in ('accept_trade', 'reject_trade')
            masked += 1
            rejects += int(kind == 'reject_trade')
    assert added == counts['newly_supervised_rejects']
    assert masked == counts['masked_followups']
    assert rejects == counts['masked_rejects']
    assert masked <= excluded['answer_not_pending']
