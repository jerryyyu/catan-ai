from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_search_twin_fit as s  # noqa: E402

TRAIN = range(18432)
DEV = range(18432, 20480)


def test_disjoint_exact_blocks():
    s.splits(TRAIN, DEV)
    for dev in (range(2048), range(18431, 20479), range(31200005, 31202053), range(2047)):
        with pytest.raises(ValueError):
            s.splits(TRAIN, dev)
    with pytest.raises(ValueError):
        s.examples(lambda seed: ({'seed': seed+1}, []), 172)


def test_reproducible_shuffled_windows_with_global_tail(monkeypatch):
    monkeypatch.setattr(s, 'examples', lambda load, seed: [(seed, i) for i in range(5)])
    a = list(s.minibatches(range(129), None))
    assert a == list(s.minibatches(range(129), None))
    assert list(map(len, a)) == [256, 256, 133]
    assert sorted(sum(a, [])) == [(seed, i) for seed in range(129) for i in range(5)]


def metrics(loss, acc):
    return dict(parent=dict(nll=.8, top1=.5), hard=dict(nll=.7, top1=.6),
                soft=dict(nll=loss, top1=acc))


def panel(n=1900, loss=.68, acc=.61):
    return {seed: dict(eligible=1, full=metrics(loss, acc), support=metrics(.1, .99))
            if i < n else dict(eligible=0) for i, seed in enumerate(DEV)}


def test_paired_board_weights_and_lower_bound():
    games = panel()
    report = s.summarize(games, DEV)
    assert report['advance'] and report['zero_games'] == 148
    games[DEV.start].update(eligible=1000, full=metrics(20., .3))
    report = s.summarize(games, DEV)
    assert report['full']['gain'] > .005 and report['full']['lower'] < 0
    assert not report['advance']


@pytest.mark.parametrize('games', [panel(1899), panel(0), panel(loss=.699), panel(acc=.59)])
def test_support_cannot_rescue_failed_gate(games):
    assert not s.summarize(games, DEV)['advance']


def test_parent_and_integrity_checks():
    games = panel()
    for game in games.values():
        if game['eligible']:
            game['full']['parent']['nll'] = .66
    assert not s.summarize(games, DEV)['advance']
    games[DEV.start]['support']['soft']['top1'] = float('nan')
    with pytest.raises(ValueError):
        s.summarize(games, DEV)
    del games[DEV.start]
    with pytest.raises(ValueError):
        s.summarize(games, DEV)
