from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_plan_panel as p  # noqa: E402


def test_power_and_declaration(tmp_path, monkeypatch):
    assert p.check_design(p.DESIGN)['panel_pass_probability'] >= .9
    assert p.declaration()
    fake = tmp_path/'wrong.json'
    fake.write_text('{}')
    monkeypatch.setattr(p, 'SPEC', fake)
    with pytest.raises(ValueError, match='declaration'):
        p.declaration()


def test_no_fork_counts_as_zero_and_seats_are_clustered():
    fork = dict(seat=2, turn=48, groups=[0, 1, 1], unique=2, outcomes={
        name: dict(winner=1 if name == 't12s' else 2, turns=71) for name in p.ARMS})
    rows = [dict(seed=p.DESIGN['start']+i, precision=p.PRECISION, turns=70, winner=1,
                 forks=[None, None, fork if i % 2 else None, None]) for i in range(1024)]
    result = p.summary(rows)
    assert result['forks'] == 512
    assert result['unique_continuations'] == 1024
    assert result['tests']['native-t12s']['lift'] == .125
    assert result['tests']['native-t12s']['passed']
    assert not result['tests']['zero-native']['passed']
    with pytest.raises(ValueError, match='block'):
        p.summary(rows[:-1])
    fork['seat'] = 1
    with pytest.raises(ValueError, match='branch'):
        p.summary(rows)


def test_dedupe_by_whole_plan(monkeypatch):
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(p, 'commit_plan', lambda game, plan: plan)
    monkeypatch.setattr(p, 'finish', lambda branch, bots: calls.append(branch))
    road = dict(type='build_road')
    city = dict(type='build_city')
    plans = dict(t12s=[road], native=[road, city], zero=[road, city])
    row = p.branches(SimpleNamespace(current=1, turn=40), [], plans)
    assert row['unique'] == 2 and calls == [[road], [road, city]]


def test_float32_fixture():
    import os
    if p.BACKEND != 'cython' or os.environ.get('CATAN_TILES_ACCEL') != '1' or not Path('runs/polished.npz').exists():
        pytest.skip('local #305 and Cython Accelerate only')
    row = p.cluster(172)
    print(row)
    forks = [f for f in row['forks'] if f]
    assert forks and row['winner'] in range(4)
    assert all(set(f['outcomes']) == set(p.ARMS) for f in forks)
