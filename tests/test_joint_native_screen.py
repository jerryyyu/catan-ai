from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_native_screen as s  # noqa: E402


def fixture():
    seeds = range(s.DESIGN['start'], s.DESIGN['start']+s.DESIGN['seeds_per_panel'])
    rows = []
    for seed in seeds:
        rows.append(dict(seed=seed, arm='production', slot=None, winner=3, timings=[.01], truncated=False))
        for arm in s.ARMS:
            for seat in range(4):
                wins = seat == 1 or (arm == 'zero' and seat == 2 and seed % 4 == 0)
                rows.append(dict(seed=seed, arm=arm, slot=seat, winner=seat if wins else (seat+1) % 4,
                                 timings=[.01], calls=10, truncated=False))
    return rows, seeds


def test_power_and_paired_rotations():
    assert s.check_design(s.DESIGN)['panel_pass_probability'] > .90
    assert s.DESIGN['multiplicity'] == 3
    rows, seeds = fixture()
    result = s.summary(rows, seeds)
    assert result['rates'] == dict(production=.25, native=.25, zero=.3125)
    assert not result['tests']['native-production']['passed']
    assert result['tests']['zero-production']['passed']
    assert result['tests']['zero-native']['lift'] == .0625
    for row in rows:
        if row['arm'] == 'zero':
            row['timings'] = [2.01]
    assert not s.summary(rows, seeds)['tests']['zero-production']['passed']


def test_incomplete_or_inactive_cannot_pass():
    rows, seeds = fixture()
    with pytest.raises(ValueError, match='incomplete'):
        s.summary(rows[:-1], seeds)
    with pytest.raises(ValueError, match='incorrect DEV'):
        s.summary(rows[9:], seeds[1:])
    rows[0]['truncated'] = True
    assert s.summary(rows, seeds) == dict(truncated=1, passed=False)
    rows[0]['truncated'] = False
    for row in rows:
        row['calls'] = 0
    with pytest.raises(ValueError, match='inactive'):
        s.summary(rows, seeds)


def test_setup_intervention_scoped_to_value(monkeypatch):
    from types import SimpleNamespace
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import joint_polished

    game = Game.new(list('abcd'), 172)
    game.setup_index = 8
    game.phase = 'actions'
    from dataclasses import replace
    view = replace(Observation.from_game(game, 0), events=({'seat': 0},))
    seen = []
    monkeypatch.setattr(s, 'critic', lambda: object())
    monkeypatch.setattr(joint_polished, 'score', lambda net, obs, seqs, world, history: seen.append(obs))
    bot = SimpleNamespace(prior=object(), calls=0)
    s.ZeroValue._score_sequences(bot, view, 0, [[]], object())
    assert seen == [replace(view, setup_index=0)]
    assert seen[0].events is view.events and view.setup_index == 8
    with pytest.raises(ValueError, match='native history'):
        s.ZeroValue._score_sequences(bot, view, 1, [[]], object())


def test_terminal_receipt_rechecks_artifacts(tmp_path, monkeypatch):
    """Exercise the producer and refusal to overwrite using synthetic cluster rows."""
    import json
    rows, seeds = fixture()
    monkeypatch.setattr(s, 'BACKEND', 'cython')
    monkeypatch.setattr(s, 'source_revision', lambda: dict(head='a'*40, dirty=False))
    monkeypatch.setattr(s, 'source_files', lambda: {'engine_binary': 'b'*64})
    monkeypatch.setattr(s, 'critic', lambda: None)
    checkpoint = tmp_path/'bound'
    checkpoint.write_text('test')
    monkeypatch.setattr(s, 'CYTHON_PARAMETER_CHECKPOINT', checkpoint)
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(checkpoint))
    monkeypatch.setenv('PYTHONHASHSEED', '0')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
        monkeypatch.setenv(name, '1')

    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def map(self, fn, block):
            assert fn is s.cluster and block == seeds
            for i in range(0, len(rows), 9):
                yield rows[i:i+9]

    monkeypatch.setattr(s, 'ProcessPoolExecutor', Pool)
    folder = tmp_path/'mock'
    s.run(folder, 1)
    data = json.loads((folder/'DONE.json').read_bytes())
    assert len(data['files']) == len(seeds)
    assert data['result'] == s.summary(rows, seeds)
    with pytest.raises(FileExistsError):
        s.run(folder, 1)


def test_experiment_reserves_the_exact_screen_block(tmp_path, monkeypatch):
    import json
    from scripts.check_seed_blocks import declared
    spec = json.loads(s.SPEC.read_bytes())
    assert declared(spec, [], s.SPEC.name) == [(15600000, 15601535, s.SPEC.name)]
    path = tmp_path/'changed.json'
    monkeypatch.setattr(s, 'SPEC', path)
    for key in ('seeds', 'gates', 'power'):
        path.write_text(json.dumps(dict(spec, **{key: None})))
        with pytest.raises(ValueError, match='declaration'):
            s.declaration()
