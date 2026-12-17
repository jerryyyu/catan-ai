"""Run under scripts/cython_run.py with float32 arena dtype and local R19 exports."""
import json
import os
import random
from pathlib import Path

import pytest

from scripts.vpto_perf_native_record import _compose, make_native_record_planner


def test_requires_lazy_picker():
    pytest.importorskip('torch')
    with pytest.raises(TypeError):
        _compose(object)


@pytest.fixture(params=[False, True], ids=['independent', 'paired'])
def native(tmp_path, request):
    paired = request.param
    pytest.importorskip('torch')
    if os.environ.get('CATAN_ENGINE') != 'cython' or os.environ.get('CATAN_ARENA_TILES_DTYPE') != 'float32':
        pytest.skip('requires a native float32 replay environment')
    if not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local R19 exports')

    def make(seed, i, lazy=True):
        rng = random.Random(seed * 17 + i + 1)
        kwargs = {'reuse_p1': True} if paired else {}
        bot = make_native_record_planner('checkpoints/value-t16v3', rng, build_dir=tmp_path, **kwargs)
        identity = bot.admission_identity()
        assert identity['offline_record_prior'] == 'full-v1'
        expected = 'native-v3-setup-trade-paired-p1-v1' if paired else 'native-v3-setup-trade-v1'
        assert identity['offline_record_rows'] == expected
        return bot

    make.build_dir = tmp_path
    make.paired = paired
    return make


def test_hidden_hands(native, monkeypatch):
    import numpy as np
    import test_search_record as fixtures

    monkeypatch.setattr(fixtures, '_planners', lambda: (native, np))
    fixtures.test_hidden_opponent_hands_never_reach_the_record()


def test_full_labels_and_menus(native):
    from scripts.search_head import build_menus
    from scripts.vpto_perf_record_priors import make_record_planner
    from test_search_record import DECL, _game

    def reference(seed, i, lazy):
        make.build_dir = tmp_path
    make.paired = paired
    return make_record_planner('checkpoints/value-t16v3', random.Random(seed * 17 + i + 1))

    options = json.loads(DECL.read_text())['search_record']
    options.pop('compresslevel')
    for seed, turns in [(31, 40), (7, 1000)]:
        trace, control = _game(seed, reference, True, True, max_turns=turns, **options)
        other, trial = _game(seed, native, True, True, max_turns=turns, **options)
        assert trace == other
        a, b = control.payload(), trial.payload()
        assert a.keys() == b.keys() and a['lines'] == b['lines']
        assert any(json.loads(line).get('prior_source') == 'search' for line in b['lines'])
        for key in a.keys() - {'lines'}:
            assert (a[key].shape, a[key].dtype) == (b[key].shape, b[key].dtype)
            assert a[key].tobytes() == b[key].tobytes(), key
        left, right = build_menus(a, 1.), build_menus(b, 1.)
        for field in left.FIELDS:
            assert getattr(left, field).tobytes() == getattr(right, field).tobytes(), field


def test_paired_reduces_setup_rows(native):
    from test_search_record import _game

    bots = []

    def collect(seed, i, lazy):
        bot = native(seed, i, lazy)
        bots.append(bot)
        return bot

    trace, _ = _game(31, collect, True, True, max_turns=2)
    observed = sum(b.p1_rollout_rows for b in bots)
    assert observed > 0
    if native.paired:
        controls = []

        def independent(seed, i, lazy):
            rng = random.Random(seed * 17 + i + 1)
            bot = make_native_record_planner('checkpoints/value-t16v3', rng, build_dir=native.build_dir)
            controls.append(bot)
            return bot

        control, _ = _game(31, independent, True, True, max_turns=2)
        assert trace == control
        assert observed < sum(b.p1_rollout_rows for b in controls)
