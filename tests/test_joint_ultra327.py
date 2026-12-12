import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import joint_ultra327 as screen
from tools.openhex.arena import check_power, participant_seed


def test_paired_fields():
    specs = sorted(screen.SPEC.parent.glob('joint-172-ultra327-*.json'))
    greedy, prod = [json.loads(p.read_bytes()) for p in specs]
    ref = json.loads((screen.SPEC.parent/'joint-172-hybrid158.json').read_bytes())
    for cfg in (prod, greedy):
        check_power(cfg)
        assert cfg['picker'] == ref['picker']
        assert cfg['reference_fit'] == ref['fit']
        assert cfg['artifacts']['incumbent'] == ref['artifacts']['joint']
        hybrid, control = cfg['matchups']
        assert hybrid['opponents'] == control['opponents']
        assert hybrid['candidate'] != control['candidate']
        expected = [control['candidate']]*3 if cfg is prod else ref['matchups'][0]['opponents']
        assert hybrid['opponents'] == expected
    assert prod['smoke_seed'] < greedy['seeds'][0]
    assert prod['artifacts'] == greedy['artifacts']
    assert prod['fit'] == greedy['fit']


def test_opponent_history_and_rng(monkeypatch):
    pytest.importorskip('torch')
    monkeypatch.setattr(screen.joint_u158, 'load', lambda _: None)
    monkeypatch.setattr(screen.field, 'reader', lambda client, game, **kw: client.append(game))
    monkeypatch.setattr(screen.field, 'timed_driver', lambda c, color, seed, game, factory: (seed, game))
    for rotation in range(4):
        for slot in range(4):
            seed = participant_seed(15010000, rotation, slot)
            seen = []
            game = f'arena-15010000-r{rotation}-blue'
            assert screen.incumbent(client=seen, color='blue', seed=seed, arg='runs/u158') == (seed, game)
            assert seen == [game]


@pytest.mark.parametrize('bad_arm', ['hybrid', 'incumbent'])
@pytest.mark.parametrize('fault', ['errors', 'native_fallbacks', 'replay_mismatches'])
def test_greedy_fault_blocks_publication(tmp_path, monkeypatch, bad_arm, fault):
    spec = screen.SPEC.with_name('joint-172-ultra327-greedy.json')
    cfg = json.loads(spec.read_bytes())
    monkeypatch.setattr(screen.field, 'verify_screen', lambda *_: pytest.fail('published'))
    for arm in cfg['matchups']:
        diagnostics = {str(i): dict(errors=0, native_fallbacks=0, replay_mismatches=0)
                       for i in range(1, 4)}
        if arm['name'] == bad_arm:
            diagnostics['2'][fault] = 1
        row = dict(rotation=0, winner_position=0, candidate_won=True, truncated=False,
                   plugin_diagnostics=diagnostics, defaults=[0]*4, fallbacks=[0]*4,
                   reply_fallbacks=[0]*4, bridge_errors=[0]*4, rejected=[0]*4)
        receipt = dict(config=cfg, matchup=arm, per_game=[row])
        (tmp_path / (arm['name'] + '.json')).write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='Greedy seat failure'):
        screen.verify(spec, tmp_path)
