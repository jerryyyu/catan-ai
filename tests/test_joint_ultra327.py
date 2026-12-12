import json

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
