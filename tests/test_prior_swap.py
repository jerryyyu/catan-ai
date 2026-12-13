"""Prior-swap screen: opt-in seat, offline filter helpers and the predeclared config (no games here)."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import prior_swap_filter as pf, prior_swap_seat as seat  # noqa: E402

CONFIGS = sorted((ROOT / 'experiments').glob('prior-swap*-dev.json'))


def test_game_id_inverts_every_arena_slot():
    from tools.openhex.arena import participant_seed
    for seed in (16300000, 16301023):
        for rotation in range(4):
            for slot in range(4):
                assert seat.game_id(participant_seed(seed, rotation, slot), 'red') == f'arena-{seed}-r{rotation}-red'


def test_pins_refuse_unpinned_and_changed_bytes(tmp_path, monkeypatch):
    raw = b'not really an npz'
    digest = hashlib.sha256(raw).hexdigest()
    meta = json.dumps(dict(npz_sha256=digest, width=64)).encode()
    (tmp_path / 'checkpoints').mkdir()
    (tmp_path / 'checkpoints/p.npz').write_bytes(raw)
    (tmp_path / 'checkpoints/p.meta.json').write_bytes(meta)
    monkeypatch.setattr(seat, 'ROOT', tmp_path)
    monkeypatch.setattr(seat, 'PINS', {'checkpoints/p': (digest, hashlib.sha256(meta).hexdigest())})
    assert seat.verified_bytes('checkpoints/p') == (raw, digest)
    with pytest.raises(ValueError, match='unpinned'):
        seat.verified_bytes('checkpoints/u158')
    (tmp_path / 'checkpoints/p.npz').write_bytes(raw + b'!')
    with pytest.raises(ValueError, match='mismatch'):
        seat.verified_bytes('checkpoints/p')


def test_seat_does_not_change_release_13():
    from catan_ai import hybrid_serving as hs
    assert hs.PRIMARY == 'planner_hybrid_158k' and hs.RELEASES[hs.PRIMARY][0] == 'u158'
    assert all(pin[0] != hs.RELEASES[hs.PRIMARY][1] for pin in seat.PINS.values())


def test_dev_boards_follow_the_387_plan():
    boards = pf.dev_boards()
    assert len(boards) == 32 * 14   # 14 DEV boards with a Hybrid158 seat per 64-board shard (GGGG excluded)
    assert all(15920000 <= b < 15922048 for b in boards)


def test_export_is_a_float64_mean_cast_to_float32(tmp_path):
    np = pytest.importorskip('numpy')
    a = {'w': np.array([1.0, 2.0], np.float32), 'b': np.array([1e-8], np.float32)}
    b = {'w': np.array([2.0, 4.0], np.float32), 'b': np.array([2e-8], np.float32)}
    for i, s in enumerate((a, b)):
        (tmp_path / f's{i}.npz').write_bytes(pf.npz_bytes(s))
    meta = pf.export('m', [tmp_path / 's0.npz', tmp_path / 's1.npz'], out_dir=tmp_path)
    raw = (tmp_path / 'm.npz').read_bytes()
    assert meta['npz_sha256'] == hashlib.sha256(raw).hexdigest()
    with np.load(tmp_path / 'm.npz') as z:
        assert z['w'].dtype == np.float32 and z['w'].tolist() == [1.5, 3.0]
        assert z['b'][0] == np.float32((np.float64(np.float32(1e-8)) + np.float64(np.float32(2e-8))) / 2)
    again = pf.export('m', [tmp_path / 's0.npz', tmp_path / 's1.npz'], out_dir=tmp_path)
    assert again['npz_sha256'] == meta['npz_sha256'] and again['meta_sha256'] == meta['meta_sha256']


def test_cluster_ratio_is_a_ratio_of_game_sums():
    pytest.importorskip('numpy')
    r = pf.cluster_ratio([1, 0, 3], [10, 10, 10])
    assert r['point'] == pytest.approx(4 / 30) and r['lo'] <= r['point'] <= r['hi'] and r['n'] == 30


@pytest.mark.parametrize('path', CONFIGS, ids=lambda p: p.name)
def test_config_is_a_predeclared_prior_swap(path):
    from catan_ai.power import family_pass_probability
    from tools.openhex.arena import parse_seat
    cfg = json.loads(path.read_text())
    assert cfg['status'] == 'predeclared' and cfg['role'] == 'dev' and cfg['kind'] == 'openhex-arena'
    m = cfg['multiplicity']
    assert cfg['analysis']['alpha'] == .05 / m and len(cfg['family']['siblings']) == m
    assert {p.name.removesuffix('.json') for p in CONFIGS} == set(cfg['family']['siblings'])
    names = {x['name']: x for x in cfg['matchups']}
    # Arms differ only in the candidate seat; controls are the served Release 13.
    for field, opp in (('crl', 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'),
                       ('prod', 'ours:planner_hybrid_158k')):
        arm, ctl = names[f'{field}-arm'], names[f'{field}-ctl']
        assert arm['opponents'] == ctl['opponents'] == [opp] * 3
        assert ctl['candidate'] == 'ours:planner_hybrid_158k'
        spec = parse_seat(arm['candidate'])
        assert (spec['module'], spec['factory']) == ('scripts.prior_swap_seat', 'make')
        pin = cfg['artifacts']['prior']
        assert spec['arg'] == pin['stem'] and seat.PINS[pin['stem']] == (pin['npz_sha256'], pin['meta_sha256'])
    # F-crl is the only gate; F-prod is reported, never gated.
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert gate['min_point'] == .015 and gate['min_lcb'] == 0 and gate['max_rejected'] == 0
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]
    rule = {'minimum_paired_win_lift': gate['min_point'], 'minimum_paired_lcb': gate['min_lcb']}
    prob, _, _ = family_pass_probability(gate['alternative'], gate['planning_sigma'], cfg['seeds'][1], rule,
                                         'paired_normal', 1, cfg['analysis']['variance_floor'], m)
    assert prob >= cfg['power']['power'] and round(prob, 4) == cfg['power']['pass_probability_at_alternative']


def test_config_seeds_are_fresh_in_this_tree():
    for path in CONFIGS:
        cfg = json.loads(path.read_text())
        lo, n = cfg['seeds']
        out = subprocess.run([sys.executable, str(ROOT / 'scripts/check_seed_blocks.py'), str(lo), str(lo + n - 1),
                              '--tree', str(ROOT), '--self', *[c.name for c in CONFIGS]],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stdout + out.stderr


def test_seat_with_release_bytes_decides_like_release_13(tmp_path, monkeypatch):
    """Pin a copy of the served u158 export as a 'candidate': every pick equals the served Release 13."""
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving as hs
    src = hs.CHECKPOINTS / 'u158.npz'
    if not src.exists():
        pytest.skip('local Release 13 export not installed')
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    try:
        select_parameter_checkpoint()   # as catan_ai.bots.make_policy
        served = hs.make_hybrid(hs.PRIMARY, random.Random(5))
    except ValueError as exc:
        pytest.skip(f'Release 13 unavailable here ({exc})')
    raw = src.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    meta = json.dumps(dict(npz_sha256=digest, width=64)).encode()
    (tmp_path / 'checkpoints').mkdir()
    (tmp_path / 'checkpoints/c.npz').write_bytes(raw)
    (tmp_path / 'checkpoints/c.meta.json').write_bytes(meta)
    monkeypatch.setattr(seat, 'ROOT', tmp_path)
    monkeypatch.setattr(seat, 'PINS', {'checkpoints/c': (digest, hashlib.sha256(meta).hexdigest())})
    swapped = seat.make_planner('checkpoints/c', random.Random(5))
    assert type(swapped) is type(served) and swapped.cfg == served.cfg and swapped.read_history is None

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game, checked = Game.new(list('abcd'), 31), 0
    for _ in range(600):
        if game.winner is not None:
            break
        actor = game.current
        view = Observation.for_policy(game, actor, served)
        if game.phase == 'actions':
            assert swapped._pick(view, actor) == served._pick(view, actor)
            checked += 1
        game.apply(actor, served.choose(view, actor))
    assert checked >= 10
