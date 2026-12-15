"""OpenHex public replay pipeline: polite harvest, manifest pinning, native parity, boundary, determinism, DONE hashes."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import urllib.error

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import openhex_replay_harvest as harvest  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

FIXTURES = Path(__file__).parent / 'fixtures/openhex/archive/replays'
FAITHFUL = ('33530b7f8a7a4ab4', '4663555a74684eee')
LEFT = '0c893bdc1be24398'   # a seat leaves: the native lockstep cannot replay it
CONFIG = json.loads((ROOT / 'experiments/openhex-replay-data.json').read_text())
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='requires pinned OpenHex')


class Clock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s

    def __call__(self):
        return self.t


class Resp(io.BytesIO):
    pass


def http_with(responses, clock=None):
    """Http whose opener answers from ``responses`` (bytes, or an exception to raise), recording request times."""
    clock = clock or Clock()
    seen = []

    def opener(req):
        seen.append((clock(), req.full_url, dict(req.header_items())))
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return Resp(item)
    http = harvest.Http(1.0, opener=opener, sleep=clock.sleep, clock=clock, log=lambda *_: None)
    return http, seen, clock


def row_for(replay):
    return {'id': replay['gameId'], 'mode': '4p', 'status': 'completed', 'createdAt': replay.get('completedAt', ''),
            'configJson': json.dumps(harvest.CONFIG_4P), 'players': replay['players'], 'winnerBotId': replay['winnerBotId']}


def harvest_dir(tmp_path, ids):
    """A harvest directory holding fixture replays, fetched through the real fetch/seal path with a fake network."""
    out = tmp_path / 'replays'
    out.mkdir()
    raws = [(FIXTURES / f'{g}.json').read_bytes() for g in ids]
    http, _, _ = http_with(list(raws))
    assert harvest.fetch(http, out, [row_for(json.loads(r)) for r in raws], log=lambda *_: None) == []
    harvest.seal(out, 'test', http.requests, [])
    return out


# ------------------------------------------------------------------------------------------------- harvest
def test_requests_are_at_least_one_second_apart_with_a_generic_agent():
    http, seen, _ = http_with([b'{}'] * 5)
    for _ in range(5):
        http.get('https://openhex.io/api/games/x/replay')
    times = [t for t, _, _ in seen]
    assert all(b - a >= 1.0 for a, b in zip(times, times[1:]))
    agents = {h.get('User-agent') for _, _, h in seen}
    assert agents == {harvest.USER_AGENT} and '@' not in harvest.USER_AGENT
    assert not any('Authorization' in h for _, _, h in seen)
    with pytest.raises(ValueError):
        harvest.Http(0.5)


def test_backoff_on_429_and_5xx_but_not_404():
    def err(code, retry_after=None):
        headers = {'Retry-After': retry_after} if retry_after else {}
        return urllib.error.HTTPError('u', code, 'x', headers, None)
    http, seen, clock = http_with([err(429, '7'), err(503), b'ok'])
    assert http.get('https://openhex.io/x') == b'ok'
    backoffs = [s for s in clock.sleeps if s > 1.0]
    assert backoffs[0] >= 7 and backoffs[1] >= 4 and len(seen) == 3
    http, seen, _ = http_with([err(404)])
    with pytest.raises(urllib.error.HTTPError):
        http.get('https://openhex.io/x')
    assert len(seen) == 1


def test_strong_table_selection():
    base = {'mode': '4p', 'status': 'completed', 'configJson': json.dumps(harvest.CONFIG_4P)}
    weak = [{'name': n} for n in ('Rehex', 'HexN', 'mimi-0.1', 'Haggle')]
    assert not harvest.eligible({**base, 'players': weak})
    for strong in ('puffer-4p-v5s', 'daddy-o-0.9', 'GoodSettler', 'catanrl-4p-greedy-v2'):
        assert harvest.eligible({**base, 'players': weak[:3] + [{'name': strong}]})
    assert not harvest.eligible({**base, 'mode': '1v1', 'players': weak[:3] + [{'name': 'GoodSettler'}]})
    assert not harvest.eligible({**base, 'status': 'active', 'players': weak[:3] + [{'name': 'GoodSettler'}]})


def test_manifest_pins_every_replay_and_resume_fetches_nothing(tmp_path):
    out = harvest_dir(tmp_path, FAITHFUL)
    kept = harvest.verify_manifest(out)
    for g in FAITHFUL:
        assert kept[g]['sha256'] == hashlib.sha256((FIXTURES / f'{g}.json').read_bytes()).hexdigest()
    http, seen, _ = http_with([])
    rows = [row_for(json.loads((FIXTURES / f'{g}.json').read_bytes())) for g in FAITHFUL]
    assert harvest.fetch(http, out, rows) == [] and seen == []
    path = out / f'{FAITHFUL[0]}.json'
    path.write_bytes(path.read_bytes().replace(b'"wood"', b'"ore"', 1))
    with pytest.raises(ValueError, match='bytes differ'):
        harvest.verify_manifest(out)


def test_a_wrong_or_unfinished_replay_is_not_kept(tmp_path):
    out = tmp_path / 'r'
    out.mkdir()
    replay = json.loads((FIXTURES / f'{FAITHFUL[0]}.json').read_bytes())
    http, _, _ = http_with([json.dumps({**replay, 'status': 'active'}).encode()])
    failures = harvest.fetch(http, out, [row_for(replay)], log=lambda *_: None)
    assert len(failures) == 1 and not (out / f'{FAITHFUL[0]}.json').exists()
    assert harvest.read_manifest(out) == {}


def test_replay_data_is_untracked():
    ignored = (ROOT / '.gitignore').read_text().splitlines()
    assert 'runs/openhex-replays/' in ignored and 'runs/' in ignored


# ------------------------------------------------------------------------------------------------- rows
@needs_openhex
def test_parity_with_the_native_engine_on_the_cached_probe_replays():
    """0 mismatches: the native game equals the reference state after every OpenHex action of the 40 R14 games."""
    from scripts.openhex_replay_native_rows import native_replay
    replays = Path(os.environ.get('OPENHEX_REPLAYS', ROOT / 'runs' / 'openhex-replays'))
    ids = CONFIG['parity']['game_ids']
    if not all((replays / f'{g}.json').exists() for g in ids):
        pytest.skip('the 40 probe replays are not harvested here (untracked third-party data)')
    harvest.verify_manifest(replays, ids)
    compared = []
    for g in ids:
        before = len(compared)
        native_replay(json.loads((replays / f'{g}.json').read_bytes()), None, lambda *_: compared.append(1))
        assert len(compared) > before, g
    compared = len(compared)
    assert len(ids) == 40 and compared == CONFIG['parity']['compared_states']


@needs_openhex
def test_rows_see_only_the_actor_view():
    """Boundary: value and setup rows are unchanged when another seat's hidden cards are scrambled."""
    from catan_ai.encoding import encode
    from catan_ai.engine import Resource
    from catan_ai.observation import Observation
    from scripts import catanrl_value_rows as cvr
    from scripts.openhex_replay_native_rows import native_replay
    world_of, stub = cvr.policy_world('planner_pv2_tiles_p1et_t12dev_explore')
    checked = []

    def scrambled_equal(game, seat):
        def x():
            view = Observation.for_policy(game, seat, stub)
            return np.asarray(encode(view, world_of(view)))
        before = x()
        for other in range(4):
            if other == seat:
                continue
            p = game.players[other]
            hand, dev = dict(p.resources), list(p.development)
            p.resources = {r: 0 for r in Resource}
            p.resources[Resource.ORE] = sum(hand.values())
            p.development = [('victory_point', -1)] * len(dev)
            try:
                assert np.array_equal(x(), before)
            finally:
                p.resources, p.development = hand, dev
        checked.append(seat)

    def on_end_turn(game, seat):
        if game.turn >= 8 and len(checked) < 16:
            scrambled_equal(game, seat)

    def on_compared(table, _state, j):
        if table.game.phase == 'setup_road':
            scrambled_equal(table.game, table.game.current)

    native_replay(json.loads((FIXTURES / f'{FAITHFUL[0]}.json').read_bytes()), on_end_turn, on_compared)
    assert len(checked) >= 12


@needs_openhex
def test_rows_labels_and_setup_targets():
    from scripts import catanrl_value_rows as cvr
    from scripts.openhex_replay_native_rows import game_rows
    replay = json.loads((FIXTURES / f'{FAITHFUL[1]}.json').read_bytes())
    value, setup, stats = game_rows(replay, *cvr.policy_world('planner_pv2_tiles_p1et_t12dev_explore'))
    assert len(value) == stats['end_turns'] == sum(e['type'] == 'turnEnded' for e in replay['events'])
    assert all(x.shape == (1324,) and x.dtype == np.float16 for *_, x, _ in value)
    assert all(y == int(bot == replay['winnerBotId']) for _, _, bot, _, y in value)
    assert len(setup) == 8 and sorted((s, k) for _, s, _, _, _, k, _ in setup) == [(s, k) for s in range(4) for k in (0, 1)]
    assert len({v for *_, v in setup}) == 8


def declare(tmp_path, out, ids):
    from scripts.openhex_replay_native_rows import select
    sel = select(out, CONFIG['test_first_byte_below'], list(ids))
    root = {'status': 'ready', 'games': len(ids), 'game_ids_sha256': sel['game_ids_sha256'],
            'test_ids_sha256': sel['test_ids_sha256'], 'index_offset': 500,
            'split': {'train': [500, len(sel['train'])], 'test': [500 + len(sel['train']), len(sel['test'])]},
            'game_ids': {'train': sel['train'], 'test': sel['test']}, 'out': {'value': 'v', 'setup': 's'}}
    return {**CONFIG, 'shard_games': 2, 'roots': {'t': root}}


@needs_openhex
def test_roots_are_deterministic_train_value_v2_roots_and_hash_checked(tmp_path):
    from scripts.openhex_replay_native_rows import run
    from scripts.train_value_v2 import iter_shards
    ids = (*FAITHFUL, LEFT)
    out = harvest_dir(tmp_path, ids)
    cfg = declare(tmp_path, out, ids)
    a = run(cfg, 't', out, tmp_path / 'a', log=lambda *_: None, require_clean=False)
    b = run(cfg, 't', out, tmp_path / 'b', log=lambda *_: None, require_clean=False)
    for kind in ('value', 'setup'):
        assert a[kind]['arrays_sha256'] == b[kind]['arrays_sha256'] and a[kind]['shards'] == b[kind]['shards']
        assert list(a[kind]['skipped_games']) == [LEFT] and a[kind]['games_with_rows'] == 2
    for kind, sub, extra in (('value', 'v', ('seat', 'turn', 'bot')), ('setup', 's', ('setup_round', 'vertex', 'bot'))):
        for split, (_, n) in a[kind]['config']['split'].items():
            if not n:
                continue
            got = list(iter_shards(tmp_path / 'a' / sub, split, {}, extra))
            assert sum(len(z['y']) for z in got) == a[kind]['rows'][split]
    assert a['setup']['rows']['train'] + a['setup']['rows']['test'] == 16
    npz = sorted((tmp_path / 'a' / 'v').glob('train-*.npz'))[0]
    npz.write_bytes(npz.read_bytes() + b'\0')
    with pytest.raises(ValueError, match='differ'):
        list(iter_shards(tmp_path / 'a' / 'v', 'train', {}))


@needs_openhex
def test_producer_refuses_tampered_replays_and_undeclared_roots(tmp_path):
    from scripts.openhex_replay_native_rows import run
    out = harvest_dir(tmp_path, FAITHFUL)
    cfg = declare(tmp_path, out, FAITHFUL)
    with pytest.raises(ValueError, match='status'):
        run({**cfg, 'roots': {'t': {**cfg['roots']['t'], 'status': 'predeclared'}}}, 't', out, tmp_path / 'x',
            require_clean=False)
    with pytest.raises(ValueError, match='differs'):
        bad = dict(cfg['roots']['t'], game_ids_sha256='0' * 64)
        run({**cfg, 'roots': {'t': bad}}, 't', out, tmp_path / 'y', require_clean=False)
    path = out / f'{FAITHFUL[1]}.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='bytes differ'):
        run(cfg, 't', out, tmp_path / 'z', require_clean=False)


@pytest.mark.parametrize('name', ['pilot', 'full'])
def test_declaration_holds_out_test_games_and_pins_the_roots(name):
    from scripts.openhex_replay_native_rows import is_test
    pilot = CONFIG['roots'][name]
    train, test = pilot['game_ids']['train'], pilot['game_ids']['test']
    assert not set(train) & set(test) and train == sorted(train) and test == sorted(test)
    assert all(is_test(g, CONFIG['test_first_byte_below']) for g in test)
    assert not any(is_test(g, CONFIG['test_first_byte_below']) for g in train)
    ids = sorted(train + test)
    assert pilot['games'] == len(ids)
    assert pilot['game_ids_sha256'] == hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    assert pilot['split'] == {'train': [pilot['index_offset'], len(train)],
                              'test': [pilot['index_offset'] + len(train), len(test)]}
    assert set(CONFIG['parity']['game_ids']) <= set(ids)
    if name == 'full':
        reused = CONFIG['oh1_history']['reused_dev_evidence']
        assert set(reused['consulted_test_ids']) <= set(test) and len(reused['consulted_test_ids']) == reused['consulted_test_games']
        assert set(CONFIG['roots']['pilot']['game_ids']['test']) <= set(test)
        assert pilot['index_offset'] >= CONFIG['roots']['pilot']['index_offset'] + CONFIG['roots']['pilot']['games']


def test_seed_from_archive_copies_read_only_and_checks_inventory_pins(tmp_path):
    archive = tmp_path / 'archive'
    (archive / 'replays').mkdir(parents=True)
    listing = {}
    for g in (*FAITHFUL, LEFT):
        raw = (FIXTURES / f'{g}.json').read_bytes()
        (archive / 'replays' / f'{g}.json').write_bytes(raw)
        listing[g] = row_for(json.loads(raw))
    inv = [{'id': FAITHFUL[0], 'replay_sha256': hashlib.sha256((FIXTURES / f'{FAITHFUL[0]}.json').read_bytes()).hexdigest()},
           {'id': LEFT, 'replay_sha256': '0' * 64}]
    (archive / 'fetch-2026-12-14-new.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in inv))
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in (archive / 'replays').iterdir()}
    out = tmp_path / 'out'
    out.mkdir()
    counts = harvest.seed_from_archive(out, archive, listing, log=lambda *_: None)
    assert counts['copied'] == 2 and list(counts['refused']) == [LEFT]
    kept = harvest.verify_manifest(out)
    assert set(kept) == set(FAITHFUL) and kept[FAITHFUL[0]]['archive_pinned'] and not kept[FAITHFUL[1]]['archive_pinned']
    assert before == {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in (archive / 'replays').iterdir()}
    again = harvest.seed_from_archive(out, archive, listing, log=lambda *_: None)
    assert again['copied'] == 0 and again['already_kept'] == 2
    http, seen, _ = http_with([])
    assert harvest.plan(listing, harvest.read_manifest(out)) == [listing[LEFT]] and seen == []


@pytest.mark.parametrize('fetch_first', [False, True])
def test_a_seal_of_zero_replays_pins_the_empty_manifest_and_verifies(tmp_path, fetch_first):
    """Codex HOLD #468: a --list-only seal (no fetch) or an empty fetch must seal and verify the empty manifest."""
    out = tmp_path / 'r'
    out.mkdir()
    if fetch_first:
        http, seen, _ = http_with([])
        assert harvest.fetch(http, out, []) == [] and seen == []
    doc = harvest.seal(out, 'test', 0, [])
    assert doc['manifest_jsonl_sha256'] == hashlib.sha256(b'').hexdigest() and doc['games'] == {}
    assert harvest.verify_manifest(out) == {}
    (out / 'manifest.jsonl').write_text('{"id": "x", "sha256": "0"}\n')
    with pytest.raises(ValueError, match='differs'):
        harvest.verify_manifest(out)


@needs_openhex
def test_a_trailing_all_skipped_shard_is_written_and_read(tmp_path):
    """Codex HOLD #468: a shard whose only game fails lockstep (playerLeft) is an empty encoder-width shard that keeps
    the skipped index and reason, for both kinds, and the reader accepts it."""
    from scripts.openhex_replay_native_rows import run
    from scripts.train_value_v2 import iter_shards
    ids = (*FAITHFUL, LEFT)
    out = harvest_dir(tmp_path, ids)
    cfg = {**declare(tmp_path, out, ids), 'shard_games': 1}
    done = run(cfg, 't', out, tmp_path / 'a', log=lambda *_: None, require_clean=False)
    for kind, sub, extra in (('value', 'v', ('seat', 'turn', 'bot')), ('setup', 's', ('setup_round', 'vertex', 'bot'))):
        assert list(done[kind]['skipped_games']) == [LEFT]
        empty = []
        for split, (lo, _) in done[kind]['config']['split'].items():
            for k, z in enumerate(iter_shards(tmp_path / 'a' / sub, split, {}, extra)):
                assert z['x'].shape[1] == 1324
                if not len(z['y']):
                    side = json.loads((tmp_path / 'a' / sub / f'{split}-{k:04d}.json').read_text())
                    assert side['game_ids'] == {str(lo + k): LEFT} and 'playerLeft' in side['skipped_games'][str(lo + k)]
                    empty.append(lo + k)
        assert len(empty) == 1
