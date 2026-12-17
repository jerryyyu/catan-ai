"""Search recording (scripts/search_record.py) and the two-host, pausable value-data-r19-500k producer
(scripts/onpolicy_rows.py): declaration, stride 1, host slices, release/take-over, merge, HOLD pause and resume,
record parity (recording never changes play) and the hidden-information boundary."""
import hashlib
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
DECL = ROOT / 'experiments' / 'value-data-r19-500k.json'
quiet = lambda *a, **k: None   # noqa: E731


# ------------------------------------------------------------------------------------------------ declaration
def test_r19_declaration_is_predeclared_stride_1_recorded_and_two_host():
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    assert raw['status'] == 'ready' and raw['stride'] == 1 and raw['shard_games'] == 1000
    assert raw['seat_options']['r19'] == 'plugin:scripts.value_swap_seat:make_r16_vp_to_v3_seat:checkpoints/value-t16v3'
    assert raw['seat_options']['r19_fast'] == 'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:checkpoints/value-t16v3'
    assert raw['selected_seat'] == raw['seat_options']['r19_record'] == \
        'plugin:scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat:checkpoints/value-t16v3'   # #517 + #571
    assert op.load_config(DECL, host='ultra')['seats']['ours'] == raw['seat_options']['r19_record']
    assert {k: (v['share'], v['seats']) for k, v in raw['lineups'].items()} == {
        'self': (5, ['ours'] * 4), 'gs3': (3, ['ours', 'gs', 'gs', 'gs']),
        'mix_gs2': (1, ['ours', 'gs', 'gs', 'catanrl']), 'mix_crl2': (1, ['ours', 'gs', 'catanrl', 'catanrl'])}
    assert set(raw['search_record']) == op.SEARCH_KEYS and raw['search_record']['teacher']['kind'] == 'wide_beam'
    with pytest.raises(op.Refused, match='--host'):
        op.load_config(DECL, smoke_seat='smoke_v2')
    cfg = op.load_config(DECL, smoke_seat='smoke_v2', host='mini')
    assert cfg['host'] == 'mini' and op.shard_kinds(cfg)[-2:] == op.SEARCH_FILES
    games = {h: sum(n for _, n in x['split'].values()) for h, x in raw['hosts'].items()}
    assert games == {'ultra': 440000, 'mini': 60000}
    assert sum(x['split']['test'][1] for x in raw['hosts'].values()) == 25000
    vpto = json.loads((ROOT / 'experiments' / 'value-data-vpto-500k.json').read_text())
    for h in raw['hosts'].values():   # fresh seeds: disjoint from value-data-vpto-500k
        for lo, n in h['split'].values():
            for lo2, n2 in vpto['split'].values():
                assert lo + n <= lo2 or lo2 + n2 <= lo


def test_host_seed_blocks_are_disjoint_and_each_host_has_its_own_workload(tmp_path):
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    ready = {**raw, 'status': 'ready'}
    path = tmp_path / 'ready.json'
    path.write_text(json.dumps(ready))
    plans = {h: {(s, n, f) for s, n, f, _ in op.shards_of(op.load_config(path, host=h))} for h in ('ultra', 'mini')}
    seeds = {h: {f + k for _, _, f in p for k in range(1000)} for h, p in plans.items()}
    assert not seeds['ultra'] & seeds['mini'] and len(seeds['ultra'] | seeds['mini']) == 500000
    assert (len(plans['ultra']), len(plans['mini'])) == (440, 60)
    bad = {**ready, 'hosts': {**ready['hosts'], 'mini': {**ready['hosts']['mini'],
                                                         'split': {'train': [22417000, 10000]}}}}
    path.write_text(json.dumps(bad))
    with pytest.raises(op.Refused, match='overlap'):
        op.load_config(path, host='mini')


def test_public_context_matches_encoding_v3_when_present():
    """The ctx column is encoding_v3.context's variable part (skips until Release 19's encoding_v3 is on the tree)."""
    ev3 = pytest.importorskip('encoding_v3')
    import onpolicy_rows as op
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'p{i}' for i in range(4)], 3)
    rng = random.Random(3)
    checked = 0
    while game.winner is None and game.turn < 80:
        s = game.current
        view = Observation.from_game(game, s)
        if view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions):
            ctx, ours = ev3.context(view), op.public_context(view)
            assert ours == [*(n for p in ctx.played for n in p), *ctx.bought, int(ctx.played_development),
                            ctx.free_roads]
            checked += 1
        game.apply(s, rng.choice(game.legal_actions(s)))
    assert checked


def test_stride_1_selects_every_handoff_and_stride_4_still_rotates():
    import onpolicy_rows as op
    for seed in range(22000000, 22000040):
        assert all(op.row_selector(seed, 1)(k) for k in range(200))
        sel = op.row_selector(seed, 4)
        picked = [k for k in range(400) if sel(k)]
        assert len(picked) == 100 and {k % 4 for k in picked} == {0, 1, 2, 3}


def _decl(tmp_path, games=40):
    """The r19 declaration with a 40-game smoke block (4 shards of 10)."""
    raw = json.loads(DECL.read_text())
    raw['smoke'] = {**raw['smoke'], 'games': games}
    path = tmp_path / 'r19.json'
    path.write_text(json.dumps(raw))
    return path


# ------------------------------------------------------------------------------------------------ mock producer
def _producer(monkeypatch, *, ident=None, hold_after=None, out_for_hold=None):
    """run() with fake games and every shard file (search files included); ``hold_after`` writes HOLD 'now' when that
    many games of the session have been submitted and leaves the rest pending."""
    import concurrent.futures
    import onpolicy_rows as op
    A = {'source': {'head': 'a' * 40, 'dirty': False}, 'catanrl': {'v': 'A'}, 'goodsettler': {'engine_sha256': 'g'},
         'weights': {'w': '1'}, **(ident or {})}
    played, submitted = [], []

    class Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, task):
            submitted.append(task[0])
            fut = concurrent.futures.Future()
            if hold_after is not None and len(submitted) > hold_after:
                (Path(out_for_hold) / 'HOLD').write_text('now')
                return fut   # never completes: a game still running when the hold arrives
            fut.set_result(fn(task))
            return fut

    def play(task):
        played.append(task[0])
        return {'index': task[0], 'skip': None, 'game': {'seed': task[0], 'seats': ['ours'] * 4, 'gs_runtimes': {},
                                                          'lineup': 'self', 'play_s': 1.0}}

    def write(out, split, number, seeds, results, session, cfg=None):
        stem = op.stem_of(out, split, number)
        kinds = op.shard_kinds(cfg)
        for kind, path in op.shard_paths(stem, kinds).items():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(f'{kind}{seeds[0]}'.encode())
        rec = {'split': split, 'number': number, 'session': session, 'rows': 4, 'seeds': [seeds[0], seeds[-1]],
               'counts': {'games': len(results), 'unhealthy': 0, 'truncated': 0}, 'lineups': {'self': len(results)},
               'search': {'decisions': 1, 'rows': 2, 'width': 3}, 'host': cfg.get('host'),
               'sha256': {k: op.file_sha(p) for k, p in op.shard_paths(stem, kinds).items()}}
        op.publish_ok(stem, rec)
        return rec

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(op, 'play', play)
    monkeypatch.setattr(op, 'write_complete_shard', write)
    monkeypatch.setattr(op, 'session_identity', lambda cfg, path, smoke: {**A, 'config_sha256': op.file_sha(path),
                                                                          'host': cfg.get('host')})
    monkeypatch.setattr(op, 'current_identity', lambda cfg: {k: A[k] for k in ('source', 'catanrl', 'goodsettler')})
    return played


def _run(op, decl, host, out, **kw):
    return op.run(op.load_config(decl, smoke_seat='smoke_v2', host=host), decl, out, 2, smoke=True, log=quiet, **kw)


def test_each_host_seals_its_own_root_and_the_seal_covers_the_search_files(tmp_path, monkeypatch):
    import onpolicy_rows as op
    pytest.importorskip('numpy')
    decl = _decl(tmp_path)
    _producer(monkeypatch)
    assert _run(op, decl, 'ultra', tmp_path / 'u')['status'] == 'sealed'
    done = json.loads((tmp_path / 'u' / 'DONE.json').read_text())
    assert done['host'] == 'ultra' and len(done['shards']) == 4
    assert all(set(f) == set(op.SHARD_FILES + op.SEARCH_FILES) for f in done['shard_files_sha256'].values())
    assert (tmp_path / 'u' / 'search' / 'smoke-0000.npz').is_file()
    assert not list((tmp_path / 'u').glob('smoke-*.search*'))   # never beside the value shards' npz glob
    with pytest.raises(op.Refused, match='another'):   # another host's workload never matches this seal
        op.check_seal(tmp_path / 'u', op.load_config(decl, smoke_seat='smoke_v2', host='mini'), decl)
    (tmp_path / 'u' / 'search' / 'smoke-0003.npz').write_bytes(b'tampered')
    with pytest.raises(op.Refused, match='smoke-0003.npz'):
        op.check_seal(tmp_path / 'u')


# ------------------------------------------------------------------------------------------------ pause / resume
def test_hold_shard_stops_between_shards_and_resume_completes(tmp_path, monkeypatch):
    import onpolicy_rows as op
    pytest.importorskip('numpy')
    decl = _decl(tmp_path)
    _producer(monkeypatch)
    out = tmp_path / 'u'
    out.mkdir()
    (out / 'HOLD').write_text('shard')
    res = _run(op, decl, 'ultra', out)
    assert res['status'] == 'held' and res['complete'] == 0 and not list((out / 'ok').glob('*.json'))
    (out / 'HOLD').unlink()
    assert _run(op, decl, 'ultra', out)['status'] == 'sealed'


def test_hold_now_mid_shard_publishes_nothing_and_resume_equals_an_uninterrupted_run(tmp_path, monkeypatch):
    import onpolicy_rows as op
    pytest.importorskip('numpy')
    decl = _decl(tmp_path)
    ref = tmp_path / 'ref'
    _producer(monkeypatch)
    _run(op, decl, 'ultra', ref)
    out = tmp_path / 'u'
    out.mkdir()
    _producer(monkeypatch, hold_after=12, out_for_hold=out)   # shard 0 completes; shard 1 is held after 2 games
    res = _run(op, decl, 'ultra', out)
    assert res['status'] == 'held' and res['complete'] == 1 and res['held'] == 'now'
    assert sorted(p.name for p in (out / 'ok').glob('*.json')) == ['smoke-0000.json']
    assert not list(out.glob('smoke-0001.*'))   # no file of the held shard
    (out / 'HOLD').unlink()
    _producer(monkeypatch)
    assert _run(op, decl, 'ultra', out)['status'] == 'sealed'
    a, b = (json.loads((d / 'DONE.json').read_text()) for d in (ref, out))
    assert a['shard_files_sha256'] == b['shard_files_sha256'] and a['arrays_sha256'] == b['arrays_sha256']


# ------------------------------------------------------------------------------------------------ shard files
def test_search_files_are_deterministic_and_load_as_s0_afterstates(tmp_path):
    np = pytest.importorskip('numpy')
    import onpolicy_rows as op
    import search_record as sr

    def payload(seed, n):
        sink = sr.GameSink(seed)
        for d in range(2):
            x = (np.arange(n * 5, dtype=np.float64).reshape(n, 5) / 7 + d).astype(np.float16)
            plan = {'rows': n, 'first_move': 0, 'raw': 0.5, 'road_bias': 0.0, 'log_prior': None, 'final': 0.5}
            sink.emit({'plans': [plan], 'seat': 0, 'chosen': 0}, {'x': x, 'plan': [0] * n, 'weight': [1.0] * n})
        return sr.pack(sink.payload(), 6)

    results = [{'search': payload(10, 3)}, {'search': None}, {'search': payload(11, 2)}]
    digests = []
    for k in range(2):
        out = tmp_path / str(k)
        out.mkdir()
        info = op.write_search(out, 'smoke', 0, results, 6)
        digests.append([op.file_sha(p) for p in op.shard_paths(out / 'smoke-0000', op.SEARCH_FILES).values()])
    assert digests[0] == digests[1] and info == {'decisions': 4, 'rows': 10, 'width': 5}
    with np.load(out / 'search' / 'smoke-0000.npz') as z:
        assert z['x'].shape == (10, 5) and z['x'].dtype == np.float16
        assert z['game'].tolist() == [10] * 6 + [11] * 4 and z['decision'].tolist() == [0] * 3 + [1] * 3 + [0, 0, 1, 1]
        assert z['p_raw'].tolist() == [0.5] * 4 and z['p_chosen'].all() and np.isnan(z['p_log_prior']).all()
    import gzip
    lines = gzip.decompress((out / 'search' / 'smoke-0000.jsonl.gz').read_bytes()).decode().splitlines()
    assert [json.loads(line)['decision'] for line in lines] == [0, 1, 0, 1]


def test_only_generator_seats_are_recorded_through_the_factory_bridge():
    import search_record as sr

    class Bridge:
        policies = {}

        @staticmethod
        def factory(seed):
            return seed

    class Driver:
        bridge = Bridge()
    src = (ROOT / 'scripts' / 'onpolicy_rows.py').read_text()
    assert "RECORD_WRAP if recording and label == 'ours'" in src
    import types
    sys.modules['fake_seat_mod'] = types.SimpleNamespace(make=lambda **kw: Driver())
    driver = sr.seat(client=None, color='red', seed=1, arg='plugin:fake_seat_mod:make:x')
    with pytest.raises(TypeError, match='RankedPlanner'):   # a planner the recorder cannot read is refused
        driver.bridge.factory(5)


# ------------------------------------------------------------------------------------------------ real planners
def _planners():
    pytest.importorskip('torch')
    np = pytest.importorskip('numpy')
    if not all((ROOT / p).is_file() for p in ('checkpoints/value-t15c.npz', 'checkpoints/u158.npz')):
        pytest.skip('Release 16 exports not installed')
    from scripts.value_swap_seat import FACTORY_BASES, make_planner
    base = FACTORY_BASES['make_r16_vp_to_seat']

    def make(seed, i, lazy=False):
        bot = make_planner('checkpoints/value-t15c', random.Random(seed * 17 + i + 1), base=base)
        if lazy:
            from scripts.vpto_perf_picker import accelerated_class
            bot.__class__ = accelerated_class(type(bot))
        return bot
    return make, np


TEACHER = {'kind': 'wide_beam', 'fraction': 0.3, 'width': 12, 'depth': 5, 'full_menu': True}


def _game(seed, make, record, lazy, max_turns=1000, **options):
    import search_record as sr
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'p{i}' for i in range(4)], seed)
    bots = [sr.install(make(seed, i, lazy), **options) if record else make(seed, i, lazy) for i in range(4)]
    sink = sr.SINK = sr.GameSink(seed)
    digest = hashlib.sha256()
    try:
        while game.winner is None and game.turn < max_turns:
            s = game.current
            action = bots[s].choose(Observation.for_policy(game, s, bots[s]), s)
            digest.update(json.dumps([s, action], sort_keys=True).encode())
            game.apply(s, action)
    finally:
        sr.SINK = None
    return digest.hexdigest(), sink


@pytest.mark.parametrize('lazy', [False, True])
def test_recording_never_changes_play_and_scores_verify(lazy):
    """All four seats recorded vs none: byte-identical action traces; every recorded plan score was recomputed from
    the spied logits and matched the planner bit for bit (install raises otherwise)."""
    make, np = _planners()
    for seed in (7, 31):
        plain, _ = _game(seed, make, False, lazy, max_turns=40 if seed == 31 else 1000)
        traced, sink = _game(seed, make, True, lazy, max_turns=40 if seed == 31 else 1000, prior_fill=1.0,
                             teacher=TEACHER)
        assert plain == traced   # the teacher (30% of picks, off-path) and the prior fill never change play
        payload = sink.payload()
        recs = [json.loads(line) for line in payload['lines']]
        assert recs and {r['seat'] for r in recs} == {0, 1, 2, 3}
        stored = sum(p['rows'] or 0 for r in recs if r['kind'] == 'plan'
                     for p in r['plans'] + ((r['teacher'] or {}).get('plans') or []))
        assert stored + sum(bool(r['root_row']) for r in recs if r['kind'] == 'plan') == len(payload['x'])
        assert any(r['kind'] == 'plan' and r['teacher'] and r['teacher']['plans'] for r in recs)
        assert all(r['scores'] == [p['raw'] for p in r['plans']] for r in recs if r['kind'] == 'plan')
        if lazy:   # the lazy picker skips decisive priors; the recorder completes them for the record only
            picks = [r for r in recs if r['kind'] == 'plan']
            assert {r['prior_source'] for r in picks} == {'search', 'recorder'}
            assert all(r['prior_agrees'] for r in picks if r['prior_source'] == 'recorder')
        assert all(p['log_prior'] is not None for r in recs if r['kind'] == 'plan' for p in r['plans'])


def _fake_hidden(game, seat, rng):
    """A clone where every opponent's resource mix and development cards are replaced (same totals and counts)."""
    from catan_ai.engine import RESOURCES
    fake = game.clone(copy_rng=True, copy_events=True)
    for i, p in enumerate(fake.players):
        if i == seat:
            continue
        total = sum(p.resources.values())
        cut = sorted(rng.randint(0, total) for _ in range(len(RESOURCES) - 1))
        counts = [b - a for a, b in zip([0, *cut], [*cut, total])]
        p.resources = {r: n for r, n in zip(RESOURCES, counts)}
        p.development = ['monopoly' if c != 'victory_point' else 'knight' for c in (p.development or ())]
    return fake


def test_hidden_opponent_hands_never_reach_the_record():
    """Boundary: our seat's recorder fed the true game and a game whose opponents' hidden hands and development cards
    are swapped decides alike and records identical records and afterstate rows."""
    import search_record as sr
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    make, np = _planners()
    seed, me = 11, 0
    game = Game.new([f'p{i}' for i in range(4)], seed)
    others = {i: make(seed, i) for i in range(1, 4)}
    true_bot, fake_bot = (sr.install(make(seed, me), prior_fill=1.0, teacher=TEACHER) for _ in range(2))
    rng, compared = random.Random(5), 0
    while game.winner is None and game.turn < 60:
        s = game.current
        if s != me:
            action = others[s].choose(Observation.for_policy(game, s, others[s]), s)
        else:
            fake = _fake_hidden(game, me, rng)
            sinks = []
            actions = []
            for bot, g in ((true_bot, game), (fake_bot, fake)):
                sink = sr.SINK = sr.GameSink(seed)
                try:
                    actions.append(bot.choose(Observation.for_policy(g, me, bot), me))
                finally:
                    sr.SINK = None
                sinks.append(sink.payload())
            assert actions[0] == actions[1]
            a, b = sinks
            assert a['lines'] == b['lines'] and a['x'].tobytes() == b['x'].tobytes()
            compared += len(a['lines'])
            action = actions[0]
        game.apply(s, action)
    assert compared >= 10


def test_v3_rows_rebuild_exactly_from_float16_v2_rows_and_context():
    """encoding_v3.extend reads only flags and integer counts of the v2 columns, so extend(float16 x, ctx) cast to
    float16 equals the float16 cast of extend(x, ctx) on the planner's float64 rows (skips until Release 19's
    encoding_v3 is on the tree)."""
    ev3 = pytest.importorskip('encoding_v3')
    make, np = _planners()
    rows = []
    real = make

    def spying(seed, i, lazy=False):   # an instance _logits the recorder's spy keeps: sees the float64 rows
        bot = real(seed, i, lazy)
        inner = bot._logits
        bot._logits = lambda r: (rows.extend(np.asarray(x, np.float64) for x in r), inner(r))[1]
        return bot
    _game(7, spying, True, False, max_turns=30)
    x = np.asarray(rows)
    for own in ((0,) * 5, (1, 2, 0, 1, 0)):
        ctx = ev3.Context(played=((0, 1, 0),) * 4, phase='actions', rolled=True, played_development=False,
                          free_roads=0, offer=None, pending_vertex=None, bought=(0, 1, 0, 0, 0), root_own=own,
                          root_knights=1)
        exact = ev3.extend(x, ctx).astype(np.float16)
        rebuilt = ev3.extend(x.astype(np.float16).astype(np.float64), ctx).astype(np.float16)
        assert exact.tobytes() == rebuilt.tobytes()


def test_copy_of_install_is_instance_only():
    make, _ = _planners()
    import search_record as sr
    bot = make(3, 0)
    cls_attrs = {k: getattr(type(bot), k) for k in ('choose', '_pick', '_score_sequences', '_argmax')}
    sr.install(bot)
    assert {k: getattr(type(bot), k) for k in cls_attrs} == cls_attrs and bot.search_recording == sr.SCHEMA
    assert all(k in vars(bot) for k in cls_attrs)   # instance hooks only: the class and its pins are untouched


# ------------------------------------------------------------------------------------------------ Codex HOLD @bc884ff7
def _pool_of(futures_for):
    class Pool:
        def __init__(self):
            self.n = 0

        def submit(self, fn, task):
            self.n += 1
            return futures_for(self.n, task)
    return Pool()


def test_hold_now_written_while_the_last_game_completes_discards_the_shard(tmp_path):
    """Codex HOLD 1: HOLD 'now' that lands during submission / as the last game completes must still hold the shard
    (bc884ff7 checked it only on a polling timeout and published the shard)."""
    import concurrent.futures
    import onpolicy_rows as op

    def futures_for(n, task):
        fut = concurrent.futures.Future()
        if n == 3 and not (tmp_path / 'HOLD').exists():
            (tmp_path / 'HOLD').write_text('now')
        fut.set_result(task)
        return fut
    assert op.play_shard(_pool_of(futures_for), [1, 2, 3], tmp_path, poll=0.01) is None
    (tmp_path / 'HOLD').write_text('shard')   # stop-after-shard mode never discards the shard in flight
    assert op.play_shard(_pool_of(futures_for), [1, 2, 3], tmp_path, poll=0.01) == [1, 2, 3]


def test_a_worker_timeout_error_propagates_instead_of_spinning(tmp_path, monkeypatch):
    """Codex HOLD 2: a game that raised TimeoutError was read as 'still running' and polled forever."""
    import concurrent.futures
    import onpolicy_rows as op
    calls = []
    real = op.hold_state

    def counted(out):
        calls.append(1)
        if len(calls) > 20:
            raise AssertionError('play_shard keeps polling a failed game')
        return real(out)
    monkeypatch.setattr(op, 'hold_state', counted)

    def futures_for(n, task):
        fut = concurrent.futures.Future()
        if n == 2:
            fut.set_exception(TimeoutError('worker timeout'))
        else:
            fut.set_result(task)
        return fut
    with pytest.raises(TimeoutError, match='worker timeout'):
        op.play_shard(_pool_of(futures_for), [1, 2, 3], tmp_path, poll=0.01)


def test_a_declared_v3_seat_without_its_context_refuses_and_a_wrapped_context_is_read():
    """Codex HOLD 3: a v3 pick must never be recorded as v2. ``net.rows.reference.ctx`` (the fast seat's wrapper) is
    read; a declared v3 export with no bound context refuses."""
    import types
    import search_record as sr
    ctx = types.SimpleNamespace(phase='actions')   # any bound context object
    v3 = {'encoder': 'v3'}
    wrapped = types.SimpleNamespace(net=types.SimpleNamespace(meta=v3, rows=types.SimpleNamespace(
        reference=types.SimpleNamespace(ctx={'phase': 'actions'}))))
    assert sr._context(wrapped) == {'phase': 'actions'}
    unbound = types.SimpleNamespace(net=types.SimpleNamespace(meta=v3, rows=None))
    with pytest.raises(ValueError, match='encoder-v3'):
        sr._context(unbound)
    inner_meta = types.SimpleNamespace(net=types.SimpleNamespace(inner=types.SimpleNamespace(meta=v3), rows=None))
    with pytest.raises(ValueError, match='encoder-v3'):
        sr._context(inner_meta)
    v2 = types.SimpleNamespace(net=types.SimpleNamespace(meta={'value_arm': 't15c'}))
    assert sr._context(v2) is None and ctx.phase == 'actions'


def test_real_v3_seat_records_rows_that_rebuild_exactly_what_its_value_net_scored():
    """Before launch: the Release 19 planner (t16v3) recorded through every seat; each recorded afterstate row,
    extended with its record's v3 context, is bit for bit (float16) a row the v3 net actually scored."""
    np = pytest.importorskip('numpy')
    pytest.importorskip('torch')
    ev3 = pytest.importorskip('encoding_v3')
    import gzip  # noqa: F401
    if not all((ROOT / p).is_file() for p in ('checkpoints/value-t16v3.npz', 'checkpoints/u158.npz')):
        pytest.skip('Release 19 exports not installed')
    import search_record as sr
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.value_swap_seat import FACTORY_BASES, make_planner
    base = FACTORY_BASES['make_r16_vp_to_v3_seat']
    seen = set()
    seed = 7
    bots = []
    for i in range(4):
        bot = make_planner('checkpoints/value-t16v3', random.Random(seed * 17 + i + 1), base=base)
        inner = bot.net.inner
        score = inner.logits

        def spy(rows, score=score):
            for r in np.asarray(rows, np.float64).astype(np.float16):
                seen.add(r.tobytes())
            return score(rows)
        inner.logits = spy
        bots.append(sr.install(bot, prior_fill=1.0, teacher=TEACHER))
    game = Game.new([f'p{i}' for i in range(4)], seed)
    sink = sr.SINK = sr.GameSink(seed)
    try:
        while game.winner is None and game.turn < 30:
            s = game.current
            game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
    finally:
        sr.SINK = None
    payload = sink.payload()
    recs = {r['decision']: r for r in map(json.loads, payload['lines'])}
    picks = [r for r in recs.values() if r['kind'] == 'plan']
    assert picks and all(r['encoder'] == 'v3' and r['v3_context'] for r in picks)
    checked = 0
    for k in range(len(payload['x'])):
        if payload['plan'][k] == sr.ROOT_PLAN:
            continue
        ctx = ev3.Context(**recs[int(payload['decision'][k])]['v3_context'])
        v3 = ev3.extend(payload['x'][k:k + 1].astype(np.float64), ctx).astype(np.float16)[0]
        assert v3.tobytes() in seen
        checked += 1
    assert checked > 100


QUALIFIED_BIN = '7602641203b7fe9ce372a3a79c40401eb80a80ae5f6a3f2b1f49024cb6692981'
QUALIFIED_SRC = '1aa679051fced52b59e7b12f898f4224fca43d9b57acc29b896fc991a691b5a8'


def _accel_identity(**changes):
    return {'backend': 'accel-fp32', 'source': '4242928e2deba104fbcba6a7f01c069d6bb9ec54',
            'weights_sha256': '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07',
            'config_sha256': 'f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220',
            'engine_sha256': '118115ac991610cb783a57c4f091dcd630e8e00c7c0be96caa7a0abbba001366',
            'accel_source_sha256': QUALIFIED_SRC, 'accel_binary_sha256': QUALIFIED_BIN, 'accelerate': True,
            'threads': 1, **changes}


def _fake_accel(monkeypatch, ident):
    import types
    fake = types.SimpleNamespace(runtime=lambda pid: types.SimpleNamespace(identity=dict(ident)))
    monkeypatch.setitem(sys.modules, 'tools.openhex.goodsettler_accel', fake)


def test_goodsettler_probe_follows_the_declared_backend_and_the_qualified_pins(monkeypatch):
    """The session probe comes from the module the declaration seats (accel since #564), and an accel probe must be the
    declared build with a committed PASS record; the PyTorch backend keeps working unpinned."""
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    assert raw['seats']['gs'] == 'plugin:tools.openhex.goodsettler_accel:make:uniform'
    assert raw['goodsettler_accel_runtime'] == {'binary_sha256': QUALIFIED_BIN, 'source_sha256': QUALIFIED_SRC}
    assert op.accel_pins(raw) == (QUALIFIED_BIN, QUALIFIED_SRC)
    _fake_accel(monkeypatch, _accel_identity())
    assert op.goodsettler_identity(raw)['accel_binary_sha256'] == QUALIFIED_BIN
    with pytest.raises(op.Refused, match='unknown GoodSettler backend'):
        op.goodsettler_identity({'seats': {'gs': 'plugin:tools.openhex.other:make:uniform'}})
    torch_seats = {'seats': {**raw['seats'], 'gs': 'plugin:tools.openhex.goodsettler:make:uniform'}}
    import types
    monkeypatch.setitem(sys.modules, 'tools.openhex.goodsettler', types.SimpleNamespace(
        runtime=lambda pid: types.SimpleNamespace(identity={'engine_sha256': 'g', 'torch': '2.5.1'})))
    assert op.goodsettler_identity(torch_seats) == {'engine_sha256': 'g', 'torch': '2.5.1'}   # stock: no accel pins


def test_an_unqualified_accel_binary_every_seat_agrees_on_is_refused(monkeypatch, tmp_path):
    """Codex HOLD on #570 @a79f62ee: a rebuilt accel library with its own consistent receipt (binary sha 64 zeros)
    reported identically by every GoodSettler seat must refuse before any generation, fresh or resumed."""
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    zeros = _accel_identity(accel_binary_sha256='0' * 64)
    _fake_accel(monkeypatch, zeros)
    with pytest.raises(op.Refused, match='not the declared qualified build'):
        op.goodsettler_identity(raw)
    _fake_accel(monkeypatch, _accel_identity(accel_source_sha256='1' * 64))
    with pytest.raises(op.Refused, match='not the declared qualified build'):
        op.goodsettler_identity(raw)
    _fake_accel(monkeypatch, _accel_identity(accelerate=False))
    with pytest.raises(op.Refused, match='not the declared qualified build'):
        op.goodsettler_identity(raw)
    for block in ({}, {'binary_sha256': '0' * 64, 'source_sha256': QUALIFIED_SRC},
                  {'binary_sha256': QUALIFIED_BIN, 'source_sha256': '0' * 64}):   # missing or unqualified pins
        bad = {**raw, 'goodsettler_accel_runtime': block}
        with pytest.raises(op.Refused, match='goodsettler_accel_runtime|no PASS qualification'):
            op.accel_pins(bad)
        path = tmp_path / 'bad.json'
        path.write_text(json.dumps(bad))
        with pytest.raises(op.Refused, match='goodsettler_accel_runtime|no PASS qualification'):
            op.load_config(path, smoke_seat='r19_fast', host='ultra')
    src = (ROOT / 'scripts' / 'onpolicy_rows.py').read_text()
    assert "'goodsettler': goodsettler_identity(cfg)" in src   # session start (resume included) and every shard


def test_admission_parses_the_record_seat_like_the_fast_seat_and_refuses_unknown_ones():
    """The record seat (#571's planner on #517's fast seat) is admitted as a fast v3 seat: qualified on its own traces
    (``vpto_perf_record_priors.traces``) and attested through ``make_record_planner``; other factories or a v2 stem
    refuse."""
    import inspect
    from scripts import openhex_arena as oa
    from scripts.value_swap_seat import FACTORY_BASES
    spec = 'plugin:scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat:checkpoints/value-t16v3'
    assert oa._swap_seat(spec) == ('checkpoints/value-t16v3', FACTORY_BASES['make_r16_vp_to_v3_seat'])
    assert oa._fast_v3(spec) and oa._record_v3(spec) and not oa._record_v3(spec.replace('record_priors', 'v3'))
    for bad in ('plugin:scripts.vpto_perf_record_priors:make:checkpoints/value-t16v3',
                'plugin:scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat:checkpoints/value-t15c'):
        with pytest.raises(oa.AdmissionRefused, match='unknown fast v3 seat'):
            oa._swap_seat(bad)
    assert 'make_record_planner' in inspect.getsource(oa._attested)
    assert 'record_traces' in inspect.getsource(oa._traces)
