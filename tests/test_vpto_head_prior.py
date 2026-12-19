"""The search-head prior seat (scripts/vpto_head_prior.py): prior arithmetic, wiring, and served-vs-offline parity."""
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'tests'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import vpto_head_prior as hp  # noqa: E402


class _StubHead:
    """Scores each row by its first column (rows are passed through ``v3_rows``, so the stub patches that too)."""

    def __init__(self):
        self.calls = 0

    def scores(self, x):
        self.calls += 1
        return [float(r[0]) for r in x]


def test_head_prior_groups_plans_by_first_move(monkeypatch):
    monkeypatch.setattr(hp, 'v3_rows', lambda rows, ctx: rows)
    a, b, c, end = {'type': 'a'}, {'type': 'b'}, {'type': 'c'}, {'type': 'end_turn'}
    moves = [a, b, c, end]
    scored = [([a], 0.0, None), ([a, b], 0.0, None), ([b], 0.0, None), ([], 0.0, None)]
    rows = [[1.0], [2.0], [4.0], [0.0], [-1.0]]
    # plan 0: one row; plan 1: weighted purchase-like mixture of rows 1 and 2 (row 3 wins at once, never scored);
    # plan 2: one row; plan 3 (end_turn): one row
    specs = [[(1.0, False, 0)], [(0.25, False, 1), (0.5, False, 2), (0.25, True, None)], [(1.0, False, 3)],
             [(1.0, False, 4)]]
    out = hp.head_prior(_StubHead(), rows, specs, scored, moves, None)
    p1 = (0.25 * 2.0 + 0.5 * 4.0) / 0.75
    ga = max(1.0, p1) + math.log(math.exp(1.0 - max(1.0, p1)) + math.exp(p1 - max(1.0, p1)))
    logits = {0: ga, 1: 0.0, 3: -1.0}
    peak = max(logits.values())
    norm = peak + math.log(sum(math.exp(v - peak) for v in logits.values()))
    want = {m: v - norm for m, v in logits.items()}
    assert out[0] == pytest.approx(want[0]) and out[1] == pytest.approx(want[1]) and out[3] == pytest.approx(want[3])
    assert out[2] == pytest.approx(min(want.values()))   # no plan starts with c: the minimum (never read)


def test_head_prior_immediate_win_gets_the_top(monkeypatch):
    monkeypatch.setattr(hp, 'v3_rows', lambda rows, ctx: rows)
    a, b = {'type': 'a'}, {'type': 'b'}
    out = hp.head_prior(_StubHead(), [[3.0]], [[(1.0, False, 0)], None], [([a], 0.0, None), ([b], math.inf, None)],
                        [a, b], None)
    assert out == [0.0, 0.0]


def _wired(monkeypatch, decisive):
    calls = {'u158': 0, 'head': 0}

    class Base:
        ranking = enabled = True
        context = prior = None
        cfg = {'max_penalty': .15, 'prior_weight': .05}

        def scores(self, view, moves, root):   # the u158 prior: must never be reached
            calls['u158'] += 1
            return [0.0] * len(moves)

        def _argmax(self, scored):
            return self.prior

    class Mixed(hp.HeadPriorMixin, Base):
        def _head_scores(self, scored):
            calls['head'] += 1
            return [1.0, 2.0]

    monkeypatch.setattr(hp, '_decisive', lambda scored, cap: decisive)
    bot = Mixed()
    bot._head_cap = {'scorings': [], 'open': None, 'raw': None, 'ctx': None}
    bot.context = SimpleNamespace(actions=['x', 'y'])
    return bot, calls


def test_prior_once_per_pick_and_never_u158(monkeypatch):
    bot, calls = _wired(monkeypatch, decisive=False)
    assert bot._argmax([]) == (['x', 'y'], [1.0, 2.0])
    assert bot._argmax([]) == (['x', 'y'], [1.0, 2.0])   # the road-biased pass reuses it
    assert calls == {'u158': 0, 'head': 1}


def test_decisive_pick_has_no_prior(monkeypatch):
    bot, calls = _wired(monkeypatch, decisive=True)
    assert bot._argmax([]) is None
    assert calls == {'u158': 0, 'head': 0}


def test_unpinned_or_missing_files_refuse(tmp_path, monkeypatch):
    hp.load_head.cache_clear()
    with pytest.raises(ValueError, match='unpinned'):
        hp.load_head('checkpoints/other.pt', hp.TRUNK)
    monkeypatch.setattr(hp, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='missing'):
        hp.load_head()
    (tmp_path / 'checkpoints' / 'c01h').mkdir(parents=True)
    for rel in (hp.HEAD, hp.TRUNK):
        (tmp_path / rel).write_bytes(b'not the pinned weights')
    with pytest.raises(ValueError, match='differs from the pin'):
        hp.load_head()
    hp.load_head.cache_clear()


def test_arena_routes_the_head_seat(monkeypatch):
    from scripts import openhex_arena as oa
    spec = 'plugin:scripts.vpto_head_prior:make_r16_vp_to_v3_head_seat:checkpoints/value-t16v3'
    assert oa._fast_v3(spec) and oa._head_v3(spec) and not oa._record_v3(spec)
    stem, base = oa._swap_seat(spec)
    assert stem == 'checkpoints/value-t16v3'
    seen = []
    monkeypatch.setattr(hp, 'traces', lambda *a: seen.append(a) or ['t'])
    assert oa._traces(spec, 5, 1, 'float64') == ['t'] and seen == [('checkpoints/value-t16v3', 5, 1, 'float64')]
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat('plugin:scripts.vpto_head_prior:make_r16_vp_to_v3_head_seat:checkpoints/value-t15c')


def _native_ready():
    return (os.environ.get('CATAN_ENGINE') == 'cython'
            and all((hp.ROOT / rel).exists() for rel in hp.PINS)
            and (hp.ROOT / 'checkpoints' / 'value-t16v3.npz').exists())


def test_served_prior_matches_offline_head_on_recorded_rows():
    """Parity: the prior the seat served (recorded by ``search_record`` as ``log_prior``) equals the head scored the
    offline way (``search_head.Trunk.rows`` + ``Trunk.features`` on the recorded float16 rows, weighted plan mean,
    logsumexp per first move, log-softmax) on every contested non-decisive pick of a float64 self-play game. Also
    reports the head's cost per prior. Needs the local pinned checkpoints and the Cython engine."""
    if not _native_ready():
        pytest.skip('requires CATAN_ENGINE=cython and the local pinned c01h checkpoints + value-t16v3')
    import json
    import random
    import time

    import numpy as np
    import torch

    from test_search_record import _game
    import search_head as sh

    timings = []
    served = hp.HeadPriorMixin._head_scores

    def timed(self, scored):
        t = time.perf_counter()
        out = served(self, scored)
        timings.append(time.perf_counter() - t)
        return out

    def make(seed, i, _lazy):
        return hp.make_head_planner('checkpoints/value-t16v3', random.Random(seed * 17 + i + 1), 'float64')

    hp.HeadPriorMixin._head_scores = timed
    try:
        _, sink = _game(7, make, True, True, max_turns=1000, prior_fill=0.0)
    finally:
        hp.HeadPriorMixin._head_scores = served
    payload = sink.payload()
    head = hp.load_head()
    ns = SimpleNamespace(encoder='v3', torch=torch, d=head.d, device=torch.device('cpu'), mean=head.mean, sd=head.sd,
                         net=head.trunk, _pooled=None)
    hook = head.trunk.norm.register_forward_hook(lambda _m, _i, out: setattr(ns, '_pooled', out))
    try:
        x = sh.Trunk.rows(ns, payload)   # the offline row builder (recorded float16 v2 rows + v3 context)
        row_score = np.full(len(x), np.nan)
        for d in np.unique(payload['decision']):
            # one decision's plan rows per batch, as the seat scores them (the root row, plan -1, is not a plan row)
            idx = np.flatnonzero((payload['decision'] == d) & (payload['plan'] >= 0))
            if len(idx):
                feats = sh.Trunk.features(ns, x, indices=idx)
                with torch.no_grad():
                    row_score[idx] = head.head(torch.from_numpy(feats.astype(np.float32))).squeeze(-1).double().numpy()
    finally:
        hook.remove()
    recs = [json.loads(line) for line in payload['lines']]
    checked = 0
    for rec in recs:
        if rec['kind'] != 'plan' or rec['prior_source'] != 'search' or not rec['contested']:
            continue
        sel = payload['decision'] == rec['decision']
        plan_of, w, s = payload['plan'][sel], payload['weight'][sel].astype(np.float64), row_score[sel]
        groups = {}
        for i, p in enumerate(rec['plans']):
            if not p['rows']:
                continue
            m = plan_of == i
            groups.setdefault(p['first_move'], []).append(float((w[m] * s[m]).sum() / w[m].sum()))
        if any(not p['rows'] for p in rec['plans']):
            continue   # an immediate win: its move is pinned to the top, nothing to compare
        lse = {fm: max(v) + math.log(sum(math.exp(u - max(v)) for u in v)) for fm, v in groups.items()}
        peak = max(lse.values())
        norm = peak + math.log(sum(math.exp(v - peak) for v in lse.values()))
        for p in rec['plans']:
            assert float(p['log_prior']) == pytest.approx(lse[p['first_move']] - norm, rel=0, abs=1e-6)   # float32 noise; one float16 feature flip is ~1e-3
        checked += 1
    assert checked >= 20
    timings.sort()
    print(json.dumps({'priors': len(timings), 'checked': checked,
                      'p50_ms': 1e3 * timings[len(timings) // 2], 'p95_ms': 1e3 * timings[int(.95 * len(timings))],
                      'max_ms': 1e3 * timings[-1]}))
    assert 1e3 * timings[int(.95 * len(timings))] < 250


def test_u158_in_the_head_slot_replays_the_fast_seat(monkeypatch):
    """Isolation: with the u158 prior put back into the head's slot (same call site, same root tokens), the head seat
    plays the fast seat's exact action traces, so the capture hooks change nothing but the prior."""
    if not _native_ready():
        pytest.skip('requires CATAN_ENGINE=cython and the local pinned c01h checkpoints + value-t16v3')
    from scripts import vpto_perf_v3 as fast

    def u158(self, scored):
        self._head_scores_called = True
        return self.scores(self.context, self.context.actions, True)

    monkeypatch.setattr(hp.HeadPriorMixin, '_head_scores', u158)
    stem = 'checkpoints/value-t16v3'
    assert hp.traces(stem, 7, 2, 'float64') == fast.traces(stem, 7, 2, 'float64')
