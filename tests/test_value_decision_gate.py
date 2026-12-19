"""F1 (scripts/value_decision_gate.py): the planner's plan arithmetic, picks, the record check, streaming reads and a
report that does not depend on how decisions are split across workers."""
import io
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
np = pytest.importorskip('numpy')
import value_decision_gate as f1  # noqa: E402

sig = lambda z: 1 / (1 + math.exp(-z))  # noqa: E731
lo = lambda p: math.log(p / (1 - p))  # noqa: E731


def _record(game=7, decision=0, turn=3, raws=(0.1, 0.4, -0.2), penalties=(0.0, 0.15, 0.05), road=(0.0, 0.08, 0.0),
            fms=(0, 1, 2), types=('end_turn', 'build_road', 'buy_development'), won=(0, 0, 0.25), source='search'):
    plans = []
    for r, pen, rb, fm, t, w in zip(raws, penalties, road, fms, types, won):
        plan = [] if t == 'end_turn' else [{'type': t}]
        plans.append({'plan': plan, 'first_move': fm, 'raw': r, 'road_bias': rb, 'penalty': pen, 'won_weight': w,
                      'final': r + rb - pen, 'rows': 1})
    served = [p['raw'] + p['road_bias'] - (p['penalty'] if source == 'search' else 0) for p in plans]
    return {'game': game, 'decision': decision, 'turn': turn, 'seat': 0, 'phase': 'actions', 'kind': 'plan',
            'contested': True, 'plans': plans, 'first_moves': list(fms), 'chosen': f1.argmax_first(served),
            'prior_source': source}


def test_plan_values_follow_the_planner_arithmetic():
    rec = _record()
    # plan 2 is a purchase: two non-winning variants (weights .5, .25) plus .25 winning at once
    row_plan, row_w = np.asarray([0, 1, 2, 2]), np.asarray([1., 1., .5, .25])
    logits = np.asarray([0.1, 0.4, -1.0, 0.5])
    specs = f1.plan_specs(rec, row_plan, row_w)
    raw, final = f1.served_scores(rec, specs, logits)
    assert raw[0] == 0.1 and raw[1] == 0.4                   # one row of weight 1: the logit itself
    assert raw[2] == pytest.approx(lo(.25 + .5 * sig(-1.0) + .25 * sig(.5)))
    assert final[1] == pytest.approx(0.4 + 0.08 - 0.15)
    rec2 = _record(source='recorder')                        # the prior was not applied by the picker
    _, fin2 = f1.served_scores(rec2, specs, logits)
    assert fin2[1] == pytest.approx(0.4 + 0.08)


def test_steals_score_as_a_mixture_and_wins_are_inf():
    rec = _record(types=('end_turn', 'steal', 'build_road'), won=(0, 0, 0))
    rec['plans'][1]['plan'] = [{'type': 'move_robber'}, {'type': 'steal'}]
    rec['plans'][2]['raw'] = 'inf'
    specs = f1.plan_specs(rec, np.asarray([0, 1]), np.asarray([1., 1.]))
    assert specs[1][1] is True and specs[2] == (None, False)
    raw, final = f1.served_scores(rec, specs, np.asarray([0.3, 0.7]))
    assert raw[1] == pytest.approx(lo(sig(0.7))) and math.isinf(raw[2]) and math.isinf(final[2])


def test_argmax_takes_the_first_maximum_and_margins_group_by_first_move():
    assert f1.argmax_first([1.0, 2.0, 2.0]) == 1 and f1.argmax_first([-math.inf]) is None
    assert f1.group_margin(np.asarray([1.0, 0.9, 0.5]), [0, 0, 1]) == pytest.approx(0.5)
    assert math.isnan(f1.group_margin(np.asarray([1.0, 0.9]), [0, 0]))


def test_identical_nets_never_flip_and_the_record_check_holds():
    rec = _record()
    row_plan, row_w = np.asarray([0, 1, 2]), np.asarray([1., 1., 1.])
    logits = np.asarray([0.1, 0.4, -0.2])
    row = f1.decision_row(rec, row_plan, row_w, logits, logits, 1)
    t = dict(zip(f1.FIELDS, row))
    assert t['pick_a'] == t['pick_b'] and t['fm_a'] == t['fm_b'] and t['rec_ok'] == 1
    bad = _record()
    bad['chosen'] = 2
    assert dict(zip(f1.FIELDS, f1.decision_row(bad, row_plan, row_w, logits, logits, 1)))['rec_ok'] == 0


def _table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        raws = tuple(rng.normal(0, .5, 3))
        rec = _record(game=100 + i // 6, decision=i % 6, turn=int(rng.integers(0, 80)), raws=raws, won=(0, 0, 0))
        la = np.asarray(raws)
        lb = la + rng.normal(0, .3, 3)
        rows.append(f1.decision_row(rec, np.asarray([0, 1, 2]), np.ones(3), la, lb, i % 2))
    return np.asarray(rows, np.float64)


def test_summary_is_byte_identical_however_the_decisions_were_split():
    table = _table()
    one = json.dumps(f1.summarize(table, ['self', 'gs3'], draws=200, seed=31), sort_keys=True)
    parts = [table[:7], table[7:31], table[31:]]
    again = json.dumps(f1.summarize(np.concatenate(parts), ['self', 'gs3'], draws=200, seed=31), sort_keys=True)
    assert one == again
    s = json.loads(one)
    assert 0 < s['flip_rate']['mean'] < 1 and s['decisions'] == 60
    assert s['record_check']['share'] == 1.0
    same = table.copy()
    same[:, f1.FIELDS.index('fm_b')] = same[:, f1.FIELDS.index('fm_a')]
    same[:, f1.FIELDS.index('pick_b')] = same[:, f1.FIELDS.index('pick_a')]
    assert f1.summarize(same, ['self', 'gs3'], draws=50)['flip_rate']['mean'] == 0.0


def test_stream_x_reads_only_the_kept_rows(monkeypatch):
    monkeypatch.setattr(f1, 'STREAM_ROWS', 7)
    x = np.random.default_rng(1).integers(0, 5, (50, 1324)).astype(np.float16)
    buf = io.BytesIO()
    np.savez_compressed(buf, x=x, game=np.arange(50))
    keep = np.asarray([0, 3, 6, 7, 13, 14, 15, 49])
    assert np.array_equal(f1.stream_x(buf.getvalue(), keep), x[keep])
    with pytest.raises(ValueError, match='float16'):
        f1.stream_x(buf.getvalue(), keep, width_check=10)


class _Root:
    """A stand-in search root: {path: {stem: (lo, hi)}}."""
    BLOCKS = {}

    def __init__(self, path):
        self.blocks = self.BLOCKS[str(path)]

    def shards(self, split):
        return [(0, s) for s in sorted(self.blocks)]

    def seeds(self, key, split):
        return self.blocks[key[1]]


@pytest.fixture
def roots(tmp_path, monkeypatch):
    import search_head
    a, b, c = (tmp_path / n for n in ('mini', 'ultra', 'clash'))
    for d in (a, b, c):
        d.mkdir()
    _Root.BLOCKS = {str(a.resolve()): {'test-0000': (100, 109), 'test-0001': (110, 119)},
                    str(b.resolve()): {'test-0000': (200, 209)},
                    str(c.resolve()): {'test-0000': (105, 114)}}
    monkeypatch.setattr(search_head, 'SearchRoot', _Root)
    return a, b, c


def _tasks(roots, shards=None):
    return f1.tasks_of([str(r) for r in roots], 'test', shards, None, 5, 'A', 'B', 'float32', 'rev')


def test_equal_stems_in_distinct_disjoint_roots_are_valid(roots):
    a, b, _ = roots
    tasks, names = _tasks((a, b), {'test-0000'})
    assert names == ['mini/test-0000', 'ultra/test-0000']
    assert [(t[3], t[4]) for t in tasks] == [(100, 105), (105, 110), (200, 205), (205, 210)]
    assert all(t[-1] == 'rev' for t in tasks)


def test_a_repeated_root_refuses(roots):
    a, _, _ = roots
    with pytest.raises(ValueError, match='duplicate root'):
        _tasks((a, a), {'test-0000'})
    with pytest.raises(ValueError, match='duplicate root'):
        _tasks((a, a.parent / '.' / a.name))


def test_a_missing_explicit_stem_refuses(roots):
    a, b, _ = roots
    with pytest.raises(ValueError, match=r"test-9999"):
        _tasks((a, b), {'test-0000', 'test-9999'})


def test_overlapping_game_ranges_refuse(roots):
    a, _, c = roots
    with pytest.raises(ValueError, match='overlapping'):
        _tasks((a, c))


def test_revision_drift_fails_closed(monkeypatch):
    monkeypatch.setattr(f1, 'revision', lambda: 'b' * 40)
    f1.check_revision('b' * 40)
    with pytest.raises(ValueError, match='drifted'):
        f1.check_revision('a' * 40)
    with pytest.raises(ValueError, match='drifted'):   # a worker task re-checks before any work
        f1.run_task(('root', (0, 'test-0000'), 'test', 0, 1, 'A', 'B', 'float32', 'a' * 40))


def test_prior_sources_are_counted():
    s = f1.summarize(_table(), ['self', 'gs3'], draws=0)
    assert s['prior_source_counts'] == {'search': 60, 'recorder': 0, 'None': 0}
