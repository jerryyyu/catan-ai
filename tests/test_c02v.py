"""Cycle-2 value retrain c02v (experiments/valtargets/c02v.json) and its confirmation screen (experiments/c02v-gs-confirm.json).

* c02v: c01vm warm-started (trunk, win head and, via ``aux_init``, the auxiliary heads), c01vm's roots unchanged plus the two
  pinned R20 host roots of value-data-r20-500k (#632, byte-identical copy), selection on the R20 roots, c01vm's recipe;
* value_stream's descriptive receipts: row shares after the masks per lineup / seat type and validation strata per lineup
  for the init net and the trained net (Codex audit asks a, b); F1's ordinary / override decision strata (ask c);
* the screen: one arm, Release 21's seat on value-c02v vs on c01vm (amended from Release 20's before any game), LCB > 0 at one-sided alpha .05, fresh seeds
  27,000,000+, power 0.8 at +0.7 pp, sigma .248; pending its pin-fill until the export exists."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')

EXP = ROOT / 'experiments'
C02V, C01VM = 'checkpoints/value-c02v', 'checkpoints/value-c01vm'
R20 = ('r20_500k_ultra', 'r20_500k_mini')
AUX = {'margin': {'weight': 0.5, 'scale': 5.0}, 'rank': {'weight': 0.25}}


def _load(name):
    return json.loads((EXP / name).read_text())


# ------------------------------------------------------------------------------------------------ training declaration


def test_c02v_resolves_through_the_stream_trainer():
    from scripts import value_stream as vs
    cfg = _load('valtargets/c02v.json')
    common, spec, names, view = vs.stream_spec(cfg, 'c02v')
    assert names == list(cfg['roots']) and spec['aux_init'] == 'init' and spec['init_from'] == 'init'
    assert vs.lineup_names(view, 'r20_500k_ultra') == ['self', 'gs3', 'mix_2v2']
    assert vs.lineup_names(view, 't13_v3') == []
    from scripts import value_stream_gate as gate
    assert gate.candidate_arm(cfg) == 'c02v' and gate.gated_roots(cfg, cfg['gate']['tests'])[:2] == list(R20)


# ------------------------------------------------------------------------------------------------ aux_init
@pytest.mark.parametrize('bad', [{'aux_init': 'init'},                         # no aux
                                 {'aux': AUX, 'aux_init': 'fresh'},
                                 {'aux': AUX, 'aux_init': 'init'}])             # no init_from: init
def test_aux_init_refuses_outside_a_warm_aux_arm(bad):
    from scripts import value_stream as vs
    with pytest.raises(ValueError, match='aux_init'):
        vs.check_options(bad, ['a'])


def test_init_aux_heads_loads_the_same_heads_or_refuses():
    torch = pytest.importorskip('torch')
    from scripts import value_stream as vs
    src, dst = vs.make_aux(torch, 8, AUX), vs.make_aux(torch, 8, AUX)
    ref = {'aux': AUX, 'aux_state': src.state_dict()}
    vs.init_aux_heads(dst, ref, AUX)
    assert all(torch.equal(src.state_dict()[k], dst.state_dict()[k]) for k in src.state_dict())
    for bad in (None, {'aux': AUX}, {'aux': {'margin': AUX['margin']}, 'aux_state': src.state_dict()}):
        with pytest.raises(ValueError, match='aux_init'):
            vs.init_aux_heads(vs.make_aux(torch, 8, AUX), bad, AUX)


def _warm_pair(tmp, lr, **arm):
    """A synthetic aux run (the init) and a warm arm on it; returns (init pt, warm pt, warm result)."""
    from test_value_stream import _synth_cfg
    from scripts import row_stream as rs
    from scripts import value_arms as va
    cfg, path = _synth_cfg(tmp)
    cfg['common']['epochs'] = 1
    cfg['arms']['s']['aux'] = AUX
    path.write_text(json.dumps(cfg))
    va.main(['--config', str(path), '--arm', 's', '--runs', '/', '--out', str(tmp / 'init'), '--device', 'cpu', '--stream',
             '--read-workers', '1'])
    init_pt = tmp / 'init' / 's.pt'
    warm = json.loads(json.dumps(cfg))
    warm['init'] = {'arm': 's', 'declaration': str(path), 'pt': str(init_pt), 'pt_sha256': rs.sha256_file(init_pt)}
    warm['common']['learning_rate'] = lr
    warm['arms'] = {'w': {'data': cfg['arms']['s']['data'], 'init_from': 'init', 'aux': AUX, **arm}}
    wpath = tmp / 'warm.json'
    wpath.write_text(json.dumps(warm))
    out = va.main(['--config', str(wpath), '--arm', 'w', '--runs', '/', '--out', str(tmp / 'warm'), '--device', 'cpu',
                   '--stream', '--read-workers', '1'])
    return init_pt, tmp / 'warm' / 'w.pt', out


def test_aux_init_starts_the_heads_from_the_init_checkpoint(tmp_path):
    torch = pytest.importorskip('torch')
    # learning rate 0: nothing moves, so the saved heads are the heads the run started from
    init_pt, warm_pt, out = _warm_pair(tmp_path / 'a', 0.0, aux_init='init')
    a, b = (torch.load(p, weights_only=False) for p in (init_pt, warm_pt))
    assert b['aux_init'] == 'init' and out['aux_init'] == 'init'
    assert all(torch.equal(a['aux_state'][k], b['aux_state'][k]) for k in a['aux_state'])
    assert all(torch.equal(a['state'][k], b['state'][k]) for k in a['state'])
    init_pt, warm_pt, _ = _warm_pair(tmp_path / 'f', 0.0)   # without aux_init the heads start fresh
    a, b = (torch.load(p, weights_only=False) for p in (init_pt, warm_pt))
    assert 'aux_init' not in b and any(not torch.equal(a['aux_state'][k], b['aux_state'][k]) for k in a['aux_state'])


def test_receipt_reports_row_shares_and_validation_strata(tmp_path):
    pytest.importorskip('torch')
    _, _, out = _warm_pair(tmp_path, 3e-4, aux_init='init')
    st = out['stream']
    for root, counts in st['rows'].items():
        mine = {k: v for k, v in st['row_shares']['by_root'][root].items() if '/' not in k}
        assert sum(v['fit'] for v in mine.values()) == counts['rows_fit']
        assert sum(v['validation'] for v in mine.values()) == counts['rows_validation']
        assert set(mine) == {'self', 'gs3', 'mixed'}   # stream_synth.LINEUPS
        assert sum(v['fit'] for k, v in st['row_shares']['by_root'][root].items() if '/' in k) == counts['rows_fit']
    pooled = {k: v for k, v in st['row_shares']['pooled'].items() if '/' not in k}
    assert sum(v['fit_share'] for v in pooled.values()) == pytest.approx(1.0)
    vs_ = st['validation_strata']
    assert vs_['init'] and len(vs_['epochs']) == 1
    by = vs_['epochs'][0]['by_lineup']
    assert sum(v['rows'] for v in by.values()) == out['selection_val_rows']
    for v in by.values():
        assert set(v) == {'rows', 'games', 'realised', 'net', 'init'}
        assert set(v['net']) == {'mean_pred', 'log_loss', 'brier', 'auc'}
    assert all('/' in k for k in vs_['epochs'][0]['by_lineup_seat'])
    ep = vs_['epochs'][0]
    assert sum(v['rows'] for v in ep['by_root'].values()) == out['selection_val_rows']
    assert sum(v['rows'] for v in ep['by_root_lineup'].values()) == out['selection_val_rows']
    assert set(ep['by_root']) <= set(out['train'])


def test_strata_and_shares_helpers():
    from scripts import value_stream as vs
    y = np.asarray([1., 0., 0., 1., 1.])
    lab = np.asarray(['a', 'a', 'b', 'b', 'b'], object)
    s = vs.strata(lab, y, np.asarray([1, 1, 2, 3, 3]), {'net': np.asarray([.9, .2, .3, .6, .4])})
    assert s['a']['rows'] == 2 and s['a']['games'] == 1 and s['a']['net']['auc'] == 1.0
    assert s['b']['realised'] == pytest.approx(2 / 3) and s['b']['net']['auc'] == 1.0
    one = vs.strata(np.asarray(['c'], object), np.asarray([1.]), np.asarray([1]), {'net': np.asarray([.5])})
    assert one['c']['net']['auc'] is None
    assert list(vs.bot_labels(np.asarray([0, 1, 2, -1]))) == ['ours', 'gs', 'catanrl', 'none']
    from scripts import onpolicy_rows
    assert vs.BOT_LABELS == onpolicy_rows.LABELS


# ------------------------------------------------------------------------------------------------ F1 override strata
def test_f1_override_strata():
    from scripts import value_decision_gate as f1
    from test_value_decision_gate import _record, _table
    rec = _record()
    assert f1.override_code(rec) == 2                          # no prior recorded
    for p, lp in zip(rec['plans'], (-0.1, -2.0, -3.0)):
        p['log_prior'] = lp
    assert f1.override_code(rec) == int(rec['first_moves'][rec['chosen']] != 0)
    rec['chosen'] = 0
    assert f1.override_code(rec) == 0
    rec['chosen'] = 2
    assert f1.override_code(rec) == 1
    rec['plans'][1]['log_prior'] = 'inf'
    assert f1.override_code(rec) == 1                          # prior top is plan 1 (first move 1), chosen 2
    t = _table()
    s = f1.summarize(t, ['self', 'gs3'], draws=50)
    assert s['override_counts'] == {'ordinary': 0, 'override': 0, 'unknown': 60}
    t[:30, f1.FIELDS.index('override')] = 1
    s = f1.summarize(t, ['self', 'gs3'], draws=50)
    assert s['override_counts'] == {'ordinary': 0, 'override': 30, 'unknown': 30}
    assert set(s['flip_rate_by_override']) == {'override', 'unknown'}
    assert set(s['served_agreement_by_override']['override']) == {'a', 'b', 'b_minus_a'}


# ------------------------------------------------------------------------------------------------ the screen
