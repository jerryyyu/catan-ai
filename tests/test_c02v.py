"""Cycle-2 value retrain c02v (experiments/valtargets/c02v.json) and its confirmation screen (experiments/c02v-gs-confirm.json).

* c02v: c01vm warm-started (trunk, win head and, via ``aux_init``, the auxiliary heads), c01vm's roots unchanged plus the two
  pinned R20 host roots of value-data-r20-500k (#632, byte-identical copy), selection on the R20 roots, c01vm's recipe;
* value_stream's descriptive receipts: row shares after the masks per lineup / seat type and validation strata per lineup
  for the init net and the trained net (Codex audit asks a, b); F1's ordinary / override decision strata (ask c);
* the screen: one arm, Release 21's seat on value-c02v vs on c01vm (amended from Release 20's before any game), LCB > 0 at one-sided alpha .05, fresh seeds
  27,000,000+, power 0.8 at +0.7 pp, sigma .248; pending its pin-fill until the export exists."""
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
np = pytest.importorskip('numpy')

EXP = ROOT / 'experiments'
C02V, C01VM = 'checkpoints/value-c02v', 'checkpoints/value-c01vm'
R20 = ('r20_500k_ultra', 'r20_500k_mini')
AUX = {'margin': {'weight': 0.5, 'scale': 5.0}, 'rank': {'weight': 0.25}}


def _load(name):
    return json.loads((EXP / name).read_text())


# ------------------------------------------------------------------------------------------------ training declaration
def test_c02v_is_c01vm_warm_plus_the_two_pinned_r20_roots():
    cfg, base = _load('valtargets/c02v.json'), _load('valtargets/c01vm.json')
    for k in ('common', 'storage', 'streaming', 'encoder'):
        assert cfg[k] == base[k], k
    assert '--buffer-rows 4000000 --read-workers 8 --view-workers 12' in cfg['launch']['command']
    assert '--require-all-rows' in cfg['launch']['command'] and 'rc 143' in cfg['streaming_note']
    assert cfg['init'] == {'arm': 'c01vm', 'declaration': 'valtargets/c01vm.json', 'pt': 'vt-c01vm/c01vm.pt',
                           'pt_sha256': '4773d3c9387e452ba0d3c2a55deebcd07253343820cc676140a36d1ed005d3ab'}
    assert {k: v for k, v in cfg['roots'].items() if k not in R20} == base['roots']
    assert list(cfg['roots'])[-2:] == list(R20) and cfg['new_root'] is None and cfg['selection'] == list(R20)
    decl = _load('value-data-r20-500k.json')
    for name, host, done in (('r20_500k_ultra', 'ultra', 'a16cbde8'), ('r20_500k_mini', 'mini', '468cee17')):
        r = cfg['roots'][name]
        assert (r['declaration'], r['host'], r['shards']) == ('value-data-r20-500k.json', host, f'value-data-r20-500k-{host}')
        assert r['pin']['done_sha256'].startswith(done) and len(r['pin']['done_sha256']) == 64
        assert 'validation_games' not in r   # the common 5,000, as c01vm's new roots
        assert cfg['seeds'][name] == decl['hosts'][host]['split']
    (arm, spec), = cfg['arms'].items()
    ref = base['arms']['c01vm']
    assert arm == 'c02v' and spec['aux'] == ref['aux'] == AUX and spec['aux_init'] == 'init'
    assert {k: spec[k] for k in ('encoder', 'init_from', 'data')} == {k: ref[k] for k in ('encoder', 'init_from', 'data')}
    g, bg = cfg['gate'], base['gate']
    assert g['candidate'] == 'c02v' and set(g['tests']) == set(bg['tests'])
    for name, t in g['tests'].items():
        want = dict(bg['tests'][name], roots=list(R20) if name != 'fixed' else bg['tests'][name]['roots'])
        assert {k: v for k, v in t.items() if k != 'note'} == {k: v for k, v in want.items() if k != 'note'}
    assert cfg['decision_gate']['compare'] == ['c01vm -> c02v']


def test_the_r20_declaration_is_byte_identical_to_632s_pass_head():
    # #632 (Codex PASS @1b6cc45) is not merged by this PR; its declaration is carried unchanged
    raw = (EXP / 'value-data-r20-500k.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'e7e52cef7d32b4b99d7be881ef9b15d508c55b885b203fd2260fdb6adea5a6be'
    assert list(json.loads(raw)['lineups']) == ['self', 'gs3', 'mix_2v2']


def test_c02v_resolves_through_the_stream_trainer():
    import value_stream as vs
    cfg = _load('valtargets/c02v.json')
    common, spec, names, view = vs.stream_spec(cfg, 'c02v')
    assert names == list(cfg['roots']) and spec['aux_init'] == 'init' and spec['init_from'] == 'init'
    assert vs.lineup_names(view, 'r20_500k_ultra') == ['self', 'gs3', 'mix_2v2']
    assert vs.lineup_names(view, 't13_v3') == []
    import value_stream_gate as gate
    assert gate.candidate_arm(cfg) == 'c02v' and gate.gated_roots(cfg, cfg['gate']['tests'])[:2] == list(R20)


# ------------------------------------------------------------------------------------------------ aux_init
@pytest.mark.parametrize('bad', [{'aux_init': 'init'},                         # no aux
                                 {'aux': AUX, 'aux_init': 'fresh'},
                                 {'aux': AUX, 'aux_init': 'init'}])             # no init_from: init
def test_aux_init_refuses_outside_a_warm_aux_arm(bad):
    import value_stream as vs
    with pytest.raises(ValueError, match='aux_init'):
        vs.check_options(bad, ['a'])


def test_init_aux_heads_loads_the_same_heads_or_refuses():
    torch = pytest.importorskip('torch')
    import value_stream as vs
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
    import row_stream as rs
    import value_arms as va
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
    import value_stream as vs
    y = np.asarray([1., 0., 0., 1., 1.])
    lab = np.asarray(['a', 'a', 'b', 'b', 'b'], object)
    s = vs.strata(lab, y, np.asarray([1, 1, 2, 3, 3]), {'net': np.asarray([.9, .2, .3, .6, .4])})
    assert s['a']['rows'] == 2 and s['a']['games'] == 1 and s['a']['net']['auc'] == 1.0
    assert s['b']['realised'] == pytest.approx(2 / 3) and s['b']['net']['auc'] == 1.0
    one = vs.strata(np.asarray(['c'], object), np.asarray([1.]), np.asarray([1]), {'net': np.asarray([.5])})
    assert one['c']['net']['auc'] is None
    assert list(vs.bot_labels(np.asarray([0, 1, 2, -1]))) == ['ours', 'gs', 'catanrl', 'none']
    import onpolicy_rows
    assert vs.BOT_LABELS == onpolicy_rows.LABELS


# ------------------------------------------------------------------------------------------------ F1 override strata
def test_f1_override_strata():
    import value_decision_gate as f1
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
SEAT21 = 'plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:'   # Release 21 (openhex_daemon.LADDER_CLOSER_ARM)
GSA = 'plugin:tools.openhex.goodsettler_accel:make:uniform'


def test_screen_one_arm_against_release_21_wired_as_636():
    from scripts import openhex_arena as cli
    from scripts import value_swap_seat as seat
    from scripts import openhex_daemon
    cfg, base, combo = _load('c02v-gs-confirm.json'), _load('c01vm-gs-confirm.json'), _load('combo-r20-gs.json')
    assert SEAT21 + C01VM == next(m['candidate'] for m in combo['matchups'] if m['name'] == 'gs-r20-closer-dc')
    assert (openhex_daemon.LADDER_VALUE_SWAP['r21'], openhex_daemon.LADDER_CLOSER_ARM['r21']) == (C01VM, 'C')
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == {
        'gs-c02v': (SEAT21 + C02V, [GSA] * 3), 'gs-c01vm': (SEAT21 + C01VM, [GSA] * 3)}
    assert cfg['candidate'] == SEAT21 + C02V and cfg['control'].startswith(SEAT21 + C01VM + ' (Release 21')
    assert cli.GOODSETTLER_ACCEL_SEAT + ':uniform' == GSA and SEAT21.startswith(cli.CLOSER_V3_MODULE)
    for key in ('kind', 'role', 'role_note', 'source', 'max_actions', 'ladder_config', 'tiles_dtype', 'tiles_accel',
                'goodsettler_accel_runtime', 'bridge', 'transfer_check', 'analysis', 'cost'):
        assert cfg[key] == base[key], key
    _, npz, meta, _ = seat.PINS_V3[C01VM]
    assert cfg['artifacts']['value_c01vm'] == {'stem': C01VM, 'npz_sha256': npz, 'meta_sha256': meta}
    assert {k: cfg['artifacts'][k] for k in ('value', 'r13')} == {k: base['artifacts'][k] for k in ('value', 'r13')}
    assert 'near_tie' not in cfg['tiles_qualification']
    assert cli._closer_arm(SEAT21 + C02V) == cli._closer_arm(SEAT21 + C01VM) == 'C'
    if cfg['status'] == 'ready':   # after the pin-fill commit
        pin_arm, npz, meta, _ = seat.PINS_V3[C02V]
        assert pin_arm == 'c02v' and cfg['artifacts']['value_c02v'] == {'stem': C02V, 'npz_sha256': npz, 'meta_sha256': meta}
        base_cls = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
        assert cli._swap_seat(SEAT21 + C02V) == (C02V, base_cls) and cli._swap_seat(SEAT21 + C01VM) == (C01VM, base_cls)
        assert 'PENDING' not in json.dumps(cfg)
    else:
        assert cfg['status'] == 'pending-pins' and C02V not in seat.PINS_V3
        assert cfg['artifacts']['value_c02v']['npz_sha256'] == 'PENDING-PIN-FILL'


def test_screen_gate_and_queue():
    cfg = _load('c02v-gs-confirm.json')
    (amendment,) = cfg['amendments']   # Release 20 -> Release 21 seats, before any game and any offline result
    assert 'before any game' in amendment['when'] and 'make_r20_closer_dc_seat' in amendment['change']
    assert cfg['reported'] == [] and cfg['multiplicity'] == 1
    (g,) = cfg['gates']
    assert (g['field'], g['candidate'], g['control']) == ('F-gs-c02v', 'gs-c02v', 'gs-c01vm')
    assert (g['min_point'], g['min_lcb'], g['max_p95_ms'], g['max_rejected']) == (0.0, 0.0, 2000, 0)
    assert g['alternative'] == cfg['power']['alternative_effect'] == 0.007
    assert g['planning_sigma'] == cfg['power']['planning_sigma'] == 0.248 and cfg['power']['power'] == 0.8
    adm = cfg['admission']
    assert all('c02v-gs-confirm.json' in adm[k] for k in ('admit_only', 'launch', 'verdict'))
    assert 'runs/c02v-gs-confirm-v1' in adm['launch'] and 'runs/c02v-gs-confirm-v1' in adm['verdict']
    assert 'qwait-c02vC' in adm['launch'] and 'qwait-c02vC-gate' in adm['launch']
    assert 'QUEUE DONE vt-c02v' in adm['launch'] and 'QUEUE STOPPED vt-c02v' in adm['launch']
    assert 'vpure' not in adm['launch']
    assert 'c01vm' not in cfg['power']['gates'] and 'F-gs-c02v' in cfg['power']['gates']


def test_screen_seeds_fresh_and_powered():
    from scripts import check_seed_blocks
    from tools.openhex.arena import check_power
    cfg = _load('c02v-gs-confirm.json')
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (27000000, 7872) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=('c02v-gs-confirm.json',))
    assert hits == []
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first']
    ready = dict(cfg, status='ready')
    power = check_power(ready)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] == 0.8013
    assert power['gates']['F-gs-c02v']['pass_probability'] == cfg['power']['gates']['F-gs-c02v'][f'pass_probability_at_{n}']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(ready, seeds=[first, 7808]))
    assert math.isclose(2 * 4 * n, 62976)
