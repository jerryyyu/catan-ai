"""The polish test: the trainer's opt-in options, the declaration, the choosing rule and the prepared screen."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts', ROOT / 'tests'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
np = pytest.importorskip('numpy')

VAL = ROOT / 'experiments' / 'valtargets'
AUX = {'margin': {'weight': 0.5, 'scale': 5.0}, 'rank': {'weight': 0.25}}


def _load(name):
    return json.loads((VAL / name).read_text())


# ------------------------------------------------------------------------------------------------ declarations
def test_the_polish_starts_from_c02v_and_holds_out_the_same_games():
    import value_stream as vs
    base, p = _load('c02v.json'), _load('c02p.json')
    assert p['init']['pt_sha256'] == 'f03760be3999f766f66f74c556c95c38580f15423678d6204b55f39633aa4361'
    assert p['selection'] == base['selection'] and p['common']['validation_games'] == base['common']['validation_games'] == 5000
    assert set(p['roots']) == set(base['selection']) and all(p['roots'][k] == base['roots'][k] for k in p['roots'])
    (arm, spec), = p['arms'].items()
    assert arm == 'c02p' and spec['aux'] == AUX and spec['aux_init'] == 'init'
    assert spec['freeze_layers'] == 3 and spec['keep_epochs'] == [6, 7, 8]
    vs.stream_spec(p, arm)
    same = ('batch', 'augment', 'schedule', 'warmup_fraction', 'optimizer')
    assert {k: p['common'][k] for k in same} == {k: base['common'][k] for k in same}
    assert (p['common']['learning_rate'], p['common']['weight_decay'], p['common']['epochs'], p['common']['seed']) == (3e-4, 0.01, 8, 1)


def test_validation_and_test_games_were_never_fitted():
    split = _load('c02v.json')['seeds']
    for host in split.values():
        (lo, n), (t, m) = host['train'], host['test']
        assert t == lo + n and n > 5000 and m > 0   # test after train; the last 5,000 train games are masked from the fit


# ------------------------------------------------------------------------------------------------ the rule
def _parts(**nets):
    """name -> (validation all, validation gs, test all, test gs) gains; bounds 0.0002 below the test gains."""
    val, test = {}, {}
    for n, (va_, vg, ta, tg) in nets.items():
        n = n.replace('_', '-')
        val[n] = {'all': {'gain': va_}, 'gs': {'gain': vg}}
        test[n] = {'all': {'gain': ta, 'lcb99': ta - 2e-4}, 'gs': {'gain': tg, 'lcb99': tg - 2e-4}}
    return {'validation': {'nets': val}, 'test': {'nets': test}}


def test_rule_cases():
    import value_pass_check as pc
    rule = _load('polish-rule.json')
    good, out = (.002, .002, .0015, .0015), (-1e-4, .001, .1, .1)

    def run(m, **nets):
        return pc.decide(rule, _parts(**{**dict.fromkeys(('c02p_e6', 'c02p_e7', 'c02p_e8'), out), **nets}), m)
    # the latest pass with at least half the best pass's GoodSettler gain is taken, not the lowest loss
    top, mid = (.003, .003, .003, .003), (.002, .002, .002, .002)
    assert run({'c02p-e8': .06}, c02p_e6=top, c02p_e7=mid, c02p_e8=(.002, .0016, .0015, .0015))[:2] == ('c02p-e8', 'c02p-e8')
    assert run({'c02p-e7': .06}, c02p_e6=top, c02p_e7=mid, c02p_e8=(.002, .0014, .0015, .0015))[0] == 'c02p-e7'
    assert run(None, c02p_e6=top)[:2] == (None, 'c02p-e6')   # after validation only
    # no pass beats c02v: nothing is named, whatever the test games say
    chosen, taken, why = run({})
    assert chosen is None and taken is None and set(why) == set(rule['nets'])
    # a small gain needs many changed moves; many changed moves without a gain is a no; few moves is a no
    small = (.001, .001, .0007, .0007)
    assert run({'c02p-e8': .06}, c02p_e8=small)[0] is None and run({'c02p-e8': .09}, c02p_e8=small)[0] == 'c02p-e8'
    assert run({'c02p-e8': .2}, c02p_e8=(.001, .001, 1e-4, .003))[0] is None
    assert run({'c02p-e8': .03}, c02p_e8=good)[0] is None and run({'c02p-e8': .05}, c02p_e8=good)[0] == 'c02p-e8'
    with pytest.raises(ValueError, match='report'):
        run({}, c02p_e8=good)


def test_gain_is_the_paired_loss_difference_with_a_game_bound():
    import value_pass_check as pc
    rng = np.random.default_rng(0)
    y, game = (rng.random(4000) < .25).astype(float), np.repeat(np.arange(400), 10)
    a = np.full(4000, .4)
    g = pc.gain(a, np.full(4000, .25), y, game)
    assert g['gain'] == pytest.approx(g['loss_ref'] - g['loss']) and 0 < g['lcb99'] < g['gain'] and g['games'] == 400
    assert pc.gain(a, a, y, game)['lcb99'] == 0.0


# ------------------------------------------------------------------------------------------------ trainer options
def _v3_pair(tmp, epochs=3, **arm):
    """A synthetic v3 aux init and a warm-arm declaration on it: (declaration path, init pt)."""
    pytest.importorskip('torch')
    from test_value_stream import _synth_cfg
    import row_stream as rs
    import value_arms as va
    cfg, path = _synth_cfg(tmp, games=24)
    cfg['common']['epochs'] = 1
    cfg['encoder'] = 'v3'
    cfg['arms']['s'].update(aux=AUX, encoder='v3')
    path.write_text(json.dumps(cfg))
    va.main(['--config', str(path), '--arm', 's', '--runs', '/', '--out', str(tmp / 'init'), '--device', 'cpu', '--stream',
             '--read-workers', '1'])
    pt = tmp / 'init' / 's.pt'
    warm = json.loads(json.dumps(cfg))
    warm['init'] = {'arm': 's', 'declaration': str(path), 'pt': str(pt), 'pt_sha256': rs.sha256_file(pt)}
    warm['common'].update(epochs=epochs, seed=1)
    warm['arms'] = {'w': {'data': cfg['arms']['s']['data'], 'encoder': 'v3', 'init_from': 'init', 'aux': AUX, 'aux_init': 'init', **arm}}
    out = tmp / 'warm.json'
    out.write_text(json.dumps(warm))
    return out, pt


def _train(path, out, *extra):
    import value_arms as va
    return va.main(['--config', str(path), '--arm', 'w', '--runs', '/', '--out', str(out), '--device', 'cpu', '--stream',
                    '--read-workers', '1', '--stream-groups', '4', *extra])


def _same(torch, a, b):
    a, b = (torch.load(p, weights_only=False) for p in (a, b))
    return all(torch.equal(a[s][k], b[s][k]) for s in ('state', 'aux_state') for k in a[s])


def test_polish_freezes_the_front_keeps_passes_and_compares_with_the_input(tmp_path):
    torch = pytest.importorskip('torch')
    path, init = _v3_pair(tmp_path, freeze_layers=3, keep_epochs=[2, 3])
    out = _train(path, tmp_path / 'p', '--require-all-rows', '--prefetch')
    a, b = torch.load(init, weights_only=False), torch.load(tmp_path / 'p' / 'w-e3.pt', weights_only=False)
    moved = {k for k in a['state'] if not torch.equal(a['state'][k], b['state'][k])}
    assert moved and all(k.startswith(('encoder.layers.3.', 'norm.', 'head.')) for k in moved)
    assert {k.split('.')[0] for k in moved} == {'encoder', 'norm', 'head'}
    assert not (tmp_path / 'p' / 'w-e1.pt').exists() and set(out['kept']) == {'w-e2', 'w-e3'}
    assert b['value_arm'] == 'w-e3' and b['epoch'] == 2 and b['freeze_layers'] == 3 and not b['smoke']
    assert out['beats_init'] == (min(h['val_bce'] for h in out['history']) < out['init_val_bce'])
    assert all(c['exactly_once'] for c in out['stream']['coverage']) and len(out['history']) == 3
    with pytest.raises((ValueError, FileExistsError, SystemExit)):   # never overwrites
        _train(path, tmp_path / 'p')


def test_loading_ahead_changes_nothing(tmp_path):
    torch = pytest.importorskip('torch')
    path, _ = _v3_pair(tmp_path, epochs=2)
    a, b = _train(path, tmp_path / 'a'), _train(path, tmp_path / 'b', '--prefetch')
    assert _same(torch, tmp_path / 'a' / 'w.pt', tmp_path / 'b' / 'w.pt')
    assert [h['train_loss'] for h in a['history']] == [h['train_loss'] for h in b['history']]


@pytest.mark.parametrize('stop', [3, 5, 6])
def test_a_stopped_run_continues_exactly(tmp_path, monkeypatch, stop):
    """Stop while loading group ``stop`` (4 groups a pass, saved after every one), then run the same command again."""
    torch = pytest.importorskip('torch')
    import value_stream as vs
    path, _ = _v3_pair(tmp_path, epochs=2, freeze_layers=3, keep_epochs=[1, 2])
    whole = _train(path, tmp_path / 'whole', '--save-groups', '1')
    real, calls = vs.fill_group, []

    def dies(*a, **k):
        calls.append(1)
        if len(calls) == stop:
            raise RuntimeError('stopped')
        return real(*a, **k)
    monkeypatch.setattr(vs, 'fill_group', dies)
    with pytest.raises(RuntimeError, match='stopped'):
        _train(path, tmp_path / 'part', '--save-groups', '1')
    assert (tmp_path / 'part' / 'resume.pt').exists()
    monkeypatch.setattr(vs, 'fill_group', real)
    with pytest.raises(ValueError, match='another run'):
        _train(path, tmp_path / 'part', '--save-groups', '1', '--buffer-rows', '99')
    again = _train(path, tmp_path / 'part', '--save-groups', '1')
    for name in ('w.pt', 'w-e1.pt', 'w-e2.pt'):
        assert _same(torch, tmp_path / 'whole' / name, tmp_path / 'part' / name)
    drop = lambda h: [{k: v for k, v in e.items() if k != 'seconds'} for e in h]   # noqa: E731
    assert drop(whole['history']) == drop(again['history'])
    assert [c['visited_digest'] for c in whole['stream']['coverage']] == [c['visited_digest'] for c in again['stream']['coverage']]
    assert not (tmp_path / 'part' / 'resume.pt').exists()


def test_a_stop_before_the_seal_can_continue(tmp_path, monkeypatch):
    """Stopped after the final net was written but before its receipt and DONE.json."""
    torch = pytest.importorskip('torch')
    import value_arms as va
    path, _ = _v3_pair(tmp_path, epochs=2, keep_epochs=[2])
    _train(path, tmp_path / 'whole', '--save-groups', '1')
    real = va.publish

    def dies(target, write):
        if Path(target).name == 'w-train.json':
            raise RuntimeError('stopped')
        return real(target, write)
    monkeypatch.setattr(va, 'publish', dies)
    with pytest.raises(RuntimeError, match='stopped'):
        _train(path, tmp_path / 'part', '--save-groups', '1')
    assert (tmp_path / 'part' / 'w.pt').exists() and not (tmp_path / 'part' / 'DONE.json').exists()
    monkeypatch.setattr(va, 'publish', real)
    _train(path, tmp_path / 'part', '--save-groups', '1')
    assert _same(torch, tmp_path / 'whole' / 'w.pt', tmp_path / 'part' / 'w.pt')
    assert (tmp_path / 'part' / 'DONE.json').exists() and not (tmp_path / 'part' / 'resume.pt').exists()


def test_options_refuse_what_they_cannot_do():
    import value_stream as vs
    ok = {'encoder': 'v3', 'init_from': 'init'}
    vs.check_options({**ok, 'freeze_layers': 3, 'keep_epochs': [6, 7, 8]}, ['a'])
    for bad in ({**ok, 'freeze_layers': 4}, {**ok, 'freeze_layers': 0}, {'encoder': 'v3', 'freeze_layers': 1}, {'init_from': 'init', 'freeze_layers': 1}):
        with pytest.raises(ValueError, match='freeze_layers'):
            vs.check_options(bad, ['a'])
    for bad in ([], [0, 1], [2, 1], [1, 1]):
        with pytest.raises(ValueError, match='keep_epochs'):
            vs.check_options({**ok, 'keep_epochs': bad}, ['a'])


# ------------------------------------------------------------------------------------------------ the screen
def test_screen_is_release_22_against_itself_with_the_named_net():
    from scripts import check_seed_blocks, openhex_daemon
    from scripts import openhex_arena as cli
    from scripts import value_swap_seat as seat
    from tools.openhex.arena import check_power, validate_config
    exp = ROOT / 'experiments'
    cfg, ref = (json.loads((exp / n).read_text()) for n in ('c02w-gs-confirm.json', 'c02v-gs-confirm.json'))
    validate_config(cfg)
    spec, new, old = 'plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:', 'checkpoints/value-c02w', 'checkpoints/value-c02v'
    assert {m['name']: m['candidate'] for m in cfg['matchups']} == {'gs-c02w': spec + new, 'gs-c02v': spec + old}
    assert (openhex_daemon.LADDER_VALUE_SWAP['r22'], openhex_daemon.LADDER_CLOSER_ARM['r22']) == (old, 'C')
    assert all(m['opponents'] == ref['matchups'][0]['opponents'] for m in cfg['matchups']) and cli._closer_arm(spec + new) == 'C'
    (g,), (h,) = cfg['gates'], ref['gates']
    names = ('field', 'candidate', 'control', 'meaning')
    assert {k: v for k, v in g.items() if k not in names} == {k: v for k, v in h.items() if k not in names}
    assert (g['candidate'], g['control']) == ('gs-c02w', 'gs-c02v') and cfg['analysis'] == ref['analysis']
    assert cfg['artifacts']['value_c02v'] == ref['artifacts']['value_c02v']
    if cfg['status'] == 'ready':
        _, npz, meta, _ = seat.PINS_V3[new]
        assert cfg['artifacts']['value_c02w'] == {'stem': new, 'npz_sha256': npz, 'meta_sha256': meta}
    else:
        assert cfg['status'] == 'pending-pins' and new not in seat.PINS_V3
    first, n = cfg['seeds']
    q = cfg['tiles_qualification']
    assert (first, n) == (32000000, 7872) and q['seed'] == first + 4 * n
    assert check_seed_blocks.overlaps(first, q['seed'] + q['games'] - 1, tree=ROOT, own=('c02w-gs-confirm.json',))[1] == []
    assert check_power(dict(cfg, status='ready'))['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
