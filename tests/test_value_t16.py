"""T16 declarations: t15c's recipe on every catanrl train game, compact storage, gate and swap screen."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_t16_is_t15c_plus_the_rest_of_catanrl():
    import scripts.value_arms as va
    t15c, t16 = _load('value-t15c.json'), _load('value-t16.json')
    common, spec = va.arm_spec(t16, 't16')
    c_common, c_spec = va.arm_spec(t15c, 't15c')
    assert common == c_common and t16['common'] == t15c['common'] and 'init_from' not in spec
    assert spec['data'] == c_spec['data'] + ['catanrl_all'] and t16['selection'] == t15c['selection']
    assert {k: t16['roots'][k] for k in t15c['roots']} == t15c['roots']        # the 200k shards reused as they are
    assert t16['roots']['catanrl_all']['validation_games'] == 0 and 'catanrl_all' not in t16['selection']
    assert t16['reference'] == t15c['reference'] and va.storage_of(t16) == 'compact-u8f16'
    assert va.storage_of(t15c) == 'float16'
    gate, g = t16['gate'], t15c['gate']
    assert gate['tests'] == g['tests'] and gate['all_arms'] == g['all_arms']
    assert gate['control']['arm'] == 't15c' and gate['control']['declaration'] == 'value-t15c.json'
    assert gate['control']['tests'] == g['control']['tests'] and gate['reported_tests'] == ['catanrl']
    assert gate['capacity_arms'] == {**g['capacity_arms'], 'arms': ['t16']}
    assert t16['status'] == 'predeclared' and 'arms' not in t16.get('goodsettler_slot', {})


def test_t16_reads_every_corpus_train_game_once():
    t16, base, rest = _load('value-t16.json'), _load('value-data-catanrl-tiles.json'), _load('value-data-catanrl-tiles-all.json')
    assert t16['roots']['catanrl_all']['declaration'] == 'value-data-catanrl-tiles-all.json'
    corpus = base['roots'][0]['corpus_split']['train']
    first, count = rest['roots'][0]['corpus_train']
    assert (0, base['split']['train'][1]) == (corpus[0], first) and first + count == corpus[1] == 380_000


def test_swap_screen_is_r15_with_t16_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load('value-swap-t16-r15-dev.json')
    assert cfg['status'] == 'ready'
    from scripts import value_swap_seat as seat
    pin = cfg['artifacts']['value_t16']
    assert pin['stem'] == 'checkpoints/value-t16' and seat.PINS[pin['stem']][1:3] == (pin['npz_sha256'], pin['meta_sha256'])
    cand = 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t16'
    ctl = 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t15c'
    m = {x['name']: x for x in cfg['matchups']}
    assert m['crl-arm']['candidate'] == m['prod-arm']['candidate'] == cand
    assert m['crl-ctl']['candidate'] == m['prod-ctl']['candidate'] == ctl
    assert m['prod-arm']['opponents'] == m['prod-ctl']['opponents'] == [ctl] * 3
    assert m['crl-arm']['opponents'] == m['crl-ctl']['opponents']
    assert cfg['artifacts']['value_t15c'] == _load('r15-heldout.json')['artifacts']['value']
    gate, = cfg['gates']
    assert (gate['field'], gate['min_point'], gate['min_lcb']) == ('F-crl', 0.015, 0.0)
    assert [r['field'] for r in cfg['reported']] == ['F-prod']
    power = check_power(cfg)
    assert power['joint'] >= cfg['power']['power'] and power['joint'] == cfg['power']['pass_probability_at_alternative']
    lo, n = cfg['seeds']
    q = cfg['tiles_qualification']
    assert q['seed'] == lo + 4 * n and cfg['tiles_dtype'] == 'float32'


def test_t16_blocks_are_free_in_this_tree():
    from scripts.check_seed_blocks import overlaps
    lo, n = _load('value-swap-t16-r15-dev.json')['seeds']
    assert not overlaps(lo, lo + 4 * n + 8 - 1, tree=str(ROOT), own=('value-swap-t16-r15-dev.json',))[1]
    a, k = _load('value-data-catanrl-tiles-all.json')['split']['train']
    assert not overlaps(a, a + k - 1, tree=str(ROOT), own=('value-data-catanrl-tiles-all.json',))[1]
