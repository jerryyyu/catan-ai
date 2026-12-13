from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_search_twin_join import joined_targets  # noqa: E402


def record():
    road = dict(type='build_road', edge=7)
    menu = [dict(type='end_turn'), road]
    plans = [dict(plan=[], first_move=0, raw=0., final=0., log_prior=-.1, penalty=0., road_bias=0.),
             dict(plan=[road], first_move=1, raw=.1, final=.05, log_prior=-5., penalty=.15, road_bias=.1)]
    return dict(schema='catan-s0-search-sidecar-v1', kind='searched', source='ranked_picker',
                menu_size=2, action=road, legal_actions=menu, submitted=1, plans=plans, chosen=1,
                scores=[0., .05], first_moves=[0, 1], overridden=False, override_reason=None)


def read(r):
    return joined_targets(r, r['legal_actions'], r['action'], temperature=.05)


def test_verify_then_soften_and_handle_winning_moves():
    r = record()
    assert read(r).soft[1] == pytest.approx(.7310585786)
    r['plans'][1].update(raw='inf', final='inf', road_bias=0.)
    r['scores'][1] = 'inf'
    assert read(r) is None
    r['chosen'] = 0
    with pytest.raises(ValueError, match='winning'):
        read(r)


@pytest.mark.parametrize('key,bad', [('raw', .2), ('road_bias', .01), ('penalty', .01),
                                      ('log_prior', -.2), ('plan', []), ('raw', float('nan'))])
def test_reject_forged_components(key, bad):
    r = record()
    r['plans'][1][key] = bad
    with pytest.raises(ValueError):
        read(r)


def test_off_menu_offer_is_never_a_search_label():
    r = record()
    r['plans'][0].update(raw=1., final=1.)
    r['scores'][0] = 1.
    r.update(chosen=0, action=dict(type='offer_trade'), submitted=None,
             overridden=True, override_reason='end_of_turn_offer')
    assert read(r) is None
    r['overridden'] = False
    with pytest.raises(ValueError, match='override'):
        read(r)


def test_reject_changed_replay_order():
    r = record()
    with pytest.raises(ValueError, match='menu'):
        joined_targets(r, r['legal_actions'][::-1], r['action'], temperature=1.)


def test_legacy_nested_schema_rejected():
    with pytest.raises(ValueError, match='replay'):
        read(dict(record(), search={}))


def test_manifest_binds_producer_and_files(tmp_path):
    import json
    from scripts.artifact_guard import sha256
    from scripts.joint_search_twin_join import checked_manifest, PICKER
    from catan_ai.hybrid_serving import PRIMARY, RELEASES
    split = dict(fixture=[120, 1])
    meta = dict(revision=dict(head='a'*40, dirty=False), schema=record()['schema'],
                backend='cython', policy=PRIMARY, picker=PICKER, rotation=0, truncated=0,
                seed_split=split, bot_identity=dict(joint_sha256=RELEASES[PRIMARY][1]))
    for field, name in [('sidecar', 'sidecar.jsonl'), ('replay', 'replay.actions.jsonl.gz')]:
        (tmp_path/name).write_bytes(b'fixture')
        meta[field] = dict(path=name, sha256=sha256(tmp_path/name))
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(meta))
    kwargs = dict(digest=sha256(path), producer='a'*40, split=split)
    assert checked_manifest(tmp_path, **kwargs) == meta
    for change in (dict(producer='c'*40), dict(split=dict(train=[120, 1])), dict(digest='0'*64)):
        with pytest.raises(ValueError):
            checked_manifest(tmp_path, **(kwargs | change))
    (tmp_path/'sidecar.jsonl').write_bytes(b'changed')
    with pytest.raises(ValueError, match='artifact'):
        checked_manifest(tmp_path, **kwargs)
