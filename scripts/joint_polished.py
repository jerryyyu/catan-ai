"""OpenHex arena only. Both policy backbones use the full encoder for value.

Post-setup feature 11 is zero here. Native serving uses a different setup
counter and needs separate parity validation before any strength transfer.
"""
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import random
import sys

from catan_ai.observation import Observation
from catan_ai.purchase_scoring import deck_prior
from catan_ai.pv_search import _replay
from scripts import joint_field as field, joint_full500 as full, joint_u158
from scripts.artifact_guard import publish, sha256

NAMES = ('158-production', '500-production', '158-greedy', '500-greedy')
STEM = 'runs/polished'


def template(name):
    if name not in NAMES:
        raise ValueError(name)
    cfg = json.loads(full.SPEC.with_name(f'joint-172-polished-{name}.json').read_bytes())
    v, opponent = name.split('-')
    base = json.loads(full.checked(opponent).read_bytes())
    ctrl = dict(base['matchups'][int(v == '158')], name='incumbent')
    candidate = f'plugin:scripts.joint_polished:hybrid{v}:{STEM}'
    if (cfg['matchups'] != [dict(ctrl, name='hybrid', candidate=candidate), ctrl]
            or any(cfg.get(k) != base.get(k) for k in ('picker', 'artifacts', 'fit', 'reference_fit',
                                                       'qualification', 'max_poll_ms'))):
        raise ValueError('unmatched control')
    return cfg


def bind(folder):
    cfg = template(NAMES[0])
    receipt = folder/'DONE.json'
    d = json.loads(receipt.read_bytes())
    if d['overall'].get('passed') is not True:
        raise ValueError('value polish did not pass the DEV gate')
    path = folder/'value.pt'
    if (d['source'] != dict(head=cfg['polish_revision'], dirty=False) or d['parent'] != cfg['fit']['receipt']
            or sha256(path) != d['checkpoint'] or sha256(folder/'dev.json') != d['dev_sha256']
            or sum(x['games'] for x in d['coverage'].values()) != 946368
            or d['overall']['games'] != 49782 or d['backend'] != 'cython'):
        raise ValueError('incomplete fit')
    import numpy as np
    import torch
    weights = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
    parent = field.load('runs/u500', full.SPEC).state_dict()
    if (weights.keys() != parent.keys() or any(not v.isfinite().all() for v in weights.values())
            or {k for k in weights if not torch.equal(parent[k], weights[k])} != {'value.weight', 'value.bias'}):
        raise ValueError('expected changes only to the four-seat readout')
    raw = io.BytesIO()
    np.savez(raw, **{k: v.numpy() for k, v in weights.items() if k.startswith('value.')})
    target = Path(STEM+'.npz')
    publish(target, lambda p: p.write_bytes(raw.getvalue()))
    meta = dict(receipt=sha256(receipt), checkpoint=d['checkpoint'], parent=d['parent'],
                revision=cfg['polish_revision'], npz_sha256=sha256(target))
    publish(Path(STEM+'.meta.json'), lambda p: p.write_text(json.dumps(meta, sort_keys=True)))
    for name in NAMES:
        cfg = template(name)
        cfg['status'] = 'ready'
        cfg['artifacts']['polished'] = dict(stem=STEM, npz_sha256=meta['npz_sha256'],
                                            meta_sha256=sha256(STEM+'.meta.json'))
        cfg['polish'] = meta
        publish(Path(f'runs/{name}.json'), lambda p, c=cfg: p.write_text(json.dumps(c, indent=2)))
    print(meta, d['overall'])


@lru_cache(maxsize=1)
def value_model():
    import numpy as np
    import torch
    meta = json.loads(Path(STEM+'.meta.json').read_bytes())
    if meta['npz_sha256'] != sha256(STEM+'.npz'):
        raise ValueError('value weights changed')
    net = deepcopy(field.load('runs/u500', full.SPEC))
    with np.load(STEM+'.npz', allow_pickle=False) as data:
        net.value.load_state_dict({k: torch.from_numpy(data['value.'+k]) for k in ('weight', 'bias')})
    return net


def afterstate(view, world, seq, history):
    seat = view.seat
    projected = Observation.from_game(world, seat, include_events=False)
    players = list(projected.players)
    for i, actual in enumerate(view.players):
        if i != seat:
            if actual.resources is not None or actual.development is not None:
                raise ValueError('unfiltered observation')
            players[i] = replace(actual, public_points=players[i].public_points)
    events = tuple(history) + tuple(dict(seat=seat, action=a) for a in seq)
    return replace(projected, players=tuple(players), events=events, rolled=view.rolled,
                   setup_index=view.setup_index, actions=())


def variants(obs, prior, points):
    if not prior:
        return [(1., obs)]
    total = sum(n for _, n in prior)
    rows = []
    for card, n in prior:
        if points + (card == 'victory_point') >= 10:
            rows.append((n/total, None))
            continue
        players = list(obs.players)
        me = players[obs.seat]
        players[obs.seat] = replace(me, development=(*me.development, card),
                                    development_turns=(*me.development_turns, obs.turn),
                                    development_count=me.development_count+1)
        rows.append((n/total, replace(obs, players=tuple(players))))
    return rows


def score(model, view, seqs, root, history):
    import torch
    from catan_ai.unified_graph_features import GLOBAL, graph_features
    from catan_ai.unified_history import history_ids
    seat = view.seat
    rows, plans = [], []
    for seq in seqs:
        replayed = _replay(root.clone() if seq else root, seat, seq)
        if replayed is None:
            continue
        world, bought = replayed
        spec = []
        if world.winner != seat:
            obs = afterstate(view, world, seq, history)
            prior = deck_prior(view, seat) if bought else None
            for w, child in variants(obs, prior, world.players[seat].points):
                spec.append((w, None if child is None else len(rows)))
                if child is not None:
                    rows.append(child)
        plans.append((seq, spec, world))
    if rows:
        with torch.inference_mode():
            tokens = model.encode(torch.tensor([graph_features(r) for r in rows], dtype=torch.float32),
                                  torch.tensor([history_ids(r.events, seat) for r in rows], dtype=torch.long))
            logits = model.value(tokens[:, GLOBAL]).double()
            if not logits.isfinite().all() or logits.shape != (len(rows), 4):
                raise ValueError('bad values')
            probs = logits.softmax(1)[:, 0].tolist()
    result = []
    for seq, spec, world in plans:
        value = math.inf
        if any(i is not None for _, i in spec):
            p = sum(w*(1. if i is None else probs[i]) for w, i in spec)
            value = math.log(max(p, 1e-12)/max(1-p, 1e-12))
        result.append((seq, value, world))
    return result


def build(version, *, client, color, seed, arg):
    from scripts.joint_rank import RankedPlanner
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    if arg != STEM:
        raise ValueError('unregistered scorer')
    game = field.candidate_game_id(seed, color)
    history = field.reader(client, game, dice=True)
    model = joint_u158.load('runs/u158') if version == 158 else field.load('runs/u500', full.SPEC)
    critic = value_model()
    picker = json.loads(full.SPEC.read_bytes())['picker']

    class Planner(RankedPlanner):
        def _score_sequences(self, view, seat, seqs, base_world=None):
            # LazyPicker computes the prior only AFTER scoring. Its context
            # marks the same fixed picker scope, excluding expansion overrides.
            if base_world is None or (self.prior is None and getattr(self, 'context', None) is None):
                return super()._score_sequences(view, seat, seqs, base_world)
            result = score(critic, view, seqs, base_world, self.read_history())
            driver.bridge.diagnostics.append(dict(polished_plans=len(result)))
            return result

    def factory(s):
        select_parameter_checkpoint()
        return Planner(random.Random(s), model, picker, lambda: history()[1])

    driver = field.timed_driver(client, color, seed, game, factory)
    return driver


def hybrid158(**kwargs):
    return build(158, **kwargs)


def hybrid500(**kwargs):
    return build(500, **kwargs)


def parity(name):
    """Disposable process only. Disable the intervention and reproduce the control trace."""
    from unittest.mock import patch
    from scripts.joint_rank import RankedPlanner
    from tools.openhex.arena import admit, percentile, play_game, source_revision
    path = Path(f'runs/{name}-smoke.json')
    d = json.loads(path.read_bytes())
    cfg = json.loads(Path(f'runs/{name}.json').read_bytes())
    rows = d['per_game']
    if (d['source'] != source_revision() or d['config'] != cfg or len(rows) != 8
            or d['admission'] != json.loads(json.dumps(admit(cfg)))):
        raise ValueError('changed preflight')
    times = []
    for i, row in enumerate(rows):
        joint_u158.validate(row, cfg['gates'][0]['field'])
        events = row['diagnostics'][i % 4]
        if any(e.get('polished_plans', 0) > 1 for e in events) != (i < 4):
            raise ValueError('wrong scoring path')
        if i < 4:
            times.extend(e['candidate_ms'] for e in events if 'candidate_ms' in e)
    if not times or percentile(times, .95) > 2000:
        raise ValueError('latency')
    model = value_model()

    def baseline(net, view, seqs, root, history):
        if net is not model:
            raise ValueError('wrong scorer')
        return RankedPlanner._score_sequences(bot[0], view, view.seat, seqs, root)

    bot = []
    init = RankedPlanner.__init__

    def install(self, *args):
        init(self, *args)
        if type(self) is not RankedPlanner:
            bot.append(self)

    m = cfg['matchups'][0]
    with patch.object(RankedPlanner, '__init__', install), patch(__name__+'.score', baseline):
        row, _ = play_game(cfg['smoke_seed'], 0, [m['candidate'], *m['opponents']], cfg['max_actions'])
    joint_u158.validate(row, cfg['gates'][0]['field'])
    if any(row[k] != rows[4][k] for k in ('seed', 'rotation', 'action_trace_sha256', 'winner_position', 'vp')):
        raise ValueError('control parity')
    print('PARITY', name, sha256(path), percentile(times, .95))


def verify(name):
    spec = Path(f'runs/{name}.json')
    folder = Path(f'runs/{name}-1')
    for arm in ('hybrid', 'incumbent'):
        receipt = json.loads((folder/(arm+'.json')).read_bytes())
        if not any(d.get('polished_plans', 0) > 1 for row in receipt['per_game']
                   for d in row['diagnostics'][row['rotation']]) == (arm == 'hybrid'):
            raise ValueError('incorrect plan scorer')
    full.reference.verify(spec, folder)


if __name__ == '__main__':
    mode, arg = sys.argv[1:]
    if mode == 'bind':
        bind(Path(arg))
    elif mode == 'smoke':
        full.reference.smoke(Path(f'runs/{arg}.json'), Path(f'runs/{arg}-smoke.json'))
    elif mode == 'parity':
        import scripts.joint_polished as plugin
        plugin.parity(arg)
    elif mode == 'verify':
        verify(arg)
    else:
        raise ValueError(mode)
