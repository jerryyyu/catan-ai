"""Frozen #210 end-turn value ablation, with one shared readout across relative seats."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

from catan_ai.unified_graph_features import EDGE_START, GLOBAL, PLAYER_START, VERTEX_START
from scripts.joint_inputs import KINDS
from scripts.joint_panels import (
    BACKEND, CFG, JointModel, board_layout, inventory, publish, recipe, refuse_existing,
    sha256, source_revision, unpack, verify,
)

PLAN = dict(seed=172254, games=1536, per_game=32, epochs=4, batch=256, lr=.002, bootstrap=4000,
            panel='46cab3b42e9f47fe4f213197c95af20baad167033dc4eef8877b0cd6a30a9dc7',
            gate='Full readout must reduce actor Brier vs both #210 and T12s with positive '
                 'paired game 95% lower bounds, no late point regression versus either and '
                 'lower four-way NLL than #210. Arm without pooled board features diagnostic. Reused DEV only.')


def incidence(layout):
    matrix = torch.zeros(EDGE_START-VERTEX_START, VERTEX_START)
    for tile, vertices in enumerate(layout[0]):
        matrix[list(vertices), tile] = 1.
    return matrix


def public_features(graph, matrix):
    """Pool production through actual hex-to-vertex incidence and public building ownership."""
    tiles = graph[:, :VERTEX_START]
    vertices = graph[:, VERTEX_START:EDGE_START]
    owners = vertices[:, :, :4].transpose(1, 2)
    buildings = vertices[:, :, 4:6]
    units = owners * (buildings[:, :, 0]+2*buildings[:, :, 1]).unsqueeze(1)
    number = (tiles[:, :, 6]*12).round()
    weight = (6-(number-7).abs()).clamp(min=0)/36
    output = tiles[:, :, 1:6]*weight.unsqueeze(-1)
    touches = units @ matrix
    production = touches @ output
    blocked = touches @ (output*tiles[:, :, 7:8])
    ports = (owners @ vertices[:, :, 6:12]).clamp(max=1)
    pieces = owners @ buildings
    roads = graph[:, EDGE_START:PLAYER_START, :4].sum(1).unsqueeze(-1)
    return torch.cat((production, blocked, ports, pieces/5, roads/15), dim=-1)


def inputs(graph, tokens, logits, matrix):
    players = graph[:, PLAYER_START:GLOBAL]
    # Never read opponent identities of held resources or development cards.
    hand = torch.zeros_like(players[:, :, 8:18])
    hand[:, 0] = players[:, 0, 8:18]
    points = players[:, :, 6:7]+hand[:, :, 9:10]*.5
    lead = points-points.max(1, keepdim=True).values
    return torch.cat((tokens[:, PLAYER_START:GLOBAL], tokens[:, GLOBAL:GLOBAL+1].expand(-1,4,-1),
                      logits.unsqueeze(-1), players[:, :, :8], hand, points, lead,
                      public_features(graph, matrix)), dim=-1)


class SeatValue(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2*width+40,64), nn.GELU(), nn.Linear(64,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, logits, *, production=True):
        if not production:
            features = features.clone()
            features[:, :, -19:] = 0
        return logits + self.net(features).squeeze(-1)


def turns(data):
    labels = data['labels'][:, 0]
    offsets = data['offsets']
    ids = np.flatnonzero((labels >= 0) | (np.diff(offsets) == 1))
    selected = offsets[ids] + np.maximum(labels[ids], 0)
    return ids[data['actions'][selected, 1] == KINDS.index('end_turn')].tolist()


@torch.no_grad()
def encode(model, data, idx, matrix):
    graph = torch.from_numpy(data['graph'][idx])
    history = torch.as_tensor(data['history'][idx], dtype=torch.long)
    tokens = model.encode(graph, history)
    logits = model.value(tokens[:, GLOBAL])
    y = torch.as_tensor(data['labels'][idx, 1], dtype=torch.long)
    if not len(idx) or y.min() < 0 or y.max() > 3:
        raise ValueError('invalid winner')
    return inputs(graph, tokens, logits, matrix), logits, y


def train(features, logits, labels):
    head = SeatValue()
    models = [head, copy.deepcopy(head)]
    opts = [torch.optim.AdamW(m.parameters(), lr=PLAN['lr']) for m in models]
    for _ in range(PLAN['epochs']):
        for idx in torch.randperm(len(labels)).split(PLAN['batch']):
            for j, (m, opt) in enumerate(zip(models, opts, strict=True)):
                opt.zero_grad(set_to_none=True)
                pred = m(features[idx], logits[idx], production=bool(j))
                nn.functional.cross_entropy(pred, labels[idx]).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                opt.step()
    return [m.eval() for m in models]


def metrics(games):
    rng = np.random.default_rng(PLAN['seed'])
    draws = rng.integers(len(games), size=(PLAN['bootstrap'],len(games)))
    result = {}
    for phase in ('all','late'):
        values = []
        for rows in games.values():
            part = [r for r in rows if phase == 'all' or 7 <= r['points'] <= 9]
            scores = np.array([r['actor'] for r in part]).reshape(-1,4)
            target = np.array([r['winner'] == 0 for r in part])[:,None]
            losses = np.array([r['nll'] for r in part]).reshape(-1,3)
            if (not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
                    or not np.isfinite(losses).all() or (losses < 0).any()):
                raise ValueError('invalid forecast')
            values.append([len(part), *((scores-target)**2).sum(0), *losses.sum(0)])
        x = np.asarray(values)
        sampled = x[draws].sum(1)
        if sampled[:,0].min() <= 0:
            raise ValueError('missing phase')
        means = x.sum(0)/x[:,0].sum()
        gains = (sampled[:,1:4]-sampled[:,4:5])/sampled[:,:1]
        result[phase] = dict(n=int(x[:,0].sum()), brier=means[1:5].tolist(), nll=means[5:].tolist(),
                             ci95=np.quantile(gains,[.025,.975],axis=0).tolist())
    late = result['late']['brier']
    nll = result['all']['nll']
    result['passed'] = (min(result['all']['ci95'][0][:2]) > 0 and late[-1] <= min(late[:2])
                        and nll[-1] < nll[0])
    return result


def run(out):
    refuse_existing(out)
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython required')
    torch.set_num_threads(1)
    torch.manual_seed(PLAN['seed'])
    rng = random.Random(PLAN['seed'])
    start = time.monotonic()
    root = Path('runs/input')
    panel, end = Path('runs/panel.json'), Path('runs/end.json')

    def check(stack):
        if sha256(panel) != PLAN['panel'] or sha256(end) != CFG['end']:
            raise ValueError('changed controls')
        return verify(root, Path('runs/scale'), Path('runs/expand'), Path('runs/six'), stack)

    with ExitStack() as stack:
        archives, dev, identity = check(stack)
        ref = json.loads(panel.read_bytes())
        baseline = json.loads(end.read_bytes())['games']
        if ref['fit'] != identity or not identity['fit_passed']:
            raise ValueError('different fit')
        _, _, roles = inventory(root, recipe('six'), stack)
        eligible = [e for e in roles['train'] if e[0].startswith('greedy-')]
        chosen = rng.sample(eligible, PLAN['games'])
        if {s for _,s in chosen} & {s for _,s in roles['dev']}:
            raise ValueError('DEV in training')
        layout = board_layout()
        model = JointModel(layout).eval()
        model.load_state_dict(torch.load('runs/six/epoch-2.pt', weights_only=True, map_location='cpu')['state_dict'])
        matrix = incidence(layout)
        batches, selected = [], {}
        for name, seed in chosen:
            data = unpack(archives[name].read(str(seed)))
            ids = turns(data)
            idx = sorted(rng.sample(ids, min(len(ids), PLAN['per_game'])))
            selected[seed] = idx
            batches.append(encode(model,data,idx,matrix))
            if len(selected)%100 == 0:
                print('train', len(selected), flush=True)
        models = train(*(torch.cat(items) for items in zip(*batches, strict=True)))
        del batches
        out.mkdir()
        pins = []
        for j, m in enumerate(models):
            path = out/f'head-{j}.pt'
            publish(path, lambda p, m=m: torch.save(m.state_dict(), p))
            pins.append(sha256(path))
        games = {}
        with torch.no_grad():
            for name, seed in dev:
                data = unpack(archives[name].read(str(seed)))
                idx = turns(data)
                base = baseline[str(seed)]
                if idx != [r['index'] for r in base]:
                    raise ValueError('different end turns')
                x, logits, y = encode(model,data,idx,matrix)
                pred = torch.stack([logits]+[m(x,logits,production=bool(j)) for j,m in enumerate(models)],dim=1)
                logp = pred.log_softmax(-1)
                actor = logp[:,:,0].exp().tolist()
                losses = (-logp.gather(2,y[:,None,None].expand(-1,3,1)).squeeze(-1)).tolist()
                games[seed] = []
                for a, b, w, probs, nll in zip(base,ref['games'][str(seed)]['end'],y.tolist(),actor,losses,strict=True):
                    if (a['winner'] != w or abs(b['probability']-probs[0]) > 1e-5
                            or abs(b['nll4']-nll[0]) > 1e-4):
                        raise ValueError('different baseline prediction')
                    games[seed].append(dict(index=a['index'], points=a['points'], winner=w,
                                            actor=[a['t12s'],*probs], nll=nll))
    with ExitStack() as stack:
        if check(stack)[2] != identity or source_revision() != rev:
            raise ValueError('changed inputs')
    stats = metrics(games)
    r = dict(plan=PLAN, revision=rev, backend=BACKEND, parent=identity, selected=selected,
             heads=pins, games=games, metrics=stats, elapsed_s=time.monotonic()-start, truncated_seeds=[])
    publish(out/'DONE.json', lambda p: p.write_text(json.dumps(r,allow_nan=False)))
    print(stats)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
