"""Local integration only. Change first-reply classes, keeping #234 counter terms."""
import argparse
from functools import lru_cache
import io
import json
from pathlib import Path
import time

import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_counter_live import checked, driver as original, PRODUCTION
from scripts.joint_inputs import joint_inputs
from scripts.joint_model import collate_joint
from scripts.joint_reply_audit import CLASSES, classes
from scripts.joint_response_head import CFG, ResponseHead, features, metrics
from tools.openhex.arena import percentile, play_game, row_healthy, source_revision

FIT = 'ecfa91be3477bb24a65718e93c0808969637a1d3'
PLAN = dict(seed=14799997, rotations=4, max_actions=5000, p95_limit=2000,
            gate='Healthy rotations, zero errors and fallback, at least one changed class, '
                 'reply p95 <=2s. Integration only, no strength inference.')


def validate(report):
    if (report['revision'] != dict(head=FIT, dirty=False) or report['config'] != CFG
            or report['backend'] != 'cython' or report['truncated_seeds']
            or not report['metrics']['passed'] or metrics(report['dev']) != report['metrics']):
        raise ValueError('requires passing offline response fit')
    panel = json.loads(checked(Path('runs/panel-1.json'), CFG['panel']))
    parent = json.loads(checked(Path('runs/models/rank/DONE.json'), CFG['parent']))
    if (report['inputs'] != panel['inputs'] or set(report['train']) != set(parent['train'])
            or set(report['dev']) != set(panel['games']) or set(report['dev']) != set(parent['dev'])):
        raise ValueError('response split changed')
    for seed, rows in report['dev'].items():
        for (old, _, label, legal), (prob, opts, target) in zip(rows, panel['games'][seed]['records'], strict=True):
            if label != target or old != prob or legal != list(map(bool, opts)):
                raise ValueError('response baseline changed')


@lru_cache(maxsize=1)
def load_head(digest):
    report = json.loads(checked(Path('runs/head1/DONE.json'), digest))
    validate(report)
    raw = checked(Path('runs/head1/response.pt'), report['checkpoint'])
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    head = ResponseHead(264)
    head.load_state_dict(saved['state'])
    if saved['width'] != 264 or not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError('invalid response weights')
    return head.eval()


def select(head, graph, tokens, logits, masks, terms):
    counts = masks.sum(2)
    learned = bool(counts[0, 2])
    new = head(features(graph, tokens, logits, counts), logits) if learned else logits
    if (not torch.isfinite(new[counts > 0]).all() or not torch.isneginf(new[counts == 0]).all()
            or not torch.isfinite(terms[masks.any(1)]).all()):
        raise ValueError('invalid reply scores')
    before, after = int(logits.argmax(1).item()), int(new.argmax(1).item())
    idx = int(terms[0].masked_fill(~masks[0, after], -torch.inf).argmax())
    return idx, dict(learned=learned, before=CLASSES[before], after=CLASSES[after],
                     probabilities=new.softmax(1)[0].tolist(), counts=counts[0].tolist())


def driver(*, client, color, seed, arg):
    seat = original(client=client, color=color, seed=seed, arg='runs/models')
    return attach(seat, load_head(arg))


def attach(seat, head):

    @torch.inference_mode()
    def choose(models, obs, moves, audit):
        batch, _ = collate_joint([(joint_inputs(obs, candidates=moves), {})])
        tokens = models[0].encode(batch['graph'], batch['history'])
        args = batch['actions'], batch['legal_mask']
        scores, terms = [m.policy_logits(tokens, *args) for m in models]
        logits, masks = classes(scores, *args)
        if int(masks[0, 2].sum()) != len(moves)-len(obs.actions):
            raise ValueError('wrong response menu')
        idx, details = select(head, batch['graph'], tokens, logits, masks, terms)
        seat.bridge.diagnostics.append(dict(response=details))
        return moves[idx]
    seat.choose_reply = choose
    return seat


def smoke(out, digest):
    refuse_existing(out)
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    start = time.monotonic()
    specs = ['plugin:scripts.joint_response_play:driver:'+digest]+['ours:'+PRODUCTION]*3
    games = [play_game(PLAN['seed'], i, specs, PLAN['max_actions'])[0] for i in range(PLAN['rotations'])]
    replies, decisions = [], []
    for i, game in enumerate(games):
        diag = game['diagnostics'][i]
        actual = [d for d in diag if 'reply_kind' in d]
        expected = [d['response'] for d in diag if 'response' in d]
        if [d['after'] for d in expected] != [d['reply_kind'] for d in actual]:
            raise ValueError('submitted reply mismatch')
        replies.extend(actual)
        decisions.extend(expected)
    changed = sum(d['learned'] and d['before'] != d['after'] for d in decisions)
    latency = percentile([d['reply_ms'] for d in replies], .95) if replies else None
    clean = all(row_healthy(g) and not g['truncated'] and g['winner_position'] in range(4)
                and all(g[k] == [0]*4 for k in ('defaults','fallbacks','reply_fallbacks','bridge_errors','rejected'))
                for g in games)
    load_head.cache_clear()
    load_head(digest)
    if source_revision() != revision:
        raise ValueError('changed checkout')
    result = dict(config=PLAN, source=revision, backend=BACKEND, elapsed_s=time.monotonic()-start,
                  games=games, changed=changed, reply_p95_ms=latency, fit=digest, specs=specs,
                  truncated=sum(g['truncated'] for g in games), interval=None,
                  passed=bool(clean and changed and latency <= PLAN['p95_limit']))
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(len(replies), changed, latency, result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('digest')
    args = parser.parse_args()
    smoke(args.out, args.digest)
