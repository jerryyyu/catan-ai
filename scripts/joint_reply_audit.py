"""Separate legal availability, class probability and argmax behavior of original replies."""
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_cache import unpack
from scripts.joint_counter_live import SMOKE, SEAL, checked, driver as original, load
from scripts.joint_fit import KINDS, inventory, tensors
from scripts.joint_panels import recipe
from scripts.joint_quota import masks, trade_rows
from tools.openhex.arena import play_game, row_healthy, source_revision

TRACE = '2acb03c38db224106d9b0ef19a558b73c050c1b213439437c76378062bdf6957'
CLASSES = ('reject_trade', 'accept_trade', 'offer_trade')


def classes(scores, actions, legal):
    kinds = actions[:, :, 1]
    masks = torch.stack([(kinds==KINDS.index(k)) & legal for k in CLASSES], 1)
    if (not torch.equal(masks.any(1), legal) or not (masks[:, 0].sum(1)==1).all()
            or (masks[:, 1].sum(1)>1).any() or not torch.isfinite(scores[legal]).all()):
        raise ValueError('invalid reply menu')
    logits = scores[:, None, :].masked_fill(~masks, -torch.inf).logsumexp(2)
    return logits, masks


def driver(**kwargs):
    seat = original(**kwargs)

    def audit(scores, batch):
        z, mask = classes(scores[None], batch['actions'], batch['legal_mask'])
        seat.bridge.diagnostics.append(dict(prob=z.softmax(1)[0].tolist(),
                                            options=mask.sum(2)[0].tolist()))
    seat.audit_reply = audit
    return seat


def summary(probs, legal, targets=None):
    p = np.asarray(probs, dtype=float)
    ok = np.asarray(legal, dtype=bool)
    if (not len(p) or p.shape != ok.shape or p.shape[1]!=3 or not np.isfinite(p).all()
            or not np.allclose(p.sum(1), 1.) or np.any(p[~ok]) or (p<0).any()):
        raise ValueError('invalid reply probabilities')
    chosen = p.argmax(1)
    report = {}
    for i, name in enumerate(CLASSES):
        valid = ok[:, i]
        q = p[valid, i]
        row = dict(legal=int(valid.sum()), expected=float(q.sum()), picked=int((chosen==i).sum()),
                   peak=float(q.max()) if len(q) else None)
        if targets is not None:
            y = np.asarray(targets)==i
            if y[~valid].any():
                raise ValueError('illegal reply target')
            row.update(actual=int(y.sum()), brier_sum=float(np.square(q-y[valid]).sum()),
                       true_positive=int(((chosen==i)&y).sum()))
        report[name] = row
    return report


def replay():
    old = json.loads(checked(Path('runs/smoke1.json'), TRACE))
    if old['config']!=SMOKE or not old['passed'] or old['fit']!=SEAL:
        raise ValueError('wrong trace')
    specs = list(old['specs'])
    specs[0] = 'plugin:scripts.joint_reply_audit:driver:runs/models'
    games, rows = [], []
    for i in range(4):
        g = play_game(SMOKE['seed'], i, specs, SMOKE['max_actions'])[0]
        if (not row_healthy(g) or g['truncated'] or g['action_trace_sha256']!=old['games'][i]['action_trace_sha256']
                or any(sum(g[k]) for k in ('fallbacks','defaults','reply_fallbacks'))):
            raise ValueError('different game or health failure')
        ds = g['diagnostics'][i]
        choices = [d['reply_kind'] for d in ds if 'reply_kind' in d]
        original_choices = [d['reply_kind'] for d in old['games'][i]['diagnostics'][i] if 'reply_kind' in d]
        part = [d for d in ds if 'prob' in d]
        if choices!=original_choices or choices!=[CLASSES[np.argmax(d['prob'])] for d in part]:
            raise ValueError('different response')
        rows.extend(part)
        games.append(g)
    return dict(trace=TRACE, games=games, stats=summary([d['prob'] for d in rows], [d['options'] for d in rows]))


@torch.inference_mode()
def panel():
    root = Path('runs/models')
    base, _ = load(str(root))
    parent = json.loads(checked(root/'rank/DONE.json', SEAL))
    cfg = recipe('continue')
    cfg['inputs'] = [n for n in cfg['inputs'] if n.startswith('public-')]
    for key in ('shard_revisions','seal_sha256','seed_sha256','source_sha256'):
        cfg[key] = {n:cfg[key][n] for n in cfg['inputs']}
    games = {}
    with ExitStack() as stack:
        archives, hashes, roles = inventory(Path('runs/input'), cfg, stack)
        if (any(parent['inputs'][n]!=h for n,h in hashes.items())
                or {str(s) for _,s in roles['dev']}!=set(parent['dev'])):
            raise ValueError('changed DEV games')
        for name, seed in roles['dev']:
            data = unpack(archives[name].read(str(seed)))
            reply, _, _ = masks(data)
            indices = np.flatnonzero(reply)
            rows = [row for row, _, _ in trade_rows(data, indices)]
            records = []
            for i in range(0,len(rows),64):
                x, y = tensors(rows[i:i+64], 'cpu')
                scores = base.policy_logits(base.encode(*x[:2]), *x[2:])
                logits, mask = classes(scores, *x[2:])
                labels = mask.gather(2, y['policy'][:,None,None].expand(-1,3,1)).squeeze(2)
                if not (labels.sum(1)==1).all():
                    raise ValueError('unmapped response')
                records.extend(zip(logits.softmax(1).tolist(), mask.sum(2).tolist(),
                                   labels.long().argmax(1).tolist(), strict=True))
            if len(records)!=parent['dev'][str(seed)]['totals'][1][0]:
                raise ValueError('changed target count')
            games[seed] = dict(indices=indices.tolist(), records=records)
    flat = [row for g in games.values() for row in g['records']]
    return dict(inputs=hashes, games=games, stats=summary(*zip(*flat, strict=True)))


def run(mode, out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND!='cython':
        raise ValueError('requires clean Cython')
    result = (replay if mode=='replay' else panel)()
    if source_revision()!=rev:
        raise ValueError('changed checkout')
    result.update(revision=rev, fit=SEAL, mode=mode, backend=BACKEND, elapsed_s=time.monotonic()-start,
                  truncated=0, interval=None, purpose='descriptive calibration audit only')
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result['stats'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['replay','panel'])
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))
