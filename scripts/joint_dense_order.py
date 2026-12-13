"""Matched TRAIN prefixes for #172 (issue comment 7671780835). No model selection here."""
from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from scripts import joint_dense as d

STEPS = 100_000
ARMS = ('control', 'shuffle', 'light')
AUX = ('aux_control', 'no_placement', 'no_belief', 'no_aux')
WINDOW = 4096
# Policy-only continuation (Claude, #172): #398's 4096-game shuffle with every non-policy head frozen.
POLICY_ONLY = 'policy_only_shuffle'
SHUFFLED = ('shuffle', POLICY_ONLY)
FROZEN = ('value', 'placement_value', 'belief')
NAMED = (*ARMS, 'placement', 'handoff', 'slow_encoder', 'slow_input', *AUX, POLICY_ONLY)
# Independently replayed the #307 shuffle from the sealed Full500 metadata only.
# Digest over (zero-based row within game, seed), little-endian signed int64.
PREFIX = '7a255e591f49ab70b2e1a60f22cb4532bfeb54c6f3cd55771d9177ce3ca93972'
# Row order sealed by #398's MPS shuffle receipt (window 4096).
MIXED = 'bd0ab69c549f3623bdc246530aa39c1d2177ef86d579a691a64d95a1c606b9fe'


class Game:
    """Losslessly store node changes instead of ~35 GB of repeated graph rows per window."""

    def __init__(self, data):
        graph = data.pop('graph')
        d.normalize(graph)
        bits = graph.view(np.uint32)
        changed = np.ones(graph.shape[:2], dtype=bool)
        changed[1:] = (bits[1:] != bits[:-1]).any(axis=2)
        self.nodes = graph[changed]
        # Index the last update of each node along the time axis.
        indices = np.zeros(changed.shape, dtype=np.int32)
        indices[changed] = np.arange(len(self.nodes), dtype=np.int32)
        self.index = np.maximum.accumulate(indices, axis=0)
        self.data = data

    def row(self, i):
        g = self.data
        y = g['labels'][i]
        lo, hi = g['offsets'][i:i+2]
        return (self.nodes[self.index[i]], g['history'][i], g['actions'][lo:hi if y[0] >= 0 else lo],
                y, g['belief'][i])


def batches(entries, archives, arm, audit, *, steps=STEPS, window=WINDOW):
    """Apply #307's exact truncation BEFORE the independent second shuffle."""
    width = d.CONFIG['games_per_block']
    size = d.CONFIG['batch']
    if arm not in NAMED or window < width or window % width or steps <= 0:
        raise ValueError('invalid arm, window or steps')
    seed = d.CONFIG['seed']
    order = random.Random(seed)
    mix = np.random.default_rng(seed)
    entries = list(entries)
    order.shuffle(entries)
    population = hashlib.sha256()
    sequence = hashlib.sha256()
    games, ids = [], []
    left = steps * size
    pending = []
    for start in range(0, len(entries), width):
        block = []
        for name, key in entries[start:start+width]:
            data = d.unpack(archives[name].read(str(key)))
            if arm == 'handoff':
                # Resolve on the complete game, before row shuffling and prefix truncation.
                ends = d.turn_rows(data)
                labels = data['labels'].copy()
                labels[:, 1] = -100
                labels[ends, 1] = data['labels'][ends, 1]
                data['labels'] = labels
            game = Game(data)
            n = len(game.index)
            block.extend((len(games), i, key) for i in range(n))
            games.append(game)
        order.shuffle(block)
        take = np.asarray(block[:left], dtype='<i8')
        left -= len(take)
        population.update(take[:, 1:].tobytes())
        ids.append(take)
        # Keep the last partial block in the preceding window for the pinned prefix.
        if left and arm in SHUFFLED and (len(games) < window or left < len(block)):
            continue
        rows = np.concatenate(ids)
        if arm in SHUFFLED:
            mix.shuffle(rows, axis=0)
        sequence.update(rows[:, 1:].tobytes())
        for g, i in zip(rows[:, 0], rows[:, 1], strict=True):
            pending.append(games[g].row(i))
            if len(pending) == size:
                if arm == 'handoff':
                    targets = np.stack([row[3] for row in pending])
                    valid = targets[:, 1] >= 0
                    audit['handoffs'] = audit.get('handoffs', 0) + int(valid.sum())
                    audit['masked_handoffs'] = audit.get('masked_handoffs', 0) + int(
                        (valid & (targets[:, 0] < 0)).sum())
                yield pending
                pending = []
        pending = [tuple(a.copy() for a in row) for row in pending]
        games.clear()
        ids.clear()
        if not left:
            if pending:
                raise ValueError('incomplete batch')
            audit.update(rows=steps*size, prefix_sha256=population.hexdigest(), order_sha256=sequence.hexdigest())
            return
    raise ValueError('not enough TRAIN rows')


def weights(arm):
    if arm not in NAMED:
        raise ValueError(arm)
    w = d.CONFIG['weights'].copy()
    if arm == 'light':
        for name in ('value', 'placement_value'):
            w[name] *= .1
    elif arm == 'placement':
        w['placement_value'] *= .1
    if arm in ('no_placement', 'no_aux'):
        w['placement_value'] = 0.
    if arm in ('no_belief', 'no_aux'):
        w['belief'] = 0.
    if arm == POLICY_ONLY:
        w.update(dict.fromkeys(FROZEN, 0.))
    return w


def freeze_disabled(model, w):
    # Zero gradients alone would still allow decoupled AdamW weight decay.
    for name in FROZEN:
        if not w[name]:
            getattr(model, name).requires_grad_(False)


def weighted_loss(outputs, targets, w):
    return sum(w[k]*v for k, v in d.joint_losses(outputs, targets).items() if w[k])


def weighted_parity(model, x, y, idx, w):
    params = tuple(p for p in model.parameters() if p.requires_grad)
    samples = []
    for dense in (True, False):
        outputs = model(*x) if dense else d.forward(model, *x, idx)
        loss = weighted_loss(outputs, y, w)
        samples.append((loss.detach(), torch.autograd.grad(loss, params, allow_unused=True)))
    torch.testing.assert_close(*samples, atol=2e-5, rtol=2e-5)


ENCODER = ('project', 'kind', 'node_position', 'local', 'history', 'history_position', 'global_attention')
READOUTS = ('action_kind', 'resources', 'second_resource', 'card', 'bundle', 'policy',
            'value', 'placement_value', 'belief', 'after_delta', 'after_value')
RATE = dict(declaration=7675165713, encoder_lr=2e-6, readout_lr=2e-5, encoder_modules=list(ENCODER))


INPUT_RATE = dict(declaration=7677630992, input_lr=2e-6, other_lr=2e-5, input_modules=['project', 'kind'])


def slow_optimizer(model, *, input_only=False):
    modules = INPUT_RATE['input_modules'] if input_only else ENCODER
    low, base = ((INPUT_RATE['input_lr'], INPUT_RATE['other_lr']) if input_only
                 else (RATE['encoder_lr'], RATE['readout_lr']))
    groups = [[], []]
    seen = set()
    for name, parameter in model.named_parameters():
        module = name.split('.')[0]
        seen.add(module)
        groups[int(module not in modules)].append(parameter)
    if seen != set(ENCODER + READOUTS) or d.CONFIG['lr'] != base:
        raise ValueError('unexpected model or base rate')
    # Keep the shared clipping step over all parameters in their original order.
    return torch.optim.AdamW([dict(params=groups[0], lr=low),
                              dict(params=groups[1], lr=base)],
                             lr=d.CONFIG['lr'], weight_decay=d.CONFIG['weight_decay'])


def run(root, out, arm, device='mps'):
    start = time.monotonic()
    rev = d.source_revision()
    w = weights(arm)
    if arm in ('slow_encoder', 'slow_input') and device != 'cpu':
        raise ValueError('slow encoder requires CPU control')
    if arm == 'handoff' and device != 'cpu':
        raise ValueError('handoff requires CPU control')
    if arm == POLICY_ONLY and device != 'mps':
        raise ValueError('policy-only arm is matched to the MPS shuffle')
    if device != 'mps' and not (device == 'cpu' and arm in (*AUX, 'handoff', 'slow_encoder', 'slow_input')):
        raise ValueError('invalid device or arm')
    if rev['dirty'] or d.BACKEND != 'cython' or (device == 'mps' and not torch.backends.mps.is_available()):
        raise ValueError('requires clean Cython and available device')
    torch.set_num_threads(1)
    torch.manual_seed(d.CONFIG['seed'])
    receipt = root/'fit/DONE.json'
    if d.sha256(receipt) != d.PARENT:
        raise ValueError('unexpected parent')
    parent = json.loads(receipt.read_bytes())
    checkpoint = root/'fit/epoch-1.pt'
    if d.sha256(checkpoint) != parent['epochs'][0]['sha256']:
        raise ValueError('changed checkpoint')
    out.mkdir(exist_ok=False)
    audit = dict(arm=arm, weights=w, steps=STEPS, config=d.CONFIG, window=WINDOW if arm in SHUFFLED else d.CONFIG['games_per_block'],
                 revision=rev,
                 parent=d.PARENT, backend=d.BACKEND, device=device, threads=torch.get_num_threads())
    if arm == 'slow_encoder':
        audit.update(RATE)
    if arm == 'slow_input':
        audit.update(INPUT_RATE)
    if arm in AUX:
        audit.update(declaration=7673108786, frozen=[k for k, v in w.items() if not v])
    if arm == POLICY_ONLY:
        audit.update(frozen=list(FROZEN))
    if arm == 'handoff':
        audit.update(declaration=7673439491, value_scope='pre_end_turn')
    with ExitStack() as stack:
        archives, hashes, roles = d.inventory(root/'input', parent['config'], stack)
        if hashes != parent['inputs'] or roles['train'] != list(map(tuple, parent['roles']['train'])):
            raise ValueError('changed training inputs')
        model = d.JointModel(d.board_layout(), width=parent['config']['width']).to(device)
        model.load_state_dict(torch.load(io.BytesIO(checkpoint.read_bytes()), map_location='cpu',
                                         weights_only=True)['state_dict'])
        model.train()
        freeze_disabled(model, w)
        if arm in ('slow_encoder', 'slow_input'):
            optimizer = slow_optimizer(model, input_only=arm == 'slow_input')
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=d.CONFIG['lr'], weight_decay=d.CONFIG['weight_decay'])
        begin = time.monotonic()
        for step, rows in enumerate(batches(roles['train'], archives, arm, audit), 1):
            x, y, idx = d.selected_batch(rows, device)
            if step <= 3:
                weighted_parity(model, x, y, idx, w)
            optimizer.zero_grad(set_to_none=True)
            loss = weighted_loss(d.forward(model, *x, idx), y, w)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), d.CONFIG['clip'], error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 1000 == 0:
                print('train', arm, step, step*d.CONFIG['batch']/(time.monotonic()-begin),
                      loss.item(), norm.item(), flush=True)
        if audit['prefix_sha256'] != PREFIX or audit['order_sha256'] != (MIXED if arm in SHUFFLED else PREFIX):
            raise ValueError('changed #307 prefix or incorrect shuffle')
        if step != STEPS or d.source_revision() != rev or d.sha256(receipt) != d.PARENT:
            raise ValueError('incomplete or changed training run')
        path = out/'snapshot.pt'
        d.publish(path, lambda p: torch.save(dict(audit=audit, state_dict=model.state_dict()), p))
        audit.update(checkpoint=d.sha256(path), elapsed=time.monotonic()-start)
        d.publish(out/'DONE.json', lambda p: p.write_text(json.dumps(audit, allow_nan=False)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
