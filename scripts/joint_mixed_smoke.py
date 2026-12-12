"""Check all decision routes and losses on paired training-source samples."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch

from catan_ai.engine import BACKEND
from scripts.joint_inputs import HEADS
from scripts.joint_model import JointModel, collate_joint, joint_losses
from scripts.joint_native import native_rows
from scripts.joint_openhex import continuation_games, openhex_rows
from scripts.t13_policy_data import board_layout, records


def sample(rows):
    counts = Counter()
    selected = []
    for x, y in rows:
        index = y.get('policy', -100)
        route = None
        if index >= 0:
            route = HEADS[x['actions'][index][5]]
            counts[route] += 1
        if 'placement_value' in y or (route and counts[route] <= 4):
            selected.append((x, y))
    return selected, counts


def smoke(t13, continuation):
    if BACKEND != 'cython' or subprocess.check_output(['git', 'status', '--porcelain']):
        raise ValueError('requires a clean Cython checkout')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    torch.manual_seed(172)
    torch.set_num_threads(1)
    model = JointModel(board_layout(), width=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    start = time.perf_counter()
    native = records(t13, 'train', 0)
    external = continuation_games(continuation, 0)
    outcomes, totals = [], Counter()
    truncated = []
    for _ in range(32):
        a, b = next(native), next(external)
        while a['winner'] is None:
            truncated.append(a['seed'])
            a = next(native)
        batch = []
        step = {}
        for source, record, fold in [('t13', a, native_rows), ('greedy', b, openhex_rows)]:
            rows = fold(record)
            selected, counts = sample(rows)
            if sum('placement_value' in y for _, y in rows) != 8:
                raise ValueError('missing setup afterstate')
            batch.extend(selected)
            winner = record['winner'] if source == 't13' else record['winnerBotId']
            step[source] = dict(seed=record['seed'], winner=winner, rows=len(rows), targets=counts)
            totals.update(counts)
        x, y = collate_joint(batch)
        optimizer.zero_grad(set_to_none=True)
        losses = joint_losses(model(**x), y)
        sum(losses.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step['losses'] = {k: v.item() for k, v in losses.items()}
        outcomes.append(step)
    if set(totals) != set(HEADS):
        raise ValueError('missing supervised decision route')
    return dict(seed=172, revision=revision, elapsed_s=time.perf_counter() - start, targets=totals,
                backend=BACKEND, outcomes=outcomes, truncations=len(truncated), truncated_seeds=truncated,
                inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        (t13 / 'DONE.json', continuation / 'shard-00000.receipt.json')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('t13', type=Path)
    parser.add_argument('continuation', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    receipt = smoke(args.t13, args.continuation)
    with args.out.open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
