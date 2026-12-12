"""Seeded integration check on sealed T13 train games, without a strength claim."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch

from catan_ai.engine import BACKEND
from scripts.joint_model import JointModel, collate_joint, joint_losses
from scripts.joint_native import native_rows
from scripts.t13_policy_data import board_layout, records


def smoke(root):
    if BACKEND != 'cython':
        raise ValueError('use scripts/cython_run.py')
    torch.manual_seed(172)
    torch.set_num_threads(1)
    model = JointModel(board_layout(), width=16)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    start = time.perf_counter()
    outcomes = []
    stream = records(root, 'train', 0)
    for _ in range(10):
        record = next(stream)
        rows = native_rows(record)
        if not rows:
            raise ValueError('expected complete games')
        # Exercise the first placement, its afterstate, and midgame labels.
        sample = rows[:2] + rows[16::20]
        x, y = collate_joint(sample)
        opt.zero_grad(set_to_none=True)
        losses = joint_losses(model(**x), y)
        sum(losses.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        outcomes.append(dict(seed=record['seed'], winner=record['winner'], rows=len(rows),
                             policy_labels=sum(t['policy'] >= 0 for _, t in rows if 'policy' in t),
                             losses={k: v.item() for k, v in losses.items()}))
    return dict(seed=172, width=16, lr=0.001, optimizer='AdamW', games=10, shard='train-0000',
                sample='rows[:2] + rows[16::20]', torch_version=torch.__version__, root=str(root.resolve()),
                backend=BACKEND, outcomes=outcomes, elapsed_s=time.perf_counter() - start,
                seal_sha256=hashlib.sha256((root / 'DONE.json').read_bytes()).hexdigest(),
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    receipt = smoke(args.root)
    with args.out.open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
