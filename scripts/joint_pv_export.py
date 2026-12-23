"""Export a trained joint checkpoint to a pinned arena artifact: ``checkpoints/joint-NAME.npz`` and ``.meta.json``.

The npz (every tensor of the net) stays local and gitignored; the metadata (its sha256, the training log, the digests
of the decision rows and of the code that produced it) is committed and is what a declaration pins.

    python scripts/joint_pv_export.py --run runs/jpv-1 --name loop1 --code scripts/joint_pv.py scripts/...
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import joint_pv as jp  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(run, name, code=(), out=ROOT / 'checkpoints'):
    import numpy as np
    import torch
    state = torch.load(run / 'net.pt', map_location='cpu', weights_only=True)
    jp.make_net(torch).load_state_dict(state['state'])
    stem = Path(out) / f'joint-{name}'
    if Path(f'{stem}.npz').exists():
        raise SystemExit(f'{stem}.npz exists; name a new artifact')
    np.savez(f'{stem}.npz', **{k: v.numpy() for k, v in state['state'].items()})
    log = json.loads((run / 'log.json').read_text())
    data = [Path(p) for p in sorted(log['part_files'])] if 'part_files' in log else []
    meta = {'kind': jp.KIND, 'npz_sha256': sha256(f'{stem}.npz'), 'pt_sha256': sha256(run / 'net.pt'),
            'actions': jp.N_ACTIONS, 'epoch': state['epoch'], 'training': log,
            'data_sha256': {p.name: sha256(p) for p in data}, 'code_sha256': {Path(c).name: sha256(c) for c in code}}
    Path(f'{stem}.meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return stem


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--code', type=Path, nargs='*', default=[])
    args = ap.parse_args()
    print(export(args.run, args.name, args.code))
