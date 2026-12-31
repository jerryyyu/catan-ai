"""Encoder-v3 tiles transformer for training (torch) and its NumPy export (experiments/value-t16v3.json).

``make_net_v3`` is ``arch_bakeoff.make_net(torch, 'tiles')`` with the v3 token routing (``encoding_v3.token_index``):
the same parameter names, sizes, embeddings and encoder; only the three input projections are wider (tile 158, player
36, global 61 instead of 116, 27, 20). ``symmetry_index_v3`` is the 12-symmetry gather of v3 rows. ``export`` writes
the npz + meta that ``tiles_value_v3.TilesValueNetV3`` loads (``encoder: v3``, token indices, torch parity
probe), staged and published without clobbering exactly as ``export_tiles_npz.py``.

    uv run --with numpy --with torch==2.15.0 python scripts/tiles_v3.py export --pt t16v3.pt \\
        --npz checkpoints/value-t16v3.npz --meta checkpoints/value-t16v3.meta.json --source-run 'runs/value-t16v3-v1 (ultra)'
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts import arch_bakeoff as ab

ENCODER = 'v3'
PROBE_SEED, PROBE_RANDOM, PROBE_GAME_SEED = 20261214, 64, 2690000


def make_net_v3(torch, size=None):
    from scripts.encoding_v3 import token_index
    nn = torch.nn
    sz = {'d': ab.TILES_D, 'heads': ab.TILES_HEADS, 'mlp': ab.TILES_MLP, 'layers': ab.TILES_LAYERS,
          'dropout': ab.TILES_DROPOUT, **(size or {})}
    tiles, players, glob = token_index()

    class TilesV3(nn.Module):
        def __init__(self):
            super().__init__()
            d = sz['d']
            self.register_buffer('tidx', torch.tensor(tiles, dtype=torch.long))
            self.register_buffer('pidx', torch.tensor(players, dtype=torch.long))
            self.register_buffer('gidx', torch.tensor(glob, dtype=torch.long))
            self.register_buffer('types', torch.tensor([0] * ab.N_TILES + [1] * ab.N_PLAYERS + [2]))
            self.tile = nn.Linear(len(tiles[0]), d)
            self.player = nn.Linear(len(players[0]), d)
            self.glob = nn.Linear(len(glob), d)
            self.pos = nn.Parameter(torch.randn(ab.N_TILES + ab.N_PLAYERS + 1, d) * .02)
            self.kind = nn.Parameter(torch.randn(3, d) * .02)
            layer = nn.TransformerEncoderLayer(d, sz['heads'], sz['mlp'], sz['dropout'], batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, sz['layers'], enable_nested_tensor=False)
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1)

        def forward(self, x, phase=None):
            if phase is not None:
                raise ValueError('the v3 net has no phase vector')
            h = torch.cat([self.tile(x[:, self.tidx]), self.player(x[:, self.pidx]),
                           self.glob(x[:, self.gidx]).unsqueeze(1)], 1) + self.pos + self.kind[self.types]
            return self.head(self.norm(self.encoder(h)[:, -1])).squeeze(-1)

    return TilesV3()


def symmetry_index_v3(torch):
    from scripts.encoding_v3 import symmetry_permutations
    from catan_ai.engine import Game
    return torch.tensor(symmetry_permutations(Game.new(list('abcd'), 0).board), dtype=torch.long)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def probe_rows(mean, sd):
    """N(0, 1) standardized rows plus real v3 rows from each seat's own view and card-counted world."""
    from catan_ai.bots import make_policy
    from scripts.encoding_v3 import encode_v3
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    rng = np.random.default_rng(PROBE_SEED)
    rows = list(mean + sd * rng.standard_normal((PROBE_RANDOM, len(mean))))
    game = Game.new(list('abcd'), PROBE_GAME_SEED)
    bots = [make_policy('planner_offer_accept', PROBE_GAME_SEED + i) for i in range(4)]
    step = 0
    while game.winner is None and game.turn < 200:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if step % 7 == 0:
            rows.append(encode_v3(view, bots[seat]._world(view)))
        game.apply(seat, bots[seat].choose(view, seat))
        step += 1
    return np.asarray(rows, dtype=np.float32)


def export(argv=None):
    import torch
    from scripts.artifact_guard import publish, refuse_existing
    from scripts.export_tiles_npz import write_npz
    parser = argparse.ArgumentParser()
    parser.add_argument('--pt', type=Path, required=True)
    parser.add_argument('--npz', type=Path, required=True)
    parser.add_argument('--meta', type=Path, required=True)
    parser.add_argument('--source-run', required=True)
    args = parser.parse_args(argv)
    stem = str(args.npz)[:-len('.npz')]
    if not str(args.npz).endswith('.npz') or Path(f'{stem}.meta.json') != args.meta:
        parser.error('--meta must be <stem>.meta.json for --npz <stem>.npz')
    refuse_existing(args.npz, args.meta)
    ckpt = torch.load(args.pt, map_location='cpu', weights_only=False)
    if ckpt.get('encoder') != ENCODER or ckpt.get('smoke') or ckpt.get('size'):
        raise ValueError('not a full default-size encoder-v3 tiles checkpoint')
    net = make_net_v3(torch)
    net.load_state_dict(ckpt['state'])
    net.eval()
    mean, sd = ckpt['mean'].numpy().astype(np.float32), ckpt['sd'].numpy().astype(np.float32)
    arrays = {'mean': mean, 'sd': sd}
    for k, v in ckpt['state'].items():
        arrays[k if k in ('tidx', 'pidx', 'gidx', 'types') else f'w:{k}'] = (
            v.numpy().astype(np.int64) if k in ('tidx', 'pidx', 'gidx', 'types') else v.numpy().astype(np.float32))
    probe = probe_rows(mean.astype(np.float64), sd.astype(np.float64))
    with torch.no_grad():
        arrays['parity_x'] = probe
        arrays['parity_logit'] = net((torch.from_numpy(probe) - ckpt['mean']) / ckpt['sd']).double().numpy()
    args.npz.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.export-tiles-v3-', dir=args.npz.parent))
    try:
        snpz, smeta = staging / args.npz.name, staging / args.meta.name
        write_npz(snpz, arrays)
        meta = {'encoder': ENCODER, 'value_arm': ckpt.get('value_arm'), 'pt_sha256': sha256(args.pt),
                'npz_sha256': sha256(snpz), 'source_run': args.source_run, 'epoch': ckpt.get('epoch'),
                'shapes': {k: list(v.shape) for k, v in arrays.items()}}
        smeta.write_text(json.dumps(meta, indent=1, sort_keys=True))
        from scripts.tiles_value_v3 import TilesValueNetV3
        meta['parity_max_abs_diff'] = TilesValueNetV3(str(snpz)[:-4]).parity_max_abs_diff
        smeta.write_text(json.dumps(meta, indent=1, sort_keys=True))
        refuse_existing(args.npz, args.meta)
        publish(args.npz, lambda tmp: shutil.copyfile(snpz, tmp))
        publish(args.meta, lambda tmp: shutil.copyfile(smeta, tmp))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(json.dumps({'npz_sha256': meta['npz_sha256'], 'parity_max_abs_diff': meta['parity_max_abs_diff']}))


if __name__ == '__main__':
    if sys.argv[1:2] != ['export']:
        sys.exit('usage: tiles_v3.py export --pt ... --npz ... --meta ... --source-run ...')
    export(sys.argv[2:])
