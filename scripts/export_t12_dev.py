"""Export one T12 or OH1 arm (experiments/value-t12.json or value-oh1.json, ``scripts/value_arms.py`` ->
``<out>/<arm>.pt``) for its DEV screens.

Reuses ``export_tiles_npz.py`` (same arrays, probe, fixed-timestamp npz, private staging, no clobber, publish by
hard link) with two differences: the depth may exceed T9's four encoder layers (t12b grows two; width, heads and
MLP must be the served ones), so validation loads the pair through ``dev_value_arms.DevTilesValueNet``; and the
metadata names the DEV declaration (``dev_screen``) the loader requires. The output stem is
``checkpoints/value_tiles_dev_<arm>``, never a served ``value_tiles_va_*`` stem, and an export whose bytes equal a
release npz is refused. Weights stay local; only the printed digests are bound into the declaration's ``artifact``
pin (before any game of that arm), and the meta may be committed.

An OH1 arm (``dev_value_arms.OH1_ARMS``) has no self-screen: its ``dev_screen`` is ``value-oh1`` and its digests are
bound into the ``arm_pins`` of the OpenHex arena declarations that select it.

    uv run --with torch python scripts/export_t12_dev.py --arm t12a --pt ~/catan-rank/runs/value-t12-v1/t12a.pt
    uv run --with torch python scripts/export_t12_dev.py --arm oh1a --pt ~/catan-receipts/oh1-models/oh1a.pt \
        --source-run 'runs/value-oh1-v1 (ultra)'
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

from artifact_guard import publish, refuse_existing  # noqa: E402
import export_tiles_npz as ex  # noqa: E402



def check_checkpoint(ckpt, arm, declaration):
    """Refuse anything but a full T12 or OH1 checkpoint of ``arm`` at the served width."""
    import arch_bakeoff as ab
    from catan_ai.dev_value_arms import DEV_ARMS, arm_source
    if ckpt.get('arm') != 'tiles' or ckpt.get('smoke') or ckpt.get('value_arm') != arm:
        raise ValueError(f'not a full (non-smoke) tiles checkpoint of {arm}')
    source, dev_screen = arm_source(arm)
    spec = json.loads(source.read_text())
    if arm not in spec['arms']:
        raise ValueError(f'{arm} is not a {spec["name"]} arm')
    defaults = {'d': ab.TILES_D, 'heads': ab.TILES_HEADS, 'mlp': ab.TILES_MLP, 'dropout': ab.TILES_DROPOUT}
    size = ckpt.get('size') or {}
    if set(size) - {'layers', *defaults} or any(size[k] != v for k, v in defaults.items() if k in size):
        raise ValueError(f'tiles size {size} differs from the served width; only the depth may change')
    grow = spec['arms'][arm].get('grow', 0)
    if size.get('layers', ab.TILES_LAYERS) != ab.TILES_LAYERS + grow:
        raise ValueError(f'{arm}: {size.get("layers", ab.TILES_LAYERS)} layers, declared {ab.TILES_LAYERS + grow}')
    reference = spec['reference']['pt_sha256'] if spec['arms'][arm].get('init_from') == 'reference' else None
    if ckpt.get('init_from_sha256') != reference:
        raise ValueError(f'{arm}: init_from_sha256 {ckpt.get("init_from_sha256")}, declared {reference}')
    if grow and not ckpt.get('step0_parity'):
        raise ValueError(f'{arm}: grown checkpoint without its step-zero parity evidence')
    if arm not in DEV_ARMS:   # OH1: pinned in its arena declarations; the export names the offline experiment
        if declaration is not None:
            raise ValueError(f'{arm} has no self-screen declaration; its dev_screen is {dev_screen}')
        return dev_screen
    config = json.loads(Path(declaration).read_text())
    if config.get('artifact', {}).get('arm') != arm:
        raise ValueError(f'{declaration} is not the DEV declaration of {arm}')
    return config['name']


def load_torch_net(torch, ckpt):
    import arch_bakeoff as ab
    if 'phase_vec' in ckpt['state']:
        raise ValueError('T12 and OH1 arms have no phase vector')
    net = ab.make_net(torch, 'tiles', ab.layout(), size=ckpt.get('size'))
    net.load_state_dict(ckpt['state'])
    net.eval()
    return net


def validate(stem):
    from catan_ai.dev_value_arms import DevTilesValueNet
    return DevTilesValueNet(stem).parity_max_abs_diff


def main(argv=None):
    import torch
    from catan_ai.dev_value_arms import DEV_ARMS, KNOWN_ARMS, checkpoint_stem, declaration_path
    from catan_ai.value_arms_serving import RELEASE_NPZ
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=KNOWN_ARMS, required=True)
    parser.add_argument('--pt', type=Path, required=True)
    parser.add_argument('--stem', type=Path, help='output stem (default checkpoints/value_tiles_dev_<arm>)')
    parser.add_argument('--declaration', type=Path, help='T12 only; default experiments/t12-self-screen-<arm>.json')
    parser.add_argument('--source-run', default='runs/value-t12-v1 (ultra)')
    args = parser.parse_args(argv)
    stem = args.stem or checkpoint_stem(args.arm)
    if Path(stem).name.startswith('value_tiles_va_'):
        parser.error('a DEV export never takes a served value_tiles_va_* stem')
    npz, meta_path = Path(f'{stem}.npz'), Path(f'{stem}.meta.json')
    refuse_existing(npz, meta_path)
    ckpt = torch.load(args.pt, map_location='cpu', weights_only=False)
    declaration = check_checkpoint(ckpt, args.arm, args.declaration or (declaration_path(args.arm)
                                                                        if args.arm in DEV_ARMS else None))
    net = load_torch_net(torch, ckpt)
    mean, sd = ckpt['mean'].numpy().astype(np.float32), ckpt['sd'].numpy().astype(np.float32)
    arrays = {'mean': mean, 'sd': sd}
    for k, v in ckpt['state'].items():
        arrays[k if k in ('tidx', 'types') else f'w:{k}'] = (v.numpy().astype(np.int64) if k in ('tidx', 'types')
                                                              else v.numpy().astype(np.float32))
    probe = ex.probe_rows(mean.astype(np.float64), sd.astype(np.float64))
    arrays['parity_x'] = probe
    arrays['parity_logit'] = ex.torch_logits(torch, net, ckpt, probe)
    layers = 1 + max(int(k.split('.')[2]) for k in ckpt['state'] if k.startswith('encoder.layers.'))
    npz.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.export-t12-', dir=npz.parent))
    try:
        staged_npz, staged_meta = staging / npz.name, staging / meta_path.name
        meta, diff = ex.stage(torch, ckpt, arrays, probe, args.pt, staged_npz, staged_meta, args.source_run,
                              validator=validate,
                              extra={'dev_screen': declaration, 'layers': layers, 'size': ckpt.get('size'),
                                     'step0_parity': ckpt.get('step0_parity')})
        if meta['npz_sha256'] in RELEASE_NPZ.values():
            raise ValueError('export equals a release npz; a DEV arm must be distinct bytes')
        refuse_existing(npz, meta_path)
        publish(npz, lambda tmp: shutil.copyfile(staged_npz, tmp))
        publish(meta_path, lambda tmp: shutil.copyfile(staged_meta, tmp))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    binding = {'arm': args.arm, 'pt_sha256': meta['pt_sha256'], 'npz_sha256': meta['npz_sha256']}
    print(json.dumps({'npz': str(npz), 'layers': layers, 'probe_rows': len(probe), 'parity_max_abs_diff': diff,
                      'artifact_binding': binding}))
    return binding


if __name__ == '__main__':
    main()
