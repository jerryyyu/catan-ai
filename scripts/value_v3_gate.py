"""Offline gate of an encoder-v3 value arm against its matched encoder-v2 control (experiments/value-t16v3.json).

Both arms train under one declaration on the same games and rows (the v3 roots are re-encodes of the v2 roots,
row for row: ``value_rows_v3.py``), with one recipe; only the encoder differs. On each gated test root the v3 test
shard rows and their v2 twin's rows must hold the same games and labels in the same order; the v3 net scores the
v3 rows, the control scores the v2 rows, and ``value_arms_gate.paired_auc`` (game-clustered bootstrap, 1,000
resamples, seed 31, one-sided 1st percentile) pairs them. Checks:

* ``<root>_noninferior`` for every ``gate.tests`` root: lower bound of AUC(v3) - AUC(control) > its bar;
* ``<gain_root>_gain``: the point difference on ``gate.gain.root`` > ``gate.gain.point_gt``.

``gate.reported_tests`` (the catanrl corpus test) are scored the same way and reported, never gated. A smoke run
(``--max-rows``) never passes.

    value_v3_gate.py --config experiments/value-t16v3.json --runs runs --out runs/value-t16v3-v1/t16v3-gate.json

``--candidate-run RUN`` (the learning loop's gate_value stage, #532) is ``value_stream_gate.py``: the run dir's
streamed checkpoint against the declaration's pinned init net on every test row of the gated roots.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts import arch_bakeoff as ab
from scripts.train_value_v2 import shards
from scripts import value_arms as va
from scripts.value_arms_gate import BOOT_SEED, PCT, RESAMPLES, paired_auc


def load_arm(torch, cfg, arm, runs, smoke):
    path = Path(runs) / cfg['out_dir'] / f'{arm}.pt'
    saved = torch.load(path, weights_only=False, map_location='cpu')
    if saved.get('value_arm') != arm or saved['config'] != cfg or (saved.get('smoke') and not smoke):
        raise ValueError(f'{path} is not a full {arm} checkpoint trained under this declaration')
    va.check_training(cfg, arm, saved, runs)
    _, spec = va.arm_spec(cfg, arm)
    if va.encoder_of(spec) == 'v3':
        from scripts import tiles_v3
        net = tiles_v3.make_net_v3(torch, size=saved.get('size'))
    else:
        net = ab.make_net(torch, 'tiles', ab.layout(), size=saved.get('size'))
    net.load_state_dict(saved['state'])
    return net, saved, va.sha256(path)


def verdict(gate, parts):
    checks = {f'{root}_noninferior': None if root not in parts else bool(parts[root]['lcb_1pct'] > bar['lcb_gt'])
              for root, bar in gate['tests'].items()}
    gain = gate['gain']
    part = parts.get(gain['root'])
    checks[f'{gain["root"]}_gain'] = None if part is None else bool(part['diff'] > gain['point_gt'])
    return checks, (None if None in checks.values() else all(checks.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only')
    parser.add_argument('--candidate-run', type=Path, default=None,
                        help='learning loop: gate this value_arms --stream run dir against the declaration\'s init '
                             'net, streaming test rows (scripts/value_stream_gate.py; takes --max-shards, not --max-rows)')
    parser.add_argument('--max-shards', type=int, default=None, help='--candidate-run smoke only')
    args = parser.parse_args(argv)
    if args.candidate_run is not None:
        from scripts import value_stream_gate
        return value_stream_gate.main(argv)
    import torch   # after parsing: --help needs no torch (the loop's prerequisite check)
    cfg = json.loads(args.config.read_text())
    gate, smoke = cfg['gate'], bool(args.max_rows)
    device = ab.device_of(torch, args.device)
    nets = {}
    for role in ('candidate', 'control'):
        net, saved, digest = load_arm(torch, cfg, gate[role], args.runs, smoke)
        nets[role] = (net.to(device), saved, digest)
    parts, reported = {}, {}
    for root, spec in {**gate['tests'], **gate.get('reported_tests', {})}.items():
        paths = va.check_roots(cfg, args.runs, [root, spec['twin']])
        (p3, split), (p2, _) = paths[root], paths[spec['twin']]
        t3, t2 = (ab.subsample(shards(p, 'test'), args.max_rows, 0) for p in (p3, p2))
        if not (np.array_equal(t3['game'], t2['game']) and np.array_equal(t3['y'], t2['y'])):
            raise ValueError(f'{root}: v3 test rows are not the v2 twin\'s rows')
        lo, n = split['test']
        if t3['game'].min() < lo or t3['game'].max() >= lo + n:
            raise ValueError(f'{root}: test rows outside the declared test split')
        rows = np.arange(len(t3['y']))
        preds = {}
        for role, x in (('candidate', t3['x']), ('control', t2['x'])):
            net, saved, _ = nets[role]
            preds[role] = ab.score(torch, net, 'tiles', x, rows, saved['mean'].to(device), saved['sd'].to(device), device)[0]
        part = {**paired_auc(preds['candidate'], preds['control'], t3['y'].astype(np.float64), t3['game']),
                'v3_identity': t3['identity'], 'v2_identity': t2['identity']}
        (parts if root in gate['tests'] else reported)[root] = part
    checks, passed = verdict(gate, parts)
    out = {'declaration_sha256': va.sha256(args.config), 'script_sha256': va.sha256(__file__),
           'candidate': {'arm': gate['candidate'], 'model_sha256': nets['candidate'][2]},
           'control': {'arm': gate['control'], 'model_sha256': nets['control'][2]},
           'parts': parts, 'reported_parts': reported, 'checks': checks, 'pass': None if smoke else passed,
           'smoke': smoke, 'bar': {**gate, 'resamples': RESAMPLES, 'seed': BOOT_SEED, 'lower_percentile': PCT},
           'device': str(device), 'provenance': va.provenance()}
    with args.out.open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({'checks': checks, 'pass': out['pass']}, indent=1))
    return None


if __name__ == '__main__':
    main()
