"""Offline gate for one P1OH arm (experiments/placement-oh.json ``gate``): the P1 placement value net fine-tuned on
OpenHex setup settlements, against P1 itself on the same rows.

Every arm vs the reference P1 (``cfg['reference']``: the gate-scored P1 .pt whose export is the released
``value_tiles_va_p1`` npz, ``RELEASE_NPZ['p1']``), game-clustered bootstrap (1,000 resamples, seed 31), one-sided
1st-percentile lower bound of AUC(new) - AUC(P1):

1. ``openhex_setup`` test (the 304 held-out openhex-rows-v1 games): lower bound > 0 (gain);
2. ``setupfork`` test (counterfactual setup afterstates with true labels, P1's own reported setup test): > -0.01;
3. ``setup_onpolicy`` test (natural setup afterstates of the served self-play, a P1 training root's test split): > -0.01.

Reported: log loss and ECE10 per test, OpenHex setup AUC by setup round, and (``--placetest``) P1's placement metric
(placement_value_gate.placement_metric on placement-test-served-v1) for the arm and for P1. Anything missing leaves
``pass`` null; a smoke run never passes.

    placement_oh_gate.py --arm p1oh_a --runs runs --placetest runs/placement-test-served-v1 --out runs/placement-oh-v1/p1oh_a-gate.json
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

DECL = ROOT / 'experiments' / 'placement-oh.json'
P1_META = ROOT / 'checkpoints' / 'value_tiles_va_p1.meta.json'
GAIN_ROOT = 'openhex_setup'


def check_reference(cfg, meta_path=P1_META):
    """The declared reference must be P1: the .pt the placement-value gate scored, exported as the released npz."""
    from catan_ai.value_arms_serving import PLACEMENT_ARMS, RELEASE_NPZ
    meta = json.loads(Path(meta_path).read_text())
    ref = cfg['reference']
    if not (ref['pt_sha256'] == meta['pt_sha256'] == PLACEMENT_ARMS['p1']
            and ref.get('npz_sha256') == meta['npz_sha256'] == RELEASE_NPZ['p1']):
        raise ValueError('placement-oh reference is not the served P1 placement value net')
    return ref


def verdict(gate, parts, smoke=False):
    """{check: True/False/None}, pass. ``parts[root]['lcb_1pct']`` is the AUC-difference bound vs P1."""
    checks = {}
    for root, bar in gate['tests'].items():
        name = f'{root}_gain' if root == GAIN_ROOT else f'{root}_noninferior'
        checks[name] = None if root not in parts else bool(parts[root]['lcb_1pct'] > bar)
    passed = None if smoke or None in checks.values() else all(checks.values())
    return checks, passed


def select_arm(results):
    """Among passing arms, the higher OpenHex setup test AUC point; ties to p1oh_a (anti-forgetting)."""
    ok = [(r['parts'][GAIN_ROOT]['auc_new'], r['arm'] == 'p1oh_a', r['arm']) for r in results if r.get('pass')]
    return max(ok)[2] if ok else None


def by_round(np, ab, p_new, p_ref, y, setup_round):
    """OpenHex setup AUC of each net on first- and second-round settlements (the shards' ``setup_round``)."""
    out = {}
    for name, mask in (('first_round', setup_round == 1), ('second_round', setup_round == 2)):
        out[name] = {'rows': int(mask.sum()), 'auc_new': ab.fast_auc(p_new[mask], y[mask]),
                     'auc_ref': ab.fast_auc(p_ref[mask], y[mask])}
    return out


def main(argv=None):
    import numpy as np
    import torch
    import arch_bakeoff as ab
    from train_value_v2 import shards
    import value_arms as va
    from value_arms_gate import paired_auc
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DECL)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--placetest', type=Path, help='reported only: placement-test-served-v1')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    va.arm_spec(cfg, args.arm)
    gate, smoke = cfg['gate'], bool(args.max_rows)
    ref_decl = check_reference(cfg)
    model = args.model or args.runs / cfg['out_dir'] / f'{args.arm}.pt'
    new = torch.load(model, weights_only=False, map_location='cpu')
    if new.get('value_arm') != args.arm or new['config'] != cfg or (new.get('smoke') and not smoke):
        raise ValueError(f'{model} is not a full {args.arm} checkpoint trained under this declaration')
    if new.get('init_from_sha256') != ref_decl['pt_sha256']:
        raise ValueError(f'{model} was not warm-started from P1')
    ref_path = args.runs / ref_decl['pt']
    if va.sha256(ref_path) != ref_decl['pt_sha256']:
        raise ValueError(f'{ref_path} is not the declared P1 checkpoint')
    ref = torch.load(ref_path, weights_only=False, map_location='cpu')
    device = ab.device_of(torch, args.device)
    nets = {}
    for name, saved in (('new', new), ('ref', ref)):
        net = ab.make_net(torch, 'tiles', ab.layout(), size=saved.get('size'), phase='phase_vec' in saved['state'])
        net.load_state_dict(saved['state'])
        nets[name] = (net.to(device).eval(), saved)
    va.check_training(cfg, args.arm, new, args.runs)
    parts, rounds = {}, None
    for label, (path, split) in va.check_roots(cfg, args.runs, list(gate['tests'])).items():
        extra = ('setup_round',) if label == GAIN_ROOT else ()
        test = ab.subsample(shards(path, 'test', extra), args.max_rows, 0)
        lo, n = split['test']
        if test['game'].min() < lo or test['game'].max() >= lo + n:
            raise ValueError(f'{label}: test rows outside the declared test split')
        rows = np.arange(len(test['y']))
        preds = {k: ab.score(torch, net, 'tiles', test['x'], rows, s['mean'].to(device), s['sd'].to(device), device)[0]
                 for k, (net, s) in nets.items()}
        y = test['y'].astype(np.float64)
        parts[label] = {**paired_auc(preds['new'], preds['ref'], y, test['game']),
                        'test_identity': test['identity'], 'test_arrays_sha256': test['arrays_sha256']}
        if label == GAIN_ROOT:
            rounds = by_round(np, ab, preds['new'], preds['ref'], y, np.asarray(test['setup_round']))
    placement = None
    if args.placetest is not None:
        from placement_value_gate import load_placetest, placement_metric, score_decisions
        decisions, placetest_sha, truncated = load_placetest(args.placetest)
        placement = {'done_sha256': placetest_sha, 'truncated_playouts': truncated,
                     **{k: placement_metric(decisions, score_decisions(torch, net, s, decisions, device))
                        for k, (net, s) in nets.items()}}
    checks, passed = verdict(gate, parts, smoke)
    out = {'arm': args.arm, 'declaration_sha256': va.sha256(args.config), 'script_sha256': va.sha256(__file__),
           'model_sha256': va.sha256(model), 'reference_sha256': ref_decl['pt_sha256'], 'parts_vs_p1': parts,
           'openhex_setup_by_round': rounds, 'placement_reported': placement, 'checks': checks, 'pass': passed,
           'smoke': smoke, 'bar': {**gate, 'resamples': 1000, 'seed': 31, 'lower_percentile': .01},
           'device': str(device), 'train_roots': new['train'], 'model_provenance': new.get('provenance'),
           'provenance': va.provenance()}
    with args.out.open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({'arm': args.arm, 'checks': checks, 'pass': passed}, indent=1))


if __name__ == '__main__':
    main()
