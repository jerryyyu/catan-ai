"""Offline gate for one value-arms arm (experiments/value-arms.json ``gate``).

Every arm, against the served reference on the same rows (game-clustered bootstrap, 1,000 resamples, seed 31,
one-sided 1st-percentile bound = Bonferroni over 5 arms at .05):

1. original test (value-v2-100k test split): AUC(new) - AUC(ref) lower bound > -0.005;
2. on-policy test (value-v2-tiles test split): lower bound > -0.005;
3. cross-eval on runs/pv2-test-v2: new pick - served >= reference pick - served - 0.002, new receipt eligible,
   both receipts bound to this tree's cross_eval_arch.py, their models and the recomputed corpus;
4. t7/t8/t9: on-policy lower bound > 0;  s1/s2: city_ranked_above_end_by_model <= 0.80.

Reported: AUC, log loss, ECE10 per test set; the end-now diagnostic on endnow-v1 test rows when that root is
complete. Anything missing leaves ``pass`` null; a smoke run never passes.

Optional ``gate`` keys (value-t15c.json): ``reported_tests`` names test roots scored against the reference and
reported, never gated; ``control`` = {``arm``, ``declaration``, ``tests``: {root: bar}} also pairs the arm against
a matched control arm's full checkpoint (``runs/<its out_dir>/<arm>.pt``, trained under that declaration, its
training roots checked as here) on each named test root, each a ``control_<root>_auc`` check (lower bound > bar).
``compare`` = {``arm``, ``declaration``, ``tests``: [root], ``receipt``} (value-t17w.json) pairs the arm against
another arm's full checkpoint on the same rows, reported only and never a check; while that checkpoint does not
exist the receipt records ``compare: {status: pending}``. ``forgetting`` = {``arm``, ``declaration``, ``pt_sha256``,
``tests``: {root: bar}} (value-t18.json) pairs the arm against its pinned init arm the same way as ``control``, each a
``forgetting_<root>_auc`` check. ``subsets`` = {``id_lists``: {name: {declaration, path, count, sha256}}, ``roots``:
{root: {subset: {label, exclude: [id list]}}}} reports a test root again on game subsets (each test game kept unless
its id is in an excluded list) against the reference, the control and the forgetting arm; reported only, never a check. A warm-started arm (``init_from``) must record the
declaration's pinned init sha256 (``init_from_sha256``) or the gate refuses it.

    value_arms_gate.py --arm t9 --runs runs --xeval runs/value-arms-v1/t9-xeval.json \\
        --reference-xeval runs/value-arms-v1/reference-xeval.json --pv2-data runs/pv2-test-v2 --out runs/value-arms-v1/t9-gate.json
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_bakeoff as ab  # noqa: E402
from tiles_onpolicy_gate import bind_xeval  # noqa: E402
from train_value_v2 import shards  # noqa: E402
import value_arms as va  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
XEVAL_SCRIPT = Path(__file__).resolve().parent / 'cross_eval_arch.py'
PV2_DATA_CONFIG = ROOT / 'experiments' / 'pv2-test-v2-data.json'
RESAMPLES, BOOT_SEED, PCT = 1000, 31, .01


def _auc_with_multiplicity(rank, size, positive, negative, total_pos, total_neg):
    """Mann-Whitney AUC on resampled rows, with half credit for each tied pair."""
    if not total_pos or not total_neg:
        return None
    pos = np.bincount(rank[0], weights=positive, minlength=size)
    neg = np.bincount(rank[1], weights=negative, minlength=size)
    concordant = (pos * (np.cumsum(neg) - neg / 2)).sum()
    return float(concordant / (total_pos * total_neg))


def paired_auc(p_new, p_ref, y, games, pct=PCT, seed=BOOT_SEED):
    ids, game_index = np.unique(games, return_inverse=True)
    game_index = game_index.ravel()
    game_slots = range(len(ids))
    positive = np.asarray(y) > 0
    negative = ~positive

    # Score order is invariant across the bootstrap. Count sampled copies of
    # each tied score instead of concatenating and sorting duplicate rows.
    tables = []
    for scores in (p_new, p_ref):
        unique, rank = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
        rank = rank.ravel()
        tables.append(((rank[positive], rank[negative]), len(unique)))

    rng = random.Random(seed)
    diffs = []
    for _ in range(RESAMPLES):
        counts = np.bincount([rng.choice(game_slots) for _ in game_slots], minlength=len(ids))
        weights = counts[game_index]
        pos_weights, neg_weights = weights[positive], weights[negative]
        total_pos, total_neg = int(pos_weights.sum()), int(neg_weights.sum())
        aucs = [_auc_with_multiplicity(rank, size, pos_weights, neg_weights, total_pos, total_neg)
                for rank, size in tables]
        diffs.append(aucs[0] - aucs[1])
    diffs.sort()
    a_new, a_ref = ab.fast_auc(p_new, y), ab.fast_auc(p_ref, y)
    return {'auc_new': a_new, 'auc_ref': a_ref, 'diff': a_new - a_ref, 'lcb_1pct': diffs[int(PCT * RESAMPLES)], 'lcb': diffs[int(pct * RESAMPLES)], 'lcb_pct': pct,
            'log_loss_new': ab.log_loss(p_new, y), 'log_loss_ref': ab.log_loss(p_ref, y),
            'ece10_new': ab.ece(p_new, y), 'ece10_ref': ab.ece(p_ref, y), 'rows': len(y), 'games': len(ids)}


def test_bars(gate):
    """{test root: AUC-difference lower-bound bar}; value-arms.json gates the original and on-policy tests."""
    allb = gate['all_arms']
    return gate.get('tests') or {'original': allb['original_test_lcb_gt'], 'onpolicy': allb['onpolicy_test_lcb_gt']}


def verdict(arm, gate, parts, xe, xr, binding):
    """{check: True/False/None} and the arm's pass (None when anything is missing)."""
    allb = gate['all_arms']
    checks = {f'{root}_auc': None if root not in parts else bool(parts[root]['lcb_1pct'] > bar)
              for root, bar in test_bars(gate).items()}
    for key in ('control', 'forgetting'):
        for root, bar in (gate.get(key) or {}).get('tests', {}).items():
            part = (parts.get(key) or {}).get(root)
            checks[f'{key}_{root}_auc'] = None if part is None else bool(part['lcb_1pct'] > bar)
    ok = not binding and xe is not None and xr is not None
    checks['xeval'] = bool(xe['eligible_for_next_gate'] and xe['pick_minus_served'] >= xr['pick_minus_served'] - allb['xeval_margin']) if ok else None
    cap = gate['capacity_arms']
    if arm in cap['arms']:
        root = cap.get('gain_root', 'onpolicy')
        bar = cap.get('gain_lcb_gt', cap.get('onpolicy_test_diff_lcb_gt'))
        checks[f'{root}_gain'] = None if root not in parts else bool(parts[root]['lcb_1pct'] > bar)
    elif arm in gate.get('support_arms', {'arms': []})['arms']:
        rate = xe.get('city_ranked_above_end_by_model') if ok else None
        checks['city_over_end'] = None if rate is None else bool(rate <= gate['support_arms']['city_ranked_above_end_max'])
    else:
        raise ValueError(f'arm {arm} has no gate class')
    return checks, (None if None in checks.values() else all(checks.values()))


def parity_check(cfg, arm, saved):
    """A grow arm passes only with its recorded step-zero parity, made under this declaration's check."""
    if not cfg['arms'].get(arm, {}).get('grow'):
        return None
    ev, decl = saved.get('step0_parity'), cfg.get('step0_parity') or {}
    return bool(ev and ev.get('pass') and all(ev.get(k) == decl.get(k) for k in ('root', 'split', 'rows', 'tolerance'))
                and ev.get('reference_pt_sha256') == cfg['reference']['pt_sha256']
                and isinstance(ev.get('max_abs_logit_error'), (int, float)) and math.isfinite(ev['max_abs_logit_error'])
                and ev['max_abs_logit_error'] <= decl['tolerance'])


def load_control(torch, gate, runs):
    """(declaration, checkpoint) of the matched control arm, or None; refuses anything but its full checkpoint."""
    return load_arm(torch, gate.get('control'), runs, 'gate.control')


def load_forgetting(torch, gate, runs):
    """(declaration, checkpoint, sha256) of the pinned init arm the forgetting check pairs against, or None."""
    return load_arm(torch, gate.get('forgetting'), runs, 'gate.forgetting')


def id_list(spec):
    """One declared game-id list (``declaration`` file, key ``path``), refused unless its count and its sha256 (of the
    sorted ids joined by newlines, the openhex_replay_native_rows.text_sha256 form) match the declaration."""
    import hashlib
    node = json.loads((ROOT / 'experiments' / spec['declaration']).read_text())
    for key in spec['path']:
        node = node[key]
    ids = sorted(node)
    digest = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    if len(ids) != spec['count'] or len(set(ids)) != len(ids) or digest != spec['sha256']:
        raise ValueError(f'{spec["declaration"]} {"/".join(spec["path"])} differs from its pinned count or sha256')
    return set(ids)


def declared_test_ids(root):
    """{game index: game id} of a ``declaration_root`` root's test split, from its pinned data declaration: the
    declared test id list, in order, must hash to the block's ``test_ids_sha256`` (which check_roots binds to the
    sealed DONE.json) and have exactly ``split.test[1]`` distinct ids; index ``split.test[0] + i`` is id ``i``."""
    import hashlib
    decl = json.loads((ROOT / 'experiments' / root['declaration']).read_text())
    block = decl['roots'][root['declaration_root']]
    ids = block['game_ids']['test']
    lo, n = block['split']['test']
    if (hashlib.sha256('\n'.join(ids).encode()).hexdigest() != block['test_ids_sha256'] or len(ids) != n
            or len(set(ids)) != n):
        raise ValueError(f'{root["declaration"]} {root["declaration_root"]}: test ids differ from test_ids_sha256 or split')
    return {lo + i: g for i, g in enumerate(ids)}


def sidecar_game_ids(path):
    """{game index: game id} from the test sidecars of a shard root that records ``game_ids``; refuses an index that
    two sidecars both name."""
    out = {}
    for meta in sorted(Path(path).glob('test-*.json')):
        for k, v in json.loads(meta.read_text())['game_ids'].items():
            if int(k) in out:
                raise ValueError(f'{path}: test game index {k} appears in more than one sidecar')
            out[int(k)] = v
    if not out:
        raise ValueError(f'{path}: test sidecars record no game_ids')
    return out


def subset_masks(subsets, root, path, games, root_cfg):
    """{subset: (label, row mask, declared test games kept)} for one test root. Game identity comes from the pinned
    declaration (``declared_test_ids``), never from the sidecars alone: the sidecar index->id map must equal it
    exactly (Codex HOLD @953b477: swapped sidecar ids moved a GoodSettler fidelity game into a clean subset)."""
    decl = (subsets or {}).get('roots', {}).get(root)
    if not decl:
        return {}
    lists = {name: id_list(spec) for name, spec in subsets['id_lists'].items()}
    ids = declared_test_ids(root_cfg)
    if sidecar_game_ids(path) != ids:
        raise ValueError(f'{root}: test sidecar game ids differ from the pinned declaration')
    if not set(np.unique(games).tolist()) <= set(ids):
        raise ValueError(f'{root}: test rows of games the declaration does not name')
    out = {}
    for name, spec in decl.items():
        drop = set().union(*(lists[e] for e in spec['exclude']))
        keep = {g for g, i in ids.items() if i not in drop}
        out[name] = (spec['label'], np.isin(games, sorted(keep)), len(keep))
    return out


def load_compare(torch, gate, runs):
    """(declaration, checkpoint, sha256) of the descriptive comparison arm; None when undeclared or not yet trained."""
    compare = gate.get('compare')
    if not compare:
        return None
    ccfg = json.loads((ROOT / 'experiments' / compare['declaration']).read_text())
    if not (Path(runs) / ccfg.get('out_dir', 'value-arms-v1') / f'{compare["arm"]}.pt').exists():
        return None
    return load_arm(torch, compare, runs, 'gate.compare')


def load_arm(torch, control, runs, label):
    if not control:
        return None
    ccfg = json.loads((ROOT / 'experiments' / control['declaration']).read_text())
    va.arm_spec(ccfg, control['arm'])
    path = Path(runs) / ccfg.get('out_dir', 'value-arms-v1') / f'{control["arm"]}.pt'
    if control.get('pt_sha256') and va.sha256(path) != control['pt_sha256']:
        raise ValueError(f'{path} differs from the pinned {label[5:]} checkpoint ({label}.pt_sha256)')
    saved = torch.load(path, weights_only=False, map_location='cpu')
    if saved.get('value_arm') != control['arm'] or saved['config'] != ccfg or saved.get('smoke'):
        raise ValueError(f'{path} is not a full {control["arm"]} checkpoint trained under {control["declaration"]}')
    va.check_training(ccfg, control['arm'], saved, runs)
    return ccfg, saved, va.sha256(path)


def compare_receipt(gate, runs, compare, parts):
    """The descriptive comparison block: pending until the compare arm's checkpoint exists; never a check."""
    decl = gate.get('compare')
    if not decl:
        return None
    if not compare:
        return {'arm': decl['arm'], 'status': 'pending', 'note': 'checkpoint absent when this gate ran'}
    ccfg = compare[0]
    receipt = Path(runs) / ccfg.get('out_dir', 'value-arms-v1') / decl.get('receipt', f'{decl["arm"]}-gate.json')
    theirs = json.loads(receipt.read_text()) if receipt.exists() else None
    return {'arm': decl['arm'], 'status': 'compared', 'sha256': compare[2], 'parts': parts,
            'gate_receipt': theirs and {'sha256': va.sha256(receipt), 'pass': theirs.get('pass'),
                                        'model_sha256': theirs.get('model_sha256')}}


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=va.DECL)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--model', type=Path, help='default: runs/value-arms-v1/<arm>.pt')
    for name in ('xeval', 'reference-xeval', 'pv2-data'):
        parser.add_argument(f'--{name}', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    _, spec = va.arm_spec(cfg, args.arm)
    gate = cfg['gate']
    smoke = bool(args.max_rows)
    model = args.model or args.runs / cfg.get('out_dir', 'value-arms-v1') / f'{args.arm}.pt'
    new = torch.load(model, weights_only=False, map_location='cpu')
    if new.get('value_arm') != args.arm or new['config'] != cfg or (new.get('smoke') and not smoke):
        raise ValueError(f'{model} is not a full {args.arm} checkpoint trained under this declaration')
    if spec.get('init_from') and new.get('init_from_sha256') != va.init_sha256(cfg, spec):
        raise ValueError(f'{model}: init_from_sha256 {new.get("init_from_sha256")} is not the declared init')
    ref_path = args.runs / cfg['reference']['pt']
    if va.sha256(ref_path) != cfg['reference']['pt_sha256']:
        raise ValueError('reference is not the served checkpoint')
    ref = torch.load(ref_path, weights_only=False, map_location='cpu')
    device = ab.device_of(torch, args.device)
    control = load_control(torch, gate, args.runs)
    compare = load_compare(torch, gate, args.runs)
    forgetting = load_forgetting(torch, gate, args.runs)
    nets = {}
    for name, saved in ((('new', new), ('ref', ref)) + ((('control', control[1]),) if control else ())
                        + ((('compare', compare[1]),) if compare else ())
                        + ((('forgetting', forgetting[1]),) if forgetting else ())):
        net = ab.make_net(torch, 'tiles', ab.layout(), size=saved.get('size'), phase='phase_vec' in saved['state'])
        net.load_state_dict(saved['state'])
        nets[name] = (net.to(device), saved)
    va.check_training(cfg, args.arm, new, args.runs)  # every training root, exactly (Codex HOLD @e19e5a1)
    control_tests = list((gate.get('control') or {}).get('tests', {}))
    reported = list(gate.get('reported_tests', []))
    compare_tests = list((gate.get('compare') or {}).get('tests', []))
    forgetting_tests = list((gate.get('forgetting') or {}).get('tests', {}))
    roots = va.check_roots(cfg, args.runs, list(dict.fromkeys([*test_bars(gate), *control_tests, *reported,
                                                               *compare_tests, *forgetting_tests])))
    if 'endnow' in cfg['roots'] and (args.runs / cfg['roots']['endnow']['shards'] / 'DONE.json').exists():
        roots.update(va.check_roots(cfg, args.runs, ['endnow']))  # end-now diagnostic, reported once complete
    parts, control_parts, compare_parts, forgetting_parts, subset_parts = {}, {}, {}, {}, {}
    for label, (path, split) in roots.items():
        test = ab.subsample(shards(path, 'test'), args.max_rows, 0)
        lo, n = split['test']
        if test['game'].min() < lo or test['game'].max() >= lo + n:
            raise ValueError(f'{label}: test rows outside the declared test split')
        rows = np.arange(len(test['y']))
        preds = {k: ab.score(torch, net, 'tiles', test['x'], rows, s['mean'].to(device), s['sd'].to(device), device)[0]
                 for k, (net, s) in nets.items()}
        parts[label] = {**paired_auc(preds['new'], preds['ref'], test['y'].astype(np.float64), test['game']),
                        'test_identity': test['identity'], 'test_arrays_sha256': test['arrays_sha256']}
        if control and label in control_tests + reported:
            control_parts[label] = paired_auc(preds['new'], preds['control'], test['y'].astype(np.float64), test['game'])
        if compare and label in compare_tests:
            compare_parts[label] = paired_auc(preds['new'], preds['compare'], test['y'].astype(np.float64), test['game'])
        if forgetting and label in forgetting_tests:
            forgetting_parts[label] = paired_auc(preds['new'], preds['forgetting'], test['y'].astype(np.float64),
                                                 test['game'])
        for name, (text, mask, declared) in subset_masks(gate.get('subsets'), label, path, test['game'],
                                                                  cfg['roots'][label]).items():
            y_s, g_s = test['y'][mask].astype(np.float64), test['game'][mask]
            subset_parts.setdefault(label, {})[name] = {
                'label': text, 'declared_games': declared,
                **{f'vs_{k}': paired_auc(preds['new'][mask], preds[k][mask], y_s, g_s) for k in preds if k != 'new'}}
    diagnostic = parts.pop('endnow', None)
    corpus = None
    if args.pv2_data is not None:
        from tiles_margin import pv2_corpus
        corpus = pv2_corpus(args.pv2_data, PV2_DATA_CONFIG)
    xe = json.loads(args.xeval.read_text()) if args.xeval and args.xeval.exists() else None
    xr = json.loads(args.reference_xeval.read_text()) if args.reference_xeval and args.reference_xeval.exists() else None
    script = va.sha256(XEVAL_SCRIPT)
    binding = [f'new: {p}' for p in bind_xeval(xe, va.sha256(model), script, corpus)] + \
              [f'reference: {p}' for p in bind_xeval(xr, cfg['reference']['pt_sha256'], script, corpus)]
    reported_parts = {label: parts.pop(label) for label in dict.fromkeys([*reported, *compare_tests])
                      if label in parts and label not in test_bars(gate)}
    if control:
        parts['control'] = control_parts
    if forgetting:
        parts['forgetting'] = forgetting_parts
    checks, passed = verdict(args.arm, gate, parts, xe, xr, binding)
    parity = parity_check(cfg, args.arm, new)
    if parity is not None:
        checks['step0_parity'] = parity
        passed = None if passed is None else (passed and parity)
    if smoke:
        passed = None
    out = {'arm': args.arm, 'declaration_sha256': va.sha256(args.config), 'script_sha256': va.sha256(__file__),
           'model_sha256': va.sha256(model), 'reference_sha256': cfg['reference']['pt_sha256'], 'parts': parts,
           'endnow_diagnostic': diagnostic, 'reported_parts': reported_parts,
           'control_sha256': control and control[2], 'compare': compare_receipt(gate, args.runs, compare, compare_parts),
           'init_from_sha256': new.get('init_from_sha256'), 'forgetting_sha256': forgetting and forgetting[2],
           'subset_parts': subset_parts, 'checks': checks, 'pass': passed, 'smoke': smoke,
           'xeval': xe and {k: xe.get(k) for k in ('pick_minus_served', 'pick_minus_served_lcb95', 'eligible_for_next_gate',
                                                   'city_ranked_above_end_by_model')},
           'reference_xeval': xr and {k: xr.get(k) for k in ('pick_minus_served', 'city_ranked_above_end_by_model')},
           'xeval_binding_problems': binding, 'pv2_corpus_sha256': corpus, 'params': new.get('params'),
           'bar': {**gate, 'resamples': RESAMPLES, 'seed': BOOT_SEED, 'lower_percentile': PCT}, 'device': str(device),
           'train_roots': new['train'], 'model_provenance': new.get('provenance'), 'provenance': va.provenance()}
    with args.out.open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({'arm': args.arm, 'checks': checks, 'pass': passed}, indent=1))


if __name__ == '__main__':
    main()
