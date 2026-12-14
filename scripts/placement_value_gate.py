"""Offline gate for placement-value P1 (experiments/placement-value.json ``gate``).

1. placement (primary), on the sealed placement-test-served root: per setup decision the model's top-scored
   candidate's playout win rate minus the served economic choice's; mean over the 400 decisions; game-clustered
   bootstrap (1,000 resamples, seed 37) 5th-percentile lower bound > 0. Eligible only with the complete declared
   inventory (50 seeds x 8 decisions, 16 distinct candidates, one served, 8 playouts each) and zero truncated
   playouts; any truncation leaves the check null (Codex HOLD @57504d3);
2. non-inferiority vs T9 on the original and on-policy end-of-turn test rows: AUC diff lower bound > -0.005.

Reported: the placement metric for T9 and the served net, the same metric on placement-data-v1's test games, the
oracle rate, top-1 agreement with the economic choice, and setupfork test rows vs T9. Anything missing leaves
``pass`` null; a smoke run never passes.

The same gate serves a later declaration that names it (experiments/p15.json): ``--arm`` picks the arm, the
declaration's ``reference.label`` names the reference (default ``t9``), and ``gate`` may set ``lower_percentile``,
``noninferior_roots``, ``gain_roots`` (test AUC vs the reference, lower bound > ``gain_lcb_gt``) and
``reported_roots``; it then also reports the paired placement difference new pick - reference pick. Absent keys
keep P1's gate exactly.

    placement_value_gate.py --runs runs --placetest runs/placement-test-served-v1 \\
        --legacy-test runs/placement-data-v1 --out runs/placement-value-v1/p1-gate.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_bakeoff as ab  # noqa: E402
from artifact_guard import producer_provenance  # noqa: E402
from train_value_v2 import DATA_KEYS, shards  # noqa: E402
import value_arms as va  # noqa: E402
from value_arms_gate import paired_auc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / 'experiments' / 'placement-value.json'
PLACETEST_DECL = ROOT / 'experiments' / 'placement-test-served.json'
SETUP_DECISIONS = 8
RESAMPLES, BOOT_SEED, PCT, NONINF = 1000, 37, .05, -0.005
LEGACY_TEST = (2896450, 50)


def load_placetest(root, declaration=PLACETEST_DECL):
    """{(seed, setup_index): [rows]} from a sealed placetest root made under ``declaration``."""
    root = Path(root)
    done = json.loads((root / 'DONE.json').read_text())
    decl = json.loads(Path(declaration).read_text())
    keys = DATA_KEYS + ('policy', 'top_k', 'random_k', 'playouts')
    if any(done['config'].get(k) != decl.get(k) for k in keys):
        raise ValueError(f'{root} was not made under {Path(declaration).name}')
    files = sorted((root / 'rows').glob('*.json'))
    if {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files} != done['shards']:
        raise ValueError(f'{root}: row files differ from the sealed DONE.json')
    out = {}
    for f in files:
        r = json.loads(f.read_text())
        trunc = r.get('truncated_playouts')
        if (r.get('playouts') != decl['playouts'] or not isinstance(trunc, int) or isinstance(trunc, bool)
                or not 0 <= trunc <= decl['playouts'] or not isinstance(r.get('wins'), int)
                or not 0 <= r['wins'] <= decl['playouts'] - trunc):
            raise ValueError(f'{root}/{f.name}: playout count, wins or truncation metadata invalid')
        out.setdefault((r['seed'], r['setup_index']), []).append(r)
    lo, n = decl['split']['test']
    expected = {(s, i) for s in range(lo, lo + n) for i in range(SETUP_DECISIONS)}  # Codex HOLD @57504d3 (2)
    if set(out) != expected:
        raise ValueError(f'{root}: {len(out)} decisions, the declaration requires all {len(expected)} '
                         f'({n} seeds x {SETUP_DECISIONS} setup decisions)')
    for key, rows in out.items():
        vertices = [r['vertex'] for r in rows]
        if (len(rows) != decl['top_k'] + decl['random_k'] or len(set(vertices)) != len(vertices)
                or sum(r['served'] for r in rows) != 1):
            raise ValueError(f'{root}: decision {key} has invalid candidates')
    truncated = sum(r['truncated_playouts'] for rows in out.values() for r in rows)
    return out, hashlib.sha256(json.dumps(done, sort_keys=True).encode()).hexdigest(), truncated


def load_legacy(root, test=LEGACY_TEST):
    """placement-data-v1 test games in the same {(seed, index): [rows]} shape (reported only)."""
    out = {}
    for seed in range(test[0], test[0] + test[1]):
        rec = json.loads((Path(root) / 'games' / f'{seed}.json').read_text())
        for d in rec['decisions']:
            out[(seed, d['setup_index'])] = [{'x': c['x'], 'wins': c['wins'], 'playouts': c['playouts'],
                                              'served': c['served']} for c in d['candidates']]
    return out


def placement_metric(decisions, scores, pct=PCT):
    """decisions {(seed, i): [rows]}, scores {(seed, i): [score per row]} -> summary with a game-clustered bound."""
    per_game, top1, oracle = {}, [], []
    for key, rows in decisions.items():
        rate = [r['wins'] / r['playouts'] for r in rows]
        served = next(i for i, r in enumerate(rows) if r['served'])
        pick = int(np.argmax(scores[key]))
        per_game.setdefault(key[0], []).append(rate[pick] - rate[served])
        top1.append(pick == served)
        oracle.append(max(rate) - rate[served])
    games = sorted(per_game)
    rng = random.Random(BOOT_SEED)
    flat = {g: per_game[g] for g in games}
    mean = float(np.mean([v for g in games for v in flat[g]]))
    boots = []
    for _ in range(RESAMPLES):
        draw = [v for _ in games for v in flat[rng.choice(games)]]
        boots.append(float(np.mean(draw)))
    boots.sort()
    return {'pick_minus_served': mean, 'lcb': boots[int(pct * RESAMPLES)], 'decisions': len(top1), 'games': len(games),
            'top1_agrees_with_served': float(np.mean(top1)), 'oracle_minus_served': float(np.mean(oracle))}


def placement_paired(decisions, scores_new, scores_ref, pct=PCT):
    """Per decision rate(new pick) - rate(reference pick); mean and game-clustered lower bound (reported)."""
    per_game = {}
    for key, rows in decisions.items():
        rate = [r['wins'] / r['playouts'] for r in rows]
        per_game.setdefault(key[0], []).append(rate[int(np.argmax(scores_new[key]))] - rate[int(np.argmax(scores_ref[key]))])
    games = sorted(per_game)
    rng = random.Random(BOOT_SEED)
    boots = sorted(float(np.mean([v for _ in games for v in per_game[rng.choice(games)]])) for _ in range(RESAMPLES))
    agree = [int(np.argmax(scores_new[k])) == int(np.argmax(scores_ref[k])) for k in decisions]
    return {'new_minus_reference': float(np.mean([v for g in games for v in per_game[g]])),
            'lcb': boots[int(pct * RESAMPLES)], 'top1_agreement': float(np.mean(agree)), 'games': len(games)}


def verdict(gate, placement_new, truncated, parts, smoke=False):
    """(checks, pass) for a gate block; P1's keys when the block declares no roots of its own."""
    checks = {'placement': None if truncated else bool(placement_new['lcb'] > 0)}
    for root in gate.get('noninferior_roots', ['original', 'onpolicy']):
        checks[f'{root}_noninferior'] = None if parts.get(root) is None else bool(parts[root]['lcb'] > NONINF)
    for root in gate.get('gain_roots', []):
        checks[f'{root}_gain'] = None if parts.get(root) is None else bool(parts[root]['lcb'] > gate['gain_lcb_gt'])
    if smoke or any(v is None for v in checks.values()):
        return checks, None
    return checks, all(checks.values())


def score_decisions(torch, net, saved, decisions, device):
    keys = sorted(decisions)
    x = np.asarray([r['x'] for k in keys for r in decisions[k]], dtype=np.float32)
    p = ab.score(torch, net, 'tiles', x, np.arange(len(x)), saved['mean'].to(device), saved['sd'].to(device), device)[0]
    out, i = {}, 0
    for k in keys:
        out[k] = list(p[i:i + len(decisions[k])])
        i += len(decisions[k])
    return out


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DECL)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--arm', default='p1')
    parser.add_argument('--placetest', type=Path, required=True)
    parser.add_argument('--legacy-test', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    smoke = bool(args.max_rows)
    arm, gate = args.arm, cfg['gate']
    pct = gate.get('lower_percentile', PCT)
    ref_label = cfg['reference'].get('label', 't9')
    model = args.model or args.runs / cfg.get('out_dir', 'placement-value-v1') / f'{arm}.pt'
    new = torch.load(model, weights_only=False, map_location='cpu')
    if new.get('value_arm') != arm or new['config'] != cfg or (new.get('smoke') and not smoke):
        raise ValueError(f'{model} is not a full {arm} checkpoint trained under this declaration')
    va.check_training(cfg, arm, new, args.runs)
    device = ab.device_of(torch, args.device)
    nets = {}
    refs = [('new', None), (ref_label, cfg['reference'])] + \
        ([('served', cfg['served_reference'])] if cfg.get('served_reference') else [])
    for name, ref in refs:
        if ref is None:
            saved = new
        else:
            path = args.runs / ref['pt']
            if va.sha256(path) != ref['pt_sha256']:
                raise ValueError(f'{name}: {path} is not the declared checkpoint')
            saved = torch.load(path, weights_only=False, map_location='cpu')
        net = ab.make_net(torch, 'tiles', ab.layout(), size=saved.get('size'), phase='phase_vec' in saved['state'])
        net.load_state_dict(saved['state'])
        nets[name] = (net.to(device), saved)
    decisions, placetest_sha, truncated = load_placetest(args.placetest)
    scored = {n: score_decisions(torch, net, s, decisions, device) for n, (net, s) in nets.items()}
    placement = {n: placement_metric(decisions, sc, pct) for n, sc in scored.items()}
    paired = placement_paired(decisions, scored['new'], scored[ref_label], pct) if 'gain_roots' in gate else None
    legacy = None
    if args.legacy_test is not None:  # reported only: placement-data-v1 recorded no truncation counts (censoring unknown)
        old = load_legacy(args.legacy_test)
        legacy = {'censoring': 'unknown (truncations not recorded)',
                  **{n: placement_metric(old, score_decisions(torch, net, s, old, device), pct)
                     for n, (net, s) in nets.items()}}
    parts = {}
    gated = gate.get('noninferior_roots', ['original', 'onpolicy']) + gate.get('gain_roots', [])
    roots = va.check_roots(cfg, args.runs, gated)
    for name in gate.get('reported_roots', ['setupfork']):
        try:  # a reported root that was never produced is reported as absent, not a failure
            roots.update(va.check_roots(cfg, args.runs, [name]))
        except ValueError as exc:
            parts[name] = {'absent': str(exc)}
    for label, (path, split) in roots.items():
        test = ab.subsample(shards(path, 'test'), args.max_rows, 0)
        lo, n = split['test']
        if test['game'].min() < lo or test['game'].max() >= lo + n:
            raise ValueError(f'{label}: test rows outside the declared test split')
        rows = np.arange(len(test['y']))
        preds = {k: ab.score(torch, nets[k][0], 'tiles', test['x'], rows, nets[k][1]['mean'].to(device),
                             nets[k][1]['sd'].to(device), device)[0] for k in ('new', ref_label)}
        parts[label] = paired_auc(preds['new'], preds[ref_label], test['y'].astype(np.float64), test['game'],
                                  pct=pct, seed=BOOT_SEED)
    # Codex HOLD @57504d3 (1): a censored rollout would count as a loss, so any truncation makes the primary ineligible.
    checks, passed = verdict(gate, placement['new'], truncated, parts, smoke)
    out = {'arm': arm, 'declaration_sha256': va.sha256(args.config), 'script_sha256': va.sha256(__file__),
           'model_sha256': va.sha256(model), 'placetest_done_sha256': placetest_sha, 'placement': placement,
           'placetest_truncated_playouts': truncated,
           'placement_ineligible': (f'{truncated} truncated playouts (censored as losses)' if truncated else None),
           'legacy_placement': legacy, f'parts_vs_{ref_label}': parts, 'checks': checks, 'pass': passed, 'smoke': smoke,
           **({'placement_vs_reference': paired} if paired is not None else {}),
           'bar': {**cfg['gate'], 'resamples': RESAMPLES, 'seed': BOOT_SEED, 'lower_percentile': pct, 'non_inferiority': NONINF},
           'train_roots': new['train'], 'model_provenance': new.get('provenance'), 'provenance': producer_provenance(),
           'device': str(device)}
    with args.out.open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({'checks': checks, 'pass': passed, 'placement': {k: v['pick_minus_served'] for k, v in placement.items()}}, indent=1))


if __name__ == '__main__':
    main()
