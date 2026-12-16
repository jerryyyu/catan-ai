"""Offline bar for the tiles plan-ranking head (experiments/tiles-policy-head.json ``bar``). DEV is read once.

``s0dev``: on the contested searched decisions of the S0 DEV shards (Release 13 self-play, seeds 31230000+2048),
the head's top-1 first move vs the search's final choice, against the 158k prior's top-1 on the same first-move sets
(its recorded ``log_prior``, so the control is exactly the served prior); paired difference with a game-clustered
percentile bootstrap (each S0 game is its own board). Also the cross-entropy of each, the 158k prior renormalized
over the same first moves. Ties take the first first-move in plan order for both.

``value``: the head net's value output vs the arm's own pinned trunk (t12s or t15c) on the standard tiles test roots
(original, on-policy, T13), ``value_arms_gate.paired_auc`` (game-clustered, 1,000 resamples, seed 31, lower bound at
the Bonferroni percentile ``bar.multiplicity.value_retention_pct``).

Each arm is gated on its own with alpha split over the two arms (``bar.multiplicity``). Official (non-smoke) gates
refuse a checkpoint not marked ``smoke: False`` or whose arm and init_from_sha256 disagree with the declaration.

``production``: the #387 Release 13 vs catanrl DEV decisions (needs ``scripts/prior_swap_filter.py``, carried from
#443 at 22b0ea8),
replayed exactly as that filter replays them; at every Hybrid158 actions decision the R13 control and the
head-prior seat (``tiles_prior_seat``; same 158k menu) pick, and both priors are scored over the scored plans'
first moves against the move production played. Reported, not gated.

    tiles_policy_eval.py s0dev --model runs/tiles-policy-head-v1/<arm>.pt --s0 runs/s0-bulk --out OUT.json
    tiles_policy_eval.py value --model runs/tiles-policy-head-v1/<arm>.pt --runs runs --out OUT.json
    tiles_policy_eval.py production --model ... --pilot PILOT_DIR --out OUT.json [--games N]
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / 'experiments' / 'tiles-policy-head.json'


def first_max(values, groups):
    """Per decision, the index of its first maximal group (``groups``: list of (start, stop))."""
    return np.array([a + int(np.argmax(values[a:b])) for a, b in groups], np.int64)


def log_softmax_groups(values, groups):
    out = np.empty_like(values, dtype=np.float64)
    for a, b in groups:
        v = values[a:b].astype(np.float64)
        m = v.max()
        out[a:b] = v - (m + np.log(np.exp(v - m).sum()))
    return out


def cluster_boot(per_game, draws, seed, alpha=.05):
    """{point, lo, hi} of sum(num)/sum(den) with a game-clustered two-sided percentile bootstrap at 1 - alpha."""
    num, den = (np.asarray(v, np.float64) for v in per_game)
    idx = np.random.default_rng(seed).integers(len(num), size=(draws, len(num)))
    boot = num[idx].sum(1) / den[idx].sum(1)
    return {'point': float(num.sum() / den.sum()), 'lo': float(np.quantile(boot, alpha / 2)),
            'hi': float(np.quantile(boot, 1 - alpha / 2)), 'alpha': alpha, 'clusters': int(len(num)), 'n': int(den.sum())}


def s0dev(args, cfg):
    import torch
    import train_tiles_policy as tp
    smoke = bool(args.max_shards)
    blob = load_model(args.model, cfg, official=not smoke)
    bar = cfg['bar']['search_agreement']
    start, count = cfg['data']['s0_split']['dev']
    index, index_sha = tp.load_index(args.s0, args.index)
    dirs = tp.sealed_dirs(args.s0, 'dev', index)  # all 32 sealed DEV shards: no duplicate stands in for a missing one
    if len(dirs) != cfg['data']['s0_shards']['dev']:
        raise ValueError(f'expected {cfg["data"]["s0_shards"]["dev"]} DEV shards, found {len(dirs)}')
    rank = tp.load_rank(dirs[:args.max_shards] if args.max_shards else dirs, seeds=set(range(start, start + count)))
    net = tp.make_policy_net(torch, blob.get('size'))
    net.value.load_state_dict(blob['state'])
    net.rank.load_state_dict(blob['rank_state'])
    device = torch.device(args.device)
    net = net.to(device).eval()
    mean, sd = blob['mean'].to(device), blob['sd'].to(device)
    head = np.empty(len(rank['group_move']))
    with torch.no_grad():
        for lo in range(0, len(rank['game']), 2048):
            dec = np.arange(lo, min(lo + 2048, len(rank['game'])))
            logits, *_ = tp.rank_forward(torch, net, rank, dec, mean, sd, device)
            head[rank['group_start'][dec[0]]:rank['group_stop'][dec[-1]]] = logits.cpu().double().numpy()
    groups = list(zip(rank['group_start'], rank['group_stop']))
    target = rank['target_group']
    out = {}
    for name, values in (('head', head), ('u158', rank['group_prior'])):
        lp = log_softmax_groups(values, groups)
        out[name] = {'hit': first_max(values, groups) == target, 'nll': -lp[target]}
    games = np.unique(rank['game'])
    where = {g: i for i, g in enumerate(games)}
    gi = np.array([where[g] for g in rank['game']])

    def per_game(values):
        return np.bincount(gi, values, len(games)), np.bincount(gi, None, len(games))
    boot = cfg['bar']['bootstrap']
    report = {n: {'top1': cluster_boot(per_game(out[n]['hit'].astype(float)), boot['draws'], boot['seed']),
                  'ce': cluster_boot(per_game(out[n]['nll']), boot['draws'], boot['seed'])} for n in out}
    diff = cluster_boot(per_game(out['head']['hit'].astype(float) - out['u158']['hit'].astype(float)),
                        boot['draws'], boot['seed'], cfg['bar']['multiplicity']['search_agreement_alpha'])
    report['top1_head_minus_u158'] = diff
    report['ce_head_minus_u158'] = cluster_boot(per_game(out['head']['nll'] - out['u158']['nll']), boot['draws'], boot['seed'])
    report['pass'] = None if smoke else bool(diff['point'] >= 0 and diff['lo'] > bar['diff_lo_gt'])
    report.update(arm=blob['value_arm'], decisions=int(len(target)), games=int(len(games)), smoke=smoke,
                  index_sha256=index_sha,
                  checkpoint_smoke=bool(blob.get('smoke')), manifests=[va_sha(d / 'manifest.json') for d in dirs])
    return report


def value(args, cfg):
    import torch
    import arch_bakeoff as ab
    import value_arms as va
    from train_value_v2 import shards
    from value_arms_gate import paired_auc
    import train_tiles_policy as tp
    blob = load_model(args.model, cfg, official=not args.max_rows)
    ref_decl = tp.arm_reference(cfg, blob['value_arm'])  # the arm's own trunk: t12s or t15c
    ref = torch.load(Path(args.runs) / ref_decl['pt'], weights_only=False, map_location='cpu')
    if va.sha256(Path(args.runs) / ref_decl['pt']) != ref_decl['pt_sha256']:
        raise ValueError(f'reference is not the pinned {ref_decl["pt"]}')
    pct = cfg['bar']['multiplicity']['value_retention_pct']
    device = ab.device_of(torch, args.device)
    nets = {}
    for name, saved in (('new', blob), ('ref', ref)):
        net = ab.make_net(torch, 'tiles', ab.layout(), size=saved.get('size'))
        net.load_state_dict(saved['state'])
        nets[name] = (net.to(device), saved)
    bars = cfg['bar']['value_retention']['tests']
    parts = {}
    for label, (path, split) in va.check_roots(cfg, args.runs, list(bars)).items():
        test = ab.subsample(shards(path, 'test'), args.max_rows, 0)
        lo, n = split['test']
        if test['game'].min() < lo or test['game'].max() >= lo + n:
            raise ValueError(f'{label}: test rows outside the declared test split')
        rows = np.arange(len(test['y']))
        preds = {k: ab.score(torch, net, 'tiles', test['x'], rows, s['mean'].to(device), s['sd'].to(device), device)[0]
                 for k, (net, s) in nets.items()}
        y = test['y'].astype(np.float64)
        parts[label] = {**paired_auc(preds['new'], preds['ref'], y, test['game'], pct=pct),
                        'bce_new': ab.log_loss(preds['new'], y), 'bce_ref': ab.log_loss(preds['ref'], y),
                        'test_identity': test['identity']}
    checks = {f'{k}_auc': bool(parts[k]['lcb'] > bar) for k, bar in bars.items()}  # Bonferroni lcb (bar.multiplicity)
    smoke = bool(args.max_rows)
    return {'arm': blob['value_arm'], 'reference_pt_sha256': ref_decl['pt_sha256'], 'lcb_pct': pct,
            'parts': parts, 'checks': checks, 'pass': None if smoke else all(checks.values()), 'smoke': smoke,
            'checkpoint_smoke': bool(blob.get('smoke'))}


def production(args, cfg):
    """Prior-swap filter replay with the head seat beside the R13 control (reported only)."""
    import random
    from dataclasses import replace
    import prior_swap_filter as psf  # PR #443
    import tiles_prior_seat as seat
    from catan_ai.hybrid_serving import PICKER
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from scripts.joint_rank import ServingPlanner
    from tools.openhex.client import LocalTable
    from tools.openhex.decide import Bridge, openhex_allowed
    from tools.openhex.state import pending_decision, reconstruct

    select_parameter_checkpoint()
    head = seat.RankHead(load_model(args.model, cfg, official=not args.games))
    control_model, _ = psf.load_model(psf.CONTROL)

    def probe(base):
        class Probe(base):
            seen = None

            def _argmax(self, scored):
                out = super()._argmax(scored)
                if self.prior is not None and self.seen is None:
                    self.seen = ([psf.first(s) for s, _, _ in scored], list(self.prior[0]), list(self.prior[1]))
                return out
        return Probe

    dev = psf.dev_boards()
    paths = sorted(p for p in Path(args.pilot).glob('*.json') if int(json.loads(p.read_text())['game']['seed']) in dev)
    games = []
    for path in paths[:args.games] if args.games else paths:
        record = json.loads(path.read_text())
        g = record['game']
        table = LocalTable(g['seed'], max_actions=5000)
        hybrid = {c for c, s in zip(g['turn_order'], g['seats'], strict=True) if s == psf.HYBRID}
        board, bridge, rows = table.static_board()['board'], Bridge(), []
        for color, action in record['log']:
            if color in hybrid:
                state = table.view(color)['state']
                if pending_decision(state, color)[0] == 'actions':
                    game, obs, ctx = reconstruct(state, color, board, decision='actions')
                    s = ctx['seat']
                    view = replace(obs, actions=openhex_allowed(obs, ctx, game))
                    target = psf.played_move(bridge, view, game, s, ctx, action)
                    row = {'played': None if target is None else psf.canon(target)}
                    for name, cls in (('u158', ServingPlanner), ('head', seat.planner_class(head))):
                        bot = probe(cls)(random.Random(g['seed']), control_model, PICKER.copy(), None)
                        row[name] = psf.canon(psf.first(bot._pick(view, s)))
                        if bot.seen and target is not None:
                            firsts, moves, prior = bot.seen
                            idx = sorted({moves.index(m) for m in firsts})
                            if moves.index(target) in idx:
                                v = np.array([prior[i] for i in idx], np.float64)
                                lp = v - (v.max() + np.log(np.exp(v - v.max()).sum()))
                                j = idx.index(moves.index(target))
                                row[f'{name}_top1'] = int(int(np.argmax(v)) == j)
                                row[f'{name}_nll'] = float(-lp[j])
                    rows.append(row)
            if not table.submit(color, action)['success']:
                raise ValueError(f'replay refused {action}')
        games.append({'game': f'{g["seed"]}-{g["rotation"]}', 'rows': rows})
    keys = sorted({psf.board(gm['game']) for gm in games})
    idx = psf.boards_draws(len(keys))
    sums = {b: dict.fromkeys(('n', 'change', 'lab', 'head_top1', 'u158_top1', 'head_nll', 'u158_nll'), 0.) for b in keys}
    for gm in games:
        acc = sums[psf.board(gm['game'])]
        for r in gm['rows']:
            acc['n'] += 1
            acc['change'] += r['head'] != r['u158']
            if 'head_top1' in r and 'u158_top1' in r:
                acc['lab'] += 1
                for k in ('head_top1', 'u158_top1', 'head_nll', 'u158_nll'):
                    acc[k] += r[k]

    def col(k):
        return [sums[b][k] for b in keys]
    return {'change_rate': psf.cluster_ratio(col('change'), col('n'), idx),
            **{k: psf.cluster_ratio(col(k), col('lab'), idx) for k in ('head_top1', 'u158_top1', 'head_nll', 'u158_nll')},
            'top1_head_minus_u158': psf.paired_ratio(col('head_top1'), col('u158_top1'), col('lab'), idx),
            'nll_head_minus_u158': psf.paired_ratio(col('head_nll'), col('u158_nll'), col('lab'), idx),
            'boards': len(keys), 'games': len(games), 'smoke': bool(args.games)}


def va_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_checkpoint(blob, cfg, official, path='checkpoint'):
    """Refuse a checkpoint not trained under this declaration, and for an official (non-smoke) evaluation any
    checkpoint that is not an explicit full run (``smoke`` must be present and False)."""
    if blob.get('config') != cfg or 'rank_state' not in blob:
        raise ValueError(f'{path} is not a tiles-policy-head checkpoint trained under this declaration')
    if official and blob.get('smoke') is not False:
        raise ValueError(f'{path} is a smoke (or unmarked) training run; official gates need a full run')
    arm = blob.get('value_arm')
    if arm not in cfg['arms'] or blob.get('init_from_sha256') != cfg[cfg['arms'][arm]['init_from']]['pt_sha256']:
        raise ValueError(f'{path}: arm {arm!r} or its init_from_sha256 does not match the declaration')
    return blob


def load_model(path, cfg, official=True):
    import torch
    return check_checkpoint(torch.load(path, weights_only=False, map_location='cpu'), cfg, official, path)


def main(argv=None):
    from artifact_guard import producer_provenance
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('s0dev', 'value', 'production'))
    parser.add_argument('--config', type=Path, default=DECL)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--s0', type=Path)
    parser.add_argument('--index', type=Path, default=None, help='sealed S0 index (default <s0>/index.json)')
    parser.add_argument('--runs', type=Path)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--games', type=int, default=None, help='smoke only (production)')
    parser.add_argument('--max-shards', type=int, default=None, help='smoke only (s0dev)')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only (value)')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    report = {'s0dev': s0dev, 'value': value, 'production': production}[args.mode](args, cfg)
    report.update(mode=args.mode, model_sha256=va_sha(args.model), declaration_sha256=va_sha(args.config),
                  script_sha256=va_sha(__file__), provenance=producer_provenance())
    from value_arms import json_default  # numpy scalars in a report serialize as their Python value, never crash
    with args.out.open('x') as f:
        json.dump(report, f, indent=1, default=json_default)
    print(json.dumps({k: report[k] for k in ('mode', 'pass') if k in report}, default=json_default))


if __name__ == '__main__':
    main()
