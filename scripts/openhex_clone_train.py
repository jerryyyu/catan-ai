"""Train an OpenHex ladder-bot clone on ``openhex_clone_data.py`` output and gate its held-out agreement.

Model (``tools/openhex/clone.py``): ``score(c) = [afterstate] * net(x_c) + W[head(c)] . f_c``; ``net`` is the T9
tiles transformer (``arch_bakeoff.make_net(torch, 'tiles')``) warm-started from the pinned T9 npz (same state
dict, T9's mean/sd kept), the heads start at zero, so the untrained clone is T9's afterstate argmax. Loss:
listwise cross-entropy of the logged choice over each non-forced train decision's candidates. Validation: the
last ``validation_fraction`` of the train games in index order (epoch selection by validation cross-entropy);
test games are touched only after training, once, for the declared gate.

Gate (``experiments/openhex-clone-v1.json`` ``gate``): top-1 agreement on non-forced test decisions per type
and overall, game-clustered bootstrap CIs, against the served T9 choice recorded by the data producer
(``--t9-test``) and the uniform-random rate. Writes ``<out>/clone.npz`` + ``clone.meta.json`` (the plugin
checkpoint; local, never committed), ``<out>/train.json`` and ``<out>/gate.json``.

    uv run --with numpy --with torch python scripts/openhex_clone_train.py --config experiments/openhex-clone-v1.json \\
        --clone daddy-o --archive <archive> --data runs/openhex-clone-v1/data-daddy-o --out runs/openhex-clone-v1/daddy-o
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts', ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tools.openhex.clone import DECISIONS, FW, HEADS, T9_NPZ_SHA256, T9_STEM, write_checkpoint  # noqa: E402

VALIDATION_FRACTION = 0.10
EPOCHS, BATCH, NET_LR, HEAD_LR, NET_WD, SEED = 4, 128, 1e-4, 3e-3, 0.01, 0
BOOTSTRAP, BOOT_SEED = 2000, 31


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------- data
class AdmissionError(ValueError):
    pass


def admitted_inventory(archive: Path, cfg: dict, clone: str) -> dict:
    """The inventory a data run for ``clone`` must have, derived from the pinned declaration and the archive alone
    (never from the run's own manifest): the converter's selection (sorted ids, the declared index offset, the
    sha256 test rule) checked against the declared ids/split, and the selected games with a seat of the pool.

    Returns {index: (game id, is_test, replay sha256)}."""
    import openhex_clone_data as ocd
    import openhex_replay_rows as ohr
    sel = ohr.select(archive, cfg)
    ohr.check_declaration(cfg, sel)
    pool = set(cfg['clones'][clone]['bots'])
    thr = cfg['openhex']['test_first_byte_below']
    (tr_lo, tr_n), (te_lo, te_n) = cfg['split']['train'], cfg['split']['test']
    out = {}
    for gid in ocd.pool_games(archive, sel['ids'], pool):
        index = sel['first_index'] + sel['ids'].index(gid)
        test = ohr.is_test(gid, thr)
        in_test = te_lo <= index < te_lo + te_n
        if test != in_test or not (in_test or tr_lo <= index < tr_lo + tr_n):
            raise AdmissionError(f'game {gid} at index {index}: outside its declared split range')
        out[index] = (gid, test, sha256(archive / 'replays' / f'{gid}.json'))
    return out


class Data:
    """All decisions of a data run, concatenated (candidates and afterstate rows re-based).

    Admission (Codex HOLD @b63c51b, P1): held-out membership comes from the pinned split (``admitted_inventory``),
    never from the manifest's ``test_indices``; every game id <-> index and replay hash must match the archive,
    the manifest must list exactly the declared inventory (a skipped game only with its reason), every array file
    must be present with its hash, and the full arrays digest is recomputed and must equal the manifest's (and the
    declaration's receipt, when it pins one). Any mismatch refuses before fitting."""

    def __init__(self, root: Path, cfg: dict, clone: str, archive: Path):
        done = json.loads((root / 'DONE.json').read_text())
        if done['clone'] != clone or done['config']['clones'][clone] != cfg['clones'][clone]:
            raise AdmissionError('data run was made for another clone declaration')
        for k in ('openhex', 'roots', 'split'):
            if done['config'][k] != cfg[k]:
                raise AdmissionError(f'data run {k} differs from the declaration')
        want = admitted_inventory(archive, cfg, clone)
        ids = {int(k): v for k, v in done['game_ids'].items()}
        if ids != {i: g for i, (g, _, _) in want.items()}:
            raise AdmissionError('manifest game ids / indices differ from the declared selection and pool')
        srcs = {int(k): v for k, v in done['source_sha256'].items()}
        if srcs != {i: s for i, (_, _, s) in want.items()}:
            raise AdmissionError('manifest replay hashes differ from the archive')
        skipped = {i for i, (g, _, _) in want.items() if g in done['skipped_games']}
        files = {int(k): v for k, v in done['game_files'].items()}
        if set(files) != set(want) - skipped or set(done['skipped_games']) - {want[i][0] for i in skipped}:
            raise AdmissionError('array inventory is incomplete or has games outside the declared set')
        derived_test = sorted(i for i, (_, t, _) in want.items() if t and i not in skipped)
        if sorted(done['test_indices']) != derived_test:
            raise AdmissionError('manifest test_indices differ from the pinned split')
        digest = hashlib.sha256(''.join(sha256(root / 'games' / f'{i}.npz') for i in sorted(files)).encode()).hexdigest()
        if digest != done['arrays_sha256']:
            raise AdmissionError('recomputed arrays digest differs from the manifest')
        pinned = ((cfg.get('receipt') or {}).get('data') or {}).get('arrays_sha256')
        if pinned and digest != pinned:
            raise AdmissionError('recomputed arrays digest differs from the declaration receipt')
        self.done = done
        parts = {k: [] for k in ('dtype', 'first', 'n', 'chosen', 't9', 'game', 'head', 'xrow', 'f', 'x')}
        nc = nx = 0
        for index in sorted(files):
            path = root / 'games' / f'{index}.npz'
            if sha256(path) != files[index]:
                raise AdmissionError(f'{path}: SHA-256 differs from DONE.json')
            with np.load(path) as z:
                d = len(z['dtype'])
                for k in ('dtype', 'n', 'chosen', 't9'):
                    parts[k].append(z[k])
                parts['first'].append(z['first'] + nc)
                parts['game'].append(np.full(d, index, np.int32))
                parts['head'].append(z['head'])
                parts['xrow'].append(np.where(z['xrow'] >= 0, z['xrow'] + nx, -1))
                parts['f'].append(z['f'])
                parts['x'].append(z['x'])
                nc += len(z['head'])
                nx += len(z['x'])
        for k, v in parts.items():
            setattr(self, k, np.concatenate(v) if v else np.zeros(0))
        self.test_games = set(derived_test)
        self.arrays_sha256 = digest

    def split(self):
        games = sorted(set(self.game.tolist()))
        train = [g for g in games if g not in self.test_games]
        k = int(math.ceil(len(train) * (1 - VALIDATION_FRACTION)))
        fit, val = set(train[:k]), set(train[k:])
        free = self.n > 1
        pick = lambda s: np.flatnonzero(free & np.isin(self.game, list(s)))  # noqa: E731
        return pick(fit), pick(val), pick(self.test_games), sorted(fit), sorted(val)


# ------------------------------------------------------------------------------------------------- model
def load_t9_into(torch, net):
    with np.load(f'{T9_STEM}.npz') as z:
        if sha256(f'{T9_STEM}.npz') != T9_NPZ_SHA256:
            raise ValueError('T9 npz is not the pinned one')
        state = {k[2:]: torch.from_numpy(np.asarray(z[k], np.float32)) for k in z.files if k.startswith('w:')}
        mean, sd = np.asarray(z['mean'], np.float32), np.asarray(z['sd'], np.float32)
        parity_x = np.asarray(z['parity_x'], np.float32)
        tidx, types = z['tidx'], z['types']
    missing, unexpected = net.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {'tidx', 'types'}:
        raise ValueError(f'T9 state does not fit the tiles net: missing {missing}, unexpected {unexpected}')
    if not np.array_equal(net.tidx.cpu().numpy(), tidx) or not np.array_equal(net.types.cpu().numpy(), types):
        raise ValueError('tokenizer differs from T9')
    return mean, sd, parity_x, tidx, types


class Scorer:
    def __init__(self, torch, device):
        import arch_bakeoff as ab
        self.torch, self.device = torch, device
        self.net = ab.make_net(torch, 'tiles', ab.layout())
        mean, sd, self.parity_x, self.tidx, self.types = load_t9_into(torch, self.net)
        self.mean_np, self.sd_np = mean, sd
        self.net.to(device)
        self.mean, self.sd = torch.from_numpy(mean).to(device), torch.from_numpy(sd).to(device)
        self.W = torch.nn.Parameter(torch.zeros(len(HEADS), FW, device=device))

    def scores(self, data: Data, idx):
        """(scores [C], decision id per candidate [C], chosen candidate positions [B], n [B])."""
        torch = self.torch
        firsts, ns = data.first[idx], data.n[idx]
        cand = np.concatenate([np.arange(f, f + n) for f, n in zip(firsts, ns)])
        seg = np.repeat(np.arange(len(idx)), ns)
        head = torch.from_numpy(data.head[cand].astype(np.int64)).to(self.device)
        f = torch.from_numpy(data.f[cand]).to(self.device)
        s = (self.W[head] * f).sum(1)
        xr = data.xrow[cand]
        has = np.flatnonzero(xr >= 0)
        if len(has):
            x = torch.from_numpy(data.x[xr[has]].astype(np.float32)).to(self.device)
            v = self.net((x - self.mean) / self.sd)
            s = s.index_add(0, torch.from_numpy(has).to(self.device), v)
        starts = np.concatenate([[0], np.cumsum(ns)[:-1]])
        return s, torch.from_numpy(seg).to(self.device), starts + data.chosen[idx], ns

    def loss_and_pick(self, data, idx):
        torch = self.torch
        s, seg, chosen, ns = self.scores(data, idx)
        B = len(idx)
        mx = torch.full((B,), -1e30, device=self.device).scatter_reduce(0, seg, s, 'amax', include_self=True)
        lse = torch.zeros(B, device=self.device).index_add(0, seg, torch.exp(s - mx[seg])).log() + mx
        loss = (lse - s[torch.from_numpy(chosen).to(self.device)]).sum()
        return loss, s.detach(), ns


def picks_of(s, ns):
    s = s.cpu().numpy()
    out, k = [], 0
    for n in ns:
        out.append(int(np.argmax(s[k:k + n])))
        k += n
    return np.asarray(out)


def evaluate(scorer, data, idx, batch=256):
    torch = scorer.torch
    scorer.net.eval()
    total, picks = 0.0, []
    with torch.no_grad():
        for b in range(0, len(idx), batch):
            loss, s, ns = scorer.loss_and_pick(data, idx[b:b + batch])
            total += float(loss.detach())
            picks.append(picks_of(s, ns))
    picks = np.concatenate(picks) if picks else np.zeros(0, int)
    return total / max(1, len(idx)), picks


# ------------------------------------------------------------------------------------------------- gate
def bootstrap(games, hits_by_game, n_by_game, rng, reps=BOOTSTRAP):
    ids = sorted(set(games))
    h = np.asarray([hits_by_game.get(g, 0) for g in ids], float)
    n = np.asarray([n_by_game.get(g, 0) for g in ids], float)
    draws = rng.integers(0, len(ids), size=(reps, len(ids)))
    hs, ns = h[draws].sum(1), n[draws].sum(1)
    vals = hs / np.maximum(ns, 1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def agreement(data, idx, picks, t9, rng_seed=BOOT_SEED):
    """Per type and overall: clone, T9 and random agreement with game-clustered bootstrap CIs."""
    chosen = data.chosen[idx]
    clone_hit = (picks == chosen).astype(int)
    t9_hit = (t9 == chosen).astype(int)
    rand = 1.0 / data.n[idx]
    games = data.game[idx]
    types = data.dtype[idx]
    out = {}
    groups = [(DECISIONS[t], types == t) for t in sorted(set(types.tolist()))] + [('overall', np.ones(len(idx), bool))]
    for name, mask in groups:
        rng = np.random.default_rng(rng_seed)
        g = games[mask]
        res = {'decisions': int(mask.sum()), 'games': len(set(g.tolist()))}
        for label, hit in (('clone', clone_hit[mask]), ('t9', t9_hit[mask])):
            hb, nb = {}, {}
            for gg, hh in zip(g.tolist(), hit.tolist()):
                hb[gg] = hb.get(gg, 0) + hh
                nb[gg] = nb.get(gg, 0) + 1
            res[label] = {'top1': float(hit.mean()) if len(hit) else None, 'ci95': bootstrap(g.tolist(), hb, nb, rng)}
        res['random'] = float(rand[mask].mean()) if mask.any() else None
        res['t9_outside_candidates'] = int((t9[mask] == -2).sum())
        out[name] = res
    return out


# ------------------------------------------------------------------------------------------------- main
def train(cfg, clone, data_root: Path, out: Path, archive: Path, log=print, epochs=EPOCHS, limit=None):
    import torch
    from artifact_guard import producer_provenance
    if out.exists():
        raise FileExistsError(f'{out} exists')
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    started = time.monotonic()
    data = Data(data_root, cfg, clone, archive)
    fit, val, test, fit_games, val_games = data.split()
    if limit:
        fit, val = fit[:limit], val[:max(1, limit // 10)]
    log(json.dumps({'decisions': {'fit': len(fit), 'val': len(val), 'test': len(test)},
                    'afterstate_rows': int(len(data.x)), 'device': device}))
    scorer = Scorer(torch, device)
    params = [{'params': scorer.net.parameters(), 'lr': NET_LR, 'weight_decay': NET_WD},
              {'params': [scorer.W], 'lr': HEAD_LR, 'weight_decay': 0.0}]
    opt = torch.optim.AdamW(params)
    steps = epochs * int(math.ceil(len(fit) / BATCH))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    v0, vp0 = evaluate(scorer, data, val)
    curve = [{'epoch': 0, 'val_ce': v0, 'val_top1': float((vp0 == data.chosen[val]).mean())}]
    log(json.dumps(curve[-1]))
    best = (v0, 0, {k: t.detach().cpu().clone() for k, t in scorer.net.state_dict().items()},
            scorer.W.detach().cpu().clone())
    for epoch in range(1, epochs + 1):
        scorer.net.train()
        order = rng.permutation(fit)
        total = 0.0
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            loss, _, _ = scorer.loss_and_pick(data, idx)
            opt.zero_grad()
            (loss / len(idx)).backward()
            torch.nn.utils.clip_grad_norm_(scorer.net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss.detach())
        v, vp = evaluate(scorer, data, val)
        curve.append({'epoch': epoch, 'train_ce': total / len(order), 'val_ce': v,
                      'val_top1': float((vp == data.chosen[val]).mean()), 'seconds': round(time.monotonic() - started)})
        log(json.dumps(curve[-1]))
        if v < best[0]:
            best = (v, epoch, {k: t.detach().cpu().clone() for k, t in scorer.net.state_dict().items()},
                    scorer.W.detach().cpu().clone())
    scorer.net.load_state_dict(best[2])
    with torch.no_grad():
        scorer.W.copy_(best[3].to(device))
    # ---- export the plugin checkpoint (numpy serving with a torch parity probe)
    scorer.net.eval()
    cpu_net = scorer.net.to('cpu')
    with torch.no_grad():
        px = torch.from_numpy(scorer.parity_x)
        parity_logit = cpu_net((px - torch.from_numpy(scorer.mean_np)) / torch.from_numpy(scorer.sd_np)).double().numpy()
    tiles = {f'w:{k}': v.numpy() for k, v in cpu_net.state_dict().items() if k not in ('tidx', 'types')}
    tiles.update(mean=scorer.mean_np, sd=scorer.sd_np, tidx=scorer.tidx, types=scorer.types,
                 parity_x=scorer.parity_x, parity_logit=parity_logit)
    out.mkdir(parents=True)
    spec = cfg['clones'][clone]
    heads = {h: best[3][i].numpy() for i, h in enumerate(HEADS)}
    meta = write_checkpoint(out / 'clone', tiles, heads, {
        'clone': clone, 'bots': spec['bots'], 'max_offers_per_turn': spec['max_offers_per_turn'],
        'temperature': 0, 'epoch': best[1], 'val_ce': best[0], 'data_arrays_sha256': data.arrays_sha256,
        'config_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()})
    # ---- held-out gate (test games, once)
    scorer.net.to(device)
    test_ce, test_picks = evaluate(scorer, data, test)
    t9 = data.t9[test]
    if (t9 == -1).any():
        raise ValueError('the data run has test decisions without a T9 baseline (--t9-test)')
    result = agreement(data, test, test_picks, t9)
    bar = cfg['gate']['bar']
    overall, setup = result['overall'], result.get('setup_settlement', {})
    passed = (overall['clone']['ci95'][0] > overall['t9']['top1']
              and (setup.get('clone', {}).get('top1') or 0) >= bar['setup_settlement_top1_min'])
    # numpy serving parity on stored test rows (the plugin's CloneModel vs the torch scores)
    parity = serving_parity(out / 'clone', data, test[:2000], test_picks[:2000])
    gate = {'clone': clone, 'bar': bar, 'verdict': 'PASS' if passed else 'FAIL', 'test_ce': test_ce,
            'agreement': result, 'serving_parity': parity, 'checkpoint': {'npz_sha256': meta['npz_sha256']}}
    train_doc = {'config': cfg, 'clone': clone, 'data': str(data_root), 'data_arrays_sha256': data.arrays_sha256,
                 'decisions': {'fit': len(fit), 'val': len(val), 'test': len(test)},
                 'games': {'fit': len(fit_games), 'val': len(val_games), 'test': len(data.test_games)},
                 'hyper': {'epochs': epochs, 'batch': BATCH, 'net_lr': NET_LR, 'head_lr': HEAD_LR, 'net_wd': NET_WD,
                           'seed': SEED, 'validation_fraction': VALIDATION_FRACTION, 'device': device},
                 'curve': curve, 'chosen_epoch': best[1], 'meta': meta, 'seconds': time.monotonic() - started,
                 'provenance': producer_provenance()}
    with (out / 'train.json').open('x') as f:
        json.dump(train_doc, f, indent=1)
    with (out / 'gate.json').open('x') as f:
        json.dump(gate, f, indent=1)
    return train_doc, gate


def serving_parity(stem, data, idx, torch_picks):
    """Argmax agreement of the numpy CloneModel (plugin path) with the torch scores on stored candidates."""
    from tools.openhex.clone import Candidate, CloneModel
    model = CloneModel(stem)
    same = 0
    for k, i in enumerate(idx):
        f0, n = data.first[i], data.n[i]
        cands = []
        for c in range(f0, f0 + n):
            xr = data.xrow[c]
            cands.append(Candidate({}, HEADS[data.head[c]], data.x[xr].astype(np.float64) if xr >= 0 else None,
                                   [float(v) for v in data.f[c]]))
        same += int(np.argmax(model.scores(cands))) == int(torch_picks[k])
    return {'decisions': len(idx), 'same_argmax': same}


def numpy_picks(stem, data, idx):
    """Argmax candidate of the plugin's numpy CloneModel for each decision in ``idx`` (stored rows)."""
    from tools.openhex.clone import Candidate, CloneModel
    model = CloneModel(stem)
    out = []
    for i in idx:
        f0, n = data.first[i], data.n[i]
        cands = [Candidate({}, HEADS[data.head[c]], data.x[data.xrow[c]].astype(np.float64) if data.xrow[c] >= 0 else None,
                           [float(v) for v in data.f[c]]) for c in range(f0, f0 + n)]
        out.append(int(np.argmax(model.scores(cands))))
    return np.asarray(out)


def settle_addendum(cfg, clone, data_root: Path, archive: Path, out: Path) -> dict:
    """Descriptive addendum to a recorded gate (Codex HOLD @b63c51b, P2); ``gate.json`` is not changed.

    The T9 ``offer_settle`` comparator is the bridge driver's rule: confirm with the offer's intended recipient if it
    accepted, else with the first acceptor. A logged daddy-o offer names no recipient (``tradeProposed`` carries
    none), so the rule is exact only when there is one acceptor (either branch picks it); with two or more
    acceptors the recorded T9 pick (first acceptor) is a proxy. Agreement is reported with and without the proxy
    decisions, the clone's picks recomputed from the recorded checkpoint by the plugin's numpy path."""
    data = Data(data_root, cfg, clone, archive)
    _, _, test, _, _ = data.split()
    gate = json.loads((out / 'gate.json').read_text())
    meta = json.loads((out / 'clone.meta.json').read_text())
    if sha256(out / 'clone.npz') != gate['checkpoint']['npz_sha256'] or meta['npz_sha256'] != gate['checkpoint']['npz_sha256']:
        raise AdmissionError('checkpoint differs from the one the gate recorded')
    picks = numpy_picks(out / 'clone', data, test)
    settle = DECISIONS.index('offer_settle')
    is_settle = data.dtype[test] == settle
    proxy = is_settle & (data.n[test] > 2)             # >= 2 acceptors: recipient unknown, first acceptor is a proxy
    t9 = data.t9[test]
    groups = {'offer_settle_all': is_settle, 'offer_settle_exact_rule': is_settle & ~proxy,
              'offer_settle_proxy_only': proxy}
    result = {name: agreement(data, test[m], picks[m], t9[m])['overall'] for name, m in groups.items() if m.any()}
    result['overall_with_proxy'] = agreement(data, test, picks, t9)['overall']
    result['overall_without_proxy'] = agreement(data, test[~proxy], picks[~proxy], t9[~proxy])['overall']
    recorded = gate['agreement']['overall']['clone']['top1']
    doc = {'kind': 'openhex-clone-gate-addendum', 'clone': clone, 'gate_verdict_recorded': gate['verdict'],
           'gate_unchanged': True, 'checkpoint_npz_sha256': gate['checkpoint']['npz_sha256'],
           'data_arrays_sha256': data.arrays_sha256,
           't9_offer_settle_rule': 'bridge driver: confirm with the intended recipient if it accepted, else the first '
                                   'acceptor; the log names no recipient, so the rule applies exactly only with one acceptor',
           'offer_settle_decisions': {'test': int(is_settle.sum()), 'exact_rule': int((is_settle & ~proxy).sum()),
                                      'first_acceptor_proxy': int(proxy.sum())},
           'clone_picks': 'numpy CloneModel (plugin path) on the stored test candidates',
           'numpy_overall_top1': result['overall_with_proxy']['clone']['top1'], 'recorded_overall_top1': recorded,
           'agreement': result}
    path = out / 'gate-addendum.json'
    with path.open('x') as f:
        json.dump(doc, f, indent=1)
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--clone', required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True, help='the archive the data run was made from (admission)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--addendum', action='store_true',
                        help='write <out>/gate-addendum.json for a recorded gate (no training, gate.json unchanged)')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if args.addendum:
        doc = settle_addendum(cfg, args.clone, args.data, args.archive, args.out)
        print(json.dumps({k: doc[k] for k in ('offer_settle_decisions', 'numpy_overall_top1', 'recorded_overall_top1')}
                         | {'agreement': {k: {'n': v['decisions'], 'clone': v['clone']['top1'], 't9': v['t9']['top1']}
                                          for k, v in doc['agreement'].items()}}, indent=1))
        return 0
    _, gate = train(cfg, args.clone, args.data, args.out, args.archive)
    print(json.dumps({'verdict': gate['verdict'], 'overall': gate['agreement']['overall'],
                      'setup_settlement': gate['agreement'].get('setup_settlement'),
                      'serving_parity': gate['serving_parity']}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
