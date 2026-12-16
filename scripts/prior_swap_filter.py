"""Offline filter for swapping Release 13's policy prior. Descriptive only: no games, no gate, no serving change.

Release 13 (``hybrid_serving.make_hybrid``) is ``joint_rank.ServingPlanner``: T12s scores the P1/T12s plan menu plus
the unified policy's beam continuations (width 4, depth 5) and the same policy re-ranks close plans with a capped
first-move prior (weight .05, cap .15). The policy therefore enters only the actions-phase plan picker (``_pick``);
setup placement is the P1 net and never reads it.

``export``: write a candidate as ``checkpoints/<name>.npz`` + ``.meta.json`` in the Release 13 export format
(float32 ``JointModel(width=64)`` state dict, deterministic zip). One source ``.pt``/``.npz`` copies its tensors;
several are averaged as declared on #172 (comment 7672633332): arithmetic mean of every state tensor in float64,
then cast to float32. The weights stay local (``checkpoints/*.npz`` is ignored); commit only the hashes.

``filter``: replay archived Release 13 vs catanrl games (the #387 mixed pilot, internal DEV boards with at least one
Hybrid158 seat) on the pinned reference engine. The log is resubmitted action by action on a ``LocalTable`` seeded
like the arena, so dice, steals and cards repeat; any refused or diverging action fails the game. At every
Hybrid158 ``actions`` decision the seat's bridge view (``reconstruct`` + ``openhex_allowed``, as ``decide.Bridge``)
is scored by each model:

* ``pick``: the first move of ``ServingPlanner._pick`` (menu and prior both from that model, read_history None as
  the served ``ours:planner_hybrid_158k`` seat). ``change`` = differs from the 158k control's first move. This is the
  whole effect of the swap at that decision.
* ``rerank``: the control's menu (158k beam) re-ranked by this model's prior only, i.e. the prior's re-rank effect on
  the same plan menus; ``rerank_change`` = differs from the control's first move.
* ``top1`` / ``nll``: the policy's legal-move log-softmax against the move production actually played (identified by
  translating every allowed move with the bridge and matching the logged OpenHex action). Favors 158k by
  construction.

Every board seed (its four rotations together) is one cluster: rates are ratio estimates with a board-cluster
percentile bootstrap 95% interval, and every model and paired difference vs the control uses the same resampled
boards (fixed seed). The run refuses a dirty tree (``--allow-dirty`` records it) and records the revision, dirty
paths and producer file digests at start and end; ``resummarize`` recomputes a receipt's summary from its saved rows.

    python scripts/prior_swap_filter.py export prior-d100_300 SRC.pt [SRC.pt ...]
    python scripts/prior_swap_filter.py filter PILOT_DIR OUT.json --models u158,prior-full500,... [--games N]
    python scripts/prior_swap_filter.py resummarize OUT.json NEW.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

CHECKPOINTS = ROOT / 'checkpoints'
HYBRID = 'plugin:scripts.joint_mixed_capture:driver'
CONTROL = 'u158'
PILOT_SEEDS = (15920000, 2048)
BOOT = dict(draws=4000, seed=17207)


# ----------------------------------------------------------------------------------------------- export
def npz_bytes(arrays: dict) -> bytes:
    """Deterministic ``np.savez`` equivalent (fixed zip timestamps, sorted keys)."""
    import numpy as np
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for key in sorted(arrays):
            item = io.BytesIO()
            np.lib.format.write_array(item, np.ascontiguousarray(arrays[key]), allow_pickle=False)
            z.writestr(zipfile.ZipInfo(f'{key}.npy', date_time=(1980, 1, 1, 0, 0, 0)), item.getvalue())
    return buf.getvalue()


def load_state(path: Path) -> dict:
    import numpy as np
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    import torch
    blob = torch.load(path, map_location='cpu', weights_only=False)
    state = blob['state_dict'] if 'state_dict' in blob else blob
    return {k: v.detach().cpu().numpy() for k, v in state.items()}


def average(states: list[dict]) -> dict:
    import numpy as np
    keys = list(states[0])
    if any(list(s) != keys for s in states):
        raise ValueError('state keys differ')
    return {k: (sum(s[k].astype(np.float64) for s in states) / len(states)).astype(np.float32) for k in keys}


def export(name: str, sources: list[Path], out_dir: Path = CHECKPOINTS) -> dict:
    states = [load_state(p) for p in sources]
    arrays = average(states) if len(states) > 1 else {k: v.astype('float32') for k, v in states[0].items()}
    raw = npz_bytes(arrays)
    digest = hashlib.sha256(raw).hexdigest()
    meta = dict(name=name, npz_sha256=digest, width=64,
                method='copy' if len(sources) == 1 else 'float64 arithmetic mean of state tensors, cast to float32',
                sources=[dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{name}.npz').write_bytes(raw)
    text = json.dumps(meta, indent=1, sort_keys=True) + '\n'
    (out_dir / f'{name}.meta.json').write_text(text)
    return dict(meta, meta_sha256=hashlib.sha256(text.encode()).hexdigest())


# ----------------------------------------------------------------------------------------------- models
def load_model(name: str):
    """(model, npz sha256). The control goes through the served resolver and its pins."""
    from catan_ai import hybrid_serving as hs
    if name == CONTROL:
        _, model, digest = hs.resolve(hs.PRIMARY)
        return model, digest
    raw = (CHECKPOINTS / f'{name}.npz').read_bytes()
    meta = json.loads((CHECKPOINTS / f'{name}.meta.json').read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if meta['npz_sha256'] != digest:
        raise ValueError(f'{name}: meta does not match npz')
    return hs._model(raw), digest


# ----------------------------------------------------------------------------------------------- replay
def dev_boards(first: int = PILOT_SEEDS[0], count: int = PILOT_SEEDS[1]) -> set[int]:
    """Internal DEV boards of the #387 plan (every fourth board of each pattern block per hash-ordered shard)."""
    blocks = [['HGGG', 32], ['HHGG', 8], ['HGHG', 8], ['HHHG', 8], ['GGGG', 8]]
    dev = set()
    for index in range(count // 64):
        start = first + 64 * index
        boards = sorted(range(start, start + 64), key=lambda s: hashlib.sha256(f'mixed-172-v1:{s}'.encode()).digest())
        roles = [(p, (i + 1) % 4 == 0) for p, n in blocks for i in range(n)]
        dev.update(seed for seed, (p, is_dev) in zip(boards, roles, strict=True) if is_dev and 'H' in p)
    return dev


def canon(action: dict) -> str:
    return json.dumps(action, sort_keys=True)


def played_move(bridge, view, game, seat, ctx, logged: dict):
    """The unique allowed engine move whose bridge translation is the logged OpenHex action, else None."""
    want = canon(logged)
    hits = []
    for move in view.actions:
        try:
            got = bridge._translate(move, game, None, seat, ctx).get('action')
        except Exception:  # noqa: BLE001 (moves the bridge cannot express are never the logged one)
            continue
        if got is not None and canon(got) == want:
            hits.append(move)
    return hits[0] if len(hits) == 1 else None


def prior_only(rng, menu_model, prior_model):
    """Release 13 whose beam (menu) uses ``menu_model`` and whose capped re-rank prior uses ``prior_model``."""
    from catan_ai.hybrid_serving import PICKER
    from scripts.joint_beam import model_scores
    from scripts.joint_rank import ServingPlanner, screened_context

    class PriorOnly(ServingPlanner):
        def _prior_scores(self, context, moves):
            return model_scores(prior_model, screened_context(context), moves)

    return PriorOnly(rng, menu_model, PICKER.copy(), None)


def first(seq):
    return seq[0] if seq else {'type': 'end_turn'}


def replay_game(path: str, names: list[str]) -> dict:
    from catan_ai.hybrid_serving import PICKER
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from scripts.joint_beam import model_scores
    from scripts.joint_rank import ServingPlanner
    from tools.openhex.client import LocalTable
    from tools.openhex.decide import Bridge, openhex_allowed
    from tools.openhex.state import pending_decision, reconstruct

    select_parameter_checkpoint()
    record = json.loads(Path(path).read_text())
    g = record['game']
    models = {n: load_model(n)[0] for n in names}
    table = LocalTable(g['seed'], max_actions=5000)
    if table.colors != g['turn_order']:
        raise ValueError('turn order differs')
    hybrid = {color for color, spec in zip(g['turn_order'], g['seats'], strict=True) if spec == HYBRID}
    board = table.static_board()['board']
    bridge = Bridge()
    rows = []
    turn = None
    for color, action in record['log']:
        if color in hybrid:
            state = table.view(color)['state']
            decision, _ = pending_decision(state, color)
            if decision == 'actions':
                game, obs, ctx = reconstruct(state, color, board, decision='actions')
                seat = ctx['seat']
                view = replace(obs, actions=openhex_allowed(obs, ctx, game))
                key = (color, table.state.turn_number)
                row = dict(first_of_turn=key != turn, played=None, pick={}, rerank={}, top1={}, nll={})
                turn = key
                target = played_move(bridge, view, game, seat, ctx, action)
                for n, model in models.items():
                    planner = ServingPlanner(random.Random(record['game']['seed']), model, PICKER.copy(), None)
                    row['pick'][n] = canon(first(planner._pick(view, seat)))
                    if n != CONTROL:  # prior only: the control's menu, re-ranked by this model's prior
                        mixed = prior_only(random.Random(record['game']['seed']), models[CONTROL], model)
                        row['rerank'][n] = canon(first(mixed._pick(view, seat)))
                    if target is not None:
                        scores = model_scores(model, view, list(view.actions))
                        i = view.actions.index(target)
                        row['top1'][n] = int(max(range(len(scores)), key=scores.__getitem__) == i)
                        row['nll'][n] = -scores[i]
                if target is not None:
                    row['played'] = canon(target)
                rows.append(row)
        result = table.submit(color, action)
        if not result['success']:
            raise ValueError(f'replay refused {action}: {result["error"]}')
    winner = table.state.winner.value if table.state.winner else None
    if winner != g['turn_order'][g['winner_position']]:
        raise ValueError('replayed winner differs')
    return dict(game=f'{g["seed"]}-{g["rotation"]}', rows=rows)


# ----------------------------------------------------------------------------------------------- summary
def board(game: str) -> str:
    """The board seed of a ``<seed>-<rotation>`` game id: all four rotations form one cluster."""
    return game.rsplit('-', 1)[0]


def boards_draws(n: int, draws=BOOT['draws'], seed=BOOT['seed']):
    """One shared matrix of resampled board indices, reused for every model and every paired difference."""
    import numpy as np
    return np.random.default_rng(seed).integers(n, size=(draws, n))


def cluster_ratio(num, den, idx):
    """Ratio of per-board sums with a board-cluster percentile bootstrap 95% interval over the shared ``idx``."""
    import numpy as np
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return dict(point=None, lo=None, hi=None, n=0)
    boot = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-12)
    return dict(point=float(num.sum() / den.sum()), lo=float(np.quantile(boot, .025)),
                hi=float(np.quantile(boot, .975)), n=int(den.sum()))


def paired_ratio(num, ref, den, idx):
    """(num - ref) / den on the same boards and the same resampled boards (paired difference vs the control)."""
    import numpy as np
    return cluster_ratio(np.asarray(num, float) - np.asarray(ref, float), den, idx)


def per_board(games: list[dict], n: str) -> dict:
    """Per-board sums for model ``n`` (rotations of one board pooled), keyed by board seed."""
    out = {}
    for gm in games:
        rows = gm['rows']
        lab = [r for r in rows if n in r['top1']]
        add = dict(
            decisions=len(rows),
            change=sum(r['pick'][n] != r['pick'][CONTROL] for r in rows),
            rerank_change=sum(r['rerank'].get(n, r['pick'][CONTROL]) != r['pick'][CONTROL] for r in rows),
            turn_starts=sum(r['first_of_turn'] for r in rows),
            change_turn_start=sum(r['first_of_turn'] and r['pick'][n] != r['pick'][CONTROL] for r in rows),
            labeled=len(lab),
            pick_matches_played=sum(r['pick'][n] == r['played'] for r in lab),
            top1=sum(r['top1'][n] for r in lab),
            nll=sum(r['nll'][n] for r in lab))
        acc = out.setdefault(board(gm['game']), dict.fromkeys(add, 0))
        for k, v in add.items():
            acc[k] += v
    return out


def summarize(games: list[dict], names: list[str]) -> dict:
    keys = sorted({board(g['game']) for g in games})
    idx = boards_draws(len(keys))
    sums = {n: per_board(games, n) for n in names}

    def col(n, k):
        return [sums[n][b][k] for b in keys]
    out = dict(_clusters=dict(unit='board seed (all rotations together)', boards=len(keys), games=len(games),
                              shared_draws=True, **BOOT))
    for n in names:
        rec = dict(
            change_rate=cluster_ratio(col(n, 'change'), col(n, 'decisions'), idx),
            rerank_change_rate=cluster_ratio(col(n, 'rerank_change'), col(n, 'decisions'), idx),
            change_rate_turn_start=cluster_ratio(col(n, 'change_turn_start'), col(n, 'turn_starts'), idx),
            pick_matches_played=cluster_ratio(col(n, 'pick_matches_played'), col(n, 'labeled'), idx),
            policy_top1=cluster_ratio(col(n, 'top1'), col(n, 'labeled'), idx),
            policy_ce=cluster_ratio(col(n, 'nll'), col(n, 'labeled'), idx))
        if n != CONTROL:
            if col(n, 'labeled') != col(CONTROL, 'labeled'):
                raise ValueError('labels differ between models')
            rec['vs_control'] = {k: paired_ratio(col(n, k), col(CONTROL, k), col(n, 'labeled'), idx)
                                 for k in ('top1', 'nll', 'pick_matches_played')}
        out[n] = rec
    return out


# ----------------------------------------------------------------------------------------------- provenance
PRODUCER_FILES = ('scripts/prior_swap_filter.py', 'scripts/prior_swap_seat.py', 'scripts/joint_rank.py',
                  'scripts/joint_union.py', 'scripts/joint_beam.py', 'src/catan_ai/hybrid_serving.py',
                  'src/catan_ai/openhex_tuned.py', 'tools/openhex/client.py', 'tools/openhex/decide.py',
                  'tools/openhex/state.py')


def provenance(root: Path = ROOT) -> dict:
    """Clean revision, dirty state (tracked and untracked, ignored files excluded) and producer file digests."""
    import subprocess

    def git(*args):
        return subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True, text=True).stdout
    status = git('status', '--porcelain', '--untracked-files=all').splitlines()
    return dict(revision=git('rev-parse', 'HEAD').strip(), dirty=status,
                files={f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in PRODUCER_FILES})


def check_clean(prov: dict, allow_dirty: bool) -> None:
    if prov['dirty'] and not allow_dirty:
        raise SystemExit(f'refused: dirty tree ({len(prov["dirty"])} paths); commit first or pass --allow-dirty')


def run_filter(pilot: Path, out: Path, names: list[str], games: int | None, workers: int,
               allow_dirty: bool = False) -> dict:
    if CONTROL not in names:
        raise ValueError('the 158k control must be scored')
    at_start = provenance()
    check_clean(at_start, allow_dirty)
    dev = dev_boards()
    paths = sorted(str(p) for p in pilot.glob('shard-*/[0-9]*-[0-3].json') if int(p.stem.split('-')[0]) in dev)
    if games is not None:
        paths = sorted(paths, key=lambda p: hashlib.sha256(Path(p).name.encode()).digest())[:games]
    hashes = {n: load_model(n)[1] for n in names}
    start = time.time()
    results, failures = [], []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(replay_game, p, names): p for p in paths}
        for fut, p in futures.items():
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001 (listed, never dropped silently)
                failures.append(dict(game=Path(p).name, error=f'{type(exc).__name__}: {exc}'))
    at_end = provenance()
    games_raw = json.dumps(results).encode()
    report = dict(
        kind='prior-swap-offline-filter', pilot=str(pilot),
        pilot_done_sha256=hashlib.sha256((pilot / 'DONE.json').read_bytes()).hexdigest(),
        models=hashes, control=CONTROL, games_requested=len(paths), games_scored=len(results),
        failures=failures, decisions=sum(len(g['rows']) for g in results), bootstrap=BOOT,
        producer=dict(start=at_start, end=at_end, verified=not at_start['dirty'] and at_start == at_end),
        games_sha256=hashlib.sha256(games_raw).hexdigest(),
        elapsed_s=round(time.time() - start, 1), summary=summarize(results, names))
    out.with_suffix('.games.json').write_bytes(games_raw)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    if at_start != at_end:
        raise SystemExit('producer changed during the run; report written with producer.verified false')
    return report


def resummarize(receipt: Path, out: Path) -> dict:
    """Recompute the summary of an existing receipt from its saved rows (no replay); the original is untouched."""
    old = json.loads(receipt.read_text())
    games_path = receipt.with_suffix('.games.json')
    raw = games_path.read_bytes()
    games = json.loads(raw)
    names = list(old['models'])
    if len(games) != old['games_scored'] or sum(len(g['rows']) for g in games) != old['decisions']:
        raise ValueError('saved rows do not match the receipt')
    producer = old.get('producer') or dict(
        verified=False, recorded_revision=old.get('source_revision'),
        note='Recorded revision lacks scripts/prior_swap_filter.py; the run used an uncommitted tree with no dirty '
             'state or script digest recorded. Producer unverified.')
    report = dict(
        kind='prior-swap-offline-filter-resummary', source_receipt=str(receipt),
        source_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
        games_sha256=hashlib.sha256(raw).hexdigest(), models=old['models'], control=old['control'],
        games_scored=old['games_scored'], decisions=old['decisions'], source_producer=producer,
        summarizer=provenance(), bootstrap=BOOT, summary=summarize(games, names))
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    e.add_argument('name')
    e.add_argument('sources', nargs='+', type=Path)
    f = sub.add_parser('filter')
    f.add_argument('pilot', type=Path)
    f.add_argument('out', type=Path)
    f.add_argument('--models', required=True)
    f.add_argument('--games', type=int)
    f.add_argument('--workers', type=int, default=4)
    f.add_argument('--allow-dirty', action='store_true', help='run on a dirty tree; recorded, producer unverified')
    r = sub.add_parser('resummarize')
    r.add_argument('receipt', type=Path)
    r.add_argument('out', type=Path)
    args = parser.parse_args(argv)
    if args.cmd == 'export':
        print(json.dumps(export(args.name, args.sources), indent=1))
    elif args.cmd == 'resummarize':
        print(json.dumps(resummarize(args.receipt, args.out)['summary'], indent=1))
    else:
        report = run_filter(args.pilot, args.out, args.models.split(','), args.games, args.workers,
                            args.allow_dirty)
        print(json.dumps(dict(games=report['games_scored'], failures=len(report['failures']),
                              decisions=report['decisions'], summary=report['summary']), indent=1))


if __name__ == '__main__':
    main()
