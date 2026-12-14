"""Teacher-forced GoodSettler evaluation on archived OpenHex games."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from scripts.openhex_replay_rows import FoldError, fold, seat_view, static_board
from tools.openhex.goodsettler import SOURCE, WEIGHTS, request, runtime


def select(archive):
    games = {}
    for line in (archive / 'index.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['status'] != 'completed' or row['mode'] != '4p':
            continue
        colors = [p['color'] for p in row['players'] if p['name'] == 'GoodSettler']
        if not colors:
            continue
        cfg = json.loads(row['configJson'])
        if [cfg[k] for k in ('victoryPoints', 'discardLimit', 'robberMode', 'diceMode')] != [10, 7, 'normal', 'random']:
            continue
        path = archive / 'replays' / (row['id'] + '.json')
        if path.exists():
            games[path] = colors
    return sorted(games.items())


def score(job):
    path, colors, online, probe, memory = job
    data = path.read_bytes()
    replay = json.loads(data)
    result = dict(game=path.stem, sha256=hashlib.sha256(data).hexdigest())
    board = static_board(replay)
    decisions = []

    def record(state, action, event):
        from openhex.json_codec import _action_to_json, to_json
        color = action.player.value
        if color not in colors:
            return
        logged = _action_to_json(action)
        mode = 'turn'
        if (logged.get('counterTo') is not None or action.type in ('acceptTrade', 'rejectTrade')
                or (action.type == 'confirmTrade' and not action.partner)):
            mode = 'respond'
        elif action.type in ('confirmTrade', 'cancelTrade'):
            mode = 'confirm'
        req = request(path.stem + color, color, seat_view(to_json(state), color), board, mode,
                      logged.get('counterTo', logged.get('tradeId')))
        decisions.append(dict(req, op='replay', logged=logged, online=online, probe=probe, memory=memory))

    try:
        fold(replay, record, keep_turns=set())
    except FoldError as exc:
        return dict(result, refused=str(exc))
    worker = runtime(os.getpid())
    rows = []
    try:
        for req in decisions:
            try:
                rows.append(dict(worker.call(req), logged=req['logged']))
            except RuntimeError as exc:
                raise RuntimeError(f"{path.stem} decision {len(rows)} {req['logged']}: {exc}") from exc
    finally:
        for color in colors:
            worker.call(dict(op='close', id=path.stem + color))
    return dict(result, decisions=rows)


def summarize(results):
    types, matches, differences = Counter(), Counter(), Counter()
    counts = Counter()
    for result in results:
        for row in result.get('decisions', []):
            counts['force_errors'] += int(bool(row['force_error']))
            counts['fallbacks'] += row['fallbacks']
            for a, best, n in row['forced_steps']:
                if n > 1:
                    counts['steps'] += 1
                    counts['correct_steps'] += int(a == best)
            if row['forced']:
                counts['forced'] += 1
                continue
            t = row['logged']['type']
            types[t] += 1
            matches[t] += int(row['agree'])
            if not row['agree']:
                differences[t + ' -> ' + row['predicted']['type']] += 1
    total = sum(types.values())
    return dict(games=len(results), refused=sum('refused' in r for r in results), nonforced=total,
                correct=sum(matches.values()), agreement=sum(matches.values()) / total if total else None,
                types=types, matches=matches, differences=differences, **counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--online', choices=['rules', 'online'])
    parser.add_argument('--probe', action='store_true', help='record counterfactual trade logits offline')
    parser.add_argument('--memory', choices=['game', 'action', 'turn', 'unforced', 'own'], default='game',
                        help='diagnostic only unless game (carry GRU across every decision)')
    parser.add_argument('--diagnostic-limit', type=int)
    args = parser.parse_args()
    jobs = [(path, colors, args.online, args.probe, args.memory)
            for path, colors in select(args.archive)[:args.diagnostic_limit]]
    args.out.mkdir(parents=True)
    start = time.monotonic()
    results = []
    with ProcessPoolExecutor(args.workers) as pool, (args.out / 'games.jsonl').open('x') as f:
        for row in pool.map(score, jobs):
            print(json.dumps(row), file=f, flush=True)
            results.append(row)
            print(len(results), '/', len(jobs), row['game'], flush=True)
    summary = dict(summarize(results), workers=args.workers, online=args.online, probe=args.probe,
                   memory=args.memory, diagnostic_limit=args.diagnostic_limit, seconds=time.monotonic() - start,
                   source=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                   upstream=SOURCE, weights=WEIGHTS)
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary)


if __name__ == '__main__':
    main()
