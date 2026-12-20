"""Measure the hand tracker with hidden vs public discards on recorded OpenHex replays (read-only).

For each game, one observer seat (the lowest ``ours`` seat in the shard's ``games.jsonl.gz``) reads its
seat-filtered event stream (the pinned ``services/hidden_info.filter_event_for_player``) through the bridge's
``CountedHistory`` twice: native default (other seats' discards hidden) and ``public_discards=True`` (the
OpenHex rule). At every ``turnEnded`` each opponent's ``card_planner.resource_estimates`` hand is scored
against its true hand (that seat's own counted hand, exact). Reports the mean L1 hand error per opponent
and the "holds resource X" accuracy for both arms.

    uv run python scripts/public_discard_tracker.py --out runs/public-discards/tracker.json \
        <shard.replays.jsonl.gz>...
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.card_planner import resource_estimates  # noqa: E402
from catan_ai.engine import RESOURCES  # noqa: E402
from tools.openhex.client import hidden_info, reference  # noqa: E402
from tools.openhex.counting import CountedHistory  # noqa: E402


def games(path: Path):
    meta = {}
    with gzip.open(str(path).replace('.replays.', '.games.'), 'rt') as f:
        for line in f:
            row = json.loads(line)
            meta[row['seed']] = row
    with gzip.open(path, 'rt') as f:
        for line in f:
            replay = json.loads(line)
            yield replay, meta.get(replay['seed'])


def static_board(replay: dict) -> dict:
    """The API board (``GET /api/games/<id>/board``) from the replay's board, as ``openhex_replay_rows`` does."""
    b = replay['board']
    return {'tiles': [{'hex': t['location'], **{k: v for k, v in t.items() if k != 'location'}} for t in b['tiles']],
            'ports': [{'edge': p['vertices'], **{k: v for k, v in p.items() if k != 'vertices'}} for p in b['ports']],
            'robberHex': b.get('robber')}


def score_game(replay, meta, totals):
    order = replay['turnOrder']
    colors = [p['color'] for p in sorted(replay['players'], key=lambda p: p['seat'])]
    kinds = list(meta['seats']) if meta else [p['name'] for p in sorted(replay['players'], key=lambda p: p['seat'])]
    ours = [c for c, k in zip(colors, kinds) if k == 'ours']
    if not ours:
        return
    observer = ours[0]
    hide = hidden_info().filter_event_for_player
    api = reference().json_codec.convert_event_field_names

    def filt(event, color):   # the seat-filtered API event the live stream serves
        return api(hide(event, color))

    board = static_board(replay)
    arms = {arm: CountedHistory(order, board, observer, public_discards=arm == 'public')
            for arm in ('hidden', 'public')}
    truth = {c: CountedHistory(order, board, c, public_discards=True) for c in order}
    for seq, event in enumerate(replay['events']):
        for color, history in truth.items():
            history.update([{'seq': seq, 'event': filt(event, color)}])
        seen = filt(event, observer)
        for history in arms.values():
            history.update([{'seq': seq, 'event': seen}])
        if event['type'] != 'turnEnded':
            continue
        hands = {c: truth[c].own_hand() for c in order}
        for arm, history in arms.items():
            estimates = resource_estimates(history.frozen_tuple())
            acc = totals[arm]
            for color in order:
                if color == observer:
                    continue
                seat = history.seats.engine(color)
                est, hand = estimates[seat], hands[color]
                acc['rows'] += 1
                acc['l1'] += sum(abs(est[r] - hand[r.value]) for r in RESOURCES)
                acc['holds'] += sum((est[r] >= 0.5) == (hand[r.value] >= 1) for r in RESOURCES) / len(RESOURCES)
                acc['exact'] += all(abs(est[r] - hand[r.value]) < 0.05 for r in RESOURCES)
    totals['games'] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('shards', nargs='+', type=Path)
    args = parser.parse_args()
    start = time.time()
    totals = {'games': 0, **{arm: dict(rows=0, l1=0.0, holds=0.0, exact=0) for arm in ('hidden', 'public')}}
    for shard in args.shards:
        for replay, meta in games(shard):
            score_game(replay, meta, totals)
    summary = {arm: {'rows': t['rows'], 'mean_l1': t['l1'] / t['rows'], 'holds_accuracy': t['holds'] / t['rows'],
                     'exact_rate': t['exact'] / t['rows']} for arm, t in totals.items() if arm != 'games'}
    receipt = {
        'kind': 'public-discard-tracker-v1',
        'source_revision': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True,
                                          text=True).stdout.strip(),
        'shards': [{'path': str(s), 'sha256': hashlib.sha256(s.read_bytes()).hexdigest()} for s in args.shards],
        'games': totals['games'], 'summary': summary, 'elapsed_s': round(time.time() - start, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps(summary, indent=1), totals['games'], 'games')


if __name__ == '__main__':
    main()
