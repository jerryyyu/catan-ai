"""Public game history as one short summary per completed turn, for the value net and the policy alike.

    turns(events, now)  -> uint8 [min(now, MAX_TURNS), WIDTH], one row per completed turn before turn ``now``, oldest first

``events`` are a seat's own observation events (``view.events`` while playing, or ``CountedHistory`` rebuilt from a
recording). Only fields every player sees are read, so the four seats of a game get the same rows (``rotate`` only puts
the observing seat first): dice, production, builds, purchases, cards played, bank and player trades, offers and answers,
who robbed whom, discard counts and hand sizes. A stolen or discarded card's type is never read, nor a bought card's.
The turn in progress is left out; most of it is already on the board, and a row can then be joined to its history by game
and turn alone. No recorded game has to be extracted again.

``Store`` holds the summaries of whole recorded games (``build``) and answers ``rows(game, turn, seat)``.

    python scripts/history_rows.py build --root ROOT --shards train-0000 ... --out DIR --workers 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
from functools import lru_cache
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VERSION = 'public-turns-v3'
MAX_TURNS = 96                      # the latest completed turns kept (median game: 68)
RES = ('brick', 'lumber', 'wool', 'grain', 'ore')
CARDS = ('knight', 'monopoly', 'year_of_plenty', 'road_building')
# columns of one seat's block
ACTOR, PRODUCED, ROAD, SETTLEMENT, CITY, BOUGHT, PLAYED = 0, 1, 6, 7, 8, 9, 10
BANK_GAVE, BANK_GOT, GAVE, GOT, OFFERED, ASKED = 14, 19, 24, 29, 34, 39
OFFERS, ACCEPTS, REJECTS, STOLE, ROBBED, DISCARDED, HAND, POINTS_UP = 44, 45, 46, 47, 48, 49, 50, 51
REFUSED, AGREED = 52, 57            # by resource: what an offer asked this seat to give, and its answer
SEAT = 62
DICE = 4 * SEAT                     # one column per roll 2-12
WIDTH = DICE + 11
_BUILT = {'build_road': ROAD, 'build_settlement': SETTLEMENT, 'build_city': CITY}


def _name(r):
    return getattr(r, 'value', r)


def turns(events, now):
    """Summaries of completed turns ``max(0, now - MAX_TURNS) .. now - 1`` in absolute seats."""
    import numpy as np
    first = max(0, now - MAX_TURNS)
    out = np.zeros((now - first, WIDTH), np.int32)
    for event, offer in answered(events):
        kind = event['action']['type']
        t = event['turn'] - first
        # OpenHex stamps an end_turn with the turn it starts, our engine with the one it ends: it adds nothing here
        if kind == 'end_turn' or t < 0 or t >= len(out):
            continue
        _add(out[t], event, kind, offer)
    return np.minimum(out, 255).astype(np.uint8)


def answered(events):
    """Each event with the latest offer made before it (what an ``accept_trade`` or ``reject_trade`` answers)."""
    offer = None
    for event in events:
        yield event, offer
        if event['action']['type'] == 'offer_trade':
            offer = event['action']


def _add(row, event, kind, offer):
    s, action = event['seat'], event['action']
    base = SEAT * s
    if kind == 'roll':
        row[base + ACTOR] = 1
        row[DICE + event['rolled'] - 2] += 1
    elif kind in _BUILT:
        row[base + _BUILT[kind]] += 1
        if kind != 'build_road':
            row[base + POINTS_UP] += 1
    elif kind == 'buy_development':
        row[base + BOUGHT] += 1
    elif kind == 'play_development':
        row[base + PLAYED + CARDS.index(action['card'])] += 1
    elif kind == 'offer_trade':
        row[base + OFFERS] += 1
        for at, side in ((OFFERED, 'give'), (ASKED, 'receive')):
            for r, n in action[side].items():
                row[base + at + RES.index(_name(r))] += int(n)
    elif kind == 'reject_trade':
        row[base + REJECTS] += 1
    elif kind == 'accept_trade':
        row[base + ACCEPTS] += 1
    if kind in ('accept_trade', 'reject_trade') and offer is not None:
        for r, n in offer['receive'].items():
            row[base + (AGREED if kind == 'accept_trade' else REFUSED) + RES.index(_name(r))] += int(n)
    elif kind == 'steal':
        row[base + STOLE] += 1
        row[SEAT * action['victim'] + ROBBED] += 1
    elif kind == 'discard':
        row[base + DISCARDED] += 1
    if kind not in ('steal', 'discard'):   # their card types are private: never read, whoever is watching
        for seat, delta in enumerate(event.get('resource_deltas') or ()):
            for r, n in delta.items():
                gain, r = n > 0, RES.index(_name(r))
                if kind == 'bank_trade':
                    row[SEAT * seat + (BANK_GOT if gain else BANK_GAVE) + r] += abs(n)
                elif kind in ('accept_trade', 'settle') or (kind == 'play_development' and action['card'] == 'monopoly'):
                    row[SEAT * seat + (GOT if gain else GAVE) + r] += abs(n)
                elif gain and kind in ('roll', 'build_settlement'):   # production, and the second settlement's grant
                    row[SEAT * seat + PRODUCED + r] += n
    for seat, n in enumerate(event['counts']):
        row[SEAT * seat + HAND] = n


@lru_cache(maxsize=4)
def _order(seat):
    import numpy as np
    blocks = [SEAT * ((seat + k) % 4) + np.arange(SEAT) for k in range(4)]
    return np.concatenate([*blocks, np.arange(DICE, WIDTH)])


def rotate(rows, seat):
    """``rows`` with ``seat``'s block first and the others in turn order, as the net's player tokens."""
    return rows[..., _order(int(seat))]


def pad(np, histories):
    """(uint8 [n, longest, WIDTH], bool mask of real turns): newest turn last, padding in front."""
    longest = max(1, max(len(h) for h in histories))
    out, mask = np.zeros((len(histories), longest, WIDTH), np.uint8), np.zeros((len(histories), longest), bool)
    for i, h in enumerate(histories):
        if len(h):
            out[i, -len(h):], mask[i, -len(h):] = h, True
    return out, mask


# ------------------------------------------------------------------------------------------------ hand-made summary
LONGEST = 50                        # the control's pool never gets smaller than this
LATELY = 8                          # two laps of the table
SUMMARY = (
    'offers', 'offers lately', *(f'offered {r} lately' for r in RES), *(f'asked for {r} lately' for r in RES),
    'accepts', 'refusals', 'share refused', *(f'refused to give {r} lately' for r in RES),
    *(f'agreed to give {r} lately' for r in RES), 'turns with a trade', 'times robbed', 'times robbed lately',
    'robberies made', 'discards', 'discards lately', 'development cards held', 'held three own turns or more',
    'own turns the oldest is held')
N_SUMMARY = len(SUMMARY)


def summarize(rows, mask):
    """float32 [n, 4 players, N_SUMMARY] from padded, rotated turn rows: only what the counted board does not hold, that
    is trade behaviour, the age of held development cards, and the steals and discards whose cards nobody else saw.

    Ages of held development cards assume the oldest is played first (as ``r20_closer_dc.held_ages``)."""
    import numpy as np
    n, longest = mask.shape
    b = rows[..., :DICE].reshape(n, longest, 4, SEAT).astype(np.float32)
    total, recent = b.sum(1), b[:, max(0, longest - LATELY):].sum(1)     # [n, 4, SEAT]
    played = b[..., PLAYED:PLAYED + 4].sum((1, 3))
    bought = b[..., BOUGHT].cumsum(1)                                    # [n, longest, 4]
    held = np.maximum(bought[:, -1] - played, 0)
    old = np.maximum((bought[:, longest - 13] if longest >= 13 else 0.) - played, 0)
    first = (bought >= played[:, None] + 1).argmax(1)                    # the turn the oldest held card was bought
    five = lambda at: recent[..., at:at + 5]  # noqa: E731
    return np.concatenate([
        total[..., [OFFERS]], recent[..., [OFFERS]], five(OFFERED), five(ASKED), total[..., [ACCEPTS, REJECTS]],
        total[..., [REJECTS]] / (total[..., [REJECTS]] + total[..., [ACCEPTS]] + 1), five(REFUSED), five(AGREED),
        (b[..., GOT:GOT + 5].sum(-1) > 0).sum(1)[..., None], total[..., [ROBBED]], recent[..., [ROBBED]],
        total[..., [STOLE]], total[..., [DISCARDED]], recent[..., [DISCARDED]], held[..., None], old[..., None],
        np.where(held > 0, (longest - first) / 4, 0)[..., None]], -1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ recorded games
def recorded_events(replay, viewer=0):
    """One seat's counted observation events of a recording, from its filtered event stream (no engine run)."""
    from tools.openhex.client import hidden_info, reference
    from tools.openhex.counting import CountedHistory
    reference()
    from openhex.json_codec import convert_event_field_names
    board = {'tiles': [{'hex': t['location'], **{k: v for k, v in t.items() if k != 'location'}}
                       for t in replay['board']['tiles']],
             'ports': [{'edge': p['vertices'], **{k: v for k, v in p.items() if k != 'vertices'}}
                       for p in replay['board']['ports']], 'robberHex': replay['board'].get('robber')}
    me = replay['turnOrder'][viewer]
    history = CountedHistory(replay['turnOrder'], board, me)
    history.update([{'seq': i, 'event': convert_event_field_names(hidden_info().filter_event_for_player(e, me))}
                    for i, e in enumerate(replay['events'])])
    return history.events


def game_turns(replay):
    """Every completed turn of a recorded game (absolute seats), not cut to ``MAX_TURNS``."""
    import numpy as np
    events = recorded_events(replay)
    last = sum(e['action']['type'] == 'end_turn' for e in events)
    out = np.zeros((last, WIDTH), np.int32)
    for event, offer in answered(events):
        kind = event['action']['type']
        if kind != 'end_turn' and event['turn'] < last:
            _add(out[event['turn']], event, kind, offer)
    return np.minimum(out, 255).astype(np.uint8)


def _game(line):
    replay = json.loads(line)
    return replay['seed'], game_turns(replay)


def build(args):
    import numpy as np
    done = json.loads((args.root / 'DONE.json').read_text())['shard_files_sha256']
    args.out.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        for shard in args.shards:
            path = args.out / f'{shard}.npz'
            raw = (args.root / f'{shard}.replays.jsonl.gz').read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != done[shard]['replays.jsonl.gz']:
                raise ValueError(f'{shard}: replays differ from DONE.json')
            lines = gzip.decompress(raw).splitlines()
            total, lines = len(lines), lines[:args.games]
            if path.exists():
                with np.load(path) as z:
                    if cache_identity(z) != (VERSION, digest, (0, len(lines)), total, len(lines)):
                        raise ValueError(f'{path}: made from another source, version or range of games')
                continue
            games, rows = zip(*pool.map(_game, lines, chunksize=16))
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, game=np.asarray(games, np.int64), length=np.asarray([len(r) for r in rows], np.int32),
                                rows=np.concatenate(rows), source=digest, version=VERSION, slice=[0, len(lines)], total=total)
            tmp.rename(path)
            print(json.dumps({'shard': shard, 'games': len(games), 'turns': int(sum(map(len, rows)))}), flush=True)


def cache_identity(z):
    """(version, sha256 of the replays, [first, end) of the games kept, games in the replays, games stored)."""
    if not {'version', 'source', 'slice', 'total'} <= set(z.files):
        return None
    return str(z['version']), str(z['source']), tuple(map(int, z['slice'])), int(z['total']), len(z['game'])


class Store:
    """History summaries of recorded games: ``rows(game, turn, seat)`` is what that seat knew at that turn.

    A store holds one split and is also the pool its control draws from: ``only`` keeps exactly the split's games.
    Each cache must cover every game of its replays, unless ``partial`` (smoke runs)."""

    def __init__(self, paths, only=None, partial=False):
        import numpy as np
        games, lengths, rows = [], [], []
        for p in paths:
            with np.load(p) as z:
                version, _, kept, total, n = cache_identity(z) or (None,) * 5
                if version != VERSION or kept != (0, n):
                    raise ValueError(f'{p}: not a {VERSION} history, or its games do not match its range')
                if n != total and not partial:
                    raise ValueError(f'{p}: holds {n} of {total} games')
                games.append(z['game'])
                lengths.append(z['length'])
                rows.append(z['rows'])
        self.data = np.concatenate(rows)
        length = np.concatenate(lengths)
        start = np.cumsum(np.r_[0, length])[:-1]
        self.at = {int(g): (int(s), int(n)) for g, s, n in zip(np.concatenate(games), start, length)}
        if len(self.at) != len(length):
            raise ValueError('a game appears twice in the history store')
        if only is not None:
            only = {int(g) for g in only}
            if not only <= self.at.keys():
                raise ValueError(f'{len(only - self.at.keys())} games have no history')
            self.at = {g: at for g, at in self.at.items() if g in only}

    def rows(self, game, turn, seat):
        start, n = self.at[int(game)]
        if turn > n:
            raise ValueError(f'game {game} has {n} completed turns, turn {turn} was asked for')
        return rotate(self.data[start + max(0, turn - MAX_TURNS):start + turn], seat)


    def batch(self, games, turns, seats):
        """``pad`` of ``rows`` for many decisions at once: (uint8 [n, longest, WIDTH], bool mask)."""
        import numpy as np
        turns, seats = np.asarray(turns, np.int64), np.asarray(seats)
        start, length = np.array([self.at[int(g)] for g in games], np.int64).reshape(-1, 2).T
        if (turns > length).any():
            raise ValueError('a turn beyond its game')
        kept = np.minimum(turns, MAX_TURNS)
        longest = max(1, int(kept.max(initial=0)))
        back = np.arange(longest, 0, -1)                       # how many turns ago each column is
        mask = back[None] <= kept[:, None]
        at = np.where(mask, (start + turns)[:, None] - back[None], 0)
        out = np.zeros((len(turns), longest, WIDTH), np.uint8)
        for seat in range(4):   # whole blocks at a time; the same as ``rotate``
            mine = np.flatnonzero(seats == seat)
            if len(mine):
                got = self.data[at[mine]]
                turned = np.empty_like(got)
                for k in range(4):
                    source = SEAT * ((seat + k) % 4)
                    turned[..., SEAT * k:SEAT * (k + 1)] = got[..., source:source + SEAT]
                turned[..., DICE:] = got[..., DICE:]
                out[mine] = turned
        out[~mask] = 0
        return out, mask

    def strangers(self, games, turns, seed):
        """(games, turns) of the control's history: for each decision another game at the same turn, fixed by (game, seed).
        Beyond the reach of the ``LONGEST`` longest games, one of those at its own last turn."""
        import numpy as np
        ids = np.array(sorted(self.at), np.int64)
        length = np.array([self.at[int(g)][1] for g in ids])
        order = np.argsort(length, kind='stable')
        ids, length = ids[order], length[order]
        if len(ids) < 2:
            raise ValueError('a control needs a second game')
        # games from ``first`` on are long enough
        first = np.minimum(np.searchsorted(length, turns), len(ids) - min(LONGEST, len(ids)))
        room = len(ids) - first
        key = ((np.asarray(games, np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ np.uint64(seed)) >> np.uint64(16)
        pick = first + (key % room.astype(np.uint64)).astype(np.int64)
        same = ids[pick] == games
        pick[same] = first[same] + (pick[same] - first[same] + 1) % room[same]
        return ids[pick], np.minimum(turns, length[pick])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    b = sub.add_parser('build')
    b.add_argument('--root', type=Path, required=True)
    b.add_argument('--shards', nargs='+', required=True)
    b.add_argument('--games', type=int, default=None, help='only the first games of each shard (smoke runs)')
    b.add_argument('--out', type=Path, required=True)
    b.add_argument('--workers', type=int, default=2)
    build(ap.parse_args(argv))


if __name__ == '__main__':
    main()
