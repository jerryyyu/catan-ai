"""Look-ahead in the setup: Release 24, whose four opening decisions are first played out to the end of the game.

Release 24 places by c02v's view of the finished setup (``value_placement``: P1's best spots, the rest of the setup played out,
the finished position scored). Here its own candidates, and the few more spots c02v likes best one step ahead, also get playouts:
from each, Release 24's small playout network plays all four seats to the end, with the same dice and draws for every candidate.

    alone      the candidate with the most wins
    combined   half c02v's view, half the playouts, as look-ahead weighs whole-turn plans. The playouts count for less where they
               are few: each win share is first pulled towards c02v's view by how much of it is luck (``TRUST``).

Playouts go to the better candidates: three rounds of a third of the budget each, for all, the best half and the best three. Release
24's own choice is always a candidate and is made first, so everything after the setup is exactly Release 24. Only public setup
state is read: the board and the order of the placements. The random stream is a digest of that, never the planner's generator.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import opening_playouts as ops  # noqa: E402
from scripts.value_placement import SETUP, ValuePlacementMixin  # noqa: E402

MORE = 4             # spots beyond Release 24's own eight
SHARE = 0.5          # of the playouts in ``combined``: look-ahead's WEIGHT
LUCK = 0.19          # variance of one playout at a win chance near 25%
TRUST = {'setup_settlement': 0.053, 'setup_road': 0.035}  # true gap (SD) between the playouts' and c02v's view of an option, measured
                                                          # on 128 recorded setup decisions, 2026-12-23


def placements(view):
    """Vertex, edge, vertex, ... in the order they were placed, from the public history; refused if the board disagrees."""
    done = [e['action'] for e in view.events if e['action']['type'] in ('build_settlement', 'build_road')]
    out = [a['vertex'] if a['type'] == 'build_settlement' else tuple(sorted(a['edge'])) for a in done]
    homes = {v for p in view.players for v in p.settlements}
    roads = {tuple(sorted(e)) for p in view.players for e in p.roads}
    if set(out[::2]) != homes or set(out[1::2]) != roads or len(out) != len(homes) + len(roads):
        raise ValueError('the history does not hold the placements on the board')
    return out


def option(action):
    return action['vertex'] if action['type'] == 'build_settlement' else tuple(sorted(action['edge']))


def candidates(planner, view, seat):
    """(actions with Release 24's choice first, c02v's view of each: its chance to win from the finished setup). The choice is
    worked out as ``value_placement.choose_setup`` does, from the same scores, so they are computed once."""
    from catan_ai.value_arms_serving import setup_afterstates
    from scripts import value_placement as vp
    legal, own = view.legal_actions(seat), None
    if view.phase == 'setup_settlement':
        legal, rows = setup_afterstates(planner, view, seat)
        order = lambda net: sorted(range(len(legal)), key=lambda i, v=[float(x) for x in net.logits(rows)]: (-v[i], i))  # noqa: E731
        best = order(planner.setup_net)[:vp.K]
        own = len(best)
        best += [i for i in order(planner.net) if i not in best][:MORE]
        legal = [legal[i] for i in best]
    if len(legal) == 1:
        return list(legal), [0.]
    view_of = vp.lookahead(planner, view, seat, legal)[0]
    first = max(range(own or len(legal)), key=lambda i: (view_of[i], -i))
    turn = [first, *(i for i in range(len(legal)) if i != first)]
    return [dict(legal[i]) for i in turn], [view_of[i] for i in turn]


def scores(view_of, wins, games, phase, how):
    """Each option's score from c02v's view and its playouts. Options never played out have none."""
    share = [w / n if n else None for w, n in zip(wins, games)]
    if how == 'alone':
        return [-1. if s is None else s for s in share]
    played = [i for i, s in enumerate(share) if s is not None]
    offset = sum((share[i] - view_of[i]) * games[i] for i in played) / sum(games[i] for i in played)
    spread = TRUST[phase] ** 2
    return [v if share[i] is None else v + SHARE * spread / (spread + LUCK / games[i]) * (share[i] - v - offset)
            for i, v in enumerate(view_of)]


def look(player, view, placed, options, view_of, budget, how, salt=''):
    """(index of the option to play, wins, games) after ``budget`` playouts."""
    seed = ops.seed_of('setup', salt, view.seat, placed, [(str(t.resource), t.number) for t in view.board.tiles])
    wins, games, left = [0] * len(options), [0] * len(options), list(range(len(options)))
    for part, keep in enumerate((len(options), max(3, (len(options) + 1) // 2), 3)):
        if part:
            now = scores(view_of, wins, games, view.phase, how)
            left = sorted(left, key=lambda i: (-now[i], i))[:keep]
        n = max(1, budget // 3 // len(left))
        won = player.play(view.board, placed, [options[i] for i in left], n, seed + part).sum(1)
        for i, w in zip(left, won):
            wins[i] += int(w)
            games[i] += n
    now = scores(view_of, wins, games, view.phase, how)
    return max(left, key=lambda i: (now[i], -i)), wins, games      # one that kept its playouts to the end


class SetupLookMixin:
    """In front of the finished Release 24 planner."""

    setup_budget, setup_how = 1000, 'combined'

    def choose(self, view, seat):
        if view.phase not in SETUP:
            return super().choose(view, seat)
        super(ValuePlacementMixin, self).choose(view, seat)        # keeps the planner's state as in Release 24
        actions, view_of = candidates(self, view, seat)
        k = 0
        if len(actions) > 1:
            k, _, _ = look(self._opening, view, placements(view), [option(a) for a in actions], view_of, self.setup_budget, self.setup_how)
        self.setup_stats['looked'] += 1
        self.setup_stats['changed'] += k != 0
        return dict(actions[k])

    def admission_identity(self):
        return {**super().admission_identity(), 'setup_lookahead': {
            'how': self.setup_how, 'playouts': self.setup_budget, 'more': MORE, 'share': SHARE, 'trust': TRUST,
            'engine_sha256': ops.sources()}}


def make_planner(arg, rng, dtype=None, how='combined', budget=1000):
    """Release 24 with look-ahead in the setup as well."""
    from scripts.lookahead import make_look_planner
    from scripts.vpto_trade_rules import rebind_choose
    if how not in ('alone', 'combined') or budget < 3:
        raise ValueError(f'no setup look-ahead {how!r} with {budget} playouts')
    bot = make_look_planner(arg, rng, dtype, arm='R23')
    bot.__class__ = type(f'SetupLook_{type(bot).__name__}', (SetupLookMixin, type(bot)), {})
    bot.setup_how, bot.setup_budget = how, budget
    bot._opening = ops.Player()
    bot.setup_stats = {'looked': 0, 'changed': 0}
    return rebind_choose(bot)


# ------------------------------------------------------------------------------------------------ how repeatable it is
def measured(job):
    """One setup decision of a recorded game: c02v's view, two halves of playouts of every option, and two looks at each budget."""
    import json
    import random
    from scripts import opening_rows as op
    line, index, budgets, half = job
    replay, setter, seen = json.loads(line), op.Setter(), []
    take = setter.choose
    setter.choose = lambda view, seat: seen.append(view) or take(view, seat)
    op.positions(replay, setter)
    view = seen[index]
    bot = _BOT[0] if _BOT else _BOT.append(make_planner(_stem(), random.Random(0), 'float32')) or _BOT[0]
    bot.net.bind(view)
    actions, view_of = candidates(bot, view, view.seat)
    options, placed = [option(a) for a in actions], placements(view)
    if len(options) == 1:
        return None
    halves = [bot._opening.play(view.board, placed, options, half, ops.seed_of('half', k, replay['seed'], index)).mean(1).tolist() for k in (0, 1)]
    picks = {f'{how} {n}': [look(bot._opening, view, placed, options, view_of, n, how, salt=k)[0] for k in (0, 1)]
             for how in ('alone', 'combined') for n in budgets}
    return {'seed': replay['seed'], 'index': index, 'phase': view.phase, 'view': view_of, 'halves': halves, 'picks': picks}


_BOT = []


def _stem():
    from scripts.lookahead import STEM
    return STEM


def summary(np, rows):
    """Agreement of two independent looks, how often Release 24's choice changes, and the true gap between the two views."""
    def within(p, q):
        return float(np.mean([((x - x.mean()) * (y - y.mean())).sum() / (len(x) - 1) for x, y in zip(p, q)]))
    out = {}
    for phase in SETUP:
        some = [r for r in rows if r['phase'] == phase]
        if not some:
            continue
        a, b = ([np.array(r['halves'][k]) for r in some] for k in (0, 1))
        v = [np.array(r['view']) for r in some]
        gap = within([x - w for x, w in zip(a, v)], [x - w for x, w in zip(b, v)])     # the halves' luck is independent
        out[phase] = {
            'decisions': len(some), 'true gap between the views (SD)': max(gap, 0.) ** .5,
            'true spread of the playouts (SD)': max(within(a, b), 0.) ** .5, "spread of c02v's view (SD)": within(v, v) ** .5,
            'looks': {k: {'two looks agree': float(np.mean([r['picks'][k][0] == r['picks'][k][1] for r in some])),
                          'differs from Release 24': float(np.mean([p != 0 for r in some for p in r['picks'][k]]))}
                      for k in some[0]['picks']}}
    return out


def main(argv=None):
    import argparse
    import concurrent.futures
    import gzip
    import json
    import multiprocessing
    import numpy as np
    ap = argparse.ArgumentParser(description='Repeatability of the setup look-ahead on recorded setups; plays no game.')
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--stem', default='test-0000')
    ap.add_argument('--games', type=int, required=True)
    ap.add_argument('--half', type=int, default=100, help='playouts of every option in each half')
    ap.add_argument('--budgets', type=int, nargs='+', default=[200, 3000])
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    lines = []
    with gzip.open(args.root / f'{args.stem}.replays.jsonl.gz', 'rt') as f, gzip.open(args.root / f'{args.stem}.games.jsonl.gz', 'rt') as g:
        for line, row in zip(f, g, strict=True):
            if json.loads(row)['seats'] == ['ours'] * 4 and len(lines) < args.games:
                lines.append(line)
    jobs = [(line, i % 16, args.budgets, args.half) for i, line in enumerate(lines)]
    with concurrent.futures.ProcessPoolExecutor(args.workers, multiprocessing.get_context('spawn')) as pool:
        rows = [r for r in pool.map(measured, jobs) if r]
    out = {'summary': summary(np, rows), 'playouts in each half': args.half, 'rows': rows}
    args.out.write_text(json.dumps(out))
    print(json.dumps(out['summary'], indent=1))


if __name__ == '__main__':
    main()
