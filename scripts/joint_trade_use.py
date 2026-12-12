"""Post-game resource accounting on #262. No hands are passed to a policy or saved."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import os

from catan_ai.engine import COSTS
from scripts import joint_flow as flow
from tools.openhex.client import LocalTable
from tools.openhex.state import resources

PARENT = 'ba1356ba43bae30f3099ef8dbb124901e5a44ee95fdb3828761e9f0a3bde7233'
BUYS = dict(buildCity='city', buildSettlement='settlement', buildRoad='road', buyDevCard='development')
POINTS = {'city', 'settlement'}
BASE = ('both_site', 'partner_only_site', 'own_only_site', 'own_site', 'partner_site',
           'own_dev', 'partner_dev', 'own_road', 'partner_road', 'next_new_site',
           'next_new_dev', 'next_new_road', 'own_none', 'two_for_one')
METRICS = (*BASE, *("two_" + k for k in BASE[:-1]))
PLAN = dict(parent=PARENT, gate='Descriptive only. Exact #262 games and trade counts. '
            'Card affordability ignores board legality, future rolls and timing. '
            'Next buy counts only if it was the next actor action and previously unaffordable.')


def affordable(hand):
    return {kind for kind, cost in COSTS.items() if all(hand[r] >= n for r, n in cost.items())}


def classify(own, other, following, cost):
    a, b = bool(own & POINTS), bool(other & POINTS)
    buy = BUYS.get(following)
    return dict(both_site=a and b, partner_only_site=b and not a, own_only_site=a and not b,
                own_site=a, partner_site=b, own_dev='development' in own, partner_dev='development' in other,
                own_road='road' in own, partner_road='road' in other,
                next_new_site=buy in POINTS and buy in own, next_new_dev=buy == 'development' and buy in own,
                next_new_road=buy == 'road' and buy in own, own_none=not own, two_for_one=cost == 1)


def inspect(table, seed, actor):
    # Re-execute the finished public action sequence on an independent seeded engine.
    copy = LocalTable(seed, max_actions=table.max_actions)
    def hand(color):
        player = next(p for p in copy.state.players if p.color.value == color)
        return resources({k.value: n for k, n in player.hand.items()})
    rows = []
    for j, entry in enumerate(table.log):
        action = entry['action']
        confirm = entry['color'] == actor and action['type'] == 'confirmTrade'
        if confirm:
            partner = action['partner']
            before, theirs = hand(actor), hand(partner)
        if not copy.submit(entry['color'], action)['success']:
            raise ValueError('action replay failed')
        if confirm:
            after, other = hand(actor), hand(partner)
            cost = sum(before.values())-sum(after.values())
            if cost not in (0, 1) or any(before[k]+theirs[k] != after[k]+other[k] for k in before):
                raise ValueError('unexpected resource transfer')
            following = next((e['action']['type'] for e in table.log[j+1:] if e['color'] == actor), None)
            rows.append(classify(affordable(after)-affordable(before), affordable(other)-affordable(theirs),
                                 following, cost))
    if copy.state != table.state or copy.log != table.log:
        raise ValueError('final state mismatch')
    return rows


def metrics(rows):
    counts = Counter()
    for row in rows:
        counts.update(row)
        if row["two_for_one"]:
            counts.update({"two_" + k: row[k] for k in BASE[:-1]})
    return {k: counts[k] for k in METRICS}


def run(out, smoke):
    flow.refuse_existing(out)
    start = time.monotonic()
    rev = flow.source_revision()
    path = Path('runs/flow2.json')
    if (flow.sha256(path) != PARENT or rev['dirty'] or flow.BACKEND != 'cython'
            or os.environ.get('PYTHONHASHSEED') != '0'):
        raise ValueError('wrong parent or environment')
    parent = json.loads(path.read_bytes())
    cfg, index = flow.reference()
    if cfg != parent['config'] or parent['plan'] != flow.PLAN:
        raise ValueError('changed configuration')
    rows = []
    for old in parent['games'][:8 if smoke else None]:
        s, i, name = old['seed'], old['rotation'], old['arm']
        m, = [m for m in cfg['matchups'] if m['name'] == name]
        trades = []
        def capture(table, s=s, i=i, trades=trades, old=old):
            actor = table.colors[i]
            if flow.flow(table.log, actor) != old['counts']:
                raise ValueError('flow mismatch')
            trades.extend(inspect(table, s, actor))
        g, _ = flow.play_game(s, i, [m['candidate'], *m['opponents']], cfg['max_actions'], capture_replay=capture)
        flow.check(g, index[name][s, i], old['counts'], name == 'hybrid')
        counts = metrics(trades)
        if len(trades) != old['counts']['confirmed'] or counts['two_for_one'] != old['counts']['two_for_one_done']:
            raise ValueError('wrong trade counts')
        rows.append(dict(seed=s, rotation=i, arm=name, trades=trades, counts=counts,
                         winner=g['winner_position'], seconds=g['seconds']))
        print(s, i, name, len(trades), flush=True)
    seeds = sorted({r['seed'] for r in rows})
    summary = None if smoke else flow.summarize(rows, seeds, fields=METRICS)
    if flow.sha256(path) != PARENT or flow.source_revision() != rev or cfg != flow.reference()[0]:
        raise ValueError('changed inputs')
    report = dict(plan=PLAN, revision=rev, config=cfg, backend=flow.BACKEND, smoke=smoke, games=rows,
                  truncated=0, elapsed_s=time.monotonic()-start, summary=summary)
    flow.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(flow.sha256(out))


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] == ['--smoke'])
