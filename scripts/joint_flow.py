"""Paired #220 replay diagnostic. Observe trade terms only after the game."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean, stdev
import sys
import time

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_field import healthy
from scripts.joint_trade_field import TRADE
from scripts.openhex_build import verify
from tools.openhex.arena import admit, play_game, source_revision, verdict

PLAN = dict(seed=172262, boards=24, rotations=4, parent='cf698de779e4a0ab1cb14020a9902a35159e1815',
            seal='d5a336c83fe967804e2fb76a35f062ac18b55ff0ca87f062363aeff6ae4ea230',
            gate='Require healthy paired replays, identical recorded outcomes and exact hybrid traces. '
                 'Production has no stored trace hash. Descriptive only. A purchase following a trade '
                 'does not establish it needed the trade.')
BUYS = ('buildRoad', 'buildCity', 'buildSettlement', 'buyDevCard')
FIELDS = ('auto_closed', 'offers', 'confirmed', 'gave', 'received', 'net_cost', 'two_for_one', 'two_for_one_done',
          'turns_with_trade', 'turns_with_purchase_after', 'turns_with_site_or_city_after', *BUYS)


def flow(log, actor):
    """Count outbound offers only. Count a turn once even after chained trades."""
    result = Counter()
    pending = None
    rejected = set()
    trade_id = None
    traded = bought = scored = False
    for entry in log:
        if not entry['success']:
            raise ValueError('rejected submission')
        a = entry['action']
        kind = a['type']
        if entry['color'] != actor:
            # OpenHex closes a broadcast immediately after the third refusal.
            # No cancelTrade action is submitted by the proposer in that case.
            if pending and kind in ('acceptTrade', 'rejectTrade', 'withdrawTradeAnswer'):
                if trade_id is not None and trade_id != a['tradeId']:
                    raise ValueError('different standing trade')
                trade_id = a['tradeId']
                rejected.discard(entry['color'])
                if kind == 'rejectTrade':
                    rejected.add(entry['color'])
                if len(rejected) == 3:
                    result['auto_closed'] += 1
                    pending = None
            continue
        if kind == 'proposeTrade':
            if pending or a.get('counterTo') is not None:
                raise ValueError('unexpected concurrent or counter offer')
            rejected.clear()
            trade_id = None
            pending = sum(a['offering'].values()), sum(a['requesting'].values())
            result['offers'] += 1
            result['two_for_one'] += int(pending == (2, 1))
        elif kind in ('confirmTrade', 'cancelTrade'):
            if pending is None or (trade_id is not None and a['tradeId'] != trade_id):
                raise ValueError('unmatched offer')
            if kind == 'confirmTrade':
                result['confirmed'] += 1
                result['two_for_one_done'] += int(pending == (2, 1))
                result['gave'] += pending[0]
                result['received'] += pending[1]
                result['turns_with_trade'] += int(not traded)
                traded = True
            pending = None
        elif pending:
            raise ValueError('unresolved offer')
        elif kind == 'endTurn':
            traded = bought = scored = False
        elif kind in BUYS:
            result[kind] += 1
            if traded:
                result['turns_with_purchase_after'] += int(not bought)
                bought = True
                if kind in ('buildSettlement', 'buildCity'):
                    result['turns_with_site_or_city_after'] += int(not scored)
                    scored = True
    if pending:
        raise ValueError('unfinished offer')
    result['net_cost'] = result['gave'] - result['received']
    return {k: result[k] for k in FIELDS}


def reference():
    root = Path('runs/trade1')
    cfg = json.loads(TRADE.read_bytes())
    if sha256(root/'verified.json') != PLAN['seal']:
        raise ValueError('changed trade screen')
    summary = json.loads((root/'verified.json').read_bytes())
    admission = json.loads(json.dumps(admit(cfg)))
    receipts, index = {}, {}
    start, count = cfg['seeds']
    for m in cfg['matchups']:
        name = m['name']
        path = root/(name+'.json')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != summary['receipts'][name]:
            raise ValueError('changed receipt')
        r = receipts[name] = json.loads(raw)
        if (r['source'] != dict(head=PLAN['parent'], dirty=False) or r['engine_backend'] != 'cython'
                or r['config'] != cfg or r['config_sha256'] != sha256(TRADE)
                or r['matchup'] != m or r['admission'] != admission or r['openhex'] != verify()):
            raise ValueError('changed replay identity')
        rows = r['per_game']
        keys = {(s, i) for s in range(start, start+count) for i in range(4)}
        index[name] = {(g['seed'], g['rotation']): g for g in rows}
        if len(rows) != len(keys) or set(index[name]) != keys or not all(map(healthy, rows)):
            raise ValueError('invalid parent games')
    if any(summary[k] != v for k, v in verdict(cfg, receipts).items()):
        raise ValueError('changed verdict')
    return cfg, index


def check(g, old, metrics, hybrid):
    keys = ['seed','rotation','candidate_position','turn_order','seats','winner_position',
            'vp','actions','turns','candidate_won','decisions_ours']
    if hybrid:
        keys.extend(['action_trace_sha256','candidate_builds_and_trades'])
        i = g['rotation']
        def rankings(row):
            return [d for d in row['diagnostics'][i] if 'offer_count' in d]
        if (rankings(g) != rankings(old) or len(rankings(g)) != metrics['offers']
                or metrics['confirmed'] > g['candidate_builds_and_trades']['completed_trades']):
            raise ValueError('trade mismatch')
    if not healthy(g) or any(old[k] != g[k] for k in keys):
        raise ValueError('replay mismatch')


def summarize(rows, seeds, *, fields=FIELDS):
    pairs = {(r['seed'], r['rotation'], r['arm']): r['counts'] for r in rows}
    if len(rows) != len(pairs) or len(rows) != 8*len(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('incomplete pairs')
    results = {}
    for key in fields:
        a, b = [[mean(pairs[s,i,arm][key] for i in range(4)) for s in seeds]
                for arm in ('hybrid','production')]
        d = [x-y for x,y in zip(a,b,strict=True)]
        margin = 1.96*stdev(d)/len(d)**.5
        results[key] = dict(hybrid=mean(a), production=mean(b), delta=mean(d),
                            board_ci95=[mean(d)-margin, mean(d)+margin])
    return results


def run(out, smoke):
    refuse_existing(out)
    rev = source_revision()
    start = time.monotonic()
    if rev['dirty'] or BACKEND != 'cython' or os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('requires clean Cython with PYTHONHASHSEED=0')
    cfg, index = reference()
    seeds = random.Random(PLAN['seed']).sample(range(cfg['seeds'][0],sum(cfg['seeds'])), PLAN['boards'])
    if smoke:
        seeds = seeds[:1]
    rows = []
    for s in seeds:
        for i in range(4):
            for m in cfg['matchups']:
                name = m['name']
                counts = {}
                def capture(table, counts=counts, i=i):
                    counts.update(flow(table.log, table.colors[i]))
                g, _ = play_game(s, i, [m['candidate'],*m['opponents']], cfg['max_actions'],
                                 capture_replay=capture)
                check(g,index[name][s,i],counts,name=='hybrid')
                rows.append(dict(seed=s, rotation=i, arm=name, counts=counts, vp=g['vp'],
                                 winner=g['winner_position'], actions=g['actions'], turns=g['turns'],
                                 trace=g.get('action_trace_sha256'), seconds=g['seconds']))
                print(s, i, name, counts['offers'], counts['confirmed'], flush=True)
    if rev != source_revision() or cfg != reference()[0]:
        raise ValueError('changed inputs')
    report = dict(plan=PLAN, config=cfg, revision=rev, backend=BACKEND, smoke=smoke, games=rows,
                  truncated=0, elapsed_s=time.monotonic()-start, summary=None if smoke else summarize(rows,seeds))
    publish(out, lambda p:p.write_text(json.dumps(report, allow_nan=False)))
    print(sha256(out))


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] == ['--smoke'])
