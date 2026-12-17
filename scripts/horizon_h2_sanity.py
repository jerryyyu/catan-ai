"""Offline sanity check of the two-turn horizon (scripts/horizon_h2.py) on recorded GoodSettler-table positions.

No games. For our seat's actions-phase decisions in a recorded arena corpus (``games.jsonl`` + ``games/<id>/``
``board.json``, ``decisions.jsonl``; e.g. the R18 red-team corpus, seeds 18600000-49 x 4 rotations), each position
is rebuilt with ``tools.openhex.state.reconstruct`` (our filtered view) and decided twice on the same view by the
same seat: Release 19 (``make_r16_vp_to_v3_seat`` base) and Release 19 + H2 (``make_r19_h2_seat`` base), both on t16v3.

* plan positions (first actions decision of each of our turns, every ``--stride``-th): the fixed pick
  (``_pick``) of each arm; the plan is an expansion plan when it builds a road or a settlement;
* offer positions (our actions decisions the recorded seat answered with an offer or end_turn): each arm's ranked
  TO offers (``value_heuristics_r16.to_ranked`` vs ``horizon_h2.to_ranked_h2``); we tally the top offer's net
  wood+brick given away and the count of qualifying offers.

    python scripts/horizon_h2_sanity.py CORPUS --out OUT.json [--stride 3] [--limit 300]

Both arms read the same reconstructed view; only the arm differs. Writes per-position rows and a summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

T16V3 = 'checkpoints/value-t16v3'
EXPANSION = ('build_road', 'build_settlement')
WB = ('lumber', 'brick')


def positions(corpus: Path, stride: int, limit: int):
    from tools.openhex.state import reconstruct
    rows = {}
    for line in open(corpus / 'games.jsonl'):
        r = json.loads(line)
        if 'seed' in r:
            rows[f"{r['seed']}-r{r['rotation']}"] = r
    plan, offer = [], []
    k_plan = k_offer = 0
    for gid in sorted(rows):
        r = rows[gid]
        us = r['turn_order'][r['rotation']]
        d = corpus / 'games' / gid
        board = json.load(open(d / 'board.json'))['board']
        seen = set()
        for line in open(d / 'decisions.jsonl'):
            rec = json.loads(line)
            st = rec['state']
            if rec['decision'] != 'actions' or st.get('isSetupPhase') or st.get('winner'):
                continue
            act = (rec['reply'].get('engine_action') or {}).get('type')
            first = st['turnNumber'] not in seen
            seen.add(st['turnNumber'])
            if first:
                k_plan += 1
                if k_plan % stride == 0 and len(plan) < limit:
                    plan.append((gid, st, us, board, act))
            if act in ('offer_trade', 'end_turn'):
                k_offer += 1
                if k_offer % stride == 0 and len(offer) < limit:
                    offer.append((gid, st, us, board, act))
        if len(plan) >= limit and len(offer) >= limit:
            break
    out = []
    for kind, items in (('plan', plan), ('offer', offer)):
        for gid, st, us, board, act in items:
            game, obs, ctx = reconstruct(st, us, board, decision='actions')
            out.append((kind, gid, st['turnNumber'], obs, ctx['seat'], act))
    return out


def _wb_given(offer):
    give, get = offer['give'], offer['receive']
    return sum(give.get(r, 0) for r in WB) - sum(get.get(r, 0) for r in WB)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('corpus', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--stride', type=int, default=3)
    ap.add_argument('--limit', type=int, default=300)
    args = ap.parse_args(argv)
    from scripts import horizon_h2 as hz
    from scripts import value_heuristics_r16 as vh
    from scripts import value_swap_seat as seat
    r19 = seat.make_planner(T16V3, random.Random(1), None, seat.FACTORY_BASES['make_r16_vp_to_v3_seat'])
    h2 = seat.make_planner(T16V3, random.Random(1), None, seat.FACTORY_BASES['make_r19_h2_seat'])
    rows = []
    t0 = time.time()
    pos = positions(args.corpus, args.stride, args.limit)
    print(f'{len(pos)} positions in {time.time() - t0:.0f}s', flush=True)
    for i, (kind, gid, tn, view, s, act) in enumerate(pos):
        row = dict(kind=kind, gid=gid, tn=tn, recorded=act)
        try:
            for name, bot in (('r19', r19), ('h2', h2)):
                bot.net.bind(view)
                bot._pick_memo = None
                if kind == 'plan':
                    t = time.perf_counter()
                    pick = bot._pick(view, s) or []
                    row[name] = dict(first=(pick[0]['type'] if pick else 'end_turn'),
                                     kinds=sorted({a['type'] for a in pick}),
                                     expansion=any(a['type'] in EXPANSION for a in pick),
                                     ms=1000 * (time.perf_counter() - t))
                else:
                    t = time.perf_counter()
                    ranked = vh.to_ranked(bot, view, s) if name == 'r19' else hz.to_ranked_h2(bot, view, s)
                    top = ranked[0][1] if ranked else None
                    row[name] = dict(n=len(ranked), top=top, wb_given=_wb_given(top) if top else 0,
                                     ms=1000 * (time.perf_counter() - t))
        except Exception as exc:   # a reconstructed view the planner cannot use is skipped, counted
            row['error'] = f'{type(exc).__name__}: {str(exc)[:80]}'
        rows.append(row)
        if i % 50 == 0:
            print(i, kind, gid, tn, {k: row.get(k) for k in ('r19', 'h2', 'error')}, flush=True)
    ok = [r for r in rows if 'error' not in r]
    plan = [r for r in ok if r['kind'] == 'plan']
    off = [r for r in ok if r['kind'] == 'offer']

    def mean(xs):
        return sum(xs) / len(xs) if xs else None
    summary = dict(
        positions=len(rows), errors=len(rows) - len(ok),
        plan=dict(n=len(plan),
                  expansion_r19=sum(r['r19']['expansion'] for r in plan),
                  expansion_h2=sum(r['h2']['expansion'] for r in plan),
                  changed=sum(r['r19']['first'] != r['h2']['first'] or r['r19']['kinds'] != r['h2']['kinds'] for r in plan),
                  to_expansion=sum(r['h2']['expansion'] and not r['r19']['expansion'] for r in plan),
                  from_expansion=sum(r['r19']['expansion'] and not r['h2']['expansion'] for r in plan),
                  first_r19={k: sum(r['r19']['first'] == k for r in plan) for k in sorted({r['r19']['first'] for r in plan})},
                  first_h2={k: sum(r['h2']['first'] == k for r in plan) for k in sorted({r['h2']['first'] for r in plan})},
                  ms_r19=sorted(r['r19']['ms'] for r in plan)[len(plan) // 2] if plan else None,
                  ms_h2=sorted(r['h2']['ms'] for r in plan)[len(plan) // 2] if plan else None),
        offer=dict(n=len(off),
                   offering_r19=sum(r['r19']['n'] > 0 for r in off), offering_h2=sum(r['h2']['n'] > 0 for r in off),
                   wb_given_top_r19=sum(r['r19']['wb_given'] for r in off),
                   wb_given_top_h2=sum(r['h2']['wb_given'] for r in off),
                   wb_export_offers_r19=sum(r['r19']['wb_given'] > 0 for r in off),
                   wb_export_offers_h2=sum(r['h2']['wb_given'] > 0 for r in off),
                   wb_import_offers_r19=sum(r['r19']['wb_given'] < 0 for r in off),
                   wb_import_offers_h2=sum(r['h2']['wb_given'] < 0 for r in off),
                   mean_n_r19=mean([r['r19']['n'] for r in off]), mean_n_h2=mean([r['h2']['n'] for r in off]),
                   ms_r19=sorted(r['r19']['ms'] for r in off)[len(off) // 2] if off else None,
                   ms_h2=sorted(r['h2']['ms'] for r in off)[len(off) // 2] if off else None),
        elapsed_s=time.time() - t0)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
