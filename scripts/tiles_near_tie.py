"""Opt-in near-tie probe of the arena float32/float64 tiles qualification (rule ``to-offer-near-tie-v1``).

``scripts/openhex_arena.bind_tiles`` calls ``near_tie`` for a fast v3 seat (``vpto_perf_v3``) whose float32 trace
differs from float64 on a qualification seed, only when the declaration opts in (``tiles_qualification.near_tie``).
The probe replays both precisions to the first diverging decision and ``judge`` accepts only a TO offer decision
whose flip is a rounding tie (within the tolerance in BOTH precisions) and whose other action is end_turn (or an
offer order tie). Reads ``vpto_perf_v3`` helpers; changes no seat."""

from scripts.vpto_perf_v3 import _sigmoid, candidates, make_fast_planner, offer_batches
NEAR_TIE_RULE = 'to-offer-near-tie-v1'


def offer_table(planner, view, seat) -> list[tuple[dict, float, float]]:
    """Every TO candidate at ``view`` as (offer action, our gain, recipient gain), scored exactly as
    ``vpto_perf_v3.ranked`` scores it but unfiltered (the near-tie probe of the arena qualification; never chooses)."""
    net = planner.net
    world = planner._world(view)
    cands = candidates(planner, world, seat)
    if not cands:
        return []

    def extend_for(s, rows):
        with net.seat_rows(s):
            return net.rows(rows)

    probs = {s: [_sigmoid(float(x)) for x in net.inner.logits(rows)]
             for s, rows in offer_batches(world, seat, cands, extend_for)}
    k = dict.fromkeys(probs, 0)
    out = []
    for give, get, rec in cands:
        k[seat] += 1
        k[rec] += 1
        action = {'type': 'offer_trade', 'recipient': rec, 'give': {r.value: n for r, n in give.items()},
                  'receive': {get.value: 1}}
        out.append((action, probs[seat][k[seat]] - probs[seat][0], probs[rec][k[rec]] - probs[rec][0]))
    return out


def near_tie(stem: str, seed: int, tolerance: float, make=None) -> dict:
    """Why the float64 and float32 traces of ``seed`` (``vpto_perf_v3.traces``) diverge, judged at the first diverging decision.

    ``make``: the seat's planner builder ``make(stem, rng, dtype)`` (default ``make_fast_planner``; the head-prior seat
    passes ``vpto_head_prior.make_head_planner`` so the probe replays that seat's own traces).

    Both games are played in lockstep until the actions differ. The divergence is a near-tie (``accepted``) only when
    it is a TO offer decision explained by rounding: every candidate whose offer predicate (``ranked``: our gain >
    TO_MARGIN and recipient gain <= our gain) flips between the precisions flips only on terms within ``tolerance``
    of zero in BOTH precisions; each diverging offer is such a flipped candidate, or both precisions offer different
    candidates that qualify in both whose our-gains differ by less than ``tolerance`` in both (an order tie). Anything
    else (no offer involved, a candidate-set mismatch, any margin >= ``tolerance``) is not accepted. The record carries
    the seed, decision index, both actions and every margin used."""
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.value_heuristics_r16 import TO_MARGIN

    games, bots = {}, {}
    for dtype in ('float64', 'float32'):
        games[dtype] = Game.new([f'value-swap-{i}' for i in range(4)], seed)
        bots[dtype] = [(make or make_fast_planner)(stem, random.Random(seed * 17 + i + 1), dtype) for i in range(4)]
    g64, g32 = games['float64'], games['float32']
    index = 0
    while g64.winner is None and g64.turn < 1000:
        seat = g64.current
        if g32.current != seat:
            return {'seed': seed, 'accepted': False, 'reason': 'seat mismatch before any action differed'}
        views = {d: Observation.for_policy(games[d], seat, bots[d][seat]) for d in games}
        acts = {d: bots[d][seat].choose(views[d], seat) for d in games}
        if json.dumps(acts['float64'], sort_keys=True) != json.dumps(acts['float32'], sort_keys=True):
            break
        g64.apply(seat, acts['float64'])
        g32.apply(seat, acts['float32'])
        index += 1
    else:
        return {'seed': seed, 'accepted': False, 'reason': 'no diverging decision found'}
    record = {'seed': seed, 'decision_index': index, 'turn': g64.turn, 'seat': seat, 'rule': NEAR_TIE_RULE,
              'tolerance': tolerance, 'action_float64': acts['float64'], 'action_float32': acts['float32'],
              'margins': [], 'accepted': False}
    tables = {d: offer_table(bots[d][seat], views[d], seat) for d in games}
    return judge(record, acts, tables, tolerance, TO_MARGIN)


def judge(record: dict, acts: dict, tables: dict, tolerance: float, margin: float) -> dict:
    """``near_tie``'s verdict on one diverging decision: ``acts`` and ``tables`` (``offer_table``) keyed by dtype."""
    record = {**record, 'margins': []}
    if [a for a, _, _ in tables['float64']] != [a for a, _, _ in tables['float32']]:
        return {**record, 'reason': 'offer candidates differ between precisions'}
    actions = [a for a, _, _ in tables['float64']]

    def qualifies(ours, theirs):
        return ours > margin and theirs <= ours

    flipped = set()
    for i, ((_, o64, t64), (_, o32, t32)) in enumerate(zip(tables['float64'], tables['float32'])):
        if qualifies(o64, t64) == qualifies(o32, t32):
            continue
        flipped.add(i)
        terms = {'our_gain_minus_margin': (o64 - margin, o32 - margin), 'our_minus_recipient_gain': (
            o64 - t64, o32 - t32)}
        for name, (v64, v32) in terms.items():
            if (v64 > 0) == (v32 > 0) and (v64 >= 0) == (v32 >= 0):
                continue
            record['margins'].append({'candidate': actions[i], 'term': name, 'float64': v64, 'float32': v32})
            if not (abs(v64) < tolerance and abs(v32) < tolerance):
                return {**record, 'reason': f'flipped term {name} is not within tolerance in both precisions'}
    chosen = {}
    for d, act in acts.items():
        if act.get('type') == 'offer_trade':
            if act not in actions:
                return {**record, 'reason': f'{d} offer is not a TO candidate'}
            chosen[d] = actions.index(act)
    if not chosen:
        return {**record, 'reason': 'no offer involved in the divergence'}
    if len(chosen) == 1 and any(act.get('type') != 'end_turn' for d, act in acts.items() if d not in chosen):
        # the TO predicate only ever replaces end_turn (openhex_tuned offer step): any other move already diverged
        return {**record, 'reason': 'the non-offer action is not end_turn'}
    if len(chosen) == 2 and chosen['float64'] not in flipped and chosen['float32'] not in flipped:
        i, j = chosen['float64'], chosen['float32']
        gaps = [abs(tables[d][i][1] - tables[d][j][1]) for d in ('float64', 'float32')]
        record['margins'].append({'candidate': actions[i], 'other': actions[j], 'term': 'our_gain_order',
                                  'float64': gaps[0], 'float32': gaps[1]})
        if not (all(qualifies(*tables[d][k][1:]) for d in tables for k in (i, j)) and max(gaps) < tolerance):
            return {**record, 'reason': 'offer order differs by more than tolerance'}
    elif any(i not in flipped for i in chosen.values()):
        return {**record, 'reason': 'a diverging offer is not a near-tie flip'}
    if not record['margins']:
        return {**record, 'reason': 'no margin explains the divergence'}
    return {**record, 'accepted': True, 'reason': 'rounding near-tie at the TO offer predicate'}

