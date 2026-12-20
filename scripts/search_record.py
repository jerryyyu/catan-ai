"""Search recording for policy-head training: at every ranked plan pick of a recorded seat, the candidate plans'
afterstate rows exactly as the value net received them, the search's score terms per plan and the chosen plan.

Read-only hooks. ``install(bot)`` wraps five methods of one planner instance (instance attributes only; the class,
its weights and every pinned file are untouched): ``choose`` (opens and closes a capture), ``_pick`` (the ranked
``fixed=True`` picker), ``_score_sequences`` (the plan scoring call that feeds it, with a spy on ``_logits``),
``_score_steals`` (the base world of steal plans) and ``_argmax`` (the plain and road-biased picks and the prior in
force). The hooks only observe: they return the wrapped call's own result, never call the planner's RNG, and replay
steal prefixes on ``clone(copy_rng=True)`` copies only. Recorded and unrecorded games on the same seeds play
byte-identical action traces (tests/test_search_record.py). It works for any ``joint_rank.RankedPlanner`` seat:
encoder-v2 seats, encoder-v3 seats (``tiles_value_v3.bind_planner``: rows are the v2 rows the planner scores; the
decision's v3 context ``net.rows.ctx`` is recorded so ``encoding_v3.extend(x, ctx)`` rebuilds the v3 rows exactly)
and the lazy picker (``vpto_perf_picker.LazyPicker``; see below).

Fail closed. Every recorded plan's score is recomputed from the spied logits and the reconstructed row weights and
must equal the planner's own value bit for bit; the recorded selection must equal the served pick. A mismatch raises
(the game is unhealthy and the shard refuses), so a planner whose scoring the recorder does not understand cannot
write silently wrong labels.

Record of one searched decision (one sidecar line, ``SCHEMA``; S0 ``catan-s0-search-sidecar-v1`` field names where
they exist, so ``train_tiles_policy.load_rank`` reads ``plans/first_moves/scores/chosen`` unchanged):

* ``game`` (seed), ``decision`` (0-based ordinal of recorded decisions in this game, all seats), ``seat`` (engine
  seat of the decider), ``turn``, ``phase``, ``legal`` (menu size), ``action`` (what ``choose`` returned);
* ``plans``: per candidate in the order the final ``_argmax`` received them, ``{plan, first_move, raw, road_bias,
  log_prior, penalty, final, won_weight, rows}``. ``raw`` is the value net's logit of P(win) after the plan (a
  development purchase or a steal: the log-odds of the weighted mean P(win) over its variants; ``"inf"`` for an
  immediate win); ``road_bias`` the road-race term; ``log_prior`` the u158 policy prior (log-softmax over the full
  menu) at the plan's first move; ``penalty`` = min(max_penalty, prior_weight x (peak - log_prior)); ``final`` =
  raw + road_bias - penalty, the score the picker compared (``"inf"`` / ``"-inf"`` strings for non-finite).
  ``won_weight`` is the summed weight of variants that win at once (P(win) = won_weight + sum(weight x sigmoid));
  ``rows`` is the plan's number of afterstate rows (keyed ``(game, decision, plan)`` in the arrays; null when the
  decision is uncontested or the plan wins at once);
* ``first_moves``, ``scores`` (= ``raw``: the training target; ``final`` carries the u158 penalty and is kept only
  as the audit of what the picker compared), ``chosen`` (index of the served pick), ``overridden`` /
  ``override_reason`` (the submitted action is not the pick's first move: ``end_of_turn_offer``,
  ``development_fallback`` or ``other``);
* ``prior_source``: ``search`` (the picker computed the prior and applied it), ``recorder`` (a lazy picker skipped
  it as decisive; on a seeded ``prior_fill`` share the recorder computed the same u158 prior for the record only, and
  ``prior_agrees`` = the adjusted argmax keeps the served first move) or null (skipped and not filled: mask it);
* ``kind`` (``plan``; ``offer`` when only the TO offer ranking ran), ``offers`` (the ranked trade offers with their
  value gains), ``root_row`` (the decision's root afterstate row is stored as plan -1), ``teacher`` (on a seeded
  share: the off-path wider candidate set and full first-move menu, each plan's ``raw`` and row count; the arrays
  index those plans after the searched ones and ``p_teacher`` marks them);
* ``contested``: at least two distinct first moves (only these carry rows, as S0 ``--afterstates``);
* ``encoder`` (``v2`` / ``v3``), ``v3_context`` (``encoding_v3.Context`` fields, or null), ``value_arm``,
  ``picks`` (ranked picks in this ``choose``; the last is recorded).

Afterstate rows (``x`` float16, the planner's encoder-v2 afterstate rows; ``game``, ``decision``, ``plan``,
``weight``) are the S0 ``afterstates.npz`` arrays. A plain plan has one row of weight 1; a purchase one row per
non-winning card (deck-prior weight); a steal one row per resource the victim may lose (hand share).

Hidden information: the planner sees only its actor-filtered observation; every recorded field is computed from that
view and the planner's own card-counted world. tests/test_search_record.py swaps opponents' hidden hands and
development cards and requires identical records and rows.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math

SCHEMA = 'catan-search-record-v1'
SINK = None   # the GameSink of the game this process is playing (onpolicy_rows.play sets and clears it)
# The declaration's search_record block (onpolicy_rows.play sets it per game).
OPTIONS = {'prior_fill': 0.0, 'contested_only': True, 'root_row': True, 'offers': True, 'teacher': None}
TEACHERS = ('wide_beam',)   # 'kworld' (claude/test-time-scaling) plugs in here once it is on main
ROOT_PLAN = -1


def seeded(seed, seat, turn, k, salt, fraction):
    """A deterministic per-decision draw: True on ~``fraction`` of decisions (never the play RNG)."""
    if not fraction:
        return False
    h = int.from_bytes(hashlib.sha256(f'{salt}:{seed}:{seat}:{turn}:{k}'.encode()).digest()[:8], 'big')
    return h < fraction * 2 ** 64


PLAN_ARRAYS = ('game', 'decision', 'plan', 'first_move', 'raw', 'road_bias', 'log_prior', 'final', 'chosen', 'teacher')
PLAN_DTYPES = ('int64', 'int32', 'int16', 'int16', 'float32', 'float32', 'float32', 'float32', 'bool', 'bool')


def _f(x):
    if x is None:
        return math.nan
    return float(x) if not isinstance(x, str) else (math.inf if x == 'inf' else -math.inf)


def _num(x):
    x = float(x)
    return x if math.isfinite(x) else ('inf' if x > 0 else '-inf')


def _first(seq):
    return seq[0] if seq else {'type': 'end_turn'}


def _plain(value):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class GameSink:
    """The records and afterstate rows of one game (every recording seat of it, in decision order)."""

    def __init__(self, seed):
        self.seed = seed
        self.records, self.x, self.meta, self.plans = [], [], [], []

    def emit(self, record, rows):
        decision = len(self.records)
        record = {'schema': SCHEMA, 'game': self.seed, 'decision': decision, **record}
        if rows is not None:
            self.x.append(rows['x'])
            self.meta.extend((self.seed, decision, p, w) for p, w in zip(rows['plan'], rows['weight'], strict=True))
        for i, plan in enumerate(record.get('plans', ())):
            self.plans.append((self.seed, decision, i, plan['first_move'], _f(plan['raw']), _f(plan['road_bias']),
                               _f(plan['log_prior']), _f(plan['final']), i == record.get('chosen'), False))
        for j, plan in enumerate((record.get('teacher') or {}).get('plans', ())):
            self.plans.append((self.seed, decision, len(record['plans']) + j, plan['first_move'], _f(plan['raw']),
                               math.nan, math.nan, math.nan, False, True))
        self.records.append(record)

    def payload(self):
        """{'lines': [bytes], 'x': float16 [n, width], 'game', 'decision', 'plan', 'weight'} (numpy arrays)."""
        import numpy as np
        x = np.concatenate(self.x) if self.x else np.zeros((0, 0), np.float16)
        if x.size and not np.isfinite(x).all():
            raise ValueError('non-finite afterstate features after the float16 cast')
        m, q = self.meta, self.plans
        cols = list(zip(*q)) if q else [()] * len(PLAN_ARRAYS)
        return {'lines': [json.dumps(r, sort_keys=True, separators=(',', ':')).encode() for r in self.records],
                'x': x, 'game': np.asarray([a for a, *_ in m], np.int64),
                'decision': np.asarray([a[1] for a in m], np.int32), 'plan': np.asarray([a[2] for a in m], np.int16),
                'weight': np.asarray([a[3] for a in m], np.float32),
                **{f'p_{k}': np.asarray(c, dt) for k, c, dt in zip(PLAN_ARRAYS, cols, PLAN_DTYPES, strict=True)}}


def pack(payload, level, *, segments=False):
    """A game's payload for the trip to the shard writer: the sidecar lines and the float16 rows deflated at
    ``level`` (rows of one decision are near-duplicates: ~64x at level 6), the small arrays as they are.
    ``segments`` (producer opt-in ``perf.reuse_deflate``, #588): the rows as one raw DEFLATE segment
    (``vpto_perf_deflate.pack_game``, 'x_seg' + 'x_adler') that the shard writer passes through into the npz member
    unchanged; the decoded member bytes equal the stock writer's, the compressed bytes do not."""
    import zlib
    x = payload['x']
    if segments:
        from scripts.vpto_perf_deflate import pack_game
        seg, adler = pack_game(x.tobytes(), level)
        packed_x = {'x_seg': seg, 'x_adler': adler}
    else:
        packed_x = {'x_z': zlib.compress(x.tobytes(), level)}
    return {'lines_z': zlib.compress(b''.join(line + b'\n' for line in payload['lines']), level),
            **packed_x, 'rows': int(x.shape[0]),
            'width': int(x.shape[1]) if x.ndim == 2 else 0, 'decisions': len(payload['lines']),
            **{k: payload[k] for k in ('game', 'decision', 'plan', 'weight', *(f'p_{a}' for a in PLAN_ARRAYS))}}


# ------------------------------------------------------------------------------------------------ row spans
def plain_spans(view, seat, scored):
    """{id(seq): [(weight, won)]} for non-steal plans, in ``OpenHexTunedPlanner._score_sequences`` row order."""
    from catan_ai.purchase_scoring import WIN_POINTS, deck_prior
    out, prior = {}, None
    for seq, _value, world in scored:
        if world.winner == seat:
            out[id(seq)] = None   # an immediate win: no row
        elif any(a['type'] == 'buy_development' for a in seq):
            prior = deck_prior(view, seat) if prior is None else prior
            total, base = sum(n for _, n in prior), world.players[seat].points
            out[id(seq)] = [(n / total, base + (card == 'victory_point') >= WIN_POINTS) for card, n in prior]
        else:
            out[id(seq)] = [(1.0, False)]
    return out


def steal_spans(seat, seqs, base_world):
    """{id(seq): [(weight, won)]} for steal plans as ``DevCardMixin._score_steals`` scores them (on RNG-isolated
    clones: the recorder never advances a shared generator)."""
    from catan_ai.engine import RESOURCES
    out = {}
    for seq in seqs:
        g = base_world.clone(copy_rng=True)
        ok = True
        for a in seq:
            if a not in g.legal_actions(seat):
                ok = False
                break
            if a is not seq[-1]:
                g.apply_trusted(seat, a)
        if not ok:
            continue
        victim = seq[-1]['victim']
        hand = dict(g.players[victim].resources)
        total = sum(n for n in hand.values() if n > 0)
        if total <= 0:
            continue
        spec = []
        for r in RESOURCES:
            n = hand.get(r, 0)
            if n <= 0:
                continue
            child = g.clone(copy_rng=True)
            child.players[victim].resources = {x: int(x == r) for x in hand}
            child.apply_trusted(seat, seq[-1])
            spec.append((n / total, child.winner == seat))
        out[id(seq)] = spec
    return out


def plan_value(spec, logits, mixture=False):
    """The planner's value of one plan from its (weight, won, logit index) spec (the same arithmetic, same order).
    ``mixture``: a steal plan, always scored as the log-odds of the weighted mean (``_score_steals``)."""
    from catan_ai.purchase_scoring import _sigmoid
    if spec is None:
        return math.inf
    if not mixture and len(spec) == 1 and spec[0][0] == 1.0 and not spec[0][1]:
        return logits[spec[0][2]]
    p = sum(w * (1.0 if won else _sigmoid(logits[i])) for w, won, i in spec)
    return math.inf if all(won for _, won, _ in spec) else math.log(max(p, 1e-12) / max(1.0 - p, 1e-12))


def tile(view, seat, scored, calls, steals):
    """(rows, [spec per plan]) with spec [(weight, won, row index)] or None; checks every plan's value bit for bit."""
    rows = [r for call_rows, _ in calls for r in call_rows]
    logits = [v for _, call_logits in calls for v in call_logits]
    is_steal = (lambda s: bool(s) and s[-1]['type'] == 'steal') if steals is not None else (lambda s: False)
    plain = plain_spans(view, seat, [t for t in scored if not is_steal(t[0])])
    stolen = steal_spans(seat, steals[1], steals[0]) if steals is not None else {}
    specs, at = {}, 0
    for group in ([t for t in scored if not is_steal(t[0])], [t for t in scored if is_steal(t[0])]):
        for seq, _value, _world in group:
            spans = plain[id(seq)] if not is_steal(seq) else stolen[id(seq)]
            if spans is None:
                specs[id(seq)] = None
                continue
            spec = []
            for w, won in spans:
                spec.append((w, won, None if won else at))
                at += 0 if won else 1
            specs[id(seq)] = spec
    if at != len(rows) or len(logits) != len(rows):
        raise ValueError(f'afterstate rows do not tile the scored plans ({at} spans, {len(rows)} rows)')
    out = []
    for seq, value, _world in scored:
        spec = specs[id(seq)]
        got = plan_value(spec, logits, mixture=is_steal(seq))
        if got != value:
            raise ValueError(f'a recorded plan score differs from the planner\'s value: {seq} {value!r} vs {got!r}')
        out.append(spec)
    return rows, out


# ------------------------------------------------------------------------------------------------ hooks
HOOKED = ('choose', '_pick', '_score_sequences', '_argmax', '_logits')


def install(bot, *, prior_fill=0.0, contested_only=True, root_row=True, offers=True, teacher=None):
    """Wrap ``bot``'s search methods with read-only recording hooks; returns ``bot``. Records go to ``SINK``.

    ``prior_fill``: the fraction of lazy-skipped priors the recorder computes for the record (seeded per decision).
    ``teacher``: None or {'kind': 'wide_beam', 'fraction', 'width', 'depth', 'full_menu'}: on a seeded fraction of
    picks, an off-path wider candidate set (and every legal first move) scored by the same value net (``raw``)."""
    if not (hasattr(bot, 'ranking') and all(callable(getattr(bot, m, None)) for m in HOOKED)):
        raise TypeError(f'search recording needs a joint_rank.RankedPlanner seat, not {type(bot).__name__}')
    if teacher is not None and teacher.get('kind') not in TEACHERS:
        raise ValueError(f'teacher kind {teacher.get("kind")!r} is not available (have {TEACHERS})')
    state = {'cap': None, 'k': 0}
    choose, pick_fn, score_fn, argmax_fn = bot.choose, bot._pick, bot._score_sequences, bot._argmax
    steal_fn = getattr(bot, '_score_steals', None)
    offers_fn = getattr(bot, 'ranked_offers', None) if offers else None

    def draw(view, seat, salt, fraction):
        return seeded(SINK.seed if SINK is not None else 0, seat, view.turn, state['k'], salt, fraction)

    def rec_choose(view, seat, *args, **kwargs):
        state['cap'] = {'view': view, 'seat': seat, 'picks': [], 'pick': None, 'offers': None}
        try:
            action = choose(view, seat, *args, **kwargs)
            cap = state['cap']
        finally:
            state['cap'] = None
        if cap['picks'] or cap['offers'] is not None:
            if SINK is None:
                raise RuntimeError('a recording seat decided outside a game sink')
            if cap['picks']:
                record, rows = build(cap['picks'][-1], action, len(cap['picks']))
            else:
                record, rows = {'kind': 'offer', 'seat': seat, 'turn': view.turn, 'phase': view.phase,
                                'legal': len(view.actions), 'action': dict(action)}, None
            if cap['offers'] is not None:
                record['offers'] = [{'offer': dict(o), 'gain': _num(g)} for g, o in cap['offers']]
            SINK.emit(record, rows)
            state['k'] += 1
        return action

    def rec_pick(view, seat, fixed=True):
        cap = state['cap']
        if cap is None or not fixed or not getattr(bot, 'ranking', False) or cap['pick'] is not None:
            return pick_fn(view, seat, fixed)
        cap['pick'] = cur = {'view': view, 'seat': seat, 'scorings': [], 'argmax': [], 'late_prior': None,
                             'ctx': _context(bot), 'fill': draw(view, seat, 'prior', prior_fill)}
        try:
            pick = pick_fn(view, seat, fixed)
        finally:
            cap['pick'] = None
        if cur['argmax']:
            cur['result'] = pick
            cap['picks'].append(cur)
        return pick

    def spied(fn, *args):
        """``fn(*args)`` with every ``_logits`` call captured: (result, [(rows, logits)])."""
        calls = []
        inner = bot.__dict__.get('_logits')
        logits_fn = bot._logits

        def spy(rows):
            out = logits_fn(rows)
            calls.append((list(rows), list(out)))
            return out
        bot._logits = spy
        try:
            return fn(*args), calls
        finally:
            if inner is None:
                del bot._logits
            else:
                bot._logits = inner

    def rec_score(view, seat, seqs, base_world=None):
        cap = state['cap']
        cur = cap and cap['pick']
        if cur is None or cur.get('scoring_open'):
            return score_fn(view, seat, seqs, base_world)
        steals = []
        cur['scoring_open'], cur['steals'] = True, steals
        try:
            out, calls = spied(score_fn, view, seat, seqs, base_world)
        finally:
            cur['scoring_open'] = False
        cur['scorings'].append((out, calls, steals[0] if steals else None, view, seat, base_world))
        return out

    def rec_steals(seat, seqs, base_world):
        cap = state['cap']
        cur = cap and cap['pick']
        if cur is not None and cur.get('scoring_open'):
            cur['steals'].append((base_world, list(seqs)))
        return steal_fn(seat, seqs, base_world)

    def rec_offers(view, seat):
        out = offers_fn(view, seat)
        cap = state['cap']
        if cap is not None:
            cap['offers'] = [(g, o) for g, o in out]
        return out

    def rec_argmax(scored):
        cap = state['cap']
        cur = cap and cap['pick']
        result = argmax_fn(scored)
        if cur is not None and not cur.get('scoring_open'):
            prior = bot.prior
            cur['argmax'].append((scored, prior))
            if (prior is None and cur['fill'] and cur['late_prior'] is None
                    and getattr(bot, 'context', None) is not None and hasattr(bot, 'scores')):
                moves = bot.context.actions   # the lazy picker's own prior call, for the record only
                cur['late_prior'] = (moves, bot.scores(bot.context, moves, False))
        return result

    def teach(cur, raw, base_world):
        """Off-path teacher plans: a wider candidate set (``width`` x ``depth``) and every legal first move, minus the
        plans already scored, scored on an RNG-isolated world with the bot's RNG swapped for a copy. Never returns
        anything to play; every mutable the call may touch is the copy."""
        view, seat = cur['view'], cur['seat']
        have = {json.dumps(s, sort_keys=True) for s, *_ in raw}
        saved_rng, saved_cfg, stolen = getattr(bot, 'rng', None), dict(bot.cfg), []
        if steal_fn is not None:
            bot._score_steals = lambda st, sq, bw: (stolen.append((bw, list(sq))), steal_fn(st, sq, bw))[1]
        try:
            if saved_rng is not None:
                bot.rng = copy.deepcopy(saved_rng)
            bot.cfg.update(width=teacher['width'], depth=teacher['depth'])
            seqs = list(type(bot)._openhex_sequences(bot, view, seat))
            if teacher.get('full_menu'):
                seqs += [[a] if a['type'] != 'end_turn' else [] for a in view.actions if a['type'] != 'offer_trade']
            fresh, seen = [], set(have)
            for s in seqs:
                key = json.dumps(s, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    fresh.append(s)
            if not fresh:
                return [], [], []
            world = base_world.clone(copy_rng=True)
            out, calls = spied(type(bot)._score_sequences, bot, view, seat, fresh, world)
        finally:
            bot.cfg.clear()
            bot.cfg.update(saved_cfg)
            if saved_rng is not None:
                bot.rng = saved_rng
            if steal_fn is not None:
                bot._score_steals = rec_steals
        rows, specs = tile(view, seat, out, calls, stolen[0] if stolen else None)
        return out, rows, specs

    def build(cur, action, n_picks):
        from scripts.joint_rank import adjust
        view, seat = cur['view'], cur['seat']
        calls = cur['argmax']
        if len(calls) not in (1, 2):
            raise ValueError(f'expected one or two argmax calls in a ranked pick, got {len(calls)}')
        raw, biased, served_prior = calls[0][0], calls[-1][0], calls[-1][1]
        found = [s for s in cur['scorings'] if s[0] is raw]
        if len(found) != 1:
            raise ValueError('the ranked argmax did not receive the captured scoring call')
        _out, lcalls, steals, sview, sseat, base_world = found[0]
        if [s for s, *_ in raw] != [s for s, *_ in biased]:
            raise ValueError('plan order changed between raw and biased scoring')
        rows, specs = tile(sview, sseat, raw, lcalls, steals)
        menu = list(view.actions)
        prior, source = served_prior, 'search' if served_prior is not None else None
        if prior is None and cur['late_prior'] is not None:
            prior, source = cur['late_prior'], 'recorder'
        adjusted = adjust(biased, *prior, bot.cfg) if prior is not None else biased
        best, selected = -math.inf, None
        served = adjusted if source == 'search' else biased
        for i, (_, v, _) in enumerate(served):
            if v > best:
                best, selected = v, i
        pick = cur['result']
        if (pick is None) != (selected is None) or (pick is not None and raw[selected][0] != pick):
            raise ValueError('reconstructed selection differs from the served pick')
        moves, scores = prior if prior is not None else (None, None)
        peak = max((scores[moves.index(_first(s))] for s, *_ in raw), default=0.0) if prior is not None else None
        contested = len({json.dumps(_first(s), sort_keys=True) for s, *_ in raw}) >= 2
        keep = contested or not contested_only
        xs, plan_ix, weights = [], [], []

        def keep_rows(i, spec, rows_of):
            if not keep or spec is None:
                return None
            live = [(w, k) for w, won, k in spec if not won]
            for w, k in live:
                xs.append(rows_of[k])
                plan_ix.append(i)
                weights.append(w)
            return len(live)

        root = None
        if keep and root_row and base_world is not None:
            from catan_ai.encoding import encode_world
            xs.append(encode_world(base_world, seat))
            plan_ix.append(ROOT_PLAN)
            weights.append(0.0)
            root = True
        plans = []
        for i, ((seq, r, _), (_, b, _), (_, final, _), spec) in enumerate(zip(raw, biased, adjusted, specs, strict=True)):
            lp = scores[moves.index(_first(seq))] if prior is not None else None
            plans.append({'plan': [dict(a) for a in seq],
                          'first_move': menu.index(_first(seq)) if _first(seq) in menu else -1,
                          'raw': _num(r), 'road_bias': _num(b - r) if math.isfinite(r) else 0.0,
                          'log_prior': None if lp is None else _num(lp),
                          'penalty': None if lp is None else _num(min(bot.cfg['max_penalty'],
                                                                      bot.cfg['prior_weight'] * (peak - lp))),
                          'final': _num(final),
                          'won_weight': 0.0 if spec is None else sum(w for w, won, _ in spec if won),
                          'rows': keep_rows(i, spec, rows)})
        taught = None
        if teacher is not None and base_world is not None and draw(view, seat, 'teacher', teacher['fraction']):
            t_out, t_rows, t_specs = teach(cur, raw, base_world)
            taught = {'kind': teacher['kind'], 'width': teacher['width'], 'depth': teacher['depth'],
                      'full_menu': bool(teacher.get('full_menu')), 'plans': []}
            for j, ((seq, r, _), spec) in enumerate(zip(t_out, t_specs, strict=True)):
                taught['plans'].append({'plan': [dict(a) for a in seq],
                                        'first_move': menu.index(_first(seq)) if _first(seq) in menu else -1,
                                        'raw': _num(r), 'rows': keep_rows(len(plans) + j, spec, t_rows)})
        agrees = None
        if source == 'recorder':
            top, j = -math.inf, None
            for i, (_, v, _) in enumerate(adjusted):
                if v > top:
                    top, j = v, i
            agrees = j is not None and _first(raw[j][0]) == _first(pick)
        if pick is None:
            override = 'no_plan'
        elif action == _first(pick):
            override = None
        elif not pick:
            override = 'end_of_turn_offer' if action.get('type') == 'offer_trade' else 'development_fallback'
        else:
            override = 'other'
        ctx = cur['ctx']
        record = {'kind': 'plan', 'seat': seat, 'turn': view.turn, 'phase': view.phase, 'legal': len(menu),
                  'action': dict(action), 'plans': plans, 'first_moves': [p['first_move'] for p in plans],
                  'scores': [p['raw'] for p in plans], 'chosen': selected,
                  'overridden': override is not None, 'override_reason': override,
                  'prior_source': source, 'prior_agrees': agrees, 'contested': contested, 'root_row': root,
                  'teacher': taught, 'encoder': 'v2' if ctx is None else 'v3', 'v3_context': ctx,
                  'value_arm': getattr(bot, 'VALUE_ARM', None), 'picks': n_picks}
        out_rows = None
        if xs:
            import numpy as np
            out_rows = {'x': np.asarray(xs).astype(np.float16), 'plan': plan_ix, 'weight': weights}
        return record, out_rows

    bot.choose, bot._pick, bot._score_sequences, bot._argmax = rec_choose, rec_pick, rec_score, rec_argmax
    if steal_fn is not None:
        bot._score_steals = rec_steals
    if offers_fn is not None:
        bot.ranked_offers = rec_offers
    bot.search_recording = SCHEMA
    return bot


def declared_v3(bot):
    """True when the seat's value export declares encoder v3 (its meta, as ``value_swap_seat.verify`` pins it)."""
    net = getattr(bot, 'net', None)
    meta = getattr(net, 'meta', None) or getattr(getattr(net, 'inner', None), 'meta', None) or {}
    return meta.get('encoder') == 'v3'


def _context(bot):
    """The bound encoder-v3 decision context as JSON: ``net.rows.ctx`` (``tiles_value_v3.V3ServingNet``) or, for a
    wrapper that keeps the reference mapping (the fast v3 seat's native rows), ``net.rows.reference.ctx``. None for an
    encoder-v2 seat; a declared v3 seat without a bound context refuses (a v3 pick is never labelled v2)."""
    rows = getattr(getattr(bot, 'net', None), 'rows', None)
    ctx = getattr(rows, 'ctx', None)
    if ctx is None:
        ctx = getattr(getattr(rows, 'reference', None), 'ctx', None)
    if ctx is None and declared_v3(bot):
        raise ValueError('recording a declared encoder-v3 seat without its bound decision context')
    return None if ctx is None else _plain(ctx)


# ------------------------------------------------------------------------------------------------ arena seat
def seat(*, client, color, seed, arg):
    """Arena plugin: the declared seat ``arg`` (a plugin spec) with every per-game planner recorded (``install``)."""
    import importlib
    from tools.openhex.arena import parse_seat
    spec = parse_seat(arg)
    if spec['kind'] != 'plugin':
        raise ValueError(f'{arg}: search recording wraps plugin specs only')
    factory = getattr(importlib.import_module(spec['module']), spec['factory'])
    driver = factory(client=client, color=color, seed=seed, arg=spec['arg'])
    bridge = driver.bridge
    if getattr(bridge, 'factory', None) is None or bridge.policies:
        raise ValueError('search recording needs a factory bridge with no policy built yet')
    inner = bridge.factory
    bridge.factory = lambda derived_seed: install(inner(derived_seed), **OPTIONS)
    return driver
