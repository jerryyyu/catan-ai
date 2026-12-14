"""D3: card -> bank/port trades -> build plans for Release 14's D2 dev-card planner. Arena candidate only; never served.

``devcard_planner`` (Release 14 = ``planner_hybrid_158k_d12``) is pinned by the economic checkpoint's source map, so
this module never edits it: ``CardTradeMixin`` subclasses ``DevCardMixin`` and ``compose`` puts it in front of the
same served base (``hybrid_serving.resolve``: same pins, weights and picker). With ``D3`` off it is ``DevCardMixin``
action for action (no method below does anything new unless ``D3`` is set).

* **D3 (card -> trade -> build).** D2 turns a monopoly / Year of Plenty play into ``[play]``, ``[play, city |
  settlement]`` and ``[play, buy]`` only. With D3 on, for every monopoly and Year of Plenty choice (each resource,
  each pair, so a choice with a small immediate yield that completes a build after trades is covered), after
  applying it on the chooser's card-counted world (``_world``) and for each target in ``TARGETS`` that the post-play
  hand does not already afford: every shortest list of at most ``TRADE_STEPS`` bank/port trades at ``view.rates``
  that never gives a card the target needs (each trade receives one missing card), each step legal on the world,
  then the build: every legal ``build_city`` / ``build_settlement`` vertex (as D2 picks builds from the post-play
  legal set) or the purchase (from the public deck count, as D2 and D1 do; the card-counted world has no deck).
  Plans are scored exactly as D2's: the value net over the plan (the purchase marginalized over the deck estimate).
* **Follow-through.** When the chosen plan is a D3 plan (the play, then a trade), its remaining steps are stored, as
  D2 stores a chosen knight or Road Building plan. On each later decision of the same turn and seat in the actions
  phase, the next step is played while it is legal and the whole remainder still replays legally on the card-counted
  world built from the current view (our exact hand, so a monopoly that yielded less than estimated drops the plan);
  otherwise the plan is dropped and the release decides.

Every plan is built on the card-counted world, so no decision reads hidden information.
"""
from __future__ import annotations

import math

from .devcard_planner import BUY, SWITCHES as D12_SWITCHES, DevCardMixin, _deck_left, _key
from .engine import COSTS, RESOURCES

NAMES = {'planner_hybrid_158k_d123': 'D1+D2+D3'}
SWITCHES = D12_SWITCHES + ('D3',)
# Declared 2026-12-14 before any game.
TRADE_STEPS = 3                                   # bank/port trades after the play, at most (revised 2026-12-14
                                                  # before any screen game: 4ac48aee needs 3)
TARGETS = ('city', 'settlement', 'development')   # what the trades complete
TRADE_PLAYS = ('monopoly', 'year_of_plenty')
BUILD = {'city': 'build_city', 'settlement': 'build_settlement'}


def completions(hand, cost, rates, steps=None):
    """Every shortest bank/port trade list (``{'type': 'bank_trade', 'give', 'receive'}``) turning ``hand`` into one
    that affords ``cost``, at most ``steps`` trades, never giving a resource below what ``cost`` needs; [] if none.
    Each trade receives one missing card, so the list is exactly as long as the (rounded-up) shortfall."""
    # The card-counted world's hand can be fractional after a monopoly (opponents' hands are estimates).
    steps = TRADE_STEPS if steps is None else steps
    missing = [r for r in RESOURCES for _ in range(max(0, math.ceil(cost.get(r, 0) - hand[r])))]
    if not 1 <= len(missing) <= steps:
        return []
    out, seen = [], set()

    def rec(h, need, done):
        if not need:
            k = _key(done)
            if k not in seen:
                seen.add(k)
                out.append(done)
            return
        want = need[0]
        for give in RESOURCES:
            rate = rates[give]
            if give == want or h[give] - cost.get(give, 0) < rate:
                continue
            h2 = dict(h)
            h2[give] -= rate
            h2[want] += 1
            rec(h2, need[1:], done + [{'type': 'bank_trade', 'give': give.value, 'receive': want.value}])
    rec(dict(hand), missing, [])
    return out


def card_trade_plans(world, seat, play, rates, deck):
    """D3 plans for one monopoly / Year of Plenty choice ``play`` on ``world`` (not modified): ``[play, *trades,
    build]`` for every target the post-play hand misses by 1..``TRADE_STEPS`` cards, each step legal in order."""
    child = world.clone()
    if play not in child.legal_actions(seat):
        return []
    child.apply_trusted(seat, play)
    if child.winner is not None or child.phase != 'actions':
        return []
    me = child.players[seat]
    out = []
    for target in TARGETS:
        if me.can_afford(target) or (target == 'development' and not deck):
            continue
        for trades in completions(me.resources, COSTS[target], rates):
            g = child.clone()
            ok = True
            for t in trades:
                if t not in g.legal_actions(seat):
                    ok = False
                    break
                g.apply_trusted(seat, t)
            if not ok or g.phase != 'actions' or not g.players[seat].can_afford(target):
                continue
            if target == 'development':
                out.append([play, *trades, dict(BUY)])
            else:
                out += [[play, *trades, b] for b in g.legal_actions(seat) if b['type'] == BUILD[target]]
    return out


def _replays(world, seat, steps, deck):
    """``steps`` legal in order on a clone of ``world`` (a final purchase: public deck count and affordability)."""
    g = world.clone()
    for i, a in enumerate(steps):
        if a == BUY:
            return i == len(steps) - 1 and deck and g.phase == 'actions' and g.players[seat].can_afford('development')
        if a not in g.legal_actions(seat):
            return False
        g.apply_trusted(seat, a)
    return True


class CardTradeMixin(DevCardMixin):
    """``DevCardMixin`` plus switch ``D3`` (needs ``D2``: D3 plans join D2's play plans)."""

    D3 = False

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.dev_stats.update({'d3_plans': 0, 'd3_chosen': 0, 'd3_followed': 0, 'd3_completed': 0, 'd3_dropped': 0})
        self._trade_plan = None

    # ----------------------------------------------------------------------------------- follow-through
    def choose(self, view, seat):
        if not self.D3:
            return super().choose(view, seat)
        step = self._follow_trade(view, seat)
        if step is not None:
            return step
        action = super().choose(view, seat)
        if view.phase == 'actions' and action.get('type') == 'play_development' and action['card'] in TRADE_PLAYS:
            pick = self._memo_pick(view, seat)
            if pick and pick[0] == action and len(pick) > 2 and pick[1]['type'] == 'bank_trade':
                self._trade_plan = (view.turn, seat, [dict(a) for a in pick[1:]])
                self.dev_stats['d3_chosen'] += 1
        return action

    def _follow_trade(self, view, seat):
        plan = self._trade_plan
        if plan is None:
            return None
        turn, owner, steps = plan
        if turn != view.turn or owner != seat or not steps:
            self._trade_plan = None
            return None
        if view.phase != 'actions':
            return None      # e.g. a trade response mid-turn: keep the plan, let the release answer
        step = steps[0]
        legal = (step == BUY and BUY in view.actions) or (step != BUY and step in view.actions)
        if not legal or not _replays(self._world(view), seat, steps, _deck_left(view)):
            self._trade_plan = None
            self.dev_stats['d3_dropped'] += 1
            return None
        self._trade_plan = (turn, owner, steps[1:]) if len(steps) > 1 else None
        self.dev_stats['d3_followed'] += 1
        if len(steps) == 1:
            self.dev_stats['d3_completed'] += 1
        return dict(step)

    def admission_identity(self):
        ident = super().admission_identity()
        ident['devcard'] = '+'.join(k for k in SWITCHES if getattr(self, k)) or 'off'
        return ident

    def _play_plans(self, view, seat):
        out = super()._play_plans(view, seat)
        if not self.D3:
            return out
        plays = [a for a in view.actions if a['type'] == 'play_development' and a['card'] in TRADE_PLAYS]
        if not plays:
            return out
        world, deck = self._world(view), _deck_left(view)
        keys = {_key(s) for s in out}
        for a in plays:
            for seq in card_trade_plans(world, seat, a, view.rates, deck):
                k = _key(seq)
                if k not in keys:
                    keys.add(k)
                    out.append(seq)
                    self.dev_stats['d3_plans'] += 1
        return out


def compose(base, switches):
    """``base`` with ``CardTradeMixin`` in front and the switches in ``switches`` ('D1+D2+D3', 'D1+D2', ...)."""
    on = set(filter(None, switches.split('+')))
    if on - set(SWITCHES):
        raise ValueError(f'unknown devcard switches {switches!r}')
    if 'D3' in on and 'D2' not in on:
        raise ValueError('D3 extends the D2 play plans and needs D2')
    name = 'DevCard_' + ('_'.join(k for k in SWITCHES if k in on) or 'off') + '_' + base.__name__
    return type(name, (CardTradeMixin, base), {k: k in on for k in SWITCHES})


def make(switches, rng=None, read_history=None):
    """Release 13 (same pins, weights and picker as ``devcard_planner.make``) with the switches on."""
    from .hybrid_serving import PICKER, PRIMARY, resolve
    if not set(filter(None, switches.split('+'))):
        raise ValueError('a devcard variant needs at least one switch')
    base, model, digest = resolve(PRIMARY)
    bot = compose(base, switches)(rng, model, PICKER.copy(), read_history)
    bot.joint_sha256 = digest
    return bot
