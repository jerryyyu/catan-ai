"""Offline R14 D1 prefix filter. Install once on a fresh, private planner."""
from types import MethodType

from catan_ai.devcard_planner import DEV_COST, PREFIX_STEPS, DevCardMixin
from catan_ai.engine import COSTS


def possible(hand, seq):
    """Upper bound only. The stock planner still replays every survivor."""
    if not seq or len(seq) > PREFIX_STEPS:
        return False
    left = dict(hand)
    for move in seq:
        kind = move['type']
        if kind in ('buy_development', 'steal'):
            return False  # excluded by D1 itself
        if kind == 'bank_trade':
            # Even a port acquired during the prefix costs at least two.
            left[move['give']] -= 2
            left[move['receive']] += 1
        elif kind in ('build_city', 'build_settlement'):
            for resource, cost in COSTS[kind[6:]].items():
                left[resource] -= cost
        elif kind == 'play_development' and move['card'] == 'year_of_plenty':
            for resource in move['resources']:
                left[resource] += 1
        elif kind not in ('build_road', 'move_robber'):
            # Includes monopoly, unknown effects and future actions.
            return True
    return all(left[r] >= n for r, n in DEV_COST.items())


def install(bot, *, verify=False):
    """Keep direct buys, bank completions, original plan order and duplicates."""
    if not isinstance(bot, DevCardMixin) or not bot.D1 or bot._buy_plans.__func__ is not DevCardMixin._buy_plans:
        raise ValueError('expected a fresh D1 planner')
    original = bot._buy_plans
    bot.buy_filter_counts = [0, 0]

    def filtered(self, view, seat, seqs):
        if view.phase != 'actions':
            return original(view, seat, seqs)
        hand = view.players[seat].resources
        kept = [s for s in seqs if possible(hand, s)]
        self.buy_filter_counts[0] += len(seqs)
        self.buy_filter_counts[1] += len(kept)
        plans = original(view, seat, kept)
        if verify and plans != original(view, seat, seqs):
            raise RuntimeError('D1 purchase plans changed')
        return plans

    bot._buy_plans = MethodType(filtered, bot)
