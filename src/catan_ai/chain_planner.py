"""Multi-acquisition turn plans with conservative public bank availability."""

from .engine import Resource


def bank_floor(view):
    other_cards = sum(p.resource_count for s, p in enumerate(view.players) if s != view.seat)
    floor = {r: max(0, 19 - view.players[view.seat].resources[r] - other_cards) for r in Resource}
    for action in view.actions:
        if action['type'] == 'bank_trade':
            r = Resource(action['receive'])
            floor[r] = max(floor[r], 1)
        elif action['type'] == 'play_development' and action['card'] == 'year_of_plenty':
            for r in Resource:
                floor[r] = max(floor[r], action['resources'].count(r.value))
    return floor


def supported(action, floor):
    if action['type'] == 'bank_trade':
        return floor[Resource(action['receive'])] >= 1
    if action['type'] == 'play_development' and action['card'] == 'year_of_plenty':
        return all(action['resources'].count(r.value) <= floor[r] for r in Resource)
    return action['type'] in ('build_city', 'build_settlement', 'build_road', 'buy_development') or (
        action['type'] == 'play_development' and action['card'] == 'road_building')
