"""Opt-in search probe for a dedicated serial offline worker. No server installation."""
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import current_thread, main_thread
from unittest.mock import patch

from catan_ai import planner, pv_search as pv

_ORIGINAL = pv.served_sequences
_PLANNER_SOURCE = '1150c60d9c8c0545ebc3f3c6b6cab08da6b93985a5e246be4979241640f831e8'
_SOURCE = '7204415317e66519a0541ffb70c502d9bd1469ffa0ba26e3ef8db806cdfd6e89'


def _served(planner, view, seat):
    memo = getattr(planner, '_served_tree', None)
    if memo is not None and memo[0] == id(view) and memo[1] == seat:
        return _ORIGINAL(planner, view, seat)

    legal = view.legal_actions(seat)
    root = pv.public_projection(view)
    if planner.buy_after_root and sum(e['action']['type'] == 'buy_development' for e in view.events) < 25:
        root.deck = ['unknown']
    best = {}
    frontier = [(root, [], legal, None)]
    nodes = 0
    for depth in range(3):
        successors = []
        for game, path, actions, first_key in frontier:
            for action in actions:
                kind = action['type']
                build = kind in {'build_city', 'build_settlement', 'build_road'}
                acquire = kind == 'bank_trade' or (
                    kind == 'play_development' and action['card'] in {'year_of_plenty', 'road_building'})
                buy = kind == 'buy_development'
                if not (build or buy and (depth == 0 or planner.buy_after_root) or depth == 0 and acquire):
                    continue
                nodes += 1
                child = game.clone(copy_seats=(seat,)) if buy else game.clone()
                if buy:
                    child.players[seat].pay('development')
                else:
                    child.apply_trusted(seat, action)
                score = planner._leaf(child, seat) + (planner.purchase_value if buy else 0) - .01 * (depth + 1)
                # Engine moves are read-only in this search. Carry the original JSON
                # key down the path, retaining insertion order and strict tie breaks.
                key = first_key if depth else json.dumps(action, sort_keys=True)
                expand = depth < 2 and not buy and child.winner is None
                improves = key not in best or score > best[key][0]
                if improves or expand:
                    seq = path + [action]
                    if improves:
                        best[key] = (score, seq)
                    if expand:
                        successors.append((score, child, seq, key))
                if nodes == 128:
                    return sorted(best.values(), key=lambda t: -t[0])
        if not successors:
            break
        successors.sort(key=lambda row: row[0], reverse=True)
        frontier = [(g, seq, g.legal_actions(seat), key) for _, g, seq, key in successors[:8]]
    return sorted(best.values(), key=lambda t: -t[0])


@contextmanager
def local_frontier():
    """Scope to one game. Only candidate_sequences' module lookup changes."""
    if current_thread() is not main_thread() or pv.served_sequences is not _ORIGINAL:
        raise RuntimeError('requires an isolated serial worker')
    if sha256(Path(pv.__file__).read_bytes()).hexdigest() != _SOURCE:
        raise RuntimeError('pv_search source changed, requalify before use')
    # Planner supplies the memo consumed by the original served_sequences.
    if sha256(Path(planner.__file__).read_bytes()).hexdigest() != _PLANNER_SOURCE:
        raise RuntimeError('planner source changed, requalify before use')
    with patch.object(pv, 'served_sequences', _served):
        yield
