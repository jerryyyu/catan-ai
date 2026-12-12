"""Ask the served policy for one OpenHex decision and translate the answer.

``Bridge.decide`` reconstructs the engine view (``state.reconstruct``), calls
``policy.choose(obs, seat)`` and returns the OpenHex action (API field names ``edge`` / ``hex``):

========================  ===========================================================
engine action             OpenHex action
========================  ===========================================================
build_settlement          ``placeInitialSettlement`` (setup) / ``buildSettlement``
build_road                ``placeInitialRoad`` (setup) / ``placeFreeRoad`` / ``buildRoad``
build_city                ``buildCity``
buy_development           ``buyDevCard``
bank_trade                ``tradeWithBank`` (``offering`` {give: rate}, ``requesting`` {receive: 1})
play_development          ``playKnight`` (``hex``: the policy's robber move on the knight, asked
                          right away) / ``playRoadBuilding`` / ``playYearOfPlenty`` / ``playMonopoly``
roll / end_turn           ``rollDice`` / ``endTurn``
move_robber / steal       ``moveRobber`` (``hex``) / ``stealFromPlayer`` (``target`` color)
discard (repeated)        one ``discardResources`` (``resources``)
accept/reject_trade       ``acceptTrade`` / ``rejectTrade`` (``tradeId``); a counter-offer made to
                          us on our turn is taken with ``confirmTrade``
offer_trade               ``proposeTrade`` (to every seat; the reply names our ``recipient`` and, when the
                          policy restricts them (``offer_partners``), the confirmable ``partners``)
========================  ===========================================================

Engine actions OpenHex does not allow are removed from the observation before the policy sees it
(a one-card Year of Plenty; robber hexes closed by the friendly robber; actions the server already
refused in this position). When the policy's answer is still not in that set the reply is the first
remaining action, preferring ``end_turn``/``roll``, with ``fallback`` naming the reason.
"""
from __future__ import annotations

import json
import time
import zlib
from dataclasses import replace

from catan_ai.engine import Resource
from catan_ai.observation import Observation

from .board import RESOURCE_NAME, point
from .state import SnapshotError, friendly_robber_tiles, reconstruct

POLICY = 'planner_pv2_tiles_va_t9'


def bundle(counts: dict) -> dict[str, int]:
    """Engine resource bundle -> OpenHex resource map."""
    return {RESOURCE_NAME[Resource(r)]: int(n) for r, n in counts.items() if n}


def normalized(action: dict) -> dict:
    """Engine action with its edge as a sorted list (the engine's own normal form)."""
    if 'edge' in action:
        return {**action, 'edge': sorted(int(v) for v in action['edge'])}
    return action


def action_key(action: dict) -> str:
    return json.dumps(normalized(action), sort_keys=True)


def openhex_allowed(obs: Observation, ctx: dict, game, banned=()) -> tuple[dict, ...]:
    """Engine legal actions OpenHex also allows here (see module docstring)."""
    banned = set(banned)
    tiles = friendly_robber_tiles(ctx['view'], game, ctx['board_map']) if obs.phase == 'robber' else None
    out = []
    for a in obs.actions:
        if a['type'] == 'play_development' and a['card'] == 'year_of_plenty' and len(a['resources']) != 2:
            continue
        if a['type'] == 'move_robber' and tiles is not None and a['tile'] not in tiles:
            continue
        if action_key(a) in banned:
            continue
        out.append(a)
    return tuple(out)


def preferred_fallback(actions) -> dict | None:
    for kind in ('end_turn', 'roll', 'reject_trade'):
        for a in actions:
            if a['type'] == kind:
                return a
    return actions[0] if actions else None


class Bridge:
    """One policy instance per OpenHex game, for one seat."""

    def __init__(self, policy: str = POLICY, seed: int = 0, factory=None):
        self.policy_name = policy
        self.seed = seed
        self.factory = factory
        self.policies: dict[str, object] = {}

    def policy_for(self, game_id: str):
        if game_id not in self.policies:
            seed = (self.seed * 1_000_003 + zlib.crc32(game_id.encode())) % (2 ** 31)
            if self.factory is not None:
                self.policies[game_id] = self.factory(seed)
            else:
                from catan_ai.bots import make_policy
                self.policies[game_id] = make_policy(self.policy_name, seed)
        return self.policies[game_id]

    def end_game(self, game_id: str) -> None:
        self.policies.pop(game_id, None)

    def decide(self, state: dict, me: str, board: dict | None, *, game_id: str, decision: str | None = None,
               offer: dict | None = None, trade_answers: dict | None = None, banned=()) -> dict:
        start = time.perf_counter()
        game, obs, ctx = reconstruct(state, me, board, decision=decision, offer=offer, trade_answers=trade_answers)
        policy = self.policy_for(game_id)
        seat = ctx['seat']
        allowed = openhex_allowed(obs, ctx, game, banned)
        reply = {'decision': ctx['decision'], 'engine_legal': len(obs.actions), 'allowed': len(allowed)}
        if ctx['decision'] == 'discard':
            reply.update(self._discard(game, policy, seat, ctx))
        else:
            view = replace(obs, actions=allowed)
            setup_log = getattr(policy, 'diagnostics', {}).get('setup')
            before = len(setup_log) if isinstance(setup_log, list) else None
            action = normalized(policy.choose(view, seat))
            if before is not None and len(setup_log) > before:
                # Opening-search receipts (Codex HOLD @e651c6b): mode, ranking, fallback and timing per decision.
                reply['opening'] = {**setup_log[-1], 'identity': policy.diagnostics.get('identity')}
            if action.get('type') != 'offer_trade' and action not in allowed:
                chosen = preferred_fallback(allowed)
                if chosen is None:
                    raise SnapshotError(f'no OpenHex-allowed action in {ctx["decision"]}')
                reply['fallback'] = f'policy chose {action} outside the OpenHex-allowed set'
                action = chosen
            reply.update(self._translate(action, game, policy, seat, ctx))
        reply['think_ms'] = round(1000 * (time.perf_counter() - start), 2)
        return reply

    def _discard(self, game, policy, seat, ctx):
        chosen = {}
        while game.phase == 'discard' and seat in game.discard_remaining:
            obs = replace(Observation.from_game(game, seat, include_events=False), events=ctx['events'])
            action = policy.choose(obs, seat)
            if action not in obs.actions:
                action = max(obs.actions, key=lambda a: obs.players[seat].resources[Resource(a['resource'])])
                chosen.setdefault('_fallback', 0)
            chosen[action['resource']] = chosen.get(action['resource'], 0) + 1
            game.apply(seat, action)
        out = {}
        if chosen.pop('_fallback', None) is not None:
            out['fallback'] = 'discard step outside the legal set'
        out.update(engine_action={'type': 'discard', 'resources': chosen},
                   action={'type': 'discardResources', 'resources': bundle(chosen)})
        return out

    def _translate(self, action: dict, game, policy, seat, ctx) -> dict:
        m, seats = ctx['board_map'], ctx['seats']
        e2v, e2e = m.engine_to_vertex, m.engine_to_edge
        kind = action['type']
        decision = ctx['decision']
        out = {'engine_action': action}

        def edge(pair):
            a, b = e2e[tuple(sorted(pair))]
            return [point(a), point(b)]

        if kind == 'build_settlement':
            name = 'placeInitialSettlement' if decision == 'setup_settlement' else 'buildSettlement'
            out['action'] = {'type': name, 'vertex': point(e2v[action['vertex']])}
        elif kind == 'build_city':
            out['action'] = {'type': 'buildCity', 'vertex': point(e2v[action['vertex']])}
        elif kind == 'build_road':
            name = {'setup_road': 'placeInitialRoad', 'free_roads': 'placeFreeRoad'}.get(decision, 'buildRoad')
            out['action'] = {'type': name, 'edge': edge(action['edge'])}
        elif kind == 'buy_development':
            out['action'] = {'type': 'buyDevCard'}
        elif kind == 'bank_trade':
            give = Resource(action['give'])
            out['action'] = {'type': 'tradeWithBank', 'offering': {RESOURCE_NAME[give]: game.trade_rate(seat, give)},
                             'requesting': {RESOURCE_NAME[Resource(action['receive'])]: 1}}
        elif kind == 'play_development':
            card = action['card']
            if card == 'knight':
                out['action'] = self._knight(action, game, policy, seat, ctx, out)
            elif card == 'road_building':
                out['action'] = {'type': 'playRoadBuilding'}
            elif card == 'year_of_plenty':
                out['action'] = {'type': 'playYearOfPlenty',
                                 'resources': [RESOURCE_NAME[Resource(r)] for r in action['resources']]}
            elif card == 'monopoly':
                out['action'] = {'type': 'playMonopoly', 'resource': RESOURCE_NAME[Resource(action['resource'])]}
            else:
                raise SnapshotError(f'unplayable card {card}')
        elif kind == 'roll':
            out['action'] = {'type': 'rollDice'}
        elif kind == 'end_turn':
            out['action'] = {'type': 'endTurn'}
        elif kind == 'move_robber':
            out['action'] = {'type': 'moveRobber', 'hex': point(m.tile_to_hex[action['tile']])}
        elif kind == 'steal':
            out['action'] = {'type': 'stealFromPlayer', 'target': seats.color(action['victim'])}
        elif kind in ('accept_trade', 'reject_trade'):
            offer = ctx['offer']
            if kind == 'accept_trade':
                take = offer.get('counterTo') is not None
                out['action'] = {'type': 'confirmTrade' if take else 'acceptTrade', 'tradeId': offer['tradeId']}
            else:
                out['action'] = {'type': 'rejectTrade', 'tradeId': offer['tradeId']}
        elif kind == 'offer_trade':
            out['action'] = {'type': 'proposeTrade', 'offering': bundle(action['give']),
                             'requesting': bundle(action['receive'])}
            out['recipient'] = seats.color(action['recipient'])
            gate = getattr(policy, 'offer_partners', None)   # critic arms only (catan_ai.critic_trades)
            partners = gate(action) if callable(gate) else None
            if partners is not None:
                out['partners'] = [seats.color(s) for s in partners]
        else:
            raise SnapshotError(f'unsupported engine action {kind}')
        return out

    @staticmethod
    def _knight(action, game, policy, seat, ctx, out):
        """playKnight carries the robber hex: apply the knight locally and ask for the robber move."""
        game.apply(seat, action)
        if game.phase == 'finished':
            # Largest Army won the game on the knight; OpenHex still moves the robber with it.
            game.winner, game.phase = None, 'robber'
        obs = replace(Observation.from_game(game, seat, include_events=False), events=ctx['events'])
        tiles = friendly_robber_tiles(ctx['view'], game, ctx['board_map'])
        allowed = tuple(a for a in obs.actions if tiles is None or a['tile'] in tiles)
        if not allowed:
            return {'type': 'playKnight'}  # friendly robber with every hex closed: no location
        move = normalized(policy.choose(replace(obs, actions=allowed), seat))
        if move not in allowed:
            out['fallback'] = f'knight robber move {move} outside the OpenHex-allowed set'
            move = allowed[0]
        out['robber_action'] = move
        return {'type': 'playKnight', 'hex': point(ctx['board_map'].tile_to_hex[move['tile']])}
