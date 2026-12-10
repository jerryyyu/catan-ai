"""Imitation data for OpenHex ladder-bot clones: every decision a target bot took in the public 4p replays.

Selection and split are the converter's (``openhex_replay_rows.select`` on the declared ``openhex`` block, checked
against the declared ``roots``/``split``), so the clone's test games are exactly OH1's held-out games. Each
selected game with a seat played by a bot of a declared clone pool is re-run through the pinned reference engine
(the converter's ``action_for``/``ScriptedRng``/``check_invariants``; every emitted event must equal the log).
Before every action a pool bot takes, the acting seat's filtered view is built exactly as the converter does
(``filter_state_for_player`` -> strip/rename -> ``tools/openhex/state.reconstruct``), the OpenHex-allowed engine
actions come from ``decide.openhex_allowed``, and ``tools/openhex/clone.Featurizer`` enumerates the candidates and
their features (the same code the plugin plays with). The logged action is mapped to its candidate.

Decision types (``clone.DECISIONS``) from the logged action: setup settlement/road, roll (``rollDice`` or a card
before it), actions (builds, purchases, card plays, bank trades, end turn, ``proposeTrade``), free roads, robber
(``moveRobber`` and the robber hex of ``playKnight``), steal, discard, trade response (accept/reject of an offer
made to us, including a counter-offer answered on our turn) and offer settle (confirm with an acceptor or cancel,
when our offer has at least one acceptor). A logged decision that cannot be mapped to a candidate is counted and
listed by reason (``unmapped``), never dropped silently; actions that are not choices (a cancel with no acceptor,
leaving the game) are counted under ``not_decisions``. A decision with one candidate is kept and marked forced.

With ``--t9-test`` the served T9 bridge policy (``planner_pv2_tiles_va_t9``) also answers every test decision
(one policy per game and seat, decisions in game order, the bridge's fallbacks), giving the T9 agreement baseline.

Output (``--out``, must not exist): ``games/<index>.npz`` per game (decision arrays, candidate heads/feature rows,
float16 afterstate rows), ``games/<index>.json`` (counts and SHA-256s), ``DONE.json`` (declaration, selection,
counts per pool/split/type, unmapped reasons, offer-shape coverage, skipped games, provenance).

    openhex_clone_data.py --archive <archive> --config experiments/openhex-clone-v1.json --clone daddy-o \\
        --out runs/openhex-clone-v1/data-daddy-o --workers 8 --t9-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts', ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import openhex_replay_rows as ohr  # noqa: E402

DERIVED = ohr.DERIVED
OWN_TURN = {'placeInitialSettlement': 'setup_settlement', 'placeInitialRoad': 'setup_road',
            'moveRobber': 'robber', 'stealFromPlayer': 'steal', 'placeFreeRoad': 'free_roads'}
MAIN = ('buildSettlement', 'buildCity', 'buildRoad', 'buyDevCard', 'playKnight', 'playRoadBuilding',
        'playYearOfPlenty', 'playMonopoly', 'tradeWithBank', 'endTurn', 'rollDice', 'proposeTrade')


class Unmapped(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- fold
def fold_steps(replay: dict, on_action):
    """``openhex_replay_rows.fold`` calling ``on_action(state, action)`` before every action is executed."""
    oh = ohr.reference()
    from openhex.json_codec import _event_to_json, game_log_from_json
    config, board, turn_order, _ = game_log_from_json(replay)
    state = oh.GameState.new_game(config, board, turn_order)
    rng = ohr.ScriptedRng()
    engine = oh.OpenHexEngine(rng=rng)
    events = replay['events']
    i = 0
    while i < len(events):
        if state.winner is not None:
            raise ohr.FoldError(f'{len(events) - i} logged events after the game was won')
        j = i
        while j < len(events) and events[j]['type'] == 'tradeCancelled' and events[j].get('reason') == 'currentPlayerMoved':
            j += 1
        if j == len(events) or events[j]['type'] in DERIVED:
            raise ohr.FoldError(f'event {j}: no action precedes {events[min(j, len(events) - 1)]["type"]}')
        action, draws = ohr.action_for(oh, events[j], state)
        on_action(state, action)
        rng.queue = list(draws)
        result = engine.execute_action(state, action)
        if not result.success:
            raise ohr.FoldError(f'event {j} ({events[j]["type"]}): the reference engine refused {action.type}: {result.error}')
        if rng.queue:
            raise ohr.FoldError(f'event {j}: logged draws {rng.queue} unused')
        made = [_event_to_json(ev) for ev in result.events]
        if made != events[i:i + len(made)]:
            raise ohr.FoldError(f'event {i}: engine emitted {made[:4]}, the log has {events[i:i + len(made)][:4]}')
        state = result.state
        ohr.check_invariants(oh, state)
        i += len(made)
    if state.winner is None:
        raise ohr.FoldError('the log ends without a winner')
    return state


# ------------------------------------------------------------------------------------------------- mapping
def engine_resource(name: str) -> str:
    from tools.openhex.board import RESOURCE
    return RESOURCE[name].value


def res_map(d: dict) -> dict:
    return {engine_resource(k): int(v) for k, v in (d or {}).items() if v}


def chosen_engine(a: dict, ctx: dict, game, seat: int) -> dict:
    """The engine action of OpenHex action JSON ``a`` (``_action_to_json``) in this reconstruction."""
    from catan_ai.engine import RESOURCES
    from tools.openhex.board import cube
    from tools.openhex.decide import normalized
    m, seats = ctx['board_map'], ctx['seats']
    t = a['type']
    if t in ('placeInitialSettlement', 'buildSettlement'):
        return {'type': 'build_settlement', 'vertex': m.vertex_to_engine[cube(a['vertex'])]}
    if t == 'buildCity':
        return {'type': 'build_city', 'vertex': m.vertex_to_engine[cube(a['vertex'])]}
    if t in ('placeInitialRoad', 'buildRoad', 'placeFreeRoad'):
        return normalized({'type': 'build_road', 'edge': list(m.edge(a['vertices']))})
    if t == 'buyDevCard':
        return {'type': 'buy_development'}
    if t == 'rollDice':
        return {'type': 'roll'}
    if t == 'endTurn':
        return {'type': 'end_turn'}
    if t == 'playKnight':
        return {'type': 'play_development', 'card': 'knight'}
    if t == 'playRoadBuilding':
        return {'type': 'play_development', 'card': 'road_building'}
    if t == 'playMonopoly':
        return {'type': 'play_development', 'card': 'monopoly', 'resource': engine_resource(a['resource'])}
    if t == 'playYearOfPlenty':
        order = [r.value for r in RESOURCES]
        return {'type': 'play_development', 'card': 'year_of_plenty',
                'resources': sorted((engine_resource(r) for r in a['resources']), key=order.index)}
    if t == 'tradeWithBank':
        give, get = res_map(a['offering']), res_map(a['requesting'])
        if len(give) != 1 or len(get) != 1 or list(get.values()) != [1]:
            raise Unmapped('bank_trade_not_single')
        (g, n), = give.items()
        from catan_ai.engine import Resource
        if n != game.trade_rate(seat, Resource(g)):
            raise Unmapped('bank_trade_not_at_rate')
        return {'type': 'bank_trade', 'give': g, 'receive': next(iter(get))}
    if t == 'moveRobber':
        return {'type': 'move_robber', 'tile': m.hex_to_tile[cube(a['location'])]}
    if t == 'stealFromPlayer':
        return {'type': 'steal', 'victim': seats.engine(a['target'])}
    raise Unmapped(f'unknown_action_{t}')


def key_of(action: dict) -> str:
    from tools.openhex.decide import action_key
    if action['type'] == 'offer_trade':
        from tools.openhex.clone import offer_key
        return 'offer:' + offer_key(action['give'], action['receive'])
    if action['type'] == 'discard' and 'resources' in action:
        return 'discard:' + json.dumps({k: v for k, v in sorted(action['resources'].items()) if v})
    if action['type'] == 'settle':
        return f'settle:{action["partner"]}'
    return action_key(action)


# ------------------------------------------------------------------------------------------------- one game
class GameExtractor:
    def __init__(self, replay: dict, pool: set, max_offers: int, featurizer, t9: bool):
        self.replay = replay
        self.board = ohr.static_board(replay)
        self.names = {p['color']: p['name'] for p in replay['players']}
        self.colors = {c for c, n in self.names.items() if n in pool}
        self.max_offers, self.feat, self.t9 = max_offers, featurizer, t9
        self.made: dict[str, tuple[int, list]] = {}
        self.answers: dict[str, list[int]] = {}
        self.decisions: list[dict] = []
        self.unmapped: dict[str, int] = {}
        self.not_decisions: dict[str, int] = {}
        self.offers = {'seen': 0, 'covered': 0}
        self.t9_policies: dict[str, object] = {}

    # -- bookkeeping ------------------------------------------------------------------------------
    def count(self, table, reason):
        table[reason] = table.get(reason, 0) + 1

    def made_now(self, color, turn):
        t, keys = self.made.get(color, (None, []))
        if t != turn:
            keys = []
            self.made[color] = (turn, keys)
        return keys

    def trade_answers(self):
        return {c: list(v) for c, v in sorted(self.answers.items())}

    def t9_policy(self, color):
        if color not in self.t9_policies:
            from catan_ai.bots import make_policy
            from tools.openhex.decide import POLICY
            seed = int(hashlib.sha256(f'{self.replay["gameId"]}:{color}'.encode()).hexdigest()[:8], 16)
            self.t9_policies[color] = make_policy(POLICY, seed)
        return self.t9_policies[color]

    # -- per action -------------------------------------------------------------------------------
    def on_action(self, state, action):
        from openhex.json_codec import _action_to_json
        color = action.player.value if action.player else None
        a = _action_to_json(action)
        if color in self.colors:
            try:
                self.decide(state, color, a)
            except Unmapped as exc:
                self.count(self.unmapped, str(exc))
            except Exception as exc:  # noqa: BLE001 (listed by reason, never dropped silently)
                self.count(self.unmapped, f'error: {type(exc).__name__}: {str(exc)[:80]}')
        # bookkeeping after the decision (the decision saw the state before this action)
        if a['type'] in ('acceptTrade', 'rejectTrade'):
            trade = next((t for t in state.trades if t.trade_id == a['tradeId']), None)
            if trade is not None and trade.counter_to is None:
                row = self.answers.setdefault(color, [0, 0])
                row[0] += a['type'] == 'acceptTrade'
                row[1] += 1
        if a['type'] == 'proposeTrade' and a.get('counterTo') is None and color in self.colors:
            from tools.openhex.clone import offer_key
            self.made_now(color, state.turn_number).append(offer_key(res_map(a.get('offering')),
                                                                      res_map(a.get('requesting'))))

    def view(self, state, color):
        from openhex.json_codec import to_json
        return ohr.seat_view(to_json(state), color)

    def decide(self, state, color, a):
        t = a['type']
        if t == 'leaveGame':
            return self.count(self.not_decisions, 'leave_game')
        if t == 'withdrawTradeAnswer':
            raise Unmapped('withdraw_trade_answer')
        trade = next((x for x in state.trades if x.trade_id == a.get('tradeId')), None) if 'tradeId' in a else None
        view = self.view(state, color)
        if t in ('acceptTrade', 'rejectTrade') or (t == 'confirmTrade' and trade is not None and trade.counter_to is not None):
            offer = next(o for o in view['trades'] if o['tradeId'] == a['tradeId'])
            from tools.openhex.state import standing_offer
            chosen = {'type': 'reject_trade' if t == 'rejectTrade' else 'accept_trade'}
            return self.record(view, color, 'trade_response', chosen, offer=standing_offer(offer))
        if t == 'confirmTrade' or t == 'cancelTrade':
            if trade is None:
                raise Unmapped('settle_unknown_trade')
            if trade.counter_to is not None:
                return self.count(self.not_decisions, 'counter_cancel')
            accepting = [c.value for c in trade.accepting]
            if not accepting:
                return self.count(self.not_decisions, 'cancel_without_acceptors')
            partner = a.get('partner') if t == 'confirmTrade' else None
            return self.record(view, color, 'offer_settle', {'type': 'settle', 'partner': partner},
                               settle={'offering': res_map(_offer_map(trade.offering)),
                                       'requesting': res_map(_offer_map(trade.requesting)), 'accepting': accepting})
        if t == 'discardResources':
            return self.record(view, color, 'discard', {'type': 'discard', 'resources': res_map(a['resources'])})
        if t == 'proposeTrade':
            if a.get('counterTo') is not None:
                raise Unmapped('counter_offer')
            return self.record(view, color, 'actions', {'type': 'offer_trade', 'give': res_map(a['offering']),
                                                        'receive': res_map(a['requesting'])}, raw=a)
        if t in OWN_TURN:
            return self.record(view, color, OWN_TURN[t], None, raw=a)
        if t in MAIN:
            decision = 'actions' if view.get('dice') else 'roll'
            return self.record(view, color, decision, None, raw=a)
        raise Unmapped(f'unknown_action_{t}')

    def record(self, view, color, decision, chosen, *, offer=None, raw=None, settle=None):
        from dataclasses import replace
        from catan_ai.observation import Observation
        from tools.openhex.decide import normalized, openhex_allowed
        from tools.openhex.state import friendly_robber_tiles, reconstruct
        engine_decision = 'actions' if decision == 'offer_settle' else decision
        game, obs, ctx = reconstruct(view, color, self.board, decision=engine_decision, offer=offer,
                                     trade_answers=self.trade_answers())
        seat = ctx['seat']
        allowed = openhex_allowed(obs, ctx, game)
        if chosen is None:
            chosen = chosen_engine(raw, ctx, game, seat)
        chosen = normalized(chosen)
        obs2 = replace(obs, actions=allowed)
        made = self.made_now(color, int(view.get('turnNumber', 0))) if decision == 'actions' else []
        kw = {}
        if decision == 'actions':
            kw = {'made': list(made), 'max_offers': self.max_offers}
            if chosen['type'] == 'offer_trade':
                from tools.openhex.clone import offer_key
                k = offer_key(chosen['give'], chosen['receive'])
                self.offers['seen'] += 1
                if k in made:
                    raise Unmapped('offer_repeated_this_turn')
                if len(made) >= self.max_offers:
                    raise Unmapped('offer_over_per_turn_cap')
        elif decision == 'offer_settle':
            kw = {'offer': {'give': settle['offering'], 'receive': settle['requesting']},
                  'acceptors': [ctx['seats'].engine(c) for c in settle['accepting']]}
            if chosen['partner'] is not None:
                chosen = {'type': 'settle', 'partner': ctx['seats'].engine(chosen['partner'])}
        cands = self.feat.build(decision, obs2, seat, **kw)
        keys = [key_of(normalized(c.action)) for c in cands]
        want = key_of(chosen)
        if want not in keys:
            if chosen['type'] == 'offer_trade':
                raise Unmapped('offer_outside_candidate_shapes')
            raise Unmapped(f'chosen_not_in_candidates_{decision}')
        if chosen['type'] == 'offer_trade':
            self.offers['covered'] += 1
        t9_pick = -1
        if self.t9:
            t9_pick = self.t9_choice(color, decision, game, obs2, ctx, seat, cands, keys, settle)
        self.decisions.append({'decision': decision, 'seat': seat, 'color': color, 'bot': self.names[color],
                               'turn': int(view.get('turnNumber', 0)), 'cands': cands, 'chosen': keys.index(want),
                               't9': t9_pick})
        if raw is not None and raw['type'] == 'playKnight' and decision in ('actions', 'roll'):
            # the knight's robber hex is the robber decision that follows (Bridge._knight)
            if raw.get('location') is None:
                return self.count(self.not_decisions, 'knight_without_location')
            game.apply(seat, chosen)
            if game.phase == 'finished':
                game.winner, game.phase = None, 'robber'
            obs_r = replace(Observation.from_game(game, seat, include_events=False), events=ctx['events'])
            tiles = friendly_robber_tiles(ctx['view'], game, ctx['board_map'])
            allowed_r = tuple(x for x in obs_r.actions if tiles is None or x['tile'] in tiles)
            obs_r = replace(obs_r, actions=allowed_r)
            want = key_of(chosen_engine({'type': 'moveRobber', 'location': raw['location']}, ctx, game, seat))
            cands = self.feat.build('robber', obs_r, seat)
            keys = [key_of(c.action) for c in cands]
            if want not in keys:
                raise Unmapped('chosen_not_in_candidates_knight_robber')
            t9_pick = -1
            if self.t9:
                t9_pick = self.t9_choice(color, 'robber', game, obs_r, ctx, seat, cands, keys, None)
            self.decisions.append({'decision': 'robber', 'seat': seat, 'color': color, 'bot': self.names[color],
                                   'turn': int(view.get('turnNumber', 0)), 'cands': cands,
                                   'chosen': keys.index(want), 't9': t9_pick})

    def t9_choice(self, color, decision, game, obs, ctx, seat, cands, keys, settle) -> int:
        """Candidate index of the served T9 bridge policy's answer (-2: outside the candidate set)."""
        from copy import deepcopy
        from dataclasses import replace
        from catan_ai.engine import Resource
        from catan_ai.observation import Observation
        from tools.openhex.decide import normalized, preferred_fallback
        policy = self.t9_policy(color)
        if decision == 'offer_settle':
            # The bridge driver confirms with its intended recipient if it accepted, else the first acceptor. A logged
            # offer names no recipient, so this is exact with one acceptor and a first-acceptor proxy with two or more
            # (Codex HOLD @b63c51b, P2: openhex_clone_train.py --addendum reports agreement with and without them).
            return 1
        if decision == 'discard':
            g = deepcopy(game)
            picked = {}
            while g.phase == 'discard' and seat in g.discard_remaining:
                o = replace(Observation.from_game(g, seat, include_events=False), events=ctx['events'])
                act = policy.choose(o, seat)
                if act not in o.actions:
                    act = max(o.actions, key=lambda x: o.players[seat].resources[Resource(x['resource'])])
                picked[act['resource']] = picked.get(act['resource'], 0) + 1
                g.apply(seat, act)
            chosen = {'type': 'discard', 'resources': picked}
        else:
            chosen = normalized(policy.choose(obs, seat))
            if chosen.get('type') != 'offer_trade' and chosen not in obs.actions:
                chosen = preferred_fallback(obs.actions)
        k = key_of(chosen)
        return keys.index(k) if k in keys else -2


def _offer_map(m) -> dict:
    return {r.value: n for r, n in (m or {}).items()}


# ------------------------------------------------------------------------------------------------- arrays
def game_arrays(np, decisions, types):
    from tools.openhex.clone import FW, HEADS
    D = len(decisions)
    out = {'dtype': np.zeros(D, np.int8), 'seat': np.zeros(D, np.int8), 'turn': np.zeros(D, np.int16),
           'first': np.zeros(D, np.int64), 'n': np.zeros(D, np.int32), 'chosen': np.zeros(D, np.int32),
           't9': np.zeros(D, np.int32)}
    bots = []
    heads, xrow, feats, xs = [], [], [], []
    for k, d in enumerate(decisions):
        out['dtype'][k] = types.index(d['decision'])
        out['seat'][k], out['turn'][k] = d['seat'], d['turn']
        out['first'][k], out['n'][k] = len(heads), len(d['cands'])
        out['chosen'][k], out['t9'][k] = d['chosen'], d['t9']
        bots.append(d['bot'])
        for c in d['cands']:
            heads.append(HEADS.index(c.head))
            feats.append(c.f)
            if c.x is not None:
                xrow.append(len(xs))
                xs.append(c.x)
            else:
                xrow.append(-1)
    out['head'] = np.asarray(heads, np.int8)
    out['xrow'] = np.asarray(xrow, np.int32)
    out['f'] = np.asarray(feats, np.float32).reshape(len(heads), FW)
    out['x'] = np.asarray(xs, np.float16).reshape(len(xs), -1)
    return out, bots


_FEAT = None


def convert(job):
    """One game: (index, id, path, pool, max_offers, t9, out_dir) -> summary (arrays written to out_dir)."""
    import numpy as np
    from tools.openhex.clone import DECISIONS, Featurizer
    global _FEAT
    index, gid, path, pool, max_offers, t9, out_dir = job
    if _FEAT is None:
        _FEAT = Featurizer()
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    replay = json.loads(raw)
    started = time.monotonic()
    ex = GameExtractor(replay, set(pool), max_offers, _FEAT, t9)
    try:
        if replay.get('gameId', gid) != gid:
            raise ohr.FoldError(f'replay gameId {replay.get("gameId")} != {gid}')
        fold_steps(replay, ex.on_action)
    except Exception as exc:  # noqa: BLE001 (a failing game is listed with its reason)
        return {'index': index, 'id': gid, 'sha256': digest, 'skip': f'{type(exc).__name__}: {exc}'}
    arrays, bots = game_arrays(np, ex.decisions, DECISIONS)
    name = Path(out_dir) / f'{index}.npz'
    with name.open('xb') as stream:
        np.savez(stream, **arrays)
    by_type = {}
    for d in ex.decisions:
        row = by_type.setdefault(d['decision'], [0, 0])
        row[0] += 1
        row[1] += len(d['cands']) == 1
    summary = {'index': index, 'id': gid, 'sha256': digest, 'skip': None, 'npz_sha256': ohr_file_sha(name),
               'bots': sorted(set(bots)), 'colors': sorted(ex.colors), 'decisions': len(ex.decisions),
               'by_type': by_type, 'unmapped': ex.unmapped, 'not_decisions': ex.not_decisions, 'offers': ex.offers,
               'afterstate_rows': int(len(arrays['x'])), 'candidates': int(len(arrays['head'])),
               'decision_bots': bots, 'seconds': round(time.monotonic() - started, 2)}
    with name.with_suffix('.json').open('x') as stream:
        json.dump({k: v for k, v in summary.items() if k != 'decision_bots'}, stream)
    return summary


def ohr_file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pool_games(archive: Path, ids: list, pool: set) -> list:
    out = []
    for gid in ids:
        replay = json.loads((archive / 'replays' / f'{gid}.json').read_bytes())
        if pool & {p['name'] for p in replay['players']}:
            out.append(gid)
    return out


def run(archive: Path, cfg: dict, clone: str, out: Path, workers: int = 1, t9_test: bool = False,
        limit_ids=None, log=print) -> dict:
    from artifact_guard import producer_provenance
    import openhex_build
    engine = openhex_build.verify()
    spec = cfg['clones'][clone]
    pool = set(spec['bots'])
    sel = ohr.select(archive, cfg)
    if limit_ids is not None:
        sel = {**sel, 'ids': list(limit_ids)}
    ohr.check_declaration(cfg, sel)
    index_of = {gid: sel['first_index'] + k for k, gid in enumerate(sel['ids'])}
    test = set(sel['test'])
    games = pool_games(archive, sel['ids'], pool)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'games').mkdir()
    started, provenance = time.monotonic(), producer_provenance()
    jobs = [(index_of[g], g, str(archive / 'replays' / f'{g}.json'), sorted(pool), int(spec['max_offers_per_turn']),
             bool(t9_test and g in test), str(out / 'games')) for g in games]
    results = []
    with Pool(workers) as p:
        for k, r in enumerate(p.imap_unordered(convert, jobs, chunksize=1)):
            results.append(r)
            if (k + 1) % 25 == 0:
                log(json.dumps({'games': k + 1, 'of': len(jobs), 'seconds': round(time.monotonic() - started)}))
    results.sort(key=lambda r: r['index'])
    counts = {}
    unmapped, not_decisions, offers = {}, {}, {'seen': 0, 'covered': 0}
    for r in results:
        if r['skip']:
            continue
        split = 'test' if r['id'] in test else 'train'
        for typ, (n, forced) in r['by_type'].items():
            row = counts.setdefault(split, {}).setdefault(typ, {'decisions': 0, 'forced': 0})
            row['decisions'] += n
            row['forced'] += forced
        for table, src in ((unmapped, r['unmapped']), (not_decisions, r['not_decisions'])):
            for k, v in src.items():
                table[k] = table.get(k, 0) + v
        for k in offers:
            offers[k] += r['offers'][k]
    total = sum(v['decisions'] for s in counts.values() for v in s.values())
    done = {'config': cfg, 'clone': clone, 'pool': sorted(pool), 'games': len(results),
            'game_files': {str(r['index']): r['npz_sha256'] for r in results if not r['skip']},
            'game_ids': {str(r['index']): r['id'] for r in results},
            'source_sha256': {str(r['index']): r['sha256'] for r in results},
            'test_indices': sorted(r['index'] for r in results if r['id'] in test),
            'skipped_games': {r['id']: r['skip'] for r in results if r['skip']},
            'decisions': counts, 'decisions_total': total, 'unmapped': dict(sorted(unmapped.items())),
            'unmapped_total': sum(unmapped.values()),
            'unmapped_fraction': sum(unmapped.values()) / max(1, total + sum(unmapped.values())),
            'not_decisions': not_decisions, 'offer_shape_coverage': offers,
            'decisions_by_bot': _by_bot(results),
            't9_test_baseline': t9_test, 'game_ids_sha256': sel['game_ids_sha256'],
            'test_ids_sha256': sel['test_ids_sha256'],
            'arrays_sha256': hashlib.sha256(''.join(r['npz_sha256'] for r in results if not r['skip']).encode()).hexdigest(),
            'seconds': time.monotonic() - started, 'provenance': provenance, 'openhex': engine}
    with (out / 'DONE.json').open('x') as stream:
        json.dump(done, stream, indent=1)
    return done


def _by_bot(results):
    out = {}
    for r in results:
        for b in r.get('decision_bots') or []:
            out[b] = out.get(b, 0) + 1
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--clone', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--t9-test', action='store_true', help='also record the served T9 choice on test decisions')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    done = run(args.archive, cfg, args.clone, args.out, args.workers, args.t9_test)
    print(json.dumps({k: done[k] for k in ('games', 'decisions', 'decisions_total', 'unmapped', 'unmapped_fraction',
                                           'not_decisions', 'offer_shape_coverage', 'skipped_games', 'seconds')},
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
