"""Imitation clones of OpenHex ladder bots, and their arena plugin (lane B).

A clone scores every candidate of a decision and plays the argmax (``temperature`` 0, the declared serving
rule; ties go to the first candidate in enumeration order). The candidate set, the features and the scoring
are shared by the data producer (``scripts/openhex_clone_data.py``), the trainer
(``scripts/openhex_clone_train.py``) and the plugin, so training and play see the same thing.

Decisions (``DECISIONS``) and how each candidate is scored::

    score(c) = [c has an afterstate] * net(x_c) + W[head(c)] . f_c

* ``x_c``: encoder-v2 features (1,324) of the position after ``c`` on the chooser's card-counted world
  (``UnifiedPlanner._world`` of the observation, the world T9's planner scores its candidates on), with the
  view's phase counters copied in. ``net`` is the T9 tiles transformer, warm-started from T9 and fine-tuned.
  A development purchase is the deck-prior mixture of the four card variants (``pv_search.encode_afterstate``);
  ``end_turn`` and ``roll`` keep the position as it is (the served "end now" afterstate); a robber move only
  moves the robber. Used by: setup settlement, setup road, roll (roll or a card before it), actions (builds,
  purchases, card plays, bank trades, end turn), free roads and robber moves.
* ``f_c`` (``FW`` floats) with a per-head linear weight vector ``W[head]``:

  - ``after``: the afterstate candidates above: one-hot of the action kind (``AFTER_KINDS``), an immediate-win
    flag, and offers already made this turn on ``end_turn``.
  - ``offer``: a trade proposal in the actions phase, one of the shapes in ``OFFER_SHAPES`` (give counts over
    held resources, get one other resource), scored jointly with the ``after`` candidates in one softmax.
    Features: the frozen-T9 logit change if the trade executed, shape, resources, offers already made this
    turn, hand and points. Offers already made this turn are not candidates again, and none is offered once
    ``max_offers_per_turn`` (declared per clone) is reached.
  - ``steal``: per victim: hand size, public points, leader flag, development cards, knights, and the
    frozen-T9 expected logit change over the victim's card-counted hand.
  - ``discard``: every multiset of the owed size the hand allows; frozen-T9 logit change of the kept hand,
    discarded and kept counts, affordability after.
  - ``response`` (answer an offer): reject (all zeros) or accept: frozen-T9 logit change, cards in and out,
    proposer's points/leader flag/hand, affordability change.
  - ``settle`` (our offer has acceptors): cancel (all zeros) or confirm with each acceptor: frozen-T9 logit
    change, partner points/leader flag/hand, acceptor count.

  The non-afterstate heads are linear (listwise logistic) models over hand-made features: their afterstates
  are either hidden (a stolen card), combinatorial (discard sets) or the same position for every partner, so a
  value net alone cannot rank them. The frozen T9 net (``T9_STEM``) supplies their value features and stays
  fixed, so those features mean the same thing at training and at play.

Plugin (``tools/openhex/arena.py`` contract): ``make(client=, color=, seed=, arg=<checkpoint stem>)`` returns a
``CloneDriver``: the ladder ``SeatDriver`` (filtered view through the client only; the bridge's reconstruct,
OpenHex-allowed set and translation) with ``ClonePolicy`` as its policy and the clone's own confirm/cancel rule
for its offers. A clone reads nothing but its client's filtered view.

Checkpoint ``<stem>.npz`` + ``<stem>.meta.json``: the tiles weights in the ``export_tiles_npz`` layout (``w:``
keys, ``mean``, ``sd``, ``tidx``, ``types``, ``parity_x``/``parity_logit``) plus ``head:<name>`` vectors;
``meta.npz_sha256`` pins the bytes, ``meta.t9_npz_sha256`` the frozen T9 feature net.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

from catan_ai.engine import RESOURCES, Resource

ROOT = Path(__file__).resolve().parents[2]
T9_STEM = ROOT / 'checkpoints' / 'value_tiles_va_t9'
T9_NPZ_SHA256 = 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5'
SCHEMA = 'openhex-clone-v1'

DECISIONS = ('setup_settlement', 'setup_road', 'roll', 'actions', 'free_roads', 'robber', 'steal', 'discard',
             'trade_response', 'offer_settle')
HEADS = ('after', 'offer', 'steal', 'discard', 'response', 'settle')
FW = 32
AFTER_KINDS = ('end_turn', 'build_road', 'build_settlement', 'build_city', 'buy_development', 'bank_trade',
               'knight', 'road_building', 'monopoly', 'year_of_plenty', 'roll', 'move_robber')
OFFER_SHAPES = ((1,), (2,), (1, 1), (3,))   # give-count shapes; every offer asks for one card of another resource
BUILDS = ('road', 'settlement', 'city', 'development')
DECK_PRIOR = (('knight', 14), ('victory_point', 5), ('road_building', 2), ('year_of_plenty', 2), ('monopoly', 2))


class CloneError(ValueError):
    pass


@dataclass
class Candidate:
    action: dict
    head: str
    x: object = None          # encoder-v2 afterstate row (list of floats) or None
    f: list = None            # FW floats


# ------------------------------------------------------------------------------------------------- worlds
def card_world(obs):
    """The served planner's card-counted world for ``obs`` with the view's phase counters copied in."""
    from copy import deepcopy
    from catan_ai.unified_planner import UnifiedPlanner
    world = UnifiedPlanner._world(object.__new__(UnifiedPlanner), obs)
    world.setup_index = obs.setup_index
    world.pending_setup_vertex = obs.pending_setup_vertex
    world.rolled = obs.rolled
    world.robber_actor = obs.robber_actor
    world.discard_remaining = dict(obs.discard_remaining)
    world.trade_offer = deepcopy(obs.trade_offer)
    return world


def encode(world, seat):
    from catan_ai.encoding import encode_world
    return list(encode_world(world, seat))


def purchase_row(world, seat):
    from catan_ai.encoding import encode_world_purchase_variants
    total = sum(n for _, n in DECK_PRIOR)
    rows = encode_world_purchase_variants(world, seat, [c for c, _ in DECK_PRIOR])
    out = [0.0] * len(rows[0])
    for (_, n), row in zip(DECK_PRIOR, rows):
        for i, v in enumerate(row):
            out[i] += n / total * v
    return out


def kind_of(action: dict) -> str:
    if action['type'] == 'play_development':
        return action['card']
    return action['type']


def afterstate(world, seat, action):
    """(encoder-v2 row, immediate win) after ``action`` on ``world`` (not modified)."""
    kind = action['type']
    if kind in ('end_turn', 'roll'):
        return encode(world, seat), False
    child = world.clone()
    if kind == 'buy_development':
        child.players[seat].pay('development')
        return purchase_row(child, seat), False
    if kind == 'move_robber':
        child.robber_tile = action['tile']
        return encode(child, seat), False
    child.apply_trusted(seat, action)
    return encode(child, seat), child.winner == seat


def hand_of(world, seat) -> dict:
    return {r: float(world.players[seat].resources.get(r, 0)) for r in RESOURCES}


def with_hand(world, seat, delta: dict, other=None, other_delta=None):
    child = world.clone()
    for r, n in delta.items():
        child.players[seat].resources[r] = child.players[seat].resources.get(r, 0) + n
    if other is not None:
        for r, n in other_delta.items():
            child.players[other].resources[r] = max(0, child.players[other].resources.get(r, 0) + n)
    return child


def affordable(hand: dict) -> list[float]:
    from catan_ai.engine import COSTS
    return [float(all(hand.get(r, 0) >= n for r, n in COSTS[b].items())) for b in BUILDS]


def res_vec(counts: dict) -> list[float]:
    return [float(counts.get(r, 0)) for r in RESOURCES]


def to_res(counts: dict) -> dict:
    return {Resource(k) if not isinstance(k, Resource) else k: int(v) for k, v in counts.items() if v}


def pad(values) -> list[float]:
    values = [float(v) for v in values]
    if len(values) > FW:
        raise CloneError('feature row wider than FW')
    return values + [0.0] * (FW - len(values))


def leader_points(obs, seat) -> int:
    return max(p.public_points for s, p in enumerate(obs.players) if s != seat)


# ------------------------------------------------------------------------------------------------- candidates
def offer_candidates(obs, seat, made: list) -> list[tuple[dict, dict, int]]:
    """(give, get, shape index) proposals the hand allows, in a fixed order, minus offers made this turn."""
    hand = obs.players[seat].resources
    out = []
    for k, shape in enumerate(OFFER_SHAPES):
        if len(shape) == 1:
            gives = [{r: shape[0]} for r in RESOURCES if hand[r] >= shape[0]]
        else:
            gives = [{a: 1, b: 1} for a, b in itertools.combinations(RESOURCES, 2) if hand[a] >= 1 and hand[b] >= 1]
        for give in gives:
            for r in RESOURCES:
                if r in give:
                    continue
                key = offer_key(give, {r: 1})
                if key not in made:
                    out.append((give, {r: 1}, k))
    return out


def offer_key(give: dict, get: dict) -> str:
    return json.dumps([{Resource(k).value: int(v) for k, v in sorted(give.items(), key=lambda t: Resource(t[0]).value) if v},
                       {Resource(k).value: int(v) for k, v in sorted(get.items(), key=lambda t: Resource(t[0]).value) if v}])


def offer_action(give: dict, get: dict, seat: int) -> dict:
    return {'type': 'offer_trade', 'give': {r.value: n for r, n in give.items()},
            'receive': {r.value: n for r, n in get.items()}, 'recipient': (seat + 1) % 4}


def discard_sets(hand: dict, n: int) -> list[dict]:
    """Every multiset of ``n`` cards the hand allows (resource order), as {Resource: count}."""
    out = []

    def rec(i, left, cur):
        if i == len(RESOURCES):
            if left == 0:
                out.append(dict(cur))
            return
        r = RESOURCES[i]
        for k in range(min(int(hand.get(r, 0)), left), -1, -1):
            if k:
                cur[r] = k
            rec(i + 1, left - k, cur)
            cur.pop(r, None)
    rec(0, n, {})
    return out


class Featurizer:
    """Candidates and features of one decision (``build``), with the frozen T9 net for value features."""

    def __init__(self, t9=None):
        if t9 is None:
            t9 = load_t9()
        self.t9 = t9

    def _logits(self, rows):
        if not rows:
            return []
        return [float(v) for v in self.t9.logits(rows)]

    def build(self, decision: str, obs, seat: int, *, made=(), max_offers: int = 0, offer=None,
              acceptors=()) -> list[Candidate]:
        """Candidates of ``decision`` for ``obs`` (whose ``actions`` are the OpenHex-allowed engine actions).

        ``made``: offer keys already proposed this turn; ``max_offers``: per-turn offer cap (0: no offers);
        ``acceptors``: engine seats that accepted our standing ``offer`` (``offer_settle`` only)."""
        if decision not in DECISIONS:
            raise CloneError(f'unknown decision {decision}')
        world = card_world(obs)
        if decision == 'steal':
            return self._steal(obs, seat, world)
        if decision == 'discard':
            return self._discard(obs, seat, world)
        if decision == 'trade_response':
            return self._response(obs, seat, world)
        if decision == 'offer_settle':
            return self._settle(obs, seat, world, offer, acceptors)
        cands = []
        for action in obs.actions:
            x, won = afterstate(world, seat, action)
            f = [0.0] * FW
            f[AFTER_KINDS.index(kind_of(action))] = 1.0
            f[12] = float(won)
            if action['type'] == 'end_turn':
                f[13] = float(len(made))
            cands.append(Candidate(dict(action), 'after', x, f))
        if decision == 'actions' and len(made) < max_offers:
            cands += self._offers(obs, seat, world, made)
        return cands

    def _offers(self, obs, seat, world, made):
        props = offer_candidates(obs, seat, made)
        if not props:
            return []
        hand = hand_of(world, seat)
        rows = [encode(world, seat)]
        for give, get, _ in props:
            delta = {r: -n for r, n in give.items()}
            for r, n in get.items():
                delta[r] = delta.get(r, 0) + n
            rows.append(encode(with_hand(world, seat, delta), seat))
        logits = self._logits(rows)
        base = logits[0]
        made_gets = [json.loads(k)[1] for k in made]
        me = obs.players[seat]
        out = []
        for (give, get, shape), value in zip(props, logits[1:]):
            after = dict(hand)
            for r, n in give.items():
                after[r] -= n
            for r, n in get.items():
                after[r] += n
            new = sum(a > b for a, b in zip(affordable(after), affordable(hand)))
            g = next(iter(get))
            f = [value - base] + [float(shape == k) for k in range(len(OFFER_SHAPES))]
            f += [len(made), sum(1 for m in made_gets if g.value in m)]
            f += res_vec(give) + res_vec(get)
            f += [sum(hand.values()) / 10, new, 1.0, obs.turn / 100, me.public_points / 10, hand[g],
                  max(hand[r] for r in give)]
            out.append(Candidate(offer_action(give, get, seat), 'offer', None, pad(f)))
        return out

    def _steal(self, obs, seat, world):
        lead = leader_points(obs, seat)
        base = self._logits([encode(world, seat)])[0]
        cands = []
        for action in obs.actions:
            v = action['victim']
            p = obs.players[v]
            est = {r: max(0.0, float(world.players[v].resources.get(r, 0))) for r in RESOURCES}
            total = sum(est.values())
            exp = 0.0
            if total > 0:
                rs = [r for r in RESOURCES if est[r] > 0]
                vals = self._logits([encode(with_hand(world, seat, {r: 1}, v, {r: -1}), seat) for r in rs])
                exp = sum(est[r] / total * val for r, val in zip(rs, vals)) - base
            f = [p.resource_count / 10, p.public_points / 10, float(p.public_points == lead),
                 (p.public_points - obs.players[seat].public_points) / 10, p.development_count / 5, p.knights / 5,
                 exp, float(obs.largest_army_holder == v), float(obs.longest_road_holder == v)]
            cands.append(Candidate(dict(action), 'steal', None, pad(f)))
        return cands

    def _discard(self, obs, seat, world):
        n = int(obs.discard_remaining.get(seat, 0))
        hand = {r: int(obs.players[seat].resources[r]) for r in RESOURCES}
        sets = discard_sets(hand, n)
        rows = [encode(world, seat)] + [encode(with_hand(world, seat, {r: -k for r, k in d.items()}), seat)
                                        for d in sets]
        logits = self._logits(rows)
        cands = []
        for d, value in zip(sets, logits[1:]):
            kept = {r: hand[r] - d.get(r, 0) for r in RESOURCES}
            f = [value - logits[0]] + res_vec(d) + res_vec(kept) + affordable(kept)
            f += [sum(1 for r in RESOURCES if kept[r]) / 5]
            cands.append(Candidate({'type': 'discard', 'resources': {r.value: k for r, k in d.items()}},
                                   'discard', None, pad(f)))
        return cands

    def _response(self, obs, seat, world):
        offer = obs.trade_offer
        owner = offer['owner']
        give, take = to_res(offer['give']), to_res(offer['receive'])   # proposer gives `give`, wants `take`
        hand = hand_of(world, seat)
        cands = []
        for action in obs.actions:
            if action['type'] == 'reject_trade':
                cands.append(Candidate(dict(action), 'response', None, [0.0] * FW))
                continue
            delta = {r: give.get(r, 0) - take.get(r, 0) for r in RESOURCES}
            child = with_hand(world, seat, delta, owner, {r: -d for r, d in delta.items()})
            base, value = self._logits([encode(world, seat), encode(child, seat)])
            after = {r: hand[r] + delta[r] for r in RESOURCES}
            p = obs.players[owner]
            f = [value - base, 1.0] + res_vec(give) + res_vec(take)
            f += [p.public_points / 10, obs.players[seat].public_points / 10,
                  float(p.public_points == leader_points(obs, seat)), p.resource_count / 10, sum(hand.values()) / 10]
            f += [a - b for a, b in zip(affordable(after), affordable(hand))]
            f += [sum(delta.values()), float(p.public_points >= 8)]
            cands.append(Candidate(dict(action), 'response', None, pad(f)))
        return cands

    def _settle(self, obs, seat, world, offer, acceptors):
        give, get = to_res(offer['give']), to_res(offer['receive'])
        delta = {r: get.get(r, 0) - give.get(r, 0) for r in RESOURCES}
        base, value = self._logits([encode(world, seat), encode(with_hand(world, seat, delta), seat)])
        lead = leader_points(obs, seat)
        cands = [Candidate({'type': 'settle', 'partner': None}, 'settle', None, [0.0] * FW)]
        for a in acceptors:
            p = obs.players[a]
            f = [value - base, 1.0, p.public_points / 10, float(p.public_points == lead),
                 (p.public_points - obs.players[seat].public_points) / 10, p.resource_count / 10,
                 float(p.public_points >= 8), len(acceptors)]
            cands.append(Candidate({'type': 'settle', 'partner': a}, 'settle', None, pad(f)))
        return cands


# ------------------------------------------------------------------------------------------------- model
def load_t9(dtype='float32'):
    from catan_ai.tiles_value import load_tiles_value_net
    net = load_tiles_value_net(T9_STEM, dtype=dtype)
    if net.meta.get('npz_sha256') != T9_NPZ_SHA256:
        raise CloneError(f'{T9_STEM}: npz {net.meta.get("npz_sha256")} is not the pinned T9')
    return net


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_checkpoint(stem, tiles: dict, heads: dict, meta: dict) -> dict:
    """Write ``<stem>.npz`` (fixed timestamps) and ``<stem>.meta.json``; refuses existing files."""
    import numpy as np
    npz, meta_path = Path(f'{stem}.npz'), Path(f'{stem}.meta.json')
    if npz.exists() or meta_path.exists():
        raise FileExistsError(f'{stem}: checkpoint exists')
    arrays = dict(tiles)
    for name in HEADS:
        arrays[f'head:{name}'] = np.asarray(heads[name], dtype=np.float64).reshape(FW)
    npz.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(npz, 'x', zipfile.ZIP_STORED) as z:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            z.writestr(zipfile.ZipInfo(f'{name}.npy', date_time=(1980, 1, 1, 0, 0, 0)), buf.getvalue())
    meta = {'schema': SCHEMA, **meta, 'npz_sha256': file_sha256(npz), 't9_npz_sha256': T9_NPZ_SHA256,
            'heads': list(HEADS), 'fw': FW}
    with meta_path.open('x') as f:
        json.dump(meta, f, indent=1)
    return meta


class CloneModel:
    """Scores candidates: fine-tuned tiles net on afterstates + per-head linear terms."""

    def __init__(self, stem, *, dtype='float32'):
        import numpy as np
        from catan_ai.tiles_value import TilesValueNet
        stem = str(stem)
        self.meta = json.loads(Path(f'{stem}.meta.json').read_text())
        if self.meta.get('schema') != SCHEMA or self.meta.get('t9_npz_sha256') != T9_NPZ_SHA256:
            raise CloneError(f'{stem}: not an {SCHEMA} checkpoint over the pinned T9')
        self.net = TilesValueNet(stem, dtype=dtype)          # checks npz_sha256 and the parity probe
        with np.load(f'{stem}.npz') as data:
            self.heads = {h: [float(v) for v in data[f'head:{h}']] for h in HEADS}
        self.max_offers = int(self.meta.get('max_offers_per_turn', 0))
        self.name = self.meta.get('clone', Path(stem).name)

    def scores(self, cands: list[Candidate]) -> list[float]:
        rows = [c.x for c in cands if c.x is not None]
        net = iter([float(v) for v in self.net.logits(rows)] if rows else [])
        out = []
        for c in cands:
            w = self.heads[c.head]
            s = sum(a * b for a, b in zip(w, c.f))
            if c.x is not None:
                s += next(net)
            out.append(s)
        return out


def argmax(values) -> int:
    best = 0
    for i, v in enumerate(values):
        if v > values[best]:
            best = i
    return best


# ------------------------------------------------------------------------------------------------- policy
class ClonePolicy:
    """``choose(obs, seat)`` for the bridge (``decide.Bridge``), plus ``settle`` for the clone driver."""

    def __init__(self, model: CloneModel, featurizer: Featurizer | None = None, seed: int = 0):
        self.model = model
        self.feat = featurizer or Featurizer()
        self.seed = seed
        self.turn, self.made = None, []
        self.plan: list[str] = []
        self.stats = {'decisions': 0, 'offers': 0}

    def _made(self, turn):
        if turn != self.turn:
            self.turn, self.made = turn, []
        return self.made

    def pick(self, decision, obs, seat, **kw) -> Candidate:
        cands = self.feat.build(decision, obs, seat, **kw)
        if not cands:
            raise CloneError(f'no candidates for {decision}')
        self.stats['decisions'] += 1
        return cands[argmax(self.model.scores(cands))]

    def choose(self, obs, seat):
        phase = obs.phase
        if phase == 'discard':
            return self._discard_step(obs, seat)
        made = self._made(obs.turn) if phase == 'actions' else []
        c = self.pick(phase, obs, seat, made=made, max_offers=self.model.max_offers)
        if c.head == 'offer':
            self.made.append(offer_key(c.action['give'], c.action['receive']))
            self.stats['offers'] += 1
        return c.action

    def _discard_step(self, obs, seat):
        owed = int(obs.discard_remaining.get(seat, 0))
        hand = obs.players[seat].resources
        if len(self.plan) != owed or any(hand[Resource(r)] < self.plan.count(r) for r in set(self.plan)):
            c = self.pick('discard', obs, seat)
            self.plan = [r for r, k in sorted(c.action['resources'].items()) for _ in range(k)]
        return {'type': 'discard', 'resource': self.plan.pop(0)}

    def settle(self, obs, seat, offer: dict, acceptors: list[int]) -> int | None:
        """Engine seat to confirm our standing ``offer`` with, or None to cancel it."""
        return self.pick('offer_settle', obs, seat, offer=offer, acceptors=acceptors).action['partner']


# ------------------------------------------------------------------------------------------------- driver
def _driver_class():
    from .client import SeatDriver, _find_trade
    from .state import reconstruct

    class CloneDriver(SeatDriver):
        """``SeatDriver`` whose offers are settled by the clone (confirm with a chosen acceptor, or cancel)."""

        def _offer(self, reply: dict, me: str) -> None:
            action = reply['action']
            result = self.submit(action, int(reply.get('think_ms', 0)))
            if result.get('ambiguous') and not result.get('success'):
                return
            if not result.get('success'):
                self.stats['rejected'] += 1
                self.stats['rejections'].append({'decision': 'actions', 'action': action, 'error': result.get('error')})
                return
            self.stats['offers'] += 1
            state = self.fetch()['state']
            mine = [t for t in state.get('trades') or [] if t['proposer'] == me and t.get('counterTo') is None
                    and t['offering'] == action['offering'] and t['requesting'] == action['requesting']]
            if not mine:
                self.stats['offers_closed'] += 1
                return
            trade_id = max(t['tradeId'] for t in mine)
            waited = 0.0
            while waited < self.offer_wait:
                self.client.sleep(self.poll)
                waited += self.poll
                state = self.fetch()['state']
                trade = _find_trade(state, trade_id)
                if trade is None:
                    break
                seats = [c for c in state['turnOrder'] if c != me and c not in (state.get('leftPlayers') or [])]
                if set(trade.get('accepting', [])) | set(trade.get('rejected', [])) >= set(seats):
                    break
            trade = _find_trade(state, trade_id)
            if trade is None:
                self.stats['offers_closed'] += 1
                return
            accepting = list(trade.get('accepting', []))
            partner = None
            if accepting:
                _, obs, ctx = reconstruct(state, me, self.board(), decision='actions')
                seats = ctx['seats']
                offer = {'give': reply['engine_action']['give'], 'receive': reply['engine_action']['receive']}
                policy = self.bridge.policy_for(self.game_id)
                choice = policy.settle(obs, ctx['seat'], offer, [seats.engine(c) for c in accepting])
                partner = None if choice is None else seats.color(choice)
            follow = ({'type': 'confirmTrade', 'tradeId': trade_id, 'partner': partner} if partner
                      else {'type': 'cancelTrade', 'tradeId': trade_id})
            result = self.submit(follow)
            if result.get('ambiguous') and not result.get('success'):
                return
            if result.get('success'):
                self.stats['offers_confirmed' if partner else 'offers_cancelled'] += 1
            else:
                self.stats['rejected'] += 1
                self.stats['rejections'].append({'decision': 'offer', 'action': follow, 'error': result.get('error')})
    return CloneDriver


_MODELS: dict[str, CloneModel] = {}


def load_model(stem) -> CloneModel:
    key = str(Path(stem).resolve())
    if key not in _MODELS:
        _MODELS[key] = CloneModel(key)
    return _MODELS[key]


def make(client=None, color=None, seed=0, arg=None):
    """Arena plugin factory: ``plugin:tools.openhex.clone:make:<checkpoint stem>`` (relative to the repo root)."""
    from .arena import _recording_bridge
    if not arg:
        raise CloneError('clone plugin needs a checkpoint stem as its argument')
    stem = Path(arg) if Path(arg).is_absolute() else ROOT / arg
    model = load_model(stem)
    featurizer = Featurizer()
    bridge = _recording_bridge()(f'clone:{model.name}', seed=seed,
                                 factory=lambda s: ClonePolicy(model, featurizer, s))
    driver = _driver_class()(client, bridge, f'clone-{color}-{seed}')
    return driver


__all__ = ['AFTER_KINDS', 'Candidate', 'CloneModel', 'ClonePolicy', 'DECISIONS', 'FW', 'Featurizer', 'HEADS',
           'OFFER_SHAPES', 'argmax', 'card_world', 'discard_sets', 'load_t9', 'make', 'offer_key', 'write_checkpoint']
