"""Opt-in OpenHex research policy. No changes to the served planner."""

from dataclasses import replace
import math

from catan_ai.observation import Observation
from scripts.joint_inputs import joint_inputs
from scripts.joint_openhex import menu
from tools.openhex.clone import Candidate, ClonePolicy, offer_key


def model_scores(model, view, options, offer=None, *, root_cache=None):
    import torch
    from scripts.joint_model import collate_joint

    inputs = joint_inputs(view, candidates=options, settlement_offer=offer)
    batch, _ = collate_joint([(inputs, {})])
    device = next(model.parameters()).device
    with torch.inference_mode():
        x = {k: v.to(device) for k, v in batch.items()}
        if (root_cache and root_cache['model'] is model
                and torch.equal(root_cache['graph'], x['graph'])
                and torch.equal(root_cache['history'], x['history'])):
            tokens = root_cache['tokens']
        else:
            tokens = model.encode(x['graph'], x['history'])
            if root_cache is not None and not root_cache:
                root_cache.update(model=model, graph=x['graph'], history=x['history'], tokens=tokens)
        logits = model.policy_logits(tokens, x['actions'], x['legal_mask'])
        return logits.log_softmax(-1)[0].tolist()


def predictable(move):
    return (move['type'] in {'build_road', 'build_city', 'build_settlement', 'bank_trade'}
            or (move['type'] == 'play_development' and move['card'] in {'road_building', 'year_of_plenty'}))


def beam(view, options, scores, rank, scorer, width, depth):
    """Search only our remaining deterministic choices. Empty plan means end now.

    A policy-first interactive move at the root is issued directly. Never score
    a hypothetical trade as accepted, or invent a steal, roll or monopoly yield.
    Purchases use the existing deck-prior marginal and then require replanning.
    """
    seat = view.seat
    best = options[max(range(len(scores)), key=scores.__getitem__)]
    if width == 1 or view.phase != 'actions' or (
            not predictable(best) and best['type'] not in ('end_turn', 'buy_development')):
        return best
    root, leaves, won = continuations(view, options, scores, rank, scorer, width, depth)
    if won:
        return leaves[0][0]
    if not leaves:
        return best
    scored = scorer._score_sequences(view, seat, leaves, base_world=root)
    if not scored:
        return best
    winner = max(scored, key=lambda row: row[1])[0]
    return winner[0] if winner else {'type': 'end_turn'}


def continuations(view, options, scores, rank, scorer, width, depth):
    """Return complete deterministic paths, terminal wins and purchase boundaries."""
    seat = view.seat
    root = scorer._world(view)
    root.rolled = view.rolled
    root.setup_index = view.setup_index
    if any(a['type'] == 'buy_development' for a in view.actions):
        root.deck = ['unknown']
    frontier = [(0., root, [], view)]
    leaves = []
    for step in range(depth + 1):
        children = []
        for score, world, path, obs in frontier:
            legal = world.legal_actions(seat)
            if {'type': 'end_turn'} in obs.actions and {'type': 'end_turn'} in legal:
                leaves.append(path)
            if step == depth:
                continue
            moves = options if not path else obs.actions
            values = scores if not path else rank(obs, moves)
            for i in sorted(range(len(moves)), key=values.__getitem__, reverse=True)[:width]:
                move = moves[i]
                if move not in legal or move not in obs.actions:
                    continue
                if move['type'] == 'buy_development':
                    leaves.append(path + [move])
                    continue
                if not predictable(move):
                    continue
                child = world.clone()
                child.apply(seat, move)
                if child.winner == seat:
                    return root, [path + [move]], True
                if child.current != seat or child.phase not in ('actions', 'free_roads'):
                    continue
                after = Observation.from_game(child, seat, include_events=False)
                # The projected bank cannot prove later acquisition legality.
                # Reconsider these on the next real observation.
                allowed = tuple(a for a in after.actions if a['type'] != 'bank_trade'
                                and a.get('card') != 'year_of_plenty')
                if not allowed:
                    continue
                after = replace(after, actions=allowed,
                                players=tuple(p if j == seat else view.players[j]
                                              for j, p in enumerate(after.players)),
                                events=(*obs.events, dict(seat=seat, action=move)))
                children.append((score + values[i], child, path + [move], after))
        frontier = sorted(children, key=lambda item: -item[0])[:width]
        if not frontier:
            break
    return root, leaves, False


class JointPolicy(ClonePolicy):
    """Use the OpenHex clone driver's broadcast/settlement hooks with our heads."""

    def __init__(self, model, *, width=1, depth=8, scorer=None, read_history=None):
        if width < 1 or depth < 1 or (width > 1 and scorer is None):
            raise ValueError('beam requires positive bounds and an afterstate scorer')
        self.model = model.eval()
        self.read_history = read_history
        self.pending_knight = None
        self.width, self.depth, self.scorer = width, depth, scorer
        self.turn, self.made, self.plan = None, [], []
        self.stats = {'decisions': 0, 'offers': 0}

    def rank(self, obs, moves, offer=None):
        values = model_scores(self.model, obs, moves, offer)
        if len(values) != len(moves) or not all(map(math.isfinite, values)):
            raise ValueError('invalid joint policy output')
        return values

    def pick(self, decision, obs, seat, *, offer=None, **kwargs):
        if seat != obs.seat:
            raise ValueError('actor mismatch')
        moves = menu(decision, obs, **kwargs)
        if not moves:
            raise ValueError('empty candidate menu')
        rank = self.rank
        if self.read_history is not None:
            cursor, events = self.read_history()
            if decision == 'robber' and self.pending_knight == cursor:
                # The bridge asks for the hex before it submits the combined action.
                events += (dict(seat=seat, action=dict(type='play_development', card='knight')),)
            self.pending_knight = None

            def rank(view, actions, standing=None):
                # Keep the economic scorer's synthetic hand summary intact.
                # Only model inputs use public actions plus simulated continuations.
                tail = view.events[len(obs.events):]
                return self.rank(replace(view, events=events + tail), actions, standing)

        scores = rank(obs, moves, offer)
        self.stats['decisions'] += 1
        if decision == 'actions':
            action = beam(obs, moves, scores, rank, self.scorer, self.width, self.depth)
        else:
            action = moves[max(range(len(scores)), key=scores.__getitem__)]
        if action not in moves:
            raise ValueError('choice outside masked candidates')
        if self.read_history is not None and action.get('card') == 'knight':
            self.pending_knight = cursor
        return Candidate(action, decision)

    def choose(self, obs, seat):
        if obs.phase == 'discard':
            return self._discard_step(obs, seat)
        action = self.pick(obs.phase, obs, seat, made=self._made(obs.turn), max_offers=3).action
        if action['type'] == 'offer_trade':
            self.made.append(offer_key(action['give'], action['receive']))
            self.stats['offers'] += 1
            # Bridge translation requires a recipient. The clone driver ignores
            # this placeholder and calls settle() with the actual acceptors.
            return dict(action, recipient=(seat + 1) % 4)
        return action


def research_driver(client, color, seed, model, *, width=3, depth=8, history=None):
    """Construct an offline seat from an already verified model."""
    from catan_ai.openhex_tuned import make
    from tools.openhex.arena import _recording_bridge
    from tools.openhex.clone import _driver_class

    game_id = f'joint-{color}-{seed}'
    read_history = None
    if history is not None:
        from scripts.joint_events import reader
        if history not in ('pilot', 'corrected'):
            raise ValueError('invalid history mode')
        read_history = reader(client, game_id, dice=history == 'corrected')

    def factory(_seed):
        scorer = make('', base='p1_t12s') if width > 1 else None
        return JointPolicy(model, width=width, depth=depth, scorer=scorer, read_history=read_history)

    bridge = _recording_bridge()(f'joint-w{width}', seed=seed, factory=factory)
    return _driver_class()(client, bridge, game_id)


def make(client, color, seed, arg, *, history=None):
    """Arena argument is beam-width:sha256:local-checkpoint."""
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path
    import torch
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout

    width, digest, path = arg.split(':', 2)
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError('joint checkpoint digest mismatch')
    checkpoint = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    if checkpoint['schema'] != 'joint-172-v1':
        raise ValueError('unknown joint checkpoint schema')
    model = JointModel(board_layout(), width=checkpoint['width'])
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return research_driver(client, color, seed, model, width=int(width), history=history)
