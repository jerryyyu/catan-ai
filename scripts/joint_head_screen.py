"""Full model head ablations. No production registrations."""
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import sys

from catan_ai.engine import RESOURCES
from catan_ai.observation import Observation
from scripts import joint_field as field, joint_full500 as full, joint_hybrid_a2 as a2
from scripts.joint_beam import model_scores
from scripts.joint_inputs import joint_inputs

OPENINGS = ('policy', 'shortlist_p1', 'shortlist_value')


def probabilities(model, views, head):
    import torch
    from catan_ai.unified_graph_features import GLOBAL
    rows = [joint_inputs(view, candidates=()) for view in views]
    with torch.inference_mode():
        tokens = model.encode(torch.tensor([r['graph'] for r in rows], dtype=torch.float32),
                              torch.tensor([r['history'] for r in rows], dtype=torch.long))
        scores = getattr(model, head)(tokens[:, GLOBAL]).softmax(-1)
        if scores.shape != (len(rows), 4) or not scores.isfinite().all():
            raise ValueError('invalid four-seat values')
        return scores.tolist()


def trade_views(view, history):
    """Conditional on execution. Hold public history fixed and clear the offer on both sides."""
    offer = view.trade_offer
    owner = offer['owner']
    me = view.seat
    if owner == me or not any(a['type'] == 'accept_trade' for a in view.actions):
        raise ValueError('no legal exchange')
    players = list(view.players)
    mine, theirs = players[me], players[owner]
    delta = {r: offer['give'].get(r.value, 0) - offer['receive'].get(r.value, 0) for r in RESOURCES}
    hand = {r: mine.resources[r] + delta[r] for r in RESOURCES}
    remaining = theirs.resource_count - sum(delta.values())
    if min(hand.values()) < 0 or remaining < 0 or theirs.resources is not None:
        raise ValueError('invalid actor observation')
    players[me] = replace(mine, resources=hand, resource_count=sum(hand.values()))
    players[owner] = replace(theirs, resource_count=remaining)
    base = replace(view, phase='actions', actions=(), trade_offer=None, events=tuple(history))
    return base, replace(base, players=tuple(players))


def gains(model, view, history):
    before, after = probabilities(model, trade_views(view, history), 'value')
    other = (view.trade_offer['owner'] - view.seat) % 4
    return after[0] - before[0], after[other] - before[other]


def placement_views(bot, view, legal, history):
    world = bot._world(view)
    world.setup_index = view.setup_index
    world.pending_setup_vertex = view.pending_setup_vertex
    for action in legal:
        child = deepcopy(world, {id(world.board): world.board})
        child.apply(view.seat, action)
        obs = Observation.from_game(child, view.seat, include_events=False)
        if obs.phase != 'setup_road':
            raise ValueError('unexpected placement afterstate')
        # Projected opponents can have estimated hands. Keep the actual public totals.
        players = list(view.players)
        players[view.seat] = obs.players[view.seat]
        event = dict(seat=view.seat, action=action)
        yield replace(obs, players=tuple(players), events=tuple(history)+(event,))


def pick(bot, view, mode, history):
    legal = view.legal_actions(view.seat)
    logits = model_scores(bot.model, replace(view, events=tuple(history)), legal)
    if not legal or len(logits) != len(legal) or not all(map(math.isfinite, logits)):
        raise ValueError('invalid opening')
    top = sorted(range(len(legal)), key=logits.__getitem__, reverse=True)[:4]
    choices = [legal[i] for i in top]
    if mode == 'policy':
        return choices[0]
    if mode == 'shortlist_p1':
        from catan_ai.value_arms_serving import setup_afterstates
        actions, rows = setup_afterstates(bot, view, view.seat)
        if actions != legal:
            raise ValueError('changed legal menu')
        scores = list(bot.setup_net.logits([rows[i] for i in top]))
    elif mode == 'shortlist_value':
        scores = [p[0] for p in probabilities(bot.model, placement_views(bot, view, choices, history), 'placement_value')]
    else:
        raise ValueError(mode)
    if len(scores) != len(choices) or not all(map(math.isfinite, scores)):
        raise ValueError('invalid shortlist scores')
    return choices[max(range(len(scores)), key=scores.__getitem__)]


def build(mode, *, client, color, seed, arg):
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from scripts.joint_rank import RankedPlanner
    game = field.candidate_game_id(seed, color)
    read = field.reader(client, game, dice=True)
    latest = field.load('runs/u500', full.SPEC)
    if arg not in a2.STEMS.values() or (mode in OPENINGS and arg != 'runs/u500'):
        raise ValueError('wrong checkpoint')
    model = latest if arg == 'runs/u500' else a2.joint_u158.load(arg)
    picker = json.loads(full.SPEC.read_bytes())['picker']

    class UnifiedGate(a2.planner_class()):
        def answer_gains(self, view, seat):
            return gains(latest, view, read()[1])

    class Placement(RankedPlanner):
        def choose(self, view, seat):
            if view.phase != 'setup_settlement':
                return super().choose(view, seat)
            events = read()[1]
            if view.seat != seat or view.setup_index not in (seat, 7-seat) or len(events) != 2*view.setup_index:
                raise ValueError('misaligned opening')
            action = pick(self, view, mode, events)
            self.record({'opening_mode': mode, 'setup_index': view.setup_index, 'vertex': action['vertex']})
            return action

    def factory(derived_seed):
        select_parameter_checkpoint()
        cls = UnifiedGate if mode == 'gate' else Placement
        bot = cls(random.Random(derived_seed), model, picker, lambda: read()[1])
        bot.record = lambda event: driver.bridge.diagnostics.append(event)
        return bot

    driver = field.timed_driver(client, color, seed, game, factory)
    return driver


def gate(**kw):
    return build('gate', **kw)


def policy(**kw):
    return build('policy', **kw)


def shortlist_p1(**kw):
    return build('shortlist_p1', **kw)


def shortlist_value(**kw):
    return build('shortlist_value', **kw)


def checked(name):
    opening = name in OPENINGS
    ref = full.checked('production') if opening else a2.checked(name)
    spec = ref.with_name(f'joint-172-head-{name}.json')
    old, cfg = (json.loads(p.read_bytes()) for p in (ref, spec))
    control = old['matchups'][0]
    mode = name if opening else 'gate'
    stem = control['candidate'].split(':')[-1]
    candidate = f'plugin:scripts.joint_head_screen:{mode}:{stem}'
    expected = [dict(control, candidate=candidate), dict(control, name='incumbent')]
    if cfg['matchups'] != expected or any(cfg.get(k) != old.get(k) for k in
            ('artifacts', 'picker', 'gates', 'analysis', 'qualification', 'fit', 'reference_fit', 'power')):
        raise ValueError('comparison changed')
    return spec


def verify(name, spec, folder):
    if name not in OPENINGS:
        return a2.verify(spec, folder)
    receipt = json.loads((folder/'hybrid.json').read_bytes())
    for row in receipt['per_game']:
        i = row['rotation']
        marked = [d for d in row['diagnostics'][i] if 'opening_mode' in d]
        if [d['setup_index'] for d in marked] != [i, 7-i] or any(d['opening_mode'] != name for d in marked):
            raise ValueError('opening intervention missing')
    del receipt
    a2.reference.verify(spec, folder)


if __name__ == '__main__':
    command, name, path = sys.argv[1:]
    spec = checked(name)
    if command == 'smoke':
        a2.reference.smoke(spec, Path(path))
    elif command == 'verify':
        verify(name, spec, Path(path))
    else:
        raise ValueError(command)
