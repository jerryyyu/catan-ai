"""Offline audit of #320 TRAIN records. No training, historical joins or policy input."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_teacher_pilot import FIT, SIZE, compare, inputs, pinned
from scripts.joint_teacher_probe import audit, reconcile, source_revision
from scripts.openhex_build import verify
from tools.openhex.client import LocalTable
from tools.openhex.fast_state_copy import fast_engine_type

PRODUCER = dict(head='075768ecc725608dcb094119813783074a8093f2', dirty=False)
TEMPS = (1, 2, 4, 8)


def policy(row, actor):
    ids, scores, menu = row['ids'], row['logits'], row['menu']
    if (row['width'] != 352 or not ids or any(type(i) is not int or i not in range(352) for i in ids)
            or sorted(set(ids)) != ids or len(ids) != len(scores) or len(menu) != len(ids)
            or len(set(map(json.dumps, menu))) != len(ids)
            or any(not math.isfinite(x) for x in scores)
            or row['seats'] != [(actor+i) % 4 for i in range(4)]
            or len(row['values']) != 4 or any(not 0 <= v <= 1 for v in row['values'])
            or row['forced'] is not (len(ids) == 1)):
        raise ValueError('invalid teacher menu or seat values')
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    best = scores[order[0]]
    gap = best-scores[order[1]] if len(ids) > 1 else None
    if row['order'] != [ids[i] for i in order] or row['pick'] != ids[order[0]] or row['gap'] != gap:
        raise ValueError('invalid teacher ranking')
    result = {}
    for temp in TEMPS:
        weights = [math.exp((x-best)/temp) for x in scores]
        norm = math.fsum(weights)
        probs = [w/norm for w in weights if w]
        entropy = -math.fsum(p*math.log(p) for p in probs)
        if temp == 1 and not math.isclose(entropy, row['entropy'], abs_tol=1e-10):
            raise ValueError('invalid entropy')
        result[temp] = (1/norm, entropy)
    return menu[order[0]][0], result


def trace(polls):
    log = [dict(color=p['color'], action=a, success=True, error=None)
           for p in polls for a in p['actions']]
    raw = json.dumps(log, sort_keys=True, separators=(',', ':')).encode()
    return len(log), hashlib.sha256(raw).hexdigest()


def check_game(game, stats):
    colors, polls = game['colors'], game['polls']
    table = LocalTable(game['seed'])
    if colors != table.colors or trace(polls) != (game['outcome']['actions'], game['action_trace_sha256']):
        raise ValueError('broken action trace')
    table.engine = fast_engine_type()(rng=table.engine.rng)
    for poll in polls:
        for action in poll['actions']:
            if table.state.winner is not None or not table.submit(poll['color'], action)['success']:
                raise ValueError('unreplayable action')
    state = table.state
    if state.winner is None or game['outcome'] != dict(
            winner=state.winner.value, actions=table.actions, turns=state.turn_number,
            vp={c.value: state.compute_vp(c) for c in state.turn_order}):
        raise ValueError('terminal outcome mismatch')
    coverage = audit(polls, colors)
    coverage['policy_wire'] = reconcile(polls, colors, table.static_board()['board'], terminal=table.state)
    counts = Counter(r['kind'] for p in polls for r in p['records'])
    if coverage != game['coverage'] or counts != game['counts']:
        raise ValueError('broken label coverage')
    for poll in polls:
        for row in poll['records']:
            if row['kind'] != 'policy':
                continue
            kind, metrics = policy(row, colors.index(poll['color']))
            if row['forced']:
                stats['forced'] += 1
                continue
            stats['choice'] += 1
            stats['picked_'+kind] += 1
            for temp, (peak, entropy) in metrics.items():
                stats[f't{temp}_peak_sum'] += peak
                stats[f't{temp}_entropy_sum'] += entropy
                stats[f't{temp}_over_99pct'] += int(peak > .99)


def run(root, folder, digest, out):
    refuse_existing(out)
    rev = source_revision()
    seal = pinned(folder/'DONE.json', digest)
    games, original = inputs(root)
    if (rev['dirty'] or seal['revision'] != PRODUCER or seal['seeds'] != list(games)
            or seal['use'] != 'training-only' or seal['truncated'] or seal['backend'] != 'cython'
            or seal['fit'] != FIT or seal['openhex'] != verify() or seal['rotation'] != 0
            or seal['teacher']['checkpoint_sha256'] != original['checkpoint_sha256']
            or seal['teacher']['variant'] != 'openhex-v2' or seal['archive_variant'] != original['variant']
            or len(games) != SIZE or set(seal['files']) != {f'{s}.json' for s in games}):
        raise ValueError('wrong audit input')
    stats = Counter()
    matches = []
    for seed, old in games.items():
        name = f'{seed}.json'
        game = pinned(folder/name, seal['files'][name])
        if game['revision'] != PRODUCER or game['teacher'] != seal['teacher'] or game['backend'] != 'cython':
            raise ValueError('teacher identity drift')
        if compare(game, old):
            matches.append(seed)
        check_game(game, stats)
    if (matches != seal['matching_traces'] or not stats['choice'] or rev != source_revision()
            or stats['forced']+stats['choice'] != seal['counts']['policy']):
        raise ValueError('incomplete teacher audit')
    result = dict(source=rev, input_sha256=digest, games=SIZE, trace_matches=len(matches),
                  stats=stats, use='training-only')
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
