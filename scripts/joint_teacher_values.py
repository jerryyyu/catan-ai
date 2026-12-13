"""TRAIN-only diagnostics on the sealed #327 shadow after #328 replay verification.

Values describe the pre-action state, conditioned on its legal mask. Dividing by
their sum is a diagnostic, not an assertion of calibration or a training recipe.
"""
import hashlib
import json
import math
from itertools import permutations
from pathlib import Path
import sys
from statistics import fmean, stdev

from scripts.artifact_guard import publish, refuse_existing
from scripts.joint_teacher_audit import PRODUCER, policy
from scripts.joint_teacher_pilot import SEEDS, SIZE, pinned, source_revision

AUDITOR = dict(head='01b7574aab6c44974f4d5c07ecd2e06f2367be99', dirty=False)
ORDERS = tuple(permutations(range(4)))


def endings(game):
    colors = game['colors']
    if len(set(colors)) != 4 or len(colors) != 4:
        raise ValueError('invalid colors')
    winner = colors.index(game['outcome']['winner'])
    rows = []
    for poll in game['polls']:
        actor = colors.index(poll['color'])
        ends = [a for a in poll['actions'] if a['type'] == 'endTurn']
        labels = [r for r in poll['records'] if r['kind'] == 'policy']
        if not ends:
            continue
        if len(ends) != 1 or len(labels) != 1 or policy(labels[0], actor)[0] != 'END_TURN':
            raise ValueError('ambiguous end turn')
        label, = labels
        scores = label['values']
        mass = math.fsum(scores)
        if mass <= 0:
            raise ValueError('zero teacher value mass')
        target = (winner-actor) % 4
        rows.append((label['forced'], target, scores, mass))
    if (not rows or len(rows) != game['coverage']['end_turns']
            or sum(r[0] for r in rows) != game['coverage']['forced_ends']):
        raise ValueError('wrong end coverage')
    return rows


def metrics(rows):
    if not rows:
        return None
    losses = []
    raw, normalized, truth, mass = [], [], [], []
    for _, target, scores, total in rows:
        mass.append(total)
        raw.append(scores[0])
        normalized.append(scores[0]/total)
        truth.append(int(target == 0))
        losses.append([-math.log(max(scores[i]/total, 1e-12)) for i in range(4)])
    nll = [fmean(loss[order[row[1]]] for loss, row in zip(losses, rows, strict=True))
           for order in ORDERS]

    def actor(probs):
        return dict(predicted=fmean(probs), brier=fmean((p-y)**2 for p, y in zip(probs, truth, strict=True)))

    return dict(rows=len(rows), mass=fmean(mass), abs_mass_error=fmean(abs(m-1) for m in mass),
                observed=fmean(truth), raw=actor(raw), normalized=actor(normalized), nll=nll)


def summarize(blocks):
    """One equal-weight observation per game with eligible turns in each stratum."""
    game_stats = [metrics(b) for b in blocks if b]
    n = len(game_stats)
    if n < 2:
        raise ValueError('insufficient games')
    contrasts = {}
    for i, order in enumerate(ORDERS):
        diffs = [game['nll'][i]-game['nll'][0] for game in game_stats]
        contrasts[''.join(map(str, order))] = dict(
            nll=fmean(game['nll'][i] for game in game_stats), excess=fmean(diffs),
            paired_se=stdev(diffs)/math.sqrt(n))
    result = dict(games=n, rows=sum(g['rows'] for g in game_stats), orders=contrasts)
    for key in ('mass', 'abs_mass_error', 'observed'):
        result[key] = fmean(g[key] for g in game_stats)
    for key in ('raw', 'normalized'):
        result[key] = {field: fmean(g[key][field] for g in game_stats) for field in ('predicted', 'brier')}
    return result


def run(folder, digest, audit_path, audit_pin, out):
    refuse_existing(out)
    rev = source_revision()
    seal = pinned(folder/'DONE.json', digest)
    audit = pinned(audit_path, audit_pin)
    if (rev['dirty'] or not rev['head'] or seal['revision'] != PRODUCER or audit['source'] != AUDITOR
            or audit['input_sha256'] != digest or audit['games'] != SIZE
            or audit['use'] != 'training-only' or seal['use'] != 'training-only'
            or hashlib.sha256(json.dumps(seal['seeds']).encode()).hexdigest() != SEEDS):
        raise ValueError('unverified TRAIN input')
    games = {}
    for seed in seal['seeds']:
        name = f'{seed}.json'
        game = pinned(folder/name, seal['files'][name])
        if (game['seed'] != seed or game['teacher'] != seal['teacher'] or game['truncated']
                or game['use'] != 'training-only' or game['revision'] != PRODUCER):
            raise ValueError('game identity mismatch')
        games[seed] = endings(game)
    panels = {name: summarize([[r for r in rows if flag is None or r[0] is flag]
                               for rows in games.values()])
              for name, flag in [('all', None), ('forced', True), ('voluntary', False)]}
    if (panels['all']['rows'] != audit['stats']['picked_END_TURN'] + panels['forced']['rows']
            or source_revision() != rev):
        raise ValueError('audit count or revision changed')
    result = dict(source=rev, input_sha256=digest, audit_sha256=audit_pin, use='training-only',
                  panels=panels, per_game={s: metrics(rows) for s, rows in games.items()})
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]))
