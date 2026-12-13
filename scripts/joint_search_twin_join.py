"""Check S0 scores after replay validation, before producing training-only S1 labels."""
import math

from catan_ai.hybrid_serving import PICKER
from scripts.joint_search_twin import targets


def finite(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError('invalid score component')
    return x


def checked_scores(plans, menu):
    priors = {}
    for p in plans:
        i = p['first_move']
        if type(i) is not int or not 0 <= i < len(menu):
            raise ValueError('bad first move')
        first = p['plan'][0] if p['plan'] else {'type': 'end_turn'}
        if first != menu[i] or menu.index(first) != i:
            raise ValueError('first action mismatch')
        lp = finite(p['log_prior'])
        if lp > 0 or priors.setdefault(i, lp) != lp:
            raise ValueError('inconsistent log prior')
    peak = max(priors.values())
    scores = []
    for p in plans:
        penalty = min(PICKER['max_penalty'], PICKER['prior_weight'] * (peak-p['log_prior']))
        if finite(p['penalty']) != penalty:
            raise ValueError('wrong capped penalty')
        bias = finite(p['road_bias'])
        kinds = {move['type'] for move in p['plan']}
        if bias and ('build_road' not in kinds or 'build_settlement' in kinds):
            raise ValueError('unexpected road bias')
        if p['raw'] == 'inf' and p['final'] == 'inf' and not bias:
            scores.append(math.inf)
            continue
        expected = finite(p['raw']) + bias - penalty
        actual = finite(p['final'])
        if not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('wrong final score')
        scores.append(actual)
    return scores


def joined_targets(row, menu, action, *, temperature):
    """Supply the native replay menu and action in engine order, after S0.verify_join."""
    if ('search' in row or row['schema'] != 'catan-s0-search-sidecar-v1' or row['kind'] not in ('forced', 'skipped', 'searched')
            or row['menu_size'] != len(menu) or row['legal_actions'] != list(menu) or row['action'] != action):
        raise ValueError('mismatched replay menu or action')
    submitted = menu.index(action) if action in menu else None
    if row['submitted'] != submitted or type(row['submitted']) is not type(submitted):
        raise ValueError('wrong submitted index')
    plans = row['plans']
    if (row['scores'] != [p['final'] for p in plans]
            or row['first_moves'] != [p['first_move'] for p in plans]):
        raise ValueError('inconsistent plan arrays')
    chosen = row['chosen']
    if not plans:
        reason = 'no_plan' if row['kind'] == 'searched' else None
        if chosen is not None or row['overridden'] is not bool(reason) or row['override_reason'] != reason:
            raise ValueError('inconsistent empty search')
        return None
    if row['kind'] != 'searched' or row['source'] != 'ranked_picker':
        raise ValueError('unexpected plans')
    scores = checked_scores(plans, menu)
    if type(chosen) is not int or chosen != max(range(len(scores)), key=scores.__getitem__):
        raise ValueError('wrong winning plan')
    reason = None
    if submitted != plans[chosen]['first_move']:
        if plans[chosen]['plan']:
            raise ValueError('unexpected override')
        reason = 'end_of_turn_offer' if action['type'] == 'offer_trade' else 'development_fallback'
    if row['overridden'] is not bool(reason) or row['override_reason'] != reason:
        raise ValueError('incorrect override reason')
    if reason or scores[chosen] == math.inf:
        return None
    return targets(len(menu), submitted, row['first_moves'], scores, chosen, temperature=temperature)


def checked_game(record, rows, *, temperature, obs_digest=None):
    """Generate aligned policy inputs from replay only. Do not zip native_rows with decisions:
    it appends a second placement-value example for each starting settlement.
    """
    from catan_ai.engine import Game
    from scripts.direct_shards import record_moves
    from scripts.joint_inputs import joint_inputs
    from scripts.joint_native import actor_view
    from scripts.joint_rank import screened_context

    game = Game.new(record['players'], record['seed'])
    examples = []
    for index, ((seat, action, flags), row) in enumerate(zip(record_moves(record), rows, strict=True)):
        if (game.winner is not None or game.current != seat or flags != {} or row['rotation'] != 0
                or row['game_id'] != f"{record['seed']}:r0" or row['seed'] != record['seed']
                or (row['decision_index'], row['seat'], row['phase'], row['turn'])
                != (index, seat, game.phase, game.turn)):
            raise ValueError('decision mismatch')
        if obs_digest is not None:
            from catan_ai.observation import Observation
            if obs_digest(Observation.from_game(game, seat)) != row['obs_sha256']:
                raise ValueError('actor observation drift')
        view = actor_view(game, seat)
        if row['kind'] == 'forced' and len(view.actions) != 1:
            raise ValueError('false forced label')
        target = joined_targets(row, view.actions, action, temperature=temperature)
        if target is not None:
            data = joint_inputs(screened_context(view))
            if len(data['actions']) != target.menu_size:
                raise ValueError('candidate count changed')
            examples.append((index, data, target))
        game.apply(seat, action)
    if game.winner is None or (game.winner, game.turn) != (record['winner'], record['turns']):
        raise ValueError('wrong replay outcome')
    return examples


def checked_manifest(folder, *, digest, producer, split):
    """Bind a reviewed S0 revision and exact sealed artifact before S0.verify_join."""
    import json
    import re
    from catan_ai.hybrid_serving import PRIMARY, RELEASES
    import hashlib

    path = folder/'manifest.json'
    raw = path.read_bytes()
    if not re.fullmatch('[a-f0-9]{40}', producer) or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('wrong producer or manifest hash')
    meta = json.loads(raw)
    if (meta['revision'] != dict(head=producer, dirty=False) or meta['schema'] != 'catan-s0-search-sidecar-v1'
            or meta['backend'] != 'cython' or meta['policy'] != PRIMARY or meta['picker'] != PICKER
            or meta['rotation'] != 0 or meta['truncated'] or meta['seed_split'] != split
            or meta['bot_identity']['joint_sha256'] != RELEASES[PRIMARY][1]):
        raise ValueError('wrong recording identity or split')
    for field, name in [('sidecar', 'sidecar.jsonl'), ('replay', 'replay.actions.jsonl.gz')]:
        h = hashlib.sha256()
        with (folder/name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                h.update(chunk)
        if meta[field]['path'] != name or h.hexdigest() != meta[field]['sha256']:
            raise ValueError('wrong recording artifact')
    return meta


def fixture_counts(folder, *, digest, producer, start, count, temperature):
    """Check a sealed native fixture after the recorder's observation-hash verification.
    Only return coverage. A fixture must never become a training split.
    """
    from collections import Counter
    import json
    from scripts.direct_shards import read_action_records

    pins = dict(digest=digest, producer=producer, split={'fixture': [start, count]})
    meta = checked_manifest(folder, **pins)
    games = read_action_records(folder/'replay.actions.jsonl.gz')
    if count < 1 or [g['seed'] for g in games] != list(range(start, start+count)):
        raise ValueError('unexpected fixture seeds')
    totals = Counter()
    with (folder/'sidecar.jsonl').open() as stream:
        for record, description in zip(games, meta['games'], strict=True):
            if (record['policy'] != meta['policy'] or record['bot_identity'] != meta['bot_identity']
                    or description['seed'] != record['seed'] or description['winner'] != record['winner']
                    or description['turns'] != record['turns'] or description['truncated']
                    or description['decisions'] != len(record['actions'])):
                raise ValueError('game identity mismatch')
            rows = [json.loads(stream.readline()) for _ in record['actions']]
            examples = checked_game(record, rows, temperature=temperature)
            eligible = {index for index, _, _ in examples}
            for index, row in enumerate(rows):
                reason = row['kind']
                if reason == 'searched':
                    reason = row['override_reason'] or ('winning' if 'inf' in row['scores'] else
                                                       'eligible' if index in eligible else 'single_move')
                totals[reason] += 1
        if stream.readline() or sum(totals.values()) != meta['sidecar']['rows']:
            raise ValueError('unexpected sidecar length')
    checked_manifest(folder, **pins)
    return dict(totals)
