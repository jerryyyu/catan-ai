"""Isolate learned post-roll knight deferral from all other planner changes."""
import json
import math
from pathlib import Path
import random
import sys

from catan_ai.local_checkpoint import select_parameter_checkpoint
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_cards import BACKEND, DeferKnight, KNIGHT
from scripts.joint_field import PRIOR, candidate_game_id, healthy, load, reader, timed_driver
from scripts.joint_picker_speed import FastPicker
from tools.openhex.arena import admit, percentile, play_game, seat_assignment, source_revision, verdict

SPEC = Path('experiments/joint-172-knight.json')


class Holding(DeferKnight, FastPicker):
    """Use the same optimized picker as control under the #255 routing rule."""


def driver(client, color, seed, arg, enabled):
    game_id = candidate_game_id(seed, color)
    cfg = json.loads(SPEC.read_bytes())
    base = json.loads(PRIOR.read_bytes())
    if any(cfg[k] != base[k] for k in ('artifacts', 'fit', 'fit_revision', 'picker')):
        raise ValueError('changed prior')
    model = load(arg)
    history = reader(client, game_id, dice=True)
    audit = dict(eligible=0, deferred=0, enabled=enabled)

    class Tracked(Holding if enabled else FastPicker):
        def choose(self, view, seat):
            pick = super().choose(view, seat)
            served = self.card_choice[0] if enabled else pick
            eligible = (view.phase == 'actions' and served == KNIGHT and served in view.actions
                        and {'type': 'end_turn'} in view.actions)
            if pick != served and (not eligible or pick != {'type': 'end_turn'}):
                raise ValueError('unexpected card change')
            audit['eligible'] += int(eligible)
            audit['deferred'] += int(served != pick)
            return pick

    def factory(derived_seed):
        select_parameter_checkpoint()
        return Tracked(random.Random(derived_seed), model, cfg['picker'], lambda: history()[1])

    seat = timed_driver(client, color, seed, game_id, factory)
    seat.bridge.diagnostics.append(dict(knights=audit))
    return seat


def defer(*, client, color, seed, arg):
    return driver(client, color, seed, arg, True)


def prior(*, client, color, seed, arg):
    return driver(client, color, seed, arg, False)


def details(game, m):
    i = game['rotation']
    if i not in range(4) or game['candidate_position'] != i or game['seats'] != seat_assignment(
            [m['candidate'], *m['opponents']], i):
        raise ValueError('wrong rotation')
    diag = game['diagnostics'][i]
    record, = [d['knights'] for d in diag if 'knights' in d]
    times = [d['candidate_ms'] for d in diag if 'candidate_ms' in d]
    n, k = record['eligible'], record['deferred']
    if (record['enabled'] is not (m['name'] == 'defer') or not times
            or any(not math.isfinite(t) or t < 0 for t in times)
            or type(n) is not int or type(k) is not int or not 0 <= k <= n <= len(times)
            or (not record['enabled'] and k)):
        raise ValueError('invalid knight audit')
    return times, n, k


def smoke():
    cfg = json.loads(SPEC.read_bytes())
    path = Path('runs/smoke1.json')
    refuse_existing(path)
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    admission = admit(cfg)
    print(admission['power'], flush=True)
    rows = []
    changes = 0
    for i in range(4):
        pair = []
        for m in cfg['matchups']:
            g, _ = play_game(cfg['smoke_seed'], i, [m['candidate'], *m['opponents']], cfg['max_actions'])
            if not healthy(g):
                raise ValueError(f"unhealthy game {g.get('crash')}")
            _, n, k = details(g, m)
            print(i, m['name'], n, k, g['action_trace_sha256'], flush=True)
            changes += k
            pair.append(g)
        check_pair(*pair, cfg)
        rows.extend(pair)
    if not changes or source_revision() != rev:
        raise ValueError('no intervention or changed checkout')
    result = dict(config=cfg, source=rev, backend=BACKEND, admission=admission, per_game=rows,
                  changes=changes, truncated=0, elapsed_s=sum(r['seconds'] for r in rows),
                  interval=None, purpose='integration only')
    publish(path, lambda p: p.write_text(json.dumps(result, allow_nan=False)))


def check_pair(a, b, cfg):
    _, _, k = details(a, cfg['matchups'][0])
    same = a['action_trace_sha256'] == b['action_trace_sha256']
    if (a['seed'], a['rotation']) != (b['seed'], b['rotation']) or same != (k == 0):
        raise ValueError('unexpected trace divergence')


def verify():
    root = Path('runs/arena1')
    cfg = json.loads(SPEC.read_bytes())
    admission = json.loads(json.dumps(admit(cfg)))
    rev = source_revision()
    receipts, pins, audit = {}, {}, {}
    faults = 0
    start, count = cfg['seeds']
    paired = {}
    for m in cfg['matchups']:
        name = m['name']
        path = root/(name+'.json')
        pins[name] = sha256(path)
        r = receipts[name] = json.loads(path.read_bytes())
        rows = r['per_game']
        by = paired[name] = {(g['seed'], g['rotation']): g for g in rows}
        if (rev['dirty'] or BACKEND != 'cython' or r['source'] != rev or r['engine_backend'] != BACKEND
                or r['config_sha256'] != sha256(SPEC) or r['config'] != cfg or r['admission'] != admission
                or r['matchup'] != m or len(rows) != 4*count or sha256(path) != pins[name]
                or set(by) != {(s, i) for s in range(start, start+count) for i in range(4)}):
            raise ValueError('changed arena inputs')
        times = []
        eligible = deferred = changed_games = 0
        for g in rows:
            faults += int(not healthy(g))
            ms, n, k = details(g, m)
            times.extend(ms)
            eligible += n
            deferred += k
            changed_games += int(k > 0)
        audit[name] = dict(eligible=eligible, deferred=deferred, changed_games=changed_games,
                           p95=percentile(times, .95))
    for key, a in paired['defer'].items():
        check_pair(a, paired['prior'][key], cfg)
    result = verdict(cfg, receipts)
    result.update(receipts=pins, audit=audit, faults=faults)
    if faults or not audit['defer']['deferred'] or any(
            a['p95'] > cfg['gates'][0]['max_p95_ms'] for a in audit.values()):
        result['verdict'] = 'FAIL'
    publish(root/'verified.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(result)


if __name__ == '__main__':
    {'smoke': smoke, 'verify': verify}[sys.argv[1]]()
