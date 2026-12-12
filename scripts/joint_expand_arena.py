"""Seat-paired DEV test of the pre-offer settlement decision from #263."""
import json
import math
from pathlib import Path
import random
import sys

from catan_ai.engine import BACKEND
from catan_ai.local_checkpoint import select_parameter_checkpoint
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_expand_vote import Vote, before_offer
from scripts.joint_field import PRIOR, candidate_game_id, healthy, load, reader, timed_driver
from scripts.joint_picker_speed import FastPicker
from tools.openhex.arena import admit, percentile, play_game, seat_assignment, source_revision, verdict

SPEC = Path('experiments/joint-172-expand-arena.json')


class Scoped(Vote):
    def _expansion(self, view, seat):
        self.in_scope = before_offer(self.read_history())
        if self.in_scope and self.audit['enabled']:
            return super()._expansion(view, seat)
        return FastPicker._expansion(self, view, seat)

    def settlement_sequences(self, view, seat):
        paths = super().settlement_sequences(view, seat)
        if paths and self.in_scope:
            self.audit['eligible'] += 1
        return paths


def driver(client, color, seed, arg, enabled):
    game_id = candidate_game_id(seed, color)
    cfg = json.loads(SPEC.read_bytes())
    base = json.loads(PRIOR.read_bytes())
    if any(cfg[k] != base[k] for k in ('artifacts', 'fit', 'fit_revision', 'picker')):
        raise ValueError('changed prior')
    model = load(arg)
    history = reader(client, game_id, dice=True)
    audit = dict(eligible=0, enabled=enabled)

    def factory(derived_seed):
        select_parameter_checkpoint()
        bot = Scoped(random.Random(derived_seed), model, cfg['picker'], lambda: history()[1])
        bot.audit = audit
        return bot

    seat = timed_driver(client, color, seed, game_id, factory)
    seat.bridge.diagnostics.append(dict(expansion=audit))
    return seat


def vote(*, client, color, seed, arg):
    return driver(client, color, seed, arg, True)


def prior(*, client, color, seed, arg):
    return driver(client, color, seed, arg, False)


def expansion_count(diag, enabled):
    log, = [x['expansion'] for x in diag if 'expansion' in x]
    if log['enabled'] is not enabled:
        raise ValueError('invalid expansion diagnostics')
    return log['eligible']


def audit(rows, cfg, block, *, names=('vote', 'prior'), count_fn=expansion_count):
    start, count = block
    expected = {(s, i) for s in range(start, start+count) for i in range(4)}
    traces, stats = {}, {}
    faults = 0
    for matchup in cfg['matchups']:
        name = matchup['name']
        by = traces[name] = {}
        times = []
        for game in rows[name]:
            faults += int(not healthy(game))
            i = game['rotation']
            key = game['seed'], i
            seats = [matchup['candidate'], *matchup['opponents']]
            if (key not in expected or key in by or game['candidate_position'] != i
                    or game['seats'] != seat_assignment(seats, i)):
                raise ValueError('invalid pairing')
            diag = game['diagnostics'][i]
            elapsed = [x['candidate_ms'] for x in diag if 'candidate_ms' in x]
            n = count_fn(diag, name == names[0])
            digest = game['action_trace_sha256']
            if (type(n) is not int
                    or not elapsed or not 0 <= n <= len(elapsed) or len(digest) != 64
                    or any(not math.isfinite(t) or t < 0 for t in elapsed)):
                raise ValueError('invalid expansion diagnostics')
            by[key] = digest, n
            times.extend(elapsed)
        if set(by) != expected:
            raise ValueError('incomplete block')
        stats[name] = dict(p95=percentile(times, .95), eligible=sum(n for _, n in by.values()))
    changed = 0
    for key, (a, n) in traces[names[0]].items():
        b, m = traces[names[1]][key]
        if (a != b and not min(n, m)) or (a == b and n != m):
            raise ValueError('unexplained difference')
        changed += int(a != b)
    return dict(changed=changed, stats=stats, faults=faults)


def run(smoke, *, spec=SPEC, names=('vote', 'prior'), field='expansion', count_fn=expansion_count):
    cfg = json.loads(spec.read_bytes())
    rev = source_revision()
    root = Path('runs/arena1')
    path = Path('runs/smoke1.json') if smoke else root/'verified.json'
    refuse_existing(path)
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    admission = json.loads(json.dumps(admit(cfg)))
    arms = cfg['matchups']
    if [m['name'] for m in arms] != list(names) or arms[0]['opponents'] != arms[1]['opponents']:
        raise ValueError('changed comparison')
    if smoke:
        start, count = cfg['integration']['seeds']
        rows = {m['name']: [] for m in arms}
        for seed in range(start, start+count):
            for i in range(4):
                for m in arms:
                    g, _ = play_game(seed, i, [m['candidate'], *m['opponents']], cfg['max_actions'])
                    if not healthy(g):
                        raise ValueError(f"unhealthy integration game {g.get('crash')}")
                    rows[m['name']].append(g)
                    print(seed, i, m['name'], g['action_trace_sha256'], flush=True)
        report = audit(rows, cfg, (start, count), names=names, count_fn=count_fn)
        if not report['changed']:
            raise ValueError('no intervention')
        result = dict(config=cfg, source=rev, backend=BACKEND, admission=admission,
                      per_game=rows, truncated=0, interval=None, purpose='integration only',
                      elapsed_s=sum(g['seconds'] for arm in rows.values() for g in arm))
    else:
        receipts, pins = {}, {}
        for m in arms:
            name = m['name']
            p = root/(name+'.json')
            pins[name] = sha256(p)
            r = receipts[name] = json.loads(p.read_bytes())
            if (r['source'] != rev or r['engine_backend'] != BACKEND or r['config'] != cfg
                    or r['config_sha256'] != sha256(spec) or r['admission'] != admission
                    or r['matchup'] != m or sha256(p) != pins[name]):
                raise ValueError('arena receipt mismatch')
        report = audit({k: r['per_game'] for k, r in receipts.items()}, cfg, cfg['seeds'],
                       names=names, count_fn=count_fn)
        result = verdict(cfg, receipts)
        result['receipts'] = pins
        if (report['faults'] or not report['changed'] or any(
                v['p95'] > cfg['gates'][0]['max_p95_ms'] for v in report['stats'].values())):
            result['verdict'] = 'FAIL'
    if source_revision() != rev:
        raise ValueError('checkout changed')
    result[field] = report
    publish(path, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(sha256(path), report, result.get('verdict'))


if __name__ == '__main__':
    run({'smoke': True, 'verify': False}[sys.argv[1]])
