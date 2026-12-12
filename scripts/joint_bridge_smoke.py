"""Offline integration and timing test on actual OpenHex turns, no strength gate."""

import argparse
import json
import math
from pathlib import Path
import time

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, sha256
from scripts.joint_beam import make
from scripts.openhex_build import verify
from tools.openhex.arena import _pin_economic_binding, play_game, source_revision


def instrumented(*, client, color, seed, arg):
    """Attach candidate-only bridge timing and fallback reasons to the standard arena row."""
    if arg.startswith('scale:'):
        from scripts.joint_routing import routed_driver
        driver = routed_driver(client, color, seed, arg.removeprefix('scale:'))
    else:
        aligned = arg.startswith('pilot:')
        driver = make(client, color, seed, arg.removeprefix('pilot:'), history='pilot' if aligned else None)
    bridge = driver.bridge
    decide = bridge.decide

    def measured(*args, **kwargs):
        reply = decide(*args, **kwargs)
        bridge.diagnostics.append(dict(phase=reply['decision'], ms=reply['think_ms'],
                                       move=reply['action']['type'], fallback=reply.get('fallback'),
                                       allowed=reply['allowed'], knight_hex='robber_action' in reply))
        return reply

    bridge.decide = measured
    return driver


def report(rows, cfg):
    start, count = cfg['seeds']
    if [(r['seed'], r['rotation']) for r in rows] != [
            (seed, rot) for seed in range(start, start + count) for rot in range(4)]:
        raise ValueError('incomplete rotations')
    timing = sorted(d['ms'] for r in rows for d in r['diagnostics'][r['rotation']] if 'ms' in d)
    p95 = timing[math.ceil(.95 * len(timing))-1] if timing else None
    truncated = sum(r['truncated'] for r in rows)
    failures = sum(not r['healthy'] or not any('ms' in d for d in r['diagnostics'][r['rotation']]) or
                   any(r[k][r['rotation']] for k in ('defaults', 'fallbacks', 'reply_fallbacks'))
                   for r in rows)
    # Treat rotations as dependent, seeds as independent. Only descriptive.
    rate = sum(r['candidate_won'] for r in rows) / len(rows)
    radius = math.sqrt(math.log(40) / (2 * count))
    return dict(games=len(rows), truncated=truncated, failures=failures, decisions=len(timing),
                bridge_p95_ms=p95, win_fraction=rate, hoeffding95=[max(0., rate-radius), min(1., rate+radius)],
                passed=not truncated and not failures and p95 is not None and p95 <= cfg['max_bridge_p95_ms'])


def run(fit, out, *, aligned=False, scale_input=None):
    import torch
    from catan_ai.bots import make_policy

    started = time.monotonic()
    revision = source_revision()
    if BACKEND != 'cython' or revision['dirty']:
        raise ValueError('requires clean Cython checkout')
    cfg = json.loads(Path('experiments/joint-172-bridge.json').read_bytes())
    if scale_input is not None:
        from scripts.joint_routing import PRODUCTION, scale_identity
        cfg = json.loads(Path('experiments/joint-172-scale-integration.json').read_bytes())
        if aligned or cfg['production'] != PRODUCTION:
            raise ValueError('scale requires corrected history and pinned production')
        cfg.update(scale_identity(fit, scale_input, cfg))
    elif aligned:
        cfg.update(history='pilot', stage='Matched #186 integration seeds. Use filtered public events without roll '
                   'totals to match the frozen pilot. Same health and latency gates, no strength claim.')
    seal = fit / 'DONE.json'
    if sha256(seal) != cfg['receipt']:
        raise ValueError('wrong fit receipt')
    done = json.loads(seal.read_bytes())
    path = fit / 'epoch-3.pt'
    if not done['passed'] or done['epochs'][-1]['sha256'] != cfg['checkpoint'] or sha256(path) != cfg['checkpoint']:
        raise ValueError('wrong checkpoint')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seeds'][0])
    economic = _pin_economic_binding()
    identity = make_policy(cfg['production'], 172).admission_identity()
    reference = verify()
    out.mkdir(parents=True, exist_ok=False)
    start, count = cfg['seeds']
    summaries = {}
    for width in (cfg['arms'] if scale_input is not None else cfg['widths']):
        began = time.monotonic()
        prefix = 'scale:' if scale_input is not None else ('pilot:' if aligned else '')
        spec = f"plugin:scripts.joint_bridge_smoke:instrumented:{prefix}{width}:{cfg['checkpoint']}:{path}"
        rows = []
        for seed in range(start, start + count):
            for rot in range(4):
                row, _ = play_game(seed, rot, [spec] + ['ours:' + cfg['production']] * 3)
                rows.append(row)
                print(width, seed, rot, row['healthy'], row['crash'], row['turns'], flush=True)
        if (source_revision() != revision or verify() != reference or sha256(path) != cfg['checkpoint']
                or sha256(seal) != cfg['receipt'] or _pin_economic_binding() != economic
                or make_policy(cfg['production'], 172).admission_identity() != identity):
            raise ValueError('changed inputs')
        summary = report(rows, cfg)
        key = 'arm' if scale_input is not None else 'width'
        receipt = dict(config=cfg, **{key: width}, revision=revision, backend=BACKEND, openhex=reference,
                       economic=economic, production=identity, rows=rows, summary=summary,
                       elapsed_s=time.monotonic()-began)
        dest = out / (f'{width}.json' if scale_input is not None else f'w{width}.json')
        publish(dest, lambda p, data=receipt: p.write_text(json.dumps(data, allow_nan=False)))
        summaries[width] = dict(summary, sha256=sha256(dest))
    result = dict(arms=summaries, elapsed_s=time.monotonic()-started)
    publish(out / 'DONE.json', lambda p: p.write_text(json.dumps(result, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fit', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--aligned', action='store_true')
    parser.add_argument('--scale-input', type=Path)
    args = parser.parse_args()
    run(args.fit, args.out, aligned=args.aligned, scale_input=args.scale_input)
