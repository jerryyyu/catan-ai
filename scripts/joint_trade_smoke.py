"""Integration only. Four rotations, all healthy and at least one proposal required."""
import json
from pathlib import Path
import sys
import time

from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_field import healthy
from scripts.joint_trade_field import TRADE
from tools.openhex.arena import admit, play_game, source_revision
from catan_ai.engine import BACKEND


def run(out, *, spec=TRADE, seed=14759999, diagnostic="offer_count"):
    refuse_existing(out)
    start = time.monotonic()
    cfg = json.loads(spec.read_bytes())
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython required')
    admission = admit(cfg)
    m = cfg['matchups'][0]
    games = [play_game(seed, i, [m['candidate'], *m['opponents']], cfg['max_actions'])[0] for i in range(4)]
    offers = [d for g in games for d in g['diagnostics'][g['rotation']] if diagnostic in d]
    passed = bool(offers) and all(healthy(g) for g in games)
    if source_revision() != revision:
        raise ValueError('source changed')
    report = dict(seed=seed, config=cfg, config_sha256=sha256(spec), backend=BACKEND, source=revision,
                  admission=admission, per_game=games, offers=len(offers), passed=passed,
                  truncated=sum(g['truncated'] for g in games), elapsed_s=time.monotonic()-start,
                  interval=None, purpose='integration only, one board')
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    if not passed:
        raise ValueError('integration failed')


if __name__ == '__main__':
    run(Path(sys.argv[1]))
