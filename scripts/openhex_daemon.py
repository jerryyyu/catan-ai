"""OpenHex ladder daemon: our served policy plays 4p ladder games through the bridge.

    uv run --with numpy python scripts/openhex_daemon.py --api-key KEY --mode 4p [--games N]

The bot must already be registered for the mode (this script never registers one; see
``tools/openhex/README.md``). Loop: play any active game, else join the mode's queue and wait;
after ``--games`` games (or Ctrl-C) leave the queue. Each game is played by
``tools.openhex.client.SeatDriver`` (the same code path as ``scripts/openhex_local.py``): it answers
discards and trade offers while not the current player, polls our trade offers for acceptances, and
records every state snapshot it decided on, our decisions and replies, every submitted action with
the server's answer (refusals included) and think times under ``runs/openhex/<game_id>/``.

``--replay runs/openhex/<game_id>`` re-runs the recorded decisions offline through the bridge (no
network, no API key) and reports which replies differ.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from tools.openhex.client import API_BASE, LadderClient, SeatDriver, replay  # noqa: E402
from tools.openhex.decide import POLICY, Bridge  # noqa: E402

RECORDS = ROOT / 'runs' / 'openhex'
MODES = {'1v1': 2, '3p': 3, '4p': 4}


def _summary(stats: dict) -> dict:
    think = sorted(stats['think_ms'])
    out = {k: v for k, v in stats.items() if k != 'think_ms'}
    out['think_ms_p50'] = think[len(think) // 2] if think else None
    out['think_ms_p95'] = think[min(len(think) - 1, int(0.95 * len(think)))] if think else None
    out['think_ms_max'] = think[-1] if think else None
    # The predeclared health bar (experiments/openhex-ladder.json): a clean completion, no refusals, and the
    # server's own action log shows no move made for us (timeouts) and no removal. Unverifiable is unhealthy.
    out['healthy'] = (stats.get('end_reason') == 'completed' and stats.get('rejected') == 0
                      and stats.get('server_refused') == 0 and stats.get('ambiguous_writes') == 0
                      and stats.get('timeouts') == 0 and stats.get('removed') is False
                      and stats.get('log_verified') is True)
    return out


def run(client, bridge, *, mode: str = '4p', games: int | None = None, records: Path = RECORDS,
        queue_poll: float = 10.0, poll: float = 1.0, offer_wait: float = 5.0, log=print) -> list[dict]:
    """Play ``games`` ladder games (None: until interrupted); always leave the queue at the end."""
    if mode != '4p':
        raise ValueError('the bridge plays 4-player games only (--mode 4p)')
    played = []
    try:
        while games is None or len(played) < games:
            active = client.active_games()
            if active:
                game_id = active[0]['id']
                log(f'playing {game_id}')
                record_dir = records / game_id
                record_dir.mkdir(parents=True, exist_ok=True)
                meta = {'game_id': game_id, 'policy': bridge.policy_name, 'seed': bridge.seed, 'mode': mode,
                        'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
                (record_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
                driver = SeatDriver(client, bridge, game_id, record_dir=record_dir, poll=poll,
                                    offer_wait=offer_wait, log=log)
                try:
                    stats = driver.run()
                except BaseException:  # interrupted or failed mid-game: keep a receipt that says so
                    stats = dict(driver.stats, end_reason='interrupted', timeouts=None, removed=None,
                                 log_verified=False)
                    summary = {**meta, 'game': None, 'stats': _summary(stats)}
                    (record_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
                    raise
                final = client.get_state(game_id).get('game', {})
                summary = {**meta, 'game': final, 'stats': _summary(stats)}
                (record_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
                log(json.dumps({'game_id': game_id, 'winner': final.get('winner'), 'end': stats['end_reason'],
                                'timeouts': stats['timeouts'], 'healthy': summary['stats']['healthy'],
                                'rejected': stats['rejected'],
                                'fallbacks': stats['fallbacks'], 'decisions': stats['decisions']}))
                played.append(summary)
                continue
            status = client.join_queue(mode)
            if status not in (200, 409):
                log(f'queue join returned HTTP {status}')
            client.sleep(queue_poll)
    finally:
        client.leave_queue(mode)
    return played


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--api-key', help='the registered bot\'s API key (required unless --replay)')
    parser.add_argument('--mode', default='4p', choices=sorted(MODES))
    parser.add_argument('--games', type=int, help='stop after this many games (default: run until Ctrl-C)')
    parser.add_argument('--policy', default=POLICY)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--base-url', default=API_BASE)
    parser.add_argument('--records', type=Path, default=RECORDS)
    parser.add_argument('--replay', type=Path, help='replay a recorded game directory offline and exit')
    args = parser.parse_args(argv)
    if args.replay:
        meta_path = args.replay / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        bridge = Bridge(meta.get('policy', args.policy), seed=int(meta.get('seed', args.seed)))
        print(json.dumps(replay(args.replay, bridge), indent=2))
        return 0
    if not args.api_key:
        parser.error('--api-key is required (the daemon never registers a bot)')
    if args.mode != '4p':
        parser.error('the bridge plays 4-player games only (--mode 4p)')
    bridge = Bridge(args.policy, seed=args.seed)
    bridge.policy_for('startup-check')  # fail now, not mid-game, if the policy cannot load
    bridge.end_game('startup-check')
    client = LadderClient(args.api_key, args.base_url)
    try:
        run(client, bridge, mode=args.mode, games=args.games, records=args.records)
    except KeyboardInterrupt:
        print('stopped', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
