"""OpenHex ladder daemon: our served policy plays 4p ladder games through the bridge.

    uv run --with numpy python scripts/openhex_daemon.py --api-key-file PATH --mode 4p [--games N]

``--api-key-file`` names a file holding the bot's API key (mode 0600 or stricter); the daemon reads it itself, so
the key never appears in argv, in ``scripts/cython_run.py``'s command echo, in logs or in records. ``--api-key KEY``
is kept for back-compat only: it puts the key on the command line, where wrappers and ``ps`` can see it.

The bot must already be registered for the mode (this script never registers one; see
``tools/openhex/README.md``). Loop: play any active game, else join the mode's queue and wait;
after ``--games`` games (or Ctrl-C) leave the queue. Each game is played by
``tools.openhex.settle.QuickSettleDriver`` (``client.SeatDriver``, the code path of ``scripts/openhex_local.py``, with a
trade answer the server failed with HTTP 500 settled by reading the game instead of a 65 s wait): it answers
discards and trade offers while not the current player, polls our trade offers for acceptances, and
records every state snapshot it decided on, our decisions and replies, every submitted action with
the server's answer (refusals included) and think times under ``runs/openhex/<game_id>/``.

``--release`` picks a ladder seat from ``RELEASES`` (docs/AI_POLICIES.md describes each); the default is
``LADDER_RELEASE``. A counted seat sees the per-viewer hand history rebuilt from the server's seat-filtered event
stream; on the ladder it is non-strict: a decision whose stream read or history fails falls back to the hand snapshot
and its reply says so (``card_counting.fallback``, the exception class only). ``--policy NAME`` instead plays any
policy on the snapshot bridge, with ``--count-cards`` opting it into counting.

``--replay runs/openhex/<game_id>`` re-runs the recorded decisions offline through the bridge (no
network, no API key) and reports which replies differ.
"""
from __future__ import annotations

import argparse
import json
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from catan_ai.bots import parse_policy
from scripts.seats import C01VM, C02V, COUNTED, Closer, Look, Seat, Stock, Swap, build, encoder_v3
from scripts.value_swap_seat import (PINS, PINS_V3, RELEASE_14, RELEASE_16, RELEASE_16_VP, RELEASE_18)
from tools.openhex.client import API_BASE, LadderClient, replay
from tools.openhex.decide import Bridge
from tools.openhex.settle import IDENTITY as SETTLE, QuickSettleDriver as SeatDriver

RECORDS = ROOT / 'runs' / 'openhex'
MODES = {'1v1': 2, '3p': 3, '4p': 4}



@dataclass(frozen=True, slots=True)
class Release:
    seat: Seat
    counted: bool = True

    @property
    def policy(self) -> str:
        return self.seat.policy if isinstance(self.seat, Stock) else COUNTED


T15C, T16V3 = 'checkpoints/value-t15c', 'checkpoints/value-t16v3'
RELEASES: dict[str, Release] = {
    'r24': Release(Look(C02V, turn_net=True)),
    'r23': Release(Closer(C02V, turn_net=True)),
    'r22': Release(Closer(C02V)),
    'r21': Release(Closer(C01VM)),
    'r20': Release(Swap(C01VM, RELEASE_18)),
    'r19': Release(Swap(T16V3, RELEASE_18)),
    'r18': Release(Swap(T15C, RELEASE_18)),
    'r16vp': Release(Swap(T15C, RELEASE_16_VP)),
    'r16': Release(Swap(T15C, RELEASE_16)),
    'r15': Release(Swap(T15C, RELEASE_14)),
    'r14': Release(Stock(COUNTED)),
    'r13': Release(Stock('planner_hybrid_158k'), counted=False),
    't9': Release(Stock('planner_pv2_tiles_va_t9'), counted=False),
}
LADDER_RELEASE = 'r14'


def seat_factory(seat: Seat):
    """The per-game policy factory of a ladder seat. The ladder builds float64: no arena dtype is bound there."""
    match seat:
        case Look(stem=stem):
            from scripts.lookahead import make_release24_planner   # checks its whole pinned set; plays on if a playout fails
            return lambda derived_seed: make_release24_planner(stem, random.Random(derived_seed), 'float64', live=True)
        case _:
            return lambda derived_seed: build(seat, derived_seed, 'float64')


def value_net(seat: Seat) -> dict | None:
    """What a game's record says about the seat's own value nets and layers; None for a stock policy."""
    if isinstance(seat, Stock):
        return None
    arm, npz_sha256, _, _ = (PINS_V3 | PINS)[seat.stem]
    out = {'stem': seat.stem, 'value_arm': arm, 'npz_sha256': npz_sha256}
    if encoder_v3(seat):
        out['encoder'] = 'v3'
    layers = seat.layers if isinstance(seat, Swap) else RELEASE_18
    out |= {key: 'value' for layer, key in (('answers', 'trade_answers'), ('offers', 'trade_offers'),
                                            ('placement', 'placement')) if layer in layers}
    if isinstance(seat, Closer | Look):
        from scripts import two_nets
        from scripts.r20_closer_dc import IDENTITY
        out['closer_dc'] = IDENTITY
        if seat.turn_net:
            out['turn_net'] = two_nets.record()
    if isinstance(seat, Look):
        from scripts.lookahead import record
        out['lookahead'] = record()
    return out


WARM_GAME_ID = 'startup-check'
WARM_GAME_SEED = 2690000  # a fixed setup position


def warm(bridge, game_seed: int = WARM_GAME_SEED) -> dict:
    """Load the bridge's policy and make one throwaway decision on a fixed setup position, then drop that instance.

    The first ``make_policy`` in a process pays the imports and weight loads (about 2.3 s for the hybrid in the
    2026-12-12 perf audit; later calls take 15-25 ms), so the daemon spends it here instead of inside the first ladder
    move. The warm instance has its own game id and is discarded; each game still gets a fresh ``policy_for``
    instance seeded from its game id, so no decision changes. Fails at start-up, not mid-game, if the policy cannot
    load or decide."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    started = time.perf_counter()
    policy = bridge.policy_for(WARM_GAME_ID)
    loaded = time.perf_counter()
    try:
        game = Game.new([f'warm-{i}' for i in range(4)], game_seed)
        seat = game.current
        action = policy.choose(Observation.for_policy(game, seat, policy), seat)
    finally:
        bridge.end_game(WARM_GAME_ID)
    done = time.perf_counter()
    return {'policy': bridge.policy_name, 'load_ms': round(1e3 * (loaded - started), 1),
            'decide_ms': round(1e3 * (done - loaded), 1), 'action_type': action.get('type')}


def read_api_key(path: Path) -> str:
    """The API key in ``path``, stripped. Refuses a file that group or others can read or write (mode must be 0600
    or stricter) and an empty file. Errors name the path and mode, never the content."""
    path = Path(path)
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ValueError(f'{path}: mode {mode:04o} is group- or world-accessible; chmod 600 it')
    key = path.read_text().strip()
    if not key:
        raise ValueError(f'{path}: empty API key file')
    return key


def _counting_fallbacks(bridge) -> int | None:
    """The bridge's cumulative counting-fallback counter (None for a snapshot bridge)."""
    return getattr(bridge, 'counting_fallbacks', None)


def _with_counting(stats: dict, bridge, before: int | None) -> dict:
    """``stats`` plus this game's ``counting_fallbacks`` (the counter's delta since ``before``, its value at game
    start) and the daemon's cumulative ``counting_fallbacks_total``; both None for a snapshot bridge."""
    total = _counting_fallbacks(bridge)
    game_delta = None if total is None else total - (before or 0)
    return dict(stats, counting_fallbacks=game_delta, counting_fallbacks_total=total)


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
        queue_poll: float = 10.0, poll: float = 1.0, offer_wait: float = 5.0, log=print,
        release: str | None = None) -> list[dict]:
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
                        'unclear_writes': SETTLE, 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
                if release is not None:
                    meta['release'] = release
                    swapped = value_net(RELEASES[release].seat)
                    if swapped is not None:
                        meta['value_net'] = swapped
                if getattr(bridge, 'events_for', None) is not None:
                    from tools.openhex.decide_counted import IDENTITY
                    meta['card_counting'] = IDENTITY
                (record_dir / 'meta.json').write_text(json.dumps(meta, indent=2))
                driver = SeatDriver(client, bridge, game_id, record_dir=record_dir, poll=poll,
                                    offer_wait=offer_wait, log=log)
                # The bridge's counter is cumulative over the daemon's life (end_game keeps it): record this game's
                # delta as ``counting_fallbacks`` and the running total as ``counting_fallbacks_total``.
                counted_before = _counting_fallbacks(bridge)
                try:
                    stats = _with_counting(driver.run(), bridge, counted_before)
                except BaseException:  # interrupted or failed mid-game: keep a receipt that says so
                    stats = _with_counting(dict(driver.stats, end_reason='interrupted', timeouts=None, removed=None,
                                                log_verified=False), bridge, counted_before)
                    summary = {**meta, 'game': None, 'stats': _summary(stats)}
                    (record_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
                    raise
                final = client.get_state(game_id).get('game', {})
                summary = {**meta, 'game': final, 'stats': _summary(stats)}
                (record_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
                log(json.dumps({'game_id': game_id, 'winner': final.get('winner'), 'end': stats['end_reason'],
                                'timeouts': stats['timeouts'], 'healthy': summary['stats']['healthy'],
                                'rejected': stats['rejected'],
                                'fallbacks': stats['fallbacks'], 'decisions': stats['decisions'],
                                'counting_fallbacks': stats['counting_fallbacks'],
                                'counting_fallbacks_total': stats['counting_fallbacks_total']}))
                played.append(summary)
                continue
            status = client.join_queue(mode)
            if status not in (200, 409):
                log(f'queue join returned HTTP {status}')
            client.sleep(queue_poll)
    finally:
        client.leave_queue(mode)
    return played


def resolve_seat(release: str | None, policy: str | None, count_cards: bool) -> tuple[str | None, Release]:
    """(release name or None, seat to play): ``policy`` (counted only with ``count_cards``) if given, else a release."""
    if policy is not None:
        return None, Release(Stock(parse_policy(policy)), counted=count_cards)
    release = release or LADDER_RELEASE
    return release, RELEASES[release]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    key = parser.add_mutually_exclusive_group()
    key.add_argument('--api-key-file', type=Path,
                     help='file holding the registered bot\'s API key, mode 0600 or stricter (required unless '
                          '--replay); read by the daemon, so the key stays out of argv and logs')
    key.add_argument('--api-key', help='the API key itself (back-compat only: it is visible in argv, in ps and in '
                                       'cython_run\'s command echo; use --api-key-file)')
    parser.add_argument('--mode', default='4p', choices=sorted(MODES))
    parser.add_argument('--games', type=int, help='stop after this many games (default: run until Ctrl-C)')
    seat = parser.add_mutually_exclusive_group()
    seat.add_argument('--release', choices=sorted(RELEASES),
                      help=f'ladder seat (default: {LADDER_RELEASE})')
    seat.add_argument('--policy', help='play this policy instead of a release seat (snapshot bridge unless '
                                       '--count-cards)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--base-url', default=API_BASE)
    parser.add_argument('--records', type=Path, default=RECORDS)
    parser.add_argument('--replay', type=Path, help='replay a recorded game directory offline and exit')
    parser.add_argument('--count-cards', action='store_true',
                        help='with --policy: count cards from the seat-filtered event stream (release seats '
                             'fix their own counting)')
    args = parser.parse_args(argv)
    release, chosen = resolve_seat(args.release, args.policy, args.count_cards)
    if args.replay and args.count_cards:
        parser.error('--count-cards cannot replay: recorded games do not keep the event stream')
    if args.count_cards and args.policy is None:
        parser.error('--count-cards applies to --policy; a release seat fixes its own counting')
    if args.replay:
        meta_path = args.replay / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get('card_counting'):  # fail closed: the baseline bridge would not reproduce a counted game
            parser.error('a card-counting recording cannot replay: recorded games do not keep the event stream')
        bridge = Bridge(meta.get('policy', chosen.policy), seed=int(meta.get('seed', args.seed)))
        print(json.dumps(replay(args.replay, bridge), indent=2))
        return 0
    if args.api_key_file is not None:
        try:
            api_key = read_api_key(args.api_key_file)
        except (OSError, ValueError) as exc:
            parser.error(f'--api-key-file: {exc}')
    else:
        api_key = args.api_key
    if not api_key:
        parser.error('--api-key-file is required (the daemon never registers a bot)')
    if args.mode != '4p':
        parser.error('the bridge plays 4-player games only (--mode 4p)')
    client = LadderClient(api_key, args.base_url)
    factory = seat_factory(chosen.seat)
    if chosen.counted:
        from tools.openhex.decide_counted import CountedBridge, ladder_events
        bridge = CountedBridge(chosen.policy, seed=args.seed, factory=factory, events_for=ladder_events(client),
                               strict=False)
    else:
        bridge = Bridge(chosen.policy, seed=args.seed, factory=factory)
    # Load the policy and make one throwaway decision now: fails at start-up, not mid-game, if the policy cannot load,
    # and moves the cold-start import + weight load out of the first ladder move. Decisions are unchanged.
    print(json.dumps({'release': release, 'card_counting': chosen.counted, 'warm': warm(bridge)}), file=sys.stderr)
    try:
        run(client, bridge, mode=args.mode, games=args.games, records=args.records, release=release)
    except KeyboardInterrupt:
        print('stopped', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
