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

``--release`` picks the ladder seat (``LADDER_SEATS``); the default is the production seat ``LADDER_RELEASE``,
Release 14 (docs/AI_POLICIES.md#release-14): ``planner_hybrid_158k_d12`` (Release 13 + D1+D2 dev-card play)
behind the card-counting identity (``tools.openhex.decide_counted.CountedBridge``): the planner sees the native
per-viewer hand history rebuilt from the server's seat-filtered event stream instead of the pinned hand snapshot.
On the ladder the bridge is non-strict: a decision whose stream read or history fails falls back to the snapshot
and its reply says so (``card_counting.fallback``, the exception class only). ``--release r15`` plays Release 15
(docs/AI_POLICIES.md#release-15): the same non-strict counted Release 14 seat with only its actions-phase value net
replaced by the pinned local t15c export (``LADDER_VALUE_SWAP``, ``scripts.value_swap_seat``). ``--release r16``
plays Release 16 (docs/AI_POLICIES.md#release-16): the Release 15 seat with value-net trade answers
(``scripts.trade_answers_r15``, arm ``value``; ``LADDER_SWAP_BASE``). ``--release r16vp`` plays R16-VP
(docs/AI_POLICIES.md#r16-vp): the Release 16 seat with value-net placement (``scripts.value_placement``) in its
four setup decisions. ``--release r18`` plays Release 18 (docs/AI_POLICIES.md#release-18): the R16-VP seat with
value-net trade offers (``scripts.value_heuristics_r16``, arm ``to``) in its own offers. ``--release r19`` plays
Release 19 (docs/AI_POLICIES.md#release-19): the Release 18 seat with the encoder-v3 value net t16v3
(``scripts.value_swap_seat.PINS_V3``) in place of t15c at every value-net use. ``--release r20`` plays Release 20
(docs/AI_POLICIES.md#release-20): the Release 19 seat with the encoder-v3 value net c01vm (``PINS_V3``) in place of
t16v3. ``--release r21`` plays Release 21 (docs/AI_POLICIES.md#release-21): the Release 20 seat with the endgame
closer, leader denial, belief-filled opponent cards, no own offers at 8+ public points and value-net discards
(``scripts.r20_closer_dc``, arm C; ``LADDER_CLOSER_ARM``). ``--release r22`` plays Release 22
(docs/AI_POLICIES.md#release-22): the Release 21 seat with the value net c02v in place of c01vm. ``--release r23`` plays Release 23
(docs/AI_POLICIES.md#release-23): the Release 22 seat with a second value net for offers, replies and the robber after a 7
(``scripts.two_nets``). ``--release r24`` plays Release 24 (docs/AI_POLICIES.md#release-24): the Release 23 seat with
look-ahead on its close whole-turn plans (``scripts.lookahead``, ``LADDER_LOOK``). All ten are opt-in until their ladder bots are
registered. ``--release r13`` / ``t9`` are the rollback seats (snapshot bridge). ``--policy NAME`` instead plays any policy on the snapshot bridge, with
``--count-cards`` opting it into counting, as before.

``--replay runs/openhex/<game_id>`` re-runs the recorded decisions offline through the bridge (no
network, no API key) and reports which replies differ.
"""
from __future__ import annotations

import argparse
import json
import stat
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from tools.openhex.client import API_BASE, LadderClient, replay  # noqa: E402
from tools.openhex.decide import POLICY, Bridge  # noqa: E402
from tools.openhex.decide_counted import R14_POLICY  # noqa: E402
from tools.openhex.settle import IDENTITY as SETTLE, QuickSettleDriver as SeatDriver  # noqa: E402

RECORDS = ROOT / 'runs' / 'openhex'
MODES = {'1v1': 2, '3p': 3, '4p': 4}

# Ladder seat per release: (policy, card counting). LADDER_RELEASE is the default seat; the rest are opt-in or kept
# for rollback. A release in LADDER_VALUE_SWAP builds its policy per game as that policy with only its actions-phase
# value net replaced by the pinned local export (scripts/value_swap_seat.PINS; local, never committed).
LADDER_SEATS = {
    'r24': (R14_POLICY, True),                # Release 24: Release 23 + look-ahead (scripts/lookahead.py), non-strict counted
    'r23': (R14_POLICY, True),                # Release 23: Release 22 + the turn net (scripts/two_nets.py), non-strict counted
    'r22': (R14_POLICY, True),                # Release 22: Release 21 on the encoder-v3 value net c02v, non-strict counted
    'r21': (R14_POLICY, True),                # Release 21: Release 20 + closer/denial/belief/stop8/dc, non-strict counted
    'r20': (R14_POLICY, True),                # Release 20: Release 19 on the encoder-v3 value net c01vm, non-strict counted
    'r19': (R14_POLICY, True),                # Release 19: Release 18 on the encoder-v3 value net t16v3, non-strict counted
    'r18': (R14_POLICY, True),                # Release 18: R16-VP + value-net trade offers, non-strict counted
    'r16vp': (R14_POLICY, True),              # R16-VP: Release 16 + value-net placement, non-strict counted
    'r16': (R14_POLICY, True),                # Release 16: Release 15 + value-net trade answers, non-strict counted
    'r15': (R14_POLICY, True),                # Release 15: Release 14 with the t15c value net, non-strict counted bridge
    'r14': (R14_POLICY, True),                # Release 14: Release 13 + D1+D2, non-strict counted bridge
    'r13': ('planner_hybrid_158k', False),    # Release 13 (hybrid_serving.PRIMARY) on the snapshot bridge
    't9': (POLICY, False),                    # the seat of ladder bot catanai-t9 (from 2026-12-10)
}
LADDER_RELEASE = 'r14'
LADDER_VALUE_SWAP = {'r15': 'checkpoints/value-t15c', 'r16': 'checkpoints/value-t15c',
                     'r16vp': 'checkpoints/value-t15c', 'r18': 'checkpoints/value-t15c',
                     'r19': 'checkpoints/value-t16v3', 'r20': 'checkpoints/value-c01vm',
                     'r21': 'checkpoints/value-c01vm', 'r22': 'checkpoints/value-c02v',
                     'r23': 'checkpoints/value-c02v', 'r24': 'checkpoints/value-c02v'}
# The value_swap_seat base a value-swap release builds on, when not R14_BASE: Release 16 is the Release 15 planner with
# trade_answers_r15.TradeAnswerMixin (arm 'value') in front, the base of the screened seat make_r15_ta_value_seat.
# R16-VP is that Release 16 planner with value_placement.ValuePlacementMixin in front, the base of the screened seat
# make_r16_vplace_seat. Release 18 is the Release 16 planner with value_heuristics_r16.ValueHeuristicMixin (arm 'to')
# and then ValuePlacementMixin in front, the base of the screened seat make_r16_vp_to_seat (value_swap_seat.STACK_BASES).
# Release 19 is that Release 18 base on the encoder-v3 stem t16v3 (value_swap_seat.PINS_V3), the screened seat
# make_r16_vp_to_v3_seat: value_swap_seat._build binds the v3 net (tiles_value_v3.bind_planner) at every value-net use.
# Release 20 is the same base on the encoder-v3 stem c01vm (PINS_V3): only the value net differs from Release 19.
# Release 21 is Release 20's stem and base, plus LADDER_CLOSER_ARM below.
# Release 22 is Release 21 on the encoder-v3 stem c02v (PINS_V3): only the value net differs.
# Release 23 is Release 22's stem and base; its second net comes with its arm below (two_nets.PAIR pins both files).
LADDER_SWAP_BASE = {'r16': 'planner_hybrid_158k_d12_ta_value', 'r16vp': 'planner_hybrid_158k_d12_ta_value_vplace',
                    'r18': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace',
                    'r19': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace',
                    'r20': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace',
                    'r21': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace',
                    'r22': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace',
                    'r23': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace',
                    'r24': 'planner_hybrid_158k_d12_ta_value_vh_to_vplace'}
# The r20_closer_dc arm a release adds to its value-swap seat: r21 and r22 are arm C (closer + denial + belief + stop8 + dc), the
# screened seat make_r20_closer_dc_seat. Its planner is the fast build of that base (vpto_perf_v3.make_fast_planner).
# r23 is arm R23: arm C plus the turn net, the screened seat of #663.
LADDER_CLOSER_ARM = {'r21': 'C', 'r22': 'C', 'r23': 'R23', 'r24': 'R23'}
# Releases with look-ahead in front of that planner: r24 is Release 23 with it, the screened seat of #670.
LADDER_LOOK = ('r24',)


def seat_factory(release: str | None):
    """The per-game policy factory of a value-swap release (None for every other seat): derived seed ->
    ``value_swap_seat.make_planner(stem, random.Random(seed), base=base)``, the construction the screened arena seat
    used (``make_r15_seat`` for r15 on R14_BASE, ``make_r15_ta_value_seat`` for r16 on its trade-answer base,
    ``make_r16_vplace_seat`` for r16vp on its value-placement base, ``make_r16_vp_to_seat`` for r18 on its stacked
    base, ``make_r16_vp_to_v3_seat`` for r19 on the same base with the v3 stem t16v3, and for r20 with the v3 stem
    c01vm). No arena dtype is bound on the ladder, so it builds float64 like ``make_policy``. A release in
    ``LADDER_CLOSER_ARM`` (r21, r22, r23, r24) builds ``r20_closer_dc.make_closer_planner(stem, random.Random(seed), 'float64', arm)``
    instead: the screened seat ``make_r20_closer_dc_seat``'s planner at float64 (the arena binds float32). A release in
    ``LADDER_LOOK`` (r24) builds ``lookahead.make_release24_planner`` on top of its arm, which first checks its whole pinned set and, live,
    plays on without look-ahead for a decision whose playout fails."""
    stem = LADDER_VALUE_SWAP.get(release)
    if stem is None:
        return None
    import random
    from scripts.value_swap_seat import BASES, R14_BASE, make_planner
    if LADDER_SEATS[release][0] != R14_BASE:
        raise ValueError(f'{release}: the value-swap base moved; re-declare the seat')
    base = LADDER_SWAP_BASE.get(release, R14_BASE)
    if base not in BASES:
        raise ValueError(f'{release}: unknown value-swap base {base!r}')
    arm = LADDER_CLOSER_ARM.get(release)
    if arm is not None:
        from scripts.r20_closer_dc import SEAT_STEMS, make_closer_planner
        from scripts.value_swap_seat import FACTORY_BASES
        if stem not in SEAT_STEMS[arm] or base != FACTORY_BASES['make_r16_vp_to_v3_seat']:
            raise ValueError(f'{release}: closer arm {arm} was not screened on {stem}, {base}; re-declare the seat')
        if release in LADDER_LOOK:
            from scripts.lookahead import make_release24_planner
            return lambda derived_seed: make_release24_planner(stem, random.Random(derived_seed), 'float64', live=True)

        def closer_factory(derived_seed):
            return make_closer_planner(stem, random.Random(derived_seed), 'float64', arm)
        return closer_factory

    def factory(derived_seed):
        return make_planner(stem, random.Random(derived_seed), base=base)
    return factory


def value_net(release: str | None) -> dict | None:
    """The swapped value net a release records per game (stem, arm and pinned npz sha256, plus ``trade_answers`` for a
    trade-answer base, ``placement`` for a value-placement base, ``trade_offers`` for a value-net offer base and
    ``encoder: v3`` for an encoder-v3 stem, ``closer_dc``, the seat's own admission identity, for a closer arm, and
    ``turn_net`` for the second net of Release 23 and 24, and ``lookahead``, settings and hashes, for Release 24), or None."""
    stem = LADDER_VALUE_SWAP.get(release)
    if stem is None:
        return None
    from scripts.value_swap_seat import PINS, PINS_V3, R16_BASE, STACK_BASES, TA_BASES, VH_BASES, VPLACE_BASES
    arm, npz_sha256, _, _ = PINS_V3[stem] if stem in PINS_V3 else PINS[stem]
    out = {'stem': stem, 'value_arm': arm, 'npz_sha256': npz_sha256}
    if stem in PINS_V3:
        out['encoder'] = 'v3'
    base = LADDER_SWAP_BASE.get(release)
    if base in STACK_BASES:
        if VH_BASES[STACK_BASES[base]] != 'to':
            raise ValueError(f'{release}: the stacked base is not the trade-offer arm; re-declare the seat')
        out['trade_answers'] = TA_BASES[R16_BASE]
        out['trade_offers'] = 'value'
        out['placement'] = 'value'
    elif base in VPLACE_BASES:
        out['trade_answers'] = TA_BASES[VPLACE_BASES[base]]
        out['placement'] = 'value'
    elif base is not None:
        out['trade_answers'] = TA_BASES[base]
    if release in LADDER_CLOSER_ARM:
        from scripts.r20_closer_dc import ARMS, IDENTITY, TWO_NETS
        out['closer_dc'] = f'{IDENTITY}: {"+".join(ARMS[LADDER_CLOSER_ARM[release]])}'
        if LADDER_CLOSER_ARM[release] == TWO_NETS:
            from scripts.two_nets import ANSWERS, PAIR, TURN
            out['turn_net'] = {'stem': PAIR[TURN][0], 'npz_sha256': PAIR[TURN][1],
                               'answers': [decision for decision, net in ANSWERS.items() if net == TURN]}
    if release in LADDER_LOOK:
        from scripts import lookahead as la
        out['lookahead'] = {'playouts': la.SIMS, 'weight': la.WEIGHT, 'gap': la.GAP, 'top': la.TOP, 'horizon': la.HORIZON,
                            'playout_net_sha256': la.NET_SHA256, 'library_sources_sha256': la.SOURCES_SHA256}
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
                    swapped = value_net(release)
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


def resolve_seat(release: str | None, policy: str | None, count_cards: bool) -> tuple[str | None, str, bool]:
    """(release, policy, counting) of the seat to play: ``policy`` (counted only with ``count_cards``) if given,
    else the release seat (default ``LADDER_RELEASE``), whose counting is fixed."""
    if policy is not None:
        return None, policy, count_cards
    release = release or LADDER_RELEASE
    policy, counted = LADDER_SEATS[release]
    return release, policy, counted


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
    seat.add_argument('--release', choices=sorted(LADDER_SEATS),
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
    release, policy, count_cards = resolve_seat(args.release, args.policy, args.count_cards)
    if args.replay and args.count_cards:
        parser.error('--count-cards cannot replay: recorded games do not keep the event stream')
    if args.count_cards and args.policy is None:
        parser.error('--count-cards applies to --policy; a release seat fixes its own counting')
    if args.replay:
        meta_path = args.replay / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if meta.get('card_counting'):  # fail closed: the baseline bridge would not reproduce a counted game
            parser.error('a card-counting recording cannot replay: recorded games do not keep the event stream')
        bridge = Bridge(meta.get('policy', policy), seed=int(meta.get('seed', args.seed)))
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
    if count_cards:
        from tools.openhex.decide_counted import CountedBridge, ladder_events
        bridge = CountedBridge(policy, seed=args.seed, factory=seat_factory(release),
                               events_for=ladder_events(client), strict=False)
    else:
        bridge = Bridge(policy, seed=args.seed, factory=seat_factory(release))
    # Load the policy and make one throwaway decision now: fails at start-up, not mid-game, if the policy cannot load,
    # and moves the cold-start import + weight load out of the first ladder move. Decisions are unchanged.
    print(json.dumps({'release': release, 'card_counting': count_cards, 'warm': warm(bridge)}), file=sys.stderr)
    try:
        run(client, bridge, mode=args.mode, games=args.games, records=args.records, release=release)
    except KeyboardInterrupt:
        print('stopped', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
