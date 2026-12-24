# OpenHex bridge

Plays our served bot (`planner_pv2_tiles_va_t9`) in 4-player games on the OpenHex ladder
(<https://openhex.io>; spec and reference engine <https://github.com/bovard/open-hex>, Apache-2.0).
The OpenHex engine stays authoritative: the bridge only reads the player view the server sends,
asks our policy, and submits OpenHex actions.

| file | role |
|---|---|
| `board.py` | cube coordinates <-> engine board (12 lattice symmetries; 19 hexes, 54 vertices, 72 edges, 9 ports must map 1:1) |
| `state.py` | filtered player view -> engine `Game` + `Observation` for our seat; `pending_decision`; hidden-information boundary (`public_view`) |
| `decide.py` | `Bridge`: one policy per game, `policy.choose(obs, seat)`, engine action -> OpenHex action |
| `client.py` | `SeatDriver` (the loop the daemon and local runner share), `LadderClient` (HTTPS), `LocalTable` (reference engine served through the server's own view code), `replay` |
| `settle.py` | `QuickSettleDriver`, the ladder daemon's `SeatDriver`: a trade answer that got HTTP 500 is settled by reading the game after about 1 s and 3 s |

## Setup

```
uv run python scripts/openhex_build.py          # clones bovard/open-hex at the pinned commit into runs/external/openhex
```

The reference engine is imported from `runs/external/openhex/firebase/functions` (never vendored).
Pinned commit: `77febb9ff7c16335ec4e2d79009129a834ca400d`. The served policy needs NumPy and the
local T9 weights in `checkpoints/` (gitignored).

## Local games (no network)

```
uv run --with numpy python scripts/openhex_local.py --games 30 --opponents random --seed 1
uv run --with numpy python scripts/openhex_local.py --games 10 --opponents self --seed 1
```

The ladder's 4p config (10 VP, discard limit 7, normal robber, random dice; `create_game` in
`services/game_manager.py`). `random` opponents are native OpenHex random players on the reference
engine; our seat rotates through the four turn-order positions. The receipt reports rejected
actions (must be 0), fallbacks, decisions, think time and per-game outcomes. `--record DIR` keeps
every seat's snapshots for `--replay`.

## Ladder daemon

The bot must be registered for mode `4p` beforehand, by hand (`POST /api/bots`, see the OpenHex
README); the daemon never registers, and it uses the default `coordinates` format.

```
uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \
  uv run --group native --with numpy --with torch==2.15.0 python scripts/openhex_daemon.py \
  --api-key-file runs/openhex-r14/API_KEY --records runs/openhex-r14 --mode 4p --games 5
uv run --with numpy python scripts/openhex_daemon.py --replay runs/openhex/<game_id>
```

Pass the key as a file, never as `--api-key KEY`: `cython_run.py` echoes the whole child command to stderr, and
argv is visible in `ps`. The daemon reads `--api-key-file` itself, refuses a file that group or others can access
(`chmod 600`), and never writes the key to logs, `meta.json`, `summary.json` or the decision records.
`--api-key` remains only for back-compat.

The default seat is the production release, Release 14 (`--release r14`: `planner_hybrid_158k_d12` behind the
non-strict card-counting bridge; needs the local `checkpoints/u158.npz` and the T12s/P1 exports, and
float64 Tiles, i.e. no `CATAN_ARENA_TILES_DTYPE`). `--release r13` (Release 13, snapshot bridge) and
`--release t9` (the first ladder seat) are the rollback seats. Each game's `meta.json` names the release, and
each counted reply in `decisions.jsonl` carries `card_counting` (`events` used, or `fallback` with the exception
class). Counted recordings cannot be replayed (the event stream is not kept).

`--release r15` plays Release 15 (owner-promoted 2026-12-14): the Release 14 seat with only its actions-phase value
net replaced by t15c. It is opt-in until its ladder bot is registered, which waits for the owner's go-ahead. It
also needs the local `checkpoints/value-t15c.npz` (sha256 `e4781540…`, pinned in `scripts/value_swap_seat.PINS`;
never committed) and runs float64 like Release 14. Its `meta.json` adds `value_net` (stem, arm, npz sha256).

`--release r16` plays Release 16 (owner-promoted 2026-12-15): the Release 15 seat with value-net trade answers
(`scripts/trade_answers_r15.py`, arm `value`). It is opt-in (no OpenHex upload), needs the same local weights as
Release 15 and runs float64. Its `meta.json` `value_net` adds `trade_answers: value`.

`--release r16vp` plays R16-VP, R16 + value-net placement (owner-promoted 2026-12-16; final release number is
Jerry's call): the Release 16 seat with value-net placement
(`scripts/value_placement.py`) in its four setup decisions. It is opt-in (no OpenHex upload), needs the same local
weights as Release 16 and runs float64. Setup settlement decisions take up to about 2 s (inside the 60 s action
deadline). Its `meta.json` `value_net` adds `placement: value`.

`--release r18` plays Release 18, R16-VP + value-net trade offers (owner-approved 2026-12-16): the R16-VP seat with
value-net trade offers (`scripts/value_heuristics_r16.py`, arm `to`) in its own offers. It is opt-in (no OpenHex
upload), needs the same local weights as Release 16 and runs float64. Its `meta.json` `value_net` adds
`trade_offers: value` and `placement: value`.

`--release r19` plays Release 19, Release 18 on the encoder-v3 value net t16v3 (owner-approved 2026-12-16): the Release
18 seat with t16v3 in place of t15c at every value-net use. It is opt-in (no OpenHex upload), needs Release 18's local
weights plus `checkpoints/value-t16v3.npz` (sha256 `eaee89eb…`, pinned in `scripts/value_swap_seat.PINS_V3`; never
committed) and runs float64. `cython_run.py` builds and verifies the encoder-v3 kernel (`scripts/_tiles_accel_v3.c`)
with the engine and refuses to start without it. Its `meta.json` `value_net` names stem `checkpoints/value-t16v3`, arm
`t16v3` and `encoder: v3`, plus `trade_answers`, `trade_offers` and `placement: value`.

`--release r20` plays Release 20, Release 19 on the encoder-v3 value net c01vm (owner-approved 2026-12-19): the Release
19 seat with c01vm in place of t16v3 at every value-net use, nothing else changed. It is opt-in (no OpenHex upload,
no ladder bot), needs Release 18's local weights plus `checkpoints/value-c01vm.npz` (sha256 `4d53cac2…`, pinned in
`scripts/value_swap_seat.PINS_V3`; never committed) and runs float64 with the same `cython_run.py` v3 kernel check as
Release 19. Its `meta.json` `value_net` names stem `checkpoints/value-c01vm`, arm `c01vm` and `encoder: v3`, plus
`trade_answers`, `trade_offers` and `placement: value`.

`--release r21` plays Release 21, Release 20 plus arm C of the combo screen (`scripts/r20_closer_dc.py`: endgame closer,
leader denial, belief-filled opponent cards, no own offers at 8+ public points, value-net discards; owner-approved
2026-12-21). It is opt-in (no OpenHex upload, no ladder bot), needs exactly Release 20's local weights and runs float64
under `cython_run.py`. Its `meta.json` `value_net` is Release 20's plus `closer_dc`, the arm's identity and rules. Roll
back with `--release r20`.

`--release r22` plays Release 22, Release 21 on the encoder-v3 value net c02v (owner-approved 2026-12-22), nothing else
changed. It is opt-in (no OpenHex upload, no ladder bot), needs `checkpoints/value-c02v.npz` (sha256 `22a49b7c…`, pinned
in `scripts/value_swap_seat.PINS_V3`; never committed) in place of `value-c01vm.npz` and otherwise Release 21's local
weights, and runs float64 under `cython_run.py`. Roll back with `--release r21`.

`--release r23` plays Release 23, Release 22 plus a second value net for our trade offers, answers to offers and the robber
after a 7 (`scripts/two_nets.py`; owner-approved 2026-12-23 ET), nothing else changed. It is opt-in (no OpenHex upload, no
ladder bot), needs `checkpoints/value-c02m.npz` (sha256 `1591cc83…`; never committed) beside Release 22's local weights, and
runs float64 under `cython_run.py`. Both nets are checked together: if either differs from its pin, the seat is refused. Its
`meta.json` `value_net` is Release 22's plus `turn_net`. Roll back with `--release r22`.

`--release r24` plays Release 24, Release 23 with look-ahead on its close whole-turn plans (`scripts/lookahead.py`; owner-approved
2026-12-23), nothing else changed. It is opt-in (no OpenHex upload, no ladder bot). It needs `checkpoints/fastroll-1m.bin`
(sha256 `709e92ca…`; never committed) beside Release 23's local weights, and the playout library built on this machine with
`python scripts/lookahead.py build`. It runs float64 under `cython_run.py`. All parts are checked together: if one is missing or
differs from its pin, the seat is refused. If a playout cannot go on, the daemon plays
Release 23's plan and logs one line that starts with `LOOK-AHEAD FAILED`. Its `meta.json` `value_net` is Release 23's plus `lookahead`. Roll back with `--release r23`.

Ladder bots (4p): `catanai-t9` (registered 2026-12-10, T9 then paused for Release 14) and `catanai-r14`
(Release 14, owner-approved 2026-12-14). Releases 15, 16, R16-VP, 18, 19, 20, 21, 22, 23 and 24 have no ladder bot yet. One daemon per bot, each with its own API key file (0600, passed as
`--api-key-file`, never in git, argv or logs) and its own `--records` directory. A bot plays only while its daemon is in the queue or in a
game; pausing a bot is stopping its daemon (which leaves the queue). Never register or rename a bot without
the owner's explicit approval for that bot.

Each game records `meta.json`, `board.json`, `decisions.jsonl` (state, decision, trade history,
reply, think time), `submits.jsonl` (every action and the server's answer), `offers.jsonl` and
`summary.json` under `runs/openhex/<game_id>/`. `--replay` re-runs the decisions offline.

## Hidden information

Opponents' `hand`/`devCards` are dropped unread by `state.public_view`; only `handSize`,
`devCardCount`, played cards, knights and road length are read. A view without `handSize` is
refused. Opponent hands in the engine `Game` are placeholders whose totals are the public hand
sizes and which together hold exactly the cards the public `bank` says are outside the bank and our
hand. The policy's card estimates come from a synthetic history that folds to `handSize / 5` per
resource (every opponent card unknown, as in the JSettlers bridge).

## Rule differences handled by the bridge (no engine change)

* Player trades: OpenHex offers go to every seat, several may accept, others may counter; ours name
  one recipient. `offer_trade` -> `proposeTrade`; the driver polls up to 5 s and confirms with our
  recipient if it accepted, else with any accepter, else cancels. Offers to us (and counter-offers on
  our turn) are answered once each (`confirmTrade` takes a counter-offer).
* Knight: OpenHex `playKnight` carries the robber hex; the bridge applies the knight locally and asks
  the policy for the robber move at once (also when the knight wins on Largest Army: our engine
  ends the game before the robber move, OpenHex still needs the hex).
* Discards: one `discardResources` for the count in `pendingAction.players`, chosen card by card.
* Year of Plenty must take exactly two cards (ours offers one when the bank holds one): filtered.
* Friendly robber (1v1 ladder mode only): closed hexes are filtered; untested live (4p is normal).
* Bank trades: OpenHex allows multi-card trades; we only make the engine's one-card trades.
* Victory is checked only for the current player; longest-road ties without a holder leave it
  unheld. Awards are read from the state, so this only affects the policy's own lookahead.
* Seats that leave the game (three timeouts) are skipped by OpenHex; our engine's lookahead still
  rotates through four seats. The driver stops when our own seat has left.
* The ladder's 60 s move deadline is not restarted by trade actions, so the offer poll uses part
  of the next move's time.
* A write with an unknown outcome waits out the server's 60 s request bound (65 s) before the driver goes on. The daemon
  shortens this in one case only: `acceptTrade` or `rejectTrade` answered with HTTP 500. If the offer still stands without
  our answer after two reads, it repeats the same answer, which the server refuses if the first one landed after all. Such
  games stay `healthy: false`, because the action log cannot attribute the write. `meta.json` names the rule in
  `unclear_writes`.

## Open items

* Opponent card tracking from public events (`/api/games/{id}/events`: production, trades, builds,
  monopoly) and the public bank would sharpen the uniform `handSize / 5` estimate.
* 3-player mode is not supported (the engine is 4-seat).
* Never run against the live ladder yet; watch the first games and replay their records.
