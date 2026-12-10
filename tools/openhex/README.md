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
uv run --with numpy python scripts/openhex_daemon.py --api-key KEY --mode 4p --games 5
uv run --with numpy python scripts/openhex_daemon.py --replay runs/openhex/<game_id>
```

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

## Open items

* Opponent card tracking from public events (`/api/games/{id}/events`: production, trades, builds,
  monopoly) and the public bank would sharpen the uniform `handSize / 5` estimate.
* 3-player mode is not supported (the engine is 4-seat).
* Never run against the live ladder yet; watch the first games and replay their records.
