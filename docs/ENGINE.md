# Engine, search and validation notes

Moved from the README (2026-11-08); content unchanged. Results for every comparison: [experiments/README.md](../experiments/README.md); served bots: [POLICIES.md](POLICIES.md).

> Statements below that Tactical is the default predate 2026-11-03; the served bot is listed in [POLICIES.md](POLICIES.md).


## Rules coverage

The engine implements snake-order setup, finite resource and piece supplies,
production, selected discards, robber movement and victim selection, roads,
settlements, cities, ports, maritime trading, and player trade offers with resource
bundles. Development cards include knights, Monopoly, Year of Plenty, Road Building,
and private victory points. Longest Road and Largest Army contribute to victory.
The browser exposes these actions for solo play and private rooms.

Player trades target one partner at a time; rejected offers can be revised and sent
again. Bots currently offer simple one-for-one exchanges at most once per turn.
The API stores games in process memory and has no multiplayer accounts or durable
reconnection. Board generation randomizes terrain, ports, and number tokens while
keeping 6s and 8s nonadjacent, as required for random setup in the
[base-game almanac](https://www.catan.com/sites/default/files/2021-07/catan-25th-rules_eng-200313.pdf).
Exact parity with Colonist's board distribution is not yet established.
Colonist ranked four-player base game is the competitive target. The local game
does not enforce its 60-second turn clock or connect to Colonist matches. Current
bots include handwritten baselines, opt-in Monte Carlo rollout policies, and a
small trained linear policy-ranking / win-value baseline. Tactical remains the
default: the newer search and learned candidates failed their DEV strength gates.
Competitive online human playing strength has not been established.
Expansions are outside this base-game project.

## Privacy

The server never sends opponents' resource cards. Seeds and complete state remain
available to local simulations but are absent from player-facing API views.
Development-card identities and hidden victory points are also withheld from other
players until the game ends (card identities remain private in the current view).

## Base-game implementation validation

The base-action milestone passed 54 Python tests and 12 Chrome browser tests.
A fresh simulation check (`--games 100 --seed 910000`) completed all 100 games
within the 2,000-turn ceiling. Completion and wins against random bots are not
evidence of competitive strength.

| Requirement | Evidence |
|---|---|
| Development purchase, timing, four playable card types, private VP | `test_development.py`, `test_rules_edges.py`, browser card and purchase scenarios |
| Ports, maritime trades, player bundles and responses | `test_ports.py`, `test_trades.py`, browser port/offer/acceptance scenarios |
| Selected discards, robber movement and victims | `test_robber.py`, browser discard/victim and live-game scenarios |
| Finite bank, shortage exception, piece limits | `test_supplies.py`, `test_rules_edges.py`, full-game conservation checks |
| Longest Road, Largest Army, on-turn victory | `test_scoring.py`, `test_rules_edges.py`, browser city-to-victory scenario |
| Private bot observations and deterministic simulation | `test_observation.py`, `test_integration.py`, `test_sim.py` |
| Experiment integrity | `test_experiments.py`: complete seed clusters, no truncated strength claims, source hashes |

The rules review used the linked official base-game almanac. Remaining platform
differences include targeted sequential trade offers rather than a broadcast
negotiation interface, local seat zero always starting (experiments rotate policies
through all seats), and no turn clock. Random number placement obeys the red-token
constraint but is not claimed to reproduce Colonist's exact map distribution.
The research placement candidate `strategic` failed its DEV bar and remains parked;
it was not promoted. The later tactical promotion is described below.
See `experiments/README.md` for the recorded comparisons.

## Monte Carlo search (removed)

The rollout bots (`mc`, `mc_mean`, `mc_tactical`) and the linear `learned` bot failed their DEV strength gates and
were deleted. Their results are in `experiments/README.md`; the last text describing them is in git at `0aa074f`.

## The tactical policy

The `tactical` policy searches short, deterministic build sequences from public
geometry and its own hand. It handles maritime trade → build, Year of Plenty →
build, and road/award sequences within three actions and 128 nodes. Unknown
opponent hands and bank inventories are not supplied to this planner. Only a
known-legal root action may acquire resources; later actions are builds. It
replans after every real action. Twenty winning-turn fixtures cover the first
two acquisition paths, alongside privacy and legality tests.

### Its held-out result

On 155 reserved, previously unopened boards, rotating all four seats, Tactical won
228/620 games (36.77%) against three heuristic opponents. The paired original
heuristic control won 155/620 (25%). The observed gain is +11.77 percentage points;
the preregistered approximate one-sided 95% seed-cluster lower bound is +8.47 points.
All 1,240 candidate/control games completed, and policy-decision p95 was 2.36 ms
(excluding observation construction and HTTP overhead). The held-out gate passed.
Tactical is now the last fallback, behind the planners in [POLICIES.md](POLICIES.md).

This is improvement over one heuristic on our engine, not evidence of competitive Colonist strength.

## Optional Cython engine

The Python rules and road-scoring sources also compile to native extensions:

```sh
uv sync --group native
uv run --group native python scripts/build_native.py build_ext --inplace
CATAN_ENGINE=cython uv run pytest -q
CATAN_ENGINE=cython uv run catan-server
```

`CATAN_ENGINE=python` is the default reference backend. Forced `cython` refuses
missing or stale builds; rebuild after changing engine or scoring sources.
`CATAN_ENGINE=auto` allows fallback to Python. Native binaries are local build
products, excluded from portable wheels. Experiment identities include the
selected backend and native binary hashes.
