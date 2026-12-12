# Catan AI

Unofficial research project; not affiliated with Catan GmbH or its publishers. Original visual assets only.

A reproducible research stack for four-player base-game Catan: one authoritative Python rules engine,
bots behind one interface, seeded simulation, paired seat-rotated experiments with JSON receipts, and a
React table for solo play and private rooms. Target: Colonist ranked four-player base game.

| Doc | What it holds |
|---|---|
| [docs/CONTRACT.md](docs/CONTRACT.md) | Current state and claim limits |
| [docs/PLAN.md](docs/PLAN.md) | Plan |
| [docs/POLICIES.md](docs/POLICIES.md) | Served bots and what each measured |
| [docs/AI_POLICIES.md](docs/AI_POLICIES.md) | Every policy family and external AI, with benchmarks |
| [docs/atlas/](docs/atlas/) | Policy-by-comparison table (`python docs/atlas/build.py`) |
| [docs/results/LADDER.md](docs/results/LADDER.md) | Receipt index |
| [experiments/README.md](experiments/README.md) | Every recorded comparison and research notes |
| [docs/ENGINE.md](docs/ENGINE.md) | Rules coverage, privacy, search methods, rules validation |
| [docs/PLAYING.md](docs/PLAYING.md) | Pilots, replays, private rooms, audits |

New solo games use `planner_hybrid_158k` with PyTorch and the verified local
exports. Run from the source checkout so the joint inference modules are importable.
The fallback order starts with `planner_hybrid_205`, then the previous T12s bot.
See [release 13](docs/AI_POLICIES.md#release-13) for the diagnostic evidence.
Copy the pinned local exports into the checkout before starting the server.

```bash
cp /path/to/u158.npz /path/to/field-172.npz checkpoints/
cp /path/to/value_tiles_va_t12s.npz checkpoints/ # sha256 must equal npz_sha256 in checkpoints/value_tiles_va_t12s.meta.json
cp /path/to/value_tiles_va_p1.npz checkpoints/   # sha256 must equal npz_sha256 in checkpoints/value_tiles_va_p1.meta.json
cp /path/to/value_tiles_va_t9.npz checkpoints/   # sha256 must equal npz_sha256 in checkpoints/value_tiles_va_t9.meta.json
cp /path/to/value_tiles_v1.npz checkpoints/      # sha256 must equal npz_sha256 in checkpoints/value_tiles_v1.meta.json
shasum -a 256 checkpoints/value_tiles_va_t12s.npz checkpoints/value_tiles_va_p1.npz checkpoints/value_tiles_va_t9.npz checkpoints/value_tiles_v1.npz
uv run --with torch==2.15.0 python -c "from catan_ai.api import bots_info; print(bots_info())"  # expect planner_hybrid_158k
uv run --with torch==2.15.0 python -m uvicorn catan_ai.api:app --host 127.0.0.1 --port 8000
```

The t12s npz is the release export of the T12 arm (`scripts/export_tiles_npz.py --pt t12s.pt --npz
checkpoints/value_tiles_va_t12s.npz --meta checkpoints/value_tiles_va_t12s.meta.json --source-run 'runs/value-t12-v1
(ultra)'`); its bytes equal the DEV export `value_tiles_dev_t12s.npz`, so a copy of that file under the release name
also verifies. If the t12s weights are missing or unverified, new games use `planner_pv2_tiles_va_p1_oh_et`; if the
trade-acceptance table is missing or differs from its pin, new games use `planner_pv2_tiles_va_p1`; if the P1
placement weights are missing or unverified, `planner_pv2_tiles_va_t9`; if the T9 weights are
too, `planner_pv2_tiles` (P1 needs T9 as well); if the tiles weights (or NumPy) are also missing,
`planner_offer_accept`; if the fitted checkpoint is unbound, Tactical. `GET /api/bots` names the policy
in use and the reason ([docs/PLAYING.md](docs/PLAYING.md)).

## Run

```bash
uv run --with torch==2.15.0 python -m uvicorn catan_ai.api:app --port 8000
cd web && npm install && npm run dev       # http://localhost:5173 (proxies /api)
```

A production build in `web/dist` is served by FastAPI.

Faster serving with the Cython engine (about 1.15-1.2x; decisions identical). The Cython binding pins the
compiled binaries, so it is made on each machine and never committed:

```bash
uv run --group native python scripts/build_native.py build_ext --inplace
CATAN_ENGINE=cython uv run --with numpy python scripts/bind_cython_checkpoint.py   # refuses unless traces match Python
CATAN_ENGINE=cython CATAN_PARAMETER_MODEL="$PWD/checkpoints/planner_parameter.cython.json" uv run --with torch==2.15.0 python -m uvicorn catan_ai.api:app --port 8000
```

Rebuild and rebind after any source change.

## Simulate and measure

```bash
uv run catan-sim --games 100 --seed 42
uv run catan-experiment --config experiments/base-actions-dev.json
uv run python scripts/parallel_search_eval.py --config experiments/<screen>.json --output runs/<name>.json --process-cap 4
```

Every run is seeded and writes an immutable receipt under `runs/` (local, git-ignored): config, seeds,
per-game outcomes, truncations, intervals, elapsed time and source hashes. A receipt is evidence about that
comparison, not a deployment decision.

External benchmarks: Catanatron (`scripts/external_ladder*`), JSettlers2 ([tools/jsettlers](tools/jsettlers)),
StacSettlers with optional chat trading ([tools/stac/README.md](tools/stac/README.md)).

## Test

```bash
uv run pytest -q                       # Python engine
uv run --group native python scripts/build_native.py build_ext --inplace
CATAN_ENGINE=cython uv run pytest -q   # forced Cython engine
cd web && npm run build && npm test && npm run test:e2e
```

The served checkpoint pins every source file. After changing `src/catan_ai`, rebind it (it refuses if the
8 compatibility games change):

```bash
uv run python scripts/bind_parameter_checkpoint.py --write
```

## Layout

```
src/catan_ai/   engine, bots, search, observation, API
scripts/        experiments, data, training, external bridges
experiments/    predeclared configs
tools/          JSettlers and STAC bridges
web/            React + TypeScript table
docs/           contract, plan, policies, atlas, results
```

Player-facing views never include opponents' hidden cards, the seed or the deck.
