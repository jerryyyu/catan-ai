# Offline catanrl 4p greedy

Issue [#134](https://github.com/jerryyyu/catan-ai/issues/134) reproduces the public
[catanrl-4p-greedy-v2 release](https://github.com/mcrco/catanrl-v2/releases/tag/openhex-4p-v2).
The seat runs `POLICY:ckpt=ppo-4p/main@e3650#813b2c61338f` with the upstream
trade judge and default trade budgets. The upstream repository has no explicit
license file at the pinned revision. The integration fetches dependencies for
local use and stores upstream code and weights outside the tracked tree.

From the Catan AI root, install the ordinary arena dependencies and local T9
release export per the [README](../../README.md). Then fetch the two upstream
repositories and the exact release bundle.

```sh
uv run python scripts/openhex_build.py
git clone https://github.com/mcrco/catanrl-v2.git runs/external/catanrl
cd runs/external/catanrl
git checkout --detach 03037f56d5337ff14112c8ba5eab026f8ce20433
git submodule update --init --recursive
uv sync --frozen --python 3.11
gh release download openhex-4p-v2 --repo mcrco/catanrl-v2 \
  --pattern ppo-4p--main--e003650-813b2c61338f.tar.gz
shasum -a 256 ppo-4p--main--e003650-813b2c61338f.tar.gz
# Expected a89cbd11f9dadedd43ef9d0dfa3a3c7c3f840bf7414f9407e4fd9b8546fc693d
tar -xzf ppo-4p--main--e003650-813b2c61338f.tar.gz
cd ../../..
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --group native --with numpy python scripts/cython_run.py -- \
  uv run --group native --with numpy python scripts/openhex_arena.py \
  --config experiments/openhex-catanrl-calibration-v1.json \
  --out runs/openhex-catanrl-calibration-v1 --workers 8 --quiet
uv run python scripts/openhex_catanrl_report.py \
  runs/openhex-catanrl-calibration-v1/t9-vs-three-catanrl.json \
  --out runs/openhex-catanrl-calibration-v1/analysis.json
```

The arena rotates T9 through all four seats for every seed. The OpenHex
reference engine validates every move. The plugin forwards the same filtered
view and events a hosted player receives and uses the upstream event replay.
Each arena worker reuses one upstream Python subprocess, one loaded network
and one trade judge across seats and games. CPU inference runs single-threaded
per worker. The adapter uses a deterministic virtual poll clock for the local
trade protocol, so it measures gameplay and compute without hosted network
waits. The report separates upstream compute time from full poll time.

T9 won 1 of 40 archived 4-player ladder games in the reference inventory.
catanrl won 12, with exactly one catanrl seat in each game. The offline field
has three catanrl seats. The difference in field composition makes the
experiment descriptive. Using it as a ladder strength gate requires a
separate validation against a matching field. DEV admission still requires
a declared artifact-backed comparator.

A profile of one local game attributed 1.24 of 1.56 seconds inside the upstream
planner to the trade critic. The wrapper keeps the released inference and
trading semantics. The shared graph trunk and value head therefore remain
the main targets for any subsequent upstream inference optimization.

## First diagnostic

Producer `6e8a7561e71449a476b7f72e4db4ed82b603705d` on the Mac mini, eight
workers, seeds 9790000–9790063 and all four rotations. The raw receipt
`runs/openhex-catanrl-calibration-v1/t9-vs-three-catanrl.json` has SHA-256
`d0ff6abf17c836202dac2a7ce80e3f65fb3996eb6f3d4930d63130a361b108c6`.
The reporter independently checked its row inventory and summary.

| Metric | Result |
| --- | --- |
| Game inventory | 256 total, 249 completed, seven crashes, zero action rejections |
| Runtime | 278.51 seconds, 55.15 games per minute |
| External poll latency | p95 102.68 ms across 81,643 polls, of which upstream p95 was 102.14 ms |
| T9 wins | 18 of 256, 7.03% (seed bootstrap 95% interval 4.30–9.77%) |
| T9 settlements built after setup | 1.28 per game (1.14–1.42) |
| T9 domestic trades | 5.68 per game (5.33–6.03) |

**Readiness HOLD.** The latency and wall-clock targets passed. The
predeclared zero-unhealthy-games bar failed. Behavior averages above include
the incomplete portions of failed games for transparency. They cannot be
interpreted as a strength estimate. **Ladder calibration was not demonstrated.**
The descriptive figures missed the ladder reference points of 2.5% T9 win
share, 0.75 new settlements and 0.9 trades per game. In the 40 online
reference games, 38 had daddy-o-lite alongside one catanrl. The offline
field used three catanrl seats. A future calibration needs an aligned field
and predeclared bars before gameplay. The original receipt remains sealed.

Four of the crashes were stalled seats. Replaying the same seed and rotation
identified the cause in each: the upstream replay already reports a winner
while OpenHex still has an active game. The other three reported an
inconsistent hand tracker. A traced example fails when applying post-knight
VP to the tracker before choosing a robber destination. The adapter now
surfaces replay termination explicitly, applies the upstream sustained
mismatch check, and invokes the hosted daemon's own fallback for a planning
exception. A replacement that invents legal moves or observes opponent cards
would change the opponent and invalidate the baseline.

The updated producer `517dfdba27f408bbc7a862f76810dbd01fbc0d80` reran the
seven failing cases. The three tracker exceptions finished using the
released fallback path, with four fallback actions in total. All four
premature replay terminations reproduced and remain blockers. None had a
player with ten authoritative VP at the point of failure. Targeted receipt
`runs/openhex-catanrl-calibration-v1/replay-regression.json` SHA-256
`f04beb2ef9f300670c796f2c9d714e7f07e34091c4cf39326bc7e137b2878079`.

The four- and eight-worker runs of shard `0/16` both completed all 16 games
with zero rejected moves and identical action trace hashes and winners.
Eight workers reduced wall time by 22% (23.46 to 18.23 seconds), while
p95 poll latency rose from 64.83 to 88.62 ms. These prove same-head parity
across worker counts on the shard. Four-worker receipt SHA-256
`e99d2d3c595ad28568632cb951217c62f749c373a5a9602df6076f88fb317605`.
Eight-worker receipt SHA-256
`01a462d5100d27c5bac626eca0218b99b1c95c7d9ee401dbdf36e3d7cdc56bbe`.

The first four-worker run overlapped the regression replay job. A sequential
repeat gives the cleaner scaling comparison. The same 16 action traces and
winners matched again. Four workers took 19.08 seconds at 46.81 ms p95.
Eight took 18.37 seconds at 91.81 ms p95. Eight workers shaved 4% off
wall time on this shard while nearly doubling p95. The four- and eight-worker
sequential receipts have SHA-256
`6977f4b52f75cbee6fa8b0a4c68a8ec2be3beeb536061c59fe8fa8fe9245cd49` and
`a2f8df6d2545b0c6e4e144b920e95fc9336cf92af9a8f0b768d56da1f31954fe`.

In the four premature-terminal replays, the acting seat had two more public
VP in catanrl's replay than in OpenHex, while a different seat had two fewer.
The award remains on another player in OpenHex. The longest-road rules have
different tie handling after road cuts: OpenHex preserves a tied incumbent
and otherwise withholds the award, while cppanatron's cut code selects the
first maximum in its road order. At the first differing award in each of the
four failures, counting the terminal edge into an opponent's settlement
matched OpenHex's recorded road length. The local compatibility build fixes
that traversal rule.

## Compatibility health and performance

The corrected engine completed all 256 diagnostic games with zero
crashes, rejections or truncations. The value-only variant completed the same
block with identical action traces and winners in all 256 games. Both used
eight workers and the same Cython producer revision
`e116eded9d17c32bdfa46ae43adc6b1a0cf2142e`.

| Variant | Wall time | Games per minute | External poll p95 |
| --- | ---: | ---: | ---: |
| Full critic | 292.32 s | 52.54 | 105.09 ms |
| Value-only critic | 245.18 s | 62.65 | 86.82 ms |

Each arm recorded four released-policy fallback actions across three games.
These are counted separately in per-seat `native_fallbacks`. Any future
fallback-rate gate needs a threshold declared before its run.

The value-only arm improved observed throughput by 19.2%.
It missed the predeclared 20% target. The paired T9 and production benchmark
uses the corrected engine with the full critic and fresh seeds.

SHA-256 of the full-critic receipt `8febc0a1d37c7e33fd96b1be4c47e26a8cb9895e7e3290e72d98df3bca32d8bb`.
SHA-256 of the value-only receipt `be837311ebfa2adb0024febeaf331638db4782f4eabec27466d10288815e089f`.

## Compatibility variant

`openhex-v1` is a modified offline opponent. It uses the same catanrl checkpoint and trade policy with a separately
built cppanatron engine. It counts the last road segment into an opponent's
settlement and stops traversal at that settlement. The official OpenHex
engine remains authoritative. Compatibility receipts bind the patched board
source and loaded native binary hashes. The runtime also runs the endpoint
fixture at admission. It calls the released trade critic from the local upstream install.

Build the compatibility environment from the Catan AI root after installing
the stock release above. Set `LOCAL_CATANRL_V1_EDITS` to the local build
artifact from the compatibility diagnostic. Its SHA-256 is
`817fd35665a9e133ca58010769aa305a0ffe5e5bc8635103a355ecccf992449d`.
The helper verifies that hash before editing the isolated cppanatron
checkout. Keep the artifact, source and compiled build out of Git.

```sh
project_dir="$PWD"
stock_dir="$project_dir/runs/external/catanrl"
compat_dir="$project_dir/runs/external/catanrl-openhex-v1"
mkdir -p "$compat_dir"
git -C "$stock_dir/engine/cppanatron" worktree add --detach \
  "$compat_dir/cppanatron" ec0792b470b0d42f46dac140bf46cc4b93a44445
uv run python scripts/catanrl_openhex_board.py "$compat_dir/cppanatron" \
  --local-edits "$LOCAL_CATANRL_V1_EDITS"
(cd "$stock_dir" && UV_PROJECT_ENVIRONMENT="$compat_dir/.venv" uv sync --frozen --python 3.11)
uv pip install --python "$compat_dir/.venv/bin/python" \
  --reinstall --no-deps "$compat_dir/cppanatron"
```

The historical compatibility and paired declarations are archived here.
Their original configuration bytes, reports and receipts stay associated with
their original producer and seeds. Test or screen a future build under a
fresh declaration and seed block.

## Native reinforcement learning environment

For local RL work, `tools/openhex/catanrl_native_rl.py` exposes seeded
`reset(seed=...)` and `step(action)` through `GreedyOpponentEnv`. One learner
takes a fixed seat, chooses from the private observation's legal-action mask,
and receives terminal win reward or a truncation flag. The other three seats
are driven by the frozen greedy checkpoint. The native training environment
uses cppanatron's base four-player rules. OpenHex trading and strength
evaluation run through the separate authoritative arena integration above.

To run the deterministic two-episode smoke, launch from the already
installed stock catanrl checkout:

```sh
project_dir="$PWD"
mkdir -p "$project_dir/runs/catanrl-native-rl-smoke"
cd runs/external/catanrl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  .venv/bin/python -P -s "$project_dir/tools/openhex/catanrl_native_rl.py" \
    --out "$project_dir/runs/catanrl-native-rl-smoke/smoke.json"
```

On the pinned stock Python 3.11 CPU environment, two resets with seed 134
finished in 126 learner decisions each with identical trace SHA-256
`91e1da750f2fd5f9e5cd20d09fe942273293481df292190ab0920416e81aaeb4`.
The smoke also verified illegal-action refusal after editing a returned
observation and distinct turn-limit truncation for each of the four seats.

## Self-play training data

The 500,000-game v1 declaration and qualification receipts describe the
original producer at `2e3e4edc3d041973bccd98e3ed9ff40fcf07bd8e`. Use that
revision to resume its run. A clean-checkout run with an optimized critic
records a new comparator identity and needs a fresh declaration and
qualification. The corpus reader can verify either lineage.

`scripts/openhex_catanrl_selfplay.py` runs four complete greedy policies in
the authoritative OpenHex arena. Each shard stores compressed, seeded replays
with unique seat identities, the winner, successful actions, chance outcomes,
and negotiation events. The receipt inventories every attempt, including
errors and truncations. The existing OpenHex value converter folds the events
against the reference engine and derives features from each seat's filtered
view. The action log is retained for a later policy-label conversion.

The production declaration reserves 510,000 attempts for a corpus of exactly
500,000 completed games, including 20,000 held out by game. The declaration
stays unarmed until the self-play health and capacity qualification passes.
The four-game fixture uses a separate seed block.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --group native --with numpy python scripts/cython_run.py -- \
  uv run --group native --with numpy python scripts/openhex_catanrl_selfplay.py \
  --config experiments/openhex-catanrl-selfplay-pilot-v1.json \
  --out runs/openhex-catanrl-selfplay-pilot-v1 --shard 0
```

The sealed pilot exported four completed games with 67 domestic trades and
1,072 audited value rows. Each action log agrees with its declared trajectory
hash. The compressed shard SHA-256 is
`2942e03932abb45786a2f521a766aca19ada4d0a31bf05b4cb51c7efbf55562a`.
The single-worker fixture overlapped the arena benchmark and does not
establish capacity for the 500,000-game run.

`scripts/openhex_catanrl_corpus.py` verifies each compressed shard against
its producer receipt, checks that every exported replay matches the accepted
action trace, and walks the declared attempt sequence in order. It writes a
game index and publishes `DONE.json` only when both split sizes and the
declared quality thresholds pass. Later converters can read the selected
records by shard and line number, with the per-game SHA-256 in the index.

On the four-game fixture, the compressed raw replay shard was 18,057 bytes.
The 1,072 value rows took 2,839,728 bytes for features and labels in memory
and 96,469 bytes in a compressed NumPy archive. A linear extrapolation
suggests about 2.1 GiB of replay shards and 11.2 GiB of compressed features
and labels for 500,000 games, before receipts, indices and metadata. These
are storage estimates from four games. Capacity planning should use a
larger isolated self-play sample and stream compressed feature shards.

The qualification declaration uses a separate 256-game block, with at least
254 completed games, zero action rejections and replay audits on the first
16 attempts that are eligible within that prefix. Capture throughput, poll
latency, fallback counts and bytes per game on an idle host. Keep this sample
outside training and held-out splits. The same shard launcher runs it with
`experiments/openhex-catanrl-selfplay-qualification-v1.json`; the corpus
verifier seals its health verdict with that same declaration.

After the corpus is sealed, convert it to the standard value trainer's
compressed NPZ shards. The converter reads one bounded batch of games at a
time, verifies each selected raw replay against its index entry, folds every
game against the same OpenHex engine, and seals a trainer-compatible
`DONE.json`. Chance outcomes and raw opponent cards stay in the replay
archive. Features come from each seat's filtered view.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --group native --with numpy python scripts/cython_run.py -- \
  uv run --group native --with numpy python scripts/openhex_catanrl_value_rows.py \
  --corpus runs/catanrl-selfplay-corpus --shards runs/catanrl-selfplay-replays \
  --out runs/catanrl-selfplay-value --workers 4 --shard-games 64
```

The end-to-end fixture used copies of the four verified raw replays with
a fixture-only three-game training split and one-game holdout. The standard
trainer loader verified 808 training rows and 264 holdout rows, all 1,324
features per row, the winner labels, and disjoint game IDs.

## All-core performance work

The clean loader's opt-in value-only and tight-batch variants require the
separately supplied local v1 critic at
`runs/catanrl-local-critics/critic-v1.py`, SHA-256
`353ef9e0e3c54544781ab83893252e1e92a3d14bc76e5a264e5614351565ae96`.
The producer records the artifact digest and the worker checks it again
before loading the factory. The full-critic variants use the upstream
release directly.

New self-play declarations accept `"workers": "all"`, and new arena launches
can pass `--workers all`. The worker count resolves on the executing host and
is recorded in the receipt. The mini reports 10 available CPUs. Ultra reports
30. Per-worker BLAS is single-threaded by default, and the catanrl subprocess
pins Torch to one thread. Keep an explicit worker count when reproducing a
sealed experiment.

The next benchmark compares the full critic with `openhex-v1-tight-batch` on
the same 256 self-play seeds, sequentially on one idle host with all cores.
The candidate combines the value-only critic and exact-size, unpadded
batches. All four pilot self-play action traces matched the full critic.
Across 32 real trade-critic batches, the unpadded value-only forward reduced
the sum of batch medians from 1.108 to 0.745 seconds (1.49×), with a maximum
per-seat value change of 1.49e-8. This measures the critic only. A topology
cache prototype was slower across two whole games, so it was dropped.

Compare the sealed arms with `scripts/openhex_catanrl_selfplay_perf.py`. It
reports completed games per minute, game and outcome parity, and whether
the change improves wall-clock throughput. The 10× target is measured
against full-critic self-play on the same host, separately from the benefit
of distributing work across more cores. Beyond CPU batching, profile the
remaining per-game cost before testing shared accelerator inference across
games.

### Ultra qualification

Both 30-worker arms completed all 256 games with no crashes, truncations,
or rejected moves, and action traces matched for all games. The full
critic ran at 191.75 games/min with 86.07 ms poll p95. The tight-batch
critic ran at 316.94 games/min with 49.40 ms p95, a 1.65× end-to-end gain
on the same hardware. The [verified performance follow-up](https://github.com/jerryyyu/catan-ai/issues/138#issuecomment-7623803186)
records the experiment. The final performance receipt SHA-256 is
`62712576ccb4bab36db2fe2d33c8c14c3e6e55671a0f506f6b44828c3fc7b6c3`.

The 500,000-game declaration selects the verified tight-batch arm and all
30 cores. The sequential runner checks the matching native build and
qualification before generating, seals every shard, verifies completed
shards before resuming, and stops once it can seal the declared corpus.
Larger 2,048-game shards amortize process startup. The audit fraction
stays at 16 per 2,048 attempts.

### Faster value export from sealed replays

On the fixed 256-game fixture from the first production shard, the typed
state copier reduced ten-worker Cython export time from 11.06 s to 3.00 s
(3.68× throughput). All 16 NPZ files and all 16 sidecars matched byte for
byte. The [parity receipt](OPENHEX_CATANRL_VALUE_EXPORT_PARITY.json) records
both producer receipts, the selected seeds, and each output digest. The
comparison measures feature extraction from existing replays.

### Milestone value fine-tune

The binder accepts the sealed first-100k snapshot and the measured power
receipt in `experiments/value-catanrl-100k-power.json`. Put the sealed
feature export at `runs/openhex-catanrl-100k-value-v1` in the training
checkout alongside the other roots listed in `experiments/value-catanrl-100k.json`.
The arm fits on 752,000 CatanRL rows and a fixed equal-sized T13 sample.
Epoch selection uses the last 1,000 CatanRL training games. All 5,000
milestone validation games stay out of fit and epoch selection.

```sh
python scripts/openhex_catanrl_bind_value.py \
  --corpus "$CATANRL_MILESTONE_CORPUS" \
  --value runs/openhex-catanrl-100k-value-v1 \
  --power-receipt experiments/value-catanrl-100k-power.json \
  --out runs/value-catanrl-100k-bound.json
python scripts/value_arms.py --config runs/value-catanrl-100k-bound.json \
  --arm cr100k --runs runs --out runs/value-catanrl-100k-v1 --device mps
```

Run `scripts/cross_eval_arch.py` for the fitted checkpoint and the pinned t12s
reference on `runs/pv2-test-v2`. Pass both output receipts to
`scripts/value_arms_gate.py` with the bound configuration. The offline gate
precedes any fresh arena screen.

## OpenHex rules comparator v2

The first fresh paired benchmark finished on HOLD. T9 went 89/1,024 and
production went 126/1,024. Ten production games hit premature replay
terminals, which failed the zero-unhealthy gate. The raw scores are
descriptive. See the [verified report](https://github.com/jerryyyu/catan-ai/issues/138#issuecomment-7624422495).

The v2 build checks victory at the start of the winning seat's own turn or
when that seat reaches the target during its turn. A live position only
bounds the turn owner's hidden victory points, while the tracker retains
bounds learned on prior turns. Longest Road counts routes between two
blocked endpoints and resolves cut-road ties by the OpenHex incumbent and
minimum-length rules. The isolated candidate closed all ten benchmark
failures and nine corpus failures in targeted replays. See the
[diagnostic receipt](https://github.com/jerryyyu/catan-ai/issues/138#issuecomment-7624579137).

After the stock and v1 dependencies above are available, build v2 and
run its fresh qualification from a clean checkout with the pinned P1 and
T12s weights available:

```sh
python3 -m tools.openhex.catanrl_rules \
  --local-edits runs/openhex-catanrl-rules-diagnostic-v2/rules-edits.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --group native --with numpy python scripts/cython_run.py -- \
  uv run --group native --with numpy python scripts/openhex_catanrl_qualify.py \
  --config "$CATANRL_V2_QUALIFICATION_CONFIG" \
  --out runs/openhex-catanrl-qualification-v2
```

The edit artifact stays local and is required for the build. Its SHA-256
is `6cd83ff57e8f797c22c7dcee88ac4f35f9a27f78755f61ec7887f3e955ee372d`.
It is available in the original isolated self-play diagnostic checkout.
The tight-batch worker on the clean stack also uses the pinned local critic
described above. Its digest becomes part of the runtime identity. Use fresh
qualification and benchmark declarations for that identity.
Pass the same qualification declaration to the benchmark with
`--qualification-config` alongside its sealed `--qualification-report`.
The v2 variant is a modified offline opponent that uses the released weights.
The helper uses a distinct local build directory and hashes the four
rewritten sources, the Python overlay and the loaded native extension.
Both arms rotate production across all four seats on 64 fresh boards.
Use the faster tight-batch arm only when both arms pass health, all 256
action traces and winners match, and tight improves throughput by at
least 20%. A production-strength comparison still requires a separate
fresh seed block and the exact admitted comparator. The existing 500,000
game corpus keeps its original producer.

### Sealed v2 offline comparison

The 256-board comparator qualification passed. The full and tight-batch
arms had identical action traces and winners, with zero crashes,
rejections, or truncations. On 10 cores, tight batching took 177.39 s
versus 288.10 s. The qualification SHA-256 is
`625ec4ee8d081c6c1deca332003845952edb66be6934f2b405858f4609fe98b7`.

The fresh paired benchmark then played 256 boards in four rotations per
arm against three qualified v2 tight-batch CatanRL seats.

| Policy | Wins | Win share | p95 decision |
| --- | ---: | ---: | ---: |
| T9 | 85 / 1,024 | 8.30% | 13.08 ms |
| P1+E+T+t12s | 128 / 1,024 | 12.50% | 23.04 ms |

Production gained 4.20 percentage points in this offline field. The
seed-clustered paired 95% interval was +1.14 to +7.26 percentage points
with the declared variance floor. All 2,048 games completed without
crashes, rejected actions, or truncations. The run took 1,433.33 seconds
on 10 Cython workers at source
`cfd75cc814aa9c3024b05f6fd01342636e31f26f`, before the #146 legality fix.
The sealed report SHA-256 is
`6dd8bfb8a54ae1de4b966790713ea30c85e96e18683f4f10e38b7318697d01b0`.
The archived declaration records the original config hash and source.
A future run needs its own declaration and reserved seeds.
[Verified results](https://github.com/jerryyyu/catan-ai/issues/138#issuecomment-7625865027)

### Ladder reference comparison

The 40 public T9 replays had one CatanRL seat each. Daddy-o-lite and
GoodSettler were the other opponents in 18 games, and daddy-o-lite and
Quid in 14. With the same event definitions used offline, T9 won 1/40,
built 1.075 post-setup settlements per game, and participated in 8.15
completed domestic trades per game. The sealed v2 three-copy T9 arm
averaged 1.43 settlements and 5.70 trades. A completed trade involves T9
as either actor or partner. The earlier provisional 0.75 and 0.9
figures used different measures. Ladder calibration needs reproducible
opponents matching the archived lineups and a separate prospective
declaration.
[Replay audit](https://github.com/jerryyyu/catan-ai/issues/138#issuecomment-7625632837)

## Native critic optimizations

Shared topology, native graph aggregation and fused residual variants use
the local `runs/catanrl-local-critics/critic-graph-local-v2.py` adapter. Its
SHA-256 is `8fc98965870e125cca20184d56587b269b2e1a2f83471d91bc682df3a27867d4`.
It owns upstream graph traversal and binds the generic aggregation and
residual kernels. The legacy adapter digest
`4f39384eaf9d6a42b7987981ef4e2fe716406d49d2dede2f00d708dae88013c5`
still identifies the sealed Ultra producer. The stock and tight-batch
variants retain their existing workers.
Declare `local_critic_sha256` for new self-play runs using a local adapter.
Native variants also pin the graph and residual binary receipts applicable
to their variant. The historical configs and receipts still identify the
producer that played those games.

On Mini, the prior 128-game v1 native graph qualification improved whole-game
throughput by 17.09% with exact traces. The subsequent 64-game fused residual
trial gained another 13.87% over the native graph critic, with exact replay
payloads after removing policy labels. Both comparisons used ten workers.
Ultra's 30-core qualification is separate.
[Graph result](https://github.com/jerryyyu/catan-ai/pull/152#issuecomment-7626931536)
· [Residual result](https://github.com/jerryyyu/catan-ai/pull/158#issuecomment-7628723906)

### Producer handoff at 100,000 completed games

Seal the original producer's first 100,000 healthy games as a 95,000 / 5,000
training and milestone validation snapshot using the same sealer as #153.

```sh
python scripts/openhex_catanrl_corpus.py \
  --config experiments/openhex-catanrl-selfplay-500k-v1.json \
  --shards <original-raw-shards> --out <milestone-corpus> \
  --early-snapshot 95000 5000
```

Preserve all of the original producer's receipts,
including games after the selected prefix. The continuation has its own
configuration, fresh seeds, replay shards and 380,000 / 20,000 training and
final-test split. A later fit uses the two training roots and keeps both
validation and final-test games out of training.

At the 100k milestone, Jerry decides whether to stop the original producer
for the handoff. Approved screens have first priority on Ultra, followed by
CatanRL data generation and then the T14 rerun, per the
[ownership board](https://github.com/jerryyyu/catan-ai/issues/1#issuecomment-7623489114).
Schedule the qualification in the CatanRL slot. Before transferring the
30-core host, compare tight batch, native graph and fused residual on the
same 256 fresh seeds using the three `openhex-catanrl-ultra-v1-*.json`
declarations. The refreshed local adapter uses the reserved interval
[9,935,000, 9,935,256). The completed Ultra trial on [9,934,000, 9,934,256)
keeps its original declarations at `a5abec3c907fb6bbc1b848ff16b3c3bf2095c7d5`
and its sealed 400k continuation binding. Each accelerated arm needs at least 5% higher throughput than
tight batch, exact normalized replays, matching action traces, winners and
fallbacks, at least 99% healthy games and zero rejections or truncations.
Bind the continuation to the sealed passing performance and candidate
receipts in a new committed declaration. The continuation is staged as a
draft until those pins exist. If neither candidate passes, continue
with the original producer.

After both producers are sealed, use
`scripts/openhex_catanrl_combined.py` with the two corpus and raw shard
directories plus the committed continuation config. It verifies every
selected replay against its original index and producer. The resulting
receipt describes 475,000 training games, 5,000 milestone validation
games, and 20,000 final test games. It references the two existing
manifests by hash, so either feature export can use its own verified input.

If the original producer completes all 500,000 games, pass its full corpus
and raw shards as `--original-full` and `--original-shards` to the same tool,
alongside `--prefix`, `--prefix-shards`, and `--out`. It verifies that every
milestone game matches the full sealed prefix. Pass that receipt as
`--original-splits` to `scripts/openhex_catanrl_value_rows.py` when exporting
the full original corpus. The exporter requires it and reads the two training
intervals [0, 95,000) and [100,000, 480,000). The resulting files contain
475,000 training games and the same 20,000 final-test games, with the input
receipt hash and exclusion range in `DONE.json`. Game indices are packed
for the trainer. The sidecars still record the original replay IDs and hashes.

After a passing Ultra qualification, use
`scripts/openhex_catanrl_bind_continuation.py --qualification <qualification-dir>
--out <new-continuation-config>`. The qualification directory holds `ref/`,
`graph/`, `fused/` and the two comparison receipts `perf-graph.json` and
`perf-fused-vs-graph.json` produced by `openhex_catanrl_selfplay_perf.py`.
Compare tight batch to native graph, then native graph to fused residual.
The binder verifies the same graph receipt connects both comparisons, requires
exact normalized replay parity and applies the predeclared rate target against
tight batch. If fusion wins, it writes the composed `perf-fused.json`. Commit
the ready declaration to an isolated checkout. For the continuation launch,
the runner's `--perf` and `--qualification` inputs come from the selected
arm recorded in the new configuration.
