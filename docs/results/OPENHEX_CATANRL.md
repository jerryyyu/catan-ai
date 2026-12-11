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
