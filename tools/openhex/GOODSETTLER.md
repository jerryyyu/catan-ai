# GoodSettler offline on OpenHex

Use `plugin:tools.openhex.goodsettler:make:uniform` for the validated
four-player opponent. It cleared the legality and archive fidelity gates.
Label it as an offline approximation in comparisons with the live bot.

## Setup

From the project root, provision dependencies once. The external source,
archive, environment and weights stay under ignored `runs/`. Obtain the
[model files](https://huggingface.co/GoodStartLabs/good-settler) separately
and put config.json and model.safetensors in `$gs/weights/`. The pinned
source and weights are governed by their own LICENSE and NOTICE files.

```sh
uv sync --group native
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CATAN_TILES_ACCEL=1
p=.venv/bin/python
$p scripts/openhex_build.py
gs=runs/external/good-settler
git clone https://github.com/GoodStartLabs/good-settler.git "$gs/src"
git -C "$gs/src" checkout --detach 4242928e2deba104fbcba6a7f01c069d6bb9ec54
uv venv --python 3.12 "$gs/.venv"
uv pip install --python "$gs/.venv/bin/python" torch==2.5.1 numpy==2.2.6 safetensors==0.8.0 "$gs/src"
```

The worker uses the local directory in offline mode and checks SHA-256
`3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07`
for the weights and `f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220`
for the config. Each arena process shares one CPU worker. Each seat has
separate recurrent state, including during self-play. The UUID only routes
messages. No network calls or keys are needed to play.

## Reproduce

The mixed matchup also needs the local CatanRL tight-batch installation
verified by [catanrl.py](catanrl.py). For self-play alone append
`--matchup goodsettler-x4` to the arena command. The report expects both
complete lineups. Use fresh output directories. The commands reproduce
the declared blocks for verification only. The two report scripts were removed
after the result was sealed; run them at the revision the receipt names.

```sh
cfg=experiments/goodsettler-legality-uniform-v1.json
$p scripts/cython_run.py -- $p scripts/openhex_arena.py --config "$cfg" --out runs/gs-check --workers 8
$p scripts/goodsettler_report.py "$cfg" runs/gs-check
$p scripts/cython_run.py -- $p scripts/goodsettler_fidelity.py runs/gs-archive runs/gs-score --online uniform --workers 12
```

The archive directory contains the OpenHex index.jsonl and
`replays/<id>.json`. Use the same game inventory as the local receipt
`runs/gs-fidelity8/games.jsonl` for exact reproduction. Each row stores its
input hash. A newer index can change the population. The archive scorer
folds completed default four-player games through OpenHex, obtains the
seat view before each logged action and predicts from a copy of the GRU.
It then advances on the logged substeps. Forced means one mirrored legal
choice before optional rules, or a single steal target. The optional
`--probe` records alternate trade scores. Memory options other than
`game` and partial runs are exploratory diagnostics.

## Validated uniform-deck seat, 2026-12-14

`uniform` uses the build-aware trade behavior described below and one
additional change. Immediately before inference it divides the public number
of remaining development cards evenly across the five card types. This is
a representation of uncertainty, not a forecast of the true deck mix.
Only observation slots 1037–1041 change. The copied observation preserves
the public total, and legality still uses the original engine state.

Clean producer `b033a037ef2b739b6ca2e320a40dcfd769816901` used main
`2fc831b`, the pinned OpenHex and GoodSettler builds, 8 arena workers and
12 archive workers on Ultra. The Cython launcher passed its binding check.
External CPU plugins only, one math thread per worker, no Tiles or hybrid
policy. Mini and Ultra agreed on the self-play fixture at seed 42
(360 actions, 63 turns, winner position 2). Mini independently reproduced
all 2,793 predictions, masks' forced classifications and teacher-forced
substeps in the first 24 games using three workers.

| Field | Games | GS decisions | Filtered substeps | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Against three openhex-v2-tight-batch seats | 64 | 5,948 | 1 | 4.33 | 13.37 |
| Four GS seats | 64 | 24,060 | 4 | 3.46 | 9.24 |

Both lineups covered seeds 19,810,080–19,810,095 in all four rotations.
Across 48,410 submitted actions there were no illegal submissions, bridge
errors, crashes or truncations. Five upstream choices were filtered before
submission. The mixed seat won 21/64. These are descriptive games, with
no claim about relative strength.

All 241 completed games folded, with 7,886 forced decisions excluded.
**19,724/20,508 non-forced decisions matched exactly (96.18%)**, above
the original 90% bar. The 95% game-bootstrap interval was 95.87–96.48%.
A diagnostic on the first 80 games suggested testing this deck encoding.
The other 161 games scored 13,112/13,653 (96.04%). Earlier trade analysis
used the whole archive, so this is an archive reproduction result.
Independent generalization to future games remains unmeasured.

The live bot's actual deck representation and trade rules remain unknown.
Of 784 misses, 157 were counters to offers the live bot rejected and 75
were proposals when it ended the turn. Four departures had no upstream
action. The evaluator supplies the logged decision context, including the
offer being answered, and scores the predicted action and its arguments
before advancing on the recorded action. It does not evaluate client
polling, network timing or the choice of which simultaneous offer to
answer first.

Local receipts in `runs/gs-legal8` and `runs/gs-fidelity8` on both hosts.

```text
0575effeb53ca3f133dfff2e94b631267abddf2aefd1a4a1830111fffd4836ce  goodsettler-vs-three-catanrl.json
a0c9fc6b6792bba64d51006250e8295c0d9c571fda9ebbb16358fd236b31bf43  goodsettler-x4.json
83f875db1eece5f97a1d306f22a229ff92b20452ae0a41284d14b551d266182d  summary.json (fidelity)
2008a05379c3e64c7b5c98780dd1f32d65a137b6146456aa52865e4850bb58fc  games.jsonl
```

## Earlier rules-only baseline on Ultra, 2026-12-14

Clean producer `d16c4f6204656719c9bfc58ca1d7d602cacdad0f`, main `2fc831b`,
OpenHex `77febb9ff7c16335ec4e2d79009129a834ca400d`. The Cython launcher
passed its binding check. OpenHex adjudicated actions. External plugins
only, so no Tiles networks or hybrid picker were exercised. Eight arena
workers and twelve replay workers, single-threaded math. The installed
GoodSettler engine SHA-256 on Ultra was
`a469507f2671c79ce4c635592fd4c1af154b2252bb126a81639e7cf0a0cd5a11`.
The Mini and Ultra self-play fixture at seed 42 agreed on winner position
2, 63 turns and 336 actions.

| Field | Games | GS decisions | Filtered substeps | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Against three openhex-v2-tight-batch seats | 64 | 5,601 | 1 | 4.35 | 13.55 |
| Four GS seats | 64 | 23,084 | 8 | 3.25 | 8.74 |

Both lineups completed 16 seeds × 4 rotations with zero rejections, errors,
crashes or truncations. Filtered counts are upstream choices excluded before
submission by the adapter. Timing includes request serialization, IPC and
inference, excluding startup, state fetch, submission and trade waiting.
The mixed result of 25 wins is descriptive. This legality run does not
establish a strength advantage. The original unrun WIP block overlapped
field calibration and was replaced before validation.

| Archive variant | Correct / 20,508 non-forced | Agreement |
|---|---:|---:|
| Raw, omit seat argument | 16,283 | 79.40% |
| Published rules, `rules` | 17,034 | 83.06% |
| Experimental counteroffers, `online` | 15,703 | 76.57% |

All 241 games folded. Rules-only agreement has a game-bootstrap 95% interval
of 82.40–83.74% (5,000 resamples, seed 42). An additional 7,886 decisions
were forced. Non-forced network substeps matched 20,409/24,110 under
teacher forcing. The original raw test was declared before measuring.
The variants are exploratory on the same archive.

The live client can counter offers. Upstream only has accept or decline,
so a logged counter advances the responder once as a decline. Rules-only
missed 1,361 non-forced counters. The experimental adapter asks for the
first additional card that would turn a decline into an acceptance. It
countered 1,842 logged rejections. Do not enable it by default. Four
departures have no model action and are recorded as forcing errors. The
worker estimates the remaining development deck mix from public plays,
own cards and the remaining count. It uses public hand sizes for opponents.
Live timing, offer handling and the exact deployed model are unverified.

The first replay attempt stopped on a knight that won Largest Army.
OpenHex still needs the destination after the upstream win, so the adapter
finishes that substep. The first counter experiment wrote to a copied
array and behaved like rules alone. The corrected rules-only run matched
every prediction from that run. On the first 40 games, resetting each
action, resetting each turn or skipping other turns all lost agreement.
Skipping forced decisions gained only 2/3,370. Full recurrent history stays
enabled.

Local receipts under `runs/gs-legal6` and `runs/gs-fidelity6` on Ultra
and in the isolated Mini checkout have these SHA-256 digests.

```text
fd08c609a6c86e575c8645614a84b191e394afb03aa1ce904bb0fb249590bb57  goodsettler-vs-three-catanrl.json
74af502754b4676f6009befd74229841d21a574e8a6bb1c5c32531a612cdda07  goodsettler-x4.json
4552204db150bafe49a260f67b769b926e6fb7da579499478232e00292afd7bb  summary.json (fidelity)
8bc1aad5b6dde8bc897c17d0bc65bb59589f155841239a2505848043a60edb44  games.jsonl
```

## Build-aware counters, 2026-12-14

Use `plugin:tools.openhex.goodsettler:make:build` to isolate the effect of the
build-aware counter rule without the uniform deck change. In the commands above use
`experiments/goodsettler-legality-build-v1.json`, `--online build` and
fresh directories. Raw, rules-only and extra-card variants remain distinct.

This variant uses the published rules. It refuses proposals from a player
showing at least eight points. When declining a payable offer it checks
whether asking for one extra resource would make a previously unaffordable
city or settlement affordable. It tries city first, then settlement, and
breaks ties by upstream resource order. Affordability here is just the
resource cost. The adapter does not infer a legal site or inspect opponent
cards. These are inferred client behaviors, evaluated on the same archive
used to discover them. A counter still advances the upstream GRU as a decline.

Clean producer `7e0fdc50a49ce03ccac1809fae5ad92ef7889841`, main, OpenHex,
weights, Ultra worker counts and math limits as above. Mini and Ultra
agreed on the seed 42 fixture (363 actions, 63 turns, winner position 2).
Both fresh 64-game lineups passed with zero illegal submissions, bridge
errors, crashes or truncations. The mixed result was 19/64, descriptive only.

| Field | GS decisions | Filtered substeps | Median ms | p95 ms |
|---|---:|---:|---:|---:|
| Against three openhex-v2-tight-batch seats | 5,661 | 3 | 4.41 | 14.58 |
| Four GS seats | 21,952 | 12 | 3.37 | 9.10 |

All 241 games folded. Exact top-1 agreement was 18,159/20,508, **88.55%**
(game bootstrap 95% interval 87.99–89.11%). That is a net gain of 1,125
decisions over rules-only, still 299 short of 90%. The largest remaining
mismatch is an extra proposal when the live bot ended its turn (232).
The bootstrap reflects game sampling only and does not correct for
iterating on this archive.

Local receipts in `runs/gs-legal7` and `runs/gs-fidelity7` on both hosts.

```text
80de34a8df94d1f0e783b59c596d9451edbfeb80b5f8dd51a8e8ec199b05c2ed  goodsettler-vs-three-catanrl.json
aa8268d344a8cf36ef5af02d5cc5790076e72adbcfe228070d40d0c78647541e  goodsettler-x4.json
3d7c09a494f9393432c187f2197d5bb93f6ddf9047871a0339abfb703e810374  summary.json (fidelity)
a69a36e75ce62dfb422382d6af487044dcb7562827f66695ef93b9428e7659c9  games.jsonl
```
