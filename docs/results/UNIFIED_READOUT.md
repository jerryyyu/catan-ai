# Unified readout experiment reproduction

The evaluation question is whether an encode-once history transformer and lightweight candidate readout can improve on the production T9 planner. The candidate continues to use T9's proposal and purchase rules. Width 4 scores end turn plus up to four build plans. Width 8 changes only the build-plan cap.

| Stage | Declaration | Source |
|---|---|---|
| Replay and first ranking smoke | `experiments/unified-readout-smoke.json` | `8f0b420` |
| Margin training and disjoint ranking test | `experiments/unified-readout-ranking-v2.json` | `2f38ae3` |
| Independent candidate-pick playout diagnostic | `experiments/unified-ranking-playout-v1.json` | `365578d` |
| Width and strength screens | `experiments/unified-strength-dev-v1.json` and its component configs | `1213b1d` |

Copy the declared seed ranges under `value-tiles-v1/games/` and its manifest from Ultra. Copy the sealed `value-v2-tiles-shards/train-0000.json` sidecar. The producers verify each raw game against the sidecar and replay the original seeded policy. Install the original Tiles and T9 NumPy weights matching their committed metadata. Use the locally pinned JSettlers 2.6.10 checkout, JDK, Gson and seeding patch for the external comparison.

Run the producer commands at their recorded revisions through `uv run --group native --with torch python scripts/cython_run.py --`. Both ranking scripts accept `--config`, `--source`, `--witness`, and `--output`; the playout diagnostic also takes the completed margin-fit directory as `--artifact`.

The replay smoke uses `scripts/unified_replay.py --first-seed 3100000 --games 12` with the same `--source`, `--witness`, and `--output` arguments. The margin-fit checkpoint used in gameplay has SHA-256 `a272690d5efeb8eda18a40dd719e975cb70b0f31f6c5ebad7df3821e5bb481dd`.

For gameplay, set `CATAN_UNIFIED_READOUT_WEIGHTS` to the resulting readout checkpoint and `CATAN_UNIFIED_READOUT_SHA256` to `weights_sha256` from its receipt. Use one inference thread per worker by setting `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `OMP_NUM_THREADS=1`. Run the width and internal configs with `scripts/parallel_search_eval.py --config … --output … --host … --process-cap 2` and the external configs with `scripts/jsettlers_sharded.py --config … --out …`, each through the Cython launcher. Apply the width selection in the strength declaration before evaluating the candidate against T9. Pair the external merged candidate and control receipts with `scripts/jsettlers_paired.py --alpha .05 --expect-games 1024 --point-bar .02 --out …`. Keep each output directory and the receipts intact.

The offline agreement threshold measures whether the readout reproduces T9's choices. The playout diagnostic measures the two choices under a common Tactical continuation. The strength screens measure actual play against T9 or JSettlers. The frozen design set a +2 percentage-point passing bar for each strength table, with a three-hour self-play budget and six hours per JSettlers policy. The design had 94.5% planned power for self-play and 86.1% for JSettlers at a +4-point alternative under their respective variance assumptions. Both strength tables had to pass.

After all matches seal, run the independent receipt check from the consolidated source:

```sh
uv run python scripts/verify_unified_strength.py \
  --runs /path/to/gameplay-runs \
  --artifact /path/to/unified-readout-ranking-v2
```

The verifier recomputes the four-seat summaries and external pairings from their game records. It checks the width selection, the readout hash, the selected internal run's execution budget, and the hashes of the four receipts in each external table.

## Offline findings and how to read the gameplay screens

The replay smoke reconstructed 4,508 decisions in 12 archived four-player Tiles games with zero truncations. It recorded ordered visible event prefixes, legal and chosen actions, and final outcomes. Opponent hands went to separate target files. The margin fit used 2,121 sampled build-phase decisions from 52 archived games and tested on 441 decisions from 12 disjoint games. Its single candidate value head learned T9 afterstate scores with a within-decision ranking loss. The encoder uses the current player observation and up to 48 ordered events, then reuses that context across candidate afterstates.

| Diagnostic | Readout | T9 |
|---|---:|---:|
| Margin fit, top-choice agreement on 441 decisions | 56.7% (95% game bootstrap: 51.5–61.9%) | reference |
| Margin fit, scoring p95 after forming the candidate features | 1.85 ms | 4.83 ms |
| Same-list playout diagnostic, wins out of 288 | 66 | 66 |
| Full picker p95 on 100 recorded JSettlers decisions | 23.0 ms | 35.2 ms |

The margin fit missed the 60% agreement bar. In the independent playout diagnostic the two pickers disagreed on 19 of 36 decisions, with a paired lift of 0.0 percentage points and a 95% game bootstrap interval from −3.1 to +3.1 points. The continuations used Tactical. The full-picker latency includes candidate construction and scoring under live Mac mini load, with one inference thread and alternating randomized order within each position.

The width screen tests the proposer and scorer together. The final decision below uses both strength tables.

## Candidate width result

Width 8 won 60 of 512 paired seats while width 4 won 64, for a lift of **−0.78 percentage points** against the predeclared **+2-point** bar. All 128 seeds completed with all four seats rotated and zero truncations. Width 8 passed the latency limits with a 17.7 ms decision p95. The result is a width-screen FAIL and selects width 4 for the two T9 comparisons. The predeclared Hoeffding one-sided lower bound was −22.42 percentage points.

The sealed width receipt is `runs/unified-width-dev-v1.json` in the frozen runtime worktree, SHA-256 `14e555736ee5caccf8bb2a3d5e8a4d6aa3be3035d6758b556fabe4620e672fc4`. Recomputing the summary from all paired games reproduces its recorded verdict.

## Four-player T9 self-play result

Width 4 won **198 of 1,600 paired seats (12.38%)** and T9 won **400 (25.00%)**, a lift of **−12.63 percentage points** against the declared +2-point bar. All 400 fresh seeds completed across all four seats with zero truncations. The recorded one-sided 95% seed-level Hoeffding lower bound was −24.86 points. A descriptive 95% percentile interval from 20,000 bootstrap resamples of the 400 four-seat seed averages, using Python `random.Random(20261208)`, was **−14.19 to −11.00 points**.

The latency gates passed. Across all decisions the candidate p95 was 15.5 ms. The candidate and T9 step p95 values both rounded to 15.6 ms. This measures the whole policy in live games and includes the phases that share production code. The run finished in 4,316.4 seconds against the 10,800-second ceiling. The sealed receipt is `runs/unified-t9-dev-4-v1.json`, SHA-256 `65e86a766a6e0157bf7cf534bc17a41c1d7823a092ba038ec48eeda215145f6a`, with its execution sidecar. The verifier reproduced the screen from the individual terminal outcomes.

## Seeded JSettlers result

Width 4 won **317 of 1,023 comparable games** and T9 won **481**, a descriptive paired lift of **−16.03 percentage points** (95% interval **−19.76 to −12.31**). The official DEV gate failed for two reasons. The point lift was below +2 points, and one unfinished candidate game invalidated the strict health check. The control finished all 1,024. Both runs recorded zero bridge errors and zero fallbacks.

JSettlers assigned the same board, seat and starting position within each pair. The bridge uses one assigned seat per board. Across the 1,023 comparable games, starting positions 0–3 occurred 252, 252, 255 and 264 times.

The unfinished game was shard 3's `~botsOnly~202`. The logs record its last turn and then the start of the next game, with no finish result for 202. Either possible result for that one game leaves the full-block point estimate between **−16.02 and −15.92 points**. That bound comes from assigning the missing candidate outcome once as a loss and once as a win, keeping the known control outcome fixed. The receipt remains a FAIL under the original rules.

The paired receipt in the frozen runtime worktree is `runs/unified-jsettlers-paired-v1.json`, SHA-256 `432ae27d017f68cd9c7373f8b801291bb46813a1787d42968861d4e5bb9b9d7f`. Independent verification checked the four shard receipt hashes per arm, the candidate checkpoint hash, and reproduced the paired result directly from the merged game records. Elapsed time was 2,127.1 seconds for width 4 and 2,111.5 seconds for T9.

### Bridge history diagnostic

The current JSettlers bridge reconstructs synthetic snapshot events. It gives the readout grouped trade-answer counts, development purchases, and approximate current hands in place of the chronological public action stream used in training. On 100 recorded candidate scoring decisions, the model's external history windows contained only reject, buy-development, accept, and synthetic hand events. The internal replay windows commonly contained dice rolls, end turns, offers, discards, builds, steals, and robber moves. Masking all history changed 8 of those 100 external picks on the same candidate lists.

This establishes a representation difference and measurable sensitivity. The native self-play loss also occurred with ordered history available. The experiments leave the size of the bridge mismatch's effect on the external win gap unresolved.

## Decision

Keep T9 in production. Advance the candidate value head first by training on outcomes from matched continuations for the same width-4 plan lists. Compare the frozen distillation checkpoint, an outcome-trained snapshot-only model, and an outcome-trained model with the same ordered public event representation on both clients. Keep proposals and evaluation seeds fixed across comparisons, and use held-out games to determine whether outcome supervision and history improve plan ranking before a fresh strength screen.

Defer the policy prior, belief head, reply head and deeper search. The isolated scorer showed a speedup, but this checkpoint lost strength in both tables and extra width failed its own gate. These experiments did not measure whether belief or reply modeling would help. A controlled value comparison will show whether the existing candidate list and observation can support a stronger scorer before adding those components.

## Archive outcome pretraining

The follow-up uses the end-of-turn outcome snapshots from both archived self-play corpora. It warm-starts the shared readout weights and scores a single board token with no events and a zero plan delta. The one-token path matches the same model with all 48 event slots masked. This fits board and value parameters from game outcomes. Learning to score a candidate delta or use history requires a separate decision-level stage.

The corpus directory must contain both `value-v2-100k-shards` and `value-v2-tiles-shards`, including their sidecars and seal records. Keep the raw `value100k-v1` and `value100k-v1b` source directories beside them so the trainer can audit every legacy terminal outcome against the sealed source hashes. The original 95,000 training and 5,000 test games per corpus remain in their declared splits. The initial weights are the frozen margin-fit checkpoint described above.

```sh
uv run --group native --with torch python scripts/cython_run.py -- \
  python scripts/unified_outcome_pretrain.py \
  --config experiments/unified-outcome-pretrain-v1.json \
  --runs /path/to/archive/runs --initial /path/to/margin-fit/readout.pt \
  --output /path/to/new/unified-outcome-pretrain-v1
```

The one-epoch offline screen compares win-label binary cross-entropy against the frozen initial weights in the same snapshot mode. Each corpus needs at least 0.005 improvement and a positive lower bound from a paired 95% bootstrap over games. The run budget is 3,600 seconds. This screen measures snapshot value on archived outcomes. The output is an initialization for a future candidate-ranking experiment.

The Cython-bound screen at `8520ac0` passed in 72.6 seconds. Training used all 4,717,514 snapshots from the 190,000 declared training games. Both test splits completed, with zero truncated games across training and test.

| Held-out corpus | Games | Snapshots | Initial BCE | Outcome-trained BCE | BCE improvement (95% game bootstrap) |
|---|---:|---:|---:|---:|---:|
| Offer Accept | 5,000 | 124,546 | 0.60786 | 0.47863 | 0.12923 (0.12291–0.13614) |
| Tiles | 5,000 | 123,217 | 0.60097 | 0.47627 | 0.12470 (0.11807–0.13148) |

The sealed run is `ultra:~/catan-rank/runs/unified-outcome-pretrain-v1/`. Receipt SHA-256 is `2a3f84f9edbdb820fd1edff1e6e35d56ceb422750fe992a4105dc0b4860f183a` and checkpoint SHA-256 is `f533945388eabddbaf499e4704c9b3c355fb713ef41da0d24607ea18c7c034f6`.

The read-only PV2b training inventory found 6,575 decisions and 30,770 candidates across 1,200 completed games. Logged features have the expected width. The 204 immediate-win candidates have no afterstate tensor. The 246,144 logged continuations include 16 illegal outcomes, and the legacy records lack per-candidate truncation counts. Treat these labels as training data after auditing the affected rows and proposal alignment. Preserve the separate PV2 test set with truncation-aware receipts for evaluation.

## Archive checkpoint candidate evaluation

The held-out `pv2-test-v2` diagnostic scored the same archived plan list with T9, the distilled readout, and the archive-trained readout. The archive-trained checkpoint was scored both with root and plan-delta inputs and by scoring each afterstate as a snapshot. History was masked because the dataset has no ordered events. The manifest's encoder hash matched the runtime encoder. The diagnostic retained immediate-win priority and excluded one decision with incomplete or invalid continuations, leaving 1,365 decisions across 248 games with eligible decisions. Each candidate's label was its win rate over 24 stored continuations.

| Scorer | Picked plan's win rate | Paired difference versus T9 (95% game bootstrap) |
|---|---:|---:|
| T9 | 27.89% | reference |
| Distilled readout, delta | 27.05% | −0.84 pp (−1.21 to −0.50) |
| Archive-trained readout, delta | 27.10% | −0.79 pp (−1.19 to −0.40) |
| Archive-trained readout, afterstate snapshot | 26.98% | −0.91 pp (−1.28 to −0.55) |

The archive-trained and distilled delta readouts were 0.05 points apart, with a direct paired interval of −0.18 to +0.30 points. The dataset uses archived proposals, purchase encodings and continuation bots. These results measure rankings in the archive and do not estimate live win rates. The receipt preserves per-decision picks and outcomes at `ultra:~/catan-rank/runs/unified-outcome-pv2-diagnostic-v1.json`, SHA-256 `2d2a8b0dac41355dfd987416869e8b379adb05486d13f0012372cfdba4d44c52`.

The fresh four-player comparison uses `experiments/unified-outcome-t9-dev-v1.json` at `ffe223b`. The existing runtime uses its ordinary history and plan-delta inputs with the archive-trained weights. The experiment rotates each policy through all four seats on 48 fresh seeds against three T9 opponents. The passing bar is a +2-point paired estimate with zero match truncations and the declared timing limits. Under a +6-point lift and a seed-cluster standard deviation of 0.25, planned pass probability is 86.6%. The full launcher budget is 1,200 seconds. To reproduce, use the Cython launcher and archive checkpoint SHA above with `scripts/parallel_search_eval.py --config experiments/unified-outcome-t9-dev-v1.json --output … --host … --process-cap 4`.

The archive-trained readout won **31 of 192 paired seats (16.15%)** and T9 won **48 (25.00%)**. The paired difference was **−8.85 points** with a descriptive 95% seed-cluster bootstrap interval of **−13.02 to −4.69 points** (20,000 draws, Python seed 77). The DEV strength gate failed. There were zero game truncations, candidate decision p95 was 12.4 ms, and the latency gates passed. The Cython launcher completed in 272.61 seconds. The receipt is `ultra:~/catan-rank/runs/unified-outcome-t9-dev-v1.json`, SHA-256 `c1d451088f804ce5350dac2241564455bcaaf95a9545472ae561fe2d3fd651dd`. Recomputing the summary from the individual outcomes reproduced the sealed verdict.

Keep T9 in production. Use the archive-trained weights to initialize candidate-ranking fine-tuning. Snapshot pretraining improved win prediction on archived positions, but the paired PV2 diagnostic showed little change in the quality of selected plans. The two live transformer checkpoints ran on different seeds and do not form a paired head-to-head comparison.
