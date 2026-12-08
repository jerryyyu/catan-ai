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

For gameplay, set `CATAN_UNIFIED_READOUT_WEIGHTS` to the resulting readout checkpoint and `CATAN_UNIFIED_READOUT_SHA256` to `weights_sha256` from its receipt. Use one inference thread per worker by setting `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, and `OMP_NUM_THREADS=1`. Run the width and internal configs with `scripts/parallel_search_eval.py --config … --output … --host … --process-cap 2` and the external configs with `scripts/jsettlers_sharded.py --config … --out …`, each through the Cython launcher. Apply the width selection in the strength declaration before evaluating the candidate against T9. Pair the external merged candidate and control receipts with `scripts/jsettlers_paired.py --alpha .05 --expect-games 1024 --point-bar .02 --out …`. Keep each output directory and the receipts intact.

The offline agreement threshold measures whether the readout reproduces T9's choices. The playout diagnostic measures the two choices under a common Tactical continuation. The strength screens measure actual play against T9 or JSettlers. Interpret these outcomes separately.

After all matches seal, run the independent receipt check from the consolidated source:

```sh
uv run python scripts/verify_unified_strength.py \
  --runs /path/to/gameplay-runs \
  --artifact /path/to/unified-readout-ranking-v2
```

The verifier recomputes the four-seat summaries and external pairings from their game records. It checks the width selection, the readout hash, the selected internal run's execution budget, and the hashes of the four receipts in each external table.

## Offline findings and how to read the gameplay screens

| Diagnostic | Readout | T9 |
|---|---:|---:|
| Margin fit, top-choice agreement on 441 decisions | 56.7% (95% game bootstrap: 51.5–61.9%) | reference |
| Margin fit, scoring p95 after forming the candidate features | 1.85 ms | 4.83 ms |
| Same-list playout diagnostic, wins out of 288 | 66 | 66 |
| Full picker p95 on 100 recorded JSettlers decisions | 23.0 ms | 35.2 ms |

The margin fit missed the 60% agreement bar. In the independent playout diagnostic the two pickers disagreed on 19 of 36 decisions, with a paired lift of 0.0 percentage points and a 95% game bootstrap interval from −3.1 to +3.1 points. The continuations used Tactical. The full-picker latency includes candidate construction and scoring under live Mac mini load, with one inference thread and alternating randomized order within each position.

Treat the width screen as a test of this proposer and scorer together. A width lift would make a learned prior the next step to test, because it could direct the extra search budget toward promising plans. If the selected width fails its T9 comparison, use outcome-based candidate targets before adding heads. If the readout improves self-play but loses its advantage in JSettlers, investigate where the rankings change under a different continuation or opponent before training a reply head. The current experiments do not measure the value of a belief head or deeper search.

## Candidate width result

Width 8 won 60 of 512 paired seats while width 4 won 64, for a lift of **−0.78 percentage points** against the predeclared **+2-point** bar. All 128 seeds completed with all four seats rotated and zero truncations. Width 8 passed the latency limits with a 17.7 ms decision p95. The result is a width-screen FAIL and selects width 4 for the two T9 comparisons. The predeclared Hoeffding one-sided lower bound was −22.42 percentage points.

The sealed width receipt is `runs/unified-width-dev-v1.json` in the frozen runtime worktree, SHA-256 `14e555736ee5caccf8bb2a3d5e8a4d6aa3be3035d6758b556fabe4620e672fc4`. Recomputing the summary from all paired games reproduces its recorded verdict.

## Seeded JSettlers result

Width 4 won **317 of 1,023 comparable games** and T9 won **481**, a descriptive paired lift of **−16.03 percentage points** (95% interval **−19.76 to −12.31**). The official DEV gate failed for two reasons. The point lift was below +2 points, and one unfinished candidate game invalidated the strict health check. The control finished all 1,024. Both runs recorded zero bridge errors and zero fallbacks.

The unfinished game was shard 3's `~botsOnly~202`. The logs record its last turn and then the start of the next game, with no finish result for 202. Either possible result for that one game leaves the full-block point estimate between **−16.02 and −15.92 points**. That bound comes from assigning the missing candidate outcome once as a loss and once as a win, keeping the known control outcome fixed. The receipt remains a FAIL under the original rules.

The paired receipt in the frozen runtime worktree is `runs/unified-jsettlers-paired-v1.json`, SHA-256 `432ae27d017f68cd9c7373f8b801291bb46813a1787d42968861d4e5bb9b9d7f`. Independent verification checked the four shard receipt hashes per arm, the candidate checkpoint hash, and reproduced the paired result directly from the merged game records. The candidate elapsed time was 2,127.1 seconds. The separate 400-seed T9 self-play comparison is pending.

### Bridge history diagnostic

The current JSettlers bridge reconstructs synthetic snapshot events. It gives the readout grouped trade-answer counts, development purchases, and approximate current hands in place of the chronological public action stream used in training. On 100 recorded candidate scoring decisions, the model's external history windows contained only reject, buy-development, accept, and synthetic hand events. The internal replay windows commonly contained dice rolls, end turns, offers, discards, builds, steals, and robber moves. Masking all history changed 8 of those 100 external picks on the same candidate lists.

This establishes a representation difference and measurable sensitivity. It does not attribute the external win gap to history. For a follow-up, compare a common snapshot-only representation with ordered history captured on both clients, and evaluate both against outcome labels. Add another head only after a controlled comparison shows which part of the current decision path needs it.
