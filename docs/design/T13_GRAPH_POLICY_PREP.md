# T13 graph policy and value preparation

T13 seals 380,000 training games and 20,000 test games. Its move records supply the chosen action and final winner. The existing stride-three end-turn feature rows are useful for matching the T9 and T12 value benchmarks. The move records let us build policy inputs at the decision that actually occurred. Reconstruct states by applying the saved actions through the engine. The extractor never runs the generating policy.

`scripts/t13_policy_data.py` checks the configuration, outcome inventory, and compressed move-record digests. It verifies recorded actors, engine legality, and the final outcome. It yields one reconstructed game at a time. A chosen domestic offer falls outside the finite engine action list, so it receives a value label only. Report that coverage gap separately from policy accuracy.

`src/catan_ai/unified_graph.py` builds 150 nodes for tiles, vertices, roads, players, and global state. Two attention layers use board incidence masks, then a global layer reads the graph and ordered public history. The shared representation predicts four relative-seat win probabilities and scores each supplied legal action from its graph node and typed arguments. This first version uses dense attention and an adjacency mask. Learned relation biases and symmetry augmentation are follow-ups to the prototype.

## First offline comparison

- Reserve the sealed 20,000-game test block. Draw development validation games from the training block by seed, and use the same games, decision sampling, action coverage, and outcome targets for all encoder variants.
- Compare a policy-and-value baseline with the same heads on the graph encoder. Keep the graph as a separate experimental arm so any improvement can be attributed to the encoder. Report top-1 and top-4 by phase, including the coverage of the finite action set. Carry forward #81's proposal bar of +3 percentage points top-4 recall with a positive game-bootstrap lower bound at the same proposal budget.
- Compare value on the same strided end-turn states as T9 and the selected T12 arm. Measure batch-one and search-batch latency before a gameplay screen. A training and evaluation declaration must pin the exact sampling, optimizer, thresholds, and compute budget before launch.
- Treat P1-explore's recorded actions as imitation labels. Agreement measures how well the policy reproduces its teacher. Independent continuations and paired games are needed to measure whether it improves the planner.

## Belief follow-on

Test belief as a separate ablation after the policy/value baseline is measurable. Derive opponent-hand targets from the replayed state into separate training tensors. Serving inputs remain the observer's own cards, public counts and public history. Compare calibration and held-out count error with public counting and the particle tracker. Use a constraint-checked sampler and require zero impossible hands on a fixed stress corpus before integrating belief into search.

## What transfers from Shengji

Source snapshot: Shengji `f628deb7a`. Its production search numbers describe a four-seat partnership card game. Use them to prioritize Catan comparisons. Catan's gates stay in its own units and under its own compute budget.

1. **Encode the decision once, then score shortlists cheaply.** Shengji's served policy admits a small, diverse shortlist and a lightweight value readout prices the candidates over shared sampled worlds. Its unified model separates the acting player's observation from the reconstructed state passed to each leaf scorer. Extend #121's graph trunk in the same way: encode the observed root once, retain the incumbent and forced wins, let the policy propose diverse legal own-turn plans, and batch a compact readout over graph deltas for the resulting afterstates. The current graph head scores individual actions. A plan proposer and a leaf readout are separate integrations and each can be tested with the existing planner held fixed. [Served search](https://github.com/jerryyyu/shengji/blob/f628deb7abc7a9f7e67f670c7b326ec8bc792f25/AI_POLICIES.md#production-contract) · [Leaf readout](https://github.com/jerryyyu/shengji/blob/f628deb7abc7a9f7e67f670c7b326ec8bc792f25/server/shengji/train/unified_readout.py)

2. **Train on ordinary self-play broadly and spend teacher compute on a small, deliberate subset.** T13 supplies action imitation and final winners. For sampled decisions with several viable plans, store a soft ranking of distinct legal afterstates. Score all plans from matched initial worlds and chance streams, and use separate continuation worlds for the evaluation of selected plans. Include contested settlements, city-versus-end choices, and late-game finish races. Compare imitation alone with imitation plus the extra targets using the same trunk, examples, and optimizer. Shengji's stronger-teacher priors improved agreement without a reliable gameplay gain, and its all-data and warm-start wins bundled several changes. Keep teacher labels, graph architecture, and initialization as distinct comparisons. [Shengji training evidence](https://github.com/jerryyyu/shengji/blob/f628deb7abc7a9f7e67f670c7b326ec8bc792f25/RL_PLAN.md#model-lineage) · [RT4 confirmation](https://github.com/jerryyyu/shengji/issues/1525#issuecomment-7088914757)

3. **Measure learned belief as a sampler replacement under the same budget.** Shengji's early learned world proposal was a meaningful improvement, while increasing the number of sampled worlds alone had little measured benefit in its tested range. Catan already narrows many cards with public counting, so report gains specifically on ambiguous hands as well as overall. Use replayed hands as target-only data, constrain draws jointly across opponents, and measure valid sample rate, calibration, and downstream plan selection versus the existing sampler. Keep the root prior and readout fixed for this ablation. [Shengji belief and search findings](https://github.com/jerryyyu/shengji/blob/f628deb7abc7a9f7e67f670c7b326ec8bc792f25/RL_PLAN.md#search)

4. **Refine close calls and reserve independent confirmation for challengers.** Shengji's S213 shortlist refinement plus held-out lead confirmation passed a 3,920-deal screen, with about 2.7× the production play p90 on the duel host. Catan already has paired contender refinement in `paired_search.py`. Reuse it after the graph scorer passes its offline gate. Share worlds across candidates within a comparison and reserve fresh worlds before overriding the incumbent on a close or high-impact choice. Time the entire decision at a fixed budget and measure challenger regret before a powered gameplay screen. [S213 result and timing](https://github.com/jerryyyu/shengji/issues/1263#issuecomment-7576320428)

The immediate build is a matched flat-versus-graph policy/value baseline on the same T13 rows. The next implementation after that is the batched afterstate readout and the small paired teacher-label pipeline. Belief and optional reply prediction follow as individually measured changes.

## Matched training and gate commands

The contract now lives in `experiments/unified-t13-encoder-v1.json`. The flat-token arm and graph arm share the same inputs, positional embeddings, action and value heads, and training order. The experimental difference is the incidence mask in the first two layers. The afterstate head trains on observed deterministic prefixes of up to four builds and bank trades.

- `scripts/build_t13_graph_data.py` builds and seals the training-only cache through the Cython launcher. The final 5,000 games of this block are used for checkpoint selection and are excluded from gradient updates.
- `scripts/train_t13_graph.py` runs each model on that cache and seals the minimum-validation-loss checkpoint after both declared epochs.
- `scripts/gate_t13_graph.py` opens the held-out games only after both model receipts exist. It aligns replayed end-turn rows with T12s' sealed value arrays and reports paired AUC, policy coverage by phase, and paired top-four recall.
- `scripts/bench_t13_planner.py` times the actual registered DEV policy on a fixed training sample. The policy uses the incumbent OpenHex planner for setup, trades and stochastic actions. On eligible decisions it keeps the incumbent and end-turn options, proposes up to four new legal starts and compares deterministic afterstates in one batch.

The 16-worker cache on Ultra is `runs/unified-t13-train-cache-v2`, produced at `b523593`. It contains 1,520,000 examples over all 380,000 games and has zero truncations. The matched MPS trainer writes `runs/unified-t13-flat-v1` and `runs/unified-t13-graph-v1`. Scratch executions using untrained weights establish that the policy runs through the real planner. They carry no strength or trained-model latency claim.

## Strength screen admission

`experiments/unified-t13-openhex-dev-v1.json` reserves the fresh paired comparison against three copies of the P1+E+T control. It fixes 256 boards with four rotations and a +3 percentage-point point bar with a positive one-sided 95% lower bound. At +5 pp and planning SD .30, the arena power reader reports 0.8466. If a stronger policy is approved before the screen, the comparator must be updated and pinned before any games.

`scripts/screen_t13_graph.py` binds the offline and actual-policy latency receipts to both evaluated checkpoints. It takes the graph arm if value, recall and latency pass, otherwise the flat arm if its value and latency pass. It writes a no-pass result without opening the OpenHex arena when neither qualifies. For a selected arm the script checks that the loaded model matches the bound checkpoint before play, records the resolved comparison and seals raw receipts and the paired verdict.

Reproduce the offline decision from the saved predictions and timing samples. Include the optional screen arguments once its verdict is sealed.

```sh
python scripts/verify_t13_graph.py \
  --declaration experiments/unified-t13-encoder-v1.json \
  --flat runs/unified-t13-flat-v1 --graph runs/unified-t13-graph-v1 \
  --offline runs/unified-t13-offline-v1 --latency runs/unified-t13-latency-v1.json \
  --screen-declaration experiments/unified-t13-openhex-dev-v1.json \
  --screen runs/unified-t13-openhex-dev-v1
```

## Sealed result, 2026-12-11

**NO_OFFLINE_PASS.** Both arms missed the value non-inferiority gate. The OpenHex comparison recorded no eligible candidate and played zero games, as declared. These runs establish held-out prediction quality and planner latency.

Both arms selected epoch 2 using the same 5,000 training-block validation games. The flat arm trained for 531 seconds and finished at 3.4737 validation loss. The graph arm trained for 539 seconds and finished at 3.0507. The held-out comparison used 498,597 value rows and 80,000 sampled policy decisions from 20,000 games. The paired bounds below are one-sided at 95%, clustered by game.

| Arm | Value AUC | Difference vs T12s | Lower bound | Top-4 recall | Planner p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat | .71557 | −.04763 | −.04951 | 84.60% | 9.94 ms |
| Graph | .73128 | −.03192 | −.03339 | 96.04% | 9.79 ms |

T12s had AUC .76320. The value gate required a difference lower bound above −.005. Graph improved top-four recall by **11.45 percentage points**, with a lower bound of **11.24 points**, clearing the +3 point threshold. The benchmark timed 1,282 recorded decisions per policy on Cython. P1+E+T ran at 6.50 ms p95, and both unified arms cleared the 2-second gate. Each unified arm ranked plans 150 times. Flat changed the incumbent first move 106 times and graph changed it 107 times.

| Phase | Labelled / sampled | Flat top-4 | Graph top-4 |
| --- | ---: | ---: | ---: |
| Setup settlement | 10,023 / 10,023 | 34.74% | 98.12% |
| Setup road | 9,977 / 9,977 | 100.00% | 100.00% |
| Roll | 6,156 / 6,156 | 100.00% | 100.00% |
| Actions | 41,069 / 44,482 | 89.41% | 93.73% |
| Trade response | 3,353 / 3,353 | 100.00% | 100.00% |
| Free roads | 793 / 793 | 68.98% | 92.18% |
| Discard | 2,218 / 2,218 | 99.82% | 99.41% |
| Steal | 1,435 / 1,435 | 100.00% | 100.00% |
| Robber | 1,563 / 1,563 | 57.97% | 87.65% |

The policy metric measures imitation of recorded finite legal actions. Open-ended trade offers account for 3,413 sampled action rows excluded from recall. Setup settlement drove much of the pooled improvement. The evaluated runtime delegates setup to the incumbent and uses the learned proposal head on deterministic plans during play.

Receipts are under `~/catan-rank/runs` on Ultra. The offline and latency producer is `13804e6`. The verifier recomputed the metrics and admission decision from the sealed prediction shards and timing samples.

| Receipt | SHA-256 |
| --- | --- |
| `unified-t13-offline-v1/DONE.json` | `5a220c601da0a4471297430b64ceb7385e7b88ae5534e54214ee3f2c8d626ce4` |
| `unified-t13-latency-v1.json` | `a28f187968d0516961d2cad09ad53f8b8af4a0602101aa465d0e6ceb18fc9183` |
| `unified-t13-openhex-dev-v1/verdict.json` | `5b5ff2cfd1f25865923028fd49e4742f8d17ccb2e4bcd0aa3aa4a0f2e08937c2` |
