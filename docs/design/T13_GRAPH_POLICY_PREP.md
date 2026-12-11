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
