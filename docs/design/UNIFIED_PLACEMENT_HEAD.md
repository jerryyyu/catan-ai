# Placement head on the unified encoder

Move setup placement into the unified transformer: a head on the shared-history encoder scores each legal setup
settlement by the value of its afterstate, replacing P1's separate placement net. Jerry asked for this on 2026-12-10,
after P1 passed DEV on both tables (self +4.9 points over 1,600 pairs; JSettlers 539 vs 481 of 1,024).

- **Why placement first.** The unified readout lost to T9 in the actions phase (−12.6 points on the self table,
  [#84](https://github.com/jerryyyu/catan-ai/pull/84)), and the outcome-pretrained checkpoint also lost (−8.85 points,
  [#85](https://github.com/jerryyyu/catan-ai/pull/85)). Setup is the phase where the encoder needs only board geometry,
  piece positions and seat order, and where P1 shows a measured gain over T9. It is the cheapest place for the unified
  model to earn a role in the served bot, and the result attributes cleanly because everything after the first roll
  stays T9.
- **Representation.** Encode the setup position once with the #84/#85 encoder (observation plus at most 8 placement
  events), then score each candidate afterstate with a small readout, the same encode-once, score-many pattern as the
  candidate readout. Seat order and `setup_index` are inputs. Roads keep the current rule in the first version.
- **Data.** P1's corpora: setup rows and setup forks (`scripts/setup_data.py`, `experiments/placement-value.json`),
  plus the setup positions of the T10 and T11 self-play games as extra outcome rows. Split by game. Exclude the seeds of
  `placement-test-served`, P1 DEV and P1 held-out, and check new blocks with `scripts/check_seed_blocks.py`.
- **Training.** Start from the #85 outcome-pretrained encoder. Train the head with a per-afterstate win loss and a
  within-decision ranking loss on fork outcomes. Predeclare one ablation: encoder frozen against fine-tuned.
- **Offline gate.** Use P1's placement metric on `experiments/placement-test-served.json` (400 decisions, 50 games,
  8 playouts per candidate), paired per decision against P1: the playout win rate of the head's top candidate minus
  P1's top candidate. Bootstrap the 5th-percentile lower bound by game and compare it with a non-inferiority margin.
  Fix the margin and the decision latency budget in the predeclaration, before training.
- **Gameplay.** `planner_pv2_tiles_va_uplace` is T9 with setup settlements chosen by the head. DEV runs against the
  placement reference (P1 if its held-out passes, otherwise T9) on the self and JSettlers tables, both under the
  2026-11-10 evaluation policy. Declare the non-inferiority margin, the power and the seeds before any game.
- **Afterwards.** A pass makes the unified model the placement owner. The same head pattern then extends to setup
  roads and to the robber, where the opponent-reply ([#83](https://github.com/jerryyyu/catan-ai/pull/83)) and belief
  ([#82](https://github.com/jerryyyu/catan-ai/pull/82)) heads share the encoder.

This draft defines an implementation lane for #77. It reads the #84/#85 encoder modules and does not edit them.
T9 serving, P1, and the running T11 producer stay frozen.
