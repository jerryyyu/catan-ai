# Graph encoder for the unified net

Extend the unified transformer (#77) from 24 board tokens to a graph of the board's own elements, so that actions,
which live on vertices, edges and hexes, get their own tokens and a per-node policy readout. Jerry asked for this on
2026-12-10 as an extension of the unified net.

- **Why.** T9's tile transformer has 24 tokens (19 tiles, 4 players, 1 global) with full attention. Settlement spots
  (54 vertices) and roads (72 edges) exist only inside tile features. The OpenHex leaders all read the board as a graph:
  - daddy-o-0.8 (#1, about 1798) is IS-MCTS over a self-play graph network;
  - HexN (#5) has heterogeneous hex/vertex/edge nodes with a per-node policy;
  - catanrl-v2 uses graph nets.

  Search (lane D) needs a policy prior over legal actions, and a per-node readout gives that directly.
- **Tokens.** 19 hex, 54 vertex, 72 edge, 4 player (seat-relative) and 1 global token, about 150 in all.
  - Vertex tokens carry owner, building, port and production pips.
  - Edge tokens carry owner and road-graph features.
  - Hex tokens carry resource, number and robber.
  - Player tokens carry public counts and the belief-head estimate of hidden hands, never the true hidden hands.
- **Attention.** Each layer adds a learned bias per relation (hex–vertex, vertex–edge, vertex–vertex distance 1 and 2,
  same-owner) to full attention. Two layers are restricted to adjacency for locality; the rest stay global, so
  whole-board reasoning such as the longest road and the race to a spot survives.
  - Symmetry: the 12 hex symmetries permute tokens, as T9's augmentation does today.
  - History: the unified event history attaches through the existing event stream.
- **Heads.**
  - Value: P(win) per seat from the global token.
  - Policy: logits on vertex tokens (settlement, city), edge tokens (road), hex tokens (robber), plus small heads for end
    turn, development cards, bank trades and trade offers. The legal-action mask comes from the engine.
- **Cost.** About 6× the tokens means roughly 40× T9's attention compute at width 128: milliseconds per position on
  CPU and cheap when batched in search. Measure serving p95 before any gameplay use.
- **Cheapest tests, offline first.** Bars are fixed in a predeclaration before training.
  1. **G1 value:** train on the same T10+T11 rows as T12 (#96) and judge on the T11 test split. Compare AUC against T9
     and the selected T12 arm, using T12's game-clustered bootstrap.
  2. **G1 policy:** top-1 agreement with daddy-o-0.8/0.9 on held-out OpenHex replay decisions. This doubles as lane B's
     clone (the converter in #102 provides the states).
  3. **Gameplay:** only after (1) passes, as the net inside search (lane D), on the OpenHex arena (#101) against T9.
- **Ownership.** This extends the unified encoder (Codex lane, #84/#85, Stage 2a). The policy-head data and the
  daddy-o clone come from Claude's lane B, and placement (#91) moves onto the vertex readout. T9 serving stays frozen.
