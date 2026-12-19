# GoodSettler-imitation plan prior v1 (out-of-loop, 2026-12-19)

Question: can a plan-ranking head trained to imitate GoodSettler's choices, on our own planner's candidate menu,
serve as (or blend into) the search prior and push us toward GS's faster expansion? Data: the sealed r19-500k
Mini root only (read-only), no new data generation. Code: `scripts/gs_imitation.py`, tests
`tests/test_gs_imitation.py`.

## Data and the match rate

GS-seat `actions` decisions (rolled, main phase) of every game with a GS seat (gs3, mix_gs2, mix_crl2 lineups) in
`test-0000` and `train-0000..0003`, replayed in the arena's own `LocalTable(seed)`; our record seat (t16v3, the
producer's planner, strict `CountedBridge`) decided from the GS chair on GS's filtered state and filtered event
stream with the search recorder plus a full-menu wide-beam teacher on every decision.

| | count |
|---|---|
| games replayed (refused: table diverged from the log, fail closed) | 2,458 (42) |
| GS `actions` decisions | 252,970 |
| no ranked pick (single legal move, forced settlement, etc.) | 118,283 |
| ranked picks recorded | 134,687 |
| GS's move is a player-trade action (no plan menu entry by design) | 15,486 (11.5%) |
| GS's first move is in our searched plan set | 118,834 |
| GS's first move only in the full legal menu (beam never proposed it) | 367 |
| GS's move not in the allowed menu | 0 |

**Match rate: 99.7% of GS's non-trade first moves are in our searched candidate set** (88.2% of all ranked
picks; the rest are player trades). The full-turn plan matches a searched plan on 76.6% of searched decisions
(test shard). Our menu already contains GS's plans; the gap is ranking, not menu coverage. Our search's own pick
agrees with GS's first move on 68.2% of those decisions (test shard records).

## Heads (frozen c01v trunk `e9e49933…`, `search_head.make_head`, 80 epochs, lr 3e-3, batch 512)

Recipe fixed from a one-shard pilot on its own validation games (`pilot-eval-train0000.json` is the pilot's test
read, reported for completeness). Train: train-0000..0003 (76,822 train + 8,534 validation decisions after menu drops; 10% of games held
out for epoch selection). Arms: `hard` (one-hot on GS's first-move group), `blend50` (0.5 one-hot + 0.5
softmax(raw / 0.03) of our search), `search003` (pure search soft targets at T = 0.03 on the same GS states: the
matched search-head control). Weights stay local (sha256 in the train receipts).

## Offline evaluation (held-out test-0000 games)

GS turns, 21,556 decisions, 491 games, scored over searched plans only (as the search-head gate):

| scorer | top-1 = GS |
|---|---|
| **gs_head (hard)** | **70.6%** |
| blend50 | 65.8% |
| u158 prior | 66.0% |
| our search's choice | 65.2% |
| search003 (T=0.03 head, same data) | 58.2% |
| c01p search head (T=1, loop cycle 1) | 39.4% |

gs_head − u158: +4.6 pp (game-clustered 95% CI +3.9 .. +5.3). gs_head − search: +5.4 pp (+4.6 .. +6.1).

By GS's move type (gs_head / u158 / search): road 46.6 / 47.3 / 52.0 (n 4,295); city 77.2 / 80.4 / 78.6;
dev buy 94.1 / 93.5 / 89.0; dev play 53.9 / 30.9 / 48.6; bank trade 54.6 / 44.6 / 58.5; end turn 80.0 / 73.6 / 57.8;
settlement 42.9 / 59.5 / 2.4 (n 84). The gain is end-turn, dev-play and bank-trade timing. **On GS's road
decisions the imitation head is no better than u158 and worse than our search.**

Our seat (test-0000, first 300 games, 21,726 recorded decisions): top-1 is an expansion move (road / settlement)
for u158 13.7%, search 13.3%, gs_head 11.6%, blend50 13.2%, search003 15.7%. **gs_head ranks expansion higher
than u158 on −2.1 pp of decisions (CI −2.8 .. −1.4): it expands less, not more.** It flips u158's top-1 on 32% of
decisions; largest flips: end_turn→dev_play 1,056, road→end_turn 904, dev_play→end_turn 805, road→road 565,
end_turn→road 489, end_turn→bank_trade 481.

## Verdict

Not promising as an expansion prior; no export. GS's choices are mostly already in our menu (99.7%), and an
afterstate-only head imitates GS modestly better than u158 overall (+4.6 pp) but not on roads, and moves our seat
away from roads. The expansion gap does not show up as a first-move ranking difference the frozen-trunk head can
learn. Next places to look: the unrecorded decisions (forced settlement and other non-ranked paths: GS builds a
road on 5,859 of them, ours agrees on 752) and multi-turn plan value rather than first-move choice.

## Receipts

`extract.json` (per-shard counts, sha256 of every output, refused games with reasons, source revision 22ae8f9),
`train-*.json`, `eval.json`, `pilot-eval-train0000.json`. Local artifacts: `~/catan-rank/runs/gs-imitation-v1/` on
the Mini.
