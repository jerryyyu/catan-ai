# Multi-turn planning for the served planner

Status: design, first prototype (`src/catan_ai/multiturn_planner.py`, policy `planner_hybrid_158k_d12_l2`) and a
predeclared DEV screen (`experiments/multiturn-v1-dev.json`, status `predeclared`). Owner decision 2026-12-14:
this is the main project toward #1 on the OpenHex 4p ladder. Nothing here is served.

**Headline (§1.3): the horizon diagnosis did not support the hypothesis.** At the reviewed situation (a dev buy
one card short of a city), Release 14's net prefers buying, and forked playouts agree: saving loses by 6.1 pp
(seed-clustered SE 1.8). The cheap prototype is built and fits the latency budget easily. Its most frequent change,
though, is buy → end turn, the direction the forks say loses on average. §4 recommends what to do instead.

## 1. The horizon diagnosis

### How Release 14 ends a turn

Release 14 (`planner_hybrid_158k_d12`) picks the actions-phase move by scoring whole plans for the current turn:

- `OpenHexTunedPlanner._openhex_sequences` proposes "end now" (`[]`), the served 128-node beam's best plan per
  first move (K = 4), every single road, the hybrid policy's beam continuations (`joint_union`, width 4, depth 5)
  and, with D1+D2, purchase and dev-card plans (`devcard_planner`).
- `_score_sequences` replays each plan on the card-counted world and scores its afterstate with the T12s value net
  (`value_tiles_va_t12s`). A purchase is averaged over the deck prior.
- `_pick` adds the road-race bias, `RankedPlanner._argmax` subtracts the policy-prior penalty (≤ .15 logit), and
  the top plan's first action is played. The next action re-plans.

`[]` is scored as the **current** world: our turn, actions phase, same turn counter. Nothing models what happens
after `end_turn`: three opponent rolls that pay us too, the 7 risk on a big hand, our own next roll, and what that
hand will then buy. The net has to price all of that from the hand vector alone. Search ends at `end_turn` and
nothing re-prices the saved hand.

### What the value net sees and was trained on

The encoder has the board, pips, buildings, our exact hand, opponents' estimated hands, dev cards, awards and the
turn counter. It has no explicit "cards until a city" or production-rate features. The net could learn them, but
its end-of-turn training rows come only from positions where the data policy found nothing worth building. Earlier
audits on board #1 found every value net ranks city above end-turn about 92% of the time, while playouts prefer
the city only 56% of the time. Two repairs failed: turn-start rows (value-arms S1: bias .77, but pick quality
dropped, DEV self −5.4 pp) and counterfactual end-now forks (S2 `endnow_data.py`: .872, offline FAIL). No receipt
had measured whether T12s prices a *saved* hand correctly. §1.3 measures it.

### 1.3 Offline measurement (`scripts/multiturn_horizon.py`, `runs/multiturn-horizon-v1.json`)

Setup:
- 64 seeded native self-play games of Release 14 (all four seats, Cython, seeds 16710000+64, 18 min on 4 Mini
  workers, 0 truncated).
- A decision qualifies when the acting seat can buy a dev card, cannot afford a city, is exactly one card short of
  one, and has a settlement to upgrade. Up to 4 per game, one per seat-turn, each kept with p = .5. That gives
  163 decisions on 59 boards.
- At each decision:
  - Release 14's own logits for [end now] vs [buy].
  - The two-turn lookahead's logits for the same two plans (48 shared outcomes).
  - Forked playouts: 6 per arm, save = `end_turn` now, buy = buy then Release 14 continues. Every seat plays
    Release 14, and the two arms share the dice stream and deck order.

| slice | n | save − buy win rate (forks) | net prefers buy | lookahead prefers buy |
|---|---|---|---|---|
| all near-city decisions | 163 | **−5.7 pp ± 1.7** (clustered −6.1 ± 1.8) | 148 | 136 |
| P(city next turn if we save) ≥ .5 | 89 | −6.4 pp ± 2.4 | 84 | 74 |
| … where Release 14 actually bought | 46 | **−10.5 pp ± 3.1** | | |
| all, where Release 14 bought | 96 | −8.2 pp ± 2.3 | | |
| net buy, lookahead save | 19 | +0.9 pp ± 4.5 | | |
| both prefer buy | 129 | −7.0 pp ± 1.9 | | |

Per-decision discrimination is weak for both evaluators:
- Sign agreement with the fork outcome is .61 for the net and .64 for the lookahead (.65 and .65 when
  P(city) ≥ .5).
- Correlation of the score margin with the fork difference is .08 for the net and .14 for the lookahead.

Reading:

1. **The flagged habit is not a horizon error.** Saving one card short of a city had a 61% chance of a city at our
   next turn on these boards. Even so, buying won more often under Release 14 continuation play, and by most where
   Release 14 actually bought (−10.5 pp for saving). The net's preference for buying is consistent with outcomes on
   average. This matches Codex's arena review: near-city dev buys appear in 6/16 losses and 6/8 wins.
2. The lookahead agrees with the net at 129 of 163 decisions. Where it disagrees (19 decisions), saving was
   +0.9 ± 4.5 pp against −7.0 elsewhere. That is the right direction but about 1.6 SE, too weak to act on.
3. Under this design's stop rule, this is the "the net already prices saving" outcome. The leading
   hypothesis (Release 14 cannot value saving for next turn) is not the source of the loss gap at this decision
   type.

Limits:
- Forks continue with Release 14 for every seat. The comparison holds under our own continuation play, not
  catanrl's.
- Save is "end now", so it gives up any other action this turn. That makes it a lower bound on saving where
  Release 14 traded or built instead of buying; the 96 "Release 14 bought" rows are the clean comparison.
- Six forks per arm make each row noisy. The aggregates are seed-clustered.
- Native engine only. OpenHex card counting is not exercised.

## 2. Candidate approaches

Budget: OpenHex allows 2 s per move. Release 14 uses p50 ≈ 1 ms and p99 ≈ 40 ms natively (most decisions are
forced). The arena gate is p95 ≤ 2 s. The design target is p99 < 1 s, leaving room for the bridge.

| | approach | cost per searched decision | what failed before, and how this differs | risks |
|---|---|---|---|---|
| a | **Two-turn expectimax** over the next 4 rolls (3 opponents + ours), opponents pass, our best next-turn plan by the T12s net | 4 plans × 24 outcomes × ≤12 next plans ≈ 1–2k encodes; measured p99 386 ms | `planner_finish_next` (next-turn chance search, ≥8 points only): +1.6–2.0 pp, FAIL at a +5 pp bar. PUCT failed with served-bot opponents and 93% of time in opponent simulation. Here opponents cost nothing and only this turn's top plans are re-scored. | Pass opponents are optimistic for hoarding: no competition for spots or longest road, and no robber. Its leaves are the same net, with the same city-over-end bias. §1.3 shows little extra discrimination. |
| b | **"Save for X" macro-plans**: score [end turn] as P(X affordable next turn) × V(after X) + (1−P) × V(hold) | ≈ (a) restricted to one target; < 100 ms | New. It amounts to (a) with a hand-picked next plan. | Adds a hand-built target set, and inherits the same leaf. §1.3 gives no evidence that the saved hand is mispriced. |
| c | **Deeper MCTS** with value-net leaves and opponent models (catanrl-like greedy, or the hybrid policy) | 1–2 s per decision; opponent simulation dominates | PUCT (`puct-screen`): −0.9 / −4.1 / −9.3 pp, worst against served opponents. Deeper search over a biased leaf amplified the bias. | Needs a better leaf or an opponent model that matches the field (catanrl) before depth pays. Highest latency. |
| d | **Search-then-distill** (expert iteration, S0 recorder): train the value/policy on search scores, iterate | Offline compute; serving cost unchanged | The hard-label distillation never distilled search: scores were discarded and the student alone won 10.6%. S0 now saves soft scores; S0 bulk is declared, not run. | Slow loop. Only as good as the search it distills, so it needs a search that measurably beats the leaf first. |

Ranking by cost against expected gain: (a) is cheapest to test and was built (§3). (b) is subsumed by (a). (c) is
the most expensive and has the worst record. (d) is the long-run path but needs a teacher that beats one-ply. The
diagnosis says (a)'s premise is weak at the reviewed decision type (§4).

## 3. The prototype (built): `MultiTurnMixin`, switch `L`

`src/catan_ai/multiturn_planner.py` composes in front of Release 14 (`devcard_planner.compose(ServingPlanner,
'D1+D2')`, same pins and weights). It makes no pinned-file edits. The only other changes are the `bots.MULTITURN`
registration, the `decide_counted.make_mt_seat` factory (mirrors `make_r14_seat`), and the routine
`planner_parameter.json` rebind. How it works:

1. It takes Release 14's own scored plan list (plain values, plus the road bias and prior penalty as Release 14
   applies them).
2. It re-scores the top 4 plans, always including end-now and Release 14's pick. Dev-play and steal plans are
   left to D2.
3. Each plan is scored as the logit of the mean, over 24 shared outcomes, of the best next-turn win probability.
4. The result is re-added to Release 14's additive terms. The release pick is replaced only by a margin above
   .05 logit.

Outcomes are seeded by the public decision key, not `self.rng`, and the budget is a count, not a clock. Both keep
traces deterministic, which the float32 qualification needs.

Tests (`tests/test_multiturn_planner.py`, 16 tests, all pass under `cython_run.py`):
- production matches the engine roll;
- 7-discard;
- outcomes are shared and leave the RNG untouched;
- **lookahead off = Release 14 move for move** (2 native games);
- lookahead on is legal, deterministic and inside its budget;
- the information boundary: hidden hands and deck order change nothing;
- the seat with counting off = `ours:` seat;
- the seat with `MT_POLICY` = Release 14 equals the Release 14 seat (arena, every submitted action);
- strict counting;
- the declaration's gate, power and seeds.

Offline probe (`runs/multiturn-probe-v1.json`): 16 native games, lookahead seat vs 3× Release 14, Cython, Mini
×4.

| measure | value |
|---|---|
| decisions | 1584 (816 actions-phase; the lookahead ran at 270) |
| changed vs Release 14 | 32 = 2.0% of all decisions, 3.9% of actions-phase, 11.9% of looked-ahead |
| most common changes | buy → end turn 9; bank trade → other trade 8; end turn → bank trade 5; end turn → road 3 |
| latency | p50 1.0 ms, p95 253 ms, p99 **386 ms**, max 531 ms |

Screen (`experiments/multiturn-v1-dev.json`, predeclared, not launched):
- Candidate `make_mt_seat` vs the Release 14 seat on the same seeds, two fields.
- F-crl is gated: point ≥ +1.5 pp, LCB > 0, one-sided α .05. F-prod is reported.
- Power: 1024 seeds give .962 at +3 pp, .882 at +2.5 pp, and .5 at the bar.
- Seeds 16700000+1024 (×4 rotations to 16704095), qualification 16704096+8. All are free on 397 remote refs,
  including `claude/d3-card-trade`.

## 4. Recommendation

Do **not** spend the next arena slot on L2 as designed. The reviewed habit (dev buy one card short of a city)
wins under our own continuation play. L2 mostly agrees with the net, and its most frequent override (buy → end
turn) is the losing direction on average. If the owner wants the hypothesis tested in the arena anyway, the
declaration is complete; flip `status` after Codex review.

Instead, in order:

1. **Run the same fork measurement on the other flagged habits before building search for them**: idle hoards
   (end turn holding 6+ cards with a legal build), skipped affordable cities, and passed longest-road claims. Use
   catanrl as the continuation policy for the opponents. `scripts/multiturn_horizon.py` generalizes with a
   different `near_city` predicate and arm pair, at about 20 min per 64 games on 4 Mini workers. Codex's lead
   (roads where catanrl ends its turn, +3.2 pp post hoc) is the best-supported candidate. Fork it explicitly:
   [road] vs [end] at R14 road decisions.
2. **Treat per-decision discrimination as the real defect**, not the horizon: score margins correlate .08–.14
   with fork outcomes. That points at (d) with fork labels: S0 soft scores plus fork-labelled save-vs-spend rows as
   a value fine-tune target. Gate it offline on held-out fork agreement before any arena game.
3. Revisit multi-turn search (a or c) only with a leaf that beats the T12s net on fork agreement, and with
   opponents modelled as the field plays (catanrl), not as passing. The PUCT and finish-next records say depth
   over the same leaf does not pay.
