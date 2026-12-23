# AI policies and benchmarks

Last reconciled: **2026-12-12**.

**Served default for solo play** is `planner_hybrid_158k` (row 13, owner promotion).
It uses the #229 checkpoint with the #283 ranked T12s planner. If the joint export
cannot be verified, the API tries `planner_hybrid_205` with the original #185 weights,
then `planner_pv2_tiles_va_p1_oh_et_t12s` (row 12). When T12s is unavailable the chain continues with
`planner_pv2_tiles_va_p1_oh_et` (row 11, trace `b0c67c49…`, when the local t12s weights are missing or unverified),
then `planner_pv2_tiles_va_p1` (row 10,
trace `47d11f55…`, when the pinned trade-acceptance table is missing or changed), then `planner_pv2_tiles_va_t9` (row 9, trace `6eae37ea…` at its serving source; `f1226037…` on source since #99, which
changed one discard choice in those 16 games), then `planner_pv2_tiles` (row 8, trace `c7d07a76…`), then
`planner_offer_accept` (row 7), then Tactical. Every production release is logged in
[Production releases](#production-releases) below.

## Production releases

One row per change to the served solo default, newest first. Add the row in the same PR that changes
`SERVED_POLICY` (`src/catan_ai/api.py`), with the evidence the promotion rests on and its receipts; a later
rollback or fallback event gets its own row. Detail per release: the ladder in [POLICIES.md](POLICIES.md).

| # | served from | policy | what changed | evidence the release rests on | PR | trace |
|---|---|---|---|---|---|---|
| 12 | 2026-12-11 | `planner_pv2_tiles_va_p1_oh_et_t12s` | row 11 with only its actions-phase value net replaced by the T12 arm t12s (4-layer tiles net, experiments/value-t12.json), released as `value_tiles_va_t12s` (pt 570f2b3d…, npz ce4d40a8…, byte-identical to the DEV export; `RELEASE_NPZ['t12s']`). Setup net, E/T constants and trade table unchanged | **Owner promotion (Jerry 2026-12-11: "Yes let's mark as default based on the 2.7 lift") on a lift whose predeclared gate was missed, with no held-out confirmation.** OpenHex arena DEV vs three row-11 copies (experiments/openhex-p1et-t12-dev.json): 266/960 vs row 11's 240/960, **+2.71 pp** (one-sided LB +0.05 pp); the gate needed point ≥ +3 pp and LB > 0, so it **FAILED** on the point bar. 240 seeds × 4 rotations, 0 truncated, crashed, unhealthy or rejected games, p95 11.5 ms (Cython). T12 self screen before it: t12s on T9 vs 3×T9 +1.56 pp, LB +0.06 pp at alpha .05/3 (#122). Receipts (local `catan-receipts/openhex-p1et-t12-dev-v1/`): f1-p1et-t12 3044673a…, f1-p1et 0ad64e3c…, summary 380bdd25… | #120 (DEV), #122 (T12 arms), #125 (DEV launch + result), this PR (serving) | `8cbf601d…` |
| 24 | approved 2026-12-23 as Release 24 (Release 23 plus look-ahead); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | row 23's planner with look-ahead in front of its plan search, behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r24`, opt-in) | row 23 with its close whole-turn plans played on to the end of our next turn, 64 times each, by a small self-play network in all four seats, and judged by the plan net c02v (`scripts/lookahead.py`; playout network 709e92ca…, local; library built on the host from `native/lookahead`) | **Screen PASS** (experiments/r23-lookahead-gs.json, #670; 8,704 fresh seeds 36000000+ × 4 rotations per arm, 69,632 games): Release 24 vs Release 23 at the 3× accel GoodSettler table **+0.70 pp** (21.48% vs 20.78%, LCB +0.25; bar LCB > 0 at one-sided α .05, one gate); p95 107 ms (float32), 0 rejected actions. Owner promotion (Jerry 2026-12-23, after the verdict). See [Release 24](#release-24) | #670, this PR | Release 24 seat f64 = f32 on 8 native games (36034816+8, strict): `4631f1ac…` |
| 23 | approved 2026-12-23 ET as Release 23 (Release 22 plus a second value net); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with two value nets, c02v and c02m, and the five arm C rules behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r23`, opt-in) | row 22 with three decisions given to a second net, the turn net c02m (npz 1591cc83…, local; pinned with c02v in `scripts/two_nets.PAIR`): our trade offers, answers to offers, and the robber after a 7 with its victim | **Screen PASS** (experiments/r23-two-nets-gs.json, #663; 10,240 fresh seeds 33050000+ × 4 rotations per arm, 122,880 games): Release 23 vs Release 22 at the 3× accel GoodSettler table **+1.36 pp** (20.47% vs 19.11%, LCB +0.86; bar LCB > 0 at one-sided α .025, two gates); p95 34.7 ms (float32), 0 rejected actions. Owner promotion (Jerry, after the verdict). See [Release 23](#release-23) | #663, this PR | Release 23 seat f64 = f32 on 8 native games (33090960+8, strict): `ae7c2e62…` |
| 22 | approved 2026-12-22 as Release 22 (Release 21 on the encoder-v3 value net c02v); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the c02v value net and the five arm C rules behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r22`, opt-in) | row 21 with only its value net replaced: the local c02v export (`scripts/value_swap_seat.PINS_V3`, npz 22a49b7c…; c01vm trained one more epoch with the Release 20 games added) at every value-net use | **Confirmation PASS** (experiments/c02v-gs-confirm.json, #639; 7,872 fresh seeds 27000000+ × 4 rotations per matchup, 62,976 games): Release 22 vs Release 21 at the 3× accel GoodSettler table **+0.77 pp** (18.57% vs 17.80%, LCB +0.30; bar LCB > 0 at one-sided α .05); p95 34.6 ms (float32), 0 rejected actions. Owner promotion (Jerry 2026-12-22, after the verdict). See [Release 22](#release-22) | #639, this PR | Release 22 seat f64 = f32 on 8 native games (27031488+8, strict) |
| 21 | approved 2026-12-21 as Release 21 (Release 20 + arm C of the combo screen); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the c01vm value net and the five `scripts/r20_closer_dc.py` arm C rules behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r21`, opt-in) | row 20 plus: an exact own-turn win search at 7+ true points (`closer`), no trades with a public leader (`denial`), expected development cards in opponent-perspective value rows (`belief`), no own offers at 8+ public points (`stop8`) and value-net discards (`dc`). No new weights | **Screen PASS** (experiments/combo-r20-gs.json, #636; 16,384 fresh seeds 25000000+ × 4 rotations per matchup): Release 21's seat vs Release 20 at the 3× accel GoodSettler table **+1.38 pp** (18.22% vs 16.85%, LCB +0.96; bar LCB > 0 at one-sided α .05/3); p95 33.4 ms (float32), 0 rejected actions. One DEV screen, no separate confirmation. Same screen: closer rules alone +0.86 pp (LCB +0.44, PASS), discards alone +0.55 pp (LCB +0.13, PASS), Release 20 without u158 −1.19 pp (LCB −1.51, FAIL). Owner promotion (Jerry 2026-12-21). See [Release 21](#release-21) | #635, #636, this PR | arm C f64 = f32 on 8 native games (25065536+8, strict) |
| 20 | approved 2026-12-19 as Release 20 (Release 19 on the encoder-v3 value net c01vm); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the c01vm encoder-v3 value net, value-net trade answers, value-net trade offers and value-net placement behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r20`, opt-in) | row 19 with only its value net replaced: the local c01vm export (`scripts/value_swap_seat.PINS_V3`, npz 4d53cac2…; warm-started from t16v3, one epoch on 59.4M cycle-1 rows with auxiliary final-VP-margin and finishing-rank heads, only the win head served) at every value-net use. Encoder, base planner, P1 placement net, trade answers and offers unchanged | **Confirmation PASS** (experiments/c01vm-gs-confirm.json, #630; 7,872 fresh seeds 24000000+ × 4 rotations per matchup, 62,976 games): Release 20 vs Release 19 at the 3× accel GoodSettler table **+0.81 pp** (16.92% vs 16.11%, LCB +0.35; bar point > 0 and LCB > 0 at one-sided α .05, no +1 pp point bar by Jerry's 2026-12-19 decision); p95 30.4 ms, 0 rejected actions. **Disclosed earlier screens:** #628 `vt3-gs-dev` +0.71 pp, LCB −0.47 at α .05/3, **FAIL** on its +1.0 pp bar (stands); #624 `c01v-gs-dev` (c01v, same data without the aux heads) −0.81 pp, FAIL. Owner promotion (Jerry 2026-12-19: "Let's promote and update documentation"). See [Release 20](#release-20) | #625, #628, #630, this PR | c01vm fast seat f64 = f32 on 8 native games (24031488+8, strict) |
| 19 | approved 2026-12-16 as Release 19 (Release 18 on the encoder-v3 value net t16v3); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the t16v3 encoder-v3 value net, value-net trade answers, value-net trade offers and value-net placement behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r19`, opt-in) | row 18 with only its value net replaced: the local t16v3 export (`scripts/value_swap_seat.PINS_V3`, npz eaee89eb…) served on 1,797-wide encoder-v3 rows with each decision's public context (`scripts/tiles_value_v3.bind_planner`) at every value-net use: plan scoring, trade answers, trade offers and the value-placement end-of-setup scores. The P1 placement net is unchanged | **Held-out PASS** (experiments/v3-heldout-r18.json, #518; 2,752 fresh seeds 18800000+ × 4 rotations per matchup): Release 19 vs Release 18, vs 3× catanrl-greedy (the gate) **+2.67 pp** (31.70% vs 29.02%, LB +1.72; bar point ≥ +1.0, LB > 0); vs 3× Release 18 (reported) +2.73 pp (27.73% vs 25.00%, LB +1.94). DEV first (experiments/v3-on-vpto-dev.json, #484, +2.36 pp, LB +1.31). Offline: t16v3 AUC +0.0015 to +0.0021 over the matched v2 arm (#461); calibration (ECE) is worse, a separate claim. Owner promotion (Jerry 2026-12-16: "Yes let's promote encoder v3"). See [Release 19](#release-19) | #461, #484, #518, this PR | t16v3 `f3a2cc64…` (8 native games, see below) |
| 18 | approved 2026-12-16 as Release 18 (bundle of R16-VP and value-net trade offers); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the t15c value net, value-net trade answers, value-net trade offers and value-net placement behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r18`, opt-in) | row 16-VP with only its own trade offers changed: `scripts/value_heuristics_r16.ValueHeuristicMixin` (arm `to`) ranks and filters the served offer shapes by t15c gain (offer iff our gain > 0 and the recipient's gain ≤ ours); generator, 3-per-turn cap and timing are Release 16's. Setup is row 16-VP's, every other decision row 16's | **Stacking check PASS** (experiments/vp-to-stack.json, #476; 2,304 fresh seeds 18400000+ × 4 rotations per matchup): Release 18 vs R16-VP, vs 3× catanrl-greedy (the gate) **+1.90 pp** (28.30% vs 26.40%, LB +0.90; bar point ≥ +0.5, LB > −0.5); vs 3× R16-VP (reported) +1.67 pp (26.67% vs 25.00%, LB +0.81). Each part passed its own held-out vs Release 16 first: value placement (#469, +3.64 pp, LB +2.69) and trade offers (#470 `r17-heldout`, +1.29 pp, LB +0.44). Owner approval in advance (Jerry 2026-12-16: "Let's wait for bundle", ship it if the stacking check passes). See [Release 18](#release-18) | #466, #469, #470, #476, this PR | R18 admission `9d2eeb3c…` (8 native games, see below) |
| 16-VP | promoted 2026-12-16 as R16-VP (final release number is Jerry's call); not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the t15c value net, value-net trade answers and value-net placement behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r16vp`, opt-in) | row 16 with only its four setup decisions changed: `scripts/value_placement.ValuePlacementMixin` plays out the rest of setup from each candidate settlement or road (P1 shortlist K 8, N 6 rollouts, P1 opponent model at tau 0.2 over M 12) and picks the best end-of-setup t15c value; every decision after setup is row 16's. The P1 placement net is a frozen component (shortlist and rollout opponent model), unchanged | **Held-out PASS** (experiments/vplace-heldout-r16.json, #469; 2,560 fresh seeds 18100000+ × 4 rotations per matchup): vs 3× catanrl-greedy (the gate) **+3.64 pp** (26.18% vs 22.54%, LB +2.69; bar point ≥ +1.0, LB > 0); vs 3× Release 16 (reported) +1.65 pp (26.65% vs 25.00%, LB +0.84). DEV vs Release 16 first (experiments/value-placement-r16-dev.json, #469, +3.67 pp, LB +3.12). Owner promotion (Jerry: "If value net placement is good, I want to ship it"). See [R16-VP](#r16-vp) | #469, this PR | R16-VP `afee617c…` (8 native games, see below) |
| 16 | promoted 2026-12-15; not yet on the ladder (no OpenHex upload: the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the t15c value net and value-net trade answers behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r16`, opt-in) | row 15 with only its answers to opponents' trade offers changed: `scripts/trade_answers_r15.TradeAnswerMixin` (arm `value`) scores accept vs decline with t15c from our seat and the proposer's on the counted world; every other decision is row 15's | **Held-out PASS** (experiments/r16-heldout.json, #463; 2,112 fresh seeds 17400000+ × 4 rotations per matchup): vs 3× catanrl-greedy (the gate) **+1.72 pp** (23.91% vs 22.19%, LB +0.82; bar point ≥ +1.5, LB > 0); vs 3× Release 15 (reported) +2.94 pp (27.94% vs 25.00%, LB +2.04). The value arm passed DEV vs Release 15 first (#460, +1.27 pp, LB +0.54; the rule arm failed and is not carried). Owner promotion (Jerry approved promoting R16 if its held-out passed). See [Release 16](#release-16) | #460, #463, this PR | R16 `231a5a94…` (8 native games, see below) |
| 15 | promoted 2026-12-14; not yet on the ladder (its OpenHex bot is pending Jerry's go-ahead; the default ladder seat stays row 14, solo default stays row 13) | `planner_hybrid_158k_d12` with the t15c value net behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r15`, opt-in) | row 14 with only its actions-phase tiles value net (T12s) replaced by the pinned local t15c export (`scripts/value_swap_seat.PINS`, npz e4781540…) | **Held-out PASS** (experiments/r15-heldout.json, #449; 2,112 fresh seeds 16500000+ × 4 rotations per matchup): vs 3× catanrl-greedy (the gate) **+3.82 pp** (22.46% vs 18.63%, LB +2.92); vs 3× Release 14 (reported) +2.76 pp (27.76% vs 25.00%, LB +1.86). t15c passed DEV alone on Release 13 first (#446, +1.88 pp, LB +0.60). Owner promotion (Jerry 2026-12-14: "Yes let's promote release 15"). See [Release 15](#release-15) | #446, #449, this PR | R15 `4916e6fd…` (8 native games, see below) |
| 14 | 2026-12-14 (OpenHex ladder bot `catanai-r14`; solo default stays row 13) | `planner_hybrid_158k_d12` behind the non-strict `openhex-card-counting-v2` bridge (`scripts/openhex_daemon.py --release r14`) | row 13 (same u158 export, meta, picker and pins) plus D1+D2 development-card play (#335) and OpenHex card counting (#336) | **Held-out PASS** (experiments/r14-heldout.json, #444; 1,280 fresh seeds 16160000+ × 4 rotations per matchup): vs 3× Release 13 **+8.40 pp** (33.40% vs 25.00%, LB +7.03), vs 3× catanrl-greedy **+4.81 pp** (20.61% vs 15.80%, LB +3.42); each change passed DEV alone first. Owner promotion (Jerry 2026-12-14: "Yes promote it to prod"); no native transfer check (Jerry: the OpenHex ladder is enough). See [Release 14](#release-14) | #335, #336, #444, this PR | R14 `cd8fbe53…` (8 native games, see below) |
| 13 | 2026-12-12 | `planner_hybrid_158k` | #229 policy guides and reranks row 12 plans | Diagnostic #283 vs three Greedy opponents, +2.21 pp over T12s, missed +3 pp. Owner promotion. Later #294 DEV screen passed against three T12s opponents (+3.54 pp). No held-out confirmation. | #283, #294 | `aceb0d2d…` (one game, see below) |
| 11 | 2026-12-10 | `planner_pv2_tiles_va_p1_oh_et` | row 10 plus the OpenHex switches E (expansion: settlement sequences played unless an alternative is better by > 0.25 logits; road race bias) and T (trade offers weighted by the OpenHex acceptance table, `experiments/openhex-trade-acceptance.json`, pinned 55cee68d…); no clone accept head. Same weights as row 10 | **DEV only, no separate held-out confirmation; Jerry approved the promotion on it.** OpenHex arena DEV vs three row-10 copies (experiments/openhex-p1-et-dev.json): 300/960 vs row 10's 240/960, paired **+6.25 pp** (one-sided LCB +3.60 pp; bar point ≥ +3 pp, LCB > 0), 240 seeds 9720000+ × 4 rotations, 0 truncated, unhealthy or rejected games, p95 10.3 ms (Cython). Single switches reported: E +1.35 pp, T +1.88 pp. Earlier E+T+A on T9 vs 3×T9 +3.13 pp, LCB +0.22 pp (experiments/openhex-tuned-dev.json). Receipts (local `catan-receipts/openhex-p1-et-dev-v1/`): f1-p1-et 501684a3…, f1-p1 41ae3a76…, f1-p1-e d4d85e1c…, f1-p1-t e8de3b18…, summary 7aeda3ec… | #108 (switches), #115 (P1 composition, DEV), #118 (DEV launch), #119 (serving) | `b0c67c49…` |
| 10 | 2026-12-10 | `planner_pv2_tiles_va_p1` | row 9 with only its two setup settlements chosen by the P1 placement value net over afterstates (T9 plus setup rows) | held-out self table vs three T9 copies: **+4.79 pp** (one-sided seed LCB +3.12 pp; 512 fresh seeds = 2,048 paired games; 0 truncations; decision p95 12 ms); DEV self +4.94 pp (1,600 pairs), paired JSettlers +5.66 pp (539 vs 481 of 1,024, CI +1.8…+9.6). The held-out JSettlers table was withdrawn before any game (Jerry) | #70 (bot), #75, #90 (evaluation), this PR (serving) | `47d11f55…` |
| 9 | 2026-11-11 | `planner_pv2_tiles_va_t9` | value transformer retrained on original + on-policy self-play (T9) + buyfix purchase scoring | held-out vs row 8: self table **+.035** (seed LCB +.024, 896 seeds), paired seeded JSettlers **+.026** (LCB +.012, 5,120 games); DEV +.046 / +.027 | #67–#69, #73 (evaluation), this PR (serving) | `6eae37ea…` |
| 8 | 2026-11-09 | `planner_pv2_tiles` | PV search scored by the tile-token value transformer | held-out vs row 7: internal +.046 / +.040 / +.096; JSettlers re-test +.061 (LCB +.032) | #34, #45 | `c7d07a76…` |
| 7 | 2026-11-03 | `planner_offer_accept` | trade offers weighted by the recipient's public acceptance rate | held-out mixed-table PASS vs row 6 | #20, #23 | `9fd2805e…` |
| 6 | 2026-11-02 | `planner_offer_guard` | no offers to 8+ point seats; offers net of the recipient's gain | DEV point floor only (no own held-out) | #19 | — |
| 5 | 2026-11-01 | `planner_unified_offer` | one player trade offer per turn | held-out vs row 4 | #18 | — |
| 4 | 2026-11-01 | `planner_unified` | one shared position score for robber, steal, discard, dev-card and trade answers | held-out vs row 2 | #17 | — |
| 3 | 2026-11-01 | `planner_devfix` | development-card fixes | see POLICIES.md row 3 | #15 | — |
| 2 | 2026-11-01 | `planner_parameter` | bounded public-information planner with fitted economic weights | +.110 / +.227 vs Tactical | #9 | — |
| 1 | 2026-10-31 | `tactical` | rule-based baseline | — | initial | — |
| 0 | 2026-10-29 | `heuristic` | first baseline | — | — | — |

This file is the map of every AI this project plays with or against: what each one is, how it decides, and what
it measured. It complements, and does not replace:

- [POLICIES.md](POLICIES.md): the served-bot ladder and the ledger of ideas screened and not taken (add rows there).
- [CONTRACT.md](CONTRACT.md): current claims, external benchmarks and what is not claimed.
- [PLAN.md](PLAN.md): the standard comparison, bars and lanes.
- `runs/` receipts, indexed by [results/LADDER.md](results/LADDER.md).

Every number below names its receipt. Numbers are point estimates with 95% intervals unless stated. Comparisons
across different seeds or opponents are **descriptive**, not paired.

## How we measure

- **Internal tables (paired).** Each seed is played four times with the candidate rotated through every seat, and
  again with the control in the same seats and the same dice. Lift is candidate wins minus control wins per game
  ("extra wins per 100 games" is the same number ×100). Tables used through 2026-11-09: **tactical** (three
  Tactical), **mixed** (Builder, Tactical, Expander), **self** (three copies of `planner_offer_accept`, the bot
  served until 2026-11-08, not of the current control). From 2026-11-10 the heuristic tables are dropped; see
  "Evaluation policy" in [PLAN.md](PLAN.md).
- **External ladders.** One bot alone against three copies of an outside AI, rotated through all four seats; fair
  share is .25. **Retirement rule** (predeclared 2026-11-07): an outside AI is retired as a benchmark for a given
  bot once that bot's win share is ≥ .50 with the 95% lower bound > .40.
- **Gates are predeclared** with a power block (`check_design`) before any game; a failed bar is a result.
- **Metric note.** On past receipts, final-VP margin over the best opponent is about as sensitive as wins (t
  4.1 / 5.2 / 10.4 vs wins 4.1 / 4.8 / 11.1 on `pv2-tiles-precise-v1`); finishing rank and raw VP are weaker. Wins
  per paired round remain the decision metric; margin may be reported as a secondary.

## Our policies

Registry names are what `catan_ai.bots.make_policy` accepts. "Branch only" means the code lives on a branch, not
on `main`.

### Baselines and rule-based bots

| name | how it decides | role |
|---|---|---|
| `random` | Uniform over legal actions | Sanity baseline |
| `heuristic` | Original hand-written rules | Ladder row 0 |
| `builder`, `expander` | Fixed styles: Builder favours cities and cards, Expander favours roads and settlements; both refuse all trades | Mixed-table opponents |
| `tactical` | Plans this turn's builds after at most one bank trade; accepts any trade giving it at least as many cards | Ladder row 1; tactical-table opponent |
| `search_fast`, `search_sequence`, `search_alloc`, `mc_tactical`, `mc_mean` | Early Monte Carlo search variants | Historical |

### Fitted planners (the served lineage)

All share an economic value function with fitted weights (`checkpoints/planner_parameter.json`, bound to the exact
source hashes; a source change needs `scripts/bind_parameter_checkpoint.py --write`).

| name | adds | measured (see POLICIES.md for full rows) |
|---|---|---|
| `planner_parameter` | Fitted economic weights over the turn search | Row 2: +.110 / +.227 vs Tactical-era control (tactical / mixed) |
| `planner_unified` | Unified turn planner (builds, cards, robber, discards) | Row 4: +.112 / +.066 / +.023 held-out |
| `planner_unified_offer` | One priced trade offer per turn to the trailing player | Row 5: +.271 / +.115 / +.059 held-out |
| `planner_offer_guard` | Guards offers to seats near winning | Row 6 |
| **`planner_offer_accept`** | Weights offers by each recipient's public acceptance rate | **Row 7, served** (mixed +.068 held-out) |

### PV search (value network over the served bot's candidates)

The served search proposes "end the turn now" plus its top-4 build/trade sequences; a value network scores the
position each leads to (encoder v2: 1,324 public features from the chooser's view, opponents' hands only from
card counting; purchases averaged over the deck prior). Offers stay the served bot's; end-now runs the served
end-of-turn path. Everything else (setup, robber, discards, trade answers) is served.
PV bots load gitignored local weights (`checkpoints/*.npz`, pinned by sha in the committed `*.meta.json`); without
the file, `make_policy` raises `FileNotFoundError` by design.

| name | value network | vs served (tactical / mixed / self) | receipt | status |
|---|---|---|---|---|
| `planner_pv2_b` | Residual MLP, 100k self-play games, 12-symmetry augmentation (test AUC .772) | −.076 / −.025 / +.008 (offer-suppression bug) | `pv2-b-screen-v1` | FAIL |
| `planner_pv2_b_fix` | Same net, offers restored | +.025 / +.015 / +.019 at 512 seeds | `pv2-b-fix-precise-v1` | research baseline |
| `planner_pv2_s1`, `planner_pv2_s1_m1` | Commit-to-sequence; fine-tuned net | +.023 / −.012 / −.008; −.025 / −.004 / .000 | `pv2-s1*-screen-v1` | FAIL |
| **`planner_pv2_tiles`** | **Tile-token transformer** (19 tile tokens + 4 player + 1 global; 555k params; test AUC .786); NumPy serving, p50 ≈ 6 ms per decision | 80-seed screen +.019 / **+.050** / **+.097** (FAIL: all-tables rule); **512-seed precise +.045 [+.024, +.067] / +.044 [+.026, +.062] / +.106 [+.087, +.125]** | `pv2-tiles-screen-v1`, `pv2-tiles-precise-v1` | strongest candidate |
| `planner_pv2_tiles_margin` | Same + auxiliary final-VP-margin head | pending (offline gate, then +.02 screen vs `planner_pv2_tiles`) | `experiments/tiles-margin.json` | in progress |

### Placement search (offline experts, branch only: `claude/placement-search`)

At its two setup settlements, play out the served bot's top-12 vertices 24 times each and place the best; ~30 s per
placement, so these are experts, not servable bots.

| name | playout opponents | vs served (tactical / mixed / self) | receipt |
|---|---|---|---|
| `planner_placement_search` | served bot in every seat | +.020 / — / **+.117** | `placement-search-screen-v1` |
| `planner_placement_mix` | per-playout mix of served/Tactical/Builder/Expander | **+.100** / +.044 / +.044 | `placement-mix-screen-v1` |
| `planner_placement_infer` | per-seat styles inferred from observed placements | **+.103** / +.025 / +.031 | `placement-infer-screen-v1` |

All three FAIL the all-tables bar. The fast learned placement evaluator (`scripts/placement_model.py`) failed its
offline gate: +.0069 [−.0103, +.0247] pick − served (`placement-model-v1`).

### Other screened ideas

Value leaves, finish search, hand-written leaves, opening pairs and more are in POLICIES.md "Tried and not taken".

## External AIs

| AI | source | how it decides | how we connect | status |
|---|---|---|---|---|
| **Catanatron AlphaBeta** depth 2 (1.5 s cap) and depth 3 (20 s cap) | [bcollazo/catanatron](https://github.com/bcollazo/catanatron), pinned `ecf9311`, MIT | Expectimax/alpha-beta over a hand-tuned value function; the author's best bot is depth 2 | `external` policy: belief-sampled adapter into Catanatron's engine (`src/catan_ai/external_worker.py`) | **Retired for `planner_pv2_tiles`**; kept for the served bot |
| **JSettlers2 robots** (SMART and FAST strategies) | [jdmonin/JSettlers2](https://github.com/jdmonin/JSettlers2) 2.6.10, pinned `c5141056`, GPLv3 (kept under gitignored `runs/external`) | Plan-based: building-speed estimates, per-player win-time estimates, a trade negotiator; no lookahead search | Third-party robot bridge (`tools/jsettlers`); optional seed patch for paired luck and all-SMART tables | **Current automated bar** |
| **STAC POMCP-TS-CR** | [ruflab/StacSettlers](https://github.com/ruflab/StacSettlers) `c9e3b66` (Dobre & Lascarides), GPLv3 + MIT MCTS jar | POMCP tree search over sampled hidden hands, 10k iterations × 4 threads; tree seeded and rollouts guided by human action-type statistics; typed actions (type, then target) | STAC bridge (PR #41, under review): our brain inside STAC's Simulation; player trading off; 10 s soft cap | Smoke only; likely the strongest automated opponent |
| STAC Stac agent | same | Rule-based with negotiation (Guhe & Lascarides 2014) | same | Smoke only |
| STAC JSettlers 1.1.16 (FAST) | same | Older JSettlers robot | same | Smoke only |
| Settlers-RL | [henrycharlesworth/settlers_of_catan_RL](https://github.com/henrycharlesworth/settlers_of_catan_RL) | PPO, tile-token attention, multi-head actions | not built (its simulator needs a rules audit) | Not benchmarked |
| HexMachina / LLM agents | [arXiv 2506.04651](https://arxiv.org/abs/2506.04651v1) | LLM agents that evolve strategy code in Catanatron | not built | Literature only |
| Colonist.io bots | colonist.io | — | Not used: its terms prohibit automated access and collecting derived statistics without written consent | Excluded |

## Benchmark results

### Internal (paired, vs served `planner_offer_accept`)

| bot | tactical | mixed | self | seeds/table | receipt |
|---|---|---|---|---|---|
| `planner_pv2_b_fix` | +.025 [+.003, +.048] | +.015 [−.004, +.033] | +.019 [+.002, +.036] | 512 | `pv2-b-fix-precise-v1` |
| **`planner_pv2_tiles`** | **+.045** [+.024, +.067] | **+.044** [+.026, +.062] | **+.106** [+.087, +.125] | 512 | `pv2-tiles-precise-v1` |
| `planner_placement_mix` (expert) | +.100 [+.038, +.162] | +.044 [−.017, +.105] | +.044 [−.012, +.099] | 80 | `placement-mix-screen-v1` |

### External ladders (one bot vs three copies; fair share .25)

| opponent | served `planner_offer_accept` | `planner_pv2_tiles` | games each | receipts |
|---|---|---|---|---|
| Catanatron depth 2 | .488 [.444, .533] | **.613 [.568, .659] — retired** | 512 | `external-ladder-v1`, `external-ladder-tiles-v1` |
| Catanatron depth 3 | .455 [.410, .501] | **.545 [.501, .589] — retired** | 512 | same |
| JSettlers2 2.6.10 robots | .373 [.332, .416] | **.447 [.405, .491]** | 512 | `jsettlers-match-v1`, `jsettlers-match-tiles-v1` |

JSettlers runs were unseeded (before the seed patch); the served bot's .373 was identical with or without a FAST
robot at the table (94/252 vs 97/260). Each Catanatron/JSettlers comparison between our two bots is unpaired.

### STAC (smoke only, not a benchmark)

| matchup | games | our wins | note |
|---|---|---|---|
| served vs 3 × POMCP-TS-CR | 8 | 0 (Wilson 95% 0–.32), mean VP 6.0 | 0 bridge errors |
| served vs 3 × STAC JSettlers 1.1.16 | 8 | 3 (.14–.69) | — |
| STAC's own runs: POMCP-TS-CR vs 3 × STAC JSettlers 1.1.16 | 39 | .615 [.459, .751] | player trading off, unseeded |

A predeclared STAC benchmark (served and `planner_pv2_tiles` vs POMCP-TS-CR, seats rotated) follows the bridge's
review.

## What we have learned

- **Where wins are decided.** Oracle playout diagnostics (`search-diagnostic-v1`, `phase-diagnostic-v1`): a
  selector choosing among build/trade options on 32 noisy playouts gains under 1 pp per decision (label
  reliability .23–.30), while opening settlement placement shows +.105 [+.035, +.180] per decision vs Tactical
  (reliability .82). Robber placement and trade answers show no headroom. The split-half figures estimate a
  finite-sample selector's gain, not perfect play's.
- **Search gains follow the opponent model.** Placement search gains against whichever opponents its playouts
  assume (served-only playouts: +.117 self, +.020 Tactical; mixed: +.100 Tactical, +.044 self). Inferring styles
  from observed placements did not recover both.
- **Architecture.** On the same 100k games, tile tokens beat flat features: AUC .786 (tiles) vs .781 (hex CNN),
  .774 (who-wins + turns-left heads), .772 (residual MLP), .746 (plain MLP before symmetry augmentation)
  (`arch-bakeoff-v1`). Within-decision cross-eval: tiles +.0062 [+.0027, +.0098] (old pv2b data, truncation
  unrecorded). Every architecture over-ranks "build a city" against "end the turn" (.92 vs .56 in playouts), a
  training-distribution bias.
- **Strength gap.** Our bots answer in milliseconds and look one turn ahead; STAC's POMCP spends ~0.8 s and 10k
  full-game simulations per decision. The 0/8 smoke points at deeper sampled-world search with a learned value and
  prior (AlphaZero-style) as the next large lever.

## Rules for adding to this file

- Add a policy family or an external AI here when it is registered or connected; add a measured row only with its
  receipt name.
- Keep the served ladder and "tried and not taken" in POLICIES.md; summarise here, don't copy.
- Never commit learned weights (metadata and hashes only) or GPL source from JSettlers/STAC (they live under
  gitignored `runs/external`).

## Release 13

Jerry selected the 158,586-game hybrid on December 12. This was an owner decision.
No strength gate had passed at promotion. The 384-board #283 diagnostic (replacement run after HOLD)
gave 266/1,536 wins against three Greedy bots versus 232 for T12s and 239 for #205.
The +2.21 pp comparison with T12s (nominal LB +0.115 pp) missed +3 pp.
Against #205 the lift was +1.76 pp (nominal LB −0.34 pp). Those bounds omit family adjustment.

After promotion, [#294](https://github.com/jerryyyu/catan-ai/pull/294#issuecomment-7656168648)
passed the frozen DEV gate against three T12s opponents. Across 1,024 boards with four seat rotations,
the 158k hybrid won 1,169/4,096 games (28.54%) and T12s won 1,024/4,096 (25.00%).
The paired lift of +3.54 pp cleared the +3 pp bar, with adjusted bounds of +1.40 to +5.68 pp
(one-sided α = 0.05/16 per bound). The original #205 hybrid won 1,115/4,096 games.
The descriptive difference versus #205 was +1.32 pp (−0.82 to +3.46 pp).
This comparison leaves the Greedy result and held-out status unchanged.
Both #283 and #294 used the OpenHex bridge. Its post-setup GLOBAL feature 11
was zero, while native Release 13 originally supplied one (8 completed placements).
The historical solo trace below predates the correction. The serving adapter
now presents zero to the root and continuation policy after setup, preserving
the engine counter and the original setup features. The arena results alone
do not establish solo strength or equivalence of the two event histories.

The verified #294 verdict SHA-256 is
`d8c2773eb15ead2395ccfd004b5e283aab6eb3be82d312baab2c52bd456b63c8`.

The original hybrid gained +3.32 pp in #205 and +2.25 pp against three Greedy
opponents in #208. The #238 confirmation scored 836/3,072 vs 768/3,072
(+2.21 pp, adjusted lower bound +0.003 pp), below the +3 pp gate.
Verified verdict SHA-256 values for #283 and #238 respectively are
`0302bb9e0179bd8be356dd1a003700e954be4d577023719f97ba6dbe9d3a8399`
and `6adf8efab7fc7a25fe0182eeba080841d30165dacf659833511e4962a1cd2608`.

On seed 14800000, all four OpenHex rotations of the release picker with the public
event adapter matched #283 against three T12s seats. Bridge p95 over 569 decisions
on a busy Mini was 103.16 ms Cython and 77.61 ms Python. This single-board
check does not establish a latency guarantee. A local four-hybrid game on the
same seed (policy seeds 42–45) matched across engines for all 338 actions,
SHA-256 `aceb0d2d9336bd8711cfe695d87de44f22de4435a8cf4177c2cda1b922fb8e1a`
over sorted-key JSON of the seat/action pairs.

## Release 14

Jerry promoted Release 14 on December 14 ("Yes promote it to prod") after its held-out confirmation passed.
Release 14 is a seat, not new weights: `planner_hybrid_158k_d12` (Release 13's u158 export, metadata, picker and
hash-pinned dependencies, re-verified by `hybrid_serving.resolve`, plus the D1+D2 development-card switches of
`catan_ai.devcard_planner`) behind the `openhex-card-counting-v2` bridge (`tools/openhex/decide_counted.py`). It
is the production OpenHex ladder seat: `scripts/openhex_daemon.py` defaults to `--release r14`, a
`CountedBridge` with `strict=False`, played by a new 4p ladder bot `catanai-r14` (Jerry, 2026-12-14: one new bot
for Release 14; `catanai-t9` is paused, not renamed, and keeps its record). `hybrid_serving.PRIMARY` and the solo default stay Release 13; card
counting has no native counterpart (native play already sees the per-viewer history).

| screen | seeds | field | candidate vs control | lift | one-sided LB | verdict sha256 |
|---|---|---|---|---:|---:|---|
| #336 card counting DEV (`openhex-cardcount-r13-dev`) | 16140000 + 896 | F-prod (3× R13) | counted R13 vs R13 | +2.15 pp | +0.51 pp | `71ef6387…` (summary `45393056…`) |
| | | F-crl (3× catanrl) | | +1.93 pp | +0.29 pp | |
| #335 D1+D2 DEV (`devcard-d12-dev`, v3) | 16132048 + 1024 | F-prod | `planner_hybrid_158k_d12` vs R13 | +4.98 pp | +3.32 pp | `6cd8fe3d…` (summary `95753a7f…`) |
| | | F-crl | | +1.71 pp | +0.05 pp | |
| #444 R14 held-out (`r14-heldout`) | 16160000 + 1280 | F-prod | R14 seat vs R13: 1,710 vs 1,280 of 5,120 | **+8.40 pp** | **+7.03 pp** | `01fd70ee…` (summary `0fb612e1…`) |
| | | F-crl | R14 seat vs R13: 1,055 vs 809 of 5,120 (20.61% vs 15.80%) | **+4.81 pp** | **+3.42 pp** | |

LBs are at one-sided alpha .05/2 (Bonferroni over the two fields). The held-out gate (point ≥ +1.5 pp and LB > 0
in both fields, 0 rejected actions, p95 ≤ 2 s) passed with p95 20.9 ms (F-prod) and 42.6 ms (F-crl); all four
matchups had 0 truncated, crashed, unhealthy, rejected, bridge-error and fallback games (Cython, 28 workers, source
7361aa5, clean tree, OpenHex 77febb9). Receipts on ultra, `/Users/jeryyu/Projects/screen-r14/runs/r14-heldout-v1/`:
`verdict.json` 01fd70eeec6e379c7f8445a965ea5ab8915f8a5060686c86c908f8bafa87c737, `summary.json`
0fb612e1615358e7ff533a137a1f6d2947437a5ea3b4cf4f3b716d8d20b757ad, `prod-arm.json` f819d62d…, `prod-ctl.json`
d386dad5…, `crl-arm.json` e1b992f2…, `crl-ctl.json` 023b4109…. DEV receipts: `screen-cardcount/runs/openhex-cardcount-r13-dev-v1/`
and `screen-d12/runs/devcard-d12-dev-v3/` on ultra.

**Precision.** The held-out ran the T12s value net and P1 placement net in float32 on Apple Accelerate in every
seat (the declaration's `tiles_dtype`); production serves float64 (no `CATAN_ARENA_TILES_DTYPE`), as Release 13
does. Admission's matched qualification found the float64 and float32 action traces identical on 8 native
self-play games per policy (seeds 16161280–16161287): `planner_hybrid_158k_d12` cd8fbe5366e32954b70506cce52b49634b6720bb6cfbf1e497b7ea9db1433076,
`planner_hybrid_158k` a0668d3bcc8d47a9bb3ced65a251bb9f3aee8244f2f6c28b277e53f29dae1eb3. The float64 hashes
were recomputed on the Mini (pure-Python engine, 2026-12-14) and match. This is trace equality on 8 games, not a
proof of identical play on every position.

**Differences from the screened seat.** The arena seat was strict (a counting failure is a bridge error; none
occurred); the ladder seat is non-strict, so a failed event-stream read plays the pinned snapshot for that reply and
records `card_counting.fallback` (exception class only). Arena seats were seeded from the game seed; the daemon
seeds each game's policy from its game id and `--seed` (default 0). No native transfer check was run (Jerry, 2026-12-14: the OpenHex ladder is enough).

**Launch.** One daemon for `catanai-r14`, its key in a 0600 file that the daemon reads itself (the key never
reaches argv, `cython_run`'s command echo, logs or records):

```
uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \
  uv run --group native --with numpy --with torch==2.15.0 python scripts/openhex_daemon.py \
  --api-key-file runs/openhex-r14/API_KEY --records runs/openhex-r14 --mode 4p --games 40
```

Each game's log line and `summary.json` carry that game's `counting_fallbacks` (the delta over the game) and the
daemon's running `counting_fallbacks_total`.

**Rollback.** Stop the `catanai-r14` daemon (it leaves the queue on exit) and restart `catanai-t9`'s daemon with
`--release t9`; `--release r13` plays Release 13 on the snapshot bridge. No code change is needed.

## Release 15

Jerry promoted Release 15 on December 14 ("Yes let's promote release 15") after its held-out confirmation passed.
Release 15 is Release 14 with one change: the actions-phase tiles value net. The Release 14 policy
`planner_hybrid_158k_d12` (Release 13's u158 export, metadata, picker and hash-pinned dependencies, plus D1+D2
development-card play) is built per game by `scripts/value_swap_seat.make_planner(checkpoints/value-t15c,
base=planner_hybrid_158k_d12)`, the constructor the screened arena seat (`make_r15_seat`) used. Its `self.net`
(T12s) is replaced by the T15 arm t15c (experiments/value-t15c.json), a local export pinned in
`value_swap_seat.PINS`: npz e4781540472d6ea5e830e7102cd00ebe7688455c78af0157fd9269680ebee5a9, meta
745958bcd440dd44420fc6a1c473c6c46c57ec639027918ef41413d1e0a77a96, source .pt
dce6ef54d6db923b0b4d42462347261780f0d99cad91f26e2eb754e3e84983aa. The seat sits behind the same non-strict
`openhex-card-counting-v2` bridge as Release 14. No release pin, pinned dependency, `hybrid_serving.PRIMARY` or
solo default changes.

**Ladder status.** `scripts/openhex_daemon.py --release r15` plays it, but it is opt-in. The default ladder seat
stays `--release r14` and `catanai-r14` keeps playing. Release 15's own OpenHex ladder bot is not registered yet;
that waits for Jerry's go-ahead (2026-12-14: "Let's not upload on openhex yet"). Each `--release r15` game's
`meta.json` records `release: r15` and `value_net` (stem, arm `t15c`, npz sha256).

**Weights.** The ladder checkout needs `checkpoints/value-t15c.npz` (sha256 e4781540…) next to the committed
`checkpoints/value-t15c.meta.json`, plus Release 14's local exports (`u158.npz`, `value_tiles_va_t12s.npz`,
`value_tiles_va_p1.npz`). The npz is local and never committed: copy it from a checkout that has it or re-export
it with `scripts/export_tiles_npz.py` (command in `value_swap_seat.PINS`). `value_swap_seat.verify` checks the npz,
meta and source .pt hashes before anything loads, and the daemon's start-up warm decision fails if they are
missing or wrong.

| screen | seeds | field | candidate vs control | lift | one-sided LB | verdict sha256 |
|---|---|---|---|---:|---:|---|
| #446 t15c value-swap DEV (`value-swap-t15c-dev`) | 16400000 + 1024 | F-crl (3× catanrl) | t15c in Release 13 vs Release 13: 16.53% vs 14.65% | +1.88 pp | +0.60 pp | `a56f596e…` |
| | | F-prod (3× R13), reported | 25.81% vs 25.00% | +0.81 pp | −0.48 pp | |
| #449 R15 held-out (`r15-heldout`) | 16500000 + 2112 | F-crl (3× catanrl), the gate | R15 seat vs R14 seat: 22.46% vs 18.63% | **+3.82 pp** | **+2.92 pp** | `12eaf1ad…` (summary `d1388fd7…`) |
| | | F-prod (3× R14), reported | 27.76% vs 25.00% | +2.76 pp | +1.86 pp | |

The held-out gate was F-crl only (family of one, one-sided alpha .05): point ≥ +1.5 pp, LB > 0, 0 rejected
actions, p95 ≤ 2 s. It passed with p95 43 ms. All four matchups had 0 truncated games, 0 rejected actions, 0
bridge errors and 0 fallbacks. There was one crash, in the control arm (crl-ctl, the Release 14 seat, seed 16501504
rotation 2): the catanrl worker's `ReplayError` ("no deal of the unseen development cards fits the public moves",
the class from #410). The verdict's eligibility rule counted it and the verdict stayed eligible; the run was not
replayed. Run: Ultra, source `783258a`, 28 workers, Cython, float32, 33,792 games. Receipts on ultra,
`screen-r15/runs/r15-heldout-v1/`: `verdict.json` 12eaf1ad4b07b42344117d368db1fb8679dd98c62adc9ca7afc05009ef54eea6,
`summary.json` d1388fd765f95289e09aa1cf85137d29b9a232dc11784e295744bd5790673917, `crl-arm.json`
b15ebe3ae29d50604c03c4c44bc739cba723654de0450757f642241392a83721, `crl-ctl.json`
6944a6c735523d74d6337b419c059a55792d0abdb40b4b2074be91a3ea1e33fd, `prod-arm.json`
851a86e68553787f1e3d13dcd30e0b47781bf8d0913ef5c8ccbe99e0e36c44af, `prod-ctl.json`
f44e456d213ca307b26edb633e27736e241433c82098cbf0382262ddf739fed5.

**Precision.** The held-out ran the tiles value nets (t15c in the R15 seat, T12s in every R14 seat) and the P1 placement net in float32 on Apple Accelerate (the declaration's `tiles_dtype`). Production serves float64, as Release 14 does: the daemon binds no arena dtype, so `make_planner` builds float64. The matched qualification at admission found the float64 and float32 action traces identical on 8 native self-play games per seat (seeds 16508448–16508455). R15 seat (`value_swap_seat.traces`, base `planner_hybrid_158k_d12`, t15c): 4916e6fdcdc8eb7983f9b2a1856f53fc00fc1013ebb2db88d76fe4798883c9fe. `planner_hybrid_158k_d12`: eac2f134…. Both R15 hashes, float64 and float32 (`CATAN_TILES_ACCEL=1`), were recomputed on the Mini (Cython via `scripts/cython_run.py`, 2026-12-14). They are identical to each other per game and match the admission record. This is trace equality on 8 games, not a proof of identical play on every position.

**Differences from the screened seat.** As for Release 14: the arena seat was strict (no counting failure
occurred); the ladder seat is non-strict and records `card_counting.fallback` (exception class only) when it plays
the snapshot. The daemon seeds each game's policy from its game id and `--seed`; the arena seeded from the game seed.
No native transfer check was run; R14 was promoted on the OpenHex evidence alone (Jerry 2026-12-14).

**Rollback.** Stop the Release 15 daemon (it leaves the queue on exit) and run `--release r14`, the current
default. `--release r13` and `--release t9` stay available. No code change is needed.

## Release 16

Jerry approved promoting Release 16 if its held-out confirmation passed; it passed on December 15. Release 16 is
Release 15 with one change: how it answers an opponent's trade offer. Every per-game policy is built by
`scripts/value_swap_seat.make_planner(checkpoints/value-t15c, base=planner_hybrid_158k_d12_ta_value)`, the
constructor the screened arena seat (`make_r15_ta_value_seat`) used: the Release 15 planner (same constructor, RNG
draws, u158 export, t15c value net, P1 setup net and pins) with `scripts/trade_answers_r15.TradeAnswerMixin`
(`TA='value'`) composed in front of its class. Release 15's `choose` always runs first, so planner state evolves as in
Release 15; only the returned answer at an answerable `trade_response` can differ. There the value arm builds the
decline world and the accept world on the seat's card-counted world, encodes both from our seat and from the
proposer's seat, scores the four rows with the planner's own t15c net, and accepts iff `our_gain > 0` and
`owner_gain <= our_gain` (`VALUE_MARGIN` 0, declared before any DEV game). It reads public and counted information
only (tests/test_r15_ta_seat.py redeals hidden hands and checks the answers do not move). The seat sits behind the
same non-strict `openhex-card-counting-v2` bridge as Releases 14 and 15. No release pin, pinned dependency,
`hybrid_serving.PRIMARY` or solo default changes, and no new weights: Release 16 needs exactly Release 15's local
exports.

**Ladder status.** `scripts/openhex_daemon.py --release r16` plays it, but it is opt-in. The default ladder seat
stays `--release r14` and `catanai-r14` keeps playing; no OpenHex bot is registered for Release 15 or 16 (Jerry: no
OpenHex upload). Each `--release r16` game's `meta.json` records `release: r16` and `value_net` (stem, arm `t15c`,
npz sha256, `trade_answers: value`).

| screen | seeds | field | candidate vs control | lift | one-sided LB | verdict sha256 |
|---|---|---|---|---:|---:|---|
| #460 trade-answer DEV (`trade-answers-r15-dev`), value arm | 16970000 + 4608 | F-crl (3× catanrl) | R15 + TA=value vs Release 15 | +1.27 pp | +0.54 pp (alpha .05/2) | |
| | | F-prod (3× R15), reported | | +2.77 pp | +2.05 pp | |
| #463 R16 held-out (`r16-heldout`) | 17400000 + 2112 | F-crl (3× catanrl), the gate | R16 seat vs R15 seat: 23.91% vs 22.19% | **+1.72 pp** | **+0.82 pp** | `94cef442…` |
| | | F-prod (3× R15), reported | 27.94% vs 25.00% | +2.94 pp | +2.04 pp | |

The held-out gate was F-crl only (family of one, one-sided alpha .05): point ≥ +1.5 pp, LB > 0, 0 rejected
actions, p95 ≤ 2 s. It passed with p95 35.7 ms (F-crl; 25.2 ms in F-prod). Each arm played 8,448 games with 0
truncated, 0 crashed and 0 rejected actions. The DEV result replicated (DEV +1.27 / +2.77). The DEV point was below
the held-out's +1.5 pp bar, which copied Release 15's by decision, not by DEV fit. Run: Ultra, source `d14e262`,
Cython, float32, 33,792 games, 2026-12-15 07:25–08:40 ET. Receipts on ultra, `screen-r16/runs/r16-heldout-v1/`
(sha256 prefixes from the result comment on #463): `verdict.json` 94cef4426a739a92…, `crl-arm.json`
6770affe37aa71cf…, `crl-ctl.json` 3dc4ed5e824313e3…, `prod-arm.json` 4e5410ccc69752e2…, `prod-ctl.json`
15e192a387ac446a….

**Precision.** The held-out ran the tiles value nets (t15c in both seats, including the value arm's answer batch) and
the P1 placement net in float32 on Apple Accelerate. Production serves float64, as Releases 14 and 15 do: the daemon
binds no arena dtype, so `make_planner` builds float64. The matched qualification at admission found the float64 and
float32 action traces identical on 8 native self-play games per seat (seeds 17408448–17408455): R16 seat
(`make_r15_ta_value_seat`) 231a5a94…, differing from Release 15 as expected; Release 15 seat e1f93c5d…. This is
trace equality on 8 games, not a proof of identical play on every position; these hashes are the admission record
and were not recomputed for this PR.

**Differences from the screened seat.** As for Releases 14 and 15: the arena seat was strict (no counting failure
occurred); the ladder seat is non-strict and records `card_counting.fallback` (exception class only) when it plays
the snapshot, in which case the value arm answers on the snapshot's world. The daemon seeds each game's policy from
its game id and `--seed`; the arena seeded from the game seed. No native transfer check was run.

**Rollback.** Stop the Release 16 daemon (it leaves the queue on exit) and run `--release r14`, the current
default. `--release r15`, `--release r13` and `--release t9` stay available. No code change is needed.

## R16-VP

Jerry approved shipping value-net placement if its held-out confirmation passed ("If value net placement is good, I
want to ship it"); it passed on December 16. R16-VP (R16 + value-net placement) is Release 16 with one change: its four setup decisions (two
settlements, two roads). Every per-game policy is built by
`scripts/value_swap_seat.make_planner(checkpoints/value-t15c, base=planner_hybrid_158k_d12_ta_value_vplace)`, the
constructor the screened arena seat (`make_r16_vplace_seat`) used: the Release 16 planner (same constructor, RNG
draws, u158 export, t15c value net, P1 setup net, trade answers and pins) with
`scripts/value_placement.ValuePlacementMixin` composed in front of its class. Release 16's `choose` always runs first,
so planner state and RNG evolve as in Release 16; only the returned action at a `setup_settlement` or `setup_road`
decision can differ, and every decision after setup is Release 16's (tests/test_openhex_release_seat.py plays one full
native game and checks it move for move). At each setup decision the mixin takes the candidates (settlements: the top
K 8 legal vertices by P1 afterstate logit; roads: every legal setup road), plays the rest of setup out N 6 times per
candidate in the real snake order (opponents' settlements sampled from softmax(P1 logit / tau 0.2) over their M 12
highest-pip legal vertices, our own later settlement by P1 argmax, every rollout road by Release 16's pip rule; common
random numbers seeded from the public position), and plays the candidate with the best mean end-of-setup P(win) under
t15c. K, N, tau and M were declared before any DEV game. Setup has no hidden hands; tests/test_r16_vplace_seat.py
redeals the deck and hands and checks the choice does not move.

**P1 is a frozen component.** R16-VP still loads the P1 placement net (`value_tiles_va_p1`, the same local export
as Releases 14–16) and uses it for the settlement shortlist, the opponent model inside rollouts and our own later
rollout settlement; only the final pick moves to t15c. P1 is not retrained or re-pinned here. A later change to P1
changes R16-VP's placement and needs its own screen. No release pin, pinned dependency, `hybrid_serving.PRIMARY`
or solo default changes, and no new weights: R16-VP needs exactly Release 16's local exports.

**Ladder status.** `scripts/openhex_daemon.py --release r16vp` plays it, but it is opt-in. The default ladder seat
stays `--release r14` and `catanai-r14` keeps playing; no OpenHex bot is registered for Releases 15, 16 and R16-VP (no OpenHex
upload). Each `--release r16vp` game's `meta.json` records `release: r16vp` and `value_net` (stem, arm `t15c`, npz
sha256, `trade_answers: value`, `placement: value`).

| screen | seeds | field | candidate vs control | lift | one-sided LB | verdict sha256 |
|---|---|---|---|---:|---:|---|
| #469 value-placement DEV (`value-placement-r16-dev`) | 17700000 + 7680 | F-crl (3× catanrl), the gate | R16 + value placement vs Release 16: 26.77% vs 23.10% | **+3.67 pp** | **+3.12 pp** | `065207c8…` |
| #469 held-out (`vplace-heldout-r16`) | 18100000 + 2560 | F-crl (3× catanrl), the gate | R16-VP seat vs R16 seat: 26.18% vs 22.54% | **+3.64 pp** | **+2.69 pp** | `62936f94…` |
| | | F-prod (3× R16), reported | 26.65% vs 25.00% | +1.65 pp | +0.84 pp | |

The held-out gate was F-crl only (family of one, one-sided alpha .05): point ≥ +1.0 pp (the DEV's bar), LB > 0. It
was powered at 0.80 for +1.5 pp (sigma .30 from the DEV's observed paired SD .293). It passed with p95 decision time
52.2 ms. Each arm played 10,240 games per field; one catanrl `ReplayError` crash (the counted public dev-card class)
in `crl-arm` was retained and the verdict computed; 0 rejected or truncated. The DEV result replicated (+3.67 →
+3.64). DEV: Ultra, source `64ccae7`, 61,440 games, 2026-12-15 19:16–22:20 ET, p95 53.9 ms, one retained
`ReplayError`; receipts `summary.json` d59b545a759906e7…, `verdict.json` 065207c8c84e99d0…. Held-out: Ultra, source
`4ca499e` (#469 with main `cd22f99` merged; neither seat's code changed from the DEV), Cython, float32, 28 workers,
40,960 games, 2026-12-16 00:44–02:35 ET. Receipts on ultra, `screen-vplace/runs/vplace-heldout-r16-v1/` (sha256
prefixes from the result comment on #469): `verdict.json` 62936f945d75404c…, `summary.json` ecc1177d8d9f21a1….

The F-prod lift (+1.65 pp against three Release 16 copies) is smaller than the F-crl lift; it is reported only, and
its lower bound is also above zero.

**Latency.** Value placement is the slowest decision R16-VP makes. The arena p95 (52.2 ms) is over all decisions;
the setup settlement decisions alone measured p99 about 1.4 s and max about 1.9 s on a loaded Mac mini. That is inside OpenHex's 60 s per-action deadline (server `ACTION_TIMEOUT_SECONDS`, three strikes) and
the client's 30 s HTTP timeout, which bound only the request, not our think time. It is close to the solo contract's
2 s per-decision budget (docs/CONTRACT.md), which does not apply: R16-VP is not a solo seat. The daemon's start-up
`warm` decision is a setup settlement, so it now pays one value-placement lookahead.

**Precision.** The held-out ran the tiles value nets (t15c in both seats, including the rollout scoring batch) and the
P1 placement net in float32 on Apple Accelerate. Production serves float64, as Releases 14–16 do: the daemon binds no
arena dtype, so `make_planner` builds float64. The matched qualification at admission (declaration preflight on the
Mini, `--admit-only`, rc 0) found the float64 and float32 action traces identical on 8 native self-play games per seat
(seeds 18110240–18110247): R16-VP seat (`make_r16_vplace_seat`) afee617c…, differing from Release 16 as expected;
Release 16 seat (`make_r15_ta_value_seat`) 9baca0ca…. This is trace equality on 8 games, not a proof of identical
play on every position; these hashes are the admission record and were not recomputed for this PR.

**Differences from the screened seat.** As for Releases 14–16: the arena seat was strict; the ladder seat is
non-strict and records `card_counting.fallback` (exception class only) when it plays the snapshot. Setup reads no
hidden cards, so the placement choice does not depend on the counting path. The daemon seeds each game's policy from
its game id and `--seed`; the arena seeded from the game seed (placement rollouts draw from a digest of the public
position, not the policy seed). No native transfer check was run.

**Naming and scope.** This release is named R16-VP (R16 + value-net placement), flag `--release r16vp`, to keep it
distinct from the value-net trade offers candidate (PRs #470/#473), whose held-out declaration is named
`r17-heldout` and tests R16 + trade offers. The final release numbering is Jerry's call once that held-out lands.
This held-out confirmed value placement on Release 16 only; if the trade-offers candidate confirms, it needs a
stacking check with this release, since neither screen measured the two changes together.

**Rollback.** Stop the R16-VP daemon (it leaves the queue on exit) and run `--release r16`. `--release r14` (the
current default), `--release r15`, `--release r13` and `--release t9` stay available. No code change is needed.

## Release 18

Release 18 is the bundle of the two changes that passed held-outs on top of Release 16 on December 16: value-net
placement (R16-VP, #469) and value-net trade offers (TO, #470). Jerry chose to ship them together rather than R16-VP
alone ("Let's wait for bundle"), conditional on the stacking check (#476) passing; it passed at 12:07 ET. It supersedes
the standalone R16-VP release PR #475; `--release r16vp` stays wired as its rollback seat.

**What it is.** Every per-game policy is built by
`scripts/value_swap_seat.make_planner(checkpoints/value-t15c, base=planner_hybrid_158k_d12_ta_value_vh_to_vplace)`, the
constructor of the screened arena seat `make_r16_vp_to_seat` (`value_swap_seat.STACK_BASES`): the Release 16 planner
(same constructor, RNG draws, u158 export, t15c value net, P1 setup net, trade answers and pins) with
`scripts/value_heuristics_r16.ValueHeuristicMixin` (arm `to`) and then `scripts/value_placement.ValuePlacementMixin`
composed in front of its class. Both mixins call Release 16's `choose` first, so planner state and RNG evolve as in
Release 16. The two own disjoint decisions:

- **Setup (four decisions):** value placement, exactly R16-VP's (see [R16-VP](#r16-vp)).
- **Our own trade offers:** `ranked_offers` scores each served offer shape (1:1, 2:1, 1+1:1) against every seat whose
  counted hand holds the requested card, as P(win) after minus before under t15c from our seat and the recipient's.
  An offer qualifies iff our gain > 0 and the recipient's gain ≤ ours; each shape goes to the qualifying recipient with
  the largest gain to us, and shapes are ranked by that gain. The generator, the 3-per-turn cap, per-turn
  de-duplication and end-of-turn timing are Release 16's. The rule was declared before any game (#466).
- **Everything else** (including answers to opponents' offers, the robber, discards and dev cards) is Release 16's.

tests/test_r16_vp_to_seat.py checks that the stacked seat equals `make_r16_vplace_seat` in setup and
`make_r16_vh_to_seat` after it, that it is deterministic, and that it reads no hidden information.
tests/test_openhex_release_seat.py plays one full native game through the `--release r18` factory and checks it move for
move against R16 + TO seats given the same setup.

**No new weights or pins.** Release 18 needs exactly Release 16's local exports (u158, T12s, P1, t15c `e4781540…`). The
P1 placement net stays a frozen component, as in R16-VP. No release pin, pinned dependency, `hybrid_serving.PRIMARY` or
solo default changes.

**Ladder status.** `scripts/openhex_daemon.py --release r18` plays it, but it is opt-in. The default ladder seat stays
`--release r14` and `catanai-r14` keeps playing. No OpenHex bot is registered for Releases 15, 16, R16-VP or 18 (no
OpenHex upload). Jerry's rule is no upload until we beat GoodSettler: step 1 (vs catanrl, 28.3% in 4p) is met; step 2
(vs GoodSettler) is pending. Each `--release r18` game's `meta.json` records `release: r18` and `value_net` (stem, arm
`t15c`, npz sha256, `trade_answers: value`, `trade_offers: value`, `placement: value`).

| screen | seeds | field | candidate vs control | lift | one-sided LB | verdict sha256 |
|---|---|---|---|---:|---:|---|
| #466 TO DEV (`value-heuristics-r16-dev`) | | F-crl (3× catanrl) | R16 + TO vs Release 16 | +1.36 pp | +0.14 pp (α .05/3) | |
| #470 TO held-out (`r17-heldout`) | 17900000 + 2880 | F-crl, the gate | R16 + TO vs Release 16: 24.70% vs 23.41% | **+1.29 pp** | **+0.44 pp** | `67911ef6dd5aa08c…` |
| | | F-prod (3× R16), reported | 26.70% vs 25.00% | +1.70 pp | +0.94 pp | |
| #469 VP held-out (`vplace-heldout-r16`) | 18100000 + 2560 | F-crl, the gate | R16-VP vs Release 16: 26.18% vs 22.54% | **+3.64 pp** | **+2.69 pp** | `62936f945d75404c…` |
| #476 stacking check (`vp-to-stack`) | 18400000 + 2304 | F-crl, the gate | Release 18 vs R16-VP: 28.30% vs 26.40% | **+1.90 pp** | **+0.90 pp** | `ff6dfdd3c6b23bff…` |
| | | F-prod (3× R16-VP), reported | 26.67% vs 25.00% | +1.67 pp | +0.81 pp | |

The stacking check's gate was F-crl only (family of one, one-sided α .05): point ≥ +0.5 pp and LB > −0.5 pp, i.e.
TO still adds on top of VP and does not hurt. It was powered at 0.889 for +1.29 pp (σ .30). Both the point and the
lower bound cleared the held-out bar of the parts (+1.0 pp, LB > 0) as well. Ultra, source `057b362` (Codex PASS),
Cython, float32 Accelerate, 28 workers, 36,864 games (9,216 per matchup), finished 12:07 ET; 0 truncated games and 0
rejected actions, one counted crash in `crl-arm` retained; p95 decision time 55.5 ms (crl-arm). Receipts on
ultra, `~/Projects/screen-vpto/runs/vp-to-stack-v1/`: `verdict.json` sha256 `ff6dfdd3c6b23bff…`, `summary.json`
`1255f57c080a5736…`, config sha256 `032e2c4fb36cbe9e…`. Codex recomputed the verdict from the four matchup files and
got a byte-identical `verdict.json`. TO's held-out (#470): Mini, `f1ac032`, 46,080 games, p95 54.3 ms, `summary.json`
`13cc6f8ac33b4aa5…`.

The +1.90 pp is measured against R16-VP, which itself measured +3.64 pp over Release 16 on other seeds; the two lifts
come from different seed blocks and controls, so their sum is not a measured Release 18 vs Release 16 lift.

**Latency.** Setup is R16-VP's: settlement decisions take up to about 2 s (max 1.48 s per decision in the stacking
run), inside OpenHex's 60 s per-action deadline. Value-net offers add work every turn we consider an offer. From the
stacking receipts' wall clock (28 workers, the three catanrl seats identical in both matchups), the Release 18 seat
adds about 1.2 s per game over R16-VP vs 3× catanrl (crl-arm 6.63 s vs crl-ctl 5.45 s of worker time per game) and
about 0.9 s vs 3× R16-VP; it also makes more decisions (122 vs 95 per game vs catanrl). With R16-VP at about 1.9 s of think time per seat per game on Ultra, Release 18 is about 2.8–3.1 s per
seat per game. Per-decision p95 stays 55.5 ms (R16-VP: 53.4 ms in the same run).

**Precision.** As for Releases 15–16 and R16-VP: the stacking check ran float32 Accelerate; the daemon serves float64.
The declaration preflight (`--admit-only` on the Mini, rc 0) found float64 and float32 traces identical on 8 native
self-play games per seat (seeds 18409216–18409223): `make_r16_vp_to_seat` `9d2eeb3c…`, `make_r16_vplace_seat`
`7be6bd6b…`. Trace equality on 8 games, not a proof on every position.

**Differences from the screened seat.** As for Releases 14–16: the arena seat was strict; the ladder seat is non-strict
and records `card_counting.fallback` when it plays the snapshot. The daemon seeds each game's policy from its game id and `--seed`.
No native transfer check was run.

**Naming.** The bundle is Release 18, flag `--release r18`. "Release 17" / R17 already names the R16 + TO candidate in
`experiments/r17-heldout.json` (#470) and is the control seat of the running `r17-dc` screen (R17 + value-net discards
vs R17); reusing it for a different seat would make those receipts ambiguous. Release 17 is never served on its own.

**Rollback.** Stop the Release 18 daemon (it leaves the queue on exit) and run `--release r16vp` (value placement only)
or `--release r16`. `--release r14` (the current default), `--release r15`, `--release r13` and `--release t9` stay
available. No code change is needed.

## Release 19

Release 19 is Release 18 with its value net t15c replaced by the encoder-v3 net t16v3 everywhere the seat uses a value
net. Encoder v3 (#461) adds public card-history, hidden-development-card and phase context to the value-net input. Jerry
approved it on the held-out PASS (2026-12-16 ~23:40 ET: "Yes let's promote encoder v3"). This PR also brings in the
encoder-v3 code (#461 encoder and training, #484 seat and native kernel, #518 held-out declaration), which was not on
main before.

**What it is.** Every per-game policy is built by
`scripts/value_swap_seat.make_planner(checkpoints/value-t16v3, base=planner_hybrid_158k_d12_ta_value_vh_to_vplace)`.
That is the constructor of the held-out candidate `make_r16_vp_to_v3_seat`: the Release 18 planner (same classes,
config, RNG draws, u158 export, P1 setup net, trade answers, trade offers and value placement) with only `net`
replaced. Because the stem is in `value_swap_seat.PINS_V3`, `_build` calls `tiles_value_v3.bind_planner`. `bot.net`
then maps each scored batch of v2 afterstate rows to v3 rows using the decision's public context, and scores them
with t16v3. Four places use the value net, and all four move to t16v3:

- **Plan scoring** in the actions phase (root context).
- **Trade answers** (`trade_answers_r15`, arm `value`): our rows under the root context, the proposer's under
  `seat_rows(proposer)`.
- **Our trade offers** (`value_heuristics_r16`, arm `to`): each seat's rows in its own batch under `seat_rows(seat)`.
- **Value placement** end-of-setup scores (`value_placement`): our rows under the setup root context, projected to an
  end-of-turn row.

The P1 placement net (vplace shortlist and rollout opponent model) is not a value net and is unchanged.
tests/test_r16_vp_to_v3_seat.py spies on every forward pass of a native game to show all four uses reach t16v3. It
also checks that a zero-extended t15c bound the same way replays the Release 18 game move for move, that the seat is
deterministic, and that it reads no hidden information. tests/test_openhex_release_seat.py builds the `--release r19`
factory, checks it against Release 18 (only the net differs), and plays one full native game. The game matches,
move for move, four seats built the way the held-out candidate builds its per-game policies, and differs from Release
18's game on the same seed.

**Weights.** It needs Release 18's local exports (u158, T12s, P1) plus the local t16v3 export
`checkpoints/value-t16v3.npz`, npz sha256 `eaee89ebbf4c752d…` and meta `f702b8c4d0184396…`. Both are pinned in
`scripts/value_swap_seat.PINS_V3`, and `verify` refuses any other bytes before anything loads. Only the meta is
committed; the npz stays a local artifact (Ultra `runs/value-t16v3-v1/t16v3.pt`, pt sha256 `bf71cb92…`, exported with
`scripts/tiles_v3.py export`). No release pin, pinned dependency, `hybrid_serving.PRIMARY` or solo default changes.

**Native build.** The daemon is launched through `scripts/cython_run.py`. With `scripts/_tiles_accel_v3.c` in the tree,
`cython_run` builds the encoder-v3 kernel `catan_ai._tiles_accel_v3` with the engine (`scripts/build_native.py`, manifest
keys `tiles_v3_*`) and refuses to start unless `tiles_value_v3.verify_native_accel_v3` accepts it. No separate step is
needed. The daemon serves float64, which runs t16v3 in NumPy, so the kernel is verified but does not score ladder
decisions. Screens bind float32 and run t16v3 on it.

**Ladder status.** `scripts/openhex_daemon.py --release r19` plays it, but it is opt-in. The default ladder seat stays
`--release r14` and `catanai-r14` keeps playing. No OpenHex bot is registered for Releases 15, 16, R16-VP, 18 or 19
(no OpenHex upload). Jerry's rule is no upload until we beat GoodSettler; Release 18 scores 15.0% vs 3× GoodSettler
against a 25% bar. Each `--release r19` game's `meta.json` records `release: r19` and `value_net` (stem
`checkpoints/value-t16v3`, arm `t16v3`, npz sha256, `encoder: v3`, `trade_answers: value`, `trade_offers: value`,
`placement: value`).

| screen | seeds | field | candidate vs control | lift | one-sided LB | verdict sha256 |
|---|---|---|---|---:|---:|---|
| #484 DEV (`v3-on-vpto-dev`) | 18500000 + 2240 | F-crl (3× catanrl), the gate | Release 19 vs Release 18: 30.87% vs 28.52% | **+2.36 pp** | **+1.31 pp** | `4ffd82b014540112…` |
| | | F-prod (3× Release 18), reported | 27.86% vs 25.00% | +2.86 pp | +1.99 pp | |
| #518 held-out (`v3-heldout-r18`) | 18800000 + 2752 | F-crl, the gate | Release 19 vs Release 18: 31.70% vs 29.02% | **+2.67 pp** | **+1.72 pp** | `f15b989678d4f4fe…` |
| | | F-prod (3× Release 18), reported | 27.73% vs 25.00% | +2.73 pp | +1.94 pp | |

The held-out gate was F-crl only (family of one, one-sided α .05): point ≥ +1.0 pp and LB > 0, the DEV's bar, fixed
before any game and powered at 0.80 for +1.5 pp (σ .31). Ultra, source `05a71cf6` (Codex PASS, clean), Cython,
float32 Accelerate (t16v3 on `catan_ai._tiles_accel_v3`), 28 workers, 44,032 games (11,008 per matchup), finished
23:28 ET on 2026-12-16. There were 0 crashes, 0 truncated games, 0 rejected actions and 0 fallbacks, and the
candidate gained at all four seat positions in both fields. Receipts are on Ultra in
`~/Projects/screen-v3ho/runs/v3-heldout-r18-v1/`: `verdict.json` sha256 `f15b989678d4f4fe…`, `summary.json`
`6d0f81f9dc527f85…`, config sha256 `3f6245c23f995c96…`. Codex streamed all four game files, recomputed the winners
and confirmed the seals. DEV receipts are on Ultra in `~/Projects/screen-v3/runs/v3-on-vpto-dev-v1/` (source
`ff145b28`): `verdict.json` `4ffd82b014540112…`, `summary.json` `b60201277c76ba72…`.

**Offline (a separate claim).** t16v3 passed its offline gate against t16r, a v2 net trained on the same 27.86M rows
with the same recipe (#461, Ultra, gate receipt `284e56cc6b1df1d5…`). Test AUC was 0.7650 vs 0.7634 on T13 (+0.0016,
LB +0.0011), 0.7556 vs 0.7541 on T14b (+0.0015, LB +0.0010), and 0.7650 vs 0.7629 on the reported CatanRL corpus
(+0.0021, LB +0.0014). Log loss also improved. **Calibration is worse.** Ten-bin ECE rose on all three sets: T13
0.00361 → 0.00651, T14b 0.00339 → 0.00531, CatanRL 0.00308 → 0.00513. It was descriptive and not gated. The seat
compares values within a decision, so this does not change the strength result. Do not read t16v3 outputs as
calibrated probabilities.

**Latency.** The Release 19 seat is slower than Release 18 per decision. From the held-out receipts (Ultra, 28
workers, float32, the three opponent seats identical within each field):

| field | Release 19 arm | Release 18 arm | difference |
|---|---|---|---|
| vs 3× catanrl: worker time per game | 6.62 s | 6.66 s | none measurable |
| vs 3× catanrl: our decision p50 / p95 / max | 10.26 / 58.69 / 1,405 ms | 8.04 / 55.30 / 1,386 ms | p50 +28%, p95 +6% |
| vs 3× Release 18: worker time per game | 12.48 s | 11.98 s | +0.50 s (+4%) |
| vs 3× Release 18: decision p95 | 35.70 ms | 34.34 ms | +4% |

Against catanrl the extra think time is a small share of the game's total, which is why wall time per game does
not move. The candidate made about 122 decisions per game in both arms. Against Release 18 the swap adds about
0.5 s per seat per game, so Release 19 is about 3.3–3.6 s of think time per seat per game on Ultra, against Release 18's
2.8–3.1 s. Setup settlement decisions still take up to about 2 s (max 1.52 s per decision in the held-out), inside OpenHex's 60 s
action deadline. The ladder serves float64 NumPy, which is slower than the screened float32 kernel. On the Mini (one process, 8
native self-play games of four Release 19 seats) float64 took 229 s and float32 115 s. The opt-in v3
fast seat (#517, approved, not merged) can land after this PR as a speedup.

**Precision.** As for Releases 15–18: the held-out ran float32 Accelerate; the daemon serves float64. The held-out's
admission (`--admit-only` on the Mini and on Ultra, rc 0) found float64 and float32 traces identical on 8 native
self-play games per seat (seeds 18811008–18811015): `make_r16_vp_to_v3_seat` `f3a2cc6425488c78…`,
`make_r16_vp_to_seat` `5b62885ed41c6fe4…`. Trace equality on 8 games, not a proof on every position. This PR's head
also contains main after the held-out's source (main `af36e6d`, including #487 and #489). On it, the Mini recomputed
the t16v3 seat's traces on the same 8 seeds (`value_swap_seat.traces`, base `..._vh_to_vplace`, cython_run,
`CATAN_TILES_ACCEL=1`). Both float64 and float32 gave `f3a2cc6425488c78…`, the held-out admission hash.

**Differences from the screened seat.** As for Releases 14–18: the arena seat was strict; the ladder seat is
non-strict and records `card_counting.fallback` when it plays the snapshot. The daemon seeds each game's policy from
its game id and `--seed`. No native transfer check was run.

**Rollback.** Stop the Release 19 daemon (it leaves the queue on exit) and run `--release r18` (Release 18 on t15c),
or `--release r16vp` / `--release r16`. `--release r14` (the current default), `--release r15`, `--release r13` and
`--release t9` stay available. No code change is needed.

## Release 20

Release 20 is Release 19 with its value net t16v3 replaced by c01vm everywhere the seat uses a value net. Nothing else
changes: same encoder (v3), base planner, u158 export, P1 setup net, trade answers, trade offers and value placement.
Jerry approved it on the confirmation PASS (2026-12-19 ~23:45 ET: "Let's promote and update documentation").

**What it is.** Every per-game policy is built by
`scripts/value_swap_seat.make_planner(checkpoints/value-c01vm, base=planner_hybrid_158k_d12_ta_value_vh_to_vplace)`,
the Release 19 construction with only the `PINS_V3` stem changed (`openhex_daemon.LADDER_VALUE_SWAP['r20']`; the seat,
base and card-counting entries equal Release 19's). `_build` verifies the c01vm npz and meta against the pin and binds
the v3 net with `tiles_value_v3.bind_planner`, so the four value-net uses (plan scoring, trade answers, our trade
offers, value placement) all move to c01vm. The screened seat was the #517 fast path of the same construction
(`vpto_perf_v3.make_r16_vp_to_v3_fast_seat`). tests/test_openhex_release_seat.py checks that Release 20 differs from
Release 19 only in the value-net stem and pin, that Release 19 is unchanged, that the factory refuses a missing or
mismatched c01vm npz or meta before anything loads, and (with local weights, native) that one full self-play game of
four Release 20 seats matches, move for move, four `make_planner(c01vm)` seats and four fast seats on c01vm at float64,
and differs from Release 19's game on the same seed.

**The net.** c01vm was trained by `scripts/value_arms.py --stream` on `experiments/valtargets/c01vm.json` (#625):
warm-started from t16v3 (pt `bf71cb92…`), one epoch over 59.4M cycle-1 rows (the encoder-v3 roots plus the R19 500k
on-policy data), with auxiliary heads on the pooled token for final VP margin (Huber, weight 0.5) and finishing rank
(4-way CE, weight 0.25). Only the win head is exported and served. The `.pt` is on Ultra in
`~/catan-rank/runs/vt-c01vm/` (pt sha256 `4773d3c9…`); the export is
`~/catan-rank/runs/vt-nets/value-c01vm.{npz,meta.json}`, npz sha256 `4d53cac20f6771ec…`, meta `f0891a7215a308d4…`,
export parity max abs diff 9.7e-7. Both are pinned in `scripts/value_swap_seat.PINS_V3`. Only the meta is committed;
the npz stays a local artifact. No offline AUC or calibration claim is made for c01vm here.

**Evidence.** All at the GoodSettler table: our seat against three qualified C++ Accelerate GoodSettler seats (binary
`7602641203b7fe9c…`, qualification verdict `278a1ce39fc1bcc8…`), our seat rotated through all four positions on every
seed. These are results against the offline accel approximation of GoodSettler, not the live bot.

| screen | seeds | candidate vs control | lift | one-sided LCB | verdict |
|---|---|---|---:|---:|---|
| #624 DEV (`c01v-gs-dev`), disclosed | 1,024 (Mini) | c01v (same data and init, no aux heads) vs t16v3: 16.24% vs 17.04% | −0.81 pp | −2.09 pp | FAIL |
| #628 DEV (`vt3-gs-dev`), disclosed | 23700000 + 2048 | c01vm vs t16v3: 16.97% vs 16.26% (family of 3, α .05/3) | +0.71 pp | −0.47 pp | **FAIL** (+1.0 pp bar); stands |
| #630 confirmation (`c01vm-gs-confirm`) | 24000000 + 7872 | c01vm vs t16v3: 16.92% vs 16.11% | **+0.81 pp** | **+0.35 pp** | **PASS** `e77baa25747db763…` |

The #628 FAIL is not revised: it missed its own +1.0 pp point bar and its LCB was below zero. Jerry then decided
(2026-12-19) that GoodSettler-table confirmations need point > 0 and LCB > 0 with no +1 pp point bar, and ordered one
fresh-seed confirmation sized for about +0.7 pp (power 0.80 at +0.7 pp, σ .248). The confirmation never pools #628's
games. #624 (c01v) is the same retrain without the auxiliary heads and went the other way, so how much of the lift is
the auxiliary targets and how much is seed noise between #624 and #628 is not settled.

The confirmation ran on Ultra (28 workers, Cython, float32 Accelerate, strict trace qualification) from source
`9e71d997` (clean), 62,976 games (31,488 per matchup): 5,328 vs 5,073 wins, 0 truncations, crashes, unhealthy games,
rejected actions, bridge errors or fallbacks. Receipts are on Ultra in
`~/Projects/screen-c01vmC/runs/c01vm-gs-confirm-v1/`: `verdict.json` sha256 `e77baa25747db763…`, `summary.json`
`5c473024bee7d1ed…`, config sha256 `6dfe6178bc0e7416…`.

**Latency.** From the confirmation receipts (float32, fast seat): our decision p50 / p95 / max 5.61 / 30.43 / 1,373 ms
for c01vm against 5.33 / 29.73 / 1,385 ms for t16v3; worker time per matchup 3,971 s vs 3,873 s (+2.5%). These are
float32 arena latencies of the fast seat only. c01vm has the same architecture and tensor shapes as t16v3, so each
served float64 forward should cost about the same as Release 19's, but decision counts and tail latencies can differ
and served float64 latency was not measured for Release 20.

**Precision.** As for Release 19: the confirmation ran float32 Accelerate on the fast seat; the daemon serves the stock
construction at float64. The admission found float64 and float32 traces identical on 8 native self-play games per seat
(seeds 24031488–24031495, strict, no near-tie opt-in), and the native test above shows the stock and fast c01vm seats
agree on one float64 game. Trace equality on a few games, not a proof on every position.

**Differences from the screened seat.** As for Releases 14–19: the arena seat was strict and the ladder seat is
non-strict (it records `card_counting.fallback` when it plays the snapshot), and the daemon serves the stock
construction rather than the #517 fast path.

**Ladder status.** `scripts/openhex_daemon.py --release r20` plays it, but it is opt-in. The OpenHex ladder is not
changed: the default ladder seat stays `--release r14` and `catanai-r14` keeps playing. No OpenHex bot is registered
for Releases 15–20; adding or renaming a ladder bot needs Jerry's separate approval. Each `--release r20` game's
`meta.json` records `release: r20` and `value_net` (stem `checkpoints/value-c01vm`, arm `c01vm`, npz sha256,
`encoder: v3`, `trade_answers: value`, `trade_offers: value`, `placement: value`).

**Rollback.** Stop the Release 20 daemon and run `--release r19` (Release 19 on t16v3), or any earlier seat. No code
change is needed.

## Release 21

Release 21 is Release 20 plus arm C of the combo screen (#636): five rules in front of the Release 20 planner and no
new weights. Jerry approved it as the next default on 2026-12-21, before the official verdict; the verdict passed arm C.

**What it adds** (`scripts/r20_closer_dc.py`, #635; the module docstring has the exact definitions):

| rule | when | what |
|---|---|---|
| `closer` | our true points are 7 or more, in our own turn | An exact search for a win this turn, before every other rule. The engine applies every step. Monopoly counts only the cards public history proves; a knight counts only if it wins by itself. At most 2,000 engine steps, then Release 20 decides. |
| `denial` | an opponent has 8+ public points, or 7 and P(holds a victory-point card) ≥ 0.7 | Reject its trade proposals, rank our offers without it and never confirm a trade with it. |
| `belief` | value rows scored from an opponent's seat | That opponent's hidden development cards enter as expected types from public information, instead of all knights. |
| `stop8` | our public points are 8 or more | No trade offers of our own. |
| `dc` | our discards | Choose the kept hand by value net (`value_heuristics_r16`, arm `dc`). |

**What it is.** Each game's policy is
`r20_closer_dc.make_closer_planner(checkpoints/value-c01vm, rng, 'float64', arm='C')`, the planner of the screened seat
`make_r20_closer_dc_seat` built at float64 (`openhex_daemon.LADDER_CLOSER_ARM['r21']`). The stem, base and card-counting
entries equal Release 20's, so it needs the same local weights and pins, and a missing or mismatched c01vm npz or meta
is refused before anything loads.

**Evidence.** One seat against three qualified C++ Accelerate GoodSettler seats (binary `7602641203b7fe9c…`), all four
positions on every seed, 65,536 games per arm on the same seeds. This is the offline accel approximation of GoodSettler,
not the live bot.

| arm | wins | win rate | vs Release 20 | one-sided LCB | gate | verdict |
|---|---:|---:|---:|---:|---|---|
| Release 20 (control) | 11,040 | 16.85% | | | | |
| A: closer + denial + belief + stop8 | 11,602 | 17.70% | +0.86 pp | +0.44 pp | LCB > 0, α .05/3 | PASS |
| B: dc | 11,399 | 17.39% | +0.55 pp | +0.13 pp | LCB > 0, α .05/3 | PASS |
| **C: A + B (Release 21)** | 11,942 | 18.22% | **+1.38 pp** | **+0.96 pp** | LCB > 0, α .05/3 | **PASS** |
| D: Release 20 without u158 | 10,261 | 15.66% | −1.19 pp | −1.51 pp | LCB > −0.5 pp, α .05 | FAIL |

The gates, seeds (25,000,000 + 16,384) and power were declared before any game. Every arm had 0 rejected actions,
truncations, crashes, unhealthy games, bridge errors and fallbacks. This is a single DEV screen on fresh seeds; there was
no separate confirmation run. C was not tested against A or B, and `closer`, `denial`, `belief` and `stop8` were screened
only together, so their separate effects are unknown.

Run on Ultra (28 workers, Cython, float32 Accelerate) from `c45d01c7` (clean). Receipts are on Ultra in
`~/Projects/screen-combo/runs/combo-r20-gs-v1/`: `verdict.json` sha256 `c6d58c7250360648…`, `summary.json`
`c2ecbc2560d66eed…`, config `31a482038677a165…`.

**Latency.** Screen receipts, float32: our decision p50 / p95 / max 5.61 / 33.38 / 1,764 ms for arm C against
5.87 / 32.28 / 2,179 ms for Release 20. The served float64 seat was timed
on 16 local OpenHex self-play games per seat on the Mini (one process, native engine): p50 / p95 / max 3.2 / 27.7 /
2,255 ms over 14,821 decisions, against 3.0 / 37.9 / 1,472 ms over 15,069 for Release 20 at float64. That is a small sample
on a different table and machine, so it is not comparable with the screen's figures and is not a speed claim. Latency on
the OpenHex server was not measured.

**Differences from the screened seat.**

- *Precision.* The screen ran float32; the daemon runs float64. The screen's admission found identical float32 and
  float64 traces for arm C on 8 self-play games (seeds 25065536–25065543). On 16 local
  OpenHex self-play games (table seeds 300–315, 14,821 decisions), the daemon's bridge at float64 submitted exactly the
  same actions as the screened float32 arena seat. That is agreement on a few games,
  not a proof for every position.
- *Card-counting fallback.* The arena seat is strict. The ladder seat is non-strict: if the event stream cannot be read
  it plays that decision from a snapshot whose opponent hands are estimates. `closer` treated those estimates as proven
  cards when it valued a Monopoly; this release makes them prove nothing. Counted games are unaffected. Release 21's
  strength in fallback decisions was not measured.
- *Opponents.* No game was played on the OpenHex server or against its live bots.

**Ladder status.** Opt-in only. The default ladder seat stays `--release r14`, `catanai-r14` keeps playing, and no bot is
registered for Releases 15–21; adding or renaming one needs Jerry's separate approval. Each `--release r21` game's
`meta.json` records `release: r21` and Release 20's `value_net` fields plus
`closer_dc: r20-closer-dc-v1: closer+denial+belief+stop8+dc`.

**Rollback.** Stop the Release 21 daemon and run `--release r20`. No code change is needed.

## Release 22

Release 22 is Release 21 with its value net c01vm replaced by c02v everywhere the seat uses a value net. Nothing else
changes: same encoder, planner, u158 export, P1 setup net and arm C rules. Jerry approved it on 2026-12-22, after the
confirmation passed.

**What it is.** Each game's policy is
`r20_closer_dc.make_closer_planner(checkpoints/value-c02v, rng, 'float64', arm='C')`: the planner of the screened seat
`make_r20_closer_dc_seat` on c02v, built at float64. In the daemon tables only the value-net stem differs from Release
21. A missing or mismatched c02v npz or meta is refused before anything loads.

**The net.** c02v continues c01vm for one epoch (`experiments/valtargets/c02v.json`, #639) on every row c01vm trained on
plus the training split of Release 20's 500k-game data set (#632), about 90.9M rows in all. It uses c01vm's recipe and auxiliary
heads; only the win head is served. The npz is a local artifact, sha256 `22a49b7c466c6a29…`, on Ultra in
`~/catan-rank/runs/vt-nets/`; only its meta (`fbcfd7aaa69fa93d…`) is committed, and both are pinned in
`value_swap_seat.PINS_V3`.

**Evidence.** One seat against three qualified C++ Accelerate GoodSettler seats (binary `7602641203b7fe9c…`), all four
positions on 7,872 fresh seeds (27,000,000+), 31,488 games per arm. This is the offline accel approximation of
GoodSettler, not the live bot.

| seat | wins | win rate | lift | one-sided LCB | verdict |
|---|---:|---:|---:|---:|---|
| Release 21 (c01vm, control) | 5,606 | 17.80% | | | |
| **Release 22 (c02v)** | 5,848 | 18.57% | **+0.77 pp** | **+0.30 pp** | **PASS** (LCB > 0, α .05) |

The gate, seeds and power (0.80 at +0.7 pp) were declared before c02v existed. The control was changed from Release 20 to
Release 21 while c02v was still training, before any game or offline result. Both arms had 0 rejected actions,
truncations, crashes, unhealthy games, bridge errors and fallbacks.

Offline, c02v ranks positions slightly better than c01vm on Release 20's held-out games (AUC 0.7489 vs 0.7460) and the
same on the older fixed sets (0.7584 vs 0.7584). These checks did not decide the promotion, and no calibration claim is
made.

Run on Ultra (28 workers, Cython, float32 Accelerate) from `768b8f98` (clean). Receipts are on Ultra in
`~/Projects/screen-c02vC/runs/c02v-gs-confirm-v1/`: `verdict.json` sha256 `b4f6c1b6de5f1801…`, `summary.json`
`c6d7a286f902f3d9…`, config `0e0b75f854b74769…`.

**Latency.** Screen receipts, float32: our decision p50 / p95 / max 5.89 / 34.62 / 1,589 ms for Release 22 against
5.70 / 34.27 / 1,781 ms for Release 21. These are float32 arena latencies. Latency of the served float64 seat was not measured for Release 22.

**Not measured.**

- *Strength at float64.* The screen ran float32; the daemon runs float64. The screen's admission found identical float32
  and float64 traces on 8 self-play games. On 16 local OpenHex self-play games
  (table seeds 400–415, 14,924 decisions) the daemon's bridge at float64 submitted exactly the same actions as the
  screened float32 arena seat. That is
  agreement on a few games, not a proof for every position.
- *Live OpenHex.* No game was played on the OpenHex server or against its live bots.
- *Other opponents.* Release 22 was not tested against catanrl or directly against Release 21 at one table.
- *Card-counting fallback.* The arena seat is strict; the ladder seat falls back to a snapshot when the event stream
  cannot be read. Strength in those decisions was not measured.

**Ladder status.** Opt-in only. The default ladder seat stays `--release r14`, `catanai-r14` keeps playing, and no bot is
registered for Releases 15–22; adding or renaming one needs Jerry's separate approval. Each `--release r22` game's
`meta.json` records `release: r22` and Release 21's `value_net` fields with stem `checkpoints/value-c02v`, arm `c02v` and
its npz sha256.

**Rollback.** Stop the Release 22 daemon and run `--release r21`. No code change is needed.

## Release 23

Release 23 is Release 22 with a second value net. Jerry approved it on 2026-12-23 (ET), after the screen passed.

**Which net answers what** (`scripts/two_nets.py`, `ANSWERS`):

| decision | net |
|---|---|
| set up, plan our turn (knight plans included), discard | **plan net**: c02v, exactly as in Release 22 |
| offer a trade, answer an offer, move the robber after a 7 and choose the victim | **turn net**: c02m |

The plan net learned from the ends of turns, so it judges whole plans. The turn net was trained on the position after every
action. On held-out games it reads positions inside a turn better than the plan net and ends of turns slightly worse
(#662), so it never scores one. The two nets' values are never compared: each decision is answered by one net, which scores
every option, "do nothing" included. Every rule of Release 22 stays: closer, leader denial, belief-filled opponent cards, no
own offers at 8+ public points.

**The robber after a 7.** The turn net scores every legal hex and victim: our chance to win, averaged over the cards we
might take. While a rival is close to winning, only choices that block or rob such a rival are considered, if there are any.
The hand-written rule Release 22 uses for this decision still picks the hexes a knight plan tries.

**The net.** c02m starts from c02v and saw 50,000 recorded Release 20 games once (27.9M positions), with targets from the
values of later positions and the result (#662 at `94409577`). It is a local artifact, sha256 `1591cc83fd8748b4…`, on Ultra
in `~/catan-rank/runs/vt-nets/`; only its meta (`57dbf33a5c45c6e5…`) is committed. `two_nets.PAIR` pins both nets
together: if any of the four files differs, the seat is refused before a net is loaded. c02m is not in
`value_swap_seat.PINS_V3`, so no seat can use it as a plan net.

**Evidence.** One seat against three qualified C++ Accelerate GoodSettler seats (binary `7602641203b7fe9c…`), all four
positions on 10,240 fresh seeds (33,050,000+), 40,960 games per arm. This is the offline accel approximation of
GoodSettler, not the live bot.

| seat | wins | win rate | lift | one-sided 97.5% LCB | gate |
|---|---:|---:|---:|---:|---|
| Release 22 (control) | 7,827 | 19.11% | | | |
| turn net for offers and answers only | 8,051 | 19.66% | +0.55 pp | +0.06 pp | PASS |
| **Release 23 (and the robber)** | 8,384 | 20.47% | **+1.36 pp** | **+0.86 pp** | **PASS** |

The gates, seeds and the rule "if both pass, the arm with more wins" were declared before any game. The offline results of
c02m were known by then. All arms had 0 rejected actions, truncations, crashes, unhealthy games, bridge errors and fallbacks.
Run on Ultra (28 workers, Cython, float32 Accelerate) from `7447021d` (clean). Receipts are on Ultra in
`~/Projects/catan-ai-r23two/runs/r23-two-nets-gs-v1/`: `verdict.json` sha256 `11d5027c7b89efe0…`, `summary.json`
`e851943a7c1e32c7…`. The declaration names the seats as they were at that commit. The code was tidied for the release, and
plays the eight games sealed at the screen's admission move for move.

**Latency.** Screen receipts, float32: our decision p50 / p95 / max 6.25 / 34.66 / 1,725 ms, against 5.69 / 33.69 /
1,422 ms for Release 22. Latency of the served float64 seat was not measured.

**Not measured.**

- *How much of the robber's gain needs the new net.* c02v would also differ from the hand-written rule on most hexes.
- *Strength at float64.* The screen ran float32; the daemon runs float64. The two agree on 8 native games, and on one local
  OpenHex game the daemon's bridge submitted exactly the screened seat's actions.
- *Live OpenHex, catanrl, or Release 22 and 23 at one table.*
- *Card-counting fallback.* The arena seat is strict; the ladder seat falls back to a snapshot when the event stream cannot
  be read.

**Ladder status.** Opt-in only. The default ladder seat stays `--release r14`, `catanai-r14` keeps playing, and no bot is
registered for Releases 15–23; adding or renaming one needs Jerry's separate approval. Each `--release r23` game's
`meta.json` records `release: r23` and Release 22's `value_net` fields plus `turn_net`: its stem, npz sha256 and decisions.

**Rollback.** Stop the Release 23 daemon and run `--release r22`. No code change is needed.

## Release 24

Release 24 is Release 23 with look-ahead on its close whole-turn plans. Jerry approved it on 2026-12-23, after the screen
passed.

**What it does** (`scripts/lookahead.py`). Plan search often ends with several plans that are nearly tied. The best plan of each
first move is kept, up to five, if it is within 0.15 log-odds of the served plan. Each is played on 64 times to the end of
our next turn: hidden cards dealt from what our seat knows, all four seats moving with a small fast network, and the same
deals and dice for every plan. The plan net c02v judges the end positions, and half of the difference it sees is added to
the present difference. The best plan is then played. Everything else is Release 23: the turn net still answers offers,
replies and the robber after a 7, and is refused as a judge. The exact search for a win this turn still runs first.

**One pinned set** (`lookahead.check_release`), checked before any net is loaded:

| part | file | pinned by |
|---|---|---|
| plan net c02v | `checkpoints/value-c02v.npz` + meta | `two_nets.PAIR` |
| turn net c02m | `checkpoints/value-c02m.npz` + meta | `two_nets.PAIR` |
| playout network | `checkpoints/fastroll-1m.bin`, sha256 `709e92cabbeeca07…` | `lookahead.NET_SHA256` |
| playout library | sources in `native/lookahead`, sha256 `49b11903ebba5b9c…` | `lookahead.SOURCES_SHA256` |

The library is compiled on the machine that plays: `python scripts/lookahead.py build` (needs clang++ on Apple silicon). The seat
refuses to start if a file is missing or different, if the sources are not the screened ones, or if the library is missing
or was built from other sources. Each seat holds its own copy of the checked network from its construction, so a file that changes
or disappears during a game has no effect on it. The weights are never committed; copies with a hash list are in `~/catan-rank/runs/vt-nets/`
on Ultra and on the Mini. `checkpoints/fastroll-1m.meta.json` says where the network comes from: one million self-play games from
random play, no other bot in training.

**Evidence.** One seat against three qualified C++ Accelerate GoodSettler seats (binary `7602641203b7fe9c…`), all four
positions on 8,704 fresh seeds (36,000,000+), 34,816 games per arm. This is the offline accel approximation of GoodSettler,
not the live bot.

| seat | wins | win rate | lift | one-sided 95% LCB | gate |
|---|---:|---:|---:|---:|---|
| Release 23 (control) | 7,235 | 20.78% | | | |
| **Release 24** | 7,477 | 21.48% | **+0.70 pp** | **+0.25 pp** | **PASS** |

The gate and seeds were declared before any game. The two-sided 95% interval is about +0.2 to +1.2 pp, so the gain may be small.
Both arms had 0 rejected actions, truncations, crashes, unhealthy games, bridge errors and fallbacks. Look-ahead changed 3.5 plans a
game, and all 123,201 changed plans were played. Run on Ultra (28 workers, Cython, float32 Accelerate) from `1f33f0e8` (clean).
Receipts are on Ultra in `~/Projects/catan-ai-lookahead-run/runs/r23-lookahead-gs-v1/`: `verdict.json` sha256 `9dc474e79d44e89c…`,
`summary.json` `acfbb25eb8e24367…`. An earlier screen of look-ahead on Release 22 (#664) hung and gave no result; the cause, a
bank count of −1 read as 255, is fixed and tested.

**Latency.** Screen receipts, float32: our decision p50 / p95 / max 6.2 / 107 / 1,560 ms, against 6.4 / 35 / 1,412 ms for
Release 23. Latency of the served float64 seat was not measured.

**Not measured.**

- *Strength at float64.* The screen ran float32; the daemon runs float64. The two agree on 8 native games.
- *Live OpenHex or catanrl.*
- *Other settings.* One playout network, one depth, one weight. In the playouts every seat plays like that network, not like
  GoodSettler.
- *Card-counting fallback.* The arena seat is strict; the ladder seat falls back to a snapshot when the event stream cannot
  be read. A decision for which no deal fits our estimate keeps Release 23's plan and is counted.

**If a playout cannot go on,** the arena seat raises an error with the position, so a fault shows in a screen. The daemon
(`make_release24_planner(..., live=True)`) plays Release 23's plan for that decision, writes one line to its log that starts with
`LOOK-AHEAD FAILED` and holds the position, and counts it. This did not happen in the screen. Any other error still stops both.

**Ladder status.** Opt-in only. The default ladder seat stays `--release r14`, `catanai-r14` keeps playing, and no bot is
registered for Releases 15–24; adding or renaming one needs Jerry's separate approval. Each `--release r24` game's
`meta.json` records `release: r24` and Release 23's `value_net` fields plus `lookahead`: settings and hashes.

**Rollback.** Stop the Release 24 daemon and run `--release r23`. No code change is needed.
