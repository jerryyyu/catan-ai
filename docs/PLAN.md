# Plan: from a validated planner to a competitive agent

Written 2026-10-31 from the audit of this repository against the shengji
workflow and Felix Rieseberg's ambition framing (speed, altitude, depth, range).
Each lane has an owner surface, a cheap first test and a numeric bar written
before it runs. A failed bar parks the lane; it does not get retuned on the
boards it was opened on.

## Outcome goal

A frozen bot that, within 2 s per decision on one core:

1. improves on the served default through successive held-out promotions,
   each paired against the bot it replaces over a four-seat rotation on reserved
   boards (now `planner_parameter`, promoted 2026-11-01), and
2. wins at least 25% of four-player games at a table of three experienced
   humans under a predeclared, randomized candidate/control design.

Target: first quarter of 2027. The number is deliberately unreasonable; the
bars below are the honest steps toward it.

## Next steps after Release 23 (2026-12-23)

Release 23 (Release 22 plus a turn net; [CONTRACT](CONTRACT.md), [Release 23](AI_POLICIES.md#release-23)) is the current
production release. It wins 20.5% at the 3× accel GoodSettler table (+1.36 pp over Release 22, LCB +0.86, #663), still short
of the 25% bar for an OpenHex upload. New candidates should use Release 23 as their control. Release 24 (Release 23 with
look-ahead, 21.5%, +0.70 pp, LCB +0.25, #670) is a candidate with approval pending; once approved it becomes the control.

1. **One net instead of two.** Train the next value net on the 500k Release 22 games, on ends of turns and on positions
   inside turns together, and replace the pair if it is not weaker.
2. **Screens declared against an earlier release** keep their declared control: r20-vpure (#637, Release 20) and the
   u158 ablation (#649, Release 21). Their results describe that release: test a change on Release 23 before promoting it.
3. **Keep u158 for now.** Release 20 without it lost 1.19 pp (LCB −1.51) and failed its −0.5 pp non-inferiority gate
   (#636). #649 asks which of its two jobs matters.
4. **Repeat the value cycle.** Two retrains on newer on-policy games have each confirmed a gain (c01vm +0.81 pp,
   c02v +0.77 pp).
5. The Release 20 list below still stands where it is open: the joint value + prior update and the GoodSettler-gap
   diagnostics.

## Next steps after Release 20 (2026-12-19)

Release 20 (Release 19 on the c01vm value net; [CONTRACT](CONTRACT.md), [Release 20](AI_POLICIES.md#release-20)) is
then the production release. The gap that matters is GoodSettler: Release 20 wins 16.9% at the 3× accel GoodSettler
table against a 25% bar for any OpenHex upload. The OpenHex ladder is unchanged (`catanai-r14`); a new ladder bot needs
Jerry's separate approval. Next, in order, each with a predeclared DEV comparison, power block and bar:

1. **A joint value + prior update.** The cycle-1 retrains moved one head at a time and each moved little: the value
   retrain c01vm is +0.81 pp (#630), and the c01 search head as the re-rank prior alone was −0.15 pp, LCB −1.43 (#627,
   `c01h-gs-dev`, FAIL; receipts Mini `runs/c01h-gs-dev-v1/`). Train and screen the value net and the prior together on the same data as one candidate
   against Release 20.
2. **Iterated data generation with Release 20.** Generate the next on-policy corpus with Release 20 as the producer
   (rows written during generation, no replay), warm-start the next value (and prior) from c01vm, and screen against
   Release 20 at the GS table: the shengji-style generation loop, one producer per cycle.
3. **GoodSettler-gap diagnostics.** Find where the 16.9% loses before adding mechanisms. Today's negative results bound
   the search: hand-written trade and expansion rules on Release 19 (#629, `trade-rules-gs-dev`) all lost at the GS
   table, A −1.64 pp (LCB −2.81), A+B −1.34 pp (LCB −2.52), A+B+C −2.95 pp (LCB −4.13) against 16.13% for Release 19 (family of 3 at α .05/3, FAIL; receipts Ultra
   `~/Projects/screen-trA/runs/trade-rules-gs-dev-v1/`);
   and the prior-head swap above (#627). The c01v retrain without auxiliary heads was −0.81 pp (#624). Start from loss
   attribution on the confirmation's 62,976 games (phase, resource flow, trade acceptance, expansion timing vs
   GoodSettler) before declaring the next rule or net.

## Diagnosis the plan answers

- Thirty-plus lanes have run; three passed. All were hand-written changes to a
  shallow public-information planner with a hand-weighted leaf. The one strength
  success is the lane where a fit, not a person, chose the numbers.
- The standard DEV screen (8 or 16 boards per panel) had a zero-null minimum
  detectable effect of 7 to 22 pp against a 5 pp bar, and far less than even
  odds of clearing the bar at a true +10 pp. Many parked lanes were never
  measurable. A game costs one to two seconds, so a 5 pp screen is an hour.
- The learned baseline that regressed trained on 1,408 games with a linear
  model. The field's reference result used hundreds of millions of decisions.
- The only external judge is depth-2 Catanatron, which faulted on about 1.4% of
  held-out clusters and is not a strong player.

## Standard comparison (from 2026-11-01)

## Evaluation policy (owner decisions 2026-11-10; supersedes the table list below for new predeclarations)

- **Control:** the served bot (`planner_pv2_tiles`) holds the control seat.
- **No heuristic tables.** The tactical (3× Tactical) and mixed (Builder, Tactical,
  Expander) tables are dropped from new gates ("we don't need to eval against
  builder, tactical, expander"). Results already recorded under them stand.
- **Tables for new screens and held-outs:**
  - self: three copies of a strong internal bot;
  - a seeded, paired JSettlers table (`scripts/jsettlers_paired.py`; all-SMART, patch v2), now a screen-stage
    table rather than held-out only.

  STAC POMCP-TS-CR with trading stays the headline external measurement. The STAC negotiator table is not part of
  the promotion bar (owner decision 2026-11-11); run it only when asked.
- **Variance floor relaxed** to a declared `variance_floor: 0.10` for paired-normal gates with at least
  512 seeds per table (PR #63). The synthetic calibration passes at .10 for 512 and 1,124 seeds; a
  floor of 0 fails it on skewed nulls, which the floor protects against. Each config states its floor
  and its calibration receipt must match. Receipts already judged with the .25 floor keep their verdicts.
- **No human pilot yet**; there are no human players.
- **Exact search may use up to 5 s per decision at data-generation time** (expert iteration).
- Sizing: plan held-outs at a fraction of the weakest table's DEV point estimate, not the DEV alternative.

The owner retired Catanatron as a gate on 2026-11-01: "improve vs our best".
Until 2026-11-09 every new candidate was screened paired against the served
`planner_parameter`, which held the control seat, on three tables:

- **tactical**: three Tactical opponents (continuity with past screens);
- **mixed**: Builder, Tactical and Expander (style diversity, including players
  that never trade);
- **self**: three `planner_parameter` opponents at the time; later configs used
  three `planner_offer_accept` (the previous served bot), not copies of the
  current control. This is the table that most
  resembles playing our best, and it tests whether a gain survives against an
  opponent of the same strength.

Each lane still predeclares its bar, gates and `power` block before any game.
The default bar is +5 pp paired lift on every table, with zero truncations and
the 2 s step and 10 s turn limits. A pass on all three tables earns a held-out
run with LCB > 0 against the served default, and a held-out pass is what a
promotion needs. Past Catanatron results and the adapter code are kept, but no
new comparator work or external screen is planned.

## Lanes in order

### 0. Protect the live family, then read it (now)

- No heavy work on the host until the supervisor exits. Run the family reader
  once on sealed output. Record the result, including an external-panel fail
  on faults if that is what the reader says, as a ladder row.
- Bar: none. This is bookkeeping of a predeclared run.

### 1. Fix the instrument (this week)   DONE in code, pending first use

- `catan_ai.power` admits a screen only if, at its declared
  `alternative_effect` and `planning_sigma`, every panel clears the configured
  gate (point bar, plus the LCB margin when an LCB gate is set) with family
  probability at least `power`. Summaries record cluster SD and a zero-null
  MDE as descriptive sensitivity only. `scripts/screen_power.py` reports past
  receipts and recommends cluster counts with the same admission rule.
- Correction after Codex's review of PR #2: the first version planned against
  zero and was used by the three rescreens below. Their verdicts stand as
  declared; their `power` blocks overstated power to clear +5 pp, and the
  evaluator now refuses that legacy block.
- Predeclared rescreens of two parked but unchanged candidates under a powered
  design: `experiments/finish-powered-dev.json` and
  `experiments/opening-search-powered-dev.json` (512 clusters per panel, fresh
  seeds 1600000 to 1603511, planning sigma .40). Bar unchanged: +5 pp in both
  panels, zero truncations, 2 s step, 10 s turn.
- Cost: about 8,200 games per rescreen, under an hour at cap 4 after the
  family finishes.

### 2. Loss attribution from games already played (days)   PASS 1 DONE 2026-10-31

- Read the 12,800 completed tactical-panel games in
  `runs/economic-parameters-tactical-heldout-v1.json` and the external panel
  once sealed. Attribute candidate losses by game phase, seat, robber exposure,
  discard events, award swings and final two-point races. Hold out one panel to
  check that the ranking of causes replicates.
- Bar: a ranked list of loss causes with effect sizes whose top three agree
  across the two panels. This produces lanes; it is not itself a strength claim.
- Memory note: the reader peaked at 5.7 GB on this file. Stream it.

### 3. Engine throughput (two weeks)

- Unreasonable target: 10,000 complete bot games per minute on this host.
  Current rate is near one per second. Candidates: a Rust engine behind the
  existing action protocol, or a batched array engine. Verification is
  differential: 10,000 seeded Python games replay to identical outcomes and
  identical legal-action sets at every step.
- Bar: identical replay on 10,000 seeds, then throughput measured on a fixed
  workload. This unlocks lanes 4 and 5; it is not a strength claim.

### 4. Learned value and policy from self-play at scale (weeks)

- Train a small network on millions of self-play positions to predict final
  win probability and a policy prior over action families. Use it as the
  planner leaf and as the rollout policy of the existing root search.
- First bar, offline: held-out AUC for win probability beats the economic
  leaf's ranking on the same positions. Second bar: a powered DEV screen against
  the served default on the standard tables at +5 pp. Third: a reserved held-out
  family.
- This is the lane that produced shengji's largest gains. Everything before it
  is preparation.

### 5. Exact finish search

- When any player reaches eight points, enumerate purchase and build sequences
  over the next two to three turns under the dice distribution with the belief
  sampler, and pick the sequence maximizing win probability.
- The powered rescreen measured the existing finish candidate at about +2 to
  +2.5 pp, with approximate intervals below +5 pp. That measured effect, not
  the terminal-margin share from loss attribution, is why this lane ranks
  below lanes 4, 6 and 7. The exact search is a new candidate with its own
  config.

### 6. Trading as negotiation

- Replace the once-per-turn one-for-one offer with bundle offers priced by own
  gain minus help to the current leader, and a per-opponent acceptance model
  fitted from observed responses. Humans beat bots at this step, so it is
  where human transfer lives.
- Bar: acceptance rate and paired lift on the mixed panel under a powered
  screen.

### 7. Leader denial

- Add all three opponents' victory threats to the evaluator: robber targeting,
  trade refusal to the leader, blocking roads. The current leaf maximizes own
  value only.
- Bar: powered DEV screen, +5 pp both panels.

### 8. Judges   RETIRED as a gate 2026-11-01; reopened as information 2026-11-07

- The owner retired external benchmarking as a gate: the standard comparison is
  the served default (above). The two external held-out runs both failed the
  zero-fault rule (legality mismatches, then solver timeouts in long games),
  and the second run's descriptive read showed the fitted planner ahead by
  +6 and +15 pp.
- Reopened 2026-11-07 as a descriptive ladder with a predeclared retirement
  rule (win share >= .50 with LCB > .40, alone vs three copies): Catanatron
  depth 2 .488, depth 3 .455, JSettlers2 robots .373 (512 games each; see
  `docs/CONTRACT.md`, "External benchmarks"). None retired. JSettlers plays
  through `tools/jsettlers` on its own server; Colonist.io is excluded by its
  terms. Settlers-RL remains unbenchmarked (its simulator would need a rules
  audit before checkpoint reuse).
- The self table is the red-team lane: candidates play against the served bot.
- Human transfer stays gated on an authorized platform route; local pilots
  continue.

## Repository hygiene done in this pass

- Ruff configuration, `.python-version`, GitHub Actions CI: lint and pytest on
  the pure Python engine, pytest on the forced Cython engine, web ESLint, build
  and unit tests, and Playwright browser tests. Solver-group tests (z3) still
  skip in CI. The remote and branch protection are the owner's call.
- Vitest scoped to unit tests; trade-form logic extracted and tested.
- `docs/results/registry.json` and `LADDER.md` generated from receipts;
  rebuild after every completed run.
- `docs/CONTRACT.md` for the current state; this file for the plan;
  `experiments/README.md` remains the chronological record.

## Not yet done

- Archiving completed runs with SHA256SUMS outside the working tree.
- Splitting the historical ladder out of `experiments/README.md`; the generated
  ladder covers receipts, not the prose decisions around them.
