# End-turn audit for #172

Production and the 158k hybrid both chain actions. Investigate when to **save resources** before encouraging more spending. Greedy often stops where our pickers trade. Disagreement alone cannot establish which play wins.

## Trace-matched games

Two #283 boards (14862000 and 14862001), all four candidate rotations against three Greedy seats per arm. All 16 games reproduced the pinned action hashes with zero fallbacks or truncations. Count each explicit endTurn, including forced passes. A turn ending in victory without a pass is outside this sample. Count successful paid builds, purchases, development plays, bank trades and confirmed trades. Exclude rolls, proposals, free roads and mandatory effects.

| Observed turns | Production | Hybrid | Greedy opponents |
|---|---:|---:|---:|
| Explicit passes | 113 | 124 | 714 |
| Two or more counted actions | 51 | 57 | 305 |
| Road available at pass | 15 | 17 | 36 |
| Development purchase available | 4 | 0 | 2 |
| City or settlement available | 0 | 0 | 0 |
| One bank trade unlocks a road | 7 | 11 | 68 |
| One bank trade unlocks a card | 2 | 5 | 26 |
| One bank trade unlocks a settlement | 0 | 0 | 2 |
| Spending sequences scored | 287 | 359 | 1,151 |
| Passes where T12s preferred spending | 1 | 5 | 65 |
| Predicted advantage above 1 percentage point | 1 | 1 | 25 |

Categories overlap. Unlock means the action type was unavailable directly. Of turns containing a bank trade, 17/24 production and 25/31 hybrid turns had a later paid build or purchase. Both agents reached seven counted actions in a single turn.

From the actor's filtered view, compare passing with direct purchases and builds and every single bank or port conversion followed by a purchase or build. All 1,797 alternatives scored. None showed an immediate win in the projection. This omits playing cards, negotiating trades, multiple conversions and longer continuations. Reconstructed states and the raw production T12s sequence scores omit planner adjustments. These are predicted differences on two boards, with no estimate of actual win-rate impact. The planner may never have shortlisted the alternatives.

Both large candidate disagreements were bank trade → development purchase. Production passed at seed 14862001, rotation 1, turn 46 (+3.80 points projected for spending). Hybrid passed at 14862000, rotation 2, turn 43 (+2.50). Its four smaller disagreements were roads, each below 0.21 points. T12s also preferred spending fairly often on Greedy passes, so forcing its choice is risky.

## Greedy DEV context

Across 20 pinned #229 shards and 2,020 Greedy games, 128,591 passes included 9,749 with a build or purchase available. Overlapping counts were 9,384 roads, 351 development purchases, 14 cities and 3 settlements. A bank trade was available on 28,306 passes.

On the reused #203/#278 panel of 102 games × 16 eligible decisions, compare the production picker before expansion and trade overrides with the 158k ranked picker. These are matched positions from Greedy games, separate from the full-agent traces above.

| Greedy decision | Production | Hybrid |
|---|---:|---:|
| Continued, picker stopped | 90/1,225 | 39/1,225 |
| Bought development, picker stopped | 40/339 | 7/339 |
| Built settlement, picker stopped | 4/148 | 0/148 |
| Built city, picker stopped | 0/101 | 0/101 |
| Stopped, picker continued | 252/407 | 170/407 |
| Stopped, picker traded with bank | 151/407 | 82/407 |

Hybrid minus production for stopping when Greedy continued was −4.16 percentage points (exploratory 95% interval −5.54 to −2.87). For bank trades when Greedy stopped it was −16.95 points (−20.86 to −13.19). Resample whole paired games with replacement 5,000 times using NumPy default_rng(172), recompute pooled rates and take percentile intervals. This selected DEV panel measures agreement only.

Next, separate bank trades that immediately enable spending from speculative conversions. Compare passing to the best complete continuation, tracking next-turn city and settlement affordability. Test deferral and bank-to-card coverage separately on fresh rotated games before changing serving.

## Reproduction

Mini ran clean revision aba45afde9bc515a88f3e77c8f9cb72b59be4c1c in 103.16 seconds with two Cython workers, one thread per numerical library and PYTHONHASHSEED=0. Use the #283 policy assets. In a clean checkout with an unused runs directory, copy END_TURN_172_REFS.json verbatim to runs/refs.json and run the following with the project Python. The panel command needs the control.json and pick2.json directory and the #229 cache root.

```sh
python scripts/cython_run.py -- python -m scripts.joint_end_audit runs/audit1.json
python -m scripts.joint_end_panels "$PICK_ROOT" "$CACHE_ROOT" runs/checked.json
```

Original local SHA-256 receipts (elapsed time and source change on replay)

- audit1.json `accd624bc2fe6c552d7f4e919c81e3fff3a6aa340a238e5f06b6dd9fa8c2edd7`
- checked.json `5ba6d1fa56a3a2f9bb9a6c58d709ef8f4621d5e25a9f2f35ed35928a149fae35`
