# Shared control bank for paired OpenHex screens

Status: proposal plus implementation, 2026-12-16. Nothing has been run. Jerry approved the idea ("Yes", 2026-12-16).
Jerry approved the section 5 seed-policy change on 2026-12-16 ("we can always do a validation on fresh seeds").
Codex has not approved it, nor any banked strength screen or launch (HOLD on #493 at 02bf4453). The pilot below is a
replay only.

## 1. The problem

A paired DEV screen plays the candidate and the control on the same seed block, 4 rotations each, and pairs the
per-seed win shares (`tools/openhex/arena.pair`): `d_s = c_s - k_s`, point = mean(d), SE = max(0.25, sd(d)) / sqrt(n),
one-sided LCB at the family alpha. Many screens replay the same control (for example R16 against 3x catanrl
tight-batch) on fresh seeds. In a screen with one gated control, half the games repeat a control that was already
measured. A bank lets a screen pair against sealed control games on the same seeds instead of replaying them.

Today's rules this touches:

- **Fresh seeds.** Each screen declares a seed block that overlaps no other declared block on any branch
  (`scripts/check_seed_blocks.py`, Codex HOLD #86). Screens are therefore independent.
- **Multiplicity.** Arms of one screen sharing one control form a declared family, Bonferroni `.05 / multiplicity`
  (`check_power`). value-heuristics-r16-dev already ran three arms (DC, TO, RB) against one `crl-ctl`.
- **Producer identity.** `pair` requires the same source head, backend, OpenHex pin, seeds and admission seal.

## 2. Measured variance

Per-seed shares from every sealed `crl-*` / `crl-ctl` pair on this machine (catanrl opponents; `n` seeds):

| screen (arm) | n | sd(c) | sd(k) | paired sd(d) | implied rho(c,k) |
|---|---|---|---|---|---|
| r17-heldout (TO) | 2880 | .216 | .212 | .280 | .15 |
| value-heuristics-r16-dev (TO) | 2368 | .218 | .216 | .280 | .17 |
| value-heuristics-r16-dev (RB) | 2368 | .216 | .216 | .247 | .35 |
| openhex-critic-a2-confirm (A2) | 2560 | .171 | .175 | .208 | .28 |
| prior-cap-po-dev | 1024 | .207 | .200 | .219 | .42 |
| r17-dc (DC) | 2816 | .219 | .220 | .197 | .60 |
| value-heuristics-r16-dev (DC) | 2368 | .216 | .216 | .172 | .68 |
| prior-cap-158k-dev | 1024 | .194 | .193 | .124 | .80 |

Two regimes. A candidate that changes many decisions (TO, RB, A2) shares little with the control beyond the board
(rho .15 to .35); its paired SD is .25 to .28, near the .30 we plan at. A candidate that rarely triggers (DC,
prior caps) plays many games identical to the control because the engine is deterministic, so rho is .6 to .8 and
the paired SD is .12 to .20. The .25 floor then removes most of that gain.

## 3. Three designs

Notation: `n` screen seeds, per-seed SD `sigma` ~ .215 per side, `c` canary seeds (section 6), K = screens per bank
block after the one that produced it.

### Design 1: one fixed bank on reserved seeds, reused without limit

- **Cost:** a banked screen plays `n + c` seed-blocks of games instead of `2n`. At n = 2304, c = 32 it plays 50.7%
  of today's games.
- **Variance:** identical to today. It is the same paired estimator on the same seeds, and the banked games are the
  same games (the pilot tests this).
- **Correlation across screens:** two screens sharing the bank share the control half of `d`. With seat outcomes
  exchangeable given the seed, `corr(dbar_1, dbar_2) = 1/2`, whatever the board effect. This is the same correlation
  the three value-heuristics-r16-dev arms already had against one control.
  - **Caveat:** the 1/2 holds only under conditional exchangeability. Given the seed, the two candidates' games must
    be exchangeable with each other and with the control's. A candidate that plays many games identical to the
    control (rare-trigger arms) breaks this, and the true correlation can differ from 1/2 in either direction.
  - **K is fixed in advance:** the figure describes a fixed K declared before any game. It does not justify adaptive
    reuse, meaning extending K, or choosing whether to bank, after seeing results.
- **What correlation does and does not do:** each screen still has false-pass probability alpha, and Bonferroni
  stays valid under any dependence, so expected false passes are unchanged. What changes is clustering: if the bank
  is unluckily low, every screen on it looks better together. At alpha .05 and rho .5, P(both of two null screens
  pass) is .0124 (independent: .0025). For four null screens on one bank, P(at least one) is .144 (independent .186)
  and P(at least two) is .041 (independent .014).
- **Seeds:** all candidates play the same boards forever. The fresh-seeds rule is gone for candidates, the bank turns
  into a de facto benchmark, and selection effects (section 4) accumulate without limit.

### Design 2: rolling banks, each block reused by at most K screens (recommended, K = 3)

- **Cost:** the same per banked screen as design 1 (about 51% of today's games for a screen with one gated control).
  Over a block's life (one producing screen plus K banked, each banked screen paying its canary c), cost is
  (2n + K(n + c)) / (K + 1) per screen. At n = 2304, c = 32, K = 3 that is 2904 seed-blocks against 4608: about
  37.0% below today. A block retires after K banked uses and the next screen plays its control fresh on new seeds,
  which seeds the next bank.
- **Variance:** identical to today.
- **Correlation:** about 1/2 (under the exchangeability caveat above) within a cluster of at most K + 1 = 4 screens,
  0 across clusters. The worst-case clustering is
  the four-screen figure above. It is bounded, never compounding.
- **Seeds:** candidate seeds stay unique to a cluster of at most 4 screens, not across all screens forever.

### Design 3: unpaired comparison against a large control pool

- **Estimator:** the candidate plays fresh seeds; the control mean comes from a pool of M seeds.
  `Var = sigma_c^2 / n + sigma_k^2 / M`.
- **Variance:** effective per-seed SD from the table above.

| arm | paired (today) | unpaired, M = n | unpaired, M = 4n | unpaired, M -> inf |
|---|---|---|---|---|
| TO | .280 | .307 | .243 | .218 |
| RB | .247 | .305 | .241 | .216 |
| A2 | .208 | .245 | .192 | .171 |
| DC | .172 | .305 | .241 | .216 |
| prior-cap-158k | .124 | .274 | .217 | .194 |

- **Honest reading:** with a pool of 4n or more, unpaired is as good as or better than paired for candidates that
  change many decisions, and worse for rare-trigger candidates (before the floor). Candidate seeds stay fully fresh,
  and cross-screen correlation is small (about `(sigma_k^2/M) / Var`, so .20 at M = 4n).
- **Why not now:**
  1. It needs a new two-sample inference, a new floor rule and new power planning in calibrated code
     (`catan_ai.power`, `tools/openhex/arena.pair`).
  2. It needs a pool of 4n or more control seeds under one exact identity. Section 6 shows identities change between
     builds today, so such pools do not exist.
  3. It throws away the common-random-numbers gain on the candidates we screen most often (small, targeted changes).
- **Follow-up:** a control-variate estimator (pair on the n banked seeds, then correct with the pool mean) dominates
  both. It is worth proposing if pools ever exist.

## 4. Selection effects

The bank's control games were already seen: the producing screen's verdict published their mean, and anyone could
read the rows.

- **Choosing a bank because its control looks weak (bank shopping).** Rule: a banked screen uses the oldest
  unexhausted bank of matching identity, with the next use index. The bank is named in the declaration before any
  game.
- **Choosing a lucky sub-block.** Enforced: the screen's seed block must start at the bank's first seed (prefix rule
  in `control_bank.open_bank`).
- **Tuning a candidate on bank seeds.** Rule: bank seeds are quarantined. They are never used for training data,
  diagnostics, probes or per-seed inspection while the bank has uses left. Data blocks already never overlap
  evaluation blocks (`check_seed_blocks`).
- **Correlated passes reaching promotion.** Rule: held-out, confirmation and promotion screens never use a bank. They
  play a fresh control on fresh seeds. A lucky bank can make several DEV screens pass together, but each must then
  pass on independent seeds before anything ships.

## 5. Rule changes requested (Jerry approved 2026-12-16; Codex review pending; nothing is weakened silently)

1. **Fresh seeds (`check_seed_blocks`).** A banked DEV screen may declare a seed block that overlaps:
   - its bank's source declarations;
   - at most K - 1 other declarations pinning the same bank.

   Every other overlap still fails. `check_seed_blocks.py` is unchanged and will list these overlaps; the
   declaration's `seed_check` must name each one. `scripts/control_bank.py uses BANK` counts the declarations pinning
   a bank on every remote ref. It reads them with `check_seed_blocks`' batched Git reader.
   - **Counting:** identical copies of one declaration count once; distinct declarations count separately, even at
     the same path.
   - **Failures (rc 1):** more than K distinct declarations, two distinct declarations sharing a use index, or a use
     index outside 1..K.
   - **Fails closed (rc 2):** any Git read failure, including no remote refs, a missing ref, or a missing tree or
     blob. With `--tree`, a root that has no readable `experiments/` directory also fails closed; an existing empty
     directory counts zero uses.
   - **Non-integer use:** a use index that is not an integer in 1..K (a list or a boolean, for example) is reported
     under `invalid_use_indices` and fails with rc 1.

   Run it with the seed check before launch.

   **Replay-only declarations (`seed_reuse` marker).** A declaration that only re-plays games that already exist (a
   control-bank determinism pilot) still declares the seeds it replays, so seed scans see them, and marks them:

   ```json
   "seed_reuse": {"kind": "control-bank-replay", "source": "experiments/<source>.json", "bank_sha256": "<64 hex>"}
   ```

   `scripts/check_seed_blocks.overlaps` handles the overlap. Every declaration's freshness test and the CLI call it.
   - **Who may carry it:** the marker is honoured only on a replay-only declaration. That means
     `kind: openhex-control-bank-pilot`, a `control_bank` block whose `sha256` equals the marker's `bank_sha256`, and
     no `matchups`, `gates` or `role`. A marker copied onto an ordinary arena declaration is ignored, so its overlaps
     still fail.
   - **Exempt:** only the pairing of the marked replay and the exact source it names, in either direction, and only
     while every interval the replay declares lies inside an interval of that source.
   - **Per declaration instance:** permission is decided for each distinct declaration (name plus content) on each
     tip, never merged by file name. Containment is checked against one actual instance of the source. An unmarked
     or differently marked variant of the same name on another tip keeps its conflicts. A marker whose source is not
     exactly `experiments/<name>.json` (a nested path, for example) is not a marker.
   - **Still fails:**
     - an unmarked overlap;
     - a marker naming another source, another `kind`, or a missing or malformed `bank_sha256`;
     - a replay interval reaching outside its source;
     - any overlap with a third declaration.
   - **Replay refuses a pilot whose marker** is not a valid `control-bank-replay` marker carrying its bank's
     `sha256` (`control_bank.replay`).
   - **Scope:** a banked strength screen never uses this marker. Its overlap with a bank's source is governed by rule
     1 above.
2. **Multiplicity.** Screens sharing a bank are not merged into one family. Each keeps its own declared multiplicity
   and alpha. The 1/2 correlation and the clustering figures in section 3 are the documented cost. (The alternative,
   Bonferroni over K + 1 screens, would cost more power than the bank saves.)
3. **Held-out stays fresh.** `control_bank` is accepted only on `role: dev` declarations. Held-out, confirmation and
   promotion screens must play their control fresh. (Today the code enforces only the DEV role; the stage is a
   declaration and review rule.)
4. **Quarantine and bank choice:** as in section 4.
5. **Producer identity.** `pair` today requires one source head for candidate and control. A banked control comes
   from an older head. The bank replaces the head check with:
   - the exact control identity (section 6);
   - a canary replay at the screen's head that must be bit-identical.

   This is a real change in what "same producer" means and is flagged for review.

## 6. Identity, sealing and the canary

**Identity** (`control_bank.control_identity`). Any field that differs is a bank miss: the screen refuses, and the
control is played fresh in a new declaration. The fields are:

- the control spec and the three opponent specs;
- each seat's sealed admission identity, with artifact pins resolved to {stem, npz, meta} sha256 (a screen may pin
  more artifacts, never fewer or different ones);
- the economic binding: Cython-bound `model_hash`, Python checkpoint sha and compatibility-trace sha;
- the tiles precision (float32), Accelerate flag, kernel binary sha256 and each control seat's attestation;
- the catanrl release probe;
- the OpenHex pin, engine backend, state copy, ladder config, `max_actions` and `PYTHONHASHSEED`;
- seeds and rotations, through the rows the bank holds.

**Finding.** The two sealed R16 control receipts (value-heuristics-r16-dev at a1b2605 and r17-heldout at f1ac032)
have the same Python checkpoint and compatibility trace, but different Cython-bound `model_hash` and Accelerate
binary sha256. Strict identity therefore hits only within one build.

**Q1 for Codex and Jerry:** should identity use the content-level fields instead of the two build hashes?
- the Python checkpoint sha and compatibility trace in place of the local checkpoint file sha;
- the kernel source sha plus the float32 attestation in place of the `.so` sha.

In both cases the canary would be the behavioural guard. This is not implemented; the code is strict.

**Seal.** A bank is a JSON receipt with `status: DONE` and `content_sha256` over its canonical content. It holds:
- the stripped rows (outcome fields, no timing or diagnostics);
- the sources (path, file sha256, config sha, head);
- the first source's declaration (for the replay pilot);
- `max_screens` K.

It is published exclusively (never replaced). A declaration pins the file sha256, so any byte change refuses. The
builder refuses:
- shards, dirty trees, receipts with more than 1% unhealthy games, or a broken inventory;
- a DEV receipt that does not match its own declaration;
- sources with different identities;
- two sources that disagree on any shared game (evidence of nondeterminism).

**Canary.** Every banked screen replays `canary_seeds` (at least 32) control seeds fresh under its own admission:
- The sample is fixed by the declaration's sha256 (`control_bank.canary_seeds`). It is played once, by shard 0, and
  written as `<control>.canary.json`.
- The verdict refuses unless every canary game equals its banked row on `OUTCOME_KEYS`: winner, VP, turns, actions,
  seats, turn order, health counters, decisions and the action-trace sha256.
- The canary must replay the declared control matchup, with exactly one game of every (seed, rotation) in sample x 4.
  A duplicated, missing or extra game refuses, in both the verdict and the pilot replay (Codex HOLD @02bf4453).
- **Detection:** a code change that alters the control in a fraction f of games is detected with probability
  `1 - (1 - f)^128` for 32 seeds: 92% at f = 2%, 99.9% at f = 5%. An undetected change with f below 1% can move the
  control win share by at most f.
- **Cost:** 32 seeds is 1.4% of a 2304-seed screen.

## 7. Mechanics

A DEV declaration adds:

```json
"control_bank": {"path": "runs/control-bank/NAME.json", "sha256": "<file sha256>", "control": "crl-ctl",
                 "canary_seeds": 32, "max_screens": 3, "use": 1}
```

**Run** (`scripts/openhex_arena.py`):
- Refuses before any game on:
  - a missing or tampered bank;
  - a K mismatch or a use index outside 1..K;
  - a seed block that is not a prefix of the bank's seeds;
  - a seed the bank lacks;
  - control seats other than the bank's;
  - a control identity that differs after admission.
- Plays every matchup except the banked control, then the canary.
- `--matchup <banked control>` refuses.
- `--merge` copies the shard-0 canary.

**Verdict** (`--verdict`):
- Refuses if a played control receipt sits next to a bank, the canary is missing or any canary game differs.
- Otherwise it rebuilds the control receipt from the bank rows of the screen's seeds plus the screen's own candidate
  receipt fields (`control_bank.banked_receipt`, which re-checks the full identity including catanrl), and calls the
  unchanged `tools.openhex.arena.verdict`.
- The verdict records the bank, its use index and the canary result.

**Untouched:** `tools/openhex/arena.py`, the power check and the pairing arithmetic are unchanged.

## 8. Pilot (declared, not run)

`experiments/control-bank-pilot-r16.json` replays the first 256 seeds (`seeds: [17900000, 256]`, 1,024 games, marked
`seed_reuse` with source `experiments/r17-heldout.json`) of the sealed r17-heldout `crl-ctl`, banked as `runs/control-bank/r16-crl-v2tb-r17heldout.json` (2,880 seeds). It runs on that receipt's own
build and compares every game with the bank:

- **PASS:** all identical.
- **FAIL:** any game differs.
- **MISS:** the identity refuses before any game.

The bar is binary and fixed. Stage B (a fresh build of current main) waits for Q1.

## 9. Recommendation

Design 2, with these limits:
- K = 3 banked uses per block;
- DEV screens only;
- a canary of at least 32 seeds;
- strict identity;
- held-out screens always fresh.

It keeps today's paired estimator, power planning and floor unchanged. It saves about 49% of games on each banked
screen with one gated control (about 37.0% averaged over a bank's life, canary included). It bounds cross-screen
correlation to clusters of 4 at about rho 1/2, under conditional exchangeability, with K fixed in advance.

Banked screens start only after the pilot passes and Codex approves the section 5 rules (Jerry approved them
2026-12-16).
