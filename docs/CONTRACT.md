# Catan AI: current contract

What is served, what has been shown, and what has not. This page is the
current state; the chronological research record is `experiments/README.md`
and top-level receipts plus run-directory summaries and readouts are indexed in
[results/LADDER.md](results/LADDER.md).

## Served default

New solo games use `planner_hybrid_158k` by owner decision on 2026-12-12.
The 158k joint policy expands and reranks T12s plans. No change to multiplayer
rooms or the ladder. See [release 13](AI_POLICIES.md#release-13) for evidence.
The first fallback is `planner_hybrid_205` and the second is the former default below.

## OpenHex ladder seat

Release 14 (owner promotion 2026-12-14 after a held-out PASS, #444) is the production OpenHex ladder seat:
`scripts/openhex_daemon.py` defaults to `--release r14`, `planner_hybrid_158k_d12` (Release 13 + D1+D2
development-card play) behind the non-strict `openhex-card-counting-v2` bridge, served in float64 (the held-out
ran float32 Tiles with matched 8-game trace qualification). It plays as a new 4p ladder bot, `catanai-r14`
(owner decision 2026-12-14 to register one new bot for Release 14 rather than switch `catanai-t9`); `catanai-t9`
keeps its rating and record and is paused (no daemon, out of the queue). Solo games are unchanged (Release 13).
Rollback seats: `--release r13`, `--release t9`. See [release 14](AI_POLICIES.md#release-14).

Release 15 (owner promotion 2026-12-14, "Yes let's promote release 15", after a held-out PASS, #449) is Release 14
with only its actions-phase value net replaced by the T15 arm t15c (local export, npz e4781540…, pinned in
`scripts/value_swap_seat.PINS`, never committed). Held-out vs Release 14 on 2,112 fresh seeds × 4 rotations: vs 3×
catanrl (the gate) 22.46% vs 18.63%, **+3.82 pp, LB +2.92**; vs 3× Release 14 (reported) +2.76 pp, LB +1.86; p95
43 ms; 0 truncations, rejected actions and bridge errors; one catanrl `ReplayError` crash in the control arm, verdict
eligible (verdict sha256 12eaf1ad…). It is served by `scripts/openhex_daemon.py --release r15` (opt-in, non-strict
counted bridge, float64), but it is **not on the OpenHex ladder yet**. Its ladder bot is not registered, pending
Jerry's go-ahead, and the default ladder seat stays `--release r14`. See [release 15](AI_POLICIES.md#release-15).

Release 16 (owner promotion 2026-12-15, approved in advance on a held-out PASS, #463) is Release 15 with only its
answers to opponents' trade offers changed: the value arm of `scripts/trade_answers_r15.py` scores accept vs decline
with t15c from our seat and the proposer's on the counted world. No new weights. Held-out vs Release 15 on 2,112
fresh seeds × 4 rotations: vs 3× catanrl (the gate) 23.91% vs 22.19%, **+1.72 pp, LB +0.82** (bar +1.5 pp, LB > 0);
vs 3× Release 15 (reported) +2.94 pp, LB +2.04; p95 35.7 ms; 0 truncations, crashes and rejected actions (verdict
sha256 94cef442…). It is served by `scripts/openhex_daemon.py --release r16` (opt-in, non-strict counted bridge,
float64), but it is **not on the OpenHex ladder**: no bot is registered (Jerry: no OpenHex upload) and the default
ladder seat stays `--release r14`. Releases 15 and 16 are the opt-in seats; solo games stay on Release 13. See
[release 16](AI_POLICIES.md#release-16).

R16-VP (R16 + value-net placement; owner promotion 2026-12-16, approved in advance on a held-out PASS, #469) is Release 16 with only its four
setup decisions changed: `scripts/value_placement.py` plays the rest of setup out from each candidate settlement or
road and picks the best end-of-setup t15c value. The P1 placement net stays a frozen component (settlement shortlist
and rollout opponent model). No new weights. Held-out vs Release 16 on 2,560 fresh seeds × 4 rotations: vs 3× catanrl
(the gate) 26.18% vs 22.54%, **+3.64 pp, LB +2.69** (bar +1.0 pp, LB > 0); vs 3× Release 16 (reported) +1.65 pp, LB
+0.84; p95 52.2 ms; one retained catanrl `ReplayError` crash, 0 truncations and rejected actions (verdict sha256
62936f94…). DEV first: +3.67 pp, LB +3.12. Setup settlement decisions take up to about 2 s, inside OpenHex's 60 s
action deadline. It is served by `scripts/openhex_daemon.py --release r16vp` (opt-in, non-strict counted bridge,
float64), but it is **not on the OpenHex ladder**: no bot is registered (no OpenHex upload) and the default ladder seat
stays `--release r14`. Rollback is `--release r16`. Releases 15, 16 and R16-VP are the opt-in seats; solo games stay on Release
13. It is named R16-VP, not Release 17, to stay distinct from the value-net trade offers candidate (#470/#473); final
release numbering is Jerry's call once that held-out lands, and if trade offers confirm, the two need a stacking
check. See [R16-VP](AI_POLICIES.md#r16-vp).

Release 18 (R16-VP + value-net trade offers; owner-approved 2026-12-16 in advance on the stacking check, #476) is
R16-VP with only our own trade offers changed: `scripts/value_heuristics_r16.py` (arm `to`) offers a served shape only
when t15c says it gains us P(win) and gains the recipient no more. No new weights. Stacking check vs R16-VP on 2,304
fresh seeds × 4 rotations: vs 3× catanrl (the gate) 28.30% vs 26.40%, **+1.90 pp, LB +0.90** (bar +0.5 pp, LB > −0.5);
vs 3× R16-VP (reported) +1.67 pp, LB +0.81; p95 55.5 ms; one retained crash, 0 truncations and rejected actions
(verdict sha256 ff6dfdd3…). Its parts each passed a held-out vs Release 16 first: value placement +3.64 pp (#469),
trade offers +1.29 pp, LB +0.44 (#470). It is served by `scripts/openhex_daemon.py --release r18` (opt-in, non-strict
counted bridge, float64), but it is **not on the OpenHex ladder**: no bot is registered (no OpenHex upload until we beat
GoodSettler) and the default ladder seat stays `--release r14`. Rollback is `--release r16vp`. Releases 15, 16, R16-VP
and 18 are the opt-in seats; solo games stay on Release 13. Release 17 names the unserved R16 + trade offers candidate
(#470). See [Release 18](AI_POLICIES.md#release-18).

Release 19 (Release 18 on the encoder-v3 value net t16v3; owner-approved 2026-12-16 on the held-out, #518) is Release 18
with only its value net changed: the local t16v3 export (`scripts/value_swap_seat.PINS_V3`, npz eaee89eb…; never
committed) scores encoder-v3 rows with each decision's public context (`scripts/tiles_value_v3.py`) at every value-net
use (plan scoring, trade answers, trade offers, value placement). Held-out vs Release 18 on 2,752 fresh seeds × 4
rotations: vs 3× catanrl (the gate) 31.70% vs 29.02%, **+2.67 pp, LB +1.72** (bar +1.0 pp, LB > 0); vs 3× Release 18
(reported) +2.73 pp, LB +1.94; p95 58.7 ms; 0 crashes, truncations and rejected actions (verdict sha256 f15b9896…).
DEV first: +2.36 pp, LB +1.31 (#484). Offline AUC gain over the matched v2 arm is +0.0015 to +0.0021 (#461), but its
calibration (ECE) is worse, a separate claim. The seat adds about 0.5 s of think time per seat per game over Release 18.
It is served by `scripts/openhex_daemon.py --release r19` (opt-in, non-strict counted bridge, float64; `cython_run`
builds and verifies the v3 kernel `catan_ai._tiles_accel_v3`), but it is **not on the OpenHex ladder**: no bot is
registered (no OpenHex upload until we beat GoodSettler) and the default ladder seat stays `--release r14`. Rollback is
`--release r18`. Releases 15, 16, R16-VP, 18 and 19 are the opt-in seats; solo games stay on Release 13. See
[Release 19](AI_POLICIES.md#release-19).

Release 20 (previous production release; owner promotion 2026-12-19 ~23:45 ET, "Let's promote and update
documentation", on the confirmation PASS #630). Release 20 is Release 19 with only its value net changed: the local
c01vm export (`scripts/value_swap_seat.PINS_V3`, npz 4d53cac2…; never committed) in place of t16v3 at every value-net
use. c01vm is t16v3 warm-started and trained one epoch on 59.4M cycle-1 rows with auxiliary final-VP-margin and
finishing-rank heads (#625); only the win head is served. Confirmation vs Release 19 at the 3× accel GoodSettler table
on 7,872 fresh seeds × 4 rotations (62,976 games): 16.92% vs 16.11%, **+0.81 pp, LCB +0.35** (bar point > 0 and LCB > 0
at one-sided α .05; Jerry's 2026-12-19 GS-table rule, no +1 pp point bar); p95 30.4 ms; 0 rejected actions, crashes or
truncations (verdict sha256 e77baa25…). Disclosed: the earlier DEV #628 had c01vm at +0.71 pp, LCB −0.47 (α .05/3),
a FAIL on its +1.0 pp bar that stands, and #624 had the aux-free c01v at −0.81 pp (FAIL). It is served by
`scripts/openhex_daemon.py --release r20` (opt-in, non-strict counted bridge, float64). **The OpenHex ladder is not
changed:** the default ladder seat stays `--release r14` and `catanai-r14` keeps playing; no bot is registered for
Releases 15–20, and adding or renaming a ladder bot needs Jerry's separate approval. Rollback is `--release r19`. Solo
games stay on Release 13. See [Release 20](AI_POLICIES.md#release-20).

Release 21 (previous production release; owner promotion 2026-12-21, on the combo screen #636). Release 21 is Release
20 plus arm C of that screen (`scripts/r20_closer_dc.py`, #635): an exact own-turn win search at 7+ true points, no trades
with a public leader, expected development cards in opponent-perspective value rows, no own offers at 8+ public points,
and value-net discards. No new weights. Against Release 20 at the 3× accel GoodSettler table on 16,384 fresh seeds × 4
rotations: 18.22% vs 16.85%, **+1.38 pp, LCB +0.96** (bar LCB > 0 at one-sided α .05/3; three superiority arms); p95
33.4 ms at float32; 0 rejected actions, crashes or truncations (verdict sha256 c6d58c72…). It is one DEV screen, with no
separate confirmation. It is served by `scripts/openhex_daemon.py --release r21` (opt-in, non-strict counted bridge,
float64). **The OpenHex ladder is not changed:** the default ladder seat stays `--release r14` and `catanai-r14` keeps
playing; no bot is registered for Releases 15–21, and adding or renaming a ladder bot needs Jerry's separate approval.
Rollback is `--release r20`. Solo games stay on Release 13. See [Release 21](AI_POLICIES.md#release-21).

Release 22 (previous production release; owner promotion 2026-12-22, on the confirmation PASS #639). Release 22 is
Release 21 with only its value net changed: the local c02v export (`scripts/value_swap_seat.PINS_V3`, npz 22a49b7c…;
never committed) in place of c01vm at every value-net use. c02v is c01vm trained one more epoch with Release 20's
500k-game data set added. Against Release 21 at the 3× accel GoodSettler table on 7,872 fresh seeds × 4 rotations: 18.57% vs 17.80%,
**+0.77 pp, LCB +0.30** (bar LCB > 0 at one-sided α .05); p95 34.6 ms at float32; 0 rejected actions, crashes or
truncations (verdict sha256 b4f6c1b6…). Strength was not measured at float64, on live OpenHex or against catanrl. It is
served by `scripts/openhex_daemon.py --release r22` (opt-in, non-strict counted bridge, float64). **The OpenHex ladder is
not changed:** the default ladder seat stays `--release r14` and `catanai-r14` keeps playing; no bot is registered for
Releases 15–22, and adding or renaming a ladder bot needs Jerry's separate approval. Rollback is `--release r21`. Solo
games stay on Release 13. See [Release 22](AI_POLICIES.md#release-22).

Release 23 (previous production release; owner promotion 2026-12-23 ET, on the screen PASS #663). Release 23 is Release
22 with a second value net. c02v, the plan net, still judges whole plans, discards and setup; c02m, the turn net, answers
our trade offers, offers made to us, and the robber after a 7 (`scripts/two_nets.py`; both nets local, never committed, and
pinned together). Against Release 22 at the 3× accel GoodSettler table on 10,240 fresh seeds × 4 rotations: 20.47% vs
19.11%, **+1.36 pp, LCB +0.86** (bar LCB > 0 at one-sided α .025); p95 34.7 ms at float32; 0 rejected actions, crashes or
truncations (verdict sha256 11d5027c…). Strength was not measured at float64, on live OpenHex or against catanrl. It is
served by `scripts/openhex_daemon.py --release r23` (opt-in, non-strict counted bridge, float64). **The OpenHex ladder is
not changed:** the default ladder seat stays `--release r14` and `catanai-r14` keeps playing; no bot is registered for
Releases 15–23, and adding or renaming a ladder bot needs Jerry's separate approval. Rollback is `--release r22`. Solo
games stay on Release 13. See [Release 23](AI_POLICIES.md#release-23).

**Current production release: Release 24** (owner promotion 2026-12-23, on the screen PASS #670). Release 24 is Release 23 with look-ahead on its close
whole-turn plans (`scripts/lookahead.py`). Against Release 23 at the 3× accel GoodSettler table on 8,704 fresh seeds × 4 rotations:
21.48% vs 20.78%, **+0.70 pp, LCB +0.25** (bar LCB > 0 at one-sided α .05); p95 107 ms at float32; 0 rejected actions, crashes or
truncations (verdict sha256 9dc474e7…). It is served by `scripts/openhex_daemon.py --release r24` (opt-in, non-strict counted
bridge, float64) and needs the playout library built on the host. Nets, playout network and library sources are pinned together
and the weights are never committed. Strength was not measured at float64, on live OpenHex or against catanrl. **The OpenHex
ladder is not changed:** the default ladder seat stays `--release r14` and `catanai-r14` keeps playing; no bot is registered for
Releases 15–24, and adding or renaming a ladder bot needs Jerry's separate approval. Rollback is `--release r23`. Solo games
stay on Release 13. See [Release 24](AI_POLICIES.md#release-24).

## Previous solo default

- **Policy:** `planner_pv2_tiles_va_p1_oh_et_t12s` (P1+E+T+t12s) for new solo web and API games, promoted by the owner
  (Jerry) on 2026-12-11 ("Yes let's mark as default based on the 2.7 lift"). It is `planner_pv2_tiles_va_p1_oh_et`
  (the previous default, below) with only its actions-phase value net replaced by the T12 arm t12s (a 4-layer tiles
  net retrained on T9 + T10/T13 self-play, experiments/value-t12.json; `openhex_tuned.OpenHexTunedP1T12sPlanner`,
  switches `ET`, A off). Setup placements stay P1's, the E/T constants and trade table are unchanged. It is the arena's
  DEV candidate `planner_pv2_tiles_p1et_t12dev` with arm t12s on the same npz bytes, decision for decision
  (tests/test_serve_p1et_t12s.py, two full seeded games in lockstep).
- **Evidence:** one predeclared DEV in the seeded OpenHex arena (experiments/openhex-p1et-t12-dev.json, PRs #120, #125;
  launch source 798dde9; Cython): vs three P1+E+T copies, P1+E+T+t12s won **266/960** against P1+E+T's 240/960,
  **+2.71 pp**, one-sided LB **+0.05 pp**, 240 seeds × 4 seat rotations, 0 truncated, crashed, unhealthy or rejected
  games (1 recorded arena fallback in the candidate matchup), decision p95 11.5 ms. **The predeclared gate FAILED:**
  its point bar was ≥ +3 pp (LB > 0 was met). Before it, the T12 self screen (PR #122): t12s alone on T9 vs three T9
  copies +1.56 pp, LB +0.06 pp at alpha .05/3. **This is an owner promotion on a lift whose predeclared gate was
  missed, with no held-out confirmation and no JSettlers or self-table run.** Receipts (local,
  `/Users/jerryyu/catan-receipts/openhex-p1et-t12-dev-v1/`): `f1-p1et-t12.json` 3044673a…, `f1-p1et.json` 0ad64e3c…, `summary.json` 380bdd25….
- **Fallback chain:** t12s weights missing or unverified -> `planner_pv2_tiles_va_p1_oh_et` (below) -> (trade table)
  `planner_pv2_tiles_va_p1` -> (P1 weights) `planner_pv2_tiles_va_t9` -> (T9 weights) `planner_pv2_tiles` -> (tiles
  weights or NumPy) `planner_offer_accept` -> (checkpoint unbound) Tactical, each with its reason shown by
  `/api/bots`.
- **Identity:** the 16-game trace hash of `planner_pv2_tiles_va_p1_oh_et_t12s` (`scripts/trace_hash.py --seed 2690000
  --games 16 --policy planner_pv2_tiles_va_p1_oh_et_t12s`, pure-Python engine) is
  8cbf601d5fba8a79a626a1828c93e7bf3ce64a6a2e475d05a111e7238fa4c95e on this source;
  P1+E+T's stays b0c67c49…. It needs P1+E+T's local weights and table plus `checkpoints/value_tiles_va_t12s.npz`
  (local, never committed), pinned by `checkpoints/value_tiles_va_t12s.meta.json` (pt 570f2b3d…, the .pt the T12
  self screen pinned; `value_arms_serving.T12_ARMS`) and by `value_arms_serving.RELEASE_NPZ['t12s']` (ce4d40a8…).
  The release export (`scripts/export_tiles_npz.py`) is byte-identical to the DEV export `value_tiles_dev_t12s.npz`
  (NumPy-vs-torch probe parity 1.6e-6 on 456 rows). The default is active only when that file is present.

### Previous default (first fallback)

- **Policy:** `planner_pv2_tiles_va_p1_oh_et` (P1+E+T), served 2026-12-10 to 2026-12-11, promoted by the owner (Jerry) on
  2026-12-10 ("yea im good to promote it"). It is `planner_pv2_tiles_va_p1` (below) with two
  switches of `src/catan_ai/openhex_tuned.py` on (`OpenHexTunedP1Planner`, switches `ET`, composition only): **E**
  (expansion: in the actions phase a settlement sequence, including one opened by a road or completed by one or two
  bank/port trades, is played unless the best alternative's PV logit is higher by more than 0.25; otherwise road
  sequences gain 0.05 logits per pip of race value) and **T** (trade offers of shapes 1:1, 2:1 and 1+1:1 valued by the
  probability an OpenHex offer of that shape executes, `experiments/openhex-trade-acceptance.json`, above a 0.05 margin,
  at most 3 per turn). The clone accept head (A) is off and never loaded. Setup placements are P1's; with E and T off
  it is P1 action for action (tests/test_openhex_p1_et.py).
- **Evidence:** one predeclared, powered DEV in the seeded OpenHex arena (experiments/openhex-p1-et-dev.json, PRs #115,
  #118; source 5879b8e, whose src/ and table equal main 89b9103; Cython): vs three P1 copies, P1+E+T won **300/960** against P1's 240/960, paired **+6.25 pp**,
  one-sided LCB **+3.60 pp** (alpha .05; bar: point ≥ +3 pp, LCB > 0), 240 seeds 9720000+ × 4 seat rotations, 0
  truncated, unhealthy or rejected games, decision p95 10.3 ms. Single switches (reported only): E +1.35 pp, T
  +1.88 pp. Earlier, E+T+A on T9 vs three T9 copies: +3.13 pp, LCB +0.22 pp (experiments/openhex-tuned-dev.json).
  **This is a DEV pass with no separate held-out confirmation and no JSettlers or self-table run;** Jerry approved
  the promotion on it. Receipts (local, `/Users/jerryyu/catan-receipts/openhex-p1-et-dev-v1/`): `f1-p1-et.json`
  501684a3…, `f1-p1.json` 41ae3a76…, `f1-p1-e.json` d4d85e1c…, `f1-p1-t.json` e8de3b18…, `summary.json` 7aeda3ec….
- **Fallback:** trade-acceptance table missing or unverified -> `planner_pv2_tiles_va_p1` (below).
- **Identity:** the 16-game trace hash of `planner_pv2_tiles_va_p1_oh_et` (`scripts/trace_hash.py --seed 2690000 --games
  16 --policy planner_pv2_tiles_va_p1_oh_et`, pure-Python engine) is
  b0c67c490542d06d2746746a245127d9de245238360dcea2e35f14576310272c on this source; P1's stays 47d11f55…. It needs
  exactly P1's local weights (`checkpoints/value_tiles_va_t9.npz` a20be3e1…, `checkpoints/value_tiles_va_p1.npz`
  6220b36f…, `value_arms_serving.RELEASE_NPZ`) plus the committed table, pinned by
  `openhex_tuned.ACCEPTANCE_TABLE_SHA256` (55cee68d…, the digest the DEV receipts record). No clone file.

### Earlier default (second fallback)

- **Policy:** `planner_pv2_tiles_va_p1`, served 2026-12-10 until P1+E+T the same day, promoted by the owner (Jerry) on
  2026-12-10. It is `planner_pv2_tiles_va_t9` (below) with only its two setup settlements chosen by the P1 placement
  value net (T9's data and recipe plus setup rows, experiments/placement-value.json, offline PASS) over the
  afterstate of each legal vertex, instead of the fitted economic score; every other decision, including the
  actions-phase value net, is T9's. Its held-out (experiments/p1-heldout.json, PR #90, DEV snapshot 75ec530): self
  table vs three T9 copies **+4.79 pp** (512 fresh seeds = 2,048 paired games, one-sided seed LCB +3.12 pp, 0
  truncations, decision p95 12 ms; `runs/p1-heldout-self-v1.json` on ultra). The held-out JSettlers table was
  withdrawn before any game (Jerry), so the promotion rests on the self table; DEV (experiments/p1-dev.json): self
  +4.94 pp over 1,600 pairs, paired JSettlers +5.66 pp (539 vs 481 of 1,024, CI +1.8…+9.6).
- **Fallback:** P1 weights missing or unverified -> `planner_pv2_tiles_va_t9` (below).
- **Identity:** the 16-game trace hash of `planner_pv2_tiles_va_p1` (`scripts/trace_hash.py --seed 2690000 --games 16
  --policy planner_pv2_tiles_va_p1`, pure-Python engine) is
  47d11f5501fa9d24424d2f975cf602ee54a433c1ecfb1c8b553988b9b1b961e0, the same on the evaluated snapshot 75ec530 and on
  this source. It needs both `checkpoints/value_tiles_va_t9.npz` and `checkpoints/value_tiles_va_p1.npz` (local,
  pinned by `checkpoints/value_tiles_va_p1.meta.json`: pt 95571cf5…, the checkpoint the placement gate scored).

### Earlier default (third fallback)

- **Policy:** `planner_pv2_tiles_va_t9`, served 2026-11-11 to 2026-12-10, promoted by the owner (Jerry) on 2026-11-11.
  It is `planner_pv2_tiles` with its value transformer retrained on the original 100k self-play games plus 100k
  on-policy games of `planner_pv2_tiles` (value-arms T9: same architecture and recipe, 555k parameters,
  experiments/value-arms.json) and the red-team purchase-scoring fixes (`planner_pv2_tiles_buyfix`, PR #59). Its
  held-out (experiments/value-arms-heldout.json, fresh seeds, fixed sequence t9 first): self table vs three served copies **+.035** (896 seeds, seed LCB +.024, alpha .05, variance floor .10) and paired seeded JSettlers **+.026** (2,360 vs 2,228 of 5,120, LCB +.012) vs the served `planner_pv2_tiles`; DEV (experiments/value-arms-dev.json) +.046 / +.027. The two changes are bundled, so the result supports the bundle, not either change alone.
- **Fallback:** T9 weights missing or unverified -> `planner_pv2_tiles` (below).
- **Identity:** the 16-game trace hash of `planner_pv2_tiles_va_t9` (`scripts/trace_hash.py --seed 2690000 --games 16
  --policy planner_pv2_tiles_va_t9`) was 6eae37ea1ed0312d164fc3c5df72a7c511dd319506c437426bda69cfe5b19bdf at its
  serving source; since #99 it is f1226037e9f11d68308c00c368ccb45ef160afd80bc5bb162fe88a489edfbf01 (one discard
  choice in game 2690003 differs). Its weights
  (`checkpoints/value_tiles_va_t9.npz`) are local, pinned by `checkpoints/value_tiles_va_t9.meta.json` (pt
  db4bc28e…, the checkpoint the offline gate scored).

### Earlier default (fourth fallback)

- **Policy:** `planner_pv2_tiles`, served 2026-11-09 to 2026-11-11, promoted by
  the owner (Jerry) on 2026-11-08 and served since 2026-11-09 (PR #45). It is `planner_offer_accept` (below)
  with its own-turn build decisions chosen by PV search: the served search
  proposes ending now plus its four best build sequences, and the arch-bakeoff-v1
  `tiles` value transformer (19 tile tokens + 4 player + 1 global, 555k
  parameters, served in NumPy) scores each afterstate. Against
  `planner_offer_accept`, a precise 512-seed-per-table measurement
  (`runs/ultra/pv2-tiles-precise-v1`) gives paired lifts of **+.045 [+.024,
  +.067]** tactical, **+.044 [+.026, +.062]** mixed and **+.106 [+.087, +.125]**
  self. The predeclared 80-seed screen (`runs/ultra/pv2-tiles-screen-v1`) FAILED
  its +.05-on-all-three-tables rule (tactical +.019, mixed +.050, self +.097).
  Confirmatory held-out (experiments/tiles-heldout.json): internal tables PASS (+.046 / +.040 / +.096, seed LCBs +.023 / +.016 / +.072); paired seeded JSettlers FAIL (222 vs 195 of 512, +.053, LCB −.005 at α .0125). Owner-authorized re-test of that table (experiments/tiles-retest.json, fresh seed, 2048 paired games, same α): PASS (889 vs 764, +.061 [+.035, +.087], LCB +.032). The first JSettlers FAIL stays recorded; the promotion rests on the internal held-out PASS plus the re-test PASS.
  Descriptive external benchmarks (below): Catanatron AlphaBeta depth 2 .613,
  depth 3 .545 (`runs/ultra/external-ladder-tiles-v1`); JSettlers robots .447
  vs .373 for `planner_offer_accept` (`runs/jsettlers-match-tiles-v1`).
- **Identity:** the 16-game trace hash of `planner_pv2_tiles`
  (`scripts/trace_hash.py --seed 2690000 --games 16 --policy planner_pv2_tiles`)
  is c7d07a76c9f3249f170ade344e3564df62b3a127c4b311b05eeea586334cb815 on both
  the evaluated snapshot 029fc07 and main. The weights
  (`checkpoints/value_tiles_v1.npz`) are a local artifact, never committed; the
  committed `checkpoints/value_tiles_v1.meta.json` pins their SHA256
  (27dd7818…), and the loader refuses a file that differs, a changed tokenizer,
  or a NumPy forward pass that disagrees with the stored torch logits. Games
  record both the parameter checkpoint and the weights SHA256; a restart refuses
  a game whose weights changed.
- **Fallback chain:** without NumPy or verified tiles weights, new games use
  `planner_offer_accept` (`/api/bots`: `fallback_reason` "Tiles value weights
  missing or unverified", with the loader's error in `fallback_detail`, paths cut to
  basenames; the full error goes to the server log); without
  a bound parameter checkpoint, Tactical. The weights are verified once per file
  version, not per request.
- **Rollback / previous default, `planner_offer_accept`:** served 2026-11-03 until
  the tiles planner (owner-approved). It is `planner_offer_guard` (below) with each
  offer's gain and help penalty scaled by the recipient's public acceptance rate,
  (accepted + 2) / (answered + 2) over that seat's answers to any player this
  game; before any answer it offers exactly like the guard. Against the guard:
  DEV mixed +.050 (bar +.03, `runs/offer-accept-mixed-dev-v1.json`); point floor
  tactical −.001, self −.007, strict +.002 (floor −.03, not a confidence bound,
  `runs/offer-accept-dev-v1.json`); held-out mixed **+.068, paired-normal LCB
  +.052** (2,400 pairs, `runs/offer-accept-heldout-v1.json`). A second held-out
  (`runs/offer-accept-heldout-tables-v1.json`, 3,600 pairs per table) passed
  confidence-based non-inferiority on the other tables: tactical −.009 (LCB
  −.027), self +.002 (−.016), strict .000 (−.018), floor −.03 at α .05/3. No
  human-play transfer is claimed.
- **Guard (`planner_offer_guard`, served 2026-11-02 until the acceptance model):**
  Since 2026-11-02 (owner-approved). It is `planner_unified_offer` with two red-team
  fixes: it never offers a trade to a seat showing 8 or more public points, and
  an offer's gain is net of half the recipient's own next-turn build gain.
  Non-inferiority DEV vs `planner_unified_offer` (`runs/offer-guard-dev-v1.json`,
  1,280 pairs per table, floor −.03): +.006 tactical, +.006 mixed, −.022 self,
  −.007 strict-acceptor table. Accepted trades to 8+ point seats fall from 41.4
  to 0 per 100 games at the tactical table (`runs/offer-diagnostics-v1.json`).
  The screen is a point-estimate floor, not confidence-based non-inferiority:
  it does not establish zero strength cost. The guard has no held-out test of
  its own and does not inherit `planner_unified_offer`'s held-out lift. It is a
  safety change served on owner approval; no human-play transfer is claimed.
- **Offers (`planner_unified_offer`, served 2026-11-01 until the guard):** It is `planner_unified`
  plus player trade offers: when the turn search would end the turn, it proposes
  the 1-for-1 or 2-for-1 exchange that most raises its position score, weighted
  by the card-counted chance the recipient holds the card, at most once per turn.
  Held-out test against `planner_unified` (`runs/planner-offer-heldout-v1.json`,
  7,200 pairs on fresh boards): +.271, +.115 and +.059 paired lift on the
  tactical, mixed and self tables, lower bounds +.247, +.093 and +.037. The
  tactical-table lift partly measures exploitation of Tactical's count-based
  acceptance (it takes any offer giving it at least as many cards); the self
  table, whose acceptors take only offers that raise their own hand score, is
  the cleaner read. No human-acceptance claim is made. Against a strict acceptor (takes only clear gains, only from seats behind it) the offers measure +.003 vs `planner_unified` (`runs/offer-strict-dev-v1.json`, bar +.03 FAIL): the lift depends on the partner. The receipts name the arm
  `planner_offer` (snapshot 14e7ab3, where it shadowed the older offer
  prototype); it is registered as `planner_unified_offer` from this release.
- **Previous default, `planner_unified`:** keeps the fitted build search of
  `planner_parameter` and scores every other decision (robber, steal, discard,
  development-card play, answering trade offers) with one position score,
  `V(me) − 0.5 · max V(opponent)`. Opponents' hands are public card-counting
  estimates, never hidden state. Held-out vs `planner_parameter`
  (`runs/planner-unified-heldout-v1.json`): +.112, +.066, +.023, lower bounds
  +.085, +.041, +.001. `planner_unified`, `planner_devfix` and
  `planner_parameter` stay selectable. Tactical is the fallback, the three-human
  pilot rooms keep Tactical as their default, and `heuristic` remains the frozen
  comparator. Every served change is in [POLICIES.md](POLICIES.md).
- **Why the fitted line (`planner_parameter`) was promoted:** both Tactical-control panels of the sealed held-out family passed
  (+.110 and +.227 paired lift; simultaneous lower bounds +.096 and +.208). The
  external-control panels have twice been withheld on comparator faults. The
  v13 rerun's owner-requested descriptive read is +.061 and +.151 against
  Catanatron, and dropping or penalising the three faulted boards changes
  neither figure by more than .002. The promotion therefore rests on the
  Tactical-control result, not on a passed external test.
- **Checkpoint:** `checkpoints/planner_parameter.json` carries the evaluated
  weights (b1785ccb…, unchanged), bound to the current source on the
  pure-Python engine. Any source change unbinds it. `scripts/bind_parameter_checkpoint.py`
  rebinds only if the 8 compatibility games replay the evaluated snapshot's
  traces exactly. Unbound, `/api/bots` reports it and new games use Tactical.
- **Previous default:** Tactical, which beat three heuristics by +11.77 pp on
  155 reserved boards with a one-sided 95% seed-cluster lower bound of +8.47 pp
  (`runs/tactical-heldout-v1.json`).
- **Budget:** 2 s per decision and 10 s of compute per turn, including
  observation, belief, adapter, search and validation. A timeout plays a legal
  deterministic fallback and counts as a budget failure. The fitted planner's
  held-out step p95 was about 10 ms.

## Next challenger

None declared. Parked on 2026-11-01 (DEV FAIL vs `planner_unified`, not
retuned): award-race value (`planner_race`) and the combined race + block +
offer arm (`planner_shared`, self table +.031). See POLICIES.md "Tried and not
taken".

## Challenger: held-out family sealed, FAIL on comparator faults

`planner_parameter`: the bounded public-information planner with eight economic
leaf weights fitted on complete-game outcomes
(`runs/economic-parameters-v1/model.json`). Its frozen held-out family of
51,200 games (`experiments/economic-parameters-confirmatory-family-v1.json`)
sealed on 2026-10-31 with verdict FAIL: both Tactical-control panels passed
(+.110 and +.227 lift, simultaneous lower bounds +.096 and +.208 at alpha
.0125), both external-control panels were withheld on 28 external-worker faults
in 12,800 games against a zero-fault rule. The candidate is therefore shown
stronger than the served default on this engine, but the family criterion was
not met and the served default is unchanged until the owner decides otherwise.

The external comparison was rerun on the repaired comparator v13 as a new,
predeclared two-stage plan. The 64-board DEV stage passed with zero faults
(+.082 and +.195). The 1,600-board held-out stage sealed on 2026-11-01 with
verdict FAIL on 27 external fault violations (26 failed decisions and one
turn over 10 s) in 25,600 games, again against a zero-fault
rule, so its lifts are withheld. The legality mismatches did not recur. The new
faults are belief-solver timeouts late in very long games, 24 of them in one
game (`experiments/README.md`, 2026-11-01). A post-hoc descriptive read,
requested by the owner, gives lifts of +.061 (tactical) and +.151 (mixed) with
plain 95% intervals well above zero. Excluding or penalising the three faulted
boards changes neither by more than .002. The owner decided to promote on
2026-11-01; the serving change is a separate PR.

## External benchmarks (descriptive, not gates)

The owner reopened external benchmarking on 2026-11-07 as information, with a
predeclared retirement rule: an external bot is retired as a benchmark when the
served bot's win share, alone against three copies, is at least .50 with the 95%
lower bound above .40 (fair share .25). The first three rows measured
`planner_offer_accept` (served until 2026-11-08); the last three measured
`planner_pv2_tiles` before its promotion, on the same design and budgets with
fresh seeds (`experiments/external-ladder-tiles.json`). Under that predeclared
rule **Catanatron AlphaBeta is retired as a benchmark at both depths** (depth 2
.613, lower bound .570; depth 3 .545, lower bound .502); the retirement follows
the rule and is recorded on board issue #1. JSettlers' robots stay a benchmark
(.447, lower bound .405, below .50).

| served bot | opponent | games | win share | 95% interval | receipt |
|---|---|---|---|---|---|
| `planner_offer_accept` | Catanatron AlphaBeta depth 2 (1.5 s cap) | 512 | .488 | [.444, .533] | `runs/ultra/external-ladder-v1` |
| `planner_offer_accept` | Catanatron AlphaBeta depth 3 (20 s cap) | 512 | .455 | [.410, .501] | `runs/ultra/external-ladder-v1` |
| `planner_offer_accept` | JSettlers2 2.6.10 built-in robots | 512 | .373 | [.332, .416] | `runs/jsettlers-match-v1` |
| `planner_pv2_tiles` | Catanatron AlphaBeta depth 2 (1.5 s cap) | 512 | .613 | [.570, .654] | `runs/ultra/external-ladder-tiles-v1` |
| `planner_pv2_tiles` | Catanatron AlphaBeta depth 3 (20 s cap) | 512 | .545 | [.502, .588] | `runs/ultra/external-ladder-tiles-v1` |
| `planner_pv2_tiles` | JSettlers2 2.6.10 built-in robots | 512 | .447 | [.405, .491] | `runs/jsettlers-match-tiles-v1` |

Catanatron games ran on our engine with the belief-sampled adapter (zero
faults, zero truncations). JSettlers games ran on the JSettlers server through
the third-party-robot bridge (`tools/jsettlers`; zero bridge errors, one
fallback in 50,586 decisions); its server RNG is unseeded, so those games are
not reproducible and are identified per game instead. JSettlers' robots are the
harder table. Colonist.io was not used: its terms prohibit automated access and
collecting derived statistics without written consent.

## What is not claimed

- No competitive strength against ranked online humans. No Colonist
  integration exists or is authorized; its terms restrict automation and data
  use.
- Beating Catanatron (either depth) or JSettlers' robots by the margins above
  is not beating a strong player; both are open-source baselines, and the
  JSettlers win share is below the retirement bar. Catanatron's belief
  recovery still faults rarely: on 3 of 3,200 held-out clusters in the v13
  rerun, all through solver timeouts in long games (none in the 2026-11-07
  ladder).
- DEV passes are screens. Only a reserved held-out run with a predeclared
  analysis supports a promotion.
- The served `planner_pv2_tiles` is the exception, and no held-out claim is
  made for it: its predeclared screen FAILED (tactical +.019 against a +.05
  bar on every table), and it was promoted by the owner on the precise
  512-seed measurement and the descriptive external benchmarks, then
  confirmed by held-out evidence with one failed table re-tested: Confirmatory held-out (experiments/tiles-heldout.json): internal tables PASS (+.046 / +.040 / +.096, seed LCBs +.023 / +.016 / +.072); paired seeded JSettlers FAIL (222 vs 195 of 512, +.053, LCB −.005 at α .0125). Owner-authorized re-test of that table (experiments/tiles-retest.json, fresh seed, 2048 paired games, same α): PASS (889 vs 764, +.061 [+.035, +.087], LCB +.032). The first JSettlers FAIL stays recorded; the promotion rests on the internal held-out PASS plus the re-test PASS.
- Correctness, latency, calibration and strength are separate claims. A
  passing test suite or a fast benchmark says nothing about play strength.

## Evidence rules

- Every run is seeded and writes an immutable receipt: config hash, source file
  hashes, engine backend and binary hashes, host, process cap, per-game
  outcomes, truncations and an interval. Incomplete runs carry no estimate.
- Candidates rotate through all four seats on the same seed block; the control
  plays the same boards.
- A GoodSettler result names its backend: the pinned PyTorch seat, or the
  accel backend with its binary sha256. The accel backend is admitted only after
  its qualification passes (`docs/SCREEN_LAUNCH.md` section 4).
- A new idea gets a config with a numeric bar before it runs. A failed bar is a
  result. Changing the producer or the config means a new run and a new
  receipt; old receipts are preserved.
- **Power.** A screen declares `power.alternative_effect` (a true lift above the
  bar), `power.planning_sigma` and optional `power.power` (default .8). The
  evaluator refuses a design unless every panel clears the configured gate at
  that alternative with at least that family probability; the gate is the
  point bar plus the LCB margin when an LCB gate is set
  (`catan_ai.power.check_design`). A legacy `target_effect` block planned
  against zero and is refused. Summaries record the panel's cluster SD and a
  zero-null MDE, which is descriptive sensitivity, not power to clear the bar.
  Historical 8- and 16-cluster screens had zero-null MDEs of 7 to 22 pp against
  a 5 pp bar; their failures stand, but an unchanged candidate may be
  rescreened under a new, powered, predeclared config.
- **Multiplicity.** An optional integer `multiplicity` (default 1) declares how
  many sibling screens share the family alpha (e.g. one per candidate arm,
  `experiments/t12-dev.json`): the LCB's one-sided alpha becomes
  `.05 / (panels * multiplicity)` in both `search_eval.summarize` and
  `power.check_design`.
- **Greedy seat for new screens.** A new declaration that seats the CatanRL
  Greedy opponent uses `plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch`.
  It made the same actions as `openhex-v2` in the 2026-12-12 perf audit's
  self-play traces and ran the Greedy seat about 1.3x faster on the Mini and
  1.65x faster on Ultra. It is a separate opponent identity, so it applies to new declarations
  only. Existing configs and receipts keep the seat they declared.
- **Mini workers.** On the Mini, use 4–5 workers for latency-gated screens
  (decision p95 is part of the claim) and at most 8 for throughput-only runs.
  Never stack a screen with training on the same host.
- **Opt-in float32 value nets.** `tiles_dtype: "float32"` (producer configs:
  `scripts/direct_shards.py`, `rank_data.py`, `pv2_data.py`), `trace_hash.py
  --tiles-dtype float32`, or `tiles_value.use_tiles_dtype('float32')` loads the
  tiles value nets (t12s/T9-family actions net and the P1 setup net) in float32.
  Add `CATAN_TILES_ACCEL=1` under `scripts/cython_run.py` for the native
  Accelerate kernel. The default stays float64 NumPy, so served play and every
  existing receipt are unchanged. A float32 producer is a distinct identity.
  `direct_shards` bot identities already record `tiles_dtype`, and
  `source_files` adds `tiles_binary` when the Accelerate kernel is active.
  `trace_hash.py` reports `tiles_dtype`/`setup_dtype` and
  `tiles_kernel`/`setup_kernel` (`numpy` or `accelerate`) through its
  `float32_identity`. `scripts/direct_shards.py` and `tools/openhex/decide.py`
  are hash-pinned served-hybrid dependencies (`hybrid_serving.py`), so this
  change leaves them untouched. Parity (`tests/test_value_float32_parity.py`): logits
  within 1e-5 and the same argmax on sampled menus for t12s and P1, and identical
  4-game t12s traces (`015f03f5…`, seed 2690000) on float64, float32 NumPy and
  float32 Accelerate. Serving float32 would still need its own promotion
  decision.
- **Default for new runs: float32 Accelerate** (Jerry 2026-12-12: "Yes float32").
  Every data-generation producer and screen declared from 2026-12-12 on sets
  `tiles_dtype: "float32"` and runs under `scripts/cython_run.py` with
  `CATAN_TILES_ACCEL=1`. Each records its dtype and kernel in its identity or
  manifest. Codex's `scripts/joint_fast_picker.py` `AcceleratedPicker` (#322)
  is the unified-hybrid equivalent. A declaration that keeps float64 says why,
  for example to compare against a float64 control. Production serving stays
  float64 NumPy, and existing declarations, live producers and receipts keep
  their dtype. A float32 candidate screened against a float64 production
  control measures the candidate and the dtype together, so either use
  float32 for both arms or show float32/float64 trace parity for that policy
  first.
- **Perf audit 2026-12-12** (Mini, `nice -n 15`). The float32 Accelerate tiles
  forward is about 3.6x the float64 NumPy forward (0.58 ms/row before), with max
  logit difference about 1e-6 and 0 argmax flips in 283 calls. t12s self-play
  rose from 0.52 to 0.76 games/cpu-s, t12s decision p95 fell from 21.6 to
  11.8 ms, and P1 setup decisions from 35 to 14 ms. The first `make_policy` in a
  process costs about 2.3 s (torch import and weight loads); later calls take
  15–25 ms. `scripts/openhex_daemon.py` therefore calls its `warm(bridge)`
  at start-up: it loads the policy and makes one
  throwaway decision on a fixed setup position, and every game still gets a
  fresh instance (`tests/test_openhex_warm.py`).
- Hidden information never crosses the player boundary. Bots see their own hand,
  public counts and the observed event stream only. Adding private state
  requires a boundary test.
- Discards are hidden by default: only the discarder sees which card it
  discarded. `Game.new(..., public_discards=True)` (and `sim.play_game`,
  the counted OpenHex bridge `CountedBridge(public_discards=True)`, identity
  `openhex-card-counting-v3-public-discards`) applies the OpenHex rule: every
  discard's card is a public `resource_deltas`, as OpenHex's
  `resourcesDiscarded` event is for every seat. Default off: recorded games and
  served seats are unchanged (`tests/test_public_discards.py`). Serving with
  the flag on shifts the value net's input (trained on hidden-discard
  estimates); a screen judges any flip.

## Where things live

| What | Where |
|---|---|
| Rules engine | `src/catan_ai/_engine_py.py`, selected through `engine.py` |
| Policies | `src/catan_ai/bots.py` factory; planners in `planner.py`, `tactical.py`, `parameter_planner.py` |
| Paired screens | `src/catan_ai/search_eval.py`, configs in `experiments/` |
| Power tooling | `src/catan_ai/power.py`, `scripts/screen_power.py` |
| Receipt index | `docs/results/registry.json`, rebuilt by `scripts/build_results_registry.py` |
| Research record | `experiments/README.md` |
| Plan | `docs/PLAN.md` |
