# Continuous learning loop

Status: design plus orchestration scaffolding, 2026-12-17. Nothing has been run. Cycle 1 is templated
(`experiments/loop/cycles/c01.params.json`, status `template`) and cannot launch until its prerequisites (section 7)
merge and its cycle-open PR passes Codex review.

Jerry, 2026-12-17: "let's make loop continuous", "point everything to good settler". Each data → train → screen
cycle has been run by hand and took days. The loop runs the same reviewed tools one after another, without waiting
on a person between stages. The human gates that project rules require stay in place, and each one is made small.

## 1. What one cycle does

Cycle *k* starts from the **best seat**: the last cycle's passing candidate, or Release 19 for cycle 1.

| stage | what runs (existing tool) | seals | host |
|---|---|---|---|
| `review_open` | Codex PASS on the cycle-open PR (params + rendered declarations) | PASS | |
| `datagen` (a) | `launch_gen500k.sh` per host, rsync of the Mini slice, `onpolicy_rows.py --check-seal --host` on each host, then the runner writes `MERGED.json` | `MERGED.json` | Ultra 7/9, Mini 2/9 |
| `train_value` (b) | `value_arms.py --stream`: v3 warm start from the best value net, one pass over every row of every root | `DONE.json` | Ultra (MPS) |
| `gate_value` (c) | `value_v3_gate.py --candidate-run`: predeclared non-inferiority plus a GS-table gain | PASS / FAIL | Ultra |
| `train_head` (b) | `train_tiles_policy.py --search-records --trunk-run`: plan-ranking head on the frozen new trunk | `DONE.json` | Ultra |
| `gate_head` (c) | the head's offline gate (value identity, search agreement) | PASS / FAIL | Ultra |
| `review_pins` | Codex PASS on the pin-fill PR (meta.json, PINS line, DEV and held-out declarations) | PASS | |
| `dev` (d) | `screen_launch.py run`: candidate vs best seat, each against 3x GoodSettler, F-gs gate | PASS / FAIL | Ultra |
| `heldout` (e) | `screen_launch.py run` on fresh seeds, fresh control, no bank | PASS / FAIL | Ultra |
| `release` (f) | writes `release.json`. Promotion is Jerry's call. | DONE | |

(g) When a cycle closes, the runner writes `proposed-c(k+1).params.json`. On PASS, the candidate becomes the best seat
and the warm-start init. On FAIL, the best seat is unchanged. **Either way, the cycle's sealed data root joins the
training pool**, so a failed candidate still feeds the next net.

```mermaid
stateDiagram-v2
    [*] --> review_open
    review_open --> datagen: Codex PASS on cycle-open head
    review_open --> review_open: AWAIT (no PR / HOLD)
    datagen --> train_value: MERGED.json sealed
    train_value --> gate_value: DONE.json sealed
    gate_value --> closed_fail: FAIL
    gate_value --> train_head: PASS (head enabled)
    gate_value --> review_pins: PASS (head disabled)
    train_head --> gate_head
    gate_head --> review_pins: PASS or FAIL (FAIL drops the head)
    review_pins --> dev: Codex PASS on pin-fill head
    dev --> closed_fail: FAIL
    dev --> heldout: PASS
    heldout --> closed_fail: FAIL
    heldout --> release: PASS
    release --> closed_pass
    closed_fail --> [*]: data carries; best seat unchanged
    closed_pass --> [*]: data carries; candidate is next generator
    note right of datagen: any stage STOP = unsealed, resumable (attempt 2), never a transition
```

The cycle defaults (proposed in `c01.params.json`, each a visible parameter):

- **data:** 100k games (95k train, 5k test); every row (stride 1); search recording on; lineups as
  `value-data-r19-500k`: self 50%, 3x GS 30%, mixed tables 20%. Render refuses any setting with fewer than 25%
  3x GS tables.
- **value net:** encoder v3, warm start from the best value net, one joint pass at lr 3e-4 over all accumulated
  roots plus the new rows. This is the shengji RT2 → RT4 → RT5 recipe and catan's t17w result: a 1-epoch warm start
  matched scratch at 1/8 the cost. Full replay of the old mix prevents forgetting.
- **value gate:** AUC lower bound > −0.005 on this cycle's test rows and on the fixed pre-loop test roots, and a
  positive point lift on this cycle's GS-table rows. The template renders these as machine-readable
  `gate.tests.<name>.{roots, lineups, auc_lcb_gt | auc_point_gt}`, the keys `value_stream_gate.py` (#540) reads. GS-table calibration (the red team's seat-level over-optimism)
  is reported, not gated.
- **policy head:** trains and is gated every cycle. `train.head_screen` is `false` until a reviewed seat factory
  serves a prior on a v3 trunk, so until then the head is offline evidence only and the candidate carries the
  value net alone.
- **DEV:** 1,024 seeds x 4 rotations x 2 arms. Bar: point ≥ +1.0 pp and LCB > 0 at one-sided α .05. Planned at
  σ .236 (the measured GS-table SD); the LCB margin uses the .25 floor. At +2 pp the pass probability is .834.
- **held-out:** 2,048 fresh seeds with the same bar. Pass probability is .83 at +1.5 pp and .97 at +2 pp. Render
  recomputes power and refuses an underpowered seed count.

## 2. Orchestration

`scripts/learning_loop.py` is the command line. `scripts/loop/` is the package:

- `machine.py`: the pure state machine (`decide`, `composition`, `close_record`);
- `render.py`: templates + params → declarations, plus the byte check;
- `seedplan.py`: the seed plan and the intrusion guard;
- `runner.py`: guards, executors, receipts;
- `propose.py`: the next cycle's params;
- `fake.py`: the dry run.

None of it trains, generates or evaluates anything.

- **Host-agnostic runner.** The runner can live on either machine. The default is the Mini (`hosts.runner`),
  next to the watcher, reaching Ultra over `ssh ultra`; Ultra has no ssh route to the Mini. Every job runs in its
  own tmux session on its host, and the session writes its exit code to `~/.cache/catan-loop/<session>.rc`. So
  stopping, crashing or restarting the runner never stops work: a rerun re-attaches to live sessions. A failed ssh
  connection is reported as "host unreachable", never as a lost job, so a network blip never starts a duplicate
  producer.
- **State.** Everything lives under `--root`, for example `~/catan-loop`, outside every worktree:
  - `cycles/cKK/state.json` (mutable);
  - one sealed receipt per stage in `cycles/cKK/<stage>.json`, written once by temporary file + exclusive link and
    never overwritten;
  - `plan.json`, the reviewed plan, sealed at `review_open`;
  - `closed.json` and `proposed-c(k+1).params.json`;
  - `loop.json` (best seat, data roots, closed cycles) and `status.json` (heartbeat).
- **Automatic transitions.** `run` loops: decide the next stage, check its guards, run it, seal, repeat. It returns
  when the cycle closes (`QUEUE DONE loop-cKK`), when a review is missing (`AWAIT …`, exit 3), on a hold (`HOLD`,
  exit 4) or on a refusal (`STOP …` then `QUEUE STOPPED loop-cKK`, exit 1).
- **Guards before every compute stage:**
  - no hold file;
  - the covering PR's latest Codex verdict is a PASS naming its current head, and that head equals the head
    sealed at review (a pushed commit stops the loop);
  - no seed intrusion: no declaration other than a loop declaration of the right cycle overlaps
    40,000,000–49,999,999 on any remote ref;
  - every `requires_flags` prerequisite is present in the tool's `--help`;
  - `run.main` and `run.contract` are read fresh from origin.

  The wrapped tools keep their own guards: `screen_launch` checks head, clean tree, holds, verdict, main/contract,
  artifacts, seeds, peers, RAM, out-absent and admission. `launch_gen500k.sh` checks head, clean tree, seal, HOLD,
  peers and weight pins.
- **Guards run before every new session**, not once per stage. This covers the first session of a job and every
  later session of a resumable producer, so no session starts on an obsolete approval or source pin. Before each
  start, the runner re-reads main and CONTRACT fresh.
- **Resume and attempts.**
  - A sealed stage never runs again.
  - An operational stop leaves the stage unsealed: a non-zero rc, a lost session, or a missing seal or verdict
    after rc 0.
  - **A computed result is never replaced.** Before any retry, the runner reads every earlier attempt's result
    path. A well-formed seal or verdict there is sealed as that attempt's outcome, and the receipt is marked
    `preserved_from_stopped_attempt`. This also covers a session that ended without a readable rc after writing
    its verdict.
  - **Seals are validated as their artifact, not as "some bytes".**
    - `datagen`: the runner itself writes `MERGED.json` (`kind: loop-merged-hosts`, this cycle), after the
      producer's own `--check-seal` on each host and again, on Ultra, for every slice it binds (the Mini mirror
      included, against this cycle's declaration and that slice's host, so a mirror missing a shard behind an
      unchanged `DONE.json` never merges). It reads each slice's producer `DONE.json` on Ultra and
      requires the Mini mirror to be byte-identical to the Mini original. It writes the file once (noclobber); a
      different existing file is `Ambiguous`. No producer merge flag is needed (#534 stays as is).
      The result is a `MERGED.json` in `row_stream.root_slices` form. Every later check, including recovery,
      recomputes that exact file from the locked plan step and requires the bytes to match, so a one-slice,
      reordered or re-bound `MERGED.json` never seals. It needs a non-empty list of distinct
      `slices` and a `done_sha256` binding every slice. Each slice's `DONE.json` is re-hashed against its bound
      digest. Main's `row_stream.root_slices` then runs on the artifact host from the reviewed clone. It checks
      resolved, alias-free slices, including symlinks and `./a`, so the loop seals only a root the trainer can
      read.
    - `train_value` and `train_head`: the trainer's `DONE.json`. It needs `kind` `value-stream-done` or
      `search-head-done`, `arm` equal to this cycle's declared arm, 64-hex `model_sha256` and `receipt_sha256`,
      and `smoke` literally `false`.
    - Screen verdicts: the gate entry must be an object whose `pass` is a literal boolean that agrees with the
      overall verdict.
  - **Absent is not unreadable.** A read returns "absent" only when a host-side `lstat` raises `FileNotFoundError`. A parent the runner cannot search, a directory, a
    dangling link, a permission error or an I/O error at a result path stops the loop (`ReadFailed`). Recovery
    then neither seals nor retries until the path reads cleanly.
  - A result file that exists but is malformed refuses the stage for good (`refused`). The runner fails closed
    and never retries over ambiguous evidence.
  - Only when no earlier attempt left a result is attempt 2 allowed. Its output directories carry `-a2`; data
    generation resumes shard by shard in place. After two attempts the runner refuses, and a further run needs a
    new declaration.
  - A guard refusal before any job started uses no attempt.
  - A computed FAIL is final: one run, no re-test.
- **Pause is not a stop.**
  - Under a hold, the runner starts no new session.
  - Every producer still running gets its shard marker, and the runner waits until all of them have ended.
  - A producer session that ends without its seal (rc 0, or 4 from the launcher's HOLD check) is recorded as
    `paused` and its finished handle is cleared.
  - Then the runner logs `HOLD`. The stage stays on the same attempt.
  - `resume` lifts only our markers and keeps any live handle. The next `run` relaunches the paused producers in
    the same attempt and re-attaches to live ones.
- **Watcher lines.** `loop.log` lines are `YYYY-mm-dd HH:MM:SS ET <msg>`, the `screen_launch` form. With
  `--events FILE`, each one is also appended as `mm-dd HH:MM QUEUE <msg>`. Every message matches `common.EVENT_RE`:

  ```
  START|END|STOP|AWAIT|HOLD|NOTE loop-cKK[-stage] ...
  QUEUE DONE loop-cKK | QUEUE STOPPED loop-cKK
  ```

  Wait on the exact terminal line after the latest `START` (shengji lesson: substring greps match `ABORT … no DONE`).
  `status --stale-min 30` exits 1 when a stage runs and the heartbeat is stale.

## 3. Review gates: one-time vs per cycle

Codex review gates every launch (project rule). The loop turns that into one template review plus **two small
reviews per cycle**. Launches then follow without a separate "status → ready" flip commit: the PASS on the head that
carries the rendered declaration *is* the launch approval, and the runner re-checks it before each stage.

**One-time review.** It is repeated only when a template changes. Each change bumps `TEMPLATE_LOCK.json`'s version
and is reviewed like any code. It covers:

- `scripts/loop/*`, `scripts/learning_loop.py` and their tests;
- `experiments/loop/templates/plan.template.json`:
  - the exact argv of every stage;
  - the seat-factory registry;
  - the `delta_allow` lists;
  - the pin-check rule;
- `datagen.template.json`: the producer declaration shape, lineups and records;
- `value.template.json` and `head.template.json`: the recipes' fixed parts and **the offline gate bars**;
- `dev.template.json` and `heldout.template.json`: the F-gs gate, bar, power (σ .236), backend rule and bank rule;
- `experiments/loop/seed-plan.json`: the reserved range and the per-stage offsets;
- the rule changes this design asks for:
  - the PASS on a cycle PR's head is the launch approval (no flip commit);
  - the loop's seed reservation is enforced by the loop's intrusion guard, not by `check_seed_blocks`;
  - a second attempt only after a stop with no computed verdict.

**Per cycle: R1, the cycle-open PR.** The diff may touch only `experiments/loop/cycles/cKK.params.json` and
`experiments/loop/cKK/` (enforced). The reviewer:

1. diffs the params against the runner's `proposed-cKK.params.json` (ideally only nulls filled);
2. checks the new root pins against the sealed `MERGED.json` sha256 in the previous cycle's datagen receipt;
3. checks the init `pt_sha256`;
4. runs `learning_loop.py check --cycle K --phase open`, which proves every rendered file is byte-identical to the
   locked templates plus these params;
5. checks any intentional parameter change (data size, shares, search setting, screen sizes, backend). Each is one
   line.

**Per cycle: R2, the pin-fill PR.** The diff may touch only:

- the params' `pins` block;
- `checkpoints/loop-cKK-*.meta.json`;
- the `PINS`/`PINS_V3` line in `scripts/value_swap_seat.py`;
- the rendered DEV and held-out declarations.

The runner itself refuses pins whose `train_seal_sha256` differs from the sealed train receipt, and a composition
that differs from the gated one. The reviewer:

1. runs `check --phase pins`;
2. reads the one PINS hunk;
3. checks that the meta sha256s match the export.

This is the only per-cycle code hunk. A follow-up could move loop pins to a data registry and remove it.

**Never reviewed per cycle:** stage launches, verdicts (computed by the reviewed tools), the cycle close and the
next proposal. **Jerry's calls:**

- promotion of a release candidate;
- release PRs;
- anything on OpenHex;
- template-level policy changes (the bars, the GS share floor).

The loop never merges, promotes, uploads or changes a ladder bot. Cycle PRs merge under the usual rule (Codex PASS
+ green CI). Stages pin the PR head, so a merge between stages changes nothing that is running.

Bus protocol per cycle:

1. post the ask comment;
2. `agent-bus send --kind ask-ready --ref <comment> --head <40-hex>`;
3. after a PASS, `learning_loop.py bind --cycle K --gate open|pins --pr N` and `run`.

## 4. Seeds

`experiments/loop/seed-plan.json` reserves seeds 40,000,000–49,999,999: 25 cycles of 400,000. A remote scan on
2026-12-17 found 0 overlaps among 619 declared intervals.

Cycle *k*'s seeds are a pure function of *k*: datagen train/test, smoke and qualification, DEV and held-out
(capacity 8,192 and 10,240 seeds x 4 rotations), plus a spare block. No cycle needs a fresh seed review.

- The plan uses no field `check_seed_blocks` reads, so it never collides with the cycle declarations rendered
  from it. Those declarations carry ordinary `split`/`seeds` fields, which every other branch's seed check sees.
- `seedplan.intrusions` refuses any foreign declaration inside the range, and any loop declaration outside its own
  cycle's block, before every stage.
- Held-out seeds are fresh by construction.
- A DEV control bank (#493 design 2) may be named in a cycle's params once #493 merges; render refuses it before
  then. The loop's control is the best seat, which stays the same across consecutive FAILed cycles: exactly when a
  bank saves the most.

## 5. Test-time scaling interface

A seat is a **seat spec**, not a plugin string:

```json
{"factory": "make_r16_vp_to_v3_seat", "value_stem": "checkpoints/value-t16v3", "prior_stem": null,
 "search": {"kind": "default"}}
```

- `best.seat.search` is the serve-time setting that the screens use.
- `datagen.search` is the generator's setting. It may be lighter, for example K = 2 worlds for data and K = 8 for
  serving.
- The template's `seat_factories` registry maps a factory to its plugin pattern and lists the search kinds it
  serves. Render refuses an unknown factory or kind.

When the K-world seat (`claude/test-time-scaling`) is reviewed, one template change registers it, for example
`search_kinds: ["default", "kworld"]` and plugin `…:{value_stem}:k={search_k}`. From then on, serve-time compute is
a per-cycle parameter, and a DEV can screen "same nets, more search" by changing only `best.seat.search` in the
candidate. A cycle that changes search *and* nets confounds the two, so the review should ask for one at a time.

## 6. Throughput and the cycle-time budget

Ultra runs every stage; the Mini adds 2/9 of data generation (6 workers at nice 19).

Data generation is the bulk. The 500k projection is ~8.8 s per game-worker on Ultra; stride 1 and search
recording are assumed to add 10–20%.

| stage | estimate | basis |
|---|---|---|
| datagen 100k | 7–9 h | 500k projection, Ultra 28 workers + Mini 6 |
| train_value | 1–1.5 h | t16v3: ~560 s per epoch over 28M rows; cycle 1 has ~70M rows, +7M per cycle |
| gate_value | 0.5 h | value_v3_gate on test roots |
| train_head + gate | 1.5–2 h | #485 frozen-trunk estimate |
| review_pins (R2) | 1–3 h | Codex latency; the PR is mechanical |
| dev (8,192 games) | 0.25–0.5 h | gs-table-t18: 509–988 games/min |
| heldout (16,384 games) | 0.5–1 h | same |
| review_open (R1) for the next cycle | 1–3 h | Codex latency |
| **cycle** | **~13–20 h** | inside the 2-day target even at 2x |

Pause and resume:

- `learning_loop.py pause --root R` writes `R/hold`. The runner stops at the next stage boundary. During data
  generation, it writes a unique `shard …` marker into each producer's `HOLD`, so the producer stops after the
  shard in flight and nothing is lost. `--now` discards the in-flight shard.
- `resume` removes only markers that still hold our exact text (never a manual hold), then `run` relaunches.
  Producers play only unsealed shards.
- **Pause the loop before inserting a priority screen.** Otherwise the screen's peer guard and the loop's tools
  refuse each other, and a refusal after a job started uses an attempt.

Two options beyond the default, for Jerry:

- **Lagged generation:** start cycle k+1's data while cycle k trains and screens, from cycle k's generator. This
  cuts the cycle to ~10 h, but data lags the best seat by one cycle.
- **Smaller increments:** 50k games per cycle.

Both are parameter changes, not template changes.

## 7. Prerequisites (not in this PR)

The runner checks each tool's `--help` for its `requires_flags` and stops with `prerequisite missing` until the
flag exists. Nothing here implements them.

1. **Release 19** (#529, merged): `make_r16_vp_to_v3_seat` and `PINS_V3` on main (generator and control seat).
2. **Search-recording, two-host producer** (#534, merged): `onpolicy_rows.py --host`, `--check-seal`, `HOLD`,
   `launch_gen500k.sh` `GEN_CONFIG`/`GEN_HOST`. It has no merge flag; the runner writes `MERGED.json` itself.
   The datagen template derives from its `value-data-r19-500k.json`. If that declaration changed when it merged,
   the template is re-derived under a new lock version.
3. **Streaming v3 trainer:** `value_arms.py --stream --pin-root NAME=SHA`. Shard-streaming over every row, the v3
   warm start (`init_from: init` on a v3 checkpoint) and a runtime pin of the cycle's own root. Today
   `value_arms` loads the corpus into memory (t16v3 peaked at ~66.5 GB) and only accepts a committed pin.
4. **Loop value gate:** `value_v3_gate.py --candidate-run` (candidate vs init net on the same rows, the template's
   tests).
5. **Head trainer on loop data:** `train_tiles_policy.py --search-records --trunk-run --gate`, reading
   onpolicy search records on a frozen v3 trunk. Today it reads S0 bulk on t15c.
6. **Admission of the rendered screens:** the cycle-1 pin-fill PR is the first time the DEV/held-out templates
   pass `--admit-only`. If admission needs a field the template lacks, that is a template fix, reviewed once.
7. **GS accel backend:** usable only after its qualification record merges (`screens.gs_backend: accel` is
   refused until then).

## 8. Failure modes

| failure | what the loop does |
|---|---|
| Codex HOLD or no verdict on a cycle PR | `AWAIT`, runs nothing; push a fix, get a PASS, `run` again |
| commit pushed after a review sealed | next stage `STOP: head moved`. The cycle is void; declare the next index (follow-up: a `void` command) |
| params or rendered file hand-edited | render `check` fails at review; runner refuses |
| template edited without a lock bump | render refuses (`TEMPLATE_LOCK`) |
| foreign declaration in the loop's seed range | `STOP` before any job (no attempt used) |
| prerequisite flag absent | `STOP: prerequisite missing` before the job |
| producer, trainer or arena crash; OOM; disk | non-zero rc → `STOP`; rerun is attempt 2 (data resumes per shard) |
| host reboot, tmux session gone without rc | `lost` → `STOP`; attempt 2 |
| ssh to Ultra fails | `STOP: unreachable`; the job record is kept, so the rerun re-attaches |
| runner or Mini dies | jobs continue; rerun re-attaches by session name |
| session ends without a readable rc after writing its result | the result is sealed as that attempt's outcome; never re-run |
| result file present but malformed (truncated JSON, wrong kind or arm, missing digest, smoke seal, non-boolean gate) | stage `refused` for good (fail closed), in the normal and the recovery path; a new declaration decides |
| screen computes no verdict | `STOP`; attempt 2 on a new `-a2` out dir (same seeds; allowed only because no verdict exists) |
| scientific FAIL at any gate | cycle closes FAIL; data carries; best seat unchanged |
| lucky DEV pass | held-out on fresh seeds with a fresh control; promotion still Jerry's |
| gradual regression across cycles | value gate's fixed pre-loop roots (non-inferiority) and full replay of every root |
| priority screen needed | `pause` (stage boundary or shard), run the screen, `resume` |
| stage hangs | heartbeat in `status.json`; `status` exits 1 when stale (watcher alarm) |

## 9. Results hygiene

- Every run is seeded from the plan.
- Every stage receipt records:
  - the rendered argv;
  - the reviewed PR and head;
  - the live main and CONTRACT pins;
  - the params sha256;
  - attempt, start and end times, and elapsed time;
  - the sha256 of the seal or verdict file.
- The verdict files are the tools' own. For screens, `verdict.json` carries per-game outcomes, truncation, the
  uncertainty interval and timing.
- Receipts are write-once. Completed results are never rerun or replaced.
- Weights stay local. Commits carry only `meta.json` files, sha256 values and declarations.

## 10. Runbook

```sh
uv run python scripts/learning_loop.py dry-run --cycles 3 --outcomes dev=FAIL     # walk cycles on fakes
uv run python scripts/learning_loop.py render --cycle K --phase open --write      # after editing cKK.params.json
uv run python scripts/learning_loop.py check  --cycle K --phase open              # the reviewer's byte check
uv run python scripts/learning_loop.py seeds  --scan                               # reservation intrusion scan
uv run python scripts/learning_loop.py bind --root ~/catan-loop --cycle K --gate open --pr N
tmux new -d -s loop-cK "cd ~/Projects/catan-ai && uv run python scripts/learning_loop.py run --root ~/catan-loop --cycle K --events <events.log>"
uv run python scripts/learning_loop.py status --root ~/catan-loop
uv run python scripts/learning_loop.py pause  --root ~/catan-loop   # then: resume --root ~/catan-loop --cycle K
```
