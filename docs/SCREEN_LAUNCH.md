# Launching a screen

This is the standard path for running a declared OpenHex arena screen after Codex
has passed it. Use these two scripts. Do not write a new shell launcher for each
screen. Every step fails closed: the first refusal stops the launch, and nothing
runs on a partial pass.

## 1. Prepare a fresh clone

```sh
uv run python scripts/prepare_screen_clone.py ~/Projects/catan-ai-<name> \
    --from ~/Projects/<worktree-with-artifacts> \
    --config experiments/<name>.json --ref <full 40-hex PR head>
```

If the clone does not exist, the script creates it as a detached worktree at
`--ref`. It then fills in the gitignored local artifacts that a fresh clone lacks
and checks each one against a committed pin:

- `checkpoints/<stem>.npz` for every stem with a committed `.meta.json`
  (`npz_sha256`) that the source has. The config's `artifacts` pins must agree
  with those metas. These stems are required:
  - `value_tiles_va_t9`, which `cython_run`'s parity probe needs;
  - `value_tiles_va_t12s` and `u158`, which seat builds hash-check;
  - every `checkpoints/...` stem the config names.
- `runs/catanrl-local-critics/*`, checked against the critic pins in
  `tools/openhex/catanrl.py`. This step is required whenever a catanrl seat is
  used.
- Symlinks from `runs/external/{openhex,catanrl,catanrl-openhex-v1,catanrl-openhex-v2}`
  to the source's installs. `good-settler` is linked only when the config seats
  GoodSettler.

Next it runs the identity checks from the clone's own code: OpenHex `verify()`,
then `catanrl.identity(root, variant)` for each catanrl variant seated (always
including `openhex-v2-tight-batch`). If the config seats GoodSettler, it also
checks the GoodSettler source commit and weights hash. It writes
`runs/screen-clone/manifest.json`, which is gitignored. It refuses if any of these
is missing or mismatched, or if the clone is not clean afterwards. It never
overwrites an existing artifact whose hash differs from the pin.

## 2. Guards, then run

```sh
tmux new -d -s <name> "cd ~/Projects/catan-ai-<name> && uv run python scripts/screen_launch.py run \
    --pr N --head <40-hex> --config experiments/<name>.json --out runs/<name>-v1 --workers 8 \
    --events <events.log>"
```

`guards` takes the same arguments without `--workers`. It runs every check and
stops before the arena, so use it for a dry run. Only `guards` accepts `--skip`;
`run` never skips a check. The checks run in this order:

| guard | refuses when |
|---|---|
| `python` | the interpreter (default `uv run -q --group native --with numpy --with torch==2.15.0 python`) cannot import numpy and torch, or a bare `python` does not resolve inside it. The worktree `.venv/bin` comes first on `PATH`. |
| `head` | `--head` is not the full 40-hex sha, or the worktree HEAD differs from it |
| `clean` | `git status --porcelain --untracked-files=all` is non-empty. A stray `nohup.out` counts. |
| `pr-head` | `gh pr view N` reports a different head |
| `holds` | `<worktree>/hold`, `<log-dir>/hold` or any `--hold` path exists |
| `verdict` | the latest `Codex PASS`/`Codex HOLD` comment on the PR is a HOLD, or is a PASS whose first line does not name the full head (this replaces `verdict_ok.py`) |
| `fetch` | `git fetch origin` fails |
| `main-contract` | origin main differs from `--main`, or `docs/CONTRACT.md` at that main cannot be read, is empty, or its sha256[:16] differs from `--contract`. The sha is taken in the same form as the shell pins. Both pins are optional, and new runs leave them unset (`AGENTS.md`, "Starting experiments"). |
| `artifacts` | `prepare_screen_clone` in verify-only mode fails: an npz, a critic or an external is missing or mismatched, or `catanrl.identity` or OpenHex `verify` fails. This runs before the slow seed scan. |
| `seeds` | any remote config's seed interval overlaps this config's block. Arena blocks on both sides are widened to all 4 seat rotations (`[s, s + 4n - 1]`). Only an identical interval from the same-named config counts as this config's own, and the check refuses if that declaration is on no remote ref. The batched `check_seed_blocks.remote_configs` does the reading, and any git failure refuses. |
| `peers` | another arena (`--config` or `--admit-only`), `parallel_search_eval` or a training job is running. The launcher's own process tree (ancestors and children) is excluded, so a wrapper shell never matches itself. |
| `ram` | free plus inactive memory is below `--min-ram-gb` (default 6) |
| `out-absent` | `--out` already exists |
| `admit` | `cython_run.py -- env CATAN_TILES_ACCEL=1 <python> scripts/openhex_arena.py --admit-only <config>` exits non-zero. The config is the argument to `--admit-only`. |

`run` then starts the arena on Cython with the config's declared command
(`--out`, `--workers`, `--quiet`, plus `CATAN_TILES_ACCEL=1` when `tiles_accel`
is true). When the arena exits 0, or exits 1 with `summary.json` written (the
counted-crash class), `run` computes `--verdict` into `<out>/verdict.json`.
The run's last log line is either `QUEUE DONE <name>` or
`QUEUE STOPPED <name>`.

Logs (`queue.log`, `admit.out`, `arena.out/.err`, `verdict.out/.err`) go to
`--log-dir`. The default is `~/.cache/catan-screen-launch/<name>`, and a log
directory inside the worktree is refused.

## 3. Chaining

```sh
uv run python scripts/screen_launch.py wait-for --tmux <prev> --log <prev log-dir>/queue.log --done-line 'QUEUE DONE <prev>'
uv run python scripts/screen_launch.py wait-for --verdict <path>/verdict.json --gate F-crl
```

With `--tmux`, the session name must match exactly (`tmux has-session -t "=name"`).
After the session ends, the log's last line, with its timestamp removed, must equal
the done-line. With `--verdict`, the file must exist and record `"verdict": "PASS"`.
`--gate` additionally requires that gate to pass. This covers conditional
launches. Any other outcome exits 1, so `wait-for ... && screen_launch.py run ...`
starts the next screen only when its condition holds.

## 4. GoodSettler opponents: PyTorch seat or accel backend

A GoodSettler-table screen seats `plugin:tools.openhex.goodsettler:make:uniform`, the pinned PyTorch worker. The C++/
Accelerate backend from #481 (`plugin:tools.openhex.goodsettler_accel:make:uniform`) is about 4.5x faster per game, but
it is a different opponent with its own identity, so it is qualified on its own and never treated as an alias.

**Why a paired screen can use it.** Both arms of a paired screen face the same opponent, so the gate only needs that
opponent to be deterministic and pinned. It does not need bit-identity with the PyTorch seat. Admission
(`scripts/openhex_arena.admit_goodsettler_accel`) seals the backend, binary and source sha256, Accelerate linkage, the
GoodSettler source, weights and engine, and the variant. Every game row must report that sealed identity at every accel
seat, or the receipt, pair, merge and verdict refuse. A wrong binary, a build without Accelerate, any argument other than
`uniform`, or the seat used as a candidate is refused before any game.

**When it may substitute.** Only after both parts of `experiments/gs-accel-qualification.json` pass for that exact
binary:

- (a) parity: 1,024 GS x 4 games, PyTorch vs accel, with full action-log comparison and an accel replay for determinism;
- (b) equivalence: Release 18 + 3x accel vs + 3x PyTorch on 1,024 seeds x 4 rotations, with TOST within +-1 pp.

Part (a) alone does not license substitution. Its divergence rate is measured at a GoodSettler-only table, so it does
not bound how often the backends diverge at a mixed table. There our seat steers GoodSettler into other states, and the
divergence rate there can differ. That is why part (b) measures strength equivalence directly at the mixed table, and
why every screen still seals the accel identity per game. Substitution stays blocked until both parts are verified as
passing.

`scripts/gs_accel_qualify.py verdict` judges the two parts. It rebuilds part (a) from the retained evidence alone. The
rows must be exactly the declared seeds at rotation 0, and every log hash must match its kept gzip log. Equality comes
from the hashes, health from the raw fields, and the replay must cover the declared first 64 seeds. Both GoodSettler
identities must match the equivalence run's seals. Admission exempts only the canonical equivalence file, unchanged. A PASS is recorded by a PR that adds the binary to
`tools/openhex/goodsettler_accel_qualified.json`. Until that PR merges, admission refuses the accel seat in every config
except the qualification's own equivalence run. After it merges, the accel seat may stand in for the PyTorch seat in new
DEV screens and in GoodSettler-table data generation. A rebuilt binary with a different sha256 needs its own
qualification. A screen declares one backend for all its arms. It never mixes backends between candidate and control.

**Qualified builds.** Binary `7602641203b7fe9c…` (source `1aa679051fced52b…`) passed on 2026-12-17 (Ultra,
`runs/gs-accel-qual-v1`, main `af36e6d0`, verdict sha256 `278a1ce39fc1bcc8…`). Parity: 0 of 1,024 paired games
divergent, 0 unhealthy, accel replay identical. Equivalence: +0.00 pp, TOST CI [-0.51, +0.51] pp, win share 0.1543
for both backends over 4,096 games. The record and receipt sha256s are in
`tools/openhex/goodsettler_accel_qualified.json`. Every other binary is still refused.

**Claims.** Any result stated against GoodSettler, and above all a claim about the 25% upload bar, names the backend that
produced it (PyTorch seat or accel, with its binary sha256). An accel-backend result can support an upload-bar claim only
when that binary has a PASS qualification. Even then, the claim cites the qualification verdict next to its own receipt.
Results from before the qualification stay attached to the backend they ran on.
