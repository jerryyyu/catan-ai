# Process changes and what they used to catch

When a check is removed, record here what it used to catch. Look again after about ten runs. If something slipped
through, bring back that one check, not the whole process.

## 2026-12-22: lighter rules for starting experiments (Jerry)

Agreed with the Sheng Ji project, which made the first change the same day.

**Why.** Over 14 experiment and release PRs (#630 to #658) Codex gave 44 verdicts, 14 of them HOLDs. PRs that reused
reviewed tools averaged 0.6 HOLDs; PRs with new tooling averaged 1.8, several for a crash in the last step. Hosted CI
takes a median of 18 minutes and up to 46. Merges waited for hours on runs that pinned main.

| Removed or changed | What it used to catch | What covers it now |
|---|---|---|
| Waiting for CI before a run | Broken tests outside the changed files | Relevant tests on the host before the run; full CI before any merge |
| Pinning main and freezing merges | A merge changing code under a queued run; a run starting on old code that main has since fixed or sped up | The run's own clone, and one look at what merged since the reviewed commit, recorded with the run (gap found by Codex in review of #659) |
| Review of small Mini tests | Mistakes in exploratory code | Review before anything is built on the result |
| Several asks per experiment | Late changes of plan | One ask with the choosing rule written first |

**Kept:** independent review of anything that decides a result, bars and sizes fixed before the run, games as the
judge of strength, host checks before launch.

**Ten-run check.** Add a line per run started under these rules: date, PR, what was skipped, anything that slipped.

| Date | Run | Skipped | Slipped through |
|---|---|---|---|

## 2026-12-23: one check before the ask, and a shared limit on the Mini (one-week trial, Jerry)

**Why.** On #648 to #664, 2026-12-22 and the night after, Codex wrote 16 HOLDs and 17 PASSes, plus one HOLD on the
Ultra package on #1. From the first HOLD to the next PASS took a median of 31 minutes. The 41 findings by cause.
The last column is an estimate from reading them (15 of 41 in all), not a replay of each mistake:

| Cause | Findings | Now |
|---|---:|---|
| Old, changed or same-named file accepted | 9 | `run_step.py` should refuse 8 where it is used; `preflight.py` flags `[ -s file ] \|\| cmd` |
| Error in the logic of new code | 6 | Review |
| Failed check or missing data does not stop the run | 5 | `preflight.py` flags 1 (a shell script without `set -euo pipefail`) |
| Rows or games counted wrong, repeated or in both train and test | 5 | Review |
| A step, a test or lint fails on first use | 4 | `preflight.py` runs lint, the tests that mention a changed file, and the tiny run |
| Rounding before a comparison, or a time checked too early | 4 | `preflight.py` flags 1 (Python only) |
| Bar, power or wording of the declaration | 3 | Shared arena checks power; review |
| Two starts, a bypassed launcher, or the wrong process stopped | 3 | `run_step.py` and `screen_launch.py run` hold a lock: 1 |
| Memory grows over a run; main moved | 2 | Review |

**The Mini.** `mini_slot.py` lets Catan jobs use 4 slots at low priority. With 11 busy processes on the 10 cores, each
got 0.35 to 0.6 of a core. Adding short test jobs, 6 at once finished 4.5 a second and 10 at once 5.6, so more than 6
mostly adds waiting. Use 6 for the whole machine once every project takes slots.

**Same day, second step.** The limit is now 6 for the whole machine, to share with Sheng Ji. `--urgent REASON` skips the
queue and is logged. `--quiet` waits for a quiet machine for a timing run, and exits without running if it never comes.
Its default, a load under 4 for a minute, is a cautious guess and not a measurement.

**Check on 2026-12-30.** Count HOLDs per PASS (was 0.94) and the median time from HOLD to PASS (was 31 minutes) on new
run asks, and how many findings fall in rows 1, 3, 5 and 6 (was 22 of 41). Read the waits and the load in
`~/.cache/mini-slots/log.jsonl`. Remove what did not help.

## 2026-12-23: preflight under ten minutes, on the right engine

On #670 the preflight ran 25 minutes on plain Python and failed 17 tests that need the native engine. It now runs every
test that mentions a changed file as CI does, and only the tests close to the change natively with local weights. On
#670's commit, in one slot, that took 4.2 minutes before the tiny run. All 70 files natively passed but took 47 minutes.
What it no longer covers: 65 of those files without their local weights, which CI does not cover either. `--all`
runs them, and the preflight requires it when shared code changes (engine, policies, encodings, release identity).

## 2026-12-23: each project's share of the Mini is enforced

At 16:20 ET Catan jobs held all six slots, against the agreed three: five agents had each taken one or two.
`mini_slot.py` now counts slots per project (catan, or other). A job that would give its project a fourth slot waits.
With `--short`, for jobs under 20 minutes, it may use free slots while no job of the other project waits for one. The
preflight is marked short unless it runs with `--all`. The 20 minutes are not enforced; `--status` shows who is over.

## 2026-12-24: long jobs may use five slots at night

On the night of 2026-12-23 a long job ran about nine hours on one slot while three stood free. Agreed with Sheng Ji:
from 23:00 to 06:00 New York time `mini_slot.py --night MINUTES` lifts the share of three, for both projects alike. The
busy slots stay at five or fewer, and the job is stopped at its limit or at 06:00. It starts only if nobody waits, no
reserved window (`--reserve`) overlaps it, 15 GB of disk are free and no marked live bot (`--live-bot PID`) runs.
A bot that nobody marks is not seen. Look on 2026-12-31 at how many night jobs ran and how many were stopped (log.jsonl).
