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
