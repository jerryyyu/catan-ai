# Archived run outputs (off this machine)

Completed results are never deleted; large raw outputs are moved off this machine once their sealed receipts and
summaries are recorded (board issue #1, `docs/POLICIES.md`, `docs/results/LADDER.md`). Each archive directory on
ultra holds the files at their original relative paths plus `MANIFEST.sha256`, the per-file SHA-256 list that was
verified against the local copies before those copies were deleted.

## ultra:~/catan-rank/archive/mini-2026-12-01 (30 GB, 6,618 files)

Moved 2026-12-01 (owner cleanup decision). Paths are relative to `/Users/jerryyu/Projects/` at the time; the
`catan-ai/runs/...` entries were this checkout's `runs/`, and the `catan-ai-vadevjs/runs/...` entries were the
value-arms JSettlers DEV and held-out game logs (worktree removed after archiving).

| Archived path |
|---|
| `runs/confirmatory-resource-rehearsal-v1` |
| `runs/economic-parameters-v13-external-heldout-v1.json` |
| `runs/economic-parameters-external-heldout-v1.json` |
| `runs/economic-parameters-tactical-heldout-v1.json` |
| `runs/offer-accept-heldout-tables-v1.json` |
| `runs/planner-unified-heldout-v1.json` |
| `runs/planner-offer-heldout-v1.json` |
| `runs/offer-sparse-dev-v1.json` |
| `runs/offer-guard-dev-v1.json` |
| `runs/offer-powered-dev-v1.json` |
| `runs/finish-powered-dev-v2.json` |
| `runs/opening-search-powered-dev-v1.json` |
| `runs/offer-accept-dev-v1.json` |
| `runs/planner-devfix-dev-v1.json` |
| `runs/learned-regression-holdout-v1.json` |
| `runs/offer-accept-heldout-v1.json` |
| `catan-ai-vadevjs/runs/jsettlers-va-dev` |
| `catan-ai-vadevjs/runs/jsettlers-va-heldout` |

## ultra:~/catan-rank/archive/mini-2026-11-10 (30 GB, 66,302 files)

Moved 2026-11-10: 36 evaluator `.shards` directories of `runs/` (each with its merged receipt kept here) and the
JSettlers / STAC game logs of the exact-search and tiles screens (`jsettlers-retest`, `jsettlers-exact-heldout`,
`jsettlers-exact-dev`, `jsettlers-heldout`, `jsettlers-match*`, `stac-*`). The full list is that directory's
`MANIFEST.sha256`.

## Restoring

```bash
rsync -a ultra:catan-rank/archive/mini-2026-12-01/catan-ai/runs/<name> runs/
shasum -a 256 -c <(grep "<name>" MANIFEST.sha256)   # from the archive directory
```
