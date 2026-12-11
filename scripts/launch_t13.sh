#!/usr/bin/env bash
# T13 data generation on ultra (experiments/value-data-t13.json): 400,000 games of planner_pv2_tiles_va_p1_explore in
# ONE pass through scripts/direct_shards.py on Cython, with per-game move records (no later replay).
#
#   nohup scripts/launch_t13.sh <40-hex commit> > ~/catan-rank/runs/value-data-t13.log 2>&1 &
#
# Run it from a checkout that has the commit. Steps, each failing closed:
#   1. refuse while another reencode_v2.py / direct_shards.py process is RUNNING on this host (stopped ones, ps stat
#      T, do not count: the paused T10 re-encode holds no CPU);
#   2. export the commit into a fresh snapshot with a COMMIT file (recorded as DONE.json provenance.source_revision);
#   3. copy the local weights from $CATAN_RANK/weights into the snapshot and verify each sha256 against its meta;
#   4. one serial prep through scripts/cython_run.py with every model override unset (native build + parity-checked
#      bind, then scripts/t13_preflight.py: compensated float sum on this interpreter, and the policy must load the
#      snapshot's parity-bound fitted checkpoint, whose sha256 is asserted);
#   5. the frozen T9 trace on this interpreter under Cython: scripts/trace_hash.py T9 seed 2690000 x16 = row 9;
#   6. re-check the guard, then the direct_shards command through scripts/cython_run.py with all cores, refusing
#      unless it loads the asserted checkpoint (recorded in DONE.json provenance.asserted_checkpoint_sha256).
set -euo pipefail

# Codex HOLD @29321b5 P1: cython_run.py passes an explicit model override through; T13 must never inherit one.
unset CATAN_PARAMETER_MODEL CATAN_MODEL_PATH CATAN_TILES_ACCEL
ROW9_TRACE=6eae37ea1ed0312d164fc3c5df72a7c511dd319506c437426bda69cfe5b19bdf

REV=${1:?usage: launch_t13.sh <40-hex commit>}
[[ $REV =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be a full 40-hex sha: $REV" >&2; exit 2; }
RANK=${CATAN_RANK:-$HOME/catan-rank}
PY=${PY:-$RANK/.venv/bin/python}
WORKERS=${T13_WORKERS:-30}  # ultra has 30 cores; declared in experiments/value-data-t13.json
REPO=$(cd "$(dirname "$0")/.." && pwd)
SNAP=$RANK/snapshots/t13-${REV:0:12}
OUT=$RANK/runs/value-data-t13-shards
CONFIG=experiments/value-data-t13.json

stamp() { TZ=America/New_York date '+%Y-%m-%d %H:%M:%S ET'; }
log() { echo "[$(stamp)] $*"; }

guard() {
  # a running producer: any stat other than T (stopped) or Z (zombie)
  local running
  running=$(ps -Ao pid=,stat=,command= | awk -v me=$$ -v pat='scripts/(reencode_v2|direct_shards)[.]py' '
    $1 != me && $2 !~ /^[TZ]/ && $0 ~ pat { print }')
  if [[ -n $running ]]; then
    log "refusing: another producer is running on this host:"
    echo "$running"
    exit 3
  fi
  log "guard ok: no running reencode_v2/direct_shards process (stopped ones ignored)"
}

guard
[[ -x $PY ]] || { log "no python at $PY"; exit 2; }
[[ ! -e $OUT ]] || { log "refusing: $OUT exists (completed results are preserved; a new run needs a new path)"; exit 2; }
[[ ! -e $SNAP ]] || { log "refusing: snapshot $SNAP exists"; exit 2; }
git -C "$REPO" cat-file -e "$REV^{commit}" || { log "commit $REV not in $REPO"; exit 2; }

log "snapshot $REV -> $SNAP"
mkdir -p "$SNAP" "$(dirname "$OUT")"
git -C "$REPO" archive "$REV" | tar -x -C "$SNAP"
echo "$REV" > "$SNAP/COMMIT"

for stem in value_tiles_va_p1 value_tiles_va_t9 value_tiles_v1; do
  cp "$RANK/weights/$stem.npz" "$SNAP/checkpoints/$stem.npz"
  "$PY" - "$SNAP/checkpoints/$stem" <<'PYEOF'
import hashlib, json, sys
stem = sys.argv[1]
want = json.load(open(stem + '.meta.json'))['npz_sha256']
got = hashlib.sha256(open(stem + '.npz', 'rb').read()).hexdigest()
if got != want:
    sys.exit(f'{stem}.npz sha256 {got} != meta {want}')
print(f'{stem}.npz sha256 {got} ok')
PYEOF
done

cd "$SNAP"
log "serial prep: native build + Cython bind + preflight ($("$PY" -V 2>&1))"
PRE=$("$PY" scripts/cython_run.py -- "$PY" scripts/t13_preflight.py --config "$CONFIG" | tail -1)
CKPT=$(printf '%s' "$PRE" | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["checkpoint_sha256"])')
[[ $CKPT =~ ^[0-9a-f]{64}$ ]] || { log "refusing: preflight gave no checkpoint sha256"; exit 4; }
log "preflight ok: $PRE"
log "asserted economic checkpoint sha256 $CKPT"

log "frozen T9 trace (row 9) on this interpreter under Cython"
TRACE=$("$PY" scripts/cython_run.py -- "$PY" scripts/trace_hash.py --policy planner_pv2_tiles_va_t9 \
  --seed 2690000 --games 16 | tail -1)
GOT=$(printf '%s' "$TRACE" | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["combined_sha256"])')
if [[ $GOT != "$ROW9_TRACE" ]]; then
  log "refusing: T9 trace $GOT != row 9 $ROW9_TRACE ($TRACE)"
  exit 5
fi
log "T9 trace ok: $TRACE"

guard
log "start: direct_shards $CONFIG workers=$WORKERS -> $OUT"
set +e
"$PY" scripts/cython_run.py -- "$PY" scripts/direct_shards.py --config "$CONFIG" --output "$OUT" --workers "$WORKERS" \
  --expect-checkpoint-sha256 "$CKPT"
rc=$?
set -e
log "step t13 rc=$rc"
exit $rc
