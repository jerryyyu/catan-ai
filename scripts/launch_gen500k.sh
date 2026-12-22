#!/usr/bin/env bash
# One overnight-sized session of value-data-vpto-500k (experiments/value-data-vpto-500k.json) on ultra. Resumable:
# rerun the same command to continue; it ends cleanly after the shard in flight once GEN_HOURS have passed.
#
#   nohup scripts/launch_gen500k.sh <40-hex commit> >> ~/catan-rank/runs/value-data-vpto-500k.log 2>&1 &
#
# Stage guards, each failing closed:
#   1. this checkout is at <commit> with no change under src, tools, scripts or experiments (the producer seals the
#      head in RUN.json; a later session at another head is refused by the producer);
#   2. no other producer, arena, screen or training process RUNNING on this host (stopped ones, ps stat T, do not
#      count: data generation pauses for screens by literal-PID SIGSTOP, never the other way round);
#   3. a sealed output is final only if onpolicy_rows.py --check-seal --config verifies DONE.json against every shard
#      file AND this declaration's workload (split, exact shard names, selected seat, declaration digest):
#      then exit 0 without playing; a malformed or broken seal refuses (exit 2, nothing deleted);
#   4. the pinned weights the generator loads match their pins (value_swap_seat.verify, u158 meta);
#   5. a native-recorder declaration first passes scripts/recorder_check.py on this host (plain and native recorders give
#      identical data; both speeds logged). It runs once per commit; any difference exits 5 and nothing is generated;
#   6. the producer through scripts/cython_run.py with CATAN_TILES_ACCEL=1 (bind_tiles qualifies float32 first).
#
# Other declarations and hosts (experiments/value-data-r19-500k.json: search recording, two hosts):
#   GEN_CONFIG=experiments/value-data-r19-500k.json GEN_HOST=ultra GEN_WORKERS=28 GEN_STEM=checkpoints/value-t16v3 \
#     GEN_ARM=t16v3 nohup scripts/launch_gen500k.sh <40-hex> >> ~/catan-rank/runs/value-data-r19-500k.log 2>&1 &
#   (the Mini: GEN_HOST=mini GEN_WORKERS=6, under nice). Each host writes its own GEN_OUT root.
# Pause: echo shard > $OUT/HOLD (stop after the shard in flight) or echo now > $OUT/HOLD (discard the in-flight shard;
# it is replayed on resume). A session never starts while $OUT/HOLD exists. Resume: rm $OUT/HOLD and rerun the same
# command. GEN_HOURS bounds a session so a screen can be inserted between sessions.
set -euo pipefail
unset CATAN_PARAMETER_MODEL CATAN_MODEL_PATH

REV=${1:?usage: launch_gen500k.sh <40-hex commit>}
[[ $REV =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be a full 40-hex sha: $REV" >&2; exit 2; }
REPO=$(cd "$(dirname "$0")/.." && pwd)
RANK=${CATAN_RANK:-$HOME/catan-rank}
CONFIG=${GEN_CONFIG:-experiments/value-data-vpto-500k.json}
OUT=${GEN_OUT:-$RANK/runs/$(basename "$CONFIG" .json)}
WORKERS=${GEN_WORKERS:-30}
HOURS=${GEN_HOURS:-10}
STEM=${GEN_STEM:-checkpoints/value-t15c}
ARM=${GEN_ARM:-t15c}
HOSTARG=()
[[ -n ${GEN_HOST:-} ]] && HOSTARG=(--host "$GEN_HOST")

log() { echo "[$(TZ=America/New_York date '+%Y-%m-%d %H:%M:%S ET')] $*"; }

cd "$REPO"
[[ $(git rev-parse HEAD) == "$REV" ]] || { log "refusing: HEAD $(git rev-parse HEAD) is not $REV"; exit 2; }
[[ -z $(git status --porcelain -- src tools scripts experiments) ]] || { log "refusing: dirty tree"; exit 2; }
PYRUN=(uv run -q --group native --with numpy --with torch==2.15.0 python)
if [[ -e $OUT/DONE.json ]]; then   # final only if it parses and every shard file matches it
  if "${PYRUN[@]}" scripts/onpolicy_rows.py --check-seal --config "$CONFIG" ${HOSTARG[@]+"${HOSTARG[@]}"} --out "$OUT"; then
    log "sealed already: $OUT/DONE.json verified (nothing to do)"; exit 0
  fi
  log "refusing: $OUT/DONE.json exists but does not verify (malformed or broken seal; nothing deleted)"; exit 2
fi

if [[ -e $OUT/HOLD ]]; then log "held: $OUT/HOLD exists ($(cat "$OUT/HOLD")); rm it to resume"; exit 4; fi

running=$(ps -Ao pid=,stat=,command= | awk -v me=$$ '
  $1 != me && $2 !~ /^[TZ]/ && $0 ~ /scripts\/(onpolicy_rows|arena_value_rows|direct_shards|reencode_v2|value_arms|openhex_arena)[.]py/ { print }')
if [[ -n $running ]]; then log "refusing: another producer, screen or training is running:"; echo "$running"; exit 3; fi
log "guard ok at $REV; out $OUT; workers $WORKERS; hours $HOURS"

"${PYRUN[@]}" -c "
import json, hashlib, sys
sys.path.insert(0, 'scripts')
from value_swap_seat import verify
assert verify('$STEM') == '$ARM'
meta = json.load(open('checkpoints/u158.meta.json'))
assert hashlib.sha256(open('checkpoints/u158.npz', 'rb').read()).hexdigest() == meta['npz_sha256']
print('weights ok')"

export CATAN_TILES_ACCEL=1
if grep -q '"record_rows"' "$CONFIG"; then
  log "recorder check: plain against native on this host"
  "${PYRUN[@]}" scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 "${PYRUN[@]}" scripts/recorder_check.py \
    --config "$CONFIG" --host "$GEN_HOST" --workers "$WORKERS" --out "$OUT.recorder-check" \
    || { log "refusing: the recorder check did not pass; no batch game was played"; exit 5; }
  if [[ -e $OUT/HOLD ]]; then log "held during the recorder check: rm $OUT/HOLD to resume"; exit 4; fi
fi
log "session start"
rc=0
CATAN_TILES_ACCEL=1 "${PYRUN[@]}" scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 "${PYRUN[@]}" \
  scripts/onpolicy_rows.py --config "$CONFIG" ${HOSTARG[@]+"${HOSTARG[@]}"} --out "$OUT" --workers "$WORKERS" --hours "$HOURS" || rc=$?
log "session end rc=$rc"
exit $rc
