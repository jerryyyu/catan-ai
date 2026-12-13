#!/usr/bin/env bash
# T14 data generation on ultra (experiments/value-data-t14.json): 500,000 games of the declaration's selected_policy
# in ONE pass through scripts/direct_shards.py on Cython, with v2 per-game move records (no later replay).
#
#   nohup scripts/launch_t14.sh <40-hex commit> > ~/catan-rank/runs/value-data-t14.log 2>&1 &
#   T14_PART=b nohup scripts/launch_t14.sh <40-hex commit> > ~/catan-rank/runs/value-data-t14b.log 2>&1 &  # T14b, 22 workers
#
# The commit must set selected_policy (the launch commit, citing the #120 receipt) and status ready (Jerry's go);
# scripts/t14_preflight.py refuses otherwise.
#
# Run it from a checkout that has the commit. Steps, each failing closed:
#   1. refuse while another reencode_v2.py / direct_shards.py process is RUNNING on this host (stopped ones, ps stat
#      T, do not count: the paused T10 re-encode holds no CPU);
#   2. export the commit into a fresh snapshot with a COMMIT file (recorded as DONE.json provenance.source_revision);
#   3. copy the local weights from $CATAN_RANK/weights into the snapshot and verify each sha256 against its meta; for
#      the T12 DEV option also the selected arm's npz (arm from #120's selected_arm, exported as
#      CATAN_ARENA_SELECTED_ARM), checked against its meta and #120's arm pin;
#   4. one serial prep through scripts/cython_run.py with every model override unset (native build + parity-checked
#      bind, then scripts/t14_preflight.py: no override, selected_policy set, status ready, compensated float sum on
#      this interpreter, and the policy must load the snapshot's parity-bound fitted checkpoint, whose sha256 is
#      asserted);
#   5. the frozen T9 trace on this interpreter under Cython: scripts/trace_hash.py T9 seed 2690000 x16 = row 9;
#   6. re-check the guard, then the direct_shards command through scripts/cython_run.py with all cores, refusing
#      unless it loads the asserted checkpoint (recorded in DONE.json provenance.asserted_checkpoint_sha256).
set -euo pipefail

# Codex HOLD @29321b5 P1: cython_run.py passes an explicit model override through; T14 must never inherit one.
unset CATAN_PARAMETER_MODEL CATAN_MODEL_PATH CATAN_TILES_ACCEL
ROW9_TRACE=6eae37ea1ed0312d164fc3c5df72a7c511dd319506c437426bda69cfe5b19bdf

REV=${1:?usage: launch_t14.sh <40-hex commit>}
[[ $REV =~ ^[0-9a-f]{40}$ ]] || { echo "commit must be a full 40-hex sha: $REV" >&2; exit 2; }
RANK=${CATAN_RANK:-$HOME/catan-rank}
PY=${PY:-$RANK/.venv/bin/python}
WORKERS=${T14_WORKERS:-30}  # ultra has 30 cores; declared in experiments/value-data-t14.json
REPO=$(cd "$(dirname "$0")/.." && pwd)
SNAP=$RANK/snapshots/t14-${REV:0:12}
OUT=$RANK/runs/value-data-t14-shards
CONFIG=experiments/value-data-t14.json
RECEIPT=
QUALIFY=()
if [[ ${T14_PART:-} == b ]]; then  # T14b (experiments/value-data-t14b.json): the 450,000 games T14 never wrote
  CONFIG=experiments/value-data-t14b.json; OUT=$RANK/runs/value-data-t14b-shards; SNAP=$RANK/snapshots/t14b-${REV:0:12}
  # Codex HOLD on #397: T14b alone is float32 on the Accelerate kernel (its declaration's tiles_accel); the preflight
  # requires the flag, the float32 t12s + P1 nets on that kernel, and the --qualify matched control, bound below.
  export CATAN_TILES_ACCEL=1
  RECEIPT=$RANK/runs/value-data-t14b-preflight.json
  QUALIFY=(--qualify 16)
  # Codex HOLD on #408: T14b defaults to 22 workers (its declaration's launch_workers; the declared 'workers' stays
  # T14's 30 for identity) and records the effective count in a separate run record before any game.
  WORKERS=${T14_WORKERS:-22}
  RUNREC=$RANK/runs/value-data-t14b-run.json
elif [[ -n ${T14_PART:-} ]]; then
  echo "T14_PART must be unset or b: $T14_PART" >&2; exit 2
fi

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
[[ -z $RECEIPT || ! -e $RECEIPT ]] || { log "refusing: $RECEIPT exists"; exit 2; }
[[ ! -e $SNAP ]] || { log "refusing: snapshot $SNAP exists"; exit 2; }
git -C "$REPO" cat-file -e "$REV^{commit}" || { log "commit $REV not in $REPO"; exit 2; }

log "snapshot $REV -> $SNAP"
mkdir -p "$SNAP" "$(dirname "$OUT")"
git -C "$REPO" archive "$REV" | tar -x -C "$SNAP"
echo "$REV" > "$SNAP/COMMIT"

POLICY=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_policy"])' "$SNAP/$CONFIG")
log "selected_policy: $POLICY"
STEMS="value_tiles_va_p1 value_tiles_va_t9 value_tiles_v1"
PIN=
if [[ $POLICY == planner_pv2_tiles_p1et_t12dev_explore ]]; then
  # needs #120 merged: its policy module and declaration with selected_arm and arm_pins
  ARM=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["selected_arm"] or "")' \
    "$SNAP/experiments/openhex-p1et-t12-dev.json")
  [[ $ARM =~ ^t12[a-z]+$ ]] || { log "refusing: openhex-p1et-t12-dev.json has no selected_arm ($ARM)"; exit 2; }
  PIN=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["arm_pins"][sys.argv[2]]["npz_sha256"])' \
    "$SNAP/experiments/openhex-p1et-t12-dev.json" "$ARM")
  export CATAN_ARENA_SELECTED_ARM=$ARM
  STEMS="$STEMS value_tiles_dev_$ARM"
  cp "$RANK/weights/value_tiles_dev_$ARM.meta.json" "$SNAP/checkpoints/" 2>/dev/null || true
fi
for stem in $STEMS; do
  cp "$RANK/weights/$stem.npz" "$SNAP/checkpoints/$stem.npz"
  "$PY" - "$SNAP/checkpoints/$stem" "$PIN" <<'PYEOF'
import hashlib, json, sys
stem, pin = sys.argv[1], sys.argv[2]
want = json.load(open(stem + '.meta.json'))['npz_sha256']
got = hashlib.sha256(open(stem + '.npz', 'rb').read()).hexdigest()
if got != want:
    sys.exit(f'{stem}.npz sha256 {got} != meta {want}')
if '_dev_' in stem and got != pin:
    sys.exit(f'{stem}.npz sha256 {got} != the #120 arm pin {pin}')
print(f'{stem}.npz sha256 {got} ok')
PYEOF
done

cd "$SNAP"
log "serial prep: native build + Cython bind + preflight ($("$PY" -V 2>&1))"
PRE=$("$PY" scripts/cython_run.py -- "$PY" scripts/t14_preflight.py --config "$CONFIG" ${QUALIFY[@]+"${QUALIFY[@]}"} | tail -1)
if [[ -n $RECEIPT ]]; then  # the runtime (dtype, kernels, Accelerate binary sha256, qualification) bound before any game
  (set -o noclobber; printf '%s\n' "$PRE" > "$RECEIPT")
fi
CKPT=$(printf '%s' "$PRE" | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["checkpoint_sha256"])')
[[ $CKPT =~ ^[0-9a-f]{64}$ ]] || { log "refusing: preflight gave no checkpoint sha256"; exit 4; }
log "preflight ok: $PRE"
log "asserted economic checkpoint sha256 $CKPT"

log "frozen T9 trace (row 9) on this interpreter under Cython"
TRACE=$(env -u CATAN_TILES_ACCEL "$PY" scripts/cython_run.py -- "$PY" scripts/trace_hash.py --policy planner_pv2_tiles_va_t9 \
  --seed 2690000 --games 16 | tail -1)
GOT=$(printf '%s' "$TRACE" | "$PY" -c 'import json, sys; print(json.load(sys.stdin)["combined_sha256"])')
if [[ $GOT != "$ROW9_TRACE" ]]; then
  log "refusing: T9 trace $GOT != row 9 $ROW9_TRACE ($TRACE)"
  exit 5
fi
log "T9 trace ok: $TRACE"

guard
if [[ -n ${RUNREC:-} ]]; then  # the effective worker count, written exclusively before any game (DONE.json carries cfg's 30)
  [[ ! -e $RUNREC ]] || { log "refusing: $RUNREC exists"; exit 3; }
  printf '{"config": "%s", "source_revision": "%s", "effective_workers": %d, "declared_workers": 30, "started": "%s"}\n' \
    "$CONFIG" "$REV" "$WORKERS" "$(stamp)" > "$RUNREC"
  log "run record $RUNREC: effective_workers=$WORKERS"
fi
log "start: direct_shards $CONFIG workers=$WORKERS -> $OUT"
set +e
"$PY" scripts/cython_run.py -- "$PY" scripts/direct_shards.py --config "$CONFIG" --output "$OUT" --workers "$WORKERS" \
  --expect-checkpoint-sha256 "$CKPT"
rc=$?
set -e
log "step t14 rc=$rc"
exit $rc
