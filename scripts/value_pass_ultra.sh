#!/bin/bash
# The second-pass test on Ultra: value_pass_ultra.sh HEAD
# Polish (arm P), then one more full pass (arm F) if time allows, then the offline check that names at most one net for a screen
# (experiments/valtargets/second-pass.json). It never starts a screen. Rerun the same command after a stop: finished arms are
# kept and a stopped arm continues from its last saved group. The training loop is value_arms.py; this only orders the steps,
# which no runner in the repo does (value_size_ultra.sh drives another trainer).
set -uo pipefail
HEAD=$1
cd "$(dirname "$0")/.."
RUNS=${RUNS:-$HOME/catan-rank/runs}; OUT=$RUNS/vt-second-pass; NETS=$RUNS/vt-nets
RULE=experiments/valtargets/second-pass.json
C02V=f03760be3999f766f66f74c556c95c38580f15423678d6204b55f39633aa4361
NEED_GIB=${NEED_GIB:-34}      # c02v used 24 GiB (48 free at the start, 24 at the lowest, 2026-12-21); plus the 8 GiB floor and 2
FLOOR_GIB=${FLOOR_GIB:-8}     # Jerry's guard for these runs: three readings in a row below it, 20 s apart
DISK_GIB=${DISK_GIB:-60}; DISK_FLOOR_GIB=${DISK_FLOOR_GIB:-40}   # as c02v's queue
DEVICE=${DEVICE:-mps}; F1_WORKERS=${F1_WORKERS:-24}; SMOKE=${SMOKE:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=${PY:-"uv run -q --group native --with numpy --with torch==2.15.0 python"}
say() { echo "$(TZ=America/New_York date '+%F %T ET') $*"; }
die() { say "STOPPED $*"; exit 1; }
sha() { shasum -a 256 "$1" | cut -c1-64; }
free_gib() { vm_stat | awk '/page size/{p=$8} /Pages (free|inactive|speculative)/{gsub("\\.","",$NF); n+=$NF} END{printf "%d", n*p/1073741824}'; }
disk_gib() { df -g "$HOME" | awk 'NR==2{print $4}'; }
tree() { local p; for p in $(pgrep -P "$1"); do tree "$p"; echo "$p"; done; }
[ "$(git rev-parse HEAD)" = "$HEAD" ] || die "head is not $HEAD"
[ -z "$(git status --porcelain --untracked-files=no)" ] || die "tracked files changed"
[ -n "$SMOKE" ] || [ "$(sha "$RUNS/vt-c02v/c02v.pt")" = $C02V ] || die "c02v checkpoint differs"
mkdir -p "$OUT"
[ -e "$OUT/started" ] || date +%s > "$OUT/started"
train() {   # arm: 0 done; waits for memory, watches it, resumes after a memory stop
  local arm=$1 cfg=experiments/valtargets/$1.json dir=$RUNS/vt-$1 pid low lowest n m p rc try=0
  while [ ! -e "$dir/DONE.json" ]; do
    try=$((try + 1)); [ $try -le 4 ] || die "$arm stopped for memory three times"
    until [ "$(free_gib)" -ge "$NEED_GIB" ]; do say "$arm waits for $NEED_GIB GiB free, has $(free_gib)"; sleep 60; done
    [ "$(disk_gib)" -ge "$DISK_GIB" ] || die "under $DISK_GIB GiB of disk"
    say "START $arm (try $try, free $(free_gib) GiB)"
    nice -n 10 $PY scripts/value_arms.py --config "$cfg" --arm "$arm" --runs "$RUNS" --out "$dir" --device "$DEVICE" --stream \
      --require-all-rows --buffer-rows 2000000 --prefetch --save-groups 4 --read-workers 8 --view-workers "${VIEW:-16}" \
      >> "$OUT/$arm.log" 2>&1 &
    pid=$!; low=0; lowest=9999; n=0
    while kill -0 $pid 2>/dev/null; do
      m=$(free_gib); n=$((n + 1)); [ "$m" -lt $lowest ] && lowest=$m
      if [ "$m" -lt "$FLOOR_GIB" ]; then low=$((low + 1)); else low=0; fi
      [ $((n % 30)) -eq 1 ] && say "$arm memory: free $m GiB, lowest $lowest"
      if [ $low -ge 3 ] || [ "$(disk_gib)" -lt "$DISK_FLOOR_GIB" ]; then
        say "GUARD $arm: free $m GiB, disk $(disk_gib) GiB; stopping its own processes"
        for p in $(tree $pid) $pid; do kill -TERM "$p" 2>/dev/null; done
        break
      fi
      sleep "${POLL:-20}"
    done
    wait $pid; rc=$?
    say "END $arm rc=$rc, lowest free $lowest GiB"
    [ $rc = 0 ] || [ $low -ge 3 ] || die "$arm rc=$rc (see $OUT/$arm.log)"
  done
}
train c02p
spent=$(( ($(date +%s) - $(cat "$OUT/started")) / 60 ))
limit=${F_LIMIT:-$(python3 -c "import json;print(json.load(open('$RULE'))['f_latest_start_minutes'])")}
NET=(); for e in 6 7 8; do NET+=(--net "c02p-e$e=$RUNS/vt-c02p/c02p-e$e.pt"); done
if [ -e "$OUT/f-dropped" ] || { [ ! -e "$RUNS/vt-c02f/resume.pt" ] && [ ! -e "$RUNS/vt-c02f/DONE.json" ] && [ $spent -gt "$limit" ]; }; then
  touch "$OUT/f-dropped"; say "arm F dropped: $spent minutes used, the limit to start it is $limit"
else
  train c02f; NET+=(--net "c02f=$RUNS/vt-c02f/c02f.pt")
fi
CHECK="$PY scripts/value_pass_check.py"
[ -e "$OUT/score.json" ] || nice -n 10 $CHECK score --rule $RULE --config experiments/valtargets/c02f.json --runs "$RUNS" --reference "$RUNS/vt-c02v/c02v.pt" \
  "${NET[@]}" --also t13_v3 t14b_v3 --device "$DEVICE" ${SMOKE:+--max-shards 1} --out "$OUT/score.json" >> "$OUT/check.log" 2>&1 || die "score (see $OUT/check.log)"
FINAL=$($CHECK finalists --rule $RULE --score "$OUT/score.json") || die finalists
say "after validation: ${FINAL:-none}"
MOVES=()
for net in $FINAL; do
  pt=$RUNS/vt-c02p/$net.pt; [ "$net" = c02f ] && pt=$RUNS/vt-c02f/c02f.pt
  [ -e "$NETS/value-$net.npz" ] || $PY scripts/tiles_v3.py export --pt "$pt" --npz "$NETS/value-$net.npz" --meta "$NETS/value-$net.meta.json" \
    --source-run "second pass (ultra)" >> "$OUT/check.log" 2>&1 || die "export $net"
  [ -e "$OUT/moves-$net.json" ] || nice -n 10 $PY scripts/value_decision_gate.py --a "$NETS/value-c02v" --b "$NETS/value-$net" \
    --root "$RUNS/value-data-r20-500k-mini" --root "$RUNS/value-data-r20-500k-ultra" --max-shards 4 --workers "$F1_WORKERS" \
    --out "$OUT/moves-$net.json" >> "$OUT/check.log" 2>&1 || die "moves $net"
  MOVES+=(--moves "$net=$OUT/moves-$net.json")
done
[ -e "$OUT/choice.json" ] || $CHECK choose --rule $RULE --score "$OUT/score.json" ${MOVES[@]+"${MOVES[@]}"} --out "$OUT/choice.json" >> "$OUT/check.log" 2>&1 || die choose
say "CHOICE $(python3 -c "import json;d=json.load(open('$OUT/choice.json'));print(d['chosen'] or 'no screen', json.dumps(d['why']))")"
say "ALL DONE"
