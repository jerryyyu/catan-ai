#!/bin/bash
# The value-size test on Ultra (PR #654), one GPU process at a time: value_size_ultra.sh HEAD
# Every step resumes: a finished run is reused only if its recipe, nets, scores and row order still match, and a run
# stopped for memory continues from its last saved group. Learning rates come from the committed Mini search.
set -uo pipefail
HEAD=$1
cd "$(dirname "$0")/.."
W=$HOME/catan-rank/runs/value-size-v1; STD=$HOME/catan-rank/runs/vt-nets/value-c02v.npz
NEED_GIB=22; DISK_GIB=60
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="nice -n 10 uv run -q --group native --with numpy --with torch==2.15.0 python scripts/value_size.py"
say() { echo "$(TZ=America/New_York date '+%F %T ET') $*"; }
die() { say "STOPPED $*"; exit 1; }
[ "$(git rev-parse HEAD)" = "$HEAD" ] || die "head is not $HEAD"
[ -z "$(git status --porcelain --untracked-files=no)" ] || die "tracked files changed"
[ "$(shasum -a 256 "$STD" | cut -c1-16)" = 22a49b7c466c6a29 ] || die "c02v export differs"
free_gib() { vm_stat | awk '/page size/{p=$8} /Pages (free|inactive|speculative)/{gsub("\\.","",$NF); n+=$NF} END{printf "%d", n*p/1073741824}'; }
admit() {
  while :; do
    [ "$(df -g "$HOME" | awk 'NR==2{print $4}')" -ge $DISK_GIB ] || die "under $DISK_GIB GiB of disk"
    [ "$(free_gib)" -ge $NEED_GIB ] && return
    say "waiting for $NEED_GIB GiB free, have $(free_gib)"; sleep 60
  done
}
mkdir -p "$W"
$PY order --dir "$W" --receipt "$HOME/catan-rank/runs/vt-c02v/c02v-train.json" || die order
A="--dir $W --standardization $STD"
run() {   # name rows seed nets...
  local name=$1 rows=$2 seed=$3 rc; shift 3
  local R="--name $name --rows $rows --seed $seed --marks 366 --nets $*"
  while :; do
    $PY check $A $R; rc=$?
    case $rc in
      0) break ;;
      3) admit; say "START $name rows=$rows seed=$seed nets=$*"
         $PY train $A $R; rc=$?
         [ $rc = 75 ] && { say "$name stopped for memory; it will resume"; sleep 300; continue; }
         [ $rc = 0 ] || die "$name rc=$rc" ;;
      4) $PY score $A --name "$name" || die "score $name" ;;
      *) die "check $name rc=$rc" ;;
    esac
  done
  $PY report --dir "$W" --name "$name" --reference "$W/runs/c02v/scores.npz" || die "report $name"
  say "DONE $name"
}
RATES=$($PY rates) || die rates
say "rates: $RATES"
$PY score $A --name c02v --export "$STD" || die "score c02v"
run r8 8000000 0 $RATES
B=$($PY choose --dir "$W" --name r8) || die choose
say "rates carried forward: $B"
run r24 24000000 0 $B
$PY go --dir "$W" --name r24; rc=$?
[ $rc = 3 ] && { say "ALL DONE (stop rule: no gain at 24M rows)"; exit 0; }
[ $rc = 0 ] || die "go rc=$rc"
run r90 90000000 0 $B
run r24b 24000000 1 $B
say "ALL DONE"
