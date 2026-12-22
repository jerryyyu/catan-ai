#!/bin/bash
# The corner-token test on Ultra (PR #656), one GPU process at a time: value_corner_ultra.sh HEAD
# S and M are retrained here beside C and B, so every net in the comparison comes from this machine and these batches.
# Every step resumes: a finished run is reused only if its recipe, nets, scores and row order still match, and a run
# stopped for memory continues from its last saved group. S and M use the Mini search's rate; C and B get the same
# search here (lr1, judged on validation rows, so its nets are never scored on the test rows).
set -uo pipefail
HEAD=$1
cd "$(dirname "$0")/.."
W=$HOME/catan-rank/runs/value-corner-v1; STD=$HOME/catan-rank/runs/vt-nets/value-c02v.npz
NEED_GIB=22; DISK_GIB=60
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="nice -n 10 uv run -q --group native --with numpy --with torch==2.15.0 python scripts/value_corner.py"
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
# the Mini's row order, with every shard's sealed digest (checked as each shard loads)
O=experiments/valtargets/value-corner-order.json
if [ -e "$W/order.json" ]; then cmp -s "$O" "$W/order.json" || die "another row order in $W"; else cp "$O" "$W/order.json"; fi
A="--dir $W --standardization $STD"
run() {   # name rows marks nets...
  local name=$1 rows=$2 marks=$3 seed=0 rc; shift 3
  local R="--name $name --rows $rows --seed $seed --group 4 --marks $marks --nets $*"
  while :; do
    $PY check $A $R; rc=$?
    case $rc in
      0) break ;;
      3) admit; say "START $name rows=$rows seed=$seed nets=$*"
         $PY train $A $R; rc=$?
         [ $rc = 75 ] && { say "$name stopped for memory; it will resume"; sleep 300; continue; }
         [ $rc = 0 ] || die "$name rc=$rc" ;;
      4) [ $name = lr1 ] && break
         $PY score $A --name "$name" || die "score $name" ;;
      *) die "check $name rc=$rc" ;;
    esac
  done
  say "DONE $name"
}
run lr1 1000000 61 C:0.0007 C:0.0014 C:0.0028 B:0.0007 B:0.0014 B:0.0028
B=$($PY choose --dir "$W" --name lr1) || die choose
say "corner rates: $B"
run u16 16000000 488 S:0.0028 M:0.0028 $B
$PY contested $A || die contested
$PY compare $A --name u16 --against u16 || die compare
say "ALL DONE"
