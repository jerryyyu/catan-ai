#!/bin/bash
# Train a from-scratch opponent for a measurement: scratch_opponent_train.sh FOLDER SEED [THREADS]
# FOLDER is a clone of catan-scratch in a folder of its own; everything is built, read and written inside it. This is the
# recipe of that project's 1M network (runs/m/m-1000k.bin) with another seed: six stages, each with the program of its own
# commit, each starting from the last network with a fresh optimiser. --games sets the learning-rate schedule, not the
# length: a stage ends when its network is written (the log line comes after the save). Differs from the original in the
# seed and the thread count, so it cannot be repeated bit for bit. Refuses to reuse anything it finds.
# indep-v1 was trained with this script before "set -e" was added to it; the stages and commands are the same.
set -euo pipefail
cd "$1"
SEED=$2; THREADS=${3:-6}
[ "$SEED" != 1 ] || { echo "seed 1 is the original line"; exit 1; }
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
O=$PWD/opponent-seed$SEED; mkdir "$O"
say() { echo "$(TZ=America/New_York date '+%F %T ET') $*" | tee -a "$O/steps.log"; }
die() { say "STOPPED $*"; exit 1; }
PID=; trap '[ -z "$PID" ] || kill "$PID" 2>/dev/null || true' EXIT
stage() {   # name commit first-game last-game start-network options...
  local n=$1 c=$2 from=$3 to=$4 init=$5 k out; shift 5
  git worktree add -q --detach "$O/src-$n" "$c" >> "$O/build.log" 2>&1 && make -C "$O/src-$n" build/train >> "$O/build.log" 2>&1 || die "build $n"
  mkdir "$O/$n"; out=$O/$n/$n-$((to / 1000))k.bin
  [ -z "$init" ] || set -- --init "$init" --start "$from" "$@"
  say "START $n $(git -C "$O/src-$n" rev-parse --short=12 HEAD) $* ($(shasum -a 256 "$O/src-$n/build/train" | cut -c1-16))"
  nice -n 15 "$O/src-$n/build/train" --games 1000000 --threads "$THREADS" --seed "$SEED" "$@" --out "$O/$n/$n" > "$O/$n/log" 2>&1 &
  PID=$!
  until grep -q "^games $to " "$O/$n/log"; do kill -0 $PID 2>/dev/null || { grep -q "^games $to " "$O/$n/log" && break; die "$n ended early (see $O/$n/log)"; }; sleep 1; done
  if [ "$to" -lt 1000000 ]; then kill -TERM $PID || true; wait $PID 2>/dev/null || true; else   # stopped on purpose once its network is written
    wait $PID || die "$n rc=$?"; fi
  PID=; [ -s "$out" ] || die "$n wrote no $out"
  say "DONE $n $(shasum -a 256 "$out" | cut -c1-64)"; NET=$out
}
V="--vertex 0"; L="$V --lambda 0.9 --luck 1 --keep_roll 0.15"
stage a  11d2a524a7d636d4f3f6077e97e25ed909d1fe2d 0      "${A_END:-100000}" ""
[ -z "${A_END:-}" ] || { say "short check done"; exit 0; }
stage c  fd76335d13ba4884a5ba2bf38f4abed0038355af 100000 150000  "$NET" $V
stage k0 6eee2d7850bd8faf265296a183fcd163500a340e 150000 200000  "$NET" $V --cut 1 --keep_setup 1 --likely 1 --lambda 0.9
stage l1 d97d588de33a149e7e930773db04d991f55d50ca 200000 250000  "$NET" $L
stage s1 51a1b303c336d437788ca5df670beb487da64ae3 250000 333200  "$NET" $L --share 1
mid=$NET
stage m  c966f5bcbf7e033ddbbd8c3425cf9095c2e3b6fe 333200 1000000 "$NET" $L --share 1
cp "$NET" "$O/net.bin"
# sanity: the original line's 1M network took 30.5% +- 1.3 against three of its own 333k
make -C "$O/src-m" build/match >> "$O/build.log" 2>&1 || die "build match"
say "CHECK one final network against three of its own 333k: $(nice -n 15 "$O/src-m/build/match" "$O/net.bin" "$mid" 4000 31 "$THREADS" | tail -1)"
say "ALL DONE $(shasum -a 256 "$O/net.bin" | cut -c1-64)"
