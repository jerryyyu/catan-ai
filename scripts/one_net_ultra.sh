#!/bin/zsh
# The c03 nets on Ultra (experiments/valtargets/c03.json). Only the stage duel plays games.
#   one_net_ultra.sh HEAD rows [WORKERS]      positions inside turns from finished shards of the running batch; waits for the rest.
#                                             Lowest priority, 2 workers beside the batch. Stop: touch OUT/STOP
#   one_net_ultra.sh HEAD openings [WORKERS]  ON HOLD with c03o: opening positions, their seal and pin
#   one_net_ultra.sh HEAD ends [WORKERS]      after the batch is sealed: ends of turns inside playouts, for the checks
#   one_net_ultra.sh HEAD spots [WORKERS]     STOPPED by check 1 of experiments/opening-playouts-62k.json: opening spots played out
#   one_net_ultra.sh HEAD seal                after the batch is sealed: bind the rows inside turns to it, print the two pins to commit
#   one_net_ultra.sh HEAD train [open]        after those two pins are committed: c03n, c03v, c03m. With "open" (on hold): c03o alone, from its own plan
#                                             (c03o.json), once that plan's four pins are committed
#   one_net_ultra.sh HEAD check [open]        the offline limits of the one net and the refreshed pair; with "open": of c03o
#   one_net_ultra.sh HEAD duel [WORKERS [short]]  look-ahead in the setup against Release 24 (experiments/setup-lookahead-duel.json): self-play
#                                             games. May run beside training: its playouts are counted, not timed, so a shared machine
#                                             changes the hours and not the result. Not beside other games or row making
#   one_net_ultra.sh HEAD clock               before both, on the quiet machine: seconds per setup decision, and the hours of the duel at 28 workers
# Every step that ends in a result goes through run_step.py. After a later commit, MADE_AT=<the commit that made it> accepts a
# finished step; name it in the ask.
set -euo pipefail
head=$1 stage=$2 which=${3:-}
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$head" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean $head"; exit 1 }
runs=$HOME/catan-rank/runs batch=$HOME/catan-rank/runs/value-data-r22-500k turns=$HOME/catan-rank/runs/turn-rows-r22-100k
open=$HOME/catan-rank/runs/opening-rows-r22-370k playouts=$HOME/catan-rank/runs/playout-ends-r22.npz
older=$HOME/catan-rank/runs/value-data-r20-500k-ultra spots=$HOME/catan-rank/runs/opening-playouts-62k
rows=experiments/turn-rows-r22-100k.json openings=experiments/opening-rows-r22-370k.json played=experiments/opening-playouts-62k.json plan=experiments/valtargets/c03.json
plan_open=experiments/valtargets/c03o.json
export PATH=$HOME/.local/bin:/opt/homebrew/bin:$PATH PYTHONPATH=src:.:scripts PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=(uv run -q --group native --with numpy --with torch==2.15.0 python)
nets=$runs/vt-nets
for f in value-c02v value-c02m fastroll-1m; do cp $nets/$f.(npz|meta.json|bin)(N) checkpoints/; done
step() { $py scripts/run_step.py ${MADE_AT:+--made-at $MADE_AT} "$@"; }
native() { nice -n 19 $py scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 "$@"; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
echo "$(date) $stage at $head on $(hostname -s), one math thread per process"
if [[ $stage == (openings|spots) || $which == open ]] && grep -q '"status": "on hold' $plan_open; then
  echo "$stage: c03o is on hold ($plan_open)"; exit 1
fi
case $stage in
rows)
  native $py scripts/turn_rows.py extract --config $rows --root $batch --out $turns --workers ${3:-2} --follow ;;
openings)
  native $py scripts/opening_rows.py extract --config $openings --root $batch --out $open --workers ${3:-12}
  [[ ! -e $open/STOP ]] || exit 1
  step --in $batch/DONE.json --out $open/DONE.json -- $py scripts/opening_rows.py seal --config $openings --root $batch --out $open
  echo "r22_open $(sha $open/DONE.json)" ;;
ends)
  $py scripts/lookahead.py build
  step --in $batch/DONE.json --in checkpoints/fastroll-1m.bin --out $playouts -- nice -n 19 $py scripts/cython_run.py -- \
    env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 $py scripts/playout_ends.py --root $batch --games 10000 --out $playouts --workers ${3:-12} ;;
spots)
  $py scripts/opening_playouts.py build
  native $py scripts/opening_playouts.py extract --config $played --root $older --out $spots --workers ${3:-12}
  [[ ! -e $spots/STOP ]] || exit 1
  step --in $older/DONE.json --out $spots/DONE.json -- $py scripts/opening_playouts.py seal --config $played --root $older --out $spots
  echo "r20_spots $(sha $spots/DONE.json)" ;;
clock)
  busy=$(pgrep -fl 'openhex_arena\.py|onpolicy_rows\.py|value_arms\.py|td_actions\.py|turn_rows\.py|opening_rows\.py|opening_playouts\.py|opening_duel\.py' || true)
  [[ -z "$busy" ]] || { echo "not a quiet machine: $busy"; exit 1 }
  $py scripts/lookahead.py build
  $py scripts/opening_playouts.py build
  mkdir -p $runs/setup-lookahead-duel
  clock=$runs/setup-lookahead-duel/clock.$head[1,8] duel=experiments/setup-lookahead-duel.json
  for run in "1 2" "28 14"; do   # workers, spare seeds
    set -- ${=run}
    $py scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 $py scripts/opening_duel.py --config $duel --version combined --tiny $2 \
      --workers $1 --out $clock.$1.jsonl
    python3 -c "
import json, sys
rows, rule, workers = [json.loads(line) for line in open(sys.argv[1])], json.load(open(sys.argv[2])), int(sys.argv[3])
s, game = sorted(x for r in rows for x in r['setup_s']), sum(r['seconds'] for r in rows) / len(rows)
print(f'{workers} workers, {len(s)} setup decisions: median {s[len(s) // 2]:.2f} s, 95% under {s[int(.95 * len(s))]:.2f} s, slowest {s[-1]:.2f} s')
if workers > 1:
    print(f'{game:.1f} s a game: all declared games in {4 * sum(rule[\"versions\"].values()) * game / workers / 3600:.1f} hours. Over 6: duel WORKERS short')
" $clock.$1.jsonl $duel $1
  done ;;
duel)
  busy=$(pgrep -fl 'openhex_arena\.py|onpolicy_rows\.py|turn_rows\.py|opening_rows\.py|opening_playouts\.py' || true)   # training may run
  [[ -z "$busy" ]] || { echo "something else is live: $busy"; exit 1 }
  mkdir -p $runs/setup-lookahead-duel
  log=$runs/setup-lookahead-duel/log.txt rc=0
  echo "DUEL START $(date) $head" >> $log
  zsh scripts/one_net_ultra.sh $head duelling ${3:-28} ${4:-} || rc=$?
  # The next run on this machine waits for one of these two lines. To stop the games, kill opening_duel.py, not this script.
  if [[ $rc == 0 ]]; then echo "DUEL DONE $(date) rc 0" >> $log; else echo "DUEL STOPPED $(date) rc $rc" >> $log; fi
  exit $rc ;;
duelling)   # the work of "duel", in a process of its own so that every failure gets its line in the log
  duel=experiments/setup-lookahead-duel.json played=() short=()
  if [[ ${4:-} == short ]]; then short=(--short); fi
  $py scripts/lookahead.py build
  $py scripts/opening_playouts.py build
  for version in alone combined; do
    played+=($runs/setup-lookahead-duel/$version.jsonl)
    echo "$(date) duel $version"
    step --in $duel checkpoints/fastroll-1m.bin checkpoints/value-c02v.npz checkpoints/value-c02m.npz --out $played[-1] -- \
      nice $py scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 $py scripts/opening_duel.py --config $duel --version $version $short \
      --out $played[-1] --workers ${3:-28}
  done
  step --in $duel $played --out $runs/setup-lookahead-duel/verdict.json -- $py scripts/opening_duel.py --config $duel --read $played $short \
    --out $runs/setup-lookahead-duel/verdict.json ;;
seal)
  step --in $batch/DONE.json --out $turns/DONE.json -- $py scripts/turn_rows.py seal --config $rows --root $batch --out $turns
  echo "r22_500k $(sha $batch/DONE.json)"; echo "r22_turns $(sha $turns/DONE.json)" ;;
train)
  busy=$(pgrep -fl 'onpolicy_rows\.py|value_arms\.py|td_actions\.py|turn_rows\.py' || true)   # making openings and games may go on
  [[ -z "$busy" ]] || { echo "something else is live: $busy"; exit 1 }
  if [[ $which == open ]]; then
    plan=$plan_open arms=(c03o) data=($batch $turns $open $spots)
  else
    arms=(c03n c03v c03m) data=($batch $turns)
  fi
  grep -q '"pending"' $plan && { echo "the pins of $plan are not filled in"; exit 1 }
  window=$(python3 -c "import json;print(json.load(open('$plan'))['streaming']['buffer_rows'])")
  for arm in $arms; do
    out=$runs/vt-$arm
    echo "$(date) train $arm"
    step --in $plan ${^data}/DONE.json --out $out/$arm.pt $out/DONE.json -- nice $py scripts/value_arms.py --config $plan --arm $arm --runs $runs \
      --out $out --stream --require-all-rows --buffer-rows $window --read-workers 4 --view-workers 6 --device mps >> $out.log 2>&1
    step --in $out/$arm.pt --out $nets/value-$arm.npz $nets/value-$arm.meta.json -- $py scripts/tiles_v3.py export --pt $out/$arm.pt \
      --npz $nets/value-$arm.npz --meta $nets/value-$arm.meta.json --source-run "vt-$arm (ultra)"
  done
  echo "$(date) ALL DONE: $arms" ;;
check)
  if [[ $which == open ]]; then pairs=("c03o c03o open"); else pairs=("c03n c03n one" "c03v c03m pair"); fi
  for pair in $pairs; do
    set -- ${=pair}
    data=($batch/DONE.json $turns/DONE.json $playouts) extra=()
    if [[ $3 == open ]]; then data+=($open/DONE.json) extra=(--openings $open --placements $runs/placement-data-v1); fi
    for net in ${(u)@[1,2]}; do data+=($nets/value-$net.npz $nets/value-$net.meta.json); done
    echo "$(date) check $3"
    step --in $data --out $nets/check-c03-$3.json -- $py scripts/one_net_check.py --plan $nets/value-$1 --turn $nets/value-$2 \
      --batch $batch --turns $turns --playouts $playouts $extra --out $nets/check-c03-$3.json
  done ;;
*) echo "rows, openings, ends, spots, clock, duel, seal, train or check"; exit 2 ;;
esac
