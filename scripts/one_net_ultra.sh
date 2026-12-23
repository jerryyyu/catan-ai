#!/bin/zsh
# The c03 nets on Ultra (experiments/valtargets/c03.json). No stage plays a game.
#   one_net_ultra.sh HEAD rows [WORKERS]      positions inside turns from finished shards of the running batch; waits for the rest.
#                                             Lowest priority, 2 workers beside the batch. Stop: touch OUT/STOP
#   one_net_ultra.sh HEAD openings [WORKERS]  after the batch is sealed: opening positions, their seal and pin, and the ends of turns
#                                             inside playouts for the checks. May run beside training. Stop: touch OUT/STOP
#   one_net_ultra.sh HEAD spots [WORKERS]     after check 1 of experiments/opening-playouts-62k.json: opening spots played out, their seal and pin
#   one_net_ultra.sh HEAD seal                after the batch is sealed: bind the rows inside turns to it, print the two pins to commit
#   one_net_ultra.sh HEAD train               after those two pins are committed: c03n, c03v, c03m, then c03o if the pins of openings
#                                             and spots are committed as well. A finished net is skipped, so a later commit can add c03o
#   one_net_ultra.sh HEAD check               the offline limits of every net that is there
# Every step that ends in a result goes through run_step.py. After a later commit, MADE_AT=<the commit that made it> accepts a
# finished step; name it in the ask.
set -euo pipefail
head=$1 stage=$2
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$head" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean $head"; exit 1 }
runs=$HOME/catan-rank/runs batch=$HOME/catan-rank/runs/value-data-r22-500k turns=$HOME/catan-rank/runs/turn-rows-r22-100k
open=$HOME/catan-rank/runs/opening-rows-r22-370k playouts=$HOME/catan-rank/runs/playout-ends-r22.npz
older=$HOME/catan-rank/runs/value-data-r20-500k-ultra spots=$HOME/catan-rank/runs/opening-playouts-62k
rows=experiments/turn-rows-r22-100k.json openings=experiments/opening-rows-r22-370k.json played=experiments/opening-playouts-62k.json plan=experiments/valtargets/c03.json
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH PYTHONPATH=src:.:scripts PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=(uv run -q --group native --with numpy --with torch==2.15.0 python)
nets=$runs/vt-nets
for f in value-c02v value-c02m fastroll-1m; do cp $nets/$f.(npz|meta.json|bin)(N) checkpoints/; done
step() { $py scripts/run_step.py ${MADE_AT:+--made-at $MADE_AT} "$@"; }
native() { nice -n 19 $py scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 "$@"; }
pinned() { python3 -c "import json,sys;r=json.load(open('$plan'))['roots'];sys.exit(any(r[k]['pin']['done_sha256']=='pending' for k in sys.argv[1:]))" "$@"; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
echo "$(date) $stage at $head on $(hostname -s), one math thread per process"
case $stage in
rows)
  native $py scripts/turn_rows.py extract --config $rows --root $batch --out $turns --workers ${3:-2} --follow ;;
openings)
  native $py scripts/opening_rows.py extract --config $openings --root $batch --out $open --workers ${3:-12}
  [[ ! -e $open/STOP ]] || exit 1
  step --in $batch/DONE.json --out $open/DONE.json -- $py scripts/opening_rows.py seal --config $openings --root $batch --out $open
  echo "r22_open $(sha $open/DONE.json)"
  $py scripts/lookahead.py build
  step --in $batch/DONE.json --in checkpoints/fastroll-1m.bin --out $playouts -- nice -n 19 $py scripts/cython_run.py -- \
    env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 $py scripts/playout_ends.py --root $batch --games 10000 --out $playouts --workers ${3:-12} ;;
spots)
  $py scripts/opening_playouts.py build
  native $py scripts/opening_playouts.py extract --config $played --root $older --out $spots --workers ${3:-12}
  [[ ! -e $spots/STOP ]] || exit 1
  step --in $older/DONE.json --out $spots/DONE.json -- $py scripts/opening_playouts.py seal --config $played --root $older --out $spots
  echo "r20_spots $(sha $spots/DONE.json)" ;;
seal)
  step --in $batch/DONE.json --out $turns/DONE.json -- $py scripts/turn_rows.py seal --config $rows --root $batch --out $turns
  echo "r22_500k $(sha $batch/DONE.json)"; echo "r22_turns $(sha $turns/DONE.json)" ;;
train)
  busy=$(pgrep -fl 'openhex_arena\.py|onpolicy_rows\.py|value_arms\.py|td_actions\.py|turn_rows\.py' || true)   # making openings may go on
  [[ -z "$busy" ]] || { echo "something else is live: $busy"; exit 1 }
  pinned r22_500k r22_turns || { echo "the two pins are not filled in"; exit 1 }
  arms=(c03n c03v c03m); if pinned r22_open r20_spots; then arms+=(c03o); fi
  window=$(python3 -c "import json;print(json.load(open('$plan'))['streaming']['buffer_rows'])")
  for arm in $arms; do
    out=$runs/vt-$arm data=(--in $plan --in $batch/DONE.json --in $turns/DONE.json)
    if [[ $arm == c03o ]]; then data+=(--in $open/DONE.json $spots/DONE.json); fi
    echo "$(date) train $arm"
    step $data --out $out/$arm.pt --out $out/DONE.json -- nice $py scripts/value_arms.py --config $plan --arm $arm --runs $runs --out $out \
      --stream --require-all-rows --buffer-rows $window --read-workers 4 --view-workers 6 --device mps > $out.log 2>&1
    step --in $out/$arm.pt --out $nets/value-$arm.npz --out $nets/value-$arm.meta.json -- $py scripts/tiles_v3.py export --pt $out/$arm.pt \
      --npz $nets/value-$arm.npz --meta $nets/value-$arm.meta.json --source-run "vt-$arm (ultra)"
  done
  echo "$(date) ALL DONE: $arms" ;;
check)
  for pair in "c03n c03n one" "c03v c03m pair" "c03o c03o open"; do
    set -- ${=pair}
    [[ -e $nets/value-$1.npz && -e $nets/value-$2.npz ]] || { echo "$3: not trained yet"; continue }
    data=(--in $batch/DONE.json --in $turns/DONE.json --in $playouts --in $nets/value-$1.npz) extra=()
    if [[ $3 == open ]]; then data+=(--in $open/DONE.json) extra=(--openings $open --placements $runs/placement-data-v1); fi
    echo "$(date) check $3"
    step $data --out $nets/check-c03-$3.json -- $py scripts/one_net_check.py --plan $nets/value-$1 --turn $nets/value-$2 \
      --batch $batch --turns $turns --playouts $playouts $extra --out $nets/check-c03-$3.json
  done ;;
*) echo "rows, openings, spots, seal, train or check"; exit 2 ;;
esac
