#!/bin/zsh
# The c03 nets on Ultra (experiments/valtargets/c03.json). No stage plays a game.
#   one_net_ultra.sh HEAD rows [WORKERS]      positions inside turns from finished shards of the running batch; waits for the rest.
#                                             Lowest priority, 2 workers beside the batch. Stop: touch OUT/STOP
#   one_net_ultra.sh HEAD openings [WORKERS]  after the batch is sealed: opening positions, their seal and pin, and the ends of turns
#                                             inside playouts for the checks. May run beside training. Stop: touch OUT/STOP
#   one_net_ultra.sh HEAD seal                after the batch is sealed: bind the rows inside turns to it, print the two pins to commit
#   one_net_ultra.sh HEAD train               after those two pins are committed: c03n, c03v, c03m, then c03o if the openings' pin is
#                                             committed as well. A finished net is skipped, so a later commit can add c03o
#   one_net_ultra.sh HEAD check               the offline limits of every net that is there
set -eu
head=$1 stage=$2
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$head" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean $head"; exit 1 }
runs=$HOME/catan-rank/runs batch=$HOME/catan-rank/runs/value-data-r22-500k turns=$HOME/catan-rank/runs/turn-rows-r22-100k
open=$HOME/catan-rank/runs/opening-rows-r22-370k playouts=$HOME/catan-rank/runs/playout-ends-r22.npz
rows=experiments/turn-rows-r22-100k.json openings=experiments/opening-rows-r22-370k.json plan=experiments/valtargets/c03.json
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH PYTHONPATH=src:.:scripts PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=(uv run -q --group native --with numpy --with torch==2.15.0 python)
for f in value-c02v value-c02m; do for k in npz meta.json; do [[ -e checkpoints/$f.$k ]] || cp $runs/vt-nets/$f.$k checkpoints/; done; done
native() { nice -n 19 $py scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 "$@"; }
pinned() { python3 -c "import json,sys;r=json.load(open('$plan'))['roots'];sys.exit(any(r[k]['pin']['done_sha256']=='pending' for k in sys.argv[1:]))" "$@"; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
case $stage in
rows)
  native $py scripts/turn_rows.py extract --config $rows --root $batch --out $turns --workers ${3:-2} --follow ;;
openings)
  native $py scripts/opening_rows.py extract --config $openings --root $batch --out $open --workers ${3:-12}
  [[ -e $open/STOP ]] && exit
  $py scripts/opening_rows.py seal --config $openings --root $batch --out $open
  echo "r22_open $(sha $open/DONE.json)"
  [[ -e checkpoints/fastroll-1m.bin ]] || cp $runs/vt-nets/fastroll-1m.bin checkpoints/
  $py scripts/lookahead.py build
  [[ -e $playouts ]] || native CATAN_ARENA_TILES_DTYPE=float32 $py scripts/playout_ends.py --root $batch --games 10000 --out $playouts --workers ${3:-12}
  echo "playout ends $(sha $playouts)" ;;
seal)
  $py scripts/turn_rows.py seal --config $rows --root $batch --out $turns
  echo "r22_500k $(sha $batch/DONE.json)"; echo "r22_turns $(sha $turns/DONE.json)" ;;
train)
  busy=$(pgrep -fl 'openhex_arena\.py|onpolicy_rows\.py|value_arms\.py|td_actions\.py|turn_rows\.py' || true)   # opening_rows may run
  [[ -z "$busy" ]] || { echo "something else is live: $busy"; exit 1 }
  pinned r22_500k r22_turns || { echo "the two pins are not filled in"; exit 1 }
  arms=(c03n c03v c03m); pinned r22_open && arms+=(c03o)
  window=$(python3 -c "import json;print(json.load(open('$plan'))['streaming']['buffer_rows'])")
  for arm in $arms; do
    out=$runs/vt-$arm
    if [[ ! -e $out/DONE.json ]]; then
      echo "$(date) train $arm"
      nice $py scripts/value_arms.py --config $plan --arm $arm --runs $runs --out $out --stream --require-all-rows \
        --buffer-rows $window --read-workers 4 --view-workers 6 --device mps > $out.log 2>&1
    fi
    [[ -e $runs/vt-nets/value-$arm.npz ]] || $py scripts/tiles_v3.py export --pt $out/$arm.pt \
      --npz $runs/vt-nets/value-$arm.npz --meta $runs/vt-nets/value-$arm.meta.json --source-run "vt-$arm (ultra)"
  done
  echo "$(date) ALL DONE: $arms" ;;
check)
  for pair in "c03n c03n one" "c03v c03m pair" "c03o c03o open"; do
    set -- ${=pair}
    [[ -e $runs/vt-nets/value-$1.npz && -e $runs/vt-nets/value-$2.npz ]] || continue
    extra=(); [[ $3 == open ]] && extra=(--openings $open --placements $runs/placement-data-v1)
    echo "$(date) check $3"
    $py scripts/one_net_check.py --plan $runs/vt-nets/value-$1 --turn $runs/vt-nets/value-$2 --batch $batch --turns $turns \
      --playouts $playouts $extra --out $runs/vt-nets/check-c03-$3.json
  done ;;
*) echo "rows, openings, seal, train or check"; exit 2 ;;
esac
