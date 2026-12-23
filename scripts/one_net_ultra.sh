#!/bin/zsh
# The three c03 nets on Ultra (experiments/valtargets/c03.json). No stage plays a game.
#   one_net_ultra.sh HEAD rows [WORKERS]   positions inside turns from finished shards of the running batch; waits for the rest.
#                                          Lowest priority, 2 workers beside the batch. Stop: touch OUT/STOP
#   one_net_ultra.sh HEAD seal             after the batch is sealed: bind the rows to it, print the two pins to commit
#   one_net_ultra.sh HEAD train            after the pins are committed: c03n, c03v, c03m in turn, then export and both checks
set -eu
head=$1 stage=$2
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$head" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean $head"; exit 1 }
runs=$HOME/catan-rank/runs batch=$HOME/catan-rank/runs/value-data-r22-500k turns=$HOME/catan-rank/runs/turn-rows-r22-100k
rows=experiments/turn-rows-r22-100k.json plan=experiments/valtargets/c03.json
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH PYTHONPATH=src:.:scripts PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=(uv run -q --group native --with numpy --with torch==2.15.0 python)
for f in value-c02v value-c02m; do for k in npz meta.json; do [[ -e checkpoints/$f.$k ]] || cp $runs/vt-nets/$f.$k checkpoints/; done; done
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
case $stage in
rows)
  nice -n 19 $py scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 $py scripts/turn_rows.py extract --config $rows --root $batch --out $turns --workers ${3:-2} --follow ;;
seal)
  $py scripts/turn_rows.py seal --config $rows --root $batch --out $turns
  echo "r22_500k $(sha $batch/DONE.json)"; echo "r22_turns $(sha $turns/DONE.json)" ;;
train)
  busy=$(pgrep -fl 'openhex_arena\.py|onpolicy_rows\.py|value_arms\.py|td_actions\.py|turn_rows\.py' || true)
  [[ -z "$busy" ]] || { echo "something else is live: $busy"; exit 1 }
  grep -q '"pending"' $plan && { echo "the two pins are not filled in"; exit 1 }
  window=$(python3 -c "import json;print(json.load(open('$plan'))['streaming']['buffer_rows'])")
  for arm in c03n c03v c03m; do
    out=$runs/vt-$arm
    if [[ ! -e $out/DONE.json ]]; then
      echo "$(date) train $arm"
      nice $py scripts/value_arms.py --config $plan --arm $arm --runs $runs --out $out --stream --require-all-rows \
        --buffer-rows $window --read-workers 4 --view-workers 6 --device mps > $out.log 2>&1
    fi
    [[ -e $runs/vt-nets/value-$arm.npz ]] || $py scripts/tiles_v3.py export --pt $out/$arm.pt \
      --npz $runs/vt-nets/value-$arm.npz --meta $runs/vt-nets/value-$arm.meta.json --source-run "vt-$arm (ultra)"
  done
  for pair in "c03n c03n one" "c03v c03m pair"; do
    set -- ${=pair}
    echo "$(date) check $3"
    $py scripts/one_net_check.py --plan $runs/vt-nets/value-$1 --turn $runs/vt-nets/value-$2 --batch $batch --turns $turns \
      --out $runs/vt-nets/check-c03-$3.json
  done
  echo "$(date) ALL DONE" ;;
*) echo "rows, seal or train"; exit 2 ;;
esac
