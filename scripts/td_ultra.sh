#!/bin/zsh
# Train and check the every-action value net on Ultra (scripts/td_actions.py), then export it. Starts no game.
#   scripts/td_ultra.sh HEAD        from a clean clone at exactly HEAD; parts and the producer root are only read
set -eu
head=$1
cd "$(dirname "$0")/.."
[[ "$(git rev-parse HEAD)" == "$head" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean $head"; exit 1 }
busy=$(pgrep -fl 'openhex_arena|onpolicy_rows|value_arms' || true)
[[ -z "$busy" ]] || { echo "an arena, a batch or a training run is live: $busy"; exit 1 }
free=$(( $(sysctl -n hw.memsize) * $(memory_pressure | awk '/free percentage/ {gsub("%","");print $NF}') / 100 / 1073741824 ))
(( free >= 24 )) || { echo "only $free GiB of memory free"; exit 1 }
data=${JPV2:-$HOME/catan-rank/runs/jpv2-policy}
root=${ROOT20:-$HOME/catan-rank/runs/value-data-r20-500k-ultra}
run=${RUN:-$HOME/catan-rank/runs/td-actions/c02a}
for f in npz meta.json; do [[ -e checkpoints/value-c02v.$f ]] || cp ~/catan-rank/runs/vt-nets/value-c02v.$f checkpoints/; done
export PYTHONPATH=src:.:scripts PYTHONHASHSEED=0 OMP_NUM_THREADS=1
py=(uv run -q --group native --with numpy --with torch==2.15.0 python)
ends=(); for i in {0000..0021}; do ends+=(test-$i); done
# every step refuses a c02v whose files are not the pinned ones, and the verdict and the export name its hash
nice $py scripts/td_actions.py train --parts $data/a --root $root --served checkpoints/value-c02v --rows all --target td --run $run --device mps
nice $py scripts/td_actions.py check --parts $data/val --root $root --served checkpoints/value-c02v --run $run --device mps --end-shards $ends
nice $py scripts/td_actions.py export --served checkpoints/value-c02v --run $run --name c02a
