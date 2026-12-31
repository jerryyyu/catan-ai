"""Plan-ranking (policy) head trainer: the learning loop's entry point (docs/LEARNING_LOOP.md, #532).

``--search-records ROOT --trunk-run RUN`` trains a head on the frozen trunk of a ``value_arms --stream`` run, shard by
shard over the producer's search recordings (PR #534); ``--gate --run DIR`` evaluates it. Both are
``scripts/search_head.py`` (its docstring holds the targets, memory bound and gate). The S0-bulk trainer of
``claude/t15c-frozen-head`` (#485) is a separate, unmerged lane; if it lands, its paths join this file.

    train_tiles_policy.py --config HEAD.json --arm ARM --runs RUNS --search-records ROOT --trunk-run RUN --out DIR
    train_tiles_policy.py --config HEAD.json --arm ARM --gate --run DIR --out GATE.json
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.search_head import main

if __name__ == '__main__':
    main()
