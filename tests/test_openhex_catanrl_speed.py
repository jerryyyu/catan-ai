"""CatanRL worker speedups keep every decision: pinned full action traces of seeded games.

The hashes were recorded on main (cd22f99) before ``share_exact_topology`` existed, with
``scripts/openhex_catanrl_speed_parity.py`` (ours:heuristic vs three openhex-v2-tight-batch seats,
rotation = seed % 4). Each hash covers every seat's submitted actions (``table.log``).
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from tools.openhex import catanrl  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

PINNED = {
    9100000: 'b0ed4c50fae4c1f892218a0431cc2264581cb011448ee9ab5832cbc36771f3e8',
    9100001: '7927236e45aab5af75ef6b4b9d8fcb6b43b65e8ddb1d8de6ca86d2d060628633',
}


def test_shared_topology_is_limited_to_the_traced_variant():
    from tools.openhex import catanrl_worker

    assert catanrl_worker.SHARED_TOPOLOGY_VARIANTS == ('openhex-v2-tight-batch',)
    assert set(catanrl_worker.SHARED_TOPOLOGY_VARIANTS) <= set(catanrl.V2_VARIANTS)
    assert not set(catanrl_worker.SHARED_TOPOLOGY_VARIANTS) & set(catanrl.GRAPH_CRITIC_VARIANTS)


@pytest.mark.skipif(not ((REFERENCE / 'openhex/engine.py').exists() and catanrl.V2_ROOT.exists()
                         and catanrl.LOCAL_CRITIC.is_file()),
                    reason='requires the pinned OpenHex engine and the hash-pinned CatanRL v2 artifacts')
@pytest.mark.parametrize('seed', sorted(PINNED))
def test_catanrl_table_traces_match_main(seed):
    from tools.openhex.arena import play_game

    crl = f'{catanrl.SEAT_SPEC}:openhex-v2-tight-batch'
    row, _ = play_game(seed, seed % 4, ['ours:heuristic', crl, crl, crl])
    assert row['healthy'] and not row['truncated']
    assert row['action_trace_sha256'] == PINNED[seed]


# Run in CatanRL's own environment: a critic batch built like a trade front (the mover's state and
# its post-trade states on one board) under the upstream topology and the shared one.
PROBE = r"""
import json, sys
from pathlib import Path
import numpy as np, torch
stock, v2, tools, critic, digest = sys.argv[1:6]
sys.path[:0] = [v2 + '/native', v2 + '/upstream', tools]
import catanrl_worker as w
from cppanatron import Game, MapType, PlayerSetup
from catanrl.agents.trade import mover_menu, post_row_clone
from catanrl.bridge import openhex
from catanrl.models import graph
torch.set_num_threads(1)
native, _ = openhex.native_for('POLICY:ckpt=ppo-4p/main@e3650#813b2c61338f', device='cpu')
judge = w.load_local_critic(critic, digest)(native, tight_batch=True)
game = Game(4, map_type=MapType.TOURNAMENT, seed=3)
game.apply_setup([PlayerSetup(settlements=[1], roads=[(1, 6)], resources=(3, 2, 1, 2, 0)),
                  PlayerSetup(settlements=[10], resources=(1, 1, 2, 1, 1)),
                  PlayerSetup(settlements=[20], resources=(0, 2, 2, 0, 3)),
                  PlayerSetup(settlements=[30], resources=(2, 0, 1, 3, 1))], current_player=0, has_rolled=True)
menu = mover_menu(tuple(game.player(0).resources), 6, judge.shapes)
rows = judge._rows([(game, 0)] + [(post_row_clone(game, 0, q, t), 0) for t in menu for q in (1, 2, 3)])
model = native.model.backbone
full = graph.topology
upstream = judge._values(rows)
shared = w.share_exact_topology(graph)
fast = judge._values(rows)
reader = model.reader(torch.from_numpy(rows))
a, b = full(reader, model.valid), shared(reader, model.valid)
fields = ('node_valid', 'tile_valid', 'edge_valid') + w.BOARD_FIELDS
print(json.dumps({'rows': len(rows), 'values_identical': upstream.tobytes() == fast.tobytes(),
                  'topology_identical': all(torch.equal(getattr(a, k), getattr(b, k)) for k in fields),
                  'strides_identical': all(getattr(a, k).stride() == getattr(b, k).stride() for k in fields)}))
"""


@pytest.mark.skipif(not (catanrl.V2_ROOT.exists() and catanrl.LOCAL_CRITIC.is_file()),
                    reason='requires the hash-pinned CatanRL v2 artifacts')
def test_shared_topology_is_bitwise_the_upstream_topology():
    stock = catanrl.ROOT / 'runs/external/catanrl'
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTHON')}
    env.update(CATANRL_RUNS_DIR=str(stock / 'runs'), OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    out = subprocess.run([str(catanrl.COMPAT_ROOT / '.venv/bin/python'), '-P', '-s', '-c', PROBE, str(stock),
                          str(catanrl.V2_ROOT), str(catanrl.WORKER.parent), str(catanrl.LOCAL_CRITIC),
                          catanrl.LOCAL_CRITIC_SHA256], cwd=stock, env=env, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result['rows'] > 2
    assert result['values_identical'] and result['topology_identical'] and result['strides_identical']
