"""Check cached production features against original OpenHex coordinates on TRAIN fixtures."""

from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys

import torch
from scripts.joint_yield_fit import PLAN, Production, base, inventory

# Column order of the five production channels. Deliberately independent of the bridge.
LAND = ("hills", "forest", "pasture", "fields", "mountains")


def cube(point):
    return tuple(point[k] for k in "xyz")


def expected(board, order, events):
    """Count six adjacent cube corners directly, without engine tile or vertex indices."""
    tiles = []
    blocked = None
    for tile in board["tiles"]:
        pos = cube(tile["location"])
        if tile["terrain"] == "desert":
            blocked = pos
        else:
            tiles.append((pos, LAND.index(tile["terrain"]), tile["number"]))
    if blocked is None:
        raise ValueError("missing desert")
    buildings = {}
    rows = []
    for e in events:
        kind = e["type"]
        if kind in ("setupSettlementPlaced", "settlementBuilt", "cityBuilt"):
            buildings[cube(e["vertex"])] = (order.index(e["player"]), 2 if kind == "cityBuilt" else 1)
        elif kind in ("robberMoved", "knightPlayed"):
            blocked = cube(e["location"])
        elif kind == "turnEnded":
            actor = order.index(e["player"])
            values = [[0] * 11 for _ in range(4)]
            numbers = [set() for _ in range(4)]
            for vertex, (owner, units) in buildings.items():
                seat = (owner - actor) % 4
                for pos, resource, roll in tiles:
                    # A vertex increments one or two coordinates of each incident hex.
                    if not all(v - h in (0, 1) for v, h in zip(vertex, pos, strict=True)):
                        continue
                    values[seat][resource + 5 * (pos == blocked)] += units * min(roll - 1, 13 - roll)
                    if pos != blocked:
                        numbers[seat].add(roll)
            for seat, rolls in enumerate(numbers):
                values[seat][-1] = sum(min(n - 1, 13 - n) for n in rolls)
            rows.append(values)
    return torch.tensor(rows, dtype=torch.float32) / 36


def check(root, full, raw):
    receipt = full / "DONE.json"
    if base.sha256(receipt) != base.PARENT:
        raise ValueError("changed parent")
    done = json.loads(receipt.read_bytes())
    module = Production(base.board_layout())
    result = {}
    with ExitStack() as stack:
        archives, _, roles = inventory(root, done, stack)
        for name in PLAN["shards"]:
            seed = next(s for n, s in roles["train"] if n == name)
            index = int(name.split("-")[1])
            manifest = raw / f"shard-{index:05d}.receipt.json"
            log = raw / f"shard-{index:05d}.jsonl.gz"
            if base.sha256(manifest) != done["config"]["source_sha256"][name]:
                raise ValueError("changed original receipt")
            meta = json.loads(manifest.read_bytes())
            if meta["shard"] != index or base.sha256(log) != meta["data_sha256"]:
                raise ValueError("changed replay")
            with gzip.open(log) as stream:
                game = next(g for g in map(json.loads, stream) if g["seed"] == seed)
            truth = expected(game["board"], game["turnOrder"], game["events"])
            data = base.unpack(archives[name].read(str(seed)))
            graphs = torch.from_numpy(data["graph"][base.turn_rows(data)])
            if not len(graphs):
                raise ValueError("empty fixture")
            actual = module(graphs)
            torch.testing.assert_close(actual, truth, atol=1e-6, rtol=0)
            result[name] = dict(seed=seed, turns=len(graphs), max_error=(actual - truth).abs().max().item())
    return result


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:]))))
