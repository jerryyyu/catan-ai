"""Build TRAIN-only policy targets from exact Greedy traces (#172).

The teacher supervises the ordinary action prefix only. The student also has
offer candidates. Never treat absent teacher alternatives as negative labels.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import unpack
from scripts.joint_inputs import BoardEncoder
from scripts.joint_openhex import OwnedExtractor
from scripts.joint_teacher_pilot import pinned, source_revision, BACKEND
from scripts.openhex_build import verify
from tools.openhex.client import LocalTable
from tools.openhex.decide import openhex_allowed
from tools.openhex.fast_state_copy import fast_engine_type
from tools.openhex.state import reconstruct
from scripts.joint_teacher_wire import counts
from scripts.openhex_clone_data import chosen_engine, key_of
from tools.openhex.board import point
from tools.openhex.decide import normalized


def wire(label, nodes):
    k, v = label

    def vertex(i):
        return point(nodes[str(i)])

    simple = dict(
        BUY_DEVELOPMENT_CARD="buyDevCard",
        PLAY_KNIGHT_CARD="playKnight",
        PLAY_ROAD_BUILDING="playRoadBuilding",
        END_TURN="endTurn",
    )
    if k in simple:
        if v is not None:
            raise ValueError("unexpected action payload")
        return dict(type=simple[k])
    if k in ("BUILD_CITY", "BUILD_SETTLEMENT"):
        return dict(type="buildCity" if k == "BUILD_CITY" else "buildSettlement", vertex=vertex(v))
    if k == "BUILD_ROAD":
        return dict(type="buildRoad", vertices=list(map(vertex, v)))
    if k == "PLAY_MONOPOLY":
        return dict(type="playMonopoly", resource=v.lower())
    if k == "PLAY_YEAR_OF_PLENTY":
        return dict(type="playYearOfPlenty", resources=[r.lower() for r in v if r])
    if k == "MARITIME_TRADE":
        return dict(type="tradeWithBank", offering=counts(v[:4]), requesting=counts(v[4:]))
    raise ValueError(label)


PILOT = "94632b49e86bfe1771b60e3189cfa03b85b995875d2c56683b93b8a35042c5b2"
MENU = "641f06113abbfa1ef10fa3ec92746ac6a8c7379be5094690e34582c05d13e78b"


def align(record, keys, chosen, translate):
    ids, menu, scores = record["ids"], record["menu"], record["logits"]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or len(menu) != len(ids)
        or np.shape(scores) != (len(ids),)
        or not np.isfinite(scores).all()
        or ids[np.argmax(scores)] != record["pick"]
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("invalid teacher or legal menu")
    # Four teacher masks contain an unavailable single-resource Year of Plenty.
    if any(k == "PLAY_YEAR_OF_PLENTY" and len(v) == 1 for k, v in menu):
        return None
    order = [keys.index(translate(label)) for label in menu]
    if sorted(order) != list(range(len(keys))):
        raise ValueError("not a bijection")
    if order[ids.index(record["pick"])] != chosen:
        raise ValueError("wrong pick")
    result = [None] * len(keys)
    for index, score in zip(order, scores, strict=True):
        result[index] = score
    return result


def target(table, extractor, nodes, poll, chosen, seat):
    records = [r for r in poll["records"] if r["kind"] == "policy"]
    if not records:
        if not any(a["type"] in ("proposeTrade", "confirmTrade", "cancelTrade") for a in poll["actions"]):
            raise ValueError("missing policy")
        return "trade", None
    r = records[0]  # A knight can have a separate robber record.
    c = poll["color"]
    world, obs, ctx = reconstruct(
        table.view(c)["state"], c, table.static_board()["board"], decision="actions"
    )
    allowed = openhex_allowed(obs, ctx, world)
    candidates = extractor.pending[0][1]
    if (
        len(poll["actions"]) != 1
        or r["seats"][0] != seat
        or obs.seat != seat
        or tuple(allowed) != tuple(candidates[: len(allowed)])
        or any(a["type"] != "offer_trade" for a in candidates[len(allowed) :])
    ):
        raise ValueError("wrong context or mask")

    def translate(label):
        return key_of(normalized(chosen_engine(wire(label, nodes), ctx, world, seat)))

    keys = [key_of(normalized(a)) for a in allowed]
    scores = align(r, keys, 0 if len(candidates) == 1 and chosen == -100 else chosen, translate)
    if scores is None:
        return "incomplete", None
    if len(scores) == 1:
        return "forced", None
    return "multi", scores


@cache
def archive(path):
    return ZipFile(path)


def replay(job):
    folder, path, seed, digest, counts = job
    game = pinned(folder / f"{seed}.json", digest)
    if game["seed"] != seed or game["use"] != "training-only":
        raise ValueError("wrong game")
    data = unpack(archive(path).read(str(seed)))
    table = LocalTable(seed)
    table.engine = fast_engine_type()(rng=table.engine.rng)
    from openhex.json_codec import _action_from_json, normalize_action_fields, resolve_action_indices, to_json

    config = dict(
        board=to_json(table.board),
        players=[dict(name=c, color=c) for c in table.colors],
        turnOrder=table.colors,
    )
    extractor = OwnedExtractor(config, BoardEncoder())
    nodes = next(r["vertices"] for p in game["polls"] for r in p["records"] if "vertices" in r)
    targets = []
    stats = Counter()
    for poll in game["polls"]:
        color = poll["color"]
        for action in poll["actions"]:
            raw = resolve_action_indices(normalize_action_fields(action))
            raw["player"] = color
            i = len(extractor.rows)
            extractor.on_action(table.state, _action_from_json(raw))
            if len(extractor.rows) > i and extractor.rows[i][3] == "actions":
                x, y, seat, _ = extractor.rows[i]
                lo, hi = data["offsets"][i : i + 2]
                if (
                    y["policy"] != data["labels"][i, 0]
                    or not np.array_equal(x["actions"], data["actions"][lo:hi])
                    or not np.array_equal(x["history"], data["history"][i])
                    or not np.array_equal(np.asarray(x["graph"], np.float32), data["graph"][i])
                ):
                    raise ValueError("cache drift")
                kind, scores = target(table, extractor, nodes, poll, y["policy"], seat)
                stats[kind] += 1
                if scores is not None:
                    targets.append((i, y["policy"], scores))
            if not table.submit(color, action)["success"]:
                raise ValueError("failed replay")
    expected = dict(
        multi=counts["multi"],
        incomplete=counts.get("incomplete", 0),
        forced=counts["exact"] - counts["multi"],
        trade=counts.get("no_policy", 0),
    )
    if (
        stats != Counter(expected)
        or len(extractor.rows) != len(data["labels"])
        or table.state.winner.value != game["outcome"]["winner"]
    ):
        raise ValueError("unexpected replay coverage")
    return seed, targets


def run(folder, path, receipt, out, workers):
    rev = source_revision()
    pilot = pinned(folder / "DONE.json", PILOT)
    menu = pinned(receipt, MENU)
    seeds = pilot["matching_traces"]
    if (
        rev["dirty"]
        or BACKEND != "cython"
        or pilot["openhex"] != verify()
        or menu["pilot"] != PILOT
        or list(map(int, menu["games"])) != seeds
        or sha256(path) != menu["archive"]
        or workers not in range(1, 7)
    ):
        raise ValueError("unexpected producer or inputs")
    out.mkdir()
    jobs = [(folder, path, s, pilot["files"][f"{s}.json"], menu["games"][str(s)]) for s in seeds]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(replay, jobs))
    if (
        list(rows) != seeds
        or sum(map(len, rows.values())) != 26912
        or source_revision() != rev
        or sha256(path) != menu["archive"]
    ):
        raise ValueError("changed producer, input or coverage")
    result = dict(
        source=rev,
        pilot=PILOT,
        menu=MENU,
        archive=menu["archive"],
        workers=workers,
        backend=BACKEND,
        use="training-only",
        columns=["row", "chosen", "prefix_logits"],
        games=rows,
    )
    publish(out / "DONE.json", lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), int(sys.argv[5]))
