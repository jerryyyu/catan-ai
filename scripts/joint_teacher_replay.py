"""Compare filtered event replay to already captured live v2 TRAIN handoffs."""

from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import numpy as np

from scripts.joint_teacher_pilot import pinned
from tools.openhex import catanrl
from tools.openhex.client import LocalTable
from tools.openhex.fast_state_copy import fast_engine_type

PILOT = "94632b49e86bfe1771b60e3189cfa03b85b995875d2c56683b93b8a35042c5b2"


def runtime():
    with patch.object(catanrl, "WORKER", Path(__file__).with_name("joint_replay_worker.py").resolve()):
        return catanrl.Runtime(catanrl.ROOT / "runs/external/catanrl", "openhex-v2")


def events(seed, seat_base, log, digest, *, expected=None):
    table = LocalTable(seed)
    table.engine = fast_engine_type()(rng=table.engine.rng)
    clients = {c: table.client(c) for c in table.colors}
    for client in clients.values():
        client.enable_events()
    cursor = {}
    ends = []
    for c, action in log:
        if action["type"] == "endTurn":
            actor = table.colors.index(c)
            key = f"local-{seat_base + actor}-{c}"
            client = clients[c]
            state = client.get_state(key)["state"]
            if c not in cursor:
                board = client.get_board(key)["board"]
                state["board"].update(tiles=board["tiles"], ports=board["ports"])
            feed = client.get_events(cursor.get(c, -1))
            cursor[c] = client.event_cursor()
            ends.append(dict(id=key, color=c, actor=actor, events=feed, state=state))
        if not table.submit(c, action)["success"]:
            raise ValueError("rejected action")
    if (
        not table.state.winner
        or hashlib.sha256(json.dumps(table.log, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        != digest
    ):
        raise ValueError("wrong trace")
    if expected is not None and (table.colors, table.state.winner.value, table.state.turn_number) != expected:
        raise ValueError("wrong outcome")
    return dict(op="replay", ends=ends)


def check(worker, game):
    log = [(p["color"], a) for p in game["polls"] for a in p["actions"]]
    cmd = events(game["seed"], game["seat_base"], log, game["action_trace_sha256"])
    actual = worker.call(cmd)
    refs = [
        r
        for p in game["polls"]
        if any(a["type"] == "endTurn" for a in p["actions"])
        for r in p["records"]
        if r["kind"] == "policy"
    ]
    if len(refs) != game["coverage"]["end_turns"] or not refs:
        raise ValueError("missing labels")
    for r, a in zip(refs, actual, strict=True):
        if r["observation_sha256"] != a["digest"]:
            raise ValueError("teacher observation changed")
    return len(refs), float(
        np.max(np.abs(np.array([r["values"] for r in refs]) - np.array([a["values"] for a in actual])))
    )


def run(folder, out):
    import time
    from scripts.joint_teacher_pilot import BACKEND, source_revision, verify, write

    start = time.monotonic()
    pilot = pinned(folder / "DONE.json", PILOT)
    rev = source_revision()
    if (
        rev["dirty"]
        or BACKEND != "cython"
        or verify() != pilot["openhex"]
        or out.exists()
        or pilot["use"] != "training-only"
    ):
        raise ValueError("unverified input, output or source")
    worker = runtime()
    games = {}
    try:
        if worker.identity != pilot["teacher"]:
            raise ValueError("teacher changed")
        for seed in pilot["matching_traces"]:
            name = f"{seed}.json"
            game = pinned(folder / name, pilot["files"][name])
            if game["seed"] != seed or game["teacher"] != worker.identity:
                raise ValueError("wrong game")
            n, error = check(worker, game)
            if not np.isfinite(error) or error > 1e-6:
                raise ValueError(f"value drift {seed}: {error}")
            games[seed] = [n, error]
            if len(games) % 32 == 0:
                print(len(games), time.monotonic() - start, flush=True)
    finally:
        worker.close()
    if len(games) != 252 or sum(n for n, _ in games.values()) != 16199 or rev != source_revision():
        raise ValueError("coverage or source drift")
    write(
        out,
        dict(
            source=rev,
            pilot=PILOT,
            backend=BACKEND,
            teacher=pilot["teacher"],
            workers=1,
            games=games,
            seconds=time.monotonic() - start,
            openhex=pilot["openhex"],
        ),
    )


if __name__ == "__main__":
    import sys

    run(*map(Path, sys.argv[1:]))
