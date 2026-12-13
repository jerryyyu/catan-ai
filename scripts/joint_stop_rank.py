"""Offline fixed-picker attribution at recorded stops. Never feed the target into planning."""

from collections import Counter
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from scripts import joint_mixed_capture as m
from tools.openhex.board import cube
from tools.openhex.decide import Bridge, openhex_allowed
from tools.openhex.state import reconstruct

CAPTURE = "ee5f3b77b7268e551a532ee93df8d19f02f921e16935f52805138c795f69ceb9"
STOP = "d39b49eabbe2ced9aaf2970bf65e040dbace6d191fd14774980e92c2d8dbd181"
BRANCH = "b285200e27d56c306cb25cefd1d671251194b73f"
KINDS = {"BUILD_ROAD": "buildRoad", "MARITIME_TRADE": "tradeWithBank"}


def pinned(path, digest):
    if m.sha256(path) != digest:
        raise ValueError("hash mismatch")
    return json.loads(path.read_bytes())


def key(action):
    if action["type"] == "buildRoad":
        (field,) = [k for k in ("vertices", "edge") if k in action]
        a, b = action[field]
        return ("road", tuple(sorted((cube(a), cube(b)))))
    if action["type"] == "tradeWithBank":
        return ("bank", tuple(sorted(action["offering"].items())), tuple(sorted(action["requesting"].items())))
    raise ValueError("unexpected wire")


def margin(scored, target):
    def best(move):
        return max((v for seq, v, _ in scored if (seq[0] if seq else {"type": "end_turn"}) == move), default=None)

    stop = best({"type": "end_turn"})
    if stop is None or not math.isfinite(stop):
        raise ValueError("missing stop")
    score = best(target)
    if score is None:
        return None
    if score == math.inf:
        return "win"
    if not math.isfinite(score):
        raise ValueError("bad score")
    return score - stop


def trace(bot, view):
    from scripts.joint_rank import adjust

    # Capture the actual two comparisons before and after the road adjustment.
    stages = []
    plans = []
    generate = bot._openhex_sequences
    compare = bot._argmax

    def record(*args):
        seqs = generate(*args)
        plans.extend(seqs)
        return seqs

    def observe(scored):
        adjusted = adjust(scored, *bot.prior, bot.cfg)
        result = compare(scored)
        stages.append((scored, adjusted, result[0]))
        return result

    with patch.object(bot, "_openhex_sequences", record), patch.object(bot, "_argmax", observe):
        pick = bot._pick(view, view.seat)
    if pick is None or len(stages) != 2 or pick != stages[-1][2]:
        raise ValueError("picker drift")
    return plans, stages


def measure(client, color, seed, wire):
    from scripts.joint_rank import first

    m.select_parameter_checkpoint()
    game_id = f"rank-{seed}-{color}"
    history = m.reader(client, game_id, dice=True)
    state = client.get_state(game_id)["state"]
    game, obs, ctx = reconstruct(state, color, client.get_board(game_id)["board"])
    if ctx["decision"] != "actions":
        raise ValueError("wrong phase")
    view = replace(obs, actions=openhex_allowed(obs, ctx, game))
    with m.use_tiles_dtype("float32"):
        bot = m.make_hybrid(m.PRIMARY, random.Random(seed), lambda: history()[1])
        if bot.load_error or m.float32_identity(bot) != m.PRECISION:
            raise ValueError("runtime mismatch")
        plans, stages = trace(bot, view)
    seat = view.seat
    matches = [
        a
        for a in view.actions
        if a["type"] in ("build_road", "bank_trade")
        and key(Bridge()._translate(a, game, bot, seat, ctx)["action"]) == key(wire)
    ]
    if not matches:
        return dict(stage="not_allowed")
    (target,) = matches
    if not any(first(seq) == target for seq in plans):
        return dict(stage="missing_plan")
    raw, prior, _ = stages[0]
    road, final, pick = stages[1]
    if margin(raw, target) is None:
        return dict(stage="replay_drop")
    buy = [target, {"type": "buy_development"}]
    return dict(
        stage="scored",
        buy_generated=buy in plans,
        buy_scored=any(seq == buy for seq, _, _ in raw),
        single=[target] in plans,
        raw=margin(raw, target),
        prior=margin(prior, target),
        road=margin(road, target),
        final=margin(final, target),
        picked=first(pick)["type"],
        exact=first(pick) == target,
    )


def replay(record, targets):
    table = m.TypedTable(record["game"]["seed"])
    clients = {c: table.client(c) for c in table.colors}
    for client in clients.values():
        client.enable_events()
    lookup = {r["index"]: r for r in targets}
    if len(lookup) != len(targets):
        raise ValueError("duplicate branch")
    rows = []
    for index, (color, action) in enumerate(record["log"]):
        if index in lookup:
            r = lookup[index]
            actor = table.colors.index(color)
            if (
                action != {"type": "endTurn"}
                or actor != r["actor"]
                or r["policy"] != "H"
                or r["wire"]["type"] != KINDS[r["kind"]]
            ):
                raise ValueError("wrong root")
            result = measure(clients[color], color, record["game"]["seed"], r["wire"])
            rows.append(dict(index=index, actor=actor, kind=r["kind"], teacher_next=r.get("next_top"), **result))
        if not table.submit(color, action)["success"]:
            raise ValueError("rejected replay")
    if len(rows) != len(targets) or not table.state.winner:
        raise ValueError("incomplete replay")
    return rows


PIN = "3a7449291cc61cf4a298e20c4a1291147777ff784a37e251db1e4280168b2713"


def run(capture, branches, out):
    source = m.arena.source_revision()
    done = pinned(capture / "DONE.json", CAPTURE)
    meta = pinned(capture / "start.json", done["start"])
    fork = pinned(branches / "DONE.json", PIN)
    flags = {k: os.getenv(k) for k in meta["flags"]}
    m.select_parameter_checkpoint()
    if (
        source["dirty"]
        or m.BACKEND != "cython"
        or flags != meta["flags"]
        or set(flags.values()) != {"1"}
        or os.getenv("PYTHONHASHSEED") != "0"
        or meta["openhex"] != m.verify()
        or meta["release"] != list(m.RELEASES[m.PRIMARY])
        or fork["source"] != dict(head=BRANCH, dirty=False)
        or fork["prior"] != STOP
        or set(done["files"]) != set(fork["files"])
    ):
        raise ValueError("wrong producer or input")
    rows = []
    for seed, r, pattern in m.schedule():
        name = f"{seed}-{r}.json"
        record = pinned(capture / name, done["files"][name])
        pair = pinned(branches / name, fork["files"][name])
        if (pair["seed"], pair["rotation"], record["game"]["seed"], record["game"]["rotation"], record["pattern"]) != (
            seed,
            r,
            seed,
            r,
            pattern,
        ):
            raise ValueError("different game")
        if any(pattern[(item["actor"] - r) % 4] != "H" for item in pair["rows"]):
            raise ValueError("wrong actor")
        if pair["rows"]:
            rows.extend(dict(seed=seed, rotation=r, **row) for row in replay(record, pair["rows"]))
    if (
        Counter(row["kind"] for row in rows) != {"BUILD_ROAD": 161, "MARITIME_TRADE": 84}
        or sum(row["kind"] == "MARITIME_TRADE" and row["teacher_next"] == "BUY_DEVELOPMENT_CARD" for row in rows) != 40
        or m.arena.source_revision() != source
        or m.verify() != meta["openhex"]
    ):
        raise ValueError("coverage or source drift")
    print(
        m.write(
            out,
            dict(
                source=source,
                backend=m.BACKEND,
                workers=1,
                flags=flags,
                precision=m.PRECISION,
                parameters=m.sha256(m.CYTHON_PARAMETER_CHECKPOINT),
                capture=CAPTURE,
                branches=PIN,
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
