"""Trace-matched turn audit. Only observe a filtered actor view on voluntary passes."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import json
import math
import sys
import time

from catan_ai.engine import BACKEND
from catan_ai.bots import make_policy
from scripts.artifact_guard import publish, refuse_existing, sha256
from scripts.joint_hybrid158 import config
from scripts.joint_routing import PRODUCTION
from tools.openhex import arena, client, decide

PIN = "c9c6623fdb99965a2c656359dc9a869ef7ce669117a7bbca69bfcbfd7967c713"
SPEND = {"build_road", "build_settlement", "build_city", "buy_development"}
MOVES = {
    "buildRoad",
    "buildSettlement",
    "buildCity",
    "buyDevCard",
    "tradeWithBank",
    "confirmTrade",
    "playKnight",
    "playRoadBuilding",
    "playYearOfPlenty",
    "playMonopoly",
}


def options(game, view):
    """Direct spending and single bank trades followed by spending, even if not shortlisted."""
    if view.phase != "actions" or any(p.resources is not None for i, p in enumerate(view.players) if i != view.seat):
        raise ValueError("expected private action view")
    for action in view.actions:
        if action["type"] in SPEND:
            yield [action]
        elif action["type"] == "bank_trade":
            after = game.clone()
            after.apply_trusted(view.seat, action)
            for move in after.legal_actions(view.seat):
                if move["type"] in SPEND:
                    yield [action, move]


def evaluate(game, view, planner):
    seqs = list(options(game, view))
    direct = sorted({s[0]["type"] for s in seqs if len(s) == 1})
    unlocked = sorted({s[1]["type"] for s in seqs if len(s) == 2} - set(direct))
    scored = planner._score_sequences(view, view.seat, [[], *seqs])
    if not scored or scored[0][0] or any(math.isnan(v) for _, v, _ in scored):
        raise ValueError("missing pass baseline")

    def prob(x):
        return 1 / (1 + math.exp(-max(-700, x)))

    baseline = prob(scored[0][1])
    best = max(scored, key=lambda r: r[1])
    return dict(
        direct=direct,
        unlocked=unlocked,
        plans=len(seqs),
        unscored=1 + len(seqs) - len(scored),
        best=[a["type"] for a in best[0]],
        delta=prob(best[1]) - baseline,
        immediate=any(w.winner == view.seat for _, _, w in scored[1:]),
    )


def replay(job):
    name, seed, rotation, digest = job
    arm = next(m for m in config()["matchups"] if m["name"] == name)
    planner = make_policy(PRODUCTION, seed)
    turns = defaultdict(list)
    passes = {}
    submit = client.LocalTable.submit

    def audit(table, color, action):
        key = (table.state.turn_number, table.colors.index(color))
        kind = action["type"]
        if kind == "endTurn":
            game, obs, ctx = decide.reconstruct(
                table.view(color)["state"], color, table.static_board()["board"], decision="actions"
            )
            if tuple(obs.actions) != decide.openhex_allowed(obs, ctx, game):
                from dataclasses import replace

                obs = replace(obs, actions=decide.openhex_allowed(obs, ctx, game))
            if key in passes:
                raise ValueError("duplicate pass")
            passes[key] = evaluate(game, obs, planner)
        result = submit(table, color, action)
        if result["success"] and kind in MOVES:
            turns[key].append(kind)
        return result

    with patch.object(client.LocalTable, "submit", audit):
        row, _ = arena.play_game(seed, rotation, [arm["candidate"], *arm["opponents"]])
    if not row["healthy"] or row["truncated"] or row["action_trace_sha256"] != digest or any(row["fallbacks"]):
        raise ValueError((name, seed, rotation, row.get("crash"), "trace mismatch or unhealthy"))
    return dict(
        arm=name,
        seed=seed,
        rotation=rotation,
        trace=digest,
        winner=row["winner_position"],
        passes=[dict(turn=t, seat=k, actions=turns[t, k], **v) for (t, k), v in passes.items()],
    )


def main(out):
    start = time.monotonic()
    rev = arena.source_revision()
    path = Path("runs/refs.json")
    if BACKEND != "cython" or rev["dirty"] or sha256(path) != PIN:
        raise ValueError("expected clean Cython and pinned references")
    refuse_existing(out)
    refs = json.loads(path.read_bytes())
    jobs = [(name, *r) for name in ("hybrid", "production") for r in refs[name]["rows"]]
    if len(jobs) != 16 or {(a, s, i) for a, s, i, _ in jobs} != {
        (a, s, i) for a in refs for s in (14862000, 14862001) for i in range(4)
    }:
        raise ValueError("incomplete rotations")
    games = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for g in pool.map(replay, jobs):
            games.append(g)
            print(json.dumps(g), flush=True)
    if arena.source_revision() != rev or sha256(path) != PIN:
        raise ValueError("changed inputs")
    result = dict(
        games=games,
        source=rev,
        backend=BACKEND,
        refs=refs,
        elapsed_s=time.monotonic() - start,
        truncated=0,
        workers=2,
        scope="diagnostic only, two fixed boards, no inference to win rates",
    )
    publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(sha256(out))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
