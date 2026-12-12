"""Offline paired draw screen. Only the evaluator sees the true victim hands."""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import json
import sys
import time

import numpy as np
import torch

from catan_ai.engine import RESOURCES
from catan_ai.unified_graph_features import graph_features
from catan_ai.unified_history import history_ids
from scripts import joint_steal as steal
from scripts import joint_belief as b

PLAN = dict(
    seed=172292,
    shard=5,
    draws=64,
    bootstrap=4000,
    parent=steal.PLAN["parent"],
    gate="All multi-victim steals at fixed teacher tiles. Require game-bootstrap 95% "
    "lower bound >0 for true-hand expected actor value vs both pooled and production, "
    ">=50 changes vs production across >=20 games, no invalid choices and p95 <2000 ms. "
    "Frozen #229 immediate value proxy only. Exact integration is diagnostic.",
)


def worlds(obs):
    if (
        obs.phase != "steal"
        or obs.return_phase not in ("roll", "actions")
        or any(p.resources is not None or p.development is not None for i, p in enumerate(obs.players) if i != obs.seat)
    ):
        raise ValueError("expected private actor view at steal")
    for a in obs.actions:
        v = a["victim"]
        players = list(obs.players)
        if a["type"] != "steal" or v == obs.seat or not 0 <= v < 4 or players[v].resource_count < 1:
            raise ValueError("invalid victim")
        players[v] = replace(players[v], resource_count=players[v].resource_count - 1)
        own = obs.players[obs.seat]
        for r in RESOURCES:
            hand = dict(own.resources)
            hand[r] += 1
            players[obs.seat] = replace(own, resources=hand, resource_count=own.resource_count + 1)
            yield replace(
                obs,
                players=tuple(players),
                phase=obs.return_phase,
                actions=(),
                events=obs.events + (dict(seat=obs.seat, action=a),),
            )


def paired(prob, value, uniforms):
    if (
        prob.shape != value.shape
        or prob.shape[1] != 5
        or not np.isfinite(value).all()
        or (prob < 0).any()
        or not np.allclose(prob.sum(1), 1)
        or not np.isfinite(uniforms).all()
        or (uniforms < 0).any()
        or (uniforms >= 1).any()
    ):
        raise ValueError("invalid draws")
    # Common random numbers across candidates and controls. Collapse duplicate leaves.
    index = (uniforms[None, :, None] >= prob.cumsum(1)[:, None, :-1]).sum(2)
    return np.take_along_axis(value, index, axis=1).mean(1)


@torch.inference_mode()
def decision(model, obs, served, seed, i):
    start = time.monotonic()
    leaves = list(worlds(obs))

    def inputs(views):
        return (
            np.asarray([graph_features(v) for v in views], np.float32),
            np.asarray([history_ids(v.events, v.seat) for v in views]),
        )

    p = b.predict(model, *inputs([obs]))[0]
    graph, history = inputs(leaves)
    tokens = model.encode(torch.from_numpy(graph), torch.from_numpy(history))
    value = model.value(tokens[:, b.GLOBAL]).double().softmax(-1)[:, 0].numpy().reshape(-1, 5)
    ids = [(a["victim"] - obs.seat) % 4 - 1 for a in obs.actions]
    sizes = np.asarray([obs.players[(obs.seat + j) % 4].resource_count for j in range(1, 4)])
    pool = np.broadcast_to(np.average(p, axis=0, weights=sizes), value.shape)
    u = np.random.default_rng([PLAN["seed"], seed, i]).random(PLAN["draws"])

    def pick(scores):
        return served if scores[served] == max(scores) else int(scores.argmax())

    choices = dict(
        sampled=pick(paired(p[ids], value, u)),
        pooled=pick(paired(pool, value, u)),
        exact=pick((p[ids] * value).sum(1)),
        production=served,
    )
    ms = 1000 * (time.monotonic() - start)

    def score(truth):
        counts = np.asarray(truth, dtype=float)
        if counts.shape != (3, 5) or (counts < 0).any() or not np.array_equal(counts.sum(1), sizes):
            raise ValueError("invalid labels")
        actual = (counts[ids] * value).sum(1) / sizes[ids]
        return dict(index=i, ms=ms, choices=choices, scores={k: float(actual[j]) for k, j in choices.items()})

    return score


def summary(games):
    rows = [r for g in games.values() for r in g]
    draws = np.random.default_rng(PLAN["seed"]).integers(len(games), size=(PLAN["bootstrap"], len(games)))
    result = dict(n=len(rows), p95_ms=float(np.percentile([r["ms"] for r in rows], 95)))
    for key in ("production", "pooled", "exact"):
        totals = np.array(
            [
                [
                    len(g),
                    sum(r["scores"]["sampled"] - r["scores"][key] for r in g),
                    sum(r["choices"]["sampled"] != r["choices"][key] for r in g),
                ]
                for g in games.values()
            ]
        )
        n, d, _ = totals[draws].sum(1).T
        if min(n) <= 0:
            raise ValueError("empty resample")
        result[key] = dict(
            delta=float(totals[:, 1].sum() / len(rows)),
            ci95=np.quantile(d / n, [0.025, 0.975]).tolist(),
            changed=int(totals[:, 2].sum()),
            games=int((totals[:, 2] > 0).sum()),
        )
    result["passed"] = (
        all(result[k]["ci95"][0] > 0 for k in ("production", "pooled"))
        and result["production"]["changed"] >= 50
        and result["production"]["games"] >= 20
        and result["p95_ms"] < 2000
    )
    return result


def run(out):
    start = time.monotonic()
    rev = b.source_revision()
    parent = Path("../catan-ai-joint-victim-172/runs/continue-1.json")
    if rev["dirty"] or b.BACKEND != "cython" or b.sha256(parent) != PLAN["parent"]:
        raise ValueError("wrong inputs")
    previous = json.loads(parent.read_bytes())
    b.refuse_existing(out)
    b.torch.set_num_threads(1)
    b.torch.manual_seed(PLAN["seed"])
    games = {}
    name = f"greedy-{PLAN['shard']}"
    receipt = Path("runs/greedy") / f"shard-{PLAN['shard']:05d}.receipt.json"
    pin = b.recipe("six")["source_sha256"][name]
    if b.sha256(receipt) != pin:
        raise ValueError("changed replay source")
    with ExitStack() as stack:
        arch, _, path, fit = b.checked_inputs(Path(".."), previous["fit"]["receipt"], None, stack)
        if fit != previous["fit"] or not previous["metrics"]["passed"] or b.sha256(path) != fit["checkpoint"]:
            raise ValueError("unexpected fit")
        model = b.JointModel(b.board_layout(), width=b.recipe("six")["width"]).eval()
        model.load_state_dict(b.torch.load(path, weights_only=True, map_location="cpu")["state_dict"])
        expected = {int(k) for k in arch[name].namelist() if int(k) % 20 == 19}
        if not expected or set(map(str, expected)) & set(previous["games"]):
            raise ValueError("overlap or empty panel")
        for replay in steal.continuation_games(Path("runs/greedy"), PLAN["shard"]):
            s = replay["seed"]
            if s in expected:
                if s in games:
                    raise ValueError("duplicate game")
                games[s] = steal.sample(
                    replay, b.unpack(arch[name].read(str(s))), model, evaluate=lambda *args: decision(model, *args)
                )
                if len(games) % 10 == 0:
                    print(len(games), flush=True)
    if (
        b.sha256(receipt) != pin
        or set(games) != expected
        or b.source_revision() != rev
        or b.sha256(parent) != PLAN["parent"]
    ):
        raise ValueError("incomplete or changed run")

    report = dict(
        config=PLAN,
        revision=rev,
        backend=b.BACKEND,
        fit=fit,
        games=games,
        metrics=summary(games),
        source_sha256=pin,
        elapsed_s=time.monotonic() - start,
        truncated_seeds=[],
    )
    b.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report["metrics"], b.sha256(out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
