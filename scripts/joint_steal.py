"""Actor-only victim overlay. Compare with production on Greedy DEV outside #275."""

from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from catan_ai.bots import make_policy
from catan_ai.engine import RESOURCES
from scripts import joint_belief as b
from scripts.joint_inputs import joint_inputs
from scripts.joint_openhex import JointExtractor, continuation_games, fold_steps
from scripts.joint_routing import PRODUCTION
from scripts.joint_victim import useful
from tools.openhex.decide import Bridge

PLAN = dict(
    seed=172276,
    shard=4,
    bootstrap=4000,
    parent="e48a6673c6d736a67f10ab4a792a1228121f7d0c0b666655102fb44f21b7e5b3",
    reference="f4a4d283faf40c2c010b12a15460b4b990a6b65e53fd9b802061736ca5492ab0",
    gate="On all multi-victim steals require game-bootstrap lower 95% bound above +1pp "
    "newly affordable cost probability vs production, >=50 changes across >=20 games, "
    "no fallback and candidate bridge p95 <2000ms. No subsequent legality or strength claim.",
)


def select(obs, served, prob, wanted):
    victims = [(a["victim"] - obs.seat) % 4 - 1 for a in obs.actions]
    if (
        served not in obs.actions
        or any(v not in range(3) for v in victims)
        or len(set(victims)) != len(victims)
        or not np.isfinite(prob).all()
    ):
        raise ValueError("invalid steal menu")
    score = prob[victims] @ wanted
    if score[obs.actions.index(served)] >= max(score):
        return served
    return obs.actions[int(score.argmax())]


class Overlay:
    def __init__(self, production, model, history):
        self.production = production
        self.model = model
        self.history = history

    def __getattr__(self, key):
        return getattr(self.production, key)

    def choose(self, obs, seat):
        served = self.production.choose(obs, seat)
        if obs.phase != "steal" or len(obs.actions) < 2:
            return served
        if seat != obs.seat or any(p.resources is not None for i, p in enumerate(obs.players) if i != seat):
            raise ValueError("expected private actor view")
        wanted = useful([obs.players[seat].resources[r] for r in RESOURCES])
        if not wanted.any():
            return served
        x = joint_inputs(replace(obs, events=self.history()))
        p = b.predict(self.model, np.asarray([x["graph"]], np.float32), np.asarray([x["history"]]))[0]
        return select(obs, served, p, wanted)


class Extract(JointExtractor):
    def record(self, view, color, decision, chosen, **kwargs):
        if decision == "steal":
            self.snapshot = view, color, self.trade_answers()
        return super().record(view, color, decision, chosen, **kwargs)


def sample(replay, data, model, *, evaluate=None):
    ex = Extract(replay)
    rows = []

    def capture(state, action):
        ex.snapshot = None
        ex.on_action(state, action)
        if ex.snapshot is None:
            return
        ((obs, moves, _),) = ex.pending
        if len(moves) < 2:
            return
        view, color, answers = ex.snapshot
        i = len(ex.rows) - 1
        x, y, seat, phase = ex.rows[i]
        lo, hi = data["offsets"][i : i + 2]
        if (
            phase != "steal"
            or seat != obs.seat
            or not np.array_equal(x["history"], data["history"][i])
            or not np.array_equal(np.asarray(x["graph"], np.float32), data["graph"][i])
            or not np.array_equal(x["actions"], data["actions"][lo:hi])
        ):
            raise ValueError("feature mismatch")
        history = tuple(ex.history[:i])
        seed = replay["seed"] + i

        def factory(derived):
            return Overlay(make_policy(PRODUCTION, derived), model, lambda: history)

        choices = []
        for f in ((None,) if evaluate is not None else (None, factory)):
            r = Bridge(PRODUCTION, seed, factory=f).decide(
                view, color, ex.board, game_id=f"steal-{seed}", decision="steal", trade_answers=answers
            )
            if (
                "fallback" in r
                or r["action"]["type"] != "stealFromPlayer"
                or r["allowed"] != len(moves)
                or r["engine_action"] not in moves
            ):
                raise ValueError("bad bridge reply")
            choices.append(moves.index(r["engine_action"]))
        if not np.array_equal(y["belief"], data["belief"][i]) or y["policy"] != data["labels"][i, 0]:
            raise ValueError("label mismatch")
        if evaluate is not None:
            actor = replace(obs, events=history, actions=tuple(moves))
            result = evaluate(actor, choices[0], replay["seed"], i)
            rows.append(result(y["belief"]))
            return
        wanted = useful([obs.players[seat].resources[r] for r in RESOURCES])

        def score(j):
            v = moves[j]["victim"]
            counts = np.array(y["belief"][(v - seat) % 4 - 1])
            if not counts.sum() or counts.sum() != obs.players[v].resource_count:
                raise ValueError("bad victim hand size")
            return float(counts @ wanted / counts.sum())

        old, new = choices
        rows.append(dict(index=i, before=score(old), after=score(new), changed=old != new, ms=r["think_ms"]))

    final = fold_steps(replay, capture)
    idx = np.flatnonzero((data["graph"][:, b.GLOBAL, b.PHASES.index("steal")] == 1) & (np.diff(data["offsets"]) > 1))
    if (
        [r["index"] for r in rows] != idx.tolist()
        or len(ex.history) != len(data["labels"])
        or {p["color"]: p["botId"] for p in replay["players"]}[final.winner.value] != replay["winnerBotId"]
    ):
        raise ValueError("incomplete game")
    return rows


def summary(games):
    rows = [r for game in games.values() for r in game]
    draws = np.random.default_rng(PLAN["seed"]).integers(len(games), size=(PLAN["bootstrap"], len(games)))
    totals = np.array([[len(g), sum(r["after"] - r["before"] for r in g)] for g in games.values()])
    n, d = totals[draws].sum(1).T
    if min(n) <= 0:
        raise ValueError("empty resample")
    ci = np.quantile(d / n, [0.025, 0.975])
    changed = sum(r["changed"] for r in rows)
    affected = sum(any(r["changed"] for r in g) for g in games.values())
    p95 = np.percentile([r["ms"] for r in rows], 95)
    return dict(
        n=len(rows),
        changed=changed,
        games_changed=affected,
        ci95=ci.tolist(),
        p95=p95,
        before=np.mean([r["before"] for r in rows]),
        after=np.mean([r["after"] for r in rows]),
        passed=bool(ci[0] > 0.01 and changed >= 50 and affected >= 20 and p95 < 2000),
    )


def paired(games, reference):
    if set(map(str, games)) != set(reference):
        raise ValueError("different games")
    totals = []
    for seed, rows in games.items():
        delta = 0.0
        for new, old in zip(rows, reference[str(seed)], strict=True):
            if new["index"] != old["index"] or new["before"] != old["before"]:
                raise ValueError("different decision or production score")
            delta += new["after"] - old["after"]
        totals.append((len(rows), delta))
    draws = np.random.default_rng(PLAN["seed"]).integers(len(games), size=(PLAN["bootstrap"], len(games)))
    n, d = np.asarray(totals)[draws].sum(1).T
    if min(n) <= 0:
        raise ValueError("empty resample")
    count, gain = np.sum(totals, axis=0)
    return dict(gain=gain / count, ci95=np.quantile(d / n, [0.025, 0.975]).tolist())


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
        for replay in continuation_games(Path("runs/greedy"), PLAN["shard"]):
            s = replay["seed"]
            if s in expected:
                if s in games:
                    raise ValueError("duplicate game")
                games[s] = sample(replay, b.unpack(arch[name].read(str(s))), model)
                if len(games) % 10 == 0:
                    print(len(games), flush=True)
    if (
        b.sha256(receipt) != pin
        or set(games) != expected
        or b.source_revision() != rev
        or b.sha256(parent) != PLAN["parent"]
    ):
        raise ValueError("incomplete or changed run")
    reference = Path("../catan-ai-joint-steal-172/runs/steal1.json")
    raw = reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN["reference"]:
        raise ValueError("changed reference")
    old = json.loads(raw)
    if old["fit"] != fit["parent"] or old["truncated_seeds"] or old["metrics"] != summary(old["games"]):
        raise ValueError("invalid prior comparison")
    report = dict(
        vs_six=paired(games, old["games"]),
        config=PLAN,
        revision=rev,
        fit=fit,
        backend=b.BACKEND,
        games=games,
        metrics=summary(games),
        elapsed_s=time.monotonic() - start,
        truncated_seeds=[],
    )
    b.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report["metrics"], b.sha256(out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
