"""Count unforced passes in verified Greedy DEV menus and paired picker disagreements."""

from pathlib import Path
from collections import Counter
import io
import json
import hashlib
import sys
from zipfile import ZipFile
import numpy as np
from scripts.joint_inputs import KINDS
from scripts.artifact_guard import publish, refuse_existing


def read(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(path)
    return raw


def menu_counts(kinds, offsets, labels):
    totals = Counter()
    endidx = np.flatnonzero(kinds == KINDS.index("end_turn"))
    for i in np.searchsorted(offsets, endidx, side="right") - 1:
        lo, hi = offsets[i : i + 2]
        if hi - lo == 1:
            pick = lo
        elif 0 <= labels[i] < hi - lo:
            pick = lo + labels[i]
        else:
            raise ValueError("unlabeled choice")
        k = KINDS[kinds[pick]]
        totals["action_phase_" + k] += 1
        if k != "end_turn":
            continue
        menu = {KINDS[t] for t in kinds[lo:hi]}
        for m in menu:
            totals["available_" + m] += 1
        if any(m.startswith("build_") for m in menu):
            totals["build"] += 1
        if any(m.startswith("build_") or m == "buy_development" for m in menu):
            totals["spend"] += 1
    return totals


def analyze(root):
    cfg = json.loads(Path("experiments/joint-172-continue.json").read_bytes())
    games = {}
    for name in cfg["inputs"]:
        if not name.startswith("greedy-"):
            continue
        d = root / name
        seal = json.loads(read(d / "DONE.json", cfg["seal_sha256"][name]))
        with ZipFile(io.BytesIO(read(d / "games.zip", seal["archive_sha256"]))) as z:
            if [str(o["seed"]) for o in seal["outcomes"]] != z.namelist():
                raise ValueError("order")
            for s in z.namelist():
                if int(s) % cfg["dev_modulus"] != cfg["dev_residue"]:
                    continue
                if s in games:
                    raise ValueError("duplicate")
                with np.load(io.BytesIO(z.read(s)), allow_pickle=False) as a:
                    totals = menu_counts(a["actions"][:, 1], a["offsets"], a["labels"][:, 0])
                games[s] = dict(totals)
        print(name, len(games), flush=True)
    return games


def picker(folder):
    a = json.loads(read(folder / "control.json", "7d1322d5346d7f252c56546dbf4de6b0ebb515ca0b346e0093a2205e31a67c5f"))
    b = json.loads(read(folder / "pick2.json", "0833b2ab779b986feee7b492ed7fe0cea5f344781e1a6b97f8f514c766d7cd5e"))
    if set(a["games"]) != set(b["games"]):
        raise ValueError("panel mismatch")
    counts = Counter()
    for s, g in a["games"].items():
        for x, y in zip(g, b["games"][s], strict=True):
            if (x["index"], x["kind"]) != (y["index"], y["kind"]):
                raise ValueError("bad pair")
            counts[(x["kind"], x["base_kind"], y["pick_kind"])] += 1
    for i in (1, 2):
        print("picker", i, "vs Greedy")
        for k in sorted({t[0] for t in counts}):
            print(k, dict(sum((Counter({t[i]: n}) for t, n in counts.items() if t[0] == k), Counter())))
    return [[*t, n] for t, n in counts.items()]


if __name__ == "__main__":
    pick_root, cache_root, out = map(Path, sys.argv[1:])
    refuse_existing(out)
    choices = picker(pick_root)
    games = analyze(cache_root)
    print(sum(map(Counter, games.values()), Counter()))
    publish(out, lambda p: p.write_text(json.dumps(dict(games=games, choices=choices))))
