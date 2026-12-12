"""Only change the checkpoint in the frozen #249 T12s replay experiment."""

import json
from pathlib import Path
import sys

from scripts import joint_picker_six as six

ROOT = Path("runs/continued")
WEIGHTS = ROOT / "epoch-1.pt"
PRIOR = Path("runs/pick1.json")
PLAN = dict(
    six.PLAN,
    producer="57658357ca98aef4ea914a8a8142b8c40aad20cd",
    receipt="550b801c23904d917db57469399370b68eb59d97f11be291e63e96f8582b24f2",
    parent_picker="fe847709309405886158fc25fbe1b1be1308e36f9158a689d23105552c070cb0",
    diagnostic="Also report matched comparison to #249. The original #203 gate governs.",
)


def parent():
    if six.sha256(PRIOR) != PLAN["parent_picker"]:
        raise ValueError("changed parent picker")
    return json.loads(PRIOR.read_bytes())


def validate_dev(roles, games):
    seeds = set(map(int, games))
    if (
        seeds != {s for name, s in roles["dev"] if name == "greedy-1"}
        or any(s in seeds for _, s in roles["train"])
        or any(s % 20 != 19 for s in seeds)
    ):
        raise ValueError("changed DEV or train overlap")


def check(control, cfg):
    old = six.verify(control, cfg)
    prior = parent()
    if (
        prior["identity"] != old
        or prior["config"] != cfg
        or prior["plan"] != six.PLAN
        or prior["summary"] != six.paired(control["games"], prior["games"], cfg)
    ):
        raise ValueError("changed control")
    path = ROOT / "DONE.json"
    if six.sha256(path) != PLAN["receipt"]:
        raise ValueError("unverified continuation")
    r = json.loads(path.read_bytes())
    digest = six.sha256(WEIGHTS)
    (epoch,) = r["epochs"]
    if (
        r["revision"] != dict(head=PLAN["producer"], dirty=False)
        or r["parent"] != old
        or not r["passed"]
        or r["backend"] != "cython"
        or r["device"] != "mps"
        or epoch["epoch"] != 1
        or epoch["sha256"] != digest
        or r["inputs"]["greedy-1"] != control["inputs"]["greedy-1"]
    ):
        raise ValueError("wrong model or cache")
    validate_dev(r["roles"], control["games"])
    return dict(parent=old, receipt=PLAN["receipt"], checkpoint=digest)


def compare(old, new, cfg):
    result = six.paired(old, new, cfg)
    result["vs_six"] = six.paired(parent()["games"], new, cfg)
    return result


if __name__ == "__main__":
    six.run(Path(sys.argv[1]), weights=WEIGHTS, check=check, plan=PLAN, compare=compare)
