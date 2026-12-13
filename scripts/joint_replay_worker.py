"""Isolated frozen Greedy teacher, fed only actor-filtered archived events."""

from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys


def extract(native, openhex, request, menus=None, wires=None):
    import numpy as np

    seats = {}
    rows = []
    try:
        for step in request["ends"]:
            c = step["color"]
            state = step["state"]
            if c not in seats:
                seats[c] = openhex.OpenHexSeat(native, step["id"], state, c)
            seat = seats[c]
            seat.feed(step["events"])
            # At an actual handoff all discards and any victimless robber move have resolved.
            for entry in seat.log.settle():
                seat._step(entry)
            game = seat.replay.game
            if (
                seat.over
                or seat.memory
                or seat.mismatches(state)
                or seat.seat != step["actor"]
                or game.num_players != 4
                or game.current_player_index != seat.seat
            ):
                raise ValueError("replay drift")
            space = native.action_space
            mask = np.zeros(int(space.size), dtype=np.float32)
            legal = list(game.playable_actions)
            if not any(a.action_type.name == "END_TURN" for a in legal):
                raise ValueError("handoff unavailable")
            for action in legal:
                index = int(space.index(game, action))
                if menus is not None and (not 0 <= index < len(mask) or mask[index]):
                    raise ValueError("invalid or duplicate policy index")
                mask[index] = 1.0
            if menus is not None:
                menu = []
                translations = {}
                for i in np.flatnonzero(mask):
                    action = space.decode(game, int(i))
                    if space.index(game, action) != i or action not in legal:
                        raise ValueError("policy index drift")
                    menu.append((int(i), action.action_type.name))
                    if wires is not None and action.action_type.name in ("BUILD_ROAD", "MARITIME_TRADE"):
                        (wire,) = seat._translate(game, action).actions
                        translations[int(i)] = wire
                if wires is not None:
                    wires.append(translations)
                menus.append(menu)
            row = native.encode(game, seat.seat).copy()
            row[-len(mask) :] = mask
            rows.append(row)
        return np.stack(rows)
    finally:
        for seat in seats.values():
            seat.close()


def main(spec, core, variant, overlay):
    if variant != "openhex-v2":
        raise ValueError("requires stock v2")
    root = Path(overlay).resolve()
    sys.path[:0] = [str(root / "native"), str(root / "upstream"), str(Path(__file__).resolve().parents[1])]
    from tools.openhex.catanrl_worker import check_compatibility, check_v2_rules

    check_compatibility(core)
    check_v2_rules()
    import torch
    from catanrl.bridge import openhex
    from catanrl.search.evaluator import BatchEvaluator

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    native, label = openhex.native_for(spec, device="cpu")
    evaluator = BatchEvaluator(native.model, device="cpu", heads="both", mode="strict")
    for line in sys.stdin:
        cmd = json.loads(line)
        if cmd["op"] == "probe":
            result = label
        elif cmd["op"] in ("replay", "handoff_policy", "branches"):
            menus = [] if cmd["op"] != "replay" else None
            wires = [] if cmd["op"] == "branches" else None
            rows = extract(native, openhex, cmd, menus, wires)
            logits, values = evaluator(rows)
            result = [
                dict(digest=sha256(row.tobytes()).hexdigest(), values=v.tolist())
                for row, v in zip(rows, values, strict=True)
            ]
            if menus is not None:
                for response, menu, scores in zip(result, menus, logits, strict=True):
                    response["menu"] = [[i, k, float(scores[i])] for i, k in menu]
            if wires is not None:
                for response, translations in zip(result, wires, strict=True):
                    top = max(response["menu"], key=lambda item: item[2])
                    response["wire"] = translations.get(top[0])
        else:
            raise ValueError("unknown operation")
        print(json.dumps(dict(result=result), allow_nan=False), file=wire, flush=True)


if __name__ == "__main__":
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        main(*sys.argv[1:])
