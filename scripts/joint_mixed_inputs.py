"""Mixed-pilot value training from the actor-filtered stream, one row per actual handoff."""

import numpy as np

from catan_ai.unified_graph_features import GLOBAL
from scripts import joint_mixed_targets as targets
from scripts.joint_events import PublicHistory
from scripts.joint_inputs import BoardEncoder
from tools.openhex.state import reconstruct


def inputs(steps):
    """Accept only the filtered steps sent to the independent teacher."""
    encoder = BoardEncoder()
    streams = {}
    graphs = []
    histories = []
    order = None
    for step in steps:
        c, state = step["color"], step["state"]
        if order is None:
            order = tuple(state["turnOrder"])
        if tuple(state["turnOrder"]) != order or order.index(c) != step["actor"]:
            raise ValueError("actor order")
        if c not in streams:
            board = {k: state["board"][k] for k in ("tiles", "ports")}
            streams[c] = (board, PublicHistory(order, board, dice=True))
        board, stream = streams[c]
        events = stream.update(step["events"])
        _, obs, _ = reconstruct(state, c, board, decision="actions")
        if obs.seat != step["actor"] or obs.phase != "actions" or not any(a["type"] == "end_turn" for a in obs.actions):
            raise ValueError("invalid handoff")
        graphs.append(encoder.graph(obs))
        histories.append(encoder.history(events, obs.seat))
    if not graphs:
        raise ValueError("no handoffs")
    return np.stack(graphs), np.asarray(histories, dtype=np.int64)


def training_games(folder, labels, capture_pin, label_pin, control_pin, receipt, index):
    """Reopen by pinned digest. No teacher values, winners or unfiltered logs enter inputs()."""
    pilot = targets.pilot
    paired = targets.training_shard(folder, labels, capture_pin, label_pin, control_pin, receipt, index)
    key = f"shard-{index:02d}"
    digest = pilot.t.pinned(folder / "DONE.json", capture_pin)["shards"][key]
    files = pilot.manifest(folder / key, index, digest)
    for (seed, r), (ends, hard, soft) in paired.items():
        name = f"{seed}-{r}.json"
        meta = files[name]
        record = pilot.t.pinned(folder / key / name, meta["sha256"])
        steps = pilot.t.command(record, seed, r, meta["pattern"])["ends"]
        if record["ends"] != ends.tolist() or [s["actor"] for s in steps] != ends[:, 1].tolist():
            raise ValueError("misaligned training rows")
        yield (seed, r), inputs(steps), (hard, soft)


def frozen_features(model, graph, history):
    """Encode once for both arms. Keep ordinary detached tensors usable in autograd."""
    import torch

    if model.training or not len(graph) or len(graph) != len(history):
        raise ValueError("invalid frozen batch")
    device = next(model.parameters()).device
    with torch.no_grad():
        tokens = model.encode(torch.as_tensor(graph, device=device), torch.as_tensor(history, device=device))
        return tokens[:, GLOBAL].contiguous()


def paired_losses(heads, features, labels):
    """Mean per handoff for both arms. joint_losses counts individual nonmasked class indices."""
    import torch
    from torch.nn.functional import cross_entropy

    if len(heads) != 2 or len(labels) != 2 or heads[0] is heads[1] or features.requires_grad:
        raise ValueError("require two readouts on frozen features")
    losses = []
    for head, y in zip(heads, labels, strict=True):
        target = torch.as_tensor(y, dtype=torch.float32, device=features.device)
        if target.shape != (len(features), 4) or target.requires_grad or not len(features):
            raise ValueError("invalid targets")
        losses.append(cross_entropy(head(features), target))
    return tuple(losses)
