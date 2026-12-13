import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import joint_mixed_inputs as m  # noqa: E402


def test_order():
    with pytest.raises(ValueError, match="actor order"):
        m.inputs([dict(actor=2, color="a", state=dict(turnOrder=list("abcd")))])
    with pytest.raises(ValueError, match="no handoffs"):
        m.inputs([])


def test_loss():
    torch = pytest.importorskip("torch")
    x = torch.tensor([[1.0, 2.0], [2.0, 3.0]])
    a, b = [torch.nn.Linear(2, 4) for _ in range(2)]
    y = torch.tensor([1, 3])
    hard = torch.nn.functional.one_hot(y, 4).float()
    soft = 0.75 * hard + 0.25 / 4
    left, right = m.paired_losses((a, b), x, (hard, soft))
    torch.testing.assert_close(left, torch.nn.functional.cross_entropy(a(x), y))
    torch.testing.assert_close(right, -(soft * b(x).log_softmax(1)).sum(1).mean())
    left.backward()
    assert a.weight.grad is not None and b.weight.grad is None
    right.backward()
    assert b.weight.grad is not None
    with pytest.raises(ValueError, match="frozen"):
        m.paired_losses((a, b), x.requires_grad_(), (hard, soft))


@pytest.mark.skipif(not Path("runs/mix0210.json").exists(), reason="local TRAIN fixture")
def test_live_vs_teacher():
    torch = pytest.importorskip("torch")
    from catan_ai.hybrid_serving import PRIMARY, resolve
    from scripts.joint_events import reader
    from scripts.joint_inputs import joint_inputs
    from tools.openhex.client import LocalTable
    from tools.openhex.decide import openhex_allowed
    from tools.openhex.state import reconstruct

    t = m.targets.pilot.t
    record = t.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    steps = t.command(record, 11608192, 3, "HGHG")["ends"]
    graph, history = m.inputs(steps)
    from copy import deepcopy

    poisoned = deepcopy(steps)
    for step in poisoned:
        for player in step["state"]["players"]:
            if player["color"] != step["color"]:
                player.update(hand={"brick": 99}, devCards=["knight"] * 10)
    g, h = m.inputs(poisoned)
    np.testing.assert_array_equal(graph, g)
    np.testing.assert_array_equal(history, h)
    table = LocalTable(11608192)
    clients = {c: table.client(c) for c in table.colors}
    readers = {c: reader(client, c, dice=True) for c, client in clients.items()}
    _, model, _ = resolve(PRIMARY)
    features = m.frozen_features(model, graph, history)
    pred = model.value(features).softmax(-1).detach()
    actual = []
    with torch.no_grad():
        for index, (c, action) in enumerate(record["log"]):
            if action["type"] == "endTurn":
                i = len(actual)
                assert record["ends"][i] == [index, table.colors.index(c)]
                client = clients[c]
                game, obs, ctx = reconstruct(
                    client.get_state(c)["state"], c, client.get_board(c)["board"], decision="actions"
                )
                live = replace(obs, actions=openhex_allowed(obs, ctx, game), events=readers[c]()[1])
                x = joint_inputs(live)
                np.testing.assert_array_equal(graph[i], np.asarray(x["graph"], dtype=np.float32))
                np.testing.assert_array_equal(history[i], x["history"])
                tokens = model.encode(torch.tensor([x["graph"]], dtype=torch.float32), torch.tensor([x["history"]]))
                actual.append(model.value(tokens[0, m.GLOBAL]).softmax(-1))
            assert table.submit(c, action)["success"]
    assert len(actual) == len(pred) == 63
    expected = torch.stack(actual)
    print("max value error", float((pred - expected).abs().max()))
    torch.testing.assert_close(pred, expected, rtol=0, atol=1e-5)


def test_reject_actor_mismatch(monkeypatch, tmp_path):
    pilot = m.targets.pilot
    paired = {(123, 0): (np.array([[10, 2]]), None, None)}
    monkeypatch.setattr(m.targets, "training_shard", lambda *args: paired)
    monkeypatch.setattr(pilot.t, "pinned", lambda path, pin: dict(shards={"shard-00": "digest"}, ends=[[10, 2]]))
    monkeypatch.setattr(pilot, "manifest", lambda *args: {"123-0.json": dict(sha256="pin", pattern="HGGG")})
    monkeypatch.setattr(pilot.t, "command", lambda *args: dict(ends=[dict(actor=3)]))
    with pytest.raises(ValueError, match="misaligned training rows"):
        list(m.training_games(tmp_path, tmp_path, "capture", "labels", "stock", None, 0))
