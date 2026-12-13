import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import joint_mixed_inputs as m  # noqa: E402


jobs = m.targets.pilot.t.schedule()
cases = [(k, v) for k, v in jobs.items() if v[0] in (15840000, 15840032, 15840040, 15840048, 15840056)]
assert len(cases) == 20 and len({(r, p) for _, (_, r, p) in cases}) == 20


@pytest.mark.skipif(not (ROOT.parent / "capture/runs/train1/DONE.json").is_file(), reason="local #358 TRAIN archive")
@pytest.mark.parametrize("name,job", cases)
def test_live_vs_teacher(name, job):
    seed, r, pattern = job
    folder = ROOT.parent / "capture/runs/train1"
    t = m.targets.pilot.t
    files = t.pinned(folder / "DONE.json", m.targets.pilot.QUAL)["files"]
    torch = pytest.importorskip("torch")
    from catan_ai.hybrid_serving import PRIMARY, resolve
    from scripts.joint_events import reader
    from scripts.joint_inputs import joint_inputs
    from tools.openhex.client import LocalTable
    from tools.openhex.decide import openhex_allowed
    from tools.openhex.state import reconstruct

    t = m.targets.pilot.t
    record = t.pinned(folder / name, files[name])
    steps = t.command(record, seed, r, pattern)["ends"]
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
    table = LocalTable(seed)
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
    assert len(actual) == len(pred) == len(record["ends"])
    expected = torch.stack(actual)
    print(name, pattern, len(actual), "max value error", float((pred - expected).abs().max()))
    torch.testing.assert_close(pred, expected, rtol=0, atol=1e-5)
