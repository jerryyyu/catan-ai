import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from torch.nn import functional as F  # noqa: E402
from scripts import joint_tuned_critic as m  # noqa: E402
from scripts.joint_model import JointModel  # noqa: E402
from scripts.t13_policy_data import board_layout  # noqa: E402
from catan_ai.unified_graph_features import FEATURES, GLOBAL  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


def fixture():
    torch.manual_seed(172)
    parent = JointModel(board_layout(), width=64).eval()
    weights = {
        f"{k}.{name}": value + torch.randn_like(value) * 0.02
        for k, module in [
            ("linear", parent.value),
            ("tuned", parent.value),
            ("tail.linear1", parent.global_attention.linear1),
            ("tail.linear2", parent.global_attention.linear2),
            ("tail.norm2", parent.global_attention.norm2),
        ]
        for name, value in module.state_dict().items()
    }
    return parent, weights


@torch.inference_mode()
def parity(parent, weights, candidate):
    # Independent #365 training calculation on only the global token after norm1.
    peak = 0.0
    for n in (1, 7, 32):
        graph = torch.randn(n, GLOBAL + 1, FEATURES)
        history = torch.zeros(n, HISTORY, dtype=torch.long)
        history[1:, -12:] = 1
        cache = []
        hook = parent.global_attention.norm1.register_forward_hook(
            lambda _m, _i, o, cache=cache: cache.append(o[:, GLOBAL])
        )
        try:
            parent.encode(graph, history)
        finally:
            hook.remove()
        (x,) = cache

        def linear(name, z):
            return F.linear(z, weights[name + ".weight"], weights[name + ".bias"])

        y = x + linear("tail.linear2", F.relu(linear("tail.linear1", x)))
        z = F.layer_norm(y, (64,), weights["tail.norm2.weight"], weights["tail.norm2.bias"])
        expected = linear("tuned", z)
        actual = candidate.value(candidate.encode(graph, history)[:, GLOBAL])
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
        peak = max(peak, float((actual - expected).abs().max()))
    print("peak logit error", peak)


def test_private_binding():
    parent, w = fixture()
    snapshot = {k: v.clone() for k, v in parent.state_dict().items()}
    candidate = m.bind(parent, w)
    parity(parent, w, candidate)
    assert not hasattr(candidate, "policy_logits")
    assert all(torch.equal(snapshot[k], v) for k, v in parent.state_dict().items())
    assert all(p.requires_grad for p in parent.parameters())


def test_fail_closed(tmp_path):
    parent, w = fixture()
    for bad in [
        dict(w, extra=torch.zeros(1)),
        {**w, "tuned.bias": torch.full((4,), float("nan"))},
        {**w, "tail.linear2.weight": torch.zeros(1)},
    ]:
        with pytest.raises(ValueError, match="invalid"):
            m.bind(parent, bad)
    (tmp_path / "DONE.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="wrong selective"):
        m.load(tmp_path)


@pytest.mark.skipif(not os.getenv("TUNED_FIXTURE"), reason="requires local selective fit and full export")
def test_fit():
    from scripts import joint_polished as polished

    folder = Path(os.environ["TUNED_FIXTURE"])
    candidate = m.load(folder)
    parent = polished.field.load("runs/u500", polished.full.SPEC)
    parity(parent, torch.load(folder / "critics.pt", weights_only=True, map_location="cpu"), candidate)

    from dataclasses import replace
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.unified_graph_features import graph_features
    from catan_ai.unified_history import history_ids

    game = Game.new(list("abcd"), 172)
    for _ in range(40):
        if game.phase == "actions":
            break
        game.apply(game.current, game.legal_actions(game.current)[0])
    assert game.phase == "actions"
    seat = game.current
    view = replace(Observation.from_game(game, seat), setup_index=0)
    # The immediate handoff must use the actor's four-way probability.
    with torch.inference_mode():
        graph = torch.tensor([graph_features(view)], dtype=torch.float32)
        history = torch.tensor([history_ids(view.events, seat)])
        logits = candidate.value(candidate.encode(graph, history)[:, GLOBAL]).double()[0]
        expected = logits[0] - logits[1:].logsumexp(0)
        ((_, actual, _),) = polished.score(candidate, view, [[]], game, view.events)
    assert actual == pytest.approx(expected.item(), abs=1e-6)
