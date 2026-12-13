from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts import joint_dense as d, joint_dense_inference as inf  # noqa: E402
from scripts.joint_cache import pack  # noqa: E402
from scripts.joint_inputs import BoardEncoder, joint_inputs  # noqa: E402
from scripts.joint_model import collate_joint  # noqa: E402
from scripts.joint_beam import model_scores  # noqa: E402


@pytest.fixture
def fit(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(307)
        model = d.JointModel(d.board_layout()).eval()
    weights = tmp_path / "epoch-1.pt"
    torch.save(dict(schema="joint-172-v1", width=64, state_dict=model.state_dict()), weights)
    panel = tmp_path / "dev.json"
    panel.write_text("{}")
    coverage = {}
    for i, name in enumerate(("t10", "t13", "t14", "milestone", "greedy", "public")):
        coverage[name] = {
            k: n // 6 + int(i < n % 6) for k, n in zip(("games", "rows", "policy"), d.EXPECTED, strict=True)
        }
    receipt = dict(
        revision=dict(head=inf.PRODUCER, dirty=False),
        parent=d.PARENT,
        coverage=coverage,
        config=d.CONFIG,
        steps=(d.EXPECTED[1] + 127) // 128,
        device="mps",
        backend="cython",
        checkpoint=d.sha256(weights),
        dev_sha256=d.sha256(panel),
        passed=False,
    )
    path = tmp_path / "DONE.json"
    path.write_text(json.dumps(receipt))
    return model, path


def views():
    game = Game.new(list("abcd"), 307)
    while game.phase.startswith("setup"):
        yield Observation.from_game(game, game.current)
        game.apply(game.current, game.legal_actions(game.current)[0])
    yield Observation.from_game(game, game.current)
    game.phase = "actions"
    game.rolled = 6
    game.players[game.current].resources = {r: 4 for r in RESOURCES}
    yield Observation.from_game(game, game.current)


@torch.inference_mode()
def test_cached_training_and_both_inference_paths(fit):
    ref, path = fit
    rng = torch.random.get_rng_state()
    model = inf.load_dense(path.parent, d.sha256(path))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    states = list(views())
    assert len(states) == 18 and states[-1].setup_index == 8
    encoder = BoardEncoder()
    rows = [(joint_inputs(v, encoder=encoder), dict(policy=0)) for v in states]
    decoded = d.unpack(pack(rows))
    batch = [row for row, _ in d.positions(decoded, Counter(), False)]
    training, _ = d.tensors(batch, "cpu")
    x, _ = collate_joint([(joint_inputs(v), {}) for v in states])
    original = x["graph"].clone()
    assert torch.equal(original[:16], training[0][:16])
    assert (original[16:, d.GLOBAL, 11] == 1).all() and (training[0][16:, d.GLOBAL, 11] == 0).all()
    for k, t in zip(("history", "actions", "legal_mask"), training[1:], strict=True):
        assert torch.equal(x[k], t)
    expected = ref(*training)
    idx = d.query_indices(x["actions"], x["legal_mask"])
    direct = model(**x)
    selected = d.forward(model, x["graph"], x["history"], x["actions"], x["legal_mask"], idx)
    for k in ("value", "belief", "placement_value", "policy"):
        torch.testing.assert_close(direct[k], expected[k], atol=0, rtol=0)
        torch.testing.assert_close(selected[k], expected[k], atol=2e-5, rtol=2e-5)
    assert torch.equal(direct["policy"].argmax(1), selected["policy"].argmax(1))
    assert torch.equal(model.encode(x["graph"], x["history"]), ref.encode(*training[:2]))
    assert torch.equal(x["graph"], original)
    v = states[-1]
    arena = replace(v, setup_index=0)
    assert model_scores(model, v, v.actions) == model_scores(ref, arena, arena.actions)
    assert model_scores(ref, v, v.actions) != model_scores(ref, arena, arena.actions)


@pytest.mark.parametrize("name", ["DONE.json", "epoch-1.pt", "dev.json"])
def test_reject_changed_artifact(fit, name):
    _, path = fit
    digest = d.sha256(path)
    (path.parent / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed dense artifact"):
        inf.load_dense(path.parent, digest)


def test_reject_partial_or_other_fit(fit):
    _, path = fit
    data = json.loads(path.read_bytes())
    for change in [dict(steps=1), dict(revision=dict(head="a" * 40, dirty=False)), dict(parent="other")]:
        path.write_text(json.dumps({**data, **change}))
        with pytest.raises(ValueError, match="unexpected dense fit"):
            inf.load_dense(path.parent, d.sha256(path))


@torch.inference_mode()
def test_all_phase_flags_agree_with_training(fit):
    ref, path = fit
    model = inf.load_dense(path.parent, d.sha256(path))
    view = list(views())[-1]
    batch, _ = collate_joint(
        [
            (joint_inputs(replace(view, phase=phase, setup_index=counter), candidates=()), {})
            for phase in (*d.PHASES, "finished")
            for counter in (0, 5, 8)
        ]
    )
    graph = batch["graph"]
    normalized = graph.clone()
    d.normalize(normalized.numpy())
    assert torch.equal(model.project(graph), ref.project(normalized))
    assert torch.equal(model.project(normalized), ref.project(normalized))


@torch.inference_mode()
def test_hidden_cards_do_not_change_dense_heads(fit):
    _, path = fit
    model = inf.load_dense(path.parent, d.sha256(path))
    game = Game.new(list("abcd"), 307)
    while game.phase.startswith("setup"):
        game.apply(game.current, game.legal_actions(game.current)[0])
    opponent = game.players[(game.current + 1) % 4]

    def predict(resource, card):
        opponent.resources = {r: 3 * int(r == resource) for r in RESOURCES}
        opponent.development = [(card, -1)]
        view = Observation.from_game(game, game.current)
        batch, _ = collate_joint([(joint_inputs(view), {})])
        assert not batch["graph"][0, d.GLOBAL - 3 : d.GLOBAL, 8:18].any()
        return model(**batch)

    a = predict(RESOURCES[0], "knight")
    b = predict(RESOURCES[-1], "victory_point")
    for k in a:
        assert torch.equal(a[k], b[k])
