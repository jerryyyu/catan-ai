import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_stop_score as m  # noqa: E402


CONTROL_PIN = "c0c71fb241ba2c17db9a3c3e998ea53d3f6920da6c70a5e1a50551a907917432"


def test_identity_and_mass():
    x = torch.zeros(2, m.fit.GLOBAL + 1, m.fit.FEATURES)
    x[:, m.fit.GLOBAL, 9] = 0.4
    h = torch.zeros(2, m.fit.HISTORY, dtype=torch.long)
    w = torch.eye(2)
    v = torch.zeros(2)
    m.validate(x, h, w, v, 40)
    for node, col in ((m.fit.GLOBAL - 1, 8), (m.fit.GLOBAL - 3, 17), (m.fit.GLOBAL, 11)):
        unsafe = x.clone()
        unsafe[0, node, col] = 1.0
        with pytest.raises(ValueError):
            m.validate(unsafe, h, w, v, 40)
    with pytest.raises(ValueError):
        m.validate(x, h, w * 0.5, v, 40)
    with pytest.raises(ValueError):
        m.validate(x, h, w, v, 41)


def test_direction_and_ties():
    rows = [dict(seed=m.s.FIRST + i, labels=[0, 1], parent=[0.4, 0.4], control=[0.1, 0.2]) for i in range(128)]
    result = m.report(rows, "control", "parent")
    assert result["baseline"] == dict(stops=0, ties=128)
    assert result["pilot"] == dict(stops=128, ties=0)
    assert result["win_delta"]["ci95"] == [1, 1] and result["stop_delta"]["mean"] == 1


def test_labels_absent(monkeypatch):
    def inspect(model, batch):
        [(game, [pair])] = batch
        assert game == dict(seed=1, rows=[dict(kind="road")])
        assert pair[-1].tolist() == [0, 0]

    monkeypatch.setattr(m.s, "score_batch", inspect)
    m.score(
        None, [(dict(seed=1, winner=1, rows=[dict(kind="road", labels=[1, 1], outcome=[0.1, 0.2])]), [(1, 2, 3, 4)])]
    )


@pytest.mark.skipif("STOP_CONTROL" not in os.environ, reason="sealed control and #405 fixture required")
def test_control_and_original():
    folder = Path(os.environ["STOP_CONTROL"])
    cached = m.fit.full.field.load("runs/u500", m.fit.full.SPEC)
    before = cached.value.weight.detach().clone()
    parent, original = m.baselines()
    assert torch.equal(before, cached.value.weight)
    assert torch.equal(before, parent.value.weight)
    assert not torch.equal(before, original.value.weight)
    assert parent.value.weight.data_ptr() != original.value.weight.data_ptr()
    control = m.pilot("control", folder, CONTROL_PIN, parent)
    with pytest.raises(ValueError):
        m.pilot("shuffle", folder, CONTROL_PIN, parent)
    _, games = m.replay.reference(Path(os.environ["STOP_REFERENCE"]))
    seeds = range(m.s.FIRST, m.s.FIRST + 32)
    with m.s.ProcessPoolExecutor(2, mp_context=m.s.multiprocessing.get_context("spawn")) as pool:
        batch = [
            (games[k], m.replay.align(games[k], result)[1])
            for k, result in zip(seeds, pool.map(m.replay.replay, seeds), strict=True)
        ]
    raw = []
    for game, pairs in batch:
        for r, pair in zip(game["rows"], pairs, strict=True):
            m.validate(*(torch.from_numpy(a) for a in pair[:4]), r["turn"])
        raw.append((game, [pair[:4] for pair in pairs]))
    expected = [row for k in seeds for row in games[k]["rows"]]
    m.replay.check_scores(expected, m.score(original, raw))
    assert len(m.score(control, raw)) == len(expected) > 0


@pytest.mark.skipif("STOP_CONTROL" not in os.environ, reason="requires bound Tiles and both stop-panel checkpoints")
@pytest.mark.parametrize("points,opening", [(8, "direct"), (8, "trade"), (8, "city"), (9, "direct"), (9, "trade")])
def test_draw_oracle(points, opening):
    """Compare projected probabilities with exact enumeration on cloned engine states."""
    from dataclasses import replace
    from catan_ai.encoding import encode_world
    from catan_ai.purchase_scoring import _sigmoid

    c = m.s.c
    t = c.targets
    g = c.base.Game.new(list("abcd"), 172)
    g.current, g.phase, g.turn, g.setup_index, g.rolled = 2, "actions", 62, 8, 5
    me = g.players[2]
    me.cities = {0, 12, 28}
    me.settlements = {50, 40} if points == 9 else {50}
    me.development = [("victory_point", 12)]
    g.deck.remove("victory_point")
    me.resources = dict.fromkeys(me.resources, 4)
    assert me.points == points
    prefix = []
    if opening == "trade":
        prefix = [next(a for a in g.legal_actions(2) if a["type"] == "bank_trade" and a["give"] == "brick")]
    if opening == "city":
        prefix = [next(a for a in g.legal_actions(2) if a["type"] == "build_city")]

    c.base.select_parameter_checkpoint()
    with c.base.use_tiles_dtype("float32"):
        bot = m.s.ref.Probe(172, use_polish=False)
    assert c.base.float32_identity(bot) == c.base.PRECISION and not bot.load_error
    view = c.base.Observation.from_game(g, 2)
    plan = prefix + [{"type": "buy_development"}]
    parent, original = m.baselines()
    control = m.pilot("control", Path(os.environ["STOP_CONTROL"]), CONTROL_PIN, parent)
    assert len(g.deck) == 24
    x = t.inputs(view, bot, plan, [])
    m.validate(x.graph, x.history, x.weights, x.wins, g.turn)
    assert x.wins.tolist() == pytest.approx([4 / 24 if points == 9 or opening == "city" else 0, 0])
    # Enumerate every physical draw. Only this oracle reads the true deck.
    variant = []
    for i in range(len(g.deck)):
        child = g.clone(copy_rng=True, copy_events=True)
        child.deck[i], child.deck[-1] = child.deck[-1], child.deck[i]
        for a in plan:
            child.apply(2, a)
        if child.winner is not None:
            assert child.winner == 2 and (points == 9 or opening == "city") and g.deck[i] == "victory_point"
            continue
        actual = replace(c.base.Observation.from_game(child, 2), setup_index=0)
        graph = torch.tensor(t.graph_features(actual), dtype=torch.float32)
        history = torch.tensor(t.history_ids(actual.events, 2))
        eq = (x.graph == graph).flatten(1).all(1) & (x.history == history).all(1) & (x.weights[0] > 0)
        assert eq.sum() == 1, (g.deck[i], (x.graph != graph).flatten(1).sum(1))
        variant.append((graph, history, encode_world(child, 2)))
    won = 24 - len(variant)
    assert won == (4 if points == 9 or opening == "city" else 0)
    tiles = bot._score_sequences(view, 2, [plan, []], bot._world(view))
    expected = (won + sum(_sigmoid(z) for z in bot._logits([a[2] for a in variant]))) / 24
    assert _sigmoid(tiles[0][1]) == pytest.approx(expected, abs=1e-6)
    for model in (parent, original, control):
        graph = torch.stack([a[0] for a in variant])
        hist = torch.stack([a[1] for a in variant])
        logits = model.value(model.encode(graph, hist)[:, m.fit.GLOBAL])
        expected = (won + logits.double().softmax(1)[:, 0].sum().item()) / 24
        raw = [
            (
                dict(seed=172, rows=[dict(kind="stop")]),
                [tuple(a.numpy() for a in [x.graph, x.history, x.weights, x.wins])],
            )
        ]
        assert m.score(model, raw)[0]["outcome"][0] == pytest.approx(expected, abs=1e-6)
    if points == 9:
        city = next(a for a in view.actions if a["type"] == "build_city")
        rows = bot._score_sequences(view, 2, [[city], plan, []], bot._world(view))
        assert rows[0][1] == float("inf") and c.select(rows, 2, "stop") is None
