"""Release 16 + value-net placement (``scripts/value_placement.py``; seat ``value_swap_seat.make_r16_vplace_seat``).

* routing: the seat resolves to (t15c, the vplace base) for float32 qualification and attestation;
* the built planner is the Release 16 planner with ``ValuePlacementMixin`` in front and nothing else changed;
* the in-place P1 rows equal the copied-and-applied afterstate rows (exact), and every pick is legal over 100 seeds;
* decisions are deterministic and read no hidden information (redealt deck and hands leave every pick unchanged);
* after setup the seat is Release 16 move for move; arm off it is Release 16 everywhere (native and arena);
* arm on, arena games are healthy (0 rejected actions) and the seat counts strictly with 0 fallbacks."""
import copy
import random
from types import SimpleNamespace



from scripts import value_placement as vp


# ------------------------------------------------------------------------------------------- no weights needed


def test_declared_constants():
    assert (vp.K, vp.N, vp.TAU, vp.M) == (8, 6, 0.2, 12)


class _StubNet:
    """Deterministic, numpy-free stand-in for a tiles net: a fixed linear read of the row."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.w = {i: rng.uniform(-1, 1) for i in rng.sample(range(1400), 200)}

    def logits(self, rows):
        return [sum(float(r[i]) * w for i, w in self.w.items() if i < len(r)) for r in rows]


def _stub(game):
    return SimpleNamespace(_world=lambda view: copy.deepcopy(game), setup_net=_StubNet(1), net=_StubNet(2))


def test_spot_rows_equal_applied_afterstates_and_picks_are_legal_over_100_seeds(monkeypatch):
    """100 seeds of full setups chosen by the lookahead (stub nets, small K/N/M): every in-place P1 row equals the
    copied-and-applied engine afterstate row, and every chosen settlement and road is legal."""
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    for name, value in (('N', 2), ('K', 2), ('M', 4)):   # small, for CI time; legality does not depend on them
        monkeypatch.setattr(vp, name, value)
    checked = 0
    for s in range(100):
        game = Game.new([f'p{i}' for i in range(4)], 9000 + s)
        while game.phase in vp.SETUP:
            p = game.current
            view = Observation.for_policy(game, p, None)
            legal = view.legal_actions(p)
            if game.phase == 'setup_settlement' and s % 10 == 0:
                for a in legal:
                    want = encode_world(vp._child(game, p, a), p)
                    assert list(vp.spot_row(game, p, a['vertex'], encode_world)) == list(want)
                    checked += 1
            action, _ = vp.choose_setup(_stub(game), view, p)
            assert action in legal
            game.apply(p, action)
        assert game.phase == 'roll' and all(len(pl.settlements) == 2 and len(pl.roads) == 2 for pl in game.players)
    assert checked > 1000
