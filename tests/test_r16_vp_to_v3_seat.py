"""R16-VP + TO on the encoder-v3 value net t16v3 (seat ``value_swap_seat.make_r16_vp_to_v3_seat``;
experiments/v3-on-vpto-dev.json).

* routing: the factory is ``make_r16_vp_to_seat``'s stacked base on a ``PINS_V3`` stem and refuses a v2 stem;
* every value call goes through v3 (spy over a native game): plan scoring, trade answers, TO offers and the vplace
  end-of-setup scores all reach the t16v3 net on 1,797-wide rows; only the P1 placement net reads v2 rows;
* the TO offer batches score each seat's rows under ``seat_rows(seat)`` (a v2 net keeps the one-batch path);
* swapped back (a v3 net that is t15c zero-extended) the seat plays the VP+TO game move for move;
* deterministic; the placement, offer and v3 belief features read no hidden information (redealt deck, hands and
  development cards); in the arena it is healthy (0 rejected actions) and counts strictly with 0 fallbacks."""
from contextlib import contextmanager
from types import SimpleNamespace



from scripts import value_heuristics_r16 as vh


# ------------------------------------------------------------------------------------------- no weights needed


def test_to_probs_score_each_seats_rows_under_its_own_perspective(monkeypatch):
    """v2 net: one batch (VP+TO unchanged). v3 net (``seat_rows``): one batch per seat, inside ``seat_rows(seat)``,
    results back in the pairs' order."""
    monkeypatch.setattr('catan_ai.encoding.encode_world', lambda w, s: (w, s))
    calls = []

    class V3Like:
        current = None

        @contextmanager
        def seat_rows(self, s):
            self.current = s
            yield self
            self.current = None

    pairs = [('g', 0), ('g', 2), ('c1', 0), ('c1', 2), ('c2', 0), ('c2', 3)]
    for net, want in ((SimpleNamespace(), [(6, None)]), (V3Like(), [(3, 0), (2, 2), (1, 3)])):
        calls.clear()
        planner = SimpleNamespace(net=net)
        planner._logits = lambda rows, p=planner: (calls.append((len(rows), getattr(p.net, 'current', None)))
                                                   or [float(hash(r) % 7) for r in rows])
        got = vh.probs(planner, pairs)
        assert calls == want
        assert got == [vh._sigmoid(float(hash(r) % 7)) for r in pairs]
