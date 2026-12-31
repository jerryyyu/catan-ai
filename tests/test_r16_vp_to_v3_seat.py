"""Offer probabilities on an encoder-v3 net score each seat's rows from that seat's own perspective."""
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
