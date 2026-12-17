"""Offline counted R19 replay only. Install on a fresh, private planner per game seat."""
from time import perf_counter
from types import SimpleNamespace

from scripts.value_heuristics_r16 import probs
from scripts.value_swap_seat import _v3
from scripts.vpto_perf_v3 import candidates, ranked


def install_offers(planner):
    """Use the merged v3 templates without changing stock model calls or the serving net.

    Call after any private model substitutions and before binding a decision.
    The returned callback captures this seat only. No factory or class is modified.
    """
    net = planner.net
    if (planner.VH != 'to' or type(net) is not _v3().V3ServingNet
            or net.view is not None or net.dtype_name != 'float64'
            or net.inner.dtype_name != 'float64' or net._native_engine is not None
            or 'ranked_offers' in vars(planner)):
        raise ValueError('expected a fresh float64 NumPy v3 TO seat')

    def ranked_offers(view, seat):
        if planner.net is not net or planner.VH != 'to' or view.seat != seat or net.view is not view:
            raise ValueError('changed model, policy or actor')
        stats = planner._vh_state()
        start = perf_counter()
        world = planner._world(view)
        # Reuse the counted projection. Only re-enumerate shapes when the
        # returned list is empty, which can also mean all offers lost on margin.
        projection = SimpleNamespace(net=net, _world=lambda _: world, _gives=planner._gives)
        offers = ranked(projection, view, seat)
        if not offers and not candidates(planner, world, seat):
            # Stock to_ranked evaluates the actor even without recipients.
            probs(planner, [(world, seat)])
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (perf_counter() - start))
        return offers

    planner.ranked_offers = ranked_offers
    return ranked_offers
