"""Opt-in offline R19 offer scoring. Use on one private game seat, never a recording net.

Only the actor's gain decides which recipient scores can affect the ranking.
Qualify retained bytes on each NumPy/BLAS build before timing without checks.
"""
from time import perf_counter

import numpy as np

from scripts.value_heuristics_r16 import TO_MARGIN, probs
from scripts.value_swap_seat import _v3
from scripts.vpto_perf_prod_dense import _encode
from scripts.vpto_perf_prod_norm import normalized_value
from scripts.vpto_perf_v3 import _sigmoid, candidates, offer_batches, ranked


def _selected(model, rows, ids):
    """Return only selected recipient logits, including the baseline at index zero."""
    if len(ids) == len(rows):
        return model.logits(rows)
    # Keep original projection and head shapes. Changing either can switch
    # BLAS kernels. No attention or normalization crosses the batch axis.
    x = model.standardize(rows)
    h = np.concatenate([model._lin(x[:, model.tidx], 'tile'), model._lin(x[:, model.pidx], 'player'),
                        model._lin(x[:, model.gidx], 'glob')[:, None]], axis=1)
    h += model.embed
    last = _encode(model, h[ids], compact=True)
    full = np.zeros((len(x), last.shape[1]), dtype=last.dtype)
    full[ids] = last
    return model._lin(model._ln(full, 'norm'), 'head')[ids, 0]


def _recipient(model, rows, ids, reference):
    values = _selected(model, rows, ids)
    if reference is not None and values.tobytes() != reference.logits(rows)[ids].tobytes():
        raise ArithmeticError('recipient logits differ')
    return values


def _winners(cands, gains, recipient_gains):
    # Even a losing first encounter establishes the stable tie order for
    # this give/get pair. Equal gains retain the earlier legal recipient.
    best = {}
    for (give, get, rec), gain, other in zip(cands, gains, recipient_gains, strict=True):
        key = tuple(sorted((r.value, n) for r, n in give.items())), get.value
        prev = best.setdefault(key, None)
        if gain > TO_MARGIN and other <= gain and (prev is None or gain > prev[0]):
            best[key] = (gain, dict(type='offer_trade', recipient=rec,
                                    give={r.value: n for r, n in give.items()}, receive={get.value: 1}))
    return sorted((v for v in best.values() if v is not None), key=lambda v: -v[0])


def _score(planner, view, seat, model, verify):
    net = planner.net
    world = planner._world(view)
    cands = candidates(planner, world, seat)
    if not cands:
        probs(planner, [(world, seat)])
        return []

    def extend(s, rows):
        with net.seat_rows(s):
            return net.rows(rows)

    actor, *others = offer_batches(world, seat, cands, extend)
    us = [_sigmoid(float(x)) for x in model.logits(actor[1])]
    gains = [p - us[0] for p in us[1:]]
    theirs = [None] * len(cands)
    for recipient, rows in others:
        members = [i for i, c in enumerate(cands) if c[2] == recipient]
        keep = [j for j, i in enumerate(members, 1) if gains[i] > TO_MARGIN]
        if not keep:
            continue
        ids = [0, *keep]
        values = _recipient(model, rows, ids, net.inner if verify else None)
        base = _sigmoid(float(values[0]))
        for j, value in zip(keep, values[1:], strict=True):
            theirs[members[j - 1]] = _sigmoid(float(value)) - base
    return _winners(cands, gains, theirs)


def install_sparse(planner, *, verify=True, prebuilt=None):
    """Install before binding a fresh float64 v3 TO planner with immutable weights.

    Uses a private normalized model for offers, outside any planner memo.
    Does not implement the full recipient-logit interface for training labels.
    """
    net = planner.net
    if (planner.VH != 'to' or type(net) is not _v3().V3ServingNet or net.view is not None
            or 'ranked_offers' in vars(planner)):
        raise ValueError('expected an unbound v3 TO planner')
    inner = net.inner
    model = normalized_value(inner, verify=verify, prebuilt=prebuilt)

    def score(view, seat):
        if (planner.net is not net or net.inner is not inner or planner.VH != 'to'
                or net.view is not view or view.seat != seat):
            raise ValueError('changed model, policy or actor')
        start = perf_counter()
        offers = _score(planner, view, seat, model, verify)
        if verify and offers != ranked(planner, view, seat):
            raise ArithmeticError('offer ranking differs')
        stats = planner._vh_state()
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (perf_counter() - start))
        return offers

    planner.ranked_offers = score
    return score
