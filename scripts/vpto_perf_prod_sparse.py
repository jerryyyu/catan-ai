"""Opt-in offline R19 offer scoring. Use on one private game seat, never a recording net.

Only the actor's gain decides which recipient scores can affect the ranking.
Qualify retained bytes on each NumPy/BLAS build before timing without checks.
"""
from collections import OrderedDict
import pickle
from time import perf_counter

import numpy as np

from catan_ai import encoding as enc
from scripts.value_heuristics_r16 import TO_MARGIN, probs
from scripts.value_swap_seat import _v3
from scripts.vpto_perf_prod_dense import _encode
from scripts.vpto_perf_prod_norm import normalized_value
from scripts.vpto_perf_v3 import _expand_offers, _sigmoid, candidates, offer_batches, ranked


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


class _MenuMemo:
    """Eight exact batches for one immutable model, one game and one seat.

    Keep the entire input, including unselected rows and observer context.
    Selection is a second key because the actor margin can change independently.
    At most 8 * 128 * 1797 * 8 bytes of key data. Never cache a view or world.
    """

    def __init__(self, model):
        self.model = model
        self.entries = OrderedDict()

    def __call__(self, rows, ids):
        if (type(rows) is not np.ndarray or rows.dtype != np.float64 or rows.ndim != 2
                or rows.shape[1] != 1797 or not 0 < len(rows) <= 128
                or not rows.flags.c_contiguous or not rows.flags.aligned):
            return _selected(self.model, rows, ids)
        key = (rows.tobytes(), tuple(ids))
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key].copy()
        values = _selected(self.model, rows, ids)
        if len(self.entries) == 8:
            self.entries.popitem(last=False)
        self.entries[key] = values.copy()
        return values


def _recipient(model, rows, ids, reference, memo=None):
    values = _selected(model, rows, ids) if memo is None else memo(rows, ids)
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


def _copy_offers(offers):
    return [(gain, dict(action, give=action['give'].copy(), receive=action['receive'].copy()))
            for gain, action in offers]


def _ranking_key(seat, templates, world, cands):
    # The template covers each perspective's unchanged v3 inputs. _patch
    # also reads the original counted hands (including summation order).
    # Use exact bytes, never rounded template hands or a digest alone.
    # No deserialization. This key never leaves the private game seat.
    features = []
    for s, t in templates.items():
        if t.shape != (1, 1797) or t.dtype != np.float64:
            raise ValueError('unexpected v3 template')
        features.append((s, t.tobytes()))
    return seat, tuple(features), pickle.dumps(([p.resources for p in world.players], cands), protocol=5)


def _score(planner, view, seat, model, verify, memo, defer=False, rankings=None):
    net = planner.net
    world = planner._world(view)
    cands = candidates(planner, world, seat)
    if not cands:
        probs(planner, [(world, seat)])
        return []

    def extend(s, rows):
        with net.seat_rows(s):
            return net.rows(rows)

    if rankings is not None and len(cands) < 128:
        seats = [seat, *sorted({c[2] for c in cands})]
        if len(world.players) != 4 or seat in seats[1:]:
            raise ValueError('expected four seats and distinct trade partners')
        templates = {s: extend(s, [enc.encode_world(world, s)]) for s in seats}
        key = _ranking_key(seat, templates, world, cands)
        if key in rankings:
            rankings.move_to_end(key)
            return _copy_offers(rankings[key])
        actor, *others = _expand_offers(world, seat, cands, seats, templates.__getitem__)
    else:
        rankings = None
        actor, *others = offer_batches(world, seat, cands, extend, perspectives={seat} if defer else None)
    actor_rows = actor[1]
    if memo is None:
        logits = model.logits(actor_rows)
    else:
        logits = memo(actor_rows, range(len(actor_rows)))
        if verify and logits.tobytes() != net.inner.logits(actor_rows).tobytes():
            raise ArithmeticError('actor logits differ')
    us = [_sigmoid(float(x)) for x in logits]
    gains = [p - us[0] for p in us[1:]]
    if defer:
        # Never shrink the candidate list. Even unused rows affect the BLAS
        # shape and memo key for a recipient with at least one surviving gain.
        needed = {c[2] for c, gain in zip(cands, gains, strict=True) if gain > TO_MARGIN}
        if needed:
            others = offer_batches(world, seat, cands, extend, perspectives=needed)
    theirs = [None] * len(cands)
    for recipient, rows in others:
        members = [i for i, c in enumerate(cands) if c[2] == recipient]
        keep = [j for j, i in enumerate(members, 1) if gains[i] > TO_MARGIN]
        if not keep:
            continue
        ids = [0, *keep]
        values = _recipient(model, rows, ids, net.inner if verify else None, memo)
        base = _sigmoid(float(values[0]))
        for j, value in zip(keep, values[1:], strict=True):
            theirs[members[j - 1]] = _sigmoid(float(value)) - base
    winners = _winners(cands, gains, theirs)
    if rankings is not None:
        if len(rankings) == 8:
            rankings.popitem(last=False)
        rankings[key] = _copy_offers(winners)
    return winners


def install_sparse(planner, *, verify=True, prebuilt=None, cache=False, defer=False, cache_rankings=False):
    """Install before binding a fresh float64 v3 TO planner with immutable weights.

    Uses a private normalized model for offers, outside any planner memo.
    cache=True adds an independent eight-entry menu cache for this seat.
    defer=True builds recipient templates only after the actor margin test.
    cache_rankings=True caches eight complete rankings for this game seat.
    It requires all perspectives up front and can combine with cache=True.
    Does not implement the full recipient-logit interface for training labels.
    """
    if cache_rankings and defer:
        raise ValueError('ranking cache requires eager recipient templates')
    rankings = OrderedDict() if cache_rankings else None
    net = planner.net
    if (planner.VH != 'to' or type(net) is not _v3().V3ServingNet or net.view is not None
            or 'ranked_offers' in vars(planner)):
        raise ValueError('expected an unbound v3 TO planner')
    inner = net.inner
    model = normalized_value(inner, verify=verify, prebuilt=prebuilt)

    memo = _MenuMemo(model) if cache else None

    def score(view, seat):
        if (planner.net is not net or net.inner is not inner or planner.VH != 'to'
                or net.view is not view or view.seat != seat):
            raise ValueError('changed model, policy or actor')
        start = perf_counter()
        offers = _score(planner, view, seat, model, verify, memo, defer, rankings)
        if verify and offers != ranked(planner, view, seat):
            raise ArithmeticError('offer ranking differs')
        stats = planner._vh_state()
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (perf_counter() - start))
        return offers

    planner.ranked_offers = score
    return score
