"""Ordered event tokens for the unified model family."""

import hashlib
import json


HISTORY = 48
VOCAB = 4096

_UNCACHEABLE = object()
_MAX_CACHE = 8192
_TOKEN_CACHE: dict[tuple, int] = {}
_BLAKE2S = hashlib.blake2s
_DUMPS = json.dumps
_FROM_BYTES = int.from_bytes


def _freeze_value(value):
    t = type(value)
    if value is None or t is str or t is int:
        return value
    if t is bool:
        return ('b', value)
    if t is list or t is tuple or isinstance(value, (list, tuple)):
        out = []
        for item in value:
            frozen = _freeze_value(item)
            if frozen is _UNCACHEABLE:
                return _UNCACHEABLE
            out.append(frozen)
        return ('l', tuple(out))
    if t is dict or isinstance(value, dict):
        items = []
        for k, v in value.items():
            if type(k) is not str:
                return _UNCACHEABLE
            frozen = _freeze_value(v)
            if frozen is _UNCACHEABLE:
                return _UNCACHEABLE
            items.append((k, frozen))
        items.sort()
        return ('d', tuple(items))
    return _UNCACHEABLE


def _freeze_action(action):
    t = type(action)
    if t is not dict and not isinstance(action, dict):
        return _UNCACHEABLE
    kind = action['type']
    if type(kind) is not str:
        return _UNCACHEABLE
    n = len(action)
    if n == 1:
        return ('1', kind)
    if n == 2:
        v = action.get('vertex', _UNCACHEABLE)
        if v is not _UNCACHEABLE:
            if type(v) is int:
                return ('2', kind, 'vertex', v)
            fv = _freeze_value(v)
            return _UNCACHEABLE if fv is _UNCACHEABLE else ('2', kind, 'vertex', fv)
        e = action.get('edge', _UNCACHEABLE)
        if e is not _UNCACHEABLE:
            if isinstance(e, (list, tuple)) and len(e) == 2 and type(e[0]) is int and type(e[1]) is int:
                return ('2', kind, 'edge', ('l', (e[0], e[1])))
            fv = _freeze_value(e)
            return _UNCACHEABLE if fv is _UNCACHEABLE else ('2', kind, 'edge', fv)
        for k, val in action.items():
            if k != 'type':
                if type(k) is not str:
                    return _UNCACHEABLE
                fv = _freeze_value(val)
                if fv is _UNCACHEABLE:
                    return _UNCACHEABLE
                return ('2', kind, k, fv)
    if n == 3 and kind == 'bank_trade':
        g = action.get('give', _UNCACHEABLE)
        r = action.get('receive', _UNCACHEABLE)
        if type(g) is str and type(r) is str:
            return ('bt', g, r)
    return _freeze_value(action)


def history_ids(events, seat):
    """Tokenize visible event fields and retain their order and actor-relative seat."""
    tokens = []
    cache = _TOKEN_CACHE
    for event in events[-HISTORY:]:
        action = event['action']
        # Discards hide the resource even in the player's own observation.
        if action['type'] == 'discard':
            action = {'type': 'discard'}
        rel_seat = (event['seat'] - seat) % 4
        rolled = event.get('rolled')
        if type(rel_seat) is int:
            f_rolled = rolled if (rolled is None or type(rolled) is int) else _freeze_value(rolled)
            f_action = _freeze_action(action)
            if f_rolled is not _UNCACHEABLE and f_action is not _UNCACHEABLE:
                ckey = (rel_seat, f_action, f_rolled)
                tok = cache.get(ckey)
                if tok is None:
                    key = _DUMPS([rel_seat, action, rolled], sort_keys=True, separators=(',', ':'))
                    digest = _BLAKE2S(key.encode(), digest_size=4).digest()
                    tok = 1 + _FROM_BYTES(digest, 'little') % (VOCAB - 1)
                    if len(cache) >= _MAX_CACHE:
                        cache.clear()
                    cache[ckey] = tok
                tokens.append(tok)
                continue
        key = _DUMPS([rel_seat, action, rolled], sort_keys=True, separators=(',', ':'))
        digest = _BLAKE2S(key.encode(), digest_size=4).digest()
        tokens.append(1 + _FROM_BYTES(digest, 'little') % (VOCAB - 1))
    return [0] * (HISTORY - len(tokens)) + tokens
