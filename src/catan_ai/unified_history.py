"""Ordered event tokens for the unified model family."""

import hashlib
import json


HISTORY = 48
VOCAB = 4096


def history_ids(events, seat):
    """Tokenize visible event fields and retain their order and actor-relative seat."""
    tokens = []
    for event in events[-HISTORY:]:
        action = event['action']
        # Discards hide the resource even in the player's own observation.
        if action['type'] == 'discard':
            action = {'type': 'discard'}
        key = json.dumps([(event['seat'] - seat) % 4, action, event.get('rolled')],
                         sort_keys=True, separators=(',', ':'))
        digest = hashlib.blake2s(key.encode(), digest_size=4).digest()
        tokens.append(1 + int.from_bytes(digest, 'little') % (VOCAB - 1))
    return [0] * (HISTORY - len(tokens)) + tokens
