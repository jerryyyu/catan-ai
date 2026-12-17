"""Opt-in single-process offline LocalTable probe. Never install in a server."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import get_ident, main_thread
from unittest.mock import patch

from tools.openhex import client

_TABLE = client.LocalTable
_CLIENT = '5c5e2b9426cb9da985363339983b9ed2e43c3a463689058d812ea9ad9dc34a7d'
_CODEC = 'bd75e023d1d38429806d5aa63535975b967b29dfaa7ab3c31515ec0d489bad33'
_FILTER = '61db71fa3c473fe910c85274eb488e2007bb1a36b05e93a7aea7511eafb47d94'


def _verify(module, path, digest):
    if Path(module.__file__).resolve() != path.resolve() or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'view source drift: {path.name}')


@contextmanager
def fresh_views():
    """Transfer a freshly serialized tree to the unmodified privacy filter exactly once."""
    if get_ident() != main_thread().ident or client.LocalTable is not _TABLE:
        raise RuntimeError('requires a standalone worker')
    client.reference()
    from openhex import json_codec
    _verify(client, Path(__file__).resolve().parents[1] / 'tools/openhex/client.py', _CLIENT)
    _verify(json_codec, client.REFERENCE / 'openhex/json_codec.py', _CODEC)
    _verify(client.hidden_info(), client.REFERENCE / 'services/hidden_info.py', _FILTER)
    owner = get_ident()
    counts = dict(serialized=0, transferred=0)

    class Projection(dict):
        def __deepcopy__(self, memo):
            # The pinned codec creates fresh nested containers for every view.
            # Give the filter a plain dict and detach the temporary wrapper.
            if not self or get_ident() != owner:
                raise RuntimeError('invalid transfer')
            result = dict(self)
            self.clear()
            counts['transferred'] += 1
            return result

    def serialize(obj):
        tree = json_codec.to_json(obj)
        if type(obj) is json_codec.GameState and get_ident() == owner:
            counts['serialized'] += 1
            return Projection(tree)
        return tree

    class Local(_TABLE):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._to_json = serialize

    with patch.object(client, 'LocalTable', Local):
        yield counts
    if not counts['serialized'] or counts['serialized'] != counts['transferred']:
        raise RuntimeError('expected one privacy filter transfer per state')
