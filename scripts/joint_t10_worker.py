"""Run inside the original T10 producer checkout. Stream reconstructed moves only."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def generate(seed, meta):
    from catan_ai import bots
    from scripts.rank_data import run_game
    actions = []
    make = bots.make_policy

    def recording(*args):
        policy = make(*args)
        choose = policy.choose

        def traced(view, seat):
            action = choose(view, seat)
            actions.append((seat, deepcopy(action)))
            return action

        policy.choose = traced
        return policy

    with TemporaryDirectory() as tmp, patch.object(bots, 'make_policy', recording):
        output = Path(tmp) / 'game.json'
        run_game((seed, meta['config'], output, meta['identity_sha256']))
        return json.loads(output.read_bytes()), actions


def verify(record, generated):
    def content(row):
        return {k: v for k, v in row.items() if k != 'seconds'}

    if content(record) != content(generated):
        raise ValueError(f"T10 producer mismatch at seed {record['seed']}")


def main():
    from scripts.artifact_guard import producer_provenance, sha256
    from scripts import rank_data
    meta = json.loads(sys.stdin.readline())
    prov = producer_provenance()
    if (prov['source_revision'] != meta['source_revision'] or prov['dirty_paths'] != []
            or prov['engine_backend'] != 'cython'
            or sha256(Path(rank_data.__file__)) != meta['script_sha256']
            or sha256(Path('checkpoints/value_tiles_va_t9.npz')) != meta['value_net_sha256']):
        raise ValueError('wrong T10 producer')
    print(json.dumps(prov), flush=True)
    for line in sys.stdin:
        record = json.loads(line)
        seed = record['seed']
        if not 3500000 <= seed < 3595000:
            raise ValueError('outside training split')
        generated, actions = generate(seed, meta)
        verify(record, generated)
        print(json.dumps([seed, actions]), flush=True)


if __name__ == '__main__':
    main()
