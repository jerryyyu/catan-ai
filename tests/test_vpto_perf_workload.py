import gzip
import hashlib

import pytest

from scripts.vpto_perf_identity import check_replays, check_workload


def test_smoke_cycle_including_external_opponents():
    games = []
    for i, (name, opponent, rotation) in enumerate([
            ('self', 'ours', 2), ('self', 'ours', 1), ('gs3', 'gs', 2), ('crl3', 'catanrl', 3)]):
        seats = [opponent] * 4
        seats[rotation] = 'ours'
        games.append(dict(seed=21500000+i, lineup=name, seats=seats, rotation=rotation, healthy=True,
                          rejected=0, crash=None, truncated=False, plugin_errors=0))
    check_workload(games, 0)
    for change in (dict(seats=['gs'] * 3 + ['ours']), dict(rotation=2), dict(lineup='gs3'),
                   dict(plugin_errors=1), dict(truncated=True)):
        with pytest.raises(ValueError):
            check_workload(games[:-1] + [dict(games[-1], **change)], 0)


def test_individual_replays_in_order(tmp_path):
    path = tmp_path / 'scratch.gz'
    individual = [(hashlib.sha256(line).hexdigest(), 'rows') for line in (b'a', b'b')]
    path.write_bytes(gzip.compress(b'a\nb\n'))
    check_replays(path, individual)
    for raw in (b'b\na\n', b'a\n', b'a\nb\nc\n', b'a\nb', b'a\nb \n'):
        path.write_bytes(gzip.compress(raw))
        with pytest.raises(ValueError):
            check_replays(path, individual)
