"""Validate observations from actual counted game seats without loading models."""
from collections import Counter


def check_seats(item, fast, bindings, *, reuse=False):
    optimized = fast or reuse
    data = 'games' in item
    games = item['games'] if data else [item['game']]
    if len(games) != (4 if data else 1):
        raise ValueError('incorrect game count')
    for game, observed in zip(games, item['observed'], strict=True):
        expected = Counter(vpto=game['seats'].count('ours')) if data else Counter(vp=3, vpto=1)
        if not expected['vpto'] or Counter(o['role'] for o in observed) != expected:
            raise ValueError('missing or unexpected game seats')
        for report in observed:
            role = report['role']
            target = bindings['fast' if fast else 'base'][role]
            names = report['mro']
            kernel = 'forward_query_f32' if reuse else ('forward_global_f32' if fast else 'forward_f32')
            if ('scripts.vpto_perf_rotation.ReuseSetup' in names) != (reuse and fast):
                raise ValueError('unexpected game planner identity')
            if (report != target or not names or report['offline_stack'] != (
                    role + '-lazy-global-native-setup-v2' if optimized else None)
                    or ('scripts.vpto_perf_stack.NativeSetup' in names) != optimized
                    or ('scripts.vpto_perf_picker.LazyPicker' in names) != optimized
                    or ('scripts.vpto_perf.OfferMixin' in names) != (optimized and role == 'vpto')
                    or any(report[k][1] != kernel for k in ('setup', 'value'))
                    or any(report[k + '_dtype'] != 'float32' or report[k + '_kernel'] != 'accelerate'
                           for k in ('setup', 'tiles'))):
                raise ValueError('unexpected game planner identity')


def outcomes(games):
    return [{k: v for k, v in game.items() if k not in ('play_s', 'rows_s', 'total_s')} for game in games]


def check_workload(games, number):
    """Pin the #486 smoke cycle independently of both arms and their shared config."""
    import random

    cycle = [('self', 'ours'), ('self', 'ours'), ('gs3', 'gs'), ('crl3', 'catanrl')]
    for offset, (game, (name, opponent)) in enumerate(zip(games, cycle, strict=True)):
        seed = 21500000 + 4 * number + offset
        rotation = random.Random(seed).randrange(4)
        seats = [opponent] * 4
        seats[rotation] = 'ours'
        if (game['seed'], game['lineup'], game['rotation'], game['seats']) != (seed, name, rotation, seats):
            raise ValueError('unexpected smoke lineup or rotation')
        if not game['healthy'] or any(game[k] for k in ('truncated', 'rejected', 'crash', 'plugin_errors')):
            raise ValueError('invalid smoke game')


def check_replays(path, individual):
    import gzip
    import hashlib

    with gzip.open(path, 'rb') as stream:
        for line, (digest, _) in zip(stream, individual, strict=True):
            if not line.endswith(b'\n') or hashlib.sha256(line[:-1]).hexdigest() != digest:
                raise ValueError('individual replay mismatch')


def screen_slot(index):
    """All four seats on each reserved board. Counterbalance first arm per seat."""
    if not 0 <= index < 32:
        raise ValueError('outside smoke block')
    board, rotation = divmod(index, 4)
    return 21500000 + board, rotation, bool((board + rotation) % 2)
