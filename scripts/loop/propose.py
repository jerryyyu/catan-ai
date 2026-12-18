"""Propose cycle k+1's parameter file from cycle k's params and its closing record (the only per-cycle delta).

PASS: the candidate becomes the best seat and the warm-start init. FAIL: the best seat and init are unchanged.
Either way the closed cycle's sealed data root joins ``train.roots`` (a failed candidate's data still feeds the next
cycle), arm names advance, ``status`` is ``declared`` and ``pins`` is empty. Hosts, data sizes, screen sizes and the
search settings carry over unchanged; changing them is a visible line in the reviewed diff. A cycle that generated
no data (``datagen`` null, e.g. cycle 1 on the existing 500k) proposes ``datagen`` null without ``cycle_roots``: its
roots stay in ``train.roots``, and render refuses the proposal until the next cycle's PR declares its generation.
"""
from __future__ import annotations

import copy

from .common import LoopError


def propose(prev: dict, closed: dict, candidate: dict | None) -> dict:
    k = prev['cycle']
    if closed.get('cycle') != k:
        raise LoopError(f'closing record is for cycle {closed.get("cycle")}, params for {k}')
    nxt = copy.deepcopy(prev)
    n = k + 1
    nxt.update(name=f'loop-c{n:02d}', cycle=n, status='declared', pins=None,
               note=f'Proposed from loop-c{k:02d} (closed {closed["outcome"]} at {closed["reason"]}).')
    if closed['outcome'] == 'PASS':
        if not candidate:
            raise LoopError('a PASS close needs the candidate (seat, arm, init) to carry forward')
        nxt['best'] = {'arm': candidate['arm'], 'seat': candidate['seat'],
                       'source': f'loop-c{k:02d} release candidate (DEV and held-out PASS at the GoodSettler table)'}
        nxt['train']['init'] = candidate['init']
    root = closed.get('data_root')
    if root:
        name = root['name']  # the same name the root was trained and gated under (new_root.name)
        if name in nxt['train']['roots']:
            raise LoopError(f'data root {name} is already in train.roots')
        nxt['train']['roots'][name] = {k2: root[k2] for k2 in ('shards', 'declaration', 'pin')}
    nxt['train'].pop('cycle_roots', None)   # the stand-in for one cycle's new data never carries
    nxt['train']['value_arm'] = f'loop_c{n:02d}_value'
    nxt['train']['head_arm'] = f'loop_c{n:02d}_head'
    return nxt
