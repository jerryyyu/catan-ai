"""Pre-reserved seed blocks per loop cycle (experiments/loop/seed-plan.json, reviewed once).

The plan reserves [range_first, range_last] for the loop and cuts it into ``max_cycles`` blocks of
``cycle_stride`` seeds. Cycle k (1-based) owns [range_first + (k-1) * stride, range_first + k * stride - 1], and
each stage owns a fixed sub-block at a fixed offset, so a cycle's seeds are a pure function of k and need no
fresh review: Codex reviews the plan once, and each cycle's render only reads it.

The plan file names no field ``scripts/check_seed_blocks.py`` recognises, so the reservation itself never collides
with the cycle declarations rendered from it (screen_launch's seed guard counts only a same-named declaration as
its own). The reservation is enforced instead by ``intrusions``: before every launch the loop scans every remote
declaration and refuses if anything that is not a loop declaration of the right cycle overlaps the range.
"""
from __future__ import annotations

from pathlib import Path
import re

from .common import LoopError, read_json

LOOP_SOURCE = re.compile(r'^loop-c(\d{2})-[a-z_]+\.json$')
ROTATIONS = 4
# stage sub-blocks every plan must define, and whether the block holds arena seeds (4 rotations per seed)
REQUIRED = {'datagen_train': False, 'datagen_test': False, 'datagen_smoke': False, 'datagen_qual': False,
            'dev': True, 'dev_qual': False, 'heldout': True, 'heldout_qual': False}


def load_plan(path) -> dict:
    plan = read_json(path)
    for key in ('range_first', 'range_last', 'cycle_stride', 'max_cycles', 'offsets'):
        if key not in plan:
            raise LoopError(f'seed plan: missing {key}')
    first, last, stride, cycles = plan['range_first'], plan['range_last'], plan['cycle_stride'], plan['max_cycles']
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (first, last, stride, cycles)):
        raise LoopError('seed plan: range_first, range_last, cycle_stride and max_cycles must be integers')
    if first < 1_000_000 or stride <= 0 or cycles <= 0 or first + stride * cycles - 1 > last:
        raise LoopError('seed plan: cycles do not fit in the reserved range')
    offsets = plan['offsets']
    missing = set(REQUIRED) - set(offsets)
    if missing:
        raise LoopError(f'seed plan: offsets missing {sorted(missing)}')
    spans = []
    for name, block in offsets.items():
        if not (isinstance(block, list) and len(block) == 2 and all(isinstance(x, int) for x in block)
                and block[0] >= 0 and block[1] > 0 and block[0] + block[1] <= stride):
            raise LoopError(f'seed plan: offset {name} {block} is not [start, count] inside one cycle block')
        spans.append((block[0], block[0] + block[1] - 1, name))
    spans.sort()
    for (_, a1, an), (b0, _, bn) in zip(spans, spans[1:]):
        if b0 <= a1:
            raise LoopError(f'seed plan: offsets {an} and {bn} overlap')
    return plan


def cycle_base(plan: dict, cycle: int) -> int:
    if not (isinstance(cycle, int) and 1 <= cycle <= plan['max_cycles']):
        raise LoopError(f'cycle {cycle} outside the seed plan (1..{plan["max_cycles"]})')
    return plan['range_first'] + (cycle - 1) * plan['cycle_stride']


def block(plan: dict, cycle: int, name: str) -> tuple[int, int]:
    """(first seed, capacity in seed slots) of one stage's sub-block for ``cycle``."""
    start, count = plan['offsets'][name]
    return cycle_base(plan, cycle) + start, count


def assign(plan: dict, cycle: int, *, train_games: int, test_games: int, dev_seeds: int, heldout_seeds: int,
           qual_games: int = 8, smoke_games: int = 8) -> dict:
    """The concrete seed fields of one cycle. Arena counts are widened by the 4 rotations against capacity.
    ``train_games`` and ``test_games`` None: the cycle generates no data (its datagen seed fields are None; the
    reserved blocks stay unused)."""
    datagen = train_games is not None or test_games is not None
    want = {**({'datagen_train': train_games, 'datagen_test': test_games, 'datagen_smoke': smoke_games,
                'datagen_qual': qual_games} if datagen else {}),
            'dev': dev_seeds * ROTATIONS, 'dev_qual': qual_games,
            'heldout': heldout_seeds * ROTATIONS, 'heldout_qual': qual_games}
    out = dict.fromkeys(('datagen_train', 'datagen_test', 'datagen_smoke', 'datagen_qual'))
    for name, slots in want.items():
        first, cap = block(plan, cycle, name)
        if not isinstance(slots, int) or slots <= 0:
            raise LoopError(f'{name}: count must be a positive integer')
        if slots > cap:
            raise LoopError(f'{name}: {slots} seed slots exceed the planned {cap} for cycle {cycle}')
        out[name] = first
    return {
        'datagen_split': ({'train': [out['datagen_train'], train_games], 'test': [out['datagen_test'], test_games]}
                          if datagen else None),
        'datagen_smoke_seed': out['datagen_smoke'], 'datagen_qual_seed': out['datagen_qual'],
        'dev_seeds': [out['dev'], dev_seeds], 'dev_qual_seed': out['dev_qual'],
        'heldout_seeds': [out['heldout'], heldout_seeds], 'heldout_qual_seed': out['heldout_qual'],
    }


def owner_cycle(plan: dict, seed: int) -> int | None:
    if not plan['range_first'] <= seed <= plan['range_last']:
        return None
    k = (seed - plan['range_first']) // plan['cycle_stride'] + 1
    return k if k <= plan['max_cycles'] else None


def intrusions(plan: dict, intervals) -> list[tuple[int, int, str]]:
    """Declared intervals (first, last, source basename) that overlap the reservation illegitimately.

    Legitimate: a ``loop-cKK-<stage>.json`` declaration whose interval lies entirely inside cycle KK's block.
    Everything else touching [range_first, range_last] is an intrusion and stops the loop.
    """
    lo, hi = plan['range_first'], plan['range_last']
    bad = []
    for a, z, source in intervals:
        if z < lo or a > hi:
            continue
        m = LOOP_SOURCE.match(Path(source).name)
        if m:
            k = int(m.group(1))
            if 1 <= k <= plan['max_cycles']:
                base = cycle_base(plan, k)
                if base <= a and z <= base + plan['cycle_stride'] - 1:
                    continue
        bad.append((a, z, source))
    return sorted(bad)
