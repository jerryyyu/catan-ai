"""Paired wiring on one reused TRAIN board. Only the stock teacher drives the table."""
from contextlib import ExitStack
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing
from tools.openhex import catanrl
from tools.openhex.arena import source_revision
from tools.openhex.client import LocalTable


class Mirror:
    def __init__(self, stack):
        root = catanrl.ROOT/'runs/external/catanrl'
        self.stock = catanrl.Runtime(root, 'openhex-v2')
        stack.callback(self.stock.close)
        with patch.object(catanrl, 'WORKER', Path(__file__).with_name('joint_teacher_worker.py').resolve()):
            self.shadow = catanrl.Runtime(root, 'openhex-v2')
        stack.callback(self.shadow.close)
        self.polls = []

    def call(self, cmd):
        result = self.stock.call(cmd)
        shadow = self.shadow.call(cmd)
        if cmd['op'] == 'step':
            keys = ('actions', 'native_fallbacks', 'replay_mismatches')
            if any(result[k] != shadow[k] for k in keys) or result['native_fallbacks'] or result['replay_mismatches']:
                raise ValueError('teacher drift or fallback')
            self.polls.append(dict(color=cmd['color'], actions=result['actions'], records=shadow['teacher']))
        return result


def audit(polls, colors):
    ends = forced = 0
    for poll in polls:
        actor = colors.index(poll['color'])
        actions = poll['actions']
        picks = []
        for record in poll['records']:
            if record['kind'] == 'unsupported':
                raise ValueError('unsupported teacher action')
            if record['kind'] != 'policy':
                if record['actor'] != actor:
                    raise ValueError('wrong trade seat')
                continue
            if record['seats'][0] != actor:
                raise ValueError('wrong policy seat')
            choice = record['menu'][record['ids'].index(record['pick'])][0]
            if choice == 'END_TURN':
                picks.append(record)
        actual = sum(a['type'] == 'endTurn' for a in actions)
        if actual != len(picks):
            raise ValueError('unmatched end turn')
        ends += actual
        forced += sum(r['forced'] for r in picks)
    if not ends:
        raise ValueError('no end turns')
    return dict(end_turns=ends, forced_ends=forced)


def run(out):
    refuse_existing(out)
    start = time.monotonic()
    rev = source_revision()
    if rev['dirty'] or BACKEND != 'cython':
        raise ValueError('requires clean Cython')
    seed = 11608192
    with ExitStack() as stack:
        mirror = Mirror(stack)
        table = LocalTable(seed)
        for i, color in enumerate(table.colors):
            driver = catanrl.CatanRLSeat(table.client(color), color, seed+i, mirror)
            stack.callback(driver.close)
            table.seats[color] = driver
        outcome = table.play()
        if not outcome['winner'] or any(not r['success'] for r in table.log):
            raise ValueError('incomplete fixture')
    records = [r for poll in mirror.polls for r in poll['records']]
    counts = Counter(r['kind'] for r in records)
    if not counts['policy'] or rev != source_revision():
        raise ValueError('missing signals or source drift')
    coverage = audit(mirror.polls, table.colors)
    if sum(len(poll['actions']) for poll in mirror.polls) != outcome['actions']:
        raise ValueError('wrong action count')
    data = dict(coverage=coverage, seed=seed, revision=rev, backend=BACKEND, teacher=mirror.stock.identity,
                outcome=outcome, counts=counts, colors=table.colors, polls=mirror.polls,
                seconds=time.monotonic()-start, truncated=False)
    raw = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
    publish(out, lambda tmp: tmp.write_bytes(raw))
    print(hashlib.sha256(raw).hexdigest(), len(raw), counts, outcome, data['seconds'])


if __name__ == '__main__':
    run(Path(sys.argv[1]))
