"""Line-oriented worker executed in catanrl's own pinned Python environment."""

from contextlib import redirect_stdout
import json
import sys
from time import perf_counter
from types import SimpleNamespace


def main(spec):
    import torch
    from catanrl.bridge import openhex
    from catanrl.bridge.trading import TradeJudge

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    native, label = openhex.native_for(spec, device='cpu')
    judge = TradeJudge(native, device='cpu')
    seats, clocks = {}, {}
    now = 0
    # One virtual second per poll matches the upstream daemon's default poll interval.
    # No wall-clock jitter influences trading, and no real sleeps enter the arena.
    openhex.time = SimpleNamespace(monotonic=lambda: now)

    for line in sys.stdin:
        try:
            cmd = json.loads(line)
            op = cmd['op']
            if op == 'probe':
                result = label
            elif op == 'close':
                seats.pop(cmd['id']).close()
                clocks.pop(cmd['id'])
                result = None
            elif op == 'step':
                key = cmd['id']
                started = perf_counter()
                now = clocks.setdefault(key, 0)
                if key not in seats:
                    seats[key] = openhex.OpenHexSeat(native, key, cmd['state'], cmd['color'], judge=judge)
                seat = seats[key]
                for action, events in cmd['sent']:
                    seat.sent(action, {'events': events})
                seat.feed(cmd['events'])
                if seat.over:
                    raise RuntimeError('the upstream replay reports a winner while OpenHex is active')
                try:
                    plan = seat.plan(cmd['state'])
                except (openhex.OpenHexError, ValueError, RuntimeError):
                    # Match the released hosted daemon's fallback for a planning failure.
                    plan = openhex.Plan(seat.fallback(cmd['state']))
                actions = plan.actions if plan else []
                if actions:
                    seat.check(cmd['state'])
                else:
                    clocks[key] += 1
                result = {'actions': actions, 'upstream_ms': (perf_counter() - started) * 1000,
                          'native_fallbacks': seat.fallbacks,
                          'replay_mismatches': seat.stats.get('mismatches', 0)}
            else:
                raise ValueError(f'unknown operation {op!r}')
            reply = {'result': result}
        except Exception as exc:  # serialise failures without inventing a fallback
            reply = {'error': f'{type(exc).__name__}: {exc}'}
        wire.write(json.dumps(reply) + '\n')
        wire.flush()


if __name__ == '__main__':
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        main(sys.argv[1])
